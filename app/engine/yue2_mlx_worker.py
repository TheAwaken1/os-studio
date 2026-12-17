"""Isolated Apple Silicon MLX runner for YuE2-3B (ahmadw/YuE2-3B-MLX).

Runs as a child process of app/service.py so that:
  1. MLX executes native quantized Metal kernels (4.2 GB 8-bit / 3.4 GB 4-bit)
     with fused FlashAttention instead of PyTorch MPS's 40+ GB blowup.
  2. Memory/cache caps and between-stage cache clears keep macOS WindowServer
     responsive at all times.
  3. Exiting the worker guarantees macOS reclaims 100% of Metal unified memory
     after every song (or immediately on Cancel).
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path

PROGRESS_PREFIX = "OS_STUDIO_PROGRESS:"


def memory_limits(ram_gb: float) -> dict:
    """Conservative Metal limits so macOS never swaps or freezes WindowServer."""
    ram = max(16.0, float(ram_gb or 24.0))
    return {
        "memory_limit_bytes": int(round(max(8.0, min(28.0, ram * 0.55)) * (1024 ** 3))),
        "cache_limit_bytes": int(round((1.0 if ram < 24.0 else 2.0) * (1024 ** 3))),
        "vae_tile_frames": 512 if ram < 24.0 else 1024,
    }


def emit_progress(label: str, completed: int = 0, total: int = 0, unit: str = "") -> None:
    payload = {
        "label": str(label),
        "completed": int(completed),
        "total": int(total),
        "unit": str(unit),
    }
    print(PROGRESS_PREFIX + json.dumps(payload, separators=(",", ":")), flush=True)


def _clear_mlx_cache(mx) -> None:
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()


def _configure_mlx_limits(mx, limits: dict) -> None:
    for fn_name, key in (("set_memory_limit", "memory_limit_bytes"),
                         ("set_cache_limit", "cache_limit_bytes")):
        val = int(limits[key])
        try:
            if hasattr(mx, fn_name):
                getattr(mx, fn_name)(val)
            elif hasattr(mx, "metal") and hasattr(mx.metal, fn_name):
                getattr(mx.metal, fn_name)(val)
        except Exception as exc:
            print(f"[YuE2-MLX] warning: {fn_name} skipped ({exc})", flush=True)


def _decode_tiled_with_progress(mx, vae, latents, core: int, halo: int = 16, frame: int = 1920):
    """Exact mirror of yue2_vae.OobleckDecoder.decode_tiled with progress & cache cleanup."""
    frames = int(latents.shape[0])
    total_samples = frame * frames - 64
    tile_starts = list(range(0, frames, core))
    total_tiles = max(1, len(tile_starts))
    out = []
    for idx, start in enumerate(tile_starts, 1):
        end = min(frames, start + core)
        left, right = max(0, start - halo), min(frames, end + halo)
        tile = vae(latents[None, left:right])[0]
        crop = (start - left) * frame
        piece = tile[crop:crop + min(end * frame, total_samples) - start * frame]
        mx.eval(piece)
        out.append(piece)
        emit_progress("Decoding audio", idx, total_tiles, "chunks")
        _clear_mlx_cache(mx)
    return mx.clip(mx.concatenate(out), -1.0, 1.0)


def run_job(req: dict) -> dict:
    import mlx.core as mx
    import numpy as np
    import soundfile as sf

    mlx_root = Path(req["mlx_root"]).resolve()
    variant = str(req.get("variant") or "8bit")
    model_dir = mlx_root / variant
    if not (model_dir / "model.safetensors").is_file():
        raise FileNotFoundError(f"MLX song model missing: {model_dir / 'model.safetensors'}")
    if not (model_dir / "vae.safetensors").is_file():
        raise FileNotFoundError(f"MLX VAE missing: {model_dir / 'vae.safetensors'}")

    limits = memory_limits(float(req.get("ram_gb") or 24.0))
    _configure_mlx_limits(mx, limits)

    if str(mlx_root) not in sys.path:
        sys.path.insert(0, str(mlx_root))
    import generate as mlx_gen  # noqa: E402
    import yue2_model  # noqa: E402
    import yue2_vae  # noqa: E402

    started = time.perf_counter()
    style = str(req.get("style") or "")
    lyrics = str(req.get("lyrics") or "")
    cot = str(req.get("cot") or "off")
    if cot not in mlx_gen.INSTRUCTIONS:
        cot = "off"
    abc_in = req.get("abc")
    if abc_in is not None:
        abc_in = str(abc_in).strip() or None
    if abc_in is not None and cot == "off":
        cot = "full"

    raw_seed = int(req.get("seed") or 831001)
    mlx_seed = raw_seed & 0xFFFFFFFF
    ode_steps = int(req.get("ode_steps") or 32)
    cfg_in = req.get("cfg_scale", -1)
    if cfg_in is None or float(cfg_in) < 0:
        cfg_scale = 1.01 if cot == "off" else 1.0
    else:
        cfg_scale = float(cfg_in)

    gen_cfg = json.loads((model_dir / "yue2_generation_config.json").read_text(encoding="utf-8"))
    abc_dict = dict(gen_cfg["abc"])
    sem_dict = dict(gen_cfg["semantic"])
    if req.get("abc_max_tokens"):
        abc_dict["max_tokens"] = int(req["abc_max_tokens"])
    if req.get("abc_temperature") is not None:
        abc_dict["temperature"] = float(req["abc_temperature"])
    if req.get("semantic_max_tokens"):
        sem_dict["max_tokens"] = int(req["semantic_max_tokens"])
        sem_dict["min_tokens"] = min(int(sem_dict.get("min_tokens", 200)), int(sem_dict["max_tokens"]))
    if req.get("semantic_temperature") is not None:
        sem_dict["temperature"] = float(req["semantic_temperature"])
    abc_sampling = mlx_gen.Sampling(**abc_dict)
    sem_sampling = mlx_gen.Sampling(**sem_dict)

    print(
        f"[YuE2-MLX] loading {variant} from {model_dir} "
        f"(mem_cap={limits['memory_limit_bytes'] / 1024**3:.1f} GiB, "
        f"cache_cap={limits['cache_limit_bytes'] / 1024**3:.1f} GiB)",
        flush=True,
    )
    emit_progress("Loading model", 0, 0, "")
    tokenizer = mlx_gen.Tokenizer(model_dir / "qwen.tiktoken")
    model = yue2_model.load_model(model_dir)
    print(f"[YuE2-MLX] model loaded in {time.perf_counter() - started:.1f}s", flush=True)

    # Stage 1: Symbolic ABC score planning
    abc_ids: list[int] = []
    abc_text: str | None = None
    abc_truncated = False
    if cot != "off":
        if abc_in is not None:
            abc_ids = tokenizer.encode(abc_in)
            abc_text = abc_in
        else:
            emit_progress("Planning score", 0, abc_sampling.max_tokens, "tokens")
            abc_count = [0]

            def on_abc(_phase, _tok):
                abc_count[0] += 1
                if abc_count[0] % 25 == 0:
                    emit_progress("Planning score", abc_count[0], abc_sampling.max_tokens, "tokens")

            abc_ids, abc_truncated = mlx_gen.generate_tokens(
                model,
                mlx_gen.token_prefix(tokenizer, style, lyrics, cot),
                abc_sampling,
                mlx_seed,
                "abc",
                on_token=on_abc,
            )
            emit_progress("Planning score", len(abc_ids), abc_sampling.max_tokens, "tokens")
            abc_text = tokenizer.decode(abc_ids)
            _clear_mlx_cache(mx)

    # Stage 2: Semantic AR codec tokens (or reuse external 0..32767 codes, e.g. ACE Music Flash hybrid)
    prefix = mlx_gen.token_prefix(tokenizer, style, lyrics, cot, abc_ids)
    supplied_codec = req.get("codec")
    if supplied_codec is not None:
        codec = [int(c) for c in supplied_codec]
        if not codec or not all(0 <= c < 32768 for c in codec):
            raise ValueError("Supplied codec tokens must be integers in 0..32767.")
        sem_truncated = False
        print(f"[YuE2-MLX] rendering {len(codec)} external audio codes", flush=True)
    else:
        negative = mlx_gen.negative_prefix(tokenizer, cot, abc_ids) if cfg_scale != 1.0 else None
        emit_progress("Generating song", 0, sem_sampling.max_tokens, "tokens")
        sem_count = [0]
        sem_t0 = time.perf_counter()

        def on_sem(_phase, _tok):
            sem_count[0] += 1
            if sem_count[0] % 25 == 0:
                emit_progress("Generating song", sem_count[0], sem_sampling.max_tokens, "tokens")

        ids, sem_truncated = mlx_gen.generate_tokens(
            model,
            prefix,
            sem_sampling,
            mlx_seed,
            "semantic",
            negative,
            cfg_scale,
            legacy_off=(cot == "off"),
            on_token=on_sem,
        )
        sem_elapsed = max(0.01, time.perf_counter() - sem_t0)
        emit_progress("Generating song", len(ids), sem_sampling.max_tokens, "tokens")
        print(
            f"[YuE2-MLX] semantic {len(ids)} tokens in {sem_elapsed:.1f}s "
            f"({len(ids) / sem_elapsed:.1f} tok/s, truncated={sem_truncated})",
            flush=True,
        )
        codec = [t - mlx_gen.CODEC_OFFSET for t in ids]
        if not codec:
            raise RuntimeError("YuE2 MLX semantic stage produced no codec tokens.")
        _clear_mlx_cache(mx)

    # Stage 3: NAR midpoint flow matching
    emit_progress("Synthesizing audio", 0, ode_steps, "steps")
    nar_t0 = time.perf_counter()
    latents = mlx_gen.synthesize(
        model,
        prefix,
        codec,
        mlx_seed,
        steps=ode_steps,
        on_progress=lambda step, total: emit_progress("Synthesizing audio", step, total, "steps"),
    )
    mx.eval(latents)
    print(f"[YuE2-MLX] NAR {len(codec)} frames ({ode_steps} steps) in {time.perf_counter() - nar_t0:.1f}s", flush=True)

    # Release the 3B backbone BEFORE loading the VAE so peak RAM stays minimal.
    del model
    _clear_mlx_cache(mx)

    # Stage 4: Tiled Oobleck VAE decode
    emit_progress("Loading audio decoder", 0, 0, "")
    vae = yue2_vae.load_vae(model_dir)
    vae_t0 = time.perf_counter()
    audio = _decode_tiled_with_progress(
        mx, vae, latents,
        core=int(limits["vae_tile_frames"]),
        halo=16,
        frame=getattr(yue2_vae, "FRAME", 1920),
    )
    mx.eval(audio)
    audio_np = np.asarray(audio, dtype=np.float32)
    del audio, latents, vae
    _clear_mlx_cache(mx)

    sample_rate = int(getattr(mlx_gen, "SAMPLE_RATE", 48000))
    seconds = float(audio_np.shape[0]) / float(sample_rate)
    out_wav = Path(req["out_wav"])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), audio_np, sample_rate, subtype="FLOAT")

    info = (
        f"{seconds:.1f}s @{sample_rate}Hz | YuE2-3B-MLX ({variant}) | "
        f"cot={cot} seed={raw_seed} | sem_tokens={len(codec)} | "
        f"truncated={{'abc': {abc_truncated}, 'semantic': {sem_truncated}}}"
    )
    print(f"[YuE2-MLX] VAE decoded in {time.perf_counter() - vae_t0:.1f}s | {info}", flush=True)
    result = {
        "abc": abc_text or "",
        "sample_rate": sample_rate,
        "seconds": round(seconds, 3),
        "frames": len(codec),
        "truncated": {"abc": abc_truncated, "semantic": sem_truncated},
        "info": info,
    }
    Path(req["out_json"]).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print("Usage: python yue2_mlx_worker.py <request.json>", file=sys.stderr)
        return 2
    req = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    run_job(req)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
