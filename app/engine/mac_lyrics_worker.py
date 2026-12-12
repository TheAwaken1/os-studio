"""Isolated macOS runner for the Qwen3-VL lyrics / style writer.

Runs as a child process of app/service.py on Apple Silicon Macs so that:
  1. Native Apple Metal C++ assertions (e.g. MPSTemporaryNDArray > 2**32 ->
     Abort trap: 6 / SIGABRT on macOS 14 Sonoma or long prompts) cannot kill
     the OS Studio web server — the parent catches the non-zero exit and
     automatically retries this worker on CPU.
  2. Exiting the worker after each request guarantees macOS reclaims 100% of
     unified / Metal memory before YuE2 MLX or ACE Music loads.
  3. Long user prompts are bounded before eager MPS attention so the quadratic
     attention matrix stays well below Metal's 4 GiB per-NDArray ceiling.
"""
from __future__ import annotations

import json
import os
import sys
import traceback

EVENT_PREFIX = "OS_STUDIO_LYRICS:"
# Keep MPS eager attention ([1, 32, seq, seq] float32 <= ~536 MB) far below
# Apple Metal's hard 4 GiB (2**32 byte) per-NDArray assertion limit.
MPS_MAX_INPUT_TOKENS = 2048
MAX_USER_PROMPT_CHARS = 8000


def emit(event: str, **fields) -> None:
    payload = {"event": str(event)}
    payload.update(fields)
    print(EVENT_PREFIX + json.dumps(payload, ensure_ascii=False, separators=(",", ":")), flush=True)


def clip_user_prompt(text: str, max_chars: int = MAX_USER_PROMPT_CHARS) -> tuple[str, bool]:
    """Bound absurdly long pasted prompts so prefill stays safe on Mac."""
    raw = text or ""
    if len(raw) <= max_chars:
        return raw, False
    head = max_chars - 24
    return raw[:head].rstrip() + "\n[...truncated]", True


def _build_bounded_prompt(proc, system_prompt: str, user_prompt: str, max_tokens: int | None):
    """Build chat inputs while preserving the system prompt and Qwen chat framing."""
    chat = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt = proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    raw_inputs = proc(text=[prompt], return_tensors="pt")
    if not max_tokens or int(raw_inputs["input_ids"].shape[1]) <= int(max_tokens):
        return raw_inputs, False
    tok = getattr(proc, "tokenizer", None)
    if tok is None:
        return raw_inputs, False
    base_prompt = proc.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": ""}],
        tokenize=False, add_generation_prompt=True,
    )
    base_len = int(proc(text=[base_prompt], return_tensors="pt")["input_ids"].shape[1])
    budget = max(64, int(max_tokens) - base_len - 16)
    user_ids = tok.encode(user_prompt, add_special_tokens=False)
    if len(user_ids) <= budget:
        return raw_inputs, False
    trimmed_user = tok.decode(user_ids[:budget], skip_special_tokens=True).rstrip() + "\n[...truncated]"
    prompt = proc.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": trimmed_user}],
        tokenize=False, add_generation_prompt=True,
    )
    return proc(text=[prompt], return_tensors="pt"), True


def _mps_allocated_gb(torch) -> float:
    try:
        fn = getattr(torch.mps, "current_allocated_memory", None)
        if fn is not None:
            return float(fn()) / (2 ** 30)
    except Exception:
        pass
    return 0.0


def _empty_mps_cache(torch) -> None:
    try:
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:
        pass


def _load_model(model_dir: str, device: str, dtype, torch):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    load_kwargs = {"dtype": dtype}
    if device == "mps":
        # PyTorch's MPS SDPA kernel in bfloat16 can emit NaN logits on longer
        # prompts; eager attention keeps softmax in float32.
        load_kwargs["attn_implementation"] = "eager"
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_dir, **load_kwargs)
    model.to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_dir)
    return model, processor


def run_job(req: dict) -> dict:
    import torch
    from transformers import TextStreamer

    model_dir = str(req["model_dir"])
    writer_id = str(req.get("writer_id") or "qwen4b")
    device = str(req.get("device") or "mps").lower()
    if device == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            device = "cpu"
    gpu_gb = float(req.get("gpu_gb") or 0.0)
    stream = bool(req.get("stream", True))
    sampling = dict(req.get("sampling") or {})
    system_prompt = str(req.get("system_prompt") or "")
    user_prompt, char_clipped = clip_user_prompt(str(req.get("user_prompt") or ""))
    if char_clipped:
        print(f"[studio] trimmed long idea to {len(user_prompt)} chars for Mac lyrics writer", flush=True)

    # bfloat16 keeps memory half of float32 on both MPS and Apple Silicon CPU;
    # CPU automatically falls back to float32 if a bf16 op is unsupported.
    dtype = torch.bfloat16
    try:
        model, proc = _load_model(model_dir, device, dtype, torch)
    except RuntimeError as load_err:
        if device == "cpu" and dtype != torch.float32:
            print(f"[studio] CPU bfloat16 load failed ({load_err}); reloading in float32", flush=True)
            dtype = torch.float32
            model, proc = _load_model(model_dir, device, dtype, torch)
        else:
            raise

    alloc_gb = _mps_allocated_gb(torch) if device == "mps" else 0.0
    dtype_name = str(dtype).replace("torch.", "")
    if device == "mps":
        print(f"[studio] lyrics writer '{writer_id}' loaded on mps ({alloc_gb:.1f} GiB)", flush=True)
    else:
        print(f"[studio] lyrics writer '{writer_id}' loaded on cpu ({dtype_name})", flush=True)
    emit("loaded", device=device, dtype=dtype_name, allocated_gb=round(alloc_gb, 2))

    raw_inputs, tok_clipped = _build_bounded_prompt(
        proc, system_prompt, user_prompt,
        MPS_MAX_INPUT_TOKENS if device == "mps" else None,
    )
    if tok_clipped:
        print(f"[studio] capped MPS lyrics prompt to {MPS_MAX_INPUT_TOKENS} tokens", flush=True)
    input_tokens = int(raw_inputs["input_ids"].shape[1])
    max_new_tokens = int(sampling.get("max_new_tokens") or 0)
    print(f"[studio] lyrics prompt: {input_tokens} tokens · budget {max_new_tokens} tokens · device {device}", flush=True)
    emit("start", input_tokens=input_tokens, max_new_tokens=max_new_tokens, device=device)

    class StreamEmitter(TextStreamer):
        def on_finalized_text(self, text, stream_end=False):
            if text:
                emit("chunk", text=text)

    def _run_generate(run_dev: str):
        dev_inputs = {k: v.to(run_dev) if hasattr(v, "to") else v for k, v in raw_inputs.items()}
        kwargs = dict(sampling)
        if stream:
            kwargs["streamer"] = StreamEmitter(proc.tokenizer, skip_prompt=True, skip_special_tokens=True)
        with torch.inference_mode():
            out = model.generate(**dev_inputs, **kwargs)
        return proc.decode(out[0][dev_inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    final_dev = device
    final_dtype = dtype_name
    try:
        text = _run_generate(device)
    except RuntimeError as gen_err:
        low_err = str(gen_err).lower()
        if device == "mps" and ("probability tensor" in low_err or "nan" in low_err):
            emit("reset")
            _empty_mps_cache(torch)
            if gpu_gb >= 20.0 and getattr(model, "dtype", None) != torch.float32:
                print("[studio] MPS bfloat16 lyrics hit NaN; switching lyrics writer to float32 on MPS", flush=True)
                model.to(dtype=torch.float32)
                final_dev, final_dtype = "mps", "float32"
            else:
                print("[studio] MPS lyrics hit NaN; falling back to float32 on CPU", flush=True)
                model.to(device="cpu", dtype=torch.float32)
                final_dev, final_dtype = "cpu", "float32"
            text = _run_generate(final_dev)
        elif device == "cpu" and dtype != torch.float32:
            emit("reset")
            print(f"[studio] CPU bfloat16 lyrics failed ({gen_err}); retrying in float32", flush=True)
            model.to(device="cpu", dtype=torch.float32)
            final_dev, final_dtype = "cpu", "float32"
            text = _run_generate("cpu")
        else:
            raise

    result = {
        "text": text,
        "device": final_dev,
        "dtype": final_dtype,
        "input_tokens": input_tokens,
    }
    out_json = req.get("out_json")
    if out_json:
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False)
    return result


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("[studio] mac_lyrics_worker: missing request json path", file=sys.stderr, flush=True)
        return 2
    try:
        with open(argv[1], encoding="utf-8") as fh:
            req = json.load(fh)
        run_job(req)
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
