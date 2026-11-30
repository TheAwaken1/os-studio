"""Quick Mac beta diagnostic script for testers.

Run inside the app's Python environment:
    python ../tools/mac_probe.py

Prints chip, macOS version, unified memory, PyTorch/MPS tensor + STFT sanity
checks, ffmpeg, whisperx, and installed model status so a tester can share
a single clean report if anything behaves unexpectedly.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import platform
import shutil
import sys

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))


def main() -> int:
    print("=== OS Studio Mac Diagnostic ===", flush=True)
    print(f"Platform : {platform.platform()} ({sys.platform} / {platform.machine()})", flush=True)
    print(f"Python   : {sys.version.split()[0]}", flush=True)
    print(f"FFmpeg   : {shutil.which('ffmpeg') or 'MISSING'}", flush=True)
    print(f"MPS_FALLBACK: {os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '(unset)')}", flush=True)

    import device
    import torch

    print(f"PyTorch  : {torch.__version__}", flush=True)
    print(f"Backend  : {device.device_type()} | GPU: {device.gpu_name()}", flush=True)
    print(f"RAM      : {device.system_ram_gb():.1f} GiB total | {device.available_ram_gb():.1f} GiB available", flush=True)
    print(f"GPU cap  : {device.total_gpu_gb():.1f} GiB usable budget", flush=True)

    try:
        import mlx.core as mx
        metal_ok = mx.metal.is_available() if hasattr(mx, "metal") and hasattr(mx.metal, "is_available") else True
        a = mx.random.normal((64, 64))
        b = a @ a.T
        mx.eval(b)
        print(f"MLX      : {getattr(mx, '__version__', 'installed')} | Metal: {'OK' if metal_ok else 'UNAVAILABLE'} | matmul: OK", flush=True)
    except Exception as exc:
        print(f"MLX      : FAILED ({exc})", flush=True)

    if device.is_mps():
        for dtype_name, dt in (("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16)):
            try:
                a = torch.randn((64, 64), device="mps", dtype=dt)
                b = a @ a.T
                torch.mps.synchronize()
                ok = bool(torch.isfinite(b.float()).all().item())
                print(f"MPS matmul ({dtype_name}): {'OK' if ok else 'NON-FINITE'}", flush=True)
            except Exception as exc:
                print(f"MPS matmul ({dtype_name}): FAILED ({exc})", flush=True)
        try:
            w = torch.randn((1, 44100), device="mps", dtype=torch.float32)
            win = torch.hann_window(1024, device="mps")
            stft = torch.stft(w, n_fft=1024, hop_length=256, window=win, return_complex=True)
            torch.mps.synchronize()
            print(f"MPS STFT : OK ({tuple(stft.shape)})", flush=True)
        except Exception as exc:
            print(f"MPS STFT : FAILED ({exc})", flush=True)

    missing = []
    for pkg in ("fastapi", "uvicorn", "transformers", "soundfile", "lameenc", "librosa", "torchsde", "whisperx"):
        try:
            importlib.import_module(pkg)
        except Exception as exc:
            missing.append(f"{pkg}: {exc}")
    print(f"Imports  : {'ALL OK' if not missing else '; '.join(missing)}", flush=True)

    try:
        import library
        print(f"Models   : {library.MODELS_DIR}", flush=True)
        for item in library.model_check():
            print(f"  - {item['name']}: {'installed' if item['ok'] else 'missing'} ({item['path']})", flush=True)
    except Exception as exc:
        print(f"Models   : check failed ({exc})", flush=True)

    print("=== End Diagnostic ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
