"""Shared GPU/device and memory helpers across CUDA (Windows/Linux) and Apple Silicon MPS (macOS).

Kept lightweight on import: torch is imported lazily so `app.py` and `library.py`
can import this module without paying PyTorch startup cost until needed.
"""
from __future__ import annotations

import gc
import os
import platform
import subprocess
import sys

_APPLE_CHIP_CACHE: list[str] = []
_BNB_CACHE: list[bool] = []


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


def system_ram_gb() -> float:
    """Total physical system RAM in GiB."""
    try:
        import psutil
        return float(psutil.virtual_memory().total) / (2 ** 30)
    except Exception:
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and size > 0:
            return float(pages * size) / (2 ** 30)
    except (AttributeError, OSError, ValueError):
        pass
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "hw.memsize"],
                                 capture_output=True, text=True, timeout=5).stdout.strip()
            if out.isdigit():
                return float(int(out)) / (2 ** 30)
        except Exception:
            pass
    return 0.0


def available_ram_gb() -> float:
    """Available physical system RAM in GiB."""
    try:
        import psutil
        return float(psutil.virtual_memory().available) / (2 ** 30)
    except Exception:
        return max(0.0, system_ram_gb() * 0.6)


def macos_version() -> str:
    """macOS version string (e.g. '14.6.1' or '15.3'), empty on non-macOS."""
    if sys.platform != "darwin":
        return ""
    try:
        return str(platform.mac_ver()[0] or "").strip()
    except Exception:
        return ""


def apple_chip_name() -> str:
    """Human-readable Apple Silicon chip name (e.g. 'Apple M3 Pro'), cached."""
    if _APPLE_CHIP_CACHE:
        return _APPLE_CHIP_CACHE[0]
    name = "Apple Silicon"
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True, timeout=5).stdout.strip()
            if out:
                name = out
        except Exception:
            pass
    _APPLE_CHIP_CACHE.append(name)
    return name


def is_cuda() -> bool:
    import torch
    return bool(torch.cuda.is_available())


def is_mps() -> bool:
    import torch
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available() and mps.is_built())


def is_gpu() -> bool:
    return is_cuda() or is_mps()


def device_type() -> str:
    """Best compute backend: 'cuda', then 'mps', then 'cpu'."""
    if is_cuda():
        return "cuda"
    if is_mps():
        return "mps"
    return "cpu"


def torch_device():
    import torch
    return torch.device(device_type())


def mps_allocated_gb() -> float:
    import torch
    if not is_mps():
        return 0.0
    fn = getattr(torch.mps, "current_allocated_memory", None)
    if fn is not None:
        try:
            return float(fn()) / (2 ** 30)
        except Exception:
            pass
    return 0.0


def allocated_gb() -> float:
    import torch
    if is_cuda():
        return float(torch.cuda.memory_allocated()) / (2 ** 30)
    if is_mps():
        return mps_allocated_gb()
    return 0.0


def total_gpu_gb() -> float:
    """Usable GPU memory budget in GiB.

    NVIDIA returns dedicated VRAM. Apple Silicon unified memory grants Metal
    roughly 70% of total RAM (e.g. 16 GB -> ~11.2 GB, 24 GB -> ~16.8 GB).
    """
    import torch
    if is_cuda():
        return float(torch.cuda.get_device_properties(0).total_memory) / (2 ** 30)
    if is_mps():
        fn = getattr(torch.mps, "recommended_max_memory", None)
        if fn is not None:
            try:
                val = float(fn()) / (2 ** 30)
                if val > 0:
                    return val
            except Exception:
                pass
        ram = system_ram_gb()
        return ram * 0.70 if ram > 0 else 11.0
    return 99.0


def free_gpu_gb() -> float:
    """Estimated free GPU memory in GiB."""
    import torch
    if is_cuda():
        return float(torch.cuda.mem_get_info()[0]) / (2 ** 30)
    if is_mps():
        budget_left = max(0.0, total_gpu_gb() - mps_allocated_gb())
        avail = available_ram_gb()
        return min(budget_left, avail) if avail > 0 else budget_left
    return 99.0


def empty_cache() -> None:
    """Collect Python garbage and ask the active GPU backend to release cached blocks."""
    import torch
    gc.collect()
    if is_cuda():
        torch.cuda.empty_cache()
    elif is_mps():
        fn = getattr(torch.mps, "empty_cache", None)
        if fn is not None:
            try:
                fn()
            except Exception:
                pass


def gpu_name() -> str:
    import torch
    if is_cuda():
        return str(torch.cuda.get_device_name(0))
    if is_mps():
        return f"{apple_chip_name()} (MPS)"
    return "CPU"


def gpu_status() -> dict:
    """Status dictionary surfaced in /api/state for the header hardware badge."""
    import torch
    if is_cuda():
        free, total = torch.cuda.mem_get_info()
        return {
            "available": True,
            "backend": "cuda",
            "name": torch.cuda.get_device_name(0),
            "total_gb": round(total / 2 ** 30, 1),
            "used_gb": round((total - free) / 2 ** 30, 1),
        }
    if is_mps():
        total = total_gpu_gb()
        used = mps_allocated_gb()
        return {
            "available": True,
            "backend": "mps",
            "name": f"{apple_chip_name()} (MPS)",
            "total_gb": round(total, 1),
            "used_gb": round(used, 1),
            "ram_gb": round(system_ram_gb(), 1),
            "macos_version": macos_version(),
        }
    return {"available": False, "backend": "cpu"}


def is_oom(exc: BaseException) -> bool:
    """True when an exception indicates GPU memory exhaustion (CUDA or Metal/MPS)."""
    msg = str(exc).lower()
    name = type(exc).__name__
    return (
        name == "OutOfMemoryError"
        or "out of memory" in msg
        or "mps backend out of memory" in msg
        or "metal" in msg and "memory" in msg
    )


def bitsandbytes_available() -> bool:
    """bitsandbytes 4-bit/8-bit GPU quantization is only supported on NVIDIA CUDA."""
    if _BNB_CACHE:
        return _BNB_CACHE[0]
    ok = False
    if is_cuda():
        try:
            import bitsandbytes  # noqa: F401
            ok = True
        except Exception:
            ok = False
    _BNB_CACHE.append(ok)
    return ok
