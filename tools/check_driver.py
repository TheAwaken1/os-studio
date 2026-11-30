"""Stop the install early when the hardware cannot run OS Studio.

- Windows / Linux: OS Studio's PyTorch build (torch 2.10 + CUDA 13.0) covers
  RTX 20, 30, 40 and 50 series cards, requiring NVIDIA driver 580 or newer.
- macOS (beta): requires Apple Silicon (arm64, M1 or newer) with at least
  16 GB of unified memory. Intel Macs are rejected before downloading models.

install.js watches for the marker lines printed below.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys

MIN_DRIVER = 580
MIN_MAC_RAM_GB = 15.0   # 16 GB Macs report ~16.0 GiB (allow slight rounding margin)
FAIL = "OS Studio can't install:"
PASS = "NVIDIA driver check passed"
MAC_PASS = "Apple Silicon check passed"


def find_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    for path in (os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe"),
                 "/usr/lib/wsl/lib/nvidia-smi", "/usr/bin/nvidia-smi"):
        if os.path.isfile(path):
            return path
    return None


def driver_major(text: str) -> int | None:
    """'617.42' (Windows) or '580.65.06' (Linux) -> 617 / 580."""
    match = re.search(r"(\d+)\.\d+", text or "")
    return int(match.group(1)) if match else None


def update_hint() -> str:
    if sys.platform == "win32":
        return ("Update it from https://www.nvidia.com/en-us/drivers/ "
                "(or the NVIDIA App), restart the PC, then press Install again.")
    return ("Install driver 580 or newer (on Ubuntu: sudo ubuntu-drivers install, or "
            "https://www.nvidia.com/en-us/drivers/), reboot, then press Install again.")


def check(version_text: str | None) -> tuple[bool, str]:
    if version_text is None:
        return False, (f"{FAIL} no NVIDIA driver was found (nvidia-smi is missing). "
                       "OS Studio needs an NVIDIA graphics card (RTX 20 series or newer) "
                       "with driver 580 or newer. " + update_hint())
    major = driver_major(version_text)
    if major is None:
        return True, f"{PASS} (could not read the driver version '{version_text.strip()}'; continuing)"
    if major < MIN_DRIVER:
        return False, (f"{FAIL} your NVIDIA driver is version {version_text.strip()}, and OS Studio "
                       f"needs {MIN_DRIVER} or newer (its CUDA 13 build requires it). " + update_hint())
    return True, f"{PASS}: driver {version_text.strip()} (needs {MIN_DRIVER}+)"


def read_mac_ram_gb() -> float | None:
    try:
        out = subprocess.run(["sysctl", "-n", "hw.memsize"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        if out.isdigit():
            return int(out) / (2 ** 30)
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and size > 0:
            return (pages * size) / (2 ** 30)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def check_mac(machine: str, ram_gb: float | None) -> tuple[bool, str]:
    arch = (machine or "").strip().lower()
    if arch not in ("arm64", "aarch64"):
        return False, (f"{FAIL} Intel Macs ({machine or 'x86_64'}) are not supported. "
                       "OS Studio on macOS requires an Apple Silicon Mac (M1 or newer) with 16 GB+ unified memory.")
    if ram_gb is not None and ram_gb < MIN_MAC_RAM_GB:
        return False, (f"{FAIL} OS Studio needs at least 16 GB of unified memory on Apple Silicon "
                       f"(detected {ram_gb:.0f} GB).")
    mem_note = f"{ram_gb:.0f} GB unified memory" if ram_gb is not None else "unified memory"
    return True, f"{MAC_PASS}: Apple Silicon ({machine}), {mem_note} (macOS beta)"


def read_driver() -> str | None:
    smi = find_nvidia_smi()
    if not smi:
        return None
    try:
        out = subprocess.run([smi, "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    return lines[0] if out.returncode == 0 and lines else None


def main() -> int:
    if sys.platform == "darwin":
        ok, message = check_mac(platform.machine(), read_mac_ram_gb())
    else:
        ok, message = check(read_driver())
    print(message, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
