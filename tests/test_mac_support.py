"""Tests for Apple Silicon macOS (MPS) support, hardware gates, and RAM-aware defaults."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
TOOLS = ROOT / "tools"
for p in (str(APP / "shims"), str(APP / "engine"), str(APP), str(TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import check_driver  # noqa: E402
import device  # noqa: E402
import service  # noqa: E402
from yue2_repo.nodes.yue2 import YuE2Loader  # noqa: E402


class MacSupportTests(unittest.TestCase):
    def test_check_mac_accepts_apple_silicon_16gb_plus(self):
        ok, msg = check_driver.check_mac("arm64", 16.0)
        self.assertTrue(ok)
        self.assertIn(check_driver.MAC_PASS, msg)

        ok24, msg24 = check_driver.check_mac("arm64", 24.0)
        self.assertTrue(ok24)
        self.assertIn("24 GB", msg24)

    def test_check_mac_rejects_intel_and_8gb(self):
        ok_intel, msg_intel = check_driver.check_mac("x86_64", 32.0)
        self.assertFalse(ok_intel)
        self.assertTrue(msg_intel.startswith(check_driver.FAIL))
        self.assertIn("Intel Macs", msg_intel)

        ok_8gb, msg_8gb = check_driver.check_mac("arm64", 8.0)
        self.assertFalse(ok_8gb)
        self.assertTrue(msg_8gb.startswith(check_driver.FAIL))
        self.assertIn("16 GB", msg_8gb)

    def test_launcher_metadata_and_requirements_mac(self):
        meta = json.loads((ROOT / "pinokio.json").read_text(encoding="utf-8"))
        self.assertIn("darwin", meta["platform"])
        self.assertIn("apple", meta["gpu"])
        self.assertIn("win32", meta["platform"])
        self.assertIn("linux", meta["platform"])
        self.assertIn("nvidia", meta["gpu"])

        install = (ROOT / "install.js").read_text(encoding="utf-8")
        self.assertIn("requirements-mac.txt", install)
        self.assertIn(check_driver.MAC_PASS, install)
        self.assertIn("mac_probe.py", install)

        start = (ROOT / "start.js").read_text(encoding="utf-8")
        self.assertIn("PYTORCH_ENABLE_MPS_FALLBACK", start)

        mac_reqs = (APP / "requirements-mac.txt").read_text(encoding="utf-8")
        mac_pkgs = "\n".join(
            ln.split("#", 1)[0].strip() for ln in mac_reqs.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        )
        self.assertIn("torch==2.10.0", mac_pkgs)
        self.assertNotIn("cu130", mac_pkgs)
        self.assertNotIn("bitsandbytes", mac_pkgs)
        self.assertNotIn("triton-windows", mac_pkgs)

    def test_yue2_loader_exposes_mps_device(self):
        devices = YuE2Loader.INPUT_TYPES()["required"]["device"][0]
        self.assertIn("cuda", devices)
        self.assertIn("mps", devices)
        self.assertIn("cpu", devices)

    def test_device_mps_defaults_and_oom_detection(self):
        self.assertTrue(device.is_oom(RuntimeError("MPS backend out of memory (MPS allocated: 12.0 GB)")))
        self.assertTrue(device.is_oom(RuntimeError("CUDA out of memory")))
        self.assertFalse(device.is_oom(ValueError("bad input")))

        # 16 GB Mac -> ~11.2 GB GPU budget -> low memory profile (3 min), full YuE2 model
        fake_mps_torch = mock.MagicMock()
        fake_mps_torch.cuda.is_available.return_value = False
        fake_mps_torch.backends.mps.is_available.return_value = True
        fake_mps_torch.backends.mps.is_built.return_value = True

        with mock.patch.dict(sys.modules, {"torch": fake_mps_torch}), \
             mock.patch.object(device, "total_gpu_gb", return_value=11.2):
            self.assertEqual(device.device_type(), "mps")
            self.assertEqual(service.resolve_memory("auto"), "low")
            self.assertEqual(service.resolve_song_model("auto"), "full")

        # 24 GB Mac -> ~16.8 GB GPU budget -> standard memory profile (6 min)
        with mock.patch.dict(sys.modules, {"torch": fake_mps_torch}), \
             mock.patch.object(device, "total_gpu_gb", return_value=16.8):
            self.assertEqual(service.resolve_memory("auto"), "standard")
            self.assertEqual(service.resolve_song_model("auto"), "full")


if __name__ == "__main__":
    unittest.main()
