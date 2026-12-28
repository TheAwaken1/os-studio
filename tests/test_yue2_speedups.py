"""Unit tests for lossless YuE2 speedups:
- verified weight-hash caching in yue2_patch.apply_yue2_hash_cache_patch
- dynamic AR KV budget in service.semantic_token_budget
- GPU-aware offload_ar in service.yue2_load_config
"""
from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1] / "app"
for p in (str(APP / "shims"), str(APP / "engine"), str(APP)):
    if p not in sys.path:
        sys.path.insert(0, p)

import service  # noqa: E402
from yue2_repo.models import yue2_patch  # noqa: E402


class Yue2SpeedupsTests(unittest.TestCase):
    def test_semantic_token_budget_trims_short_and_medium_songs_safely(self):
        # Low profile stays at 4500
        self.assertEqual(service.semantic_token_budget(4500, 1200.0), 4500)
        # Instrumentals keep full ceiling
        self.assertEqual(service.semantic_token_budget(9000, 6000.0, instrumental=True), 9000)
        # Typical 19-line (~2 min) song gets generous headroom while trimming 9000
        mid = service.semantic_token_budget(9000, 1995.0)
        self.assertGreaterEqual(mid, 5120)
        self.assertLess(mid, 6000)
        # Long 40-line song keeps full 9000
        self.assertEqual(service.semantic_token_budget(9000, 4200.0), 9000)
        # Cover uses exact score length + 45s safety margin (floored at 4500)
        self.assertEqual(service.semantic_token_budget(9000, 2400.0, score_seconds=96.0), 4500)
        long_cover = service.semantic_token_budget(9000, 5500.0, score_seconds=220.0)
        self.assertGreaterEqual(long_cover, 6625)
        self.assertLess(long_cover, 7000)

    def test_yue2_load_config_disables_offload_only_on_24gb_plus_cuda(self):
        with patch.object(service._device, "device_type", return_value="cuda"), \
             patch.object(service._device, "is_mps", return_value=False), \
             patch.object(service._device, "is_cuda", return_value=True), \
             patch.object(service._device, "total_gpu_gb", return_value=15.9):
            cfg16 = service.yue2_load_config()
        self.assertTrue(cfg16["offload_ar"])
        self.assertEqual(cfg16["memory_budget_gib"], 16)

        with patch.object(service._device, "device_type", return_value="cuda"), \
             patch.object(service._device, "is_mps", return_value=False), \
             patch.object(service._device, "is_cuda", return_value=True), \
             patch.object(service._device, "total_gpu_gb", return_value=24.0):
            cfg24 = service.yue2_load_config()
        self.assertFalse(cfg24["offload_ar"])
        self.assertEqual(cfg24["memory_budget_gib"], 24)

    def test_hash_cache_patch_caches_by_stat_and_invalidates_on_change(self):
        calls = []

        def fake_identity(path, verify=True):
            calls.append((str(path), bool(verify)))
            return {"files": {"model.safetensors": {"sha256": "abc", "bytes": 4}}, "config_sha256": "def"}

        fake_pkg = types.ModuleType("yue2")
        fake_storage = types.ModuleType("yue2.storage")
        fake_pipeline = types.ModuleType("yue2.pipeline")
        fake_storage.model_identity = fake_identity
        fake_pipeline.model_identity = fake_identity
        fake_pkg.storage = fake_storage
        fake_pkg.pipeline = fake_pipeline

        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(sys.modules, {"yue2": fake_pkg, "yue2.storage": fake_storage, "yue2.pipeline": fake_pipeline}):
            yue2_patch._HASH_MEM_CACHE.clear()
            model_dir = Path(tmp)
            weight = model_dir / "model.safetensors"
            weight.write_bytes(b"1234")
            (model_dir / "config.json").write_text("{}", encoding="utf-8")

            self.assertTrue(yue2_patch.apply_yue2_hash_cache_patch())
            self.assertIs(fake_storage.model_identity, fake_pipeline.model_identity)

            # First verify=False caches unverified entry
            r1 = fake_pipeline.model_identity(model_dir, verify=False)
            self.assertEqual(len(calls), 1)
            self.assertEqual(r1["config_sha256"], "def")

            # Subsequent verify=True MUST still run full verification
            r2 = fake_pipeline.model_identity(model_dir, verify=True)
            self.assertEqual(len(calls), 2)
            self.assertEqual(r2["config_sha256"], "def")

            # Third call (even after clearing in-memory cache -> reads disk cache) skips re-hashing
            yue2_patch._HASH_MEM_CACHE.clear()
            r3 = fake_pipeline.model_identity(model_dir, verify=True)
            self.assertEqual(len(calls), 2)
            self.assertEqual(r3["config_sha256"], "def")

            # Modifying the weight invalidates the cache and forces re-hashing
            weight.write_bytes(b"12345678")
            os.utime(weight, None)
            r4 = fake_pipeline.model_identity(model_dir, verify=True)
            self.assertEqual(len(calls), 3)
            self.assertEqual(r4["config_sha256"], "def")

    def test_fast_direct_schema_and_ui_markup_default_to_standard_cfg101(self):
        import app as studio_app
        body_default = studio_app.SongBody(lyrics="[verse]\nhi", style="pop")
        self.assertFalse(body_default.fast_direct)
        body_fast = studio_app.SongBody(lyrics="[verse]\nhi", style="pop", fast_direct=True)
        self.assertTrue(body_fast.fast_direct)

        html = (APP / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="speedMode"', html)
        self.assertIn('value="standard"', html)
        self.assertIn('value="fast"', html)

        js = (APP / "web" / "app.js").read_text(encoding="utf-8")
        self.assertIn("fast_direct:", js)
        self.assertIn('"speedMode"', js)

    def test_lyrics_load_drops_visual_encoder_and_uses_autotokenizer(self):
        import torch
        from unittest.mock import MagicMock

        class FakeInner(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.visual = torch.nn.Linear(4, 4)

        class FakeVLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = FakeInner()
                self.to_devices = []

            def to(self, *args, **kwargs):
                self.to_devices.append((args, self.model.visual))
                return self

        fake_model = FakeVLM()
        fake_rep = MagicMock()
        writer = service.library.get_writer("qwen4b")
        try:
            with patch.object(service._device, "device_type", return_value="cuda"), \
                 patch.object(service._device, "bitsandbytes_available", return_value=False), \
                 patch.object(service._device, "allocated_gb", return_value=7.5), \
                 patch.object(service.library, "writer_installed", return_value=True), \
                 patch.object(service, "_make_room"), \
                 patch("transformers.Qwen3VLForConditionalGeneration.from_pretrained", return_value=fake_model) as fp, \
                 patch("transformers.AutoTokenizer.from_pretrained", return_value=MagicMock()) as tok:
                service._load_lyrics_model(writer, fake_rep)
            self.assertTrue(fp.call_args.kwargs.get("low_cpu_mem_usage"))
            tok.assert_called_once()
            # Visual encoder was dropped BEFORE .to("cuda") was invoked
            self.assertIsNone(fake_model.model.visual)
            self.assertEqual(fake_model.to_devices, [(("cuda",), None)])
            self.assertFalse(service._lyrics_parked)
            self.assertFalse(service._lyrics_quantized)
        finally:
            service._drop_lyrics_model()

    def test_lyrics_model_parks_in_ram_and_restores_without_disk_reload(self):
        from unittest.mock import MagicMock

        fake_model = MagicMock()
        fake_rep = MagicMock()
        writer = service.library.get_writer("qwen4b")
        try:
            service._lyrics_model = fake_model
            service._lyrics_writer = "qwen4b"
            service._lyrics_parked = False
            service._lyrics_quantized = False

            # Sufficient RAM on CUDA -> parks in CPU RAM
            rich_ram = types.SimpleNamespace(total=32 * 2**30, available=14 * 2**30)
            with patch.object(service._device, "is_cuda", return_value=True), \
                 patch.object(service._device, "free_gpu_gb", return_value=14.0), \
                 patch.object(service, "_flush"), \
                 patch("psutil.virtual_memory", return_value=rich_ram):
                service._park_lyrics_model()
            self.assertTrue(service._lyrics_parked)
            self.assertIs(service._lyrics_model, fake_model)
            fake_model.to.assert_called_with("cpu")

            # Wake moves it back to CUDA without calling _load_lyrics_model
            with patch.object(service._device, "device_type", return_value="cuda"), \
                 patch.object(service._device, "allocated_gb", return_value=7.5), \
                 patch.object(service, "_make_room"):
                service._wake_lyrics_model(writer, fake_rep)
            self.assertFalse(service._lyrics_parked)
            fake_model.to.assert_called_with("cuda")

            # Low RAM -> drops instead of parking
            low_ram = types.SimpleNamespace(total=16 * 2**30, available=6 * 2**30)
            with patch.object(service._device, "is_cuda", return_value=True), \
                 patch.object(service._device, "free_gpu_gb", return_value=14.0), \
                 patch.object(service, "_flush"), \
                 patch("psutil.virtual_memory", return_value=low_ram):
                service._park_lyrics_model()
            self.assertIsNone(service._lyrics_model)
            self.assertFalse(service._lyrics_parked)
        finally:
            service._drop_lyrics_model()

    def test_lyrics_and_style_avoid_static_cache_cudagraph_tls_crash_across_threads(self):
        """Regression test: transformers' cache_implementation='static' auto-enables
        Inductor CUDA Graph Trees, which crashes with AssertionError when a subsequent
        job runs on a new worker thread (different TLS)."""
        import threading
        import torch

        seen_kwargs = []

        class FakeInputs(dict):
            def to(self, _dev):
                return self

        class FakeProc:
            def apply_chat_template(self, _chat, tokenize=False, add_generation_prompt=True):
                return "prompt"

            def __call__(self, text=None, return_tensors=None):
                return FakeInputs({"input_ids": torch.tensor([[1, 2, 3]])})

            def decode(self, _ids, skip_special_tokens=True):
                return "Name: Late Night\nStyle: English, dreamy R&B, soft female vocals, 92 BPM"

        class FakeModel:
            device = "cuda:0"
            processor = FakeProc()

            def generate(self, **kwargs):
                seen_kwargs.append(dict(kwargs))
                return torch.tensor([[1, 2, 3, 4, 5]])

        errors = []
        try:
            service._lyrics_model = FakeModel()
            service._lyrics_writer = "qwen4b"
            service._lyrics_parked = False

            def run_in_thread(fn):
                def target():
                    try:
                        fn()
                    except BaseException as exc:
                        errors.append(exc)
                t = threading.Thread(target=target)
                t.start()
                t.join()

            with patch.object(service, "_use_mac_lyrics_worker", return_value=False):
                run_in_thread(lambda: service.write_lyrics("a song about rain", writer="qwen4b"))
                run_in_thread(lambda: service.write_style("dreamy late-night R&B", engine="yue2", writer="qwen4b"))

            self.assertEqual(errors, [])
            self.assertEqual(len(seen_kwargs), 2)
            for kw in seen_kwargs:
                self.assertNotEqual(kw.get("cache_implementation"), "static")
        finally:
            service._drop_lyrics_model()


if __name__ == "__main__":
    unittest.main()
