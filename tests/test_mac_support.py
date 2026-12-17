"""Tests for Apple Silicon macOS (MLX + MPS) support, hardware gates, and RAM-aware defaults."""
from __future__ import annotations

import ast
import json
import sys
import tempfile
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
import library  # noqa: E402
import service  # noqa: E402
import yue2_mlx_worker  # noqa: E402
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
        self.assertIn("Song model ready", install)

        start = (ROOT / "start.js").read_text(encoding="utf-8")
        self.assertIn("PYTORCH_ENABLE_MPS_FALLBACK", start)

        mac_reqs = (APP / "requirements-mac.txt").read_text(encoding="utf-8")
        mac_pkgs = "\n".join(
            ln.split("#", 1)[0].strip() for ln in mac_reqs.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        )
        self.assertIn("mlx>=", mac_pkgs)
        self.assertIn("scipy==1.17.1", mac_pkgs)
        self.assertIn("torch==2.10.0", mac_pkgs)
        self.assertNotIn("cu130", mac_pkgs)
        self.assertNotIn("bitsandbytes", mac_pkgs)
        self.assertNotIn("triton-windows", mac_pkgs)

    def test_friendly_error_does_not_mislabel_dlopen_as_missing_model(self):
        import app as studio_app
        err = ImportError(
            "dlopen(/app/env/lib/python3.10/site-packages/scipy/sparse/linalg/_propack/_spropack.so): "
            "tried: '/System/Volumes/Preboot/Cryptexes/OS/...' (no such file)"
        )
        msg = studio_app.friendly_error(err)
        self.assertNotIn("A model file is missing", msg)
        self.assertIn("Python library failed to load", msg)

    def test_yue2_loader_exposes_mps_device(self):
        devices = YuE2Loader.INPUT_TYPES()["required"]["device"][0]
        self.assertIn("cuda", devices)
        self.assertIn("mps", devices)
        self.assertIn("cpu", devices)

    def test_device_mps_defaults_and_oom_detection(self):
        self.assertTrue(device.is_oom(RuntimeError("MPS backend out of memory (MPS allocated: 12.0 GB)")))
        self.assertTrue(device.is_oom(RuntimeError("CUDA out of memory")))
        self.assertFalse(device.is_oom(ValueError("bad input")))

        # 16 GB Mac -> ~11.2 GB GPU budget -> low memory profile (3 min), MLX 4-bit model
        fake_mps_torch = mock.MagicMock()
        fake_mps_torch.cuda.is_available.return_value = False
        fake_mps_torch.backends.mps.is_available.return_value = True
        fake_mps_torch.backends.mps.is_built.return_value = True

        with mock.patch.dict(sys.modules, {"torch": fake_mps_torch}), \
             mock.patch.object(device, "total_gpu_gb", return_value=11.2), \
             mock.patch.object(device, "system_ram_gb", return_value=16.0), \
             mock.patch.object(library, "mlx_song_model_installed", return_value=False):
            self.assertEqual(device.device_type(), "mps")
            self.assertEqual(service.resolve_memory("auto"), "low")
            self.assertEqual(service.resolve_song_model("auto"), "mlx-4bit")

        # 64 GB Mac -> standard memory profile (6 min), MLX 8-bit model
        with mock.patch.dict(sys.modules, {"torch": fake_mps_torch}), \
             mock.patch.object(device, "total_gpu_gb", return_value=44.8), \
             mock.patch.object(device, "system_ram_gb", return_value=64.0), \
             mock.patch.object(library, "mlx_song_model_installed", return_value=False):
            self.assertEqual(service.resolve_memory("auto"), "standard")
            self.assertEqual(service.resolve_song_model("auto"), "mlx-8bit")

    def test_mlx_memory_limits_and_worker_syntax(self):
        src = (APP / "engine" / "yue2_mlx_worker.py").read_text(encoding="utf-8")
        ast.parse(src)
        lim16 = yue2_mlx_worker.memory_limits(16.0)
        lim64 = yue2_mlx_worker.memory_limits(64.0)
        self.assertEqual(lim16["vae_tile_frames"], 512)
        self.assertEqual(lim64["vae_tile_frames"], 1024)
        self.assertLess(lim16["memory_limit_bytes"], 10 * 1024 ** 3)
        self.assertLessEqual(lim64["memory_limit_bytes"], 28 * 1024 ** 3)

    def test_mlx_generate_subprocess_progress_and_audio_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_worker = Path(tmp) / "fake_worker.py"
            fake_worker.write_text(
                "import json, sys, numpy as np, soundfile as sf\n"
                "req = json.loads(open(sys.argv[1], encoding='utf-8').read())\n"
                "print('OS_STUDIO_PROGRESS:' + json.dumps({'label': 'Loading model', 'completed': 0, 'total': 0, 'unit': ''}), flush=True)\n"
                "print('OS_STUDIO_PROGRESS:' + json.dumps({'label': 'Generating song', 'completed': 100, 'total': 4500, 'unit': 'tokens'}), flush=True)\n"
                "print('OS_STUDIO_PROGRESS:' + json.dumps({'label': 'Synthesizing audio', 'completed': 16, 'total': 32, 'unit': 'steps'}), flush=True)\n"
                "print('OS_STUDIO_PROGRESS:' + json.dumps({'label': 'Decoding audio', 'completed': 1, 'total': 1, 'unit': 'chunks'}), flush=True)\n"
                "audio = np.zeros((4800, 2), dtype=np.float32)\n"
                "sf.write(req['out_wav'], audio, 48000, subtype='FLOAT')\n"
                "open(req['out_json'], 'w', encoding='utf-8').write(json.dumps({'abc': 'X:1\\nK:C\\nCDEF|', 'sample_rate': 48000, 'info': '0.1s @48000Hz | YuE2-3B-MLX (8bit) | truncated={\\'semantic\\': False}'}))\n",
                encoding="utf-8",
            )
            stages = []
            loaded = []
            service._cancel.clear()
            audio, abc, info = service.mlx_generate(
                variant="8bit", style="English, pop", lyrics="[verse]\nhello",
                seed=42, cot="off",
                on_load=lambda: loaded.append(True),
                on_stage=lambda *a: stages.append(a),
                worker_script=str(fake_worker),
            )
            self.assertEqual(loaded, [True])
            self.assertEqual([s[0] for s in stages], ["Generating song", "Synthesizing audio", "Decoding audio"])
            self.assertEqual(audio["sample_rate"], 48000)
            self.assertEqual(tuple(audio["waveform"].shape), (1, 2, 4800))
            self.assertIn("K:C", abc)
            self.assertIn("YuE2-3B-MLX", info)

    def test_mps_lyrics_uses_eager_attention_and_retries_on_nan(self):
        import torch

        fake_model = mock.MagicMock()
        fake_model.device = "mps"
        fake_model.dtype = torch.bfloat16
        fake_rep = mock.MagicMock()
        writer = library.get_writer("qwen4b")

        with mock.patch.object(device, "device_type", return_value="mps"), \
             mock.patch.object(device, "bitsandbytes_available", return_value=False), \
             mock.patch.object(device, "allocated_gb", return_value=8.3), \
             mock.patch.object(library, "writer_installed", return_value=True), \
             mock.patch.object(service, "_make_room"), \
             mock.patch("transformers.Qwen3VLForConditionalGeneration.from_pretrained", return_value=fake_model) as fp, \
             mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=mock.MagicMock()):
            service._load_lyrics_model(writer, fake_rep)
            self.assertEqual(fp.call_args.kwargs.get("attn_implementation"), "eager")

        # Verify write_lyrics recovers from MPS multinomial NaN by promoting to float32
        calls = {"n": 0}
        fake_proc = mock.MagicMock()
        fake_proc.apply_chat_template.return_value = "prompt"
        fake_proc.tokenizer = mock.MagicMock()

        class FakeInputs(dict):
            def to(self, _dev):
                return self

        fake_inputs = FakeInputs({"input_ids": torch.tensor([[1, 2, 3]])})
        fake_proc.return_value = fake_inputs
        fake_proc.decode.return_value = "[verse]\nline 1\nline 2\nline 3\nline 4"
        fake_model.processor = fake_proc

        def fake_generate(**_kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("probability tensor contains either `inf`, `nan` or element < 0")
            return torch.tensor([[1, 2, 3, 4, 5]])

        fake_model.generate.side_effect = fake_generate
        fake_mps_torch = mock.MagicMock(wraps=torch)
        fake_mps_torch.float32 = torch.float32
        fake_mps_torch.bfloat16 = torch.bfloat16
        fake_mps_torch.device = torch.device
        fake_mps_torch.cuda.is_available.return_value = False
        fake_mps_torch.backends.mps.is_available.return_value = True

        service._lyrics_model = fake_model
        service._lyrics_writer = "qwen4b"
        try:
            with mock.patch.dict(sys.modules, {"torch": fake_mps_torch}), \
                 mock.patch.object(device, "total_gpu_gb", return_value=107.5), \
                 mock.patch.object(device, "empty_cache"):
                out = service.write_lyrics("test idea", writer="qwen4b", structure=["verse"], lines=4)
            self.assertEqual(calls["n"], 2)
            fake_model.to.assert_any_call(dtype=torch.float32)
            self.assertIn("[verse]", out)
        finally:
            service._lyrics_model = None
            service._lyrics_writer = None

    def test_voice_modules_avoid_mps_float64_and_hardcoded_cuda_autocast(self):
        rmvpe_src = (APP / "engine" / "song_voice" / "seed-vc" / "modules" / "rmvpe.py").read_text(encoding="utf-8")
        self.assertIn("return f0.astype(np.float32)", rmvpe_src)
        self.assertIn("torch.from_numpy(f0s).float().to(self.device)", rmvpe_src)

        node_src = (APP / "engine" / "song_voice" / "song_voice_node.py").read_text(encoding="utf-8")
        self.assertNotIn("infer_from_audio(ref_16k[0], thred=0.03)).to(device)", node_src)
        self.assertNotIn("infer_from_audio(src_16k[0], thred=0.03)).to(device)", node_src)

        roformer_src = (APP / "engine" / "song_voice" / "roformer.py").read_text(encoding="utf-8")
        self.assertNotIn('autocast("cuda",', roformer_src)
        self.assertNotIn("scatter_add_(2, scatter_idx, masks_c)", roformer_src)

    def test_mel_band_roformer_real_scatter_matches_complex(self):
        import torch
        from einops import repeat
        from song_voice.roformer import MelBandRoformer

        torch.manual_seed(0)
        model = MelBandRoformer(
            dim=16, depth=1, stereo=True, num_stems=1,
            time_transformer_depth=1, freq_transformer_depth=1,
            num_bands=8, dim_head=8, heads=2,
            stft_n_fft=256, stft_hop_length=128, stft_win_length=256,
            sample_rate=44100,
        ).eval()
        audio = torch.randn(1, 2, 1024)
        with torch.no_grad():
            out = model(audio)
        self.assertEqual(tuple(out.shape), (1, 1, 2, 1024))
        self.assertTrue(torch.isfinite(out).all().item())

        # Bit-exact parity between float32 real/imag scatter_add_ and complex scatter_add_
        b, n, f_bands, t = 1, 1, model.freq_indices.shape[0], 9
        f_total = model.num_bands_per_freq.shape[0] * 2
        masks = torch.randn(b, n, f_bands, t, 2)
        idx_c = repeat(model.freq_indices, "f -> b n f t", b=b, n=n, t=t)
        ref = torch.zeros((b, n, f_total, t), dtype=torch.complex64).scatter_add_(
            2, idx_c, torch.view_as_complex(masks.contiguous())
        )
        idx_ri = repeat(model.freq_indices, "f -> b n f t c", b=b, n=n, t=t, c=2)
        got_ri = torch.zeros((b, n, f_total, t, 2), dtype=torch.float32).scatter_add_(2, idx_ri, masks)
        got = torch.view_as_complex(got_ri)
        self.assertTrue(torch.equal(ref, got))

    def test_mac_lyrics_worker_syntax_and_crash_detection(self):
        import mac_lyrics_worker

        src = (APP / "engine" / "mac_lyrics_worker.py").read_text(encoding="utf-8")
        ast.parse(src)

        short, clipped = mac_lyrics_worker.clip_user_prompt("midnight drive")
        self.assertEqual(short, "midnight drive")
        self.assertFalse(clipped)

        long_txt, clipped2 = mac_lyrics_worker.clip_user_prompt("a" * 9000, max_chars=200)
        self.assertTrue(clipped2)
        self.assertLessEqual(len(long_txt), 200)
        self.assertTrue(long_txt.endswith("[...truncated]"))

        self.assertTrue(service._is_mps_worker_crash(-6, []))
        self.assertTrue(service._is_mps_worker_crash(134, []))
        self.assertTrue(service._is_mps_worker_crash(1, [
            "MPSNDArray.mm:788: failed assertion `[MPSTemporaryNDArray initWithDevice:descriptor:] Error: total bytes of NDArray > 2**32'"
        ]))
        self.assertFalse(service._is_mps_worker_crash(1, ["ValueError: bad prompt"]))

    def test_mac_lyrics_worker_recovers_from_mps_abort_and_sticks_to_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "devices.txt"
            fake_worker = Path(tmp) / "fake_lyrics_worker.py"
            fake_worker.write_text(
                "import json, sys\n"
                "req = json.loads(open(sys.argv[1], encoding='utf-8').read())\n"
                f"open({str(log_file)!r}, 'a', encoding='utf-8').write(req['device'] + '\\n')\n"
                "if req['device'] == 'mps':\n"
                "    print('OS_STUDIO_LYRICS:' + json.dumps({'event': 'start', 'device': 'mps'}), flush=True)\n"
                "    print('OS_STUDIO_LYRICS:' + json.dumps({'event': 'chunk', 'text': 'partial '}), flush=True)\n"
                "    print(\"MPSNDArray.mm:788: failed assertion '[MPSTemporaryNDArray initWithDevice:descriptor:] Error: total bytes of NDArray > 2**32'\", flush=True)\n"
                "    sys.exit(134)\n"
                "print('OS_STUDIO_LYRICS:' + json.dumps({'event': 'start', 'device': 'cpu'}), flush=True)\n"
                "print('OS_STUDIO_LYRICS:' + json.dumps({'event': 'chunk', 'text': '[verse]\\nline one\\n'}), flush=True)\n"
                "print('OS_STUDIO_LYRICS:' + json.dumps({'event': 'chunk', 'text': 'line two\\n'}), flush=True)\n"
                "open(req['out_json'], 'w', encoding='utf-8').write(json.dumps({'text': '[verse]\\nline one\\nline two', 'device': 'cpu'}))\n",
                encoding="utf-8",
            )
            partials: list[str] = []
            fake_rep = mock.MagicMock()
            writer = library.get_writer("qwen4b")
            prev_force = service._mac_lyrics_force_cpu
            service._mac_lyrics_force_cpu = False
            service._cancel.clear()
            try:
                with mock.patch.object(device, "is_mps", return_value=True), \
                     mock.patch.object(device, "bitsandbytes_available", return_value=False), \
                     mock.patch.object(device, "total_gpu_gb", return_value=48.0), \
                     mock.patch.object(device, "system_ram_gb", return_value=64.0), \
                     mock.patch.object(library, "writer_installed", return_value=True), \
                     mock.patch.object(service, "_make_room"):
                    out1 = service._run_mac_lyrics_worker(
                        writer, "sys", "idea", {"max_new_tokens": 128}, fake_rep,
                        on_text=partials.append, worker_script=str(fake_worker),
                    )
                    self.assertIn("line one", out1)
                    self.assertTrue(service._mac_lyrics_force_cpu)
                    self.assertIn("", partials)  # cleared partial text before CPU retry

                    # Second call must skip MPS and go straight to CPU
                    out2 = service._run_mac_lyrics_worker(
                        writer, "sys", "idea 2", {"max_new_tokens": 128}, fake_rep,
                        on_text=partials.append, worker_script=str(fake_worker),
                    )
                    self.assertIn("line two", out2)
                devices = log_file.read_text(encoding="utf-8").splitlines()
                self.assertEqual(devices, ["mps", "cpu", "cpu"])
            finally:
                service._mac_lyrics_force_cpu = prev_force


if __name__ == "__main__":
    unittest.main()
