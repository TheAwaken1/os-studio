"""Unit tests for ACE Music v1 Flash model discovery, API validation, and HTTP controller."""
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

APP = Path(__file__).resolve().parents[1] / "app"
for p in (str(APP / "shims"), str(APP / "engine"), str(APP)):
    if p not in sys.path:
        sys.path.insert(0, p)

import acemusic_flash  # noqa: E402
import library  # noqa: E402


class AceMusicFlashTests(unittest.TestCase):
    def test_song_models_includes_acemusic_flash(self):
        models = library.song_models()
        ids = [m["id"] for m in models]
        self.assertIn("acemusic-flash", ids)
        spec = library.get_song_model("acemusic-flash")
        self.assertEqual(spec["kind"], "acemusic")
        self.assertEqual(spec["vram_gb"], 8.0)
        # Never picked by Auto
        self.assertNotEqual(library.pick_song_model(24.0), "acemusic-flash")
        self.assertNotEqual(library.pick_mac_song_model(32.0), "acemusic-flash")

    def test_is_installed_requires_binary_and_three_model_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(acemusic_flash.models_installed(tmp))
            mdir = Path(acemusic_flash.models_path(tmp))
            for sub in ("lm-int8", "dit", "decoder"):
                (mdir / sub).mkdir(parents=True, exist_ok=True)
                (mdir / sub / "config.json").write_text("{}", encoding="utf-8")
            self.assertTrue(acemusic_flash.models_installed(tmp))
            bin_path = Path(acemusic_flash.managed_binary_path(tmp))
            bin_path.parent.mkdir(parents=True, exist_ok=True)
            bin_path.write_bytes(b"bin")
            self.assertTrue(acemusic_flash.is_installed(tmp))

    def test_models_installed_recognizes_mlx_and_fp8_lm_folders(self):
        for lm_dir in ("lm-mlx-4bit", "lm-mlx-8bit", "lm-fp8", "lm-mxfp8"):
            with tempfile.TemporaryDirectory() as tmp:
                mdir = Path(acemusic_flash.models_path(tmp))
                for sub in (lm_dir, "dit", "decoder"):
                    (mdir / sub).mkdir(parents=True, exist_ok=True)
                    (mdir / sub / "config.json").write_text("{}", encoding="utf-8")
                self.assertTrue(acemusic_flash.models_installed(tmp), lm_dir)
                bin_path = Path(acemusic_flash.managed_binary_path(tmp))
                bin_path.parent.mkdir(parents=True, exist_ok=True)
                bin_path.write_bytes(b"bin")
                with patch.object(library, "MODELS_DIR", tmp):
                    self.assertTrue(library.acemusic_flash_installed(), lm_dir)

    def test_install_binary_upgrades_outdated_version_and_falls_back_offline(self):
        import urllib.error
        import zipfile
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(acemusic_flash.managed_binary_path(tmp))
            bin_path.parent.mkdir(parents=True, exist_ok=True)
            bin_path.write_bytes(b"old-bin")

            # Up-to-date binary is reused without downloading.
            with patch.object(acemusic_flash, "binary_version", return_value=(0, 3, 0)), \
                 patch.object(acemusic_flash, "_download_file") as dl:
                got = acemusic_flash.install_binary(tmp)
                self.assertEqual(got, str(bin_path))
                dl.assert_not_called()

            # Outdated binary falls back cleanly when offline.
            with patch.object(acemusic_flash, "binary_version", return_value=(0, 1, 0)), \
                 patch.object(acemusic_flash, "stop_service"), \
                 patch.object(acemusic_flash, "_download_file", side_effect=urllib.error.URLError("offline")):
                got = acemusic_flash.install_binary(tmp)
                self.assertEqual(got, str(bin_path))
                self.assertEqual(bin_path.read_bytes(), b"old-bin")

            # Outdated binary is replaced when download succeeds.
            exe_name = bin_path.name
            zbuf = io.BytesIO()
            with zipfile.ZipFile(zbuf, "w") as zf:
                zf.writestr(exe_name, b"new-bin-030")
            archive_bytes = zbuf.getvalue()
            sha_text = hashlib.sha256(archive_bytes).hexdigest() + "  acemusic-windows-amd64.zip\n"

            def fake_download(url, dest):
                Path(dest).write_bytes(sha_text.encode("utf-8") if url.endswith(".sha256") else archive_bytes)

            with patch.object(acemusic_flash, "_release_asset_name", return_value="acemusic-windows-amd64.zip"), \
                 patch.object(acemusic_flash, "binary_version", side_effect=[(0, 1, 0), (0, 3, 0)]), \
                 patch.object(acemusic_flash, "stop_service") as stop_mock, \
                 patch.object(acemusic_flash, "_download_file", side_effect=fake_download):
                got = acemusic_flash.install_binary(tmp)
                self.assertEqual(got, str(bin_path))
                self.assertEqual(bin_path.read_bytes(), b"new-bin-030")
                stop_mock.assert_called_once()

    def test_ensure_installed_reruns_setup_on_version_change_and_pins_model_flash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(acemusic_flash.acemusic_root(tmp))
            root.mkdir(parents=True, exist_ok=True)
            (root / ".setup_ok").write_text("ok\n", encoding="utf-8")
            fake_bin = acemusic_flash.managed_binary_path(tmp)
            ran = []

            def fake_run(cmd, env, check_cancel=None, label="ACE-Flash"):
                ran.append(cmd)
                return ""

            with patch.object(acemusic_flash, "install_binary", return_value=fake_bin), \
                 patch.object(acemusic_flash, "binary_version", return_value=(0, 3, 0)), \
                 patch.object(acemusic_flash, "_run_cli", side_effect=fake_run):
                acemusic_flash.ensure_installed(tmp)

            self.assertEqual(ran[0], [fake_bin, "setup", "--model", "flash"])
            self.assertEqual(ran[1][:4], [fake_bin, "download", "--model", "flash"])
            self.assertEqual((root / ".setup_ok").read_text(encoding="utf-8").strip(), "ok:0.3.0")

            # Second run with same version skips setup.
            ran.clear()
            for sub in ("lm-int8", "dit", "decoder"):
                p = Path(acemusic_flash.models_path(tmp)) / sub
                p.mkdir(parents=True, exist_ok=True)
                (p / "config.json").write_text("{}", encoding="utf-8")
            with patch.object(acemusic_flash, "install_binary", return_value=fake_bin), \
                 patch.object(acemusic_flash, "binary_version", return_value=(0, 3, 0)), \
                 patch.object(acemusic_flash, "_run_cli", side_effect=fake_run):
                acemusic_flash.ensure_installed(tmp)
            self.assertEqual(ran, [])

    def test_ensure_installed_omits_model_flag_for_v01_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = acemusic_flash.managed_binary_path(tmp)
            ran = []
            with patch.object(acemusic_flash, "install_binary", return_value=fake_bin), \
                 patch.object(acemusic_flash, "binary_version", return_value=(0, 1, 0)), \
                 patch.object(acemusic_flash, "_run_cli", side_effect=lambda cmd, **kw: ran.append(cmd) or ""):
                acemusic_flash.ensure_installed(tmp)
            self.assertEqual(ran[0], [fake_bin, "setup"])
            self.assertEqual(ran[1][:2], [fake_bin, "download"])
            self.assertNotIn("--model", ran[1])

    def test_cli_env_strips_inherited_uv_vars(self):
        with patch.dict(os.environ, {"UV_PYTHON_PREFERENCE": "only-managed", "KEEP_ME": "1"}):
            env = acemusic_flash._cli_env()
        self.assertNotIn("UV_PYTHON_PREFERENCE", env)
        self.assertEqual(env.get("KEEP_ME"), "1")
        self.assertEqual(env.get("NO_COLOR"), "1")

    def test_generate_streams_events_fetches_flac_and_stops_service(self):
        # Build a valid 0.25 s 48 kHz stereo FLAC in memory
        buf = io.BytesIO()
        sf.write(buf, np.zeros((12000, 2), dtype=np.float32), 48000, format="FLAC")
        flac_bytes = buf.getvalue()

        seen_payloads = []
        stages = []
        stopped = []

        def fake_http_json(url, body=None, timeout=30.0):
            if url.endswith("/api/sessions") and body is not None:
                seen_payloads.append(body)
                return {"id": "abc1234567890", "status": "running", "options": {"seed": body["seed"]}}
            if "/events" in url:
                return {
                    "status": "complete",
                    "events": [
                        {"seq": 1, "event": "metadata", "metadata": {"bpm": 100, "keyscale": "A minor", "duration": 30}},
                        {"seq": 2, "event": "lm_progress", "stage": "music", "tokens": 250},
                        {"seq": 3, "event": "abc_final", "text": "X:1\nK:Am\nA2 B2|\n"},
                        {"seq": 4, "event": "audio", "start": 0, "end": 12000, "sample_rate": 48000},
                    ],
                }
            raise AssertionError(f"unexpected url: {url}")

        class FakeResp:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def read(self):
                return flac_bytes

        with patch.object(acemusic_flash, "start_service", return_value="http://127.0.0.1:23771"), \
             patch.object(acemusic_flash, "stop_service", side_effect=lambda: stopped.append(True)), \
             patch.object(acemusic_flash, "_http_json", side_effect=fake_http_json), \
             patch("urllib.request.urlopen", return_value=FakeResp()):
            audio, abc, info = acemusic_flash.generate(
                models_dir="unused",
                style="English, R&B, 90 BPM",
                lyrics="[Verse]\nHello world",
                seed=42,
                cot="melody",
                max_seconds=180.0,
                instrumental=False,
                on_stage=lambda label, done, total, unit: stages.append(label),
                release_after=True,
            )

        self.assertEqual(len(seen_payloads), 1)
        self.assertTrue(seen_payloads[0]["abc"])
        self.assertEqual(seen_payloads[0]["lyrics"], "[Verse]\nHello world")
        self.assertEqual(audio["sample_rate"], 48000)
        self.assertEqual(tuple(audio["waveform"].shape), (1, 2, 12000))
        self.assertIn("X:1", abc)
        self.assertIn("ACE Music v1 Flash", info)
        self.assertIn("Generating song", stages)
        self.assertIn("Decoding audio", stages)
        self.assertEqual(stopped, [True])

    def test_generate_sends_explicit_abc_false_when_cot_off_and_can_keep_warm(self):
        buf = io.BytesIO()
        sf.write(buf, np.zeros((12000, 2), dtype=np.float32), 48000, format="FLAC")
        flac_bytes = buf.getvalue()
        seen_payloads = []
        stopped = []

        def fake_http_json(url, body=None, timeout=30.0):
            if url.endswith("/api/sessions") and body is not None:
                seen_payloads.append(body)
                return {"id": "fast1234567890", "status": "running", "options": {"seed": body["seed"]}}
            if "/events" in url:
                return {"status": "complete", "events": []}
            raise AssertionError(f"unexpected url: {url}")

        class FakeResp:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def read(self):
                return flac_bytes

        with patch.object(acemusic_flash, "start_service", return_value="http://127.0.0.1:23771"), \
             patch.object(acemusic_flash, "stop_service", side_effect=lambda: stopped.append(True)), \
             patch.object(acemusic_flash, "_http_json", side_effect=fake_http_json), \
             patch("urllib.request.urlopen", return_value=FakeResp()):
            acemusic_flash.generate(
                models_dir="unused",
                style="English, rock, 130 BPM",
                lyrics="[Verse]\nFast song",
                seed=7,
                cot="off",
                release_after=False,
            )

        self.assertEqual(len(seen_payloads), 1)
        self.assertIs(seen_payloads[0]["abc"], False)
        self.assertIs(seen_payloads[0]["music"], True)
        self.assertEqual(stopped, [])

    def test_song_models_includes_acemusic_hybrid_and_auto_skips_it(self):
        models = library.song_models()
        ids = [m["id"] for m in models]
        self.assertIn("acemusic-flash-yue2", ids)
        spec = library.get_song_model("acemusic-flash-yue2")
        self.assertEqual(spec["kind"], "acemusic_yue2")
        self.assertNotEqual(library.pick_song_model(24.0), "acemusic-flash-yue2")
        self.assertNotEqual(library.pick_mac_song_model(32.0), "acemusic-flash-yue2")

    def test_extract_music_tokens_and_generate_codes_releases_service(self):
        with tempfile.TemporaryDirectory() as tmp:
            sess_id = "deadbeef1234567890"
            sess_dir = Path(acemusic_flash.out_path(tmp)) / "versions" / sess_id
            sess_dir.mkdir(parents=True, exist_ok=True)
            meta = {"state": {"music_tokens": [47, 1024, 32745]}}
            np.savez(sess_dir / "compute-test.npz", metadata=np.array(json.dumps(meta)))

            self.assertEqual(acemusic_flash.extract_music_tokens(tmp, sess_id), [47, 1024, 32745])

            stopped = []

            def fake_http_json(url, body=None, timeout=30.0):
                if url.endswith("/api/sessions") and body is not None:
                    return {"id": sess_id, "status": "running", "options": {"seed": body["seed"]}}
                if "/events" in url:
                    return {
                        "status": "complete",
                        "events": [
                            {"seq": 1, "event": "metadata", "metadata": {"bpm": 96, "keyscale": "C minor", "duration": 110}},
                            {"seq": 2, "event": "lm_progress", "stage": "music", "tokens": 3},
                        ],
                    }
                raise AssertionError(f"unexpected url: {url}")

            with patch.object(acemusic_flash, "start_service", return_value="http://127.0.0.1:23771"), \
                 patch.object(acemusic_flash, "stop_service", side_effect=lambda: stopped.append(True)), \
                 patch.object(acemusic_flash, "_http_json", side_effect=fake_http_json):
                codes, abc, fmeta = acemusic_flash.generate_codes(
                    models_dir=tmp,
                    style="English, rap, 96 BPM",
                    lyrics="[verse]\nTest",
                    seed=99,
                )

            self.assertEqual(codes, [47, 1024, 32745])
            self.assertEqual(abc, "")
            self.assertEqual(fmeta["bpm"], 96)
            self.assertEqual(fmeta["tokens"], 3)
            self.assertEqual(stopped, [True])

    def test_comfy_yue2_tokenizer_accepts_external_audio_codes(self):
        from comfy.text_encoders import yue2 as comfy_yue2

        class FakeTok:
            def encode(self, _text):
                return type("Enc", (), {"ids": [1, 2]})()

        tok = comfy_yue2.YuE2Tokenizer.__new__(comfy_yue2.YuE2Tokenizer)
        tok.tokenizer = FakeTok()
        out = tok.tokenize_with_weights("rock", lyrics="[verse]\nhi", cot="off", audio_codes=[0, 42, 32767])
        self.assertEqual(out["semantic"], [comfy_yue2.CODEC_OFFSET, comfy_yue2.CODEC_OFFSET + 42, comfy_yue2.CODEC_OFFSET + 32767])
        with self.assertRaises(ValueError):
            tok.tokenize_with_weights("rock", lyrics="[verse]\nhi", cot="off", audio_codes=[32768])


if __name__ == "__main__":
    unittest.main()
