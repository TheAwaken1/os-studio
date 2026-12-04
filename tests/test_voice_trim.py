"""Tests for voice reference waveform cropping / trimming backend."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
for p in (str(APP / "shims"), str(APP / "engine"), str(APP)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402
import service  # noqa: E402


class VoiceTrimTests(unittest.TestCase):
    def test_trim_audio_slices_exact_range(self):
        sr = 44100
        wave = torch.arange(sr * 120, dtype=torch.float32).reshape(1, 1, -1)
        audio = {"waveform": wave, "sample_rate": sr}

        # Untrimmed passthrough
        same = service.trim_audio(audio)
        self.assertIs(same, audio)

        # 30s..90s crop -> exact 60.0s slice starting at sample 30*sr
        cropped = service.trim_audio(audio, 30.0, 90.0)
        self.assertEqual(cropped["sample_rate"], sr)
        self.assertEqual(cropped["waveform"].shape[-1], sr * 60)
        self.assertEqual(float(cropped["waveform"][0, 0, 0].item()), float(sr * 30))

        # Clamped to bounds
        clamped = service.trim_audio(audio, -5.0, 500.0)
        self.assertEqual(clamped["waveform"].shape[-1], sr * 120)

    def test_trim_audio_rejects_inverted_range(self):
        sr = 16000
        audio = {"waveform": torch.zeros(1, 1, sr * 30), "sample_rate": sr}
        with self.assertRaises(ValueError):
            service.trim_audio(audio, 20.0, 10.0)
        with self.assertRaises(ValueError):
            service.trim_audio(audio, 15.0, 15.0)

    def test_extract_voice_clip_trims_and_isolates_lead_vocals(self):
        import tempfile
        from unittest import mock

        sr = 44100
        full = {"waveform": torch.ones(1, 2, sr * 90), "sample_rate": sr}
        lead_out = {"waveform": torch.full((1, 2, sr * 30), 0.25), "sample_rate": sr}
        seen = {}

        def fake_isolate(audio, _rep):
            seen["in_samples"] = audio["waveform"].shape[-1]
            return lead_out

        with tempfile.TemporaryDirectory() as tmp:
            out_wav = str(Path(tmp) / "extracted.wav")
            with mock.patch.object(service, "_read_clip", return_value=full), \
                 mock.patch.object(service, "_isolate_lead_vocals", side_effect=fake_isolate):
                res = service.extract_voice_clip("song.mp3", out_wav, start_seconds=20.0, end_seconds=50.0)
            self.assertEqual(seen["in_samples"], sr * 30)
            self.assertEqual(res["seconds"], 30.0)
            self.assertTrue(Path(out_wav).is_file())

    def test_api_get_extracted_voice_serves_valid_token_and_rejects_bad(self):
        import tempfile
        from unittest import mock
        from fastapi import HTTPException
        import app as studio_app

        with tempfile.TemporaryDirectory() as tmp:
            token = "0123456789abcdef"
            wav = Path(tmp) / f"extracted_{token}.wav"
            wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
            with mock.patch.object(studio_app, "CLIP_DIR", tmp):
                resp = studio_app.api_get_extracted_voice(token)
                self.assertEqual(resp.path, str(wav))
                with self.assertRaises(HTTPException) as ctx:
                    studio_app.api_get_extracted_voice("../bad")
                self.assertEqual(ctx.exception.status_code, 404)

    def test_resolve_pitch_shift_prevents_male_chipmunk_jump_while_keeping_true_octaves(self):
        from song_voice.song_voice_node import TALKING_PITCH_OFFSET, _resolve_pitch_shift

        # Rough male rap reference (185 Hz) with talking offset (+5 st) on low male rap (125 Hz)
        # MUST NOT jump +12 st into 250 Hz chipmunk falsetto!
        shift = _resolve_pitch_shift(
            torch.tensor([185.0]), torch.tensor([125.0]),
            "octave to my range", 0.0, TALKING_PITCH_OFFSET,
        )
        self.assertEqual(shift, 0.0)

        # True female singing voice (260 Hz) on low male song (130 Hz) SHOULD jump +12 st
        shift_f = _resolve_pitch_shift(
            torch.tensor([260.0]), torch.tensor([130.0]),
            "octave to my range", 0.0, 0.0,
        )
        self.assertEqual(shift_f, 12.0)

        # Female talking voice (210 Hz + 5 st offset) on low male song (125 Hz) SHOULD jump +12 st
        shift_ft = _resolve_pitch_shift(
            torch.tensor([210.0]), torch.tensor([125.0]),
            "octave to my range", 0.0, TALKING_PITCH_OFFSET,
        )
        self.assertEqual(shift_ft, 12.0)

        # Deep male voice (110 Hz + 5 st offset) on female song (280 Hz) SHOULD drop -12 st
        shift_m = _resolve_pitch_shift(
            torch.tensor([110.0]), torch.tensor([280.0]),
            "octave to my range", 0.0, TALKING_PITCH_OFFSET,
        )
        self.assertEqual(shift_m, -12.0)

    def test_patch_voice_type_updates_saved_voice_metadata(self):
        import json
        import tempfile
        from unittest import mock
        from fastapi import HTTPException
        import app as studio_app
        import library

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "Demo.pth").write_bytes(b"fake")
            (Path(tmp) / "Demo.json").write_text(json.dumps({"recording_type": "talking", "seconds": 30.0}), encoding="utf-8")
            with mock.patch.object(library, "VOICE_DIR", tmp):
                res = studio_app.api_update_voice_type("Demo", studio_app.VoiceTypeBody(recording_type="rapping"))
                self.assertEqual(res["recording_type"], "rapping")
                self.assertEqual(library.get_voice_recording_type("Demo"), "rapping")
                with self.assertRaises(HTTPException) as bad_type:
                    studio_app.api_update_voice_type("Demo", studio_app.VoiceTypeBody(recording_type="screaming"))
                self.assertEqual(bad_type.exception.status_code, 400)
                with self.assertRaises(HTTPException) as missing:
                    studio_app.api_update_voice_type("Missing", studio_app.VoiceTypeBody(recording_type="singing"))
                self.assertEqual(missing.exception.status_code, 404)

    def test_interrupt_processing_exception_marks_job_cancelled_and_unlocks_queue(self):
        from unittest import mock
        import app as studio_app

        class InterruptProcessingException(BaseException):
            pass

        # 1. service.train_voice converts BaseException InterruptProcessingException -> Cancelled
        sr = 44100
        audio = {"waveform": torch.zeros(1, 2, sr * 20), "sample_rate": sr}
        released = []
        with mock.patch.object(service, "_read_clip", return_value=audio), \
             mock.patch.object(service, "_make_room"), \
             mock.patch.object(service, "_release_after_cancel", side_effect=lambda e: released.append(e)), \
             mock.patch("song_voice.song_voice_node.SongVoiceTrain.train", side_effect=InterruptProcessingException()):
            with self.assertRaises(service.Cancelled):
                service.train_voice("clip.wav", "TestVoice")
        self.assertEqual(len(released), 1)

        # 2. app.Jobs._run marks InterruptProcessingException as cancelled so a new job can start at once
        jobs = studio_app.Jobs()
        job = {"id": 1, "kind": "voice", "state": "running", "started": 0.0,
               "ended": None, "partial": None, "result": None, "error": None}
        jobs.job = job
        with mock.patch.object(studio_app.ENGINE, "get", return_value=mock.MagicMock()):
            jobs._run(job, lambda _svc, _j: (_ for _ in ()).throw(InterruptProcessingException()))
        self.assertEqual(job["state"], "cancelled")
        self.assertIsNotNone(job["ended"])
        # Starting a new job must not raise Busy!
        with mock.patch.object(studio_app.threading, "Thread"):
            next_job = jobs.start("voice", lambda _svc, _j: {"ok": True})
        self.assertEqual(next_job["id"], 1)
        self.assertEqual(next_job["state"], "running")

    def test_clean_voice_train_settings_and_replay_batching(self):
        import library
        from song_voice.voice_trainer import VoiceTrainer

        defaults = library.clean_voice_train_settings(None)
        self.assertEqual(defaults["training_steps"], 300)
        self.assertEqual(defaults["batch_size"], 2)
        self.assertAlmostEqual(defaults["learning_rate"], 1e-5)
        self.assertAlmostEqual(defaults["replay_ratio"], 0.5)
        self.assertTrue(defaults["freeze_regulator"])

        custom = library.clean_voice_train_settings({
            "training_steps": 1000,
            "batch_size": 4,
            "learning_rate": 2e-5,
            "replay_ratio": 0.0,
            "freeze_regulator": False,
        })
        self.assertEqual(custom["training_steps"], 1000)
        self.assertEqual(custom["batch_size"], 4)
        self.assertAlmostEqual(custom["learning_rate"], 2e-5)
        self.assertEqual(custom["replay_ratio"], 0.0)
        self.assertFalse(custom["freeze_regulator"])

        with self.assertRaises(ValueError):
            library.clean_voice_train_settings({"training_steps": 99999})
        with self.assertRaises(ValueError):
            library.clean_voice_train_settings({"batch_size": 8})
        with self.assertRaises(ValueError):
            library.clean_voice_train_settings({"replay_ratio": 0.9})

        # Verify VoiceTrainer._batch respects replay_ratio cleanly
        dummy = VoiceTrainer.__new__(VoiceTrainer)
        dummy.device = torch.device("cpu")
        dummy.svc = type("Svc", (), {"to_mel": staticmethod(lambda w: torch.zeros(1, 8, 4))})()
        target = [torch.ones(16), torch.ones(16)]
        replay = [torch.full((16,), -1.0)]
        w_zero, *_ = dummy._batch(target, batch_size=2, replay=replay, replay_ratio=0.0)
        self.assertTrue(torch.all(w_zero > 0))
        w_half, *_ = dummy._batch(target, batch_size=2, replay=replay, replay_ratio=0.5)
        self.assertTrue(torch.all(w_half[0] > 0) and torch.all(w_half[1] < 0))
        w_four, *_ = dummy._batch(target, batch_size=4, replay=replay, replay_ratio=0.5)
        self.assertEqual(int((w_four[:, 0] < 0).sum().item()), 2)
        w_one, *_ = dummy._batch(target, batch_size=1, replay=replay, replay_ratio=0.5)
        self.assertTrue(torch.all(w_one > 0))

    def test_api_train_voice_forwards_advanced_params_and_mps_whisper_fp32(self):
        import asyncio
        from unittest import mock
        from fastapi import HTTPException
        import app as studio_app

        captured = {}

        class FakeReq:
            headers = {"x-filename": "singer.wav"}
            async def body(self):
                return b"RIFF0000WAVE"

        def fake_start(kind, fn):
            svc = mock.MagicMock()
            svc.train_voice.side_effect = lambda *a, **kw: captured.update(kw) or {"name": "Singer"}
            fn(svc, {})
            return {"job": 7}

        with mock.patch.object(studio_app, "_save_uploaded_clip", return_value="clip.wav"), \
             mock.patch.object(studio_app, "_start", side_effect=fake_start), \
             mock.patch.object(studio_app.library, "list_voices", return_value=[]):
            res = asyncio.run(studio_app.api_train_voice(
                FakeReq(), name="Singer", replace=1, recording_type="singing",
                training_steps=800, batch_size=3, learning_rate=2e-5,
                replay_ratio=0.25, freeze_regulator=0,
            ))
            self.assertEqual(res["job"], 7)
            self.assertEqual(captured["training_steps"], 800)
            self.assertEqual(captured["batch_size"], 3)
            self.assertAlmostEqual(captured["learning_rate"], 2e-5)
            self.assertAlmostEqual(captured["replay_ratio"], 0.25)
            self.assertFalse(captured["freeze_regulator"])

            with self.assertRaises(HTTPException) as bad:
                asyncio.run(studio_app.api_train_voice(
                    FakeReq(), name="Singer", training_steps=50000
                ))
            self.assertEqual(bad.exception.status_code, 400)

        node_src = (ROOT / "app" / "engine" / "song_voice" / "song_voice_node.py").read_text(encoding="utf-8")
        self.assertIn('whisper_dtype = torch.float16 if device.type == "cuda" else torch.float32', node_src)


if __name__ == "__main__":
    unittest.main()
