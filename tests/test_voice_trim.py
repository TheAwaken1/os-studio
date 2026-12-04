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


if __name__ == "__main__":
    unittest.main()
