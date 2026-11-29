"""Unit tests for lossless FLAC masters, WAV/FLAC/OGG export, ABC score downloads, and sidecar cleanup."""
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from fastapi import HTTPException

APP = Path(__file__).resolve().parents[1] / "app"
for p in (str(APP / "shims"), str(APP / "engine"), str(APP)):
    if p not in sys.path:
        sys.path.insert(0, p)

import app as web_app  # noqa: E402
import library  # noqa: E402
import mp3_save  # noqa: E402


class ExportAndAbcTests(unittest.TestCase):
    def _sine_audio(self, sr: int = 48000, sec: float = 0.25):
        t = torch.linspace(0, sec, int(sr * sec))
        wave = torch.stack([0.4 * torch.sin(2 * 3.14159 * 440 * t),
                            0.3 * torch.sin(2 * 3.14159 * 660 * t)])[None]
        return {"waveform": wave, "sample_rate": sr}

    def test_write_flac_and_export_wav_flac_ogg_lossless(self):
        audio = self._sine_audio()
        with tempfile.TemporaryDirectory() as folder:
            mp3_path = os.path.join(folder, "Demo_00001.mp3")
            flac_path = os.path.join(folder, "Demo_00001.flac")
            mp3_save.write_mp3(audio, mp3_path)
            mp3_save.write_flac(audio, flac_path)

            with patch.object(library, "OUTPUT_DIR", folder):
                sid = library.song_id(mp3_path)
                desc = library.describe(mp3_path)
                self.assertTrue(desc["has_lossless"])
                self.assertIn("", desc["lossless_versions"])

                # WAV export from lossless master -> valid 24-bit WAV
                resp_wav = web_app.media(sid, format="wav", dl=1)
                self.assertEqual(resp_wav.media_type, "audio/wav")
                self.assertIn("Demo_00001.wav", resp_wav.headers["content-disposition"])
                data, sr = sf.read(io.BytesIO(resp_wav.body), dtype="float32")
                self.assertEqual(sr, 48000)
                self.assertEqual(data.shape[1], 2)
                self.assertAlmostEqual(float(np.abs(data).max()), 0.4, delta=0.01)

                # FLAC export serves lossless master directly (FileResponse)
                resp_flac = web_app.media(sid, format="flac", dl=1)
                self.assertEqual(resp_flac.media_type, "audio/flac")
                self.assertEqual(os.path.abspath(resp_flac.path), os.path.abspath(flac_path))

                # OGG export -> valid OGG Vorbis
                resp_ogg = web_app.media(sid, format="ogg", dl=1)
                self.assertEqual(resp_ogg.media_type, "audio/ogg")
                self.assertTrue(resp_ogg.body.startswith(b"OggS"))

                # Invalid format -> 400
                with self.assertRaises(HTTPException) as ctx:
                    web_app.media(sid, format="aiff", dl=1)
                self.assertEqual(ctx.exception.status_code, 400)

                # Legacy MP3-only song still exports WAV cleanly
                os.remove(flac_path)
                desc_legacy = library.describe(mp3_path)
                self.assertFalse(desc_legacy["has_lossless"])
                resp_legacy_wav = web_app.media(sid, format="wav", dl=1)
                self.assertEqual(resp_legacy_wav.media_type, "audio/wav")
                self.assertTrue(resp_legacy_wav.body.startswith(b"RIFF"))

    def test_delete_song_removes_all_lossless_sidecars(self):
        with tempfile.TemporaryDirectory() as folder:
            base = os.path.join(folder, "Track_00001")
            exts = (".mp3", ".flac", ".ai.mp3", ".ai.flac",
                    ".vocals.mp3", ".vocals.flac", ".instrumental.mp3", ".instrumental.flac",
                    ".lrc", ".abc", ".json")
            for ext in exts:
                Path(base + ext).write_bytes(b"x")
            with patch.object(library, "OUTPUT_DIR", folder):
                sid = library.song_id(base + ".mp3")
                library.delete_song(sid)
            for ext in exts:
                self.assertFalse(os.path.exists(base + ext), f"Leftover sidecar: {ext}")

    def test_cover_and_song_abc_download_endpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            covers_dir = os.path.join(folder, "covers")
            songs_dir = os.path.join(folder, "songs")
            os.makedirs(covers_dir)
            os.makedirs(songs_dir)
            mp3_path = os.path.join(songs_dir, "MySong_00001.mp3")
            Path(mp3_path).write_bytes(b"mp3")
            Path(os.path.join(songs_dir, "MySong_00001.abc")).write_text("X:1\nK:C\nCDEF|\n", encoding="utf-8")

            with patch.object(library, "COVERS_DIR", covers_dir), patch.object(library, "OUTPUT_DIR", songs_dir):
                cid = "20261126-000000-TestSong"
                library.save_cover({
                    "id": cid, "name": "Test Song", "duration": 90.0,
                    "melody_abc": "X:1\nK:D\nDEFG|\n",
                    "full_abc": 'X:1\nK:D\n"D"DEFG|\n',
                    "created": 1.0,
                })
                r_mel = web_app.api_cover_abc(cid, follow="melody")
                self.assertIn(b"DEFG|", r_mel.body)
                self.assertNotIn(b'"D"', r_mel.body)
                self.assertIn("Test Song-melody.abc", r_mel.headers["content-disposition"])

                r_full = web_app.api_cover_abc(cid, follow="full")
                self.assertIn(b'"D"DEFG|', r_full.body)
                self.assertIn("Test Song-chords.abc", r_full.headers["content-disposition"])

                with self.assertRaises(HTTPException) as bad:
                    web_app.api_cover_abc(cid, follow="bogus")
                self.assertEqual(bad.exception.status_code, 400)

                sid = library.song_id(mp3_path)
                r_song_abc = web_app.api_song_abc(sid, dl=1)
                self.assertEqual(os.path.basename(r_song_abc.path), "MySong_00001.abc")

                os.remove(os.path.join(songs_dir, "MySong_00001.abc"))
                with self.assertRaises(HTTPException) as missing:
                    web_app.api_song_abc(sid, dl=1)
                self.assertEqual(missing.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
