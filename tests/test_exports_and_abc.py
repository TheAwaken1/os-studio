"""Unit tests for lossless FLAC masters, MP3/M4A/WAV/FLAC/OGG export, ABC score downloads, and sidecar cleanup."""
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import soundfile as sf
import torch
from fastapi import HTTPException
from fastapi.responses import FileResponse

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

                # M4A export -> Apple M4A (AAC-LC) with faststart (moov before mdat)
                resp_m4a = web_app.media(sid, format="m4a", dl=1)
                self.assertEqual(resp_m4a.media_type, "audio/mp4")
                self.assertIn("Demo_00001.m4a", resp_m4a.headers["content-disposition"])
                self.assertEqual(resp_m4a.body[4:12], b"ftypM4A ")
                moov_pos = resp_m4a.body.find(b"moov")
                mdat_pos = resp_m4a.body.find(b"mdat")
                self.assertGreater(moov_pos, 0)
                self.assertLess(moov_pos, mdat_pos, "M4A must place moov atom before mdat (+faststart)")
                with av.open(io.BytesIO(resp_m4a.body)) as container:
                    st = container.streams.audio[0]
                    self.assertEqual(st.codec_context.name, "aac")
                    self.assertEqual(st.codec_context.profile, "LC")
                    self.assertEqual(st.channels, 2)
                    self.assertEqual(st.rate, 48000)

                # Invalid format -> 400
                with self.assertRaises(HTTPException) as ctx:
                    web_app.media(sid, format="aiff", dl=1)
                self.assertEqual(ctx.exception.status_code, 400)

                # Legacy MP3-only song still exports WAV and M4A cleanly
                os.remove(flac_path)
                desc_legacy = library.describe(mp3_path)
                self.assertFalse(desc_legacy["has_lossless"])
                resp_legacy_wav = web_app.media(sid, format="wav", dl=1)
                self.assertEqual(resp_legacy_wav.media_type, "audio/wav")
                self.assertTrue(resp_legacy_wav.body.startswith(b"RIFF"))
                resp_legacy_m4a = web_app.media(sid, format="m4a", dl=1)
                self.assertEqual(resp_legacy_m4a.media_type, "audio/mp4")
                self.assertEqual(resp_legacy_m4a.body[4:12], b"ftypM4A ")

    def test_write_mp3_writes_id3v23_and_lame_info_headers(self):
        with tempfile.TemporaryDirectory() as folder:
            for channels in (2, 1):
                t = torch.linspace(0, 0.5, 24000)
                wave = (torch.stack([0.4 * torch.sin(2 * 3.14159 * 440 * t),
                                     0.3 * torch.sin(2 * 3.14159 * 660 * t)])[None]
                        if channels == 2 else (0.4 * torch.sin(2 * 3.14159 * 440 * t))[None, None])
                mp3_path = os.path.join(folder, f"Track_{channels}ch_00001.mp3")
                mp3_save.write_mp3({"waveform": wave, "sample_rate": 48000}, mp3_path)

                raw = Path(mp3_path).read_bytes()
                self.assertTrue(raw.startswith(b"ID3\x03\x00"), "Expected ID3v2.3 header")
                self.assertIn(b"Info", raw[:2048], "Expected LAME CBR Info header frame")
                self.assertIn(b"LAME", raw[:2048], "Expected LAME tag")
                self.assertTrue(mp3_save.mp3_has_id3_header(mp3_path))

                info = sf.info(mp3_path)
                self.assertEqual(info.samplerate, 44100)
                self.assertEqual(info.channels, channels)
                self.assertAlmostEqual(info.duration, 0.5, delta=0.05)

    def test_mp3_download_serves_new_direct_and_upgrades_legacy_raw_mp3(self):
        audio = self._sine_audio(sec=0.4)
        with tempfile.TemporaryDirectory() as folder:
            new_mp3 = os.path.join(folder, "Modern_00001.mp3")
            legacy_mp3 = os.path.join(folder, "Legacy_00001.mp3")
            mp3_save.write_mp3(audio, new_mp3)
            mp3_save._write_mp3_lameenc(audio, legacy_mp3)
            self.assertFalse(mp3_save.mp3_has_id3_header(legacy_mp3))

            with patch.object(library, "OUTPUT_DIR", folder):
                # New MP3 with ID3v2.3 header is served directly via FileResponse
                resp_new = web_app.media(library.song_id(new_mp3), format="mp3", dl=1)
                self.assertIsInstance(resp_new, FileResponse)

                # Legacy raw MP3 streams directly (dl=0) for byte-range seeking
                sid_legacy = library.song_id(legacy_mp3)
                resp_stream = web_app.media(sid_legacy, format="mp3", dl=0)
                self.assertIsInstance(resp_stream, FileResponse)

                # Legacy raw MP3 download (dl=1) is upgraded with ID3v2.3 + LAME Info headers
                resp_dl = web_app.media(sid_legacy, format="mp3", dl=1)
                self.assertEqual(resp_dl.media_type, "audio/mpeg")
                self.assertIn("Legacy_00001.mp3", resp_dl.headers["content-disposition"])
                self.assertTrue(resp_dl.body.startswith(b"ID3\x03\x00"))
                self.assertIn(b"Info", resp_dl.body[:2048])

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
