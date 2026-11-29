"""MP3 writer — replaces ComfyUI's SaveAudioAdvanced (mp3 / V0) for the app.

ComfyUI AUDIO is {'waveform': [batch, channels, samples], 'sample_rate': int}.
Batch item 0 is written; mono and stereo are both supported.
"""
from __future__ import annotations

import io
import os
import re

_CBR_KBPS = {"V0": 320, "V2": 256, "V4": 192}

AUDIO_FORMATS = {
    "mp3": ("audio/mpeg", ".mp3"),
    "wav": ("audio/wav", ".wav"),
    "flac": ("audio/flac", ".flac"),
    "ogg": ("audio/ogg", ".ogg"),
}


def _float_wave(audio):
    """AUDIO dict -> (float32 array [samples, channels] clipped to [-1, 1], sample_rate, channels)."""
    import numpy as np

    wave = audio["waveform"]
    if hasattr(wave, "detach"):
        wave = wave.detach().float().cpu().numpy()
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim == 3:          # [batch, channels, samples] -> first item
        wave = wave[0]
    elif wave.ndim == 1:        # [samples]
        wave = wave[None, :]
    if wave.shape[0] > 2:       # mono or stereo
        wave = wave[:2]
    clipped = np.ascontiguousarray(np.clip(wave.T, -1.0, 1.0), dtype=np.float32)
    return clipped, int(audio["sample_rate"]), int(wave.shape[0])


def _pcm16(audio):
    """AUDIO dict -> (int16 array [samples, channels], sample_rate, channels)."""
    import numpy as np

    clipped, sr, channels = _float_wave(audio)
    pcm = (clipped * 32767.0).astype(np.int16)
    return np.ascontiguousarray(pcm), sr, channels


def write_flac(audio, path: str) -> str:
    """Write a lossless 24-bit FLAC master of `audio` to `path`."""
    import soundfile as sf

    clipped, sr, _channels = _float_wave(audio)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sf.write(path, clipped, sr, format="FLAC", subtype="PCM_24")
    return path


def export_audio_bytes(source_path: str, fmt: str) -> tuple[bytes, str, str]:
    """Convert `source_path` (lossless .flac or legacy .mp3) to WAV, FLAC, or OGG bytes."""
    import numpy as np
    import soundfile as sf

    key = (fmt or "mp3").strip().lower()
    if key not in AUDIO_FORMATS or key == "mp3":
        raise ValueError(f"Unsupported export format: {fmt}")
    mime, ext = AUDIO_FORMATS[key]
    try:
        data, sr = sf.read(source_path, dtype="float32", always_2d=True)
    except Exception:
        import librosa
        wave, sr = librosa.load(source_path, sr=None, mono=False)
        data = np.atleast_2d(wave).T.astype(np.float32)
    data = np.clip(data, -1.0, 1.0)
    buf = io.BytesIO()
    if key == "wav":
        sf.write(buf, data, int(sr), format="WAV", subtype="PCM_24")
    elif key == "flac":
        sf.write(buf, data, int(sr), format="FLAC", subtype="PCM_24")
    elif key == "ogg":
        sf.write(buf, data, int(sr), format="OGG", subtype="VORBIS")
    return buf.getvalue(), mime, ext


def write_mp3(audio, path: str, quality: str = "V0") -> str:
    """Encode `audio` to exactly `path`.

    Constant bitrate on purpose: lameenc cannot write the Xing/LAME header, and
    a VBR file without one reports the wrong length and seeks to the wrong
    place in browsers — which breaks the synced-lyrics player. 320 kbps stereo
    (192 mono) is at or above V0 quality, so nothing is lost.
    """
    import lameenc

    pcm, sr, channels = _pcm16(audio)
    enc = lameenc.Encoder()
    enc.set_in_sample_rate(sr)
    enc.set_channels(channels)
    enc.set_quality(2)
    enc.set_bit_rate(_CBR_KBPS.get(quality, 320) if channels == 2 else 192)
    enc.silence()
    data = bytes(enc.encode(pcm.tobytes())) + bytes(enc.flush())
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data)
    return path


def next_song_path(filename_prefix: str, out_root: str, ext: str = "mp3") -> str:
    """<out_root>/<prefix>_<NNNNN>.<ext> with the next free counter."""
    normalized = str(filename_prefix or "").replace("\\", "/").strip("/")
    subfolder, filename = os.path.split(normalized)
    filename = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", filename).strip(". ") or "song"
    out_dir = os.path.abspath(os.path.join(out_root, subfolder))
    os.makedirs(out_dir, exist_ok=True)
    pattern = re.compile(rf"^{re.escape(filename)}_(\d{{5}})\.{ext}$", re.I)
    nums = [int(m.group(1)) for name in os.listdir(out_dir)
            if (m := pattern.match(name))]
    return os.path.join(out_dir, f"{filename}_{(max(nums) + 1) if nums else 1:05d}.{ext}")


def save_mp3(audio, filename_prefix: str, out_root: str,
             format: str = "mp3", quality: str = "V0") -> str:
    """Save with an auto-incremented counter. Returns the absolute path."""
    path = next_song_path(filename_prefix, out_root, format)
    if format == "mp3":
        write_mp3(audio, path, quality)
    else:
        import soundfile as sf
        pcm, sr, _ch = _pcm16(audio)
        sf.write(path, pcm, sr, format=format.upper())
    print(f"[studio] saved {path}", flush=True)
    return path
