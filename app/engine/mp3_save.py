"""Audio writer and exporter (MP3, M4A/AAC, WAV, FLAC, OGG).

ComfyUI AUDIO is {'waveform': [batch, channels, samples], 'sample_rate': int}.
Batch item 0 is written; mono and stereo are both supported.
"""
from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import tempfile

_CBR_KBPS = {"V0": 320, "V2": 256, "V4": 192}
_MP3_SAMPLE_RATE = 44100
_AV_CHUNK_SAMPLES = 65536

AUDIO_FORMATS = {
    "mp3": ("audio/mpeg", ".mp3"),
    "m4a": ("audio/mp4", ".m4a"),
    "wav": ("audio/wav", ".wav"),
    "flac": ("audio/flac", ".flac"),
    "ogg": ("audio/ogg", ".ogg"),
}


def mp3_has_id3_header(path: str) -> bool:
    """Return True if `path` begins with an ID3v2 container header."""
    try:
        with open(path, "rb") as fh:
            return fh.read(3) == b"ID3"
    except OSError:
        return False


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


def _encode_with_av(clipped, sr: int, path: str, fmt: str, bit_rate: int,
                    target_sr: int | None = None) -> None:
    """Encode float32 [samples, channels] audio to `path` via PyAV (FFmpeg libraries)."""
    import av
    import numpy as np

    samples, channels = int(clipped.shape[0]), int(clipped.shape[1])
    if channels > 2:
        clipped = clipped[:, :2]
        channels = 2
    layout = "mono" if channels == 1 else "stereo"
    out_sr = int(target_sr or sr)

    if fmt == "mp3":
        container_fmt = "mp3"
        codec = "libmp3lame"
        options = {"id3v2_version": "3", "write_xing": "1"}
    elif fmt == "m4a":
        container_fmt = "ipod"
        codec = "aac"
        options = {"movflags": "+faststart"}
    else:
        raise ValueError(f"Unsupported PyAV format: {fmt}")

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with av.open(path, mode="w", format=container_fmt, options=options) as container:
        stream = container.add_stream(codec, rate=out_sr, layout=layout)
        stream.bit_rate = int(bit_rate)
        resampler = (av.AudioResampler(format="fltp", layout=layout, rate=out_sr)
                     if out_sr != sr else None)

        for start in range(0, samples, _AV_CHUNK_SAMPLES):
            chunk = clipped[start:start + _AV_CHUNK_SAMPLES]
            planar = np.ascontiguousarray(chunk.T, dtype=np.float32)
            frame = av.AudioFrame.from_ndarray(planar, format="fltp", layout=layout)
            frame.sample_rate = sr
            frame.pts = start
            frames = resampler.resample(frame) if resampler is not None else [frame]
            for out_frame in frames:
                for packet in stream.encode(out_frame):
                    container.mux(packet)

        if resampler is not None:
            for out_frame in resampler.resample(None):
                for packet in stream.encode(out_frame):
                    container.mux(packet)

        for packet in stream.encode(None):
            container.mux(packet)


def _encode_m4a_ffmpeg(source_path: str, out_path: str, bit_rate: int = 256_000) -> None:
    """CLI FFmpeg fallback for Apple-compatible AAC-LC .m4a (+faststart)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", source_path, "-vn",
        "-c:a", "aac", "-b:a", str(int(bit_rate)),
        "-f", "ipod", "-movflags", "+faststart",
        out_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or f"ffmpeg exited with {res.returncode}")


def _write_mp3_lameenc(audio, path: str, quality: str = "V0") -> str:
    """Fallback raw CBR MP3 encoder via lameenc when PyAV is unavailable."""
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


def write_flac(audio, path: str) -> str:
    """Write a lossless 24-bit FLAC master of `audio` to `path`."""
    import soundfile as sf

    clipped, sr, _channels = _float_wave(audio)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sf.write(path, clipped, sr, format="FLAC", subtype="PCM_24")
    return path


def _read_audio_float(source_path: str):
    """Read any supported audio file into (float32 [samples, channels], sample_rate)."""
    import numpy as np
    import soundfile as sf

    try:
        data, sr = sf.read(source_path, dtype="float32", always_2d=True)
    except Exception:
        import librosa
        wave, sr = librosa.load(source_path, sr=None, mono=False)
        data = np.atleast_2d(wave).T.astype(np.float32)
    if data.shape[1] > 2:
        data = data[:, :2]
    return np.ascontiguousarray(np.clip(data, -1.0, 1.0), dtype=np.float32), int(sr)


def export_audio_bytes(source_path: str, fmt: str) -> tuple[bytes, str, str]:
    """Convert `source_path` (lossless .flac or legacy .mp3) to MP3, M4A, WAV, FLAC, or OGG bytes."""
    import soundfile as sf

    key = (fmt or "mp3").strip().lower()
    if key not in AUDIO_FORMATS:
        raise ValueError(f"Unsupported export format: {fmt}")
    mime, ext = AUDIO_FORMATS[key]

    if key == "m4a":
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "export.m4a")
            try:
                data, sr = _read_audio_float(source_path)
                channels = int(data.shape[1])
                target_sr = sr if sr in (44100, 48000) else 48000
                bit_rate = 256_000 if channels == 2 else 160_000
                _encode_with_av(data, sr, out_path, "m4a", bit_rate=bit_rate, target_sr=target_sr)
            except Exception:
                _encode_m4a_ffmpeg(source_path, out_path, bit_rate=256_000)
            with open(out_path, "rb") as fh:
                return fh.read(), mime, ext

    data, sr = _read_audio_float(source_path)

    if key == "mp3":
        channels = int(data.shape[1])
        bit_rate = 320_000 if channels == 2 else 192_000
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "export.mp3")
            try:
                _encode_with_av(data, sr, out_path, "mp3", bit_rate=bit_rate, target_sr=_MP3_SAMPLE_RATE)
            except Exception:
                _write_mp3_lameenc({"waveform": data.T[None], "sample_rate": sr}, out_path)
            with open(out_path, "rb") as fh:
                return fh.read(), mime, ext

    buf = io.BytesIO()
    if key == "wav":
        sf.write(buf, data, int(sr), format="WAV", subtype="PCM_24")
    elif key == "flac":
        sf.write(buf, data, int(sr), format="FLAC", subtype="PCM_24")
    elif key == "ogg":
        sf.write(buf, data, int(sr), format="OGG", subtype="VORBIS")
    return buf.getvalue(), mime, ext


def write_mp3(audio, path: str, quality: str = "V0") -> str:
    """Encode `audio` to exactly `path` as a universally compatible CBR MP3.

    Uses PyAV (libmp3lame + mp3 muxer) at 44.1 kHz with an ID3v2.3 header and
    LAME Info (CBR) header so browsers, macOS QuickTime, and iOS/iPhone Messages
    all see exact duration, gapless padding, and clean seeking. Falls back to
    lameenc if PyAV is unavailable.
    """
    clipped, sr, channels = _float_wave(audio)
    bit_rate = (_CBR_KBPS.get(quality, 320) if channels == 2 else 192) * 1000
    dest = os.path.abspath(path)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp_path = dest + ".tmp.mp3"
    try:
        _encode_with_av(clipped, sr, tmp_path, "mp3", bit_rate=bit_rate, target_sr=_MP3_SAMPLE_RATE)
        os.replace(tmp_path, dest)
        return path
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        return _write_mp3_lameenc(audio, path, quality)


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
