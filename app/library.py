"""Song library + config helpers. Deliberately light: no torch, no engine.

The web server imports this at startup so the page (and the library) is usable
while the heavy engine is still warming up.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
import threading
import time

APP_ROOT = os.path.dirname(os.path.abspath(__file__))


def load_config() -> dict:
    with open(os.path.join(APP_ROOT, "config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    cfg.setdefault("port", 7861)
    cfg.setdefault("output_dir", os.path.join(APP_ROOT, "output", "songs"))
    cfg.setdefault("input_dir", os.path.join(APP_ROOT, "input"))
    cfg.setdefault("models_dir", os.path.join(APP_ROOT, "models"))
    return cfg


CFG = load_config()
OUTPUT_DIR = os.path.abspath(CFG["output_dir"])
MODELS_DIR = os.path.abspath(CFG["models_dir"])
# Trained voices are per-user app data, kept apart from (possibly shared) model weights.
VOICE_DIR = os.path.abspath(CFG.get("voices_dir", os.path.join(APP_ROOT, "voices")))
os.makedirs(VOICE_DIR, exist_ok=True)

_COUNTER = re.compile(r"_(\d{5})$")
_LRC_LENGTH = re.compile(r"^\[length:\s*(\d+):(\d+(?:\.\d+)?)\]", re.M)


# ------------------------------------------------------------------ ids
def song_id(mp3_path: str) -> str:
    rel = os.path.relpath(os.path.abspath(mp3_path), OUTPUT_DIR).replace("\\", "/")
    return base64.urlsafe_b64encode(rel.encode("utf-8")).decode("ascii").rstrip("=")


def song_path(sid: str) -> str:
    """id -> absolute mp3 path, refusing anything outside the songs folder."""
    try:
        rel = base64.urlsafe_b64decode(sid + "=" * (-len(sid) % 4)).decode("utf-8")
    except Exception as exc:
        raise FileNotFoundError(sid) from exc
    path = os.path.abspath(os.path.join(OUTPUT_DIR, rel))
    if os.path.commonpath([OUTPUT_DIR, path]) != OUTPUT_DIR or not path.lower().endswith(".mp3"):
        raise FileNotFoundError(sid)
    if not os.path.isfile(path):
        raise FileNotFoundError(sid)
    return path


def sidecar(mp3_path: str, ext: str) -> str:
    """Path of a file that travels with the song: .lrc, .json, .abc or one of VERSIONS"""
    return mp3_path[:-4] + ext


# Other mixes of a song, saved next to it: the AI singer before voice cloning, and the
# music and voice split apart. The player switches between them with ?v=<key>.
VERSIONS = {"ai": ".ai.mp3", "inst": ".instrumental.mp3", "vocals": ".vocals.mp3"}
LOSSLESS_VERSIONS = {"": ".flac", "ai": ".ai.flac", "inst": ".instrumental.flac", "vocals": ".vocals.flac"}
SIDECARS = (".lrc", ".json", ".abc") + tuple(VERSIONS.values()) + tuple(LOSSLESS_VERSIONS.values())


def is_version_file(name: str) -> bool:
    return name.lower().endswith(tuple(VERSIONS.values()))


def version_path(mp3_path: str, version: str) -> str:
    """The file for one version of a song; the song itself when that version doesn't exist."""
    ext = VERSIONS.get(version or "")
    if ext and os.path.isfile(sidecar(mp3_path, ext)):
        return sidecar(mp3_path, ext)
    return mp3_path


def lossless_path(mp3_path: str, version: str = "") -> str | None:
    """Lossless .flac master for `version` when saved on disk, else None (legacy MP3-only song)."""
    key = version if version in LOSSLESS_VERSIONS else ""
    if key and not os.path.isfile(sidecar(mp3_path, VERSIONS[key])):
        key = ""
    candidate = sidecar(mp3_path, LOSSLESS_VERSIONS[key])
    return candidate if os.path.isfile(candidate) else None


_VOCAL_PART = re.compile(r"\b(?:vocals?|voices?|singers?|singing|vocalists?|sung|raps?|rapping|rapper|choir|"
                         r"duet|acapella|a cappella|harmon(?:y|ies)|falsetto|crooner|"
                         r"(?:soprano|alto|tenor|baritone)(?!\s*(?:sax\w*|horns?|trombones?|clarinets?|flutes?|recorders?|"
                         r"ukuleles?|guitars?)))\b",
                         re.IGNORECASE)


def instrumental_style(style: str) -> str:
    """A style prompt with the singer taken out and 'instrumental' put in."""
    parts = [seg.strip() for seg in (style or "").split(",") if seg.strip()]
    parts = [seg for seg in parts if not _VOCAL_PART.search(seg) and seg.lower() not in ("instrumental", "no vocals")]
    at = 1 if parts and len(parts[0].split()) <= 2 and not re.search(r"\d", parts[0]) else 0
    parts.insert(at, "instrumental")
    return ", ".join(parts)


# ------------------------------------------------------------------ songs
def _duration(mp3_path: str, meta: dict, lrc_text: str | None) -> float:
    if meta.get("duration"):
        return float(meta["duration"])
    if lrc_text:
        m = _LRC_LENGTH.search(lrc_text)
        if m:
            return int(m.group(1)) * 60 + float(m.group(2))
    try:
        import soundfile as sf
        return float(sf.info(mp3_path).duration)
    except Exception:
        return 0.0


def describe(mp3_path: str) -> dict:
    stem = os.path.basename(mp3_path)[:-4]
    meta: dict = {}
    try:
        with open(sidecar(mp3_path, ".json"), encoding="utf-8") as fh:
            meta = json.load(fh)
    except (OSError, ValueError):
        pass
    lrc_path = sidecar(mp3_path, ".lrc")
    lrc_text = None
    if os.path.isfile(lrc_path):
        try:
            with open(lrc_path, encoding="utf-8") as fh:
                lrc_text = fh.read()
        except OSError:
            pass
    st = os.stat(mp3_path)
    return {
        "id": song_id(mp3_path),
        "title": meta.get("title") or _COUNTER.sub("", stem).strip() or stem,
        "file": os.path.basename(mp3_path),
        "created": meta.get("created") or st.st_mtime,
        "duration": round(_duration(mp3_path, meta, lrc_text), 2),
        "size": st.st_size,
        "has_lrc": lrc_text is not None,
        "has_ai": os.path.isfile(sidecar(mp3_path, ".ai.mp3")),
        "has_inst": os.path.isfile(sidecar(mp3_path, ".instrumental.mp3")),
        "has_vocals": os.path.isfile(sidecar(mp3_path, ".vocals.mp3")),
        "has_score": os.path.isfile(sidecar(mp3_path, ".abc")),
        "has_lossless": os.path.isfile(sidecar(mp3_path, ".flac")),
        "lossless_versions": [k for k in LOSSLESS_VERSIONS if os.path.isfile(sidecar(mp3_path, LOSSLESS_VERSIONS[k]))],
        "instrumental": bool(meta.get("instrumental")),
        "voice": meta.get("voice") or "",
        "voice_settings": meta.get("voice_settings") if isinstance(meta.get("voice_settings"), dict) else None,
        "separator": meta.get("separator") or "",
        "updated": meta.get("updated") or st.st_mtime,
        "style": meta.get("style") or "",
        "singer": meta.get("singer") or "",
        "seed": meta.get("seed"),
        "cot": meta.get("cot") or "",
        "idea": meta.get("idea") or "",
        "lyrics": meta.get("lyrics") or "",
        "took": meta.get("took"),
        "cut_short": bool(meta.get("cut_short")),
        "cover": meta.get("cover") if isinstance(meta.get("cover"), dict) else None,
    }


def numbered_title(title: str) -> str:
    """'Roomba' when it is new, else the next free 'Roomba 2', 'Roomba 3'... so takes and
    remakes are told apart. Older songs that share a title without numbers count too."""
    base = re.sub(r"\s+", " ", str(title or "")).strip()
    if not base:
        return base
    pattern = re.compile(r"^" + re.escape(base) + r"(?: (\d+))?$", re.IGNORECASE)
    taken = [int(m.group(1) or 1) for m in (pattern.match(s["title"]) for s in list_songs()) if m]
    return f"{base} {max(max(taken), len(taken)) + 1}" if taken else base


def list_songs() -> list[dict]:
    songs = []
    for folder, _dirs, files in os.walk(OUTPUT_DIR):
        for name in files:
            low = name.lower()
            if low.endswith(".mp3") and not is_version_file(low):
                try:
                    songs.append(describe(os.path.join(folder, name)))
                except OSError:
                    continue
    songs.sort(key=lambda s: s["created"], reverse=True)
    return songs


def read_lrc(sid: str) -> str:
    path = sidecar(song_path(sid), ".lrc")
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def delete_song(sid: str) -> None:
    mp3 = song_path(sid)
    for ext in (".mp3",) + SIDECARS:
        try:
            os.remove(sidecar(mp3, ext))
        except FileNotFoundError:
            pass


# ------------------------------------------------------------------ player visuals
# The player draws from numbers measured here, not from the browser's Web Audio:
# that path is unavailable on iPhone and unreliable inside embedded app windows.
VIZ_VERSION = 1
VIZ_FPS = 20            # spectrum frames per second of audio
VIZ_BANDS = 24          # bars in the live spectrum
VIZ_PEAKS = 240         # bars in the whole-song waveform
VIZ_DIR = os.path.join(os.path.abspath(CFG.get("temp_dir") or os.path.join(OUTPUT_DIR, os.pardir, "temp")), "viz")
_VIZ_LOCK = threading.Lock()


def analyze_audio(samples, rate: int, fps: int = VIZ_FPS, bands: int = VIZ_BANDS, peaks: int = VIZ_PEAKS) -> dict:
    """Mono float samples -> loudness outline of the whole song + a per-frame spectrum."""
    import numpy as np

    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    total = int(samples.size)
    duration = total / float(rate) if rate else 0.0
    empty = {"version": VIZ_VERSION, "fps": fps, "bands": bands, "frames": 0,
             "duration": round(duration, 3), "spectrum": "", "peaks": [0] * peaks}
    if total < 2 or rate <= 0:
        return empty

    # whole-song outline
    edges = np.linspace(0, total, peaks + 1).astype(np.int64)
    outline = np.zeros(peaks, dtype=np.float64)
    for i in range(peaks):
        chunk = samples[edges[i]:max(edges[i] + 1, edges[i + 1])]
        outline[i] = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64)))) if chunk.size else 0.0
    top = float(outline.max())
    outline = (outline / top) ** 0.7 if top > 0 else outline

    # live spectrum
    hop = max(1, int(round(rate / float(fps))))
    win = 1024 if rate < 32000 else 2048
    count = int(np.ceil(total / float(hop)))
    padded = np.concatenate([samples, np.zeros(win + hop, dtype=np.float32)])
    window = np.hanning(win).astype(np.float32)
    freqs = np.fft.rfftfreq(win, 1.0 / rate)
    limits = np.geomspace(70.0, min(8000.0, rate * 0.45), bands + 1)   # where songs actually have energy
    slices = []
    for b in range(bands):
        lo = int(np.searchsorted(freqs, limits[b]))
        hi = max(lo + 1, int(np.searchsorted(freqs, limits[b + 1])))
        slices.append((lo, min(hi, freqs.size)))
    energy = np.zeros((count, bands), dtype=np.float32)
    for start in range(0, count, 512):                      # bounded memory on long songs
        idx = np.arange(start, min(count, start + 512))
        block = padded[idx[:, None] * hop + np.arange(win)[None, :]] * window
        mag = np.abs(np.fft.rfft(block, axis=1))
        for b, (lo, hi) in enumerate(slices):
            energy[idx, b] = mag[:, lo:hi].mean(axis=1)
    level = 20.0 * np.log10(energy + 1e-9)
    loud = float(np.percentile(level, 99.5))
    if loud < -150.0:                                       # digital silence
        return {**empty, "frames": count, "spectrum": base64.b64encode(bytes(count * bands)).decode("ascii")}
    # Each bar is scaled against its own loud moments, so quiet treble still moves.
    ref = np.maximum(np.percentile(level, 99.0, axis=0), loud - 30.0)
    scaled = np.clip((level - (ref - 48.0)) / 48.0, 0.0, 1.0)
    return {
        "version": VIZ_VERSION, "fps": fps, "bands": bands, "frames": count,
        "duration": round(duration, 3),
        "spectrum": base64.b64encode(np.round(scaled * 255.0).astype(np.uint8).tobytes()).decode("ascii"),
        "peaks": [int(v) for v in np.round(np.clip(outline, 0.0, 1.0) * 255.0)],
    }


def song_viz(mp3_path: str) -> dict:
    """Measured visuals for one audio file, cached on disk beside the temp files."""
    st = os.stat(mp3_path)
    key = hashlib.sha1(f"{VIZ_VERSION}|{os.path.abspath(mp3_path)}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")).hexdigest()[:24]
    cache = os.path.join(VIZ_DIR, key + ".json")
    try:
        with open(cache, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        pass
    with _VIZ_LOCK:                                         # one decode at a time
        try:
            with open(cache, encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            pass
        import numpy as np
        import soundfile as sf
        data, rate = sf.read(mp3_path, dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        del data
        while rate >= 44100:                                # half the work, same picture
            mono = mono[: mono.size // 2 * 2].reshape(-1, 2).mean(axis=1)
            rate //= 2
        result = analyze_audio(np.ascontiguousarray(mono), rate)
        try:
            os.makedirs(VIZ_DIR, exist_ok=True)
            stale = sorted((os.path.join(VIZ_DIR, n) for n in os.listdir(VIZ_DIR) if n.endswith(".json")),
                           key=os.path.getmtime)
            for old in stale[:-400]:
                os.remove(old)
            tmp = cache + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(result, fh)
            os.replace(tmp, cache)
        except OSError:
            pass                                            # the cache is only a speed-up
        return result


def write_meta(mp3_path: str, meta: dict) -> None:
    meta = dict(meta)
    meta.setdefault("created", time.time())
    with open(sidecar(mp3_path, ".json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)


# ------------------------------------------------------------------ style library
def style_library(quick_presets: list[dict] | None = None,
                  filename: str = "style_prompts.txt") -> list[dict]:
    """Read editable prompts, excluding quick picks and repeated names/prompts.
    style_prompts.txt is written for YuE2, style_prompts_ace.txt for ACE-Step."""
    def name_key(value):
        # Parenthetical labels describe the basic genre, not a new subgenre.
        return " ".join(re.sub(r"\([^)]*\)", "", value).casefold().split())

    def prompt_key(value):
        return " ".join(value.casefold().split())

    seen_names = {name_key(p["name"]) for p in (quick_presets or [])}
    seen_prompts = {prompt_key(p["style"]) for p in (quick_presets or [])}
    try:
        with open(os.path.join(APP_ROOT, filename), encoding="utf-8-sig") as fh:
            text = "\n".join(fh.read().splitlines()[3:])
    except FileNotFoundError:
        return []
    presets = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue
        name, prompt = lines[0], " ".join(lines[1:])
        key, prompt_id = name_key(name), prompt_key(prompt)
        if key in seen_names or prompt_id in seen_prompts:
            continue
        seen_names.add(key)
        seen_prompts.add(prompt_id)
        low = name.lower()
        if any(word in low for word in ("orchestra", "horror")):
            category = "Cinematic & Dark"
        elif any(word in low for word in ("r&b", "ballad", "motown")):
            category = "Soul & R&B"
        elif "country" in low:
            category = "Country & Crossover"
        elif any(word in low for word in ("rave", "edm", "dance", "electronic")):
            category = "Electronic & Dance"
        elif any(word in low for word in ("rock", "punk", "metal")):
            category = "Rock & Heavy"
        elif "pop" in low:
            category = "Pop"
        else:
            category = "Rap & Trap"
        presets.append({"name": name, "style": prompt, "category": category,
                        "instrumental": bool(re.search(r"\bno vocals\b|^instrumental\b", prompt, re.IGNORECASE))})
    return presets


# ------------------------------------------------------------------ my styles
# Styles people save themselves, and built-in styles they deleted. Kept in one small
# per-user file (git-ignored) so the shipped style_prompts*.txt files stay untouched.
MY_STYLES_FILE = os.path.join(APP_ROOT, "my_styles.json")
MY_STYLES_CATEGORY = "My styles"
STYLE_NAME_MAX = 60
STYLE_PROMPT_MAX = 600
_styles_lock = threading.Lock()


def style_key(name: str) -> str:
    return " ".join(str(name or "").casefold().split())


def _read_my_styles() -> dict:
    try:
        with open(MY_STYLES_FILE, encoding="utf-8") as fh:
            data = json.load(fh)
    except (FileNotFoundError, ValueError):
        data = {}
    styles = [s for s in data.get("styles", []) if isinstance(s, dict)
              and str(s.get("name", "")).strip() and str(s.get("style", "")).strip()]
    hidden = [str(n) for n in data.get("hidden", []) if str(n).strip()]
    return {"styles": styles, "hidden": hidden}


def _write_my_styles(data: dict) -> None:
    tmp = MY_STYLES_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, MY_STYLES_FILE)


def engine_styles(quick_presets: list[dict], filename: str) -> dict:
    """One engine's quick picks + library, minus deleted built-ins, plus my styles.
    My styles come first among the quick picks and are marked mine=True."""
    mine_data = _read_my_styles()
    hidden = {style_key(n) for n in mine_data["hidden"]}
    mine = [{"name": s["name"].strip(), "style": s["style"].strip(), "mine": True,
             "engine": s.get("engine", ""), "category": MY_STYLES_CATEGORY,
             "instrumental": bool(re.search(r"\bno vocals\b|^instrumental\b", s["style"], re.IGNORECASE))}
            for s in mine_data["styles"]]
    mine_keys = {style_key(s["name"]) for s in mine}
    quick = [dict(p) for p in quick_presets
             if style_key(p["name"]) not in hidden and style_key(p["name"]) not in mine_keys]
    # Library dedupe still sees every quick pick, so a deleted chip doesn't resurface there.
    lib = [p for p in style_library(quick_presets, filename)
           if style_key(p["name"]) not in hidden and style_key(p["name"]) not in mine_keys]
    return {"presets": mine + quick, "style_library": mine + lib,
            "hidden_count": len(hidden)}


def save_my_style(name: str, style: str, engine: str, builtin_names: set[str]) -> dict:
    name = " ".join(str(name or "").split())
    style = " ".join(str(style or "").split())
    if not name:
        raise ValueError("Give the style a name first.")
    if not style:
        raise ValueError("There is no style text to save — describe the sound first.")
    if len(name) > STYLE_NAME_MAX:
        raise ValueError(f"Keep the name under {STYLE_NAME_MAX} characters.")
    if len(style) > STYLE_PROMPT_MAX:
        raise ValueError(f"Keep the style under {STYLE_PROMPT_MAX} characters.")
    key = style_key(name)
    with _styles_lock:
        data = _read_my_styles()
        hidden = {style_key(n) for n in data["hidden"]}
        if key in {style_key(n) for n in builtin_names} and key not in hidden:
            raise ValueError(f"“{name}” is already a built-in style — pick another name.")
        data["styles"] = [s for s in data["styles"] if style_key(s["name"]) != key]
        data["styles"].insert(0, {"name": name, "style": style, "engine": engine,
                                  "created": time.time()})
        _write_my_styles(data)
    return {"name": name, "style": style}


def delete_style(name: str) -> str:
    """Remove one of my styles, or hide a built-in one. Returns "mine" or "hidden"."""
    key = style_key(name)
    if not key:
        raise ValueError("Which style?")
    with _styles_lock:
        data = _read_my_styles()
        kept = [s for s in data["styles"] if style_key(s["name"]) != key]
        if len(kept) != len(data["styles"]):
            data["styles"] = kept
            outcome = "mine"
        else:
            if key not in {style_key(n) for n in data["hidden"]}:
                data["hidden"].append(" ".join(str(name).split()))
            outcome = "hidden"
        _write_my_styles(data)
    return outcome


def restore_hidden_styles(name: str = "") -> int:
    """Bring deleted built-in styles back: one by name, or all of them."""
    with _styles_lock:
        data = _read_my_styles()
        before = len(data["hidden"])
        data["hidden"] = [n for n in data["hidden"] if name and style_key(n) != style_key(name)]
        _write_my_styles(data)
    return before - len(data["hidden"])


def style_writer_prompt(engine: str) -> str:
    """System prompt for the lyrics writer (Qwen) when it writes a style prompt."""
    if engine == "ace15":
        rules = (
            "The music model is ACE-Step. Describe only what IS in the song — never write "
            "'no X' or 'without X'. Format: language, genre and subgenre, the lead vocal "
            "(gender, tone, delivery), 3-5 instruments or sounds, mood, production feel, "
            "tempo as 'NN BPM', and a musical key such as 'A minor' or 'C major'.\n"
            "Example: English, synthwave, breathy female lead vocal, analog synth arps, "
            "gated reverb drums, pulsing bass, nostalgic night drive, glossy 80s mix, 104 BPM, F minor")
    else:
        rules = (
            "The music model is YuE2. Write short comma-separated tags. Format: language, "
            "genre and subgenre, the vocals (for example 'male vocals', 'breathy female vocals'), "
            "3-5 instruments, the mood, and tempo as 'NN BPM'. Keep it under 30 words.\n"
            "Example: English, synthwave, breathy female vocals, analog synths, gated drums, "
            "pulsing bass, nostalgic night drive, 104 BPM")
    return (
        "You write music style prompts for an AI song generator. The user describes the "
        "sound they want. Reply with exactly two lines and nothing else:\n"
        "Name: <a short 1-4 word name for the style>\n"
        "Style: <the style prompt on one line>\n\n"
        "Start the style with the language of the vocals (English unless the user asks "
        "otherwise). If the user asks for an instrumental, start the style with "
        "'Instrumental'.\n" + rules)


def parse_style_reply(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    name = re.search(r"^\s*\**name\**\s*[:：]\s*(.+)$", text, re.I | re.M)
    style = re.search(r"^\s*\**style\**\s*[:：]\s*(.+)$", text, re.I | re.M)
    if style:
        prompt = style.group(1)
    else:                                   # the model ignored the format: take the longest line
        lines = [ln for ln in text.splitlines() if ln.strip() and not re.match(r"\s*\**name", ln, re.I)]
        prompt = max(lines, key=len) if lines else ""
    prompt = " ".join(prompt.strip(' "*`\t').split())[:STYLE_PROMPT_MAX]
    title = " ".join((name.group(1) if name else "").strip(' "*`\t').split())[:STYLE_NAME_MAX]
    if not prompt:
        raise ValueError("The AI didn't come up with a style — try describing it a bit differently.")
    first = prompt.split(",")[0].strip().casefold()
    if first not in _STYLE_LEADS:               # both engines read the language from the front
        prompt = "English, " + prompt
    return {"name": title or "My AI style", "style": prompt[:STYLE_PROMPT_MAX]}


_STYLE_LEADS = {
    "instrumental", "english", "spanish", "french", "german", "italian", "portuguese",
    "japanese", "korean", "chinese", "mandarin", "cantonese", "hindi", "arabic", "russian",
    "dutch", "swedish", "turkish", "polish", "vietnamese", "thai", "indonesian", "tagalog"}


# ------------------------------------------------------------------ voices
# ------------------------------------------------------------------ AI singer type
# YuE2 reads the singer's gender/character from the style prompt. Most presets say
# "male vocal", so a chosen singer replaces any gender words already in the prompt.
SINGER_PRESETS = [
    {"id": "female", "name": "Female", "prompt": "female vocal"},
    {"id": "male", "name": "Male", "prompt": "male vocal"},
    {"id": "duet", "name": "Duet", "prompt": "male and female duet vocals"},
    {"id": "choir", "name": "Choir", "prompt": "choir vocals"},
]
_GENDER = re.compile(r"\b(?:fe)?males?\b|\b(?:wo)?m[ae]n(?:'s)?\b|\b(?:boy|girl|guy|lady|ladies)s?\b"
                     r"|\b(?:masculine|feminine|duet|choir)\b", re.IGNORECASE)
_RANGES = {"female": re.compile(r"\b(?:baritone|bass|tenor)\b(?= (?:vocals?|voice|singer))|\bbaritone\b", re.IGNORECASE),
           "male": re.compile(r"\b(?:soprano|mezzo(?:-soprano)?|alto)\b", re.IGNORECASE)}
_BARE_VOICE = re.compile(r"^(?:and\s+)?(?:vocals?|voices?|singers?|vocalists?|and)?$", re.IGNORECASE)


def clean_singer(singer: str) -> str:
    """A preset id ('female') or free text ('raspy female alto') -> prompt phrase, '' = keep the style's own."""
    text = re.sub(r"[\r\n,]+", " ", str(singer or "")).strip()[:80]
    hit = next((p for p in SINGER_PRESETS if text.lower() in (p["id"], p["name"].lower())), None)
    if hit:
        return hit["prompt"]
    text = re.sub(r"\s+", " ", text)
    if text and not re.search(r"\b(?:vocals?|voice|singers?|vocalist|rap\w*|choir)\b", text, re.IGNORECASE):
        text += " vocal"
    return text


def apply_singer(style: str, singer: str) -> str:
    """Rewrite a style prompt so the AI singer is `singer`. Empty singer -> style unchanged."""
    phrase = clean_singer(singer)
    if not phrase:
        return style
    low = phrase.lower()
    wants_gender = bool(_GENDER.search(phrase))
    female = bool(re.search(r"\b(?:female|woman|women|girl|lady|feminine)\b", low)) and "male and" not in low
    male = bool(re.search(r"\b(?<!fe)(?:male|man|men|boy|guy|masculine)\b", low)) and not female and "female" not in low
    parts = []
    for seg in (s.strip() for s in style.split(",")):
        if not seg:
            continue
        if wants_gender:
            seg = _GENDER.sub("", seg)
            if female:
                seg = _RANGES["female"].sub("", seg)
            elif male:
                seg = _RANGES["male"].sub("", seg)
            seg = re.sub(r"\s{2,}", " ", seg).strip(" -")
            if _BARE_VOICE.match(seg):
                continue
        parts.append(seg)
    # Language (e.g. "English") stays first; the singer goes right after it.
    at = 1 if parts and len(parts[0].split()) <= 2 and not re.search(r"\d|vocal|voice", parts[0], re.I) else 0
    parts.insert(at, phrase)
    return ", ".join(parts)


def safe_voice_name(name: str) -> str:
    """Same rule the voice trainer applies to the name it saves under."""
    name = "".join(c if c.isalnum() or c in "-_ " else "_" for c in (name or "").strip()).strip()
    return name


VOICE_RECORDING_TYPES = ("talking", "singing", "rapping")
VOICE_ENGINES = ("seedvc", "yingmusic")
VOICE_PITCH_MODES = ("keep song key", "octave to my range", "exact to my range")
VOICE_SETTINGS_DEFAULTS = {
    "voice_engine": "seedvc",
    "keep_backing": True,
    "backing_gain_db": -1.5,
    "voice_strength": 0.8,
    "diffusion_steps": 40,
    "cfg_rate": 0.7,
    "pitch_mode": "octave to my range",
    "pitch_shift": 0,
    "vocal_gain_db": 0.0,
    "reverb": 0.18,
    "polish": True,
}


def clean_voice_settings(raw: dict | None) -> dict:
    """Validate and normalize voice clone + mix tuning options, filling defaults."""
    out = dict(VOICE_SETTINGS_DEFAULTS)
    if not raw:
        return out
    if not isinstance(raw, dict):
        raise ValueError("Voice settings must be an object.")
    if "voice_engine" in raw and raw["voice_engine"] is not None:
        ve = str(raw["voice_engine"]).strip().lower()
        if ve not in VOICE_ENGINES:
            raise ValueError("Unknown voice engine.")
        out["voice_engine"] = ve
    if "keep_backing" in raw:
        out["keep_backing"] = bool(raw["keep_backing"])
    if "polish" in raw:
        out["polish"] = bool(raw["polish"])
    if "pitch_mode" in raw and raw["pitch_mode"] is not None:
        pm = str(raw["pitch_mode"])
        if pm not in VOICE_PITCH_MODES:
            raise ValueError("Unknown pitch mode.")
        out["pitch_mode"] = pm

    def _num(key, lo, hi, as_int=False):
        if key not in raw or raw[key] is None:
            return
        try:
            val = float(raw[key])
        except (TypeError, ValueError):
            raise ValueError(f"Invalid value for {key}.") from None
        if val < lo or val > hi:
            raise ValueError(f"{key} must be between {lo} and {hi}.")
        out[key] = int(round(val)) if as_int else round(val, 3)

    _num("backing_gain_db", -24.0, 6.0)
    _num("voice_strength", 0.0, 1.0)
    _num("diffusion_steps", 10, 80, as_int=True)
    _num("cfg_rate", 0.0, 1.0)
    _num("pitch_shift", -12, 12, as_int=True)
    _num("vocal_gain_db", -12.0, 12.0)
    _num("reverb", 0.0, 0.7)
    return out


VOICE_TRAIN_DEFAULTS = {
    "training_steps": 300,
    "batch_size": 2,
    "learning_rate": 1e-5,
    "replay_ratio": 0.5,
    "freeze_regulator": True,
}


def clean_voice_train_settings(raw: dict | None) -> dict:
    """Validate and normalize Seed-VC voice training hyperparameters, filling defaults."""
    import math
    out = dict(VOICE_TRAIN_DEFAULTS)
    if not raw:
        return out
    if not isinstance(raw, dict):
        raise ValueError("Training settings must be an object.")
    if "freeze_regulator" in raw and raw["freeze_regulator"] is not None:
        v = raw["freeze_regulator"]
        if isinstance(v, str):
            out["freeze_regulator"] = v.strip().lower() not in ("0", "false", "no", "off", "")
        else:
            out["freeze_regulator"] = bool(v)

    def _num(key, lo, hi, as_int=False, digits=6):
        if key not in raw or raw[key] is None:
            return
        try:
            val = float(raw[key])
        except (TypeError, ValueError):
            raise ValueError(f"Invalid value for {key}.") from None
        if not math.isfinite(val) or val < lo or val > hi:
            raise ValueError(f"{key} must be between {lo} and {hi}.")
        out[key] = int(round(val)) if as_int else round(val, digits)

    _num("training_steps", 50, 3000, as_int=True)
    _num("batch_size", 1, 4, as_int=True)
    _num("learning_rate", 1e-6, 5e-4, digits=8)
    _num("replay_ratio", 0.0, 0.5, digits=3)
    return out


def clean_voice_recording_type(recording_type: str) -> str:
    if recording_type not in VOICE_RECORDING_TYPES:
        raise ValueError("Choose Talking, Singing, or Rapping for the recording type.")
    return recording_type


def _voice_metadata(name: str) -> dict:
    if not name or safe_voice_name(name) != name:
        raise FileNotFoundError(name)
    try:
        with open(os.path.join(VOICE_DIR, name + ".json"), encoding="utf-8") as fh:
            meta = json.load(fh)
        return meta if isinstance(meta, dict) else {}
    except (OSError, ValueError):
        return {}


def get_voice_recording_type(name: str) -> str:
    kind = _voice_metadata(name).get("recording_type", "talking")
    return kind if kind in VOICE_RECORDING_TYPES else "talking"


def set_voice_recording_type(name: str, recording_type: str) -> None:
    """Merge into the trainer's metadata without losing its fingerprint or steps."""
    import tempfile
    kind = clean_voice_recording_type(recording_type)
    meta = _voice_metadata(name)  # validates the exact name before resolving paths
    if not os.path.isfile(os.path.join(VOICE_DIR, name + ".pth")):
        raise FileNotFoundError(name)
    meta["recording_type"] = kind
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=VOICE_DIR,
                                         prefix=".recording-type-", suffix=".tmp", delete=False) as fh:
            temp_path = fh.name
            json.dump(meta, fh, ensure_ascii=False, indent=2)
        os.replace(temp_path, os.path.join(VOICE_DIR, name + ".json"))
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def voice_clip_mode(name: str) -> str:
    # Seed-VC has two reference pitch modes, not three different voice models.
    # Singing and rap performances both skip the extra speech-to-song offset.
    return "talking" if get_voice_recording_type(name) == "talking" else "singing"


def list_voices() -> list[dict]:
    voices = []
    if os.path.isdir(VOICE_DIR):
        for name in sorted(os.listdir(VOICE_DIR)):
            if not name.endswith(".pth"):
                continue
            stem = name[:-4]
            info = {"name": stem, "seconds": None, "trained": os.path.getmtime(os.path.join(VOICE_DIR, name)),
                    "has_preview": os.path.isfile(os.path.join(VOICE_DIR, stem + ".wav"))}
            meta = _voice_metadata(stem)
            info["seconds"] = meta.get("seconds")
            kind = meta.get("recording_type", "talking")
            info["recording_type"] = kind if kind in VOICE_RECORDING_TYPES else "talking"
            if meta.get("steps") is not None:
                info["steps"] = meta.get("steps")
            for k in ("batch_size", "learning_rate", "replay_ratio", "freeze_regulator"):
                if k in meta:
                    info[k] = meta[k]
            voices.append(info)
    return voices


def voice_preview_path(name: str) -> str:
    """Only serve the saved recording paired with an existing trained voice."""
    if not name or safe_voice_name(name) != name:
        raise FileNotFoundError(name)
    if name not in [v["name"] for v in list_voices()]:
        raise FileNotFoundError(name)
    path = os.path.join(VOICE_DIR, name + ".wav")
    if not os.path.isfile(path):
        raise FileNotFoundError(name)
    return path


def _recycle(paths: list[str]) -> bool:
    """Send files to the Windows Recycle Bin (so a delete can be undone)."""
    if os.name != "nt" or not paths:
        return False
    import ctypes
    from ctypes import wintypes

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT),
                    ("pFrom", wintypes.LPCWSTR), ("pTo", wintypes.LPCWSTR),
                    ("fFlags", ctypes.c_ushort), ("fAnyOperationsAborted", wintypes.BOOL),
                    ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR)]

    FO_DELETE, FOF_SILENT, FOF_NOCONFIRMATION, FOF_ALLOWUNDO, FOF_NOERRORUI = 3, 0x4, 0x10, 0x40, 0x400
    op = SHFILEOPSTRUCTW(None, FO_DELETE, "\0".join(os.path.normpath(p) for p in paths) + "\0\0", None,
                         FOF_SILENT | FOF_NOCONFIRMATION | FOF_ALLOWUNDO | FOF_NOERRORUI, False, None, None)
    try:
        result = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    except Exception:
        return False
    return result == 0 and not any(os.path.exists(p) for p in paths)


def delete_voice(name: str) -> str:
    """Remove a trained voice. Returns 'recycled' (in the Recycle Bin) or 'deleted'."""
    if name not in [v["name"] for v in list_voices()]:
        raise FileNotFoundError(name)
    paths = [os.path.join(VOICE_DIR, name + ext) for ext in (".pth", ".wav", ".json")]
    paths = [p for p in paths if os.path.isfile(p)]
    if _recycle(paths):
        return "recycled"
    for path in paths:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
    return "deleted"


# ------------------------------------------------------------------ song models
# Section 3's "Song model" choices. "full" is the YuE2-3B folder the app has
# always used. Anything named yue2*.safetensors in <models>/checkpoints is a
# single-file build of the same model; the INT8 one is what small cards need.
# Numbers measured on an RTX 5080 (scripts_test/vram_probe.py, native_probe.py).
FULL_SONG_MODEL = {"id": "full", "kind": "yue2", "name": "YuE2 3B · full", "note": "fastest, needs a 12 GB+ card",
                   "file": "", "vram_gb": 10.6, "needs_gb": 11.5, "download_gb": 7.8}
INT8_FILE = "yue2_3b_int8_convrot.safetensors"
INT8_REPO = "Comfy-Org/YuE2"


def checkpoint_path(name: str) -> str:
    """A single-file YuE2 checkpoint in <models>/checkpoints (name only, no folders)."""
    if not name or os.path.basename(name) != name or not name.endswith(".safetensors"):
        raise ValueError("Unknown song model.")
    path = os.path.join(MODELS_DIR, "checkpoints", name)
    if not os.path.isfile(path):
        raise ValueError(f"Song model '{name}' is not in the checkpoints folder.")
    return path


FULL_SONG_REPOS = (("m-a-p/YuE2-3B", "YuE2-3B"), ("m-a-p/YuE2-Vae", "YuE2-Vae"))

# Native Apple Silicon MLX weights (4.2 GB 8-bit / 3.4 GB 4-bit AR + 8-bit NAR).
# Avoids PyTorch MPS's 40+ GB Metal allocator blowup on macOS.
MLX_REPO = "ahmadw/YuE2-3B-MLX"
MLX_CODE_FILES = ("yue2_model.py", "yue2_vae.py", "generate.py")
MLX_WEIGHT_FILES = (
    "model.safetensors", "vae.safetensors", "config.json",
    "vae_config.json", "qwen.tiktoken", "yue2_generation_config.json",
)
MLX_8BIT_MODEL = {
    "id": "mlx-8bit", "kind": "mlx", "variant": "8bit",
    "name": "YuE2 3B · MLX 8-bit", "note": "Apple Silicon native, near-full quality",
    "file": "", "vram_gb": 6.5, "needs_gb": 8.0, "download_gb": 4.2,
}
MLX_4BIT_MODEL = {
    "id": "mlx-4bit", "kind": "mlx", "variant": "4bit",
    "name": "YuE2 3B · MLX 4-bit", "note": "Apple Silicon compact, for 16 GB Macs",
    "file": "", "vram_gb": 5.0, "needs_gb": 6.0, "download_gb": 3.4,
}
MLX_MODELS = (MLX_8BIT_MODEL, MLX_4BIT_MODEL)


def yue2_root() -> str:
    return os.path.abspath(CFG.get("model_roots", {}).get("yue2", os.path.join(MODELS_DIR, "YuE2")))


def mlx_root() -> str:
    return os.path.join(yue2_root(), "YuE2-3B-MLX")


def mlx_variant_dir(variant: str = "8bit") -> str:
    return os.path.join(mlx_root(), variant)


def mlx_song_model_installed(variant: str = "8bit") -> bool:
    root = mlx_root()
    vdir = mlx_variant_dir(variant)
    return (
        all(os.path.isfile(os.path.join(root, name)) for name in MLX_CODE_FILES)
        and all(os.path.isfile(os.path.join(vdir, name)) for name in MLX_WEIGHT_FILES)
    )


def download_mlx_song_model(variant: str = "8bit") -> None:
    """Fetch the quantized Apple Silicon MLX YuE2-3B package (3.4-4.2 GB, once)."""
    if variant not in ("8bit", "4bit", "bf16"):
        raise ValueError(f"Unknown MLX variant '{variant}'.")
    if mlx_song_model_installed(variant):
        print(f"[studio] reusing {mlx_variant_dir(variant)}", flush=True)
        return
    from huggingface_hub import snapshot_download
    root = mlx_root()
    print(f"[studio] downloading {MLX_REPO} ({variant}) to {root}", flush=True)
    snapshot_download(MLX_REPO, local_dir=root, allow_patterns=["*.py", f"{variant}/*"])


def pick_mac_song_model(ram_gb: float | None = None) -> str:
    """What 'Auto' means on Apple Silicon Macs: 8-bit on 24 GB+, 4-bit on 16 GB."""
    if ram_gb is None:
        try:
            import device as _dev
            ram_gb = _dev.system_ram_gb()
        except Exception:
            ram_gb = 24.0
    preferred = "mlx-4bit" if ram_gb < 24 else "mlx-8bit"
    other = "mlx-8bit" if preferred == "mlx-4bit" else "mlx-4bit"
    if not mlx_song_model_installed(preferred.split("-", 1)[1]) and mlx_song_model_installed(other.split("-", 1)[1]):
        return other
    return preferred


def full_song_model_installed() -> bool:
    """Both folders hold a finished model.safetensors (Hugging Face only moves
    the file into place once it is complete, so a half download does not count)."""
    return all(os.path.isfile(os.path.join(yue2_root(), name, "model.safetensors"))
               for _repo, name in FULL_SONG_REPOS)


def download_full_song_model() -> None:
    """Fetch whatever is missing of YuE2-3B + YuE2-Vae (about 7.8 GB, once)."""
    from huggingface_hub import snapshot_download
    for repo, name in FULL_SONG_REPOS:
        target = os.path.join(yue2_root(), name)
        if os.path.isfile(os.path.join(target, "model.safetensors")):
            print(f"[studio] reusing {target}", flush=True)
            continue
        print(f"[studio] downloading {repo} to {target}", flush=True)
        snapshot_download(repo, local_dir=target)


def download_int8_song_model() -> None:
    """Fetch the single-file INT8 song model for small cards (about 4 GB, once)."""
    if os.path.isfile(os.path.join(MODELS_DIR, "checkpoints", INT8_FILE)):
        print(f"[studio] reusing {INT8_FILE}", flush=True)
        return
    from huggingface_hub import hf_hub_download
    print(f"[studio] downloading {INT8_REPO}/{INT8_FILE}", flush=True)
    hf_hub_download(INT8_REPO, f"checkpoints/{INT8_FILE}", local_dir=MODELS_DIR)


# ---- ACE Music v1 Flash (local looped-transformer + 2B DiT, via standalone `acemusic` service).
# Runs in its own isolated uv-managed environment so Python 3.13 / vLLM (NVIDIA) or MLX (Mac)
# never conflicts with OS Studio's venv. Never picked by "Auto".
ACEMUSIC_FLASH_MODEL = {
    "id": "acemusic-flash",
    "kind": "acemusic",
    "name": "ACE Music v1 Flash",
    "note": "fast 48 kHz · ABC scores & covers",
    "file": "",
    "vram_gb": 8.0,
    "needs_gb": 8.0,
    "download_gb": 13.0,
}

ACEMUSIC_HYBRID_MODEL = {
    "id": "acemusic-flash-yue2",
    "kind": "acemusic_yue2",
    "name": "ACE Music v1 Flash + YuE2 audio (hybrid)",
    "note": "Flash composition · YuE2 high-fidelity audio",
    "file": "",
    "vram_gb": 10.6,
    "needs_gb": 10.6,
    "download_gb": 13.0,
}


def acemusic_flash_installed() -> bool:
    """True when the `acemusic` executable and Flash model folders (lm + dit + decoder) exist."""
    import shutil
    root = os.path.join(MODELS_DIR, "acemusic_flash")
    exe = "acemusic.exe" if os.name == "nt" else "acemusic"
    has_bin = (
        os.path.isfile(os.path.join(root, "bin", exe))
        or os.path.isfile(os.path.join(os.path.expanduser("~"), ".local", "bin", exe))
        or bool(shutil.which("acemusic"))
    )
    if not has_bin:
        return False
    mdir = os.path.join(root, "models")
    def _nonempty(p: str) -> bool:
        try:
            if not os.path.isdir(p):
                return False
            with os.scandir(p) as it:
                return any(it)
        except OSError:
            return False
    has_lm = any(
        _nonempty(os.path.join(mdir, name))
        for name in ("lm", "lm-int8", "lm-int4", "lm-fp8", "lm-mxfp8", "lm-mlx-4bit", "lm-mlx-8bit")
    )
    return has_lm and _nonempty(os.path.join(mdir, "dit")) and _nonempty(os.path.join(mdir, "decoder"))


def acemusic_hybrid_installed() -> bool:
    """True when ACE Music v1 Flash and at least one YuE2 acoustic renderer are on disk."""
    if not acemusic_flash_installed():
        return False
    if sys.platform == "darwin":
        return mlx_song_model_installed("8bit") or mlx_song_model_installed("4bit")
    return full_song_model_installed() or os.path.isfile(os.path.join(MODELS_DIR, "checkpoints", INT8_FILE))


def download_acemusic_flash(check_cancel=None) -> str:
    """Install the standalone `acemusic` runtime and ACE Music v1 Flash weights (~13 GB, once)."""
    import acemusic_flash
    return acemusic_flash.ensure_installed(MODELS_DIR, check_cancel=check_cancel)


# ---- ACE-Step 1.5 (test). A different engine run through the vendored ComfyUI
# core, the same way ComfyUI's own "audio_ace_step1_5" workflow does it:
# UNETLoader + DualCLIPLoader(ace) + VAELoader. Never picked by "Auto".
ACE15_REPO = "Comfy-Org/ace_step_1.5_ComfyUI_files"
ACE15_FILES = {                       # role -> (models subfolder, file name)
    "unet": ("diffusion_models", "acestep_v1.5_xl_sft_bf16.safetensors"),
    "te_small": ("text_encoders", "qwen_0.6b_ace15.safetensors"),
    "te_large": ("text_encoders", "qwen_4b_ace15.safetensors"),
    "vae": ("vae", "ace_1.5_vae.safetensors"),
}
ACE15_MODEL = {"id": "ace15-xl", "kind": "ace15", "name": "ACE-Step 1.5 XL · experimental",
               "note": "lower quality than YuE2", "file": "",
               "vram_gb": 12.0, "needs_gb": 12.0, "download_gb": 19.9}


# ACE-Step reads the style as a tag list and its text encoder has no notion of
# negation: "no chorus singing" pushes toward chorus singing and "zero melody"
# fights the music, which comes out as harsh, garbled vocals. YuE2-tuned
# presets are full of such phrases, so ACE gets a cleaned copy.
_ACE_DROP = re.compile(r"^\s*(?:no|zero|without|not|never|avoid|minus)\b|^\s*like\b", re.IGNORECASE)


def ace_style(style: str) -> str:
    """A YuE2-style prompt -> ACE-Step tags: drop negated and 'like ...' phrases."""
    tags = [seg.strip() for seg in (style or "").split(",") if seg.strip()]
    kept = [tag for tag in tags if not _ACE_DROP.search(tag)]
    return ", ".join(kept or tags)


_KEY = re.compile(r"\b([A-G])\s*([#b♯♭]?)\s*(major|minor|maj|min)\b", re.IGNORECASE)
_METER = re.compile(r"\b([2346])/(4|8)\b")


def ace_song_settings(style: str) -> dict:
    """Key and time signature written in the style ("E minor", "6/8") -> ACE-Step settings.
    Missing ones are left out so ACE picks them itself."""
    found = {}
    key = _KEY.search(style or "")
    if key:
        accidental = {"♯": "#", "♭": "b", "B": "b"}.get(key.group(2), key.group(2))
        mode = "minor" if key.group(3).lower().startswith("min") else "major"
        found["keyscale"] = f"{key.group(1).upper()}{accidental} {mode}"
    meter = _METER.search(style or "")
    found["timesignature"] = int(meter.group(1)) if meter else 4
    return found


_SECTION_TAG = re.compile(r"^\s*\[([a-z][a-z \-]*?)(\s*\d*)\]\s*$", re.IGNORECASE | re.MULTILINE)


def ace_lyrics(lyrics: str) -> str:
    """[verse] / [pre-chorus] -> [Verse] / [Pre-Chorus], the form ACE-Step was trained on."""
    def title(match):
        return "[" + "-".join(p.capitalize() for p in match.group(1).strip().split("-")).title() + match.group(2) + "]"
    return _SECTION_TAG.sub(title, lyrics or "")


def ace15_path(role: str) -> str:
    """Where an ACE-Step 1.5 file is: ComfyUI's ace-step1.5 subfolder first, then
    the plain folder. Missing files resolve to the subfolder (download target)."""
    sub, name = ACE15_FILES[role]
    home = os.path.join(MODELS_DIR, sub, "ace-step1.5", name)
    for path in (home, os.path.join(MODELS_DIR, sub, name)):
        if os.path.isfile(path):
            return path
    return home


def ace15_installed() -> bool:
    return all(os.path.isfile(ace15_path(role)) for role in ACE15_FILES)


def download_ace15() -> None:
    """Fetch whatever is missing of ACE-Step 1.5 XL (up to about 20 GB, once)."""
    import shutil
    from huggingface_hub import hf_hub_download
    for role, (sub, name) in ACE15_FILES.items():
        target = ace15_path(role)
        if os.path.isfile(target):
            print(f"[studio] reusing {target}", flush=True)
            continue
        print(f"[studio] downloading {ACE15_REPO}/{name}", flush=True)
        got = hf_hub_download(ACE15_REPO, f"split_files/{sub}/{name}",
                              local_dir=os.path.join(MODELS_DIR, "_ace15_download"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.move(got, target)
    shutil.rmtree(os.path.join(MODELS_DIR, "_ace15_download"), ignore_errors=True)


def song_models() -> list[dict]:
    models: list[dict] = []
    if sys.platform == "darwin":
        for spec in MLX_MODELS:
            models.append(dict(spec, installed=mlx_song_model_installed(spec["variant"])))
    models.append(dict(FULL_SONG_MODEL, installed=full_song_model_installed()))
    try:
        files = sorted(f for f in os.listdir(os.path.join(MODELS_DIR, "checkpoints"))
                       if f.lower().startswith("yue2") and f.lower().endswith(".safetensors"))
    except OSError:
        files = []
    if INT8_FILE not in files:
        files.insert(0, INT8_FILE)                    # offered even before it is downloaded
    for name in files:
        small = "int8" in name.lower()
        models.append({
            "id": name, "kind": "native", "file": name, "download_gb": 4.0 if small else None, "installed": os.path.isfile(os.path.join(MODELS_DIR, "checkpoints", name)),
            "name": "YuE2 3B · INT8" if name == INT8_FILE else name[:-len(".safetensors")],
            "note": "small, for 8 GB cards" if small else "single file",
            "vram_gb": 6.5 if small else 10.6, "needs_gb": 6.5 if small else 11.5,
        })
    models.append(dict(ACEMUSIC_FLASH_MODEL, installed=acemusic_flash_installed()))
    models.append(dict(ACEMUSIC_HYBRID_MODEL, installed=acemusic_hybrid_installed()))
    models.append(dict(ACE15_MODEL, installed=ace15_installed()))   # last: experimental, YuE2 sounds better
    return models


def get_song_model(model_id: str) -> dict:
    for model in song_models():
        if model["id"] == model_id:
            return model
    raise ValueError("Unknown song model.")


def pick_song_model(total_gb: float) -> str:
    """What 'Auto' means on a card with this much memory."""
    models = {m["id"]: m for m in song_models()}
    small = models.get(INT8_FILE)
    if total_gb < 11.5 and small:                    # downloads on first song if missing
        return INT8_FILE
    if not models["full"]["installed"] and small and small["installed"]:
        return INT8_FILE
    return "full"


# ------------------------------------------------------------------ song structure
# Step 2's "Song structure": which sections the lyrics writer must produce, in
# order, and how many lines each gets. An [intro] is instrumental (no words).
SECTIONS = ["intro", "verse", "pre-chorus", "chorus", "bridge", "outro"]
DEFAULT_STRUCTURE = ["verse", "chorus", "verse", "chorus", "bridge", "outro"]
DEFAULT_LINES = 4
SECONDS_PER_LINE = 3.9            # measured: 24 sung lines -> 93 s songs
_MULTIPLIER = re.compile(r"^[ \t]*\d+[ \t]*[x×][ \t]*(?=\[)", re.IGNORECASE | re.MULTILINE)


def clean_structure(structure, lines) -> tuple[list[str], int]:
    """Validate what the page sent; fall back to the default song shape."""
    names = [str(s).strip().lower() for s in (structure or [])]
    names = [s for s in names if s in SECTIONS][:16]
    if not any(s != "intro" for s in names):
        names = list(DEFAULT_STRUCTURE)
    try:
        lines = int(lines)
    except (TypeError, ValueError):
        lines = DEFAULT_LINES
    return names, max(2, min(8, lines))


def section_lines(name: str, lines: int) -> int:
    """How many lyric lines one section gets."""
    if name == "intro":
        return 0                                  # instrumental
    if name == "pre-chorus":
        return max(2, lines // 2)
    return lines


def lyrics_length_plan(structure, lines, target_seconds=None, max_seconds=360) -> dict:
    """Plan lyric counts, not audio timing. Estimates are deliberately approximate.

    Repeated section names share a count. A bounded DP first minimizes timing
    error, then weighted deviation from a balanced shape (pre-chorus half size).
    Auto retains the historical per-section counts and token ceiling.
    """
    structure, lines = clean_structure(structure, lines)
    if target_seconds is not None:
        if type(target_seconds) is not int or not 30 <= target_seconds <= 360:
            raise ValueError("Target length must be an integer from 30 seconds to 6:00 (360 seconds).")
        if target_seconds > max_seconds:
            raise ValueError(f"Target length exceeds the {max_seconds // 60}:{max_seconds % 60:02d} graphics memory limit.")
    intro_seconds = 8 if "intro" in structure else 0
    counts = [section_lines(name, lines) for name in structure]
    if target_seconds is not None:
        groups = list(dict.fromkeys(name for name in structure if name != "intro"))
        occurrences = {name: structure.count(name) for name in groups}
        weights = {name: 0.5 if name == "pre-chorus" else 1.0 for name in groups}
        scale = ((target_seconds - intro_seconds) / SECONDS_PER_LINE /
                 sum(occurrences[name] * weights[name] for name in groups))
        # total sung lines -> (balance cost, chosen counts). Small bounded state:
        # at most 16 sections * 32 lines, independent of the requested duration.
        states = {0: (0.0, ())}
        for name in groups:
            next_states = {}
            multiple, weight = occurrences[name], weights[name]
            for total, (cost, chosen) in states.items():
                for count in range(1, 33):
                    new_total = total + multiple * count
                    candidate = (cost + multiple * (count - weight * scale) ** 2 / weight,
                                 chosen + (count,))
                    if new_total not in next_states or candidate < next_states[new_total]:
                        next_states[new_total] = candidate
            states = next_states
        best = min(states, key=lambda total: (
            abs(total * 39 + intro_seconds * 10 - target_seconds * 10),
            states[total]))
        by_name = dict(zip(groups, states[best][1]))
        counts = [0 if name == "intro" else by_name[name] for name in structure]
    total_lines = sum(counts)
    return {"counts": counts, "total_lines": total_lines,
            "estimated_seconds": round(total_lines * SECONDS_PER_LINE + intro_seconds, 1),
            "target_seconds": target_seconds, "limit_seconds": max_seconds}


def lyrics_prompt(structure: list[str], lines: int, counts=None) -> str:
    """The lyrics writer's instructions for one song shape."""
    outline = []
    for number, name in enumerate(structure, 1):
        count = section_lines(name, lines) if counts is None else counts[number - 1]
        outline.append(f"{number}. [{name}] - " + (f"{count} lines" if count else "no lines, instrumental"))
    rules = [
        "Write YuE2 song lyrics only. No title, no subtitle, no markdown, no commentary.",
        f"Follow this outline exactly, top to bottom. It has {len(structure)} sections. "
        "Stop after the last one and do not add any other section:",
        "\n".join(outline),
        "Format: the tag alone on its own line, exactly as shown (lowercase, square brackets), "
        "then that section's lines, then a blank line. Do not write the outline numbers, "
        "the line counts or '2x'.",
    ]
    if structure.count("chorus") > 1:
        rules.append("Every [chorus] repeats the same words.")
    return "\n".join(rules)


def fit_lyrics(text: str, structure: list[str], lines: int, counts=None) -> str:
    """Make the writer's text match the requested shape: sections in the asked
    order, extra sections dropped, over-long sections trimmed, a missing repeat
    of the chorus filled in. Text without any section tags is left alone."""
    blocks, name = [], None
    for raw in strip_multipliers(text).splitlines():
        line = raw.strip()
        tag = re.match(r"^\[\s*([^\]]+?)\s*\]$", line)
        if tag:
            name = re.sub(r"\s*\d+$", "", tag.group(1).strip().lower()).replace("prechorus", "pre-chorus").replace("pre chorus", "pre-chorus")
            blocks.append([name, []])
        elif line and blocks:
            blocks[-1][1].append(line)
    if not blocks:
        return text
    used, out, first = set(), [], {}
    for position, want in enumerate(structure):
        count = section_lines(want, lines) if counts is None else counts[position]
        got = None
        for index, (have, body) in enumerate(blocks):
            if index not in used and have == want and (body or not count):
                used.add(index)
                got = body
                break
        if got is None:
            got = first.get(want) if want in ("chorus", "pre-chorus") else None
        if got is None and count:
            continue                               # the writer skipped it; nothing to sing
        body = (got or [])[:count]
        first.setdefault(want, body)
        out.append("\n".join([f"[{want}]"] + body))
    return "\n\n".join(out) if any("\n" in block for block in out) else text


def lyrics_budget(structure: list[str], lines: int, counts=None) -> int:
    """How many tokens the writer may use for this shape."""
    sung = sum(section_lines(name, lines) for name in structure) if counts is None else sum(counts)
    return max(260, min(1500 if counts is None else 3000, 90 + sung * 24))


def strip_multipliers(text: str) -> str:
    """'2x [verse]' -> '[verse]'. The song model would sing the '2x' out loud
    and the section tag would be lost."""
    return _MULTIPLIER.sub("", text or "")


# ------------------------------------------------------------------ lyrics writers
# Section 1's "Lyrics writer" choices. `vram_gb` and `load_s` were measured on
# an RTX 5080 with scripts_test/lyrics_probe.py (model loaded and writing).
# The 8-bit / 4-bit options reuse the 4B files already on disk — nothing extra
# to download — and shrink the model as it loads (bitsandbytes).
LYRICS_WRITERS = [
    {"id": "qwen4b", "name": "Qwen 4B", "note": "full size", "bits": 16,
     "folder": "Qwen3-VL-4B-Instruct", "repo": "Qwen/Qwen3-VL-4B-Instruct",
     "vram_gb": 8.4, "download_gb": 8.3},
    {"id": "qwen4b-4bit", "name": "Qwen 4B · 4-bit", "note": "half the memory, same speed", "bits": 4,
     "folder": "Qwen3-VL-4B-Instruct", "repo": "Qwen/Qwen3-VL-4B-Instruct",
     "vram_gb": 4.1, "download_gb": 8.3},
    {"id": "qwen4b-8bit", "name": "Qwen 4B · 8-bit", "note": "half the memory, 4x slower", "bits": 8,
     "folder": "Qwen3-VL-4B-Instruct", "repo": "Qwen/Qwen3-VL-4B-Instruct",
     "vram_gb": 4.6, "download_gb": 8.3},
    {"id": "qwen2b", "name": "Qwen 2B", "note": "smaller model, fastest", "bits": 16,
     "folder": "Qwen3-VL-2B-Instruct", "repo": "Qwen/Qwen3-VL-2B-Instruct",
     "vram_gb": 4.1, "download_gb": 4.3},
]
DEFAULT_WRITER = "qwen4b"
SMALL_CARD_WRITER = "qwen4b-4bit"    # Auto on cards under 11.5 GB


def writer_dir(writer: dict) -> str:
    """Where this writer's files are (or will be downloaded to)."""
    home = os.path.join(MODELS_DIR, "LLM", "Qwen-VL", writer["folder"])
    for path in (home, os.path.join(MODELS_DIR, writer["folder"])):
        if os.path.isfile(os.path.join(path, "config.json")):
            return path
    return home


def writer_installed(writer: dict) -> bool:
    path = writer_dir(writer)
    try:
        return os.path.isfile(os.path.join(path, "config.json")) and any(
            name.endswith(".safetensors") for name in os.listdir(path))
    except OSError:
        return False


def get_writer(writer_id: str) -> dict:
    for writer in LYRICS_WRITERS:
        if writer["id"] == writer_id:
            return writer
    raise KeyError(writer_id)


def lyrics_writers() -> list[dict]:
    return [{"id": w["id"], "name": w["name"], "note": w["note"], "vram_gb": w["vram_gb"],
             "download_gb": w["download_gb"], "installed": writer_installed(w)}
            for w in LYRICS_WRITERS]


# ------------------------------------------------------------------ models
def model_check() -> list[dict]:
    """What the pipeline needs on disk, for the first-run banner."""
    if sys.platform == "darwin":
        ok = mlx_song_model_installed("8bit") or mlx_song_model_installed("4bit")
        return [
            {"name": "YuE2-3B MLX (Apple Silicon song model)", "path": mlx_root(),
             "ok": ok, "required": True},
        ]
    yue2 = yue2_root()
    return [
        {"name": "YuE2-3B (song model)", "path": os.path.join(yue2, "YuE2-3B"),
         "ok": os.path.isfile(os.path.join(yue2, "YuE2-3B", "model.safetensors")), "required": True},
        {"name": "YuE2-Vae (audio decoder)", "path": os.path.join(yue2, "YuE2-Vae"),
         "ok": os.path.isfile(os.path.join(yue2, "YuE2-Vae", "model.safetensors")), "required": True},
    ]


# ------------------------------------------------------------------ covers (SheetSage2 scores)
def score_has_chords(abc: str) -> bool:
    """A chord-annotated score ("Em" symbols) needs full planning; a bare melody uses melody."""
    return bool(re.search(r'"[A-G][^"]*"', abc or ""))


COVERS_DIR = os.path.join(os.path.abspath(CFG["input_dir"]), "covers")
SHEETSAGE_FILE = "sheetsage2_bf16.safetensors"          # Comfy-Org/YuE2 audio_encoders/, 1.4 GB, CC BY-NC 4.0
SHEETSAGE_REPO = INT8_REPO
COVER_AUDIO = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus")
# SheetSage2 section names -> the lyric tags YuE2 knows (SheetSage2 node's own aliases).
_COVER_TAGS = {"silence": "intro", "instrumental": "interlude", "solo": "interlude", "fade-out": "outro",
               "pre-outro": "outro", "intro and verse": "verse", "verse and pre-chorus": "verse",
               "pre-chorus and chorus": "chorus", "post-chorus": "chorus", "rap": "verse", "theme": "verse",
               "loop": "interlude", "preshot": "intro"}


def sheetsage_path() -> str:
    return os.path.join(MODELS_DIR, "audio_encoders", SHEETSAGE_FILE)


def download_sheetsage() -> None:
    """The song-listening model for covers (1.4 GB, once)."""
    if os.path.isfile(sheetsage_path()):
        return
    from huggingface_hub import hf_hub_download
    hf_hub_download(SHEETSAGE_REPO, f"audio_encoders/{SHEETSAGE_FILE}", local_dir=MODELS_DIR)


def cover_tag(name: str) -> str:
    name = re.sub(r"\s+", " ", str(name or "").strip().lower())
    return _COVER_TAGS.get(name, name or "verse")


def _abc_header(abc: str, field: str) -> str:
    match = re.search(rf"^{field}:\s*(.+)$", abc or "", re.MULTILINE)
    return match.group(1).strip() if match else ""


def score_summary(abc: str) -> dict:
    """Key, tempo and the section list of a SheetSage2 score, with how many lyric lines
    each sung section holds (its sung bars at the score's tempo, ~3.9 s per line)."""
    key, meter, tempo = _abc_header(abc, "K"), _abc_header(abc, "M"), _abc_header(abc, "Q")
    bpm = int(re.search(r"=\s*(\d+)", tempo).group(1)) if re.search(r"=\s*(\d+)", tempo) else 0
    beats, unit = 4, 4
    if re.fullmatch(r"\d+/\d+", meter):
        beats, unit = (int(x) for x in meter.split("/"))
    bar_seconds = (beats * 4 / unit) * 60.0 / bpm if bpm else 2.0
    sections, voice = [], None
    for line in (abc or "").splitlines():
        if line.startswith("% "):
            sections.append({"name": line[2:].strip(), "tag": cover_tag(line[2:]), "sung_bars": 0})
        elif line.startswith("V:"):
            voice = line.split()[1] if len(line.split()) > 1 else None
        elif sections and voice == "Vocal" and not re.match(r"^[A-Za-z]:", line):
            bars = re.sub(r'"[^"]*"', "", line).split("|")
            sections[-1]["sung_bars"] += sum(1 for bar in bars if re.search(r"[A-Ga-g]", bar))
    for section in sections:
        bars = section.pop("sung_bars")
        section["sung"] = bars > 0
        section["lines"] = max(1, min(16, round(bars * bar_seconds / SECONDS_PER_LINE))) if bars else 0
    return {"key": key, "bpm": bpm, "meter": meter, "sections": sections}


def cover_lyrics(sections: list[dict], timed_lines=None) -> str:
    """Section tags in the score's order, filled with transcribed lines by time when given.
    sections: [{tag, start, end, sung?}], timed_lines: [(seconds, text)]."""
    if not sections:
        return ""
    timed = sorted((float(t), str(text).strip()) for t, text in (timed_lines or []) if str(text).strip())
    buckets: list[list[str]] = [[] for _ in sections]
    for t, text in timed:
        idx = len(sections) - 1
        for i, section in enumerate(sections):
            start = float(section.get("start", 0))
            end = float(section.get("end", 0)) if i < len(sections) - 1 else float("inf")
            if (i == 0 and t < end) or (start <= t < end):
                idx = i
                break
        sec = sections[idx]
        if sec.get("sung") is False and sec.get("tag") in ("interlude", "intro"):
            # Skip Whisper guitar-solo/intro hallucinations in unsung instrumental sections;
            # rescue a trailing line that ended right after the previous sung section.
            start = float(sec.get("start", 0))
            if idx > 0 and t - start <= 1.5 and sections[idx - 1].get("sung") is not False:
                buckets[idx - 1].append(text)
            continue
        buckets[idx].append(text)
    blocks = ["\n".join([f"[{sec['tag']}]"] + lines) for sec, lines in zip(sections, buckets)]
    return "\n\n".join(blocks).strip() + "\n"


def cover_id(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9]+", "-", str(name or "song")).strip("-")[:40] or "song"
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{stem}"


def _cover_file(cid: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9-]{1,80}", cid or ""):
        raise FileNotFoundError(cid)
    return os.path.join(COVERS_DIR, cid + ".json")


def save_cover(info: dict) -> dict:
    os.makedirs(COVERS_DIR, exist_ok=True)
    with open(_cover_file(info["id"]), "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=1)
    return cover_brief(info)


def get_cover(cid: str) -> dict:
    with open(_cover_file(cid), encoding="utf-8") as fh:
        return json.load(fh)


def cover_brief(info: dict) -> dict:
    """What the page needs (the scores stay on the server)."""
    return {k: info.get(k) for k in ("id", "name", "duration", "key", "bpm", "meter", "sections",
                                    "lyrics", "lyrics_source", "created", "song_id")}


def list_covers() -> list[dict]:
    out = []
    if os.path.isdir(COVERS_DIR):
        for name in os.listdir(COVERS_DIR):
            if name.endswith(".json"):
                try:
                    out.append(cover_brief(get_cover(name[:-5])))
                except (OSError, ValueError, FileNotFoundError):
                    continue
    return sorted(out, key=lambda c: c.get("created") or 0, reverse=True)


def delete_cover(cid: str) -> None:
    info = get_cover(cid)
    for path in (_cover_file(cid), info.get("audio") or ""):
        if path and os.path.commonpath([COVERS_DIR, os.path.abspath(path)]) == COVERS_DIR:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass


def group_words(words, min_words: int = 4, comma_words: int = 6, max_words: int = 9) -> list:
    """Whisper word timings [(start, end, word)] -> lyric lines [(end_seconds, line)].
    A line breaks before a capitalised word (Whisper capitalises sung line starts), after a
    comma or full stop once the line is long enough, at 9 words, or at a pause. Lines are
    placed by when they END: the first word's start time is often wrong."""
    lines, cur = [], []
    for start, end, text in words:
        text = str(text or "").strip()
        if start is None or not text:
            continue
        end = end if end is not None else start + 0.3
        if cur:
            prev = cur[-1][2]
            if ((text[0].isupper() and len(cur) >= min_words) or (prev.endswith(",") and len(cur) >= comma_words)
                    or (prev.endswith((".", "?", "!")) and len(cur) >= 3) or len(cur) >= max_words
                    or start - cur[-1][1] >= 1.5):
                lines.append(cur)
                cur = []
        cur.append((float(start), float(end), text))
    if cur:
        lines.append(cur)
    return [(line[-1][1], " ".join(w[2] for w in line).strip(" ,")) for line in lines]
