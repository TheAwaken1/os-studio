"""OS Studio — local web app (no ComfyUI server, no Gradio).

    start.bat            ->  python app.py
    http://127.0.0.1:7861

A small FastAPI server drives the pipeline in `service.py` and serves the
single-page UI in `web/`. One GPU job runs at a time; the page polls
`/api/job` for progress.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
import webbrowser

ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(ROOT, "shims"), os.path.join(ROOT, "engine"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import device as _device  # noqa: E402
import library  # noqa: E402
import update_check  # noqa: E402

APP_ID = "yue2-song-studio"
WEB = os.path.join(ROOT, "web")
LOG_DIR = os.path.join(ROOT, "logs")
CLIP_DIR = os.path.join(os.path.abspath(library.CFG["input_dir"]), "voice_clips")

STYLE_PRESETS = [
    {"name": "Spoken rap", "style": (
        "English, male voiceover rap, spoken word over a beat, zero melody, "
        "conversational, like reading lines to a friend, no chorus singing, "
        "minimal drums, 84 BPM")},
    {"name": "Pop", "style": "English, upbeat pop, bright vocals, catchy chorus, synth, 110 BPM"},
    {"name": "Country", "style": (
        "English, country ballad, warm male vocals, acoustic guitar, fiddle, "
        "storytelling, 90 BPM")},
    {"name": "Blues", "style": (
        "English, slow blues, gritty male vocals, slide guitar, brushed drums, "
        "smoky bar, 70 BPM")},
    {"name": "Rock", "style": "English, hard rock, powerful vocals, distorted guitars, 130 BPM"},
]

# The same quick picks written for ACE-Step 1.5: plain descriptions of what is in the
# song (ACE has no "no X"), plus a key. The page swaps to these when ACE-Step is picked;
# matching names let a chosen preset follow the switch.
ACE_STYLE_PRESETS = [
    {"name": "Spoken rap", "style": (
        "English, hip hop, male rap vocal, laid-back conversational flow, spoken-word "
        "storytelling, dry vocal upfront, minimal boom bap drums, deep bass, 84 BPM, A minor")},
    {"name": "Pop", "style": (
        "English, pop, bright lead vocal, catchy chorus, synth pop, punchy drums, "
        "polished radio mix, upbeat, 110 BPM, C major")},
    {"name": "Country", "style": (
        "English, country ballad, warm male vocal, acoustic guitar, fiddle, steel guitar, "
        "heartfelt storytelling, 90 BPM, G major")},
    {"name": "Blues", "style": (
        "English, slow blues, gritty soulful male vocal, slide guitar, brushed drums, "
        "smoky bar atmosphere, warm analog mix, 70 BPM, E minor")},
    {"name": "Rock", "style": (
        "English, hard rock, powerful male vocal, distorted guitars, driving drums, "
        "big anthemic chorus, 130 BPM, E minor")},
]


# ------------------------------------------------------------------ log capture
class LogBook:
    """Keeps the last lines printed by the engine for the Activity drawer."""

    def __init__(self, path: str, keep: int = 600):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path) and os.path.getsize(path) > 2_000_000:
            try:
                os.replace(path, path + ".old")
            except OSError:
                pass
        self._file = open(path, "a", encoding="utf-8", errors="replace")
        self._lines = collections.deque(maxlen=keep)
        self._seq = 0
        self._partial = ""
        self._lock = threading.Lock()

    def feed(self, text: str) -> None:
        with self._lock:
            self._partial += text
            while True:
                cut = min((i for i in (self._partial.find("\n"), self._partial.find("\r")) if i >= 0),
                          default=-1)
                if cut < 0:
                    break
                line, self._partial = self._partial[:cut].rstrip(), self._partial[cut + 1:]
                if line:
                    self._seq += 1
                    self._lines.append((self._seq, line))
                    self._file.write(time.strftime("%H:%M:%S ") + line + "\n")
            self._file.flush()

    def since(self, seq: int):
        with self._lock:
            return [{"n": n, "text": t} for n, t in self._lines if n > seq], self._seq


class Tee:
    def __init__(self, stream, book: LogBook):
        self._stream, self._book = stream, book

    def write(self, text):
        if self._stream is not None:
            try:
                self._stream.write(text)
            except Exception:
                pass
        self._book.feed(text)
        return len(text)

    def flush(self):
        if self._stream is not None:
            try:
                self._stream.flush()
            except Exception:
                pass

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self._stream, name)


LOG = LogBook(os.path.join(LOG_DIR, "studio.log"))
sys.stdout = Tee(sys.stdout, LOG)
sys.stderr = Tee(sys.stderr, LOG)


# ------------------------------------------------------------------ engine
class Engine:
    """Imports the heavy pipeline in the background so the page opens at once."""

    def __init__(self):
        self.state = "starting"      # starting | ready | error
        self.error = ""
        self.service = None
        self._ready = threading.Event()

    def warm_up(self):
        try:
            import service
            self.service = service
            self.state = "ready"
            print("[studio] engine ready", flush=True)
            try:
                ver = update_check.current_version()
                print(f"[studio] OS Studio {ver['full']}", flush=True)
            except Exception:
                pass
            if sys.platform == "darwin":
                try:
                    import torch
                    gpu = service.gpu_status()
                    ver = gpu.get("macos_version") or ""
                    os_tag = f"macOS {ver}" if ver else "macOS"
                    print(f"[studio] {os_tag} system: {gpu.get('name', 'Apple Silicon')} · "
                          f"{gpu.get('ram_gb', 0)} GB RAM · {gpu.get('total_gb', 0)} GB GPU budget · "
                          f"PyTorch {torch.__version__}", flush=True)
                except Exception:
                    pass
        except Exception as exc:
            traceback.print_exc()
            self.state, self.error = "error", f"{type(exc).__name__}: {exc}"
        finally:
            self._ready.set()

    def get(self):
        self._ready.wait()
        if self.state != "ready":
            raise RuntimeError(f"The engine failed to start — {self.error}")
        return self.service


ENGINE = Engine()


# ------------------------------------------------------------------ jobs
class Busy(RuntimeError):
    pass


class Jobs:
    def __init__(self):
        self._lock = threading.Lock()
        self._seq = 0
        self.job: dict | None = None

    def start(self, kind: str, fn) -> dict:
        with self._lock:
            if self.job and self.job["state"] == "running":
                raise Busy(self.job["kind"])
            self._seq += 1
            job = {"id": self._seq, "kind": kind, "state": "running", "started": time.time(),
                   "ended": None, "partial": None, "result": None, "error": None}
            self.job = job
        threading.Thread(target=self._run, args=(job, fn), daemon=True).start()
        return job

    def _run(self, job, fn):
        try:
            service = ENGINE.get()
            job["result"] = fn(service, job)
            job["state"] = "done"
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                job["state"] = "cancelled"
                raise
            if type(exc).__name__ in ("Cancelled", "InterruptProcessingException"):
                job["state"] = "cancelled"
            else:
                job["state"], job["error"] = "error", friendly_error(exc)
                print(f"[studio] {job['kind']} failed: {type(exc).__name__}: {exc}", flush=True)
        finally:
            if job["state"] == "running":
                job["state"] = "error"
            job["ended"] = time.time()

    def snapshot(self):
        job = self.job
        if not job:
            return None
        out = {k: job[k] for k in ("id", "kind", "state", "partial", "result", "error")}
        out["elapsed"] = round((job["ended"] or time.time()) - job["started"], 1)
        out["progress"] = None
        if job["state"] == "running":
            if ENGINE.state == "ready":
                out["progress"] = ENGINE.service.progress()
            else:
                out["progress"] = {"overall": 0.0, "stage": "engine", "label": "Starting the engine",
                                   "stage_frac": 0.0, "steps": []}
        return out


JOBS = Jobs()


def friendly_error(exc: Exception) -> str:
    text = f"{exc}".strip() or type(exc).__name__
    low = text.lower()
    if "out of memory" in low:
        return ("The graphics card ran out of memory. Close other GPU apps "
                "(ComfyUI, games, browsers with video) and try again.")
    if isinstance(exc, ImportError) or "dlopen(" in low:
        return f"A Python library failed to load: {text}"
    if isinstance(exc, FileNotFoundError) or "no such file" in low:
        return f"A model file is missing: {text}"
    return text.replace("[SongVoice] ", "").replace("[SongLRC] ", "")


# ------------------------------------------------------------------ API
app = FastAPI(title="OS Studio", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=WEB), name="static")


class LyricsBody(BaseModel):
    idea: str
    writer: str = ""
    structure: list[str] = []
    lines: int = library.DEFAULT_LINES
    target_seconds: int | None = Field(default=None, strict=True)
    memory: str = "auto"


class LyricsPlanBody(BaseModel):
    structure: list[str] = []
    lines: int = library.DEFAULT_LINES
    target_seconds: int | None = Field(default=None, strict=True)
    memory: str = "auto"


class SongBody(BaseModel):
    lyrics: str
    style: str
    seed: int | None = None
    cot: str = "off"
    voice: str = ""
    singer: str = ""
    title: str = ""
    idea: str = ""
    memory: str = "auto"
    model: str = "auto"
    instrumental: bool = False      # no vocals: lyrics are ignored
    cover_id: str = ""              # follow the melody of an analysed song (POST /api/covers)
    cover_follow: str = "melody"    # "melody" or "full" (melody + chords)
    voice_settings: dict | None = None
    fast_direct: bool = False       # opt-in CFG 1.0 single-branch AR when cot == "off"


class RecloneBody(BaseModel):
    voice: str
    voice_settings: dict | None = None


def _gpu():
    if ENGINE.state != "ready":
        return None
    try:
        return ENGINE.service.gpu_status()
    except Exception:
        return None


_CARD_GB: list = []


def _card_total_gb() -> float | None:
    """The GPU's usable memory budget, known before the heavy engine has started."""
    import sys as _sys
    gpu = _gpu()
    if gpu and gpu.get("total_gb"):
        return gpu["total_gb"]
    if not _CARD_GB:
        if _sys.platform == "darwin":
            import device as _dev
            ram = _dev.system_ram_gb()
            _CARD_GB.append(round(ram * 0.70, 1) if ram > 0 else None)
        else:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout
                _CARD_GB.append(int(out.strip().splitlines()[0]) / 1024)
            except Exception:
                _CARD_GB.append(None)
    return _CARD_GB[0]


def _default_writer() -> str:
    """Auto's lyrics writer: on NVIDIA cards under 11.5 GB use 4-bit Qwen 4B; on
    Apple Silicon Macs (no bitsandbytes), 16 GB Macs use Qwen 2B (bf16, 4.1 GB)
    and 24 GB+ Macs use full Qwen 4B (bf16, 8.4 GB)."""
    import sys as _sys
    total = _card_total_gb()
    if _sys.platform == "darwin":
        if total is not None and total < 14.0:
            return "qwen2b"
        return library.DEFAULT_WRITER
    if total is not None and total < 11.5:
        return library.SMALL_CARD_WRITER
    return library.DEFAULT_WRITER


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(WEB, "index.html"), encoding="utf-8") as fh:
        html = fh.read()
    stamp = str(int(max(os.path.getmtime(os.path.join(WEB, f)) for f in os.listdir(WEB))))
    return HTMLResponse(html.replace("{{v}}", stamp), headers={"Cache-Control": "no-store"})


@app.get("/api/ping")
def ping():
    return {"app": APP_ID}


@app.get("/api/update")
def api_update():
    """Is there a newer OS Studio on GitHub? Off with "update_check": false in config.json."""
    if library.CFG.get("update_check", True) is False:
        return {"available": False}
    return update_check.cached_check()


@app.get("/api/state")
def state():
    styles = _style_sets()
    return {
        "engine": {"state": ENGINE.state, "error": ENGINE.error},
        "gpu": _gpu(),
        "job": JOBS.snapshot(),
        "presets": styles["yue2"]["presets"],
        "style_library": styles["yue2"]["style_library"],
        "engine_styles": styles,
        "singers": library.SINGER_PRESETS,
        "voices": library.list_voices(),
        "voice_defaults": library.VOICE_SETTINGS_DEFAULTS,
        "writers": library.lyrics_writers(),
        "default_writer": _default_writer(),
        "song_models": library.song_models(),
        "sections": library.SECTIONS,
        "default_structure": library.DEFAULT_STRUCTURE,
        "default_lines": library.DEFAULT_LINES,
        "seconds_per_line": library.SECONDS_PER_LINE,
        "auto_song_model": (library.pick_mac_song_model() if sys.platform == "darwin"
                            else library.pick_song_model((_gpu() or {}).get("total_gb") or 99.0)),
        "models": library.model_check(),
        "songs_dir": library.OUTPUT_DIR,
        "version": update_check.current_version(),
    }


STYLE_FILES = {"yue2": (STYLE_PRESETS, "style_prompts.txt"),
               "ace15": (ACE_STYLE_PRESETS, "style_prompts_ace.txt")}


def _style_sets() -> dict:
    return {kind: library.engine_styles(quick, filename) for kind, (quick, filename) in STYLE_FILES.items()}


def _builtin_style_names() -> set[str]:
    names = set()
    for quick, filename in STYLE_FILES.values():
        names.update(p["name"] for p in quick)
        names.update(p["name"] for p in library.style_library(quick, filename))
    return names


class StyleSaveBody(BaseModel):
    name: str
    style: str
    engine: str = "yue2"


class StyleDeleteBody(BaseModel):
    name: str


class StyleAIBody(BaseModel):
    idea: str
    engine: str = "yue2"
    writer: str = ""


@app.get("/api/styles")
def api_styles():
    return {"engine_styles": _style_sets()}


@app.post("/api/styles")
def api_save_style(body: StyleSaveBody):
    if body.engine not in STYLE_FILES:
        raise HTTPException(400, "Unknown song engine.")
    try:
        saved = library.save_my_style(body.name, body.style, body.engine, _builtin_style_names())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    return {"saved": saved, "engine_styles": _style_sets()}


@app.post("/api/styles/delete")
def api_delete_style(body: StyleDeleteBody):
    try:
        outcome = library.delete_style(body.name)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    return {"outcome": outcome, "engine_styles": _style_sets()}


class StyleRestoreBody(BaseModel):
    name: str = ""


@app.post("/api/styles/restore")
def api_restore_styles(body: StyleRestoreBody):
    return {"restored": library.restore_hidden_styles(body.name), "engine_styles": _style_sets()}


@app.post("/api/style-ai")
def api_style_ai(body: StyleAIBody):
    idea = " ".join(body.idea.split())
    if not idea:
        raise HTTPException(400, "Describe the sound you want first, e.g. dreamy late-night R&B with a female singer.")
    if len(idea) > 400:
        raise HTTPException(400, "Keep the description under 400 characters.")
    if body.engine not in STYLE_FILES:
        raise HTTPException(400, "Unknown song engine.")
    writer = body.writer or _default_writer()
    if writer not in [w["id"] for w in library.LYRICS_WRITERS]:
        raise HTTPException(400, "Unknown lyrics writer.")

    def run(service, job):
        return {"style": service.write_style(idea, engine=body.engine, writer=writer)}

    return _start("style", run)


@app.get("/api/job")
def job(since: int = 0):
    lines, seq = LOG.since(since)
    return {"job": JOBS.snapshot(), "engine": {"state": ENGINE.state, "error": ENGINE.error},
            "gpu": _gpu(), "log": lines, "log_seq": seq}


def _start(kind, fn):
    try:
        return {"job": JOBS.start(kind, fn)["id"]}
    except Busy as busy:
        raise HTTPException(409, f"Still busy with the current {busy} job.") from None


def _lyrics_memory(memory: str) -> str:
    if memory not in ("auto", "standard", "low"):
        raise HTTPException(400, "Unknown graphics memory setting.")
    if memory != "auto":
        return memory
    total_gb = (_gpu() or {}).get("total_gb")
    return "low" if total_gb is not None and total_gb < 14 else "standard"


def _lyrics_plan(body, memory: str) -> dict:
    try:
        return library.lyrics_length_plan(body.structure, body.lines, body.target_seconds,
                                          max_seconds=180 if memory == "low" else 360)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


@app.post("/api/lyrics-plan")
def api_lyrics_plan(body: LyricsPlanBody):
    """Read-only estimate: no engine warm-up, GPU job, or lyric edits."""
    return _lyrics_plan(body, _lyrics_memory(body.memory))


@app.post("/api/lyrics")
def api_lyrics(body: LyricsBody):
    idea = body.idea.strip()
    if not idea:
        raise HTTPException(400, "Type what the song should be about first.")
    writer = body.writer or _default_writer()
    if writer not in [w["id"] for w in library.LYRICS_WRITERS]:
        raise HTTPException(400, "Unknown lyrics writer.")
    memory = _lyrics_memory(body.memory)
    _lyrics_plan(body, memory)                     # reject before scheduling a GPU job
    extra = {}
    if body.target_seconds is not None:
        # Freeze Auto's preview profile, including standard when GPU is unknown.
        extra = {"target_seconds": body.target_seconds, "memory": memory}
    elif body.memory != "auto":
        extra = {"memory": memory}

    def run(service, job):
        def on_text(text):
            job["partial"] = text
        return {"lyrics": service.write_lyrics(idea, on_text=on_text, writer=writer,
                                               structure=body.structure, lines=body.lines, **extra)}

    return _start("lyrics", run)


@app.post("/api/song")
def api_song(body: SongBody):
    if not body.instrumental and not body.lyrics.strip():
        raise HTTPException(400, "There are no lyrics yet — write or paste some first.")
    if not body.style.strip():
        raise HTTPException(400, "Pick a style or describe one.")
    if body.cot not in ("off", "melody", "full"):
        raise HTTPException(400, "Unknown melody planning mode.")
    if body.memory not in ("auto", "standard", "low"):
        raise HTTPException(400, "Unknown graphics memory setting.")
    if body.model != "auto":
        try:
            picked = library.get_song_model(body.model)
        except ValueError:
            raise HTTPException(400, "Unknown song model.") from None
        if not picked["installed"] and picked["id"] not in ("full", "acemusic-flash", "acemusic-flash-yue2", "ace15-xl", library.INT8_FILE):
            raise HTTPException(400, f"The song model '{picked['name']}' is not installed on this PC.")

    score, cover = "", None
    if body.cover_id:
        if body.cover_follow not in ("melody", "full"):
            raise HTTPException(400, "Covers follow the melody, or the melody and chords.")
        try:
            plan = library.get_cover(body.cover_id)
        except (FileNotFoundError, OSError, ValueError):
            raise HTTPException(404, "That cover is no longer on this PC. Analyse the song again.") from None
        if body.model != "auto" and library.get_song_model(body.model).get("kind") == "ace15":
            raise HTTPException(400, "Covers use YuE2: pick YuE2 (or Auto) as the song model in step 3.")
        score = plan["full_abc"] if body.cover_follow == "full" else plan["melody_abc"]
        cover = {"id": plan["id"], "name": plan["name"], "follow": body.cover_follow}

    vsettings = None
    if body.voice_settings is not None:
        try:
            vsettings = library.clean_voice_settings(body.voice_settings)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    def run(service, job):
        return {"song": service.make_song(
            lyrics=body.lyrics, style=body.style.strip(), seed=body.seed, cot=body.cot,
            voice=body.voice, title=body.title, idea=body.idea, memory=body.memory,
            model=body.model, singer=body.singer, instrumental=body.instrumental,
            score=score, cover=cover, voice_settings=vsettings,
            fast_direct=body.fast_direct)}

    return _start("song", run)


# ------------------------------------------------------------------ covers
COVER_LYRICS = ("transcribe", "none")


@app.get("/api/covers")
def api_covers():
    return {"covers": library.list_covers()}


@app.post("/api/covers")
async def api_cover_upload(request: Request, name: str = "", lyrics: str = "transcribe"):
    """Upload a song (raw body, X-Filename header) and analyse it for a cover (a GPU job)."""
    if lyrics not in COVER_LYRICS:
        raise HTTPException(400, "lyrics must be 'transcribe' or 'none'.")
    data = await request.body()
    if len(data) < 50_000:
        raise HTTPException(400, "That file is empty or too short to be a song.")
    filename = request.headers.get("x-filename", "")
    ext = os.path.splitext(filename)[1].lower()
    if ext not in library.COVER_AUDIO:
        raise HTTPException(400, "Use an audio file: MP3, WAV, FLAC, OGG, M4A, AAC or Opus.")
    title = (name or os.path.splitext(os.path.basename(filename))[0] or "Song").strip()[:80]
    os.makedirs(library.COVERS_DIR, exist_ok=True)
    path = os.path.join(library.COVERS_DIR, library.cover_id(title) + ext)
    with open(path, "wb") as fh:
        fh.write(data)

    def run(service, job):
        return {"cover": service.analyze_cover(path, title, lyrics=lyrics)}

    return _start("cover", run)


@app.post("/api/covers/song/{sid}")
def api_cover_song(sid: str, lyrics: str = "song"):
    """Cover one of your own songs. lyrics: "song" reuses its words, or transcribe / none."""
    if lyrics not in COVER_LYRICS + ("song",):
        raise HTTPException(400, "lyrics must be 'song', 'transcribe' or 'none'.")
    try:
        path = library.song_path(sid)
        song = library.describe(path)
    except FileNotFoundError:
        raise HTTPException(404, "That song is no longer on disk.") from None
    words = (song["lyrics"] or "none") if lyrics == "song" else lyrics

    def run(service, job):
        return {"cover": service.analyze_cover(path, song["title"], lyrics=words, song_id=sid)}

    return _start("cover", run)


def _download_header(filename: str) -> dict:
    """RFC 5987 Content-Disposition header safe for UTF-8 song titles on all browsers."""
    clean = os.path.basename(filename).replace('"', "'")
    ascii_fallback = clean.encode("ascii", "ignore").decode("ascii").strip() or "download"
    encoded = urllib.parse.quote(clean, safe="")
    return {"Content-Disposition": f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{encoded}'}


@app.get("/api/covers/{cid}/abc")
def api_cover_abc(cid: str, follow: str = "melody"):
    """Download the SheetSage2 ABC score for a saved cover ('melody' or 'full')."""
    if follow not in ("melody", "full"):
        raise HTTPException(400, "follow must be 'melody' or 'full'.")
    try:
        plan = library.get_cover(cid)
    except (FileNotFoundError, OSError, ValueError):
        raise HTTPException(404, "That cover is no longer on this PC.") from None
    abc = plan.get("full_abc") if follow == "full" else plan.get("melody_abc")
    if not (abc or "").strip():
        raise HTTPException(404, "No ABC score saved for this cover.")
    stem = "".join(c if c.isalnum() or c in "-_ " else "_" for c in (plan.get("name") or cid)).strip() or "cover"
    suffix = "chords" if follow == "full" else "melody"
    return Response(content=abc.strip() + "\n", media_type="text/plain; charset=utf-8",
                    headers=_download_header(f"{stem}-{suffix}.abc"))


@app.delete("/api/covers/{cid}")
def api_delete_cover(cid: str):
    try:
        library.delete_cover(cid)
    except (FileNotFoundError, OSError, ValueError):
        raise HTTPException(404, "That cover is no longer on this PC.") from None
    return {"ok": True}


@app.post("/api/songs/{sid}/split")
def api_split_song(sid: str):
    """Save the music and the vocals of a finished song as their own versions (a GPU job)."""
    try:
        song = library.describe(library.song_path(sid))
    except FileNotFoundError:
        raise HTTPException(404, "That song is no longer on disk.") from None
    if song["instrumental"]:
        raise HTTPException(400, "This song is already an instrumental.")
    if song["has_inst"] and song["has_vocals"]:
        return {"job": None, "song": song}

    def run(service, job):
        return {"song": service.split_song(sid)}

    return _start("split", run)


@app.post("/api/songs/{sid}/reclone")
def api_reclone_song(sid: str, body: RecloneBody):
    """Re-sing an existing song in a trained voice with tunable clone & mix settings (a GPU job)."""
    try:
        song = library.describe(library.song_path(sid))
    except FileNotFoundError:
        raise HTTPException(404, "That song is no longer on disk.") from None
    if song["instrumental"]:
        raise HTTPException(400, "Instrumental songs have no vocals to re-clone.")
    voice = (body.voice or "").strip()
    if not voice or voice not in [v["name"] for v in library.list_voices()]:
        raise HTTPException(400, "Pick a trained voice first.")
    try:
        vsettings = library.clean_voice_settings(body.voice_settings)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None

    def run(service, job):
        return {"song": service.reclone_song(sid, voice=voice, voice_settings=vsettings)}

    return _start("reclone", run)


@app.post("/api/cancel")
def api_cancel():
    snap = JOBS.snapshot()
    if snap and snap["state"] == "running" and ENGINE.state == "ready":
        ENGINE.service.cancel()
    return {"ok": True}


@app.get("/api/songs")
def api_songs():
    return {"songs": library.list_songs()}


@app.delete("/api/songs/{sid}")
def api_delete_song(sid: str):
    try:
        library.delete_song(sid)
    except FileNotFoundError:
        raise HTTPException(404, "That song is no longer on disk.") from None
    return {"ok": True}


@app.get("/api/songs/{sid}/lrc", response_class=PlainTextResponse)
def api_lrc(sid: str, dl: int = 0):
    try:
        path = library.sidecar(library.song_path(sid), ".lrc")
        if dl:
            return FileResponse(path, media_type="text/plain", filename=os.path.basename(path))
        return PlainTextResponse(library.read_lrc(sid))
    except FileNotFoundError:
        raise HTTPException(404, "No timed lyrics for this song.") from None


@app.get("/api/songs/{sid}/abc", response_class=PlainTextResponse)
def api_song_abc(sid: str, dl: int = 0):
    try:
        path = library.sidecar(library.song_path(sid), ".abc")
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        if dl:
            return FileResponse(path, media_type="text/plain; charset=utf-8", filename=os.path.basename(path))
        with open(path, encoding="utf-8") as fh:
            return PlainTextResponse(fh.read())
    except FileNotFoundError:
        raise HTTPException(404, "No ABC score for this song.") from None


@app.get("/api/songs/{sid}/viz")
def api_song_viz(sid: str, v: str = ""):
    """Measured waveform + spectrum for the player. Works on every device, no Web Audio."""
    try:
        path = library.song_path(sid)
    except FileNotFoundError:
        raise HTTPException(404, "That song is no longer on disk.") from None
    path = library.version_path(path, v)
    try:
        return JSONResponse(library.song_viz(path), headers={"Cache-Control": "private, max-age=3600"})
    except Exception as exc:  # the player falls back to a plain progress bar
        raise HTTPException(422, f"This song could not be analysed: {exc}") from None


@app.get("/media/{sid}")
def media(sid: str, v: str = "", dl: int = 0, format: str = "mp3"):
    fmt = (format or "mp3").strip().lower()
    if fmt not in ("mp3", "m4a", "wav", "flac", "ogg"):
        raise HTTPException(400, "Supported audio formats are mp3, m4a, wav, flac, and ogg.")
    try:
        base = library.song_path(sid)
    except FileNotFoundError:
        raise HTTPException(404, "That song is no longer on disk.") from None
    mp3_path = library.version_path(base, v)
    dl_name = os.path.splitext(os.path.basename(mp3_path))[0] + "." + fmt
    if fmt == "mp3":
        if not dl:
            return FileResponse(mp3_path, media_type="audio/mpeg")
        import mp3_save
        if mp3_save.mp3_has_id3_header(mp3_path):
            return FileResponse(mp3_path, media_type="audio/mpeg",
                                filename=os.path.basename(mp3_path))
        # Upgrade legacy raw headerless lameenc MP3s on download so they carry ID3v2.3 + LAME Info headers.
        src = library.lossless_path(base, v) or mp3_path
        try:
            data, mime, _ext = mp3_save.export_audio_bytes(src, "mp3")
            return Response(content=data, media_type=mime, headers=_download_header(dl_name))
        except Exception:
            return FileResponse(mp3_path, media_type="audio/mpeg",
                                filename=os.path.basename(mp3_path))
    src = library.lossless_path(base, v) or mp3_path
    if fmt == "flac" and src.lower().endswith(".flac"):
        return FileResponse(src, media_type="audio/flac",
                            filename=dl_name if dl else None)
    import mp3_save
    try:
        data, mime, _ext = mp3_save.export_audio_bytes(src, fmt)
    except Exception as exc:
        raise HTTPException(500, f"Could not export {fmt.upper()}: {exc}") from None
    headers = _download_header(dl_name) if dl else {}
    return Response(content=data, media_type=mime, headers=headers)


@app.get("/api/voices")
def api_voices():
    return {"voices": library.list_voices()}


@app.get("/api/voices/{name}/preview")
def api_voice_preview(name: str):
    try:
        path = library.voice_preview_path(name)
    except FileNotFoundError:
        raise HTTPException(404, "No saved recording is available for this voice.") from None
    return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "no-store"})


def _validate_trim(start_s: float | None, end_s: float | None) -> None:
    import math
    if start_s is not None and (not math.isfinite(start_s) or start_s < 0):
        raise HTTPException(400, "Trim start time must be 0 or greater.")
    if end_s is not None and (not math.isfinite(end_s) or end_s <= 0):
        raise HTTPException(400, "Trim end time must be greater than 0.")
    if start_s is not None and end_s is not None and (end_s - start_s) < 10.0 - 1e-6:
        raise HTTPException(400, "Select at least 10 seconds of audio (30–90 seconds works best).")


def _save_uploaded_clip(data: bytes, filename_header: str, prefix: str) -> str:
    if len(data) < 20_000:
        raise HTTPException(400, "That clip is empty or too short.")
    ext = os.path.splitext(filename_header or "")[1].lower()
    if ext not in (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"):
        ext = ".wav"
    os.makedirs(CLIP_DIR, exist_ok=True)
    clip = os.path.join(CLIP_DIR, f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}{ext}")
    with open(clip, "wb") as fh:
        fh.write(data)
    return clip


@app.post("/api/voices/extract")
async def api_extract_voice(request: Request, start_s: float | None = None, end_s: float | None = None):
    import uuid
    _validate_trim(start_s, end_s)
    data = await request.body()
    raw_name = request.headers.get("x-filename", "")
    clip = _save_uploaded_clip(data, raw_name, "extract_src")
    token = uuid.uuid4().hex[:16]
    out_wav = os.path.join(CLIP_DIR, f"extracted_{token}.wav")
    stem = os.path.splitext(os.path.basename(raw_name or "clip"))[0]
    safe_stem = library.safe_voice_name(stem)[:32] or "voice"

    def run(service, job):
        res = service.extract_voice_clip(clip, out_wav, start_seconds=start_s, end_seconds=end_s)
        return {"url": f"/api/voices/extracted/{token}", "filename": f"{safe_stem}_vocals.wav",
                "seconds": res["seconds"]}

    return _start("voice_extract", run)


@app.get("/api/voices/extracted/{token}")
def api_get_extracted_voice(token: str):
    if not re.fullmatch(r"[a-f0-9]{16}", token or ""):
        raise HTTPException(404, "Extracted clip not found.")
    path = os.path.join(CLIP_DIR, f"extracted_{token}.wav")
    if not os.path.isfile(path):
        raise HTTPException(404, "Extracted clip not found.")
    return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@app.post("/api/voices")
async def api_train_voice(request: Request, name: str, replace: int = 0, recording_type: str = "talking",
                          start_s: float | None = None, end_s: float | None = None,
                          isolate_vocals: int = 0,
                          training_steps: int | None = None,
                          batch_size: int | None = None,
                          learning_rate: float | None = None,
                          replay_ratio: float | None = None,
                          freeze_regulator: int | None = None):
    try:
        recording_type = library.clean_voice_recording_type(recording_type)
        train_cfg = library.clean_voice_train_settings({
            "training_steps": training_steps,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "replay_ratio": replay_ratio,
            "freeze_regulator": None if freeze_regulator is None else bool(freeze_regulator),
        })
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    _validate_trim(start_s, end_s)
    safe = library.safe_voice_name(name)
    if not safe:
        raise HTTPException(400, "Give the voice a name.")
    if not replace and safe in [v["name"] for v in library.list_voices()]:
        raise HTTPException(409, f"A voice called '{safe}' already exists.")
    data = await request.body()
    clip = _save_uploaded_clip(data, request.headers.get("x-filename", ""), safe)

    def run(service, job):
        return {"voice": service.train_voice(
            clip, safe, retrain=bool(replace), recording_type=recording_type,
            start_seconds=start_s, end_seconds=end_s, isolate_vocals=bool(isolate_vocals),
            training_steps=train_cfg["training_steps"],
            batch_size=train_cfg["batch_size"],
            learning_rate=train_cfg["learning_rate"],
            replay_ratio=train_cfg["replay_ratio"],
            freeze_regulator=train_cfg["freeze_regulator"],
        )}

    return _start("voice", run)


class VoiceTypeBody(BaseModel):
    recording_type: str


@app.patch("/api/voices/{name}")
def api_update_voice_type(name: str, body: VoiceTypeBody):
    try:
        kind = library.clean_voice_recording_type(body.recording_type)
        library.set_voice_recording_type(name, kind)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    except FileNotFoundError:
        raise HTTPException(404, "That voice is no longer on this PC.") from None
    return {"voice": name, "recording_type": kind, "voices": library.list_voices()}


@app.delete("/api/voices/{name}")
def api_delete_voice(name: str):
    if JOBS.job and JOBS.job["state"] == "running":
        raise HTTPException(409, "Wait for the current job to finish, then delete the voice.")
    try:
        how = library.delete_voice(name)
    except FileNotFoundError:
        raise HTTPException(404, "That voice is no longer on this PC.") from None
    except OSError as exc:
        raise HTTPException(500, f"Could not delete the voice: {exc}") from None
    service = sys.modules.get("service")
    if service is not None:
        service.forget_voice(name)
    print(f"[studio] voice '{name}' {how}", flush=True)
    return {"ok": True, "how": how, "voices": library.list_voices()}


@app.post("/api/open-folder")
def api_open_folder(sid: str = ""):
    try:
        if sid:
            target = os.path.normpath(library.song_path(sid))
            if not os.path.exists(target):
                raise FileNotFoundError(target)
        else:
            os.makedirs(library.OUTPUT_DIR, exist_ok=True)
            target = library.OUTPUT_DIR
        _reveal(target)
    except FileNotFoundError:
        raise HTTPException(404, "That song is no longer on disk.") from None
    except OSError:
        raise HTTPException(501, f"Couldn't open a file browser on this PC. Your songs are in {library.OUTPUT_DIR}") from None
    return {"ok": True}


def _reveal(path: str) -> None:
    """Show a file (selected) or folder in the system file browser."""
    if sys.platform == "win32":
        if os.path.isdir(path):
            os.startfile(path)  # noqa: S606 (local desktop app)
        else:
            subprocess.Popen(["explorer", "/select,", path])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", path] if os.path.isfile(path) else ["open", path])
    else:                                   # Linux: file managers can't select, so open the folder
        opener = shutil.which("xdg-open")
        if not opener:
            raise OSError("xdg-open not found")
        subprocess.Popen([opener, path if os.path.isdir(path) else os.path.dirname(path)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ------------------------------------------------------------------ launch
def _ping(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ping", timeout=1.5) as resp:
            return json.load(resp).get("app") == APP_ID
    except Exception:
        return False


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _edge() -> str | None:
    found = shutil.which("msedge")
    if found:
        return found
    for base in (os.environ.get("PROGRAMFILES(X86)"), os.environ.get("PROGRAMFILES"),
                 os.environ.get("LOCALAPPDATA")):
        if base:
            path = os.path.join(base, "Microsoft", "Edge", "Application", "msedge.exe")
            if os.path.isfile(path):
                return path
    return None


def open_window(url: str) -> None:
    """Own window (Edge app mode) when possible, else the default browser."""
    edge = _edge() if library.CFG.get("window", "app") == "app" else None
    if edge:
        try:
            subprocess.Popen([edge, f"--app={url}", "--window-size=1500,960"])
            return
        except OSError:
            pass
    webbrowser.open(url)


def _quiet_asyncio() -> None:
    """Windows logs a scary traceback every time the browser drops an idle
    connection (WinError 10054 in _call_connection_lost). It is harmless."""
    import logging

    class DropResets(logging.Filter):
        def filter(self, record):
            return "_call_connection_lost" not in record.getMessage()

    logging.getLogger("asyncio").addFilter(DropResets())


def main() -> int:
    import uvicorn

    _quiet_asyncio()
    parser = argparse.ArgumentParser(description="OS Studio")
    parser.add_argument("--port", type=int, default=int(library.CFG.get("port", 7861)))
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    port = args.port
    if _ping(port):
        print(f"OS Studio is already running at http://127.0.0.1:{port} — opening it.")
        if not args.no_browser:
            open_window(f"http://127.0.0.1:{port}")
        return 0
    while not _port_free(port):
        port += 1
        if port > args.port + 20:
            print(f"Ports {args.port}-{port} are all in use.")
            return 1
    if port != args.port:
        print(f"Port {args.port} is taken by another program; using {port}.")

    url = f"http://127.0.0.1:{port}"
    print(f"\n  OS Studio  ->  {url}\n  Keep this window open. Close it to quit.\n", flush=True)
    threading.Thread(target=ENGINE.warm_up, daemon=True).start()

    if not args.no_browser:
        def launch():
            for _ in range(60):
                if _ping(port):
                    open_window(url)
                    return
                time.sleep(0.25)
        threading.Thread(target=launch, daemon=True).start()

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
