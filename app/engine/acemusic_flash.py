"""ACE Music v1 Flash controller for OS Studio.

Drives the standalone `acemusic` CLI / local HTTP service (`ACE-Music/ACE-Music-V1-Flash`)
inside an isolated directory under `<models_dir>/acemusic_flash` so its Python 3.13 / vLLM
or Apple Silicon MLX runtime never conflicts with OS Studio's own environment.

Lifecycle per song:
  1. Download platform binary + run `acemusic setup` + `acemusic download` on first use.
  2. Start the local service on a dedicated loopback port (`acemusic service start`).
  3. Submit `POST /api/sessions` (caption, lyrics, seed, optional ABC planning or cover score).
  4. Poll `/api/sessions/{id}/events` for live progress and cancellation.
  5. Download lossless 48 kHz stereo FLAC (`/api/sessions/{id}/flac`) into OS Studio.
  6. Shut down the service (`POST /api/shutdown`) before WhisperX / BS-RoFormer / voice cloning
     so 100% of GPU VRAM / unified memory is reclaimed cleanly.
"""
from __future__ import annotations

import atexit
import hashlib
import io
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile

RELEASE_BASE = "https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download"
_LOCK = threading.Lock()
_ACTIVE_HOST: str | None = None
_ACTIVE_BIN: str | None = None
_ACTIVE_PROC: subprocess.Popen | None = None


def acemusic_root(models_dir: str) -> str:
    return os.path.join(os.path.abspath(models_dir), "acemusic_flash")


def models_path(models_dir: str) -> str:
    return os.path.join(acemusic_root(models_dir), "models")


def out_path(models_dir: str) -> str:
    return os.path.join(acemusic_root(models_dir), "out")


def managed_binary_path(models_dir: str) -> str:
    exe = "acemusic.exe" if os.name == "nt" else "acemusic"
    return os.path.join(acemusic_root(models_dir), "bin", exe)


def find_binary(models_dir: str) -> str | None:
    """Locate our managed `acemusic` binary first, then PATH / ~/.local/bin."""
    managed = managed_binary_path(models_dir)
    if os.path.isfile(managed):
        return managed
    exe = "acemusic.exe" if os.name == "nt" else "acemusic"
    local_bin = os.path.join(os.path.expanduser("~"), ".local", "bin", exe)
    if os.path.isfile(local_bin):
        return local_bin
    found = shutil.which("acemusic")
    return found if found and os.path.isfile(found) else None


def _has_dir_files(path: str) -> bool:
    try:
        if not os.path.isdir(path):
            return False
        with os.scandir(path) as it:
            return any(it)
    except OSError:
        return False


def models_installed(models_dir: str) -> bool:
    mdir = models_path(models_dir)
    has_lm = any(_has_dir_files(os.path.join(mdir, name)) for name in ("lm", "lm-int8", "lm-int4"))
    return has_lm and _has_dir_files(os.path.join(mdir, "dit")) and _has_dir_files(os.path.join(mdir, "decoder"))


def is_installed(models_dir: str) -> bool:
    return bool(find_binary(models_dir)) and models_installed(models_dir)


def _release_asset_name() -> str:
    mach = platform.machine().lower()
    if sys.platform == "win32":
        if mach not in ("amd64", "x86_64"):
            raise RuntimeError(f"No prebuilt ACE Music v1 Flash binary for Windows {mach}.")
        return "acemusic-windows-amd64.zip"
    if sys.platform == "darwin":
        if mach not in ("arm64", "aarch64"):
            raise RuntimeError("ACE Music v1 Flash requires Apple Silicon on macOS.")
        return "acemusic-darwin-arm64.tar.gz"
    if mach in ("x86_64", "amd64"):
        return "acemusic-linux-x86_64.tar.gz"
    raise RuntimeError(f"No prebuilt ACE Music v1 Flash binary for {sys.platform}/{mach}.")


def _download_file(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "OS-Studio"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    os.replace(tmp, dest)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def install_binary(models_dir: str) -> str:
    """Download and verify the prebuilt `acemusic` executable into `<models_dir>/acemusic_flash/bin`."""
    existing = find_binary(models_dir)
    if existing:
        return existing
    asset = _release_asset_name()
    target = managed_binary_path(models_dir)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="os_studio_acemusic_bin_") as tmp:
        archive_path = os.path.join(tmp, asset)
        sha_path = archive_path + ".sha256"
        print(f"[ACE-Flash] downloading {asset}", flush=True)
        _download_file(f"{RELEASE_BASE}/{asset}", archive_path)
        _download_file(f"{RELEASE_BASE}/{asset}.sha256", sha_path)
        expected = open(sha_path, encoding="utf-8").read().strip().split()[0].lower()
        got = _sha256_file(archive_path)
        if expected and got != expected:
            raise RuntimeError(f"SHA-256 mismatch for {asset} (got {got[:12]}, expected {expected[:12]}).")
        exe_name = os.path.basename(target)
        extracted = None
        if asset.endswith(".zip"):
            with zipfile.ZipFile(archive_path, "r") as zf:
                for member in zf.namelist():
                    if os.path.basename(member).lower() == exe_name.lower():
                        with zf.open(member) as src, open(target + ".part", "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        extracted = target + ".part"
                        break
        else:
            with tarfile.open(archive_path, "r:gz") as tf:
                for member in tf.getmembers():
                    if member.isfile() and os.path.basename(member.name) == exe_name:
                        src = tf.extractfile(member)
                        if src is not None:
                            with src, open(target + ".part", "wb") as dst:
                                shutil.copyfileobj(src, dst)
                            extracted = target + ".part"
                            break
        if not extracted or not os.path.isfile(extracted):
            raise RuntimeError(f"Could not find {exe_name} inside {asset}.")
        os.replace(extracted, target)
        if os.name != "nt":
            os.chmod(target, 0o755)
    print(f"[ACE-Flash] installed binary at {target}", flush=True)
    return target


def _run_cli(cmd: list[str], env: dict[str, str], check_cancel=None, label: str = "ACE-Flash") -> str:
    global _ACTIVE_PROC
    lines: list[str] = []
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )
    with _LOCK:
        _ACTIVE_PROC = proc
    try:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            if line:
                lines.append(line)
                print(f"[{label}] {line}", flush=True)
            if check_cancel is not None:
                check_cancel()
        rc = proc.wait()
    except BaseException:
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        raise
    finally:
        with _LOCK:
            if _ACTIVE_PROC is proc:
                _ACTIVE_PROC = None
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass
    if rc != 0:
        tail = "\n".join(lines[-8:])
        raise RuntimeError(f"{os.path.basename(cmd[0])} {' '.join(cmd[1:3])} failed (exit {rc})."
                           + (f"\n{tail}" if tail else ""))
    return "\n".join(lines)


def _cli_env() -> dict[str, str]:
    # Strip inherited UV_* vars (e.g. Pinokio's UV_PYTHON_PREFERENCE) so acemusic's
    # managed `uv --managed-python` setup never fails with conflicting uv flags.
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("UV_")}
    env["NO_COLOR"] = "1"
    env["TERM"] = "dumb"
    env["PYTHONUTF8"] = "1"
    return env


def ensure_installed(models_dir: str, check_cancel=None) -> str:
    """Install the `acemusic` executable, its isolated Python env, and model weights (once)."""
    binary = install_binary(models_dir)
    if check_cancel:
        check_cancel()
    mdir = models_path(models_dir)
    os.makedirs(mdir, exist_ok=True)
    os.makedirs(out_path(models_dir), exist_ok=True)
    env = _cli_env()

    marker = os.path.join(acemusic_root(models_dir), ".setup_ok")
    if not os.path.isfile(marker):
        print("[ACE-Flash] preparing isolated ACE Music runtime (one-time)...", flush=True)
        _run_cli([binary, "setup"], env=env, check_cancel=check_cancel)
        with open(marker, "w", encoding="utf-8") as fh:
            fh.write("ok\n")
    if check_cancel:
        check_cancel()
    if not models_installed(models_dir):
        print(f"[ACE-Flash] downloading ACE Music v1 Flash weights into {mdir}...", flush=True)
        _run_cli([binary, "download", "--models", mdir], env=env, check_cancel=check_cancel)
    return binary


def _free_port(preferred: int = 23771) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    return preferred


def _http_json(url: str, body: dict | None = None, timeout: float = 30.0) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            err_body = exc.read().decode("utf-8", "replace")
            parsed = json.loads(err_body)
            detail = parsed.get("error") or err_body
        except Exception:
            detail = str(exc)
        raise RuntimeError(f"ACE Music service HTTP {exc.code}: {detail}") from None


def _service_alive(host: str) -> bool:
    try:
        info = _http_json(f"{host}/api/identity", timeout=2.0)
        return info.get("service") == "acemusic"
    except Exception:
        return False


def is_service_running() -> bool:
    """True when our managed ACE Music v1 Flash service is already warm and ready."""
    with _LOCK:
        host = _ACTIVE_HOST
    return bool(host and _service_alive(host))


def stop_service() -> None:
    """Shut down our ACE Music v1 Flash service so 100% of GPU memory is released."""
    global _ACTIVE_HOST, _ACTIVE_BIN, _ACTIVE_PROC
    with _LOCK:
        host = _ACTIVE_HOST
        binary = _ACTIVE_BIN
        proc = _ACTIVE_PROC
        _ACTIVE_HOST = None
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    if not host:
        return
    try:
        _http_json(f"{host}/api/shutdown", body={}, timeout=5.0)
    except Exception:
        if binary and os.path.isfile(binary):
            try:
                env = dict(_cli_env(), ACEMUSIC_HOST=host)
                subprocess.run([binary, "service", "stop"], env=env, timeout=15,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                pass
    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline:
        if not _service_alive(host):
            break
        time.sleep(0.4)


def start_service(models_dir: str, check_cancel=None) -> str:
    """Start (or reuse) a dedicated local ACE Music v1 Flash service and wait until ready."""
    global _ACTIVE_HOST, _ACTIVE_BIN
    with _LOCK:
        if _ACTIVE_HOST and _service_alive(_ACTIVE_HOST):
            return _ACTIVE_HOST
    binary = ensure_installed(models_dir, check_cancel=check_cancel)
    if check_cancel:
        check_cancel()
    mdir = models_path(models_dir)
    odir = out_path(models_dir)
    os.makedirs(odir, exist_ok=True)
    port = _free_port(23771)
    host = f"http://127.0.0.1:{port}"
    env = dict(_cli_env(), ACEMUSIC_HOST=host)
    print(f"[ACE-Flash] starting local service on {host}...", flush=True)
    cmd = [binary, "service", "start", "--models", mdir, "--out", odir, "--port", str(port), "--json"]
    output = _run_cli(cmd, env=env, check_cancel=check_cancel)
    for line in reversed(output.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
                if parsed.get("host"):
                    host = str(parsed["host"]).rstrip("/")
                    break
            except ValueError:
                pass
    # Verify readiness
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        if check_cancel:
            check_cancel()
        try:
            info = _http_json(f"{host}/api/info", timeout=5.0)
            rd = info.get("readiness")
            if rd == "ready":
                with _LOCK:
                    _ACTIVE_HOST = host
                    _ACTIVE_BIN = binary
                print(f"[ACE-Flash] ready (lm={info.get('lm_backend')}, precision={info.get('flash_precision')}, "
                      f"audio={info.get('audio_backend')})", flush=True)
                return host
            if rd == "failed":
                raise RuntimeError("ACE Music v1 Flash service failed to load models.")
        except RuntimeError:
            raise
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("ACE Music v1 Flash service timed out while loading models.")


def generate(
    models_dir: str,
    style: str,
    lyrics: str,
    seed: int,
    cot: str = "off",
    score: str = "",
    max_seconds: float = 360.0,
    instrumental: bool = False,
    on_stage=None,
    on_load=None,
    check_cancel=None,
    release_after: bool = True,
):
    """Run ACE Music v1 Flash end-to-end and return (audio_dict, abc_score, info_str)."""
    import numpy as np
    import soundfile as sf
    import torch

    started = time.time()
    if on_load:
        on_load()
    host = start_service(models_dir, check_cancel=check_cancel)
    session_id = None
    try:
        payload: dict = {
            "caption": (style or "").strip(),
            "lyrics": "" if instrumental else (lyrics or "").strip(),
            "abc": False,
            "music": True,
            "seed": int(seed) % (2**31 - 1),
            "max_duration": max(30, min(600, int(round(max_seconds)))),
            "streaming": True,
        }
        if score and score.strip():
            payload["score"] = score.strip()
            payload["abc"] = True
        elif cot in ("melody", "full"):
            payload["abc"] = True

        created = _http_json(f"{host}/api/sessions", body=payload, timeout=30.0)
        session_id = str(created.get("id") or "")
        if not session_id:
            raise RuntimeError("ACE Music service did not return a session id.")
        used_seed = (created.get("options") or {}).get("seed", payload["seed"])
        print(f"[ACE-Flash] session {session_id[:10]} started (seed={used_seed}, abc={payload.get('abc', False)})", flush=True)

        seen = 0
        abc_final = ""
        plan_meta: dict = {}
        est_duration = float(min(max_seconds, 180.0))
        last_status = "running"

        while True:
            if check_cancel:
                try:
                    check_cancel()
                except BaseException:
                    try:
                        _http_json(f"{host}/api/sessions/{session_id}/stop", body={}, timeout=5.0)
                    except Exception:
                        pass
                    raise
            page = _http_json(f"{host}/api/sessions/{session_id}/events?since={seen}", timeout=15.0)
            for ev in page.get("events") or []:
                seq = int(ev.get("seq") or 0)
                if seq > seen:
                    seen = seq
                kind = ev.get("event")
                if kind == "metadata" and isinstance(ev.get("metadata"), dict):
                    plan_meta = ev["metadata"]
                    if plan_meta.get("duration"):
                        est_duration = max(15.0, float(plan_meta["duration"]))
                elif kind == "abc_final" and ev.get("text"):
                    abc_final = str(ev["text"])
                elif kind == "lm_progress" and on_stage:
                    stage = str(ev.get("stage") or "music")
                    tokens = int(ev.get("tokens") or 0)
                    if stage == "abc":
                        on_stage("Planning score", tokens, 1800, "tokens")
                    else:
                        on_stage("Generating song", tokens, int(est_duration * 25), "tokens")
                elif kind == "dit" and on_stage:
                    end_f = int(ev.get("end") or 0)
                    on_stage("Synthesizing audio", end_f, max(end_f, int(est_duration * 25)), "frames")
                elif kind in ("decoder", "audio") and on_stage:
                    if kind == "audio":
                        sr_ev = float(ev.get("sample_rate") or 48000)
                        sec_done = float(ev.get("end") or 0) / sr_ev
                        on_stage("Decoding audio", int(round(sec_done)), max(1, int(round(est_duration))), "sec")
                    else:
                        end_f = int(ev.get("end") or 0)
                        on_stage("Decoding audio", end_f, max(end_f, int(est_duration * 25)), "frames")
                elif kind == "error":
                    raise RuntimeError(f"ACE Music v1 Flash error: {ev.get('message') or 'unknown error'}")

            last_status = str(page.get("status") or "")
            if last_status == "complete":
                break
            if last_status in ("failed", "stopped"):
                raise RuntimeError(f"ACE Music v1 Flash session ended with status '{last_status}'.")
            time.sleep(0.5)

        if check_cancel:
            check_cancel()
        with urllib.request.urlopen(f"{host}/api/sessions/{session_id}/flac", timeout=60.0) as resp:
            flac_bytes = resp.read()
        data, sr = sf.read(io.BytesIO(flac_bytes), dtype="float32", always_2d=True)
        wave = torch.from_numpy(np.ascontiguousarray(data.T))[None]
        dur = wave.shape[-1] / float(sr) if sr else 0.0
        bpm = plan_meta.get("bpm")
        key = plan_meta.get("keyscale")
        extra = f" | {key} {bpm} BPM" if (key and bpm) else ""
        info = f"ACE Music v1 Flash · {dur:.1f}s @{sr}Hz | seed={used_seed}{extra} | took={time.time() - started:.1f}s"
        return {"waveform": wave, "sample_rate": int(sr)}, abc_final, info
    finally:
        if release_after:
            stop_service()


atexit.register(stop_service)
