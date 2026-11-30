"""Make sure the song model this PC will use is on disk; reuse existing weights.

12 GB+ cards get the full YuE2-3B + VAE (about 7.8 GB); smaller cards get the
single-file INT8 model (about 4 GB). Lyrics and voice models download on first
use inside the app.
"""
from pathlib import Path
import sys

APP = Path(__file__).resolve().parents[1] / 'app'
sys.path.insert(0, str(APP))
import device  # noqa: E402
import library  # noqa: E402  (reads app/config.json)

print(f'Models folder: {library.MODELS_DIR}', flush=True)
if device.is_mps():
    ram = device.system_ram_gb()
    cap = '3-minute' if device.total_gpu_gb() < 14 else '6-minute'
    print(f'Apple Silicon ({ram:.0f} GB RAM): downloading YuE2-3B + YuE2-Vae (default {cap} song limit).', flush=True)
    library.download_full_song_model()
else:
    total_gb = device.total_gpu_gb() if device.is_cuda() else 99.0
    if library.pick_song_model(total_gb) == library.INT8_FILE:
        print(f'{total_gb:.1f} GB graphics card: using the INT8 song model.', flush=True)
        library.download_int8_song_model()
    else:
        library.download_full_song_model()
print('Song model ready. Lyrics and voice models download on first use if missing.', flush=True)
