"""Make sure the song model this PC will use is on disk; reuse existing weights.

Apple Silicon Macs get the native quantized MLX YuE2-3B package (4.2 GB 8-bit
on 24 GB+ Macs, 3.4 GB 4-bit on 16 GB Macs). NVIDIA 12 GB+ cards get the full
YuE2-3B + VAE (about 7.8 GB); smaller NVIDIA cards get the single-file INT8
model (about 4 GB). Lyrics and voice models download on first use inside the app.
"""
from pathlib import Path
import sys
import time

APP = Path(__file__).resolve().parents[1] / 'app'
sys.path.insert(0, str(APP))
import device  # noqa: E402
import library  # noqa: E402  (reads app/config.json)


def _flush_progress_bars() -> None:
    """Ensure tqdm/huggingface_hub progress bars finish and flush stderr before
    the final marker line so Pinokio's shell runner detects completion cleanly."""
    try:
        from tqdm import tqdm
        for bar in list(getattr(tqdm, '_instances', ())):
            try:
                bar.close()
            except Exception:
                pass
    except Exception:
        pass
    try:
        sys.stderr.write('\n')
        sys.stderr.flush()
        sys.stdout.flush()
    except Exception:
        pass
    time.sleep(0.2)


def main() -> int:
    print(f'Models folder: {library.MODELS_DIR}', flush=True)
    if sys.platform == 'darwin' or device.is_mps():
        ram = device.system_ram_gb()
        model_id = library.pick_mac_song_model(ram)
        variant = model_id.split('-', 1)[1]
        size = '3.4 GB' if variant == '4bit' else '4.2 GB'
        print(
            f'Apple Silicon ({ram:.0f} GB RAM): downloading native MLX YuE2-3B ({variant}, ~{size}).',
            flush=True,
        )
        library.download_mlx_song_model(variant)
    else:
        total_gb = device.total_gpu_gb() if device.is_cuda() else 99.0
        if library.pick_song_model(total_gb) == library.INT8_FILE:
            print(f'{total_gb:.1f} GB graphics card: using the INT8 song model.', flush=True)
            library.download_int8_song_model()
        else:
            library.download_full_song_model()
    _flush_progress_bars()
    print('Song model ready. Lyrics and voice models download on first use if missing.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
