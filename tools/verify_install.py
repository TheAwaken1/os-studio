"""Check the isolated environment before showing Start in Pinokio."""
import importlib
import json
from pathlib import Path
import sys
import shutil
import time
ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'app'
sys.path.insert(0, str(APP))
import device
import torch
expected_py = (3, 12) if sys.platform == 'darwin' else (3, 10)
if sys.version_info[:2] != expected_py:
    raise RuntimeError(f'This package needs Python {expected_py[0]}.{expected_py[1]}.')
if sys.platform == 'darwin':
    if not device.is_mps():
        raise RuntimeError('Apple Silicon Metal (MPS) is not available in PyTorch. OS Studio requires an Apple Silicon Mac (M1 or newer).')
    import mlx.core as mx
    if hasattr(mx, 'metal') and hasattr(mx.metal, 'is_available') and not mx.metal.is_available():
        raise RuntimeError('Apple MLX Metal backend is not available. OS Studio requires an Apple Silicon Mac (M1 or newer).')
elif not device.is_cuda():
    raise RuntimeError('NVIDIA CUDA is not available. Check your NVIDIA driver before starting.')
if not shutil.which('ffmpeg'):
    raise RuntimeError('FFmpeg CLI is missing. Run Install in Pinokio to provision it.')
for name in ['fastapi', 'uvicorn', 'transformers', 'soundfile', 'lameenc', 'librosa', 'scipy.sparse.linalg', 'torchsde', 'whisperx']:
    importlib.import_module(name)
import library
marker = {'python': sys.version.split()[0], 'torch': torch.__version__,
          'backend': 'mlx+mps' if sys.platform == 'darwin' else device.device_type(),
          'gpu': device.gpu_name(),
          'verified': time.time(), 'models_dir': library.MODELS_DIR}
if sys.platform == 'darwin':
    import mlx.core as mx
    marker['mlx'] = getattr(mx, '__version__', 'installed')
(APP / '.installed.json').write_text(json.dumps(marker, indent=2), encoding='utf-8')
print('OS Studio installation verified: ' + json.dumps(marker), flush=True)
