// Optional local cache/tool overrides avoid re-downloading packages already cached on this PC.
// With no settings.local.json, use Pinokio's managed uv and cache normally.
const fs = require('fs');
const path = require('path');
const settingsPath = path.join(__dirname, 'settings.local.json');
const settings = fs.existsSync(settingsPath) ? JSON.parse(fs.readFileSync(settingsPath, 'utf8')) : {};
const uv = settings.uv_executable ? `"${settings.uv_executable}"` : 'uv';
// The venv's python lives in Scripts\ on Windows and bin/ on Linux.
const envPython = process.platform === 'win32' ? 'env/Scripts/python.exe' : 'env/bin/python';
const installEnv = { PYTHONUTF8: '1', UV_LINK_MODE: 'copy', ...(settings.uv_cache_dir ? { UV_CACHE_DIR: settings.uv_cache_dir } : {}) };
module.exports = {
  requires: { bundle: "ai" },
  run: [
    {
      when: "{{!which('ffmpeg')}}",
      method: "shell.run",
      params: { message: ["conda install -c conda-forge ffmpeg -y"] }
    },
    {
      when: `{{platform !== 'darwin' && !exists('app/${envPython}')}}`,
      method: "shell.run",
      params: { message: ["uv venv --python 3.10 app/env"] }
    },
    // macOS uses Python 3.12 so SciPy 1.17+ (pure-C PROPACK/ARPACK) loads cleanly on
    // macOS 27+. Using --clear upgrades earlier Python 3.10 Mac beta venvs on Update.
    {
      when: "{{platform === 'darwin' && !exists('app/env/bin/python3.12')}}",
      method: "shell.run",
      params: { message: ["uv venv --clear --python 3.12 app/env"] }
    },
    // Check hardware before multi-GB downloads: NVIDIA driver 580+ on Windows/Linux,
    // or Apple Silicon with 16 GB+ unified memory on macOS.
    {
      method: "shell.run",
      params: {
        path: "app", venv: "env",
        message: ["python ../tools/check_driver.py"],
        on: [
          { event: "/OS Studio can't install:.*/", break: true },
          { event: "/NVIDIA driver check passed/", kill: true },
          { event: "/Apple Silicon check passed/", kill: true }
        ]
      }
    },
    {
      method: "shell.run",
      params: {
        path: "app", venv: "env",
        env: installEnv,
        message: [
          `{{platform === 'darwin' ? '${uv} pip install --python ${envPython} -r requirements-mac.txt' : '${uv} pip install --python ${envPython} -r requirements.txt --index-strategy unsafe-best-match'}}`,
          `${uv} pip install --python ${envPython} whisperx==3.8.6 --no-deps`,
          "python ../tools/configure.py",
          "python ../tools/verify_install.py"
        ]
      }
    },
    {
      when: "{{platform === 'darwin'}}",
      method: "shell.run",
      params: {
        path: "app", venv: "env",
        env: { PYTHONUTF8: "1", PYTORCH_ENABLE_MPS_FALLBACK: "1" },
        message: ["python ../tools/mac_probe.py"]
      }
    },
    // Model download step mirrors prototype/system/examples/mochi/install.js (download after deps).
    // Reuses YuE2 weights already in another Pinokio app; downloads only what is missing.
    // Pattern capture with kill: true mirrors PINOKIO.md (shell.run -> on -> kill) so tqdm
    // progress bars on stderr can never prevent Pinokio from detecting completion.
    {
      method: "shell.run",
      params: {
        path: "app", venv: "env",
        env: { PYTHONUTF8: "1" },
        message: ["python ../tools/download_models.py"],
        on: [
          { event: "/Song model ready/", kill: true }
        ]
      }
    }
  ]
}
