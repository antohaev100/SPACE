# Google Colab Remote GPU Runner Setup — Google Drive Tunnel

This guide turns a **Google Colab GPU runtime** (`L4`, `T4`, or `A100`) into an automated remote test runner over **Google Drive (`colab_tunnel`)** so your local terminal can pull, build, run `perf_bench` on the Colab GPU, and download `report.json`, `contact_sheet.png`, and `debug_matrix.png` automatically via [colab_drive_run.ps1](colab_drive_run.ps1).

*(Looking to trigger Colab benchmarks from **Google AI Studio** or any terminal using only a GitHub PAT? See [COLAB_GITHUB_SETUP.md](COLAB_GITHUB_SETUP.md) instead.)*

---

## 1. Select a GPU Runtime in Colab

1. Open [Google Colab](https://colab.research.google.com/) → **New Notebook**.
2. Go to **Runtime → Change runtime type** → **GPU** (`L4`, `T4`, or `A100`) → **Save**.

---

## 2. Cell 1 — Install Vulkan ICD (`libEGL_nvidia`), Rust, `cloudflared` & Clone Repo

Run once per Colab session:

```python
%%bash
set -e

echo "=== 1. Checking NVIDIA GPU ==="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

echo "=== 2. Installing Vulkan tools, Rust, and cloudflared ==="
sudo apt-get update -qq
sudo apt-get install -y -qq vulkan-tools libvulkan1 mesa-vulkan-drivers pkg-config wget

NV_EGL=$(ldconfig -p | awk '/libEGL_nvidia\.so\.0/{print $NF; exit}')
if [ -z "$NV_EGL" ]; then
  NV_EGL=$(find /usr/lib64-nvidia /usr -name "libEGL_nvidia.so.0" 2>/dev/null | head -n 1)
fi
if [ -n "$NV_EGL" ]; then
  sudo mkdir -p /etc/vulkan/icd.d
  sudo tee /etc/vulkan/icd.d/nvidia_icd.json >/dev/null <<EOF
{
    "file_format_version" : "1.0.0",
    "ICD" : {
        "library_path" : "$NV_EGL",
        "api_version" : "1.3.0"
    }
}
EOF
fi

LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-} \
VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json \
  vulkaninfo --summary | grep -E "deviceType|deviceName|driverName"

if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
fi
source "$HOME/.cargo/env"

if ! command -v cloudflared >/dev/null 2>&1; then
  wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
fi

if [ ! -d "/content/SPACE" ]; then
  git clone https://github.com/antohaev100/SPACE.git /content/SPACE
else
  cd /content/SPACE && git pull --ff-only
fi
```

---

## 3. Cell 2 — Initial Build & Golden Reference Generation

Run once after cloning so `perf_bench` is precompiled and `golden_refs/` exists on Colab:

```python
%%bash
set -e
source "$HOME/.cargo/env"
cd /content/SPACE

export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export WGPU_BACKEND=vulkan

cargo build --profile bench-native --bin perf_bench --features native_bench

./target/bench-native/perf_bench \
  --scenarios all \
  --mode full \
  --debug-views all \
  --resolution 1280x720 \
  --scale 0.50 \
  --seed 4281974 \
  --output ./run_artifacts \
  --golden ./golden_refs \
  --update-golden
```

---

## 4. Cell 3 — Mount Google Drive (`colab_tunnel`) & Start Drive Worker

Run this cell and **leave it running**. It mounts Google Drive and starts the **Google Drive job poller** (`COLAB_DISABLE_CLOUDFLARE=1` skips `cloudflared` so you never depend on flaky `trycloudflare.com` DNS or copy URLs/tokens):

```python
import os
from google.colab import drive

drive.mount("/content/drive")
tunnel_dir = "/content/drive/MyDrive/colab_tunnel"
os.makedirs(tunnel_dir, exist_ok=True)
os.environ["SPACE_DRIVE_TUNNEL_DIR"] = tunnel_dir
os.environ["COLAB_DISABLE_CLOUDFLARE"] = "1"  # remove this line if you also want the fallback HTTP tunnel

!git -C /content/SPACE pull --ff-only
!python3 /content/SPACE/tools/colab_drive_worker.py
```

Look for this line in Cell 3 output:
```text
Google Drive job poller active: /content/drive/MyDrive/colab_tunnel
```

*(Optional fallback: if you remove `COLAB_DISABLE_CLOUDFLARE=1`, Cell 3 also prints a temporary `trycloudflare.com` URL and Bearer token that can be saved in `.colab.env.json`.)*

---

## 5. Local Google Drive API Setup (One-Time)

Both job control (`job_<id>.json` / `result_<id>.json`) and PNG artifact bundles (`artifacts_<id>.tar.gz`) transfer through your `colab_tunnel` Google Drive folder (~**12s** for 36 PNGs vs ~`190s` over `trycloudflare.com`). Every response JSON and `.tar.gz` bundle is **permanently deleted** from Drive (skipping Trash) right after download so the folder stays empty like a tunnel.

1. **Install the Python packages locally:**
   ```powershell
   pip install google-api-python-client google-auth-httplib2 google-auth-oauthlib
   ```
2. **Save your credentials JSON in the repo root as `.gdrive_credentials.json`** (already in `.gitignore`):
   - `SPACE\.gdrive_credentials.json`
   - Both credential types are auto-detected:
     - **OAuth 2.0 Client ID (Desktop app):** First run opens a browser consent prompt once and caches `.gdrive_token.json` (gitignored) so future runs are fully automatic.
     - **Service Account JSON:** No browser prompt needed, **but you must share the `colab_tunnel` Drive folder with the service account email (`client_email` in the JSON) as Editor.**
3. **Optional HTTP fallback:** If `.gdrive_credentials.json` is missing and `.colab.env.json` is configured, `colab_drive_client.py` automatically falls back to `/artifacts.tar.gz` (or parallel `/artifact/<path>`) over HTTP.

---

## 6. Running Tests Automatically from Local Terminal

Once `.gdrive_credentials.json` is saved and Cell 3 is running, any local command runs directly on your **Colab GPU** and downloads `report.json` + all PNGs into `./colab_artifacts/`:

```powershell
# Check GPU, commit & Google Drive tunnel status
.\colab_drive_run.ps1 --transport drive --health

# Run full 3-pass suite (pulls latest main, rebuilds perf_bench, runs all 9 scenarios)
.\colab_drive_run.ps1 --transport drive --scenarios all --mode full --debug-views auto --debug-moments 3 --resolution 1280x720 --scale 0.50

# Re-run without pulling/rebuilding
.\colab_drive_run.ps1 --transport drive --no-pull --no-build --scenarios all --mode full --debug-views auto --debug-moments 3 --resolution 1280x720 --scale 0.50

# Selective scenario / debug capture
.\colab_drive_run.ps1 --transport drive --scenarios '03_planet_look_surface,09_space_to_ant_descent' --mode full --debug-views mode_1_lod_level,mode_4_primary_steps,mode_8_normals
```

### Security Notes
- `.gdrive_credentials.json`, `.gdrive_token.json`, `.colab.env.json`, `run_artifacts/`, and `colab_artifacts/` are all in `.gitignore` and never committed.
- Stopping Cell 3 (or closing Colab) immediately stops the worker.
