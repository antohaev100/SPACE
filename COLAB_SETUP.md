# Google Colab Remote GPU Runner Setup (API + Tunnel)

This guide turns a **Google Colab GPU runtime** (`L4`, `T4`, or `A100`) into an automated remote test runner so **Antigravity / your local terminal** can pull, build, run `perf_bench` on the Colab GPU, and download `report.json`, `contact_sheet.png`, and `debug_matrix.png` automatically via [colab_run.ps1](colab_run.ps1).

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

## 4. Cell 3 — Start Remote API Worker & Cloudflare Tunnel

Run this cell and **leave it running**. It prints a temporary `https://<random>.trycloudflare.com` URL and a fresh Bearer `TOKEN`:

```python
!python3 /content/SPACE/tools/colab_worker.py
```

Copy the JSON block printed by Cell 3 into `.colab.env.json` in your local `SPACE` repo (already gitignored):

```json
{
  "url": "https://example-words.trycloudflare.com",
  "token": "PASTE_TOKEN_HERE"
}
```

*(Or paste the URL & token directly to Antigravity.)*

---

## 5. Running Tests Automatically from Local Terminal / Antigravity

Once `.colab.env.json` is saved, any local command runs directly on your **Colab GPU** and downloads `report.json` + all PNGs into `./colab_artifacts/`:

```powershell
# Check GPU & commit on Colab
.\colab_run.ps1 --health

# Run full 3-pass suite (pulls latest main, rebuilds perf_bench, runs all 8 scenarios)
.\colab_run.ps1 -- --scenarios all --mode full --debug-views auto --resolution 1280x720 --scale 0.50

# Fast perf-only check on Colab GPU
.\colab_run.ps1 -- --scenarios all --mode perf-only --resolution 1280x720 --scale 0.50

# Deep debug capture on specific scenarios
.\colab_run.ps1 -- --scenarios '03_planet_look_surface,07_planet_fly_low_fast' --mode debug --debug-views mode_1_lod_level,mode_4_primary_steps,mode_8_normals,mode_10_brick_error
```

### Security Notes
- `.colab.env.json` and `colab_artifacts/` are both in `.gitignore` and never committed.
- `tools/colab_worker.py` generates a fresh cryptographic Bearer token every time Cell 3 starts, binds only to `127.0.0.1:8765`, and only serves artifacts from `run_artifacts/`.
- Stopping Cell 3 (or closing Colab) immediately tears down the tunnel.
