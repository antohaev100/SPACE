# Google Colab Remote GPU Runner Setup — GitHub Issues & Releases

This guide turns a **Google Colab GPU runtime** (`L4`, `T4`, or `A100`) into an automated remote benchmark worker using **GitHub Issues (job queue)** and **GitHub Releases (artifact transfer)**—requiring **no Google Drive OAuth, no Cloudflare tunnel, and zero `pip install` dependencies**.

It works directly from **Google AI Studio Agent**, CI, or any local terminal with only a GitHub Fine-Grained PAT (`GITHUB_TOKEN`).

*(Looking for the local Google Drive `colab_tunnel` runner instead? See [COLAB_DRIVE_SETUP.md](COLAB_DRIVE_SETUP.md).)*

---

## 1. One-Time GitHub PAT Setup

1. Go to **GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**.
2. Restrict **Repository access** to **`antohaev100/SPACE`** only.
3. Grant **Repository permissions**:
   - **Issues:** Read and write *(used to queue, claim, comment, and close benchmark jobs)*
   - **Contents:** Read and write *(used to pull private repos if needed and create/upload/clean up Releases)*
4. Save the token in:
   - **Google Colab:** Click the **🔑 Secrets** icon in the left sidebar → **Add new secret** → Name: `GITHUB_TOKEN`, Value: your PAT → toggle **Notebook access ON**.
   - **Google AI Studio / Local terminal:** Expose `GITHUB_TOKEN` as an environment variable (or in a gitignored `.env` / `.github_token` file if environment variables aren't passed to your shell).

---

## 2. Select a GPU Runtime in Colab

1. Open [Google Colab](https://colab.research.google.com/) → **New Notebook**.
2. Go to **Runtime → Change runtime type** → **GPU** (`L4`, `T4`, or `A100`) → **Save**.

---

## 3. Cell 1 — Install NVIDIA Vulkan ICD, Rust & Clone Repo

Run once per Colab session. It uses your `GITHUB_TOKEN` Colab Secret so both public and private repos clone cleanly without saving the token inside `.git/config`:

```python
import os
from google.colab import userdata

os.environ["GITHUB_TOKEN"] = userdata.get("GITHUB_TOKEN").strip()
os.environ["GITHUB_REPO"] = "antohaev100/SPACE"
```

```python
%%bash
set -e

echo "=== 1. Checking NVIDIA GPU ==="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

echo "=== 2. Installing Vulkan tools & Rust ==="
sudo apt-get update -qq
sudo apt-get install -y -qq vulkan-tools libvulkan1 mesa-vulkan-drivers pkg-config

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

AUTH_B64=$(printf "x-access-token:%s" "$GITHUB_TOKEN" | base64 -w 0)
if [ ! -d "/content/SPACE" ]; then
  git -c "http.https://github.com/.extraheader=AUTHORIZATION: basic $AUTH_B64" \
    clone "https://github.com/${GITHUB_REPO}.git" /content/SPACE
else
  cd /content/SPACE
  git -c "http.https://github.com/.extraheader=AUTHORIZATION: basic $AUTH_B64" pull --ff-only
fi
```

---

## 4. Cell 2 — Initial Build & Golden Reference Generation

Run once per Colab session so `perf_bench` is precompiled and `golden_refs/` exists on Colab:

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

## 5. Cell 3 — Start the GitHub Benchmark Worker

Run this cell and **leave it running**. It auto-creates the `job:queued`, `job:running`, `job:done`, and `job:failed` labels on the repo and polls for queued benchmark issues every 15 seconds:

```python
import os
from google.colab import userdata

os.environ["GITHUB_TOKEN"] = userdata.get("GITHUB_TOKEN").strip()
os.environ["GITHUB_REPO"] = "antohaev100/SPACE"
os.environ["GITHUB_POLL_INTERVAL"] = "15"

!python3 /content/SPACE/tools/colab_github_worker.py
```

Look for this banner in Cell 3 output:
```text
====================================================================
COLAB GITHUB BENCHMARK WORKER READY
Repo          : antohaev100/SPACE
Local repo    : /content/SPACE
Poll interval : 15s
Listening for : open issues labeled 'job:queued'
====================================================================
```

---

## 6. Running Benchmarks from Google AI Studio or Local Terminal

Make sure `GITHUB_TOKEN` is available in your terminal environment (and push/sync any code changes to GitHub first unless passing `--no-pull`).

### Linux / macOS / Google AI Studio Terminal
```bash
# 1. Verify Colab worker is online (returns GPU, commit SHA, Vulkan status)
python3 tools/colab_github_client.py --health

# 2. Run a quick selective benchmark and clean up the temporary Release afterward
python3 tools/colab_github_client.py --cleanup --scenarios 03,09 --mode full --debug-views auto --debug-moments 3 --resolution 1280x720 --scale 0.50

# 3. Run the full 9-scenario suite (pulls latest main, rebuilds perf_bench, downloads into colab_artifacts/)
python3 tools/colab_github_client.py --cleanup --scenarios all --mode full --debug-views auto --debug-moments 3 --resolution 1280x720 --scale 0.50

# 4. Re-run without pulling or rebuilding, saving into a per-job folder
python3 tools/colab_github_client.py --no-pull --no-build --cleanup --out-dir 'results/job-{job}' --scenarios 03 --mode full

# 5. Test a specific branch or commit SHA
python3 tools/colab_github_client.py --ref my-feature-branch --cleanup --scenarios 03 --mode full
```

### Windows PowerShell Wrapper
```powershell
.\colab_github_run.ps1 --health
.\colab_github_run.ps1 --cleanup --scenarios '03,09' --mode full --debug-views auto --debug-moments 3
```

---

## 7. Practical Notes & Watchouts

- **Zero external Python dependencies:** Both `tools/colab_github_worker.py` and `tools/colab_github_client.py` use only the Python 3 standard library.
- **Push before benchmarking edits:** Colab pulls from GitHub (`origin/main` or `--ref <branch_or_sha>`). In Google AI Studio (where `.git` is not present locally), sync your edits to GitHub before running without `--no-pull`.
- **Keep Releases tidy:** Pass `--cleanup` to automatically delete the temporary `job-{number}` Release and tag immediately after downloading `report.json` + PNGs.
- **Hard timeout:** `--timeout` defaults to `600` seconds (10 minutes). If Colab disconnects or idles out, the client exits with code `124` and prints the GitHub Issue link.
- **Security:** Never commit `GITHUB_TOKEN`, `.github_token`, or `.env` (all are in `.gitignore`). Stopping Cell 3 immediately stops the Colab worker.
