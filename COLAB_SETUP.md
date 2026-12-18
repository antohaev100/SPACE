# Google Colab Headless Vulkan Setup & Benchmark Guide

This guide sets up a **Google Colab GPU runtime** (T4, L4, or A100) to build and run the headless `wgpu` Vulkan performance, visual, and debug test harness ([Test_spec.md](Test_spec.md)) on the **SPACE** Multi-Scale SDF Solar System Engine.

---

## 1. Select a GPU Runtime in Colab

1. Open [Google Colab](https://colab.research.google.com/) and create a **New Notebook**.
2. Click **Runtime → Change runtime type**.
3. Set **Hardware accelerator** to **GPU** (`T4`, `L4`, or `A100`).
4. Click **Save**.

---

## 2. Cell 1 — Verify GPU & Install Vulkan + Rust Toolchain

Paste and run this in your first Colab code cell:

```python
%%bash
set -e

echo "=== 1. Checking NVIDIA GPU ==="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

echo "=== 2. Installing Vulkan ICD & utilities ==="
sudo apt-get update -qq
sudo apt-get install -y -qq vulkan-tools libvulkan1 mesa-vulkan-drivers pkg-config

echo "=== 3. Registering headless NVIDIA Vulkan ICD (libEGL_nvidia.so.0) ==="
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

echo "=== 4. Checking Vulkan ICD Discovery ==="
LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-} \
VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json \
  vulkaninfo --summary | grep -E "deviceType|deviceName|driverName|apiVersion" || true

echo "=== 5. Installing Rust toolchain (if missing) ==="
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
fi
source "$HOME/.cargo/env"
rustc --version
cargo --version
```

> **Note (Headless Colab Vulkan):** Colab containers do not ship `nvidia_icd.json` by default and have no X11 `DISPLAY`, so `libEGL_nvidia.so.0` (rather than `libGLX_nvidia.so.0`) is required as the Vulkan ICD, along with `LD_LIBRARY_PATH=/usr/lib64-nvidia` and `VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json`.

---

## 3. Cell 2 — Clone Repo & Build Headless Runner

```python
%%bash
set -e
source "$HOME/.cargo/env"

if [ ! -d "/content/SPACE" ]; then
  git clone https://github.com/antohaev100/SPACE.git /content/SPACE
else
  cd /content/SPACE && git pull --ff-only
fi

cd /content/SPACE
export WGPU_BACKEND=vulkan
cargo build --profile bench-native --bin perf_bench --features native_bench
```

*(First clean compile takes ~2–3 minutes; subsequent incremental builds take a few seconds.)*

---

## 4. Cell 3 — Generate Milestone Golden References (First Run Only)

Run this once on a known-good commit to populate `golden_refs/<scenario_id>/contact_sheet.png` and `debug_matrix.png`:

```python
%%bash
set -e
cd /content/SPACE
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export WGPU_BACKEND=vulkan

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

## 5. Cell 4 — Full 3-Pass Suite (`Perf` + `Visual` + `Debug`)

Run this to execute all 8 scenarios across Perf, Visual, and Auto Debug passes:

```python
%%bash
set -e
cd /content/SPACE
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export WGPU_BACKEND=vulkan

./target/bench-native/perf_bench \
  --scenarios all \
  --mode full \
  --debug-views auto \
  --debug-moments 3 \
  --resolution 1280x720 \
  --scale 0.50 \
  --seed 4281974 \
  --output ./run_artifacts \
  --golden ./golden_refs \
  --tag colab_latest
```

---

## 6. Cell 5 — Fast Performance-Only Loop (Optional, Zero Readbacks)

Use this when you only want fast GPU/CPU timing numbers without rendering contact sheets or debug matrices:

```python
%%bash
set -e
cd /content/SPACE
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export WGPU_BACKEND=vulkan

./target/bench-native/perf_bench \
  --scenarios all \
  --mode perf-only \
  --resolution 1280x720 \
  --scale 0.50 \
  --compare ./perf_results/baseline.json
```

---

## 7. Cell 6 — Single-Scenario Deep Debug Capture (Optional)

Use this to inspect specific scenarios and specific debug views without running the whole suite:

```python
%%bash
cd /content/SPACE
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export WGPU_BACKEND=vulkan

./target/bench-native/perf_bench \
  --scenarios 03_planet_look_surface,07_planet_fly_low_fast \
  --mode debug \
  --debug-views mode_1_lod_level,mode_4_primary_steps,mode_8_normals,mode_10_brick_error,ovl_clipmap_grid \
  --debug-moments 3 \
  --resolution 1280x720 \
  --output ./run_artifacts \
  --golden ./golden_refs
```

---

## 8. Cell 7 — Inspect `report.json` & View Contact Sheets / Debug Matrices Inline

Run this Python cell to print hardware/perf metrics and display the rendered `contact_sheet.png`, `debug_matrix.png`, and diff heatmaps directly in your Colab notebook:

```python
import json, pathlib
from IPython.display import display, Image, Markdown

root = pathlib.Path("/content/SPACE/run_artifacts")
report = json.loads((root / "report.json").read_text())

meta = report["meta"]
print(f"Commit: {meta['commit']} | GPU: {meta['gpu']} | Driver: {meta['driver']}")
print(f"Res: {meta['resolution']} scale={meta['resolution_scale']} | Debug Profile: {meta['debug_profile']}")

for sc in report["scenarios"]:
    lines = [f"### `{sc['id']}` — **{sc['status'].upper()}**"]
    if "perf" in sc:
        p = sc["perf"]
        g = p["gpu_total_ms"]
        gp = p["gpu_passes_avg_ms"]
        lines.append(
            f"- **Perf:** {p['avg_fps']:.1f} FPS | GPU avg={g['avg']:.2f}ms "
            f"p50={g['p50']:.2f}ms p95={g['p95']:.2f}ms p99={g['p99']:.2f}ms | "
            f"Raymarch={gp['raymarch']:.2f}ms Bake={gp['bake_bricks']:.2f}ms"
        )
    if "visual" in sc:
        v = sc["visual"]
        lines.append(
            f"- **Visual:** solid={v['solid_color_frames']} flicker={v['flicker_spikes']} "
            f"t_delta_max={v['temporal_delta_max']:.4f} "
            f"diff_mean={v.get('diff_mean')} diff_max={v.get('diff_max')}"
        )
    if "debug" in sc:
        d = sc["debug"]
        lines.append(
            f"- **Debug:** views={d['views_captured']} bad_normals={d['invalid_normal_ratio']:.4f} "
            f"dbg_diff_max={d.get('debug_pixel_diff_max')}"
        )
    display(Markdown("\n".join(lines)))

    for key in ("visual", "debug"):
        if key in sc:
            for img_field in ("contact_sheet", "diff_heatmap", "debug_matrix", "debug_diff_heatmap"):
                rel = sc[key].get(img_field)
                if rel and (root / rel).exists():
                    print(rel)
                    display(Image(filename=str(root / rel)))
```

---

## 9. Optional — Keep Artifacts or Save Back to Google Drive

To preserve artifacts across Colab session resets:

```python
from google.colab import drive
drive.mount("/content/drive")

!mkdir -p /content/drive/MyDrive/SPACE_artifacts
!cp -r /content/SPACE/run_artifacts /content/drive/MyDrive/SPACE_artifacts/latest
```

---

## Quick Reference: All 8 Test Scenarios

1. `01_space_look` — Space 360° yaw + pitch sweep (`0.147 AU`)
2. `02_planet_look_ant` — Planet ant-scale look (`+5 cm`, `4 mm` scale, `L00–L01`)
3. `03_planet_look_surface` — Planet surface look (`+32 m`, `L08–L10`)
4. `04_planet_look_high` — Planet high-altitude look (`0.03 R`, `1 km` scale)
5. `05_planet_look_orbit` — Planet low-orbit limb look (`0.35 R`, `Space`↔`Planet`)
6. `06_planet_fly_low_slow` — Straight great-circle flight (`+32 m`, `4×` speed)
7. `07_planet_fly_low_fast` — Straight great-circle flight (`+80 m`, `32×` speed)
8. `08_planet_fly_high_fast` — Straight high-altitude cruise (`0.02 R`, `256×` speed)
