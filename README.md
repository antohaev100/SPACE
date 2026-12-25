# SPACE — Multi-Scale SDF Solar System Engine

A real-time, pure-**WebGPU** procedural solar system engine written in **Rust + WGSL** (targeting both **Web `wasm32-unknown-unknown`** and **Native Windows Desktop via Vulkan/DX12**), capable of seamless navigation across **16+ orders of magnitude**—from millimeter-scale surface grit (`1 mm`) to full interplanetary orbits (`10+ AU`).

**Live WebGPU Build (GitHub Pages):** `https://antohaev100.github.io/SPACE/` *(built & deployed automatically by [.github/workflows/static.yml](.github/workflows/static.yml))*.

---

## Highlights

- **Pure Rust + WebGPU (`wgpu` 31.0.1 + WGSL):** Zero WebGL fallbacks, zero JavaScript UI frameworks, and static deployment into `dist/`.
- **54-Level 2-Level Sparse Toroidal Clipmap Hierarchy & True `≤ 1 px/sample` Vision:** Dynamic voxel spacing $s(L) = 0.001 \cdot 2^L\text{ m}$ (`L00 = 1 mm` up to `L53 ≈ 9×10¹² m`), frustum-shifted `64³` macro-page tables (`54 MB`) pointing into a sparse pool of `32,768` `8³` brick sub-pages (`64 MB`, `512³` virtual bricks = `4096³` voxels/level), hybrid proactive-coarse + lock-free GPU ray-guided demand streaming (`32,768` bricks/frame) with automatic off-frustum eviction, a 64-bit occupancy bitmask (`vec2<u32>`), and a `512×512×1920` `rgba8snorm` 3D brick atlas (`983,040` bricks / `1.875 GiB` VRAM of `8³` texels storing `.r` signed distance + `.g` hard baked `material_id`). Inside the 54-level clipmap hierarchy, baked bricks are the unified source of geometry and materials for all rays (see [Specification.md](Specification.md) v0.3).
- **Hierarchical, Scale-Gated Procedural Generation:** Precision-safe `f64`→`f32` coordinates (`cam_cell_1m` + `cam_frac_1m`), parent→child inheritance with strong nested grouped randomness (Stars → Planets → Moons → Biomes → Groves/Clusters → Multi-Species Flora & Geology → Ant-Scale Grit), and strict Nyquist `s(L)` LOD gating to prevent thin-geometry aliasing and keep baking fast (see [ProcGen_spec.md](ProcGen_spec.md)).
- **Unified Clipmap Lighting & Fullscreen HDR Pipeline:**
  - Quarter-resolution conservative depth pre-pass, dual-level empty-page / empty-brick DDA + inner-brick raymarching, cross-brick 4-tap normals, and per-body PBR material LUT (`base_color`, `metallic`, `specular`, `roughness`, `anisotropy`, `emissive`, `opacity`, `subsurface`) driving direct anisotropic GGX lighting, clipmap soft/hard shadows with canopy opacity, pure-clipmap SDF AO, clipmap specular reflections, and 1-bounce clipmap GI—plus atmospheric scattering, swirling clouds, planetary rings, sub-pixel HDR dots, separable bloom, and ACES tonemapping.
- **Dual-Frame Navigation, Telemetry & Dynamic Scale:**
  - **Planet Mode:** Orientation gravity aligned to the nearest body's radial up (`WASD` moves along great-circle arcs at constant altitude, `Space`/`C` moves vertically, pitch clamped to `[-89°, +89°]`, `Q`/`E` roll disabled), with live **`Altitude`** readout in the HUD.
  - **Space Mode (6-DOF):** Automatic hysteresis transition (`22%` / `28%` of body radius) into free 6-DOF flight with `Q`/`E` roll, switching the HUD readout to **`Closest Body`** distance.
  - **Scale & Speed:** Continuous player scaling (`Z`/`X`) from ant-scale (`1 mm`) to cosmic scale, `Shift`/`Ctrl` doubles (`2×`) or halves (`0.5×`) speed on each press up to `10¹³×`, and `FOV (POV)` (`30°–120°`) coupled with viewport width and resolution scale for exact `0.50–1.00 px/sample` LOD selection.
- **Native Windows Desktop App (`feature = "desktop"`):** Runs directly on Vulkan/DX12 via `winit` without browser sandboxing or WebGPU's `2 GiB` buffer cap, featuring a zero-dependency pure-`wgpu` **Settings & Debug Views** overlay (all 27 debug modes, tier/flag toggles, 9 overlays), full-resolution swapchain & UI decoupled from internal resolution scaling (3D scene stretches cleanly to fill the window), and shared `PersistedState` persistence (`solar_sdf_settings.json` on desktop, `localStorage` on web).
- **VRAM-Aware Resolution Scaling & GPU Error Handling:** Computes `max_resolution_scale` from adapter limits, viewport size, and FOV on startup, resize, and FOV change (warns if VRAM is below `0.25×` and clamps sliders to `max`). Includes `on_uncaptured_error`, `set_device_lost_callback`, `OutOfMemory` error scope on brick atlas allocation (native), raised `max_storage_buffer_binding_size`, and explicit `.destroy()` cleanup on resize.
- **Zero-Overhead Production Strip:** All debug visualizations, GPU/CPU/VRAM/RAM profilers, `TIMESTAMP_QUERY` requests, and benchmark demos are gated behind `#[cfg(feature = "debug_vis")]` (`default = []`) and completely stripped from production builds.

---

## Architecture & Repository Layout

```text
.
├── Specification.md                            # Core engine, 2-level sparse 1 px/sample & brick-only spec (v0.3)
├── ProcGen_spec.md                             # Hierarchical procgen, Nyquist LOD & realism spec
├── PROCGEN_AGENT_GUIDE.md                      # ProcGen agent playbook, WGSL/Rust examples & Colab visual loop
├── PROCGEN_BUGS.md                             # Visual, shader, LOD & Colab tooling bug log
├── Natural_Objects_Nested_List_Cosmic_to_Ant.md # Cosmic-to-ant natural objects taxonomy reference
├── debug_spec.md                               # Debug visualization & probe specification
├── Test_spec.md                                # 3-pass headless perf/visual/debug test spec
├── COLAB_DRIVE_SETUP.md                        # Google Colab runner guide (Google Drive tunnel)
├── COLAB_GITHUB_SETUP.md                       # Google Colab runner guide (GitHub Issues & Releases)
├── Cargo.toml                                  # Crate config (default, debug_vis, native_bench, desktop)
├── build.ps1                                   # Static WASM builder (production or -DebugVis)
├── bench.ps1                                   # Local headless native GPU benchmark wrapper
├── colab_drive_run.ps1                         # Remote Colab GPU runner wrapper (Google Drive tunnel)
├── colab_github_run.ps1                        # Remote Colab GPU runner wrapper (GitHub Issues & Releases)
├── .github/workflows/static.yml                # GitHub Actions: build stripped WASM & deploy Pages
├── web/
│   ├── index.html                              # Minimal static shell & HUD
│   └── style.css                               # Minimal dark HUD styling
├── tools/
│   ├── anomaly_analyzer.py                     # Temporal optical-flow anomaly detection & 3x2 diagnostic grids
│   ├── colab_drive_worker.py                   # Colab Google Drive (+ optional HTTP tunnel) worker
│   ├── colab_drive_client.py                   # Local CLI client for Google Drive Colab execution
│   ├── colab_github_worker.py                  # Colab GitHub Issues + Releases benchmark worker
│   └── colab_github_client.py                  # CLI client for GitHub-queued Colab execution (AI Studio / local)
├── src/
│   ├── lib.rs                                  # WASM entrypoint, main loop, input, HUD, ?bench=1 hook
│   ├── state.rs                                # Camera/nav state, VRAM res-scale caps, shared persistence
│   ├── solar_system.rs                         # Hierarchical seeded system generator, f64 SDF & collision
│   ├── clipmap.rs                              # 54-level frustum-shifted 2-level sparse clipmap & bitmask
│   ├── renderer.rs                             # WebGPU/native renderer, PBR material LUT, compute dispatch
│   ├── debug.rs                                # [debug_vis] Debug state, GPU structs, streaming metrics
│   ├── debug_ui.rs                             # [debug_vis] Debug Drawer, stacked perf charts, 2D overlays
│   ├── profiler.rs                             # [debug_vis] CPU/GPU/VRAM/RAM profiler & scenario suite
│   ├── bin/
│   │   ├── desktop.rs                          # [desktop] Native Windows winit app & input loop
│   │   ├── desktop_support/ui.rs               # [desktop] Pure-wgpu Settings & 27-mode Debug Views overlay
│   │   └── perf_bench.rs                       # [native_bench] 3-pass headless Perf/Visual/Debug CLI
│   └── shaders/
│       ├── sdf.wgsl                            # Shared hierarchical SDF, Nyquist scale-gated layers & material IDs
│       ├── bake_brick.wgsl                     # Compute shaders: 2-stage reclaim, page/sub-page classify, demand alloc & 8x8x8 bake
│       ├── raymarch.wgsl                       # Depth pre-pass, dual-level DDA, ray-guided demand, unified clipmap lighting
│       ├── subpixel.wgsl                       # Sub-pixel HDR dot pass, bloom H/V, ACES composite
│       ├── raymarch_debug.wgsl                 # [debug_vis] 27 debug view modes, 3D overlays, pixel probe
│       └── subpixel_debug.wgsl                 # [debug_vis] Debug sub-pixel & composite overrides
└── perf_results/                               # Saved JSON benchmark baselines & comparisons
```

---

## Prerequisites

- **Rust toolchain** with the `wasm32-unknown-unknown` target:
  ```powershell
  rustup target add wasm32-unknown-unknown
  ```
- **`wasm-bindgen-cli`** matching `Cargo.toml` (`0.2.130`):
  ```powershell
  cargo install wasm-bindgen-cli --version 0.2.130
  ```
- A **WebGPU-capable browser** (Chrome / Edge / Firefox Nightly) for the web app, or a Vulkan/DX12 GPU for the native headless benchmark.

---

## Building & Running (Web)

### 1. Stripped Production Build (Recommended for deployment)
Strips all debug shaders, overlays, profiler timers, and `TIMESTAMP_QUERY` requests at compile time (`~674 KB` WASM):
```powershell
.\build.ps1
```

### 2. Debug & Profiler Build
Enables the Debug Drawer (`` ` ``), 27 view modes, 3D/2D overlays, click-to-probe, brick atlas slice inspector, live CPU/GPU stacked charts, and the `?bench=1` browser demo:
```powershell
.\build.ps1 -DebugVis
```

### 3. Serve Statically
Serve `dist/` from any static HTTP server:
```powershell
python -m http.server 8088 --bind 127.0.0.1 --directory dist
```
Then open `http://127.0.0.1:8088/` (or `http://127.0.0.1:8088/?bench=1` in a `-DebugVis` build to auto-run all 9 scenarios in-browser).

---

## Building & Running (Native Desktop — Windows)

Runs directly on your GPU via **Vulkan/DX12** (bypassing browser WebGPU/Dawn limits and using your discrete GPU directly):

```powershell
# Build release desktop executable
cargo build --release --features desktop --bin solar_sdf_desktop

# Run with saved settings (solar_sdf_settings.json)
.\target\release\solar_sdf_desktop.exe

# Optional startup overrides
.\target\release\solar_sdf_desktop.exe --scale 0.25 --fov 75
```

- **Decoupled render scale & UI:** The swapchain stays at full native window resolution (`window_w × window_h`), the 3D scene renders at `floor(window × resolution_scale)` and stretches cleanly to fill the window, and the **Settings / Debug** UI overlay stays razor-sharp at native resolution.
- **Shared settings (`PersistedState`):** Desktop reads/writes `solar_sdf_settings.json` using the exact same JSON schema as browser `localStorage` (auto-saved on changes and on close; do not commit `solar_sdf_settings.json`).
- **Startup diagnostics:** Prints the selected GPU adapter, backend, driver, `max_buffer`, `max_storage_binding`, and `max_tex_3d` limits to the terminal.

---

## Controls

| Input | Action |
| --- | --- |
| **Click canvas** | Pointer-lock mouselook (`Esc` to release) |
| **`W` `A` `S` `D`** | Move horizontally (great-circle constant altitude on planets; free forward/strafe in space) |
| **`Space` / `C`** | Move up / down (radial up/down on planets; camera up/down in space) |
| **`Q` / `E`** | Roll left / right (Space 6-DOF mode only) |
| **`Shift` / `Ctrl`** | Double (`2×`) / halve (`0.5×`) flight speed on each press |
| **Mouse Wheel** | Fine-tune flight speed |
| **`Z` / `X`** (or **`-` / `=`**) | Shrink / grow player scale continuously |
| **`N`** | Toggle terrain collision / noclip |
| **`` ` ``** *(Debug / Desktop)* | Toggle Debug Views & Profiler panel |
| **`Tab` / `F1`** *(Desktop)* | Toggle Settings panel (Res Scale, FOV, Reset, Save) |
| **`1` / `2` / `R`** *(Desktop)* | Reset to Planet Surface / Solar System / New Seed |
| **`Up` / `Down`** *(Desktop)* | Adjust resolution scale (clamped to VRAM max) |
| **`Left` / `Right`** *(Desktop)* | Adjust FOV (recalculates max resolution scale) |
| **`[` / `]` / `0`** *(Debug build)* | Cycle debug view modes / reset to Final Lit |
| **`F`** *(Debug build)* | Freeze / resume clipmap streaming |

---

## Debug Visualization Suite (`debug_vis`)

See [debug_spec.md](debug_spec.md) for the full specification. Highlights include:
- **27 View Modes:** Existing LOD, traversal, geometry, shading, and procgen views, plus per-pixel primary brick-sample, full-SDF-evaluation, and terrain-only-SDF-evaluation heatmaps.
- **Composable 3D & 2D Overlays:** Brick grid wireframe, clipmap level boundaries, toroidal wrap seams, recently baked bricks, precision split grid, sub-pixel reticles, CPU collision & gradient, dominant light vector, and octave cutoff contour.
- **Click-to-Probe & 3D Brick Atlas Z-Slice Inspector:** Inspect hit tier, level, brick ID, step counts, SDF/brick/shadow/AO sample counts, traversal budget, and SDF error under any pixel.

---

## Automated Perf, Visual & Debug Suite (`Test_spec.md`)

Both the in-browser `?bench=1` runner and the headless native `perf_bench` harness share a deterministic multi-scale scenario suite (`01`–`16`, expandable with targeted realism showcases) measuring CPU/GPU pass timings, VRAM/RAM/CPU/GPU hardware utilization, contact sheets, and debug matrices—see [Test_spec.md](Test_spec.md) for the full scenario catalog and acceptance gates.

### Local Headless GPU Runner (`bench.ps1`)
Runs Pass 1 (CPU + GPU `TIMESTAMP_QUERY`), Pass 2 (`contact_sheet.png`, flicker/solid-color gates, golden diffs), and Pass 3 (`debug_matrix.png` freeze-and-sweep) locally:

```powershell
# Fast performance-only run across all 9 scenarios
.\bench.ps1 --mode perf-only

# Full 3-pass run on selected scenarios (quote comma lists in PowerShell)
.\bench.ps1 --scenarios '01,03,09' --mode full --resolution 960x427

# Compare against a saved baseline
.\bench.ps1 --mode perf-only --compare perf_results/baseline.json
```

### Remote Google Colab GPU Runners
Two remote Colab transports are available—see [AGENTS.md](AGENTS.md) for agent usage:

1. **Google Drive Tunnel (`colab_drive_run.ps1`)** — see [COLAB_DRIVE_SETUP.md](COLAB_DRIVE_SETUP.md) for the 3-cell Colab setup (`libEGL_nvidia.so.0` Vulkan ICD + Google Drive `colab_tunnel`). Once `.gdrive_credentials.json` is configured locally:
   ```powershell
   .\colab_drive_run.ps1 --transport drive --health
   .\colab_drive_run.ps1 --transport drive --scenarios all --mode full --debug-views auto --debug-moments 3 --resolution 1280x720 --scale 0.50
   .\colab_drive_run.ps1 --transport drive --no-pull --no-build --scenarios 09_space_to_ant_descent --mode full
   ```

2. **GitHub Issues & Releases (`colab_github_run.ps1` / `tools/colab_github_client.py`)** — see [COLAB_GITHUB_SETUP.md](COLAB_GITHUB_SETUP.md) for the PAT-based setup that works from Google AI Studio or any terminal with zero `pip` dependencies:
   ```bash
   python3 tools/colab_github_client.py --health
   python3 tools/colab_github_client.py --cleanup --scenarios all --mode full --debug-views auto --debug-moments 3 --resolution 1280x720 --scale 0.50
   ```

---

## Testing

All Rust unit tests—including strict `naga` WGSL parsing & validation across all production and debug shaders—run natively without a browser:

```powershell
# Production (debug-stripped) test suite (15 tests)
cargo test

# Full debug + profiler + debug-shader test suite (20 tests)
cargo test --features debug_vis
```
