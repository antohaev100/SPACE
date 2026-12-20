# SPACE — Multi-Scale SDF Solar System Engine

A real-time, pure-**WebGPU** procedural solar system engine written in **Rust (`wasm32-unknown-unknown`) + WGSL**, capable of seamless navigation across **16+ orders of magnitude**—from millimeter-scale surface grit (`1 mm`) to full interplanetary orbits (`10+ AU`)—compiled to a zero-framework static web bundle.

**Live WebGPU Build (GitHub Pages):** `https://antohaev100.github.io/SPACE/` *(built & deployed automatically by [.github/workflows/static.yml](.github/workflows/static.yml))*.

---

## Highlights

- **Pure Rust + WebGPU (`wgpu` 31.0.1 + WGSL):** Zero WebGL fallbacks, zero JavaScript UI frameworks, and static deployment into `dist/`.
- **54-Level Toroidal Clipmap Hierarchy:** Dynamic voxel spacing $s(L) = 0.001 \cdot 2^L\text{ m}$ (`L00 = 1 mm` up to `L53 ≈ 9×10¹² m`), `32³` toroidal pointer grids per level, a 64-bit occupancy bitmask (`vec2<u32>`) for $O(1)$ empty-level skipping, and a `256³` `r8snorm` 3D brick atlas (`32,768` bricks of `8³` texels).
- **Precision-Safe Procedural SDF:**
  - Camera-relative `f64` → `f32` coordinates on CPU with exact `1 m` integer cell splitting (`cam_cell_1m` + `cam_frac_1m`) so millimeter-scale terrain and scattered boulders/cobbles/pebbles stay jitter-free anywhere in the solar system.
  - 15-octave fBm terrain with analytical octave clamping (`min_wl = 2.8·s(L)`) and Lipschitz early-out.
- **Fullscreen Raymarch + HDR Pipeline:**
  - Multi-body broadphase (no foreground moon cutouts), resolution-matched clipmap traversal, hardware trilinear brick lookup, inner DDA empty-cell skipping, grazing silhouette recovery, NaN-proof cross-brick 4-tap normals, clipmap-accelerated soft shadows & SDF AO, sub-pixel HDR dot pass for distant stars/planets/moons, half-res separable bloom, and ACES filmic tonemapping.
- **Dual-Frame Navigation, Telemetry & Dynamic Scale:**
  - **Planet Mode:** Orientation gravity aligned to the nearest body's radial up (`WASD` moves along great-circle arcs at constant altitude, `Space`/`C` moves vertically, pitch clamped to `[-89°, +89°]`, `Q`/`E` roll disabled), with live **`Altitude`** readout in the HUD.
  - **Space Mode (6-DOF):** Automatic hysteresis transition (`22%` / `28%` of body radius) into free 6-DOF flight with `Q`/`E` roll, switching the HUD readout to **`Closest Body`** distance.
  - **Scale & Speed:** Continuous player scaling (`Z`/`X`) from ant-scale (`1 mm`) to cosmic scale, `Shift`/`Ctrl` doubles (`2×`) or halves (`0.5×`) speed on each press up to `10¹³×`, and `FOV (POV)` (`30°–120°`) coupled with viewport width and resolution scale for LOD tuning.
- **Zero-Overhead Production Strip:** All debug visualizations, GPU/CPU profilers, `TIMESTAMP_QUERY` requests, and benchmark demos are gated behind `#[cfg(feature = "debug_vis")]` (`default = []`) and completely stripped from production builds.

---

## Architecture & Repository Layout

```text
.
├── Specification.md              # Full engine specification
├── debug_spec.md                 # Debug visualization & probe specification
├── Test_spec.md                  # 3-pass headless perf/visual/debug test specification
├── COLAB_DRIVE_SETUP.md          # Google Colab runner guide (Google Drive tunnel)
├── COLAB_GITHUB_SETUP.md         # Google Colab runner guide (GitHub Issues & Releases)
├── Cargo.toml                    # Crate config (default = production; debug_vis; native_bench)
├── build.ps1                     # Static WASM builder (production or -DebugVis)
├── bench.ps1                     # Local headless native GPU benchmark wrapper
├── colab_drive_run.ps1           # Remote Colab GPU runner wrapper (Google Drive tunnel)
├── colab_github_run.ps1          # Remote Colab GPU runner wrapper (GitHub Issues & Releases)
├── .github/workflows/static.yml  # GitHub Actions: build stripped WASM & deploy Pages
├── web/
│   ├── index.html                # Minimal static shell & HUD
│   └── style.css                 # Minimal dark HUD styling
├── tools/
│   ├── colab_drive_worker.py     # Colab Google Drive (+ optional HTTP tunnel) worker
│   ├── colab_drive_client.py     # Local CLI client for Google Drive Colab execution
│   ├── colab_github_worker.py    # Colab GitHub Issues + Releases benchmark worker
│   └── colab_github_client.py    # CLI client for GitHub-queued Colab execution (AI Studio / local)
├── src/
│   ├── lib.rs                    # WASM entrypoint, main loop, input, HUD, ?bench=1 hook
│   ├── solar_system.rs           # Deterministic seeded system generator, f64 SDF & collision
│   ├── state.rs                  # Camera/nav state, Planet/Space gravity frame, persistence
│   ├── clipmap.rs                # 54-level toroidal clipmap, LRU brick atlas, bitmask
│   ├── renderer.rs               # WebGPU (wasm32) & headless native (native_bench) renderer
│   ├── debug.rs                  # [debug_vis] Debug state, GPU structs, streaming metrics
│   ├── debug_ui.rs               # [debug_vis] Debug Drawer, stacked perf charts, 2D overlays
│   ├── profiler.rs               # [debug_vis] Per-stage CPU/GPU profiler & 9-scenario suite
│   ├── bin/
│   │   └── perf_bench.rs         # [native_bench] 3-pass headless Perf/Visual/Debug CLI
│   └── shaders/
│       ├── sdf.wgsl              # Shared structs, hash/noise, 15-octave SDF, props, albedo
│       ├── bake_brick.wgsl       # Compute shaders: pointer scatter & 8x8x8 brick baking
│       ├── raymarch.wgsl         # Production fullscreen raymarcher, shadows, AO, corona
│       ├── subpixel.wgsl         # Sub-pixel HDR dot pass, bloom H/V, ACES composite
│       ├── raymarch_debug.wgsl   # [debug_vis] 18 debug view modes, 3D overlays, pixel probe
│       └── subpixel_debug.wgsl   # [debug_vis] Debug sub-pixel & composite overrides
└── perf_results/                 # Saved JSON benchmark baselines & comparisons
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
| **`` ` ``** *(Debug build)* | Toggle Debug & Performance Profiler Drawer |
| **`[` / `]` / `0`** *(Debug build)* | Cycle debug view modes / reset to Final Lit |
| **`F`** *(Debug build)* | Freeze / resume clipmap streaming |

---

## Debug Visualization Suite (`debug_vis`)

See [debug_spec.md](debug_spec.md) for the full specification. Highlights include:
- **27 View Modes:** Existing LOD, traversal, geometry, shading, and procgen views, plus per-pixel primary brick-sample, full-SDF-evaluation, and terrain-only-SDF-evaluation heatmaps.
- **Composable 3D & 2D Overlays:** Brick grid wireframe, clipmap level boundaries, toroidal wrap seams, recently baked bricks, precision split grid, sub-pixel reticles, CPU collision & gradient, dominant light vector, and octave cutoff contour.
- **Click-to-Probe & 3D Brick Atlas Z-Slice Inspector:** Inspect hit tier, level, brick ID, step counts, SDF/brick/shadow/AO sample counts, traversal budget, and SDF error under any pixel.

---

## Automated 9-Scenario Perf, Visual & Debug Suite (`Test_spec.md`)

Both the in-browser `?bench=1` runner and the headless native `perf_bench` harness share the same **9 deterministic scenarios**:

| ID | Scenario | Focus |
| --- | --- | --- |
| `01_space_look` | Space: Look Around | Starfield, multi-body broadphase, sub-pixel dots, bloom, corona |
| `02_planet_look_ant` | Planet Look: Ant (`+5 cm`) | `4 mm` scale, `L00–L01`, `cam_cell_1m` precision split, pebbles |
| `03_planet_look_surface` | Planet Look: Surface (`+32 m`) | `L08–L10` steady-state bricks, normals, soft shadows, SDF AO |
| `04_planet_look_high` | Planet Look: High (`0.03 R`) | Coarse clipmap levels, shadow/AO altitude fade, horizon rays |
| `05_planet_look_orbit` | Planet Look: Orbit (`0.35 R`) | `Space`↔`Planet` limb, analytical SDF handoff |
| `06_planet_fly_low_slow` | Planet Fly: Low & Slow (`4×`) | Fine brick streaming, smooth toroidal scrolling |
| `07_planet_fly_low_fast` | Planet Fly: Low & Fast (`32×`) | Aggressive `clipmap_scroll`, LRU eviction, `p99` stutter |
| `08_planet_fly_high_fast` | Planet Fly: High & Fast (`256×`) | High-speed coarse streaming (`~256–577 km/s`) |
| `09_space_to_ant_descent` | Descent: Space to Ant (`2.8 R` → `4 mm`) | Full `L24`→`L00` cascade, `Space`→`Planet` switch, 12-frame sheet |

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
# Production (debug-stripped) test suite (13 tests)
cargo test

# Full debug + profiler + debug-shader test suite (18 tests)
cargo test --features debug_vis
```
