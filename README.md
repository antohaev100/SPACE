# SPACE — Multi-Scale SDF Solar System Engine

A real-time, pure-**WebGPU** procedural solar system engine written in **Rust (`wasm32-unknown-unknown`) + WGSL**, capable of seamless navigation across **16+ orders of magnitude**—from millimeter-scale surface grit (`1 mm`) to full interplanetary orbits (`10+ AU`)—compiled to a zero-framework static web bundle.

---

## Highlights

- **Pure Rust + WebGPU (`wgpu` 31.0.1 + WGSL):** Zero WebGL fallbacks, zero JavaScript UI frameworks, and static deployment into `dist/`.
- **54-Level Toroidal Clipmap Hierarchy:** Dynamic voxel spacing $s(L) = 0.001 \cdot 2^L\text{ m}$ (`L00 = 1 mm` up to `L53 ≈ 9×10¹² m`), `32³` toroidal pointer grids per level, a 64-bit occupancy bitmask (`vec2<u32>`) for $O(1)$ empty-level skipping, and a `256³` `r8snorm` 3D brick atlas (`32,768` bricks of `8³` texels).
- **Precision-Safe Procedural SDF:**
  - Camera-relative `f64` → `f32` coordinates on CPU with exact `1 m` integer cell splitting (`cam_cell_1m` + `cam_frac_1m`) so millimeter-scale terrain and scattered boulders/cobbles/pebbles stay jitter-free anywhere in the solar system.
  - 15-octave fBm terrain with analytical octave clamping (`min_wl = 2·s(L)`) and Lipschitz early-out.
- **Fullscreen Raymarch + HDR Pipeline:**
  - Multi-body broadphase (no foreground moon cutouts), hardware trilinear brick lookup, inner DDA empty-cell skipping, seamless cross-brick 4-tap normals, clipmap-accelerated soft shadows & SDF AO, sub-pixel HDR dot pass for distant stars/planets/moons, half-res separable bloom, and ACES filmic tonemapping.
- **Dual-Frame Navigation & Dynamic Scale:**
  - **Planet Mode:** Orientation gravity aligned to the nearest body's radial up (`WASD` moves along great-circle arcs at constant altitude, `Space`/`Ctrl` moves vertically, pitch clamped to `[-89°, +89°]`, `Q`/`E` roll disabled).
  - **Space Mode (6-DOF):** Automatic hysteresis transition (`22%` / `28%` of body radius) into free 6-DOF flight with `Q`/`E` roll.
  - **Scale & Speed:** Continuous player scaling (`Z`/`X`) from ant-scale (`1 mm`) to cosmic scale, `Shift` doubles speed each press up to `10¹³×`, and `FOV (POV)` (`30°–120°`) coupled with viewport width and resolution scale for LOD tuning.
- **Zero-Overhead Production Strip:** All debug visualizations, GPU/CPU profilers, `TIMESTAMP_QUERY` requests, and benchmark demos are gated behind `#[cfg(feature = "debug_vis")]` (`default = []`) and completely stripped from production builds.

---

## Architecture & Repository Layout

```text
.
├── Specification.md              # Full engine specification
├── debug_spec.md                 # Debug visualization & probe specification
├── Cargo.toml                    # Crate config (default = production; debug_vis; native_bench)
├── build.ps1                     # Static WASM builder (production or -DebugVis)
├── bench.ps1                     # Headless native GPU benchmark wrapper
├── web/
│   ├── index.html                # Minimal static shell & HUD
│   └── style.css                 # Minimal dark HUD styling
├── src/
│   ├── lib.rs                    # WASM entrypoint, main loop, input, HUD, ?bench=1 hook
│   ├── solar_system.rs           # Deterministic seeded system generator, f64 SDF & collision
│   ├── state.rs                  # Camera/nav state, Planet/Space gravity frame, persistence
│   ├── clipmap.rs                # 54-level toroidal clipmap, LRU brick atlas, bitmask
│   ├── renderer.rs               # WebGPU (wasm32) & headless native (native_bench) renderer
│   ├── debug.rs                  # [debug_vis] Debug state, GPU structs, streaming metrics
│   ├── debug_ui.rs               # [debug_vis] Debug Drawer, stacked perf charts, 2D overlays
│   ├── profiler.rs               # [debug_vis] Per-stage CPU/GPU profiler & 6-scenario runner
│   ├── bin/
│   │   └── perf_bench.rs         # [native_bench] Terminal headless GPU benchmark CLI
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
Strips all debug shaders, overlays, profiler timers, and `TIMESTAMP_QUERY` requests at compile time (`~668 KB` WASM):
```powershell
.\build.ps1
```

### 2. Debug & Profiler Build
Enables the Debug Drawer (`` ` ``), 18 view modes, 3D/2D overlays, click-to-probe, brick atlas slice inspector, live CPU/GPU stacked charts, and the `?bench=1` browser demo:
```powershell
.\build.ps1 -DebugVis
```

### 3. Serve Statically
Serve `dist/` from any static HTTP server:
```powershell
python -m http.server 8088 --bind 127.0.0.1 --directory dist
```
Then open `http://127.0.0.1:8088/` (or `http://127.0.0.1:8088/?bench=1` in a `-DebugVis` build to auto-run the 6-scenario browser benchmark).

---

## Controls

| Input | Action |
| --- | --- |
| **Click canvas** | Pointer-lock mouselook (`Esc` to release) |
| **`W` `A` `S` `D`** | Move horizontally (great-circle constant altitude on planets; free forward/strafe in space) |
| **`Space` / `Ctrl`** | Move up / down (radial up/down on planets; camera up/down in space) |
| **`Q` / `E`** | Roll left / right (Space 6-DOF mode only) |
| **`Shift`** | Double flight speed on each press (up to `10¹³×`) |
| **Mouse Wheel** | Fine-tune flight speed |
| **`Z` / `X`** (or **`-` / `=`**) | Shrink / grow player scale continuously |
| **`N`** | Toggle terrain collision / noclip |
| **`` ` ``** *(Debug build)* | Toggle Debug & Performance Profiler Drawer |
| **`[` / `]` / `0`** *(Debug build)* | Cycle debug view modes / reset to Final Lit |
| **`F`** *(Debug build)* | Freeze / resume clipmap streaming |

---

## Debug Visualization Suite (`debug_vis`)

See [debug_spec.md](debug_spec.md) for the full specification. Highlights include:
- **18 View Modes:** Final Lit, Clipmap Level ID, Brick Atlas Utilization, Raymarch Tiers, Primary/Shadow/DDA/Bitmask Heatmaps, Brick vs. Exact SDF Error, Surface Normals, AO, Octave Count, Iso-Surface Slice, and more.
- **Composable 3D & 2D Overlays:** Brick grid wireframe, clipmap level boundaries, toroidal wrap seams, recently baked bricks, collision sphere + push-out normal, 54-level telemetry strip, and streaming graphs.
- **Click-to-Probe & 3D Brick Atlas Z-Slice Inspector:** Inspect exact hit tier, level, brick ID, step counts, and SDF error under any pixel.

---

## Performance Profiling & Headless Native GPU Benchmark

### In-Browser Profiler (`-DebugVis`)
Open the Debug Drawer (`` ` ``) to view live color-coded **CPU Frame Breakdown** (9 stages) and **GPU Pass Breakdown** (7 passes via WebGPU `TIMESTAMP_QUERY`), a 120-frame stacked history chart with `16.6 ms` / `33.3 ms` budget lines, and the 6-scenario benchmark table. Also exposed via `window.__runPerfDemo()` and `window.__perfReport`.

### Terminal Headless Native Benchmark (`bench.ps1`)
Run the exact same 6 deterministic scenarios, WGSL shaders, clipmap code, and hardware GPU timestamps directly from the terminal (zero browser overhead, auto-saves to `perf_results/latest.json`):

```powershell
# Run all 6 scenarios and save to perf_results/latest.json
.\bench.ps1

# Save a named snapshot to perf_results/<name>.json
.\bench.ps1 --tag baseline

# Run a single scenario (by index or slug substring)
.\bench.ps1 --scenario 02

# Compare current performance against a saved baseline
.\bench.ps1 --compare perf_results/baseline.json
```

### Measured Performance (`NVIDIA GeForce GTX 1050 Max-Q`, Vulkan, `960×427` @ `0.50×`)

Comparing [perf_results/baseline.json](perf_results/baseline.json) → [perf_results/after_raymarch_v3.json](perf_results/after_raymarch_v3.json):

| Scenario | Baseline GPU | Optimized GPU (`v3`) | GPU Change | FPS (Base → `v3`) |
| --- | ---: | ---: | ---: | ---: |
| `01_surface_cold_stream` | 401.75 ms | **258.81 ms** | **-35.6%** | 2.5 → **3.8** |
| `02_surface_cached_steady` | 135.11 ms | **112.02 ms** | **-17.1%** | 7.3 → **8.7** |
| `03_surface_fast_flight` | 112.76 ms | **95.51 ms** | **-15.3%** | 8.6 → **10.1** |
| `04_ant_scale_grit` | 41.45 ms | **16.19 ms** | **-61.0%** | 22.9 → **54.4** |
| `05_narrow_fov_35deg` | 297.66 ms | **132.08 ms** | **-55.6%** | 3.3 → **7.4** |
| `06_solar_system_orbit` | 4.99 ms | **1.32 ms** | **-73.6%** | 162.4 → **403.0** |

---

## Testing

All Rust unit tests—including strict `naga` WGSL parsing & validation across all production and debug shaders—run natively without a browser:

```powershell
# Production (debug-stripped) test suite (13 tests)
cargo test

# Full debug + profiler + debug-shader test suite (18 tests)
cargo test --features debug_vis
```
