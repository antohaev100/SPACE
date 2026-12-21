# Headless Automated Performance, Visual & Debug Test Specification

This specification defines the deterministic headless test harness for the **Multi-Scale SDF Solar System Engine** (`wgpu` + WGSL + 54-level toroidal clipmap + `rgba8snorm` baked SDF/material bricks), aligned with [Specification.md](Specification.md), [ProcGen_spec.md](ProcGen_spec.md), and [debug_spec.md](debug_spec.md).

---

## 1. Execution Environment (Colab Vulkan & Local Headless `wgpu`)

Run the engine as a headless native Rust binary (`perf_bench`, compiled with `--features native_bench`) targeting Vulkan on Colab Linux GPUs (T4, L4, or A100) or DX12/Vulkan locally, alongside browser WebGPU `?bench=1` checks.

* **Runtime dependencies (Colab Linux):** `vulkan-tools`, `libvulkan1`, `mesa-vulkan-drivers` (Lavapipe fallback/reference), and NVIDIA Vulkan ICD.
* **Rendering backend:** `wgpu` initialized with `Backends::VULKAN` (or native high-performance adapter), offscreen `TextureFormat::Bgra8Unorm` / `Rgba8Unorm` post-tonemap target (`RENDER_ATTACHMENT | COPY_SRC`), quarter-res `R32Float` depth pre-pass, and `Rgba16Float` HDR intermediate (`raymarch.wgsl` → `subpixel.wgsl`).
* **Resolution:** `1280x720` (`0.50×`–`1.0×` scale) for fast regression sweeps and `1920x1080` at `1.00×` scale for full-resolution performance & visual realism verification (downscale contact-sheet tiles to `480x270` before export).
* **Hardware & Resource Fingerprint:** Every run logs GPU adapter name, backend/driver, `resolution_scale`, `fov_deg`, `gpu_timestamps_supported`, git commit SHA, and per-scenario **VRAM, host RAM, CPU utilization %, and GPU utilization %** (`nvidia-smi` / `/proc` telemetry).

**CLI Contract:**

```bash
./perf_bench \
  --scenarios all \
  --mode full \                      # perf-only | visual-only | debug | full
  --output ./run_artifacts \
  --golden ./golden_refs \
  --seed 4281974 \
  --width 1280 --height 720 --scale 0.50
```

*(Note: Keep `?bench=1` in the `-DebugVis` WASM build for end-to-end Chrome/Dawn WebGPU verification.)*

---

## 2. Deterministic Three-Pass Protocol

Never read textures back from the GPU during Pass 1 timing. Each scenario executes isolated, deterministic passes with a **fixed timestep** (`dt = 1.0 / 60.0`), fixed RNG seed, `debug.mode = 0` (production fast-path shaders), and no vsync/wall-clock drift.

| Pass | Tick Range | Readback? | Purpose |
| --- | --- | --- | --- |
| **1a. Warmup** | Scenario-specific (`2–75` ticks) | No | Pipeline compilation, shader caching, initial clipmap brick streaming. |
| **1b. Perf** | `50–300` ticks | Timestamp queries only | Record 9 CPU stages + 7 GPU `TIMESTAMP_QUERY` passes (`avg`, `p50`, `p95`, `p99`, `max`), brick bake/evict counts, and atlas utilization. |
| **2. Visual** | `0 – N` (re-seeded) | Yes (`COPY_SRC`) | Capture `8–12` scheduled lit keyframes + compute per-tick pixel deltas to catch black terrain, brick-edge pops, and temporal flicker. |
| **3. Debug** | Frozen key moments | Yes (`COPY_SRC`) | Render selected [debug_spec.md](debug_spec.md) modes/overlays back-to-back from identical frozen world/clipmap state (`TIMESTAMP_QUERY` disabled). |

---

## 3. Demo Test Scenarios

Organized into three axes covering `16+` orders of magnitude: **looking around in space**, **looking around on a planet at different heights**, and **moving straight on a planet at different speeds and heights** (`NavFrame::Planet` great-circle flight):

| ID | Category & Scenario | Altitude / Scale / Speed | Scripted Camera & Motion | Primary Stress Targets | Keyframe Triggers |
| --- | --- | --- | --- | --- | --- |
| `01_space_look` | **Space:** Look around | Deep space (`0.147 AU`), `10⁶ m` scale, `0 m/s` | Full `360°` yaw + `±45°` pitch sweep across starfield, star, planets, and moons. | Starfield backdrop, multi-body broadphase (no moon cutout), `SubpixelDotPass`, `BloomH/V`, corona. | Star centered, planet entering frame, moon grazing planet. |
| `02_planet_look_ant` | **Planet Look:** Ant-scale (`+5 cm`) | `+5 cm` above terrain, `4 mm` scale, `0 m/s` | `360°` slow yaw + gentle pitch sweep over micro-terrain and pebbles. | `cam_cell_1m` + `cam_frac_1m` precision split, `L00–L01` (`1 mm`) bricks, `evaluate_body_props`. | Pebble cluster, micro-ridge shadow, close horizon. |
| `03_planet_look_surface` | **Planet Look:** Surface (`+18 m`) | `+18 m` above terrain, `1 m` scale, `0 m/s` | `360°` yaw pan + look down (`-35°`) and horizon (`-5°`). | Steady-state `L08–L10` brick traversal, cross-brick 4-tap normals, SDF AO, soft shadows. | 4 cardinal yaw angles, shadow edge, horizon ridge. |
| `04_planet_look_high` | **Planet Look:** High altitude (`0.03 R`) | `0.03 * R` (~few km), `1 km` scale, `0 m/s` | `360°` yaw pan tilted `25°` downward toward planetary ridges/basins. | Coarse clipmap levels (`L14–L17`), shadow/AO `smoothstep` altitude fade, long-range rays. | Day-side ridges, valley shadow, distant horizon. |
| `05_planet_look_orbit` | **Planet Look:** Low orbit (`0.35 R`) | `0.35 * R`, `100 km` scale, `0 m/s` | Sweep across planet center, grazing limb, and deep space backdrop. | `Space`↔`Planet` transition (`22%/28% R`), analytical SDF limb, multi-body broadphase. | Planet center, grazing limb, dark side / terminator. |
| `06_planet_fly_low_slow` | **Planet Flight:** Low & slow | `+20 m` above surface, `1 m` scale, `4×` speed | Straight constant-altitude great-circle flight (`NavFrame::Planet` forward). | Fine `L08–L10` brick streaming, smooth toroidal scrolling, zero shading/LOD pops. | Start, mid-flight ridge crossing, end. |
| `07_planet_fly_low_fast` | **Planet Flight:** Low & fast | `+80 m` above surface, `2 m` scale, `32×` speed | High-speed great-circle skim across terrain toward horizon. | Aggressive `clipmap_scroll`, LRU eviction (`bricks_freed`), `p99` frame-time spikes. | Pre-wrap, toroidal wrap tick, post-wrap. |
| `08_planet_fly_high_fast` | **Planet Flight:** High & fast | `0.02 * R`, `200 m` scale, `256×` speed | Fast high-altitude great-circle cruise over continents and canyons. | Coarse-level (`L13–L16`) streaming throughput, horizon LOD transitions, coarser-brick fallback. | `0.02 R` canyon cruise, horizon sweep, wrap tick. |
| `09_space_to_ant_descent` | **Descent:** Space to Ant | `2.8 * R` → `+5 cm` (`4 mm` scale) | Exponential descent from deep space looking at planet down to `4 mm` ant-scale ground. | Full 54-level cascade (`L24` → `L00`), `Space`→`Planet` frame switch, scale & LOD streaming. | 12 frames (`4×3` grid) across space, orbit, ridges, ground, `4 mm` grit. |
| `10_interstellar_cruise` | **Interstellar:** Multi-Star Stream | Deep space sector cruise | Flies from home system into a neighboring streamed star sector. | Dynamic star/planet/moon streaming, sub-pixel handoff, Milky Way backdrop. | Departure, mid-cruise, arrival in neighbor system. |
| `11_planet_archetypes_swoop` | **Planets Swoop:** Multi-Archetype | Orbit → ant / cloud top | 4-segment swoop across AridDesert, Oceanic, Glacial, and GasGiant planets. | Archetype diversity, rings, clouds, atmospheric limb, biome transitions. | 12 frames (3 per archetype). |
| `12_moon_archetypes_swoop` | **Moons Swoop:** Rocky & Habitable | Orbit → ant | 2-segment swoop across cratered Rocky/Volcanic moon and Habitable moon. | Impact craters, maria, ejecta, moon lighting & eclipse shadows. | 12 frames (6 per moon). |
| `13_procgen_macro_orbital` | **ProcGen:** Macro & Worlds | `1.65 R` → `0.30 R` | Sunlit orbital inspection across Habitable, AridDesert, Oceanic, and GasGiant. | Continents, oceans, swirling clouds, planetary rings, gas giant belts. | 12 frames across 4 worlds. |
| `14_procgen_meso_biomes` | **ProcGen:** Meso & Biomes | `2.6 km` → `220 m` | Cross-biome cruise over Habitable and AridDesert landscapes. | Nested biome transitions, canyon stratification, lakes, valleys, dunes. | 8 frames across transitions. |
| `15_procgen_trees_rocks` | **ProcGen:** Trees, Branches & Rocks | `15.5 m` → `7.2 m` | Approaches & orbits a guaranteed spawned tree grove and rock scatter. | Hierarchical tree LOD refinement (blob → trunk/limbs → porous crown), bark, boulders, dappled shadows. | 8 frames around grove. |
| `16_procgen_micro_ground` | **ProcGen:** Micro Ground & Grit | `1.8 m` → `16 cm` | Macro descent onto surface moss, cobbles, pebbles, and sand/humus grit. | `L00–L04` ant-scale detail, micro-normals, AO grounding. | 8 frames during macro descent. |

**Planned Visual Realism Showcase Scenarios (ProcGen Iteration Suite):**
Additional targeted visual benchmarks (e.g., `17+`) may be added freely during realism development to isolate and visually inspect individual ecosystems: ringed gas giants & solar granulation, multi-species forest groves (oak/conifer/acacia/nurse logs), stratified desert canyons & dunes, turquoise coral coastlines & glacial crevasses, active volcanic magma/sulfur & cratered lunar plains, and ant-scale forest/desert macro surfaces.

---

## 4. Metrics & Output Schema

### Output Directory Layout

```text
run_artifacts/
├── report.json                  # Unified perf + visual + debug summary
└── <scenario_id>/
    ├── contact_sheet.png        # 4x3 grid of lit keyframes (with tick labels)
    ├── diff_heatmap.png         # Per-tile diff vs. golden reference
    ├── temporal_anomaly_NNN.png # Auto-dumped only if flicker spike occurs
    ├── debug_matrix.png         # Grid: rows = debug view/overlay, cols = moment
    └── debug_diff_heatmap.png   # Per-tile diff vs. golden debug_matrix
```

### Unified JSON Report (`report.json`)

```json
{
  "meta": {
    "commit": "653633e",
    "gpu": "Tesla T4 (Vulkan)",
    "driver": "550.90.07",
    "resolution": [1280, 720],
    "resolution_scale": 0.5,
    "seed": 4281974,
    "gpu_timestamps_supported": true,
    "debug_profile": "raymarch"
  },
  "scenarios": [
    {
      "id": "03_planet_look_surface",
      "status": "pass",
      "perf": {
        "avg_fps": 8.7,
        "gpu_total_ms": { "avg": 112.02, "p50": 111.4, "p95": 126.22, "p99": 128.9, "max": 131.0 },
        "gpu_passes_avg_ms": {
          "update_pointers": 0.005,
          "bake_bricks": 0.080,
          "prepass": 0.650,
          "raymarch": 18.420,
          "subpixel": 0.501,
          "bloom_h": 0.151,
          "bloom_v": 0.036,
          "composite": 0.057
        },
        "cpu_total_ms": { "avg": 1.24, "p50": 1.18, "p95": 1.62, "p99": 1.85, "max": 2.10 },
        "cpu_stages_avg_ms": {
          "physics": 0.007,
          "clipmap_classify": 0.006,
          "clipmap_scroll": 0.001,
          "clipmap_scan": 0.313,
          "clipmap_bitmask": 0.000,
          "pack_upload": 0.117,
          "encode_submit": 0.798
        },
        "resources": {
          "vram_used_mb": 265.0,
          "ram_rss_mb": 148.0,
          "cpu_util_pct": 14.2,
          "gpu_util_pct": 97.5
        },
        "bricks_baked_total": 1200,
        "bricks_freed_total": 0,
        "atlas_used_end": 3000,
        "active_levels_end": "L08-L10"
      },
      "visual": {
        "diff_mean": 0.008,
        "diff_max": 0.031,
        "nan_pixels": 0,
        "solid_color_frames": 0,
        "temporal_delta_max": 0.042,
        "flicker_spikes": 0,
        "contact_sheet": "03_planet_look_surface/contact_sheet.png",
        "diff_heatmap": "03_planet_look_surface/diff_heatmap.png"
      },
      "debug": {
        "status": "pass",
        "views_captured": ["mode_1_lod_level", "mode_4_primary_steps", "mode_8_normals", "mode_10_brick_error"],
        "moments_ticks": [10, 25, 45],
        "invalid_normal_ratio": 0.0,
        "brick_sdf_error_p95": 0.012,
        "primary_steps_p99": 184,
        "debug_pixel_diff_max": 0.004,
        "debug_matrix": "03_planet_look_surface/debug_matrix.png",
        "debug_diff_heatmap": "03_planet_look_surface/debug_diff_heatmap.png"
      }
    }
  ]
}
```

---

## 5. AI Loop Acceptance Gates

Enforce these automated gates before accepting an optimization:

1. **Zero-cost hard fails (reject immediately, skip VLM):**
   * `nan_pixels > 0` or `solid_color_frames > 0` (catches black-screen/TDR/terrain disappearance).
   * `flicker_spikes > 0` (consecutive frame delta exceeds scenario threshold without a scripted camera cut).
   * `gpu_total_ms.p99` regression `> 10%` on any scenario, even if `avg` or `p50` improved.
2. **Raymarch workload diagnostics:** Use the brick-sample, full-SDF, and terrain-only-SDF heatmaps plus click-to-probe counters to locate expensive work. These are counts from the debug shader, not timings; validate suspected bottlenecks with repeated production-path GPU timings.
3. **Perceptual diff escalation:**
   * `diff_mean < 0.02` and `diff_max < 0.05` (via FLIP or YIQ/SSIM): auto-pass visual check.
   * Above threshold: inspect `contact_sheet.png` (side-by-side with golden) + `diff_heatmap.png` to distinguish intentional quality improvements from regressions (missing bricks, horizon cutouts, seam cracks).
4. **Immutable baselines:** Golden reference PNGs live in a read-only directory (`golden_refs/`) outside automatic AI writes; only explicit milestone commits update them.

---

## 6. Pass 3: Debug Visuals Pass (`--mode debug`)

Runs completely separate from Pass 1 (`perf-only`) so debug shader branches (`raymarch_debug.wgsl`) never contaminate GPU timestamp metrics or lit-frame golden diffs.

* **Freeze-and-sweep capture:** Run the deterministic simulation once per scenario. At designated keyframe ticks, pause simulation and render each requested [debug_spec.md](debug_spec.md) view/overlay back-to-back from that identical camera/clipmap state.
* **No timing pollution:** Disable GPU timestamp logging during Pass 3.
* **Warmup parity:** Match Pass 1 warmup ticks before the first debug snapshot so clipmap occupancy and brick atlas contents are identical.

---

## 7. Debug View Catalog & Assertions (Mapped to `src/debug.rs`)

Instead of mesh/rasterizer diagnostics (`wireframe`, `depth_linear`, `shadow_cascades`, `overdraw`), Pass 3 uses the engine's native SDF + clipmap debug modes and overlays:

| Spec View ID | Engine Mapping (`src/debug.rs`) | Diagnostic Purpose | Automated Pixel Check (No VLM) |
| --- | --- | --- | --- |
| `mode_1_lod_level` | Mode `1`: LOD Level Map | 54-level clipmap selection & forced-level transitions | Palette check; flag unexpected gaps in active surface bands |
| `mode_2_pixel_ratio` | Mode `2`: Pixel-to-Voxel Ratio | Verifies `FOV + viewport + res_scale` → `pixel_angle` coupling | Flag excessive under-sampling (blue) on foreground terrain |
| `mode_3_tier_split` | Mode `3`: Render Tier Split | Brick vs. Analytical vs. Sub-Pixel handoff | Verify expected tier proportions per scenario altitude |
| `mode_4_primary_steps` | Mode `4`: Primary Step Count | Raymarch cost / DDA + analytical step budget (`cost < 560`) | Fail if `primary_steps_p99` exceeds scenario budget cap |
| `mode_6_dda_skips` | Mode `6`: Empty Cell DDA Skips | Inner `GPU_CELL_EMPTY` DDA traversal efficiency | Flag anomalous skip spikes in steady-state views |
| `mode_8_normals` | Mode `8`: Surface Normals | Cross-brick 4-tap normal continuity, brick-edge seams | Flag `NaN`, zero-length, or pure-black surface normals (`invalid_normal_ratio > 0.005`) |
| `mode_10_brick_error` | Mode `10`: Brick vs. Exact SDF Error | `rgba8snorm` `.r` quantization error & `i/7.0` texel alignment | Flag `brick_sdf_error_p95` exceeding `0.15 * s(L)` |
| `mode_13_albedo` | Mode `13`: Albedo Only | Baked `material_id` PBR albedo & palette continuity | Detect `NaN` or uninitialized black regions |
| `mode_15_shadows` | Mode `15`: Shadows Only | Unified clipmap shadow ray, baked opacity & ring/eclipse shadows | Verify no hard shadow pop or moon-shell cutout |
| `ovl_clipmap_grid` | Mode `0` + `OVL_BRICK_WIREFRAME \| OVL_LEVEL_BOUNDS \| OVL_TOROIDAL_SEAMS` | `64³ × 8³` 2-level sparse toroidal grid wraps, brick cell boundaries, level bounds | Verify grid continuity across frustum-shifted toroidal scroll ticks |
| `ovl_precision_split` | Mode `0` + `OVL_PRECISION_GRID` | `1 m` CPU/GPU integer cell split (`cam_cell_1m`) at ant-scale | Verify zero jitter/discontinuity at `L00–L01` (`4 mm`) |

---

## 8. Scenario-to-Debug Matrix

Each scenario captures `2–3` frozen moments across its priority views into `debug_matrix.png` (`rows = debug view`, `columns = moment`), stamped with `[view_id | tick | scale]`:

| Scenario ID | Frozen Moments (`2–3` cols) | Priority Debug Views (`rows`) | What to Catch |
| --- | --- | --- | --- |
| `01_space_look` | Star centered; moon grazing planet | `mode_3_tier_split`, `mode_15_shadows`, `mode_13_albedo` | Foreground moon shell cutout, sub-pixel handoff pops, bloom |
| `02_planet_look_ant` | Pebble cluster; micro-ridge | `ovl_precision_split`, `mode_8_normals`, `mode_10_brick_error`, `mode_13_albedo` | `f32` precision jitter, `evaluate_body_props` seams |
| `03_planet_look_surface` | Horizon ridge; shadow edge; nadir | `mode_8_normals`, `mode_10_brick_error`, `mode_15_shadows`, `mode_4_primary_steps` | Brick-edge normal seams, `rgba8snorm` `.r` quantization, grazing valley darkness |
| `04_planet_look_high` | Day-side ridges; distant horizon | `mode_1_lod_level`, `mode_4_primary_steps`, `mode_15_shadows` | Coarse LOD transitions, `smoothstep` shadow/AO fade |
| `05_planet_look_orbit` | Planet center; grazing limb; dark side | `mode_3_tier_split`, `mode_4_primary_steps`, `mode_8_normals` | Limb raymarch step exhaustion, analytical-to-clipmap handoff |
| `06_planet_fly_low_slow` | Start; ridge crossing; settled | `mode_1_lod_level`, `mode_8_normals`, `mode_10_brick_error` | Fine brick streaming stalls, normal/shading pops |
| `07_planet_fly_low_fast` | Pre-wrap; toroidal wrap; post-wrap | `ovl_clipmap_grid`, `mode_1_lod_level`, `mode_6_dda_skips`, `mode_3_tier_split` | Toroidal wrap seams, evicted-level holes, DDA stalls |
| `08_planet_fly_high_fast` | Canyon cruise; horizon; wrap tick | `ovl_clipmap_grid`, `mode_1_lod_level`, `mode_4_primary_steps` | High-speed coarse streaming gaps, horizon step cap |
| `09_space_to_ant_descent` | Space (`2.8 R`); mid-descent; ant (`5 cm`) | `mode_1_lod_level`, `mode_3_tier_split`, `mode_4_primary_steps`, `mode_8_normals` | Continuous multi-scale LOD cascade, `Space`→`Planet` switch, surface approach |

---

## 9. Change-to-Profile Routing (`--debug-views auto`)

Map changed repository paths to preset debug profiles so local/Colab runs stay fast, reserving `all` for milestone checks or Pass 2 visual failures:

| Changed Area | Profile | Views Included |
| --- | --- | --- |
| `src/clipmap.rs`, `src/state.rs`, `bake_brick.wgsl` | `clipmap` | `mode_1_lod_level`, `mode_2_pixel_ratio`, `mode_3_tier_split`, `ovl_clipmap_grid`, `mode_10_brick_error` |
| `src/shaders/raymarch.wgsl`, `src/shaders/raymarch_debug.wgsl`, `sdf.wgsl` | `raymarch` | `mode_4_primary_steps`, `mode_6_dda_skips`, `mode_8_normals`, `mode_15_shadows`, `mode_13_albedo`, `mode_24_brick_samples`, `mode_25_primary_full_sdf`, `mode_26_primary_terrain_sdf` |
| `src/shaders/subpixel.wgsl`, `src/renderer.rs` | `post` | `mode_3_tier_split`, `mode_17_hdr_luma` (Mode 17 HDR Luminance) |
| Milestone / visual diff failure | `all` | Full matrix across all affected scenarios |

### Debug Acceptance Gates

1. **Deterministic hard fails (no VLM):**
   * `invalid_normal_ratio > 0.005` in `mode_8_normals` (excluding sky pixels).
   * `brick_sdf_error_p95 > 0.15 * s(L)` in `mode_10_brick_error`.
   * `primary_steps_p99` exceeds configured scenario cap in `mode_4_primary_steps`.
2. **Structural diff escalation:** Compare discrete views (`mode_1_lod_level`, `mode_3_tier_split`, `ovl_clipmap_grid`) against read-only `golden_refs/<scenario_id>/debug_matrix.png`; on failure, inspect both `debug_matrix.png` and `contact_sheet.png` side-by-side.
3. **Immutable baselines:** Same rule as Pass 2—the AI loop cannot overwrite debug golden PNGs automatically.
