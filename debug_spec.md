# Technical Specification: Debug Visualization System (v0.2 Addendum)

## 1. Architecture & Zero-Overhead Integration

All debug visualizations are driven by a single uniform buffer (`DebugConfig`) and an optional 1-pixel readback storage buffer (`DebugProbeOut`).

* **Runtime Switching:** Full-screen view modes are mutually exclusive (`mode: u32`, currently `0..26`); overlays are composable (`overlay_flags: u32` bitmask) and can layer over any view mode, including `Final Lit`.
* **Performance Safety:** Overlay branches check `debug.overlay_flags != 0u` before doing extra math. When `mode == 0` and `overlay_flags == 0`, the fragment shader executes only the production path.
* **No Separate Geometry Pass:** All 3D overlays (wireframes, level bounds, slice planes, collision spheres) are evaluated procedurally inside the existing fullscreen ray-marcher—keeping the engine strictly depth-buffer-free and triangle-free.
* **Instrumentation Scope:** Performance view modes and the click probe run the debug raymarch pipeline. Their counters explain work in that diagnostic shader, but are not exact timings and can differ from the production pipeline. Use production-pass GPU timestamps and controlled benchmark variants for timing comparisons.

---

## 2. Full-Screen View Modes (Mutually Exclusive)

| ID | Category | Mode Name | What It Visualizes & Diagnoses |
| --- | --- | --- | --- |
| `0` | Default | **Final Lit** | Standard production output (lighting, shadows, HDR bloom). |
| `1` | LOD | **LOD Level Map** | Distinct color per active level `L` (`0..53`), plus fixed colors for Tier 2 analytical hits and Tier 3 sub-pixel dots. Verifies level nesting and transitions. |
| `2` | LOD | **Pixel-to-Voxel Ratio** | Diverging heatmap of `step_7(L) / (hit_dist * pixel_angle)` where `step_7(L) = (8/7) * s(L)`. Green = ideal (`0.50–1.00 px/sample`), blue = under-sampled (`> 1 px/sample`), red = over-sampled (`< 0.5 px/sample`). |
| `3` | LOD | **Render Tier Split** | Flat colors separating Tier 1 (Bricks), Tier 2 (Analytical Spheres), Tier 3 (Sub-Pixel Dots), and Miss/Vacuum. |
| `4` | Perf | **Primary Step Count** | Heatmap of ray-march iterations (`0` to `heatmap_max`). Spots grazing-angle stalls and poorly scaled step epsilons. |
| `5` | Perf | **Shadow Step Count** | Heatmap of secondary shadow-ray iterations toward the dominant star. |
| `6` | Perf | **Empty Cell DDA Skips** | Count of pointer-grid `EMPTY` skips per ray. Validates toroidal grid traversal efficiency. |
| `7` | Perf | **Bitmask Level Jumps** | Number of `u64` occupancy bitmask levels entered per ray. Verifies that empty levels are skipped in one jump. |
| `8` | Geometry | **Surface Normals** | World- or planet-local normals mapped `[-1, 1] -> [0, 1]`. Spots tetrahedron finite-difference artifacts or inverted gradients. |
| `9` | Geometry | **Brick-Local UVW** | Local `[0, 1]` sampling coordinates inside the hit `8×8×8` brick. Exposes trilinear border seams, atlas packing bugs, or toroidal wrap errors. |
| `10` | Geometry | **Brick vs. Exact SDF Error** | Re-evaluates the exact procedural SDF at the brick hit point and plots `abs(d_exact - d_brick)`. Catches `rgba8snorm` `.r` quantization limits, octave-clamping pops, and `f32` precision drift. |
| `11` | Geometry | **SDF Iso-Surface Slice** | Intersects rays with a movable 2D plane (aligned to camera or planet tangent) showing signed distance bands (`+` blue, `-` red, zero-crossing white contour) to inspect field linearity and interior `SOLID` culling. |
| `12` | Geometry | **Slope & Altitude Inputs** | Red = normalized altitude (`d_sphere / max_terrain_height`), Green = radial slope (`dot(N, up)`). Verifies procedural biome/color inputs. |
| `13` | Shading | **Albedo Only** | Unlit procedural surface color (verifies color continuity between Tier 1 bricks and Tier 2 analytical planets). |
| `14` | Shading | **Direct Light Only** | Diffuse/specular illumination on neutral white surface. |
| `15` | Shading | **Shadows Only** | Isolated soft-shadow visibility factor (`0.0` occluded to `1.0` lit). |
| `16` | Shading | **Ambient Occlusion Only** | Isolated short-range normal-tap SDF occlusion factor. |
| `17` | Shading | **HDR Luminance (False Color)** | Logarithmic false-color map of pre-tonemap linear radiance to tune star/planet sub-pixel brightness and bloom thresholds. |
| `18` | ProcGen | **ProcGen Macro Layers** | Visualizes continental shelves, mountain ridges, crater basins, and ocean depth bands from macro planetary generation. |
| `19` | ProcGen | **ProcGen Nested Biomes** | Distinct color per resolved nested biome (forest, boreal, savanna, desert dune, red canyon, tundra, glacial, volcanic, lunar, reef). |
| `20` | ProcGen | **ProcGen Climate & Clusters (RGB)** | Encodes local climate/moisture/grove-cluster fields in RGB to verify nested grouped randomness and habitat boundaries. |
| `21` | ProcGen | **ProcGen Prop Class IDs** | Distinct color per spawned prop/species class (broadleaf oak, conifer, acacia, cactus, nurse log, boulder, fern, mushroom, micro pebble). |
| `22` | ProcGen | **ProcGen Slope & Relief** | Highlights surface slope, stratification bands, and local micro-relief for geological realism tuning. |
| `23` | ProcGen | **ProcGen Active Layer LOD** | Shows which scale-gated procedural tier (`s(L)` band) is active per pixel to verify Nyquist cutoff and coarse→fine transitions. |
| `24` | Perf | **Primary Brick Samples** | Heatmap of primary-ray brick SDF lookups per pixel. |
| `25` | Perf | **Primary Full SDF Evaluations** | Heatmap of full procedural body-SDF calls made during primary traversal, including analytic hit refinement (expected to drop to zero inside clipmaps under the Brick-Only policy). |
| `26` | Perf | **Primary Terrain-Only SDF Evaluations** | Heatmap of cheaper terrain-only analytic calls during primary traversal. |

---

## 3. Composable Overlays (Bitmask Flags)

Multiple overlays can be enabled simultaneously on top of any view mode via `overlay_flags`:

* **`BIT 0` — Brick Grid Wireframe:** Highlights `8×8×8` brick boundaries on hit surfaces using thin screen-space-width lines derived from brick-local UVW edges.
* **`BIT 1` — Clipmap Level Boundaries:** Draws colored borders where rays cross from level `L` to `L+1`, making transition seams and `pixel_angle` coupling immediately visible.
* **`BIT 2` — Toroidal Wrap Seams:** Highlights the modulo wrap planes of active `64×64×64` macro-page pointer grids to catch stale-page bugs during fast flight.
* **`BIT 3` — Dirty / Recently Baked Bricks:** Tints bricks baked within the last `N` frames (e.g., bright cyan fading over 30 frames). Instantly exposes streaming thrashing or budget bottlenecks.
* **`BIT 4` — Precision Split Cell Grid:** Draws the CPU `f64` integer-cell boundaries used for planet-local noise coordinates to verify there are no discontinuities at cell borders.
* **`BIT 5` — Sub-Pixel Body Reticles:** 2D screen-space overlay drawing markers around Tier 3 stars, planets, and moons with their buffer ID, angular diameter (in arcsec / px), and computed apparent brightness.
* **`BIT 6` — CPU Collision & Gradient:** Renders the player's collision sphere (`r = 2 * player_scale`) offset slightly ahead or in third-person debug view, plus the `f64` SDF push-out normal vector when colliding.
* **`BIT 7` — Dominant Light Vector:** Screen-space indicator pointing toward the 1–2 active dominant stars selected for the current frame.
* **`BIT 8` — Octave Cutoff Contour:** Highlights surface regions where the highest active noise octave is currently in its smooth fade-out band (`wavelength ∈ [2·s(L), 4·s(L)]`).

---

## 4. Interactive Diagnostic & Override Controls

State toggles exposed in the debug drawer that alter engine behavior temporarily for inspection:

1. **Freeze Clipmap Streaming (`freeze_streaming`):** Halts brick baking, pointer-grid scrolling, and `u64` bitmask updates while keeping camera movement free. Lets you fly around frozen bricks to inspect frustum edges, culling shells, and LOD transitions from the side.
2. **Force Single LOD Level (`forced_level: i32`):** When `>= 0`, locks traversal to level `L` only (disabling all other bits) to inspect a single scale in isolation.
3. **Octave Clamping Controls:**
* `max_octave_override`: Manually cap the fBm loop count.
* `disable_octave_fade`: Toggle smooth octave fading off to A/B test LOD popping.


4. **Tier Isolation Toggles:** Independent checkboxes to disable Tier 1 (Bricks), Tier 2 (Analytical), or Tier 3 (Sub-Pixel Dots) to check seam handoffs at the `~0.5–1 px` threshold.
5. **Click-to-Probe Pixel Inspector:** Clicking anywhere on the canvas sets `probe_pixel = (x, y)` in `DebugConfig`. On that single pixel, the fragment shader writes full diagnostic telemetry to `DebugProbeOut`, which the CPU reads back asynchronously and displays in a floating tooltip:
* Hit tier (`Brick` / `Analytical` / `Sub-Pixel` / `Miss`) and body buffer ID (Star / Planet / Moon).
* Active level `L`, voxel spacing `s(L)`, brick atlas index, and local UVW.
* Primary steps, shadow steps, DDA skips, and bitmask jumps.
* Body bounding-sphere hits; primary brick, full SDF, and terrain-only SDF sample counts; normal-estimation brick/exact SDF samples; shadow rays and their brick/analytic samples; AO SDF taps; primary cost and whether the cost or iteration budget was reached.
* Exact `f64` world position, planet-local altitude, brick SDF value vs. exact SDF value, and number of noise octaves evaluated.

The added counts are workload diagnostics, not GPU duration measurements. They are collected by the debug shader for the selected pixel; for frame-wide timing, use timestamp queries, and for locating work across the image use the corresponding heatmaps.



---

## 5. HUD Telemetry & 2D Visualizers

Collapsible overlay panels rendered in lightweight HTML/Canvas2D:

* **54-Bit Occupancy Bitmask Strip:** A horizontal 54-cell bar (`L = 0` to `53`) color-coding each level as: *Empty (unset)*, *Populated (bit set)*, *Camera Inside*, or *Forced*. Clicking any cell toggles `forced_level`.
* **Brick Atlas & Streaming Monitor:**
* Live bar for allocated bricks / total pool capacity (e.g., `18,420 / 131,072`) and active L2 sub-pages (`sub_pages / 16,384`).
* Rolling sparkline of bricks baked per frame vs. frame cap, freed bricks per frame, and staging-buffer MB/s uploaded.


* **Scale & Precision Readout:**
* `player_scale` (auto-formatted `mm` / `m` / `km` / `AU`), `pixel_angle` (`arcsec/px`), `resolution_scale`, and active canvas dimensions.
* `f64` camera coordinates, nearest body ID & surface altitude, and current noise split-cell integer index.


* **3D Brick Atlas Slice Inspector (PiP):** Small 2D canvas scrubbing through Z-slices of the raw `rgba8snorm` 3D brick atlas (inspecting `.r` baked distance fields and `.g` baked hard `material_id`s, or one specific brick ID from the Click-to-Probe tool) to visually verify baked SDF & material classifications.
* **Planned Brick-Only & Material-ID Diagnostic Additions:** Future debug views aligned with [Specification.md](Specification.md) v0.2 and [ProcGen_spec.md](ProcGen_spec.md) include a **Baked Material ID** false-color mode (inspecting `.g` `material_id` directly), **Coarser-Brick Fallback** highlights (flagging `UNINIT` promotions to `L+1`), and isolated **Reflections / 1-Bounce GI** shading views.

---

## 6. WGSL Data Contract

```wgsl
struct DebugConfig {
    mode: u32,                // 0 = Final Lit, 1..26 = View Modes
    overlay_flags: u32,       // Bitmask (Bits 0..8)
    heatmap_max: f32,         // Upper bound for step/error/skip heatmaps
    slice_plane_dist: f32,    // Distance from camera for Mode 11 (Iso-Surface Slice)

    forced_level: i32,        // -1 = Auto, 0..53 = Force single level
    max_octave_override: i32, // -1 = Auto, >=0 = Cap fBm octaves
    tier_mask: u32,           // Bit 0: Bricks, Bit 1: Analytical, Bit 2: Sub-Pixel
    flags: u32,               // Bit 0: Freeze streaming, Bit 1: Disable octave fade

    probe_pixel: vec2<u32>,   // Screen coordinates for Click-to-Probe (u32::MAX if inactive)
    _pad: vec2<u32>,
};

struct DebugProbeOut {
    hit_tier: u32,            // 0 = Miss, 1 = Brick, 2 = Analytical, 3 = Sub-Pixel
    body_type_and_id: u32,    // Upper 2 bits: Star/Planet/Moon, lower 30 bits: index
    level: u32,
    brick_index: u32,

    primary_steps: u32,
    shadow_steps: u32,
    dda_skips: u32,
    bitmask_jumps: u32,

    hit_pos_cam_rel: vec3<f32>,
    sdf_brick: f32,

    normal: vec3<f32>,
    sdf_exact: f32,
    brick_uvw: vec3<f32>,
    octaves_evaluated: u32,

    body_bounds_hits: u32,
    primary_brick_samples: u32,
    primary_full_sdf_evals: u32,
    primary_terrain_sdf_evals: u32,
    normal_brick_samples: u32,
    normal_analytic_sdf_evals: u32,
    shadow_rays: u32,
    shadow_brick_samples: u32,
    shadow_analytic_sdf_evals: u32,
    ao_sdf_samples: u32,
    primary_cost: u32,
    exit_flags: u32,          // Bit 0: cost budget; Bit 1: outer iteration cap
};

```

* **Dirty-Brick Tracking (for Overlay Bit 3):** Maintain a lightweight `array<u32>` (`brick_bake_frame[MAX_BRICKS]`) in storage memory, writing `current_frame_index` whenever a brick is baked. The fragment shader computes `current_frame_index - brick_bake_frame[brick_idx]` to drive the fade tint.
* **Keybindings:** `~` toggles the debug HUD; `[` / `]` cycle view modes; `0` resets to `Final Lit`; `F` toggles `freeze_streaming`; `Alt + Click` triggers the pixel probe.

---
Yes—you can gate debug code at compile time on both the **Rust** side and the **WGSL** side, though WGSL itself has no `#ifdef` preprocessor.

### 1. Rust Side: Cargo Features

Define a feature flag in `Cargo.toml` so debug HUD, `DebugConfig` buffers, readbacks, and keybinds are stripped completely from release builds:

```toml
[features]
default = []
debug_vis = []

```

Then guard code with `#[cfg(feature = "debug_vis")]` and build with `cargo build --features debug_vis` (or `wasm-pack build -- --features debug_vis`).

### 2. WGSL Side: Three Ways to Strip Debug Shaders

Since WGSL doesn't support `#if`/`#ifdef`, pick one of these depending on whether you want a **compile-time strip** or **runtime pipeline swap**:

* **WGSL `override` constants (simplest built-in option):**
Declare a pipeline-overridable constant at the top of your shader:
```wgsl
override ENABLE_DEBUG: bool = false;

```


Pass `constants: &[("ENABLE_DEBUG", 0.0)]` for your normal pipeline (or `1.0` for the debug pipeline) when calling `create_render_pipeline`. Because it is fixed at pipeline creation, the shader compiler dead-code eliminates the `if (ENABLE_DEBUG)` blocks and drops the extra register pressure.
* **Rust shader composition (true zero-parse stripping):**
Only append or swap debug WGSL code in Rust when `cfg!(feature = "debug_vis")` is true—using `include_str!`, string concatenation, or a preprocessor like `naga_oil` if you want `#ifdef` syntax.
* **Separate entry points / files:**
Keep a lean `raymarch.wgsl` for production and only compile a separate `raymarch_debug.wgsl` (sharing `sdf.wgsl`) when the feature flag is enabled.

If you want to keep debug tools toggleable in shipping builds without hurting normal FPS, combine a **separate debug pipeline** (via `override ENABLE_DEBUG` or a second file) with a **Cargo feature** so you can still strip the whole debug system out for final builds.

