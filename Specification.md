# Technical Specification: Multi-Scale SDF Solar System Engine (v0.3)

> **Related Specifications:**
> - [ProcGen_spec.md](ProcGen_spec.md) — Hierarchical procedural generation, scale-gated LOD refinement, realistic aesthetic rules, and baked PBR material taxonomy (inspired by [Natural_Objects_Nested_List_Cosmic_to_Ant.md](Natural_Objects_Nested_List_Cosmic_to_Ant.md)).
> - [debug_spec.md](debug_spec.md) — Zero-overhead debug view modes, overlays, and pixel probe telemetry.
> - [Test_spec.md](Test_spec.md) — Automated 3-pass headless performance, hardware resource, visual, and debug test suite.

---

## 1. Overview, Core Vision & Constraints

**SPACE** is a static web application built with **Rust (WebAssembly)** and **WebGPU** that renders realistic, procedurally generated star systems across **16+ orders of magnitude**—from millimeter-scale surface detail (~1 mm, ant scale) to full solar-system scale (~60 AU)—using sparse, cached Signed Distance Field (SDF) bricks and nested 2-level sparse toroidal clipmaps.

* **Target Platform:** Static web only (HTML/JS bootstrap + `.wasm` binary + `.wgsl` shaders), plus a native headless `wgpu` benchmark binary (`perf_bench`) for automated GPU testing. No backend server.
* **Tech Stack:** Rust (`wasm32-unknown-unknown`), `wasm-bindgen`, `wgpu` (WebGPU backend), WGSL shaders, minimal HTML/CSS UI.
* **Core Architectural Pillars (v0.3 Vision):**
  1. **True `≤ 1 Pixel / Sample` Sparse Clipmaps (Core Goal):** Every active baked brick targets **strictly `0.50 – 1.00` screen pixels per voxel sample** based on camera POV (`fov_deg`), viewport dimensions, and `resolution_scale`—achieved efficiently without `N³` VRAM blowup via **2-level sparse toroidal page tables (`64³` macro pages × `8³` sparse sub-pages = `512³` virtual bricks = `4096³` virtual voxels/level)**, **frustum-shifted clipmap origins**, and **lock-free GPU ray-guided demand streaming**.
  2. **Brick-Only World Access Inside Clipmaps:** Within the 54-level clipmap hierarchy, baked `8 × 8 × 8` bricks are the **sole source of geometry and material IDs** for all rays—primary viewing rays, shadows, ambient occlusion, specular reflections, and global illumination. Procedural generation runs **only during brick baking**, never as a per-pixel analytical raymarch fallback inside the clipmap volume. *(Exception: distant bodies viewed from space outside the active clipmap envelope use dedicated far-field/orbital tactics; see §2.3 and §5.4.)*
  3. **Baked Hard Material IDs + PBR Material LUT:** Every baked brick voxel stores both signed distance (`.r`) and a hard procedural `material_id` (`.g`). Because every inter-sample step is `≤ 1` pixel, nearest-texel `material_id` lookup feeds a rich per-body PBR material table (`base_color`, `metallic`, `specular`, `roughness`, `anisotropy & tangent`, `emissive`, `opacity`, `subsurface`) shared identically by viewing rays and every secondary light ray.
  4. **Scale-Gated Hierarchical ProcGen:** Procedural generation is strictly nested (Stars → Planets → Moons → Biomes → Sub-Biomes → Groves/Clusters → Objects → Sub-Structures) and gated by the brick's own voxel spacing `s(L)` via explicit Nyquist guards so each LOD level stays simple, fast to bake, alias-free on thin structures, and rich in realistic detail (detailed in [ProcGen_spec.md](ProcGen_spec.md)).
  5. **Realistic Visual Direction:** Physically grounded materials, natural geological/botanical proportions, atmospheric scattering, and multi-bounce clipmap lighting—never cartoony or plastic.
* **Explicit Non-Goals:**
  * No dynamic world editing or runtime CSG destruction (static deterministic procedural worlds).
  * No rasterized triangle meshes, depth buffers, UV-mapped image textures, or external physics engines (no marching cubes, no Jolt/Rapier).
  * No world/chunk disk persistence (only seed, camera position, orientation, player scale, and graphics settings are saved).

---

## 2. Scale Hierarchy & Coordinate System

### 2.1 Precision Strategy (CPU `f64` + GPU Floating Origin + 1 m Cell Split)

WGSL lacks native 64-bit floats, and 32-bit floats lose millimeter precision within a few kilometers of the origin.

* **CPU (Rust):** Stores all world positions (camera, stars, planets, moons) in `f64` meters (`[f64; 3]`).
* **GPU (WGSL):** Uses a **camera-relative floating origin**. Every frame, the CPU converts celestial body positions and clipmap grid origins into `f32` offsets relative to the camera.
* **Precision-Safe Noise Split:** For nearby bodies, the CPU splits planet-local camera coordinates into exact `i32` meter cells (`cam_cell_1m`) plus fractional meter offsets (`cam_frac_1m` in `[0, 1)`) so millimeter-scale terrain, pebbles, and bark detail remain completely jitter-free anywhere on a planet-sized sphere.

### 2.2 54-Level Scale Hierarchy & 2-Level Sparse Toroidal Page Tables

The engine defines **54 discrete LOD levels (`L = 0` to `53`)**, where each level doubles in world-space scale along all three axes (a `2×` power-of-two ladder is mathematically optimal for minimizing total sample redundancy per octave):

* **Brick Resolution:** Fixed `8 × 8 × 8` voxel samples per brick (using seam-free `i / 7.0` boundary texels, so inter-sample spacing is `(8/7) × s(L)`).
* **Virtual Clipmap Span (`512³` bricks = `4096³` voxels per level) via 2-Level Sparse Page Table:**
  * **L1 Macro Page Grid (Resident):** `64 × 64 × 64` toroidal `u32` page slots per level (`54` levels = `54.0 MB` total VRAM, well below WebGPU's `128 MB` single-buffer limit). Each macro page spans `8 × 8 × 8` bricks (`64 × 64 × 64` voxels).
    * L1 page states: `UNINIT (0)`, `EMPTY (1)` (skips `64` voxels in one macro-DDA step!), `SOLID (2)`, `SURFACE_UNALLOC (3)`, or `SUB_OFFSET (4) + sub_page_idx`.
  * **L2 Sparse Sub-Page Pool (On-Demand):** Pool of `32,768` sub-pages (`64.0 MB` total VRAM), each holding `8 × 8 × 8 = 512` brick pointer `u32`s. Sub-pages are allocated **only** for macro pages that cross a surface and are touched by rays (or coarse proactive anchor pages)—a **`>100×` VRAM reduction** versus a dense `512³` grid (`~27.6 GB`).
    * L2 cell states: `UNINIT (0)`, `EMPTY (1)` (skips `8` voxels in one brick-DDA step), `SOLID (2)`, `BRICK_OFFSET (3) + brick_idx`, or `UNBAKED_FLAG (0x8000_0000 | body_tag)`.
* **Frustum-Shifted Clipmap Origins:**
  * Instead of wasting half of every clipmap box behind the camera, each level's toroidal grid center is shifted forward along `cam_fwd` by `+14` macro pages (`+112` bricks = `+896` voxels), snapped to integer macro-page coordinates with a `2.5`-page hysteresis deadzone (zero thrashing on small look rotations):
    * **Forward reach:** `32 + 14 = 46` macro pages = **`368` bricks = `2,944` voxels** (`2,944 × s(L)`).
    * **Lateral reach:** `±32` macro pages = **`±256` bricks = `±2,048` voxels** (covers full `75°` horizontal FOV even at the handover distance!).
    * **Backward surround:** `32 - 14 = 18` macro pages = **`144` bricks = `1,152` voxels** (keeps close surround warm for shadows, reflections, GI, and fast camera spins).
* **Voxel Spacing at Level `L`:** `s(L) = 0.001 × 2^L` meters (`brick_size = 8 × s(L)`, `page_size = 64 × s(L)`).
  * `L = 0`: `1 mm` voxel spacing (`8 mm` brick, `6.4 cm` macro page) — ant-scale sand grains, twigs, grit.
  * `L = 4`: `1.6 cm` voxel spacing (`12.8 cm` brick, `1.02 m` macro page) — pebbles, mushrooms, bark furrows, leaf edges.
  * `L = 8`: `25.6 cm` voxel spacing (`2.05 m` brick, `16.4 m` macro page) — branches, boulders, porous foliage lobes.
  * `L = 10`: `~1.02 m` voxel spacing (`~8.2 m` brick, `~65.5 m` macro page) — tree trunks, canopy envelopes, cliff ledges.
  * `L = 16`: `~65.5 m` voxel spacing (`~524 m` brick, `~4.2 km` macro page) — canyons, dunes, valleys, coastlines.
  * `L = 23`: `~8.4 km` voxel spacing — mountain ranges, continental basins, planetary curvature.
  * `L = 53`: `~9.0 × 10^12 m` (~60 AU) voxel spacing — solar-system domain.

### 2.3 All-Level Active Clipmaps, Hybrid Ray-Guided Streaming & Brick-Only Traversal Policy

All **54 L1 macro page grids** (`L = 0` to `53`) remain resident in VRAM simultaneously, while L2 sub-pages and `8 × 8 × 8` bricks stay strictly bounded via lock-free GPU free-list stacks. Up to **`24` active levels** can run concurrently so an ant-scale camera (`L00`) still reaches the planetary horizon (`L18+`) completely inside clipmaps.

* **Occupancy Bitmask:** A **`u64` bitmask** (`vec2<u32>` in WGSL, expandable to 128-bit for galactic scale) marks which levels currently contain active geometry. Traversal skips unset bits in $O(1)$ using `countTrailingZeros`.
* **Hybrid Proactive-Coarse + Ray-Guided Fine Streaming (Solves Perspective/Grazing Brick Explosion):**
  * A naive proactive frustum fill of a `512³` virtual grid would allocate hundreds of thousands of occluded and grazing-angle horizon bricks. Instead:
  * **Coarse Proactive Anchor:** The coarsest active levels proactively classify and bake surface bricks immediately on startup/scroll so **every visible surface has a solid baked coarse brick on Frame 0** (zero holes on teleport or 180° spin).
  * **Lock-Free GPU Ray-Guided Demand (`fs_main` → Compute):** When any primary ray encounters a `PAGE_SURFACE_UNALLOC` macro page or `CELL_UNBAKED` brick cell at its exact pixel-matched level `k`, it writes a deduplicated request into a compact `737 KB` GPU demand buffer and **immediately renders from the next coarser already-baked brick (`k + 1`, `k + 2`, …)** for that frame.
  * On the very next compute pass, the GPU allocates ONLY the visible, unoccluded sub-pages and bakes ONLY the exact bricks rays actually hit—achieving **automatic 100% occlusion culling and grazing-horizon conservation** (typically `~250k–650k` resident bricks across full `1920×1080 @ 1.0×` scenes inside the `786,432`-brick atlas, with automatic GPU off-frustum & over-detailed sub-page eviction preventing saturation during infinite rotation or flight).
* **Brick-Only Inside Clipmaps (No Analytical Raymarch Fallback):**
  * Inside active clipmap coverage, rays **only** access world geometry and material IDs through the 2-level sparse clipmap and baked `8 × 8 × 8` brick atlas.
  * Eliminating analytical per-pixel SDF evaluation inside the clipmap volume decouples procedural complexity from raymarch runtime: procedural generation can become arbitrarily rich while the raymarcher remains uniformly fast once bricks are baked.
  * **Space / Beyond-54-LOD Exception:** Viewing distant stars, planets, moons, ring systems, and orbital atmospheres from space—outside the active clipmap envelope—is the sole exception. Dedicated far-field/orbital rendering tactics handle this domain and remain an open area for future refinement.

### 2.4 Quality, FOV (POV) & Exact True `≤ 1 Pixel / Sample` Distance Formula

Graphics and framing settings are `resolution_scale` (`0.25` to `1.0`) and `fov_deg` (horizontal FOV / POV, `30°` to `120°`, default `75°`).

* Canvas backing buffer size is `floor(viewport_width * resolution_scale) × floor(viewport_height * resolution_scale)`.
* **Exact Pixel-Angle & Texel-Spacing Coupling:**
  * `pixel_angle = 2 * tan(horizontal_fov / 2) / floor(viewport_width * resolution_scale)`
  * Because an `8 × 8 × 8` seam-free brick has `7` intervals across `8 × s(L)`, the actual inter-sample distance is `step_7(L) = (8 / 7) × s(L)`.
  * To guarantee **`step_7(L) ≤ 1.00` screen pixel** at every distance `t` without ever wasting a finer LOD than needed:
    * `target_s(t) = max(0.001, t * pixel_angle * 0.875)` *(where `0.875 = 7/8` accounts for `step_7`)*
    * `desired_l(t) = clamp(floor(log2(target_s(t) * 1000.0)), 0, 53)`
  * **Exact Pixel-Size Invariant:** Because `floor` rounds down within a `2×` ladder, every single baked texel step in `desired_l(t)` spans **`0.50` to `1.00` screen pixels**—never larger than `1.0` pixel, never finer than `0.5` pixel!
  * **Handover & Reach Verification:** Level `L` hands off seamlessly to `L + 1` at `t_handover(L) = 2 × s(L) / (0.875 × pixel_angle)`:
    * At `1280×720 @ 0.5×, 75° FOV`: `t_handover = 953 × s(L) << 2,944 × s(L)`.
    * At `1920×1080 @ 1.0×, 75° FOV`: `t_handover = 2,860 × s(L) < 2,944 × s(L)` (covering the full horizontal FOV!).
    * When a low resolution scale (e.g. `0.25×`) or wide FOV is selected, `target_s(d_near)` rises proportionally and unused fine clipmap levels are **automatically deactivated and reclaimed**—never baked.
* **Sub-Pixel Handoff:** Celestial bodies whose angular diameter (`2 * radius / d`) falls below `~0.75 * pixel_angle` exit primary raymarching and render via the HDR sub-pixel dot pass.

---

## 3. Procedural World & Baked Material Architecture

### 3.1 Hierarchical Solar System & Separate Body Buffers

Generated deterministically from a single `u64` universe seed (streaming infinite neighboring star sectors on demand), with **stars**, **planets**, and **moons** stored in separate GPU buffers:

* **Stars Buffer:** Position (`f64` CPU / camera-relative `f32` GPU), radius, luminosity, temperature, and spectral color.
* **Planets Buffer:** Parent star ID, orbital offset, radius, climate parameters (archetype, ocean/ice/dune fractions, wetness, habitability, flora density, cloud cover, crater density, volcanism, atmospheric density/height), deterministic palette, ring system parameters (`inner_r`, `outer_r`, `density`, `axis`, `tint_warmth`), and `max_terrain_height`.
* **Moons Buffer:** Same per-body layout with parent planet ID, inheriting tidal heating, insolation, and orbital constraints from its parent planet.

### 3.2 Brick-Baked SDF + Scale-Gated Nested ProcGen

The procedural SDF serves as the **world recipe** evaluated in the brick-baking compute shader (`bake_brick.wgsl`) and on CPU (`f64`) for simple camera collision—**not** as a per-pixel raymarching fallback inside clipmaps.

* **Scale-Gated Evaluation (`s(L)` + Nyquist Guards):** Every procedural layer (macro tectonics, craters, canyons, dunes, biomes, groves, coarse tree canopy envelopes, trunks/limbs, porous foliage, boulders, bark, pebbles, ripples, sand grains) is explicitly gated by the brick's voxel spacing `s(L)` via `nyquist_weight(feature_width, s(L))`.
* **Why Both Clipmaps AND Scale-Gated Baking Are Essential:**
  1. **Bounded Bake Cost:** A `4 m` brick never wastes compute evaluating centimeter twigs or millimeter grains; only the small shell of fine bricks right near the camera evaluates fine child layers.
  2. **Nyquist Anti-Aliasing for Thin 3D Structures:** Features narrower than `~1.35–2.4 × s(L)` (twigs, leaves, grass blades) alias badly if baked into coarse bricks. Coarse bricks bake **parent aggregate envelopes** (e.g., tree canopy blobs, continuous undulating turf); finer bricks progressively refine and carve child geometry (trunks, limbs, porous leaf clusters, individual twigs/blades) deterministically from the same parent seed.
* Full hierarchical inheritance rules, nested grouped randomness, LOD refinement tiers, and realism standards are specified in **[ProcGen_spec.md](ProcGen_spec.md)**.

### 3.3 Baked Hard Material IDs & Unified PBR Surface Table

During brick baking (`bake_brick.wgsl`), every `8 × 8 × 8` voxel sample computes both:
* **Channel `.r` (`snorm8`):** Normalized signed distance (`d / (BRICK_NORM_RANGE_FACTOR * s(L))`), read with **hardware trilinear filtering** for smooth raymarching and normals.
* **Channel `.g` (`snorm8`):** Hard integer `material_id` (`0..127`, quantized as `mat_id / 127.0`), read with **lossless nearest-texel `textureLoad`** (no blending between discrete material IDs; `.b` and `.a` are intentionally left unused for now).

Every body uploads a per-body table of **`MaterialPbr`** entries (64 slots per body, expandable up to 128 without changing the brick format):

| Field | Packing | Meaning |
| --- | --- | --- |
| `base_color_metallic` | `vec4<f32>` | Linear RGB albedo (`rgb`) + metallic factor (`w`) |
| `rough_spec_opac_aniso` | `vec4<f32>` | Roughness (`x`), dielectric specular (`y`), shadow/optical opacity (`z`), anisotropy (`w`) |
| `emissive_col_str` | `vec4<f32>` | Linear emissive RGB (`rgb`) + HDR strength (`w`, e.g., magma) |
| `sss_col_str` | `vec4<f32>` | Subsurface scatter tint (`rgb`) + strength (`w`, e.g., foliage, snow, ice) |
| `tangent_water_flags` | `vec4<f32>` | Procedural anisotropic tangent mode (`x`), water flag (`y`), foliage velvet sheen (`z`), micro-detail gain (`w`) |

**Universal Ray Material Access:** Primary rays, secondary shadow rays (using baked `opacity` for partial transmittance through canopies), specular reflection rays, and 1-bounce GI rays all read the exact same baked `.g` `material_id` and look up `MaterialPbr` directly—zero procedural material re-evaluation during raymarching.

---

## 4. GPU Memory & 2-Level Sparse Clipmap Architecture (WebGPU)

| Resource | WebGPU Type | Contents & Layout |
| --- | --- | --- |
| **Uniforms** | `Buffer` (Uniform) | Camera basis, `player_scale`, `pixel_angle`, `resolution_scale`, `time_sec`, body counts, `occupancy_bitmask` (`vec2<u32>`). |
| **Stars / Planets / Moons Buffers** | `Buffer` (Storage) | Separate camera-relative `StarGpu` and `BodyGpu` storage buffers (including `cam_cell_1m`/`cam_frac_1m`, climate, palette, and ring parameters). |
| **Material LUT Buffer** | `Buffer` (Storage) | Per-body `MaterialPbr` array (`MATERIALS_PER_BODY` slots per planet and moon), indexed by baked brick `material_id`. |
| **L1 Macro Page Grids** | `Buffer` (Storage) | `54` nested frustum-shifted `64 × 64 × 64` toroidal `u32` macro-page grids (`54.0 MB` total). Each page spans `8 × 8 × 8` bricks (`64³` voxels). States: `UNINIT (0)`, `EMPTY (1)`, `SOLID (2)`, `SURFACE_UNALLOC (3)`, `SUB_OFFSET (4) + sub_idx`. |
| **L2 Sparse Sub-Page Pool** | `Buffer` (Storage) | `32,768` sparse `8 × 8 × 8` brick-pointer sub-pages (`64.0 MB` total) + `sub_page_meta` (`128 KB`) + lock-free `sub_page_free_stack` (`128 KB`). States: `UNINIT (0)`, `EMPTY (1)`, `SOLID (2)`, `BRICK_OFFSET (3) + brick_idx`, `UNBAKED_FLAG (0x8000_0000 | body_tag)`. |
| **Ray-Demand Feedback Buffer** | `Buffer` (Storage `read_write`) | Compact `737 KB` lock-free GPU request buffer (`page_req_dedup` + `4,096` page requests + `brick_req_dedup` + `32,768` brick requests) written by `fs_main` and consumed/cleared every frame by compute. |
| **3D Brick Atlas** | `Texture3d` (`rgba8snorm`) | Sparsely allocated pool of `8 × 8 × 8` bricks (`512 × 512 × 1536` texels = `786,432` bricks, `1.5 GB` VRAM, total runtime VRAM `~2.0 GB`), written directly via `textureStore` with lock-free `brick_free_stack`. `.r` = normalized SDF (trilinear), `.g` = hard `material_id` (nearest `textureLoad`), `.b/.a` unused. |
| **Quarter-Res Depth Pre-Pass** | `Texture2d` (`r32float`) | Conservative 1/4-res cone-marched starting distance (`t_safe`) to accelerate primary ray entry. |
| **Linear HDR Target** | `Texture2d` (`rgba16float`) | Offscreen HDR lighting target feeding sub-pixel dots, separable bloom, and ACES filmic tonemapping. |

### Brick Streaming & Generation Pass (100% GPU-Driven Compute Pipeline)

Each frame:
1. **CPU Active-Level & Frustum-Shift Update:** CPU selects up to `24` active levels matching `pixel_angle` (automatically deactivating unused fine levels at low resolution/wide FOV), shifts toroidal macro-page origins forward by `+14` macro pages along `cam_fwd` (with a `2.5`-page hysteresis deadzone), and emits 64-bit toroidal slice reclaim masks only when a level scrolls by a full `64`-voxel macro page.
2. **Two-Stage Reclamation & Off-Frustum Eviction (`reclaim_pages` → `evict_offscreen_sub_pages` → `reclaim_sub_pages_indirect`):** Resets scrolled-out L1 page slots and—whenever free bricks drop below `229,376` (`~29%`) or free sub-pages below `6,144`—evicts off-frustum and overly-fine (`ideal_s > 2.5 × s(L)`) L2 sub-pages back to `SURFACE_UNALLOC`, then clears all `512` brick slots of each reclaimed sub-page in parallel while returning freed bricks to `brick_free_stack`.
3. **L1 Macro-Page Classification (`classify_pages`):** Classifies newly scrolled-in `UNINIT` macro pages into `EMPTY`, `SOLID`, or `SURFACE_UNALLOC` (and queues coarse anchor pages + the immediate camera core bubble for proactive allocation so Frame 0 has zero holes).
4. **Demand-Driven L2 Sub-Page Allocation & Classification (`alloc_demand_pages` → `classify_sub_pages_indirect`):** Allocates sub-pages (up to `4,096`/frame) for ray-requested and proactive macro pages and classifies their `8 × 8 × 8` brick cells into `EMPTY`, `SOLID`, or `UNBAKED` (proactive coarse anchor sub-pages immediately allocate bricks in the same frame).
5. **Demand-Driven Brick Allocation & Baking (`alloc_demand_bricks` → `bake_bricks_indirect`):** Pops brick atlas slots for ray-requested `UNBAKED` cells (up to `32,768` bricks/frame) and evaluates the **scale-gated** procedural SDF + material classifier directly into the `rgba8snorm` 3D brick atlas via `textureStore`.

---

## 5. Rendering & Unified Clipmap Lighting Pipeline

### 5.1 Quarter-Res Depth Pre-Pass (`fs_prepass`)
Runs at 1/4 width × 1/4 height (`1/16` pixel count) using conservative overlapping cones through the 2-level sparse clipmap (`L1` macro-DDA + `L2` brick-DDA + bricks), writing a mathematically safe minimum starting distance `t_safe` (or verified clear-sky sentinel) so full-resolution primary rays skip empty foreground air immediately while still starting safely in front of surfaces to emit fine-level demand requests.

### 5.2 Primary Ray-March Pass (`fs_main`)
Fullscreen triangle pass (`3` vertices, no vertex buffer, no depth buffer) writing linear HDR radiance:

1. **Occupancy & Exact `≤ 1 px/sample` Level Selection:** Compute `target_s = max(0.001, t * pixel_angle * 0.875)` and jump via `occupancy_bitmask` (`countTrailingZeros`) directly to the finest active level `k >= floor(log2(target_s * 1000))`.
2. **2-Level Sparse Toroidal Lookup:**
   * `PAGE_EMPTY`: Fast L1 macro-DDA skipping `64` voxels (`8` bricks) per step.
   * `PAGE_SURFACE_UNALLOC` / `PAGE_UNINIT`: Emit a deduplicated L1 Page Demand Request and promote transparently to `k + 1` (coarser baked brick).
   * `CELL_EMPTY`: Fast L2 brick-DDA skipping `8` voxels (`1` brick) per step.
   * `CELL_SURFACE_UNBAKED` / `CELL_UNINIT`: Emit a deduplicated L2 Brick Demand Request and promote transparently to `k + 1`.
   * `BRICK`: Inner-brick mini-march using hardware trilinear `.r` lookups until `d < brick_eps(k)`.
   * `SOLID` / `PAGE_SOLID`: Resolve cleanly via coarser boundary without flat cube-face snapping or analytical fallback.
3. **Surface Readout:** Compute smooth 4-tap tetrahedron normal purely from baked brick `.r` (promoting boundary taps to `k + 1` if a neighbor brick is unbaked), and fetch the hard baked `material_id` from `.g` (`textureLoad`) → `MaterialPbr` LUT.

### 5.3 Unified Clipmap Lighting (All Rays Share 2-Level Clipmaps + DDA + Baked Material IDs)
Every lighting feature traverses the exact same 54-level 2-level sparse clipmap, macro/brick empty-cell DDA, brick `.r` distances, and baked `.g` `material_id` → `MaterialPbr` table:

* **Direct PBR Star Lighting:** Dominant star(s) with energy-conserving diffuse, anisotropic GGX microfacet specular (using procedural vertical/horizontal tangent frames), and wrap + backlit subsurface scattering (`sss_col_str`).
* **Soft / Hard Shadows (`trace_shadow`):** Pure-clipmap marching toward dominant stars through L1/L2 empty-cell DDA + inner-brick `.r` distance (promoting to coarser baked bricks on unbaked fine cells—zero analytical SDF fallback!) and reading baked `.g` `opacity` so semi-transparent materials (like porous canopies) cast dappled shadows while opaque rock/trunks cast crisp shadows. Also includes analytical eclipse checks (other planets/moons) and planetary ring shadow transmittance.
* **Ambient Occlusion (`compute_sdf_ao`):** Pure-clipmap normal-offset taps sampling brick `.r` across active levels (promoting to `k + 1` if needed) for crisp contact grounding without brick-edge seams.
* **Specular Reflections (`trace_clipmap_secondary`):** Launched for reflective surfaces (water, wet beaches, glacial ice, metals, low roughness) through L1/L2 clipmap DDA + bricks; on hit, reads the hit brick's baked `.g` `material_id` to shade reflected albedo & emissive light (or falls back to analytical sky dome on escape).
* **1-Bounce Global Illumination (`trace_clipmap_secondary`, fast mode):** Coarse clipmap bounce ray sampling neighboring baked brick `material_id`s to inject grounded diffuse color bleed (e.g., red sandstone canyon bounce, green forest bounce, orange magma glow) and sky-visibility occlusion.

### 5.4 Atmosphere, Space & Post-Processing
* **Rayleigh + Mie Atmosphere & Clouds:** Post-hit analytical atmospheric scattering (sky dome, aerial perspective, sunset terminator, orbital limb glow) paired with swirling orbital & sky-dome cloud decks and surface cloud shadows.
* **Space & Far-Field Layer (Outside Fine Clipmaps):** Planetary ring systems (Cassini/Encke gaps, ringlets, planet eclipse shadow, depth-ordered front/back compositing), convective solar photosphere with granulation & sunspots, Milky Way + multi-spectral starfield backdrop, and the **Sub-Pixel HDR Dot Pass** (emissive stars + reflected-light sub-pixel planets/moons).
* **HDR Bloom & Tonemapping (`subpixel.wgsl`):** Half-resolution separable HDR bloom + ACES filmic tonemapping to the sRGB swapchain.

---

## 6. Controls, Scale Mechanics & Simple Physics

### 6.1 Camera & Flight Controls (Planet Frame vs. Free Space)
* **Planet Orientation Frame:** Below `22%` of body radius (hysteresis exit at `28%`), `up` locks smoothly to `radial_up`. `WASD` flies along constant-altitude great-circle arcs, `Space`/`C` ascends/descends radially, pitch clamps to `[-89°, +89°]`, and `Q`/`E` roll is disabled.
* **Free Space Frame (6-DOF):** Above orbital transition, full 6-DOF flight with `Q`/`E` roll and camera-relative movement.
* **Dynamic Scale & Speed:** `Z`/`X` (or `-`/`=`) continuously shrinks/grows `player_scale` from `1 mm` to `10¹² m`. `Shift`/`Ctrl` doubles/halves `speed_multiplier` up to `10¹³×`, with mouse-wheel fine adjustment.

### 6.2 Simple CPU Physics
* Point/sphere (`r = 2.0 * player_scale`) evaluated against CPU `f64` SDF with 6-tap gradient push-out and inward velocity cancellation; `N` toggles noclip.

---

## 7. UI, Persistence & Module Layout

### 7.1 Minimal HUD & `localStorage` Persistence
* **Controls:** Resolution scale (`0.25×`–`1.0×`), FOV / POV (`30°`–`120°`), world seed + Regenerate, Planet/Space quick-jump buttons.
* **Readouts:** FPS, navigation frame (`Planet` / `Space`), altitude or closest-body distance, formatted `player_scale`, speed & multiplier, active clipmap levels, and brick atlas utilization %.
* **Persistence (`localStorage`):** Saves `seed`, `position`, `orientation`, `player_scale`, `resolution_scale`, and `fov_deg`.

### 7.2 Crate & Shader Layout
```text
src/
├── lib.rs              # WASM entrypoint, main loop, input, HUD, ?bench=1 hook
├── state.rs            # Camera, Planet/Space nav frame, scale/speed, localStorage
├── solar_system.rs     # Hierarchical star/planet/moon generator, f64 SDF & physics
├── clipmap.rs          # 54-level toroidal clipmap, LRU brick atlas, u64 bitmask
├── renderer.rs         # WebGPU/native pipelines, PBR material table, compute dispatch
├── debug.rs            # [debug_vis] Debug view modes, overlays, GPU probe structs
├── debug_ui.rs         # [debug_vis] Debug Drawer, stacked perf charts, 2D overlays
├── profiler.rs         # [debug_vis] CPU/GPU/VRAM/RAM telemetry & benchmark scenarios
├── bin/perf_bench.rs   # [native_bench] 3-pass headless Perf/Visual/Debug runner
└── shaders/
    ├── sdf.wgsl        # Shared hierarchical SDF, scale-gated layers & material classifier
    ├── bake_brick.wgsl # Compute shader: pointer scatter & 8x8x8 (.r SDF + .g mat_id) bake
    ├── raymarch.wgsl   # Depth pre-pass, fullscreen raymarch, unified clipmap lighting, rings/clouds
    ├── subpixel.wgsl   # Sub-pixel HDR dot pass, half-res bloom, ACES composite
    ├── raymarch_debug.wgsl # [debug_vis] Diagnostic view modes, 3D overlays, click-to-probe
    └── subpixel_debug.wgsl # [debug_vis] Debug sub-pixel & composite overrides
```
