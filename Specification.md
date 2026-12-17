# Technical Specification: Multi-Scale SDF Solar System Engine (v0.1)

## 1. Overview & Constraints

A static web application built with **Rust (WebAssembly)** and **WebGPU** that renders a procedurally generated solar system from ant-scale (~1 mm) to solar-system scale (~60 AU) using sparse, cached Signed Distance Fields (SDFs) and nested geometry clipmaps.

* **Target Platform:** Static web only (HTML/JS bootstrap + `.wasm` binary + `.wgsl` shaders). No backend server.
* **Tech Stack:** Rust (`wasm32-unknown-unknown`), `wasm-bindgen`, `wgpu` (targeting WebGPU backend) or raw `web-sys` WebGPU bindings, WGSL shaders, minimal HTML/CSS UI.
* **Explicit Non-Goals for v0.1:**
* No world editing or dynamic SDF booleans.
* No depth buffer, no rasterized triangle meshes, no textures/normal maps, no post-processing.
* No world/chunk persistence (only seed, camera position, orientation, and player scale are saved).
* No external physics engine (no Jolt, no marching cubes).



---

## 2. Scale Hierarchy & Coordinate System

### 2.1 Precision Strategy (CPU `f64` + GPU Floating Origin)

WGSL does not support 64-bit floats, and 32-bit floats lose millimeter precision within a few kilometers of the origin.

* **CPU (Rust):** Stores all world positions (camera, star, planets, moons) in `f64` meters (`[f64; 3]`).
* **GPU (WGSL):** Uses a **camera-relative floating origin**. Every frame, the CPU converts celestial body positions and clipmap grid origins into `f32` offsets relative to the camera (or the nearest active clipmap grid snap point) before uploading uniforms.

### 2.2 54-Level Scale Hierarchy

The engine defines **54 discrete LOD levels (`L = 0` to `53`)**, where each level doubles in world-space size along all three axes:

* **Brick Resolution:** Fixed `8 × 8 × 8` distance samples per brick.
* **Voxel Spacing at Level `L`:** `s(L) = 0.001 × 2^L` meters.
* `L = 0`: `1 mm` voxel spacing (`8 mm` brick) — ant-scale detail.
* `L = 10`: `~1.02 m` voxel spacing — human-scale terrain.
* `L = 23`: `~8.4 km` voxel spacing — planetary curvature.
* `L = 53`: `~9.0 × 10^12 m` (~60 AU) voxel spacing — full solar system.



### 2.3 Sliding Window of Active Clipmaps (8–10 Levels)

Only **8 to 10 consecutive levels** (`L_base` through `L_base + N - 1`, default `N = 9`) are active in VRAM at any time, centered on the camera.

* **Base Level Selection:** Determined dynamically by the player's current scale (`player_scale`) and the **Resolution Scale** setting.
* **Infinite View Distance:** For geometry beyond `L_base + N - 1` (e.g., distant planets or the star when standing on a moon), the ray-marcher falls back seamlessly to evaluating the cheap analytical SDF of the celestial bodies directly, ensuring objects remain visible at any distance.

### 2.4 Resolution Scale & Coupled LOD

The **only** graphics setting is `resolution_scale` (e.g., `0.25` to `1.0`).

* Canvas backing buffer size is `floor(viewport_width * resolution_scale)` × `floor(viewport_height * resolution_scale)`.
* **Pixel-Matched LOD Coupling:** Each clipmap level is sized so one voxel projects to roughly 1–2 pixels at its transition boundary. When `resolution_scale` decreases, the base level shifts coarser:
* `lod_bias = log2(1.0 / resolution_scale)`
* `L_base = clamp(floor(log2(player_scale / 0.001) + lod_bias), 0, 54 - N)`


* Lowering resolution scale simultaneously reduces pixel count **and** shifts the active clipmap window upward, cutting both ray-marching and brick-generation compute cost while preserving full view distance.

---

## 3. Procedural Solar System & Multi-Scale SDF

### 3.1 Deterministic Solar System Layout

Generated from a single `u64` world seed on startup (static orbits for v0.1):

* **1 Star** at origin `(0, 0, 0)` (emissive sphere, radius ~`7 × 10^8 m`).
* **4–6 Planets** placed at spaced orbital radii (from ~`0.5 AU` to `30 AU`), with radii ranging from `2,000 km` to `50,000 km`, each assigned a seed, base color palette, and terrain amplitude.
* **Optional Moons** orbiting larger planets.

### 3.2 Unified Multi-Scale SDF Function

Shared conceptually between Rust (CPU physics) and WGSL (GPU brick baking + far fallback):

1. **Nearest-Body Selection:** For a given sample point, evaluate the analytical signed distance to the star and planets: `d_sphere = length(p - body.center) - body.radius`.
2. **Level-Clamped Procedural Terrain:** Only evaluate surface displacement when near a planet's bounding shell (`abs(d_sphere) < body.max_terrain_height`).
* Use 3D simplex or value noise summed across octaves whose frequencies scale by powers of 2 (from continental features down to millimeter grit).
* **Octave Clamping (Anti-Aliasing):** When baking clipmap level `L`, only sum noise octaves whose wavelength is at least `2 × s(L)`. Higher-frequency octaves are skipped automatically, keeping compute fast and preventing shimmering.


3. **Final Distance:** `d = d_sphere + displacement`.

### 3.3 Procedural Shading (No Textures)

When a ray hits a surface, color is computed procedurally in the fragment shader from:

* Hit planet's base palette.
* Altitude relative to `body.radius` (e.g., basins, plains, peaks).
* Surface slope (dot product of surface normal and radial up-vector).
* Simple directional sunlight from the star `(0, 0, 0)` plus minimal ambient fill.

---

## 4. GPU Memory & Clipmap Architecture (WebGPU)

| Resource | WebGPU Type | Contents & Layout |
| --- | --- | --- |
| **Uniforms** | `Buffer` (Uniform) | Camera basis, `player_scale`, active `L_base`, per-level grid origins (`f32` camera-relative), celestial body list (`f32` camera-relative). |
| **Clipmap Pointer Grids** | `Buffer` (Storage) or `N` × 3D `r32uint` Textures | `N` nested 3D grids (e.g., `32 × 32 × 32` brick slots per level). Each entry stores either `EMPTY`, `SOLID`, or a `u32` brick index into the atlas. Uses toroidal (modulo) indexing so moving the camera only invalidates thin boundary slices. |
| **3D Brick Atlas** | `Texture3d` (`r8snorm`) | Pool of sparsely allocated `8 × 8 × 8` bricks (e.g., `256 × 256 × 256` texels = 32,768 bricks, ~16 MB VRAM). Each texel stores signed distance normalized to `[-1, 1]`, representing `± half_brick_diagonal` (or `± 1.5 * s(L)`). |
| **Brick Allocator / Free List** | `Buffer` (Storage) | Tracks free brick slots in the atlas when cells scroll out of range or change level. |

> **WebGPU Implementation Note:** Standard WebGPU does not support `r8snorm` as a direct `texture_storage_3d` write target in compute shaders. Compute passes should write generated `8 × 8 × 8` brick bytes into a staging storage buffer and copy dirty bricks into the `r8snorm` 3D texture via `copy_buffer_to_texture` (preserving native hardware trilinear filtering during ray-marching).

### Brick Streaming & Generation Pass (Compute Shader)

Each frame on camera movement or scale change:

1. CPU determines which clipmap grid slices scrolled into view (or if `L_base` shifted).
2. Freed cells return their brick indices to the free list.
3. A compute shader evaluates the procedural SDF for newly exposed cells:
* First does a coarse corner/center check: if the cell is far outside (`d > threshold`) or deep inside (`d < -threshold`), mark pointer as `EMPTY` or `SOLID` without allocating a brick.
* Only cells crossing a surface allocate an `8 × 8 × 8` brick from the atlas and bake the `8^3` normalized distances.


4. Cap brick generations per frame (e.g., 64–256 bricks/frame) to prevent frame stalls during rapid flight or fast scaling.

---

## 5. Rendering Pipeline (Minimalist Ray-Marcher)

* **Single Pass:** One fullscreen triangle render pass (`3` vertices, no vertex buffer, **no depth buffer**).
* **Ray Traversal Loop:**
1. Start ray at camera origin `(0, 0, 0)` along pixel ray direction.
2. Determine the innermost active clipmap level `k` containing the current ray position.
3. Look up the cell in level `k`'s toroidal pointer grid:
* If `EMPTY`: advance ray cleanly across the empty cell boundary (DDA/box step) to skip empty space fast.
* If `SOLID`: terminate hit (or step back if spawned inside).
* If **Brick Allocated**: compute local UVW inside the 3D brick atlas and do a single hardware trilinear `textureSampleLevel`, advancing the ray by the unnormalized distance until `abs(d) < epsilon(k)`.


4. When the ray exits level `k`'s bounding box, increment `k` and continue in the next coarser clipmap level.
5. When the ray exits the outermost active clipmap (`L_base + N - 1`), switch to analytical ray-marching against the celestial body spheres (star + planets) up to infinity.


* **Normal Calculation:** On surface hit, estimate the normal via 4-tap tetrahedron finite differences on the active brick atlas (or analytical SDF if hit in far fallback).

---

## 6. Controls, Scale Mechanics & Simple Physics

### 6.1 Camera & Flight Controls

* **Look:** Pointer-lock mouse look (yaw/pitch) + optional `Q`/`E` roll.
* **Move:** `W`/`A`/`S`/`D` + `Space` (up) / `Shift` (down).
* **Scale-Aware Exponential Acceleration:**
* Base speed is proportional to `player_scale` (e.g., `base_speed = 5.0 * player_scale` m/s).
* Holding a movement key accelerates exponentially up to a high cap (or allow mouse-wheel speed multiplier) so the player can smoothly transition from walking across a pebble to crossing interplanetary space in seconds.


* **Shrink / Grow Controls:**
* Dedicated keys (e.g., `Z` / `X` or `-` / `=`) continuously multiply/divide `player_scale` (clamped between `0.001 m` ant-scale and `10^12 m` solar-system scale).
* Changing `player_scale` automatically adjusts movement speed, collision radius, and shifts the active 8–10 clipmap levels (`L_base`).



### 6.2 Simple CPU Physics

* No collision meshes or rigid bodies.
* **Point/Sphere vs. Procedural SDF:** Each frame on the CPU, evaluate the exact `f64` procedural SDF at the camera's position `p`:
* Let `r = 2.0 * player_scale` (player collision radius).
* If `sdf(p) < r`: compute the SDF gradient `n` (via 6-tap finite differences at step `0.1 * player_scale`), push `p` outward by `(r - sdf(p)) * n`, and cancel any velocity component pointing into the surface.


* Include a simple keybind (e.g., `N`) to toggle collision on/off (noclip) for debugging.

---

## 7. UI & State Persistence

### 7.1 Minimal HUD Overlay

* **Controls:**
* Resolution Scale slider (`0.25×` to `1.0×`).
* World Seed input + "Regenerate" button.
* "Reset to Planet Surface" / "Reset to Solar System View" quick-jump buttons.


* **Readouts:** FPS, current `player_scale` (formatted cleanly in mm / m / km / AU), active clipmap levels (`L_base` to `L_top`), and brick atlas utilization %.

### 7.2 Persistence (`localStorage`)

Auto-save (debounced) or manual save button storing a small JSON payload:

* `seed: u64`
* `position: [f64; 3]`
* `orientation: [f32; 4]` (quaternion)
* `player_scale: f64`
* `resolution_scale: f32`

---

## 8. Suggested Rust Crate Layout & Build Order

```text
src/
├── lib.rs          # WASM entry point, animation loop, JS/HTML bindings
├── state.rs        # Camera, input, exponential flight, shrink/grow, localStorage
├── solar_system.rs # Seeded star/planet generation + CPU f64 SDF & simple physics
├── clipmap.rs      # 54-level math, active 8-10 level sliding window, brick pool/allocator
├── renderer.rs     # WebGPU setup, staging buffers, compute dispatch, fullscreen pass
└── shaders/
    ├── sdf.wgsl        # Shared multi-scale procedural SDF + octave clamping
    ├── bake_brick.wgsl # Compute shader for 8x8x8 brick generation
    └── raymarch.wgsl   # Fullscreen triangle fragment shader

```

### Recommended Implementation Phases

1. **Phase 1 — Analytical Solar System:** Set up Rust-WASM + WebGPU fullscreen ray-marcher with `f64` floating-origin camera, exponential flight, shrink/grow, and analytical planet spheres (no bricks yet).
2. **Phase 2 — Single Clipmap Level:** Implement the `8 × 8 × 8` `r8snorm` brick atlas, staging buffer upload, toroidal pointer grid, and procedural noise SDF for 1 level around the camera.
3. **Phase 3 — Nested 8–10 Level Sliding Window:** Expand to `N = 9` nested levels across the 54-level hierarchy, add octave clamping, resolution-scale LOD coupling, and far-field analytical fallback.
4. **Phase 4 — Physics & Polish:** Add CPU `f64` SDF collision pushout, HUD readouts, and `localStorage` persistence.

### Changes & Clarifications to Specification (v0.1 Addendum)

#### 1. LOD Levels & Bitmask (Replaces Sections 2.3 & 4's Sliding Window)

* **All Levels Active:** Replace the strict 8–10 consecutive sliding window with all **54 pointer grids** active in VRAM (only a few MB at `32 × 32 × 32` per level). Brick atlas memory stays capped via the existing free-list pool.
* **Occupancy Bitmask:** Add a **`u64` bitmask** (one bit per level, expandable to two `u64`s / 128-bit for galactic scale) tracking which levels contain geometry or structures. During ray traversal, the shader skips unset bits in a single jump so empty levels add negligible cost.
* **Far-Field Fallback:** Beyond any populated brick level, rays check the analytical body lists directly.

#### 2. Quality & Pixel-Unique LOD (Replaces Section 2.4)

* **Coupled to FOV, Screen Size, and Resolution:** Target ~1 voxel per pixel so each pixel samples unique data rather than over- or under-sampling.
* Compute the angular width of one pixel per frame: `pixel_angle = horizontal_fov / (viewport_width * resolution_scale)`.
* For any region or object at distance `d`, choose the active brick level `L` where `s(L) ≈ d * pixel_angle` (shifting coarser when `resolution_scale` drops, viewport shrinks, or FOV widens).


* **Sub-Pixel Handoff:** Objects whose angular diameter (`2 * radius / d`) falls below ~0.5–1 pixel exit the ray-march brick path and render via the sub-pixel dot pass instead.

#### 3. Procedural Generation (Clarifies Section 3.2 & 3.3)

* **Two-Layer Model:** Treat the SDF as the **world object definition** (recipe + parameters) and the `8 × 8 × 8` bricks as temporary baked caches sampled from that recipe.
* **Early-Stop Octave Clamping:** Stop the noise loop once wavelength drops below `2 × s(L)`—never compute fine octaves and discard them. **Smoothly fade out** the highest active octave as it approaches `2 × s(L)` to prevent popping between levels.
* **Precision-Safe Noise Coordinates:** Evaluate noise in **planet-local coordinates**, splitting fine-scale positions on the CPU (`f64` integer cell + fractional offset) before uploading to WGSL so millimeter detail does not jitter on planet-sized spheres.
* **Color Continuity:** Assign each planet one deterministic color palette used by both the far analytical sphere/dot (low-frequency tint) and the close-up brick shader (altitude, slope, and fine noise).
* **Future Props Hook:** Reserve optional cell-based scattering (deterministic grid hashing + SDF union) gated by a voxel-spacing cutoff (`s(L)` threshold) so rocks/trees are skipped at orbital scale.

#### 4. Separate Storage for Stars, Planets, and Moons (Updates Sections 3.1 & 4)

* **Decoupled Buffers:** Store **stars**, **planets**, and **moons** in separate GPU storage/uniform buffers instead of one flat list.
* **Stars buffer:** Position, radius, luminosity, and color temperature (feeds both lighting and emissive sub-pixel dots).
* **Planets & Moons buffers:** Parent body ID, local orbital offset (`f64` on CPU, camera-relative `f32` on GPU), radius, albedo, seed, palette, and `max_terrain_height`.


* **Why Separate:** Keeps the lighting pass, analytical fallback, and reflected-light sub-pixel dot pass fast without iterating over non-relevant body types.

#### 5. Lighting, Shadows & Sub-Pixel Visibility (Expands Section 3.3 & 5)

* **Dominant Light Selection:** Pick the 1–2 brightest stars affecting the camera each frame; treat distant stars within a system as directional vectors for direct diffuse/specular shading.
* **Secondary Shadow Rays:** March a shadow ray from surface hits toward the dominant star through the same clipmap + analytical hierarchy (optionally tracking closest distance along the ray for cheap soft shadows).
* **Dark-Side Fill:** Use a few short SDF taps along the surface normal for simple ambient occlusion, plus minimal ambient tint (or pure black for hard vacuum).
* **Sub-Pixel Dot Pass:** Render stars (emissive brightness `luminosity / d²`) and local planets/moons (reflected brightness from star irradiance, albedo, radius², phase angle, and `1 / d²`) with a soft angular falloff kernel into a linear HDR buffer with simple bloom so sub-pixel bodies remain visible without flickering.
