# Technical Specification: Multi-Scale SDF Solar System Engine (v0.1)

## 1. Overview & Constraints

A static web application built with **Rust (WebAssembly)** and **WebGPU** that renders a procedurally generated solar system from ant-scale (~1 mm) to solar-system scale (~60 AU) using sparse, cached Signed Distance Fields (SDFs) and nested geometry clipmaps.

* **Target Platform:** Static web only (HTML/JS bootstrap + `.wasm` binary + `.wgsl` shaders). No backend server.
* **Tech Stack:** Rust (`wasm32-unknown-unknown`), `wasm-bindgen`, `wgpu` (targeting WebGPU backend) or raw `web-sys` WebGPU bindings, WGSL shaders, minimal HTML/CSS UI.
* **Explicit Non-Goals for v0.1:**
* No world editing or dynamic SDF booleans.
* No depth buffer, no rasterized triangle meshes, no textures/normal maps, no general post-processing stack (only minimal HDR bloom for the sub-pixel dot pass).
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



### 2.3 All-Level Active Clipmaps & Occupancy Bitmask

All **54 clipmap pointer grids** (`L = 0` to `53`) are kept active in VRAM simultaneously (only ~6.75 MB total at `32 × 32 × 32` `u32` slots per level), while brick atlas memory remains bounded via the shared free-list pool.

* **Occupancy Bitmask:** A **`u64` bitmask** (one bit per level; represented as `vec2<u32>` in WGSL, expandable to 128-bit for galactic scale) tracks which levels currently contain geometry or structures. During ray traversal, the shader skips unset bits in a single jump so empty levels add negligible cost.
* **Far-Field Fallback:** Beyond any populated brick level, rays check the analytical star, planet, and moon buffers directly, ensuring objects remain visible at any distance.

### 2.4 Quality, FOV (POV) & Pixel-Unique LOD

Graphics and camera framing settings are `resolution_scale` (`0.25` to `1.0`) and `fov_deg` (horizontal FOV / POV, `30°` to `120°`, default `75°`).

* Canvas backing buffer size is `floor(viewport_width * resolution_scale)` × `floor(viewport_height * resolution_scale)`.
* **FOV, Screen Size & Resolution Coupling:** Target ~1 voxel per pixel so each pixel samples unique data rather than over- or under-sampling:
  * Compute the exact center-pixel angular width per frame: `pixel_angle = 2 * tan(horizontal_fov / 2) / floor(viewport_width * resolution_scale)`.
  * For any region or object at distance `d`, select the active brick level `L` where `s(L) ≈ d * pixel_angle` (automatically shifting finer when zooming in with narrow FOV, larger viewport, or higher `resolution_scale`, and coarser when widening FOV, shrinking viewport, or lowering `resolution_scale`).
* **Sub-Pixel Handoff:** Objects whose angular diameter (`2 * radius / d`) falls below ~0.5–1 pixel exit the ray-march brick path and render via the sub-pixel dot pass instead.

---

## 3. Procedural Solar System & Multi-Scale SDF

### 3.1 Deterministic Solar System Layout & Separate Body Buffers

Generated from a single `u64` world seed on startup (static orbits for v0.1), with **stars**, **planets**, and **moons** stored in separate buffers rather than one flat list:

* **Stars Buffer:** Position (`f64` on CPU, camera-relative `f32` on GPU), radius (~`7 × 10^8 m` for the primary star at `(0, 0, 0)`), luminosity, and color temperature (feeds both lighting and emissive sub-pixel dots).
* **Planets Buffer:** `4–6` planets at spaced orbital radii (~`0.5 AU` to `30 AU`, radii `2,000 km` to `50,000 km`). Each stores parent body ID, local orbital offset (`f64` on CPU, camera-relative `f32` on GPU), radius, albedo, seed, deterministic color palette, and `max_terrain_height`.
* **Moons Buffer:** Optional moons orbiting larger planets, using the same per-body layout as planets with their parent planet ID.
* **Why Separate:** Keeps the lighting pass, analytical fallback, and reflected-light sub-pixel dot pass fast without iterating over non-relevant body types.

### 3.2 Unified Multi-Scale SDF Function

Treats the procedural SDF as the **world object definition** (recipe + parameters) and the `8 × 8 × 8` bricks as temporary baked caches sampled from that recipe, shared conceptually between Rust (CPU physics) and WGSL (GPU brick baking + far fallback):

1. **Nearest-Body Selection:** For a given sample point, evaluate the analytical signed distance to the star, planets, and moons: `d_sphere = length(p - body.center) - body.radius`.
2. **Level-Clamped Procedural Terrain:** Only evaluate surface displacement when near a planet's or moon's bounding shell (`abs(d_sphere) < body.max_terrain_height`).
   * **Precision-Safe Noise Coordinates:** Evaluate noise in **planet-local coordinates**, splitting fine-scale positions on the CPU (`f64` integer cell + fractional offset) before uploading to WGSL so millimeter detail does not jitter on planet-sized spheres.
   * Use 3D simplex or value noise summed across octaves whose frequencies scale by powers of 2 (from continental features down to millimeter grit).
   * **Early-Stop Octave Clamping (Anti-Aliasing):** When baking clipmap level `L`, stop the noise loop once wavelength drops below `2 × s(L)`—never compute fine octaves and discard them. **Smoothly fade out** the highest active octave as it approaches `2 × s(L)` to prevent popping between levels.
3. **Future Props Hook:** Reserve optional cell-based scattering (deterministic grid hashing + SDF union) gated by a voxel-spacing cutoff (`s(L)` threshold) so rocks/trees are skipped at orbital scale.
4. **Final Distance:** `d = d_sphere + displacement`.

### 3.3 Procedural Shading & Lighting (No Textures)

When a ray hits a surface, color and lighting are computed procedurally in the fragment shader:

* **Color Continuity:** Each planet/moon uses one deterministic color palette shared between the far analytical sphere/dot (low-frequency tint) and the close-up brick shader (altitude relative to `body.radius`, surface slope via dot product of normal and radial up-vector, and fine noise).
* **Dominant Light Selection:** Pick the 1–2 brightest stars affecting the camera each frame; treat distant stars within a system as directional vectors for direct diffuse/specular shading.
* **Secondary Shadow Rays:** March a shadow ray from surface hits toward the dominant star through the same clipmap + analytical hierarchy (optionally tracking closest distance along the ray for cheap soft shadows).
* **Dark-Side Fill:** Use a few short SDF taps along the surface normal for simple ambient occlusion, plus minimal ambient tint (or pure black for hard vacuum).

---

## 4. GPU Memory & Clipmap Architecture (WebGPU)

| Resource | WebGPU Type | Contents & Layout |
| --- | --- | --- |
| **Uniforms** | `Buffer` (Uniform) | Camera basis, `player_scale`, `pixel_angle`, `horizontal_fov`, `occupancy_bitmask` (`u64` / `vec2<u32>`), per-level grid origins (`f32` camera-relative) & planet-local noise cell splits. |
| **Stars / Planets / Moons Buffers** | `Buffer` (Storage / Uniform) | Three separate buffers: **Stars** (camera-relative pos, radius, luminosity, color temp), **Planets** & **Moons** (parent ID, camera-relative orbital offset, radius, albedo, seed, palette, `max_terrain_height`). |
| **Clipmap Pointer Grids** | `Buffer` (Storage) or `54` × 3D `r32uint` Textures | `54` nested 3D grids (e.g., `32 × 32 × 32` brick slots per level, ~6.75 MB total). Each entry stores either `EMPTY`, `SOLID`, or a `u32` brick index into the atlas. Uses toroidal (modulo) indexing so moving the camera only invalidates thin boundary slices. |
| **3D Brick Atlas** | `Texture3d` (`r8snorm`) | Pool of sparsely allocated `8 × 8 × 8` bricks (e.g., `256 × 256 × 256` texels = 32,768 bricks, ~16 MB VRAM). Each texel stores signed distance normalized to `[-1, 1]`, representing `± half_brick_diagonal` (or `± 1.5 * s(L)`). |
| **Brick Allocator / Free List** | `Buffer` (Storage) | Tracks free brick slots in the atlas when cells scroll out of range or are evicted. |
| **Linear HDR Target** | `Texture2d` (`rgba16float`) | Offscreen HDR color buffer for ray-marched geometry, sub-pixel dot pass, and simple bloom before tonemapping to canvas. |

> **WebGPU Implementation Note:** Standard WebGPU does not support `r8snorm` as a direct `texture_storage_3d` write target in compute shaders. Compute passes should write generated `8 × 8 × 8` brick bytes into a staging storage buffer and copy dirty bricks into the `r8snorm` 3D texture via `copy_buffer_to_texture` (preserving native hardware trilinear filtering during ray-marching).

### Brick Streaming & Generation Pass (Compute Shader)

Each frame on camera movement or LOD demand change:

1. CPU determines which clipmap grid slices scrolled into view (or which levels `L` satisfy `s(L) ≈ d * pixel_angle`) and updates the `u64` occupancy bitmask.
2. Freed cells return their brick indices to the free list.
3. A compute shader evaluates the procedural SDF for newly exposed cells:
* First does a coarse corner/center check: if the cell is far outside (`d > threshold`) or deep inside (`d < -threshold`), mark pointer as `EMPTY` or `SOLID` without allocating a brick.
* Only cells crossing a surface allocate an `8 × 8 × 8` brick from the atlas and bake the `8^3` normalized distances.


4. Cap brick generations per frame (e.g., 64–256 bricks/frame) to prevent frame stalls during rapid flight or fast scaling.

---

## 5. Rendering Pipeline (Minimalist Ray-Marcher & Sub-Pixel Pass)

* **Primary Ray-March Pass:** One fullscreen triangle render pass (`3` vertices, no vertex buffer, **no depth buffer**) writing into the linear HDR buffer.
* **Ray Traversal Loop:**
  1. Start ray at camera origin `(0, 0, 0)` along pixel ray direction.
  2. Use the `u64` occupancy bitmask to jump directly to the innermost populated clipmap level `k` containing the current ray position (matching `s(k) ≈ d * pixel_angle`).
  3. Look up the cell in level `k`'s toroidal pointer grid:
     * If `EMPTY`: advance ray cleanly across the empty cell boundary (DDA/box step) to skip empty space fast.
     * If `SOLID`: terminate hit (or step back if spawned inside).
     * If **Brick Allocated**: compute local UVW inside the 3D brick atlas and do a single hardware trilinear `textureSampleLevel`, advancing the ray by the unnormalized distance until `abs(d) < epsilon(k)`.
  4. When the ray exits level `k`'s bounding box, jump to the next set bit in the occupancy bitmask (coarser populated clipmap level).
  5. Beyond any populated brick level, switch to analytical ray-marching against the star, planet, and moon buffers up to infinity (skipping bodies whose angular diameter `2 * radius / d` is below ~0.5–1 pixel).
* **Normal, Shadows & AO:** On surface hit, estimate the normal via 4-tap tetrahedron finite differences on the active brick atlas (or analytical SDF if hit in far fallback), march a secondary shadow ray toward the dominant star(s), and take short SDF taps along the normal for ambient occlusion.
* **Sub-Pixel Dot Pass & Bloom:** Render stars (emissive brightness `luminosity / d²`) and sub-pixel planets/moons (reflected brightness from star irradiance, albedo, `radius²`, phase angle, and `1 / d²`) with a soft angular falloff kernel into the linear HDR buffer, followed by a simple bloom + tonemap pass to the canvas so sub-pixel bodies remain visible without flickering.

---

## 6. Controls, Scale Mechanics & Simple Physics

### 6.1 Camera & Flight Controls (Planet Orientation Frame vs. Free Space)

* **Planet Orientation Frame ("Orientation Gravity"):** When below the orbital transition altitude of a planet or moon (`< 22%` radius to enter, `> 28%` radius hysteresis to exit to space):
  * Local `up` is locked to the body's radial up-vector (`normalize(position - body.position)`), with smooth leveling when descending from space.
  * **Look:** Pointer-lock mouse yaw rotates around `radial_up`; pitch is strictly clamped to `[-89°, +89°]` relative to the local horizon so the camera can never flip upside down. `Q`/`E` roll is disabled on planets.
  * **Move:** `W`/`A`/`S`/`D` move tangent to the curved planet surface along great-circle arcs (preserving exact altitude as the camera orientation curves with the globe); `Space` ascends and `Ctrl` descends along `±radial_up`.
* **Free Space Frame (6-DOF):** Above the orbital transition altitude, planet alignment releases into full 6-DOF space flight with free local yaw/pitch, `Q`/`E` roll, camera-relative `W`/`A`/`S`/`D`, and `Space`/`Ctrl` local up/down.
* **Scale-Aware Speed & Shift Doubling:**
  * Base speed is proportional to `player_scale` (`5.0 * player_scale * speed_multiplier`).
  * Pressing `Shift` doubles `speed_multiplier` on each press up to a massive interplanetary cap (`10^13×`, enabling crossing the entire 60 AU solar system in under a second), with mouse-wheel fine adjustment and smooth acceleration when holding movement keys.
* **Shrink / Grow Controls:**
  * Dedicated keys (`Z` / `X` or `-` / `=`) continuously multiply/divide `player_scale` (clamped between `0.001 m` ant-scale and `10^12 m` solar-system scale).
  * Changing `player_scale` automatically adjusts movement speed and collision radius, while clipmap LOD selection continuously adapts to camera distance and `pixel_angle`.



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
  * FOV / POV slider (`30°` to `120°`, coupled to `pixel_angle` LOD).
  * World Seed input + "Regenerate" button.
  * "Reset to Planet Surface" / "Reset to Solar System View" quick-jump buttons.
* **Readouts:** FPS, navigation mode (`Planet` vs `Space`), current `player_scale` (formatted cleanly in mm / m / km / AU), live speed & speed multiplier, populated clipmap levels (from the `u64` occupancy bitmask), and brick atlas utilization %.

### 7.2 Persistence (`localStorage`)

Auto-save (debounced) or manual save button storing a small JSON payload:

* `seed: u64`
* `position: [f64; 3]`
* `orientation: [f32; 4]` (quaternion)
* `player_scale: f64`
* `resolution_scale: f32`
* `fov_deg: f32`

---

## 8. Suggested Rust Crate Layout & Build Order

```text
src/
├── lib.rs          # WASM entry point, animation loop, JS/HTML bindings
├── state.rs        # Camera, input, exponential flight, shrink/grow, localStorage
├── solar_system.rs # Seeded star/planet/moon buffers + CPU f64 SDF & simple physics
├── clipmap.rs      # 54-level math, u64 occupancy bitmask, brick pool/allocator
├── renderer.rs     # WebGPU setup, staging buffers, compute dispatch, HDR/bloom passes
└── shaders/
    ├── sdf.wgsl        # Shared multi-scale procedural SDF + early-stop octave clamping
    ├── bake_brick.wgsl # Compute shader for 8x8x8 brick generation
    ├── raymarch.wgsl   # Fullscreen triangle fragment shader + shadow/AO taps
    └── subpixel.wgsl   # Sub-pixel dot pass & simple HDR bloom composite

```

### Recommended Implementation Phases

1. **Phase 1 — Analytical Solar System:** Set up Rust-WASM + WebGPU fullscreen ray-marcher with `f64` floating-origin camera, separate star/planet/moon buffers, exponential flight, shrink/grow, and analytical spheres (no bricks yet).
2. **Phase 2 — Single Clipmap Level:** Implement the `8 × 8 × 8` `r8snorm` brick atlas, staging buffer upload, toroidal pointer grid, planet-local precision-safe noise coordinates, and procedural noise SDF for 1 level around the camera.
3. **Phase 3 — 54-Level Clipmap & Occupancy Bitmask:** Expand to all 54 pointer grids with `u64` occupancy bitmask skipping, smooth-faded early-stop octave clamping, FOV/resolution-coupled `pixel_angle` LOD, and far-field analytical fallback.
4. **Phase 4 — Lighting, Sub-Pixel Pass, Physics & Polish:** Add secondary shadow rays, SDF AO, linear HDR sub-pixel dot pass with simple bloom, CPU `f64` SDF collision pushout, HUD readouts, and `localStorage` persistence.
