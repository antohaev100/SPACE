# Procedural Generation Agent Playbook (`PROCGEN_AGENT_GUIDE.md`)

> **Companion Taxonomy:** [Natural_Objects_Nested_List_Cosmic_to_Ant.md](Natural_Objects_Nested_List_Cosmic_to_Ant.md)
> **Design & Realism Spec:** [ProcGen_spec.md](ProcGen_spec.md)
> **Core Clipmap & Brick-Only Architecture:** [Specification.md](Specification.md)
> **Remote GPU Runner Instructions:** [AGENTS.md](AGENTS.md)
> **Known Bugs, Artifacts & Tooling Log:** [PROCGEN_BUGS.md](PROCGEN_BUGS.md)

This playbook is the **operational manual** for AI agents building new procedural worlds, biomes, geological landforms, flora, and ant-scale micro-ecosystems in **SPACE**. Every new object or biome MUST obey the engine's Brick-Only + True `≤ 1 px/sample` invariants and MUST be **visually verified across multiple viewing distances on a real Google Colab GPU** before considering a feature complete.

---

## 1. Reading Order & Core Mission

Before editing any shader or Rust file, read:
1. [Natural_Objects_Nested_List_Cosmic_to_Ant.md](Natural_Objects_Nested_List_Cosmic_to_Ant.md) — pick specific target objects/ecosystems and understand their **parent → child nesting** (e.g., *Star → Planet → Coastal Biome → Tidal Cove → Mangrove Stand → Prop-Root Arches → Bark & Oysters*).
2. [ProcGen_spec.md](ProcGen_spec.md) — realism rules, linear-RGB albedo calibration, probabilistic inheritance with nested grouped randomness, and the 5-tier scale-gated LOD table.
3. [Specification.md](Specification.md) — 54-level 2-level sparse clipmap (`s(L) = 0.001 * 2^L m`), `8×8×8` baked bricks, and Brick-Only rendering contract.
4. [AGENTS.md](AGENTS.md) — how to push code and dispatch real GPU visual renders on Google Colab.

**Mission:** Transform SPACE from sparse placeholder terrain into rich, photographically believable, geologically coherent worlds across all 16 orders of magnitude—**never cartoony, never plastic, never floating voxel dust, and always verified by real multi-distance Colab GPU images**.

---

## 2. Non-Negotiable Engine Invariants

Every procedural feature you add MUST uphold these 7 rules:

1. **Brick-Only World Access Inside Clipmaps:**
   - Primary rays, shadows, AO, reflections, and 1-bounce GI **never** call `sdf.wgsl` directly inside active clipmap levels.
   - All geometry is baked once per visible brick into the `512×512×1536` `rgba8snorm` brick atlas (`786,432` bricks, `1.5 GB` VRAM):
     - `.r` = signed distance normalized by `4.0 * s(L)` (trilinear filtered)
     - `.g` = hard integer `material_id` encoded as `f32(mat_id) / 127.0` (nearest-neighbor `textureLoad`)
   - Therefore, your procedural SDF + `material_id` logic runs inside **`evaluate_single_body_sdf_and_mat_brick(body, p, voxel_spacing)`** in `src/shaders/sdf.wgsl` during GPU brick baking (`bake_brick.wgsl`).
2. **Strict Nyquist Scale-Gating (`nyquist_weight`):**
   - A brick at voxel spacing `s = voxel_spacing` can only cleanly resolve solid 3D features whose thickness/width is at least **`~1.35–2.40 × s`**.
   - ALWAYS gate every thin 3D feature (trunks, roots, limbs, twigs, porous leaf cutouts, arches, rocks, shells, grass blades) with:
     ```wgsl
     let w = nyquist_weight(feature_width_m, voxel_spacing);
     // smoothstep(1.35 * voxel_spacing, 2.40 * voxel_spacing, feature_width_m)
     ```
   - **Volume-Preserving Transitions (No Popping, No Swiss Cheese):**
     - At coarse `s(L)` (Tier 1), bake a fast, solid, irregular **parent envelope** (e.g., coarse canopy mass, cliff terrace, boulder mound) so distant views match the aggregate silhouette and density of the finer object.
     - As `s(L)` shrinks (Tier 2 → Tier 3 → Tier 4), use `nyquist_weight` to progressively *refine and carve* that exact same parent volume using the **exact same deterministic parent seed**.
     - Never apply subtractive noise carving (`leaf_cluster_carve`, pores, cracks) to thin tips or features narrower than `2.4 * s(L)`—always attenuate carving near narrow tips and clamp base radii positive.
3. **Conservative SDF Gradients (Lipschitz ≤ 1):**
   - Brick raymarching assumes `|∇d| ≤ 1.0`. Any SDF perturbed by 3D noise, domain warping, gyroid carving, or non-uniform scaling MUST be scaled down by **`0.62–0.82`** (e.g. `d_rock * 0.72`, `d_canopy * 0.62`). Never return unscaled warped noise or bricks will tear and produce bad normals.
4. **Precision-Safe World-Locked Coordinates (Zero Jitter at 1 mm on a 6,371 km Planet):**
   - NEVER evaluate world noise using raw `p` or `p - body.rel_pos_radius.xyz` at meter/millimeter scales—`f32` precision collapses!
   - Always use the split-precision helpers built into `src/shaders/sdf.wgsl`:
     - `value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, shift_pow2, inv_cell, seed)` for wavelengths `≥ 1 m` (`2^shift` meters).
     - `value_noise_pow2_lt1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, freq_i32, freq_f32, seed)` for sub-meter wavelengths (`1/freq` meters).
     - `prop_cell_2d_ge1(cam_uv, frac_uv, shift_pow2, cell_size_f32, inv_cell)` for rock-steady 2D tangent-plane object grids on any planet face (`dominant_face_u32`).
5. **Hierarchical Inheritance + Nested Grouped Randomness:**
   - Higher orders shift probabilities (Star color/insolation → Planet archetype/climate → `4 km` Geological Province → `256 m` Sub-Biome → `48 m` Grove/Outcrop Cluster → `16 m` Object Cell → `2 m` / `0.5 m` Child Cluster).
   - Never sprinkle props uniformly with raw white noise. Gate spawn thresholds with a **parent cluster field** so trees grow in groves with sunny clearings, boulders pile in scree fans, mushrooms hug mossy nurse logs, and shells cluster in damp tide pools.
6. **Realistic Linear-RGB PBR Materials (Never Cartoony / Never Plastic):**
   - `MaterialPbrGpu` albedos are in **linear RGB** (NOT sRGB!). Real nature is much darker and more desaturated than sRGB intuition:
     - Pine needles / oak canopy: `[0.018–0.055, 0.042–0.095, 0.016–0.040]` (roughness `0.78–0.86`, subtle backlit `sss_str = 0.25–0.40`, canopy shadow `opacity = 0.68–0.76`)
     - Wet dark bark / basalt: `[0.045–0.095, 0.040–0.075, 0.032–0.065]`
     - Weathered granite / sandstone: `[0.12–0.28, 0.10–0.22, 0.08–0.18]`
     - Dry desert sand: `[0.25–0.38, 0.20–0.30, 0.13–0.20]`
     - Clean alpine snow: `[0.72–0.84, 0.76–0.88, 0.82–0.92]`
   - Use roughness variation (`0.84–0.95` matte soils/bark/lichen vs `0.25–0.48` wet rock/mud/wax/ice) and pair baked `material_id`s with optional zero-ray micro-surface shading in `raymarch.wgsl`.
7. **Zero Regressions on Quality & Performance Gates:**
   - `bad_normal_frac` MUST stay **`0.0000`**.
   - `cargo test` and `cargo test --features debug_vis` (which run strict **`naga` WGSL validation**) MUST pass with zero errors.
   - Keep `evaluate_body_props_ex` fast via strict early-outs on `voxel_spacing`, `base_sdf` height bounds, and cluster/biome masks so brick bake stays well within budget.

---

## 3. Codebase Map for ProcGen Development

### 3.1 Files You Will Edit Most Often

| File | Responsibility | Key Entry Points |
| --- | --- | --- |
| `src/shaders/sdf.wgsl` | **Core GPU Procedural SDF & Material ID Assignment** (baked into bricks) | `eval_nested_biome`, `evaluate_single_body_land_only`, `evaluate_body_props_ex`, `classify_brick_material_id`, `evaluate_single_body_sdf_and_mat_brick` |
| `src/renderer.rs` | **Per-Body PBR Material LUT** (`MaterialPbrGpu`, 64 slots/body, expandable to 128) | `MATERIALS_PER_BODY`, `populate_body_materials`, `make_pbr` |
| `src/shaders/raymarch.wgsl` | **Optional Sub-Pixel Micro-Surface Shading** (zero extra SDF rays, keyed by baked `mat_id`) | `apply_micro_surface_detail` (lines ~2112–2317) |
| `src/shaders/bake_brick.wgsl` | **Brick & Page Bounding Envelopes** (only edit if adding mega-props taller than `11.5–14 m`) | `classify_pages`, `classify_sub_pages` (`extra_prop` & `shell_margin`) |
| `src/solar_system.rs` | **CPU `f64` Mirror of Macro/Meso Terrain & System Generation** (keeps camera collision & benchmark landing probes aligned with GPU terrain!) | `evaluate_solar_system_sdf`, `BodyArchetype`, `PlanetClimate`, `BodyPalette` |
| `src/profiler.rs` | **Multi-Distance Visual Inspection Scenarios** (camera lock-on & logarithmic zoom sweeps for Colab) | `ALL_SCENARIOS`, `ScenarioId`, `wgsl_hash2`, `apply_procgen_*_pose` |
| `src/bin/perf_bench.rs` | **Headless Colab CLI Scenario Filter & Debug Views** | Scenario registration / CLI selection (shares `ALL_SCENARIOS` from `profiler.rs`) |

> **Do NOT break:** `src/clipmap.rs`, toroidal wrap math, `demand_buf` lock-free queues, or `bake_brick.wgsl` allocator state indices unless explicitly changing clipmap infrastructure.

### 3.2 Complete Baked Material ID Registry (`0..63`, expandable to `127`)

Bricks store `mat_id` in `.g` as `f32(mat_id) / 127.0`, so the atlas format already supports **`0..127`**. Currently `MATERIALS_PER_BODY = 64` in `src/renderer.rs` (and `MATERIALS_PER_BODY = 64u` in `src/shaders/sdf.wgsl` / `raymarch.wgsl`), with **slots `0..51` assigned** and **slots `52..63` immediately free**:

| ID Range | Currently Assigned Materials | Notes |
| --- | --- | --- |
| `0` | Base rocky/plain terrain fallback | Default ground |
| `1–4` | `1` Deep Ocean, `2` Coastal Lagoon, `3` Alpine Snow, `4` Dry Basin / Riverbed | `1, 2` have `is_water = 1.0` |
| `5–11` | `5` Erg Dune Sand, `6` Meadow Turf, `7` Dark Forest Humus, `8` Dry Savanna Grass, `9` Granite Cliff Rock, `10` Alpine Peak/Scree, `11` Inland Lake / Salt Playa | Core biome terrain |
| `12–22` | **Props `prop_id 1..11`:** `12` Oak Trunk, `13` Oak Limbs, `14` Oak Canopy, `15` Angular Boulder, `16` Shrub/Bush, `17` Cobble/Rock, `18` Pinecone/Leaf/Fruit, `19` Pebble/Acorn, `20` Pellet/Pod, `21` 3D Grass Tuft, `22` Gravel / Molten Magma (volcanic) | Mapped via `11u + pid_u` |
| `23–29` | `23` Gas Giant Bright Zone, `24` Gas Giant Dark Belt, `25` Sea Pack Ice, `26` Wildflower/Clover, `27` Mossy Outcrop Rock, `28` Gas Giant Warm Cloud, `29` Gas Giant Ochre Shear | Atmospheric & polar |
| `30–36` | **Props `prop_id 12..18`:** `30` Boreal Conifer Bark, `31` Blue-Spruce Needles, `32` Acacia Pale Bark, `33` Acacia Olive Canopy, `34` Columnar Cactus, `35` Fallen Mossy Nurse Log, `36` Wild Forest Mushroom | Mapped via `18u + pid_u` |
| `37–44` | `37` Wet Tidal Sand, `38` Breaking Surf Foam, `39` Coral Reef Shelf, `40` Red Canyon Sandstone, `41` Badland Ochre Shale, `42` Sun-Varnished Desert Pavement, `43` Glacial Blue Crevasse Ice, `44` Tundra Lichen/Moss | Coastal, canyon, glacial |
| `45–51` | `45` Ropy Pahoehoe Basalt, `46` Volcanic Sulfur/Silica Crust, `47` Lunar Dark Mare Basalt, `48` Lunar Bright Ejecta Regolith, `49` Gas Giant Storm Eye, `50` Gas Giant Polar Haze, `51` Damp Mossy Cliff Slate | Volcanic, lunar, slate |
| **`52–63`** | **FREE — 12 slots immediately ready for new materials!** | Wire directly in `populate_body_materials` + `classify_brick_material_id` |
| **`64–127`** | **Expandable (+64 more slots)** | Raise `MATERIALS_PER_BODY` to `128` in `src/renderer.rs`, `src/shaders/sdf.wgsl`, and `src/shaders/raymarch.wgsl` (zero brick atlas VRAM increase!) |

> **Important Trap:** In `classify_brick_material_id` (`src/shaders/sdf.wgsl` line ~1409), `prop_id` is currently clamped to `18.0`:
> ```wgsl
> let pid_u = u32(clamp(floor(prop_id + 0.5), 1.0, 18.0));
> ```
> Whenever you add `prop_id >= 19.0`, **you MUST bump that upper clamp** (e.g. `1.0, 30.0`) and add a branch mapping `19u..30u` to your new free material IDs (`52u..63u`)!

---

## 4. Worked Example A — Adding a Multi-LOD 3D Natural Object (Tier 1 → Tier 4)

**Goal:** Add **Coastal Mangrove Stands** (from *Natural_Objects_Nested_List_Cosmic_to_Ant.md → Coastal / Estuarine → Mangrove Root Networks → Barnacle/Oyster Collars*) along warm humid tidal shorelines, with full 4-tier progressive refinement:
- **Tier 1 (`s = 2–8 m`, `> 200 m` away):** Fast volume-preserving broad mangrove canopy dome (`prop_id = 20.0`). Zero thin roots or cutouts.
- **Tier 2 (`s = 0.25–1.0 m`, `30–200 m`):** Leaning trunk + **5 arched stilt/prop-root legs** curving into wet mud (`prop_id = 19.0`) + multi-lobe canopy.
- **Tier 3 (`s = 0.02–0.12 m`, `5–30 m`):** Porous 3D leaf-cluster carving (`leaf_cluster_carve`), secondary aerial drop-roots, furrowed bark grooves.
- **Tier 4 (`s ≤ 0.02 m`, `< 5 m` ant scale):** Calcified tide-line oyster/barnacle shell clusters clinging to the lower stilt roots (`prop_id = 21.0`).

### Step A1 — Add the Scale-Gated SDF in `src/shaders/sdf.wgsl` (`evaluate_body_props_ex`)

Insert a new block inside `evaluate_body_props_ex` (gated to warm wet coastal altitudes so it costs **zero** work in deserts, mountains, or deep oceans):

```wgsl
    // --- Layer 12d: Coastal Mangrove Stand (Tier 1 Dome -> Tier 2 Prop-Root Arches -> Tier 3 Carved Crown -> Tier 4 Root Shells) ---
    // Inherits planet wetness, flora density, low coastal elevation (0.0 .. 5.5 m above sea level),
    // and warm tropical latitude from higher-order body/biome layers.
    let sea_alt = d_sphere - body.ocean_params.x;
    let is_coastal_marsh = body.ocean_params.z > 0.50
        && body.ocean_params.y > 0.05
        && flora_density > 0.25
        && sea_alt > -0.6
        && sea_alt < 5.5
        && lat < 0.48;

    if (is_coastal_marsh && voxel_spacing < 6.5 && base_sdf > -0.5 && base_sdf < 9.5) {
        // Grouped randomness: 64 m coastal cove cluster so mangroves form dense estuarine groves with open beaches between them
        let cove_n = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, 6u, 1.0 / 64.0, seed + 3109u);
        if (cove_n > 0.08) {
            // Precision-safe 16 m cell grid (2^4 = 16 m)
            let mpc = prop_cell_2d_ge1(cam_uv, frac_uv, 4u, 16.0, 0.0625);
            let m_edge = smoothstep(7.8, 5.6, max(abs(mpc.duv.x), abs(mpc.duv.y)));
            if (m_edge > 0.001) {
                // Deterministic parent seed inherited by EVERY LOD tier (Tier 1..4)
                let mh = hash2(mpc.id.x, mpc.id.y, seed + 3137u);
                if (mh > 0.56) {
                    let size_m = clamp((mh - 0.56) / 0.44, 0.0, 1.0);
                    let jx = (hash2(mpc.id.x, mpc.id.y, seed + 3163u) - 0.5) * 4.2;
                    let jy = (hash2(mpc.id.x, mpc.id.y, seed + 3181u) - 0.5) * 4.2;
                    let lx = mpc.duv.x - jx;
                    let lz = mpc.duv.y - jy;
                    let mp = vec3<f32>(lx, base_sdf, lz);

                    let w_stand = nyquist_weight(3.2, voxel_spacing) * m_edge;
                    let w_roots = nyquist_weight(0.32, voxel_spacing);   // Tier 2: arched prop-root legs (~0.16 m radius)
                    let w_carve = nyquist_weight(0.36, voxel_spacing);   // Tier 3: porous sunlit crown cutouts
                    let w_shell = nyquist_weight(0.055, voxel_spacing);  // Tier 4: ant-scale tide-line shells on roots

                    let trunk_h = (3.4 + size_m * 1.9) * w_stand;
                    let crown_r = (2.1 + size_m * 1.1) * w_stand;
                    let lean = vec2<f32>((hash2(mpc.id.x, mpc.id.y, seed + 3191u) - 0.5) * 1.1,
                                         (hash2(mpc.id.x, mpc.id.y, seed + 3203u) - 0.5) * 1.1);
                    let env_c = vec3<f32>(lean.x * 0.5, trunk_h + crown_r * 0.35, lean.y * 0.5);
                    let eq = mp - env_c;
                    // Tier 1 Volume-Preserving Coarse Envelope (fast dome for distant bricks)
                    let d_env = (length(vec3<f32>(eq.x, eq.y * 1.45, eq.z)) - crown_r * 1.35) * 0.78;

                    if (w_roots <= 0.005) {
                        let d_bl = mix(d, smin_poly(d, d_env, 0.28 * w_stand), w_stand);
                        if (d_bl < d) {
                            d = d_bl;
                            if (d_env <= base_sdf + 0.08) {
                                prop_id = 20.0; // Mangrove foliage canopy
                                prop_var = size_m;
                            }
                        }
                    } else {
                        // Tier 2+: Elevated central trunk starting at prop-root junction (y = 1.1 m)
                        let root_hub = vec3<f32>(lean.x * 0.18, 1.15 * w_stand, lean.y * 0.18);
                        let trunk_top = vec3<f32>(lean.x * 0.55, trunk_h, lean.y * 0.55);
                        var d_wood = sd_taper_capsule(mp, root_hub, trunk_top, 0.24 * w_stand, 0.13 * w_stand) * 0.80;

                        // 5 Arched Prop-Root Legs fanning out from trunk hub into tidal mud
                        let base_ang = mh * 6.2831853;
                        for (var ri: u32 = 0u; ri < 5u; ri = ri + 1u) {
                            let fr = f32(ri);
                            let ang = base_ang + fr * 1.2566 + 0.24 * sin(fr * 3.1 + mh * 9.0);
                            let r_dir = vec2<f32>(cos(ang), sin(ang));
                            let r_span = (1.35 + 0.65 * size_m) * (0.85 + 0.22 * (fr % 2.0)) * w_stand;
                            let knee = root_hub + vec3<f32>(r_dir.x * r_span * 0.55, 0.22 * w_stand, r_dir.y * r_span * 0.55);
                            let foot = vec3<f32>(r_dir.x * r_span, -0.25, r_dir.y * r_span);
                            let r_rad = (0.11 + 0.04 * size_m) * w_roots;
                            let d_leg1 = sd_taper_capsule(mp, root_hub, knee, r_rad * 1.15, r_rad * 0.85);
                            let d_leg2 = sd_taper_capsule(mp, knee, foot, r_rad * 0.85, r_rad * 0.60);
                            d_wood = smin_poly(d_wood, min(d_leg1, d_leg2) * 0.78, 0.08 * w_roots);
                        }

                        // Tier 3: Multi-lobe porous mangrove canopy refined inside exact Tier 1 envelope
                        // Initialize from lobe 0 directly (NEVER 1e9!) to avoid L4/Vulkan fast-math box artifacts (PG-001).
                        var d_canopy: f32 = d_env;
                        for (var li: u32 = 0u; li < 4u; li = li + 1u) {
                            let fl = f32(li);
                            let lang = base_ang + fl * 1.57 + 0.4;
                            let l_off = vec3<f32>(cos(lang) * crown_r * 0.55, 0.35 + 0.32 * (fl % 2.0), sin(lang) * crown_r * 0.55);
                            let l_rad = crown_r * (0.72 + 0.14 * (fl % 2.0));
                            let lr = mp - (trunk_top + l_off);
                            // Attenuate carving cleanly with w_carve so bricks never Swiss-cheese
                            let carve = select(0.0, leaf_cluster_carve(lr * 1.2, mh + fl * 1.9) * (0.30 * l_rad) * w_carve, w_carve > 0.01);
                            let d_lobe = (length(vec3<f32>(lr.x, lr.y * 1.45, lr.z)) - l_rad + carve) * 0.64;
                            if (li == 0u) {
                                d_canopy = d_lobe;
                            } else {
                                d_canopy = smin_poly(d_canopy, d_lobe, max(0.24 * w_stand, 0.02));
                            }
                        }
                        d_canopy = mix(d_env, d_canopy, w_roots);

                        // Tier 4: Ant-scale tide-line oyster/barnacle nodules clustered on lower prop roots (y < 0.75 m)
                        var is_shell = false;
                        if (w_shell > 0.01 && base_sdf < 0.75 && d_wood < 0.12) {
                            let sh_n = value_noise_pow2_lt1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, 32i, 32.0, seed + 3251u);
                            if (sh_n > 0.48) {
                                d_wood = d_wood - (sh_n - 0.48) * 0.045 * w_shell;
                                is_shell = true;
                            }
                        }

                        let dt_w = mix(d, smin_poly(d, d_wood, 0.12 * w_stand), w_stand * w_roots);
                        if (dt_w < d) {
                            d = dt_w;
                            if (d_wood <= base_sdf + 0.05 && d_wood <= d_canopy) {
                                prop_id = select(19.0, 21.0, is_shell); // 19: Mangrove wood, 21: Tide-line oyster shell
                                prop_var = size_m;
                            }
                        }
                        let dc_m = mix(d, smin_poly(d, d_canopy, 0.16 * w_stand), w_stand);
                        if (dc_m < d) {
                            d = dc_m;
                            if (d_canopy <= base_sdf + 0.05 && d_canopy < d_wood) {
                                prop_id = 20.0; // Mangrove canopy
                                prop_var = size_m;
                            }
                        }
                    }
                }
            }
        }
    }
```

### Step A2 — Map New `prop_id`s (`19..21`) → Free Material Slots (`52..54`) in `classify_brick_material_id`

In `src/shaders/sdf.wgsl` (`classify_brick_material_id`, around line 1408):

```wgsl
    // 2. Surface Props (prop_id 1..11 -> mat 12..22; 12..18 -> mat 30..36; 19..30 -> mat 52..63)
    if (prop_id > 0.5) {
        let pid_u = u32(clamp(floor(prop_id + 0.5), 1.0, 30.0)); // <-- BUMPED FROM 18.0!
        if (pid_u <= 11u) {
            if (pid_u == 11u && arch == 4u) {
                return 17u;
            }
            return 11u + pid_u;
        }
        if (pid_u <= 18u) {
            return 18u + pid_u;
        }
        // Extended prop IDs 19..30 -> Material IDs 52..63
        return 33u + pid_u; // 19 -> 52, 20 -> 53, 21 -> 54
    }
```

### Step A3 — Define Physically Grounded Linear-RGB PBR Materials in `src/renderer.rs`

In `populate_body_materials` (`src/renderer.rs`, right after slot `51` at line ~1212):

```rust
    // 52: Mangrove Tidal Bark & Damp Prop-Roots (dark olive-brown wet wood)
    out[52] = make_pbr(
        mix3([0.078, 0.062, 0.046], scale3(pal.ridge, 0.36), 0.25),
        0.0,
        0.74,  // slightly damp/smooth near waterline
        0.16,
        1.0,
        0.15,
        z3,
        0.0,
        z3,
        0.0,
        1.0,   // vertical fiber tangent mode
        0.0,
        0.0,
        0.26,
    );

    // 53: Mangrove Waxy Broadleaf Canopy (deep humid emerald-green with backlit SSS & dappled shadow)
    out[53] = make_pbr(
        mix3(mul3(pal.flora, [0.58, 0.84, 0.44]), [0.028, 0.064, 0.024], 0.45),
        0.0,
        0.72,  // waxy subtropical leaf sheen
        0.18,
        0.74,  // partial shadow opacity -> dappled sunlight on tidal mud!
        0.0,
        z3,
        0.0,
        [0.14, 0.26, 0.07],
        0.34,  // warm green-gold subsurface transmission
        0.0,
        0.0,
        0.38,
        0.24,
    );

    // 54: Calcified Tide-Line Oyster & Barnacle Shells (pale chalky mineral crust)
    out[54] = make_pbr(
        [0.44, 0.42, 0.37],
        0.04,
        0.62,
        0.26,
        1.0,
        0.0,
        z3,
        0.0,
        z3,
        0.0,
        0.0,
        0.0,
        0.0,
        0.28,
    );
```

### Step A4 — Check Tall-Object Envelope Guards (Only If Height > 11.5 m)

If you later build giant redwoods, coastal sea stacks, or natural stone arches taller than `11.5 m` above local terrain:
1. Raise the `base_sdf` early-out ceiling at the top of `evaluate_body_props_ex` in `src/shaders/sdf.wgsl`.
2. In `src/shaders/bake_brick.wgsl` (`classify_sub_pages` around line 738 and `classify_pages`), raise `extra_prop` and `best_d_sph < best_max_h + 14.0` so empty-skip classification never culls bricks containing your tall tops!
3. Keep `extra_prop` tightly gated by biome/flora/altitude mask so empty sky bricks over flat plains stay `GPU_CELL_EMPTY` (fast DDA skip).

---

## 5. Worked Example B — Adding a Nested Geological Province & Biome

**Goal:** Add **Columnar Basalt Sea Cliffs & Hexagonal Organ-Pipe Outcrops** (*Natural_Objects_Nested_List_Cosmic_to_Ant.md → Geological Formations → Igneous Cliffs & Basalt Columns*) inside rocky volcanic/coastal provinces—showing how nested grouped randomness creates coherent landforms from `4 km` down to `0.1 m`.

### Multi-Scale Nesting Stack
1. **Level 1 (`4 km` province):** `geol_n` (`shift = 12u`) selects a volcanic basalt province.
2. **Level 2 (`256 m` coastal escarpment):** `esc_n` (`shift = 8u`) carves stepped cliff ledges along steep slopes near coastlines or canyon walls.
3. **Level 3 (`1.2 m` hexagonal columns):** Inside steep basalt outcrops (`voxel_spacing < 0.60`), a world-locked 2D hexagonal grid extrudes stepped vertical organ-pipe columns (`nyquist_weight(0.95, voxel_spacing)`).
4. **Level 4 (`0.04 m` cleavage joints):** In `raymarch.wgsl` (`apply_micro_surface_detail`), dark hairline fracture seams and mineral speckle enhance the baked basalt material (`mat_id = 55`) with zero extra SDF rays.

### WGSL Pattern in `src/shaders/sdf.wgsl` (`evaluate_single_body_land_only` or `evaluate_body_props_ex`)

```wgsl
/// Precision-safe 2D hexagonal column height & edge distance (returns vec2(stepped_height, edge_dist_m))
fn hex_basalt_column(u: f32, v: f32, cell_m: f32, seed: u32) -> vec2<f32> {
    let p = vec2<f32>(u, v) / cell_m;
    let s = vec2<f32>(1.0, 1.7320508);
    let h = s * 0.5;
    let a = p - s * floor(p / s + 0.5);
    let b = (p - h) - s * floor((p - h) / s + 0.5);
    let use_a = dot(a, a) < dot(b, b);
    let gv = select(b, a, use_a);
    let id_f = floor((p - gv) * 2.0 + 0.5);
    let col_h = hash2(i32(id_f.x), i32(id_f.y), seed);
    let ax = abs(gv.x);
    let ay = abs(gv.y);
    let hex_d = max(dot(vec2<f32>(ax, ay), normalize(s)), ax); // 0.0 center -> 0.5 edge
    return vec2<f32>(col_h, (0.5 - hex_d) * cell_m);
}
```

Use it inside a nested province mask (gated by `nyquist_weight(0.95, voxel_spacing)` so coarse orbital bricks see the smooth cliff band while close bricks resolve crisp stepped basalt columns):

```wgsl
    let w_hex = nyquist_weight(0.95, voxel_spacing);
    if (w_hex > 0.01 && use_split && is_basalt_cliff_province) {
        let local_uv = vec2<f32>(frac_uv.x, frac_uv.y); // wrap-safe local meters on dominant cube face
        let hc = hex_basalt_column(local_uv.x, local_uv.y, 1.15, seed + 4099u);
        // Quantized vertical steps (organ pipes) + crisp 4 cm bevel groove at hex boundary
        let step_h = (floor(hc.x * 6.0) / 6.0) * 3.8;
        let bevel = smoothstep(0.0, 0.05, hc.y);
        let d_col = (base_sdf - (step_h * bevel)) * 0.72; // Lipschitz-safe 0.72 scale!
        d = mix(d, min(d, d_col), w_hex * province_mask);
    }
```

> **CPU Alignment Rule (`src/solar_system.rs`):** Any **macro/meso elevation change (`> 2 m`)** added to `evaluate_single_body_land_only` SHOULD be mirrored in `src/solar_system.rs` (`evaluate_solar_system_sdf`) so player collision (`N` off) and benchmark landing probes (`find_sunlit_land_point_on_body`) land accurately on the surface rather than underground or floating. Fine `< 2 m` props/details in `evaluate_body_props_ex` do not need CPU mirroring.

---

## 6. Worked Example C — Multi-Distance Google Colab Visual Inspection Loop (MANDATORY)

**Never guess how a procedural object looks from math alone.** Every new object, species, or biome MUST be rendered on a real GPU via Google Colab and inspected across **multiple distances** so you verify:
1. **Far / Tier 1 (`150–400 m`):** Cohesive landscape silhouette, realistic density, zero grid repetition.
2. **Meso / Tier 2 (`25–80 m`):** Clean transition from coarse envelope into structural anatomy (trunks, arches, boulders, cliff ledges) with zero popping.
3. **Close / Tier 3 (`5–18 m`):** Crisp carved foliage porosity, rock fractures, bark furrows, believable lighting/shadows/AO, zero Swiss-cheese holes.
4. **Ant / Tier 4 (`0.5–2.5 m`):** Millimeter micro-detail (shells, mushrooms, pebbles, moss, grass tufts), zero faceted voxel artifacts or bad normals.

### Step C1 — Build a Targeted Multi-Distance Ladder Scenario in `src/profiler.rs`

Add a temporary or permanent inspection scenario in `src/profiler.rs` (modeled directly after `apply_procgen_trees_rocks_pose`) that uses **`wgsl_hash2` + `dominant_face_u32`** to lock dead-center onto a guaranteed spawned instance of your new object, then zooms smoothly across all 4 LOD bands while orbiting slightly so you see silhouette, backlit SSS, and shadow depth in a single `contact_sheet.png`:

```rust
/// Multi-Distance Visual Inspection Ladder for a new procedural object (e.g. Mangrove Stand)
/// Frame 0..N smoothly approaches 160 m (Tier 1) -> 38 m (Tier 2) -> 10 m (Tier 3) -> 1.4 m (Tier 4)
/// while orbiting 55 deg around a guaranteed spawned 16 m cell!
fn apply_procgen_mangrove_ladder_pose(
    system: &SolarSystem,
    state: &mut EngineState,
    tick: u32,
    warmup: u32,
    measure: u32,
) {
    let idx = system.find_planet_by_archetype(BodyArchetype::Habitable);
    let planet = &system.planets[idx];
    // Find a warm sunlit coastal point near sea level (adapt search helper for your target biome!)
    let (surf_pos, radial_up, sun_dir) =
        find_sunlit_land_point_on_body(system, BodyKind::Planet, idx, 0.01);
    let rel_surf = v3_sub(surf_pos, planet.position);

    // 1. Mirror sdf.wgsl `dominant_face_u32` so cell (cx, cy) matches the GPU shader bit-for-bit
    let (ax, ay, az) = (radial_up[0].abs(), radial_up[1].abs(), radial_up[2].abs());
    let face = if ay >= ax && ay >= az { 0u32 } else if ax >= az { 1u32 } else { 2u32 };
    let (base_u, base_v) = match face {
        0 => (rel_surf[0], rel_surf[2]),
        1 => (rel_surf[1], rel_surf[2]),
        _ => (rel_surf[0], rel_surf[1]),
    };
    let cx0 = (base_u / 16.0).floor() as i32;
    let cy0 = (base_v / 16.0).floor() as i32;

    // 2. Search ±4 cells for the strongest guaranteed object seed (use the EXACT seed offset from sdf.wgsl!)
    let mut best_h = -1.0_f32;
    let mut best_cell = (cx0, cy0);
    for dy in -4..=4 {
        for dx in -4..=4 {
            let h = wgsl_hash2(cx0 + dx, cy0 + dy, planet.seed.wrapping_add(3137));
            if h > best_h {
                best_h = h;
                best_cell = (cx0 + dx, cy0 + dy);
            }
        }
    }
    let jx = (wgsl_hash2(best_cell.0, best_cell.1, planet.seed.wrapping_add(3163)) - 0.5) * 4.2;
    let jy = (wgsl_hash2(best_cell.0, best_cell.1, planet.seed.wrapping_add(3181)) - 0.5) * 4.2;
    let tu = (best_cell.0 as f64 + 0.5) * 16.0 + jx as f64;
    let tv = (best_cell.1 as f64 + 0.5) * 16.0 + jy as f64;

    // 3. Project (tu, tv) onto the true planet terrain surface via 8 SDF Newton steps
    let surf_r = crate::solar_system::v3_len(rel_surf);
    let mut obj_rel = rel_surf;
    for _ in 0..8 {
        match face {
            0 => {
                obj_rel[0] = tu;
                obj_rel[2] = tv;
                let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                obj_rel[1] = if rel_surf[1] >= 0.0 { rem } else { -rem };
            }
            1 => {
                obj_rel[1] = tu;
                obj_rel[2] = tv;
                let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                obj_rel[0] = if rel_surf[0] >= 0.0 { rem } else { -rem };
            }
            _ => {
                obj_rel[0] = tu;
                obj_rel[1] = tv;
                let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                obj_rel[2] = if rel_surf[2] >= 0.0 { rem } else { -rem };
            }
        }
        let d = evaluate_solar_system_sdf(v3_add(planet.position, obj_rel), system, 0.05).distance;
        if d.abs() < 0.02 { break; }
        let u_dir = v3_norm(obj_rel);
        obj_rel = v3_add(obj_rel, v3_scale(u_dir, -d));
    }
    let obj_up = v3_norm(obj_rel);
    let obj_base = v3_add(planet.position, obj_rel);

    // 4. Logarithmic 4-tier distance ladder across Pass 2 keyframes (160 m -> 1.4 m!)
    //    Keyframes at u = 0.0, 0.33, 0.66, 1.0 land right on Tier 1 (~160m), Tier 2 (~34m), Tier 3 (~7m), Tier 4 (~1.4m)!
    let u = if tick < warmup {
        0.0
    } else {
        ((tick - warmup) as f64 / measure.saturating_sub(1).max(1) as f64).clamp(0.0, 1.0)
    };
    let dist = 160.0 * (1.4 / 160.0_f64).powf(u);
    let ang = -0.35 + u * 0.95; // gentle 55-deg orbit showing sun-lit + shadow side
    let horiz_sun = v3_norm(v3_sub(sun_dir, v3_scale(obj_up, v3_dot(sun_dir, obj_up))));
    let side = v3_norm(v3_cross(obj_up, horiz_sun));
    let cam_dir = v3_norm(v3_add(v3_scale(horiz_sun, ang.cos()), v3_scale(side, ang.sin())));

    let cam_h = (dist * 0.32).clamp(0.65, 55.0);
    let mut pos = v3_add(v3_add(obj_base, v3_scale(cam_dir, dist)), v3_scale(obj_up, cam_h));
    let ground_d = evaluate_solar_system_sdf(pos, system, 0.02).distance;
    if ground_d < 0.55 {
        pos = v3_add(pos, v3_scale(obj_up, 0.55 - ground_d));
    }
    // Aim higher at far distance (full canopy), lower at ant distance (prop roots & shells)
    let aim_h = 2.8 * (1.0 - u) + 0.55 * u;
    let look_target = v3_add(obj_base, v3_scale(obj_up, aim_h));
    let look_dir = v3_norm(v3_sub(look_target, pos));

    state.position = pos;
    state.orientation = quat_look_at(look_dir, obj_up);
    state.velocity = [0.0, 0.0, 0.0];
    state.player_scale = (dist * 0.12).clamp(0.05, 25.0);
    state.speed_multiplier = 1.0;
    state.hold_duration = 0.0;
    state.nav_frame = detect_nav_frame(pos, system, NavFrame::Space);
    state.planet_aligned = true;
    state.last_horiz_fwd = look_dir;
    state.surface_distance = cam_h;
}
```

**Built-in ProcGen Isolation Scenarios Already Ready to Run:**
- `13_procgen_macro_orbital` — Orbital continents, craters, oceans, rings, clouds (`1,800 km → 90 km`)
- `14_procgen_meso_biomes` — Biome transitions, dune seas, canyons, mountains (`2,600 m → 220 m`)
- `15_procgen_trees_rocks` — Multi-species trees, branches, porous canopies, boulders (`15.5 m → 7.2 m`)
- `16_procgen_micro_ground` — Ant-scale turf, pebbles, grass tufts, bark/sand micro-detail (`2.5 m → 0.15 m`)

### Step C2 — Run Real GPU Renders on Google Colab

1. **Always validate shaders locally FIRST** (catches WGSL syntax/type errors in 2 seconds before waiting on Colab):
   ```bash
   cargo test --quiet && cargo test --features debug_vis --quiet
   ```
   *(On Windows PowerShell, use `;` instead of `&&` and check `$LASTEXITCODE`.)*
2. **Push your branch to GitHub** (Colab pulls the branch specified by `--ref`).
3. **Check Colab GPU worker health**, then run **your targeted scenarios** at crisp `1920x1080` (`--scale 1.00`) or fast iteration `1280x720` (`--scale 0.75`), outputting to `/tmp/colab_inspect` so you never pollute the git workspace:

   - **GitHub Transport (AI Studio / Linux / macOS / Windows):**
     ```bash
     python3 tools/colab_github_client.py --health

     # Fast multi-distance visual + debug capture on targeted ProcGen scenarios
     # Note: put client flags (--ref, --cleanup, --out-dir) BEFORE `--`, and pass exact commit SHA for --ref (see PG-005, PG-007).
     python3 tools/colab_github_client.py \
       --ref <exact_short_sha> \
       --cleanup \
       --out-dir /tmp/colab_inspect \
       -- \
       --scenarios 13,14,15,16 \
       --mode full \
       --debug-views auto \
       --debug-moments 3 \
       --resolution 1920x1080 \
       --scale 1.00
     ```
   - **Google Drive Transport (Local Windows PowerShell):**
     ```powershell
     .\colab_drive_run.ps1 --transport drive --health
     .\colab_drive_run.ps1 --transport drive --scenarios '13,14,15,16' --mode full --debug-views auto --debug-moments 3 --resolution 1920x1080 --scale 1.00 --out-dir colab_artifacts
     ```

   > **Tip — Custom Debug Views for ProcGen Inspection:** You can pass explicit debug view IDs to inspect normal smoothness, brick error, and prop segmentation directly (use **full string IDs**, not bare numbers — see `PG-007` in [PROCGEN_BUGS.md](PROCGEN_BUGS.md)):
   > `--debug-views mode_2_pixel_ratio,mode_8_normals,mode_10_brick_error,mode_21_prop_ids,mode_23_layer_lod`
   > - `2` (`MODE_2_PIXEL_RATIO`): verifies True `≤ 1 px/sample` (target **green** across the frame)
   > - `8` (`MODE_8_NORMALS`): reveals SDF gradient tearing, blocky voxel stairs, or Lipschitz violations instantly
   > - `10` (`MODE_10_BRICK_ERROR`): verifies baked brick SDF matches true analytical SDF (target **dark blue**)
   > - `21` (`MODE_21_PROP_IDS`): shows crisp color-coded segmentation of your new `prop_id`s
   > - `23` (`MODE_23_LAYER_LOD`): confirms which Nyquist tier is active at each distance

### Step C3 — Visual & Metric Inspection Checklist

Open `/tmp/colab_inspect/<scenario>/contact_sheet.png`, `debug_matrix.png`, and `/tmp/colab_inspect/report.json` and inspect critically:

- [ ] **Silhouette & Realism at Every Distance:** Does it look like a photograph of real nature at Tier 1 (far), Tier 2 (meso), Tier 3 (close), and Tier 4 (ant)? Are silhouettes organic and asymmetric rather than smooth spheres/cones/cylinders?
- [ ] **Seamless LOD Continuity:** Compare adjacent frames in `contact_sheet.png` as the camera zooms in. Does the Tier 1 envelope smoothly refine into Tier 2/3/4 without sudden popping, floating chunks, or disappearing canopies?
- [ ] **No Swiss-Cheese Carving or Voxel Dust:** Look closely at foliage edges, branch tips, and thin arches. If tiny detached speckles appear, increase the `nyquist_weight` feature width or reduce carve amplitude near tips.
- [ ] **Material & Lighting Believability:** Check `contact_sheet.png` for neon/oversaturated plastic colors (darken linear RGB if too bright), harsh shadow self-hits, or flat plastic highlights (raise roughness to `0.80–0.94` for matte organic surfaces).
- [ ] **Normal & SDF Health (`debug_matrix.png` + `report.json`):**
  - `bad_normal_frac == 0.0000`
  - `MODE_8_NORMALS` smooth and continuous without banding/tearing
  - `MODE_10_BRICK_ERROR` dark blue (if bright red/yellow, reduce SDF gradient multiplier toward `0.62–0.72`)
  - `MODE_2_PIXEL_RATIO` predominantly green (`≤ 1.0 px/sample`)
  - Frame time (`total_ms`) and brick bake time (`bake_ms`) stay healthy with no runaway atlas exhaustion (`atlas_peak_used < 786,432`).
- [ ] **Iterate:** Never settle for a "first compile". Plan **2–3 visual Colab iterations** per major biome or object family—refining silhouettes, grouping, material roughness/SSS, and Nyquist transitions until every distance looks genuinely lifelike!

---

## 7. Common Pitfalls & Pre-Push Verification Checklist

### Top 8 Pitfalls to Avoid
1. **WGSL Reserved Keywords:** NEVER name WGSL variables, parameters, or struct fields `meta`, `ref`, `self`, `type`, `mod`, `filter`, `input`, `output`, `target`, `sample`, or `partition` (`naga` rejects them—use `lmeta`, `p_ref`, `mat_kind`, etc.).
2. **Forgetting the `prop_id` Clamp in `classify_brick_material_id`:** `prop_id` is clamped at `18.0` until you update it—new `prop_id >= 19.0` will silently render as mushrooms (`18.0`) if you forget!
3. **Unscaled Warped/Carved SDFs:** Returning `length(q) - r + noise` without `* 0.62..0.78` breaks Lipschitz continuity, causing ray overshoot, black holes, and red `MODE_10_BRICK_ERROR`.
4. **Raw `f32` World Positions for Fine Noise:** Causes swimming/blocky jitter on planetary surfaces. Always use `value_noise_pow2_ge1`, `value_noise_pow2_lt1`, and `prop_cell_2d_ge1`.
5. **Baking Sub-Nyquist Thin Geometry:** Baking `5 mm` grass blades or `3 cm` twigs at `s = 0.25 m` produces floating static noise. Gate strictly with `nyquist_weight(width_m, voxel_spacing)`.
6. **Tall Props Clipped by Empty-Space Classification:** Props taller than `11.5 m` above `base_sdf` require raising the early-out ceiling in `evaluate_body_props_ex` and `extra_prop` in `bake_brick.wgsl`.
7. **Passing `1e9` into `smin_poly(...)` or 3D-slicing cluster masks:** On NVIDIA L4 / Vulkan SPIR-V, `smin_poly(1e9, d_lobe, k)` can trigger fast-math box artifacts (`PG-001`)—always initialize from the first lobe directly (`if (li == 0u)`). Always evaluate cluster masks at `p_proj` (`PG-003`) and gate vertical bounds cleanly using `ground_alt` (`PG-002`).
8. **Workspace Clutter & Secrets:** Always delete temporary `colab_artifacts*` directories after inspecting (or write to `/tmp/colab_inspect`). NEVER commit `.github_token`, `.env`, `.gdrive_credentials.json`, `.gdrive_token.json`, `colab_artifacts*`, or `run_artifacts*`.

### Bug Documentation Rule (Required for Future Work)
Whenever you discover a rendering artifact, SDF/LOD bug, golden-reference mismatch, or Colab tooling failure—whether fixed immediately or deferred—**document it in [PROCGEN_BUGS.md](PROCGEN_BUGS.md)** with its status, symptom, root cause, affected files/commits, and applied or potential fix.

### Pre-Push Checklist (Every Iteration)
- [ ] `cargo test --quiet` passes (`naga` validates production WGSL).
- [ ] `cargo test --features debug_vis --quiet` passes (`naga` validates debug WGSL + scenario suite).
- [ ] Multi-distance Google Colab GPU images inspected (`contact_sheet.png` + `debug_matrix.png` + `report.json`) with `bad_normal_frac == 0.0000` and clean Tier 1 → Tier 4 visual progression.
- [ ] Any newly discovered bugs or tooling issues logged in [PROCGEN_BUGS.md](PROCGEN_BUGS.md).
- [ ] Temporary artifacts cleaned up (`git status` shows ONLY intended source/doc files).
