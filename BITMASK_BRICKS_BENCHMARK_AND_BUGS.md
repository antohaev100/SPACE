# Bitmask Bricks (`exp/bitmask-bricks`) — Tesla T4 Benchmark & Known Bugs

**Hardware / Settings:** NVIDIA Tesla T4 (Vulkan, driver `580.82.07`), `1280×720`, `scale=1.0`, `mode=full`, `debug-views=auto`, `debug-moments=1`.  
**Before:** `exp/directional-rails` (`f248807`)  
**After:** `exp/bitmask-bricks` (`48b226e`)

---

## 1. Before vs After Performance Results

### Headline Metrics

| Scenario | Before FPS (`f248807`) | After FPS (`48b226e`) | FPS Delta | Before GPU (ms) | After GPU (ms) | Before Raymarch (ms) | After Raymarch (ms) | Raymarch Delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `03_planet_look_surface` | 17.24 | **18.42** | **+6.9%** | 56.92 | **53.25** (-6.4%) | 17.46 | **11.03** | **-36.8%** |
| `06_planet_fly_low_slow` | 17.28 | **19.19** | **+11.0%** | 56.82 | **51.07** (-10.1%) | 22.27 | **14.01** | **-37.1%** |
| `19_rail_static_mangrove` | 17.13 | **18.74** | **+9.4%** | 57.23 | **52.37** (-8.5%) | 19.71 | **14.44** | **-26.8%** |

### GPU Pass Breakdown & Streaming Metrics

| Scenario | Metric | Before (`f248807`) | After (`48b226e`) | Delta |
|---|---|---:|---:|---:|
| **`03_planet_look_surface`** | `raymarch` (ms) | 17.46 | 11.03 | -6.43 ms (-36.8%) |
| | `bake_bricks` (ms) | 10.45 | 14.51 | +4.05 ms (+38.8%) |
| | `propagate_rails` (ms) | 27.74 | 26.42 | -1.32 ms (-4.8%) |
| | `update_pointers` (ms) | 0.86 | 0.89 | +0.03 ms |
| | `bricks_baked_total` | 307,077 | 321,105 | +14,028 |
| | `bricks_freed_total` | 105,816 | 327,962 | +222,146 (eviction storm — see Bug #1) |
| | `atlas_used_end` | 367,112 | 119,176 | -247,936 |
| **`06_planet_fly_low_slow`** | `raymarch` (ms) | 22.27 | 14.01 | -8.26 ms (-37.1%) |
| | `bake_bricks` (ms) | 8.96 | 11.98 | +3.01 ms (+33.6%) |
| | `propagate_rails` (ms) | 24.65 | 24.09 | -0.55 ms (-2.2%) |
| | `update_pointers` (ms) | 0.55 | 0.58 | +0.03 ms |
| | `bricks_baked_total` | 243,303 | 250,573 | +7,270 |
| | `bricks_freed_total` | 69,765 | 185,806 | +116,041 (eviction storm — see Bug #1) |
| | `atlas_used_end` | 368,293 | 213,876 | -154,417 |
| **`19_rail_static_mangrove`** | `raymarch` (ms) | 19.71 | 14.44 | -5.28 ms (-26.8%) |
| | `bake_bricks` (ms) | 3.82 | 3.74 | -0.08 ms (-2.0%) |
| | `propagate_rails` (ms) | 32.74 | 33.23 | +0.49 ms (+1.5%) |
| | `update_pointers` (ms) | 0.53 | 0.54 | +0.01 ms |
| | `bricks_baked_total` | 200,989 | 218,884 | +17,895 |
| | `bricks_freed_total` | 61,003 | 111,287 | +50,284 |
| | `atlas_used_end` | 239,190 | 174,129 | -65,061 |

### System / Memory Summary

- **VRAM Used (Peak):** `1163 MB` (Before) → **`1137 MB`** (After, **-26 MB**)
- **Host RAM RSS:** `342 MB` (Before) → **`334 MB`** (After)
- **CPU Frame Time:** `0.60–0.67 ms` (Before) → `0.55–0.60 ms` (After)
- **Key Takeaway:** Raymarching dropped by **27–37%** across all three scenarios. Total FPS gains (+6.9% to +11.0%) are currently dampened by `propagate_rails` (24–33 ms on T4, unchanged by this branch) and by extra `bake_bricks` work (+3–4 ms on `03` and `06`) caused by Bug #1's slab eviction churn.

---

## 2. Bugs Found (To Fix Later)

### Bug #1 — Large Slab Pool Exhaustion & Continuous Sub-Page Eviction Storm (Verified Root Cause)

- **Symptoms:**
  - Massive brick eviction churn on `03` (`freed=327,962`, `atlas_used_end=119,176` vs `367,112` baseline) and `06` (`freed=185,806`, `atlas_used_end=213,876` vs `368,293` baseline).
  - Inflates `bake_bricks` by +3.0 to +4.0 ms/frame because evicted sub-pages keep getting re-allocated and re-baked.
- **Root Cause:**
  - `compute_exposed_word_from_neighbors` (`src/shaders/sdf.wgsl:171`) marks all 6 outer faces of an `8×8×8` brick as exposed because neighbor-brick occupancy is not queried. A fully solid boundary brick (`brick_max_d >= -voxel_spacing`, kept by `src/shaders/bake_brick.wgsl:1012`) therefore has `8^3 - 6^3 = 296` exposed voxels (and a 7/8-solid brick has `268`).
  - `SMALL_SLAB_WORDS` is only **`256`** (`src/clipmap.rs:37`, `src/shaders/sdf.wgsl:91`), so almost every solid/boundary terrain brick overflows the small slab tier and allocates from the large slab tier (`LARGE_SLAB_COUNT = 65,536`, counter `alloc_state[118]`).
  - As soon as `alloc_state[118] < 8,192`, `evict_offscreen_sub_pages` (`src/shaders/bake_brick.wgsl:268`) fires on **every frame**, aggressively evicting off-frustum and `too_fine` sub-pages.
- **Proposed Fix:**
  - Raise `SMALL_SLAB_WORDS` from `256` to **`320`** (comfortably above the `296` outer-shell worst case) in both `src/clipmap.rs` and `src/shaders/sdf.wgsl`.
  - Keep total payload pool VRAM constant (~448 MiB), e.g. `SMALL_SLAB_COUNT = 262_144` (320 MiB) + `LARGE_SLAB_COUNT = 65_536` (128 MiB), and update `LARGE_SLAB_BASE_OFFSET = SMALL_SLAB_COUNT * SMALL_SLAB_WORDS` and eviction thresholds accordingly.

---

### Bug #2 — Pale Blue-Grey Cutouts & Valley Floor Ribbon (`03_planet_look_surface` & `06_planet_fly_low_slow`)

- **Symptoms (Verified visually & via exact RGBA pixel inspection on `after_t4` vs `before_t4`):**
  - **`03_planet_look_surface/contact_sheet.png`:**
    - `T045`: Right-edge strip (`x=459..479`, 1-frame right-pan band) renders as flat pale blue-grey `rgb(110, 144, 165)` across foreground grass and hills with a sharp vertical cutoff at `x=459`.
    - `T051`: Two rectangular pale blue-grey cutouts behind the foreground pine tree plus ragged missing right side.
    - `T057`: Two horizontal pale blue-grey cutouts even on the upper-left slope that was already visible in `T045`.
    - `T089`: Right-side stair-stepped coarse hillside has the exact same stair-stepped silhouette as `before_t4`, but renders pale blue-grey `rgb(104..112, 139..153, 164..166)` instead of green grass `rgb(59..76, 67..86, 33..42)`.
  - **`06_planet_fly_low_slow/contact_sheet.png` & `debug_matrix.png`:**
    - `T025..T069`: Horizontal pale blue-grey ribbon `rgb(96..103, 126..132, 145..146)` along the valley floor where `before_t4` renders solid green grass `rgb(61..77, 70..101, 35..42)`.
    - In `06/debug_matrix.png`, those exact valley-floor blocks show as **dark green** in `MODE_1_LOD_LEVEL` (coarse LOD), **flat olive-green** (`r_up`) in `MODE_8_NORMALS`, and **bright red** in `MODE_10_BRICK_ERROR` — indicating a `saw_solid` / `GPU_CELL_SOLID` / `GPU_PAGE_SOLID` coarse fallback hit rather than a normal surface brick hit.
  - **`19_rail_static_mangrove`:** Visually clean (no blue-grey cutouts observed).
- **Where to Investigate:**
  1. Check `03/debug_matrix.png` (before vs after) alongside `06/debug_matrix.png`.
  2. Check `src/shaders/raymarch.wgsl` around line 2550 (`hit_brick_idx == 0xFFFFFFFFu` -> `evaluate_body_material`) and `src/shaders/sdf.wgsl:2052-2060` (`is_ocean_hit` threshold when `hit_voxel > 20.0` or `d_sphere <= ocean_lvl + 0.35`) to see why coarse solid hits shade as pale blue-grey / water-like instead of green terrain.
  3. Check why fine bricks were missing in those exact regions in the first place — likely coupled to Bug #1's eviction storm (evicting recently-allocated sub-pages before/during panning) and/or `deferred_clipmap` -> `cs_raymarch_tail_slim` handling in `src/shaders/raymarch_primary_slim.wgsl` (`lines 998–1030, 1239–1286`).

---

### Bug #3 — Three Pure-Black Rectangular Holes on Upper Mountain Ridge (`06_planet_fly_low_slow/debug_matrix.png`)

- **Symptoms:**
  - In `after_t4/06_planet_fly_low_slow/debug_matrix.png`, three rectangular blocks on the upper mountain ridge render **pure black** (`hit_surface == false`, rays passed straight through the mountain into space).
  - In `before_t4/06_planet_fly_low_slow/debug_matrix.png`, those exact three rectangles were **dark green** coarse blocks (and the top-right one protruded slightly above the ridge).
  - Note that `raymarch_debug.wgsl` does not use the prepass or directional rails, isolating this bug to brick baking/pruning or primary clipmap traversal.
- **Where to Investigate:**
  1. `src/shaders/raymarch_debug.wgsl:1333–1431` (and compare against `raymarch_primary_slim.wgsl`): When `cell_val == GPU_CELL_SOLID` (line 1366), it sets `saw_solid = true; solid_level = k;` and continues to coarser `k+1`. If `k+1` is `GPU_PAGE_EMPTY`, `GPU_CELL_EMPTY`, or a bitmask brick that misses, `handled_by_clipmap = true` causes `saw_solid` to be discarded and the ray tunnels out into space.
  2. `src/shaders/bake_brick.wgsl:1009–1025`: Verify whether bricks with `d > 0.0` at all `8×8×8` voxel centers (or edge-case sub-voxel surfaces) are being pruned to `GPU_CELL_EMPTY` differently from the old R8Snorm distance field, or whether `reclaim_sub_pages` / `evict_offscreen_sub_pages` leaves transient holes.
