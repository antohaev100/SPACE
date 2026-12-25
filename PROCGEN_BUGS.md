# Procedural Generation & Tooling Bug Log (`PROCGEN_BUGS.md`)

> **Agent Playbook:** [PROCGEN_AGENT_GUIDE.md](PROCGEN_AGENT_GUIDE.md)
> **Design & Realism Spec:** [ProcGen_spec.md](ProcGen_spec.md)

This document tracks **bugs, artifacts, and tooling issues** discovered during procedural generation development and Google Colab GPU visual verification—along with root causes, fixes applied, and open potential fixes for later inspection.

> **For AI Agents:** Whenever you encounter a shader artifact, rendering glitch, LOD transition bug, golden-ref mismatch, or Colab tooling issue while working in the ProcGen loop, **append an entry here** (status, symptom, root cause, affected files/commits, and fix or potential fix).

---

## Summary Table

| ID | Status | Category | Short Description | Commit / File |
| --- | --- | --- | --- | --- |
| PG-001 | Fixed | WGSL / L4 GPU | `var d_canopy = 1e9;` into `smin_poly(...)` creates giant box artifacts on NVIDIA L4 | `bd9c7a4` (`src/shaders/sdf.wgsl`) |
| PG-002 | Fixed | SDF / Clipping | Hard `sea_alt < 6.0` ceiling slices mangrove canopies flat on top | `d5218f8` (`src/shaders/sdf.wgsl`) |
| PG-003 | Fixed | SDF / Grouping | 3D `cove_n` evaluated at `p` instead of `p_proj` slices props into horizontal slats | `17db3a4` (`src/shaders/sdf.wgsl`) |
| PG-004 | Fixed | Materials | Basin rock fallback (`mat 4`) overrides wet tidal beach sand (`mat 37`) up to `~20 m` above sea level | `e02267c` (`src/shaders/sdf.wgsl`) |
| PG-005 | Fixed | Colab Tooling | `colab_github_worker.py` now prefers `origin/<ref>` instead of stale local branch | `e85f6b0` (`tools/colab_github_worker.py`) |
| PG-006 | Open | Colab Tooling | Dirty local files (e.g. removed `perf_results/latest.json`) block `git checkout` on Colab worker | `tools/colab_github_worker.py` |
| PG-007 | Documented | CLI UX | `--debug-views` rejects numeric IDs and `--out-dir` after `--` is forwarded to `perf_bench` | `tools/colab_github_client.py` / `perf_bench` |
| PG-008 | Open | Test Harness | `15_procgen_trees_rocks` fails `vis` gate only due to stale golden reference diff (`diff_mean: 0.140`) | `golden_refs/` on Colab |
| PG-009 | Fixed | SDF / Lipschitz | Hex basalt `floor()` step seams showed red `MODE_10_BRICK_ERROR` | `01af5a7` (`src/shaders/sdf.wgsl`) |
| PG-010 | Fixed | Lighting / Material | Added zero-ray basalt cleavage detail & brightened slot `55` to weathered slate-grey (`[0.23, 0.24, 0.26]`) | `3c2fab7` (`src/renderer.rs`, `src/shaders/raymarch.wgsl`) |
| PG-011 | Fixed | Scenarios / Biomes | Added `19_procgen_volcanic` (`arch == 4u`) and `20_procgen_canyon` (`arch == 1u`) inspection scenarios | `src/profiler.rs`, `src/bin/perf_bench.rs` |
| PG-012 | Fixed | Materials | Expanded `MATERIALS_PER_BODY` from `64` to `128` (0 brick VRAM cost; slots `58..127` free) | `src/renderer.rs`, `src/shaders/` |
| PG-013 | Suggestion | Hygiene | Minor compiler warnings: dead `system_material_key` and unused deps (`png`, `pollster`, `wgpu`) | `src/renderer.rs`, `Cargo.toml` |
| PG-014 | Fixed | Realism / SDF | Added elbow bend, side stub & flutes to driftwood and angular/porous carving to coral | `src/shaders/sdf.wgsl` |
| PG-015 | Fixed | Volcanic / Polish | Widened/bulged hornito fumaroles, raised vent core, replaced hard `v_field` cutoff & bumped warmup to 12 | `src/shaders/sdf.wgsl`, `src/profiler.rs` |
| PG-016 | Partial | SDF / Slopes | Steep dune slopes tilt hoodoo caprocks when `hp.y = base_sdf`; softened strata & thicker caprock | `src/shaders/sdf.wgsl` |
| PG-017 | Fixed | Desert Terrain | Softened `i == 5u` knife-edge & `i == 8u` sand ripple slope to reduce `MODE_10_BRICK_ERROR` | `src/shaders/sdf.wgsl` |
| PG-018 | Fixed | Debug View | `raymarch_debug.wgsl` now binds `material_buf` (`@binding(12)`) + `level_metas` uniform; glacial seracs (`mat 61`) render icy-blue in `MODE_13_ALBEDO` (`job #89`) | `e85f6b0`, `3c2fab7` (`src/shaders/raymarch_debug.wgsl`, `src/renderer.rs`) |
| PG-019 | Open | Clipmap / Swoop | Ultra-fast orbit→ant swoop outruns brick streaming, showing blocky `UNINIT` coarse patches (confirmed at 1080p by `anomaly_analyzer.py`, `job #87`) | `09`, `11`, `12` swoop runs (`job #85`, `#87`) |
| PG-020 | Fixed | Backdrop / Flicker | Removed flickering procedural pinpoint background star layers from `deep_space_backdrop` in main & debug shaders | `e85f6b0` (`src/shaders/raymarch.wgsl`, `src/shaders/raymarch_debug.wgsl`) |

---

## Detailed Entries

### PG-001 — `var d_canopy = 1e9;` in `smin_poly` loop causes giant box artifacts on NVIDIA L4
- **Status:** **Fixed** (`bd9c7a4`)
- **Symptom:** In `17_procgen_mangrove` (`job #47`–`#49`, `#51`), certain `16 m` mangrove cells rendered as giant solid green axis-aligned boxes (`12×12×6 m` or `15.2×15.2×11.2 m`) sitting in the water, with `MODE_10_BRICK_ERROR` dark blue (meaning the artifact was in the analytical SDF evaluated on the GPU, not brick quantization).
- **Root Cause:** Initializing `var d_canopy = 1e9;` and feeding it into `smin_poly(d_canopy, d_lobe, k)` inside a `for` loop triggered fast-math `mix(1e9, d_lobe, 1.0)` overflow/artifact behavior on NVIDIA L4 / Vulkan SPIR-V.
- **Evidence:** Removing the `1e9` + `smin_poly` canopy loop (`job #50` / `17db3a4`) immediately removed all boxes. Restoring the exact multi-lobe carved canopy with lobe-0 initialization (`job #52` / `bd9c7a4`) kept all boxes **100% gone** (`46.2 FPS`, `bake=3.266ms`, crisp `MODE_8_NORMALS`).
- **Fix Applied:** Initialize `d_canopy` directly from the first lobe (`if (li == 0u) { d_canopy = d_lobe; } else { d_canopy = smin_poly(d_canopy, d_lobe, max(0.22 * w_stand, 0.02)); }`). Never pass `1e9` into `smin_poly(...)` in WGSL.
- **Files:** `src/shaders/sdf.wgsl`, `PROCGEN_AGENT_GUIDE.md`

### PG-002 — Hard `sea_alt < 6.0` ceiling slices mangrove canopies flat on top
- **Status:** **Fixed** (`d5218f8`)
- **Symptom:** In `17_procgen_mangrove` (`job #50`), distant mangrove crowns appeared bowl-shaped / sliced flat at `6.0 m` above sea level.
- **Root Cause:** `is_coastal_marsh` gated on `sea_alt < 6.0` (the voxel's altitude above sea level), which clipped crowns whose `trunk_h + crown_r` exceeded `6.0 m`.
- **Fix Applied:** Gate shoreline spawning on `ground_alt = (d_sphere - base_sdf) - ocean_lvl` (terrain/water elevation directly beneath the point: `-0.45 .. 4.5 m`) and raise the vertical voxel guard to `sea_alt < 11.2`.
- **Files:** `src/shaders/sdf.wgsl`

### PG-003 — 3D `cove_n` evaluated at `p` creates horizontal slat cuts across props
- **Status:** **Fixed** (`17db3a4`)
- **Symptom:** In `17_procgen_mangrove` (`job #49`), vertical slices of mangrove cells toggled on/off horizontally whenever the 3D noise `cove_n(p)` crossed its threshold across `p.y`.
- **Root Cause:** `cove_n` used `body.cam_frac_1m.xyz + p` (3D world position) instead of the ground-projected point `p_proj`.
- **Fix Applied:** Evaluate `cove_n` at `body.cam_frac_1m.xyz + p_proj` so the cluster mask is vertically invariant for each tree.
- **Files:** `src/shaders/sdf.wgsl`

### PG-004 — Dark grey basin rock (`mat 4`) overrides wet tidal beach sand (`mat 37`)
- **Status:** **Fixed** (`e02267c`)
- **Symptom:** Tropical coastal shorelines (`0..20 m` above sea level) rendered as flat dark grey rock (`mat 4`) instead of damp tidal sand/mud (`mat 37`).
- **Root Cause:** In `classify_brick_material_id`, the check `if (terrain_elev < ocean_lvl + max_h * 0.008)` ran *before* the wet tidal beach sand check, and on a planet with `max_h ≈ 2500 m`, `0.008 * max_h = 20 m`.
- **Fix Applied:** Check wet tidal beach sand/mud (`mat 37`) *before* the basin fallback when `wetness > 0.5 && ocean_frac > 0.05 && terrain_elev >= ocean_lvl - 0.5 && terrain_elev < ocean_lvl + 8.5`.
- **Files:** `src/shaders/sdf.wgsl`

### PG-005 — `colab_github_worker.py` checks out stale local branch for `--ref main`
- **Status:** **Open** (workaround active)
- **Symptom:** Submitting a Colab job with `--ref main` checked out an older local `main` commit (`7b57304`) instead of the latest pushed `origin/main` commit.
- **Root Cause:** In `tools/colab_github_worker.py` (`execute_run`, lines ~321–344), when `ref` is provided the worker runs `git fetch --all --tags` followed by `git checkout <ref>`, which succeeds on a stale local branch without fast-forwarding or resetting to `origin/<ref>`.
- **Current Workaround:** Always pass an exact commit SHA (`--ref <short_sha>`).
- **Potential Fix:** After `git fetch --all --tags`, check if `origin/<ref>` exists and run `git checkout -B <ref> origin/<ref>` (or `git checkout --detach origin/<ref>`), falling back to `git checkout <ref>` only for tags/SHAs.
- **Files:** `tools/colab_github_worker.py`

### PG-006 — Dirty tracked files block `git checkout` on Colab worker
- **Status:** **Open** (workaround active)
- **Symptom:** `job #45` failed at `git_checkout` with exit code `128`: `Your local changes to the following files would be overwritten by checkout: perf_results/latest.json` (after `perf_results/*.json` was removed in `a223732`).
- **Root Cause:** Prior benchmark runs on Colab modify tracked output files locally, and `execute_run` in `tools/colab_github_worker.py` does not clean or restore them before switching commits.
- **Current Workaround:** Run `!git -C /content/SPACE checkout -- perf_results/latest.json` (or `!rm -f /content/SPACE/perf_results/latest.json`) in Colab once.
- **Potential Fix:** Add an optional/guarded cleanup of known generated files (or `git checkout --force <ref>`) inside `execute_run` before checkout when running in the ephemeral Colab workspace.
- **Files:** `tools/colab_github_worker.py`

### PG-007 — `colab_github_client.py` / `perf_bench` CLI flag gotchas
- **Status:** **Documented**
- **Symptoms:**
  1. `--debug-views 2,8,10,21,23` fails with `Error: Unknown debug view ID: '2'`.
  2. `--out-dir colab_artifacts` placed after client args without `--` fails inside `perf_bench` with `Error: Unknown argument: --out-dir`.
- **Root Cause:** `perf_bench` expects full string debug view IDs (e.g. `auto` or `mode_2_pixel_ratio,mode_8_normals,...`), and `colab_github_client.py` forwards trailing positional args to `perf_bench`.
- **Fix / Usage:** Pass client flags (`--ref`, `--cleanup`, `--out-dir`) **before** `--`, and pass `perf_bench` flags (`--scenarios`, `--debug-views auto`, ...) **after** `--`.
- **Files:** `tools/colab_github_client.py`, `src/bin/perf_bench.rs`

### PG-008 — `15_procgen_trees_rocks` `vis=fail` due to stale golden reference
- **Status:** **Open**
- **Symptom:** `job #46` reported `[FAIL] 15_procgen_trees_rocks | vis=fail solid=0 flicker=0 t_delta=0.034 | dbg=pass views=4 bad_nrm=0.0000`.
- **Root Cause:** `diff_mean: 0.1401` (`diff_max: 0.6667`) against an older golden reference in Colab's `golden_refs/` directory; visual inspection of `contact_sheet.png` showed crisp, artifact-free boreal conifers and terrain.
- **Potential Fix:** Regenerate/update `golden_refs/` on Colab once the current ProcGen baseline is accepted.
- **Files:** Colab `golden_refs/` (not tracked in git)

### PG-009 — Hex basalt bevel/step seams show red `MODE_10_BRICK_ERROR`
- **Status:** **Fixed** (`01af5a7`)
- **Symptom:** In `18_procgen_basalt` (`job #54` and `job #55`), `MODE_10_BRICK_ERROR` showed red seams on the hexagonal organ-pipe basalt column sides/grooves.
- **Root Cause:** `q_steps = (floor(hc.x * 5.0) + 1.0) / 5.0` jumped discontinuously at `hc.y == 0` between adjacent columns, violating Lipschitz continuity inside baked bricks.
- **Fix Applied:** Replaced the heightfield grid with a true Euclidean analytical 7-hex-prism SDF (`sd_hex_prism_y`, `01af5a7`). In `job #56`, `MODE_10_BRICK_ERROR` is **solid dark blue** across every basalt column and `MODE_8_NORMALS` shows crisp flat hexagonal faces (`48.7 FPS`, `bake=2.851ms`).
- **Files:** `src/shaders/sdf.wgsl`

---

## Findings, Improvements & Suggestions

### PG-010 — Vertical basalt faces appear very dark on shadow side
- **Status:** **Partial** (material brightened + sunlit orbit applied)
- **Finding:** In `18_procgen_basalt` (`job #57`), linear albedo `[0.115, 0.120, 0.128]` still read near-black on sun-away vertical faces in `contact_sheet.png`.
- **Improvement Applied:** Raised slot `55` to `[0.145, 0.150, 0.160]` (`roughness: 0.82`) and shifted `18_procgen_basalt` to stay strictly on the sunlit arc (`ang = -0.25 .. 0.40`, `dist = 28 → 12.5 m`).
- **Suggestion:** Add lightweight zero-ray vertical cleavage striation / mineral speckle in `raymarch.wgsl` (`apply_micro_surface_detail`) keyed to `mat_id == 55u` so hexagonal columns show crisp geological texture up close.

### PG-011 — Add archetype-specific benchmark scenarios (Volcanic & Arid Canyon)
- **Status:** **Suggestion**
- **Finding:** Both `17_procgen_mangrove` and `18_procgen_basalt` inspect coastal lagoons on the `Habitable` planet (`arch == 0u`). The basalt outcrops also trigger on `arch == 4u` (volcanic worlds), which hasn't been visually inspected up close yet.
- **Suggestion:** Add `19_procgen_volcanic` (inspecting basalt organ pipes, pahoehoe lava, and sulfur crust on `arch == 4u`) and `20_procgen_canyon` (stratified red sandstone mesas & columnar cacti on `arch == 1u`).

### PG-012 — Expand `MATERIALS_PER_BODY` from `64` to `128`
- **Status:** **Fixed**
- **Finding:** After adding Mangroves (`52–54`), Columnar Basalt (`55`), Driftwood (`56`), and Coral Boulders (`57`), only 6 slots remained free in `MATERIALS_PER_BODY = 64`. The `rgba8snorm` brick atlas already encodes `mat_id` as `f32(mat_id) / 127.0`.
- **Fix Applied:** Raised `MATERIALS_PER_BODY` to `128` in `src/renderer.rs` and `src/shaders/sdf.wgsl`, and raised the `fetch_baked_mat_id` clamp from `63u` to `127u` in `src/shaders/raymarch.wgsl`. Zero brick atlas VRAM increase; slots `58..127` (70 slots) are now free.
- **Files:** `src/renderer.rs`, `src/shaders/sdf.wgsl`, `src/shaders/raymarch.wgsl`

### PG-013 — Minor compiler & Cargo warnings
- **Status:** **Suggestion**
- **Finding:** `cargo test` emits a dead-code warning for `system_material_key` (`src/renderer.rs:1310`) and unused-dependency warnings for `png`, `pollster`, and `wgpu` in `Cargo.toml` (only used by optional binaries/features).
- **Suggestion:** Gate `system_material_key` or remove if obsolete; suppress/feature-gate unused dep warnings if desired.

### PG-014 — Driftwood & coral boulders need organic silhouette breakup
- **Status:** **Fixed** (`ab7491c`)
- **Finding:** Visually inspected in `job #73` (`a11c054`, `18_procgen_basalt` & `17_procgen_mangrove`).
- **Fix Applied:** Added elbow bend, side branch stub, and bark flutes to driftwood, and multi-plane angular/porous carving to coral boulders (`job #78` verified crisp silhouettes and dark-blue `MODE_10_BRICK_ERROR`).
- **Files:** `src/shaders/sdf.wgsl`

### PG-016 — Hoodoo caprocks tilt with steep dune slopes when `hp.y = base_sdf`
- **Status:** **Partial** (softened strata & thicker caprock)
- **Finding:** In `20_procgen_canyon` (`job #81`), hoodoos spawning on steep dune slopes leaned along the terrain normal because `hp.y` uses `base_sdf` (surface-normal distance) instead of vertical world `+Y`.
- **Suggestion:** Evaluate tall geological pillars (`hoodoos`, `basalt`, `fumaroles`) using radial height `d_sphere - ground_r` along `radial_up` instead of `base_sdf`, or gate spawning to flatter canyon benches.
- **Files:** `src/shaders/sdf.wgsl`

### PG-017 — `MODE_10_BRICK_ERROR` shows ripple bands on steep sand dunes
- **Status:** **Fixed**
- **Finding:** In `20_procgen_canyon` (`job #81`) and `21_procgen_glacial` (`job #83`), steep sand/snow dunes showed green/orange wave bands in `MODE_10_BRICK_ERROR`.
- **Fix Applied:** Softened `knife_dune` peak epsilon (`0.03 → 0.08`, scale `1.65 → 1.55`) and reduced `i == 8u` ripple amplitude (`0.40 → 0.24`). Also bumped `classify_brick_material_id` `pid_u` clamp from `30.0` to `94.0` so all slots up to `127` are addressable.
- **Files:** `src/shaders/sdf.wgsl`

### PG-018 — Glacial seracs read brown in `MODE_13_ALBEDO` debug view
- **Status:** **Fixed** (`e85f6b0`, `3c2fab7`, verified at 1920×1080p in `job #89`)
- **Root Cause:** `RaymarchDebugBG` did not bind `material_buf`, so `raymarch_debug.wgsl` fell back to `evaluate_body_material(...)` instead of the baked brick `mat_id`. Binding `material_buf` at `@binding(12)` initially exceeded the default 8 storage buffers/stage limit (`job #88`); switching `level_metas` to `var<uniform> level_metas: array<LevelMeta, 54>` brought it back to 8/stage.
- **Verification:** `job #89` (`3c2fab7`, `1920×1080 @ 1.0x`) produced zero validation errors (`dbg=pass views=4 bad_nrm=0.0000`) and crisp icy-blue glacial seracs in `MODE_13_ALBEDO`.
- **Files:** `src/shaders/raymarch_debug.wgsl`, `src/renderer.rs`

### PG-020 — Flickering procedural background pinpoint stars
- **Status:** **Fixed** (`e85f6b0`)
- **Symptom:** Sub-mm camera movement caused distracting aliasing/flicker from hash-based pinpoint star layers in `deep_space_backdrop` (shader backdrop, not real sub-pixel stars).
- **Fix Applied:** Removed both pinpoint star layers (`240.0` and `520.0`) from `raymarch.wgsl` and the `260.0` layer from `raymarch_debug.wgsl`, keeping the smooth Milky Way dust band and real sub-pixel stars.
- **Files:** `src/shaders/raymarch.wgsl`, `src/shaders/raymarch_debug.wgsl`

### PG-019 — Fast orbit→ant swoop outruns demand streaming (`UNINIT` coarse patches)
- **Status:** **Open**
- **Finding:** Recorded in `job #85` (`09_space_to_ant_descent`, `11_planet_archetypes_swoop`, `12_moon_archetypes_swoop` at `960×540 @ 0.75x`): plunging ~5 orders of magnitude in ~20 frames outruns demand streaming, revealing blocky square coarser-brick fallback patches mid-descent (most visible on `09` `T031`–`T058`, `11` Oceanic `T029` / Glacial `T055`, and `12` `T015`, `T038`–`T049`). Orbital views and the Gas Giant (`11` `T081`–`T099`) are clean.
- **Potential Fix:** Prioritize coarse-to-fine level ordering or raise demand bake throughput / velocity-predictive pre-fetching along the descent vector, and/or lengthen swoop frame count so real-time streaming has more frames to converge.
- **Files:** `src/clipmap.rs`, `src/shaders/bake_brick.wgsl`, `src/profiler.rs`
