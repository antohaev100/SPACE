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
| PG-005 | Open | Colab Tooling | `colab_github_worker.py` checks out stale local branch for `--ref main` without pulling | `tools/colab_github_worker.py` |
| PG-006 | Open | Colab Tooling | Dirty local files (e.g. removed `perf_results/latest.json`) block `git checkout` on Colab worker | `tools/colab_github_worker.py` |
| PG-007 | Documented | CLI UX | `--debug-views` rejects numeric IDs and `--out-dir` after `--` is forwarded to `perf_bench` | `tools/colab_github_client.py` / `perf_bench` |
| PG-008 | Open | Test Harness | `15_procgen_trees_rocks` fails `vis` gate only due to stale golden reference diff (`diff_mean: 0.140`) | `golden_refs/` on Colab |
| PG-009 | Partial | SDF / Lipschitz | Steep hex basalt bevel/step seams show red `MODE_10_BRICK_ERROR` (`floor` step jump) | `src/shaders/sdf.wgsl` |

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
- **Status:** **Partial** (improved in `f77edff`, follow-up needed)
- **Symptom:** In `18_procgen_basalt` (`job #54` and `job #55`), `MODE_10_BRICK_ERROR` showed red seams on the hexagonal organ-pipe basalt column sides/grooves.
- **Root Cause:** `bevel = smoothstep(0.0, 0.14, hc.y)` multiplied by `stack_h * q_steps` reduces the groove gradient, **and** `q_steps = (floor(hc.x * 5.0) + 1.0) / 5.0` still jumps discontinuously at `hc.y == 0` between adjacent columns, which violates Lipschitz continuity across a brick texel.
- **Applied So Far:** Widened bevel to `0.14 m` and lowered the multiplier to `0.42` (`f77edff`).
- **Potential Fix:** Smoothly drop column height inside `hc.y < 0.14` to a shared base pedestal height (already done) *or* evaluate a true analytical hexagonal prism SDF per cell + nearest neighbor cells (`min` of 7 hex prisms) so the height never jumps discontinuously.
- **Files:** `src/shaders/sdf.wgsl`
