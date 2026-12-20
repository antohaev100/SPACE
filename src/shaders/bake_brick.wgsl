// GPU-driven clipmap cell reclamation, frustum-prioritized SDF classification,
// lock-free brick atlas allocation, and direct 8x8x8 rgba8snorm textureStore baking.
// Concatenated after sdf.wgsl in renderer.rs.

struct BrickJobGpu {
    rel_min_voxel: vec4<f32>, // xyz = camera-relative cell min corner, w = voxel_spacing s(L)
    job_meta: vec4<u32>,      // x = brick_index, y = level, z = body_index, w = body_kind (1=planet, 2=moon)
};

struct ReclaimTaskGpu {
    level: u32,
    full_clear: u32,
    x_mask: u32,
    y_mask: u32,
    z_mask: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct ClassifyParamsGpu {
    active_count: u32,
    reclaim_count: u32,
    dirty_levels_lo: u32,
    dirty_levels_hi: u32,
    frame_index: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    active_levels: array<vec4<u32>, 4>, // up to 16 active levels
};

// alloc_state layout (128 x atomic<u32>):
//   [0]       = free_top (number of free bricks on free_stack; initialized to ATLAS_MAX_BRICKS)
//   [1]       = job_count (number of brick bake jobs claimed this frame)
//   [2]       = total_baked_accum (cumulative bricks baked since reset)
//   [3]       = total_freed_accum (cumulative bricks freed since reset)
//   [4..58]   = level_dirty[0..54] (1 if level has remaining UNINIT cells)
//   [58..112] = level_run[0..54] (snapshot of level_dirty for this frame's classify passes)
//   [112]     = frame_brick_cap = min(free_top, MAX_BRICKS_PER_FRAME)

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> planets: array<BodyGpu>;
@group(0) @binding(2) var<storage, read> moons: array<BodyGpu>;
@group(0) @binding(3) var<storage, read> level_metas: array<LevelMeta>;
@group(0) @binding(4) var<storage, read_write> pointer_grids: array<u32>;
@group(0) @binding(5) var<storage, read_write> free_stack: array<u32>;
@group(0) @binding(6) var<storage, read_write> alloc_state: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> brick_jobs: array<BrickJobGpu>;
@group(0) @binding(8) var<uniform> classify_params: ClassifyParamsGpu;
@group(0) @binding(9) var<storage, read> reclaim_tasks: array<ReclaimTaskGpu>;
@group(0) @binding(10) var<storage, read_write> bake_indirect: array<u32>;
@group(0) @binding(11) var brick_atlas_storage: texture_storage_3d<rgba8snorm, write>;
@group(0) @binding(12) var<storage, read_write> brick_bake_frame: array<u32>;

fn get_active_level(idx: u32) -> u32 {
    let v = classify_params.active_levels[idx >> 2u];
    let lane = idx & 3u;
    if (lane == 0u) { return v.x; }
    if (lane == 1u) { return v.y; }
    if (lane == 2u) { return v.z; }
    return v.w;
}

fn is_level_bit_set(lo: u32, hi: u32, level: u32) -> bool {
    if (level < 32u) {
        return (lo & (1u << level)) != 0u;
    }
    return (hi & (1u << (level - 32u))) != 0u;
}

/// Initializes the GPU brick free-list stack and allocator state on startup or reset_all.
@compute @workgroup_size(64, 1, 1)
fn reset_allocator(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < ATLAS_MAX_BRICKS) {
        free_stack[idx] = idx;
    }
    if (idx == 0u) {
        atomicStore(&alloc_state[0], ATLAS_MAX_BRICKS);
        atomicStore(&alloc_state[1], 0u);
        atomicStore(&alloc_state[2], 0u);
        atomicStore(&alloc_state[3], 0u);
        atomicStore(&alloc_state[112], 0u);
    }
    if (idx < CLIPMAP_LEVELS) {
        atomicStore(&alloc_state[4u + idx], 0u);
        atomicStore(&alloc_state[58u + idx], 0u);
    }
}

/// Reclaims scrolled-out toroidal slices or fully deactivated levels and returns freed bricks to free_stack.
@compute @workgroup_size(4, 4, 4)
fn reclaim_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let task_idx = gid.z >> 5u;
    if (task_idx >= classify_params.reclaim_count) {
        return;
    }
    let tx = gid.x;
    let ty = gid.y;
    let tz = gid.z & 31u;
    let task = reclaim_tasks[task_idx];
    if (task.level >= CLIPMAP_LEVELS) {
        return;
    }

    var dirty = task.full_clear != 0u;
    if (!dirty) {
        dirty = ((task.x_mask >> tx) & 1u) != 0u
            || ((task.y_mask >> ty) & 1u) != 0u
            || ((task.z_mask >> tz) & 1u) != 0u;
    }
    if (!dirty) {
        return;
    }

    let slot = task.level * GRID_SLOTS_PER_LEVEL + tz * 1024u + ty * 32u + tx;
    let old = pointer_grids[slot];
    if (old != GPU_CELL_UNINIT) {
        pointer_grids[slot] = GPU_CELL_UNINIT;
        if (old >= GPU_CELL_BRICK_OFFSET) {
            let brick_idx = old - GPU_CELL_BRICK_OFFSET;
            let pos = atomicAdd(&alloc_state[0], 1u);
            if (pos < ATLAS_MAX_BRICKS) {
                free_stack[pos] = brick_idx;
            }
            atomicAdd(&alloc_state[3], 1u);
        }
    }
}

/// Snapshots per-level dirty flags and computes the safe per-frame brick allocation cap.
@compute @workgroup_size(64, 1, 1)
fn prepare_classify(@builtin(global_invocation_id) gid: vec3<u32>) {
    let l = gid.x;
    if (l == 0u) {
        let avail = atomicLoad(&alloc_state[0]);
        let cap = min(avail, MAX_BRICKS_PER_FRAME);
        atomicStore(&alloc_state[1], 0u);
        atomicStore(&alloc_state[112], cap);
    }
    if (l < CLIPMAP_LEVELS) {
        let cpu_dirty = is_level_bit_set(
            classify_params.dirty_levels_lo,
            classify_params.dirty_levels_hi,
            l,
        );
        let gpu_dirty = atomicLoad(&alloc_state[4u + l]) != 0u;
        atomicStore(&alloc_state[58u + l], select(0u, 1u, cpu_dirty || gpu_dirty));
        atomicStore(&alloc_state[4u + l], 0u);
    }
}

fn classify_cells_common(gid: vec3<u32>, frustum_only: bool) {
    let active_idx = gid.z >> 5u;
    if (active_idx >= classify_params.active_count) {
        return;
    }
    let l = get_active_level(active_idx);
    if (l >= CLIPMAP_LEVELS) {
        return;
    }
    if (atomicLoad(&alloc_state[58u + l]) == 0u) {
        return;
    }

    let lx = gid.x;
    let ly = gid.y;
    let lz = gid.z & 31u;
    let lmeta = level_metas[l];
    let t_xyz = (vec3<u32>(lx, ly, lz) + lmeta.origin_mod.xyz) & vec3<u32>(31u);
    let slot = l * GRID_SLOTS_PER_LEVEL + t_xyz.z * 1024u + t_xyz.y * 32u + t_xyz.x;

    if (pointer_grids[slot] != GPU_CELL_UNINIT) {
        return;
    }

    let s_l = lmeta.rel_origin_voxel.w;
    let b_l = s_l * 8.0;
    let half_diag = 0.8660254 * b_l;
    let cell_min = lmeta.rel_origin_voxel.xyz + vec3<f32>(f32(lx), f32(ly), f32(lz)) * b_l;
    let center = cell_min + vec3<f32>(0.5 * b_l);

    // Sub-pass A prioritizes cells inside the camera frustum (+ generous padding) before off-screen 360° fill
    if (frustum_only) {
        let vz = dot(center, frame.cam_fwd_player_scale.xyz);
        let pad = half_diag * 1.6 + b_l;
        if (vz < -pad) {
            return;
        }
        let vx = abs(dot(center, frame.cam_right_tan_half_fov.xyz));
        let vy = abs(dot(center, frame.cam_up_aspect.xyz));
        let tan_v = frame.cam_right_tan_half_fov.w;
        let tan_h = tan_v * frame.cam_up_aspect.w;
        let z_pos = max(vz, 0.0);
        if (vx > z_pos * tan_h + pad * sqrt(1.0 + tan_h * tan_h)
            || vy > z_pos * tan_v + pad * sqrt(1.0 + tan_v * tan_v))
        {
            return;
        }
    }

    // Fast coarse bounding-shell rejection + exact GPU SDF evaluation (including trees & boulders!)
    var near_any_shell = false;
    var best_d: f32 = 1e30;
    var best_kind: u32 = 0u;
    var best_idx: u32 = 0u;
    var best_flora: f32 = 0.0;
    var best_d_sph: f32 = 1e30;
    var best_max_h: f32 = 0.0;

    for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
        let b = planets[i];
        let d_sph = precise_sphere_sdf(b, center);
        let max_h = b.cam_frac_1m.w;
        let shell_margin = half_diag + max_h * 1.15 + 16.0;
        if (d_sph < -shell_margin) {
            pointer_grids[slot] = GPU_CELL_SOLID;
            return;
        }
        if (d_sph <= shell_margin) {
            near_any_shell = true;
            let d_eval = evaluate_single_body_sdf_brick(b, center, s_l);
            if (d_eval < best_d) {
                best_d = d_eval;
                best_kind = 1u;
                best_idx = i;
                best_flora = b.biome_params.y;
                best_d_sph = d_sph;
                best_max_h = max_h;
            }
        }
    }

    for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
        let b = moons[i];
        let d_sph = precise_sphere_sdf(b, center);
        let max_h = b.cam_frac_1m.w;
        let shell_margin = half_diag + max_h * 1.15 + 16.0;
        if (d_sph < -shell_margin) {
            pointer_grids[slot] = GPU_CELL_SOLID;
            return;
        }
        if (d_sph <= shell_margin) {
            near_any_shell = true;
            let d_eval = evaluate_single_body_sdf_brick(b, center, s_l);
            if (d_eval < best_d) {
                best_d = d_eval;
                best_kind = 2u;
                best_idx = i;
                best_flora = b.biome_params.y;
                best_d_sph = d_sph;
                best_max_h = max_h;
            }
        }
    }

    if (!near_any_shell) {
        pointer_grids[slot] = GPU_CELL_EMPTY;
        return;
    }

    // Conservative Lipschitz margins: heightfield terrain d = d_sph - h(p) has |grad d| = sqrt(1 + |grad h|^2) > 1.35 on steep cliffs/ridges
    let empty_thresh = half_diag * 1.50;
    let solid_thresh = half_diag * 2.25;
    // Small prop-seam guard ONLY within tree canopy altitude band (GPU SDF already evaluates exact local trees!)
    let extra_prop = select(
        0.0,
        min(b_l * 0.5, 2.2),
        s_l < 6.0 && best_flora > 0.05 && best_d_sph < best_max_h + 14.0,
    );

    if (best_d > empty_thresh + extra_prop) {
        pointer_grids[slot] = GPU_CELL_EMPTY;
        return;
    }
    if (best_d < -solid_thresh) {
        pointer_grids[slot] = GPU_CELL_SOLID;
        return;
    }

    // Surface-crossing cell: claim a bake slot within safe per-frame cap (guaranteed <= free_top)
    let cap = atomicLoad(&alloc_state[112]);
    if (atomicLoad(&alloc_state[1]) >= cap) {
        atomicStore(&alloc_state[4u + l], 1u);
        return;
    }
    let job_slot = atomicAdd(&alloc_state[1], 1u);
    if (job_slot >= cap) {
        atomicStore(&alloc_state[4u + l], 1u);
        return;
    }

    let prev_top = atomicSub(&alloc_state[0], 1u);
    let brick_idx = free_stack[prev_top - 1u];
    pointer_grids[slot] = brick_idx + GPU_CELL_BRICK_OFFSET;
    brick_jobs[job_slot] = BrickJobGpu(
        vec4<f32>(cell_min, s_l),
        vec4<u32>(brick_idx, l, best_idx, best_kind),
    );
    atomicAdd(&alloc_state[2], 1u);
}

@compute @workgroup_size(4, 4, 4)
fn classify_cells_frustum(@builtin(global_invocation_id) gid: vec3<u32>) {
    classify_cells_common(gid, true);
}

@compute @workgroup_size(4, 4, 4)
fn classify_cells_sphere(@builtin(global_invocation_id) gid: vec3<u32>) {
    classify_cells_common(gid, false);
}

/// Populates indirect dispatch arguments for bake_bricks from the exact number of claimed brick jobs.
@compute @workgroup_size(1, 1, 1)
fn prepare_bake_indirect() {
    let cap = atomicLoad(&alloc_state[112]);
    let cnt = min(atomicLoad(&alloc_state[1]), cap);
    bake_indirect[0] = cnt;
    bake_indirect[1] = 1u;
    bake_indirect[2] = 1u;
    bake_indirect[3] = 0u;
}

/// Evaluates the procedural SDF across an 8x8x8 brick at seam-free i/7.0 boundary points and writes
/// directly into the 256x256x1024 rgba8snorm 3D brick atlas via textureStore (zero staging copies!).
@compute @workgroup_size(1, 8, 8)
fn bake_bricks(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job_idx = wg_id.x;
    let job = brick_jobs[job_idx];
    let brick_idx = job.job_meta.x;
    if (brick_idx >= ATLAS_MAX_BRICKS) {
        return;
    }

    let cell_min = job.rel_min_voxel.xyz;
    let voxel_spacing = job.rel_min_voxel.w;
    let brick_size = voxel_spacing * 8.0;
    let norm_range = BRICK_NORM_RANGE_FACTOR * voxel_spacing;
    let inv_norm = 1.0 / norm_range;

    let body_idx = job.job_meta.z;
    let body_kind = job.job_meta.w;
    let step_7 = brick_size / 7.0;

    let y = lid.y;
    let z = lid.z;

    if (y == 0u && z == 0u) {
        brick_bake_frame[brick_idx] = classify_params.frame_index;
    }

    let bx = brick_idx & 31u;
    let by = (brick_idx >> 5u) & 31u;
    let bz = brick_idx >> 10u;
    let atlas_origin = vec3<u32>(bx * 8u, by * 8u, bz * 8u);

    for (var x: u32 = 0u; x < 8u; x = x + 1u) {
        let p = cell_min + vec3<f32>(f32(x), f32(y), f32(z)) * step_7;
        var d: f32 = norm_range;
        var mat_id: f32 = 0.0;

        if (body_kind == 1u && body_idx < frame.counts.y) {
            let res = evaluate_single_body_sdf_and_mat_brick(planets[body_idx], p, voxel_spacing);
            d = res.x;
            mat_id = res.y;
        } else if (body_kind == 2u && body_idx < frame.counts.z) {
            let res = evaluate_single_body_sdf_and_mat_brick(moons[body_idx], p, voxel_spacing);
            d = res.x;
            mat_id = res.y;
        } else {
            for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
                let res = evaluate_single_body_sdf_and_mat_brick(planets[i], p, voxel_spacing);
                if (res.x < d) {
                    d = res.x;
                    mat_id = res.y;
                }
            }
            for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
                let res = evaluate_single_body_sdf_and_mat_brick(moons[i], p, voxel_spacing);
                if (res.x < d) {
                    d = res.x;
                    mat_id = res.y;
                }
            }
        }

        let d_norm = clamp(d * inv_norm, -1.0, 1.0);
        let mat_g = clamp(mat_id, 0.0, 127.0) * (1.0 / 127.0);
        textureStore(
            brick_atlas_storage,
            atlas_origin + vec3<u32>(x, y, z),
            vec4<f32>(d_norm, mat_g, 0.0, 1.0),
        );
    }
}
