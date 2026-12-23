// GPU-driven 2-level sparse clipmap allocator:
//   - 2-stage toroidal macro-page & L2 sub-page reclamation (64^3 x 8^3)
//   - Macro-page classification + hybrid proactive-coarse & core-bubble seeding
//   - Lock-free ray-guided L1 sub-page & L2 brick demand allocation
//   - Direct 8x8x8 rgba8snorm (.r SDF + .g hard material_id) textureStore baking
// Concatenated after sdf.wgsl in renderer.rs.

struct BrickJobGpu {
    rel_min_voxel: vec4<f32>, // xyz = camera-relative cell min corner, w = voxel_spacing s(L)
    job_meta: vec4<u32>,      // x = brick_index, y = sub_slot (sub_idx*512 + cell_idx), z = body_index, w = body_kind (1=planet, 2=moon)
};

struct SubPageJobGpu {
    page_local_sub: vec4<u32>, // xyz = local macro-page coords (0..63), w = sub_idx
    sub_meta: vec4<u32>,       // x = level, y = proactive_bake (0 or 1), z = unused, w = unused
};

struct ReclaimTaskGpu {
    level: u32,
    full_clear: u32,
    x_mask_lo: u32,
    x_mask_hi: u32,
    y_mask_lo: u32,
    y_mask_hi: u32,
    z_mask_lo: u32,
    z_mask_hi: u32,
};

struct ClassifyParamsGpu {
    active_count: u32,
    reclaim_count: u32,
    dirty_levels_lo: u32,
    dirty_levels_hi: u32,
    frame_index: u32,
    proactive_coarse_min_level: u32,
    _pad1: u32,
    _pad2: u32,
    active_levels: array<vec4<u32>, 6>, // up to 24 active levels
};

// alloc_state layout (128 x atomic<u32>):
//   [0]       = free_top (free bricks on free_stack; init ATLAS_MAX_BRICKS = 131072)
//   [1]       = job_count (brick bake jobs claimed this frame)
//   [2]       = total_baked_accum (cumulative bricks baked since reset)
//   [3]       = total_freed_accum (cumulative bricks freed since reset)
//   [4..58]   = level_dirty[0..54] (1 if level has remaining UNINIT macro-pages)
//   [58..112] = level_run[0..54] (snapshot of level_dirty for this frame's classify pass)
//   [112]     = frame_brick_cap = min(free_top, MAX_BRICKS_PER_FRAME)
//   [113]     = sub_free_top (free L2 sub-pages on sub_page_free_stack; init MAX_SUB_PAGES = 16384)
//   [114]     = reclaim_sub_count (freed sub-pages queued for L2 brick reclamation this frame)
//   [115]     = new_sub_count (newly allocated sub-pages queued for classify_sub_pages this frame)
//   [116]     = frame_sub_cap = min(sub_free_top, MAX_DEMAND_PAGES)

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> planets: array<BodyGpu>;
@group(0) @binding(2) var<storage, read> moons: array<BodyGpu>;
@group(0) @binding(3) var<storage, read> level_metas: array<LevelMeta>;
@group(0) @binding(4) var<storage, read_write> page_grids: array<u32>;
@group(0) @binding(5) var<storage, read_write> free_stack: array<u32>;
@group(0) @binding(6) var<storage, read_write> alloc_state: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> brick_jobs: array<BrickJobGpu>;
@group(0) @binding(8) var<uniform> classify_params: ClassifyParamsGpu;
@group(0) @binding(9) var<storage, read> reclaim_tasks: array<ReclaimTaskGpu>;
@group(0) @binding(10) var<storage, read_write> bake_indirect: array<u32>;
@group(0) @binding(11) var brick_atlas_storage: texture_storage_3d<rgba8snorm, write>;
@group(0) @binding(12) var<storage, read_write> brick_bake_frame: array<u32>;
@group(0) @binding(13) var<storage, read_write> sub_pages: array<u32>;
@group(0) @binding(14) var<storage, read_write> sub_page_free_stack: array<u32>;
@group(0) @binding(15) var<storage, read_write> sub_page_meta: array<u32>;
@group(0) @binding(16) var<storage, read_write> reclaim_sub_queue: array<u32>;
@group(0) @binding(17) var<storage, read_write> sub_page_jobs: array<SubPageJobGpu>;
@group(0) @binding(18) var<storage, read_write> demand_buf: array<atomic<u32>>;
@group(0) @binding(19) var<storage, read_write> reclaim_sub_indirect: array<u32>;
@group(0) @binding(20) var<storage, read_write> classify_sub_indirect: array<u32>;
@group(0) @binding(21) var<storage, read_write> brick_mat_id: array<atomic<u32>>;
@group(0) @binding(22) var<storage, read_write> brick_planes: array<u32>;

const PROACTIVE_PAGE_FLAG: u32 = 0x80000000u;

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

fn bit64_set(lo: u32, hi: u32, bit: u32) -> bool {
    if (bit < 32u) {
        return ((lo >> bit) & 1u) != 0u;
    }
    return ((hi >> (bit - 32u)) & 1u) != 0u;
}

fn page_in_frustum(center: vec3<f32>, pad: f32) -> bool {
    let vz = dot(center, frame.cam_fwd_player_scale.xyz);
    if (vz < -pad) {
        return false;
    }
    let vx = abs(dot(center, frame.cam_right_tan_half_fov.xyz));
    let vy = abs(dot(center, frame.cam_up_aspect.xyz));
    let tan_v = frame.cam_right_tan_half_fov.w;
    let tan_h = tan_v * frame.cam_up_aspect.w;
    let z_pos = max(vz, 0.0);
    if (vx > z_pos * tan_h + pad * sqrt(1.0 + tan_h * tan_h)
        || vy > z_pos * tan_v + pad * sqrt(1.0 + tan_v * tan_v))
    {
        return false;
    }
    return true;
}

fn enqueue_proactive_page_demand(packed_page: u32, proactive_bake: bool) -> bool {
    if (atomicLoad(&demand_buf[DEMAND_PAGE_COUNT_IDX]) >= MAX_DEMAND_PAGES) {
        return false;
    }
    let key = packed_page + 1u;
    let h0 = hash_mix(key) & DEMAND_PAGE_DEDUP_MASK;
    var claimed = false;
    for (var probe: u32 = 0u; probe < 4u; probe = probe + 1u) {
        let slot = (h0 + probe) & DEMAND_PAGE_DEDUP_MASK;
        let res = atomicCompareExchangeWeak(&demand_buf[DEMAND_PAGE_DEDUP_OFF + slot], 0u, key);
        if (res.exchanged) {
            claimed = true;
            break;
        }
        if (res.old_value == key) {
            return true; // already queued this frame
        }
    }
    if (!claimed) {
        return false; // 4-probe bucket full; retry next frame (never emit duplicates)
    }
    let pos = atomicAdd(&demand_buf[DEMAND_PAGE_COUNT_IDX], 1u);
    if (pos < MAX_DEMAND_PAGES) {
        let entry = select(packed_page, packed_page | PROACTIVE_PAGE_FLAG, proactive_bake);
        atomicStore(&demand_buf[DEMAND_PAGE_LIST_OFF + pos], entry);
        return true;
    }
    return false;
}

/// Initializes GPU brick & L2 sub-page free stacks, sub_page_meta, and allocator state on startup / reset.
@compute @workgroup_size(64, 1, 1)
fn reset_allocator(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < ATLAS_MAX_BRICKS) {
        free_stack[idx] = idx;
    }
    if (idx < MAX_SUB_PAGES) {
        sub_page_free_stack[idx] = idx;
        sub_page_meta[idx] = 0xFFFFFFFFu;
    }
    if (idx == 0u) {
        atomicStore(&alloc_state[0], ATLAS_MAX_BRICKS);
        atomicStore(&alloc_state[1], 0u);
        atomicStore(&alloc_state[2], 0u);
        atomicStore(&alloc_state[3], 0u);
        atomicStore(&alloc_state[112], 0u);
        atomicStore(&alloc_state[113], MAX_SUB_PAGES);
        atomicStore(&alloc_state[114], 0u);
        atomicStore(&alloc_state[115], 0u);
        atomicStore(&alloc_state[116], 0u);
    }
    if (idx < CLIPMAP_LEVELS) {
        atomicStore(&alloc_state[4u + idx], 0u);
        atomicStore(&alloc_state[58u + idx], 0u);
    }
}

/// Resets per-frame counters and snapshots CPU/GPU dirty flags for active levels before reclamation/classify.
@compute @workgroup_size(64, 1, 1)
fn prepare_frame(@builtin(global_invocation_id) gid: vec3<u32>) {
    let l = gid.x;
    if (l == 0u) {
        atomicStore(&alloc_state[1], 0u);
        atomicStore(&alloc_state[114], 0u);
        atomicStore(&alloc_state[115], 0u);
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

/// Stage 1 Reclamation: clears scrolled-out toroidal slices (64^3) in page_grids and queues freed L2 sub-pages.
@compute @workgroup_size(4, 4, 4)
fn reclaim_pages(@builtin(global_invocation_id) gid: vec3<u32>) {
    let task_idx = gid.z >> 6u;
    if (task_idx >= classify_params.reclaim_count) {
        return;
    }
    let tx = gid.x;
    let ty = gid.y;
    let tz = gid.z & 63u;
    let task = reclaim_tasks[task_idx];
    if (task.level >= CLIPMAP_LEVELS) {
        return;
    }

    var dirty = task.full_clear != 0u;
    if (!dirty) {
        dirty = bit64_set(task.x_mask_lo, task.x_mask_hi, tx)
            || bit64_set(task.y_mask_lo, task.y_mask_hi, ty)
            || bit64_set(task.z_mask_lo, task.z_mask_hi, tz);
    }
    if (!dirty) {
        return;
    }

    let slot = task.level * PAGE_SLOTS_PER_LEVEL + tz * 4096u + ty * 64u + tx;
    let old = page_grids[slot];
    if (old != GPU_PAGE_UNINIT) {
        page_grids[slot] = GPU_PAGE_UNINIT;
        if (old >= GPU_PAGE_SUB_OFFSET) {
            let sub_idx = old - GPU_PAGE_SUB_OFFSET;
            if (sub_idx < MAX_SUB_PAGES) {
                sub_page_meta[sub_idx] = 0xFFFFFFFFu;
                let q_pos = atomicAdd(&alloc_state[114], 1u);
                if (q_pos < MAX_SUB_PAGES) {
                    reclaim_sub_queue[q_pos] = sub_idx;
                }
                let s_pos = atomicAdd(&alloc_state[113], 1u);
                if (s_pos < MAX_SUB_PAGES) {
                    sub_page_free_stack[s_pos] = sub_idx;
                }
            }
        }
    }
}

/// GPU Off-Frustum & Over-Detailed Sub-Page Eviction:
/// Activates automatically whenever free bricks < 229,376 (~29%) or free sub-pages < 6,144 (~19%),
/// reclaiming off-frustum and overly-fine L2 sub-pages back to GPU_PAGE_SURFACE_UNALLOC so infinite
/// 360-degree rotation or continuous low-altitude flight never saturates the 786,432-brick atlas.
@compute @workgroup_size(64, 1, 1)
fn evict_offscreen_sub_pages(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sub_idx = gid.x;
    if (sub_idx >= MAX_SUB_PAGES) {
        return;
    }
    if (atomicLoad(&alloc_state[0]) >= 294912u && atomicLoad(&alloc_state[113]) >= 6144u) {
        return;
    }
    let page_meta = sub_page_meta[sub_idx];
    if (page_meta == 0xFFFFFFFFu) {
        return;
    }
    let l = (page_meta >> 18u) & 63u;
    if (l >= CLIPMAP_LEVELS || l >= classify_params.proactive_coarse_min_level) {
        return;
    }
    let lmeta = level_metas[l];
    if (lmeta.origin_mod.w == 0u) {
        return;
    }
    let tpx = (page_meta >> 12u) & 63u;
    let tpy = (page_meta >> 6u) & 63u;
    let tpz = page_meta & 63u;
    let slot = l * PAGE_SLOTS_PER_LEVEL + tpz * 4096u + tpy * 64u + tpx;
    if (page_grids[slot] != (GPU_PAGE_SUB_OFFSET + sub_idx)) {
        return;
    }

    let lpx = (tpx + 64u - lmeta.origin_mod.x) & 63u;
    let lpy = (tpy + 64u - lmeta.origin_mod.y) & 63u;
    let lpz = (tpz + 64u - lmeta.origin_mod.z) & 63u;
    let s_l = lmeta.rel_origin_voxel.w;
    let p_l = s_l * 64.0;
    let half_diag = 0.8660254 * p_l;
    let center = lmeta.rel_origin_voxel.xyz + (vec3<f32>(f32(lpx), f32(lpy), f32(lpz)) + vec3<f32>(0.5)) * p_l;

    let cam_page = (-lmeta.rel_origin_voxel.xyz) / p_l;
    let d_cam = max(
        abs(f32(lpx) + 0.5 - cam_page.x),
        max(abs(f32(lpy) + 0.5 - cam_page.y), abs(f32(lpz) + 0.5 - cam_page.z)),
    );
    if (d_cam <= 1.5) {
        return;
    }

    let in_frust = page_in_frustum(center, half_diag * 1.45 + p_l);
    let dist_near = max(length(center) - half_diag, 0.0);
    let ideal_s = dist_near * frame.pixel_angle_res_time.x * 0.875;
    let too_fine = ideal_s > s_l * 2.35;

    if (!in_frust || too_fine) {
        page_grids[slot] = GPU_PAGE_SURFACE_UNALLOC;
        sub_page_meta[sub_idx] = 0xFFFFFFFFu;
        let q_pos = atomicAdd(&alloc_state[114], 1u);
        if (q_pos < MAX_SUB_PAGES) {
            reclaim_sub_queue[q_pos] = sub_idx;
        }
        let s_pos = atomicAdd(&alloc_state[113], 1u);
        if (s_pos < MAX_SUB_PAGES) {
            sub_page_free_stack[s_pos] = sub_idx;
        }
    }
}

/// Populates indirect dispatch args for Stage 2 sub-page brick reclamation (1 WG per freed sub-page).
@compute @workgroup_size(1, 1, 1)
fn prepare_reclaim_sub_indirect() {
    let cnt = min(atomicLoad(&alloc_state[114]), MAX_SUB_PAGES);
    reclaim_sub_indirect[0] = cnt;
    reclaim_sub_indirect[1] = 1u;
    reclaim_sub_indirect[2] = 1u;
    reclaim_sub_indirect[3] = 0u;
}

/// Stage 2 Reclamation: clears all 8^3 = 512 slots of each freed L2 sub-page and returns baked bricks to free_stack.
@compute @workgroup_size(1, 8, 8)
fn reclaim_sub_pages(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sub_idx = reclaim_sub_queue[wg_id.x];
    if (sub_idx >= MAX_SUB_PAGES) {
        return;
    }
    let yz_off = lid.z * 64u + lid.y * 8u;
    for (var lx: u32 = 0u; lx < 8u; lx = lx + 1u) {
        let cell_idx = yz_off + lx;
        let slot = sub_idx * SUB_PAGE_SLOTS + cell_idx;
        let old = sub_pages[slot];
        if (old != GPU_CELL_UNINIT) {
            sub_pages[slot] = GPU_CELL_UNINIT;
            let raw_old = old & GPU_CELL_BRICK_MASK;
            if (old < GPU_CELL_UNBAKED_FLAG && raw_old >= GPU_CELL_BRICK_OFFSET) {
                let brick_idx = raw_old - GPU_CELL_BRICK_OFFSET;
                let pos = atomicAdd(&alloc_state[0], 1u);
                if (pos < ATLAS_MAX_BRICKS) {
                    free_stack[pos] = brick_idx;
                }
                atomicAdd(&alloc_state[3], 1u);
            }
        }
    }
}

/// Computes safe per-frame brick & sub-page allocation caps AFTER reclamation completes.
@compute @workgroup_size(1, 1, 1)
fn prepare_caps() {
    let avail_bricks = atomicLoad(&alloc_state[0]);
    let avail_subs = atomicLoad(&alloc_state[113]);
    atomicStore(&alloc_state[112], min(avail_bricks, MAX_BRICKS_PER_FRAME));
    atomicStore(&alloc_state[116], min(avail_subs, MAX_DEMAND_PAGES));
}

/// Classifies UNINIT 64^3 macro-pages for dirty active levels into EMPTY / SOLID / SURFACE_UNALLOC.
/// Coarsest anchor levels and the immediate camera core bubble proactively enqueue into demand_buf
/// so Frame 0 / teleports / fast 360° spins always have solid coverage with zero black holes.
@compute @workgroup_size(4, 4, 4)
fn classify_pages(@builtin(global_invocation_id) gid: vec3<u32>) {
    let active_idx = gid.z >> 6u;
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
    let lz = gid.z & 63u;
    let lmeta = level_metas[l];
    let t_xyz = (vec3<u32>(lx, ly, lz) + lmeta.origin_mod.xyz) & vec3<u32>(63u);
    let slot = l * PAGE_SLOTS_PER_LEVEL + t_xyz.z * 4096u + t_xyz.y * 64u + t_xyz.x;

    if (page_grids[slot] != GPU_PAGE_UNINIT) {
        return;
    }

    let s_l = lmeta.rel_origin_voxel.w;
    let p_l = s_l * 64.0; // 8 bricks * 8 voxels = 64 voxels per macro-page
    let half_diag = 0.8660254 * p_l;
    let page_min = lmeta.rel_origin_voxel.xyz + vec3<f32>(f32(lx), f32(ly), f32(lz)) * p_l;
    let center = page_min + vec3<f32>(0.5 * p_l);

    var near_any_shell = false;
    var best_d: f32 = 1e30;
    var best_flora: f32 = 0.0;
    var best_d_sph: f32 = 1e30;
    var best_max_h: f32 = 0.0;

    for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
        let b = planets[i];
        let d_sph = precise_sphere_sdf(b, center);
        let max_h = b.cam_frac_1m.w;
        let shell_margin = half_diag + max_h * 1.15 + 24.0;
        if (d_sph < -shell_margin) {
            page_grids[slot] = GPU_PAGE_SOLID;
            return;
        }
        if (d_sph <= shell_margin) {
            near_any_shell = true;
            let d_eval = evaluate_single_body_sdf_brick(b, center, s_l);
            if (d_eval < best_d) {
                best_d = d_eval;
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
        let shell_margin = half_diag + max_h * 1.15 + 24.0;
        if (d_sph < -shell_margin) {
            page_grids[slot] = GPU_PAGE_SOLID;
            return;
        }
        if (d_sph <= shell_margin) {
            near_any_shell = true;
            let d_eval = evaluate_single_body_sdf_brick(b, center, s_l);
            if (d_eval < best_d) {
                best_d = d_eval;
                best_flora = b.biome_params.y;
                best_d_sph = d_sph;
                best_max_h = max_h;
            }
        }
    }

    if (!near_any_shell) {
        page_grids[slot] = GPU_PAGE_EMPTY;
        return;
    }

    // Conservative Lipschitz margins for a 64-voxel macro-page (+ tree canopy envelope guard)
    let empty_thresh = half_diag * 1.40;
    let solid_thresh = half_diag * 2.10;
    let extra_prop = select(
        0.0,
        min(p_l * 0.60, 18.0),
        s_l < 12.0 && best_flora > 0.05 && best_d_sph < best_max_h + 20.0,
    );

    if (best_d > empty_thresh + extra_prop) {
        page_grids[slot] = GPU_PAGE_EMPTY;
        return;
    }
    if (best_d < -solid_thresh) {
        page_grids[slot] = GPU_PAGE_SOLID;
        return;
    }

    // Surface-crossing macro-page:
    // - Only the single coarsest active level proactively bakes bricks (lightweight global safety floor).
    // - Immediate 1-page core bubble pre-allocates L2 sub-pages ONLY (0 proactive bricks; visible cells bake in 1 frame).
    let cam_page = (-lmeta.rel_origin_voxel.xyz) / p_l;
    let d_cam = max(
        abs(f32(lx) + 0.5 - cam_page.x),
        max(abs(f32(ly) + 0.5 - cam_page.y), abs(f32(lz) + 0.5 - cam_page.z)),
    );
    let in_frust = page_in_frustum(center, half_diag * 1.35 + p_l);
    let is_coarse_anchor = l >= classify_params.proactive_coarse_min_level
        && ((in_frust && (d_cam <= 8.0 || l >= 25u)) || d_cam <= 3.0);
    let is_core_bubble = d_cam <= 1.15;

    if (is_coarse_anchor || is_core_bubble) {
        let packed_page = (l << 18u) | (t_xyz.x << 12u) | (t_xyz.y << 6u) | t_xyz.z;
        if (!enqueue_proactive_page_demand(packed_page, is_coarse_anchor)) {
            if (is_coarse_anchor) {
                atomicStore(&alloc_state[4u + l], 1u);
                return;
            }
        }
    }

    page_grids[slot] = GPU_PAGE_SURFACE_UNALLOC;
}

/// Allocates sparse L2 sub-pages for ray-demanded & proactive macro-pages in demand_buf.
@compute @workgroup_size(64, 1, 1)
fn alloc_demand_pages(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let req_cnt = min(atomicLoad(&demand_buf[DEMAND_PAGE_COUNT_IDX]), MAX_DEMAND_PAGES);
    if (idx >= req_cnt) {
        return;
    }

    let raw_req = atomicLoad(&demand_buf[DEMAND_PAGE_LIST_OFF + idx]);
    let proactive = (raw_req >> 31u) & 1u;
    let packed_page = raw_req & 0x7FFFFFFFu;

    let l = (packed_page >> 18u) & 63u;
    let tpx = (packed_page >> 12u) & 63u;
    let tpy = (packed_page >> 6u) & 63u;
    let tpz = packed_page & 63u;
    if (l >= CLIPMAP_LEVELS) {
        return;
    }
    let lmeta = level_metas[l];
    if (lmeta.origin_mod.w == 0u) {
        return;
    }

    let slot = l * PAGE_SLOTS_PER_LEVEL + tpz * 4096u + tpy * 64u + tpx;
    if (page_grids[slot] != GPU_PAGE_SURFACE_UNALLOC) {
        return;
    }

    let sub_cap = atomicLoad(&alloc_state[116]);
    if (atomicLoad(&alloc_state[115]) >= sub_cap) {
        return;
    }
    let job_slot = atomicAdd(&alloc_state[115], 1u);
    if (job_slot >= sub_cap) {
        return;
    }

    let prev_sub_top = atomicSub(&alloc_state[113], 1u);
    let sub_idx = sub_page_free_stack[prev_sub_top - 1u];

    page_grids[slot] = GPU_PAGE_SUB_OFFSET + sub_idx;
    sub_page_meta[sub_idx] = packed_page;

    let lpx = (tpx + 64u - lmeta.origin_mod.x) & 63u;
    let lpy = (tpy + 64u - lmeta.origin_mod.y) & 63u;
    let lpz = (tpz + 64u - lmeta.origin_mod.z) & 63u;

    sub_page_jobs[job_slot] = SubPageJobGpu(
        vec4<u32>(lpx, lpy, lpz, sub_idx),
        vec4<u32>(l, proactive, 0u, 0u),
    );
}

/// Allocates 8x8x8 bricks for exact visible L2 cells demanded by fs_main on the previous frame.
/// Runs BEFORE classify_sub_pages so visible pixel brick demands have top priority and stale sub_idx
/// values (whose sub_pages slots are UNINIT = 0) are safely ignored.
@compute @workgroup_size(64, 1, 1)
fn alloc_demand_bricks(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let req_cnt = min(atomicLoad(&demand_buf[DEMAND_BRICK_COUNT_IDX]), MAX_DEMAND_BRICKS);
    if (idx >= req_cnt) {
        return;
    }

    let packed_brick = atomicLoad(&demand_buf[DEMAND_BRICK_LIST_OFF + idx]);
    let sub_idx = packed_brick >> 9u;
    let cell_idx = packed_brick & 511u;
    if (sub_idx >= MAX_SUB_PAGES) {
        return;
    }

    let page_meta = sub_page_meta[sub_idx];
    if (page_meta == 0xFFFFFFFFu) {
        return;
    }
    let l = (page_meta >> 18u) & 63u;
    let tpx = (page_meta >> 12u) & 63u;
    let tpy = (page_meta >> 6u) & 63u;
    let tpz = page_meta & 63u;
    if (l >= CLIPMAP_LEVELS) {
        return;
    }
    let lmeta = level_metas[l];
    if (lmeta.origin_mod.w == 0u) {
        return;
    }
    let page_slot = l * PAGE_SLOTS_PER_LEVEL + tpz * 4096u + tpy * 64u + tpx;
    if (page_grids[page_slot] != (GPU_PAGE_SUB_OFFSET + sub_idx)) {
        return;
    }

    let sub_slot = sub_idx * SUB_PAGE_SLOTS + cell_idx;
    let cell_val = sub_pages[sub_slot];
    if ((cell_val & GPU_CELL_UNBAKED_FLAG) == 0u) {
        return;
    }

    let brick_cap = atomicLoad(&alloc_state[112]);
    if (atomicLoad(&alloc_state[1]) >= brick_cap) {
        return;
    }
    let job_slot = atomicAdd(&alloc_state[1], 1u);
    if (job_slot >= brick_cap) {
        return;
    }

    let prev_top = atomicSub(&alloc_state[0], 1u);
    let brick_idx = free_stack[prev_top - 1u];
    sub_pages[sub_slot] = GPU_CELL_BRICK_OFFSET + brick_idx;

    let lpx = (tpx + 64u - lmeta.origin_mod.x) & 63u;
    let lpy = (tpy + 64u - lmeta.origin_mod.y) & 63u;
    let lpz = (tpz + 64u - lmeta.origin_mod.z) & 63u;
    let cx = cell_idx & 7u;
    let cy = (cell_idx >> 3u) & 7u;
    let cz = cell_idx >> 6u;

    let s_l = lmeta.rel_origin_voxel.w;
    let b_l = s_l * 8.0;
    let cell_min = lmeta.rel_origin_voxel.xyz
        + vec3<f32>(f32(lpx * 8u + cx), f32(lpy * 8u + cy), f32(lpz * 8u + cz)) * b_l;
    let best_kind = (cell_val >> 8u) & 3u;
    let best_idx = cell_val & 0xFFu;

    brick_jobs[job_slot] = BrickJobGpu(
        vec4<f32>(cell_min, s_l),
        vec4<u32>(brick_idx, sub_slot, best_idx, best_kind),
    );
    atomicAdd(&alloc_state[2], 1u);
}

/// Populates indirect dispatch args for classify_sub_pages (1 WG of 8x8x8 per newly allocated sub-page).
@compute @workgroup_size(1, 1, 1)
fn prepare_sub_classify_indirect() {
    let cap = atomicLoad(&alloc_state[116]);
    let cnt = min(atomicLoad(&alloc_state[115]), cap);
    classify_sub_indirect[0] = cnt;
    classify_sub_indirect[1] = 1u;
    classify_sub_indirect[2] = 1u;
    classify_sub_indirect[3] = 0u;
}

/// Classifies all 8^3 = 512 brick cells inside each newly allocated L2 sub-page.
/// Proactive coarse/core sub-pages eagerly claim & bake bricks; fine ray-demanded sub-pages
/// mark surface cells UNBAKED so fs_main demands only the exact visible bricks.
@compute @workgroup_size(1, 8, 8)
fn classify_sub_pages(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job = sub_page_jobs[wg_id.x];
    let lpx = job.page_local_sub.x;
    let lpy = job.page_local_sub.y;
    let lpz = job.page_local_sub.z;
    let sub_idx = job.page_local_sub.w;
    let l = job.sub_meta.x;
    let proactive_bake = job.sub_meta.y != 0u;

    if (sub_idx >= MAX_SUB_PAGES || l >= CLIPMAP_LEVELS) {
        return;
    }

    let lmeta = level_metas[l];
    let s_l = lmeta.rel_origin_voxel.w;
    let b_l = s_l * 8.0;
    let half_diag = 0.8660254 * b_l;
    let yz_off = lid.z * 64u + lid.y * 8u;

    for (var lx: u32 = 0u; lx < 8u; lx = lx + 1u) {
        let cell_min = lmeta.rel_origin_voxel.xyz
            + vec3<f32>(f32(lpx * 8u + lx), f32(lpy * 8u + lid.y), f32(lpz * 8u + lid.z)) * b_l;
        let center = cell_min + vec3<f32>(0.5 * b_l);

        let cell_idx = yz_off + lx;
        let sub_slot = sub_idx * SUB_PAGE_SLOTS + cell_idx;

        var near_any_shell = false;
        var deep_solid = false;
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
                deep_solid = true;
                break;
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

        if (!deep_solid) {
            for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
                let b = moons[i];
                let d_sph = precise_sphere_sdf(b, center);
                let max_h = b.cam_frac_1m.w;
                let shell_margin = half_diag + max_h * 1.15 + 16.0;
                if (d_sph < -shell_margin) {
                    deep_solid = true;
                    break;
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
        }

        if (deep_solid) {
            sub_pages[sub_slot] = GPU_CELL_SOLID;
            continue;
        }
        if (!near_any_shell) {
            sub_pages[sub_slot] = GPU_CELL_EMPTY;
            continue;
        }

        let empty_thresh = half_diag * 1.45;
        let solid_thresh = half_diag * 2.15;
        let extra_prop = select(
            0.0,
            min(b_l * 0.65, 3.0),
            s_l < 6.0 && best_flora > 0.05 && best_d_sph < best_max_h + 14.0,
        );

        if (best_d > empty_thresh + extra_prop) {
            sub_pages[sub_slot] = GPU_CELL_EMPTY;
            continue;
        }
        if (best_d < -solid_thresh) {
            sub_pages[sub_slot] = GPU_CELL_SOLID;
            continue;
        }

        let unbaked_tag = GPU_CELL_UNBAKED_FLAG | ((best_kind & 3u) << 8u) | (best_idx & 0xFFu);

        if (proactive_bake) {
            let brick_cap = atomicLoad(&alloc_state[112]);
            if (atomicLoad(&alloc_state[1]) < brick_cap) {
                let job_slot = atomicAdd(&alloc_state[1], 1u);
                if (job_slot < brick_cap) {
                    let prev_top = atomicSub(&alloc_state[0], 1u);
                    let brick_idx = free_stack[prev_top - 1u];
                    sub_pages[sub_slot] = GPU_CELL_BRICK_OFFSET + brick_idx;
                    brick_jobs[job_slot] = BrickJobGpu(
                        vec4<f32>(cell_min, s_l),
                        vec4<u32>(brick_idx, sub_slot, best_idx, best_kind),
                    );
                    atomicAdd(&alloc_state[2], 1u);
                    continue;
                }
            }
        }

        sub_pages[sub_slot] = unbaked_tag;
    }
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

var<workgroup> wg_best_abs_d: array<f32, 64>;
var<workgroup> wg_best_pos: array<vec3<f32>, 64>;
var<workgroup> wg_best_body_kind: array<u32, 64>;
var<workgroup> wg_best_body_idx: array<u32, 64>;
var<workgroup> wg_sdf: array<f32, 512>;
var<workgroup> wg_sum_n: array<vec4<f32>, 64>;
var<workgroup> wg_min_d: array<f32, 64>;
var<workgroup> wg_d_max: array<f32, 64>;
var<workgroup> wg_plane_params: vec4<f32>;
var<workgroup> wg_oct_packed: u32;

fn oct_encode_u16(n: vec3<f32>) -> u32 {
    let inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = n.xy * inv_l1;
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = vec2<f32>((1.0 - abs(p.y)) * sx, (1.0 - abs(p.x)) * sy);
    }
    let ox = u32(clamp(floor((p.x * 0.5 + 0.5) * 254.0 + 0.5), 0.0, 254.0));
    let oy = u32(clamp(floor((p.y * 0.5 + 0.5) * 254.0 + 0.5), 0.0, 254.0));
    return (oy << 8u) | ox;
}

fn oct_decode_u16(bits: u32) -> vec3<f32> {
    let ox = f32(bits & 255u) * (1.0 / 127.0) - 1.0;
    let oy = f32((bits >> 8u) & 255u) * (1.0 / 127.0) - 1.0;
    var n = vec3<f32>(ox, oy, 1.0 - abs(ox) - abs(oy));
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, n.x >= 0.0);
        let sy = select(-1.0, 1.0, n.y >= 0.0);
        n = vec3<f32>((1.0 - abs(n.y)) * sx, (1.0 - abs(n.x)) * sy, n.z);
    }
    return normalize(n);
}

/// Evaluates the procedural SDF across an 8x8x8 brick at seam-free i/7.0 boundary points
/// and writes directly into the 1-channel r8snorm (or fallback rgba8snorm) 3D brick atlas via textureStore.
/// Also computes one dominant 8-bit surface material_id per brick AND a 4-byte watertight conservative
/// half-space plane (bit 30 in sub_pages gates zero-cost runtime skip on planar/empty bricks).
@compute @workgroup_size(1, 8, 8)
fn bake_bricks(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job_idx = wg_id.x;
    let job = brick_jobs[job_idx];
    let brick_idx = job.job_meta.x;
    let sub_slot = job.job_meta.y;
    let valid_brick = brick_idx < ATLAS_MAX_BRICKS;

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
    let tid = z * 8u + y;

    var local_best_abs: f32 = 1e30;
    var local_best_p: vec3<f32> = cell_min + vec3<f32>(0.5 * brick_size);
    var local_best_kind: u32 = body_kind;
    var local_best_idx: u32 = body_idx;
    var local_min_d: f32 = 1e30;

    if (valid_brick) {
        if (tid == 0u) {
            brick_bake_frame[brick_idx] = classify_params.frame_index;
        }

        let bx = brick_idx & 63u;
        let by = (brick_idx >> 6u) & 63u;
        let bz = brick_idx >> 12u;
        let atlas_origin = vec3<u32>(bx * 8u, by * 8u, bz * 8u);

        for (var x: u32 = 0u; x < 8u; x = x + 1u) {
            let p = cell_min + vec3<f32>(f32(x), f32(y), f32(z)) * step_7;
            var d: f32 = norm_range;
            var hit_kind: u32 = body_kind;
            var hit_idx: u32 = body_idx;

            if (body_kind == 1u && body_idx < frame.counts.y) {
                d = evaluate_single_body_sdf_brick(planets[body_idx], p, voxel_spacing);
            } else if (body_kind == 2u && body_idx < frame.counts.z) {
                d = evaluate_single_body_sdf_brick(moons[body_idx], p, voxel_spacing);
            } else {
                for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
                    let di = evaluate_single_body_sdf_brick(planets[i], p, voxel_spacing);
                    if (di < d) {
                        d = di;
                        hit_kind = 1u;
                        hit_idx = i;
                    }
                }
                for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
                    let di = evaluate_single_body_sdf_brick(moons[i], p, voxel_spacing);
                    if (di < d) {
                        d = di;
                        hit_kind = 2u;
                        hit_idx = i;
                    }
                }
            }

            wg_sdf[(z << 6u) | (y << 3u) | x] = d;
            local_min_d = min(local_min_d, d);

            let ad = abs(d);
            if (ad < local_best_abs) {
                local_best_abs = ad;
                local_best_p = p;
                local_best_kind = hit_kind;
                local_best_idx = hit_idx;
            }

            let d_norm = clamp(d * inv_norm, -1.0, 1.0);
            textureStore(
                brick_atlas_storage,
                atlas_origin + vec3<u32>(x, y, z),
                vec4<f32>(d_norm, 0.0, 0.0, 1.0),
            );
        }
    }

    wg_best_abs_d[tid] = local_best_abs;
    wg_best_pos[tid] = local_best_p;
    wg_best_body_kind[tid] = local_best_kind;
    wg_best_body_idx[tid] = local_best_idx;
    wg_min_d[tid] = local_min_d;
    workgroupBarrier();

    // Pass A: Accumulate surface-band finite-difference normals for dominant plane orientation
    var sum_n = vec3<f32>(0.0);
    var n_cnt: f32 = 0.0;
    if (valid_brick) {
        let ym = select(y - 1u, 0u, y == 0u);
        let yp = select(y + 1u, 7u, y == 7u);
        let zm = select(z - 1u, 0u, z == 0u);
        let zp = select(z + 1u, 7u, z == 7u);
        let inv_dy = 1.0 / f32(yp - ym);
        let inv_dz = 1.0 / f32(zp - zm);
        let band = voxel_spacing * 2.5;
        for (var x: u32 = 0u; x < 8u; x = x + 1u) {
            let d = wg_sdf[(z << 6u) | (y << 3u) | x];
            if (abs(d) <= band) {
                let xm = select(x - 1u, 0u, x == 0u);
                let xp = select(x + 1u, 7u, x == 7u);
                let gx = (wg_sdf[(z << 6u) | (y << 3u) | xp] - wg_sdf[(z << 6u) | (y << 3u) | xm]) / f32(xp - xm);
                let gy = (wg_sdf[(z << 6u) | (yp << 3u) | x] - wg_sdf[(z << 6u) | (ym << 3u) | x]) * inv_dy;
                let gz = (wg_sdf[(zp << 6u) | (y << 3u) | x] - wg_sdf[(zm << 6u) | (y << 3u) | x]) * inv_dz;
                let g = vec3<f32>(gx, gy, gz);
                let gl = length(g);
                if (gl > 1e-6) {
                    sum_n = sum_n + g / gl;
                    n_cnt = n_cnt + 1.0;
                }
            }
        }
    }
    wg_sum_n[tid] = vec4<f32>(sum_n, n_cnt);
    workgroupBarrier();

    if (tid == 0u) {
        var total_n = vec3<f32>(0.0);
        var total_cnt: f32 = 0.0;
        var brick_min_d: f32 = 1e30;
        for (var i: u32 = 0u; i < 64u; i = i + 1u) {
            let sn = wg_sum_n[i];
            total_n = total_n + sn.xyz;
            total_cnt = total_cnt + sn.w;
            brick_min_d = min(brick_min_d, wg_min_d[i]);
        }
        if (valid_brick && brick_min_d > voxel_spacing * 3.4) {
            // Completely clear brick (all 512 samples > 2.5 voxels from any surface): fast-skip whole brick!
            let oct_up = oct_encode_u16(vec3<f32>(0.0, 1.0, 0.0));
            wg_oct_packed = oct_up;
            wg_plane_params = vec4<f32>(0.0, 1.0, 0.0, 2.0);
        } else if (valid_brick && total_cnt > 0.5) {
            let len_n = length(total_n);
            let coherence = len_n / total_cnt;
            if (coherence >= 0.65 && len_n > 1e-5) {
                let n_raw = total_n / len_n;
                let oct_bits = oct_encode_u16(n_raw);
                let n_q = oct_decode_u16(oct_bits);
                wg_oct_packed = oct_bits;
                wg_plane_params = vec4<f32>(n_q, 1.0);
            } else {
                wg_oct_packed = 0u;
                wg_plane_params = vec4<f32>(0.0, 1.0, 0.0, 0.0);
            }
        } else {
            wg_oct_packed = 0u;
            wg_plane_params = vec4<f32>(0.0, 1.0, 0.0, 0.0);
        }
    }
    workgroupBarrier();

    // Pass B: Project all solid/near-zero samples onto exact decoded normal N_q with watertight 1/7 sub-cube bound
    let p_mode = wg_plane_params.w;
    var local_d_max: f32 = -2.0;
    if (valid_brick && p_mode == 1.0) {
        let n_q = wg_plane_params.xyz;
        let subcube_pad = (abs(n_q.x) + abs(n_q.y) + abs(n_q.z)) * (1.0 / 7.0);
        let qy = f32(y) * (1.0 / 7.0) - 0.5;
        let qz = f32(z) * (1.0 / 7.0) - 0.5;
        let solid_thresh = voxel_spacing * 0.15;
        for (var x: u32 = 0u; x < 8u; x = x + 1u) {
            let d = wg_sdf[(z << 6u) | (y << 3u) | x];
            if (d <= solid_thresh) {
                let qx = f32(x) * (1.0 / 7.0) - 0.5;
                let proj = dot(vec3<f32>(qx, qy, qz), n_q) + subcube_pad;
                local_d_max = max(local_d_max, proj);
            }
        }
    }
    wg_d_max[tid] = local_d_max;
    workgroupBarrier();

    if (tid == 0u && valid_brick) {
        // 1. Pack & store 4-byte conservative brick plane + set bit 30 in sub_pages when valid
        var plane_valid = false;
        var d_plane: f32 = 1.0;
        if (p_mode == 2.0) {
            plane_valid = true;
            d_plane = -0.99;
        } else if (p_mode == 1.0) {
            var d_max: f32 = -2.0;
            for (var i: u32 = 0u; i < 64u; i = i + 1u) {
                d_max = max(d_max, wg_d_max[i]);
            }
            if (d_max > -1.5) {
                let n_q = wg_plane_params.xyz;
                let half_proj = 0.5 * (abs(n_q.x) + abs(n_q.y) + abs(n_q.z));
                let empty_slab = half_proj - d_max;
                if (empty_slab >= 0.12 && d_max <= 0.99) {
                    plane_valid = true;
                    d_plane = d_max;
                }
            }
        }
        if (plane_valid) {
            // Round UP via ceil so 15-bit quantization NEVER underestimates the conservative plane offset
            let dq = u32(clamp(ceil((d_plane * 0.5 + 0.5) * 32767.0), 0.0, 32767.0));
            brick_planes[brick_idx] = (1u << 31u) | (dq << 16u) | (wg_oct_packed & 0xFFFFu);
            let expected = GPU_CELL_BRICK_OFFSET + brick_idx;
            if (sub_slot < (MAX_SUB_PAGES * SUB_PAGE_SLOTS) && sub_pages[sub_slot] == expected) {
                sub_pages[sub_slot] = expected | GPU_CELL_PLANE_FLAG;
            }
        } else {
            brick_planes[brick_idx] = 0u;
        }

        // 2. Dominant surface material_id (1 byte/brick) for GI & shadow translucency
        var best_abs: f32 = wg_best_abs_d[0];
        var best_lane: u32 = 0u;
        for (var i: u32 = 1u; i < 64u; i = i + 1u) {
            let v = wg_best_abs_d[i];
            if (v < best_abs) {
                best_abs = v;
                best_lane = i;
            }
        }
        let bp = wg_best_pos[best_lane];
        let bk = wg_best_body_kind[best_lane];
        let bi = wg_best_body_idx[best_lane];
        var dom_mat: u32 = 0u;
        if (bk == 1u && bi < frame.counts.y) {
            dom_mat = evaluate_surface_mat_id(planets[bi], bp, voxel_spacing);
        } else if (bk == 2u && bi < frame.counts.z) {
            dom_mat = evaluate_surface_mat_id(moons[bi], bp, voxel_spacing);
        }

        let word_idx = brick_idx >> 2u;
        let shift = (brick_idx & 3u) * 8u;
        let clear_mask = ~(0xFFu << shift);
        let mat_byte = (dom_mat & 0xFFu) << shift;
        var cur = atomicLoad(&brick_mat_id[word_idx]);
        for (var attempt: u32 = 0u; attempt < 16u; attempt = attempt + 1u) {
            let next = (cur & clear_mask) | mat_byte;
            let res = atomicCompareExchangeWeak(&brick_mat_id[word_idx], cur, next);
            if (res.exchanged) {
                break;
            }
            cur = res.old_value;
        }
    }
}
