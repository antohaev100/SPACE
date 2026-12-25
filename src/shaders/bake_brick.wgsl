// GPU-driven 2-level sparse clipmap allocator:
//   - 2-stage toroidal macro-page & L2 sub-page reclamation (64^3 x 8^3)
//   - Macro-page classification + hybrid proactive-coarse & core-bubble seeding
//   - Lock-free ray-guided L1 sub-page & L2 brick demand allocation
//   - Direct 8x8x8 rgba8snorm (.r SDF + .g hard material_id) textureStore baking
// Concatenated after sdf.wgsl in renderer.rs.

struct BrickJobGpu {
    rel_min_voxel: vec4<f32>, // xyz = camera-relative cell min corner, w = voxel_spacing s(L)
    job_meta: vec4<u32>,      // x = brick_index, y = level, z = body_index, w = body_kind (1=planet, 2=moon)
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
//   [117]     = small_slab_free_top (init SMALL_SLAB_COUNT = 524288)
//   [118]     = large_slab_free_top (init LARGE_SLAB_COUNT = 65536)

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> planets: array<BodyGpu, 32>;
@group(0) @binding(2) var<uniform> moons: array<BodyGpu, 32>;
@group(0) @binding(3) var<storage, read> level_metas: array<LevelMeta>;
@group(0) @binding(4) var<storage, read_write> page_grids: array<u32>;
@group(0) @binding(5) var<storage, read_write> free_stack: array<u32>;
@group(0) @binding(6) var<storage, read_write> alloc_state: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> brick_jobs: array<BrickJobGpu>;
@group(0) @binding(8) var<uniform> classify_params: ClassifyParamsGpu;
@group(0) @binding(9) var<storage, read> reclaim_tasks: array<ReclaimTaskGpu>;
@group(0) @binding(10) var<storage, read_write> bake_indirect: array<u32>;
@group(0) @binding(11) var brick_occ_write: texture_storage_2d<rgba32uint, write>;
@group(0) @binding(12) var<storage, read_write> brick_bake_frame: array<u32>;
@group(0) @binding(13) var<storage, read_write> sub_pages: array<u32>;
@group(0) @binding(14) var<storage, read_write> sub_page_free_stack: array<u32>;
@group(0) @binding(15) var<storage, read_write> sub_page_meta: array<u32>;
@group(0) @binding(16) var<storage, read_write> reclaim_sub_queue: array<u32>;
@group(0) @binding(17) var<storage, read_write> sub_page_jobs: array<SubPageJobGpu>;
@group(0) @binding(18) var<storage, read_write> demand_buf: array<atomic<u32>>;
@group(0) @binding(19) var<storage, read_write> reclaim_sub_indirect: array<u32>;
@group(0) @binding(20) var<storage, read_write> classify_sub_indirect: array<u32>;
@group(0) @binding(21) var<storage, read_write> surface_payload: array<u32>;
@group(0) @binding(22) var brick_meta_read: texture_2d<u32>;
@group(0) @binding(23) var brick_meta_write: texture_storage_2d<rgba32uint, write>;
@group(0) @binding(24) var<storage, read_write> slab_free_stack: array<u32>;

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

/// Initializes GPU brick, L2 sub-page, and surface-payload slab free stacks on startup / reset.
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
    if (idx < SMALL_SLAB_COUNT) {
        slab_free_stack[idx] = idx;
    }
    if (idx < LARGE_SLAB_COUNT) {
        slab_free_stack[SMALL_SLAB_COUNT + idx] = idx;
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
        atomicStore(&alloc_state[117], SMALL_SLAB_COUNT);
        atomicStore(&alloc_state[118], LARGE_SLAB_COUNT);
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
    if (atomicLoad(&alloc_state[0]) >= 294912u
        && atomicLoad(&alloc_state[113]) >= 6144u
        && atomicLoad(&alloc_state[117]) >= 49152u
        && atomicLoad(&alloc_state[118]) >= 8192u)
    {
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

/// Stage 2 Reclamation: clears all 8^3 = 512 slots of each freed L2 sub-page, returns baked bricks
/// to free_stack, and returns each brick's surface_payload slab to slab_free_stack (zero leaks!).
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
            if (old >= GPU_CELL_BRICK_OFFSET && old < GPU_CELL_UNBAKED_FLAG) {
                let brick_idx = old - GPU_CELL_BRICK_OFFSET;
                if (brick_idx < ATLAS_MAX_BRICKS) {
                    let bmeta = textureLoad(brick_meta_read, vec2<i32>(brick_meta_coord(brick_idx)), 0);
                    let slab_meta = bmeta.w;
                    if ((slab_meta & SLAB_HAS_FLAG) != 0u) {
                        let slab_idx = slab_meta & 0x00FFFFFFu;
                        if ((slab_meta & SLAB_LARGE_FLAG) != 0u) {
                            if (slab_idx < LARGE_SLAB_COUNT) {
                                let spos = atomicAdd(&alloc_state[118], 1u);
                                if (spos < LARGE_SLAB_COUNT) {
                                    slab_free_stack[SMALL_SLAB_COUNT + spos] = slab_idx;
                                }
                            }
                        } else if (slab_idx < SMALL_SLAB_COUNT) {
                            let spos = atomicAdd(&alloc_state[117], 1u);
                            if (spos < SMALL_SLAB_COUNT) {
                                slab_free_stack[spos] = slab_idx;
                            }
                        }
                    }
                    let pos = atomicAdd(&alloc_state[0], 1u);
                    if (pos < ATLAS_MAX_BRICKS) {
                        free_stack[pos] = brick_idx;
                    }
                    atomicAdd(&alloc_state[3], 1u);
                }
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

var<workgroup> wg_sdf: array<f32, 512>;
var<workgroup> wg_mat: array<u32, 128>;
var<workgroup> wg_row_bits: array<u32, 64>;
var<workgroup> wg_row_max_d: array<f32, 64>;
var<workgroup> wg_occ: array<u32, 16>;
var<workgroup> wg_exp: array<u32, 16>;
var<workgroup> wg_exp_prefix: array<u32, 16>;
var<workgroup> wg_mip: array<u32, 2>;
var<workgroup> wg_radial_up: vec3<f32>;
var<workgroup> wg_slab_offset: u32;
var<workgroup> wg_slab_meta: u32;
var<workgroup> wg_pruned: u32;
var<workgroup> wg_first_mat: u32;

fn pack_x2_to_4bits(b8: u32) -> u32 {
    return select(0u, 1u, (b8 & 0x03u) != 0u)
        | select(0u, 2u, (b8 & 0x0Cu) != 0u)
        | select(0u, 4u, (b8 & 0x30u) != 0u)
        | select(0u, 8u, (b8 & 0xC0u) != 0u);
}

fn try_alloc_small_slab() -> u32 {
    var cur = atomicLoad(&alloc_state[117]);
    for (var attempt: u32 = 0u; attempt < 128u; attempt = attempt + 1u) {
        if (cur == 0u) {
            return 0xFFFFFFFFu;
        }
        let res = atomicCompareExchangeWeak(&alloc_state[117], cur, cur - 1u);
        if (res.exchanged) {
            return slab_free_stack[cur - 1u];
        }
        cur = res.old_value;
    }
    return 0xFFFFFFFFu;
}

fn try_alloc_large_slab() -> u32 {
    var cur = atomicLoad(&alloc_state[118]);
    for (var attempt: u32 = 0u; attempt < 128u; attempt = attempt + 1u) {
        if (cur == 0u) {
            return 0xFFFFFFFFu;
        }
        let res = atomicCompareExchangeWeak(&alloc_state[118], cur, cur - 1u);
        if (res.exchanged) {
            return slab_free_stack[SMALL_SLAB_COUNT + (cur - 1u)];
        }
        cur = res.old_value;
    }
    return 0xFFFFFFFFu;
}

fn eval_bake_sdf_and_mat(body_kind: u32, body_idx: u32, p: vec3<f32>, voxel_spacing: f32) -> vec2<f32> {
    if (body_kind == 1u && body_idx < frame.counts.y) {
        return evaluate_single_body_sdf_and_mat_brick(planets[body_idx], p, voxel_spacing);
    }
    if (body_kind == 2u && body_idx < frame.counts.z) {
        return evaluate_single_body_sdf_and_mat_brick(moons[body_idx], p, voxel_spacing);
    }
    var best = vec2<f32>(1e30, 0.0);
    for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
        let r = evaluate_single_body_sdf_and_mat_brick(planets[i], p, voxel_spacing);
        if (r.x < best.x) {
            best = r;
        }
    }
    for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
        let r = evaluate_single_body_sdf_and_mat_brick(moons[i], p, voxel_spacing);
        if (r.x < best.x) {
            best = r;
        }
    }
    return best;
}

fn compute_brick_fallback_up(body_kind: u32, body_idx: u32, brick_center: vec3<f32>) -> vec3<f32> {
    var center = vec3<f32>(0.0);
    if (body_kind == 1u && body_idx < frame.counts.y) {
        center = planets[body_idx].rel_pos_radius.xyz;
    } else if (body_kind == 2u && body_idx < frame.counts.z) {
        center = moons[body_idx].rel_pos_radius.xyz;
    }
    let v = brick_center - center;
    let l2 = dot(v, v);
    if (l2 > 1e-18) {
        return v * inverseSqrt(l2);
    }
    return vec3<f32>(0.0, 1.0, 0.0);
}

/// Evaluates the procedural SDF + material ID in ONE uniform pass across an 8x8x8 brick:
///   1. Packs 512-bit binary occupancy (64 B/brick -> brick_occ_write) + 64-bit 4x4x4 coarse mip mask.
///   2. Exact zero-halo empty pruning (`or_all == 0`) & interior solid pruning (`and_all == all1 && max_d < -s_l`).
///   3. Computes 100% of smooth 2nd-order normals directly from `wg_sdf` shared memory (ZERO extra SDF calls!)
///      and packs (oct16 normal, mat_id) into the 2-tier lock-free surface_payload slab pool!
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
    let body_idx = job.job_meta.z;
    let body_kind = job.job_meta.w;

    let y = lid.y;
    let z = lid.z;
    let tid = z * 8u + y;

    // Stage 1: Single-pass uniform 8x8x8 SDF + material evaluation into workgroup shared memory
    var row_mask: u32 = 0u;
    var row_max_d: f32 = -1e30;
    var mat_lo: u32 = 0u;
    var mat_hi: u32 = 0u;
    if (valid_brick) {
        let row_base = (z << 6u) | (y << 3u);
        for (var x: u32 = 0u; x < 8u; x = x + 1u) {
            let p = cell_min + (vec3<f32>(f32(x), f32(y), f32(z)) + vec3<f32>(0.5)) * voxel_spacing;
            let dm = eval_bake_sdf_and_mat(body_kind, body_idx, p, voxel_spacing);
            let d = dm.x;
            let mid = min(u32(dm.y + 0.5), MATERIALS_PER_BODY - 1u);
            wg_sdf[row_base | x] = d;
            row_max_d = max(row_max_d, d);
            if (d <= 0.0) {
                row_mask = row_mask | (1u << x);
            }
            if (x < 4u) {
                mat_lo = mat_lo | ((mid & 0x3Fu) << (x * 8u));
            } else {
                mat_hi = mat_hi | ((mid & 0x3Fu) << ((x - 4u) * 8u));
            }
        }
    }
    wg_row_bits[tid] = row_mask;
    wg_row_max_d[tid] = row_max_d;
    wg_mat[tid * 2u] = mat_lo;
    wg_mat[tid * 2u + 1u] = mat_hi;
    workgroupBarrier();

    // Stage 2a: Pack 16 x u32 occupancy words (first 16 threads)
    if (tid < 16u) {
        let wz = tid >> 1u;
        let wy_base = (tid & 1u) * 4u;
        let r0 = wg_row_bits[wz * 8u + wy_base + 0u];
        let r1 = wg_row_bits[wz * 8u + wy_base + 1u];
        let r2 = wg_row_bits[wz * 8u + wy_base + 2u];
        let r3 = wg_row_bits[wz * 8u + wy_base + 3u];
        wg_occ[tid] = r0 | (r1 << 8u) | (r2 << 16u) | (r3 << 24u);
    }
    workgroupBarrier();

    // Stage 2b: Exact empty / interior-solid pruning, 4x4x4 mip reduction, exposed-surface prefix sum & slab alloc
    if (tid == 0u) {
        wg_pruned = 0u;
        wg_slab_offset = 0xFFFFFFFFu;
        wg_slab_meta = 0u;
        wg_first_mat = 0u;
        wg_mip[0] = 0u;
        wg_mip[1] = 0u;
        wg_radial_up = compute_brick_fallback_up(body_kind, body_idx, cell_min + vec3<f32>(4.0 * voxel_spacing));

        if (valid_brick) {
            var or_all: u32 = 0u;
            var and_all: u32 = 0xFFFFFFFFu;
            for (var w: u32 = 0u; w < 16u; w = w + 1u) {
                let ow = wg_occ[w];
                or_all = or_all | ow;
                and_all = and_all & ow;
            }

            var brick_max_d: f32 = -1e30;
            if (and_all == 0xFFFFFFFFu) {
                for (var r: u32 = 0u; r < 64u; r = r + 1u) {
                    brick_max_d = max(brick_max_d, wg_row_max_d[r]);
                }
            }

            let is_all_empty = (or_all == 0u);
            // Keep solid bricks whose outer voxel sits within 1 voxel of d=0 so rays stepping from
            // an adjacent EMPTY brick never lose smooth prebaked normals & material IDs at a brick face!
            let is_deep_solid = (and_all == 0xFFFFFFFFu) && (brick_max_d < -voxel_spacing);
            if ((is_all_empty || is_deep_solid) && sub_slot < (MAX_SUB_PAGES * SUB_PAGE_SLOTS)) {
                let expected = GPU_CELL_BRICK_OFFSET + brick_idx;
                if (sub_pages[sub_slot] == expected) {
                    sub_pages[sub_slot] = select(GPU_CELL_SOLID, GPU_CELL_EMPTY, is_all_empty);
                    let pos = atomicAdd(&alloc_state[0], 1u);
                    if (pos < ATLAS_MAX_BRICKS) {
                        free_stack[pos] = brick_idx;
                    }
                    atomicAdd(&alloc_state[3], 1u);
                    wg_pruned = 1u;
                }
            }

            if (wg_pruned == 0u) {
                brick_bake_frame[brick_idx] = classify_params.frame_index;

                // Build 64-bit 4x4x4 coarse occupancy mip mask (mip_lo = mz 0..1, mip_hi = mz 2..3)
                var mip_lo: u32 = 0u;
                var mip_hi: u32 = 0u;
                for (var mz: u32 = 0u; mz < 4u; mz = mz + 1u) {
                    let lo_z = wg_occ[mz * 4u + 0u] | wg_occ[mz * 4u + 2u];
                    let hi_z = wg_occ[mz * 4u + 1u] | wg_occ[mz * 4u + 3u];
                    let y01 = (lo_z & 0xFFu) | ((lo_z >> 8u) & 0xFFu);
                    let y23 = ((lo_z >> 16u) & 0xFFu) | ((lo_z >> 24u) & 0xFFu);
                    let y45 = (hi_z & 0xFFu) | ((hi_z >> 8u) & 0xFFu);
                    let y67 = ((hi_z >> 16u) & 0xFFu) | ((hi_z >> 24u) & 0xFFu);
                    let slice16 = pack_x2_to_4bits(y01)
                        | (pack_x2_to_4bits(y23) << 4u)
                        | (pack_x2_to_4bits(y45) << 8u)
                        | (pack_x2_to_4bits(y67) << 12u);
                    if (mz == 0u) {
                        mip_lo = mip_lo | slice16;
                    } else if (mz == 1u) {
                        mip_lo = mip_lo | (slice16 << 16u);
                    } else if (mz == 2u) {
                        mip_hi = mip_hi | slice16;
                    } else {
                        mip_hi = mip_hi | (slice16 << 16u);
                    }
                }
                wg_mip[0] = mip_lo;
                wg_mip[1] = mip_hi;

                // Compute deterministic exposed-surface mask & exclusive popcnt prefix sum
                var total_exp: u32 = 0u;
                var best_dom_abs_d: f32 = 1e30;
                var best_dom_mat: u32 = 0u;
                for (var w: u32 = 0u; w < 16u; w = w + 1u) {
                    let cur = wg_occ[w];
                    let y_pair = wg_occ[w ^ 1u];
                    var z_minus: u32 = 0u;
                    if (w >= 2u) {
                        z_minus = wg_occ[w - 2u];
                    }
                    var z_plus: u32 = 0u;
                    if (w < 14u) {
                        z_plus = wg_occ[w + 2u];
                    }
                    let exp_w = compute_exposed_word_from_neighbors(w, cur, y_pair, z_minus, z_plus);
                    wg_exp[w] = exp_w;
                    wg_exp_prefix[w] = total_exp;
                    total_exp = total_exp + countOneBits(exp_w);
                    if (exp_w != 0u) {
                        let b_idx = countTrailingZeros(exp_w);
                        let v_idx = (w << 5u) | b_idx;
                        let ad = abs(wg_sdf[v_idx]);
                        if (ad < best_dom_abs_d) {
                            best_dom_abs_d = ad;
                            let row_id = v_idx >> 3u;
                            let vx = v_idx & 7u;
                            let mword = wg_mat[row_id * 2u + (vx >> 2u)];
                            best_dom_mat = (mword >> ((vx & 3u) * 8u)) & 0x3Fu;
                        }
                    }
                }
                wg_first_mat = best_dom_mat;

                // Allocate compact surface_payload slab (small 256 u32 or large 512 u32)
                if (total_exp > 0u) {
                    if (total_exp <= SMALL_SLAB_WORDS) {
                        let s_idx = try_alloc_small_slab();
                        if (s_idx != 0xFFFFFFFFu) {
                            wg_slab_offset = s_idx * SMALL_SLAB_WORDS;
                            wg_slab_meta = SLAB_HAS_FLAG | s_idx;
                        } else {
                            let l_idx = try_alloc_large_slab();
                            if (l_idx != 0xFFFFFFFFu) {
                                wg_slab_offset = LARGE_SLAB_BASE_OFFSET + l_idx * LARGE_SLAB_WORDS;
                                wg_slab_meta = SLAB_HAS_FLAG | SLAB_LARGE_FLAG | l_idx;
                            }
                        }
                    } else {
                        let l_idx = try_alloc_large_slab();
                        if (l_idx != 0xFFFFFFFFu) {
                            wg_slab_offset = LARGE_SLAB_BASE_OFFSET + l_idx * LARGE_SLAB_WORDS;
                            wg_slab_meta = SLAB_HAS_FLAG | SLAB_LARGE_FLAG | l_idx;
                        }
                    }
                }

                // Store 64-byte occupancy bitmask (4 x rgba32uint texels)
                for (var q: u32 = 0u; q < 4u; q = q + 1u) {
                    textureStore(
                        brick_occ_write,
                        vec2<i32>(brick_occ_coord(brick_idx, q)),
                        vec4<u32>(
                            wg_occ[q * 4u + 0u],
                            wg_occ[q * 4u + 1u],
                            wg_occ[q * 4u + 2u],
                            wg_occ[q * 4u + 3u],
                        ),
                    );
                }

                // Store 16-byte brick metadata (4x4x4 mip + surface_offset + slab_meta + dom_mat)
                let final_meta = wg_slab_meta | ((wg_first_mat & 63u) << 24u);
                textureStore(
                    brick_meta_write,
                    vec2<i32>(brick_meta_coord(brick_idx)),
                    vec4<u32>(wg_mip[0], wg_mip[1], wg_slab_offset, final_meta),
                );
            }
        }
    }
    workgroupBarrier();

    // Stage 3: Pack smooth 2nd-order shared-memory normals + pre-evaluated material IDs (ZERO extra SDF calls!)
    if (valid_brick && wg_pruned == 0u && wg_slab_offset != 0xFFFFFFFFu) {
        let w = (z << 1u) | (y >> 2u);
        let row_shift = (y & 3u) * 8u;
        let exp_w = wg_exp[w];
        let exp_row = (exp_w >> row_shift) & 0xFFu;
        if (exp_row != 0u) {
            let slab_off = wg_slab_offset;
            let row_base = (z << 6u) | (y << 3u);
            let fb_up = wg_radial_up;
            for (var x: u32 = 0u; x < 8u; x = x + 1u) {
                if (((exp_row >> x) & 1u) == 0u) {
                    continue;
                }
                let idx_c = row_base | x;
                let dc = wg_sdf[idx_c];

                // 2nd-order central (interior) / 3-point one-sided (boundary) derivatives purely in shared memory
                var gx: f32;
                if (x == 0u) {
                    gx = -1.5 * dc + 2.0 * wg_sdf[row_base | 1u] - 0.5 * wg_sdf[row_base | 2u];
                } else if (x == 7u) {
                    gx = 1.5 * dc - 2.0 * wg_sdf[row_base | 6u] + 0.5 * wg_sdf[row_base | 5u];
                } else {
                    gx = 0.5 * (wg_sdf[row_base | (x + 1u)] - wg_sdf[row_base | (x - 1u)]);
                }

                var gy: f32;
                if (y == 0u) {
                    gy = -1.5 * dc + 2.0 * wg_sdf[(z << 6u) | (1u << 3u) | x] - 0.5 * wg_sdf[(z << 6u) | (2u << 3u) | x];
                } else if (y == 7u) {
                    gy = 1.5 * dc - 2.0 * wg_sdf[(z << 6u) | (6u << 3u) | x] + 0.5 * wg_sdf[(z << 6u) | (5u << 3u) | x];
                } else {
                    gy = 0.5 * (wg_sdf[(z << 6u) | ((y + 1u) << 3u) | x] - wg_sdf[(z << 6u) | ((y - 1u) << 3u) | x]);
                }

                var gz: f32;
                if (z == 0u) {
                    gz = -1.5 * dc + 2.0 * wg_sdf[(1u << 6u) | (y << 3u) | x] - 0.5 * wg_sdf[(2u << 6u) | (y << 3u) | x];
                } else if (z == 7u) {
                    gz = 1.5 * dc - 2.0 * wg_sdf[(6u << 6u) | (y << 3u) | x] + 0.5 * wg_sdf[(5u << 6u) | (y << 3u) | x];
                } else {
                    gz = 0.5 * (wg_sdf[((z + 1u) << 6u) | (y << 3u) | x] - wg_sdf[((z - 1u) << 6u) | (y << 3u) | x]);
                }

                let g = vec3<f32>(gx, gy, gz);
                let g2 = dot(g, g);
                let n = select(fb_up, g * inverseSqrt(g2), g2 > 1e-18);

                let mword = select(mat_lo, mat_hi, x >= 4u);
                let mat_id = (mword >> ((x & 3u) * 8u)) & 0x3Fu;

                let bit_pos = row_shift | x;
                let mask_before = (1u << bit_pos) - 1u;
                let slot = wg_exp_prefix[w] + countOneBits(exp_w & mask_before);
                surface_payload[slab_off + slot] = pack_surface_payload(n, mat_id);
            }
        }
    }
}
