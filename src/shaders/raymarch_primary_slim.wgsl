// Standalone Zero-SDF Slim Pass-1 & Pass-2 Clipmap Traversal Compute Shaders
// NOT concatenated with sdf.wgsl -> minimal register footprint, maximum SM occupancy,
// and ZERO workgroupBarrier() stalls.
// Both cs_raymarch_primary_slim (Pass 1) and cs_raymarch_tail_slim (Pass 2) live here.
// Any ray that exits all active clipmaps (!in_any_clipmap, e.g. orbital/distant moon)
// pushes cleanly to the back of tail_queue (tail_state[1]) for cs_raymarch_tail_analytic.

struct FrameUniforms {
    cam_right_tan_half_fov: vec4<f32>,
    cam_up_aspect: vec4<f32>,
    cam_fwd_player_scale: vec4<f32>,
    pixel_angle_res_time: vec4<f32>,
    counts: vec4<u32>,
    occupancy: vec4<u32>,
};

struct StarGpu {
    rel_pos_radius: vec4<f32>,
    color_lum: vec4<f32>,
};

struct BodyGpu {
    rel_pos_radius: vec4<f32>,
    radial_up_shell: vec4<f32>,
    cam_cell_1m: vec4<i32>,
    cam_frac_1m: vec4<f32>,
    meta_u32: vec4<u32>,
    basin_rough: vec4<f32>,
    plain_albedo: vec4<f32>,
    ridge_dist: vec4<f32>,
    peak_pad: vec4<f32>,
    far_tint: vec4<f32>,
    macro_grad_shell: vec4<f32>,
    ocean_params: vec4<f32>,
    biome_params: vec4<f32>,
    ocean_col_arch: vec4<f32>,
    flora_col_pad: vec4<f32>,
    ice_col_pad: vec4<f32>,
    dune_col_pad: vec4<f32>,
    atmo_col_dens: vec4<f32>,
    ring_params: vec4<f32>,
    ring_axis_pad: vec4<f32>,
};

struct LevelMeta {
    rel_origin_voxel: vec4<f32>,
    origin_mod: vec4<u32>,
};

struct TailRayState {
    px_masks: vec4<u32>,
    t_state: vec4<f32>,
    min_hit: vec4<u32>,
};

struct MarchSlimResult {
    hit_surface: bool,
    deferred_clipmap: bool,
    deferred_analytic: bool,
    t: f32,
    cost: u32,
    min_d: f32,
    min_eps: f32,
    min_t: f32,
    min_brick_idx: u32,
    min_level: u32,
    min_local_frac: vec3<f32>,
    hit_brick_idx: u32,
    hit_level: u32,
    hit_local_frac: vec3<f32>,
};

const CLIPMAP_LEVELS: u32 = 54u;
const PAGE_SLOTS_PER_LEVEL: u32 = 262144u;
const SUB_PAGE_SLOTS: u32 = 512u;
const ATLAS_TEXEL_DIM: f32 = 512.0;
const ATLAS_TEXEL_DIM_Z: f32 = 1920.0;
const BRICK_NORM_RANGE_FACTOR: f32 = 4.0;
const MAX_DEMAND_PAGES: u32 = 4096u;
const MAX_DEMAND_BRICKS: u32 = 32768u;

const GPU_PAGE_EMPTY: u32 = 1u;
const GPU_PAGE_SOLID: u32 = 2u;
const GPU_PAGE_SURFACE_UNALLOC: u32 = 3u;
const GPU_PAGE_SUB_OFFSET: u32 = 4u;

const GPU_CELL_EMPTY: u32 = 1u;
const GPU_CELL_SOLID: u32 = 2u;
const GPU_CELL_BRICK_OFFSET: u32 = 3u;
const GPU_CELL_UNBAKED_FLAG: u32 = 0x80000000u;

const DEMAND_PAGE_COUNT_IDX: u32 = 0u;
const DEMAND_BRICK_COUNT_IDX: u32 = 1u;
const DEMAND_PAGE_DEDUP_OFF: u32 = 8u;
const DEMAND_PAGE_DEDUP_MASK: u32 = 16383u;
const DEMAND_PAGE_LIST_OFF: u32 = 16392u;
const DEMAND_BRICK_DEDUP_OFF: u32 = 20488u;
const DEMAND_BRICK_DEDUP_MASK: u32 = 131071u;
const DEMAND_BRICK_LIST_OFF: u32 = 151560u;

const MAX_TAIL_RAYS_LIMIT: u32 = 2796202u;
const FAST_PASS_COST_CAP: u32 = 200u;
const L1_RAIL_SLOTS_RM: u32 = 24u;
const L1_WORDS_PER_SLOT_RM: u32 = 32768u;
const MAX_SUB_PAGES_RM: u32 = 32768u;
const L2_WORDS_PER_SUB_RM: u32 = 64u;

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> stars: array<StarGpu, 32>;
@group(0) @binding(2) var<uniform> planets: array<BodyGpu, 32>;
@group(0) @binding(3) var<uniform> moons: array<BodyGpu, 32>;
@group(0) @binding(4) var<uniform> level_metas: array<LevelMeta, 54>;
@group(0) @binding(5) var<storage, read> page_grids: array<u32>;
@group(0) @binding(6) var brick_atlas: texture_3d<f32>;
@group(0) @binding(7) var brick_sampler: sampler;
@group(0) @binding(8) var prepass_tex: texture_2d<f32>;
@group(0) @binding(10) var<storage, read> sub_pages: array<u32>;
@group(0) @binding(11) var<storage, read> l1_rails: array<u32>;
@group(0) @binding(12) var<storage, read> l2_rails: array<u32>;

@group(1) @binding(0) var<storage, read_write> gbuf: array<vec4<u32>>;
@group(1) @binding(1) var<storage, read_write> tail_queue: array<TailRayState>;
@group(1) @binding(2) var<storage, read_write> tail_state: array<atomic<u32>>;
@group(1) @binding(3) var<storage, read_write> demand_buf: array<atomic<u32>>;

fn hash_mix(h_in: u32) -> u32 {
    let h = (h_in ^ (h_in >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

fn pack_local_frac(v: vec3<f32>) -> u32 {
    let q = vec3<u32>(clamp(v, vec3<f32>(0.0), vec3<f32>(1.0)) * 1023.0 + 0.5);
    return (q.x & 1023u) | ((q.y & 1023u) << 10u) | ((q.z & 1023u) << 20u);
}

fn unpack_local_frac(p: u32) -> vec3<f32> {
    let q = vec3<u32>(p & 1023u, (p >> 10u) & 1023u, (p >> 20u) & 1023u);
    return vec3<f32>(q) * (1.0 / 1023.0);
}

fn next_populated_level(occ_lo: u32, occ_hi: u32, start_level: u32) -> u32 {
    if (start_level >= CLIPMAP_LEVELS) {
        return CLIPMAP_LEVELS;
    }
    if (start_level < 32u) {
        let masked_lo = occ_lo & (0xFFFFFFFFu << start_level);
        if (masked_lo != 0u) {
            return countTrailingZeros(masked_lo);
        }
        if (occ_hi != 0u) {
            return 32u + countTrailingZeros(occ_hi);
        }
        return CLIPMAP_LEVELS;
    }
    let shift = start_level - 32u;
    let masked_hi = occ_hi & (0xFFFFFFFFu << shift);
    if (masked_hi != 0u) {
        return 32u + countTrailingZeros(masked_hi);
    }
    return CLIPMAP_LEVELS;
}

fn ray_sphere_intersect(center: vec3<f32>, radius: f32, rd: vec3<f32>) -> vec2<f32> {
    let oc = -center;
    let b = dot(oc, rd);
    let c = dot(oc, oc) - radius * radius;
    let h = b * b - c;
    if (h < 0.0) {
        return vec2<f32>(1e30, -1.0);
    }
    let sq = sqrt(h);
    return vec2<f32>(-b - sq, -b + sq);
}

fn sample_brick_sdf(brick_idx: u32, local_frac: vec3<f32>, voxel_spacing: f32) -> f32 {
    let bx = brick_idx & 63u;
    let by = (brick_idx >> 6u) & 63u;
    let bz = brick_idx >> 12u;
    let origin_texel = vec3<f32>(f32(bx * 8u), f32(by * 8u), f32(bz * 8u));
    let uvw = (origin_texel + 0.5 + clamp(local_frac, vec3<f32>(0.0), vec3<f32>(1.0)) * 7.0)
        / vec3<f32>(ATLAS_TEXEL_DIM, ATLAS_TEXEL_DIM, ATLAS_TEXEL_DIM_Z);
    let d_norm = textureSampleLevel(brick_atlas, brick_sampler, uvw, 0.0).r;
    return d_norm * (BRICK_NORM_RANGE_FACTOR * voxel_spacing);
}

fn emit_page_demand(level: u32, tp: vec3<u32>) {
    if (atomicLoad(&demand_buf[DEMAND_PAGE_COUNT_IDX]) >= MAX_DEMAND_PAGES) {
        return;
    }
    let packed = (level << 18u) | (tp.x << 12u) | (tp.y << 6u) | tp.z;
    let key = packed + 1u;
    let h0 = hash_mix(key) & DEMAND_PAGE_DEDUP_MASK;
    var claimed = false;
    for (var probe: u32 = 0u; probe < 4u; probe = probe + 1u) {
        let slot = (h0 + probe) & DEMAND_PAGE_DEDUP_MASK;
        let existing = atomicLoad(&demand_buf[DEMAND_PAGE_DEDUP_OFF + slot]);
        if (existing == key) {
            return;
        }
        if (existing != 0u) {
            continue;
        }
        let res = atomicCompareExchangeWeak(&demand_buf[DEMAND_PAGE_DEDUP_OFF + slot], 0u, key);
        if (res.exchanged) {
            claimed = true;
            break;
        }
        if (res.old_value == key) {
            return;
        }
    }
    if (!claimed) {
        return;
    }
    let pos = atomicAdd(&demand_buf[DEMAND_PAGE_COUNT_IDX], 1u);
    if (pos < MAX_DEMAND_PAGES) {
        atomicStore(&demand_buf[DEMAND_PAGE_LIST_OFF + pos], packed);
    }
}

fn emit_brick_demand(sub_idx: u32, cell_idx: u32) {
    if (atomicLoad(&demand_buf[DEMAND_BRICK_COUNT_IDX]) >= MAX_DEMAND_BRICKS) {
        return;
    }
    let packed = (sub_idx << 9u) | (cell_idx & 511u);
    let key = packed + 1u;
    let h0 = hash_mix(key) & DEMAND_BRICK_DEDUP_MASK;
    var claimed = false;
    for (var probe: u32 = 0u; probe < 4u; probe = probe + 1u) {
        let slot = (h0 + probe) & DEMAND_BRICK_DEDUP_MASK;
        let existing = atomicLoad(&demand_buf[DEMAND_BRICK_DEDUP_OFF + slot]);
        if (existing == key) {
            return;
        }
        if (existing != 0u) {
            continue;
        }
        let res = atomicCompareExchangeWeak(&demand_buf[DEMAND_BRICK_DEDUP_OFF + slot], 0u, key);
        if (res.exchanged) {
            claimed = true;
            break;
        }
        if (res.old_value == key) {
            return;
        }
    }
    if (!claimed) {
        return;
    }
    let pos = atomicAdd(&demand_buf[DEMAND_BRICK_COUNT_IDX], 1u);
    if (pos < MAX_DEMAND_BRICKS) {
        atomicStore(&demand_buf[DEMAND_BRICK_LIST_OFF + pos], packed);
    }
}

struct RailRayInfo {
    idx1: u32,
    idx2: u32,
    idx3: u32,
    ax_a: u32,
    ax_b: u32,
    ax_c: u32,
    inv_abs_rd: vec3<f32>,
    sgn_pos: vec3<f32>,
};

fn dir_to_rail_idx(dx: i32, dy: i32, dz: i32) -> u32 {
    let idx27 = u32((dz + 1) * 9 + (dy + 1) * 3 + (dx + 1));
    return select(idx27, idx27 - 1u, idx27 > 13u);
}

fn build_rail_ray_info(rd: vec3<f32>) -> RailRayInfo {
    let ax = abs(rd.x);
    let ay = abs(rd.y);
    let az = abs(rd.z);
    var a: u32 = 0u;
    var b: u32 = 1u;
    var c: u32 = 2u;
    if (ay > ax && ay >= az) {
        a = 1u;
        if (ax >= az) {
            b = 0u;
            c = 2u;
        } else {
            b = 2u;
            c = 0u;
        }
    } else if (az > ax && az > ay) {
        a = 2u;
        if (ax >= ay) {
            b = 0u;
            c = 1u;
        } else {
            b = 1u;
            c = 0u;
        }
    } else {
        a = 0u;
        if (ay >= az) {
            b = 1u;
            c = 2u;
        } else {
            b = 2u;
            c = 1u;
        }
    }

    let sx = select(-1, 1, rd.x >= 0.0);
    let sy = select(-1, 1, rd.y >= 0.0);
    let sz = select(-1, 1, rd.z >= 0.0);

    let v1x = select(0, sx, a == 0u);
    let v1y = select(0, sy, a == 1u);
    let v1z = select(0, sz, a == 2u);
    let v2x = v1x + select(0, sx, b == 0u);
    let v2y = v1y + select(0, sy, b == 1u);
    let v2z = v1z + select(0, sz, b == 2u);

    let inv_abs_rd = vec3<f32>(
        select(1e7, 1.0 / ax, ax > 1e-7),
        select(1e7, 1.0 / ay, ay > 1e-7),
        select(1e7, 1.0 / az, az > 1e-7),
    );
    let sgn_pos = vec3<f32>(
        select(0.0, 1.0, rd.x >= 0.0),
        select(0.0, 1.0, rd.y >= 0.0),
        select(0.0, 1.0, rd.z >= 0.0),
    );

    return RailRayInfo(
        dir_to_rail_idx(v1x, v1y, v1z),
        dir_to_rail_idx(v2x, v2y, v2z),
        dir_to_rail_idx(sx, sy, sz),
        a,
        b,
        c,
        inv_abs_rd,
        sgn_pos,
    );
}

fn l1_swizzle_cell(tpx: u32, tpy: u32, tpz: u32) -> u32 {
    let b_idx = ((tpz >> 2u) << 8u) | ((tpy >> 2u) << 4u) | (tpx >> 2u);
    let l_idx = ((tpz & 3u) << 4u) | ((tpy & 3u) << 2u) | (tpx & 3u);
    return (b_idx << 6u) | l_idx;
}

fn l2_swizzle_cell(cx: u32, cy: u32, cz: u32) -> u32 {
    let oct = ((cz >> 2u) << 2u) | ((cy >> 2u) << 1u) | (cx >> 2u);
    let l_idx = ((cz & 3u) << 4u) | ((cy & 3u) << 2u) | (cx & 3u);
    return (oct << 6u) | l_idx;
}

fn read_l1_rail(rail_slot_p1: u32, tpc: vec3<u32>, dir_idx: u32) -> u32 {
    if (rail_slot_p1 == 0u) {
        return 0u;
    }
    let rail_slot = rail_slot_p1 - 1u;
    let cell = l1_swizzle_cell(tpc.x, tpc.y, tpc.z);
    let word = (dir_idx * L1_RAIL_SLOTS_RM + rail_slot) * L1_WORDS_PER_SLOT_RM + (cell >> 3u);
    return (l1_rails[word] >> ((cell & 7u) * 4u)) & 15u;
}

fn read_l2_rail(sub_idx: u32, cc: vec3<u32>, dir_idx: u32) -> u32 {
    let cell = l2_swizzle_cell(cc.x, cc.y, cc.z);
    let word = (dir_idx * MAX_SUB_PAGES_RM + sub_idx) * L2_WORDS_PER_SUB_RM + (cell >> 3u);
    return (l2_rails[word] >> ((cell & 7u) * 4u)) & 15u;
}

fn axis_comp(v: vec3<f32>, ax: u32) -> f32 {
    if (ax == 0u) { return v.x; }
    if (ax == 1u) { return v.y; }
    return v.z;
}

fn fast_cell_exit(local_p: vec3<f32>, cell_size: f32, rinfo: RailRayInfo) -> f32 {
    let rem = mix(local_p, vec3<f32>(cell_size) - local_p, rinfo.sgn_pos);
    let d_vec = select(
        vec3<f32>(1e20),
        max(rem, vec3<f32>(0.0)) * rinfo.inv_abs_rd,
        rinfo.inv_abs_rd < vec3<f32>(1e6),
    );
    return min(d_vec.x, min(d_vec.y, d_vec.z));
}

fn compute_3rail_jump(
    local_p: vec3<f32>,
    cell_size: f32,
    rinfo: RailRayInfo,
    r1: u32,
    r2: u32,
    r3: u32,
) -> f32 {
    let rem = mix(local_p, vec3<f32>(cell_size) - local_p, rinfo.sgn_pos);
    let d_vec = select(
        vec3<f32>(1e20),
        max(rem, vec3<f32>(0.0)) * rinfo.inv_abs_rd,
        rinfo.inv_abs_rd < vec3<f32>(1e6),
    );
    let step_vec = select(
        vec3<f32>(1e20),
        vec3<f32>(cell_size) * rinfo.inv_abs_rd,
        rinfo.inv_abs_rd < vec3<f32>(1e6),
    );
    let da = axis_comp(d_vec, rinfo.ax_a);
    let db = axis_comp(d_vec, rinfo.ax_b);
    let dc = axis_comp(d_vec, rinfo.ax_c);
    let sa = axis_comp(step_vec, rinfo.ax_a);
    let sb = axis_comp(step_vec, rinfo.ax_b);
    let sc = axis_comp(step_vec, rinfo.ax_c);

    let r1f = f32(r1);
    let r2f = f32(r2);
    let r3f = f32(r3);

    let j1 = min(da + r1f * sa, min(db, dc));
    let db2 = select(1e20, db + r2f * sb, db < 1e18);
    let j2 = min(min(da + r2f * sa, db2), dc);
    let db3 = select(1e20, db + r3f * sb, db < 1e18);
    let dc3 = select(1e20, dc + r3f * sc, dc < 1e18);
    let j3 = min(da + r3f * sa, min(db3, dc3));

    return max(j1, max(j2, j3));
}

fn pick_nearest_body(
    rd: vec3<f32>,
    pixel_angle: f32,
    nearest_star_t: f32,
    skip_planets: u32,
    skip_moons: u32,
) -> vec4<f32> {
    var best_kind: u32 = 0u;
    var best_idx: u32 = 0u;
    var t_enter: f32 = nearest_star_t;
    var t_exit: f32 = -1.0;

    for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
        if ((skip_planets & (1u << i)) != 0u) {
            continue;
        }
        let b = planets[i];
        if ((2.0 * b.rel_pos_radius.w) / max(b.ridge_dist.w, 1.0) < 0.75 * pixel_angle) {
            continue;
        }
        let bound_r = b.rel_pos_radius.w + b.cam_frac_1m.w * 1.05 + 16.0;
        let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, bound_r, rd);
        if (hit.y > 0.0) {
            let t0 = max(0.0, hit.x);
            if (t0 < t_enter) {
                t_enter = t0;
                t_exit = hit.y;
                best_kind = 1u;
                best_idx = i;
            }
        }
    }

    for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
        if ((skip_moons & (1u << i)) != 0u) {
            continue;
        }
        let b = moons[i];
        if ((2.0 * b.rel_pos_radius.w) / max(b.ridge_dist.w, 1.0) < 0.75 * pixel_angle) {
            continue;
        }
        let bound_r = b.rel_pos_radius.w + b.cam_frac_1m.w * 1.05 + 16.0;
        let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, bound_r, rd);
        if (hit.y > 0.0) {
            let t0 = max(0.0, hit.x);
            if (t0 < t_enter) {
                t_enter = t0;
                t_exit = hit.y;
                best_kind = 2u;
                best_idx = i;
            }
        }
    }

    return vec4<f32>(f32(best_kind), f32(best_idx), t_enter, t_exit);
}

fn pack_gbuf_hit(
    hit_surface: bool,
    t_hit: f32,
    hit_brick_idx: u32,
    hit_level: u32,
    hit_local_frac: vec3<f32>,
    target_kind: u32,
    target_idx: u32,
    nearest_star_t: f32,
    hit_star_idx: u32,
) -> vec4<u32> {
    if (hit_star_idx != 0xFFFFFFFFu && (!hit_surface || nearest_star_t < t_hit)) {
        return vec4<u32>(
            bitcast<u32>(nearest_star_t),
            0xFFFFFFFFu,
            (3u << 24u) | ((hit_star_idx & 0xFFu) << 16u),
            0u,
        );
    }
    if (hit_surface) {
        let hit_meta = ((target_kind & 0xFFu) << 24u)
            | ((target_idx & 0xFFu) << 16u)
            | (hit_level & 0xFFu);
        return vec4<u32>(
            bitcast<u32>(t_hit),
            hit_brick_idx,
            hit_meta,
            pack_local_frac(hit_local_frac),
        );
    }
    return vec4<u32>(0u, 0xFFFFFFFFu, 0u, 0u);
}

fn pack_tail_state(
    px: vec2<u32>,
    skip_planets: u32,
    skip_moons: u32,
    best_kind: u32,
    best_idx: u32,
    attempt: u32,
    cost: u32,
    min_level: u32,
    hit_star_idx: u32,
    t: f32,
    t_limit: f32,
    nearest_star_t: f32,
    min_d: f32,
    min_t: f32,
    min_eps: f32,
    min_brick_idx: u32,
    min_local_frac: vec3<f32>,
) -> TailRayState {
    let px_packed = (px.y << 16u) | (px.x & 0xFFFFu);
    let star_packed = select(hit_star_idx & 0x3Fu, 63u, hit_star_idx == 0xFFFFFFFFu);
    let meta_packed = (best_idx & 0x3Fu)
        | ((best_kind & 0x3u) << 6u)
        | ((attempt & 0x3u) << 8u)
        | ((min(cost, 1023u) & 0x3FFu) << 10u)
        | ((min(min_level, 63u) & 0x3Fu) << 20u)
        | (star_packed << 26u);
    return TailRayState(
        vec4<u32>(px_packed, skip_planets, skip_moons, meta_packed),
        vec4<f32>(t, t_limit, nearest_star_t, min_d),
        vec4<u32>(
            bitcast<u32>(min_t),
            bitcast<u32>(min_eps),
            min_brick_idx,
            pack_local_frac(min_local_frac),
        ),
    );
}

fn march_clipmap_slim(
    rd: vec3<f32>,
    rail_info: RailRayInfo,
    pixel_angle: f32,
    occ_lo: u32,
    occ_hi: u32,
    use_rails: bool,
    t_enter: f32,
    t_limit: f32,
    t_init: f32,
    t_pre_init: f32,
    cost_init: u32,
    step_cost_cap: u32,
    hard_cost_cap: u32,
    allow_defer_clipmap: bool,
    allow_defer_analytic: bool,
    min_d_init: f32,
    min_eps_init: f32,
    min_t_init: f32,
    min_brick_init: u32,
    min_level_init: u32,
    min_lfrac_init: vec3<f32>,
    record_stats: bool,
) -> MarchSlimResult {
    var t = t_init;
    var t_pre_cur = t_pre_init;
    let can_pre_restart = (cost_init == 0u) && (t_pre_cur > t_enter);
    var cost = cost_init;
    var hit_surface = false;
    var deferred_clipmap = false;
    var deferred_analytic = false;
    var timed_out = false;
    var demands_emitted: u32 = 0u;

    var t_hit: f32 = 1e30;
    var hit_brick_idx: u32 = 0xFFFFFFFFu;
    var hit_level: u32 = CLIPMAP_LEVELS;
    var hit_local_frac = vec3<f32>(0.5);

    var min_d = min_d_init;
    var min_eps = min_eps_init;
    var min_t = min_t_init;
    var min_brick_idx = min_brick_init;
    var min_level = min_level_init;
    var min_local_frac = min_lfrac_init;

    var c_outer: u32 = 0u;
    var c_fallbacks: u32 = 0u;
    var c_l1_empty: u32 = 0u;
    var c_l2_empty: u32 = 0u;
    var c_brick_samples: u32 = 0u;
    var c_analytic: u32 = 0u;
    var c_pre_restart: u32 = 0u;
    var c_brick_cells: u32 = 0u;
    var c_sp_loops: u32 = 0u;
    var c_cap_exits: u32 = 0u;

    var empty_climb_l: u32 = 0u;

    for (var iter: u32 = 0u; iter < 300u; iter = iter + 1u) {
        if (t > t_limit) {
            break;
        }
        if (cost >= step_cost_cap) {
            c_cap_exits = c_cap_exits + 1u;
            if (allow_defer_clipmap && cost < hard_cost_cap) {
                deferred_clipmap = true;
            } else {
                timed_out = true;
            }
            break;
        }
        c_outer = c_outer + 1u;
        let p = rd * t;

        let target_voxel = max(0.001, t * pixel_angle * 0.875);
        let cheb = max(abs(p.x), max(abs(p.y), abs(p.z)));
        let min_s = max(target_voxel, cheb * (1.0 / 2900.0));
        let min_l = u32(clamp(floor(log2(min_s * 1000.0)), 0.0, 53.0));

        var k = next_populated_level(occ_lo, occ_hi, max(min_l, empty_climb_l));
        if (k >= CLIPMAP_LEVELS && empty_climb_l > min_l) {
            empty_climb_l = 0u;
            k = next_populated_level(occ_lo, occ_hi, min_l);
        }
        var handled_by_clipmap = false;
        var in_any_clipmap = false;
        var demanded_this_step = false;
        var saw_solid = false;
        var solid_level: u32 = CLIPMAP_LEVELS;

        while (k < CLIPMAP_LEVELS) {
            let lmeta = level_metas[k];
            let s_l = lmeta.rel_origin_voxel.w;
            let b_l = s_l * 8.0;
            let p_l = s_l * 64.0;
            let grid_span = p_l * 64.0;
            let rel = p - lmeta.rel_origin_voxel.xyz;
            if (all(rel >= vec3<f32>(0.0)) && all(rel < vec3<f32>(grid_span))) {
                in_any_clipmap = true;
                let page_c = vec3<u32>(floor(rel / p_l));
                let tp = (page_c + lmeta.origin_mod.xyz) & vec3<u32>(63u);
                let page_val = page_grids[k * PAGE_SLOTS_PER_LEVEL + tp.z * 4096u + tp.y * 64u + tp.x];

                // If we climbed to a coarser level in open air and it is no longer empty, drop back to exact min_l!
                if (page_val != GPU_PAGE_EMPTY && empty_climb_l > min_l) {
                    empty_climb_l = 0u;
                    k = next_populated_level(occ_lo, occ_hi, min_l);
                    continue;
                }

                if (page_val == GPU_PAGE_EMPTY) {
                    var t_cur = t;
                    let l1_slot_p1 = lmeta.origin_mod.w;
                    for (var dda: u32 = 0u; dda < 16u; dda = dda + 1u) {
                        let rel_c = rd * t_cur - lmeta.rel_origin_voxel.xyz;
                        if (any(rel_c < vec3<f32>(0.0)) || any(rel_c >= vec3<f32>(grid_span))) {
                            break;
                        }
                        let pc = vec3<u32>(floor(rel_c / p_l));
                        let tpc = (pc + lmeta.origin_mod.xyz) & vec3<u32>(63u);
                        let p_slot = k * PAGE_SLOTS_PER_LEVEL + tpc.z * 4096u + tpc.y * 64u + tpc.x;
                        if (page_grids[p_slot] != GPU_PAGE_EMPTY) {
                            empty_climb_l = 0u;
                            break;
                        }
                        let local_in_page = rel_c - vec3<f32>(pc) * p_l;
                        var jump_d: f32;
                        if (use_rails) {
                            let r1 = read_l1_rail(l1_slot_p1, tpc, rail_info.idx1);
                            let r2 = read_l1_rail(l1_slot_p1, tpc, rail_info.idx2);
                            let r3 = read_l1_rail(l1_slot_p1, tpc, rail_info.idx3);
                            jump_d = compute_3rail_jump(local_in_page, p_l, rail_info, r1, r2, r3);
                        } else {
                            jump_d = fast_cell_exit(local_in_page, p_l, rail_info);
                        }
                        c_l1_empty = c_l1_empty + 1u;
                        t_cur = t_cur + jump_d + max(s_l * 0.20, 1e-4);
                        cost = cost + 1u;
                        if (t_cur > t_limit || cost >= step_cost_cap) {
                            break;
                        }
                        // EXIT_TO_PARENT: saturated open-air leap climbs immediately to k+1 (2x wider stride)!
                        if (use_rails && jump_d >= p_l * 12.0 && (k + 1u) < CLIPMAP_LEVELS) {
                            empty_climb_l = k + 1u;
                            break;
                        }
                    }
                    t = t_cur;
                    handled_by_clipmap = true;
                    break;
                } else if (page_val == GPU_PAGE_SURFACE_UNALLOC) {
                    if (!demanded_this_step && demands_emitted < 6u) {
                        emit_page_demand(k, tp);
                        demanded_this_step = true;
                        demands_emitted = demands_emitted + 1u;
                    }
                } else if (page_val == GPU_PAGE_SOLID) {
                    if (iter == 0u && can_pre_restart && t_pre_cur > t_enter) {
                        t_pre_cur = t_enter;
                        t = t_enter;
                        c_pre_restart = c_pre_restart + 1u;
                        handled_by_clipmap = true;
                        break;
                    }
                    if (!saw_solid) {
                        saw_solid = true;
                        solid_level = k;
                    }
                } else if (page_val >= GPU_PAGE_SUB_OFFSET) {
                    c_sp_loops = c_sp_loops + 1u;
                    let sub_idx = page_val - GPU_PAGE_SUB_OFFSET;
                    let sub_base = sub_idx * SUB_PAGE_SLOTS;
                    let page_min = lmeta.rel_origin_voxel.xyz + vec3<f32>(page_c) * p_l;
                    let inv_bl = 1.0 / b_l;
                    let cell_pad = max(s_l * 0.05, 1e-4);
                    var t_sp = t;
                    var sp_advanced = false;
                    var sp_restarted = false;

                    for (var sp_step: u32 = 0u; sp_step < 20u; sp_step = sp_step + 1u) {
                        if (t_sp > t_limit || cost >= step_cost_cap) {
                            break;
                        }
                        if (sp_step > 0u && (t_sp * pixel_angle * 0.875) > s_l * 2.15) {
                            break;
                        }
                        let ip = rd * t_sp - page_min;
                        if (any(ip < vec3<f32>(0.0)) || any(ip >= vec3<f32>(p_l))) {
                            break;
                        }
                        let cell_c = min(vec3<u32>(floor(ip * inv_bl)), vec3<u32>(7u));
                        let cell_idx = cell_c.z * 64u + cell_c.y * 8u + cell_c.x;
                        let cell_val = sub_pages[sub_base + cell_idx];

                        if (cell_val == GPU_CELL_EMPTY) {
                            let local_in_cell = ip - vec3<f32>(cell_c) * b_l;
                            var jump_d: f32;
                            if (use_rails) {
                                let r1 = read_l2_rail(sub_idx, cell_c, rail_info.idx1);
                                let r2 = read_l2_rail(sub_idx, cell_c, rail_info.idx2);
                                let r3 = read_l2_rail(sub_idx, cell_c, rail_info.idx3);
                                jump_d = compute_3rail_jump(local_in_cell, b_l, rail_info, r1, r2, r3);
                            } else {
                                jump_d = fast_cell_exit(local_in_cell, b_l, rail_info);
                            }
                            c_l2_empty = c_l2_empty + 1u;
                            t_sp = t_sp + jump_d + cell_pad;
                            cost = cost + 1u;
                            sp_advanced = true;
                        } else if ((cell_val & GPU_CELL_UNBAKED_FLAG) != 0u) {
                            if (!demanded_this_step && demands_emitted < 6u) {
                                emit_brick_demand(sub_idx, cell_idx);
                                demanded_this_step = true;
                                demands_emitted = demands_emitted + 1u;
                            }
                            break;
                        } else if (cell_val == GPU_CELL_SOLID) {
                            if (iter == 0u && sp_step == 0u && can_pre_restart && t_pre_cur > t_enter) {
                                t_pre_cur = t_enter;
                                t_sp = t_enter;
                                c_pre_restart = c_pre_restart + 1u;
                                sp_restarted = true;
                                break;
                            }
                            if (!sp_advanced && !saw_solid) {
                                saw_solid = true;
                                solid_level = k;
                            }
                            break;
                        } else if (cell_val >= GPU_CELL_BRICK_OFFSET && cell_val < GPU_CELL_UNBAKED_FLAG) {
                            c_brick_cells = c_brick_cells + 1u;
                            let brick_idx = cell_val - GPU_CELL_BRICK_OFFSET;
                            let cell_min = page_min + vec3<f32>(cell_c) * b_l;
                            var t_b = t_sp;
                            var prev_d_b: f32 = 0.0;
                            var prev_step_b: f32 = 0.0;
                            var omega: f32 = 1.35;
                            for (var bs: u32 = 0u; bs < 10u; bs = bs + 1u) {
                                let local_frac = (rd * t_b - cell_min) * inv_bl;
                                if (any(local_frac < vec3<f32>(0.0)) || any(local_frac >= vec3<f32>(1.0))) {
                                    break;
                                }
                                cost = cost + 2u;
                                c_brick_samples = c_brick_samples + 1u;
                                let d = sample_brick_sdf(brick_idx, local_frac, s_l);
                                if (iter == 0u && sp_step == 0u && bs == 0u && can_pre_restart && t_pre_cur > t_enter && d < 0.0) {
                                    t_pre_cur = t_enter;
                                    t_b = t_enter;
                                    c_pre_restart = c_pre_restart + 1u;
                                    sp_restarted = true;
                                    break;
                                }
                                if (prev_step_b > 0.0 && (d + prev_d_b) < prev_step_b) {
                                    t_b = t_b - (prev_step_b - prev_d_b);
                                    prev_step_b = 0.0;
                                    omega = 0.92;
                                    continue;
                                }
                                let eps_b = max(0.0005, max(0.001, t_b * pixel_angle * 0.875) * 0.55);
                                let brick_eps = max(eps_b, s_l * 0.14);
                                if (d < brick_eps) {
                                    var th_b = max(0.0, t_b + min(d, 0.0) * 0.90);
                                    if (d < -brick_eps * 1.5) {
                                        let lf2 = (rd * th_b - cell_min) * inv_bl;
                                        if (all(lf2 >= vec3<f32>(0.0)) && all(lf2 < vec3<f32>(1.0))) {
                                            c_brick_samples = c_brick_samples + 1u;
                                            let d2 = sample_brick_sdf(brick_idx, lf2, s_l);
                                            th_b = max(0.0, th_b + d2 * 0.85);
                                        }
                                    }
                                    hit_surface = true;
                                    t_hit = th_b;
                                    hit_brick_idx = brick_idx;
                                    hit_level = k;
                                    hit_local_frac = clamp((rd * th_b - cell_min) * inv_bl, vec3<f32>(0.0), vec3<f32>(1.0));
                                    break;
                                }
                                if (d < min_d) {
                                    min_d = d;
                                    min_eps = brick_eps;
                                    min_t = t_b;
                                    min_brick_idx = brick_idx;
                                    min_level = k;
                                    min_local_frac = clamp(local_frac, vec3<f32>(0.0), vec3<f32>(1.0));
                                }
                                let max_cell_step = fast_cell_exit(local_frac * b_l, b_l, rail_info) + cell_pad;
                                let cur_omega = select(min(omega, 1.18), omega, d > s_l * 0.65);
                                let step_d = max(d * cur_omega, brick_eps * 0.72);
                                if (step_d >= max_cell_step) {
                                    let safe_step = max(d * 0.96, brick_eps * 0.72);
                                    if (safe_step >= max_cell_step) {
                                        t_b = t_b + max_cell_step;
                                        break;
                                    }
                                    t_b = t_b + safe_step;
                                    prev_step_b = 0.0;
                                    prev_d_b = d;
                                    if (t_b > t_limit || cost >= step_cost_cap) {
                                        break;
                                    }
                                    continue;
                                }
                                t_b = t_b + step_d;
                                prev_step_b = step_d;
                                prev_d_b = d;
                                if (t_b > t_limit || cost >= step_cost_cap) {
                                    break;
                                }
                            }
                            t_sp = t_b;
                            sp_advanced = true;
                            if (hit_surface || sp_restarted) {
                                break;
                            }
                        } else {
                            break;
                        }
                    }

                    if (sp_advanced || hit_surface || sp_restarted) {
                        t = t_sp;
                        handled_by_clipmap = true;
                        break;
                    }
                }
            }
            c_fallbacks = c_fallbacks + 1u;
            k = next_populated_level(occ_lo, occ_hi, k + 1u);
        }

        if (hit_surface) {
            break;
        }

        if (!handled_by_clipmap) {
            if (empty_climb_l > min_l) {
                empty_climb_l = 0u;
                continue;
            }
            if (in_any_clipmap) {
                if (saw_solid) {
                    hit_surface = true;
                    let use_min = (min_d < min_eps * 1.5);
                    t_hit = select(t, min_t, use_min);
                    hit_brick_idx = select(0xFFFFFFFFu, min_brick_idx, use_min);
                    hit_level = select(solid_level, min_level, use_min);
                    hit_local_frac = select(vec3<f32>(0.5), min_local_frac, use_min);
                    break;
                }
                cost = cost + 4u;
                t = t + max(target_voxel * 12.0, 0.25);
            } else {
                // Outside all active clipmaps (orbital / distant moon): hand off cleanly to analytic fallback!
                c_analytic = c_analytic + 1u;
                if (allow_defer_analytic) {
                    deferred_analytic = true;
                }
                break;
            }
        }
        if (iter == 299u && t <= t_limit) {
            timed_out = true;
        }
    }

    if (!hit_surface && !deferred_clipmap && !deferred_analytic && timed_out && t <= t_limit && min_d < min_eps * 1.65) {
        hit_surface = true;
        t_hit = min_t;
        hit_brick_idx = min_brick_idx;
        hit_level = min_level;
        hit_local_frac = min_local_frac;
    }

    if (record_stats) {
        atomicAdd(&tail_state[4], c_outer);
        atomicAdd(&tail_state[5], c_fallbacks);
        atomicAdd(&tail_state[6], c_l1_empty);
        atomicAdd(&tail_state[7], c_l2_empty);
        atomicAdd(&tail_state[8], c_brick_samples);
        atomicAdd(&tail_state[9], c_analytic);
        atomicAdd(&tail_state[10], c_pre_restart);
        if (hit_surface) {
            atomicAdd(&tail_state[11], 1u);
        }
        atomicAdd(&tail_state[12], c_brick_cells);
        atomicAdd(&tail_state[13], c_sp_loops);
        atomicAdd(&tail_state[14], c_cap_exits);
    }

    return MarchSlimResult(
        hit_surface,
        deferred_clipmap,
        deferred_analytic,
        select(t, t_hit, hit_surface),
        cost,
        min_d,
        min_eps,
        min_t,
        min_brick_idx,
        min_level,
        min_local_frac,
        hit_brick_idx,
        hit_level,
        hit_local_frac,
    );
}

/// Pass 1 (Zero-SDF Slim Primary Traversal): minimal registers, zero workgroupBarrier stalls.
@compute @workgroup_size(8, 8, 1)
fn cs_raymarch_primary_slim(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = frame.occupancy.zw;
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }

    let pixel_angle = frame.pixel_angle_res_time.x;
    let occ_lo = frame.occupancy.x;
    let occ_hi = frame.occupancy.y;
    let ablation = frame.counts.w;
    let use_rails = (ablation & 2048u) == 0u;
    let count_stats = (ablation & 16384u) != 0u;
    let cost_cap = select(720u, 240u, (ablation & 128u) != 0u);
    let base_fast_cap = select(FAST_PASS_COST_CAP, 80u, (ablation & 8192u) != 0u);
    let fast_cap = min(base_fast_cap, cost_cap);
    let allow_tail = (ablation & 4096u) == 0u;
    let allow_defer_clipmap = (cost_cap > fast_cap) && allow_tail;

    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let tan_half_fov = frame.cam_right_tan_half_fov.w;
    let aspect = frame.cam_up_aspect.w;
    let rd = normalize(
        frame.cam_fwd_player_scale.xyz
        + frame.cam_right_tan_half_fov.xyz * (ndc.x * aspect * tan_half_fov)
        + frame.cam_up_aspect.xyz * (ndc.y * tan_half_fov)
    );

    var nearest_star_t: f32 = 1e30;
    var hit_star_idx: u32 = 0xFFFFFFFFu;
    for (var i: u32 = 0u; i < frame.counts.x; i = i + 1u) {
        let s = stars[i];
        let dist_to_star = length(s.rel_pos_radius.xyz);
        if (2.0 * s.rel_pos_radius.w / max(dist_to_star, 1.0) < 0.75 * pixel_angle) {
            continue;
        }
        let hit = ray_sphere_intersect(s.rel_pos_radius.xyz, s.rel_pos_radius.w, rd);
        if (hit.y > 0.0) {
            let th = max(0.0, hit.x);
            if (th < nearest_star_t) {
                nearest_star_t = th;
                hit_star_idx = i;
            }
        }
    }

    // 2x2 bilinear-footprint conservative minimum start distance from quarter-res depth pre-pass
    var t_pre: f32 = 0.0;
    if ((ablation & 256u) == 0u) {
        let pre_dim = vec2<i32>(textureDimensions(prepass_tex));
        let max_c = pre_dim - vec2<i32>(1);
        let f_c = uv * vec2<f32>(pre_dim) - vec2<f32>(0.5);
        let c0 = clamp(vec2<i32>(floor(f_c)), vec2<i32>(0), max_c);
        let c1 = min(c0 + vec2<i32>(1), max_c);
        let t00 = textureLoad(prepass_tex, c0, 0).r;
        let t10 = textureLoad(prepass_tex, vec2<i32>(c1.x, c0.y), 0).r;
        let t01 = textureLoad(prepass_tex, vec2<i32>(c0.x, c1.y), 0).r;
        let t11 = textureLoad(prepass_tex, c1, 0).r;
        t_pre = min(min(t00, t10), min(t01, t11));
    }

    if (t_pre > 1e19) {
        if (count_stats) {
            atomicAdd(&tail_state[15], 1u);
        }
        gbuf[gid.y * dims.x + gid.x] = pack_gbuf_hit(
            false,
            1e30,
            0xFFFFFFFFu,
            CLIPMAP_LEVELS,
            vec3<f32>(0.5),
            0u,
            0u,
            nearest_star_t,
            hit_star_idx,
        );
        return;
    }

    if (count_stats) {
        if (t_pre <= 0.01) {
            atomicAdd(&tail_state[2], 1u);
        } else {
            atomicAdd(&tail_state[3], 1u);
        }
    }

    let rail_info = build_rail_ray_info(rd);
    let max_tail = min(dims.x * dims.y, MAX_TAIL_RAYS_LIMIT);

    var hit_surface = false;
    var t_hit: f32 = 1e30;
    var hit_brick_idx: u32 = 0xFFFFFFFFu;
    var hit_level: u32 = CLIPMAP_LEVELS;
    var hit_local_frac = vec3<f32>(0.5);
    var target_kind: u32 = 0u;
    var target_idx: u32 = 0u;

    var skip_mask_planets: u32 = 0u;
    var skip_mask_moons: u32 = 0u;

    for (var attempt: u32 = 0u; attempt < 3u; attempt = attempt + 1u) {
        let pick = pick_nearest_body(rd, pixel_angle, nearest_star_t, skip_mask_planets, skip_mask_moons);
        let best_kind = u32(pick.x + 0.5);
        let best_idx = u32(pick.y + 0.5);
        if (best_kind == 0u) {
            break;
        }
        if (best_kind == 1u) {
            skip_mask_planets = skip_mask_planets | (1u << best_idx);
        } else {
            skip_mask_moons = skip_mask_moons | (1u << best_idx);
        }

        let t_enter = pick.z;
        let t_limit = min(pick.w, nearest_star_t);
        let t_start = max(t_enter, t_pre);
        if (t_start > t_limit) {
            continue;
        }

        let res = march_clipmap_slim(
            rd,
            rail_info,
            pixel_angle,
            occ_lo,
            occ_hi,
            use_rails,
            t_enter,
            t_limit,
            t_start,
            t_pre,
            0u,
            fast_cap,
            cost_cap,
            allow_defer_clipmap,
            allow_tail,
            1e30,
            1.0,
            t_enter,
            0xFFFFFFFFu,
            CLIPMAP_LEVELS,
            vec3<f32>(0.5),
            count_stats,
        );

        if (res.deferred_clipmap || res.deferred_analytic) {
            let payload = pack_tail_state(
                gid.xy,
                skip_mask_planets,
                skip_mask_moons,
                best_kind,
                best_idx,
                attempt,
                res.cost,
                res.min_level,
                hit_star_idx,
                res.t,
                t_limit,
                nearest_star_t,
                res.min_d,
                res.min_t,
                res.min_eps,
                res.min_brick_idx,
                res.min_local_frac,
            );
            if (res.deferred_analytic) {
                let slot = atomicAdd(&tail_state[1], 1u);
                if (slot < max_tail) {
                    tail_queue[max_tail - 1u - slot] = payload;
                    return;
                }
            } else {
                let slot = atomicAdd(&tail_state[0], 1u);
                if (slot < max_tail) {
                    tail_queue[slot] = payload;
                    return;
                }
            }
            if (res.min_d < res.min_eps * 1.15) {
                hit_surface = true;
                t_hit = res.min_t;
                hit_brick_idx = res.min_brick_idx;
                hit_level = res.min_level;
                hit_local_frac = res.min_local_frac;
                target_kind = best_kind;
                target_idx = best_idx;
            }
            break;
        }

        if (res.hit_surface) {
            hit_surface = true;
            t_hit = res.t;
            hit_brick_idx = res.hit_brick_idx;
            hit_level = res.hit_level;
            hit_local_frac = res.hit_local_frac;
            target_kind = best_kind;
            target_idx = best_idx;
            break;
        }
    }

    gbuf[gid.y * dims.x + gid.x] = pack_gbuf_hit(
        hit_surface,
        t_hit,
        hit_brick_idx,
        hit_level,
        hit_local_frac,
        target_kind,
        target_idx,
        nearest_star_t,
        hit_star_idx,
    );
}

/// Pass 2 (Zero-SDF Slim Clipmap Tail Traversal): resumes compacted grazing tail rays with minimal registers!
/// If any ray exits all active clipmaps (!in_any_clipmap), hands off to back of tail_queue (tail_state[1]).
@compute @workgroup_size(64, 1, 1)
fn cs_raymarch_tail_slim(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let dims = frame.occupancy.zw;
    let max_tail = min(dims.x * dims.y, MAX_TAIL_RAYS_LIMIT);
    let cnt = min(atomicLoad(&tail_state[0]), max_tail);
    if (idx >= cnt) {
        return;
    }

    let st = tail_queue[idx];
    let px = vec2<u32>(st.px_masks.x & 0xFFFFu, st.px_masks.x >> 16u);
    if (px.x >= dims.x || px.y >= dims.y) {
        return;
    }

    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let tan_half_fov = frame.cam_right_tan_half_fov.w;
    let aspect = frame.cam_up_aspect.w;
    let rd = normalize(
        frame.cam_fwd_player_scale.xyz
        + frame.cam_right_tan_half_fov.xyz * (ndc.x * aspect * tan_half_fov)
        + frame.cam_up_aspect.xyz * (ndc.y * tan_half_fov)
    );

    let pixel_angle = frame.pixel_angle_res_time.x;
    let occ_lo = frame.occupancy.x;
    let occ_hi = frame.occupancy.y;
    let ablation = frame.counts.w;
    let use_rails = (ablation & 2048u) == 0u;
    let cost_cap = select(720u, 240u, (ablation & 128u) != 0u);
    let rail_info = build_rail_ray_info(rd);

    var skip_mask_planets = st.px_masks.y;
    var skip_mask_moons = st.px_masks.z;
    let meta_packed = st.px_masks.w;
    let cur_idx = meta_packed & 0x3Fu;
    let cur_kind = (meta_packed >> 6u) & 0x3u;
    let attempt_start = (meta_packed >> 8u) & 0x3u;
    let cur_cost = (meta_packed >> 10u) & 0x3FFu;
    let saved_min_level = (meta_packed >> 20u) & 0x3Fu;
    let star_packed = (meta_packed >> 26u) & 0x3Fu;
    let hit_star_idx = select(star_packed, 0xFFFFFFFFu, star_packed == 63u);
    let nearest_star_t = st.t_state.z;

    var hit_surface = false;
    var t_hit: f32 = 1e30;
    var hit_brick_idx: u32 = 0xFFFFFFFFu;
    var hit_level: u32 = CLIPMAP_LEVELS;
    var hit_local_frac = vec3<f32>(0.5);
    var target_kind: u32 = 0u;
    var target_idx: u32 = 0u;

    let res0 = march_clipmap_slim(
        rd,
        rail_info,
        pixel_angle,
        occ_lo,
        occ_hi,
        use_rails,
        0.0,
        st.t_state.y,
        st.t_state.x,
        0.0,
        cur_cost,
        cost_cap,
        cost_cap,
        false,
        true,
        st.t_state.w,
        bitcast<f32>(st.min_hit.y),
        bitcast<f32>(st.min_hit.x),
        st.min_hit.z,
        saved_min_level,
        unpack_local_frac(st.min_hit.w),
        false,
    );

    if (res0.deferred_analytic) {
        let slot = atomicAdd(&tail_state[1], 1u);
        if (slot < max_tail) {
            tail_queue[max_tail - 1u - slot] = pack_tail_state(
                px,
                skip_mask_planets,
                skip_mask_moons,
                cur_kind,
                cur_idx,
                attempt_start,
                res0.cost,
                res0.min_level,
                hit_star_idx,
                res0.t,
                st.t_state.y,
                nearest_star_t,
                res0.min_d,
                res0.min_t,
                res0.min_eps,
                res0.min_brick_idx,
                res0.min_local_frac,
            );
            return;
        }
    }

    if (res0.hit_surface) {
        hit_surface = true;
        t_hit = res0.t;
        hit_brick_idx = res0.hit_brick_idx;
        hit_level = res0.hit_level;
        hit_local_frac = res0.hit_local_frac;
        target_kind = cur_kind;
        target_idx = cur_idx;
    } else {
        for (var attempt: u32 = attempt_start + 1u; attempt < 3u; attempt = attempt + 1u) {
            let pick = pick_nearest_body(rd, pixel_angle, nearest_star_t, skip_mask_planets, skip_mask_moons);
            let best_kind = u32(pick.x + 0.5);
            let best_idx = u32(pick.y + 0.5);
            if (best_kind == 0u) {
                break;
            }
            if (best_kind == 1u) {
                skip_mask_planets = skip_mask_planets | (1u << best_idx);
            } else {
                skip_mask_moons = skip_mask_moons | (1u << best_idx);
            }
            let t_enter = pick.z;
            let t_limit = min(pick.w, nearest_star_t);
            if (t_enter > t_limit) {
                continue;
            }
            let res_next = march_clipmap_slim(
                rd,
                rail_info,
                pixel_angle,
                occ_lo,
                occ_hi,
                use_rails,
                t_enter,
                t_limit,
                t_enter,
                t_enter,
                0u,
                cost_cap,
                cost_cap,
                false,
                true,
                1e30,
                1.0,
                t_enter,
                0xFFFFFFFFu,
                CLIPMAP_LEVELS,
                vec3<f32>(0.5),
                false,
            );
            if (res_next.deferred_analytic) {
                let slot = atomicAdd(&tail_state[1], 1u);
                if (slot < max_tail) {
                    tail_queue[max_tail - 1u - slot] = pack_tail_state(
                        px,
                        skip_mask_planets,
                        skip_mask_moons,
                        best_kind,
                        best_idx,
                        attempt,
                        res_next.cost,
                        res_next.min_level,
                        hit_star_idx,
                        res_next.t,
                        t_limit,
                        nearest_star_t,
                        res_next.min_d,
                        res_next.min_t,
                        res_next.min_eps,
                        res_next.min_brick_idx,
                        res_next.min_local_frac,
                    );
                    return;
                }
            }
            if (res_next.hit_surface) {
                hit_surface = true;
                t_hit = res_next.t;
                hit_brick_idx = res_next.hit_brick_idx;
                hit_level = res_next.hit_level;
                hit_local_frac = res_next.hit_local_frac;
                target_kind = best_kind;
                target_idx = best_idx;
                break;
            }
        }
    }

    gbuf[px.y * dims.x + px.x] = pack_gbuf_hit(
        hit_surface,
        t_hit,
        hit_brick_idx,
        hit_level,
        hit_local_frac,
        target_kind,
        target_idx,
        nearest_star_t,
        hit_star_idx,
    );
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid & 1u) << 2u) - 1.0;
    let y = f32((vid & 2u) << 1u) - 1.0;
    var out: VsOut;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

/// Zero-SDF 1/16-Resolution Coarse L1-Only Conservative Cone Pre-Pass (1/256th pixel count).
/// Marches ONLY L1 macro-pages + L1 directional rails and stops immediately upon touching any
/// non-empty macro-page (width >= 56 full-res px >> 16 px tile pitch), guaranteeing 100% zero
/// clipping of thin branches/roots while skipping pure sky and all L1 open air for the 1/4 prepass!
@fragment
fn fs_prepass_coarse_slim(in: VsOut) -> @location(0) f32 {
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let tan_half_fov = frame.cam_right_tan_half_fov.w;
    let aspect = frame.cam_up_aspect.w;
    let rd = normalize(
        frame.cam_fwd_player_scale.xyz
        + frame.cam_right_tan_half_fov.xyz * (ndc.x * aspect * tan_half_fov)
        + frame.cam_up_aspect.xyz * (ndc.y * tan_half_fov)
    );

    let pixel_angle = frame.pixel_angle_res_time.x;
    let cone_slope = pixel_angle * 12.0;
    let occ_lo = frame.occupancy.x;
    let occ_hi = frame.occupancy.y;
    let use_rails = (frame.counts.w & 2048u) == 0u;
    let rail_info = build_rail_ray_info(rd);

    var skip_mask_planets: u32 = 0u;
    var skip_mask_moons: u32 = 0u;
    var best_safe_t: f32 = 1e20;

    for (var attempt: u32 = 0u; attempt < 3u; attempt = attempt + 1u) {
        var best_kind: u32 = 0u;
        var best_idx: u32 = 0u;
        var t_enter: f32 = best_safe_t;
        var t_exit: f32 = -1.0;

        for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
            if ((skip_mask_planets & (1u << i)) != 0u) { continue; }
            let b = planets[i];
            if ((2.0 * b.rel_pos_radius.w) / max(b.ridge_dist.w, 1.0) < 0.75 * pixel_angle) { continue; }
            let base_r = b.rel_pos_radius.w + b.cam_frac_1m.w * 1.05 + 16.0;
            let dist_outside = max(0.0, b.ridge_dist.w - base_r);
            let cone_pad = dist_outside * cone_slope * 1.25;
            let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, base_r + cone_pad, rd);
            if (hit.y > 0.0) {
                let t0 = max(0.0, hit.x);
                if (t0 < t_enter) {
                    if (base_r <= b.ridge_dist.w * cone_slope * 2.0) {
                        best_safe_t = min(best_safe_t, max(0.0, t0 - b.ridge_dist.w * cone_slope * 2.0));
                        t_enter = min(t_enter, best_safe_t);
                        continue;
                    }
                    t_enter = t0;
                    t_exit = hit.y;
                    best_kind = 1u;
                    best_idx = i;
                }
            }
        }
        for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
            if ((skip_mask_moons & (1u << i)) != 0u) { continue; }
            let b = moons[i];
            if ((2.0 * b.rel_pos_radius.w) / max(b.ridge_dist.w, 1.0) < 0.75 * pixel_angle) { continue; }
            let base_r = b.rel_pos_radius.w + b.cam_frac_1m.w * 1.05 + 16.0;
            let dist_outside = max(0.0, b.ridge_dist.w - base_r);
            let cone_pad = dist_outside * cone_slope * 1.25;
            let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, base_r + cone_pad, rd);
            if (hit.y > 0.0) {
                let t0 = max(0.0, hit.x);
                if (t0 < t_enter) {
                    if (base_r <= b.ridge_dist.w * cone_slope * 2.0) {
                        best_safe_t = min(best_safe_t, max(0.0, t0 - b.ridge_dist.w * cone_slope * 2.0));
                        t_enter = min(t_enter, best_safe_t);
                        continue;
                    }
                    t_enter = t0;
                    t_exit = hit.y;
                    best_kind = 2u;
                    best_idx = i;
                }
            }
        }

        if (best_kind == 0u) {
            break;
        }
        if (best_kind == 1u) {
            skip_mask_planets = skip_mask_planets | (1u << best_idx);
        } else {
            skip_mask_moons = skip_mask_moons | (1u << best_idx);
        }

        let body_center = select(moons[best_idx].rel_pos_radius.xyz, planets[best_idx].rel_pos_radius.xyz, best_kind == 1u);
        let body_radius = select(moons[best_idx].rel_pos_radius.w, planets[best_idx].rel_pos_radius.w, best_kind == 1u);
        let max_h = select(moons[best_idx].cam_frac_1m.w, planets[best_idx].cam_frac_1m.w, best_kind == 1u);
        let max_shell = max_h * 1.05 + 16.0;
        let t_limit = min(t_exit, best_safe_t);
        var t = t_enter;
        var t_prev = t_enter;
        var cost: u32 = 0u;
        var body_hit = false;
        var escaped = false;
        var empty_climb_l: u32 = 0u;

        for (var iter: u32 = 0u; iter < 128u; iter = iter + 1u) {
            if (cost >= 180u) {
                best_safe_t = min(best_safe_t, max(0.0, t_prev - max(t * cone_slope * 1.5, 0.25)));
                body_hit = true;
                break;
            }
            if (t > t_limit) {
                escaped = true;
                break;
            }
            let p = rd * t;
            let r_cone = t * cone_slope;

            let target_voxel = max(0.001, t * pixel_angle * 0.875);
            let cheb = max(abs(p.x), max(abs(p.y), abs(p.z)));
            let min_s = max(target_voxel, cheb * (1.0 / 2900.0));
            let min_l = u32(clamp(floor(log2(min_s * 1000.0)), 0.0, 53.0));

            var k = next_populated_level(occ_lo, occ_hi, max(min_l, empty_climb_l));
            if (k >= CLIPMAP_LEVELS && empty_climb_l > min_l) {
                empty_climb_l = 0u;
                k = next_populated_level(occ_lo, occ_hi, min_l);
            }
            var handled = false;
            var in_any_clipmap = false;
            while (k < CLIPMAP_LEVELS) {
                let lmeta = level_metas[k];
                let s_l = lmeta.rel_origin_voxel.w;
                let p_l = s_l * 64.0;
                let grid_span = p_l * 64.0;
                let rel = p - lmeta.rel_origin_voxel.xyz;
                if (all(rel >= vec3<f32>(0.0)) && all(rel < vec3<f32>(grid_span))) {
                    in_any_clipmap = true;
                    let page_c = vec3<u32>(floor(rel / p_l));
                    let tp = (page_c + lmeta.origin_mod.xyz) & vec3<u32>(63u);
                    let page_val = page_grids[k * PAGE_SLOTS_PER_LEVEL + tp.z * 4096u + tp.y * 64u + tp.x];

                    if (page_val != GPU_PAGE_EMPTY && empty_climb_l > min_l) {
                        empty_climb_l = 0u;
                        k = next_populated_level(occ_lo, occ_hi, min_l);
                        continue;
                    }

                    if (page_val == GPU_PAGE_EMPTY) {
                        var t_cur = t;
                        var t_cur_prev = t_prev;
                        let l1_slot_p1 = lmeta.origin_mod.w;
                        for (var dda: u32 = 0u; dda < 16u; dda = dda + 1u) {
                            let rel_c = rd * t_cur - lmeta.rel_origin_voxel.xyz;
                            if (any(rel_c < vec3<f32>(0.0)) || any(rel_c >= vec3<f32>(grid_span))) {
                                break;
                            }
                            let pc = vec3<u32>(floor(rel_c / p_l));
                            let tpc = (pc + lmeta.origin_mod.xyz) & vec3<u32>(63u);
                            let p_slot = k * PAGE_SLOTS_PER_LEVEL + tpc.z * 4096u + tpc.y * 64u + tpc.x;
                            if (page_grids[p_slot] != GPU_PAGE_EMPTY) {
                                empty_climb_l = 0u;
                                break;
                            }
                            let local_in_page = rel_c - vec3<f32>(pc) * p_l;
                            var jump_d: f32;
                            if (use_rails) {
                                let raw_r1 = read_l1_rail(l1_slot_p1, tpc, rail_info.idx1);
                                let raw_r2 = read_l1_rail(l1_slot_p1, tpc, rail_info.idx2);
                                let raw_r3 = read_l1_rail(l1_slot_p1, tpc, rail_info.idx3);
                                let trim = u32(ceil((t_cur * cone_slope) / p_l));
                                let r1 = select(0u, raw_r1 - trim, raw_r1 > trim);
                                let r2 = select(0u, raw_r2 - trim, raw_r2 > trim);
                                let r3 = select(0u, raw_r3 - trim, raw_r3 > trim);
                                jump_d = compute_3rail_jump(local_in_page, p_l, rail_info, r1, r2, r3);
                            } else {
                                jump_d = fast_cell_exit(local_in_page, p_l, rail_info);
                            }
                            t_cur_prev = t_cur;
                            t_cur = t_cur + jump_d + max(s_l * 0.20, 1e-4);
                            cost = cost + 1u;
                            if (t_cur > t_limit || cost >= 180u) {
                                break;
                            }
                            if (use_rails && jump_d >= p_l * 12.0 && (k + 1u) < CLIPMAP_LEVELS) {
                                empty_climb_l = k + 1u;
                                break;
                            }
                        }
                        t_prev = t_cur_prev;
                        t = t_cur;
                        handled = true;
                        break;
                    } else {
                        // Non-empty macro-page (SUB_OFFSET, SOLID, or SURFACE_UNALLOC): stop conservatively right in front!
                        best_safe_t = min(best_safe_t, max(0.0, min(t_prev, t) - max(r_cone * 1.5, s_l * 4.0)));
                        body_hit = true;
                        handled = true;
                        break;
                    }
                }
                k = next_populated_level(occ_lo, occ_hi, k + 1u);
            }

            if (body_hit) {
                break;
            }
            if (!handled) {
                if (empty_climb_l > min_l) {
                    empty_climb_l = 0u;
                    continue;
                }
                if (!in_any_clipmap) {
                    let d_sph = length(p - body_center) - body_radius;
                    if (d_sph > max_shell + r_cone * 1.2 && dot(rd, p - body_center) > 0.0) {
                        escaped = true;
                        break;
                    }
                }
                best_safe_t = min(best_safe_t, max(0.0, min(t_prev, t) - max(r_cone * 1.5, target_voxel * 2.0)));
                body_hit = true;
                break;
            }
        }
        if (!body_hit && !escaped) {
            best_safe_t = min(best_safe_t, max(0.0, t_prev - max(t * cone_slope * 1.5, 0.25)));
        }
    }

    return best_safe_t;
}

/// Zero-SDF Slim Quarter-Resolution Conservative Cone-Marching Depth Pre-Pass (1/16th pixel count).
/// Reads 2x2 minimum from 1/16 coarse L1 prepass (binding 8) to skip pure sky in 1 load and jump
/// straight past L1 open air, with automatic safe restart if t_pre16 ever lands inside geometry.
@fragment
fn fs_prepass_slim(in: VsOut) -> @location(0) f32 {
    var t_pre16: f32 = 0.0;
    if ((frame.counts.w & 256u) == 0u) {
        let pre_dim = vec2<i32>(textureDimensions(prepass_tex));
        let max_c = pre_dim - vec2<i32>(1);
        let f_c = in.uv * vec2<f32>(pre_dim) - vec2<f32>(0.5);
        let c0 = clamp(vec2<i32>(floor(f_c)), vec2<i32>(0), max_c);
        let c1 = min(c0 + vec2<i32>(1), max_c);
        let t00 = textureLoad(prepass_tex, c0, 0).r;
        let t10 = textureLoad(prepass_tex, vec2<i32>(c1.x, c0.y), 0).r;
        let t01 = textureLoad(prepass_tex, vec2<i32>(c0.x, c1.y), 0).r;
        let t11 = textureLoad(prepass_tex, c1, 0).r;
        t_pre16 = min(min(t00, t10), min(t01, t11));
        if (t_pre16 > 1e19) {
            return 1e20;
        }
    }

    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let tan_half_fov = frame.cam_right_tan_half_fov.w;
    let aspect = frame.cam_up_aspect.w;
    let rd = normalize(
        frame.cam_fwd_player_scale.xyz
        + frame.cam_right_tan_half_fov.xyz * (ndc.x * aspect * tan_half_fov)
        + frame.cam_up_aspect.xyz * (ndc.y * tan_half_fov)
    );

    let pixel_angle = frame.pixel_angle_res_time.x;
    let cone_slope = pixel_angle * 2.85;
    let occ_lo = frame.occupancy.x;
    let occ_hi = frame.occupancy.y;
    let use_rails = (frame.counts.w & 2048u) == 0u;
    let rail_info = build_rail_ray_info(rd);

    var skip_mask_planets: u32 = 0u;
    var skip_mask_moons: u32 = 0u;
    var best_safe_t: f32 = 1e20;

    for (var attempt: u32 = 0u; attempt < 3u; attempt = attempt + 1u) {
        var best_kind: u32 = 0u;
        var best_idx: u32 = 0u;
        var t_enter: f32 = best_safe_t;
        var t_exit: f32 = -1.0;

        for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
            if ((skip_mask_planets & (1u << i)) != 0u) { continue; }
            let b = planets[i];
            if ((2.0 * b.rel_pos_radius.w) / max(b.ridge_dist.w, 1.0) < 0.75 * pixel_angle) { continue; }
            let base_r = b.rel_pos_radius.w + b.cam_frac_1m.w * 1.05 + 16.0;
            let dist_outside = max(0.0, b.ridge_dist.w - base_r);
            let cone_pad = dist_outside * cone_slope * 1.25;
            let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, base_r + cone_pad, rd);
            if (hit.y > 0.0) {
                let t0 = max(0.0, hit.x);
                if (t0 < t_enter) {
                    if (base_r <= b.ridge_dist.w * cone_slope * 2.0) {
                        best_safe_t = min(best_safe_t, max(0.0, t0 - b.ridge_dist.w * cone_slope * 2.0));
                        t_enter = min(t_enter, best_safe_t);
                        continue;
                    }
                    t_enter = t0;
                    t_exit = hit.y;
                    best_kind = 1u;
                    best_idx = i;
                }
            }
        }
        for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
            if ((skip_mask_moons & (1u << i)) != 0u) { continue; }
            let b = moons[i];
            if ((2.0 * b.rel_pos_radius.w) / max(b.ridge_dist.w, 1.0) < 0.75 * pixel_angle) { continue; }
            let base_r = b.rel_pos_radius.w + b.cam_frac_1m.w * 1.05 + 16.0;
            let dist_outside = max(0.0, b.ridge_dist.w - base_r);
            let cone_pad = dist_outside * cone_slope * 1.25;
            let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, base_r + cone_pad, rd);
            if (hit.y > 0.0) {
                let t0 = max(0.0, hit.x);
                if (t0 < t_enter) {
                    if (base_r <= b.ridge_dist.w * cone_slope * 2.0) {
                        best_safe_t = min(best_safe_t, max(0.0, t0 - b.ridge_dist.w * cone_slope * 2.0));
                        t_enter = min(t_enter, best_safe_t);
                        continue;
                    }
                    t_enter = t0;
                    t_exit = hit.y;
                    best_kind = 2u;
                    best_idx = i;
                }
            }
        }

        if (best_kind == 0u) {
            break;
        }
        if (best_kind == 1u) {
            skip_mask_planets = skip_mask_planets | (1u << best_idx);
        } else {
            skip_mask_moons = skip_mask_moons | (1u << best_idx);
        }

        let body_center = select(moons[best_idx].rel_pos_radius.xyz, planets[best_idx].rel_pos_radius.xyz, best_kind == 1u);
        let body_radius = select(moons[best_idx].rel_pos_radius.w, planets[best_idx].rel_pos_radius.w, best_kind == 1u);
        let max_h = select(moons[best_idx].cam_frac_1m.w, planets[best_idx].cam_frac_1m.w, best_kind == 1u);
        let max_shell = max_h * 1.05 + 16.0;
        let t_limit = min(t_exit, best_safe_t);
        var t_pre_cur = t_pre16;
        let can_pre_restart = t_pre_cur > t_enter;
        var t = max(t_enter, t_pre_cur);
        if (t > t_limit) {
            continue;
        }
        var t_prev = t;
        var cost: u32 = 0u;
        var body_hit = false;
        var escaped = false;

        var empty_climb_l: u32 = 0u;

        for (var iter: u32 = 0u; iter < 200u; iter = iter + 1u) {
            if (cost >= 420u) {
                best_safe_t = min(best_safe_t, max(0.0, t_prev - max(t * cone_slope * 1.5, 0.25)));
                body_hit = true;
                break;
            }
            if (t > t_limit) {
                escaped = true;
                break;
            }
            let p = rd * t;
            let r_cone = t * cone_slope;

            let target_voxel = max(0.001, t * pixel_angle * 0.875);
            let cheb = max(abs(p.x), max(abs(p.y), abs(p.z)));
            let min_s = max(target_voxel, cheb * (1.0 / 2900.0));
            let min_l = u32(clamp(floor(log2(min_s * 1000.0)), 0.0, 53.0));

            var k = next_populated_level(occ_lo, occ_hi, max(min_l, empty_climb_l));
            if (k >= CLIPMAP_LEVELS && empty_climb_l > min_l) {
                empty_climb_l = 0u;
                k = next_populated_level(occ_lo, occ_hi, min_l);
            }
            var handled = false;
            var in_any_clipmap = false;
            while (k < CLIPMAP_LEVELS) {
                let lmeta = level_metas[k];
                let s_l = lmeta.rel_origin_voxel.w;
                let b_l = s_l * 8.0;
                let p_l = s_l * 64.0;
                let grid_span = p_l * 64.0;
                let rel = p - lmeta.rel_origin_voxel.xyz;
                if (all(rel >= vec3<f32>(0.0)) && all(rel < vec3<f32>(grid_span))) {
                    in_any_clipmap = true;
                    let page_c = vec3<u32>(floor(rel / p_l));
                    let tp = (page_c + lmeta.origin_mod.xyz) & vec3<u32>(63u);
                    let page_val = page_grids[k * PAGE_SLOTS_PER_LEVEL + tp.z * 4096u + tp.y * 64u + tp.x];

                    if (page_val != GPU_PAGE_EMPTY && empty_climb_l > min_l) {
                        empty_climb_l = 0u;
                        k = next_populated_level(occ_lo, occ_hi, min_l);
                        continue;
                    }

                    if (page_val == GPU_PAGE_EMPTY) {
                        var t_cur = t;
                        var t_cur_prev = t_prev;
                        let l1_slot_p1 = lmeta.origin_mod.w;
                        for (var dda: u32 = 0u; dda < 16u; dda = dda + 1u) {
                            let rel_c = rd * t_cur - lmeta.rel_origin_voxel.xyz;
                            if (any(rel_c < vec3<f32>(0.0)) || any(rel_c >= vec3<f32>(grid_span))) {
                                break;
                            }
                            let pc = vec3<u32>(floor(rel_c / p_l));
                            let tpc = (pc + lmeta.origin_mod.xyz) & vec3<u32>(63u);
                            let p_slot = k * PAGE_SLOTS_PER_LEVEL + tpc.z * 4096u + tpc.y * 64u + tpc.x;
                            if (page_grids[p_slot] != GPU_PAGE_EMPTY) {
                                empty_climb_l = 0u;
                                break;
                            }
                            let local_in_page = rel_c - vec3<f32>(pc) * p_l;
                            var jump_d: f32;
                            if (use_rails) {
                                let raw_r1 = read_l1_rail(l1_slot_p1, tpc, rail_info.idx1);
                                let raw_r2 = read_l1_rail(l1_slot_p1, tpc, rail_info.idx2);
                                let raw_r3 = read_l1_rail(l1_slot_p1, tpc, rail_info.idx3);
                                let trim = select(0u, 1u, (t_cur * cone_slope) > p_l * 0.45);
                                let r1 = select(0u, raw_r1 - trim, raw_r1 > trim);
                                let r2 = select(0u, raw_r2 - trim, raw_r2 > trim);
                                let r3 = select(0u, raw_r3 - trim, raw_r3 > trim);
                                jump_d = compute_3rail_jump(local_in_page, p_l, rail_info, r1, r2, r3);
                            } else {
                                jump_d = fast_cell_exit(local_in_page, p_l, rail_info);
                            }
                            t_cur_prev = t_cur;
                            t_cur = t_cur + jump_d + max(s_l * 0.20, 1e-4);
                            cost = cost + 1u;
                            if (t_cur > t_limit || cost >= 420u) {
                                break;
                            }
                            if (use_rails && jump_d >= p_l * 12.0 && (k + 1u) < CLIPMAP_LEVELS) {
                                empty_climb_l = k + 1u;
                                break;
                            }
                        }
                        t_prev = t_cur_prev;
                        t = t_cur;
                        handled = true;
                        break;
                    } else if (page_val == GPU_PAGE_SOLID) {
                        if (iter == 0u && can_pre_restart && t_pre_cur > t_enter) {
                            t_pre_cur = t_enter;
                            t = t_enter;
                            t_prev = t_enter;
                            handled = true;
                            break;
                        }
                        best_safe_t = min(best_safe_t, max(0.0, min(t_prev, t) - max(r_cone * 1.5, s_l * 1.5)));
                        body_hit = true;
                        handled = true;
                        break;
                    } else if (page_val >= GPU_PAGE_SUB_OFFSET) {
                        let sub_idx = page_val - GPU_PAGE_SUB_OFFSET;
                        let sub_base = sub_idx * SUB_PAGE_SLOTS;
                        let page_min = lmeta.rel_origin_voxel.xyz + vec3<f32>(page_c) * p_l;
                        let inv_bl = 1.0 / b_l;
                        let cell_pad = max(s_l * 0.05, 1e-4);
                        var t_sp = t;
                        var t_sp_prev = t_prev;
                        var sp_advanced = false;
                        var sp_restarted = false;

                        for (var sp_step: u32 = 0u; sp_step < 16u; sp_step = sp_step + 1u) {
                            if (t_sp > t_limit || cost >= 420u) {
                                break;
                            }
                            if (sp_step > 0u && (t_sp * pixel_angle * 0.875) > s_l * 2.15) {
                                break;
                            }
                            let ip = rd * t_sp - page_min;
                            if (any(ip < vec3<f32>(0.0)) || any(ip >= vec3<f32>(p_l))) {
                                break;
                            }
                            let cell_c = min(vec3<u32>(floor(ip * inv_bl)), vec3<u32>(7u));
                            let cell_idx = cell_c.z * 64u + cell_c.y * 8u + cell_c.x;
                            let cell_val = sub_pages[sub_base + cell_idx];

                            if (cell_val == GPU_CELL_EMPTY) {
                                let local_in_cell = ip - vec3<f32>(cell_c) * b_l;
                                var jump_d: f32;
                                if (use_rails) {
                                    let raw_r1 = read_l2_rail(sub_idx, cell_c, rail_info.idx1);
                                    let raw_r2 = read_l2_rail(sub_idx, cell_c, rail_info.idx2);
                                    let raw_r3 = read_l2_rail(sub_idx, cell_c, rail_info.idx3);
                                    let trim = select(0u, 1u, (t_sp * cone_slope) > b_l * 0.45);
                                    let r1 = select(0u, raw_r1 - trim, raw_r1 > trim);
                                    let r2 = select(0u, raw_r2 - trim, raw_r2 > trim);
                                    let r3 = select(0u, raw_r3 - trim, raw_r3 > trim);
                                    jump_d = compute_3rail_jump(local_in_cell, b_l, rail_info, r1, r2, r3);
                                } else {
                                    jump_d = fast_cell_exit(local_in_cell, b_l, rail_info);
                                }
                                t_sp_prev = t_sp;
                                t_sp = t_sp + jump_d + cell_pad;
                                cost = cost + 1u;
                                sp_advanced = true;
                            } else if (cell_val == GPU_CELL_SOLID) {
                                if (iter == 0u && sp_step == 0u && can_pre_restart && t_pre_cur > t_enter) {
                                    t_pre_cur = t_enter;
                                    t_sp = t_enter;
                                    t_sp_prev = t_enter;
                                    sp_restarted = true;
                                    break;
                                }
                                best_safe_t = min(best_safe_t, max(0.0, min(t_sp_prev, t_sp) - max(t_sp * cone_slope * 1.5, s_l * 1.5)));
                                body_hit = true;
                                sp_advanced = true;
                                break;
                            } else if (cell_val >= GPU_CELL_BRICK_OFFSET && cell_val < GPU_CELL_UNBAKED_FLAG) {
                                let brick_idx = cell_val - GPU_CELL_BRICK_OFFSET;
                                let cell_min = page_min + vec3<f32>(cell_c) * b_l;
                                var t_b = t_sp;
                                for (var bs: u32 = 0u; bs < 8u; bs = bs + 1u) {
                                    let local_frac = (rd * t_b - cell_min) * inv_bl;
                                    if (any(local_frac < vec3<f32>(0.0)) || any(local_frac >= vec3<f32>(1.0))) {
                                        break;
                                    }
                                    cost = cost + 2u;
                                    let d = sample_brick_sdf(brick_idx, local_frac, s_l);
                                    let rc = t_b * cone_slope;
                                    let stop_thresh = min(rc * 1.15 + s_l * 0.35, s_l * 2.8);
                                    if (iter == 0u && sp_step == 0u && bs == 0u && can_pre_restart && t_pre_cur > t_enter && d < 0.0) {
                                        t_pre_cur = t_enter;
                                        t_b = t_enter;
                                        t_sp_prev = t_enter;
                                        sp_restarted = true;
                                        break;
                                    }
                                    if (d < s_l * 3.4 && d <= stop_thresh) {
                                        best_safe_t = min(
                                            best_safe_t,
                                            max(0.0, t_b - max(-d, 0.0) * 1.25 - max(rc * 1.45, s_l * 1.6)),
                                        );
                                        body_hit = true;
                                        break;
                                    }
                                    t_sp_prev = t_b;
                                    let max_cell_step = fast_cell_exit(local_frac * b_l, b_l, rail_info) + cell_pad;
                                    let raw_step = select(
                                        max((d - rc * 0.75) * 0.85, max(s_l * 0.35, rc * 0.25)),
                                        d * 0.92,
                                        d >= s_l * 3.4,
                                    );
                                    if (raw_step >= max_cell_step) {
                                        t_b = t_b + max_cell_step;
                                        break;
                                    }
                                    t_b = t_b + raw_step;
                                    if (t_b > t_limit || cost >= 420u) {
                                        break;
                                    }
                                }
                                t_sp = t_b;
                                sp_advanced = true;
                                if (body_hit || sp_restarted) {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }

                        if (sp_advanced || body_hit || sp_restarted) {
                            t_prev = t_sp_prev;
                            t = t_sp;
                            handled = true;
                            break;
                        }
                    }
                }
                k = next_populated_level(occ_lo, occ_hi, k + 1u);
            }

            if (body_hit) {
                break;
            }
            if (!handled) {
                if (empty_climb_l > min_l) {
                    empty_climb_l = 0u;
                    continue;
                }
                if (!in_any_clipmap) {
                    let d_sph = length(p - body_center) - body_radius;
                    if (d_sph > max_shell + r_cone * 1.2 && dot(rd, p - body_center) > 0.0) {
                        escaped = true;
                        break;
                    }
                }
                // Unbaked surface cell or orbital shell outside clipmaps: stop conservatively at t_prev!
                best_safe_t = min(best_safe_t, max(0.0, min(t_prev, t) - max(r_cone * 1.5, target_voxel * 2.0)));
                body_hit = true;
                break;
            }
        }
        if (!body_hit && !escaped) {
            best_safe_t = min(best_safe_t, max(0.0, t_prev - max(t * cone_slope * 1.5, 0.25)));
        }
    }

    return best_safe_t;
}

