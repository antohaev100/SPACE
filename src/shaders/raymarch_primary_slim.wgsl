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
    hit_brick_idx: u32,
    hit_level: u32,
    hit_voxel_idx: u32,
};

struct BrickDdaHit {
    hit: bool,
    started_inside: bool,
    t_out: f32,
    voxel_idx: u32,
    steps: u32,
};

const CLIPMAP_LEVELS: u32 = 54u;
const PAGE_SLOTS_PER_LEVEL: u32 = 262144u;
const SUB_PAGE_SLOTS: u32 = 512u;
const BRICK_OCC_TEX_WIDTH: u32 = 4096u;
const BRICK_OCC_TEX_HEIGHT: u32 = 960u;
const BRICK_META_TEX_WIDTH: u32 = 1024u;
const BRICK_META_TEX_HEIGHT: u32 = 960u;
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
@group(0) @binding(6) var brick_occ_tex: texture_2d<u32>;
@group(0) @binding(7) var brick_meta_tex: texture_2d<u32>;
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

fn brick_occ_coord(brick_idx: u32, q: u32) -> vec2<i32> {
    return vec2<i32>(i32(((brick_idx & 1023u) << 2u) | q), i32(brick_idx >> 10u));
}

fn brick_meta_coord(brick_idx: u32) -> vec2<i32> {
    return vec2<i32>(i32(brick_idx & 1023u), i32(brick_idx >> 10u));
}

/// 1-cell 3D Chebyshev dilation of a 4x4x4 occupancy bitmask (lo: mz=0,1; hi: mz=2,3) in 12 ALU ops.
fn dilate_mip4(lo: u32, hi: u32) -> vec2<u32> {
    let lx = lo | ((lo << 1u) & 0xEEEEEEEEu) | ((lo >> 1u) & 0x77777777u);
    let hx = hi | ((hi << 1u) & 0xEEEEEEEEu) | ((hi >> 1u) & 0x77777777u);
    let lxy = lx | ((lx << 4u) & 0xFFF0FFF0u) | ((lx >> 4u) & 0x0FFF0FFFu);
    let hxy = hx | ((hx << 4u) & 0xFFF0FFF0u) | ((hx >> 4u) & 0x0FFF0FFFu);
    let s0 = lxy & 0xFFFFu;
    let s1 = lxy >> 16u;
    let s2 = hxy & 0xFFFFu;
    let s3 = hxy >> 16u;
    let d0 = s0 | s1;
    let d1 = s0 | s1 | s2;
    let d2 = s1 | s2 | s3;
    let d3 = s2 | s3;
    return vec2<u32>(d0 | (d1 << 16u), d2 | (d3 << 16u));
}

/// 2-level hierarchical bitmask DDA through an 8x8x8 brick:
/// Outer 4x4x4 coarse mip DDA (from brick_meta_tex) -> inner 2x2x2 occupancy DDA (from cached brick_occ_tex quad).
fn march_brick_bitmask(
    brick_idx: u32,
    cell_min: vec3<f32>,
    b_l: f32,
    s_l: f32,
    rd: vec3<f32>,
    t_enter_brick: f32,
    t_limit: f32,
) -> BrickDdaHit {
    let cell_pad = max(s_l * 0.05, 1e-4);
    let bmeta = textureLoad(brick_meta_tex, brick_meta_coord(brick_idx), 0);
    let mip_lo = bmeta.x;
    let mip_hi = bmeta.y;

    let inv_rd = vec3<f32>(
        select(1e20, 1.0 / rd.x, abs(rd.x) > 1e-7),
        select(1e20, 1.0 / rd.y, abs(rd.y) > 1e-7),
        select(1e20, 1.0 / rd.z, abs(rd.z) > 1e-7),
    );
    let p0 = rd * t_enter_brick - cell_min;

    if ((mip_lo | mip_hi) == 0u) {
        let exit_x = select(1e20, (select(0.0, b_l, rd.x >= 0.0) - p0.x) * inv_rd.x, abs(rd.x) > 1e-7);
        let exit_y = select(1e20, (select(0.0, b_l, rd.y >= 0.0) - p0.y) * inv_rd.y, abs(rd.y) > 1e-7);
        let exit_z = select(1e20, (select(0.0, b_l, rd.z >= 0.0) - p0.z) * inv_rd.z, abs(rd.z) > 1e-7);
        let t_exit = t_enter_brick + max(0.0, min(exit_x, min(exit_y, exit_z))) + cell_pad;
        return BrickDdaHit(false, false, t_exit, 0u, 1u);
    }

    let inv_sl = 1.0 / s_l;
    let inv_2sl = 0.5 * inv_sl;
    let step_i = vec3<i32>(
        select(-1, 1, rd.x >= 0.0),
        select(-1, 1, rd.y >= 0.0),
        select(-1, 1, rd.z >= 0.0),
    );
    let pos_step_i = vec3<i32>(
        select(0, 1, rd.x >= 0.0),
        select(0, 1, rd.y >= 0.0),
        select(0, 1, rd.z >= 0.0),
    );
    let t_delta_v = abs(inv_rd) * s_l;
    let t_delta_m = t_delta_v * 2.0;

    var mc = vec3<i32>(clamp(floor(p0 * inv_2sl), vec3<f32>(0.0), vec3<f32>(3.0)));
    let m_edge = vec3<f32>(mc + pos_step_i) * (2.0 * s_l);
    var t_max_m = vec3<f32>(
        select(1e20, t_enter_brick + max(0.0, (m_edge.x - p0.x) * inv_rd.x), abs(rd.x) > 1e-7),
        select(1e20, t_enter_brick + max(0.0, (m_edge.y - p0.y) * inv_rd.y), abs(rd.y) > 1e-7),
        select(1e20, t_enter_brick + max(0.0, (m_edge.z - p0.z) * inv_rd.z), abs(rd.z) > 1e-7),
    );

    var t_cur = t_enter_brick;
    var cached_q: u32 = 4u;
    var occ_q = vec4<u32>(0u);
    var steps: u32 = 1u;

    for (var ms: u32 = 0u; ms < 12u; ms = ms + 1u) {
        let m_bit = ((u32(mc.z) & 1u) << 4u) | (u32(mc.y) << 2u) | u32(mc.x);
        let m_word = select(mip_lo, mip_hi, mc.z >= 2);
        if (((m_word >> m_bit) & 1u) != 0u) {
            let q = u32(mc.z);
            if (q != cached_q) {
                cached_q = q;
                occ_q = textureLoad(brick_occ_tex, brick_occ_coord(brick_idx, q), 0);
                steps = steps + 1u;
            }
            let w_z0 = select(occ_q.x, occ_q.y, mc.y >= 2);
            let w_z1 = select(occ_q.z, occ_q.w, mc.y >= 2);

            var t_v = t_cur;
            let mc_origin = cell_min + vec3<f32>(mc) * (2.0 * s_l);
            let pv = rd * t_v - mc_origin;
            var vc = vec3<i32>(clamp(floor(pv * inv_sl), vec3<f32>(0.0), vec3<f32>(1.0)));
            let v_edge = vec3<f32>(vc + pos_step_i) * s_l;
            var t_max_v = vec3<f32>(
                select(1e20, t_v + max(0.0, (v_edge.x - pv.x) * inv_rd.x), abs(rd.x) > 1e-7),
                select(1e20, t_v + max(0.0, (v_edge.y - pv.y) * inv_rd.y), abs(rd.y) > 1e-7),
                select(1e20, t_v + max(0.0, (v_edge.z - pv.z) * inv_rd.z), abs(rd.z) > 1e-7),
            );

            for (var vs: u32 = 0u; vs < 4u; vs = vs + 1u) {
                let vx = (u32(mc.x) << 1u) | u32(vc.x);
                let vy = (u32(mc.y) << 1u) | u32(vc.y);
                let vz = (u32(mc.z) << 1u) | u32(vc.z);
                let v_bit = ((vy & 3u) << 3u) | vx;
                let v_word = select(w_z0, w_z1, vc.z != 0);
                if (((v_word >> v_bit) & 1u) != 0u) {
                    if (t_v <= t_limit) {
                        let voxel_idx = (vz << 6u) | (vy << 3u) | vx;
                        let started_inside = (ms == 0u && vs == 0u);
                        return BrickDdaHit(true, started_inside, t_v, voxel_idx, steps);
                    }
                    break;
                }
                if (t_max_v.x <= t_max_v.y && t_max_v.x <= t_max_v.z) {
                    t_v = t_max_v.x;
                    t_max_v.x = t_max_v.x + t_delta_v.x;
                    vc.x = vc.x + step_i.x;
                    if (vc.x < 0 || vc.x > 1 || t_v > t_limit) { break; }
                } else if (t_max_v.y <= t_max_v.z) {
                    t_v = t_max_v.y;
                    t_max_v.y = t_max_v.y + t_delta_v.y;
                    vc.y = vc.y + step_i.y;
                    if (vc.y < 0 || vc.y > 1 || t_v > t_limit) { break; }
                } else {
                    t_v = t_max_v.z;
                    t_max_v.z = t_max_v.z + t_delta_v.z;
                    vc.z = vc.z + step_i.z;
                    if (vc.z < 0 || vc.z > 1 || t_v > t_limit) { break; }
                }
            }
        }

        if (t_max_m.x <= t_max_m.y && t_max_m.x <= t_max_m.z) {
            t_cur = t_max_m.x;
            t_max_m.x = t_max_m.x + t_delta_m.x;
            mc.x = mc.x + step_i.x;
            if (mc.x < 0 || mc.x > 3) { break; }
        } else if (t_max_m.y <= t_max_m.z) {
            t_cur = t_max_m.y;
            t_max_m.y = t_max_m.y + t_delta_m.y;
            mc.y = mc.y + step_i.y;
            if (mc.y < 0 || mc.y > 3) { break; }
        } else {
            t_cur = t_max_m.z;
            t_max_m.z = t_max_m.z + t_delta_m.z;
            mc.z = mc.z + step_i.z;
            if (mc.z < 0 || mc.z > 3) { break; }
        }
        if (t_cur > t_limit) {
            break;
        }
    }

    return BrickDdaHit(false, false, max(t_cur, t_enter_brick) + cell_pad, 0u, steps);
}

/// Prepass-only dilated 4x4x4 coarse mip DDA (reads ONLY brick_meta_tex, zero brick_occ_tex touches).
fn march_brick_prepass_mip(
    brick_idx: u32,
    cell_min: vec3<f32>,
    b_l: f32,
    s_l: f32,
    rd: vec3<f32>,
    t_enter_brick: f32,
    t_limit: f32,
) -> vec2<f32> {
    let cell_pad = max(s_l * 0.05, 1e-4);
    let bmeta = textureLoad(brick_meta_tex, brick_meta_coord(brick_idx), 0);
    let inv_rd = vec3<f32>(
        select(1e20, 1.0 / rd.x, abs(rd.x) > 1e-7),
        select(1e20, 1.0 / rd.y, abs(rd.y) > 1e-7),
        select(1e20, 1.0 / rd.z, abs(rd.z) > 1e-7),
    );
    let p0 = rd * t_enter_brick - cell_min;
    if ((bmeta.x | bmeta.y) == 0u) {
        let exit_x = select(1e20, (select(0.0, b_l, rd.x >= 0.0) - p0.x) * inv_rd.x, abs(rd.x) > 1e-7);
        let exit_y = select(1e20, (select(0.0, b_l, rd.y >= 0.0) - p0.y) * inv_rd.y, abs(rd.y) > 1e-7);
        let exit_z = select(1e20, (select(0.0, b_l, rd.z >= 0.0) - p0.z) * inv_rd.z, abs(rd.z) > 1e-7);
        return vec2<f32>(0.0, t_enter_brick + max(0.0, min(exit_x, min(exit_y, exit_z))) + cell_pad);
    }

    let dm = dilate_mip4(bmeta.x, bmeta.y);
    let inv_2sl = 0.5 / s_l;
    let step_i = vec3<i32>(
        select(-1, 1, rd.x >= 0.0),
        select(-1, 1, rd.y >= 0.0),
        select(-1, 1, rd.z >= 0.0),
    );
    let pos_step_i = vec3<i32>(
        select(0, 1, rd.x >= 0.0),
        select(0, 1, rd.y >= 0.0),
        select(0, 1, rd.z >= 0.0),
    );
    let t_delta_m = abs(inv_rd) * (2.0 * s_l);
    var mc = vec3<i32>(clamp(floor(p0 * inv_2sl), vec3<f32>(0.0), vec3<f32>(3.0)));
    let m_edge = vec3<f32>(mc + pos_step_i) * (2.0 * s_l);
    var t_max_m = vec3<f32>(
        select(1e20, t_enter_brick + max(0.0, (m_edge.x - p0.x) * inv_rd.x), abs(rd.x) > 1e-7),
        select(1e20, t_enter_brick + max(0.0, (m_edge.y - p0.y) * inv_rd.y), abs(rd.y) > 1e-7),
        select(1e20, t_enter_brick + max(0.0, (m_edge.z - p0.z) * inv_rd.z), abs(rd.z) > 1e-7),
    );
    var t_cur = t_enter_brick;

    for (var ms: u32 = 0u; ms < 12u; ms = ms + 1u) {
        let m_bit = ((u32(mc.z) & 1u) << 4u) | (u32(mc.y) << 2u) | u32(mc.x);
        let m_word = select(dm.x, dm.y, mc.z >= 2);
        if (((m_word >> m_bit) & 1u) != 0u) {
            return vec2<f32>(1.0, t_cur);
        }
        if (t_max_m.x <= t_max_m.y && t_max_m.x <= t_max_m.z) {
            t_cur = t_max_m.x;
            t_max_m.x = t_max_m.x + t_delta_m.x;
            mc.x = mc.x + step_i.x;
            if (mc.x < 0 || mc.x > 3) { break; }
        } else if (t_max_m.y <= t_max_m.z) {
            t_cur = t_max_m.y;
            t_max_m.y = t_max_m.y + t_delta_m.y;
            mc.y = mc.y + step_i.y;
            if (mc.y < 0 || mc.y > 3) { break; }
        } else {
            t_cur = t_max_m.z;
            t_max_m.z = t_max_m.z + t_delta_m.z;
            mc.z = mc.z + step_i.z;
            if (mc.z < 0 || mc.z > 3) { break; }
        }
        if (t_cur > t_limit) {
            break;
        }
    }
    return vec2<f32>(0.0, max(t_cur, t_enter_brick) + cell_pad);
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
    hit_voxel_idx: u32,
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
        let voxel_word = select(0u, 0x80000000u | (hit_voxel_idx & 511u), hit_brick_idx != 0xFFFFFFFFu);
        return vec4<u32>(
            bitcast<u32>(t_hit),
            hit_brick_idx,
            hit_meta,
            voxel_word,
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
    record_stats: bool,
) -> MarchSlimResult {
    var t = t_init;
    var t_pre_cur = t_pre_init;
    let can_pre_restart = (cost_init == 0u) && (t_pre_cur > t_enter);
    var cost = cost_init;
    var hit_surface = false;
    var deferred_clipmap = false;
    var deferred_analytic = false;
    var demands_emitted: u32 = 0u;

    var t_hit: f32 = 1e30;
    var hit_brick_idx: u32 = 0xFFFFFFFFu;
    var hit_level: u32 = CLIPMAP_LEVELS;
    var hit_voxel_idx: u32 = 0u;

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
                            if (sp_advanced) {
                                hit_surface = true;
                                t_hit = t_sp;
                                hit_brick_idx = 0xFFFFFFFFu;
                                hit_level = k;
                                hit_voxel_idx = 0u;
                                break;
                            }
                            if (!saw_solid) {
                                saw_solid = true;
                                solid_level = k;
                            }
                            break;
                        } else if (cell_val >= GPU_CELL_BRICK_OFFSET && cell_val < GPU_CELL_UNBAKED_FLAG) {
                            c_brick_cells = c_brick_cells + 1u;
                            let brick_idx = cell_val - GPU_CELL_BRICK_OFFSET;
                            let cell_min = page_min + vec3<f32>(cell_c) * b_l;
                            let dda_hit = march_brick_bitmask(brick_idx, cell_min, b_l, s_l, rd, t_sp, t_limit);
                            cost = cost + dda_hit.steps * 2u;
                            c_brick_samples = c_brick_samples + dda_hit.steps;
                            if (dda_hit.hit) {
                                if (iter == 0u && sp_step == 0u && dda_hit.started_inside && can_pre_restart && t_pre_cur > t_enter) {
                                    t_pre_cur = t_enter;
                                    t_sp = t_enter;
                                    c_pre_restart = c_pre_restart + 1u;
                                    sp_restarted = true;
                                    sp_advanced = true;
                                    break;
                                }
                                hit_surface = true;
                                t_hit = dda_hit.t_out;
                                hit_brick_idx = brick_idx;
                                hit_level = k;
                                hit_voxel_idx = dda_hit.voxel_idx;
                                t_sp = dda_hit.t_out;
                                sp_advanced = true;
                                break;
                            }
                            t_sp = dda_hit.t_out;
                            sp_advanced = true;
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
                    t_hit = t;
                    hit_brick_idx = 0xFFFFFFFFu;
                    hit_level = solid_level;
                    hit_voxel_idx = 0u;
                    break;
                }
                cost = cost + 4u;
                t = t + max(target_voxel * 12.0, 0.25);
            } else {
                // Outside all active clipmaps (orbital / distant moon):
                // Pass 1 NEVER triggers analytic fallback directly; defer to Pass 2 first.
                c_analytic = c_analytic + 1u;
                if (allow_defer_analytic) {
                    deferred_analytic = true;
                } else if (allow_defer_clipmap) {
                    deferred_clipmap = true;
                }
                break;
            }
        }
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
        hit_brick_idx,
        hit_level,
        hit_voxel_idx,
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
            0u,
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
    var hit_voxel_idx: u32 = 0u;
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

        // Pass 1: ZERO analytic SDF fallback (allow_defer_analytic = false).
        // Any grazing or out-of-clipmap ray defers to Pass 2 (tail_state[0]).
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
            false,
            count_stats,
        );

        if (res.deferred_clipmap) {
            let payload = pack_tail_state(
                gid.xy,
                skip_mask_planets,
                skip_mask_moons,
                best_kind,
                best_idx,
                attempt,
                res.cost,
                CLIPMAP_LEVELS,
                hit_star_idx,
                res.t,
                t_limit,
                nearest_star_t,
                1e30,
                t_enter,
                1.0,
                0xFFFFFFFFu,
                vec3<f32>(0.5),
            );
            let slot = atomicAdd(&tail_state[0], 1u);
            if (slot < max_tail) {
                tail_queue[slot] = payload;
                return;
            }
            break;
        }

        if (res.hit_surface) {
            hit_surface = true;
            t_hit = res.t;
            hit_brick_idx = res.hit_brick_idx;
            hit_level = res.hit_level;
            hit_voxel_idx = res.hit_voxel_idx;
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
        hit_voxel_idx,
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
    var hit_voxel_idx: u32 = 0u;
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
                CLIPMAP_LEVELS,
                hit_star_idx,
                res0.t,
                st.t_state.y,
                nearest_star_t,
                1e30,
                st.t_state.x,
                1.0,
                0xFFFFFFFFu,
                vec3<f32>(0.5),
            );
            return;
        }
    }

    if (res0.hit_surface) {
        hit_surface = true;
        t_hit = res0.t;
        hit_brick_idx = res0.hit_brick_idx;
        hit_level = res0.hit_level;
        hit_voxel_idx = res0.hit_voxel_idx;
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
                        CLIPMAP_LEVELS,
                        hit_star_idx,
                        res_next.t,
                        t_limit,
                        nearest_star_t,
                        1e30,
                        t_enter,
                        1.0,
                        0xFFFFFFFFu,
                        vec3<f32>(0.5),
                    );
                    return;
                }
            }
            if (res_next.hit_surface) {
                hit_surface = true;
                t_hit = res_next.t;
                hit_brick_idx = res_next.hit_brick_idx;
                hit_level = res_next.hit_level;
                hit_voxel_idx = res_next.hit_voxel_idx;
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
        hit_voxel_idx,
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

/// Zero-SDF Slim Quarter-Resolution Conservative Cone-Marching Depth Pre-Pass (1/16th pixel count).
/// Runs with minimal registers (no sdf.wgsl!) and capped grazing cost so prepass takes ~1ms while
/// skipping ~96% of L1 empty space, ~81% of L2 empty space, and ~21% pure sky!
@fragment
fn fs_prepass_slim(in: VsOut) -> @location(0) f32 {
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
        var t = t_enter;
        var t_prev = t_enter;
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
                                best_safe_t = min(best_safe_t, max(0.0, min(t_sp_prev, t_sp) - max(t_sp * cone_slope * 1.5, s_l * 1.5)));
                                body_hit = true;
                                sp_advanced = true;
                                break;
                            } else if (cell_val >= GPU_CELL_BRICK_OFFSET && cell_val < GPU_CELL_UNBAKED_FLAG) {
                                let brick_idx = cell_val - GPU_CELL_BRICK_OFFSET;
                                let cell_min = page_min + vec3<f32>(cell_c) * b_l;
                                cost = cost + 2u;
                                let mip_res = march_brick_prepass_mip(brick_idx, cell_min, b_l, s_l, rd, t_sp, t_limit);
                                if (mip_res.x > 0.5) {
                                    let rc = mip_res.y * cone_slope;
                                    best_safe_t = min(
                                        best_safe_t,
                                        max(0.0, mip_res.y - max(rc * 1.45, s_l * 2.0)),
                                    );
                                    body_hit = true;
                                    t_sp = mip_res.y;
                                    sp_advanced = true;
                                    break;
                                }
                                t_sp_prev = t_sp;
                                t_sp = mip_res.y;
                                sp_advanced = true;
                            } else {
                                break;
                            }
                        }

                        if (sp_advanced || body_hit) {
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

