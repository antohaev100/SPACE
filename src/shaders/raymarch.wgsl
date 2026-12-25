// Fullscreen triangle ray-marcher with 54-level clipmap + u64 bitmask + shadows + AO (Spec §5)
// Concatenated after sdf.wgsl in renderer.rs.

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

const MAX_TAIL_RAYS_LIMIT: u32 = 2796202u; // 128 MiB / 48 B (fits >100% of 1080p)
const FAST_PASS_COST_CAP: u32 = 200u; // Wavefront Pass 1 cap: finishes ~80-90% of pixels directly, compacts true grazing tail

struct TailRayState {
    px_masks: vec4<u32>,  // x=(py<<16)|px, y=skip_mask_planets, z=skip_mask_moons, w=packed(idx:6, kind:2, attempt:2, cost:10, min_level:6, star_idx:6)
    t_state: vec4<f32>,   // x=t, y=t_limit, z=nearest_star_t, w=min_d
    min_hit: vec4<u32>,   // x=bitcast<u32>(min_t), y=bitcast<u32>(min_eps), z=min_brick_idx, w=packed min_local_frac
};

// Group 1 bindings: march pipelines bind (0,1,2,3) [total 8 storage bufs]; shade binds (0,4,5,6) [total 7 storage bufs].
@group(1) @binding(0) var<storage, read_write> gbuf: array<vec4<u32>>;
@group(1) @binding(1) var<storage, read_write> tail_queue: array<TailRayState>;
@group(1) @binding(2) var<storage, read_write> tail_state: array<atomic<u32>>;
@group(1) @binding(3) var<storage, read_write> demand_buf: array<atomic<u32>>;
@group(1) @binding(4) var hdr_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(5) var<storage, read> materials: array<MaterialPbr>;
@group(1) @binding(6) var<storage, read> surface_payload: array<u32>;

fn pack_local_frac(v: vec3<f32>) -> u32 {
    let q = vec3<u32>(clamp(v, vec3<f32>(0.0), vec3<f32>(1.0)) * 1023.0 + 0.5);
    return (q.x & 1023u) | ((q.y & 1023u) << 10u) | ((q.z & 1023u) << 20u);
}

fn unpack_local_frac(p: u32) -> vec3<f32> {
    let q = vec3<u32>(p & 1023u, (p >> 10u) & 1023u, (p >> 20u) & 1023u);
    return vec3<f32>(q) * (1.0 / 1023.0);
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    // Fullscreen triangle (3 vertices, no vertex buffer, no depth buffer)
    let x = f32((vid & 1u) << 2u) - 1.0;
    let y = f32((vid & 2u) << 1u) - 1.0;
    var out: VsOut;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

// --- 64-bit Occupancy Bitmask Helpers (vec2<u32>) ---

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

// --- Ray-Sphere Intersection (camera at origin) ---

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

// --- Bitmask Brick Occupancy, 4x4x4 Mip & Compact Surface Payload Pool ---

struct BrickDdaHit {
    hit: bool,
    started_inside: bool,
    t_out: f32,
    voxel_idx: u32,
    steps: u32,
    near_mip_t: f32,
};

struct BakedSurface {
    normal: vec3<f32>,
    mat_id: u32,
};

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

/// 2-level hierarchical bitmask DDA through an 8x8x8 brick for primary, shadow, reflection, and GI rays.
fn march_brick_bitmask(
    brick_idx: u32,
    cell_min: vec3<f32>,
    b_l: f32,
    s_l: f32,
    ro: vec3<f32>,
    rd: vec3<f32>,
    t_enter_brick: f32,
    t_limit: f32,
    min_safe_t: f32,
) -> BrickDdaHit {
    let cell_pad = max(s_l * 0.05, 1e-4);
    let bmeta = textureLoad(brick_meta_tex, vec2<i32>(brick_meta_coord(brick_idx)), 0);
    let mip_lo = bmeta.x;
    let mip_hi = bmeta.y;

    let inv_rd = vec3<f32>(
        select(1e20, 1.0 / rd.x, abs(rd.x) > 1e-7),
        select(1e20, 1.0 / rd.y, abs(rd.y) > 1e-7),
        select(1e20, 1.0 / rd.z, abs(rd.z) > 1e-7),
    );
    let p0 = ro + rd * t_enter_brick - cell_min;

    if ((mip_lo | mip_hi) == 0u) {
        let exit_x = select(1e20, (select(0.0, b_l, rd.x >= 0.0) - p0.x) * inv_rd.x, abs(rd.x) > 1e-7);
        let exit_y = select(1e20, (select(0.0, b_l, rd.y >= 0.0) - p0.y) * inv_rd.y, abs(rd.y) > 1e-7);
        let exit_z = select(1e20, (select(0.0, b_l, rd.z >= 0.0) - p0.z) * inv_rd.z, abs(rd.z) > 1e-7);
        let t_exit = t_enter_brick + max(0.0, min(exit_x, min(exit_y, exit_z))) + cell_pad;
        return BrickDdaHit(false, false, t_exit, 0u, 1u, 1e30);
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
    var near_mip_t: f32 = 1e30;

    for (var ms: u32 = 0u; ms < 12u; ms = ms + 1u) {
        let m_bit = ((u32(mc.z) & 1u) << 4u) | (u32(mc.y) << 2u) | u32(mc.x);
        let m_word = select(mip_lo, mip_hi, mc.z >= 2);
        if (((m_word >> m_bit) & 1u) != 0u) {
            if (t_cur >= min_safe_t) {
                near_mip_t = min(near_mip_t, t_cur);
            }
            let q = u32(mc.z);
            if (q != cached_q) {
                cached_q = q;
                occ_q = textureLoad(brick_occ_tex, vec2<i32>(brick_occ_coord(brick_idx, q)), 0);
                steps = steps + 1u;
            }
            let w_z0 = select(occ_q.x, occ_q.y, mc.y >= 2);
            let w_z1 = select(occ_q.z, occ_q.w, mc.y >= 2);

            var t_v = t_cur;
            let mc_origin = cell_min + vec3<f32>(mc) * (2.0 * s_l);
            let pv = ro + rd * t_v - mc_origin;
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
                    if (t_v >= min_safe_t && t_v <= t_limit) {
                        let voxel_idx = (vz << 6u) | (vy << 3u) | vx;
                        let started_inside = (ms == 0u && vs == 0u);
                        return BrickDdaHit(true, started_inside, t_v, voxel_idx, steps, near_mip_t);
                    }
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

    return BrickDdaHit(false, false, max(t_cur, t_enter_brick) + cell_pad, 0u, steps, near_mip_t);
}

/// Prepass-only dilated 4x4x4 coarse mip DDA (reads ONLY brick_meta_tex).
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
    let bmeta = textureLoad(brick_meta_tex, vec2<i32>(brick_meta_coord(brick_idx)), 0);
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

/// Fetches the prebaked C1-seamless normal + exact per-voxel material ID from the 2-tier GPU slab pool
/// via deterministic exposed-surface popcount indexing (ZERO SDF evaluations!).
fn fetch_baked_surface_payload(
    brick_idx: u32,
    voxel_idx: u32,
    fallback_n: vec3<f32>,
) -> BakedSurface {
    let bmeta = textureLoad(brick_meta_tex, vec2<i32>(brick_meta_coord(brick_idx)), 0);
    let dom_mat = min((bmeta.w >> 24u) & 0x3Fu, MATERIALS_PER_BODY - 1u);
    if ((bmeta.w & SLAB_HAS_FLAG) == 0u || bmeta.z == 0xFFFFFFFFu) {
        return BakedSurface(fallback_n, dom_mat);
    }
    let v = voxel_idx & 511u;
    let target_w = v >> 5u;
    let target_b = v & 31u;
    let max_q = min(3u, (target_w + 2u) >> 2u);
    var occ: array<u32, 16>;
    for (var q: u32 = 0u; q <= max_q; q = q + 1u) {
        let quad = textureLoad(brick_occ_tex, vec2<i32>(brick_occ_coord(brick_idx, q)), 0);
        let base_w = q << 2u;
        occ[base_w] = quad.x;
        occ[base_w + 1u] = quad.y;
        occ[base_w + 2u] = quad.z;
        occ[base_w + 3u] = quad.w;
    }
    var slot: u32 = 0u;
    for (var w: u32 = 0u; w <= target_w; w = w + 1u) {
        let cur = occ[w];
        let y_pair = occ[w ^ 1u];
        var z_minus: u32 = 0u;
        if (w >= 2u) { z_minus = occ[w - 2u]; }
        var z_plus: u32 = 0u;
        if (w < 14u) { z_plus = occ[w + 2u]; }
        let exp_w = compute_exposed_word_from_neighbors(w, cur, y_pair, z_minus, z_plus);
        if (w < target_w) {
            slot = slot + countOneBits(exp_w);
        } else {
            if (((exp_w >> target_b) & 1u) == 0u) {
                return BakedSurface(fallback_n, dom_mat);
            }
            let mask_before = (1u << target_b) - 1u;
            slot = slot + countOneBits(exp_w & mask_before);
        }
    }
    let cap = select(SMALL_SLAB_WORDS, LARGE_SLAB_WORDS, (bmeta.w & SLAB_LARGE_FLAG) != 0u);
    if (slot >= cap) {
        return BakedSurface(fallback_n, dom_mat);
    }
    let payload = surface_payload[bmeta.z + slot];
    return BakedSurface(unpack_surface_normal(payload), unpack_surface_mat_id(payload));
}

struct BrickSampleHit {
    found: bool,
    is_solid: bool,
    brick_idx: u32,
    local_frac: vec3<f32>,
};

/// 2-level sparse toroidal lookup: L1 page_grids (64^3) -> L2 sub_pages (8^3) -> brick_idx.
fn lookup_sparse_brick(level: u32, p: vec3<f32>) -> BrickSampleHit {
    let lmeta = level_metas[level];
    let s_l = lmeta.rel_origin_voxel.w;
    let b_l = s_l * 8.0;
    let p_l = s_l * 64.0;
    let grid_span = p_l * 64.0;
    let rel = p - lmeta.rel_origin_voxel.xyz;
    if (any(rel < vec3<f32>(0.0)) || any(rel >= vec3<f32>(grid_span))) {
        return BrickSampleHit(false, false, 0u, vec3<f32>(0.5));
    }
    let page_c = vec3<u32>(floor(rel / p_l));
    let tp = (page_c + lmeta.origin_mod.xyz) & vec3<u32>(63u);
    let page_val = page_grids[level * PAGE_SLOTS_PER_LEVEL + tp.z * 4096u + tp.y * 64u + tp.x];
    if (page_val == GPU_PAGE_SOLID) {
        return BrickSampleHit(false, true, 0u, vec3<f32>(0.5));
    }
    if (page_val < GPU_PAGE_SUB_OFFSET) {
        return BrickSampleHit(false, false, 0u, vec3<f32>(0.5));
    }
    let sub_idx = page_val - GPU_PAGE_SUB_OFFSET;
    let in_page = rel - vec3<f32>(page_c) * p_l;
    let cell_c = min(vec3<u32>(floor(in_page / b_l)), vec3<u32>(7u));
    let cell_idx = cell_c.z * 64u + cell_c.y * 8u + cell_c.x;
    let cell_val = sub_pages[sub_idx * SUB_PAGE_SLOTS + cell_idx];
    if (cell_val == GPU_CELL_SOLID) {
        return BrickSampleHit(false, true, 0u, vec3<f32>(0.5));
    }
    if (cell_val >= GPU_CELL_BRICK_OFFSET && cell_val < GPU_CELL_UNBAKED_FLAG) {
        let local_frac = clamp((in_page - vec3<f32>(cell_c) * b_l) / b_l, vec3<f32>(0.0), vec3<f32>(1.0));
        return BrickSampleHit(true, false, cell_val - GPU_CELL_BRICK_OFFSET, local_frac);
    }
    return BrickSampleHit(false, false, 0u, vec3<f32>(0.5));
}

/// Lock-free ray-guided L1 macro-page demand emitter with read-first 4-probe atomic deduplication.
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

/// Lock-free ray-guided L2 brick demand emitter with read-first 4-probe atomic deduplication.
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

/// Converts analytical SurfaceMat into MaterialPbr ONLY for far-orbit hits beyond populated clipmaps.
fn material_from_surface_mat(sm: SurfaceMat) -> MaterialPbr {
    return MaterialPbr(
        vec4<f32>(sm.albedo, 0.0),
        vec4<f32>(sm.roughness, sm.spec_strength, 1.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, sm.is_water, select(0.0, 0.55, sm.roughness > 0.88), 0.0),
    );
}

/// Exact ray distance to exit a brick cell [0, brick_size]^3 from local_in_cell along rd.
/// Initialized to 1e30 so diagonal exits up to sqrt(3) * brick_size are never capped.
fn cell_exit_distance(local_in_cell: vec3<f32>, rd: vec3<f32>, brick_size: f32) -> f32 {
    var t_exit: f32 = 1e30;
    if (abs(rd.x) > 1e-6) {
        let plane = select(0.0, brick_size, rd.x > 0.0);
        t_exit = min(t_exit, (plane - local_in_cell.x) / rd.x);
    }
    if (abs(rd.y) > 1e-6) {
        let plane = select(0.0, brick_size, rd.y > 0.0);
        t_exit = min(t_exit, (plane - local_in_cell.y) / rd.y);
    }
    if (abs(rd.z) > 1e-6) {
        let plane = select(0.0, brick_size, rd.z > 0.0);
        t_exit = min(t_exit, (plane - local_in_cell.z) / rd.z);
    }
    return max(t_exit, 0.0);
}

/// Evaluates terrain + ocean SDF (skipping micro prop loops) for fast shadow/AO analytical fallback.
fn eval_target_terrain_only(kind: u32, idx: u32, p: vec3<f32>, voxel_spacing: f32) -> f32 {
    var b: BodyGpu;
    if (kind == 1u) { b = planets[idx]; } else { b = moons[idx]; }
    var sph_delta: f32 = 0.0;
    var d_sphere: f32;
    if (b.ridge_dist.w < 1.5e9) {
        sph_delta = precise_sphere_delta(b, p);
        d_sphere = b.radial_up_shell.w + sph_delta;
    } else {
        d_sphere = length(p - b.rel_pos_radius.xyz) - b.rel_pos_radius.w;
    }
    return evaluate_single_body_terrain_only(b, p, d_sphere, sph_delta, voxel_spacing);
}

/// Evaluates the procedural SDF of a specific body (kind 1 = planet, 2 = moon).
fn eval_target_body(kind: u32, idx: u32, p: vec3<f32>, voxel_spacing: f32) -> f32 {
    var b: BodyGpu;
    if (kind == 1u) { b = planets[idx]; } else { b = moons[idx]; }
    return evaluate_single_body_sdf(b, p, voxel_spacing);
}

fn eval_target_sph_pair(kind: u32, idx: u32, p: vec3<f32>) -> vec2<f32> {
    if (kind == 1u) {
        if (planets[idx].ridge_dist.w < 1.5e9) {
            let b = planets[idx];
            let delta = precise_sphere_delta(b, p);
            return vec2<f32>(b.radial_up_shell.w + delta, delta);
        }
        let rp = planets[idx].rel_pos_radius;
        return vec2<f32>(length(p - rp.xyz) - rp.w, 0.0);
    }
    if (moons[idx].ridge_dist.w < 1.5e9) {
        let b = moons[idx];
        let delta = precise_sphere_delta(b, p);
        return vec2<f32>(b.radial_up_shell.w + delta, delta);
    }
    let rp = moons[idx].rel_pos_radius;
    return vec2<f32>(length(p - rp.xyz) - rp.w, 0.0);
}

fn eval_target_body_at_sph(kind: u32, idx: u32, p: vec3<f32>, sph_pair: vec2<f32>, voxel_spacing: f32) -> f32 {
    var b: BodyGpu;
    if (kind == 1u) { b = planets[idx]; } else { b = moons[idx]; }
    return evaluate_single_body_sdf_at_sph(b, p, sph_pair.x, sph_pair.y, voxel_spacing);
}

fn safe_normalize_or(g: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(g, g);
    if (l2 > 1e-18) {
        return g * inverseSqrt(l2);
    }
    let f2 = dot(fallback, fallback);
    if (f2 > 1e-18) {
        return fallback * inverseSqrt(f2);
    }
    return vec3<f32>(0.0, 1.0, 0.0);
}

/// 4-tap analytic tetrahedron normal ONLY for far-orbit hits outside active clipmaps.
fn estimate_normal_analytic(
    kind: u32,
    idx: u32,
    p: vec3<f32>,
    voxel_spacing: f32,
) -> vec3<f32> {
    let k1 = vec3<f32>(1.0, -1.0, -1.0);
    let k2 = vec3<f32>(-1.0, -1.0, 1.0);
    let k3 = vec3<f32>(-1.0, 1.0, -1.0);
    let k4 = vec3<f32>(1.0, 1.0, 1.0);
    let body_center = select(moons[idx].rel_pos_radius.xyz, planets[idx].rel_pos_radius.xyz, kind == 1u);
    let radial_fb = p - body_center;
    let eps = max(0.0005, voxel_spacing * 0.45);
    let dirs = array<vec3<f32>, 4>(k1, k2, k3, k4);
    var grad = vec3<f32>(0.0);
    for (var ti: u32 = 0u; ti < 4u; ti = ti + 1u) {
        grad = grad + dirs[ti] * eval_target_body(kind, idx, p + dirs[ti] * eps, voxel_spacing);
    }
    return safe_normalize_or(grad, radial_fb);
}

struct SecondaryHit {
    hit: bool,
    t: f32,
    mat_id: u32,
    normal: vec3<f32>,
};

/// Unified clipmap secondary ray tracer (2-level sparse dual-level DDA + inner-brick mini-march + baked mat_id).
/// Powers both specular reflections (`fast_gi = false`) and ultra-fast 1-bounce GI (`fast_gi = true`).
fn trace_clipmap_secondary(
    origin: vec3<f32>,
    dir: vec3<f32>,
    start_t: f32,
    max_t: f32,
    start_voxel: f32,
    cone_slope: f32,
    max_iters: u32,
    self_kind: u32,
    self_idx: u32,
    fast_gi: bool,
) -> SecondaryHit {
    let occ_lo = frame.occupancy.x;
    let occ_hi = frame.occupancy.y;
    let body_center = select(moons[self_idx].rel_pos_radius.xyz, planets[self_idx].rel_pos_radius.xyz, self_kind == 1u);
    let dda_cap = select(12u, 8u, fast_gi);
    let brick_cap = select(6u, 4u, fast_gi);
    let use_rails = (frame.counts.w & 2048u) == 0u;
    let rail_info = build_rail_ray_info(dir);
    var t = start_t;

    for (var iter: u32 = 0u; iter < max_iters; iter = iter + 1u) {
        if (t > max_t) {
            break;
        }
        let p = origin + dir * t;
        let sample_s = max(start_voxel, t * cone_slope);
        let cheb = max(abs(p.x), max(abs(p.y), abs(p.z)));
        let min_s = max(sample_s, cheb * (1.0 / 3200.0));
        let desired_l = u32(clamp(floor(log2(max(min_s, 0.001) * 1000.0)), 0.0, 53.0));

        var k = next_populated_level(occ_lo, occ_hi, desired_l);
        var handled = false;
        while (k < CLIPMAP_LEVELS) {
            let lmeta = level_metas[k];
            let s_l = lmeta.rel_origin_voxel.w;
            let b_l = s_l * 8.0;
            let p_l = s_l * 64.0;
            let grid_span = p_l * 64.0;
            let rel = p - lmeta.rel_origin_voxel.xyz;
            if (all(rel >= vec3<f32>(0.0)) && all(rel < vec3<f32>(grid_span))) {
                let page_c = vec3<u32>(floor(rel / p_l));
                let tp = (page_c + lmeta.origin_mod.xyz) & vec3<u32>(63u);
                let page_val = page_grids[k * PAGE_SLOTS_PER_LEVEL + tp.z * 4096u + tp.y * 64u + tp.x];

                if (page_val == GPU_PAGE_EMPTY) {
                    var t_cur = t;
                    for (var dda: u32 = 0u; dda < dda_cap; dda = dda + 1u) {
                        let rel_c = (origin + dir * t_cur) - lmeta.rel_origin_voxel.xyz;
                        if (any(rel_c < vec3<f32>(0.0)) || any(rel_c >= vec3<f32>(grid_span))) {
                            break;
                        }
                        let pc = vec3<u32>(floor(rel_c / p_l));
                        let tpc = (pc + lmeta.origin_mod.xyz) & vec3<u32>(63u);
                        let p_slot = k * PAGE_SLOTS_PER_LEVEL + tpc.z * 4096u + tpc.y * 64u + tpc.x;
                        if (page_grids[p_slot] != GPU_PAGE_EMPTY) {
                            break;
                        }
                        let local_in_page = rel_c - vec3<f32>(pc) * p_l;
                        var jump_d: f32;
                        if (use_rails) {
                            let r1 = read_l1_rail(lmeta.origin_mod.w, tpc, rail_info.idx1);
                            let r2 = read_l1_rail(lmeta.origin_mod.w, tpc, rail_info.idx2);
                            let r3 = read_l1_rail(lmeta.origin_mod.w, tpc, rail_info.idx3);
                            jump_d = compute_3rail_jump(local_in_page, p_l, rail_info, r1, r2, r3);
                        } else {
                            jump_d = cell_exit_distance(local_in_page, dir, p_l);
                        }
                        t_cur = t_cur + jump_d + max(s_l * 0.20, 1e-4);
                        if (t_cur > max_t) {
                            break;
                        }
                    }
                    t = t_cur;
                    handled = true;
                    break;
                } else if (page_val >= GPU_PAGE_SUB_OFFSET) {
                    let sub_idx = page_val - GPU_PAGE_SUB_OFFSET;
                    let sub_base = sub_idx * SUB_PAGE_SLOTS;
                    let page_min = lmeta.rel_origin_voxel.xyz + vec3<f32>(page_c) * p_l;
                    let in_page = p - page_min;
                    let cell_c = min(vec3<u32>(floor(in_page / b_l)), vec3<u32>(7u));
                    let cell_idx = cell_c.z * 64u + cell_c.y * 8u + cell_c.x;
                    let cell_val = sub_pages[sub_base + cell_idx];

                    if (cell_val == GPU_CELL_EMPTY) {
                        var t_cur = t;
                        for (var dda: u32 = 0u; dda < dda_cap; dda = dda + 1u) {
                            let ip = (origin + dir * t_cur) - page_min;
                            if (any(ip < vec3<f32>(0.0)) || any(ip >= vec3<f32>(p_l))) {
                                break;
                            }
                            let cc = min(vec3<u32>(floor(ip / b_l)), vec3<u32>(7u));
                            let cidx = cc.z * 64u + cc.y * 8u + cc.x;
                            let c_slot = sub_base + cidx;
                            if (sub_pages[c_slot] != GPU_CELL_EMPTY) {
                                break;
                            }
                            let local_in_cell = ip - vec3<f32>(cc) * b_l;
                            var jump_d: f32;
                            if (use_rails) {
                                let r1 = read_l2_rail(sub_idx, cc, rail_info.idx1);
                                let r2 = read_l2_rail(sub_idx, cc, rail_info.idx2);
                                let r3 = read_l2_rail(sub_idx, cc, rail_info.idx3);
                                jump_d = compute_3rail_jump(local_in_cell, b_l, rail_info, r1, r2, r3);
                            } else {
                                jump_d = cell_exit_distance(local_in_cell, dir, b_l);
                            }
                            t_cur = t_cur + jump_d + max(s_l * 0.08, 1e-4);
                            if (t_cur > max_t) {
                                break;
                            }
                        }
                        t = t_cur;
                        handled = true;
                        break;
                    } else if (cell_val >= GPU_CELL_BRICK_OFFSET && cell_val < GPU_CELL_UNBAKED_FLAG) {
                        let brick_idx = cell_val - GPU_CELL_BRICK_OFFSET;
                        let cell_min = page_min + vec3<f32>(cell_c) * b_l;
                        let min_safe_t = s_l * 2.5;
                        let dda_hit = march_brick_bitmask(brick_idx, cell_min, b_l, s_l, origin, dir, t, max_t, min_safe_t);
                        if (dda_hit.hit) {
                            let pb = origin + dir * dda_hit.t_out;
                            let fb_n = safe_normalize_or(pb - body_center, -dir);
                            let surf = fetch_baked_surface_payload(brick_idx, dda_hit.voxel_idx, fb_n);
                            return SecondaryHit(true, dda_hit.t_out, surf.mat_id, surf.normal);
                        }
                        t = dda_hit.t_out;
                        handled = true;
                        break;
                    } else if (cell_val == GPU_CELL_SOLID && !fast_gi) {
                        if (t >= b_l * 0.75) {
                            let hit_n = safe_normalize_or(p - body_center, -dir);
                            return SecondaryHit(true, t, 0u, hit_n);
                        }
                        t = t + max(b_l * 0.50, start_voxel * 2.0);
                        handled = true;
                        break;
                    }
                } else if (page_val == GPU_PAGE_SOLID && !fast_gi) {
                    if (t >= p_l * 0.60) {
                        let hit_n = safe_normalize_or(p - body_center, -dir);
                        return SecondaryHit(true, t, 0u, hit_n);
                    }
                    t = t + max(p_l * 0.25, start_voxel * 2.0);
                    handled = true;
                    break;
                }
            }
            k = next_populated_level(occ_lo, occ_hi, k + 1u);
        }

        if (!handled) {
            break;
        }
    }

    return SecondaryHit(false, max_t, 0u, vec3<f32>(0.0, 1.0, 0.0));
}

/// Pure-clipmap shadow ray toward dominant star (dual-level sparse DDA + inner-brick + baked opacity).
fn trace_shadow(
    origin: vec3<f32>,
    light_dir: vec3<f32>,
    star_dist: f32,
    self_kind: u32,
    self_idx: u32,
    base_eps: f32,
    hit_level: u32,
) -> f32 {
    // 1. Analytical eclipse check against other planets and moons
    for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
        if (self_kind == 1u && i == self_idx) {
            continue;
        }
        let b = planets[i];
        let hit = ray_sphere_intersect(b.rel_pos_radius.xyz - origin, b.rel_pos_radius.w, light_dir);
        if (hit.y > 0.0 && hit.x < star_dist) {
            return 0.03;
        }
    }
    for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
        if (self_kind == 2u && i == self_idx) {
            continue;
        }
        let b = moons[i];
        let hit = ray_sphere_intersect(b.rel_pos_radius.xyz - origin, b.rel_pos_radius.w, light_dir);
        if (hit.y > 0.0 && hit.x < star_dist) {
            return 0.03;
        }
    }

    // 1b. Analytical planetary ring shadow cast onto a ringed planet (works at ALL altitudes including orbit!)
    var ring_trans: f32 = 1.0;
    if (self_kind == 1u) {
        let self_b = planets[self_idx];
        if (self_b.ring_params.z > 0.01) {
            let r_axis = self_b.ring_axis_pad.xyz;
            let denom = dot(light_dir, r_axis);
            if (abs(denom) > 1e-4) {
                let t_ring = dot(self_b.rel_pos_radius.xyz - origin, r_axis) / denom;
                if (t_ring > 0.0 && t_ring < star_dist) {
                    let rp = origin + light_dir * t_ring;
                    let r_opac = eval_ring_opacity_only(self_b, rp);
                    ring_trans = 1.0 - r_opac * 0.84;
                }
            }
        }
    }

    // 2. Smooth fade-out of terrain self-shadows at orbital altitudes (no hard pop)
    let shadow_fade = 1.0 - smoothstep(140.0, 260.0, base_eps);
    if (shadow_fade <= 0.001) {
        return ring_trans;
    }

    let hit_s = select(base_eps, level_metas[hit_level].rel_origin_voxel.w, hit_level < CLIPMAP_LEVELS);
    var shade: f32 = 1.0;
    var t: f32 = max(max(base_eps * 6.0, hit_s * 2.2), 0.025);
    let max_t = min(star_dist, max(base_eps * 150.0, 1400.0));
    let occ_lo = frame.occupancy.x;
    let occ_hi = frame.occupancy.y;
    let palette_base = body_material_base(self_kind, self_idx);
    let use_rails = (frame.counts.w & 2048u) == 0u;
    let rail_info = build_rail_ray_info(light_dir);
    var translucent_hits: u32 = 0u;

    for (var step: u32 = 0u; step < 12u; step = step + 1u) {
        if (t > max_t || shade <= 0.045) {
            break;
        }
        let p = origin + light_dir * t;
        let sample_s = max(base_eps * 1.5, t * 0.065);
        let cheb = max(abs(p.x), max(abs(p.y), abs(p.z)));
        let min_s = max(sample_s, cheb * (1.0 / 3200.0));
        let desired_l = u32(clamp(floor(log2(max(min_s, 0.001) * 1000.0)), 0.0, 53.0));

        var handled = false;
        var k = next_populated_level(occ_lo, occ_hi, desired_l);
        while (k < CLIPMAP_LEVELS) {
            let lmeta = level_metas[k];
            let s_l = lmeta.rel_origin_voxel.w;
            let b_l = s_l * 8.0;
            let p_l = s_l * 64.0;
            let grid_span = p_l * 64.0;
            let rel = p - lmeta.rel_origin_voxel.xyz;
            if (all(rel >= vec3<f32>(0.0)) && all(rel < vec3<f32>(grid_span))) {
                let page_c = vec3<u32>(floor(rel / p_l));
                let tp = (page_c + lmeta.origin_mod.xyz) & vec3<u32>(63u);
                let page_val = page_grids[k * PAGE_SLOTS_PER_LEVEL + tp.z * 4096u + tp.y * 64u + tp.x];

                if (page_val == GPU_PAGE_EMPTY) {
                    var t_cur = t;
                    for (var dda: u32 = 0u; dda < 12u; dda = dda + 1u) {
                        let rel_c = (origin + light_dir * t_cur) - lmeta.rel_origin_voxel.xyz;
                        if (any(rel_c < vec3<f32>(0.0)) || any(rel_c >= vec3<f32>(grid_span))) {
                            break;
                        }
                        let pc = vec3<u32>(floor(rel_c / p_l));
                        let tpc = (pc + lmeta.origin_mod.xyz) & vec3<u32>(63u);
                        let p_slot = k * PAGE_SLOTS_PER_LEVEL + tpc.z * 4096u + tpc.y * 64u + tpc.x;
                        if (page_grids[p_slot] != GPU_PAGE_EMPTY) {
                            break;
                        }
                        let local_in_page = rel_c - vec3<f32>(pc) * p_l;
                        var jump_d: f32;
                        if (use_rails) {
                            let r1 = read_l1_rail(lmeta.origin_mod.w, tpc, rail_info.idx1);
                            let r2 = read_l1_rail(lmeta.origin_mod.w, tpc, rail_info.idx2);
                            let r3 = read_l1_rail(lmeta.origin_mod.w, tpc, rail_info.idx3);
                            jump_d = compute_3rail_jump(local_in_page, p_l, rail_info, r1, r2, r3);
                        } else {
                            jump_d = cell_exit_distance(local_in_page, light_dir, p_l);
                        }
                        t_cur = t_cur + max(jump_d + max(s_l * 0.20, 1e-4), base_eps * 3.0);
                        if (t_cur > max_t) {
                            break;
                        }
                    }
                    t = t_cur;
                    handled = true;
                    break;
                } else if (page_val >= GPU_PAGE_SUB_OFFSET) {
                    let sub_idx = page_val - GPU_PAGE_SUB_OFFSET;
                    let sub_base = sub_idx * SUB_PAGE_SLOTS;
                    let page_min = lmeta.rel_origin_voxel.xyz + vec3<f32>(page_c) * p_l;
                    let in_page = p - page_min;
                    let cell_c = min(vec3<u32>(floor(in_page / b_l)), vec3<u32>(7u));
                    let cell_idx = cell_c.z * 64u + cell_c.y * 8u + cell_c.x;
                    let cell_val = sub_pages[sub_base + cell_idx];

                    if (cell_val == GPU_CELL_EMPTY) {
                        var t_cur = t;
                        for (var dda: u32 = 0u; dda < 12u; dda = dda + 1u) {
                            let ip = (origin + light_dir * t_cur) - page_min;
                            if (any(ip < vec3<f32>(0.0)) || any(ip >= vec3<f32>(p_l))) {
                                break;
                            }
                            let cc = min(vec3<u32>(floor(ip / b_l)), vec3<u32>(7u));
                            let cidx = cc.z * 64u + cc.y * 8u + cc.x;
                            let c_slot = sub_base + cidx;
                            if (sub_pages[c_slot] != GPU_CELL_EMPTY) {
                                break;
                            }
                            let local_in_cell = ip - vec3<f32>(cc) * b_l;
                            var jump_d: f32;
                            if (use_rails) {
                                let r1 = read_l2_rail(sub_idx, cc, rail_info.idx1);
                                let r2 = read_l2_rail(sub_idx, cc, rail_info.idx2);
                                let r3 = read_l2_rail(sub_idx, cc, rail_info.idx3);
                                jump_d = compute_3rail_jump(local_in_cell, b_l, rail_info, r1, r2, r3);
                            } else {
                                jump_d = cell_exit_distance(local_in_cell, light_dir, b_l);
                            }
                            t_cur = t_cur + max(jump_d + max(s_l * 0.08, 1e-4), base_eps * 3.0);
                            if (t_cur > max_t) {
                                break;
                            }
                        }
                        t = t_cur;
                        handled = true;
                        break;
                    } else if (cell_val >= GPU_CELL_BRICK_OFFSET && cell_val < GPU_CELL_UNBAKED_FLAG) {
                        let brick_idx = cell_val - GPU_CELL_BRICK_OFFSET;
                        let cell_min = page_min + vec3<f32>(cell_c) * b_l;
                        // Coarse fallback levels cannot distinguish own terrain from occluders at t < 3.0 * s_l
                        let min_safe_t = s_l * 3.0;
                        let dda_hit = march_brick_bitmask(brick_idx, cell_min, b_l, s_l, origin, light_dir, t, max_t, min_safe_t);
                        if (dda_hit.hit) {
                            let surf = fetch_baked_surface_payload(brick_idx, dda_hit.voxel_idx, -light_dir);
                            let opac = materials[palette_base + surf.mat_id].rough_spec_opac_aniso.z;
                            if (opac >= 0.94) {
                                return mix(1.0, 0.04, shadow_fade) * ring_trans;
                            }
                            shade = max(0.04, shade * (1.0 - opac * 0.72));
                            translucent_hits = translucent_hits + 1u;
                            if (translucent_hits >= 2u || shade <= 0.045) {
                                return mix(1.0, shade, shadow_fade) * ring_trans;
                            }
                            t = dda_hit.t_out + max(s_l * 2.2, base_eps * 4.0);
                        } else {
                            if (dda_hit.near_mip_t < 1e20 && dda_hit.near_mip_t >= min_safe_t) {
                                shade = min(shade, clamp(8.0 * (s_l * 1.1) / max(dda_hit.near_mip_t, 0.01), 0.18, 1.0));
                            }
                            t = max(dda_hit.t_out, t + max(s_l * 0.75, base_eps * 3.0));
                        }
                        handled = true;
                        break;
                    } else if (cell_val == GPU_CELL_SOLID) {
                        if (t >= max(b_l * 0.80, s_l * 3.5)) {
                            return mix(1.0, 0.04, shadow_fade) * ring_trans;
                        }
                        t = t + max(b_l * 0.50, base_eps * 4.0);
                        handled = true;
                        break;
                    }
                } else if (page_val == GPU_PAGE_SOLID) {
                    if (t >= max(p_l * 0.65, s_l * 3.5)) {
                        return mix(1.0, 0.04, shadow_fade) * ring_trans;
                    }
                    t = t + max(p_l * 0.25, base_eps * 4.0);
                    handled = true;
                    break;
                }
            }
            k = next_populated_level(occ_lo, occ_hi, k + 1u);
        }

        if (!handled) {
            break;
        }
    }

    return mix(1.0, shade, shadow_fade) * ring_trans;
}

/// Pure bitmask occupancy probe at world point `p` (returns 1.0 if solid/occupied voxel, 0.35 if inside occupied 4x4x4 mip cell, 0.0 if empty).
fn sample_clipmap_occ(level: u32, p: vec3<f32>) -> f32 {
    if (level >= CLIPMAP_LEVELS) {
        return 0.0;
    }
    let lu = lookup_sparse_brick(level, p);
    if (lu.is_solid) {
        return 1.0;
    }
    if (!lu.found) {
        return 0.0;
    }
    let v = min(vec3<u32>(floor(lu.local_frac * 8.0)), vec3<u32>(7u));
    let bmeta = textureLoad(brick_meta_tex, vec2<i32>(brick_meta_coord(lu.brick_idx)), 0);
    let m_bit = (((v.z >> 1u) & 1u) << 4u) | ((v.y >> 1u) << 2u) | (v.x >> 1u);
    let m_word = select(bmeta.x, bmeta.y, v.z >= 4u);
    if (((m_word >> m_bit) & 1u) == 0u) {
        return 0.0;
    }
    let q = v.z >> 1u;
    let quad = textureLoad(brick_occ_tex, vec2<i32>(brick_occ_coord(lu.brick_idx, q)), 0);
    let w_z0 = select(quad.x, quad.y, v.y >= 4u);
    let w_z1 = select(quad.z, quad.w, v.y >= 4u);
    let v_word = select(w_z0, w_z1, (v.z & 1u) != 0u);
    let v_bit = ((v.y & 3u) << 3u) | v.x;
    if (((v_word >> v_bit) & 1u) != 0u) {
        return 1.0;
    }
    return 0.32;
}

/// 6-tap stratified hemisphere bitmask ambient occlusion (100% occupancy bitmask + 4x4x4 mip, zero SDF!).
fn compute_bitmask_ao(
    p: vec3<f32>,
    n: vec3<f32>,
    scale: f32,
    hit_level: u32,
) -> f32 {
    let ao_fade = 1.0 - smoothstep(110.0, 210.0, scale);
    if (ao_fade <= 0.001 || hit_level >= CLIPMAP_LEVELS) {
        return 1.0;
    }
    let ref_v = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let t1 = normalize(cross(n, ref_v));
    let t2 = cross(n, t1);

    let h1 = max(scale * 3.0, 0.012);
    let h2 = max(scale * 8.5, 0.045);
    let l2 = min(hit_level + 1u, CLIPMAP_LEVELS - 1u);

    // 3 close contact probes
    let o0 = sample_clipmap_occ(hit_level, p + n * h1);
    let o1 = sample_clipmap_occ(hit_level, p + normalize(n * 0.65 + t1 * 0.76) * h1);
    let o2 = sample_clipmap_occ(hit_level, p + normalize(n * 0.65 - t1 * 0.38 + t2 * 0.66) * h1);

    // 3 mid-range cavity probes (check hit_level first, fallback to l2 for wider reach)
    let p3 = p + normalize(n * 0.72 - t1 * 0.35 - t2 * 0.60) * h2;
    let p4 = p + normalize(n * 0.72 + t1 * 0.55 + t2 * 0.42) * h2;
    let p5 = p + normalize(n * 0.72 - t1 * 0.20 + t2 * 0.66) * h2;
    let o3 = max(sample_clipmap_occ(hit_level, p3), sample_clipmap_occ(l2, p3));
    let o4 = max(sample_clipmap_occ(hit_level, p4), sample_clipmap_occ(l2, p4));
    let o5 = max(sample_clipmap_occ(hit_level, p5), sample_clipmap_occ(l2, p5));

    let occ = (o0 + o1 + o2) * 0.21 + (o3 + o4 + o5) * 0.13;
    let ao_raw = clamp(1.0 - occ * 0.78, 0.20, 1.0);
    return mix(1.0, ao_raw, ao_fade);
}

/// Fast analytical sky radiance along a secondary reflection or GI ray when it escapes clipmaps.
fn eval_secondary_sky(dir: vec3<f32>, r_up: vec3<f32>, sun_dir: vec3<f32>, sun_rad: vec3<f32>, body: BodyGpu) -> vec3<f32> {
    let dens = clamp(body.atmo_col_dens.w, 0.0, 1.4);
    let day = smoothstep(-0.18, 0.35, dot(r_up, sun_dir));
    let elev = clamp(dot(dir, r_up), 0.0, 1.0);
    let horizon = pow(1.0 - elev, 2.5);
    let atmo_rgb = body.atmo_col_dens.rgb;
    let sky_base = mix(atmo_rgb * 0.52, mix(atmo_rgb, vec3<f32>(0.90, 0.94, 1.0), 0.35), horizon);
    let mu = max(dot(dir, sun_dir), 0.0);
    let sun_glow = sun_rad * (pow(mu, 18.0) * 0.25 + pow(mu, 96.0) * 0.90);
    return (sky_base * sun_rad * 0.42 + sun_glow) * (dens * day) + vec3<f32>(0.008, 0.011, 0.018);
}

/// Anisotropic GGX microfacet specular BRDF with Schlick Fresnel.
fn eval_aniso_ggx(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    t_dir: vec3<f32>,
    b_dir: vec3<f32>,
    roughness: f32,
    anisotropy: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    let ndotv = max(dot(n, v), 1e-4);
    if (ndotl <= 1e-4) {
        return vec3<f32>(0.0);
    }
    let h = normalize(l + v);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    let alpha = max(roughness * roughness, 0.003);
    let aspect_a = sqrt(max(1.0 - abs(anisotropy) * 0.88, 0.12));
    var ax = max(alpha / aspect_a, 0.003);
    var ay = max(alpha * aspect_a, 0.003);
    if (anisotropy < 0.0) {
        let tmp = ax;
        ax = ay;
        ay = tmp;
    }

    let tdoth = dot(t_dir, h);
    let bdoth = dot(b_dir, h);
    let denom = (tdoth * tdoth) / (ax * ax) + (bdoth * bdoth) / (ay * ay) + ndoth * ndoth;
    let d_term = 1.0 / (3.14159265 * ax * ay * max(denom * denom, 1e-6));

    // Fast Smith-GGX height-correlated visibility approximation
    let a2 = alpha * alpha;
    let vis_l = ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    let vis_v = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2);
    let vis = 0.5 / max(vis_l + vis_v, 1e-4);

    let f_schlick = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vdoth, 5.0);
    return f_schlick * (d_term * vis * ndotl);
}

/// Fast smooth 3D value noise in [0, 1] for orbital clouds, solar granulation, gas giants & Milky Way.
fn smooth_noise_3d(p: vec3<f32>, seed: u32) -> f32 {
    let fl = floor(p);
    let fr = p - fl;
    let u = fr * fr * (3.0 - 2.0 * fr);
    let ix = i32(fl.x);
    let iy = i32(fl.y);
    let iz = i32(fl.z);
    let n000 = hash3(ix, iy, iz, seed);
    let n100 = hash3(ix + 1, iy, iz, seed);
    let n010 = hash3(ix, iy + 1, iz, seed);
    let n110 = hash3(ix + 1, iy + 1, iz, seed);
    let n001 = hash3(ix, iy, iz + 1, seed);
    let n101 = hash3(ix + 1, iy, iz + 1, seed);
    let n011 = hash3(ix, iy + 1, iz + 1, seed);
    let n111 = hash3(ix + 1, iy + 1, iz + 1, seed);
    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

/// Evaluates planetary ring optical density in [0, 1] at camera-relative point `ring_p`.
fn eval_ring_opacity_only(b: BodyGpu, ring_p: vec3<f32>) -> f32 {
    let r_in = b.ring_params.x;
    let r_out = b.ring_params.y;
    let dens = b.ring_params.z;
    if (dens <= 0.01 || r_out <= r_in) {
        return 0.0;
    }
    let rel = ring_p - b.rel_pos_radius.xyz;
    let r = length(rel);
    if (r < r_in || r > r_out) {
        return 0.0;
    }
    let u = (r - r_in) / max(r_out - r_in, 1.0);
    // Inner C-ring gossamer fade, dense bright B-ring, Cassini division, ribbed A-ring + Encke gap
    let inner_fade = smoothstep(0.0, 0.14, u);
    let outer_fade = 1.0 - smoothstep(0.92, 1.0, u);
    let c_ring = mix(0.26, 1.0, smoothstep(0.10, 0.24, u));
    let cassini = 1.0 - 0.94 * smoothstep(0.545, 0.562, u) * (1.0 - smoothstep(0.618, 0.634, u));
    let encke = 1.0 - 0.85 * smoothstep(0.832, 0.840, u) * (1.0 - smoothstep(0.854, 0.862, u));
    let seed_off = f32(b.meta_u32.x & 255u) * 0.17;
    let r1 = 0.5 + 0.5 * sin(u * 46.0 + seed_off);
    let r2 = 0.5 + 0.5 * sin(u * 138.0 - seed_off * 1.9);
    let r3 = 0.5 + 0.5 * sin(u * 312.0 + seed_off * 3.1);
    let band_struct = 0.58 + 0.24 * r1 + 0.12 * r2 + 0.06 * r3;
    return clamp(dens * inner_fade * outer_fade * c_ring * cassini * encke * band_struct, 0.0, 0.94);
}

/// Evaluates shaded planetary ring radiance (rgb) and opacity (a) with Cassini gaps & planet eclipse shadow.
fn eval_ring_color_alpha(
    b: BodyGpu,
    ring_p: vec3<f32>,
    rd: vec3<f32>,
    sun_dir: vec3<f32>,
    sun_rad: vec3<f32>,
) -> vec4<f32> {
    let opac = eval_ring_opacity_only(b, ring_p);
    if (opac <= 0.004) {
        return vec4<f32>(0.0);
    }
    let rel = ring_p - b.rel_pos_radius.xyz;
    let r = length(rel);
    let u = clamp((r - b.ring_params.x) / max(b.ring_params.y - b.ring_params.x, 1.0), 0.0, 1.0);
    let warmth = clamp(b.dune_col_pad.w, 0.0, 1.0);
    let seed_off = f32(b.meta_u32.x & 255u) * 0.23;

    // Physically grounded icy/silicate ring band tints (pale water-ice B-ring, warmer dusty outer A-ring)
    let icy_col = vec3<f32>(0.76, 0.74, 0.71);
    let dusty_col = vec3<f32>(0.68, 0.56, 0.42);
    let c_tint = vec3<f32>(0.42, 0.40, 0.38);
    let band_var = 0.5 + 0.5 * sin(u * 62.0 + seed_off);
    var ring_albedo = mix(icy_col, dusty_col, warmth * (0.45 + 0.45 * band_var));
    ring_albedo = mix(c_tint, ring_albedo, smoothstep(0.08, 0.25, u));
    ring_albedo = ring_albedo * (0.86 + 0.22 * sin(u * 185.0 - seed_off));

    // Soft planet eclipse shadow across the ring plane
    let oc = ring_p - b.rel_pos_radius.xyz;
    let b_dot = dot(oc, sun_dir);
    var eclipse: f32 = 1.0;
    if (b_dot < 0.0) {
        let perp2 = max(dot(oc, oc) - b_dot * b_dot, 0.0);
        let d_axis = sqrt(perp2);
        let rad = b.rel_pos_radius.w;
        eclipse = smoothstep(rad * 0.985, rad * 1.018, d_axis);
    }

    // Ring phase function: strong ice back-scatter + delicate forward Mie glow when backlit
    let cos_phase = dot(rd, sun_dir);
    let fwd_scatter = pow(max(cos_phase, 0.0), 4.0) * 0.55;
    let back_scatter = 0.72 + 0.34 * max(-cos_phase, 0.0);
    let plane_lit = 0.55 + 0.45 * abs(dot(b.ring_axis_pad.xyz, sun_dir));
    let lit = ring_albedo * sun_rad * (eclipse * plane_lit * (back_scatter + fwd_scatter));
    // Subtle planet-shine bounce onto shadowed ring particles
    let planet_shine = ring_albedo * b.far_tint.rgb * (0.045 * (1.0 - eclipse * 0.6));
    return vec4<f32>(lit + planet_shine, opac);
}

/// Depth-ordered planetary ring intersection up to `t_max`. Returns premultiplied radiance (rgb) & opacity (a).
fn trace_ring_layer(rd: vec3<f32>, t_max: f32) -> vec4<f32> {
    var best_t = t_max;
    var best_idx: u32 = 0xFFFFFFFFu;
    var best_p = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
        let b = planets[i];
        if (b.ring_params.z <= 0.01) {
            continue;
        }
        let r_out = b.ring_params.y;
        if ((2.0 * r_out) / max(b.ridge_dist.w, 1.0) < 0.75 * frame.pixel_angle_res_time.x) {
            continue;
        }
        let axis = b.ring_axis_pad.xyz;
        let denom = dot(rd, axis);
        if (abs(denom) <= 1e-4) {
            continue;
        }
        let t_r = dot(b.rel_pos_radius.xyz, axis) / denom;
        if (t_r <= 0.05 || t_r >= best_t) {
            continue;
        }
        let rp = rd * t_r;
        let d2 = dot(rp - b.rel_pos_radius.xyz, rp - b.rel_pos_radius.xyz);
        if (d2 >= b.ring_params.x * b.ring_params.x && d2 <= r_out * r_out) {
            best_t = t_r;
            best_idx = i;
            best_p = rp;
        }
    }
    if (best_idx == 0xFFFFFFFFu) {
        return vec4<f32>(0.0);
    }
    var sun_dir = vec3<f32>(0.0, 1.0, 0.0);
    var sun_rad = vec3<f32>(1.6, 1.54, 1.42);
    if (frame.counts.x > 0u) {
        let s = stars[0];
        sun_dir = normalize(s.rel_pos_radius.xyz - best_p);
        sun_rad = s.color_lum.rgb * (s.color_lum.w * 1.75);
    }
    return eval_ring_color_alpha(planets[best_idx], best_p, rd, sun_dir, sun_rad);
}

/// Evaluates swirling planetary cloud cover in [0, 1] on unit-sphere direction `dir_u`.
fn eval_cloud_density(b: BodyGpu, dir_u: vec3<f32>, time_sec: f32) -> f32 {
    let cover = b.flora_col_pad.w;
    if (cover <= 0.02 || b.meta_u32.w == 5u) {
        return 0.0;
    }
    let drift = time_sec * 0.00018;
    let cd = cos(drift);
    let sd = sin(drift);
    let d_rot = vec3<f32>(dir_u.x * cd - dir_u.z * sd, dir_u.y, dir_u.x * sd + dir_u.z * cd);
    let s0 = b.meta_u32.x + 8191u;
    // Domain-warped cyclonic swirl + sheared trade winds
    let w1 = smooth_noise_3d(d_rot * 3.8 + vec3<f32>(1.7, -2.3, 0.9), s0) - 0.5;
    let w2 = smooth_noise_3d(d_rot * 3.8 + vec3<f32>(-1.4, 2.8, -1.9), s0 + 73u) - 0.5;
    let swirl = vec3<f32>(d_rot.x + w1 * 0.55, d_rot.y * 1.45 + w2 * 0.28, d_rot.z - w1 * 0.55);
    let c1 = smooth_noise_3d(swirl * 4.6, s0 + 199u);
    let c2 = smooth_noise_3d(swirl * 10.5 + vec3<f32>(w2, w1, -w2) * 1.1, s0 + 409u);
    let c3 = smooth_noise_3d(swirl * 24.0, s0 + 827u);
    let raw = c1 * 0.54 + c2 * 0.31 + c3 * 0.15;
    let lat_boost = 0.05 * cos(dir_u.y * 6.28318);
    let thresh = clamp(0.76 - cover * 0.52, 0.24, 0.74);
    return smoothstep(thresh, thresh + 0.28, raw + lat_boost);
}

/// Analytical Rayleigh + Mie atmosphere scattering + swirling orbital/sky cloud decks.
/// Evaluated ONCE per pixel after raymarching for any planet/moon with atmo_density > 0.
fn apply_atmosphere_body(
    base_col: vec3<f32>,
    rd: vec3<f32>,
    hit_t: f32,
    hit_surface: bool,
    b: BodyGpu,
) -> vec3<f32> {
    let dens = b.atmo_col_dens.w;
    let atmo_h = b.ice_col_pad.w;
    if (dens <= 0.01 || atmo_h <= 1.0) {
        return base_col;
    }
    let rad = b.rel_pos_radius.w;
    let r_atmo = rad + atmo_h;
    let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, r_atmo, rd);
    if (hit.y <= 0.0) {
        return base_col;
    }
    let t0 = max(0.0, hit.x);
    let t1 = select(hit.y, min(hit.y, hit_t), hit_surface);
    if (t1 <= t0) {
        return base_col;
    }

    // Dominant star direction & color for sunlit sky / sunset terminator / clouds
    var star_dir = vec3<f32>(0.0, 1.0, 0.0);
    var star_col = vec3<f32>(1.0, 0.96, 0.88);
    if (frame.counts.x > 0u) {
        let s = stars[0];
        let mid_p = rd * (0.5 * (t0 + t1));
        star_dir = normalize(s.rel_pos_radius.xyz - mid_p);
        star_col = s.color_lum.rgb * clamp(s.color_lum.w, 0.7, 1.8);
    }

    // Swirling planetary cloud deck (orbital weather systems from above + cumulus/cirrus wisps looking up from surface)
    var work_col = base_col;
    let cloud_cover = b.flora_col_pad.w;
    if (cloud_cover > 0.02 && b.meta_u32.w != 5u) {
        let cloud_alt = clamp(atmo_h * 0.16, 450.0, 14000.0);
        let r_cloud = rad + cloud_alt;
        let cam_shell = b.radial_up_shell.w;
        let c_hit = ray_sphere_intersect(b.rel_pos_radius.xyz, r_cloud, rd);
        let t_sec = frame.pixel_angle_res_time.z;
        if (cam_shell > cloud_alt * 1.15 && c_hit.x > 0.0 && (!hit_surface || c_hit.x < hit_t)) {
            // Viewed from space / high orbit looking down onto the cloud deck
            let cp = rd * c_hit.x;
            let c_up = normalize(cp - b.rel_pos_radius.xyz);
            let cdens = eval_cloud_density(b, c_up, t_sec);
            let alt_fade = smoothstep(cloud_alt * 1.15, cloud_alt * 2.6, cam_shell);
            let c_alpha = clamp(cdens * 0.88 * alt_fade, 0.0, 0.88);
            if (c_alpha > 0.005) {
                let c_ndotl = dot(c_up, star_dir);
                let c_day = smoothstep(-0.14, 0.34, c_ndotl);
                let c_sunset = exp(-abs(c_ndotl - 0.03) * 6.0);
                // 1-tap cloud-top self-shadowing toward sun for crisp 3D anvil relief
                let c_sh_d = eval_cloud_density(b, normalize(c_up + star_dir * 0.012), t_sec);
                let c_self = clamp(1.0 - max(c_sh_d - cdens, 0.0) * 1.35, 0.58, 1.0);
                let cloud_tint = mix(vec3<f32>(0.94, 0.96, 0.99), vec3<f32>(0.98, 0.64, 0.40), c_sunset * 0.65);
                let cloud_rad = cloud_tint * star_col * (1.28 * c_day * c_self)
                    + b.atmo_col_dens.rgb * (0.045 * dens * c_day + 0.008);
                work_col = mix(work_col, cloud_rad, c_alpha);
            }
        } else if (!hit_surface && cam_shell < cloud_alt * 0.88 && c_hit.y > 0.0) {
            // Viewed from ground/low flight looking up at the sky cloud canopy
            let elev = dot(rd, b.radial_up_shell.xyz);
            if (elev > 0.03) {
                let cp = rd * c_hit.y;
                let c_up = normalize(cp - b.rel_pos_radius.xyz);
                let cdens = eval_cloud_density(b, c_up, t_sec);
                let horizon_fade = smoothstep(0.03, 0.24, elev);
                let alt_fade = 1.0 - smoothstep(cloud_alt * 0.60, cloud_alt * 0.88, cam_shell);
                let c_alpha = clamp(cdens * 0.72 * horizon_fade * alt_fade, 0.0, 0.76);
                if (c_alpha > 0.005) {
                    let c_ndotl = dot(c_up, star_dir);
                    let c_day = smoothstep(-0.12, 0.32, c_ndotl);
                    let c_sunset = exp(-abs(c_ndotl - 0.04) * 5.2);
                    let sun_silver = pow(max(dot(rd, star_dir), 0.0), 8.0) * 0.45;
                    let base_cloud = mix(vec3<f32>(0.88, 0.91, 0.96), vec3<f32>(0.98, 0.56, 0.32), c_sunset * 0.72);
                    let underside_shade = mix(0.68, 1.0, 1.0 - cdens * 0.45);
                    let cloud_rad = base_cloud * star_col * ((0.95 * underside_shade + sun_silver) * c_day)
                        + b.atmo_col_dens.rgb * (0.08 * c_day);
                    work_col = mix(work_col, cloud_rad, c_alpha);
                }
            }
        }
    }

    let seg_len = t1 - t0;
    let h_scale = max(atmo_h * 0.24, 1.0);
    let dt = seg_len / 3.0;
    var optical: f32 = 0.0;
    var sun_acc: f32 = 0.0;
    var sunset_acc: f32 = 0.0;
    let cam_dist = b.ridge_dist.w;
    let use_prec = cam_dist < rad * 1.25 && t1 < rad * 0.25;

    for (var i: u32 = 0u; i < 3u; i = i + 1u) {
        let ts = t0 + (f32(i) + 0.5) * dt;
        let ps = rd * ts;
        var alt: f32;
        var up: vec3<f32>;
        if (use_prec) {
            alt = b.radial_up_shell.w + precise_sphere_delta(b, ps);
            up = b.radial_up_shell.xyz;
        } else {
            let v = ps - b.rel_pos_radius.xyz;
            let vl = max(length(v), 1.0);
            alt = vl - rad;
            up = v / vl;
        }
        let d_alt = exp(-max(alt, 0.0) / h_scale);
        let ndotl = dot(up, star_dir);
        let day = smoothstep(-0.22, 0.35, ndotl);
        let sunset = exp(-abs(ndotl - 0.04) * 5.5);
        optical = optical + d_alt;
        sun_acc = sun_acc + d_alt * day;
        sunset_acc = sunset_acc + d_alt * sunset;
    }

    // Scale optical depth smoothly relative to scale height so foreground stays crisp & distant hills fade into sky
    let norm_opt = (optical * dt / max(h_scale * 3.4, 1.0)) * dens;
    let sun_frac = sun_acc / max(optical, 1e-5);
    let sunset_frac = sunset_acc / max(optical, 1e-5);

    let mu = max(dot(rd, star_dir), 0.0);
    let mie = pow(mu, 10.0) * 0.48 + pow(mu, 48.0) * 0.80;
    let atmo_rgb = b.atmo_col_dens.rgb;
    let sunset_rgb = vec3<f32>(0.95, 0.44, 0.18);
    let sky_tint = mix(atmo_rgb, sunset_rgb, clamp(sunset_frac * 0.62, 0.0, 0.65));

    let scatter_amt = 1.0 - exp(-norm_opt * 0.95);
    let transmittance = exp(-norm_opt * select(0.55, 0.34, hit_surface));
    let inscatter = (sky_tint * (0.72 + 0.24 * mu) + star_col * mie * 0.42) * star_col * (sun_frac * scatter_amt);
    // Subtle night-side airglow so dark skies stay rich
    let night_glow = atmo_rgb * (0.015 * scatter_amt * (1.0 - sun_frac));
    return work_col * transmittance + inscatter + night_glow;
}

fn apply_scene_atmosphere(base_col: vec3<f32>, rd: vec3<f32>, hit_t: f32, hit_surface: bool) -> vec3<f32> {
    var col = base_col;
    // Apply atmosphere for the closest atmospheric planet/moon whose shell intersects this ray
    var best_dist: f32 = 1e30;
    var best_kind: u32 = 0u;
    var best_idx: u32 = 0u;
    for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
        let b = planets[i];
        if (b.atmo_col_dens.w <= 0.01) { continue; }
        let r_atmo = b.rel_pos_radius.w + b.ice_col_pad.w;
        if ((2.0 * r_atmo) / max(b.ridge_dist.w, 1.0) < 0.75 * frame.pixel_angle_res_time.x) { continue; }
        let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, r_atmo, rd);
        if (hit.y > 0.0 && hit.x < best_dist) {
            best_dist = max(0.0, hit.x);
            best_kind = 1u;
            best_idx = i;
        }
    }
    for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
        let b = moons[i];
        if (b.atmo_col_dens.w <= 0.01) { continue; }
        let r_atmo = b.rel_pos_radius.w + b.ice_col_pad.w;
        if ((2.0 * r_atmo) / max(b.ridge_dist.w, 1.0) < 0.75 * frame.pixel_angle_res_time.x) { continue; }
        let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, r_atmo, rd);
        if (hit.y > 0.0 && hit.x < best_dist) {
            best_dist = max(0.0, hit.x);
            best_kind = 2u;
            best_idx = i;
        }
    }
    if (best_kind == 1u) {
        col = apply_atmosphere_body(col, rd, hit_t, hit_surface, planets[best_idx]);
    } else if (best_kind == 2u) {
        col = apply_atmosphere_body(col, rd, hit_t, hit_surface, moons[best_idx]);
    }
    return col;
}

/// Realistic deep-space backdrop: inclined Milky Way star-cloud + dark dust rift + multi-spectral pinpoint stars.
fn deep_space_backdrop(rd: vec3<f32>) -> vec3<f32> {
    var col = vec3<f32>(0.0010, 0.0014, 0.0024);

    // 1. Inclined galactic plane Milky Way band with dark interstellar dust lane & faint nebulae
    let gal_n = normalize(vec3<f32>(0.34, 0.76, -0.55));
    let gal_lat = abs(dot(rd, gal_n));
    let mw_band = exp(-gal_lat * gal_lat * 18.0);
    if (mw_band > 0.01) {
        let m1 = smooth_noise_3d(rd * 3.4 + vec3<f32>(2.1, -1.3, 0.7), 1103u);
        let m2 = smooth_noise_3d(rd * 8.2 - vec3<f32>(0.8, 3.1, -2.4), 2207u);
        let dust_rift = smoothstep(0.36, 0.70, smooth_noise_3d(rd * 6.5 + vec3<f32>(m1 * 0.6), 3313u))
            * exp(-gal_lat * gal_lat * 85.0);
        let core_dir = normalize(vec3<f32>(-0.78, 0.42, 0.46));
        let core_boost = 0.55 + 1.15 * pow(max(dot(rd, core_dir), 0.0), 3.0);
        let mw_lum = mw_band * (0.28 + 0.72 * m1) * (0.55 + 0.45 * m2) * core_boost * (1.0 - dust_rift * 0.78);
        let mw_tint = mix(vec3<f32>(0.32, 0.40, 0.56), vec3<f32>(0.58, 0.46, 0.34), clamp(core_boost - 0.55, 0.0, 1.0));
        col = col + mw_tint * (mw_lum * 0.042);
    }

    // 2. Bright foreground stars (spectral colors: O/B blue-white, A/F white, G yellow, K/M amber)
    let scaled1 = rd * 240.0;
    let cell1 = floor(scaled1);
    let local1 = scaled1 - cell1;
    let h1 = hash3(i32(cell1.x), i32(cell1.y), i32(cell1.z), 4242u);
    if (h1 > 0.990) {
        let jx = hash3(i32(cell1.x), i32(cell1.y), i32(cell1.z), 9137u);
        let jy = hash3(i32(cell1.x), i32(cell1.y), i32(cell1.z), 6211u);
        let jz = hash3(i32(cell1.x), i32(cell1.y), i32(cell1.z), 3571u);
        let center = vec3<f32>(0.22 + 0.56 * jx, 0.22 + 0.56 * jy, 0.22 + 0.56 * jz);
        let dist2 = dot(local1 - center, local1 - center);
        let spot = exp(-dist2 * 44.0);
        let b = (h1 - 0.990) / 0.010;
        let spec_t = jx;
        let tint = select(
            mix(vec3<f32>(0.74, 0.85, 1.0), vec3<f32>(1.0, 0.98, 0.94), spec_t * 2.0),
            mix(vec3<f32>(1.0, 0.96, 0.84), vec3<f32>(1.0, 0.74, 0.50), (spec_t - 0.5) * 2.0),
            spec_t > 0.5,
        );
        col = col + tint * (b * b * spot * 0.58);
    }

    // 3. Faint Milky Way dense star dust layer
    let scaled2 = rd * 520.0;
    let cell2 = floor(scaled2);
    let local2 = scaled2 - cell2;
    let h2 = hash3(i32(cell2.x), i32(cell2.y), i32(cell2.z), 7727u);
    let thresh2 = 0.988 - mw_band * 0.018;
    if (h2 > thresh2) {
        let jx2 = hash3(i32(cell2.x), i32(cell2.y), i32(cell2.z), 5119u);
        let jy2 = hash3(i32(cell2.x), i32(cell2.y), i32(cell2.z), 2903u);
        let jz2 = hash3(i32(cell2.x), i32(cell2.y), i32(cell2.z), 1601u);
        let c2 = vec3<f32>(0.25 + 0.5 * jx2, 0.25 + 0.5 * jy2, 0.25 + 0.5 * jz2);
        let d2 = dot(local2 - c2, local2 - c2);
        let b2 = (h2 - thresh2) / max(1.0 - thresh2, 0.001);
        col = col + vec3<f32>(0.84, 0.88, 0.96) * (b2 * exp(-d2 * 52.0) * (0.14 + 0.16 * mw_band));
    }

    return col;
}

/// Quarter-resolution conservative cone-marching depth pre-pass (1/16th pixel count, R32Float).
/// Outputs a mathematically safe starting distance `t_safe` (or `1e20` for verified clear sky across all bodies).
@fragment
fn fs_prepass(in: VsOut) -> @location(0) f32 {
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let tan_half_fov = frame.cam_right_tan_half_fov.w;
    let aspect = frame.cam_up_aspect.w;
    let rd = normalize(
        frame.cam_fwd_player_scale.xyz
        + frame.cam_right_tan_half_fov.xyz * (ndc.x * aspect * tan_half_fov)
        + frame.cam_up_aspect.xyz * (ndc.y * tan_half_fov)
    );

    let pixel_angle = frame.pixel_angle_res_time.x;
    // 2x2 bilinear-footprint lookup in Pass 1 guarantees every full-res pixel is <= 2.83 px from a prepass center
    let cone_slope = pixel_angle * 2.85;
    let occ_lo = frame.occupancy.x;
    let occ_hi = frame.occupancy.y;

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
            // Only pad bounding sphere by cone radius from camera OUTSIDE the shell (zero +27km bloat on surface!)
            let dist_outside = max(0.0, b.ridge_dist.w - base_r);
            let cone_pad = dist_outside * cone_slope * 1.25;
            let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, base_r + cone_pad, rd);
            if (hit.y > 0.0) {
                let t0 = max(0.0, hit.x);
                if (t0 < t_enter) {
                    // Distant sub-cone body: clamp best_safe_t to just before it instead of nuking to 0.0!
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
        let max_h = select(moons[best_idx].cam_frac_1m.w, planets[best_idx].cam_frac_1m.w, best_kind == 1u);
        let max_shell = max_h * 1.05 + 16.0;
        let t_limit = min(t_exit, best_safe_t);
        let use_rails = (frame.counts.w & 2048u) == 0u;
        let rail_info = build_rail_ray_info(rd);
        var t = t_enter;
        var t_prev = t_enter;
        var cost: u32 = 0u;
        var body_hit = false;
        var escaped = false;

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

            // Match Pass-1 clipmap level selection so prepass hits the exact baked sub-pages & bricks!
            let target_voxel = max(0.001, t * pixel_angle * 0.875);
            let cheb = max(abs(p.x), max(abs(p.y), abs(p.z)));
            let min_s = max(target_voxel, cheb * (1.0 / 2900.0));
            let min_l = u32(clamp(floor(log2(min_s * 1000.0)), 0.0, 53.0));

            var k = next_populated_level(occ_lo, occ_hi, min_l);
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

                    if (page_val == GPU_PAGE_EMPTY) {
                        var t_cur = t;
                        var t_cur_prev = t_prev;
                        for (var dda: u32 = 0u; dda < 16u; dda = dda + 1u) {
                            let rel_c = rd * t_cur - lmeta.rel_origin_voxel.xyz;
                            if (any(rel_c < vec3<f32>(0.0)) || any(rel_c >= vec3<f32>(grid_span))) {
                                break;
                            }
                            let pc = vec3<u32>(floor(rel_c / p_l));
                            let tpc = (pc + lmeta.origin_mod.xyz) & vec3<u32>(63u);
                            let p_slot = k * PAGE_SLOTS_PER_LEVEL + tpc.z * 4096u + tpc.y * 64u + tpc.x;
                            if (page_grids[p_slot] != GPU_PAGE_EMPTY) {
                                break;
                            }
                            let local_in_page = rel_c - vec3<f32>(pc) * p_l;
                            var jump_d: f32;
                            if (use_rails) {
                                let raw_r1 = read_l1_rail(lmeta.origin_mod.w, tpc, rail_info.idx1);
                                let raw_r2 = read_l1_rail(lmeta.origin_mod.w, tpc, rail_info.idx2);
                                let raw_r3 = read_l1_rail(lmeta.origin_mod.w, tpc, rail_info.idx3);
                                let trim = select(0u, 1u, (t_cur * cone_slope) > p_l * 0.45);
                                let r1 = select(0u, raw_r1 - trim, raw_r1 > trim);
                                let r2 = select(0u, raw_r2 - trim, raw_r2 > trim);
                                let r3 = select(0u, raw_r3 - trim, raw_r3 > trim);
                                jump_d = compute_3rail_jump(local_in_page, p_l, rail_info, r1, r2, r3);
                            } else {
                                jump_d = cell_exit_distance(local_in_page, rd, p_l);
                            }
                            t_cur_prev = t_cur;
                            t_cur = t_cur + jump_d + max(s_l * 0.20, 1e-4);
                            cost = cost + 1u;
                            if (t_cur > t_limit || cost >= 420u) {
                                break;
                            }
                        }
                        t_prev = t_cur_prev;
                        t = t_cur;
                        handled = true;
                        break;
                    } else if (page_val == GPU_PAGE_SOLID) {
                        // Back off to last verified-empty t_prev (never subtract giant p_l * 0.75!)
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
                                    jump_d = cell_exit_distance(local_in_cell, rd, b_l);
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
                if (in_any_clipmap) {
                    // Inside active clipmaps but unbaked surface cell: stop conservatively so Pass 1 emits demand
                    best_safe_t = min(best_safe_t, max(0.0, min(t_prev, t) - max(r_cone * 1.5, target_voxel * 2.0)));
                    body_hit = true;
                    break;
                } else {
                    let sph_pair = eval_target_sph_pair(best_kind, best_idx, p);
                    let d_sph = sph_pair.x;
                    if (d_sph > max_shell + r_cone * 1.2 && dot(rd, p - body_center) > 0.0) {
                        escaped = true;
                        break;
                    }
                    if (d_sph > max_shell + r_cone * 1.1) {
                        cost = cost + 1u;
                        t = t + max((d_sph - (max_shell + r_cone)) * 0.92, max(target_voxel, 0.05));
                    } else {
                        cost = cost + 5u;
                        let d = eval_target_body_at_sph(best_kind, best_idx, p, sph_pair, max(target_voxel, r_cone * 0.25));
                        if (d <= r_cone * 1.25 + target_voxel * 1.2) {
                            best_safe_t = min(
                                best_safe_t,
                                max(0.0, t - max(-d, 0.0) * 1.3 - max(r_cone * 1.6, target_voxel * 2.0)),
                            );
                            body_hit = true;
                            break;
                        }
                        t = t + max((d - r_cone * 0.85) * 0.78, max(target_voxel, r_cone * 0.25));
                    }
                }
            }
        }
        // If loop hit the iteration cap without exiting cleanly, stop conservatively before current t
        if (!body_hit && !escaped) {
            best_safe_t = min(best_safe_t, max(0.0, t - max(t * cone_slope * 1.6, 0.25)));
        }
    }

    return best_safe_t;
}

struct MarchBodyResult {
    hit_surface: bool,
    deferred: bool,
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
    hit_voxel_idx: u32,
};

// --- 26-Direction Cone-Safe 3-Rail Empty-Space Skipping Helpers ---

const L1_RAIL_SLOTS_RM: u32 = 24u;
const L1_WORDS_PER_SLOT_RM: u32 = 32768u;
const MAX_SUB_PAGES_RM: u32 = 32768u;
const L2_WORDS_PER_SUB_RM: u32 = 64u;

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

/// Computes the exact maximum safe leap distance between the 3 bracketing cone-safe rails (v1, v2, v3).
/// Degenerates identically to standard 1-cell DDA when r1 = r2 = r3 = 0.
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

    // Rail 1 (1D axis strip): stay within current b & c slab while leaping r1 cells along dominant axis a
    let j1 = min(da + r1f * sa, min(db, dc));
    // Rail 2 (2D plane square): stay within current c slab while leaping r2 cells across (a, b) plane
    let db2 = select(1e20, db + r2f * sb, db < 1e18);
    let j2 = min(min(da + r2f * sa, db2), dc);
    // Rail 3 (3D octant cube): leap r3 cells freely across all 3 octant axes (a, b, c)
    let db3 = select(1e20, db + r3f * sb, db < 1e18);
    let dc3 = select(1e20, dc + r3f * sc, dc < 1e18);
    let j3 = min(da + r3f * sa, min(db3, dc3));

    return max(j1, max(j2, j3));
}

fn march_body_segment(
    rd: vec3<f32>,
    pixel_angle: f32,
    occ_lo: u32,
    occ_hi: u32,
    best_kind: u32,
    best_idx: u32,
    t_enter: f32,
    t_limit: f32,
    t_init: f32,
    t_pre_init: f32,
    cost_init: u32,
    step_cost_cap: u32,
    hard_cost_cap: u32,
    allow_defer: bool,
    min_d_init: f32,
    min_eps_init: f32,
    min_t_init: f32,
    min_brick_init: u32,
    min_level_init: u32,
    min_lfrac_init: vec3<f32>,
    record_stats: bool,
) -> MarchBodyResult {
    let body_center = select(moons[best_idx].rel_pos_radius.xyz, planets[best_idx].rel_pos_radius.xyz, best_kind == 1u);
    let body_radius = select(moons[best_idx].rel_pos_radius.w, planets[best_idx].rel_pos_radius.w, best_kind == 1u);
    let max_h = select(moons[best_idx].cam_frac_1m.w, planets[best_idx].cam_frac_1m.w, best_kind == 1u);
    let max_shell = max_h * 1.05 + 16.0;
    let use_rails = (frame.counts.w & 2048u) == 0u;
    let rail_info = build_rail_ray_info(rd);

    var t = t_init;
    var t_pre = t_pre_init;
    var cost = cost_init;
    var hit_surface = false;
    var deferred = false;
    var timed_out = false;
    var t_hit: f32 = 1e30;
    var hit_brick_idx: u32 = 0xFFFFFFFFu;
    var hit_level: u32 = CLIPMAP_LEVELS;
    var hit_voxel_idx: u32 = 0u;

    var min_d = min_d_init;
    var min_eps = min_eps_init;
    var min_t = min_t_init;
    var min_brick_idx = min_brick_init;
    var min_level = min_level_init;
    var min_local_frac = min_lfrac_init;

    var prev_t: f32 = t_init;
    var prev_d: f32 = 1e30;
    var prev_was_analytic = false;
    var air_clearance: f32 = 0.0;
    var demands_emitted: u32 = 0u;
    let can_pre_restart = (cost_init == 0u) && (t_pre > t_enter);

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

    for (var iter: u32 = 0u; iter < 300u; iter = iter + 1u) {
        if (t > t_limit) {
            break;
        }
        if (cost >= step_cost_cap) {
            c_cap_exits = c_cap_exits + 1u;
            if (allow_defer && cost < hard_cost_cap) {
                deferred = true;
            } else {
                timed_out = true;
            }
            break;
        }
        c_outer = c_outer + 1u;
        let p = rd * t;

        // Exact True <= 1 px/sample LOD formula (Spec v0.3 §2.4): step_7(L) = 8/7 * s(L) <= t * pixel_angle
        let target_voxel = max(0.001, t * pixel_angle * 0.875);
        let cheb = max(abs(p.x), max(abs(p.y), abs(p.z)));
        let min_s = max(target_voxel, cheb * (1.0 / 2900.0));
        let min_l = u32(clamp(floor(log2(min_s * 1000.0)), 0.0, 53.0));
        let eps = max(0.0005, target_voxel * 0.55);

        // Walk populated 2-level sparse clipmap levels (64^3 macro-pages -> 8^3 brick sub-pages).
        // Emit demand ONLY for the finest unready level at this step so 100% of atlas budget goes to <=1 px/sample.
        var k = next_populated_level(occ_lo, occ_hi, min_l);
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

                if (page_val == GPU_PAGE_EMPTY) {
                    // L1 Macro-Page 3-Rail Leap: jumps up to 64 macro-pages in a single step through verified empty space!
                    var t_cur = t;
                    for (var dda: u32 = 0u; dda < 16u; dda = dda + 1u) {
                        let rel_c = rd * t_cur - lmeta.rel_origin_voxel.xyz;
                        if (any(rel_c < vec3<f32>(0.0)) || any(rel_c >= vec3<f32>(grid_span))) {
                            break;
                        }
                        let pc = vec3<u32>(floor(rel_c / p_l));
                        let tpc = (pc + lmeta.origin_mod.xyz) & vec3<u32>(63u);
                        let p_slot = k * PAGE_SLOTS_PER_LEVEL + tpc.z * 4096u + tpc.y * 64u + tpc.x;
                        if (page_grids[p_slot] != GPU_PAGE_EMPTY) {
                            break;
                        }
                        let local_in_page = rel_c - vec3<f32>(pc) * p_l;
                        var jump_d: f32;
                        if (use_rails) {
                            let r1 = read_l1_rail(lmeta.origin_mod.w, tpc, rail_info.idx1);
                            let r2 = read_l1_rail(lmeta.origin_mod.w, tpc, rail_info.idx2);
                            let r3 = read_l1_rail(lmeta.origin_mod.w, tpc, rail_info.idx3);
                            jump_d = compute_3rail_jump(local_in_page, p_l, rail_info, r1, r2, r3);
                        } else {
                            jump_d = cell_exit_distance(local_in_page, rd, p_l);
                        }
                        c_l1_empty = c_l1_empty + 1u;
                        t_cur = t_cur + jump_d + max(s_l * 0.20, 1e-4);
                        cost = cost + 1u;
                        if (t_cur > t_limit || cost >= step_cost_cap) {
                            break;
                        }
                    }
                    t = t_cur;
                    prev_was_analytic = false;
                    air_clearance = 0.0;
                    handled_by_clipmap = true;
                    break;
                } else if (page_val == GPU_PAGE_SURFACE_UNALLOC) {
                    if (!demanded_this_step && demands_emitted < 6u) {
                        emit_page_demand(k, tp);
                        demanded_this_step = true;
                        demands_emitted = demands_emitted + 1u;
                    }
                    // Promote seamlessly to coarser baked level k+1
                } else if (page_val == GPU_PAGE_SOLID) {
                    if (iter == 0u && can_pre_restart && t_pre > t_enter) {
                        t_pre = t_enter;
                        t = t_enter;
                        c_pre_restart = c_pre_restart + 1u;
                        prev_was_analytic = false;
                        air_clearance = 0.0;
                        handled_by_clipmap = true;
                        break;
                    }
                    if (!saw_solid) {
                        saw_solid = true;
                        solid_level = k;
                    }
                } else if (page_val >= GPU_PAGE_SUB_OFFSET) {
                    // Unified L2 Sub-Page Inner Loop: traverse adjacent empty & baked bricks inside this 8^3
                    // macro-page without bouncing back to L1 page_grids, log2(), or eval_target_sph_pair!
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
                        // If ray moved far enough that a coarser level is now <= 1 px/sample, exit cleanly to promote LOD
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
                                jump_d = cell_exit_distance(local_in_cell, rd, b_l);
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
                            if (iter == 0u && sp_step == 0u && can_pre_restart && t_pre > t_enter) {
                                t_pre = t_enter;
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
                            let dda_hit = march_brick_bitmask(brick_idx, cell_min, b_l, s_l, vec3<f32>(0.0), rd, t_sp, t_limit, 0.0);
                            cost = cost + dda_hit.steps * 2u;
                            c_brick_samples = c_brick_samples + dda_hit.steps;
                            if (dda_hit.hit) {
                                if (iter == 0u && sp_step == 0u && dda_hit.started_inside && can_pre_restart && t_pre > t_enter) {
                                    t_pre = t_enter;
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
                        prev_was_analytic = false;
                        air_clearance = 0.0;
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

        // Brick-Only World Access (Spec v0.3 §2.6): analytical SDF runs ONLY outside active clipmaps!
        if (!handled_by_clipmap) {
            if (in_any_clipmap) {
                if (saw_solid) {
                    hit_surface = true;
                    t_hit = t;
                    hit_brick_idx = 0xFFFFFFFFu;
                    hit_level = solid_level;
                    hit_voxel_idx = 0u;
                    break;
                }
                // Transient 1-frame streaming gap inside active clipmaps: leap quickly (ZERO analytical SDF!)
                cost = cost + 4u;
                t = t + max(target_voxel * 12.0, 0.25);
            } else {
                c_analytic = c_analytic + 1u;
                let sph_pair = eval_target_sph_pair(best_kind, best_idx, p);
                let d_sph = sph_pair.x;
                let r_dot = dot(rd, p - body_center);
                if (d_sph > max_shell && r_dot > 0.0) {
                    break;
                }
                if (d_sph > max_h * 1.03 + 16.0) {
                    cost = cost + 1u;
                    t = t + max((d_sph - (max_h * 1.02 + 15.0)) * 0.95, eps);
                    prev_was_analytic = false;
                    air_clearance = max(d_sph - (max_h * 1.02 + 15.0), 0.0);
                } else {
                    let eval_voxel = max(target_voxel, select(0.0, air_clearance * 0.08, air_clearance > 4.0));
                    var d: f32;
                    if (cost >= 260u) {
                        cost = cost + 3u;
                        d = eval_target_terrain_only(best_kind, best_idx, p, eval_voxel);
                    } else {
                        cost = cost + 6u;
                        d = eval_target_body_at_sph(best_kind, best_idx, p, sph_pair, eval_voxel);
                    }
                if (iter == 0u && can_pre_restart && t_pre > t_enter && d < 0.0) {
                    t_pre = t_enter;
                    t = t_enter;
                    prev_was_analytic = false;
                    air_clearance = 0.0;
                    continue;
                }
                if (d < eps) {
                    var th = max(0.0, t + min(d, 0.0) * 0.55);
                    if (d < -eps * 0.5 && prev_was_analytic && prev_d > 0.0 && t > prev_t) {
                        var ta = prev_t;
                        var da = prev_d;
                        var tb = t;
                        var db = d;
                        th = mix(ta, tb, 0.5);
                        for (var bs: u32 = 0u; bs < 4u; bs = bs + 1u) {
                            let frac = clamp(da / max(da - db, 1e-6), 0.15, 0.85);
                            let tm = mix(ta, tb, frac);
                            let dm = eval_target_body(best_kind, best_idx, rd * tm, max(0.001, tm * pixel_angle * 0.875));
                            th = tm;
                            if (abs(dm) <= eps * 0.5) {
                                break;
                            }
                            if (dm >= 0.0) {
                                ta = tm;
                                da = dm;
                            } else {
                                tb = tm;
                                db = dm;
                            }
                        }
                    }
                    hit_surface = true;
                    t_hit = th;
                    break;
                }
                if (r_dot > 0.0 && d > max_h * 0.055 + 20.0) {
                    let r_len = max(body_radius + d_sph, 1.0);
                    if (r_dot > 0.22 * r_len || (d > max_h * 0.075 + 30.0 && r_dot > 0.14 * r_len)) {
                        break;
                    }
                }
                if (d < min_d) {
                    min_d = d;
                    min_eps = eps;
                    min_t = t;
                    min_brick_idx = 0xFFFFFFFFu;
                    min_level = CLIPMAP_LEVELS;
                }
                let relax = select(select(0.66, 0.78, d > eps * 8.0), 0.90, cost >= 260u || (d > 16.0 && prev_d > 16.0));
                let min_step = eps * select(0.65, 1.45, cost >= 260u);
                prev_t = t;
                prev_d = d;
                prev_was_analytic = true;
                air_clearance = max(d, 0.0);
                t = t + max(d * relax, min_step);
                }
            }
        }
        if (iter == 299u && t <= t_limit) {
            timed_out = true;
        }
    }

    // Grazing silhouette recovery ONLY on genuine budget timeout inside t_limit (never on clean sky misses!)
    if (!hit_surface && !deferred && timed_out && t <= t_limit && min_d < min_eps * 1.15) {
        hit_surface = true;
        t_hit = min_t;
        hit_brick_idx = min_brick_idx;
        hit_level = min_level;
        hit_voxel_idx = 0u;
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

    return MarchBodyResult(
        hit_surface,
        deferred,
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
        hit_voxel_idx,
    );
}

fn shade_ray_result(
    rd: vec3<f32>,
    pixel_angle: f32,
    ablation: u32,
    hit_surface: bool,
    t_hit: f32,
    hit_brick_idx: u32,
    hit_level: u32,
    hit_voxel_idx: u32,
    target_kind: u32,
    target_idx: u32,
    nearest_star_t: f32,
    hit_star_idx: u32,
) -> vec4<f32> {
    // 3. Emissive Star Hit (closer than any planet/moon hit) — convective granulation, sunspots & limb darkening
    if (hit_star_idx != 0xFFFFFFFFu && (!hit_surface || nearest_star_t < t_hit)) {
        let s = stars[hit_star_idx];
        let hit_p = rd * nearest_star_t;
        let n = normalize(hit_p - s.rel_pos_radius.xyz);
        let ndotv = max(dot(n, -rd), 0.0);
        let t_sec = frame.pixel_angle_res_time.z;
        let g1 = smooth_noise_3d(n * 18.0 + vec3<f32>(t_sec * 0.03, 0.0, -t_sec * 0.02), 6007u + hit_star_idx * 97u);
        let g2 = smooth_noise_3d(n * 52.0 - vec3<f32>(0.0, t_sec * 0.05, t_sec * 0.03), 7109u + hit_star_idx * 97u);
        let gran = 0.86 + 0.26 * (g1 * 0.62 + g2 * 0.38);
        // Active sunspot belt at mid-latitudes with dark umbra and bright faculae halo
        let spot_lat = exp(-pow(abs(n.y) - 0.26, 2.0) * 32.0);
        let spot_n = smooth_noise_3d(n * 9.5 + vec3<f32>(t_sec * 0.004, 0.0, 0.0), 8219u + hit_star_idx * 97u);
        let umbra = smoothstep(0.76, 0.85, spot_n * spot_lat + (1.0 - spot_lat) * 0.35);
        let faculae = smoothstep(0.68, 0.77, spot_n * spot_lat + (1.0 - spot_lat) * 0.35) * (1.0 - umbra);
        let limb = 0.34 + 0.66 * pow(ndotv, 0.58);
        let limb_tint = mix(vec3<f32>(1.0, 0.58, 0.26), vec3<f32>(1.0, 1.0, 1.0), pow(ndotv, 0.40));
        let surface_mod = gran * (1.0 - umbra * 0.72) + faculae * 0.22;
        var hdr_col = s.color_lum.rgb * limb_tint * (s.color_lum.w * 4.4 * limb * surface_mod);
        // Composite any foreground planetary rings passing in front of the star
        let ring_fg = trace_ring_layer(rd, nearest_star_t);
        if (ring_fg.a > 0.004) {
            hdr_col = hdr_col * (1.0 - ring_fg.a) + ring_fg.rgb * ring_fg.a;
        }
        return vec4<f32>(hdr_col, 1.0);
    }

    // 4. Shaded Planet / Moon Surface Hit
    if (hit_surface) {
        let hit_p = rd * t_hit;
        let hit_voxel = max(0.001, t_hit * pixel_angle);
        var body: BodyGpu;
        if (target_kind == 1u) {
            body = planets[target_idx];
        } else {
            body = moons[target_idx];
        }
        let r_up = body_radial_up(body, hit_p);

        // 4a. 100% Prebaked Normal + Material ID from compact GPU surface_payload slab pool for ALL clipmap hits!
        // Zero SDF evaluations or finite-difference normal taps in Shade for clipmap geometry.
        // Falls back to analytical SDF normal/material ONLY for Pass 2b far-orbit hits outside populated clipmaps.
        var normal = r_up;
        var pbr = MaterialPbr(
            vec4<f32>(0.25, 0.42, 0.22, 0.0),
            vec4<f32>(0.85, 0.10, 1.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 0.0),
        );
        var hit_mat_id: u32 = 255u;
        if (hit_brick_idx < ATLAS_MAX_BRICKS) {
            let baked = fetch_baked_surface_payload(hit_brick_idx, hit_voxel_idx, r_up);
            if ((ablation & 16u) == 0u) {
                normal = baked.normal;
            }
            if ((ablation & 8u) == 0u) {
                hit_mat_id = baked.mat_id;
                pbr = materials[body_material_base(target_kind, target_idx) + hit_mat_id];
            }
        } else {
            if ((ablation & 16u) == 0u) {
                normal = estimate_normal_analytic(target_kind, target_idx, hit_p, hit_voxel);
            }
            if ((ablation & 8u) == 0u) {
                pbr = material_from_surface_mat(evaluate_body_material(body, hit_p, normal, hit_voxel, t_hit));
            }
        }

        let far_blend = smoothstep(body.rel_pos_radius.w * 3.0, body.rel_pos_radius.w * 20.0, t_hit);
        var albedo = mix(pbr.base_color_metallic.rgb, body.far_tint.rgb, far_blend);
        var metallic = pbr.base_color_metallic.w * (1.0 - far_blend);
        var roughness = pbr.rough_spec_opac_aniso.x;
        let specular = pbr.rough_spec_opac_aniso.y;
        let anisotropy = pbr.rough_spec_opac_aniso.w;
        var emissive_rad = pbr.emissive_col_str.rgb * pbr.emissive_col_str.w;
        let sss_col = pbr.sss_col_str.rgb;
        let sss_str = pbr.sss_col_str.w * (1.0 - far_blend);
        let tangent_mode = pbr.tangent_water_flags.x;
        let is_water = pbr.tangent_water_flags.y;
        let foliage_sheen = pbr.tangent_water_flags.z;
        let detail_gain = pbr.tangent_water_flags.w;

        var shade_n = normal;
        let base_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(r_up.y) > 0.9);
        let r_tang = normalize(cross(r_up, base_ref));
        let r_bitang = cross(r_up, r_tang);
        let slope = clamp(1.0 - dot(normal, r_up), 0.0, 1.0);
        let arch = body.meta_u32.w;
        let t_sec = frame.pixel_angle_res_time.z;
        let near_surface = body.ridge_dist.w < 1.5e9;
        let dir_u = normalize(hit_p - body.rel_pos_radius.xyz);

        // 4a-ii. Photorealistic Micro-Surface Detail & Normal Perturbation (zero extra SDF rays!)
        if ((ablation & 8u) == 0u && far_blend < 0.85) {
            let det_fade = (1.0 - far_blend) * clamp(detail_gain + select(0.0, 0.55, hit_mat_id == 255u), 0.15, 1.15);
            if (is_water > 0.5 || hit_mat_id == 1u || hit_mat_id == 2u || hit_mat_id == 38u || hit_mat_id == 39u) {
                // Multi-octave animated ocean swells + capillary cross-waves + lacy coastal surf foam
                if (near_surface && hit_voxel < 320.0) {
                    let wp = body.cam_frac_1m.xyz + hit_p;
                    let w_scale = clamp(0.042 / max(hit_voxel * 0.05, 1.0), 0.005, 0.045);
                    let w1x = sin(wp.x * 0.34 + t_sec * 0.95 + wp.z * 0.21);
                    let w1z = cos(wp.z * 0.41 - t_sec * 0.78 + wp.x * 0.17);
                    let w2x = sin(wp.x * 1.45 - t_sec * 1.65 - wp.z * 0.92);
                    let w2z = cos(wp.z * 1.62 + t_sec * 1.42 + wp.x * 0.85);
                    let wx = w1x * 0.65 + w2x * 0.35;
                    let wz = w1z * 0.65 + w2z * 0.35;
                    shade_n = normalize(normal + (r_tang * wx + r_bitang * wz) * w_scale);
                    if (hit_mat_id == 38u) {
                        // Lacy shoreline breaking foam
                        let fn0 = value_noise_pow2_lt1(body.cam_cell_1m.xyz, wp, 4i, 4.0, body.meta_u32.x + 1901u);
                        let lace = smoothstep(0.32, 0.72, fn0 + 0.18 * w1x);
                        albedo = mix(body.ocean_col_arch.rgb * 1.35 + vec3<f32>(0.06, 0.12, 0.12), albedo, lace);
                        roughness = mix(0.18, 0.68, lace);
                    } else if (hit_mat_id == 39u) {
                        // Turquoise coral lagoon reef mottling
                        let cn = value_noise_pow2_ge1(body.cam_cell_1m.xyz, wp, 3u, 0.125, body.meta_u32.x + 1933u);
                        albedo = mix(albedo * 0.78, albedo * 1.24 + vec3<f32>(0.02, 0.04, 0.02), cn);
                    }
                }
            } else if (arch == 5u || hit_mat_id == 23u || hit_mat_id == 24u || hit_mat_id == 28u || hit_mat_id == 29u || hit_mat_id == 49u || hit_mat_id == 50u) {
                // Gas Giant sheared jet-stream zonal filaments & turbulent Cassini-style eddy swirls
                let lat = dir_u.y;
                let s_g = body.meta_u32.x + 4409u;
                let warp = smooth_noise_3d(vec3<f32>(dir_u.x * 5.0, lat * 16.0, dir_u.z * 5.0), s_g) - 0.5;
                let jet1 = smooth_noise_3d(vec3<f32>(dir_u.x * 9.0 + warp * 1.8, lat * 42.0 + warp * 0.9, dir_u.z * 9.0), s_g + 53u);
                let jet2 = smooth_noise_3d(vec3<f32>(dir_u.x * 22.0, lat * 96.0 + warp * 2.2, dir_u.z * 22.0), s_g + 137u);
                let band_mix = clamp(jet1 * 0.65 + jet2 * 0.35, 0.0, 1.0);
                albedo = albedo * (0.82 + 0.36 * band_mix);
                if (hit_mat_id == 49u) {
                    // Anticyclonic storm vortex concentric spiral tint
                    albedo = mix(albedo * 0.76, albedo * 1.22 + vec3<f32>(0.05, 0.01, 0.0), jet2);
                }
                roughness = clamp(roughness + (band_mix - 0.5) * 0.10, 0.45, 0.92);
            } else if (near_surface) {
                let mp = body.cam_frac_1m.xyz + hit_p;
                let s_m = body.meta_u32.x;
                let m_macro = value_noise_pow2_ge1(body.cam_cell_1m.xyz, mp, 4u, 0.0625, s_m + 3001u);
                let m_mid = value_noise_pow2_ge1(body.cam_cell_1m.xyz, mp, 1u, 0.5, s_m + 3109u);
                let m_fine = value_noise_pow2_lt1(body.cam_cell_1m.xyz, mp, 8i, 8.0, s_m + 3217u);
                let fine_w = smoothstep(1.2, 0.02, hit_voxel);
                let mid_w = smoothstep(28.0, 0.25, hit_voxel);

                if (hit_mat_id == 14u || hit_mat_id == 16u || hit_mat_id == 31u || hit_mat_id == 33u) {
                    // Porous 3D leafy cluster dapple + interior crown darkening + crisp leaf-facet normal breakup
                    let leaf_macro = value_noise_pow2_ge1(body.cam_cell_1m.xyz, mp, 1u, 0.5, s_m + 3307u);
                    let leaf_clump = value_noise_pow2_lt1(body.cam_cell_1m.xyz, mp, 4i, 4.0, s_m + 3343u);
                    let leaf_micro = value_noise_pow2_lt1(body.cam_cell_1m.xyz, mp, 16i, 16.0, s_m + 3389u);
                    let canopy_ao = mix(0.46, 1.18, clamp(0.42 * leaf_macro + 0.38 * leaf_clump + 0.20 * leaf_micro, 0.0, 1.0));
                    let tip_warmth = smoothstep(0.58, 0.92, leaf_clump) * max(dot(normal, r_up), 0.0);
                    let warm_tip = select(vec3<f32>(0.16, 0.20, 0.05), vec3<f32>(0.07, 0.14, 0.08), hit_mat_id == 31u);
                    albedo = mix(albedo * canopy_ao, warm_tip, tip_warmth * 0.34);
                    roughness = clamp(roughness + (0.5 - leaf_clump) * 0.18, 0.52, 0.94);
                    if (hit_voxel < 0.85) {
                        let ln_w = smoothstep(0.85, 0.02, hit_voxel);
                        let nx = value_noise_pow2_lt1(body.cam_cell_1m.xyz, mp + r_tang * 0.06, 8i, 8.0, s_m + 3389u) - m_fine;
                        let nz = value_noise_pow2_lt1(body.cam_cell_1m.xyz, mp + r_bitang * 0.06, 8i, 8.0, s_m + 3389u) - m_fine;
                        shade_n = normalize(normal + (r_tang * nx + r_bitang * nz) * (0.42 * ln_w));
                    }
                } else if (hit_mat_id == 12u || hit_mat_id == 13u || hit_mat_id == 30u || hit_mat_id == 32u || hit_mat_id == 35u) {
                    // Furrowed tree bark + horizontal birch/acacia lenticels (32) + upward-facing lichen & moss
                    let wp_b = vec3<f32>(body.cam_cell_1m.xyz & vec3<i32>(255)) + mp;
                    let h_coord = dot(wp_b, r_up);
                    let horiz_ang = dot(wp_b, r_tang) * 14.0 + dot(wp_b, r_bitang) * 14.0;
                    let furrow_wave = 0.5 + 0.5 * sin(horiz_ang + m_mid * 4.5 + m_fine * 2.2);
                    let bark_ridge = smoothstep(0.18, 0.82, furrow_wave * 0.65 + m_fine * 0.35);
                    if (hit_mat_id == 32u) {
                        // Pale acacia / birch bark with subtle dark horizontal lenticel dashes
                        let lent = smoothstep(0.68, 0.86, sin(h_coord * 12.56637 + m_mid * 4.0) * 0.5 + 0.5) * smoothstep(0.45, 0.75, m_fine);
                        albedo = mix(albedo * (0.84 + 0.24 * bark_ridge), albedo * 0.38, lent * 0.55);
                    } else {
                        albedo = albedo * (0.58 + 0.56 * bark_ridge) * (0.86 + 0.28 * m_mid);
                    }
                    // Lush moss on upward-facing bark & especially fallen nurse logs (35)
                    let moss_bias = select(0.28, 0.72, hit_mat_id == 35u);
                    let moss_mask = smoothstep(0.35, 0.82, dot(normal, r_up)) * smoothstep(0.38, 0.75, m_mid + moss_bias * 0.35);
                    albedo = mix(albedo, vec3<f32>(0.09, 0.17, 0.06), moss_mask * moss_bias);
                    if (hit_voxel < 0.65) {
                        let bw = smoothstep(0.65, 0.015, hit_voxel);
                        let f_grad = cos(horiz_ang + m_mid * 4.5 + m_fine * 2.2);
                        let nx = value_noise_pow2_lt1(body.cam_cell_1m.xyz, mp + r_tang * 0.04, 8i, 8.0, s_m + 3511u) - m_fine;
                        let nz = value_noise_pow2_lt1(body.cam_cell_1m.xyz, mp + r_bitang * 0.04, 8i, 8.0, s_m + 3511u) - m_fine;
                        shade_n = normalize(normal + (r_tang * (nx + f_grad * 0.28) + r_bitang * (nz + f_grad * 0.28)) * (0.34 * bw));
                    }
                } else if (hit_mat_id == 40u || hit_mat_id == 41u || hit_mat_id == 42u) {
                    // Stratified Navajo red sandstone canyons, ochre badland shale & varnished desert pavement
                    let elev_approx = body.radial_up_shell.w + precise_sphere_delta(body, hit_p);
                    let strata_y = elev_approx * 0.14 + m_macro * 1.45;
                    let s1 = 0.5 + 0.5 * sin(strata_y * 6.28318);
                    let s2 = 0.5 + 0.5 * sin(strata_y * 19.5 + m_mid * 1.8);
                    let strata = clamp(s1 * 0.65 + s2 * 0.35, 0.0, 1.0);
                    let cream_band = vec3<f32>(0.48, 0.35, 0.22);
                    let rust_band = vec3<f32>(0.34, 0.11, 0.055);
                    let band_col = mix(rust_band, cream_band, strata);
                    let strata_str = select(0.42, 0.68, hit_mat_id == 40u || hit_mat_id == 41u);
                    albedo = mix(albedo, band_col, strata_str * (0.45 + 0.55 * slope));
                    albedo = albedo * (0.82 + 0.34 * m_mid * mid_w + 0.16 * (m_fine - 0.5) * fine_w);
                    if (hit_voxel < 2.5) {
                        let rw = smoothstep(2.5, 0.03, hit_voxel);
                        let strata_n = cos(strata_y * 6.28318) * 0.22 * slope;
                        shade_n = normalize(normal + r_up * (strata_n * rw) + (r_tang * (m_fine - 0.5) + r_bitang * (m_mid - 0.5)) * (0.16 * rw));
                    }
                } else if (hit_mat_id == 5u || hit_mat_id == 37u) {
                    // Wind-blown sand ripples + close-range quartz grain micro-sparkle (+ dark wet mirror sheen on 37)
                    let wp_s = vec3<f32>(body.cam_cell_1m.xyz & vec3<i32>(255)) + mp;
                    let wind_coord = dot(wp_s, r_tang) * 4.5 + dot(wp_s, r_bitang) * 1.5 + m_macro * 3.2;
                    let rip = sin(wind_coord * 6.28318);
                    let rip_grad = cos(wind_coord * 6.28318);
                    let rip_w = smoothstep(0.65, 0.015, hit_voxel) * (1.0 - smoothstep(0.35, 0.72, slope));
                    albedo = albedo * (0.90 + 0.18 * m_macro + 0.07 * rip * rip_w);
                    shade_n = normalize(normal + (r_tang * 0.94 + r_bitang * 0.32) * (rip_grad * 0.16 * rip_w));
                    if (hit_voxel < 0.06) {
                        // Quartz sand grain micro-sparkle at ant/macro scale
                        let gr = value_noise_pow2_lt1(body.cam_cell_1m.xyz, mp, 64i, 64.0, s_m + 3701u);
                        let glint = smoothstep(0.86, 0.98, gr) * smoothstep(0.06, 0.004, hit_voxel);
                        albedo = albedo * (0.86 + 0.28 * gr);
                        roughness = mix(roughness, 0.18, glint * 0.65);
                    }
                } else if (hit_mat_id == 6u || hit_mat_id == 7u || hit_mat_id == 8u || hit_mat_id == 21u || hit_mat_id == 44u) {
                    // Natural mottled meadow / forest humus / tundra + steep-slope stratified bedrock breakout!
                    let mottle = m_macro * 0.55 + m_mid * 0.30 + m_fine * 0.15;
                    let dry_patch = vec3<f32>(0.18, 0.15, 0.08);
                    let rich_soil = vec3<f32>(0.08, 0.06, 0.04);
                    albedo = mix(albedo * 0.72, albedo * 1.22, mottle);
                    albedo = mix(albedo, dry_patch, smoothstep(0.66, 0.92, m_macro) * 0.32);
                    albedo = mix(albedo, rich_soil, smoothstep(0.70, 0.94, m_mid) * 0.24 * mid_w);
                    // Exposed weathered bedrock on steep hillsides (> 32 deg) kills flat green cliff paint!
                    let cliff_break = smoothstep(0.28, 0.58, slope + (m_macro - 0.5) * 0.16);
                    if (cliff_break > 0.01) {
                        let rock_col = body.ridge_dist.rgb * (0.78 + 0.42 * m_mid);
                        albedo = mix(albedo, rock_col, cliff_break);
                        roughness = mix(roughness, 0.90, cliff_break);
                    }
                    if (hit_voxel < 0.20) {
                        let micro_fade = smoothstep(0.20, 0.008, hit_voxel) * (1.0 - cliff_break);
                        let n0 = value_noise_pow2_lt1(body.cam_cell_1m.xyz, mp, 32i, 32.0, s_m + 907u);
                        let nx = value_noise_pow2_lt1(body.cam_cell_1m.xyz, mp + r_tang * 0.014, 32i, 32.0, s_m + 907u) - n0;
                        let nz = value_noise_pow2_lt1(body.cam_cell_1m.xyz, mp + r_bitang * 0.014, 32i, 32.0, s_m + 907u) - n0;
                        shade_n = normalize(normal + (r_tang * nx + r_bitang * nz) * (0.22 * micro_fade));
                    }
                } else if (hit_mat_id == 3u || hit_mat_id == 25u || hit_mat_id == 43u) {
                    // Snow sastrugi wind drifts & crystal micro-glint (3, 25); deep sapphire glacial ice (43)
                    let drift_n = value_noise_pow2_ge1(body.cam_cell_1m.xyz, mp, 2u, 0.25, s_m + 3821u);
                    if (hit_mat_id == 43u) {
                        let ice_crack = smoothstep(0.60, 0.92, m_mid);
                        albedo = mix(albedo * 0.75, vec3<f32>(0.24, 0.52, 0.72), ice_crack * 0.55);
                        roughness = mix(0.14, 0.34, m_fine);
                    } else {
                        albedo = mix(albedo * vec3<f32>(0.88, 0.93, 1.0), albedo * 1.06, drift_n);
                        if (hit_voxel < 0.25) {
                            let sp = value_noise_pow2_lt1(body.cam_cell_1m.xyz, mp, 32i, 32.0, s_m + 3853u);
                            let glint = smoothstep(0.88, 0.99, sp) * smoothstep(0.25, 0.01, hit_voxel);
                            roughness = mix(roughness, 0.10, glint * 0.75);
                        }
                    }
                    let sw = smoothstep(8.0, 0.05, hit_voxel);
                    shade_n = normalize(normal + (r_tang * (drift_n - 0.5) + r_bitang * (m_mid - 0.5)) * (0.14 * sw));
                } else if (hit_mat_id == 22u || hit_mat_id == 45u || hit_mat_id == 46u) {
                    // Active volcanic magma fissures (22), ropy pahoehoe basalt (45) & sulfur crusts (46)
                    if (hit_mat_id == 22u && body.peak_pad.w > 0.45) {
                        // Cooled dark basaltic crust plates floating over bright molten lava fissures
                        let crack_f = abs(value_noise_pow2_ge1(body.cam_cell_1m.xyz, mp, 2u, 0.25, s_m + 3911u) - 0.5) * 2.0;
                        let molten = 1.0 - smoothstep(0.08, 0.42, crack_f + 0.12 * sin(t_sec * 1.4 + m_macro * 6.0));
                        let crust_col = vec3<f32>(0.045, 0.042, 0.044) * (0.75 + 0.5 * m_mid);
                        albedo = mix(crust_col, albedo, molten);
                        emissive_rad = mix(vec3<f32>(0.0), emissive_rad * (0.85 + 0.35 * m_fine), molten);
                        roughness = mix(0.84, 0.28, molten);
                    } else if (hit_mat_id == 45u) {
                        let rope = sin(m_macro * 14.0 + m_mid * 6.5);
                        albedo = albedo * (0.74 + 0.44 * (0.5 + 0.5 * rope));
                        let rw = smoothstep(2.0, 0.02, hit_voxel);
                        shade_n = normalize(normal + (r_tang * rope + r_bitang * (m_fine - 0.5)) * (0.20 * rw));
                    } else {
                        albedo = albedo * (0.76 + 0.48 * m_mid);
                    }
                } else if (hit_mat_id == 11u && body.ocean_params.z < 0.50) {
                    // Dry salt-flat polygonal evaporite crust cracks
                    let wp_p = vec3<f32>(body.cam_cell_1m.xyz & vec3<i32>(255)) + mp;
                    let p1 = abs(fract(dot(wp_p, r_tang) * 0.5 + m_mid * 0.35) - 0.5);
                    let p2 = abs(fract(dot(wp_p, r_bitang) * 0.5 - m_mid * 0.35) - 0.5);
                    let crack = 1.0 - smoothstep(0.015, 0.055, min(p1, p2));
                    let cw = smoothstep(3.0, 0.04, hit_voxel);
                    albedo = mix(albedo * (0.90 + 0.16 * m_macro), albedo * 0.56, crack * 0.65 * cw);
                } else {
                    // General rock, cliffs, boulders, lunar maria/ejecta, cacti, mushrooms: crisp mineral grain + bedding
                    let grain = (m_macro * 0.45 + m_mid * 0.35 + m_fine * 0.20) - 0.5;
                    albedo = albedo * (1.0 + grain * 0.42 * det_fade);
                    // Subtle upward-facing dust/moss/snow dusting on rocky ledges (9, 10, 15, 51)
                    if ((hit_mat_id == 9u || hit_mat_id == 10u || hit_mat_id == 15u || hit_mat_id == 51u) && body.biome_params.y > 0.18) {
                        let ledge = smoothstep(0.65, 0.94, dot(normal, r_up)) * smoothstep(0.45, 0.80, m_macro);
                        albedo = mix(albedo, body.flora_col_pad.rgb * 0.85, ledge * 0.36);
                    }
                    if (hit_voxel < 2.0) {
                        let gw = smoothstep(2.0, 0.02, hit_voxel) * det_fade;
                        shade_n = normalize(normal + (r_tang * (m_fine - 0.5) + r_bitang * (m_mid - 0.5)) * (0.20 * gw));
                    }
                }
            }
        }

        // Procedural anisotropic tangent frame (vertical bark, wave flow, or contour/latitudinal grain)
        var aniso_t: vec3<f32>;
        if (tangent_mode > 0.5 && tangent_mode < 1.5) {
            // Mode 1: vertical radial axis projected onto surface (tree bark grain)
            aniso_t = safe_normalize_or(r_up - shade_n * dot(r_up, shade_n), r_tang);
        } else {
            // Modes 0/2/3: horizontal contour / wave / latitudinal tangent projected onto surface
            aniso_t = safe_normalize_or(r_tang - shade_n * dot(r_tang, shade_n), r_bitang);
        }
        let aniso_b = safe_normalize_or(cross(shade_n, aniso_t), r_bitang);

        // 4b. Direct PBR Star Lighting (Anisotropic GGX + Metallic-Roughness + Subsurface Scattering + Clipmap & Cloud Shadows)
        let view_dir = -rd;
        let ndotv = max(dot(shade_n, view_dir), 0.0);
        let fresnel_v = pow(1.0 - ndotv, 4.0);
        let terr_fresnel = pow(1.0 - max(dot(r_up, view_dir), 0.0), 3.0);
        let f0 = mix(vec3<f32>(0.08 * specular), albedo, metallic);

        var direct = vec3<f32>(0.0);
        let star_count = min(frame.counts.x, 2u);
        var main_sun_dir = vec3<f32>(0.0, 1.0, 0.0);
        var main_sun_rad = vec3<f32>(1.6, 1.54, 1.42);

        for (var si: u32 = 0u; si < star_count; si = si + 1u) {
            let s = stars[si];
            let to_star = s.rel_pos_radius.xyz - hit_p;
            let star_dist = max(length(to_star), 1.0);
            let light_dir = to_star / star_dist;
            let sun_radiance = s.color_lum.rgb * (s.color_lum.w * 1.75);
            if (si == 0u) {
                main_sun_dir = light_dir;
                main_sun_rad = sun_radiance;
            }
            let raw_ndotl = dot(shade_n, light_dir);
            let ndotl = max(raw_ndotl, 0.0);

            let sun_peak = max(s.color_lum.r, max(s.color_lum.g, s.color_lum.b)) * s.color_lum.w * ndotl;
            var shadow: f32 = 1.0;
            if ((ablation & 4u) == 0u && ndotl > 0.02 && sun_peak > 0.015) {
                let hit_s = select(hit_voxel, level_metas[hit_level].rel_origin_voxel.w, hit_level < CLIPMAP_LEVELS);
                shadow = trace_shadow(
                    hit_p + normal * max(max(hit_voxel * 6.0, hit_s * 2.4), 0.012),
                    light_dir,
                    star_dist,
                    target_kind,
                    target_idx,
                    hit_voxel,
                    hit_level,
                );
                // Soft drifting planetary cloud shadow on sunlit surfaces (1 cheap noise tap!)
                if (si == 0u && body.flora_col_pad.w > 0.04 && arch != 5u && body.atmo_col_dens.w > 0.02) {
                    let cloud_alt = clamp(body.ice_col_pad.w * 0.16, 450.0, 14000.0);
                    let sun_elev = max(dot(r_up, light_dir), 0.18);
                    let proj_p = hit_p + light_dir * (cloud_alt / sun_elev);
                    let c_sh = eval_cloud_density(body, normalize(proj_p - body.rel_pos_radius.xyz), t_sec);
                    shadow = shadow * (1.0 - c_sh * 0.48);
                }
            }

            // Energy-conserving diffuse + anisotropic GGX specular
            let diff_col = albedo * (1.0 - metallic);
            let spec_col = eval_aniso_ggx(shade_n, view_dir, light_dir, aniso_t, aniso_b, roughness, anisotropy, f0);
            let diff_term = diff_col * ndotl;

            // Subsurface scattering (wrap diffuse + view-dependent backlit sun transmission; zero extra back-face shadow rays)
            var sss_term = vec3<f32>(0.0);
            if (sss_str > 0.01) {
                let sss_sh = select(0.24, shadow, ndotl > 0.02);
                let wrap_l = max(0.0, (raw_ndotl + 0.45) / 1.45) - ndotl;
                let back_l = normalize(light_dir + shade_n * 0.45);
                let back_trans = pow(max(dot(view_dir, -back_l), 0.0), 3.0) * (0.28 + 0.72 * sss_sh);
                sss_term = sss_col * (sss_str * (max(wrap_l, 0.0) * 0.42 * sss_sh + back_trans * 0.38));
            }

            // Soft grazing backlit velvet sheen on matte/grassy hills & foliage
            let hill_sheen = albedo * (0.18 * foliage_sheen * terr_fresnel * max(dot(r_up, light_dir), 0.0));
            direct = direct + sun_radiance * ((diff_term + spec_col + hill_sheen) * shadow + sss_term);
        }

        // 4c. Pure-Bitmask Ambient Occlusion (crisp grounding on all non-water surfaces)
        var ao: f32 = 1.0;
        if ((ablation & 2u) == 0u && is_water < 0.5) {
            ao = compute_bitmask_ao(hit_p, normal, hit_voxel, hit_level);
        }

        // 4d. Clipmap-Accelerated Specular Reflections (uses same clipmap + empty DDA + bricks + baked mat_id)
        var refl_contrib = vec3<f32>(0.0);
        if ((ablation & 512u) == 0u && hit_voxel < 140.0 && (is_water > 0.25 || metallic > 0.15 || roughness < 0.48)) {
            let refl_raw = reflect(rd, shade_n);
            let refl_dir = normalize(refl_raw + shade_n * max(0.0, 0.04 - dot(refl_raw, shade_n)));
            let r_start = max(hit_voxel * 4.5, 0.02);
            let r_hit = trace_clipmap_secondary(
                hit_p + normal * r_start,
                refl_dir,
                r_start,
                max(hit_voxel * 200.0, 500.0),
                max(hit_voxel * 1.8, 0.025),
                max(roughness * 0.18, 0.03),
                10u,
                target_kind,
                target_idx,
                false,
            );
            var env_rad: vec3<f32>;
            if (r_hit.hit) {
                let r_mat = materials[body_material_base(target_kind, target_idx) + r_hit.mat_id];
                let r_ndotl = max(dot(r_hit.normal, main_sun_dir), 0.0);
                let r_amb = body.atmo_col_dens.rgb * (0.06 * clamp(body.atmo_col_dens.w, 0.0, 1.2)) + vec3<f32>(0.03);
                env_rad = r_mat.base_color_metallic.rgb * (main_sun_rad * (r_ndotl * 0.85) + r_amb)
                    + r_mat.emissive_col_str.rgb * r_mat.emissive_col_str.w;
            } else {
                env_rad = eval_secondary_sky(refl_dir, r_up, main_sun_dir, main_sun_rad, body);
            }
            let smooth_k = clamp(1.0 - roughness * roughness, 0.04, 1.0);
            let f_env = f0 + (max(vec3<f32>(smooth_k), f0) - f0) * fresnel_v;
            refl_contrib = env_rad * f_env * (smooth_k * select(0.55, 0.92, is_water > 0.5 || metallic > 0.35));
        }

        // 4e. Clipmap-Accelerated 1-Bounce Global Illumination (fast coarse clipmap bounce + baked mat_id)
        let day_sky = smoothstep(-0.14, 0.35, dot(r_up, main_sun_dir));
        let hemi = 0.40 + 0.60 * max(dot(shade_n, r_up), 0.0);
        var sky_vis: f32 = 1.0;
        var gi_bounce = vec3<f32>(0.0);
        if ((ablation & 1024u) == 0u && is_water < 0.5 && hit_voxel < 100.0 && hit_brick_idx < ATLAS_MAX_BRICKS) {
            var gi_dir = normalize(shade_n * 0.72 + main_sun_dir * 0.28);
            if (dot(gi_dir, shade_n) < 0.25) {
                gi_dir = shade_n;
            }
            let g_start = max(hit_voxel * 8.0, 0.08);
            let g_hit = trace_clipmap_secondary(
                hit_p + normal * max(hit_voxel * 6.0, 0.06),
                gi_dir,
                g_start,
                max(hit_voxel * 75.0, 120.0),
                max(hit_voxel * 5.0, 0.12),
                0.24,
                5u,
                target_kind,
                target_idx,
                true,
            );
            if (g_hit.hit && g_hit.t > g_start * 1.15) {
                let g_mat = materials[body_material_base(target_kind, target_idx) + g_hit.mat_id];
                let g_ndotl = max(dot(g_hit.normal, main_sun_dir), 0.0);
                let g_att = 1.0 / (1.0 + (g_hit.t * g_hit.t) / max(hit_voxel * hit_voxel * 1400.0, 80.0));
                let bounce_src = g_mat.base_color_metallic.rgb * (main_sun_rad * (g_ndotl * 0.45 + 0.04))
                    + g_mat.emissive_col_str.rgb * (g_mat.emissive_col_str.w * 0.85);
                gi_bounce = albedo * (1.0 - metallic) * bounce_src * (0.48 * g_att * ao);
                sky_vis = mix(1.0, 0.42, g_att);
            }
        }

        let sky_fill = body.atmo_col_dens.rgb * (0.055 * clamp(body.atmo_col_dens.w, 0.0, 1.2) * day_sky * hemi * sky_vis);
        let ambient = albedo * (1.0 - metallic) * (vec3<f32>(0.026, 0.030, 0.038) + sky_fill) * ao;
        var lit_col = direct + ambient + gi_bounce + refl_contrib + emissive_rad;
        if ((ablation & 1u) == 0u) {
            lit_col = apply_atmosphere_body(lit_col, rd, t_hit, true, body);
        }
        // Composite any foreground planetary rings passing in front of this surface hit
        let ring_fg = trace_ring_layer(rd, t_hit);
        if (ring_fg.a > 0.004) {
            lit_col = lit_col * (1.0 - ring_fg.a) + ring_fg.rgb * ring_fg.a;
        }
        return vec4<f32>(lit_col, 1.0);
    }

    // 5. Deep space backdrop + atmospheric sky dome / orbital limb glow + planetary rings + solar corona
    var sky = deep_space_backdrop(rd);
    for (var si: u32 = 0u; si < frame.counts.x; si = si + 1u) {
        let s = stars[si];
        let dist = max(length(s.rel_pos_radius.xyz), 1.0);
        let dir = s.rel_pos_radius.xyz / dist;
        let ang_r = s.rel_pos_radius.w / dist;
        if (ang_r * 2.0 >= 0.75 * pixel_angle) {
            let cos_a = dot(rd, dir);
            if (cos_a > 0.0) {
                let ang = 2.0 * sqrt(max(0.0, 0.5 * (1.0 - min(cos_a, 1.0))));
                let ratio = ang / max(ang_r, 1e-6);
                let corona = exp(-max(0.0, ratio - 1.0) * 3.2) * 0.65 + exp(-max(0.0, ratio - 1.0) * 0.45) * 0.08;
                sky = sky + s.color_lum.rgb * (s.color_lum.w * corona);
            }
        }
    }
    let ring_sky = trace_ring_layer(rd, 1e30);
    if (ring_sky.a > 0.004) {
        sky = sky * (1.0 - ring_sky.a) + ring_sky.rgb * ring_sky.a;
    }
    if ((ablation & 1u) == 0u) {
        sky = apply_scene_atmosphere(sky, rd, 1e30, false);
    }

    return vec4<f32>(sky, 1.0);
}

fn pick_nearest_body(
    rd: vec3<f32>,
    pixel_angle: f32,
    nearest_star_t: f32,
    skip_planets: u32,
    skip_moons: u32,
) -> vec4<f32> {
    // Returns vec4(best_kind_f32, best_idx_f32, t_enter, t_exit)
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

var<workgroup> wg_tail_cnt: atomic<u32>;
var<workgroup> wg_base_slot: u32;

/// Pass 1 (Wavefront Primary Traversal): ZERO shading code -> low register count & high SM occupancy!
/// Finishes fast rays directly to gbuf and compacts unfinished grazing tail rays contiguously per 8x8 tile.
@compute @workgroup_size(8, 8, 1)
fn cs_raymarch_primary(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let dims = frame.occupancy.zw;
    let in_bounds = gid.x < dims.x && gid.y < dims.y;

    let pixel_angle = frame.pixel_angle_res_time.x;
    let occ_lo = frame.occupancy.x;
    let occ_hi = frame.occupancy.y;
    let ablation = frame.counts.w;
    let cost_cap = select(720u, 240u, (ablation & 128u) != 0u);
    let base_fast_cap = select(FAST_PASS_COST_CAP, 80u, (ablation & 8192u) != 0u);
    let fast_cap = min(base_fast_cap, cost_cap);

    var nearest_star_t: f32 = 1e30;
    var hit_star_idx: u32 = 0xFFFFFFFFu;
    var hit_surface = false;
    var t_hit: f32 = 1e30;
    var hit_brick_idx: u32 = 0xFFFFFFFFu;
    var hit_level: u32 = CLIPMAP_LEVELS;
    var hit_voxel_idx: u32 = 0u;
    var target_kind: u32 = 0u;
    var target_idx: u32 = 0u;

    var deferred_ray = false;
    var tail_payload: TailRayState;

    if (in_bounds) {
        let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(dims);
        let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
        let tan_half_fov = frame.cam_right_tan_half_fov.w;
        let aspect = frame.cam_up_aspect.w;
        let rd = normalize(
            frame.cam_fwd_player_scale.xyz
            + frame.cam_right_tan_half_fov.xyz * (ndc.x * aspect * tan_half_fov)
            + frame.cam_up_aspect.xyz * (ndc.y * tan_half_fov)
        );

        // 1. Broadphase analytical bounding-sphere test across Stars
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

        // 1b. Read 2x2 bilinear-footprint conservative minimum start distance from quarter-res depth pre-pass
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

        var skip_mask_planets: u32 = 0u;
        var skip_mask_moons: u32 = 0u;
        let record_stats = (ablation & 16384u) != 0u;
        if (t_pre > 1e19 && record_stats) {
            atomicAdd(&tail_state[15], 1u);
        }
        let max_attempts = select(3u, 0u, t_pre > 1e19);
        for (var attempt: u32 = 0u; attempt < max_attempts; attempt = attempt + 1u) {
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

            let res = march_body_segment(
                rd,
                pixel_angle,
                occ_lo,
                occ_hi,
                best_kind,
                best_idx,
                t_enter,
                t_limit,
                t_start,
                t_pre,
                0u,
                fast_cap,
                cost_cap,
                (cost_cap > fast_cap) && ((ablation & 4096u) == 0u),
                1e30,
                1.0,
                t_enter,
                0xFFFFFFFFu,
                CLIPMAP_LEVELS,
                vec3<f32>(0.5),
                record_stats,
            );

            if (res.deferred) {
                deferred_ray = true;
                let px_packed = (gid.y << 16u) | (gid.x & 0xFFFFu);
                let star_packed = select(hit_star_idx & 0x3Fu, 63u, hit_star_idx == 0xFFFFFFFFu);
                let meta_packed = (best_idx & 0x3Fu)
                    | ((best_kind & 0x3u) << 6u)
                    | ((attempt & 0x3u) << 8u)
                    | ((min(res.cost, 1023u) & 0x3FFu) << 10u)
                    | ((min(res.min_level, 63u) & 0x3Fu) << 20u)
                    | (star_packed << 26u);
                tail_payload = TailRayState(
                    vec4<u32>(px_packed, skip_mask_planets, skip_mask_moons, meta_packed),
                    vec4<f32>(res.t, t_limit, nearest_star_t, res.min_d),
                    vec4<u32>(
                        bitcast<u32>(res.min_t),
                        bitcast<u32>(res.min_eps),
                        res.min_brick_idx,
                        pack_local_frac(res.min_local_frac),
                    ),
                );
                if (res.min_d < res.min_eps * 1.15) {
                    hit_surface = true;
                    t_hit = res.min_t;
                    hit_brick_idx = res.min_brick_idx;
                    hit_level = res.min_level;
                    hit_voxel_idx = 0u;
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
                hit_voxel_idx = res.hit_voxel_idx;
                target_kind = best_kind;
                target_idx = best_idx;
                break;
            }
        }
    }

    // Workgroup-coherent compaction: pack all deferred rays in this 8x8 tile contiguously!
    if (lid == 0u) {
        atomicStore(&wg_tail_cnt, 0u);
    }
    workgroupBarrier();

    var local_slot: u32 = 0u;
    if (deferred_ray) {
        local_slot = atomicAdd(&wg_tail_cnt, 1u);
    }
    workgroupBarrier();

    if (lid == 0u) {
        let tile_cnt = atomicLoad(&wg_tail_cnt);
        if (tile_cnt > 0u) {
            wg_base_slot = atomicAdd(&tail_state[0], tile_cnt);
        } else {
            wg_base_slot = 0u;
        }
    }
    workgroupBarrier();

    if (!in_bounds) {
        return;
    }
    if (deferred_ray) {
        let slot = wg_base_slot + local_slot;
        let max_tail = min(dims.x * dims.y, MAX_TAIL_RAYS_LIMIT);
        if (slot < max_tail) {
            tail_queue[slot] = tail_payload;
            return;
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

/// Shared analytical-capable tail ray runner (used by legacy cs_raymarch_tail and orbital cs_raymarch_tail_analytic).
fn run_tail_ray(st: TailRayState, dims: vec2<u32>) {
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
    let cost_cap = select(720u, 240u, (ablation & 128u) != 0u);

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

    let res0 = march_body_segment(
        rd,
        pixel_angle,
        occ_lo,
        occ_hi,
        cur_kind,
        cur_idx,
        0.0,
        st.t_state.y,
        st.t_state.x,
        0.0,
        cur_cost,
        cost_cap,
        cost_cap,
        false,
        st.t_state.w,
        bitcast<f32>(st.min_hit.y),
        bitcast<f32>(st.min_hit.x),
        st.min_hit.z,
        saved_min_level,
        unpack_local_frac(st.min_hit.w),
        false,
    );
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
            let res_next = march_body_segment(
                rd,
                pixel_angle,
                occ_lo,
                occ_hi,
                best_kind,
                best_idx,
                t_enter,
                t_limit,
                t_enter,
                t_enter,
                0u,
                cost_cap,
                cost_cap,
                false,
                1e30,
                1.0,
                t_enter,
                0xFFFFFFFFu,
                CLIPMAP_LEVELS,
                vec3<f32>(0.5),
                false,
            );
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

/// Legacy Pass 2 (Full Analytical Tail Traversal from front of tail_queue via tail_state[0]).
@compute @workgroup_size(64, 1, 1)
fn cs_raymarch_tail(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let dims = frame.occupancy.zw;
    let max_tail = min(dims.x * dims.y, MAX_TAIL_RAYS_LIMIT);
    let cnt = min(atomicLoad(&tail_state[0]), max_tail);
    if (idx >= cnt) {
        return;
    }
    run_tail_ray(tail_queue[idx], dims);
}

/// Orbital Analytical Fallback Pass 2b (reads from back of tail_queue via tail_state[1]).
/// Dispatches 0 workgroups on surface scenes when all rays stay inside clipmaps!
@compute @workgroup_size(64, 1, 1)
fn cs_raymarch_tail_analytic(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let dims = frame.occupancy.zw;
    let max_tail = min(dims.x * dims.y, MAX_TAIL_RAYS_LIMIT);
    let cnt = min(atomicLoad(&tail_state[1]), max_tail);
    if (idx >= cnt) {
        return;
    }
    run_tail_ray(tail_queue[max_tail - 1u - idx], dims);
}

/// Pass 3 (Screen-Coherent Deferred Shading): shades ALL pixels (fast + compacted tail) in 8x8
/// screen-space tiles so normals, shadows, AO, PBR, and atmosphere achieve 100% L1 cache coherence!
@compute @workgroup_size(8, 8, 1)
fn cs_raymarch_shade(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(hdr_out);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }

    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let tan_half_fov = frame.cam_right_tan_half_fov.w;
    let aspect = frame.cam_up_aspect.w;
    let rd = normalize(
        frame.cam_fwd_player_scale.xyz
        + frame.cam_right_tan_half_fov.xyz * (ndc.x * aspect * tan_half_fov)
        + frame.cam_up_aspect.xyz * (ndc.y * tan_half_fov)
    );

    let g = gbuf[gid.y * dims.x + gid.x];
    let kind = (g.z >> 24u) & 0xFFu;

    var hit_surface = false;
    var t_hit: f32 = 1e30;
    var hit_brick_idx: u32 = 0xFFFFFFFFu;
    var hit_level: u32 = CLIPMAP_LEVELS;
    var hit_voxel_idx: u32 = 0u;
    var target_kind: u32 = 0u;
    var target_idx: u32 = 0u;
    var nearest_star_t: f32 = 1e30;
    var hit_star_idx: u32 = 0xFFFFFFFFu;

    if (kind == 3u) {
        nearest_star_t = bitcast<f32>(g.x);
        hit_star_idx = (g.z >> 16u) & 0xFFu;
    } else if (kind == 1u || kind == 2u) {
        hit_surface = true;
        t_hit = bitcast<f32>(g.x);
        hit_brick_idx = g.y;
        target_kind = kind;
        target_idx = (g.z >> 16u) & 0xFFu;
        hit_level = g.z & 0xFFu;
        hit_voxel_idx = g.w & 511u;
    }

    let hdr_col = shade_ray_result(
        rd,
        frame.pixel_angle_res_time.x,
        frame.counts.w,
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
    textureStore(hdr_out, vec2<i32>(gid.xy), hdr_col);
}
