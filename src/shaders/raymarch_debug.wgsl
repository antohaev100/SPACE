// Fullscreen debug ray-marcher implementing all debug modes, 3D overlays, overrides, and pixel probe
// (debug_spec.md §§1–6). Compiled ONLY when Cargo feature `debug_vis` is enabled.
// Concatenated after sdf.wgsl in renderer.rs.

struct DebugConfig {
    mode: u32,                // 0 = Final Lit, 1..26 = View Modes
    overlay_flags: u32,       // Bitmask (Bits 0..8)
    heatmap_max: f32,         // Upper bound for step/error/skip heatmaps
    slice_plane_dist: f32,    // Distance from camera for Mode 11 (Iso-Surface Slice)

    forced_level: i32,        // -1 = Auto, 0..53 = Force single level
    max_octave_override: i32, // -1 = Auto, >=0 = Cap fBm octaves
    tier_mask: u32,           // Bit 0: Bricks, Bit 1: Analytical, Bit 2: Sub-Pixel
    flags: u32,               // Bit 0: Freeze streaming, Bit 1: Disable octave fade

    probe_pixel: vec2<u32>,   // Screen coordinates for Click-to-Probe (u32::MAX if inactive)
    frame_index: u32,
    _pad: u32,

    collision_normal_active: vec4<f32>, // xyz = push-out normal, w = 1.0 if colliding
    collision_sphere_pos_r: vec4<f32>,  // xyz = camera-relative preview sphere center, w = radius
};

struct DebugProbeOut {
    hit_tier: u32,            // 0 = Miss, 1 = Brick, 2 = Analytical, 3 = Sub-Pixel
    body_type_and_id: u32,    // Upper 2 bits: Star/Planet/Moon, lower 30 bits: index
    level: u32,
    brick_index: u32,

    primary_steps: u32,
    shadow_steps: u32,
    dda_skips: u32,
    bitmask_jumps: u32,

    hit_pos_cam_rel: vec3<f32>,
    sdf_brick: f32,

    normal: vec3<f32>,
    sdf_exact: f32,

    brick_uvw: vec3<f32>,
    octaves_evaluated: u32,

    body_bounds_hits: u32,
    primary_brick_samples: u32,
    primary_full_sdf_evals: u32,
    primary_terrain_sdf_evals: u32,
    normal_brick_samples: u32,
    normal_analytic_sdf_evals: u32,
    shadow_rays: u32,
    shadow_brick_samples: u32,
    shadow_analytic_sdf_evals: u32,
    ao_sdf_samples: u32,
    primary_cost: u32,
    exit_flags: u32,
};

struct NormalDebugResult {
    normal: vec3<f32>,
    brick_samples: u32,
    analytic_sdf_evals: u32,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> stars: array<StarGpu, 32>;
@group(0) @binding(2) var<uniform> planets: array<BodyGpu, 32>;
@group(0) @binding(3) var<uniform> moons: array<BodyGpu, 32>;
@group(0) @binding(4) var<uniform> level_metas: array<LevelMeta, 54>;
@group(0) @binding(5) var<storage, read> page_grids: array<u32>;
@group(0) @binding(6) var brick_occ_tex: texture_2d<u32>;
@group(0) @binding(7) var brick_meta_tex: texture_2d<u32>;
@group(0) @binding(8) var<uniform> debug: DebugConfig;
@group(0) @binding(9) var<storage, read_write> probe_out: DebugProbeOut;
@group(0) @binding(10) var<storage, read> brick_bake_frame: array<u32>;
@group(0) @binding(11) var<storage, read> sub_pages: array<u32>;
@group(0) @binding(12) var<storage, read> surface_payload: array<u32>;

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

// --- Color Maps ---

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> vec3<f32> {
    let c = v * s;
    let x = c * (1.0 - abs((h * 6.0) % 2.0 - 1.0));
    let m = v - c;
    let sector = i32(floor(h * 6.0)) % 6;
    var rgb = vec3<f32>(c, x, 0.0);
    if (sector == 1) { rgb = vec3<f32>(x, c, 0.0); }
    else if (sector == 2) { rgb = vec3<f32>(0.0, c, x); }
    else if (sector == 3) { rgb = vec3<f32>(0.0, x, c); }
    else if (sector == 4) { rgb = vec3<f32>(x, 0.0, c); }
    else if (sector == 5) { rgb = vec3<f32>(c, 0.0, x); }
    return rgb + vec3<f32>(m);
}

fn level_color(level: u32) -> vec3<f32> {
    let hue = fract(f32(level) * 0.1618034);
    let sat = 0.78;
    let val = select(0.92, 0.68, (level & 1u) == 1u);
    return hsv_to_rgb(hue, sat, val);
}

fn turbo_heatmap(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.05, 0.07, 0.24);
    let c1 = vec3<f32>(0.10, 0.55, 0.85);
    let c2 = vec3<f32>(0.18, 0.88, 0.42);
    let c3 = vec3<f32>(0.98, 0.82, 0.14);
    let c4 = vec3<f32>(0.95, 0.16, 0.12);
    if (t < 0.25) { return mix(c0, c1, t * 4.0); }
    if (t < 0.50) { return mix(c1, c2, (t - 0.25) * 4.0); }
    if (t < 0.75) { return mix(c2, c3, (t - 0.50) * 4.0); }
    return mix(c3, c4, (t - 0.75) * 4.0);
}

fn diverging_ratio_color(log2_ratio: f32) -> vec3<f32> {
    // 0 -> ideal green; >0 -> under-sampled blue; <0 -> over-sampled red
    if (log2_ratio >= 0.0) {
        let t = clamp(log2_ratio / 2.5, 0.0, 1.0);
        return mix(vec3<f32>(0.15, 0.90, 0.28), vec3<f32>(0.12, 0.35, 0.98), t);
    }
    let t = clamp(-log2_ratio / 2.5, 0.0, 1.0);
    return mix(vec3<f32>(0.15, 0.90, 0.28), vec3<f32>(0.96, 0.18, 0.15), t);
}

// --- Bitmask & Atlas Helpers ---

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

struct BrickDdaHitDbg {
    hit: bool,
    started_inside: bool,
    t_out: f32,
    voxel_idx: u32,
    steps: u32,
    near_mip_t: f32,
};

struct BakedSurfaceDbg {
    normal: vec3<f32>,
    mat_id: u32,
};

fn march_brick_bitmask_dbg(
    brick_idx: u32,
    cell_min: vec3<f32>,
    b_l: f32,
    s_l: f32,
    ro: vec3<f32>,
    rd: vec3<f32>,
    t_enter_brick: f32,
    t_limit: f32,
    min_safe_t: f32,
) -> BrickDdaHitDbg {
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
        return BrickDdaHitDbg(false, false, t_exit, 0u, 1u, 1e30);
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
                        return BrickDdaHitDbg(true, started_inside, t_v, voxel_idx, steps, near_mip_t);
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

    return BrickDdaHitDbg(false, false, max(t_cur, t_enter_brick) + cell_pad, 0u, steps, near_mip_t);
}

fn fetch_baked_surface_payload_dbg(
    brick_idx: u32,
    voxel_idx: u32,
    fallback_n: vec3<f32>,
) -> BakedSurfaceDbg {
    let bmeta = textureLoad(brick_meta_tex, vec2<i32>(brick_meta_coord(brick_idx)), 0);
    let dom_mat = min((bmeta.w >> 24u) & 0x3Fu, MATERIALS_PER_BODY - 1u);
    if ((bmeta.w & SLAB_HAS_FLAG) == 0u || bmeta.z == 0xFFFFFFFFu) {
        return BakedSurfaceDbg(fallback_n, dom_mat);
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
                return BakedSurfaceDbg(fallback_n, dom_mat);
            }
            let mask_before = (1u << target_b) - 1u;
            slot = slot + countOneBits(exp_w & mask_before);
        }
    }
    let cap = select(SMALL_SLAB_WORDS, LARGE_SLAB_WORDS, (bmeta.w & SLAB_LARGE_FLAG) != 0u);
    if (slot >= cap) {
        return BakedSurfaceDbg(fallback_n, dom_mat);
    }
    let payload = surface_payload[bmeta.z + slot];
    return BakedSurfaceDbg(unpack_surface_normal(payload), unpack_surface_mat_id(payload));
}

fn sample_brick_occ_dbg(brick_idx: u32, local_frac: vec3<f32>) -> f32 {
    let vc = vec3<u32>(clamp(floor(local_frac * 8.0), vec3<f32>(0.0), vec3<f32>(7.0)));
    let q = vc.z >> 1u;
    let occ_q = textureLoad(brick_occ_tex, vec2<i32>(brick_occ_coord(brick_idx, q)), 0);
    let w_z0 = select(occ_q.x, occ_q.y, vc.y >= 4u);
    let w_z1 = select(occ_q.z, occ_q.w, vc.y >= 4u);
    let v_word = select(w_z0, w_z1, (vc.z & 1u) != 0u);
    let v_bit = ((vc.y & 3u) << 3u) | vc.x;
    return select(0.0, 1.0, ((v_word >> v_bit) & 1u) != 0u);
}

struct SparseLookupDbg {
    state: u32,     // 0=out/uninit, 1=empty_page, 2=empty_cell, 3=solid, 4=brick
    brick_idx: u32,
    local_frac: vec3<f32>,
};

fn lookup_sparse_brick_dbg(level: u32, p: vec3<f32>) -> SparseLookupDbg {
    let lmeta = level_metas[level];
    let s_l = lmeta.rel_origin_voxel.w;
    let b_l = s_l * 8.0;
    let p_l = s_l * 64.0;
    let grid_span = p_l * 64.0;
    let rel = p - lmeta.rel_origin_voxel.xyz;
    if (any(rel < vec3<f32>(0.0)) || any(rel >= vec3<f32>(grid_span))) {
        return SparseLookupDbg(0u, 0xFFFFFFFFu, vec3<f32>(0.5));
    }
    let page_c = vec3<u32>(floor(rel / p_l));
    let tp = (page_c + lmeta.origin_mod.xyz) & vec3<u32>(63u);
    let page_val = page_grids[level * PAGE_SLOTS_PER_LEVEL + tp.z * 4096u + tp.y * 64u + tp.x];
    if (page_val == GPU_PAGE_EMPTY) {
        return SparseLookupDbg(1u, 0xFFFFFFFFu, vec3<f32>(0.5));
    }
    if (page_val == GPU_PAGE_SOLID) {
        return SparseLookupDbg(3u, 0xFFFFFFFFu, vec3<f32>(0.5));
    }
    if (page_val < GPU_PAGE_SUB_OFFSET) {
        return SparseLookupDbg(0u, 0xFFFFFFFFu, vec3<f32>(0.5));
    }
    let sub_idx = page_val - GPU_PAGE_SUB_OFFSET;
    let page_min = lmeta.rel_origin_voxel.xyz + vec3<f32>(page_c) * p_l;
    let in_page = p - page_min;
    let cell_c = min(vec3<u32>(floor(in_page / b_l)), vec3<u32>(7u));
    let cell_val = sub_pages[sub_idx * SUB_PAGE_SLOTS + cell_c.z * 64u + cell_c.y * 8u + cell_c.x];
    if (cell_val == GPU_CELL_EMPTY) {
        return SparseLookupDbg(2u, 0xFFFFFFFFu, vec3<f32>(0.5));
    }
    if (cell_val == GPU_CELL_SOLID) {
        return SparseLookupDbg(3u, 0xFFFFFFFFu, vec3<f32>(0.5));
    }
    if (cell_val >= GPU_CELL_BRICK_OFFSET && cell_val < GPU_CELL_UNBAKED_FLAG) {
        let local_frac = clamp((in_page - vec3<f32>(cell_c) * b_l) / b_l, vec3<f32>(0.0), vec3<f32>(1.0));
        return SparseLookupDbg(4u, cell_val - GPU_CELL_BRICK_OFFSET, local_frac);
    }
    return SparseLookupDbg(0u, 0xFFFFFFFFu, vec3<f32>(0.5));
}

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

// --- Debug-Aware Terrain SDF (supports max_octave_override, disable_octave_fade, octave count & fade contour) ---

fn eval_displacement_dbg(body: BodyGpu, p: vec3<f32>, d_sphere: f32, voxel_spacing: f32) -> vec3<f32> {
    let max_h = body.cam_frac_1m.w;
    if (max_h <= 0.0) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }

    let min_wl = max(0.002, 2.8 * voxel_spacing);
    let fade_upper = min_wl * 2.0;
    let radius = body.rel_pos_radius.w;
    let seed = body.meta_u32.x;
    let rough_boost = 0.75 + body.basin_rough.w * 0.55;
    let disable_fade = (debug.flags & 2u) != 0u;
    let max_octs = select(15u, u32(clamp(debug.max_octave_override, 0, 15)), debug.max_octave_override >= 0);

    let local_macro = p - body.rel_pos_radius.xyz;
    let cam_cell = body.cam_cell_1m.xyz;
    let cam_frac_p = body.cam_frac_1m.xyz + p;
    let use_split = body.ridge_dist.w < 1.5e9;

    var total: f32 = 0.0;
    var evaluated: u32 = 0u;
    var last_fade: f32 = 1.0;

    let macro_q = vec3<i32>(cam_cell.x >> 12u, cam_cell.y >> 12u, cam_cell.z >> 12u);
    let macro_r = vec3<f32>(vec3<i32>(cam_cell.x & 4095, cam_cell.y & 4095, cam_cell.z & 4095)) + cam_frac_p;
    var wl: f32 = max(radius * 0.42, 16384.0);
    var amp: f32 = max_h * 0.55;
    for (var oct: u32 = 0u; oct < 4u; oct = oct + 1u) {
        if (oct >= max_octs || wl < min_wl) {
            return vec3<f32>(clamp(total, -max_h, max_h), f32(evaluated), last_fade);
        }
        let fade = select(smoothstep(min_wl, fade_upper, wl), 1.0, disable_fade);
        last_fade = fade;
        var n: f32;
        if (use_split) {
            let qf = vec3<f32>(macro_q) * (4096.0 / wl);
            let q_fl = floor(qf);
            let base_c = vec3<i32>(q_fl);
            let local_f = (qf - q_fl) + (macro_r / wl);
            n = value_noise_split(base_c, local_f, seed + oct * 97u);
        } else {
            n = value_noise_split(vec3<i32>(0), local_macro / wl, seed + oct * 97u);
        }
        total = total + smooth_ridge(n) * amp * fade;
        evaluated = evaluated + 1u;
        wl = wl * 0.40;
        amp = amp * 0.53;
    }

    wl = 4096.0;
    amp = max_h * 0.032 * rough_boost;
    for (var f_oct: u32 = 0u; f_oct < 11u; f_oct = f_oct + 1u) {
        if ((f_oct + 4u) >= max_octs || wl < min_wl) {
            break;
        }
        if (abs(d_sphere - total) > amp * 3.2) {
            break;
        }
        let fade = select(smoothstep(min_wl, fade_upper, wl), 1.0, disable_fade);
        last_fade = fade;
        let oct_seed = seed + (f_oct + 4u) * 97u;

        var base_cell = vec3<i32>(0);
        var local_f: vec3<f32>;
        if (!use_split) {
            local_f = local_macro / wl;
        } else if (f_oct <= 6u) {
            let shift = 12u - f_oct * 2u;
            let mask = (1i << shift) - 1i;
            base_cell = vec3<i32>(cam_cell.x >> shift, cam_cell.y >> shift, cam_cell.z >> shift);
            let r = vec3<i32>(cam_cell.x & mask, cam_cell.y & mask, cam_cell.z & mask);
            local_f = (vec3<f32>(r) + cam_frac_p) / wl;
        } else {
            let mul_shift = (f_oct - 6u) * 2u;
            let inv_wl_i = 1i << mul_shift;
            base_cell = cam_cell * inv_wl_i;
            local_f = cam_frac_p * f32(inv_wl_i);
        }

        let n = value_noise_split(base_cell, local_f, oct_seed);
        let shaped = select(n, smooth_ridge(n), f_oct < 2u);
        total = total + shaped * amp * fade;
        evaluated = evaluated + 1u;

        wl = wl * 0.25;
        amp = amp * 0.26;
    }

    return vec3<f32>(clamp(total, -max_h, max_h), f32(evaluated), last_fade);
}

fn eval_body_sdf_dbg(body: BodyGpu, p: vec3<f32>, voxel_spacing: f32) -> vec3<f32> {
    let cam_shell = body.radial_up_shell.w;
    let cam_dist = body.ridge_dist.w;
    let radius = body.rel_pos_radius.w;
    let max_h = body.cam_frac_1m.w;
    let disable_fade = (debug.flags & 2u) != 0u;

    if (!disable_fade && debug.max_octave_override < 0) {
        let d = evaluate_single_body_sdf(body, p, voxel_spacing);
        return vec3<f32>(d, 11.0, 1.0);
    }

    let d_sphere = precise_sphere_sdf(body, p);
    if (abs(d_sphere) >= max_h * 1.12 + 16.0) {
        return vec3<f32>(d_sphere, 0.0, 1.0);
    }
    let disp_info = eval_displacement_dbg(body, p, d_sphere, voxel_spacing);
    var d = d_sphere - disp_info.x;
    d = evaluate_body_props_ex(body, p, d_sphere, d, voxel_spacing, true).x;
    if (body.ocean_params.z > 0.15 && body.ocean_params.y > 0.02) {
        d = min(d, d_sphere - body.ocean_params.x);
    }
    return vec3<f32>(d, disp_info.y, disp_info.z);
}

fn eval_target_terrain_only_dbg(kind: u32, idx: u32, p: vec3<f32>, voxel_spacing: f32) -> f32 {
    var body: BodyGpu;
    if (kind == 1u) { body = planets[idx]; } else { body = moons[idx]; }
    var sph_delta: f32 = 0.0;
    var d_sph: f32;
    if (body.ridge_dist.w < 1.5e9) {
        sph_delta = precise_sphere_delta(body, p);
        d_sph = body.radial_up_shell.w + sph_delta;
    } else {
        d_sph = length(p - body.rel_pos_radius.xyz) - body.rel_pos_radius.w;
    }
    return evaluate_single_body_terrain_only(body, p, d_sph, sph_delta, voxel_spacing);
}

fn eval_target_body_dbg(kind: u32, idx: u32, p: vec3<f32>, voxel_spacing: f32) -> f32 {
    var body: BodyGpu;
    if (kind == 1u) { body = planets[idx]; } else { body = moons[idx]; }
    return eval_body_sdf_dbg(body, p, voxel_spacing).x;
}

fn safe_normalize_or_dbg(g: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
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

fn estimate_normal_dbg(
    kind: u32,
    idx: u32,
    p: vec3<f32>,
    voxel_spacing: f32,
    hit_brick_idx: u32,
    hit_voxel_idx: u32,
    hit_level: u32,
) -> NormalDebugResult {
    let body_center = select(moons[idx].rel_pos_radius.xyz, planets[idx].rel_pos_radius.xyz, kind == 1u);
    let radial_fb = p - body_center;
    if (hit_brick_idx < ATLAS_MAX_BRICKS && hit_level < CLIPMAP_LEVELS) {
        let fb_n = safe_normalize_or_dbg(radial_fb, vec3<f32>(0.0, 1.0, 0.0));
        let surf = fetch_baked_surface_payload_dbg(hit_brick_idx, hit_voxel_idx, fb_n);
        return NormalDebugResult(safe_normalize_or_dbg(surf.normal, fb_n), 1u, 0u);
    }

    let k1 = vec3<f32>(1.0, -1.0, -1.0);
    let k2 = vec3<f32>(-1.0, -1.0, 1.0);
    let k3 = vec3<f32>(-1.0, 1.0, -1.0);
    let k4 = vec3<f32>(1.0, 1.0, 1.0);
    let eps = max(0.0005, voxel_spacing * 0.45);
    let d1 = eval_target_body_dbg(kind, idx, p + k1 * eps, voxel_spacing);
    let d2 = eval_target_body_dbg(kind, idx, p + k2 * eps, voxel_spacing);
    let d3 = eval_target_body_dbg(kind, idx, p + k3 * eps, voxel_spacing);
    let d4 = eval_target_body_dbg(kind, idx, p + k4 * eps, voxel_spacing);
    return NormalDebugResult(
        safe_normalize_or_dbg(k1 * d1 + k2 * d2 + k3 * d3 + k4 * d4, radial_fb),
        0u,
        4u,
    );
}

/// Returns vec4(shadow_factor, steps_taken, brick_samples, analytic_sdf_evals).
fn trace_shadow_dbg(
    origin: vec3<f32>,
    light_dir: vec3<f32>,
    star_dist: f32,
    self_kind: u32,
    self_idx: u32,
    base_eps: f32,
    occ_lo: u32,
    occ_hi: u32,
) -> vec4<f32> {
    for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
        if (self_kind == 1u && i == self_idx) { continue; }
        let b = planets[i];
        let hit = ray_sphere_intersect(b.rel_pos_radius.xyz - origin, b.rel_pos_radius.w, light_dir);
        if (hit.y > 0.0 && hit.x < star_dist) { return vec4<f32>(0.03, 1.0, 0.0, 0.0); }
    }
    for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
        if (self_kind == 2u && i == self_idx) { continue; }
        let b = moons[i];
        let hit = ray_sphere_intersect(b.rel_pos_radius.xyz - origin, b.rel_pos_radius.w, light_dir);
        if (hit.y > 0.0 && hit.x < star_dist) { return vec4<f32>(0.03, 1.0, 0.0, 0.0); }
    }

    let shadow_fade = 1.0 - smoothstep(140.0, 260.0, base_eps);
    if (shadow_fade <= 0.001) {
        return vec4<f32>(1.0, 0.0, 0.0, 0.0);
    }

    var shade: f32 = 1.0;
    var t: f32 = max(base_eps * 6.0, 0.015);
    let max_t = min(star_dist, max(base_eps * 180.0, 2000.0));
    var steps_done: u32 = 0u;
    var brick_samples: u32 = 0u;
    var analytic_sdf_evals: u32 = 0u;

    for (var step: u32 = 0u; step < 12u; step = step + 1u) {
        if (t > max_t) { break; }
        steps_done = steps_done + 1u;
        let p = origin + light_dir * t;
        let sample_s = max(base_eps, t * 0.025);

        var d: f32 = 1e30;
        var handled = false;
        var in_clip = false;
        let desired_l = u32(clamp(floor(log2(max(sample_s, 0.001) * 1000.0)), 0.0, 53.0));
        if ((debug.tier_mask & 1u) != 0u) {
            var k = next_populated_level(occ_lo, occ_hi, desired_l);
            while (k < CLIPMAP_LEVELS) {
                let lmeta = level_metas[k];
                let s_l = lmeta.rel_origin_voxel.w;
                let b_l = s_l * 8.0;
                let p_l = s_l * 64.0;
                let grid_span = p_l * 64.0;
                let rel = p - lmeta.rel_origin_voxel.xyz;
                if (all(rel >= vec3<f32>(0.0)) && all(rel < vec3<f32>(grid_span))) {
                    in_clip = true;
                    let page_c = vec3<u32>(floor(rel / p_l));
                    let tp = (page_c + lmeta.origin_mod.xyz) & vec3<u32>(63u);
                    let page_val = page_grids[k * PAGE_SLOTS_PER_LEVEL + tp.z * 4096u + tp.y * 64u + tp.x];
                    if (page_val == GPU_PAGE_EMPTY) {
                        let local_in_page = rel - vec3<f32>(page_c) * p_l;
                        t = t + max(cell_exit_distance(local_in_page, light_dir, p_l) + max(s_l * 0.20, 1e-4), base_eps * 2.5);
                        handled = true;
                        d = 1e30;
                        break;
                    } else if (page_val == GPU_PAGE_SOLID) {
                        if (t >= max(p_l * 0.65, s_l * 3.5)) {
                            return vec4<f32>(mix(1.0, 0.04, shadow_fade), f32(steps_done), f32(brick_samples), f32(analytic_sdf_evals));
                        }
                        t = t + max(p_l * 0.25, base_eps * 4.0);
                        handled = true;
                        d = 1e30;
                        break;
                    } else if (page_val >= GPU_PAGE_SUB_OFFSET) {
                        let sub_idx = page_val - GPU_PAGE_SUB_OFFSET;
                        let page_min = lmeta.rel_origin_voxel.xyz + vec3<f32>(page_c) * p_l;
                        let in_page = p - page_min;
                        let cell_c = min(vec3<u32>(floor(in_page / b_l)), vec3<u32>(7u));
                        let cell_val = sub_pages[sub_idx * SUB_PAGE_SLOTS + cell_c.z * 64u + cell_c.y * 8u + cell_c.x];
                        if (cell_val == GPU_CELL_EMPTY) {
                            let local_in_cell = in_page - vec3<f32>(cell_c) * b_l;
                            t = t + max(cell_exit_distance(local_in_cell, light_dir, b_l) + max(s_l * 0.05, 1e-4), base_eps * 2.5);
                            handled = true;
                            d = 1e30;
                            break;
                        } else if (cell_val == GPU_CELL_SOLID) {
                            if (t >= max(b_l * 0.80, s_l * 3.5)) {
                                return vec4<f32>(mix(1.0, 0.04, shadow_fade), f32(steps_done), f32(brick_samples), f32(analytic_sdf_evals));
                            }
                            t = t + max(b_l * 0.50, base_eps * 4.0);
                            handled = true;
                            d = 1e30;
                            break;
                        } else if (cell_val >= GPU_CELL_BRICK_OFFSET && cell_val < GPU_CELL_UNBAKED_FLAG) {
                            let brick_idx = cell_val - GPU_CELL_BRICK_OFFSET;
                            let cell_min = page_min + vec3<f32>(cell_c) * b_l;
                            let br = march_brick_bitmask_dbg(
                                brick_idx,
                                cell_min,
                                b_l,
                                s_l,
                                origin,
                                light_dir,
                                t,
                                max_t,
                                max(s_l * 2.0, base_eps * 4.0),
                            );
                            brick_samples = brick_samples + br.steps;
                            if (br.hit) {
                                return vec4<f32>(mix(1.0, 0.04, shadow_fade), f32(steps_done), f32(brick_samples), f32(analytic_sdf_evals));
                            }
                            if (br.near_mip_t < 1e20) {
                                shade = min(shade, clamp(8.0 * s_l / max(br.near_mip_t, 1e-3), 0.16, 1.0));
                            }
                            t = max(br.t_out, t + base_eps * 2.5);
                            handled = true;
                            d = 1e30;
                            break;
                        }
                    }
                }
                k = next_populated_level(occ_lo, occ_hi, k + 1u);
            }
        }
        if (!handled) {
            if (in_clip) {
                t = t + max(sample_s * 4.0, base_eps * 2.5);
                continue;
            }
            d = eval_target_body_dbg(self_kind, self_idx, p, sample_s);
            analytic_sdf_evals = analytic_sdf_evals + 1u;
        } else if (d > 1e20) {
            continue;
        }
        if (d < 0.0) {
            return vec4<f32>(mix(1.0, 0.04, shadow_fade), f32(steps_done), f32(brick_samples), f32(analytic_sdf_evals));
        }
        shade = min(shade, clamp(8.0 * d / t, 0.04, 1.0));
        t = t + max(d * 0.72, base_eps * 2.5);
    }

    return vec4<f32>(mix(1.0, shade, shadow_fade), f32(steps_done), f32(brick_samples), f32(analytic_sdf_evals));
}

fn compute_sdf_ao_dbg(
    kind: u32,
    idx: u32,
    p: vec3<f32>,
    n: vec3<f32>,
    scale: f32,
    occ_lo: u32,
    occ_hi: u32,
) -> vec2<f32> {
    let ao_fade = 1.0 - smoothstep(110.0, 210.0, scale);
    if (ao_fade <= 0.001) { return vec2<f32>(1.0, 0.0); }
    let up_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.9);
    let t_vec = normalize(cross(up_ref, n));
    let b_vec = cross(n, t_vec);
    let h_base = max(scale * 2.2, 0.004);
    let dirs = array<vec3<f32>, 6>(
        n,
        normalize(n * 0.80 + t_vec * 0.60),
        normalize(n * 0.80 - t_vec * 0.60),
        normalize(n * 0.75 + b_vec * 0.66),
        normalize(n * 0.75 - b_vec * 0.66),
        normalize(n * 0.65 + (t_vec + b_vec) * 0.54),
    );
    let dists = array<f32, 6>(
        h_base * 1.4,
        h_base * 2.2,
        h_base * 3.0,
        h_base * 4.4,
        h_base * 6.2,
        h_base * 9.0,
    );
    let weights = array<f32, 6>(0.24, 0.20, 0.18, 0.16, 0.13, 0.09);

    var occ: f32 = 0.0;
    var samples: u32 = 0u;
    let use_bricks = (debug.tier_mask & 1u) != 0u;
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        let h = dists[i];
        let sp = p + dirs[i] * h;
        var hit_occ: f32 = 0.0;
        var sampled_clip = false;
        if (use_bricks) {
            let desired_l = u32(clamp(floor(log2(max(max(scale, h * 0.25), 0.001) * 1000.0)), 0.0, 53.0));
            let k = next_populated_level(occ_lo, occ_hi, desired_l);
            if (k < CLIPMAP_LEVELS) {
                let lk = lookup_sparse_brick_dbg(k, sp);
                if (lk.state == 3u) {
                    hit_occ = 1.0;
                    sampled_clip = true;
                } else if (lk.state == 4u) {
                    hit_occ = sample_brick_occ_dbg(lk.brick_idx, lk.local_frac);
                    sampled_clip = true;
                } else if (lk.state == 1u || lk.state == 2u) {
                    hit_occ = 0.0;
                    sampled_clip = true;
                }
            }
        }
        if (!sampled_clip && (debug.tier_mask & 2u) != 0u) {
            let d = eval_target_body_dbg(kind, idx, sp, max(scale, h * 0.25));
            hit_occ = clamp((h - d) / max(h, 1e-4), 0.0, 1.0);
        }
        samples = samples + 1u;
        occ = occ + weights[i] * hit_occ;
    }
    return vec2<f32>(mix(1.0, clamp(1.0 - occ * 0.90, 0.15, 1.0), ao_fade), f32(samples));
}

fn apply_atmosphere_body_dbg(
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
    let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, rad + atmo_h, rd);
    if (hit.y <= 0.0) {
        return base_col;
    }
    let t0 = max(0.0, hit.x);
    let t1 = select(hit.y, min(hit.y, hit_t), hit_surface);
    if (t1 <= t0) {
        return base_col;
    }
    var star_dir = vec3<f32>(0.0, 1.0, 0.0);
    var star_col = vec3<f32>(1.0, 0.96, 0.88);
    if (frame.counts.x > 0u) {
        let s = stars[0];
        star_dir = normalize(s.rel_pos_radius.xyz - rd * (0.5 * (t0 + t1)));
        star_col = s.color_lum.rgb * clamp(s.color_lum.w, 0.7, 1.8);
    }
    let seg_len = t1 - t0;
    let h_scale = max(atmo_h * 0.24, 1.0);
    let dt = seg_len / 3.0;
    var optical: f32 = 0.0;
    var sun_acc: f32 = 0.0;
    var sunset_acc: f32 = 0.0;
    let use_prec = b.ridge_dist.w < rad * 1.25 && t1 < rad * 0.25;
    for (var i: u32 = 0u; i < 3u; i = i + 1u) {
        let ps = rd * (t0 + (f32(i) + 0.5) * dt);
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
        optical = optical + d_alt;
        sun_acc = sun_acc + d_alt * smoothstep(-0.22, 0.35, ndotl);
        sunset_acc = sunset_acc + d_alt * exp(-abs(ndotl - 0.04) * 5.5);
    }
    let norm_opt = (optical * dt / max(h_scale * 2.6, 1.0)) * dens;
    let sun_frac = sun_acc / max(optical, 1e-5);
    let sunset_frac = sunset_acc / max(optical, 1e-5);
    let mu = max(dot(rd, star_dir), 0.0);
    let mie = pow(mu, 10.0) * 0.55 + pow(mu, 48.0) * 0.85;
    let atmo_rgb = b.atmo_col_dens.rgb;
    let sky_tint = mix(atmo_rgb, vec3<f32>(0.95, 0.44, 0.18), clamp(sunset_frac * 0.62, 0.0, 0.65));
    let scatter_amt = 1.0 - exp(-norm_opt * 1.05);
    let transmittance = exp(-norm_opt * select(0.55, 0.38, hit_surface));
    let inscatter = (sky_tint * (0.78 + 0.25 * mu) + star_col * mie * 0.45) * star_col * (sun_frac * scatter_amt);
    let night_glow = atmo_rgb * (0.015 * scatter_amt * (1.0 - sun_frac));
    return base_col * transmittance + inscatter + night_glow;
}

fn apply_scene_atmosphere_dbg(base_col: vec3<f32>, rd: vec3<f32>, hit_t: f32, hit_surface: bool) -> vec3<f32> {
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
        return apply_atmosphere_body_dbg(base_col, rd, hit_t, hit_surface, planets[best_idx]);
    } else if (best_kind == 2u) {
        return apply_atmosphere_body_dbg(base_col, rd, hit_t, hit_surface, moons[best_idx]);
    }
    return base_col;
}

fn deep_space_backdrop(rd: vec3<f32>) -> vec3<f32> {
    let scaled = rd * 260.0;
    let cell = floor(scaled);
    let local = scaled - cell;
    let h = hash3(i32(cell.x), i32(cell.y), i32(cell.z), 4242u);
    if (h > 0.992) {
        let jx = hash3(i32(cell.x), i32(cell.y), i32(cell.z), 9137u);
        let jy = hash3(i32(cell.x), i32(cell.y), i32(cell.z), 6211u);
        let jz = hash3(i32(cell.x), i32(cell.y), i32(cell.z), 3571u);
        let center = vec3<f32>(0.25 + 0.5 * jx, 0.25 + 0.5 * jy, 0.25 + 0.5 * jz);
        let dist2 = dot(local - center, local - center);
        let spot = exp(-dist2 * 38.0);
        let b = (h - 0.992) / 0.008;
        let tint = vec3<f32>(0.84 + 0.16 * jx, 0.89, 0.95 + 0.05 * jy);
        return tint * (b * b * spot * 0.32);
    }
    return vec3<f32>(0.0012, 0.0016, 0.0028);
}

/// Overlay Bit 6: Procedural ray-sphere & push-out normal arrow (zero triangle meshes, debug_spec.md §3).
fn apply_collision_overlay(base_col: vec3<f32>, rd: vec3<f32>, scene_t: f32) -> vec3<f32> {
    var col = base_col;
    let sphere_c = debug.collision_sphere_pos_r.xyz;
    let sphere_r = debug.collision_sphere_pos_r.w;
    let hit = ray_sphere_intersect(sphere_c, sphere_r, rd);
    if (hit.y > 0.0 && hit.x < scene_t) {
        let t_s = max(0.0, hit.x);
        let p = rd * t_s;
        let n = normalize(p - sphere_c);
        let rim = pow(1.0 - abs(dot(n, rd)), 2.2);
        // Lat/lon wireframe lines on sphere
        let lat = abs(fract(asin(clamp(n.y, -1.0, 1.0)) * 3.8197) - 0.5);
        let lon = abs(fract(atan2(n.z, n.x) * 1.9098) - 0.5);
        let wire = select(0.0, 0.75, lat < 0.045 || lon < 0.045);
        let is_colliding = debug.collision_normal_active.w > 0.5;
        let tint = select(vec3<f32>(0.2, 0.95, 0.55), vec3<f32>(1.0, 0.25, 0.2), is_colliding);
        let alpha = clamp(rim * 0.55 + wire * 0.45, 0.0, 0.85);
        col = mix(col, tint, alpha);
    }

    // Draw push-out normal vector ray segment when colliding
    if (debug.collision_normal_active.w > 0.5) {
        let n_dir = normalize(debug.collision_normal_active.xyz);
        let seg_a = sphere_c;
        let seg_b = sphere_c + n_dir * (sphere_r * 2.2);
        // Closest distance from ray (0, rd) to segment (seg_a, seg_b)
        let ab = seg_b - seg_a;
        let ab_len2 = max(dot(ab, ab), 1e-8);
        let t_proj = clamp(dot(rd * dot(seg_a, rd) - seg_a, ab) / ab_len2, 0.0, 1.0);
        let closest_on_seg = seg_a + ab * t_proj;
        let t_ray = max(0.0, dot(closest_on_seg, rd));
        let dist = length(rd * t_ray - closest_on_seg);
        if (dist < sphere_r * 0.08 && t_ray < scene_t) {
            col = vec3<f32>(1.0, 0.95, 0.15);
        }
    }
    return col;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let tan_half_fov = frame.cam_right_tan_half_fov.w;
    let aspect = frame.cam_up_aspect.w;
    let rd = normalize(
        frame.cam_fwd_player_scale.xyz
        + frame.cam_right_tan_half_fov.xyz * (ndc.x * aspect * tan_half_fov)
        + frame.cam_up_aspect.xyz * (ndc.y * tan_half_fov)
    );
    let px = vec2<u32>(in.clip_pos.xy);
    let is_probe = px.x == debug.probe_pixel.x && px.y == debug.probe_pixel.y;

    let pixel_angle = frame.pixel_angle_res_time.x;
    let allow_bricks = (debug.tier_mask & 1u) != 0u;
    let allow_analytical = (debug.tier_mask & 2u) != 0u;

    // Effective occupancy mask (honors forced_level override, debug_spec.md §4.2)
    var occ_lo = frame.occupancy.x;
    var occ_hi = frame.occupancy.y;
    if (debug.forced_level >= 0 && debug.forced_level < i32(CLIPMAP_LEVELS)) {
        let fl = u32(debug.forced_level);
        if (fl < 32u) {
            occ_lo = 1u << fl;
            occ_hi = 0u;
        } else {
            occ_lo = 0u;
            occ_hi = 1u << (fl - 32u);
        }
    }
    if (!allow_bricks) {
        occ_lo = 0u;
        occ_hi = 0u;
    }

    // --- Mode 11: SDF Iso-Surface Slice (debug_spec.md §2) ---
    if (debug.mode == 11u) {
        let denom = max(dot(rd, frame.cam_fwd_player_scale.xyz), 0.05);
        let t_plane = debug.slice_plane_dist / denom;
        let p = rd * t_plane;
        let slice_voxel = max(0.001, t_plane * pixel_angle);

        // Evaluate nearest body SDF (or brick SDF if inside a brick)
        var d_val: f32 = 1e30;
        var in_solid = false;
        var body_kind: u32 = 0u;
        var body_idx: u32 = 0u;

        // Check active 2-level sparse clipmap at p first if bricks enabled
        let min_l = u32(clamp(floor(log2(max(slice_voxel * 0.875, 0.001) * 1000.0)), 0.0, 53.0));
        let k = next_populated_level(occ_lo, occ_hi, min_l);
        if (k < CLIPMAP_LEVELS) {
            let s_l = level_metas[k].rel_origin_voxel.w;
            let lk = lookup_sparse_brick_dbg(k, p);
            if (lk.state == 3u) {
                in_solid = true;
            } else if (lk.state == 4u) {
                let occ = sample_brick_occ_dbg(lk.brick_idx, lk.local_frac);
                if (occ > 0.5) {
                    in_solid = true;
                }
                if (!allow_analytical) {
                    d_val = select(s_l * 0.5, -s_l * 0.5, occ > 0.5);
                }
            }
        }
        if (d_val > 1e20) {
            for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
                let d_b = eval_body_sdf_dbg(planets[i], p, slice_voxel).x;
                if (d_b < d_val) { d_val = d_b; body_kind = 1u; body_idx = i; }
            }
            for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
                let d_b = eval_body_sdf_dbg(moons[i], p, slice_voxel).x;
                if (d_b < d_val) { d_val = d_b; body_kind = 2u; body_idx = i; }
            }
        }

        let band_scale = max(debug.slice_plane_dist * 0.08, 0.01);
        let iso = abs(fract(d_val / band_scale + 0.5) - 0.5);
        let contour = smoothstep(0.06, 0.01, iso);
        let zero_line = smoothstep(band_scale * 0.14, band_scale * 0.02, abs(d_val));
        var col = select(
            vec3<f32>(0.88, 0.18, 0.15) * (0.55 + 0.45 * exp(-abs(d_val) / (band_scale * 4.0))),
            vec3<f32>(0.14, 0.42, 0.92) * (0.45 + 0.55 * exp(-abs(d_val) / (band_scale * 5.0))),
            d_val >= 0.0,
        );
        if (in_solid) {
            col = mix(col, vec3<f32>(1.0, 0.12, 0.45), 0.45);
        }
        col = mix(col, vec3<f32>(0.05), contour * 0.45);
        col = mix(col, vec3<f32>(1.0, 1.0, 1.0), zero_line);

        if (is_probe) {
            probe_out.hit_tier = select(2u, 1u, k < CLIPMAP_LEVELS);
            probe_out.body_type_and_id = (body_kind << 30u) | body_idx;
            probe_out.level = k;
            probe_out.brick_index = 0xFFFFFFFFu;
            probe_out.primary_steps = 1u;
            probe_out.shadow_steps = 0u;
            probe_out.dda_skips = 0u;
            probe_out.bitmask_jumps = 0u;
            probe_out.hit_pos_cam_rel = p;
            probe_out.sdf_brick = d_val;
            probe_out.normal = frame.cam_fwd_player_scale.xyz;
            probe_out.sdf_exact = d_val;
            probe_out.brick_uvw = vec3<f32>(0.0);
            probe_out.octaves_evaluated = 0u;
            probe_out.body_bounds_hits = 0u;
            probe_out.primary_brick_samples = 0u;
            probe_out.primary_full_sdf_evals = 0u;
            probe_out.primary_terrain_sdf_evals = 0u;
            probe_out.normal_brick_samples = 0u;
            probe_out.normal_analytic_sdf_evals = 0u;
            probe_out.shadow_rays = 0u;
            probe_out.shadow_brick_samples = 0u;
            probe_out.shadow_analytic_sdf_evals = 0u;
            probe_out.ao_sdf_samples = 0u;
            probe_out.primary_cost = 0u;
            probe_out.exit_flags = 0u;
        }
        return vec4<f32>(col, 1.0);
    }

    // --- 1. Analytical Broadphase ---
    var nearest_star_t: f32 = 1e30;
    var hit_star_idx: u32 = 0xFFFFFFFFu;
    if (allow_analytical) {
        for (var i: u32 = 0u; i < frame.counts.x; i = i + 1u) {
            let s = stars[i];
            let dist_to_star = length(s.rel_pos_radius.xyz);
            if (2.0 * s.rel_pos_radius.w / max(dist_to_star, 1.0) < 0.75 * pixel_angle) {
                continue;
            }
            let hit = ray_sphere_intersect(s.rel_pos_radius.xyz, s.rel_pos_radius.w, rd);
            if (hit.y > 0.0) {
                let t_hit = max(0.0, hit.x);
                if (t_hit < nearest_star_t) {
                    nearest_star_t = t_hit;
                    hit_star_idx = i;
                }
            }
        }
    }

    var target_kind: u32 = 0u;
    var target_idx: u32 = 0u;
    var t_enter: f32 = 1e30;
    var t_exit: f32 = -1.0;
    var body_bounds_hits: u32 = 0u;

    for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
        let b = planets[i];
        let ang_diam = (2.0 * b.rel_pos_radius.w) / max(b.ridge_dist.w, 1.0);
        if (ang_diam < 0.75 * pixel_angle) { continue; }
        let bound_r = b.rel_pos_radius.w + b.cam_frac_1m.w * 1.05 + 16.0;
        let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, bound_r, rd);
        if (hit.y > 0.0) {
            body_bounds_hits = body_bounds_hits + 1u;
            let t0 = max(0.0, hit.x);
            if (t0 < t_enter) {
                t_enter = t0;
                t_exit = hit.y;
                target_kind = 1u;
                target_idx = i;
            }
        }
    }
    for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
        let b = moons[i];
        let ang_diam = (2.0 * b.rel_pos_radius.w) / max(b.ridge_dist.w, 1.0);
        if (ang_diam < 0.75 * pixel_angle) { continue; }
        let bound_r = b.rel_pos_radius.w + b.cam_frac_1m.w * 1.05 + 16.0;
        let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, bound_r, rd);
        if (hit.y > 0.0) {
            body_bounds_hits = body_bounds_hits + 1u;
            let t0 = max(0.0, hit.x);
            if (t0 < t_enter) {
                t_enter = t0;
                t_exit = hit.y;
                target_kind = 2u;
                target_idx = i;
            }
        }
    }

    // --- 2. Ray-March Traversal with Full Telemetry Counters ---
    var hit_surface = false;
    var hit_tier: u32 = 0u; // 0=Miss, 1=Brick, 2=Analytical
    var t_hit: f32 = 1e30;
    var hit_brick_idx: u32 = 0xFFFFFFFFu;
    var hit_voxel_idx: u32 = 0u;
    var hit_level: u32 = CLIPMAP_LEVELS;
    var hit_brick_uvw = vec3<f32>(0.0);
    var hit_brick_sdf: f32 = 0.0;
    var hit_toroidal_slot = vec3<u32>(1u);
    var crossed_level_bound = false;

    var primary_steps: u32 = 0u;
    var shadow_steps: u32 = 0u;
    var dda_skips: u32 = 0u;
    var bitmask_jumps: u32 = 0u;
    var primary_brick_samples: u32 = 0u;
    var primary_full_sdf_evals: u32 = 0u;
    var primary_terrain_sdf_evals: u32 = 0u;
    var normal_brick_samples: u32 = 0u;
    var normal_analytic_sdf_evals: u32 = 0u;
    var shadow_rays: u32 = 0u;
    var shadow_brick_samples: u32 = 0u;
    var shadow_analytic_sdf_evals: u32 = 0u;
    var ao_sdf_samples: u32 = 0u;
    var primary_cost: u32 = 0u;
    var exit_flags: u32 = 0u; // bit 0 = cost budget; bit 1 = outer iteration cap
    var prev_level: u32 = CLIPMAP_LEVELS;

    if (target_kind != 0u && t_enter < nearest_star_t && (allow_bricks || allow_analytical)) {
        var target_body: BodyGpu;
        if (target_kind == 1u) { target_body = planets[target_idx]; } else { target_body = moons[target_idx]; }
        let body_radius = target_body.rel_pos_radius.w;
        let max_h = target_body.cam_frac_1m.w;
        let max_shell = max_h * 0.92 + 4.0;
        var t = t_enter;
        var cost: u32 = 0u;
        var min_d: f32 = 1e30;
        var min_eps: f32 = 1.0;
        var min_t: f32 = t_enter;
        var min_brick_idx: u32 = 0xFFFFFFFFu;
        var min_level: u32 = CLIPMAP_LEVELS;
        var min_tier: u32 = 2u;
        var prev_t: f32 = t_enter;
        var prev_d: f32 = 1e30;
        var prev_was_analytic = false;
        var air_clearance: f32 = 0.0;

        for (var iter: u32 = 0u; iter < 300u; iter = iter + 1u) {
            if (cost >= 720u) {
                exit_flags = exit_flags | 1u;
                break;
            }
            if (t > t_exit || t > nearest_star_t) { break; }
            primary_steps = primary_steps + 1u;

            let p = rd * t;
            let d_sph = precise_sphere_sdf(target_body, p);
            let r_dot = dot(rd, p - target_body.rel_pos_radius.xyz);
            if (d_sph > max_shell && r_dot > 0.0) {
                break;
            }

            // Exact True <= 1 px/sample LOD formula (Spec v0.3 §2.4): step_7(L) = 8/7 * s(L) <= t * pixel_angle
            let target_voxel = max(0.001, t * pixel_angle * 0.875);
            let cheb = max(abs(p.x), max(abs(p.y), abs(p.z)));
            let min_s = max(target_voxel, cheb * (1.0 / 2900.0));
            let min_l = select(
                u32(clamp(floor(log2(min_s * 1000.0)), 0.0, 53.0)),
                u32(clamp(debug.forced_level, 0, 53)),
                debug.forced_level >= 0,
            );
            let eps = max(0.0005, target_voxel * 0.55);

            var k = next_populated_level(occ_lo, occ_hi, min_l);
            var handled_by_clipmap = false;
            var in_any_clipmap = false;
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
                    if (k != prev_level) {
                        if (prev_level < CLIPMAP_LEVELS) {
                            crossed_level_bound = true;
                        }
                        prev_level = k;
                        bitmask_jumps = bitmask_jumps + 1u;
                    }
                    let page_c = vec3<u32>(floor(rel / p_l));
                    let tp = (page_c + lmeta.origin_mod.xyz) & vec3<u32>(63u);
                    let page_val = page_grids[k * PAGE_SLOTS_PER_LEVEL + tp.z * 4096u + tp.y * 64u + tp.x];

                    if (page_val == GPU_PAGE_EMPTY) {
                        // L1 Macro-Page DDA: leap 64 voxels per step through verified empty space
                        var t_cur = t;
                        for (var dda: u32 = 0u; dda < 16u; dda = dda + 1u) {
                            let rel_c = rd * t_cur - lmeta.rel_origin_voxel.xyz;
                            if (any(rel_c < vec3<f32>(0.0)) || any(rel_c >= vec3<f32>(grid_span))) {
                                break;
                            }
                            let pc = vec3<u32>(floor(rel_c / p_l));
                            let tpc = (pc + lmeta.origin_mod.xyz) & vec3<u32>(63u);
                            if (page_grids[k * PAGE_SLOTS_PER_LEVEL + tpc.z * 4096u + tpc.y * 64u + tpc.x] != GPU_PAGE_EMPTY) {
                                break;
                            }
                            let local_in_page = rel_c - vec3<f32>(pc) * p_l;
                            t_cur = t_cur + cell_exit_distance(local_in_page, rd, p_l) + max(s_l * 0.20, 1e-4);
                            dda_skips = dda_skips + 1u;
                            cost = cost + 1u;
                            if (t_cur > t_exit || cost >= 720u) {
                                break;
                            }
                        }
                        t = t_cur;
                        prev_was_analytic = false;
                        air_clearance = 0.0;
                        handled_by_clipmap = true;
                        break;
                    } else if (page_val == GPU_PAGE_SOLID) {
                        if (!saw_solid) {
                            saw_solid = true;
                            solid_level = k;
                        }
                    } else if (page_val >= GPU_PAGE_SUB_OFFSET) {
                        let sub_idx = page_val - GPU_PAGE_SUB_OFFSET;
                        let page_min = lmeta.rel_origin_voxel.xyz + vec3<f32>(page_c) * p_l;
                        let in_page = p - page_min;
                        let cell_c = min(vec3<u32>(floor(in_page / b_l)), vec3<u32>(7u));
                        let cell_idx = cell_c.z * 64u + cell_c.y * 8u + cell_c.x;
                        let cell_val = sub_pages[sub_idx * SUB_PAGE_SLOTS + cell_idx];

                        if (cell_val == GPU_CELL_EMPTY) {
                            // L2 Brick DDA inside this sub-page: leap 8 voxels per step
                            var t_cur = t;
                            for (var dda: u32 = 0u; dda < 12u; dda = dda + 1u) {
                                let ip = rd * t_cur - page_min;
                                if (any(ip < vec3<f32>(0.0)) || any(ip >= vec3<f32>(p_l))) {
                                    break;
                                }
                                let cc = min(vec3<u32>(floor(ip / b_l)), vec3<u32>(7u));
                                let cidx = cc.z * 64u + cc.y * 8u + cc.x;
                                if (sub_pages[sub_idx * SUB_PAGE_SLOTS + cidx] != GPU_CELL_EMPTY) {
                                    break;
                                }
                                let local_in_cell = ip - vec3<f32>(cc) * b_l;
                                t_cur = t_cur + cell_exit_distance(local_in_cell, rd, b_l) + max(s_l * 0.05, 1e-4);
                                dda_skips = dda_skips + 1u;
                                cost = cost + 1u;
                                if (t_cur > t_exit || cost >= 720u) {
                                    break;
                                }
                            }
                            t = t_cur;
                            prev_was_analytic = false;
                            air_clearance = 0.0;
                            handled_by_clipmap = true;
                            break;
                        } else if (cell_val == GPU_CELL_SOLID) {
                            if (!saw_solid) {
                                saw_solid = true;
                                solid_level = k;
                            }
                        } else if (cell_val >= GPU_CELL_BRICK_OFFSET && cell_val < GPU_CELL_UNBAKED_FLAG) {
                            let brick_idx = cell_val - GPU_CELL_BRICK_OFFSET;
                            let cell_min = page_min + vec3<f32>(cell_c) * b_l;
                            let inv_bl = 1.0 / b_l;
                            let br = march_brick_bitmask_dbg(
                                brick_idx,
                                cell_min,
                                b_l,
                                s_l,
                                vec3<f32>(0.0),
                                rd,
                                t,
                                min(t_exit, nearest_star_t),
                                0.0,
                            );
                            cost = cost + br.steps * 2u;
                            primary_brick_samples = primary_brick_samples + br.steps;
                            if (br.hit) {
                                hit_surface = true;
                                hit_tier = 1u;
                                t_hit = br.t_out;
                                hit_brick_idx = brick_idx;
                                hit_voxel_idx = br.voxel_idx;
                                hit_level = k;
                                hit_brick_uvw = clamp((rd * br.t_out - cell_min) * inv_bl, vec3<f32>(0.0), vec3<f32>(1.0));
                                hit_brick_sdf = 0.0;
                                hit_toroidal_slot = tp;
                                handled_by_clipmap = true;
                                break;
                            }
                            t = br.t_out;
                            prev_was_analytic = false;
                            air_clearance = 0.0;
                            handled_by_clipmap = true;
                            break;
                        }
                    }
                }
                if (debug.forced_level >= 0) { break; }
                k = next_populated_level(occ_lo, occ_hi, k + 1u);
            }

            if (hit_surface) { break; }

            // Brick-Only World Access (Spec v0.3 §2.6): analytical SDF runs ONLY outside active clipmaps!
            if (!handled_by_clipmap) {
                if (in_any_clipmap || !allow_analytical) {
                    if (saw_solid) {
                        hit_surface = true;
                        hit_tier = select(1u, min_tier, min_d < 1e20);
                        t_hit = select(t, min_t, min_d < 1e20);
                        hit_brick_idx = min_brick_idx;
                        hit_level = select(solid_level, min_level, min_d < 1e20);
                        break;
                    }
                    cost = cost + 4u;
                    t = t + max(target_voxel * 12.0, 0.25);
                    prev_was_analytic = false;
                    air_clearance = 0.0;
                    continue;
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
                        d = eval_target_terrain_only_dbg(target_kind, target_idx, p, eval_voxel);
                        primary_terrain_sdf_evals = primary_terrain_sdf_evals + 1u;
                    } else {
                        cost = cost + 6u;
                        d = eval_body_sdf_dbg(target_body, p, eval_voxel).x;
                        primary_full_sdf_evals = primary_full_sdf_evals + 1u;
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
                                let dm = eval_body_sdf_dbg(target_body, rd * tm, max(0.001, tm * pixel_angle)).x;
                                primary_full_sdf_evals = primary_full_sdf_evals + 1u;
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
                        hit_tier = 2u;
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
                        min_tier = 2u;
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

        primary_cost = cost;
        if (primary_steps >= 300u && !hit_surface && (exit_flags & 1u) == 0u) {
            exit_flags = exit_flags | 2u;
        }

        if (!hit_surface && min_d < min_eps * 3.5) {
            hit_surface = true;
            hit_tier = min_tier;
            t_hit = min_t;
            hit_brick_idx = min_brick_idx;
            hit_level = min_level;
        }
    }

    // --- 3. Star Hit ---
    if (hit_star_idx != 0xFFFFFFFFu && (!hit_surface || nearest_star_t < t_hit)) {
        let s = stars[hit_star_idx];
        let hit_p = rd * nearest_star_t;
        let n = normalize(hit_p - s.rel_pos_radius.xyz);
        let ndotv = max(dot(n, -rd), 0.0);
        let limb = 0.42 + 0.58 * pow(ndotv, 0.55);
        var col = s.color_lum.rgb * (s.color_lum.w * 4.5 * limb);

        if (debug.mode == 1u) { col = vec3<f32>(0.98, 0.72, 0.20); }
        else if (debug.mode == 3u) { col = vec3<f32>(0.95, 0.62, 0.14); }
        else if (debug.mode == 4u) { col = turbo_heatmap(f32(primary_steps) / debug.heatmap_max); }
        else if (debug.mode == 5u) { col = turbo_heatmap(0.0); }
        else if (debug.mode == 6u) { col = turbo_heatmap(f32(dda_skips) / debug.heatmap_max); }
        else if (debug.mode == 7u) { col = turbo_heatmap(f32(bitmask_jumps) / min(debug.heatmap_max, 16.0)); }
        else if (debug.mode == 8u) { col = n * 0.5 + 0.5; }
        else if (debug.mode == 13u) { col = s.color_lum.rgb; }
        else if (debug.mode == 24u) { col = turbo_heatmap(0.0); }
        else if (debug.mode == 25u) { col = turbo_heatmap(0.0); }
        else if (debug.mode == 26u) { col = turbo_heatmap(0.0); }

        if (is_probe) {
            probe_out.hit_tier = 2u;
            probe_out.body_type_and_id = hit_star_idx; // upper 2 bits = 0 (Star)
            probe_out.level = CLIPMAP_LEVELS;
            probe_out.brick_index = 0xFFFFFFFFu;
            probe_out.primary_steps = primary_steps;
            probe_out.shadow_steps = 0u;
            probe_out.dda_skips = dda_skips;
            probe_out.bitmask_jumps = bitmask_jumps;
            probe_out.hit_pos_cam_rel = hit_p;
            probe_out.sdf_brick = 0.0;
            probe_out.normal = n;
            probe_out.sdf_exact = 0.0;
            probe_out.brick_uvw = vec3<f32>(0.0);
            probe_out.octaves_evaluated = 0u;
            probe_out.body_bounds_hits = body_bounds_hits;
            probe_out.primary_brick_samples = primary_brick_samples;
            probe_out.primary_full_sdf_evals = primary_full_sdf_evals;
            probe_out.primary_terrain_sdf_evals = primary_terrain_sdf_evals;
            probe_out.normal_brick_samples = normal_brick_samples;
            probe_out.normal_analytic_sdf_evals = normal_analytic_sdf_evals;
            probe_out.shadow_rays = shadow_rays;
            probe_out.shadow_brick_samples = shadow_brick_samples;
            probe_out.shadow_analytic_sdf_evals = shadow_analytic_sdf_evals;
            probe_out.ao_sdf_samples = ao_sdf_samples;
            probe_out.primary_cost = primary_cost;
            probe_out.exit_flags = exit_flags;
        }
        return vec4<f32>(col, 1.0);
    }

    // --- 4. Planet / Moon Surface Hit & View Mode Evaluation ---
    var out_col = deep_space_backdrop(rd);

    if (hit_surface) {
        let hit_p = rd * t_hit;
        let hit_voxel = max(0.001, t_hit * pixel_angle);
        var body: BodyGpu;
        if (target_kind == 1u) { body = planets[target_idx]; } else { body = moons[target_idx]; }

        let normal_result = estimate_normal_dbg(target_kind, target_idx, hit_p, hit_voxel, hit_brick_idx, hit_voxel_idx, hit_level);
        let normal = normal_result.normal;
        normal_brick_samples = normal_result.brick_samples;
        normal_analytic_sdf_evals = normal_result.analytic_sdf_evals;
        let mat = evaluate_body_material(body, hit_p, normal, hit_voxel, t_hit);
        let albedo = mat.albedo;

        // Evaluate exact SDF + octave stats when needed for mode 10, overlay bit 8, or probe
        var exact_info = vec3<f32>(0.0, 0.0, 1.0);
        let need_exact = debug.mode == 10u || (debug.overlay_flags & (1u << 8u)) != 0u || is_probe;
        if (need_exact) {
            let eval_s = select(hit_voxel, level_metas[hit_level].rel_origin_voxel.w, hit_level < CLIPMAP_LEVELS);
            exact_info = eval_body_sdf_dbg(body, hit_p, eval_s);
        }

        // Compute lighting/shadows/AO for Final Lit & Shading modes (0, 5, 14, 15, 16, 17)
        let need_lighting = debug.mode == 0u || debug.mode == 5u || debug.mode == 14u
            || debug.mode == 15u || debug.mode == 16u || debug.mode == 17u || is_probe;
        var direct_white = vec3<f32>(0.0);
        var direct_lit = vec3<f32>(0.0);
        var primary_shadow: f32 = 1.0;
        var ao: f32 = 1.0;

        if (need_lighting) {
            let ao_result = compute_sdf_ao_dbg(target_kind, target_idx, hit_p, normal, hit_voxel, occ_lo, occ_hi);
            ao = ao_result.x;
            ao_sdf_samples = u32(ao_result.y);
            let star_count = min(frame.counts.x, 2u);
            for (var si: u32 = 0u; si < star_count; si = si + 1u) {
                let s = stars[si];
                let to_star = s.rel_pos_radius.xyz - hit_p;
                let star_dist = max(length(to_star), 1.0);
                let light_dir = to_star / star_dist;
                let ndotl = max(dot(normal, light_dir), 0.0);

                var sh_res = vec4<f32>(1.0, 0.0, 0.0, 0.0);
                if (ndotl > 0.015) {
                    shadow_rays = shadow_rays + 1u;
                    sh_res = trace_shadow_dbg(
                        hit_p + normal * max(hit_voxel * 4.0, 0.0015),
                        light_dir,
                        star_dist,
                        target_kind,
                        target_idx,
                        hit_voxel,
                        occ_lo,
                        occ_hi,
                    );
                }
                shadow_steps = shadow_steps + u32(sh_res.y);
                shadow_brick_samples = shadow_brick_samples + u32(sh_res.z);
                shadow_analytic_sdf_evals = shadow_analytic_sdf_evals + u32(sh_res.w);
                if (si == 0u) { primary_shadow = sh_res.x; }

                let half_vec = normalize(light_dir - rd);
                let shininess = mix(14.0, 180.0, clamp(1.0 - mat.roughness, 0.0, 1.0));
                let spec = pow(max(dot(normal, half_vec), 0.0), shininess) * mat.spec_strength * select(1.0, 0.52, mat.is_water > 0.5);
                let sun_rad = s.color_lum.rgb * (s.color_lum.w * 1.85);
                direct_white = direct_white + sun_rad * (vec3<f32>(ndotl) + vec3<f32>(spec)) * sh_res.x;
                direct_lit = direct_lit + sun_rad * (albedo * ndotl + vec3<f32>(spec)) * sh_res.x;
            }
        }

        // Dispatch full-screen view mode (0..26, debug_spec.md §2)
        if (debug.mode == 0u || debug.mode == 17u) {
            let ambient = albedo * vec3<f32>(0.022, 0.026, 0.036) * ao;
            out_col = apply_atmosphere_body_dbg(direct_lit + ambient, rd, t_hit, true, body);
        } else if (debug.mode == 1u) {
            // Mode 1: LOD Level Map
            out_col = select(vec3<f32>(0.24, 0.36, 0.56), level_color(hit_level), hit_tier == 1u);
        } else if (debug.mode == 2u) {
            // Mode 2: Pixel-to-Sample Ratio — True <= 1 px/sample target (step_7 = 8/7 * s(L))
            // [0.50, 1.00] px/sample = pure ideal GREEN; >1.0 = BLUE (under-sampled); <0.5 = RED (over-sampled)
            let s_val = select(hit_voxel * 0.875, level_metas[hit_level].rel_origin_voxel.w, hit_tier == 1u && hit_level < CLIPMAP_LEVELS);
            let step7 = s_val * (8.0 / 7.0);
            let ratio = step7 / max(t_hit * pixel_angle, 1e-6);
            let log_err = select(
                select(log2(max(ratio, 1e-4)), 0.0, ratio >= 0.50 && ratio <= 1.00),
                log2(max(ratio * 2.0, 1e-4)),
                ratio < 0.50,
            );
            out_col = diverging_ratio_color(log_err);
        } else if (debug.mode == 3u) {
            // Mode 3: Render Tier Split (Tier 1 Bricks = Cyan, Tier 2 Analytical = Amber)
            out_col = select(vec3<f32>(0.95, 0.62, 0.14), vec3<f32>(0.12, 0.86, 0.78), hit_tier == 1u);
        } else if (debug.mode == 4u) {
            out_col = turbo_heatmap(f32(primary_steps) / debug.heatmap_max);
        } else if (debug.mode == 5u) {
            out_col = turbo_heatmap(f32(shadow_steps) / max(debug.heatmap_max * 0.25, 1.0));
        } else if (debug.mode == 6u) {
            out_col = turbo_heatmap(f32(dda_skips) / debug.heatmap_max);
        } else if (debug.mode == 7u) {
            out_col = turbo_heatmap(f32(bitmask_jumps) / min(debug.heatmap_max, 12.0));
        } else if (debug.mode == 24u) {
            out_col = turbo_heatmap(f32(primary_brick_samples) / debug.heatmap_max);
        } else if (debug.mode == 25u) {
            out_col = turbo_heatmap(f32(primary_full_sdf_evals) / debug.heatmap_max);
        } else if (debug.mode == 26u) {
            out_col = turbo_heatmap(f32(primary_terrain_sdf_evals) / debug.heatmap_max);
        } else if (debug.mode == 8u) {
            out_col = normal * 0.5 + 0.5;
        } else if (debug.mode == 9u) {
            out_col = select(vec3<f32>(0.14, 0.14, 0.18), hit_brick_uvw, hit_tier == 1u);
        } else if (debug.mode == 10u) {
            // Mode 10: Brick vs. Exact SDF Error
            if (hit_tier == 1u && hit_level < CLIPMAP_LEVELS) {
                let s_l = level_metas[hit_level].rel_origin_voxel.w;
                let err = abs(exact_info.x - hit_brick_sdf) / max(s_l * 0.5, 1e-5);
                out_col = turbo_heatmap(err / max(debug.heatmap_max * 0.05, 0.5));
            } else {
                out_col = vec3<f32>(0.08, 0.09, 0.12);
            }
        } else if (debug.mode == 12u) {
            // Mode 12: Slope & Altitude Inputs
            let max_h = max(body.cam_frac_1m.w, 1.0);
            let alt_n = clamp((precise_sphere_sdf(body, hit_p) / max_h) * 0.5 + 0.5, 0.0, 1.0);
            let radial_up = normalize(hit_p - body.rel_pos_radius.xyz);
            let slope_dot = clamp(dot(normal, radial_up), 0.0, 1.0);
            out_col = vec3<f32>(alt_n, slope_dot, 0.0);
        } else if (debug.mode == 13u) {
            out_col = albedo;
        } else if (debug.mode == 14u) {
            out_col = direct_white;
        } else if (debug.mode == 15u) {
            out_col = vec3<f32>(primary_shadow);
        } else if (debug.mode == 16u) {
            out_col = vec3<f32>(ao);
        } else if (debug.mode == 18u) {
            // Mode 18: ProcGen Macro Layers (Ocean bathymetry, Coastline, Continents, Mountain Ranges, Islands, Gas Bands)
            let max_h = max(body.cam_frac_1m.w, 1.0);
            let d_sph = precise_sphere_sdf(body, hit_p);
            let ocean_lvl = body.ocean_params.x;
            let alt_rel = (d_sph - ocean_lvl) / max_h;
            if (body.meta_u32.w == 5u) {
                let dir = normalize(hit_p - body.rel_pos_radius.xyz);
                let bw = 0.5 + 0.5 * sin(dir.y * 14.0 * 3.14159265);
                out_col = mix(vec3<f32>(0.10, 0.35, 0.90), vec3<f32>(0.98, 0.65, 0.15), bw);
            } else if (abs(alt_rel) < 0.012) {
                out_col = vec3<f32>(0.0, 0.98, 1.0); // crisp coastline contour
            } else if (alt_rel < 0.0) {
                let depth_t = clamp(-alt_rel / 0.35, 0.0, 1.0);
                out_col = mix(vec3<f32>(0.06, 0.58, 0.78), vec3<f32>(0.03, 0.09, 0.32), depth_t);
            } else {
                let macro_res = eval_macro_layers_gpu(body, hit_p, max(hit_voxel, 16.0));
                let is_island = macro_res.y < -0.02;
                if (is_island) {
                    out_col = mix(vec3<f32>(0.95, 0.85, 0.12), vec3<f32>(1.0, 0.45, 0.05), clamp(alt_rel * 2.5, 0.0, 1.0));
                } else if (alt_rel < 0.34) {
                    out_col = mix(vec3<f32>(0.18, 0.68, 0.34), vec3<f32>(0.68, 0.72, 0.24), alt_rel / 0.34);
                } else {
                    out_col = mix(vec3<f32>(0.92, 0.46, 0.12), vec3<f32>(0.96, 0.12, 0.18), clamp((alt_rel - 0.34) / 0.50, 0.0, 1.0));
                }
            }
            let r_up = body_radial_up(body, hit_p);
            out_col = out_col * (0.72 + 0.28 * max(dot(normal, r_up), 0.0));
        } else if (debug.mode == 19u) {
            // Mode 19: ProcGen Nested Biomes (Color-coded 6 Weighted Biomes + Lakes + Ocean)
            let max_h = max(body.cam_frac_1m.w, 1.0);
            let d_sph = precise_sphere_sdf(body, hit_p);
            let ocean_lvl = body.ocean_params.x;
            let ocean_frac = body.ocean_params.y;
            let wetness = body.ocean_params.z;
            let ice_frac = body.ocean_params.w;
            let flora_density = body.biome_params.y;
            let dune_frac = body.biome_params.z;
            let r_up = body_radial_up(body, hit_p);
            let slope = clamp(1.0 - max(dot(normal, r_up), 0.0), 0.0, 1.0);
            let alt_rel = (d_sph - ocean_lvl) / max_h;
            let lat = abs(r_up.y);
            var is_oc_dbg = false;
            if (wetness > 0.15 && ocean_frac > 0.02) {
                if (d_sph <= ocean_lvl + 0.35) {
                    is_oc_dbg = true;
                } else if (hit_voxel > 20.0) {
                    is_oc_dbg = eval_macro_layers_gpu(body, hit_p, max(hit_voxel, 16.0)).x <= ocean_lvl + max_h * 0.012;
                }
            }
            if (body.meta_u32.w == 5u) {
                out_col = vec3<f32>(0.42, 0.28, 0.88);
            } else if (is_oc_dbg) {
                out_col = vec3<f32>(0.06, 0.16, 0.42); // Ocean
            } else if (d_sph < ocean_lvl + max_h * 0.008) {
                out_col = vec3<f32>(0.48, 0.26, 0.18); // Dry Ocean Basin
            } else {
                let nb = eval_nested_biome(body, hit_p, alt_rel, lat);
                let temp_l2 = nb.x;
                let moist_l2 = nb.y;
                let sub_veg_l3 = nb.z;
                let rock_cl_l4 = nb.w;
                let ice_line = 0.94 - ice_frac * 0.62;
                let glacier_raw = smoothstep(ice_line - 0.10, ice_line + 0.08, lat + max(alt_rel, 0.0) * 0.55)
                    + select(0.0, 0.85 * ice_frac, ice_frac > 0.65);
                let w_glacier = clamp(glacier_raw, 0.0, 1.0) * smoothstep(0.02, 0.12, ice_frac);
                let w_alpine = clamp(smoothstep(0.42, 0.72, alt_rel) + smoothstep(0.42, 0.76, slope) * 0.85 + smoothstep(0.76, 0.96, rock_cl_l4) * 0.25, 0.0, 1.0);
                let veg_avail = flora_density * smoothstep(0.004, 0.020, alt_rel) * (1.0 - w_glacier) * (1.0 - smoothstep(0.45, 0.74, slope));
                let w_meadow = veg_avail * (0.45 + 0.55 * sub_veg_l3) * smoothstep(0.22, 0.58, temp_l2) * smoothstep(0.25, 0.62, moist_l2);
                let w_forest = veg_avail * smoothstep(0.32, 0.78, sub_veg_l3) * smoothstep(0.15, 0.45, temp_l2) * (1.0 - smoothstep(0.68, 0.92, temp_l2)) * smoothstep(0.42, 0.78, moist_l2);
                let w_savanna = veg_avail * smoothstep(0.48, 0.85, temp_l2) * (1.0 - smoothstep(0.35, 0.72, moist_l2));
                let w_arid = clamp((1.0 - moist_l2) * (0.35 + 0.65 * temp_l2) * (0.25 + 0.90 * dune_frac), 0.0, 1.0) * (1.0 - w_glacier);
                let w_plain = 0.22;
                let wm = w_meadow * w_meadow * 3.0;
                let wf = w_forest * w_forest * 3.4;
                let ws = w_savanna * w_savanna * 2.4;
                let wa = w_arid * w_arid * 2.0;
                let wr = w_alpine * w_alpine * 2.2;
                let wg = w_glacier * w_glacier * 3.6;
                let wp = w_plain * 0.18;
                let num = vec3<f32>(0.55, 0.52, 0.42) * wp
                    + vec3<f32>(0.20, 0.86, 0.56) * wm
                    + vec3<f32>(0.04, 0.40, 0.22) * wf
                    + vec3<f32>(0.92, 0.72, 0.10) * ws
                    + vec3<f32>(0.98, 0.44, 0.08) * wa
                    + vec3<f32>(0.54, 0.58, 0.66) * wr
                    + vec3<f32>(0.84, 0.96, 1.00) * wg;
                let den = max(wp + wm + wf + ws + wa + wr + wg, 1e-4);
                out_col = num / den;
                if (hit_voxel < 25000.0 && body.ridge_dist.w < 1.5e9) {
                    let n_lake = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + hit_p, 14u, 1.0 / 16384.0, body.meta_u32.x + 388u);
                    let lake_m = smoothstep(-0.52, -0.70, n_lake) * (1.0 - smoothstep(0.25, 0.50, slope));
                    if (lake_m > 0.05) {
                        out_col = mix(out_col, select(vec3<f32>(0.82, 0.78, 0.66), vec3<f32>(0.15, 0.42, 0.96), wetness > 0.5), lake_m);
                    }
                }
            }
            out_col = out_col * (0.76 + 0.24 * max(dot(normal, r_up), 0.0));
        } else if (debug.mode == 20u) {
            // Mode 20: ProcGen Climate & Nested Cluster Fields (R=Temp L2, G=Sub-Biome Veg/Grove L3, B=Rock Cluster L4)
            let max_h = max(body.cam_frac_1m.w, 1.0);
            let d_sph = precise_sphere_sdf(body, hit_p);
            let r_up = body_radial_up(body, hit_p);
            let alt_rel = (d_sph - body.ocean_params.x) / max_h;
            let nb = eval_nested_biome(body, hit_p, alt_rel, abs(r_up.y));
            out_col = vec3<f32>(nb.x, nb.z, nb.w);
        } else if (debug.mode == 21u) {
            // Mode 21: ProcGen Prop Class IDs (1=Trunk, 2=Branch, 3=Canopy, 4=Boulder, 5=Bush, 6=Cobble, 7=Pinecone, 8=Pebble, 9=Pellet, 10=Grass, 11=Gravel)
            let d_sph = precise_sphere_sdf(body, hit_p);
            let r_up = body_radial_up(body, hit_p);
            let pr = evaluate_prop_class_at_hit(body, hit_p, d_sph, hit_voxel);
            let pid = pr.x;
            let pvar = pr.y;
            let shade = 0.65 + 0.35 * max(dot(normal, r_up), 0.0);
            if (pid < 0.5) {
                out_col = vec3<f32>(0.16, 0.17, 0.20) * shade; // Base terrain
            } else if (pid < 1.5) {
                out_col = vec3<f32>(0.55, 0.27, 0.08) * shade; // 1: Tree Trunk (brown)
            } else if (pid < 2.5) {
                out_col = vec3<f32>(1.00, 0.55, 0.00) * shade; // 2: Tree Branch (bright orange)
            } else if (pid < 3.5) {
                out_col = vec3<f32>(0.12, 0.84, 0.32) * shade; // 3: Tree Canopy (vivid green)
            } else if (pid < 4.5) {
                out_col = vec3<f32>(0.94, 0.22, 0.64) * shade; // 4: Boulder (hot magenta)
            } else if (pid < 5.5) {
                out_col = vec3<f32>(0.64, 0.92, 0.16) * shade; // 5: Bush/Shrub (lime)
            } else if (pid < 6.5) {
                out_col = vec3<f32>(0.98, 0.88, 0.18) * shade; // 6: Cobble (yellow)
            } else if (pid < 7.5) {
                out_col = vec3<f32>(0.94, 0.18, 0.22) * shade; // 7: Pinecone/Leaf (red)
            } else if (pid < 8.5) {
                out_col = vec3<f32>(0.06, 0.82, 0.96) * shade; // 8: Pebble/Acorn (cyan)
            } else if (pid < 9.5) {
                out_col = vec3<f32>(0.68, 0.32, 0.98) * shade; // 9: Pellet (violet)
            } else if (pid < 10.5) {
                out_col = mix(vec3<f32>(0.04, 0.42, 0.22), vec3<f32>(0.35, 1.00, 0.55), clamp(pvar, 0.0, 1.0)); // 10: Grass Blade
            } else {
                out_col = vec3<f32>(0.98, 0.98, 1.00) * shade; // 11: Gravel (white)
            }
        } else if (debug.mode == 22u) {
            // Mode 22: ProcGen Terrain Slope (0..55 deg Turbo) + Elevation Contours
            let r_up = body_radial_up(body, hit_p);
            let slope_deg = acos(clamp(dot(normal, r_up), 0.0, 1.0)) * 57.29578;
            var sc = turbo_heatmap(clamp(slope_deg / 55.0, 0.0, 1.0));
            let d_sph = precise_sphere_sdf(body, hit_p);
            let contour_step = select(max(body.cam_frac_1m.w * 0.04, 10.0), 4.0, hit_voxel < 1.5);
            let c_frac = fract(d_sph / contour_step);
            if (c_frac < 0.04 || c_frac > 0.96) {
                sc = mix(sc, vec3<f32>(1.0), 0.45);
            }
            out_col = sc;
        } else if (debug.mode == 23u) {
            // Mode 23: ProcGen Active Layer LOD (Finest pixel_layer_weight-activated tier across all 22 spans)
            let spans = array<f32, 16>(
                5000000.0, 1000000.0, 500000.0, 50000.0, 20000.0, 5000.0, 120.0, 12.0,
                1.4, 3.0, 0.45, 0.25, 0.09, 0.032, 0.012, 0.0085
            );
            var finest: f32 = 0.0;
            for (var li: u32 = 0u; li < 16u; li = li + 1u) {
                if (pixel_layer_weight(spans[li], hit_voxel) > 0.25) {
                    finest = f32(li + 1u);
                }
            }
            out_col = turbo_heatmap(finest / 16.0);
        }

        // --- 5. Composable 3D Overlays (Bits 0, 1, 2, 3, 4, 8; debug_spec.md §3) ---
        if (debug.overlay_flags != 0u) {
            // BIT 0: Brick Grid Wireframe
            if ((debug.overlay_flags & 1u) != 0u && hit_tier == 1u) {
                let d_edge = min(hit_brick_uvw, vec3<f32>(1.0) - hit_brick_uvw);
                let c_xy = max(d_edge.x, d_edge.y);
                let c_xz = max(d_edge.x, d_edge.z);
                let c_yz = max(d_edge.y, d_edge.z);
                let edge_dist = min(c_xy, min(c_xz, c_yz));
                if (edge_dist < 0.032) {
                    out_col = mix(out_col, vec3<f32>(1.0, 0.94, 0.25), 0.85);
                }
            }

            // BIT 1: Clipmap Level Boundaries (64^3 macro-page span)
            if ((debug.overlay_flags & (1u << 1u)) != 0u && hit_level < CLIPMAP_LEVELS) {
                let lmeta = level_metas[hit_level];
                let p_l = lmeta.rel_origin_voxel.w * 64.0;
                let span = p_l * 64.0;
                let rel = hit_p - lmeta.rel_origin_voxel.xyz;
                let margin = min(rel, vec3<f32>(span) - rel);
                let m = min(margin.x, min(margin.y, margin.z));
                if (m < p_l * 0.25 || crossed_level_bound) {
                    out_col = mix(out_col, level_color(hit_level), 0.72);
                }
            }

            // BIT 2: Toroidal Wrap Seams (64^3 L1 macro-page ring wrap)
            if ((debug.overlay_flags & (1u << 2u)) != 0u && hit_tier == 1u) {
                let on_x = hit_toroidal_slot.x == 0u && hit_brick_uvw.x < 0.12;
                let on_y = hit_toroidal_slot.y == 0u && hit_brick_uvw.y < 0.12;
                let on_z = hit_toroidal_slot.z == 0u && hit_brick_uvw.z < 0.12;
                if (on_x || on_y || on_z) {
                    out_col = mix(out_col, vec3<f32>(1.0, 0.12, 0.88), 0.9);
                }
            }

            // BIT 3: Dirty / Recently Baked Bricks (30-frame cyan fade)
            if ((debug.overlay_flags & (1u << 3u)) != 0u && hit_brick_idx < ATLAS_MAX_BRICKS) {
                let bake_f = brick_bake_frame[hit_brick_idx];
                if (bake_f > 0u && debug.frame_index >= bake_f) {
                    let age = debug.frame_index - bake_f;
                    if (age < 30u) {
                        let k_fade = 1.0 - f32(age) / 30.0;
                        out_col = mix(out_col, vec3<f32>(0.05, 0.98, 1.0), k_fade * 0.8);
                    }
                }
            }

            // BIT 4: Precision Split Cell Grid (1m CPU integer split boundaries)
            if ((debug.overlay_flags & (1u << 4u)) != 0u && body.ridge_dist.w < 1.5e9) {
                let frac_1m = fract(body.cam_frac_1m.xyz + hit_p);
                let de = min(frac_1m, vec3<f32>(1.0) - frac_1m);
                let line_w = clamp(hit_voxel * 0.18, 0.008, 0.06);
                let on_cell = min(max(de.x, de.y), min(max(de.x, de.z), max(de.y, de.z))) < line_w;
                if (on_cell) {
                    out_col = mix(out_col, vec3<f32>(0.25, 1.0, 0.32), 0.85);
                }
            }

            // BIT 8: Octave Cutoff Contour (wavelength in smooth fade band [2*s(L), 4*s(L)])
            if ((debug.overlay_flags & (1u << 8u)) != 0u) {
                if (exact_info.z > 0.05 && exact_info.z < 0.95) {
                    let band = 1.0 - abs(exact_info.z - 0.5) * 2.0;
                    out_col = mix(out_col, vec3<f32>(1.0, 0.52, 0.08), band * 0.78);
                }
            }
        }

        if (is_probe) {
            probe_out.hit_tier = hit_tier;
            probe_out.body_type_and_id = (target_kind << 30u) | target_idx;
            probe_out.level = hit_level;
            probe_out.brick_index = hit_brick_idx;
            probe_out.primary_steps = primary_steps;
            probe_out.shadow_steps = shadow_steps;
            probe_out.dda_skips = dda_skips;
            probe_out.bitmask_jumps = bitmask_jumps;
            probe_out.hit_pos_cam_rel = hit_p;
            probe_out.sdf_brick = hit_brick_sdf;
            probe_out.normal = normal;
            probe_out.sdf_exact = exact_info.x;
            probe_out.brick_uvw = hit_brick_uvw;
            probe_out.octaves_evaluated = u32(exact_info.y);
            probe_out.body_bounds_hits = body_bounds_hits;
            probe_out.primary_brick_samples = primary_brick_samples;
            probe_out.primary_full_sdf_evals = primary_full_sdf_evals;
            probe_out.primary_terrain_sdf_evals = primary_terrain_sdf_evals;
            probe_out.normal_brick_samples = normal_brick_samples;
            probe_out.normal_analytic_sdf_evals = normal_analytic_sdf_evals;
            probe_out.shadow_rays = shadow_rays;
            probe_out.shadow_brick_samples = shadow_brick_samples;
            probe_out.shadow_analytic_sdf_evals = shadow_analytic_sdf_evals;
            probe_out.ao_sdf_samples = ao_sdf_samples;
            probe_out.primary_cost = primary_cost;
            probe_out.exit_flags = exit_flags;
        }
    } else {
        // Miss / Vacuum view modes
        if (debug.mode == 0u || debug.mode == 17u) {
            for (var si: u32 = 0u; si < frame.counts.x; si = si + 1u) {
                let s = stars[si];
                let dist = max(length(s.rel_pos_radius.xyz), 1.0);
                let dir = s.rel_pos_radius.xyz / dist;
                let ang_r = s.rel_pos_radius.w / dist;
                if (ang_r * 2.0 >= 0.75 * pixel_angle && allow_analytical) {
                    let cos_a = dot(rd, dir);
                    if (cos_a > 0.0) {
                        let ang = 2.0 * sqrt(max(0.0, 0.5 * (1.0 - min(cos_a, 1.0))));
                        let ratio = ang / max(ang_r, 1e-6);
                        let corona = exp(-max(0.0, ratio - 1.0) * 3.2) * 0.65 + exp(-max(0.0, ratio - 1.0) * 0.45) * 0.08;
                        out_col = out_col + s.color_lum.rgb * (s.color_lum.w * corona);
                    }
                }
            }
            out_col = apply_scene_atmosphere_dbg(out_col, rd, 1e30, false);
        } else if (debug.mode == 3u) {
            out_col = vec3<f32>(0.03, 0.04, 0.09);
        } else if (debug.mode == 4u) {
            out_col = turbo_heatmap(f32(primary_steps) / debug.heatmap_max);
        } else if (debug.mode == 5u) {
            out_col = vec3<f32>(0.03, 0.04, 0.08);
        } else if (debug.mode == 6u) {
            out_col = turbo_heatmap(f32(dda_skips) / debug.heatmap_max);
        } else if (debug.mode == 7u) {
            out_col = turbo_heatmap(f32(bitmask_jumps) / min(debug.heatmap_max, 12.0));
        } else if (debug.mode == 24u) {
            out_col = turbo_heatmap(f32(primary_brick_samples) / debug.heatmap_max);
        } else if (debug.mode == 25u) {
            out_col = turbo_heatmap(f32(primary_full_sdf_evals) / debug.heatmap_max);
        } else if (debug.mode == 26u) {
            out_col = turbo_heatmap(f32(primary_terrain_sdf_evals) / debug.heatmap_max);
        } else {
            out_col = vec3<f32>(0.02, 0.03, 0.05);
        }

        if (is_probe) {
            probe_out.hit_tier = 0u;
            probe_out.body_type_and_id = 0u;
            probe_out.level = CLIPMAP_LEVELS;
            probe_out.brick_index = 0xFFFFFFFFu;
            probe_out.primary_steps = primary_steps;
            probe_out.shadow_steps = 0u;
            probe_out.dda_skips = dda_skips;
            probe_out.bitmask_jumps = bitmask_jumps;
            probe_out.hit_pos_cam_rel = vec3<f32>(0.0);
            probe_out.sdf_brick = 0.0;
            probe_out.normal = vec3<f32>(0.0);
            probe_out.sdf_exact = 0.0;
            probe_out.brick_uvw = vec3<f32>(0.0);
            probe_out.octaves_evaluated = 0u;
            probe_out.body_bounds_hits = body_bounds_hits;
            probe_out.primary_brick_samples = primary_brick_samples;
            probe_out.primary_full_sdf_evals = primary_full_sdf_evals;
            probe_out.primary_terrain_sdf_evals = primary_terrain_sdf_evals;
            probe_out.normal_brick_samples = 0u;
            probe_out.normal_analytic_sdf_evals = 0u;
            probe_out.shadow_rays = 0u;
            probe_out.shadow_brick_samples = 0u;
            probe_out.shadow_analytic_sdf_evals = 0u;
            probe_out.ao_sdf_samples = 0u;
            probe_out.primary_cost = primary_cost;
            probe_out.exit_flags = exit_flags;
        }
    }

    // Overlay Bit 6: CPU Collision Sphere & Push-out Normal Vector
    if ((debug.overlay_flags & (1u << 6u)) != 0u) {
        out_col = apply_collision_overlay(out_col, rd, t_hit);
    }

    return vec4<f32>(out_col, 1.0);
}
