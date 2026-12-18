// Shared multi-scale SDF, precision-safe noise, and GPU data structures (Spec §3 & §4)

struct FrameUniforms {
    cam_right_tan_half_fov: vec4<f32>, // xyz = right, w = tan(fov_y / 2)
    cam_up_aspect: vec4<f32>,          // xyz = up, w = aspect
    cam_fwd_player_scale: vec4<f32>,   // xyz = forward, w = player_scale
    pixel_angle_res_time: vec4<f32>,   // x = pixel_angle, y = res_scale, z = time_sec, w = horiz_fov
    counts: vec4<u32>,                 // x = stars, y = planets, z = moons, w = dirty_ptr_count
    occupancy: vec4<u32>,              // x = occ_lo, y = occ_hi, z = width, w = height
};

struct StarGpu {
    rel_pos_radius: vec4<f32>, // xyz = camera-relative position, w = radius
    color_lum: vec4<f32>,      // rgb = linear color, w = luminosity
};

struct BodyGpu {
    rel_pos_radius: vec4<f32>,  // xyz = body_pos - cam_pos, w = radius
    radial_up_shell: vec4<f32>, // xyz = unit(cam_pos - body_pos), w = cam_dist - radius (f64 exact)
    cam_cell_1m: vec4<i32>,     // xyz = floor(cam_pos - body_pos) in meters (exact i32)
    cam_frac_1m: vec4<f32>,     // xyz = fract(cam_pos - body_pos) in [0, 1), w = max_terrain_height
    meta_u32: vec4<u32>,        // x = seed, y = parent_id, z = kind (1=planet, 2=moon), w = 0
    basin_rough: vec4<f32>,     // rgb = basin color, w = roughness
    plain_albedo: vec4<f32>,    // rgb = plain color, w = albedo
    ridge_dist: vec4<f32>,      // rgb = ridge color, w = cam_dist
    peak_pad: vec4<f32>,        // rgb = peak color, w = cam_net_shell (cam_shell - cam_large_disp in f64)
    far_tint: vec4<f32>,        // rgb = far tint color, w = cam_large_disp (oct 0..3 + fine 0..1 at cam)
};

struct LevelMeta {
    rel_origin_voxel: vec4<f32>, // xyz = camera-relative (0,0,0) corner of 32^3 grid, w = s(L)
    origin_mod: vec4<u32>,       // xyz = toroidal_mod(origin_brick), w = active_flag
};

const CLIPMAP_LEVELS: u32 = 54u;
const GRID_DIM: u32 = 32u;
const GRID_SLOTS_PER_LEVEL: u32 = 32768u;
const BRICK_RES: u32 = 8u;
const ATLAS_BRICKS_PER_AXIS: u32 = 32u;
const ATLAS_MAX_BRICKS: u32 = ATLAS_BRICKS_PER_AXIS * ATLAS_BRICKS_PER_AXIS * ATLAS_BRICKS_PER_AXIS;
const ATLAS_TEXEL_DIM: f32 = 256.0;
const BRICK_NORM_RANGE_FACTOR: f32 = 2.5; // ±2.5 * s(L) gives ~3x finer r8snorm quantization than ±half_diag (Spec §4)

const GPU_CELL_UNINIT: u32 = 0u;
const GPU_CELL_EMPTY: u32 = 1u;
const GPU_CELL_SOLID: u32 = 2u;
const GPU_CELL_BRICK_OFFSET: u32 = 3u;

// --- Deterministic 32-bit Integer Hash (matches src/solar_system.rs) ---

fn hash3_u32(ix: i32, iy: i32, iz: i32, seed: u32) -> u32 {
    var h: u32 = bitcast<u32>(ix) * 374761393u
        + bitcast<u32>(iy) * 668265263u
        + bitcast<u32>(iz) * 2147483647u
        + seed * 1274126177u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

fn hash3(ix: i32, iy: i32, iz: i32, seed: u32) -> f32 {
    return f32(hash3_u32(ix, iy, iz, seed)) * (1.0 / 4294967295.0);
}

fn grad3_dot(h: u32, d: vec3<f32>) -> f32 {
    let g = h & 15u;
    let u = select(d.y, d.x, g < 8u);
    let dx_or_dz = select(d.z, d.x, g == 12u || g == 14u);
    let v = select(dx_or_dz, d.y, g < 4u);
    let a = select(-u, u, (g & 1u) == 0u);
    let b = select(-v, v, (g & 2u) == 0u);
    return a + b;
}

fn value_noise_split(base_cell: vec3<i32>, local_f: vec3<f32>, seed: u32) -> f32 {
    let fl = floor(local_f);
    let ic = base_cell + vec3<i32>(fl);
    let f = local_f - fl;
    // Quintic C2 fade + Perlin gradient noise eliminates cubic-Hermite lattice waffle lines
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    let n000 = grad3_dot(hash3_u32(ic.x, ic.y, ic.z, seed), f);
    let n100 = grad3_dot(hash3_u32(ic.x + 1, ic.y, ic.z, seed), f - vec3<f32>(1.0, 0.0, 0.0));
    let n010 = grad3_dot(hash3_u32(ic.x, ic.y + 1, ic.z, seed), f - vec3<f32>(0.0, 1.0, 0.0));
    let n110 = grad3_dot(hash3_u32(ic.x + 1, ic.y + 1, ic.z, seed), f - vec3<f32>(1.0, 1.0, 0.0));
    let n001 = grad3_dot(hash3_u32(ic.x, ic.y, ic.z + 1, seed), f - vec3<f32>(0.0, 0.0, 1.0));
    let n101 = grad3_dot(hash3_u32(ic.x + 1, ic.y, ic.z + 1, seed), f - vec3<f32>(1.0, 0.0, 1.0));
    let n011 = grad3_dot(hash3_u32(ic.x, ic.y + 1, ic.z + 1, seed), f - vec3<f32>(0.0, 1.0, 1.0));
    let n111 = grad3_dot(hash3_u32(ic.x + 1, ic.y + 1, ic.z + 1, seed), f - vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);

    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return clamp(mix(nxy0, nxy1, u.z) * 1.15, -1.0, 1.0);
}

/// Evaluates precision-safe 3D value noise at wavelength wl = 2^p meters using the CPU f64 1m cell split.
fn value_noise_pow2_ge1(
    cam_cell_1m: vec3<i32>,
    cam_frac_plus_p: vec3<f32>,
    shift: u32,
    inv_wl: f32,
    seed: u32,
) -> f32 {
    let mask = (1i << shift) - 1i;
    let q = vec3<i32>(
        cam_cell_1m.x >> shift,
        cam_cell_1m.y >> shift,
        cam_cell_1m.z >> shift,
    );
    let r = vec3<i32>(
        cam_cell_1m.x & mask,
        cam_cell_1m.y & mask,
        cam_cell_1m.z & mask,
    );
    let local_f = (vec3<f32>(r) + cam_frac_plus_p) * inv_wl;
    return value_noise_split(q, local_f, seed);
}

fn value_noise_pow2_lt1(
    cam_cell_1m: vec3<i32>,
    cam_frac_plus_p: vec3<f32>,
    inv_wl_int: i32,
    inv_wl: f32,
    seed: u32,
) -> f32 {
    let q = cam_cell_1m * inv_wl_int;
    let local_f = cam_frac_plus_p * inv_wl;
    return value_noise_split(q, local_f, seed);
}

/// C2 smooth ridge shaping: eliminates C0 knife-edge planar creases across large noise octaves.
fn smooth_ridge(n: f32) -> f32 {
    return (0.515 - sqrt(n * n + 0.006)) * 1.75;
}

/// Cancellaton-free Horner quintic difference u(t + h) - u(t) = O(h), exact for any h.
fn quintic_delta(t: f32, h: f32) -> f32 {
    let t1 = t - 1.0;
    let c1 = 30.0 * t * t * t1 * t1;
    let c2 = 30.0 * t * t1 * (2.0 * t - 1.0);
    let c3 = 10.0 * (6.0 * t * t - 6.0 * t + 1.0);
    let c4 = 15.0 * (2.0 * t - 1.0);
    return h * (c1 + h * (c2 + h * (c3 + h * (c4 + h * 6.0))));
}

/// Evaluates Perlin noise at strictly frozen camera offset (bc, f0) plus pure O(dp) delta when near camera.
/// Returns vec2(vc_at_cam, dv_delta) so ridge shaping and summation never suffer f32 cancellation!
fn value_noise_delta_at(bc: vec3<i32>, f0: vec3<f32>, dp: vec3<f32>, seed: u32) -> vec2<f32> {
    let u0 = f0 * f0 * f0 * (f0 * (f0 * 6.0 - 15.0) + 10.0);
    let c000 = hash3_u32(bc.x, bc.y, bc.z, seed);
    let c100 = hash3_u32(bc.x + 1, bc.y, bc.z, seed);
    let c010 = hash3_u32(bc.x, bc.y + 1, bc.z, seed);
    let c110 = hash3_u32(bc.x + 1, bc.y + 1, bc.z, seed);
    let c001 = hash3_u32(bc.x, bc.y, bc.z + 1, seed);
    let c101 = hash3_u32(bc.x + 1, bc.y, bc.z + 1, seed);
    let c011 = hash3_u32(bc.x, bc.y + 1, bc.z + 1, seed);
    let c111 = hash3_u32(bc.x + 1, bc.y + 1, bc.z + 1, seed);

    let n000 = grad3_dot(c000, f0);
    let n100 = grad3_dot(c100, f0 - vec3<f32>(1.0, 0.0, 0.0));
    let n010 = grad3_dot(c010, f0 - vec3<f32>(0.0, 1.0, 0.0));
    let n110 = grad3_dot(c110, f0 - vec3<f32>(1.0, 1.0, 0.0));
    let n001 = grad3_dot(c001, f0 - vec3<f32>(0.0, 0.0, 1.0));
    let n101 = grad3_dot(c101, f0 - vec3<f32>(1.0, 0.0, 1.0));
    let n011 = grad3_dot(c011, f0 - vec3<f32>(0.0, 1.0, 1.0));
    let n111 = grad3_dot(c111, f0 - vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u0.x);
    let nx10 = mix(n010, n110, u0.x);
    let nx01 = mix(n001, n101, u0.x);
    let nx11 = mix(n011, n111, u0.x);
    let vc = clamp(mix(mix(nx00, nx10, u0.y), mix(nx01, nx11, u0.y), u0.z) * 1.15, -1.0, 1.0);

    let sum_f = f0 + dp;
    if (any(sum_f < vec3<f32>(-0.002)) || any(sum_f > vec3<f32>(1.002))) {
        let vn = value_noise_split(bc, sum_f, seed);
        return vec2<f32>(vc, vn - vc);
    }

    let du = vec3<f32>(
        quintic_delta(f0.x, dp.x),
        quintic_delta(f0.y, dp.y),
        quintic_delta(f0.z, dp.z),
    );
    let d000 = grad3_dot(c000, dp);
    let d100 = grad3_dot(c100, dp);
    let d010 = grad3_dot(c010, dp);
    let d110 = grad3_dot(c110, dp);
    let d001 = grad3_dot(c001, dp);
    let d101 = grad3_dot(c101, dp);
    let d011 = grad3_dot(c011, dp);
    let d111 = grad3_dot(c111, dp);

    let dx00 = mix(d000, d100, u0.x) + ((n100 - n000) + (d100 - d000)) * du.x;
    let dx10 = mix(d010, d110, u0.x) + ((n110 - n010) + (d110 - d010)) * du.x;
    let dx01 = mix(d001, d101, u0.x) + ((n101 - n001) + (d101 - d001)) * du.x;
    let dx11 = mix(d011, d111, u0.x) + ((n111 - n011) + (d111 - d011)) * du.x;

    let y0 = mix(nx00, nx10, u0.y);
    let y1 = mix(nx01, nx11, u0.y);
    let dy0 = mix(dx00, dx10, u0.y) + ((nx10 - nx00) + (dx10 - dx00)) * du.y;
    let dy1 = mix(dx01, dx11, u0.y) + ((nx11 - nx01) + (dx11 - dx01)) * du.y;

    let dz = mix(dy0, dy1, u0.z) + ((y1 - y0) + (dy1 - dy0)) * du.z;
    return vec2<f32>(vc, dz * 1.15);
}

fn smooth_ridge_delta(vc: f32, dv: f32) -> f32 {
    let vn = clamp(vc + dv, -1.0, 1.0);
    let sc = sqrt(vc * vc + 0.006);
    let sn = sqrt(vn * vn + 0.006);
    let d_abs = dv * (vn + vc) / max(sn + sc, 1e-6);
    return -d_abs * 1.75;
}

/// Cancellation-free sphere signed distance at camera-relative offset p (exact to sub-millimeter on 50,000km planets).
fn precise_sphere_delta(body: BodyGpu, p: vec3<f32>) -> f32 {
    let cam_dist = body.ridge_dist.w;
    let radial_up = body.radial_up_shell.xyz;
    let u_dot_p = dot(radial_up, p);
    let p_len2 = dot(p, p);
    let inv_d = 1.0 / max(cam_dist, 1.0);
    let term = 2.0 * u_dot_p + p_len2 * inv_d;
    let rad = sqrt(max(0.0, 1.0 + term * inv_d)) + 1.0;
    return term / rad;
}

fn precise_sphere_sdf(body: BodyGpu, p: vec3<f32>) -> f32 {
    let cam_shell = body.radial_up_shell.w;
    let cam_dist = body.ridge_dist.w;
    let radius = body.rel_pos_radius.w;

    // When far from the planet or ray is far compared to cam_dist, standard camera-relative length is exact
    if (cam_shell > radius * 0.25 || dot(p, p) > cam_dist * cam_dist * 0.04) {
        return length(p - body.rel_pos_radius.xyz) - radius;
    }

    return cam_shell + precise_sphere_delta(body, p);
}

/// Early-stop octave-clamped procedural terrain displacement (matches src/solar_system.rs).
fn evaluate_body_displacement(body: BodyGpu, p: vec3<f32>, d_sphere: f32, voxel_spacing: f32) -> f32 {
    let max_h = body.cam_frac_1m.w;
    if (max_h <= 0.0) {
        return 0.0;
    }

    let min_wl = max(0.002, 2.8 * voxel_spacing);
    let fade_upper = min_wl * 2.0;
    let radius = body.rel_pos_radius.w;
    let seed = body.meta_u32.x;
    let rough_boost = 0.75 + body.basin_rough.w * 0.55;

    let local_macro = p - body.rel_pos_radius.xyz;
    let cam_cell = body.cam_cell_1m.xyz;
    let cam_frac_p = body.cam_frac_1m.xyz + p;
    let use_split = body.ridge_dist.w < 1.5e9;

    var total: f32 = 0.0;

    let macro_q = vec3<i32>(cam_cell.x >> 12u, cam_cell.y >> 12u, cam_cell.z >> 12u);
    let macro_r = vec3<f32>(vec3<i32>(cam_cell.x & 4095, cam_cell.y & 4095, cam_cell.z & 4095)) + cam_frac_p;
    var wl: f32 = max(radius * 0.42, 16384.0);
    var amp: f32 = max_h * 0.55;
    for (var oct: u32 = 0u; oct < 4u; oct = oct + 1u) {
        if (wl < min_wl) {
            return clamp(total, -max_h, max_h);
        }
        let fade = smoothstep(min_wl, fade_upper, wl);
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
        wl = wl * 0.40;
        amp = amp * 0.53;
    }

    // 11 exact power-of-two fine octaves (4096m down to 4mm grit) using 1m CPU cell split
    wl = 4096.0;
    amp = max_h * 0.032 * rough_boost;
    for (var f_oct: u32 = 0u; f_oct < 11u; f_oct = f_oct + 1u) {
        if (wl < min_wl) {
            break;
        }
        if (abs(d_sphere - total) > amp * 3.6) {
            break;
        }
        let fade = smoothstep(min_wl, fade_upper, wl);
        let oct_seed = seed + (f_oct + 4u) * 97u;

        var base_cell = vec3<i32>(0);
        var local_f: vec3<f32>;
        if (!use_split) {
            local_f = local_macro / wl;
        } else if (f_oct <= 6u) {
            let shift = 12u - f_oct * 2u;
            let mask = (1i << shift) - 1i;
            base_cell = vec3<i32>(
                cam_cell.x >> shift,
                cam_cell.y >> shift,
                cam_cell.z >> shift,
            );
            let r = vec3<i32>(
                cam_cell.x & mask,
                cam_cell.y & mask,
                cam_cell.z & mask,
            );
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

        wl = wl * 0.25;
        amp = amp * 0.26;
    }

    return clamp(total, -max_h, max_h);
}

/// Cancellation-free SDF for close-range camera views (<18km voxel scale, inside 0.2*R sphere shell):
/// evaluates d_net_shell + sphere_delta - delta_large(p) - fine_tail(p), avoiding 12km f32 quantization.
fn evaluate_body_sdf_net(body: BodyGpu, p: vec3<f32>, sph_delta: f32, voxel_spacing: f32) -> f32 {
    let max_h = body.cam_frac_1m.w;
    if (max_h <= 0.0) {
        return body.peak_pad.w + sph_delta;
    }

    let min_wl = max(0.002, 2.8 * voxel_spacing);
    let fade_upper = min_wl * 2.0;
    let radius = body.rel_pos_radius.w;
    let seed = body.meta_u32.x;
    let rough_boost = 0.75 + body.basin_rough.w * 0.55;
    let cam_cell = body.cam_cell_1m.xyz;
    let cam_frac = body.cam_frac_1m.xyz;

    let macro_q = vec3<i32>(cam_cell.x >> 12u, cam_cell.y >> 12u, cam_cell.z >> 12u);
    let macro_r_cam = vec3<f32>(vec3<i32>(cam_cell.x & 4095, cam_cell.y & 4095, cam_cell.z & 4095)) + cam_frac;

    var delta_large: f32 = 0.0;
    var wl: f32 = max(radius * 0.42, 16384.0);
    var amp: f32 = max_h * 0.55;
    for (var oct: u32 = 0u; oct < 4u; oct = oct + 1u) {
        let qf = vec3<f32>(macro_q) * (4096.0 / wl);
        let q_fl = floor(qf);
        let a = (qf - q_fl) + (macro_r_cam / wl);
        let a_fl = floor(a);
        let bc = vec3<i32>(q_fl) + vec3<i32>(a_fl);
        let f_cam = a - a_fl;
        let pair = value_noise_delta_at(bc, f_cam, p / wl, seed + oct * 97u);
        delta_large = delta_large + smooth_ridge_delta(pair.x, pair.y) * amp;
        wl = wl * 0.40;
        amp = amp * 0.53;
    }

    wl = 4096.0;
    amp = max_h * 0.032 * rough_boost;
    for (var f_oct: u32 = 0u; f_oct < 2u; f_oct = f_oct + 1u) {
        let shift = 12u - f_oct * 2u;
        let mask = (1i << shift) - 1i;
        let bc0 = vec3<i32>(cam_cell.x >> shift, cam_cell.y >> shift, cam_cell.z >> shift);
        let r = vec3<i32>(cam_cell.x & mask, cam_cell.y & mask, cam_cell.z & mask);
        let a = (vec3<f32>(r) + cam_frac) / wl;
        let a_fl = floor(a);
        let bc = bc0 + vec3<i32>(a_fl);
        let f_cam = a - a_fl;
        let pair = value_noise_delta_at(bc, f_cam, p / wl, seed + (f_oct + 4u) * 97u);
        delta_large = delta_large + smooth_ridge_delta(pair.x, pair.y) * amp;
        wl = wl * 0.25;
        amp = amp * 0.26;
    }

    // Remaining fine octaves 2..10 (256m down to 4mm grit): total amplitude <= ~50m
    let cam_frac_p = cam_frac + p;
    let d_net_large = (body.peak_pad.w + sph_delta) - delta_large;
    var disp_small: f32 = 0.0;
    wl = 256.0;
    amp = max_h * 0.032 * rough_boost * (0.26 * 0.26);
    for (var f_oct: u32 = 2u; f_oct < 11u; f_oct = f_oct + 1u) {
        if (wl < min_wl) {
            break;
        }
        if (abs(d_net_large - disp_small) > amp * 3.6) {
            break;
        }
        let fade = smoothstep(min_wl, fade_upper, wl);
        let oct_seed = seed + (f_oct + 4u) * 97u;

        var base_cell = vec3<i32>(0);
        var local_f: vec3<f32>;
        if (f_oct <= 6u) {
            let shift = 12u - f_oct * 2u;
            let mask = (1i << shift) - 1i;
            base_cell = vec3<i32>(
                cam_cell.x >> shift,
                cam_cell.y >> shift,
                cam_cell.z >> shift,
            );
            let r = vec3<i32>(
                cam_cell.x & mask,
                cam_cell.y & mask,
                cam_cell.z & mask,
            );
            local_f = (vec3<f32>(r) + cam_frac_p) / wl;
        } else {
            let mul_shift = (f_oct - 6u) * 2u;
            let inv_wl_i = 1i << mul_shift;
            base_cell = cam_cell * inv_wl_i;
            local_f = cam_frac_p * f32(inv_wl_i);
        }

        let n = value_noise_split(base_cell, local_f, oct_seed);
        disp_small = disp_small + n * amp * fade;

        wl = wl * 0.25;
        amp = amp * 0.26;
    }

    let total_disp = body.far_tint.w + delta_large + disp_small;
    if (abs(total_disp) <= max_h) {
        return d_net_large - disp_small;
    }
    return (body.radial_up_shell.w + sph_delta) - clamp(total_disp, -max_h, max_h);
}

/// Optional deterministic cell-based scattered props hook gated by voxel spacing s(L) (Spec §3.2).
fn evaluate_body_props(body: BodyGpu, p: vec3<f32>, base_sdf: f32, voxel_spacing: f32) -> f32 {
    if (voxel_spacing > 0.8 || abs(base_sdf) > 2.5 || body.ridge_dist.w > 1.5e9) {
        return base_sdf;
    }

    let vs_fade = 1.0 - smoothstep(0.45, 0.80, voxel_spacing);
    var d = base_sdf;
    let cam_cell = body.cam_cell_1m.xyz;
    let cam_frac_p = body.cam_frac_1m.xyz + p;
    let seed = body.meta_u32.x;

    // 3 scales: 4.0m boulders, 0.5m cobbles, 0.0625m pebbles (exact powers of 2)
    for (var i: u32 = 0u; i < 3u; i = i + 1u) {
        var cell: f32 = 4.0;
        if (i == 1u) {
            cell = 0.5;
        } else if (i == 2u) {
            cell = 0.0625;
        }
        if (cell < 3.0 * voxel_spacing) {
            break;
        }
        let fade = smoothstep(3.0 * voxel_spacing, 6.0 * voxel_spacing, cell) * vs_fade;

        var cx: vec3<i32>;
        var frac_in_cell: vec3<f32>;
        if (i == 0u) {
            let q = vec3<i32>(cam_cell.x >> 2u, cam_cell.y >> 2u, cam_cell.z >> 2u);
            let r = vec3<i32>(cam_cell.x & 3, cam_cell.y & 3, cam_cell.z & 3);
            let sc = (vec3<f32>(r) + cam_frac_p) * 0.25;
            let fl = floor(sc);
            cx = q + vec3<i32>(fl);
            frac_in_cell = sc - fl;
        } else if (i == 1u) {
            let sc = cam_frac_p * 2.0;
            let fl = floor(sc);
            cx = cam_cell * 2 + vec3<i32>(fl);
            frac_in_cell = sc - fl;
        } else {
            let sc = cam_frac_p * 16.0;
            let fl = floor(sc);
            cx = cam_cell * 16 + vec3<i32>(fl);
            frac_in_cell = sc - fl;
        }

        let h = hash3(cx.x, cx.y, cx.z, seed + 911u * (i + 1u));
        if (h > 0.84 && abs(base_sdf) < cell * 0.55) {
            let local_off = (frac_in_cell - 0.5) * cell;
            let rock_r = cell * (0.14 + (h - 0.84) * 0.55) * fade;
            let rock_d = length(local_off) - rock_r;
            let k = rock_r * 0.35 + 1e-5;
            let t = clamp(0.5 + 0.5 * (d - rock_d) / k, 0.0, 1.0);
            d = mix(d, rock_d, t) - k * t * (1.0 - t);
        }
    }

    return d;
}

fn evaluate_single_body_sdf(body: BodyGpu, p: vec3<f32>, voxel_spacing: f32) -> f32 {
    let cam_shell = body.radial_up_shell.w;
    let cam_dist = body.ridge_dist.w;
    let radius = body.rel_pos_radius.w;
    let max_h = body.cam_frac_1m.w;
    let near_shell = cam_shell <= radius * 0.25 && dot(p, p) <= cam_dist * cam_dist * 0.04;

    var d: f32;
    if (near_shell && voxel_spacing < 64.0 && cam_dist < 1.5e9) {
        let sph_delta = precise_sphere_delta(body, p);
        let d_sph = cam_shell + sph_delta;
        if (abs(d_sph) >= max_h * 1.35) {
            return d_sph;
        }
        d = evaluate_body_sdf_net(body, p, sph_delta, voxel_spacing);
    } else {
        let d_sphere = precise_sphere_sdf(body, p);
        if (abs(d_sphere) >= max_h * 1.35) {
            return d_sphere;
        }
        let disp = evaluate_body_displacement(body, p, d_sphere, voxel_spacing);
        d = d_sphere - disp;
    }
    return evaluate_body_props(body, p, d, voxel_spacing);
}

/// Shared deterministic planet/moon color palette with far-to-close continuity (Spec §3.3).
fn evaluate_body_albedo(
    body: BodyGpu,
    p: vec3<f32>,
    normal: vec3<f32>,
    ray_dist: f32,
) -> vec3<f32> {
    let max_h = max(body.cam_frac_1m.w, 1.0);
    let d_sphere = precise_sphere_sdf(body, p);
    let alt_norm = clamp((d_sphere / max_h) * 0.5 + 0.5, 0.0, 1.0);

    let radial_up = select(
        normalize(p - body.rel_pos_radius.xyz),
        body.radial_up_shell.xyz,
        body.ridge_dist.w < body.rel_pos_radius.w * 1.25 && dot(p, p) < body.rel_pos_radius.w * body.rel_pos_radius.w * 0.0025
    );
    let slope = clamp(1.0 - max(dot(normal, radial_up), 0.0), 0.0, 1.0);

    // Low-to-high altitude stops
    var col = mix(body.basin_rough.rgb, body.plain_albedo.rgb, smoothstep(0.18, 0.48, alt_norm));
    col = mix(col, body.ridge_dist.rgb, smoothstep(0.45, 0.72, alt_norm));
    col = mix(col, body.peak_pad.rgb, smoothstep(0.72, 0.94, alt_norm));

    // Exposed rock strata on steeper slopes
    col = mix(col, body.ridge_dist.rgb * 0.85, smoothstep(0.22, 0.65, slope) * 0.65);

    // Subtle micro-variation when close to surface
    if (body.ridge_dist.w < 1.5e9) {
        let micro_n = value_noise_pow2_ge1(
            body.cam_cell_1m.xyz,
            body.cam_frac_1m.xyz + p,
            2u,
            0.25,
            body.meta_u32.x + 733u,
        );
        col = col * (0.92 + 0.16 * micro_n);
    }

    // Smooth color continuity toward farTint at orbital / interplanetary scales
    let far_blend = smoothstep(body.rel_pos_radius.w * 2.5, body.rel_pos_radius.w * 18.0, ray_dist);
    return mix(col, body.far_tint.rgb, far_blend);
}
