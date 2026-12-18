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
    peak_pad: vec4<f32>,         // rgb = peak color
    far_tint: vec4<f32>,         // rgb = far tint color, w = cam_macro_disp (4 macro octaves at cam)
    macro_grad_shell: vec4<f32>, // xyz = macro grad at cam, w = cam_net_shell (cam_shell - cam_macro_disp)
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
const BRICK_NORM_RANGE_FACTOR: f32 = 2.0; // ±2.0 * s(L) maximizes r8snorm precision around surface crossing (Spec §4)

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

fn hash_mix(h_in: u32) -> u32 {
    let h = (h_in ^ (h_in >> 13u)) * 1274126177u;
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

    let sx0 = bitcast<u32>(ic.x) * 374761393u + seed * 1274126177u;
    let sx1 = sx0 + 374761393u;
    let sy0 = bitcast<u32>(ic.y) * 668265263u;
    let sy1 = sy0 + 668265263u;
    let sz0 = bitcast<u32>(ic.z) * 2147483647u;
    let sz1 = sz0 + 2147483647u;
    let yz00 = sy0 + sz0;
    let yz10 = sy1 + sz0;
    let yz01 = sy0 + sz1;
    let yz11 = sy1 + sz1;

    let n000 = grad3_dot(hash_mix(sx0 + yz00), f);
    let n100 = grad3_dot(hash_mix(sx1 + yz00), f - vec3<f32>(1.0, 0.0, 0.0));
    let n010 = grad3_dot(hash_mix(sx0 + yz10), f - vec3<f32>(0.0, 1.0, 0.0));
    let n110 = grad3_dot(hash_mix(sx1 + yz10), f - vec3<f32>(1.0, 1.0, 0.0));
    let n001 = grad3_dot(hash_mix(sx0 + yz01), f - vec3<f32>(0.0, 0.0, 1.0));
    let n101 = grad3_dot(hash_mix(sx1 + yz01), f - vec3<f32>(1.0, 0.0, 1.0));
    let n011 = grad3_dot(hash_mix(sx0 + yz11), f - vec3<f32>(0.0, 1.0, 1.0));
    let n111 = grad3_dot(hash_mix(sx1 + yz11), f - vec3<f32>(1.0, 1.0, 1.0));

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

/// Cancellation-free sphere signed distance delta at camera-relative offset p.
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

/// Evaluates fine octaves 0..10 (4096m down to 4mm grit) against remaining distance d_after_macro.
fn evaluate_body_fine_octaves(
    body: BodyGpu,
    p: vec3<f32>,
    d_after_macro: f32,
    voxel_spacing: f32,
) -> f32 {
    let max_h = body.cam_frac_1m.w;
    let min_wl = max(0.002, 2.8 * voxel_spacing);
    let fade_upper = min_wl * 2.0;
    let seed = body.meta_u32.x;
    let rough_boost = 0.75 + body.basin_rough.w * 0.55;
    let local_macro = p - body.rel_pos_radius.xyz;
    let cam_cell = body.cam_cell_1m.xyz;
    let cam_frac_p = body.cam_frac_1m.xyz + p;
    let use_split = body.ridge_dist.w < 1.5e9;

    var fine: f32 = 0.0;
    var wl: f32 = 4096.0;
    var inv_wl: f32 = 1.0 / 4096.0;
    var amp: f32 = max_h * 0.032 * rough_boost;
    for (var f_oct: u32 = 0u; f_oct < 11u; f_oct = f_oct + 1u) {
        if (wl < min_wl) {
            break;
        }
        if (abs(d_after_macro - fine) > amp * 3.2) {
            break;
        }
        let fade = smoothstep(min_wl, fade_upper, wl);
        let oct_seed = seed + (f_oct + 4u) * 97u;

        var base_cell = vec3<i32>(0);
        var local_f: vec3<f32>;
        if (!use_split) {
            local_f = local_macro * inv_wl;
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
            local_f = (vec3<f32>(r) + cam_frac_p) * inv_wl;
        } else {
            let mul_shift = (f_oct - 6u) * 2u;
            let inv_wl_i = 1i << mul_shift;
            base_cell = cam_cell * inv_wl_i;
            local_f = cam_frac_p * f32(inv_wl_i);
        }

        let n = value_noise_split(base_cell, local_f, oct_seed);
        let shaped = select(n, smooth_ridge(n), f_oct < 2u);
        fine = fine + shaped * amp * fade;

        wl = wl * 0.25;
        inv_wl = inv_wl * 4.0;
        amp = amp * 0.26;
    }
    return fine;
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
        let band = max(base_sdf * 1.15, -base_sdf * 0.70);
        if (h > 0.84 && band < cell * 0.30) {
            // Smooth C1 vertical attenuation anchors rocks into terrain without slicing caps mid-air
            let surf_fade = 1.0 - smoothstep(cell * 0.05, cell * 0.30, band);
            let w = fade * surf_fade;
            let local_off = (frac_in_cell - 0.5) * cell;
            let rock_r = cell * (0.14 + (h - 0.84) * 0.55) * w;
            let rock_d = length(local_off) - rock_r;
            let k = rock_r * 0.35 + 1e-5;
            let t = clamp(0.5 + 0.5 * (d - rock_d) / k, 0.0, 1.0);
            let smin_d = mix(d, rock_d, t) - k * t * (1.0 - t);
            d = mix(d, smin_d, w);
        }
    }

    return d;
}

fn evaluate_single_body_sdf_at_sph(
    body: BodyGpu,
    p: vec3<f32>,
    d_sphere: f32,
    sph_delta: f32,
    voxel_spacing: f32,
) -> f32 {
    let cam_shell = body.radial_up_shell.w;
    let cam_dist = body.ridge_dist.w;
    let radius = body.rel_pos_radius.w;
    let max_h = body.cam_frac_1m.w;
    let use_split = cam_dist < 1.5e9;

    if (abs(d_sphere) >= max_h * 0.92 + 4.0 || max_h <= 0.0) {
        return d_sphere;
    }

    let min_wl = max(0.002, 2.8 * voxel_spacing);
    let fade_upper = min_wl * 2.0;
    let seed = body.meta_u32.x;
    let cam_cell = body.cam_cell_1m.xyz;
    let cam_frac_p = body.cam_frac_1m.xyz + p;

    var total: f32 = 0.0;
    var d_after_macro: f32;
    var skip_fine = false;
    let fast_close = use_split && cam_shell <= radius * 0.25 && dot(p, p) < 10000.0 && voxel_spacing < 2.0;

    if (fast_close) {
        let macro_delta = dot(body.macro_grad_shell.xyz, p);
        total = body.far_tint.w + macro_delta;
        d_after_macro = body.macro_grad_shell.w + sph_delta - macro_delta;
    } else {
        let local_macro = p - body.rel_pos_radius.xyz;
        let macro_q = vec3<i32>(cam_cell.x >> 12u, cam_cell.y >> 12u, cam_cell.z >> 12u);
        let macro_r = vec3<f32>(vec3<i32>(cam_cell.x & 4095, cam_cell.y & 4095, cam_cell.z & 4095)) + cam_frac_p;
        var wl: f32 = max(radius * 0.42, 16384.0);
        var inv_wl: f32 = 1.0 / wl;
        var amp: f32 = max_h * 0.55;
        for (var oct: u32 = 0u; oct < 4u; oct = oct + 1u) {
            if (wl < min_wl) {
                skip_fine = true;
                break;
            }
            let fade = smoothstep(min_wl, fade_upper, wl);
            var n: f32;
            if (use_split) {
                let qf = vec3<f32>(macro_q) * (4096.0 * inv_wl);
                let q_fl = floor(qf);
                let base_c = vec3<i32>(q_fl);
                let local_f = (qf - q_fl) + (macro_r * inv_wl);
                n = value_noise_split(base_c, local_f, seed + oct * 97u);
            } else {
                n = value_noise_split(vec3<i32>(0), local_macro * inv_wl, seed + oct * 97u);
            }
            total = total + smooth_ridge(n) * amp * fade;
            wl = wl * 0.40;
            inv_wl = inv_wl * 2.5;
            amp = amp * 0.53;
        }
        d_after_macro = d_sphere - total;
    }

    var disp_fine: f32 = 0.0;
    if (!skip_fine) {
        disp_fine = evaluate_body_fine_octaves(body, p, d_after_macro, voxel_spacing);
    }

    let total_disp = total + disp_fine;
    let d = select(
        d_sphere - clamp(total_disp, -max_h, max_h),
        d_after_macro - disp_fine,
        fast_close && abs(total_disp) <= max_h,
    );
    return evaluate_body_props(body, p, d, voxel_spacing);
}

fn evaluate_single_body_sdf(body: BodyGpu, p: vec3<f32>, voxel_spacing: f32) -> f32 {
    let cam_dist = body.ridge_dist.w;
    var sph_delta: f32 = 0.0;
    var d_sphere: f32;
    if (cam_dist < 1.5e9) {
        sph_delta = precise_sphere_delta(body, p);
        d_sphere = body.radial_up_shell.w + sph_delta;
    } else {
        d_sphere = length(p - body.rel_pos_radius.xyz) - body.rel_pos_radius.w;
    }
    return evaluate_single_body_sdf_at_sph(body, p, d_sphere, sph_delta, voxel_spacing);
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
