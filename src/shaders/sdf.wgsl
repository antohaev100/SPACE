// Shared 21-layer hierarchical procedural SDF, precision-safe noise, material classifier & GPU structs
// Matches src/solar_system.rs (CPU f64) & src/renderer.rs (BodyGpu = 17 x vec4 = 272 bytes)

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
    rel_pos_radius: vec4<f32>,   // xyz = body_pos - cam_pos, w = radius
    radial_up_shell: vec4<f32>,  // xyz = unit(cam_pos - body_pos), w = cam_dist - radius (f64 exact)
    cam_cell_1m: vec4<i32>,      // xyz = floor(cam_pos - body_pos) in meters (exact i32)
    cam_frac_1m: vec4<f32>,      // xyz = fract(cam_pos - body_pos) in [0, 1), w = max_terrain_height
    meta_u32: vec4<u32>,         // x = seed, y = parent_id, z = kind (1=planet, 2=moon), w = archetype
    basin_rough: vec4<f32>,      // rgb = basin color, w = roughness
    plain_albedo: vec4<f32>,     // rgb = plain color, w = albedo
    ridge_dist: vec4<f32>,       // rgb = ridge color, w = cam_dist
    peak_pad: vec4<f32>,         // rgb = peak color
    far_tint: vec4<f32>,         // rgb = conserved far tint, w = cam_macro_disp
    macro_grad_shell: vec4<f32>, // xyz = macro grad at cam, w = cam_net_shell (cam_shell - cam_macro_disp)
    ocean_params: vec4<f32>,     // x = ocean_level_m, y = ocean_frac, z = wetness, w = ice_frac
    biome_params: vec4<f32>,     // x = habitability, y = flora_density, z = dune_frac, w = cam_cont_signed
    ocean_col_arch: vec4<f32>,   // rgb = ocean/dry-bed color, w = archetype as f32
    flora_col_pad: vec4<f32>,    // rgb = flora canopy/grass color
    ice_col_pad: vec4<f32>,      // rgb = glacier/snow color
    dune_col_pad: vec4<f32>,     // rgb = sand dune/beach color
};

struct LevelMeta {
    rel_origin_voxel: vec4<f32>, // xyz = camera-relative (0,0,0) corner of 32^3 grid, w = s(L)
    origin_mod: vec4<u32>,       // xyz = toroidal_mod(origin_brick), w = active_flag
};

struct SurfaceMat {
    albedo: vec3<f32>,
    roughness: f32,
    spec_strength: f32,
    is_water: f32,
};

const CLIPMAP_LEVELS: u32 = 54u;
const GRID_DIM: u32 = 32u;
const GRID_SLOTS_PER_LEVEL: u32 = 32768u;
const BRICK_RES: u32 = 8u;
const ATLAS_BRICKS_PER_AXIS: u32 = 32u;
const ATLAS_MAX_BRICKS: u32 = ATLAS_BRICKS_PER_AXIS * ATLAS_BRICKS_PER_AXIS * ATLAS_BRICKS_PER_AXIS;
const ATLAS_TEXEL_DIM: f32 = 256.0;
const BRICK_NORM_RANGE_FACTOR: f32 = 2.0;

const GPU_CELL_UNINIT: u32 = 0u;
const GPU_CELL_EMPTY: u32 = 1u;
const GPU_CELL_SOLID: u32 = 2u;
const GPU_CELL_BRICK_OFFSET: u32 = 3u;

// --- Dynamic Pixel-Driven Layer Activation Formula ---
// Activates BEFORE 1 pixel can see `max_span` (starts at 0.25 px, full at 1.25 px).
fn pixel_layer_weight(max_span: f32, pixel_size: f32) -> f32 {
    return smoothstep(0.25 * pixel_size, 1.25 * pixel_size, max_span);
}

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

fn smooth_ridge(n: f32) -> f32 {
    return (0.515 - sqrt(n * n + 0.006)) * 1.75;
}

fn smin_poly(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (a - b) / max(k, 1e-6), 0.0, 1.0);
    return mix(a, b, h) - k * h * (1.0 - h);
}

// --- Cancellation-Free Sphere Distance ---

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

    if (cam_shell > radius * 0.25 || dot(p, p) > cam_dist * cam_dist * 0.04) {
        return length(p - body.rel_pos_radius.xyz) - radius;
    }
    return cam_shell + precise_sphere_delta(body, p);
}

fn body_radial_up(body: BodyGpu, p: vec3<f32>) -> vec3<f32> {
    if (body.ridge_dist.w < body.rel_pos_radius.w * 1.25 && dot(p, p) < body.rel_pos_radius.w * body.rel_pos_radius.w * 0.0025) {
        return body.radial_up_shell.xyz;
    }
    return normalize(p - body.rel_pos_radius.xyz);
}

// --- Macro Layers (Layers 3, 4, 6, 7): Oceans, Continents, Mountain Ranges, Islands ---
// Returns vec2(macro_displacement_m, cont_signed)
fn eval_macro_layers_gpu(body: BodyGpu, p: vec3<f32>, voxel_spacing: f32) -> vec2<f32> {
    let radius = body.rel_pos_radius.w;
    let max_h = body.cam_frac_1m.w;
    let ocean_frac = body.ocean_params.y;
    let seed = body.meta_u32.x;
    let use_split = body.ridge_dist.w < 1.5e9;
    let cam_cell = body.cam_cell_1m.xyz;
    let cam_frac_p = body.cam_frac_1m.xyz + p;
    let local_macro = p - body.rel_pos_radius.xyz;

    let w_cont = pixel_layer_weight(radius * 1.8, voxel_spacing);
    if (w_cont <= 0.0001) {
        return vec2<f32>(0.0, 0.0);
    }

    let macro_q = vec3<i32>(cam_cell.x >> 12u, cam_cell.y >> 12u, cam_cell.z >> 12u);
    let macro_r = vec3<f32>(vec3<i32>(cam_cell.x & 4095, cam_cell.y & 4095, cam_cell.z & 4095)) + cam_frac_p;

    let wl0 = max(radius * 0.50, 32768.0);
    let inv0 = 1.0 / wl0;
    var n0: f32;
    if (use_split) {
        let qf = vec3<f32>(macro_q) * (4096.0 * inv0);
        let q_fl = floor(qf);
        n0 = value_noise_split(vec3<i32>(q_fl), (qf - q_fl) + (macro_r * inv0), seed);
    } else {
        n0 = value_noise_split(vec3<i32>(0), local_macro * inv0, seed);
    }

    let wl1 = max(wl0 * 0.42, 16384.0);
    let inv1 = 1.0 / wl1;
    var n1: f32;
    if (use_split) {
        let qf = vec3<f32>(macro_q) * (4096.0 * inv1);
        let q_fl = floor(qf);
        n1 = value_noise_split(vec3<i32>(q_fl), (qf - q_fl) + (macro_r * inv1), seed + 97u);
    } else {
        n1 = value_noise_split(vec3<i32>(0), local_macro * inv1, seed + 97u);
    }

    let cont_raw = n0 * 0.72 + n1 * 0.28;
    let sea_thresh = (ocean_frac * 2.0 - 1.0) * 0.52;
    let cont_signed = cont_raw - sea_thresh;
    let shelf = smoothstep(-0.14, 0.14, cont_signed);
    var total = ((shelf * 2.0 - 1.0) * 0.26 + cont_signed * 0.18) * max_h * w_cont;

    // Layer 6: Mountain Ranges (~1,000 km span)
    let w_mtn = pixel_layer_weight(1.2e6, voxel_spacing);
    if (w_mtn > 0.0001) {
        let wl2 = max(radius * 0.12, 16384.0);
        let inv2 = 1.0 / wl2;
        var n2: f32;
        if (use_split) {
            let qf = vec3<f32>(macro_q) * (4096.0 * inv2);
            let q_fl = floor(qf);
            n2 = value_noise_split(vec3<i32>(q_fl), (qf - q_fl) + (macro_r * inv2), seed + 194u);
        } else {
            n2 = value_noise_split(vec3<i32>(0), local_macro * inv2, seed + 194u);
        }
        let land_mask = smoothstep(-0.02, 0.22, cont_signed);
        let mtn_chain = max(0.0, smooth_ridge(n2));
        total = total + mtn_chain * max_h * (0.44 * (0.28 + 0.72 * land_mask)) * w_mtn;
    }

    // Layer 7: Islands (~500 km span, emerging from ocean/coastal basins)
    let w_isl = pixel_layer_weight(5.0e5, voxel_spacing);
    if (w_isl > 0.0001 && ocean_frac > 0.08) {
        let wl3 = max(radius * 0.045, 16384.0);
        let inv3 = 1.0 / wl3;
        var n3: f32;
        if (use_split) {
            let qf = vec3<f32>(macro_q) * (4096.0 * inv3);
            let q_fl = floor(qf);
            n3 = value_noise_split(vec3<i32>(q_fl), (qf - q_fl) + (macro_r * inv3), seed + 291u);
        } else {
            n3 = value_noise_split(vec3<i32>(0), local_macro * inv3, seed + 291u);
        }
        let ocean_mask = 1.0 - smoothstep(-0.18, 0.06, cont_signed);
        let isl = smoothstep(0.28, 0.78, n3);
        total = total + isl * max_h * 0.48 * ocean_mask * w_isl;
    }

    return vec2<f32>(total, cont_signed);
}

// --- Meso + Fine Layers (Layers 8..11 + Layer 21 Sand Grains) ---
// Evaluates Lakes (8), Glaciers & Valleys (9), Individual Mountains (10), Sand Dunes & Hills (11),
// and fine rocky/sand micro-relief (4m down to 2mm coarse sand grains).
fn evaluate_body_fine_octaves(
    body: BodyGpu,
    p: vec3<f32>,
    d_after_macro: f32,
    cont_signed: f32,
    voxel_spacing: f32,
) -> f32 {
    let max_h = body.cam_frac_1m.w;
    let seed = body.meta_u32.x;
    let rough_boost = 0.75 + body.basin_rough.w * 0.55;
    let dune_frac = body.biome_params.z;
    let local_macro = p - body.rel_pos_radius.xyz;
    let cam_cell = body.cam_cell_1m.xyz;
    let cam_frac_p = body.cam_frac_1m.xyz + p;
    let use_split = body.ridge_dist.w < 1.5e9;
    let land_mask = smoothstep(-0.04, 0.12, cont_signed);

    var fine: f32 = 0.0;
    if (abs(d_after_macro) > max_h * 0.22 + 24.0) {
        return 0.0;
    }

    // Layer 8: Inland Lakes (~50 km span, 16384m wavelength)
    let w_lake = pixel_layer_weight(50000.0, voxel_spacing);
    if (w_lake > 0.0001 && land_mask > 0.01 && abs(d_after_macro) < max_h * 0.25) {
        let n_lake = select(
            value_noise_split(vec3<i32>(0), local_macro * (1.0 / 16384.0), seed + 388u),
            value_noise_pow2_ge1(cam_cell, cam_frac_p, 14u, 1.0 / 16384.0, seed + 388u),
            use_split,
        );
        let basin = smoothstep(-0.42, -0.78, n_lake);
        fine = fine - basin * max_h * 0.075 * land_mask * w_lake;
    }

    // Layer 9: Glaciers & U-shaped Valleys (~20 km span, 4096m wavelength)
    let w_val = pixel_layer_weight(20000.0, voxel_spacing);
    let val_amp = max_h * 0.036 * rough_boost;
    if (w_val > 0.0001 && abs(d_after_macro - fine) < val_amp * 4.0) {
        let n_val = select(
            value_noise_split(vec3<i32>(0), local_macro * (1.0 / 4096.0), seed + 485u),
            value_noise_pow2_ge1(cam_cell, cam_frac_p, 12u, 1.0 / 4096.0, seed + 485u),
            use_split,
        );
        let u_valley = sqrt(n_val * n_val + 0.02) - 0.55;
        fine = fine + u_valley * val_amp * w_val;
    }

    // Layer 10: Individual Mountains (~5 km span, 1024m & 256m wavelengths)
    let w_peak = pixel_layer_weight(5000.0, voxel_spacing);
    let p0_amp = max_h * 0.018 * rough_boost;
    if (w_peak > 0.0001 && abs(d_after_macro - fine) < p0_amp * 4.5) {
        let n_p0 = select(
            value_noise_split(vec3<i32>(0), local_macro * (1.0 / 1024.0), seed + 582u),
            value_noise_pow2_ge1(cam_cell, cam_frac_p, 10u, 1.0 / 1024.0, seed + 582u),
            use_split,
        );
        fine = fine + smooth_ridge(n_p0) * p0_amp * w_peak;

        let w_p1 = pixel_layer_weight(1200.0, voxel_spacing);
        let p1_amp = max_h * 0.0055 * rough_boost;
        if (w_p1 > 0.0001 && abs(d_after_macro - fine) < p1_amp * 4.5) {
            let n_p1 = select(
                value_noise_split(vec3<i32>(0), local_macro * (1.0 / 256.0), seed + 679u),
                value_noise_pow2_ge1(cam_cell, cam_frac_p, 8u, 1.0 / 256.0, seed + 679u),
                use_split,
            );
            fine = fine + smooth_ridge(n_p1) * p1_amp * w_p1;
        }
    }

    // Layer 11: Sand Dunes & Hills (~100 m span, 64m hills + 16m directional wind-sculpted dunes)
    let w_dune = pixel_layer_weight(120.0, voxel_spacing);
    let hill_amp = max_h * 0.0016 * rough_boost;
    if (w_dune > 0.0001 && abs(d_after_macro - fine) < max(hill_amp * 4.5, 16.0)) {
        let n_hill = select(
            value_noise_split(vec3<i32>(0), local_macro * (1.0 / 64.0), seed + 776u),
            value_noise_pow2_ge1(cam_cell, cam_frac_p, 6u, 1.0 / 64.0, seed + 776u),
            use_split,
        );
        fine = fine + n_hill * hill_amp * w_dune;

        let w_d16 = pixel_layer_weight(35.0, voxel_spacing);
        let d16_amp = clamp(max_h * 0.00045, 0.45, 3.2);
        if (w_d16 > 0.0001 && abs(d_after_macro - fine) < d16_amp * 4.5) {
            let n_w = select(
                value_noise_split(vec3<i32>(0), local_macro * (1.0 / 16.0), seed + 873u),
                value_noise_pow2_ge1(cam_cell, cam_frac_p, 4u, 1.0 / 16.0, seed + 873u),
                use_split,
            );
            let dune_strength = clamp(dune_frac, 0.05, 1.0);
            // Precision-safe wrapped phase on 16m repeat cell
            let rx = f32(cam_cell.x & 15) + cam_frac_p.x;
            let rz = f32(cam_cell.z & 15) + cam_frac_p.z;
            let phase = (rx * 0.78 + rz * 0.62) * (6.2831853 / 16.0) + n_w * 2.2;
            let dune_wave = sin(phase) + 0.32 * sin(2.0 * phase - 0.6);
            fine = fine + (n_w * 0.45 + dune_wave * 0.55 * dune_strength) * d16_amp * w_d16;
        }
    }

    // Fine rocky/soil micro-octaves + Layer 21: Coarse Sand Grains (4m down to 2mm)
    if (!use_split) {
        return fine;
    }

    let w_4m = pixel_layer_weight(8.8, voxel_spacing);
    if (w_4m > 0.0001 && abs(d_after_macro - fine) < 1.8) {
        let n = value_noise_pow2_ge1(cam_cell, cam_frac_p, 2u, 0.25, seed + 970u);
        fine = fine + n * 0.22 * rough_boost * w_4m;
    }

    let w_1m = pixel_layer_weight(2.2, voxel_spacing);
    if (w_1m > 0.0001 && abs(d_after_macro - fine) < 0.6) {
        let n = value_noise_split(cam_cell, cam_frac_p, seed + 1067u);
        fine = fine + n * 0.065 * rough_boost * w_1m;
    }

    let w_25cm = pixel_layer_weight(0.55, voxel_spacing);
    if (w_25cm > 0.0001 && abs(d_after_macro - fine) < 0.18) {
        let n = value_noise_pow2_lt1(cam_cell, cam_frac_p, 4i, 4.0, seed + 1164u);
        fine = fine + n * 0.018 * rough_boost * w_25cm;
    }

    let w_6cm = pixel_layer_weight(0.14, voxel_spacing);
    if (w_6cm > 0.0001 && abs(d_after_macro - fine) < 0.06) {
        let n = value_noise_pow2_lt1(cam_cell, cam_frac_p, 16i, 16.0, seed + 1261u);
        fine = fine + n * 0.0048 * rough_boost * w_6cm;
    }

    let grain_boost = 0.7 + 0.8 * dune_frac;
    let w_15mm = pixel_layer_weight(0.035, voxel_spacing);
    if (w_15mm > 0.0001 && abs(d_after_macro - fine) < 0.02) {
        let n = value_noise_pow2_lt1(cam_cell, cam_frac_p, 64i, 64.0, seed + 1358u);
        fine = fine + n * 0.0014 * grain_boost * w_15mm;
    }

    // Layer 21: Coarse Sand Grains (~1-2mm micro-relief at ant level)
    let w_sand = pixel_layer_weight(0.0085, voxel_spacing);
    if (w_sand > 0.0001 && abs(d_after_macro - fine) < 0.008) {
        let n = value_noise_pow2_lt1(cam_cell, cam_frac_p, 256i, 256.0, seed + 1455u);
        fine = fine + n * 0.00045 * grain_boost * w_sand;
    }

    return fine;
}

// --- 2D Cube-Face Tangent-Plane Cell Lookup for Surface Props (Layers 12..20) ---
// Uses the 2 axes orthogonal to the dominant component of `body.radial_up_shell.xyz` so prop cells
// NEVER slice vertically or diagonally across sloped hillsides, keeping the SDF C1 continuous!

struct PropCell2D {
    id: vec2<i32>,
    duv: vec2<f32>,
};

fn tangent_axes_i32(v: vec3<i32>, face: u32) -> vec2<i32> {
    if (face == 0u) {
        return vec2<i32>(v.x, v.z);
    } else if (face == 1u) {
        return vec2<i32>(v.y, v.z);
    }
    return vec2<i32>(v.x, v.y);
}

fn tangent_axes_f32(v: vec3<f32>, face: u32) -> vec2<f32> {
    if (face == 0u) {
        return vec2<f32>(v.x, v.z);
    } else if (face == 1u) {
        return vec2<f32>(v.y, v.z);
    }
    return vec2<f32>(v.x, v.y);
}

fn dominant_face_u32(up: vec3<f32>) -> u32 {
    let a = abs(up);
    if (a.y >= a.x && a.y >= a.z) {
        return 0u;
    } else if (a.x >= a.z) {
        return 1u;
    }
    return 2u;
}

fn hash2(ix: i32, iy: i32, seed: u32) -> f32 {
    return hash3(ix, iy, 0i, seed);
}

fn prop_cell_2d_ge1(
    cam_uv: vec2<i32>,
    frac_uv: vec2<f32>,
    shift: u32,
    cell_size: f32,
    inv_cell: f32,
) -> PropCell2D {
    let mask = (1i << shift) - 1i;
    let q = vec2<i32>(cam_uv.x >> shift, cam_uv.y >> shift);
    let r = vec2<i32>(cam_uv.x & mask, cam_uv.y & mask);
    let sc = (vec2<f32>(r) + frac_uv) * inv_cell;
    let fl = floor(sc);
    let id = q + vec2<i32>(fl);
    let duv = (sc - fl - 0.5) * cell_size;
    return PropCell2D(id, duv);
}

fn prop_cell_2d_lt1(
    cam_uv: vec2<i32>,
    frac_uv: vec2<f32>,
    inv_cell_i: i32,
    cell_size: f32,
    inv_cell: f32,
) -> PropCell2D {
    let sc = frac_uv * inv_cell;
    let fl = floor(sc);
    let id = cam_uv * inv_cell_i + vec2<i32>(fl);
    let duv = (sc - fl - 0.5) * cell_size;
    return PropCell2D(id, duv);
}

// Evaluates all 100% procedural SDF surface prop layers (Layers 12..20):
//   1.0 = Tree Trunk, 2.0 = Tree Canopy, 3.0 = Boulder, 4.0 = Bush/Shrub,
//   5.0 = Cobble/Large Rock, 6.0 = Pinecone/Fruit/Leaf, 7.0 = Pebble/Acorn/Nut,
//   8.0 = Natural Pellet, 9.0 = Grass Blade, 10.0 = Gravel/Tiny Stone.
// Returns vec3(combined_sdf, winning_prop_id, prop_hash_variation).
fn evaluate_body_props_ex(
    body: BodyGpu,
    p: vec3<f32>,
    d_sphere: f32,
    base_sdf: f32,
    voxel_spacing: f32,
) -> vec3<f32> {
    let ocean_lvl = body.ocean_params.x;
    let wetness = body.ocean_params.z;
    if (voxel_spacing > 6.5 || base_sdf > 12.0 || base_sdf < -1.0 || body.ridge_dist.w > 1.5e9) {
        return vec3<f32>(base_sdf, 0.0, 0.0);
    }
    if (wetness > 0.5 && d_sphere < ocean_lvl + 2.0) {
        return vec3<f32>(base_sdf, 0.0, 0.0);
    }

    let radial_up = body_radial_up(body, p);
    let face = dominant_face_u32(body.radial_up_shell.xyz);
    let cam_uv = tangent_axes_i32(body.cam_cell_1m.xyz, face);
    let frac_uv = tangent_axes_f32(body.cam_frac_1m.xyz + p, face);
    let seed = body.meta_u32.x;
    let max_h = max(body.cam_frac_1m.w, 1.0);
    let alt_frac = clamp((d_sphere - ocean_lvl) / max_h, 0.0, 1.0);
    let lat = abs(radial_up.y);
    let ice_line = 1.0 - body.ocean_params.w * 0.95;
    let ice_suppress = 1.0 - smoothstep(ice_line - 0.12, ice_line + 0.06, lat + alt_frac * 0.55);
    let flora_local = body.biome_params.y * ice_suppress * (1.0 - smoothstep(0.40, 0.65, alt_frac));
    let rock_factor = clamp(1.0 - body.biome_params.x * 0.55 + alt_frac * 0.5, 0.25, 1.0);

    var d = base_sdf;
    var prop_id: f32 = 0.0;
    var prop_var: f32 = 0.0;

    // --- Layer 12: Trees (16m 2D cell, ~8-11m canopy, upright trunk + organic 3D round canopy) ---
    let w_tree = smoothstep(6.2, 1.8, voxel_spacing);
    if (w_tree > 0.005 && flora_local > 0.06 && base_sdf < 11.5 && base_sdf > -0.6) {
        let pc = prop_cell_2d_ge1(cam_uv, frac_uv, 4u, 16.0, 0.0625);
        let edge_fade = smoothstep(7.8, 5.8, max(abs(pc.duv.x), abs(pc.duv.y)));
        if (edge_fade > 0.001) {
            let h = hash2(pc.id.x, pc.id.y, seed + 1777u);
            let thresh = 1.0 - 0.34 * flora_local;
            if (h > thresh) {
                let jx = (hash2(pc.id.x, pc.id.y, seed + 1789u) - 0.5) * 3.4;
                let jy = (hash2(pc.id.x, pc.id.y, seed + 1801u) - 0.5) * 3.4;
                let off = pc.duv - vec2<f32>(jx, jy);
                let r_horiz = length(off);

                let size_v = clamp((h - thresh) / max(1.0 - thresh, 0.01), 0.0, 1.0);
                let s_w = w_tree * edge_fade;
                let trunk_h = (3.2 + size_v * 2.4) * w_tree;
                let trunk_r = (0.32 + size_v * 0.20) * w_tree * clamp(1.0 - base_sdf / max(trunk_h * 1.8, 0.1), 0.5, 1.0);
                let dy_t = max(max(base_sdf - trunk_h, 0.0), -base_sdf);
                let dr_t = r_horiz - trunk_r;
                let d_trunk = (length(vec2<f32>(max(dr_t, 0.0), dy_t)) + min(max(dr_t, base_sdf - trunk_h), 0.0)) * 0.92;

                let canopy_r = (2.0 + size_v * 1.8) * w_tree;
                let canopy_y = trunk_h + canopy_r * 0.65;
                let c_dy = (base_sdf - canopy_y) * 1.05;
                let bump = 0.16 * canopy_r * (sin(off.x * 2.1 + h * 19.0) * cos(off.y * 2.1 + base_sdf * 1.6));
                let d_canopy = (sqrt(r_horiz * r_horiz + c_dy * c_dy) - canopy_r + bump) * 0.88;

                let d_t_blended = mix(base_sdf, smin_poly(d, d_trunk, 0.22 * w_tree), s_w);
                if (d_t_blended < d) {
                    d = d_t_blended;
                    if (d_trunk < base_sdf - 0.02 && d_trunk <= d_canopy) {
                        prop_id = 1.0;
                        prop_var = size_v;
                    }
                }
                let d_c_blended = mix(base_sdf, smin_poly(d, d_canopy, 0.30 * w_tree), s_w);
                if (d_c_blended < d) {
                    d = d_c_blended;
                    if (d_canopy < base_sdf - 0.02 && d_canopy < d_trunk) {
                        prop_id = 2.0;
                        prop_var = size_v;
                    }
                }
            }
        }
    }

    // --- Layer 13: Boulders (4m 2D cell, ~2.5m round faceted 3D rock) ---
    let w_boulder = smoothstep(3.0, 0.8, voxel_spacing);
    if (w_boulder > 0.005 && base_sdf < 2.2 && base_sdf > -0.5) {
        let pc = prop_cell_2d_ge1(cam_uv, frac_uv, 2u, 4.0, 0.25);
        let edge_fade = smoothstep(1.95, 1.45, max(abs(pc.duv.x), abs(pc.duv.y)));
        if (edge_fade > 0.001) {
            let h = hash2(pc.id.x, pc.id.y, seed + 2111u);
            let thresh = 0.84 - 0.12 * rock_factor;
            if (h > thresh) {
                let v = clamp((h - thresh) / max(1.0 - thresh, 0.01), 0.0, 1.0);
                let jx = (hash2(pc.id.x, pc.id.y, seed + 2129u) - 0.5) * 0.9;
                let jy = (hash2(pc.id.x, pc.id.y, seed + 2141u) - 0.5) * 0.9;
                let off = pc.duv - vec2<f32>(jx, jy);
                let r = (0.36 + v * 0.72) * w_boulder;
                let r_h = length(off);
                let dy = (base_sdf - r * 0.38) * 1.18;
                let facet = 0.09 * r * (cos(off.x * 3.4 + h * 11.0) + sin(off.y * 3.4 - base_sdf * 2.8));
                let d_b = (sqrt(r_h * r_h + dy * dy) - r + facet) * 0.88;
                let d_bl = mix(d, smin_poly(d, d_b, r * 0.20), edge_fade);
                if (d_bl < d) {
                    d = d_bl;
                    if (d_b < base_sdf - 0.01) {
                        prop_id = 3.0;
                        prop_var = v;
                    }
                }
            }
        }
    }

    // --- Layer 14: Bushes & Tall Shrubs (4m 2D cell, ~1.8m lumpy 3D foliage) ---
    let w_bush = smoothstep(2.0, 0.5, voxel_spacing);
    if (w_bush > 0.005 && flora_local > 0.04 && base_sdf < 2.0 && base_sdf > -0.4) {
        let pc = prop_cell_2d_ge1(cam_uv, frac_uv, 2u, 4.0, 0.25);
        let edge_fade = smoothstep(1.95, 1.45, max(abs(pc.duv.x), abs(pc.duv.y)));
        if (edge_fade > 0.001) {
            let h = hash2(pc.id.x, pc.id.y, seed + 2477u);
            let thresh = 1.0 - 0.26 * flora_local;
            if (h > thresh) {
                let v = clamp((h - thresh) / max(1.0 - thresh, 0.01), 0.0, 1.0);
                let jx = (hash2(pc.id.x, pc.id.y, seed + 2491u) - 0.5) * 0.9;
                let jy = (hash2(pc.id.x, pc.id.y, seed + 2503u) - 0.5) * 0.9;
                let off = pc.duv - vec2<f32>(jx, jy);
                let r = (0.38 + v * 0.52) * w_bush;
                let r_h = length(off);
                let dy = (base_sdf - r * 0.55) * 1.05;
                let lump = 0.14 * r * sin(off.x * 4.8 + h * 17.0) * cos(off.y * 4.8 + base_sdf * 3.8);
                let d_sh = (sqrt(r_h * r_h + dy * dy) - r + lump) * 0.88;
                let d_bl = mix(d, smin_poly(d, d_sh, r * 0.22), edge_fade);
                if (d_bl < d) {
                    d = d_bl;
                    if (d_sh < base_sdf - 0.01) {
                        prop_id = 4.0;
                        prop_var = v;
                    }
                }
            }
        }
    }

    // Single fast guard for ALL surface-micro & ant-scale prop layers (Layers 15..20)
    if (voxel_spacing > 0.45 || base_sdf > 0.28 || base_sdf < -0.10) {
        return vec3<f32>(d, prop_id, prop_var);
    }

    // --- Layer 15: Cobbles & Large Rocks (0.5m 2D cell, ~15cm span) ---
    let w_cobble = smoothstep(0.45, 0.12, voxel_spacing);
    if (w_cobble > 0.005) {
        let pc = prop_cell_2d_lt1(cam_uv, frac_uv, 2i, 0.5, 2.0);
        let edge_fade = smoothstep(0.24, 0.18, max(abs(pc.duv.x), abs(pc.duv.y)));
        if (edge_fade > 0.001) {
            let h = hash2(pc.id.x, pc.id.y, seed + 2903u);
            let thresh = 0.78 - 0.12 * rock_factor;
            if (h > thresh) {
                let v = clamp((h - thresh) / max(1.0 - thresh, 0.01), 0.0, 1.0);
                let r = (0.042 + v * 0.055) * w_cobble;
                let r_h = length(pc.duv);
                let dy = (base_sdf - r * 0.30) * 1.35;
                let d_c = (sqrt(r_h * r_h + dy * dy) - r) * 0.90;
                let d_bl = mix(d, smin_poly(d, d_c, r * 0.22), edge_fade);
                if (d_bl < d) {
                    d = d_bl;
                    if (d_c < base_sdf - 0.002) {
                        prop_id = 5.0;
                        prop_var = v;
                    }
                }
            }
        }
    }

    // --- Layer 16: Pinecones, Fruit & Leaves (0.25m 2D cell, ~10cm span, flora-gated) ---
    let w_leaf = smoothstep(0.25, 0.06, voxel_spacing);
    if (w_leaf > 0.005 && flora_local > 0.05 && base_sdf < 0.12) {
        let pc = prop_cell_2d_lt1(cam_uv, frac_uv, 4i, 0.25, 4.0);
        let edge_fade = smoothstep(0.12, 0.09, max(abs(pc.duv.x), abs(pc.duv.y)));
        if (edge_fade > 0.001) {
            let h = hash2(pc.id.x, pc.id.y, seed + 3319u);
            let thresh = 1.0 - 0.30 * flora_local;
            if (h > thresh) {
                let v = clamp((h - thresh) / max(1.0 - thresh, 0.01), 0.0, 1.0);
                let r = (0.022 + v * 0.028) * w_leaf;
                let r_h = length(pc.duv);
                let squash = select(1.4, 2.5, v < 0.55);
                let dy = (base_sdf - r * 0.22) * squash;
                let d_l = (sqrt(r_h * r_h + dy * dy) - r) * 0.88;
                let d_bl = mix(d, smin_poly(d, d_l, r * 0.18), edge_fade);
                if (d_bl < d) {
                    d = d_bl;
                    if (d_l < base_sdf - 0.001) {
                        prop_id = 6.0;
                        prop_var = v;
                    }
                }
            }
        }
    }

    // --- Layer 17: Pebbles / Acorns & Nuts (0.0625m 2D cell, ~3cm span) ---
    let w_peb = smoothstep(0.09, 0.02, voxel_spacing);
    if (w_peb > 0.005 && base_sdf < 0.05) {
        let pc = prop_cell_2d_lt1(cam_uv, frac_uv, 16i, 0.0625, 16.0);
        let edge_fade = smoothstep(0.030, 0.022, max(abs(pc.duv.x), abs(pc.duv.y)));
        if (edge_fade > 0.001) {
            let h = hash2(pc.id.x, pc.id.y, seed + 3709u);
            if (h > 0.72) {
                let v = (h - 0.72) / 0.28;
                let r = (0.007 + v * 0.010) * w_peb;
                let r_h = length(pc.duv);
                let dy = (base_sdf - r * 0.32) * 1.3;
                let d_p = (sqrt(r_h * r_h + dy * dy) - r) * 0.90;
                let d_bl = mix(d, smin_poly(d, d_p, r * 0.20), edge_fade);
                if (d_bl < d) {
                    d = d_bl;
                    if (d_p < base_sdf - 0.0005) {
                        prop_id = 7.0;
                        prop_var = v;
                    }
                }
            }
        }
    }

    // --- Layer 18: Natural Pellets (0.03125m 2D cell, ~1cm span) ---
    let w_pel = smoothstep(0.035, 0.008, voxel_spacing);
    if (w_pel > 0.005 && (flora_local > 0.04 || body.biome_params.x > 0.2) && base_sdf < 0.020) {
        let pc = prop_cell_2d_lt1(cam_uv, frac_uv, 32i, 0.03125, 32.0);
        let edge_fade = smoothstep(0.015, 0.011, max(abs(pc.duv.x), abs(pc.duv.y)));
        if (edge_fade > 0.001) {
            let h = hash2(pc.id.x, pc.id.y, seed + 4127u);
            if (h > 0.82) {
                let v = (h - 0.82) / 0.18;
                let r = (0.0028 + v * 0.0032) * w_pel;
                let r_h = length(pc.duv);
                let dy = (base_sdf - r * 0.35) * 1.2;
                let d_pl = (sqrt(r_h * r_h + dy * dy) - r) * 0.92;
                let d_bl = mix(d, min(d, d_pl), edge_fade);
                if (d_bl < d) {
                    d = d_bl;
                    if (d_pl < base_sdf - 0.0002) {
                        prop_id = 8.0;
                        prop_var = v;
                    }
                }
            }
        }
    }

    // --- Layer 19: Grass Blades (0.03125m 2D cell, ~5mm width x ~4.5cm tall tapered blade tufts) ---
    let w_grass = smoothstep(0.025, 0.006, voxel_spacing);
    if (w_grass > 0.005 && flora_local > 0.05 && base_sdf < 0.065) {
        let pc = prop_cell_2d_lt1(cam_uv, frac_uv, 32i, 0.03125, 32.0);
        let edge_fade = smoothstep(0.015, 0.011, max(abs(pc.duv.x), abs(pc.duv.y)));
        if (edge_fade > 0.001) {
            let h = hash2(pc.id.x, pc.id.y, seed + 4549u);
            let thresh = 1.0 - 0.60 * flora_local;
            if (h > thresh) {
                let v = clamp((h - thresh) / max(1.0 - thresh, 0.01), 0.0, 1.0);
                let blade_h = (0.026 + v * 0.030) * w_grass;
                let t_h = clamp(base_sdf / max(blade_h, 0.001), 0.0, 1.0);
                let lean = vec2<f32>(
                    (hash2(pc.id.x, pc.id.y, seed + 4561u) - 0.5) * 0.010 * t_h * t_h,
                    (hash2(pc.id.x, pc.id.y, seed + 4567u) - 0.5) * 0.010 * t_h * t_h,
                );
                let r_h = length(pc.duv - lean);
                let blade_r = mix(0.0036, 0.0008, t_h) * w_grass;
                let dy_g = max(max(base_sdf - blade_h, 0.0), -base_sdf);
                let dr_g = r_h - blade_r;
                let d_g = (length(vec2<f32>(max(dr_g, 0.0), dy_g)) + min(max(dr_g, base_sdf - blade_h), 0.0)) * 0.88;
                let d_bl = mix(d, min(d, d_g), edge_fade);
                if (d_bl < d) {
                    d = d_bl;
                    if (d_g < base_sdf - 0.0002) {
                        prop_id = 9.0;
                        prop_var = v;
                    }
                }
            }
        }
    }

    // --- Layer 20: Gravel & Tiny Stones (0.015625m 2D cell, ~3mm span) ---
    let w_gravel = smoothstep(0.012, 0.003, voxel_spacing);
    if (w_gravel > 0.005 && base_sdf < 0.012) {
        let pc = prop_cell_2d_lt1(cam_uv, frac_uv, 64i, 0.015625, 64.0);
        let edge_fade = smoothstep(0.0075, 0.0055, max(abs(pc.duv.x), abs(pc.duv.y)));
        if (edge_fade > 0.001) {
            let h = hash2(pc.id.x, pc.id.y, seed + 4993u);
            if (h > 0.65) {
                let v = (h - 0.65) / 0.35;
                let r = (0.0013 + v * 0.0016) * w_gravel;
                let r_h = length(pc.duv);
                let dy = (base_sdf - r * 0.25) * 1.4;
                let d_gr = (sqrt(r_h * r_h + dy * dy) - r) * 0.92;
                let d_bl = mix(d, min(d, d_gr), edge_fade);
                if (d_bl < d) {
                    d = d_bl;
                    if (d_gr < base_sdf - 0.0001) {
                        prop_id = 10.0;
                        prop_var = v;
                    }
                }
            }
        }
    }

    return vec3<f32>(d, prop_id, prop_var);
}

fn evaluate_body_props(body: BodyGpu, p: vec3<f32>, base_sdf: f32, voxel_spacing: f32) -> f32 {
    let d_sph = precise_sphere_sdf(body, p);
    return evaluate_body_props_ex(body, p, d_sph, base_sdf, voxel_spacing).x;
}

// --- Complete Single-Body SDF (Terrain + Props + Analytical Ocean Union) ---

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

    if (abs(d_sphere) >= max_h * 1.05 + 16.0 || max_h <= 0.0) {
        return d_sphere;
    }

    var total: f32 = 0.0;
    var cont_signed: f32 = body.biome_params.w;
    var d_after_macro: f32;
    let fast_close = use_split && cam_shell <= radius * 0.25 && dot(p, p) < 10000.0 && voxel_spacing < 2.0;

    if (fast_close) {
        let macro_delta = dot(body.macro_grad_shell.xyz, p);
        total = body.far_tint.w + macro_delta;
        d_after_macro = body.macro_grad_shell.w + sph_delta - macro_delta;
    } else {
        let macro_res = eval_macro_layers_gpu(body, p, voxel_spacing);
        total = macro_res.x;
        cont_signed = macro_res.y;
        d_after_macro = d_sphere - total;
    }

    let disp_fine = evaluate_body_fine_octaves(body, p, d_after_macro, cont_signed, voxel_spacing);
    let total_disp = total + disp_fine;
    var d = select(
        d_sphere - clamp(total_disp, -max_h, max_h),
        d_after_macro - disp_fine,
        fast_close && abs(total_disp) <= max_h,
    );

    // Surface props (Layers 12..20)
    d = evaluate_body_props_ex(body, p, d_sphere, d, voxel_spacing).x;

    // Layer 3: Analytical liquid/frozen ocean surface union
    let ocean_lvl = body.ocean_params.x;
    let ocean_frac = body.ocean_params.y;
    let wetness = body.ocean_params.z;
    if (wetness > 0.15 && ocean_frac > 0.02) {
        let d_ocean = d_sphere - ocean_lvl;
        d = min(d, d_ocean);
    }

    return d;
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

// --- Per-Hit Hierarchical Material Classifier (Evaluated ONCE on Surface Hit) ---

fn evaluate_body_material(
    body: BodyGpu,
    p: vec3<f32>,
    normal: vec3<f32>,
    hit_voxel: f32,
    ray_dist: f32,
) -> SurfaceMat {
    let max_h = max(body.cam_frac_1m.w, 1.0);
    let d_sphere = precise_sphere_sdf(body, p);
    let ocean_lvl = body.ocean_params.x;
    let ocean_frac = body.ocean_params.y;
    let wetness = body.ocean_params.z;
    let ice_frac = body.ocean_params.w;
    let flora_density = body.biome_params.y;
    let dune_frac = body.biome_params.z;

    let radial_up = body_radial_up(body, p);
    let slope = clamp(1.0 - max(dot(normal, radial_up), 0.0), 0.0, 1.0);
    let alt_rel = (d_sphere - ocean_lvl) / max_h;
    let alt_norm = clamp(alt_rel * 0.5 + 0.5, 0.0, 1.0);
    let lat = abs(radial_up.y);

    // Conserved far-space blend weight
    let far_blend = smoothstep(body.rel_pos_radius.w * 3.0, body.rel_pos_radius.w * 20.0, ray_dist);

    // 1. Check Layer 3 Ocean & Layer 8 Lake Water Surfaces
    let is_ocean_hit = wetness > 0.15 && ocean_frac > 0.02 && abs(d_sphere - ocean_lvl) <= max(hit_voxel * 2.2, 0.35);
    if (is_ocean_hit) {
        // Estimate underlying bathymetry depth for coastal shallow turquoise -> deep ocean gradient
        let macro_res = eval_macro_layers_gpu(body, p, max(hit_voxel, 16.0));
        let depth = max(0.0, ocean_lvl - macro_res.x);
        let depth_t = smoothstep(0.0, max_h * 0.22, depth);
        let shallow_col = mix(body.ocean_col_arch.rgb * 1.65 + vec3<f32>(0.02, 0.09, 0.08), body.basin_rough.rgb, 0.35);
        var water_col = mix(shallow_col, body.ocean_col_arch.rgb, depth_t);

        // Polar sea ice / frozen glacial oceans
        let sea_ice_mask = smoothstep(1.0 - ice_frac * 0.85, 1.0 - ice_frac * 0.45, lat);
        if (wetness < 0.5) {
            // Frozen glacial sea
            water_col = mix(water_col, body.ice_col_pad.rgb, 0.65 + 0.30 * sea_ice_mask);
            let final_col = mix(water_col, body.far_tint.rgb, far_blend);
            return SurfaceMat(final_col, 0.28, 0.55, 0.35);
        }
        // Subtle shoreline surf foam where depth is shallow
        let foam = (1.0 - smoothstep(0.0, max_h * 0.012, depth)) * (1.0 - far_blend);
        water_col = mix(water_col, vec3<f32>(0.86, 0.91, 0.94), foam * 0.55);
        water_col = mix(water_col, body.ice_col_pad.rgb, sea_ice_mask * 0.92);
        let final_col = mix(water_col, body.far_tint.rgb, far_blend);
        let rough = mix(0.08, 0.30, sea_ice_mask);
        let spec = mix(0.85, 0.45, sea_ice_mask);
        return SurfaceMat(final_col, rough, spec, 1.0 - sea_ice_mask);
    }

    // 2. Dry Ocean Basins / Dried Lakebeds on Arid & Rocky Worlds (wetness == 0)
    var col = body.plain_albedo.rgb;
    var rough = body.basin_rough.w;
    var spec_s: f32 = 0.22;

    if (d_sphere < ocean_lvl + max_h * 0.01) {
        // Exposed dried-up ocean seabed / salt flat / basalt mare
        let dry_t = smoothstep(-max_h * 0.25, 0.0, d_sphere - ocean_lvl);
        col = mix(body.ocean_col_arch.rgb, body.basin_rough.rgb, dry_t);
        rough = clamp(body.basin_rough.w + 0.08, 0.25, 0.92);
    } else {
        // Continents, Islands, Plains, Sand Dunes, Vegetation, Mountain Ranges & Peaks
        let beach_mask = (1.0 - smoothstep(0.0, 0.016, alt_rel)) * clamp(ocean_frac * 2.0 + dune_frac, 0.0, 1.0);
        let dune_mask = clamp(dune_frac * 0.65 * (1.0 - smoothstep(0.08, 0.36, alt_rel)) * (1.0 - smoothstep(0.18, 0.42, slope)) + beach_mask * 0.85, 0.0, 1.0);
        let ice_line = 1.0 - ice_frac * 0.95;
        let glacier_mask = smoothstep(ice_line - 0.14, ice_line + 0.05, lat + alt_rel * 0.72);
        let flora_mask = flora_density
            * smoothstep(0.005, 0.028, alt_rel)
            * (1.0 - smoothstep(0.36, 0.58, alt_rel))
            * (1.0 - smoothstep(0.28, 0.56, slope))
            * (1.0 - glacier_mask);

        // Base continent plain -> sand dune -> rich flora -> mountain ridge -> snow peak
        col = mix(body.plain_albedo.rgb, body.dune_col_pad.rgb, dune_mask);
        col = mix(col, body.flora_col_pad.rgb, clamp(flora_mask * 1.15, 0.0, 0.94));
        col = mix(col, body.ridge_dist.rgb, smoothstep(0.34, 0.66, alt_rel));
        col = mix(col, body.peak_pad.rgb, smoothstep(0.64, 0.92, alt_rel));

        // Exposed rock strata on steeper cliff/mountain slopes
        col = mix(col, body.ridge_dist.rgb * 0.86, smoothstep(0.24, 0.62, slope) * 0.75);

        // Layer 8: Inland Lake Tint / Salt Playa inside carved lake depressions
        if (hit_voxel < 25000.0 && body.ridge_dist.w < 1.5e9) {
            let n_lake = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, 14u, 1.0 / 16384.0, body.meta_u32.x + 388u);
            let lake_m = smoothstep(-0.52, -0.70, n_lake) * (1.0 - smoothstep(0.25, 0.50, slope));
            if (lake_m > 0.05) {
                if (wetness > 0.5) {
                    let lake_col = body.ocean_col_arch.rgb * vec3<f32>(0.95, 1.25, 1.05);
                    col = mix(col, lake_col, lake_m * 0.90);
                    rough = mix(rough, 0.10, lake_m);
                    spec_s = mix(spec_s, 0.78, lake_m);
                } else {
                    // Dried salt/clay lakebed
                    let playa = mix(body.dune_col_pad.rgb, vec3<f32>(0.76, 0.72, 0.65), 0.55);
                    col = mix(col, playa, lake_m * 0.75);
                }
            }
        }

        // Layer 9: Glaciers & Polar Ice Sheets
        col = mix(col, body.ice_col_pad.rgb, glacier_mask * 0.92);
        rough = mix(rough, 0.28, glacier_mask);
        spec_s = mix(spec_s, 0.42, glacier_mask);
    }

    // 3. Per-Prop Material Classification (Layers 12..20) when close enough to see props
    if (hit_voxel < 6.5 && body.ridge_dist.w < 1.5e9) {
        let fast_close = body.radial_up_shell.w <= body.rel_pos_radius.w * 0.25 && dot(p, p) < 10000.0 && hit_voxel < 2.0;
        var d_after_macro: f32;
        var cont_s: f32 = body.biome_params.w;
        if (fast_close) {
            let macro_delta = dot(body.macro_grad_shell.xyz, p);
            let sph_delta = precise_sphere_delta(body, p);
            d_after_macro = body.macro_grad_shell.w + sph_delta - macro_delta;
        } else {
            let macro_res = eval_macro_layers_gpu(body, p, hit_voxel);
            d_after_macro = d_sphere - macro_res.x;
            cont_s = macro_res.y;
        }
        let disp_fine = evaluate_body_fine_octaves(body, p, d_after_macro, cont_s, hit_voxel);
        let base_d = d_after_macro - disp_fine;
        let pr = evaluate_body_props_ex(body, p, d_sphere, base_d, hit_voxel);
        let pid = pr.y;
        let pvar = pr.z;

        if (pid > 0.5) {
            if (pid < 1.5) {
                // Layer 12a: Tree Trunk (bark brown derived from plain/ridge)
                col = mix(vec3<f32>(0.22, 0.14, 0.08), body.ridge_dist.rgb * 0.45, 0.35) * (0.85 + 0.30 * pvar);
                rough = 0.88;
                spec_s = 0.08;
            } else if (pid < 2.5) {
                // Layer 12b: Tree Canopy (parent flora tint with per-tree hue/value variation)
                let canopy_tint = body.flora_col_pad.rgb * vec3<f32>(0.85 + 0.32 * pvar, 0.92 + 0.24 * pvar, 0.82 + 0.20 * (1.0 - pvar));
                col = clamp(canopy_tint, vec3<f32>(0.02), vec3<f32>(0.95));
                rough = 0.86;
                spec_s = 0.10;
            } else if (pid < 3.5) {
                // Layer 13: Boulder (parent rock/ridge mineral tint)
                col = mix(body.ridge_dist.rgb, body.plain_albedo.rgb, 0.30) * (0.82 + 0.34 * pvar);
                rough = 0.78;
                spec_s = 0.18;
            } else if (pid < 4.5) {
                // Layer 14: Bush / Tall Shrub (slightly brighter/warmer flora tint)
                col = body.flora_col_pad.rgb * (0.95 + 0.30 * pvar);
                rough = 0.85;
                spec_s = 0.10;
            } else if (pid < 5.5) {
                // Layer 15: Cobbles & Large Rocks
                col = mix(body.ridge_dist.rgb, body.basin_rough.rgb, 0.35) * (0.86 + 0.28 * pvar);
                rough = 0.74;
                spec_s = 0.20;
            } else if (pid < 6.5) {
                // Layer 16: Pinecones, Fruit & Fallen Leaves (warm autumn/bark/fruit tones matching parent flora)
                let leaf_col = mix(body.flora_col_pad.rgb * vec3<f32>(1.45, 0.95, 0.55), vec3<f32>(0.42, 0.22, 0.10), pvar);
                col = clamp(leaf_col, vec3<f32>(0.03), vec3<f32>(0.92));
                rough = 0.76;
                spec_s = 0.16;
            } else if (pid < 7.5) {
                // Layer 17: Pebbles / Acorns & Nuts
                let acorn_col = vec3<f32>(0.34, 0.21, 0.11);
                let pebble_col = mix(body.ridge_dist.rgb, body.dune_col_pad.rgb, 0.45);
                col = mix(pebble_col, acorn_col, flora_density * 0.65) * (0.85 + 0.30 * pvar);
                rough = 0.68;
                spec_s = 0.22;
            } else if (pid < 8.5) {
                // Layer 18: Natural Pellets
                col = mix(vec3<f32>(0.24, 0.18, 0.12), body.plain_albedo.rgb * 0.65, 0.4) * (0.88 + 0.24 * pvar);
                rough = 0.82;
                spec_s = 0.14;
            } else if (pid < 9.5) {
                // Layer 19: Grass Blades (fresh parent-derived grass green)
                col = body.flora_col_pad.rgb * vec3<f32>(1.05, 1.28, 0.88) * (0.86 + 0.28 * pvar);
                rough = 0.78;
                spec_s = 0.16;
            } else {
                // Layer 20: Gravel & Tiny Stones
                col = mix(body.ridge_dist.rgb, body.dune_col_pad.rgb, 0.40) * (0.78 + 0.42 * pvar);
                rough = 0.72;
                spec_s = 0.22;
            }
        }
    }

    // 4. Micro-scale Grain & Surface Variation (including Layer 21 Coarse Sand Grain sparkle at ant level)
    if (body.ridge_dist.w < 1.5e9) {
        let micro_n = value_noise_pow2_ge1(
            body.cam_cell_1m.xyz,
            body.cam_frac_1m.xyz + p,
            2u,
            0.25,
            body.meta_u32.x + 733u,
        );
        col = col * (0.92 + 0.16 * micro_n);
        if (hit_voxel < 0.015) {
            let grain_n = value_noise_pow2_lt1(
                body.cam_cell_1m.xyz,
                body.cam_frac_1m.xyz + p,
                256i,
                256.0,
                body.meta_u32.x + 1455u,
            );
            let grain_w = pixel_layer_weight(0.0085, hit_voxel);
            col = col * (1.0 + 0.22 * grain_n * grain_w);
        }
    }

    // 5. Smooth scale-conserving transition to `far_tint` at interplanetary distance
    col = mix(col, body.far_tint.rgb, far_blend);
    return SurfaceMat(col, rough, spec_s, 0.0);
}

fn evaluate_body_albedo(
    body: BodyGpu,
    p: vec3<f32>,
    normal: vec3<f32>,
    ray_dist: f32,
) -> vec3<f32> {
    return evaluate_body_material(body, p, normal, max(0.001, ray_dist * 0.001), ray_dist).albedo;
}
