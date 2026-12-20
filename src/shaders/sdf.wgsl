// Shared 21-layer hierarchical procedural SDF, precision-safe noise, material classifier & GPU structs
// Compact loop-based structure keeps register pressure low (<48 regs) while preserving all 21 layers.
// Matches src/solar_system.rs (CPU f64) & src/renderer.rs (BodyGpu = 17 x vec4 = 272 bytes).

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
    ice_col_pad: vec4<f32>,      // rgb = glacier/snow color, w = atmo_height_m
    dune_col_pad: vec4<f32>,     // rgb = sand dune/beach color
    atmo_col_dens: vec4<f32>,    // rgb = atmosphere scatter color, w = atmo_density (0 = airless)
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

struct MaterialPbr {
    base_color_metallic: vec4<f32>,   // rgb = base_color, w = metallic
    rough_spec_opac_aniso: vec4<f32>, // x = roughness, y = specular, z = opacity, w = anisotropy
    emissive_col_str: vec4<f32>,      // rgb = emissive_color, w = emissive_strength
    sss_col_str: vec4<f32>,           // rgb = subsurface_color, w = subsurface_strength
    tangent_water_flags: vec4<f32>,   // x = tangent_mode, y = is_water, z = foliage_sheen, w = detail_gain
};

const MAX_PLANETS_GPU: u32 = 32u;
const MATERIALS_PER_BODY: u32 = 32u;

fn body_material_base(kind: u32, idx: u32) -> u32 {
    return select(MAX_PLANETS_GPU + idx, idx, kind == 1u) * MATERIALS_PER_BODY;
}

const CLIPMAP_LEVELS: u32 = 54u;
const GRID_DIM: u32 = 32u;
const GRID_SLOTS_PER_LEVEL: u32 = 32768u;
const BRICK_RES: u32 = 8u;
const ATLAS_BRICKS_PER_AXIS: u32 = 32u;
const ATLAS_BRICKS_Z: u32 = 128u;
const ATLAS_MAX_BRICKS: u32 = ATLAS_BRICKS_PER_AXIS * ATLAS_BRICKS_PER_AXIS * ATLAS_BRICKS_Z;
const ATLAS_TEXEL_DIM: f32 = 256.0;
const ATLAS_TEXEL_DIM_Z: f32 = 1024.0;
const MAX_BRICKS_PER_FRAME: u32 = 4096u;
const BRICK_NORM_RANGE_FACTOR: f32 = 4.0;

const GPU_CELL_UNINIT: u32 = 0u;
const GPU_CELL_EMPTY: u32 = 1u;
const GPU_CELL_SOLID: u32 = 2u;
const GPU_CELL_BRICK_OFFSET: u32 = 3u;

// Dynamic pixel-driven activation: begins BEFORE 1 px can see `max_span` (0.25..1.25 px).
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

fn hash2(ix: i32, iy: i32, seed: u32) -> f32 {
    return hash3(ix, iy, 0i, seed);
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
    return clamp(mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z) * 1.15, -1.0, 1.0);
}

fn value_noise_pow2_ge1(
    cam_cell_1m: vec3<i32>,
    cam_frac_plus_p: vec3<f32>,
    shift: u32,
    inv_wl: f32,
    seed: u32,
) -> f32 {
    let mask = (1i << shift) - 1i;
    let q = vec3<i32>(cam_cell_1m.x >> shift, cam_cell_1m.y >> shift, cam_cell_1m.z >> shift);
    let r = vec3<i32>(cam_cell_1m.x & mask, cam_cell_1m.y & mask, cam_cell_1m.z & mask);
    return value_noise_split(q, (vec3<f32>(r) + cam_frac_plus_p) * inv_wl, seed);
}

fn value_noise_pow2_lt1(
    cam_cell_1m: vec3<i32>,
    cam_frac_plus_p: vec3<f32>,
    inv_wl_int: i32,
    inv_wl: f32,
    seed: u32,
) -> f32 {
    return value_noise_split(cam_cell_1m * inv_wl_int, cam_frac_plus_p * inv_wl, seed);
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

// --- Compact 4-Iteration Macro Layers (Layers 3, 4, 6, 7): Oceans, Continents, Mountain Ranges, Islands ---
// Single `value_noise_split` call site prevents SPIR-V register blowup!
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
    let wls = array<f32, 4>(
        wl0,
        max(wl0 * 0.42, 16384.0),
        max(radius * 0.12, 16384.0),
        max(radius * 0.045, 16384.0),
    );

    var n0: f32 = 0.0;
    var cont_signed: f32 = 0.0;
    var total: f32 = 0.0;

    for (var oct: u32 = 0u; oct < 4u; oct = oct + 1u) {
        var w_layer: f32 = w_cont;
        if (oct == 2u) {
            w_layer = pixel_layer_weight(1.2e6, voxel_spacing);
        } else if (oct == 3u) {
            if (ocean_frac <= 0.08) { break; }
            w_layer = pixel_layer_weight(5.0e5, voxel_spacing);
        }
        if (w_layer <= 0.0001) {
            break;
        }

        let inv_wl = 1.0 / wls[oct];
        var base_c = vec3<i32>(0);
        var local_f = local_macro * inv_wl;
        if (use_split) {
            let qf = vec3<f32>(macro_q) * (4096.0 * inv_wl);
            let q_fl = floor(qf);
            base_c = vec3<i32>(q_fl);
            local_f = (qf - q_fl) + (macro_r * inv_wl);
        }
        let n = value_noise_split(base_c, local_f, seed + oct * 97u);

        if (oct == 0u) {
            n0 = n;
        } else if (oct == 1u) {
            let cont_raw = n0 * 0.72 + n * 0.28;
            let sea_thresh = (ocean_frac * 2.0 - 1.0) * 0.52;
            cont_signed = cont_raw - sea_thresh;
            let shelf = smoothstep(-0.14, 0.14, cont_signed);
            total = ((shelf * 2.0 - 1.0) * 0.16 + cont_signed * 0.14) * max_h * w_cont;
        } else if (oct == 2u) {
            let land_mask = smoothstep(-0.02, 0.22, cont_signed);
            let mtn_chain = pow(max(0.0, smooth_ridge(n)), 2.6);
            total = total + mtn_chain * max_h * (0.58 * (0.20 + 0.80 * land_mask)) * w_layer;
        } else {
            let ocean_mask = 1.0 - smoothstep(-0.18, 0.06, cont_signed);
            total = total + smoothstep(0.28, 0.78, n) * max_h * 0.48 * ocean_mask * w_layer;
        }
    }

    return vec2<f32>(total, cont_signed);
}

// --- Compact 12-Iteration Meso + Fine Loop (Layers 8..11 + Layer 21 Sand Grains) ---
// Single `value_noise_split` call site keeps register usage tiny and matches CPU bit-for-bit!
fn evaluate_body_fine_octaves(
    body: BodyGpu,
    p: vec3<f32>,
    d_after_macro: f32,
    cont_signed: f32,
    voxel_spacing: f32,
) -> f32 {
    let max_h = body.cam_frac_1m.w;
    if (abs(d_after_macro) > max_h * 0.22 + 24.0) {
        return 0.0;
    }

    let seed = body.meta_u32.x;
    let rough_boost = 0.75 + body.basin_rough.w * 0.55;
    let dune_frac = body.biome_params.z;
    let local_macro = p - body.rel_pos_radius.xyz;
    let cam_cell = body.cam_cell_1m.xyz;
    let cam_frac_p = body.cam_frac_1m.xyz + p;
    let use_split = body.ridge_dist.w < 1.5e9;
    let land_mask = smoothstep(-0.04, 0.12, cont_signed);
    let grain_boost = 0.7 + 0.8 * dune_frac;

    // 12 exact power-of-two octaves: 16384m (Lakes), 4096m (Glaciers/Valleys), 1024m & 256m (Mountains),
    // 64m & 16m (Hills & Sand Dunes), 4m, 1m, 0.25m, 0.0625m, 0.015625m, 0.00390625m (Coarse Sand Grains)
    let spans = array<f32, 12>(50000.0, 20000.0, 5000.0, 1200.0, 120.0, 35.0, 8.8, 2.2, 0.55, 0.14, 0.035, 0.0085);
    let fine_amps = array<f32, 6>(0.22, 0.065, 0.018, 0.0048, 0.0014, 0.00045);

    var fine: f32 = 0.0;
    var wl: f32 = 16384.0;
    var inv_wl: f32 = 1.0 / 16384.0;

    for (var i: u32 = 0u; i < 12u; i = i + 1u) {
        let w = pixel_layer_weight(spans[i], voxel_spacing);
        if (w <= 0.0001) {
            break;
        }
        if (i >= 6u && !use_split) {
            break;
        }

        // Compute amplitude for early distance culling (matches CPU solar_system.rs bit-for-bit!)
        var amp: f32;
        if (i == 0u) {
            amp = max_h * 0.075 * land_mask;
        } else if (i == 1u) {
            amp = max_h * 0.036 * rough_boost;
        } else if (i == 2u) {
            amp = min(max_h * 0.0065, 155.0) * rough_boost;
        } else if (i == 3u) {
            amp = min(max_h * 0.0014, 26.0) * rough_boost;
        } else if (i == 4u) {
            amp = min(max_h * 0.00032, 5.5) * rough_boost;
        } else if (i == 5u) {
            amp = clamp(max_h * 0.00012, 0.30, 1.35);
        } else {
            let fi = i - 6u;
            amp = fine_amps[fi] * select(rough_boost, grain_boost, fi >= 4u);
        }

        if (amp <= 1e-6) {
            wl = wl * 0.25;
            inv_wl = inv_wl * 4.0;
            continue;
        }
        if (i > 0u && abs(d_after_macro - fine) > amp * 4.2 + 0.004) {
            break;
        }

        var base_c = vec3<i32>(0);
        var local_f = local_macro * inv_wl;
        if (use_split) {
            if (i <= 7u) {
                let shift = 14u - i * 2u;
                let mask = (1i << shift) - 1i;
                base_c = vec3<i32>(cam_cell.x >> shift, cam_cell.y >> shift, cam_cell.z >> shift);
                let r = vec3<i32>(cam_cell.x & mask, cam_cell.y & mask, cam_cell.z & mask);
                local_f = (vec3<f32>(r) + cam_frac_p) * inv_wl;
            } else {
                let mul_shift = (i - 7u) * 2u;
                let inv_i = 1i << mul_shift;
                base_c = cam_cell * inv_i;
                local_f = cam_frac_p * f32(inv_i);
            }
        }

        let n = value_noise_split(base_c, local_f, seed + (i + 4u) * 97u);
        var delta: f32 = n * amp;
        if (i == 0u) {
            delta = -smoothstep(-0.42, -0.78, n) * amp;
        } else if (i == 1u) {
            delta = (sqrt(n * n + 0.02) - 0.55) * amp;
        } else if (i == 2u || i == 3u) {
            delta = smooth_ridge(n) * amp;
        } else if (i == 5u) {
            // Exact integer-periodic 16m wind-dune phase (matches CPU `local_pos[0] + local_pos[2]` with 0 seam!)
            let rx = f32(cam_cell.x & 15) + cam_frac_p.x;
            let rz = f32(cam_cell.z & 15) + cam_frac_p.z;
            let phase = (rx + rz) * (6.2831853 / 16.0) + n * 2.2;
            let dune_wave = sin(phase) + 0.32 * sin(2.0 * phase - 0.6);
            delta = (n * 0.45 + dune_wave * 0.55 * clamp(dune_frac, 0.05, 1.0)) * amp;
        }
        fine = fine + delta * w;

        wl = wl * 0.25;
        inv_wl = inv_wl * 4.0;
    }

    return fine;
}

// --- Compact 2D Cube-Face Tangent-Plane Surface Props (Layers 12..20) ---

struct PropCell2D {
    id: vec2<i32>,
    duv: vec2<f32>,
};

fn dominant_face_u32(up: vec3<f32>) -> u32 {
    let a = abs(up);
    if (a.y >= a.x && a.y >= a.z) {
        return 0u;
    } else if (a.x >= a.z) {
        return 1u;
    }
    return 2u;
}

fn tangent_axes_i32(v: vec3<i32>, face: u32) -> vec2<i32> {
    if (face == 0u) { return vec2<i32>(v.x, v.z); }
    if (face == 1u) { return vec2<i32>(v.y, v.z); }
    return vec2<i32>(v.x, v.y);
}

fn tangent_axes_f32(v: vec3<f32>, face: u32) -> vec2<f32> {
    if (face == 0u) { return vec2<f32>(v.x, v.z); }
    if (face == 1u) { return vec2<f32>(v.y, v.z); }
    return vec2<f32>(v.x, v.y);
}

struct PropCell3D {
    id: vec3<i32>,
    dp: vec3<f32>,
};

fn prop_cell_3d_ge1(cam_cell: vec3<i32>, frac_p: vec3<f32>, shift: u32, cell_size: f32, inv_cell: f32) -> PropCell3D {
    let mask = (1i << shift) - 1i;
    let q = vec3<i32>(cam_cell.x >> shift, cam_cell.y >> shift, cam_cell.z >> shift);
    let r = vec3<i32>(cam_cell.x & mask, cam_cell.y & mask, cam_cell.z & mask);
    let sc = (vec3<f32>(r) + frac_p) * inv_cell;
    let fl = floor(sc);
    return PropCell3D(q + vec3<i32>(fl), (sc - fl - 0.5) * cell_size);
}

fn prop_cell_3d_lt1(cam_cell: vec3<i32>, frac_p: vec3<f32>, inv_cell_i: i32, cell_size: f32, inv_cell: f32) -> PropCell3D {
    let sc = frac_p * inv_cell;
    let fl = floor(sc);
    return PropCell3D(cam_cell * inv_cell_i + vec3<i32>(fl), (sc - fl - 0.5) * cell_size);
}

fn prop_cell_2d_ge1(cam_uv: vec2<i32>, frac_uv: vec2<f32>, shift: u32, cell_size: f32, inv_cell: f32) -> PropCell2D {
    let mask = (1i << shift) - 1i;
    let q = vec2<i32>(cam_uv.x >> shift, cam_uv.y >> shift);
    let r = vec2<i32>(cam_uv.x & mask, cam_uv.y & mask);
    let sc = (vec2<f32>(r) + frac_uv) * inv_cell;
    let fl = floor(sc);
    return PropCell2D(q + vec2<i32>(fl), (sc - fl - 0.5) * cell_size);
}

fn prop_cell_2d_lt1(cam_uv: vec2<i32>, frac_uv: vec2<f32>, inv_cell_i: i32, cell_size: f32, inv_cell: f32) -> PropCell2D {
    let sc = frac_uv * inv_cell;
    let fl = floor(sc);
    return PropCell2D(cam_uv * inv_cell_i + vec2<i32>(fl), (sc - fl - 0.5) * cell_size);
}

// --- 4-Level Nested Biome Hierarchy (Planetary -> Regional 16km -> Sub-Biome 256m -> Micro-Cluster 16m) ---
// Consistent power-of-two noise scales (never interpolating noise scale!) feed smooth PlanetSmith-style climate weights.
// Returns vec4(temp_L2, moist_L2, sub_veg_L3, cluster_rock_L4) where every level inherits from its parent.
fn eval_nested_biome(body: BodyGpu, p: vec3<f32>, alt_rel: f32, lat: f32) -> vec4<f32> {
    let seed = body.meta_u32.x;
    let cam_cell = body.cam_cell_1m.xyz;
    let cam_frac_p = body.cam_frac_1m.xyz + p;
    let use_split = body.ridge_dist.w < 1.5e9;

    // Level 1: Planetary climate baseline (temperate latitudes stay warm on Habitable worlds; ice strictly polar/alpine or Glacial)
    let lat_cool = lat * lat * 0.92;
    let temp_l1 = clamp(0.95 - lat_cool - max(alt_rel, 0.0) * 0.72 - body.ocean_params.w * 0.55, 0.0, 1.0);
    let moist_l1 = clamp(body.ocean_params.z * 0.45 + body.biome_params.y * 0.55 - body.biome_params.z * 0.45, 0.0, 1.0);
    if (!use_split) {
        return vec4<f32>(temp_l1, moist_l1, moist_l1, 0.5);
    }

    // Level 2: Regional Biome (16 km + 2 km power-of-two octaves) conditioned on Level 1
    let n_reg_t = value_noise_pow2_ge1(cam_cell, cam_frac_p, 14u, 1.0 / 16384.0, seed + 613u) * 0.65
        + value_noise_pow2_ge1(cam_cell, cam_frac_p, 11u, 1.0 / 2048.0, seed + 641u) * 0.35;
    let n_reg_m = value_noise_pow2_ge1(cam_cell, cam_frac_p, 14u, 1.0 / 16384.0, seed + 709u) * 0.60
        + value_noise_pow2_ge1(cam_cell, cam_frac_p, 11u, 1.0 / 2048.0, seed + 739u) * 0.40;
    let temp_l2 = clamp(temp_l1 + 0.32 * n_reg_t, 0.0, 1.0);
    let moist_l2 = clamp(moist_l1 + 0.42 * n_reg_m, 0.0, 1.0);

    // Level 3: Local Sub-Biome (~256 m span) conditioned on Level 2 (lush meadows vs deep groves vs golden clearings)
    let n_sub = value_noise_pow2_ge1(cam_cell, cam_frac_p, 8u, 1.0 / 256.0, seed + 809u);
    let sub_veg_l3 = clamp(moist_l2 * (0.68 + 0.42 * temp_l2) + 0.36 * n_sub, 0.0, 1.0);

    // Level 4: Micro-Patch Cluster (~16 m span) conditioned on Level 3 (organic rock scree & grove clusters)
    let n_cl = value_noise_pow2_ge1(cam_cell, cam_frac_p, 4u, 1.0 / 16.0, seed + 907u);
    let rock_cluster_l4 = clamp((1.0 - sub_veg_l3 * 0.55) * 0.50 + max(alt_rel, 0.0) * 0.35 + 0.42 * n_cl, 0.0, 1.0);
    return vec4<f32>(temp_l2, moist_l2, sub_veg_l3, rock_cluster_l4);
}

fn sd_taper_capsule(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, ra: f32, rb: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h) - mix(ra, rb, h);
}

// Evaluates all 100% procedural SDF prop layers (Layers 12..20 + hierarchical tree branches):
//   1.0 = Tree Trunk, 2.0 = Tree Branch, 3.0 = Tree Canopy, 4.0 = Boulder, 5.0 = Bush/Shrub,
//   6.0 = Cobble/Large Rock, 7.0 = Pinecone/Fruit/Leaf, 8.0 = Pebble/Acorn/Nut,
//   9.0 = Natural Pellet, 10.0 = Grass Blade, 11.0 = Gravel/Tiny Stone.
fn evaluate_body_props_ex(
    body: BodyGpu,
    p: vec3<f32>,
    d_sphere: f32,
    base_sdf: f32,
    voxel_spacing: f32,
    include_grass: bool,
) -> vec3<f32> {
    // Gas giants have billowing clouds, zero solid surface props
    if (body.meta_u32.w == 5u) {
        return vec3<f32>(base_sdf, 0.0, 0.0);
    }
    let ocean_lvl = body.ocean_params.x;
    let wetness = body.ocean_params.z;
    if (voxel_spacing > 6.5 || base_sdf > 10.5 || base_sdf < -0.6 || body.ridge_dist.w > 1.5e9) {
        return vec3<f32>(base_sdf, 0.0, 0.0);
    }
    if (wetness > 0.5 && d_sphere < ocean_lvl + 2.0) {
        return vec3<f32>(base_sdf, 0.0, 0.0);
    }

    let up_dir = body.radial_up_shell.xyz;
    let face = dominant_face_u32(up_dir);
    let cam_uv = tangent_axes_i32(body.cam_cell_1m.xyz, face);
    // Project p straight down along radial_up onto the ground plane so ALL trees, grass blades, and boulders
    // stand 100% vertically upright along radial_up at every latitude/longitude (zero sideways logs or 45-deg tilt!)
    let p_proj = p - up_dir * clamp(base_sdf, -0.35, 9.0);
    let frac_uv = tangent_axes_f32(body.cam_frac_1m.xyz + p_proj, face);
    let seed = body.meta_u32.x;
    let max_h = max(body.cam_frac_1m.w, 1.0);
    let alt_frac = clamp((d_sphere - ocean_lvl) / max_h, 0.0, 1.0);
    let lat = abs(up_dir.y);

    // Nested Level 3 & Level 4 cluster fields drive organic grouping (tree groves, rock scree piles, grassy meadows)
    let sub_n = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p_proj, 6u, 1.0 / 64.0, seed + 809u);
    let micro_cl = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p_proj, 3u, 0.125, seed + 907u);
    let grove_cluster = smoothstep(-0.10, 0.52, sub_n);
    let stone_cluster = smoothstep(-0.08, 0.56, micro_cl * 0.70 - sub_n * 0.30);

    // Temperate latitudes stay lush & ice-free on Habitable worlds; polar/alpine caps suppress flora smoothly
    let ice_line = 0.94 - body.ocean_params.w * 0.62;
    let ice_suppress = 1.0 - smoothstep(ice_line - 0.10, ice_line + 0.08, lat + alt_frac * 0.52);
    let flora_local = body.biome_params.y * ice_suppress * (1.0 - smoothstep(0.42, 0.66, alt_frac)) * (0.30 + 0.88 * grove_cluster);
    let meadow_local = body.biome_params.y * ice_suppress * (1.0 - smoothstep(0.44, 0.68, alt_frac)) * (0.55 + 0.45 * (1.0 - stone_cluster));
    let rock_factor = clamp((1.0 - body.biome_params.x * 0.45 + alt_frac * 0.45) * (0.12 + 1.25 * stone_cluster), 0.05, 1.0);

    var d = base_sdf;
    var prop_id: f32 = 0.0;
    var prop_var: f32 = 0.0;

    // --- Layer 12 + 12b: Trees & Closer Hierarchical Branches (16m cell, visible woody limbs & leafy crowns) ---
    let w_tree = smoothstep(6.0, 1.5, voxel_spacing);
    if (w_tree > 0.005 && flora_local > 0.10 && base_sdf < 10.2 && base_sdf > -0.45) {
        let pc = prop_cell_2d_ge1(cam_uv, frac_uv, 4u, 16.0, 0.0625);
        let edge_fade = smoothstep(7.9, 5.8, max(abs(pc.duv.x), abs(pc.duv.y)));
        if (edge_fade > 0.001) {
            let h = hash2(pc.id.x, pc.id.y, seed + 1777u);
            let thresh = 1.0 - clamp(0.56 * flora_local, 0.0, 0.74);
            if (h > thresh) {
                // Keep jitter (<=1.8m) + branch/canopy reach (<=3.5m) = 5.3m < 5.8m inner edge_fade!
                let jx = (hash2(pc.id.x, pc.id.y, seed + 1789u) - 0.5) * 3.6;
                let jy = (hash2(pc.id.x, pc.id.y, seed + 1801u) - 0.5) * 3.6;
                let off = pc.duv - vec2<f32>(jx, jy);
                let size_v = clamp((h - thresh) / max(1.0 - thresh, 0.01), 0.0, 1.0);
                let s_w = w_tree * edge_fade;

                let trunk_h = (3.6 + size_v * 2.0) * w_tree;
                let trunk_r = (0.28 + size_v * 0.16) * w_tree;
                let lean_x = (hash2(pc.id.x, pc.id.y, seed + 1811u) - 0.5) * 0.42 * w_tree;
                let lean_z = (hash2(pc.id.x, pc.id.y, seed + 1823u) - 0.5) * 0.42 * w_tree;
                let tp = vec3<f32>(off.x, base_sdf, off.y);
                let trunk_top = vec3<f32>(lean_x, trunk_h, lean_z);

                // Gently flared root collar + tapering furrowed wooden trunk
                let flare = (1.0 - smoothstep(0.0, 0.85, base_sdf)) * trunk_r * 0.48;
                let bark_groove = 0.025 * trunk_r * sin(atan2(off.y, off.x) * 7.0 + base_sdf * 2.5);
                let d_trunk = (sd_taper_capsule(tp, vec3<f32>(0.0, -0.15, 0.0), trunk_top, trunk_r + flare, trunk_r * 0.42) + bark_groove) * 0.78;

                // Closer hierarchical child generation: 4 visible primary radiating limbs + secondary forks!
                let w_branch = pixel_layer_weight(2.2, voxel_spacing) * w_tree;
                var d_branch: f32 = 1e9;
                // Upper central crown elevated cleanly above the branch forks
                let crown_r = (1.10 + size_v * 0.65) * w_tree;
                let crown_c = trunk_top + vec3<f32>(0.0, crown_r * 0.95, 0.0);
                let c_rel = tp - crown_c;
                let bump = 0.18 * crown_r * (sin(c_rel.x * 3.1 + h * 19.0) * cos(c_rel.z * 3.1 + c_rel.y * 2.6));
                var d_canopy = (length(vec3<f32>(c_rel.x, c_rel.y * 1.22, c_rel.z)) - crown_r + bump) * 0.78;

                if (w_branch > 0.01 || base_sdf > trunk_h * 0.36) {
                    let base_ang = h * 6.2831853;
                    for (var bi: u32 = 0u; bi < 4u; bi = bi + 1u) {
                        let fb = f32(bi);
                        let frac_h = 0.42 + 0.13 * fb;
                        let ang = base_ang + fb * 1.62 + 0.22 * sin(fb * 3.1 + h * 7.0);
                        let dir_xz = vec2<f32>(cos(ang), sin(ang));
                        let b_len = (1.45 + 0.72 * size_v) * (1.0 - 0.10 * fb) * w_tree;
                        let b_rise = b_len * (0.46 + 0.16 * (fb % 2.0));
                        let a_pt = trunk_top * frac_h;
                        let b_tip = a_pt + vec3<f32>(dir_xz.x * b_len, b_rise, dir_xz.y * b_len);

                        if (w_branch > 0.01) {
                            let b_tip_s = mix(a_pt, b_tip, w_branch);
                            let d_b = sd_taper_capsule(
                                tp,
                                a_pt,
                                b_tip_s,
                                trunk_r * 0.40 * w_branch,
                                trunk_r * 0.11 * w_branch,
                            ) * 0.78;
                            d_branch = min(d_branch, d_b);

                            // Forked secondary twig shooting upward/sideways from mid-limb at close range
                            let mid_pt = mix(a_pt, b_tip_s, 0.56);
                            let fork_ang = ang + select(-0.68, 0.68, (bi & 1u) == 0u);
                            let fork_tip = mid_pt + vec3<f32>(cos(fork_ang) * b_len * 0.46, b_rise * 0.58, sin(fork_ang) * b_len * 0.46) * w_branch;
                            let d_fork = sd_taper_capsule(
                                tp,
                                mid_pt,
                                fork_tip,
                                trunk_r * 0.22 * w_branch,
                                trunk_r * 0.07 * w_branch,
                            ) * 0.78;
                            d_branch = min(d_branch, d_fork);
                        }

                        // Multi-lobe leafy canopy cloud resting ABOVE each branch tip so bare limbs show underneath!
                        let sub_r = (0.72 + 0.36 * size_v) * (0.86 + 0.14 * (fb % 2.0)) * w_tree;
                        let sub_c = b_tip + vec3<f32>(dir_xz.x * 0.20, sub_r * 0.62, dir_xz.y * 0.20);
                        let sr = tp - sub_c;
                        let sbump = 0.18 * sub_r * (sin(sr.x * 3.8 + fb * 4.1) * cos(sr.z * 3.8 + sr.y * 3.1));
                        let d_sub = (length(vec3<f32>(sr.x, sr.y * 1.24, sr.z)) - sub_r + sbump) * 0.78;
                        d_canopy = smin_poly(d_canopy, d_sub, 0.24 * w_tree);
                    }
                }

                let d_wood = smin_poly(d_trunk, d_branch, 0.09 * w_tree);
                let dt_b = mix(d, smin_poly(d, d_wood, 0.18 * w_tree), s_w);
                if (dt_b < d) {
                    d = dt_b;
                    if (d_wood <= base_sdf + 0.045 && d_wood <= d_canopy) {
                        prop_id = select(1.0, 2.0, d_branch < d_trunk);
                        prop_var = size_v;
                    }
                }
                let dc_b = mix(d, smin_poly(d, d_canopy, 0.20 * w_tree), s_w);
                if (dc_b < d) {
                    d = dc_b;
                    if (d_canopy <= base_sdf + 0.045 && d_canopy < d_wood) {
                        prop_id = 3.0;
                        prop_var = size_v;
                    }
                }
            }
        }
    }

    // --- Compact 7-Tier 3D Organic Clustered Rock & Shrub Loop (Layers 13, 14, 15, 16, 17, 18, 20) ---
    // True 3D cells guarantee 100% round, rotated, irregular stones on EVERY slope (0 deg plains to 90 deg cliffs — ZERO smearing!)
    // Smooth surface-band gating (`base_sdf < r * 1.15`) ensures stones sit embedded in the terrain and NEVER float in air.
    let cam_cell3 = body.cam_cell_1m.xyz;
    let frac_p3 = body.cam_frac_1m.xyz + p;
    let max_vs_arr = array<f32, 7>(3.0, 2.0, 0.45, 0.25, 0.09, 0.035, 0.012);
    let max_h_arr  = array<f32, 7>(1.4, 1.5, 0.16, 0.09, 0.035, 0.014, 0.008);
    let cells      = array<f32, 7>(4.0, 4.0, 0.5, 0.25, 0.0625, 0.03125, 0.015625);
    let inv_cells  = array<f32, 7>(0.25, 0.25, 2.0, 4.0, 16.0, 32.0, 64.0);
    let inv_ints   = array<i32, 7>(0i, 0i, 2i, 4i, 16i, 32i, 64i);
    let seed_offs  = array<u32, 7>(2111u, 2477u, 2903u, 3319u, 3709u, 4127u, 4993u);
    let r_mins     = array<f32, 7>(0.34, 0.44, 0.038, 0.022, 0.007, 0.0028, 0.0014);
    let r_spans    = array<f32, 7>(0.64, 0.52, 0.056, 0.028, 0.011, 0.0034, 0.0018);
    let pid_arr    = array<f32, 7>(4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 11.0);

    for (var ti: u32 = 0u; ti < 7u; ti = ti + 1u) {
        let mvs = max_vs_arr[ti];
        if (voxel_spacing > mvs || base_sdf > max_h_arr[ti] || base_sdf < -max_h_arr[ti] * 0.5) {
            continue;
        }
        if ((ti == 1u || ti == 3u) && flora_local <= 0.05) {
            continue;
        }
        if (ti == 5u && flora_local <= 0.05 && body.biome_params.x <= 0.2) {
            continue;
        }

        let w_t = smoothstep(mvs, mvs * 0.25, voxel_spacing);
        let cell = cells[ti];
        var pc: PropCell3D;
        if (ti < 2u) {
            pc = prop_cell_3d_ge1(cam_cell3, frac_p3, 2u, cell, inv_cells[ti]);
        } else {
            pc = prop_cell_3d_lt1(cam_cell3, frac_p3, inv_ints[ti], cell, inv_cells[ti]);
        }
        let edge_fade = smoothstep(cell * 0.495, cell * 0.40, max(abs(pc.dp.x), max(abs(pc.dp.y), abs(pc.dp.z))));
        if (edge_fade <= 0.001) {
            continue;
        }

        let s_off = seed + seed_offs[ti];
        let h = hash3(pc.id.x, pc.id.y, pc.id.z, s_off);
        var thresh: f32 = 0.72;
        if (ti == 0u) { thresh = 0.91 - 0.46 * rock_factor; }
        else if (ti == 1u) { thresh = 1.0 - clamp(0.45 * flora_local, 0.0, 0.68); }
        else if (ti == 2u) { thresh = 0.88 - 0.52 * rock_factor; }
        else if (ti == 3u) { thresh = 1.0 - clamp(0.46 * flora_local, 0.0, 0.66); }
        else if (ti == 4u) { thresh = 0.85 - 0.48 * stone_cluster; }
        else if (ti == 5u) { thresh = 0.87 - 0.24 * grove_cluster; }
        else if (ti == 6u) { thresh = 0.82 - 0.48 * stone_cluster; }

        if (h <= thresh) {
            continue;
        }

        let v = clamp((h - thresh) / max(1.0 - thresh, 0.01), 0.0, 1.0);
        let r = (r_mins[ti] + v * r_spans[ti]) * w_t;
        // Ground-contact gate: stone only emerges from the terrain surface, NEVER floats in mid-air!
        let surf_gate = smoothstep(r * 1.15, r * 0.20, base_sdf) * edge_fade;
        if (surf_gate <= 0.001) {
            continue;
        }

        let max_jit = max(0.0, cell * 0.36 - r) * 2.0;
        let jx = (hash3(pc.id.x, pc.id.y, pc.id.z, s_off + 17u) - 0.5) * max_jit;
        let jy = (hash3(pc.id.x, pc.id.y, pc.id.z, s_off + 31u) - 0.5) * max_jit;
        let jz = (hash3(pc.id.x, pc.id.y, pc.id.z, s_off + 43u) - 0.5) * max_jit;
        let off = pc.dp - vec3<f32>(jx, jy, jz);

        // Random 3D aspect ratio + chiseled angular rock displacement (zero smooth oval eggs!)
        let ex = 1.0 + 0.42 * hash3(pc.id.x, pc.id.y, pc.id.z, s_off + 53u);
        let ey = 1.0 + 0.42 * hash3(pc.id.x, pc.id.y, pc.id.z, s_off + 71u);
        let scaled = vec3<f32>(off.x * ex, off.y * ey, off.z);
        var detail: f32 = 0.0;
        if (ti <= 2u) {
            let f_sc = 3.8 / max(r, 0.04);
            let facet = sin(off.x * f_sc + h * 13.0) * cos(off.z * f_sc + off.y * f_sc * 0.85)
                + 0.48 * sin((off.x + off.y) * f_sc * 1.9 + h * 29.0);
            detail = 0.16 * r * facet;
        }
        let d_obj = (length(scaled) - r + detail) * 0.78;
        let d_bl = mix(d, smin_poly(d, d_obj, r * 0.20), surf_gate);
        if (d_bl < d) {
            d = d_bl;
            if (d_obj <= base_sdf + r * 0.05) {
                prop_id = pid_arr[ti];
                prop_var = v;
            }
        }
    }

    // --- Layer 19: Brick-Baked Continuous Organic Meadow Turf Relief (grid-free, smooth, zero analytical fallback) ---
    let w_grass = smoothstep(0.040, 0.008, voxel_spacing);
    if (include_grass && w_grass > 0.005 && meadow_local > 0.10 && base_sdf < 0.08 && base_sdf > -0.05) {
        let turf_band = smoothstep(0.08, 0.02, abs(base_sdf));
        let p_loc = body.cam_frac_1m.xyz + p;
        let n_mound = value_noise_pow2_lt1(body.cam_cell_1m.xyz, p_loc, 4i, 4.0, seed + 4549u);
        let n_tussock = value_noise_pow2_lt1(body.cam_cell_1m.xyz, p_loc, 16i, 16.0, seed + 4603u);
        let turf_h = (0.012 * (0.5 + 0.5 * n_mound) + 0.005 * n_tussock) * w_grass * meadow_local * turf_band;
        let d_turf = (base_sdf - turf_h) * 0.90;
        if (d_turf < d) {
            d = d_turf;
        }
    }

    return vec3<f32>(d, prop_id, prop_var);
}

fn evaluate_body_props(body: BodyGpu, p: vec3<f32>, base_sdf: f32, voxel_spacing: f32) -> f32 {
    let d_sph = precise_sphere_sdf(body, p);
    return evaluate_body_props_ex(body, p, d_sph, base_sdf, voxel_spacing, true).x;
}

// --- Terrain-Only SDF (Fast Analytical Path for Shadow & AO Rays) ---

/// Land-only terrain SDF (WITHOUT ocean union) so brick material baking can extract exact radial-invariant elevation.
fn evaluate_single_body_land_only(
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

    if (abs(d_sphere) >= max_h * 1.05 + 16.0 || max_h <= 0.0 || body.meta_u32.w == 5u) {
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
    return select(
        d_sphere - clamp(total_disp, -max_h, max_h),
        d_after_macro - disp_fine,
        fast_close && abs(total_disp) <= max_h,
    );
}

fn evaluate_single_body_terrain_only(
    body: BodyGpu,
    p: vec3<f32>,
    d_sphere: f32,
    sph_delta: f32,
    voxel_spacing: f32,
) -> f32 {
    var d = evaluate_single_body_land_only(body, p, d_sphere, sph_delta, voxel_spacing);
    let ocean_lvl = body.ocean_params.x;
    let ocean_frac = body.ocean_params.y;
    let wetness = body.ocean_params.z;
    if (wetness > 0.15 && ocean_frac > 0.02) {
        d = min(d, d_sphere - ocean_lvl);
    }
    return d;
}

// --- Complete Single-Body SDF (Terrain + Surface Props + Analytical Ocean Union) ---

fn evaluate_single_body_sdf_at_sph_ex(
    body: BodyGpu,
    p: vec3<f32>,
    d_sphere: f32,
    sph_delta: f32,
    voxel_spacing: f32,
    include_grass: bool,
) -> f32 {
    let max_h = body.cam_frac_1m.w;
    if (abs(d_sphere) >= max_h * 1.05 + 16.0 || max_h <= 0.0 || body.meta_u32.w == 5u) {
        return d_sphere;
    }
    var d = evaluate_single_body_terrain_only(body, p, d_sphere, sph_delta, voxel_spacing);
    d = evaluate_body_props_ex(body, p, d_sphere, d, voxel_spacing, include_grass).x;
    let ocean_lvl = body.ocean_params.x;
    let ocean_frac = body.ocean_params.y;
    let wetness = body.ocean_params.z;
    if (wetness > 0.15 && ocean_frac > 0.02) {
        d = min(d, d_sphere - ocean_lvl);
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
    return evaluate_single_body_sdf_at_sph_ex(body, p, d_sphere, sph_delta, voxel_spacing, true);
}

/// Brick-baking SDF includes smooth mossy grass tufts directly in fine L00..L04 bricks (100% brick hits!).
fn evaluate_single_body_sdf_brick(body: BodyGpu, p: vec3<f32>, voxel_spacing: f32) -> f32 {
    let cam_dist = body.ridge_dist.w;
    var sph_delta: f32 = 0.0;
    var d_sphere: f32;
    if (cam_dist < 1.5e9) {
        sph_delta = precise_sphere_delta(body, p);
        d_sphere = body.radial_up_shell.w + sph_delta;
    } else {
        d_sphere = length(p - body.rel_pos_radius.xyz) - body.rel_pos_radius.w;
    }
    return evaluate_single_body_sdf_at_sph_ex(body, p, d_sphere, sph_delta, voxel_spacing, true);
}

/// Fast semantic material ID classifier (0..29) evaluated on surface-adjacent brick texels during GPU baking.
/// Uses exact radial-invariant `terrain_elev` (NEVER raw `d_sphere`) so coarse orbital bricks have zero concentric voxel rings!
fn classify_brick_material_id(
    body: BodyGpu,
    p: vec3<f32>,
    terrain_elev: f32,
    prop_id: f32,
    is_ocean: bool,
    voxel_spacing: f32,
) -> u32 {
    let max_h = max(body.cam_frac_1m.w, 1.0);
    let ocean_lvl = body.ocean_params.x;
    let ocean_frac = body.ocean_params.y;
    let wetness = body.ocean_params.z;
    let ice_frac = body.ocean_params.w;
    let flora_density = body.biome_params.y;
    let dune_frac = body.biome_params.z;

    // 0. Gas Giant 4-Band Swirling Cloud Zones & Storm Belts (IDs 23, 28, 29, 24)
    if (body.meta_u32.w == 5u) {
        let dir = normalize(p - body.rel_pos_radius.xyz);
        let seed = body.meta_u32.x;
        let n_warp1 = value_noise_split(vec3<i32>(0), dir * 4.2, seed + 17u);
        let n_warp2 = value_noise_split(vec3<i32>(0), dir * 11.5, seed + 73u);
        let band_coord = dir.y * 13.0 + n_warp1 * 1.55 + n_warp2 * 0.35;
        let band_wave = 0.5 + 0.5 * sin(band_coord * 3.14159265);
        if (band_wave > 0.72) {
            return 23u;
        } else if (band_wave > 0.48) {
            return 28u;
        } else if (band_wave > 0.24) {
            return 29u;
        }
        return 24u;
    }

    let radial_up = body_radial_up(body, p);
    let lat = abs(radial_up.y);

    // 1. Ocean / Coastal Lagoon / Frozen Sea Ice (radial-invariant depth = ocean_lvl - terrain_elev)
    if (is_ocean) {
        let sea_ice_mask = smoothstep(1.0 - ice_frac * 0.85, 1.0 - ice_frac * 0.45, lat);
        if (wetness < 0.5 || sea_ice_mask > 0.52) {
            return 25u;
        }
        let depth = max(0.0, ocean_lvl - terrain_elev);
        if (depth < max_h * 0.055) {
            return 2u;
        }
        return 1u;
    }

    // 2. Surface Props (Layers 12..20): direct O(1) mapping from prop_id 1..11 -> IDs 12..22
    if (prop_id > 0.5) {
        let pid_u = u32(clamp(floor(prop_id + 0.5), 1.0, 11.0));
        if (pid_u == 11u && body.meta_u32.w == 4u) {
            return 17u;
        }
        return 11u + pid_u;
    }

    let alt_rel = (terrain_elev - ocean_lvl) / max_h;

    // 3. Dry Ocean Basin / Volcanic Magma Fissures
    if (terrain_elev < ocean_lvl + max_h * 0.008) {
        if (body.meta_u32.w == 4u && terrain_elev < ocean_lvl - max_h * 0.025 && body.ridge_dist.w < 1.5e9) {
            let n_mag = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, 7u, 1.0 / 128.0, body.meta_u32.x + 977u);
            if (abs(n_mag) < 0.14) {
                return 22u;
            }
        }
        return 4u;
    }

    // 4. Inland Lake / Dry Salt Playa
    if (voxel_spacing < 25000.0 && body.ridge_dist.w < 1.5e9) {
        let n_lake = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, 14u, 1.0 / 16384.0, body.meta_u32.x + 388u);
        if (n_lake < -0.58 && alt_rel < 0.35) {
            return 11u;
        }
    }

    // 5. Nested Climate Biome Selection (matches evaluate_body_material weights)
    let beach_mask = (1.0 - smoothstep(0.0, 0.014, alt_rel)) * clamp(ocean_frac * 2.0 + dune_frac, 0.0, 1.0);
    let nb = eval_nested_biome(body, p, alt_rel, lat);
    let temp_l2 = nb.x;
    let moist_l2 = nb.y;
    let sub_veg_l3 = nb.z;
    let rock_cl_l4 = nb.w;

    let ice_line = 0.94 - ice_frac * 0.62;
    let glacier_raw = smoothstep(ice_line - 0.10, ice_line + 0.08, lat + max(alt_rel, 0.0) * 0.55)
        + select(0.0, 0.85 * ice_frac, ice_frac > 0.65);
    let w_glacier = clamp(glacier_raw, 0.0, 1.0) * smoothstep(0.02, 0.12, ice_frac);
    let w_alpine = clamp(smoothstep(0.40, 0.70, alt_rel) + smoothstep(0.70, 0.94, rock_cl_l4) * 0.45, 0.0, 1.0);
    let veg_avail = flora_density * smoothstep(0.004, 0.020, alt_rel) * (1.0 - w_glacier);

    let w_meadow = veg_avail * (0.45 + 0.55 * sub_veg_l3) * smoothstep(0.22, 0.58, temp_l2) * smoothstep(0.25, 0.62, moist_l2);
    let w_forest = veg_avail * smoothstep(0.32, 0.78, sub_veg_l3) * smoothstep(0.15, 0.45, temp_l2) * (1.0 - smoothstep(0.68, 0.92, temp_l2)) * smoothstep(0.42, 0.78, moist_l2);
    let w_savanna = veg_avail * smoothstep(0.48, 0.85, temp_l2) * (1.0 - smoothstep(0.35, 0.72, moist_l2));
    let w_arid = clamp((1.0 - moist_l2) * (0.35 + 0.65 * temp_l2) * (0.25 + 0.90 * dune_frac) + beach_mask * 0.90, 0.0, 1.0) * (1.0 - w_glacier);

    let wm = w_meadow * w_meadow * 3.0;
    let wf = w_forest * w_forest * 3.4;
    let ws = w_savanna * w_savanna * 2.4;
    let wa = w_arid * w_arid * 2.0;
    let wr = w_alpine * w_alpine * 2.2;
    let wg = w_glacier * w_glacier * 3.6;

    var best_w: f32 = 0.04;
    var best_id: u32 = 0u;
    if (wg > best_w) { best_w = wg; best_id = 3u; }
    if (wr > best_w) {
        best_w = wr;
        if (alt_rel > 0.68) {
            best_id = 10u;
        } else if (rock_cl_l4 > 0.91 && alt_rel > 0.25) {
            best_id = 27u;
        } else {
            best_id = 9u;
        }
    }
    if (wa > best_w) { best_w = wa; best_id = 5u; }
    if (ws > best_w) { best_w = ws; best_id = 8u; }
    if (wm > best_w) { best_w = wm; best_id = 6u; }
    if (wf > best_w) { best_id = 7u; }

    // Fine meadow wildflower / clover flecks baked only into close ant-scale bricks where voxels are tiny
    if (best_id == 6u && voxel_spacing < 0.025 && body.ridge_dist.w < 1.5e9) {
        let p_loc = body.cam_frac_1m.xyz + p;
        let fl_n = value_noise_pow2_lt1(body.cam_cell_1m.xyz, p_loc, 32i, 32.0, body.meta_u32.x + 887u);
        if (fl_n > 0.84) {
            best_id = 26u;
        }
    }
    return best_id;
}

/// Evaluates both signed distance (.x) and hard baked material ID (.y) for GPU brick baking.
/// Projects coarse orbital texels radially onto the surface sphere so EVERY texel inside a brick's
/// signed-distance band gets the exact radial-invariant surface material (zero bullseye rings!).
fn evaluate_single_body_sdf_and_mat_brick(body: BodyGpu, p: vec3<f32>, voxel_spacing: f32) -> vec2<f32> {
    let cam_dist = body.ridge_dist.w;
    var sph_delta: f32 = 0.0;
    var d_sphere: f32;
    if (cam_dist < 1.5e9) {
        sph_delta = precise_sphere_delta(body, p);
        d_sphere = body.radial_up_shell.w + sph_delta;
    } else {
        d_sphere = length(p - body.rel_pos_radius.xyz) - body.rel_pos_radius.w;
    }
    let max_h = body.cam_frac_1m.w;
    let ocean_lvl = body.ocean_params.x;
    let ocean_frac = body.ocean_params.y;
    let wetness = body.ocean_params.z;
    let has_ocean = wetness > 0.15 && ocean_frac > 0.02;
    let mat_band = voxel_spacing * 4.2;

    if (body.meta_u32.w == 5u) {
        var mat_id: u32 = 23u;
        if (abs(d_sphere) <= mat_band) {
            mat_id = classify_brick_material_id(body, p, 0.0, 0.0, false, voxel_spacing);
        }
        return vec2<f32>(d_sphere, f32(mat_id));
    }

    if (abs(d_sphere) >= max_h * 1.05 + 16.0 || max_h <= 0.0) {
        var mat_id: u32 = 0u;
        if (abs(d_sphere) <= mat_band && max_h > 0.0) {
            // Coarse orbital brick texel slightly outside max_h shell: project radially onto mean sphere!
            let r_up = body_radial_up(body, p);
            let p_surf = body.rel_pos_radius.xyz + r_up * body.rel_pos_radius.w;
            let macro_res = eval_macro_layers_gpu(body, p_surf, voxel_spacing);
            let terrain_elev = clamp(macro_res.x, -max_h, max_h);
            let is_ocean = has_ocean && (terrain_elev <= ocean_lvl + 1e-4);
            mat_id = classify_brick_material_id(body, p_surf, terrain_elev, 0.0, is_ocean, voxel_spacing);
        }
        return vec2<f32>(d_sphere, f32(mat_id));
    }

    let d_land = evaluate_single_body_land_only(body, p, d_sphere, sph_delta, voxel_spacing);
    let terrain_elev = d_sphere - d_land;
    let d_terrain = select(d_land, min(d_land, d_sphere - ocean_lvl), has_ocean);
    let pr = evaluate_body_props_ex(body, p, d_sphere, d_terrain, voxel_spacing, true);
    var d = pr.x;
    var prop_id = pr.y;
    var is_ocean = false;
    if (has_ocean) {
        let d_ocean = d_sphere - ocean_lvl;
        if (d_ocean <= d + 1e-4 && terrain_elev <= ocean_lvl + 1e-4 && prop_id < 0.5) {
            d = min(d, d_ocean);
            is_ocean = true;
            prop_id = 0.0;
        }
    }
    var mat_id: u32 = 0u;
    if (abs(d) <= mat_band) {
        mat_id = classify_brick_material_id(body, p, terrain_elev, prop_id, is_ocean, voxel_spacing);
    }
    return vec2<f32>(d, f32(mat_id));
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
    return evaluate_single_body_sdf_at_sph_ex(body, p, d_sphere, sph_delta, voxel_spacing, true);
}

fn evaluate_prop_class_at_hit(body: BodyGpu, p: vec3<f32>, d_sphere: f32, hit_voxel: f32) -> vec2<f32> {
    if (hit_voxel >= 6.5 || body.ridge_dist.w >= 1.5e9) {
        return vec2<f32>(0.0, 0.0);
    }
    let fast_close = body.radial_up_shell.w <= body.rel_pos_radius.w * 0.25 && dot(p, p) < 10000.0 && hit_voxel < 2.0;
    var d_after_macro: f32;
    var cont_s: f32 = body.biome_params.w;
    if (fast_close) {
        let macro_delta = dot(body.macro_grad_shell.xyz, p);
        d_after_macro = body.macro_grad_shell.w + precise_sphere_delta(body, p) - macro_delta;
    } else {
        let macro_res = eval_macro_layers_gpu(body, p, hit_voxel);
        d_after_macro = d_sphere - macro_res.x;
        cont_s = macro_res.y;
    }
    let base_d = d_after_macro - evaluate_body_fine_octaves(body, p, d_after_macro, cont_s, hit_voxel);
    let pr = evaluate_body_props_ex(body, p, d_sphere, base_d, hit_voxel, true);
    return vec2<f32>(pr.y, pr.z);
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
    let lat = abs(radial_up.y);
    let far_blend = smoothstep(body.rel_pos_radius.w * 3.0, body.rel_pos_radius.w * 20.0, ray_dist);

    // 0. Gas Giant Swirling Cloud Bands, Jet Streams & Storm Eddies
    if (body.meta_u32.w == 5u) {
        let dir = normalize(p - body.rel_pos_radius.xyz);
        let seed = body.meta_u32.x;
        let n_warp1 = value_noise_split(vec3<i32>(0), dir * 4.5, seed + 17u);
        let n_warp2 = value_noise_split(vec3<i32>(0), dir * 11.0 + vec3<f32>(n_warp1 * 0.8), seed + 83u);
        let n_fine = value_noise_split(vec3<i32>(0), dir * 28.0 + vec3<f32>(n_warp2 * 0.6), seed + 199u);
        let band_coord = dir.y * 14.0 + n_warp1 * 1.65 + n_warp2 * 0.55;
        let band_wave = 0.5 + 0.5 * sin(band_coord * 3.14159265);
        let belt_wave = 0.5 + 0.5 * cos(band_coord * 6.2831853 + n_warp2 * 2.2);
        var gcol = mix(body.ridge_dist.rgb, body.plain_albedo.rgb, band_wave);
        gcol = mix(gcol, body.peak_pad.rgb, smoothstep(0.55, 0.92, belt_wave) * 0.65);
        gcol = mix(gcol, body.dune_col_pad.rgb, smoothstep(0.2, 0.8, 0.5 + 0.5 * n_fine) * 0.35);
        // Great Storm anti-cyclonic eddy ovals
        let storm = smoothstep(0.68, 0.88, n_warp1 * 0.6 + n_warp2 * 0.4) * (1.0 - smoothstep(0.45, 0.75, lat));
        gcol = mix(gcol, body.basin_rough.rgb * 1.15, storm * 0.85);
        // Polar haze darkening
        gcol = mix(gcol, body.ocean_col_arch.rgb, smoothstep(0.68, 0.96, lat) * 0.55);
        return SurfaceMat(mix(gcol, body.far_tint.rgb, far_blend), 0.78, 0.10, 0.0);
    }

    // 1. Layer 3: Ocean Water / Frozen Sea (exact at EVERY distance from 10M km orbit down to 1mm beach!)
    var is_ocean_hit = false;
    var ocean_macro_x: f32 = d_sphere;
    if (wetness > 0.15 && ocean_frac > 0.02) {
        if (d_sphere <= ocean_lvl + 0.35) {
            is_ocean_hit = true;
            ocean_macro_x = eval_macro_layers_gpu(body, p, max(hit_voxel, 16.0)).x;
        } else if (hit_voxel > 20.0) {
            ocean_macro_x = eval_macro_layers_gpu(body, p, max(hit_voxel, 16.0)).x;
            is_ocean_hit = ocean_macro_x <= ocean_lvl + max_h * 0.012;
        }
    }
    if (is_ocean_hit) {
        let depth = max(0.0, ocean_lvl - ocean_macro_x);
        let depth_t = smoothstep(0.0, max_h * 0.22, depth);
        let shallow_col = mix(body.ocean_col_arch.rgb * 1.65 + vec3<f32>(0.02, 0.08, 0.08), body.basin_rough.rgb, 0.35);
        var water_col = mix(shallow_col, body.ocean_col_arch.rgb, depth_t);
        let sea_ice_mask = smoothstep(1.0 - ice_frac * 0.85, 1.0 - ice_frac * 0.45, lat);
        if (wetness < 0.5) {
            water_col = mix(water_col, body.ice_col_pad.rgb, 0.65 + 0.30 * sea_ice_mask);
            return SurfaceMat(mix(water_col, body.far_tint.rgb, far_blend), 0.30, 0.45, 0.35);
        }
        let foam = (1.0 - smoothstep(0.0, max_h * 0.012, depth)) * (1.0 - far_blend);
        if (body.ridge_dist.w < 1.5e9) {
            // Multi-scale ocean current & wind-swell variation so open water has rich depth & wave texture
            let n_curr = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, 12u, 1.0 / 4096.0, body.meta_u32.x + 521u);
            let n_swell = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, 4u, 0.0625, body.meta_u32.x + 547u);
            let swell_t = clamp(0.5 + 0.5 * n_curr, 0.0, 1.0);
            water_col = mix(water_col * vec3<f32>(0.78, 0.90, 1.06), water_col * vec3<f32>(1.14, 1.24, 1.08), swell_t);
            water_col = water_col * (0.90 + 0.20 * n_swell * (1.0 - far_blend));
        }
        water_col = mix(water_col, vec3<f32>(0.78, 0.84, 0.88), foam * 0.50);
        water_col = mix(water_col, body.ice_col_pad.rgb, sea_ice_mask * 0.92);
        return SurfaceMat(
            mix(water_col, body.far_tint.rgb, far_blend),
            mix(0.08, 0.30, sea_ice_mask),
            mix(0.70, 0.40, sea_ice_mask),
            1.0 - sea_ice_mask,
        );
    }

    // 2. Continents, Dry Ocean Basins, Dunes, Vegetation, Lakes, Glaciers & Mountain Ranges
    var col = body.plain_albedo.rgb;
    var rough = body.basin_rough.w;
    var spec_s: f32 = 0.20;

    if (d_sphere < ocean_lvl + max_h * 0.008) {
        let dry_t = smoothstep(-max_h * 0.25, 0.0, d_sphere - ocean_lvl);
        col = mix(body.ocean_col_arch.rgb, body.basin_rough.rgb, dry_t);
        rough = clamp(body.basin_rough.w + 0.08, 0.25, 0.92);
    } else {
        let beach_mask = (1.0 - smoothstep(0.0, 0.014, alt_rel)) * clamp(ocean_frac * 2.0 + dune_frac, 0.0, 1.0);
        // 4-Level Nested Biome Hierarchy + PlanetSmith-Style Continuous Weighted Influence Blending:
        // Every biome contributes smoothly by climate weights (temp, moisture, elevation, slope) — zero harsh borders!
        let nb = eval_nested_biome(body, p, alt_rel, lat);
        let temp_l2 = nb.x;
        let moist_l2 = nb.y;
        let sub_veg_l3 = nb.z;
        let rock_cl_l4 = nb.w;

        // Data-driven 6-biome climate weights (Meadow, Forest, Savanna, Arid Dune, Alpine Rock, Polar/Glacier)
        let ice_line = 0.94 - ice_frac * 0.62;
        let glacier_raw = smoothstep(ice_line - 0.10, ice_line + 0.08, lat + max(alt_rel, 0.0) * 0.55)
            + select(0.0, 0.85 * ice_frac, ice_frac > 0.65);
        let w_glacier = clamp(glacier_raw, 0.0, 1.0) * smoothstep(0.02, 0.12, ice_frac);
        let w_alpine = clamp(smoothstep(0.42, 0.72, alt_rel) + smoothstep(0.42, 0.76, slope) * 0.85 + smoothstep(0.76, 0.96, rock_cl_l4) * 0.25, 0.0, 1.0);
        let veg_avail = flora_density * smoothstep(0.004, 0.020, alt_rel) * (1.0 - w_glacier) * (1.0 - smoothstep(0.45, 0.74, slope));

        let w_meadow = veg_avail * (0.45 + 0.55 * sub_veg_l3) * smoothstep(0.22, 0.58, temp_l2) * smoothstep(0.25, 0.62, moist_l2);
        let w_forest = veg_avail * smoothstep(0.32, 0.78, sub_veg_l3) * smoothstep(0.15, 0.45, temp_l2) * (1.0 - smoothstep(0.68, 0.92, temp_l2)) * smoothstep(0.42, 0.78, moist_l2);
        let w_savanna = veg_avail * smoothstep(0.48, 0.85, temp_l2) * (1.0 - smoothstep(0.35, 0.72, moist_l2));
        let w_arid = clamp((1.0 - moist_l2) * (0.35 + 0.65 * temp_l2) * (0.25 + 0.90 * dune_frac) + beach_mask * 0.90, 0.0, 1.0) * (1.0 - w_glacier);
        let w_plain = 0.22;

        // Distinct harmonized biome palettes derived from the planet's conserved parent colors
        let col_meadow = body.flora_col_pad.rgb * vec3<f32>(0.96, 1.14, 0.62);
        let col_forest = body.flora_col_pad.rgb * vec3<f32>(0.42, 0.64, 0.44);
        let col_savanna = mix(body.flora_col_pad.rgb, body.dune_col_pad.rgb, 0.58) * vec3<f32>(0.96, 0.88, 0.56);
        let col_arid = body.dune_col_pad.rgb;
        let col_alpine = mix(body.ridge_dist.rgb, body.peak_pad.rgb, smoothstep(0.64, 0.92, alt_rel));
        let col_glacier = body.ice_col_pad.rgb;

        // Sharpen PlanetSmith climate weights slightly so forests, meadows, savannas & rocky crags read clearly!
        let wm = w_meadow * w_meadow * 3.0;
        let wf = w_forest * w_forest * 3.4;
        let ws = w_savanna * w_savanna * 2.4;
        let wa = w_arid * w_arid * 2.0;
        let wr = w_alpine * w_alpine * 2.2;
        let wg = w_glacier * w_glacier * 3.6;
        let wp = w_plain * 0.18;
        let w_tot = max(wp + wm + wf + ws + wa + wr + wg, 1e-4);
        col = (body.plain_albedo.rgb * wp
            + col_meadow * wm
            + col_forest * wf
            + col_savanna * ws
            + col_arid * wa
            + col_alpine * wr
            + col_glacier * wg) / w_tot;

        // Soft velvety matte meadow turf under vegetation (procedural multi-scale grass blades & clover detail!)
        let grass_soil_t = clamp((wm + wf) / w_tot, 0.0, 1.0);
        col = col * mix(1.0, 0.72, grass_soil_t * (1.0 - far_blend));
        rough = mix(body.basin_rough.w, 0.93, grass_soil_t);
        rough = mix(rough, 0.32, w_glacier);
        spec_s = mix(0.18, 0.035, grass_soil_t);
        spec_s = mix(spec_s, 0.36, w_glacier);

        if (grass_soil_t > 0.08 && hit_voxel < 0.45 && body.ridge_dist.w < 1.5e9) {
            let turf_w = grass_soil_t * smoothstep(0.45, 0.012, hit_voxel);
            let p_loc = body.cam_frac_1m.xyz + p;
            let clump = value_noise_pow2_lt1(body.cam_cell_1m.xyz, p_loc, 4i, 4.0, body.meta_u32.x + 811u);
            let blade = value_noise_pow2_lt1(body.cam_cell_1m.xyz, p_loc * vec3<f32>(1.0, 0.55, 1.0), 32i, 32.0, body.meta_u32.x + 827u);
            let fine_blade = value_noise_pow2_lt1(body.cam_cell_1m.xyz, p_loc, 128i, 128.0, body.meta_u32.x + 853u);
            let tip_t = clamp(0.46 + 0.34 * blade + 0.24 * fine_blade * pixel_layer_weight(0.012, hit_voxel), 0.0, 1.0);
            let deep_moss = body.flora_col_pad.rgb * vec3<f32>(0.22, 0.36, 0.16);
            let lush_mid = body.flora_col_pad.rgb * vec3<f32>(0.64, 0.90, 0.34);
            let sun_tip = body.flora_col_pad.rgb * vec3<f32>(1.10, 1.32, 0.44);
            var turf_col = mix(deep_moss, lush_mid, smoothstep(0.14, 0.64, tip_t));
            turf_col = mix(turf_col, sun_tip, smoothstep(0.58, 0.96, tip_t) * (0.55 + 0.45 * clump));
            // Subtle warm soil pockets between grass clumps so ground has rich organic depth
            let soil_patch = smoothstep(-0.28, -0.72, clump);
            turf_col = mix(turf_col, body.basin_rough.rgb * vec3<f32>(0.42, 0.33, 0.22), soil_patch * 0.45);
            // Delicate meadow clover / wildflower flecks in sunlit lush patches
            let fl_w = pixel_layer_weight(0.025, hit_voxel) * smoothstep(0.10, 0.55, clump);
            if (fl_w > 0.02) {
                let fl_n = value_noise_pow2_lt1(body.cam_cell_1m.xyz, p_loc, 32i, 32.0, body.meta_u32.x + 887u);
                let fl_mask = smoothstep(0.72, 0.88, fl_n) * fl_w;
                let fl_col = mix(vec3<f32>(0.88, 0.84, 0.38), vec3<f32>(0.92, 0.90, 0.82), smoothstep(-0.1, 0.4, blade));
                turf_col = mix(turf_col, fl_col, fl_mask * 0.65);
            }
            col = mix(col, turf_col, turf_w * 0.88);
            rough = mix(rough, 0.94, turf_w * 0.85);
            spec_s = mix(spec_s, 0.028, turf_w * 0.85);
        }

        // Layer 8: Inland Lake Water / Dry Salt Playa
        if (hit_voxel < 25000.0 && body.ridge_dist.w < 1.5e9) {
            let n_lake = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, 14u, 1.0 / 16384.0, body.meta_u32.x + 388u);
            let lake_m = smoothstep(-0.52, -0.70, n_lake) * (1.0 - smoothstep(0.25, 0.50, slope));
            if (lake_m > 0.05) {
                if (wetness > 0.5) {
                    col = mix(col, body.ocean_col_arch.rgb * vec3<f32>(0.95, 1.25, 1.05), lake_m * 0.90);
                    rough = mix(rough, 0.10, lake_m);
                    spec_s = mix(spec_s, 0.68, lake_m);
                } else {
                    col = mix(col, mix(body.dune_col_pad.rgb, vec3<f32>(0.68, 0.64, 0.58), 0.50), lake_m * 0.75);
                }
            }
        }
    }

    // 3. Per-Prop Material Classification (Layers 12..20 + Tree Branches)
    if (hit_voxel < 6.5 && body.ridge_dist.w < 1.5e9) {
        let pr = evaluate_prop_class_at_hit(body, p, d_sphere, hit_voxel);
        let pid = pr.x;
        let pvar = pr.y;

        if (pid > 0.5) {
            if (pid < 1.5) {
                // 1: Tree Trunk (dark furrowed bark)
                col = mix(vec3<f32>(0.18, 0.11, 0.06), body.ridge_dist.rgb * 0.38, 0.32) * (0.85 + 0.30 * pvar);
                rough = 0.90; spec_s = 0.07;
            } else if (pid < 2.5) {
                // 2: Tree Branches (slightly warmer/lighter bark limbs)
                col = mix(vec3<f32>(0.24, 0.15, 0.08), body.ridge_dist.rgb * 0.44, 0.28) * (0.88 + 0.24 * pvar);
                rough = 0.88; spec_s = 0.08;
            } else if (pid < 3.5) {
                // 3: Tree Canopy Foliage
                col = clamp(body.flora_col_pad.rgb * vec3<f32>(0.76 + 0.32 * pvar, 0.88 + 0.24 * pvar, 0.72 + 0.20 * (1.0 - pvar)), vec3<f32>(0.02), vec3<f32>(0.85));
                rough = 0.86; spec_s = 0.09;
            } else if (pid < 4.5) {
                // 4: Boulder
                col = mix(body.ridge_dist.rgb, body.plain_albedo.rgb, 0.30) * (0.82 + 0.34 * pvar);
                rough = 0.78; spec_s = 0.16;
            } else if (pid < 5.5) {
                // 5: Bush / Tall Shrub
                col = body.flora_col_pad.rgb * (0.88 + 0.30 * pvar);
                rough = 0.85; spec_s = 0.09;
            } else if (pid < 6.5) {
                // 6: Cobble / Large Rock
                col = mix(body.ridge_dist.rgb, body.basin_rough.rgb, 0.35) * (0.86 + 0.28 * pvar);
                rough = 0.74; spec_s = 0.18;
            } else if (pid < 7.5) {
                // 7: Pinecone / Fruit / Leaf
                col = clamp(mix(body.flora_col_pad.rgb * vec3<f32>(1.45, 0.95, 0.55), vec3<f32>(0.38, 0.20, 0.09), pvar), vec3<f32>(0.03), vec3<f32>(0.82));
                rough = 0.76; spec_s = 0.14;
            } else if (pid < 8.5) {
                // 8: Pebble / Acorn / Nut
                col = mix(mix(body.ridge_dist.rgb, body.dune_col_pad.rgb, 0.45), vec3<f32>(0.32, 0.19, 0.10), flora_density * 0.65) * (0.85 + 0.30 * pvar);
                rough = 0.68; spec_s = 0.20;
            } else if (pid < 9.5) {
                // 9: Natural Pellet
                col = mix(vec3<f32>(0.22, 0.16, 0.10), body.plain_albedo.rgb * 0.60, 0.40) * (0.88 + 0.24 * pvar);
                rough = 0.82; spec_s = 0.12;
            } else if (pid < 10.5) {
                // 10: Organic Mossy Grass Tuft (deep emerald root -> warm sunlit meadow tip)
                let root_col = body.flora_col_pad.rgb * vec3<f32>(0.26, 0.40, 0.18);
                let tip_col = body.flora_col_pad.rgb * vec3<f32>(1.15, 1.40, 0.46);
                col = mix(root_col, tip_col, pow(clamp(pvar, 0.0, 1.0), 0.75));
                rough = 0.76; spec_s = 0.15;
            } else {
                // 11: Gravel / Tiny Stone
                col = mix(body.ridge_dist.rgb, body.dune_col_pad.rgb, 0.40) * (0.78 + 0.42 * pvar);
                rough = 0.72; spec_s = 0.20;
            }
        }
    }

    // 4. Multi-scale Ground Organic Micro-Texture & Layer 21 Coarse Sand Grain Sparkle
    if (body.ridge_dist.w < 1.5e9) {
        let m1 = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, 2u, 0.25, body.meta_u32.x + 733u);
        let m2 = value_noise_pow2_lt1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, 4i, 4.0, body.meta_u32.x + 761u);
        col = col * (0.86 + 0.16 * m1 + 0.14 * m2);
        if (hit_voxel < 0.025) {
            let grain_n = value_noise_pow2_lt1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, 256i, 256.0, body.meta_u32.x + 1455u);
            col = col * (1.0 + 0.24 * grain_n * pixel_layer_weight(0.0085, hit_voxel));
        }
    }

    return SurfaceMat(mix(col, body.far_tint.rgb, far_blend), rough, spec_s, 0.0);
}

fn evaluate_body_albedo(body: BodyGpu, p: vec3<f32>, normal: vec3<f32>, ray_dist: f32) -> vec3<f32> {
    return evaluate_body_material(body, p, normal, max(0.001, ray_dist * 0.001), ray_dist).albedo;
}
