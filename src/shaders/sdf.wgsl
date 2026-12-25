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
    peak_pad: vec4<f32>,         // rgb = peak color, w = volcanism
    far_tint: vec4<f32>,         // rgb = conserved far tint, w = cam_macro_disp
    macro_grad_shell: vec4<f32>, // xyz = macro grad at cam, w = cam_net_shell (cam_shell - cam_macro_disp)
    ocean_params: vec4<f32>,     // x = ocean_level_m, y = ocean_frac, z = wetness, w = ice_frac
    biome_params: vec4<f32>,     // x = habitability, y = flora_density, z = dune_frac, w = cam_cont_signed
    ocean_col_arch: vec4<f32>,   // rgb = ocean/dry-bed color, w = archetype as f32
    flora_col_pad: vec4<f32>,    // rgb = flora canopy/grass color, w = cloud_cover
    ice_col_pad: vec4<f32>,      // rgb = glacier/snow color, w = atmo_height_m
    dune_col_pad: vec4<f32>,     // rgb = sand dune/beach color, w = ring_tint_warmth
    atmo_col_dens: vec4<f32>,    // rgb = atmosphere scatter color, w = atmo_density (0 = airless)
    ring_params: vec4<f32>,      // x = ring_inner_r, y = ring_outer_r, z = ring_density, w = crater_density
    ring_axis_pad: vec4<f32>,    // xyz = ring plane unit normal, w = unused
};

struct LevelMeta {
    rel_origin_voxel: vec4<f32>, // xyz = camera-relative (0,0,0) corner of 64^3 macro-page grid, w = s(L)
    origin_mod: vec4<u32>,       // xyz = toroidal_mod(origin_page) in 0..63, w = active_flag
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
const MATERIALS_PER_BODY: u32 = 128u;

fn body_material_base(kind: u32, idx: u32) -> u32 {
    return select(MAX_PLANETS_GPU + idx, idx, kind == 1u) * MATERIALS_PER_BODY;
}

const CLIPMAP_LEVELS: u32 = 54u;
const PAGE_GRID_DIM: u32 = 64u;
const PAGE_SLOTS_PER_LEVEL: u32 = 262144u; // 64^3
const PAGE_SUB_DIM: u32 = 8u;
const SUB_PAGE_SLOTS: u32 = 512u; // 8^3 bricks per macro-page
const MAX_SUB_PAGES: u32 = 32768u; // 64 MB sparse L2 sub-page pool
const BRICK_RES: u32 = 8u;
const ATLAS_BRICKS_PER_AXIS: u32 = 64u;
const ATLAS_BRICKS_Z: u32 = 240u;
const ATLAS_MAX_BRICKS: u32 = ATLAS_BRICKS_PER_AXIS * ATLAS_BRICKS_PER_AXIS * ATLAS_BRICKS_Z;
const BRICK_OCC_TEX_WIDTH: u32 = 4096u;  // 1024 bricks/row * 4 rgba32uint texels (64 B/brick = 60 MiB)
const BRICK_OCC_TEX_HEIGHT: u32 = 960u;  // 1024 * 960 = 983,040 bricks = ATLAS_MAX_BRICKS
const BRICK_META_TEX_WIDTH: u32 = 1024u; // 1 rgba32uint texel/brick (16 B/brick = 15 MiB)
const BRICK_META_TEX_HEIGHT: u32 = 960u;
const MAX_BRICKS_PER_FRAME: u32 = 32768u;
const MAX_DEMAND_PAGES: u32 = 4096u;
const MAX_DEMAND_BRICKS: u32 = 32768u;
const BRICK_NORM_RANGE_FACTOR: f32 = 4.0;

// 2-tier lock-free GPU slab pool for compact per-surface-voxel payloads (16-bit oct normal + 16-bit mat_id):
//   Small slabs: 327,680 x 256 u32 (320 MiB) -> fits 1..256 exposed surface voxels (~98%+ of bricks)
//   Large slabs:  65,536 x 512 u32 (128 MiB) -> fits 257..512 exposed surface voxels (overflow-proof!)
const SMALL_SLAB_WORDS: u32 = 256u;
const LARGE_SLAB_WORDS: u32 = 512u;
const SMALL_SLAB_COUNT: u32 = 327680u;
const LARGE_SLAB_COUNT: u32 = 65536u;
const LARGE_SLAB_BASE_OFFSET: u32 = 83886080u; // SMALL_SLAB_COUNT * SMALL_SLAB_WORDS
const SLAB_HAS_FLAG: u32 = 0x80000000u;
const SLAB_LARGE_FLAG: u32 = 0x40000000u;

// L1 Macro-Page Table states (64^3 per level)
const GPU_PAGE_UNINIT: u32 = 0u;
const GPU_PAGE_EMPTY: u32 = 1u;
const GPU_PAGE_SOLID: u32 = 2u;
const GPU_PAGE_SURFACE_UNALLOC: u32 = 3u;
const GPU_PAGE_SUB_OFFSET: u32 = 4u;

// L2 Sub-Page Brick Pointer states (8^3 per sub-page)
const GPU_CELL_UNINIT: u32 = 0u;
const GPU_CELL_EMPTY: u32 = 1u;
const GPU_CELL_SOLID: u32 = 2u;
const GPU_CELL_BRICK_OFFSET: u32 = 3u;
const GPU_CELL_UNBAKED_FLAG: u32 = 0x80000000u;

// Lock-free ray-guided demand buffer layout (184,328 u32s = ~737 KB)
const DEMAND_PAGE_COUNT_IDX: u32 = 0u;
const DEMAND_BRICK_COUNT_IDX: u32 = 1u;
const DEMAND_PAGE_DEDUP_OFF: u32 = 8u;        // 16384 slots (mask 16383u)
const DEMAND_PAGE_DEDUP_MASK: u32 = 16383u;
const DEMAND_PAGE_LIST_OFF: u32 = 16392u;     // 4096 entries
const DEMAND_BRICK_DEDUP_OFF: u32 = 20488u;   // 131072 slots (mask 131071u)
const DEMAND_BRICK_DEDUP_MASK: u32 = 131071u;
const DEMAND_BRICK_LIST_OFF: u32 = 151560u;   // 32768 entries

fn oct_encode_u16(n_in: vec3<f32>) -> u32 {
    let l1 = abs(n_in.x) + abs(n_in.y) + abs(n_in.z);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), n_in / l1, l1 > 1e-8);
    var oct = n.xy;
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, oct.x >= 0.0);
        let sy = select(-1.0, 1.0, oct.y >= 0.0);
        oct = vec2<f32>((1.0 - abs(oct.y)) * sx, (1.0 - abs(oct.x)) * sy);
    }
    let ux = u32(clamp((oct.x * 0.5 + 0.5) * 255.0 + 0.5, 0.0, 255.0));
    let uy = u32(clamp((oct.y * 0.5 + 0.5) * 255.0 + 0.5, 0.0, 255.0));
    return ux | (uy << 8u);
}

fn oct_decode_u16(packed: u32) -> vec3<f32> {
    let ox = (f32(packed & 0xFFu) * (2.0 / 255.0)) - 1.0;
    let oy = (f32((packed >> 8u) & 0xFFu) * (2.0 / 255.0)) - 1.0;
    var n = vec3<f32>(ox, oy, 1.0 - abs(ox) - abs(oy));
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, n.x >= 0.0);
        let sy = select(-1.0, 1.0, n.y >= 0.0);
        n = vec3<f32>((1.0 - abs(n.y)) * sx, (1.0 - abs(n.x)) * sy, n.z);
    }
    return normalize(n);
}

fn pack_surface_payload(n: vec3<f32>, mat_id: u32) -> u32 {
    return oct_encode_u16(n) | ((mat_id & 0xFFFFu) << 16u);
}

fn unpack_surface_normal(payload: u32) -> vec3<f32> {
    return oct_decode_u16(payload & 0xFFFFu);
}

fn unpack_surface_mat_id(payload: u32) -> u32 {
    return min((payload >> 16u) & 0xFFu, MATERIALS_PER_BODY - 1u);
}

fn brick_occ_coord(brick_idx: u32, quad_idx: u32) -> vec2<u32> {
    return vec2<u32>(((brick_idx & 1023u) << 2u) | (quad_idx & 3u), brick_idx >> 10u);
}

fn brick_meta_coord(brick_idx: u32) -> vec2<u32> {
    return vec2<u32>(brick_idx & 1023u, brick_idx >> 10u);
}

/// Deterministic exposed-surface bitmask for word `w` (0..15) of an 8x8x8 brick occupancy array.
/// A 1-bit is exposed iff it lies on the brick boundary OR has at least one 6-connected 0-bit neighbor.
fn compute_exposed_word_from_neighbors(
    w: u32,
    cur: u32,
    y_pair: u32,
    z_minus: u32,
    z_plus: u32,
) -> u32 {
    if (cur == 0u) {
        return 0u;
    }
    let empty = ~cur;
    let nx = 0x81818181u | ((empty & 0x7F7F7F7Fu) << 1u) | ((empty & 0xFEFEFEFEu) >> 1u);
    let ny_minus = (empty << 8u) | select((~y_pair) >> 24u, 0x000000FFu, (w & 1u) == 0u);
    let ny_plus = (empty >> 8u) | select((~y_pair) << 24u, 0xFF000000u, (w & 1u) != 0u);
    let nz_minus = select(~z_minus, 0xFFFFFFFFu, w < 2u);
    let nz_plus = select(~z_plus, 0xFFFFFFFFu, w >= 14u);
    return cur & (nx | ny_minus | ny_plus | nz_minus | nz_plus);
}

// Dynamic pixel-driven activation: begins BEFORE 1 px can see `max_span` (0.25..1.25 px).
fn pixel_layer_weight(max_span: f32, pixel_size: f32) -> f32 {
    return smoothstep(0.25 * pixel_size, 1.25 * pixel_size, max_span);
}

// Strict Nyquist feature-width gate (ProcGen_spec §3): prevents thin 3D features
// (branches, leaves, blades) from aliasing into disconnected voxel dust in coarse bricks.
fn nyquist_weight(feature_w: f32, voxel_spacing: f32) -> f32 {
    return smoothstep(1.35 * voxel_spacing, 2.40 * voxel_spacing, feature_w);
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

// --- Multi-Scale Deterministic Impact Crater Field (4096m, 512m, 64m cells; matches CPU solar_system.rs) ---
fn eval_crater_field_gpu(body: BodyGpu, p: vec3<f32>, voxel_spacing: f32) -> f32 {
    let crater_dens = body.ring_params.w;
    if (crater_dens <= 0.02) {
        return 0.0;
    }
    let max_h = body.cam_frac_1m.w;
    let seed = body.meta_u32.x;
    let use_split = body.ridge_dist.w < 1.5e9;
    let cam_cell = body.cam_cell_1m.xyz;
    let cam_frac_p = body.cam_frac_1m.xyz + p;
    let local_macro = p - body.rel_pos_radius.xyz;

    let c_spans = array<f32, 3>(10000.0, 1400.0, 180.0);
    let c_shifts = array<u32, 3>(12u, 9u, 6u);
    let c_inv = array<f32, 3>(1.0 / 4096.0, 1.0 / 512.0, 1.0 / 64.0);
    let c_depths = array<f32, 3>(
        min(max_h * 0.065, 380.0),
        min(max_h * 0.012, 52.0),
        6.5,
    );
    let thresh = 1.0 - min(0.52 * crater_dens, 0.68);
    var total_c: f32 = 0.0;

    for (var ci: u32 = 0u; ci < 3u; ci = ci + 1u) {
        let wc = pixel_layer_weight(c_spans[ci], voxel_spacing);
        if (wc <= 0.0001) {
            continue;
        }
        var cid: vec3<i32>;
        var frac_in_cell: vec3<f32>;
        if (use_split) {
            let sh = c_shifts[ci];
            let mask = (1i << sh) - 1i;
            let q = vec3<i32>(cam_cell.x >> sh, cam_cell.y >> sh, cam_cell.z >> sh);
            let r = vec3<i32>(cam_cell.x & mask, cam_cell.y & mask, cam_cell.z & mask);
            let sc = (vec3<f32>(r) + cam_frac_p) * c_inv[ci];
            let fl = floor(sc);
            cid = q + vec3<i32>(fl);
            frac_in_cell = sc - fl;
        } else {
            let sc = local_macro * c_inv[ci];
            let fl = floor(sc);
            cid = vec3<i32>(fl);
            frac_in_cell = sc - fl;
        }

        let cseed = seed + 3100u + ci * 211u;
        let h = hash3(cid.x, cid.y, cid.z, cseed);
        if (h > thresh) {
            let jx = (hash3(cid.x, cid.y, cid.z, cseed + 13u) - 0.5) * 0.36;
            let jy = (hash3(cid.x, cid.y, cid.z, cseed + 29u) - 0.5) * 0.36;
            let jz = (hash3(cid.x, cid.y, cid.z, cseed + 47u) - 0.5) * 0.36;
            let dvec = frac_in_cell - (vec3<f32>(0.5) + vec3<f32>(jx, jy, jz));
            let dist = length(dvec);
            let rad = 0.22 + 0.15 * ((h - thresh) / max(1.0 - thresh, 0.01));
            let u = dist / rad;
            if (u < 1.35) {
                let bowl = select(0.0, (u * u - 1.0) * 0.92, u < 1.0);
                let rim_t = (u - 1.0) * 4.8;
                let rim = exp(-(rim_t * rim_t)) * 0.28;
                var peak: f32 = 0.0;
                if (ci < 2u && u < 0.35) {
                    let pt = 1.0 - u / 0.35;
                    peak = pt * pt * 0.30;
                }
                let fade_edge = smoothstep(1.35, 1.08, u);
                total_c = total_c + (bowl + rim + peak) * fade_edge * c_depths[ci] * wc;
            }
        }
    }
    return total_c;
}

// --- Compact 12-Iteration Meso + Fine Loop (Layers 8..11 + Craters + Canyon Terraces + Sand Ripples/Grains) ---
// Single `value_noise_split` call site keeps register usage tiny and matches CPU bit-for-bit!
fn evaluate_body_fine_octaves(
    body: BodyGpu,
    p: vec3<f32>,
    d_after_macro: f32,
    cont_signed: f32,
    voxel_spacing: f32,
) -> f32 {
    let max_h = body.cam_frac_1m.w;
    if (abs(d_after_macro) > max_h * 0.28 + 32.0) {
        return 0.0;
    }

    let seed = body.meta_u32.x;
    let arch = body.meta_u32.w;
    let is_arid = arch == 1u;
    let is_glacial = arch == 3u;
    let rough_boost = 0.75 + body.basin_rough.w * 0.55;
    let dune_frac = body.biome_params.z;
    let local_macro = p - body.rel_pos_radius.xyz;
    let cam_cell = body.cam_cell_1m.xyz;
    let cam_frac_p = body.cam_frac_1m.xyz + p;
    let use_split = body.ridge_dist.w < 1.5e9;
    let land_mask = smoothstep(-0.04, 0.12, cont_signed);
    let grain_boost = 0.7 + 0.9 * dune_frac;

    // 12 exact power-of-two octaves: 16384m (Lakes), 4096m (Glaciers/Valleys), 1024m & 256m (Mountains/Mesas/Crevasses),
    // 64m & 16m (Hills & Knife-Edge Sand Dunes), 4m, 1m, 0.25m (Sand Ripples), 0.0625m, 0.015625m, 0.00390625m (Sand Grains)
    let spans = array<f32, 12>(50000.0, 20000.0, 5000.0, 1200.0, 120.0, 35.0, 8.8, 2.2, 0.55, 0.14, 0.035, 0.0085);
    let fine_amps = array<f32, 6>(0.22, 0.065, 0.018, 0.0048, 0.0014, 0.00045);

    var fine: f32 = 0.0;
    if (body.ring_params.w > 0.02) {
        fine = eval_crater_field_gpu(body, p, voxel_spacing);
    }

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
            amp = clamp(max_h * 0.00014, 0.35, 1.85);
        } else {
            let fi = i - 6u;
            amp = fine_amps[fi] * select(rough_boost, grain_boost, fi >= 4u);
        }

        if (amp <= 1e-6) {
            wl = wl * 0.25;
            inv_wl = inv_wl * 4.0;
            continue;
        }
        if (i > 0u && abs(d_after_macro - fine) > amp * 4.5 + 0.005) {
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
        } else if (i == 2u) {
            var h1024 = smooth_ridge(n);
            if (is_arid) {
                // Stratified stepped canyon mesas & sedimentary benches
                let s = h1024 * 4.0;
                let terraced = (floor(s) + smoothstep(0.18, 0.82, s - floor(s))) * 0.25;
                h1024 = h1024 * 0.35 + terraced * 0.65;
            }
            delta = h1024 * amp;
        } else if (i == 3u) {
            var h256 = smooth_ridge(n);
            if (is_arid) {
                let s = h256 * 3.0;
                let terraced = (floor(s) + smoothstep(0.20, 0.80, s - floor(s))) * (1.0 / 3.0);
                h256 = h256 * 0.40 + terraced * 0.60;
            } else if (is_glacial) {
                // Sharp glacial crevasse cracks
                let crev = -smoothstep(0.08, 0.0, abs(n)) * 0.85;
                h256 = h256 * 0.55 + crev;
            }
            delta = h256 * amp;
        } else if (i == 5u) {
            // Exact integer-periodic 16m sharp knife-edge wind-sculpted barchan/star dunes (matches CPU!)
            let rx = f32(cam_cell.x & 15) + cam_frac_p.x;
            let rz = f32(cam_cell.z & 15) + cam_frac_p.z;
            let phase = (rx + rz) * (6.2831853 / 16.0) + n * 2.4;
            let s_p = sin(phase + 0.38 * sin(phase));
            let knife_dune = (1.0 - sqrt(s_p * s_p + 0.08)) * 1.55 - 0.60;
            delta = (n * 0.38 + knife_dune * 0.62 * clamp(dune_frac, 0.05, 1.0)) * amp;
        } else if (i == 8u && dune_frac > 0.25) {
            // 25 cm wind-blown sand ripples (gentle slope to keep MODE_10_BRICK_ERROR clean — PG-017)
            let rx = f32(cam_cell.x & 3) + cam_frac_p.x;
            let rz = f32(cam_cell.z & 3) + cam_frac_p.z;
            let r_phase = (rx * 0.8 + rz * 0.6) * (6.2831853 * 4.0) + n * 1.4;
            delta = (n * 0.60 + sin(r_phase) * 0.24 * dune_frac) * amp;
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

/// 3D gyroid-like porous foliage leaf-cluster carving noise (breaks smooth spheres into airy, ragged leaves).
fn leaf_cluster_carve(p: vec3<f32>, phase: f32) -> f32 {
    let q = p * 3.4 + vec3<f32>(phase * 7.1, phase * 3.7, phase * 11.3);
    let g1 = dot(sin(q), cos(q.yzx));
    let q2 = p * 7.8 - vec3<f32>(phase * 5.3, phase * 9.1, phase * 2.9);
    let g2 = dot(sin(q2), cos(q2.zxy));
    return g1 * 0.22 + g2 * 0.09;
}

/// Exact Euclidean SDF for a vertical regular hexagonal organ-pipe basalt column (y from -0.45 to top_h).
/// Flat-top inradius `r` with slight edge chamfer for natural volcanic cleavage (Lipschitz = 1.0, fixes PG-009).
fn sd_hex_prism_y(p: vec3<f32>, r: f32, top_h: f32) -> f32 {
    let k = vec3<f32>(-0.8660254, 0.5, 0.57735027);
    var q = abs(vec2<f32>(p.x, p.z));
    q = q - 2.0 * min(dot(k.xy, q), 0.0) * k.xy;
    q = q - vec2<f32>(clamp(q.x, -k.z * r, k.z * r), r);
    let d_xz = length(q) * sign(q.y);
    let mid_y = (top_h - 0.45) * 0.5;
    let half_y = (top_h + 0.45) * 0.5;
    let d_y = abs(p.y - mid_y) - half_y;
    let w = vec2<f32>(d_xz, d_y);
    return min(max(w.x, w.y), 0.0) + length(max(w, vec2<f32>(0.0))) - 0.035;
}

/// Evaluates all 100% procedural hierarchical SDF prop layers (Layers 12..20 + multi-species realistic trees):
///   1.0 = Oak Trunk, 2.0 = Oak Branch, 3.0 = Oak Porous Canopy, 4.0 = Angular Boulder, 5.0 = Fern/Shrub,
///   6.0 = Angular Cobble, 7.0 = Fallen Leaf/Pinecone, 8.0 = Pebble/Acorn, 9.0 = Forest Humus Pellet,
///   10.0 = Grass Tussock, 11.0 = Gravel/Grit, 12.0 = Conifer Bark, 13.0 = Conifer Tiered Needles,
///   14.0 = Acacia Bark, 15.0 = Acacia Umbrella Canopy, 16.0 = Desert Columnar Cactus,
///   17.0 = Fallen Mossy Nurse Log, 18.0 = Wild Forest Mushroom,
///   19.0 = Mangrove Prop-Root Bark, 20.0 = Mangrove Waxy Canopy, 21.0 = Tide-Line Oyster/Barnacle Shell,
///   22.0 = Columnar Volcanic Basalt Outcrop, 23.0 = Sun-Bleached Coastal Driftwood,
///   24.0 = Tide-Pool Coral/Limestone Boulder, 25.0 = Volcanic Sulfur Fumarole Chimney,
///   26.0 = Glowing Volcanic Vent Core, 27.0 = Arid Canyon Sandstone Hoodoo,
///   28.0 = Translucent Blue Glacial Ice Serac.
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
    // Allow Tier 1 coarse canopy envelopes up to s(L) = 8.5 m (Nyquist-gated per feature width)
    if (voxel_spacing > 8.5 || base_sdf > 11.5 || base_sdf < -0.6 || body.ridge_dist.w > 1.5e9) {
        return vec3<f32>(base_sdf, 0.0, 0.0);
    }
    if (wetness > 0.5 && d_sphere < ocean_lvl - 0.8) {
        return vec3<f32>(base_sdf, 0.0, 0.0);
    }

    let up_dir = body.radial_up_shell.xyz;
    let face = dominant_face_u32(up_dir);
    let cam_uv = tangent_axes_i32(body.cam_cell_1m.xyz, face);
    let p_proj = p - up_dir * clamp(base_sdf, -0.35, 10.0);
    let frac_uv = tangent_axes_f32(body.cam_frac_1m.xyz + p_proj, face);
    let seed = body.meta_u32.x;
    let arch = body.meta_u32.w;
    let max_h = max(body.cam_frac_1m.w, 1.0);
    let alt_frac = clamp((d_sphere - ocean_lvl) / max_h, 0.0, 1.0);
    let lat = abs(up_dir.y);

    // Nested Level 3 (64m grove/species cluster) & Level 4 (8m micro-cluster) fields
    let sub_n = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p_proj, 6u, 1.0 / 64.0, seed + 809u);
    let species_n = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p_proj, 8u, 1.0 / 256.0, seed + 1237u);
    let micro_cl = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p_proj, 3u, 0.125, seed + 907u);
    let grove_cluster = smoothstep(-0.14, 0.48, sub_n);
    let stone_cluster = smoothstep(-0.08, 0.56, micro_cl * 0.70 - sub_n * 0.30);

    // Parent climate inheritance: latitude + altitude + ice cap suppress flora smoothly
    let ice_line = 0.94 - body.ocean_params.w * 0.62;
    let ice_suppress = 1.0 - smoothstep(ice_line - 0.10, ice_line + 0.08, lat + alt_frac * 0.52);
    let flora_local = body.biome_params.y * ice_suppress * (1.0 - smoothstep(0.42, 0.66, alt_frac)) * (0.28 + 0.92 * grove_cluster);
    let meadow_local = body.biome_params.y * ice_suppress * (1.0 - smoothstep(0.44, 0.68, alt_frac)) * (0.55 + 0.45 * (1.0 - stone_cluster));
    let rock_factor = clamp((1.0 - body.biome_params.x * 0.42 + alt_frac * 0.48) * (0.14 + 1.25 * stone_cluster), 0.05, 1.0);

    var d = base_sdf;
    var prop_id: f32 = 0.0;
    var prop_var: f32 = 0.0;

    // --- Layer 12d: Coastal Mangrove Stand (Tier 1 Dome -> Tier 2 Prop-Root Arches -> Tier 3 Carved Crown -> Tier 4 Root Shells) ---
    // Inherits planet wetness, flora density, low coastal elevation, and warm tropical latitude.
    // Compute ground_alt directly beneath the point so canopies are NEVER sliced flat at y = 6.0 m!
    let sea_alt = d_sphere - ocean_lvl;
    let ground_alt = (d_sphere - base_sdf) - ocean_lvl;
    let is_coastal_marsh = wetness > 0.50
        && body.ocean_params.y > 0.05
        && body.biome_params.y > 0.25
        && ground_alt > -0.45
        && ground_alt < 4.5
        && sea_alt > -0.60
        && sea_alt < 11.2
        && lat < 0.48;

    if (is_coastal_marsh && voxel_spacing < 6.5 && base_sdf > -0.6 && base_sdf < 10.5) {
        // Grouped randomness: 64 m coastal cove cluster projected to ground plane (zero horizontal slicing!)
        let cove_n = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p_proj, 6u, 1.0 / 64.0, seed + 3109u);
        if (cove_n > -0.35) {
            // Precision-safe 16 m cell grid (2^4 = 16 m)
            let mpc = prop_cell_2d_ge1(cam_uv, frac_uv, 4u, 16.0, 0.0625);
            if (max(abs(mpc.duv.x), abs(mpc.duv.y)) < 7.6) {
                // Deterministic parent seed inherited by EVERY LOD tier (Tier 1..4)
                let mh = hash2(mpc.id.x, mpc.id.y, seed + 3137u);
                let m_thresh = 0.62 - 0.25 * clamp(cove_n, -0.4, 0.8);
                if (mh > m_thresh) {
                    let size_m = clamp((mh - m_thresh) / max(1.0 - m_thresh, 0.05), 0.0, 1.0);
                    let jx = (hash2(mpc.id.x, mpc.id.y, seed + 3163u) - 0.5) * 4.4;
                    let jy = (hash2(mpc.id.x, mpc.id.y, seed + 3181u) - 0.5) * 4.4;
                    let lx = mpc.duv.x - jx;
                    let lz = mpc.duv.y - jy;
                    let mp = vec3<f32>(lx, base_sdf, lz);

                    let w_stand = nyquist_weight(3.2, voxel_spacing);
                    let w_roots = nyquist_weight(0.32, voxel_spacing);   // Tier 2: arched prop-root legs
                    let w_carve = nyquist_weight(0.36, voxel_spacing);   // Tier 3: porous sunlit crown cutouts
                    let w_shell = nyquist_weight(0.055, voxel_spacing);  // Tier 4: ant-scale tide-line shells on roots

                    let trunk_h = (3.1 + size_m * 1.6) * w_stand;
                    let crown_r = (1.85 + size_m * 0.95) * w_stand;
                    let lean = vec2<f32>(
                        (hash2(mpc.id.x, mpc.id.y, seed + 3191u) - 0.5) * 1.15,
                        (hash2(mpc.id.x, mpc.id.y, seed + 3203u) - 0.5) * 1.15,
                    );
                    let env_c = vec3<f32>(lean.x * 0.5, trunk_h + crown_r * 0.35, lean.y * 0.5);
                    let eq = mp - env_c;
                    // Tier 1 Volume-Preserving Coarse Envelope (fast dome for distant bricks)
                    let d_env = (length(vec3<f32>(eq.x, eq.y * 1.45, eq.z)) - crown_r * 1.32) * 0.78;

                    if (w_roots <= 0.005) {
                        if (d_env < d) {
                            d = d_env;
                            prop_id = 20.0;
                            prop_var = size_m;
                        }
                    } else {
                        // Tier 2+: Elevated central trunk starting at prop-root junction (y = 1.45 m)
                        let root_hub = vec3<f32>(lean.x * 0.18, 1.45 * w_stand, lean.y * 0.18);
                        let trunk_top = vec3<f32>(lean.x * 0.55, trunk_h, lean.y * 0.55);
                        var d_wood = sd_taper_capsule(mp, root_hub, trunk_top, 0.25 * w_stand, 0.13 * w_stand) * 0.80;

                        // 5 Arched Prop-Root Legs fanning out from trunk hub into tidal mud & shallow water
                        let base_ang = mh * 6.2831853;
                        for (var ri: u32 = 0u; ri < 5u; ri = ri + 1u) {
                            let fr = f32(ri);
                            let ang = base_ang + fr * 1.2566 + 0.26 * sin(fr * 3.1 + mh * 9.0);
                            let r_dir = vec2<f32>(cos(ang), sin(ang));
                            let r_span = (1.50 + 0.70 * size_m) * (0.85 + 0.22 * (fr % 2.0)) * w_stand;
                            let knee = root_hub + vec3<f32>(r_dir.x * r_span * 0.55, 0.28 * w_stand, r_dir.y * r_span * 0.55);
                            let foot = vec3<f32>(r_dir.x * r_span, -0.55, r_dir.y * r_span);
                            let r_rad = (0.12 + 0.05 * size_m) * w_roots;
                            let d_leg1 = sd_taper_capsule(mp, root_hub, knee, r_rad * 1.15, r_rad * 0.88) * 0.80;
                            let d_leg2 = sd_taper_capsule(mp, knee, foot, r_rad * 0.88, r_rad * 0.62) * 0.80;
                            d_wood = smin_poly(d_wood, min(d_leg1, d_leg2), 0.08 * w_roots);
                        }

                        // Tier 3: Multi-lobe porous mangrove canopy refined inside exact Tier 1 envelope
                        // Initialize from lobe 0 directly (never 1e9!) to avoid GPU fast-math mix() NaN/box artifacts.
                        var d_canopy: f32 = d_env;
                        for (var li: u32 = 0u; li < 4u; li = li + 1u) {
                            let fl = f32(li);
                            let lang = base_ang + fl * 1.57 + 0.4;
                            let l_off = vec3<f32>(cos(lang) * crown_r * 0.55, 0.30 + 0.28 * (fl % 2.0), sin(lang) * crown_r * 0.55);
                            let l_rad = crown_r * (0.72 + 0.14 * (fl % 2.0));
                            let lr = mp - (trunk_top + l_off);
                            let carve = select(0.0, leaf_cluster_carve(lr * 1.2, mh + fl * 1.9) * (0.28 * l_rad) * w_carve, w_carve > 0.01);
                            let d_lobe = (length(vec3<f32>(lr.x, lr.y * 1.45, lr.z)) - l_rad + carve) * 0.64;
                            if (li == 0u) {
                                d_canopy = d_lobe;
                            } else {
                                d_canopy = smin_poly(d_canopy, d_lobe, max(0.22 * w_stand, 0.02));
                            }
                        }
                        d_canopy = mix(d_env, d_canopy, w_roots);

                        // Tier 4: Ant-scale tide-line oyster/barnacle nodules clustered on lower prop roots (y < 0.75 m)
                        var is_shell = false;
                        if (w_shell > 0.01 && base_sdf < 0.75 && d_wood < 0.12) {
                            let sh_n = value_noise_pow2_lt1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, 32i, 32.0, seed + 3251u);
                            if (sh_n > 0.42) {
                                d_wood = d_wood - (sh_n - 0.42) * 0.045 * w_shell;
                                is_shell = true;
                            }
                        }

                        if (d_wood < d) {
                            d = d_wood;
                            prop_id = select(19.0, 21.0, is_shell);
                            prop_var = size_m;
                        }
                        if (d_canopy < d) {
                            d = d_canopy;
                            prop_id = 20.0;
                            prop_var = size_m;
                        }
                    }
                }
            }
        }
    }

    // --- Layer 12e: Columnar Basalt Sea Cliffs & Hexagonal Organ-Pipe Outcrops ---
    // True analytical 7-hex-prism SDF (fixes PG-009: exact Lipschitz = 1.0, zero floor() height jump!).
    let is_basalt_zone = (arch == 4u) || (wetness > 0.35 && ground_alt > -1.0 && ground_alt < 18.0 && sea_alt > -1.0 && sea_alt < 26.0 && body.biome_params.z < 0.45);
    if (is_basalt_zone && voxel_spacing < 4.5 && base_sdf > -0.6 && base_sdf < 6.8) {
        let w_stack = nyquist_weight(2.6, voxel_spacing);
        if (w_stack > 0.005) {
            let b_prov = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p_proj, 6u, 1.0 / 64.0, seed + 4099u);
            if (b_prov > 0.14) {
                let bpc = prop_cell_2d_ge1(cam_uv, frac_uv, 4u, 16.0, 0.0625);
                let bh = hash2(bpc.id.x, bpc.id.y, seed + 4127u);
                if (bh > 0.62) {
                    let b_jx = (hash2(bpc.id.x, bpc.id.y, seed + 4139u) - 0.5) * 3.0;
                    let b_jy = (hash2(bpc.id.x, bpc.id.y, seed + 4153u) - 0.5) * 3.0;
                    let bl = bpc.duv - vec2<f32>(b_jx, b_jy);
                    if (length(bl) < 5.8) {
                        let w_hex = nyquist_weight(0.75, voxel_spacing);
                        let stack_h = (2.8 + (bh - 0.62) * 5.5) * w_stack;
                        let yaw = bh * 6.2831853;
                        let cy = cos(yaw);
                        let sy = sin(yaw);
                        let r_bl = vec2<f32>(bl.x * cy - bl.y * sy, bl.x * sy + bl.y * cy);
                        let bp = vec3<f32>(r_bl.x, base_sdf, r_bl.y);

                        // Tier 1 Volume-Preserving Pedestal Envelope matching the 7-column cluster footprint
                        let d_env = sd_hex_prism_y(bp, 2.55 * w_stack, stack_h * 0.76);
                        var d_basalt = d_env;

                        if (w_hex > 0.01) {
                            let col_r = 0.76 * w_stack;
                            let pack_d = col_r * 2.08; // crisp ~0.06 m fracture seam between packed columns
                            // Center hero column (tallest organ pipe)
                            var d_cols = sd_hex_prism_y(bp, col_r * 1.04, stack_h);
                            // 6 Packed surrounding hexagonal columns at stepped heights
                            for (var ci: u32 = 0u; ci < 6u; ci = ci + 1u) {
                                let fc = f32(ci);
                                let ang = fc * 1.04719755 + 0.52359878;
                                let c_off = vec2<f32>(cos(ang) * pack_d, sin(ang) * pack_d);
                                let ch_hash = hash2(bpc.id.x + i32(ci) * 7, bpc.id.y + i32(ci) * 13, seed + 4177u);
                                let ch_h = stack_h * (0.34 + 0.58 * ch_hash);
                                let dc = sd_hex_prism_y(bp - vec3<f32>(c_off.x, 0.0, c_off.y), col_r * 0.96, ch_h);
                                d_cols = min(d_cols, dc);
                            }
                            d_basalt = mix(d_env, d_cols, w_hex);
                        }

                        if (d_basalt < d) {
                            d = d_basalt;
                            prop_id = 22.0; // Columnar volcanic basalt
                            prop_var = bh;
                        }
                    }
                }
            }
        }
    }

    // --- Layer 12f: Coastal Tide-Pool Driftwood & Eroded Coral/Limestone Boulders ---
    // Populates wet shorelines around mangroves & basalt stacks with realistic littoral debris.
    // Uses ground_alt (PG-002), p_proj cluster noise (PG-003), and exact Lipschitz-safe SDFs (PG-009).
    let is_tidal_shore = wetness > 0.50
        && body.ocean_params.y > 0.05
        && ground_alt > -0.65
        && ground_alt < 3.8
        && sea_alt > -0.75
        && sea_alt < 4.5
        && lat < 0.62;
    if (is_tidal_shore && voxel_spacing < 1.2 && base_sdf > -0.45 && base_sdf < 1.8) {
        let w_coral = nyquist_weight(0.45, voxel_spacing);
        let w_drift = nyquist_weight(0.32, voxel_spacing);
        if (w_coral > 0.005 || w_drift > 0.005) {
            let shore_cl = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p_proj, 5u, 1.0 / 32.0, seed + 4513u);
            if (shore_cl > 0.02) {
                let dpc = prop_cell_2d_ge1(cam_uv, frac_uv, 3u, 8.0, 0.125);
                if (max(abs(dpc.duv.x), abs(dpc.duv.y)) < 3.7) {
                    let dh = hash2(dpc.id.x, dpc.id.y, seed + 4547u);
                    if (dh > 0.62 && w_drift > 0.01 && dh < 0.80) {
                        // Organic bent driftwood log with broken side branch stub (PG-014)
                        let jx = (hash2(dpc.id.x, dpc.id.y, seed + 4561u) - 0.5) * 1.8;
                        let jy = (hash2(dpc.id.x, dpc.id.y, seed + 4567u) - 0.5) * 1.8;
                        let ang = dh * 6.2831853 * 3.7;
                        let ld = vec2<f32>(cos(ang), sin(ang));
                        let lp_dir = vec2<f32>(-ld.y, ld.x);
                        let len = (1.10 + (dh - 0.62) * 5.8) * w_drift;
                        let rad = (0.10 + (dh - 0.62) * 0.42) * w_drift;
                        let bow = sin(dh * 19.3) * 0.34 * w_drift;
                        let lp = vec3<f32>(dpc.duv.x - jx, base_sdf - rad * 0.20, dpc.duv.y - jy);
                        let la = vec3<f32>(-ld.x * len, 0.02 * w_drift, -ld.y * len);
                        let lmid = vec3<f32>(lp_dir.x * bow, 0.09 * w_drift, lp_dir.y * bow);
                        let lb = vec3<f32>(ld.x * len, 0.04 * w_drift, ld.y * len);
                        let d_seg1 = sd_taper_capsule(lp, la, lmid, rad, rad * 0.86);
                        let d_seg2 = sd_taper_capsule(lp, lmid, lb, rad * 0.86, rad * 0.52);
                        let stub_side = select(-1.0, 1.0, fract(dh * 13.7) > 0.5);
                        let lstub = lmid + vec3<f32>((ld.x * 0.45 + lp_dir.x * stub_side * 0.85) * 0.65 * w_drift, 0.22 * w_drift, (ld.y * 0.45 + lp_dir.y * stub_side * 0.85) * 0.65 * w_drift);
                        let d_stub = sd_taper_capsule(lp, lmid, lstub, rad * 0.58, rad * 0.24);
                        let w_flute = nyquist_weight(0.14, voxel_spacing);
                        let flute = 0.012 * sin((lp.x * ld.y - lp.z * ld.x) * 28.0 + dh * 11.0) * w_flute;
                        let d_log = (min(min(d_seg1, d_seg2), d_stub) + flute) * 0.78;
                        if (d_log < d) {
                            d = d_log;
                            prop_id = 23.0; // Sun-bleached coastal driftwood
                            prop_var = (dh - 0.62) * 5.0;
                        }
                    } else if (dh >= 0.78 && w_coral > 0.01) {
                        // Eroded angular/porous tide-pool limestone & coral boulder (PG-014)
                        let jx = (hash2(dpc.id.x, dpc.id.y, seed + 4583u) - 0.5) * 2.4;
                        let jy = (hash2(dpc.id.x, dpc.id.y, seed + 4591u) - 0.5) * 2.4;
                        let r_b = (0.36 + (dh - 0.78) * 2.2) * w_coral;
                        let bp = vec3<f32>(dpc.duv.x - jx, (base_sdf - r_b * 0.16) * 1.38, dpc.duv.y - jy);
                        let w_pore = nyquist_weight(0.24, voxel_spacing);
                        let n_rot = vec3<f32>(sin(dh * 11.0), 0.35, cos(dh * 11.0));
                        let facet = (abs(dot(bp, normalize(n_rot))) * 0.22 + abs(bp.x * 0.4 - bp.z * 0.35) * 0.18) * w_coral;
                        let carve = select(0.0, leaf_cluster_carve(bp * (1.7 / max(r_b, 0.15)), dh * 6.7) * (0.18 * r_b) * w_pore, w_pore > 0.01);
                        let d_boulder = (length(bp) - r_b + facet + carve) * 0.66;
                        if (d_boulder < d) {
                            d = d_boulder;
                            prop_id = 24.0; // Tide-pool coral/limestone boulder
                            prop_var = (dh - 0.78) * 4.5;
                        }
                    }
                }
            }
        }
    }

    // --- Layer 12g: Volcanic Sulfur Fumarole Chimneys & Hornitos (arch == 4u) ---
    // Nested geothermal vent fields (64 m at p_proj -> 16 m cell -> lumpy fluted hornito + glowing summit vent).
    if (arch == 4u && body.peak_pad.w > 0.30 && voxel_spacing < 3.5 && base_sdf > -0.6 && base_sdf < 8.0) {
        let w_horn = nyquist_weight(0.95, voxel_spacing);
        if (w_horn > 0.005) {
            let v_field = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p_proj, 6u, 1.0 / 64.0, seed + 5101u);
            let v_thresh = 0.68 - 0.24 * clamp(v_field, -0.5, 0.8);
            let vpc = prop_cell_2d_ge1(cam_uv, frac_uv, 4u, 16.0, 0.0625);
            let vh = hash2(vpc.id.x, vpc.id.y, seed + 5119u);
            if (vh > v_thresh) {
                let jx = (hash2(vpc.id.x, vpc.id.y, seed + 5147u) - 0.5) * 4.0;
                let jy = (hash2(vpc.id.x, vpc.id.y, seed + 5167u) - 0.5) * 4.0;
                let vp = vec3<f32>(vpc.duv.x - jx, base_sdf, vpc.duv.y - jy);
                let v_sz = clamp((vh - v_thresh) / max(1.0 - v_thresh, 0.05), 0.0, 1.0);
                let v_h = (2.1 + v_sz * 3.9) * w_horn;
                let r_bot = (1.35 + v_sz * 0.95) * w_horn;
                let r_top = (0.42 + v_sz * 0.26) * w_horn;
                let lean_v = vec2<f32>((hash2(vpc.id.x, vpc.id.y, seed + 5179u) - 0.5) * 0.65, (hash2(vpc.id.x, vpc.id.y, seed + 5189u) - 0.5) * 0.65);
                let top_pt = vec3<f32>(lean_v.x, v_h, lean_v.y);
                let w_rib = nyquist_weight(0.24, voxel_spacing);
                let vang = atan2(vp.z, vp.x);
                // Irregular lumpy hornito silhouette (avoids smooth cone look — PG-015)
                let bulge = 0.14 * sin(vp.y * 2.4 + vh * 11.0) * (1.0 - smoothstep(0.0, v_h, vp.y));
                let flute = (0.085 * sin(vang * 5.0 + vh * 9.0) + 0.045 * cos(vang * 11.0 - vp.y * 2.5) + bulge) * w_rib;
                var d_chim = (sd_taper_capsule(vp, vec3<f32>(0.0, -0.45, 0.0), top_pt, r_bot, r_top) + flute) * 0.72;

                // Carve recessed summit crater throat & place glowing molten vent core (Nyquist-gated)
                let w_vent = nyquist_weight(0.28, voxel_spacing);
                var is_core = false;
                if (w_vent > 0.01) {
                    let d_throat = length(vp - (top_pt + vec3<f32>(0.0, r_top * 0.12, 0.0))) - r_top * 0.78;
                    d_chim = max(d_chim, -d_throat * 0.76);
                    let d_core = length(vp - (top_pt - vec3<f32>(0.0, r_top * 0.06, 0.0))) - r_top * 0.56 * w_vent;
                    if (d_core < d_chim) {
                        d_chim = d_core;
                        is_core = true;
                    }
                }

                if (d_chim < d) {
                    d = d_chim;
                    prop_id = select(25.0, 26.0, is_core);
                    prop_var = v_sz;
                }
            }
        }
    }

    // --- Layer 12h: Arid Canyon Sandstone Hoodoos (arch == 1u) ---
    // Eroded sedimentary pillar with narrow shale waist + wider sun-baked sandstone caprock slab.
    if (arch == 1u && voxel_spacing < 4.5 && base_sdf > -0.6 && base_sdf < 9.5) {
        let w_hoodoo = nyquist_weight(1.4, voxel_spacing);
        if (w_hoodoo > 0.005) {
            let h_field = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p_proj, 6u, 1.0 / 64.0, seed + 6101u);
            let h_thresh = 0.72 - 0.22 * clamp(h_field, -0.5, 0.8);
            let hpc = prop_cell_2d_ge1(cam_uv, frac_uv, 4u, 16.0, 0.0625);
            let hh = hash2(hpc.id.x, hpc.id.y, seed + 6121u);
            if (hh > h_thresh) {
                let jx = (hash2(hpc.id.x, hpc.id.y, seed + 6143u) - 0.5) * 4.2;
                let jy = (hash2(hpc.id.x, hpc.id.y, seed + 6163u) - 0.5) * 4.2;
                let hp = vec3<f32>(hpc.duv.x - jx, base_sdf, hpc.duv.y - jy);
                let h_sz = clamp((hh - h_thresh) / max(1.0 - h_thresh, 0.05), 0.0, 1.0);
                let tot_h = (3.4 + h_sz * 4.6) * w_hoodoo;
                let waist_r = (0.58 + h_sz * 0.34) * w_hoodoo;
                // Clean horizontal sedimentary pinch/bulge profile (subtle, avoids slope-helix distortion — PG-016)
                let strata = 0.075 * sin(hp.y * 3.0 + hh * 13.0) + 0.035 * cos(hp.y * 6.2);
                let d_shaft = (sd_taper_capsule(hp, vec3<f32>(0.0, -0.45, 0.0), vec3<f32>(0.0, tot_h * 0.84, 0.0), waist_r * 1.42, waist_r * 0.84) + strata) * 0.74;
                // Wider overhanging caprock slab balanced on top
                let cap_c = hp - vec3<f32>(0.0, tot_h * 0.88, 0.0);
                let cap_r = (1.12 + h_sz * 0.62) * w_hoodoo;
                let d_cap = (length(vec3<f32>(cap_c.x, cap_c.y * 1.95, cap_c.z)) - cap_r) * 0.74;
                let d_hoodoo = smin_poly(d_shaft, d_cap, max(0.18 * w_hoodoo, 0.02));
                if (d_hoodoo < d) {
                    d = d_hoodoo;
                    prop_id = 27.0; // Stratified sandstone hoodoo
                    prop_var = h_sz;
                }
            }
        }
    }

    // --- Layer 12i: Glacial Ice Seracs & Cleaved Ice Spires (arch == 3u) ---
    // Nested ice-fall fields (64 m at p_proj -> 16 m cell -> tilted cleaved glacial wedge + secondary blade).
    if (arch == 3u && voxel_spacing < 4.5 && base_sdf > -0.6 && base_sdf < 9.5) {
        let w_serac = nyquist_weight(1.3, voxel_spacing);
        if (w_serac > 0.005) {
            let g_field = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p_proj, 6u, 1.0 / 64.0, seed + 7103u);
            let g_thresh = 0.68 - 0.24 * clamp(g_field, -0.5, 0.8);
            let gpc = prop_cell_2d_ge1(cam_uv, frac_uv, 4u, 16.0, 0.0625);
            let gh = hash2(gpc.id.x, gpc.id.y, seed + 7121u);
            if (gh > g_thresh) {
                let jx = (hash2(gpc.id.x, gpc.id.y, seed + 7147u) - 0.5) * 4.0;
                let jy = (hash2(gpc.id.x, gpc.id.y, seed + 7159u) - 0.5) * 4.0;
                let gp = vec3<f32>(gpc.duv.x - jx, base_sdf, gpc.duv.y - jy);
                let g_sz = clamp((gh - g_thresh) / max(1.0 - g_thresh, 0.05), 0.0, 1.0);
                let g_h = (2.8 + g_sz * 4.8) * w_serac;
                let g_ang = gh * 6.2831853;
                let gd = vec2<f32>(cos(g_ang), sin(g_ang));
                let g_tip = vec3<f32>(gd.x * g_h * 0.28, g_h, gd.y * g_h * 0.28);
                let g_rad = (1.10 + g_sz * 0.72) * w_serac;
                // Sharp planar crystalline cleavage faces
                let facet = (abs(gp.x * gd.y - gp.z * gd.x) * 0.42 + abs(gp.x * gd.x + gp.z * gd.y) * 0.14) * w_serac;
                let d_main = (sd_taper_capsule(gp, vec3<f32>(0.0, -0.45, 0.0), g_tip, g_rad, g_rad * 0.18) + facet) * 0.68;
                // Secondary leaning ice shard
                let s_tip = vec3<f32>(-gd.y * g_h * 0.24, g_h * 0.66, gd.x * g_h * 0.24);
                let d_sub = (sd_taper_capsule(gp, vec3<f32>(-gd.y * 0.55 * w_serac, -0.40, gd.x * 0.55 * w_serac), s_tip, g_rad * 0.62, g_rad * 0.14) + facet * 0.6) * 0.70;
                let d_serac = min(d_main, d_sub);
                if (d_serac < d) {
                    d = d_serac;
                    prop_id = 28.0; // Translucent blue glacial ice serac
                    prop_var = g_sz;
                }
            }
        }
    }

    // Keep standard terrestrial trees, nurse logs, boulders, and grass above the surf zone (ocean_lvl + 1.8 m)
    if (wetness > 0.5 && sea_alt < 1.8) {
        return vec3<f32>(d, prop_id, prop_var);
    }

    // --- Layer 12: Nyquist-Gated Multi-Species Hierarchical Trees ---
    // Tier 1 Coarse (s >= 0.75 m): fast volume-preserving canopy envelope (no thin branches or porous carving).
    // Tier 2 Meso (0.18 <= s < 0.75 m): trunk + primary limbs + multi-lobe silhouette emerge inside parent envelope.
    // Tier 3 Fine (s < 0.18 m): secondary twigs, porous leaf-cluster carving, and bark furrows activate cleanly.
    let w_tree_macro = nyquist_weight(7.2, voxel_spacing);
    let cactus_world = (arch == 1u || body.biome_params.z > 0.52) && body.ocean_params.w < 0.35;
    if (w_tree_macro > 0.005 && (flora_local > 0.10 || cactus_world) && base_sdf < 11.0 && base_sdf > -0.45) {
        let pc = prop_cell_2d_ge1(cam_uv, frac_uv, 4u, 16.0, 0.0625);
        let edge_fade = smoothstep(7.9, 5.7, max(abs(pc.duv.x), abs(pc.duv.y)));
        if (edge_fade > 0.001) {
            let h = hash2(pc.id.x, pc.id.y, seed + 1777u);
            let is_cactus_zone = cactus_world && flora_local < 0.18;
            let eff_dens = select(clamp(0.58 * flora_local, 0.0, 0.76), 0.24, is_cactus_zone);
            let thresh = 1.0 - eff_dens;
            if (h > thresh) {
                let jx = (hash2(pc.id.x, pc.id.y, seed + 1789u) - 0.5) * 3.8;
                let jy = (hash2(pc.id.x, pc.id.y, seed + 1801u) - 0.5) * 3.8;
                let off = pc.duv - vec2<f32>(jx, jy);
                let size_v = clamp((h - thresh) / max(1.0 - thresh, 0.01), 0.0, 1.0);
                let tp = vec3<f32>(off.x, base_sdf, off.y);

                if (is_cactus_zone) {
                    // --- Species D: Ribbed Desert Columnar Saguaro Cactus ---
                    let c_r_full = 0.20 + size_v * 0.08;
                    let w_cac = nyquist_weight(c_r_full * 2.4, voxel_spacing);
                    if (w_cac > 0.005) {
                        let s_w = w_cac * edge_fade;
                        let c_h = (2.8 + size_v * 2.4) * w_cac;
                        let c_r = c_r_full * w_cac;
                        let w_rib = nyquist_weight(0.10, voxel_spacing);
                        let ang_c = atan2(off.y, off.x);
                        let rib = 0.022 * c_r * cos(ang_c * 10.0 + h * 6.0) * w_rib;
                        var d_cac = (sd_taper_capsule(tp, vec3<f32>(0.0, -0.15, 0.0), vec3<f32>(0.0, c_h, 0.0), c_r * 1.05, c_r * 0.88) + rib) * 0.85;
                        let w_arm = nyquist_weight(c_r_full * 1.35, voxel_spacing);
                        if (w_arm > 0.01) {
                            let arm_ang = h * 6.2831853;
                            for (var ai: u32 = 0u; ai < 2u; ai = ai + 1u) {
                                let fa = f32(ai);
                                if (ai == 1u && size_v < 0.40) { break; }
                                let aa = arm_ang + fa * 2.75;
                                let ad = vec2<f32>(cos(aa), sin(aa));
                                let a_y = c_h * (0.42 + 0.16 * fa);
                                let elbow = vec3<f32>(ad.x * 0.65 * w_arm, a_y + 0.15 * w_arm, ad.y * 0.65 * w_arm);
                                let tip = elbow + vec3<f32>(0.0, (0.95 + 0.55 * size_v) * w_arm, 0.0);
                                let da1 = sd_taper_capsule(tp, vec3<f32>(0.0, a_y, 0.0), elbow, c_r * 0.68 * w_arm, c_r * 0.64 * w_arm);
                                let da2 = sd_taper_capsule(tp, elbow, tip, c_r * 0.64 * w_arm, c_r * 0.58 * w_arm);
                                d_cac = smin_poly(d_cac, min(da1, da2) * 0.85, 0.09 * w_cac);
                            }
                        }
                        let dc_bl = mix(d, smin_poly(d, d_cac, 0.12 * w_cac), s_w);
                        if (dc_bl < d) {
                            d = dc_bl;
                            if (d_cac <= base_sdf + 0.05) {
                                prop_id = 16.0;
                                prop_var = size_v;
                            }
                        }
                    }
                } else {
                    // Hierarchical species inheritance from climate + 256m grove cluster + per-tree stochastic roll:
                    // Cool/high altitude -> Conifer spruce; Warm/dry -> Flat-Top Acacia; Temperate/moist -> Broadleaf Oak
                    let tree_roll = hash2(pc.id.x, pc.id.y, seed + 1847u);
                    let conifer_bias = smoothstep(0.18, 0.52, alt_frac + lat * 0.45) + 0.42 * species_n;
                    let acacia_bias = smoothstep(0.32, 0.68, body.biome_params.z + (1.0 - grove_cluster) * 0.45) - 0.35 * species_n;
                    var species_mode: u32 = 0u; // 0 = Broadleaf Oak, 1 = Boreal Conifer, 2 = Savanna Acacia
                    if (conifer_bias + (tree_roll - 0.5) * 0.48 > 0.36) {
                        species_mode = 1u;
                    } else if (acacia_bias + (tree_roll - 0.5) * 0.45 > 0.42) {
                        species_mode = 2u;
                    }

                    // Per-tree Nyquist scale weights (volume-preserving coarse -> meso -> fine)
                    let crown_diam = 4.6 + size_v * 2.6;
                    let w_tree = nyquist_weight(crown_diam, voxel_spacing);
                    if (w_tree > 0.005) {
                        let s_w = w_tree * edge_fade;
                        let lean_x = (hash2(pc.id.x, pc.id.y, seed + 1811u) - 0.5) * 0.52 * w_tree;
                        let lean_z = (hash2(pc.id.x, pc.id.y, seed + 1823u) - 0.5) * 0.52 * w_tree;
                        let ang_xz = atan2(off.y, off.x);
                        let w_carve = nyquist_weight(0.95, voxel_spacing);
                        let w_bark = nyquist_weight(0.18, voxel_spacing);

                        if (species_mode == 1u) {
                            // --- Species B: Boreal Conifer / Blue Spruce ---
                            let spire_h = (5.8 + size_v * 3.4) * w_tree;
                            let r_base = (1.55 + size_v * 0.85) * w_tree;
                            let trunk_r = (0.21 + size_v * 0.12) * w_tree;
                            // Tier 1 Coarse Volume-Preserving Spire Envelope (fast single SDF, zero loops)
                            let spire_mid = vec3<f32>(lean_x * 0.25, spire_h * 0.52, lean_z * 0.25);
                            let eq = tp - spire_mid;
                            let h_t = clamp((tp.y - spire_h * 0.16) / max(spire_h * 0.84, 0.25), 0.0, 1.0);
                            let env_r = max(0.14, r_base * (1.0 - h_t * 0.86));
                            let d_env = max(length(eq.xz) - env_r, abs(eq.y) - spire_h * 0.46) * 0.78;

                            let w_meso = nyquist_weight(r_base * 0.85, voxel_spacing);
                            if (w_meso <= 0.005) {
                                // Pure Tier 1 Coarse Brick: fast solid conifer silhouette with needle material
                                let dc_env = mix(d, smin_poly(d, d_env, 0.22 * w_tree), s_w);
                                if (dc_env < d) {
                                    d = dc_env;
                                    if (d_env <= base_sdf + 0.08) {
                                        prop_id = 13.0;
                                        prop_var = size_v;
                                    }
                                }
                            } else {
                                let w_trunk = nyquist_weight(trunk_r * 2.2, voxel_spacing);
                                let flare = (1.0 - smoothstep(0.0, 0.80, base_sdf)) * trunk_r * 0.55;
                                let bark_f = 0.028 * trunk_r * sin(ang_xz * 8.0 + base_sdf * 2.2) * w_bark;
                                let spire_top = vec3<f32>(lean_x * 0.35, spire_h * 0.96, lean_z * 0.35);
                                let d_trunk_raw = (sd_taper_capsule(tp, vec3<f32>(0.0, -0.18, 0.0), spire_top, trunk_r + flare, max(trunk_r * 0.24, 0.06 * w_tree)) + bark_f) * 0.80;
                                let d_trunk = select(1e9, d_trunk_raw, w_trunk > 0.01);

                                var d_boughs: f32 = 1e9;
                                if (base_sdf > spire_h * 0.14) {
                                    for (var tier: u32 = 0u; tier < 5u; tier = tier + 1u) {
                                        let ft = f32(tier) * 0.25;
                                        let ty = spire_h * (0.26 + ft * 0.64);
                                        let tr = r_base * (1.0 - ft * 0.66);
                                        let tc = vec3<f32>(lean_x * 0.35 * (0.26 + ft * 0.64), ty, lean_z * 0.35 * (0.26 + ft * 0.64));
                                        let q = tp - tc;
                                        let r_hz = length(q.xz);
                                        let droop = -0.24 * (r_hz * r_hz) / max(tr, 0.25);
                                        let bough_lobe = 0.16 * tr * cos(ang_xz * (7.0 + f32(tier & 1u)) + f32(tier) * 1.15 + h * 11.0);
                                        let cone_r = clamp((1.0 - clamp((q.y - droop) / max(tr * 0.88, 0.25), -0.35, 1.0)) * tr, 0.10, tr * 1.15);
                                        let bough_r = max(cone_r + bough_lobe, 0.14 * tr);
                                        let needle_carve = select(0.0, leaf_cluster_carve(q * 1.15, h + ft * 3.1) * (0.16 * tr * (1.0 - ft * 0.55)) * w_carve, w_carve > 0.01);
                                        let dy_band = abs(q.y - droop - tr * 0.18) - tr * 0.52;
                                        let d_tier = (max(r_hz - bough_r, dy_band) + needle_carve) * 0.65;
                                        d_boughs = min(d_boughs, d_tier);
                                    }
                                }
                                // Volume-preserving crossfade from coarse spire envelope to detailed tiered boughs
                                d_boughs = mix(d_env, d_boughs, w_meso);

                                let dt_b = mix(d, smin_poly(d, d_trunk, 0.16 * w_tree), s_w * w_trunk);
                                if (dt_b < d) {
                                    d = dt_b;
                                    if (d_trunk <= base_sdf + 0.05 && d_trunk <= d_boughs) {
                                        prop_id = 12.0;
                                        prop_var = size_v;
                                    }
                                }
                                let dc_b = mix(d, smin_poly(d, d_boughs, 0.14 * w_tree), s_w);
                                if (dc_b < d) {
                                    d = dc_b;
                                    if (d_boughs <= base_sdf + 0.05 && d_boughs < d_trunk) {
                                        prop_id = 13.0;
                                        prop_var = size_v;
                                    }
                                }
                            }
                        } else if (species_mode == 2u) {
                            // --- Species C: Savanna Flat-Top Acacia ---
                            let trunk_h = (3.4 + size_v * 1.8) * w_tree;
                            let trunk_r = (0.24 + size_v * 0.11) * w_tree;
                            let u_rad = (2.15 + size_v * 1.15) * w_tree;
                            let trunk_top = vec3<f32>(lean_x * 0.45, trunk_h, lean_z * 0.45);
                            let u_center = trunk_top + vec3<f32>(0.0, 0.95 * w_tree, 0.0);
                            let uq = tp - u_center;
                            // Tier 1 Coarse Volume-Preserving Umbrella Envelope
                            let d_env = (length(vec3<f32>(uq.x, uq.y * 2.45, uq.z)) - u_rad * 1.15) * 0.78;

                            let w_meso = nyquist_weight(trunk_r * 2.8, voxel_spacing);
                            if (w_meso <= 0.005) {
                                let dc_env = mix(d, smin_poly(d, d_env, 0.22 * w_tree), s_w);
                                if (dc_env < d) {
                                    d = dc_env;
                                    if (d_env <= base_sdf + 0.08) {
                                        prop_id = 15.0;
                                        prop_var = size_v;
                                    }
                                }
                            } else {
                                let mid_bend = vec3<f32>(lean_x * 0.75, trunk_h * 0.48, lean_z * 0.75);
                                let flare = (1.0 - smoothstep(0.0, 0.75, base_sdf)) * trunk_r * 0.48;
                                let d_tr1 = sd_taper_capsule(tp, vec3<f32>(0.0, -0.15, 0.0), mid_bend, trunk_r + flare, trunk_r * 0.74);
                                let d_tr2 = sd_taper_capsule(tp, mid_bend, trunk_top, trunk_r * 0.74, trunk_r * 0.44);
                                var d_wood = smin_poly(d_tr1, d_tr2, 0.12 * w_tree) * 0.80;

                                let carve_u = select(0.0, leaf_cluster_carve(uq * 1.05, h * 3.7) * (0.34 * u_rad) * w_carve, w_carve > 0.01);
                                var d_canopy = (length(vec3<f32>(uq.x, uq.y * 2.75, uq.z)) - u_rad + carve_u) * 0.62;

                                let w_limb = nyquist_weight(trunk_r * 0.80, voxel_spacing);
                                if (w_limb > 0.01 || base_sdf > trunk_h * 0.36) {
                                    let base_ang = h * 6.2831853;
                                    for (var bi: u32 = 0u; bi < 4u; bi = bi + 1u) {
                                        let fb = f32(bi);
                                        let ang = base_ang + fb * 1.58 + 0.25 * sin(fb * 2.9 + h * 6.0);
                                        let d_xz = vec2<f32>(cos(ang), sin(ang));
                                        let b_len = u_rad * (0.68 + 0.18 * (fb % 2.0));
                                        let a_pt = mix(mid_bend, trunk_top, 0.35 + 0.15 * fb);
                                        let b_tip = a_pt + vec3<f32>(d_xz.x * b_len, 1.05 * w_tree, d_xz.y * b_len);
                                        if (w_limb > 0.01) {
                                            let db = sd_taper_capsule(tp, a_pt, mix(a_pt, b_tip, w_limb), trunk_r * 0.36 * w_limb, trunk_r * 0.12 * w_limb) * 0.80;
                                            d_wood = smin_poly(d_wood, db, 0.08 * w_tree);
                                        }
                                        let pq = tp - (b_tip + vec3<f32>(d_xz.x * 0.25, 0.28 * w_tree, d_xz.y * 0.25));
                                        let pr_rad = u_rad * 0.52;
                                        let pad_carve = select(0.0, leaf_cluster_carve(pq * 1.2, h + fb) * (0.30 * pr_rad) * w_carve, w_carve > 0.01);
                                        let d_pad = (length(vec3<f32>(pq.x, pq.y * 2.9, pq.z)) - pr_rad + pad_carve) * 0.62;
                                        d_canopy = smin_poly(d_canopy, d_pad, 0.18 * w_tree);
                                    }
                                }
                                d_canopy = mix(d_env, d_canopy, w_meso);

                                let dt_b = mix(d, smin_poly(d, d_wood, 0.16 * w_tree), s_w * w_meso);
                                if (dt_b < d) {
                                    d = dt_b;
                                    if (d_wood <= base_sdf + 0.05 && d_wood <= d_canopy) {
                                        prop_id = 14.0;
                                        prop_var = size_v;
                                    }
                                }
                                let dc_b = mix(d, smin_poly(d, d_canopy, 0.16 * w_tree), s_w);
                                if (dc_b < d) {
                                    d = dc_b;
                                    if (d_canopy <= base_sdf + 0.05 && d_canopy < d_wood) {
                                        prop_id = 15.0;
                                        prop_var = size_v;
                                    }
                                }
                            }
                        } else {
                            // --- Species A: Realistic Broadleaf Oak ---
                            let trunk_h = (3.8 + size_v * 2.2) * w_tree;
                            let trunk_r = (0.30 + size_v * 0.17) * w_tree;
                            let crown_r = (1.28 + size_v * 0.72) * w_tree;
                            let trunk_top = vec3<f32>(lean_x * 0.35, trunk_h, lean_z * 0.35);
                            let env_c = trunk_top + vec3<f32>(lean_x * 0.18, crown_r * 0.65, lean_z * 0.18);
                            let eq = tp - env_c;
                            // Tier 1 Coarse Volume-Preserving Broadleaf Canopy Envelope
                            let env_r = crown_r * 1.85;
                            let d_env = (length(vec3<f32>(eq.x, eq.y * 1.28, eq.z)) - env_r) * 0.78;

                            let w_meso = nyquist_weight(trunk_r * 2.4, voxel_spacing);
                            if (w_meso <= 0.005) {
                                // Pure Tier 1 Coarse Brick: single fast volume-preserving canopy dome (no thin branch aliasing!)
                                let dc_env = mix(d, smin_poly(d, d_env, 0.24 * w_tree), s_w);
                                if (dc_env < d) {
                                    d = dc_env;
                                    if (d_env <= base_sdf + 0.08) {
                                        prop_id = 3.0;
                                        prop_var = size_v;
                                    }
                                }
                            } else {
                                let mid_bend = vec3<f32>(lean_x * 0.65, trunk_h * 0.52, lean_z * 0.65);
                                let root_ridge = 0.5 + 0.5 * cos(ang_xz * 4.0 + h * 9.0);
                                let flare = (1.0 - smoothstep(0.0, 1.15, base_sdf)) * trunk_r * (0.38 + 0.42 * root_ridge);
                                let bark_groove = 0.036 * trunk_r * (sin(ang_xz * 9.0 + base_sdf * 1.9) + 0.45 * sin(ang_xz * 17.0 - base_sdf * 3.1)) * w_bark;
                                let d_tr1 = sd_taper_capsule(tp, vec3<f32>(0.0, -0.20, 0.0), mid_bend, trunk_r + flare, trunk_r * 0.72);
                                let d_tr2 = sd_taper_capsule(tp, mid_bend, trunk_top, trunk_r * 0.72, trunk_r * 0.42);
                                let d_trunk = (smin_poly(d_tr1, d_tr2, 0.14 * w_tree) + bark_groove) * 0.78;

                                var d_branch: f32 = 1e9;
                                let crown_c = trunk_top + vec3<f32>(lean_x * 0.25, crown_r * 0.92, lean_z * 0.25);
                                let c_rel = tp - crown_c;
                                let c_carve = select(0.0, leaf_cluster_carve(c_rel, h) * (0.36 * crown_r) * w_carve, w_carve > 0.01);
                                var d_canopy = (length(vec3<f32>(c_rel.x, c_rel.y * 1.32, c_rel.z)) - crown_r + c_carve) * 0.62;

                                // Strict Nyquist gates: primary limbs appear at Tier 2 Meso; secondary twigs at Tier 3 Fine
                                let w_limb = nyquist_weight(trunk_r * 0.85, voxel_spacing);
                                let w_fork = nyquist_weight(trunk_r * 0.42, voxel_spacing);
                                if (w_limb > 0.01 || base_sdf > trunk_h * 0.34) {
                                    let base_ang = h * 6.2831853;
                                    for (var bi: u32 = 0u; bi < 5u; bi = bi + 1u) {
                                        let fb = f32(bi);
                                        let frac_h = 0.42 + 0.11 * fb;
                                        let ang = base_ang + fb * 1.28 + 0.28 * sin(fb * 3.7 + h * 8.0);
                                        let dir_xz = vec2<f32>(cos(ang), sin(ang));
                                        let b_len = (1.55 + 0.85 * size_v) * (1.02 - 0.08 * fb) * w_tree;
                                        let b_rise = b_len * (0.42 + 0.18 * (fb % 2.0));
                                        let a_pt = mix(mid_bend, trunk_top, clamp((frac_h - 0.40) * 1.65, 0.0, 1.0));
                                        let elbow = a_pt + vec3<f32>(dir_xz.x * b_len * 0.52, b_rise * 0.38, dir_xz.y * b_len * 0.52);
                                        let b_tip = a_pt + vec3<f32>(dir_xz.x * b_len, b_rise, dir_xz.y * b_len);

                                        if (w_limb > 0.01) {
                                            let el_s = mix(a_pt, elbow, w_limb);
                                            let tip_s = mix(a_pt, b_tip, w_limb);
                                            let db1 = sd_taper_capsule(tp, a_pt, el_s, trunk_r * 0.42 * w_limb, trunk_r * 0.24 * w_limb);
                                            let db2 = sd_taper_capsule(tp, el_s, tip_s, trunk_r * 0.24 * w_limb, trunk_r * 0.10 * w_limb);
                                            d_branch = min(d_branch, min(db1, db2) * 0.78);

                                            if (w_fork > 0.01) {
                                                let fork_ang = ang + select(-0.72, 0.72, (bi & 1u) == 0u);
                                                let fork_tip = el_s + vec3<f32>(cos(fork_ang) * b_len * 0.48, b_rise * 0.62, sin(fork_ang) * b_len * 0.48) * w_fork;
                                                let d_fork = sd_taper_capsule(tp, el_s, fork_tip, trunk_r * 0.20 * w_fork, trunk_r * 0.06 * w_fork) * 0.78;
                                                d_branch = min(d_branch, d_fork);
                                            }
                                        }

                                        let sub_r = (0.88 + 0.46 * size_v) * (0.84 + 0.18 * (fb % 2.0)) * w_tree;
                                        let sub_c = b_tip + vec3<f32>(dir_xz.x * 0.22, sub_r * 0.54, dir_xz.y * 0.22);
                                        let sr = tp - sub_c;
                                        let s_carve = select(0.0, leaf_cluster_carve(sr * 1.15, h + fb * 1.7) * (0.38 * sub_r) * w_carve, w_carve > 0.01);
                                        let d_sub = (length(vec3<f32>(sr.x, sr.y * 1.38, sr.z)) - sub_r + s_carve) * 0.62;
                                        d_canopy = smin_poly(d_canopy, d_sub, 0.22 * w_tree);
                                    }
                                }
                                d_canopy = mix(d_env, d_canopy, w_meso);

                                let d_wood = smin_poly(d_trunk, d_branch, 0.09 * w_tree);
                                let dt_b = mix(d, smin_poly(d, d_wood, 0.18 * w_tree), s_w * w_meso);
                                if (dt_b < d) {
                                    d = dt_b;
                                    if (d_wood <= base_sdf + 0.045 && d_wood <= d_canopy) {
                                        prop_id = select(1.0, 2.0, d_branch < d_trunk);
                                        prop_var = size_v;
                                    }
                                }
                                let dc_b = mix(d, smin_poly(d, d_canopy, 0.18 * w_tree), s_w);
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
                }
            }
        }
    }

    // --- Layer 12c: Fallen Mossy Nurse Logs (Nyquist-gated at Tier 2 Meso) ---
    let w_log = nyquist_weight(0.55, voxel_spacing);
    if (w_log > 0.01 && flora_local > 0.34 && base_sdf < 0.95 && base_sdf > -0.35) {
        let lpc = prop_cell_2d_ge1(cam_uv, frac_uv, 3u, 8.0, 0.125);
        let l_edge = smoothstep(3.9, 2.7, max(abs(lpc.duv.x), abs(lpc.duv.y)));
        if (l_edge > 0.001) {
            let lh = hash2(lpc.id.x, lpc.id.y, seed + 2293u);
            if (lh > 0.80) {
                let l_ang = lh * 6.2831853;
                let ld = vec2<f32>(cos(l_ang), sin(l_ang));
                let l_len = (1.35 + (lh - 0.80) * 5.2) * w_log;
                let l_rad = (0.16 + (lh - 0.80) * 0.45) * w_log;
                let lp = vec3<f32>(lpc.duv.x, base_sdf - l_rad * 0.42, lpc.duv.y);
                let la = vec3<f32>(-ld.x * l_len, 0.0, -ld.y * l_len);
                let lb = vec3<f32>(ld.x * l_len, 0.04 * w_log, ld.y * l_len);
                let w_log_bark = nyquist_weight(0.16, voxel_spacing);
                let d_log = (sd_taper_capsule(lp, la, lb, l_rad, l_rad * 0.72)
                    + 0.018 * sin(lp.x * 11.0 + lp.z * 9.0 + lh * 17.0) * w_log_bark) * 0.82;
                let d_bl = mix(d, smin_poly(d, d_log, 0.08 * w_log), w_log * l_edge);
                if (d_bl < d) {
                    d = d_bl;
                    if (d_log <= base_sdf + 0.04) {
                        prop_id = 17.0;
                        prop_var = (lh - 0.80) * 5.0;
                    }
                }
            }
        }
    }

    // --- Compact 7-Tier Nyquist-Gated 3D Angular Rock Talus, Porous Fern/Shrubs & Micro Forest Litter ---
    let cam_cell3 = body.cam_cell_1m.xyz;
    let frac_p3 = body.cam_frac_1m.xyz + p;
    // Feature diameter per tier (nyquist_weight guarantees >= 1.35 voxels before materializing)
    let feat_w_arr = array<f32, 7>(1.70, 1.65, 0.16, 0.09, 0.030, 0.011, 0.0052);
    let max_h_arr  = array<f32, 7>(1.5, 1.5, 0.18, 0.10, 0.038, 0.016, 0.008);
    let cells      = array<f32, 7>(4.0, 4.0, 0.5, 0.25, 0.0625, 0.03125, 0.015625);
    let inv_cells  = array<f32, 7>(0.25, 0.25, 2.0, 4.0, 16.0, 32.0, 64.0);
    let inv_ints   = array<i32, 7>(0i, 0i, 2i, 4i, 16i, 32i, 64i);
    let seed_offs  = array<u32, 7>(2111u, 2477u, 2903u, 3319u, 3709u, 4127u, 4993u);
    let r_mins     = array<f32, 7>(0.36, 0.42, 0.040, 0.022, 0.007, 0.0028, 0.0014);
    let r_spans    = array<f32, 7>(0.68, 0.56, 0.058, 0.030, 0.011, 0.0036, 0.0018);
    let pid_arr    = array<f32, 7>(4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 11.0);

    for (var ti: u32 = 0u; ti < 7u; ti = ti + 1u) {
        let w_t = nyquist_weight(feat_w_arr[ti], voxel_spacing);
        if (w_t <= 0.005 || base_sdf > max_h_arr[ti] || base_sdf < -max_h_arr[ti] * 0.5) {
            continue;
        }
        if ((ti == 1u || ti == 3u) && flora_local <= 0.05) {
            continue;
        }
        if (ti == 5u && flora_local <= 0.05 && body.biome_params.x <= 0.2) {
            continue;
        }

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
        if (ti == 0u) { thresh = 0.90 - 0.48 * rock_factor; }
        else if (ti == 1u) { thresh = 1.0 - clamp(0.46 * flora_local, 0.0, 0.70); }
        else if (ti == 2u) { thresh = 0.87 - 0.54 * rock_factor; }
        else if (ti == 3u) { thresh = 1.0 - clamp(0.46 * flora_local, 0.0, 0.66); }
        else if (ti == 4u) { thresh = 0.85 - 0.48 * stone_cluster; }
        else if (ti == 5u) { thresh = 0.87 - 0.26 * grove_cluster; }
        else if (ti == 6u) { thresh = 0.82 - 0.48 * stone_cluster; }

        if (h <= thresh) {
            continue;
        }

        let v = clamp((h - thresh) / max(1.0 - thresh, 0.01), 0.0, 1.0);
        let r = (r_mins[ti] + v * r_spans[ti]) * w_t;
        let surf_gate = smoothstep(r * 1.15, r * 0.20, base_sdf) * edge_fade;
        if (surf_gate <= 0.001) {
            continue;
        }

        let max_jit = max(0.0, cell * 0.36 - r) * 2.0;
        let jx = (hash3(pc.id.x, pc.id.y, pc.id.z, s_off + 17u) - 0.5) * max_jit;
        let jy = (hash3(pc.id.x, pc.id.y, pc.id.z, s_off + 31u) - 0.5) * max_jit;
        let jz = (hash3(pc.id.x, pc.id.y, pc.id.z, s_off + 43u) - 0.5) * max_jit;
        let off = pc.dp - vec3<f32>(jx, jy, jz);

        let ex = 0.85 + 0.55 * hash3(pc.id.x, pc.id.y, pc.id.z, s_off + 53u);
        let ey = 0.90 + 0.55 * hash3(pc.id.x, pc.id.y, pc.id.z, s_off + 71u);
        let scaled = vec3<f32>(off.x * ex, off.y * ey, off.z);
        var d_obj: f32;
        if (ti == 1u) {
            // Understory Fern Rosette / Porous Shrub (Nyquist-gated frond carving)
            let w_fcarve = nyquist_weight(0.32, voxel_spacing);
            let f_carve = select(0.0, leaf_cluster_carve(off * (1.8 / max(r, 0.15)), h * 4.3) * (0.36 * r) * w_fcarve, w_fcarve > 0.01);
            d_obj = (length(vec3<f32>(scaled.x, scaled.y * 1.35, scaled.z)) - r + f_carve) * 0.65;
        } else if (ti == 0u || ti == 2u) {
            // Sharp cleaved angular rock faceting (Nyquist-gated fracture planes)
            let w_facet = nyquist_weight(r * 0.95, voxel_spacing);
            var angular: f32 = 0.0;
            if (w_facet > 0.01) {
                let f_sc = 2.6 / max(r, 0.04);
                let p1 = abs(sin(off.x * f_sc + off.z * f_sc * 0.7 + h * 11.0));
                let p2 = abs(cos(off.y * f_sc * 1.3 - off.x * f_sc * 0.8 + h * 23.0));
                let p3 = abs(sin((off.z - off.y) * f_sc * 1.7 + h * 37.0));
                angular = (p1 * 0.45 + p2 * 0.35 + p3 * 0.20 - 0.48) * (0.34 * r) * w_facet;
            }
            d_obj = (length(scaled) - r + angular) * 0.74;
        } else {
            d_obj = (length(scaled) - r) * 0.82;
        }

        let d_bl = mix(d, smin_poly(d, d_obj, r * 0.18), surf_gate);
        if (d_bl < d) {
            d = d_bl;
            if (d_obj <= base_sdf + r * 0.05) {
                prop_id = pid_arr[ti];
                prop_var = v;
            }
        }
    }

    // --- Layer 18b: Wild Forest Mushrooms / Fungi (Nyquist-gated at Tier 4 Ant scale) ---
    let w_mush = nyquist_weight(0.08, voxel_spacing);
    if (w_mush > 0.01 && flora_local > 0.30 && base_sdf < 0.12 && base_sdf > -0.04) {
        let mpc = prop_cell_2d_lt1(cam_uv, frac_uv, 2i, 0.5, 2.0);
        let m_edge = smoothstep(0.24, 0.17, max(abs(mpc.duv.x), abs(mpc.duv.y)));
        if (m_edge > 0.001) {
            let mh = hash2(mpc.id.x, mpc.id.y, seed + 3917u);
            if (mh > 0.74) {
                let mjx = (hash2(mpc.id.x, mpc.id.y, seed + 3929u) - 0.5) * 0.20;
                let mjy = (hash2(mpc.id.x, mpc.id.y, seed + 3943u) - 0.5) * 0.20;
                let moff = mpc.duv - vec2<f32>(mjx, mjy);
                let mv = (mh - 0.74) / 0.26;
                let stem_h = (0.032 + mv * 0.036) * w_mush;
                let cap_r = (0.022 + mv * 0.028) * w_mush;
                let mp = vec3<f32>(moff.x, base_sdf, moff.y);
                let d_stem = sd_taper_capsule(mp, vec3<f32>(0.0, -0.005, 0.0), vec3<f32>(0.0, stem_h, 0.0), cap_r * 0.26, cap_r * 0.20);
                let cp = mp - vec3<f32>(0.0, stem_h, 0.0);
                let d_cap = max(length(vec3<f32>(cp.x, cp.y * 1.9, cp.z)) - cap_r, -cp.y - cap_r * 0.12);
                let d_mush = min(d_stem, d_cap) * 0.85;
                let d_bl = mix(d, min(d, d_mush), w_mush * m_edge);
                if (d_bl < d) {
                    d = d_bl;
                    if (d_mush <= base_sdf + 0.004) {
                        prop_id = 18.0;
                        prop_var = mv;
                    }
                }
            }
        }
    }

    // --- Layer 19: Brick-Baked Continuous Organic Meadow Turf Relief (Nyquist-gated) ---
    let w_grass = nyquist_weight(0.045, voxel_spacing);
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

/// Rich hierarchical semantic material ID classifier (0..51) evaluated on surface-adjacent brick texels during GPU baking.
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
    let arch = body.meta_u32.w;
    let volcanism = body.peak_pad.w;
    let seed = body.meta_u32.x;
    let use_split = body.ridge_dist.w < 1.5e9;

    // 0. Gas Giant Swirling Cloud Zones, Storm Belts, Great Red Vortex & Polar Haze (IDs 23, 28, 29, 24, 49, 50)
    if (arch == 5u) {
        let dir = normalize(p - body.rel_pos_radius.xyz);
        let lat_g = abs(dir.y);
        let n_warp1 = value_noise_split(vec3<i32>(0), dir * 4.2, seed + 17u);
        let n_warp2 = value_noise_split(vec3<i32>(0), dir * 11.5, seed + 73u);
        // Great Anticyclonic Storm Eye in tropical belt
        if (lat_g > 0.14 && lat_g < 0.44 && (n_warp1 * 0.62 + n_warp2 * 0.38) > 0.60) {
            return 49u;
        }
        // Deep polar slate/indigo haze cap
        if (lat_g > 0.78 + n_warp1 * 0.06) {
            return 50u;
        }
        let band_coord = dir.y * 13.5 + n_warp1 * 1.55 + n_warp2 * 0.38;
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

    // 1. Ocean / Breaking Surf Foam / Coral Reef / Coastal Lagoon / Frozen Pack Ice
    if (is_ocean) {
        let sea_ice_mask = smoothstep(1.0 - ice_frac * 0.85, 1.0 - ice_frac * 0.45, lat);
        if (wetness < 0.5 || sea_ice_mask > 0.52) {
            return 25u;
        }
        let depth = max(0.0, ocean_lvl - terrain_elev);
        if (depth < max_h * 0.005) {
            return 38u; // Shoreline surf foam
        }
        if (depth < max_h * 0.024 && lat < 0.45) {
            return 39u; // Warm shallow coral reef limestone shelf
        }
        if (depth < max_h * 0.065) {
            return 2u;  // Turquoise coastal lagoon
        }
        return 1u;      // Deep ocean
    }

    // 2. Surface Props (prop_id 1..11 -> mat 12..22; 12..18 -> mat 30..36; 19..30 -> mat 52..63)
    if (prop_id > 0.5) {
        let pid_u = u32(clamp(floor(prop_id + 0.5), 1.0, 94.0));
        if (pid_u <= 11u) {
            if (pid_u == 11u && arch == 4u) {
                return 17u;
            }
            return 11u + pid_u;
        }
        if (pid_u <= 18u) {
            return 18u + pid_u;
        }
        // Extended prop IDs 19..30 -> Material IDs 52..63
        return 33u + pid_u; // 19 -> 52, 20 -> 53, 21 -> 54
    }

    let alt_rel = (terrain_elev - ocean_lvl) / max_h;

    // 3. Wet Tidal Beach Sand / Estuarine Mud (directly along liquid shorelines, overriding flat dark basin)
    if (wetness > 0.5 && ocean_frac > 0.05 && terrain_elev >= ocean_lvl - 0.5 && terrain_elev < ocean_lvl + 8.5) {
        return 37u;
    }

    // 4. Dry Ocean Basin / Volcanic Calderas, Magma & Basalt / Lunar Dark Maria
    if (terrain_elev < ocean_lvl + max_h * 0.008) {
        if (arch == 4u) {
            if (volcanism > 0.45 && use_split) {
                let n_mag = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, 7u, 1.0 / 128.0, seed + 977u);
                if (abs(n_mag) < 0.14 && terrain_elev < ocean_lvl - max_h * 0.012) {
                    return 22u; // Active molten magma fissure
                }
                return 45u; // Cooled ropy pahoehoe basalt
            }
            return 47u; // Authentic dark lunar mare basalt
        }
        return 4u;
    }

    // 5. Glacial Deep Blue Crevasses on Glacial Worlds
    if (arch == 3u && use_split && voxel_spacing < 200.0) {
        let n_crev = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, 8u, 1.0 / 256.0, seed + 679u);
        if (abs(n_crev) < 0.055) {
            return 43u; // Translucent deep-blue glacial crevasse ice
        }
    }

    // 6. Inland Lake / Dry Salt Playa
    if (voxel_spacing < 25000.0 && use_split) {
        let n_lake = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, 14u, 1.0 / 16384.0, seed + 388u);
        if (n_lake < -0.58 && alt_rel < 0.35) {
            return 11u;
        }
    }

    // 7. World-Specialized Geological Provinces (RockyVolcanic, Lunar, AridDesert)
    var geol_n: f32 = 0.0;
    if (use_split) {
        geol_n = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, 12u, 1.0 / 4096.0, seed + 1511u);
    }

    if (arch == 4u) {
        if (volcanism > 0.45) {
            // Active volcanic world: sulfur fumaroles, ropy basalt plains, red-brown ash ridges, magma rifts
            if (use_split) {
                let n_sulf = value_noise_pow2_ge1(body.cam_cell_1m.xyz, body.cam_frac_1m.xyz + p, 8u, 1.0 / 256.0, seed + 1609u);
                if (n_sulf > 0.54 && alt_rel < 0.42) {
                    return 46u; // Volcanic sulfur & silica crust
                }
                if (abs(n_sulf) < 0.05 && alt_rel < 0.14) {
                    return 22u; // Glowing lava fissure
                }
            }
            if (alt_rel < 0.16 && geol_n < 0.15) {
                return 45u; // Cooled basalt lava field
            }
            if (alt_rel > 0.56) {
                return 10u;
            }
            return select(0u, 9u, alt_rel > 0.28 || geol_n > 0.25);
        } else {
            // Airless cratered lunar world: dark maria basins, bright impact ejecta rims, gray highland regolith
            if (alt_rel < 0.12 && geol_n < 0.08) {
                return 47u; // Dark lunar mare basalt
            }
            if (alt_rel > 0.34 || geol_n > 0.40) {
                return 48u; // Bright highland & impact ejecta regolith
            }
            return 0u;
        }
    }

    // 8. Nested Climate Biome Selection
    let beach_mask = (1.0 - smoothstep(0.0, 0.018, alt_rel)) * clamp(ocean_frac * 2.0 + dune_frac, 0.0, 1.0);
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
    let w_tundra = veg_avail * smoothstep(0.04, 0.28, 1.0 - temp_l2) * (1.0 - smoothstep(0.36, 0.62, temp_l2));
    let w_arid = clamp((1.0 - moist_l2) * (0.35 + 0.65 * temp_l2) * (0.25 + 0.90 * dune_frac) + beach_mask * 0.90, 0.0, 1.0) * (1.0 - w_glacier);

    let wm = w_meadow * w_meadow * 3.0;
    let wf = w_forest * w_forest * 3.4;
    let ws = w_savanna * w_savanna * 2.4;
    let wt = w_tundra * w_tundra * 2.8;
    let wa = w_arid * w_arid * 2.0;
    let wr = w_alpine * w_alpine * 2.2;
    let wg = w_glacier * w_glacier * 3.6;

    var best_w: f32 = 0.04;
    var best_id: u32 = 0u;
    if (wg > best_w) { best_w = wg; best_id = 3u; }
    if (wr > best_w) {
        best_w = wr;
        if (arch == 1u) {
            // Arid canyon mesas: stratified red sandstone & ochre badland shale
            best_id = select(41u, 40u, geol_n > -0.15 || alt_rel > 0.38);
        } else if (alt_rel > 0.68) {
            best_id = 10u;
        } else if (rock_cl_l4 > 0.91 && alt_rel > 0.25) {
            best_id = 27u;
        } else if (moist_l2 > 0.56 && alt_rel < 0.48) {
            best_id = 51u; // Damp mossy cliff slate
        } else {
            best_id = 9u;
        }
    }
    if (wa > best_w) {
        best_w = wa;
        if (arch == 1u) {
            // Diverse desert geological provinces: red sandstone mesas, ochre badlands, dark desert reg, golden erg dunes
            if (alt_rel > 0.24 && geol_n > 0.12) {
                best_id = 40u; // Red canyon sandstone
            } else if (geol_n < -0.34) {
                best_id = 42u; // Sun-varnished desert pavement
            } else if (geol_n < -0.05 && alt_rel > 0.14) {
                best_id = 41u; // Badland ochre clay/shale
            } else {
                best_id = 5u;  // Golden erg sand dunes
            }
        } else {
            best_id = 5u;
        }
    }
    if (wt > best_w) { best_w = wt; best_id = 44u; }
    if (ws > best_w) { best_w = ws; best_id = 8u; }
    if (wm > best_w) { best_w = wm; best_id = 6u; }
    if (wf > best_w) { best_id = 7u; }

    // Fine meadow wildflower / clover flecks baked only into close ant-scale bricks where voxels are tiny
    if (best_id == 6u && voxel_spacing < 0.025 && use_split) {
        let p_loc = body.cam_frac_1m.xyz + p;
        let fl_n = value_noise_pow2_lt1(body.cam_cell_1m.xyz, p_loc, 32i, 32.0, seed + 887u);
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

/// Evaluates the exact procedural MaterialPbr palette ID (0..63) at a surface point `p`
/// without any signed-distance band gate (used once per hit pixel in shade & once per brick during bake).
fn evaluate_surface_mat_id(body: BodyGpu, p: vec3<f32>, voxel_spacing: f32) -> u32 {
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

    if (body.meta_u32.w == 5u) {
        return classify_brick_material_id(body, p, 0.0, 0.0, false, voxel_spacing);
    }

    if (abs(d_sphere) >= max_h * 1.05 + 16.0 || max_h <= 0.0) {
        if (max_h > 0.0) {
            let r_up = body_radial_up(body, p);
            let p_surf = body.rel_pos_radius.xyz + r_up * body.rel_pos_radius.w;
            let macro_res = eval_macro_layers_gpu(body, p_surf, voxel_spacing);
            let terrain_elev = clamp(macro_res.x, -max_h, max_h);
            let is_ocean = has_ocean && (terrain_elev <= ocean_lvl + 1e-4);
            return classify_brick_material_id(body, p_surf, terrain_elev, 0.0, is_ocean, voxel_spacing);
        }
        return 0u;
    }

    let d_land = evaluate_single_body_land_only(body, p, d_sphere, sph_delta, voxel_spacing);
    let terrain_elev = d_sphere - d_land;
    let d_terrain = select(d_land, min(d_land, d_sphere - ocean_lvl), has_ocean);
    let pr = evaluate_body_props_ex(body, p, d_sphere, d_terrain, voxel_spacing, true);
    let d = pr.x;
    var prop_id = pr.y;
    var is_ocean = false;
    if (has_ocean) {
        let d_ocean = d_sphere - ocean_lvl;
        if (d_ocean <= d + 1e-4 && terrain_elev <= ocean_lvl + 1e-4 && prop_id < 0.5) {
            is_ocean = true;
            prop_id = 0.0;
        }
    }
    return classify_brick_material_id(body, p, terrain_elev, prop_id, is_ocean, voxel_spacing);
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
    if (hit_voxel >= 8.5 || body.ridge_dist.w >= 1.5e9) {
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
            } else if (pid < 11.5) {
                // 11: Gravel / Tiny Stone
                col = mix(body.ridge_dist.rgb, body.dune_col_pad.rgb, 0.40) * (0.78 + 0.42 * pvar);
                rough = 0.72; spec_s = 0.20;
            } else if (pid < 12.5) {
                // 12: Boreal Conifer Bark
                col = mix(vec3<f32>(0.115, 0.056, 0.034), body.ridge_dist.rgb * 0.32, 0.22) * (0.85 + 0.28 * pvar);
                rough = 0.91; spec_s = 0.07;
            } else if (pid < 13.5) {
                // 13: Boreal Conifer Blue-Spruce Needles
                col = mix(body.flora_col_pad.rgb * vec3<f32>(0.46, 0.74, 0.68), vec3<f32>(0.018, 0.048, 0.036), 0.52) * (0.85 + 0.30 * pvar);
                rough = 0.78; spec_s = 0.12;
            } else if (pid < 14.5) {
                // 14: Savanna Acacia Pale Bark
                col = mix(vec3<f32>(0.22, 0.19, 0.145), body.dune_col_pad.rgb, 0.24) * (0.88 + 0.24 * pvar);
                rough = 0.86; spec_s = 0.09;
            } else if (pid < 15.5) {
                // 15: Savanna Acacia Olive-Sage Canopy
                col = mix(body.flora_col_pad.rgb * vec3<f32>(1.08, 0.96, 0.58), vec3<f32>(0.082, 0.094, 0.038), 0.45) * (0.86 + 0.28 * pvar);
                rough = 0.84; spec_s = 0.08;
            } else if (pid < 16.5) {
                // 16: Desert Columnar Cactus
                col = vec3<f32>(0.068, 0.118, 0.056) * (0.86 + 0.28 * pvar);
                rough = 0.56; spec_s = 0.26;
            } else if (pid < 17.5) {
                // 17: Fallen Mossy Nurse Log
                col = mix(vec3<f32>(0.072, 0.050, 0.032), body.flora_col_pad.rgb * vec3<f32>(0.55, 0.72, 0.42), 0.34) * (0.85 + 0.28 * pvar);
                rough = 0.92; spec_s = 0.06;
            } else {
                // 18: Wild Forest Mushroom
                col = vec3<f32>(0.36, 0.22, 0.12) * (0.82 + 0.34 * pvar);
                rough = 0.54; spec_s = 0.24;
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
