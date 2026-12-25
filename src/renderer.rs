use bytemuck::{Pod, Zeroable};

use crate::clipmap::{CLIPMAP_LEVELS, ClipmapManager, toroidal_mod};
#[cfg(any(target_arch = "wasm32", feature = "native_bench"))]
use crate::clipmap::{
    ClipmapUpdateOutput, DEMAND_BUF_U32S, MAX_ACTIVE_LEVELS, MAX_BRICKS_PER_FRAME,
    MAX_DEMAND_PAGES, MAX_SUB_PAGES, PAGE_SLOTS_PER_LEVEL, SUB_PAGE_SLOTS,
};
use crate::solar_system::{
    SolarSystem, Vec3, evaluate_macro_terrain_and_grad, quat_basis, v3_len, v3_norm, v3_sub,
};
use crate::state::EngineState;

#[cfg(all(
    any(target_arch = "wasm32", feature = "native_bench"),
    feature = "debug_vis"
))]
use crate::debug::{DebugConfigGpu, DebugProbeOutGpu, DebugState};
#[cfg(all(
    any(target_arch = "wasm32", feature = "native_bench"),
    feature = "debug_vis"
))]
use crate::profiler::{GpuPassTimings, now_ms};

pub const MAX_STARS_GPU: usize = 32;
pub const MAX_PLANETS_GPU: usize = 32;
pub const MAX_MOONS_GPU: usize = 32;
pub const MATERIALS_PER_BODY: usize = 128;
pub const TOTAL_MATERIALS_GPU: usize = (MAX_PLANETS_GPU + MAX_MOONS_GPU) * MATERIALS_PER_BODY;

pub const SDF_WGSL: &str = include_str!("shaders/sdf.wgsl");
pub const BAKE_BRICK_WGSL: &str = include_str!("shaders/bake_brick.wgsl");
pub const RAILS_WGSL: &str = include_str!("shaders/rails.wgsl");
pub const RAYMARCH_WGSL: &str = include_str!("shaders/raymarch.wgsl");
pub const RAYMARCH_PRIMARY_SLIM_WGSL: &str = include_str!("shaders/raymarch_primary_slim.wgsl");
pub const SUBPIXEL_WGSL: &str = include_str!("shaders/subpixel.wgsl");
pub const PREPARE_TAIL_WGSL: &str = r#"
const MAX_TAIL_RAYS_LIMIT: u32 = 4194304u;

@group(0) @binding(0) var<storage, read> tail_state: array<u32>;
@group(0) @binding(1) var<storage, read_write> tail_indirect: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn cs_prepare_tail_indirect() {
    let cnt = min(tail_state[0], MAX_TAIL_RAYS_LIMIT);
    tail_indirect[0] = (cnt + 63u) / 64u;
    tail_indirect[1] = 1u;
    tail_indirect[2] = 1u;
    tail_indirect[3] = cnt;
}

@compute @workgroup_size(1, 1, 1)
fn cs_prepare_analytic_tail_indirect() {
    let cnt = min(tail_state[1], MAX_TAIL_RAYS_LIMIT);
    tail_indirect[4] = (cnt + 63u) / 64u;
    tail_indirect[5] = 1u;
    tail_indirect[6] = 1u;
    tail_indirect[7] = cnt;
}
"#;

#[cfg(feature = "debug_vis")]
pub const RAYMARCH_DEBUG_WGSL: &str = include_str!("shaders/raymarch_debug.wgsl");
#[cfg(feature = "debug_vis")]
pub const SUBPIXEL_DEBUG_WGSL: &str = include_str!("shaders/subpixel_debug.wgsl");
#[cfg(not(target_arch = "wasm32"))]
pub const BENCH_VISUAL_WGSL: &str = include_str!("shaders/bench_visual.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct FrameUniformsGpu {
    pub cam_right_tan_half_fov: [f32; 4],
    pub cam_up_aspect: [f32; 4],
    pub cam_fwd_player_scale: [f32; 4],
    pub pixel_angle_res_time: [f32; 4],
    pub counts: [u32; 4],
    pub occupancy: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct StarGpu {
    pub rel_pos_radius: [f32; 4],
    pub color_lum: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct BodyGpu {
    pub rel_pos_radius: [f32; 4],
    pub radial_up_shell: [f32; 4],
    pub cam_cell_1m: [i32; 4],
    pub cam_frac_1m: [f32; 4],
    pub meta_u32: [u32; 4],
    pub basin_rough: [f32; 4],
    pub plain_albedo: [f32; 4],
    pub ridge_dist: [f32; 4],
    pub peak_pad: [f32; 4],
    pub far_tint: [f32; 4],
    pub macro_grad_shell: [f32; 4],
    pub ocean_params: [f32; 4],
    pub biome_params: [f32; 4],
    pub ocean_col_arch: [f32; 4],
    pub flora_col_pad: [f32; 4],
    pub ice_col_pad: [f32; 4],
    pub dune_col_pad: [f32; 4],
    pub atmo_col_dens: [f32; 4],
    pub ring_params: [f32; 4],
    pub ring_axis_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LevelMetaGpu {
    pub rel_origin_voxel: [f32; 4],
    pub origin_mod: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct BrickJobGpu {
    pub rel_min_voxel: [f32; 4],
    pub meta: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SubPageJobGpu {
    pub page_local_sub: [u32; 4],
    pub meta: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ReclaimTaskGpu {
    pub level: u32,
    pub full_clear: u32,
    pub x_mask_lo: u32,
    pub x_mask_hi: u32,
    pub y_mask_lo: u32,
    pub y_mask_hi: u32,
    pub z_mask_lo: u32,
    pub z_mask_hi: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ClassifyParamsGpu {
    pub active_count: u32,
    pub reclaim_count: u32,
    pub dirty_levels_lo: u32,
    pub dirty_levels_hi: u32,
    pub frame_index: u32,
    pub proactive_coarse_min_level: u32,
    pub _pad1: u32,
    pub _pad2: u32,
    pub active_levels: [[u32; 4]; 6],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct RailParamsGpu {
    pub rail_l1_count: u32,
    pub dirty_mask_lo: u32,
    pub dirty_mask_hi: u32,
    pub _pad0: u32,
    pub rail_levels: [[u32; 4]; 6],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MaterialPbrGpu {
    pub base_color_metallic: [f32; 4],    // rgb = base_color, w = metallic
    pub rough_spec_opac_aniso: [f32; 4],  // x = roughness, y = specular, z = opacity, w = anisotropy
    pub emissive_col_str: [f32; 4],       // rgb = emissive_color, w = emissive_strength
    pub sss_col_str: [f32; 4],            // rgb = subsurface_color, w = subsurface_strength
    pub tangent_water_flags: [f32; 4],    // x = tangent_mode, y = is_water, z = foliage_sheen, w = detail_gain
}

pub struct PackedScene {
    pub frame: FrameUniformsGpu,
    pub stars: [StarGpu; MAX_STARS_GPU],
    pub planets: [BodyGpu; MAX_PLANETS_GPU],
    pub moons: [BodyGpu; MAX_MOONS_GPU],
    pub level_metas: [LevelMetaGpu; CLIPMAP_LEVELS],
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn mul3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn clamp3(a: [f32; 3], lo: f32, hi: f32) -> [f32; 3] {
    [a[0].clamp(lo, hi), a[1].clamp(lo, hi), a[2].clamp(lo, hi)]
}

#[allow(clippy::too_many_arguments)]
fn make_pbr(
    base: [f32; 3],
    metallic: f32,
    roughness: f32,
    specular: f32,
    opacity: f32,
    anisotropy: f32,
    emissive: [f32; 3],
    emissive_str: f32,
    sss: [f32; 3],
    sss_str: f32,
    tangent_mode: f32,
    is_water: f32,
    foliage_sheen: f32,
    detail_gain: f32,
) -> MaterialPbrGpu {
    let b = clamp3(base, 0.005, 0.98);
    MaterialPbrGpu {
        base_color_metallic: [b[0], b[1], b[2], metallic.clamp(0.0, 1.0)],
        rough_spec_opac_aniso: [
            roughness.clamp(0.04, 0.98),
            specular.clamp(0.0, 1.0),
            opacity.clamp(0.05, 1.0),
            anisotropy.clamp(-0.95, 0.95),
        ],
        emissive_col_str: [emissive[0], emissive[1], emissive[2], emissive_str.max(0.0)],
        sss_col_str: [sss[0], sss[1], sss[2], sss_str.clamp(0.0, 1.0)],
        tangent_water_flags: [tangent_mode, is_water, foliage_sheen, detail_gain],
    }
}

fn populate_body_materials(
    out: &mut [MaterialPbrGpu],
    pal: &crate::solar_system::BodyPalette,
    clim: &crate::solar_system::BodyClimate,
    terrain_roughness: f32,
) {
    let is_volcanic = clim.archetype == crate::solar_system::BodyArchetype::RockyVolcanic;
    let active_volcanic = is_volcanic && clim.volcanism > 0.45;
    let is_wet = clim.wetness > 0.5;
    let rock_metal = if is_volcanic { 0.14 } else { 0.05 };
    let z3 = [0.0; 3];

    let default_plain = make_pbr(
        pal.plain,
        0.0,
        terrain_roughness.clamp(0.45, 0.94),
        0.18,
        1.0,
        0.0,
        z3,
        0.0,
        z3,
        0.0,
        0.0,
        0.0,
        0.0,
        0.18,
    );
    for slot in out.iter_mut() {
        *slot = default_plain;
    }

    // 0: Continental Plain / Natural Loam Soil
    out[0] = default_plain;

    // 1: Deep Ocean Water
    out[1] = make_pbr(
        pal.ocean,
        0.0,
        0.06,
        0.88,
        0.88,
        0.14,
        z3,
        0.0,
        mul3(pal.ocean, [0.42, 1.38, 1.50]),
        0.16,
        2.0,
        1.0,
        0.0,
        0.06,
    );

    // 2: Shallow Coastal Lagoon Water (realistic turquoise Beer-Lambert absorption)
    let shallow_col = mix3(
        [
            pal.ocean[0] * 1.45 + 0.012,
            pal.ocean[1] * 1.85 + 0.065,
            pal.ocean[2] * 1.70 + 0.072,
        ],
        pal.basin,
        0.24,
    );
    out[2] = make_pbr(
        shallow_col,
        0.0,
        0.08,
        0.82,
        0.74,
        0.10,
        z3,
        0.0,
        mul3(shallow_col, [0.50, 1.35, 1.28]),
        0.32,
        2.0,
        1.0,
        0.0,
        0.08,
    );

    // 3: Glacier / Polar Snow & Firn Ice (clean crisp snow with cyan-blue subsurface scattering)
    out[3] = make_pbr(
        pal.ice,
        0.0,
        0.34,
        0.48,
        0.92,
        0.08,
        z3,
        0.0,
        [0.44, 0.74, 0.96],
        0.46,
        0.0,
        0.0,
        0.0,
        0.12,
    );

    // 4: Dry Ocean Basin / Silt Bed / Dark Basalt Floor
    out[4] = make_pbr(
        mix3(pal.ocean, pal.basin, 0.58),
        if is_volcanic { 0.08 } else { 0.0 },
        (terrain_roughness + 0.10).clamp(0.45, 0.95),
        0.16,
        1.0,
        0.0,
        z3,
        0.0,
        z3,
        0.0,
        0.0,
        0.0,
        0.0,
        0.18,
    );

    // 5: Beach & Wind-Sculpted Sand Dunes (quartz sand, anisotropic wind-ripple sheen)
    out[5] = make_pbr(
        pal.dune,
        0.0,
        0.74,
        0.24,
        1.0,
        0.34,
        z3,
        0.0,
        scale3(pal.dune, 0.80),
        0.06,
        3.0,
        0.0,
        0.0,
        0.16,
    );

    // 6: Lush Temperate Meadow Turf (authentic desaturated olive-emerald grass, never neon!)
    let meadow_col = mul3(pal.flora, [0.86, 0.94, 0.62]);
    out[6] = make_pbr(
        meadow_col,
        0.0,
        0.93,
        0.04,
        1.0,
        0.0,
        z3,
        0.0,
        mul3(pal.flora, [1.22, 1.38, 0.48]),
        0.34,
        0.0,
        0.0,
        0.82,
        0.22,
    );

    // 7: Deep Forest Floor / Shaded Moss & Leaf-Humus Litter
    let forest_col = mix3(mul3(pal.flora, [0.56, 0.68, 0.44]), [0.065, 0.048, 0.028], 0.34);
    out[7] = make_pbr(
        forest_col,
        0.0,
        0.95,
        0.04,
        1.0,
        0.0,
        z3,
        0.0,
        mul3(pal.flora, [0.86, 1.08, 0.42]),
        0.22,
        0.0,
        0.0,
        0.62,
        0.24,
    );

    // 8: Warm Savanna / Dry Golden-Olive Steppe
    let savanna_col = mul3(mix3(pal.flora, pal.dune, 0.62), [0.92, 0.84, 0.56]);
    out[8] = make_pbr(
        savanna_col,
        0.0,
        0.89,
        0.07,
        1.0,
        0.08,
        z3,
        0.0,
        mul3(savanna_col, [1.12, 0.96, 0.52]),
        0.16,
        0.0,
        0.0,
        0.42,
        0.20,
    );

    // 9: Alpine Granite / Exposed Cliff Bedrock
    out[9] = make_pbr(
        pal.ridge,
        rock_metal,
        0.74,
        0.28,
        1.0,
        0.16,
        z3,
        0.0,
        z3,
        0.0,
        3.0,
        0.0,
        0.0,
        0.22,
    );

    // 10: High Mountain Peak / Frost-Shattered Scree
    out[10] = make_pbr(
        pal.peak,
        rock_metal * 0.4,
        0.64,
        0.34,
        1.0,
        0.10,
        z3,
        0.0,
        [0.68, 0.82, 0.95],
        0.12,
        0.0,
        0.0,
        0.0,
        0.18,
    );

    // 11: Inland Lake Water OR Dry Polygonal Salt Playa
    if is_wet {
        let lake_col = mul3(pal.ocean, [0.92, 1.32, 1.12]);
        out[11] = make_pbr(
            lake_col,
            0.0,
            0.07,
            0.84,
            0.78,
            0.10,
            z3,
            0.0,
            mul3(lake_col, [0.52, 1.28, 1.18]),
            0.26,
            2.0,
            1.0,
            0.0,
            0.06,
        );
    } else {
        out[11] = make_pbr(
            mix3(pal.dune, [0.56, 0.52, 0.46], 0.58),
            0.04,
            0.48,
            0.44,
            1.0,
            0.08,
            z3,
            0.0,
            z3,
            0.0,
            0.0,
            0.0,
            0.0,
            0.18,
        );
    }

    // 12: Broadleaf Oak Trunk Bark (weathered dark gray-brown furrowed bark)
    out[12] = make_pbr(
        mix3([0.088, 0.062, 0.042], scale3(pal.ridge, 0.34), 0.30),
        0.0,
        0.92,
        0.06,
        1.0,
        0.58,
        z3,
        0.0,
        z3,
        0.0,
        1.0,
        0.0,
        0.0,
        0.24,
    );

    // 13: Broadleaf Oak Branches & Boughs
    out[13] = make_pbr(
        mix3([0.105, 0.074, 0.050], scale3(pal.ridge, 0.36), 0.28),
        0.0,
        0.90,
        0.07,
        1.0,
        0.52,
        z3,
        0.0,
        z3,
        0.0,
        1.0,
        0.0,
        0.0,
        0.22,
    );

    // 14: Broadleaf Oak Canopy Foliage (natural mottled olive-emerald leaves with translucent sunlight SSS)
    out[14] = make_pbr(
        mul3(pal.flora, [0.92, 1.02, 0.72]),
        0.0,
        0.84,
        0.08,
        0.66,
        0.0,
        z3,
        0.0,
        mul3(pal.flora, [1.45, 1.65, 0.42]),
        0.64,
        0.0,
        0.0,
        0.62,
        0.28,
    );

    // 15: Angular Weathered Boulder
    out[15] = make_pbr(
        mix3(pal.ridge, pal.plain, 0.28),
        if is_volcanic { 0.16 } else { 0.06 },
        0.78,
        0.22,
        1.0,
        0.12,
        z3,
        0.0,
        z3,
        0.0,
        0.0,
        0.0,
        0.0,
        0.24,
    );

    // 16: Understory Fern / Shrub / Thicket
    out[16] = make_pbr(
        mul3(pal.flora, [0.80, 0.96, 0.66]),
        0.0,
        0.86,
        0.07,
        0.72,
        0.0,
        z3,
        0.0,
        mul3(pal.flora, [1.32, 1.50, 0.42]),
        0.52,
        0.0,
        0.0,
        0.58,
        0.24,
    );

    // 17: Angular Cobble / Talus Stone
    out[17] = make_pbr(
        mix3(pal.ridge, pal.basin, 0.36),
        0.06,
        0.74,
        0.22,
        1.0,
        0.0,
        z3,
        0.0,
        z3,
        0.0,
        0.0,
        0.0,
        0.0,
        0.22,
    );

    // 18: Fallen Leaf / Pinecone / Twigs Litter
    out[18] = make_pbr(
        mix3(mul3(pal.flora, [1.45, 0.90, 0.44]), [0.19, 0.10, 0.042], 0.55),
        0.0,
        0.78,
        0.12,
        1.0,
        0.0,
        z3,
        0.0,
        [0.65, 0.36, 0.12],
        0.20,
        0.0,
        0.0,
        0.0,
        0.18,
    );

    // 19: River Pebble / Acorn / Nut
    out[19] = make_pbr(
        mix3(
            mix3(pal.ridge, pal.dune, 0.42),
            [0.18, 0.11, 0.055],
            clim.flora_density * 0.58,
        ),
        0.05,
        0.62,
        0.26,
        1.0,
        0.0,
        z3,
        0.0,
        z3,
        0.0,
        0.0,
        0.0,
        0.0,
        0.18,
    );

    // 20: Forest Humus / Organic Loam Clod
    out[20] = make_pbr(
        mix3([0.095, 0.068, 0.042], scale3(pal.plain, 0.55), 0.38),
        0.0,
        0.88,
        0.08,
        1.0,
        0.0,
        z3,
        0.0,
        z3,
        0.0,
        0.0,
        0.0,
        0.0,
        0.20,
    );

    // 21: Sunlit Grass Tussock Crown
    out[21] = make_pbr(
        mul3(pal.flora, [1.05, 1.18, 0.54]),
        0.0,
        0.88,
        0.05,
        0.76,
        0.0,
        z3,
        0.0,
        mul3(pal.flora, [1.40, 1.56, 0.46]),
        0.54,
        0.0,
        0.0,
        0.88,
        0.20,
    );

    // 22: Fine Gravel / Grit OR Active Glowing Magma Fissure (only on active volcanic worlds!)
    if active_volcanic {
        out[22] = make_pbr(
            [0.16, 0.025, 0.008],
            0.0,
            0.38,
            0.26,
            1.0,
            0.0,
            [1.0, 0.28, 0.03],
            3.8,
            [1.0, 0.42, 0.08],
            0.30,
            0.0,
            0.0,
            0.0,
            0.16,
        );
    } else {
        out[22] = make_pbr(
            mix3(pal.ridge, pal.dune, 0.38),
            0.08,
            0.72,
            0.24,
            1.0,
            0.0,
            z3,
            0.0,
            z3,
            0.0,
            0.0,
            0.0,
            0.0,
            0.20,
        );
    }

    // 23: Gas Giant Bright Ammonia Cloud Zone
    out[23] = make_pbr(
        mix3(pal.plain, pal.peak, 0.40),
        0.0,
        0.80,
        0.10,
        1.0,
        0.42,
        z3,
        0.0,
        mix3(pal.peak, pal.dune, 0.38),
        0.38,
        3.0,
        0.0,
        0.0,
        0.14,
    );

    // 24: Gas Giant Deep Equatorial Storm Belt
    out[24] = make_pbr(
        mix3(pal.ridge, pal.basin, 0.36),
        0.0,
        0.76,
        0.12,
        1.0,
        0.46,
        z3,
        0.0,
        pal.dune,
        0.24,
        3.0,
        0.0,
        0.0,
        0.14,
    );

    // 25: Frozen Sea Ice / Cracked Pack Ice
    out[25] = make_pbr(
        mix3(pal.ocean, pal.ice, 0.80),
        0.0,
        0.22,
        0.62,
        0.90,
        0.12,
        z3,
        0.0,
        [0.46, 0.78, 0.96],
        0.42,
        0.0,
        0.35,
        0.0,
        0.14,
    );

    // 26: Meadow Wildflower / Clover Accent (natural muted cream-gold)
    out[26] = make_pbr(
        mix3(meadow_col, [0.68, 0.64, 0.32], 0.50),
        0.0,
        0.86,
        0.05,
        0.92,
        0.0,
        z3,
        0.0,
        [0.82, 0.78, 0.42],
        0.38,
        0.0,
        0.0,
        0.62,
        0.12,
    );

    // 27: Exposed Metallic Mineral Vein (weathered pyritic/iron ore)
    out[27] = make_pbr(
        mix3(pal.ridge, [0.58, 0.54, 0.46], 0.52),
        0.68,
        0.30,
        0.78,
        1.0,
        0.38,
        z3,
        0.0,
        z3,
        0.0,
        3.0,
        0.0,
        0.0,
        0.16,
    );

    // 28: Gas Giant Warm Mid-Tone Cloud Deck
    out[28] = make_pbr(
        mix3(pal.plain, pal.dune, 0.48),
        0.0,
        0.78,
        0.11,
        1.0,
        0.42,
        z3,
        0.0,
        mix3(pal.dune, pal.peak, 0.35),
        0.32,
        3.0,
        0.0,
        0.0,
        0.14,
    );

    // 29: Gas Giant Cool Shear Band
    out[29] = make_pbr(
        mix3(pal.plain, pal.ridge, 0.54),
        0.0,
        0.76,
        0.12,
        1.0,
        0.44,
        z3,
        0.0,
        mix3(pal.dune, pal.ridge, 0.40),
        0.26,
        3.0,
        0.0,
        0.0,
        0.14,
    );

    // --- Extended Realistic Natural Material Library (IDs 30..51) ---

    // 30: Boreal Conifer / Redwood-Pine Bark (warm russet-brown scaly furrowed bark)
    out[30] = make_pbr(
        mix3([0.115, 0.056, 0.034], scale3(pal.ridge, 0.32), 0.22),
        0.0,
        0.91,
        0.07,
        1.0,
        0.62,
        z3,
        0.0,
        z3,
        0.0,
        1.0,
        0.0,
        0.0,
        0.24,
    );

    // 31: Boreal Conifer Dark Blue-Spruce Needles (deep evergreen pine-spruce, waxy needle sheen)
    out[31] = make_pbr(
        mix3(mul3(pal.flora, [0.46, 0.74, 0.68]), [0.018, 0.048, 0.036], 0.52),
        0.0,
        0.78,
        0.12,
        0.74,
        0.0,
        z3,
        0.0,
        [0.08, 0.22, 0.10],
        0.40,
        0.0,
        0.0,
        0.48,
        0.26,
    );

    // 32: Pale Savanna Acacia / Birch Bark (sun-bleached silvery-tan bark)
    out[32] = make_pbr(
        mix3([0.22, 0.19, 0.145], pal.dune, 0.24),
        0.0,
        0.86,
        0.09,
        1.0,
        0.48,
        z3,
        0.0,
        z3,
        0.0,
        1.0,
        0.0,
        0.0,
        0.22,
    );

    // 33: Savanna Acacia Olive-Sage Umbrella Canopy
    out[33] = make_pbr(
        mix3(mul3(pal.flora, [1.08, 0.96, 0.58]), [0.082, 0.094, 0.038], 0.45),
        0.0,
        0.84,
        0.08,
        0.64,
        0.0,
        z3,
        0.0,
        [0.24, 0.28, 0.08],
        0.58,
        0.0,
        0.0,
        0.58,
        0.26,
    );

    // 34: Waxy Desert Columnar Cactus (ribbed muted sage-green succulent)
    out[34] = make_pbr(
        [0.068, 0.118, 0.056],
        0.0,
        0.56,
        0.26,
        1.0,
        0.40,
        z3,
        0.0,
        [0.14, 0.26, 0.10],
        0.24,
        1.0,
        0.0,
        0.18,
        0.18,
    );

    // 35: Fallen Mossy Nurse Log (damp dark cedar heartwood with moss patina)
    out[35] = make_pbr(
        mix3([0.072, 0.050, 0.032], mul3(pal.flora, [0.55, 0.72, 0.42]), 0.34),
        0.0,
        0.92,
        0.06,
        1.0,
        0.44,
        z3,
        0.0,
        mul3(pal.flora, [0.65, 0.88, 0.35]),
        0.16,
        1.0,
        0.0,
        0.40,
        0.26,
    );

    // 36: Forest Wild Mushroom / Shelf Fungus (creamy-russet fungal cap with warm waxy SSS)
    out[36] = make_pbr(
        [0.36, 0.22, 0.12],
        0.0,
        0.54,
        0.24,
        0.94,
        0.0,
        z3,
        0.0,
        [0.58, 0.36, 0.18],
        0.48,
        0.0,
        0.0,
        0.15,
        0.14,
    );

    // 37: Wet Dark Tidal Beach Sand (low roughness, mirror sheen from ocean surf)
    out[37] = make_pbr(
        scale3(pal.dune, 0.46),
        0.0,
        0.16,
        0.68,
        1.0,
        0.14,
        z3,
        0.0,
        z3,
        0.0,
        3.0,
        0.30,
        0.0,
        0.14,
    );

    // 38: Shoreline Breaking Surf Foam
    out[38] = make_pbr(
        [0.64, 0.68, 0.70],
        0.0,
        0.58,
        0.34,
        0.92,
        0.0,
        z3,
        0.0,
        [0.72, 0.84, 0.90],
        0.36,
        0.0,
        0.40,
        0.0,
        0.12,
    );

    // 39: Shallow Coral Reef Limestone / Atoll Shelf
    out[39] = make_pbr(
        mix3(pal.dune, [0.06, 0.24, 0.22], 0.42),
        0.0,
        0.22,
        0.64,
        0.78,
        0.10,
        z3,
        0.0,
        [0.10, 0.42, 0.40],
        0.34,
        2.0,
        1.0,
        0.0,
        0.16,
    );

    // 40: Stratified Red Canyon Sandstone (Navajo iron-oxide terracotta strata)
    out[40] = make_pbr(
        mix3(pal.ridge, [0.30, 0.115, 0.056], 0.62),
        0.02,
        0.82,
        0.18,
        1.0,
        0.24,
        z3,
        0.0,
        z3,
        0.0,
        3.0,
        0.0,
        0.0,
        0.28,
    );

    // 41: Badland Ochre Shale & Bentonite Clay
    out[41] = make_pbr(
        mix3(pal.plain, [0.34, 0.24, 0.14], 0.56),
        0.0,
        0.84,
        0.16,
        1.0,
        0.20,
        z3,
        0.0,
        z3,
        0.0,
        3.0,
        0.0,
        0.0,
        0.26,
    );

    // 42: Sun-Varnished Desert Pavement / Reg (dark manganese-varnished desert cobble flat)
    out[42] = make_pbr(
        mix3(scale3(pal.ridge, 0.65), [0.16, 0.11, 0.075], 0.50),
        0.08,
        0.58,
        0.32,
        1.0,
        0.12,
        z3,
        0.0,
        z3,
        0.0,
        0.0,
        0.0,
        0.0,
        0.22,
    );

    // 43: Deep Blue Glacial Crevasse Ice (dense translucent sapphire-cyan glacier wall)
    out[43] = make_pbr(
        [0.14, 0.36, 0.56],
        0.0,
        0.14,
        0.74,
        0.84,
        0.16,
        z3,
        0.0,
        [0.16, 0.62, 0.94],
        0.68,
        0.0,
        0.0,
        0.0,
        0.16,
    );

    // 44: Sub-Arctic Tundra Lichen & Cushion Moss
    out[44] = make_pbr(
        mix3(mul3(pal.flora, [0.90, 0.86, 0.62]), [0.18, 0.17, 0.11], 0.52),
        0.0,
        0.92,
        0.06,
        1.0,
        0.0,
        z3,
        0.0,
        [0.24, 0.24, 0.14],
        0.18,
        0.0,
        0.0,
        0.52,
        0.24,
    );

    // 45: Cooled Ropy Pahoehoe Basalt Lava (dark glassy obsidian-tinted basalt)
    out[45] = make_pbr(
        [0.048, 0.046, 0.050],
        0.14,
        0.44,
        0.48,
        1.0,
        0.32,
        z3,
        0.0,
        z3,
        0.0,
        3.0,
        0.0,
        0.0,
        0.24,
    );

    // 46: Volcanic Sulfur & Hydrothermal Silica Crust (mineral ochre-yellow deposits)
    out[46] = make_pbr(
        [0.36, 0.30, 0.085],
        0.02,
        0.80,
        0.18,
        1.0,
        0.0,
        z3,
        0.0,
        [0.44, 0.36, 0.10],
        0.12,
        0.0,
        0.0,
        0.0,
        0.22,
    );

    // 47: Lunar Dark Mare Basalt (authentic low-albedo charcoal-gray lunar maria)
    out[47] = make_pbr(
        mix3(pal.ocean, [0.068, 0.070, 0.074], 0.55),
        0.06,
        0.88,
        0.14,
        1.0,
        0.0,
        z3,
        0.0,
        z3,
        0.0,
        0.0,
        0.0,
        0.0,
        0.22,
    );

    // 48: Lunar Bright Impact Ejecta & Highland Regolith (dusty pale gray anorthosite)
    out[48] = make_pbr(
        mix3(pal.ridge, [0.28, 0.28, 0.29], 0.52),
        0.04,
        0.90,
        0.12,
        1.0,
        0.0,
        z3,
        0.0,
        z3,
        0.0,
        0.0,
        0.0,
        0.0,
        0.24,
    );

    // 49: Gas Giant Great Anticyclonic Storm Eye (deep brick-rust/ochre vortex)
    out[49] = make_pbr(
        mix3(pal.basin, [0.42, 0.16, 0.07], 0.55),
        0.0,
        0.74,
        0.14,
        1.0,
        0.48,
        z3,
        0.0,
        [0.48, 0.22, 0.10],
        0.30,
        3.0,
        0.0,
        0.0,
        0.16,
    );

    // 50: Gas Giant Polar Slate/Indigo Haze
    out[50] = make_pbr(
        mix3(pal.ocean, pal.atmo_color, 0.38),
        0.0,
        0.80,
        0.10,
        1.0,
        0.35,
        z3,
        0.0,
        pal.atmo_color,
        0.22,
        3.0,
        0.0,
        0.0,
        0.14,
    );

    // 51: Damp Mossy Cliff / Riverbed Slate
    out[51] = make_pbr(
        mix3(scale3(pal.ridge, 0.58), mul3(pal.flora, [0.52, 0.70, 0.42]), 0.36),
        0.05,
        0.46,
        0.42,
        1.0,
        0.14,
        z3,
        0.0,
        z3,
        0.0,
        3.0,
        0.0,
        0.28,
        0.24,
    );

    // 52: Mangrove Tidal Bark & Damp Prop-Roots (dark olive-brown wet wood)
    out[52] = make_pbr(
        mix3([0.078, 0.062, 0.046], scale3(pal.ridge, 0.36), 0.25),
        0.0,
        0.74,
        0.16,
        1.0,
        0.15,
        z3,
        0.0,
        z3,
        0.0,
        1.0,
        0.0,
        0.0,
        0.26,
    );

    // 53: Mangrove Waxy Broadleaf Canopy (deep humid emerald-green with backlit SSS & dappled shadow)
    out[53] = make_pbr(
        mix3(mul3(pal.flora, [0.58, 0.84, 0.44]), [0.028, 0.064, 0.024], 0.45),
        0.0,
        0.72,
        0.18,
        0.74,
        0.0,
        z3,
        0.0,
        [0.14, 0.26, 0.07],
        0.34,
        0.0,
        0.0,
        0.38,
        0.24,
    );

    // 54: Calcified Tide-Line Oyster & Barnacle Shells (pale chalky mineral crust)
    out[54] = make_pbr(
        [0.44, 0.42, 0.37],
        0.04,
        0.62,
        0.26,
        1.0,
        0.0,
        z3,
        0.0,
        z3,
        0.0,
        0.0,
        0.0,
        0.0,
        0.28,
    );

    // 55: Columnar Volcanic Basalt Outcrop (weathered slate-grey so hex facets never read as black monoliths)
    out[55] = make_pbr(
        mix3([0.23, 0.24, 0.26], scale3(pal.ridge, 0.62), 0.28),
        0.04,
        0.78,
        0.22,
        1.0,
        0.06,
        z3,
        0.0,
        z3,
        0.0,
        3.0,
        0.0,
        0.10,
        0.28,
    );

    // 56: Sun-Bleached Coastal Driftwood (silvery weathered grey-tan barkless timber)
    out[56] = make_pbr(
        [0.24, 0.22, 0.19],
        0.0,
        0.88,
        0.10,
        1.0,
        0.04,
        z3,
        0.0,
        z3,
        0.0,
        1.0,
        0.0,
        0.0,
        0.26,
    );

    // 57: Eroded Tide-Pool Coral / Limestone Boulder (warm pale reef carbonate stone)
    out[57] = make_pbr(
        mix3([0.42, 0.39, 0.33], scale3(pal.plain, 0.95), 0.25),
        0.0,
        0.84,
        0.16,
        1.0,
        0.05,
        z3,
        0.0,
        z3,
        0.0,
        3.0,
        0.0,
        0.08,
        0.30,
    );

    // 58: Volcanic Sulfur Fumarole Chimney / Hornito (mineral yellow-ochre sinter over dark tuff)
    out[58] = make_pbr(
        mix3([0.28, 0.24, 0.09], scale3(pal.ridge, 0.55), 0.42),
        0.02,
        0.86,
        0.14,
        1.0,
        0.04,
        z3,
        0.0,
        z3,
        0.0,
        3.0,
        0.0,
        0.06,
        0.30,
    );

    // 59: Glowing Volcanic Vent Core (HDR molten amber-orange magma throat inside fumarole chimney)
    out[59] = make_pbr(
        [0.45, 0.14, 0.02],
        0.0,
        0.35,
        0.35,
        1.0,
        0.0,
        [4.8, 1.35, 0.20],
        1.0,
        z3,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    );

    // 60: Arid Canyon Stratified Sandstone Hoodoo (warm terracotta-ochre sedimentary rock)
    out[60] = make_pbr(
        mix3([0.32, 0.14, 0.08], scale3(pal.ridge, 0.90), 0.35),
        0.0,
        0.88,
        0.12,
        1.0,
        0.04,
        z3,
        0.0,
        z3,
        0.0,
        2.0,
        0.0,
        0.0,
        0.26,
    );

    // 61: Translucent Blue Glacial Ice Serac (crystalline sapphire-cyan ice with strong SSS)
    out[61] = make_pbr(
        mix3([0.24, 0.50, 0.78], scale3(pal.ocean, 0.90), 0.25),
        0.0,
        0.26,
        0.50,
        0.92,
        0.45,
        z3,
        0.0,
        [0.10, 0.40, 0.78],
        0.68,
        3.0,
        0.0,
        0.0,
        0.18,
    );
}

pub fn build_system_materials(system: &SolarSystem) -> Vec<MaterialPbrGpu> {
    let mut table = vec![MaterialPbrGpu::zeroed(); TOTAL_MATERIALS_GPU];
    for (i, p) in system.planets.iter().take(MAX_PLANETS_GPU).enumerate() {
        let base = i * MATERIALS_PER_BODY;
        populate_body_materials(
            &mut table[base..base + MATERIALS_PER_BODY],
            &p.palette,
            &p.climate,
            p.terrain_roughness,
        );
    }
    for (i, m) in system.moons.iter().take(MAX_MOONS_GPU).enumerate() {
        let base = (MAX_PLANETS_GPU + i) * MATERIALS_PER_BODY;
        populate_body_materials(
            &mut table[base..base + MATERIALS_PER_BODY],
            &m.palette,
            &m.climate,
            m.terrain_roughness,
        );
    }
    table
}

fn system_material_key(system: &SolarSystem) -> u64 {
    let mut h = system.seed ^ ((system.planets.len() as u64) << 32) ^ (system.moons.len() as u64);
    for p in system.planets.iter().take(MAX_PLANETS_GPU) {
        h = h.rotate_left(7) ^ (p.seed as u64);
    }
    for m in system.moons.iter().take(MAX_MOONS_GPU) {
        h = h.rotate_left(11) ^ (m.seed as u64);
    }
    h
}

fn split_1m_i32_frac(cam_local: Vec3) -> ([i32; 4], [f32; 3]) {
    let mut cell = [0i32; 4];
    let mut frac = [0.0f32; 3];
    for i in 0..3 {
        let fl = cam_local[i].floor();
        if fl.abs() < 1.9e9 {
            cell[i] = fl as i32;
            frac[i] = (cam_local[i] - fl) as f32;
        } else {
            cell[i] = fl.clamp(-1.9e9, 1.9e9) as i32;
            frac[i] = 0.0;
        }
    }
    (cell, frac)
}

pub fn pack_scene(
    state: &EngineState,
    system: &SolarSystem,
    clipmap: &ClipmapManager,
    width: u32,
    height: u32,
    time_sec: f32,
    dirty_ptr_count: u32,
) -> PackedScene {
    let basis = quat_basis(state.orientation);
    let aspect = (width.max(1) as f32) / (height.max(1) as f32);
    // Derive vertical FOV from horizontal FOV and aspect
    let tan_half_h = (state.horizontal_fov * 0.5).tan();
    let tan_half_v = tan_half_h / aspect.max(0.1);

    let occ = clipmap.occupancy_u32_pair();
    let star_count = system.stars.len().min(MAX_STARS_GPU);
    let planet_count = system.planets.len().min(MAX_PLANETS_GPU);
    let moon_count = system.moons.len().min(MAX_MOONS_GPU);

    let frame = FrameUniformsGpu {
        cam_right_tan_half_fov: [
            basis.right[0] as f32,
            basis.right[1] as f32,
            basis.right[2] as f32,
            tan_half_v,
        ],
        cam_up_aspect: [
            basis.up[0] as f32,
            basis.up[1] as f32,
            basis.up[2] as f32,
            aspect,
        ],
        cam_fwd_player_scale: [
            basis.forward[0] as f32,
            basis.forward[1] as f32,
            basis.forward[2] as f32,
            state.player_scale as f32,
        ],
        pixel_angle_res_time: [
            clipmap.pixel_angle as f32,
            state.resolution_scale,
            time_sec,
            state.horizontal_fov,
        ],
        counts: [
            star_count as u32,
            planet_count as u32,
            moon_count as u32,
            dirty_ptr_count,
        ],
        occupancy: [occ[0], occ[1], width, height],
    };

    let mut stars = [StarGpu::zeroed(); MAX_STARS_GPU];
    for (i, s) in system.stars.iter().take(MAX_STARS_GPU).enumerate() {
        let rel = v3_sub(s.position, state.position);
        stars[i] = StarGpu {
            rel_pos_radius: [rel[0] as f32, rel[1] as f32, rel[2] as f32, s.radius as f32],
            color_lum: [s.color[0], s.color[1], s.color[2], s.luminosity],
        };
    }

    let mut planets = [BodyGpu::zeroed(); MAX_PLANETS_GPU];
    for (i, p) in system.planets.iter().take(MAX_PLANETS_GPU).enumerate() {
        let rel_center = v3_sub(p.position, state.position);
        let cam_local = v3_sub(state.position, p.position);
        let cam_dist = v3_len(cam_local);
        let cam_shell = cam_dist - p.radius;
        let radial_up = v3_norm(cam_local);
        let (cell, frac) = split_1m_i32_frac(cam_local);
        let (cam_macro_disp, cam_macro_grad, cam_cont_signed) = if cam_dist < 1.5e9 {
            evaluate_macro_terrain_and_grad(
                cam_local,
                p.radius,
                p.max_terrain_height,
                p.climate.ocean_frac as f64,
                p.seed,
            )
        } else {
            (0.0, [0.0; 3], 0.0)
        };
        let cam_net_shell = (cam_shell - cam_macro_disp) as f32;

        planets[i] = BodyGpu {
            rel_pos_radius: [
                rel_center[0] as f32,
                rel_center[1] as f32,
                rel_center[2] as f32,
                p.radius as f32,
            ],
            radial_up_shell: [
                radial_up[0] as f32,
                radial_up[1] as f32,
                radial_up[2] as f32,
                cam_shell as f32,
            ],
            cam_cell_1m: cell,
            cam_frac_1m: [frac[0], frac[1], frac[2], p.max_terrain_height as f32],
            meta_u32: [p.seed, p.parent_star_id, 1, p.climate.archetype.as_u32()],
            basin_rough: [
                p.palette.basin[0],
                p.palette.basin[1],
                p.palette.basin[2],
                p.terrain_roughness,
            ],
            plain_albedo: [
                p.palette.plain[0],
                p.palette.plain[1],
                p.palette.plain[2],
                p.albedo,
            ],
            ridge_dist: [
                p.palette.ridge[0],
                p.palette.ridge[1],
                p.palette.ridge[2],
                cam_dist as f32,
            ],
            peak_pad: [
                p.palette.peak[0],
                p.palette.peak[1],
                p.palette.peak[2],
                p.climate.volcanism,
            ],
            far_tint: [
                p.palette.far_tint[0],
                p.palette.far_tint[1],
                p.palette.far_tint[2],
                cam_macro_disp as f32,
            ],
            macro_grad_shell: [
                cam_macro_grad[0],
                cam_macro_grad[1],
                cam_macro_grad[2],
                cam_net_shell,
            ],
            ocean_params: [
                p.climate.ocean_level_m as f32,
                p.climate.ocean_frac,
                p.climate.wetness,
                p.climate.ice_frac,
            ],
            biome_params: [
                p.climate.habitability,
                p.climate.flora_density,
                p.climate.dune_frac,
                cam_cont_signed,
            ],
            ocean_col_arch: [
                p.palette.ocean[0],
                p.palette.ocean[1],
                p.palette.ocean[2],
                p.climate.archetype.as_u32() as f32,
            ],
            flora_col_pad: [
                p.palette.flora[0],
                p.palette.flora[1],
                p.palette.flora[2],
                p.climate.cloud_cover,
            ],
            ice_col_pad: [
                p.palette.ice[0],
                p.palette.ice[1],
                p.palette.ice[2],
                p.climate.atmo_height_m as f32,
            ],
            dune_col_pad: [
                p.palette.dune[0],
                p.palette.dune[1],
                p.palette.dune[2],
                p.climate.ring_tint_warmth,
            ],
            atmo_col_dens: [
                p.palette.atmo_color[0],
                p.palette.atmo_color[1],
                p.palette.atmo_color[2],
                p.climate.atmo_density,
            ],
            ring_params: [
                p.climate.ring_inner_r,
                p.climate.ring_outer_r,
                p.climate.ring_density,
                p.climate.crater_density,
            ],
            ring_axis_pad: [
                p.climate.ring_axis[0],
                p.climate.ring_axis[1],
                p.climate.ring_axis[2],
                0.0,
            ],
        };
    }

    let mut moons = [BodyGpu::zeroed(); MAX_MOONS_GPU];
    for (i, m) in system.moons.iter().take(MAX_MOONS_GPU).enumerate() {
        let rel_center = v3_sub(m.position, state.position);
        let cam_local = v3_sub(state.position, m.position);
        let cam_dist = v3_len(cam_local);
        let cam_shell = cam_dist - m.radius;
        let radial_up = v3_norm(cam_local);
        let (cell, frac) = split_1m_i32_frac(cam_local);
        let (cam_macro_disp, cam_macro_grad, cam_cont_signed) = if cam_dist < 1.5e9 {
            evaluate_macro_terrain_and_grad(
                cam_local,
                m.radius,
                m.max_terrain_height,
                m.climate.ocean_frac as f64,
                m.seed,
            )
        } else {
            (0.0, [0.0; 3], 0.0)
        };
        let cam_net_shell = (cam_shell - cam_macro_disp) as f32;

        moons[i] = BodyGpu {
            rel_pos_radius: [
                rel_center[0] as f32,
                rel_center[1] as f32,
                rel_center[2] as f32,
                m.radius as f32,
            ],
            radial_up_shell: [
                radial_up[0] as f32,
                radial_up[1] as f32,
                radial_up[2] as f32,
                cam_shell as f32,
            ],
            cam_cell_1m: cell,
            cam_frac_1m: [frac[0], frac[1], frac[2], m.max_terrain_height as f32],
            meta_u32: [m.seed, m.parent_planet_id, 2, m.climate.archetype.as_u32()],
            basin_rough: [
                m.palette.basin[0],
                m.palette.basin[1],
                m.palette.basin[2],
                m.terrain_roughness,
            ],
            plain_albedo: [
                m.palette.plain[0],
                m.palette.plain[1],
                m.palette.plain[2],
                m.albedo,
            ],
            ridge_dist: [
                m.palette.ridge[0],
                m.palette.ridge[1],
                m.palette.ridge[2],
                cam_dist as f32,
            ],
            peak_pad: [
                m.palette.peak[0],
                m.palette.peak[1],
                m.palette.peak[2],
                m.climate.volcanism,
            ],
            far_tint: [
                m.palette.far_tint[0],
                m.palette.far_tint[1],
                m.palette.far_tint[2],
                cam_macro_disp as f32,
            ],
            macro_grad_shell: [
                cam_macro_grad[0],
                cam_macro_grad[1],
                cam_macro_grad[2],
                cam_net_shell,
            ],
            ocean_params: [
                m.climate.ocean_level_m as f32,
                m.climate.ocean_frac,
                m.climate.wetness,
                m.climate.ice_frac,
            ],
            biome_params: [
                m.climate.habitability,
                m.climate.flora_density,
                m.climate.dune_frac,
                cam_cont_signed,
            ],
            ocean_col_arch: [
                m.palette.ocean[0],
                m.palette.ocean[1],
                m.palette.ocean[2],
                m.climate.archetype.as_u32() as f32,
            ],
            flora_col_pad: [
                m.palette.flora[0],
                m.palette.flora[1],
                m.palette.flora[2],
                m.climate.cloud_cover,
            ],
            ice_col_pad: [
                m.palette.ice[0],
                m.palette.ice[1],
                m.palette.ice[2],
                m.climate.atmo_height_m as f32,
            ],
            dune_col_pad: [
                m.palette.dune[0],
                m.palette.dune[1],
                m.palette.dune[2],
                m.climate.ring_tint_warmth,
            ],
            atmo_col_dens: [
                m.palette.atmo_color[0],
                m.palette.atmo_color[1],
                m.palette.atmo_color[2],
                m.climate.atmo_density,
            ],
            ring_params: [
                m.climate.ring_inner_r,
                m.climate.ring_outer_r,
                m.climate.ring_density,
                m.climate.crater_density,
            ],
            ring_axis_pad: [
                m.climate.ring_axis[0],
                m.climate.ring_axis[1],
                m.climate.ring_axis[2],
                0.0,
            ],
        };
    }

    let mut level_metas = [LevelMetaGpu::zeroed(); CLIPMAP_LEVELS];
    for (l, lvl) in clipmap.levels.iter().enumerate() {
        let p_l = lvl.page_size;
        let rx = (lvl.origin_page[0] as f64) * p_l - state.position[0];
        let ry = (lvl.origin_page[1] as f64) * p_l - state.position[1];
        let rz = (lvl.origin_page[2] as f64) * p_l - state.position[2];
        level_metas[l] = LevelMetaGpu {
            rel_origin_voxel: [rx as f32, ry as f32, rz as f32, lvl.voxel_spacing as f32],
            origin_mod: [
                toroidal_mod(lvl.origin_page[0]) as u32,
                toroidal_mod(lvl.origin_page[1]) as u32,
                toroidal_mod(lvl.origin_page[2]) as u32,
                u32::from(lvl.active_this_frame),
            ],
        };
    }

    PackedScene {
        frame,
        stars,
        planets,
        moons,
        level_metas,
    }
}

#[cfg(any(target_arch = "wasm32", feature = "native_bench"))]
mod gpu {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::clipmap::{
        ATLAS_MAX_BRICKS, ATLAS_TEXEL_DIM, ATLAS_TEXEL_DIM_Z, BRICK_META_TEX_HEIGHT,
        BRICK_META_TEX_WIDTH, BRICK_OCC_TEX_HEIGHT, BRICK_OCC_TEX_WIDTH, SLAB_FREE_STACK_WORDS,
        SURFACE_PAYLOAD_WORDS,
    };

    const ALLOC_STATE_U32S: usize = 128;
    const STATS_READBACK_BYTES: u64 = 16; // [free_top, job_count, total_baked, total_freed]
    const TAIL_RAY_STATE_BYTES: u64 = 48; // 3 x vec4<u32/f32> (100% lossless, <=95 MiB at 1080p)
    #[cfg(feature = "debug_vis")]
    const ATLAS_SLICE_BYTES: usize = (ATLAS_TEXEL_DIM as usize) * (ATLAS_TEXEL_DIM as usize) * 4;
    const NUM_RAIL_DIRS: usize = 26;
    const L1_RAIL_SLOTS: usize = MAX_ACTIVE_LEVELS; // 24 active clipmap levels pooled at once
    const L1_RAIL_WORDS_PER_SLOT: usize = PAGE_SLOTS_PER_LEVEL / 8; // 64^3 * 4b / 32b = 32,768 u32 (128 KiB/plane/slot)
    const L2_RAIL_WORDS_PER_SUB: usize = SUB_PAGE_SLOTS / 8; // 8^3 * 4b / 32b = 64 u32 (256 B/plane/sub)
    // 4-bit linear clearance (0..15) converges completely in <= 16 in-place Gauss-Seidel passes (+4 margin for L2->L1 handoff)
    const RAIL_CONVERGE_ITERS: u16 = 20;
    #[cfg(feature = "debug_vis")]
    const TS_QUERY_COUNT: u32 = 26; // 13 passes x (begin, end)
    #[cfg(feature = "debug_vis")]
    const TS_BUF_BYTES: u64 = 256; // >= 26 * 8 = 208 bytes aligned

    #[cfg(feature = "debug_vis")]
    struct GpuTimestampResources {
        query_set: wgpu::QuerySet,
        resolve_buf: wgpu::Buffer,
        readback_buf: Arc<wgpu::Buffer>,
        period_ns: f32,
        in_flight: Arc<AtomicBool>,
        result: Arc<Mutex<Option<GpuPassTimings>>>,
    }

    #[cfg(feature = "debug_vis")]
    struct DebugGpuResources {
        debug_cfg_buf: wgpu::Buffer,
        probe_out_buf: wgpu::Buffer,
        probe_readback_buf: Arc<wgpu::Buffer>,
        atlas_slice_readback_buf: Arc<wgpu::Buffer>,

        raymarch_debug_pipeline: wgpu::RenderPipeline,
        subpixel_debug_pipeline: wgpu::RenderPipeline,
        composite_debug_pipeline: wgpu::RenderPipeline,

        raymarch_debug_bg: wgpu::BindGroup,
        subpixel_debug_bg: wgpu::BindGroup,
        composite_debug_bg: wgpu::BindGroup,

        probe_in_flight: Arc<AtomicBool>,
        probe_result: Arc<Mutex<Option<DebugProbeOutGpu>>>,
        slice_in_flight: Arc<AtomicBool>,
        slice_result: Arc<Mutex<Option<Vec<i8>>>>,
        timestamps: Option<GpuTimestampResources>,
        last_cpu_timings: (f32, f32),
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    struct BenchAnalyzeParamsGpu {
        width: u32,
        height: u32,
        has_prev: u32,
        check_normals: u32,
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct GpuFrameStats {
        pub solid_color: bool,
        pub mean_delta: f32,
        pub invalid_normal_ratio: f32,
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub struct GpuSheetTarget {
        pub tex: wgpu::Texture,
        pub view: wgpu::TextureView,
        pub width: u32,
        pub height: u32,
    }

    #[cfg(not(target_arch = "wasm32"))]
    struct HeadlessBenchGpu {
        prev_tex: wgpu::Texture,
        analyze_params_buf: wgpu::Buffer,
        analyze_stats_buf: wgpu::Buffer,
        analyze_readback_buf: wgpu::Buffer,
        analyze_pipeline: wgpu::ComputePipeline,
        analyze_bg: wgpu::BindGroup,
        blit_pipeline: wgpu::RenderPipeline,
        blit_bg: wgpu::BindGroup,
    }

    pub struct WebGpuRenderer {
        #[cfg(target_arch = "wasm32")]
        surface: wgpu::Surface<'static>,
        #[cfg(target_arch = "wasm32")]
        config: wgpu::SurfaceConfiguration,
        #[cfg(not(target_arch = "wasm32"))]
        headless_tex: wgpu::Texture,
        #[cfg(not(target_arch = "wasm32"))]
        headless_view: wgpu::TextureView,
        #[cfg(not(target_arch = "wasm32"))]
        headless_readback_buf: wgpu::Buffer,
        #[cfg(not(target_arch = "wasm32"))]
        headless_padded_bpr: u32,
        #[cfg(not(target_arch = "wasm32"))]
        adapter_name: String,
        #[cfg(not(target_arch = "wasm32"))]
        adapter_driver: String,
        #[cfg(not(target_arch = "wasm32"))]
        bench_gpu: HeadlessBenchGpu,
        #[cfg(feature = "desktop")]
        desktop_instance: Option<wgpu::Instance>,
        #[cfg(feature = "desktop")]
        desktop_surface: Option<(wgpu::Surface<'static>, wgpu::SurfaceConfiguration)>,
        device: wgpu::Device,
        queue: wgpu::Queue,
        width: u32,
        height: u32,
        adapter_max_buffer_size: u64,

        // Buffers
        frame_buf: wgpu::Buffer,
        star_buf: wgpu::Buffer,
        planet_buf: wgpu::Buffer,
        moon_buf: wgpu::Buffer,
        material_buf: wgpu::Buffer,
        uploaded_material_seed: Option<u64>,
        level_meta_buf: wgpu::Buffer,
        page_grid_buf: wgpu::Buffer,
        sub_page_buf: wgpu::Buffer,
        l1_rails_buf: wgpu::Buffer,
        l2_rails_buf: wgpu::Buffer,
        #[allow(dead_code)]
        active_sub_list_buf: wgpu::Buffer,
        rail_state_buf: wgpu::Buffer,
        l2_rails_indirect_buf: wgpu::Buffer,
        #[allow(dead_code)]
        sub_page_free_stack_buf: wgpu::Buffer,
        #[allow(dead_code)]
        sub_page_meta_buf: wgpu::Buffer,
        #[allow(dead_code)]
        reclaim_sub_queue_buf: wgpu::Buffer,
        #[allow(dead_code)]
        sub_page_job_buf: wgpu::Buffer,
        demand_buf: wgpu::Buffer,
        #[allow(dead_code)]
        free_stack_buf: wgpu::Buffer,
        alloc_state_buf: wgpu::Buffer,
        #[allow(dead_code)]
        brick_job_buf: wgpu::Buffer,
        classify_params_buf: wgpu::Buffer,
        rail_params_buf: wgpu::Buffer,
        reclaim_task_buf: wgpu::Buffer,
        reclaim_sub_indirect_buf: wgpu::Buffer,
        classify_sub_indirect_buf: wgpu::Buffer,
        bake_indirect_buf: wgpu::Buffer,
        #[allow(dead_code)]
        tail_queue_buf: wgpu::Buffer,
        tail_state_buf: wgpu::Buffer,
        #[cfg(not(target_arch = "wasm32"))]
        tail_state_readback_buf: wgpu::Buffer,
        tail_indirect_buf: wgpu::Buffer,
        #[allow(dead_code)]
        gbuf_buf: wgpu::Buffer,
        #[allow(dead_code)]
        brick_bake_frame_buf: wgpu::Buffer,
        #[allow(dead_code)]
        surface_payload_buf: wgpu::Buffer,
        #[allow(dead_code)]
        slab_free_stack_buf: wgpu::Buffer,
        stats_readback_buf: Arc<wgpu::Buffer>,
        stats_in_flight: Arc<AtomicBool>,
        stats_result: Arc<Mutex<Option<[u32; 4]>>>,
        rail_bake_dirty: Arc<AtomicBool>,
        last_seen_baked: Arc<AtomicU32>,
        last_seen_freed: Arc<AtomicU32>,

        // Textures & Samplers
        #[allow(dead_code)]
        brick_occ_tex: wgpu::Texture,
        #[allow(dead_code)]
        brick_occ_view: wgpu::TextureView,
        #[allow(dead_code)]
        brick_meta_tex: wgpu::Texture,
        #[allow(dead_code)]
        brick_meta_view: wgpu::TextureView,
        #[allow(dead_code)]
        prepass_tex: wgpu::Texture,
        prepass_view: wgpu::TextureView,
        #[allow(dead_code)]
        hdr_tex: wgpu::Texture,
        hdr_view: wgpu::TextureView,
        #[allow(dead_code)]
        bloom_a_tex: wgpu::Texture,
        bloom_a_view: wgpu::TextureView,
        #[allow(dead_code)]
        bloom_b_tex: wgpu::Texture,
        bloom_b_view: wgpu::TextureView,
        #[allow(dead_code)]
        linear_sampler: wgpu::Sampler,

        // Bind Group Layouts (shared across Wavefront Pass 4 march & shade compute shaders)
        #[allow(dead_code)]
        raymarch_bgl0: wgpu::BindGroupLayout,
        #[allow(dead_code)]
        raymarch_march_bgl1: wgpu::BindGroupLayout,
        #[allow(dead_code)]
        raymarch_shade_bgl1: wgpu::BindGroupLayout,

        // Pipelines
        reset_alloc_pipeline: wgpu::ComputePipeline,
        prepare_frame_pipeline: wgpu::ComputePipeline,
        reclaim_pages_pipeline: wgpu::ComputePipeline,
        clear_reclaimed_l1_rails_pipeline: wgpu::ComputePipeline,
        evict_offscreen_pipeline: wgpu::ComputePipeline,
        prepare_reclaim_sub_indirect_pipeline: wgpu::ComputePipeline,
        reclaim_sub_pages_pipeline: wgpu::ComputePipeline,
        clear_reclaimed_l2_rails_pipeline: wgpu::ComputePipeline,
        prepare_caps_pipeline: wgpu::ComputePipeline,
        classify_pages_pipeline: wgpu::ComputePipeline,
        alloc_demand_pages_pipeline: wgpu::ComputePipeline,
        alloc_demand_bricks_pipeline: wgpu::ComputePipeline,
        prepare_sub_classify_indirect_pipeline: wgpu::ComputePipeline,
        classify_sub_pages_pipeline: wgpu::ComputePipeline,
        prepare_bake_indirect_pipeline: wgpu::ComputePipeline,
        bake_brick_pipeline: wgpu::ComputePipeline,
        build_active_sub_pages_pipeline: wgpu::ComputePipeline,
        prepare_l2_rails_indirect_pipeline: wgpu::ComputePipeline,
        propagate_l1_rails_pipeline: wgpu::ComputePipeline,
        propagate_l2_rails_pipeline: wgpu::ComputePipeline,
        prepass_pipeline: wgpu::RenderPipeline,
        raymarch_primary_pipeline: wgpu::ComputePipeline,
        raymarch_primary_slim_pipeline: wgpu::ComputePipeline,
        prepare_tail_indirect_pipeline: wgpu::ComputePipeline,
        prepare_analytic_tail_indirect_pipeline: wgpu::ComputePipeline,
        raymarch_tail_pipeline: wgpu::ComputePipeline,
        raymarch_tail_slim_pipeline: wgpu::ComputePipeline,
        raymarch_tail_analytic_pipeline: wgpu::ComputePipeline,
        raymarch_shade_pipeline: wgpu::ComputePipeline,
        subpixel_pipeline: wgpu::RenderPipeline,
        bloom_h_pipeline: wgpu::RenderPipeline,
        bloom_v_pipeline: wgpu::RenderPipeline,
        composite_pipeline: wgpu::RenderPipeline,

        // Bind Groups
        reset_alloc_bg: wgpu::BindGroup,
        prepare_frame_bg: wgpu::BindGroup,
        reclaim_pages_bg: wgpu::BindGroup,
        clear_reclaimed_l1_rails_bg: wgpu::BindGroup,
        evict_offscreen_bg: wgpu::BindGroup,
        prepare_reclaim_sub_indirect_bg: wgpu::BindGroup,
        reclaim_sub_pages_bg: wgpu::BindGroup,
        clear_reclaimed_l2_rails_bg: wgpu::BindGroup,
        prepare_caps_bg: wgpu::BindGroup,
        classify_pages_bg: wgpu::BindGroup,
        alloc_demand_pages_bg: wgpu::BindGroup,
        alloc_demand_bricks_bg: wgpu::BindGroup,
        prepare_sub_classify_indirect_bg: wgpu::BindGroup,
        classify_sub_pages_bg: wgpu::BindGroup,
        prepare_bake_indirect_bg: wgpu::BindGroup,
        bake_brick_bg: wgpu::BindGroup,
        build_active_sub_pages_bg: wgpu::BindGroup,
        prepare_l2_rails_indirect_bg: wgpu::BindGroup,
        propagate_l1_rails_bg: wgpu::BindGroup,
        propagate_l2_rails_bg: wgpu::BindGroup,
        prepass_bg: wgpu::BindGroup,
        raymarch_bg0: wgpu::BindGroup,
        raymarch_march_bg1: wgpu::BindGroup,
        raymarch_shade_bg1: wgpu::BindGroup,
        prepare_tail_bg: wgpu::BindGroup,
        prepare_analytic_tail_bg: wgpu::BindGroup,
        subpixel_bg: wgpu::BindGroup,
        bloom_h_bg: wgpu::BindGroup,
        bloom_v_bg: wgpu::BindGroup,
        composite_bg: wgpu::BindGroup,

        level_to_rail_slot: [Option<u8>; CLIPMAP_LEVELS],
        rail_slot_owner: [Option<u8>; MAX_ACTIVE_LEVELS],
        rail_iterations: u32,
        rail_level_budget: [u16; CLIPMAP_LEVELS],
        prev_active_levels_mask: u64,
        raymarch_ablation_mask: u32,
        freeze_rails: bool,

        #[cfg(feature = "debug_vis")]
        debug: DebugGpuResources,
    }

    impl WebGpuRenderer {
        #[cfg(target_arch = "wasm32")]
        pub async fn new(
            canvas: web_sys::HtmlCanvasElement,
            width: u32,
            height: u32,
        ) -> Result<Self, String> {
            let width = width.max(64);
            let height = height.max(64);
            canvas.set_width(width);
            canvas.set_height(height);

            let instance =
                wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
            let surface = instance
                .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
                .map_err(|e| format!("Failed to create WebGPU surface: {e:?}"))?;

            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: Some(&surface),
                    force_fallback_adapter: false,
                    ..Default::default()
                })
                .await
                .map_err(|e| format!("WebGPU adapter unavailable in this browser: {e:?}"))?;

            #[allow(unused_mut)]
            let mut req_features = wgpu::Features::empty();
            #[cfg(feature = "debug_vis")]
            if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
                req_features |= wgpu::Features::TIMESTAMP_QUERY;
            }

            let adapter_limits = adapter.limits();
            let adapter_max_buffer_size = adapter_limits.max_buffer_size;
            let mut required_limits =
                wgpu::Limits::defaults().using_resolution(adapter_limits.clone());
            // Dawn allocates a staging buffer matching the 3D brick atlas (1.875 GiB for 512x512x1920 rgba8snorm)
            // during lazy zero-init, so raise max_buffer_size up to what the adapter supports (capped at 2 GiB).
            required_limits.max_buffer_size = required_limits
                .max_buffer_size
                .max(adapter_limits.max_buffer_size.min(2 * 1024 * 1024 * 1024));
            required_limits.max_storage_buffer_binding_size = required_limits
                .max_storage_buffer_binding_size
                .max(
                    adapter_limits
                        .max_storage_buffer_binding_size
                        .min(2 * 1024 * 1024 * 1024 - 4),
                );

            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("SolarSDF WebGPU Device"),
                    required_features: req_features,
                    required_limits,
                    ..Default::default()
                })
                .await
                .map_err(|e| format!("Failed to request WebGPU device: {e:?}"))?;

            let caps = surface.get_capabilities(&adapter);
            // Prefer non-sRGB swapchain format since fs_composite applies ACES + gamma explicitly
            let format = caps
                .formats
                .iter()
                .copied()
                .find(|f| {
                    !matches!(
                        f,
                        wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba8UnormSrgb
                    )
                })
                .unwrap_or(caps.formats[0]);

            let config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format,
                color_space: wgpu::SurfaceColorSpace::Auto,
                width,
                height,
                present_mode: wgpu::PresentMode::Fifo,
                alpha_mode: caps.alpha_modes[0],
                view_formats: vec![],
                desired_maximum_frame_latency: 2,
            };
            surface.configure(&device, &config);

            Self::init_common(device, queue, format, req_features, width, height, adapter_max_buffer_size, surface, config)
        }

        #[cfg(not(target_arch = "wasm32"))]
        pub async fn new_headless(width: u32, height: u32) -> Result<Self, String> {
            let width = width.max(64);
            let height = height.max(64);
            let instance =
                wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    ..Default::default()
                })
                .await
                .map_err(|e| format!("Native GPU adapter unavailable: {e:?}"))?;

            let info = adapter.get_info();
            let adapter_name = format!("{} ({:?})", info.name, info.backend);
            let adapter_driver = if info.driver_info.is_empty() {
                info.driver.clone()
            } else {
                format!("{} ({})", info.driver, info.driver_info)
            };

            #[allow(unused_mut)]
            let mut req_features = wgpu::Features::empty();
            #[cfg(feature = "debug_vis")]
            if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
                req_features |= wgpu::Features::TIMESTAMP_QUERY;
            }

            let adapter_limits = adapter.limits();
            let adapter_max_buffer_size = adapter_limits.max_buffer_size;
            let mut required_limits =
                wgpu::Limits::defaults().using_resolution(adapter_limits.clone());
            required_limits.max_buffer_size = required_limits
                .max_buffer_size
                .max(adapter_limits.max_buffer_size.min(2 * 1024 * 1024 * 1024));
            required_limits.max_storage_buffer_binding_size = required_limits
                .max_storage_buffer_binding_size
                .max(
                    adapter_limits
                        .max_storage_buffer_binding_size
                        .min(2 * 1024 * 1024 * 1024 - 4),
                );

            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("SolarSDF Headless Bench Device"),
                    required_features: req_features,
                    required_limits,
                    ..Default::default()
                })
                .await
                .map_err(|e| format!("Failed to request native GPU device: {e:?}"))?;

            let format = wgpu::TextureFormat::Rgba8Unorm;
            let headless_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("HeadlessSwapTarget"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let headless_view = headless_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let unpadded_bpr = width * 4;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let headless_padded_bpr = unpadded_bpr.div_ceil(align) * align;
            let headless_readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("HeadlessFrameReadbackBuf"),
                size: (headless_padded_bpr as u64) * (height as u64),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            Self::init_common(
                device,
                queue,
                format,
                req_features,
                width,
                height,
                adapter_max_buffer_size,
                headless_tex,
                headless_view,
                headless_readback_buf,
                headless_padded_bpr,
                adapter_name,
                adapter_driver,
            )
        }

        #[cfg(feature = "desktop")]
        pub async fn new_window(
            window: Arc<winit::window::Window>,
            width: u32,
            height: u32,
        ) -> Result<Self, String> {
            let width = width.max(64);
            let height = height.max(64);
            let instance =
                wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
            let surface = instance
                .create_surface(window)
                .map_err(|e| format!("Failed to create native window surface: {e:?}"))?;

            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: Some(&surface),
                    force_fallback_adapter: false,
                    ..Default::default()
                })
                .await
                .map_err(|e| format!("Native GPU adapter unavailable: {e:?}"))?;

            let info = adapter.get_info();
            let adapter_name = format!("{} ({:?})", info.name, info.backend);
            let adapter_driver = if info.driver_info.is_empty() {
                info.driver.clone()
            } else {
                format!("{} ({})", info.driver, info.driver_info)
            };

            #[allow(unused_mut)]
            let mut req_features = wgpu::Features::empty();
            #[cfg(feature = "debug_vis")]
            if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
                req_features |= wgpu::Features::TIMESTAMP_QUERY;
            }

            let adapter_limits = adapter.limits();
            let adapter_max_buffer_size = adapter_limits.max_buffer_size;
            let mut required_limits =
                wgpu::Limits::defaults().using_resolution(adapter_limits.clone());
            required_limits.max_buffer_size = required_limits
                .max_buffer_size
                .max(adapter_limits.max_buffer_size.min(2 * 1024 * 1024 * 1024));
            required_limits.max_storage_buffer_binding_size = required_limits
                .max_storage_buffer_binding_size
                .max(
                    adapter_limits
                        .max_storage_buffer_binding_size
                        .min(2 * 1024 * 1024 * 1024 - 4),
                );

            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("SolarSDF Desktop Device"),
                    required_features: req_features,
                    required_limits,
                    ..Default::default()
                })
                .await
                .map_err(|e| format!("Failed to request native GPU device: {e:?}"))?;

            let caps = surface.get_capabilities(&adapter);
            // Prefer non-sRGB swapchain format since fs_composite applies ACES + gamma explicitly
            let format = caps
                .formats
                .iter()
                .copied()
                .find(|f| {
                    !matches!(
                        f,
                        wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba8UnormSrgb
                    )
                })
                .unwrap_or(caps.formats[0]);

            let config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format,
                color_space: wgpu::SurfaceColorSpace::Auto,
                width,
                height,
                present_mode: wgpu::PresentMode::Fifo,
                alpha_mode: caps.alpha_modes[0],
                view_formats: vec![],
                desired_maximum_frame_latency: 2,
            };
            surface.configure(&device, &config);

            // Minimal unused fallback target so init_common signature stays unchanged.
            let headless_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("DesktopFallbackTarget"),
                size: wgpu::Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let headless_view = headless_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let headless_readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("DesktopFallbackReadback"),
                size: 256 * 64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            let mut renderer = Self::init_common(
                device,
                queue,
                format,
                req_features,
                width,
                height,
                adapter_max_buffer_size,
                headless_tex,
                headless_view,
                headless_readback_buf,
                256,
                adapter_name,
                adapter_driver,
            )?;
            renderer.desktop_instance = Some(instance);
            renderer.desktop_surface = Some((surface, config));
            Ok(renderer)
        }

        #[allow(clippy::too_many_arguments)]
        fn init_common(
            device: wgpu::Device,
            queue: wgpu::Queue,
            format: wgpu::TextureFormat,
            #[allow(unused_variables)] req_features: wgpu::Features,
            width: u32,
            height: u32,
            adapter_max_buffer_size: u64,
            #[cfg(target_arch = "wasm32")] surface: wgpu::Surface<'static>,
            #[cfg(target_arch = "wasm32")] config: wgpu::SurfaceConfiguration,
            #[cfg(not(target_arch = "wasm32"))] headless_tex: wgpu::Texture,
            #[cfg(not(target_arch = "wasm32"))] headless_view: wgpu::TextureView,
            #[cfg(not(target_arch = "wasm32"))] headless_readback_buf: wgpu::Buffer,
            #[cfg(not(target_arch = "wasm32"))] headless_padded_bpr: u32,
            #[cfg(not(target_arch = "wasm32"))] adapter_name: String,
            #[cfg(not(target_arch = "wasm32"))] adapter_driver: String,
        ) -> Result<Self, String> {
            device.on_uncaptured_error(Arc::new(|err| {
                #[cfg(target_arch = "wasm32")]
                web_sys::console::error_1(&wasm_bindgen::JsValue::from_str(&format!(
                    "[WebGPU uncaptured error] {err}"
                )));
                #[cfg(not(target_arch = "wasm32"))]
                eprintln!("[GPU uncaptured error] {err}");
            }));
            device.set_device_lost_callback(|reason, msg| {
                #[cfg(target_arch = "wasm32")]
                web_sys::console::error_1(&wasm_bindgen::JsValue::from_str(&format!(
                    "[WebGPU device lost] {reason:?}: {msg}"
                )));
                #[cfg(not(target_arch = "wasm32"))]
                eprintln!("[GPU device lost] {reason:?}: {msg}");
            });

            // --- Allocate GPU Buffers (Spec §4) ---
            let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("FrameUniforms"),
                size: std::mem::size_of::<FrameUniformsGpu>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let star_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("StarsBuffer"),
                size: (MAX_STARS_GPU * std::mem::size_of::<StarGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let planet_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("PlanetsBuffer"),
                size: (MAX_PLANETS_GPU * std::mem::size_of::<BodyGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let moon_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("MoonsBuffer"),
                size: (MAX_MOONS_GPU * std::mem::size_of::<BodyGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let material_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("MaterialPbrLutBuffer"),
                size: (TOTAL_MATERIALS_GPU * std::mem::size_of::<MaterialPbrGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let level_meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("LevelMetaBuffer"),
                size: (CLIPMAP_LEVELS * std::mem::size_of::<LevelMetaGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            // L1 Macro-Page Tables: 54 levels x 64^3 u32 = 54.0 MB VRAM (zeroed = GPU_PAGE_UNINIT)
            let page_grid_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ClipmapPageGrids54x64"),
                size: (CLIPMAP_LEVELS * PAGE_SLOTS_PER_LEVEL * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            // L2 Sparse Sub-Page Pool: 32,768 x 8^3 u32 = 64.0 MB VRAM (zeroed = GPU_CELL_UNINIT)
            let sub_page_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ClipmapSubPagesPool"),
                size: (MAX_SUB_PAGES as usize * SUB_PAGE_SLOTS * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            // 26-Direction Cone-Safe Direction-Major 4-bit SoA Rail Buffers (4x4x4 swizzled, single-buffer Gauss-Seidel):
            //   L1: 26 planes x 24 active slots x 32,768 u32 = 78.0 MiB (down from 540 MiB!)
            //   L2: 26 planes x 32,768 sub-pages x 64 u32    = 208.0 MiB (down from 896 MiB!)
            let l1_rail_bytes = (NUM_RAIL_DIRS
                * L1_RAIL_SLOTS
                * L1_RAIL_WORDS_PER_SLOT
                * std::mem::size_of::<u32>()) as u64;
            let l1_rails_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("L1RailsSoA4Bit"),
                size: l1_rail_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let l2_rail_bytes = (NUM_RAIL_DIRS
                * MAX_SUB_PAGES as usize
                * L2_RAIL_WORDS_PER_SUB
                * std::mem::size_of::<u32>()) as u64;
            let l2_rails_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("L2RailsSoA4Bit"),
                size: l2_rail_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            #[cfg(not(target_arch = "wasm32"))]
            eprintln!(
                "[Rails] Direction-Major 4-bit SoA: L1={:.1} MiB ({}-slot pool) + L2={:.1} MiB = {:.1} MiB",
                (l1_rail_bytes as f64) / (1024.0 * 1024.0),
                L1_RAIL_SLOTS,
                (l2_rail_bytes as f64) / (1024.0 * 1024.0),
                ((l1_rail_bytes + l2_rail_bytes) as f64) / (1024.0 * 1024.0),
            );
            let active_sub_list_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RailActiveSubListBuf"),
                size: (MAX_SUB_PAGES as usize * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let rail_state_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RailStateAtomicBuf"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let l2_rails_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("L2RailsIndirectDispatchBuf"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
                mapped_at_creation: false,
            });
            let rail_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RailParamsUniformBuf"),
                size: std::mem::size_of::<RailParamsGpu>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let sub_page_free_stack_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("SubPageFreeStack"),
                size: (MAX_SUB_PAGES as usize * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let sub_page_meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("SubPageMetaBuf"),
                size: (MAX_SUB_PAGES as usize * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let reclaim_sub_queue_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ReclaimSubQueueBuf"),
                size: (MAX_SUB_PAGES as usize * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let sub_page_job_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("SubPageClassifyJobs"),
                size: (MAX_DEMAND_PAGES * std::mem::size_of::<SubPageJobGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let demand_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RayGuidedDemandBuf"),
                size: (DEMAND_BUF_U32S * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let free_stack_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BrickAtlasFreeStack"),
                size: (ATLAS_MAX_BRICKS as usize * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let alloc_state_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ClipmapAllocState"),
                size: (ALLOC_STATE_U32S * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let brick_job_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("DirtyBrickJobs"),
                size: (MAX_BRICKS_PER_FRAME * std::mem::size_of::<BrickJobGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let classify_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ClassifyParamsUniform"),
                size: std::mem::size_of::<ClassifyParamsGpu>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let reclaim_task_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ReclaimTasksBuffer"),
                size: (CLIPMAP_LEVELS * std::mem::size_of::<ReclaimTaskGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let reclaim_sub_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ReclaimSubIndirectDispatchBuf"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
                mapped_at_creation: false,
            });
            let classify_sub_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ClassifySubIndirectDispatchBuf"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
                mapped_at_creation: false,
            });
            let bake_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BakeIndirectDispatchBuf"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
                mapped_at_creation: false,
            });
            let tail_queue_buf = Self::create_tail_queue_buffer(&device, width, height);
            let tail_state_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RaymarchTailStateBuf"),
                size: 64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            #[cfg(not(target_arch = "wasm32"))]
            let tail_state_readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RaymarchTailStateReadback"),
                size: 64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let tail_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RaymarchTailIndirectBuf"),
                size: 32,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
                mapped_at_creation: false,
            });
            let gbuf_buf = Self::create_gbuf_buffer(&device, width, height);
            let brick_bake_frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BrickBakeFrameTracker"),
                size: (ATLAS_MAX_BRICKS as usize * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            // 2-tier lock-free GPU surface payload slab pool:
            //   524,288 x 128 u32 small slabs (256 MiB) + 65,536 x 512 u32 large slabs (128 MiB) = 384.0 MiB
            let surface_payload_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("SurfacePayloadSlabPool"),
                size: SURFACE_PAYLOAD_WORDS * std::mem::size_of::<u32>() as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let slab_free_stack_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("SurfaceSlabFreeStack"),
                size: SLAB_FREE_STACK_WORDS * std::mem::size_of::<u32>() as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let stats_readback_buf = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ClipmapStatsReadback"),
                size: STATS_READBACK_BYTES,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));

            // Core-WebGPU Rgba32Uint 2D Bitmask Occupancy (60 MiB) + 4x4x4 Mip & Slab Meta (15 MiB):
            #[cfg(feature = "debug_vis")]
            let occ_usage = wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC;
            #[cfg(not(feature = "debug_vis"))]
            let occ_usage =
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING;

            #[cfg(not(target_arch = "wasm32"))]
            {
                let occ_mib = (BRICK_OCC_TEX_WIDTH as f64 * BRICK_OCC_TEX_HEIGHT as f64 * 16.0)
                    / (1024.0 * 1024.0);
                let meta_mib = (BRICK_META_TEX_WIDTH as f64 * BRICK_META_TEX_HEIGHT as f64 * 16.0)
                    / (1024.0 * 1024.0);
                let pay_mib = (SURFACE_PAYLOAD_WORDS as f64 * 4.0) / (1024.0 * 1024.0);
                let stk_mib = (SLAB_FREE_STACK_WORDS as f64 * 4.0) / (1024.0 * 1024.0);
                eprintln!(
                    "[Atlas] bitmask_occ={occ_mib:.1} MiB + mip_meta={meta_mib:.1} MiB + surface_payload={pay_mib:.1} MiB + slab_free_stack={stk_mib:.2} MiB (total={:.2} MiB)",
                    occ_mib + meta_mib + pay_mib + stk_mib
                );
            }

            #[cfg(not(target_arch = "wasm32"))]
            let oom_guard = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let brick_occ_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("BrickOccupancyBitmask2D"),
                size: wgpu::Extent3d {
                    width: BRICK_OCC_TEX_WIDTH,
                    height: BRICK_OCC_TEX_HEIGHT,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Uint,
                usage: occ_usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(err) = pollster::block_on(oom_guard.pop()) {
                return Err(format!("Out of GPU memory allocating BrickOccupancyBitmask2D: {err}"));
            }
            let brick_occ_view =
                brick_occ_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let brick_meta_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("BrickMipAndSlabMeta2D"),
                size: wgpu::Extent3d {
                    width: BRICK_META_TEX_WIDTH,
                    height: BRICK_META_TEX_HEIGHT,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Uint,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let brick_meta_view =
                brick_meta_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("Linear2DSampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            });

            let (prepass_tex, prepass_view) = Self::create_prepass_target(&device, width, height);
            let (hdr_tex, hdr_view, bloom_a_tex, bloom_a_view, bloom_b_tex, bloom_b_view) =
                Self::create_hdr_targets(&device, width, height);

            // --- Compile WGSL Modules ---
            let create_shader = |label: &str, src: String| -> wgpu::ShaderModule {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
                    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some(label),
                        source: wgpu::ShaderSource::Wgsl(src.as_str().into()),
                    });
                    if let Some(err) = pollster::block_on(guard.pop()) {
                        let info = pollster::block_on(module.get_compilation_info());
                        let lines: Vec<&str> = src.lines().collect();
                        for m in &info.messages {
                            eprintln!("[WGSL {label}] {:?} {:?}: {}", m.message_type, m.location, m.message);
                            if let Some(loc) = m.location {
                                let ln = loc.line_number as usize;
                                let start = ln.saturating_sub(3).max(1);
                                let end = (ln + 2).min(lines.len());
                                for i in start..=end {
                                    eprintln!("  {i:>5}: {}", lines[i - 1]);
                                }
                            }
                        }
                        panic!("Shader {label} compilation failed: {err}");
                    }
                    module
                }
                #[cfg(target_arch = "wasm32")]
                {
                    device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some(label),
                        source: wgpu::ShaderSource::Wgsl(src.into()),
                    })
                }
            };
            let bake_src = format!("{SDF_WGSL}\n{BAKE_BRICK_WGSL}");
            let raymarch_src = format!("{SDF_WGSL}\n{RAYMARCH_WGSL}");
            let subpixel_src = format!("{SDF_WGSL}\n{SUBPIXEL_WGSL}");

            let bake_module = create_shader("BakeBrickShader", bake_src);
            let rails_module = create_shader("RailsShader", RAILS_WGSL.to_string());
            let raymarch_module = create_shader("RaymarchShader", raymarch_src);
            let raymarch_primary_slim_module = create_shader(
                "RaymarchPrimarySlimShader",
                RAYMARCH_PRIMARY_SLIM_WGSL.to_string(),
            );
            let prepare_tail_module =
                create_shader("PrepareTailIndirectShader", PREPARE_TAIL_WGSL.to_string());
            let subpixel_module = create_shader("SubpixelBloomShader", subpixel_src);

            // --- Pipelines (NO depth buffer anywhere, Spec §1 & §5) ---
            let make_compute = |label: &str, entry: &str| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: None,
                    module: &bake_module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            let make_rail_compute = |label: &str, entry: &str| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: None,
                    module: &rails_module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            let reset_alloc_pipeline = make_compute("ResetAllocatorPipeline", "reset_allocator");
            let prepare_frame_pipeline = make_compute("PrepareFramePipeline", "prepare_frame");
            let reclaim_pages_pipeline = make_compute("ReclaimPagesPipeline", "reclaim_pages");
            let clear_reclaimed_l1_rails_pipeline = make_rail_compute(
                "ClearReclaimedL1RailsPipeline",
                "clear_reclaimed_l1_rails",
            );
            let evict_offscreen_pipeline =
                make_compute("EvictOffscreenPipeline", "evict_offscreen_sub_pages");
            let prepare_reclaim_sub_indirect_pipeline = make_compute(
                "PrepareReclaimSubIndirectPipeline",
                "prepare_reclaim_sub_indirect",
            );
            let reclaim_sub_pages_pipeline =
                make_compute("ReclaimSubPagesPipeline", "reclaim_sub_pages");
            let clear_reclaimed_l2_rails_pipeline = make_rail_compute(
                "ClearReclaimedL2RailsPipeline",
                "clear_reclaimed_l2_rails",
            );
            let prepare_caps_pipeline = make_compute("PrepareCapsPipeline", "prepare_caps");
            let classify_pages_pipeline = make_compute("ClassifyPagesPipeline", "classify_pages");
            let alloc_demand_pages_pipeline =
                make_compute("AllocDemandPagesPipeline", "alloc_demand_pages");
            let alloc_demand_bricks_pipeline =
                make_compute("AllocDemandBricksPipeline", "alloc_demand_bricks");
            let prepare_sub_classify_indirect_pipeline = make_compute(
                "PrepareSubClassifyIndirectPipeline",
                "prepare_sub_classify_indirect",
            );
            let classify_sub_pages_pipeline =
                make_compute("ClassifySubPagesPipeline", "classify_sub_pages");
            let prepare_bake_indirect_pipeline =
                make_compute("PrepareBakeIndirectPipeline", "prepare_bake_indirect");
            let bake_brick_pipeline = make_compute("BakeBricksPipeline", "bake_bricks");
            let build_active_sub_pages_pipeline = make_rail_compute(
                "BuildActiveSubPagesPipeline",
                "build_active_sub_pages",
            );
            let prepare_l2_rails_indirect_pipeline = make_rail_compute(
                "PrepareL2RailsIndirectPipeline",
                "prepare_l2_rails_indirect",
            );
            let propagate_l1_rails_pipeline =
                make_rail_compute("PropagateL1RailsPipeline", "propagate_l1_rails");
            let propagate_l2_rails_pipeline =
                make_rail_compute("PropagateL2RailsPipeline", "propagate_l2_rails");

            let prepass_pipeline =
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("DepthPrepassSlimPipeline"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &raymarch_primary_slim_module,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &raymarch_primary_slim_module,
                        entry_point: Some("fs_prepass_slim"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::R32Float,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                });

            let raymarch_bgl0 =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("RaymarchComputeBGL0"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 4,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 5,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 6,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Uint,
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 7,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Uint,
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 8,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 10,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 11,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 12,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                    ],
                });

            let raymarch_march_bgl1 =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("RaymarchMarchBGL1"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                    ],
                });

            let raymarch_shade_bgl1 =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("RaymarchShadeBGL1"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 4,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::StorageTexture {
                                access: wgpu::StorageTextureAccess::WriteOnly,
                                format: wgpu::TextureFormat::Rgba16Float,
                                view_dimension: wgpu::TextureViewDimension::D2,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 5,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 6,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                    ],
                });

            let raymarch_march_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("RaymarchMarchPipelineLayout"),
                    bind_group_layouts: &[Some(&raymarch_bgl0), Some(&raymarch_march_bgl1)],
                    immediate_size: 0,
                });

            let raymarch_shade_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("RaymarchShadePipelineLayout"),
                    bind_group_layouts: &[Some(&raymarch_bgl0), Some(&raymarch_shade_bgl1)],
                    immediate_size: 0,
                });

            let raymarch_primary_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("RaymarchPrimaryComputePipeline"),
                    layout: Some(&raymarch_march_layout),
                    module: &raymarch_module,
                    entry_point: Some("cs_raymarch_primary"),
                    compilation_options: Default::default(),
                    cache: None,
                });

            let raymarch_primary_slim_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("RaymarchPrimarySlimComputePipeline"),
                    layout: Some(&raymarch_march_layout),
                    module: &raymarch_primary_slim_module,
                    entry_point: Some("cs_raymarch_primary_slim"),
                    compilation_options: Default::default(),
                    cache: None,
                });

            let prepare_tail_indirect_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("PrepareTailIndirectPipeline"),
                    layout: None,
                    module: &prepare_tail_module,
                    entry_point: Some("cs_prepare_tail_indirect"),
                    compilation_options: Default::default(),
                    cache: None,
                });

            let prepare_analytic_tail_indirect_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("PrepareAnalyticTailIndirectPipeline"),
                    layout: None,
                    module: &prepare_tail_module,
                    entry_point: Some("cs_prepare_analytic_tail_indirect"),
                    compilation_options: Default::default(),
                    cache: None,
                });

            let raymarch_tail_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("RaymarchTailComputePipeline"),
                    layout: Some(&raymarch_march_layout),
                    module: &raymarch_module,
                    entry_point: Some("cs_raymarch_tail"),
                    compilation_options: Default::default(),
                    cache: None,
                });

            let raymarch_tail_slim_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("RaymarchTailSlimComputePipeline"),
                    layout: Some(&raymarch_march_layout),
                    module: &raymarch_primary_slim_module,
                    entry_point: Some("cs_raymarch_tail_slim"),
                    compilation_options: Default::default(),
                    cache: None,
                });

            let raymarch_tail_analytic_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("RaymarchTailAnalyticComputePipeline"),
                    layout: Some(&raymarch_march_layout),
                    module: &raymarch_module,
                    entry_point: Some("cs_raymarch_tail_analytic"),
                    compilation_options: Default::default(),
                    cache: None,
                });

            let raymarch_shade_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("RaymarchShadeComputePipeline"),
                    layout: Some(&raymarch_shade_layout),
                    module: &raymarch_module,
                    entry_point: Some("cs_raymarch_shade"),
                    compilation_options: Default::default(),
                    cache: None,
                });

            let subpixel_pipeline =
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("SubpixelDotPipeline"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &subpixel_module,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &subpixel_module,
                        entry_point: Some("fs_subpixel_dots"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba16Float,
                            blend: Some(wgpu::BlendState {
                                color: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::One,
                                    dst_factor: wgpu::BlendFactor::One,
                                    operation: wgpu::BlendOperation::Add,
                                },
                                alpha: wgpu::BlendComponent::OVER,
                            }),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                });

            let bloom_h_pipeline =
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("BloomHPipeline"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &subpixel_module,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &subpixel_module,
                        entry_point: Some("fs_bloom_h"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba16Float,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                });

            let bloom_v_pipeline =
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("BloomVPipeline"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &subpixel_module,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &subpixel_module,
                        entry_point: Some("fs_bloom_v"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba16Float,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                });

            let composite_pipeline =
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("CompositePipeline"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &subpixel_module,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &subpixel_module,
                        entry_point: Some("fs_composite"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                });

            // --- Bind Groups ---
            let reset_alloc_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ResetAllocatorBG"),
                layout: &reset_alloc_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: free_stack_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: alloc_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: sub_page_free_stack_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: sub_page_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 24,
                        resource: slab_free_stack_buf.as_entire_binding(),
                    },
                ],
            });

            let prepare_frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("PrepareFrameBG"),
                layout: &prepare_frame_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: alloc_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: classify_params_buf.as_entire_binding(),
                    },
                ],
            });

            let reclaim_pages_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ReclaimPagesBG"),
                layout: &reclaim_pages_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: page_grid_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: alloc_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: classify_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: reclaim_task_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: sub_page_free_stack_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: sub_page_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 16,
                        resource: reclaim_sub_queue_buf.as_entire_binding(),
                    },
                ],
            });

            let evict_offscreen_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("EvictOffscreenBG"),
                layout: &evict_offscreen_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: frame_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: level_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: page_grid_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: alloc_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: classify_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: sub_page_free_stack_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: sub_page_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 16,
                        resource: reclaim_sub_queue_buf.as_entire_binding(),
                    },
                ],
            });

            let prepare_reclaim_sub_indirect_bg =
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("PrepareReclaimSubIndirectBG"),
                    layout: &prepare_reclaim_sub_indirect_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: alloc_state_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 19,
                            resource: reclaim_sub_indirect_buf.as_entire_binding(),
                        },
                    ],
                });

            let reclaim_sub_pages_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ReclaimSubPagesBG"),
                layout: &reclaim_sub_pages_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: free_stack_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: alloc_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: sub_page_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 16,
                        resource: reclaim_sub_queue_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 22,
                        resource: wgpu::BindingResource::TextureView(&brick_meta_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 24,
                        resource: slab_free_stack_buf.as_entire_binding(),
                    },
                ],
            });

            let prepare_caps_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("PrepareCapsBG"),
                layout: &prepare_caps_pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 6,
                    resource: alloc_state_buf.as_entire_binding(),
                }],
            });

            let classify_pages_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ClassifyPagesBG"),
                layout: &classify_pages_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: frame_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: planet_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: moon_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: level_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: page_grid_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: alloc_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: classify_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 18,
                        resource: demand_buf.as_entire_binding(),
                    },
                ],
            });

            let alloc_demand_pages_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("AllocDemandPagesBG"),
                layout: &alloc_demand_pages_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: level_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: page_grid_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: alloc_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: sub_page_free_stack_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: sub_page_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 17,
                        resource: sub_page_job_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 18,
                        resource: demand_buf.as_entire_binding(),
                    },
                ],
            });

            let alloc_demand_bricks_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("AllocDemandBricksBG"),
                layout: &alloc_demand_bricks_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: level_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: page_grid_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: free_stack_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: alloc_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: brick_job_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: sub_page_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: sub_page_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 18,
                        resource: demand_buf.as_entire_binding(),
                    },
                ],
            });

            let prepare_sub_classify_indirect_bg =
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("PrepareSubClassifyIndirectBG"),
                    layout: &prepare_sub_classify_indirect_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: alloc_state_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 20,
                            resource: classify_sub_indirect_buf.as_entire_binding(),
                        },
                    ],
                });

            let classify_sub_pages_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ClassifySubPagesBG"),
                layout: &classify_sub_pages_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: frame_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: planet_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: moon_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: level_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: free_stack_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: alloc_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: brick_job_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: sub_page_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 17,
                        resource: sub_page_job_buf.as_entire_binding(),
                    },
                ],
            });

            let prepare_bake_indirect_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("PrepareBakeIndirectBG"),
                layout: &prepare_bake_indirect_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: alloc_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: bake_indirect_buf.as_entire_binding(),
                    },
                ],
            });

            let bake_brick_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BakeBrickBG"),
                layout: &bake_brick_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: frame_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: planet_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: moon_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: free_stack_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: alloc_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: brick_job_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: classify_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::TextureView(&brick_occ_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: brick_bake_frame_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: sub_page_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 21,
                        resource: surface_payload_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 23,
                        resource: wgpu::BindingResource::TextureView(&brick_meta_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 24,
                        resource: slab_free_stack_buf.as_entire_binding(),
                    },
                ],
            });

            let prepass_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("DepthPrepassBG"),
                layout: &prepass_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: frame_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: planet_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: moon_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: level_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: page_grid_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(&brick_meta_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: sub_page_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: l1_rails_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: l2_rails_buf.as_entire_binding(),
                    },
                ],
            });

            let clear_reclaimed_l1_rails_bg =
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ClearReclaimedL1RailsBG"),
                    layout: &clear_reclaimed_l1_rails_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: level_meta_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: classify_params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: reclaim_task_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: l1_rails_buf.as_entire_binding(),
                        },
                    ],
                });
            let clear_reclaimed_l2_rails_bg =
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ClearReclaimedL2RailsBG"),
                    layout: &clear_reclaimed_l2_rails_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: reclaim_sub_queue_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 11,
                            resource: l2_rails_buf.as_entire_binding(),
                        },
                    ],
                });
            let build_active_sub_pages_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BuildActiveSubPagesBG"),
                layout: &build_active_sub_pages_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: sub_page_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: active_sub_list_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: rail_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 18,
                        resource: rail_params_buf.as_entire_binding(),
                    },
                ],
            });
            let prepare_l2_rails_indirect_bg =
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("PrepareL2RailsIndirectBG"),
                    layout: &prepare_l2_rails_indirect_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: rail_state_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: l2_rails_indirect_buf.as_entire_binding(),
                        },
                    ],
                });
            let propagate_l1_rails_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("PropagateL1RailsBG"),
                layout: &propagate_l1_rails_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: level_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: page_grid_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: l1_rails_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 18,
                        resource: rail_params_buf.as_entire_binding(),
                    },
                ],
            });
            let propagate_l2_rails_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("PropagateL2RailsBG"),
                layout: &propagate_l2_rails_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: level_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: page_grid_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: sub_page_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: sub_page_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: active_sub_list_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: l1_rails_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: l2_rails_buf.as_entire_binding(),
                    },
                ],
            });

            let raymarch_bg0 = Self::create_raymarch_bg0(
                &device,
                &raymarch_bgl0,
                &frame_buf,
                &star_buf,
                &planet_buf,
                &moon_buf,
                &level_meta_buf,
                &page_grid_buf,
                &sub_page_buf,
                &l1_rails_buf,
                &l2_rails_buf,
                &brick_occ_view,
                &brick_meta_view,
                &prepass_view,
            );
            let raymarch_march_bg1 = Self::create_raymarch_march_bg1(
                &device,
                &raymarch_march_bgl1,
                &gbuf_buf,
                &tail_queue_buf,
                &tail_state_buf,
                &demand_buf,
            );
            let raymarch_shade_bg1 = Self::create_raymarch_shade_bg1(
                &device,
                &raymarch_shade_bgl1,
                &gbuf_buf,
                &hdr_view,
                &material_buf,
                &surface_payload_buf,
            );
            let prepare_tail_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("PrepareTailIndirectBG"),
                layout: &prepare_tail_indirect_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: tail_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: tail_indirect_buf.as_entire_binding(),
                    },
                ],
            });
            let prepare_analytic_tail_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("PrepareAnalyticTailIndirectBG"),
                layout: &prepare_analytic_tail_indirect_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: tail_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: tail_indirect_buf.as_entire_binding(),
                    },
                ],
            });

            let subpixel_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("SubpixelBG"),
                layout: &subpixel_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: frame_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: star_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: planet_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: moon_buf.as_entire_binding(),
                    },
                ],
            });

            let (bloom_h_bg, bloom_v_bg, composite_bg) = Self::create_post_bind_groups(
                &device,
                &frame_buf,
                &hdr_view,
                &bloom_a_view,
                &bloom_b_view,
                &linear_sampler,
                &bloom_h_pipeline,
                &bloom_v_pipeline,
                &composite_pipeline,
            );

            #[cfg(feature = "debug_vis")]
            let debug = {
                let debug_cfg_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("DebugConfigUniform"),
                    size: std::mem::size_of::<DebugConfigGpu>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let probe_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("DebugProbeOutStorage"),
                    size: std::mem::size_of::<DebugProbeOutGpu>() as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let probe_readback_buf = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("DebugProbeReadback"),
                    size: std::mem::size_of::<DebugProbeOutGpu>() as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }));
                let atlas_slice_readback_buf =
                    Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("AtlasSliceReadback"),
                        size: ATLAS_SLICE_BYTES as u64,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    }));

                let rm_dbg_src = format!("{SDF_WGSL}\n{RAYMARCH_DEBUG_WGSL}");
                let sp_dbg_src = format!("{SDF_WGSL}\n{SUBPIXEL_DEBUG_WGSL}");
                let rm_dbg_mod = create_shader("RaymarchDebugShader", rm_dbg_src);
                let sp_dbg_mod = create_shader("SubpixelDebugShader", sp_dbg_src);

                let raymarch_debug_pipeline =
                    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("RaymarchDebugPipeline"),
                        layout: None,
                        vertex: wgpu::VertexState {
                            module: &rm_dbg_mod,
                            entry_point: Some("vs_main"),
                            buffers: &[],
                            compilation_options: Default::default(),
                        },
                        fragment: Some(wgpu::FragmentState {
                            module: &rm_dbg_mod,
                            entry_point: Some("fs_main"),
                            targets: &[Some(wgpu::ColorTargetState {
                                format: wgpu::TextureFormat::Rgba16Float,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            })],
                            compilation_options: Default::default(),
                        }),
                        primitive: wgpu::PrimitiveState::default(),
                        depth_stencil: None,
                        multisample: wgpu::MultisampleState::default(),
                        multiview_mask: None,
                        cache: None,
                    });

                let subpixel_debug_pipeline =
                    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("SubpixelDebugPipeline"),
                        layout: None,
                        vertex: wgpu::VertexState {
                            module: &sp_dbg_mod,
                            entry_point: Some("vs_main"),
                            buffers: &[],
                            compilation_options: Default::default(),
                        },
                        fragment: Some(wgpu::FragmentState {
                            module: &sp_dbg_mod,
                            entry_point: Some("fs_subpixel_dots_debug"),
                            targets: &[Some(wgpu::ColorTargetState {
                                format: wgpu::TextureFormat::Rgba16Float,
                                blend: Some(wgpu::BlendState {
                                    color: wgpu::BlendComponent {
                                        src_factor: wgpu::BlendFactor::One,
                                        dst_factor: wgpu::BlendFactor::One,
                                        operation: wgpu::BlendOperation::Add,
                                    },
                                    alpha: wgpu::BlendComponent::OVER,
                                }),
                                write_mask: wgpu::ColorWrites::ALL,
                            })],
                            compilation_options: Default::default(),
                        }),
                        primitive: wgpu::PrimitiveState::default(),
                        depth_stencil: None,
                        multisample: wgpu::MultisampleState::default(),
                        multiview_mask: None,
                        cache: None,
                    });

                let composite_debug_pipeline =
                    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("CompositeDebugPipeline"),
                        layout: None,
                        vertex: wgpu::VertexState {
                            module: &sp_dbg_mod,
                            entry_point: Some("vs_main"),
                            buffers: &[],
                            compilation_options: Default::default(),
                        },
                        fragment: Some(wgpu::FragmentState {
                            module: &sp_dbg_mod,
                            entry_point: Some("fs_composite_debug"),
                            targets: &[Some(wgpu::ColorTargetState {
                                format,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            })],
                            compilation_options: Default::default(),
                        }),
                        primitive: wgpu::PrimitiveState::default(),
                        depth_stencil: None,
                        multisample: wgpu::MultisampleState::default(),
                        multiview_mask: None,
                        cache: None,
                    });

                let raymarch_debug_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("RaymarchDebugBG"),
                    layout: &raymarch_debug_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: frame_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: star_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: planet_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: moon_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: level_meta_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: page_grid_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(&brick_occ_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::TextureView(&brick_meta_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: debug_cfg_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: probe_out_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: brick_bake_frame_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 11,
                            resource: sub_page_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 12,
                            resource: surface_payload_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 13,
                            resource: material_buf.as_entire_binding(),
                        },
                    ],
                });

                let subpixel_debug_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("SubpixelDebugBG"),
                    layout: &subpixel_debug_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: frame_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: star_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: planet_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: moon_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: debug_cfg_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: probe_out_buf.as_entire_binding(),
                        },
                    ],
                });

                let composite_debug_bg = Self::create_composite_debug_bg(
                    &device,
                    &hdr_view,
                    &bloom_b_view,
                    &linear_sampler,
                    &debug_cfg_buf,
                    &composite_debug_pipeline,
                );

                let timestamps = if req_features.contains(wgpu::Features::TIMESTAMP_QUERY) {
                    let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: Some("GpuPassTimestampQueries"),
                        ty: wgpu::QueryType::Timestamp,
                        count: TS_QUERY_COUNT,
                    });
                    let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("GpuTimestampResolveBuf"),
                        size: TS_BUF_BYTES,
                        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    });
                    let readback_buf = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("GpuTimestampReadbackBuf"),
                        size: TS_BUF_BYTES,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    }));
                    Some(GpuTimestampResources {
                        query_set,
                        resolve_buf,
                        readback_buf,
                        period_ns: queue.get_timestamp_period(),
                        in_flight: Arc::new(AtomicBool::new(false)),
                        result: Arc::new(Mutex::new(None)),
                    })
                } else {
                    None
                };

                DebugGpuResources {
                    debug_cfg_buf,
                    probe_out_buf,
                    probe_readback_buf,
                    atlas_slice_readback_buf,
                    raymarch_debug_pipeline,
                    subpixel_debug_pipeline,
                    composite_debug_pipeline,
                    raymarch_debug_bg,
                    subpixel_debug_bg,
                    composite_debug_bg,
                    probe_in_flight: Arc::new(AtomicBool::new(false)),
                    probe_result: Arc::new(Mutex::new(None)),
                    slice_in_flight: Arc::new(AtomicBool::new(false)),
                    slice_result: Arc::new(Mutex::new(None)),
                    timestamps,
                    last_cpu_timings: (0.0, 0.0),
                }
            };

            #[cfg(not(target_arch = "wasm32"))]
            let bench_gpu = {
                let prev_tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("BenchPrevFrameTex"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                let prev_view = prev_tex.create_view(&wgpu::TextureViewDescriptor::default());
                let analyze_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BenchAnalyzeParams"),
                    size: std::mem::size_of::<BenchAnalyzeParamsGpu>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let analyze_stats_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BenchAnalyzeStats"),
                    size: 32,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let analyze_readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BenchAnalyzeReadback"),
                    size: 32,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                let bench_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("BenchVisualShader"),
                    source: wgpu::ShaderSource::Wgsl(BENCH_VISUAL_WGSL.into()),
                });
                let analyze_pipeline =
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("BenchAnalyzePipeline"),
                        layout: None,
                        module: &bench_mod,
                        entry_point: Some("cs_analyze_frame"),
                        compilation_options: Default::default(),
                        cache: None,
                    });
                let analyze_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BenchAnalyzeBG"),
                    layout: &analyze_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&headless_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&prev_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: analyze_params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: analyze_stats_buf.as_entire_binding(),
                        },
                    ],
                });
                let blit_pipeline =
                    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("BenchTileBlitPipeline"),
                        layout: None,
                        vertex: wgpu::VertexState {
                            module: &bench_mod,
                            entry_point: Some("vs_blit"),
                            buffers: &[],
                            compilation_options: Default::default(),
                        },
                        fragment: Some(wgpu::FragmentState {
                            module: &bench_mod,
                            entry_point: Some("fs_blit"),
                            targets: &[Some(wgpu::ColorTargetState {
                                format,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            })],
                            compilation_options: Default::default(),
                        }),
                        primitive: wgpu::PrimitiveState::default(),
                        depth_stencil: None,
                        multisample: wgpu::MultisampleState::default(),
                        multiview_mask: None,
                        cache: None,
                    });
                let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BenchTileBlitBG"),
                    layout: &blit_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&headless_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&linear_sampler),
                        },
                    ],
                });
                HeadlessBenchGpu {
                    prev_tex,
                    analyze_params_buf,
                    analyze_stats_buf,
                    analyze_readback_buf,
                    analyze_pipeline,
                    analyze_bg,
                    blit_pipeline,
                    blit_bg,
                }
            };

            Ok(Self {
                #[cfg(target_arch = "wasm32")]
                surface,
                #[cfg(target_arch = "wasm32")]
                config,
                #[cfg(not(target_arch = "wasm32"))]
                headless_tex,
                #[cfg(not(target_arch = "wasm32"))]
                headless_view,
                #[cfg(not(target_arch = "wasm32"))]
                headless_readback_buf,
                #[cfg(not(target_arch = "wasm32"))]
                headless_padded_bpr,
                #[cfg(not(target_arch = "wasm32"))]
                adapter_name,
                #[cfg(not(target_arch = "wasm32"))]
                adapter_driver,
                #[cfg(not(target_arch = "wasm32"))]
                bench_gpu,
                #[cfg(feature = "desktop")]
                desktop_instance: None,
                #[cfg(feature = "desktop")]
                desktop_surface: None,
                device,
                queue,
                width,
                height,
                adapter_max_buffer_size,
                level_to_rail_slot: [None; CLIPMAP_LEVELS],
                rail_slot_owner: [None; MAX_ACTIVE_LEVELS],
                rail_iterations: 0,
                rail_level_budget: [0; CLIPMAP_LEVELS],
                prev_active_levels_mask: 0,
                raymarch_ablation_mask: 0,
                freeze_rails: false,
                frame_buf,
                star_buf,
                planet_buf,
                moon_buf,
                material_buf,
                uploaded_material_seed: None,
                level_meta_buf,
                page_grid_buf,
                sub_page_buf,
                l1_rails_buf,
                l2_rails_buf,
                active_sub_list_buf,
                rail_state_buf,
                l2_rails_indirect_buf,
                sub_page_free_stack_buf,
                sub_page_meta_buf,
                reclaim_sub_queue_buf,
                sub_page_job_buf,
                demand_buf,
                free_stack_buf,
                alloc_state_buf,
                brick_job_buf,
                classify_params_buf,
                rail_params_buf,
                reclaim_task_buf,
                reclaim_sub_indirect_buf,
                classify_sub_indirect_buf,
                bake_indirect_buf,
                tail_queue_buf,
                tail_state_buf,
                #[cfg(not(target_arch = "wasm32"))]
                tail_state_readback_buf,
                tail_indirect_buf,
                gbuf_buf,
                brick_bake_frame_buf,
                surface_payload_buf,
                slab_free_stack_buf,
                stats_readback_buf,
                stats_in_flight: Arc::new(AtomicBool::new(false)),
                stats_result: Arc::new(Mutex::new(None)),
                rail_bake_dirty: Arc::new(AtomicBool::new(false)),
                last_seen_baked: Arc::new(AtomicU32::new(0)),
                last_seen_freed: Arc::new(AtomicU32::new(0)),
                brick_occ_tex,
                brick_occ_view,
                brick_meta_tex,
                brick_meta_view,
                prepass_tex,
                prepass_view,
                hdr_tex,
                hdr_view,
                bloom_a_tex,
                bloom_a_view,
                bloom_b_tex,
                bloom_b_view,
                linear_sampler,
                raymarch_bgl0,
                raymarch_march_bgl1,
                raymarch_shade_bgl1,
                reset_alloc_pipeline,
                prepare_frame_pipeline,
                reclaim_pages_pipeline,
                clear_reclaimed_l1_rails_pipeline,
                evict_offscreen_pipeline,
                prepare_reclaim_sub_indirect_pipeline,
                reclaim_sub_pages_pipeline,
                clear_reclaimed_l2_rails_pipeline,
                prepare_caps_pipeline,
                classify_pages_pipeline,
                alloc_demand_pages_pipeline,
                alloc_demand_bricks_pipeline,
                prepare_sub_classify_indirect_pipeline,
                classify_sub_pages_pipeline,
                prepare_bake_indirect_pipeline,
                bake_brick_pipeline,
                build_active_sub_pages_pipeline,
                prepare_l2_rails_indirect_pipeline,
                propagate_l1_rails_pipeline,
                propagate_l2_rails_pipeline,
                prepass_pipeline,
                raymarch_primary_pipeline,
                raymarch_primary_slim_pipeline,
                prepare_tail_indirect_pipeline,
                prepare_analytic_tail_indirect_pipeline,
                raymarch_tail_pipeline,
                raymarch_tail_slim_pipeline,
                raymarch_tail_analytic_pipeline,
                raymarch_shade_pipeline,
                subpixel_pipeline,
                bloom_h_pipeline,
                bloom_v_pipeline,
                composite_pipeline,
                reset_alloc_bg,
                prepare_frame_bg,
                reclaim_pages_bg,
                clear_reclaimed_l1_rails_bg,
                evict_offscreen_bg,
                prepare_reclaim_sub_indirect_bg,
                reclaim_sub_pages_bg,
                clear_reclaimed_l2_rails_bg,
                prepare_caps_bg,
                classify_pages_bg,
                alloc_demand_pages_bg,
                alloc_demand_bricks_bg,
                prepare_sub_classify_indirect_bg,
                classify_sub_pages_bg,
                prepare_bake_indirect_bg,
                bake_brick_bg,
                build_active_sub_pages_bg,
                prepare_l2_rails_indirect_bg,
                propagate_l1_rails_bg,
                propagate_l2_rails_bg,
                prepass_bg,
                raymarch_bg0,
                raymarch_march_bg1,
                raymarch_shade_bg1,
                prepare_tail_bg,
                prepare_analytic_tail_bg,
                subpixel_bg,
                bloom_h_bg,
                bloom_v_bg,
                composite_bg,
                #[cfg(feature = "debug_vis")]
                debug,
            })
        }

        fn create_prepass_target(
            device: &wgpu::Device,
            width: u32,
            height: u32,
        ) -> (wgpu::Texture, wgpu::TextureView) {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("DepthPrepassQuarterTarget"),
                size: wgpu::Extent3d {
                    width: width.div_ceil(4).max(1),
                    height: height.div_ceil(4).max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        }

        fn create_gbuf_buffer(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Buffer {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RaymarchWavefrontGBuf"),
                size: (width.max(1) as u64) * (height.max(1) as u64) * 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        }

        fn create_tail_queue_buffer(
            device: &wgpu::Device,
            width: u32,
            height: u32,
        ) -> wgpu::Buffer {
            // Sized to 100% of screen pixels (capped at 128 MiB WebGPU default storage binding limit)
            let max_pixels = (128u64 * 1024 * 1024) / TAIL_RAY_STATE_BYTES;
            let pixels = ((width.max(1) as u64) * (height.max(1) as u64)).min(max_pixels);
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RaymarchTailQueueBuf"),
                size: pixels * TAIL_RAY_STATE_BYTES,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        }

        #[allow(clippy::too_many_arguments)]
        fn create_raymarch_bg0(
            device: &wgpu::Device,
            layout: &wgpu::BindGroupLayout,
            frame_buf: &wgpu::Buffer,
            star_buf: &wgpu::Buffer,
            planet_buf: &wgpu::Buffer,
            moon_buf: &wgpu::Buffer,
            level_meta_buf: &wgpu::Buffer,
            page_grid_buf: &wgpu::Buffer,
            sub_page_buf: &wgpu::Buffer,
            l1_rails_buf: &wgpu::Buffer,
            l2_rails_buf: &wgpu::Buffer,
            brick_occ_view: &wgpu::TextureView,
            brick_meta_view: &wgpu::TextureView,
            prepass_view: &wgpu::TextureView,
        ) -> wgpu::BindGroup {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("RaymarchComputeBG0"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: frame_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: star_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: planet_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: moon_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: level_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: page_grid_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(brick_occ_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(brick_meta_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(prepass_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: sub_page_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: l1_rails_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: l2_rails_buf.as_entire_binding(),
                    },
                ],
            })
        }

        fn create_raymarch_march_bg1(
            device: &wgpu::Device,
            layout: &wgpu::BindGroupLayout,
            gbuf_buf: &wgpu::Buffer,
            tail_queue_buf: &wgpu::Buffer,
            tail_state_buf: &wgpu::Buffer,
            demand_buf: &wgpu::Buffer,
        ) -> wgpu::BindGroup {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("RaymarchMarchBG1"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: gbuf_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: tail_queue_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: tail_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: demand_buf.as_entire_binding(),
                    },
                ],
            })
        }

        fn create_raymarch_shade_bg1(
            device: &wgpu::Device,
            layout: &wgpu::BindGroupLayout,
            gbuf_buf: &wgpu::Buffer,
            hdr_view: &wgpu::TextureView,
            material_buf: &wgpu::Buffer,
            surface_payload_buf: &wgpu::Buffer,
        ) -> wgpu::BindGroup {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("RaymarchShadeBG1"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: gbuf_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(hdr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: material_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: surface_payload_buf.as_entire_binding(),
                    },
                ],
            })
        }

        fn create_hdr_targets(
            device: &wgpu::Device,
            width: u32,
            height: u32,
        ) -> (
            wgpu::Texture,
            wgpu::TextureView,
            wgpu::Texture,
            wgpu::TextureView,
            wgpu::Texture,
            wgpu::TextureView,
        ) {
            let make = |label: &str, w: u32, h: u32, storage: bool| {
                let mut usage =
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
                if storage {
                    usage |= wgpu::TextureUsages::STORAGE_BINDING;
                }
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: w.max(1),
                        height: h.max(1),
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                (tex, view)
            };
            let (hdr_t, hdr_v) = make("HdrColorTarget", width, height, true);
            let (ba_t, ba_v) = make(
                "BloomATarget",
                (width / 2).max(1),
                (height / 2).max(1),
                false,
            );
            let (bb_t, bb_v) = make(
                "BloomBTarget",
                (width / 2).max(1),
                (height / 2).max(1),
                false,
            );
            (hdr_t, hdr_v, ba_t, ba_v, bb_t, bb_v)
        }

        #[allow(clippy::too_many_arguments)]
        fn create_post_bind_groups(
            device: &wgpu::Device,
            frame_buf: &wgpu::Buffer,
            hdr_view: &wgpu::TextureView,
            bloom_a_view: &wgpu::TextureView,
            bloom_b_view: &wgpu::TextureView,
            linear_sampler: &wgpu::Sampler,
            bloom_h_pipeline: &wgpu::RenderPipeline,
            bloom_v_pipeline: &wgpu::RenderPipeline,
            composite_pipeline: &wgpu::RenderPipeline,
        ) -> (wgpu::BindGroup, wgpu::BindGroup, wgpu::BindGroup) {
            let bloom_h_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BloomHBG"),
                layout: &bloom_h_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: frame_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(hdr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Sampler(linear_sampler),
                    },
                ],
            });
            let bloom_v_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BloomVBG"),
                layout: &bloom_v_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: frame_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(bloom_a_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Sampler(linear_sampler),
                    },
                ],
            });
            let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("CompositeBG"),
                layout: &composite_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(hdr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(bloom_b_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Sampler(linear_sampler),
                    },
                ],
            });
            (bloom_h_bg, bloom_v_bg, composite_bg)
        }

        #[cfg(feature = "debug_vis")]
        fn create_composite_debug_bg(
            device: &wgpu::Device,
            hdr_view: &wgpu::TextureView,
            bloom_b_view: &wgpu::TextureView,
            linear_sampler: &wgpu::Sampler,
            debug_cfg_buf: &wgpu::Buffer,
            composite_debug_pipeline: &wgpu::RenderPipeline,
        ) -> wgpu::BindGroup {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("CompositeDebugBG"),
                layout: &composite_debug_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(hdr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(bloom_b_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Sampler(linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: debug_cfg_buf.as_entire_binding(),
                    },
                ],
            })
        }

        pub fn dimensions(&self) -> (u32, u32) {
            (self.width, self.height)
        }

        pub fn vram_budget_bytes(&self) -> u64 {
            self.adapter_max_buffer_size
        }

        #[cfg(feature = "desktop")]
        pub fn device(&self) -> &wgpu::Device {
            &self.device
        }

        #[cfg(feature = "desktop")]
        pub fn queue(&self) -> &wgpu::Queue {
            &self.queue
        }

        #[cfg(feature = "desktop")]
        pub fn desktop_surface_format(&self) -> Option<wgpu::TextureFormat> {
            self.desktop_surface.as_ref().map(|(_, cfg)| cfg.format)
        }

        pub fn gpu_limits_summary(&self) -> String {
            let l = self.device.limits();
            format!(
                "max_buffer={:.0} MiB, max_storage_binding={:.0} MiB, max_tex_3d={}",
                l.max_buffer_size as f64 / (1024.0 * 1024.0),
                l.max_storage_buffer_binding_size as f64 / (1024.0 * 1024.0),
                l.max_texture_dimension_3d
            )
        }

        #[cfg(not(target_arch = "wasm32"))]
        pub fn adapter_name(&self) -> &str {
            &self.adapter_name
        }

        #[cfg(not(target_arch = "wasm32"))]
        pub fn adapter_driver(&self) -> &str {
            &self.adapter_driver
        }

        /// Reads back the headless rendered frame into tightly packed RGBA8 bytes (`width * height * 4`).
        /// Must ONLY be called during Visual / Debug capture passes (never during Pass 1 timing).
        #[cfg(not(target_arch = "wasm32"))]
        pub fn capture_frame_rgba8(&self) -> Result<Vec<u8>, String> {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("HeadlessReadbackEncoder"),
                });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.headless_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.headless_readback_buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(self.headless_padded_bpr),
                        rows_per_image: Some(self.height),
                    },
                },
                wgpu::Extent3d {
                    width: self.width,
                    height: self.height,
                    depth_or_array_layers: 1,
                },
            );
            self.queue.submit(std::iter::once(encoder.finish()));

            let status = Arc::new(Mutex::new(None::<Result<(), wgpu::BufferAsyncError>>));
            let st_cb = Arc::clone(&status);
            self.headless_readback_buf
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    if let Ok(mut g) = st_cb.lock() {
                        *g = Some(res);
                    }
                });
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

            match status.lock().ok().and_then(|mut g| g.take()) {
                Some(Ok(())) => {}
                Some(Err(e)) => return Err(format!("Readback map_async error: {e:?}")),
                None => return Err("Readback map_async did not complete".to_string()),
            }

            let out = {
                let mapped = self
                    .headless_readback_buf
                    .slice(..)
                    .get_mapped_range()
                    .map_err(|e| format!("Failed to map readback range: {e:?}"))?;
                let w = self.width as usize;
                let h = self.height as usize;
                let bpr = self.headless_padded_bpr as usize;
                let mut rgba = vec![0u8; w * h * 4];
                for y in 0..h {
                    let src_row = &mapped[y * bpr..y * bpr + w * 4];
                    let dst_row = &mut rgba[y * w * 4..(y + 1) * w * 4];
                    dst_row.copy_from_slice(src_row);
                }
                rgba
            };
            self.headless_readback_buf.unmap();
            Ok(out)
        }

        /// Runs GPU compute frame analysis (`solid_color`, `mean_delta` vs previous frame, `invalid_normal_ratio`)
        /// in VRAM, copies `curr -> prev`, and reads back only 32 bytes.
        #[cfg(not(target_arch = "wasm32"))]
        pub fn analyze_headless_frame(
            &self,
            has_prev: bool,
            check_normals: bool,
        ) -> Result<GpuFrameStats, String> {
            let init_stats: [u32; 8] = [0, 255, 255, 255, 0, 0, 0, 0];
            self.queue.write_buffer(
                &self.bench_gpu.analyze_stats_buf,
                0,
                bytemuck::cast_slice(&init_stats),
            );
            let params = BenchAnalyzeParamsGpu {
                width: self.width,
                height: self.height,
                has_prev: u32::from(has_prev),
                check_normals: u32::from(check_normals),
            };
            self.queue.write_buffer(
                &self.bench_gpu.analyze_params_buf,
                0,
                bytemuck::bytes_of(&params),
            );

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BenchAnalyzeEncoder"),
                });
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("BenchAnalyzePass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.bench_gpu.analyze_pipeline);
                cpass.set_bind_group(0, &self.bench_gpu.analyze_bg, &[]);
                let gx = self.width.div_ceil(2).div_ceil(16);
                let gy = self.height.div_ceil(2).div_ceil(16);
                cpass.dispatch_workgroups(gx, gy, 1);
            }
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.headless_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.bench_gpu.prev_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: self.width,
                    height: self.height,
                    depth_or_array_layers: 1,
                },
            );
            encoder.copy_buffer_to_buffer(
                &self.bench_gpu.analyze_stats_buf,
                0,
                &self.bench_gpu.analyze_readback_buf,
                0,
                32,
            );
            self.queue.submit(std::iter::once(encoder.finish()));

            let status = Arc::new(Mutex::new(None::<Result<(), wgpu::BufferAsyncError>>));
            let st_cb = Arc::clone(&status);
            self.bench_gpu
                .analyze_readback_buf
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    if let Ok(mut g) = st_cb.lock() {
                        *g = Some(res);
                    }
                });
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

            match status.lock().ok().and_then(|mut g| g.take()) {
                Some(Ok(())) => {}
                Some(Err(e)) => return Err(format!("Analyze map_async error: {e:?}")),
                None => return Err("Analyze map_async did not complete".to_string()),
            }

            let out = {
                let mapped = self
                    .bench_gpu
                    .analyze_readback_buf
                    .slice(..)
                    .get_mapped_range()
                    .map_err(|e| format!("Failed mapping analyze stats: {e:?}"))?;
                let q: &[u32] = bytemuck::cast_slice(&mapped[..32]);
                let sampled = self.width.div_ceil(2) * self.height.div_ceil(2);
                let solid = q[4].saturating_sub(q[1]) <= 1
                    && q[5].saturating_sub(q[2]) <= 1
                    && q[6].saturating_sub(q[3]) <= 1;
                let mean_delta = if has_prev {
                    (q[0] as f32) / (sampled.max(1) as f32 * 255.0)
                } else {
                    0.0
                };
                let invalid_normal_ratio = (q[7] as f32) / (sampled.max(1) as f32);
                GpuFrameStats {
                    solid_color: solid,
                    mean_delta,
                    invalid_normal_ratio,
                }
            };
            self.bench_gpu.analyze_readback_buf.unmap();
            Ok(out)
        }

        /// Creates a GPU-side RGBA8 sheet texture for stitched contact sheets or debug matrices.
        #[cfg(not(target_arch = "wasm32"))]
        pub fn create_sheet_target(
            &self,
            cols: usize,
            rows: usize,
            tile_w: u32,
            tile_h: u32,
        ) -> GpuSheetTarget {
            let width = ((cols.max(1) as u32) * tile_w).max(1);
            let height = ((rows.max(1) as u32) * tile_h).max(1);
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("BenchSheetTarget"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            GpuSheetTarget {
                tex,
                view,
                width,
                height,
            }
        }

        /// Bilinearly downsamples the current headless frame directly into tile `(col, row)` of `sheet` on GPU.
        #[cfg(not(target_arch = "wasm32"))]
        pub fn blit_to_sheet(
            &self,
            sheet: &GpuSheetTarget,
            col: usize,
            row: usize,
            tile_w: u32,
            tile_h: u32,
            clear_first: bool,
        ) {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BenchBlitEncoder"),
                });
            {
                let load = if clear_first {
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK)
                } else {
                    wgpu::LoadOp::Load
                };
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("BenchTileBlitPass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &sheet.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rpass.set_viewport(
                    (col as u32 * tile_w) as f32,
                    (row as u32 * tile_h) as f32,
                    tile_w as f32,
                    tile_h as f32,
                    0.0,
                    1.0,
                );
                rpass.set_pipeline(&self.bench_gpu.blit_pipeline);
                rpass.set_bind_group(0, &self.bench_gpu.blit_bg, &[]);
                rpass.draw(0..3, 0..1);
            }
            self.queue.submit(std::iter::once(encoder.finish()));
        }

        /// Reads back a finished stitched GPU sheet into tightly packed RGBA8 bytes (`width * height * 4`).
        #[cfg(not(target_arch = "wasm32"))]
        pub fn read_sheet_rgba8(&self, sheet: &GpuSheetTarget) -> Result<Vec<u8>, String> {
            let unpadded_bpr = sheet.width * 4;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_bpr = unpadded_bpr.div_ceil(align) * align;
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BenchSheetReadback"),
                size: (padded_bpr as u64) * (sheet.height as u64),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BenchSheetReadEncoder"),
                });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &sheet.tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_bpr),
                        rows_per_image: Some(sheet.height),
                    },
                },
                wgpu::Extent3d {
                    width: sheet.width,
                    height: sheet.height,
                    depth_or_array_layers: 1,
                },
            );
            self.queue.submit(std::iter::once(encoder.finish()));

            let status = Arc::new(Mutex::new(None::<Result<(), wgpu::BufferAsyncError>>));
            let st_cb = Arc::clone(&status);
            buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                if let Ok(mut g) = st_cb.lock() {
                    *g = Some(res);
                }
            });
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

            match status.lock().ok().and_then(|mut g| g.take()) {
                Some(Ok(())) => {}
                Some(Err(e)) => return Err(format!("Sheet readback error: {e:?}")),
                None => return Err("Sheet readback did not complete".to_string()),
            }

            let out = {
                let mapped = buf
                    .slice(..)
                    .get_mapped_range()
                    .map_err(|e| format!("Failed mapping sheet buffer: {e:?}"))?;
                let w = sheet.width as usize;
                let h = sheet.height as usize;
                let bpr = padded_bpr as usize;
                let mut rgba = vec![0u8; w * h * 4];
                for y in 0..h {
                    let src_row = &mapped[y * bpr..y * bpr + w * 4];
                    let dst_row = &mut rgba[y * w * 4..(y + 1) * w * 4];
                    dst_row.copy_from_slice(src_row);
                }
                rgba
            };
            buf.unmap();
            Ok(out)
        }

        #[cfg(target_arch = "wasm32")]
        pub fn resize(&mut self, canvas: &web_sys::HtmlCanvasElement, width: u32, height: u32) {
            let w = width.max(64);
            let h = height.max(64);
            if w == self.width && h == self.height {
                return;
            }
            self.width = w;
            self.height = h;
            canvas.set_width(w);
            canvas.set_height(h);
            self.config.width = w;
            self.config.height = h;
            self.surface.configure(&self.device, &self.config);

            let (pre_t, pre_v) = Self::create_prepass_target(&self.device, w, h);
            self.prepass_tex.destroy();
            self.prepass_tex = pre_t;
            self.prepass_view = pre_v;
            self.raymarch_bg0 = Self::create_raymarch_bg0(
                &self.device,
                &self.raymarch_bgl0,
                &self.frame_buf,
                &self.star_buf,
                &self.planet_buf,
                &self.moon_buf,
                &self.level_meta_buf,
                &self.page_grid_buf,
                &self.sub_page_buf,
                &self.l1_rails_buf,
                &self.l2_rails_buf,
                &self.brick_occ_view,
                &self.brick_meta_view,
                &self.prepass_view,
            );

            let (hdr_t, hdr_v, ba_t, ba_v, bb_t, bb_v) =
                Self::create_hdr_targets(&self.device, w, h);
            self.hdr_tex.destroy();
            self.bloom_a_tex.destroy();
            self.bloom_b_tex.destroy();
            self.hdr_tex = hdr_t;
            self.hdr_view = hdr_v;
            self.bloom_a_tex = ba_t;
            self.bloom_a_view = ba_v;
            self.bloom_b_tex = bb_t;
            self.bloom_b_view = bb_v;
            self.gbuf_buf.destroy();
            self.tail_queue_buf.destroy();
            self.gbuf_buf = Self::create_gbuf_buffer(&self.device, w, h);
            self.tail_queue_buf = Self::create_tail_queue_buffer(&self.device, w, h);
            self.raymarch_march_bg1 = Self::create_raymarch_march_bg1(
                &self.device,
                &self.raymarch_march_bgl1,
                &self.gbuf_buf,
                &self.tail_queue_buf,
                &self.tail_state_buf,
                &self.demand_buf,
            );
            self.raymarch_shade_bg1 = Self::create_raymarch_shade_bg1(
                &self.device,
                &self.raymarch_shade_bgl1,
                &self.gbuf_buf,
                &self.hdr_view,
                &self.material_buf,
                &self.surface_payload_buf,
            );

            let (bh, bv, comp) = Self::create_post_bind_groups(
                &self.device,
                &self.frame_buf,
                &self.hdr_view,
                &self.bloom_a_view,
                &self.bloom_b_view,
                &self.linear_sampler,
                &self.bloom_h_pipeline,
                &self.bloom_v_pipeline,
                &self.composite_pipeline,
            );
            self.bloom_h_bg = bh;
            self.bloom_v_bg = bv;
            self.composite_bg = comp;

            #[cfg(feature = "debug_vis")]
            {
                self.debug.composite_debug_bg = Self::create_composite_debug_bg(
                    &self.device,
                    &self.hdr_view,
                    &self.bloom_b_view,
                    &self.linear_sampler,
                    &self.debug.debug_cfg_buf,
                    &self.debug.composite_debug_pipeline,
                );
            }
        }

        #[cfg(feature = "desktop")]
        pub fn resize_desktop(&mut self, render_w: u32, render_h: u32, surface_w: u32, surface_h: u32) {
            let sw = surface_w.max(64);
            let sh = surface_h.max(64);
            if let Some((ref surface, ref mut config)) = self.desktop_surface {
                if config.width != sw || config.height != sh {
                    config.width = sw;
                    config.height = sh;
                    surface.configure(&self.device, config);
                }
            }

            let w = render_w.max(64);
            let h = render_h.max(64);
            if w == self.width && h == self.height {
                return;
            }
            self.width = w;
            self.height = h;

            let (pre_t, pre_v) = Self::create_prepass_target(&self.device, w, h);
            self.prepass_tex.destroy();
            self.prepass_tex = pre_t;
            self.prepass_view = pre_v;
            self.raymarch_bg0 = Self::create_raymarch_bg0(
                &self.device,
                &self.raymarch_bgl0,
                &self.frame_buf,
                &self.star_buf,
                &self.planet_buf,
                &self.moon_buf,
                &self.level_meta_buf,
                &self.page_grid_buf,
                &self.sub_page_buf,
                &self.l1_rails_buf,
                &self.l2_rails_buf,
                &self.brick_occ_view,
                &self.brick_meta_view,
                &self.prepass_view,
            );

            let (hdr_t, hdr_v, ba_t, ba_v, bb_t, bb_v) =
                Self::create_hdr_targets(&self.device, w, h);
            self.hdr_tex.destroy();
            self.bloom_a_tex.destroy();
            self.bloom_b_tex.destroy();
            self.hdr_tex = hdr_t;
            self.hdr_view = hdr_v;
            self.bloom_a_tex = ba_t;
            self.bloom_a_view = ba_v;
            self.bloom_b_tex = bb_t;
            self.bloom_b_view = bb_v;
            self.gbuf_buf.destroy();
            self.tail_queue_buf.destroy();
            self.gbuf_buf = Self::create_gbuf_buffer(&self.device, w, h);
            self.tail_queue_buf = Self::create_tail_queue_buffer(&self.device, w, h);
            self.raymarch_march_bg1 = Self::create_raymarch_march_bg1(
                &self.device,
                &self.raymarch_march_bgl1,
                &self.gbuf_buf,
                &self.tail_queue_buf,
                &self.tail_state_buf,
                &self.demand_buf,
            );
            self.raymarch_shade_bg1 = Self::create_raymarch_shade_bg1(
                &self.device,
                &self.raymarch_shade_bgl1,
                &self.gbuf_buf,
                &self.hdr_view,
                &self.material_buf,
                &self.surface_payload_buf,
            );

            let (bh, bv, comp) = Self::create_post_bind_groups(
                &self.device,
                &self.frame_buf,
                &self.hdr_view,
                &self.bloom_a_view,
                &self.bloom_b_view,
                &self.linear_sampler,
                &self.bloom_h_pipeline,
                &self.bloom_v_pipeline,
                &self.composite_pipeline,
            );
            self.bloom_h_bg = bh;
            self.bloom_v_bg = bv;
            self.composite_bg = comp;

            #[cfg(feature = "debug_vis")]
            {
                self.debug.composite_debug_bg = Self::create_composite_debug_bg(
                    &self.device,
                    &self.hdr_view,
                    &self.bloom_b_view,
                    &self.linear_sampler,
                    &self.debug.debug_cfg_buf,
                    &self.debug.composite_debug_pipeline,
                );
            }
        }

        #[cfg(feature = "debug_vis")]
        pub fn take_probe_result(&self) -> Option<DebugProbeOutGpu> {
            self.debug.probe_result.lock().ok().and_then(|mut g| g.take())
        }

        #[cfg(feature = "debug_vis")]
        pub fn take_atlas_slice_result(&self) -> Option<Vec<i8>> {
            self.debug.slice_result.lock().ok().and_then(|mut g| g.take())
        }

        pub fn set_raymarch_ablation_mask(&mut self, mask: u32) {
            self.raymarch_ablation_mask = mask;
        }

        pub fn set_freeze_rails(&mut self, freeze: bool) {
            self.freeze_rails = freeze;
        }

        /// Reads back the 16-word `tail_state_buf` (tail count + Pass-1 work counters) synchronously.
        /// Call ONLY during diagnostic counter inspection (not during timed loops).
        #[cfg(not(target_arch = "wasm32"))]
        pub fn read_ray_counters(&self) -> Result<[u32; 16], String> {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("RayCountersReadbackEncoder"),
                });
            encoder.copy_buffer_to_buffer(
                &self.tail_state_buf,
                0,
                &self.tail_state_readback_buf,
                0,
                64,
            );
            self.queue.submit(std::iter::once(encoder.finish()));

            let status = Arc::new(Mutex::new(None::<Result<(), wgpu::BufferAsyncError>>));
            let st_cb = Arc::clone(&status);
            self.tail_state_readback_buf
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    if let Ok(mut g) = st_cb.lock() {
                        *g = Some(res);
                    }
                });
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

            match status.lock().ok().and_then(|mut g| g.take()) {
                Some(Ok(())) => {}
                Some(Err(e)) => return Err(format!("Counter map_async error: {e:?}")),
                None => return Err("Counter map_async did not complete".to_string()),
            }

            let mut out = [0u32; 16];
            {
                let mapped = self
                    .tail_state_readback_buf
                    .slice(..)
                    .get_mapped_range()
                    .map_err(|e| format!("Failed to map counters: {e:?}"))?;
                let words: &[u32] = bytemuck::cast_slice(&mapped[..64]);
                out.copy_from_slice(&words[..16]);
            }
            self.tail_state_readback_buf.unmap();
            Ok(out)
        }

        pub fn rail_iterations(&self) -> u32 {
            self.rail_iterations
        }

        pub fn take_clipmap_stats(&self) -> Option<[u32; 4]> {
            self.stats_result.lock().ok().and_then(|mut g| g.take())
        }

        #[cfg(feature = "debug_vis")]
        pub fn take_gpu_timings(&self) -> Option<GpuPassTimings> {
            self.debug
                .timestamps
                .as_ref()
                .and_then(|ts| ts.result.lock().ok().and_then(|mut g| g.take()))
        }

        #[cfg(feature = "debug_vis")]
        pub fn gpu_timestamps_supported(&self) -> bool {
            self.debug.timestamps.is_some()
        }

        /// Renders a frame and (under debug_vis) returns `(cpu_pack_upload_ms, cpu_encode_submit_ms)`.
        #[cfg(feature = "debug_vis")]
        pub fn render(
            &mut self,
            state: &EngineState,
            system: &SolarSystem,
            clipmap: &ClipmapManager,
            update: &ClipmapUpdateOutput,
            time_sec: f32,
            debug_state: &DebugState,
            request_atlas_slice_z: Option<u32>,
        ) -> (f32, f32) {
            let t_pack0 = now_ms();
            let use_debug = debug_state.needs_debug_pipeline();
            let trigger_probe = debug_state.pending_probe_pixel.is_some()
                && !self.debug.probe_in_flight.load(Ordering::Acquire);

            if use_debug {
                let basis = quat_basis(state.orientation);
                let dbg_gpu = debug_state.to_gpu(
                    basis.forward,
                    state.player_scale,
                    state.collided_last_frame,
                    state.last_collision_normal,
                );
                self.queue
                    .write_buffer(&self.debug.debug_cfg_buf, 0, bytemuck::bytes_of(&dbg_gpu));
            }

            // GPU bake_bricks shader records bake frame index directly into brick_bake_frame_buf
            let frame_idx = debug_state.frame_index.max(1);

            self.render_inner(
                state,
                system,
                clipmap,
                update,
                time_sec,
                frame_idx,
                use_debug,
                trigger_probe,
                request_atlas_slice_z,
                t_pack0,
                #[cfg(feature = "desktop")]
                None,
            );
            self.debug.last_cpu_timings
        }

        #[cfg(feature = "desktop")]
        #[allow(clippy::too_many_arguments)]
        pub fn render_with_overlay(
            &mut self,
            state: &EngineState,
            system: &SolarSystem,
            clipmap: &ClipmapManager,
            update: &ClipmapUpdateOutput,
            time_sec: f32,
            debug_state: &DebugState,
            overlay_cb: &mut dyn FnMut(
                &wgpu::Device,
                &wgpu::Queue,
                &mut wgpu::CommandEncoder,
                &wgpu::TextureView,
                u32,
                u32,
            ),
        ) -> (f32, f32) {
            let t_pack0 = now_ms();
            let use_debug = debug_state.needs_debug_pipeline();
            let trigger_probe = debug_state.pending_probe_pixel.is_some()
                && !self.debug.probe_in_flight.load(Ordering::Acquire);

            if use_debug {
                let basis = quat_basis(state.orientation);
                let dbg_gpu = debug_state.to_gpu(
                    basis.forward,
                    state.player_scale,
                    state.collided_last_frame,
                    state.last_collision_normal,
                );
                self.queue
                    .write_buffer(&self.debug.debug_cfg_buf, 0, bytemuck::bytes_of(&dbg_gpu));
            }

            let frame_idx = debug_state.frame_index.max(1);

            self.render_inner(
                state,
                system,
                clipmap,
                update,
                time_sec,
                frame_idx,
                use_debug,
                trigger_probe,
                None,
                t_pack0,
                Some(overlay_cb),
            );
            self.debug.last_cpu_timings
        }

        #[cfg(not(feature = "debug_vis"))]
        pub fn render(
            &mut self,
            state: &EngineState,
            system: &SolarSystem,
            clipmap: &ClipmapManager,
            update: &ClipmapUpdateOutput,
            time_sec: f32,
        ) {
            self.render_inner(state, system, clipmap, update, time_sec, 0);
        }

        #[allow(clippy::too_many_arguments)]
        fn render_inner(
            &mut self,
            state: &EngineState,
            system: &SolarSystem,
            clipmap: &ClipmapManager,
            update: &ClipmapUpdateOutput,
            time_sec: f32,
            frame_idx: u32,
            #[cfg(feature = "debug_vis")] use_debug: bool,
            #[cfg(feature = "debug_vis")] trigger_probe: bool,
            #[cfg(feature = "debug_vis")] request_atlas_slice_z: Option<u32>,
            #[cfg(feature = "debug_vis")] t_pack0: f64,
            #[cfg(feature = "desktop")]
            overlay_cb: Option<
                &mut dyn FnMut(
                    &wgpu::Device,
                    &wgpu::Queue,
                    &mut wgpu::CommandEncoder,
                    &wgpu::TextureView,
                    u32,
                    u32,
                ),
            >,
        ) {
            let active_count = update.active_levels.len().min(MAX_ACTIVE_LEVELS);
            let reclaim_count = if update.clear_all_pointers {
                0
            } else {
                update.reclaim_tasks.len().min(CLIPMAP_LEVELS)
            };

            let mut packed = pack_scene(
                state,
                system,
                clipmap,
                self.width,
                self.height,
                time_sec,
                self.raymarch_ablation_mask,
            );

            // Manage the 24-slot active L1 rail pool & pack (rail_slot + 1) into level_metas[l].origin_mod[3]
            let mut l1_slots_to_clear: Vec<usize> = Vec::new();
            if !update.freeze_gpu {
                if update.clear_all_pointers {
                    self.level_to_rail_slot = [None; CLIPMAP_LEVELS];
                    self.rail_slot_owner = [None; MAX_ACTIVE_LEVELS];
                }
                let mut cur_active_mask: u64 = 0;
                for &lvl in update.active_levels.iter().take(active_count) {
                    if (lvl as usize) < CLIPMAP_LEVELS {
                        cur_active_mask |= 1u64 << lvl;
                    }
                }
                if !update.clear_all_pointers && reclaim_count > 0 {
                    for t in update.reclaim_tasks.iter().take(reclaim_count) {
                        let li = t.level as usize;
                        if li < CLIPMAP_LEVELS && ((cur_active_mask >> t.level) & 1) == 0 {
                            if let Some(s) = self.level_to_rail_slot[li].take() {
                                self.rail_slot_owner[s as usize] = None;
                            }
                        }
                    }
                }
                for &lvl in update.active_levels.iter().take(active_count) {
                    let li = lvl as usize;
                    if li >= CLIPMAP_LEVELS || self.level_to_rail_slot[li].is_some() {
                        continue;
                    }
                    let chosen_slot = (0..L1_RAIL_SLOTS)
                        .find(|&s| self.rail_slot_owner[s].is_none())
                        .or_else(|| {
                            (0..L1_RAIL_SLOTS).find(|&s| {
                                self.rail_slot_owner[s]
                                    .map(|old_l| ((cur_active_mask >> old_l) & 1) == 0)
                                    .unwrap_or(true)
                            })
                        });
                    if let Some(s) = chosen_slot {
                        if let Some(old_l) = self.rail_slot_owner[s] {
                            self.level_to_rail_slot[old_l as usize] = None;
                        }
                        self.rail_slot_owner[s] = Some(lvl as u8);
                        self.level_to_rail_slot[li] = Some(s as u8);
                        if !update.clear_all_pointers {
                            l1_slots_to_clear.push(s);
                        }
                        self.rail_level_budget[li] = RAIL_CONVERGE_ITERS;
                    }
                }
            }
            for l in 0..CLIPMAP_LEVELS {
                if packed.level_metas[l].origin_mod[3] != 0 {
                    packed.level_metas[l].origin_mod[3] =
                        self.level_to_rail_slot[l].map(|s| (s as u32) + 1).unwrap_or(0);
                }
            }

            self.queue
                .write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&packed.frame));
            self.queue
                .write_buffer(&self.star_buf, 0, bytemuck::cast_slice(&packed.stars));
            self.queue
                .write_buffer(&self.planet_buf, 0, bytemuck::cast_slice(&packed.planets));
            self.queue
                .write_buffer(&self.moon_buf, 0, bytemuck::cast_slice(&packed.moons));
            self.queue.write_buffer(
                &self.level_meta_buf,
                0,
                bytemuck::cast_slice(&packed.level_metas),
            );
            let mat_key = system_material_key(system);
            if self.uploaded_material_seed != Some(mat_key) {
                let mats = build_system_materials(system);
                self.queue
                    .write_buffer(&self.material_buf, 0, bytemuck::cast_slice(&mats));
                self.uploaded_material_seed = Some(mat_key);
            }

            let did_reclaim = !update.freeze_gpu && !update.clear_all_pointers && reclaim_count > 0;
            let did_classify = !update.freeze_gpu && active_count > 0;

            if !update.freeze_gpu {
                let mut active_packed = [[0u32; 4]; 6];
                for (i, &lvl) in update.active_levels.iter().take(active_count).enumerate() {
                    active_packed[i >> 2][i & 3] = lvl;
                }
                // Coarsest 2 active levels act as lightweight proactive safety anchor (<1% of 524k atlas)
                // while 99% of the brick atlas is dedicated exclusively to ray-guided visible bricks.
                let proactive_coarse_min_level = if active_count == 0 {
                    CLIPMAP_LEVELS as u32
                } else {
                    update.active_levels[active_count.saturating_sub(2)]
                };
                let classify_params = ClassifyParamsGpu {
                    active_count: active_count as u32,
                    reclaim_count: reclaim_count as u32,
                    dirty_levels_lo: (update.dirty_levels_mask & 0xffff_ffff) as u32,
                    dirty_levels_hi: ((update.dirty_levels_mask >> 32) & 0xffff_ffff) as u32,
                    frame_index: frame_idx,
                    proactive_coarse_min_level,
                    _pad1: 0,
                    _pad2: 0,
                    active_levels: active_packed,
                };
                self.queue.write_buffer(
                    &self.classify_params_buf,
                    0,
                    bytemuck::bytes_of(&classify_params),
                );

                if did_reclaim {
                    let gpu_tasks: Vec<ReclaimTaskGpu> = update
                        .reclaim_tasks
                        .iter()
                        .take(reclaim_count)
                        .map(|t| ReclaimTaskGpu {
                            level: t.level,
                            full_clear: u32::from(t.full_clear),
                            x_mask_lo: (t.x_mask & 0xffff_ffff) as u32,
                            x_mask_hi: (t.x_mask >> 32) as u32,
                            y_mask_lo: (t.y_mask & 0xffff_ffff) as u32,
                            y_mask_hi: (t.y_mask >> 32) as u32,
                            z_mask_lo: (t.z_mask & 0xffff_ffff) as u32,
                            z_mask_hi: (t.z_mask >> 32) as u32,
                        })
                        .collect();
                    self.queue.write_buffer(
                        &self.reclaim_task_buf,
                        0,
                        bytemuck::cast_slice(&gpu_tasks),
                    );
                }
            }

            // Compute dirty/unconverged rail propagation subset BEFORE encoding passes
            let mut rail_l1_count: u32 = 0;
            let mut rail_run_levels: Vec<u32> = Vec::new();
            if !update.freeze_gpu {
                if update.clear_all_pointers {
                    self.rail_level_budget = [0; CLIPMAP_LEVELS];
                    self.prev_active_levels_mask = 0;
                    self.rail_bake_dirty.store(false, Ordering::Release);
                    self.last_seen_baked.store(0, Ordering::Release);
                    self.last_seen_freed.store(0, Ordering::Release);
                }
                if did_classify {
                    let mut cur_active_mask: u64 = 0;
                    for &lvl in update.active_levels.iter().take(active_count) {
                        if (lvl as usize) < CLIPMAP_LEVELS {
                            cur_active_mask |= 1u64 << lvl;
                        }
                    }
                    let newly_active_mask = cur_active_mask & !self.prev_active_levels_mask;
                    let mut dirty_mask = update.dirty_levels_mask | newly_active_mask;
                    if did_reclaim {
                        for t in update.reclaim_tasks.iter().take(reclaim_count) {
                            if (t.level as usize) < CLIPMAP_LEVELS {
                                dirty_mask |= 1u64 << t.level;
                            }
                        }
                    }
                    let gpu_bake_happened = self.rail_bake_dirty.swap(false, Ordering::AcqRel);
                    if gpu_bake_happened
                        || clipmap.bricks_baked_last_frame > 0
                        || clipmap.bricks_freed_last_frame > 0
                    {
                        dirty_mask |= cur_active_mask;
                    }
                    let mut rail_dirty_mask: u64 = 0;
                    let mut rail_packed = [[0u32; 4]; 6];
                    for &lvl in update.active_levels.iter().take(active_count) {
                        let li = lvl as usize;
                        if li >= CLIPMAP_LEVELS {
                            continue;
                        }
                        if ((dirty_mask >> lvl) & 1) != 0 {
                            self.rail_level_budget[li] = RAIL_CONVERGE_ITERS;
                        }
                        if self.rail_level_budget[li] > 0 {
                            let idx = rail_run_levels.len();
                            if idx < MAX_ACTIVE_LEVELS {
                                rail_packed[idx >> 2][idx & 3] = lvl;
                                rail_run_levels.push(lvl);
                                rail_dirty_mask |= 1u64 << lvl;
                            }
                        }
                    }
                    self.prev_active_levels_mask = cur_active_mask;
                    rail_l1_count = rail_run_levels.len() as u32;
                    if rail_l1_count > 0 {
                        let rail_params = RailParamsGpu {
                            rail_l1_count,
                            dirty_mask_lo: (rail_dirty_mask & 0xffff_ffff) as u32,
                            dirty_mask_hi: ((rail_dirty_mask >> 32) & 0xffff_ffff) as u32,
                            _pad0: 0,
                            rail_levels: rail_packed,
                        };
                        self.queue.write_buffer(
                            &self.rail_params_buf,
                            0,
                            bytemuck::bytes_of(&rail_params),
                        );
                    }
                }
            }
            let did_rails = did_classify && rail_l1_count > 0 && !self.freeze_rails;

            #[cfg(feature = "debug_vis")]
            let t_enc0 = now_ms();
            #[cfg(feature = "debug_vis")]
            let record_ts = self
                .debug
                .timestamps
                .as_ref()
                .map(|ts| !ts.in_flight.load(Ordering::Acquire))
                .unwrap_or(false);

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("SolarSDFFrameEncoder"),
                });

            // 1. Optional full clear + GPU free-stack reset, OR 2-stage toroidal macro-page & sub-page reclamation
            if !update.freeze_gpu {
                if update.clear_all_pointers {
                    encoder.clear_buffer(&self.page_grid_buf, 0, None);
                    encoder.clear_buffer(&self.sub_page_buf, 0, None);
                    encoder.clear_buffer(&self.demand_buf, 0, None);
                    encoder.clear_buffer(&self.l1_rails_buf, 0, None);
                    encoder.clear_buffer(&self.l2_rails_buf, 0, None);
                    self.rail_iterations = 0;
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("ResetAllocatorPass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.reset_alloc_pipeline);
                    cpass.set_bind_group(0, &self.reset_alloc_bg, &[]);
                    cpass.dispatch_workgroups(ATLAS_MAX_BRICKS.div_ceil(64), 1, 1);
                } else if !l1_slots_to_clear.is_empty() {
                    let slot_plane_bytes = (L1_RAIL_WORDS_PER_SLOT * std::mem::size_of::<u32>()) as u64;
                    for &slot in &l1_slots_to_clear {
                        for d in 0..NUM_RAIL_DIRS {
                            let off = ((d * L1_RAIL_SLOTS + slot) as u64) * slot_plane_bytes;
                            encoder.clear_buffer(&self.l1_rails_buf, off, Some(slot_plane_bytes));
                        }
                    }
                }

                // Reset per-frame counters & snapshot dirty level bits before reclamation/classify
                if did_reclaim || did_classify {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("PrepareFramePass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.prepare_frame_pipeline);
                    cpass.set_bind_group(0, &self.prepare_frame_bg, &[]);
                    cpass.dispatch_workgroups(1, 1, 1);
                }

                if did_reclaim {
                    #[cfg(feature = "debug_vis")]
                    let rec_ts = if record_ts {
                        self.debug.timestamps.as_ref().map(|ts| {
                            wgpu::ComputePassTimestampWrites {
                                query_set: &ts.query_set,
                                beginning_of_pass_write_index: Some(0),
                                end_of_pass_write_index: Some(1),
                            }
                        })
                    } else {
                        None
                    };
                    #[cfg(not(feature = "debug_vis"))]
                    let rec_ts = None;

                    {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("ReclaimPagesPass"),
                            timestamp_writes: rec_ts,
                        });
                        cpass.set_pipeline(&self.reclaim_pages_pipeline);
                        cpass.set_bind_group(0, &self.reclaim_pages_bg, &[]);
                        cpass.dispatch_workgroups(16, 16, 16 * (reclaim_count as u32));
                        cpass.set_pipeline(&self.clear_reclaimed_l1_rails_pipeline);
                        cpass.set_bind_group(0, &self.clear_reclaimed_l1_rails_bg, &[]);
                        cpass.dispatch_workgroups(16, 16, 16 * (reclaim_count as u32));
                    }
                }

                // 1b. Off-frustum & over-detailed L2 sub-page eviction (activates when free bricks < 163k or subs < 6k)
                if did_classify {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("EvictOffscreenPass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.evict_offscreen_pipeline);
                    cpass.set_bind_group(0, &self.evict_offscreen_bg, &[]);
                    cpass.dispatch_workgroups((MAX_SUB_PAGES as u32).div_ceil(64), 1, 1);
                }

                // 1c. Stage 2 indirect L2 brick reclamation for both scrolled-out and evicted sub-pages
                if did_reclaim || did_classify {
                    {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("PrepareReclaimSubIndirectPass"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(&self.prepare_reclaim_sub_indirect_pipeline);
                        cpass.set_bind_group(0, &self.prepare_reclaim_sub_indirect_bg, &[]);
                        cpass.dispatch_workgroups(1, 1, 1);
                    }
                    {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("ReclaimSubPagesPass"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(&self.reclaim_sub_pages_pipeline);
                        cpass.set_bind_group(0, &self.reclaim_sub_pages_bg, &[]);
                        cpass.dispatch_workgroups_indirect(&self.reclaim_sub_indirect_buf, 0);
                        cpass.set_pipeline(&self.clear_reclaimed_l2_rails_pipeline);
                        cpass.set_bind_group(0, &self.clear_reclaimed_l2_rails_bg, &[]);
                        cpass.dispatch_workgroups_indirect(&self.reclaim_sub_indirect_buf, 0);
                    }
                }

                // 2. Hybrid proactive-coarse + ray-guided 2-level sparse classification & brick baking
                if did_classify {
                    {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("PrepareCapsPass"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(&self.prepare_caps_pipeline);
                        cpass.set_bind_group(0, &self.prepare_caps_bg, &[]);
                        cpass.dispatch_workgroups(1, 1, 1);
                    }

                    // 2a. Classify dirty 64^3 macro-pages & proactively queue coarse anchor / core bubble
                    {
                        #[cfg(feature = "debug_vis")]
                        let cp_ts = if record_ts {
                            self.debug.timestamps.as_ref().map(|ts| {
                                wgpu::ComputePassTimestampWrites {
                                    query_set: &ts.query_set,
                                    beginning_of_pass_write_index: Some(2),
                                    end_of_pass_write_index: Some(3),
                                }
                            })
                        } else {
                            None
                        };
                        #[cfg(not(feature = "debug_vis"))]
                        let cp_ts = None;

                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("ClassifyPagesPass"),
                            timestamp_writes: cp_ts,
                        });
                        cpass.set_pipeline(&self.classify_pages_pipeline);
                        cpass.set_bind_group(0, &self.classify_pages_bg, &[]);
                        cpass.dispatch_workgroups(16, 16, 16 * (active_count as u32));
                    }

                    // 2b. Allocate L2 sub-pages for ray-demanded & proactive surface macro-pages
                    {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("AllocDemandPagesPass"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(&self.alloc_demand_pages_pipeline);
                        cpass.set_bind_group(0, &self.alloc_demand_pages_bg, &[]);
                        cpass.dispatch_workgroups((MAX_DEMAND_PAGES as u32).div_ceil(64), 1, 1);
                    }

                    // 2c. Allocate bricks for exact visible L2 cells demanded by previous frame's fs_main
                    {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("AllocDemandBricksPass"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(&self.alloc_demand_bricks_pipeline);
                        cpass.set_bind_group(0, &self.alloc_demand_bricks_bg, &[]);
                        cpass.dispatch_workgroups((MAX_BRICKS_PER_FRAME as u32).div_ceil(64), 1, 1);
                    }

                    // 2d. Classify all 8^3 brick cells inside newly allocated L2 sub-pages (indirect)
                    {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("PrepareSubClassifyIndirectPass"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(&self.prepare_sub_classify_indirect_pipeline);
                        cpass.set_bind_group(0, &self.prepare_sub_classify_indirect_bg, &[]);
                        cpass.dispatch_workgroups(1, 1, 1);
                    }
                    {
                        #[cfg(feature = "debug_vis")]
                        let cs_ts = if record_ts {
                            self.debug.timestamps.as_ref().map(|ts| {
                                wgpu::ComputePassTimestampWrites {
                                    query_set: &ts.query_set,
                                    beginning_of_pass_write_index: Some(4),
                                    end_of_pass_write_index: Some(5),
                                }
                            })
                        } else {
                            None
                        };
                        #[cfg(not(feature = "debug_vis"))]
                        let cs_ts = None;

                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("ClassifySubPagesPass"),
                            timestamp_writes: cs_ts,
                        });
                        cpass.set_pipeline(&self.classify_sub_pages_pipeline);
                        cpass.set_bind_group(0, &self.classify_sub_pages_bg, &[]);
                        cpass.dispatch_workgroups_indirect(&self.classify_sub_indirect_buf, 0);
                    }

                    {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("PrepareBakeIndirectPass"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(&self.prepare_bake_indirect_pipeline);
                        cpass.set_bind_group(0, &self.prepare_bake_indirect_bg, &[]);
                        cpass.dispatch_workgroups(1, 1, 1);
                    }

                    // 3. Indirect GPU brick baking directly into 256x256x1024 rgba8snorm 3D atlas (zero copies!)
                    {
                        #[cfg(feature = "debug_vis")]
                        let bake_ts = if record_ts {
                            self.debug.timestamps.as_ref().map(|ts| {
                                wgpu::ComputePassTimestampWrites {
                                    query_set: &ts.query_set,
                                    beginning_of_pass_write_index: Some(6),
                                    end_of_pass_write_index: Some(7),
                                }
                            })
                        } else {
                            None
                        };
                        #[cfg(not(feature = "debug_vis"))]
                        let bake_ts = None;

                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("BakeBricksPass"),
                            timestamp_writes: bake_ts,
                        });
                        cpass.set_pipeline(&self.bake_brick_pipeline);
                        cpass.set_bind_group(0, &self.bake_brick_bg, &[]);
                        cpass.dispatch_workgroups_indirect(&self.bake_indirect_buf, 0);
                    }

                    // 3a. 26-Direction Cone-Safe Cell Rail Propagation Pass (GATED strictly to dirty/unconverged levels!)
                    if did_rails {
                        encoder.clear_buffer(&self.rail_state_buf, 0, Some(16));
                        #[cfg(feature = "debug_vis")]
                        let rail_ts = if record_ts {
                            self.debug.timestamps.as_ref().map(|ts| {
                                wgpu::ComputePassTimestampWrites {
                                    query_set: &ts.query_set,
                                    beginning_of_pass_write_index: Some(20),
                                    end_of_pass_write_index: Some(21),
                                }
                            })
                        } else {
                            None
                        };
                        #[cfg(not(feature = "debug_vis"))]
                        let rail_ts = None;

                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("PropagateRailsPass"),
                            timestamp_writes: rail_ts,
                        });
                        cpass.set_pipeline(&self.build_active_sub_pages_pipeline);
                        cpass.set_bind_group(0, &self.build_active_sub_pages_bg, &[]);
                        cpass.dispatch_workgroups((MAX_SUB_PAGES as u32).div_ceil(64), 1, 1);

                        cpass.set_pipeline(&self.prepare_l2_rails_indirect_pipeline);
                        cpass.set_bind_group(0, &self.prepare_l2_rails_indirect_bg, &[]);
                        cpass.dispatch_workgroups(1, 1, 1);

                        cpass.set_pipeline(&self.propagate_l1_rails_pipeline);
                        cpass.set_bind_group(0, &self.propagate_l1_rails_bg, &[]);
                        cpass.dispatch_workgroups(16, 16, 16 * rail_l1_count);

                        cpass.set_pipeline(&self.propagate_l2_rails_pipeline);
                        cpass.set_bind_group(0, &self.propagate_l2_rails_bg, &[]);
                        cpass.dispatch_workgroups_indirect(&self.l2_rails_indirect_buf, 0);

                        self.rail_iterations = self.rail_iterations.saturating_add(1);
                        for lvl in &rail_run_levels {
                            let li = *lvl as usize;
                            self.rail_level_budget[li] = self.rail_level_budget[li].saturating_sub(1);
                        }
                    }
                }

                // Clear lock-free demand buffer AFTER compute consumes previous frame's requests
                // and BEFORE fs_main populates fresh visible page & brick demands for next frame!
                encoder.clear_buffer(&self.demand_buf, 0, None);
            }

            // 3b. Quarter-Res Conservative Cone-Marching Depth Pre-Pass (width/4 x height/4 R32Float)
            #[cfg(feature = "debug_vis")]
            let did_prepass = !use_debug;
            #[cfg(not(feature = "debug_vis"))]
            let did_prepass = true;

            if did_prepass {
                #[cfg(feature = "debug_vis")]
                let pre_ts = if record_ts {
                    self.debug.timestamps.as_ref().map(|ts| {
                        wgpu::RenderPassTimestampWrites {
                            query_set: &ts.query_set,
                            beginning_of_pass_write_index: Some(18),
                            end_of_pass_write_index: Some(19),
                        }
                    })
                } else {
                    None
                };
                #[cfg(not(feature = "debug_vis"))]
                let pre_ts = None;

                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("DepthPrepassPass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.prepass_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: pre_ts,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rpass.set_pipeline(&self.prepass_pipeline);
                rpass.set_bind_group(0, &self.prepass_bg, &[]);
                rpass.draw(0..3, 0..1);
            }

            // 4. Primary Fullscreen Ray-March Pass -> Linear HDR target (no depth buffer)
            #[cfg(feature = "debug_vis")]
            let run_debug_raymarch = use_debug;
            #[cfg(not(feature = "debug_vis"))]
            let run_debug_raymarch = false;

            if run_debug_raymarch {
                #[cfg(feature = "debug_vis")]
                {
                    let rm_ts = if record_ts {
                        self.debug.timestamps.as_ref().map(|ts| {
                            wgpu::RenderPassTimestampWrites {
                                query_set: &ts.query_set,
                                beginning_of_pass_write_index: Some(8),
                                end_of_pass_write_index: Some(9),
                            }
                        })
                    } else {
                        None
                    };

                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("RaymarchDebugHdrPass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.hdr_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: rm_ts,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    rpass.set_pipeline(&self.debug.raymarch_debug_pipeline);
                    rpass.set_bind_group(0, &self.debug.raymarch_debug_bg, &[]);
                    rpass.draw(0..3, 0..1);
                }
            } else {
                // Wavefront 3-Stage Compute Raymarcher (Split Traversal + Compacted Tail + Screen-Coherent Shade):
                // 4a (cs_raymarch_primary / slim): 8x8 traversal -> gbuf + tail_queue [timestamps 8..9].
                // 4b+4c (cs_prepare_tail_indirect + cs_raymarch_tail): compacted tail -> gbuf [timestamps 22..23].
                // 4d (cs_raymarch_shade): 100% screen-coherent 8x8 PBR/shadow/AO/atmo -> hdr_out [timestamps 24..25].
                encoder.clear_buffer(&self.tail_state_buf, 0, Some(64));
                let gx = self.width.div_ceil(8);
                let gy = self.height.div_ceil(8);
                let rm_bg0 = &self.raymarch_bg0;

                let use_legacy_fat = (self.raymarch_ablation_mask & 32768) != 0;

                {
                    #[cfg(feature = "debug_vis")]
                    let prim_ts = if record_ts {
                        self.debug.timestamps.as_ref().map(|ts| {
                            wgpu::ComputePassTimestampWrites {
                                query_set: &ts.query_set,
                                beginning_of_pass_write_index: Some(8),
                                end_of_pass_write_index: Some(9),
                            }
                        })
                    } else {
                        None
                    };
                    #[cfg(not(feature = "debug_vis"))]
                    let prim_ts = None;

                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("RaymarchPrimaryPass"),
                        timestamp_writes: prim_ts,
                    });
                    if use_legacy_fat {
                        cpass.set_pipeline(&self.raymarch_primary_pipeline);
                    } else {
                        cpass.set_pipeline(&self.raymarch_primary_slim_pipeline);
                    }
                    cpass.set_bind_group(0, rm_bg0, &[]);
                    cpass.set_bind_group(1, &self.raymarch_march_bg1, &[]);
                    cpass.dispatch_workgroups(gx, gy, 1);
                }

                {
                    #[cfg(feature = "debug_vis")]
                    let tail_ts = if record_ts {
                        self.debug.timestamps.as_ref().map(|ts| {
                            wgpu::ComputePassTimestampWrites {
                                query_set: &ts.query_set,
                                beginning_of_pass_write_index: Some(22),
                                end_of_pass_write_index: Some(23),
                            }
                        })
                    } else {
                        None
                    };
                    #[cfg(not(feature = "debug_vis"))]
                    let tail_ts = None;

                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("RaymarchTailPass"),
                        timestamp_writes: tail_ts,
                    });
                    cpass.set_pipeline(&self.prepare_tail_indirect_pipeline);
                    cpass.set_bind_group(0, &self.prepare_tail_bg, &[]);
                    cpass.dispatch_workgroups(1, 1, 1);

                    if use_legacy_fat {
                        cpass.set_pipeline(&self.raymarch_tail_pipeline);
                        cpass.set_bind_group(0, rm_bg0, &[]);
                        cpass.set_bind_group(1, &self.raymarch_march_bg1, &[]);
                        cpass.dispatch_workgroups_indirect(&self.tail_indirect_buf, 0);
                    } else {
                        cpass.set_pipeline(&self.raymarch_tail_slim_pipeline);
                        cpass.set_bind_group(0, rm_bg0, &[]);
                        cpass.set_bind_group(1, &self.raymarch_march_bg1, &[]);
                        cpass.dispatch_workgroups_indirect(&self.tail_indirect_buf, 0);

                        cpass.set_pipeline(&self.prepare_analytic_tail_indirect_pipeline);
                        cpass.set_bind_group(0, &self.prepare_analytic_tail_bg, &[]);
                        cpass.dispatch_workgroups(1, 1, 1);

                        cpass.set_pipeline(&self.raymarch_tail_analytic_pipeline);
                        cpass.set_bind_group(0, rm_bg0, &[]);
                        cpass.set_bind_group(1, &self.raymarch_march_bg1, &[]);
                        cpass.dispatch_workgroups_indirect(&self.tail_indirect_buf, 16);
                    }
                }

                {
                    #[cfg(feature = "debug_vis")]
                    let shade_ts = if record_ts {
                        self.debug.timestamps.as_ref().map(|ts| {
                            wgpu::ComputePassTimestampWrites {
                                query_set: &ts.query_set,
                                beginning_of_pass_write_index: Some(24),
                                end_of_pass_write_index: Some(25),
                            }
                        })
                    } else {
                        None
                    };
                    #[cfg(not(feature = "debug_vis"))]
                    let shade_ts = None;

                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("RaymarchShadePass"),
                        timestamp_writes: shade_ts,
                    });
                    cpass.set_pipeline(&self.raymarch_shade_pipeline);
                    cpass.set_bind_group(0, rm_bg0, &[]);
                    cpass.set_bind_group(1, &self.raymarch_shade_bg1, &[]);
                    cpass.dispatch_workgroups(gx, gy, 1);
                }
            }

            // 5. Sub-Pixel Dot Pass (additive into Linear HDR target)
            {
                #[cfg(feature = "debug_vis")]
                let sp_ts = if record_ts {
                    self.debug.timestamps.as_ref().map(|ts| {
                        wgpu::RenderPassTimestampWrites {
                            query_set: &ts.query_set,
                            beginning_of_pass_write_index: Some(10),
                            end_of_pass_write_index: Some(11),
                        }
                    })
                } else {
                    None
                };
                #[cfg(not(feature = "debug_vis"))]
                let sp_ts = None;

                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("SubpixelDotPass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.hdr_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: sp_ts,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                #[cfg(feature = "debug_vis")]
                if use_debug {
                    rpass.set_pipeline(&self.debug.subpixel_debug_pipeline);
                    rpass.set_bind_group(0, &self.debug.subpixel_debug_bg, &[]);
                } else {
                    rpass.set_pipeline(&self.subpixel_pipeline);
                    rpass.set_bind_group(0, &self.subpixel_bg, &[]);
                }
                #[cfg(not(feature = "debug_vis"))]
                {
                    rpass.set_pipeline(&self.subpixel_pipeline);
                    rpass.set_bind_group(0, &self.subpixel_bg, &[]);
                }
                rpass.draw(0..3, 0..1);
            }

            // 6. Simple Half-Res Separable Bloom (H then V)
            {
                #[cfg(feature = "debug_vis")]
                let bh_ts = if record_ts {
                    self.debug.timestamps.as_ref().map(|ts| {
                        wgpu::RenderPassTimestampWrites {
                            query_set: &ts.query_set,
                            beginning_of_pass_write_index: Some(12),
                            end_of_pass_write_index: Some(13),
                        }
                    })
                } else {
                    None
                };
                #[cfg(not(feature = "debug_vis"))]
                let bh_ts = None;

                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("BloomHPass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.bloom_a_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: bh_ts,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rpass.set_pipeline(&self.bloom_h_pipeline);
                rpass.set_bind_group(0, &self.bloom_h_bg, &[]);
                rpass.draw(0..3, 0..1);
            }
            {
                #[cfg(feature = "debug_vis")]
                let bv_ts = if record_ts {
                    self.debug.timestamps.as_ref().map(|ts| {
                        wgpu::RenderPassTimestampWrites {
                            query_set: &ts.query_set,
                            beginning_of_pass_write_index: Some(14),
                            end_of_pass_write_index: Some(15),
                        }
                    })
                } else {
                    None
                };
                #[cfg(not(feature = "debug_vis"))]
                let bv_ts = None;

                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("BloomVPass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.bloom_b_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: bv_ts,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rpass.set_pipeline(&self.bloom_v_pipeline);
                rpass.set_bind_group(0, &self.bloom_v_bg, &[]);
                rpass.draw(0..3, 0..1);
            }

            // 7. Final HDR + Bloom Composite & Tonemap to Swapchain Canvas (or Headless Target)
            #[cfg(target_arch = "wasm32")]
            let frame_tex = match self.surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(t)
                | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
                wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                    self.surface.configure(&self.device, &self.config);
                    return;
                }
                _ => return,
            };
            #[cfg(target_arch = "wasm32")]
            let swap_view_owned = frame_tex
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            #[cfg(target_arch = "wasm32")]
            let swap_view = &swap_view_owned;
            #[cfg(all(not(target_arch = "wasm32"), feature = "desktop"))]
            let frame_tex_opt = if let Some((ref surface, ref config)) = self.desktop_surface {
                match surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(t)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(t) => Some(t),
                    wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                        surface.configure(&self.device, config);
                        return;
                    }
                    _ => return,
                }
            } else {
                None
            };
            #[cfg(all(not(target_arch = "wasm32"), feature = "desktop"))]
            let swap_view_owned = frame_tex_opt
                .as_ref()
                .map(|t| t.texture.create_view(&wgpu::TextureViewDescriptor::default()));
            #[cfg(all(not(target_arch = "wasm32"), feature = "desktop"))]
            let swap_view = swap_view_owned.as_ref().unwrap_or(&self.headless_view);
            #[cfg(all(not(target_arch = "wasm32"), not(feature = "desktop")))]
            let swap_view = &self.headless_view;

            {
                #[cfg(feature = "debug_vis")]
                let comp_ts = if record_ts {
                    self.debug.timestamps.as_ref().map(|ts| {
                        wgpu::RenderPassTimestampWrites {
                            query_set: &ts.query_set,
                            beginning_of_pass_write_index: Some(16),
                            end_of_pass_write_index: Some(17),
                        }
                    })
                } else {
                    None
                };
                #[cfg(not(feature = "debug_vis"))]
                let comp_ts = None;

                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("CompositePass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: swap_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: comp_ts,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                #[cfg(feature = "debug_vis")]
                if use_debug {
                    rpass.set_pipeline(&self.debug.composite_debug_pipeline);
                    rpass.set_bind_group(0, &self.debug.composite_debug_bg, &[]);
                } else {
                    rpass.set_pipeline(&self.composite_pipeline);
                    rpass.set_bind_group(0, &self.composite_bg, &[]);
                }
                #[cfg(not(feature = "debug_vis"))]
                {
                    rpass.set_pipeline(&self.composite_pipeline);
                    rpass.set_bind_group(0, &self.composite_bg, &[]);
                }
                rpass.draw(0..3, 0..1);
            }

            #[cfg(feature = "desktop")]
            if let Some(cb) = overlay_cb {
                let (sw, sh) = self
                    .desktop_surface
                    .as_ref()
                    .map(|(_, cfg)| (cfg.width, cfg.height))
                    .unwrap_or((self.width, self.height));
                cb(
                    &self.device,
                    &self.queue,
                    &mut encoder,
                    swap_view,
                    sw,
                    sh,
                );
            }

            // Non-blocking 16-byte GPU allocator telemetry copy [free_top, job_count, total_baked, total_freed]
            let do_stats_copy = !update.freeze_gpu
                && !self.stats_in_flight.load(Ordering::Acquire);
            if do_stats_copy {
                encoder.copy_buffer_to_buffer(
                    &self.alloc_state_buf,
                    0,
                    &self.stats_readback_buf,
                    0,
                    STATS_READBACK_BYTES,
                );
            }

            // Optional async readbacks (Click-to-Probe & Bitmask Brick Z-Slice Inspector)
            #[cfg(feature = "debug_vis")]
            let do_slice_copy: Option<u32> = if let Some(z) = request_atlas_slice_z {
                if !self.debug.slice_in_flight.load(Ordering::Acquire) {
                    let z_clamped = z.min(ATLAS_TEXEL_DIM_Z - 1);
                    let bz = z_clamped / 8;
                    encoder.copy_texture_to_buffer(
                        wgpu::TexelCopyTextureInfo {
                            texture: &self.brick_occ_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d {
                                x: 0,
                                y: bz * 4,
                                z: 0,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyBufferInfo {
                            buffer: &self.debug.atlas_slice_readback_buf,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(BRICK_OCC_TEX_WIDTH * 16),
                                rows_per_image: Some(4),
                            },
                        },
                        wgpu::Extent3d {
                            width: BRICK_OCC_TEX_WIDTH,
                            height: 4,
                            depth_or_array_layers: 1,
                        },
                    );
                    Some(z_clamped)
                } else {
                    None
                }
            } else {
                None
            };

            #[cfg(feature = "debug_vis")]
            if trigger_probe {
                encoder.copy_buffer_to_buffer(
                    &self.debug.probe_out_buf,
                    0,
                    &self.debug.probe_readback_buf,
                    0,
                    std::mem::size_of::<DebugProbeOutGpu>() as u64,
                );
            }

            #[cfg(feature = "debug_vis")]
            if record_ts {
                if let Some(ts) = &self.debug.timestamps {
                    encoder.resolve_query_set(&ts.query_set, 0..TS_QUERY_COUNT, &ts.resolve_buf, 0);
                    encoder.copy_buffer_to_buffer(
                        &ts.resolve_buf,
                        0,
                        &ts.readback_buf,
                        0,
                        TS_BUF_BYTES,
                    );
                }
            }

            self.queue.submit(std::iter::once(encoder.finish()));
            #[cfg(target_arch = "wasm32")]
            self.queue.present(frame_tex);
            #[cfg(all(not(target_arch = "wasm32"), feature = "desktop"))]
            if let Some(frame_tex) = frame_tex_opt {
                self.queue.present(frame_tex);
            }

            #[cfg(feature = "debug_vis")]
            {
                let t_done = now_ms();
                self.debug.last_cpu_timings = ((t_enc0 - t_pack0) as f32, (t_done - t_enc0) as f32);
            }

            if do_stats_copy {
                self.stats_in_flight.store(true, Ordering::Release);
                let buf = Arc::clone(&self.stats_readback_buf);
                let in_flight = Arc::clone(&self.stats_in_flight);
                let slot = Arc::clone(&self.stats_result);
                let bake_dirty = Arc::clone(&self.rail_bake_dirty);
                let last_baked = Arc::clone(&self.last_seen_baked);
                let last_freed = Arc::clone(&self.last_seen_freed);
                let slice = buf.slice(..);
                let buf_cb = Arc::clone(&buf);
                slice.map_async(wgpu::MapMode::Read, move |res| {
                    if res.is_ok() {
                        if let Ok(mapped) = buf_cb.slice(..).get_mapped_range() {
                            if mapped.len() >= STATS_READBACK_BYTES as usize {
                                let vals: &[u32] =
                                    bytemuck::cast_slice(&mapped[..STATS_READBACK_BYTES as usize]);
                                let prev_b = last_baked.swap(vals[2], Ordering::AcqRel);
                                let prev_f = last_freed.swap(vals[3], Ordering::AcqRel);
                                if vals[1] > 0 || vals[2] != prev_b || vals[3] != prev_f {
                                    bake_dirty.store(true, Ordering::Release);
                                }
                                if let Ok(mut guard) = slot.lock() {
                                    *guard = Some([vals[0], vals[1], vals[2], vals[3]]);
                                }
                            }
                        }
                        buf_cb.unmap();
                    }
                    in_flight.store(false, Ordering::Release);
                });
            }

            #[cfg(feature = "debug_vis")]
            if record_ts {
                if let Some(ts) = &self.debug.timestamps {
                    ts.in_flight.store(true, Ordering::Release);
                    let buf = Arc::clone(&ts.readback_buf);
                    let in_flight = Arc::clone(&ts.in_flight);
                    let slot = Arc::clone(&ts.result);
                    let period_ns = ts.period_ns as f64;
                    let slice = buf.slice(..);
                    let buf_cb = Arc::clone(&buf);
                    slice.map_async(wgpu::MapMode::Read, move |res| {
                        if res.is_ok() {
                            if let Ok(mapped) = buf_cb.slice(..).get_mapped_range() {
                                if mapped.len() >= (TS_QUERY_COUNT as usize) * 8 {
                                    let q: &[u64] = bytemuck::cast_slice(
                                        &mapped[..(TS_QUERY_COUNT as usize) * 8],
                                    );
                                    let diff_ms = |s: usize, e: usize| -> f32 {
                                        if q[e] >= q[s] {
                                            ((q[e] - q[s]) as f64 * period_ns * 1e-6) as f32
                                        } else {
                                            0.0
                                        }
                                    };
                                    let reclaim_ms = if did_reclaim { diff_ms(0, 1) } else { 0.0 };
                                    let classify_ms = if did_classify {
                                        diff_ms(2, 3) + diff_ms(4, 5)
                                    } else {
                                        0.0
                                    };
                                    let prepass_ms = if did_prepass { diff_ms(18, 19) } else { 0.0 };
                                    let raymarch_primary_ms = diff_ms(8, 9);
                                    let raymarch_tail_ms = if run_debug_raymarch {
                                        0.0
                                    } else {
                                        diff_ms(22, 23)
                                    };
                                    let raymarch_shade_ms = if run_debug_raymarch {
                                        0.0
                                    } else {
                                        diff_ms(24, 25)
                                    };
                                    let gpu_t = GpuPassTimings {
                                        supported: true,
                                        update_pointers_ms: reclaim_ms + classify_ms,
                                        bake_bricks_ms: if did_classify {
                                            diff_ms(6, 7)
                                        } else {
                                            0.0
                                        },
                                        propagate_rails_ms: if did_rails {
                                            diff_ms(20, 21)
                                        } else {
                                            0.0
                                        },
                                        prepass_ms,
                                        raymarch_primary_ms,
                                        raymarch_tail_ms,
                                        raymarch_shade_ms,
                                        raymarch_ms: prepass_ms
                                            + raymarch_primary_ms
                                            + raymarch_tail_ms
                                            + raymarch_shade_ms,
                                        subpixel_ms: diff_ms(10, 11),
                                        bloom_h_ms: diff_ms(12, 13),
                                        bloom_v_ms: diff_ms(14, 15),
                                        composite_ms: diff_ms(16, 17),
                                    };
                                    if let Ok(mut guard) = slot.lock() {
                                        *guard = Some(gpu_t);
                                    }
                                }
                            }
                            buf_cb.unmap();
                        }
                        in_flight.store(false, Ordering::Release);
                    });
                }
            }

            #[cfg(feature = "debug_vis")]
            if trigger_probe {
                self.debug.probe_in_flight.store(true, Ordering::Release);
                let buf = Arc::clone(&self.debug.probe_readback_buf);
                let in_flight = Arc::clone(&self.debug.probe_in_flight);
                let slot = Arc::clone(&self.debug.probe_result);
                let slice = buf.slice(..);
                let buf_cb = Arc::clone(&buf);
                slice.map_async(wgpu::MapMode::Read, move |res| {
                    if res.is_ok() {
                        if let Ok(mapped) = buf_cb.slice(..).get_mapped_range() {
                            if mapped.len() >= std::mem::size_of::<DebugProbeOutGpu>() {
                                let val: DebugProbeOutGpu = *bytemuck::from_bytes(
                                    &mapped[..std::mem::size_of::<DebugProbeOutGpu>()],
                                );
                                if let Ok(mut guard) = slot.lock() {
                                    *guard = Some(val);
                                }
                            }
                        }
                        buf_cb.unmap();
                    }
                    in_flight.store(false, Ordering::Release);
                });
            }

            #[cfg(feature = "debug_vis")]
            if let Some(z_clamped) = do_slice_copy {
                self.debug.slice_in_flight.store(true, Ordering::Release);
                let buf = Arc::clone(&self.debug.atlas_slice_readback_buf);
                let in_flight = Arc::clone(&self.debug.slice_in_flight);
                let slot = Arc::clone(&self.debug.slice_result);
                let slice = buf.slice(..);
                let buf_cb = Arc::clone(&buf);
                let local_z = (z_clamped & 7) as usize;
                let expected_bytes = (BRICK_OCC_TEX_WIDTH as usize) * 4 * 16; // 262,144 B = 4096 bricks * 64 B
                slice.map_async(wgpu::MapMode::Read, move |res| {
                    if res.is_ok() {
                        if let Ok(mapped) = buf_cb.slice(..).get_mapped_range() {
                            if mapped.len() >= expected_bytes {
                                let dim = ATLAS_TEXEL_DIM as usize;
                                let mut signed = vec![127i8; dim * dim];
                                for by in 0..64usize {
                                    for bx in 0..64usize {
                                        let brick_in_slice = (by << 6) | bx;
                                        let b_off = brick_in_slice * 64;
                                        let w0_off = b_off + (local_z * 2) * 4;
                                        let w0 = u32::from_le_bytes([
                                            mapped[w0_off],
                                            mapped[w0_off + 1],
                                            mapped[w0_off + 2],
                                            mapped[w0_off + 3],
                                        ]);
                                        let w1 = u32::from_le_bytes([
                                            mapped[w0_off + 4],
                                            mapped[w0_off + 5],
                                            mapped[w0_off + 6],
                                            mapped[w0_off + 7],
                                        ]);
                                        for ly in 0..8usize {
                                            let word = if ly < 4 { w0 } else { w1 };
                                            let row_bits = (word >> ((ly & 3) * 8)) & 0xFF;
                                            let py = by * 8 + ly;
                                            let px_base = bx * 8;
                                            for lx in 0..8usize {
                                                if ((row_bits >> lx) & 1) != 0 {
                                                    signed[py * dim + px_base + lx] = -127i8;
                                                }
                                            }
                                        }
                                    }
                                }
                                if let Ok(mut guard) = slot.lock() {
                                    *guard = Some(signed);
                                }
                            }
                        }
                        buf_cb.unmap();
                    }
                    in_flight.store(false, Ordering::Release);
                });
            }

            // In headless native benchmark mode, wait for GPU completion & timestamp readback every frame
            #[cfg(not(target_arch = "wasm32"))]
            {
                let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            }
        }
    }
}

#[cfg(any(target_arch = "wasm32", feature = "native_bench"))]
pub use gpu::WebGpuRenderer;

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_wgsl(name: &str, src: &str) {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("WGSL parse failed for {name}:\n{}", e.emit_to_string(src)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("WGSL validation failed for {name}:\n{e:?}"));
    }

    #[test]
    fn gpu_struct_sizes_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<FrameUniformsGpu>(), 96);
        assert_eq!(std::mem::size_of::<StarGpu>(), 32);
        assert_eq!(std::mem::size_of::<BodyGpu>(), 320);
        assert_eq!(std::mem::size_of::<LevelMetaGpu>(), 32);
        assert_eq!(std::mem::size_of::<BrickJobGpu>(), 32);
        assert_eq!(std::mem::size_of::<SubPageJobGpu>(), 32);
        assert_eq!(std::mem::size_of::<ReclaimTaskGpu>(), 32);
        assert_eq!(std::mem::size_of::<ClassifyParamsGpu>(), 128);
        assert_eq!(std::mem::size_of::<MaterialPbrGpu>(), 80);
    }

    #[test]
    fn all_wgsl_shaders_parse_and_validate_strictly() {
        validate_wgsl("bake_brick", &format!("{SDF_WGSL}\n{BAKE_BRICK_WGSL}"));
        validate_wgsl("rails", RAILS_WGSL);
        validate_wgsl("raymarch", &format!("{SDF_WGSL}\n{RAYMARCH_WGSL}"));
        validate_wgsl("raymarch_primary_slim", RAYMARCH_PRIMARY_SLIM_WGSL);
        validate_wgsl("prepare_tail", PREPARE_TAIL_WGSL);
        validate_wgsl("subpixel", &format!("{SDF_WGSL}\n{SUBPIXEL_WGSL}"));

        #[cfg(feature = "debug_vis")]
        {
            validate_wgsl(
                "raymarch_debug",
                &format!("{SDF_WGSL}\n{RAYMARCH_DEBUG_WGSL}"),
            );
            validate_wgsl(
                "subpixel_debug",
                &format!("{SDF_WGSL}\n{SUBPIXEL_DEBUG_WGSL}"),
            );
        }
        #[cfg(not(target_arch = "wasm32"))]
        validate_wgsl("bench_visual", BENCH_VISUAL_WGSL);
    }
}
