use bytemuck::{Pod, Zeroable};

use crate::clipmap::{CLIPMAP_LEVELS, ClipmapManager, toroidal_mod};
#[cfg(any(target_arch = "wasm32", feature = "native_bench"))]
use crate::clipmap::{ClipmapUpdateOutput, MAX_ACTIVE_LEVELS, MAX_BRICKS_PER_FRAME};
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
pub const MATERIALS_PER_BODY: usize = 32;
pub const TOTAL_MATERIALS_GPU: usize = (MAX_PLANETS_GPU + MAX_MOONS_GPU) * MATERIALS_PER_BODY;

pub const SDF_WGSL: &str = include_str!("shaders/sdf.wgsl");
pub const BAKE_BRICK_WGSL: &str = include_str!("shaders/bake_brick.wgsl");
pub const RAYMARCH_WGSL: &str = include_str!("shaders/raymarch.wgsl");
pub const SUBPIXEL_WGSL: &str = include_str!("shaders/subpixel.wgsl");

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
pub struct ReclaimTaskGpu {
    pub level: u32,
    pub full_clear: u32,
    pub x_mask: u32,
    pub y_mask: u32,
    pub z_mask: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ClassifyParamsGpu {
    pub active_count: u32,
    pub reclaim_count: u32,
    pub dirty_levels_lo: u32,
    pub dirty_levels_hi: u32,
    pub frame_index: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
    pub active_levels: [[u32; 4]; 4],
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
    let is_wet = clim.wetness > 0.5;
    let rock_metal = if is_volcanic { 0.16 } else { 0.06 };
    let z3 = [0.0; 3];

    let default_plain = make_pbr(
        pal.plain,
        0.0,
        terrain_roughness.clamp(0.35, 0.94),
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
        0.16,
    );
    for slot in out.iter_mut() {
        *slot = default_plain;
    }

    // 0: Continental Plain / Soil
    out[0] = default_plain;

    // 1: Deep Ocean Water
    out[1] = make_pbr(
        pal.ocean,
        0.0,
        0.07,
        0.85,
        0.86,
        0.15,
        z3,
        0.0,
        mul3(pal.ocean, [0.45, 1.35, 1.45]),
        0.18,
        2.0,
        1.0,
        0.0,
        0.06,
    );

    // 2: Shallow Coastal Lagoon Water
    let shallow_col = mix3(
        [
            pal.ocean[0] * 1.65 + 0.02,
            pal.ocean[1] * 1.65 + 0.08,
            pal.ocean[2] * 1.65 + 0.08,
        ],
        pal.basin,
        0.30,
    );
    out[2] = make_pbr(
        shallow_col,
        0.0,
        0.09,
        0.78,
        0.74,
        0.12,
        z3,
        0.0,
        mul3(shallow_col, [0.55, 1.30, 1.25]),
        0.30,
        2.0,
        1.0,
        0.0,
        0.08,
    );

    // 3: Glacier / Polar Snow & Ice (strong cyan-white subsurface scattering)
    out[3] = make_pbr(
        pal.ice,
        0.0,
        0.28,
        0.52,
        0.92,
        0.10,
        z3,
        0.0,
        [0.58, 0.84, 1.0],
        0.44,
        0.0,
        0.0,
        0.0,
        0.10,
    );

    // 4: Dry Ocean Basin / Silt Bed
    out[4] = make_pbr(
        mix3(pal.ocean, pal.basin, 0.60),
        if is_volcanic { 0.10 } else { 0.0 },
        (terrain_roughness + 0.08).clamp(0.35, 0.94),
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
        0.16,
    );

    // 5: Beach & Wind-Sculpted Sand Dunes (anisotropic wind-ripple glint)
    out[5] = make_pbr(
        pal.dune,
        0.0,
        0.70,
        0.26,
        1.0,
        0.32,
        z3,
        0.0,
        scale3(pal.dune, 0.85),
        0.08,
        3.0,
        0.0,
        0.0,
        0.14,
    );

    // 6: Lush Meadow Turf (matte velvety grass + emerald-gold backlit SSS)
    let meadow_col = mul3(pal.flora, [0.64, 0.90, 0.36]);
    out[6] = make_pbr(
        meadow_col,
        0.0,
        0.93,
        0.04,
        1.0,
        0.0,
        z3,
        0.0,
        mul3(pal.flora, [1.10, 1.30, 0.35]),
        0.36,
        0.0,
        0.0,
        0.85,
        0.20,
    );

    // 7: Deep Forest Floor / Shaded Moss (harmonized with Meadow for organic voxel biome boundaries)
    let forest_col = mul3(pal.flora, [0.44, 0.66, 0.34]);
    out[7] = make_pbr(
        forest_col,
        0.0,
        0.94,
        0.04,
        1.0,
        0.0,
        z3,
        0.0,
        mul3(pal.flora, [0.82, 1.12, 0.34]),
        0.26,
        0.0,
        0.0,
        0.72,
        0.20,
    );

    // 8: Savanna / Dry Steppe
    let savanna_col = mul3(mix3(pal.flora, pal.dune, 0.58), [0.96, 0.88, 0.56]);
    out[8] = make_pbr(
        savanna_col,
        0.0,
        0.88,
        0.08,
        1.0,
        0.08,
        z3,
        0.0,
        mul3(savanna_col, [1.15, 1.0, 0.55]),
        0.16,
        0.0,
        0.0,
        0.45,
        0.18,
    );

    // 9: Alpine Rock / Exposed Cliff
    out[9] = make_pbr(
        pal.ridge,
        rock_metal,
        0.68,
        0.32,
        1.0,
        0.15,
        z3,
        0.0,
        z3,
        0.0,
        3.0,
        0.0,
        0.0,
        0.18,
    );

    // 10: High Mountain Peak / Frost Scree
    out[10] = make_pbr(
        pal.peak,
        rock_metal * 0.5,
        0.58,
        0.38,
        1.0,
        0.10,
        z3,
        0.0,
        [0.75, 0.88, 0.98],
        0.10,
        0.0,
        0.0,
        0.0,
        0.14,
    );

    // 11: Inland Lake Water / Dry Salt Playa
    if is_wet {
        let lake_col = mul3(pal.ocean, [0.95, 1.25, 1.05]);
        out[11] = make_pbr(
            lake_col,
            0.0,
            0.08,
            0.80,
            0.78,
            0.12,
            z3,
            0.0,
            mul3(lake_col, [0.55, 1.28, 1.15]),
            0.26,
            2.0,
            1.0,
            0.0,
            0.06,
        );
    } else {
        out[11] = make_pbr(
            mix3(pal.dune, [0.68, 0.64, 0.58], 0.50),
            0.05,
            0.44,
            0.48,
            1.0,
            0.10,
            z3,
            0.0,
            z3,
            0.0,
            0.0,
            0.0,
            0.0,
            0.14,
        );
    }

    // 12: Tree Trunk (furrowed vertical bark with vertical anisotropy)
    out[12] = make_pbr(
        mix3([0.18, 0.11, 0.06], scale3(pal.ridge, 0.38), 0.32),
        0.0,
        0.88,
        0.10,
        1.0,
        0.55,
        z3,
        0.0,
        z3,
        0.0,
        1.0,
        0.0,
        0.0,
        0.18,
    );

    // 13: Tree Branches (harmonized bark limbs for seamless trunk-branch junctions)
    out[13] = make_pbr(
        mix3([0.20, 0.125, 0.068], scale3(pal.ridge, 0.40), 0.30),
        0.0,
        0.87,
        0.11,
        1.0,
        0.52,
        z3,
        0.0,
        z3,
        0.0,
        1.0,
        0.0,
        0.0,
        0.18,
    );

    // 14: Tree Canopy Foliage (translucent shadows + lush sunlit SSS)
    out[14] = make_pbr(
        mul3(pal.flora, [0.88, 0.96, 0.78]),
        0.0,
        0.82,
        0.10,
        0.74,
        0.0,
        z3,
        0.0,
        mul3(pal.flora, [1.25, 1.45, 0.40]),
        0.56,
        0.0,
        0.0,
        0.65,
        0.18,
    );

    // 15: Boulder (weathered mineral stone)
    out[15] = make_pbr(
        mix3(pal.ridge, pal.plain, 0.30),
        if is_volcanic { 0.22 } else { 0.10 },
        0.72,
        0.26,
        1.0,
        0.12,
        z3,
        0.0,
        z3,
        0.0,
        0.0,
        0.0,
        0.0,
        0.20,
    );

    // 16: Bush / Tall Shrub (translucent leaves + warm SSS)
    out[16] = make_pbr(
        scale3(pal.flora, 0.94),
        0.0,
        0.84,
        0.09,
        0.80,
        0.0,
        z3,
        0.0,
        mul3(pal.flora, [1.18, 1.35, 0.38]),
        0.46,
        0.0,
        0.0,
        0.60,
        0.18,
    );

    // 17: Cobble / Large Rock
    out[17] = make_pbr(
        mix3(pal.ridge, pal.basin, 0.35),
        0.08,
        0.70,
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
        0.18,
    );

    // 18: Pinecone / Fruit / Fallen Leaf
    out[18] = make_pbr(
        mix3(mul3(pal.flora, [1.35, 0.92, 0.50]), [0.38, 0.20, 0.09], 0.45),
        0.0,
        0.72,
        0.16,
        1.0,
        0.0,
        z3,
        0.0,
        [0.85, 0.52, 0.18],
        0.20,
        0.0,
        0.0,
        0.0,
        0.14,
    );

    // 19: Pebble / Acorn / Nut
    out[19] = make_pbr(
        mix3(
            mix3(pal.ridge, pal.dune, 0.45),
            [0.32, 0.19, 0.10],
            clim.flora_density * 0.65,
        ),
        0.06,
        0.58,
        0.28,
        1.0,
        0.0,
        z3,
        0.0,
        z3,
        0.0,
        0.0,
        0.0,
        0.0,
        0.16,
    );

    // 20: Natural Pellet / Humus
    out[20] = make_pbr(
        mix3([0.22, 0.16, 0.10], scale3(pal.plain, 0.60), 0.40),
        0.0,
        0.84,
        0.10,
        1.0,
        0.0,
        z3,
        0.0,
        z3,
        0.0,
        0.0,
        0.0,
        0.0,
        0.16,
    );

    // 21: Sunlit Grass Tuft Crown
    out[21] = make_pbr(
        mul3(pal.flora, [0.85, 1.12, 0.38]),
        0.0,
        0.88,
        0.05,
        0.78,
        0.0,
        z3,
        0.0,
        mul3(pal.flora, [1.25, 1.48, 0.42]),
        0.52,
        0.0,
        0.0,
        0.90,
        0.16,
    );

    // 22: Gravel / Volcanic Magma Fissure (emissive glow + GI source on volcanic worlds!)
    if is_volcanic {
        out[22] = make_pbr(
            [0.24, 0.04, 0.01],
            0.0,
            0.35,
            0.30,
            1.0,
            0.0,
            [1.0, 0.30, 0.04],
            3.2,
            [1.0, 0.45, 0.10],
            0.25,
            0.0,
            0.0,
            0.0,
            0.12,
        );
    } else {
        out[22] = make_pbr(
            mix3(pal.ridge, pal.dune, 0.40),
            0.10,
            0.68,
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
    }

    // 23: Gas Giant Cloud Zone (bright swirling cloud deck)
    out[23] = make_pbr(
        mix3(pal.plain, pal.peak, 0.35),
        0.0,
        0.78,
        0.12,
        1.0,
        0.40,
        z3,
        0.0,
        mix3(pal.peak, pal.dune, 0.40),
        0.35,
        3.0,
        0.0,
        0.0,
        0.10,
    );

    // 24: Gas Giant Storm Belt (deep atmospheric eddy band)
    out[24] = make_pbr(
        mix3(pal.ridge, pal.basin, 0.35),
        0.0,
        0.74,
        0.14,
        1.0,
        0.45,
        z3,
        0.0,
        pal.dune,
        0.24,
        3.0,
        0.0,
        0.0,
        0.10,
    );

    // 25: Frozen Sea Ice / Slush Pack
    out[25] = make_pbr(
        mix3(pal.ocean, pal.ice, 0.78),
        0.0,
        0.24,
        0.58,
        0.90,
        0.12,
        z3,
        0.0,
        [0.52, 0.80, 0.96],
        0.38,
        0.0,
        0.35,
        0.0,
        0.10,
    );

    // 26: Meadow Wildflower / Clover Accent (softened so ant-scale meadows stay lush & natural)
    out[26] = make_pbr(
        mix3(meadow_col, [0.80, 0.80, 0.44], 0.52),
        0.0,
        0.86,
        0.05,
        0.92,
        0.0,
        z3,
        0.0,
        [0.90, 0.88, 0.48],
        0.38,
        0.0,
        0.0,
        0.65,
        0.10,
    );

    // 27: Exposed Metallic Mineral Vein (anisotropic brushed metallic rock)
    out[27] = make_pbr(
        mix3(pal.ridge, [0.76, 0.72, 0.64], 0.55),
        0.72,
        0.26,
        0.82,
        1.0,
        0.38,
        z3,
        0.0,
        z3,
        0.0,
        3.0,
        0.0,
        0.0,
        0.12,
    );

    // 28: Gas Giant Warm Mid-Tone Cloud Deck (smooth transition between bright zone 23 & storm belt 24)
    out[28] = make_pbr(
        mix3(pal.plain, pal.dune, 0.46),
        0.0,
        0.76,
        0.13,
        1.0,
        0.42,
        z3,
        0.0,
        mix3(pal.dune, pal.peak, 0.35),
        0.30,
        3.0,
        0.0,
        0.0,
        0.10,
    );

    // 29: Gas Giant Cool Shear Band (deep transition between mid-tone deck 28 & storm belt 24)
    out[29] = make_pbr(
        mix3(pal.plain, pal.ridge, 0.52),
        0.0,
        0.75,
        0.13,
        1.0,
        0.44,
        z3,
        0.0,
        mix3(pal.dune, pal.ridge, 0.40),
        0.26,
        3.0,
        0.0,
        0.0,
        0.10,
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
            peak_pad: [p.palette.peak[0], p.palette.peak[1], p.palette.peak[2], 0.0],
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
            flora_col_pad: [p.palette.flora[0], p.palette.flora[1], p.palette.flora[2], 0.0],
            ice_col_pad: [
                p.palette.ice[0],
                p.palette.ice[1],
                p.palette.ice[2],
                p.climate.atmo_height_m as f32,
            ],
            dune_col_pad: [p.palette.dune[0], p.palette.dune[1], p.palette.dune[2], 0.0],
            atmo_col_dens: [
                p.palette.atmo_color[0],
                p.palette.atmo_color[1],
                p.palette.atmo_color[2],
                p.climate.atmo_density,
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
            peak_pad: [m.palette.peak[0], m.palette.peak[1], m.palette.peak[2], 0.0],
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
            flora_col_pad: [m.palette.flora[0], m.palette.flora[1], m.palette.flora[2], 0.0],
            ice_col_pad: [
                m.palette.ice[0],
                m.palette.ice[1],
                m.palette.ice[2],
                m.climate.atmo_height_m as f32,
            ],
            dune_col_pad: [m.palette.dune[0], m.palette.dune[1], m.palette.dune[2], 0.0],
            atmo_col_dens: [
                m.palette.atmo_color[0],
                m.palette.atmo_color[1],
                m.palette.atmo_color[2],
                m.climate.atmo_density,
            ],
        };
    }

    let mut level_metas = [LevelMetaGpu::zeroed(); CLIPMAP_LEVELS];
    for (l, lvl) in clipmap.levels.iter().enumerate() {
        let b_l = lvl.brick_size;
        let rx = (lvl.origin_brick[0] as f64) * b_l - state.position[0];
        let ry = (lvl.origin_brick[1] as f64) * b_l - state.position[1];
        let rz = (lvl.origin_brick[2] as f64) * b_l - state.position[2];
        level_metas[l] = LevelMetaGpu {
            rel_origin_voxel: [rx as f32, ry as f32, rz as f32, lvl.voxel_spacing as f32],
            origin_mod: [
                toroidal_mod(lvl.origin_brick[0]) as u32,
                toroidal_mod(lvl.origin_brick[1]) as u32,
                toroidal_mod(lvl.origin_brick[2]) as u32,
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
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::clipmap::{
        ATLAS_MAX_BRICKS, ATLAS_TEXEL_DIM, ATLAS_TEXEL_DIM_Z, GRID_SLOTS_PER_LEVEL,
    };

    const ALLOC_STATE_U32S: usize = 128;
    const STATS_READBACK_BYTES: u64 = 16; // [free_top, job_count, total_baked, total_freed]
    #[cfg(feature = "debug_vis")]
    const ATLAS_SLICE_BYTES: usize = (ATLAS_TEXEL_DIM as usize) * (ATLAS_TEXEL_DIM as usize) * 4; // 262,144 (Rgba8Snorm)
    #[cfg(feature = "debug_vis")]
    const TS_QUERY_COUNT: u32 = 20; // 10 passes x (begin, end)
    #[cfg(feature = "debug_vis")]
    const TS_BUF_BYTES: u64 = 256; // >= 20 * 8 = 160 bytes aligned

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
        device: wgpu::Device,
        queue: wgpu::Queue,
        width: u32,
        height: u32,

        // Buffers
        frame_buf: wgpu::Buffer,
        star_buf: wgpu::Buffer,
        planet_buf: wgpu::Buffer,
        moon_buf: wgpu::Buffer,
        material_buf: wgpu::Buffer,
        uploaded_material_seed: Option<u64>,
        level_meta_buf: wgpu::Buffer,
        pointer_grid_buf: wgpu::Buffer,
        #[allow(dead_code)]
        free_stack_buf: wgpu::Buffer,
        alloc_state_buf: wgpu::Buffer,
        #[allow(dead_code)]
        brick_job_buf: wgpu::Buffer,
        classify_params_buf: wgpu::Buffer,
        reclaim_task_buf: wgpu::Buffer,
        bake_indirect_buf: wgpu::Buffer,
        #[allow(dead_code)]
        brick_bake_frame_buf: wgpu::Buffer,
        stats_readback_buf: Arc<wgpu::Buffer>,
        stats_in_flight: Arc<AtomicBool>,
        stats_result: Arc<Mutex<Option<[u32; 4]>>>,

        // Textures & Samplers
        #[allow(dead_code)]
        brick_atlas_tex: wgpu::Texture,
        #[allow(dead_code)]
        brick_atlas_view: wgpu::TextureView,
        #[allow(dead_code)]
        brick_sampler: wgpu::Sampler,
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

        // Pipelines
        reset_alloc_pipeline: wgpu::ComputePipeline,
        reclaim_cells_pipeline: wgpu::ComputePipeline,
        prepare_classify_pipeline: wgpu::ComputePipeline,
        classify_frustum_pipeline: wgpu::ComputePipeline,
        classify_sphere_pipeline: wgpu::ComputePipeline,
        prepare_bake_indirect_pipeline: wgpu::ComputePipeline,
        bake_brick_pipeline: wgpu::ComputePipeline,
        prepass_pipeline: wgpu::RenderPipeline,
        raymarch_pipeline: wgpu::RenderPipeline,
        subpixel_pipeline: wgpu::RenderPipeline,
        bloom_h_pipeline: wgpu::RenderPipeline,
        bloom_v_pipeline: wgpu::RenderPipeline,
        composite_pipeline: wgpu::RenderPipeline,

        // Bind Groups
        reset_alloc_bg: wgpu::BindGroup,
        reclaim_cells_bg: wgpu::BindGroup,
        prepare_classify_bg: wgpu::BindGroup,
        classify_frustum_bg: wgpu::BindGroup,
        classify_sphere_bg: wgpu::BindGroup,
        prepare_bake_indirect_bg: wgpu::BindGroup,
        bake_brick_bg: wgpu::BindGroup,
        prepass_bg: wgpu::BindGroup,
        raymarch_bg: wgpu::BindGroup,
        subpixel_bg: wgpu::BindGroup,
        bloom_h_bg: wgpu::BindGroup,
        bloom_v_bg: wgpu::BindGroup,
        composite_bg: wgpu::BindGroup,

        raymarch_ablation_mask: u32,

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

            #[cfg(feature = "debug_vis")]
            let req_features = if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
                wgpu::Features::TIMESTAMP_QUERY
            } else {
                wgpu::Features::empty()
            };
            #[cfg(not(feature = "debug_vis"))]
            let req_features = wgpu::Features::empty();

            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("SolarSDF WebGPU Device"),
                    required_features: req_features,
                    required_limits: wgpu::Limits::defaults()
                        .using_resolution(adapter.limits()),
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

            Self::init_common(device, queue, format, req_features, width, height, surface, config)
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

            #[cfg(feature = "debug_vis")]
            let req_features = if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
                wgpu::Features::TIMESTAMP_QUERY
            } else {
                wgpu::Features::empty()
            };
            #[cfg(not(feature = "debug_vis"))]
            let req_features = wgpu::Features::empty();

            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("SolarSDF Headless Bench Device"),
                    required_features: req_features,
                    required_limits: wgpu::Limits::defaults()
                        .using_resolution(adapter.limits()),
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
                headless_tex,
                headless_view,
                headless_readback_buf,
                headless_padded_bpr,
                adapter_name,
                adapter_driver,
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn init_common(
            device: wgpu::Device,
            queue: wgpu::Queue,
            format: wgpu::TextureFormat,
            #[allow(unused_variables)] req_features: wgpu::Features,
            width: u32,
            height: u32,
            #[cfg(target_arch = "wasm32")] surface: wgpu::Surface<'static>,
            #[cfg(target_arch = "wasm32")] config: wgpu::SurfaceConfiguration,
            #[cfg(not(target_arch = "wasm32"))] headless_tex: wgpu::Texture,
            #[cfg(not(target_arch = "wasm32"))] headless_view: wgpu::TextureView,
            #[cfg(not(target_arch = "wasm32"))] headless_readback_buf: wgpu::Buffer,
            #[cfg(not(target_arch = "wasm32"))] headless_padded_bpr: u32,
            #[cfg(not(target_arch = "wasm32"))] adapter_name: String,
            #[cfg(not(target_arch = "wasm32"))] adapter_driver: String,
        ) -> Result<Self, String> {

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
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let planet_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("PlanetsBuffer"),
                size: (MAX_PLANETS_GPU * std::mem::size_of::<BodyGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let moon_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("MoonsBuffer"),
                size: (MAX_MOONS_GPU * std::mem::size_of::<BodyGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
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
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            // All 54 toroidal 32^3 pointer grids (~6.75 MB, zeroed = GPU_CELL_UNINIT)
            let pointer_grid_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ClipmapPointerGrids54"),
                size: (CLIPMAP_LEVELS * GRID_SLOTS_PER_LEVEL * std::mem::size_of::<u32>()) as u64,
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
            let bake_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BakeIndirectDispatchBuf"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
                mapped_at_creation: false,
            });
            let brick_bake_frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BrickBakeFrameTracker"),
                size: (ATLAS_MAX_BRICKS as usize * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let stats_readback_buf = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ClipmapStatsReadback"),
                size: STATS_READBACK_BYTES,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));

            // 256 x 256 x 1024 rgba8snorm 3D Brick Atlas (131,072 bricks = 256 MB VRAM, direct textureStore)
            #[cfg(feature = "debug_vis")]
            let atlas_usage = wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC;
            #[cfg(not(feature = "debug_vis"))]
            let atlas_usage =
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING;

            let brick_atlas_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("BrickAtlas3D"),
                size: wgpu::Extent3d {
                    width: ATLAS_TEXEL_DIM,
                    height: ATLAS_TEXEL_DIM,
                    depth_or_array_layers: ATLAS_TEXEL_DIM_Z,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba8Snorm,
                usage: atlas_usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let brick_atlas_view =
                brick_atlas_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let brick_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("BrickTrilinearSampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            });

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
            let bake_src = format!("{SDF_WGSL}\n{BAKE_BRICK_WGSL}");
            let raymarch_src = format!("{SDF_WGSL}\n{RAYMARCH_WGSL}");
            let subpixel_src = format!("{SDF_WGSL}\n{SUBPIXEL_WGSL}");

            let bake_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("BakeBrickShader"),
                source: wgpu::ShaderSource::Wgsl(bake_src.into()),
            });
            let raymarch_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("RaymarchShader"),
                source: wgpu::ShaderSource::Wgsl(raymarch_src.into()),
            });
            let subpixel_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("SubpixelBloomShader"),
                source: wgpu::ShaderSource::Wgsl(subpixel_src.into()),
            });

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
            let reset_alloc_pipeline = make_compute("ResetAllocatorPipeline", "reset_allocator");
            let reclaim_cells_pipeline = make_compute("ReclaimCellsPipeline", "reclaim_cells");
            let prepare_classify_pipeline =
                make_compute("PrepareClassifyPipeline", "prepare_classify");
            let classify_frustum_pipeline =
                make_compute("ClassifyFrustumPipeline", "classify_cells_frustum");
            let classify_sphere_pipeline =
                make_compute("ClassifySpherePipeline", "classify_cells_sphere");
            let prepare_bake_indirect_pipeline =
                make_compute("PrepareBakeIndirectPipeline", "prepare_bake_indirect");
            let bake_brick_pipeline = make_compute("BakeBricksPipeline", "bake_bricks");

            let prepass_pipeline =
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("DepthPrepassPipeline"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &raymarch_module,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &raymarch_module,
                        entry_point: Some("fs_prepass"),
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

            let raymarch_pipeline =
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("RaymarchPipeline"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &raymarch_module,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &raymarch_module,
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
                ],
            });

            let reclaim_cells_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ReclaimCellsBG"),
                layout: &reclaim_cells_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: pointer_grid_buf.as_entire_binding(),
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
                        binding: 8,
                        resource: classify_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: reclaim_task_buf.as_entire_binding(),
                    },
                ],
            });

            let prepare_classify_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("PrepareClassifyBG"),
                layout: &prepare_classify_pipeline.get_bind_group_layout(0),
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

            let make_classify_bg = |label: &str, pipeline: &wgpu::ComputePipeline| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: &pipeline.get_bind_group_layout(0),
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
                            resource: pointer_grid_buf.as_entire_binding(),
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
                    ],
                })
            };
            let classify_frustum_bg =
                make_classify_bg("ClassifyFrustumBG", &classify_frustum_pipeline);
            let classify_sphere_bg =
                make_classify_bg("ClassifySphereBG", &classify_sphere_pipeline);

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
                        binding: 7,
                        resource: brick_job_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: classify_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::TextureView(&brick_atlas_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: brick_bake_frame_buf.as_entire_binding(),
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
                        resource: pointer_grid_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(&brick_atlas_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::Sampler(&brick_sampler),
                    },
                ],
            });

            let raymarch_bg = Self::create_raymarch_bg(
                &device,
                &frame_buf,
                &star_buf,
                &planet_buf,
                &moon_buf,
                &level_meta_buf,
                &pointer_grid_buf,
                &brick_atlas_view,
                &brick_sampler,
                &prepass_view,
                &material_buf,
                &raymarch_pipeline,
            );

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
                let rm_dbg_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("RaymarchDebugShader"),
                    source: wgpu::ShaderSource::Wgsl(rm_dbg_src.into()),
                });
                let sp_dbg_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("SubpixelDebugShader"),
                    source: wgpu::ShaderSource::Wgsl(sp_dbg_src.into()),
                });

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
                            resource: pointer_grid_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(&brick_atlas_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::Sampler(&brick_sampler),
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
                device,
                queue,
                width,
                height,
                raymarch_ablation_mask: 0,
                frame_buf,
                star_buf,
                planet_buf,
                moon_buf,
                material_buf,
                uploaded_material_seed: None,
                level_meta_buf,
                pointer_grid_buf,
                free_stack_buf,
                alloc_state_buf,
                brick_job_buf,
                classify_params_buf,
                reclaim_task_buf,
                bake_indirect_buf,
                brick_bake_frame_buf,
                stats_readback_buf,
                stats_in_flight: Arc::new(AtomicBool::new(false)),
                stats_result: Arc::new(Mutex::new(None)),
                brick_atlas_tex,
                brick_atlas_view,
                brick_sampler,
                prepass_tex,
                prepass_view,
                hdr_tex,
                hdr_view,
                bloom_a_tex,
                bloom_a_view,
                bloom_b_tex,
                bloom_b_view,
                linear_sampler,
                reset_alloc_pipeline,
                reclaim_cells_pipeline,
                prepare_classify_pipeline,
                classify_frustum_pipeline,
                classify_sphere_pipeline,
                prepare_bake_indirect_pipeline,
                bake_brick_pipeline,
                prepass_pipeline,
                raymarch_pipeline,
                subpixel_pipeline,
                bloom_h_pipeline,
                bloom_v_pipeline,
                composite_pipeline,
                reset_alloc_bg,
                reclaim_cells_bg,
                prepare_classify_bg,
                classify_frustum_bg,
                classify_sphere_bg,
                prepare_bake_indirect_bg,
                bake_brick_bg,
                prepass_bg,
                raymarch_bg,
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

        #[allow(clippy::too_many_arguments)]
        fn create_raymarch_bg(
            device: &wgpu::Device,
            frame_buf: &wgpu::Buffer,
            star_buf: &wgpu::Buffer,
            planet_buf: &wgpu::Buffer,
            moon_buf: &wgpu::Buffer,
            level_meta_buf: &wgpu::Buffer,
            pointer_grid_buf: &wgpu::Buffer,
            brick_atlas_view: &wgpu::TextureView,
            brick_sampler: &wgpu::Sampler,
            prepass_view: &wgpu::TextureView,
            material_buf: &wgpu::Buffer,
            raymarch_pipeline: &wgpu::RenderPipeline,
        ) -> wgpu::BindGroup {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("RaymarchBG"),
                layout: &raymarch_pipeline.get_bind_group_layout(0),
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
                        resource: pointer_grid_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(brick_atlas_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::Sampler(brick_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(prepass_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: material_buf.as_entire_binding(),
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
            let make = |label: &str, w: u32, h: u32| {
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
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                (tex, view)
            };
            let (hdr_t, hdr_v) = make("HdrColorTarget", width, height);
            let (ba_t, ba_v) = make("BloomATarget", (width / 2).max(1), (height / 2).max(1));
            let (bb_t, bb_v) = make("BloomBTarget", (width / 2).max(1), (height / 2).max(1));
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
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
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
            self.prepass_tex = pre_t;
            self.prepass_view = pre_v;
            self.raymarch_bg = Self::create_raymarch_bg(
                &self.device,
                &self.frame_buf,
                &self.star_buf,
                &self.planet_buf,
                &self.moon_buf,
                &self.level_meta_buf,
                &self.pointer_grid_buf,
                &self.brick_atlas_view,
                &self.brick_sampler,
                &self.prepass_view,
                &self.material_buf,
                &self.raymarch_pipeline,
            );

            let (hdr_t, hdr_v, ba_t, ba_v, bb_t, bb_v) =
                Self::create_hdr_targets(&self.device, w, h);
            self.hdr_tex = hdr_t;
            self.hdr_view = hdr_v;
            self.bloom_a_tex = ba_t;
            self.bloom_a_view = ba_v;
            self.bloom_b_tex = bb_t;
            self.bloom_b_view = bb_v;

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
        ) {
            let active_count = update.active_levels.len().min(MAX_ACTIVE_LEVELS);
            let reclaim_count = if update.clear_all_pointers {
                0
            } else {
                update.reclaim_tasks.len().min(CLIPMAP_LEVELS)
            };

            let packed = pack_scene(
                state,
                system,
                clipmap,
                self.width,
                self.height,
                time_sec,
                self.raymarch_ablation_mask,
            );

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
                let mut active_packed = [[0u32; 4]; 4];
                for (i, &lvl) in update.active_levels.iter().take(active_count).enumerate() {
                    active_packed[i >> 2][i & 3] = lvl;
                }
                let classify_params = ClassifyParamsGpu {
                    active_count: active_count as u32,
                    reclaim_count: reclaim_count as u32,
                    dirty_levels_lo: (update.dirty_levels_mask & 0xffff_ffff) as u32,
                    dirty_levels_hi: ((update.dirty_levels_mask >> 32) & 0xffff_ffff) as u32,
                    frame_index: frame_idx,
                    _pad0: 0,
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
                            x_mask: t.x_mask,
                            y_mask: t.y_mask,
                            z_mask: t.z_mask,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        })
                        .collect();
                    self.queue.write_buffer(
                        &self.reclaim_task_buf,
                        0,
                        bytemuck::cast_slice(&gpu_tasks),
                    );
                }
            }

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

            // 1. Optional full clear + GPU free-stack reset, OR incremental toroidal slice reclamation
            if !update.freeze_gpu {
                if update.clear_all_pointers {
                    encoder.clear_buffer(&self.pointer_grid_buf, 0, None);
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("ResetAllocatorPass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.reset_alloc_pipeline);
                    cpass.set_bind_group(0, &self.reset_alloc_bg, &[]);
                    cpass.dispatch_workgroups(ATLAS_MAX_BRICKS.div_ceil(64), 1, 1);
                } else if did_reclaim {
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

                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("ReclaimCellsPass"),
                        timestamp_writes: rec_ts,
                    });
                    cpass.set_pipeline(&self.reclaim_cells_pipeline);
                    cpass.set_bind_group(0, &self.reclaim_cells_bg, &[]);
                    cpass.dispatch_workgroups(8, 8, 8 * (reclaim_count as u32));
                }

                // 2. GPU-driven frustum-prioritized + full 360° sphere cell classification & indirect brick baking
                if did_classify {
                    let wg_z = 8 * (active_count as u32);

                    {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("PrepareClassifyPass"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(&self.prepare_classify_pipeline);
                        cpass.set_bind_group(0, &self.prepare_classify_bg, &[]);
                        cpass.dispatch_workgroups(1, 1, 1);
                    }

                    // Sub-pass A: Frustum-visible terrain first
                    {
                        #[cfg(feature = "debug_vis")]
                        let cf_ts = if record_ts {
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
                        let cf_ts = None;

                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("ClassifyFrustumPass"),
                            timestamp_writes: cf_ts,
                        });
                        cpass.set_pipeline(&self.classify_frustum_pipeline);
                        cpass.set_bind_group(0, &self.classify_frustum_bg, &[]);
                        cpass.dispatch_workgroups(8, 8, wg_z);
                    }

                    // Sub-pass B: Remaining 360° sphere cells for instant stutter-free spin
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
                            label: Some("ClassifySpherePass"),
                            timestamp_writes: cs_ts,
                        });
                        cpass.set_pipeline(&self.classify_sphere_pipeline);
                        cpass.set_bind_group(0, &self.classify_sphere_bg, &[]);
                        cpass.dispatch_workgroups(8, 8, wg_z);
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
                }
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
            {
                #[cfg(feature = "debug_vis")]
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
                #[cfg(not(feature = "debug_vis"))]
                let rm_ts = None;

                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("RaymarchHdrPass"),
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
                #[cfg(feature = "debug_vis")]
                if use_debug {
                    rpass.set_pipeline(&self.debug.raymarch_debug_pipeline);
                    rpass.set_bind_group(0, &self.debug.raymarch_debug_bg, &[]);
                } else {
                    rpass.set_pipeline(&self.raymarch_pipeline);
                    rpass.set_bind_group(0, &self.raymarch_bg, &[]);
                }
                #[cfg(not(feature = "debug_vis"))]
                {
                    rpass.set_pipeline(&self.raymarch_pipeline);
                    rpass.set_bind_group(0, &self.raymarch_bg, &[]);
                }
                rpass.draw(0..3, 0..1);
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
            #[cfg(not(target_arch = "wasm32"))]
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

            // Optional async readbacks (Click-to-Probe & 3D Brick Atlas Z-Slice Inspector)
            #[cfg(feature = "debug_vis")]
            let do_slice_copy = if let Some(z) = request_atlas_slice_z {
                if !self.debug.slice_in_flight.load(Ordering::Acquire) {
                    let z_clamped = z.min(ATLAS_TEXEL_DIM_Z - 1);
                    encoder.copy_texture_to_buffer(
                        wgpu::TexelCopyTextureInfo {
                            texture: &self.brick_atlas_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d {
                                x: 0,
                                y: 0,
                                z: z_clamped,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyBufferInfo {
                            buffer: &self.debug.atlas_slice_readback_buf,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(ATLAS_TEXEL_DIM * 4),
                                rows_per_image: Some(ATLAS_TEXEL_DIM),
                            },
                        },
                        wgpu::Extent3d {
                            width: ATLAS_TEXEL_DIM,
                            height: ATLAS_TEXEL_DIM,
                            depth_or_array_layers: 1,
                        },
                    );
                    true
                } else {
                    false
                }
            } else {
                false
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
                let slice = buf.slice(..);
                let buf_cb = Arc::clone(&buf);
                slice.map_async(wgpu::MapMode::Read, move |res| {
                    if res.is_ok() {
                        if let Ok(mapped) = buf_cb.slice(..).get_mapped_range() {
                            if mapped.len() >= STATS_READBACK_BYTES as usize {
                                let vals: &[u32] =
                                    bytemuck::cast_slice(&mapped[..STATS_READBACK_BYTES as usize]);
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
                                    let gpu_t = GpuPassTimings {
                                        supported: true,
                                        update_pointers_ms: reclaim_ms + classify_ms,
                                        bake_bricks_ms: if did_classify {
                                            diff_ms(6, 7)
                                        } else {
                                            0.0
                                        },
                                        raymarch_ms: prepass_ms + diff_ms(8, 9),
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
            if do_slice_copy {
                self.debug.slice_in_flight.store(true, Ordering::Release);
                let buf = Arc::clone(&self.debug.atlas_slice_readback_buf);
                let in_flight = Arc::clone(&self.debug.slice_in_flight);
                let slot = Arc::clone(&self.debug.slice_result);
                let slice = buf.slice(..);
                let buf_cb = Arc::clone(&buf);
                slice.map_async(wgpu::MapMode::Read, move |res| {
                    if res.is_ok() {
                        if let Ok(mapped) = buf_cb.slice(..).get_mapped_range() {
                            let signed: Vec<i8> =
                                mapped.chunks_exact(4).map(|px| px[0] as i8).collect();
                            if let Ok(mut guard) = slot.lock() {
                                *guard = Some(signed);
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
        assert_eq!(std::mem::size_of::<BodyGpu>(), 288);
        assert_eq!(std::mem::size_of::<LevelMetaGpu>(), 32);
        assert_eq!(std::mem::size_of::<BrickJobGpu>(), 32);
        assert_eq!(std::mem::size_of::<ReclaimTaskGpu>(), 32);
        assert_eq!(std::mem::size_of::<ClassifyParamsGpu>(), 96);
        assert_eq!(std::mem::size_of::<MaterialPbrGpu>(), 80);
    }

    #[test]
    fn all_wgsl_shaders_parse_and_validate_strictly() {
        validate_wgsl("bake_brick", &format!("{SDF_WGSL}\n{BAKE_BRICK_WGSL}"));
        validate_wgsl("raymarch", &format!("{SDF_WGSL}\n{RAYMARCH_WGSL}"));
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
