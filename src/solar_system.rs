use serde::{Deserialize, Serialize};

pub const AU_METERS: f64 = 1.495_978_707e11;
pub const DEFAULT_SEED: u64 = 4_281_974;
/// Spacing between infinite procedural star-system sectors (~6.73 billion km = 45 AU).
pub const STAR_SECTOR_SIZE: f64 = 45.0 * AU_METERS;
pub const MAX_STREAMED_STARS: usize = 32;
pub const MAX_STREAMED_PLANETS: usize = 32;
pub const MAX_STREAMED_MOONS: usize = 32;

pub type Vec3 = [f64; 3];
pub type Quat = [f32; 4]; // [x, y, z, w]
pub type Rgb = [f32; 3];

// --- f64 Vector Math ---

#[inline]
pub fn v3_add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn v3_sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn v3_scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn v3_dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn v3_cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn v3_len_sq(a: Vec3) -> f64 {
    v3_dot(a, a)
}

#[inline]
pub fn v3_len(a: Vec3) -> f64 {
    v3_len_sq(a).sqrt()
}

#[inline]
pub fn v3_norm(a: Vec3) -> Vec3 {
    let len = v3_len(a);
    if len < 1e-18 {
        [0.0, 1.0, 0.0]
    } else {
        [a[0] / len, a[1] / len, a[2] / len]
    }
}

// --- Quaternion Math ([x, y, z, w]) ---

#[inline]
pub fn quat_identity() -> Quat {
    [0.0, 0.0, 0.0, 1.0]
}

#[inline]
pub fn quat_normalize(q: Quat) -> Quat {
    let len = (q[0] as f64 * q[0] as f64
        + q[1] as f64 * q[1] as f64
        + q[2] as f64 * q[2] as f64
        + q[3] as f64 * q[3] as f64)
        .sqrt();
    if len < 1e-12 {
        quat_identity()
    } else {
        [
            (q[0] as f64 / len) as f32,
            (q[1] as f64 / len) as f32,
            (q[2] as f64 / len) as f32,
            (q[3] as f64 / len) as f32,
        ]
    }
}

#[inline]
pub fn quat_mul(a: Quat, b: Quat) -> Quat {
    let [ax, ay, az, aw] = [a[0] as f64, a[1] as f64, a[2] as f64, a[3] as f64];
    let [bx, by, bz, bw] = [b[0] as f64, b[1] as f64, b[2] as f64, b[3] as f64];
    quat_normalize([
        (aw * bx + ax * bw + ay * bz - az * by) as f32,
        (aw * by - ax * bz + ay * bw + az * bx) as f32,
        (aw * bz + ax * by - ay * bx + az * bw) as f32,
        (aw * bw - ax * bx - ay * by - az * bz) as f32,
    ])
}

#[inline]
pub fn quat_from_axis_angle(axis: Vec3, angle_rad: f64) -> Quat {
    let half = angle_rad * 0.5;
    let s = half.sin();
    let n = v3_norm(axis);
    quat_normalize([
        (n[0] * s) as f32,
        (n[1] * s) as f32,
        (n[2] * s) as f32,
        half.cos() as f32,
    ])
}

#[inline]
pub fn quat_rotate_vec3(q: Quat, v: Vec3) -> Vec3 {
    let [qx, qy, qz, qw] = [q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64];
    let [vx, vy, vz] = v;
    let tx = 2.0 * (qy * vz - qz * vy);
    let ty = 2.0 * (qz * vx - qx * vz);
    let tz = 2.0 * (qx * vy - qy * vx);
    [
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    ]
}

#[derive(Clone, Copy, Debug)]
pub struct CameraBasis {
    pub right: Vec3,
    pub up: Vec3,
    pub forward: Vec3,
}

#[inline]
pub fn quat_basis(q: Quat) -> CameraBasis {
    CameraBasis {
        right: v3_norm(quat_rotate_vec3(q, [1.0, 0.0, 0.0])),
        up: v3_norm(quat_rotate_vec3(q, [0.0, 1.0, 0.0])),
        forward: v3_norm(quat_rotate_vec3(q, [0.0, 0.0, -1.0])),
    }
}

pub fn quat_from_two_vectors(from: Vec3, to: Vec3) -> Quat {
    let f = v3_norm(from);
    let t = v3_norm(to);
    let d = v3_dot(f, t).clamp(-1.0, 1.0);
    if d > 1.0 - 1e-12 {
        return quat_identity();
    }
    if d < -1.0 + 1e-12 {
        let ortho = if f[0].abs() < 0.9 {
            v3_cross(f, [1.0, 0.0, 0.0])
        } else {
            v3_cross(f, [0.0, 1.0, 0.0])
        };
        return quat_from_axis_angle(ortho, std::f64::consts::PI);
    }
    let axis = v3_cross(f, t);
    let w = 1.0 + d;
    quat_normalize([axis[0] as f32, axis[1] as f32, axis[2] as f32, w as f32])
}

pub fn quat_look_at(forward_dir: Vec3, world_up: Vec3) -> Quat {
    let f = v3_norm(forward_dir);
    let mut r = v3_cross(f, world_up);
    if v3_len_sq(r) < 1e-8 {
        r = v3_cross(f, [1.0, 0.0, 0.0]);
    }
    r = v3_norm(r);
    let u = v3_norm(v3_cross(r, f));

    let m00 = r[0];
    let m01 = u[0];
    let m02 = -f[0];
    let m10 = r[1];
    let m11 = u[1];
    let m12 = -f[1];
    let m20 = r[2];
    let m21 = u[2];
    let m22 = -f[2];

    let trace = m00 + m11 + m22;
    let (x, y, z, w) = if trace > 0.0 {
        let s = 0.5 / (trace + 1.0).sqrt();
        ((m21 - m12) * s, (m02 - m20) * s, (m10 - m01) * s, 0.25 / s)
    } else if m00 > m11 && m00 > m22 {
        let s = 2.0 * (1.0 + m00 - m11 - m22).sqrt();
        (0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
    } else if m11 > m22 {
        let s = 2.0 * (1.0 + m11 - m00 - m22).sqrt();
        ((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
    } else {
        let s = 2.0 * (1.0 + m22 - m00 - m11).sqrt();
        ((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
    };
    quat_normalize([x as f32, y as f32, z as f32, w as f32])
}

// --- Deterministic SplitMix64 PRNG ---

#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }

    #[inline]
    pub fn range(&mut self, min: f64, max: f64) -> f64 {
        min + (max - min) * self.next_f64()
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() & 0xffff_ffff) as u32
    }
}

pub fn parse_seed_input(raw: &str) -> u64 {
    let cleaned: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
    if cleaned.is_empty() {
        return DEFAULT_SEED;
    }
    cleaned.parse::<u64>().unwrap_or(DEFAULT_SEED)
}

#[inline]
fn sector_seed(universe_seed: u64, sx: i64, sy: i64, sz: i64) -> u64 {
    let mut h = universe_seed
        ^ (sx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (sy as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (sz as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

// --- Dynamic Pixel-Driven Visibility Formula (Coupled to FOV + Screen Size + Resolution Scale) ---

#[inline]
pub fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Returns [0, 1] activation weight for a procedural feature class whose maximum span is `max_span`
/// at world pixel width `pixel_size = t * pixel_angle`.
/// Activates BEFORE 1 pixel can see it (at 0.25 px) and reaches full weight by 1.25 px.
#[inline]
pub fn pixel_layer_weight(max_span: f64, pixel_size: f64) -> f64 {
    smoothstep(0.25 * pixel_size, 1.25 * pixel_size, max_span)
}

/// Dynamic distance at which an object of maximum span `max_span` reaches `px_threshold` pixels.
#[inline]
pub fn dynamic_gen_distance(max_span: f64, pixel_angle: f64, px_threshold: f64) -> f64 {
    max_span / (px_threshold.max(1e-4) * pixel_angle.max(1e-7))
}

/// Conservative height envelope above base terrain for surface props (layers 12–20) so CPU clipmap
/// classification allocates all bricks containing trees/boulders/bushes/grass without over-allocating
/// empty air cells at millimeter levels.
#[inline]
pub fn prop_envelope_m(voxel_spacing: f64, flora_density: f32) -> f64 {
    if voxel_spacing < 0.04 {
        0.18 // Ant-scale: arching grass blades (up to 14cm), pebbles, leaves, gravel
    } else if voxel_spacing < 0.4 {
        0.45 // Surface micro: cobbles, leaves, shrubs
    } else if flora_density > 0.05 {
        11.5 // Trees & canopies (conservative on coarse levels for EMPTY DDA)
    } else {
        2.8 // Boulders
    }
}

// --- Hierarchical Archetypes, Climate, & Parent-Consistent Palettes ---

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BodyArchetype {
    Habitable = 0,
    AridDesert = 1,
    Oceanic = 2,
    Glacial = 3,
    RockyVolcanic = 4,
    GasGiant = 5,
}

impl BodyArchetype {
    pub fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Habitable => "Habitable",
            Self::AridDesert => "Arid Desert",
            Self::Oceanic => "Oceanic",
            Self::Glacial => "Glacial",
            Self::RockyVolcanic => "Rocky Volcanic",
            Self::GasGiant => "Gas Giant",
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BodyClimate {
    pub archetype: BodyArchetype,
    /// Target fraction of surface area below ocean/basin rim [0.0..0.90].
    pub ocean_frac: f32,
    /// 1.0 = liquid oceans & lakes; 0.35 = frozen/slush ice seas; 0.0 = dried-up ocean & lake basins.
    pub wetness: f32,
    /// Polar ice cap & glacier coverage [0.0..1.0].
    pub ice_frac: f32,
    /// Overall habitability score [0.0..1.0] driving biological layers.
    pub habitability: f32,
    /// Probabilistic density of trees, bushes, leaves/pinecones, acorns/nuts, pellets, grass [0.0..1.0].
    pub flora_density: f32,
    /// Wind-sculpted sand dunes & sandy hill coverage [0.0..1.0].
    pub dune_frac: f32,
    /// Exact sea-level elevation relative to `radius` in meters.
    pub ocean_level_m: f64,
    /// Atmospheric scattering density (0.0 = airless vacuum, ~1.0 = Earth-like, ~1.5 = thick gas giant).
    pub atmo_density: f32,
    /// Outer height of the atmospheric scattering shell above `radius` in meters.
    pub atmo_height_m: f64,
    /// Planetary cloud cover fraction [0.0..1.0] (swirling orbital decks & sky dome clouds).
    pub cloud_cover: f32,
    /// Impact crater density [0.0..1.0] (high on airless/ancient worlds, erased by erosion on wet worlds).
    pub crater_density: f32,
    /// Active tectonic/tidal volcanism [0.0..1.0] (calderas, basalt flows, magma fissures, sulfur vents).
    pub volcanism: f32,
    /// Planetary ring inner radius in units of body radius (0.0 = no rings).
    pub ring_inner_r: f32,
    /// Planetary ring outer radius in units of body radius.
    pub ring_outer_r: f32,
    /// Planetary ring optical density [0.0..1.0].
    pub ring_density: f32,
    /// Unit normal axis of the planetary ring plane.
    pub ring_axis: [f32; 3],
    /// Ring composition tint [0.0 = crystalline water ice, 1.0 = dusty silicate/amber].
    pub ring_tint_warmth: f32,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BodyPalette {
    pub ocean: Rgb,
    pub basin: Rgb,
    pub plain: Rgb,
    pub ridge: Rgb,
    pub peak: Rgb,
    pub flora: Rgb,
    pub ice: Rgb,
    pub dune: Rgb,
    /// Rayleigh sky / atmospheric scatter color (air tint & sunlit limb glow).
    pub atmo_color: Rgb,
    /// Area-weighted composite of ocean + continent + flora + ridge + ice + atmosphere.
    pub far_tint: Rgb,
}

#[derive(Clone, Debug)]
pub struct StarBody {
    pub id: u32,
    pub name: &'static str,
    pub sector: [i64; 3],
    pub position: Vec3,
    pub radius: f64,
    pub luminosity: f32,
    pub temperature_k: f32,
    pub color: Rgb,
}

#[derive(Clone, Debug)]
pub struct PlanetBody {
    pub id: u32,
    pub name: &'static str,
    pub parent_star_id: u32,
    pub local_offset: Vec3,
    pub position: Vec3,
    pub radius: f64,
    pub albedo: f32,
    pub seed: u32,
    pub max_terrain_height: f64,
    pub terrain_roughness: f32,
    pub climate: BodyClimate,
    pub palette: BodyPalette,
}

#[derive(Clone, Debug)]
pub struct MoonBody {
    pub id: u32,
    pub name: &'static str,
    pub parent_planet_id: u32,
    pub local_offset: Vec3,
    pub position: Vec3,
    pub radius: f64,
    pub albedo: f32,
    pub seed: u32,
    pub max_terrain_height: f64,
    pub terrain_roughness: f32,
    pub climate: BodyClimate,
    pub palette: BodyPalette,
}

#[derive(Clone, Debug)]
pub struct SolarSystem {
    pub seed: u64,
    pub stars: Vec<StarBody>,
    pub planets: Vec<PlanetBody>,
    pub moons: Vec<MoonBody>,
    last_stream_pos: Vec3,
    last_stream_pixel_angle: f64,
    stream_initialized: bool,
}

fn star_color_from_temp(temp_k: f64) -> Rgb {
    if temp_k < 3800.0 {
        [1.0, 0.62, 0.36]
    } else if temp_k < 5000.0 {
        [1.0, 0.78, 0.54]
    } else if temp_k < 6300.0 {
        [1.0, 0.95, 0.86]
    } else if temp_k < 8200.0 {
        [0.91, 0.96, 1.0]
    } else {
        [0.74, 0.86, 1.0]
    }
}

#[inline]
fn lerp_rgb(a: Rgb, b: Rgb, t: f32) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn jitter_rgb(base: Rgb, rng: &mut SplitMix64, amount: f64) -> Rgb {
    [
        (base[0] as f64 + rng.range(-amount, amount)).clamp(0.02, 0.98) as f32,
        (base[1] as f64 + rng.range(-amount, amount)).clamp(0.02, 0.98) as f32,
        (base[2] as f64 + rng.range(-amount, amount)).clamp(0.02, 0.98) as f32,
    ]
}

const STAR_NAMES: [&str; 12] = [
    "Sol", "Vega", "Altair", "Lyra-A", "Kepler", "Cygnus", "Sirius", "Procyon", "Antares",
    "Arcturus", "Helios", "Rigel",
];

const PLANET_NAMES: [&str; 20] = [
    "Pyros", "Aurelia", "Rubicon", "Thalassa", "Borealis", "Veridia", "Kaldor", "Solara",
    "Ochre", "Pelagios", "Glacies", "Caledon", "Tharsis", "Sirocco", "Nyx", "Vesper", "Orpheus",
    "Erebus", "Aether", "Hyperion",
];

const MOON_NAMES: [&str; 10] = [
    "Selene", "Phobos", "Lyra", "Io-Minor", "Calypso", "Tethys", "Europa-II", "Titania", "Oberon",
    "Rhea",
];

/// Computes the conserved far-space tint directly from a body's child ocean, continent, flora,
/// mountain-ridge, dune, and glacier colors weighted by their surface area fractions.
fn compute_conserved_far_tint(palette: &BodyPalette, climate: &BodyClimate) -> Rgb {
    if climate.archetype == BodyArchetype::GasGiant {
        let bands = lerp_rgb(
            lerp_rgb(palette.plain, palette.dune, 0.45),
            palette.ridge,
            0.28,
        );
        return lerp_rgb(bands, palette.atmo_color, 0.22);
    }

    let ocean_w = climate.ocean_frac.clamp(0.0, 0.92);
    let land_w = 1.0 - ocean_w;
    let ocean_vis = if climate.wetness > 0.5 {
        palette.ocean
    } else if climate.wetness > 0.15 {
        lerp_rgb(palette.ocean, palette.ice, 0.62)
    } else {
        lerp_rgb(palette.basin, palette.ocean, 0.45)
    };

    let flora_w = (climate.flora_density * 0.72).clamp(0.0, 0.75);
    let dune_w = (climate.dune_frac * 0.45 * (1.0 - flora_w)).clamp(0.0, 0.55);
    let ice_w = (climate.ice_frac * 0.45).clamp(0.0, 0.80);
    let mtn_w = (0.22 * (1.0 - ice_w)).clamp(0.05, 0.30);

    let mut land_col = lerp_rgb(palette.plain, palette.flora, flora_w);
    land_col = lerp_rgb(land_col, palette.dune, dune_w);
    land_col = lerp_rgb(land_col, palette.ridge, mtn_w);
    land_col = lerp_rgb(land_col, palette.ice, ice_w);

    let surf = lerp_rgb(land_col, ocean_vis, ocean_w.min(1.0 - land_w * 0.05));
    let atmo_tint = (climate.atmo_density * 0.12).clamp(0.0, 0.22);
    lerp_rgb(surf, palette.atmo_color, atmo_tint)
}

/// Hierarchical Star -> Planet archetype roll weighted by orbital insolation relative to frost line,
/// while preserving strong stochastic variety so rare surprise worlds still occur.
fn roll_planet_archetype_from_star(
    insolation: f64,
    rng: &mut SplitMix64,
) -> BodyArchetype {
    let r = rng.next_f64();
    if insolation > 2.6 {
        // Hot inner zone: volcanic & scorched deserts dominate, rare hot gas giant or arid-habitable
        if r < 0.44 {
            BodyArchetype::RockyVolcanic
        } else if r < 0.80 {
            BodyArchetype::AridDesert
        } else if r < 0.92 {
            BodyArchetype::GasGiant
        } else {
            BodyArchetype::Habitable
        }
    } else if insolation >= 0.42 {
        // Temperate habitable zone: lush terrestrial, oceanic, and steppe/desert worlds thrive
        if r < 0.46 {
            BodyArchetype::Habitable
        } else if r < 0.68 {
            BodyArchetype::Oceanic
        } else if r < 0.84 {
            BodyArchetype::AridDesert
        } else if r < 0.92 {
            BodyArchetype::RockyVolcanic
        } else if r < 0.97 {
            BodyArchetype::Glacial
        } else {
            BodyArchetype::GasGiant
        }
    } else {
        // Outer cold zone beyond frost line: ringed gas giants & glacial ice worlds dominate
        if r < 0.44 {
            BodyArchetype::GasGiant
        } else if r < 0.78 {
            BodyArchetype::Glacial
        } else if r < 0.90 {
            BodyArchetype::RockyVolcanic
        } else if r < 0.96 {
            BodyArchetype::AridDesert
        } else {
            BodyArchetype::Habitable
        }
    }
}

/// Hierarchical Planet -> Moon archetype roll: gas giants breed tidally heated volcanic & icy moons.
fn roll_moon_archetype_from_parent(
    parent_arch: BodyArchetype,
    insolation: f64,
    rng: &mut SplitMix64,
) -> BodyArchetype {
    let r = rng.next_f64();
    if parent_arch == BodyArchetype::GasGiant {
        if r < 0.42 {
            BodyArchetype::Glacial // Europa / Enceladus fractured ice moon
        } else if r < 0.76 {
            BodyArchetype::RockyVolcanic // Io-like tidally heated volcanic moon
        } else if r < 0.90 {
            BodyArchetype::Habitable // Rare lush exomoon warmed by tidal + star flux
        } else {
            BodyArchetype::AridDesert
        }
    } else if insolation < 0.45 {
        if r < 0.56 {
            BodyArchetype::Glacial
        } else if r < 0.88 {
            BodyArchetype::RockyVolcanic
        } else {
            BodyArchetype::AridDesert
        }
    } else if r < 0.16 {
        BodyArchetype::Habitable
    } else if r < 0.60 {
        BodyArchetype::RockyVolcanic
    } else if r < 0.78 {
        BodyArchetype::AridDesert
    } else if r < 0.92 {
        BodyArchetype::Glacial
    } else {
        BodyArchetype::Oceanic
    }
}

/// Generates probabilistic climate + physically grounded, non-cartoony linear palette inherited from
/// parent star insolation/color, body archetype, and moon/planet scale.
#[allow(clippy::too_many_arguments)]
fn generate_climate_and_palette(
    archetype: BodyArchetype,
    radius: f64,
    is_moon: bool,
    insolation: f64,
    star_color: Rgb,
    parent_is_gas_giant: bool,
    force_rings: bool,
    rng: &mut SplitMix64,
) -> (BodyClimate, BodyPalette, f32, f32, f64) {
    let height_ratio = match archetype {
        BodyArchetype::Habitable => rng.range(0.0034, 0.0046),
        BodyArchetype::AridDesert => rng.range(0.0042, 0.0056),
        BodyArchetype::Oceanic => rng.range(0.0028, 0.0040),
        BodyArchetype::Glacial => rng.range(0.0028, 0.0042),
        BodyArchetype::RockyVolcanic => rng.range(0.0048, 0.0066),
        BodyArchetype::GasGiant => rng.range(0.0005, 0.0009),
    } * if is_moon { 1.25 } else { 1.0 };
    let max_h = radius * height_ratio;

    let cold_bias = (1.0 - insolation.clamp(0.1, 2.5) / 1.4).clamp(-0.35, 0.45) as f32;
    let heat_bias = ((insolation - 1.0) * 0.25).clamp(-0.30, 0.45) as f32;

    let (
        ocean_frac,
        wetness,
        ice_frac,
        habitability,
        flora_density,
        dune_frac,
        albedo,
        roughness,
        atmo_density,
        atmo_height_ratio,
        cloud_cover,
        crater_density,
        volcanism,
    ) = match archetype {
        BodyArchetype::Habitable => (
            rng.range(0.38, 0.62) as f32,
            1.0_f32,
            (rng.range(0.12, 0.24) as f32 + cold_bias * 0.20).clamp(0.06, 0.42),
            rng.range(0.78, 1.0) as f32,
            rng.range(0.70, 0.96) as f32,
            (rng.range(0.18, 0.36) as f32 + heat_bias * 0.18).clamp(0.10, 0.50),
            rng.range(0.32, 0.42) as f32,
            rng.range(0.62, 0.74) as f32,
            rng.range(0.88, 1.15) as f32,
            rng.range(0.040, 0.060),
            rng.range(0.32, 0.56) as f32,
            rng.range(0.0, 0.05) as f32,
            rng.range(0.04, 0.16) as f32,
        ),
        BodyArchetype::AridDesert => {
            let thin_atmo = is_moon && rng.next_f64() < 0.45;
            (
                rng.range(0.14, 0.30) as f32,
                0.0_f32,
                (rng.range(0.02, 0.10) as f32 + cold_bias * 0.12).clamp(0.0, 0.24),
                rng.range(0.04, 0.15) as f32,
                rng.range(0.04, 0.14) as f32,
                rng.range(0.70, 0.96) as f32,
                rng.range(0.28, 0.38) as f32,
                rng.range(0.60, 0.74) as f32,
                if thin_atmo {
                    0.0_f32
                } else {
                    rng.range(0.42, 0.76) as f32
                },
                rng.range(0.030, 0.050),
                if thin_atmo {
                    0.0_f32
                } else {
                    rng.range(0.06, 0.18) as f32
                },
                if thin_atmo {
                    rng.range(0.45, 0.75) as f32
                } else {
                    rng.range(0.18, 0.42) as f32
                },
                rng.range(0.05, 0.22) as f32,
            )
        }
        BodyArchetype::Oceanic => (
            rng.range(0.68, 0.84) as f32,
            1.0_f32,
            (rng.range(0.10, 0.26) as f32 + cold_bias * 0.18).clamp(0.06, 0.40),
            rng.range(0.50, 0.85) as f32,
            rng.range(0.50, 0.84) as f32,
            rng.range(0.24, 0.44) as f32,
            rng.range(0.36, 0.46) as f32,
            rng.range(0.50, 0.64) as f32,
            rng.range(0.95, 1.25) as f32,
            rng.range(0.044, 0.065),
            rng.range(0.42, 0.66) as f32,
            rng.range(0.0, 0.03) as f32,
            rng.range(0.08, 0.24) as f32,
        ),
        BodyArchetype::Glacial => (
            rng.range(0.38, 0.70) as f32,
            0.35_f32,
            rng.range(0.74, 0.96) as f32,
            rng.range(0.0, 0.06) as f32,
            rng.range(0.0, 0.05) as f32,
            rng.range(0.12, 0.28) as f32,
            rng.range(0.52, 0.66) as f32,
            rng.range(0.44, 0.60) as f32,
            if is_moon {
                rng.range(0.14, 0.36) as f32
            } else {
                rng.range(0.45, 0.78) as f32
            },
            rng.range(0.030, 0.050),
            if is_moon {
                rng.range(0.04, 0.16) as f32
            } else {
                rng.range(0.18, 0.38) as f32
            },
            if parent_is_gas_giant {
                rng.range(0.25, 0.50) as f32 // resurfaced icy crust like Europa
            } else {
                rng.range(0.40, 0.72) as f32
            },
            if parent_is_gas_giant {
                rng.range(0.25, 0.55) as f32 // cryovolcanic plumes/ridges
            } else {
                rng.range(0.02, 0.12) as f32
            },
        ),
        BodyArchetype::RockyVolcanic => {
            let hot_volc = parent_is_gas_giant || (!is_moon && (insolation > 1.8 || rng.next_f64() < 0.55));
            (
                rng.range(0.08, 0.26) as f32,
                0.0_f32,
                rng.range(0.0, 0.06) as f32,
                0.0_f32,
                0.0_f32,
                rng.range(0.10, 0.25) as f32,
                rng.range(0.18, 0.32) as f32,
                rng.range(0.74, 0.90) as f32,
                if !hot_volc && (is_moon || rng.next_f64() < 0.70) {
                    0.0_f32 // crisp airless lunar/mercurian vacuum
                } else {
                    rng.range(0.24, 0.52) as f32 // volcanic sulfur/ash haze
                },
                rng.range(0.022, 0.038),
                if hot_volc {
                    rng.range(0.06, 0.20) as f32
                } else {
                    0.0_f32
                },
                if hot_volc {
                    rng.range(0.25, 0.55) as f32
                } else {
                    rng.range(0.75, 0.98) as f32 // heavily cratered lunar regolith
                },
                if hot_volc {
                    rng.range(0.68, 0.98) as f32 // active calderas, magma & sulfur
                } else {
                    rng.range(0.02, 0.16) as f32 // ancient mare basalt only
                },
            )
        }
        BodyArchetype::GasGiant => (
            0.0_f32,
            0.0_f32,
            0.0_f32,
            0.0_f32,
            0.0_f32,
            0.0_f32,
            rng.range(0.42, 0.56) as f32,
            rng.range(0.72, 0.86) as f32,
            rng.range(0.78, 1.08) as f32,
            rng.range(0.055, 0.080),
            1.0_f32,
            0.0_f32,
            0.0_f32,
        ),
    };

    // Planetary Ring System inheritance: Gas Giants almost always form majestic rings; rare icy/rocky worlds too.
    let has_rings = force_rings
        || (!is_moon
            && ((archetype == BodyArchetype::GasGiant && rng.next_f64() < 0.82)
                || (archetype == BodyArchetype::Glacial && rng.next_f64() < 0.24)
                || (archetype == BodyArchetype::AridDesert && rng.next_f64() < 0.08)));
    let (ring_inner_r, ring_outer_r, ring_density, ring_axis, ring_tint_warmth) = if has_rings {
        let inner = if force_rings {
            1.36_f32
        } else {
            rng.range(1.30, 1.52) as f32
        };
        let outer = if force_rings {
            2.42_f32
        } else {
            inner + rng.range(0.65, 1.25) as f32
        };
        let dens = if force_rings {
            0.88_f32
        } else {
            rng.range(0.48, 0.92) as f32
        };
        let tilt = if force_rings {
            0.38_f64 // ~22 deg dramatic Saturn obliquity
        } else {
            rng.range(0.14, 0.58)
        };
        let az = if force_rings {
            0.55_f64
        } else {
            rng.range(0.0, std::f64::consts::TAU)
        };
        let ax = [
            (tilt.sin() * az.cos()) as f32,
            tilt.cos() as f32,
            (tilt.sin() * az.sin()) as f32,
        ];
        let warmth = if archetype == BodyArchetype::Glacial {
            rng.range(0.05, 0.25) as f32
        } else if archetype == BodyArchetype::AridDesert {
            rng.range(0.65, 0.95) as f32
        } else {
            rng.range(0.28, 0.68) as f32
        };
        (inner, outer, dens, ax, warmth)
    } else {
        (0.0, 0.0, 0.0, [0.0, 1.0, 0.0], 0.5)
    };

    // Realistic physically-based linear flora reflectance (real chlorophyll/olive/pine reflectance is 0.025..0.095 linear!)
    // Subtle spectral inheritance from parent star color keeps worlds connected to their sun.
    let star_warm = ((star_color[0] - star_color[2]) * 0.5).clamp(-0.15, 0.35);
    let flora_themes: [Rgb; 4] = [
        [0.042 + star_warm * 0.03, 0.088, 0.024], // natural temperate olive-emerald meadow/oak
        [0.026 + star_warm * 0.02, 0.068, 0.030], // deep boreal spruce/pine
        [0.072 + star_warm * 0.04, 0.084, 0.026], // warm Mediterranean olive / dry steppe
        [0.030 + star_warm * 0.02, 0.076, 0.042], // misty coastal cedar / cypress
    ];
    let flora_base = flora_themes[(rng.next_u32() as usize) % flora_themes.len()];

    let mut palette = match archetype {
        BodyArchetype::Habitable => BodyPalette {
            ocean: jitter_rgb([0.005, 0.028, 0.082], rng, 0.008),
            basin: jitter_rgb([0.052, 0.062, 0.048], rng, 0.012),
            plain: jitter_rgb([0.115, 0.096, 0.064], rng, 0.018),
            ridge: jitter_rgb([0.155, 0.148, 0.138], rng, 0.018), // authentic weathered granite/slate
            peak: jitter_rgb([0.42, 0.44, 0.47], rng, 0.022),
            flora: jitter_rgb(flora_base, rng, 0.010),
            ice: jitter_rgb([0.58, 0.64, 0.70], rng, 0.022),
            dune: jitter_rgb([0.30, 0.225, 0.135], rng, 0.022), // natural quartz sand
            atmo_color: jitter_rgb([0.20, 0.48, 0.92], rng, 0.04),
            far_tint: [0.0; 3],
        },
        BodyArchetype::AridDesert => BodyPalette {
            ocean: jitter_rgb([0.18, 0.125, 0.082], rng, 0.018),
            basin: jitter_rgb([0.14, 0.078, 0.046], rng, 0.018),
            plain: jitter_rgb([0.27, 0.155, 0.082], rng, 0.025), // Navajo sandstone / terracotta
            ridge: jitter_rgb([0.20, 0.098, 0.056], rng, 0.022), // iron-oxide canyon cliff
            peak: jitter_rgb([0.38, 0.26, 0.175], rng, 0.025),
            flora: jitter_rgb([0.075, 0.082, 0.036], rng, 0.012), // sagebrush / scrub
            ice: jitter_rgb([0.48, 0.46, 0.44], rng, 0.022),
            dune: jitter_rgb([0.38, 0.245, 0.125], rng, 0.030), // golden-ochre erg sand
            atmo_color: jitter_rgb([0.78, 0.50, 0.30], rng, 0.05),
            far_tint: [0.0; 3],
        },
        BodyArchetype::Oceanic => BodyPalette {
            ocean: jitter_rgb([0.004, 0.036, 0.105], rng, 0.010),
            basin: jitter_rgb([0.018, 0.112, 0.135], rng, 0.016), // coral reef lagoon turquoise
            plain: jitter_rgb([0.135, 0.122, 0.078], rng, 0.018),
            ridge: jitter_rgb([0.125, 0.122, 0.118], rng, 0.018), // volcanic basalt islands
            peak: jitter_rgb([0.40, 0.42, 0.45], rng, 0.022),
            flora: jitter_rgb([0.032, 0.086, 0.030], rng, 0.012), // tropical island canopy
            ice: jitter_rgb([0.56, 0.63, 0.70], rng, 0.020),
            dune: jitter_rgb([0.35, 0.295, 0.205], rng, 0.022), // warm coral beach sand
            atmo_color: jitter_rgb([0.18, 0.54, 0.94], rng, 0.04),
            far_tint: [0.0; 3],
        },
        BodyArchetype::Glacial => BodyPalette {
            ocean: jitter_rgb([0.028, 0.085, 0.165], rng, 0.016),
            basin: jitter_rgb([0.065, 0.145, 0.235], rng, 0.018),
            plain: jitter_rgb([0.32, 0.40, 0.48], rng, 0.025),
            ridge: jitter_rgb([0.125, 0.155, 0.195], rng, 0.022), // dark exposed glacial slate
            peak: jitter_rgb([0.58, 0.64, 0.70], rng, 0.025),
            flora: jitter_rgb([0.055, 0.082, 0.060], rng, 0.012),
            ice: jitter_rgb([0.48, 0.58, 0.68], rng, 0.025),
            dune: jitter_rgb([0.40, 0.48, 0.56], rng, 0.025), // wind-scoured snow sastrugi
            atmo_color: jitter_rgb([0.40, 0.64, 0.92], rng, 0.05),
            far_tint: [0.0; 3],
        },
        BodyArchetype::RockyVolcanic => {
            if volcanism > 0.45 {
                // Active volcanic basalt + ochre sulfur/tuff world (Io / Mustafar / Iceland-on-steroids)
                BodyPalette {
                    ocean: jitter_rgb([0.038, 0.034, 0.034], rng, 0.010),
                    basin: jitter_rgb([0.062, 0.052, 0.048], rng, 0.014),
                    plain: jitter_rgb([0.105, 0.085, 0.072], rng, 0.018),
                    ridge: jitter_rgb([0.175, 0.110, 0.075], rng, 0.022),
                    peak: jitter_rgb([0.30, 0.19, 0.11], rng, 0.025),
                    flora: [0.09, 0.08, 0.07],
                    ice: jitter_rgb([0.38, 0.36, 0.24], rng, 0.022), // sulfur/silica vents
                    dune: jitter_rgb([0.125, 0.102, 0.088], rng, 0.018), // volcanic ash
                    atmo_color: jitter_rgb([0.66, 0.36, 0.20], rng, 0.05),
                    far_tint: [0.0; 3],
                }
            } else {
                // Authentic lunar / Mercury anorthosite highland & dark mare basalt palette
                BodyPalette {
                    ocean: jitter_rgb([0.062, 0.064, 0.068], rng, 0.012), // dark lunar maria
                    basin: jitter_rgb([0.088, 0.090, 0.095], rng, 0.014),
                    plain: jitter_rgb([0.165, 0.166, 0.170], rng, 0.020), // lunar regolith
                    ridge: jitter_rgb([0.235, 0.234, 0.238], rng, 0.022), // bright crater rims
                    peak: jitter_rgb([0.34, 0.345, 0.355], rng, 0.022),
                    flora: [0.14, 0.14, 0.145],
                    ice: jitter_rgb([0.40, 0.44, 0.50], rng, 0.022),
                    dune: jitter_rgb([0.185, 0.184, 0.186], rng, 0.020),
                    atmo_color: jitter_rgb([0.40, 0.46, 0.54], rng, 0.04),
                    far_tint: [0.0; 3],
                }
            }
        }
        BodyArchetype::GasGiant => {
            // Realistic Jovian cream/ochre/rust, Saturnian pale gold/amber, or Ice Giant sapphire-cyan
            let theme = if force_rings {
                0usize // Iconic warm Saturn/Jupiter amber-cream bands paired with dramatic icy rings
            } else {
                (rng.next_u32() as usize) % 3
            };
            match theme {
                0 => BodyPalette {
                    ocean: jitter_rgb([0.22, 0.125, 0.072], rng, 0.020),
                    basin: jitter_rgb([0.34, 0.155, 0.072], rng, 0.022), // Great Red Spot rust
                    plain: jitter_rgb([0.46, 0.35, 0.22], rng, 0.025),   // Saturnian gold/cream
                    ridge: jitter_rgb([0.22, 0.145, 0.092], rng, 0.020), // equatorial brown belt
                    peak: jitter_rgb([0.60, 0.54, 0.42], rng, 0.025),    // high ammonia cloud tops
                    flora: [0.34, 0.25, 0.16],
                    ice: jitter_rgb([0.52, 0.50, 0.46], rng, 0.022),
                    dune: jitter_rgb([0.48, 0.36, 0.22], rng, 0.025),
                    atmo_color: jitter_rgb([0.74, 0.58, 0.40], rng, 0.04),
                    far_tint: [0.0; 3],
                },
                1 => BodyPalette {
                    ocean: jitter_rgb([0.032, 0.088, 0.24], rng, 0.020),
                    basin: jitter_rgb([0.055, 0.165, 0.38], rng, 0.022),
                    plain: jitter_rgb([0.115, 0.275, 0.50], rng, 0.025),
                    ridge: jitter_rgb([0.048, 0.125, 0.30], rng, 0.020),
                    peak: jitter_rgb([0.38, 0.56, 0.72], rng, 0.025),
                    flora: [0.10, 0.24, 0.44],
                    ice: jitter_rgb([0.36, 0.48, 0.62], rng, 0.022),
                    dune: jitter_rgb([0.16, 0.33, 0.55], rng, 0.025),
                    atmo_color: jitter_rgb([0.22, 0.50, 0.90], rng, 0.04),
                    far_tint: [0.0; 3],
                },
                _ => BodyPalette {
                    ocean: jitter_rgb([0.14, 0.16, 0.22], rng, 0.020),
                    basin: jitter_rgb([0.28, 0.22, 0.18], rng, 0.022),
                    plain: jitter_rgb([0.42, 0.37, 0.29], rng, 0.025),
                    ridge: jitter_rgb([0.20, 0.17, 0.14], rng, 0.020),
                    peak: jitter_rgb([0.56, 0.52, 0.45], rng, 0.025),
                    flora: [0.28, 0.24, 0.19],
                    ice: jitter_rgb([0.50, 0.52, 0.56], rng, 0.022),
                    dune: jitter_rgb([0.44, 0.36, 0.26], rng, 0.025),
                    atmo_color: jitter_rgb([0.58, 0.54, 0.46], rng, 0.04),
                    far_tint: [0.0; 3],
                },
            }
        }
    };

    let ocean_level_m = 0.0_f64;
    let climate = BodyClimate {
        archetype,
        ocean_frac,
        wetness,
        ice_frac,
        habitability,
        flora_density,
        dune_frac,
        ocean_level_m,
        atmo_density,
        atmo_height_m: radius * atmo_height_ratio,
        cloud_cover,
        crater_density,
        volcanism,
        ring_inner_r,
        ring_outer_r,
        ring_density,
        ring_axis,
        ring_tint_warmth,
    };
    palette.far_tint = compute_conserved_far_tint(&palette, &climate);

    (climate, palette, albedo, roughness, max_h)
}

fn generate_sector_system(
    universe_seed: u64,
    sector: [i64; 3],
    star_id: u32,
    base_planet_id: u32,
    base_moon_id: u32,
) -> (StarBody, Vec<PlanetBody>, Vec<MoonBody>) {
    let is_home = sector == [0, 0, 0];
    let s_seed = if is_home {
        universe_seed
    } else {
        sector_seed(universe_seed, sector[0], sector[1], sector[2])
    };
    let mut rng = SplitMix64::new(s_seed);

    let star_pos = if is_home {
        [0.0, 0.0, 0.0]
    } else {
        let base = [
            sector[0] as f64 * STAR_SECTOR_SIZE,
            sector[1] as f64 * STAR_SECTOR_SIZE,
            sector[2] as f64 * STAR_SECTOR_SIZE,
        ];
        [
            base[0] + rng.range(-0.32, 0.32) * STAR_SECTOR_SIZE,
            base[1] + rng.range(-0.22, 0.22) * STAR_SECTOR_SIZE,
            base[2] + rng.range(-0.32, 0.32) * STAR_SECTOR_SIZE,
        ]
    };

    let star_temp = if is_home {
        rng.range(5400.0, 6500.0)
    } else {
        rng.range(3200.0, 10800.0)
    };
    let star_radius = if is_home {
        rng.range(6.4e8, 8.2e8)
    } else {
        rng.range(3.8e8, 1.65e9)
    };
    let star_name = if is_home {
        "Sol"
    } else {
        STAR_NAMES[(rng.next_u32() as usize) % STAR_NAMES.len()]
    };
    let star = StarBody {
        id: star_id,
        name: star_name,
        sector,
        position: star_pos,
        radius: star_radius,
        luminosity: rng.range(0.85, 1.75) as f32,
        temperature_k: star_temp as f32,
        color: star_color_from_temp(star_temp),
    };

    let planet_count = if is_home {
        6usize
    } else {
        3 + (rng.next_u32() as usize % 4)
    };

    let home_orbital_au = [0.50, 1.05, 1.78, 4.2, 9.4, 16.8];
    let home_radius_km: [(f64, f64); 6] = [
        (2400.0, 3600.0),
        (5800.0, 6900.0),
        (3800.0, 5200.0),
        (7200.0, 9600.0),
        (11000.0, 16500.0),
        (28000.0, 44000.0),
    ];
    let home_archetypes = [
        BodyArchetype::RockyVolcanic,
        BodyArchetype::Habitable,
        BodyArchetype::AridDesert,
        BodyArchetype::Oceanic,
        BodyArchetype::Glacial,
        BodyArchetype::GasGiant,
    ];

    let mut planets = Vec::with_capacity(planet_count);
    let mut moons = Vec::new();
    let mut moon_counter = base_moon_id;

    for i in 0..planet_count {
        let orbit_dist = if is_home {
            home_orbital_au[i] * rng.range(0.92, 1.08) * AU_METERS
        } else {
            (0.45 * 2.15_f64.powi(i as i32)) * rng.range(0.82, 1.22) * AU_METERS
        };
        let orbit_au = (orbit_dist / AU_METERS).max(0.15);
        // Star -> Planet insolation inheritance (normalized so 1.0 AU around a 1.0 lum sun = 1.0)
        let insolation = (star.luminosity as f64) / (orbit_au * orbit_au);
        let archetype = if is_home {
            home_archetypes[i]
        } else {
            roll_planet_archetype_from_star(insolation, &mut rng)
        };
        let angle = (i as f64) * 1.12 + rng.range(-0.28, 0.28);
        let inc = rng.range(-0.045, 0.045);
        let radius = if is_home {
            rng.range(home_radius_km[i].0, home_radius_km[i].1) * 1000.0
        } else {
            match archetype {
                BodyArchetype::GasGiant => rng.range(24000.0, 52000.0) * 1000.0,
                BodyArchetype::Glacial | BodyArchetype::Oceanic => rng.range(5200.0, 18000.0) * 1000.0,
                _ => rng.range(2400.0, 9200.0) * 1000.0,
            }
        };
        let local_offset = [
            angle.cos() * orbit_dist,
            inc.sin() * orbit_dist,
            angle.sin() * orbit_dist,
        ];
        let position = v3_add(star.position, local_offset);
        let name = PLANET_NAMES[((base_planet_id as usize) + i) % PLANET_NAMES.len()];
        let force_rings = is_home && i == 5;
        let (climate, palette, albedo, roughness, max_h) = generate_climate_and_palette(
            archetype,
            radius,
            false,
            insolation,
            star.color,
            false,
            force_rings,
            &mut rng,
        );

        let pid = base_planet_id + i as u32;
        let planet = PlanetBody {
            id: pid,
            name,
            parent_star_id: star_id,
            local_offset,
            position,
            radius,
            albedo,
            seed: (rng.next_u32() % 90_000) + 1_000,
            max_terrain_height: max_h,
            terrain_roughness: roughness,
            climate,
            palette,
        };
        planets.push(planet);

        let moon_count = if is_home {
            match i {
                1 => 1, // Cratered lunar moon orbiting flagship habitable planet
                3 => 2, // 1 Rocky + 1 Habitable moon orbiting oceanic planet
                4 => 1, // Glacial moon orbiting glacial planet
                5 => 2, // Tidally heated volcanic Io-moon + Europa icy moon orbiting ringed gas giant
                _ => 0,
            }
        } else if archetype == BodyArchetype::GasGiant {
            1 + (rng.next_u32() as usize % 3)
        } else {
            let r = rng.next_f64();
            if r < 0.35 {
                0
            } else if r < 0.78 {
                1
            } else {
                2
            }
        };

        for m in 0..moon_count {
            let m_arch = if is_home {
                match (i, m) {
                    (1, 0) => BodyArchetype::RockyVolcanic,
                    (3, 0) => BodyArchetype::RockyVolcanic,
                    (3, 1) => BodyArchetype::Habitable,
                    (4, 0) => BodyArchetype::Glacial,
                    (5, 0) => BodyArchetype::Glacial,
                    (5, 1) => BodyArchetype::RockyVolcanic,
                    _ => roll_moon_archetype_from_parent(archetype, insolation, &mut rng),
                }
            } else {
                roll_moon_archetype_from_parent(archetype, insolation, &mut rng)
            };
            let m_radius = if is_home && i == 1 {
                rng.range(1350.0, 1750.0) * 1000.0
            } else if archetype == BodyArchetype::GasGiant {
                rng.range(1400.0, 2600.0) * 1000.0
            } else {
                rng.range(850.0, 2300.0) * 1000.0
            };
            let m_orbit = if archetype == BodyArchetype::GasGiant {
                radius * (3.2 + m as f64 * 1.9) // orbits cleanly outside the planetary ring system!
            } else {
                radius * if is_home && i == 1 { 6.5 } else { 3.6 + m as f64 * 2.4 }
            };
            let m_angle = if is_home && i == 1 {
                angle + std::f64::consts::PI + 0.52
            } else if is_home && i == 5 {
                angle + 0.75 + m as f64 * 1.85
            } else {
                rng.range(0.0, std::f64::consts::TAU)
            };
            let m_elev = if is_home && i == 1 {
                0.24
            } else if archetype == BodyArchetype::GasGiant {
                0.08 * (m as f64 - 0.5)
            } else {
                rng.range(-0.18, 0.18)
            };
            let m_offset = [
                m_angle.cos() * m_elev.cos() * m_orbit,
                m_elev.sin() * m_orbit,
                m_angle.sin() * m_elev.cos() * m_orbit,
            ];
            let (m_climate, m_palette, m_albedo, m_rough, m_max_h) = generate_climate_and_palette(
                m_arch,
                m_radius,
                true,
                insolation,
                star.color,
                archetype == BodyArchetype::GasGiant,
                false,
                &mut rng,
            );

            let moon = MoonBody {
                id: moon_counter,
                name: MOON_NAMES[(moon_counter as usize) % MOON_NAMES.len()],
                parent_planet_id: pid,
                local_offset: m_offset,
                position: v3_add(position, m_offset),
                radius: m_radius,
                albedo: m_albedo,
                seed: (rng.next_u32() % 90_000) + 10_000,
                max_terrain_height: m_max_h,
                terrain_roughness: m_rough,
                climate: m_climate,
                palette: m_palette,
            };
            moons.push(moon);
            moon_counter += 1;
        }
    }

    (star, planets, moons)
}

impl SolarSystem {
    /// Generates the initial universe view centered on Home Sector `(0, 0, 0)` plus surrounding
    /// procedural star systems so distant stars are immediately visible as sub-pixel HDR dots.
    pub fn generate(seed: u64) -> Self {
        let mut sys = Self {
            seed,
            stars: Vec::new(),
            planets: Vec::new(),
            moons: Vec::new(),
            last_stream_pos: [0.0, 0.0, 0.0],
            last_stream_pixel_angle: 0.001,
            stream_initialized: false,
        };
        sys.stream_around([0.0, 0.0, 0.0], 0.001);
        sys
    }

    /// Streams infinite procedural star systems around `camera_pos` using the dynamic `pixel_angle`
    /// visibility formula. Pre-generates distant stars & nearby planets/moons cheaply for sub-pixel
    /// HDR dot rendering before they resolve into 1-px disks.
    pub fn stream_around(&mut self, camera_pos: Vec3, pixel_angle: f64) {
        let pa = pixel_angle.clamp(1e-6, 0.05);
        if self.stream_initialized {
            let moved = v3_len(v3_sub(camera_pos, self.last_stream_pos));
            let pa_ratio = (pa / self.last_stream_pixel_angle.max(1e-7) - 1.0).abs();
            // Skip re-streaming when camera hasn't moved far in interplanetary terms
            if moved < 0.05 * AU_METERS && pa_ratio < 0.15 {
                return;
            }
        }
        self.last_stream_pos = camera_pos;
        self.last_stream_pixel_angle = pa;
        self.stream_initialized = true;

        let cur_sx = (camera_pos[0] / STAR_SECTOR_SIZE).round() as i64;
        let cur_sy = (camera_pos[1] / STAR_SECTOR_SIZE).round() as i64;
        let cur_sz = (camera_pos[2] / STAR_SECTOR_SIZE).round() as i64;
        let in_home_neighborhood = v3_len(camera_pos) < 35.0 * AU_METERS;

        // Dynamic generation horizons coupled to FOV, screen width, and resolution scale:
        // - Planets pre-generate well before 1 px (0.02 px sub-pixel dot margin, min 28 AU around current star)
        // - Moons pre-generate well before 1 px (0.04 px sub-pixel dot margin, min 40M km)
        let planet_gen_dist = dynamic_gen_distance(3.6e7, pa, 0.02).max(28.0 * AU_METERS);
        let moon_gen_dist = dynamic_gen_distance(4.6e6, pa, 0.04).max(4.0e10);

        struct SectorPack {
            dist: f64,
            is_home: bool,
            star: StarBody,
            planets: Vec<PlanetBody>,
            moons: Vec<MoonBody>,
        }

        let mut packs: Vec<SectorPack> = Vec::with_capacity(27);
        let mut next_star_id = 0u32;
        let mut next_planet_id = 0u32;
        let mut next_moon_id = 0u32;

        // Always generate sector (0,0,0) first when near home so home indices stay rock-solid
        let mut coords = Vec::with_capacity(27);
        if in_home_neighborhood {
            coords.push([0, 0, 0]);
        }
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let c = [cur_sx + dx, cur_sy + dy, cur_sz + dz];
                    if in_home_neighborhood && c == [0, 0, 0] {
                        continue;
                    }
                    coords.push(c);
                }
            }
        }

        for c in coords {
            let (star, planets, moons) =
                generate_sector_system(self.seed, c, next_star_id, next_planet_id, next_moon_id);
            next_star_id += 1;
            next_planet_id += planets.len() as u32;
            next_moon_id += moons.len() as u32;
            let dist = v3_len(v3_sub(star.position, camera_pos));
            packs.push(SectorPack {
                dist,
                is_home: c == [0, 0, 0],
                star,
                planets,
                moons,
            });
        }

        // Sort nearest stars first (keeping Home System at slot 0 when in home neighborhood)
        packs.sort_by(|a, b| {
            if in_home_neighborhood {
                if a.is_home != b.is_home {
                    return b.is_home.cmp(&a.is_home);
                }
            }
            a.dist.total_cmp(&b.dist)
        });

        let mut out_stars = Vec::with_capacity(MAX_STREAMED_STARS);
        let mut out_planets = Vec::with_capacity(MAX_STREAMED_PLANETS);
        let mut out_moons = Vec::with_capacity(MAX_STREAMED_MOONS);

        for (idx, pack) in packs.into_iter().enumerate() {
            if out_stars.len() < MAX_STREAMED_STARS {
                out_stars.push(pack.star);
            }
            let include_system_bodies = idx == 0 || pack.dist <= planet_gen_dist;
            if !include_system_bodies {
                continue;
            }
            for p in pack.planets {
                if out_planets.len() >= MAX_STREAMED_PLANETS {
                    break;
                }
                let p_dist = v3_len(v3_sub(p.position, camera_pos));
                let pid = p.id;
                let keep_home_moons = in_home_neighborhood && pack.is_home;
                out_planets.push(p);
                if keep_home_moons || p_dist <= moon_gen_dist {
                    for m in &pack.moons {
                        if m.parent_planet_id == pid && out_moons.len() < MAX_STREAMED_MOONS {
                            out_moons.push(m.clone());
                        }
                    }
                }
            }
        }

        self.stars = out_stars;
        self.planets = out_planets;
        self.moons = out_moons;
    }

    /// Finds the first planet index matching the given archetype (or falls back to index 0).
    pub fn find_planet_by_archetype(&self, arch: BodyArchetype) -> usize {
        self.planets
            .iter()
            .position(|p| p.climate.archetype == arch)
            .unwrap_or(0)
    }

    /// Finds the first moon index matching the given archetype (or falls back to index 0).
    pub fn find_moon_by_archetype(&self, arch: BodyArchetype) -> usize {
        self.moons
            .iter()
            .position(|m| m.climate.archetype == arch)
            .unwrap_or(0)
    }
}

// --- Unified Multi-Scale Procedural SDF (Matches src/shaders/sdf.wgsl) ---

#[inline]
fn hash3_u32(ix: i32, iy: i32, iz: i32, seed: u32) -> u32 {
    let mut h = (ix as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((iy as u32).wrapping_mul(668_265_263))
        .wrapping_add((iz as u32).wrapping_mul(2_147_483_647))
        .wrapping_add(seed.wrapping_mul(1_274_126_177));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^ (h >> 16)
}

#[inline]
fn hash3(ix: i32, iy: i32, iz: i32, seed: u32) -> f64 {
    (hash3_u32(ix, iy, iz, seed) as f64) * (1.0 / 4_294_967_295.0)
}

#[inline]
fn grad3_dot(h: u32, dx: f64, dy: f64, dz: f64) -> f64 {
    let g = h & 15;
    let u = if g < 8 { dx } else { dy };
    let v = if g < 4 {
        dy
    } else if g == 12 || g == 14 {
        dx
    } else {
        dz
    };
    let a = if (g & 1) == 0 { u } else { -u };
    let b = if (g & 2) == 0 { v } else { -v };
    a + b
}

pub fn value_noise_3d(x: f64, y: f64, z: f64, seed: u32) -> f64 {
    let fx_fl = x.floor();
    let fy_fl = y.floor();
    let fz_fl = z.floor();
    let ix = fx_fl as i64 as i32;
    let iy = fy_fl as i64 as i32;
    let iz = fz_fl as i64 as i32;

    let fx = x - fx_fl;
    let fy = y - fy_fl;
    let fz = z - fz_fl;

    // Quintic C2 fade eliminates axis-aligned normal creases at integer cell boundaries
    let ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);
    let uz = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0);

    let n000 = grad3_dot(hash3_u32(ix, iy, iz, seed), fx, fy, fz);
    let n100 = grad3_dot(hash3_u32(ix.wrapping_add(1), iy, iz, seed), fx - 1.0, fy, fz);
    let n010 = grad3_dot(hash3_u32(ix, iy.wrapping_add(1), iz, seed), fx, fy - 1.0, fz);
    let n110 = grad3_dot(
        hash3_u32(ix.wrapping_add(1), iy.wrapping_add(1), iz, seed),
        fx - 1.0,
        fy - 1.0,
        fz,
    );
    let n001 = grad3_dot(hash3_u32(ix, iy, iz.wrapping_add(1), seed), fx, fy, fz - 1.0);
    let n101 = grad3_dot(
        hash3_u32(ix.wrapping_add(1), iy, iz.wrapping_add(1), seed),
        fx - 1.0,
        fy,
        fz - 1.0,
    );
    let n011 = grad3_dot(
        hash3_u32(ix, iy.wrapping_add(1), iz.wrapping_add(1), seed),
        fx,
        fy - 1.0,
        fz - 1.0,
    );
    let n111 = grad3_dot(
        hash3_u32(ix.wrapping_add(1), iy.wrapping_add(1), iz.wrapping_add(1), seed),
        fx - 1.0,
        fy - 1.0,
        fz - 1.0,
    );

    let nx00 = n000 + (n100 - n000) * ux;
    let nx10 = n010 + (n110 - n010) * ux;
    let nx01 = n001 + (n101 - n001) * ux;
    let nx11 = n011 + (n111 - n011) * ux;

    let nxy0 = nx00 + (nx10 - nx00) * uy;
    let nxy1 = nx01 + (nx11 - nx01) * uy;

    ((nxy0 + (nxy1 - nxy0) * uz) * 1.15).clamp(-1.0, 1.0)
}

#[inline]
fn smooth_ridge(n: f64) -> f64 {
    (0.515 - (n * n + 0.006).sqrt()) * 1.75
}

/// Evaluates macro tectonic layers (Layers 3, 4, 6, 7: Oceans, Continents, Mountain Ranges, Islands)
/// matching `src/shaders/sdf.wgsl`. Returns `(displacement_m, continent_signed)`.
#[inline]
fn evaluate_macro_layers_f64(
    local_pos: Vec3,
    radius: f64,
    max_terrain_height: f64,
    ocean_frac: f64,
    body_seed: u32,
    voxel_spacing: f64,
) -> (f64, f64) {
    // Layer 3 & 4: Oceans & Continents
    let wl0 = (radius * 0.50).max(32_768.0);
    let wl1 = (wl0 * 0.42).max(16_384.0);
    let w_cont = pixel_layer_weight(radius * 1.8, voxel_spacing);
    if w_cont <= 0.0001 {
        return (0.0, 0.0);
    }

    let inv0 = 1.0 / wl0;
    let n0 = value_noise_3d(
        local_pos[0] * inv0,
        local_pos[1] * inv0,
        local_pos[2] * inv0,
        body_seed,
    );
    let inv1 = 1.0 / wl1;
    let n1 = value_noise_3d(
        local_pos[0] * inv1,
        local_pos[1] * inv1,
        local_pos[2] * inv1,
        body_seed.wrapping_add(97),
    );
    let cont_raw = n0 * 0.72 + n1 * 0.28;
    let sea_thresh = (ocean_frac * 2.0 - 1.0) * 0.52;
    let cont_signed = cont_raw - sea_thresh;

    let shelf = smoothstep(-0.14, 0.14, cont_signed);
    let mut total = ((shelf * 2.0 - 1.0) * 0.16 + cont_signed * 0.14) * max_terrain_height * w_cont;

    // Layer 6: Mountain Ranges (~1,000 km span — sharp tectonic belts instead of lifting whole continents!)
    let w_mtn = pixel_layer_weight(1.2e6, voxel_spacing);
    if w_mtn > 0.0001 {
        let wl2 = (radius * 0.12).max(16_384.0);
        let inv2 = 1.0 / wl2;
        let n2 = value_noise_3d(
            local_pos[0] * inv2,
            local_pos[1] * inv2,
            local_pos[2] * inv2,
            body_seed.wrapping_add(194),
        );
        let land_mask = smoothstep(-0.02, 0.22, cont_signed);
        let mtn_chain = smooth_ridge(n2).max(0.0).powf(2.6);
        total += mtn_chain * max_terrain_height * (0.58 * (0.20 + 0.80 * land_mask)) * w_mtn;
    }

    // Layer 7: Islands (~500 km span, emerging from ocean/coastal basins)
    let w_isl = pixel_layer_weight(5.0e5, voxel_spacing);
    if w_isl > 0.0001 && ocean_frac > 0.08 {
        let wl3 = (radius * 0.045).max(16_384.0);
        let inv3 = 1.0 / wl3;
        let n3 = value_noise_3d(
            local_pos[0] * inv3,
            local_pos[1] * inv3,
            local_pos[2] * inv3,
            body_seed.wrapping_add(291),
        );
        let ocean_mask = 1.0 - smoothstep(-0.18, 0.06, cont_signed);
        let isl = smoothstep(0.28, 0.78, n3);
        total += isl * max_terrain_height * 0.48 * ocean_mask * w_isl;
    }

    (total, cont_signed)
}

/// Evaluates unclamped macro layers (wl >= 16.4 km) and their exact f64 gradient at camera-local
/// coordinates once per frame so close-range GPU raymarching skips macro octaves completely.
pub fn evaluate_macro_terrain_and_grad(
    local_pos: Vec3,
    radius: f64,
    max_terrain_height: f64,
    ocean_frac: f64,
    body_seed: u32,
) -> (f64, [f32; 3], f32) {
    if max_terrain_height <= 0.0 {
        return (0.0, [0.0; 3], 0.0);
    }
    let (val, cont_signed) =
        evaluate_macro_layers_f64(local_pos, radius, max_terrain_height, ocean_frac, body_seed, 0.001);
    let h = 0.25;
    let inv_2h = 0.5 / h;
    let gx = (evaluate_macro_layers_f64(
        [local_pos[0] + h, local_pos[1], local_pos[2]],
        radius,
        max_terrain_height,
        ocean_frac,
        body_seed,
        0.001,
    )
    .0 - evaluate_macro_layers_f64(
        [local_pos[0] - h, local_pos[1], local_pos[2]],
        radius,
        max_terrain_height,
        ocean_frac,
        body_seed,
        0.001,
    )
    .0) * inv_2h;
    let gy = (evaluate_macro_layers_f64(
        [local_pos[0], local_pos[1] + h, local_pos[2]],
        radius,
        max_terrain_height,
        ocean_frac,
        body_seed,
        0.001,
    )
    .0 - evaluate_macro_layers_f64(
        [local_pos[0], local_pos[1] - h, local_pos[2]],
        radius,
        max_terrain_height,
        ocean_frac,
        body_seed,
        0.001,
    )
    .0) * inv_2h;
    let gz = (evaluate_macro_layers_f64(
        [local_pos[0], local_pos[1], local_pos[2] + h],
        radius,
        max_terrain_height,
        ocean_frac,
        body_seed,
        0.001,
    )
    .0 - evaluate_macro_layers_f64(
        [local_pos[0], local_pos[1], local_pos[2] - h],
        radius,
        max_terrain_height,
        ocean_frac,
        body_seed,
        0.001,
    )
    .0) * inv_2h;
    (val, [gx as f32, gy as f32, gz as f32], cont_signed as f32)
}

/// Evaluates all hierarchical terrain layers (Layers 3, 4, 6, 7, 8, 9, 10, 11 + micro-relief / sand grains)
/// matching `src/shaders/sdf.wgsl`.
pub fn evaluate_terrain_displacement(
    local_pos: Vec3,
    radius: f64,
    max_terrain_height: f64,
    roughness: f64,
    climate: &BodyClimate,
    body_seed: u32,
    voxel_spacing: f64,
) -> f64 {
    if max_terrain_height <= 0.0 || climate.archetype == BodyArchetype::GasGiant {
        return 0.0;
    }

    let (mut total, cont_signed) = evaluate_macro_layers_f64(
        local_pos,
        radius,
        max_terrain_height,
        climate.ocean_frac as f64,
        body_seed,
        voxel_spacing,
    );

    let rough_boost = 0.75 + roughness * 0.55;
    let land_mask = smoothstep(-0.04, 0.12, cont_signed);

    // Layer 8: Inland Lakes (~50 km span, 16384 m wavelength)
    let w_lake = pixel_layer_weight(50_000.0, voxel_spacing);
    if w_lake > 0.0001 && land_mask > 0.01 {
        let inv = 1.0 / 16_384.0;
        let n_lake = value_noise_3d(
            local_pos[0] * inv,
            local_pos[1] * inv,
            local_pos[2] * inv,
            body_seed.wrapping_add(388),
        );
        let basin = smoothstep(-0.42, -0.78, n_lake);
        total -= basin * max_terrain_height * 0.075 * land_mask * w_lake;
    }

    // Layer 9: Glaciers & U-shaped Valleys (~20 km span, 4096 m wavelength)
    let w_val = pixel_layer_weight(20_000.0, voxel_spacing);
    if w_val > 0.0001 {
        let inv = 1.0 / 4096.0;
        let n_val = value_noise_3d(
            local_pos[0] * inv,
            local_pos[1] * inv,
            local_pos[2] * inv,
            body_seed.wrapping_add(485),
        );
        let u_valley = (n_val * n_val + 0.02).sqrt() - 0.55;
        total += u_valley * max_terrain_height * 0.036 * rough_boost * w_val;
    }

    // Layer 10: Individual Mountains & Stratified Canyon Mesas (~5 km span, 1024 m & 256 m wavelengths)
    let is_arid = climate.archetype == BodyArchetype::AridDesert;
    let is_glacial = climate.archetype == BodyArchetype::Glacial;
    let w_peak = pixel_layer_weight(5_000.0, voxel_spacing);
    if w_peak > 0.0001 {
        let inv1024 = 1.0 / 1024.0;
        let n_p0 = value_noise_3d(
            local_pos[0] * inv1024,
            local_pos[1] * inv1024,
            local_pos[2] * inv1024,
            body_seed.wrapping_add(582),
        );
        let amp1024 = (max_terrain_height * 0.0065).min(155.0) * rough_boost;
        let mut h1024 = smooth_ridge(n_p0);
        if is_arid {
            // Stratified stepped canyon mesas & horizontal sedimentary benches
            let steps = 4.0;
            let s = h1024 * steps;
            let terraced = (s.floor() + smoothstep(0.18, 0.82, s - s.floor())) / steps;
            h1024 = h1024 * 0.35 + terraced * 0.65;
        }
        total += h1024 * amp1024 * w_peak;

        let w_p1 = pixel_layer_weight(1_200.0, voxel_spacing);
        if w_p1 > 0.0001 {
            let inv256 = 1.0 / 256.0;
            let n_p1 = value_noise_3d(
                local_pos[0] * inv256,
                local_pos[1] * inv256,
                local_pos[2] * inv256,
                body_seed.wrapping_add(679),
            );
            let amp256 = (max_terrain_height * 0.0014).min(26.0) * rough_boost;
            let mut h256 = smooth_ridge(n_p1);
            if is_arid {
                let s = h256 * 3.0;
                let terraced = (s.floor() + smoothstep(0.20, 0.80, s - s.floor())) / 3.0;
                h256 = h256 * 0.40 + terraced * 0.60;
            } else if is_glacial {
                // Sharp glacial crevasse cracks
                let crev = (-smoothstep(0.08, 0.0, n_p1.abs())) * 0.85;
                h256 = h256 * 0.55 + crev;
            }
            total += h256 * amp256 * w_p1;
        }
    }

    // Multi-Scale Realistic Impact Craters (4096 m basins + 512 m complex craters + 64 m bowl craters)
    let crater_dens = climate.crater_density as f64;
    if crater_dens > 0.02 {
        let c_cells = [4096.0_f64, 512.0, 64.0];
        let c_spans = [10_000.0_f64, 1_400.0, 180.0];
        let c_depths = [
            (max_terrain_height * 0.065).min(380.0),
            (max_terrain_height * 0.012).min(52.0),
            6.5,
        ];
        for ci in 0..3 {
            let wc = pixel_layer_weight(c_spans[ci], voxel_spacing);
            if wc <= 0.0001 {
                continue;
            }
            let cell = c_cells[ci];
            let inv_c = 1.0 / cell;
            let cx = (local_pos[0] * inv_c).floor();
            let cy = (local_pos[1] * inv_c).floor();
            let cz = (local_pos[2] * inv_c).floor();
            let cseed = body_seed.wrapping_add(3100 + ci as u32 * 211);
            let h = hash3(cx as i64 as i32, cy as i64 as i32, cz as i64 as i32, cseed);
            let thresh = 1.0 - (0.52 * crater_dens).min(0.68);
            if h > thresh {
                let jx = (hash3(cx as i64 as i32, cy as i64 as i32, cz as i64 as i32, cseed + 13) - 0.5) * 0.36;
                let jy = (hash3(cx as i64 as i32, cy as i64 as i32, cz as i64 as i32, cseed + 29) - 0.5) * 0.36;
                let jz = (hash3(cx as i64 as i32, cy as i64 as i32, cz as i64 as i32, cseed + 47) - 0.5) * 0.36;
                let dx = local_pos[0] * inv_c - (cx + 0.5 + jx);
                let dy = local_pos[1] * inv_c - (cy + 0.5 + jy);
                let dz = local_pos[2] * inv_c - (cz + 0.5 + jz);
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                let rad = 0.22 + 0.15 * ((h - thresh) / (1.0 - thresh).max(0.01));
                let u = dist / rad;
                if u < 1.35 {
                    let bowl = if u < 1.0 { (u * u - 1.0) * 0.92 } else { 0.0 };
                    let rim = (-((u - 1.0) * 4.8).powi(2)).exp() * 0.28;
                    let peak = if ci < 2 && u < 0.35 {
                        (1.0 - u / 0.35).powi(2) * 0.30
                    } else {
                        0.0
                    };
                    let fade_edge = smoothstep(1.35, 1.08, u);
                    total += (bowl + rim + peak) * fade_edge * c_depths[ci] * wc;
                }
            }
        }
    }

    // Layer 11: Sharp Wind-Sculpted Sand Dunes & Rolling Hills (~100 m span, 64 m + 16 m)
    let w_dune = pixel_layer_weight(120.0, voxel_spacing);
    if w_dune > 0.0001 {
        let inv64 = 1.0 / 64.0;
        let n_hill = value_noise_3d(
            local_pos[0] * inv64,
            local_pos[1] * inv64,
            local_pos[2] * inv64,
            body_seed.wrapping_add(776),
        );
        let amp64 = (max_terrain_height * 0.00032).min(5.5) * rough_boost;
        total += n_hill * amp64 * w_dune;

        let w_d16 = pixel_layer_weight(35.0, voxel_spacing);
        if w_d16 > 0.0001 {
            let inv16 = 1.0 / 16.0;
            let n_w = value_noise_3d(
                local_pos[0] * inv16,
                local_pos[1] * inv16,
                local_pos[2] * inv16,
                body_seed.wrapping_add(873),
            );
            let dune_strength = (climate.dune_frac as f64).clamp(0.05, 1.0);
            // Sharp asymmetric knife-edge barchan/star dune crests (matches GPU bit-masked `(cam_cell & 15)`)
            let phase = (local_pos[0] + local_pos[2]) * (std::f64::consts::TAU / 16.0) + n_w * 2.4;
            let s_p = (phase + 0.38 * phase.sin()).sin();
            let knife_dune = (1.0 - (s_p * s_p + 0.03).sqrt()) * 1.65 - 0.65;
            total += (n_w * 0.38 + knife_dune * 0.62 * dune_strength)
                * (max_terrain_height * 0.00014).clamp(0.35, 1.85)
                * w_d16;
        }
    }

    // Fine rocky/soil micro-octaves + 25cm Wind Sand Ripples + Layer 21: Coarse Sand Grains (4m down to 2mm)
    let fine_wls = [4.0_f64, 1.0, 0.25, 0.0625, 0.015625, 0.00390625];
    let fine_amps = [0.22_f64, 0.065, 0.018, 0.0048, 0.0014, 0.00045];
    for (idx, (&wl, &base_amp)) in fine_wls.iter().zip(fine_amps.iter()).enumerate() {
        let w = pixel_layer_weight(wl * 2.2, voxel_spacing);
        if w <= 0.0001 {
            break;
        }
        let inv = 1.0 / wl;
        let n = value_noise_3d(
            local_pos[0] * inv,
            local_pos[1] * inv,
            local_pos[2] * inv,
            body_seed.wrapping_add(970 + (idx as u32) * 97),
        );
        let grain_boost = if idx >= 4 {
            0.7 + 0.9 * (climate.dune_frac as f64)
        } else {
            rough_boost
        };
        let mut shaped = n;
        if idx == 2 && climate.dune_frac > 0.25 {
            // 25 cm wind-blown sand ripples
            let r_phase = (local_pos[0] * 0.8 + local_pos[2] * 0.6) * (std::f64::consts::TAU * 4.0) + n * 1.4;
            let ripple = r_phase.sin();
            shaped = n * 0.60 + ripple * 0.40 * (climate.dune_frac as f64);
        }
        total += shaped * base_amp * grain_boost * w;
    }

    total.clamp(-max_terrain_height, max_terrain_height)
}

/// CPU collision-safe surface prop SDF (Trees trunks & Boulders) for player collision.
pub fn evaluate_surface_props_sdf(
    local_pos: Vec3,
    base_terrain_sdf: f64,
    climate: &BodyClimate,
    body_seed: u32,
    voxel_spacing: f64,
) -> f64 {
    if voxel_spacing > 12.0 || base_terrain_sdf.abs() > 13.5 {
        return base_terrain_sdf;
    }
    let radial_up = v3_norm(local_pos);
    let ground_p = v3_sub(local_pos, v3_scale(radial_up, base_terrain_sdf));
    let mut d = base_terrain_sdf;

    // Layer 13: Boulders (4m cell)
    let w_b = pixel_layer_weight(3.5, voxel_spacing);
    if w_b > 0.01 && base_terrain_sdf.abs() < 3.0 {
        let cell = 4.0_f64;
        let inv = 1.0 / cell;
        let cx = (ground_p[0] * inv).floor();
        let cy = (ground_p[1] * inv).floor();
        let cz = (ground_p[2] * inv).floor();
        let h = hash3(cx as i64 as i32, cy as i64 as i32, cz as i64 as i32, body_seed.wrapping_add(2111));
        let thresh = 0.82 - 0.08 * (1.0 - climate.habitability as f64);
        if h > thresh {
            let center = [(cx + 0.5) * cell, (cy + 0.5) * cell, (cz + 0.5) * cell];
            let off = v3_sub(ground_p, center);
            let h_off = v3_sub(off, v3_scale(radial_up, v3_dot(off, radial_up)));
            let r = (0.42 + (h - thresh) * 3.8).min(1.35) * w_b;
            let bd = (v3_len_sq(h_off) + (base_terrain_sdf - r * 0.35).powi(2)).sqrt() - r;
            d = d.min(bd);
        }
    }

    // Layer 12: Tree Trunks (16m cell, only on dry land with flora)
    let w_t = pixel_layer_weight(12.0, voxel_spacing);
    if w_t > 0.01 && climate.flora_density > 0.05 && base_terrain_sdf > -0.5 && base_terrain_sdf < 12.5 {
        let cell = 16.0_f64;
        let inv = 1.0 / cell;
        let cx = (ground_p[0] * inv).floor();
        let cy = (ground_p[1] * inv).floor();
        let cz = (ground_p[2] * inv).floor();
        let h = hash3(cx as i64 as i32, cy as i64 as i32, cz as i64 as i32, body_seed.wrapping_add(1777));
        let tree_thresh = 1.0 - 0.32 * (climate.flora_density as f64);
        if h > tree_thresh {
            let center = [(cx + 0.5) * cell, (cy + 0.5) * cell, (cz + 0.5) * cell];
            let off = v3_sub(ground_p, center);
            let h_off = v3_sub(off, v3_scale(radial_up, v3_dot(off, radial_up)));
            let r_horiz = v3_len(h_off);
            let trunk_r = 0.45 * w_t;
            let trunk_h = 5.0 * w_t;
            let dy = (base_terrain_sdf - trunk_h).max(0.0).max(-base_terrain_sdf);
            let trunk_d = ((r_horiz - trunk_r).max(0.0).powi(2) + dy * dy).sqrt()
                + (r_horiz - trunk_r).min(0.0).max(base_terrain_sdf - trunk_h);
            d = d.min(trunk_d);
        }
    }

    d
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyKind {
    Star = 0,
    Planet = 1,
    Moon = 2,
}

#[derive(Clone, Copy, Debug)]
pub struct SdfSample {
    pub distance: f64,
    pub body_kind: BodyKind,
    pub body_index: u32,
}

#[inline]
fn evaluate_body_sdf_cpu(
    rel: Vec3,
    radius: f64,
    max_h: f64,
    roughness: f64,
    climate: &BodyClimate,
    seed: u32,
    voxel_spacing: f64,
) -> f64 {
    let d_sphere = v3_len(rel) - radius;
    if d_sphere.abs() >= max_h * 1.35 + 16.0 || climate.archetype == BodyArchetype::GasGiant {
        return d_sphere;
    }
    let disp = evaluate_terrain_displacement(
        rel,
        radius,
        max_h,
        roughness,
        climate,
        seed,
        voxel_spacing,
    );
    let mut d = d_sphere - disp;
    let is_above_ocean = d_sphere > climate.ocean_level_m + 1.0;
    if is_above_ocean {
        d = evaluate_surface_props_sdf(rel, d, climate, seed, voxel_spacing);
    }
    // Union analytical liquid/frozen ocean sphere when body has an ocean
    if climate.wetness > 0.15 && climate.ocean_frac > 0.02 {
        let d_ocean = d_sphere - climate.ocean_level_m;
        d = d.min(d_ocean);
    }
    d
}

pub fn evaluate_solar_system_sdf(
    world_pos: Vec3,
    system: &SolarSystem,
    voxel_spacing: f64,
) -> SdfSample {
    let mut best_dist = f64::INFINITY;
    let mut best_kind = BodyKind::Star;
    let mut best_idx = 0u32;

    for (i, s) in system.stars.iter().enumerate() {
        let d = v3_len(v3_sub(world_pos, s.position)) - s.radius;
        if d < best_dist {
            best_dist = d;
            best_kind = BodyKind::Star;
            best_idx = i as u32;
        }
    }

    for (i, p) in system.planets.iter().enumerate() {
        let rel = v3_sub(world_pos, p.position);
        let d = evaluate_body_sdf_cpu(
            rel,
            p.radius,
            p.max_terrain_height,
            p.terrain_roughness as f64,
            &p.climate,
            p.seed,
            voxel_spacing,
        );
        if d < best_dist {
            best_dist = d;
            best_kind = BodyKind::Planet;
            best_idx = i as u32;
        }
    }

    for (i, m) in system.moons.iter().enumerate() {
        let rel = v3_sub(world_pos, m.position);
        let d = evaluate_body_sdf_cpu(
            rel,
            m.radius,
            m.max_terrain_height,
            m.terrain_roughness as f64,
            &m.climate,
            m.seed,
            voxel_spacing,
        );
        if d < best_dist {
            best_dist = d;
            best_kind = BodyKind::Moon;
            best_idx = i as u32;
        }
    }

    SdfSample {
        distance: best_dist,
        body_kind: best_kind,
        body_index: best_idx,
    }
}

/// 6-tap finite difference SDF gradient on CPU in f64 (Spec §6.2).
pub fn compute_sdf_gradient(
    world_pos: Vec3,
    system: &SolarSystem,
    step: f64,
    voxel_spacing: f64,
) -> Vec3 {
    let dx = evaluate_solar_system_sdf(
        [world_pos[0] + step, world_pos[1], world_pos[2]],
        system,
        voxel_spacing,
    )
    .distance
        - evaluate_solar_system_sdf(
            [world_pos[0] - step, world_pos[1], world_pos[2]],
            system,
            voxel_spacing,
        )
        .distance;
    let dy = evaluate_solar_system_sdf(
        [world_pos[0], world_pos[1] + step, world_pos[2]],
        system,
        voxel_spacing,
    )
    .distance
        - evaluate_solar_system_sdf(
            [world_pos[0], world_pos[1] - step, world_pos[2]],
            system,
            voxel_spacing,
        )
        .distance;
    let dz = evaluate_solar_system_sdf(
        [world_pos[0], world_pos[1], world_pos[2] + step],
        system,
        voxel_spacing,
    )
    .distance
        - evaluate_solar_system_sdf(
            [world_pos[0], world_pos[1], world_pos[2] - step],
            system,
            voxel_spacing,
        )
        .distance;
    v3_norm([dx, dy, dz])
}

/// Simple CPU f64 Point/Sphere vs. Procedural SDF collision resolution (Spec §6.2).
pub struct CollisionResult {
    pub position: Vec3,
    pub velocity: Vec3,
    pub collided: bool,
    pub normal: Vec3,
    pub surface_distance: f64,
}

pub fn resolve_player_collision(
    position: Vec3,
    velocity: Vec3,
    player_scale: f64,
    system: &SolarSystem,
    noclip: bool,
) -> CollisionResult {
    let voxel_spacing = (player_scale * 0.25).max(0.001);
    let sample = evaluate_solar_system_sdf(position, system, voxel_spacing);

    if noclip {
        return CollisionResult {
            position,
            velocity,
            collided: false,
            normal: [0.0, 1.0, 0.0],
            surface_distance: sample.distance,
        };
    }

    let r = 2.0 * player_scale;
    if sample.distance < r {
        let step = (0.1 * player_scale).max(0.0005);
        let mut cur_pos = position;
        let mut cur_vel = velocity;
        let mut cur_dist = sample.distance;
        let mut last_n = [0.0, 1.0, 0.0];
        for _ in 0..3 {
            if cur_dist >= r {
                break;
            }
            let n = compute_sdf_gradient(cur_pos, system, step, voxel_spacing);
            last_n = n;
            let push = r - cur_dist;
            cur_pos = v3_add(cur_pos, v3_scale(n, push));
            let vn = v3_dot(cur_vel, n);
            if vn < 0.0 {
                cur_vel = v3_sub(cur_vel, v3_scale(n, vn));
            }
            cur_dist = evaluate_solar_system_sdf(cur_pos, system, voxel_spacing).distance;
        }
        return CollisionResult {
            position: cur_pos,
            velocity: cur_vel,
            collided: true,
            normal: last_n,
            surface_distance: cur_dist,
        };
    }

    CollisionResult {
        position,
        velocity,
        collided: false,
        normal: [0.0, 1.0, 0.0],
        surface_distance: sample.distance,
    }
}

// --- Quick-Jump Spawn Presets (Spec §7.1) ---

#[derive(Clone, Copy, Debug)]
pub struct SpawnTransform {
    pub position: Vec3,
    pub orientation: Quat,
    pub player_scale: f64,
}

/// Finds a sunlit, dry-land (above ocean level when possible) surface point on any planet or moon.
pub fn find_sunlit_land_point_on_body(
    system: &SolarSystem,
    kind: BodyKind,
    body_idx: usize,
    voxel_spacing: f64,
) -> (Vec3, Vec3, Vec3) {
    let (b_pos, b_rad, b_max_h, b_rough, b_clim, b_seed) = match kind {
        BodyKind::Planet => {
            let p = &system.planets[body_idx.min(system.planets.len().saturating_sub(1))];
            (
                p.position,
                p.radius,
                p.max_terrain_height,
                p.terrain_roughness as f64,
                p.climate,
                p.seed,
            )
        }
        BodyKind::Moon => {
            let m = &system.moons[body_idx.min(system.moons.len().saturating_sub(1))];
            (
                m.position,
                m.radius,
                m.max_terrain_height,
                m.terrain_roughness as f64,
                m.climate,
                m.seed,
            )
        }
        BodyKind::Star => {
            let p = &system.planets[0];
            (
                p.position,
                p.radius,
                p.max_terrain_height,
                p.terrain_roughness as f64,
                p.climate,
                p.seed,
            )
        }
    };

    let star = &system.stars[0];
    let to_star = v3_norm(v3_sub(star.position, b_pos));
    let up_ref = if to_star[1].abs() > 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let tangent = v3_norm(v3_cross(to_star, up_ref));
    let bitangent = v3_norm(v3_cross(to_star, tangent));

    // Search strictly in the sunlit temperate belt (|cand.y| < 0.34) for wide, rolling, flat dry meadows!
    let mut chosen_up = v3_norm(v3_add(v3_scale(to_star, 0.80), v3_scale(tangent, 0.58)));
    let mut best_score = f64::NEG_INFINITY;
    for k in 0..64 {
        let lon = ((k % 16) as f64 / 15.0 - 0.5) * 1.35; // sunlit longitude band
        let lat_band = ((k / 16) as f64 - 1.5) * 0.14;   // temperate latitudes [-0.21..+0.21]
        let cand = v3_norm(v3_add(
            v3_add(
                v3_scale(to_star, lon.cos()),
                v3_scale(tangent, lon.sin()),
            ),
            v3_scale(bitangent, lat_band),
        ));
        let rel = v3_scale(cand, b_rad);
        let disp = evaluate_terrain_displacement(rel, b_rad, b_max_h, b_rough, &b_clim, b_seed, 1.0);
        let above = disp - b_clim.ocean_level_m;
        // Measure both local (±16 m) AND regional (±64 m) slope at fine resolution so we land on a wide rolling meadow!
        let t1 = v3_norm(v3_cross(cand, up_ref));
        let t2 = v3_norm(v3_cross(cand, t1));
        let d1 = evaluate_terrain_displacement(
            v3_scale(v3_norm(v3_add(rel, v3_scale(t1, 16.0))), b_rad),
            b_rad, b_max_h, b_rough, &b_clim, b_seed, 1.0,
        );
        let d2 = evaluate_terrain_displacement(
            v3_scale(v3_norm(v3_add(rel, v3_scale(t2, 16.0))), b_rad),
            b_rad, b_max_h, b_rough, &b_clim, b_seed, 1.0,
        );
        let d3 = evaluate_terrain_displacement(
            v3_scale(v3_norm(v3_add(rel, v3_scale(t1, 64.0))), b_rad),
            b_rad, b_max_h, b_rough, &b_clim, b_seed, 1.0,
        );
        let d4 = evaluate_terrain_displacement(
            v3_scale(v3_norm(v3_add(rel, v3_scale(t2, 64.0))), b_rad),
            b_rad, b_max_h, b_rough, &b_clim, b_seed, 1.0,
        );
        let slope_local = (((d1 - disp).abs().max((d2 - disp).abs())) / 16.0).min(2.0);
        let slope_wide = (((d3 - disp).abs().max((d4 - disp).abs())) / 64.0).min(2.0);
        let slope = slope_local.max(slope_wide * 1.15);
        let lat_penalty = cand[1].abs() * 1400.0;
        let slope_penalty = slope * 1200.0;
        let score = if above > b_max_h * 0.04 && above < b_max_h * 0.24 {
            2000.0 - (above - b_max_h * 0.11).abs() * 0.5 - lat_penalty - slope_penalty
        } else if above > 15.0 {
            400.0 + above.min(b_max_h * 0.35) - lat_penalty - slope_penalty
        } else {
            above - slope_penalty
        };
        if score > best_score {
            best_score = score;
            chosen_up = cand;
        }
    }

    let mut lo = b_rad - b_max_h * 1.1;
    let mut hi = b_rad + b_max_h * 1.25;
    for _ in 0..42 {
        let mid = 0.5 * (lo + hi);
        let rel = v3_scale(chosen_up, mid);
        let d = evaluate_body_sdf_cpu(rel, b_rad, b_max_h, b_rough, &b_clim, b_seed, voxel_spacing);
        if d > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let surface_pos = v3_add(b_pos, v3_scale(chosen_up, hi));
    (surface_pos, chosen_up, to_star)
}

pub fn planet_surface_spawn(system: &SolarSystem) -> SpawnTransform {
    let player_scale = 2.0;
    let (surface_pos, radial_up, sun_dir) =
        find_sunlit_land_point_on_body(system, BodyKind::Planet, 1, 0.5);
    let position = v3_add(surface_pos, v3_scale(radial_up, 26.0));
    let horiz_sun = v3_norm(v3_sub(sun_dir, v3_scale(radial_up, v3_dot(sun_dir, radial_up))));
    let look_dir = v3_norm(v3_add(v3_scale(horiz_sun, 0.998), v3_scale(radial_up, -0.05)));
    let orientation = quat_look_at(look_dir, radial_up);
    SpawnTransform {
        position,
        orientation,
        player_scale,
    }
}

pub fn solar_system_spawn(system: &SolarSystem) -> SpawnTransform {
    let planet = &system.planets[1.min(system.planets.len() - 1)];
    let star = &system.stars[0];
    let dir_from_star = v3_norm(v3_sub(planet.position, star.position));
    let side = [-dir_from_star[2], 0.0, dir_from_star[0]];
    let offset = v3_add(
        v3_add(
            v3_scale(dir_from_star, 1.35 * AU_METERS),
            v3_scale(side, 0.85 * AU_METERS),
        ),
        [0.0, 0.65 * AU_METERS, 0.0],
    );
    let position = v3_add(star.position, offset);
    let look_dir = v3_norm(v3_sub(star.position, position));
    let orientation = quat_look_at(look_dir, [0.0, 1.0, 0.0]);
    SpawnTransform {
        position,
        orientation,
        player_scale: 2.2e10,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_generation_and_infinite_streaming() {
        let a = SolarSystem::generate(DEFAULT_SEED);
        let b = SolarSystem::generate(DEFAULT_SEED);
        // 3x3x3 star neighborhood around home sector = 27 stars pre-generated for sub-pixel dots
        assert_eq!(a.stars.len(), 27);
        assert!(a.planets.len() >= 6);
        assert!(a.moons.len() >= 4);
        assert_eq!(a.planets[1].position, b.planets[1].position);
        assert_eq!(a.planets[1].radius, b.planets[1].radius);
        assert_eq!(a.planets[1].climate.archetype, BodyArchetype::Habitable);
        assert_eq!(a.moons[0].position, b.moons[0].position);

        // Flying to a distant sector deterministically streams a completely new star system
        let mut far = SolarSystem::generate(DEFAULT_SEED);
        far.stream_around([STAR_SECTOR_SIZE * 5.0, 0.0, -STAR_SECTOR_SIZE * 3.0], 0.001);
        assert_eq!(far.stars.len(), 27);
        assert_eq!(far.stars[0].sector, [5, 0, -3]);
        assert!(!far.planets.is_empty());
    }

    #[test]
    fn pixel_layer_activates_before_one_pixel() {
        // Object span = 100 m at 4K 90 deg -> pixel_size ~ 100 m at 192 km (1 px)
        // Must already be > 0 at 0.5 px (pixel_size = 200 m) and == 1.0 by 1.5 px (pixel_size = 66 m)
        assert!(pixel_layer_weight(100.0, 200.0) > 0.0);
        assert_eq!(pixel_layer_weight(100.0, 500.0), 0.0);
        assert_eq!(pixel_layer_weight(100.0, 60.0), 1.0);
    }

    #[test]
    fn collision_pushes_player_out_of_terrain() {
        let sys = SolarSystem::generate(DEFAULT_SEED);
        let spawn = planet_surface_spawn(&sys);
        let planet = &sys.planets[1];
        let radial_up = v3_norm(v3_sub(spawn.position, planet.position));
        let buried = v3_sub(spawn.position, v3_scale(radial_up, 40.0));
        let vel = v3_scale(radial_up, -10.0);
        let res = resolve_player_collision(buried, vel, 2.0, &sys, false);
        assert!(res.collided);
        let after = evaluate_solar_system_sdf(res.position, &sys, 0.5).distance;
        assert!(after >= 3.5, "Expected pushed out to ~4m, got {after}");
        let surf_n = compute_sdf_gradient(buried, &sys, 0.2, 0.5);
        assert!(v3_dot(res.velocity, surf_n) >= -1e-6);
    }

    #[test]
    fn noclip_disables_collision() {
        let sys = SolarSystem::generate(DEFAULT_SEED);
        let p = sys.planets[1].position;
        let res = resolve_player_collision(p, [1.0, 0.0, 0.0], 2.0, &sys, true);
        assert!(!res.collided);
        assert_eq!(res.position, p);
    }
}
