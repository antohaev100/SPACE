use serde::{Deserialize, Serialize};

pub const AU_METERS: f64 = 1.495_978_707e11;
pub const DEFAULT_SEED: u64 = 4_281_974;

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

// --- Decoupled Star / Planet / Moon Data Structures (Spec §3.1) ---

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BodyPalette {
    pub basin: Rgb,
    pub plain: Rgb,
    pub ridge: Rgb,
    pub peak: Rgb,
    pub far_tint: Rgb,
}

#[derive(Clone, Debug)]
pub struct StarBody {
    pub id: u32,
    pub name: &'static str,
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
    pub palette: BodyPalette,
}

#[derive(Clone, Debug)]
pub struct SolarSystem {
    pub seed: u64,
    pub stars: Vec<StarBody>,
    pub planets: Vec<PlanetBody>,
    pub moons: Vec<MoonBody>,
}

fn star_color_from_temp(temp_k: f64) -> Rgb {
    if temp_k < 4200.0 {
        [1.0, 0.72, 0.45]
    } else if temp_k < 5400.0 {
        [1.0, 0.86, 0.68]
    } else if temp_k < 6400.0 {
        [1.0, 0.96, 0.88]
    } else if temp_k < 8000.0 {
        [0.92, 0.96, 1.0]
    } else {
        [0.78, 0.88, 1.0]
    }
}

fn jitter_rgb(base: Rgb, rng: &mut SplitMix64, amount: f64) -> Rgb {
    [
        (base[0] as f64 + rng.range(-amount, amount)).clamp(0.03, 1.0) as f32,
        (base[1] as f64 + rng.range(-amount, amount)).clamp(0.03, 1.0) as f32,
        (base[2] as f64 + rng.range(-amount, amount)).clamp(0.03, 1.0) as f32,
    ]
}

struct PlanetArchetype {
    names: [&'static str; 4],
    palette: BodyPalette,
    albedo: f32,
    roughness: f32,
    height_ratio: f64,
}

const ARCHETYPES: [PlanetArchetype; 6] = [
    PlanetArchetype {
        names: ["Pyros", "Kaldor", "Ignis", "Vulcanis"],
        palette: BodyPalette {
            basin: [0.09, 0.08, 0.08],
            plain: [0.22, 0.17, 0.15],
            ridge: [0.46, 0.25, 0.16],
            peak: [0.82, 0.38, 0.14],
            far_tint: [0.48, 0.27, 0.19],
        },
        albedo: 0.22,
        roughness: 0.72,
        height_ratio: 0.0042,
    },
    PlanetArchetype {
        names: ["Aurelia", "Veridia", "Solara", "Caledon"],
        palette: BodyPalette {
            basin: [0.11, 0.24, 0.36],
            plain: [0.44, 0.37, 0.28],
            ridge: [0.58, 0.36, 0.24],
            peak: [0.85, 0.86, 0.88],
            far_tint: [0.46, 0.56, 0.64],
        },
        albedo: 0.36,
        roughness: 0.64,
        height_ratio: 0.0038,
    },
    PlanetArchetype {
        names: ["Rubicon", "Ochre", "Tharsis", "Sirocco"],
        palette: BodyPalette {
            basin: [0.32, 0.17, 0.12],
            plain: [0.64, 0.34, 0.21],
            ridge: [0.76, 0.48, 0.31],
            peak: [0.89, 0.76, 0.64],
            far_tint: [0.68, 0.39, 0.25],
        },
        albedo: 0.29,
        roughness: 0.58,
        height_ratio: 0.0048,
    },
    PlanetArchetype {
        names: ["Kronos", "Helion", "Aether", "Hyperion"],
        palette: BodyPalette {
            basin: [0.34, 0.27, 0.22],
            plain: [0.66, 0.55, 0.42],
            ridge: [0.79, 0.67, 0.52],
            peak: [0.92, 0.86, 0.76],
            far_tint: [0.74, 0.62, 0.48],
        },
        albedo: 0.52,
        roughness: 0.32,
        height_ratio: 0.0014,
    },
    PlanetArchetype {
        names: ["Borealis", "Glacies", "Nyx", "Vesper"],
        palette: BodyPalette {
            basin: [0.16, 0.28, 0.38],
            plain: [0.48, 0.63, 0.74],
            ridge: [0.72, 0.82, 0.89],
            peak: [0.92, 0.96, 0.99],
            far_tint: [0.58, 0.74, 0.86],
        },
        albedo: 0.58,
        roughness: 0.55,
        height_ratio: 0.0032,
    },
    PlanetArchetype {
        names: ["Thule", "Ultima", "Orpheus", "Erebus"],
        palette: BodyPalette {
            basin: [0.18, 0.19, 0.23],
            plain: [0.38, 0.37, 0.41],
            ridge: [0.56, 0.54, 0.58],
            peak: [0.82, 0.84, 0.88],
            far_tint: [0.48, 0.49, 0.54],
        },
        albedo: 0.44,
        roughness: 0.68,
        height_ratio: 0.0052,
    },
];

const MOON_NAMES: [&str; 6] = ["Selene", "Phobos", "Lyra", "Io-Minor", "Calypso", "Tethys"];

impl SolarSystem {
    pub fn generate(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);

        let star_temp = rng.range(5100.0, 6800.0);
        let star_radius = rng.range(6.4e8, 8.2e8);
        let star = StarBody {
            id: 0,
            name: "Sol",
            position: [0.0, 0.0, 0.0],
            radius: star_radius,
            luminosity: rng.range(0.95, 1.45) as f32,
            temperature_k: star_temp as f32,
            color: star_color_from_temp(star_temp),
        };

        let orbital_au = [0.50, 1.05, 1.78, 5.1, 11.4, 24.8];
        let radius_km: [(f64, f64); 6] = [
            (2400.0, 3600.0),
            (5800.0, 6900.0),
            (3800.0, 5200.0),
            (28000.0, 46000.0),
            (14000.0, 22000.0),
            (2100.0, 3200.0),
        ];

        let mut planets = Vec::with_capacity(6);
        let mut moons = Vec::with_capacity(4);
        let mut moon_id: u32 = 0;

        for i in 0..6 {
            let spec = &ARCHETYPES[i];
            let orbit_dist = orbital_au[i] * rng.range(0.92, 1.08) * AU_METERS;
            let angle = (i as f64) * 1.12 + rng.range(-0.28, 0.28);
            let inc = rng.range(-0.045, 0.045);
            let radius = rng.range(radius_km[i].0, radius_km[i].1) * 1000.0;
            let local_offset = [
                angle.cos() * orbit_dist,
                inc.sin() * orbit_dist,
                angle.sin() * orbit_dist,
            ];
            let position = v3_add(star.position, local_offset);
            let name = spec.names[(rng.next_u32() as usize) % spec.names.len()];

            let planet = PlanetBody {
                id: i as u32,
                name,
                parent_star_id: 0,
                local_offset,
                position,
                radius,
                albedo: spec.albedo,
                seed: (rng.next_u32() % 90_000) + 1_000,
                max_terrain_height: radius * spec.height_ratio,
                terrain_roughness: (spec.roughness as f64 + rng.range(-0.08, 0.08)).clamp(0.15, 0.95)
                    as f32,
                palette: BodyPalette {
                    basin: jitter_rgb(spec.palette.basin, &mut rng, 0.04),
                    plain: jitter_rgb(spec.palette.plain, &mut rng, 0.05),
                    ridge: jitter_rgb(spec.palette.ridge, &mut rng, 0.05),
                    peak: jitter_rgb(spec.palette.peak, &mut rng, 0.03),
                    far_tint: jitter_rgb(spec.palette.far_tint, &mut rng, 0.05),
                },
            };
            planets.push(planet);

            let moon_count = match i {
                1 => 1,
                3 => 2,
                4 => 1,
                _ => 0,
            };
            for m in 0..moon_count {
                let m_radius = if i == 1 {
                    rng.range(1300.0, 1750.0) * 1000.0
                } else {
                    rng.range(900.0, 2200.0) * 1000.0
                };
                let m_orbit = radius * if i == 1 { 6.5 } else { 3.4 + m as f64 * 2.2 };
                let m_angle = if i == 1 {
                    angle + std::f64::consts::PI + 0.52
                } else {
                    rng.range(0.0, std::f64::consts::TAU)
                };
                let m_elev = if i == 1 { 0.24 } else { rng.range(-0.18, 0.18) };
                let m_offset = [
                    m_angle.cos() * m_elev.cos() * m_orbit,
                    m_elev.sin() * m_orbit,
                    m_angle.sin() * m_elev.cos() * m_orbit,
                ];
                let moon = MoonBody {
                    id: moon_id,
                    name: MOON_NAMES[(moon_id as usize) % MOON_NAMES.len()],
                    parent_planet_id: i as u32,
                    local_offset: m_offset,
                    position: v3_add(position, m_offset),
                    radius: m_radius,
                    albedo: 0.34,
                    seed: (rng.next_u32() % 90_000) + 10_000,
                    max_terrain_height: m_radius * 0.006,
                    terrain_roughness: 0.78,
                    palette: BodyPalette {
                        basin: [0.19, 0.20, 0.22],
                        plain: [0.39, 0.40, 0.42],
                        ridge: [0.58, 0.58, 0.60],
                        peak: [0.78, 0.79, 0.81],
                        far_tint: [0.55, 0.56, 0.59],
                    },
                };
                moons.push(moon);
                moon_id += 1;
            }
        }

        Self {
            seed,
            stars: vec![star],
            planets,
            moons,
        }
    }
}

// --- Unified Multi-Scale Procedural SDF (Matches src/shaders/sdf.wgsl) ---

#[inline]
pub fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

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
    // C2 smooth ridge crest eliminates C0 knife-edge planar creases across large octaves
    (0.515 - (n * n + 0.006).sqrt()) * 1.75
}

#[inline]
fn evaluate_macro_only_f64(
    local_pos: Vec3,
    radius: f64,
    max_terrain_height: f64,
    body_seed: u32,
) -> f64 {
    let mut total = 0.0;
    let mut wl = (radius * 0.42).max(16384.0);
    let mut amp = max_terrain_height * 0.55;
    for oct in 0..4u32 {
        let inv_wl = 1.0 / wl;
        let n = value_noise_3d(
            local_pos[0] * inv_wl,
            local_pos[1] * inv_wl,
            local_pos[2] * inv_wl,
            body_seed.wrapping_add(oct.wrapping_mul(97)),
        );
        total += smooth_ridge(n) * amp;
        wl *= 0.40;
        amp *= 0.53;
    }
    total
}

/// Evaluates the unclamped 4-octave macro terrain displacement (wl >= 171km) and its f64 gradient
/// at camera-local coordinates once per frame so close-range GPU raymarching skips macro noise completely.
pub fn evaluate_macro_terrain_and_grad(
    local_pos: Vec3,
    radius: f64,
    max_terrain_height: f64,
    body_seed: u32,
) -> (f64, [f32; 3]) {
    if max_terrain_height <= 0.0 {
        return (0.0, [0.0; 3]);
    }
    let val = evaluate_macro_only_f64(local_pos, radius, max_terrain_height, body_seed);
    let h = 0.25;
    let inv_2h = 0.5 / h;
    let gx = (evaluate_macro_only_f64(
        [local_pos[0] + h, local_pos[1], local_pos[2]],
        radius,
        max_terrain_height,
        body_seed,
    ) - evaluate_macro_only_f64(
        [local_pos[0] - h, local_pos[1], local_pos[2]],
        radius,
        max_terrain_height,
        body_seed,
    )) * inv_2h;
    let gy = (evaluate_macro_only_f64(
        [local_pos[0], local_pos[1] + h, local_pos[2]],
        radius,
        max_terrain_height,
        body_seed,
    ) - evaluate_macro_only_f64(
        [local_pos[0], local_pos[1] - h, local_pos[2]],
        radius,
        max_terrain_height,
        body_seed,
    )) * inv_2h;
    let gz = (evaluate_macro_only_f64(
        [local_pos[0], local_pos[1], local_pos[2] + h],
        radius,
        max_terrain_height,
        body_seed,
    ) - evaluate_macro_only_f64(
        [local_pos[0], local_pos[1], local_pos[2] - h],
        radius,
        max_terrain_height,
        body_seed,
    )) * inv_2h;
    (val, [gx as f32, gy as f32, gz as f32])
}

/// Early-stop octave-clamped multi-scale terrain displacement in meters (Spec §3.2).
/// Wavelengths are exact powers of 2 so fine octaves align cleanly with the 256m CPU cell split.
pub fn evaluate_terrain_displacement(
    local_pos: Vec3,
    radius: f64,
    max_terrain_height: f64,
    roughness: f64,
    body_seed: u32,
    voxel_spacing: f64,
) -> f64 {
    if max_terrain_height <= 0.0 {
        return 0.0;
    }

    let min_wavelength = (2.8 * voxel_spacing).max(0.002);
    let fade_upper = min_wavelength * 2.0;

    let mut total: f64 = 0.0;
    let rough_boost = 0.75 + roughness * 0.55;

    // 4 planetary-scale macro octaves (matches src/shaders/sdf.wgsl)
    let mut wl = (radius * 0.42).max(16384.0);
    let mut amp = max_terrain_height * 0.55;
    for oct in 0..4u32 {
        if wl < min_wavelength {
            return total.clamp(-max_terrain_height, max_terrain_height);
        }
        let fade = smoothstep(min_wavelength, fade_upper, wl);
        let inv_wl = 1.0 / wl;
        let n = value_noise_3d(
            local_pos[0] * inv_wl,
            local_pos[1] * inv_wl,
            local_pos[2] * inv_wl,
            body_seed.wrapping_add(oct.wrapping_mul(97)),
        );
        total += smooth_ridge(n) * amp * fade;
        wl *= 0.40;
        amp *= 0.53;
    }

    // 11 exact power-of-two fine octaves (4096m down to 4mm grit)
    wl = 4096.0;
    amp = max_terrain_height * 0.032 * rough_boost;
    for f_oct in 0..11u32 {
        if wl < min_wavelength {
            break; // Early-stop octave clamping
        }
        let fade = smoothstep(min_wavelength, fade_upper, wl);
        let inv_wl = 1.0 / wl;
        let n = value_noise_3d(
            local_pos[0] * inv_wl,
            local_pos[1] * inv_wl,
            local_pos[2] * inv_wl,
            body_seed.wrapping_add((f_oct + 4).wrapping_mul(97)),
        );
        let shaped = if f_oct < 2 {
            smooth_ridge(n)
        } else {
            n
        };
        total += shaped * amp * fade;
        wl *= 0.25;
        amp *= 0.26;
    }

    total.clamp(-max_terrain_height, max_terrain_height)
}

/// Optional deterministic cell-based scattered props hook gated by voxel spacing s(L) (Spec §3.2).
pub fn evaluate_surface_props_sdf(
    local_pos: Vec3,
    base_terrain_sdf: f64,
    body_seed: u32,
    voxel_spacing: f64,
) -> f64 {
    if voxel_spacing > 0.8 || base_terrain_sdf.abs() > 2.5 {
        return base_terrain_sdf;
    }

    let vs_fade = 1.0 - smoothstep(0.45, 0.80, voxel_spacing);
    let mut d = base_terrain_sdf;
    let scales = [4.0_f64, 0.5_f64, 0.0625_f64]; // exact divisors of 256m cell split

    for (i, &cell) in scales.iter().enumerate() {
        if cell < 3.0 * voxel_spacing {
            break;
        }
        let fade = smoothstep(3.0 * voxel_spacing, 6.0 * voxel_spacing, cell) * vs_fade;
        let inv_cell = 1.0 / cell;
        let cx_f = (local_pos[0] * inv_cell).floor();
        let cy_f = (local_pos[1] * inv_cell).floor();
        let cz_f = (local_pos[2] * inv_cell).floor();
        let h = hash3(
            cx_f as i64 as i32,
            cy_f as i64 as i32,
            cz_f as i64 as i32,
            body_seed.wrapping_add(911 * (i as u32 + 1)),
        );
        let band = (base_terrain_sdf * 1.15).max(-base_terrain_sdf * 0.70);
        if h > 0.84 && band < cell * 0.30 {
            let surf_fade = 1.0 - smoothstep(cell * 0.05, cell * 0.30, band);
            let w = fade * surf_fade;
            let fx = (local_pos[0] * inv_cell - cx_f - 0.5) * cell;
            let fy = (local_pos[1] * inv_cell - cy_f - 0.5) * cell;
            let fz = (local_pos[2] * inv_cell - cz_f - 0.5) * cell;
            let rock_r = cell * (0.14 + (h - 0.84) * 0.55) * w;
            let rock_d = (fx * fx + fy * fy + fz * fz).sqrt() - rock_r;
            let k = rock_r * 0.35 + 1e-5;
            let t = (0.5 + 0.5 * (d - rock_d) / k).clamp(0.0, 1.0);
            let smin_d = d * (1.0 - t) + rock_d * t - k * t * (1.0 - t);
            d = d * (1.0 - w) + smin_d * w;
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
        let d_sphere = v3_len(rel) - p.radius;
        let mut d = d_sphere;
        if d_sphere.abs() < p.max_terrain_height * 1.35 {
            let disp = evaluate_terrain_displacement(
                rel,
                p.radius,
                p.max_terrain_height,
                p.terrain_roughness as f64,
                p.seed,
                voxel_spacing,
            );
            d = d_sphere - disp;
            d = evaluate_surface_props_sdf(rel, d, p.seed, voxel_spacing);
        }
        if d < best_dist {
            best_dist = d;
            best_kind = BodyKind::Planet;
            best_idx = i as u32;
        }
    }

    for (i, m) in system.moons.iter().enumerate() {
        let rel = v3_sub(world_pos, m.position);
        let d_sphere = v3_len(rel) - m.radius;
        let mut d = d_sphere;
        if d_sphere.abs() < m.max_terrain_height * 1.35 {
            let disp = evaluate_terrain_displacement(
                rel,
                m.radius,
                m.max_terrain_height,
                m.terrain_roughness as f64,
                m.seed,
                voxel_spacing,
            );
            d = d_sphere - disp;
            d = evaluate_surface_props_sdf(rel, d, m.seed, voxel_spacing);
        }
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

fn find_sunlit_surface_point(
    system: &SolarSystem,
    planet_idx: usize,
    voxel_spacing: f64,
) -> (Vec3, Vec3, Vec3) {
    let planet = &system.planets[planet_idx.min(system.planets.len() - 1)];
    let star = &system.stars[0];
    let to_star = v3_norm(v3_sub(star.position, planet.position));
    let up_ref = if to_star[1].abs() > 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let tangent = v3_norm(v3_cross(to_star, up_ref));
    let radial_up = v3_norm(v3_add(v3_scale(to_star, 0.56), v3_scale(tangent, 0.83)));

    let mut lo = planet.radius - planet.max_terrain_height * 1.1;
    let mut hi = planet.radius + planet.max_terrain_height * 1.25;
    for _ in 0..38 {
        let mid = 0.5 * (lo + hi);
        let p = v3_add(planet.position, v3_scale(radial_up, mid));
        let d = evaluate_solar_system_sdf(p, system, voxel_spacing).distance;
        if d > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let surface_pos = v3_add(planet.position, v3_scale(radial_up, hi));
    (surface_pos, radial_up, to_star)
}

pub fn planet_surface_spawn(system: &SolarSystem) -> SpawnTransform {
    let player_scale = 2.0;
    let (surface_pos, radial_up, sun_dir) = find_sunlit_surface_point(system, 1, 0.5);
    let position = v3_add(surface_pos, v3_scale(radial_up, 32.0));
    let horiz_sun = v3_norm(v3_sub(sun_dir, v3_scale(radial_up, v3_dot(sun_dir, radial_up))));
    let look_dir = v3_norm(v3_add(v3_scale(horiz_sun, 0.96), v3_scale(radial_up, -0.14)));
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
    fn deterministic_generation() {
        let a = SolarSystem::generate(DEFAULT_SEED);
        let b = SolarSystem::generate(DEFAULT_SEED);
        assert_eq!(a.stars.len(), 1);
        assert_eq!(a.planets.len(), 6);
        assert!(!a.moons.is_empty());
        assert_eq!(a.planets[1].position, b.planets[1].position);
        assert_eq!(a.planets[1].radius, b.planets[1].radius);
        assert_eq!(a.moons[0].position, b.moons[0].position);
    }

    #[test]
    fn collision_pushes_player_out_of_terrain() {
        let sys = SolarSystem::generate(DEFAULT_SEED);
        let spawn = planet_surface_spawn(&sys);
        let planet = &sys.planets[1];
        let radial_up = v3_norm(v3_sub(spawn.position, planet.position));
        // Place camera slightly inside the planet surface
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
