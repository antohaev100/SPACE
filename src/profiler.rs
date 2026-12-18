//! Feature-gated per-stage CPU/GPU profiler and deterministic 6-scenario performance demo suite.
//! Compiled ONLY under `#[cfg(feature = "debug_vis")]` — completely stripped from production builds.

use serde::{Deserialize, Serialize};

use crate::clipmap::ClipmapManager;
use crate::solar_system::{
    SolarSystem, evaluate_solar_system_sdf, planet_surface_spawn, quat_basis, quat_look_at,
    solar_system_spawn, v3_add, v3_dot, v3_norm, v3_scale, v3_sub,
};
use crate::state::{EngineState, InputState, NavFrame, detect_nav_frame};

pub const PERF_HISTORY_LEN: usize = 120;

#[cfg(target_arch = "wasm32")]
#[inline]
pub fn now_ms() -> f64 {
    web_sys::window()
        .and_then(|w| w.performance())
        .map(|p| p.now())
        .unwrap_or(0.0)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub fn now_ms() -> f64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct ClipmapTimings {
    pub classify_ms: f32,
    pub scroll_ms: f32,
    pub scan_ms: f32,
    pub bitmask_ms: f32,
}

impl ClipmapTimings {
    #[inline]
    pub fn total_ms(&self) -> f32 {
        self.classify_ms + self.scroll_ms + self.scan_ms + self.bitmask_ms
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct GpuPassTimings {
    pub supported: bool,
    pub update_pointers_ms: f32,
    pub bake_bricks_ms: f32,
    pub raymarch_ms: f32,
    pub subpixel_ms: f32,
    pub bloom_h_ms: f32,
    pub bloom_v_ms: f32,
    pub composite_ms: f32,
}

impl GpuPassTimings {
    #[inline]
    pub fn total_ms(&self) -> f32 {
        self.update_pointers_ms
            + self.bake_bricks_ms
            + self.raymarch_ms
            + self.subpixel_ms
            + self.bloom_h_ms
            + self.bloom_v_ms
            + self.composite_ms
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct FrameTimings {
    pub frame_dt_ms: f32,
    pub cpu_resize_ms: f32,
    pub cpu_physics_ms: f32,
    pub cpu_clipmap: ClipmapTimings,
    pub cpu_pack_upload_ms: f32,
    pub cpu_encode_submit_ms: f32,
    pub cpu_hud_ms: f32,
    pub gpu: GpuPassTimings,
    pub bricks_baked: u32,
    pub bricks_freed: u32,
    pub pointer_updates: u32,
}

impl FrameTimings {
    #[inline]
    pub fn cpu_total_ms(&self) -> f32 {
        self.cpu_resize_ms
            + self.cpu_physics_ms
            + self.cpu_clipmap.total_ms()
            + self.cpu_pack_upload_ms
            + self.cpu_encode_submit_ms
            + self.cpu_hud_ms
    }
}

/// Rolling frame profiler keeping both raw history (for stacked graph) and EMA-smoothed live metrics.
pub struct FrameProfiler {
    pub history: [FrameTimings; PERF_HISTORY_LEN],
    pub head: usize,
    pub count: usize,
    pub smooth: FrameTimings,
    pub last_gpu: GpuPassTimings,
}

impl FrameProfiler {
    pub fn new() -> Self {
        Self {
            history: [FrameTimings::default(); PERF_HISTORY_LEN],
            head: 0,
            count: 0,
            smooth: FrameTimings::default(),
            last_gpu: GpuPassTimings::default(),
        }
    }

    pub fn update_gpu_sample(&mut self, gpu: GpuPassTimings) {
        self.last_gpu = gpu;
    }

    pub fn push_frame(&mut self, mut sample: FrameTimings) {
        sample.gpu = self.last_gpu;
        self.history[self.head] = sample;
        self.head = (self.head + 1) % PERF_HISTORY_LEN;
        self.count = (self.count + 1).min(PERF_HISTORY_LEN);

        let a = if self.count <= 2 { 1.0 } else { 0.14 };
        let ema = |cur: f32, next: f32| cur + (next - cur) * a;

        self.smooth.frame_dt_ms = ema(self.smooth.frame_dt_ms, sample.frame_dt_ms);
        self.smooth.cpu_resize_ms = ema(self.smooth.cpu_resize_ms, sample.cpu_resize_ms);
        self.smooth.cpu_physics_ms = ema(self.smooth.cpu_physics_ms, sample.cpu_physics_ms);
        self.smooth.cpu_clipmap.classify_ms = ema(
            self.smooth.cpu_clipmap.classify_ms,
            sample.cpu_clipmap.classify_ms,
        );
        self.smooth.cpu_clipmap.scroll_ms = ema(
            self.smooth.cpu_clipmap.scroll_ms,
            sample.cpu_clipmap.scroll_ms,
        );
        self.smooth.cpu_clipmap.scan_ms = ema(
            self.smooth.cpu_clipmap.scan_ms,
            sample.cpu_clipmap.scan_ms,
        );
        self.smooth.cpu_clipmap.bitmask_ms = ema(
            self.smooth.cpu_clipmap.bitmask_ms,
            sample.cpu_clipmap.bitmask_ms,
        );
        self.smooth.cpu_pack_upload_ms =
            ema(self.smooth.cpu_pack_upload_ms, sample.cpu_pack_upload_ms);
        self.smooth.cpu_encode_submit_ms =
            ema(self.smooth.cpu_encode_submit_ms, sample.cpu_encode_submit_ms);
        self.smooth.cpu_hud_ms = ema(self.smooth.cpu_hud_ms, sample.cpu_hud_ms);

        self.smooth.gpu.supported = sample.gpu.supported;
        self.smooth.gpu.update_pointers_ms = ema(
            self.smooth.gpu.update_pointers_ms,
            sample.gpu.update_pointers_ms,
        );
        self.smooth.gpu.bake_bricks_ms =
            ema(self.smooth.gpu.bake_bricks_ms, sample.gpu.bake_bricks_ms);
        self.smooth.gpu.raymarch_ms = ema(self.smooth.gpu.raymarch_ms, sample.gpu.raymarch_ms);
        self.smooth.gpu.subpixel_ms = ema(self.smooth.gpu.subpixel_ms, sample.gpu.subpixel_ms);
        self.smooth.gpu.bloom_h_ms = ema(self.smooth.gpu.bloom_h_ms, sample.gpu.bloom_h_ms);
        self.smooth.gpu.bloom_v_ms = ema(self.smooth.gpu.bloom_v_ms, sample.gpu.bloom_v_ms);
        self.smooth.gpu.composite_ms = ema(self.smooth.gpu.composite_ms, sample.gpu.composite_ms);
    }
}

impl Default for FrameProfiler {
    fn default() -> Self {
        Self::new()
    }
}

// --- Deterministic 9-Scenario Look, Flight & Descent Suite (Test_spec.md §3) ---

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum DemoScenarioId {
    SpaceLook,
    PlanetLookAnt,
    PlanetLookSurface,
    PlanetLookHigh,
    PlanetLookOrbit,
    PlanetFlyLowSlow,
    PlanetFlyLowFast,
    PlanetFlyHighFast,
    SpaceToAntDescent,
}

pub const ALL_SCENARIOS: [DemoScenarioId; 9] = [
    DemoScenarioId::SpaceLook,
    DemoScenarioId::PlanetLookAnt,
    DemoScenarioId::PlanetLookSurface,
    DemoScenarioId::PlanetLookHigh,
    DemoScenarioId::PlanetLookOrbit,
    DemoScenarioId::PlanetFlyLowSlow,
    DemoScenarioId::PlanetFlyLowFast,
    DemoScenarioId::PlanetFlyHighFast,
    DemoScenarioId::SpaceToAntDescent,
];

impl DemoScenarioId {
    pub fn slug(self) -> &'static str {
        match self {
            Self::SpaceLook => "01_space_look",
            Self::PlanetLookAnt => "02_planet_look_ant",
            Self::PlanetLookSurface => "03_planet_look_surface",
            Self::PlanetLookHigh => "04_planet_look_high",
            Self::PlanetLookOrbit => "05_planet_look_orbit",
            Self::PlanetFlyLowSlow => "06_planet_fly_low_slow",
            Self::PlanetFlyLowFast => "07_planet_fly_low_fast",
            Self::PlanetFlyHighFast => "08_planet_fly_high_fast",
            Self::SpaceToAntDescent => "09_space_to_ant_descent",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::SpaceLook => "1. Space: Look Around",
            Self::PlanetLookAnt => "2. Planet Look: Ant (+5cm)",
            Self::PlanetLookSurface => "3. Planet Look: Surface (+32m)",
            Self::PlanetLookHigh => "4. Planet Look: High (0.03 R)",
            Self::PlanetLookOrbit => "5. Planet Look: Orbit (0.35 R)",
            Self::PlanetFlyLowSlow => "6. Planet Fly: Low & Slow (4x)",
            Self::PlanetFlyLowFast => "7. Planet Fly: Low & Fast (32x)",
            Self::PlanetFlyHighFast => "8. Planet Fly: High & Fast (256x)",
            Self::SpaceToAntDescent => "9. Descent: Space to Ant (4mm)",
        }
    }

    pub fn warmup_frames(self) -> u32 {
        match self {
            Self::SpaceLook => 10,
            Self::PlanetLookAnt => 25,
            Self::PlanetLookSurface => 45,
            Self::PlanetLookHigh => 25,
            Self::PlanetLookOrbit => 15,
            Self::PlanetFlyLowSlow => 25,
            Self::PlanetFlyLowFast => 20,
            Self::PlanetFlyHighFast => 20,
            Self::SpaceToAntDescent => 4,
        }
    }

    pub fn measure_frames(self) -> u32 {
        match self {
            Self::SpaceLook => 45,
            Self::PlanetLookAnt => 40,
            Self::PlanetLookSurface => 45,
            Self::PlanetLookHigh => 40,
            Self::PlanetLookOrbit => 40,
            Self::PlanetFlyLowSlow => 45,
            Self::PlanetFlyLowFast => 45,
            Self::PlanetFlyHighFast => 45,
            Self::SpaceToAntDescent => 76,
        }
    }

    pub fn total_frames(self) -> u32 {
        self.warmup_frames() + self.measure_frames()
    }

    /// Returns 8–12 evenly spaced visual keyframe ticks inside the measured window.
    pub fn visual_keyframe_ticks(self) -> Vec<u32> {
        let warm = self.warmup_frames();
        let meas = self.measure_frames().max(1);
        let count = match self {
            Self::SpaceToAntDescent => 12u32.min(meas),
            _ => 8u32.min(meas),
        };
        (0..count)
            .map(|i| {
                if count <= 1 {
                    warm
                } else {
                    warm + (i * (meas - 1)) / (count - 1)
                }
            })
            .collect()
    }

    /// Returns up to N frozen moment ticks for Pass 3 (Debug Matrix).
    pub fn debug_moment_ticks(self, moments: u32) -> Vec<u32> {
        let warm = self.warmup_frames();
        let meas = self.measure_frames().max(1);
        let m = moments.clamp(1, meas);
        (0..m)
            .map(|i| {
                if m == 1 {
                    warm + meas / 2
                } else {
                    warm + (i * (meas - 1)) / (m - 1)
                }
            })
            .collect()
    }

    /// Configures initial camera pose, scale, speed, and clipmap state for this scenario.
    pub fn setup(
        self,
        state: &mut EngineState,
        system: &SolarSystem,
        clipmap: &mut ClipmapManager,
    ) {
        state.noclip = false;
        state.set_fov_deg(75.0);
        match self {
            Self::SpaceLook => {
                let spawn = solar_system_spawn(system);
                state.position = spawn.position;
                state.orientation = spawn.orientation;
                state.velocity = [0.0, 0.0, 0.0];
                state.player_scale = spawn.player_scale;
                state.speed_multiplier = 1.0;
                state.hold_duration = 0.0;
                state.nav_frame = NavFrame::Space;
                state.planet_aligned = false;
                state.last_horiz_fwd = quat_basis(spawn.orientation).forward;
            }
            Self::PlanetLookAnt => {
                setup_ant_scale_pose(system, state);
            }
            Self::PlanetLookSurface => {
                state.jump_to_planet_surface(system);
            }
            Self::PlanetLookHigh => {
                setup_planet_altitude_pose(system, state, 0.03, 1000.0, 1.0, -0.42);
            }
            Self::PlanetLookOrbit => {
                setup_planet_altitude_pose(system, state, 0.35, 100_000.0, 1.0, -0.78);
            }
            Self::PlanetFlyLowSlow => {
                state.jump_to_planet_surface(system);
                state.speed_multiplier = 4.0;
            }
            Self::PlanetFlyLowFast => {
                setup_planet_height_m_pose(system, state, 80.0, 2.0, 32.0, -0.10);
            }
            Self::PlanetFlyHighFast => {
                setup_planet_altitude_pose(system, state, 0.02, 200.0, 256.0, -0.32);
            }
            Self::SpaceToAntDescent => {
                apply_space_to_ant_descent_pose(system, state, 0, self.total_frames());
            }
        }
        clipmap.reset_all();
    }

    /// Generates deterministic camera/flight input for a given tick index in this scenario.
    pub fn drive_input(self, tick: u32, input: &mut InputState) {
        input.clear_keys();
        let warm = self.warmup_frames();
        match self {
            Self::SpaceLook => {
                // Full 360 deg yaw sweep + gentle pitch wave across stars/planets/moons
                if tick >= warm {
                    let t = (tick - warm) as f64;
                    input.look_dx = std::f64::consts::TAU / (self.measure_frames().max(1) as f64);
                    input.look_dy = (t * 0.22).sin() * 0.014;
                }
            }
            Self::PlanetLookAnt => {
                if tick >= warm {
                    let t = (tick - warm) as f64;
                    input.look_dx = 0.035;
                    input.look_dy = (t * 0.18).sin() * 0.008;
                }
            }
            Self::PlanetLookSurface => {
                if tick >= warm {
                    let t = (tick - warm) as f64;
                    input.look_dx = 0.045;
                    input.look_dy = (t * 0.16).cos() * 0.010;
                }
            }
            Self::PlanetLookHigh => {
                if tick >= warm {
                    let t = (tick - warm) as f64;
                    input.look_dx = 0.040;
                    input.look_dy = (t * 0.15).sin() * 0.008;
                }
            }
            Self::PlanetLookOrbit => {
                if tick >= warm {
                    let t = (tick - warm) as f64;
                    input.look_dx = 0.030;
                    input.look_dy = (t * 0.20).sin() * 0.010;
                }
            }
            Self::PlanetFlyLowSlow | Self::PlanetFlyLowFast | Self::PlanetFlyHighFast => {
                input.forward = true;
            }
            Self::SpaceToAntDescent => {}
        }
    }

    /// Advances simulation for a single tick (uses scripted log-altitude trajectory for SpaceToAntDescent).
    pub fn step_scenario(
        self,
        tick: u32,
        dt: f64,
        state: &mut EngineState,
        input: &mut InputState,
        system: &SolarSystem,
    ) {
        if self == Self::SpaceToAntDescent {
            input.clear_keys();
            apply_space_to_ant_descent_pose(system, state, tick, self.total_frames());
        } else {
            self.drive_input(tick, input);
            state.step(input, dt, system);
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetricSummary {
    pub avg_ms: f32,
    pub p50_ms: f32,
    pub p95_ms: f32,
    pub p99_ms: f32,
    pub max_ms: f32,
}

fn summarize(values: &[f32]) -> MetricSummary {
    if values.is_empty() {
        return MetricSummary {
            avg_ms: 0.0,
            p50_ms: 0.0,
            p95_ms: 0.0,
            p99_ms: 0.0,
            max_ms: 0.0,
        };
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let sum: f32 = sorted.iter().sum();
    let p50 = sorted[(n - 1) * 50 / 100];
    let p95 = sorted[(n - 1) * 95 / 100];
    let p99 = sorted[(n - 1) * 99 / 100];
    MetricSummary {
        avg_ms: sum / (n as f32),
        p50_ms: p50,
        p95_ms: p95,
        p99_ms: p99,
        max_ms: sorted[n - 1],
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScenarioReport {
    pub id: String,
    pub label: String,
    pub frames_measured: u32,
    pub canvas_width: u32,
    pub canvas_height: u32,
    pub resolution_scale: f32,
    pub fov_deg: f32,
    pub pixel_angle_arcsec: f32,
    pub avg_fps: f32,
    pub frame_dt: MetricSummary,
    pub cpu_total: MetricSummary,
    pub cpu_resize_avg_ms: f32,
    pub cpu_physics_avg_ms: f32,
    pub cpu_clipmap_classify_avg_ms: f32,
    pub cpu_clipmap_scroll_avg_ms: f32,
    pub cpu_clipmap_scan_avg_ms: f32,
    pub cpu_clipmap_bitmask_avg_ms: f32,
    pub cpu_pack_upload_avg_ms: f32,
    pub cpu_encode_submit_avg_ms: f32,
    pub cpu_hud_avg_ms: f32,
    pub gpu_timestamps_supported: bool,
    pub gpu_total: MetricSummary,
    pub gpu_update_pointers_avg_ms: f32,
    pub gpu_bake_bricks_avg_ms: f32,
    pub gpu_raymarch_avg_ms: f32,
    pub gpu_subpixel_avg_ms: f32,
    pub gpu_bloom_h_avg_ms: f32,
    pub gpu_bloom_v_avg_ms: f32,
    pub gpu_composite_avg_ms: f32,
    pub top_cpu_stage: String,
    pub top_gpu_pass: String,
    pub bricks_baked_total: u32,
    pub bricks_freed_total: u32,
    pub atlas_used_end: u32,
    pub active_levels_end: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchmarkSuiteReport {
    pub seed: u64,
    pub resolution_scale: f32,
    pub gpu_timestamps_supported: bool,
    pub scenarios: Vec<ScenarioReport>,
}

/// Binary-searches the exact 1mm sunlit terrain point on the habitable planet.
fn find_ant_surface_target(system: &SolarSystem) -> (crate::solar_system::Vec3, crate::solar_system::Vec3, crate::solar_system::Vec3) {
    let base = planet_surface_spawn(system);
    let planet = &system.planets[1.min(system.planets.len() - 1)];
    let star = &system.stars[0];
    let radial_up = v3_norm(v3_sub(base.position, planet.position));
    let sun_dir = v3_norm(v3_sub(star.position, planet.position));

    let mut lo = planet.radius - planet.max_terrain_height * 1.1;
    let mut hi = planet.radius + planet.max_terrain_height * 1.25;
    for _ in 0..42 {
        let mid = 0.5 * (lo + hi);
        let p = v3_add(planet.position, v3_scale(radial_up, mid));
        if evaluate_solar_system_sdf(p, system, 0.001).distance > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let mut surface_pos = v3_add(planet.position, v3_scale(radial_up, hi));
    for _ in 0..6 {
        let d = evaluate_solar_system_sdf(surface_pos, system, 0.001).distance;
        if d.abs() <= 0.002 {
            break;
        }
        surface_pos = v3_add(surface_pos, v3_scale(radial_up, -d));
    }
    let horiz_sun = v3_norm(v3_sub(sun_dir, v3_scale(radial_up, v3_dot(sun_dir, radial_up))));
    (surface_pos, radial_up, horiz_sun)
}

fn setup_ant_scale_pose(system: &SolarSystem, state: &mut EngineState) {
    let (surface_pos, radial_up, horiz_sun) = find_ant_surface_target(system);
    let pos = v3_add(surface_pos, v3_scale(radial_up, 0.05));
    let look_dir = v3_norm(v3_add(v3_scale(horiz_sun, 0.90), v3_scale(radial_up, -0.38)));

    state.position = pos;
    state.orientation = quat_look_at(look_dir, radial_up);
    state.velocity = [0.0, 0.0, 0.0];
    state.player_scale = 0.004; // 4 mm ant-scale
    state.speed_multiplier = 1.0;
    state.hold_duration = 0.0;
    state.nav_frame = detect_nav_frame(pos, system, NavFrame::Space);
    state.planet_aligned = true;
    state.last_horiz_fwd = quat_basis(state.orientation).forward;
}

/// Exponentially descends from deep space (2.8 * R) all the way down to 4mm ant-scale (+5cm).
fn apply_space_to_ant_descent_pose(
    system: &SolarSystem,
    state: &mut EngineState,
    tick: u32,
    total_ticks: u32,
) {
    let planet = &system.planets[1.min(system.planets.len() - 1)];
    let (surface_pos, radial_up, horiz_sun) = find_ant_surface_target(system);

    let h_start = planet.radius * 2.8;
    let h_end = 0.05;
    let denom = total_ticks.saturating_sub(1).max(1) as f64;
    let u = (tick as f64 / denom).clamp(0.0, 1.0);
    let h = h_start * (h_end / h_start).powf(u);
    let pos = v3_add(surface_pos, v3_scale(radial_up, h));

    // Smoothly pitch up from looking straight at the planet in space to viewing the ant-scale horizon
    let t_tilt = ((u - 0.55) / 0.45).clamp(0.0, 1.0);
    let tilt_smooth = t_tilt * t_tilt * (3.0 - 2.0 * t_tilt);
    let look_space = v3_norm(v3_add(v3_scale(radial_up, -0.96), v3_scale(horiz_sun, 0.28)));
    let look_ant = v3_norm(v3_add(v3_scale(horiz_sun, 0.90), v3_scale(radial_up, -0.38)));
    let look_dir = v3_norm(v3_add(
        v3_scale(look_space, 1.0 - tilt_smooth),
        v3_scale(look_ant, tilt_smooth),
    ));

    state.position = pos;
    state.orientation = quat_look_at(look_dir, radial_up);
    state.player_scale = (h * 0.12).clamp(0.004, 1.5e6);
    state.speed_multiplier = 1.0;
    state.hold_duration = 0.0;
    state.velocity = v3_scale(radial_up, -(h * 0.22 * 60.0));
    state.nav_frame = detect_nav_frame(pos, system, state.nav_frame);
    state.planet_aligned = matches!(state.nav_frame, NavFrame::Planet { .. });
    state.last_horiz_fwd = horiz_sun;
    state.surface_distance = h;
}

fn setup_planet_height_m_pose(
    system: &SolarSystem,
    state: &mut EngineState,
    height_above_surface_m: f64,
    player_scale: f64,
    speed_mult: f64,
    pitch_sin: f64,
) {
    let base = planet_surface_spawn(system);
    let planet = &system.planets[1.min(system.planets.len() - 1)];
    let star = &system.stars[0];
    let radial_up = v3_norm(v3_sub(base.position, planet.position));
    let sun_dir = v3_norm(v3_sub(star.position, planet.position));
    let base_surface_pos = v3_sub(base.position, v3_scale(radial_up, 32.0));
    let pos = v3_add(base_surface_pos, v3_scale(radial_up, height_above_surface_m));
    let horiz_sun = v3_norm(v3_sub(sun_dir, v3_scale(radial_up, v3_dot(sun_dir, radial_up))));
    let pitch_cos = (1.0 - pitch_sin * pitch_sin).max(0.0).sqrt();
    let look_dir = v3_norm(v3_add(v3_scale(horiz_sun, pitch_cos), v3_scale(radial_up, pitch_sin)));

    state.position = pos;
    state.orientation = quat_look_at(look_dir, radial_up);
    state.velocity = [0.0, 0.0, 0.0];
    state.player_scale = player_scale;
    state.speed_multiplier = speed_mult;
    state.hold_duration = 0.0;
    state.nav_frame = detect_nav_frame(pos, system, NavFrame::Space);
    state.planet_aligned = matches!(state.nav_frame, NavFrame::Planet { .. });
    state.last_horiz_fwd = horiz_sun;
}

fn setup_planet_altitude_pose(
    system: &SolarSystem,
    state: &mut EngineState,
    radius_frac: f64,
    player_scale: f64,
    speed_mult: f64,
    pitch_sin: f64,
) {
    let base = planet_surface_spawn(system);
    let planet = &system.planets[1.min(system.planets.len() - 1)];
    let star = &system.stars[0];
    let radial_up = v3_norm(v3_sub(base.position, planet.position));
    let sun_dir = v3_norm(v3_sub(star.position, planet.position));
    let pos = v3_add(planet.position, v3_scale(radial_up, planet.radius * (1.0 + radius_frac)));
    let horiz_sun = v3_norm(v3_sub(sun_dir, v3_scale(radial_up, v3_dot(sun_dir, radial_up))));
    let pitch_cos = (1.0 - pitch_sin * pitch_sin).max(0.0).sqrt();
    let look_dir = v3_norm(v3_add(v3_scale(horiz_sun, pitch_cos), v3_scale(radial_up, pitch_sin)));

    state.position = pos;
    state.orientation = quat_look_at(look_dir, radial_up);
    state.velocity = [0.0, 0.0, 0.0];
    state.player_scale = player_scale;
    state.speed_multiplier = speed_mult;
    state.hold_duration = 0.0;
    state.nav_frame = detect_nav_frame(pos, system, NavFrame::Space);
    state.planet_aligned = matches!(state.nav_frame, NavFrame::Planet { .. });
    state.last_horiz_fwd = horiz_sun;
}

pub struct BenchmarkRunner {
    pub active: bool,
    queue: Vec<DemoScenarioId>,
    current_idx: usize,
    frame_in_scenario: u32,
    samples: Vec<FrameTimings>,
    pub completed_reports: Vec<ScenarioReport>,
    pub final_json: Option<String>,
    saved_res_scale: f32,
    saved_fov_deg: f32,
}

impl BenchmarkRunner {
    pub fn new() -> Self {
        Self {
            active: false,
            queue: Vec::new(),
            current_idx: 0,
            frame_in_scenario: 0,
            samples: Vec::new(),
            completed_reports: Vec::new(),
            final_json: None,
            saved_res_scale: 0.5,
            saved_fov_deg: 75.0,
        }
    }

    pub fn start(&mut self, scenarios: Vec<DemoScenarioId>, state: &mut EngineState, system: &SolarSystem, clipmap: &mut ClipmapManager) {
        if scenarios.is_empty() {
            return;
        }
        self.saved_res_scale = state.resolution_scale;
        self.saved_fov_deg = state.fov_deg;
        self.queue = scenarios;
        self.current_idx = 0;
        self.frame_in_scenario = 0;
        self.samples.clear();
        self.completed_reports.clear();
        self.final_json = None;
        self.active = true;
        self.prepare_current_scenario(state, system, clipmap);
    }

    pub fn stop(&mut self, state: &mut EngineState) {
        if self.active {
            self.active = false;
            state.set_resolution_scale(self.saved_res_scale);
            state.set_fov_deg(self.saved_fov_deg);
        }
    }

    pub fn status_text(&self) -> String {
        if !self.active {
            if self.completed_reports.is_empty() {
                return "Idle".to_string();
            }
            return format!("Done ({} scenarios)", self.completed_reports.len());
        }
        let sc = self.queue[self.current_idx];
        let warm = sc.warmup_frames();
        let meas = sc.measure_frames();
        if self.frame_in_scenario < warm {
            format!(
                "[{}/{}] {} (warmup {}/{})",
                self.current_idx + 1,
                self.queue.len(),
                sc.slug(),
                self.frame_in_scenario + 1,
                warm
            )
        } else {
            format!(
                "[{}/{}] {} (measure {}/{})",
                self.current_idx + 1,
                self.queue.len(),
                sc.slug(),
                self.frame_in_scenario - warm + 1,
                meas
            )
        }
    }

    fn prepare_current_scenario(
        &self,
        state: &mut EngineState,
        system: &SolarSystem,
        clipmap: &mut ClipmapManager,
    ) {
        self.queue[self.current_idx].setup(state, system, clipmap);
    }

    /// Steps the active benchmark scenario (both scripted poses and normal input).
    pub fn step_active(
        &self,
        dt: f64,
        state: &mut EngineState,
        input: &mut InputState,
        system: &SolarSystem,
    ) {
        if !self.active {
            state.step(input, dt, system);
            return;
        }
        self.queue[self.current_idx].step_scenario(
            self.frame_in_scenario,
            dt,
            state,
            input,
            system,
        );
    }

    /// Records one completed frame's timings and advances to the next scenario when done.
    /// Returns true when the entire benchmark suite finishes on this frame.
    pub fn record_frame(
        &mut self,
        timings: FrameTimings,
        state: &mut EngineState,
        system: &SolarSystem,
        clipmap: &mut ClipmapManager,
        canvas_w: u32,
        canvas_h: u32,
    ) -> bool {
        if !self.active {
            return false;
        }
        let sc = self.queue[self.current_idx];
        let warm = sc.warmup_frames();
        let meas = sc.measure_frames();

        if self.frame_in_scenario >= warm {
            self.samples.push(timings);
        }
        self.frame_in_scenario += 1;

        if self.frame_in_scenario >= warm + meas {
            let report = self.build_scenario_report(sc, state, clipmap, canvas_w, canvas_h);
            self.completed_reports.push(report);
            self.samples.clear();
            self.current_idx += 1;
            self.frame_in_scenario = 0;

            if self.current_idx >= self.queue.len() {
                self.active = false;
                let gpu_ok = self
                    .completed_reports
                    .iter()
                    .any(|r| r.gpu_timestamps_supported);
                let suite = BenchmarkSuiteReport {
                    seed: system.seed,
                    resolution_scale: state.resolution_scale,
                    gpu_timestamps_supported: gpu_ok,
                    scenarios: self.completed_reports.clone(),
                };
                self.final_json = serde_json::to_string_pretty(&suite).ok();
                state.set_fov_deg(self.saved_fov_deg);
                return true;
            }
            self.prepare_current_scenario(state, system, clipmap);
        }
        false
    }

    fn build_scenario_report(
        &self,
        sc: DemoScenarioId,
        state: &EngineState,
        clipmap: &ClipmapManager,
        canvas_w: u32,
        canvas_h: u32,
    ) -> ScenarioReport {
        let n = self.samples.len().max(1) as f32;
        let avg = |f: fn(&FrameTimings) -> f32| -> f32 {
            self.samples.iter().map(f).sum::<f32>() / n
        };

        let frame_dts: Vec<f32> = self.samples.iter().map(|s| s.frame_dt_ms).collect();
        let cpu_totals: Vec<f32> = self.samples.iter().map(|s| s.cpu_total_ms()).collect();
        let gpu_totals: Vec<f32> = self.samples.iter().map(|s| s.gpu.total_ms()).collect();

        let frame_dt = summarize(&frame_dts);
        let cpu_total = summarize(&cpu_totals);
        let gpu_total = summarize(&gpu_totals);

        let cpu_resize = avg(|s| s.cpu_resize_ms);
        let cpu_physics = avg(|s| s.cpu_physics_ms);
        let cpu_cl_cls = avg(|s| s.cpu_clipmap.classify_ms);
        let cpu_cl_scr = avg(|s| s.cpu_clipmap.scroll_ms);
        let cpu_cl_scn = avg(|s| s.cpu_clipmap.scan_ms);
        let cpu_cl_bit = avg(|s| s.cpu_clipmap.bitmask_ms);
        let cpu_pack = avg(|s| s.cpu_pack_upload_ms);
        let cpu_enc = avg(|s| s.cpu_encode_submit_ms);
        let cpu_hud = avg(|s| s.cpu_hud_ms);

        let cpu_stages = [
            ("resize", cpu_resize),
            ("physics_sdf", cpu_physics),
            ("clipmap_classify", cpu_cl_cls),
            ("clipmap_scroll", cpu_cl_scr),
            ("clipmap_scan", cpu_cl_scn),
            ("clipmap_bitmask", cpu_cl_bit),
            ("pack_upload", cpu_pack),
            ("encode_submit", cpu_enc),
            ("hud_overlay", cpu_hud),
        ];
        let top_cpu = cpu_stages
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(name, v)| format!("{name} ({v:.2}ms)"))
            .unwrap_or_default();

        let gpu_ok = self.samples.iter().any(|s| s.gpu.supported);
        let g_ptr = avg(|s| s.gpu.update_pointers_ms);
        let g_bake = avg(|s| s.gpu.bake_bricks_ms);
        let g_rm = avg(|s| s.gpu.raymarch_ms);
        let g_sp = avg(|s| s.gpu.subpixel_ms);
        let g_bh = avg(|s| s.gpu.bloom_h_ms);
        let g_bv = avg(|s| s.gpu.bloom_v_ms);
        let g_comp = avg(|s| s.gpu.composite_ms);

        let top_gpu = if gpu_ok {
            let gpu_stages = [
                ("update_pointers", g_ptr),
                ("bake_bricks", g_bake),
                ("raymarch", g_rm),
                ("subpixel", g_sp),
                ("bloom_h", g_bh),
                ("bloom_v", g_bv),
                ("composite", g_comp),
            ];
            gpu_stages
                .iter()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(name, v)| format!("{name} ({v:.2}ms)"))
                .unwrap_or_default()
        } else {
            "n/a (no timestamp-query)".to_string()
        };

        let bricks_baked_total: u32 = self.samples.iter().map(|s| s.bricks_baked).sum();
        let bricks_freed_total: u32 = self.samples.iter().map(|s| s.bricks_freed).sum();
        let avg_fps = if frame_dt.avg_ms > 1e-3 {
            1000.0 / frame_dt.avg_ms
        } else {
            0.0
        };
        let arcsec = (clipmap.pixel_angle * (180.0 / std::f64::consts::PI) * 3600.0) as f32;

        ScenarioReport {
            id: sc.slug().to_string(),
            label: sc.label().to_string(),
            frames_measured: self.samples.len() as u32,
            canvas_width: canvas_w,
            canvas_height: canvas_h,
            resolution_scale: state.resolution_scale,
            fov_deg: state.fov_deg,
            pixel_angle_arcsec: arcsec,
            avg_fps,
            frame_dt,
            cpu_total,
            cpu_resize_avg_ms: cpu_resize,
            cpu_physics_avg_ms: cpu_physics,
            cpu_clipmap_classify_avg_ms: cpu_cl_cls,
            cpu_clipmap_scroll_avg_ms: cpu_cl_scr,
            cpu_clipmap_scan_avg_ms: cpu_cl_scn,
            cpu_clipmap_bitmask_avg_ms: cpu_cl_bit,
            cpu_pack_upload_avg_ms: cpu_pack,
            cpu_encode_submit_avg_ms: cpu_enc,
            cpu_hud_avg_ms: cpu_hud,
            gpu_timestamps_supported: gpu_ok,
            gpu_total,
            gpu_update_pointers_avg_ms: g_ptr,
            gpu_bake_bricks_avg_ms: g_bake,
            gpu_raymarch_avg_ms: g_rm,
            gpu_subpixel_avg_ms: g_sp,
            gpu_bloom_h_avg_ms: g_bh,
            gpu_bloom_v_avg_ms: g_bv,
            gpu_composite_avg_ms: g_comp,
            top_cpu_stage: top_cpu,
            top_gpu_pass: top_gpu,
            bricks_baked_total,
            bricks_freed_total,
            atlas_used_end: clipmap.used_bricks(),
            active_levels_end: clipmap.populated_level_summary(),
        }
    }
}

impl Default for BenchmarkRunner {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solar_system::DEFAULT_SEED;

    #[test]
    fn percentile_summary_is_accurate() {
        let vals: Vec<f32> = (1..=100).map(|v| v as f32).collect();
        let s = summarize(&vals);
        assert!((s.avg_ms - 50.5).abs() < 1e-3);
        assert_eq!(s.p50_ms, 50.0);
        assert_eq!(s.p95_ms, 95.0);
        assert_eq!(s.p99_ms, 99.0);
        assert_eq!(s.max_ms, 100.0);
    }

    #[test]
    fn benchmark_runner_executes_all_scenarios_and_serializes_json() {
        let sys = SolarSystem::generate(DEFAULT_SEED);
        let mut st = EngineState::from_system_surface(&sys);
        let mut cm = ClipmapManager::new();
        let mut runner = BenchmarkRunner::new();
        runner.start(
            vec![DemoScenarioId::SpaceLook, DemoScenarioId::PlanetLookAnt],
            &mut st,
            &sys,
            &mut cm,
        );
        assert!(runner.active);

        let mut finished = false;
        let mut inp = InputState::default();
        for _ in 0..200 {
            let (sc, _) = (
                DemoScenarioId::SpaceToAntDescent,
                runner.step_active(0.016, &mut st, &mut inp, &sys),
            );
            let _ = sc;
            let t = FrameTimings {
                frame_dt_ms: 16.6,
                cpu_physics_ms: 0.4,
                gpu: GpuPassTimings {
                    supported: true,
                    raymarch_ms: 11.2,
                    ..Default::default()
                },
                ..Default::default()
            };
            if runner.record_frame(t, &mut st, &sys, &mut cm, 960, 427) {
                finished = true;
                break;
            }
        }
        assert!(finished);
        assert_eq!(runner.completed_reports.len(), 2);
        let json = runner.final_json.as_ref().expect("JSON report");
        assert!(json.contains("01_space_look"));
        assert!(json.contains("02_planet_look_ant"));
    }
}
