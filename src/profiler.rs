//! Feature-gated per-stage CPU/GPU profiler and deterministic 6-scenario performance demo suite.
//! Compiled ONLY under `#[cfg(feature = "debug_vis")]` — completely stripped from production builds.

use serde::{Deserialize, Serialize};

use crate::clipmap::ClipmapManager;
use crate::solar_system::{
    BodyArchetype, BodyKind, STAR_SECTOR_SIZE, SolarSystem, evaluate_solar_system_sdf,
    find_sunlit_land_point_on_body, planet_surface_spawn, quat_basis, quat_look_at,
    solar_system_spawn, v3_add, v3_cross, v3_dot, v3_norm, v3_scale, v3_sub,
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
    pub propagate_rails_ms: f32,
    pub prepass_ms: f32,
    pub raymarch_primary_ms: f32,
    pub raymarch_tail_ms: f32,
    pub raymarch_shade_ms: f32,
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
            + self.propagate_rails_ms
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
        self.smooth.gpu.propagate_rails_ms = ema(
            self.smooth.gpu.propagate_rails_ms,
            sample.gpu.propagate_rails_ms,
        );
        self.smooth.gpu.prepass_ms = ema(self.smooth.gpu.prepass_ms, sample.gpu.prepass_ms);
        self.smooth.gpu.raymarch_primary_ms = ema(
            self.smooth.gpu.raymarch_primary_ms,
            sample.gpu.raymarch_primary_ms,
        );
        self.smooth.gpu.raymarch_tail_ms =
            ema(self.smooth.gpu.raymarch_tail_ms, sample.gpu.raymarch_tail_ms);
        self.smooth.gpu.raymarch_shade_ms = ema(
            self.smooth.gpu.raymarch_shade_ms,
            sample.gpu.raymarch_shade_ms,
        );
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
    InterstellarCruise,
    PlanetArchetypesSwoop,
    MoonArchetypesSwoop,
    ProcgenMacroOrbital,
    ProcgenMesoBiomes,
    ProcgenTreesRocks,
    ProcgenMicroGround,
    ProcgenMangrove,
    ProcgenBasalt,
    ProcgenVolcanic,
    ProcgenCanyon,
    ProcgenGlacial,
    RailStaticMangrove,
}

pub const ALL_SCENARIOS: [DemoScenarioId; 22] = [
    DemoScenarioId::SpaceLook,
    DemoScenarioId::PlanetLookAnt,
    DemoScenarioId::PlanetLookSurface,
    DemoScenarioId::PlanetLookHigh,
    DemoScenarioId::PlanetLookOrbit,
    DemoScenarioId::PlanetFlyLowSlow,
    DemoScenarioId::PlanetFlyLowFast,
    DemoScenarioId::PlanetFlyHighFast,
    DemoScenarioId::SpaceToAntDescent,
    DemoScenarioId::InterstellarCruise,
    DemoScenarioId::PlanetArchetypesSwoop,
    DemoScenarioId::MoonArchetypesSwoop,
    DemoScenarioId::ProcgenMacroOrbital,
    DemoScenarioId::ProcgenMesoBiomes,
    DemoScenarioId::ProcgenTreesRocks,
    DemoScenarioId::ProcgenMicroGround,
    DemoScenarioId::ProcgenMangrove,
    DemoScenarioId::ProcgenBasalt,
    DemoScenarioId::ProcgenVolcanic,
    DemoScenarioId::ProcgenCanyon,
    DemoScenarioId::ProcgenGlacial,
    DemoScenarioId::RailStaticMangrove,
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
            Self::InterstellarCruise => "10_interstellar_cruise",
            Self::PlanetArchetypesSwoop => "11_planet_archetypes_swoop",
            Self::MoonArchetypesSwoop => "12_moon_archetypes_swoop",
            Self::ProcgenMacroOrbital => "13_procgen_macro_orbital",
            Self::ProcgenMesoBiomes => "14_procgen_meso_biomes",
            Self::ProcgenTreesRocks => "15_procgen_trees_rocks",
            Self::ProcgenMicroGround => "16_procgen_micro_ground",
            Self::ProcgenMangrove => "17_procgen_mangrove",
            Self::ProcgenBasalt => "18_procgen_basalt",
            Self::ProcgenVolcanic => "19_procgen_volcanic",
            Self::ProcgenCanyon => "20_procgen_canyon",
            Self::ProcgenGlacial => "21_procgen_glacial",
            Self::RailStaticMangrove => "22_rail_static_mangrove",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::SpaceLook => "1. Space: Look Around",
            Self::PlanetLookAnt => "2. Planet Look: Ant (+20cm)",
            Self::PlanetLookSurface => "3. Planet Look: Surface (+26m)",
            Self::PlanetLookHigh => "4. Planet Look: High (0.03 R)",
            Self::PlanetLookOrbit => "5. Planet Look: Orbit (0.35 R)",
            Self::PlanetFlyLowSlow => "6. Planet Fly: Low & Slow (4x)",
            Self::PlanetFlyLowFast => "7. Planet Fly: Low & Fast (32x)",
            Self::PlanetFlyHighFast => "8. Planet Fly: High & Fast (256x)",
            Self::SpaceToAntDescent => "9. Habitable Swoop: Orbit to Ant (4mm)",
            Self::InterstellarCruise => "10. Interstellar: Multi-Star Stream",
            Self::PlanetArchetypesSwoop => "11. Planets Swoop: Desert/Ocean/Ice/Gas",
            Self::MoonArchetypesSwoop => "12. Moons Swoop: Rocky & Habitable",
            Self::ProcgenMacroOrbital => "13. ProcGen: Macro & Worlds",
            Self::ProcgenMesoBiomes => "14. ProcGen: Meso & Biomes",
            Self::ProcgenTreesRocks => "15. ProcGen: Trees, Branches & Rocks",
            Self::ProcgenMicroGround => "16. ProcGen: Micro Ground & Grass",
            Self::ProcgenMangrove => "17. ProcGen: Coastal Mangrove Stand",
            Self::ProcgenBasalt => "18. ProcGen: Columnar Basalt Outcrops",
            Self::ProcgenVolcanic => "19. ProcGen: Volcanic Fumaroles & Basalt",
            Self::ProcgenCanyon => "20. ProcGen: Arid Canyon Hoodoos",
            Self::ProcgenGlacial => "21. ProcGen: Glacial Ice Seracs",
            Self::RailStaticMangrove => "22. Static Rail Bench: Mangrove",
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
            Self::InterstellarCruise => 4,
            Self::PlanetArchetypesSwoop => 4,
            Self::MoonArchetypesSwoop => 4,
            Self::ProcgenMacroOrbital => 4,
            Self::ProcgenMesoBiomes => 4,
            Self::ProcgenTreesRocks => 8,
            Self::ProcgenMicroGround => 8,
            Self::ProcgenMangrove => 8,
            Self::ProcgenBasalt => 8,
            Self::ProcgenVolcanic => 12,
            Self::ProcgenCanyon => 12,
            Self::ProcgenGlacial => 12,
            Self::RailStaticMangrove => 8,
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
            Self::InterstellarCruise => 60,
            Self::PlanetArchetypesSwoop => 96,
            Self::MoonArchetypesSwoop => 64,
            Self::ProcgenMacroOrbital => 48,
            Self::ProcgenMesoBiomes => 48,
            Self::ProcgenTreesRocks => 40,
            Self::ProcgenMicroGround => 40,
            Self::ProcgenMangrove => 40,
            Self::ProcgenBasalt => 40,
            Self::ProcgenVolcanic => 40,
            Self::ProcgenCanyon => 40,
            Self::ProcgenGlacial => 40,
            Self::RailStaticMangrove => 40,
        }
    }

    pub fn total_frames(self) -> u32 {
        self.warmup_frames() + self.measure_frames()
    }

    /// True on the exact tick where a grouped multi-body benchmark jumps cleanly to a new body.
    pub fn is_segment_cut_tick(self, tick: u32) -> bool {
        let warm = self.warmup_frames();
        let meas = self.measure_frames();
        if tick < warm {
            return false;
        }
        let m = tick - warm;
        match self {
            Self::PlanetArchetypesSwoop | Self::ProcgenMacroOrbital => {
                let seg = meas / 4;
                m == seg || m == seg * 2 || m == seg * 3
            }
            Self::MoonArchetypesSwoop | Self::ProcgenMesoBiomes => {
                let seg = meas / 2;
                m == seg
            }
            _ => false,
        }
    }

    /// Returns 8–12 evenly spaced visual keyframe ticks inside the measured window.
    pub fn visual_keyframe_ticks(self) -> Vec<u32> {
        let warm = self.warmup_frames();
        let meas = self.measure_frames().max(1);
        let count = match self {
            Self::SpaceToAntDescent
            | Self::PlanetArchetypesSwoop
            | Self::MoonArchetypesSwoop
            | Self::ProcgenMacroOrbital => 12u32.min(meas),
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
        system: &mut SolarSystem,
        clipmap: &mut ClipmapManager,
    ) {
        state.noclip = false;
        state.set_fov_deg(75.0);
        // Ensure home sector is active before spawning home-system benchmarks
        system.stream_around([0.0, 0.0, 0.0], 0.001);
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
                setup_planet_height_m_pose(system, state, 155.0, 2.0, 32.0, -0.10);
            }
            Self::PlanetFlyHighFast => {
                setup_planet_altitude_pose(system, state, 0.02, 200.0, 256.0, -0.32);
            }
            Self::SpaceToAntDescent => {
                apply_space_to_ant_descent_pose(system, state, 0, self.total_frames());
            }
            Self::InterstellarCruise => {
                apply_interstellar_cruise_pose(system, state, 0, self.total_frames());
            }
            Self::PlanetArchetypesSwoop => {
                apply_planet_archetypes_swoop_pose(
                    system,
                    state,
                    0,
                    self.warmup_frames(),
                    self.measure_frames(),
                );
            }
            Self::MoonArchetypesSwoop => {
                apply_moon_archetypes_swoop_pose(
                    system,
                    state,
                    0,
                    self.warmup_frames(),
                    self.measure_frames(),
                );
            }
            Self::ProcgenMacroOrbital => {
                apply_procgen_macro_orbital_pose(system, state, 0, self.warmup_frames(), self.measure_frames());
            }
            Self::ProcgenMesoBiomes => {
                apply_procgen_meso_biomes_pose(system, state, 0, self.warmup_frames(), self.measure_frames());
            }
            Self::ProcgenTreesRocks => {
                apply_procgen_trees_rocks_pose(system, state, 0, self.warmup_frames(), self.measure_frames());
            }
            Self::ProcgenMicroGround => {
                apply_procgen_micro_ground_pose(system, state, 0, self.warmup_frames(), self.measure_frames());
            }
            Self::ProcgenMangrove => {
                apply_procgen_mangrove_pose(system, state, 0, self.warmup_frames(), self.measure_frames());
            }
            Self::ProcgenBasalt => {
                apply_procgen_basalt_pose(system, state, 0, self.warmup_frames(), self.measure_frames());
            }
            Self::ProcgenVolcanic => {
                apply_procgen_volcanic_pose(system, state, 0, self.warmup_frames(), self.measure_frames());
            }
            Self::ProcgenCanyon => {
                apply_procgen_canyon_pose(system, state, 0, self.warmup_frames(), self.measure_frames());
            }
            Self::ProcgenGlacial => {
                apply_procgen_glacial_pose(system, state, 0, self.warmup_frames(), self.measure_frames());
            }
            Self::RailStaticMangrove => {
                // Static standing-still, looking-still heavy coastal mangrove pose (mid-stand overview)
                apply_procgen_mangrove_pose(system, state, 24, 8, 40);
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
            Self::SpaceToAntDescent
            | Self::InterstellarCruise
            | Self::PlanetArchetypesSwoop
            | Self::MoonArchetypesSwoop
            | Self::ProcgenMacroOrbital
            | Self::ProcgenMesoBiomes
            | Self::ProcgenTreesRocks
            | Self::ProcgenMicroGround
            | Self::ProcgenMangrove
            | Self::ProcgenBasalt
            | Self::ProcgenVolcanic
            | Self::ProcgenCanyon
            | Self::ProcgenGlacial
            | Self::RailStaticMangrove => {}
        }
    }

    /// Advances simulation for a single tick (including dynamic multi-star streaming & swoop curves).
    pub fn step_scenario(
        self,
        tick: u32,
        dt: f64,
        state: &mut EngineState,
        input: &mut InputState,
        system: &mut SolarSystem,
    ) {
        match self {
            Self::SpaceToAntDescent => {
                input.clear_keys();
                apply_space_to_ant_descent_pose(system, state, tick, self.total_frames());
            }
            Self::InterstellarCruise => {
                input.clear_keys();
                apply_interstellar_cruise_pose(system, state, tick, self.total_frames());
            }
            Self::PlanetArchetypesSwoop => {
                input.clear_keys();
                apply_planet_archetypes_swoop_pose(
                    system,
                    state,
                    tick,
                    self.warmup_frames(),
                    self.measure_frames(),
                );
            }
            Self::MoonArchetypesSwoop => {
                input.clear_keys();
                apply_moon_archetypes_swoop_pose(
                    system,
                    state,
                    tick,
                    self.warmup_frames(),
                    self.measure_frames(),
                );
            }
            Self::ProcgenMacroOrbital => {
                input.clear_keys();
                apply_procgen_macro_orbital_pose(system, state, tick, self.warmup_frames(), self.measure_frames());
            }
            Self::ProcgenMesoBiomes => {
                input.clear_keys();
                apply_procgen_meso_biomes_pose(system, state, tick, self.warmup_frames(), self.measure_frames());
            }
            Self::ProcgenTreesRocks => {
                input.clear_keys();
                apply_procgen_trees_rocks_pose(system, state, tick, self.warmup_frames(), self.measure_frames());
            }
            Self::ProcgenMicroGround => {
                input.clear_keys();
                apply_procgen_micro_ground_pose(system, state, tick, self.warmup_frames(), self.measure_frames());
            }
            Self::ProcgenMangrove => {
                input.clear_keys();
                apply_procgen_mangrove_pose(system, state, tick, self.warmup_frames(), self.measure_frames());
            }
            Self::ProcgenBasalt => {
                input.clear_keys();
                apply_procgen_basalt_pose(system, state, tick, self.warmup_frames(), self.measure_frames());
            }
            Self::ProcgenVolcanic => {
                input.clear_keys();
                apply_procgen_volcanic_pose(system, state, tick, self.warmup_frames(), self.measure_frames());
            }
            Self::ProcgenCanyon => {
                input.clear_keys();
                apply_procgen_canyon_pose(system, state, tick, self.warmup_frames(), self.measure_frames());
            }
            Self::ProcgenGlacial => {
                input.clear_keys();
                apply_procgen_glacial_pose(system, state, tick, self.warmup_frames(), self.measure_frames());
            }
            Self::RailStaticMangrove => {
                // Standing completely still, looking completely still — zero camera movement or rotation.
                input.clear_keys();
            }
            _ => {
                self.drive_input(tick, input);
                state.step(input, dt, system);
            }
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
    #[serde(default)]
    pub gpu_propagate_rails_avg_ms: f32,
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
    // Position at +0.20m (just above arching 6-13cm grass field tips) looking across lush grass, stones, trees & blue sky!
    let mut pos = v3_add(surface_pos, v3_scale(radial_up, 0.20));
    let side = v3_norm(crate::solar_system::v3_cross(radial_up, horiz_sun));
    // Nudge laterally if a boulder/cliff face sits immediately along our sightline
    for step_i in 0..4 {
        let probe_near = v3_add(pos, v3_scale(horiz_sun, 0.6));
        let probe_mid = v3_add(pos, v3_scale(horiz_sun, 2.2));
        let d_near = evaluate_solar_system_sdf(probe_near, system, 0.004).distance;
        let d_mid = evaluate_solar_system_sdf(probe_mid, system, 0.004).distance;
        if d_near > 0.10 && d_mid > 0.10 {
            break;
        }
        let shift = (step_i as f64 + 1.0) * 3.5;
        let cand = v3_add(surface_pos, v3_scale(side, shift));
        let d_c = evaluate_solar_system_sdf(cand, system, 0.002).distance;
        pos = v3_add(cand, v3_scale(radial_up, 0.20 - d_c));
    }
    let look_dir = v3_norm(v3_add(v3_scale(horiz_sun, 0.975), v3_scale(radial_up, -0.22)));

    state.position = pos;
    state.orientation = quat_look_at(look_dir, radial_up);
    state.velocity = [0.0, 0.0, 0.0];
    state.player_scale = 0.005; // 5 mm ant-scale
    state.speed_multiplier = 1.0;
    state.hold_duration = 0.0;
    state.nav_frame = detect_nav_frame(pos, system, NavFrame::Space);
    state.planet_aligned = true;
    state.last_horiz_fwd = quat_basis(state.orientation).forward;
}

/// Fast-orbit-to-ant decelerating swoop around any planet or moon:
/// flies fast around the body at max orbital height while simultaneously descending fast and
/// smoothly slowing both forward and descent speeds down to +5cm ant level on sunlit land.
fn apply_body_orbit_to_ant_swoop(
    system: &SolarSystem,
    kind: BodyKind,
    body_idx: usize,
    state: &mut EngineState,
    u_raw: f64,
) {
    let (b_pos, b_rad) = match kind {
        BodyKind::Planet => {
            let p = &system.planets[body_idx.min(system.planets.len().saturating_sub(1))];
            (p.position, p.radius)
        }
        BodyKind::Moon => {
            let m = &system.moons[body_idx.min(system.moons.len().saturating_sub(1))];
            (m.position, m.radius)
        }
        BodyKind::Star => {
            let p = &system.planets[0];
            (p.position, p.radius)
        }
    };

    let (surface_pos, target_up, sun_dir) =
        find_sunlit_land_point_on_body(system, kind, body_idx, 0.001);
    let target_r = crate::solar_system::v3_len(v3_sub(surface_pos, b_pos));
    let horiz_sun = v3_norm(v3_sub(sun_dir, v3_scale(target_up, v3_dot(sun_dir, target_up))));
    let orbit_tang = v3_norm(v3_cross(target_up, horiz_sun));

    let u = u_raw.clamp(0.0, 1.0);
    let arch = match kind {
        BodyKind::Planet => system
            .planets
            .get(body_idx)
            .map(|p| p.climate.archetype)
            .unwrap_or(BodyArchetype::Habitable),
        BodyKind::Moon => system
            .moons
            .get(body_idx)
            .map(|m| m.climate.archetype)
            .unwrap_or(BodyArchetype::RockyVolcanic),
        _ => BodyArchetype::Habitable,
    };
    let is_gas = arch == BodyArchetype::GasGiant;
    let is_oceanic = arch == BodyArchetype::Oceanic;
    // Exponential altitude descent from 1.75 * R down to 0.16 m ant level (or upper cloud deck on GasGiant)
    let h_start = b_rad * 1.75;
    let h_end = if is_gas { b_rad * 0.018 } else { 0.16 };
    let u_alt = u * 0.85 + (u * u * (3.0 - 2.0 * u)) * 0.15;
    let h = h_start * (h_end / h_start).powf(u_alt);

    // Sweeping sunlit orbital arc staying fully on the illuminated hemisphere (zero black night-side start frames!)
    let arc_span = if is_oceanic { -0.34 } else { -0.44 };
    let arc_theta = arc_span * (1.0 - u).powf(2.4);
    // Bias sweep tangent slightly toward the sunlit hemisphere so dot(cur_up, sun_dir) stays > 0.55 throughout
    let sunlit_tang = v3_norm(v3_add(v3_scale(orbit_tang, 0.82), v3_scale(horiz_sun, -0.57)));
    let cur_up = v3_norm(v3_add(
        v3_scale(target_up, arc_theta.cos()),
        v3_scale(sunlit_tang, arc_theta.sin()),
    ));
    let cur_fwd = v3_norm(v3_sub(
        v3_scale(sunlit_tang, arc_theta.cos()),
        v3_scale(target_up, arc_theta.sin()),
    ));

    // Always keep the swooping camera safely above finest local terrain/ocean SDF on every tick
    let mut pos = v3_add(b_pos, v3_scale(cur_up, target_r + h));
    let min_clear = h.max(0.18);
    for _ in 0..3 {
        let sdf_d = evaluate_solar_system_sdf(pos, system, 0.01).distance;
        if sdf_d >= min_clear {
            break;
        }
        pos = v3_add(pos, v3_scale(cur_up, (min_clear - sdf_d) * 1.15 + 0.5));
    }

    // Frame the sunlit planet globe + glowing atmospheric limb right in view at high orbit, leveling smoothly into ant level
    let t_tilt = ((u - 0.52) / 0.48).clamp(0.0, 1.0);
    let tilt_smooth = t_tilt * t_tilt * (3.0 - 2.0 * t_tilt);
    let look_high = v3_norm(v3_add(v3_scale(cur_up, -0.92), v3_scale(cur_fwd, 0.39)));
    let look_ant = v3_norm(v3_add(v3_scale(horiz_sun, 0.96), v3_scale(cur_up, -0.26)));
    let look_dir = v3_norm(v3_add(
        v3_scale(look_high, 1.0 - tilt_smooth),
        v3_scale(look_ant, tilt_smooth),
    ));

    state.position = pos;
    state.orientation = quat_look_at(look_dir, cur_up);
    state.player_scale = (h * 0.12).clamp(0.004, 1.5e6);
    state.speed_multiplier = 1.0;
    state.hold_duration = 0.0;
    state.velocity = v3_add(v3_scale(cur_up, -(h * 0.22 * 60.0)), v3_scale(cur_fwd, h * 0.35 * 60.0));
    state.nav_frame = detect_nav_frame(pos, system, state.nav_frame);
    state.planet_aligned = matches!(state.nav_frame, NavFrame::Planet { .. });
    state.last_horiz_fwd = cur_fwd;
    state.surface_distance = h;
}

/// Habitable Planet Fast-Orbit-to-Ant Swoop (09_space_to_ant_descent).
fn apply_space_to_ant_descent_pose(
    system: &SolarSystem,
    state: &mut EngineState,
    tick: u32,
    total_ticks: u32,
) {
    let denom = total_ticks.saturating_sub(1).max(1) as f64;
    let u = (tick as f64 / denom).clamp(0.0, 1.0);
    let hab_idx = system.find_planet_by_archetype(BodyArchetype::Habitable);
    apply_body_orbit_to_ant_swoop(system, BodyKind::Planet, hab_idx, state, u);
}

/// Interstellar Cruise (10_interstellar_cruise): flies across infinite star-sector space
/// from Sol toward a newly streamed neighboring star system [1, 0, 0], dynamically streaming
/// stars, planets, and moons as angular size crosses the pixel-driven horizon.
fn apply_interstellar_cruise_pose(
    system: &mut SolarSystem,
    state: &mut EngineState,
    tick: u32,
    total_ticks: u32,
) {
    let denom = total_ticks.saturating_sub(1).max(1) as f64;
    let u = (tick as f64 / denom).clamp(0.0, 1.0);
    // Start in home system looking toward sector [1, 0, 0] and cruise smoothly right into the neighboring star system
    let start_pos = [1.8e11, 0.9e11, 1.2e11];
    // Peek at sector [1, 0, 0] star position so we arrive ~0.12 AU from its star & inner planets
    let mut probe_sys = system.clone();
    probe_sys.stream_around([STAR_SECTOR_SIZE, 0.0, 0.0], 0.0012);
    let dest_star_pos = probe_sys.stars[0].position;
    let dest_pos = v3_add(dest_star_pos, [-0.18 * crate::solar_system::AU_METERS, 0.08 * crate::solar_system::AU_METERS, 0.14 * crate::solar_system::AU_METERS]);

    let s = u * u * (3.0 - 2.0 * u);
    let pos = [
        start_pos[0] + (dest_pos[0] - start_pos[0]) * s,
        start_pos[1] + (dest_pos[1] - start_pos[1]) * s,
        start_pos[2] + (dest_pos[2] - start_pos[2]) * s,
    ];
    system.stream_around(pos, 0.0012);

    // Track the destination star smoothly all the way in so it grows from a sub-pixel dot to a blazing star + planets
    let look_target = if u > 0.80 && !system.planets.is_empty() {
        let blend = ((u - 0.80) / 0.20).clamp(0.0, 1.0);
        let p0 = system.planets[0].position;
        [
            dest_star_pos[0] + (p0[0] - dest_star_pos[0]) * blend * 0.45,
            dest_star_pos[1] + (p0[1] - dest_star_pos[1]) * blend * 0.45,
            dest_star_pos[2] + (p0[2] - dest_star_pos[2]) * blend * 0.45,
        ]
    } else {
        dest_star_pos
    };
    let look_dir = v3_norm(v3_sub(look_target, pos));

    state.position = pos;
    state.orientation = quat_look_at(look_dir, [0.0, 1.0, 0.0]);
    state.player_scale = 2.0e10;
    state.speed_multiplier = 1.0;
    state.hold_duration = 0.0;
    state.velocity = [0.0, 0.0, 0.0];
    state.nav_frame = NavFrame::Space;
    state.planet_aligned = false;
    state.last_horiz_fwd = look_dir;
}

/// Grouped Planet Archetypes Swoop (11_planet_archetypes_swoop):
/// Sweeps AridDesert, Oceanic, Glacial, and GasGiant planets from fast high orbit down to ant/cloud level.
fn apply_planet_archetypes_swoop_pose(
    system: &SolarSystem,
    state: &mut EngineState,
    tick: u32,
    warmup: u32,
    measure: u32,
) {
    let archetypes = [
        BodyArchetype::AridDesert,
        BodyArchetype::Oceanic,
        BodyArchetype::Glacial,
        BodyArchetype::GasGiant,
    ];
    if tick < warmup {
        let idx = system.find_planet_by_archetype(archetypes[0]);
        apply_body_orbit_to_ant_swoop(system, BodyKind::Planet, idx, state, 0.0);
        return;
    }
    let m = tick - warmup;
    let seg_len = (measure / 4).max(1);
    let seg_idx = (m / seg_len).min(3) as usize;
    let local_t = m - (seg_idx as u32) * seg_len;
    let u = (local_t as f64 / seg_len.saturating_sub(1).max(1) as f64).clamp(0.0, 1.0);
    let idx = system.find_planet_by_archetype(archetypes[seg_idx]);
    apply_body_orbit_to_ant_swoop(system, BodyKind::Planet, idx, state, u);
}

/// Grouped Moon Archetypes Swoop (12_moon_archetypes_swoop):
/// Sweeps RockyVolcanic Moon and Habitable Moon from fast high orbit down to ant level in one benchmark.
fn apply_moon_archetypes_swoop_pose(
    system: &SolarSystem,
    state: &mut EngineState,
    tick: u32,
    warmup: u32,
    measure: u32,
) {
    let archetypes = [BodyArchetype::RockyVolcanic, BodyArchetype::Habitable];
    if tick < warmup {
        let idx = system.find_moon_by_archetype(archetypes[0]);
        apply_body_orbit_to_ant_swoop(system, BodyKind::Moon, idx, state, 0.0);
        return;
    }
    let m = tick - warmup;
    let seg_len = (measure / 2).max(1);
    let seg_idx = (m / seg_len).min(1) as usize;
    let local_t = m - (seg_idx as u32) * seg_len;
    let u = (local_t as f64 / seg_len.saturating_sub(1).max(1) as f64).clamp(0.0, 1.0);
    let idx = system.find_moon_by_archetype(archetypes[seg_idx]);
    apply_body_orbit_to_ant_swoop(system, BodyKind::Moon, idx, state, u);
}

/// Exact WGSL `hash2` mirror so `15_procgen_trees_rocks` locks straight onto a guaranteed spawned tree!
fn wgsl_hash2(ix: i32, iy: i32, seed: u32) -> f32 {
    let mut h = (ix as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((iy as u32).wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(1_274_126_177));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h = h ^ (h >> 16);
    (h as f32) * (1.0 / 4_294_967_295.0)
}

/// Targeted ProcGen Benchmark 13: Macro & Worlds Isolation
/// Clean sunlit orbital inspection of Habitable, AridDesert, Oceanic, and GasGiant macro generation.
fn apply_procgen_macro_orbital_pose(
    system: &SolarSystem,
    state: &mut EngineState,
    tick: u32,
    warmup: u32,
    measure: u32,
) {
    let archetypes = [
        BodyArchetype::Habitable,
        BodyArchetype::AridDesert,
        BodyArchetype::Oceanic,
        BodyArchetype::GasGiant,
    ];
    let (seg_idx, u) = if tick < warmup {
        (0usize, 0.0)
    } else {
        let m = tick - warmup;
        let seg_len = (measure / 4).max(1);
        let seg = (m / seg_len).min(3) as usize;
        let lt = m - (seg as u32) * seg_len;
        (seg, (lt as f64 / seg_len.saturating_sub(1).max(1) as f64).clamp(0.0, 1.0))
    };
    let idx = system.find_planet_by_archetype(archetypes[seg_idx]);
    let p = &system.planets[idx];
    let (_, target_up, sun_dir) = find_sunlit_land_point_on_body(system, BodyKind::Planet, idx, 10.0);
    let horiz_sun = v3_norm(v3_sub(sun_dir, v3_scale(target_up, v3_dot(sun_dir, target_up))));
    let orbit_tang = v3_norm(v3_cross(target_up, horiz_sun));

    // Gently zoom from full-globe view (1.65 R) into mid-orbit regional overview (0.30 R) along sunlit longitude
    let h = p.radius * (1.65 * (0.30 / 1.65_f64).powf(u));
    let arc_theta = -0.32 * (1.0 - u);
    let cur_up = v3_norm(v3_add(
        v3_scale(target_up, arc_theta.cos()),
        v3_scale(orbit_tang, arc_theta.sin()),
    ));
    let pos = v3_add(p.position, v3_scale(cur_up, p.radius + h));
    let look_dir = v3_norm(v3_sub(p.position, pos));
    let up_ref = if cur_up[1].abs() > 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };

    state.position = pos;
    state.orientation = quat_look_at(look_dir, up_ref);
    state.velocity = [0.0, 0.0, 0.0];
    state.player_scale = (h * 0.10).clamp(500.0, 1.5e6);
    state.speed_multiplier = 1.0;
    state.hold_duration = 0.0;
    state.nav_frame = detect_nav_frame(pos, system, NavFrame::Space);
    state.planet_aligned = false;
    state.last_horiz_fwd = look_dir;
    state.surface_distance = h;
}

/// Targeted ProcGen Benchmark 14: Meso Landforms & Nested Biomes Isolation
/// Sweeps 3.2 km -> 220 m over Habitable (lakes/valleys/mountains/biomes) and AridDesert (dunes/canyons).
fn apply_procgen_meso_biomes_pose(
    system: &SolarSystem,
    state: &mut EngineState,
    tick: u32,
    warmup: u32,
    measure: u32,
) {
    let archetypes = [BodyArchetype::Habitable, BodyArchetype::AridDesert];
    let (seg_idx, u) = if tick < warmup {
        (0usize, 0.0)
    } else {
        let m = tick - warmup;
        let seg_len = (measure / 2).max(1);
        let seg = (m / seg_len).min(1) as usize;
        let lt = m - (seg as u32) * seg_len;
        (seg, (lt as f64 / seg_len.saturating_sub(1).max(1) as f64).clamp(0.0, 1.0))
    };
    let idx = system.find_planet_by_archetype(archetypes[seg_idx]);
    let p = &system.planets[idx];
    let (surf_pos, target_up, sun_dir) = find_sunlit_land_point_on_body(system, BodyKind::Planet, idx, 1.0);
    let horiz_sun = v3_norm(v3_sub(sun_dir, v3_scale(target_up, v3_dot(sun_dir, target_up))));
    let side = v3_norm(v3_cross(target_up, horiz_sun));

    // Cruise 2.4 km horizontally across biome transitions while gently descending 2600 m -> 220 m
    let h = 2600.0 * (220.0 / 2600.0_f64).powf(u);
    let cruise_m = (u - 0.5) * 2400.0;
    let base_pt = v3_add(surf_pos, v3_scale(side, cruise_m));
    let cur_up = v3_norm(v3_sub(base_pt, p.position));
    let mut pos = v3_add(base_pt, v3_scale(cur_up, h));
    let sdf_d = evaluate_solar_system_sdf(pos, system, 2.0).distance;
    if sdf_d < h * 0.75 {
        pos = v3_add(pos, v3_scale(cur_up, h * 0.75 - sdf_d));
    }
    let look_dir = v3_norm(v3_add(v3_scale(horiz_sun, 0.78), v3_scale(cur_up, -0.62)));

    state.position = pos;
    state.orientation = quat_look_at(look_dir, cur_up);
    state.velocity = [0.0, 0.0, 0.0];
    state.player_scale = (h * 0.05).clamp(10.0, 200.0);
    state.speed_multiplier = 1.0;
    state.hold_duration = 0.0;
    state.nav_frame = detect_nav_frame(pos, system, NavFrame::Space);
    state.planet_aligned = true;
    state.last_horiz_fwd = horiz_sun;
    state.surface_distance = h;
}

/// Targeted ProcGen Benchmark 15: Trees, Branches, Foliage, Boulders & Bushes Isolation
/// Locks directly onto a guaranteed spawned 16m tree cell and approaches 22m -> 5.2m while orbiting 60 deg
/// so tree trunks, closer hierarchical branch emergence, multi-lobe canopies, and clustered rocks are crystal clear.
fn apply_procgen_trees_rocks_pose(
    system: &SolarSystem,
    state: &mut EngineState,
    tick: u32,
    warmup: u32,
    measure: u32,
) {
    let idx = system.find_planet_by_archetype(BodyArchetype::Habitable);
    let planet = &system.planets[idx];
    let (surf_pos, radial_up, sun_dir) = find_sunlit_land_point_on_body(system, BodyKind::Planet, idx, 0.01);
    let rel_surf = v3_sub(surf_pos, planet.position);

    // Find the dominant cube-face axis matching sdf.wgsl `dominant_face_u32`
    let ax = radial_up[0].abs();
    let ay = radial_up[1].abs();
    let az = radial_up[2].abs();
    let face = if ay >= ax && ay >= az {
        0u32
    } else if ax >= az {
        1u32
    } else {
        2u32
    };
    let (base_u, base_v) = match face {
        0 => (rel_surf[0], rel_surf[2]),
        1 => (rel_surf[1], rel_surf[2]),
        _ => (rel_surf[0], rel_surf[1]),
    };
    let cx0 = (base_u / 16.0).floor() as i32;
    let cy0 = (base_v / 16.0).floor() as i32;

    // Pick the strongest guaranteed tree cell within ±3 cells (h > 0.80 guarantees a large lush tree!)
    let mut best_h = -1.0_f32;
    let mut best_cell = (cx0, cy0);
    for dy in -3..=3 {
        for dx in -3..=3 {
            let h = wgsl_hash2(cx0 + dx, cy0 + dy, planet.seed.wrapping_add(1777));
            if h > best_h {
                best_h = h;
                best_cell = (cx0 + dx, cy0 + dy);
            }
        }
    }
    let jx = (wgsl_hash2(best_cell.0, best_cell.1, planet.seed.wrapping_add(1789)) - 0.5) * 3.6;
    let jy = (wgsl_hash2(best_cell.0, best_cell.1, planet.seed.wrapping_add(1801)) - 0.5) * 3.6;
    let tu = (best_cell.0 as f64 + 0.5) * 16.0 + jx as f64;
    let tv = (best_cell.1 as f64 + 0.5) * 16.0 + jy as f64;

    // Reconstruct exact world-space position on the planet surface matching sdf.wgsl cube-face coordinates
    let surf_r = crate::solar_system::v3_len(rel_surf);
    let mut tree_rel = rel_surf;
    for _ in 0..8 {
        match face {
            0 => {
                tree_rel[0] = tu;
                tree_rel[2] = tv;
                let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                tree_rel[1] = if rel_surf[1] >= 0.0 { rem } else { -rem };
            }
            1 => {
                tree_rel[1] = tu;
                tree_rel[2] = tv;
                let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                tree_rel[0] = if rel_surf[0] >= 0.0 { rem } else { -rem };
            }
            _ => {
                tree_rel[0] = tu;
                tree_rel[1] = tv;
                let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                tree_rel[2] = if rel_surf[2] >= 0.0 { rem } else { -rem };
            }
        }
        let cand_base = v3_add(planet.position, tree_rel);
        let d = evaluate_solar_system_sdf(cand_base, system, 0.05).distance;
        if d.abs() < 0.02 {
            break;
        }
        let u_dir = v3_norm(tree_rel);
        tree_rel = v3_add(tree_rel, v3_scale(u_dir, -d));
    }
    let tree_up = v3_norm(tree_rel);
    let tree_base = v3_add(planet.position, tree_rel);

    let u = if tick < warmup {
        0.0
    } else {
        ((tick - warmup) as f64 / measure.saturating_sub(1).max(1) as f64).clamp(0.0, 1.0)
    };
    let horiz_sun = v3_norm(v3_sub(sun_dir, v3_scale(tree_up, v3_dot(sun_dir, tree_up))));
    let side = v3_norm(v3_cross(tree_up, horiz_sun));

    // Approach dead-center on the tree from 15.5 m -> 7.2 m (never clips trunk!) so branches & canopy shine across all frames!
    let dist = 15.5 * (7.2 / 15.5_f64).powf(u);
    let ang = -0.30 + u * 0.75;
    let cam_dir = v3_norm(v3_add(v3_scale(horiz_sun, ang.cos()), v3_scale(side, ang.sin())));
    let cam_h = 3.8 * (1.0 - u) + 2.4 * u;
    let mut pos = v3_add(v3_add(tree_base, v3_scale(cam_dir, dist)), v3_scale(tree_up, cam_h));
    let ground_d = evaluate_solar_system_sdf(pos, system, 0.05).distance;
    if ground_d < 1.4 {
        pos = v3_add(pos, v3_scale(tree_up, 1.4 - ground_d));
    }
    let look_target = v3_add(tree_base, v3_scale(tree_up, 3.2));
    let look_dir = v3_norm(v3_sub(look_target, pos));

    state.position = pos;
    state.orientation = quat_look_at(look_dir, tree_up);
    state.velocity = [0.0, 0.0, 0.0];
    state.player_scale = 1.5;
    state.speed_multiplier = 1.0;
    state.hold_duration = 0.0;
    state.nav_frame = detect_nav_frame(pos, system, NavFrame::Space);
    state.planet_aligned = true;
    state.last_horiz_fwd = look_dir;
    state.surface_distance = cam_h;
}

fn apply_procgen_mangrove_pose(
    system: &SolarSystem,
    state: &mut EngineState,
    tick: u32,
    warmup: u32,
    measure: u32,
) {
    let idx = system.find_planet_by_archetype(BodyArchetype::Habitable);
    let planet = &system.planets[idx];
    let star = &system.stars[0];
    let to_star = v3_norm(v3_sub(star.position, planet.position));
    let up_ref = if to_star[1].abs() > 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let tangent = v3_norm(v3_cross(to_star, up_ref));
    let bitangent = v3_norm(v3_cross(to_star, tangent));

    // Find a sunlit, FLAT tropical coastal shoreline point (sea_alt in [0.3, 4.0] m, |y| < 0.42, low slope).
    let mut best_up = to_star;
    let mut best_score = f64::NEG_INFINITY;
    for k in 0..256 {
        let lon = ((k % 32) as f64 / 31.0 - 0.5) * 1.6;
        let lat_b = ((k / 32) as f64 / 7.0 - 0.5) * 0.65;
        let cand = v3_norm(v3_add(
            v3_add(v3_scale(to_star, lon.cos()), v3_scale(tangent, lon.sin())),
            v3_scale(bitangent, lat_b),
        ));
        if cand[1].abs() > 0.44 {
            continue;
        }
        let rel = v3_scale(cand, planet.radius);
        let disp = crate::solar_system::evaluate_terrain_displacement(
            rel,
            planet.radius,
            planet.max_terrain_height,
            planet.terrain_roughness as f64,
            &planet.climate,
            planet.seed,
            1.0,
        );
        let above = disp - planet.climate.ocean_level_m;
        if above < -0.5 || above > 6.5 {
            continue;
        }
        // Check local slope so we land on a gentle estuarine beach, never a steep cliffside
        let t1 = v3_norm(v3_cross(cand, up_ref));
        let t2 = v3_norm(v3_cross(cand, t1));
        let d1 = crate::solar_system::evaluate_terrain_displacement(
            v3_scale(v3_norm(v3_add(rel, v3_scale(t1, 16.0))), planet.radius),
            planet.radius, planet.max_terrain_height, planet.terrain_roughness as f64, &planet.climate, planet.seed, 1.0,
        );
        let d2 = crate::solar_system::evaluate_terrain_displacement(
            v3_scale(v3_norm(v3_add(rel, v3_scale(t2, 16.0))), planet.radius),
            planet.radius, planet.max_terrain_height, planet.terrain_roughness as f64, &planet.climate, planet.seed, 1.0,
        );
        let slope = ((d1 - disp).abs().max((d2 - disp).abs()) / 16.0).min(2.0);
        // Prefer gentle coastal marsh elevation ~2.0 m above sea level with flat beach slope
        let score = 1000.0 - (above - 2.0).abs() * 90.0 - slope * 1800.0 - cand[1].abs() * 180.0;
        if score > best_score {
            best_score = score;
            best_up = cand;
        }
    }

    // Refine onto the actual planet terrain surface
    let mut rel_surf = v3_scale(best_up, planet.radius + planet.climate.ocean_level_m + 2.2);
    for _ in 0..8 {
        let d = evaluate_solar_system_sdf(v3_add(planet.position, rel_surf), system, 0.1).distance;
        if d.abs() < 0.05 { break; }
        rel_surf = v3_add(rel_surf, v3_scale(v3_norm(rel_surf), -d));
    }
    let radial_up = v3_norm(rel_surf);
    let sun_dir = v3_norm(v3_sub(star.position, v3_add(planet.position, rel_surf)));

    // Mirror sdf.wgsl `dominant_face_u32` so cell (cx, cy) matches the GPU shader bit-for-bit
    let (ax, ay, az) = (radial_up[0].abs(), radial_up[1].abs(), radial_up[2].abs());
    let face = if ay >= ax && ay >= az { 0u32 } else if ax >= az { 1u32 } else { 2u32 };
    let (base_u, base_v) = match face {
        0 => (rel_surf[0], rel_surf[2]),
        1 => (rel_surf[1], rel_surf[2]),
        _ => (rel_surf[0], rel_surf[1]),
    };
    let cx0 = (base_u / 16.0).floor() as i32;
    let cy0 = (base_v / 16.0).floor() as i32;

    // Pick the strongest guaranteed mangrove cell within ±4 cells whose terrain is near sea level
    let surf_r = crate::solar_system::v3_len(rel_surf);
    let mut best_h = -1.0_f32;
    let mut best_rel = rel_surf;
    for dy in -4..=4 {
        for dx in -4..=4 {
            let cx = cx0 + dx;
            let cy = cy0 + dy;
            let h = wgsl_hash2(cx, cy, planet.seed.wrapping_add(3137));
            if h <= 0.50 || h <= best_h {
                continue;
            }
            let jx = (wgsl_hash2(cx, cy, planet.seed.wrapping_add(3163)) - 0.5) * 4.4;
            let jy = (wgsl_hash2(cx, cy, planet.seed.wrapping_add(3181)) - 0.5) * 4.4;
            let tu = (cx as f64 + 0.5) * 16.0 + jx as f64;
            let tv = (cy as f64 + 0.5) * 16.0 + jy as f64;
            let mut obj_rel = rel_surf;
            for _ in 0..8 {
                match face {
                    0 => {
                        obj_rel[0] = tu; obj_rel[2] = tv;
                        let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                        obj_rel[1] = if rel_surf[1] >= 0.0 { rem } else { -rem };
                    }
                    1 => {
                        obj_rel[1] = tu; obj_rel[2] = tv;
                        let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                        obj_rel[0] = if rel_surf[0] >= 0.0 { rem } else { -rem };
                    }
                    _ => {
                        obj_rel[0] = tu; obj_rel[1] = tv;
                        let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                        obj_rel[2] = if rel_surf[2] >= 0.0 { rem } else { -rem };
                    }
                }
                let d = evaluate_solar_system_sdf(v3_add(planet.position, obj_rel), system, 0.05).distance;
                if d.abs() < 0.02 { break; }
                obj_rel = v3_add(obj_rel, v3_scale(v3_norm(obj_rel), -d));
            }
            let obj_alt = crate::solar_system::v3_len(obj_rel) - planet.radius - planet.climate.ocean_level_m;
            if (-0.6..=6.0).contains(&obj_alt) {
                best_h = h;
                best_rel = obj_rel;
            }
        }
    }

    let obj_up = v3_norm(best_rel);
    let obj_base = v3_add(planet.position, best_rel);
    let u = if tick < warmup {
        0.0
    } else {
        ((tick - warmup) as f64 / measure.saturating_sub(1).max(1) as f64).clamp(0.0, 1.0)
    };
    // Logarithmic 4-tier hero ladder: 38 m (grove + coast) -> 16 m (arched prop roots & crown) -> 8.5 m (close roots & shells)
    let dist = 38.0 * (8.5 / 38.0_f64).powf(u);
    let ang = -0.35 + u * 0.85;
    let horiz_sun = v3_norm(v3_sub(sun_dir, v3_scale(obj_up, v3_dot(sun_dir, obj_up))));
    let side = v3_norm(v3_cross(obj_up, horiz_sun));
    let cam_dir = v3_norm(v3_add(v3_scale(horiz_sun, ang.cos()), v3_scale(side, ang.sin())));

    let cam_h = (dist * 0.28).clamp(2.4, 12.0);
    let mut pos = v3_add(v3_add(obj_base, v3_scale(cam_dir, dist)), v3_scale(obj_up, cam_h));
    let ground_d = evaluate_solar_system_sdf(pos, system, 0.02).distance;
    if ground_d < 2.2 {
        pos = v3_add(pos, v3_scale(obj_up, 2.2 - ground_d));
    }
    let aim_h = 2.6 * (1.0 - u) + 1.45 * u;
    let look_target = v3_add(obj_base, v3_scale(obj_up, aim_h));
    let look_dir = v3_norm(v3_sub(look_target, pos));

    state.position = pos;
    state.orientation = quat_look_at(look_dir, obj_up);
    state.velocity = [0.0, 0.0, 0.0];
    state.player_scale = (dist * 0.12).clamp(0.08, 18.0);
    state.speed_multiplier = 1.0;
    state.hold_duration = 0.0;
    state.nav_frame = detect_nav_frame(pos, system, NavFrame::Space);
    state.planet_aligned = true;
    state.last_horiz_fwd = look_dir;
    state.surface_distance = cam_h;
}

fn apply_procgen_basalt_pose(
    system: &SolarSystem,
    state: &mut EngineState,
    tick: u32,
    warmup: u32,
    measure: u32,
) {
    // Target a sunlit rocky coastal basalt zone (above sea level 1..15 m, low-to-moderate slope)
    let idx = system.find_planet_by_archetype(BodyArchetype::Habitable);
    let planet = &system.planets[idx];
    let star = &system.stars[0];
    let to_star = v3_norm(v3_sub(star.position, planet.position));
    let up_ref = if to_star[1].abs() > 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let tangent = v3_norm(v3_cross(to_star, up_ref));
    let bitangent = v3_norm(v3_cross(to_star, tangent));

    let mut best_up = to_star;
    let mut best_score = f64::NEG_INFINITY;
    for k in 0..256 {
        let lon = ((k % 32) as f64 / 31.0 - 0.5) * 1.6;
        let lat_b = ((k / 32) as f64 / 7.0 - 0.5) * 0.65;
        let cand = v3_norm(v3_add(
            v3_add(v3_scale(to_star, lon.cos()), v3_scale(tangent, lon.sin())),
            v3_scale(bitangent, lat_b),
        ));
        let rel = v3_scale(cand, planet.radius);
        let disp = crate::solar_system::evaluate_terrain_displacement(
            rel, planet.radius, planet.max_terrain_height, planet.terrain_roughness as f64, &planet.climate, planet.seed, 1.0,
        );
        let above = disp - planet.climate.ocean_level_m;
        if above < 0.5 || above > 15.0 {
            continue;
        }
        let t1 = v3_norm(v3_cross(cand, up_ref));
        let t2 = v3_norm(v3_cross(cand, t1));
        let d1 = crate::solar_system::evaluate_terrain_displacement(
            v3_scale(v3_norm(v3_add(rel, v3_scale(t1, 16.0))), planet.radius),
            planet.radius, planet.max_terrain_height, planet.terrain_roughness as f64, &planet.climate, planet.seed, 1.0,
        );
        let d2 = crate::solar_system::evaluate_terrain_displacement(
            v3_scale(v3_norm(v3_add(rel, v3_scale(t2, 16.0))), planet.radius),
            planet.radius, planet.max_terrain_height, planet.terrain_roughness as f64, &planet.climate, planet.seed, 1.0,
        );
        let slope = ((d1 - disp).abs().max((d2 - disp).abs()) / 16.0).min(2.0);
        let score = 1000.0 - (above - 6.5).abs() * 55.0 - slope * 1500.0;
        if score > best_score {
            best_score = score;
            best_up = cand;
        }
    }

    let mut rel_surf = v3_scale(best_up, planet.radius + planet.climate.ocean_level_m + 6.5);
    for _ in 0..8 {
        let d = evaluate_solar_system_sdf(v3_add(planet.position, rel_surf), system, 0.1).distance;
        if d.abs() < 0.05 { break; }
        rel_surf = v3_add(rel_surf, v3_scale(v3_norm(rel_surf), -d));
    }
    let radial_up = v3_norm(rel_surf);
    let sun_dir = v3_norm(v3_sub(star.position, v3_add(planet.position, rel_surf)));

    let (ax, ay, az) = (radial_up[0].abs(), radial_up[1].abs(), radial_up[2].abs());
    let face = if ay >= ax && ay >= az { 0u32 } else if ax >= az { 1u32 } else { 2u32 };
    let (base_u, base_v) = match face {
        0 => (rel_surf[0], rel_surf[2]),
        1 => (rel_surf[1], rel_surf[2]),
        _ => (rel_surf[0], rel_surf[1]),
    };
    let cx0 = (base_u / 16.0).floor() as i32;
    let cy0 = (base_v / 16.0).floor() as i32;

    // Pick strongest guaranteed columnar basalt cell (seed + 4127, h > 0.62)
    let surf_r = crate::solar_system::v3_len(rel_surf);
    let mut best_h = -1.0_f32;
    let mut best_rel = rel_surf;
    for dy in -5..=5 {
        for dx in -5..=5 {
            let cx = cx0 + dx;
            let cy = cy0 + dy;
            let h = wgsl_hash2(cx, cy, planet.seed.wrapping_add(4127));
            if h <= 0.62 || h <= best_h { continue; }
            let jx = (wgsl_hash2(cx, cy, planet.seed.wrapping_add(4139)) - 0.5) * 3.0;
            let jy = (wgsl_hash2(cx, cy, planet.seed.wrapping_add(4153)) - 0.5) * 3.0;
            let tu = (cx as f64 + 0.5) * 16.0 + jx as f64;
            let tv = (cy as f64 + 0.5) * 16.0 + jy as f64;
            let mut obj_rel = rel_surf;
            for _ in 0..8 {
                match face {
                    0 => {
                        obj_rel[0] = tu; obj_rel[2] = tv;
                        let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                        obj_rel[1] = if rel_surf[1] >= 0.0 { rem } else { -rem };
                    }
                    1 => {
                        obj_rel[1] = tu; obj_rel[2] = tv;
                        let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                        obj_rel[0] = if rel_surf[0] >= 0.0 { rem } else { -rem };
                    }
                    _ => {
                        obj_rel[0] = tu; obj_rel[1] = tv;
                        let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                        obj_rel[2] = if rel_surf[2] >= 0.0 { rem } else { -rem };
                    }
                }
                let d = evaluate_solar_system_sdf(v3_add(planet.position, obj_rel), system, 0.05).distance;
                if d.abs() < 0.02 { break; }
                obj_rel = v3_add(obj_rel, v3_scale(v3_norm(obj_rel), -d));
            }
            let obj_alt = crate::solar_system::v3_len(obj_rel) - planet.radius - planet.climate.ocean_level_m;
            if (-0.8..=17.0).contains(&obj_alt) {
                best_h = h;
                best_rel = obj_rel;
            }
        }
    }

    let obj_up = v3_norm(best_rel);
    let obj_base = v3_add(planet.position, best_rel);
    let u = if tick < warmup {
        0.0
    } else {
        ((tick - warmup) as f64 / measure.saturating_sub(1).max(1) as f64).clamp(0.0, 1.0)
    };
    let dist = 28.0 * (12.5 / 28.0_f64).powf(u);
    let ang = -0.25 + u * 0.65;
    let horiz_sun = v3_norm(v3_sub(sun_dir, v3_scale(obj_up, v3_dot(sun_dir, obj_up))));
    let side = v3_norm(v3_cross(obj_up, horiz_sun));
    let cam_dir = v3_norm(v3_add(v3_scale(horiz_sun, ang.cos()), v3_scale(side, ang.sin())));

    let cam_h = (dist * 0.42).clamp(6.8, 13.5);
    let mut pos = v3_add(v3_add(obj_base, v3_scale(cam_dir, dist)), v3_scale(obj_up, cam_h));
    let ground_d = evaluate_solar_system_sdf(pos, system, 0.02).distance;
    if ground_d < 6.5 {
        pos = v3_add(pos, v3_scale(obj_up, 6.5 - ground_d));
    }
    let look_target = v3_add(obj_base, v3_scale(obj_up, 1.8));
    let look_dir = v3_norm(v3_sub(look_target, pos));

    state.position = pos;
    state.orientation = quat_look_at(look_dir, obj_up);
    state.velocity = [0.0, 0.0, 0.0];
    state.player_scale = (dist * 0.12).clamp(0.08, 18.0);
    state.speed_multiplier = 1.0;
    state.hold_duration = 0.0;
    state.nav_frame = detect_nav_frame(pos, system, NavFrame::Space);
    state.planet_aligned = true;
    state.last_horiz_fwd = look_dir;
    state.surface_distance = cam_h;
}

fn apply_procgen_volcanic_pose(
    system: &SolarSystem,
    state: &mut EngineState,
    tick: u32,
    warmup: u32,
    measure: u32,
) {
    let idx = system.find_planet_by_archetype(BodyArchetype::RockyVolcanic);
    let planet = &system.planets[idx];
    let (surf_pos, radial_up, sun_dir) = find_sunlit_land_point_on_body(system, BodyKind::Planet, idx, 0.05);
    let rel_surf = v3_sub(surf_pos, planet.position);

    let (ax, ay, az) = (radial_up[0].abs(), radial_up[1].abs(), radial_up[2].abs());
    let face = if ay >= ax && ay >= az { 0u32 } else if ax >= az { 1u32 } else { 2u32 };
    let (base_u, base_v) = match face {
        0 => (rel_surf[0], rel_surf[2]),
        1 => (rel_surf[1], rel_surf[2]),
        _ => (rel_surf[0], rel_surf[1]),
    };
    let cx0 = (base_u / 16.0).floor() as i32;
    let cy0 = (base_v / 16.0).floor() as i32;

    // Pick strongest guaranteed fumarole cell (seed + 5119, h > 0.56)
    let surf_r = crate::solar_system::v3_len(rel_surf);
    let mut best_h = -1.0_f32;
    let mut best_rel = rel_surf;
    for dy in -4..=4 {
        for dx in -4..=4 {
            let cx = cx0 + dx;
            let cy = cy0 + dy;
            let h = wgsl_hash2(cx, cy, planet.seed.wrapping_add(5119));
            if h <= 0.56 || h <= best_h { continue; }
            let jx = (wgsl_hash2(cx, cy, planet.seed.wrapping_add(5147)) - 0.5) * 4.0;
            let jy = (wgsl_hash2(cx, cy, planet.seed.wrapping_add(5167)) - 0.5) * 4.0;
            let tu = (cx as f64 + 0.5) * 16.0 + jx as f64;
            let tv = (cy as f64 + 0.5) * 16.0 + jy as f64;
            let mut obj_rel = rel_surf;
            for _ in 0..8 {
                match face {
                    0 => {
                        obj_rel[0] = tu; obj_rel[2] = tv;
                        let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                        obj_rel[1] = if rel_surf[1] >= 0.0 { rem } else { -rem };
                    }
                    1 => {
                        obj_rel[1] = tu; obj_rel[2] = tv;
                        let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                        obj_rel[0] = if rel_surf[0] >= 0.0 { rem } else { -rem };
                    }
                    _ => {
                        obj_rel[0] = tu; obj_rel[1] = tv;
                        let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                        obj_rel[2] = if rel_surf[2] >= 0.0 { rem } else { -rem };
                    }
                }
                let d = evaluate_solar_system_sdf(v3_add(planet.position, obj_rel), system, 0.05).distance;
                if d.abs() < 0.02 { break; }
                obj_rel = v3_add(obj_rel, v3_scale(v3_norm(obj_rel), -d));
            }
            best_h = h;
            best_rel = obj_rel;
        }
    }

    let obj_up = v3_norm(best_rel);
    let obj_base = v3_add(planet.position, best_rel);
    let u = if tick < warmup {
        0.0
    } else {
        ((tick - warmup) as f64 / measure.saturating_sub(1).max(1) as f64).clamp(0.0, 1.0)
    };
    let dist = 30.0 * (7.5 / 30.0_f64).powf(u);
    let ang = -0.35 + u * 0.75;
    let horiz_sun = v3_norm(v3_sub(sun_dir, v3_scale(obj_up, v3_dot(sun_dir, obj_up))));
    let side = v3_norm(v3_cross(obj_up, horiz_sun));
    let cam_dir = v3_norm(v3_add(v3_scale(horiz_sun, ang.cos()), v3_scale(side, ang.sin())));

    let cam_h = (dist * 0.42).clamp(3.8, 12.5);
    let mut pos = v3_add(v3_add(obj_base, v3_scale(cam_dir, dist)), v3_scale(obj_up, cam_h));
    let ground_d = evaluate_solar_system_sdf(pos, system, 0.02).distance;
    if ground_d < 3.2 {
        pos = v3_add(pos, v3_scale(obj_up, 3.2 - ground_d));
    }
    let look_target = v3_add(obj_base, v3_scale(obj_up, 2.0));
    let look_dir = v3_norm(v3_sub(look_target, pos));

    state.position = pos;
    state.orientation = quat_look_at(look_dir, obj_up);
    state.velocity = [0.0, 0.0, 0.0];
    state.player_scale = (dist * 0.12).clamp(0.08, 18.0);
    state.speed_multiplier = 1.0;
    state.hold_duration = 0.0;
    state.nav_frame = detect_nav_frame(pos, system, NavFrame::Space);
    state.planet_aligned = true;
    state.last_horiz_fwd = look_dir;
    state.surface_distance = cam_h;
}

fn apply_procgen_canyon_pose(
    system: &SolarSystem,
    state: &mut EngineState,
    tick: u32,
    warmup: u32,
    measure: u32,
) {
    let idx = system.find_planet_by_archetype(BodyArchetype::AridDesert);
    let planet = &system.planets[idx];
    let (surf_pos, radial_up, sun_dir) = find_sunlit_land_point_on_body(system, BodyKind::Planet, idx, 0.05);
    let rel_surf = v3_sub(surf_pos, planet.position);

    let (ax, ay, az) = (radial_up[0].abs(), radial_up[1].abs(), radial_up[2].abs());
    let face = if ay >= ax && ay >= az { 0u32 } else if ax >= az { 1u32 } else { 2u32 };
    let (base_u, base_v) = match face {
        0 => (rel_surf[0], rel_surf[2]),
        1 => (rel_surf[1], rel_surf[2]),
        _ => (rel_surf[0], rel_surf[1]),
    };
    let cx0 = (base_u / 16.0).floor() as i32;
    let cy0 = (base_v / 16.0).floor() as i32;

    let surf_r = crate::solar_system::v3_len(rel_surf);
    let mut best_h = -1.0_f32;
    let mut best_rel = rel_surf;
    for dy in -4..=4 {
        for dx in -4..=4 {
            let cx = cx0 + dx;
            let cy = cy0 + dy;
            let h = wgsl_hash2(cx, cy, planet.seed.wrapping_add(6121));
            if h <= 0.72 || h <= best_h { continue; }
            let jx = (wgsl_hash2(cx, cy, planet.seed.wrapping_add(6143)) - 0.5) * 4.2;
            let jy = (wgsl_hash2(cx, cy, planet.seed.wrapping_add(6163)) - 0.5) * 4.2;
            let tu = (cx as f64 + 0.5) * 16.0 + jx as f64;
            let tv = (cy as f64 + 0.5) * 16.0 + jy as f64;
            let mut obj_rel = rel_surf;
            for _ in 0..8 {
                match face {
                    0 => {
                        obj_rel[0] = tu; obj_rel[2] = tv;
                        let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                        obj_rel[1] = if rel_surf[1] >= 0.0 { rem } else { -rem };
                    }
                    1 => {
                        obj_rel[1] = tu; obj_rel[2] = tv;
                        let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                        obj_rel[0] = if rel_surf[0] >= 0.0 { rem } else { -rem };
                    }
                    _ => {
                        obj_rel[0] = tu; obj_rel[1] = tv;
                        let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                        obj_rel[2] = if rel_surf[2] >= 0.0 { rem } else { -rem };
                    }
                }
                let d = evaluate_solar_system_sdf(v3_add(planet.position, obj_rel), system, 0.05).distance;
                if d.abs() < 0.02 { break; }
                obj_rel = v3_add(obj_rel, v3_scale(v3_norm(obj_rel), -d));
            }
            best_h = h;
            best_rel = obj_rel;
        }
    }

    let obj_up = v3_norm(best_rel);
    let obj_base = v3_add(planet.position, best_rel);
    let u = if tick < warmup {
        0.0
    } else {
        ((tick - warmup) as f64 / measure.saturating_sub(1).max(1) as f64).clamp(0.0, 1.0)
    };
    let dist = 34.0 * (8.5 / 34.0_f64).powf(u);
    let ang = -0.35 + u * 0.80;
    let horiz_sun = v3_norm(v3_sub(sun_dir, v3_scale(obj_up, v3_dot(sun_dir, obj_up))));
    let side = v3_norm(v3_cross(obj_up, horiz_sun));
    let cam_dir = v3_norm(v3_add(v3_scale(horiz_sun, ang.cos()), v3_scale(side, ang.sin())));

    let cam_h = (dist * 0.36).clamp(3.6, 12.0);
    let mut pos = v3_add(v3_add(obj_base, v3_scale(cam_dir, dist)), v3_scale(obj_up, cam_h));
    let ground_d = evaluate_solar_system_sdf(pos, system, 0.02).distance;
    if ground_d < 3.0 {
        pos = v3_add(pos, v3_scale(obj_up, 3.0 - ground_d));
    }
    let look_target = v3_add(obj_base, v3_scale(obj_up, 3.2));
    let look_dir = v3_norm(v3_sub(look_target, pos));

    state.position = pos;
    state.orientation = quat_look_at(look_dir, obj_up);
    state.velocity = [0.0, 0.0, 0.0];
    state.player_scale = (dist * 0.12).clamp(0.08, 18.0);
    state.speed_multiplier = 1.0;
    state.hold_duration = 0.0;
    state.nav_frame = detect_nav_frame(pos, system, NavFrame::Space);
    state.planet_aligned = true;
    state.last_horiz_fwd = look_dir;
    state.surface_distance = cam_h;
}

fn apply_procgen_glacial_pose(
    system: &SolarSystem,
    state: &mut EngineState,
    tick: u32,
    warmup: u32,
    measure: u32,
) {
    let idx = system.find_planet_by_archetype(BodyArchetype::Glacial);
    let planet = &system.planets[idx];
    let (surf_pos, radial_up, sun_dir) = find_sunlit_land_point_on_body(system, BodyKind::Planet, idx, 0.05);
    let rel_surf = v3_sub(surf_pos, planet.position);

    let (ax, ay, az) = (radial_up[0].abs(), radial_up[1].abs(), radial_up[2].abs());
    let face = if ay >= ax && ay >= az { 0u32 } else if ax >= az { 1u32 } else { 2u32 };
    let (base_u, base_v) = match face {
        0 => (rel_surf[0], rel_surf[2]),
        1 => (rel_surf[1], rel_surf[2]),
        _ => (rel_surf[0], rel_surf[1]),
    };
    let cx0 = (base_u / 16.0).floor() as i32;
    let cy0 = (base_v / 16.0).floor() as i32;

    let surf_r = crate::solar_system::v3_len(rel_surf);
    let mut best_h = -1.0_f32;
    let mut best_rel = rel_surf;
    for dy in -4..=4 {
        for dx in -4..=4 {
            let cx = cx0 + dx;
            let cy = cy0 + dy;
            let h = wgsl_hash2(cx, cy, planet.seed.wrapping_add(7121));
            if h <= 0.68 || h <= best_h { continue; }
            let jx = (wgsl_hash2(cx, cy, planet.seed.wrapping_add(7147)) - 0.5) * 4.0;
            let jy = (wgsl_hash2(cx, cy, planet.seed.wrapping_add(7159)) - 0.5) * 4.0;
            let tu = (cx as f64 + 0.5) * 16.0 + jx as f64;
            let tv = (cy as f64 + 0.5) * 16.0 + jy as f64;
            let mut obj_rel = rel_surf;
            for _ in 0..8 {
                match face {
                    0 => {
                        obj_rel[0] = tu; obj_rel[2] = tv;
                        let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                        obj_rel[1] = if rel_surf[1] >= 0.0 { rem } else { -rem };
                    }
                    1 => {
                        obj_rel[1] = tu; obj_rel[2] = tv;
                        let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                        obj_rel[0] = if rel_surf[0] >= 0.0 { rem } else { -rem };
                    }
                    _ => {
                        obj_rel[0] = tu; obj_rel[1] = tv;
                        let rem = (surf_r * surf_r - tu * tu - tv * tv).max(1.0).sqrt();
                        obj_rel[2] = if rel_surf[2] >= 0.0 { rem } else { -rem };
                    }
                }
                let d = evaluate_solar_system_sdf(v3_add(planet.position, obj_rel), system, 0.05).distance;
                if d.abs() < 0.02 { break; }
                obj_rel = v3_add(obj_rel, v3_scale(v3_norm(obj_rel), -d));
            }
            best_h = h;
            best_rel = obj_rel;
        }
    }

    let obj_up = v3_norm(best_rel);
    let obj_base = v3_add(planet.position, best_rel);
    let u = if tick < warmup {
        0.0
    } else {
        ((tick - warmup) as f64 / measure.saturating_sub(1).max(1) as f64).clamp(0.0, 1.0)
    };
    let dist = 36.0 * (12.0 / 36.0_f64).powf(u);
    let ang = -0.25 + u * 0.60;
    let horiz_sun = v3_norm(v3_sub(sun_dir, v3_scale(obj_up, v3_dot(sun_dir, obj_up))));
    let side = v3_norm(v3_cross(obj_up, horiz_sun));
    let cam_dir = v3_norm(v3_add(v3_scale(horiz_sun, ang.cos()), v3_scale(side, ang.sin())));

    let cam_h = (dist * 0.36).clamp(3.6, 12.0);
    let mut pos = v3_add(v3_add(obj_base, v3_scale(cam_dir, dist)), v3_scale(obj_up, cam_h));
    let ground_d = evaluate_solar_system_sdf(pos, system, 0.02).distance;
    if ground_d < 3.0 {
        pos = v3_add(pos, v3_scale(obj_up, 3.0 - ground_d));
    }
    let look_target = v3_add(obj_base, v3_scale(obj_up, 2.8));
    let look_dir = v3_norm(v3_sub(look_target, pos));

    state.position = pos;
    state.orientation = quat_look_at(look_dir, obj_up);
    state.velocity = [0.0, 0.0, 0.0];
    state.player_scale = (dist * 0.12).clamp(0.08, 18.0);
    state.speed_multiplier = 1.0;
    state.hold_duration = 0.0;
    state.nav_frame = detect_nav_frame(pos, system, NavFrame::Space);
    state.planet_aligned = true;
    state.last_horiz_fwd = look_dir;
    state.surface_distance = cam_h;
}

/// Targeted ProcGen Benchmark 16: Micro Ground, Grass, Stones & Sand Grains Isolation
/// Descends cleanly from 1.8 m down to 0.11 m looking at 34 deg across cobbles, leaves/pinecones,
/// pebbles/acorns, pellets, grass blades, gravel, and coarse sand grains.
fn apply_procgen_micro_ground_pose(
    system: &SolarSystem,
    state: &mut EngineState,
    tick: u32,
    warmup: u32,
    measure: u32,
) {
    let (surf_pos, radial_up, horiz_sun) = find_ant_surface_target(system);
    let side = v3_norm(v3_cross(radial_up, horiz_sun));
    let u = if tick < warmup {
        0.0
    } else {
        ((tick - warmup) as f64 / measure.saturating_sub(1).max(1) as f64).clamp(0.0, 1.0)
    };
    let h = 1.80 * (0.16 / 1.80_f64).powf(u);
    let drift = u * 0.45;
    let base_pt = v3_add(surf_pos, v3_scale(side, drift));
    let d_base = evaluate_solar_system_sdf(base_pt, system, 0.002).distance;
    let pos = v3_add(base_pt, v3_scale(radial_up, h - d_base));
    let look_dir = v3_norm(v3_add(v3_scale(horiz_sun, 0.83), v3_scale(radial_up, -0.56)));

    state.position = pos;
    state.orientation = quat_look_at(look_dir, radial_up);
    state.velocity = [0.0, 0.0, 0.0];
    state.player_scale = (h * 0.05).clamp(0.004, 0.25);
    state.speed_multiplier = 1.0;
    state.hold_duration = 0.0;
    state.nav_frame = detect_nav_frame(pos, system, NavFrame::Space);
    state.planet_aligned = true;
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
    let base_surface_pos = v3_sub(base.position, v3_scale(radial_up, 26.0));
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

    pub fn start(&mut self, scenarios: Vec<DemoScenarioId>, state: &mut EngineState, system: &mut SolarSystem, clipmap: &mut ClipmapManager) {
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
        system: &mut SolarSystem,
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
        system: &mut SolarSystem,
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
        system: &mut SolarSystem,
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
        let g_rails = avg(|s| s.gpu.propagate_rails_ms);
        let g_rm = avg(|s| s.gpu.raymarch_ms);
        let g_sp = avg(|s| s.gpu.subpixel_ms);
        let g_bh = avg(|s| s.gpu.bloom_h_ms);
        let g_bv = avg(|s| s.gpu.bloom_v_ms);
        let g_comp = avg(|s| s.gpu.composite_ms);

        let top_gpu = if gpu_ok {
            let gpu_stages = [
                ("update_pointers", g_ptr),
                ("bake_bricks", g_bake),
                ("propagate_rails", g_rails),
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
            gpu_propagate_rails_avg_ms: g_rails,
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
        let mut sys = SolarSystem::generate(DEFAULT_SEED);
        let mut st = EngineState::from_system_surface(&sys);
        let mut cm = ClipmapManager::new();
        let mut runner = BenchmarkRunner::new();
        runner.start(
            vec![DemoScenarioId::SpaceLook, DemoScenarioId::PlanetLookAnt],
            &mut st,
            &mut sys,
            &mut cm,
        );
        assert!(runner.active);

        let mut finished = false;
        let mut inp = InputState::default();
        for _ in 0..200 {
            let (sc, _) = (
                DemoScenarioId::SpaceToAntDescent,
                runner.step_active(0.016, &mut st, &mut inp, &mut sys),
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
            if runner.record_frame(t, &mut st, &mut sys, &mut cm, 960, 427) {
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
