//! Feature-gated per-stage CPU/GPU profiler and deterministic 6-scenario performance demo suite.
//! Compiled ONLY under `#[cfg(feature = "debug_vis")]` — completely stripped from production builds.

use serde::{Deserialize, Serialize};

use crate::clipmap::ClipmapManager;
use crate::solar_system::{
    SolarSystem, evaluate_solar_system_sdf, planet_surface_spawn, quat_basis, quat_look_at,
    solar_system_spawn, v3_add, v3_dot, v3_norm, v3_scale, v3_sub,
};
use crate::state::{EngineState, InputState};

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

// --- Deterministic 6-Scenario Performance Demo Suite ---

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum DemoScenarioId {
    SurfaceColdStream,
    SurfaceCachedSteady,
    SurfaceFastFlight,
    AntScaleMicroDetail,
    NarrowFovZoom,
    SolarSystemOrbit,
}

pub const ALL_SCENARIOS: [DemoScenarioId; 6] = [
    DemoScenarioId::SurfaceColdStream,
    DemoScenarioId::SurfaceCachedSteady,
    DemoScenarioId::SurfaceFastFlight,
    DemoScenarioId::AntScaleMicroDetail,
    DemoScenarioId::NarrowFovZoom,
    DemoScenarioId::SolarSystemOrbit,
];

impl DemoScenarioId {
    pub fn slug(self) -> &'static str {
        match self {
            Self::SurfaceColdStream => "01_surface_cold_stream",
            Self::SurfaceCachedSteady => "02_surface_cached_steady",
            Self::SurfaceFastFlight => "03_surface_fast_flight",
            Self::AntScaleMicroDetail => "04_ant_scale_grit",
            Self::NarrowFovZoom => "05_narrow_fov_35deg",
            Self::SolarSystemOrbit => "06_solar_system_orbit",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::SurfaceColdStream => "1. Surface Cold Stream (75°)",
            Self::SurfaceCachedSteady => "2. Surface Cached Steady",
            Self::SurfaceFastFlight => "3. Surface Fast Flight (32x)",
            Self::AntScaleMicroDetail => "4. Ant-Scale 4mm Grit",
            Self::NarrowFovZoom => "5. Telephoto Zoom (35° FOV)",
            Self::SolarSystemOrbit => "6. Solar System Orbit",
        }
    }

    pub fn warmup_frames(self) -> u32 {
        match self {
            Self::SurfaceColdStream => 2,
            Self::SurfaceCachedSteady => 75,
            Self::SurfaceFastFlight => 25,
            Self::AntScaleMicroDetail => 35,
            Self::NarrowFovZoom => 30,
            Self::SolarSystemOrbit => 15,
        }
    }

    pub fn measure_frames(self) -> u32 {
        match self {
            Self::SurfaceColdStream => 50,
            Self::SurfaceCachedSteady => 50,
            Self::SurfaceFastFlight => 50,
            Self::AntScaleMicroDetail => 50,
            Self::NarrowFovZoom => 50,
            Self::SolarSystemOrbit => 50,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetricSummary {
    pub avg_ms: f32,
    pub p50_ms: f32,
    pub p95_ms: f32,
    pub max_ms: f32,
}

fn summarize(values: &[f32]) -> MetricSummary {
    if values.is_empty() {
        return MetricSummary {
            avg_ms: 0.0,
            p50_ms: 0.0,
            p95_ms: 0.0,
            max_ms: 0.0,
        };
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let sum: f32 = sorted.iter().sum();
    let p50 = sorted[(n - 1) * 50 / 100];
    let p95 = sorted[(n - 1) * 95 / 100];
    MetricSummary {
        avg_ms: sum / (n as f32),
        p50_ms: p50,
        p95_ms: p95,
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

fn setup_ant_scale_pose(system: &SolarSystem, state: &mut EngineState) {
    let base = planet_surface_spawn(system);
    let planet = &system.planets[1.min(system.planets.len() - 1)];
    let star = &system.stars[0];
    let radial_up = v3_norm(v3_sub(base.position, planet.position));
    let sun_dir = v3_norm(v3_sub(star.position, planet.position));

    // Binary search exact terrain height along radial_up at 1mm voxel spacing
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
    let mut pos = v3_add(planet.position, v3_scale(radial_up, hi + 0.05));
    for _ in 0..6 {
        let d = evaluate_solar_system_sdf(pos, system, 0.001).distance;
        if (0.03..=0.09).contains(&d) {
            break;
        }
        pos = v3_add(pos, v3_scale(radial_up, 0.045 - d));
    }
    let horiz_sun = v3_norm(v3_sub(sun_dir, v3_scale(radial_up, v3_dot(sun_dir, radial_up))));
    let look_dir = v3_norm(v3_add(v3_scale(horiz_sun, 0.90), v3_scale(radial_up, -0.38)));

    state.position = pos;
    state.orientation = quat_look_at(look_dir, radial_up);
    state.velocity = [0.0, 0.0, 0.0];
    state.player_scale = 0.004; // 4 mm ant-scale
    state.speed_multiplier = 1.0;
    state.hold_duration = 0.0;
    state.planet_aligned = true;
    state.last_horiz_fwd = quat_basis(state.orientation).forward;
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
        let sc = self.queue[self.current_idx];
        state.noclip = false;
        state.set_fov_deg(75.0);
        match sc {
            DemoScenarioId::SurfaceColdStream => {
                state.jump_to_planet_surface(system);
                clipmap.reset_all();
            }
            DemoScenarioId::SurfaceCachedSteady => {
                state.jump_to_planet_surface(system);
                clipmap.reset_all();
            }
            DemoScenarioId::SurfaceFastFlight => {
                state.jump_to_planet_surface(system);
                state.speed_multiplier = 32.0; // ~320 m/s fast globe flight
                clipmap.reset_all();
            }
            DemoScenarioId::AntScaleMicroDetail => {
                setup_ant_scale_pose(system, state);
                clipmap.reset_all();
            }
            DemoScenarioId::NarrowFovZoom => {
                state.jump_to_planet_surface(system);
                state.set_fov_deg(35.0);
                clipmap.reset_all();
            }
            DemoScenarioId::SolarSystemOrbit => {
                let spawn = solar_system_spawn(system);
                state.position = spawn.position;
                state.orientation = spawn.orientation;
                state.velocity = [0.0, 0.0, 0.0];
                state.player_scale = spawn.player_scale;
                state.speed_multiplier = 1.0;
                clipmap.reset_all();
            }
        }
    }

    /// Generates deterministic synthetic movement/look input for the active demo scenario.
    pub fn drive_input(&self, input: &mut InputState) {
        input.clear_keys();
        if !self.active {
            return;
        }
        let sc = self.queue[self.current_idx];
        match sc {
            DemoScenarioId::SurfaceColdStream => {}
            DemoScenarioId::SurfaceCachedSteady => {
                if self.frame_in_scenario >= sc.warmup_frames() {
                    input.look_dx = 0.008; // Gentle smooth horizon pan across cached bricks
                }
            }
            DemoScenarioId::SurfaceFastFlight => {
                input.forward = true;
            }
            DemoScenarioId::AntScaleMicroDetail => {
                if self.frame_in_scenario >= sc.warmup_frames() {
                    input.look_dx = 0.006;
                }
            }
            DemoScenarioId::NarrowFovZoom => {
                if self.frame_in_scenario >= sc.warmup_frames() {
                    input.look_dx = 0.005;
                }
            }
            DemoScenarioId::SolarSystemOrbit => {
                input.look_dx = 0.007;
            }
        }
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
        assert_eq!(s.max_ms, 100.0);
    }

    #[test]
    fn benchmark_runner_executes_all_scenarios_and_serializes_json() {
        let sys = SolarSystem::generate(DEFAULT_SEED);
        let mut st = EngineState::from_system_surface(&sys);
        let mut cm = ClipmapManager::new();
        let mut runner = BenchmarkRunner::new();
        runner.start(vec![DemoScenarioId::SurfaceColdStream, DemoScenarioId::AntScaleMicroDetail], &mut st, &sys, &mut cm);
        assert!(runner.active);

        let mut finished = false;
        let mut inp = InputState::default();
        for _ in 0..200 {
            runner.drive_input(&mut inp);
            st.step(&mut inp, 0.016, &sys);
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
        assert!(json.contains("01_surface_cold_stream"));
        assert!(json.contains("04_ant_scale_grit"));
    }
}
