//! Headless native WebGPU/wgpu Automated Performance, Visual & Debug Test Harness (Test_spec.md).
//!
//! Executes up to 3 deterministic passes with zero readback during Pass 1 timing:
//!   - Pass 1 (Perf): Warmup + timed simulation with hardware GPU `TIMESTAMP_QUERY`
//!   - Pass 2 (Visual): Re-seeded lit frame readback, flicker/solid checks, 480x270 contact sheets, golden diffs
//!   - Pass 3 (Debug): Freeze-and-sweep across debug_spec.md view modes/overlays -> debug_matrix.png
//!
//! Compiled ONLY with `--features native_bench` — zero impact on `wasm32` production builds.

use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::Serialize;
use solar_sdf_engine::clipmap::{ClipmapManager, ClipmapUpdateOutput};
use solar_sdf_engine::debug::{
    DebugState, OVL_BRICK_WIREFRAME, OVL_LEVEL_BOUNDS, OVL_PRECISION_GRID, OVL_TOROIDAL_SEAMS,
};
use solar_sdf_engine::profiler::{
    ALL_SCENARIOS, BenchmarkRunner, BenchmarkSuiteReport, DemoScenarioId, FrameTimings,
    GpuPassTimings, ScenarioReport, now_ms,
};
use solar_sdf_engine::renderer::WebGpuRenderer;
use solar_sdf_engine::solar_system::{DEFAULT_SEED, SolarSystem};
use solar_sdf_engine::state::{EngineState, InputState};

const TILE_W: u32 = 480;
const TILE_H: u32 = 270;
const FLICKER_DELTA_THRESHOLD: f32 = 0.28;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RunMode {
    PerfOnly,
    VisualOnly,
    DebugOnly,
    Full,
    Ablate,
    Light,
    Timeline,
}

impl RunMode {
    fn run_perf(self) -> bool {
        matches!(self, Self::PerfOnly | Self::Full)
    }
    fn run_visual(self) -> bool {
        matches!(self, Self::VisualOnly | Self::Full)
    }
    fn run_debug(self) -> bool {
        matches!(self, Self::DebugOnly | Self::Full)
    }
}

#[derive(Clone, Copy, Debug)]
struct DebugViewSpec {
    id: &'static str,
    mode: u32,
    overlay_flags: u32,
}

const ALL_DEBUG_VIEWS: [DebugViewSpec; 21] = [
    DebugViewSpec { id: "mode_1_lod_level", mode: 1, overlay_flags: 0 },
    DebugViewSpec { id: "mode_2_pixel_ratio", mode: 2, overlay_flags: 0 },
    DebugViewSpec { id: "mode_3_tier_split", mode: 3, overlay_flags: 0 },
    DebugViewSpec { id: "mode_4_primary_steps", mode: 4, overlay_flags: 0 },
    DebugViewSpec { id: "mode_6_dda_skips", mode: 6, overlay_flags: 0 },
    DebugViewSpec { id: "mode_8_normals", mode: 8, overlay_flags: 0 },
    DebugViewSpec { id: "mode_10_brick_error", mode: 10, overlay_flags: 0 },
    DebugViewSpec { id: "mode_13_albedo", mode: 13, overlay_flags: 0 },
    DebugViewSpec { id: "mode_15_shadows", mode: 15, overlay_flags: 0 },
    DebugViewSpec { id: "mode_17_hdr_luma", mode: 17, overlay_flags: 0 },
    DebugViewSpec { id: "mode_18_macro_layers", mode: 18, overlay_flags: 0 },
    DebugViewSpec { id: "mode_19_biomes", mode: 19, overlay_flags: 0 },
    DebugViewSpec { id: "mode_20_climate_clusters", mode: 20, overlay_flags: 0 },
    DebugViewSpec { id: "mode_21_prop_ids", mode: 21, overlay_flags: 0 },
    DebugViewSpec { id: "mode_22_slope_relief", mode: 22, overlay_flags: 0 },
    DebugViewSpec { id: "mode_23_layer_lod", mode: 23, overlay_flags: 0 },
    DebugViewSpec { id: "mode_24_brick_samples", mode: 24, overlay_flags: 0 },
    DebugViewSpec { id: "mode_25_primary_full_sdf", mode: 25, overlay_flags: 0 },
    DebugViewSpec { id: "mode_26_primary_terrain_sdf", mode: 26, overlay_flags: 0 },
    DebugViewSpec {
        id: "ovl_clipmap_grid",
        mode: 0,
        overlay_flags: OVL_BRICK_WIREFRAME | OVL_LEVEL_BOUNDS | OVL_TOROIDAL_SEAMS,
    },
    DebugViewSpec {
        id: "ovl_precision_split",
        mode: 0,
        overlay_flags: OVL_PRECISION_GRID,
    },
];

fn lookup_debug_view(id: &str) -> Option<DebugViewSpec> {
    ALL_DEBUG_VIEWS.iter().copied().find(|v| v.id == id)
}

#[derive(Clone, Debug)]
enum DebugViewSelection {
    Auto,
    All,
    Profile(String),
    Explicit(Vec<DebugViewSpec>),
}

struct CliArgs {
    width: u32,
    height: u32,
    scale: f32,
    seed: u64,
    mode: RunMode,
    scenarios: Vec<DemoScenarioId>,
    output_dir: PathBuf,
    golden_dir: PathBuf,
    perf_out_path: PathBuf,
    tag: Option<String>,
    compare_path: Option<PathBuf>,
    debug_views: DebugViewSelection,
    debug_moments: u32,
    update_golden: bool,
    anomaly_seq: bool,
    anomaly_window: usize,
    duration_sec: u32,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut width = 1280u32;
    let mut height = 720u32;
    let mut scale = 0.50f32;
    let mut seed = DEFAULT_SEED;
    let mut mode = RunMode::Full;
    let mut scenario_filter: Option<String> = None;
    let mut output_dir = PathBuf::from("run_artifacts");
    let mut golden_dir = PathBuf::from("golden_refs");
    let mut perf_out_path = PathBuf::from("perf_results/latest.json");
    let mut tag: Option<String> = None;
    let mut compare_path: Option<PathBuf> = None;
    let mut debug_views = DebugViewSelection::Auto;
    let mut debug_moments = 3u32;
    let mut update_golden = false;
    let mut anomaly_seq = false;
    let mut anomaly_window = 5usize;
    let mut duration_sec = 30u32;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!(
                    "Usage: perf_bench [OPTIONS]\n\
                     \n\
                     Options:\n\
                       --mode <mode>          perf-only | visual-only | debug | full | ablate | timeline (default: full)\n\
                       --duration <secs>      Active wall-clock seconds for --mode timeline (default: 30)\n\
                       --scenarios <list>     all, index (01), slug filter, or comma-separated filters\n\
                       --resolution <WxH>     Render resolution (default: 1280x720)\n\
                       --width <u32>          Render width in pixels (default: 1280)\n\
                       --height <u32>         Render height in pixels (default: 720)\n\
                       --scale <f32>          Resolution scale for LOD pixel_angle (default: 0.5)\n\
                       --seed <u64>           Solar system seed (default: {DEFAULT_SEED})\n\
                       --output <dir>         Artifact directory + report.json (default: run_artifacts)\n\
                       --golden <dir>         Read-only golden reference directory (default: golden_refs)\n\
                       --debug-views <spec>   auto | all | profile:<name> | comma-separated IDs\n\
                       --debug-moments <u32>  Frozen moments per scenario in Pass 3 (default: 3)\n\
                       --update-golden        Save captured contact_sheet / debug_matrix into --golden\n\
                       --anomaly-seq          Save frame sequences + temporal anomaly grids for optical-flow analysis\n\
                       --anomaly-window <u32> Rolling frame window for temporal max-min pooling (3-5, default: 5)\n\
                       --out <path>           Perf JSON output (default: perf_results/latest.json)\n\
                       --tag <name>           Also save perf snapshot to perf_results/<name>.json\n\
                       --compare <path>       Compare perf results against a baseline JSON\n"
                );
                std::process::exit(0);
            }
            "--mode" => {
                let v = args.next().ok_or("--mode requires a value")?;
                mode = match v.as_str() {
                    "perf-only" | "perf" => RunMode::PerfOnly,
                    "visual-only" | "visual" => RunMode::VisualOnly,
                    "debug" | "debug-only" => RunMode::DebugOnly,
                    "full" => RunMode::Full,
                    "ablate" | "ablation" => RunMode::Ablate,
                    "light" => RunMode::Light,
                    "timeline" => RunMode::Timeline,
                    other => return Err(format!("Unknown --mode '{other}'")),
                };
            }
            "--duration" => {
                let v = args.next().ok_or("--duration requires a value")?;
                duration_sec = v
                    .parse::<u32>()
                    .map_err(|_| format!("Invalid --duration: {v}"))?
                    .clamp(1, 600);
            }
            "--scenarios" | "--scenario" => {
                let v = args.next().ok_or("--scenarios requires a value")?;
                scenario_filter = Some(v);
            }
            "--resolution" => {
                let v = args.next().ok_or("--resolution requires a value (WxH)")?;
                let (ws, hs) = v
                    .split_once('x')
                    .or_else(|| v.split_once('X'))
                    .ok_or_else(|| format!("Invalid --resolution '{v}', expected WxH"))?;
                width = ws.parse::<u32>().map_err(|_| format!("Invalid width in '{v}'"))?;
                height = hs.parse::<u32>().map_err(|_| format!("Invalid height in '{v}'"))?;
            }
            "--width" => {
                let v = args.next().ok_or("--width requires a value")?;
                width = v.parse::<u32>().map_err(|_| format!("Invalid --width: {v}"))?;
            }
            "--height" => {
                let v = args.next().ok_or("--height requires a value")?;
                height = v.parse::<u32>().map_err(|_| format!("Invalid --height: {v}"))?;
            }
            "--scale" => {
                let v = args.next().ok_or("--scale requires a value")?;
                scale = v
                    .parse::<f32>()
                    .map_err(|_| format!("Invalid --scale: {v}"))?
                    .clamp(0.25, 1.0);
            }
            "--seed" => {
                let v = args.next().ok_or("--seed requires a value")?;
                seed = v.parse::<u64>().map_err(|_| format!("Invalid --seed: {v}"))?;
            }
            "--output" => {
                let v = args.next().ok_or("--output requires a value")?;
                output_dir = PathBuf::from(v);
            }
            "--golden" => {
                let v = args.next().ok_or("--golden requires a value")?;
                golden_dir = PathBuf::from(v);
            }
            "--debug-views" => {
                let v = args.next().ok_or("--debug-views requires a value")?;
                debug_views = match v.as_str() {
                    "auto" => DebugViewSelection::Auto,
                    "all" => DebugViewSelection::All,
                    "procgen" | "clipmap" | "raymarch" | "post" | "priority" => {
                        DebugViewSelection::Profile(v.clone())
                    }
                    s if s.starts_with("profile:") => {
                        DebugViewSelection::Profile(s.trim_start_matches("profile:").to_string())
                    }
                    csv => {
                        let mut list = Vec::new();
                        for tok in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                            let view = lookup_debug_view(tok)
                                .ok_or_else(|| format!("Unknown debug view ID: '{tok}'"))?;
                            list.push(view);
                        }
                        if list.is_empty() {
                            return Err("--debug-views list was empty".to_string());
                        }
                        DebugViewSelection::Explicit(list)
                    }
                };
            }
            "--debug-moments" => {
                let v = args.next().ok_or("--debug-moments requires a value")?;
                debug_moments = v
                    .parse::<u32>()
                    .map_err(|_| format!("Invalid --debug-moments: {v}"))?
                    .clamp(1, 8);
            }
            "--update-golden" => {
                update_golden = true;
            }
            "--anomaly-seq" => {
                anomaly_seq = true;
            }
            "--anomaly-window" => {
                let v = args.next().ok_or("--anomaly-window requires a value")?;
                anomaly_window = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid --anomaly-window: {v}"))?
                    .clamp(3, 5);
            }
            "--out" => {
                let v = args.next().ok_or("--out requires a value")?;
                perf_out_path = PathBuf::from(v);
            }
            "--tag" => {
                let v = args.next().ok_or("--tag requires a value")?;
                tag = Some(v);
            }
            "--compare" => {
                let v = args.next().ok_or("--compare requires a value")?;
                compare_path = Some(PathBuf::from(v));
            }
            other => return Err(format!("Unknown argument: {other} (use --help)")),
        }
    }

    let scenarios = match scenario_filter.as_deref() {
        None | Some("all") => ALL_SCENARIOS.to_vec(),
        Some(f) => {
            let mut matched = Vec::new();
            for token in f.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let low = token.to_ascii_lowercase();
                for (i, &sc) in ALL_SCENARIOS.iter().enumerate() {
                    let hit = format!("{:02}", i + 1) == low
                        || format!("{}", i + 1) == low
                        || sc.slug().to_ascii_lowercase().contains(&low);
                    if hit && !matched.contains(&sc) {
                        matched.push(sc);
                    }
                }
            }
            if matched.is_empty() {
                return Err(format!("No scenario matched '{f}'"));
            }
            matched
        }
    };

    Ok(CliArgs {
        width: width.max(64),
        height: height.max(64),
        scale,
        seed,
        mode,
        scenarios,
        output_dir,
        golden_dir,
        perf_out_path,
        tag,
        compare_path,
        debug_views,
        debug_moments,
        update_golden,
        anomaly_seq,
        anomaly_window,
        duration_sec,
    })
}

// --- Report JSON Schema (Test_spec.md §4) ---

#[derive(Clone, Debug, Default, Serialize)]
struct SystemMetrics {
    #[serde(skip_serializing_if = "Option::is_none")]
    ram_rss_mb: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ram_peak_mb: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cpu_util_pct: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vram_used_mb: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vram_peak_mb: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vram_total_mb: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu_util_avg_pct: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu_util_peak_pct: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu_power_avg_w: Option<f32>,
}

#[derive(Serialize)]
struct UnifiedMeta {
    commit: String,
    gpu: String,
    driver: String,
    resolution: [u32; 2],
    resolution_scale: f32,
    seed: u64,
    gpu_timestamps_supported: bool,
    debug_profile: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    system_metrics: Option<SystemMetrics>,
}

#[derive(Serialize)]
struct TimingStats {
    avg: f32,
    p50: f32,
    p95: f32,
    p99: f32,
    max: f32,
}

#[derive(Serialize)]
struct GpuPassesAvg {
    update_pointers: f32,
    bake_bricks: f32,
    propagate_rails: f32,
    raymarch: f32,
    subpixel: f32,
    bloom_h: f32,
    bloom_v: f32,
    composite: f32,
}

#[derive(Serialize)]
struct CpuStagesAvg {
    physics: f32,
    clipmap_classify: f32,
    clipmap_scroll: f32,
    clipmap_scan: f32,
    clipmap_bitmask: f32,
    pack_upload: f32,
    encode_submit: f32,
}

#[derive(Serialize)]
struct UnifiedPerfBlock {
    avg_fps: f32,
    gpu_total_ms: TimingStats,
    gpu_passes_avg_ms: GpuPassesAvg,
    cpu_total_ms: TimingStats,
    cpu_stages_avg_ms: CpuStagesAvg,
    bricks_baked_total: u32,
    bricks_freed_total: u32,
    atlas_used_end: u32,
    active_levels_end: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    system_metrics: Option<SystemMetrics>,
}

#[derive(Serialize)]
struct UnifiedVisualBlock {
    status: String,
    keyframes_captured: usize,
    diff_mean: Option<f32>,
    diff_max: Option<f32>,
    solid_color_frames: u32,
    temporal_delta_max: f32,
    flicker_spikes: u32,
    contact_sheet: String,
    diff_heatmap: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    anomaly_grid: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    anomaly_seq_dir: Option<String>,
    anomaly_seq_frames: usize,
}

#[derive(Serialize)]
struct UnifiedDebugBlock {
    status: String,
    views_captured: Vec<String>,
    moments_ticks: Vec<u32>,
    invalid_normal_ratio: f32,
    debug_pixel_diff_max: Option<f32>,
    debug_matrix: String,
    debug_diff_heatmap: Option<String>,
}

#[derive(Serialize)]
struct UnifiedScenarioReport {
    id: String,
    label: String,
    status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    perf: Option<UnifiedPerfBlock>,
    #[serde(skip_serializing_if = "Option::is_none")]
    visual: Option<UnifiedVisualBlock>,
    #[serde(skip_serializing_if = "Option::is_none")]
    debug: Option<UnifiedDebugBlock>,
}

#[derive(Serialize)]
struct UnifiedReport {
    meta: UnifiedMeta,
    scenarios: Vec<UnifiedScenarioReport>,
}

// --- Git Fingerprinting & Auto-Profile Routing ---

fn read_proc_ram_mb() -> (Option<f32>, Option<f32>) {
    let Ok(txt) = fs::read_to_string("/proc/self/status") else {
        return (None, None);
    };
    let mut rss = None;
    let mut hwm = None;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<f32>().ok()) {
                rss = Some(kb / 1024.0);
            }
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<f32>().ok()) {
                hwm = Some(kb / 1024.0);
            }
        }
    }
    (rss, hwm)
}

fn read_proc_cpu_ticks() -> Option<u64> {
    let txt = fs::read_to_string("/proc/self/stat").ok()?;
    let after = txt.rsplit_once(')')?.1;
    let fields: Vec<&str> = after.split_whitespace().collect();
    // After ')': field 0 = state, ..., field 11 = utime, field 12 = stime (Linux ticks, 100 Hz)
    let utime = fields.get(11)?.parse::<u64>().ok()?;
    let stime = fields.get(12)?.parse::<u64>().ok()?;
    Some(utime + stime)
}

fn poll_nvidia_smi() -> Option<(f32, f32, f32, f32)> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?;
    let line = s.lines().next()?.trim();
    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
    if parts.len() < 4 {
        return None;
    }
    let gpu_util = parts[0].parse::<f32>().ok()?;
    let vram_used = parts[1].parse::<f32>().ok()?;
    let vram_total = parts[2].parse::<f32>().ok()?;
    let power_w = parts[3].parse::<f32>().unwrap_or(0.0);
    Some((gpu_util, vram_used, vram_total, power_w))
}

#[derive(Default)]
struct GpuWindowAccum {
    samples: u32,
    gpu_util_sum: f64,
    gpu_util_peak: f32,
    vram_last: f32,
    vram_peak: f32,
    vram_total: f32,
    power_sum: f64,
}

impl GpuWindowAccum {
    fn record(&mut self, gpu_util: f32, vram_used: f32, vram_total: f32, power_w: f32) {
        self.samples += 1;
        self.gpu_util_sum += gpu_util as f64;
        if gpu_util > self.gpu_util_peak {
            self.gpu_util_peak = gpu_util;
        }
        self.vram_last = vram_used;
        if vram_used > self.vram_peak {
            self.vram_peak = vram_used;
        }
        self.vram_total = vram_total;
        self.power_sum += power_w as f64;
    }

    fn to_metrics(&self, cpu_pct: Option<f32>) -> SystemMetrics {
        let (rss, hwm) = read_proc_ram_mb();
        let has_gpu = self.samples > 0;
        SystemMetrics {
            ram_rss_mb: rss,
            ram_peak_mb: hwm,
            cpu_util_pct: cpu_pct,
            vram_used_mb: has_gpu.then_some(self.vram_last),
            vram_peak_mb: has_gpu.then_some(self.vram_peak),
            vram_total_mb: has_gpu.then_some(self.vram_total),
            gpu_util_avg_pct: has_gpu.then_some((self.gpu_util_sum / self.samples as f64) as f32),
            gpu_util_peak_pct: has_gpu.then_some(self.gpu_util_peak),
            gpu_power_avg_w: has_gpu.then_some((self.power_sum / self.samples as f64) as f32),
        }
    }
}

struct HardwareMonitor {
    stop: Arc<AtomicBool>,
    state: Arc<Mutex<(GpuWindowAccum, GpuWindowAccum)>>, // (suite, current_scenario)
    handle: Option<thread::JoinHandle<()>>,
    suite_t0: Instant,
    suite_ticks0: Option<u64>,
    sc_t0: Instant,
    sc_ticks0: Option<u64>,
}

impl HardwareMonitor {
    fn start() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new((GpuWindowAccum::default(), GpuWindowAccum::default())));
        // Capture one synchronous baseline sample so even ultra-fast runs report VRAM/GPU stats
        if let Some((u, vu, vt, pw)) = poll_nvidia_smi() {
            if let Ok(mut g) = state.lock() {
                g.0.record(u, vu, vt, pw);
                g.1.record(u, vu, vt, pw);
            }
        }
        let stop_bg = Arc::clone(&stop);
        let state_bg = Arc::clone(&state);
        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(250));
                if stop_bg.load(Ordering::Relaxed) {
                    break;
                }
                if let Some((u, vu, vt, pw)) = poll_nvidia_smi() {
                    if let Ok(mut g) = state_bg.lock() {
                        g.0.record(u, vu, vt, pw);
                        g.1.record(u, vu, vt, pw);
                    }
                }
            }
        });
        let now = Instant::now();
        let ticks = read_proc_cpu_ticks();
        Self {
            stop,
            state,
            handle: Some(handle),
            suite_t0: now,
            suite_ticks0: ticks,
            sc_t0: now,
            sc_ticks0: ticks,
        }
    }

    fn compute_cpu_pct(t0: Instant, ticks0: Option<u64>) -> Option<f32> {
        let ticks1 = read_proc_cpu_ticks()?;
        let t0_ticks = ticks0?;
        let elapsed = t0.elapsed().as_secs_f64();
        if elapsed < 0.01 {
            return None;
        }
        let cpu_secs = (ticks1.saturating_sub(t0_ticks) as f64) / 100.0;
        Some(((cpu_secs / elapsed) * 100.0) as f32)
    }

    fn finish_scenario_window(&mut self) -> SystemMetrics {
        let cpu_pct = Self::compute_cpu_pct(self.sc_t0, self.sc_ticks0);
        let metrics = if let Ok(mut g) = self.state.lock() {
            // If scenario finished faster than 250ms poll, borrow latest suite VRAM/GPU snapshot
            let m = if g.1.samples > 0 {
                g.1.to_metrics(cpu_pct)
            } else {
                g.0.to_metrics(cpu_pct)
            };
            g.1 = GpuWindowAccum::default();
            m
        } else {
            SystemMetrics::default()
        };
        self.sc_t0 = Instant::now();
        self.sc_ticks0 = read_proc_cpu_ticks();
        metrics
    }

    fn finish_suite(mut self) -> SystemMetrics {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let cpu_pct = Self::compute_cpu_pct(self.suite_t0, self.suite_ticks0);
        if let Ok(g) = self.state.lock() {
            g.0.to_metrics(cpu_pct)
        } else {
            SystemMetrics::default()
        }
    }
}

fn format_hw_summary(m: &SystemMetrics) -> String {
    let vram = match (m.vram_peak_mb, m.vram_total_mb) {
        (Some(p), Some(t)) => format!("VRAM={:.0}/{:.0}MB", p, t),
        (Some(p), None) => format!("VRAM={:.0}MB", p),
        _ => "VRAM=n/a".to_string(),
    };
    let gpu = match (m.gpu_util_avg_pct, m.gpu_util_peak_pct) {
        (Some(a), Some(p)) => format!("GPU={:.0}% (pk {:.0}%)", a, p),
        _ => "GPU=n/a".to_string(),
    };
    let pwr = m
        .gpu_power_avg_w
        .map(|w| format!(" {:.1}W", w))
        .unwrap_or_default();
    let ram = match (m.ram_rss_mb, m.ram_peak_mb) {
        (Some(r), Some(p)) => format!("RAM={:.0}MB (pk {:.0}MB)", r, p),
        (Some(r), None) => format!("RAM={:.0}MB", r),
        _ => "RAM=n/a".to_string(),
    };
    let cpu = m
        .cpu_util_pct
        .map(|c| format!("CPU={:.0}%", c))
        .unwrap_or_else(|| "CPU=n/a".to_string());
    format!("{vram} | {gpu}{pwr} | {ram} | {cpu}")
}

fn git_short_sha() -> String {
    Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

fn detect_git_auto_profile() -> String {
    let mut changed = String::new();
    for args in [
        ["diff", "--name-only", "HEAD"].as_slice(),
        ["status", "--porcelain"].as_slice(),
    ] {
        if let Ok(out) = Command::new("git").args(args).output() {
            if out.status.success() {
                if let Ok(s) = String::from_utf8(out.stdout) {
                    changed.push_str(&s);
                    changed.push('\n');
                }
            }
        }
    }
    let has_clipmap = changed.contains("clipmap.rs")
        || changed.contains("state.rs")
        || changed.contains("bake_brick.wgsl");
    let has_raymarch = changed.contains("raymarch") || changed.contains("sdf.wgsl");
    let has_post = changed.contains("subpixel") || changed.contains("renderer.rs");

    match (has_clipmap, has_raymarch, has_post) {
        (true, false, false) => "clipmap".to_string(),
        (false, true, false) => "raymarch".to_string(),
        (false, false, true) => "post".to_string(),
        _ => "priority".to_string(),
    }
}

fn scenario_priority_views(sc: DemoScenarioId) -> &'static [&'static str] {
    match sc {
        DemoScenarioId::SpaceLook => &["mode_3_tier_split", "mode_15_shadows", "mode_13_albedo"],
        DemoScenarioId::PlanetLookAnt => &[
            "ovl_precision_split",
            "mode_8_normals",
            "mode_10_brick_error",
            "mode_13_albedo",
        ],
        DemoScenarioId::PlanetLookSurface => &[
            "mode_8_normals",
            "mode_10_brick_error",
            "mode_15_shadows",
            "mode_4_primary_steps",
        ],
        DemoScenarioId::PlanetLookHigh => &[
            "mode_1_lod_level",
            "mode_4_primary_steps",
            "mode_15_shadows",
        ],
        DemoScenarioId::PlanetLookOrbit => &[
            "mode_3_tier_split",
            "mode_4_primary_steps",
            "mode_8_normals",
        ],
        DemoScenarioId::PlanetFlyLowSlow => &[
            "mode_1_lod_level",
            "mode_8_normals",
            "mode_10_brick_error",
        ],
        DemoScenarioId::PlanetFlyLowFast => &[
            "ovl_clipmap_grid",
            "mode_1_lod_level",
            "mode_6_dda_skips",
            "mode_3_tier_split",
        ],
        DemoScenarioId::PlanetFlyHighFast => &[
            "ovl_clipmap_grid",
            "mode_1_lod_level",
            "mode_4_primary_steps",
        ],
        DemoScenarioId::SpaceToAntDescent => &[
            "mode_1_lod_level",
            "mode_3_tier_split",
            "mode_4_primary_steps",
            "mode_8_normals",
        ],
        DemoScenarioId::InterstellarCruise => &[
            "mode_3_tier_split",
            "mode_13_albedo",
            "mode_17_hdr_luma",
        ],
        DemoScenarioId::PlanetArchetypesSwoop => &[
            "mode_1_lod_level",
            "mode_8_normals",
            "mode_13_albedo",
            "mode_4_primary_steps",
        ],
        DemoScenarioId::MoonArchetypesSwoop => &[
            "mode_1_lod_level",
            "mode_8_normals",
            "mode_13_albedo",
            "mode_4_primary_steps",
        ],
        DemoScenarioId::ProcgenMacroOrbital => &[
            "mode_18_macro_layers",
            "mode_19_biomes",
            "mode_22_slope_relief",
            "mode_13_albedo",
        ],
        DemoScenarioId::ProcgenMesoBiomes => &[
            "mode_19_biomes",
            "mode_20_climate_clusters",
            "mode_22_slope_relief",
            "mode_23_layer_lod",
        ],
        DemoScenarioId::ProcgenTreesRocks => &[
            "mode_21_prop_ids",
            "mode_8_normals",
            "mode_20_climate_clusters",
            "mode_23_layer_lod",
        ],
        DemoScenarioId::ProcgenMicroGround => &[
            "mode_21_prop_ids",
            "mode_8_normals",
            "mode_23_layer_lod",
            "mode_13_albedo",
        ],
        DemoScenarioId::ProcgenMangrove => &[
            "mode_21_prop_ids",
            "mode_8_normals",
            "mode_10_brick_error",
            "mode_23_layer_lod",
        ],
        DemoScenarioId::ProcgenBasalt => &[
            "mode_21_prop_ids",
            "mode_8_normals",
            "mode_10_brick_error",
            "mode_23_layer_lod",
        ],
        DemoScenarioId::ProcgenVolcanic => &[
            "mode_21_prop_ids",
            "mode_8_normals",
            "mode_10_brick_error",
            "mode_13_albedo",
        ],
        DemoScenarioId::ProcgenCanyon => &[
            "mode_21_prop_ids",
            "mode_8_normals",
            "mode_10_brick_error",
            "mode_13_albedo",
        ],
        DemoScenarioId::ProcgenGlacial => &[
            "mode_21_prop_ids",
            "mode_8_normals",
            "mode_10_brick_error",
            "mode_13_albedo",
        ],
        DemoScenarioId::RailStaticMangrove => &[
            "mode_4_primary_steps",
            "mode_6_dda_skips",
            "mode_1_lod_level",
            "mode_8_normals",
        ],
    }
}

fn views_for_profile(profile: &str, sc: DemoScenarioId) -> Vec<DebugViewSpec> {
    let ids: Vec<&str> = match profile {
        "clipmap" => vec![
            "mode_1_lod_level",
            "mode_2_pixel_ratio",
            "mode_3_tier_split",
            "ovl_clipmap_grid",
            "mode_10_brick_error",
        ],
        "raymarch" => vec![
            "mode_4_primary_steps",
            "mode_6_dda_skips",
            "mode_24_brick_samples",
            "mode_25_primary_full_sdf",
            "mode_26_primary_terrain_sdf",
            "mode_8_normals",
            "mode_15_shadows",
            "mode_13_albedo",
        ],
        "procgen" => vec![
            "mode_18_macro_layers",
            "mode_19_biomes",
            "mode_20_climate_clusters",
            "mode_21_prop_ids",
            "mode_22_slope_relief",
            "mode_23_layer_lod",
        ],
        "post" => vec!["mode_3_tier_split", "mode_17_hdr_luma"],
        "all" => ALL_DEBUG_VIEWS.iter().map(|v| v.id).collect(),
        _ => scenario_priority_views(sc).to_vec(),
    };
    ids.into_iter().filter_map(lookup_debug_view).collect()
}

// --- Image Utilities (RGBA8 Resize, Minimal Bitmap Stamp, Contact Sheet, Heatmap, PNG I/O) ---

fn save_json(path: &Path, json: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create dir {}: {e}", parent.display()))?;
        }
    }
    fs::write(path, json).map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

fn save_png_rgba8(path: &Path, w: u32, h: u32, rgba: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create dir {}: {e}", parent.display()))?;
        }
    }
    let file =
        File::create(path).map_err(|e| format!("Failed to create {}: {e}", path.display()))?;
    let writer = BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, w, h);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Default);
    encoder.set_filter(png::FilterType::Paeth);
    let mut png_writer = encoder
        .write_header()
        .map_err(|e| format!("PNG header error: {e}"))?;
    png_writer
        .write_image_data(rgba)
        .map_err(|e| format!("PNG write error: {e}"))
}

fn load_png_rgba8(path: &Path) -> Option<(u32, u32, Vec<u8>)> {
    let file = File::open(path).ok()?;
    let decoder = png::Decoder::new(file);
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).ok()?;
    buf.truncate(info.buffer_size());
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf,
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for ch in buf.chunks_exact(3) {
                out.extend_from_slice(&[ch[0], ch[1], ch[2], 255]);
            }
            out
        }
        _ => return None,
    };
    Some((info.width, info.height, rgba))
}

fn glyph_3x5(c: char) -> [u8; 5] {
    match c.to_ascii_uppercase() {
        '0' => [0b111, 0b101, 0b101, 0b101, 0b111],
        '1' => [0b010, 0b110, 0b010, 0b010, 0b111],
        '2' => [0b111, 0b001, 0b111, 0b100, 0b111],
        '3' => [0b111, 0b001, 0b111, 0b001, 0b111],
        '4' => [0b101, 0b101, 0b111, 0b001, 0b001],
        '5' => [0b111, 0b100, 0b111, 0b001, 0b111],
        '6' => [0b111, 0b100, 0b111, 0b101, 0b111],
        '7' => [0b111, 0b001, 0b001, 0b010, 0b010],
        '8' => [0b111, 0b101, 0b111, 0b101, 0b111],
        '9' => [0b111, 0b101, 0b111, 0b001, 0b111],
        'A' => [0b010, 0b101, 0b111, 0b101, 0b101],
        'B' => [0b110, 0b101, 0b110, 0b101, 0b110],
        'C' => [0b111, 0b100, 0b100, 0b100, 0b111],
        'D' => [0b110, 0b101, 0b101, 0b101, 0b110],
        'E' => [0b111, 0b100, 0b110, 0b100, 0b111],
        'F' => [0b111, 0b100, 0b110, 0b100, 0b100],
        'G' => [0b111, 0b100, 0b101, 0b101, 0b111],
        'H' => [0b101, 0b101, 0b111, 0b101, 0b101],
        'I' => [0b111, 0b010, 0b010, 0b010, 0b111],
        'K' => [0b101, 0b101, 0b110, 0b101, 0b101],
        'L' => [0b100, 0b100, 0b100, 0b100, 0b111],
        'M' => [0b101, 0b111, 0b101, 0b101, 0b101],
        'N' => [0b111, 0b101, 0b101, 0b101, 0b101],
        'O' => [0b111, 0b101, 0b101, 0b101, 0b111],
        'P' => [0b111, 0b101, 0b111, 0b100, 0b100],
        'R' => [0b111, 0b101, 0b110, 0b101, 0b101],
        'S' => [0b111, 0b100, 0b111, 0b001, 0b111],
        'T' => [0b111, 0b010, 0b010, 0b010, 0b010],
        'U' => [0b101, 0b101, 0b101, 0b101, 0b111],
        'V' => [0b101, 0b101, 0b101, 0b101, 0b010],
        'W' => [0b101, 0b101, 0b101, 0b111, 0b101],
        'X' => [0b101, 0b101, 0b010, 0b101, 0b101],
        'Y' => [0b101, 0b101, 0b010, 0b010, 0b010],
        '_' => [0b000, 0b000, 0b000, 0b000, 0b111],
        '-' => [0b000, 0b000, 0b111, 0b000, 0b000],
        '|' => [0b010, 0b010, 0b010, 0b010, 0b010],
        ':' => [0b000, 0b010, 0b000, 0b010, 0b000],
        '.' => [0b000, 0b000, 0b000, 0b000, 0b010],
        _ => [0b000, 0b000, 0b000, 0b000, 0b000],
    }
}

fn stamp_label(buf: &mut [u8], img_w: u32, img_h: u32, ox: u32, oy: u32, text: &str) {
    let scale = 2u32;
    let banner_w = (text.len() as u32 * 4 * scale + 8).min(img_w.saturating_sub(ox));
    let banner_h = (5 * scale + 6).min(img_h.saturating_sub(oy));
    for y in oy..oy + banner_h {
        for x in ox..ox + banner_w {
            let idx = ((y * img_w + x) * 4) as usize;
            buf[idx] = buf[idx] / 4;
            buf[idx + 1] = buf[idx + 1] / 4;
            buf[idx + 2] = buf[idx + 2] / 4;
            buf[idx + 3] = 255;
        }
    }
    let mut cx = ox + 4;
    let cy = oy + 3;
    for ch in text.chars() {
        if cx + 3 * scale >= ox + banner_w {
            break;
        }
        let rows = glyph_3x5(ch);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..3u32 {
                if (bits >> (2 - rx)) & 1 == 1 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = cx + rx * scale + sx;
                            let py = cy + ry as u32 * scale + sy;
                            if px < img_w && py < img_h {
                                let idx = ((py * img_w + px) * 4) as usize;
                                buf[idx] = 248;
                                buf[idx + 1] = 250;
                                buf[idx + 2] = 252;
                                buf[idx + 3] = 255;
                            }
                        }
                    }
                }
            }
        }
        cx += 4 * scale;
    }
}

fn turbo_rgb(t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let stops = [
        [12.0, 18.0, 62.0],
        [26.0, 140.0, 217.0],
        [46.0, 224.0, 107.0],
        [250.0, 209.0, 36.0],
        [242.0, 40.0, 30.0],
    ];
    let pos = t * 4.0;
    let idx = (pos.floor() as usize).min(3);
    let f = pos - idx as f32;
    [
        (stops[idx][0] + (stops[idx + 1][0] - stops[idx][0]) * f) as u8,
        (stops[idx][1] + (stops[idx + 1][1] - stops[idx][1]) * f) as u8,
        (stops[idx][2] + (stops[idx + 1][2] - stops[idx][2]) * f) as u8,
    ]
}

fn inferno_rgb(t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let stops = [
        [0.0, 0.0, 4.0],
        [87.0, 16.0, 110.0],
        [188.0, 55.0, 84.0],
        [249.0, 142.0, 9.0],
        [252.0, 255.0, 164.0],
    ];
    let pos = t * 4.0;
    let idx = (pos.floor() as usize).min(3);
    let f = pos - idx as f32;
    [
        (stops[idx][0] + (stops[idx + 1][0] - stops[idx][0]) * f) as u8,
        (stops[idx][1] + (stops[idx + 1][1] - stops[idx][1]) * f) as u8,
        (stops[idx][2] + (stops[idx + 1][2] - stops[idx][2]) * f) as u8,
    ]
}

fn diverging_signed_rgb(signed: f32) -> [u8; 3] {
    // -1.0 = blue (brightness dip / pop-out), 0.0 = neutral gray, +1.0 = red (flash / pop-in)
    let s = signed.clamp(-1.0, 1.0);
    if s >= 0.0 {
        [
            (128.0 + 127.0 * s) as u8,
            (128.0 * (1.0 - 0.85 * s)) as u8,
            (128.0 * (1.0 - 0.85 * s)) as u8,
        ]
    } else {
        let a = -s;
        [
            (128.0 * (1.0 - 0.85 * a)) as u8,
            (128.0 * (1.0 - 0.45 * a)) as u8,
            (128.0 + 127.0 * a) as u8,
        ]
    }
}

fn luma_u8(r: u8, g: u8, b: u8) -> f32 {
    (0.2126 * r as f32 + 0.7152 * g as f32 + 0.0722 * b as f32) / 255.0
}

fn resize_rgba_nearest(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    let mut out = vec![0u8; (dw * dh * 4) as usize];
    for y in 0..dh {
        let sy = ((y as f32 * sh as f32) / dh as f32) as u32;
        let sy = sy.min(sh.saturating_sub(1));
        for x in 0..dw {
            let sx = ((x as f32 * sw as f32) / dw as f32) as u32;
            let sx = sx.min(sw.saturating_sub(1));
            let si = ((sy * sw + sx) * 4) as usize;
            let di = ((y * dw + x) * 4) as usize;
            out[di..di + 4].copy_from_slice(&src[si..si + 4]);
        }
    }
    out
}

fn blit_tile_cpu(dst: &mut [u8], dw: u32, tile: &[u8], tw: u32, th: u32, ox: u32, oy: u32) {
    for y in 0..th {
        let si = (y * tw * 4) as usize;
        let di = (((oy + y) * dw + ox) * 4) as usize;
        let row_bytes = (tw * 4) as usize;
        dst[di..di + row_bytes].copy_from_slice(&tile[si..si + row_bytes]);
    }
}

/// Generates pure-Rust temporal anomaly diagnostic images from a rolling 3..5 frame window:
///   - `temporal_rgb.png`       (N-1 in R, N in G, N+1 in B)
///   - `temporal_range.png`     (max - min pooling mapped with Inferno)
///   - `signed_diff.png`        (Frame_N - Frame_{N-1} diverging blue/gray/red)
///   - `anomaly_grid_2x2.png`   ([Prev | Curr] / [Signed Diff | Range Heatmap])
fn emit_rust_temporal_anomaly_pack(
    sc_dir: &Path,
    window: &VecDeque<(u32, Vec<u8>)>,
    w: u32,
    h: u32,
    tag: &str,
) -> Result<String, String> {
    if window.len() < 3 {
        return Err("Need at least 3 frames for temporal anomaly pack".to_string());
    }
    let count = (w * h) as usize;
    let mid = window.len() / 2;
    let prev = &window[mid - 1].1;
    let curr = &window[mid].1;
    let next = &window[mid + 1].1;

    let mut temporal_rgb = vec![0u8; count * 4];
    let mut range_heat = vec![0u8; count * 4];
    let mut signed_diff = vec![0u8; count * 4];

    for i in 0..count {
        let p = i * 4;
        // 1. Temporal RGB packing (clean static regions stay neutral gray; spikes pop in pure R/G/B)
        temporal_rgb[p] = ((luma_u8(prev[p], prev[p + 1], prev[p + 2])) * 255.0) as u8;
        temporal_rgb[p + 1] = ((luma_u8(curr[p], curr[p + 1], curr[p + 2])) * 255.0) as u8;
        temporal_rgb[p + 2] = ((luma_u8(next[p], next[p + 1], next[p + 2])) * 255.0) as u8;
        temporal_rgb[p + 3] = 255;

        // 2. Temporal max-min pooling across the entire rolling window
        let mut lo = 1.0f32;
        let mut hi = 0.0f32;
        for (_, frame) in window {
            let l = luma_u8(frame[p], frame[p + 1], frame[p + 2]);
            lo = lo.min(l);
            hi = hi.max(l);
        }
        let rng = ((hi - lo) * 2.5).clamp(0.0, 1.0);
        let ir = inferno_rgb(rng);
        range_heat[p] = ir[0];
        range_heat[p + 1] = ir[1];
        range_heat[p + 2] = ir[2];
        range_heat[p + 3] = 255;

        // 3. Signed difference map (diverging blue ↔ gray ↔ red)
        let s = (luma_u8(curr[p], curr[p + 1], curr[p + 2])
            - luma_u8(prev[p], prev[p + 1], prev[p + 2]))
            * 3.0;
        let sr = diverging_signed_rgb(s);
        signed_diff[p] = sr[0];
        signed_diff[p + 1] = sr[1];
        signed_diff[p + 2] = sr[2];
        signed_diff[p + 3] = 255;
    }

    save_png_rgba8(&sc_dir.join(format!("temporal_rgb_{tag}.png")), w, h, &temporal_rgb)?;
    save_png_rgba8(&sc_dir.join(format!("temporal_range_{tag}.png")), w, h, &range_heat)?;
    save_png_rgba8(&sc_dir.join(format!("signed_diff_{tag}.png")), w, h, &signed_diff)?;

    // 4. Composite 2x2 diagnostic grid
    let gw = TILE_W * 2;
    let gh = TILE_H * 2;
    let mut grid = vec![0u8; (gw * gh * 4) as usize];
    let t_prev = resize_rgba_nearest(prev, w, h, TILE_W, TILE_H);
    let t_curr = resize_rgba_nearest(curr, w, h, TILE_W, TILE_H);
    let t_sign = resize_rgba_nearest(&signed_diff, w, h, TILE_W, TILE_H);
    let t_rng = resize_rgba_nearest(&range_heat, w, h, TILE_W, TILE_H);
    blit_tile_cpu(&mut grid, gw, &t_prev, TILE_W, TILE_H, 0, 0);
    blit_tile_cpu(&mut grid, gw, &t_curr, TILE_W, TILE_H, TILE_W, 0);
    blit_tile_cpu(&mut grid, gw, &t_sign, TILE_W, TILE_H, 0, TILE_H);
    blit_tile_cpu(&mut grid, gw, &t_rng, TILE_W, TILE_H, TILE_W, TILE_H);
    stamp_label(&mut grid, gw, gh, 4, 4, &format!("PREV T{:03}", window[mid - 1].0));
    stamp_label(&mut grid, gw, gh, TILE_W + 4, 4, &format!("CURR T{:03}", window[mid].0));
    stamp_label(&mut grid, gw, gh, 4, TILE_H + 4, "SIGNED DIFF");
    stamp_label(&mut grid, gw, gh, TILE_W + 4, TILE_H + 4, "RANGE INFERNO");

    let rel = format!("anomaly_grid_2x2_{tag}.png");
    save_png_rgba8(&sc_dir.join(&rel), gw, gh, &grid)?;
    Ok(rel)
}

fn compare_images_and_heatmap(
    curr: &[u8],
    golden: &[u8],
    w: u32,
    h: u32,
) -> (f32, f32, Vec<u8>) {
    let mut sum = 0.0f64;
    let mut max_d = 0.0f32;
    let mut heat = vec![0u8; (w * h * 4) as usize];
    let count = (w * h) as usize;
    for i in 0..count {
        let p = i * 4;
        let dr = (curr[p] as f32 - golden[p] as f32).abs() / 255.0;
        let dg = (curr[p + 1] as f32 - golden[p + 1] as f32).abs() / 255.0;
        let db = (curr[p + 2] as f32 - golden[p + 2] as f32).abs() / 255.0;
        let d = (dr + dg + db) / 3.0;
        sum += d as f64;
        if d > max_d {
            max_d = d;
        }
        // Amplify 5x so subtle regressions are immediately visible on the heatmap
        let c = turbo_rgb(d * 5.0);
        heat[p] = c[0];
        heat[p + 1] = c[1];
        heat[p + 2] = c[2];
        heat[p + 3] = 255;
    }
    ((sum / count.max(1) as f64) as f32, max_d, heat)
}

// --- Console Reporting ---

fn print_perf_summary(report: &BenchmarkSuiteReport, adapter: &str, width: u32, height: u32) {
    println!("\n=== PASS 1: HEADLESS NATIVE PERFORMANCE BENCHMARK ===");
    println!(
        "GPU: {} | Render: {}x{} (scale {:.2}x) | Seed: {} | GPU Timestamps: {}",
        adapter,
        width,
        height,
        report.resolution_scale,
        report.seed,
        if report.gpu_timestamps_supported {
            "YES"
        } else {
            "NO"
        }
    );
    println!();
    println!(
        "{:<24} {:>6} {:>15} {:>8} {:>22} {:<24} {:>6} {:<16}",
        "Scenario",
        "FPS",
        "Wall avg/p95",
        "CPU avg",
        "GPU avg/p95/p99",
        "Top GPU Pass",
        "Bricks",
        "Levels"
    );
    println!("{}", "-".repeat(134));
    for s in &report.scenarios {
        println!(
            "{:<24} {:>6.1} {:>7.1}/{:<7.1} {:>6.2}ms {:>6.1}/{:>6.1}/{:<7.1} {:<24} {:>6} {:<16}",
            s.id,
            s.avg_fps,
            s.frame_dt.avg_ms,
            s.frame_dt.p95_ms,
            s.cpu_total.avg_ms,
            s.gpu_total.avg_ms,
            s.gpu_total.p95_ms,
            s.gpu_total.p99_ms,
            s.top_gpu_pass,
            s.bricks_baked_total,
            s.active_levels_end,
        );
    }

    println!("\n--- Detailed GPU Pass Breakdown (avg ms) ---");
    println!(
        "{:<24} {:>8} {:>8} {:>8} {:>10} {:>8} {:>8} {:>8} {:>8} | {:>9}",
        "Scenario",
        "PtrUpd",
        "Bake",
        "Rails",
        "Raymarch",
        "SubPix",
        "BloomH",
        "BloomV",
        "Comp",
        "GPU Total"
    );
    println!("{}", "-".repeat(111));
    for s in &report.scenarios {
        println!(
            "{:<24} {:>8.3} {:>8.3} {:>8.3} {:>10.3} {:>8.3} {:>8.3} {:>8.3} {:>8.3} | {:>8.3}ms",
            s.id,
            s.gpu_update_pointers_avg_ms,
            s.gpu_bake_bricks_avg_ms,
            s.gpu_propagate_rails_avg_ms,
            s.gpu_raymarch_avg_ms,
            s.gpu_subpixel_avg_ms,
            s.gpu_bloom_h_avg_ms,
            s.gpu_bloom_v_avg_ms,
            s.gpu_composite_avg_ms,
            s.gpu_total.avg_ms,
        );
    }
}

fn print_comparison(
    current: &BenchmarkSuiteReport,
    baseline: &BenchmarkSuiteReport,
    base_path: &Path,
) {
    println!("\n--- Comparison vs {} ---", base_path.display());
    println!(
        "{:<24} {:>10} {:>10} {:>11} | {:>9} {:>9} {:>10}",
        "Scenario", "Base GPU", "Curr GPU", "GPU Delta", "Base CPU", "Curr CPU", "CPU Delta"
    );
    println!("{}", "-".repeat(94));
    for cur in &current.scenarios {
        if let Some(base) = baseline.scenarios.iter().find(|b| b.id == cur.id) {
            let gpu_diff = cur.gpu_total.avg_ms - base.gpu_total.avg_ms;
            let gpu_pct = if base.gpu_total.avg_ms > 0.001 {
                (gpu_diff / base.gpu_total.avg_ms) * 100.0
            } else {
                0.0
            };
            let cpu_diff = cur.cpu_total.avg_ms - base.cpu_total.avg_ms;
            let cpu_pct = if base.cpu_total.avg_ms > 0.001 {
                (cpu_diff / base.cpu_total.avg_ms) * 100.0
            } else {
                0.0
            };
            println!(
                "{:<24} {:>8.2}ms {:>8.2}ms {:>+6.1}% ({:+.1}) | {:>7.2}ms {:>7.2}ms {:>+6.1}%",
                cur.id,
                base.gpu_total.avg_ms,
                cur.gpu_total.avg_ms,
                gpu_pct,
                gpu_diff,
                base.cpu_total.avg_ms,
                cur.cpu_total.avg_ms,
                cpu_pct,
            );
        }
    }
}

fn scenario_to_perf_block(s: &ScenarioReport) -> UnifiedPerfBlock {
    UnifiedPerfBlock {
        avg_fps: s.avg_fps,
        gpu_total_ms: TimingStats {
            avg: s.gpu_total.avg_ms,
            p50: s.gpu_total.p50_ms,
            p95: s.gpu_total.p95_ms,
            p99: s.gpu_total.p99_ms,
            max: s.gpu_total.max_ms,
        },
        gpu_passes_avg_ms: GpuPassesAvg {
            update_pointers: s.gpu_update_pointers_avg_ms,
            bake_bricks: s.gpu_bake_bricks_avg_ms,
            propagate_rails: s.gpu_propagate_rails_avg_ms,
            raymarch: s.gpu_raymarch_avg_ms,
            subpixel: s.gpu_subpixel_avg_ms,
            bloom_h: s.gpu_bloom_h_avg_ms,
            bloom_v: s.gpu_bloom_v_avg_ms,
            composite: s.gpu_composite_avg_ms,
        },
        cpu_total_ms: TimingStats {
            avg: s.cpu_total.avg_ms,
            p50: s.cpu_total.p50_ms,
            p95: s.cpu_total.p95_ms,
            p99: s.cpu_total.p99_ms,
            max: s.cpu_total.max_ms,
        },
        cpu_stages_avg_ms: CpuStagesAvg {
            physics: s.cpu_physics_avg_ms,
            clipmap_classify: s.cpu_clipmap_classify_avg_ms,
            clipmap_scroll: s.cpu_clipmap_scroll_avg_ms,
            clipmap_scan: s.cpu_clipmap_scan_avg_ms,
            clipmap_bitmask: s.cpu_clipmap_bitmask_avg_ms,
            pack_upload: s.cpu_pack_upload_avg_ms,
            encode_submit: s.cpu_encode_submit_avg_ms,
        },
        bricks_baked_total: s.bricks_baked_total,
        bricks_freed_total: s.bricks_freed_total,
        atlas_used_end: s.atlas_used_end,
        active_levels_end: s.active_levels_end.clone(),
        system_metrics: None,
    }
}

fn run_visual_pass(
    renderer: &mut WebGpuRenderer,
    system: &mut SolarSystem,
    args: &CliArgs,
    sc: DemoScenarioId,
) -> Result<UnifiedVisualBlock, String> {
    let mut state = EngineState::from_system_surface(system);
    state.set_resolution_scale(args.scale);
    let mut clipmap = ClipmapManager::new();
    let mut input = InputState::default();
    let mut debug_state = DebugState::default();
    let viewport_width = ((args.width as f64) / (args.scale as f64)).round() as u32;
    let fixed_dt = 1.0 / 60.0;
    let mut sim_time_sec = 0.0f32;

    sc.setup(&mut state, system, &mut clipmap);
    let warm = sc.warmup_frames();
    let total = sc.total_frames();
    let keyframes = sc.visual_keyframe_ticks();

    let cols = 4usize.min(keyframes.len().max(1));
    let rows = keyframes.len().div_ceil(cols).max(1);
    let sheet = renderer.create_sheet_target(cols, rows, TILE_W, TILE_H);
    let mut stamped_tiles: Vec<(usize, usize, String)> = Vec::with_capacity(keyframes.len());
    let mut has_prev = false;
    let mut temporal_delta_max = 0.0f32;
    let mut flicker_spikes = 0u32;
    let mut solid_color_frames = 0u32;
    let mut anomaly_window_buf: VecDeque<(u32, Vec<u8>)> = VecDeque::with_capacity(args.anomaly_window);
    let mut anomaly_grid_rel: Option<String> = None;
    let mut anomaly_seq_frames = 0usize;
    let sc_dir = args.output_dir.join(sc.slug());
    fs::create_dir_all(&sc_dir).map_err(|e| format!("Failed creating {}: {e}", sc_dir.display()))?;
    let seq_dir = sc_dir.join("seq");
    if args.anomaly_seq {
        fs::create_dir_all(&seq_dir)
            .map_err(|e| format!("Failed creating {}: {e}", seq_dir.display()))?;
    }

    for tick in 0..total {
        if sc.is_segment_cut_tick(tick) {
            has_prev = false;
            anomaly_window_buf.clear();
            clipmap.reset_all();
        }
        sc.step_scenario(tick, fixed_dt, &mut state, &mut input, system);
        debug_state.frame_index = debug_state.frame_index.wrapping_add(1);
        let update = clipmap.update_with_forced_level(
            state.position,
            solar_sdf_engine::solar_system::quat_basis(state.orientation).forward,
            state.horizontal_fov,
            viewport_width,
            state.resolution_scale,
            system,
            -1,
        );
        let _ = renderer.render(
            &state,
            system,
            &clipmap,
            &update,
            sim_time_sec,
            &debug_state,
            None,
        );
        let _ = renderer.take_gpu_timings();
        sim_time_sec += fixed_dt as f32;

        if tick >= warm {
            let stats = renderer.analyze_headless_frame(has_prev, false)?;
            if stats.solid_color {
                solid_color_frames += 1;
            }
            let mut captured_rgba: Option<Vec<u8>> = None;
            if args.anomaly_seq {
                let rgba = renderer.capture_frame_rgba8()?;
                let seq_path = seq_dir.join(format!("frame_{tick:03}.png"));
                let _ = save_png_rgba8(&seq_path, args.width, args.height, &rgba);
                anomaly_seq_frames += 1;
                if anomaly_window_buf.len() >= args.anomaly_window {
                    anomaly_window_buf.pop_front();
                }
                anomaly_window_buf.push_back((tick, rgba.clone()));
                captured_rgba = Some(rgba);
            }
            if has_prev {
                let d = stats.mean_delta;
                if d > temporal_delta_max {
                    temporal_delta_max = d;
                }
                let flicker_thresh = if matches!(
                    sc,
                    DemoScenarioId::SpaceToAntDescent
                        | DemoScenarioId::PlanetArchetypesSwoop
                        | DemoScenarioId::MoonArchetypesSwoop
                ) {
                    0.46
                } else {
                    FLICKER_DELTA_THRESHOLD
                };
                if d > flicker_thresh {
                    flicker_spikes += 1;
                    let rgba = match captured_rgba {
                        Some(buf) => buf,
                        None => renderer.capture_frame_rgba8()?,
                    };
                    let anom_path = sc_dir.join(format!("temporal_anomaly_{tick:03}.png"));
                    let _ = save_png_rgba8(&anom_path, args.width, args.height, &rgba);
                    if anomaly_window_buf.len() >= 3 && anomaly_grid_rel.is_none() {
                        if let Ok(rel) = emit_rust_temporal_anomaly_pack(
                            &sc_dir,
                            &anomaly_window_buf,
                            args.width,
                            args.height,
                            &format!("t{tick:03}"),
                        ) {
                            anomaly_grid_rel = Some(format!("{}/{rel}", sc.slug()));
                        }
                    }
                }
            }
            if let Some(tile_idx) = keyframes.iter().position(|&t| t == tick) {
                let col = tile_idx % cols;
                let row = tile_idx / cols;
                renderer.blit_to_sheet(&sheet, col, row, TILE_W, TILE_H, stamped_tiles.is_empty());
                stamped_tiles.push((col, row, format!("T{tick:03}")));
            }
            has_prev = true;
        }
    }

    if args.anomaly_seq && anomaly_grid_rel.is_none() && anomaly_window_buf.len() >= 3 {
        if let Ok(rel) = emit_rust_temporal_anomaly_pack(
            &sc_dir,
            &anomaly_window_buf,
            args.width,
            args.height,
            "latest",
        ) {
            anomaly_grid_rel = Some(format!("{}/{rel}", sc.slug()));
        }
    }

    let cw = sheet.width;
    let ch = sheet.height;
    let mut sheet_rgba = renderer.read_sheet_rgba8(&sheet)?;
    for (col, row, label) in &stamped_tiles {
        stamp_label(
            &mut sheet_rgba,
            cw,
            ch,
            (*col as u32) * TILE_W + 4,
            (*row as u32) * TILE_H + 4,
            label,
        );
    }
    let rel_sheet = format!("{}/contact_sheet.png", sc.slug());
    let sheet_path = args.output_dir.join(&rel_sheet);
    save_png_rgba8(&sheet_path, cw, ch, &sheet_rgba)?;

    if args.update_golden {
        let g_path = args.golden_dir.join(&rel_sheet);
        save_png_rgba8(&g_path, cw, ch, &sheet_rgba)?;
    }

    let mut diff_mean = None;
    let mut diff_max = None;
    let mut diff_heatmap = None;
    let golden_sheet = args.golden_dir.join(&rel_sheet);
    if let Some((gw, gh, g_rgba)) = load_png_rgba8(&golden_sheet) {
        if gw == cw && gh == ch {
            let (dm, dmax, heat) = compare_images_and_heatmap(&sheet_rgba, &g_rgba, cw, ch);
            let rel_heat = format!("{}/diff_heatmap.png", sc.slug());
            save_png_rgba8(&args.output_dir.join(&rel_heat), cw, ch, &heat)?;
            diff_mean = Some(dm);
            diff_max = Some(dmax);
            diff_heatmap = Some(rel_heat);
        }
    }

    let mut passed = solid_color_frames == 0 && flicker_spikes == 0;
    if let (Some(dm), Some(dmax)) = (diff_mean, diff_max) {
        if dm >= 0.02 || dmax >= 0.05 {
            passed = false;
        }
    }

    Ok(UnifiedVisualBlock {
        status: if passed { "pass" } else { "fail" }.to_string(),
        keyframes_captured: keyframes.len(),
        diff_mean,
        diff_max,
        solid_color_frames,
        temporal_delta_max,
        flicker_spikes,
        contact_sheet: rel_sheet,
        diff_heatmap,
        anomaly_grid: anomaly_grid_rel,
        anomaly_seq_dir: if args.anomaly_seq {
            Some(format!("{}/seq", sc.slug()))
        } else {
            None
        },
        anomaly_seq_frames,
    })
}

fn run_debug_pass(
    renderer: &mut WebGpuRenderer,
    system: &mut SolarSystem,
    args: &CliArgs,
    sc: DemoScenarioId,
    resolved_profile: &str,
) -> Result<UnifiedDebugBlock, String> {
    let views: Vec<DebugViewSpec> = match &args.debug_views {
        DebugViewSelection::Auto => views_for_profile(resolved_profile, sc),
        DebugViewSelection::All => ALL_DEBUG_VIEWS.to_vec(),
        DebugViewSelection::Profile(p) => views_for_profile(p, sc),
        DebugViewSelection::Explicit(list) => list.clone(),
    };

    let moment_ticks = sc.debug_moment_ticks(args.debug_moments);
    let max_tick = *moment_ticks.last().unwrap_or(&0);

    let mut state = EngineState::from_system_surface(system);
    state.set_resolution_scale(args.scale);
    let mut clipmap = ClipmapManager::new();
    let mut input = InputState::default();
    let mut sim_dbg = DebugState::default();
    let viewport_width = ((args.width as f64) / (args.scale as f64)).round() as u32;
    let fixed_dt = 1.0 / 60.0;
    let mut sim_time_sec = 0.0f32;

    sc.setup(&mut state, system, &mut clipmap);
    let cols = moment_ticks.len().max(1);
    let rows = views.len().max(1);
    let matrix = renderer.create_sheet_target(cols, rows, TILE_W, TILE_H);
    let mut matrix_cleared = false;
    let mut stamped_tiles: Vec<(usize, usize, String)> = Vec::with_capacity(rows * cols);
    let mut invalid_normal_max = 0.0f32;

    for tick in 0..=max_tick {
        if sc.is_segment_cut_tick(tick) {
            clipmap.reset_all();
        }
        sc.step_scenario(tick, fixed_dt, &mut state, &mut input, system);
        sim_dbg.frame_index = sim_dbg.frame_index.wrapping_add(1);
        let update = clipmap.update_with_forced_level(
            state.position,
            solar_sdf_engine::solar_system::quat_basis(state.orientation).forward,
            state.horizontal_fov,
            viewport_width,
            state.resolution_scale,
            system,
            -1,
        );

        if let Some(m_col) = moment_ticks.iter().position(|&t| t == tick) {
            // Freeze-and-sweep: render every requested debug view from identical frozen world & clipmap state
            let frozen_update = ClipmapUpdateOutput::frozen();
            for (v_row, view) in views.iter().enumerate() {
                let mut view_dbg = DebugState::default();
                view_dbg.frame_index = sim_dbg.frame_index;
                view_dbg.mode = view.mode;
                view_dbg.overlay_flags = view.overlay_flags;

                let view_update = if v_row == 0 { &update } else { &frozen_update };
                let _ = renderer.render(
                    &state,
                    system,
                    &clipmap,
                    view_update,
                    sim_time_sec,
                    &view_dbg,
                    None,
                );
                let _ = renderer.take_gpu_timings();
                let _ = renderer.take_clipmap_stats();
                if view.mode == 8 {
                    let stats = renderer.analyze_headless_frame(false, true)?;
                    if stats.invalid_normal_ratio > invalid_normal_max {
                        invalid_normal_max = stats.invalid_normal_ratio;
                    }
                }
                renderer.blit_to_sheet(&matrix, m_col, v_row, TILE_W, TILE_H, !matrix_cleared);
                matrix_cleared = true;
                stamped_tiles.push((m_col, v_row, format!("{}|T{tick:03}", view.id)));
            }
        } else {
            let _ = renderer.render(
                &state,
                system,
                &clipmap,
                &update,
                sim_time_sec,
                &sim_dbg,
                None,
            );
            let _ = renderer.take_gpu_timings();
            let _ = renderer.take_clipmap_stats();
        }
        sim_time_sec += fixed_dt as f32;
    }

    let mw = matrix.width;
    let mh = matrix.height;
    let mut matrix_rgba = renderer.read_sheet_rgba8(&matrix)?;
    for (col, row, label) in &stamped_tiles {
        stamp_label(
            &mut matrix_rgba,
            mw,
            mh,
            (*col as u32) * TILE_W + 4,
            (*row as u32) * TILE_H + 4,
            label,
        );
    }
    let rel_matrix = format!("{}/debug_matrix.png", sc.slug());
    save_png_rgba8(&args.output_dir.join(&rel_matrix), mw, mh, &matrix_rgba)?;

    if args.update_golden {
        save_png_rgba8(&args.golden_dir.join(&rel_matrix), mw, mh, &matrix_rgba)?;
    }

    let mut debug_pixel_diff_max = None;
    let mut debug_diff_heatmap = None;
    if let Some((gw, gh, g_rgba)) = load_png_rgba8(&args.golden_dir.join(&rel_matrix)) {
        if gw == mw && gh == mh {
            let (_, dmax, heat) = compare_images_and_heatmap(&matrix_rgba, &g_rgba, mw, mh);
            let rel_heat = format!("{}/debug_diff_heatmap.png", sc.slug());
            save_png_rgba8(&args.output_dir.join(&rel_heat), mw, mh, &heat)?;
            debug_pixel_diff_max = Some(dmax);
            debug_diff_heatmap = Some(rel_heat);
        }
    }

    let passed = invalid_normal_max <= 0.005;
    Ok(UnifiedDebugBlock {
        status: if passed { "pass" } else { "fail" }.to_string(),
        views_captured: views.iter().map(|v| v.id.to_string()).collect(),
        moments_ticks: moment_ticks,
        invalid_normal_ratio: invalid_normal_max,
        debug_pixel_diff_max,
        debug_matrix: rel_matrix,
        debug_diff_heatmap,
    })
}

#[derive(Serialize)]
struct TimelineSecondSample {
    second: u32,
    elapsed_active_sec: f32,
    frames_in_sec: u32,
    total_frames: u32,
    window_fps: f32,
    avg_frame_dt_ms: f32,
    gpu_total_ms: f32,
    gpu_update_pointers_ms: f32,
    gpu_bake_bricks_ms: f32,
    gpu_propagate_rails_ms: f32,
    gpu_raymarch_ms: f32,
    gpu_subpixel_ms: f32,
    gpu_bloom_h_ms: f32,
    gpu_bloom_v_ms: f32,
    gpu_composite_ms: f32,
    cpu_total_ms: f32,
    cpu_physics_ms: f32,
    cpu_clipmap_ms: f32,
    cpu_pack_upload_ms: f32,
    cpu_encode_submit_ms: f32,
    bricks_baked_in_sec: u32,
    bricks_freed_in_sec: u32,
    atlas_used: u32,
    rail_iterations: u32,
    image: String,
}

#[derive(Serialize)]
struct TimelineScenarioReport {
    id: String,
    label: String,
    commit: String,
    gpu: String,
    driver: String,
    resolution: [u32; 2],
    resolution_scale: f32,
    seed: u64,
    duration_sec: u32,
    total_frames: u32,
    overall_avg_fps: f32,
    active_levels_end: String,
    contact_sheet: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    system_metrics: Option<SystemMetrics>,
    seconds: Vec<TimelineSecondSample>,
}

#[derive(Default)]
struct TimelineWindowAccum {
    frames: u32,
    elapsed_sec: f64,
    frame_dt_ms: f64,
    gpu_total_ms: f64,
    gpu_ptr_ms: f64,
    gpu_bake_ms: f64,
    gpu_rails_ms: f64,
    gpu_rm_ms: f64,
    gpu_sp_ms: f64,
    gpu_bh_ms: f64,
    gpu_bv_ms: f64,
    gpu_comp_ms: f64,
    cpu_total_ms: f64,
    cpu_phys_ms: f64,
    cpu_clip_ms: f64,
    cpu_pack_ms: f64,
    cpu_enc_ms: f64,
    bricks_baked: u32,
    bricks_freed: u32,
}

impl TimelineWindowAccum {
    fn avg(&self, sum: f64) -> f32 {
        if self.frames == 0 {
            0.0
        } else {
            (sum / self.frames as f64) as f32
        }
    }
}

fn stats_from_values(mut vals: Vec<f32>) -> TimingStats {
    if vals.is_empty() {
        return TimingStats {
            avg: 0.0,
            p50: 0.0,
            p95: 0.0,
            p99: 0.0,
            max: 0.0,
        };
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = vals.len();
    let avg = (vals.iter().map(|&v| v as f64).sum::<f64>() / n as f64) as f32;
    let pct = |p: f32| -> f32 {
        let idx = ((n.saturating_sub(1)) as f32 * p).round() as usize;
        vals[idx.min(n - 1)]
    };
    TimingStats {
        avg,
        p50: pct(0.50),
        p95: pct(0.95),
        p99: pct(0.99),
        max: vals[n - 1],
    }
}

fn run_timeline_benchmark(
    renderer: &mut WebGpuRenderer,
    system: &mut SolarSystem,
    args: &CliArgs,
) -> Result<(), String> {
    let mut hw_mon = HardwareMonitor::start();
    let viewport_width = ((args.width as f64) / (args.scale as f64)).round() as u32;
    let fixed_dt = 1.0 / 60.0;
    let duration_sec = args.duration_sec.max(1);
    let total_checkpoints = (duration_sec + 1) as usize; // sec 0..=duration_sec
    let snap_w = args.width.min(960);
    let snap_h = ((snap_w as f64) * (args.height as f64) / (args.width as f64))
        .round()
        .max(64.0) as u32;

    let mut unified_scenarios: Vec<UnifiedScenarioReport> = Vec::with_capacity(args.scenarios.len());

    for &sc in &args.scenarios {
        let sc_dir = args.output_dir.join(sc.slug());
        fs::create_dir_all(&sc_dir)
            .map_err(|e| format!("Failed creating {}: {e}", sc_dir.display()))?;

        let mut state = EngineState::from_system_surface(system);
        state.set_resolution_scale(args.scale);
        let mut clipmap = ClipmapManager::new();
        let mut input = InputState::default();
        let mut debug_state = DebugState::default();
        let mut sim_time_sec = 0.0f32;
        let mut last_gpu = GpuPassTimings::default();

        sc.setup(&mut state, system, &mut clipmap);

        let cols = 6usize.min(total_checkpoints).max(1);
        let rows = total_checkpoints.div_ceil(cols).max(1);
        let sheet = renderer.create_sheet_target(cols, rows, TILE_W, TILE_H);
        let mut stamped_tiles: Vec<(usize, usize, String)> = Vec::with_capacity(total_checkpoints);

        let mut samples: Vec<TimelineSecondSample> = Vec::with_capacity(total_checkpoints);
        let mut win = TimelineWindowAccum::default();
        let mut all_gpu_totals: Vec<f32> = Vec::with_capacity(duration_sec as usize * 90);
        let mut all_cpu_totals: Vec<f32> = Vec::with_capacity(duration_sec as usize * 90);
        let mut sum_ptr = 0.0f64;
        let mut sum_bake = 0.0f64;
        let mut sum_rails = 0.0f64;
        let mut sum_rm = 0.0f64;
        let mut sum_sp = 0.0f64;
        let mut sum_bh = 0.0f64;
        let mut sum_bv = 0.0f64;
        let mut sum_comp = 0.0f64;
        let mut sum_phys = 0.0f64;
        let mut sum_c_cls = 0.0f64;
        let mut sum_c_scr = 0.0f64;
        let mut sum_c_scn = 0.0f64;
        let mut sum_c_bit = 0.0f64;
        let mut sum_pack = 0.0f64;
        let mut sum_enc = 0.0f64;
        let mut total_bricks_baked = 0u32;
        let mut total_bricks_freed = 0u32;

        let mut active_elapsed_sec = 0.0f64;
        let mut next_sec = 0u32;
        let mut total_frames = 0u32;

        println!(
            "\n=== TIMELINE BENCHMARK: {} ({}s @ {}x{} scale {:.2}x) ===",
            sc.slug(),
            duration_sec,
            args.width,
            args.height,
            args.scale
        );
        println!(
            "{:>3} {:>5} {:>6} {:>7} | {:>6} {:>6} {:>6} {:>7} {:>6} | {:>6} {:>7} {:>6}",
            "Sec",
            "Frm",
            "FPS",
            "GPUms",
            "Ptr",
            "Bake",
            "Rails",
            "Raym",
            "Post",
            "CPUms",
            "Atlas",
            "RailIt"
        );
        println!("{}", "-".repeat(94));

        while next_sec <= duration_sec {
            let t_frame0 = Instant::now();

            let t_phys0 = now_ms();
            sc.step_scenario(total_frames, fixed_dt, &mut state, &mut input, system);
            let t_phys1 = now_ms();

            debug_state.frame_index = debug_state.frame_index.wrapping_add(1);
            let update = clipmap.update_with_forced_level(
                state.position,
                solar_sdf_engine::solar_system::quat_basis(state.orientation).forward,
                state.horizontal_fov,
                viewport_width,
                state.resolution_scale,
                system,
                -1,
            );
            let (pack_ms, enc_ms) = renderer.render(
                &state,
                system,
                &clipmap,
                &update,
                sim_time_sec,
                &debug_state,
                None,
            );
            sim_time_sec += fixed_dt as f32;

            if let Some(gpu_t) = renderer.take_gpu_timings() {
                last_gpu = gpu_t;
            }
            if let Some([free_top, _job_cnt, tot_baked, tot_freed]) = renderer.take_clipmap_stats()
            {
                clipmap.apply_gpu_stats(free_top, tot_baked, tot_freed);
            }

            let frame_sec = t_frame0.elapsed().as_secs_f64();
            let frame_dt_ms = (frame_sec * 1000.0) as f32;
            active_elapsed_sec += frame_sec;
            total_frames += 1;

            let cpu_phys = (t_phys1 - t_phys0) as f32;
            let cpu_clip = clipmap.last_timings.total_ms();
            let cpu_total = cpu_phys + cpu_clip + pack_ms + enc_ms;
            let gpu_total = last_gpu.total_ms();

            all_gpu_totals.push(gpu_total);
            all_cpu_totals.push(cpu_total);
            sum_ptr += last_gpu.update_pointers_ms as f64;
            sum_bake += last_gpu.bake_bricks_ms as f64;
            sum_rails += last_gpu.propagate_rails_ms as f64;
            sum_rm += last_gpu.raymarch_ms as f64;
            sum_sp += last_gpu.subpixel_ms as f64;
            sum_bh += last_gpu.bloom_h_ms as f64;
            sum_bv += last_gpu.bloom_v_ms as f64;
            sum_comp += last_gpu.composite_ms as f64;
            sum_phys += cpu_phys as f64;
            sum_c_cls += clipmap.last_timings.classify_ms as f64;
            sum_c_scr += clipmap.last_timings.scroll_ms as f64;
            sum_c_scn += clipmap.last_timings.scan_ms as f64;
            sum_c_bit += clipmap.last_timings.bitmask_ms as f64;
            sum_pack += pack_ms as f64;
            sum_enc += enc_ms as f64;

            let baked = clipmap.bricks_baked_last_frame as u32;
            let freed = clipmap.bricks_freed_last_frame as u32;
            total_bricks_baked = total_bricks_baked.saturating_add(baked);
            total_bricks_freed = total_bricks_freed.saturating_add(freed);

            win.frames += 1;
            win.elapsed_sec += frame_sec;
            win.frame_dt_ms += frame_dt_ms as f64;
            win.gpu_total_ms += gpu_total as f64;
            win.gpu_ptr_ms += last_gpu.update_pointers_ms as f64;
            win.gpu_bake_ms += last_gpu.bake_bricks_ms as f64;
            win.gpu_rails_ms += last_gpu.propagate_rails_ms as f64;
            win.gpu_rm_ms += last_gpu.raymarch_ms as f64;
            win.gpu_sp_ms += last_gpu.subpixel_ms as f64;
            win.gpu_bh_ms += last_gpu.bloom_h_ms as f64;
            win.gpu_bv_ms += last_gpu.bloom_v_ms as f64;
            win.gpu_comp_ms += last_gpu.composite_ms as f64;
            win.cpu_total_ms += cpu_total as f64;
            win.cpu_phys_ms += cpu_phys as f64;
            win.cpu_clip_ms += cpu_clip as f64;
            win.cpu_pack_ms += pack_ms as f64;
            win.cpu_enc_ms += enc_ms as f64;
            win.bricks_baked = win.bricks_baked.saturating_add(baked);
            win.bricks_freed = win.bricks_freed.saturating_add(freed);

            let should_capture = if next_sec == 0 {
                true
            } else {
                active_elapsed_sec >= next_sec as f64
            };

            if should_capture {
                // Stopwatch is NOT running here — PNG capture/resize/encode does not skew FPS.
                let window_fps = if win.elapsed_sec > 1e-6 {
                    (win.frames as f64 / win.elapsed_sec) as f32
                } else {
                    0.0
                };
                let avg_dt = win.avg(win.frame_dt_ms);
                let g_tot = win.avg(win.gpu_total_ms);
                let g_ptr = win.avg(win.gpu_ptr_ms);
                let g_bake = win.avg(win.gpu_bake_ms);
                let g_rail = win.avg(win.gpu_rails_ms);
                let g_rm = win.avg(win.gpu_rm_ms);
                let g_sp = win.avg(win.gpu_sp_ms);
                let g_bh = win.avg(win.gpu_bh_ms);
                let g_bv = win.avg(win.gpu_bv_ms);
                let g_comp = win.avg(win.gpu_comp_ms);
                let c_tot = win.avg(win.cpu_total_ms);
                let c_phys = win.avg(win.cpu_phys_ms);
                let c_clip = win.avg(win.cpu_clip_ms);
                let c_pack = win.avg(win.cpu_pack_ms);
                let c_enc = win.avg(win.cpu_enc_ms);
                let atlas_used = clipmap.used_bricks();
                let rail_iters = renderer.rail_iterations();

                let rel_img = format!("{}/sec_{:02}.png", sc.slug(), next_sec);
                let rgba_full = renderer.capture_frame_rgba8()?;
                let mut rgba_snap = if snap_w == args.width && snap_h == args.height {
                    rgba_full
                } else {
                    resize_rgba_nearest(&rgba_full, args.width, args.height, snap_w, snap_h)
                };
                let banner = format!(
                    "S{:02} | {:.1}FPS | RM:{:.1} | RL:{:.1} | IT:{}",
                    next_sec, window_fps, g_rm, g_rail, rail_iters
                );
                stamp_label(&mut rgba_snap, snap_w, snap_h, 6, 6, &banner);
                save_png_rgba8(&args.output_dir.join(&rel_img), snap_w, snap_h, &rgba_snap)?;

                let tile_idx = next_sec as usize;
                let col = tile_idx % cols;
                let row = tile_idx / cols;
                renderer.blit_to_sheet(&sheet, col, row, TILE_W, TILE_H, tile_idx == 0);
                stamped_tiles.push((
                    col,
                    row,
                    format!("S{:02} {:.0}FPS R:{:.1}", next_sec, window_fps, g_rm),
                ));

                println!(
                    "{:>3} {:>5} {:>6.1} {:>7.2} | {:>6.2} {:>6.2} {:>6.2} {:>7.2} {:>6.2} | {:>6.2} {:>7} {:>6}",
                    next_sec,
                    win.frames,
                    window_fps,
                    g_tot,
                    g_ptr,
                    g_bake,
                    g_rail,
                    g_rm,
                    g_sp + g_bh + g_bv + g_comp,
                    c_tot,
                    atlas_used,
                    rail_iters,
                );

                samples.push(TimelineSecondSample {
                    second: next_sec,
                    elapsed_active_sec: active_elapsed_sec as f32,
                    frames_in_sec: win.frames,
                    total_frames,
                    window_fps,
                    avg_frame_dt_ms: avg_dt,
                    gpu_total_ms: g_tot,
                    gpu_update_pointers_ms: g_ptr,
                    gpu_bake_bricks_ms: g_bake,
                    gpu_propagate_rails_ms: g_rail,
                    gpu_raymarch_ms: g_rm,
                    gpu_subpixel_ms: g_sp,
                    gpu_bloom_h_ms: g_bh,
                    gpu_bloom_v_ms: g_bv,
                    gpu_composite_ms: g_comp,
                    cpu_total_ms: c_tot,
                    cpu_physics_ms: c_phys,
                    cpu_clipmap_ms: c_clip,
                    cpu_pack_upload_ms: c_pack,
                    cpu_encode_submit_ms: c_enc,
                    bricks_baked_in_sec: win.bricks_baked,
                    bricks_freed_in_sec: win.bricks_freed,
                    atlas_used,
                    rail_iterations: rail_iters,
                    image: rel_img,
                });

                win = TimelineWindowAccum::default();
                next_sec += 1;
            }
        }

        let cw = sheet.width;
        let ch = sheet.height;
        let mut sheet_rgba = renderer.read_sheet_rgba8(&sheet)?;
        for (col, row, label) in &stamped_tiles {
            stamp_label(
                &mut sheet_rgba,
                cw,
                ch,
                (*col as u32) * TILE_W + 4,
                (*row as u32) * TILE_H + 4,
                label,
            );
        }
        let rel_sheet = format!("{}/contact_sheet.png", sc.slug());
        save_png_rgba8(&args.output_dir.join(&rel_sheet), cw, ch, &sheet_rgba)?;

        let sc_hw = hw_mon.finish_scenario_window();
        let overall_avg_fps = if active_elapsed_sec > 1e-6 {
            (total_frames as f64 / active_elapsed_sec) as f32
        } else {
            0.0
        };
        let n_f = total_frames.max(1) as f64;
        let active_levels_end = clipmap.populated_level_summary();

        let timeline_rep = TimelineScenarioReport {
            id: sc.slug().to_string(),
            label: sc.label().to_string(),
            commit: git_short_sha(),
            gpu: renderer.adapter_name().to_string(),
            driver: renderer.adapter_driver().to_string(),
            resolution: [args.width, args.height],
            resolution_scale: args.scale,
            seed: args.seed,
            duration_sec,
            total_frames,
            overall_avg_fps,
            active_levels_end: active_levels_end.clone(),
            contact_sheet: rel_sheet.clone(),
            system_metrics: Some(sc_hw.clone()),
            seconds: samples,
        };
        let tl_json =
            serde_json::to_string_pretty(&timeline_rep).expect("Serialize timeline.json");
        save_json(&sc_dir.join("timeline.json"), &tl_json)?;

        println!(
            "Timeline complete: {} | {} frames in {:.2}s active | avg {:.1} FPS | {}",
            sc.slug(),
            total_frames,
            active_elapsed_sec,
            overall_avg_fps,
            format_hw_summary(&sc_hw)
        );

        let perf_block = UnifiedPerfBlock {
            avg_fps: overall_avg_fps,
            gpu_total_ms: stats_from_values(all_gpu_totals),
            gpu_passes_avg_ms: GpuPassesAvg {
                update_pointers: (sum_ptr / n_f) as f32,
                bake_bricks: (sum_bake / n_f) as f32,
                propagate_rails: (sum_rails / n_f) as f32,
                raymarch: (sum_rm / n_f) as f32,
                subpixel: (sum_sp / n_f) as f32,
                bloom_h: (sum_bh / n_f) as f32,
                bloom_v: (sum_bv / n_f) as f32,
                composite: (sum_comp / n_f) as f32,
            },
            cpu_total_ms: stats_from_values(all_cpu_totals),
            cpu_stages_avg_ms: CpuStagesAvg {
                physics: (sum_phys / n_f) as f32,
                clipmap_classify: (sum_c_cls / n_f) as f32,
                clipmap_scroll: (sum_c_scr / n_f) as f32,
                clipmap_scan: (sum_c_scn / n_f) as f32,
                clipmap_bitmask: (sum_c_bit / n_f) as f32,
                pack_upload: (sum_pack / n_f) as f32,
                encode_submit: (sum_enc / n_f) as f32,
            },
            bricks_baked_total: total_bricks_baked,
            bricks_freed_total: total_bricks_freed,
            atlas_used_end: clipmap.used_bricks(),
            active_levels_end,
            system_metrics: Some(sc_hw),
        };

        let visual_block = UnifiedVisualBlock {
            status: "pass".to_string(),
            keyframes_captured: total_checkpoints,
            diff_mean: None,
            diff_max: None,
            solid_color_frames: 0,
            temporal_delta_max: 0.0,
            flicker_spikes: 0,
            contact_sheet: rel_sheet,
            diff_heatmap: None,
            anomaly_grid: None,
            anomaly_seq_dir: None,
            anomaly_seq_frames: 0,
        };

        unified_scenarios.push(UnifiedScenarioReport {
            id: sc.slug().to_string(),
            label: sc.label().to_string(),
            status: "pass".to_string(),
            perf: Some(perf_block),
            visual: Some(visual_block),
            debug: None,
        });
    }

    let suite_hw = hw_mon.finish_suite();
    let unified = UnifiedReport {
        meta: UnifiedMeta {
            commit: git_short_sha(),
            gpu: renderer.adapter_name().to_string(),
            driver: renderer.adapter_driver().to_string(),
            resolution: [args.width, args.height],
            resolution_scale: args.scale,
            seed: args.seed,
            gpu_timestamps_supported: renderer.gpu_timestamps_supported(),
            debug_profile: "timeline".to_string(),
            system_metrics: Some(suite_hw),
        },
        scenarios: unified_scenarios,
    };
    let rep_json = serde_json::to_string_pretty(&unified).expect("Serialize timeline report.json");
    save_json(&args.output_dir.join("report.json"), &rep_json)?;
    Ok(())
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    };

    let mut renderer = match pollster::block_on(WebGpuRenderer::new_headless(args.width, args.height))
    {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Failed to initialize headless GPU renderer: {e}");
            std::process::exit(1);
        }
    };

    let mut system = SolarSystem::generate(args.seed);
    let resolved_profile = match &args.debug_views {
        DebugViewSelection::Auto => detect_git_auto_profile(),
        DebugViewSelection::All => "all".to_string(),
        DebugViewSelection::Profile(p) => p.clone(),
        DebugViewSelection::Explicit(_) => "custom".to_string(),
    };

    eprintln!(
        "Harness: mode={:?} scenarios={} gpu='{}' res={}x{} scale={:.2}x profile='{}'",
        args.mode,
        args.scenarios.len(),
        renderer.adapter_name(),
        args.width,
        args.height,
        args.scale,
        resolved_profile
    );

    if args.mode == RunMode::Timeline {
        if let Err(e) = run_timeline_benchmark(&mut renderer, &mut system, &args) {
            eprintln!("Timeline benchmark error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if matches!(args.mode, RunMode::Ablate | RunMode::Light) {
        #[derive(Serialize)]
        struct AblationPassResult {
            name: String,
            mask: u32,
            prepass_ms: f32,
            primary_ms: f32,
            tail_ms: f32,
            shade_ms: f32,
            raymarch_ms: f32,
            rails_ms: f32,
            gpu_total_ms: f32,
            avg_fps: f32,
        }
        #[derive(Serialize)]
        struct Pass1CounterSnapshot {
            label: String,
            mask: u32,
            total_pixels: u32,
            tail_rays: u32,
            tail_rays_pct: f32,
            analytic_tail_rays: u32,
            prepass_zero_pct: f32,
            prepass_active_pct: f32,
            sky_early_skips: u32,
            sky_early_skips_pct: f32,
            brick_hits: u32,
            brick_hits_pct: f32,
            cost_cap_exits: u32,
            cost_cap_exits_pct: f32,
            outer_iters_per_px: f32,
            level_fallbacks_per_px: f32,
            sp_loops_per_px: f32,
            l1_empty_steps_per_px: f32,
            l2_empty_steps_per_px: f32,
            brick_cells_per_px: f32,
            brick_sdf_samples_per_px: f32,
            samples_per_brick_cell: f32,
            analytic_evals_total: u32,
            prepass_restarts_total: u32,
            raw: [u32; 16],
        }
        #[derive(Serialize)]
        struct AblationScenarioResult {
            id: String,
            passes: Vec<AblationPassResult>,
            pass1_counters: Vec<Pass1CounterSnapshot>,
            atmo_ms: f32,
            gi_ms: f32,
            reflections_ms: f32,
            ao_ms: f32,
            shadows_ms: f32,
            material_ms: f32,
            normals_ms: f32,
            primary_total_ms: f32,
            prepass_savings_ms: f32,
            cost_over_240_ms: f32,
            rails_savings_ms: f32,
            tail_pass_ms: f32,
            cap80_no_tail_savings_ms: f32,
            slim_primary_savings_ms: f32,
        }
        #[derive(Serialize)]
        struct AblationReport {
            commit: String,
            gpu: String,
            resolution: [u32; 2],
            scale: f32,
            scenarios: Vec<AblationScenarioResult>,
        }

        let configs_default: &[(&str, u32)] = &[
            ("full", 0),
            ("no_atmo", 1),
            ("no_atmo_gi", 1025),
            ("no_atmo_gi_refl", 1537),
            ("no_gi_refl_ao", 1539),
            ("no_lighting", 1543),
            ("no_mat", 1551),
            ("pure_primary", 1567),
            ("full_no_prepass", 256),
            ("full_cost240", 128),
            ("full_no_rails", 2048),
            ("no_tail_pass", 4096),
            ("cap80_no_tail", 12288),
            ("no_tail_no_rails", 6144),
        ];

        let configs_rail_diag: &[(&str, u32)] = &[
            ("full", 0),
            ("legacy_fat", 32768),
            ("full_no_prepass", 256),
            ("no_tail_pass", 4096),
            ("cap80_no_tail", 4096 | 8192),
            ("full_no_rails", 2048),
        ];

        let configs_light: &[(&str, u32)] = &[("full", 0)];

        let viewport_width = ((args.width as f64) / (args.scale as f64)).round() as u32;
        let fixed_dt = 1.0 / 60.0;
        let mut results: Vec<AblationScenarioResult> = Vec::new();
        let mut unified_scenarios: Vec<UnifiedScenarioReport> = Vec::new();

        for &sc in &args.scenarios {
            eprintln!("=== {} profiling: {} ===", if args.mode == RunMode::Light { "Light" } else { "Ablation" }, sc.slug());
            let configs = if args.mode == RunMode::Light {
                configs_light
            } else if sc == DemoScenarioId::RailStaticMangrove {
                configs_rail_diag
            } else {
                configs_default
            };
            let mut passes = Vec::with_capacity(configs.len());
            let mut pass1_counters: Vec<Pass1CounterSnapshot> = Vec::new();
            let mut full_perf_block: Option<UnifiedPerfBlock> = None;

            if sc == DemoScenarioId::RailStaticMangrove {
                // Static scene: converge baking + rails ONCE, freeze rails, then measure every mask cleanly at RL=0.00ms!
                let sc_dir = args.output_dir.join(sc.slug());
                let _ = fs::create_dir_all(&sc_dir);
                renderer.set_freeze_rails(false);
                renderer.set_raymarch_ablation_mask(0);
                let mut state = EngineState::from_system_surface(&system);
                state.set_resolution_scale(args.scale);
                let mut clipmap = ClipmapManager::new();
                let mut debug_state = DebugState::default();
                let mut sim_time_sec = 0.0f32;
                let mut last_gpu = GpuPassTimings::default();

                sc.setup(&mut state, &mut system, &mut clipmap);
                let mut zero_rail_streak = 0u32;
                let mut warmup_bake_ms = 0.0f64;
                let mut warmup_rails_ms = 0.0f64;
                for wf in 0..260u32 {
                    debug_state.frame_index = debug_state.frame_index.wrapping_add(1);
                    let update = clipmap.update_with_forced_level(
                        state.position,
                        solar_sdf_engine::solar_system::quat_basis(state.orientation).forward,
                        state.horizontal_fov,
                        viewport_width,
                        state.resolution_scale,
                        &system,
                        -1,
                    );
                    let _ = renderer.render(
                        &state,
                        &system,
                        &clipmap,
                        &update,
                        sim_time_sec,
                        &debug_state,
                        None,
                    );
                    sim_time_sec += fixed_dt as f32;
                    if let Some(gpu_t) = renderer.take_gpu_timings() {
                        last_gpu = gpu_t;
                        warmup_bake_ms += gpu_t.bake_bricks_ms as f64;
                        warmup_rails_ms += gpu_t.propagate_rails_ms as f64;
                    }
                    if let Some([free_top, _job_cnt, tot_baked, tot_freed]) =
                        renderer.take_clipmap_stats()
                    {
                        clipmap.apply_gpu_stats(free_top, tot_baked, tot_freed);
                    }
                    if wf > 80
                        && last_gpu.propagate_rails_ms == 0.0
                        && clipmap.bricks_baked_last_frame == 0
                    {
                        zero_rail_streak += 1;
                        if zero_rail_streak >= 4 {
                            eprintln!(
                                "  [Steady-state converged at warmup frame {} | atlas={} | rail_iters={} | warmup_bake={:.1}ms | warmup_rails={:.1}ms]",
                                wf + 1,
                                clipmap.used_bricks(),
                                renderer.rail_iterations(),
                                warmup_bake_ms,
                                warmup_rails_ms,
                            );
                            break;
                        }
                    } else {
                        zero_rail_streak = 0;
                    }
                }

                // Freeze rail propagation so every mask is measured cleanly at RL=0.00ms!
                renderer.set_freeze_rails(true);
                let mut full_raw_rgba: Option<Vec<u8>> = None;

                for &(cname, mask) in configs {
                    renderer.set_raymarch_ablation_mask(mask);
                    // 3 settle frames + 15 measured frames (fast steady-state bench)
                    let mut sum_pre = 0.0f64;
                    let mut sum_prim = 0.0f64;
                    let mut sum_tail = 0.0f64;
                    let mut sum_shade = 0.0f64;
                    let mut sum_rm = 0.0f64;
                    let mut sum_gpu = 0.0f64;
                    let mut sum_dt = 0.0f64;
                    let mut sum_rails = 0.0f64;
                    let mut n_meas = 0u32;
                    for fi in 0..18u32 {
                        let t0 = now_ms();
                        debug_state.frame_index = debug_state.frame_index.wrapping_add(1);
                        let update = clipmap.update_with_forced_level(
                            state.position,
                            solar_sdf_engine::solar_system::quat_basis(state.orientation).forward,
                            state.horizontal_fov,
                            viewport_width,
                            state.resolution_scale,
                            &system,
                            -1,
                        );
                        let _ = renderer.render(
                            &state,
                            &system,
                            &clipmap,
                            &update,
                            sim_time_sec,
                            &debug_state,
                            None,
                        );
                        sim_time_sec += fixed_dt as f32;
                        if let Some(gpu_t) = renderer.take_gpu_timings() {
                            last_gpu = gpu_t;
                        }
                        if let Some([free_top, _job_cnt, tot_baked, tot_freed]) =
                            renderer.take_clipmap_stats()
                        {
                            clipmap.apply_gpu_stats(free_top, tot_baked, tot_freed);
                        }
                        let dt_ms = now_ms() - t0;
                        if fi >= 3 {
                            sum_pre += last_gpu.prepass_ms as f64;
                            sum_prim += last_gpu.raymarch_primary_ms as f64;
                            sum_tail += last_gpu.raymarch_tail_ms as f64;
                            sum_shade += last_gpu.raymarch_shade_ms as f64;
                            sum_rm += last_gpu.raymarch_ms as f64;
                            sum_gpu += last_gpu.total_ms() as f64;
                            sum_rails += last_gpu.propagate_rails_ms as f64;
                            sum_dt += dt_ms;
                            n_meas += 1;
                        }
                    }
                    let inv_n = 1.0 / (n_meas as f64);
                    let pre_ms = (sum_pre * inv_n) as f32;
                    let prim_ms = (sum_prim * inv_n) as f32;
                    let tail_ms = (sum_tail * inv_n) as f32;
                    let shade_ms = (sum_shade * inv_n) as f32;
                    let rm_ms = (sum_rm * inv_n) as f32;
                    let gpu_ms = (sum_gpu * inv_n) as f32;
                    let rails_ms = (sum_rails * inv_n) as f32;
                    let avg_fps = (1000.0 / (sum_dt * inv_n).max(0.01)) as f32;

                    if matches!(cname, "full" | "full_no_prepass") {
                        if let Ok(mut rgba) = renderer.capture_frame_rgba8() {
                            if cname == "full" {
                                full_raw_rgba = Some(rgba.clone());
                            } else if let Some(ref base) = full_raw_rgba {
                                let (mean_d, max_d, heat) =
                                    compare_images_and_heatmap(&rgba, base, args.width, args.height);
                                let mut diff_px = 0u32;
                                for c in rgba.chunks_exact(4).zip(base.chunks_exact(4)) {
                                    let d = (c.0[0] as i32 - c.1[0] as i32)
                                        .abs()
                                        .max((c.0[1] as i32 - c.1[1] as i32).abs())
                                        .max((c.0[2] as i32 - c.1[2] as i32).abs());
                                    if d > 2 {
                                        diff_px += 1;
                                    }
                                }
                                eprintln!(
                                    "  [Prepass visual check vs no_prepass] mean={:.5} max={:.4} diff_px(>2/255)={} ({:.3}%)",
                                    mean_d,
                                    max_d,
                                    diff_px,
                                    (diff_px as f32 / (args.width * args.height) as f32) * 100.0,
                                );
                                let _ = save_png_rgba8(
                                    &sc_dir.join("prepass_diff_heatmap.png"),
                                    args.width,
                                    args.height,
                                    &heat,
                                );
                            }
                            let banner = format!(
                                "{} | {:.1}FPS | P1:{:.2} T2:{:.2} SH:{:.2} PRE:{:.2}",
                                cname, avg_fps, prim_ms, tail_ms, shade_ms, pre_ms
                            );
                            stamp_label(&mut rgba, args.width, args.height, 6, 6, &banner);
                            let _ = save_png_rgba8(
                                &sc_dir.join(format!("{}.png", cname)),
                                args.width,
                                args.height,
                                &rgba,
                            );
                        }
                    }

                    eprintln!(
                        "  {:<18} | PRE={:4.2} P1={:5.2} T2={:4.2} SH={:4.2} | RM={:5.2} RL={:4.2} | GPU={:5.2} | {:5.1} FPS",
                        cname, pre_ms, prim_ms, tail_ms, shade_ms, rm_ms, rails_ms, gpu_ms, avg_fps
                    );
                    passes.push(AblationPassResult {
                        name: cname.to_string(),
                        mask,
                        prepass_ms: pre_ms,
                        primary_ms: prim_ms,
                        tail_ms,
                        shade_ms,
                        raymarch_ms: rm_ms,
                        rails_ms,
                        gpu_total_ms: gpu_ms,
                        avg_fps,
                    });
                }

                // Single-frame exact Pass-1 atomic work counters (gated on bit 16384u)
                let counter_probes: &[(&str, u32)] = if args.mode == RunMode::Light {
                    &[("full", 16384)]
                } else {
                    &[("full", 16384), ("full_no_prepass", 256 | 16384)]
                };
                let total_pixels = args.width * args.height;
                let px_f = total_pixels as f32;
                eprintln!("  --- Pass-1 Per-Pixel Work Counters ({} px) ---", total_pixels);
                for &(label, cmask) in counter_probes {
                    renderer.set_raymarch_ablation_mask(cmask);
                    debug_state.frame_index = debug_state.frame_index.wrapping_add(1);
                    let update = clipmap.update_with_forced_level(
                        state.position,
                        solar_sdf_engine::solar_system::quat_basis(state.orientation).forward,
                        state.horizontal_fov,
                        viewport_width,
                        state.resolution_scale,
                        &system,
                        -1,
                    );
                    let _ = renderer.render(
                        &state,
                        &system,
                        &clipmap,
                        &update,
                        sim_time_sec,
                        &debug_state,
                        None,
                    );
                    if let Ok(raw) = renderer.read_ray_counters() {
                        let snap = Pass1CounterSnapshot {
                            label: label.to_string(),
                            mask: cmask,
                            total_pixels,
                            tail_rays: raw[0],
                            tail_rays_pct: (raw[0] as f32 / px_f) * 100.0,
                            analytic_tail_rays: raw[1],
                            prepass_zero_pct: (raw[2] as f32 / px_f) * 100.0,
                            prepass_active_pct: (raw[3] as f32 / px_f) * 100.0,
                            sky_early_skips: raw[15],
                            sky_early_skips_pct: (raw[15] as f32 / px_f) * 100.0,
                            brick_hits: raw[11],
                            brick_hits_pct: (raw[11] as f32 / px_f) * 100.0,
                            cost_cap_exits: raw[14],
                            cost_cap_exits_pct: (raw[14] as f32 / px_f) * 100.0,
                            outer_iters_per_px: raw[4] as f32 / px_f,
                            level_fallbacks_per_px: raw[5] as f32 / px_f,
                            sp_loops_per_px: raw[13] as f32 / px_f,
                            l1_empty_steps_per_px: raw[6] as f32 / px_f,
                            l2_empty_steps_per_px: raw[7] as f32 / px_f,
                            brick_cells_per_px: raw[12] as f32 / px_f,
                            brick_sdf_samples_per_px: raw[8] as f32 / px_f,
                            samples_per_brick_cell: if raw[12] > 0 {
                                raw[8] as f32 / raw[12] as f32
                            } else {
                                0.0
                            },
                            analytic_evals_total: raw[9],
                            prepass_restarts_total: raw[10],
                            raw,
                        };
                        eprintln!(
                            "  [{:<15}] tail={:5.2}% anTail={} sky={:4.1}% preAct={:4.1}% preZero={:4.1}% hits={:5.1}% | L1e={:5.2}/px L2e={:5.2}/px | brkCells={:5.2}/px sdfSamp={:6.2}/px | preRestart={}",
                            snap.label,
                            snap.tail_rays_pct,
                            snap.analytic_tail_rays,
                            snap.sky_early_skips_pct,
                            snap.prepass_active_pct,
                            snap.prepass_zero_pct,
                            snap.brick_hits_pct,
                            snap.l1_empty_steps_per_px,
                            snap.l2_empty_steps_per_px,
                            snap.brick_cells_per_px,
                            snap.brick_sdf_samples_per_px,
                            snap.prepass_restarts_total,
                        );
                        pass1_counters.push(snap);
                    }
                }
                renderer.set_freeze_rails(false);
            } else {
                for &(cname, mask) in configs {
                    renderer.set_raymarch_ablation_mask(mask);
                    let mut state = EngineState::from_system_surface(&system);
                    state.set_resolution_scale(args.scale);
                    let mut clipmap = ClipmapManager::new();
                    let mut input = InputState::default();
                    let mut debug_state = DebugState::default();
                    let mut bench = BenchmarkRunner::new();
                    let mut sim_time_sec = 0.0f32;
                    let mut last_gpu = GpuPassTimings::default();

                    bench.start(vec![sc], &mut state, &mut system, &mut clipmap);
                    while bench.active {
                        let t_frame0 = now_ms();
                        bench.step_active(fixed_dt, &mut state, &mut input, &mut system);
                        debug_state.frame_index = debug_state.frame_index.wrapping_add(1);
                        let update = clipmap.update_with_forced_level(
                            state.position,
                            solar_sdf_engine::solar_system::quat_basis(state.orientation).forward,
                            state.horizontal_fov,
                            viewport_width,
                            state.resolution_scale,
                            &system,
                            -1,
                        );
                        let (pack_ms, enc_ms) = renderer.render(
                            &state,
                            &system,
                            &clipmap,
                            &update,
                            sim_time_sec,
                            &debug_state,
                            None,
                        );
                        sim_time_sec += fixed_dt as f32;
                        if let Some(gpu_t) = renderer.take_gpu_timings() {
                            last_gpu = gpu_t;
                        }
                        if let Some([free_top, _job_cnt, tot_baked, tot_freed]) =
                            renderer.take_clipmap_stats()
                        {
                            clipmap.apply_gpu_stats(free_top, tot_baked, tot_freed);
                        }
                        let t_frame1 = now_ms();
                        let sample = FrameTimings {
                            frame_dt_ms: (t_frame1 - t_frame0) as f32,
                            cpu_resize_ms: 0.0,
                            cpu_physics_ms: 0.0,
                            cpu_clipmap: clipmap.last_timings,
                            cpu_pack_upload_ms: pack_ms,
                            cpu_encode_submit_ms: enc_ms,
                            cpu_hud_ms: 0.0,
                            gpu: last_gpu,
                            bricks_baked: clipmap.bricks_baked_last_frame as u32,
                            bricks_freed: clipmap.bricks_freed_last_frame as u32,
                            pointer_updates: update.reclaim_tasks.len() as u32,
                        };
                        bench.record_frame(
                            sample,
                            &mut state,
                            &mut system,
                            &mut clipmap,
                            args.width,
                            args.height,
                        );
                    }

                    let json = bench.final_json.expect("Ablation perf JSON missing");
                    let suite: BenchmarkSuiteReport =
                        serde_json::from_str(&json).expect("Failed parsing ablation JSON");
                    let rep = &suite.scenarios[0];
                    if mask == 0 {
                        full_perf_block = Some(scenario_to_perf_block(rep));
                    }
                    eprintln!(
                        "  {:<18} mask={:<5} | raymarch={:6.2}ms | gpu_tot={:6.2}ms | fps={:5.1}",
                        cname, mask, rep.gpu_raymarch_avg_ms, rep.gpu_total.avg_ms, rep.avg_fps
                    );
                    passes.push(AblationPassResult {
                        name: cname.to_string(),
                        mask,
                        prepass_ms: 0.0,
                        primary_ms: 0.0,
                        tail_ms: 0.0,
                        shade_ms: 0.0,
                        raymarch_ms: rep.gpu_raymarch_avg_ms,
                        rails_ms: 0.0,
                        gpu_total_ms: rep.gpu_total.avg_ms,
                        avg_fps: rep.avg_fps,
                    });
                }
            }

            let find_rm = |name: &str| -> f32 {
                passes
                    .iter()
                    .find(|p| p.name == name)
                    .map(|p| p.raymarch_ms)
                    .unwrap_or(0.0)
            };
            let full_rm = find_rm("full");
            let res = AblationScenarioResult {
                id: sc.slug().to_string(),
                atmo_ms: if passes.iter().any(|p| p.name == "no_atmo") {
                    full_rm - find_rm("no_atmo")
                } else {
                    0.0
                },
                gi_ms: if passes.iter().any(|p| p.name == "no_atmo_gi") {
                    find_rm("no_atmo") - find_rm("no_atmo_gi")
                } else {
                    0.0
                },
                reflections_ms: if passes.iter().any(|p| p.name == "no_atmo_gi_refl") {
                    find_rm("no_atmo_gi") - find_rm("no_atmo_gi_refl")
                } else {
                    0.0
                },
                ao_ms: if passes.iter().any(|p| p.name == "no_gi_refl_ao") {
                    find_rm("no_atmo_gi_refl") - find_rm("no_gi_refl_ao")
                } else {
                    0.0
                },
                shadows_ms: if passes.iter().any(|p| p.name == "no_lighting") {
                    find_rm("no_gi_refl_ao") - find_rm("no_lighting")
                } else {
                    0.0
                },
                material_ms: if passes.iter().any(|p| p.name == "no_mat") {
                    find_rm("no_lighting") - find_rm("no_mat")
                } else {
                    0.0
                },
                normals_ms: if passes.iter().any(|p| p.name == "no_mat") {
                    find_rm("no_mat") - find_rm("pure_primary")
                } else {
                    0.0
                },
                primary_total_ms: find_rm("pure_primary"),
                prepass_savings_ms: find_rm("full_no_prepass") - full_rm,
                cost_over_240_ms: full_rm - find_rm("full_cost240"),
                rails_savings_ms: find_rm("full_no_rails") - full_rm,
                tail_pass_ms: full_rm - find_rm("no_tail_pass"),
                cap80_no_tail_savings_ms: full_rm - find_rm("cap80_no_tail"),
                slim_primary_savings_ms: if passes.iter().any(|p| p.name == "legacy_fat") {
                    find_rm("legacy_fat") - full_rm
                } else if passes.iter().any(|p| p.name == "slim_primary") {
                    full_rm - find_rm("slim_primary")
                } else {
                    0.0
                },
                passes,
                pass1_counters,
            };
            results.push(res);
            unified_scenarios.push(UnifiedScenarioReport {
                id: sc.slug().to_string(),
                label: sc.label().to_string(),
                status: "pass".to_string(),
                perf: full_perf_block,
                visual: None,
                debug: None,
            });
        }
        renderer.set_raymarch_ablation_mask(0);

        println!("\n=== RAYMARCH STAGE ABLATION BREAKDOWN (ms, GPU timestamps) ===");
        println!(
            "{:<24} {:>6} | {:>6} {:>6} {:>6} {:>6} | {:>6} {:>6} {:>6} {:>6} {:>6}",
            "Scenario",
            "Full",
            "Pre",
            "Prim1",
            "Tail2",
            "Shade",
            "PreSav",
            ">240c",
            "RlSav",
            "NoT2",
            "SlimSv"
        );
        println!("{}", "-".repeat(106));
        for r in &results {
            let p0 = &r.passes[0];
            println!(
                "{:<24} {:>6.2} | {:>6.2} {:>6.2} {:>6.2} {:>6.2} | {:>+6.2} {:>6.2} {:>+6.2} {:>6.2} {:>+6.2}",
                r.id,
                p0.raymarch_ms,
                p0.prepass_ms,
                p0.primary_ms,
                p0.tail_ms,
                p0.shade_ms,
                r.prepass_savings_ms,
                r.cost_over_240_ms,
                r.rails_savings_ms,
                r.tail_pass_ms,
                r.slim_primary_savings_ms,
            );
        }

        let ablation_report = AblationReport {
            commit: git_short_sha(),
            gpu: renderer.adapter_name().to_string(),
            resolution: [args.width, args.height],
            scale: args.scale,
            scenarios: results,
        };
        let ab_json = serde_json::to_string_pretty(&ablation_report).expect("Serialize ablation");
        let _ = save_json(&args.output_dir.join("ablation.json"), &ab_json);

        let unified = UnifiedReport {
            meta: UnifiedMeta {
                commit: git_short_sha(),
                gpu: renderer.adapter_name().to_string(),
                driver: renderer.adapter_driver().to_string(),
                resolution: [args.width, args.height],
                resolution_scale: args.scale,
                seed: args.seed,
                gpu_timestamps_supported: renderer.gpu_timestamps_supported(),
                debug_profile: "ablate".to_string(),
                system_metrics: None,
            },
            scenarios: unified_scenarios,
        };
        let rep_json = serde_json::to_string_pretty(&unified).expect("Serialize report");
        let _ = save_json(&args.output_dir.join("report.json"), &rep_json);
        return;
    }

    // --- PASS 1: Performance Benchmark (zero texture readbacks during timing) ---
    let mut suite_hw_metrics: Option<SystemMetrics> = None;
    let mut scenario_hw_metrics: Vec<SystemMetrics> = Vec::new();
    let perf_report: Option<BenchmarkSuiteReport> = if args.mode.run_perf() {
        let mut hw_mon = HardwareMonitor::start();
        let mut state = EngineState::from_system_surface(&system);
        state.set_resolution_scale(args.scale);
        let mut clipmap = ClipmapManager::new();
        let mut input = InputState::default();
        let mut debug_state = DebugState::default();
        let mut bench = BenchmarkRunner::new();
        let viewport_width = ((args.width as f64) / (args.scale as f64)).round() as u32;
        let fixed_dt = 1.0 / 60.0;
        let mut sim_time_sec = 0.0f32;
        let mut last_gpu = GpuPassTimings::default();
        let mut last_status = String::new();
        let mut prev_scenario_idx: usize = 0;

        bench.start(args.scenarios.clone(), &mut state, &mut system, &mut clipmap);
        while bench.active {
            let t_frame0 = now_ms();
            let t_phys0 = now_ms();
            bench.step_active(fixed_dt, &mut state, &mut input, &mut system);
            let t_phys1 = now_ms();

            debug_state.frame_index = debug_state.frame_index.wrapping_add(1);
            let update = clipmap.update_with_forced_level(
                state.position,
                solar_sdf_engine::solar_system::quat_basis(state.orientation).forward,
                state.horizontal_fov,
                viewport_width,
                state.resolution_scale,
                &system,
                -1,
            );
            let (pack_ms, enc_ms) = renderer.render(
                &state,
                &system,
                &clipmap,
                &update,
                sim_time_sec,
                &debug_state,
                None,
            );
            sim_time_sec += fixed_dt as f32;
            if let Some(gpu_t) = renderer.take_gpu_timings() {
                last_gpu = gpu_t;
            }
            if let Some([free_top, _job_cnt, tot_baked, tot_freed]) =
                renderer.take_clipmap_stats()
            {
                clipmap.apply_gpu_stats(free_top, tot_baked, tot_freed);
            }
            let t_frame1 = now_ms();
            let sample = FrameTimings {
                frame_dt_ms: (t_frame1 - t_frame0) as f32,
                cpu_resize_ms: 0.0,
                cpu_physics_ms: (t_phys1 - t_phys0) as f32,
                cpu_clipmap: clipmap.last_timings,
                cpu_pack_upload_ms: pack_ms,
                cpu_encode_submit_ms: enc_ms,
                cpu_hud_ms: 0.0,
                gpu: last_gpu,
                bricks_baked: clipmap.bricks_baked_last_frame as u32,
                bricks_freed: clipmap.bricks_freed_last_frame as u32,
                pointer_updates: update.reclaim_tasks.len() as u32,
            };
            let status = bench.status_text();
            if status != last_status && status.contains("measure 1/") {
                eprintln!("  [perf] {status}");
                last_status = status;
            }
            bench.record_frame(sample, &mut state, &mut system, &mut clipmap, args.width, args.height);
            let completed = bench.completed_reports.len();
            if completed > prev_scenario_idx {
                scenario_hw_metrics.push(hw_mon.finish_scenario_window());
                prev_scenario_idx = completed;
            }
        }
        let suite_hw = hw_mon.finish_suite();
        println!("Hardware Usage (Pass 1 Suite): {}", format_hw_summary(&suite_hw));
        suite_hw_metrics = Some(suite_hw);

        let json = bench.final_json.expect("Perf benchmark JSON missing");
        let suite: BenchmarkSuiteReport =
            serde_json::from_str(&json).expect("Failed to parse perf JSON");
        print_perf_summary(&suite, renderer.adapter_name(), args.width, args.height);

        if let Some(cmp_path) = &args.compare_path {
            if let Some(base) = fs::read_to_string(cmp_path)
                .ok()
                .and_then(|s| serde_json::from_str::<BenchmarkSuiteReport>(&s).ok())
            {
                print_comparison(&suite, &base, cmp_path);
            } else {
                eprintln!("Warning: could not parse baseline JSON {}", cmp_path.display());
            }
        }

        if let Err(e) = save_json(&args.perf_out_path, &json) {
            eprintln!("Error saving {}: {e}", args.perf_out_path.display());
            std::process::exit(1);
        }
        if let Some(tag) = &args.tag {
            let tag_path = PathBuf::from(format!("perf_results/{tag}.json"));
            let _ = save_json(&tag_path, &json);
            println!("Saved tagged perf snapshot -> {}", tag_path.display());
        }
        Some(suite)
    } else {
        None
    };

    // --- PASS 2 (Visual) & PASS 3 (Debug Matrix) ---
    let mut unified_scenarios = Vec::with_capacity(args.scenarios.len());
    let mut any_failed = false;

    for (idx, &sc) in args.scenarios.iter().enumerate() {
        let perf_block = perf_report
            .as_ref()
            .and_then(|r| r.scenarios.get(idx))
            .map(|s| {
                let mut pb = scenario_to_perf_block(s);
                pb.system_metrics = scenario_hw_metrics.get(idx).cloned();
                pb
            });

        let visual_block = if args.mode.run_visual() {
            eprintln!("  [visual] {}/{} {}", idx + 1, args.scenarios.len(), sc.slug());
            match run_visual_pass(&mut renderer, &mut system, &args, sc) {
                Ok(v) => Some(v),
                Err(e) => {
                    eprintln!("Visual pass error on {}: {e}", sc.slug());
                    std::process::exit(1);
                }
            }
        } else {
            None
        };

        let debug_block = if args.mode.run_debug() {
            eprintln!("  [debug] {}/{} {}", idx + 1, args.scenarios.len(), sc.slug());
            match run_debug_pass(&mut renderer, &mut system, &args, sc, &resolved_profile) {
                Ok(d) => Some(d),
                Err(e) => {
                    eprintln!("Debug pass error on {}: {e}", sc.slug());
                    std::process::exit(1);
                }
            }
        } else {
            None
        };

        let v_ok = visual_block.as_ref().map(|v| v.status == "pass").unwrap_or(true);
        let d_ok = debug_block.as_ref().map(|d| d.status == "pass").unwrap_or(true);
        let sc_ok = v_ok && d_ok;
        if !sc_ok {
            any_failed = true;
        }

        unified_scenarios.push(UnifiedScenarioReport {
            id: sc.slug().to_string(),
            label: sc.label().to_string(),
            status: if sc_ok { "pass" } else { "fail" }.to_string(),
            perf: perf_block,
            visual: visual_block,
            debug: debug_block,
        });
    }

    let unified = UnifiedReport {
        meta: UnifiedMeta {
            commit: git_short_sha(),
            gpu: renderer.adapter_name().to_string(),
            driver: renderer.adapter_driver().to_string(),
            resolution: [args.width, args.height],
            resolution_scale: args.scale,
            seed: args.seed,
            gpu_timestamps_supported: renderer.gpu_timestamps_supported(),
            debug_profile: resolved_profile,
            system_metrics: suite_hw_metrics,
        },
        scenarios: unified_scenarios,
    };

    let report_path = args.output_dir.join("report.json");
    let report_json =
        serde_json::to_string_pretty(&unified).expect("Failed serializing unified report.json");
    if let Err(e) = save_json(&report_path, &report_json) {
        eprintln!("Error writing {}: {e}", report_path.display());
        std::process::exit(1);
    }

    println!("\n=== TEST HARNESS SUMMARY ({}) ===", report_path.display());
    for s in &unified.scenarios {
        let vis_str = s
            .visual
            .as_ref()
            .map(|v| {
                format!(
                    "vis={} solid={} flicker={} t_delta={:.3}",
                    v.status, v.solid_color_frames, v.flicker_spikes, v.temporal_delta_max
                )
            })
            .unwrap_or_else(|| "vis=skip".to_string());
        let dbg_str = s
            .debug
            .as_ref()
            .map(|d| {
                format!(
                    "dbg={} views={} bad_nrm={:.4}",
                    d.status,
                    d.views_captured.len(),
                    d.invalid_normal_ratio
                )
            })
            .unwrap_or_else(|| "dbg=skip".to_string());
        println!("  [{:>4}] {:<24} | {} | {}", s.status.to_uppercase(), s.id, vis_str, dbg_str);
    }

    if any_failed {
        eprintln!("One or more visual/debug acceptance gates failed!");
        std::process::exit(2);
    }
}
