//! Headless native WebGPU/wgpu performance benchmark runner.
//!
//! Runs the exact same 6 deterministic `BenchmarkRunner` scenarios, WGSL shaders,
//! clipmap streaming code, and hardware GPU `TIMESTAMP_QUERY` pass timers as `?bench=1`,
//! prints a structured breakdown to stdout, and auto-saves JSON results into `perf_results/`.
//!
//! Compiled ONLY with `--features native_bench` — zero effect on `wasm32` production builds.

use std::fs;
use std::path::{Path, PathBuf};

use solar_sdf_engine::clipmap::ClipmapManager;
use solar_sdf_engine::debug::DebugState;
use solar_sdf_engine::profiler::{
    ALL_SCENARIOS, BenchmarkRunner, BenchmarkSuiteReport, DemoScenarioId, FrameTimings,
    GpuPassTimings, now_ms,
};
use solar_sdf_engine::renderer::WebGpuRenderer;
use solar_sdf_engine::solar_system::{DEFAULT_SEED, SolarSystem};
use solar_sdf_engine::state::{EngineState, InputState};

struct CliArgs {
    width: u32,
    height: u32,
    scale: f32,
    seed: u64,
    scenarios: Vec<DemoScenarioId>,
    out_path: PathBuf,
    tag: Option<String>,
    compare_path: Option<PathBuf>,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut width = 960u32;
    let mut height = 427u32;
    let mut scale = 0.50f32;
    let mut seed = DEFAULT_SEED;
    let mut scenario_filter: Option<String> = None;
    let mut out_path = PathBuf::from("perf_results/latest.json");
    let mut tag: Option<String> = None;
    let mut compare_path: Option<PathBuf> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!(
                    "Usage: perf_bench [OPTIONS]\n\
                     \n\
                     Options:\n\
                       --width <u32>          Render width in pixels (default: 960)\n\
                       --height <u32>         Render height in pixels (default: 427)\n\
                       --scale <f32>          Resolution scale for LOD pixel_angle (default: 0.5)\n\
                       --seed <u64>           Solar system seed (default: {DEFAULT_SEED})\n\
                       --scenario <id|idx>    Run one scenario (e.g. 01, surface_cold_stream, or all)\n\
                       --out <path>           Output JSON path (default: perf_results/latest.json)\n\
                       --tag <name>           Also save snapshot to perf_results/<name>.json\n\
                       --compare <path>       Compare results against a baseline JSON file\n"
                );
                std::process::exit(0);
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
            "--scenario" => {
                let v = args.next().ok_or("--scenario requires a value")?;
                scenario_filter = Some(v);
            }
            "--out" => {
                let v = args.next().ok_or("--out requires a value")?;
                out_path = PathBuf::from(v);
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
            let f_low = f.to_ascii_lowercase();
            let matched: Vec<DemoScenarioId> = ALL_SCENARIOS
                .iter()
                .copied()
                .enumerate()
                .filter(|(i, s)| {
                    format!("{:02}", i + 1) == f_low
                        || format!("{}", i + 1) == f_low
                        || s.slug().to_ascii_lowercase().contains(&f_low)
                })
                .map(|(_, s)| s)
                .collect();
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
        scenarios,
        out_path,
        tag,
        compare_path,
    })
}

fn save_json(path: &Path, json: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create dir {}: {e}", parent.display()))?;
        }
    }
    fs::write(path, json).map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

fn print_summary(report: &BenchmarkSuiteReport, adapter: &str, width: u32, height: u32) {
    println!("\n=== SOLAR SDF ENGINE — HEADLESS NATIVE PERFORMANCE BENCHMARK ===");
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
        "{:<26} {:>6} {:>15} {:>9} {:>15} {:<24} {:<22} {:>6} {:<16}",
        "Scenario",
        "FPS",
        "Wall avg/p95",
        "CPU avg",
        "GPU avg/p95",
        "Top GPU Pass",
        "Top CPU Stage",
        "Bricks",
        "Levels"
    );
    println!("{}", "-".repeat(148));
    for s in &report.scenarios {
        println!(
            "{:<26} {:>6.1} {:>7.1}/{:<7.1} {:>7.2}ms {:>7.2}/{:<7.2} {:<24} {:<22} {:>6} {:<16}",
            s.id,
            s.avg_fps,
            s.frame_dt.avg_ms,
            s.frame_dt.p95_ms,
            s.cpu_total.avg_ms,
            s.gpu_total.avg_ms,
            s.gpu_total.p95_ms,
            s.top_gpu_pass,
            s.top_cpu_stage,
            s.bricks_baked_total,
            s.active_levels_end,
        );
    }

    println!("\n--- Detailed GPU Pass Breakdown (avg ms) ---");
    println!(
        "{:<26} {:>8} {:>8} {:>10} {:>8} {:>8} {:>8} {:>8} | {:>9}",
        "Scenario",
        "PtrUpd",
        "Bake",
        "Raymarch",
        "SubPix",
        "BloomH",
        "BloomV",
        "Comp",
        "GPU Total"
    );
    println!("{}", "-".repeat(104));
    for s in &report.scenarios {
        println!(
            "{:<26} {:>8.3} {:>8.3} {:>10.3} {:>8.3} {:>8.3} {:>8.3} {:>8.3} | {:>8.3}ms",
            s.id,
            s.gpu_update_pointers_avg_ms,
            s.gpu_bake_bricks_avg_ms,
            s.gpu_raymarch_avg_ms,
            s.gpu_subpixel_avg_ms,
            s.gpu_bloom_h_avg_ms,
            s.gpu_bloom_v_avg_ms,
            s.gpu_composite_avg_ms,
            s.gpu_total.avg_ms,
        );
    }

    println!("\n--- Detailed CPU Stage Breakdown (avg ms) ---");
    println!(
        "{:<26} {:>7} {:>8} {:>8} {:>8} {:>7} {:>8} {:>8} | {:>9}",
        "Scenario",
        "Phys",
        "Cl.Class",
        "Cl.Scrl",
        "Cl.Scan",
        "Cl.Mask",
        "Pack/Up",
        "Encode",
        "CPU Total"
    );
    println!("{}", "-".repeat(104));
    for s in &report.scenarios {
        println!(
            "{:<26} {:>7.3} {:>8.3} {:>8.3} {:>8.3} {:>7.3} {:>8.3} {:>8.3} | {:>8.3}ms",
            s.id,
            s.cpu_physics_avg_ms,
            s.cpu_clipmap_classify_avg_ms,
            s.cpu_clipmap_scroll_avg_ms,
            s.cpu_clipmap_scan_avg_ms,
            s.cpu_clipmap_bitmask_avg_ms,
            s.cpu_pack_upload_avg_ms,
            s.cpu_encode_submit_avg_ms,
            s.cpu_total.avg_ms,
        );
    }
}

fn print_comparison(current: &BenchmarkSuiteReport, baseline: &BenchmarkSuiteReport, base_path: &Path) {
    println!("\n--- Comparison vs {} ---", base_path.display());
    println!(
        "{:<26} {:>10} {:>10} {:>10} | {:>9} {:>9} {:>10}",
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
                "{:<26} {:>8.2}ms {:>8.2}ms {:>+6.1}% ({:+.1}) | {:>7.2}ms {:>7.2}ms {:>+6.1}%",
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

    let system = SolarSystem::generate(args.seed);
    let mut state = EngineState::from_system_surface(&system);
    state.set_resolution_scale(args.scale);
    let mut clipmap = ClipmapManager::new();
    let mut input = InputState::default();
    let mut debug_state = DebugState::default(); // Production fast-path shaders (mode=0, overlays=0)
    let mut bench = BenchmarkRunner::new();

    let viewport_width = ((args.width as f64) / (args.scale as f64)).round() as u32;
    let fixed_dt = 1.0 / 60.0;
    let mut sim_time_sec = 0.0f32;

    bench.start(args.scenarios.clone(), &mut state, &system, &mut clipmap);
    eprintln!(
        "Running {} scenario(s) on {} at {}x{} (scale {:.2}x)...",
        args.scenarios.len(),
        renderer.adapter_name(),
        args.width,
        args.height,
        args.scale
    );

    let mut last_status = String::new();
    let mut last_gpu = GpuPassTimings::default();

    while bench.active {
        let t_frame0 = now_ms();

        let t_phys0 = now_ms();
        bench.drive_input(&mut input);
        state.step(&mut input, fixed_dt, &system);
        let t_phys1 = now_ms();

        debug_state.frame_index = debug_state.frame_index.wrapping_add(1);
        let update = clipmap.update_with_forced_level(
            state.position,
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
            bricks_baked: update.brick_jobs.len() as u32,
            bricks_freed: clipmap.bricks_freed_last_frame as u32,
            pointer_updates: update.pointer_updates.len() as u32,
        };

        let status = bench.status_text();
        if status != last_status && (status.contains("warmup 0/") || status.contains("measure 0/")) {
            eprintln!("  {status}");
            last_status = status;
        }

        bench.record_frame(
            sample,
            &mut state,
            &system,
            &mut clipmap,
            args.width,
            args.height,
        );
    }

    let json = bench
        .final_json
        .clone()
        .expect("Benchmark finished without producing JSON report");
    let report: BenchmarkSuiteReport =
        serde_json::from_str(&json).expect("Generated benchmark JSON failed to deserialize");

    print_summary(&report, renderer.adapter_name(), args.width, args.height);

    if let Some(cmp_path) = &args.compare_path {
        match fs::read_to_string(cmp_path)
            .ok()
            .and_then(|s| serde_json::from_str::<BenchmarkSuiteReport>(&s).ok())
        {
            Some(base) => print_comparison(&report, &base, cmp_path),
            None => eprintln!("Warning: could not read baseline JSON from {}", cmp_path.display()),
        }
    }

    if let Err(e) = save_json(&args.out_path, &json) {
        eprintln!("Error saving report: {e}");
        std::process::exit(1);
    }
    println!("\nSaved JSON report -> {}", args.out_path.display());

    if let Some(tag) = &args.tag {
        let tag_path = PathBuf::from(format!("perf_results/{tag}.json"));
        if let Err(e) = save_json(&tag_path, &json) {
            eprintln!("Error saving tagged report: {e}");
            std::process::exit(1);
        }
        println!("Saved tagged snapshot -> {}", tag_path.display());
    }
}
