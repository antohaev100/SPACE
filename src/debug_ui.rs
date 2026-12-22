//! Feature-gated debug HUD drawer, 54-bit occupancy strip, sparkline monitor,
//! 3D brick atlas PiP slice inspector, Click-to-Probe tooltip, and 2D screen-space overlays.
//! Compiled ONLY under `#[cfg(all(target_arch = "wasm32", feature = "debug_vis"))]`.

use wasm_bindgen::{Clamped, JsCast};

use crate::clipmap::{
    ATLAS_MAX_BRICKS, ATLAS_TEXEL_DIM, ATLAS_TEXEL_DIM_Z, BRICK_RES, CLIPMAP_LEVELS,
    ClipmapManager, MAX_BRICKS_PER_FRAME, brick_index_to_atlas_origin, voxel_spacing_at_level,
};
use crate::debug::{
    DEBUG_MODE_NAMES, DebugState, FLAG_DISABLE_OCTAVE_FADE, OVL_DOMINANT_LIGHT,
    OVL_SUBPIXEL_RETICLES, OVERLAY_LABELS, ProbeSnapshot, SPARKLINE_HISTORY, TIER_ANALYTICAL,
    TIER_BRICKS, TIER_SUBPIXEL,
};
use crate::profiler::{
    ALL_SCENARIOS, BenchmarkRunner, FrameProfiler, PERF_HISTORY_LEN,
};
use crate::solar_system::{
    SolarSystem, quat_basis, v3_add, v3_dot, v3_len, v3_sub,
};
use crate::state::{EngineState, format_scale};

const DEBUG_CSS: &str = r#"
#debug-toggle-btn {
  position: fixed; top: 14px; right: 14px; z-index: 35;
  background: rgba(7, 10, 17, 0.88); border: 1px solid #f59e0b; color: #fbbf24;
  padding: 5px 9px; font: 600 11px ui-monospace, Menlo, Consolas, monospace; cursor: pointer;
}
#debug-drawer {
  position: fixed; top: 46px; right: 14px; bottom: 14px; width: 320px; z-index: 35;
  background: rgba(7, 10, 17, 0.92); border: 1px solid #334155;
  padding: 10px; overflow-y: auto; display: none; flex-direction: column; gap: 10px;
  font: 11px ui-monospace, Menlo, Consolas, monospace; color: #e2e8f0;
}
#debug-drawer.open { display: flex; }
.dbg-sec { border-top: 1px solid #1e293b; padding-top: 8px; display: flex; flex-direction: column; gap: 5px; }
.dbg-sec:first-child { border-top: none; padding-top: 0; }
.dbg-title { color: #f59e0b; font-weight: 700; text-transform: uppercase; font-size: 10px; letter-spacing: 0.08em; }
.dbg-row { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
.dbg-check { display: flex; align-items: center; gap: 6px; cursor: pointer; font-size: 11px; color: #cbd5e1; }
.dbg-check input { accent-color: #f59e0b; }
#dbg-mode-select {
  width: 100%; background: #0b111e; color: #f8fafc; border: 1px solid #334155; padding: 4px 6px; font: inherit;
}
#dbg-bitmask-strip {
  display: grid; grid-template-columns: repeat(18, 1fr); gap: 2px;
}
.dbg-bit {
  height: 14px; font-size: 8px; line-height: 14px; text-align: center; cursor: pointer;
  background: #0f172a; border: 1px solid #1e293b; color: #64748b; user-select: none;
}
.dbg-bit.pop { background: #065f46; color: #d1fae5; border-color: #10b981; }
.dbg-bit.cam { box-shadow: inset 0 0 0 1px #38bdf8; }
.dbg-bit.forced { background: #86198f; color: #fdf4ff; border-color: #e879f9; }
.dbg-bar-bg { width: 100%; height: 8px; background: #0f172a; border: 1px solid #1e293b; }
#dbg-atlas-bar { height: 100%; width: 0%; background: #f59e0b; }
#dbg-sparkline { width: 100%; height: 54px; background: #060911; border: 1px solid #1e293b; display: block; }
#dbg-perf-graph { width: 100%; height: 84px; background: #060911; border: 1px solid #1e293b; display: block; }
.dbg-stack-bar { width: 100%; height: 11px; display: flex; background: #0f172a; border: 1px solid #1e293b; overflow: hidden; }
.dbg-legend { display: grid; grid-template-columns: 1fr 1fr; gap: 2px 6px; font-size: 9.5px; color: #cbd5e1; }
.dbg-leg-item { display: flex; align-items: center; justify-content: space-between; gap: 4px; }
.dbg-dot { display: inline-block; width: 7px; height: 7px; margin-right: 4px; flex-shrink: 0; }
#dbg-bench-select { width: 100%; background: #0b111e; color: #f8fafc; border: 1px solid #334155; padding: 4px 6px; font: inherit; }
#dbg-bench-table { width: 100%; border-collapse: collapse; font-size: 9.5px; color: #cbd5e1; }
#dbg-bench-table th, #dbg-bench-table td { border-bottom: 1px solid #1e293b; padding: 3px 2px; text-align: left; }
#dbg-bench-table th { color: #94a3b8; font-weight: 600; }
#dbg-pip-canvas { width: 160px; height: 160px; background: #060911; border: 1px solid #334155; image-rendering: pixelated; align-self: center; }
.dbg-mono-box { background: #060911; border: 1px solid #1e293b; padding: 6px; font-size: 10px; line-height: 1.45; white-space: pre-wrap; color: #cbd5e1; }
#debug-overlay-2d { position: fixed; inset: 0; width: 100vw; height: 100vh; pointer-events: none; z-index: 25; }
#debug-probe-tooltip {
  position: fixed; z-index: 40; display: none; max-width: 310px;
  background: rgba(6, 9, 17, 0.95); border: 1px solid #38bdf8; padding: 8px 10px;
  font: 10.5px/1.45 ui-monospace, Menlo, Consolas, monospace; color: #e2e8f0;
  box-shadow: 0 6px 24px rgba(0,0,0,0.65);
}
#debug-probe-tooltip button { margin-top: 6px; margin-right: 4px; padding: 3px 6px; font-size: 10px; }
"#;

pub struct DebugUi {
    pub drawer: web_sys::Element,
    pub mode_select: web_sys::HtmlSelectElement,
    pub heatmap_slider: web_sys::HtmlInputElement,
    pub heatmap_val: web_sys::Element,
    pub slice_slider: web_sys::HtmlInputElement,
    pub slice_val: web_sys::Element,
    pub freeze_check: web_sys::HtmlInputElement,
    pub octave_slider: web_sys::HtmlInputElement,
    pub octave_val: web_sys::Element,
    pub nofade_check: web_sys::HtmlInputElement,
    pub tier_bricks_check: web_sys::HtmlInputElement,
    pub tier_anal_check: web_sys::HtmlInputElement,
    pub tier_sub_check: web_sys::HtmlInputElement,
    pub overlay_checks: Vec<(u32, web_sys::HtmlInputElement)>,
    pub bit_cells: Vec<web_sys::Element>,
    pub forced_label: web_sys::Element,
    pub atlas_text: web_sys::Element,
    pub atlas_bar: web_sys::Element,
    pub stream_text: web_sys::Element,
    pub sparkline_canvas: web_sys::HtmlCanvasElement,
    pub precision_box: web_sys::Element,
    pub pip_check: web_sys::HtmlInputElement,
    pub pip_slider: web_sys::HtmlInputElement,
    pub pip_label: web_sys::Element,
    pub pip_clear_btn: web_sys::Element,
    pub pip_canvas: web_sys::HtmlCanvasElement,
    pub overlay_canvas: web_sys::HtmlCanvasElement,
    pub probe_tooltip: web_sys::Element,
    pub probe_body: web_sys::Element,
    pub probe_pip_btn: web_sys::Element,
    pub probe_close_btn: web_sys::Element,
    pub toggle_btn: web_sys::Element,
    // Performance profiler & demo runner elements
    pub perf_summary: web_sys::Element,
    pub cpu_bar: web_sys::Element,
    pub cpu_legend: web_sys::Element,
    pub gpu_bar: web_sys::Element,
    pub gpu_legend: web_sys::Element,
    pub perf_graph: web_sys::HtmlCanvasElement,
    pub bench_select: web_sys::HtmlSelectElement,
    pub bench_run_btn: web_sys::Element,
    pub bench_stop_btn: web_sys::Element,
    pub bench_copy_btn: web_sys::Element,
    pub bench_status: web_sys::Element,
    pub bench_results: web_sys::Element,
}

impl DebugUi {
    pub fn mount(doc: &web_sys::Document) -> Result<Self, String> {
        let body = doc.body().ok_or("Missing document.body")?;

        let style = doc.create_element("style").map_err(|_| "style")?;
        style.set_text_content(Some(DEBUG_CSS));
        body.append_child(&style).map_err(|_| "append style")?;

        // 2D Screen-space overlay canvas (for Bits 5 & 7)
        let overlay_canvas = doc
            .create_element("canvas")
            .map_err(|_| "canvas")?
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .map_err(|_| "canvas cast")?;
        overlay_canvas.set_id("debug-overlay-2d");
        body.append_child(&overlay_canvas)
            .map_err(|_| "append overlay")?;

        // Top-right toggle button
        let toggle_btn = doc.create_element("button").map_err(|_| "btn")?;
        toggle_btn.set_id("debug-toggle-btn");
        toggle_btn.set_text_content(Some("Debug (`)"));
        body.append_child(&toggle_btn)
            .map_err(|_| "append toggle")?;

        // Collapsible debug drawer
        let drawer = doc.create_element("aside").map_err(|_| "drawer")?;
        drawer.set_id("debug-drawer");

        // Build drawer structure cleanly
        let mut mode_opts = String::new();
        for (i, name) in DEBUG_MODE_NAMES.iter().enumerate() {
            mode_opts.push_str(&format!(r#"<option value="{i}">{name}</option>"#));
        }

        let mut ovl_html = String::new();
        for (bit, label) in OVERLAY_LABELS {
            ovl_html.push_str(&format!(
                r#"<label class="dbg-check"><input type="checkbox" id="dbg-ovl-{bit}" /> {label}</label>"#
            ));
        }

        let mut bits_html = String::new();
        for l in 0..CLIPMAP_LEVELS {
            bits_html.push_str(&format!(
                r#"<div class="dbg-bit" id="dbg-bit-{l}" title="Level {l} (click to force)">{l}</div>"#
            ));
        }

        let mut bench_opts = format!(
            r#"<option value="all">All {} Benchmark Scenarios</option>"#,
            ALL_SCENARIOS.len()
        );
        for (i, sc) in ALL_SCENARIOS.iter().enumerate() {
            bench_opts.push_str(&format!(r#"<option value="{i}">{}</option>"#, sc.label()));
        }

        let max_z = ATLAS_TEXEL_DIM_Z - 1;
        let drawer_html = format!(
            r#"
            <div class="dbg-sec">
              <div class="dbg-row">
                <span class="dbg-title">Performance Profiler &amp; Demos</span>
                <span id="dbg-perf-summary" style="font-size:10px;color:#38bdf8;">-- ms</span>
              </div>
              <div style="font-size:9.5px;color:#94a3b8;">CPU Frame Breakdown</div>
              <div id="dbg-cpu-bar" class="dbg-stack-bar"></div>
              <div id="dbg-cpu-legend" class="dbg-legend"></div>
              <div style="font-size:9.5px;color:#94a3b8;margin-top:2px;">GPU Pass Breakdown (WebGPU Timestamps)</div>
              <div id="dbg-gpu-bar" class="dbg-stack-bar"></div>
              <div id="dbg-gpu-legend" class="dbg-legend"></div>
              <canvas id="dbg-perf-graph" width="290" height="84"></canvas>
              <select id="dbg-bench-select">{bench_opts}</select>
              <div class="dbg-row">
                <button id="dbg-bench-run" type="button" style="flex:1;background:#f59e0b;border-color:#f59e0b;color:#06080e;font-weight:700;">Run Perf Demo</button>
                <button id="dbg-bench-stop" type="button" style="padding:5px 7px;">Stop</button>
                <button id="dbg-bench-copy" type="button" style="padding:5px 7px;">Copy JSON</button>
              </div>
              <div id="dbg-bench-status" style="font-size:10px;color:#94a3b8;">Idle</div>
              <div id="dbg-bench-results"></div>
            </div>

            <div class="dbg-sec">
              <div class="dbg-title">View Mode ([ / ] / 0)</div>
              <select id="dbg-mode-select">{mode_opts}</select>
              <div class="dbg-row"><span>Heatmap Max</span><span id="dbg-hm-val">64</span></div>
              <input id="dbg-hm-slider" type="range" min="8" max="128" step="4" value="64" />
              <div class="dbg-row"><span>Iso-Slice Dist (m)</span><span id="dbg-sl-val">24.0</span></div>
              <input id="dbg-sl-slider" type="range" min="1" max="500" step="1" value="24" />
            </div>

            <div class="dbg-sec">
              <div class="dbg-title">Composable Overlays</div>
              {ovl_html}
            </div>

            <div class="dbg-sec">
              <div class="dbg-title">Overrides &amp; Tier Isolation</div>
              <label class="dbg-check"><input type="checkbox" id="dbg-freeze" /> Freeze Clipmap Streaming (F)</label>
              <div class="dbg-row"><span>Max Octave (-1=Auto)</span><span id="dbg-oct-val">Auto</span></div>
              <input id="dbg-oct-slider" type="range" min="-1" max="15" step="1" value="-1" />
              <label class="dbg-check"><input type="checkbox" id="dbg-nofade" /> Disable Smooth Octave Fade</label>
              <div class="dbg-row">
                <label class="dbg-check"><input type="checkbox" id="dbg-t1" checked /> T1 Bricks</label>
                <label class="dbg-check"><input type="checkbox" id="dbg-t2" checked /> T2 Analyt</label>
                <label class="dbg-check"><input type="checkbox" id="dbg-t3" checked /> T3 Dots</label>
              </div>
            </div>

            <div class="dbg-sec">
              <div class="dbg-row">
                <span class="dbg-title">54-Bit Occupancy Mask</span>
                <span id="dbg-forced-label">Auto</span>
              </div>
              <div id="dbg-bitmask-strip">{bits_html}</div>
            </div>

            <div class="dbg-sec">
              <div class="dbg-row">
                <span class="dbg-title">Brick Atlas &amp; Streaming</span>
                <span id="dbg-atlas-text">0 / {ATLAS_MAX_BRICKS}</span>
              </div>
              <div class="dbg-bar-bg"><div id="dbg-atlas-bar"></div></div>
              <div id="dbg-stream-text" style="font-size:10px;color:#94a3b8;">Baked: 0 | Freed: 0 | 0.0 MB/s</div>
              <canvas id="dbg-sparkline" width="290" height="54"></canvas>
            </div>

            <div class="dbg-sec">
              <div class="dbg-title">Scale &amp; Precision Readout</div>
              <div id="dbg-precision-box" class="dbg-mono-box">Alt+Click canvas to probe pixel</div>
            </div>

            <div class="dbg-sec">
              <div class="dbg-row">
                <label class="dbg-check"><input type="checkbox" id="dbg-pip-enable" /> 3D Brick Atlas Slice (PiP)</label>
                <button id="dbg-pip-clear" type="button" style="padding:2px 5px;font-size:10px;">Full Atlas</button>
              </div>
              <div class="dbg-row"><span>Z Slice</span><span id="dbg-pip-label">Z=0 / {max_z}</span></div>
              <input id="dbg-pip-slider" type="range" min="0" max="{max_z}" step="1" value="0" />
              <canvas id="dbg-pip-canvas" width="256" height="256"></canvas>
            </div>
            "#
        );
        drawer.set_inner_html(&drawer_html);
        body.append_child(&drawer).map_err(|_| "append drawer")?;

        // Floating Click-to-Probe tooltip
        let probe_tooltip = doc.create_element("div").map_err(|_| "tooltip")?;
        probe_tooltip.set_id("debug-probe-tooltip");
        probe_tooltip.set_inner_html(
            r#"<div id="dbg-probe-body" style="white-space:pre-wrap;"></div>
               <div>
                 <button id="dbg-probe-pip" type="button">Inspect Brick in PiP</button>
                 <button id="dbg-probe-close" type="button">Close</button>
               </div>"#,
        );
        body.append_child(&probe_tooltip)
            .map_err(|_| "append tooltip")?;

        let by_id = |id: &str| {
            doc.get_element_by_id(id)
                .ok_or_else(|| format!("Missing debug element #{id}"))
        };
        let input_by_id = |id: &str| {
            by_id(id)?
                .dyn_into::<web_sys::HtmlInputElement>()
                .map_err(|_| format!("#{id} not input"))
        };

        let mut overlay_checks = Vec::with_capacity(OVERLAY_LABELS.len());
        for (bit, _) in OVERLAY_LABELS {
            overlay_checks.push((bit, input_by_id(&format!("dbg-ovl-{bit}"))?));
        }
        let mut bit_cells = Vec::with_capacity(CLIPMAP_LEVELS);
        for l in 0..CLIPMAP_LEVELS {
            bit_cells.push(by_id(&format!("dbg-bit-{l}"))?);
        }

        Ok(Self {
            drawer,
            mode_select: by_id("dbg-mode-select")?
                .dyn_into::<web_sys::HtmlSelectElement>()
                .map_err(|_| "select cast")?,
            heatmap_slider: input_by_id("dbg-hm-slider")?,
            heatmap_val: by_id("dbg-hm-val")?,
            slice_slider: input_by_id("dbg-sl-slider")?,
            slice_val: by_id("dbg-sl-val")?,
            freeze_check: input_by_id("dbg-freeze")?,
            octave_slider: input_by_id("dbg-oct-slider")?,
            octave_val: by_id("dbg-oct-val")?,
            nofade_check: input_by_id("dbg-nofade")?,
            tier_bricks_check: input_by_id("dbg-t1")?,
            tier_anal_check: input_by_id("dbg-t2")?,
            tier_sub_check: input_by_id("dbg-t3")?,
            overlay_checks,
            bit_cells,
            forced_label: by_id("dbg-forced-label")?,
            atlas_text: by_id("dbg-atlas-text")?,
            atlas_bar: by_id("dbg-atlas-bar")?,
            stream_text: by_id("dbg-stream-text")?,
            sparkline_canvas: by_id("dbg-sparkline")?
                .dyn_into::<web_sys::HtmlCanvasElement>()
                .map_err(|_| "sparkline cast")?,
            precision_box: by_id("dbg-precision-box")?,
            pip_check: input_by_id("dbg-pip-enable")?,
            pip_slider: input_by_id("dbg-pip-slider")?,
            pip_label: by_id("dbg-pip-label")?,
            pip_clear_btn: by_id("dbg-pip-clear")?,
            pip_canvas: by_id("dbg-pip-canvas")?
                .dyn_into::<web_sys::HtmlCanvasElement>()
                .map_err(|_| "pip cast")?,
            overlay_canvas,
            probe_tooltip,
            probe_body: by_id("dbg-probe-body")?,
            probe_pip_btn: by_id("dbg-probe-pip")?,
            probe_close_btn: by_id("dbg-probe-close")?,
            toggle_btn,
            perf_summary: by_id("dbg-perf-summary")?,
            cpu_bar: by_id("dbg-cpu-bar")?,
            cpu_legend: by_id("dbg-cpu-legend")?,
            gpu_bar: by_id("dbg-gpu-bar")?,
            gpu_legend: by_id("dbg-gpu-legend")?,
            perf_graph: by_id("dbg-perf-graph")?
                .dyn_into::<web_sys::HtmlCanvasElement>()
                .map_err(|_| "perf_graph cast")?,
            bench_select: by_id("dbg-bench-select")?
                .dyn_into::<web_sys::HtmlSelectElement>()
                .map_err(|_| "bench_select cast")?,
            bench_run_btn: by_id("dbg-bench-run")?,
            bench_stop_btn: by_id("dbg-bench-stop")?,
            bench_copy_btn: by_id("dbg-bench-copy")?,
            bench_status: by_id("dbg-bench-status")?,
            bench_results: by_id("dbg-bench-results")?,
        })
    }

    pub fn sync_controls(&self, dbg: &DebugState) {
        self.drawer
            .set_class_name(if dbg.drawer_open { "open" } else { "" });
        self.mode_select.set_value(&dbg.mode.to_string());
        self.freeze_check.set_checked(dbg.freeze_streaming());
        self.nofade_check
            .set_checked((dbg.flags & FLAG_DISABLE_OCTAVE_FADE) != 0);
        self.tier_bricks_check
            .set_checked((dbg.tier_mask & TIER_BRICKS) != 0);
        self.tier_anal_check
            .set_checked((dbg.tier_mask & TIER_ANALYTICAL) != 0);
        self.tier_sub_check
            .set_checked((dbg.tier_mask & TIER_SUBPIXEL) != 0);
        self.heatmap_val
            .set_text_content(Some(&format!("{:.0}", dbg.heatmap_max)));
        self.slice_val
            .set_text_content(Some(&format!("{:.1}", dbg.slice_plane_dist)));
        self.octave_val.set_text_content(Some(&if dbg.max_octave_override < 0 {
            "Auto".to_string()
        } else {
            dbg.max_octave_override.to_string()
        }));
        self.forced_label.set_text_content(Some(&if dbg.forced_level < 0 {
            "Auto".to_string()
        } else {
            format!("Forced L{:02}", dbg.forced_level)
        }));
        for (bit, chk) in &self.overlay_checks {
            chk.set_checked((dbg.overlay_flags & *bit) != 0);
        }
        if let Some(bid) = dbg.pip_brick_id {
            self.pip_slider.set_max("7");
            let local_z = dbg.pip_slice_z.min(7);
            self.pip_slider.set_value(&local_z.to_string());
            self.pip_label
                .set_text_content(Some(&format!("Brick #{bid} Z={local_z}/7")));
        } else {
            let max_z = ATLAS_TEXEL_DIM_Z - 1;
            self.pip_slider.set_max(&max_z.to_string());
            self.pip_label.set_text_content(Some(&format!(
                "Z={} / {max_z}",
                dbg.pip_slice_z.min(max_z)
            )));
        }
    }

    pub fn update_telemetry(
        &self,
        dbg: &DebugState,
        state: &EngineState,
        system: &SolarSystem,
        clipmap: &ClipmapManager,
        canvas_w: u32,
        canvas_h: u32,
    ) {
        if !dbg.drawer_open {
            return;
        }

        // 1. 54-bit Occupancy Bitmask Strip
        for (l, cell) in self.bit_cells.iter().enumerate() {
            let pop = (clipmap.occupancy_mask & (1u64 << l)) != 0;
            let cam_in = clipmap.levels[l].active_this_frame;
            let forced = dbg.forced_level == l as i32;
            let mut cls = String::from("dbg-bit");
            if forced {
                cls.push_str(" forced");
            } else if pop {
                cls.push_str(" pop");
            }
            if cam_in {
                cls.push_str(" cam");
            }
            cell.set_class_name(&cls);
        }

        // 2. Brick Atlas & Streaming Monitor
        let used = clipmap.used_bricks();
        let pct = clipmap.utilization_pct();
        self.atlas_text
            .set_text_content(Some(&format!("{used} / {ATLAS_MAX_BRICKS} ({pct:.1}%)")));
        let _ = self
            .atlas_bar
            .set_attribute("style", &format!("width:{pct:.1}%;"));

        let last_idx = (dbg.history_head + SPARKLINE_HISTORY - 1) % SPARKLINE_HISTORY;
        let last = dbg.history[last_idx];
        self.stream_text.set_text_content(Some(&format!(
            "Baked: {}/{} | Freed: {} | {:.2} MB/s",
            last.baked, MAX_BRICKS_PER_FRAME, last.freed, last.upload_mb_s
        )));
        self.draw_sparkline(dbg);

        // 3. Scale & Precision Readout (debug_spec.md §5.3)
        let arcsec_px = clipmap.pixel_angle * (180.0 / std::f64::consts::PI) * 3600.0;
        let mut nearest_name = "Sol";
        let mut nearest_id = 0u32;
        let mut nearest_alt = f64::INFINITY;
        let mut split_cell = [0i64; 3];
        for p in &system.planets {
            let rel = v3_sub(state.position, p.position);
            let alt = v3_len(rel) - p.radius;
            if alt < nearest_alt {
                nearest_alt = alt;
                nearest_name = p.name;
                nearest_id = p.id;
                split_cell = [
                    rel[0].floor() as i64,
                    rel[1].floor() as i64,
                    rel[2].floor() as i64,
                ];
            }
        }
        for m in &system.moons {
            let rel = v3_sub(state.position, m.position);
            let alt = v3_len(rel) - m.radius;
            if alt < nearest_alt {
                nearest_alt = alt;
                nearest_name = m.name;
                nearest_id = m.id;
                split_cell = [
                    rel[0].floor() as i64,
                    rel[1].floor() as i64,
                    rel[2].floor() as i64,
                ];
            }
        }
        let info = format!(
            "scale: {}  |  res: {:.2}x ({}x{})\npixel_angle: {:.1} arcsec/px\ncam f64: ({:.2}, {:.2}, {:.2})\nnearest: {} (#{})  alt: {}\n1m split cell: ({}, {}, {})",
            format_scale(state.player_scale),
            state.resolution_scale,
            canvas_w,
            canvas_h,
            arcsec_px,
            state.position[0],
            state.position[1],
            state.position[2],
            nearest_name,
            nearest_id,
            format_scale(nearest_alt),
            split_cell[0],
            split_cell[1],
            split_cell[2],
        );
        self.precision_box.set_text_content(Some(&info));
    }

    fn draw_sparkline(&self, dbg: &DebugState) {
        let Ok(Some(ctx_val)) = self.sparkline_canvas.get_context("2d") else {
            return;
        };
        let Ok(ctx) = ctx_val.dyn_into::<web_sys::CanvasRenderingContext2d>() else {
            return;
        };
        let w = self.sparkline_canvas.width() as f64;
        let h = self.sparkline_canvas.height() as f64;
        ctx.set_fill_style_str("#060911");
        ctx.fill_rect(0.0, 0.0, w, h);

        // Cap reference line
        ctx.set_stroke_style_str("#1e293b");
        ctx.begin_path();
        ctx.move_to(0.0, 4.0);
        ctx.line_to(w, 4.0);
        ctx.stroke();

        let cap = MAX_BRICKS_PER_FRAME as f64;
        let step_x = w / (SPARKLINE_HISTORY as f64);

        // Freed bricks (magenta bars)
        ctx.set_fill_style_str("rgba(232,121,249,0.45)");
        for i in 0..SPARKLINE_HISTORY {
            let idx = (dbg.history_head + i) % SPARKLINE_HISTORY;
            let f_h = ((dbg.history[idx].freed as f64 / (cap * 2.0)).clamp(0.0, 1.0)) * (h - 6.0);
            if f_h > 0.5 {
                ctx.fill_rect(i as f64 * step_x, h - f_h, step_x.max(1.5), f_h);
            }
        }

        // Baked bricks (cyan line)
        ctx.set_stroke_style_str("#38bdf8");
        ctx.set_line_width(1.5);
        ctx.begin_path();
        for i in 0..SPARKLINE_HISTORY {
            let idx = (dbg.history_head + i) % SPARKLINE_HISTORY;
            let y = h - 2.0 - ((dbg.history[idx].baked as f64 / cap).clamp(0.0, 1.0)) * (h - 6.0);
            let x = i as f64 * step_x;
            if i == 0 {
                ctx.move_to(x, y);
            } else {
                ctx.line_to(x, y);
            }
        }
        ctx.stroke();
    }

    /// Renders raw r8snorm 3D Brick Atlas Z-slice data onto the PiP inspector canvas (debug_spec.md §5.4).
    pub fn draw_atlas_slice(&self, dbg: &DebugState, signed_slice: &[i8]) {
        if signed_slice.len() < (ATLAS_TEXEL_DIM * ATLAS_TEXEL_DIM) as usize {
            return;
        }
        let Ok(Some(ctx_val)) = self.pip_canvas.get_context("2d") else {
            return;
        };
        let Ok(ctx) = ctx_val.dyn_into::<web_sys::CanvasRenderingContext2d>() else {
            return;
        };

        let dim = ATLAS_TEXEL_DIM as usize;
        let mut rgba = vec![0u8; dim * dim * 4];

        if let Some(bid) = dbg.pip_brick_id {
            // Zoom single 8x8 brick to fill the 256x256 PiP canvas cleanly
            let [ox, oy, _oz] = brick_index_to_atlas_origin(bid);
            for py in 0..dim {
                let by = (py * BRICK_RES as usize) / dim;
                for px in 0..dim {
                    let bx = (px * BRICK_RES as usize) / dim;
                    let sx = (ox as usize + bx).min(dim - 1);
                    let sy = (oy as usize + by).min(dim - 1);
                    let v = signed_slice[sy * dim + sx];
                    let [r, g, b] = colorize_r8snorm(v);
                    let o = (py * dim + px) * 4;
                    rgba[o] = r;
                    rgba[o + 1] = g;
                    rgba[o + 2] = b;
                    rgba[o + 3] = 255;
                }
            }
        } else {
            for i in 0..(dim * dim) {
                let [r, g, b] = colorize_r8snorm(signed_slice[i]);
                let o = i * 4;
                rgba[o] = r;
                rgba[o + 1] = g;
                rgba[o + 2] = b;
                rgba[o + 3] = 255;
            }
        }

        if let Ok(img) = web_sys::ImageData::new_with_u8_clamped_array_and_sh(
            Clamped(&rgba),
            ATLAS_TEXEL_DIM,
            ATLAS_TEXEL_DIM,
        ) {
            let _ = ctx.put_image_data(&img, 0.0, 0.0);
        }
    }

    /// Renders 2D Canvas screen-space overlays: Bit 5 (Sub-Pixel Reticles) & Bit 7 (Dominant Light Vector).
    pub fn draw_2d_overlays(
        &self,
        dbg: &DebugState,
        state: &EngineState,
        system: &SolarSystem,
        clipmap: &ClipmapManager,
    ) {
        let want_reticles = (dbg.overlay_flags & OVL_SUBPIXEL_RETICLES) != 0;
        let want_light = (dbg.overlay_flags & OVL_DOMINANT_LIGHT) != 0;

        let Some(window) = web_sys::window() else {
            return;
        };
        let vw = window
            .inner_width()
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(1280.0)
            .max(64.0);
        let vh = window
            .inner_height()
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(720.0)
            .max(64.0);
        let cw = vw as u32;
        let ch = vh as u32;
        if self.overlay_canvas.width() != cw || self.overlay_canvas.height() != ch {
            self.overlay_canvas.set_width(cw);
            self.overlay_canvas.set_height(ch);
        }

        let Ok(Some(ctx_val)) = self.overlay_canvas.get_context("2d") else {
            return;
        };
        let Ok(ctx) = ctx_val.dyn_into::<web_sys::CanvasRenderingContext2d>() else {
            return;
        };
        ctx.clear_rect(0.0, 0.0, vw, vh);

        if !want_reticles && !want_light {
            return;
        }

        let basis = quat_basis(state.orientation);
        let aspect = vw / vh;
        let tan_half_h = (state.horizontal_fov as f64 * 0.5).tan();
        let tan_half_v = tan_half_h / aspect.max(0.1);

        let project = |world_pos: [f64; 3]| -> Option<(f64, f64, f64)> {
            let rel = v3_sub(world_pos, state.position);
            let dist = v3_len(rel).max(1.0);
            let z = v3_dot(rel, basis.forward);
            let x = v3_dot(rel, basis.right);
            let y = v3_dot(rel, basis.up);
            if z <= 0.0 {
                return None;
            }
            let ndc_x = x / (z * aspect * tan_half_v);
            let ndc_y = y / (z * tan_half_v);
            let sx = (ndc_x * 0.5 + 0.5) * vw;
            let sy = (0.5 - ndc_y * 0.5) * vh;
            Some((sx, sy, dist))
        };

        ctx.set_font("10px ui-monospace, Menlo, Consolas, monospace");

        // BIT 5: Sub-Pixel Body Reticles
        if want_reticles {
            let pixel_angle = clipmap.pixel_angle.max(1e-7);
            let draw_reticle = |sx: f64, sy: f64, color: &str, label: &str| {
                if sx < -40.0 || sx > vw + 40.0 || sy < -40.0 || sy > vh + 40.0 {
                    return;
                }
                ctx.set_stroke_style_str(color);
                ctx.set_line_width(1.2);
                ctx.stroke_rect(sx - 8.0, sy - 8.0, 16.0, 16.0);
                ctx.set_fill_style_str(color);
                let _ = ctx.fill_text(label, sx + 11.0, sy + 3.0);
            };

            for s in &system.stars {
                if let Some((sx, sy, d)) = project(s.position) {
                    let ang = (2.0 * s.radius) / d;
                    if ang < 0.75 * pixel_angle {
                        let px_diam = ang / pixel_angle;
                        let au = d / 1.495_978_707e11;
                        let lum = (s.luminosity as f64) / (au * au).max(0.01);
                        draw_reticle(
                            sx,
                            sy,
                            "#facc15",
                            &format!("S{} {:.2}px L={:.2}", s.id, px_diam, lum),
                        );
                    }
                }
            }
            for p in &system.planets {
                if let Some((sx, sy, d)) = project(p.position) {
                    let ang = (2.0 * p.radius) / d;
                    if ang < 0.75 * pixel_angle {
                        let px_diam = ang / pixel_angle;
                        let arcsec = ang * (180.0 / std::f64::consts::PI) * 3600.0;
                        draw_reticle(
                            sx,
                            sy,
                            "#38bdf8",
                            &format!("P{} {} ({:.1}\"/{:.2}px)", p.id, p.name, arcsec, px_diam),
                        );
                    }
                }
            }
            for m in &system.moons {
                if let Some((sx, sy, d)) = project(m.position) {
                    let ang = (2.0 * m.radius) / d;
                    if ang < 0.75 * pixel_angle {
                        let px_diam = ang / pixel_angle;
                        draw_reticle(
                            sx,
                            sy,
                            "#c084fc",
                            &format!("M{} {} ({:.2}px)", m.id, m.name, px_diam),
                        );
                    }
                }
            }
        }

        // BIT 7: Dominant Light Vector indicator
        if want_light {
            let cx = vw * 0.5;
            let cy = vh * 0.5;
            for s in system.stars.iter().take(2) {
                let rel = v3_sub(s.position, state.position);
                let z = v3_dot(rel, basis.forward);
                let x = v3_dot(rel, basis.right);
                let y = v3_dot(rel, basis.up);

                ctx.set_stroke_style_str("#fbbf24");
                ctx.set_fill_style_str("#fbbf24");
                ctx.set_line_width(1.6);

                if z > 0.0 {
                    let sx = ((x / (z * aspect * tan_half_v)) * 0.5 + 0.5) * vw;
                    let sy = (0.5 - (y / (z * tan_half_v)) * 0.5) * vh;
                    if sx >= 24.0 && sx <= vw - 24.0 && sy >= 24.0 && sy <= vh - 24.0 {
                        ctx.begin_path();
                        let _ = ctx.arc(sx, sy, 14.0, 0.0, std::f64::consts::TAU);
                        ctx.stroke();
                        let _ = ctx.fill_text(
                            &format!("LIGHT S{} ({:.0}K)", s.id, s.temperature_k),
                            sx + 18.0,
                            sy + 4.0,
                        );
                        continue;
                    }
                }

                // Off-screen directional indicator arrow near viewport margin
                let len2d = (x * x + y * y).sqrt().max(1e-6);
                let dx = x / len2d;
                let dy = -y / len2d;
                let rx = (vw * 0.44) / dx.abs().max(1e-3);
                let ry = (vh * 0.42) / dy.abs().max(1e-3);
                let edge_d = rx.min(ry);
                let ax = cx + dx * edge_d;
                let ay = cy + dy * edge_d;
                ctx.begin_path();
                ctx.move_to(ax - dx * 24.0, ay - dy * 24.0);
                ctx.line_to(ax, ay);
                ctx.stroke();
                ctx.begin_path();
                let _ = ctx.arc(ax, ay, 4.0, 0.0, std::f64::consts::TAU);
                ctx.fill();
                let _ = ctx.fill_text(&format!("SUN S{}", s.id), ax - 24.0, ay - 8.0);
            }
        }
    }

    pub fn show_probe_tooltip(&self, snap: &ProbeSnapshot, system: &SolarSystem) {
        let r = snap.raw;
        let tier_str = match r.hit_tier {
            1 => "Tier 1 (Brick)",
            2 => "Tier 2 (Analytical)",
            3 => "Tier 3 (Sub-Pixel)",
            _ => "Miss / Vacuum",
        };
        let body_kind = r.body_type_and_id >> 30;
        let body_id = r.body_type_and_id & 0x3FFF_FFFF;
        let (body_label, body_pos, body_rad) = match body_kind {
            0 => (
                format!("Star #{body_id}"),
                system.stars.get(body_id as usize).map(|s| s.position),
                system.stars.get(body_id as usize).map(|s| s.radius),
            ),
            1 => (
                format!(
                    "Planet #{body_id} ({})",
                    system
                        .planets
                        .get(body_id as usize)
                        .map(|p| p.name)
                        .unwrap_or("?")
                ),
                system.planets.get(body_id as usize).map(|p| p.position),
                system.planets.get(body_id as usize).map(|p| p.radius),
            ),
            2 => (
                format!(
                    "Moon #{body_id} ({})",
                    system
                        .moons
                        .get(body_id as usize)
                        .map(|m| m.name)
                        .unwrap_or("?")
                ),
                system.moons.get(body_id as usize).map(|m| m.position),
                system.moons.get(body_id as usize).map(|m| m.radius),
            ),
            _ => ("None".to_string(), None, None),
        };

        let world_hit = v3_add(
            snap.camera_pos,
            [
                r.hit_pos_cam_rel[0] as f64,
                r.hit_pos_cam_rel[1] as f64,
                r.hit_pos_cam_rel[2] as f64,
            ],
        );
        let alt_str = if let (Some(bp), Some(br)) = (body_pos, body_rad) {
            format_scale(v3_len(v3_sub(world_hit, bp)) - br)
        } else {
            "-".to_string()
        };

        let lvl_str = if (r.level as usize) < CLIPMAP_LEVELS {
            format!(
                "L{:02} (s={})",
                r.level,
                format_scale(voxel_spacing_at_level(r.level as usize))
            )
        } else {
            "-".to_string()
        };
        let brick_str = if r.brick_index < ATLAS_MAX_BRICKS {
            format!("#{}", r.brick_index)
        } else {
            "-".to_string()
        };

        let err = (r.sdf_exact - r.sdf_brick).abs();
        let text = format!(
            "PIXEL PROBE\nTier: {tier_str}\nBody: {body_label}  Bounds hits: {}\nLevel: {lvl_str}  Brick: {brick_str}\nBrick UVW: ({:.3}, {:.3}, {:.3})\nSteps: primary={} shadow={} DDA={} level-jumps={}\nPrimary samples: brick={} full-SDF={} terrain-SDF={}\nNormal samples: brick={} exact-SDF={}\nShadows: rays={} steps={} brick={} analytic={}; AO SDF taps={}\nPrimary cost: {} / 720  Exit: {}{}\nOctaves eval: {}\nSDF brick={:.5} exact={:.5} err={:.5}\nWorld f64: ({:.2}, {:.2}, {:.2})\nLocal Alt: {alt_str}",
            r.body_bounds_hits,
            r.brick_uvw[0],
            r.brick_uvw[1],
            r.brick_uvw[2],
            r.primary_steps,
            r.shadow_steps,
            r.dda_skips,
            r.bitmask_jumps,
            r.primary_brick_samples,
            r.primary_full_sdf_evals,
            r.primary_terrain_sdf_evals,
            r.normal_brick_samples,
            r.normal_analytic_sdf_evals,
            r.shadow_rays,
            r.shadow_steps,
            r.shadow_brick_samples,
            r.shadow_analytic_sdf_evals,
            r.ao_sdf_samples,
            r.primary_cost,
            if r.exit_flags & 1 != 0 { "cost-limit " } else { "" },
            if r.exit_flags & 2 != 0 { "iteration-limit" } else { "normal/other" },
            r.octaves_evaluated,
            r.sdf_brick,
            r.sdf_exact,
            err,
            world_hit[0],
            world_hit[1],
            world_hit[2],
        );
        self.probe_body.set_text_content(Some(&text));

        let x = snap.screen_css[0].clamp(12.0, 900.0);
        let y = snap.screen_css[1].clamp(12.0, 560.0);
        let _ = self
            .probe_tooltip
            .set_attribute("style", &format!("display:block;left:{x:.0}px;top:{y:.0}px;"));
        let _ = self.probe_pip_btn.set_attribute(
            "style",
            if r.brick_index < ATLAS_MAX_BRICKS {
                "display:inline-block;"
            } else {
                "display:none;"
            },
        );
    }

    pub fn hide_probe_tooltip(&self) {
        let _ = self
            .probe_tooltip
            .set_attribute("style", "display:none;");
    }

    pub fn update_profiler_ui(&self, dbg: &DebugState, prof: &FrameProfiler, bench: &BenchmarkRunner) {
        self.bench_status.set_text_content(Some(&bench.status_text()));
        if !dbg.drawer_open {
            return;
        }

        let sm = &prof.smooth;
        let cpu_tot = sm.cpu_total_ms();
        let gpu_tot = sm.gpu.total_ms();
        self.perf_summary.set_text_content(Some(&format!(
            "Frame {:.1}ms | CPU {:.2}ms | GPU {}",
            sm.frame_dt_ms,
            cpu_tot,
            if sm.gpu.supported {
                format!("{gpu_tot:.2}ms")
            } else {
                "n/a".to_string()
            }
        )));

        // CPU stacked bar & legend
        let cpu_parts: [(&str, &str, f32); 7] = [
            ("Physics", "#f59e0b", sm.cpu_physics_ms),
            ("Cl.Class", "#14b8a6", sm.cpu_clipmap.classify_ms),
            ("Cl.Scroll", "#06b6d4", sm.cpu_clipmap.scroll_ms),
            ("Cl.Scan", "#22c55e", sm.cpu_clipmap.scan_ms),
            ("Pack/Up", "#3b82f6", sm.cpu_pack_upload_ms),
            ("Encode", "#818cf8", sm.cpu_encode_submit_ms),
            ("HUD/Ovl", "#ec4899", sm.cpu_hud_ms + sm.cpu_resize_ms + sm.cpu_clipmap.bitmask_ms),
        ];
        render_stacked_bar(&self.cpu_bar, &self.cpu_legend, &cpu_parts, cpu_tot.max(0.01));

        // GPU stacked bar & legend
        if sm.gpu.supported {
            let gpu_parts: [(&str, &str, f32); 8] = [
                ("PtrUpd", "#06b6d4", sm.gpu.update_pointers_ms),
                ("Bake", "#10b981", sm.gpu.bake_bricks_ms),
                ("Rails", "#ec4899", sm.gpu.propagate_rails_ms),
                ("Raymarch", "#f97316", sm.gpu.raymarch_ms),
                ("SubPix", "#eab308", sm.gpu.subpixel_ms),
                ("BloomH", "#a855f7", sm.gpu.bloom_h_ms),
                ("BloomV", "#6366f1", sm.gpu.bloom_v_ms),
                ("Comp", "#38bdf8", sm.gpu.composite_ms),
            ];
            render_stacked_bar(&self.gpu_bar, &self.gpu_legend, &gpu_parts, gpu_tot.max(0.01));
        } else {
            self.gpu_bar.set_inner_html("");
            self.gpu_legend
                .set_inner_html(r#"<span style="color:#64748b;">timestamp-query not exposed by adapter</span>"#);
        }

        self.draw_perf_graph(prof);
    }

    pub fn update_bench_table(&self, bench: &BenchmarkRunner) {
        if bench.completed_reports.is_empty() {
            self.bench_results.set_inner_html("");
            return;
        }
        let mut rows = String::from(
            r#"<table id="dbg-bench-table"><thead><tr><th>Demo</th><th>FPS</th><th>Avg/P95</th><th>Top Bottleneck</th></tr></thead><tbody>"#,
        );
        for r in &bench.completed_reports {
            let short_name = r.id.split('_').skip(1).collect::<Vec<_>>().join("_");
            let top = if r.gpu_timestamps_supported {
                &r.top_gpu_pass
            } else {
                &r.top_cpu_stage
            };
            rows.push_str(&format!(
                "<tr><td>{short_name}</td><td>{:.1}</td><td>{:.1}/{:.1}</td><td>{top}</td></tr>",
                r.avg_fps, r.frame_dt.avg_ms, r.frame_dt.p95_ms
            ));
        }
        rows.push_str("</tbody></table>");
        self.bench_results.set_inner_html(&rows);
    }

    fn draw_perf_graph(&self, prof: &FrameProfiler) {
        let Ok(Some(ctx_val)) = self.perf_graph.get_context("2d") else {
            return;
        };
        let Ok(ctx) = ctx_val.dyn_into::<web_sys::CanvasRenderingContext2d>() else {
            return;
        };
        let w = self.perf_graph.width() as f64;
        let h = self.perf_graph.height() as f64;
        ctx.set_fill_style_str("#060911");
        ctx.fill_rect(0.0, 0.0, w, h);

        // Adaptive Y-scale (at least 40ms, expands cleanly if frames exceed 40ms)
        let mut max_ms = 40.0_f64;
        for i in 0..prof.count {
            let idx = (prof.head + PERF_HISTORY_LEN - prof.count + i) % PERF_HISTORY_LEN;
            let s = &prof.history[idx];
            max_ms = max_ms.max(s.frame_dt_ms as f64).max(s.gpu.total_ms() as f64);
        }
        let y_scale = (h - 6.0) / max_ms;
        let bar_w = w / (PERF_HISTORY_LEN as f64);

        // Stacked GPU pass bars (or CPU bars if GPU timestamps unsupported)
        for i in 0..prof.count {
            let idx = (prof.head + PERF_HISTORY_LEN - prof.count + i) % PERF_HISTORY_LEN;
            let s = &prof.history[idx];
            let x = (i as f64) * bar_w;
            let mut y = h;

            if s.gpu.supported {
                let segs: [(&str, f32); 6] = [
                    ("#f97316", s.gpu.raymarch_ms),
                    ("#ec4899", s.gpu.propagate_rails_ms),
                    ("#10b981", s.gpu.bake_bricks_ms + s.gpu.update_pointers_ms),
                    ("#eab308", s.gpu.subpixel_ms),
                    ("#a855f7", s.gpu.bloom_h_ms + s.gpu.bloom_v_ms),
                    ("#38bdf8", s.gpu.composite_ms),
                ];
                for (color, val) in segs {
                    let sh = (val as f64) * y_scale;
                    if sh > 0.3 {
                        y -= sh;
                        ctx.set_fill_style_str(color);
                        ctx.fill_rect(x, y, bar_w.max(1.2), sh);
                    }
                }
            } else {
                let segs: [(&str, f32); 4] = [
                    ("#22c55e", s.cpu_clipmap.total_ms()),
                    ("#3b82f6", s.cpu_pack_upload_ms + s.cpu_encode_submit_ms),
                    ("#f59e0b", s.cpu_physics_ms),
                    ("#ec4899", s.cpu_hud_ms + s.cpu_resize_ms),
                ];
                for (color, val) in segs {
                    let sh = (val as f64) * y_scale;
                    if sh > 0.3 {
                        y -= sh;
                        ctx.set_fill_style_str(color);
                        ctx.fill_rect(x, y, bar_w.max(1.2), sh);
                    }
                }
            }
        }

        // Frame-time wall-clock line (white)
        if prof.count > 1 {
            ctx.set_stroke_style_str("rgba(248,250,252,0.8)");
            ctx.set_line_width(1.1);
            ctx.begin_path();
            for i in 0..prof.count {
                let idx = (prof.head + PERF_HISTORY_LEN - prof.count + i) % PERF_HISTORY_LEN;
                let x = (i as f64 + 0.5) * bar_w;
                let y = h - (prof.history[idx].frame_dt_ms as f64) * y_scale;
                if i == 0 {
                    ctx.move_to(x, y);
                } else {
                    ctx.line_to(x, y);
                }
            }
            ctx.stroke();
        }

        // 16.6ms (60fps) and 33.3ms (30fps) reference lines
        let y60 = h - 16.667 * y_scale;
        let y30 = h - 33.333 * y_scale;
        ctx.set_line_width(1.0);
        ctx.set_stroke_style_str("rgba(34,197,94,0.45)");
        ctx.begin_path();
        ctx.move_to(0.0, y60);
        ctx.line_to(w, y60);
        ctx.stroke();

        ctx.set_stroke_style_str("rgba(245,158,11,0.45)");
        ctx.begin_path();
        ctx.move_to(0.0, y30);
        ctx.line_to(w, y30);
        ctx.stroke();
    }
}

fn render_stacked_bar(
    bar_el: &web_sys::Element,
    leg_el: &web_sys::Element,
    parts: &[(&str, &str, f32)],
    total: f32,
) {
    let mut bar_html = String::new();
    let mut leg_html = String::new();
    for &(name, color, ms) in parts {
        let pct = ((ms / total) * 100.0).clamp(0.0, 100.0);
        if pct >= 0.4 {
            bar_html.push_str(&format!(
                r#"<div style="width:{pct:.1}%;background:{color};height:100%;" title="{name}: {ms:.2}ms ({pct:.0}%)"></div>"#
            ));
        }
        leg_html.push_str(&format!(
            r#"<div class="dbg-leg-item"><span><i class="dbg-dot" style="background:{color};"></i>{name}</span><span>{ms:.2}ms</span></div>"#
        ));
    }
    bar_el.set_inner_html(&bar_html);
    leg_el.set_inner_html(&leg_html);
}

fn colorize_r8snorm(v: i8) -> [u8; 3] {
    if v.abs() <= 2 {
        return [245, 248, 255]; // Zero-crossing contour
    }
    let mag = (v.unsigned_abs() as f32 / 127.0).clamp(0.0, 1.0);
    if v > 0 {
        // Positive outside -> blue
        [
            (20.0 + (1.0 - mag) * 40.0) as u8,
            (70.0 + (1.0 - mag) * 110.0) as u8,
            (130.0 + mag * 125.0) as u8,
        ]
    } else {
        // Negative interior -> red
        [
            (140.0 + mag * 115.0) as u8,
            (28.0 + (1.0 - mag) * 70.0) as u8,
            (28.0 + (1.0 - mag) * 55.0) as u8,
        ]
    }
}
