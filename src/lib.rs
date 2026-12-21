pub mod clipmap;
#[cfg(feature = "debug_vis")]
pub mod debug;
#[cfg(all(target_arch = "wasm32", feature = "debug_vis"))]
mod debug_ui;
#[cfg(feature = "debug_vis")]
pub mod profiler;
pub mod renderer;
pub mod solar_system;
pub mod state;

#[cfg(target_arch = "wasm32")]
mod wasm_app {
    use std::cell::RefCell;
    use std::rc::Rc;

    use wasm_bindgen::JsCast;
    use wasm_bindgen::prelude::*;

    #[cfg(feature = "debug_vis")]
    use crate::clipmap::{
        ATLAS_MAX_BRICKS, ATLAS_TEXEL_DIM_Z, ClipmapUpdateOutput, brick_index_to_atlas_origin,
    };
    use crate::clipmap::ClipmapManager;
    #[cfg(feature = "debug_vis")]
    use crate::debug::{
        DebugState, FLAG_DISABLE_OCTAVE_FADE, FLAG_FREEZE_STREAMING, ProbeSnapshot,
        TIER_ANALYTICAL, TIER_BRICKS, TIER_SUBPIXEL,
    };
    #[cfg(feature = "debug_vis")]
    use crate::debug_ui::DebugUi;
    #[cfg(feature = "debug_vis")]
    use crate::profiler::{
        ALL_SCENARIOS, BenchmarkRunner, FrameProfiler, FrameTimings, now_ms as perf_now_ms,
    };
    use crate::renderer::WebGpuRenderer;
    use crate::solar_system::{SolarSystem, parse_seed_input, v3_len};
    use crate::state::{
        EngineState, InputState, MIN_RESOLUTION_SCALE, NavFrame, default_or_saved_state,
        format_scale, format_speed_mult, required_vram_bytes,
    };

    struct App {
        canvas: web_sys::HtmlCanvasElement,
        renderer: WebGpuRenderer,
        system: SolarSystem,
        state: EngineState,
        clipmap: ClipmapManager,
        input: InputState,
        last_time_ms: f64,
        start_time_ms: f64,
        fps_frames: u32,
        fps_accum_sec: f64,
        fps_display: f64,
        hud_timer: f64,
        el_fps: Option<web_sys::Element>,
        el_nav_mode: Option<web_sys::Element>,
        el_alt_label: Option<web_sys::Element>,
        el_alt: Option<web_sys::Element>,
        el_scale: Option<web_sys::Element>,
        el_speed: Option<web_sys::Element>,
        el_levels: Option<web_sys::Element>,
        el_atlas: Option<web_sys::Element>,
        el_res_label: Option<web_sys::Element>,
        el_res_slider: Option<web_sys::HtmlInputElement>,
        el_fov_label: Option<web_sys::Element>,
        el_noclip: Option<web_sys::Element>,
        last_viewport_w: u32,
        last_viewport_h: u32,
        #[cfg(feature = "debug_vis")]
        debug: DebugState,
        #[cfg(feature = "debug_vis")]
        debug_ui: DebugUi,
        #[cfg(feature = "debug_vis")]
        profiler: FrameProfiler,
        #[cfg(feature = "debug_vis")]
        bench: BenchmarkRunner,
    }

    fn warn_if_below_min_vram(
        available_vram_bytes: u64,
        viewport_w: u32,
        viewport_h: u32,
        fov_deg: f32,
        horizontal_fov: f32,
    ) {
        let min_req = required_vram_bytes(
            viewport_w,
            viewport_h,
            horizontal_fov,
            MIN_RESOLUTION_SCALE,
        );
        if available_vram_bytes < min_req {
            let avail_mib = (available_vram_bytes as f64) / (1024.0 * 1024.0);
            let req_mib = (min_req as f64) / (1024.0 * 1024.0);
            let msg = format!(
                "Warning: Available VRAM ({avail_mib:.0} MiB) is lower than the {req_mib:.0} MiB required for minimum resolution scale {MIN_RESOLUTION_SCALE:.2}x at {viewport_w}x{viewport_h}, {fov_deg:.0}° FOV. Clamping to {MIN_RESOLUTION_SCALE:.2}x."
            );
            web_sys::console::warn_1(&JsValue::from_str(&msg));
        }
    }

    impl App {
        fn viewport_size() -> (u32, u32) {
            let window = web_sys::window().expect("window");
            let vw = window
                .inner_width()
                .ok()
                .and_then(|v| v.as_f64())
                .unwrap_or(1280.0);
            let vh = window
                .inner_height()
                .ok()
                .and_then(|v| v.as_f64())
                .unwrap_or(720.0);
            ((vw.floor() as u32).max(64), (vh.floor() as u32).max(64))
        }

        fn sync_resolution_limits(&mut self, vw: u32, vh: u32, warn_if_low: bool) {
            let vram = self.renderer.vram_budget_bytes();
            let (max_scale, below_min) = self.state.update_max_resolution_scale(vram, vw, vh);
            if below_min && warn_if_low {
                warn_if_below_min_vram(
                    vram,
                    vw,
                    vh,
                    self.state.fov_deg,
                    self.state.horizontal_fov,
                );
            }
            if let Some(slider) = &self.el_res_slider {
                slider.set_max(&format!("{max_scale:.2}"));
                slider.set_value(&format!("{:.2}", self.state.resolution_scale));
            }
            self.last_viewport_w = vw;
            self.last_viewport_h = vh;
        }

        /// Resizes canvas backing buffer to floor(viewport * resolution_scale) and returns
        /// (viewport_width, canvas_width, canvas_height).
        fn sync_canvas_size(&mut self) -> (u32, u32, u32) {
            let (vw_u32, vh_u32) = Self::viewport_size();
            if vw_u32 != self.last_viewport_w || vh_u32 != self.last_viewport_h {
                self.sync_resolution_limits(vw_u32, vh_u32, false);
            }
            // Spec §2.4: floor(viewport_width * resolution_scale) x floor(viewport_height * resolution_scale)
            let scale = self.state.resolution_scale as f64;
            let target_w = ((vw_u32 as f64 * scale).floor() as u32).max(64);
            let target_h = ((vh_u32 as f64 * scale).floor() as u32).max(64);
            self.renderer.resize(&self.canvas, target_w, target_h);
            (vw_u32, target_w, target_h)
        }

        fn update_hud(&self) {
            if let Some(el) = &self.el_fps {
                el.set_text_content(Some(&format!("{:.0}", self.fps_display)));
            }
            if let Some(el) = &self.el_nav_mode {
                el.set_text_content(Some(&self.state.nav_mode_label(&self.system)));
            }
            if let (Some(lbl), Some(val)) = (&self.el_alt_label, &self.el_alt) {
                match self.state.nav_frame {
                    NavFrame::Planet { .. } => {
                        lbl.set_text_content(Some("Altitude"));
                        val.set_text_content(Some(&format_scale(self.state.surface_distance.max(0.0))));
                    }
                    NavFrame::Space => {
                        let (name, dist) = self.state.closest_body_distance(&self.system);
                        lbl.set_text_content(Some("Closest Body"));
                        val.set_text_content(Some(&format!("{} ({name})", format_scale(dist))));
                    }
                }
            }
            if let Some(el) = &self.el_scale {
                el.set_text_content(Some(&format_scale(self.state.player_scale)));
            }
            if let Some(el) = &self.el_speed {
                let speed = v3_len(self.state.velocity);
                el.set_text_content(Some(&format!(
                    "{}/s ({})",
                    format_scale(speed),
                    format_speed_mult(self.state.speed_multiplier)
                )));
            }
            if let Some(el) = &self.el_levels {
                el.set_text_content(Some(&self.clipmap.populated_level_summary()));
            }
            if let Some(el) = &self.el_atlas {
                el.set_text_content(Some(&format!("{:.1}%", self.clipmap.utilization_pct())));
            }
            if let Some(el) = &self.el_res_label {
                let (w, h) = self.renderer.dimensions();
                el.set_text_content(Some(&format!(
                    "{:.2}x / max {:.2}x ({w}x{h})",
                    self.state.resolution_scale, self.state.max_resolution_scale
                )));
            }
            if let Some(el) = &self.el_fov_label {
                el.set_text_content(Some(&format!("{:.0}°", self.state.fov_deg)));
            }
            if let Some(el) = &self.el_noclip {
                el.set_text_content(Some(if self.state.noclip {
                    "Noclip: ON (N)"
                } else {
                    "Collision: ON (N)"
                }));
            }
        }

        fn frame(&mut self, now_ms: f64) {
            let raw_dt_ms = if self.last_time_ms > 0.0 {
                (now_ms - self.last_time_ms).clamp(0.1, 5000.0)
            } else {
                16.667
            };
            let dt = (raw_dt_ms * 0.001).clamp(0.0001, 0.1);
            self.last_time_ms = now_ms;

            self.fps_frames += 1;
            self.fps_accum_sec += raw_dt_ms * 0.001;
            if self.fps_accum_sec >= 0.4 {
                self.fps_display = (self.fps_frames as f64) / self.fps_accum_sec;
                self.fps_frames = 0;
                self.fps_accum_sec = 0.0;
            }

            #[cfg(feature = "debug_vis")]
            let t0_resize = perf_now_ms();
            let (vw, w, h) = self.sync_canvas_size();
            #[cfg(feature = "debug_vis")]
            let t1_phys = perf_now_ms();

            // Stream infinite procedural star systems / planets / moons around camera using dynamic pixel_angle
            self.system
                .stream_around(self.state.position, self.clipmap.pixel_angle);

            #[cfg(feature = "debug_vis")]
            self.bench
                .step_active(dt, &mut self.state, &mut self.input, &mut self.system);
            #[cfg(not(feature = "debug_vis"))]
            self.state.step(&mut self.input, dt, &self.system);
            #[cfg(feature = "debug_vis")]
            let t2_clip = perf_now_ms();

            let cam_fwd = crate::solar_system::quat_basis(self.state.orientation).forward;
            #[cfg(feature = "debug_vis")]
            let update = {
                self.debug.frame_index = self.debug.frame_index.wrapping_add(1);
                if self.debug.freeze_streaming() {
                    ClipmapUpdateOutput::frozen()
                } else {
                    self.clipmap.update_with_forced_level(
                        self.state.position,
                        cam_fwd,
                        self.state.horizontal_fov,
                        vw,
                        self.state.resolution_scale,
                        &self.system,
                        self.debug.forced_level,
                    )
                }
            };

            #[cfg(not(feature = "debug_vis"))]
            let update = self.clipmap.update(
                self.state.position,
                cam_fwd,
                self.state.horizontal_fov,
                vw,
                self.state.resolution_scale,
                &self.system,
            );

            let time_sec = ((now_ms - self.start_time_ms) * 0.001) as f32;

            #[cfg(feature = "debug_vis")]
            let (pack_ms, enc_ms, hud_ms) = {
                // Throttled GPU atlas Z-slice readback when PiP inspector is open
                let mut req_slice_z = None;
                if self.debug.drawer_open && self.debug.pip_enabled {
                    self.debug.pip_timer += dt;
                    if self.debug.pip_timer >= 0.18 {
                        self.debug.pip_timer = 0.0;
                        let z = if let Some(bid) = self.debug.pip_brick_id {
                            let [_ox, _oy, oz] = brick_index_to_atlas_origin(bid);
                            oz + self.debug.pip_slice_z.min(7)
                        } else {
                            self.debug.pip_slice_z.min(ATLAS_TEXEL_DIM_Z - 1)
                        };
                        req_slice_z = Some(z);
                    }
                }

                let (pack_ms, enc_ms) = self.renderer.render(
                    &self.state,
                    &self.system,
                    &self.clipmap,
                    &update,
                    time_sec,
                    &self.debug,
                    req_slice_z,
                );
                self.debug.pending_probe_pixel = None;

                if let Some([free_top, _job_cnt, tot_baked, tot_freed]) =
                    self.renderer.take_clipmap_stats()
                {
                    self.clipmap.apply_gpu_stats(free_top, tot_baked, tot_freed);
                }
                self.debug.record_streaming(
                    self.clipmap.bricks_baked_last_frame,
                    self.clipmap.bricks_freed_last_frame,
                    dt,
                );

                let t_hud0 = perf_now_ms();
                if let Some(gpu_t) = self.renderer.take_gpu_timings() {
                    self.profiler.update_gpu_sample(gpu_t);
                }
                if let Some(raw_probe) = self.renderer.take_probe_result() {
                    let snap = ProbeSnapshot {
                        raw: raw_probe,
                        camera_pos: self.debug.pending_probe_cam,
                        screen_css: self.debug.pending_probe_css,
                    };
                    self.debug_ui.show_probe_tooltip(&snap, &self.system);
                    self.debug.last_probe = Some(snap);
                }
                if let Some(slice_bytes) = self.renderer.take_atlas_slice_result() {
                    self.debug_ui.draw_atlas_slice(&self.debug, &slice_bytes);
                }
                self.debug_ui
                    .draw_2d_overlays(&self.debug, &self.state, &self.system, &self.clipmap);
                let t_hud1 = perf_now_ms();
                (pack_ms, enc_ms, (t_hud1 - t_hud0) as f32)
            };

            #[cfg(not(feature = "debug_vis"))]
            {
                let _ = (w, h);
                self.renderer.render(
                    &self.state,
                    &self.system,
                    &self.clipmap,
                    &update,
                    time_sec,
                );
                if let Some([free_top, _job_cnt, tot_baked, tot_freed]) =
                    self.renderer.take_clipmap_stats()
                {
                    self.clipmap.apply_gpu_stats(free_top, tot_baked, tot_freed);
                }
            }

            // Debounced localStorage auto-save (skip during scripted benchmarks)
            #[cfg(feature = "debug_vis")]
            let allow_autosave = !self.bench.active;
            #[cfg(not(feature = "debug_vis"))]
            let allow_autosave = true;
            if allow_autosave && self.state.dirty_save && self.state.time_since_save >= 1.5 {
                self.state.save_to_storage();
            }

            #[cfg(feature = "debug_vis")]
            let mut extra_hud_ms = 0.0_f32;

            self.hud_timer += dt;
            if self.hud_timer >= 0.1 {
                self.hud_timer = 0.0;
                #[cfg(feature = "debug_vis")]
                let t_h = perf_now_ms();
                self.update_hud();
                #[cfg(feature = "debug_vis")]
                {
                    self.debug_ui.update_telemetry(
                        &self.debug,
                        &self.state,
                        &self.system,
                        &self.clipmap,
                        w,
                        h,
                    );
                    self.debug_ui
                        .update_profiler_ui(&self.debug, &self.profiler, &self.bench);
                    extra_hud_ms = (perf_now_ms() - t_h) as f32;
                }
            }

            #[cfg(feature = "debug_vis")]
            {
                let sample = FrameTimings {
                    frame_dt_ms: raw_dt_ms as f32,
                    cpu_resize_ms: (t1_phys - t0_resize) as f32,
                    cpu_physics_ms: (t2_clip - t1_phys) as f32,
                    cpu_clipmap: self.clipmap.last_timings,
                    cpu_pack_upload_ms: pack_ms,
                    cpu_encode_submit_ms: enc_ms,
                    cpu_hud_ms: hud_ms + extra_hud_ms,
                    gpu: self.profiler.last_gpu,
                    bricks_baked: self.clipmap.bricks_baked_last_frame as u32,
                    bricks_freed: self.clipmap.bricks_freed_last_frame as u32,
                    pointer_updates: update.reclaim_tasks.len() as u32,
                };
                self.profiler.push_frame(sample);

                if self.bench.active {
                    let prev_len = self.bench.completed_reports.len();
                    let finished = self.bench.record_frame(
                        sample,
                        &mut self.state,
                        &mut self.system,
                        &mut self.clipmap,
                        w,
                        h,
                    );
                    if self.bench.completed_reports.len() != prev_len {
                        self.debug_ui.update_bench_table(&self.bench);
                    }
                    if finished {
                        if let Some(json) = &self.bench.final_json {
                            publish_window_perf("done", Some(json));
                        }
                        self.debug_ui
                            .update_profiler_ui(&self.debug, &self.profiler, &self.bench);
                    }
                }
            }
        }
    }

    #[cfg(feature = "debug_vis")]
    fn publish_window_perf(status: &str, json: Option<&str>) {
        if let Some(window) = web_sys::window() {
            let _ = js_sys::Reflect::set(
                window.as_ref(),
                &JsValue::from_str("__perfStatus"),
                &JsValue::from_str(status),
            );
            if let Some(j) = json {
                let _ = js_sys::Reflect::set(
                    window.as_ref(),
                    &JsValue::from_str("__perfReport"),
                    &JsValue::from_str(j),
                );
            }
        }
    }

    fn show_error(doc: &web_sys::Document, msg: &str) {
        if let Some(el) = doc.get_element_by_id("error-banner") {
            el.set_text_content(Some(msg));
            let _ = el.set_attribute("style", "display:flex;");
        }
    }

    fn is_text_input_focused(doc: &web_sys::Document) -> bool {
        if let Some(active) = doc.active_element() {
            let tag = active.tag_name();
            return tag.eq_ignore_ascii_case("INPUT") || tag.eq_ignore_ascii_case("TEXTAREA");
        }
        false
    }

    fn request_animation_frame(f: &Closure<dyn FnMut(f64)>) {
        web_sys::window()
            .expect("window")
            .request_animation_frame(f.as_ref().unchecked_ref())
            .expect("requestAnimationFrame");
    }

    #[wasm_bindgen(start)]
    pub fn wasm_main() {
        console_error_panic_hook::set_once();
        wasm_bindgen_futures::spawn_local(async {
            if let Err(err) = init_app().await {
                if let Some(doc) = web_sys::window().and_then(|w| w.document()) {
                    show_error(&doc, &err);
                }
                web_sys::console::error_1(&JsValue::from_str(&err));
            }
        });
    }

    async fn init_app() -> Result<(), String> {
        let window = web_sys::window().ok_or("No browser window")?;
        let doc = window.document().ok_or("No document")?;
        let canvas = doc
            .get_element_by_id("viewport")
            .ok_or("Missing #viewport canvas")?
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .map_err(|_| "#viewport is not a canvas")?;

        let (system, mut state) = default_or_saved_state();

        let vw = window
            .inner_width()
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(1280.0);
        let vh = window
            .inner_height()
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(720.0);
        let vw_u32 = (vw.floor() as u32).max(64);
        let vh_u32 = (vh.floor() as u32).max(64);

        // Start with minimum safe render targets before querying adapter VRAM limits.
        let min_init_w = ((vw_u32 as f64 * MIN_RESOLUTION_SCALE as f64).floor() as u32).max(64);
        let min_init_h = ((vh_u32 as f64 * MIN_RESOLUTION_SCALE as f64).floor() as u32).max(64);

        let mut renderer = WebGpuRenderer::new(canvas.clone(), min_init_w, min_init_h).await?;

        // Compute max allowed resolution scale from VRAM budget and load with VRAM-based scale.
        let vram_bytes = renderer.vram_budget_bytes();
        let (max_scale, below_min) = state.update_max_resolution_scale(vram_bytes, vw_u32, vh_u32);
        if below_min {
            warn_if_below_min_vram(
                vram_bytes,
                vw_u32,
                vh_u32,
                state.fov_deg,
                state.horizontal_fov,
            );
        }
        state.set_resolution_scale(max_scale);

        let init_w = ((vw_u32 as f64 * state.resolution_scale as f64).floor() as u32).max(64);
        let init_h = ((vh_u32 as f64 * state.resolution_scale as f64).floor() as u32).max(64);
        renderer.resize(&canvas, init_w, init_h);

        let el_res_slider = doc
            .get_element_by_id("res-slider")
            .and_then(|e| e.dyn_into::<web_sys::HtmlInputElement>().ok());

        // Initialize HUD input values from state
        if let Some(el) = &el_res_slider {
            el.set_max(&format!("{:.2}", state.max_resolution_scale));
            el.set_value(&format!("{:.2}", state.resolution_scale));
        }
        if let Some(el) = doc
            .get_element_by_id("fov-slider")
            .and_then(|e| e.dyn_into::<web_sys::HtmlInputElement>().ok())
        {
            el.set_value(&format!("{:.0}", state.fov_deg));
        }
        if let Some(el) = doc
            .get_element_by_id("seed-input")
            .and_then(|e| e.dyn_into::<web_sys::HtmlInputElement>().ok())
        {
            el.set_value(&state.seed.to_string());
        }

        let now = window
            .performance()
            .map(|p| p.now())
            .unwrap_or(0.0);

        #[cfg(feature = "debug_vis")]
        let debug_ui = DebugUi::mount(&doc)?;

        let app = Rc::new(RefCell::new(App {
            canvas: canvas.clone(),
            renderer,
            system,
            state,
            clipmap: ClipmapManager::new(),
            input: InputState::default(),
            last_time_ms: 0.0,
            start_time_ms: now,
            fps_frames: 0,
            fps_accum_sec: 0.0,
            fps_display: 60.0,
            hud_timer: 1.0,
            el_fps: doc.get_element_by_id("hud-fps"),
            el_nav_mode: doc.get_element_by_id("hud-nav-mode"),
            el_alt_label: doc.get_element_by_id("hud-alt-label"),
            el_alt: doc.get_element_by_id("hud-alt"),
            el_scale: doc.get_element_by_id("hud-scale"),
            el_speed: doc.get_element_by_id("hud-speed"),
            el_levels: doc.get_element_by_id("hud-levels"),
            el_atlas: doc.get_element_by_id("hud-atlas"),
            el_res_label: doc.get_element_by_id("hud-res-label"),
            el_res_slider,
            el_fov_label: doc.get_element_by_id("hud-fov-label"),
            el_noclip: doc.get_element_by_id("hud-noclip"),
            last_viewport_w: vw_u32,
            last_viewport_h: vh_u32,
            #[cfg(feature = "debug_vis")]
            debug: DebugState::new(),
            #[cfg(feature = "debug_vis")]
            debug_ui,
            #[cfg(feature = "debug_vis")]
            profiler: FrameProfiler::new(),
            #[cfg(feature = "debug_vis")]
            bench: BenchmarkRunner::new(),
        }));

        // --- Pointer Lock on Canvas Click (or Alt+Click Pixel Probe when debug_vis enabled) ---
        {
            let canvas_click = canvas.clone();
            #[cfg(feature = "debug_vis")]
            let app_click = Rc::clone(&app);
            let cb = Closure::<dyn FnMut(web_sys::MouseEvent)>::new(move |e: web_sys::MouseEvent| {
                #[cfg(feature = "debug_vis")]
                if e.alt_key() {
                    let mut a = app_click.borrow_mut();
                    let (rw, rh) = a.renderer.dimensions();
                    let vw = web_sys::window()
                        .and_then(|w| w.inner_width().ok())
                        .and_then(|v| v.as_f64())
                        .unwrap_or(rw as f64)
                        .max(1.0);
                    let vh = web_sys::window()
                        .and_then(|w| w.inner_height().ok())
                        .and_then(|v| v.as_f64())
                        .unwrap_or(rh as f64)
                        .max(1.0);
                    let px = (((e.client_x() as f64) / vw) * (rw as f64))
                        .clamp(0.0, (rw.saturating_sub(1)) as f64) as u32;
                    let py = (((e.client_y() as f64) / vh) * (rh as f64))
                        .clamp(0.0, (rh.saturating_sub(1)) as f64) as u32;
                    a.debug.pending_probe_pixel = Some([px, py]);
                    a.debug.pending_probe_css = [e.client_x() as f32 + 12.0, e.client_y() as f32 + 12.0];
                    a.debug.pending_probe_cam = a.state.position;
                    e.prevent_default();
                    return;
                }
                #[cfg(not(feature = "debug_vis"))]
                let _ = e;
                canvas_click.request_pointer_lock();
            });
            canvas
                .add_event_listener_with_callback("click", cb.as_ref().unchecked_ref())
                .map_err(|_| "Failed to bind canvas click")?;
            cb.forget();
        }

        // --- Mouse Look (pointer-lock movementX/Y) ---
        {
            let app_c = Rc::clone(&app);
            let doc_c = doc.clone();
            let canvas_c = canvas.clone();
            let cb = Closure::<dyn FnMut(web_sys::MouseEvent)>::new(move |e: web_sys::MouseEvent| {
                let locked = doc_c
                    .pointer_lock_element()
                    .map(|el| el == *canvas_c.as_ref())
                    .unwrap_or(false);
                if locked {
                    let mut a = app_c.borrow_mut();
                    a.input.look_dx += (e.movement_x() as f64) * 0.0022;
                    a.input.look_dy += (e.movement_y() as f64) * 0.0022;
                }
            });
            window
                .add_event_listener_with_callback("mousemove", cb.as_ref().unchecked_ref())
                .map_err(|_| "Failed to bind mousemove")?;
            cb.forget();
        }

        // --- Wheel Speed Multiplier (Spec §6.1) ---
        {
            let app_c = Rc::clone(&app);
            let cb = Closure::<dyn FnMut(web_sys::WheelEvent)>::new(move |e: web_sys::WheelEvent| {
                app_c.borrow_mut().state.adjust_speed_multiplier(e.delta_y());
            });
            canvas
                .add_event_listener_with_callback("wheel", cb.as_ref().unchecked_ref())
                .map_err(|_| "Failed to bind wheel")?;
            cb.forget();
        }

        // --- Keyboard Controls (Spec §6.1 & §6.2) ---
        {
            let app_c = Rc::clone(&app);
            let doc_c = doc.clone();
            let cb = Closure::<dyn FnMut(web_sys::KeyboardEvent)>::new(move |e: web_sys::KeyboardEvent| {
                if is_text_input_focused(&doc_c) {
                    return;
                }
                let mut a = app_c.borrow_mut();
                match e.code().as_str() {
                    "KeyW" => a.input.forward = true,
                    "KeyS" => a.input.backward = true,
                    "KeyA" => a.input.left = true,
                    "KeyD" => a.input.right = true,
                    "Space" => {
                        a.input.up = true;
                        e.prevent_default();
                    }
                    "KeyC" => a.input.down = true,
                    "ControlLeft" | "ControlRight" if !e.repeat() => {
                        a.state.halve_speed();
                        a.update_hud();
                        e.prevent_default();
                    }
                    "ShiftLeft" | "ShiftRight" if !e.repeat() => {
                        a.state.double_speed();
                        a.update_hud();
                    }
                    "KeyQ" => a.input.roll_left = true,
                    "KeyE" => a.input.roll_right = true,
                    "KeyZ" | "Minus" => a.input.shrink = true,
                    "KeyX" | "Equal" => a.input.grow = true,
                    "KeyN" if !e.repeat() => {
                        a.state.noclip = !a.state.noclip;
                        a.update_hud();
                    }
                    #[cfg(feature = "debug_vis")]
                    "Backquote" if !e.repeat() => {
                        a.debug.drawer_open = !a.debug.drawer_open;
                        a.debug_ui.sync_controls(&a.debug);
                        e.prevent_default();
                    }
                    #[cfg(feature = "debug_vis")]
                    "BracketLeft" if !e.repeat() => {
                        a.debug.cycle_mode(-1);
                        a.debug_ui.sync_controls(&a.debug);
                    }
                    #[cfg(feature = "debug_vis")]
                    "BracketRight" if !e.repeat() => {
                        a.debug.cycle_mode(1);
                        a.debug_ui.sync_controls(&a.debug);
                    }
                    #[cfg(feature = "debug_vis")]
                    "Digit0" if !e.repeat() => {
                        a.debug.mode = 0;
                        a.debug_ui.sync_controls(&a.debug);
                    }
                    #[cfg(feature = "debug_vis")]
                    "KeyF" if !e.repeat() => {
                        a.debug.toggle_freeze_streaming();
                        a.debug_ui.sync_controls(&a.debug);
                    }
                    #[cfg(feature = "debug_vis")]
                    "Escape" => {
                        a.debug_ui.hide_probe_tooltip();
                    }
                    _ => {}
                }
            });
            window
                .add_event_listener_with_callback("keydown", cb.as_ref().unchecked_ref())
                .map_err(|_| "Failed to bind keydown")?;
            cb.forget();
        }

        {
            let app_c = Rc::clone(&app);
            let cb = Closure::<dyn FnMut(web_sys::KeyboardEvent)>::new(move |e: web_sys::KeyboardEvent| {
                let mut a = app_c.borrow_mut();
                match e.code().as_str() {
                    "KeyW" => a.input.forward = false,
                    "KeyS" => a.input.backward = false,
                    "KeyA" => a.input.left = false,
                    "KeyD" => a.input.right = false,
                    "Space" => a.input.up = false,
                    "KeyC" => a.input.down = false,
                    "KeyQ" => a.input.roll_left = false,
                    "KeyE" => a.input.roll_right = false,
                    "KeyZ" | "Minus" => a.input.shrink = false,
                    "KeyX" | "Equal" => a.input.grow = false,
                    _ => {}
                }
            });
            window
                .add_event_listener_with_callback("keyup", cb.as_ref().unchecked_ref())
                .map_err(|_| "Failed to bind keyup")?;
            cb.forget();
        }

        // Clear held keys on window blur
        {
            let app_c = Rc::clone(&app);
            let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                app_c.borrow_mut().input.clear_keys();
            });
            window
                .add_event_listener_with_callback("blur", cb.as_ref().unchecked_ref())
                .map_err(|_| "Failed to bind blur")?;
            cb.forget();
        }

        // --- Window Resize (recompute max resolution scale from VRAM) ---
        {
            let app_c = Rc::clone(&app);
            let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                let mut a = app_c.borrow_mut();
                let (vw, vh) = App::viewport_size();
                a.sync_resolution_limits(vw, vh, false);
                a.sync_canvas_size();
                a.update_hud();
            });
            window
                .add_event_listener_with_callback("resize", cb.as_ref().unchecked_ref())
                .map_err(|_| "Failed to bind resize")?;
            cb.forget();
        }

        // --- HUD Controls (Spec §7.1 & §7.2) ---
        if let Some(slider) = doc
            .get_element_by_id("res-slider")
            .and_then(|e| e.dyn_into::<web_sys::HtmlInputElement>().ok())
        {
            let app_c = Rc::clone(&app);
            let slider_c = slider.clone();
            let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                if let Ok(v) = slider_c.value().parse::<f32>() {
                    let mut a = app_c.borrow_mut();
                    a.state.set_resolution_scale(v);
                    slider_c.set_value(&format!("{:.2}", a.state.resolution_scale));
                    a.sync_canvas_size();
                    a.update_hud();
                }
            });
            slider
                .add_event_listener_with_callback("input", cb.as_ref().unchecked_ref())
                .map_err(|_| "Failed to bind res-slider")?;
            cb.forget();
        }

        if let Some(slider) = doc
            .get_element_by_id("fov-slider")
            .and_then(|e| e.dyn_into::<web_sys::HtmlInputElement>().ok())
        {
            let app_c = Rc::clone(&app);
            let slider_c = slider.clone();
            let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                if let Ok(v) = slider_c.value().parse::<f32>() {
                    let mut a = app_c.borrow_mut();
                    a.state.set_fov_deg(v);
                    let (vw, vh) = App::viewport_size();
                    a.sync_resolution_limits(vw, vh, false);
                    a.sync_canvas_size();
                    a.update_hud();
                }
            });
            slider
                .add_event_listener_with_callback("input", cb.as_ref().unchecked_ref())
                .map_err(|_| "Failed to bind fov-slider")?;
            cb.forget();
        }

        if let Some(btn) = doc.get_element_by_id("btn-regenerate") {
            let app_c = Rc::clone(&app);
            let doc_c = doc.clone();
            let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                let raw = doc_c
                    .get_element_by_id("seed-input")
                    .and_then(|e| e.dyn_into::<web_sys::HtmlInputElement>().ok())
                    .map(|el| el.value())
                    .unwrap_or_default();
                let seed = parse_seed_input(&raw);
                let mut a = app_c.borrow_mut();
                let sys = SolarSystem::generate(seed);
                a.state.seed = seed;
                a.state.jump_to_planet_surface(&sys);
                a.system = sys;
                a.clipmap.reset_all();
                a.state.save_to_storage();
                a.update_hud();
            });
            btn.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref())
                .map_err(|_| "Failed to bind btn-regenerate")?;
            cb.forget();
        }

        if let Some(btn) = doc.get_element_by_id("btn-surface") {
            let app_c = Rc::clone(&app);
            let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                let mut a = app_c.borrow_mut();
                let sys = a.system.clone();
                a.state.jump_to_planet_surface(&sys);
                a.clipmap.reset_all();
                a.state.save_to_storage();
                a.update_hud();
            });
            btn.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref())
                .map_err(|_| "Failed to bind btn-surface")?;
            cb.forget();
        }

        if let Some(btn) = doc.get_element_by_id("btn-solar") {
            let app_c = Rc::clone(&app);
            let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                let mut a = app_c.borrow_mut();
                let sys = a.system.clone();
                a.state.jump_to_solar_system(&sys);
                a.clipmap.reset_all();
                a.state.save_to_storage();
                a.update_hud();
            });
            btn.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref())
                .map_err(|_| "Failed to bind btn-solar")?;
            cb.forget();
        }

        if let Some(btn) = doc.get_element_by_id("btn-save") {
            let app_c = Rc::clone(&app);
            let btn_c = btn.clone();
            let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                let saved = app_c.borrow_mut().state.save_to_storage();
                btn_c.set_text_content(Some(if saved { "Saved" } else { "Save Failed" }));
            });
            btn.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref())
                .map_err(|_| "Failed to bind btn-save")?;
            cb.forget();
        }

        // --- Feature-Gated Debug UI Event Bindings (debug_spec.md §§2–6) ---
        #[cfg(feature = "debug_vis")]
        {
            let ui_toggle = app.borrow().debug_ui.toggle_btn.clone();
            {
                let app_c = Rc::clone(&app);
                let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                    let mut a = app_c.borrow_mut();
                    a.debug.drawer_open = !a.debug.drawer_open;
                    a.debug_ui.sync_controls(&a.debug);
                });
                let _ = ui_toggle.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
                cb.forget();
            }

            let mode_sel = app.borrow().debug_ui.mode_select.clone();
            {
                let app_c = Rc::clone(&app);
                let sel_c = mode_sel.clone();
                let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                    if let Ok(m) = sel_c.value().parse::<u32>() {
                        let mut a = app_c.borrow_mut();
                        a.debug.mode = m;
                        a.debug_ui.sync_controls(&a.debug);
                    }
                });
                let _ = mode_sel.add_event_listener_with_callback("change", cb.as_ref().unchecked_ref());
                cb.forget();
            }

            let hm_slider = app.borrow().debug_ui.heatmap_slider.clone();
            {
                let app_c = Rc::clone(&app);
                let s_c = hm_slider.clone();
                let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                    if let Ok(v) = s_c.value().parse::<f32>() {
                        let mut a = app_c.borrow_mut();
                        a.debug.heatmap_max = v;
                        a.debug_ui.sync_controls(&a.debug);
                    }
                });
                let _ = hm_slider.add_event_listener_with_callback("input", cb.as_ref().unchecked_ref());
                cb.forget();
            }

            let sl_slider = app.borrow().debug_ui.slice_slider.clone();
            {
                let app_c = Rc::clone(&app);
                let s_c = sl_slider.clone();
                let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                    if let Ok(v) = s_c.value().parse::<f32>() {
                        let mut a = app_c.borrow_mut();
                        a.debug.slice_plane_dist = v;
                        a.debug_ui.sync_controls(&a.debug);
                    }
                });
                let _ = sl_slider.add_event_listener_with_callback("input", cb.as_ref().unchecked_ref());
                cb.forget();
            }

            let freeze_chk = app.borrow().debug_ui.freeze_check.clone();
            {
                let app_c = Rc::clone(&app);
                let c_c = freeze_chk.clone();
                let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                    let mut a = app_c.borrow_mut();
                    if c_c.checked() {
                        a.debug.flags |= FLAG_FREEZE_STREAMING;
                    } else {
                        a.debug.flags &= !FLAG_FREEZE_STREAMING;
                    }
                });
                let _ = freeze_chk.add_event_listener_with_callback("change", cb.as_ref().unchecked_ref());
                cb.forget();
            }

            let oct_slider = app.borrow().debug_ui.octave_slider.clone();
            {
                let app_c = Rc::clone(&app);
                let s_c = oct_slider.clone();
                let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                    if let Ok(v) = s_c.value().parse::<i32>() {
                        let mut a = app_c.borrow_mut();
                        a.debug.max_octave_override = v;
                        a.debug_ui.sync_controls(&a.debug);
                    }
                });
                let _ = oct_slider.add_event_listener_with_callback("input", cb.as_ref().unchecked_ref());
                cb.forget();
            }

            let nofade_chk = app.borrow().debug_ui.nofade_check.clone();
            {
                let app_c = Rc::clone(&app);
                let c_c = nofade_chk.clone();
                let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                    let mut a = app_c.borrow_mut();
                    if c_c.checked() {
                        a.debug.flags |= FLAG_DISABLE_OCTAVE_FADE;
                    } else {
                        a.debug.flags &= !FLAG_DISABLE_OCTAVE_FADE;
                    }
                });
                let _ = nofade_chk.add_event_listener_with_callback("change", cb.as_ref().unchecked_ref());
                cb.forget();
            }

            // Tier isolation checkboxes
            let tier_pairs = [
                (TIER_BRICKS, app.borrow().debug_ui.tier_bricks_check.clone()),
                (TIER_ANALYTICAL, app.borrow().debug_ui.tier_anal_check.clone()),
                (TIER_SUBPIXEL, app.borrow().debug_ui.tier_sub_check.clone()),
            ];
            for (bit, chk) in tier_pairs {
                let app_c = Rc::clone(&app);
                let c_c = chk.clone();
                let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                    let mut a = app_c.borrow_mut();
                    if c_c.checked() {
                        a.debug.tier_mask |= bit;
                    } else {
                        a.debug.tier_mask &= !bit;
                    }
                });
                let _ = chk.add_event_listener_with_callback("change", cb.as_ref().unchecked_ref());
                cb.forget();
            }

            // 9 Composable Overlay checkboxes
            let ovl_list: Vec<(u32, web_sys::HtmlInputElement)> = app
                .borrow()
                .debug_ui
                .overlay_checks
                .iter()
                .map(|(b, el)| (*b, el.clone()))
                .collect();
            for (bit, chk) in ovl_list {
                let app_c = Rc::clone(&app);
                let c_c = chk.clone();
                let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                    let mut a = app_c.borrow_mut();
                    if c_c.checked() {
                        a.debug.overlay_flags |= bit;
                    } else {
                        a.debug.overlay_flags &= !bit;
                    }
                });
                let _ = chk.add_event_listener_with_callback("change", cb.as_ref().unchecked_ref());
                cb.forget();
            }

            // 54 clickable occupancy bitmask cells -> toggle forced_level
            let bit_cells: Vec<web_sys::Element> = app.borrow().debug_ui.bit_cells.clone();
            for (lvl, cell) in bit_cells.into_iter().enumerate() {
                let app_c = Rc::clone(&app);
                let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                    let mut a = app_c.borrow_mut();
                    a.debug.toggle_forced_level(lvl);
                    a.debug_ui.sync_controls(&a.debug);
                });
                let _ = cell.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
                cb.forget();
            }

            // PiP 3D Brick Atlas slice inspector controls
            let pip_chk = app.borrow().debug_ui.pip_check.clone();
            {
                let app_c = Rc::clone(&app);
                let c_c = pip_chk.clone();
                let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                    let mut a = app_c.borrow_mut();
                    a.debug.pip_enabled = c_c.checked();
                    a.debug.pip_timer = 1.0;
                });
                let _ = pip_chk.add_event_listener_with_callback("change", cb.as_ref().unchecked_ref());
                cb.forget();
            }

            let pip_slider = app.borrow().debug_ui.pip_slider.clone();
            {
                let app_c = Rc::clone(&app);
                let s_c = pip_slider.clone();
                let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                    if let Ok(z) = s_c.value().parse::<u32>() {
                        let mut a = app_c.borrow_mut();
                        a.debug.pip_slice_z = z;
                        a.debug.pip_timer = 1.0;
                        a.debug_ui.sync_controls(&a.debug);
                    }
                });
                let _ = pip_slider.add_event_listener_with_callback("input", cb.as_ref().unchecked_ref());
                cb.forget();
            }

            let pip_clear = app.borrow().debug_ui.pip_clear_btn.clone();
            {
                let app_c = Rc::clone(&app);
                let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                    let mut a = app_c.borrow_mut();
                    a.debug.pip_brick_id = None;
                    a.debug.pip_timer = 1.0;
                    a.debug_ui.sync_controls(&a.debug);
                });
                let _ = pip_clear.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
                cb.forget();
            }

            let probe_close = app.borrow().debug_ui.probe_close_btn.clone();
            {
                let app_c = Rc::clone(&app);
                let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                    app_c.borrow().debug_ui.hide_probe_tooltip();
                });
                let _ = probe_close.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
                cb.forget();
            }

            let probe_pip = app.borrow().debug_ui.probe_pip_btn.clone();
            {
                let app_c = Rc::clone(&app);
                let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                    let mut a = app_c.borrow_mut();
                    let brick_opt = a.debug.last_probe.as_ref().map(|s| s.raw.brick_index);
                    if let Some(bid) = brick_opt {
                        if bid < ATLAS_MAX_BRICKS {
                            a.debug.drawer_open = true;
                            a.debug.pip_enabled = true;
                            a.debug.pip_brick_id = Some(bid);
                            a.debug.pip_slice_z = 3;
                            a.debug.pip_timer = 1.0;
                            a.debug_ui.pip_check.set_checked(true);
                            a.debug_ui.sync_controls(&a.debug);
                        }
                    }
                });
                let _ = probe_pip.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
                cb.forget();
            }

            // Performance Demo Runner buttons + JS global hook (window.__runPerfDemo)
            let bench_run = app.borrow().debug_ui.bench_run_btn.clone();
            let bench_sel = app.borrow().debug_ui.bench_select.clone();
            {
                let app_c = Rc::clone(&app);
                let sel_c = bench_sel.clone();
                let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                    let val = sel_c.value();
                    let list = if val == "all" {
                        ALL_SCENARIOS.to_vec()
                    } else if let Ok(idx) = val.parse::<usize>() {
                        ALL_SCENARIOS.get(idx).copied().into_iter().collect()
                    } else {
                        ALL_SCENARIOS.to_vec()
                    };
                    let mut a = app_c.borrow_mut();
                    let App {
                        ref mut bench,
                        ref mut state,
                        ref mut system,
                        ref mut clipmap,
                        ref debug_ui,
                        ..
                    } = *a;
                    bench.start(list, state, system, clipmap);
                    debug_ui.update_bench_table(bench);
                    publish_window_perf("running", None);
                });
                let _ = bench_run.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
                cb.forget();
            }

            let bench_stop = app.borrow().debug_ui.bench_stop_btn.clone();
            {
                let app_c = Rc::clone(&app);
                let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                    let mut a = app_c.borrow_mut();
                    let App {
                        ref mut bench,
                        ref mut state,
                        ..
                    } = *a;
                    bench.stop(state);
                    publish_window_perf("stopped", None);
                });
                let _ = bench_stop.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
                cb.forget();
            }

            let bench_copy = app.borrow().debug_ui.bench_copy_btn.clone();
            {
                let app_c = Rc::clone(&app);
                let btn_c = bench_copy.clone();
                let cb = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                    let json_opt = app_c.borrow().bench.final_json.clone();
                    if let Some(json) = json_opt {
                        web_sys::console::log_1(&JsValue::from_str(&json));
                        // Copy via navigator.clipboard.writeText if available
                        if let Some(win) = web_sys::window() {
                            if let Ok(nav) = js_sys::Reflect::get(win.as_ref(), &JsValue::from_str("navigator")) {
                                if let Ok(clip) = js_sys::Reflect::get(&nav, &JsValue::from_str("clipboard")) {
                                    if let Ok(func) = js_sys::Reflect::get(&clip, &JsValue::from_str("writeText")) {
                                        if let Some(f) = func.dyn_ref::<js_sys::Function>() {
                                            let _ = f.call1(&clip, &JsValue::from_str(&json));
                                        }
                                    }
                                }
                            }
                        }
                        btn_c.set_text_content(Some("Copied!"));
                    } else {
                        btn_c.set_text_content(Some("No Data"));
                    }
                });
                let _ = bench_copy.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref());
                cb.forget();
            }

            // Expose window.__runPerfDemo() for automated browser agents & scripts
            publish_window_perf("idle", None);
            {
                let app_c = Rc::clone(&app);
                let run_fn = Closure::<dyn FnMut()>::new(move || {
                    let mut a = app_c.borrow_mut();
                    a.debug.drawer_open = true;
                    let App {
                        ref mut bench,
                        ref mut state,
                        ref mut system,
                        ref mut clipmap,
                        ref debug,
                        ref debug_ui,
                        ..
                    } = *a;
                    bench.start(ALL_SCENARIOS.to_vec(), state, system, clipmap);
                    debug_ui.sync_controls(debug);
                    debug_ui.update_bench_table(bench);
                    publish_window_perf("running", None);
                });
                let _ = js_sys::Reflect::set(
                    window.as_ref(),
                    &JsValue::from_str("__runPerfDemo"),
                    run_fn.as_ref(),
                );
                run_fn.forget();
            }

            // Auto-start performance demo if URL contains ?bench=1
            if let Ok(loc) = js_sys::Reflect::get(window.as_ref(), &JsValue::from_str("location")) {
                if let Ok(search) = js_sys::Reflect::get(&loc, &JsValue::from_str("search")) {
                    if search.as_string().map(|s| s.contains("bench=1")).unwrap_or(false) {
                        let mut a = app.borrow_mut();
                        a.debug.drawer_open = true;
                        let App {
                            ref mut bench,
                            ref mut state,
                            ref mut system,
                            ref mut clipmap,
                            ref debug,
                            ref debug_ui,
                            ..
                        } = *a;
                        bench.start(ALL_SCENARIOS.to_vec(), state, system, clipmap);
                        debug_ui.sync_controls(debug);
                        publish_window_perf("running", None);
                    }
                }
            }
        }

        // --- Animation Loop ---
        let f: Rc<RefCell<Option<Closure<dyn FnMut(f64)>>>> = Rc::new(RefCell::new(None));
        let g = Rc::clone(&f);
        let app_loop = Rc::clone(&app);

        *g.borrow_mut() = Some(Closure::new(move |now_ms: f64| {
            app_loop.borrow_mut().frame(now_ms);
            request_animation_frame(f.borrow().as_ref().unwrap());
        }));
        request_animation_frame(g.borrow().as_ref().unwrap());

        Ok(())
    }
}
