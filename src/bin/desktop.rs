#[path = "desktop_support/ui.rs"]
mod desktop_ui;

use std::sync::Arc;
use std::time::Instant;

use desktop_ui::{DesktopUiOverlay, UiAction};

use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowAttributes, WindowId};

use solar_sdf_engine::clipmap::ClipmapManager;
use solar_sdf_engine::debug::DebugState;
use solar_sdf_engine::renderer::WebGpuRenderer;
use solar_sdf_engine::solar_system::{SolarSystem, quat_basis};
use solar_sdf_engine::state::{
    EngineState, InputState, MIN_RESOLUTION_SCALE, NavFrame, SETTINGS_FILE,
    default_or_saved_state, format_scale, format_speed_mult, required_vram_bytes,
};

struct DesktopApp {
    window: Option<Arc<Window>>,
    renderer: Option<WebGpuRenderer>,
    ui: Option<DesktopUiOverlay>,
    system: SolarSystem,
    state: EngineState,
    clipmap: ClipmapManager,
    input: InputState,
    debug: DebugState,
    cursor_locked: bool,
    window_w: u32,
    window_h: u32,
    start_instant: Instant,
    last_frame: Instant,
    fps_frames: u32,
    fps_accum: f64,
    fps_display: f64,
    title_timer: f64,
    seed_counter: u64,
}

impl DesktopApp {
    fn new() -> Self {
        let (system, mut state) = default_or_saved_state();
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--scale" => {
                    if let Some(val) = args.next().and_then(|v| v.parse::<f32>().ok()) {
                        state.set_resolution_scale(val);
                    }
                }
                "--fov" => {
                    if let Some(val) = args.next().and_then(|v| v.parse::<f32>().ok()) {
                        state.set_fov_deg(val);
                    }
                }
                _ => {}
            }
        }
        let seed_counter = state.seed;
        let now = Instant::now();
        Self {
            window: None,
            renderer: None,
            ui: None,
            system,
            state,
            clipmap: ClipmapManager::new(),
            input: InputState::default(),
            debug: DebugState::new(),
            cursor_locked: false,
            window_w: 1280,
            window_h: 720,
            start_instant: now,
            last_frame: now,
            fps_frames: 0,
            fps_accum: 0.0,
            fps_display: 0.0,
            title_timer: 1.0,
            seed_counter,
        }
    }

    fn set_cursor_lock(&mut self, locked: bool) {
        self.cursor_locked = locked;
        if let Some(window) = &self.window {
            if locked {
                let _ = window
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined));
                window.set_cursor_visible(false);
            } else {
                let _ = window.set_cursor_grab(CursorGrabMode::None);
                window.set_cursor_visible(true);
            }
        }
    }

    fn sync_resolution_limits(&mut self, warn_if_low: bool) {
        let Some(renderer) = &self.renderer else {
            return;
        };
        let vram = renderer.vram_budget_bytes();
        let (max_scale, below_min) =
            self.state
                .update_max_resolution_scale(vram, self.window_w, self.window_h);
        if below_min && warn_if_low {
            let min_req = required_vram_bytes(
                self.window_w,
                self.window_h,
                self.state.horizontal_fov,
                MIN_RESOLUTION_SCALE,
            );
            eprintln!(
                "Warning: Available VRAM ({:.0} MiB) is lower than the {:.0} MiB required for minimum resolution scale {:.2}x at {}x{}, {:.0}° FOV. Clamping to {:.2}x.",
                vram as f64 / (1024.0 * 1024.0),
                min_req as f64 / (1024.0 * 1024.0),
                MIN_RESOLUTION_SCALE,
                self.window_w,
                self.window_h,
                self.state.fov_deg,
                max_scale
            );
        }
        let target_w = ((self.window_w as f64 * self.state.resolution_scale as f64).floor() as u32).max(64);
        let target_h = ((self.window_h as f64 * self.state.resolution_scale as f64).floor() as u32).max(64);
        if let Some(renderer) = &mut self.renderer {
            renderer.resize_desktop(target_w, target_h, self.window_w, self.window_h);
        }
    }

    fn update_title(&self) {
        let Some(window) = &self.window else {
            return;
        };
        let alt_str = match self.state.nav_frame {
            NavFrame::Planet { .. } => format!("Alt {}", format_scale(self.state.surface_distance.max(0.0))),
            NavFrame::Space => {
                let (name, dist) = self.state.closest_body_distance(&self.system);
                format!("{} ({name})", format_scale(dist))
            }
        };
        let (rw, rh) = self
            .renderer
            .as_ref()
            .map(|r| r.dimensions())
            .unwrap_or((self.window_w, self.window_h));
        window.set_title(&format!(
            "Solar SDF | {:.0} FPS | {} | {alt_str} | Scale {} | Spd {} | Atlas {:.1}% | Res {:.2}x/{:.2}x ({rw}x{rh}) | FOV {:.0}°",
            self.fps_display,
            self.state.nav_mode_label(&self.system),
            format_scale(self.state.player_scale),
            format_speed_mult(self.state.speed_multiplier),
            self.clipmap.utilization_pct(),
            self.state.resolution_scale,
            self.state.max_resolution_scale,
            self.state.fov_deg,
        ));
    }

    fn render_frame(&mut self) {
        let now = Instant::now();
        let raw_dt = (now - self.last_frame).as_secs_f64().clamp(0.0001, 0.25);
        self.last_frame = now;
        let dt = raw_dt.min(0.05);

        self.fps_frames += 1;
        self.fps_accum += raw_dt;
        if self.fps_accum >= 0.4 {
            self.fps_display = (self.fps_frames as f64) / self.fps_accum;
            self.fps_frames = 0;
            self.fps_accum = 0.0;
        }

        self.system
            .stream_around(self.state.position, self.clipmap.pixel_angle);
        self.state.step(&mut self.input, dt, &self.system);

        let cam_fwd = quat_basis(self.state.orientation).forward;
        let update = self.clipmap.update_with_forced_level(
            self.state.position,
            cam_fwd,
            self.state.horizontal_fov,
            self.window_w,
            self.state.resolution_scale,
            &self.system,
            self.debug.forced_level,
        );

        let time_sec = (now - self.start_instant).as_secs_f32();
        let fps = self.fps_display;
        let state = &self.state;
        let system = &self.system;
        let clipmap = &self.clipmap;
        let debug = &self.debug;
        let scene_w = ((self.window_w as f64 * self.state.resolution_scale as f64).floor() as u32).max(64);
        let scene_h = ((self.window_h as f64 * self.state.resolution_scale as f64).floor() as u32).max(64);
        if let Some(renderer) = &mut self.renderer {
            if let Some(ui) = &mut self.ui {
                let mut cb = |device: &wgpu::Device,
                              queue: &wgpu::Queue,
                              encoder: &mut wgpu::CommandEncoder,
                              target_view: &wgpu::TextureView,
                              sw: u32,
                              sh: u32| {
                    ui.build_and_render(
                        device,
                        queue,
                        encoder,
                        target_view,
                        sw,
                        sh,
                        scene_w,
                        scene_h,
                        fps,
                        state,
                        system,
                        clipmap,
                        debug,
                        dt as f32,
                    );
                };
                renderer.render_with_overlay(
                    state,
                    system,
                    clipmap,
                    &update,
                    time_sec,
                    debug,
                    &mut cb,
                );
            } else {
                renderer.render(state, system, clipmap, &update, time_sec, debug, None);
            }
            if let Some([free_top, _job_cnt, tot_baked, tot_freed]) = renderer.take_clipmap_stats() {
                self.clipmap.apply_gpu_stats(free_top, tot_baked, tot_freed);
            }
        }

        if self.state.dirty_save && self.state.time_since_save >= 1.5 {
            self.state.save_to_storage();
        }

        self.title_timer += raw_dt;
        if self.title_timer >= 0.25 {
            self.title_timer = 0.0;
            self.update_title();
        }
    }
}

impl ApplicationHandler for DesktopApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title("Multi-Scale SDF Solar System Engine")
            .with_inner_size(LogicalSize::new(1280.0, 720.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        let phys = window.inner_size();
        self.window_w = phys.width.max(64);
        self.window_h = phys.height.max(64);

        let _ = (
            ((self.window_w as f64 * MIN_RESOLUTION_SCALE as f64).floor() as u32).max(64),
            ((self.window_h as f64 * MIN_RESOLUTION_SCALE as f64).floor() as u32).max(64),
        );

        let renderer = pollster::block_on(WebGpuRenderer::new_window(
            Arc::clone(&window),
            self.window_w,
            self.window_h,
        ))
        .expect("Failed to initialize native GPU renderer");

        println!("=== Solar SDF Native Desktop ===");
        println!("GPU Adapter : {}", renderer.adapter_name());
        println!("GPU Driver  : {}", renderer.adapter_driver());
        println!(
            "VRAM Limit  : {:.0} MiB (adapter max_buffer_size)",
            renderer.vram_budget_bytes() as f64 / (1024.0 * 1024.0)
        );
        println!("GPU Limits  : {}", renderer.gpu_limits_summary());
        println!("Settings    : {SETTINGS_FILE} (shared PersistedState JSON; flags: --scale 0.25 --fov 75)");
        println!("Controls    : Click canvas to look (Esc unlocks) | Tab/F1 Settings | ` Debug Views");
        println!("              WASD move | Space/C up/down | Q/E roll | Shift 2x | Ctrl 0.5x | Wheel");
        println!("              Z/X scale | N noclip | 1 Surface | 2 Solar | R New Seed | Arrows Res/FOV");

        let ui = renderer
            .desktop_surface_format()
            .map(|fmt| DesktopUiOverlay::new(renderer.device(), renderer.queue(), fmt));
        self.window = Some(window);
        self.renderer = Some(renderer);
        self.ui = ui;
        // Preserve saved/--scale resolution scale clamped to VRAM-computed max.
        self.sync_resolution_limits(true);
        println!(
            "Startup     : Res {:.2}x (max {:.2}x), FOV {:.0}°",
            self.state.resolution_scale, self.state.max_resolution_scale, self.state.fov_deg
        );
        self.update_title();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                self.state.save_to_storage();
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    self.window_w = size.width.max(64);
                    self.window_h = size.height.max(64);
                    self.sync_resolution_limits(false);
                    self.update_title();
                }
            }
            WindowEvent::Focused(false) => {
                self.input.clear_keys();
                self.set_cursor_lock(false);
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(ui) = &mut self.ui {
                    ui.set_cursor_pos(position.x, position.y, self.window_w, self.window_h);
                    let act = ui.handle_mouse_drag(&mut self.state, &mut self.debug);
                    self.apply_ui_action(act);
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button: MouseButton::Left,
                ..
            } => {
                if let Some(ui) = &mut self.ui {
                    ui.handle_mouse_up();
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if !self.cursor_locked {
                    if let Some(ui) = &mut self.ui {
                        let (consumed, act) = ui.handle_mouse_down(&mut self.state, &mut self.debug);
                        self.apply_ui_action(act);
                        if consumed {
                            return;
                        }
                    }
                }
                self.set_cursor_lock(!self.cursor_locked);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let y = match delta {
                    MouseScrollDelta::LineDelta(_, dy) => -dy as f64,
                    MouseScrollDelta::PixelDelta(pos) => -pos.y,
                };
                self.state.adjust_speed_multiplier(y);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::Escape if pressed => self.set_cursor_lock(false),
                        KeyCode::Tab | KeyCode::F1 if pressed && !event.repeat => {
                            if let Some(ui) = &mut self.ui {
                                ui.settings_open = !ui.settings_open;
                            }
                        }
                        KeyCode::Backquote if pressed && !event.repeat => {
                            if let Some(ui) = &mut self.ui {
                                ui.debug_open = !ui.debug_open;
                            }
                        }
                        KeyCode::KeyW => self.input.forward = pressed,
                        KeyCode::KeyS => self.input.backward = pressed,
                        KeyCode::KeyA => self.input.left = pressed,
                        KeyCode::KeyD => self.input.right = pressed,
                        KeyCode::Space => self.input.up = pressed,
                        KeyCode::KeyC => self.input.down = pressed,
                        KeyCode::KeyQ => self.input.roll_left = pressed,
                        KeyCode::KeyE => self.input.roll_right = pressed,
                        KeyCode::KeyZ | KeyCode::Minus => self.input.shrink = pressed,
                        KeyCode::KeyX | KeyCode::Equal => self.input.grow = pressed,
                        KeyCode::ShiftLeft | KeyCode::ShiftRight if pressed && !event.repeat => {
                            self.state.double_speed();
                        }
                        KeyCode::ControlLeft | KeyCode::ControlRight
                            if pressed && !event.repeat =>
                        {
                            self.state.halve_speed();
                        }
                        KeyCode::KeyN if pressed && !event.repeat => {
                            self.state.noclip = !self.state.noclip;
                        }
                        KeyCode::Digit1 if pressed && !event.repeat => {
                            let sys = self.system.clone();
                            self.state.jump_to_planet_surface(&sys);
                            self.clipmap.reset_all();
                        }
                        KeyCode::Digit2 if pressed && !event.repeat => {
                            let sys = self.system.clone();
                            self.state.jump_to_solar_system(&sys);
                            self.clipmap.reset_all();
                        }
                        KeyCode::KeyR if pressed && !event.repeat => {
                            self.seed_counter = self.seed_counter.wrapping_add(1337);
                            let sys = SolarSystem::generate(self.seed_counter);
                            self.state.seed = self.seed_counter;
                            self.state.jump_to_planet_surface(&sys);
                            self.system = sys;
                            self.clipmap.reset_all();
                        }
                        KeyCode::ArrowUp if pressed => {
                            self.state
                                .set_resolution_scale(self.state.resolution_scale + 0.05);
                            self.sync_resolution_limits(false);
                            self.state.save_to_storage();
                            self.update_title();
                            println!(
                                "Res Scale   : {:.2}x (max {:.2}x)",
                                self.state.resolution_scale, self.state.max_resolution_scale
                            );
                        }
                        KeyCode::ArrowDown if pressed => {
                            self.state
                                .set_resolution_scale(self.state.resolution_scale - 0.05);
                            self.sync_resolution_limits(false);
                            self.state.save_to_storage();
                            self.update_title();
                            println!(
                                "Res Scale   : {:.2}x (max {:.2}x)",
                                self.state.resolution_scale, self.state.max_resolution_scale
                            );
                        }
                        KeyCode::ArrowRight if pressed => {
                            self.state.set_fov_deg(self.state.fov_deg + 5.0);
                            self.sync_resolution_limits(false);
                            self.state.save_to_storage();
                            self.update_title();
                            println!(
                                "FOV         : {:.0}° (max res {:.2}x)",
                                self.state.fov_deg, self.state.max_resolution_scale
                            );
                        }
                        KeyCode::ArrowLeft if pressed => {
                            self.state.set_fov_deg(self.state.fov_deg - 5.0);
                            self.sync_resolution_limits(false);
                            self.state.save_to_storage();
                            self.update_title();
                            println!(
                                "FOV         : {:.0}° (max res {:.2}x)",
                                self.state.fov_deg, self.state.max_resolution_scale
                            );
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if self.cursor_locked {
            if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
                self.input.look_dx += dx * 0.0022;
                self.input.look_dy += dy * 0.0022;
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

impl DesktopApp {
    fn apply_ui_action(&mut self, action: UiAction) {
        match action {
            UiAction::None | UiAction::DebugChanged => {}
            UiAction::ResolutionChanged => {
                self.sync_resolution_limits(false);
                self.state.save_to_storage();
                self.update_title();
            }
            UiAction::FovChanged => {
                self.sync_resolution_limits(false);
                self.state.save_to_storage();
                self.update_title();
            }
            UiAction::ResetSurface => {
                let sys = self.system.clone();
                self.state.jump_to_planet_surface(&sys);
                self.clipmap.reset_all();
                self.state.save_to_storage();
                self.update_title();
            }
            UiAction::ResetSolar => {
                let sys = self.system.clone();
                self.state.jump_to_solar_system(&sys);
                self.clipmap.reset_all();
                self.state.save_to_storage();
                self.update_title();
            }
            UiAction::NewSeed => {
                self.seed_counter = self.seed_counter.wrapping_add(1337);
                let sys = SolarSystem::generate(self.seed_counter);
                self.state.seed = self.seed_counter;
                self.state.jump_to_planet_surface(&sys);
                self.system = sys;
                self.clipmap.reset_all();
                self.state.save_to_storage();
                self.update_title();
            }
            UiAction::ToggleNoclip => {
                self.state.noclip = !self.state.noclip;
                self.update_title();
            }
            UiAction::SaveState => {
                self.state.save_to_storage();
            }
        }
    }
}

fn main() {
    let event_loop = EventLoop::new().expect("create event loop");
    let mut app = DesktopApp::new();
    event_loop.run_app(&mut app).expect("run desktop app");
}
