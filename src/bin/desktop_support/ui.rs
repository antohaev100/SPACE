//! Zero-dependency pure-`wgpu` desktop Settings & Debug Views overlay.
//! Renders crisp dark-slate panels, clickable buttons, sliders, checkboxes, and
//! an embedded 5x7 ASCII bitmap font directly on top of the swapchain frame.

use bytemuck::{Pod, Zeroable};

use solar_sdf_engine::clipmap::ClipmapManager;
use solar_sdf_engine::debug::{
    DEBUG_MODE_COUNT, DEBUG_MODE_NAMES, DebugState, FLAG_DISABLE_OCTAVE_FADE,
    FLAG_FREEZE_STREAMING, OVERLAY_LABELS, TIER_ANALYTICAL, TIER_BRICKS, TIER_SUBPIXEL,
};
use solar_sdf_engine::solar_system::SolarSystem;
use solar_sdf_engine::state::{
    EngineState, MAX_FOV_DEG, MIN_FOV_DEG, MIN_RESOLUTION_SCALE, NavFrame, format_scale,
    format_speed_mult,
};

const MAX_INSTANCES: usize = 16_384;
const GLYPH_W: usize = 5;
const GLYPH_H: usize = 7;
const ATLAS_COLS: usize = 16;
const ATLAS_ROWS: usize = 6; // 96 slots for ASCII 32..=127
const ATLAS_W: u32 = (ATLAS_COLS * GLYPH_W) as u32;
const ATLAS_H: u32 = (ATLAS_ROWS * GLYPH_H) as u32;

/// Actions emitted by the overlay for `DesktopApp` to apply.
#[derive(Debug, Clone, Copy)]
pub enum UiAction {
    None,
    ResolutionChanged,
    FovChanged,
    ResetSurface,
    ResetSolar,
    NewSeed,
    ToggleNoclip,
    SaveState,
    DebugChanged,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct UiInstance {
    rect: [f32; 4], // x, y, w, h in virtual UI pixels
    uv: [f32; 4],   // u0, v0, u1, v1 (if uv.z < 0.0 -> solid color rect)
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct UiUniform {
    screen: [f32; 4], // vw, vh, 0, 0
}

#[derive(Clone, Copy)]
struct Rect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

impl Rect {
    fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }
}

#[derive(Clone, Copy)]
enum ControlId {
    ToggleSettings,
    ToggleDebug,
    ResSlider,
    FovSlider,
    BtnNoclip,
    BtnSurface,
    BtnSolar,
    BtnSeed,
    BtnSave,
    DbgPrevMode,
    DbgNextMode,
    DbgMode(u32),
    DbgTier(u32),
    DbgFlag(u32),
    DbgHeatmapSlider,
    DbgSliceSlider,
    DbgForcedLvlSlider,
    DbgOctaveSlider,
    DbgOverlay(u32),
}

#[derive(Clone, Copy)]
struct HitBox {
    rect: Rect,
    id: ControlId,
}

const OVERLAY_WGSL: &str = r#"
struct UiUniform {
    screen: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: UiUniform;
@group(0) @binding(1) var font_tex: texture_2d<f32>;
@group(0) @binding(2) var font_samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) is_text: f32,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @location(0) rect: vec4<f32>,
    @location(1) uv_bounds: vec4<f32>,
    @location(2) color: vec4<f32>,
) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
    );
    let c = corners[vid];
    let px = rect.xy + c * rect.zw;
    let ndc = vec2<f32>(
        (px.x / max(u.screen.x, 1.0)) * 2.0 - 1.0,
        1.0 - (px.y / max(u.screen.y, 1.0)) * 2.0,
    );
    var out: VsOut;
    out.pos = vec4<f32>(ndc, 0.0, 1.0);
    out.is_text = select(0.0, 1.0, uv_bounds.z >= 0.0);
    out.uv = mix(uv_bounds.xy, max(uv_bounds.zw, vec2<f32>(0.0)), c);
    out.color = color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (in.is_text > 0.5) {
        let a = textureSampleLevel(font_tex, font_samp, in.uv, 0.0).r;
        if (a < 0.2) { discard; }
        return vec4<f32>(in.color.rgb, in.color.a * a);
    }
    return in.color;
}
"#;

pub struct DesktopUiOverlay {
    pub settings_open: bool,
    pub debug_open: bool,
    pub save_flash: f32,
    virtual_w: f32,
    virtual_h: f32,
    mouse_vx: f32,
    mouse_vy: f32,
    active_slider: Option<ControlId>,
    hits: Vec<HitBox>,
    instances: Vec<UiInstance>,
    panel_rects: Vec<Rect>,

    uniform_buf: wgpu::Buffer,
    instance_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    pipeline: wgpu::RenderPipeline,
}

impl DesktopUiOverlay {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let font_data = build_font_atlas();
        let font_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("DesktopUiFont5x7"),
            size: wgpu::Extent3d {
                width: ATLAS_W,
                height: ATLAS_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &font_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &font_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ATLAS_W),
                rows_per_image: Some(ATLAS_H),
            },
            wgpu::Extent3d {
                width: ATLAS_W,
                height: ATLAS_H,
                depth_or_array_layers: 1,
            },
        );
        let font_view = font_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let font_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("DesktopUiFontSampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("DesktopUiUniform"),
            size: std::mem::size_of::<UiUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("DesktopUiInstances"),
            size: (MAX_INSTANCES * std::mem::size_of::<UiInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("DesktopUiBGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("DesktopUiBG"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&font_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&font_samp),
                },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("DesktopUiShader"),
            source: wgpu::ShaderSource::Wgsl(OVERLAY_WGSL.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("DesktopUiPipelineLayout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("DesktopUiPipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<UiInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x4,
                        1 => Float32x4,
                        2 => Float32x4,
                    ],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            settings_open: true,
            debug_open: false,
            save_flash: 0.0,
            virtual_w: 1280.0,
            virtual_h: 720.0,
            mouse_vx: 0.0,
            mouse_vy: 0.0,
            active_slider: None,
            hits: Vec::with_capacity(64),
            instances: Vec::with_capacity(4096),
            panel_rects: Vec::with_capacity(8),
            uniform_buf,
            instance_buf,
            bind_group,
            pipeline,
        }
    }

    pub fn set_cursor_pos(&mut self, px: f64, py: f64, win_w: u32, win_h: u32) {
        self.mouse_vx = (px as f32 / win_w.max(1) as f32) * self.virtual_w;
        self.mouse_vy = (py as f32 / win_h.max(1) as f32) * self.virtual_h;
    }

    pub fn is_mouse_over_ui(&self) -> bool {
        self.panel_rects
            .iter()
            .any(|r| r.contains(self.mouse_vx, self.mouse_vy))
    }

    pub fn handle_mouse_up(&mut self) {
        self.active_slider = None;
    }

    /// Returns `(consumed, action)`. If `consumed == true`, do NOT toggle pointer lock.
    pub fn handle_mouse_down(
        &mut self,
        state: &mut EngineState,
        debug: &mut DebugState,
    ) -> (bool, UiAction) {
        let px = self.mouse_vx;
        let py = self.mouse_vy;
        for hb in self.hits.iter().rev() {
            if hb.rect.contains(px, py) {
                match hb.id {
                    ControlId::ToggleSettings => {
                        self.settings_open = !self.settings_open;
                        return (true, UiAction::None);
                    }
                    ControlId::ToggleDebug => {
                        self.debug_open = !self.debug_open;
                        return (true, UiAction::None);
                    }
                    ControlId::BtnNoclip => return (true, UiAction::ToggleNoclip),
                    ControlId::BtnSurface => return (true, UiAction::ResetSurface),
                    ControlId::BtnSolar => return (true, UiAction::ResetSolar),
                    ControlId::BtnSeed => return (true, UiAction::NewSeed),
                    ControlId::BtnSave => {
                        self.save_flash = 1.5;
                        return (true, UiAction::SaveState);
                    }
                    ControlId::DbgPrevMode => {
                        debug.cycle_mode(-1);
                        return (true, UiAction::DebugChanged);
                    }
                    ControlId::DbgNextMode => {
                        debug.cycle_mode(1);
                        return (true, UiAction::DebugChanged);
                    }
                    ControlId::DbgMode(m) => {
                        debug.mode = m;
                        return (true, UiAction::DebugChanged);
                    }
                    ControlId::DbgTier(bit) => {
                        debug.tier_mask ^= bit;
                        return (true, UiAction::DebugChanged);
                    }
                    ControlId::DbgFlag(bit) => {
                        debug.flags ^= bit;
                        return (true, UiAction::DebugChanged);
                    }
                    ControlId::DbgOverlay(bit) => {
                        debug.overlay_flags ^= bit;
                        return (true, UiAction::DebugChanged);
                    }
                    sid @ (ControlId::ResSlider
                    | ControlId::FovSlider
                    | ControlId::DbgHeatmapSlider
                    | ControlId::DbgSliceSlider
                    | ControlId::DbgForcedLvlSlider
                    | ControlId::DbgOctaveSlider) => {
                        self.active_slider = Some(sid);
                        let act = self.apply_slider(sid, hb.rect, px, state, debug);
                        return (true, act);
                    }
                }
            }
        }
        if self.is_mouse_over_ui() {
            return (true, UiAction::None);
        }
        (false, UiAction::None)
    }

    pub fn handle_mouse_drag(
        &mut self,
        state: &mut EngineState,
        debug: &mut DebugState,
    ) -> UiAction {
        let Some(sid) = self.active_slider else {
            return UiAction::None;
        };
        let px = self.mouse_vx;
        for hb in &self.hits {
            if std::mem::discriminant(&hb.id) == std::mem::discriminant(&sid) {
                return self.apply_slider(sid, hb.rect, px, state, debug);
            }
        }
        UiAction::None
    }

    fn apply_slider(
        &self,
        id: ControlId,
        rect: Rect,
        px: f32,
        state: &mut EngineState,
        debug: &mut DebugState,
    ) -> UiAction {
        let t = ((px - rect.x) / rect.w.max(1.0)).clamp(0.0, 1.0);
        match id {
            ControlId::ResSlider => {
                let hi = state.max_resolution_scale.max(MIN_RESOLUTION_SCALE);
                let v = MIN_RESOLUTION_SCALE + t * (hi - MIN_RESOLUTION_SCALE);
                let snapped = (v * 100.0).round() / 100.0;
                state.set_resolution_scale(snapped);
                UiAction::ResolutionChanged
            }
            ControlId::FovSlider => {
                let v = (MIN_FOV_DEG + t * (MAX_FOV_DEG - MIN_FOV_DEG)).round();
                state.set_fov_deg(v);
                UiAction::FovChanged
            }
            ControlId::DbgHeatmapSlider => {
                debug.heatmap_max = (8.0 + t * (512.0 - 8.0)).round();
                UiAction::DebugChanged
            }
            ControlId::DbgSliceSlider => {
                debug.slice_plane_dist = (1.0 + t * (200.0 - 1.0)).round();
                UiAction::DebugChanged
            }
            ControlId::DbgForcedLvlSlider => {
                debug.forced_level = (-1.0 + t * 54.0).round() as i32;
                UiAction::DebugChanged
            }
            ControlId::DbgOctaveSlider => {
                debug.max_octave_override = (-1.0 + t * 17.0).round() as i32;
                UiAction::DebugChanged
            }
            _ => UiAction::None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_and_render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        surface_w: u32,
        surface_h: u32,
        render_w: u32,
        render_h: u32,
        fps: f64,
        state: &EngineState,
        system: &SolarSystem,
        clipmap: &ClipmapManager,
        debug: &DebugState,
        dt: f32,
    ) {
        let _ = device;
        self.save_flash = (self.save_flash - dt).max(0.0);
        self.instances.clear();
        self.hits.clear();
        self.panel_rects.clear();

        // Keep layout in crisp 1280x720 virtual space scaled to the full native surface size
        let aspect = (surface_w as f32 / surface_h.max(1) as f32).clamp(0.5, 4.0);
        self.virtual_h = 720.0;
        self.virtual_w = (720.0 * aspect).max(640.0);

        let bg = [0.027, 0.039, 0.067, 0.88];
        let border = [0.118, 0.161, 0.231, 1.0];
        let btn_bg = [0.075, 0.110, 0.180, 0.96];
        let btn_hover = [0.118, 0.173, 0.275, 0.98];
        let amber = [0.961, 0.620, 0.043, 1.0];
        let dark_txt = [0.024, 0.031, 0.055, 1.0];
        let white = [0.973, 0.980, 0.988, 1.0];
        let muted = [0.580, 0.639, 0.722, 1.0];
        let track_bg = [0.043, 0.067, 0.118, 1.0];

        // Top-left persistent bar: [Settings] [Debug] | FPS | Res | Mode
        let bar_y = 12.0;
        let btn_h = 26.0;
        let s_rect = Rect { x: 12.0, y: bar_y, w: 92.0, h: btn_h };
        self.draw_button(
            s_rect,
            "Settings",
            ControlId::ToggleSettings,
            if self.settings_open { amber } else { btn_bg },
            if self.settings_open { dark_txt } else { white },
            border,
            btn_hover,
        );
        self.panel_rects.push(s_rect);

        let d_rect = Rect { x: 110.0, y: bar_y, w: 72.0, h: btn_h };
        self.draw_button(
            d_rect,
            "Debug",
            ControlId::ToggleDebug,
            if self.debug_open { amber } else { btn_bg },
            if self.debug_open { dark_txt } else { white },
            border,
            btn_hover,
        );
        self.panel_rects.push(d_rect);

        let pill = Rect { x: 188.0, y: bar_y, w: 280.0, h: btn_h };
        self.push_panel(pill, bg, border);
        self.push_text(
            pill.x + 8.0,
            pill.y + 7.0,
            &format!(
                "{:.0} FPS | {:.2}x/{:.2}x | {}",
                fps,
                state.resolution_scale,
                state.max_resolution_scale,
                state.nav_mode_label(system)
            ),
            1.2,
            white,
        );

        // Collapsible Settings panel (left side)
        if self.settings_open {
            let panel = Rect { x: 12.0, y: 44.0, w: 290.0, h: 382.0 };
            self.push_panel(panel, bg, border);
            self.panel_rects.push(panel);

            let x = panel.x + 12.0;
            let iw = panel.w - 24.0;
            let mut y = panel.y + 10.0;

            let alt_str = match state.nav_frame {
                NavFrame::Planet { .. } => {
                    format!("Alt: {}", format_scale(state.surface_distance.max(0.0)))
                }
                NavFrame::Space => {
                    let (name, dist) = state.closest_body_distance(system);
                    format!("Nearest: {} ({})", format_scale(dist), name)
                }
            };
            self.push_text(x, y, &alt_str, 1.35, white); y += 16.0;
            self.push_text(
                x,
                y,
                &format!(
                    "Scale: {}  Spd: {}",
                    format_scale(state.player_scale),
                    format_speed_mult(state.speed_multiplier)
                ),
                1.35,
                muted,
            );
            y += 16.0;
            self.push_text(
                x,
                y,
                &format!(
                    "Atlas: {:.1}%  {}",
                    clipmap.utilization_pct(),
                    clipmap.populated_level_summary()
                ),
                1.35,
                muted,
            );
            y += 22.0;

            // Resolution Scale slider (clamped to VRAM max)
            self.push_text(
                x,
                y,
                &format!(
                    "Res Scale {:.2}x / max {:.2}x",
                    state.resolution_scale, state.max_resolution_scale
                ),
                1.35,
                white,
            );
            y += 16.0;
            let res_frac = ((state.resolution_scale - MIN_RESOLUTION_SCALE)
                / (state.max_resolution_scale - MIN_RESOLUTION_SCALE).max(0.001))
            .clamp(0.0, 1.0);
            self.draw_slider(
                Rect { x, y, w: iw, h: 16.0 },
                res_frac,
                ControlId::ResSlider,
                track_bg,
                amber,
                border,
            );
            y += 22.0;
            self.push_text(
                x,
                y,
                &format!("Backing: {}x{}", render_w, render_h),
                1.2,
                muted,
            );
            y += 20.0;

            // FOV slider
            self.push_text(x, y, &format!("FOV (POV): {:.0} deg", state.fov_deg), 1.35, white);
            y += 16.0;
            let fov_frac =
                ((state.fov_deg - MIN_FOV_DEG) / (MAX_FOV_DEG - MIN_FOV_DEG)).clamp(0.0, 1.0);
            self.draw_slider(
                Rect { x, y, w: iw, h: 16.0 },
                fov_frac,
                ControlId::FovSlider,
                track_bg,
                amber,
                border,
            );
            y += 26.0;

            // Buttons
            let noclip_lbl = if state.noclip {
                "Noclip: ON (N)"
            } else {
                "Collision: ON (N)"
            };
            self.draw_button(
                Rect { x, y, w: iw, h: 26.0 },
                noclip_lbl,
                ControlId::BtnNoclip,
                if state.noclip { amber } else { btn_bg },
                if state.noclip { dark_txt } else { white },
                border,
                btn_hover,
            );
            y += 32.0;
            self.draw_button(
                Rect { x, y, w: iw, h: 26.0 },
                "Reset to Planet Surface (1)",
                ControlId::BtnSurface,
                btn_bg,
                white,
                border,
                btn_hover,
            );
            y += 32.0;
            self.draw_button(
                Rect { x, y, w: iw, h: 26.0 },
                "Reset to Solar System (2)",
                ControlId::BtnSolar,
                btn_bg,
                white,
                border,
                btn_hover,
            );
            y += 32.0;
            self.draw_button(
                Rect { x, y, w: iw, h: 26.0 },
                "New Seed / Regenerate (R)",
                ControlId::BtnSeed,
                amber,
                dark_txt,
                amber,
                amber,
            );
            y += 32.0;
            let save_lbl = if self.save_flash > 0.0 {
                "Saved solar_sdf_settings.json!"
            } else {
                "Save Settings (JSON)"
            };
            self.draw_button(
                Rect { x, y, w: iw, h: 26.0 },
                save_lbl,
                ControlId::BtnSave,
                btn_bg,
                if self.save_flash > 0.0 { amber } else { white },
                border,
                btn_hover,
            );
            y += 34.0;
            self.push_text(x, y, "Tab: Settings | `: Debug | Esc: Unlock", 1.1, muted);
        }

        // Collapsible Debug Views panel (right side)
        if self.debug_open {
            let pw = 430.0;
            let ph = 656.0;
            let panel = Rect {
                x: self.virtual_w - pw - 12.0,
                y: 12.0,
                w: pw,
                h: ph,
            };
            self.push_panel(panel, bg, border);
            self.panel_rects.push(panel);

            let x = panel.x + 10.0;
            let iw = panel.w - 20.0;
            let mut y = panel.y + 8.0;

            self.push_text(x, y + 4.0, "DEBUG VIEWS", 1.4, amber);
            self.draw_button(
                Rect { x: x + iw - 120.0, y, w: 56.0, h: 22.0 },
                "< Prev",
                ControlId::DbgPrevMode,
                btn_bg,
                white,
                border,
                btn_hover,
            );
            self.draw_button(
                Rect { x: x + iw - 58.0, y, w: 58.0, h: 22.0 },
                "Next >",
                ControlId::DbgNextMode,
                btn_bg,
                white,
                border,
                btn_hover,
            );
            y += 28.0;

            // All 27 debug modes in a 2-column grid
            let col_w = (iw - 6.0) * 0.5;
            let row_h = 18.0;
            for (idx, name) in DEBUG_MODE_NAMES.iter().enumerate() {
                let m = idx as u32;
                let col = idx % 2;
                let row = idx / 2;
                let rx = x + (col as f32) * (col_w + 6.0);
                let ry = y + (row as f32) * (row_h + 2.0);
                let active = debug.mode == m;
                let short = if name.len() > 26 { &name[..26] } else { name };
                self.draw_button(
                    Rect { x: rx, y: ry, w: col_w, h: row_h },
                    short,
                    ControlId::DbgMode(m),
                    if active { amber } else { btn_bg },
                    if active { dark_txt } else { white },
                    border,
                    btn_hover,
                );
            }
            let rows = (DEBUG_MODE_COUNT as usize).div_ceil(2);
            y += (rows as f32) * (row_h + 2.0) + 8.0;

            // Tier isolation toggles
            self.push_text(x, y, "Tiers:", 1.25, muted);
            let tw = (iw - 58.0) / 3.0;
            let tiers = [
                (TIER_BRICKS, "Bricks"),
                (TIER_ANALYTICAL, "Analyt"),
                (TIER_SUBPIXEL, "Subpx"),
            ];
            for (i, (bit, lbl)) in tiers.iter().enumerate() {
                let on = (debug.tier_mask & bit) != 0;
                self.draw_button(
                    Rect { x: x + 52.0 + (i as f32) * (tw + 3.0), y: y - 4.0, w: tw, h: 20.0 },
                    lbl,
                    ControlId::DbgTier(*bit),
                    if on { amber } else { btn_bg },
                    if on { dark_txt } else { white },
                    border,
                    btn_hover,
                );
            }
            y += 22.0;

            // Behavior flags
            let fw = (iw - 6.0) * 0.5;
            let freeze_on = (debug.flags & FLAG_FREEZE_STREAMING) != 0;
            let nofade_on = (debug.flags & FLAG_DISABLE_OCTAVE_FADE) != 0;
            self.draw_button(
                Rect { x, y, w: fw, h: 20.0 },
                if freeze_on { "Freeze Stream: ON" } else { "Freeze Stream: OFF" },
                ControlId::DbgFlag(FLAG_FREEZE_STREAMING),
                if freeze_on { amber } else { btn_bg },
                if freeze_on { dark_txt } else { white },
                border,
                btn_hover,
            );
            self.draw_button(
                Rect { x: x + fw + 6.0, y, w: fw, h: 20.0 },
                if nofade_on { "No Oct Fade: ON" } else { "No Oct Fade: OFF" },
                ControlId::DbgFlag(FLAG_DISABLE_OCTAVE_FADE),
                if nofade_on { amber } else { btn_bg },
                if nofade_on { dark_txt } else { white },
                border,
                btn_hover,
            );
            y += 26.0;

            // Debug sliders
            self.push_text(x, y, &format!("Heatmap Max: {:.0}", debug.heatmap_max), 1.15, white);
            self.draw_slider(
                Rect { x: x + 150.0, y: y - 1.0, w: iw - 150.0, h: 12.0 },
                ((debug.heatmap_max - 8.0) / (512.0 - 8.0)).clamp(0.0, 1.0),
                ControlId::DbgHeatmapSlider,
                track_bg,
                amber,
                border,
            );
            y += 17.0;
            self.push_text(x, y, &format!("Slice Dist: {:.0}m", debug.slice_plane_dist), 1.15, white);
            self.draw_slider(
                Rect { x: x + 150.0, y: y - 1.0, w: iw - 150.0, h: 12.0 },
                ((debug.slice_plane_dist - 1.0) / (200.0 - 1.0)).clamp(0.0, 1.0),
                ControlId::DbgSliceSlider,
                track_bg,
                amber,
                border,
            );
            y += 17.0;
            let fl_str = if debug.forced_level < 0 {
                "Auto".to_string()
            } else {
                format!("L{:02}", debug.forced_level)
            };
            self.push_text(x, y, &format!("Forced Lvl: {fl_str}"), 1.15, white);
            self.draw_slider(
                Rect { x: x + 150.0, y: y - 1.0, w: iw - 150.0, h: 12.0 },
                ((debug.forced_level + 1) as f32 / 54.0).clamp(0.0, 1.0),
                ControlId::DbgForcedLvlSlider,
                track_bg,
                amber,
                border,
            );
            y += 17.0;
            let oc_str = if debug.max_octave_override < 0 {
                "Auto".to_string()
            } else {
                format!("{}", debug.max_octave_override)
            };
            self.push_text(x, y, &format!("Max Octave: {oc_str}"), 1.15, white);
            self.draw_slider(
                Rect { x: x + 150.0, y: y - 1.0, w: iw - 150.0, h: 12.0 },
                ((debug.max_octave_override + 1) as f32 / 17.0).clamp(0.0, 1.0),
                ControlId::DbgOctaveSlider,
                track_bg,
                amber,
                border,
            );
            y += 20.0;

            // Composable Overlays (9 flags)
            self.push_text(x, y, "Overlays:", 1.25, muted);
            y += 15.0;
            for (i, (bit, lbl)) in OVERLAY_LABELS.iter().enumerate() {
                let col = i % 2;
                let row = i / 2;
                let rx = x + (col as f32) * (col_w + 6.0);
                let ry = y + (row as f32) * 19.0;
                let on = (debug.overlay_flags & bit) != 0;
                let short = if lbl.len() > 24 { &lbl[..24] } else { lbl };
                self.draw_button(
                    Rect { x: rx, y: ry, w: col_w, h: 17.0 },
                    short,
                    ControlId::DbgOverlay(*bit),
                    if on { amber } else { btn_bg },
                    if on { dark_txt } else { white },
                    border,
                    btn_hover,
                );
            }
        }

        if self.instances.is_empty() {
            return;
        }
        let uni = UiUniform {
            screen: [self.virtual_w, self.virtual_h, 0.0, 0.0],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uni));
        let count = self.instances.len().min(MAX_INSTANCES);
        queue.write_buffer(
            &self.instance_buf,
            0,
            bytemuck::cast_slice(&self.instances[..count]),
        );

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("DesktopUiOverlayPass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
            multiview_mask: None,
        });
        rpass.set_pipeline(&self.pipeline);
        rpass.set_bind_group(0, &self.bind_group, &[]);
        rpass.set_vertex_buffer(0, self.instance_buf.slice(..));
        rpass.draw(0..6, 0..(count as u32));
    }

    fn push_rect(&mut self, r: Rect, color: [f32; 4]) {
        if self.instances.len() >= MAX_INSTANCES {
            return;
        }
        self.instances.push(UiInstance {
            rect: [r.x, r.y, r.w, r.h],
            uv: [0.0, 0.0, -1.0, 0.0],
            color,
        });
    }

    fn push_panel(&mut self, r: Rect, fill: [f32; 4], border: [f32; 4]) {
        self.push_rect(Rect { x: r.x - 1.0, y: r.y - 1.0, w: r.w + 2.0, h: r.h + 2.0 }, border);
        self.push_rect(r, fill);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_button(
        &mut self,
        r: Rect,
        label: &str,
        id: ControlId,
        bg: [f32; 4],
        fg: [f32; 4],
        border: [f32; 4],
        hover_bg: [f32; 4],
    ) {
        let hovered = r.contains(self.mouse_vx, self.mouse_vy);
        let fill = if hovered && bg != [0.961, 0.620, 0.043, 1.0] {
            hover_bg
        } else {
            bg
        };
        self.push_panel(r, fill, border);
        let scale = if r.h <= 18.0 { 1.1 } else { 1.25 };
        let gw = (GLYPH_W as f32 + 1.0) * scale;
        let tw = label.len() as f32 * gw;
        let tx = r.x + ((r.w - tw) * 0.5).max(4.0);
        let ty = r.y + ((r.h - GLYPH_H as f32 * scale) * 0.5).max(1.0);
        self.push_text(tx, ty, label, scale, fg);
        self.hits.push(HitBox { rect: r, id });
    }

    fn draw_slider(
        &mut self,
        r: Rect,
        frac: f32,
        id: ControlId,
        track_bg: [f32; 4],
        fill_col: [f32; 4],
        border: [f32; 4],
    ) {
        self.push_panel(r, track_bg, border);
        let fw = (r.w * frac.clamp(0.0, 1.0)).max(2.0);
        self.push_rect(Rect { x: r.x, y: r.y, w: fw, h: r.h }, fill_col);
        let kx = (r.x + fw - 3.0).clamp(r.x, r.x + r.w - 6.0);
        self.push_rect(Rect { x: kx, y: r.y - 2.0, w: 6.0, h: r.h + 4.0 }, [1.0, 1.0, 1.0, 1.0]);
        self.hits.push(HitBox { rect: r, id });
    }

    fn push_text(&mut self, mut x: f32, y: f32, text: &str, scale: f32, color: [f32; 4]) {
        let adv = (GLYPH_W as f32 + 1.0) * scale;
        let w = GLYPH_W as f32 * scale;
        let h = GLYPH_H as f32 * scale;
        let inv_w = 1.0 / ATLAS_W as f32;
        let inv_h = 1.0 / ATLAS_H as f32;
        for b in text.bytes() {
            if self.instances.len() >= MAX_INSTANCES {
                break;
            }
            if (32..=126).contains(&b) {
                let idx = (b - 32) as usize;
                let col = idx % ATLAS_COLS;
                let row = idx / ATLAS_COLS;
                let u0 = (col * GLYPH_W) as f32 * inv_w;
                let v0 = (row * GLYPH_H) as f32 * inv_h;
                let u1 = u0 + (GLYPH_W as f32) * inv_w;
                let v1 = v0 + (GLYPH_H as f32) * inv_h;
                if b != b' ' {
                    self.instances.push(UiInstance {
                        rect: [x, y, w, h],
                        uv: [u0, v0, u1, v1],
                        color,
                    });
                }
            }
            x += adv;
        }
    }
}

/// Compact 5x7 ASCII bitmap font (32..=126), 5 columns per glyph (LSB = top row).
fn build_font_atlas() -> Vec<u8> {
    let mut atlas = vec![0u8; (ATLAS_W * ATLAS_H) as usize];
    for ch in 32u8..=126u8 {
        let cols = glyph_5x7(ch);
        let idx = (ch - 32) as usize;
        let gx = (idx % ATLAS_COLS) * GLYPH_W;
        let gy = (idx / ATLAS_COLS) * GLYPH_H;
        for (c, &bits) in cols.iter().enumerate() {
            for r in 0..GLYPH_H {
                if (bits & (1 << r)) != 0 {
                    atlas[(gy + r) * (ATLAS_W as usize) + (gx + c)] = 255;
                }
            }
        }
    }
    atlas
}

fn glyph_5x7(ch: u8) -> [u8; 5] {
    let upper = match ch {
        b'a'..=b'z' => ch - 32,
        other => other,
    };
    match upper {
        b'!' => [0x00, 0x00, 0x5F, 0x00, 0x00],
        b'"' => [0x00, 0x07, 0x00, 0x07, 0x00],
        b'#' => [0x14, 0x7F, 0x14, 0x7F, 0x14],
        b'$' => [0x24, 0x2A, 0x7F, 0x2A, 0x12],
        b'%' => [0x23, 0x13, 0x08, 0x64, 0x62],
        b'&' => [0x36, 0x49, 0x55, 0x22, 0x50],
        b'\'' => [0x00, 0x05, 0x03, 0x00, 0x00],
        b'(' => [0x00, 0x1C, 0x22, 0x41, 0x00],
        b')' => [0x00, 0x41, 0x22, 0x1C, 0x00],
        b'*' => [0x14, 0x08, 0x3E, 0x08, 0x14],
        b'+' => [0x08, 0x08, 0x3E, 0x08, 0x08],
        b',' => [0x00, 0x50, 0x30, 0x00, 0x00],
        b'-' => [0x08, 0x08, 0x08, 0x08, 0x08],
        b'.' => [0x00, 0x60, 0x60, 0x00, 0x00],
        b'/' => [0x20, 0x10, 0x08, 0x04, 0x02],
        b'0' => [0x3E, 0x51, 0x49, 0x45, 0x3E],
        b'1' => [0x00, 0x42, 0x7F, 0x40, 0x00],
        b'2' => [0x42, 0x61, 0x51, 0x49, 0x46],
        b'3' => [0x21, 0x41, 0x45, 0x4B, 0x31],
        b'4' => [0x18, 0x14, 0x12, 0x7F, 0x10],
        b'5' => [0x27, 0x45, 0x45, 0x45, 0x39],
        b'6' => [0x3C, 0x4A, 0x49, 0x49, 0x30],
        b'7' => [0x01, 0x71, 0x09, 0x05, 0x03],
        b'8' => [0x36, 0x49, 0x49, 0x49, 0x36],
        b'9' => [0x06, 0x49, 0x49, 0x29, 0x1E],
        b':' => [0x00, 0x36, 0x36, 0x00, 0x00],
        b';' => [0x00, 0x56, 0x36, 0x00, 0x00],
        b'<' => [0x08, 0x14, 0x22, 0x41, 0x00],
        b'=' => [0x14, 0x14, 0x14, 0x14, 0x14],
        b'>' => [0x00, 0x41, 0x22, 0x14, 0x08],
        b'?' => [0x02, 0x01, 0x51, 0x09, 0x06],
        b'@' => [0x32, 0x49, 0x79, 0x41, 0x3E],
        b'A' => [0x7E, 0x11, 0x11, 0x11, 0x7E],
        b'B' => [0x7F, 0x49, 0x49, 0x49, 0x36],
        b'C' => [0x3E, 0x41, 0x41, 0x41, 0x22],
        b'D' => [0x7F, 0x41, 0x41, 0x22, 0x1C],
        b'E' => [0x7F, 0x49, 0x49, 0x49, 0x41],
        b'F' => [0x7F, 0x09, 0x09, 0x09, 0x01],
        b'G' => [0x3E, 0x41, 0x49, 0x49, 0x7A],
        b'H' => [0x7F, 0x08, 0x08, 0x08, 0x7F],
        b'I' => [0x00, 0x41, 0x7F, 0x41, 0x00],
        b'J' => [0x20, 0x40, 0x41, 0x3F, 0x01],
        b'K' => [0x7F, 0x08, 0x14, 0x22, 0x41],
        b'L' => [0x7F, 0x40, 0x40, 0x40, 0x40],
        b'M' => [0x7F, 0x02, 0x0C, 0x02, 0x7F],
        b'N' => [0x7F, 0x04, 0x08, 0x10, 0x7F],
        b'O' => [0x3E, 0x41, 0x41, 0x41, 0x3E],
        b'P' => [0x7F, 0x09, 0x09, 0x09, 0x06],
        b'Q' => [0x3E, 0x41, 0x51, 0x21, 0x5E],
        b'R' => [0x7F, 0x09, 0x19, 0x29, 0x46],
        b'S' => [0x46, 0x49, 0x49, 0x49, 0x31],
        b'T' => [0x01, 0x01, 0x7F, 0x01, 0x01],
        b'U' => [0x3F, 0x40, 0x40, 0x40, 0x3F],
        b'V' => [0x1F, 0x20, 0x40, 0x20, 0x1F],
        b'W' => [0x3F, 0x40, 0x38, 0x40, 0x3F],
        b'X' => [0x63, 0x14, 0x08, 0x14, 0x63],
        b'Y' => [0x07, 0x08, 0x70, 0x08, 0x07],
        b'Z' => [0x61, 0x51, 0x49, 0x45, 0x43],
        b'[' => [0x00, 0x7F, 0x41, 0x41, 0x00],
        b'\\' => [0x02, 0x04, 0x08, 0x10, 0x20],
        b']' => [0x00, 0x41, 0x41, 0x7F, 0x00],
        b'^' => [0x04, 0x02, 0x01, 0x02, 0x04],
        b'_' => [0x40, 0x40, 0x40, 0x40, 0x40],
        b'`' => [0x00, 0x01, 0x02, 0x04, 0x00],
        b'{' => [0x00, 0x08, 0x36, 0x41, 0x00],
        b'|' => [0x00, 0x00, 0x7F, 0x00, 0x00],
        b'}' => [0x00, 0x41, 0x36, 0x08, 0x00],
        b'~' => [0x10, 0x08, 0x08, 0x10, 0x08],
        _ => [0x00; 5],
    }
}
