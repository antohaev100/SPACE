use serde::{Deserialize, Serialize};

use crate::clipmap::{
    ATLAS_MAX_BRICKS, BRICK_META_TEX_HEIGHT, BRICK_META_TEX_WIDTH, BRICK_OCC_TEX_HEIGHT,
    BRICK_OCC_TEX_WIDTH, CLIPMAP_LEVELS, DEMAND_BUF_U32S, MAX_ACTIVE_LEVELS, MAX_BRICKS_PER_FRAME,
    MAX_DEMAND_PAGES, MAX_SUB_PAGES, PAGE_SLOTS_PER_LEVEL, SLAB_FREE_STACK_WORDS, SUB_PAGE_SLOTS,
    SURFACE_PAYLOAD_WORDS,
};
use crate::solar_system::{
    AU_METERS, BodyKind, DEFAULT_SEED, Quat, SolarSystem, Vec3, planet_surface_spawn, quat_basis,
    quat_from_axis_angle, quat_from_two_vectors, quat_look_at, quat_mul, quat_normalize,
    quat_rotate_vec3, resolve_player_collision, solar_system_spawn, v3_add, v3_cross, v3_dot,
    v3_len, v3_len_sq, v3_norm, v3_scale, v3_sub,
};

pub const MIN_PLAYER_SCALE: f64 = 0.001; // 1 mm ant-scale
pub const MAX_PLAYER_SCALE: f64 = 1.0e12; // ~6.7 AU scale (~60 AU clipmap)
pub const MIN_RESOLUTION_SCALE: f32 = 0.25;
pub const MAX_RESOLUTION_SCALE: f32 = 1.0;
pub const MIN_FOV_DEG: f32 = 30.0;
pub const MAX_FOV_DEG: f32 = 120.0;
pub const DEFAULT_FOV_DEG: f32 = 75.0;
pub const MIN_SPEED_MULTIPLIER: f64 = 0.0625;
pub const MAX_SPEED_MULTIPLIER: f64 = 1.0e13; // Cross 60 AU solar system in fractions of a second
pub const STORAGE_KEY: &str = "solar_sdf_engine_state_v01";
pub const SETTINGS_FILE: &str = "solar_sdf_settings.json";

/// Fixed GPU VRAM footprint allocated regardless of viewport size or resolution scale.
/// Matches the bitmask occupancy + 4x4x4 mip + 2-tier surface payload slab pool + 4-bit SoA directional rails.
pub fn fixed_vram_bytes() -> u64 {
    let u32_bytes = std::mem::size_of::<u32>() as u64;
    let brick_occ = (BRICK_OCC_TEX_WIDTH as u64) * (BRICK_OCC_TEX_HEIGHT as u64) * 16; // Rgba32Uint (60 MiB)
    let brick_meta = (BRICK_META_TEX_WIDTH as u64) * (BRICK_META_TEX_HEIGHT as u64) * 16; // Rgba32Uint (15 MiB)
    let surface_payload = SURFACE_PAYLOAD_WORDS * u32_bytes; // 448 MiB
    let slab_free_stack = SLAB_FREE_STACK_WORDS * u32_bytes; // 1.5 MiB
    let page_grid = (CLIPMAP_LEVELS as u64) * (PAGE_SLOTS_PER_LEVEL as u64) * u32_bytes; // 54 MiB
    let sub_page_pool = (MAX_SUB_PAGES as u64) * (SUB_PAGE_SLOTS as u64) * u32_bytes; // 64 MiB
    let sub_page_aux = 3 * (MAX_SUB_PAGES as u64) * u32_bytes;
    let sub_page_jobs = (MAX_DEMAND_PAGES as u64) * 32;
    let demand_buf = (DEMAND_BUF_U32S as u64) * u32_bytes;
    let free_stack = (ATLAS_MAX_BRICKS as u64) * u32_bytes;
    let bake_frame_tracker = (ATLAS_MAX_BRICKS as u64) * u32_bytes;
    let brick_jobs = (MAX_BRICKS_PER_FRAME as u64) * 32;
    // Direction-major 4-bit SoA rails: 26 dirs x 24 active L1 slots (78 MiB) + 26 dirs x 32K L2 sub-pages (208 MiB)
    let l1_rails = 26 * (MAX_ACTIVE_LEVELS as u64) * ((PAGE_SLOTS_PER_LEVEL as u64) / 8) * u32_bytes;
    let l2_rails = 26 * (MAX_SUB_PAGES as u64) * ((SUB_PAGE_SLOTS as u64) / 8) * u32_bytes;
    let misc_overhead = 2 * 1024 * 1024; // uniforms, bodies, materials, indirect buffers

    brick_occ
        + brick_meta
        + surface_payload
        + slab_free_stack
        + page_grid
        + sub_page_pool
        + sub_page_aux
        + sub_page_jobs
        + demand_buf
        + free_stack
        + bake_frame_tracker
        + brick_jobs
        + l1_rails
        + l2_rails
        + misc_overhead
}

/// Estimated VRAM needed for a given viewport, horizontal FOV (radians), and resolution scale.
pub fn required_vram_bytes(
    viewport_width: u32,
    viewport_height: u32,
    horizontal_fov: f32,
    resolution_scale: f32,
) -> u64 {
    let eff_w = ((viewport_width as f64) * (resolution_scale as f64))
        .floor()
        .max(64.0);
    let eff_h = ((viewport_height as f64) * (resolution_scale as f64))
        .floor()
        .max(64.0);
    let eff_pixels = eff_w * eff_h;

    // Direct framebuffer targets:
    //   Swapchain (2x latency, RGBA8) = 8.0 B/px
    //   HDR target (RGBA16F)          = 8.0 B/px
    //   Bloom A + B (1/2 res RGBA16F) = 4.0 B/px
    //   Depth prepass (1/4 res R32F)  = 0.25 B/px
    let direct_fb_bytes = eff_pixels * 20.25;

    // Working-set & driver overhead scaled by FOV spread relative to DEFAULT_FOV_DEG.
    let ref_tan = (0.5 * (DEFAULT_FOV_DEG.to_radians() as f64)).tan().max(1e-4);
    let fov_factor = (0.5 * (horizontal_fov as f64)).tan().max(1e-4) / ref_tan;
    let working_set_bytes = eff_pixels * 160.0 * fov_factor;

    fixed_vram_bytes() + (direct_fb_bytes + working_set_bytes).ceil() as u64
}

/// Computes the maximum allowed resolution scale for the given VRAM budget, viewport, and FOV.
/// Returns `(max_scale, below_minimum)`. When VRAM cannot satisfy `MIN_RESOLUTION_SCALE`,
/// returns `(MIN_RESOLUTION_SCALE, true)`.
pub fn compute_max_resolution_scale(
    available_vram_bytes: u64,
    viewport_width: u32,
    viewport_height: u32,
    horizontal_fov: f32,
) -> (f32, bool) {
    let min_req = required_vram_bytes(
        viewport_width,
        viewport_height,
        horizontal_fov,
        MIN_RESOLUTION_SCALE,
    );
    if available_vram_bytes < min_req {
        return (MIN_RESOLUTION_SCALE, true);
    }
    if required_vram_bytes(
        viewport_width,
        viewport_height,
        horizontal_fov,
        MAX_RESOLUTION_SCALE,
    ) <= available_vram_bytes
    {
        return (MAX_RESOLUTION_SCALE, false);
    }

    let mut lo = MIN_RESOLUTION_SCALE;
    let mut hi = MAX_RESOLUTION_SCALE;
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if required_vram_bytes(viewport_width, viewport_height, horizontal_fov, mid)
            <= available_vram_bytes
        {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    // Floor to 0.01 increments so the slider max never exceeds the VRAM budget.
    let floored = ((lo * 100.0).floor() / 100.0).clamp(MIN_RESOLUTION_SCALE, MAX_RESOLUTION_SCALE);
    (floored, false)
}

fn default_fov_deg() -> f32 {
    DEFAULT_FOV_DEG
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavFrame {
    Space,
    Planet { kind: BodyKind, index: usize },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PersistedState {
    pub seed: u64,
    pub position: Vec3,
    pub orientation: Quat,
    pub player_scale: f64,
    pub resolution_scale: f32,
    #[serde(default = "default_fov_deg")]
    pub fov_deg: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct InputState {
    pub forward: bool,
    pub backward: bool,
    pub left: bool,
    pub right: bool,
    pub up: bool,   // Space
    pub down: bool, // C
    pub roll_left: bool,
    pub roll_right: bool,
    pub shrink: bool,
    pub grow: bool,
    pub look_dx: f64,
    pub look_dy: f64,
}

impl InputState {
    pub fn clear_keys(&mut self) {
        self.forward = false;
        self.backward = false;
        self.left = false;
        self.right = false;
        self.up = false;
        self.down = false;
        self.roll_left = false;
        self.roll_right = false;
        self.shrink = false;
        self.grow = false;
        self.look_dx = 0.0;
        self.look_dy = 0.0;
    }

    pub fn consume_look(&mut self) -> (f64, f64) {
        let out = (self.look_dx, self.look_dy);
        self.look_dx = 0.0;
        self.look_dy = 0.0;
        out
    }
}

#[derive(Clone, Debug)]
pub struct EngineState {
    pub seed: u64,
    pub position: Vec3,
    pub orientation: Quat,
    pub velocity: Vec3,
    pub player_scale: f64,
    pub resolution_scale: f32,
    pub max_resolution_scale: f32,
    pub fov_deg: f32,
    pub horizontal_fov: f32,
    pub speed_multiplier: f64,
    pub hold_duration: f64,
    pub noclip: bool,
    pub nav_frame: NavFrame,
    pub planet_aligned: bool,
    pub last_horiz_fwd: Vec3,
    pub surface_distance: f64,
    pub collided_last_frame: bool,
    pub last_collision_normal: Vec3,
    pub dirty_save: bool,
    pub time_since_save: f64,
}

fn body_pos_radius_max_h(system: &SolarSystem, kind: BodyKind, index: usize) -> Option<(Vec3, f64, f64)> {
    match kind {
        BodyKind::Planet => system
            .planets
            .get(index)
            .map(|p| (p.position, p.radius, p.max_terrain_height)),
        BodyKind::Moon => system
            .moons
            .get(index)
            .map(|m| (m.position, m.radius, m.max_terrain_height)),
        BodyKind::Star => None,
    }
}

/// Determines whether the camera is within a planet/moon's orientation-gravity frame or in free Space.
/// Uses hysteresis (enter at 22% radius, exit at 28% radius) to prevent oscillation at the orbital boundary.
pub fn detect_nav_frame(position: Vec3, system: &SolarSystem, prev: NavFrame) -> NavFrame {
    // Check hysteresis for currently attached body first
    if let NavFrame::Planet { kind, index } = prev {
        if let Some((bpos, brad, max_h)) = body_pos_radius_max_h(system, kind, index) {
            let alt = v3_len(v3_sub(position, bpos)) - brad;
            let exit_alt = (brad * 0.28).max(max_h * 8.0);
            if alt <= exit_alt {
                return prev;
            }
        }
    }

    let mut best_ratio = f64::INFINITY;
    let mut best = NavFrame::Space;

    for (i, p) in system.planets.iter().enumerate() {
        let alt = v3_len(v3_sub(position, p.position)) - p.radius;
        let enter_alt = (p.radius * 0.22).max(p.max_terrain_height * 6.0);
        if alt <= enter_alt {
            let ratio = alt / p.radius.max(1.0);
            if ratio < best_ratio {
                best_ratio = ratio;
                best = NavFrame::Planet {
                    kind: BodyKind::Planet,
                    index: i,
                };
            }
        }
    }
    for (i, m) in system.moons.iter().enumerate() {
        let alt = v3_len(v3_sub(position, m.position)) - m.radius;
        let enter_alt = (m.radius * 0.22).max(m.max_terrain_height * 6.0);
        if alt <= enter_alt {
            let ratio = alt / m.radius.max(1.0);
            if ratio < best_ratio {
                best_ratio = ratio;
                best = NavFrame::Planet {
                    kind: BodyKind::Moon,
                    index: i,
                };
            }
        }
    }

    best
}

impl EngineState {
    pub fn from_system_surface(system: &SolarSystem) -> Self {
        let spawn = planet_surface_spawn(system);
        let nav_frame = detect_nav_frame(spawn.position, system, NavFrame::Space);
        let basis = quat_basis(spawn.orientation);
        Self {
            seed: system.seed,
            position: spawn.position,
            orientation: spawn.orientation,
            velocity: [0.0, 0.0, 0.0],
            player_scale: spawn.player_scale,
            resolution_scale: 0.5,
            max_resolution_scale: MAX_RESOLUTION_SCALE,
            fov_deg: DEFAULT_FOV_DEG,
            horizontal_fov: DEFAULT_FOV_DEG.to_radians(),
            speed_multiplier: 1.0,
            hold_duration: 0.0,
            noclip: false,
            nav_frame,
            planet_aligned: matches!(nav_frame, NavFrame::Planet { .. }),
            last_horiz_fwd: basis.forward,
            surface_distance: 32.0,
            collided_last_frame: false,
            last_collision_normal: [0.0, 1.0, 0.0],
            dirty_save: false,
            time_since_save: 0.0,
        }
    }

    pub fn from_persisted(saved: PersistedState, system: &SolarSystem) -> Self {
        let fov_deg = saved.fov_deg.clamp(MIN_FOV_DEG, MAX_FOV_DEG);
        let orientation = quat_normalize(saved.orientation);
        let nav_frame = detect_nav_frame(saved.position, system, NavFrame::Space);
        let basis = quat_basis(orientation);
        Self {
            seed: saved.seed,
            position: saved.position,
            orientation,
            velocity: [0.0, 0.0, 0.0],
            player_scale: saved.player_scale.clamp(MIN_PLAYER_SCALE, MAX_PLAYER_SCALE),
            resolution_scale: saved
                .resolution_scale
                .clamp(MIN_RESOLUTION_SCALE, MAX_RESOLUTION_SCALE),
            max_resolution_scale: MAX_RESOLUTION_SCALE,
            fov_deg,
            horizontal_fov: fov_deg.to_radians(),
            speed_multiplier: 1.0,
            hold_duration: 0.0,
            noclip: false,
            nav_frame,
            planet_aligned: matches!(nav_frame, NavFrame::Planet { .. }),
            last_horiz_fwd: basis.forward,
            surface_distance: 0.0,
            collided_last_frame: false,
            last_collision_normal: [0.0, 1.0, 0.0],
            dirty_save: false,
            time_since_save: 0.0,
        }
    }

    pub fn to_persisted(&self) -> PersistedState {
        PersistedState {
            seed: self.seed,
            position: self.position,
            orientation: self.orientation,
            player_scale: self.player_scale,
            resolution_scale: self.resolution_scale,
            fov_deg: self.fov_deg,
        }
    }

    pub fn jump_to_planet_surface(&mut self, system: &SolarSystem) {
        let spawn = planet_surface_spawn(system);
        self.position = spawn.position;
        self.orientation = spawn.orientation;
        self.velocity = [0.0, 0.0, 0.0];
        self.player_scale = spawn.player_scale;
        self.speed_multiplier = 1.0;
        self.hold_duration = 0.0;
        self.nav_frame = detect_nav_frame(spawn.position, system, NavFrame::Space);
        self.planet_aligned = true;
        self.last_horiz_fwd = quat_basis(spawn.orientation).forward;
        self.dirty_save = true;
    }

    pub fn jump_to_solar_system(&mut self, system: &SolarSystem) {
        let spawn = solar_system_spawn(system);
        self.position = spawn.position;
        self.orientation = spawn.orientation;
        self.velocity = [0.0, 0.0, 0.0];
        self.player_scale = spawn.player_scale;
        self.speed_multiplier = 1.0;
        self.hold_duration = 0.0;
        self.nav_frame = NavFrame::Space;
        self.planet_aligned = false;
        self.dirty_save = true;
    }

    /// Doubles flight speed multiplier on each Shift press up to MAX_SPEED_MULTIPLIER (1e13x).
    pub fn double_speed(&mut self) {
        self.speed_multiplier =
            (self.speed_multiplier * 2.0).clamp(MIN_SPEED_MULTIPLIER, MAX_SPEED_MULTIPLIER);
    }

    /// Halves flight speed multiplier on each Ctrl press down to MIN_SPEED_MULTIPLIER.
    pub fn halve_speed(&mut self) {
        self.speed_multiplier =
            (self.speed_multiplier * 0.5).clamp(MIN_SPEED_MULTIPLIER, MAX_SPEED_MULTIPLIER);
    }

    /// Returns `(body_name, surface_distance_m)` for the closest celestial body in the system.
    pub fn closest_body_distance(&self, system: &SolarSystem) -> (&'static str, f64) {
        let mut best_name = "Space";
        let mut best_dist = f64::INFINITY;
        for s in &system.stars {
            let d = (v3_len(v3_sub(self.position, s.position)) - s.radius).max(0.0);
            if d < best_dist {
                best_dist = d;
                best_name = s.name;
            }
        }
        for p in &system.planets {
            let d = (v3_len(v3_sub(self.position, p.position)) - p.radius).max(0.0);
            if d < best_dist {
                best_dist = d;
                best_name = p.name;
            }
        }
        for m in &system.moons {
            let d = (v3_len(v3_sub(self.position, m.position)) - m.radius).max(0.0);
            if d < best_dist {
                best_dist = d;
                best_name = m.name;
            }
        }
        (best_name, best_dist)
    }

    pub fn adjust_speed_multiplier(&mut self, wheel_delta_y: f64) {
        let factor = if wheel_delta_y < 0.0 { 1.25 } else { 0.8 };
        self.speed_multiplier =
            (self.speed_multiplier * factor).clamp(MIN_SPEED_MULTIPLIER, MAX_SPEED_MULTIPLIER);
    }

    pub fn set_resolution_scale(&mut self, scale: f32) {
        let cap = self.max_resolution_scale.clamp(MIN_RESOLUTION_SCALE, MAX_RESOLUTION_SCALE);
        self.resolution_scale = scale.clamp(MIN_RESOLUTION_SCALE, cap);
        self.dirty_save = true;
    }

    pub fn update_max_resolution_scale(
        &mut self,
        available_vram_bytes: u64,
        viewport_width: u32,
        viewport_height: u32,
    ) -> (f32, bool) {
        let (max_scale, below_min) = compute_max_resolution_scale(
            available_vram_bytes,
            viewport_width,
            viewport_height,
            self.horizontal_fov,
        );
        self.max_resolution_scale = max_scale;
        if self.resolution_scale > max_scale {
            self.resolution_scale = max_scale;
            self.dirty_save = true;
        }
        (max_scale, below_min)
    }

    pub fn set_fov_deg(&mut self, deg: f32) {
        self.fov_deg = deg.clamp(MIN_FOV_DEG, MAX_FOV_DEG);
        self.horizontal_fov = self.fov_deg.to_radians();
        self.dirty_save = true;
    }

    pub fn nav_mode_label(&self, system: &SolarSystem) -> String {
        match self.nav_frame {
            NavFrame::Space => "Space (6-DOF)".to_string(),
            NavFrame::Planet { kind, index } => {
                let name = match kind {
                    BodyKind::Planet => system.planets.get(index).map(|p| p.name).unwrap_or("Planet"),
                    BodyKind::Moon => system.moons.get(index).map(|m| m.name).unwrap_or("Moon"),
                    BodyKind::Star => "Star",
                };
                format!("Planet ({name})")
            }
        }
    }

    pub fn step(&mut self, input: &mut InputState, dt: f64, system: &SolarSystem) {
        let dt = dt.clamp(0.0, 0.05);

        // 1. Shrink / Grow continuous scale adjustment
        let scale_dir = (if input.grow { 1.0 } else { 0.0 }) - (if input.shrink { 1.0 } else { 0.0 });
        if scale_dir != 0.0 {
            let growth = 4.6_f64.powf(scale_dir * dt);
            self.player_scale = (self.player_scale * growth).clamp(MIN_PLAYER_SCALE, MAX_PLAYER_SCALE);
            self.dirty_save = true;
        }

        // 2. Detect Planet Orientation Frame vs. Free Space Frame
        let prev_frame = self.nav_frame;
        self.nav_frame = detect_nav_frame(self.position, system, prev_frame);
        if self.nav_frame != prev_frame {
            self.planet_aligned = false;
        }

        let (look_dx, look_dy) = input.consume_look();
        let fwd_in = (if input.forward { 1.0 } else { 0.0 }) - (if input.backward { 1.0 } else { 0.0 });
        let strafe_in = (if input.right { 1.0 } else { 0.0 }) - (if input.left { 1.0 } else { 0.0 });
        let vert_in = (if input.up { 1.0 } else { 0.0 }) - (if input.down { 1.0 } else { 0.0 });

        let candidate_pos = match self.nav_frame {
            NavFrame::Planet { kind, index } => {
                let (body_pos, _body_rad, _max_h) =
                    body_pos_radius_max_h(system, kind, index).unwrap();
                let rel_before = v3_sub(self.position, body_pos);
                let prev_r = v3_len(rel_before).max(1.0);
                let radial_up = v3_scale(rel_before, 1.0 / prev_r);

                // Smoothly level roll into planet's radial_up when first entering planet gravity from space
                let basis0 = quat_basis(self.orientation);
                let mut cur_fwd = basis0.forward;
                let mut horiz_fwd = v3_sub(cur_fwd, v3_scale(radial_up, v3_dot(cur_fwd, radial_up)));
                if v3_len_sq(horiz_fwd) > 1e-8 {
                    horiz_fwd = v3_norm(horiz_fwd);
                    self.last_horiz_fwd = horiz_fwd;
                } else {
                    // Fallback when looking nearly straight up/down
                    let fallback = v3_sub(
                        self.last_horiz_fwd,
                        v3_scale(radial_up, v3_dot(self.last_horiz_fwd, radial_up)),
                    );
                    horiz_fwd = if v3_len_sq(fallback) > 1e-8 {
                        v3_norm(fallback)
                    } else {
                        let ref_v = if radial_up[1].abs() > 0.9 {
                            [1.0, 0.0, 0.0]
                        } else {
                            [0.0, 1.0, 0.0]
                        };
                        v3_norm(v3_cross(ref_v, radial_up))
                    };
                }

                // Yaw around planet radial_up (Q/E roll intentionally disabled on planets)
                if look_dx.abs() > 1e-6 {
                    let q_yaw = quat_from_axis_angle(radial_up, -look_dx);
                    horiz_fwd = v3_norm(quat_rotate_vec3(q_yaw, horiz_fwd));
                    cur_fwd = v3_norm(quat_rotate_vec3(q_yaw, cur_fwd));
                    self.last_horiz_fwd = horiz_fwd;
                    self.dirty_save = true;
                }

                // Pitch clamped strictly to [-89°, +89°] relative to planet horizon (cannot flip upside down!)
                let max_pitch = 89.0_f64.to_radians();
                let cur_pitch = v3_dot(cur_fwd, radial_up).clamp(-1.0, 1.0).asin();
                let next_pitch = (cur_pitch - look_dy).clamp(-max_pitch, max_pitch);
                if look_dy.abs() > 1e-6 {
                    self.dirty_save = true;
                }
                let target_fwd = v3_norm(v3_add(
                    v3_scale(horiz_fwd, next_pitch.cos()),
                    v3_scale(radial_up, next_pitch.sin()),
                ));

                // Smoothly align up-vector on entry from space, then hard-lock to radial_up
                let eff_up = if self.planet_aligned {
                    radial_up
                } else {
                    let dot_u = v3_dot(basis0.up, radial_up);
                    if dot_u > 0.999 {
                        self.planet_aligned = true;
                        radial_up
                    } else {
                        let blend = 1.0 - (-10.0 * dt).exp();
                        let blended = v3_add(
                            v3_scale(basis0.up, 1.0 - blend),
                            v3_scale(radial_up, blend),
                        );
                        if v3_len_sq(blended) > 1e-6 {
                            v3_norm(blended)
                        } else {
                            radial_up
                        }
                    }
                };
                self.orientation = quat_look_at(target_fwd, eff_up);

                // Planet-relative movement: WASD strictly tangent to planet, Space = +radial_up, Ctrl = -radial_up
                let horiz_right = v3_norm(v3_cross(horiz_fwd, radial_up));
                let mut wish_horiz = [0.0, 0.0, 0.0];
                if fwd_in != 0.0 {
                    wish_horiz = v3_add(wish_horiz, v3_scale(horiz_fwd, fwd_in));
                }
                if strafe_in != 0.0 {
                    wish_horiz = v3_add(wish_horiz, v3_scale(horiz_right, strafe_in));
                }
                let wish_vert = v3_scale(radial_up, vert_in);
                let wish = v3_add(wish_horiz, wish_vert);

                self.update_velocity(wish, dt);

                // Decompose displacement into planet-tangent & planet-radial
                let disp = v3_scale(self.velocity, dt);
                let disp_rad = v3_dot(disp, radial_up);
                let disp_tan = v3_sub(disp, v3_scale(radial_up, disp_rad));
                let tan_len = v3_len(disp_tan);

                if tan_len > prev_r * 0.25 {
                    // Superluminal escape speed: move straight Euclidean so high-speed exit works effortlessly
                    v3_add(self.position, disp)
                } else {
                    // Great-circle spherical arc integration: preserves exact planet height when Space/Ctrl aren't pressed!
                    let arc_dir = v3_norm(v3_add(rel_before, disp_tan));
                    let new_r = (prev_r + disp_rad).max(1.0);
                    let next_pos = v3_add(body_pos, v3_scale(arc_dir, new_r));

                    // Rotate camera orientation & velocity with planet curvature so horizon stays level
                    let q_curve = quat_from_two_vectors(radial_up, arc_dir);
                    self.orientation = quat_mul(q_curve, self.orientation);
                    self.velocity = quat_rotate_vec3(q_curve, self.velocity);
                    self.last_horiz_fwd = v3_norm(quat_rotate_vec3(q_curve, self.last_horiz_fwd));
                    next_pos
                }
            }
            NavFrame::Space => {
                // Free 6-DOF space orientation: local yaw, pitch, and Q/E roll
                if look_dx.abs() > 1e-6 {
                    let basis = quat_basis(self.orientation);
                    let q_yaw = quat_from_axis_angle(basis.up, -look_dx);
                    self.orientation = quat_mul(q_yaw, self.orientation);
                    self.dirty_save = true;
                }
                if look_dy.abs() > 1e-6 {
                    let basis = quat_basis(self.orientation);
                    let q_pitch = quat_from_axis_angle(basis.right, -look_dy);
                    self.orientation = quat_mul(q_pitch, self.orientation);
                    self.dirty_save = true;
                }
                let roll_dir = (if input.roll_right { 1.0 } else { 0.0 })
                    - (if input.roll_left { 1.0 } else { 0.0 });
                if roll_dir != 0.0 {
                    let basis = quat_basis(self.orientation);
                    let q_roll = quat_from_axis_angle(basis.forward, roll_dir * 1.45 * dt);
                    self.orientation = quat_mul(q_roll, self.orientation);
                    self.dirty_save = true;
                }

                let basis = quat_basis(self.orientation);
                let mut wish = [0.0, 0.0, 0.0];
                if fwd_in != 0.0 {
                    wish = v3_add(wish, v3_scale(basis.forward, fwd_in));
                }
                if strafe_in != 0.0 {
                    wish = v3_add(wish, v3_scale(basis.right, strafe_in));
                }
                if vert_in != 0.0 {
                    wish = v3_add(wish, v3_scale(basis.up, vert_in));
                }
                self.update_velocity(wish, dt);
                v3_add(self.position, v3_scale(self.velocity, dt))
            }
        };

        // 4. CPU f64 SDF collision pushout (Spec §6.2)
        let col = resolve_player_collision(
            candidate_pos,
            self.velocity,
            self.player_scale,
            system,
            self.noclip,
        );
        self.position = col.position;
        self.velocity = col.velocity;
        self.surface_distance = col.surface_distance;
        self.collided_last_frame = col.collided;
        if col.collided {
            self.last_collision_normal = col.normal;
        }
        self.time_since_save += dt;
    }

    fn update_velocity(&mut self, wish: Vec3, dt: f64) {
        let wish_len = v3_len(wish);
        if wish_len > 1e-4 {
            let wish_dir = v3_scale(wish, 1.0 / wish_len);
            self.hold_duration = (self.hold_duration + dt).min(8.0);
            // Smooth exponential ramp on top of Shift-doubled speed_multiplier (up to massive interplanetary speeds)
            let exp_boost = (self.hold_duration * 0.75).exp().min(64.0);
            let target_speed = 5.0 * self.player_scale * self.speed_multiplier * exp_boost;
            let target_vel = v3_scale(wish_dir, target_speed);
            let blend = 1.0 - (-8.0 * dt).exp();
            self.velocity = [
                self.velocity[0] + (target_vel[0] - self.velocity[0]) * blend,
                self.velocity[1] + (target_vel[1] - self.velocity[1]) * blend,
                self.velocity[2] + (target_vel[2] - self.velocity[2]) * blend,
            ];
            self.dirty_save = true;
        } else {
            self.hold_duration = (self.hold_duration - dt * 3.5).max(0.0);
            let drag = (-9.0 * dt).exp();
            self.velocity = v3_scale(self.velocity, drag);
            if v3_len(self.velocity) < self.player_scale * 0.001 {
                self.velocity = [0.0, 0.0, 0.0];
            }
        }
    }

    fn parse_persisted(raw: &str) -> Option<PersistedState> {
        let parsed: PersistedState = serde_json::from_str(raw).ok()?;
        if !parsed.player_scale.is_finite()
            || !parsed.resolution_scale.is_finite()
            || !parsed.fov_deg.is_finite()
            || parsed.position.iter().any(|v| !v.is_finite())
            || parsed.orientation.iter().any(|v| !v.is_finite())
        {
            return None;
        }
        Some(parsed)
    }

    #[cfg(target_arch = "wasm32")]
    pub fn load_from_storage() -> Option<PersistedState> {
        let window = web_sys::window()?;
        let storage = window.local_storage().ok()??;
        let raw = storage.get_item(STORAGE_KEY).ok()??;
        Self::parse_persisted(&raw)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_from_storage() -> Option<PersistedState> {
        let raw = std::fs::read_to_string(SETTINGS_FILE).ok()?;
        Self::parse_persisted(&raw)
    }

    #[cfg(target_arch = "wasm32")]
    pub fn save_to_storage(&mut self) -> bool {
        let Some(window) = web_sys::window() else {
            return false;
        };
        let Ok(Some(storage)) = window.local_storage() else {
            return false;
        };
        let payload = self.to_persisted();
        if let Ok(json) = serde_json::to_string(&payload) {
            if storage.set_item(STORAGE_KEY, &json).is_ok() {
                self.dirty_save = false;
                self.time_since_save = 0.0;
                return true;
            }
        }
        false
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn save_to_storage(&mut self) -> bool {
        let payload = self.to_persisted();
        if let Ok(json) = serde_json::to_string_pretty(&payload) {
            if std::fs::write(SETTINGS_FILE, json).is_ok() {
                self.dirty_save = false;
                self.time_since_save = 0.0;
                return true;
            }
        }
        false
    }
}

pub fn format_scale(meters: f64) -> String {
    let abs = meters.abs();
    if abs < 1e-9 {
        "0.00 m".to_string()
    } else if abs < 0.01 {
        format!("{:.2} mm", meters * 1000.0)
    } else if abs < 1.0 {
        format!("{:.1} mm", meters * 1000.0)
    } else if abs < 1_000.0 {
        format!("{:.2} m", meters)
    } else if abs < 1_000_000.0 {
        format!("{:.2} km", meters / 1_000.0)
    } else if abs < 0.05 * AU_METERS {
        format!("{:.1} Mm", meters / 1_000_000.0)
    } else {
        format!("{:.3} AU", meters / AU_METERS)
    }
}

pub fn format_speed_mult(mult: f64) -> String {
    if mult < 1_000.0 {
        format!("{mult:.0}x")
    } else if mult < 1_000_000.0 {
        format!("{:.1}Kx", mult / 1_000.0)
    } else if mult < 1.0e9 {
        format!("{:.1}Mx", mult / 1_000_000.0)
    } else {
        format!("{mult:.1e}x")
    }
}

pub fn default_or_saved_state() -> (SolarSystem, EngineState) {
    if let Some(saved) = EngineState::load_from_storage() {
        let system = SolarSystem::generate(saved.seed);
        let state = EngineState::from_persisted(saved, &system);
        (system, state)
    } else {
        let system = SolarSystem::generate(DEFAULT_SEED);
        let state = EngineState::from_system_surface(&system);
        (system, state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persisted_state_roundtrip() {
        let sys = SolarSystem::generate(DEFAULT_SEED);
        let st = EngineState::from_system_surface(&sys);
        let json = serde_json::to_string(&st.to_persisted()).unwrap();
        let decoded: PersistedState = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.seed, DEFAULT_SEED);
        for i in 0..3 {
            assert!((decoded.position[i] - st.position[i]).abs() < 1e-4);
        }
        assert_eq!(decoded.player_scale, st.player_scale);
        assert_eq!(decoded.fov_deg, DEFAULT_FOV_DEG);
    }

    #[test]
    fn scale_formatting_ranges() {
        assert!(format_scale(0.001).ends_with("mm"));
        assert!(format_scale(2.0).ends_with("m"));
        assert!(format_scale(5_500.0).ends_with("km"));
        assert!(format_scale(AU_METERS).ends_with("AU"));
    }

    #[test]
    fn planet_forward_flight_preserves_exact_height_and_no_roll() {
        let sys = SolarSystem::generate(DEFAULT_SEED);
        let mut st = EngineState::from_system_surface(&sys);
        st.noclip = true;
        assert!(matches!(st.nav_frame, NavFrame::Planet { .. }));
        let planet = &sys.planets[1];
        let r0 = v3_len(v3_sub(st.position, planet.position));

        // Fly forward at high speed while holding Q (roll must be ignored on planet!)
        for _ in 0..10 {
            st.double_speed();
        }
        let mut inp = InputState {
            forward: true,
            roll_left: true,
            ..Default::default()
        };
        for _ in 0..30 {
            st.step(&mut inp, 0.05, &sys);
        }
        let r1 = v3_len(v3_sub(st.position, planet.position));
        assert!(
            (r1 - r0).abs() < 1e-3,
            "Expected constant planet height, drifted by {} m",
            r1 - r0
        );
        let radial_up = v3_norm(v3_sub(st.position, planet.position));
        let basis = quat_basis(st.orientation);
        // Up vector stays aligned with planet hemisphere (never rolled upside down)
        assert!(v3_dot(basis.up, radial_up) > 0.0);
    }

    #[test]
    fn planet_pitch_clamps_and_never_flips_upside_down() {
        let sys = SolarSystem::generate(DEFAULT_SEED);
        let mut st = EngineState::from_system_surface(&sys);
        st.noclip = true;
        let planet = &sys.planets[1];

        // Huge downward look input
        let mut inp = InputState {
            look_dy: 10.0,
            ..Default::default()
        };
        st.step(&mut inp, 0.016, &sys);
        let radial_up = v3_norm(v3_sub(st.position, planet.position));
        let basis = quat_basis(st.orientation);
        assert!(
            v3_dot(basis.up, radial_up) > 0.0,
            "Camera flipped upside down looking down!"
        );

        // Huge upward look input
        let mut inp_up = InputState {
            look_dy: -10.0,
            ..Default::default()
        };
        st.step(&mut inp_up, 0.016, &sys);
        let basis2 = quat_basis(st.orientation);
        assert!(
            v3_dot(basis2.up, radial_up) > 0.0,
            "Camera flipped upside down looking up!"
        );
    }

    #[test]
    fn shift_doubles_speed_up_to_massive_cap_and_space_transitions() {
        let sys = SolarSystem::generate(DEFAULT_SEED);
        let mut st = EngineState::from_system_surface(&sys);
        st.noclip = true;
        assert_eq!(st.speed_multiplier, 1.0);
        st.double_speed();
        assert_eq!(st.speed_multiplier, 2.0);
        st.double_speed();
        assert_eq!(st.speed_multiplier, 4.0);
        st.halve_speed();
        assert_eq!(st.speed_multiplier, 2.0);
        st.halve_speed();
        assert_eq!(st.speed_multiplier, 1.0);
        for _ in 0..50 {
            st.double_speed();
        }
        assert_eq!(st.speed_multiplier, MAX_SPEED_MULTIPLIER);

        // Fly far above planet -> transitions to free Space 6-DOF mode
        st.jump_to_solar_system(&sys);
        assert_eq!(st.nav_frame, NavFrame::Space);
    }

    #[test]
    fn vram_resolution_scale_limits_and_clamping() {
        let fov = DEFAULT_FOV_DEG.to_radians();
        let min_req = required_vram_bytes(1920, 1080, fov, MIN_RESOLUTION_SCALE);

        // Below 0.25x requirement -> returns MIN_RESOLUTION_SCALE and flags below_min = true
        let (s_low, below) = compute_max_resolution_scale(min_req.saturating_sub(1), 1920, 1080, fov);
        assert!(below);
        assert_eq!(s_low, MIN_RESOLUTION_SCALE);

        // Generous VRAM -> full 1.0x allowed
        let (s_high, below_high) =
            compute_max_resolution_scale(fixed_vram_bytes() + 4 * 1024 * 1024 * 1024, 1920, 1080, fov);
        assert!(!below_high);
        assert_eq!(s_high, MAX_RESOLUTION_SCALE);

        // Constrained VRAM: larger viewport and wider FOV reduce max scale
        let mid_vram = fixed_vram_bytes() + 300 * 1024 * 1024;
        let (s_720, _) = compute_max_resolution_scale(mid_vram, 1280, 720, fov);
        let (s_1080, _) = compute_max_resolution_scale(mid_vram, 1920, 1080, fov);
        let (s_4k, _) = compute_max_resolution_scale(mid_vram, 3840, 2160, fov);
        assert!(s_720 >= s_1080 && s_1080 > s_4k);

        let (s_narrow, _) = compute_max_resolution_scale(mid_vram, 1920, 1080, 45.0_f32.to_radians());
        let (s_wide, _) = compute_max_resolution_scale(mid_vram, 1920, 1080, 120.0_f32.to_radians());
        assert!(s_narrow > s_wide);

        // EngineState cannot set resolution scale above max_resolution_scale
        let sys = SolarSystem::generate(DEFAULT_SEED);
        let mut st = EngineState::from_system_surface(&sys);
        let (cap, _) = st.update_max_resolution_scale(mid_vram, 3840, 2160);
        assert!(cap < MAX_RESOLUTION_SCALE);
        st.set_resolution_scale(1.0);
        assert_eq!(st.resolution_scale, cap);
    }
}
