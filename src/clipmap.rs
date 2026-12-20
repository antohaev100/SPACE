#[cfg(feature = "debug_vis")]
use crate::profiler::{ClipmapTimings, now_ms};
use crate::solar_system::{SolarSystem, Vec3, evaluate_solar_system_sdf, v3_len, v3_sub};

pub const CLIPMAP_LEVELS: usize = 54; // L = 0 (1 mm) to L = 53 (~60 AU)
pub const BRICK_RES: u32 = 8; // 8 x 8 x 8 distance samples per brick
pub const GRID_DIM: usize = 32; // 32 x 32 x 32 brick slots per level
pub const GRID_SLOTS_PER_LEVEL: usize = GRID_DIM * GRID_DIM * GRID_DIM; // 32,768

// 3D Brick Atlas: 256 x 256 x 1024 rgba8snorm texels = 32 x 32 x 128 = 131,072 bricks (256 MB VRAM)
pub const ATLAS_BRICKS_PER_AXIS: u32 = 32;
pub const ATLAS_BRICKS_Z: u32 = 128;
pub const ATLAS_TEXEL_DIM: u32 = ATLAS_BRICKS_PER_AXIS * BRICK_RES; // 256 (X and Y)
pub const ATLAS_TEXEL_DIM_Z: u32 = ATLAS_BRICKS_Z * BRICK_RES; // 1024 (Z)
pub const ATLAS_MAX_BRICKS: u32 =
    ATLAS_BRICKS_PER_AXIS * ATLAS_BRICKS_PER_AXIS * ATLAS_BRICKS_Z; // 131,072

// GPU pointer encoding (0 = UNINIT so clear_buffer resets the 54-level buffer instantly)
pub const GPU_CELL_UNINIT: u32 = 0;
pub const GPU_CELL_EMPTY: u32 = 1;
pub const GPU_CELL_SOLID: u32 = 2;
pub const GPU_CELL_BRICK_OFFSET: u32 = 3;

pub const MAX_ACTIVE_LEVELS: usize = 16;
pub const MAX_BRICKS_PER_FRAME: usize = 4096;

/// Voxel spacing s(L) = 0.001 * 2^L meters (Spec §2.2).
#[inline]
pub fn voxel_spacing_at_level(level: usize) -> f64 {
    0.001 * 2.0_f64.powi(level as i32)
}

/// World-space width of one 8x8x8 brick at level L.
#[inline]
pub fn brick_size_at_level(level: usize) -> f64 {
    (BRICK_RES as f64) * voxel_spacing_at_level(level)
}

/// Normalization half-range for bricks: ± half_brick_diagonal (Spec §4).
#[inline]
pub fn half_brick_diagonal_at_level(level: usize) -> f64 {
    0.5 * 3.0_f64.sqrt() * brick_size_at_level(level)
}

/// Exact center-pixel angular width in radians, coupled to FOV (POV), screen size, and resolution_scale (Spec §2.4).
#[inline]
pub fn compute_pixel_angle(horizontal_fov: f32, viewport_width: u32, resolution_scale: f32) -> f64 {
    let eff_w = ((viewport_width as f64) * (resolution_scale as f64))
        .floor()
        .max(64.0);
    (2.0 * ((horizontal_fov as f64) * 0.5).tan()) / eff_w
}

/// Positive modulo for toroidal 32^3 clipmap indexing.
#[inline]
pub fn toroidal_mod(coord: i64) -> usize {
    coord.rem_euclid(GRID_DIM as i64) as usize
}

#[inline]
pub fn brick_index_to_atlas_origin(brick_index: u32) -> [u32; 3] {
    let bx = brick_index & (ATLAS_BRICKS_PER_AXIS - 1);
    let by = (brick_index >> 5) & (ATLAS_BRICKS_PER_AXIS - 1);
    let bz = brick_index >> 10;
    [bx * BRICK_RES, by * BRICK_RES, bz * BRICK_RES]
}

#[derive(Clone, Copy, Debug)]
pub struct ReclaimTask {
    pub level: u32,
    pub full_clear: bool,
    pub x_mask: u32,
    pub y_mask: u32,
    pub z_mask: u32,
}

#[derive(Clone, Debug)]
pub struct LevelState {
    pub level: usize,
    pub voxel_spacing: f64,
    pub brick_size: f64,
    pub origin_brick: [i64; 3],
    pub initialized: bool,
    pub active_this_frame: bool,
}

impl LevelState {
    fn new(level: usize) -> Self {
        Self {
            level,
            voxel_spacing: voxel_spacing_at_level(level),
            brick_size: brick_size_at_level(level),
            origin_brick: [0, 0, 0],
            initialized: false,
            active_this_frame: false,
        }
    }
}

pub struct ClipmapUpdateOutput {
    pub active_levels: Vec<u32>,
    pub reclaim_tasks: Vec<ReclaimTask>,
    pub dirty_levels_mask: u64,
    pub clear_all_pointers: bool,
    pub freeze_gpu: bool,
}

impl ClipmapUpdateOutput {
    pub fn frozen() -> Self {
        Self {
            active_levels: Vec::new(),
            reclaim_tasks: Vec::new(),
            dirty_levels_mask: 0,
            clear_all_pointers: false,
            freeze_gpu: true,
        }
    }
}

/// Manages 54 clipmap toroidal origins and occupancy bitmask on the CPU while delegating
/// cell classification, brick allocation, reclamation, and baking 100% to GPU compute shaders.
pub struct ClipmapManager {
    pub levels: Vec<LevelState>,
    pub occupancy_mask: u64,
    pub pixel_angle: f64,
    pub gpu_used_bricks: u32,
    pub bricks_baked_last_frame: usize,
    pub bricks_freed_last_frame: usize,
    last_total_baked: u32,
    last_total_freed: u32,
    #[cfg(feature = "debug_vis")]
    pub last_timings: ClipmapTimings,
    pending_full_clear: bool,
}

impl ClipmapManager {
    pub fn new() -> Self {
        let mut levels = Vec::with_capacity(CLIPMAP_LEVELS);
        for l in 0..CLIPMAP_LEVELS {
            levels.push(LevelState::new(l));
        }

        Self {
            levels,
            occupancy_mask: 0,
            pixel_angle: 0.001,
            gpu_used_bricks: 0,
            bricks_baked_last_frame: 0,
            bricks_freed_last_frame: 0,
            last_total_baked: 0,
            last_total_freed: 0,
            #[cfg(feature = "debug_vis")]
            last_timings: ClipmapTimings::default(),
            pending_full_clear: true,
        }
    }

    #[inline]
    pub fn used_bricks(&self) -> u32 {
        self.gpu_used_bricks.min(ATLAS_MAX_BRICKS)
    }

    #[inline]
    pub fn utilization_pct(&self) -> f32 {
        (self.used_bricks() as f32 / ATLAS_MAX_BRICKS as f32) * 100.0
    }

    /// Applies non-blocking GPU allocator telemetry readback `[free_top, job_count, total_baked, total_freed]`.
    pub fn apply_gpu_stats(&mut self, free_top: u32, total_baked: u32, total_freed: u32) {
        self.gpu_used_bricks = ATLAS_MAX_BRICKS.saturating_sub(free_top.min(ATLAS_MAX_BRICKS));
        self.bricks_baked_last_frame = total_baked.saturating_sub(self.last_total_baked) as usize;
        self.bricks_freed_last_frame = total_freed.saturating_sub(self.last_total_freed) as usize;
        self.last_total_baked = total_baked;
        self.last_total_freed = total_freed;
    }

    #[inline]
    pub fn occupancy_u32_pair(&self) -> [u32; 2] {
        [
            (self.occupancy_mask & 0xffff_ffff) as u32,
            ((self.occupancy_mask >> 32) & 0xffff_ffff) as u32,
        ]
    }

    pub fn populated_level_summary(&self) -> String {
        if self.occupancy_mask == 0 {
            return "Analytical".to_string();
        }
        let low = self.occupancy_mask.trailing_zeros();
        let high = 63 - self.occupancy_mask.leading_zeros();
        let count = self.occupancy_mask.count_ones();
        format!("L{low:02}–L{high:02} ({count} active)")
    }

    pub fn reset_all(&mut self) {
        for lvl in &mut self.levels {
            lvl.initialized = false;
            lvl.active_this_frame = false;
            lvl.origin_brick = [0, 0, 0];
        }
        self.occupancy_mask = 0;
        self.gpu_used_bricks = 0;
        self.bricks_baked_last_frame = 0;
        self.bricks_freed_last_frame = 0;
        self.last_total_baked = 0;
        self.last_total_freed = 0;
        self.pending_full_clear = true;
    }

    /// Updates all 54 clipmap toroidal origins, schedules GPU slice reclamation for scrolled/deactivated
    /// levels, and refreshes the 64-bit occupancy bitmask. Cell SDF classification & brick allocation run on GPU.
    pub fn update(
        &mut self,
        camera_pos: Vec3,
        horizontal_fov: f32,
        viewport_width: u32,
        resolution_scale: f32,
        system: &SolarSystem,
    ) -> ClipmapUpdateOutput {
        self.update_internal(
            camera_pos,
            horizontal_fov,
            viewport_width,
            resolution_scale,
            system,
            -1,
        )
    }

    #[cfg(feature = "debug_vis")]
    pub fn update_with_forced_level(
        &mut self,
        camera_pos: Vec3,
        horizontal_fov: f32,
        viewport_width: u32,
        resolution_scale: f32,
        system: &SolarSystem,
        forced_level: i32,
    ) -> ClipmapUpdateOutput {
        self.update_internal(
            camera_pos,
            horizontal_fov,
            viewport_width,
            resolution_scale,
            system,
            forced_level,
        )
    }

    fn update_internal(
        &mut self,
        camera_pos: Vec3,
        horizontal_fov: f32,
        viewport_width: u32,
        resolution_scale: f32,
        system: &SolarSystem,
        forced_level: i32,
    ) -> ClipmapUpdateOutput {
        self.pixel_angle = compute_pixel_angle(horizontal_fov, viewport_width, resolution_scale);

        let clear_all_pointers = self.pending_full_clear;
        self.pending_full_clear = false;

        let mut reclaim_tasks = Vec::with_capacity(16);
        let mut dirty_levels_mask: u64 = 0;

        #[cfg(feature = "debug_vis")]
        let t0_classify = now_ms();

        // Exact f64 distance from camera to nearest surface: by SDF Lipschitz property,
        // any clipmap box with half_diag < cam_surf_dist cannot cross a surface.
        let cam_surf_dist = evaluate_solar_system_sdf(camera_pos, system, 0.001)
            .distance
            .abs();

        struct BodyBounds {
            radius: f64,
            max_h: f64,
            cam_dist: f64,
        }
        let mut bodies = Vec::with_capacity(system.planets.len() + system.moons.len());
        for p in &system.planets {
            bodies.push(BodyBounds {
                radius: p.radius,
                max_h: p.max_terrain_height,
                cam_dist: v3_len(v3_sub(camera_pos, p.position)),
            });
        }
        for m in &system.moons {
            bodies.push(BodyBounds {
                radius: m.radius,
                max_h: m.max_terrain_height,
                cam_dist: v3_len(v3_sub(camera_pos, m.position)),
            });
        }

        // 1. Classify which of the 54 levels intersect a non-subpixel body terrain shell at pixel-matched LOD
        let mut active_levels: Vec<u32> = Vec::with_capacity(MAX_ACTIVE_LEVELS);
        for l in 0..CLIPMAP_LEVELS {
            let s_l = self.levels[l].voxel_spacing;
            let b_l = self.levels[l].brick_size;
            let grid_half_diag = 16.0 * b_l * 3.0_f64.sqrt();

            let mut needed = forced_level >= 0 && l == forced_level as usize;
            if !needed && grid_half_diag >= cam_surf_dist * 0.85 {
                for b in &bodies {
                    let angular_diam = (2.0 * b.radius) / b.cam_dist.max(1.0);
                    if angular_diam < 0.5 * self.pixel_angle {
                        continue;
                    }
                    if b_l > b.radius * 0.5 {
                        continue;
                    }
                    let shell_dist = (b.cam_dist - b.radius).abs();
                    if shell_dist > grid_half_diag + b.max_h * 1.5 {
                        continue;
                    }
                    let d_near = (b.cam_dist - b.radius - b.max_h).max(cam_surf_dist);
                    let min_useful_s = (d_near * self.pixel_angle * 0.45).max(0.001);
                    if s_l >= min_useful_s * 0.5 && active_levels.len() < MAX_ACTIVE_LEVELS {
                        needed = true;
                        break;
                    }
                }
            }

            self.levels[l].active_this_frame = needed;
            if needed {
                active_levels.push(l as u32);
            } else if self.levels[l].initialized {
                if !clear_all_pointers {
                    reclaim_tasks.push(ReclaimTask {
                        level: l as u32,
                        full_clear: true,
                        x_mask: 0xFFFF_FFFF,
                        y_mask: 0xFFFF_FFFF,
                        z_mask: 0xFFFF_FFFF,
                    });
                }
                self.levels[l].initialized = false;
            }
        }

        #[cfg(feature = "debug_vis")]
        let t1_scroll = now_ms();

        // 2. Scroll toroidal origins for active levels & emit GPU slice reclamation bitmasks
        for &l_u32 in &active_levels {
            let l = l_u32 as usize;
            let b_l = self.levels[l].brick_size;
            let new_origin = [
                (camera_pos[0] / b_l).floor() as i64 - (GRID_DIM as i64 / 2),
                (camera_pos[1] / b_l).floor() as i64 - (GRID_DIM as i64 / 2),
                (camera_pos[2] / b_l).floor() as i64 - (GRID_DIM as i64 / 2),
            ];

            if !self.levels[l].initialized {
                self.levels[l].origin_brick = new_origin;
                self.levels[l].initialized = true;
                dirty_levels_mask |= 1u64 << l;
                continue;
            }

            let old_origin = self.levels[l].origin_brick;
            let dx = new_origin[0] - old_origin[0];
            let dy = new_origin[1] - old_origin[1];
            let dz = new_origin[2] - old_origin[2];

            if dx == 0 && dy == 0 && dz == 0 {
                continue;
            }

            if dx.abs() >= GRID_DIM as i64
                || dy.abs() >= GRID_DIM as i64
                || dz.abs() >= GRID_DIM as i64
            {
                if !clear_all_pointers {
                    reclaim_tasks.push(ReclaimTask {
                        level: l_u32,
                        full_clear: true,
                        x_mask: 0xFFFF_FFFF,
                        y_mask: 0xFFFF_FFFF,
                        z_mask: 0xFFFF_FFFF,
                    });
                }
                self.levels[l].origin_brick = new_origin;
                dirty_levels_mask |= 1u64 << l;
                continue;
            }

            // Compute exact 32-bit toroidal masks of scrolled-out X/Y/Z slices for GPU reclamation
            let mut x_mask = 0u32;
            let mut y_mask = 0u32;
            let mut z_mask = 0u32;
            for i in 0..GRID_DIM as i64 {
                let wx = old_origin[0] + i;
                if wx < new_origin[0] || wx >= new_origin[0] + GRID_DIM as i64 {
                    x_mask |= 1u32 << toroidal_mod(wx);
                }
                let wy = old_origin[1] + i;
                if wy < new_origin[1] || wy >= new_origin[1] + GRID_DIM as i64 {
                    y_mask |= 1u32 << toroidal_mod(wy);
                }
                let wz = old_origin[2] + i;
                if wz < new_origin[2] || wz >= new_origin[2] + GRID_DIM as i64 {
                    z_mask |= 1u32 << toroidal_mod(wz);
                }
            }

            if !clear_all_pointers && (x_mask != 0 || y_mask != 0 || z_mask != 0) {
                reclaim_tasks.push(ReclaimTask {
                    level: l_u32,
                    full_clear: false,
                    x_mask,
                    y_mask,
                    z_mask,
                });
            }
            self.levels[l].origin_brick = new_origin;
            dirty_levels_mask |= 1u64 << l;
        }

        #[cfg(feature = "debug_vis")]
        let t2_bitmask = now_ms();

        // 3. Refresh the 64-bit occupancy bitmask (all active levels are GPU-classified before raymarching!)
        let mut mask = 0u64;
        for &l in &active_levels {
            mask |= 1u64 << l;
        }
        self.occupancy_mask = mask;

        #[cfg(feature = "debug_vis")]
        {
            let t3_done = now_ms();
            self.last_timings = ClipmapTimings {
                classify_ms: (t1_scroll - t0_classify) as f32,
                scroll_ms: (t2_bitmask - t1_scroll) as f32,
                scan_ms: 0.0,
                bitmask_ms: (t3_done - t2_bitmask) as f32,
            };
        }

        ClipmapUpdateOutput {
            active_levels,
            reclaim_tasks,
            dirty_levels_mask,
            clear_all_pointers,
            freeze_gpu: false,
        }
    }
}

impl Default for ClipmapManager {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solar_system::{DEFAULT_SEED, planet_surface_spawn};

    #[test]
    fn scale_hierarchy_matches_spec() {
        assert!((voxel_spacing_at_level(0) - 0.001).abs() < 1e-12);
        assert!((voxel_spacing_at_level(10) - 1.024).abs() < 1e-9);
        assert!((voxel_spacing_at_level(23) - 8_388.608).abs() < 1e-6);
        assert!(voxel_spacing_at_level(53) > 8.9e12 && voxel_spacing_at_level(53) < 9.1e12);
    }

    #[test]
    fn clipmap_schedules_gpu_levels_and_sets_bitmask() {
        let sys = SolarSystem::generate(DEFAULT_SEED);
        let spawn = planet_surface_spawn(&sys);
        let mut cm = ClipmapManager::new();

        let out = cm.update(spawn.position, 75.0_f32.to_radians(), 1280, 0.75, &sys);
        assert!(out.clear_all_pointers, "First update should initialize GPU buffers");
        assert!(!out.active_levels.is_empty(), "Expected active clipmap levels near surface");
        assert!(out.dirty_levels_mask != 0, "Expected dirty levels scheduled for GPU scan");
        assert!(cm.occupancy_mask != 0, "Expected non-zero occupancy bitmask");

        cm.reset_all();
        assert_eq!(cm.used_bricks(), 0);
        assert_eq!(cm.occupancy_mask, 0);
    }

    #[test]
    fn pixel_angle_couples_fov_screen_size_and_resolution_scale() {
        let pa_default = compute_pixel_angle(75.0_f32.to_radians(), 1920, 0.5);
        let pa_narrow_fov = compute_pixel_angle(35.0_f32.to_radians(), 1920, 0.5);
        let pa_wide_fov = compute_pixel_angle(115.0_f32.to_radians(), 1920, 0.5);
        let pa_small_screen = compute_pixel_angle(75.0_f32.to_radians(), 960, 0.5);
        let pa_high_res = compute_pixel_angle(75.0_f32.to_radians(), 1920, 1.0);

        assert!(pa_narrow_fov < pa_default * 0.5);
        assert!(pa_wide_fov > pa_default * 1.8);
        assert!((pa_small_screen - pa_default * 2.0).abs() < 1e-9);
        assert!((pa_high_res - pa_default * 0.5).abs() < 1e-9);

        let sys = SolarSystem::generate(DEFAULT_SEED);
        let spawn = planet_surface_spawn(&sys);
        let mut cm = ClipmapManager::new();
        for _ in 0..4 {
            cm.update(spawn.position, 35.0_f32.to_radians(), 1920, 0.5, &sys);
        }
        assert!(
            cm.occupancy_mask.count_ones() >= 2,
            "Narrow 35° FOV should populate multiple brick levels, got mask={:#x}",
            cm.occupancy_mask
        );
    }
}
