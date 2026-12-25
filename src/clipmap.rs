#[cfg(feature = "debug_vis")]
use crate::profiler::{ClipmapTimings, now_ms};
use crate::solar_system::{SolarSystem, Vec3, evaluate_solar_system_sdf, v3_len, v3_sub};

pub const CLIPMAP_LEVELS: usize = 54; // L = 0 (1 mm) to L = 53 (~60 AU)
pub const BRICK_RES: u32 = 8; // 8 x 8 x 8 distance + material_id samples per brick

// 2-Level Sparse Toroidal Clipmap (Spec v0.3 §2.2–2.5):
//   L1 Macro Page Table: 64^3 toroidal macro-pages per level x 54 levels = 54.0 MB VRAM
//   L2 Sparse Sub-Page Pool: 16,384 sub-pages x 8^3 brick pointers = 32.0 MB VRAM
//   Virtual per-level grid: 512^3 bricks = 4096^3 voxels
pub const PAGE_GRID_DIM: usize = 64;
pub const PAGE_SLOTS_PER_LEVEL: usize = PAGE_GRID_DIM * PAGE_GRID_DIM * PAGE_GRID_DIM; // 262,144
pub const PAGE_SUB_DIM: usize = 8; // 8 x 8 x 8 bricks per macro-page
pub const SUB_PAGE_SLOTS: usize = PAGE_SUB_DIM * PAGE_SUB_DIM * PAGE_SUB_DIM; // 512
pub const MAX_SUB_PAGES: u32 = 32_768; // 64 MB sparse L2 pool
pub const FRUSTUM_SHIFT_PAGES: f64 = 14.0; // +14 pages forward -> 46 pages (2,944 voxels) forward reach

// Brick capacity: 64 x 64 x 240 = 983,040 bricks.
// Bitmask occupancy + 4x4x4 mip textures (core-WebGPU Rgba32Uint 2D textures):
//   brick_occ_tex:   4096 x 960 Rgba32Uint = 60.0 MiB (64 B / brick = 512 occupancy bits)
//   brick_meta_tex:  1024 x 960 Rgba32Uint = 15.0 MiB (64-bit 4x4x4 mip + surface_offset + slab_meta)
//   surface_payload: 448.0 MiB 2-tier slab pool (327,680 x 256 u32 small + 65,536 x 512 u32 large)
//   slab_free_stack: 1.50 MiB lock-free free slab stack
pub const ATLAS_BRICKS_PER_AXIS: u32 = 64;
pub const ATLAS_BRICKS_Z: u32 = 240;
pub const ATLAS_TEXEL_DIM: u32 = ATLAS_BRICKS_PER_AXIS * BRICK_RES; // 512 (kept for debug UI slice dims)
pub const ATLAS_TEXEL_DIM_Z: u32 = ATLAS_BRICKS_Z * BRICK_RES; // 1920
pub const ATLAS_MAX_BRICKS: u32 =
    ATLAS_BRICKS_PER_AXIS * ATLAS_BRICKS_PER_AXIS * ATLAS_BRICKS_Z; // 983,040

pub const BRICK_OCC_TEX_WIDTH: u32 = 4096; // 1024 bricks/row * 4 Rgba32Uint texels/brick
pub const BRICK_OCC_TEX_HEIGHT: u32 = 960; // 983,040 / 1024
pub const BRICK_META_TEX_WIDTH: u32 = 1024; // 1024 bricks/row * 1 Rgba32Uint texel/brick
pub const BRICK_META_TEX_HEIGHT: u32 = 960;

pub const SMALL_SLAB_WORDS: u32 = 256; // 1024 B/slab (covers <= 256 exposed surface voxels, ~98%+ of bricks)
pub const LARGE_SLAB_WORDS: u32 = 512; // 2048 B/slab (covers 257..512 exposed surface voxels)
pub const SMALL_SLAB_COUNT: u32 = 327_680; // 320 MiB
pub const LARGE_SLAB_COUNT: u32 = 65_536; // 128 MiB
pub const SURFACE_PAYLOAD_WORDS: u64 =
    (SMALL_SLAB_COUNT as u64) * (SMALL_SLAB_WORDS as u64)
        + (LARGE_SLAB_COUNT as u64) * (LARGE_SLAB_WORDS as u64); // 117,440,512 u32 = 448 MiB
pub const SLAB_FREE_STACK_WORDS: u64 = (SMALL_SLAB_COUNT as u64) + (LARGE_SLAB_COUNT as u64); // 393,216 u32 = 1.50 MiB

// L1 Macro Page Table states (0 = UNINIT so clear_buffer resets instantly)
pub const GPU_PAGE_UNINIT: u32 = 0;
pub const GPU_PAGE_EMPTY: u32 = 1;
pub const GPU_PAGE_SOLID: u32 = 2;
pub const GPU_PAGE_SURFACE_UNALLOC: u32 = 3;
pub const GPU_PAGE_SUB_OFFSET: u32 = 4; // val >= 4 -> sub_idx = val - 4

// L2 Sub-Page Brick Pointer states
pub const GPU_CELL_UNINIT: u32 = 0;
pub const GPU_CELL_EMPTY: u32 = 1;
pub const GPU_CELL_SOLID: u32 = 2;
pub const GPU_CELL_BRICK_OFFSET: u32 = 3; // 3..0x7FFF_FFFF -> brick_idx = val - 3
pub const GPU_CELL_UNBAKED_FLAG: u32 = 0x8000_0000; // high bit set -> unbaked surface cell (low bits store body kind/idx)

pub const MAX_ACTIVE_LEVELS: usize = 24;
pub const MAX_BRICKS_PER_FRAME: usize = 32_768;
pub const MAX_DEMAND_PAGES: usize = 4_096;
pub const DEMAND_BUF_U32S: usize = 184_328; // ~737 KB lock-free ray-guided demand buffer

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

/// World-space width of one 8x8x8-brick macro-page (64 voxels) at level L.
#[inline]
pub fn page_size_at_level(level: usize) -> f64 {
    (PAGE_SUB_DIM as f64) * brick_size_at_level(level)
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

/// Positive modulo for toroidal 64^3 macro-page clipmap indexing.
#[inline]
pub fn toroidal_mod(coord: i64) -> usize {
    coord.rem_euclid(PAGE_GRID_DIM as i64) as usize
}

#[inline]
pub fn brick_index_to_atlas_origin(brick_index: u32) -> [u32; 3] {
    let bx = brick_index & (ATLAS_BRICKS_PER_AXIS - 1);
    let by = (brick_index >> 6) & (ATLAS_BRICKS_PER_AXIS - 1);
    let bz = brick_index >> 12;
    [bx * BRICK_RES, by * BRICK_RES, bz * BRICK_RES]
}

#[derive(Clone, Copy, Debug)]
pub struct ReclaimTask {
    pub level: u32,
    pub full_clear: bool,
    pub x_mask: u64,
    pub y_mask: u64,
    pub z_mask: u64,
}

#[derive(Clone, Debug)]
pub struct LevelState {
    pub level: usize,
    pub voxel_spacing: f64,
    pub brick_size: f64,
    pub page_size: f64,
    pub origin_page: [i64; 3],
    pub initialized: bool,
    pub active_this_frame: bool,
}

impl LevelState {
    fn new(level: usize) -> Self {
        Self {
            level,
            voxel_spacing: voxel_spacing_at_level(level),
            brick_size: brick_size_at_level(level),
            page_size: page_size_at_level(level),
            origin_page: [0, 0, 0],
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

/// Manages 54 clipmap frustum-shifted toroidal macro-page origins and the occupancy bitmask on CPU
/// while delegating page classification, sparse L2 sub-page allocation, ray-guided brick streaming,
/// 2-stage reclamation, and 8x8x8 baking 100% to GPU compute shaders.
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
            lvl.origin_page = [0, 0, 0];
        }
        self.occupancy_mask = 0;
        self.gpu_used_bricks = 0;
        self.bricks_baked_last_frame = 0;
        self.bricks_freed_last_frame = 0;
        self.last_total_baked = 0;
        self.last_total_freed = 0;
        self.pending_full_clear = true;
    }

    /// Updates all 54 frustum-shifted toroidal macro-page origins, schedules 2-stage GPU reclamation
    /// for scrolled/deactivated levels, and refreshes the 64-bit occupancy bitmask.
    pub fn update(
        &mut self,
        camera_pos: Vec3,
        cam_forward: Vec3,
        horizontal_fov: f32,
        viewport_width: u32,
        resolution_scale: f32,
        system: &SolarSystem,
    ) -> ClipmapUpdateOutput {
        self.update_internal(
            camera_pos,
            cam_forward,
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
        cam_forward: Vec3,
        horizontal_fov: f32,
        viewport_width: u32,
        resolution_scale: f32,
        system: &SolarSystem,
        forced_level: i32,
    ) -> ClipmapUpdateOutput {
        self.update_internal(
            camera_pos,
            cam_forward,
            horizontal_fov,
            viewport_width,
            resolution_scale,
            system,
            forced_level,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_internal(
        &mut self,
        camera_pos: Vec3,
        cam_forward: Vec3,
        horizontal_fov: f32,
        viewport_width: u32,
        resolution_scale: f32,
        system: &SolarSystem,
        forced_level: i32,
    ) -> ClipmapUpdateOutput {
        self.pixel_angle = compute_pixel_angle(horizontal_fov, viewport_width, resolution_scale);

        let clear_all_pointers = self.pending_full_clear;
        self.pending_full_clear = false;

        let mut reclaim_tasks = Vec::with_capacity(24);
        let mut dirty_levels_mask: u64 = 0;

        #[cfg(feature = "debug_vis")]
        let t0_classify = now_ms();

        // Exact f64 distance from camera to nearest surface: by SDF Lipschitz property,
        // any clipmap box whose farthest corner < cam_surf_dist cannot cross a surface.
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

        // Normalize cam_forward defensively so shift distance is always exact
        let fwd_len = v3_len(cam_forward);
        let fwd = if fwd_len > 1e-6 {
            [
                cam_forward[0] / fwd_len,
                cam_forward[1] / fwd_len,
                cam_forward[2] / fwd_len,
            ]
        } else {
            [0.0, 0.0, -1.0]
        };

        // 1. Classify which of the 54 levels intersect a non-subpixel body terrain shell at
        //    exact <= 1 px/sample (step_7(L) = 8/7 * s(L) <= t * pixel_angle).
        let mut active_levels: Vec<u32> = Vec::with_capacity(MAX_ACTIVE_LEVELS);
        for l in 0..CLIPMAP_LEVELS {
            let s_l = self.levels[l].voxel_spacing;
            let b_l = self.levels[l].brick_size;
            let p_l = self.levels[l].page_size;
            // Farthest corner of a frustum-shifted 64^3 macro-page box (+14 pages forward, +-32 pages):
            // sqrt(46^2 + 32^2 + 32^2) = 64.53 pages = 4,130 voxels.
            let grid_max_reach = 65.0 * p_l;

            let mut needed = forced_level >= 0 && l == forced_level as usize;
            if !needed && grid_max_reach >= cam_surf_dist * 0.85 {
                for b in &bodies {
                    let angular_diam = (2.0 * b.radius) / b.cam_dist.max(1.0);
                    if angular_diam < 0.5 * self.pixel_angle {
                        continue;
                    }
                    if b_l > b.radius * 0.5 {
                        continue;
                    }
                    let shell_dist = (b.cam_dist - b.radius).abs();
                    if shell_dist > grid_max_reach + b.max_h * 1.5 {
                        continue;
                    }
                    let d_near = (b.cam_dist - b.radius - b.max_h).max(cam_surf_dist);
                    // Spec v0.3 §2.4: target_s = max(0.001, t * pixel_angle * 0.875)
                    // Floor level at d_near has s_l in (0.5 * target_s, target_s].
                    let target_s_near = (d_near * self.pixel_angle * 0.875).max(0.001);
                    if s_l >= target_s_near * 0.5 && active_levels.len() < MAX_ACTIVE_LEVELS {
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
                        x_mask: u64::MAX,
                        y_mask: u64::MAX,
                        z_mask: u64::MAX,
                    });
                }
                self.levels[l].initialized = false;
            }
        }

        #[cfg(feature = "debug_vis")]
        let t1_scroll = now_ms();

        // 2. Scroll frustum-shifted toroidal macro-page origins for active levels & emit 64-bit GPU reclaim masks
        let half_pages = (PAGE_GRID_DIM as i64) / 2; // 32
        for &l_u32 in &active_levels {
            let l = l_u32 as usize;
            let p_l = self.levels[l].page_size;
            let shift_m = FRUSTUM_SHIFT_PAGES * p_l;

            let target_center_page = [
                (camera_pos[0] + fwd[0] * shift_m) / p_l,
                (camera_pos[1] + fwd[1] * shift_m) / p_l,
                (camera_pos[2] + fwd[2] * shift_m) / p_l,
            ];

            if !self.levels[l].initialized {
                let new_origin = [
                    target_center_page[0].floor() as i64 - half_pages,
                    target_center_page[1].floor() as i64 - half_pages,
                    target_center_page[2].floor() as i64 - half_pages,
                ];
                self.levels[l].origin_page = new_origin;
                self.levels[l].initialized = true;
                dirty_levels_mask |= 1u64 << l;
                continue;
            }

            let old_origin = self.levels[l].origin_page;
            // Apply 2.5-page deadzone hysteresis so camera rotation/look jitter never thrashes macro-pages
            let mut new_origin = old_origin;
            for a in 0..3 {
                let cur_center = (old_origin[a] + half_pages) as f64;
                if (target_center_page[a] - cur_center).abs() >= 2.5 {
                    new_origin[a] = target_center_page[a].floor() as i64 - half_pages;
                }
            }

            let dx = new_origin[0] - old_origin[0];
            let dy = new_origin[1] - old_origin[1];
            let dz = new_origin[2] - old_origin[2];

            if dx == 0 && dy == 0 && dz == 0 {
                continue;
            }

            if dx.abs() >= PAGE_GRID_DIM as i64
                || dy.abs() >= PAGE_GRID_DIM as i64
                || dz.abs() >= PAGE_GRID_DIM as i64
            {
                if !clear_all_pointers {
                    reclaim_tasks.push(ReclaimTask {
                        level: l_u32,
                        full_clear: true,
                        x_mask: u64::MAX,
                        y_mask: u64::MAX,
                        z_mask: u64::MAX,
                    });
                }
                self.levels[l].origin_page = new_origin;
                dirty_levels_mask |= 1u64 << l;
                continue;
            }

            // Compute exact 64-bit toroidal masks of scrolled-out X/Y/Z macro-page slices for 2-stage GPU reclamation
            let mut x_mask = 0u64;
            let mut y_mask = 0u64;
            let mut z_mask = 0u64;
            for i in 0..PAGE_GRID_DIM as i64 {
                let wx = old_origin[0] + i;
                if wx < new_origin[0] || wx >= new_origin[0] + PAGE_GRID_DIM as i64 {
                    x_mask |= 1u64 << toroidal_mod(wx);
                }
                let wy = old_origin[1] + i;
                if wy < new_origin[1] || wy >= new_origin[1] + PAGE_GRID_DIM as i64 {
                    y_mask |= 1u64 << toroidal_mod(wy);
                }
                let wz = old_origin[2] + i;
                if wz < new_origin[2] || wz >= new_origin[2] + PAGE_GRID_DIM as i64 {
                    z_mask |= 1u64 << toroidal_mod(wz);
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
            self.levels[l].origin_page = new_origin;
            dirty_levels_mask |= 1u64 << l;
        }

        #[cfg(feature = "debug_vis")]
        let t2_bitmask = now_ms();

        // 3. Refresh the 64-bit occupancy bitmask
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
        assert!((page_size_at_level(0) - 0.064).abs() < 1e-12);
    }

    #[test]
    fn clipmap_schedules_gpu_levels_and_sets_bitmask() {
        let sys = SolarSystem::generate(DEFAULT_SEED);
        let spawn = planet_surface_spawn(&sys);
        let mut cm = ClipmapManager::new();

        let out = cm.update(
            spawn.position,
            [0.0, 0.0, -1.0],
            75.0_f32.to_radians(),
            1280,
            0.75,
            &sys,
        );
        assert!(
            out.clear_all_pointers,
            "First update should initialize GPU buffers"
        );
        assert!(
            !out.active_levels.is_empty(),
            "Expected active clipmap levels near surface"
        );
        assert!(
            out.dirty_levels_mask != 0,
            "Expected dirty levels scheduled for GPU scan"
        );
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

        // Verify True <= 1 px/sample handover reach at 1920x1080 @ 1.0x, 75 deg FOV:
        // t_handover(L) = 2 * s(L) / (0.875 * pixel_angle) < 3,200 * s(L) forward reach!
        let pa_1080p = compute_pixel_angle(75.0_f32.to_radians(), 1920, 1.0);
        let handover_voxels = 2.0 / (0.875 * pa_1080p);
        assert!(
            handover_voxels < 3200.0,
            "Expected 1080p handover ({handover_voxels:.1} voxels) < 3200-voxel frustum-shifted reach"
        );

        let sys = SolarSystem::generate(DEFAULT_SEED);
        let spawn = planet_surface_spawn(&sys);
        let mut cm = ClipmapManager::new();
        for _ in 0..4 {
            cm.update(
                spawn.position,
                [1.0, 0.0, 0.0],
                35.0_f32.to_radians(),
                1920,
                0.5,
                &sys,
            );
        }
        assert!(
            cm.occupancy_mask.count_ones() >= 2,
            "Narrow 35° FOV should populate multiple brick levels, got mask={:#x}",
            cm.occupancy_mask
        );
    }
}
