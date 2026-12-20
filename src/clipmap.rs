#[cfg(feature = "debug_vis")]
use crate::profiler::{ClipmapTimings, now_ms};
use crate::solar_system::{
    BodyKind, SolarSystem, Vec3, evaluate_solar_system_sdf, prop_envelope_m, v3_len, v3_sub,
};

pub const CLIPMAP_LEVELS: usize = 54; // L = 0 (1 mm) to L = 53 (~60 AU)
pub const BRICK_RES: u32 = 8; // 8 x 8 x 8 distance samples per brick
pub const GRID_DIM: usize = 32; // 32 x 32 x 32 brick slots per level
pub const GRID_SLOTS_PER_LEVEL: usize = GRID_DIM * GRID_DIM * GRID_DIM; // 32,768

// 3D Brick Atlas: 256 x 256 x 256 r8snorm texels = 32^3 = 32,768 bricks (~16 MB VRAM)
pub const ATLAS_BRICKS_PER_AXIS: u32 = 32;
pub const ATLAS_TEXEL_DIM: u32 = ATLAS_BRICKS_PER_AXIS * BRICK_RES; // 256
pub const ATLAS_MAX_BRICKS: u32 =
    ATLAS_BRICKS_PER_AXIS * ATLAS_BRICKS_PER_AXIS * ATLAS_BRICKS_PER_AXIS; // 32,768

// GPU pointer encoding (0 = UNINIT so clear_buffer resets the 54-level buffer instantly)
pub const GPU_CELL_UNINIT: u32 = 0;
pub const GPU_CELL_EMPTY: u32 = 1;
pub const GPU_CELL_SOLID: u32 = 2;
pub const GPU_CELL_BRICK_OFFSET: u32 = 3;

pub const MAX_BRICKS_PER_FRAME: usize = 512;
pub const MAX_POINTER_UPDATES_PER_FRAME: usize = 65_536;
const MAX_CELL_CHECKS_PER_FRAME: usize = 12_288;
const MAX_SPHERE_CHECKS_PER_FRAME: usize = 49_152;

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

/// Normalization half-range for r8snorm bricks: ± half_brick_diagonal (Spec §4).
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
    let bx = brick_index % ATLAS_BRICKS_PER_AXIS;
    let by = (brick_index / ATLAS_BRICKS_PER_AXIS) % ATLAS_BRICKS_PER_AXIS;
    let bz = brick_index / (ATLAS_BRICKS_PER_AXIS * ATLAS_BRICKS_PER_AXIS);
    [bx * BRICK_RES, by * BRICK_RES, bz * BRICK_RES]
}

#[derive(Clone, Copy, Debug)]
pub struct DirtyPointerUpdate {
    pub global_slot: u32,
    pub value: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct DirtyBrickJob {
    pub level: u32,
    pub brick_index: u32,
    pub cell_min_world: Vec3,
    pub voxel_spacing: f64,
    pub brick_size: f64,
    pub body_kind: BodyKind,
    pub body_index: u32,
}

#[derive(Clone, Debug)]
pub struct LevelState {
    pub level: usize,
    pub voxel_spacing: f64,
    pub brick_size: f64,
    pub origin_brick: [i64; 3],
    pub initialized: bool,
    pub active_this_frame: bool,
    pub allocated_bricks: u32,
    pub solid_cells: u32,
    pub empty_cells: u32,
    pub scan_cursor: usize,
    grid: Option<Vec<u32>>,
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
            allocated_bricks: 0,
            solid_cells: 0,
            empty_cells: 0,
            scan_cursor: 0,
            grid: None,
        }
    }
}

pub struct ClipmapUpdateOutput {
    pub brick_jobs: Vec<DirtyBrickJob>,
    pub pointer_updates: Vec<DirtyPointerUpdate>,
    pub cleared_levels: Vec<u32>,
    pub clear_all_pointers: bool,
}

/// Manages all 54 clipmap pointer grids, a u64 occupancy bitmask, and the 32,768-brick atlas
/// free-list allocator (Spec §2.3 & §4).
pub struct ClipmapManager {
    pub levels: Vec<LevelState>,
    free_list: Vec<u32>,
    pub occupancy_mask: u64,
    pub pixel_angle: f64,
    pub bricks_baked_last_frame: usize,
    pub bricks_freed_last_frame: usize,
    #[cfg(feature = "debug_vis")]
    pub last_timings: ClipmapTimings,
    center_order: Vec<[u8; 3]>,
    pending_full_clear: bool,
}

impl ClipmapManager {
    pub fn new() -> Self {
        let mut levels = Vec::with_capacity(CLIPMAP_LEVELS);
        for l in 0..CLIPMAP_LEVELS {
            levels.push(LevelState::new(l));
        }

        let mut free_list = Vec::with_capacity(ATLAS_MAX_BRICKS as usize);
        for i in (0..ATLAS_MAX_BRICKS).rev() {
            free_list.push(i);
        }

        // Precompute center-outward traversal order for 32x32x32 cells so bricks nearest the camera bake first
        let mut center_order = Vec::with_capacity(GRID_SLOTS_PER_LEVEL);
        for z in 0..GRID_DIM {
            for y in 0..GRID_DIM {
                for x in 0..GRID_DIM {
                    center_order.push([x as u8, y as u8, z as u8]);
                }
            }
        }
        center_order.sort_by(|a, b| {
            let da = (a[0] as f32 - 15.5).powi(2)
                + (a[1] as f32 - 15.5).powi(2)
                + (a[2] as f32 - 15.5).powi(2);
            let db = (b[0] as f32 - 15.5).powi(2)
                + (b[1] as f32 - 15.5).powi(2)
                + (b[2] as f32 - 15.5).powi(2);
            da.total_cmp(&db)
        });

        Self {
            levels,
            free_list,
            occupancy_mask: 0,
            pixel_angle: 0.001,
            bricks_baked_last_frame: 0,
            bricks_freed_last_frame: 0,
            #[cfg(feature = "debug_vis")]
            last_timings: ClipmapTimings::default(),
            center_order,
            pending_full_clear: true,
        }
    }

    #[inline]
    pub fn used_bricks(&self) -> u32 {
        ATLAS_MAX_BRICKS - (self.free_list.len() as u32)
    }

    #[inline]
    pub fn utilization_pct(&self) -> f32 {
        (self.used_bricks() as f32 / ATLAS_MAX_BRICKS as f32) * 100.0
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
            lvl.grid = None;
            lvl.initialized = false;
            lvl.active_this_frame = false;
            lvl.allocated_bricks = 0;
            lvl.solid_cells = 0;
            lvl.empty_cells = 0;
            lvl.scan_cursor = 0;
            lvl.origin_brick = [0, 0, 0];
        }
        self.free_list.clear();
        for i in (0..ATLAS_MAX_BRICKS).rev() {
            self.free_list.push(i);
        }
        self.occupancy_mask = 0;
        self.bricks_baked_last_frame = 0;
        self.bricks_freed_last_frame = 0;
        self.pending_full_clear = true;
    }

    fn allocate_brick(&mut self) -> Option<u32> {
        self.free_list.pop()
    }

    fn free_brick(&mut self, idx: u32) {
        if idx < ATLAS_MAX_BRICKS && self.free_list.len() < ATLAS_MAX_BRICKS as usize {
            self.free_list.push(idx);
            self.bricks_freed_last_frame += 1;
        }
    }

    fn clear_level(&mut self, level: usize, cleared_levels: &mut Vec<u32>) {
        if let Some(grid) = self.levels[level].grid.take() {
            for &val in &grid {
                if val >= GPU_CELL_BRICK_OFFSET {
                    let brick_idx = val - GPU_CELL_BRICK_OFFSET;
                    self.free_brick(brick_idx);
                }
            }
            if !cleared_levels.contains(&(level as u32)) {
                cleared_levels.push(level as u32);
            }
        }
        let lvl = &mut self.levels[level];
        lvl.allocated_bricks = 0;
        lvl.solid_cells = 0;
        lvl.empty_cells = 0;
        lvl.initialized = false;
        lvl.scan_cursor = 0;
        self.occupancy_mask &= !(1u64 << level);
    }

    /// Updates all 54 clipmap toroidal origins, frees scrolled-out bricks, maintains the u64
    /// occupancy bitmask, and emits up to MAX_BRICKS_PER_FRAME surface-crossing brick jobs.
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
        self.bricks_freed_last_frame = 0;
        self.pixel_angle = compute_pixel_angle(horizontal_fov, viewport_width, resolution_scale);

        let clear_all_pointers = self.pending_full_clear;
        self.pending_full_clear = false;

        let mut brick_jobs = Vec::with_capacity(MAX_BRICKS_PER_FRAME);
        let mut pointer_updates = Vec::with_capacity(2048);
        let mut cleared_levels = Vec::with_capacity(8);

        #[cfg(feature = "debug_vis")]
        let t0_classify = now_ms();

        // Exact f64 distance from camera to nearest surface: by SDF Lipschitz property,
        // any clipmap box with half_diag < cam_surf_dist cannot cross a surface!
        let cam_surf_dist = evaluate_solar_system_sdf(camera_pos, system, 0.001)
            .distance
            .abs();

        // Precompute camera distance to each planet and moon once per frame
        struct BodyBounds {
            pos: Vec3,
            radius: f64,
            max_h: f64,
            cam_dist: f64,
            flora_density: f32,
        }
        let mut bodies = Vec::with_capacity(system.planets.len() + system.moons.len());
        for p in &system.planets {
            bodies.push(BodyBounds {
                pos: p.position,
                radius: p.radius,
                max_h: p.max_terrain_height,
                cam_dist: v3_len(v3_sub(camera_pos, p.position)),
                flora_density: p.climate.flora_density,
            });
        }
        for m in &system.moons {
            bodies.push(BodyBounds {
                pos: m.position,
                radius: m.radius,
                max_h: m.max_terrain_height,
                cam_dist: v3_len(v3_sub(camera_pos, m.position)),
                flora_density: m.climate.flora_density,
            });
        }

        // 1. Classify which of the 54 levels intersect a non-subpixel body terrain shell at pixel-matched LOD
        let mut active_levels = Vec::with_capacity(16);
        for l in 0..CLIPMAP_LEVELS {
            let s_l = self.levels[l].voxel_spacing;
            let b_l = self.levels[l].brick_size;
            let grid_half_diag = 16.0 * b_l * 3.0_f64.sqrt();

            // Lipschitz early reject: level's 32^3 box doesn't even reach the nearest surface
            let mut needed = forced_level >= 0 && l == forced_level as usize;
            if !needed && grid_half_diag >= cam_surf_dist * 0.85 {
                for b in &bodies {
                    // Skip sub-pixel bodies (handed off to sub-pixel dot pass, Spec §2.4)
                    let angular_diam = (2.0 * b.radius) / b.cam_dist.max(1.0);
                    if angular_diam < 0.5 * self.pixel_angle {
                        continue;
                    }
                    // Allow clipmap levels to span from near-camera surface all the way to planetary horizon
                    if b_l > b.radius * 0.5 {
                        continue;
                    }
                    // Does this camera-centered level box reach the body's surface shell?
                    let shell_dist = (b.cam_dist - b.radius).abs();
                    if shell_dist > grid_half_diag + b.max_h * 1.5 {
                        continue;
                    }
                    // Pixel-unique LOD lower bound: don't bake levels finer than what a pixel can resolve at d_near.
                    let d_near = (b.cam_dist - b.radius - b.max_h).max(cam_surf_dist);
                    let min_useful_s = (d_near * self.pixel_angle * 0.45).max(0.001);
                    if s_l >= min_useful_s * 0.5 && active_levels.len() < 12 {
                        needed = true;
                        break;
                    }
                }
            }

            self.levels[l].active_this_frame = needed;
            if needed {
                active_levels.push(l);
            } else if self.levels[l].initialized {
                self.clear_level(l, &mut cleared_levels);
            }
        }

        #[cfg(feature = "debug_vis")]
        let t1_scroll = now_ms();

        // 2. Scroll toroidal grids for active levels & reclaim scrolled-out cells
        for &l in &active_levels {
            let b_l = self.levels[l].brick_size;
            let new_origin = [
                (camera_pos[0] / b_l).floor() as i64 - (GRID_DIM as i64 / 2),
                (camera_pos[1] / b_l).floor() as i64 - (GRID_DIM as i64 / 2),
                (camera_pos[2] / b_l).floor() as i64 - (GRID_DIM as i64 / 2),
            ];

            if !self.levels[l].initialized {
                self.levels[l].origin_brick = new_origin;
                self.levels[l].grid = Some(vec![GPU_CELL_UNINIT; GRID_SLOTS_PER_LEVEL]);
                self.levels[l].initialized = true;
                self.levels[l].scan_cursor = 0;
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
                self.clear_level(l, &mut cleared_levels);
                self.levels[l].origin_brick = new_origin;
                self.levels[l].grid = Some(vec![GPU_CELL_UNINIT; GRID_SLOTS_PER_LEVEL]);
                self.levels[l].initialized = true;
                self.levels[l].scan_cursor = 0;
                continue;
            }

            // Toroidal slice invalidation: only iterate moved slices (huge CPU win during fast flight)
            let base_slot = (l * GRID_SLOTS_PER_LEVEL) as u32;
            let mut freed_bricks = Vec::new();
            let mut freed_solid = 0u32;
            let mut freed_empty = 0u32;

            if let Some(grid) = self.levels[l].grid.as_mut() {
                let mut x_dirty = [false; GRID_DIM];
                let mut y_dirty = [false; GRID_DIM];
                let mut z_dirty = [false; GRID_DIM];
                for i in 0..GRID_DIM as i64 {
                    let wx = old_origin[0] + i;
                    if wx < new_origin[0] || wx >= new_origin[0] + GRID_DIM as i64 {
                        x_dirty[toroidal_mod(wx)] = true;
                    }
                    let wy = old_origin[1] + i;
                    if wy < new_origin[1] || wy >= new_origin[1] + GRID_DIM as i64 {
                        y_dirty[toroidal_mod(wy)] = true;
                    }
                    let wz = old_origin[2] + i;
                    if wz < new_origin[2] || wz >= new_origin[2] + GRID_DIM as i64 {
                        z_dirty[toroidal_mod(wz)] = true;
                    }
                }

                for (tz, &z_out) in z_dirty.iter().enumerate() {
                    let z_base = tz * GRID_DIM * GRID_DIM;
                    for (ty, &y_out) in y_dirty.iter().enumerate() {
                        let yz_base = z_base + ty * GRID_DIM;
                        if z_out || y_out {
                            for tx in 0..GRID_DIM {
                                let slot = yz_base + tx;
                                let prev = grid[slot];
                                if prev != GPU_CELL_UNINIT {
                                    if prev >= GPU_CELL_BRICK_OFFSET {
                                        freed_bricks.push(prev - GPU_CELL_BRICK_OFFSET);
                                    } else if prev == GPU_CELL_SOLID {
                                        freed_solid += 1;
                                    } else if prev == GPU_CELL_EMPTY {
                                        freed_empty += 1;
                                    }
                                    if pointer_updates.len() < MAX_POINTER_UPDATES_PER_FRAME {
                                        pointer_updates.push(DirtyPointerUpdate {
                                            global_slot: base_slot + slot as u32,
                                            value: GPU_CELL_UNINIT,
                                        });
                                    }
                                    grid[slot] = GPU_CELL_UNINIT;
                                }
                            }
                        } else {
                            for (tx, &x_out) in x_dirty.iter().enumerate() {
                                if !x_out {
                                    continue;
                                }
                                let slot = yz_base + tx;
                                let prev = grid[slot];
                                if prev != GPU_CELL_UNINIT {
                                    if prev >= GPU_CELL_BRICK_OFFSET {
                                        freed_bricks.push(prev - GPU_CELL_BRICK_OFFSET);
                                    } else if prev == GPU_CELL_SOLID {
                                        freed_solid += 1;
                                    } else if prev == GPU_CELL_EMPTY {
                                        freed_empty += 1;
                                    }
                                    if pointer_updates.len() < MAX_POINTER_UPDATES_PER_FRAME {
                                        pointer_updates.push(DirtyPointerUpdate {
                                            global_slot: base_slot + slot as u32,
                                            value: GPU_CELL_UNINIT,
                                        });
                                    }
                                    grid[slot] = GPU_CELL_UNINIT;
                                }
                            }
                        }
                    }
                }
            }

            let freed_brick_count = freed_bricks.len() as u32;
            for b_idx in freed_bricks {
                self.free_brick(b_idx);
            }
            let lvl = &mut self.levels[l];
            lvl.allocated_bricks = lvl.allocated_bricks.saturating_sub(freed_brick_count);
            lvl.solid_cells = lvl.solid_cells.saturating_sub(freed_solid);
            lvl.empty_cells = lvl.empty_cells.saturating_sub(freed_empty);
            lvl.origin_brick = new_origin;
            lvl.scan_cursor = 0;
        }

        #[cfg(feature = "debug_vis")]
        let t2_scan = now_ms();

        // 3. Budgeted cell scanning & brick allocation (fair slice per active level; sphere-only checks
        //    classify EMPTY/SOLID cells rapidly without burning the full SDF evaluation budget).
        let mut checks_done = 0usize;
        let mut sphere_checks_done = 0usize;
        let active_cnt = active_levels.len().max(1);
        let per_level_checks = (MAX_CELL_CHECKS_PER_FRAME / active_cnt).max(64);
        let per_level_sphere_checks = (MAX_SPHERE_CHECKS_PER_FRAME / active_cnt).max(256);
        let per_level_bricks = (MAX_BRICKS_PER_FRAME / active_cnt).max(8);
        for pass in 0..2 {
            let brick_cap_this_pass = if pass == 0 {
                per_level_bricks
            } else {
                MAX_BRICKS_PER_FRAME
            };
            for &l in &active_levels {
                if checks_done >= MAX_CELL_CHECKS_PER_FRAME
                    && sphere_checks_done >= MAX_SPHERE_CHECKS_PER_FRAME
                {
                    break;
                }
                if pointer_updates.len() >= MAX_POINTER_UPDATES_PER_FRAME {
                    break;
                }
                if self.levels[l].grid.is_none() {
                    continue;
                }
                let s_l = self.levels[l].voxel_spacing;
                let b_l = self.levels[l].brick_size;
                let half_diag = half_brick_diagonal_at_level(l);
                let origin = self.levels[l].origin_brick;
                let base_slot = (l * GRID_SLOTS_PER_LEVEL) as u32;

                let mut cursor = self.levels[l].scan_cursor;
                let mut first_skipped_cursor: Option<usize> = None;
                let mut lvl_checks = 0usize;
                let mut lvl_sphere_checks = 0usize;
                let mut lvl_bricks = 0usize;
                while cursor < GRID_SLOTS_PER_LEVEL
                    && (pass == 1 || lvl_checks < per_level_checks)
                    && (pass == 1 || lvl_sphere_checks < per_level_sphere_checks)
                    && checks_done < MAX_CELL_CHECKS_PER_FRAME
                    && sphere_checks_done < MAX_SPHERE_CHECKS_PER_FRAME
                    && pointer_updates.len() < MAX_POINTER_UPDATES_PER_FRAME
                {
                    let cell_cursor = cursor;
                    let [lx, ly, lz] = self.center_order[cursor];
                    cursor += 1;

                    let wx = origin[0] + lx as i64;
                    let wy = origin[1] + ly as i64;
                    let wz = origin[2] + lz as i64;
                    let tx = toroidal_mod(wx);
                    let ty = toroidal_mod(wy);
                    let tz = toroidal_mod(wz);
                    let slot = tz * GRID_DIM * GRID_DIM + ty * GRID_DIM + tx;

                    let current_val = self.levels[l].grid.as_ref().unwrap()[slot];
                    if current_val != GPU_CELL_UNINIT {
                        continue;
                    }

                    sphere_checks_done += 1;
                    lvl_sphere_checks += 1;
                    let cell_min = [
                        (wx as f64) * b_l,
                        (wy as f64) * b_l,
                        (wz as f64) * b_l,
                    ];
                    let center = [
                        cell_min[0] + 0.5 * b_l,
                        cell_min[1] + 0.5 * b_l,
                        cell_min[2] + 0.5 * b_l,
                    ];

                    // Fast coarse bounding-shell rejection before evaluating noise SDF
                    let mut near_any_shell = false;
                    let mut deep_solid = false;
                    let mut max_flora = 0.0_f32;
                    for b in &bodies {
                        let d_sph = v3_len(v3_sub(center, b.pos)) - b.radius;
                        let shell_margin = half_diag + b.max_h * 1.35 + 16.0;
                        if d_sph < -shell_margin {
                            deep_solid = true;
                            break;
                        }
                        if d_sph.abs() <= shell_margin {
                            near_any_shell = true;
                            max_flora = max_flora.max(b.flora_density);
                        }
                    }

                    if deep_solid {
                        self.levels[l].grid.as_mut().unwrap()[slot] = GPU_CELL_SOLID;
                        self.levels[l].solid_cells += 1;
                        pointer_updates.push(DirtyPointerUpdate {
                            global_slot: base_slot + slot as u32,
                            value: GPU_CELL_SOLID,
                        });
                        continue;
                    }
                    if !near_any_shell {
                        self.levels[l].grid.as_mut().unwrap()[slot] = GPU_CELL_EMPTY;
                        self.levels[l].empty_cells += 1;
                        pointer_updates.push(DirtyPointerUpdate {
                            global_slot: base_slot + slot as u32,
                            value: GPU_CELL_EMPTY,
                        });
                        continue;
                    }

                    // Full f64 SDF evaluation at brick center (conservative margin + prop canopy envelope)
                    checks_done += 1;
                    lvl_checks += 1;
                    let sample = evaluate_solar_system_sdf(center, system, s_l);
                    let thresh = half_diag * 1.35;
                    let pos_thresh = thresh + prop_envelope_m(s_l, max_flora);
                    if sample.distance > pos_thresh {
                        self.levels[l].grid.as_mut().unwrap()[slot] = GPU_CELL_EMPTY;
                        self.levels[l].empty_cells += 1;
                        pointer_updates.push(DirtyPointerUpdate {
                            global_slot: base_slot + slot as u32,
                            value: GPU_CELL_EMPTY,
                        });
                    } else if sample.distance < -thresh {
                        self.levels[l].grid.as_mut().unwrap()[slot] = GPU_CELL_SOLID;
                        self.levels[l].solid_cells += 1;
                        pointer_updates.push(DirtyPointerUpdate {
                            global_slot: base_slot + slot as u32,
                            value: GPU_CELL_SOLID,
                        });
                    } else {
                        // If brick bake cap is reached, defer this brick to next frame while continuing EMPTY/SOLID scans
                        if lvl_bricks >= brick_cap_this_pass || brick_jobs.len() >= MAX_BRICKS_PER_FRAME {
                            first_skipped_cursor.get_or_insert(cell_cursor);
                            continue;
                        }
                        // If atlas is full, evict the coarsest populated level > l so near-camera detail never starves
                        if self.free_list.is_empty() {
                            if let Some(evict_l) = (l + 1..CLIPMAP_LEVELS)
                                .rev()
                                .find(|&cl| self.levels[cl].allocated_bricks > 0)
                            {
                                self.clear_level(evict_l, &mut cleared_levels);
                            }
                        }
                        if let Some(brick_idx) = self.allocate_brick() {
                            let encoded = brick_idx + GPU_CELL_BRICK_OFFSET;
                            self.levels[l].grid.as_mut().unwrap()[slot] = encoded;
                            self.levels[l].allocated_bricks += 1;
                            pointer_updates.push(DirtyPointerUpdate {
                                global_slot: base_slot + slot as u32,
                                value: encoded,
                            });
                            brick_jobs.push(DirtyBrickJob {
                                level: l as u32,
                                brick_index: brick_idx,
                                cell_min_world: cell_min,
                                voxel_spacing: s_l,
                                brick_size: b_l,
                                body_kind: sample.body_kind,
                                body_index: sample.body_index,
                            });
                            lvl_bricks += 1;
                        } else {
                            first_skipped_cursor.get_or_insert(cell_cursor);
                            break;
                        }
                    }
                }

                self.levels[l].scan_cursor = first_skipped_cursor.unwrap_or(cursor);
            }
        }

        #[cfg(feature = "debug_vis")]
        let t3_bitmask = now_ms();

        // 4. Refresh the 64-bit occupancy bitmask (include verified-empty levels so DDA skips open air!)
        let mut mask = 0u64;
        for l in 0..CLIPMAP_LEVELS {
            if self.levels[l].allocated_bricks > 0
                || self.levels[l].solid_cells > 0
                || self.levels[l].empty_cells > 0
            {
                mask |= 1u64 << l;
            }
        }
        self.occupancy_mask = mask;
        self.bricks_baked_last_frame = brick_jobs.len();

        #[cfg(feature = "debug_vis")]
        {
            let t4_done = now_ms();
            self.last_timings = ClipmapTimings {
                classify_ms: (t1_scroll - t0_classify) as f32,
                scroll_ms: (t2_scan - t1_scroll) as f32,
                scan_ms: (t3_bitmask - t2_scan) as f32,
                bitmask_ms: (t4_done - t3_bitmask) as f32,
            };
        }

        ClipmapUpdateOutput {
            brick_jobs,
            pointer_updates,
            cleared_levels,
            clear_all_pointers,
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
    fn clipmap_streams_surface_bricks_and_sets_bitmask() {
        let sys = SolarSystem::generate(DEFAULT_SEED);
        let spawn = planet_surface_spawn(&sys);
        let mut cm = ClipmapManager::new();

        let mut total_baked = 0;
        for _ in 0..10 {
            let out = cm.update(spawn.position, 75.0_f32.to_radians(), 1280, 0.75, &sys);
            total_baked += out.brick_jobs.len();
        }
        assert!(total_baked > 0, "Expected bricks to bake near planet surface");
        assert!(cm.occupancy_mask != 0, "Expected non-zero occupancy bitmask");
        assert!(cm.used_bricks() > 0);
        assert!(cm.used_bricks() <= ATLAS_MAX_BRICKS);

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

        // Narrow 35° FOV on planet surface must keep brick levels active (never collapse to Analytical)
        let sys = SolarSystem::generate(DEFAULT_SEED);
        let spawn = planet_surface_spawn(&sys);
        let mut cm = ClipmapManager::new();
        for _ in 0..8 {
            cm.update(spawn.position, 35.0_f32.to_radians(), 1920, 0.5, &sys);
        }
        assert!(
            cm.occupancy_mask.count_ones() >= 2,
            "Narrow 35° FOV should populate multiple brick levels, got mask={:#x}",
            cm.occupancy_mask
        );
    }
}
