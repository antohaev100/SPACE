use bytemuck::{Pod, Zeroable};

use crate::clipmap::CLIPMAP_LEVELS;
use crate::solar_system::Vec3;

pub const DEBUG_MODE_COUNT: u32 = 27;

pub const DEBUG_MODE_NAMES: [&str; 27] = [
    "0: Final Lit",
    "1: LOD Level Map",
    "2: Pixel-to-Voxel Ratio",
    "3: Render Tier Split",
    "4: Primary Step Count",
    "5: Shadow Step Count",
    "6: Empty Cell DDA Skips",
    "7: Bitmask Level Jumps",
    "8: Surface Normals",
    "9: Brick-Local UVW",
    "10: Brick vs. Exact SDF Error",
    "11: SDF Iso-Surface Slice",
    "12: Slope & Altitude Inputs",
    "13: Albedo Only",
    "14: Direct Light Only",
    "15: Shadows Only",
    "16: Ambient Occlusion Only",
    "17: HDR Luminance (False Color)",
    "18: ProcGen Macro Layers",
    "19: ProcGen Nested Biomes",
    "20: ProcGen Climate & Clusters (RGB)",
    "21: ProcGen Prop Class IDs",
    "22: ProcGen Slope & Relief",
    "23: ProcGen Active Layer LOD",
    "24: Primary Brick Samples",
    "25: Primary Full SDF Evaluations",
    "26: Primary Terrain-Only SDF Evaluations",
];

// Composable overlay bitmask flags (debug_spec.md §3)
pub const OVL_BRICK_WIREFRAME: u32 = 1 << 0;
pub const OVL_LEVEL_BOUNDS: u32 = 1 << 1;
pub const OVL_TOROIDAL_SEAMS: u32 = 1 << 2;
pub const OVL_DIRTY_BRICKS: u32 = 1 << 3;
pub const OVL_PRECISION_GRID: u32 = 1 << 4;
pub const OVL_SUBPIXEL_RETICLES: u32 = 1 << 5;
pub const OVL_CPU_COLLISION: u32 = 1 << 6;
pub const OVL_DOMINANT_LIGHT: u32 = 1 << 7;
pub const OVL_OCTAVE_CONTOUR: u32 = 1 << 8;

pub const OVERLAY_LABELS: [(u32, &str); 9] = [
    (OVL_BRICK_WIREFRAME, "Brick Grid Wireframe"),
    (OVL_LEVEL_BOUNDS, "Clipmap Level Boundaries"),
    (OVL_TOROIDAL_SEAMS, "Toroidal Wrap Seams"),
    (OVL_DIRTY_BRICKS, "Dirty / Recently Baked Bricks"),
    (OVL_PRECISION_GRID, "Precision Split Cell Grid"),
    (OVL_SUBPIXEL_RETICLES, "Sub-Pixel Body Reticles (2D)"),
    (OVL_CPU_COLLISION, "CPU Collision & Gradient"),
    (OVL_DOMINANT_LIGHT, "Dominant Light Vector (2D)"),
    (OVL_OCTAVE_CONTOUR, "Octave Cutoff Contour"),
];

// Tier isolation bits (debug_spec.md §4.4 & §6)
pub const TIER_BRICKS: u32 = 1 << 0;
pub const TIER_ANALYTICAL: u32 = 1 << 1;
pub const TIER_SUBPIXEL: u32 = 1 << 2;
pub const TIER_ALL: u32 = TIER_BRICKS | TIER_ANALYTICAL | TIER_SUBPIXEL;

// Behavior override flags (debug_spec.md §6)
pub const FLAG_FREEZE_STREAMING: u32 = 1 << 0;
pub const FLAG_DISABLE_OCTAVE_FADE: u32 = 1 << 1;

/// Exact WGSL DebugConfig uniform contract (debug_spec.md §6), plus collision sphere preview state.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct DebugConfigGpu {
    pub mode: u32,
    pub overlay_flags: u32,
    pub heatmap_max: f32,
    pub slice_plane_dist: f32,

    pub forced_level: i32,
    pub max_octave_override: i32,
    pub tier_mask: u32,
    pub flags: u32,

    pub probe_pixel: [u32; 2],
    pub frame_index: u32,
    pub _pad: u32,

    // Extra 3D collision overlay inputs (Overlay Bit 6)
    pub collision_normal_active: [f32; 4], // xyz = push-out normal, w = 1.0 if colliding
    pub collision_sphere_pos_r: [f32; 4],  // xyz = camera-relative sphere preview pos, w = radius
}

/// Exact WGSL DebugProbeOut readback struct (debug_spec.md §6 + §4.5).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct DebugProbeOutGpu {
    pub hit_tier: u32,
    pub body_type_and_id: u32,
    pub level: u32,
    pub brick_index: u32,

    pub primary_steps: u32,
    pub shadow_steps: u32,
    pub dda_skips: u32,
    pub bitmask_jumps: u32,

    pub hit_pos_cam_rel: [f32; 3],
    pub sdf_brick: f32,

    pub normal: [f32; 3],
    pub sdf_exact: f32,

    pub brick_uvw: [f32; 3],
    pub octaves_evaluated: u32,

    pub body_bounds_hits: u32,
    pub primary_brick_samples: u32,
    pub primary_full_sdf_evals: u32,
    pub primary_terrain_sdf_evals: u32,
    pub normal_brick_samples: u32,
    pub normal_analytic_sdf_evals: u32,
    pub shadow_rays: u32,
    pub shadow_brick_samples: u32,
    pub shadow_analytic_sdf_evals: u32,
    pub ao_sdf_samples: u32,
    pub primary_cost: u32,
    pub exit_flags: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StreamingSample {
    pub baked: u32,
    pub freed: u32,
    pub upload_mb_s: f32,
}

pub const SPARKLINE_HISTORY: usize = 90;

#[derive(Clone, Debug)]
pub struct ProbeSnapshot {
    pub raw: DebugProbeOutGpu,
    pub camera_pos: Vec3,
    pub screen_css: [f32; 2],
}

pub struct DebugState {
    pub drawer_open: bool,
    pub mode: u32,
    pub overlay_flags: u32,
    pub heatmap_max: f32,
    pub slice_plane_dist: f32,
    pub forced_level: i32,
    pub max_octave_override: i32,
    pub tier_mask: u32,
    pub flags: u32,
    pub frame_index: u32,

    // Click-to-Probe state
    pub pending_probe_pixel: Option<[u32; 2]>,
    pub pending_probe_css: [f32; 2],
    pub pending_probe_cam: Vec3,
    pub last_probe: Option<ProbeSnapshot>,

    // PiP 3D Brick Atlas slice inspector
    pub pip_enabled: bool,
    pub pip_slice_z: u32,
    pub pip_brick_id: Option<u32>,
    pub pip_timer: f64,

    // Rolling streaming monitor ring buffer
    pub history: [StreamingSample; SPARKLINE_HISTORY],
    pub history_head: usize,
}

impl DebugState {
    pub fn new() -> Self {
        Self {
            drawer_open: false,
            mode: 0,
            overlay_flags: 0,
            heatmap_max: 64.0,
            slice_plane_dist: 24.0,
            forced_level: -1,
            max_octave_override: -1,
            tier_mask: TIER_ALL,
            flags: 0,
            frame_index: 0,
            pending_probe_pixel: None,
            pending_probe_css: [0.0, 0.0],
            pending_probe_cam: [0.0, 0.0, 0.0],
            last_probe: None,
            pip_enabled: false,
            pip_slice_z: 0,
            pip_brick_id: None,
            pip_timer: 0.0,
            history: [StreamingSample::default(); SPARKLINE_HISTORY],
            history_head: 0,
        }
    }

    #[inline]
    pub fn freeze_streaming(&self) -> bool {
        (self.flags & FLAG_FREEZE_STREAMING) != 0
    }

    pub fn toggle_freeze_streaming(&mut self) {
        self.flags ^= FLAG_FREEZE_STREAMING;
    }

    pub fn cycle_mode(&mut self, delta: i32) {
        let m = (self.mode as i32 + delta).rem_euclid(DEBUG_MODE_COUNT as i32);
        self.mode = m as u32;
    }

    pub fn toggle_forced_level(&mut self, level: usize) {
        if level >= CLIPMAP_LEVELS {
            return;
        }
        let l = level as i32;
        if self.forced_level == l {
            self.forced_level = -1;
        } else {
            self.forced_level = l;
        }
    }

    /// True iff any shader-side debug view, 3D overlay, override, or pixel probe is active.
    /// When false, the renderer runs the lean zero-overhead production pipeline (debug_spec.md §1).
    #[inline]
    pub fn needs_debug_pipeline(&self) -> bool {
        let gpu_overlays = self.overlay_flags & !(OVL_SUBPIXEL_RETICLES | OVL_DOMINANT_LIGHT);
        self.mode != 0
            || gpu_overlays != 0
            || self.forced_level >= 0
            || self.max_octave_override >= 0
            || self.tier_mask != TIER_ALL
            || (self.flags & FLAG_DISABLE_OCTAVE_FADE) != 0
            || self.pending_probe_pixel.is_some()
    }

    pub fn record_streaming(&mut self, baked: usize, freed: usize, dt_sec: f64) {
        let dt = dt_sec.max(1e-4);
        // Each brick uploads 16,384 bytes (256 bytes/row * 8 * 8) through staging buffer
        let bytes = (baked as f64) * 16_384.0;
        let mb_s = (bytes / (1024.0 * 1024.0) / dt) as f32;
        self.history[self.history_head] = StreamingSample {
            baked: baked as u32,
            freed: freed as u32,
            upload_mb_s: mb_s,
        };
        self.history_head = (self.history_head + 1) % SPARKLINE_HISTORY;
    }

    pub fn to_gpu(
        &self,
        cam_forward: Vec3,
        player_scale: f64,
        colliding: bool,
        collision_normal: Vec3,
    ) -> DebugConfigGpu {
        let probe = self.pending_probe_pixel.unwrap_or([u32::MAX, u32::MAX]);
        let r = (2.0 * player_scale) as f32;
        // Preview collision sphere 5 * player_scale ahead along camera forward
        let offset_dist = 5.0 * player_scale;
        DebugConfigGpu {
            mode: self.mode,
            overlay_flags: self.overlay_flags,
            heatmap_max: self.heatmap_max.max(1.0),
            slice_plane_dist: self.slice_plane_dist.max(0.01),
            forced_level: self.forced_level,
            max_octave_override: self.max_octave_override,
            tier_mask: self.tier_mask,
            flags: self.flags,
            probe_pixel: probe,
            frame_index: self.frame_index,
            _pad: 0,
            collision_normal_active: [
                collision_normal[0] as f32,
                collision_normal[1] as f32,
                collision_normal[2] as f32,
                if colliding { 1.0 } else { 0.0 },
            ],
            collision_sphere_pos_r: [
                (cam_forward[0] * offset_dist) as f32,
                (cam_forward[1] * offset_dist) as f32,
                (cam_forward[2] * offset_dist) as f32,
                r,
            ],
        }
    }
}

impl Default for DebugState {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_gpu_structs_are_16_byte_aligned() {
        assert_eq!(DEBUG_MODE_NAMES.len() as u32, DEBUG_MODE_COUNT);
        assert_eq!(std::mem::size_of::<DebugConfigGpu>(), 80);
        assert_eq!(std::mem::size_of::<DebugProbeOutGpu>(), 128);
    }

    #[test]
    fn production_fast_path_when_debug_idle() {
        let mut st = DebugState::new();
        assert!(!st.needs_debug_pipeline());

        // 2D-only overlays should NOT force the heavy GPU debug shader
        st.overlay_flags = OVL_SUBPIXEL_RETICLES | OVL_DOMINANT_LIGHT;
        assert!(!st.needs_debug_pipeline());

        // Any 3D overlay or view mode switches to debug pipeline
        st.overlay_flags |= OVL_BRICK_WIREFRAME;
        assert!(st.needs_debug_pipeline());
        st.overlay_flags = 0;
        assert!(!st.needs_debug_pipeline());

        st.cycle_mode(1);
        assert_eq!(st.mode, 1);
        assert!(st.needs_debug_pipeline());
        st.cycle_mode(-1);
        assert_eq!(st.mode, 0);
        assert!(!st.needs_debug_pipeline());
    }

    #[test]
    fn forced_level_toggles_cleanly() {
        let mut st = DebugState::new();
        assert_eq!(st.forced_level, -1);
        st.toggle_forced_level(12);
        assert_eq!(st.forced_level, 12);
        st.toggle_forced_level(12);
        assert_eq!(st.forced_level, -1);
    }
}
