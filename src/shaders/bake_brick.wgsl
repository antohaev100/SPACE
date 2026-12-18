// Compute shaders for toroidal pointer grid updates and 8x8x8 r8snorm brick baking (Spec §4)
// Concatenated after sdf.wgsl in renderer.rs.

struct BrickJobGpu {
    rel_min_voxel: vec4<f32>, // xyz = camera-relative cell min corner, w = voxel_spacing s(L)
    job_meta: vec4<u32>,      // x = brick_index, y = level, z = body_index, w = body_kind (1=planet, 2=moon)
};

struct PointerUpdateGpu {
    global_slot: u32,
    value: u32,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> planets: array<BodyGpu>;
@group(0) @binding(2) var<storage, read> moons: array<BodyGpu>;
@group(0) @binding(3) var<storage, read> brick_jobs: array<BrickJobGpu>;
@group(0) @binding(4) var<storage, read_write> staging_bricks: array<u32>;
@group(0) @binding(5) var<storage, read> pointer_updates: array<PointerUpdateGpu>;
@group(0) @binding(6) var<storage, read_write> pointer_grids: array<u32>;

/// Scatters dirty CPU clipmap pointer changes into the 54-level GPU storage buffer.
@compute @workgroup_size(64, 1, 1)
fn update_pointers(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= frame.counts.w) {
        return;
    }
    let upd = pointer_updates[idx];
    pointer_grids[upd.global_slot] = upd.value;
}

/// Evaluates the procedural SDF across an 8x8x8 brick at seam-free i/7.0 boundary points and packs
/// signed r8snorm bytes into 256-byte-aligned rows for copy_buffer_to_texture (Spec §4).
/// Each workgroup processes 1 brick; each thread (0, y, z) packs 8 x-samples into 2 u32 words.
@compute @workgroup_size(1, 8, 8)
fn bake_bricks(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job_idx = wg_id.x;
    let job = brick_jobs[job_idx];
    let cell_min = job.rel_min_voxel.xyz;
    let voxel_spacing = job.rel_min_voxel.w;
    let brick_size = voxel_spacing * 8.0;
    let norm_range = BRICK_NORM_RANGE_FACTOR * voxel_spacing;
    let inv_norm = 1.0 / norm_range;

    let body_idx = job.job_meta.z;
    let body_kind = job.job_meta.w;
    let step_7 = brick_size / 7.0;

    let y = lid.y;
    let z = lid.z;

    var w0: u32 = 0u;
    var w1: u32 = 0u;

    for (var x: u32 = 0u; x < 8u; x = x + 1u) {
        let p = cell_min + vec3<f32>(f32(x), f32(y), f32(z)) * step_7;
        var d: f32 = norm_range;

        if (body_kind == 1u && body_idx < frame.counts.y) {
            d = evaluate_single_body_sdf_brick(planets[body_idx], p, voxel_spacing);
        } else if (body_kind == 2u && body_idx < frame.counts.z) {
            d = evaluate_single_body_sdf_brick(moons[body_idx], p, voxel_spacing);
        } else {
            // Fallback: min across planets and moons
            for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
                d = min(d, evaluate_single_body_sdf_brick(planets[i], p, voxel_spacing));
            }
            for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
                d = min(d, evaluate_single_body_sdf_brick(moons[i], p, voxel_spacing));
            }
        }

        let q = i32(round(clamp(d * inv_norm, -1.0, 1.0) * 127.0));
        let byte_val = u32(q & 0xFF);
        if (x < 4u) {
            w0 = w0 | (byte_val << (x * 8u));
        } else {
            w1 = w1 | (byte_val << ((x - 4u) * 8u));
        }
    }

    // 256 bytes per row = 64 u32 words per row; 8 rows per Z slice = 512 u32; 8 Z slices = 4096 u32 per brick
    let base_u32 = job_idx * 4096u + z * 512u + y * 64u;
    staging_bricks[base_u32] = w0;
    staging_bricks[base_u32 + 1u] = w1;
}
