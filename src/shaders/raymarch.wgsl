// Fullscreen triangle ray-marcher with 54-level clipmap + u64 bitmask + shadows + AO (Spec §5)
// Concatenated after sdf.wgsl in renderer.rs.

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> stars: array<StarGpu>;
@group(0) @binding(2) var<storage, read> planets: array<BodyGpu>;
@group(0) @binding(3) var<storage, read> moons: array<BodyGpu>;
@group(0) @binding(4) var<storage, read> level_metas: array<LevelMeta>;
@group(0) @binding(5) var<storage, read> pointer_grids: array<u32>;
@group(0) @binding(6) var brick_atlas: texture_3d<f32>;
@group(0) @binding(7) var brick_sampler: sampler;
@group(0) @binding(8) var prepass_tex: texture_2d<f32>;
@group(0) @binding(9) var<storage, read> materials: array<MaterialPbr>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    // Fullscreen triangle (3 vertices, no vertex buffer, no depth buffer)
    let x = f32((vid & 1u) << 2u) - 1.0;
    let y = f32((vid & 2u) << 1u) - 1.0;
    var out: VsOut;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

// --- 64-bit Occupancy Bitmask Helpers (vec2<u32>) ---

fn next_populated_level(occ_lo: u32, occ_hi: u32, start_level: u32) -> u32 {
    if (start_level >= CLIPMAP_LEVELS) {
        return CLIPMAP_LEVELS;
    }
    if (start_level < 32u) {
        let masked_lo = occ_lo & (0xFFFFFFFFu << start_level);
        if (masked_lo != 0u) {
            return countTrailingZeros(masked_lo);
        }
        if (occ_hi != 0u) {
            return 32u + countTrailingZeros(occ_hi);
        }
        return CLIPMAP_LEVELS;
    }
    let shift = start_level - 32u;
    let masked_hi = occ_hi & (0xFFFFFFFFu << shift);
    if (masked_hi != 0u) {
        return 32u + countTrailingZeros(masked_hi);
    }
    return CLIPMAP_LEVELS;
}

// --- Ray-Sphere Intersection (camera at origin) ---

fn ray_sphere_intersect(center: vec3<f32>, radius: f32, rd: vec3<f32>) -> vec2<f32> {
    let oc = -center;
    let b = dot(oc, rd);
    let c = dot(oc, oc) - radius * radius;
    let h = b * b - c;
    if (h < 0.0) {
        return vec2<f32>(1e30, -1.0);
    }
    let sq = sqrt(h);
    return vec2<f32>(-b - sq, -b + sq);
}

// --- Brick Atlas Hardware Trilinear Lookup ---

fn brick_atlas_uvw(brick_idx: u32, local_frac: vec3<f32>) -> vec3<f32> {
    let bx = brick_idx & 31u;
    let by = (brick_idx >> 5u) & 31u;
    let bz = brick_idx >> 10u;
    let origin_texel = vec3<f32>(f32(bx * 8u), f32(by * 8u), f32(bz * 8u));
    // Matches bake_brick.wgsl (x / 7.0): texel 0 at 0.0, texel 7 at 1.0 -> zero seam & zero bleed
    return (origin_texel + 0.5 + clamp(local_frac, vec3<f32>(0.0), vec3<f32>(1.0)) * 7.0)
        / vec3<f32>(ATLAS_TEXEL_DIM, ATLAS_TEXEL_DIM, ATLAS_TEXEL_DIM_Z);
}

fn sample_brick_sdf(brick_idx: u32, local_frac: vec3<f32>, voxel_spacing: f32) -> f32 {
    let uvw = brick_atlas_uvw(brick_idx, local_frac);
    let d_norm = textureSampleLevel(brick_atlas, brick_sampler, uvw, 0.0).r;
    return d_norm * (BRICK_NORM_RANGE_FACTOR * voxel_spacing);
}

/// Lossless nearest-texel read of the hard baked material ID stored in brick atlas `.g` channel.
fn sample_brick_mat_id(brick_idx: u32, local_frac: vec3<f32>) -> u32 {
    let bx = brick_idx & 31u;
    let by = (brick_idx >> 5u) & 31u;
    let bz = brick_idx >> 10u;
    let local_i = vec3<u32>(clamp(floor(local_frac * 7.0 + 0.5), vec3<f32>(0.0), vec3<f32>(7.0)));
    let coord = vec3<i32>(vec3<u32>(bx * 8u, by * 8u, bz * 8u) + local_i);
    let g = textureLoad(brick_atlas, coord, 0).g;
    return min(u32(floor(max(g, 0.0) * 127.0 + 0.5)), MATERIALS_PER_BODY - 1u);
}

/// Looks up the baked MaterialPbr for a clipmap brick hit (zero wrong-cell wrapping on boundary hits).
fn fetch_baked_material(
    kind: u32,
    idx: u32,
    p: vec3<f32>,
    brick_idx: u32,
    level: u32,
    hit_local_frac: vec3<f32>,
) -> MaterialPbr {
    let base = body_material_base(kind, idx);
    var use_brick = brick_idx;
    var local_frac = clamp(hit_local_frac, vec3<f32>(0.0), vec3<f32>(1.0));
    if (level < CLIPMAP_LEVELS) {
        let lmeta = level_metas[level];
        let s_l = lmeta.rel_origin_voxel.w;
        let b_l = s_l * 8.0;
        let rel = p - lmeta.rel_origin_voxel.xyz;
        if (all(rel >= vec3<f32>(0.0)) && all(rel < vec3<f32>(b_l * 32.0))) {
            let cell = vec3<u32>(floor(rel / b_l));
            let t_xyz = (cell + lmeta.origin_mod.xyz) & vec3<u32>(31u);
            let ptr = pointer_grids[level * GRID_SLOTS_PER_LEVEL + t_xyz.z * 1024u + t_xyz.y * 32u + t_xyz.x];
            if (ptr >= GPU_CELL_BRICK_OFFSET) {
                use_brick = ptr - GPU_CELL_BRICK_OFFSET;
                local_frac = clamp((rel - vec3<f32>(cell) * b_l) / b_l, vec3<f32>(0.0), vec3<f32>(1.0));
            }
        }
    }
    let mat_id = sample_brick_mat_id(use_brick, local_frac);
    return materials[base + mat_id];
}

/// Converts analytical SurfaceMat into MaterialPbr ONLY for far-orbit hits beyond populated clipmaps.
fn material_from_surface_mat(sm: SurfaceMat) -> MaterialPbr {
    return MaterialPbr(
        vec4<f32>(sm.albedo, 0.0),
        vec4<f32>(sm.roughness, sm.spec_strength, 1.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, sm.is_water, select(0.0, 0.55, sm.roughness > 0.88), 0.0),
    );
}

/// Samples level k seamlessly across brick boundaries; falls back to exact SDF if neighbor cell isn't a brick.
fn sample_level_or_exact(kind: u32, idx: u32, level: u32, p: vec3<f32>, voxel_spacing: f32) -> f32 {
    if (level < CLIPMAP_LEVELS) {
        let lmeta = level_metas[level];
        let s_l = lmeta.rel_origin_voxel.w;
        let b_l = s_l * 8.0;
        let rel = p - lmeta.rel_origin_voxel.xyz;
        if (all(rel >= vec3<f32>(0.0)) && all(rel < vec3<f32>(b_l * 32.0))) {
            let cell = vec3<u32>(floor(rel / b_l));
            let t_xyz = (cell + lmeta.origin_mod.xyz) & vec3<u32>(31u);
            let ptr = pointer_grids[level * GRID_SLOTS_PER_LEVEL + t_xyz.z * 1024u + t_xyz.y * 32u + t_xyz.x];
            if (ptr >= GPU_CELL_BRICK_OFFSET) {
                let local_frac = (rel - vec3<f32>(cell) * b_l) / b_l;
                return sample_brick_sdf(ptr - GPU_CELL_BRICK_OFFSET, local_frac, s_l);
            }
        }
    }
    return eval_target_body(kind, idx, p, voxel_spacing);
}

/// Exact ray distance to exit a brick cell [0, brick_size]^3 from local_in_cell along rd.
/// Initialized to 1e30 so diagonal exits up to sqrt(3) * brick_size are never capped.
fn cell_exit_distance(local_in_cell: vec3<f32>, rd: vec3<f32>, brick_size: f32) -> f32 {
    var t_exit: f32 = 1e30;
    if (abs(rd.x) > 1e-6) {
        let plane = select(0.0, brick_size, rd.x > 0.0);
        t_exit = min(t_exit, (plane - local_in_cell.x) / rd.x);
    }
    if (abs(rd.y) > 1e-6) {
        let plane = select(0.0, brick_size, rd.y > 0.0);
        t_exit = min(t_exit, (plane - local_in_cell.y) / rd.y);
    }
    if (abs(rd.z) > 1e-6) {
        let plane = select(0.0, brick_size, rd.z > 0.0);
        t_exit = min(t_exit, (plane - local_in_cell.z) / rd.z);
    }
    return max(t_exit, 0.0);
}

/// Evaluates terrain + ocean SDF (skipping micro prop loops) for fast shadow/AO analytical fallback.
fn eval_target_terrain_only(kind: u32, idx: u32, p: vec3<f32>, voxel_spacing: f32) -> f32 {
    var b: BodyGpu;
    if (kind == 1u) { b = planets[idx]; } else { b = moons[idx]; }
    var sph_delta: f32 = 0.0;
    var d_sphere: f32;
    if (b.ridge_dist.w < 1.5e9) {
        sph_delta = precise_sphere_delta(b, p);
        d_sphere = b.radial_up_shell.w + sph_delta;
    } else {
        d_sphere = length(p - b.rel_pos_radius.xyz) - b.rel_pos_radius.w;
    }
    return evaluate_single_body_terrain_only(b, p, d_sphere, sph_delta, voxel_spacing);
}

/// Evaluates the procedural SDF of a specific body (kind 1 = planet, 2 = moon).
fn eval_target_body(kind: u32, idx: u32, p: vec3<f32>, voxel_spacing: f32) -> f32 {
    var b: BodyGpu;
    if (kind == 1u) { b = planets[idx]; } else { b = moons[idx]; }
    return evaluate_single_body_sdf(b, p, voxel_spacing);
}

fn eval_target_sph_pair(kind: u32, idx: u32, p: vec3<f32>) -> vec2<f32> {
    var b: BodyGpu;
    if (kind == 1u) { b = planets[idx]; } else { b = moons[idx]; }
    if (b.ridge_dist.w < 1.5e9) {
        let delta = precise_sphere_delta(b, p);
        return vec2<f32>(b.radial_up_shell.w + delta, delta);
    }
    return vec2<f32>(length(p - b.rel_pos_radius.xyz) - b.rel_pos_radius.w, 0.0);
}

fn eval_target_body_at_sph(kind: u32, idx: u32, p: vec3<f32>, sph_pair: vec2<f32>, voxel_spacing: f32) -> f32 {
    var b: BodyGpu;
    if (kind == 1u) { b = planets[idx]; } else { b = moons[idx]; }
    return evaluate_single_body_sdf_at_sph(b, p, sph_pair.x, sph_pair.y, voxel_spacing);
}

fn safe_normalize_or(g: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(g, g);
    if (l2 > 1e-18) {
        return g * inverseSqrt(l2);
    }
    let f2 = dot(fallback, fallback);
    if (f2 > 1e-18) {
        return fallback * inverseSqrt(f2);
    }
    return vec3<f32>(0.0, 1.0, 0.0);
}

/// 4-tap tetrahedron normal on active brick atlas (fast interior path + NaN-proof fallback).
fn estimate_normal(
    kind: u32,
    idx: u32,
    p: vec3<f32>,
    voxel_spacing: f32,
    hit_brick_idx: u32,
    hit_level: u32,
) -> vec3<f32> {
    let k1 = vec3<f32>(1.0, -1.0, -1.0);
    let k2 = vec3<f32>(-1.0, -1.0, 1.0);
    let k3 = vec3<f32>(-1.0, 1.0, -1.0);
    let k4 = vec3<f32>(1.0, 1.0, 1.0);
    let body_center = select(moons[idx].rel_pos_radius.xyz, planets[idx].rel_pos_radius.xyz, kind == 1u);
    let radial_fb = p - body_center;

    if (hit_brick_idx < ATLAS_MAX_BRICKS && hit_level < CLIPMAP_LEVELS) {
        let lmeta = level_metas[hit_level];
        let s_l = lmeta.rel_origin_voxel.w;
        let b_l = s_l * 8.0;
        let local_frac = fract((p - lmeta.rel_origin_voxel.xyz) / b_l);
        // 0.95 voxels averages across a full texel interval so 8-bit trilinear kinks never stripe smooth slopes.
        let h_frac = 0.95 / 8.0;
        if (all(local_frac > vec3<f32>(0.125)) && all(local_frac < vec3<f32>(0.875))) {
            let d1 = sample_brick_sdf(hit_brick_idx, local_frac + k1 * h_frac, s_l);
            let d2 = sample_brick_sdf(hit_brick_idx, local_frac + k2 * h_frac, s_l);
            let d3 = sample_brick_sdf(hit_brick_idx, local_frac + k3 * h_frac, s_l);
            let d4 = sample_brick_sdf(hit_brick_idx, local_frac + k4 * h_frac, s_l);
            let g = k1 * d1 + k2 * d2 + k3 * d3 + k4 * d4;
            if (dot(g, g) > 1e-12) {
                return normalize(g);
            }
        } else {
            let h = s_l * 0.95;
            let dirs = array<vec3<f32>, 4>(k1, k2, k3, k4);
            var g = vec3<f32>(0.0);
            for (var ti: u32 = 0u; ti < 4u; ti = ti + 1u) {
                g = g + dirs[ti] * sample_level_or_exact(kind, idx, hit_level, p + dirs[ti] * h, s_l);
            }
            if (dot(g, g) > 1e-12) {
                return normalize(g);
            }
        }
    }

    let eps = max(0.0005, voxel_spacing * 0.45);
    let dirs = array<vec3<f32>, 4>(k1, k2, k3, k4);
    var grad = vec3<f32>(0.0);
    for (var ti: u32 = 0u; ti < 4u; ti = ti + 1u) {
        grad = grad + dirs[ti] * eval_target_body(kind, idx, p + dirs[ti] * eps, voxel_spacing);
    }
    return safe_normalize_or(grad, radial_fb);
}

struct SecondaryHit {
    hit: bool,
    t: f32,
    mat_id: u32,
    normal: vec3<f32>,
};

/// Fast 4-tap intra-brick gradient normal for secondary reflection & GI hits.
fn estimate_brick_normal_fast(brick_idx: u32, local_frac: vec3<f32>, s_l: f32, fallback: vec3<f32>) -> vec3<f32> {
    let k1 = vec3<f32>(1.0, -1.0, -1.0);
    let k2 = vec3<f32>(-1.0, -1.0, 1.0);
    let k3 = vec3<f32>(-1.0, 1.0, -1.0);
    let k4 = vec3<f32>(1.0, 1.0, 1.0);
    let h_frac = 0.95 / 8.0;
    let d1 = sample_brick_sdf(brick_idx, local_frac + k1 * h_frac, s_l);
    let d2 = sample_brick_sdf(brick_idx, local_frac + k2 * h_frac, s_l);
    let d3 = sample_brick_sdf(brick_idx, local_frac + k3 * h_frac, s_l);
    let d4 = sample_brick_sdf(brick_idx, local_frac + k4 * h_frac, s_l);
    return safe_normalize_or(k1 * d1 + k2 * d2 + k3 * d3 + k4 * d4, fallback);
}

/// Unified clipmap secondary ray tracer (empty-cell DDA + inner-brick mini-march + baked mat_id).
/// Powers both specular reflections (`fast_gi = false`) and ultra-fast 1-bounce GI (`fast_gi = true`).
fn trace_clipmap_secondary(
    origin: vec3<f32>,
    dir: vec3<f32>,
    start_t: f32,
    max_t: f32,
    start_voxel: f32,
    cone_slope: f32,
    max_iters: u32,
    self_kind: u32,
    self_idx: u32,
    fast_gi: bool,
) -> SecondaryHit {
    let occ_lo = frame.occupancy.x;
    let occ_hi = frame.occupancy.y;
    let body_center = select(moons[self_idx].rel_pos_radius.xyz, planets[self_idx].rel_pos_radius.xyz, self_kind == 1u);
    let dda_cap = select(12u, 8u, fast_gi);
    let brick_cap = select(6u, 4u, fast_gi);
    var t = start_t;

    for (var iter: u32 = 0u; iter < max_iters; iter = iter + 1u) {
        if (t > max_t) {
            break;
        }
        let p = origin + dir * t;
        let sample_s = max(start_voxel, t * cone_slope);
        let cheb = max(abs(p.x), max(abs(p.y), abs(p.z)));
        let min_s = max(sample_s, cheb * (1.0 / 136.0));
        let desired_l = u32(clamp(floor(log2(max(min_s, 0.001) * 1000.0)), 0.0, 53.0));

        var k = next_populated_level(occ_lo, occ_hi, desired_l);
        var handled = false;
        while (k < CLIPMAP_LEVELS) {
            let lmeta = level_metas[k];
            let s_l = lmeta.rel_origin_voxel.w;
            let b_l = s_l * 8.0;
            let grid_span = b_l * 32.0;
            let rel = p - lmeta.rel_origin_voxel.xyz;
            if (all(rel >= vec3<f32>(0.0)) && all(rel < vec3<f32>(grid_span))) {
                let cell = vec3<u32>(floor(rel / b_l));
                let t_xyz = (cell + lmeta.origin_mod.xyz) & vec3<u32>(31u);
                let slot = k * GRID_SLOTS_PER_LEVEL + t_xyz.z * 1024u + t_xyz.y * 32u + t_xyz.x;
                let ptr = pointer_grids[slot];
                if (ptr == GPU_CELL_EMPTY) {
                    var t_cur = t;
                    for (var dda: u32 = 0u; dda < dda_cap; dda = dda + 1u) {
                        let rel_c = (origin + dir * t_cur) - lmeta.rel_origin_voxel.xyz;
                        if (any(rel_c < vec3<f32>(0.0)) || any(rel_c >= vec3<f32>(grid_span))) {
                            break;
                        }
                        let cell_c = vec3<u32>(floor(rel_c / b_l));
                        let tc = (cell_c + lmeta.origin_mod.xyz) & vec3<u32>(31u);
                        let sc = k * GRID_SLOTS_PER_LEVEL + tc.z * 1024u + tc.y * 32u + tc.x;
                        if (pointer_grids[sc] != GPU_CELL_EMPTY) {
                            break;
                        }
                        let local_in_cell = rel_c - vec3<f32>(cell_c) * b_l;
                        t_cur = t_cur + cell_exit_distance(local_in_cell, dir, b_l) + max(s_l * 0.08, 1e-4);
                        if (t_cur > max_t) {
                            break;
                        }
                    }
                    t = t_cur;
                    handled = true;
                    break;
                } else if (s_l <= sample_s * 12.0) {
                    if (ptr >= GPU_CELL_BRICK_OFFSET) {
                        let brick_idx = ptr - GPU_CELL_BRICK_OFFSET;
                        let cell_min = lmeta.rel_origin_voxel.xyz + vec3<f32>(cell) * b_l;
                        let inv_bl = 1.0 / b_l;
                        var t_b = t;
                        for (var bs: u32 = 0u; bs < brick_cap; bs = bs + 1u) {
                            let pb = origin + dir * t_b;
                            let local_frac = (pb - cell_min) * inv_bl;
                            if (any(local_frac < vec3<f32>(0.0)) || any(local_frac >= vec3<f32>(1.0))) {
                                break;
                            }
                            let d = sample_brick_sdf(brick_idx, local_frac, s_l);
                            let hit_eps = select(max(s_l * 0.22, start_voxel * 0.35), s_l * 0.12, fast_gi);
                            if (d <= hit_eps) {
                                let mat_id = sample_brick_mat_id(brick_idx, local_frac);
                                var hit_n = safe_normalize_or(pb - body_center, -dir);
                                if (!fast_gi) {
                                    hit_n = estimate_brick_normal_fast(brick_idx, local_frac, s_l, hit_n);
                                }
                                return SecondaryHit(true, t_b, mat_id, hit_n);
                            }
                            let max_cell_step = cell_exit_distance(local_frac * b_l, dir, b_l) + max(s_l * 0.08, 1e-4);
                            let step_d = max(d * 0.88, max(s_l * 0.45, start_voxel * 0.55));
                            if (step_d >= max_cell_step) {
                                t_b = t_b + max_cell_step;
                                break;
                            }
                            t_b = t_b + step_d;
                            if (t_b > max_t) {
                                break;
                            }
                        }
                        t = t_b;
                        handled = true;
                        break;
                    } else if (ptr == GPU_CELL_SOLID && !fast_gi) {
                        let hit_n = safe_normalize_or(p - body_center, -dir);
                        return SecondaryHit(true, t, 0u, hit_n);
                    }
                }
            }
            k = next_populated_level(occ_lo, occ_hi, k + 1u);
        }

        if (!handled) {
            break;
        }
    }

    return SecondaryHit(false, max_t, 0u, vec3<f32>(0.0, 1.0, 0.0));
}

/// Secondary shadow ray toward dominant star through clipmap hierarchy (12-step empty DDA + 4-step inner-brick + baked opacity).
fn trace_shadow(
    origin: vec3<f32>,
    light_dir: vec3<f32>,
    star_dist: f32,
    self_kind: u32,
    self_idx: u32,
    base_eps: f32,
) -> f32 {
    // 1. Analytical eclipse check against other planets and moons
    for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
        if (self_kind == 1u && i == self_idx) {
            continue;
        }
        let b = planets[i];
        let hit = ray_sphere_intersect(b.rel_pos_radius.xyz - origin, b.rel_pos_radius.w, light_dir);
        if (hit.y > 0.0 && hit.x < star_dist) {
            return 0.03;
        }
    }
    for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
        if (self_kind == 2u && i == self_idx) {
            continue;
        }
        let b = moons[i];
        let hit = ray_sphere_intersect(b.rel_pos_radius.xyz - origin, b.rel_pos_radius.w, light_dir);
        if (hit.y > 0.0 && hit.x < star_dist) {
            return 0.03;
        }
    }

    // 2. Smooth fade-out of terrain self-shadows at orbital altitudes (no hard pop)
    let shadow_fade = 1.0 - smoothstep(140.0, 260.0, base_eps);
    if (shadow_fade <= 0.001) {
        return 1.0;
    }

    var shade: f32 = 1.0;
    var t: f32 = max(base_eps * 6.0, 0.025);
    let max_t = min(star_dist, max(base_eps * 150.0, 1400.0));
    let occ_lo = frame.occupancy.x;
    let occ_hi = frame.occupancy.y;
    let palette_base = body_material_base(self_kind, self_idx);
    var analytic_steps: u32 = 0u;
    var translucent_hits: u32 = 0u;

    for (var step: u32 = 0u; step < 10u; step = step + 1u) {
        if (t > max_t || shade <= 0.045) {
            break;
        }
        let p = origin + light_dir * t;
        let sample_s = max(base_eps * 1.5, t * 0.065);
        let cheb = max(abs(p.x), max(abs(p.y), abs(p.z)));
        let min_s = max(sample_s, cheb * (1.0 / 136.0));
        let desired_l = u32(clamp(floor(log2(max(min_s, 0.001) * 1000.0)), 0.0, 53.0));

        var handled = false;
        var k = next_populated_level(occ_lo, occ_hi, desired_l);
        while (k < CLIPMAP_LEVELS) {
            let lmeta = level_metas[k];
            let s_l = lmeta.rel_origin_voxel.w;
            let b_l = s_l * 8.0;
            let grid_span = b_l * 32.0;
            let rel = p - lmeta.rel_origin_voxel.xyz;
            if (all(rel >= vec3<f32>(0.0)) && all(rel < vec3<f32>(grid_span))) {
                let cell = vec3<u32>(floor(rel / b_l));
                let t_xyz = (cell + lmeta.origin_mod.xyz) & vec3<u32>(31u);
                let slot = k * GRID_SLOTS_PER_LEVEL + t_xyz.z * 1024u + t_xyz.y * 32u + t_xyz.x;
                let ptr = pointer_grids[slot];
                if (ptr == GPU_CELL_EMPTY) {
                    var t_cur = t;
                    for (var dda: u32 = 0u; dda < 12u; dda = dda + 1u) {
                        let rel_c = (origin + light_dir * t_cur) - lmeta.rel_origin_voxel.xyz;
                        if (any(rel_c < vec3<f32>(0.0)) || any(rel_c >= vec3<f32>(grid_span))) {
                            break;
                        }
                        let cell_c = vec3<u32>(floor(rel_c / b_l));
                        let tc = (cell_c + lmeta.origin_mod.xyz) & vec3<u32>(31u);
                        let sc = k * GRID_SLOTS_PER_LEVEL + tc.z * 1024u + tc.y * 32u + tc.x;
                        if (pointer_grids[sc] != GPU_CELL_EMPTY) {
                            break;
                        }
                        let local_in_cell = rel_c - vec3<f32>(cell_c) * b_l;
                        t_cur = t_cur + max(cell_exit_distance(local_in_cell, light_dir, b_l) + max(s_l * 0.08, 1e-4), base_eps * 3.0);
                        if (t_cur > max_t) {
                            break;
                        }
                    }
                    t = t_cur;
                    handled = true;
                    break;
                } else if (s_l <= sample_s * 8.0) {
                    if (ptr >= GPU_CELL_BRICK_OFFSET) {
                        let brick_idx = ptr - GPU_CELL_BRICK_OFFSET;
                        let cell_min = lmeta.rel_origin_voxel.xyz + vec3<f32>(cell) * b_l;
                        let inv_bl = 1.0 / b_l;
                        var t_b = t;
                        for (var bs: u32 = 0u; bs < 4u; bs = bs + 1u) {
                            let local_frac = ((origin + light_dir * t_b) - cell_min) * inv_bl;
                            if (any(local_frac < vec3<f32>(0.0)) || any(local_frac >= vec3<f32>(1.0))) {
                                break;
                            }
                            let d = sample_brick_sdf(brick_idx, local_frac, s_l);
                            if (d < -s_l * 0.04) {
                                let mat_id = sample_brick_mat_id(brick_idx, local_frac);
                                let opac = materials[palette_base + mat_id].rough_spec_opac_aniso.z;
                                if (opac >= 0.94) {
                                    return mix(1.0, 0.04, shadow_fade);
                                }
                                shade = max(0.04, shade * (1.0 - opac * 0.72));
                                translucent_hits = translucent_hits + 1u;
                                if (translucent_hits >= 2u || shade <= 0.045) {
                                    return mix(1.0, shade, shadow_fade);
                                }
                                t_b = t_b + max(s_l * 2.2, base_eps * 4.0);
                                if (t_b > max_t) {
                                    break;
                                }
                                continue;
                            }
                            shade = min(shade, clamp(8.0 * max(d, 0.0) / t_b, 0.04, 1.0));
                            let max_cell_step = cell_exit_distance(local_frac * b_l, light_dir, b_l) + max(s_l * 0.12, 1e-4);
                            let min_progress = max(s_l * 0.65, base_eps * 3.0);
                            let step_d = max(d * 0.90, min_progress);
                            if (step_d >= max_cell_step) {
                                t_b = t_b + max(max_cell_step, min_progress);
                                break;
                            }
                            t_b = t_b + step_d;
                            if (t_b > max_t) {
                                break;
                            }
                        }
                        t = t_b;
                        handled = true;
                        break;
                    } else if (ptr == GPU_CELL_SOLID) {
                        break;
                    }
                }
            }
            k = next_populated_level(occ_lo, occ_hi, k + 1u);
        }

        if (!handled) {
            if (analytic_steps >= 2u || t > base_eps * 90.0) {
                break;
            }
            analytic_steps = analytic_steps + 1u;
            let d = eval_target_terrain_only(self_kind, self_idx, p, sample_s);
            if (d < 0.0) {
                return mix(1.0, 0.04, shadow_fade);
            }
            shade = min(shade, clamp(8.0 * d / t, 0.04, 1.0));
            if (t + d > max_t) {
                break;
            }
            t = t + max(d * 0.92, base_eps * 4.5);
        }
    }

    return mix(1.0, shade, shadow_fade);
}

/// Pure clipmap brick sample for fast AO (returns `default_d` if outside populated brick, zero brick-boundary seams).
fn sample_clipmap_ao_tap(level: u32, p: vec3<f32>, default_d: f32) -> f32 {
    if (level >= CLIPMAP_LEVELS) {
        return default_d;
    }
    let lmeta = level_metas[level];
    let s_l = lmeta.rel_origin_voxel.w;
    let b_l = s_l * 8.0;
    let rel = p - lmeta.rel_origin_voxel.xyz;
    if (all(rel >= vec3<f32>(0.0)) && all(rel < vec3<f32>(b_l * 32.0))) {
        let cell = vec3<u32>(floor(rel / b_l));
        let t_xyz = (cell + lmeta.origin_mod.xyz) & vec3<u32>(31u);
        let ptr = pointer_grids[level * GRID_SLOTS_PER_LEVEL + t_xyz.z * 1024u + t_xyz.y * 32u + t_xyz.x];
        if (ptr >= GPU_CELL_BRICK_OFFSET) {
            let local_frac = (rel - vec3<f32>(cell) * b_l) / b_l;
            return clamp(sample_brick_sdf(ptr - GPU_CELL_BRICK_OFFSET, local_frac, s_l), 0.0, default_d);
        } else if (ptr == GPU_CELL_SOLID) {
            return default_d * 0.40;
        }
    }
    return default_d;
}

/// 2-tap pure-clipmap SDF ambient occlusion for crisp contact grounding without brick-edge discontinuities.
fn compute_sdf_ao(
    p: vec3<f32>,
    n: vec3<f32>,
    scale: f32,
    hit_level: u32,
) -> f32 {
    let ao_fade = 1.0 - smoothstep(110.0, 210.0, scale);
    if (ao_fade <= 0.001 || hit_level >= CLIPMAP_LEVELS) {
        return 1.0;
    }
    let h1 = max(scale * 3.0, 0.012);
    let h2 = max(scale * 9.0, 0.050);
    let d1 = sample_clipmap_ao_tap(hit_level, p + n * h1, h1);
    let l2 = min(hit_level + 1u, CLIPMAP_LEVELS - 1u);
    let d2 = sample_clipmap_ao_tap(hit_level, p + n * h2, sample_clipmap_ao_tap(l2, p + n * h2, h2));
    let occ = 0.60 * max(0.0, (h1 - d1) / h1) + 0.34 * max(0.0, (h2 - d2) / h2);
    let ao_raw = clamp(1.0 - occ * 0.84, 0.20, 1.0);
    return mix(1.0, ao_raw, ao_fade);
}

/// Fast analytical sky radiance along a secondary reflection or GI ray when it escapes clipmaps.
fn eval_secondary_sky(dir: vec3<f32>, r_up: vec3<f32>, sun_dir: vec3<f32>, sun_rad: vec3<f32>, body: BodyGpu) -> vec3<f32> {
    let dens = clamp(body.atmo_col_dens.w, 0.0, 1.4);
    let day = smoothstep(-0.18, 0.35, dot(r_up, sun_dir));
    let elev = clamp(dot(dir, r_up), 0.0, 1.0);
    let horizon = pow(1.0 - elev, 2.5);
    let atmo_rgb = body.atmo_col_dens.rgb;
    let sky_base = mix(atmo_rgb * 0.52, mix(atmo_rgb, vec3<f32>(0.90, 0.94, 1.0), 0.35), horizon);
    let mu = max(dot(dir, sun_dir), 0.0);
    let sun_glow = sun_rad * (pow(mu, 18.0) * 0.25 + pow(mu, 96.0) * 0.90);
    return (sky_base * sun_rad * 0.42 + sun_glow) * (dens * day) + vec3<f32>(0.008, 0.011, 0.018);
}

/// Anisotropic GGX microfacet specular BRDF with Schlick Fresnel.
fn eval_aniso_ggx(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    t_dir: vec3<f32>,
    b_dir: vec3<f32>,
    roughness: f32,
    anisotropy: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    let ndotv = max(dot(n, v), 1e-4);
    if (ndotl <= 1e-4) {
        return vec3<f32>(0.0);
    }
    let h = normalize(l + v);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    let alpha = max(roughness * roughness, 0.003);
    let aspect_a = sqrt(max(1.0 - abs(anisotropy) * 0.88, 0.12));
    var ax = max(alpha / aspect_a, 0.003);
    var ay = max(alpha * aspect_a, 0.003);
    if (anisotropy < 0.0) {
        let tmp = ax;
        ax = ay;
        ay = tmp;
    }

    let tdoth = dot(t_dir, h);
    let bdoth = dot(b_dir, h);
    let denom = (tdoth * tdoth) / (ax * ax) + (bdoth * bdoth) / (ay * ay) + ndoth * ndoth;
    let d_term = 1.0 / (3.14159265 * ax * ay * max(denom * denom, 1e-6));

    // Fast Smith-GGX height-correlated visibility approximation
    let a2 = alpha * alpha;
    let vis_l = ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    let vis_v = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2);
    let vis = 0.5 / max(vis_l + vis_v, 1e-4);

    let f_schlick = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vdoth, 5.0);
    return f_schlick * (d_term * vis * ndotl);
}

/// Analytical Rayleigh + Mie atmosphere scattering (sky dome, orbital limb glow & aerial perspective).
/// Evaluated ONCE per pixel after raymarching (<0.3ms GPU cost) for any planet/moon with atmo_density > 0.
fn apply_atmosphere_body(
    base_col: vec3<f32>,
    rd: vec3<f32>,
    hit_t: f32,
    hit_surface: bool,
    b: BodyGpu,
) -> vec3<f32> {
    let dens = b.atmo_col_dens.w;
    let atmo_h = b.ice_col_pad.w;
    if (dens <= 0.01 || atmo_h <= 1.0) {
        return base_col;
    }
    let rad = b.rel_pos_radius.w;
    let r_atmo = rad + atmo_h;
    let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, r_atmo, rd);
    if (hit.y <= 0.0) {
        return base_col;
    }
    let t0 = max(0.0, hit.x);
    let t1 = select(hit.y, min(hit.y, hit_t), hit_surface);
    if (t1 <= t0) {
        return base_col;
    }

    // Dominant star direction & color for sunlit sky / sunset terminator / limb glow
    var star_dir = vec3<f32>(0.0, 1.0, 0.0);
    var star_col = vec3<f32>(1.0, 0.96, 0.88);
    if (frame.counts.x > 0u) {
        let s = stars[0];
        let mid_p = rd * (0.5 * (t0 + t1));
        star_dir = normalize(s.rel_pos_radius.xyz - mid_p);
        star_col = s.color_lum.rgb * clamp(s.color_lum.w, 0.7, 1.8);
    }

    let seg_len = t1 - t0;
    let h_scale = max(atmo_h * 0.24, 1.0);
    let dt = seg_len / 3.0;
    var optical: f32 = 0.0;
    var sun_acc: f32 = 0.0;
    var sunset_acc: f32 = 0.0;
    let cam_dist = b.ridge_dist.w;
    let use_prec = cam_dist < rad * 1.25 && t1 < rad * 0.25;

    for (var i: u32 = 0u; i < 3u; i = i + 1u) {
        let ts = t0 + (f32(i) + 0.5) * dt;
        let ps = rd * ts;
        var alt: f32;
        var up: vec3<f32>;
        if (use_prec) {
            alt = b.radial_up_shell.w + precise_sphere_delta(b, ps);
            up = b.radial_up_shell.xyz;
        } else {
            let v = ps - b.rel_pos_radius.xyz;
            let vl = max(length(v), 1.0);
            alt = vl - rad;
            up = v / vl;
        }
        let d_alt = exp(-max(alt, 0.0) / h_scale);
        let ndotl = dot(up, star_dir);
        let day = smoothstep(-0.22, 0.35, ndotl);
        let sunset = exp(-abs(ndotl - 0.04) * 5.5);
        optical = optical + d_alt;
        sun_acc = sun_acc + d_alt * day;
        sunset_acc = sunset_acc + d_alt * sunset;
    }

    // Scale optical depth smoothly relative to scale height so foreground stays crisp & distant hills fade into sky
    let norm_opt = (optical * dt / max(h_scale * 3.4, 1.0)) * dens;
    let sun_frac = sun_acc / max(optical, 1e-5);
    let sunset_frac = sunset_acc / max(optical, 1e-5);

    let mu = max(dot(rd, star_dir), 0.0);
    let mie = pow(mu, 10.0) * 0.48 + pow(mu, 48.0) * 0.80;
    let atmo_rgb = b.atmo_col_dens.rgb;
    let sunset_rgb = vec3<f32>(0.95, 0.44, 0.18);
    let sky_tint = mix(atmo_rgb, sunset_rgb, clamp(sunset_frac * 0.62, 0.0, 0.65));

    let scatter_amt = 1.0 - exp(-norm_opt * 0.95);
    let transmittance = exp(-norm_opt * select(0.55, 0.34, hit_surface));
    let inscatter = (sky_tint * (0.72 + 0.24 * mu) + star_col * mie * 0.42) * star_col * (sun_frac * scatter_amt);
    // Subtle night-side airglow so dark skies stay rich
    let night_glow = atmo_rgb * (0.015 * scatter_amt * (1.0 - sun_frac));
    return base_col * transmittance + inscatter + night_glow;
}

fn apply_scene_atmosphere(base_col: vec3<f32>, rd: vec3<f32>, hit_t: f32, hit_surface: bool) -> vec3<f32> {
    var col = base_col;
    // Apply atmosphere for the closest atmospheric planet/moon whose shell intersects this ray
    var best_dist: f32 = 1e30;
    var best_kind: u32 = 0u;
    var best_idx: u32 = 0u;
    for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
        let b = planets[i];
        if (b.atmo_col_dens.w <= 0.01) { continue; }
        let r_atmo = b.rel_pos_radius.w + b.ice_col_pad.w;
        if ((2.0 * r_atmo) / max(b.ridge_dist.w, 1.0) < 0.75 * frame.pixel_angle_res_time.x) { continue; }
        let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, r_atmo, rd);
        if (hit.y > 0.0 && hit.x < best_dist) {
            best_dist = max(0.0, hit.x);
            best_kind = 1u;
            best_idx = i;
        }
    }
    for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
        let b = moons[i];
        if (b.atmo_col_dens.w <= 0.01) { continue; }
        let r_atmo = b.rel_pos_radius.w + b.ice_col_pad.w;
        if ((2.0 * r_atmo) / max(b.ridge_dist.w, 1.0) < 0.75 * frame.pixel_angle_res_time.x) { continue; }
        let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, r_atmo, rd);
        if (hit.y > 0.0 && hit.x < best_dist) {
            best_dist = max(0.0, hit.x);
            best_kind = 2u;
            best_idx = i;
        }
    }
    if (best_kind == 1u) {
        col = apply_atmosphere_body(col, rd, hit_t, hit_surface, planets[best_idx]);
    } else if (best_kind == 2u) {
        col = apply_atmosphere_body(col, rd, hit_t, hit_surface, moons[best_idx]);
    }
    return col;
}

/// Subtle deterministic pinpoint starfield backdrop (circular stars, no blocky grid squares).
fn deep_space_backdrop(rd: vec3<f32>) -> vec3<f32> {
    let scaled = rd * 260.0;
    let cell = floor(scaled);
    let local = scaled - cell;
    let h = hash3(i32(cell.x), i32(cell.y), i32(cell.z), 4242u);
    if (h > 0.992) {
        let jx = hash3(i32(cell.x), i32(cell.y), i32(cell.z), 9137u);
        let jy = hash3(i32(cell.x), i32(cell.y), i32(cell.z), 6211u);
        let jz = hash3(i32(cell.x), i32(cell.y), i32(cell.z), 3571u);
        let center = vec3<f32>(0.25 + 0.5 * jx, 0.25 + 0.5 * jy, 0.25 + 0.5 * jz);
        let dist2 = dot(local - center, local - center);
        let spot = exp(-dist2 * 38.0);
        let b = (h - 0.992) / 0.008;
        let tint = vec3<f32>(0.84 + 0.16 * jx, 0.89, 0.95 + 0.05 * jy);
        return tint * (b * b * spot * 0.32);
    }
    return vec3<f32>(0.0012, 0.0016, 0.0028);
}

/// Quarter-resolution conservative cone-marching depth pre-pass (1/16th pixel count, R32Float).
/// Outputs a mathematically safe starting distance `t_safe` (or `1e20` for verified clear sky across all bodies).
@fragment
fn fs_prepass(in: VsOut) -> @location(0) f32 {
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let tan_half_fov = frame.cam_right_tan_half_fov.w;
    let aspect = frame.cam_up_aspect.w;
    let rd = normalize(
        frame.cam_fwd_player_scale.xyz
        + frame.cam_right_tan_half_fov.xyz * (ndc.x * aspect * tan_half_fov)
        + frame.cam_up_aspect.xyz * (ndc.y * tan_half_fov)
    );

    let pixel_angle = frame.pixel_angle_res_time.x;
    let pixel_angle_q = pixel_angle * 4.0;
    // Half-diagonal of a 4x4 pixel tile is 2.83 * pixel_angle; 3.6x guarantees overlapping cones with zero gaps!
    let cone_slope = pixel_angle * 3.6;
    let occ_lo = frame.occupancy.x;
    let occ_hi = frame.occupancy.y;

    var skip_mask_planets: u32 = 0u;
    var skip_mask_moons: u32 = 0u;
    var best_safe_t: f32 = 1e20;

    for (var attempt: u32 = 0u; attempt < 3u; attempt = attempt + 1u) {
        var best_kind: u32 = 0u;
        var best_idx: u32 = 0u;
        var t_enter: f32 = best_safe_t;
        var t_exit: f32 = -1.0;

        for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
            if ((skip_mask_planets & (1u << i)) != 0u) { continue; }
            let b = planets[i];
            if ((2.0 * b.rel_pos_radius.w) / max(b.ridge_dist.w, 1.0) < 0.75 * pixel_angle) { continue; }
            let base_r = b.rel_pos_radius.w + b.cam_frac_1m.w * 1.05 + 16.0;
            let cone_pad = b.ridge_dist.w * cone_slope * 1.5;
            let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, base_r + cone_pad, rd);
            if (hit.y > 0.0) {
                let t0 = max(0.0, hit.x);
                if (t0 < t_enter) {
                    // Sub-cone distant body: bail conservatively so full-res marches it directly
                    if (base_r <= b.ridge_dist.w * cone_slope * 2.0) {
                        return 0.0;
                    }
                    t_enter = t0;
                    t_exit = hit.y;
                    best_kind = 1u;
                    best_idx = i;
                }
            }
        }
        for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
            if ((skip_mask_moons & (1u << i)) != 0u) { continue; }
            let b = moons[i];
            if ((2.0 * b.rel_pos_radius.w) / max(b.ridge_dist.w, 1.0) < 0.75 * pixel_angle) { continue; }
            let base_r = b.rel_pos_radius.w + b.cam_frac_1m.w * 1.05 + 16.0;
            let cone_pad = b.ridge_dist.w * cone_slope * 1.5;
            let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, base_r + cone_pad, rd);
            if (hit.y > 0.0) {
                let t0 = max(0.0, hit.x);
                if (t0 < t_enter) {
                    if (base_r <= b.ridge_dist.w * cone_slope * 2.0) {
                        return 0.0;
                    }
                    t_enter = t0;
                    t_exit = hit.y;
                    best_kind = 2u;
                    best_idx = i;
                }
            }
        }

        if (best_kind == 0u) {
            break;
        }
        if (best_kind == 1u) {
            skip_mask_planets = skip_mask_planets | (1u << best_idx);
        } else {
            skip_mask_moons = skip_mask_moons | (1u << best_idx);
        }

        let body_center = select(moons[best_idx].rel_pos_radius.xyz, planets[best_idx].rel_pos_radius.xyz, best_kind == 1u);
        let max_h = select(moons[best_idx].cam_frac_1m.w, planets[best_idx].cam_frac_1m.w, best_kind == 1u);
        let max_shell = max_h * 1.05 + 16.0;
        let t_limit = min(t_exit, best_safe_t);
        var t = t_enter;
        var cost: u32 = 0u;
        var body_hit = false;
        var escaped = false;

        for (var iter: u32 = 0u; iter < 140u; iter = iter + 1u) {
            if (cost >= 240u) {
                best_safe_t = min(best_safe_t, max(0.0, t - max(t * cone_slope * 3.2, 0.25)));
                body_hit = true;
                break;
            }
            if (t > t_limit) {
                escaped = true;
                break;
            }
            let p = rd * t;
            let r_cone = t * cone_slope;
            let sph_pair = eval_target_sph_pair(best_kind, best_idx, p);
            let d_sph = sph_pair.x;
            let r_dot = dot(rd, p - body_center);
            if (d_sph > max_shell + r_cone * 1.6 && r_dot > 0.0) {
                escaped = true;
                break;
            }

            let target_voxel = max(0.001, t * pixel_angle_q);
            let cheb = max(abs(p.x), max(abs(p.y), abs(p.z)));
            let min_s = max(target_voxel, cheb * (1.0 / 136.0));
            let min_l = u32(clamp(floor(log2(min_s * 1000.0)), 0.0, 53.0));

            var k = next_populated_level(occ_lo, occ_hi, min_l);
            var handled = false;
            while (k < CLIPMAP_LEVELS) {
                let lmeta = level_metas[k];
                let s_l = lmeta.rel_origin_voxel.w;
                let b_l = s_l * 8.0;
                let grid_span = b_l * 32.0;
                let rel = p - lmeta.rel_origin_voxel.xyz;
                if (all(rel >= vec3<f32>(0.0)) && all(rel < vec3<f32>(grid_span))) {
                    let cell = vec3<u32>(floor(rel / b_l));
                    let t_xyz = (cell + lmeta.origin_mod.xyz) & vec3<u32>(31u);
                    let slot = k * GRID_SLOTS_PER_LEVEL + t_xyz.z * 1024u + t_xyz.y * 32u + t_xyz.x;
                    let ptr = pointer_grids[slot];
                    if (ptr == GPU_CELL_EMPTY) {
                        var t_cur = t;
                        for (var dda: u32 = 0u; dda < 16u; dda = dda + 1u) {
                            let rel_c = rd * t_cur - lmeta.rel_origin_voxel.xyz;
                            if (any(rel_c < vec3<f32>(0.0)) || any(rel_c >= vec3<f32>(grid_span))) {
                                break;
                            }
                            let cell_c = vec3<u32>(floor(rel_c / b_l));
                            let tc = (cell_c + lmeta.origin_mod.xyz) & vec3<u32>(31u);
                            let sc = k * GRID_SLOTS_PER_LEVEL + tc.z * 1024u + tc.y * 32u + tc.x;
                            if (pointer_grids[sc] != GPU_CELL_EMPTY) {
                                break;
                            }
                            let local_in_cell = rel_c - vec3<f32>(cell_c) * b_l;
                            t_cur = t_cur + cell_exit_distance(local_in_cell, rd, b_l) + max(s_l * 0.05, 1e-4);
                            cost = cost + 1u;
                            if (t_cur > t_limit || cost >= 240u) {
                                break;
                            }
                        }
                        t = t_cur;
                        handled = true;
                        break;
                    } else if (s_l <= target_voxel * 20.0) {
                        if (ptr == GPU_CELL_SOLID) {
                            best_safe_t = min(best_safe_t, max(0.0, t - max(r_cone * 3.2, b_l * 1.5)));
                            body_hit = true;
                            handled = true;
                            break;
                        } else if (ptr >= GPU_CELL_BRICK_OFFSET) {
                            let brick_idx = ptr - GPU_CELL_BRICK_OFFSET;
                            let cell_min = lmeta.rel_origin_voxel.xyz + vec3<f32>(cell) * b_l;
                            let inv_bl = 1.0 / b_l;
                            var t_b = t;
                            for (var bs: u32 = 0u; bs < 8u; bs = bs + 1u) {
                                let local_frac = (rd * t_b - cell_min) * inv_bl;
                                if (any(local_frac < vec3<f32>(0.0)) || any(local_frac >= vec3<f32>(1.0))) {
                                    break;
                                }
                                cost = cost + 2u;
                                let d = sample_brick_sdf(brick_idx, local_frac, s_l);
                                let rc = t_b * cone_slope;
                                if (d <= rc * 1.65 + s_l * 1.0) {
                                    best_safe_t = min(
                                        best_safe_t,
                                        max(0.0, t_b - max(-d, 0.0) * 1.6 - max(rc * 3.2, s_l * 4.0)),
                                    );
                                    body_hit = true;
                                    break;
                                }
                                let max_cell_step = cell_exit_distance(local_frac * b_l, rd, b_l) + max(s_l * 0.05, 1e-4);
                                let step_d = max((d - rc * 1.25) * 0.65, max(s_l * 0.22, rc * 0.22));
                                if (step_d >= max_cell_step) {
                                    t_b = t_b + max_cell_step;
                                    break;
                                }
                                t_b = t_b + step_d;
                                if (t_b > t_limit || cost >= 240u) {
                                    break;
                                }
                            }
                            t = t_b;
                            handled = true;
                            break;
                        }
                    }
                }
                k = next_populated_level(occ_lo, occ_hi, k + 1u);
            }

            if (body_hit) {
                break;
            }
            if (!handled) {
                if (d_sph > max_shell + r_cone * 1.5) {
                    cost = cost + 1u;
                    t = t + max((d_sph - (max_shell + r_cone * 1.2)) * 0.90, max(target_voxel, 0.05));
                } else {
                    cost = cost + 5u;
                    let d = eval_target_body_at_sph(best_kind, best_idx, p, sph_pair, max(target_voxel, r_cone * 0.25));
                    if (d <= r_cone * 1.75 + target_voxel * 1.8) {
                        best_safe_t = min(
                            best_safe_t,
                            max(0.0, t - max(-d, 0.0) * 1.6 - max(r_cone * 3.2, target_voxel * 3.5)),
                        );
                        body_hit = true;
                        break;
                    }
                    t = t + max((d - r_cone * 1.25) * 0.68, max(target_voxel, r_cone * 0.22));
                }
            }
        }
        // If loop hit the 140-iteration cap without exiting cleanly, stop conservatively before current t
        if (!body_hit && !escaped) {
            best_safe_t = min(best_safe_t, max(0.0, t - max(t * cone_slope * 3.2, 0.25)));
        }
    }

    return best_safe_t;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let tan_half_fov = frame.cam_right_tan_half_fov.w;
    let aspect = frame.cam_up_aspect.w;
    let rd = normalize(
        frame.cam_fwd_player_scale.xyz
        + frame.cam_right_tan_half_fov.xyz * (ndc.x * aspect * tan_half_fov)
        + frame.cam_up_aspect.xyz * (ndc.y * tan_half_fov)
    );

    let pixel_angle = frame.pixel_angle_res_time.x;
    let occ_lo = frame.occupancy.x;
    let occ_hi = frame.occupancy.y;
    let ablation = frame.counts.w;
    let cost_cap = select(720u, 240u, (ablation & 128u) != 0u);

    // 1. Broadphase analytical bounding-sphere test across Stars
    var nearest_star_t: f32 = 1e30;
    var hit_star_idx: u32 = 0xFFFFFFFFu;
    for (var i: u32 = 0u; i < frame.counts.x; i = i + 1u) {
        let s = stars[i];
        let dist_to_star = length(s.rel_pos_radius.xyz);
        // Sub-pixel handoff (Spec §2.4): tiny stars render via the HDR sub-pixel dot pass
        if (2.0 * s.rel_pos_radius.w / max(dist_to_star, 1.0) < 0.75 * pixel_angle) {
            continue;
        }
        let hit = ray_sphere_intersect(s.rel_pos_radius.xyz, s.rel_pos_radius.w, rd);
        if (hit.y > 0.0) {
            let t_hit = max(0.0, hit.x);
            if (t_hit < nearest_star_t) {
                nearest_star_t = t_hit;
                hit_star_idx = i;
            }
        }
    }

    // 1b. Read 3x3 conservative minimum start distance from quarter-res depth pre-pass
    var t_pre: f32 = 0.0;
    if ((ablation & 256u) == 0u) {
        let pre_dim = vec2<i32>(textureDimensions(prepass_tex));
        let max_c = pre_dim - vec2<i32>(1);
        let center_c = clamp(vec2<i32>(in.uv * vec2<f32>(pre_dim)), vec2<i32>(0), max_c);
        var t_min_pre: f32 = 1e20;
        for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
            for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
                let c = clamp(center_c + vec2<i32>(ox, oy), vec2<i32>(0), max_c);
                t_min_pre = min(t_min_pre, textureLoad(prepass_tex, c, 0).r);
            }
        }
        t_pre = t_min_pre;
    }

    // 2. Multi-body broadphase + ray-march (up to 3 shells near-to-far, zero candidate-array register bloat).
    // If all 9 surrounding quarter-res cones verified clear sky (t_pre > 1e19), skip body marching completely!
    var hit_surface = false;
    var t_hit: f32 = 1e30;
    var hit_brick_idx: u32 = 0xFFFFFFFFu;
    var hit_level: u32 = CLIPMAP_LEVELS;
    var hit_local_frac = vec3<f32>(0.5);
    var target_kind: u32 = 0u;
    var target_idx: u32 = 0u;
    var skip_mask_planets: u32 = 0u;
    var skip_mask_moons: u32 = 0u;

    let max_attempts = select(3u, 0u, t_pre > 1e19);
    for (var attempt: u32 = 0u; attempt < max_attempts; attempt = attempt + 1u) {
        var best_kind: u32 = 0u;
        var best_idx: u32 = 0u;
        var t_enter: f32 = nearest_star_t;
        var t_exit: f32 = -1.0;

        for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
            if ((skip_mask_planets & (1u << i)) != 0u) {
                continue;
            }
            let b = planets[i];
            if ((2.0 * b.rel_pos_radius.w) / max(b.ridge_dist.w, 1.0) < 0.75 * pixel_angle) {
                continue;
            }
            let bound_r = b.rel_pos_radius.w + b.cam_frac_1m.w * 1.05 + 16.0;
            let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, bound_r, rd);
            if (hit.y > 0.0) {
                let t0 = max(0.0, hit.x);
                if (t0 < t_enter) {
                    t_enter = t0;
                    t_exit = hit.y;
                    best_kind = 1u;
                    best_idx = i;
                }
            }
        }

        for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
            if ((skip_mask_moons & (1u << i)) != 0u) {
                continue;
            }
            let b = moons[i];
            if ((2.0 * b.rel_pos_radius.w) / max(b.ridge_dist.w, 1.0) < 0.75 * pixel_angle) {
                continue;
            }
            let bound_r = b.rel_pos_radius.w + b.cam_frac_1m.w * 1.05 + 16.0;
            let hit = ray_sphere_intersect(b.rel_pos_radius.xyz, bound_r, rd);
            if (hit.y > 0.0) {
                let t0 = max(0.0, hit.x);
                if (t0 < t_enter) {
                    t_enter = t0;
                    t_exit = hit.y;
                    best_kind = 2u;
                    best_idx = i;
                }
            }
        }

        if (best_kind == 0u) {
            break;
        }
        if (best_kind == 1u) {
            skip_mask_planets = skip_mask_planets | (1u << best_idx);
        } else {
            skip_mask_moons = skip_mask_moons | (1u << best_idx);
        }

        // Load only scalars needed during marching (avoids keeping a full BodyGpu live in registers!)
        let body_center = select(moons[best_idx].rel_pos_radius.xyz, planets[best_idx].rel_pos_radius.xyz, best_kind == 1u);
        let body_radius = select(moons[best_idx].rel_pos_radius.w, planets[best_idx].rel_pos_radius.w, best_kind == 1u);
        let max_h = select(moons[best_idx].cam_frac_1m.w, planets[best_idx].cam_frac_1m.w, best_kind == 1u);
        let max_shell = max_h * 1.05 + 16.0;
        let t_limit = min(t_exit, nearest_star_t);
        var t = max(t_enter, t_pre);
        if (t > t_limit) {
            continue;
        }

        // Cost-weighted traversal budget: empty skips = 1, bricks = 2, analytical = 6.
        // Tracks minimum approach along the ray so grazing ridge crests never tear into black sky.
        var cost: u32 = 0u;
        var min_d: f32 = 1e30;
        var min_eps: f32 = 1.0;
        var min_t: f32 = t_enter;
        var min_brick_idx: u32 = 0xFFFFFFFFu;
        var min_level: u32 = CLIPMAP_LEVELS;
        var min_local_frac = vec3<f32>(0.5);
        var prev_t: f32 = t_enter;
        var prev_d: f32 = 1e30;
        var prev_was_analytic = false;
        var air_clearance: f32 = 0.0;

        for (var iter: u32 = 0u; iter < 300u; iter = iter + 1u) {
            if (cost >= cost_cap || t > t_limit) {
                break;
            }
            let p = rd * t;
            let sph_pair = eval_target_sph_pair(best_kind, best_idx, p);
            let d_sph = sph_pair.x;
            let r_dot = dot(rd, p - body_center);
            if (d_sph > max_shell && r_dot > 0.0) {
                break;
            }

            let target_voxel = max(0.001, t * pixel_angle);
            let cheb = max(abs(p.x), max(abs(p.y), abs(p.z)));
            let min_s = max(target_voxel, cheb * (1.0 / 136.0));
            let min_l = u32(clamp(floor(log2(min_s * 1000.0)), 0.0, 53.0));
            let eps = max(0.0005, target_voxel * 0.55);

            // Walk populated clipmap levels: EMPTY DDA is uncapped and promotes to coarsest verified-empty cell;
            // BRICK/SOLID sampling allows up to 20x target_voxel so 32^3 boxes engage across 0.5x-1.0x & telephoto FOVs.
            var k = next_populated_level(occ_lo, occ_hi, min_l);
            var handled_by_clipmap = false;

            while (k < CLIPMAP_LEVELS) {
                let lmeta = level_metas[k];
                let s_l = lmeta.rel_origin_voxel.w;
                let b_l = s_l * 8.0;
                let grid_span = b_l * 32.0;
                let rel = p - lmeta.rel_origin_voxel.xyz;
                if (all(rel >= vec3<f32>(0.0)) && all(rel < vec3<f32>(grid_span))) {
                    let cell = vec3<u32>(floor(rel / b_l));
                    let t_xyz = (cell + lmeta.origin_mod.xyz) & vec3<u32>(31u);
                    let slot = k * GRID_SLOTS_PER_LEVEL + t_xyz.z * 1024u + t_xyz.y * 32u + t_xyz.x;
                    let ptr = pointer_grids[slot];

                    if (ptr == GPU_CELL_EMPTY) {
                        // Fast inner DDA loop directly in level k (no costly multi-level k_up promotion scan!)
                        var t_cur = t;
                        for (var dda: u32 = 0u; dda < 16u; dda = dda + 1u) {
                            let rel_c = rd * t_cur - lmeta.rel_origin_voxel.xyz;
                            if (any(rel_c < vec3<f32>(0.0)) || any(rel_c >= vec3<f32>(grid_span))) {
                                break;
                            }
                            let cell_c = vec3<u32>(floor(rel_c / b_l));
                            let tc = (cell_c + lmeta.origin_mod.xyz) & vec3<u32>(31u);
                            let sc = k * GRID_SLOTS_PER_LEVEL + tc.z * 1024u + tc.y * 32u + tc.x;
                            if (pointer_grids[sc] != GPU_CELL_EMPTY) {
                                break;
                            }
                            let local_in_cell = rel_c - vec3<f32>(cell_c) * b_l;
                            t_cur = t_cur + cell_exit_distance(local_in_cell, rd, b_l) + max(s_l * 0.05, 1e-4);
                            cost = cost + 1u;
                            if (t_cur > t_limit || cost >= cost_cap) {
                                break;
                            }
                        }
                        t = t_cur;
                        prev_was_analytic = false;
                        air_clearance = 0.0;
                        handled_by_clipmap = true;
                        break;
                    } else if (s_l <= target_voxel * 20.0) {
                        if (ptr == GPU_CELL_SOLID) {
                            // Never snap to a flat cube face; hand off to exact analytical SDF refinement
                            break;
                        } else if (ptr >= GPU_CELL_BRICK_OFFSET) {
                            // Inner-brick mini-march: stay in brick_idx for up to 8 trilinear taps without re-querying clipmap grids!
                            let brick_idx = ptr - GPU_CELL_BRICK_OFFSET;
                            let cell_min = lmeta.rel_origin_voxel.xyz + vec3<f32>(cell) * b_l;
                            let inv_bl = 1.0 / b_l;
                            var t_b = t;
                            for (var bs: u32 = 0u; bs < 8u; bs = bs + 1u) {
                                let local_frac = (rd * t_b - cell_min) * inv_bl;
                                if (any(local_frac < vec3<f32>(0.0)) || any(local_frac >= vec3<f32>(1.0))) {
                                    break;
                                }
                                cost = cost + 2u;
                                let d = sample_brick_sdf(brick_idx, local_frac, s_l);
                                // Self-healing pre-pass guard: if pre-pass ever started inside a surface, restart cleanly from t_enter
                                if (iter == 0u && bs == 0u && t_pre > t_enter && d < 0.0) {
                                    t_pre = t_enter;
                                    t_b = t_enter;
                                    break;
                                }
                                let eps_b = max(0.0005, max(0.001, t_b * pixel_angle) * 0.55);
                                let brick_eps = max(eps_b * 0.45, s_l * 0.04);
                                if (d < brick_eps) {
                                    var th_b = max(0.0, t_b + min(d, 0.0) * 0.90);
                                    if (d < -brick_eps * 1.5) {
                                        let lf2 = (rd * th_b - cell_min) * inv_bl;
                                        if (all(lf2 >= vec3<f32>(0.0)) && all(lf2 < vec3<f32>(1.0))) {
                                            let d2 = sample_brick_sdf(brick_idx, lf2, s_l);
                                            th_b = max(0.0, th_b + d2 * 0.85);
                                        }
                                    }
                                    hit_surface = true;
                                    t_hit = th_b;
                                    hit_brick_idx = brick_idx;
                                    hit_level = k;
                                    hit_local_frac = clamp((rd * th_b - cell_min) * inv_bl, vec3<f32>(0.0), vec3<f32>(1.0));
                                    target_kind = best_kind;
                                    target_idx = best_idx;
                                    break;
                                }
                                if (d < min_d) {
                                    min_d = d;
                                    min_eps = brick_eps;
                                    min_t = t_b;
                                    min_brick_idx = brick_idx;
                                    min_level = k;
                                    min_local_frac = clamp(local_frac, vec3<f32>(0.0), vec3<f32>(1.0));
                                }
                                let max_cell_step = cell_exit_distance(local_frac * b_l, rd, b_l) + max(s_l * 0.05, 1e-4);
                                let relax = select(0.62, 0.78, d > s_l * 1.1);
                                let step_d = max(d * relax, brick_eps * 0.6);
                                if (step_d >= max_cell_step) {
                                    t_b = t_b + max_cell_step;
                                    break;
                                }
                                t_b = t_b + step_d;
                                if (t_b > t_limit || cost >= cost_cap) {
                                    break;
                                }
                            }
                            t = t_b;
                            prev_was_analytic = false;
                            air_clearance = 0.0;
                            handled_by_clipmap = true;
                            break;
                        }
                    }
                    // GPU_CELL_UNINIT (0) or coarse brick (>2.2x voxel): fall through to analytical fallback
                }
                k = next_populated_level(occ_lo, occ_hi, k + 1u);
            }

            if (hit_surface) {
                break;
            }

            // Analytical + octave-clamped SDF fallback beyond populated clipmaps (Spec §2.3 & §5)
            if (!handled_by_clipmap) {
                // Fast bounding-shell skip: well above max terrain height, advance via exact sphere SDF (0 noise octaves!)
                if (d_sph > max_h * 1.03 + 16.0) {
                    cost = cost + 1u;
                    t = t + max((d_sph - (max_h * 1.02 + 15.0)) * 0.95, eps);
                    prev_was_analytic = false;
                    air_clearance = max(d_sph - (max_h * 1.02 + 15.0), 0.0);
                } else {
                    let eval_voxel = max(target_voxel, select(0.0, air_clearance * 0.08, air_clearance > 4.0));
                    // Drop fine props once >35% of budget is spent (terrain-only is ~2x cheaper and prevents grazing sky-holes!)
                    var d: f32;
                    if (cost >= 260u) {
                        cost = cost + 3u;
                        d = eval_target_terrain_only(best_kind, best_idx, p, eval_voxel);
                    } else {
                        cost = cost + 6u;
                        d = eval_target_body_at_sph(best_kind, best_idx, p, sph_pair, eval_voxel);
                    }
                    if (iter == 0u && t_pre > t_enter && d < 0.0) {
                        t_pre = t_enter;
                        t = t_enter;
                        prev_was_analytic = false;
                        air_clearance = 0.0;
                        continue;
                    }
                    if (d < eps) {
                        var th = max(0.0, t + min(d, 0.0) * 0.55);
                        if (d < -eps * 0.5 && prev_was_analytic && prev_d > 0.0 && t > prev_t) {
                            // Refine overshoots caused by >1 Lipschitz ridge slopes back onto zero level set
                            var ta = prev_t;
                            var da = prev_d;
                            var tb = t;
                            var db = d;
                            th = mix(ta, tb, 0.5);
                            for (var bs: u32 = 0u; bs < 4u; bs = bs + 1u) {
                                let frac = clamp(da / max(da - db, 1e-6), 0.15, 0.85);
                                let tm = mix(ta, tb, frac);
                                let dm = eval_target_body(best_kind, best_idx, rd * tm, max(0.001, tm * pixel_angle));
                                th = tm;
                                if (abs(dm) <= eps * 0.5) {
                                    break;
                                }
                                if (dm >= 0.0) {
                                    ta = tm;
                                    da = dm;
                                } else {
                                    tb = tm;
                                    db = dm;
                                }
                            }
                        }
                        hit_surface = true;
                        t_hit = th;
                        target_kind = best_kind;
                        target_idx = best_idx;
                        break;
                    }
                    // Conservative climbing-sky exit: once radially climbing faster than max macro slope and above all fine peaks
                    if (r_dot > 0.0 && d > max_h * 0.055 + 20.0) {
                        let r_len = max(body_radius + d_sph, 1.0);
                        if (r_dot > 0.22 * r_len || (d > max_h * 0.075 + 30.0 && r_dot > 0.14 * r_len)) {
                            break;
                        }
                    }
                    if (d < min_d) {
                        min_d = d;
                        min_eps = eps;
                        min_t = t;
                        min_brick_idx = 0xFFFFFFFFu;
                        min_level = CLIPMAP_LEVELS;
                    }
                    // Lipschitz-safe relaxation near ground; accelerated stepping on terrain-only continuation so grazing rays reach distant hills!
                    let relax = select(select(0.66, 0.78, d > eps * 8.0), 0.90, cost >= 260u || (d > 16.0 && prev_d > 16.0));
                    let min_step = eps * select(0.65, 1.45, cost >= 260u);
                    prev_t = t;
                    prev_d = d;
                    prev_was_analytic = true;
                    air_clearance = max(d, 0.0);
                    t = t + max(d * relax, min_step);
                }
            }
        }

        // Grazing silhouette recovery: if budget/iter ran out after skimming right along a ridge crest, snap hit
        if (!hit_surface && min_d < min_eps * 8.0) {
            hit_surface = true;
            t_hit = min_t;
            hit_brick_idx = min_brick_idx;
            hit_level = min_level;
            hit_local_frac = min_local_frac;
            target_kind = best_kind;
            target_idx = best_idx;
        }

        if (hit_surface) {
            break;
        }
    }

    // 3. Emissive Star Hit (closer than any planet/moon hit)
    if (hit_star_idx != 0xFFFFFFFFu && (!hit_surface || nearest_star_t < t_hit)) {
        let s = stars[hit_star_idx];
        let hit_p = rd * nearest_star_t;
        let n = normalize(hit_p - s.rel_pos_radius.xyz);
        let ndotv = max(dot(n, -rd), 0.0);
        // Limb darkening for crisp solar photosphere in linear HDR
        let limb = 0.42 + 0.58 * pow(ndotv, 0.55);
        let hdr_col = s.color_lum.rgb * (s.color_lum.w * 4.5 * limb);
        return vec4<f32>(hdr_col, 1.0);
    }

    // 4. Shaded Planet / Moon Surface Hit
    if (hit_surface) {
        let hit_p = rd * t_hit;
        let hit_voxel = max(0.001, t_hit * pixel_angle);
        var body: BodyGpu;
        if (target_kind == 1u) {
            body = planets[target_idx];
        } else {
            body = moons[target_idx];
        }
        let r_up = body_radial_up(body, hit_p);

        var normal = r_up;
        if ((ablation & 16u) == 0u) {
            normal = estimate_normal(target_kind, target_idx, hit_p, hit_voxel, hit_brick_idx, hit_level);
        }

        // 4a. Material lookup: 100% baked brick material_id -> MaterialPbr LUT on all clipmap hits!
        // Falls back to analytical SurfaceMat ONLY for far-orbit hits outside populated clipmaps.
        var pbr = MaterialPbr(
            vec4<f32>(0.25, 0.42, 0.22, 0.0),
            vec4<f32>(0.85, 0.10, 1.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 0.0),
        );
        if ((ablation & 8u) == 0u) {
            if (hit_brick_idx < ATLAS_MAX_BRICKS && hit_level < CLIPMAP_LEVELS) {
                pbr = fetch_baked_material(target_kind, target_idx, hit_p, hit_brick_idx, hit_level, hit_local_frac);
            } else {
                pbr = material_from_surface_mat(evaluate_body_material(body, hit_p, normal, hit_voxel, t_hit));
            }
        }

        let far_blend = smoothstep(body.rel_pos_radius.w * 3.0, body.rel_pos_radius.w * 20.0, t_hit);
        let albedo = mix(pbr.base_color_metallic.rgb, body.far_tint.rgb, far_blend);
        let metallic = pbr.base_color_metallic.w * (1.0 - far_blend);
        let roughness = pbr.rough_spec_opac_aniso.x;
        let specular = pbr.rough_spec_opac_aniso.y;
        let anisotropy = pbr.rough_spec_opac_aniso.w;
        let emissive_rad = pbr.emissive_col_str.rgb * pbr.emissive_col_str.w;
        let sss_col = pbr.sss_col_str.rgb;
        let sss_str = pbr.sss_col_str.w * (1.0 - far_blend);
        let tangent_mode = pbr.tangent_water_flags.x;
        let is_water = pbr.tangent_water_flags.y;
        let foliage_sheen = pbr.tangent_water_flags.z;

        var shade_n = normal;
        let base_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(r_up.y) > 0.9);
        let r_tang = normalize(cross(r_up, base_ref));
        let r_bitang = cross(r_up, r_tang);

        if (is_water > 0.5 && body.ridge_dist.w < 1.5e9 && hit_voxel < 250.0) {
            // Subtle analytical wind ripples on liquid ocean/lake water
            let wp = body.cam_frac_1m.xyz + hit_p;
            let t_sec = frame.pixel_angle_res_time.z;
            let wave_scale = clamp(0.032 / max(hit_voxel * 0.06, 1.0), 0.004, 0.032);
            let wx = sin(wp.x * 0.65 + t_sec * 1.2 + wp.z * 0.35);
            let wz = cos(wp.z * 0.72 - t_sec * 0.9 + wp.x * 0.28);
            shade_n = normalize(normal + (r_tang * wx + r_bitang * wz) * wave_scale);
        } else if (hit_voxel < 0.12 && foliage_sheen > 0.45 && body.ridge_dist.w < 1.5e9) {
            // Isotropic value-noise micro-turf normal perturbation (zero periodic waffle grid!)
            let mp = body.cam_frac_1m.xyz + hit_p;
            let micro_fade = smoothstep(0.12, 0.006, hit_voxel) * max(dot(normal, r_up), 0.0);
            let n0 = value_noise_pow2_lt1(body.cam_cell_1m.xyz, mp, 32i, 32.0, body.meta_u32.x + 907u);
            let nx = value_noise_pow2_lt1(body.cam_cell_1m.xyz, mp + r_tang * 0.014, 32i, 32.0, body.meta_u32.x + 907u) - n0;
            let nz = value_noise_pow2_lt1(body.cam_cell_1m.xyz, mp + r_bitang * 0.014, 32i, 32.0, body.meta_u32.x + 907u) - n0;
            shade_n = normalize(normal + (r_tang * nx + r_bitang * nz) * (0.16 * micro_fade));
        }

        // Procedural anisotropic tangent frame (vertical bark, wave flow, or contour/latitudinal grain)
        var aniso_t: vec3<f32>;
        if (tangent_mode > 0.5 && tangent_mode < 1.5) {
            // Mode 1: vertical radial axis projected onto surface (tree bark grain)
            aniso_t = safe_normalize_or(r_up - shade_n * dot(r_up, shade_n), r_tang);
        } else {
            // Modes 0/2/3: horizontal contour / wave / latitudinal tangent projected onto surface
            aniso_t = safe_normalize_or(r_tang - shade_n * dot(r_tang, shade_n), r_bitang);
        }
        let aniso_b = safe_normalize_or(cross(shade_n, aniso_t), r_bitang);

        // 4b. Direct PBR Star Lighting (Anisotropic GGX + Metallic-Roughness + Subsurface Scattering + Clipmap Shadows)
        let view_dir = -rd;
        let ndotv = max(dot(shade_n, view_dir), 0.0);
        let fresnel_v = pow(1.0 - ndotv, 4.0);
        let terr_fresnel = pow(1.0 - max(dot(r_up, view_dir), 0.0), 3.0);
        let f0 = mix(vec3<f32>(0.08 * specular), albedo, metallic);

        var direct = vec3<f32>(0.0);
        let star_count = min(frame.counts.x, 2u);
        var main_sun_dir = vec3<f32>(0.0, 1.0, 0.0);
        var main_sun_rad = vec3<f32>(1.6, 1.54, 1.42);

        for (var si: u32 = 0u; si < star_count; si = si + 1u) {
            let s = stars[si];
            let to_star = s.rel_pos_radius.xyz - hit_p;
            let star_dist = max(length(to_star), 1.0);
            let light_dir = to_star / star_dist;
            let sun_radiance = s.color_lum.rgb * (s.color_lum.w * 1.75);
            if (si == 0u) {
                main_sun_dir = light_dir;
                main_sun_rad = sun_radiance;
            }
            let raw_ndotl = dot(shade_n, light_dir);
            let ndotl = max(raw_ndotl, 0.0);

            let sun_peak = max(s.color_lum.r, max(s.color_lum.g, s.color_lum.b)) * s.color_lum.w * ndotl;
            var shadow: f32 = 1.0;
            if ((ablation & 4u) == 0u && ndotl > 0.02 && sun_peak > 0.015) {
                shadow = trace_shadow(
                    hit_p + normal * max(hit_voxel * 6.0, 0.008),
                    light_dir,
                    star_dist,
                    target_kind,
                    target_idx,
                    hit_voxel,
                );
            }

            // Energy-conserving diffuse + anisotropic GGX specular
            let diff_col = albedo * (1.0 - metallic);
            let spec_col = eval_aniso_ggx(shade_n, view_dir, light_dir, aniso_t, aniso_b, roughness, anisotropy, f0);
            let diff_term = diff_col * ndotl;

            // Subsurface scattering (wrap diffuse + view-dependent backlit sun transmission; zero extra back-face shadow rays)
            var sss_term = vec3<f32>(0.0);
            if (sss_str > 0.01) {
                let sss_sh = select(0.24, shadow, ndotl > 0.02);
                let wrap_l = max(0.0, (raw_ndotl + 0.45) / 1.45) - ndotl;
                let back_l = normalize(light_dir + shade_n * 0.45);
                let back_trans = pow(max(dot(view_dir, -back_l), 0.0), 3.0) * (0.28 + 0.72 * sss_sh);
                sss_term = sss_col * (sss_str * (max(wrap_l, 0.0) * 0.42 * sss_sh + back_trans * 0.38));
            }

            // Soft grazing backlit velvet sheen on matte/grassy hills & foliage
            let hill_sheen = albedo * (0.18 * foliage_sheen * terr_fresnel * max(dot(r_up, light_dir), 0.0));
            direct = direct + sun_radiance * ((diff_term + spec_col + hill_sheen) * shadow + sss_term);
        }

        // 4c. Pure-Clipmap Ambient Occlusion (crisp grounding on all non-water surfaces)
        var ao: f32 = 1.0;
        if ((ablation & 2u) == 0u && is_water < 0.5) {
            ao = compute_sdf_ao(hit_p, normal, hit_voxel, hit_level);
        }

        // 4d. Clipmap-Accelerated Specular Reflections (uses same clipmap + empty DDA + bricks + baked mat_id)
        var refl_contrib = vec3<f32>(0.0);
        if ((ablation & 512u) == 0u && hit_voxel < 140.0 && (is_water > 0.25 || metallic > 0.15 || roughness < 0.48)) {
            let refl_raw = reflect(rd, shade_n);
            let refl_dir = normalize(refl_raw + shade_n * max(0.0, 0.04 - dot(refl_raw, shade_n)));
            let r_start = max(hit_voxel * 4.5, 0.02);
            let r_hit = trace_clipmap_secondary(
                hit_p + normal * r_start,
                refl_dir,
                r_start,
                max(hit_voxel * 200.0, 500.0),
                max(hit_voxel * 1.8, 0.025),
                max(roughness * 0.18, 0.03),
                10u,
                target_kind,
                target_idx,
                false,
            );
            var env_rad: vec3<f32>;
            if (r_hit.hit) {
                let r_mat = materials[body_material_base(target_kind, target_idx) + r_hit.mat_id];
                let r_ndotl = max(dot(r_hit.normal, main_sun_dir), 0.0);
                let r_amb = body.atmo_col_dens.rgb * (0.06 * clamp(body.atmo_col_dens.w, 0.0, 1.2)) + vec3<f32>(0.03);
                env_rad = r_mat.base_color_metallic.rgb * (main_sun_rad * (r_ndotl * 0.85) + r_amb)
                    + r_mat.emissive_col_str.rgb * r_mat.emissive_col_str.w;
            } else {
                env_rad = eval_secondary_sky(refl_dir, r_up, main_sun_dir, main_sun_rad, body);
            }
            let smooth_k = clamp(1.0 - roughness * roughness, 0.04, 1.0);
            let f_env = f0 + (max(vec3<f32>(smooth_k), f0) - f0) * fresnel_v;
            refl_contrib = env_rad * f_env * (smooth_k * select(0.55, 0.92, is_water > 0.5 || metallic > 0.35));
        }

        // 4e. Clipmap-Accelerated 1-Bounce Global Illumination (fast coarse clipmap bounce + baked mat_id)
        let day_sky = smoothstep(-0.14, 0.35, dot(r_up, main_sun_dir));
        let hemi = 0.40 + 0.60 * max(dot(shade_n, r_up), 0.0);
        var sky_vis: f32 = 1.0;
        var gi_bounce = vec3<f32>(0.0);
        if ((ablation & 1024u) == 0u && is_water < 0.5 && hit_voxel < 100.0 && hit_brick_idx < ATLAS_MAX_BRICKS) {
            var gi_dir = normalize(shade_n * 0.72 + main_sun_dir * 0.28);
            if (dot(gi_dir, shade_n) < 0.25) {
                gi_dir = shade_n;
            }
            let g_start = max(hit_voxel * 8.0, 0.08);
            let g_hit = trace_clipmap_secondary(
                hit_p + normal * max(hit_voxel * 6.0, 0.06),
                gi_dir,
                g_start,
                max(hit_voxel * 75.0, 120.0),
                max(hit_voxel * 5.0, 0.12),
                0.24,
                5u,
                target_kind,
                target_idx,
                true,
            );
            if (g_hit.hit && g_hit.t > g_start * 1.15) {
                let g_mat = materials[body_material_base(target_kind, target_idx) + g_hit.mat_id];
                let g_ndotl = max(dot(g_hit.normal, main_sun_dir), 0.0);
                let g_att = 1.0 / (1.0 + (g_hit.t * g_hit.t) / max(hit_voxel * hit_voxel * 1400.0, 80.0));
                let bounce_src = g_mat.base_color_metallic.rgb * (main_sun_rad * (g_ndotl * 0.45 + 0.04))
                    + g_mat.emissive_col_str.rgb * (g_mat.emissive_col_str.w * 0.85);
                gi_bounce = albedo * (1.0 - metallic) * bounce_src * (0.48 * g_att * ao);
                sky_vis = mix(1.0, 0.42, g_att);
            }
        }

        let sky_fill = body.atmo_col_dens.rgb * (0.055 * clamp(body.atmo_col_dens.w, 0.0, 1.2) * day_sky * hemi * sky_vis);
        let ambient = albedo * (1.0 - metallic) * (vec3<f32>(0.026, 0.030, 0.038) + sky_fill) * ao;
        var lit_col = direct + ambient + gi_bounce + refl_contrib + emissive_rad;
        if ((ablation & 1u) == 0u) {
            lit_col = apply_atmosphere_body(lit_col, rd, t_hit, true, body);
        }
        return vec4<f32>(lit_col, 1.0);
    }

    // 5. Deep space backdrop + atmospheric sky dome / orbital limb glow + solar corona
    var sky = deep_space_backdrop(rd);
    for (var si: u32 = 0u; si < frame.counts.x; si = si + 1u) {
        let s = stars[si];
        let dist = max(length(s.rel_pos_radius.xyz), 1.0);
        let dir = s.rel_pos_radius.xyz / dist;
        let ang_r = s.rel_pos_radius.w / dist;
        if (ang_r * 2.0 >= 0.75 * pixel_angle) {
            let cos_a = dot(rd, dir);
            if (cos_a > 0.0) {
                let ang = 2.0 * sqrt(max(0.0, 0.5 * (1.0 - min(cos_a, 1.0))));
                let ratio = ang / max(ang_r, 1e-6);
                let corona = exp(-max(0.0, ratio - 1.0) * 3.2) * 0.65 + exp(-max(0.0, ratio - 1.0) * 0.45) * 0.08;
                sky = sky + s.color_lum.rgb * (s.color_lum.w * corona);
            }
        }
    }
    if ((ablation & 1u) == 0u) {
        sky = apply_scene_atmosphere(sky, rd, 1e30, false);
    }

    return vec4<f32>(sky, 1.0);
}
