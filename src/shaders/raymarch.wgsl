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

/// Secondary shadow ray toward dominant star through clipmap hierarchy + analytical fallback (Spec §3.3 & §5).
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
    var t: f32 = max(base_eps * 6.0, 0.015);
    let max_t = min(star_dist, max(base_eps * 180.0, 2000.0));
    let occ_lo = frame.occupancy.x;
    let occ_hi = frame.occupancy.y;

    for (var step: u32 = 0u; step < 8u; step = step + 1u) {
        if (t > max_t) {
            break;
        }
        let p = origin + light_dir * t;
        let sample_s = max(base_eps * 1.5, t * 0.045);

        // Walk populated clipmap levels from desired_l upward to coarser levels before analytical fallback
        var d: f32 = 1e30;
        var handled = false;
        let desired_l = u32(clamp(floor(log2(max(sample_s, 0.001) * 1000.0)), 0.0, 53.0));
        var k = next_populated_level(occ_lo, occ_hi, desired_l);
        while (k < CLIPMAP_LEVELS) {
            let lmeta = level_metas[k];
            let s_l = lmeta.rel_origin_voxel.w;
            let b_l = s_l * 8.0;
            let rel = p - lmeta.rel_origin_voxel.xyz;
            if (all(rel >= vec3<f32>(0.0)) && all(rel < vec3<f32>(b_l * 32.0))) {
                let cell = vec3<u32>(floor(rel / b_l));
                let t_xyz = (cell + lmeta.origin_mod.xyz) & vec3<u32>(31u);
                let ptr = pointer_grids[k * GRID_SLOTS_PER_LEVEL + t_xyz.z * 1024u + t_xyz.y * 32u + t_xyz.x];
                if (ptr == GPU_CELL_EMPTY) {
                    // Verified empty cell: jump cleanly to cell exit via exact DDA distance
                    let local_in_cell = rel - vec3<f32>(cell) * b_l;
                    let step_exit = cell_exit_distance(local_in_cell, light_dir, b_l);
                    t = t + max(step_exit + max(s_l * 0.05, 1e-4), base_eps * 2.5);
                    handled = true;
                    d = 1e30;
                    break;
                } else if (s_l <= sample_s * 6.0) {
                    if (ptr >= GPU_CELL_BRICK_OFFSET) {
                        let local_frac = (rel - vec3<f32>(cell) * b_l) / b_l;
                        d = sample_brick_sdf(ptr - GPU_CELL_BRICK_OFFSET, local_frac, s_l);
                        handled = true;
                        break;
                    } else if (ptr == GPU_CELL_SOLID) {
                        // Fall through to exact terrain SDF so steep slopes / coarse valleys never cast false square shadows
                        break;
                    }
                }
            }
            k = next_populated_level(occ_lo, occ_hi, k + 1u);
        }

        if (!handled) {
            d = eval_target_terrain_only(self_kind, self_idx, p, sample_s);
        } else if (d > 1e20) {
            continue;
        }

        if (d < 0.0) {
            return mix(1.0, 0.04, shadow_fade);
        }
        shade = min(shade, clamp(8.0 * d / t, 0.04, 1.0));
        if (t + d > max_t) {
            break;
        }
        t = t + max(d * 0.85, base_eps * 3.0);
    }

    return mix(1.0, shade, shadow_fade);
}

/// 2-tap SDF ambient occlusion for shadowed terrain pixels (brick-accelerated with smooth altitude fade).
fn compute_sdf_ao(
    kind: u32,
    idx: u32,
    p: vec3<f32>,
    n: vec3<f32>,
    scale: f32,
    hit_level: u32,
) -> f32 {
    let ao_fade = 1.0 - smoothstep(110.0, 210.0, scale);
    if (ao_fade <= 0.001) {
        return 1.0;
    }
    var occ: f32 = 0.0;
    var weight: f32 = 0.62;
    let h_base = max(scale * 3.0, 0.005);
    for (var i: u32 = 1u; i <= 2u; i = i + 1u) {
        let h = h_base * f32(i * i);
        let tap_s = max(scale, h * 0.25);
        let d = sample_level_or_exact(kind, idx, hit_level, p + n * h, tap_s);
        occ = occ + weight * max(0.0, (h - d) / h);
        weight = weight * 0.50;
    }
    let ao_raw = clamp(1.0 - occ * 0.90, 0.15, 1.0);
    return mix(1.0, ao_raw, ao_fade);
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

        var mat = SurfaceMat(vec3<f32>(0.25, 0.42, 0.22), 0.85, 0.04, 0.0);
        if ((ablation & 8u) == 0u) {
            mat = evaluate_body_material(body, hit_p, normal, hit_voxel, t_hit);
        }
        let albedo = mat.albedo;
        var shade_n = normal;
        if (mat.is_water > 0.5 && body.ridge_dist.w < 1.5e9 && hit_voxel < 250.0) {
            // Subtle analytical wind ripples on liquid ocean/lake water
            let wp = body.cam_frac_1m.xyz + hit_p;
            let t_sec = frame.pixel_angle_res_time.z;
            let wave_scale = clamp(0.035 / max(hit_voxel * 0.06, 1.0), 0.004, 0.035);
            let wx = sin(wp.x * 0.65 + t_sec * 1.2 + wp.z * 0.35);
            let wz = cos(wp.z * 0.72 - t_sec * 0.9 + wp.x * 0.28);
            let tang = normalize(cross(r_up, select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(r_up.y) > 0.9)));
            let bitang = cross(r_up, tang);
            shade_n = normalize(normal + (tang * wx + bitang * wz) * wave_scale);
        } else if (hit_voxel < 0.12 && mat.roughness > 0.88 && body.ridge_dist.w < 1.5e9 && body.biome_params.y > 0.05) {
            // Isotropic value-noise micro-turf normal perturbation (zero periodic waffle grid!)
            let mp = body.cam_frac_1m.xyz + hit_p;
            let micro_fade = smoothstep(0.12, 0.006, hit_voxel) * max(dot(normal, r_up), 0.0);
            let n0 = value_noise_pow2_lt1(body.cam_cell_1m.xyz, mp, 32i, 32.0, body.meta_u32.x + 907u);
            let tang = normalize(cross(r_up, select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(r_up.y) > 0.9)));
            let bitang = cross(r_up, tang);
            let nx = value_noise_pow2_lt1(body.cam_cell_1m.xyz, mp + tang * 0.014, 32i, 32.0, body.meta_u32.x + 907u) - n0;
            let nz = value_noise_pow2_lt1(body.cam_cell_1m.xyz, mp + bitang * 0.014, 32i, 32.0, body.meta_u32.x + 907u) - n0;
            shade_n = normalize(normal + (tang * nx + bitang * nz) * (0.18 * micro_fade));
        }

        // Dominant star lighting (up to 2 brightest stars, Spec §3.3)
        var direct = vec3<f32>(0.0);
        let star_count = min(frame.counts.x, 2u);
        let ndotv = max(dot(shade_n, -rd), 0.0);
        let fresnel = pow(1.0 - ndotv, 4.0);
        // IQ's low-iter terrain normal Fresnel sheen for lush rolling meadows & hills
        let terr_fresnel = pow(1.0 - max(dot(r_up, -rd), 0.0), 3.0);
        var main_sun_dir = vec3<f32>(0.0, 1.0, 0.0);
        for (var si: u32 = 0u; si < star_count; si = si + 1u) {
            let s = stars[si];
            let to_star = s.rel_pos_radius.xyz - hit_p;
            let star_dist = max(length(to_star), 1.0);
            let light_dir = to_star / star_dist;
            if (si == 0u) {
                main_sun_dir = light_dir;
            }
            let ndotl = max(dot(shade_n, light_dir), 0.0);

            let sun_peak = max(s.color_lum.r, max(s.color_lum.g, s.color_lum.b)) * s.color_lum.w * ndotl;
            var shadow: f32 = 1.0;
            if ((ablation & 4u) == 0u && ndotl > 0.015 && sun_peak > 0.012) {
                shadow = trace_shadow(
                    hit_p + normal * max(hit_voxel * 4.0, 0.0015),
                    light_dir,
                    star_dist,
                    target_kind,
                    target_idx,
                    hit_voxel,
                );
            }

            let half_vec = normalize(light_dir - rd);
            let shininess = mix(14.0, 180.0, clamp(1.0 - mat.roughness, 0.0, 1.0));
            let spec_f = mat.spec_strength * select(1.0, 0.48 + 0.95 * fresnel, mat.is_water > 0.5);
            let spec = pow(max(dot(shade_n, half_vec), 0.0), shininess) * spec_f;
            let sun_radiance = s.color_lum.rgb * (s.color_lum.w * 1.75);
            let water_sky_bounce = vec3<f32>(0.04, 0.11, 0.20) * (mat.is_water * fresnel * ndotl * 0.35);
            // Soft grazing backlit velvet sheen on matte/grassy hills (IQ's low-iter terrain Fresnel)
            let hill_sheen = albedo * (0.20 * terr_fresnel * (1.0 - mat.is_water) * max(dot(r_up, light_dir), 0.0));
            direct = direct + sun_radiance * (albedo * ndotl + vec3<f32>(spec) + water_sky_bounce + hill_sheen) * shadow;
        }

        // Only trace 2-tap SDF AO in shadow/terminator where ambient fill is actually visible
        var ao: f32 = 1.0;
        if ((ablation & 2u) == 0u && max(direct.r, max(direct.g, direct.b)) < 0.22 && mat.is_water < 0.5) {
            ao = compute_sdf_ao(target_kind, target_idx, hit_p, normal, hit_voxel, hit_level);
        }
        // Atmospheric hemisphere sky fill light (balanced so shadows keep rich depth without washing out lush greens)
        let day_sky = smoothstep(-0.14, 0.35, dot(r_up, main_sun_dir));
        let hemi = 0.40 + 0.60 * max(dot(shade_n, r_up), 0.0);
        let sky_fill = body.atmo_col_dens.rgb * (0.055 * clamp(body.atmo_col_dens.w, 0.0, 1.2) * day_sky * hemi);
        let ambient = albedo * (vec3<f32>(0.028, 0.032, 0.040) + sky_fill) * ao;
        var lit_col = direct + ambient;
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
