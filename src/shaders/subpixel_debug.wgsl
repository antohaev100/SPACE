// Debug-aware sub-pixel dot pass & HDR Luminance false-color / diagnostic composite (debug_spec.md §§2 & 4).
// Compiled ONLY when Cargo feature `debug_vis` is enabled.
// Concatenated after sdf.wgsl in renderer.rs.

struct DebugConfig {
    mode: u32,
    overlay_flags: u32,
    heatmap_max: f32,
    slice_plane_dist: f32,

    forced_level: i32,
    max_octave_override: i32,
    tier_mask: u32,
    flags: u32,

    probe_pixel: vec2<u32>,
    frame_index: u32,
    _pad: u32,

    collision_normal_active: vec4<f32>,
    collision_sphere_pos_r: vec4<f32>,
};

struct DebugProbeOut {
    hit_tier: u32,
    body_type_and_id: u32,
    level: u32,
    brick_index: u32,

    primary_steps: u32,
    shadow_steps: u32,
    dda_skips: u32,
    bitmask_jumps: u32,

    hit_pos_cam_rel: vec3<f32>,
    sdf_brick: f32,

    normal: vec3<f32>,
    sdf_exact: f32,

    brick_uvw: vec3<f32>,
    octaves_evaluated: u32,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> stars: array<StarGpu>;
@group(0) @binding(2) var<storage, read> planets: array<BodyGpu>;
@group(0) @binding(3) var<storage, read> moons: array<BodyGpu>;
@group(0) @binding(4) var hdr_tex: texture_2d<f32>;
@group(0) @binding(5) var bloom_tex: texture_2d<f32>;
@group(0) @binding(6) var linear_sampler: sampler;
@group(0) @binding(7) var<uniform> debug: DebugConfig;
@group(0) @binding(8) var<storage, read_write> probe_out: DebugProbeOut;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid & 1u) << 2u) - 1.0;
    let y = f32((vid & 2u) << 1u) - 1.0;
    var out: VsOut;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

fn ray_sphere_occluded(center: vec3<f32>, radius: f32, rd: vec3<f32>, max_dist: f32) -> bool {
    let oc = -center;
    let b = dot(oc, rd);
    let c = dot(oc, oc) - radius * radius;
    let h = b * b - c;
    if (h < 0.0) { return false; }
    let t = -b - sqrt(h);
    return t > 0.0 && t < max_dist;
}

fn is_occluded_by_closer_body(rd: vec3<f32>, target_dist: f32, skip_kind: u32, skip_idx: u32) -> bool {
    for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
        if (skip_kind == 1u && i == skip_idx) { continue; }
        if (ray_sphere_occluded(planets[i].rel_pos_radius.xyz, planets[i].rel_pos_radius.w, rd, target_dist)) {
            return true;
        }
    }
    for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
        if (skip_kind == 2u && i == skip_idx) { continue; }
        if (ray_sphere_occluded(moons[i].rel_pos_radius.xyz, moons[i].rel_pos_radius.w, rd, target_dist)) {
            return true;
        }
    }
    return false;
}

/// Sub-pixel dot pass honoring tier_mask bit 2, LOD/Tier diagnostic colors, and Tier 3 Click-to-Probe.
@fragment
fn fs_subpixel_dots_debug(in: VsOut) -> @location(0) vec4<f32> {
    if ((debug.tier_mask & 4u) == 0u) {
        return vec4<f32>(0.0);
    }
    // Only render sub-pixel dots in Final Lit (0), LOD Map (1), Tier Split (3), and HDR Luminance (17)
    if (debug.mode != 0u && debug.mode != 1u && debug.mode != 3u && debug.mode != 17u) {
        return vec4<f32>(0.0);
    }

    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let tan_half_fov = frame.cam_right_tan_half_fov.w;
    let aspect = frame.cam_up_aspect.w;
    let rd = normalize(
        frame.cam_fwd_player_scale.xyz
        + frame.cam_right_tan_half_fov.xyz * (ndc.x * aspect * tan_half_fov)
        + frame.cam_up_aspect.xyz * (ndc.y * tan_half_fov)
    );
    let px = vec2<u32>(in.clip_pos.xy);
    let is_probe = px.x == debug.probe_pixel.x && px.y == debug.probe_pixel.y;
    let pixel_angle = max(frame.pixel_angle_res_time.x, 1e-6);

    var accum = vec3<f32>(0.0);
    var probe_best_k: f32 = 0.0;
    var probe_kind: u32 = 0u;
    var probe_idx: u32 = 0u;
    var probe_pos = vec3<f32>(0.0);

    for (var i: u32 = 0u; i < frame.counts.x; i = i + 1u) {
        let s = stars[i];
        let dist = max(length(s.rel_pos_radius.xyz), 1.0);
        if ((2.0 * s.rel_pos_radius.w) / dist >= 0.75 * pixel_angle) { continue; }
        let dir = s.rel_pos_radius.xyz / dist;
        let cos_a = dot(rd, dir);
        if (cos_a <= 0.0) { continue; }
        let ang = acos(clamp(cos_a, -1.0, 1.0));
        if (ang > pixel_angle * 12.0 || is_occluded_by_closer_body(rd, dist, 0u, i)) { continue; }

        let sigma = pixel_angle * 1.15;
        let core = exp(-0.5 * (ang / sigma) * (ang / sigma));
        if (core > probe_best_k) {
            probe_best_k = core;
            probe_kind = 0u;
            probe_idx = i;
            probe_pos = s.rel_pos_radius.xyz;
        }
        if (debug.mode == 1u) {
            accum = accum + vec3<f32>(1.0, 0.92, 0.15) * core;
        } else if (debug.mode == 3u) {
            accum = accum + vec3<f32>(1.0, 0.18, 0.95) * core;
        } else {
            let au = dist / 1.4959787e11;
            let flux = clamp(s.color_lum.w / max(au * au * 0.08, 0.02), 0.35, 18.0);
            let halo = exp(-ang / (pixel_angle * 4.5)) * 0.22;
            accum = accum + s.color_lum.rgb * (flux * (core + halo));
        }
    }

    var star_pos = vec3<f32>(0.0);
    var star_col = vec3<f32>(1.0, 0.96, 0.88);
    var star_lum: f32 = 1.0;
    if (frame.counts.x > 0u) {
        star_pos = stars[0].rel_pos_radius.xyz;
        star_col = stars[0].color_lum.rgb;
        star_lum = stars[0].color_lum.w;
    }

    for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
        let b = planets[i];
        let dist = max(b.ridge_dist.w, 1.0);
        if ((2.0 * b.rel_pos_radius.w) / dist >= 0.75 * pixel_angle) { continue; }
        let dir = b.rel_pos_radius.xyz / dist;
        let cos_a = dot(rd, dir);
        if (cos_a <= 0.0) { continue; }
        let ang = acos(clamp(cos_a, -1.0, 1.0));
        if (ang > pixel_angle * 6.0 || is_occluded_by_closer_body(rd, dist, 1u, i)) { continue; }

        let sigma = pixel_angle * 0.9;
        let kernel = exp(-0.5 * (ang / sigma) * (ang / sigma));
        if (kernel > probe_best_k) {
            probe_best_k = kernel;
            probe_kind = 1u;
            probe_idx = i;
            probe_pos = b.rel_pos_radius.xyz;
        }
        if (debug.mode == 1u) {
            accum = accum + vec3<f32>(1.0, 0.92, 0.15) * kernel;
        } else if (debug.mode == 3u) {
            accum = accum + vec3<f32>(1.0, 0.18, 0.95) * kernel;
        } else {
            let to_star = star_pos - b.rel_pos_radius.xyz;
            let d_star = max(length(to_star), 1.0);
            let phi = acos(clamp(dot(normalize(to_star), -dir), -1.0, 1.0));
            let phase = (sin(phi) + (3.14159265 - phi) * cos(phi)) / 3.14159265;
            let d_star_au = d_star / 1.4959787e11;
            let r_over_d = b.rel_pos_radius.w / dist;
            let psr = (r_over_d * r_over_d) / max(pixel_angle * pixel_angle, 1e-12);
            let brightness = clamp(
                (star_lum / max(d_star_au * d_star_au, 0.05)) * b.plain_albedo.w * (0.15 + 0.85 * phase) * max(psr * 28.0, 0.22),
                0.08,
                4.5,
            );
            accum = accum + (b.far_tint.rgb * star_col) * (brightness * kernel);
        }
    }

    for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
        let b = moons[i];
        let dist = max(b.ridge_dist.w, 1.0);
        if ((2.0 * b.rel_pos_radius.w) / dist >= 0.75 * pixel_angle) { continue; }
        let dir = b.rel_pos_radius.xyz / dist;
        let cos_a = dot(rd, dir);
        if (cos_a <= 0.0) { continue; }
        let ang = acos(clamp(cos_a, -1.0, 1.0));
        if (ang > pixel_angle * 5.0 || is_occluded_by_closer_body(rd, dist, 2u, i)) { continue; }

        let sigma = pixel_angle * 0.85;
        let kernel = exp(-0.5 * (ang / sigma) * (ang / sigma));
        if (kernel > probe_best_k) {
            probe_best_k = kernel;
            probe_kind = 2u;
            probe_idx = i;
            probe_pos = b.rel_pos_radius.xyz;
        }
        if (debug.mode == 1u) {
            accum = accum + vec3<f32>(1.0, 0.92, 0.15) * kernel;
        } else if (debug.mode == 3u) {
            accum = accum + vec3<f32>(1.0, 0.18, 0.95) * kernel;
        } else {
            let to_star = star_pos - b.rel_pos_radius.xyz;
            let d_star = max(length(to_star), 1.0);
            let phi = acos(clamp(dot(normalize(to_star), -dir), -1.0, 1.0));
            let phase = (sin(phi) + (3.14159265 - phi) * cos(phi)) / 3.14159265;
            let d_star_au = d_star / 1.4959787e11;
            let r_over_d = b.rel_pos_radius.w / dist;
            let psr = (r_over_d * r_over_d) / max(pixel_angle * pixel_angle, 1e-12);
            let brightness = clamp(
                (star_lum / max(d_star_au * d_star_au, 0.05)) * b.plain_albedo.w * (0.15 + 0.85 * phase) * max(psr * 22.0, 0.08),
                0.04,
                2.8,
            );
            accum = accum + (b.far_tint.rgb * star_col) * (brightness * kernel);
        }
    }

    if (is_probe && probe_best_k > 0.25 && probe_out.hit_tier == 0u) {
        probe_out.hit_tier = 3u;
        probe_out.body_type_and_id = (probe_kind << 30u) | probe_idx;
        probe_out.hit_pos_cam_rel = probe_pos;
    }

    return vec4<f32>(accum, 1.0);
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn hdr_false_color(lum: f32) -> vec3<f32> {
    // Logarithmic false color across 1e-3 .. 1e2 (5 decades)
    let log_l = (log(max(lum, 1e-4)) / log(10.0) + 3.0) / 5.0;
    let t = clamp(log_l, 0.0, 1.0);
    let c0 = vec3<f32>(0.02, 0.02, 0.08);
    let c1 = vec3<f32>(0.15, 0.10, 0.65);
    let c2 = vec3<f32>(0.06, 0.68, 0.88);
    let c3 = vec3<f32>(0.18, 0.92, 0.32);
    let c4 = vec3<f32>(0.98, 0.86, 0.12);
    let c5 = vec3<f32>(0.98, 0.18, 0.12);
    let c6 = vec3<f32>(1.0, 1.0, 1.0);
    if (t < 0.16) { return mix(c0, c1, t / 0.16); }
    if (t < 0.33) { return mix(c1, c2, (t - 0.16) / 0.17); }
    if (t < 0.50) { return mix(c2, c3, (t - 0.33) / 0.17); }
    if (t < 0.68) { return mix(c3, c4, (t - 0.50) / 0.18); }
    if (t < 0.86) { return mix(c4, c5, (t - 0.68) / 0.18); }
    return mix(c5, c6, (t - 0.86) / 0.14);
}

/// Composite pass supporting Mode 0 (HDR+Bloom+ACES), Mode 17 (HDR Luminance False Color),
/// and Modes 1..16 (clean diagnostic output without bloom distortion).
@fragment
fn fs_composite_debug(in: VsOut) -> @location(0) vec4<f32> {
    let hdr = textureSample(hdr_tex, linear_sampler, in.uv).rgb;

    if (debug.mode == 17u) {
        let lum = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));
        return vec4<f32>(hdr_false_color(lum), 1.0);
    }

    if (debug.mode != 0u) {
        return vec4<f32>(clamp(hdr, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    let bloom = textureSample(bloom_tex, linear_sampler, in.uv).rgb;
    let combined = hdr + bloom * 0.42;
    let mapped = aces_tonemap(combined);
    let srgb = pow(mapped, vec3<f32>(1.0 / 2.2));
    return vec4<f32>(srgb, 1.0);
}
