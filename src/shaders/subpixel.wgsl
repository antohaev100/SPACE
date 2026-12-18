// Sub-pixel dot pass (emissive stars + reflected planets/moons) & simple HDR bloom composite (Spec §5)
// Concatenated after sdf.wgsl in renderer.rs.

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> stars: array<StarGpu>;
@group(0) @binding(2) var<storage, read> planets: array<BodyGpu>;
@group(0) @binding(3) var<storage, read> moons: array<BodyGpu>;
@group(0) @binding(4) var hdr_tex: texture_2d<f32>;
@group(0) @binding(5) var bloom_tex: texture_2d<f32>;
@group(0) @binding(6) var linear_sampler: sampler;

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
    if (h < 0.0) {
        return false;
    }
    let t = -b - sqrt(h);
    return t > 0.0 && t < max_dist;
}

fn is_occluded_by_closer_body(rd: vec3<f32>, target_dist: f32, skip_kind: u32, skip_idx: u32) -> bool {
    for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
        if (skip_kind == 1u && i == skip_idx) {
            continue;
        }
        let b = planets[i];
        if (ray_sphere_occluded(b.rel_pos_radius.xyz, b.rel_pos_radius.w, rd, target_dist)) {
            return true;
        }
    }
    for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
        if (skip_kind == 2u && i == skip_idx) {
            continue;
        }
        let b = moons[i];
        if (ray_sphere_occluded(b.rel_pos_radius.xyz, b.rel_pos_radius.w, rd, target_dist)) {
            return true;
        }
    }
    return false;
}

/// Evaluates sub-pixel emissive stars and reflected-light planets/moons with a soft angular kernel (Spec §5).
@fragment
fn fs_subpixel_dots(in: VsOut) -> @location(0) vec4<f32> {
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let tan_half_fov = frame.cam_right_tan_half_fov.w;
    let aspect = frame.cam_up_aspect.w;
    let rd = normalize(
        frame.cam_fwd_player_scale.xyz
        + frame.cam_right_tan_half_fov.xyz * (ndc.x * aspect * tan_half_fov)
        + frame.cam_up_aspect.xyz * (ndc.y * tan_half_fov)
    );
    let pixel_angle = max(frame.pixel_angle_res_time.x, 1e-6);
    var accum = vec3<f32>(0.0);

    // 1. Sub-pixel Stars: emissive brightness ~ luminosity / d^2 (normalized to AU scale)
    for (var i: u32 = 0u; i < frame.counts.x; i = i + 1u) {
        let s = stars[i];
        let dist = max(length(s.rel_pos_radius.xyz), 1.0);
        let ang_diam = (2.0 * s.rel_pos_radius.w) / dist;
        if (ang_diam >= 0.75 * pixel_angle) {
            continue; // Rendered directly by raymarch.wgsl
        }
        let dir = s.rel_pos_radius.xyz / dist;
        let cos_a = dot(rd, dir);
        if (cos_a <= 0.0) {
            continue;
        }
        let max_ang = pixel_angle * 12.0;
        let chord2 = 2.0 * max(0.0, 1.0 - min(cos_a, 1.0));
        if (chord2 > max_ang * max_ang) {
            continue;
        }
        let ang = sqrt(chord2);
        if (is_occluded_by_closer_body(rd, dist, 0u, i)) {
            continue;
        }
        let au = dist / 1.4959787e11;
        let is_far_star = au > 25.0;
        let flux = select(
            clamp(s.color_lum.w / max(au * au * 0.08, 0.02), 0.35, 18.0),
            clamp(s.color_lum.w * 120.0 / max(au * au, 625.0), 0.22, 4.0),
            is_far_star,
        );
        let sigma = pixel_angle * select(1.15, 0.90, is_far_star);
        let core = exp(-0.5 * (ang / sigma) * (ang / sigma));
        let halo = exp(-ang / (pixel_angle * select(4.5, 2.8, is_far_star))) * select(0.22, 0.14, is_far_star);
        accum = accum + s.color_lum.rgb * (flux * (core + halo));
    }

    // Dominant star reference for reflected brightness
    var star_pos = vec3<f32>(0.0);
    var star_col = vec3<f32>(1.0, 0.96, 0.88);
    var star_lum: f32 = 1.0;
    if (frame.counts.x > 0u) {
        star_pos = stars[0].rel_pos_radius.xyz;
        star_col = stars[0].color_lum.rgb;
        star_lum = stars[0].color_lum.w;
    }

    // 2. Sub-pixel Planets: reflected brightness from star irradiance, albedo, radius^2, phase angle, and 1/d^2
    for (var i: u32 = 0u; i < frame.counts.y; i = i + 1u) {
        let b = planets[i];
        let dist = max(b.ridge_dist.w, 1.0);
        let ang_diam = (2.0 * b.rel_pos_radius.w) / dist;
        if (ang_diam >= 0.75 * pixel_angle) {
            continue;
        }
        let dir = b.rel_pos_radius.xyz / dist;
        let cos_a = dot(rd, dir);
        if (cos_a <= 0.0) {
            continue;
        }
        let max_ang = pixel_angle * 6.0;
        let chord2 = 2.0 * max(0.0, 1.0 - min(cos_a, 1.0));
        if (chord2 > max_ang * max_ang) {
            continue;
        }
        let ang = sqrt(chord2);
        if (is_occluded_by_closer_body(rd, dist, 1u, i)) {
            continue;
        }

        let to_star = star_pos - b.rel_pos_radius.xyz;
        let d_star = max(length(to_star), 1.0);
        let phase_cos = clamp(dot(normalize(to_star), -dir), -1.0, 1.0);
        let phi = acos(phase_cos);
        // Lambertian sphere phase function
        let phase = (sin(phi) + (3.14159265 - phi) * cos(phi)) / 3.14159265;
        let d_star_au = d_star / 1.4959787e11;
        let r_over_d = b.rel_pos_radius.w / dist;
        let pixel_solid_ratio = (r_over_d * r_over_d) / max(pixel_angle * pixel_angle, 1e-12);
        let brightness = clamp(
            (star_lum / max(d_star_au * d_star_au, 0.05))
                * b.plain_albedo.w
                * (0.15 + 0.85 * phase)
                * max(pixel_solid_ratio * 28.0, 0.22),
            0.08,
            4.5,
        );
        let sigma = pixel_angle * 0.9;
        let kernel = exp(-0.5 * (ang / sigma) * (ang / sigma));
        accum = accum + (b.far_tint.rgb * star_col) * (brightness * kernel);
    }

    // 3. Sub-pixel Moons
    for (var i: u32 = 0u; i < frame.counts.z; i = i + 1u) {
        let b = moons[i];
        let dist = max(b.ridge_dist.w, 1.0);
        let ang_diam = (2.0 * b.rel_pos_radius.w) / dist;
        if (ang_diam >= 0.75 * pixel_angle) {
            continue;
        }
        let dir = b.rel_pos_radius.xyz / dist;
        let cos_a = dot(rd, dir);
        if (cos_a <= 0.0) {
            continue;
        }
        let max_ang = pixel_angle * 5.0;
        let chord2 = 2.0 * max(0.0, 1.0 - min(cos_a, 1.0));
        if (chord2 > max_ang * max_ang) {
            continue;
        }
        let ang = sqrt(chord2);
        if (is_occluded_by_closer_body(rd, dist, 2u, i)) {
            continue;
        }

        let to_star = star_pos - b.rel_pos_radius.xyz;
        let d_star = max(length(to_star), 1.0);
        let phase_cos = clamp(dot(normalize(to_star), -dir), -1.0, 1.0);
        let phi = acos(phase_cos);
        let phase = (sin(phi) + (3.14159265 - phi) * cos(phi)) / 3.14159265;
        let d_star_au = d_star / 1.4959787e11;
        let r_over_d = b.rel_pos_radius.w / dist;
        let pixel_solid_ratio = (r_over_d * r_over_d) / max(pixel_angle * pixel_angle, 1e-12);
        let brightness = clamp(
            (star_lum / max(d_star_au * d_star_au, 0.05))
                * b.plain_albedo.w
                * (0.15 + 0.85 * phase)
                * max(pixel_solid_ratio * 22.0, 0.08),
            0.04,
            2.8,
        );
        let sigma = pixel_angle * 0.85;
        let kernel = exp(-0.5 * (ang / sigma) * (ang / sigma));
        accum = accum + (b.far_tint.rgb * star_col) * (brightness * kernel);
    }

    return vec4<f32>(accum, 1.0);
}

/// Half-res horizontal bloom threshold + blur pass.
@fragment
fn fs_bloom_h(in: VsOut) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2<f32>(max(f32(frame.occupancy.z), 1.0), max(f32(frame.occupancy.w), 1.0));
    let weights = array<f32, 5>(0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);

    var acc = max(textureSample(hdr_tex, linear_sampler, in.uv).rgb - vec3<f32>(0.85), vec3<f32>(0.0)) * weights[0];
    for (var i: i32 = 1; i < 5; i = i + 1) {
        let off = vec2<f32>(texel.x * f32(i) * 2.0, 0.0);
        let c1 = max(textureSample(hdr_tex, linear_sampler, in.uv + off).rgb - vec3<f32>(0.85), vec3<f32>(0.0));
        let c2 = max(textureSample(hdr_tex, linear_sampler, in.uv - off).rgb - vec3<f32>(0.85), vec3<f32>(0.0));
        acc = acc + (c1 + c2) * weights[i];
    }
    return vec4<f32>(acc, 1.0);
}

/// Half-res vertical bloom blur pass.
@fragment
fn fs_bloom_v(in: VsOut) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2<f32>(max(f32(frame.occupancy.z), 1.0), max(f32(frame.occupancy.w), 1.0));
    let weights = array<f32, 5>(0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);

    var acc = textureSample(bloom_tex, linear_sampler, in.uv).rgb * weights[0];
    for (var i: i32 = 1; i < 5; i = i + 1) {
        let off = vec2<f32>(0.0, texel.y * f32(i) * 2.0);
        let c1 = textureSample(bloom_tex, linear_sampler, in.uv + off).rgb;
        let c2 = textureSample(bloom_tex, linear_sampler, in.uv - off).rgb;
        acc = acc + (c1 + c2) * weights[i];
    }
    return vec4<f32>(acc, 1.0);
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

/// Final composite: linear HDR + simple bloom -> ACES tonemap -> sRGB canvas output.
@fragment
fn fs_composite(in: VsOut) -> @location(0) vec4<f32> {
    let hdr = textureSample(hdr_tex, linear_sampler, in.uv).rgb;
    let bloom = textureSample(bloom_tex, linear_sampler, in.uv).rgb;
    let combined = hdr + bloom * 0.42;
    let mapped = aces_tonemap(combined);
    let srgb = pow(mapped, vec3<f32>(1.0 / 2.2));
    return vec4<f32>(srgb, 1.0);
}
