// Headless native Pass 2/3 GPU analysis & 480x270 tile-blit shader.
// Compiled ONLY on native headless builds (zero impact on wasm32 production).

struct BenchAnalyzeParams {
    width: u32,
    height: u32,
    has_prev: u32,
    check_normals: u32,
};

@group(0) @binding(0) var curr_tex: texture_2d<f32>;
@group(0) @binding(1) var prev_tex: texture_2d<f32>;
@group(0) @binding(2) var<uniform> params: BenchAnalyzeParams;
@group(0) @binding(3) var<storage, read_write> stats: array<atomic<u32>, 8>;

var<workgroup> wg_delta_sum: atomic<u32>;
var<workgroup> wg_min_r: atomic<u32>;
var<workgroup> wg_min_g: atomic<u32>;
var<workgroup> wg_min_b: atomic<u32>;
var<workgroup> wg_max_r: atomic<u32>;
var<workgroup> wg_max_g: atomic<u32>;
var<workgroup> wg_max_b: atomic<u32>;
var<workgroup> wg_bad_nrm: atomic<u32>;

@compute @workgroup_size(16, 16, 1)
fn cs_analyze_frame(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    if (lidx == 0u) {
        atomicStore(&wg_delta_sum, 0u);
        atomicStore(&wg_min_r, 255u);
        atomicStore(&wg_min_g, 255u);
        atomicStore(&wg_min_b, 255u);
        atomicStore(&wg_max_r, 0u);
        atomicStore(&wg_max_g, 0u);
        atomicStore(&wg_max_b, 0u);
        atomicStore(&wg_bad_nrm, 0u);
    }
    workgroupBarrier();

    // Stride-2 sampling covers 25% of pixels in 4x fewer invocations while keeping exact statistics
    let px = gid.x * 2u;
    let py = gid.y * 2u;
    if (px < params.width && py < params.height) {
        let coord = vec2<i32>(i32(px), i32(py));
        let c = textureLoad(curr_tex, coord, 0);
        let r = u32(clamp(round(c.r * 255.0), 0.0, 255.0));
        let g = u32(clamp(round(c.g * 255.0), 0.0, 255.0));
        let b = u32(clamp(round(c.b * 255.0), 0.0, 255.0));

        atomicMin(&wg_min_r, r);
        atomicMin(&wg_min_g, g);
        atomicMin(&wg_min_b, b);
        atomicMax(&wg_max_r, r);
        atomicMax(&wg_max_g, g);
        atomicMax(&wg_max_b, b);

        if (params.check_normals != 0u && r == 0u && g == 0u && b == 0u) {
            atomicAdd(&wg_bad_nrm, 1u);
        }

        if (params.has_prev != 0u) {
            let p = textureLoad(prev_tex, coord, 0);
            let d = (abs(c.r - p.r) + abs(c.g - p.g) + abs(c.b - p.b)) * (255.0 / 3.0);
            atomicAdd(&wg_delta_sum, u32(round(d)));
        }
    }
    workgroupBarrier();

    if (lidx == 0u) {
        atomicAdd(&stats[0], atomicLoad(&wg_delta_sum));
        atomicMin(&stats[1], atomicLoad(&wg_min_r));
        atomicMin(&stats[2], atomicLoad(&wg_min_g));
        atomicMin(&stats[3], atomicLoad(&wg_min_b));
        atomicMax(&stats[4], atomicLoad(&wg_max_r));
        atomicMax(&stats[5], atomicLoad(&wg_max_g));
        atomicMax(&stats[6], atomicLoad(&wg_max_b));
        atomicAdd(&stats[7], atomicLoad(&wg_bad_nrm));
    }
}

struct BlitVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(0) @binding(0) var blit_src: texture_2d<f32>;
@group(0) @binding(1) var blit_samp: sampler;

@vertex
fn vs_blit(@builtin(vertex_index) vid: u32) -> BlitVsOut {
    let x = f32((vid & 1u) << 2u) - 1.0;
    let y = f32((vid & 2u) << 1u) - 1.0;
    var out: BlitVsOut;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

@fragment
fn fs_blit(in: BlitVsOut) -> @location(0) vec4<f32> {
    return textureSampleLevel(blit_src, blit_samp, in.uv, 0.0);
}
