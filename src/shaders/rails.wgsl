// 26-Direction Cone-Safe Cell Rail Propagation System (Dual-Level L1 64^3 + L2 8^3)
//
// Each empty cell checks its 26 immediate (+/-1) neighbors and compounds 26 directional rail
// distances every frame (1 hop/iteration, double-buffered ping-pong):
//   - 6 axis rails (v1):           1 neighbor  -> certifies 1D strip [0..R1] empty
//   - 12 plane-diagonal rails (v2): 3 neighbors -> certifies 2D square [0..R2]^2 empty
//   - 8 corner-diagonal rails (v3): 7 neighbors -> certifies 3D octant cube [0..R3]^3 empty
//
// Rays pick the 3 rails (v1, v2, v3) bracketing their direction and jump safely to
// max(j1, j2, j3) with 0% chance of skipping any thin surface sitting between rail lines.

struct LevelMeta {
    rel_origin_voxel: vec4<f32>,
    origin_mod: vec4<u32>,
};

struct ReclaimTaskGpu {
    level: u32,
    full_clear: u32,
    x_mask_lo: u32,
    x_mask_hi: u32,
    y_mask_lo: u32,
    y_mask_hi: u32,
    z_mask_lo: u32,
    z_mask_hi: u32,
};

struct ClassifyParamsGpu {
    active_count: u32,
    reclaim_count: u32,
    dirty_levels_lo: u32,
    dirty_levels_hi: u32,
    frame_index: u32,
    proactive_coarse_min_level: u32,
    _pad1: u32,
    _pad2: u32,
    active_levels: array<vec4<u32>, 6>,
};

struct RailParamsGpu {
    rail_l1_count: u32,
    dirty_mask_lo: u32,
    dirty_mask_hi: u32,
    _pad0: u32,
    rail_levels: array<vec4<u32>, 6>,
};

const CLIPMAP_LEVELS: u32 = 54u;
const PAGE_SLOTS_PER_LEVEL: u32 = 262144u; // 64^3
const SUB_PAGE_SLOTS: u32 = 512u;          // 8^3
const MAX_SUB_PAGES: u32 = 32768u;

const GPU_PAGE_EMPTY: u32 = 1u;
const GPU_PAGE_SUB_OFFSET: u32 = 4u;
const GPU_CELL_EMPTY: u32 = 1u;

const L1_RAIL_WORDS: u32 = 5u; // 26 * 6 bits = 156 bits -> 5 x u32 (20 B/page)
const L2_RAIL_WORDS: u32 = 7u; // 26 * 8 bits = 208 bits -> 7 x u32 (28 B/cell)

// Bindings are auto-laid-out per entry point (max 7 storage buffers in any single entry point <= 8).
@group(0) @binding(0) var<uniform> level_metas: array<LevelMeta, 54>;
@group(0) @binding(1) var<uniform> classify_params: ClassifyParamsGpu;
@group(0) @binding(2) var<storage, read> page_grids: array<u32>;
@group(0) @binding(3) var<storage, read> sub_pages: array<u32>;
@group(0) @binding(4) var<storage, read> sub_page_meta: array<u32>;
@group(0) @binding(5) var<storage, read> reclaim_tasks: array<ReclaimTaskGpu>;
@group(0) @binding(6) var<storage, read> reclaim_sub_queue: array<u32>;
@group(0) @binding(7) var<storage, read_write> active_sub_list: array<u32>;
@group(0) @binding(8) var<storage, read_write> rail_state: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> l2_rails_indirect: array<u32>;
@group(0) @binding(10) var<storage, read> l1_rails_in: array<u32>;
@group(0) @binding(11) var<storage, read_write> l1_rails_out: array<u32>;
@group(0) @binding(12) var<storage, read> l2_rails_in: array<u32>;
@group(0) @binding(13) var<storage, read_write> l2_rails_out: array<u32>;
@group(0) @binding(14) var<storage, read_write> l1_rails_clear_a: array<u32>;
@group(0) @binding(15) var<storage, read_write> l1_rails_clear_b: array<u32>;
@group(0) @binding(16) var<storage, read_write> l2_rails_clear_a: array<u32>;
@group(0) @binding(17) var<storage, read_write> l2_rails_clear_b: array<u32>;
@group(0) @binding(18) var<uniform> rail_params: RailParamsGpu;

var<workgroup> sh_l1_empty: array<u32, 216>;  // 6x6x6 halo
var<workgroup> sh_l1_rails: array<u32, 1080>; // 216 x 5 u32 = 4.32 KB

var<workgroup> sh_l2_empty: array<u32, 216>;  // 6x6x6 halo
var<workgroup> sh_l2_rails: array<u32, 1512>; // 216 x 7 u32 = 6.05 KB

fn get_rail_level(idx: u32) -> u32 {
    let v = rail_params.rail_levels[idx >> 2u];
    let lane = idx & 3u;
    if (lane == 0u) { return v.x; }
    if (lane == 1u) { return v.y; }
    if (lane == 2u) { return v.z; }
    return v.w;
}

fn bit64_set(lo: u32, hi: u32, bit: u32) -> bool {
    if (bit < 32u) {
        return ((lo >> bit) & 1u) != 0u;
    }
    return ((hi >> (bit - 32u)) & 1u) != 0u;
}

fn read_global_l1_rail(page_slot: u32, dir_idx: u32) -> u32 {
    let base = page_slot * L1_RAIL_WORDS;
    let bit_pos = dir_idx * 6u;
    let w = bit_pos >> 5u;
    let b = bit_pos & 31u;
    var val = l1_rails_in[base + w] >> b;
    if (b > 26u) {
        val = val | (l1_rails_in[base + w + 1u] << (32u - b));
    }
    return val & 63u;
}

fn read_sh_l1_rail(halo_idx: u32, dir_idx: u32) -> u32 {
    let base = halo_idx * L1_RAIL_WORDS;
    let bit_pos = dir_idx * 6u;
    let w = bit_pos >> 5u;
    let b = bit_pos & 31u;
    var val = sh_l1_rails[base + w] >> b;
    if (b > 26u) {
        val = val | (sh_l1_rails[base + w + 1u] << (32u - b));
    }
    return val & 63u;
}

fn read_sh_l2_rail(halo_idx: u32, dir_idx: u32) -> u32 {
    let base = halo_idx * L2_RAIL_WORDS;
    let w = dir_idx >> 2u;
    let shift = (dir_idx & 3u) * 8u;
    return (sh_l2_rails[base + w] >> shift) & 255u;
}

/// Clears both ping-pong L1 rail buffers for scrolled-out toroidal slices (prevents stale rails).
@compute @workgroup_size(4, 4, 4)
fn clear_reclaimed_l1_rails(@builtin(global_invocation_id) gid: vec3<u32>) {
    let task_idx = gid.z >> 6u;
    if (task_idx >= classify_params.reclaim_count) {
        return;
    }
    let tx = gid.x;
    let ty = gid.y;
    let tz = gid.z & 63u;
    let task = reclaim_tasks[task_idx];
    if (task.level >= CLIPMAP_LEVELS) {
        return;
    }

    var dirty = task.full_clear != 0u;
    if (!dirty) {
        dirty = bit64_set(task.x_mask_lo, task.x_mask_hi, tx)
            || bit64_set(task.y_mask_lo, task.y_mask_hi, ty)
            || bit64_set(task.z_mask_lo, task.z_mask_hi, tz);
    }
    if (!dirty) {
        return;
    }

    let base = (task.level * PAGE_SLOTS_PER_LEVEL + tz * 4096u + ty * 64u + tx) * L1_RAIL_WORDS;
    for (var w: u32 = 0u; w < L1_RAIL_WORDS; w = w + 1u) {
        l1_rails_clear_a[base + w] = 0u;
        l1_rails_clear_b[base + w] = 0u;
    }
}

/// Clears both ping-pong L2 rail buffers for every freed or evicted sub-page.
@compute @workgroup_size(1, 8, 8)
fn clear_reclaimed_l2_rails(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sub_idx = reclaim_sub_queue[wg_id.x];
    if (sub_idx >= MAX_SUB_PAGES) {
        return;
    }
    let yz_off = lid.z * 64u + lid.y * 8u;
    for (var lx: u32 = 0u; lx < 8u; lx = lx + 1u) {
        let base = (sub_idx * SUB_PAGE_SLOTS + yz_off + lx) * L2_RAIL_WORDS;
        for (var w: u32 = 0u; w < L2_RAIL_WORDS; w = w + 1u) {
            l2_rails_clear_a[base + w] = 0u;
            l2_rails_clear_b[base + w] = 0u;
        }
    }
}

/// Compacts allocated L2 sub-pages belonging to dirty/unconverged levels into `active_sub_list`.
@compute @workgroup_size(64, 1, 1)
fn build_active_sub_pages(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sub_idx = gid.x;
    if (sub_idx >= MAX_SUB_PAGES) {
        return;
    }
    let page_info = sub_page_meta[sub_idx];
    if (page_info == 0xFFFFFFFFu) {
        return;
    }
    let lvl = (page_info >> 18u) & 63u;
    if (lvl >= CLIPMAP_LEVELS || !bit64_set(rail_params.dirty_mask_lo, rail_params.dirty_mask_hi, lvl)) {
        return;
    }
    let pos = atomicAdd(&rail_state[0], 1u);
    if (pos < MAX_SUB_PAGES) {
        active_sub_list[pos] = sub_idx;
    }
}

/// Populates indirect dispatch args for `propagate_l2_rails`: (cnt <= 32768, 8 octants, 1) — always <= 65535 per dim!
@compute @workgroup_size(1, 1, 1)
fn prepare_l2_rails_indirect() {
    let cnt = min(atomicLoad(&rail_state[0]), MAX_SUB_PAGES);
    l2_rails_indirect[0] = cnt;
    l2_rails_indirect[1] = 8u;
    l2_rails_indirect[2] = 1u;
    l2_rails_indirect[3] = cnt;
}

/// Pass 1: 26-Direction Cone-Safe L1 Macro-Page Rail Propagation (ONLY dirty/unconverged levels).
@compute @workgroup_size(4, 4, 4)
fn propagate_l1_rails(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let act_idx = wg_id.z >> 4u;
    let in_range = act_idx < rail_params.rail_l1_count;
    let raw_lvl = select(0u, get_rail_level(act_idx), in_range);
    let valid = in_range && (raw_lvl < CLIPMAP_LEVELS);
    let lvl = select(0u, raw_lvl, valid);
    let linfo = level_metas[lvl];
    let tile_ox = i32(wg_id.x * 4u);
    let tile_oy = i32(wg_id.y * 4u);
    let tile_oz = i32((wg_id.z & 15u) * 4u);
    let lvl_base = lvl * PAGE_SLOTS_PER_LEVEL;

    // Cooperatively load the 6x6x6 halo (216 macro-pages) into workgroup shared memory.
    if (valid) {
        let flat_lid = lid.z * 16u + lid.y * 4u + lid.x;
        for (var idx: u32 = flat_lid; idx < 216u; idx = idx + 64u) {
            let hx = idx % 6u;
            let hy = (idx / 6u) % 6u;
            let hz = idx / 36u;
            let gx = tile_ox + i32(hx) - 1;
            let gy = tile_oy + i32(hy) - 1;
            let gz = tile_oz + i32(hz) - 1;
            let sh_base = idx * L1_RAIL_WORDS;

            if (gx >= 0 && gx < 64 && gy >= 0 && gy < 64 && gz >= 0 && gz < 64) {
                let tpx = (u32(gx) + linfo.origin_mod.x) & 63u;
                let tpy = (u32(gy) + linfo.origin_mod.y) & 63u;
                let tpz = (u32(gz) + linfo.origin_mod.z) & 63u;
                let slot = lvl_base + tpz * 4096u + tpy * 64u + tpx;
                let is_emp = select(0u, 1u, page_grids[slot] == GPU_PAGE_EMPTY);
                sh_l1_empty[idx] = is_emp;
                if (is_emp != 0u) {
                    let g_base = slot * L1_RAIL_WORDS;
                    for (var w: u32 = 0u; w < L1_RAIL_WORDS; w = w + 1u) {
                        sh_l1_rails[sh_base + w] = l1_rails_in[g_base + w];
                    }
                } else {
                    for (var w: u32 = 0u; w < L1_RAIL_WORDS; w = w + 1u) {
                        sh_l1_rails[sh_base + w] = 0u;
                    }
                }
            } else {
                // Outside [0..63]^3 clipmap bounds -> treat as solid barrier (prevents toroidal wrap-around!)
                sh_l1_empty[idx] = 0u;
                for (var w: u32 = 0u; w < L1_RAIL_WORDS; w = w + 1u) {
                    sh_l1_rails[sh_base + w] = 0u;
                }
            }
        }
    }

    workgroupBarrier();

    if (!valid) {
        return;
    }

    let hx = i32(lid.x) + 1;
    let hy = i32(lid.y) + 1;
    let hz = i32(lid.z) + 1;
    let c_idx = u32(hz) * 36u + u32(hy) * 6u + u32(hx);

    let out_tpx = (u32(tile_ox) + lid.x + linfo.origin_mod.x) & 63u;
    let out_tpy = (u32(tile_oy) + lid.y + linfo.origin_mod.y) & 63u;
    let out_tpz = (u32(tile_oz) + lid.z + linfo.origin_mod.z) & 63u;
    let out_base = (lvl_base + out_tpz * 4096u + out_tpy * 64u + out_tpx) * L1_RAIL_WORDS;

    if (sh_l1_empty[c_idx] == 0u) {
        for (var w: u32 = 0u; w < L1_RAIL_WORDS; w = w + 1u) {
            l1_rails_out[out_base + w] = 0u;
        }
        return;
    }

    var packed: array<u32, 5> = array<u32, 5>(0u, 0u, 0u, 0u, 0u);
    var d_idx: u32 = 0u;

    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                if (dx == 0 && dy == 0 && dz == 0) {
                    continue;
                }
                let x_cnt = select(2, 1, dx == 0);
                let y_cnt = select(2, 1, dy == 0);
                let z_cnt = select(2, 1, dz == 0);
                var ok = true;
                var min_n: u32 = 63u;

                for (var iz: i32 = 0; iz < z_cnt; iz = iz + 1) {
                    for (var iy: i32 = 0; iy < y_cnt; iy = iy + 1) {
                        for (var ix: i32 = 0; ix < x_cnt; ix = ix + 1) {
                            if (ix == 0 && iy == 0 && iz == 0) {
                                continue;
                            }
                            let nx = u32(hx + ix * dx);
                            let ny = u32(hy + iy * dy);
                            let nz = u32(hz + iz * dz);
                            let n_idx = nz * 36u + ny * 6u + nx;
                            if (sh_l1_empty[n_idx] == 0u) {
                                ok = false;
                            } else {
                                min_n = min(min_n, read_sh_l1_rail(n_idx, d_idx));
                            }
                        }
                    }
                }

                if (ok) {
                    let val = min(63u, 1u + min_n);
                    let bit_pos = d_idx * 6u;
                    let w = bit_pos >> 5u;
                    let b = bit_pos & 31u;
                    packed[w] = packed[w] | (val << b);
                    if (b > 26u) {
                        packed[w + 1u] = packed[w + 1u] | (val >> (32u - b));
                    }
                }
                d_idx = d_idx + 1u;
            }
        }
    }

    for (var w: u32 = 0u; w < L1_RAIL_WORDS; w = w + 1u) {
        l1_rails_out[out_base + w] = packed[w];
    }
}

/// Pass 2: 26-Direction Cone-Safe L2 Brick-Cell Rail Propagation (all active sub-pages, indirect).
/// Seamlessly couples across neighboring L2 sub-pages AND into neighboring L1 GPU_PAGE_EMPTY macro-pages!
@compute @workgroup_size(4, 4, 4)
fn propagate_l2_rails(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sub_list_idx = wg_id.x;
    let raw_sub_idx = active_sub_list[sub_list_idx];
    var valid = raw_sub_idx < MAX_SUB_PAGES;
    let sub_idx = select(0u, raw_sub_idx, valid);
    let page_info = select(0xFFFFFFFFu, sub_page_meta[sub_idx], valid);
    valid = valid && (page_info != 0xFFFFFFFFu);

    let raw_lvl = (page_info >> 18u) & 63u;
    valid = valid && (raw_lvl < CLIPMAP_LEVELS);
    let lvl = select(0u, raw_lvl, valid);

    let tpx = (page_info >> 12u) & 63u;
    let tpy = (page_info >> 6u) & 63u;
    let tpz = page_info & 63u;
    let lvl_base = lvl * PAGE_SLOTS_PER_LEVEL;
    let cur_pslot = lvl_base + tpz * 4096u + tpy * 64u + tpx;
    if (valid) {
        valid = page_grids[cur_pslot] == (GPU_PAGE_SUB_OFFSET + sub_idx);
    }

    let linfo = level_metas[lvl];
    let lpx = i32((tpx + 64u - linfo.origin_mod.x) & 63u);
    let lpy = i32((tpy + 64u - linfo.origin_mod.y) & 63u);
    let lpz = i32((tpz + 64u - linfo.origin_mod.z) & 63u);

    let oct = wg_id.y & 7u;
    let tile_ox = i32((oct & 1u) * 4u);
    let tile_oy = i32(((oct >> 1u) & 1u) * 4u);
    let tile_oz = i32(((oct >> 2u) & 1u) * 4u);

    // Cooperatively load the 6x6x6 brick halo (216 cells) into workgroup shared memory.
    if (valid) {
        let flat_lid = lid.z * 16u + lid.y * 4u + lid.x;
        for (var idx: u32 = flat_lid; idx < 216u; idx = idx + 64u) {
            let hx = idx % 6u;
            let hy = (idx / 6u) % 6u;
            let hz = idx / 36u;
            let cx = tile_ox + i32(hx) - 1;
            let cy = tile_oy + i32(hy) - 1;
            let cz = tile_oz + i32(hz) - 1;
            let sh_base = idx * L2_RAIL_WORDS;

            let dpx = select(0, -1, cx < 0) + select(0, 1, cx >= 8);
            let dpy = select(0, -1, cy < 0) + select(0, 1, cy >= 8);
            let dpz = select(0, -1, cz < 0) + select(0, 1, cz >= 8);
            let ncx = u32((cx + 8) & 7);
            let ncy = u32((cy + 8) & 7);
            let ncz = u32((cz + 8) & 7);

            if (dpx == 0 && dpy == 0 && dpz == 0) {
                let c_slot = sub_idx * SUB_PAGE_SLOTS + ncz * 64u + ncy * 8u + ncx;
                let is_emp = select(0u, 1u, sub_pages[c_slot] == GPU_CELL_EMPTY);
                sh_l2_empty[idx] = is_emp;
                if (is_emp != 0u) {
                    let g_base = c_slot * L2_RAIL_WORDS;
                    for (var w: u32 = 0u; w < L2_RAIL_WORDS; w = w + 1u) {
                        sh_l2_rails[sh_base + w] = l2_rails_in[g_base + w];
                    }
                } else {
                    for (var w: u32 = 0u; w < L2_RAIL_WORDS; w = w + 1u) {
                        sh_l2_rails[sh_base + w] = 0u;
                    }
                }
            } else {
                let nlx = lpx + dpx;
                let nly = lpy + dpy;
                let nlz = lpz + dpz;
                if (nlx < 0 || nlx >= 64 || nly < 0 || nly >= 64 || nlz < 0 || nlz >= 64) {
                    sh_l2_empty[idx] = 0u;
                    for (var w: u32 = 0u; w < L2_RAIL_WORDS; w = w + 1u) {
                        sh_l2_rails[sh_base + w] = 0u;
                    }
                } else {
                    let ntpx = (u32(nlx) + linfo.origin_mod.x) & 63u;
                    let ntpy = (u32(nly) + linfo.origin_mod.y) & 63u;
                    let ntpz = (u32(nlz) + linfo.origin_mod.z) & 63u;
                    let n_pslot = lvl_base + ntpz * 4096u + ntpy * 64u + ntpx;
                    let n_pval = page_grids[n_pslot];

                    if (n_pval >= GPU_PAGE_SUB_OFFSET) {
                        let n_sub = n_pval - GPU_PAGE_SUB_OFFSET;
                        let c_slot = n_sub * SUB_PAGE_SLOTS + ncz * 64u + ncy * 8u + ncx;
                        let is_emp = select(0u, 1u, sub_pages[c_slot] == GPU_CELL_EMPTY);
                        sh_l2_empty[idx] = is_emp;
                        if (is_emp != 0u) {
                            let g_base = c_slot * L2_RAIL_WORDS;
                            for (var w: u32 = 0u; w < L2_RAIL_WORDS; w = w + 1u) {
                                sh_l2_rails[sh_base + w] = l2_rails_in[g_base + w];
                            }
                        } else {
                            for (var w: u32 = 0u; w < L2_RAIL_WORDS; w = w + 1u) {
                                sh_l2_rails[sh_base + w] = 0u;
                            }
                        }
                    } else if (n_pval == GPU_PAGE_EMPTY) {
                        // Exact L1 -> L2 coupling: synthesize exact brick-space rail clearance inside verified empty macro-pages!
                        sh_l2_empty[idx] = 1u;
                        var syn: array<u32, 7> = array<u32, 7>(0u, 0u, 0u, 0u, 0u, 0u, 0u);
                        var sd: u32 = 0u;
                        for (var sdz: i32 = -1; sdz <= 1; sdz = sdz + 1) {
                            for (var sdy: i32 = -1; sdy <= 1; sdy = sdy + 1) {
                                for (var sdx: i32 = -1; sdx <= 1; sdx = sdx + 1) {
                                    if (sdx == 0 && sdy == 0 && sdz == 0) {
                                        continue;
                                    }
                                    let l1_m = read_global_l1_rail(n_pslot, sd);
                                    var min_rem: u32 = 7u;
                                    if (sdx != 0) {
                                        min_rem = min(min_rem, select(ncx, 7u - ncx, sdx > 0));
                                    }
                                    if (sdy != 0) {
                                        min_rem = min(min_rem, select(ncy, 7u - ncy, sdy > 0));
                                    }
                                    if (sdz != 0) {
                                        min_rem = min(min_rem, select(ncz, 7u - ncz, sdz > 0));
                                    }
                                    let virt = min(255u, min_rem + l1_m * 8u);
                                    let w = sd >> 2u;
                                    let shift = (sd & 3u) * 8u;
                                    syn[w] = syn[w] | (virt << shift);
                                    sd = sd + 1u;
                                }
                            }
                        }
                        for (var w: u32 = 0u; w < L2_RAIL_WORDS; w = w + 1u) {
                            sh_l2_rails[sh_base + w] = syn[w];
                        }
                    } else {
                        sh_l2_empty[idx] = 0u;
                        for (var w: u32 = 0u; w < L2_RAIL_WORDS; w = w + 1u) {
                            sh_l2_rails[sh_base + w] = 0u;
                        }
                    }
                }
            }
        }
    }

    workgroupBarrier();

    if (!valid) {
        return;
    }

    let hx = i32(lid.x) + 1;
    let hy = i32(lid.y) + 1;
    let hz = i32(lid.z) + 1;
    let c_idx = u32(hz) * 36u + u32(hy) * 6u + u32(hx);

    let out_cx = u32(tile_ox) + lid.x;
    let out_cy = u32(tile_oy) + lid.y;
    let out_cz = u32(tile_oz) + lid.z;
    let out_base = (sub_idx * SUB_PAGE_SLOTS + out_cz * 64u + out_cy * 8u + out_cx) * L2_RAIL_WORDS;

    if (sh_l2_empty[c_idx] == 0u) {
        for (var w: u32 = 0u; w < L2_RAIL_WORDS; w = w + 1u) {
            l2_rails_out[out_base + w] = 0u;
        }
        return;
    }

    var packed: array<u32, 7> = array<u32, 7>(0u, 0u, 0u, 0u, 0u, 0u, 0u);
    var d_idx: u32 = 0u;

    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                if (dx == 0 && dy == 0 && dz == 0) {
                    continue;
                }
                let x_cnt = select(2, 1, dx == 0);
                let y_cnt = select(2, 1, dy == 0);
                let z_cnt = select(2, 1, dz == 0);
                var ok = true;
                var min_n: u32 = 255u;

                for (var iz: i32 = 0; iz < z_cnt; iz = iz + 1) {
                    for (var iy: i32 = 0; iy < y_cnt; iy = iy + 1) {
                        for (var ix: i32 = 0; ix < x_cnt; ix = ix + 1) {
                            if (ix == 0 && iy == 0 && iz == 0) {
                                continue;
                            }
                            let nx = u32(hx + ix * dx);
                            let ny = u32(hy + iy * dy);
                            let nz = u32(hz + iz * dz);
                            let n_idx = nz * 36u + ny * 6u + nx;
                            if (sh_l2_empty[n_idx] == 0u) {
                                ok = false;
                            } else {
                                min_n = min(min_n, read_sh_l2_rail(n_idx, d_idx));
                            }
                        }
                    }
                }

                if (ok) {
                    let val = min(255u, 1u + min_n);
                    let w = d_idx >> 2u;
                    let shift = (d_idx & 3u) * 8u;
                    packed[w] = packed[w] | (val << shift);
                }
                d_idx = d_idx + 1u;
            }
        }
    }

    for (var w: u32 = 0u; w < L2_RAIL_WORDS; w = w + 1u) {
        l2_rails_out[out_base + w] = packed[w];
    }
}
