// 26-Direction Cone-Safe Cell Rail Propagation System (Dual-Level L1 64^3 + L2 8^3)
//
// Cache-Optimal Direction-Major SoA + 4x4x4 Bricklet Swizzle + 4-bit Linear (0..15)
// + 24-Slot Active L1 Pool + Single-Buffer In-Place Monotonic Gauss-Seidel:
//   - L1: 26 dir planes x 24 active slots x 4,096 4x4x4 bricklets x 8 u32 (32 B/bricklet) = 78.0 MiB
//   - L2: 26 dir planes x 32,768 sub-pages x 8 4x4x4 octants x 8 u32 (32 B/octant)        = 208.0 MiB
//   - Total Rail VRAM: 286.0 MiB (5.0x reduction from 1,436 MiB ping-pong AoS!)
//
// Every 4x4x4 bricklet/octant occupies 1 exact 32-byte GPU memory sector per direction plane,
// so a 32-thread warp marching coherent primary rays fetches 100% useful data for (idx1, idx2, idx3)
// with zero wasted bandwidth on the other 23 directions.
//
// Because clear_reclaimed_* zeros dirty/reclaimed cells in a separate pass BEFORE propagation,
// empty cell clearance grows monotonically (0 <= v_old <= v_new <= true_clearance), making
// single-buffer in-place Gauss-Seidel 100% race-free (each workgroup owns 1 exclusive 4x4x4 block)
// and 100% mathematically cone-safe while converging in <= 20 iterations.

struct LevelMeta {
    rel_origin_voxel: vec4<f32>,
    origin_mod: vec4<u32>, // xyz = toroidal origin mod 64, w = rail_slot + 1 (1..=24 active, 0 inactive)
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
const L1_RAIL_SLOTS: u32 = 24u;            // Max active clipmap levels pooled at once
const PAGE_SLOTS_PER_LEVEL: u32 = 262144u; // 64^3
const L1_WORDS_PER_SLOT: u32 = 32768u;     // 64^3 * 4 bits / 32 bits = 32,768 u32 (128 KiB/plane/slot)
const SUB_PAGE_SLOTS: u32 = 512u;          // 8^3
const L2_WORDS_PER_SUB: u32 = 64u;         // 8^3 * 4 bits / 32 bits = 64 u32 (256 B/plane/sub)
const MAX_SUB_PAGES: u32 = 32768u;
const NUM_RAIL_DIRS: u32 = 26u;

const GPU_PAGE_EMPTY: u32 = 1u;
const GPU_PAGE_SUB_OFFSET: u32 = 4u;
const GPU_CELL_EMPTY: u32 = 1u;
const GPU_CELL_BRICK_OFFSET: u32 = 3u;
const GPU_CELL_PLANE_FLAG: u32 = 0x40000000u;
const GPU_CELL_BRICK_MASK: u32 = 0x3FFFFFFFu;
const GPU_CELL_UNBAKED_FLAG: u32 = 0x80000000u;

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
@group(0) @binding(10) var<storage, read_write> l1_rails: array<u32>;
@group(0) @binding(11) var<storage, read_write> l2_rails: array<u32>;
@group(0) @binding(12) var<storage, read> brick_planes: array<u32>;
@group(0) @binding(18) var<uniform> rail_params: RailParamsGpu;

// Tiny shared memory (~3.7 KB per workgroup -> high SM occupancy!)
var<workgroup> sh_flag: array<u32, 216>;  // L1 empty bit OR L2 kind (0=blocked, 1=L2 empty, 2=L1 empty, 3=planar brick)
var<workgroup> sh_ref: array<u32, 216>;   // L1 swizzled cell OR L2 packed (sub/l1_cell + ncx/ncy/ncz)
var<workgroup> sh_dir: array<u32, 216>;   // Current direction plane's 4-bit halo values
var<workgroup> sh_plane: array<u32, 216>; // Packed 4-byte conservative brick plane for kind == 3u
var<workgroup> sh_out: array<u32, 64>;    // Output 4x4x4 bricklet/octant values (or dirty mask in clear)

fn unpack_brick_plane_rail(packed: u32) -> vec4<f32> {
    let qx = f32(packed & 255u) * (1.0 / 127.0) - 1.0;
    let qy = f32((packed >> 8u) & 255u) * (1.0 / 127.0) - 1.0;
    var n = vec3<f32>(qx, qy, 1.0 - abs(qx) - abs(qy));
    let t = clamp(-n.z, 0.0, 1.0);
    n.x = n.x + select(t, -t, n.x >= 0.0);
    n.y = n.y + select(t, -t, n.y >= 0.0);
    let dq = f32((packed >> 16u) & 0x7FFFu) * (2.0 / 32767.0) - 1.0;
    return vec4<f32>(normalize(n), dq);
}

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

fn l1_swizzle_cell(tpx: u32, tpy: u32, tpz: u32) -> u32 {
    let b_idx = ((tpz >> 2u) << 8u) | ((tpy >> 2u) << 4u) | (tpx >> 2u);
    let l_idx = ((tpz & 3u) << 4u) | ((tpy & 3u) << 2u) | (tpx & 3u);
    return (b_idx << 6u) | l_idx;
}

fn l2_swizzle_cell(cx: u32, cy: u32, cz: u32) -> u32 {
    let oct = ((cz >> 2u) << 2u) | ((cy >> 2u) << 1u) | (cx >> 2u);
    let l_idx = ((cz & 3u) << 4u) | ((cy & 3u) << 2u) | (cx & 3u);
    return (oct << 6u) | l_idx;
}

/// Clears dirty scrolled-out toroidal slices in the single Direction-Major SoA L1 rail buffer.
/// Dispatched (16, 16, 16 * reclaim_count) with @workgroup_size(4, 4, 4) -> 1 workgroup per exact 4x4x4 bricklet.
@compute @workgroup_size(4, 4, 4)
fn clear_reclaimed_l1_rails(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let task_idx = wg_id.z >> 4u;
    var valid = task_idx < classify_params.reclaim_count;
    let task = reclaim_tasks[select(0u, task_idx, valid)];
    valid = valid && (task.level < CLIPMAP_LEVELS);
    let lvl = select(0u, task.level, valid);
    let rail_slot_p1 = select(0u, level_metas[lvl].origin_mod.w, valid);
    valid = valid && (rail_slot_p1 != 0u);

    let bx = wg_id.x;
    let by = wg_id.y;
    let bz = wg_id.z & 15u;
    let tx = (bx << 2u) | lid.x;
    let ty = (by << 2u) | lid.y;
    let tz = (bz << 2u) | lid.z;
    let flat_lid = (lid.z << 4u) | (lid.y << 2u) | lid.x;

    var dirty = false;
    if (valid) {
        dirty = task.full_clear != 0u;
        if (!dirty) {
            dirty = bit64_set(task.x_mask_lo, task.x_mask_hi, tx)
                || bit64_set(task.y_mask_lo, task.y_mask_hi, ty)
                || bit64_set(task.z_mask_lo, task.z_mask_hi, tz);
        }
    }
    sh_out[flat_lid] = select(0u, 1u, dirty);

    workgroupBarrier();

    if (valid && flat_lid < 8u) {
        let base_nib = flat_lid << 3u;
        var keep_mask: u32 = 0u;
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            if (sh_out[base_nib + i] == 0u) {
                keep_mask = keep_mask | (0xFu << (i * 4u));
            }
        }
        if (keep_mask != 0xFFFFFFFFu) {
            let rail_slot = rail_slot_p1 - 1u;
            let b_idx = (bz << 8u) | (by << 4u) | bx;
            let word_in_slot = (b_idx << 3u) | flat_lid;
            if (keep_mask == 0u) {
                for (var d: u32 = 0u; d < NUM_RAIL_DIRS; d = d + 1u) {
                    let g_word = (d * L1_RAIL_SLOTS + rail_slot) * L1_WORDS_PER_SLOT + word_in_slot;
                    l1_rails[g_word] = 0u;
                }
            } else {
                for (var d: u32 = 0u; d < NUM_RAIL_DIRS; d = d + 1u) {
                    let g_word = (d * L1_RAIL_SLOTS + rail_slot) * L1_WORDS_PER_SLOT + word_in_slot;
                    l1_rails[g_word] = l1_rails[g_word] & keep_mask;
                }
            }
        }
    }
}

/// Clears all 26 direction planes for every freed or evicted L2 sub-page.
/// Dispatched indirectly (reclaim_sub_count, 1, 1) with @workgroup_size(64, 1, 1) -> 1 thread per u32 word!
@compute @workgroup_size(64, 1, 1)
fn clear_reclaimed_l2_rails(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sub_idx = reclaim_sub_queue[wg_id.x];
    if (sub_idx >= MAX_SUB_PAGES) {
        return;
    }
    let word_in_sub = lid.x; // 0..63
    for (var d: u32 = 0u; d < NUM_RAIL_DIRS; d = d + 1u) {
        let g_word = (d * MAX_SUB_PAGES + sub_idx) * L2_WORDS_PER_SUB + word_in_sub;
        l2_rails[g_word] = 0u;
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

/// Populates indirect dispatch args for `propagate_l2_rails`: (cnt <= 32768, 8 octants, 1).
@compute @workgroup_size(1, 1, 1)
fn prepare_l2_rails_indirect() {
    let cnt = min(atomicLoad(&rail_state[0]), MAX_SUB_PAGES);
    l2_rails_indirect[0] = cnt;
    l2_rails_indirect[1] = 8u;
    l2_rails_indirect[2] = 1u;
    l2_rails_indirect[3] = cnt;
}

/// Pass 1: 26-Direction Cone-Safe L1 Macro-Page Rail Propagation (In-Place Monotonic Gauss-Seidel).
/// Dispatched in TOROIDAL bricklet space (16, 16, 16 * rail_l1_count) so each workgroup owns
/// 1 exact aligned 4x4x4 toroidal bricklet (8 contiguous u32s per direction plane -> ZERO write races).
/// Logical [0..63]^3 clipmap walls are enforced via origin_mod to prevent toroidal wrap-around leaks.
@compute @workgroup_size(4, 4, 4)
fn propagate_l1_rails(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let act_idx = wg_id.z >> 4u;
    let in_range = act_idx < rail_params.rail_l1_count;
    let raw_lvl = select(0u, get_rail_level(act_idx), in_range);
    var valid = in_range && (raw_lvl < CLIPMAP_LEVELS);
    let lvl = select(0u, raw_lvl, valid);
    let linfo = level_metas[lvl];
    let rail_slot_p1 = select(0u, linfo.origin_mod.w, valid);
    valid = valid && (rail_slot_p1 != 0u);
    let rail_slot = select(0u, rail_slot_p1 - 1u, valid);

    let bx = wg_id.x;
    let by = wg_id.y;
    let bz = wg_id.z & 15u;
    let b_idx = (bz << 8u) | (by << 4u) | bx;
    let tp0x = bx << 2u;
    let tp0y = by << 2u;
    let tp0z = bz << 2u;
    let lvl_base = lvl * PAGE_SLOTS_PER_LEVEL;
    let flat_lid = (lid.z << 4u) | (lid.y << 2u) | lid.x;

    // Preload 6x6x6 toroidal halo occupancy & swizzled cell indices ONCE across all 26 directions.
    if (valid) {
        for (var idx: u32 = flat_lid; idx < 216u; idx = idx + 64u) {
            let hx = idx % 6u;
            let hy = (idx / 6u) % 6u;
            let hz = idx / 36u;
            let htpx = (tp0x + hx + 63u) & 63u;
            let htpy = (tp0y + hy + 63u) & 63u;
            let htpz = (tp0z + hz + 63u) & 63u;
            let slot = lvl_base + htpz * 4096u + htpy * 64u + htpx;
            sh_flag[idx] = select(0u, 1u, page_grids[slot] == GPU_PAGE_EMPTY);
            sh_ref[idx] = l1_swizzle_cell(htpx, htpy, htpz);
        }
    }

    workgroupBarrier();

    let hx = i32(lid.x) + 1;
    let hy = i32(lid.y) + 1;
    let hz = i32(lid.z) + 1;
    let c_idx = u32(hz) * 36u + u32(hy) * 6u + u32(hx);

    let out_tpx = tp0x | lid.x;
    let out_tpy = tp0y | lid.y;
    let out_tpz = tp0z | lid.z;
    let lx = i32((out_tpx + 64u - linfo.origin_mod.x) & 63u);
    let ly = i32((out_tpy + 64u - linfo.origin_mod.y) & 63u);
    let lz = i32((out_tpz + 64u - linfo.origin_mod.z) & 63u);

    let self_empty = valid && (sh_flag[c_idx] != 0u);

    var d_idx: u32 = 0u;
    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                if (dx == 0 && dy == 0 && dz == 0) {
                    continue;
                }
                let plane_slot_base = (d_idx * L1_RAIL_SLOTS + rail_slot) * L1_WORDS_PER_SLOT;

                // 1. Load 6x6x6 halo for ONLY direction plane `d_idx`
                if (valid) {
                    for (var idx: u32 = flat_lid; idx < 216u; idx = idx + 64u) {
                        if (sh_flag[idx] != 0u) {
                            let h_cell = sh_ref[idx];
                            let word = l1_rails[plane_slot_base + (h_cell >> 3u)];
                            sh_dir[idx] = (word >> ((h_cell & 7u) * 4u)) & 15u;
                        } else {
                            sh_dir[idx] = 0u;
                        }
                    }
                }

                workgroupBarrier();

                // 2. Compute cone-safe 4-bit clearance for direction `d_idx`
                if (valid) {
                    var out_val: u32 = 0u;
                    if (self_empty) {
                        let x_cnt = select(2, 1, dx == 0);
                        let y_cnt = select(2, 1, dy == 0);
                        let z_cnt = select(2, 1, dz == 0);
                        var ok = true;
                        var min_n: u32 = 15u;

                        for (var iz: i32 = 0; iz < z_cnt; iz = iz + 1) {
                            for (var iy: i32 = 0; iy < y_cnt; iy = iy + 1) {
                                for (var ix: i32 = 0; ix < x_cnt; ix = ix + 1) {
                                    if (ix == 0 && iy == 0 && iz == 0) {
                                        continue;
                                    }
                                    let nlx = lx + ix * dx;
                                    let nly = ly + iy * dy;
                                    let nlz = lz + iz * dz;
                                    if (nlx < 0 || nlx >= 64 || nly < 0 || nly >= 64 || nlz < 0 || nlz >= 64) {
                                        ok = false;
                                    } else {
                                        let nx = u32(hx + ix * dx);
                                        let ny = u32(hy + iy * dy);
                                        let nz = u32(hz + iz * dz);
                                        let n_idx = nz * 36u + ny * 6u + nx;
                                        if (sh_flag[n_idx] == 0u) {
                                            ok = false;
                                        } else {
                                            min_n = min(min_n, sh_dir[n_idx]);
                                        }
                                    }
                                }
                            }
                        }

                        if (ok) {
                            out_val = min(15u, 1u + min_n);
                        }
                    }
                    sh_out[flat_lid] = out_val;
                }

                workgroupBarrier();

                // 3. Coalesced 32-byte sector write (8 threads pack 8 nibbles each -> 8 contiguous u32s)
                if (valid && flat_lid < 8u) {
                    let base_nib = flat_lid << 3u;
                    let packed = (sh_out[base_nib] & 15u)
                        | ((sh_out[base_nib + 1u] & 15u) << 4u)
                        | ((sh_out[base_nib + 2u] & 15u) << 8u)
                        | ((sh_out[base_nib + 3u] & 15u) << 12u)
                        | ((sh_out[base_nib + 4u] & 15u) << 16u)
                        | ((sh_out[base_nib + 5u] & 15u) << 20u)
                        | ((sh_out[base_nib + 6u] & 15u) << 24u)
                        | ((sh_out[base_nib + 7u] & 15u) << 28u);
                    l1_rails[plane_slot_base + (b_idx << 3u) + flat_lid] = packed;
                }

                d_idx = d_idx + 1u;
            }
        }
    }
}

/// Pass 2: 26-Direction Cone-Safe L2 Brick-Cell Rail Propagation (In-Place Monotonic Gauss-Seidel).
/// Dispatched indirectly (active_sub_cnt, 8 octants, 1) so each workgroup exclusively owns
/// 1 exact aligned 4x4x4 octant (8 contiguous u32s per direction plane -> ZERO write races).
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
    let l1_rail_slot_p1 = linfo.origin_mod.w;
    let lpx = i32((tpx + 64u - linfo.origin_mod.x) & 63u);
    let lpy = i32((tpy + 64u - linfo.origin_mod.y) & 63u);
    let lpz = i32((tpz + 64u - linfo.origin_mod.z) & 63u);

    let oct = wg_id.y & 7u;
    let tile_ox = i32((oct & 1u) * 4u);
    let tile_oy = i32(((oct >> 1u) & 1u) * 4u);
    let tile_oz = i32(((oct >> 2u) & 1u) * 4u);
    let flat_lid = (lid.z << 4u) | (lid.y << 2u) | lid.x;

    // Preload 6x6x6 brick-cell halo topology ONCE across all 26 directions.
    if (valid) {
        for (var idx: u32 = flat_lid; idx < 216u; idx = idx + 64u) {
            let hx = idx % 6u;
            let hy = (idx / 6u) % 6u;
            let hz = idx / 36u;
            let cx = tile_ox + i32(hx) - 1;
            let cy = tile_oy + i32(hy) - 1;
            let cz = tile_oz + i32(hz) - 1;

            let dpx = select(0, -1, cx < 0) + select(0, 1, cx >= 8);
            let dpy = select(0, -1, cy < 0) + select(0, 1, cy >= 8);
            let dpz = select(0, -1, cz < 0) + select(0, 1, cz >= 8);
            let ncx = u32((cx + 8) & 7);
            let ncy = u32((cy + 8) & 7);
            let ncz = u32((cz + 8) & 7);

            if (dpx == 0 && dpy == 0 && dpz == 0) {
                let c_slot = sub_idx * SUB_PAGE_SLOTS + ncz * 64u + ncy * 8u + ncx;
                let c_val = sub_pages[c_slot];
                if (c_val == GPU_CELL_EMPTY) {
                    sh_flag[idx] = 1u;
                    sh_ref[idx] = (sub_idx << 9u) | l2_swizzle_cell(ncx, ncy, ncz);
                    sh_plane[idx] = 0u;
                } else if (c_val < GPU_CELL_UNBAKED_FLAG && (c_val & GPU_CELL_PLANE_FLAG) != 0u) {
                    let b_idx = (c_val & GPU_CELL_BRICK_MASK) - GPU_CELL_BRICK_OFFSET;
                    sh_flag[idx] = 3u;
                    sh_ref[idx] = (sub_idx << 9u) | l2_swizzle_cell(ncx, ncy, ncz);
                    sh_plane[idx] = brick_planes[b_idx];
                } else {
                    sh_flag[idx] = 0u;
                    sh_ref[idx] = 0u;
                    sh_plane[idx] = 0u;
                }
            } else {
                let nlx = lpx + dpx;
                let nly = lpy + dpy;
                let nlz = lpz + dpz;
                if (nlx < 0 || nlx >= 64 || nly < 0 || nly >= 64 || nlz < 0 || nlz >= 64) {
                    sh_flag[idx] = 0u;
                    sh_ref[idx] = 0u;
                    sh_plane[idx] = 0u;
                } else {
                    let ntpx = (u32(nlx) + linfo.origin_mod.x) & 63u;
                    let ntpy = (u32(nly) + linfo.origin_mod.y) & 63u;
                    let ntpz = (u32(nlz) + linfo.origin_mod.z) & 63u;
                    let n_pslot = lvl_base + ntpz * 4096u + ntpy * 64u + ntpx;
                    let n_pval = page_grids[n_pslot];

                    if (n_pval >= GPU_PAGE_SUB_OFFSET) {
                        let n_sub = n_pval - GPU_PAGE_SUB_OFFSET;
                        let c_slot = n_sub * SUB_PAGE_SLOTS + ncz * 64u + ncy * 8u + ncx;
                        let c_val = sub_pages[c_slot];
                        if (c_val == GPU_CELL_EMPTY) {
                            sh_flag[idx] = 1u;
                            sh_ref[idx] = (n_sub << 9u) | l2_swizzle_cell(ncx, ncy, ncz);
                            sh_plane[idx] = 0u;
                        } else if (c_val < GPU_CELL_UNBAKED_FLAG && (c_val & GPU_CELL_PLANE_FLAG) != 0u) {
                            let b_idx = (c_val & GPU_CELL_BRICK_MASK) - GPU_CELL_BRICK_OFFSET;
                            sh_flag[idx] = 3u;
                            sh_ref[idx] = (n_sub << 9u) | l2_swizzle_cell(ncx, ncy, ncz);
                            sh_plane[idx] = brick_planes[b_idx];
                        } else {
                            sh_flag[idx] = 0u;
                            sh_ref[idx] = 0u;
                            sh_plane[idx] = 0u;
                        }
                    } else if (n_pval == GPU_PAGE_EMPTY) {
                        // L1 -> L2 coupling: pack 18-bit L1 swizzled cell + 9-bit local (ncz, ncy, ncx)
                        sh_flag[idx] = 2u;
                        sh_ref[idx] = (l1_swizzle_cell(ntpx, ntpy, ntpz) << 9u)
                            | (ncz << 6u)
                            | (ncy << 3u)
                            | ncx;
                        sh_plane[idx] = 0u;
                    } else {
                        sh_flag[idx] = 0u;
                        sh_ref[idx] = 0u;
                        sh_plane[idx] = 0u;
                    }
                }
            }
        }
    }

    workgroupBarrier();

    let hx = i32(lid.x) + 1;
    let hy = i32(lid.y) + 1;
    let hz = i32(lid.z) + 1;
    let c_idx = u32(hz) * 36u + u32(hy) * 6u + u32(hx);
    let self_kind = select(0u, sh_flag[c_idx], valid);
    let self_packed = select(0u, sh_plane[c_idx], self_kind == 3u);
    let self_oct = self_packed & 0xFFFFu;
    let self_plane = select(vec4<f32>(0.0, 1.0, 0.0, 1.0), unpack_brick_plane_rail(self_packed), self_kind == 3u);
    let self_all_empty = (self_kind == 3u) && (self_plane.w < -0.95);

    var d_idx: u32 = 0u;
    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                if (dx == 0 && dy == 0 && dz == 0) {
                    continue;
                }
                let l2_plane_base = d_idx * MAX_SUB_PAGES;
                let l1_plane_slot_base = select(
                    0u,
                    (d_idx * L1_RAIL_SLOTS + (l1_rail_slot_p1 - 1u)) * L1_WORDS_PER_SLOT,
                    l1_rail_slot_p1 != 0u,
                );

                // 1. Load 6x6x6 halo values for ONLY direction plane `d_idx`
                if (valid) {
                    for (var idx: u32 = flat_lid; idx < 216u; idx = idx + 64u) {
                        let kind = sh_flag[idx];
                        if (kind == 1u || kind == 3u) {
                            let r = sh_ref[idx];
                            let h_sub = r >> 9u;
                            let h_cell = r & 511u;
                            let word = l2_rails[(l2_plane_base + h_sub) * L2_WORDS_PER_SUB + (h_cell >> 3u)];
                            sh_dir[idx] = (word >> ((h_cell & 7u) * 4u)) & 15u;
                        } else if (kind == 2u) {
                            let r = sh_ref[idx];
                            let l1_cell = r >> 9u;
                            let ncx = r & 7u;
                            let ncy = (r >> 3u) & 7u;
                            let ncz = (r >> 6u) & 7u;
                            var l1_m: u32 = 0u;
                            if (l1_rail_slot_p1 != 0u) {
                                let l1_w = l1_rails[l1_plane_slot_base + (l1_cell >> 3u)];
                                l1_m = (l1_w >> ((l1_cell & 7u) * 4u)) & 15u;
                            }
                            var min_rem: u32 = 7u;
                            if (dx != 0) {
                                min_rem = min(min_rem, select(ncx, 7u - ncx, dx > 0));
                            }
                            if (dy != 0) {
                                min_rem = min(min_rem, select(ncy, 7u - ncy, dy > 0));
                            }
                            if (dz != 0) {
                                min_rem = min(min_rem, select(ncz, 7u - ncz, dz > 0));
                            }
                            sh_dir[idx] = min(15u, min_rem + l1_m * 8u);
                        } else {
                            sh_dir[idx] = 0u;
                        }
                    }
                }

                workgroupBarrier();

                // 2. Compute cone-safe 4-bit clearance for direction `d_idx`
                if (valid) {
                    var out_val: u32 = 0u;
                    if (self_kind == 1u) {
                        // Standard L2 empty cell: ONLY propagate through strictly empty cells (kind 1 or 2)
                        let x_cnt = select(2, 1, dx == 0);
                        let y_cnt = select(2, 1, dy == 0);
                        let z_cnt = select(2, 1, dz == 0);
                        var ok = true;
                        var min_n: u32 = 15u;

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
                                    let nk = sh_flag[n_idx];
                                    if (nk != 1u && nk != 2u) {
                                        ok = false;
                                    } else {
                                        min_n = min(min_n, sh_dir[n_idx]);
                                    }
                                }
                            }
                        }

                        if (ok) {
                            out_val = min(15u, 1u + min_n);
                        }
                    } else if (self_kind == 3u) {
                        // Watertight planar brick cell:
                        // - All-empty bricks (d < -0.95) pass through empty cells & other all-empty bricks in all 26 dirs.
                        // - Surface planar bricks require dot(dir, N) >= 0 and propagate into empty cells, all-empty bricks,
                        //   or same-normal planar bricks with monotonically non-rising half-space: d_B <= d_A - dot(off, N).
                        let dir_v = vec3<f32>(f32(dx), f32(dy), f32(dz));
                        let dir_ok = self_all_empty || (dot(dir_v, self_plane.xyz) >= -1e-5);
                        if (dir_ok) {
                            let x_cnt = select(2, 1, dx == 0);
                            let y_cnt = select(2, 1, dy == 0);
                            let z_cnt = select(2, 1, dz == 0);
                            var ok = true;
                            var min_n: u32 = 15u;

                            for (var iz: i32 = 0; iz < z_cnt; iz = iz + 1) {
                                for (var iy: i32 = 0; iy < y_cnt; iy = iy + 1) {
                                    for (var ix: i32 = 0; ix < x_cnt; ix = ix + 1) {
                                        if (ix == 0 && iy == 0 && iz == 0) {
                                            continue;
                                        }
                                        let ox = ix * dx;
                                        let oy = iy * dy;
                                        let oz = iz * dz;
                                        let nx = u32(hx + ox);
                                        let ny = u32(hy + oy);
                                        let nz = u32(hz + oz);
                                        let n_idx = nz * 36u + ny * 6u + nx;
                                        let nk = sh_flag[n_idx];
                                        if (nk == 1u || nk == 2u) {
                                            min_n = min(min_n, sh_dir[n_idx]);
                                        } else if (nk == 3u) {
                                            let np = sh_plane[n_idx];
                                            let n_d = f32((np >> 16u) & 0x7FFFu) * (2.0 / 32767.0) - 1.0;
                                            if (n_d < -0.95) {
                                                min_n = min(min_n, sh_dir[n_idx]);
                                            } else if (!self_all_empty && (np & 0xFFFFu) == self_oct) {
                                                let off = vec3<f32>(f32(ox), f32(oy), f32(oz));
                                                if (n_d <= self_plane.w - dot(off, self_plane.xyz) + 1e-5) {
                                                    min_n = min(min_n, sh_dir[n_idx]);
                                                } else {
                                                    ok = false;
                                                }
                                            } else {
                                                ok = false;
                                            }
                                        } else {
                                            ok = false;
                                        }
                                    }
                                }
                            }

                            if (ok) {
                                out_val = min(15u, 1u + min_n);
                            }
                        }
                    }
                    sh_out[flat_lid] = out_val;
                }

                workgroupBarrier();

                // 3. Coalesced 32-byte octant sector write (8 threads pack 8 nibbles each -> 8 contiguous u32s)
                if (valid && flat_lid < 8u) {
                    let base_nib = flat_lid << 3u;
                    let packed = (sh_out[base_nib] & 15u)
                        | ((sh_out[base_nib + 1u] & 15u) << 4u)
                        | ((sh_out[base_nib + 2u] & 15u) << 8u)
                        | ((sh_out[base_nib + 3u] & 15u) << 12u)
                        | ((sh_out[base_nib + 4u] & 15u) << 16u)
                        | ((sh_out[base_nib + 5u] & 15u) << 20u)
                        | ((sh_out[base_nib + 6u] & 15u) << 24u)
                        | ((sh_out[base_nib + 7u] & 15u) << 28u);
                    l2_rails[(l2_plane_base + sub_idx) * L2_WORDS_PER_SUB + (oct << 3u) + flat_lid] = packed;
                }

                d_idx = d_idx + 1u;
            }
        }
    }
}
