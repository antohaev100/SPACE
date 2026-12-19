#!/usr/bin/env python3
"""
Advanced Temporal Anomaly Detection & Visualization Suite for SPACE benchmarks.

Pairs fast CPU baselines (OpenCV DIS / Farneback) with optional GPU-accelerated
models (PyTorch RAFT optical flow + LPIPS / MobileNetV3 perceptual diff) on Google Colab.

Detection methods:
  1. Motion-compensated residual: |Frame_N - Warp(Frame_{N-1}, flow)|
  2. Motion-aligned temporal max-min pooling over a 3..5 frame rolling window
  3. Forward-backward optical flow consistency check (occlusions / tearing)
  4. Flow-field spikes: horizontal-band tearing seams & sudden stutter/freeze drops
  5. Optional GPU perceptual/feature diff (LPIPS or MobileNetV3 intermediate features)

Image representations emitted per analyzed anomaly window:
  1. Heatmap (Inferno / Magma / Turbo) for warped residual & max-min range
  2. Red-cyan alpha anomaly overlay (dimmed gray + red warp error + cyan FB mismatch)
  3. HSV optical flow visualization (hue = direction, value = speed)
  4. Temporal RGB packing (Warped N-1 in R, N in G, Warped N+1 in B)
  5. Signed difference map (diverging blue <-> neutral gray <-> red)
  6. 3x2 composite diagnostic grid combining all key views

Usage:
    python tools/anomaly_analyzer.py run_artifacts --flow dis --colormap inferno
    python tools/anomaly_analyzer.py run_artifacts --flow raft --perceptual --window 5
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any

import cv2
import numpy as np


# --- Optional GPU Backends (RAFT Optical Flow & Perceptual Embeddings) ---


def _try_load_raft():
    try:
        import torch
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

        if not torch.cuda.is_available():
            return None, None, "CUDA not available"
        device = torch.device("cuda")
        weights = Raft_Small_Weights.DEFAULT
        model = raft_small(weights=weights, progress=False).to(device).eval()
        transforms = weights.transforms()
        return (model, transforms, device), None, None
    except Exception as exc:
        return None, None, str(exc)


def _try_load_perceptual():
    try:
        import torch

        if not torch.cuda.is_available():
            return None, None, "CUDA not available"
        device = torch.device("cuda")
        try:
            import lpips  # type: ignore

            loss_fn = lpips.LPIPS(net="alex").to(device).eval()
            return ("lpips", loss_fn, device), "lpips", None
        except Exception:
            from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

            weights = MobileNet_V3_Small_Weights.DEFAULT
            net = mobilenet_v3_small(weights=weights).features[:7].to(device).eval()
            return ("mobilenet_v3", net, device), "mobilenet_v3", None
    except Exception as exc:
        return None, None, str(exc)


# --- Optical Flow & Warping ---


def compute_flow_cv(
    prev_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    method: str,
    dis_instance: Any = None,
) -> np.ndarray:
    prev_g = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    curr_g = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)
    if method == "dis":
        if dis_instance is None:
            dis_instance = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        return dis_instance.calc(prev_g, curr_g, None).astype(np.float32)
    # Farneback baseline
    return cv2.calcOpticalFlowFarneback(
        prev_g,
        curr_g,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    ).astype(np.float32)


def compute_flow_raft(
    prev_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    raft_bundle: tuple[Any, Any, Any],
) -> np.ndarray:
    import torch

    model, transforms, device = raft_bundle
    h, w = prev_bgr.shape[:2]
    # RAFT expects dimensions divisible by 8
    ph = (8 - h % 8) % 8
    pw = (8 - w % 8) % 8
    p_rgb = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2RGB)
    c_rgb = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2RGB)
    t1 = torch.from_numpy(p_rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    t2 = torch.from_numpy(c_rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    if ph or pw:
        t1 = torch.nn.functional.pad(t1, (0, pw, 0, ph), mode="replicate")
        t2 = torch.nn.functional.pad(t2, (0, pw, 0, ph), mode="replicate")
    t1, t2 = transforms(t1, t2)
    with torch.no_grad():
        preds = model(t1, t2)
        flow = preds[-1][0, :, :h, :w].permute(1, 2, 0).cpu().numpy()
    return flow.astype(np.float32)


def warp_frame(src: np.ndarray, flow_src_to_dst: np.ndarray) -> np.ndarray:
    """Backward-warps `src` into `dst` coordinates using `flow_src_to_dst` (dst <- src)."""
    h, w = src.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x - flow_src_to_dst[..., 0]
    map_y = grid_y - flow_src_to_dst[..., 1]
    return cv2.remap(
        src,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def forward_backward_error(flow_fwd: np.ndarray, flow_bwd: np.ndarray) -> np.ndarray:
    """Round-trip consistency error: ||F_fwd(x) + F_bwd(x + F_fwd(x))||."""
    h, w = flow_fwd.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx = grid_x + flow_fwd[..., 0]
    my = grid_y + flow_fwd[..., 1]
    bwd_warped = cv2.remap(
        flow_bwd,
        mx,
        my,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    round_trip = flow_fwd + bwd_warped
    return np.linalg.norm(round_trip, axis=-1)


def detect_flow_spikes(
    flow_fwd: np.ndarray,
    prev_med_mag: float | None,
) -> dict[str, Any]:
    """Detects horizontal-band tearing seams and sudden stutter/freeze drops."""
    mag = np.linalg.norm(flow_fwd, axis=-1)
    row_mag = np.median(mag, axis=1)
    row_dx = np.abs(np.diff(row_mag))
    tearing_score = float(np.max(row_dx)) if row_dx.size > 0 else 0.0
    tearing_row = int(np.argmax(row_dx)) if row_dx.size > 0 else -1

    # Horizontal angular discontinuity across rows
    ang = np.arctan2(flow_fwd[..., 1], flow_fwd[..., 0])
    row_sin = np.median(np.sin(ang), axis=1)
    row_cos = np.median(np.cos(ang), axis=1)
    dir_jump = np.hypot(np.diff(row_sin), np.diff(row_cos))
    dir_spike = float(np.max(dir_jump)) if dir_jump.size > 0 else 0.0

    med_mag = float(np.median(mag))
    stutter_detected = False
    if prev_med_mag is not None and prev_med_mag > 1.5 and med_mag < prev_med_mag * 0.12:
        stutter_detected = True

    return {
        "median_flow_mag": round(med_mag, 4),
        "tearing_mag_jump": round(tearing_score, 4),
        "tearing_dir_jump": round(dir_spike, 4),
        "tearing_row": tearing_row,
        "tearing_detected": bool(tearing_score > 6.0 or (dir_spike > 1.1 and tearing_score > 2.5)),
        "stutter_detected": stutter_detected,
    }


def compute_perceptual_diff(
    a_bgr: np.ndarray,
    b_bgr: np.ndarray,
    bundle: tuple[str, Any, Any],
) -> float:
    import torch

    kind, model, device = bundle
    a_rgb = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    b_rgb = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    ta = torch.from_numpy(a_rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    tb = torch.from_numpy(b_rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        if kind == "lpips":
            dist = model(ta * 2.0 - 1.0, tb * 2.0 - 1.0)
            return float(dist.item())
        # MobileNetV3 intermediate feature L1 distance
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        fa = model((ta - mean) / std)
        fb = model((tb - mean) / std)
        return float(torch.nn.functional.l1_loss(fa, fb).item())


# --- Image Representations (All 6 Requested Modes) ---


def apply_colormap(gray_01: np.ndarray, cmap_name: str) -> np.ndarray:
    cmap_map = {
        "inferno": cv2.COLORMAP_INFERNO,
        "magma": cv2.COLORMAP_MAGMA,
        "turbo": cv2.COLORMAP_TURBO,
    }
    code = cmap_map.get(cmap_name.lower(), cv2.COLORMAP_INFERNO)
    u8 = np.clip(gray_01 * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(u8, code)


def render_flow_hsv(flow: np.ndarray) -> np.ndarray:
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = (ang * 180.0 / np.pi / 2.0).astype(np.uint8)
    hsv[..., 1] = 255
    norm_mag = np.clip(mag / max(float(np.percentile(mag, 98)), 1.0), 0.0, 1.0)
    hsv[..., 2] = (norm_mag * 255.0).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def render_red_cyan_overlay(
    curr_bgr: np.ndarray,
    residual_01: np.ndarray,
    fb_err_px: np.ndarray,
    res_thresh: float = 0.14,
    fb_thresh: float = 2.0,
) -> np.ndarray:
    gray = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) * 0.48
    out = np.stack([gray, gray, gray], axis=-1)

    res_mask = np.clip((residual_01 - res_thresh) / max(1.0 - res_thresh, 0.05), 0.0, 1.0)
    fb_mask = np.clip((fb_err_px - fb_thresh) / 6.0, 0.0, 1.0)

    # BGR order: Red = warp error, Cyan (B+G) = forward-backward mismatch
    out[..., 2] = np.clip(out[..., 2] * (1.0 - res_mask) + 255.0 * res_mask, 0, 255)
    out[..., 1] = np.clip(out[..., 1] * (1.0 - res_mask) + 245.0 * fb_mask * 0.85, 0, 255)
    out[..., 0] = np.clip(out[..., 0] * (1.0 - res_mask) + 255.0 * fb_mask * 0.90, 0, 255)
    return out.astype(np.uint8)


def render_temporal_rgb(
    warped_prev_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    warped_next_bgr: np.ndarray,
) -> np.ndarray:
    """Packs N-1 into R, N into G, N+1 into B (BGR order in OpenCV)."""
    p_l = cv2.cvtColor(warped_prev_bgr, cv2.COLOR_BGR2GRAY)
    c_l = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)
    n_l = cv2.cvtColor(warped_next_bgr, cv2.COLOR_BGR2GRAY)
    return np.stack([n_l, c_l, p_l], axis=-1)


def render_signed_diff(curr_bgr: np.ndarray, prev_bgr: np.ndarray, gain: float = 3.0) -> np.ndarray:
    """Diverging colormap: blue = negative change / dip, gray = neutral, red = positive / flash."""
    c_l = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    p_l = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    s = np.clip((c_l - p_l) * gain, -1.0, 1.0)
    pos = np.maximum(s, 0.0)
    neg = np.maximum(-s, 0.0)
    r = 128.0 + 127.0 * pos - 110.0 * neg
    g = 128.0 - 110.0 * pos - 55.0 * neg
    b = 128.0 - 110.0 * pos + 127.0 * neg
    return np.clip(np.stack([b, g, r], axis=-1), 0, 255).astype(np.uint8)


def _label_tile(tile: np.ndarray, text: str) -> np.ndarray:
    out = tile.copy()
    cv2.rectangle(out, (0, 0), (min(out.shape[1], len(text) * 10 + 14), 24), (10, 12, 18), -1)
    cv2.putText(out, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 248, 252), 1, cv2.LINE_AA)
    return out


def build_diagnostic_grid_3x2(
    curr_bgr: np.ndarray,
    warped_prev_bgr: np.ndarray,
    raw_diff_heat: np.ndarray,
    warped_res_heat: np.ndarray,
    flow_hsv: np.ndarray,
    overlay_rc: np.ndarray,
    tile_size: tuple[int, int] = (480, 270),
) -> np.ndarray:
    tw, th = tile_size
    tiles = [
        _label_tile(cv2.resize(curr_bgr, (tw, th)), "ORIGINAL FRAME N"),
        _label_tile(cv2.resize(warped_prev_bgr, (tw, th)), "WARPED PREV (N-1)"),
        _label_tile(cv2.resize(raw_diff_heat, (tw, th)), "RAW DIFF HEATMAP"),
        _label_tile(cv2.resize(warped_res_heat, (tw, th)), "MOTION-COMP RESIDUAL"),
        _label_tile(cv2.resize(flow_hsv, (tw, th)), "HSV OPTICAL FLOW"),
        _label_tile(cv2.resize(overlay_rc, (tw, th)), "RED-CYAN ANOMALY"),
    ]
    top = np.hstack(tiles[:3])
    bot = np.hstack(tiles[3:])
    return np.vstack([top, bot])


# --- Scenario Runner ---


def analyze_scenario_dir(
    sc_dir: pathlib.Path,
    flow_method: str,
    colormap: str,
    window: int,
    use_perceptual: bool,
    raft_bundle: Any,
    perc_bundle: Any,
    perc_name: str | None,
) -> dict[str, Any] | None:
    seq_dir = sc_dir / "seq"
    if not seq_dir.is_dir():
        return None
    frame_paths = sorted(seq_dir.glob("frame_*.png"))
    if len(frame_paths) < 3:
        return None

    t0 = time.perf_counter()
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM) if flow_method == "dis" else None
    out_dir = sc_dir / "anomaly"
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = [cv2.imread(str(p)) for p in frame_paths]
    frames = [f for f in frames if f is not None]
    if len(frames) < 3:
        return None

    per_frame: list[dict[str, Any]] = []
    worst_score = -1.0
    worst_idx = 1
    prev_med_mag: float | None = None
    cached_artifacts: dict[str, np.ndarray] = {}
    tearing_frames = 0
    stutter_frames = 0

    for i in range(1, len(frames)):
        prev_f = frames[i - 1]
        curr_f = frames[i]
        if flow_method == "raft" and raft_bundle is not None:
            flow_fwd = compute_flow_raft(prev_f, curr_f, raft_bundle)
            flow_bwd = compute_flow_raft(curr_f, prev_f, raft_bundle)
        else:
            flow_fwd = compute_flow_cv(prev_f, curr_f, flow_method, dis)
            flow_bwd = compute_flow_cv(curr_f, prev_f, flow_method, dis)

        warped_prev = warp_frame(prev_f, flow_fwd)
        raw_diff = np.mean(np.abs(curr_f.astype(np.float32) - prev_f.astype(np.float32)), axis=-1) / 255.0
        warp_res = np.mean(np.abs(curr_f.astype(np.float32) - warped_prev.astype(np.float32)), axis=-1) / 255.0
        fb_err = forward_backward_error(flow_fwd, flow_bwd)
        spikes = detect_flow_spikes(flow_fwd, prev_med_mag)
        prev_med_mag = spikes["median_flow_mag"]

        if spikes["tearing_detected"]:
            tearing_frames += 1
        if spikes["stutter_detected"]:
            stutter_frames += 1

        raw_mean = float(np.mean(raw_diff))
        res_mean = float(np.mean(warp_res))
        res_p99 = float(np.percentile(warp_res, 99))
        fb_bad_ratio = float(np.mean(fb_err > 2.0))

        perc_score = None
        if use_perceptual and perc_bundle is not None:
            perc_score = round(compute_perceptual_diff(warped_prev, curr_f, perc_bundle), 5)

        rec: dict[str, Any] = {
            "frame": frame_paths[i].name,
            "raw_diff_mean": round(raw_mean, 5),
            "warped_residual_mean": round(res_mean, 5),
            "warped_residual_p99": round(res_p99, 5),
            "fb_mismatch_ratio": round(fb_bad_ratio, 5),
            "perceptual_diff": perc_score,
            **spikes,
        }
        per_frame.append(rec)

        combined_score = res_p99 + fb_bad_ratio * 0.5 + (0.25 if spikes["tearing_detected"] else 0.0)
        if combined_score > worst_score:
            worst_score = combined_score
            worst_idx = i
            raw_heat = apply_colormap(np.clip(raw_diff * 2.5, 0.0, 1.0), colormap)
            res_heat = apply_colormap(np.clip(warp_res * 3.0, 0.0, 1.0), colormap)
            flow_hsv = render_flow_hsv(flow_fwd)
            overlay_rc = render_red_cyan_overlay(curr_f, warp_res, fb_err)
            signed_map = render_signed_diff(curr_f, prev_f)
            grid_3x2 = build_diagnostic_grid_3x2(
                curr_f, warped_prev, raw_heat, res_heat, flow_hsv, overlay_rc
            )
            cached_artifacts = {
                f"heatmap_residual_{colormap}.png": res_heat,
                f"heatmap_raw_{colormap}.png": raw_heat,
                "overlay_red_cyan.png": overlay_rc,
                "flow_hsv.png": flow_hsv,
                "signed_diff.png": signed_map,
                "diagnostic_grid_3x2.png": grid_3x2,
            }

            # Motion-aligned temporal max-min pooling + temporal RGB packing around worst_idx
            half_w = max(1, window // 2)
            lo_idx = max(0, i - half_w)
            hi_idx = min(len(frames), i + half_w + 1)
            aligned_lumas = [cv2.cvtColor(curr_f, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0]
            warped_next = curr_f
            for j in range(lo_idx, hi_idx):
                if j == i:
                    continue
                if flow_method == "raft" and raft_bundle is not None:
                    fl = compute_flow_raft(frames[j], curr_f, raft_bundle)
                else:
                    fl = compute_flow_cv(frames[j], curr_f, flow_method, dis)
                w_img = warp_frame(frames[j], fl)
                aligned_lumas.append(cv2.cvtColor(w_img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0)
                if j == i + 1:
                    warped_next = w_img
            stack = np.stack(aligned_lumas, axis=0)
            pool_range = np.max(stack, axis=0) - np.min(stack, axis=0)
            cached_artifacts[f"temporal_range_{colormap}.png"] = apply_colormap(
                np.clip(pool_range * 2.5, 0.0, 1.0), colormap
            )
            cached_artifacts["temporal_rgb.png"] = render_temporal_rgb(warped_prev, curr_f, warped_next)

    for fname, img in cached_artifacts.items():
        cv2.imwrite(str(out_dir / fname), img)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    report = {
        "scenario": sc_dir.name,
        "flow_backend": "raft" if (flow_method == "raft" and raft_bundle is not None) else flow_method,
        "colormap": colormap,
        "window": window,
        "frames_analyzed": len(per_frame),
        "worst_frame": frame_paths[worst_idx].name,
        "worst_combined_score": round(worst_score, 5),
        "tearing_frames": tearing_frames,
        "stutter_frames": stutter_frames,
        "perceptual": {
            "enabled": bool(use_perceptual and perc_bundle is not None),
            "backend": perc_name,
        },
        "elapsed_ms": elapsed_ms,
        "artifacts": sorted(f"anomaly/{k}" for k in cached_artifacts.keys()),
        "frames": per_frame,
    }
    (sc_dir / "anomaly_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="SPACE Advanced Temporal Anomaly Analyzer")
    parser.add_argument("artifacts_dir", type=pathlib.Path, help="Path to run_artifacts directory")
    parser.add_argument("--flow", choices=["dis", "farneback", "raft"], default="dis")
    parser.add_argument("--colormap", choices=["inferno", "magma", "turbo"], default="inferno")
    parser.add_argument("--window", type=int, default=5, help="Rolling window size (3-5)")
    parser.add_argument("--perceptual", action="store_true", help="Enable GPU LPIPS/MobileNet diff")
    args = parser.parse_args()

    window = max(3, min(5, args.window))
    raft_bundle = None
    flow_method = args.flow
    if flow_method == "raft":
        raft_bundle, _, err = _try_load_raft()
        if raft_bundle is None:
            print(f"[anomaly] RAFT unavailable ({err}); falling back to OpenCV DIS.", file=sys.stderr)
            flow_method = "dis"

    perc_bundle = None
    perc_name = None
    if args.perceptual:
        perc_bundle, perc_name, err = _try_load_perceptual()
        if perc_bundle is None:
            print(f"[anomaly] Perceptual GPU backend unavailable ({err}); skipping.", file=sys.stderr)

    reports = []
    if not args.artifacts_dir.is_dir():
        print(f"[anomaly] Artifacts directory not found: {args.artifacts_dir}", file=sys.stderr)
        return 1

    for sc_dir in sorted(args.artifacts_dir.iterdir()):
        if not sc_dir.is_dir():
            continue
        rep = analyze_scenario_dir(
            sc_dir,
            flow_method=flow_method,
            colormap=args.colormap,
            window=window,
            use_perceptual=args.perceptual,
            raft_bundle=raft_bundle,
            perc_bundle=perc_bundle,
            perc_name=perc_name,
        )
        if rep is not None:
            reports.append(rep)
            print(
                f"[anomaly] {rep['scenario']}: backend={rep['flow_backend']} "
                f"worst={rep['worst_frame']} score={rep['worst_combined_score']:.4f} "
                f"tearing={rep['tearing_frames']} stutter={rep['stutter_frames']} "
                f"({rep['elapsed_ms']:.1f}ms)"
            )

    summary = {
        "flow_requested": args.flow,
        "flow_used": flow_method,
        "colormap": args.colormap,
        "window": window,
        "scenarios_analyzed": len(reports),
        "reports": reports,
    }
    (args.artifacts_dir / "anomaly_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
