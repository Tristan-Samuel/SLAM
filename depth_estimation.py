#!/usr/bin/env python3
"""
Depth Estimation Pipeline
=========================
Runs Depth Anything V2 (metric depth) on keyframes from a SLAM run.
Produces per-keyframe depth maps that can be fused into a dense 3D model.

Inputs (from a completed SLAM run):
  - summary.json          — video path, camera params
  - keyframe_ids.npy      — which video frame indices are keyframes
  - keyframe_poses.npy    — 4x4 Twc poses for each keyframe
  - poses.npy             — all tracked frame poses (used if --all-frames)

Outputs:
  - depth/                — folder of depth maps (NPY + colorized PNG)
  - depth/depth_XXXX.npy  — raw metric depth map per keyframe (float32, meters)
  - depth/depth_XXXX.png  — colorized depth visualization

Usage:
  python depth_estimation.py --results results/v17
  python depth_estimation.py --results results/v17 --encoder vits   # faster, less accurate
  python depth_estimation.py --results results/v17 --max-depth 5    # indoor close-range
  python depth_estimation.py --results results/v17 --every-n 3      # every 3rd keyframe
  python depth_estimation.py --results results/v17 --all-frames     # all tracked frames
"""

import os
import sys
import json
import argparse
import time
import numpy as np
import cv2


def resolve_results_dir(path):
    """If path is a base dir containing v* subdirs, return the latest one."""
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        return path
    # If the directory itself has SLAM outputs, use it directly
    if os.path.isfile(os.path.join(path, "summary.json")):
        return path
    # Otherwise look for the latest vN subdirectory
    versions = []
    for entry in os.listdir(path):
        if entry.startswith("v") and entry[1:].isdigit():
            versions.append(int(entry[1:]))
    if versions:
        latest = os.path.join(path, f"v{max(versions)}")
        print(f"Auto-detected latest version: {latest}")
        return latest
    return path


# pySLAM paths (needed for Depth Anything V2 thirdparty code)
PYSLAM_DIR_BUILD = os.path.expanduser("~/Documents/dev/pyslam_build")
PYSLAM_DIR_LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pyslam")

if os.path.isdir(PYSLAM_DIR_BUILD) and os.path.isdir(
    os.path.join(PYSLAM_DIR_BUILD, "pyslam")
):
    PYSLAM_DIR = PYSLAM_DIR_BUILD
elif os.path.isdir(PYSLAM_DIR_LOCAL):
    PYSLAM_DIR = PYSLAM_DIR_LOCAL
else:
    print("ERROR: pySLAM directory not found.")
    sys.exit(1)

sys.path.insert(0, PYSLAM_DIR)

import torch


def load_depth_model(encoder_name, max_depth, device):
    """Load Depth Anything V2 metric depth model."""
    # Add thirdparty path for depth_anything_v2 module
    # The thirdparty code and checkpoints live under the build directory
    thirdparty_base = os.path.join(PYSLAM_DIR, "thirdparty", "depth_anything_v2")
    da_v2_path = os.path.join(thirdparty_base, "metric_depth")
    if da_v2_path not in sys.path:
        sys.path.insert(0, da_v2_path)

    from depth_anything_v2.dpt import DepthAnythingV2

    model_configs = {
        "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
        "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
        "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    }

    if encoder_name not in model_configs:
        raise ValueError(f"Unknown encoder: {encoder_name}. Choose from: {list(model_configs.keys())}")

    # Indoor = hypersim, outdoor = vkitti
    dataset_name = "hypersim"  # indoor scenes
    checkpoint_dir = os.path.join(da_v2_path, "checkpoints")
    model_path = os.path.join(checkpoint_dir, f"depth_anything_v2_metric_{dataset_name}_{encoder_name}.pth")

    if not os.path.isfile(model_path):
        print(f"ERROR: Model checkpoint not found: {model_path}")
        print(f"Download it from: https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Large")
        sys.exit(1)

    print(f"  Loading Depth Anything V2 ({encoder_name}, {dataset_name}, max_depth={max_depth}m)")
    model = DepthAnythingV2(**{**model_configs[encoder_name], "max_depth": max_depth})
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model = model.to(device).eval()
    print(f"  Model loaded on {device}")
    return model


def colorize_depth(depth, max_depth=None, colormap=cv2.COLORMAP_INFERNO):
    """Convert a depth map to a colorized visualization."""
    if max_depth is None:
        max_depth = np.percentile(depth[depth > 0], 98) if (depth > 0).any() else 1.0
    depth_norm = np.clip(depth / max_depth, 0, 1)
    depth_uint8 = (depth_norm * 255).astype(np.uint8)
    colored = cv2.applyColorMap(depth_uint8, colormap)
    # Mark invalid (zero depth) as black
    colored[depth <= 0] = 0
    return colored


def _project_map_points(depth_pred, Twc, cam, map_points, margin=5, min_pts=8):
    """
    Project sparse map points into a camera frame and return matched pairs.

    Returns (z_slam, z_pred, n_total_visible) or (None, None, 0) if too few.
    """
    h, w = depth_pred.shape
    fx, fy = cam["fx"], cam["fy"]
    cx, cy = cam["cx"], cam["cy"]

    Tcw = np.linalg.inv(Twc)
    R = Tcw[:3, :3]
    t = Tcw[:3, 3]

    pts_cam = (R @ map_points.T).T + t
    valid = pts_cam[:, 2] > 0.1
    pts_cam = pts_cam[valid]
    if len(pts_cam) < min_pts:
        return None, None, 0

    u = (fx * pts_cam[:, 0] / pts_cam[:, 2] + cx).astype(np.float64)
    v = (fy * pts_cam[:, 1] / pts_cam[:, 2] + cy).astype(np.float64)
    z_slam = pts_cam[:, 2]

    in_bounds = (u >= margin) & (u < w - margin) & (v >= margin) & (v < h - margin)
    u, v, z_slam = u[in_bounds], v[in_bounds], z_slam[in_bounds]
    if len(z_slam) < min_pts:
        return None, None, 0

    z_pred = depth_pred[v.astype(int), u.astype(int)].astype(np.float64)
    valid_depth = z_pred > 0.01
    z_slam, z_pred = z_slam[valid_depth], z_pred[valid_depth]

    if len(z_slam) < min_pts:
        return None, None, 0

    return z_slam, z_pred, len(z_slam)


def ransac_scale_shift(z_slam, z_pred, n_iter=600, inlier_thresh=0.12, min_pts=4,
                       seed_scale=None):
    """
    RANSAC to fit z_slam = scale * z_pred + shift.

    Seeds from the median-of-ratios (z_slam/z_pred) for a better first
    hypothesis.  Scale is clamped to [0.05, 2.0] — values outside this range
    are almost always fitting noise or textureless patches.

    Returns (scale, shift, inlier_mask, inlier_fraction).
    """
    n = len(z_slam)
    if n < min_pts:
        return 1.0, 0.0, np.zeros(n, dtype=bool), 0.0

    # Seed from median-of-ratios (robust, no 2-point degeneracy)
    if seed_scale is None:
        ratios = z_slam / np.maximum(z_pred, 1e-9)
        seed_scale = float(np.clip(np.median(ratios), 0.05, 2.0))

    best_n_in = 0
    best_mask = np.zeros(n, dtype=bool)
    best_s, best_b = seed_scale, 0.0

    # Adaptive threshold: tighter than before (removes more noise)
    z_range = max(z_slam.max() - z_slam.min(), 0.3)
    abs_thresh = max(inlier_thresh * z_range, 0.04)

    # Evaluate the seed hypothesis first
    residuals = np.abs(z_slam - seed_scale * z_pred)
    mask = residuals < abs_thresh
    best_n_in = int(mask.sum())
    best_mask = mask
    if best_n_in >= min_pts:
        A = np.column_stack([z_pred[best_mask], np.ones(best_n_in)])
        res = np.linalg.lstsq(A, z_slam[best_mask], rcond=None)
        s0, b0 = float(res[0][0]), float(res[0][1])
        if 0.05 <= s0 <= 2.0:
            best_s, best_b = s0, b0
            residuals = np.abs(z_slam - (best_s * z_pred + best_b))
            best_mask = residuals < abs_thresh
            best_n_in = int(best_mask.sum())

    rng = np.random.default_rng(42)
    for _ in range(n_iter):
        idx = rng.choice(n, size=2, replace=False)
        zp = z_pred[idx]
        zs = z_slam[idx]

        denom = zp[0] - zp[1]
        if abs(denom) < 1e-9:
            continue
        s = (zs[0] - zs[1]) / denom
        b = zs[0] - s * zp[0]

        # Hard clamp: indoor scenes with DAv2-hypersim shouldn't need scale > 2
        if s < 0.05 or s > 2.0:
            continue

        residuals = np.abs(z_slam - (s * z_pred + b))
        mask = residuals < abs_thresh
        n_in = int(mask.sum())

        if n_in > best_n_in:
            best_n_in = n_in
            best_mask = mask
            best_s, best_b = s, b

    # Final LS refit on inlier consensus
    if best_n_in >= min_pts:
        A = np.column_stack([z_pred[best_mask], np.ones(best_n_in)])
        result = np.linalg.lstsq(A, z_slam[best_mask], rcond=None)
        s_fit, b_fit = float(result[0][0]), float(result[0][1])
        if 0.05 <= s_fit <= 2.0:
            best_s, best_b = s_fit, b_fit
            residuals = np.abs(z_slam - (best_s * z_pred + best_b))
            best_mask = residuals < abs_thresh
            best_n_in = int(best_mask.sum())

    return best_s, best_b, best_mask, best_n_in / max(n, 1)


def align_depth_to_sparse(depth_pred, Twc, cam, map_points, margin=5, min_pts=8):
    """
    Align a predicted depth map to the sparse SLAM map using RANSAC scale+shift.

    Projects 3D map points into the camera frame, compares the SLAM-derived
    z-depth to the network-predicted depth at those pixel locations, and
    robustly fits:  depth_aligned = scale * depth_predicted + shift

    Returns (aligned_depth, scale, shift, n_inliers, confidence).
    confidence ∈ [0, 1] encodes alignment quality (inlier ratio × point density).
    Returns the original depth unchanged if alignment fails.
    """
    z_slam, z_pred, n_visible = _project_map_points(
        depth_pred, Twc, cam, map_points, margin, min_pts
    )
    if z_slam is None:
        return depth_pred, 1.0, 0.0, 0, 0.0

    scale, shift, inlier_mask, inlier_frac = ransac_scale_shift(
        z_slam, z_pred, n_iter=300, inlier_thresh=0.15, min_pts=min_pts
    )
    n_inliers = int(inlier_mask.sum())

    if scale <= 0.05 or n_inliers < min_pts:
        return depth_pred, 1.0, 0.0, 0, 0.0

    # Reject degenerate scales (hard cap 2.0 with DAv2-hypersim)
    if scale > 2.0:
        return depth_pred, 1.0, 0.0, 0, 0.0

    density_factor = min(n_inliers / 30.0, 1.0)
    confidence = inlier_frac * density_factor

    residuals_in = np.abs(z_slam[inlier_mask] - (scale * z_pred[inlier_mask] + shift))
    median_residual = np.median(residuals_in)
    median_depth = np.median(z_slam[inlier_mask])
    relative_error = median_residual / max(median_depth, 0.1)
    if relative_error > 0.25:
        confidence *= 0.3

    aligned = (scale * depth_pred.astype(np.float64) + shift).astype(np.float32)
    aligned[aligned < 0] = 0
    return aligned, scale, shift, n_inliers, confidence


def detect_tracking_clusters(frame_indices, gap_threshold=50):
    """Assign a cluster ID to each frame based on tracking continuity."""
    cluster_ids = np.zeros(len(frame_indices), dtype=int)
    cid = 0
    for i in range(1, len(frame_indices)):
        if int(frame_indices[i]) - int(frame_indices[i - 1]) > gap_threshold:
            cid += 1
        cluster_ids[i] = cid
    return cluster_ids


def pool_cluster_ransac(frame_point_data, cluster_ids):
    """
    For each tracking cluster, pool ALL (z_slam, z_pred) pairs from every
    frame in the cluster and run a single robust RANSAC fit.

    This is far more stable than per-frame fitting because the large pooled
    set prevents degenerate 2-point solutions.

    Returns dict: cluster_id -> (scale, shift, n_inliers, inlier_frac, confidence)
    """
    results = {}
    for cid in sorted(set(cluster_ids)):
        z_s_all, z_p_all = [], []
        for i, fp in enumerate(frame_point_data):
            if cluster_ids[i] == cid and fp is not None:
                z_s, z_p = fp
                if len(z_s) >= 4:
                    z_s_all.append(z_s)
                    z_p_all.append(z_p)

        if not z_s_all:
            results[cid] = (1.0, 0.0, 0, 0.0, 0.0)
            continue

        z_s_pool = np.concatenate(z_s_all)
        z_p_pool = np.concatenate(z_p_all)
        n_iter = min(600 + len(z_s_pool) // 10, 2000)
        scale, shift, mask, inlier_frac = ransac_scale_shift(
            z_s_pool, z_p_pool, n_iter=n_iter, inlier_thresh=0.12, min_pts=8
        )
        n_inliers = int(mask.sum())
        density_factor = min(n_inliers / 50.0, 1.0)
        confidence = inlier_frac * density_factor

        if n_inliers >= 8:
            res = np.abs(z_s_pool[mask] - (scale * z_p_pool[mask] + shift))
            rel_err = np.median(res) / max(np.median(z_s_pool[mask]), 0.1)
            if rel_err > 0.25:
                confidence *= 0.35

        results[cid] = (scale, shift, n_inliers, inlier_frac, confidence)
    return results


def estimate_floor_anchor_scale(depth_raw, cam, camera_height=1.4):
    """
    Estimate a scale using a floor-plane prior.

    Pixels in the bottom 25% of the frame (middle 60% horizontally) are
    assumed to be floor.  Given a known camera height h above the floor and
    the camera tilt implied by where those pixels appear, the expected floor
    depth is h / sin(tilt_angle).  Comparing this to the network's prediction
    yields a per-frame scale estimate.

    Returns (scale, confidence).  Confidence is low when the floor region
    has high depth variance (table-top, cluttered counter, etc.).
    """
    h, w = depth_raw.shape
    fy = float(cam.get("fy", cam.get("fx", 768.0)))
    cy = float(cam.get("cy", h / 2.0))

    floor_region = depth_raw[int(0.75 * h):, int(0.2 * w):int(0.8 * w)]
    valid = floor_region[(floor_region > 0.1) & (floor_region < 20.0)].ravel()
    if len(valid) < 50:
        return 1.0, 0.0

    cv = float(np.std(valid)) / max(float(np.mean(valid)), 0.1)
    if cv > 0.4:  # too noisy — not a clear floor patch
        return 1.0, 0.0

    row_85 = int(0.85 * h)
    dy_px = row_85 - cy
    angle_down = np.arctan2(dy_px, fy)
    if angle_down < 0.05:
        return 1.0, 0.0

    expected_z = camera_height / np.sin(angle_down)
    median_pred = float(np.median(valid))
    if median_pred < 0.05:
        return 1.0, 0.0

    scale = float(np.clip(expected_z / median_pred, 0.05, 2.0))
    confidence = float(np.clip(0.4 * (1.0 - cv), 0.0, 0.35))
    return scale, confidence


def bilateral_filter_depth(depth, d=9, sigma_color=0.5, sigma_space=9):
    """
    Edge-preserving bilateral filter on a float32 depth map.
    Suppresses flying pixels near depth discontinuities.
    """
    # cv2 bilateralFilter wants float32 but treats sigmaColor as intensity,
    # so work in a normalised [0,1] space and restore scale afterwards.
    max_d = float(depth.max()) if depth.max() > 0 else 1.0
    normalised = (depth / max_d).astype(np.float32)
    filtered = cv2.bilateralFilter(normalised, d, sigma_color, sigma_space)
    return (filtered * max_d).astype(np.float32)


def enforce_global_scale_consistency(scales, shifts, confidences, frame_indices,
                                     gap_threshold=50, smooth_weight=0.5):
    """
    Legacy helper — kept for the --no-pool fallback path.
    Uses confidence-weighted median per cluster (more robust than EMA).
    """
    n = len(scales)
    if n == 0:
        return np.array(scales), np.array(shifts), np.array([], dtype=int)

    scales = np.array(scales, dtype=np.float64)
    shifts = np.array(shifts, dtype=np.float64)
    confidences = np.array(confidences, dtype=np.float64)
    frame_indices = np.array(frame_indices, dtype=np.int64)

    cluster_ids = detect_tracking_clusters(frame_indices, gap_threshold)
    n_clusters = int(cluster_ids.max()) + 1

    smoothed_s = scales.copy()
    smoothed_b = shifts.copy()

    for cid in range(n_clusters):
        mask = cluster_ids == cid
        idx = np.where(mask)[0]
        if len(idx) < 2:
            continue
        c_scales = scales[idx]
        c_shifts = shifts[idx]
        c_conf = np.maximum(confidences[idx], 0.01)

        # Winsorise outliers (>2σ from mean → replace with cluster median)
        c_med_s = float(np.median(c_scales))
        c_std_s = float(np.std(c_scales))
        outlier = np.abs(c_scales - c_med_s) > 2.0 * max(c_std_s, 0.01)
        c_scales_w = c_scales.copy()
        c_scales_w[outlier] = c_med_s
        c_shifts_w = c_shifts.copy()
        c_shifts_w[outlier] = float(np.median(c_shifts))

        # Confidence-weighted mean as per-cluster anchor
        w = c_conf / c_conf.sum()
        cluster_s = float(np.dot(w, c_scales_w))
        cluster_b = float(np.dot(w, c_shifts_w))
        smoothed_s[idx] = cluster_s
        smoothed_b[idx] = cluster_b

    return smoothed_s, smoothed_b, cluster_ids


def run_depth_estimation(args):
    results_dir = os.path.abspath(args.results)

    # Load summary
    summary_path = os.path.join(results_dir, "summary.json")
    if not os.path.isfile(summary_path):
        print(f"ERROR: summary.json not found in {results_dir}")
        print("Run main.py first to generate SLAM results.")
        sys.exit(1)

    with open(summary_path) as f:
        summary = json.load(f)

    video_path = summary["video"]
    cam = summary["camera"]
    scale_factor = summary.get("scale_factor")

    print("=" * 60)
    print("DEPTH ESTIMATION PIPELINE")
    print("=" * 60)
    print(f"  Results dir: {results_dir}")
    print(f"  Video: {video_path}")
    print(f"  Camera: {cam['width']}x{cam['height']}, fx={cam['fx']:.1f}")

    # Determine which frames to process
    if args.all_frames:
        # Use all tracked frames
        poses_np = np.load(os.path.join(results_dir, "poses.npy"))
        timestamps = np.load(os.path.join(results_dir, "timestamps.npy"))
        tracking_data = np.load(os.path.join(results_dir, "tracking_data.npz"), allow_pickle=True)
        video_idxs = tracking_data["video_idxs"]
        states = tracking_data["states"]
        # Only frames with OK tracking
        ok_mask = states == "OK"
        frame_indices = video_idxs[ok_mask]
        frame_poses = poses_np
        print(f"  Mode: all tracked frames ({len(frame_indices)})")
    else:
        # Use keyframes (default — fewer but higher quality)
        kf_ids_path = os.path.join(results_dir, "keyframe_ids.npy")
        kf_poses_path = os.path.join(results_dir, "keyframe_poses.npy")

        if not os.path.isfile(kf_ids_path):
            print(f"  ⚠️  keyframe_ids.npy not found — using every {args.every_n}th tracked frame")
            poses_np = np.load(os.path.join(results_dir, "poses.npy"))
            tracking_data = np.load(os.path.join(results_dir, "tracking_data.npz"), allow_pickle=True)
            video_idxs = tracking_data["video_idxs"]
            states = tracking_data["states"]
            ok_mask = states == "OK"
            ok_video_idxs = video_idxs[ok_mask]
            frame_indices = ok_video_idxs[::args.every_n]
            frame_poses = poses_np[::args.every_n]
        else:
            kf_ids = np.load(kf_ids_path)
            kf_poses = np.load(kf_poses_path)
            frame_indices = kf_ids
            frame_poses = kf_poses
            print(f"  Keyframes: {len(kf_ids)}")

        # Subsample if requested
        if args.every_n > 1:
            frame_indices = frame_indices[::args.every_n]
            frame_poses = frame_poses[::args.every_n]

        print(f"  Frames to process: {len(frame_indices)}")

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video: {video_path}")
        sys.exit(1)

    # Setup device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Load model
    print()
    model = load_depth_model(args.encoder, args.max_depth, device)

    # Create output directory
    depth_dir = os.path.join(results_dir, "depth")
    os.makedirs(depth_dir, exist_ok=True)

    # Load sparse map points for depth alignment
    map_points_path = os.path.join(results_dir, "map_points.npy")
    map_points = None
    if os.path.isfile(map_points_path) and not args.no_align:
        map_points = np.load(map_points_path)
        print(f"  Depth alignment: enabled ({len(map_points)} sparse map points)")
    else:
        if args.no_align:
            print(f"  Depth alignment: disabled (--no-align)")
        else:
            print(f"  Depth alignment: disabled (no map_points.npy)")

    # -----------------------------------------------------------------------
    # Phase 1: Depth prediction + sparse-point collection
    # -----------------------------------------------------------------------
    print(f"\n  Phase 1: Depth prediction + point collection ({len(frame_indices)} frames)...")
    t_start = time.time()
    raw_depths = []
    frame_point_data = []   # list of (z_slam, z_pred) tuples or None per frame
    valid_frame_indices = []

    for i, frame_idx in enumerate(frame_indices):
        frame_idx = int(frame_idx)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            print(f"  \u26a0\ufe0f  Could not read frame {frame_idx}, skipping")
            continue

        if frame.shape[1] != cam["width"] or frame.shape[0] != cam["height"]:
            frame = cv2.resize(frame, (cam["width"], cam["height"]), interpolation=cv2.INTER_AREA)

        with torch.no_grad():
            depth_raw = model.infer_image(frame)  # HxW float32, true meters (hypersim-calibrated)

        raw_depths.append(depth_raw)
        valid_frame_indices.append(frame_idx)

        # Collect SLAM sparse correspondences (don't fit scale yet)
        fp = None
        if map_points is not None and i < len(frame_poses):
            z_slam, z_pred, _ = _project_map_points(
                depth_raw, frame_poses[i], cam, map_points
            )
            if z_slam is not None and len(z_slam) >= 4:
                fp = (z_slam, z_pred)
        frame_point_data.append(fp)

        if (i + 1) % 5 == 0 or i == 0 or (i + 1) == len(frame_indices):
            elapsed = time.time() - t_start
            fps_est = (i + 1) / elapsed if elapsed > 0 else 0
            pts_str = f"{len(fp[0])} pts" if fp is not None else "no pts"
            print(f"    [{i+1}/{len(frame_indices)}] frame {frame_idx:5d} | raw median={float(np.median(depth_raw)):.2f} m | {pts_str} | {fps_est:.1f} fps")

    # -----------------------------------------------------------------------
    # Phase 2: Per-cluster pooled RANSAC (one global fit per tracking segment)
    # -----------------------------------------------------------------------
    depth_paths = []
    align_stats = []
    cluster_ids = detect_tracking_clusters(
        np.array(valid_frame_indices, dtype=np.int64), gap_threshold=50
    )
    n_clusters = int(cluster_ids.max()) + 1 if len(cluster_ids) > 0 else 1

    print(f"\n  Phase 2: Pooled per-cluster RANSAC ({n_clusters} cluster(s))...")
    cluster_results = {}   # cid -> (scale, shift, n_inliers, inlier_frac, conf)
    if map_points is not None:
        cluster_results = pool_cluster_ransac(frame_point_data, cluster_ids)
        for cid, (sc, sh, ni, ifrac, cconf) in sorted(cluster_results.items()):
            n_frames_in = int((cluster_ids == cid).sum())
            print(f"    Cluster {cid} ({n_frames_in} frames): "
                  f"scale={sc:.4f} shift={sh:.4f} "
                  f"inliers={ni} frac={ifrac:.2f} conf={cconf:.2f}")

    # If --global-scale: override all cluster scales with one confidence-weighted median
    # This sacrifices per-cluster precision for cross-cluster consistency (good for 3D fusion).
    if getattr(args, 'global_scale', False) and cluster_results:
        weighted_scales = []
        for cid, (sc, sh, ni, ifrac, cconf) in cluster_results.items():
            if cconf > 0.05:
                n_frames_cid = int((cluster_ids == cid).sum())
                weighted_scales.extend([sc] * n_frames_cid)
        if weighted_scales:
            g_scale = float(np.median(weighted_scales))
            print(f"\n  *** Global-scale mode: all clusters normalized to scale={g_scale:.4f} ***")
            cluster_results = {
                cid: (g_scale, 0.0, v[2], v[3], v[4])
                for cid, v in cluster_results.items()
            }

    # -----------------------------------------------------------------------
    # Phase 2.5: Scene-width diagnostic (informational only)
    # -----------------------------------------------------------------------
    # Prints a diagnostic comparing the SLAM-implied scene span to the known
    # room width. NOT applied to depth output — the correction factor is
    # inconsistent across SLAM runs because the X-extent of the SLAM
    # trajectory depends on camera path, not room dimensions.
    if hasattr(args, 'scene_width') and args.scene_width and args.scene_width > 0 and map_points is not None:
        pts = map_points
        xs = pts[:, 0]
        scene_span = float(xs.max() - xs.min())
        if scene_span > 0.1 and cluster_results:
            all_scales_weighted = []
            for cid, (sc, sh, ni, ifrac, cconf) in cluster_results.items():
                if cconf > 0.05:
                    n_frames_cid = int((cluster_ids == cid).sum())
                    all_scales_weighted.extend([sc] * n_frames_cid)
            if all_scales_weighted:
                global_scale = float(np.median(all_scales_weighted))
                slam_span_meters = scene_span / global_scale
                metric_correction = args.scene_width / slam_span_meters
                print(f"    Scene-width diagnostic: SLAM span={scene_span:.2f} u, "
                      f"vitl implied={slam_span_meters:.2f} m, known={args.scene_width} m")
                print(f"    Implied vitl correction: {metric_correction:.3f}x "
                      f"(diagnostic only \u2014 NOT applied to output)")

    # -----------------------------------------------------------------------
    # Phase 3: Apply cluster scales + optional floor anchor + save
    # -----------------------------------------------------------------------
    print(f"\n  Phase 3: Applying cluster scales + saving ({len(valid_frame_indices)} frames)...")

    # Metric output directory (raw network predictions, true meters)
    metric_dir = os.path.join(results_dir, "depth_metric")
    os.makedirs(metric_dir, exist_ok=True)

    for i, (frame_idx, depth_raw) in enumerate(zip(valid_frame_indices, raw_depths)):
        cid = int(cluster_ids[i])
        if cid in cluster_results and cluster_results[cid][4] > 0.05:
            sc, sh, n_inliers, ifrac, cconf = cluster_results[cid]
        else:
            sc, sh, n_inliers, ifrac, cconf = 1.0, 0.0, 0, 0.0, 0.0

        # Optional floor anchor — ONLY used when SLAM alignment is unavailable
        # (floor anchor works in meter space; SLAM scale is in arbitrary units
        # so blending them corrupts the SLAM-registered output)
        floor_scale, floor_conf = 1.0, 0.0
        if hasattr(args, 'camera_height') and args.camera_height > 0 and cconf < 0.1:
            floor_scale, floor_conf = estimate_floor_anchor_scale(
                depth_raw, cam, args.camera_height
            )
            if floor_conf > 0.05:
                sc = floor_scale
                cconf = floor_conf

        # Apply alignment if we have a valid scale
        if sc > 0.05 and cconf > 0.0:
            depth_aligned = np.clip(
                (sc * depth_raw.astype(np.float64) + sh), 0, None
            ).astype(np.float32)
        else:
            depth_aligned = depth_raw.copy()

        # Bilateral smoothing (suppresses flying pixels at depth boundaries)
        if not getattr(args, 'no_smooth', False):
            depth_aligned = bilateral_filter_depth(depth_aligned)

        # Save SLAM-aligned depth
        npy_path = os.path.join(depth_dir, f"depth_{frame_idx:06d}.npy")
        np.save(npy_path, depth_aligned)
        depth_paths.append(npy_path)

        colored = colorize_depth(depth_aligned, max_depth=args.max_depth)
        cv2.imwrite(os.path.join(depth_dir, f"depth_{frame_idx:06d}.png"), colored)

        # Save raw metric depth \u2014 ALWAYS raw vitl output (no SLAM scale modification)
        # These are the most reliable metric depths: DAv2-vitl is calibrated for
        # indoor hypersim scenes and gives consistent absolute-scale predictions
        # across frames regardless of SLAM tracking gaps.
        # The scene-width factor is printed as a diagnostic only (not applied).
        np.save(os.path.join(metric_dir, f"depth_{frame_idx:06d}.npy"),
                depth_raw.astype(np.float32))

        align_stats.append({
            "scale": float(sc),
            "shift": float(sh),
            "confidence": float(cconf),
            "cluster": cid,
            "n_inliers": n_inliers,
            "floor_used": floor_conf > 0.05,
        })

    cap.release()
    total_time = time.time() - t_start

    # Save manifest of what was processed (for dense reconstruction)
    n_aligned = sum(1 for s in align_stats if s.get("confidence", 0) > 0)
    n_clusters = len(set(s.get("cluster", 0) for s in align_stats)) if align_stats else 1
    manifest = {
        "results_dir": results_dir,
        "video": video_path,
        "camera": cam,
        "encoder": args.encoder,
        "max_depth": args.max_depth,
        "num_depth_maps": len(depth_paths),
        "frame_indices": [int(x) for x in valid_frame_indices[:len(depth_paths)]],
        "depth_aligned": map_points is not None,
        "num_aligned": n_aligned,
        "alignment_method": "pooled_cluster_ransac",
        "bilateral_smoothing": not getattr(args, 'no_smooth', False),
        "global_consistency": True,
        "num_clusters": n_clusters,
        "processing_time_sec": round(total_time, 2),
    }
    manifest_path = os.path.join(depth_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    # Also save the poses corresponding to depth maps
    if len(depth_paths) > 0:
        np.save(os.path.join(depth_dir, "depth_poses.npy"), frame_poses[:len(depth_paths)])

    # Save per-frame alignment stats for downstream confidence weighting
    if align_stats:
        stats_path = os.path.join(depth_dir, "alignment_stats.json")
        with open(stats_path, "w") as f:
            json.dump(align_stats, f, indent=2)

    fps_str = f"{len(depth_paths)/total_time:.1f} fps" if total_time > 0 else "?"
    print(f"\n  Done! {len(depth_paths)} depth maps in {total_time:.1f}s ({fps_str})")
    if align_stats:
        scales = [s["scale"] for s in align_stats if s["confidence"] > 0]
        confs = [s["confidence"] for s in align_stats if s["confidence"] > 0]
        if scales:
            print(f"  Pooled-RANSAC alignment: {len(scales)}/{len(depth_paths)} frames aligned")
            print(f"    Scale range: {min(scales):.4f} – {max(scales):.4f}, "
                  f"median={float(np.median(scales)):.4f}, std={float(np.std(scales)):.4f}")
            print(f"    Confidence: {min(confs):.3f} – {max(confs):.3f}, "
                  f"median={float(np.median(confs)):.3f}")
            n_c = len(set(s["cluster"] for s in align_stats))
            if n_c > 1:
                print(f"    ⚠️  {n_c} disconnected clusters (tracking gaps)")
    print(f"\n  Output: {depth_dir}/")
    print(f"    depth_XXXXXX.npy       — SLAM-scale aligned depth (float32, meters)")
    print(f"    depth_XXXXXX.png       — colorized depth visualization")
    print(f"    manifest.json          — processing metadata")
    print(f"    depth_poses.npy        — 4x4 Twc poses for each depth map")
    print(f"    alignment_stats.json   — per-frame alignment details")
    print(f"  Metric output: {metric_dir}/")
    print(f"    depth_XXXXXX.npy       — raw vitl predictions (true meters, no SLAM scale)")
    print()
    print("Next step:")
    print(f"  python dense_reconstruction.py --results {results_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Depth Estimation — Run Depth Anything V2 on SLAM keyframes",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results", type=str, required=True,
                        help="Path to SLAM results directory")
    parser.add_argument("--encoder", type=str, default="vitl",
                        choices=["vits", "vitb", "vitl"],
                        help="Model encoder (vits=fast, vitb=balanced, vitl=best quality; default: vitl)")
    parser.add_argument("--max-depth", type=float, default=10.0,
                        help="Maximum depth in meters (default: 10 for indoor)")
    parser.add_argument("--every-n", type=int, default=1,
                        help="Process every Nth keyframe (default: 1 = all keyframes)")
    parser.add_argument("--all-frames", action="store_true",
                        help="Process all tracked frames instead of just keyframes")
    parser.add_argument("--no-align", action="store_true",
                        help="Disable depth alignment to sparse SLAM map")
    parser.add_argument("--scene-width", type=float, default=0.0,
                        help="Known scene width in meters (e.g. 3.5 for the kitchen). "
                             "Used as a sanity-check on the recovered global scale.")
    parser.add_argument("--camera-height", type=float, default=1.4,
                        help="Camera height above floor in meters (default: 1.4). "
                             "Used for floor-plane scale anchor. Set 0 to disable.")
    parser.add_argument("--no-smooth", action="store_true",
                        help="Disable bilateral depth smoothing (faster, more raw output)")
    parser.add_argument("--global-scale", action="store_true",
                        help="Use one global scale (confidence-weighted median) across all "
                             "tracking clusters. Sacrifices per-cluster precision for "
                             "cross-cluster consistency. Recommended for dense reconstruction.")

    args = parser.parse_args()
    args.results = resolve_results_dir(args.results)

    if not os.path.isdir(args.results):
        print(f"ERROR: Results directory not found: {args.results}")
        sys.exit(1)

    run_depth_estimation(args)


if __name__ == "__main__":
    main()
