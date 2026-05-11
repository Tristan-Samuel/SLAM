#!/usr/bin/env python3
"""
Dense 3D Reconstruction Pipeline
=================================
Fuses SLAM poses + depth maps into a dense 3D model using Open3D TSDF integration.

Inputs (from depth_estimation.py):
  - depth/manifest.json   — metadata and frame list
  - depth/depth_XXXX.npy  — per-frame metric depth maps
  - depth/depth_poses.npy — 4x4 Twc poses for each depth map
  - summary.json          — camera intrinsics

Outputs:
  - dense/dense_pointcloud.ply  — dense colored point cloud
  - dense/dense_mesh.ply        — TSDF-fused triangle mesh
  - dense/dense_summary.json    — reconstruction statistics

Usage:
  python dense_reconstruction.py --results results/v17
  python dense_reconstruction.py --results results/v17 --voxel-size 0.01   # finer detail
  python dense_reconstruction.py --results results/v17 --voxel-size 0.05   # coarser, faster
  python dense_reconstruction.py --results results/v17 --no-mesh           # point cloud only
"""

import os
import sys
import json
import argparse
import time
import numpy as np
import cv2

try:
    import open3d as o3d
except ImportError:
    print("ERROR: open3d is required. Install it with: pip install open3d")
    sys.exit(1)


# CV convention (Y-down, Z-forward) → World/viewer convention (Y-up, Z-backward)
# 180° rotation around X-axis
_CV2WORLD = np.array([[1, 0, 0, 0],
                       [0, -1, 0, 0],
                       [0, 0, -1, 0],
                       [0, 0, 0, 1]], dtype=np.float64)


def _transform_o3d_to_world(geom):
    """Transform an Open3D geometry from CV to world convention for saving."""
    return geom.transform(_CV2WORLD)


def resolve_results_dir(path):
    """If path is a base dir containing v* subdirs, return the latest one."""
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        return path
    if os.path.isfile(os.path.join(path, "summary.json")):
        return path
    versions = []
    for entry in os.listdir(path):
        if entry.startswith("v") and entry[1:].isdigit():
            versions.append(int(entry[1:]))
    if versions:
        latest = os.path.join(path, f"v{max(versions)}")
        print(f"Auto-detected latest version: {latest}")
        return latest
    return path


def geometric_consistency_filter(depth_maps, frame_indices, poses, cam,
                                  max_reproj_error=0.1, min_consistent=2,
                                  neighbor_range=4):
    """
    Filter depth maps by checking geometric consistency across neighboring frames.

    For each pixel in each depth map, back-projects to 3D, re-projects into
    neighboring frames, and checks if the depth agrees. Pixels that are not
    consistent with at least `min_consistent` neighbors are zeroed out.

    Uses `neighbor_range` frames on each side (default 4, up from old value of 2).
    """
    n = len(depth_maps)
    fx, fy = cam["fx"], cam["fy"]
    cx, cy = cam["cx"], cam["cy"]
    h, w = depth_maps[0].shape[:2]

    filtered = [d.copy() for d in depth_maps]
    frame_indices_arr = np.array(frame_indices)

    # Pre-compute inverse poses
    inv_poses = [np.linalg.inv(p) for p in poses]

    total_removed = 0
    total_valid = 0

    for i in range(n):
        depth_i = depth_maps[i]
        valid_mask = depth_i > 0
        if valid_mask.sum() == 0:
            continue

        total_valid += valid_mask.sum()
        Twc_i = poses[i]
        Tcw_i = inv_poses[i]

        # Create pixel grid for valid pixels
        rows, cols = np.where(valid_mask)
        z = depth_i[valid_mask]
        x_cam = (cols - cx) * z / fx
        y_cam = (rows - cy) * z / fy
        pts_cam = np.column_stack([x_cam, y_cam, z])  # Nx3 in camera i frame

        # Transform to world
        R_i = Twc_i[:3, :3]
        t_i = Twc_i[:3, 3]
        pts_world = (R_i @ pts_cam.T).T + t_i

        consistency_count = np.zeros(len(rows), dtype=int)

        # Check against neighbors (wider range for better coverage)
        lo = max(0, i - neighbor_range)
        hi = min(n, i + neighbor_range + 1)
        for j in range(lo, hi):
            if j == i:
                continue

            # Skip neighbors that are too far in frame-index space (gap detection)
            frame_gap = abs(frame_indices_arr[i] - frame_indices_arr[j])
            if frame_gap > 100:  # skip across tracking gaps
                continue

            Tcw_j = inv_poses[j]
            R_j = Tcw_j[:3, :3]
            t_j = Tcw_j[:3, 3]

            pts_cam_j = (R_j @ pts_world.T).T + t_j

            # Must be in front of camera j
            in_front = pts_cam_j[:, 2] > 0.05
            z_j = pts_cam_j[:, 2]

            u_j = (fx * pts_cam_j[:, 0] / np.maximum(z_j, 0.01) + cx)
            v_j = (fy * pts_cam_j[:, 1] / np.maximum(z_j, 0.01) + cy)

            in_bounds = in_front & (u_j >= 0) & (u_j < w - 1) & (v_j >= 0) & (v_j < h - 1)

            depth_j = depth_maps[j]
            ui = np.clip(u_j.astype(int), 0, w - 1)
            vi = np.clip(v_j.astype(int), 0, h - 1)

            depth_at_proj = depth_j[vi, ui]
            depth_valid = depth_at_proj > 0

            # Check if depths agree (relative error)
            relative_diff = np.abs(z_j - depth_at_proj) / np.maximum(z_j, 0.01)
            consistent = in_bounds & depth_valid & (relative_diff < max_reproj_error)
            consistency_count += consistent.astype(int)

        # Zero out inconsistent pixels
        inconsistent = consistency_count < min_consistent
        n_removed = inconsistent.sum()
        total_removed += n_removed

        # Apply filter
        remove_rows = rows[inconsistent]
        remove_cols = cols[inconsistent]
        filtered[i][remove_rows, remove_cols] = 0

        if (i + 1) % 5 == 0 or i == 0 or (i + 1) == n:
            kept = valid_mask.sum() - n_removed
            pct = 100.0 * kept / max(valid_mask.sum(), 1)
            print(f"    [{i+1}/{n}] kept {kept:,}/{valid_mask.sum():,} pixels ({pct:.1f}%)")

    pct_removed = 100.0 * total_removed / max(total_valid, 1)
    print(f"    Total: removed {total_removed:,}/{total_valid:,} pixels ({pct_removed:.1f}%)")

    return filtered


def compute_pose_quality_scores(poses, frame_indices, gap_threshold=50):
    """
    Compute per-frame pose quality scores based on trajectory smoothness.

    Detects large frame-index gaps (tracking failures) and penalises poses
    near gap boundaries. Also penalises sudden position/rotation jumps.

    Returns:
        quality_scores: array of floats ∈ [0, 1], one per frame
        cluster_ids: array of ints, cluster assignment per frame
    """
    n = len(poses)
    scores = np.ones(n, dtype=np.float64)
    cluster_ids = np.zeros(n, dtype=int)

    if n < 2:
        return scores, cluster_ids

    frame_indices = np.array(frame_indices, dtype=np.int64)
    positions = np.array([p[:3, 3] for p in poses])

    # Detect clusters from frame-index gaps
    cid = 0
    for i in range(1, n):
        gap = frame_indices[i] - frame_indices[i - 1]
        if gap > gap_threshold:
            cid += 1
        cluster_ids[i] = cid

    n_clusters = cid + 1

    # Within each cluster, compute smoothness-based scores
    for c in range(n_clusters):
        mask = cluster_ids == c
        idx = np.where(mask)[0]
        if len(idx) < 3:
            # Tiny cluster — penalise
            scores[idx] = 0.3
            continue

        # Position deltas within cluster
        pos_c = positions[idx]
        deltas = np.linalg.norm(np.diff(pos_c, axis=0), axis=1)
        median_delta = np.median(deltas) if len(deltas) > 0 else 0

        for j, ii in enumerate(idx):
            if j == 0 or j == len(idx) - 1:
                # Boundary frames get slightly lower confidence
                scores[ii] *= 0.7
            else:
                d = deltas[j - 1]
                if median_delta > 1e-6 and d > 5 * median_delta:
                    # Big jump relative to cluster median — penalise
                    scores[ii] *= 0.3
                elif median_delta > 1e-6 and d > 3 * median_delta:
                    scores[ii] *= 0.6

    # Penalise frames at cluster boundaries (near tracking gaps)
    for c in range(n_clusters):
        mask = cluster_ids == c
        idx = np.where(mask)[0]
        if len(idx) >= 2:
            # First 2 frames of each cluster (just after a gap) get lower confidence
            scores[idx[0]] *= 0.5
            scores[idx[1]] *= 0.7
            # Last 2 frames (just before a gap) too
            scores[idx[-1]] *= 0.5
            scores[idx[-2]] *= 0.7

    return scores, cluster_ids


def compute_frame_confidence(pose_scores, alignment_stats, cluster_ids):
    """
    Combine pose quality and depth alignment confidence into per-frame weights
    for TSDF integration. Inspired by Rosinol et al. (2022) "Probabilistic
    Volumetric Fusion for Dense Monocular SLAM" — depth uncertainty weighting.

    Returns: array of floats ∈ [0, 1], one per frame.
    """
    n = len(pose_scores)
    confidences = np.ones(n, dtype=np.float64)

    for i in range(n):
        # Start with pose quality
        w = pose_scores[i]

        # Multiply by alignment confidence if available
        if alignment_stats and i < len(alignment_stats):
            align_conf = alignment_stats[i].get("confidence", 1.0)
            w *= max(align_conf, 0.1)  # floor at 0.1 to not completely drop frames

        confidences[i] = w

    # Normalise so max = 1
    if confidences.max() > 0:
        confidences /= confidences.max()

    return confidences


def create_intrinsic(cam):
    """Create Open3D camera intrinsic from SLAM camera parameters."""
    return o3d.camera.PinholeCameraIntrinsic(
        width=int(cam["width"]),
        height=int(cam["height"]),
        fx=cam["fx"],
        fy=cam["fy"],
        cx=cam["cx"],
        cy=cam["cy"],
    )


def integrate_tsdf(video_path, frame_indices, poses, depth_dir, cam,
                    voxel_size, sdf_trunc, max_depth, min_depth):
    """Run TSDF volumetric integration over all frames."""

    intrinsic = create_intrinsic(cam)
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    # Open video for color frames
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video: {video_path}")
        sys.exit(1)

    n_integrated = 0
    t_start = time.time()

    for i, (frame_idx, Twc) in enumerate(zip(frame_indices, poses)):
        frame_idx = int(frame_idx)

        # Load depth map
        depth_path = os.path.join(depth_dir, f"depth_{frame_idx:06d}.npy")
        if not os.path.isfile(depth_path):
            continue
        depth = np.load(depth_path).astype(np.float32)

        # Read color frame from video
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, color_bgr = cap.read()
        if not ret or color_bgr is None:
            continue

        # Resize to SLAM camera dimensions
        if color_bgr.shape[1] != cam["width"] or color_bgr.shape[0] != cam["height"]:
            color_bgr = cv2.resize(color_bgr, (cam["width"], cam["height"]),
                                   interpolation=cv2.INTER_AREA)

        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)

        # Clamp depth to valid range
        depth[depth < min_depth] = 0
        depth[depth > max_depth] = 0

        # Convert to Open3D images
        o3d_depth = o3d.geometry.Image(depth)
        o3d_color = o3d.geometry.Image(color_rgb.astype(np.uint8))

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d_color, o3d_depth,
            depth_scale=1.0,          # depth is already in meters
            depth_trunc=max_depth,
            convert_rgb_to_intensity=False,
        )

        # TSDF integration wants the camera-to-world inverse (world-to-camera = extrinsic)
        Tcw = np.linalg.inv(Twc)
        # Open3D extrinsic convention
        extrinsic = Tcw.astype(np.float64)

        volume.integrate(rgbd, intrinsic, extrinsic)
        n_integrated += 1

        if (i + 1) % 5 == 0 or i == 0 or (i + 1) == len(frame_indices):
            elapsed = time.time() - t_start
            fps = (i + 1) / elapsed if elapsed > 0 else 0
            print(f"    [{i+1}/{len(frame_indices)}] frame {frame_idx:5d} | {fps:.1f} fps")

    cap.release()
    return volume, n_integrated


def integrate_tsdf_preloaded(video_path, frame_indices, poses, depth_maps, cam,
                              voxel_size, sdf_trunc, max_depth, min_depth,
                              frame_confidences=None, min_confidence=0.15):
    """
    Run TSDF integration using pre-loaded (and optionally filtered) depth maps.

    If frame_confidences is provided, frames with confidence < min_confidence
    are skipped entirely, and confidence is used to weight the contribution
    via depth map masking (low-confidence frames have more aggressive depth
    clamping to reduce noise contribution).

    Inspired by Rosinol et al. (2022) "Probabilistic Volumetric Fusion for
    Dense Monocular SLAM" — uncertainty-weighted depth integration.
    """

    intrinsic = create_intrinsic(cam)
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video: {video_path}")
        sys.exit(1)

    n_integrated = 0
    n_skipped = 0
    t_start = time.time()

    for i, (frame_idx, Twc, depth) in enumerate(zip(frame_indices, poses, depth_maps)):
        frame_idx = int(frame_idx)

        # Skip empty depth maps
        if depth is None or (depth > 0).sum() < 100:
            continue

        # Skip low-confidence frames
        conf = frame_confidences[i] if frame_confidences is not None else 1.0
        if conf < min_confidence:
            n_skipped += 1
            continue

        # For medium-confidence frames, apply more aggressive depth clamping
        # to reduce noise from uncertain estimates
        effective_max_depth = max_depth
        if conf < 0.5:
            effective_max_depth = max_depth * (0.5 + conf)  # reduce range for noisy frames
            depth = depth.copy()
            depth[depth > effective_max_depth] = 0

        # Read color frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, color_bgr = cap.read()
        if not ret or color_bgr is None:
            continue

        if color_bgr.shape[1] != cam["width"] or color_bgr.shape[0] != cam["height"]:
            color_bgr = cv2.resize(color_bgr, (cam["width"], cam["height"]),
                                   interpolation=cv2.INTER_AREA)

        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)

        o3d_depth = o3d.geometry.Image(depth.astype(np.float32))
        o3d_color = o3d.geometry.Image(color_rgb.astype(np.uint8))

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d_color, o3d_depth,
            depth_scale=1.0,
            depth_trunc=effective_max_depth,
            convert_rgb_to_intensity=False,
        )

        Tcw = np.linalg.inv(Twc)
        extrinsic = Tcw.astype(np.float64)

        volume.integrate(rgbd, intrinsic, extrinsic)
        n_integrated += 1

        if (i + 1) % 5 == 0 or i == 0 or (i + 1) == len(frame_indices):
            elapsed = time.time() - t_start
            fps = (i + 1) / elapsed if elapsed > 0 else 0
            conf_str = f" conf={conf:.2f}" if frame_confidences is not None else ""
            print(f"    [{i+1}/{len(frame_indices)}] frame {frame_idx:5d}{conf_str} | {fps:.1f} fps")

    cap.release()

    if n_skipped > 0:
        print(f"    ⚠️  Skipped {n_skipped} low-confidence frames (conf < {min_confidence})")

    return volume, n_integrated


def point_cloud_from_depth_maps_preloaded(video_path, frame_indices, poses, depth_maps, cam,
                                           max_depth, min_depth, voxel_downsample=0.02):
    """Create dense point cloud from pre-loaded (filtered) depth maps."""

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video: {video_path}")
        sys.exit(1)

    fx, fy = cam["fx"], cam["fy"]
    cx, cy = cam["cx"], cam["cy"]
    w, h = int(cam["width"]), int(cam["height"])

    all_points = []
    all_colors = []
    t_start = time.time()

    for i, (frame_idx, Twc, depth) in enumerate(zip(frame_indices, poses, depth_maps)):
        frame_idx = int(frame_idx)

        if depth is None or (depth > 0).sum() < 100:
            continue

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, color_bgr = cap.read()
        if not ret or color_bgr is None:
            continue

        if color_bgr.shape[1] != w or color_bgr.shape[0] != h:
            color_bgr = cv2.resize(color_bgr, (w, h), interpolation=cv2.INTER_AREA)

        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)

        valid = (depth > min_depth) & (depth < max_depth)
        rows, cols = np.where(valid)
        z = depth[valid]
        x = (cols - cx) * z / fx
        y = (rows - cy) * z / fy

        pts_cam = np.column_stack([x, y, z])
        colors = color_rgb[valid] / 255.0

        R = Twc[:3, :3]
        t = Twc[:3, 3]
        pts_world = (R @ pts_cam.T).T + t

        all_points.append(pts_world)
        all_colors.append(colors)

        if (i + 1) % 5 == 0 or i == 0 or (i + 1) == len(frame_indices):
            elapsed = time.time() - t_start
            n_pts_so_far = sum(len(p) for p in all_points)
            fps = (i + 1) / elapsed if elapsed > 0 else 0
            print(f"    [{i+1}/{len(frame_indices)}] frame {frame_idx:5d} | "
                  f"{n_pts_so_far:,} pts | {fps:.1f} fps")

    cap.release()

    if len(all_points) == 0:
        return o3d.geometry.PointCloud()

    all_points = np.vstack(all_points)
    all_colors = np.vstack(all_colors)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points)
    pcd.colors = o3d.utility.Vector3dVector(all_colors)

    if voxel_downsample > 0:
        n_before = len(pcd.points)
        pcd = pcd.voxel_down_sample(voxel_size=voxel_downsample)
        print(f"    Downsampled: {n_before:,} → {len(pcd.points):,} points "
              f"(voxel size={voxel_downsample}m)")

    return pcd


def point_cloud_from_depth_maps(video_path, frame_indices, poses, depth_dir, cam,
                                 max_depth, min_depth, voxel_downsample=0.02):
    """Create a dense point cloud by back-projecting all depth maps (no TSDF)."""

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video: {video_path}")
        sys.exit(1)

    fx, fy = cam["fx"], cam["fy"]
    cx, cy = cam["cx"], cam["cy"]
    w, h = int(cam["width"]), int(cam["height"])

    all_points = []
    all_colors = []
    t_start = time.time()

    for i, (frame_idx, Twc) in enumerate(zip(frame_indices, poses)):
        frame_idx = int(frame_idx)

        depth_path = os.path.join(depth_dir, f"depth_{frame_idx:06d}.npy")
        if not os.path.isfile(depth_path):
            continue
        depth = np.load(depth_path).astype(np.float32)

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, color_bgr = cap.read()
        if not ret or color_bgr is None:
            continue

        if color_bgr.shape[1] != w or color_bgr.shape[0] != h:
            color_bgr = cv2.resize(color_bgr, (w, h), interpolation=cv2.INTER_AREA)

        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)

        # Back-project depth to 3D camera coordinates
        valid = (depth > min_depth) & (depth < max_depth)
        rows, cols = np.where(valid)
        z = depth[valid]
        x = (cols - cx) * z / fx
        y = (rows - cy) * z / fy

        pts_cam = np.column_stack([x, y, z])  # Nx3 in camera frame
        colors = color_rgb[valid] / 255.0      # Nx3 in [0,1]

        # Transform to world coordinates
        R = Twc[:3, :3]
        t = Twc[:3, 3]
        pts_world = (R @ pts_cam.T).T + t

        all_points.append(pts_world)
        all_colors.append(colors)

        if (i + 1) % 5 == 0 or i == 0 or (i + 1) == len(frame_indices):
            elapsed = time.time() - t_start
            n_pts_so_far = sum(len(p) for p in all_points)
            fps = (i + 1) / elapsed if elapsed > 0 else 0
            print(f"    [{i+1}/{len(frame_indices)}] frame {frame_idx:5d} | "
                  f"{n_pts_so_far:,} pts | {fps:.1f} fps")

    cap.release()

    if len(all_points) == 0:
        return o3d.geometry.PointCloud()

    all_points = np.vstack(all_points)
    all_colors = np.vstack(all_colors)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points)
    pcd.colors = o3d.utility.Vector3dVector(all_colors)

    # Voxel downsample to reduce point count
    if voxel_downsample > 0:
        n_before = len(pcd.points)
        pcd = pcd.voxel_down_sample(voxel_size=voxel_downsample)
        print(f"    Downsampled: {n_before:,} → {len(pcd.points):,} points "
              f"(voxel size={voxel_downsample}m)")

    return pcd


def run_dense_reconstruction(args):
    results_dir = os.path.abspath(args.results)
    depth_dir = os.path.join(results_dir, "depth")

    # Load manifest
    manifest_path = os.path.join(depth_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        print(f"ERROR: depth/manifest.json not found in {results_dir}")
        print("Run depth_estimation.py first.")
        sys.exit(1)

    with open(manifest_path) as f:
        manifest = json.load(f)

    # Load summary for camera params
    with open(os.path.join(results_dir, "summary.json")) as f:
        summary = json.load(f)

    cam = summary["camera"]
    video_path = summary["video"]
    frame_indices = np.array(manifest["frame_indices"])
    max_depth = manifest["max_depth"]

    # Load poses
    poses_path = os.path.join(depth_dir, "depth_poses.npy")
    if os.path.isfile(poses_path):
        poses = np.load(poses_path)
    else:
        # Fallback: use keyframe poses
        kf_poses_path = os.path.join(results_dir, "keyframe_poses.npy")
        if os.path.isfile(kf_poses_path):
            poses = np.load(kf_poses_path)
        else:
            print("ERROR: No poses found for depth maps")
            sys.exit(1)

    # Ensure frame_indices and poses match
    n = min(len(frame_indices), len(poses))
    frame_indices = frame_indices[:n]
    poses = poses[:n]

    print("=" * 60)
    print("DENSE 3D RECONSTRUCTION (Quality-Enhanced)")
    print("=" * 60)
    print(f"  Results dir: {results_dir}")
    print(f"  Depth maps: {len(frame_indices)}")
    print(f"  Max depth: {max_depth}m")
    print(f"  Camera: {cam['width']}x{cam['height']}")
    print(f"  Method: {'TSDF fusion' if not args.no_mesh else 'Point cloud fusion'}")

    # Effective parameters
    voxel_size = args.voxel_size
    sdf_trunc = args.sdf_trunc if args.sdf_trunc else voxel_size * 5
    min_depth = args.min_depth

    print(f"  Voxel size: {voxel_size}m, SDF trunc: {sdf_trunc}m")

    # -------------------------------------------------------------------
    # Phase 1: Pose validation + confidence scoring
    # -------------------------------------------------------------------
    print(f"\n  Phase 1: Pose Quality Analysis")
    pose_scores, cluster_ids = compute_pose_quality_scores(
        poses, frame_indices, gap_threshold=50
    )
    n_clusters = len(set(cluster_ids))
    print(f"    Detected {n_clusters} pose cluster(s)")
    for cid in range(n_clusters):
        cmask = cluster_ids == cid
        n_in = cmask.sum()
        cscores = pose_scores[cmask]
        print(f"    Cluster {cid}: {n_in} frames, "
              f"pose quality {cscores.min():.2f}–{cscores.max():.2f}")

    # Load depth alignment stats if available
    alignment_stats = None
    align_stats_path = os.path.join(depth_dir, "alignment_stats.json")
    if os.path.isfile(align_stats_path):
        with open(align_stats_path) as f:
            alignment_stats = json.load(f)
        print(f"    Loaded alignment stats for {len(alignment_stats)} frames")

    # Combined per-frame confidence
    frame_confidences = compute_frame_confidence(
        pose_scores, alignment_stats, cluster_ids
    )
    conf_above_thresh = (frame_confidences >= 0.15).sum()
    print(f"    Frame confidences: {conf_above_thresh}/{len(frame_confidences)} "
          f"above threshold (range {frame_confidences.min():.3f}–{frame_confidences.max():.3f})")

    # -------------------------------------------------------------------
    # Phase 2: Load and clamp depth maps
    # -------------------------------------------------------------------
    # Output directory
    dense_dir = os.path.join(results_dir, "dense")
    os.makedirs(dense_dir, exist_ok=True)

    print(f"\n  Phase 2: Loading depth maps...")
    depth_maps = []
    valid_indices = []
    valid_poses = []
    valid_confidences = []
    for i, (frame_idx, pose) in enumerate(zip(frame_indices, poses)):
        depth_path = os.path.join(depth_dir, f"depth_{int(frame_idx):06d}.npy")
        if os.path.isfile(depth_path):
            d = np.load(depth_path).astype(np.float32)
            d[d < min_depth] = 0
            d[d > max_depth] = 0

            # Adaptive depth clamping: compute scene-appropriate max depth
            # from the distribution of valid depths in this frame
            valid_d = d[d > 0]
            if len(valid_d) > 100:
                p95 = np.percentile(valid_d, 95)
                # Clamp outlier depths more aggressively
                adaptive_max = min(max_depth, p95 * 1.5)
                d[d > adaptive_max] = 0

            depth_maps.append(d)
            valid_indices.append(int(frame_idx))
            valid_poses.append(pose)
            valid_confidences.append(frame_confidences[i] if i < len(frame_confidences) else 1.0)
    valid_poses = np.array(valid_poses)
    valid_confidences = np.array(valid_confidences)
    print(f"  Loaded {len(depth_maps)} depth maps")

    # -------------------------------------------------------------------
    # Phase 3: Geometric consistency filtering
    # -------------------------------------------------------------------
    if not args.no_filter and len(depth_maps) > 2:
        print(f"\n  Phase 3: Geometric Consistency Filtering (enhanced):")
        depth_maps = geometric_consistency_filter(
            depth_maps, valid_indices, valid_poses, cam,
            max_reproj_error=0.15, min_consistent=1, neighbor_range=4
        )

    t_start = time.time()

    # -------------------------------------------------------------------
    # Phase 4: Confidence-weighted TSDF integration
    # -------------------------------------------------------------------
    if not args.no_mesh:
        print(f"\n  Phase 4: Confidence-Weighted TSDF Integration:")
        volume, n_integrated = integrate_tsdf_preloaded(
            video_path, valid_indices, valid_poses, depth_maps, cam,
            voxel_size, sdf_trunc, max_depth, min_depth,
            frame_confidences=valid_confidences, min_confidence=0.15
        )

        print(f"\n  Extracting mesh...")
        mesh = volume.extract_triangle_mesh()
        mesh.compute_vertex_normals()
        n_vertices = len(mesh.vertices)
        n_triangles = len(mesh.triangles)

        # Post-processing: remove small disconnected components
        if n_triangles > 100:
            triangle_clusters, cluster_n_triangles, _ = mesh.cluster_connected_triangles()
            triangle_clusters = np.asarray(triangle_clusters)
            cluster_n_triangles = np.asarray(cluster_n_triangles)
            # Keep only clusters with > 1% of total triangles
            min_cluster_tris = max(int(n_triangles * 0.01), 10)
            keep_mask = cluster_n_triangles[triangle_clusters] >= min_cluster_tris
            mesh.remove_triangles_by_mask(~keep_mask)
            mesh.remove_unreferenced_vertices()
            mesh.compute_vertex_normals()

            n_removed = n_triangles - len(mesh.triangles)
            if n_removed > 0:
                print(f"  Removed {n_removed:,} triangles in small disconnected components")
            n_vertices = len(mesh.vertices)
            n_triangles = len(mesh.triangles)

        # Save mesh (transform to world convention for viewers)
        mesh_path = os.path.join(dense_dir, "dense_mesh.ply")
        _transform_o3d_to_world(mesh)
        o3d.io.write_triangle_mesh(mesh_path, mesh)
        print(f"  Mesh: {n_vertices:,} vertices, {n_triangles:,} triangles")
        print(f"  Saved: {mesh_path}")

        # Also extract a point cloud from the TSDF
        print(f"\n  Extracting point cloud from TSDF...")
        pcd = volume.extract_point_cloud()
        n_points = len(pcd.points)

        pcd_path = os.path.join(dense_dir, "dense_pointcloud.ply")
        _transform_o3d_to_world(pcd)
        o3d.io.write_point_cloud(pcd_path, pcd)
        print(f"  Point cloud: {n_points:,} points")
        print(f"  Saved: {pcd_path}")

    else:
        # Direct point cloud fusion (no TSDF)
        print(f"\n  Point Cloud Fusion:")
        pcd = point_cloud_from_depth_maps_preloaded(
            video_path, valid_indices, valid_poses, depth_maps, cam,
            max_depth, min_depth, voxel_downsample=voxel_size
        )
        n_points = len(pcd.points)
        n_integrated = len(frame_indices)
        n_vertices = n_points
        n_triangles = 0

        pcd_path = os.path.join(dense_dir, "dense_pointcloud.ply")
        _transform_o3d_to_world(pcd)
        o3d.io.write_point_cloud(pcd_path, pcd)
        print(f"  Point cloud: {n_points:,} points")
        print(f"  Saved: {pcd_path}")

        mesh_path = None

    total_time = time.time() - t_start

    # Save summary
    dense_summary = {
        "results_dir": results_dir,
        "num_frames_integrated": n_integrated,
        "num_frames_total": len(depth_maps),
        "num_frames_skipped": len(depth_maps) - n_integrated,
        "num_pose_clusters": n_clusters,
        "voxel_size": voxel_size,
        "sdf_trunc": sdf_trunc,
        "max_depth": max_depth,
        "min_depth": min_depth,
        "num_vertices": n_vertices,
        "num_triangles": n_triangles,
        "num_points": n_points if not args.no_mesh else len(pcd.points),
        "processing_time_sec": round(total_time, 2),
        "method": "tsdf_confidence_weighted" if not args.no_mesh else "pointcloud",
        "confidence_weighted": True,
        "mean_confidence": float(valid_confidences.mean()),
    }
    summary_path = os.path.join(dense_dir, "dense_summary.json")
    with open(summary_path, "w") as f:
        json.dump(dense_summary, f, indent=2)

    # Compute bounding box
    if n_points > 0 or n_vertices > 0:
        if not args.no_mesh:
            pts = np.asarray(mesh.vertices)
        else:
            pts = np.asarray(pcd.points)
        bbox_min = pts.min(axis=0)
        bbox_max = pts.max(axis=0)
        spread = bbox_max - bbox_min
        print(f"\n  Bounding box: {spread[0]:.2f} x {spread[1]:.2f} x {spread[2]:.2f} m")

    print(f"\n  Total time: {total_time:.1f}s")
    print(f"\n  Output: {dense_dir}/")
    if mesh_path:
        print(f"    dense_mesh.ply        — TSDF triangle mesh (confidence-weighted)")
    print(f"    dense_pointcloud.ply  — Dense colored point cloud")
    print(f"    dense_summary.json    — Reconstruction statistics")
    print()
    print("  View the results:")
    print(f"    open {dense_dir}/dense_mesh.ply       # macOS — opens in MeshLab/Preview")
    print(f"    open {dense_dir}/dense_pointcloud.ply")


def main():
    parser = argparse.ArgumentParser(
        description="Dense 3D Reconstruction — Fuse SLAM poses + depth maps with Open3D TSDF",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results", type=str, required=True,
                        help="Path to SLAM results directory (with depth/ subfolder)")
    parser.add_argument("--voxel-size", type=float, default=0.02,
                        help="TSDF voxel size in meters (default: 0.02 = 2cm)")
    parser.add_argument("--sdf-trunc", type=float, default=None,
                        help="SDF truncation distance (default: 5 * voxel_size)")
    parser.add_argument("--min-depth", type=float, default=0.1,
                        help="Minimum valid depth in meters (default: 0.1)")
    parser.add_argument("--no-mesh", action="store_true",
                        help="Skip TSDF, produce point cloud only (faster)")
    parser.add_argument("--no-filter", action="store_true",
                        help="Disable geometric consistency filtering")

    args = parser.parse_args()
    args.results = resolve_results_dir(args.results)

    if not os.path.isdir(args.results):
        print(f"ERROR: Results directory not found: {args.results}")
        sys.exit(1)

    run_dense_reconstruction(args)


if __name__ == "__main__":
    main()
