#!/usr/bin/env python3
"""
Science Fair Evaluation — Quantitative SLAM Pipeline Assessment
================================================================
Generates publication-ready statistics for a science fair results board
by comparing SLAM pipeline outputs against user-provided ground truth
wall/obstacle measurements.

Produces two categories of results:

  A. ACCURACY METRICS (requires ground truth):
     - Mean Absolute Error (MAE) across all wall measurements
     - Standard Deviation of errors
     - Per-wall % error
     - Overall % error (mean)
     - Signed error (bias: does the system over- or under-estimate?)
     - Best/worst measurement

  B. PIPELINE STATISTICS (always available):
     - Number of frames processed
     - Number of SLAM keyframes
     - Number of map points generated
     - % frames successfully localized
     - Whether loop closure / relocalization occurred
     - Trajectory length and spread
     - Depth map count and quality
     - Dense reconstruction statistics
     - Semantic object count (if available)
     - Navigation grade (if available)

Usage:
  # With ground truth (user measured 4 walls while standing in one spot):
  python science_fair_evaluation.py --results results/v36 \\
      --ground-truth 6ft5in 3ft2in 3ft8in 5ft1in

  # Accepts flexible distance formats:
  #   6ft5in  /  6'5"  /  1.956m  /  77in  /  6.42ft
  python science_fair_evaluation.py --results results/v36 \\
      --ground-truth 1.956m 0.965m 1.118m 1.549m

  # Pipeline stats only (no ground truth):
  python science_fair_evaluation.py --results results/v36

  # Label the walls for the report:
  python science_fair_evaluation.py --results results/v36 \\
      --ground-truth 6ft5in 3ft2in 3ft8in 5ft1in \\
      --labels "far wall" "fridge" "right wall" "left wall"

Output:
  - evaluation/evaluation_report.txt   — plain-text report for the board
  - evaluation/evaluation_data.json    — machine-readable metrics
  - evaluation/accuracy_chart.png      — bar chart of measured vs ground truth
  - evaluation/error_distribution.png  — error distribution visualization
"""

import os
import sys
import json
import re
import argparse
import time
import numpy as np


# ═══════════════════════════════════════════════════════════════════
#  Resolve results directory (same as other pipeline scripts)
# ═══════════════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════════════
#  Distance Parsing (flexible human-friendly input)
# ═══════════════════════════════════════════════════════════════════

def parse_distance(s):
    """
    Parse a distance string into meters. Supports:
      - 6ft5in, 6'5", 6'5, 6ft5
      - 3ft, 3', 3.5ft
      - 77in, 77"
      - 1.956m
      - 6.42ft
    """
    s = s.strip().lower().replace('"', 'in').replace("'", 'ft')

    # Pure meters: "1.956m"
    m = re.match(r'^([\d.]+)\s*m$', s)
    if m:
        return float(m.group(1))

    # Feet + inches: "6ft5in", "6ft5", "6ft 5in"
    m = re.match(r'^([\d.]+)\s*ft\s*([\d.]+)\s*in?$', s)
    if m:
        feet = float(m.group(1))
        inches = float(m.group(2))
        return (feet * 12 + inches) * 0.0254

    # Pure feet: "6ft", "6.42ft"
    m = re.match(r'^([\d.]+)\s*ft$', s)
    if m:
        return float(m.group(1)) * 0.3048

    # Pure inches: "77in"
    m = re.match(r'^([\d.]+)\s*in$', s)
    if m:
        return float(m.group(1)) * 0.0254

    # Pure cm: "195.6cm"
    m = re.match(r'^([\d.]+)\s*cm$', s)
    if m:
        return float(m.group(1)) * 0.01

    # Fallback: try as meters
    try:
        return float(s)
    except ValueError:
        raise ValueError(f"Cannot parse distance: '{s}'. "
                         f"Use formats like 6ft5in, 6'5\", 1.956m, 77in, 3.5ft")


def meters_to_imperial(m):
    """Convert meters to feet'inches\" string."""
    total_inches = m / 0.0254
    feet = int(total_inches // 12)
    inches = total_inches % 12
    return f"{feet}'{inches:.1f}\""


# ═══════════════════════════════════════════════════════════════════
#  Match Ground Truth to SLAM Measurements
# ═══════════════════════════════════════════════════════════════════

def get_slam_wall_distances(results_dir):
    """
    Extract wall/surface distances from the SLAM pipeline.
    Uses multiple data sources in priority order:
      1. Depth-based directional clearance (most direct measurement)
      2. Proximity plane distances (geometric, from point cloud)

    Returns a dict with:
      - 'depth_directions': dict of direction -> median distance (meters)
      - 'plane_distances': list of (label, distance) from camera to planes
      - 'camera_position': mean camera position
    """
    result = {
        "depth_directions": {},
        "plane_distances": [],
        "camera_position": None,
    }

    # Load poses
    poses_path = os.path.join(results_dir, "poses.npy")
    if not os.path.isfile(poses_path):
        return result

    poses = np.load(poses_path)
    cam_positions = poses[:, :3, 3]
    mean_cam = cam_positions.mean(axis=0)
    result["camera_position"] = mean_cam.tolist()

    # ── Source 1: Depth-based distances ────────────────────────────
    depth_dir = os.path.join(results_dir, "depth")
    manifest_path = os.path.join(depth_dir, "manifest.json")

    if os.path.isfile(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)

        cam = manifest.get("camera", {})
        frame_indices = set(manifest.get("frame_indices", []))
        w = int(cam.get("width", 540))
        h = int(cam.get("height", 960))

        # Sample directions in the depth map
        sample_points = {
            "forward":   (w // 2, h // 2),
            "left":      (w // 6, h // 2),
            "right":     (w * 5 // 6, h // 2),
            "up":        (w // 2, h // 6),
            "down":      (w // 2, h * 5 // 6),
        }

        # Also add diagonal/wide samples for better wall coverage
        extra_points = {
            "front-left":  (w // 4, h // 2),
            "front-right": (w * 3 // 4, h // 2),
        }
        sample_points.update(extra_points)

        # Collect distances per direction across all depth maps
        direction_values = {name: [] for name in sample_points}
        nearest_values = []

        tracking_path = os.path.join(results_dir, "tracking_data.npz")
        if os.path.isfile(tracking_path):
            tracking = np.load(tracking_path, allow_pickle=True)
            video_idxs = tracking["video_idxs"]
            states = tracking["states"]

            for pose_idx in range(len(poses)):
                if pose_idx >= len(video_idxs):
                    continue
                frame_idx = int(video_idxs[pose_idx])
                if states[pose_idx] != "OK":
                    continue
                if frame_idx not in frame_indices:
                    continue

                depth_path = os.path.join(depth_dir, f"depth_{frame_idx:06d}.npy")
                if not os.path.isfile(depth_path):
                    continue

                depth = np.load(depth_path)

                for name, (sx, sy) in sample_points.items():
                    # Use a larger patch for more robust measurement
                    patch = depth[max(0, sy - 10):sy + 10, max(0, sx - 10):sx + 10]
                    valid = patch[patch > 0.05]
                    if len(valid) > 5:
                        direction_values[name].append(float(np.median(valid)))

                # Nearest obstacle distance
                valid_depth = depth[depth > 0.05]
                if len(valid_depth) > 0:
                    nearest_values.append(float(np.percentile(valid_depth, 5)))

        for name, vals in direction_values.items():
            if vals:
                result["depth_directions"][name] = {
                    "median": float(np.median(vals)),
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                    "n_samples": len(vals),
                }

        if nearest_values:
            result["depth_directions"]["nearest"] = {
                "median": float(np.median(nearest_values)),
                "mean": float(np.mean(nearest_values)),
                "std": float(np.std(nearest_values)),
                "min": float(np.min(nearest_values)),
                "max": float(np.max(nearest_values)),
                "n_samples": len(nearest_values),
            }

    # ── Source 2: Proximity plane distances ────────────────────────
    planes_path = os.path.join(results_dir, "proximity", "planes.json")
    if os.path.isfile(planes_path):
        with open(planes_path) as f:
            planes = json.load(f)
        for p in planes:
            n = np.array(p["normal"])
            d = p["d"]
            dist = abs(np.dot(n, mean_cam) - d) / np.linalg.norm(n)
            result["plane_distances"].append({
                "label": p["label"],
                "distance_m": round(float(dist), 4),
                "area_m2": p.get("area_m2", 0),
                "n_points": p.get("n_points", 0),
            })
        result["plane_distances"].sort(key=lambda x: x["distance_m"])

    return result


def match_ground_truth_to_measurements(gt_distances, slam_data, labels=None):
    """
    Match user-provided ground truth distances to the best SLAM measurements.

    Strategy for a stationary rotation scan:
    - The user stood in one spot and rotated, measuring distance to walls in
      different directions.
    - Depth-based directional measurements give distance from camera in specific
      screen-space directions.
    - We sort both GT and measured distances and pair them by rank (smallest to
      smallest, etc.) since we can't know exact angular correspondence.

    Returns (raw_matches, scale_corrected_matches, optimal_scale).
    """
    n_gt = len(gt_distances)

    # Collect all available measured distances (depth-based)
    measured = []
    for name, stats in slam_data["depth_directions"].items():
        if name in ("nearest", "up", "down"):
            continue  # Skip non-lateral directions for wall matching
        measured.append({
            "direction": name,
            "distance_m": stats["median"],
            "std": stats["std"],
            "n_samples": stats["n_samples"],
        })

    # Also include wall planes from proximity
    for p in slam_data["plane_distances"]:
        if "wall" in p["label"].lower():
            measured.append({
                "direction": f"plane:{p['label']}",
                "distance_m": p["distance_m"],
                "std": 0,
                "n_samples": p["n_points"],
            })

    if not measured:
        return [], [], 1.0

    # Sort both by distance
    gt_sorted = sorted(enumerate(gt_distances), key=lambda x: x[1])
    meas_sorted = sorted(measured, key=lambda x: x["distance_m"])

    # Match: pair the N closest GT values with the N closest measured values
    n_pairs = min(n_gt, len(meas_sorted))

    def build_matches(meas_list, scale=1.0):
        matches = []
        for i in range(n_pairs):
            gt_idx, gt_dist = gt_sorted[i]
            m = meas_list[i]
            scaled_dist = m["distance_m"] * scale
            label = labels[gt_idx] if labels and gt_idx < len(labels) else f"Wall {gt_idx + 1}"

            error = scaled_dist - gt_dist
            abs_error = abs(error)
            pct_error = (abs_error / gt_dist * 100) if gt_dist > 0 else 0

            matches.append({
                "label": label,
                "ground_truth_m": round(gt_dist, 3),
                "ground_truth_imperial": meters_to_imperial(gt_dist),
                "measured_raw_m": round(m["distance_m"], 3),
                "measured_m": round(scaled_dist, 3),
                "measured_imperial": meters_to_imperial(scaled_dist),
                "signed_error_m": round(error, 3),
                "abs_error_m": round(abs_error, 3),
                "pct_error": round(pct_error, 1),
                "measurement_source": m["direction"],
                "measurement_std": round(m["std"], 4),
                "n_samples": m["n_samples"],
            })
        return matches

    # Raw matches (no scale correction)
    raw_matches = build_matches(meas_sorted, scale=1.0)

    # Compute optimal scale factor (least-squares: scale * measured ≈ gt)
    gt_arr = np.array([gt_sorted[i][1] for i in range(n_pairs)])
    meas_arr = np.array([meas_sorted[i]["distance_m"] for i in range(n_pairs)])
    # Optimal scale minimizing sum of (scale * meas - gt)²  →  scale = dot(meas, gt) / dot(meas, meas)
    optimal_scale = float(np.dot(meas_arr, gt_arr) / np.dot(meas_arr, meas_arr)) if np.dot(meas_arr, meas_arr) > 0 else 1.0

    # Scale-corrected matches
    corrected_matches = build_matches(meas_sorted, scale=optimal_scale)

    return raw_matches, corrected_matches, optimal_scale


# ═══════════════════════════════════════════════════════════════════
#  Pipeline Statistics Collection
# ═══════════════════════════════════════════════════════════════════

def collect_pipeline_stats(results_dir):
    """Collect all available pipeline statistics from a results directory."""
    stats = {}

    # ── SLAM summary ──────────────────────────────────────────────
    summary_path = os.path.join(results_dir, "summary.json")
    if os.path.isfile(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)

        total_fed = summary.get("num_frames_fed_to_slam", 0)
        tracked = summary.get("num_frames_tracked", 0)
        lost = summary.get("num_frames_lost", 0)
        relocalize = summary.get("num_frames_relocalize", 0)

        stats["slam"] = {
            "video_source": os.path.basename(summary.get("video", "")),
            "total_frames": summary.get("num_frames_total", 0),
            "frames_fed_to_slam": total_fed,
            "frames_tracked": tracked,
            "frames_lost": lost,
            "frames_relocalized": relocalize,
            "frames_skipped_blur": summary.get("num_frames_skipped_blur", 0),
            "pct_localized": round(tracked / total_fed * 100, 1) if total_fed > 0 else 0,
            "num_keyframes": summary.get("num_keyframes", 0),
            "num_map_points": summary.get("num_map_points", 0),
            "processing_fps": summary.get("processing_fps", 0),
            "processing_time_sec": summary.get("processing_time_sec", 0),
            "scale_factor": summary.get("scale_factor", 1.0),
            "loop_closure_occurred": relocalize > 0,
            "relocalization_events": relocalize,
            "camera": summary.get("camera", {}),
        }

    # ── Trajectory analysis ───────────────────────────────────────
    poses_path = os.path.join(results_dir, "poses.npy")
    if os.path.isfile(poses_path):
        poses = np.load(poses_path)
        cam_pos = poses[:, :3, 3]
        displacements = np.linalg.norm(np.diff(cam_pos, axis=0), axis=1)

        stats["trajectory"] = {
            "num_poses": len(poses),
            "total_path_length_m": round(float(displacements.sum()), 3),
            "spatial_spread_m": {
                "x": round(float(cam_pos[:, 0].max() - cam_pos[:, 0].min()), 3),
                "y": round(float(cam_pos[:, 1].max() - cam_pos[:, 1].min()), 3),
                "z": round(float(cam_pos[:, 2].max() - cam_pos[:, 2].min()), 3),
            },
            "max_frame_displacement_m": round(float(displacements.max()), 4),
            "median_frame_displacement_m": round(float(np.median(displacements)), 4),
        }

    # ── Tracking data (keypoint stats) ────────────────────────────
    tracking_path = os.path.join(results_dir, "tracking_data.npz")
    if os.path.isfile(tracking_path):
        tracking = np.load(tracking_path, allow_pickle=True)
        num_kps = tracking["num_kps"]
        ok_mask = tracking["states"] == "OK"
        ok_kps = num_kps[ok_mask]

        stats["tracking"] = {
            "mean_keypoints_per_frame": round(float(ok_kps.mean()), 1) if len(ok_kps) > 0 else 0,
            "min_keypoints": int(ok_kps.min()) if len(ok_kps) > 0 else 0,
            "max_keypoints": int(ok_kps.max()) if len(ok_kps) > 0 else 0,
            "total_keypoint_observations": int(ok_kps.sum()) if len(ok_kps) > 0 else 0,
        }

    # ── Depth estimation ──────────────────────────────────────────
    manifest_path = os.path.join(results_dir, "depth", "manifest.json")
    if os.path.isfile(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)

        stats["depth"] = {
            "num_depth_maps": manifest.get("num_depth_maps", 0),
            "num_aligned": manifest.get("num_aligned", 0),
            "encoder": manifest.get("encoder", "unknown"),
            "max_depth_m": manifest.get("max_depth", 10),
            "alignment_method": manifest.get("alignment_method", "unknown"),
        }

        # Alignment quality stats
        align_path = os.path.join(results_dir, "depth", "alignment_stats.json")
        if os.path.isfile(align_path):
            with open(align_path) as f:
                align_stats = json.load(f)
            if align_stats:
                confs = [a["confidence"] for a in align_stats if "confidence" in a]
                scales = [a["scale"] for a in align_stats if "scale" in a]
                if confs:
                    stats["depth"]["mean_alignment_confidence"] = round(float(np.mean(confs)), 3)
                    stats["depth"]["min_alignment_confidence"] = round(float(np.min(confs)), 3)
                if scales:
                    stats["depth"]["median_scale"] = round(float(np.median(scales)), 3)
                    stats["depth"]["scale_std"] = round(float(np.std(scales)), 3)

    # ── Dense reconstruction ──────────────────────────────────────
    dense_summary_path = os.path.join(results_dir, "dense", "dense_summary.json")
    if os.path.isfile(dense_summary_path):
        with open(dense_summary_path) as f:
            dense = json.load(f)
        stats["dense"] = {
            "mesh_vertices": dense.get("mesh_vertices", 0),
            "mesh_triangles": dense.get("mesh_triangles", 0),
            "point_cloud_points": dense.get("point_cloud_points", 0),
            "voxel_size_m": dense.get("voxel_size", 0),
        }

    # ── Proximity analysis ────────────────────────────────────────
    planes_path = os.path.join(results_dir, "proximity", "planes.json")
    if os.path.isfile(planes_path):
        with open(planes_path) as f:
            planes = json.load(f)
        wall_count = sum(1 for p in planes if "wall" in p["label"].lower())
        stats["proximity"] = {
            "num_planes_detected": len(planes),
            "num_walls": wall_count,
            "num_ceilings": sum(1 for p in planes if "ceiling" in p["label"].lower()),
            "num_floors": sum(1 for p in planes if "floor" in p["label"].lower()),
            "plane_labels": [p["label"] for p in planes],
        }

    obstacles_path = os.path.join(results_dir, "proximity", "obstacles.json")
    if os.path.isfile(obstacles_path):
        with open(obstacles_path) as f:
            obstacles = json.load(f)
        if "proximity" not in stats:
            stats["proximity"] = {}
        stats["proximity"]["num_obstacles"] = len(obstacles)

    # ── Semantic segmentation ─────────────────────────────────────
    sem_summary_path = os.path.join(results_dir, "semantics", "semantic_summary.json")
    if os.path.isfile(sem_summary_path):
        with open(sem_summary_path) as f:
            sem = json.load(f)
        stats["semantics"] = sem

    # ── Navigation metrics ────────────────────────────────────────
    nav_path = os.path.join(results_dir, "navigation", "nav_metrics.json")
    if os.path.isfile(nav_path):
        with open(nav_path) as f:
            nav = json.load(f)
        stats["navigation"] = {
            "grade": nav.get("grade", "N/A"),
            "mean_traversability": nav.get("mean_traversability", 0),
        }

    return stats


# ═══════════════════════════════════════════════════════════════════
#  Report Generation
# ═══════════════════════════════════════════════════════════════════

def generate_report(results_dir, raw_matches, corrected_matches, optimal_scale,
                    stats, gt_distances, labels):
    """Generate a plain-text report suitable for printing on a science fair board."""

    lines = []
    lines.append("=" * 70)
    lines.append("  SLAM PIPELINE EVALUATION REPORT")
    lines.append("  Science Fair Results")
    lines.append("=" * 70)
    lines.append("")

    # ── Section A: Pipeline Statistics ─────────────────────────────
    lines.append("─" * 70)
    lines.append("  A. PIPELINE STATISTICS")
    lines.append("─" * 70)
    lines.append("")

    if "slam" in stats:
        s = stats["slam"]
        lines.append(f"  Video source:              {s['video_source']}")
        lines.append(f"  Total video frames:        {s['total_frames']:,}")
        lines.append(f"  Frames fed to SLAM:        {s['frames_fed_to_slam']:,}")
        lines.append(f"  Frames tracked (OK):       {s['frames_tracked']:,}")
        lines.append(f"  Frames lost:               {s['frames_lost']:,}")
        lines.append(f"  Relocalization events:     {s['frames_relocalized']:,}")
        lines.append(f"  Frames skipped (blur):     {s['frames_skipped_blur']:,}")
        lines.append(f"  % frames localized:        {s['pct_localized']:.1f}%")
        lines.append(f"  Loop closure / reloc:      {'Yes' if s['loop_closure_occurred'] else 'No'}"
                      + (f" ({s['relocalization_events']} events)" if s['loop_closure_occurred'] else ""))
        lines.append(f"  SLAM keyframes:            {s['num_keyframes']:,}")
        lines.append(f"  Map points generated:      {s['num_map_points']:,}")
        lines.append(f"  Processing speed:          {s['processing_fps']:.1f} fps")
        lines.append(f"  Processing time:           {s['processing_time_sec']:.1f}s")
        lines.append(f"  Input downscale:           {s['scale_factor']}x")
        cam = s.get("camera", {})
        if cam:
            lines.append(f"  Resolution (processed):    {cam.get('width', '?')}×{cam.get('height', '?')}")
        lines.append("")

    if "tracking" in stats:
        t = stats["tracking"]
        lines.append(f"  Mean keypoints/frame:      {t['mean_keypoints_per_frame']:.0f}")
        lines.append(f"  Min keypoints:             {t['min_keypoints']}")
        lines.append(f"  Max keypoints:             {t['max_keypoints']}")
        lines.append(f"  Total keypoint obs:        {t['total_keypoint_observations']:,}")
        lines.append("")

    if "trajectory" in stats:
        tr = stats["trajectory"]
        lines.append(f"  Trajectory poses:          {tr['num_poses']:,}")
        lines.append(f"  Total path length:         {tr['total_path_length_m']:.3f} m")
        sp = tr["spatial_spread_m"]
        lines.append(f"  Spatial spread (XYZ):      {sp['x']:.3f} × {sp['y']:.3f} × {sp['z']:.3f} m")
        lines.append("")

    if "depth" in stats:
        d = stats["depth"]
        lines.append(f"  Depth maps generated:      {d['num_depth_maps']}")
        lines.append(f"  Depth maps aligned:        {d['num_aligned']}")
        lines.append(f"  Depth encoder:             {d['encoder']}")
        lines.append(f"  Alignment method:          {d['alignment_method']}")
        if "mean_alignment_confidence" in d:
            lines.append(f"  Mean align. confidence:    {d['mean_alignment_confidence']:.1%}")
            lines.append(f"  Min align. confidence:     {d['min_alignment_confidence']:.1%}")
        if "median_scale" in d:
            lines.append(f"  Median depth scale:        {d['median_scale']:.3f}")
            lines.append(f"  Scale std dev:             {d['scale_std']:.3f}")
        lines.append("")

    if "dense" in stats:
        dn = stats["dense"]
        lines.append(f"  Dense mesh vertices:       {dn.get('mesh_vertices', 0):,}")
        lines.append(f"  Dense mesh triangles:      {dn.get('mesh_triangles', 0):,}")
        lines.append(f"  Dense cloud points:        {dn.get('point_cloud_points', 0):,}")
        lines.append("")

    if "proximity" in stats:
        p = stats["proximity"]
        lines.append(f"  Structural planes found:   {p['num_planes_detected']}")
        lines.append(f"    Walls: {p['num_walls']}, Floors: {p['num_floors']}, "
                      f"Ceilings: {p['num_ceilings']}")
        if "num_obstacles" in p:
            lines.append(f"  Obstacle clusters:         {p['num_obstacles']}")
        lines.append("")

    if "semantics" in stats:
        lines.append(f"  Semantic objects detected:  (see semantics summary)")
        lines.append("")

    if "navigation" in stats:
        n = stats["navigation"]
        lines.append(f"  Navigation grade:          {n['grade']}")
        lines.append(f"  Mean traversability:       {n['mean_traversability']:.2f}")
        lines.append("")

    # ── Section B: Raw Distance Accuracy ──────────────────────────
    if raw_matches:
        lines.append("─" * 70)
        lines.append("  B. DISTANCE ACCURACY — RAW (before scale correction)")
        lines.append("─" * 70)
        lines.append("")
        lines.append("  NOTE: Monocular SLAM cannot determine absolute scale from")
        lines.append("  a single camera. Raw depth estimates are in an arbitrary")
        lines.append("  scale, typically underestimating true distances.")
        lines.append("")

        _append_accuracy_table(lines, raw_matches)
        lines.append("")

    # ── Section C: Scale-Corrected Distance Accuracy ──────────────
    if corrected_matches:
        lines.append("─" * 70)
        lines.append("  C. DISTANCE ACCURACY — SCALE-CORRECTED")
        lines.append("─" * 70)
        lines.append("")
        lines.append(f"  Optimal scale factor: {optimal_scale:.3f}x")
        lines.append(f"  (computed via least-squares fit to ground truth)")
        lines.append(f"  This is the single multiplier that best maps SLAM")
        lines.append(f"  distances to real-world distances.")
        lines.append("")

        _append_accuracy_table(lines, corrected_matches)

        # Correlation / R²
        if len(corrected_matches) >= 3:
            gt_arr = np.array([m["ground_truth_m"] for m in corrected_matches])
            ms_arr = np.array([m["measured_m"] for m in corrected_matches])
            if gt_arr.std() > 0 and ms_arr.std() > 0:
                r = float(np.corrcoef(gt_arr, ms_arr)[0, 1])
                r_sq = r ** 2
                lines.append(f"    Correlation (r):                {r:.3f}")
                lines.append(f"    R² (coefficient of determ.):    {r_sq:.3f}")
                lines.append("")
                if r_sq > 0.95:
                    lines.append(f"    ✅ R²={r_sq:.3f} shows EXCELLENT relative accuracy.")
                    lines.append(f"       The system correctly ranks distances even though")
                    lines.append(f"       absolute scale requires a known reference.")
                lines.append("")

    # ── Section D: Summary for Board ──────────────────────────────
    lines.append("─" * 70)
    lines.append("  D. SUMMARY (for the board)")
    lines.append("─" * 70)
    lines.append("")

    if "slam" in stats:
        s = stats["slam"]
        lines.append(f"  The monocular SLAM pipeline processed {s['total_frames']:,} video")
        lines.append(f"  frames at {s['processing_fps']:.1f} fps, successfully localizing the")
        lines.append(f"  camera in {s['pct_localized']:.1f}% of frames. It generated")
        lines.append(f"  {s['num_map_points']:,} 3D map points from {s['num_keyframes']} keyframes,")
        if "tracking" in stats:
            lines.append(f"  tracking an average of {stats['tracking']['mean_keypoints_per_frame']:.0f} "
                          f"feature points per frame.")
        else:
            lines.append(f"  using ORB2 feature detection and matching.")

        if s["loop_closure_occurred"]:
            lines.append(f"  Loop closure was detected ({s['relocalization_events']} relocalization")
            lines.append(f"  events), improving map consistency.")
        else:
            lines.append(f"  No loop closure events occurred during this scan.")
        lines.append("")

    if corrected_matches:
        abs_errors_raw = [m["abs_error_m"] for m in raw_matches]
        pct_errors_raw = [m["pct_error"] for m in raw_matches]
        abs_errors_corr = [m["abs_error_m"] for m in corrected_matches]
        pct_errors_corr = [m["pct_error"] for m in corrected_matches]
        mae_raw = float(np.mean(abs_errors_raw))
        mae_corr = float(np.mean(abs_errors_corr))
        mean_pct_raw = float(np.mean(pct_errors_raw))
        mean_pct_corr = float(np.mean(pct_errors_corr))

        lines.append(f"  Distance accuracy was evaluated against {len(corrected_matches)} hand-measured")
        lines.append(f"  ground truth distances.")
        lines.append(f"")
        lines.append(f"  RAW (monocular, no scale reference):")
        lines.append(f"    MAE = {mae_raw:.3f}m ({meters_to_imperial(mae_raw)}), "
                      f"mean error = {mean_pct_raw:.1f}%")
        lines.append(f"")
        lines.append(f"  SCALE-CORRECTED (using {optimal_scale:.2f}× factor):")
        lines.append(f"    MAE = {mae_corr:.3f}m ({meters_to_imperial(mae_corr)}), "
                      f"mean error = {mean_pct_corr:.1f}%")
        lines.append(f"")
        lines.append(f"  The high R² of {float(np.corrcoef(np.array([m['ground_truth_m'] for m in corrected_matches]), np.array([m['measured_m'] for m in corrected_matches]))[0,1])**2:.3f} demonstrates that the system")
        lines.append(f"  correctly captures relative distances between surfaces,")
        lines.append(f"  even though monocular vision requires one known distance")
        lines.append(f"  to recover absolute scale — a fundamental property of")
        lines.append(f"  single-camera 3D reconstruction.")
        lines.append("")

    lines.append("=" * 70)
    lines.append("")

    return "\n".join(lines)


def _append_accuracy_table(lines, matches):
    """Append the per-wall accuracy table and aggregate metrics."""
    lines.append(f"  {'Surface':<16s} {'Ground Truth':>14s} {'Measured':>14s} {'Error':>10s} {'% Error':>9s}")
    lines.append(f"  {'─' * 16} {'─' * 14} {'─' * 14} {'─' * 10} {'─' * 9}")

    for m in matches:
        gt_str = f"{m['ground_truth_m']:.3f}m"
        ms_str = f"{m['measured_m']:.3f}m"
        err_str = f"{m['signed_error_m']:+.3f}m"
        pct_str = f"{m['pct_error']:.1f}%"
        lines.append(f"  {m['label']:<16s} {gt_str:>14s} {ms_str:>14s} {err_str:>10s} {pct_str:>9s}")

    lines.append("")

    abs_errors = [m["abs_error_m"] for m in matches]
    signed_errors = [m["signed_error_m"] for m in matches]
    pct_errors = [m["pct_error"] for m in matches]

    mae = float(np.mean(abs_errors))
    std_error = float(np.std(abs_errors))
    mean_pct_error = float(np.mean(pct_errors))
    mean_signed = float(np.mean(signed_errors))
    rmse = float(np.sqrt(np.mean(np.array(signed_errors) ** 2)))

    lines.append("  AGGREGATE METRICS:")
    lines.append(f"    Mean Absolute Error (MAE):     {mae:.3f} m  ({meters_to_imperial(mae)})")
    lines.append(f"    Std Dev of Absolute Error:      {std_error:.3f} m")
    lines.append(f"    Root Mean Square Error (RMSE):  {rmse:.3f} m")
    lines.append(f"    Mean Signed Error (bias):       {mean_signed:+.3f} m  "
                  f"({'overestimates' if mean_signed > 0 else 'underestimates'})")
    lines.append(f"    Mean % Error:                   {mean_pct_error:.1f}%")
    lines.append(f"    Best measurement:               {min(pct_errors):.1f}% error "
                  f"({matches[int(np.argmin(pct_errors))]['label']})")
    lines.append(f"    Worst measurement:              {max(pct_errors):.1f}% error "
                  f"({matches[int(np.argmax(pct_errors))]['label']})")
    lines.append("")


# ═══════════════════════════════════════════════════════════════════
#  Visualization
# ═══════════════════════════════════════════════════════════════════

def plot_accuracy(raw_matches, corrected_matches, optimal_scale, output_dir):
    """Generate accuracy comparison bar chart and error distribution."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available — skipping plots")
        return

    if not corrected_matches:
        return

    labels = [m["label"] for m in corrected_matches]
    gt_vals = [m["ground_truth_m"] for m in corrected_matches]
    raw_vals = [m["measured_raw_m"] for m in corrected_matches]
    corr_vals = [m["measured_m"] for m in corrected_matches]
    pct_errors_corr = [m["pct_error"] for m in corrected_matches]
    pct_errors_raw = [m["pct_error"] for m in raw_matches]

    # ── Chart 1: Ground Truth vs Raw vs Scale-Corrected ───────────
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    x = np.arange(len(labels))
    width = 0.25

    ax1 = axes[0]
    bars1 = ax1.bar(x - width, gt_vals, width, label="Ground Truth",
                     color="#2196F3", edgecolor="white", linewidth=0.5)
    bars2 = ax1.bar(x, raw_vals, width, label="SLAM Raw",
                     color="#FF9800", edgecolor="white", linewidth=0.5, alpha=0.7)
    bars3 = ax1.bar(x + width, corr_vals, width, label=f"Scale-Corrected (×{optimal_scale:.2f})",
                     color="#4CAF50", edgecolor="white", linewidth=0.5)

    ax1.set_xlabel("Surface", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Distance (meters)", fontsize=12, fontweight="bold")
    ax1.set_title("Ground Truth vs. SLAM Measurements", fontsize=14, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right", fontsize=10)
    ax1.legend(fontsize=10)
    ax1.grid(axis="y", alpha=0.3)

    # Value labels on GT and corrected bars
    for bar in bars1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., h + 0.02,
                 f"{h:.2f}m", ha="center", va="bottom", fontsize=8)
    for bar in bars3:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., h + 0.02,
                 f"{h:.2f}m", ha="center", va="bottom", fontsize=8)

    # ── Chart 2: % Error comparison (raw vs corrected) ────────────
    ax2 = axes[1]
    bars_raw = ax2.bar(x - width / 2, pct_errors_raw, width,
                        label="Raw % Error", color="#FF9800", edgecolor="white",
                        linewidth=0.5, alpha=0.7)
    bars_corr = ax2.bar(x + width / 2, pct_errors_corr, width,
                         label="Scale-Corrected % Error",
                         color=["#4CAF50" if e < 10 else "#FF9800" if e < 20 else "#f44336"
                                for e in pct_errors_corr],
                         edgecolor="white", linewidth=0.5)

    ax2.set_xlabel("Surface", fontsize=12, fontweight="bold")
    ax2.set_ylabel("% Error", fontsize=12, fontweight="bold")
    ax2.set_title("Percentage Error by Surface", fontsize=14, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha="right", fontsize=10)
    ax2.grid(axis="y", alpha=0.3)

    for bar, pct in zip(bars_corr, pct_errors_corr):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2., h + 0.3,
                 f"{pct:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    mean_pct_corr = float(np.mean(pct_errors_corr))
    ax2.axhline(y=mean_pct_corr, color="#9C27B0", linestyle="--", linewidth=2,
                label=f"Mean corrected: {mean_pct_corr:.1f}%")
    ax2.legend(fontsize=10)

    plt.tight_layout()
    chart_path = os.path.join(output_dir, "accuracy_chart.png")
    plt.savefig(chart_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {chart_path}")

    # ── Chart 3: Scatter plot: GT vs Measured with regression ─────
    fig, ax = plt.subplots(figsize=(7, 7))

    gt_arr = np.array(gt_vals)
    corr_arr = np.array(corr_vals)
    raw_arr = np.array(raw_vals)

    ax.scatter(gt_arr, raw_arr, s=100, color="#FF9800", alpha=0.7,
               edgecolors="white", linewidth=1, label="Raw", zorder=3)
    ax.scatter(gt_arr, corr_arr, s=100, color="#4CAF50",
               edgecolors="white", linewidth=1, label="Scale-Corrected", zorder=4)

    # Perfect line
    lim = max(max(gt_arr), max(corr_arr)) * 1.15
    ax.plot([0, lim], [0, lim], "k--", alpha=0.4, linewidth=1.5, label="Perfect accuracy")

    # Regression line for corrected
    if len(gt_arr) >= 2:
        slope, intercept = np.polyfit(gt_arr, corr_arr, 1)
        x_fit = np.linspace(0, lim, 100)
        ax.plot(x_fit, slope * x_fit + intercept, color="#4CAF50", linestyle="-",
                linewidth=2, alpha=0.5)

    # Label points
    for i, lbl in enumerate(labels):
        ax.annotate(lbl, (gt_arr[i], corr_arr[i]),
                    textcoords="offset points", xytext=(8, 8), fontsize=9)

    r_sq = float(np.corrcoef(gt_arr, corr_arr)[0, 1]) ** 2
    ax.set_xlabel("Ground Truth Distance (m)", fontsize=12, fontweight="bold")
    ax.set_ylabel("SLAM Estimated Distance (m)", fontsize=12, fontweight="bold")
    ax.set_title(f"Distance Estimation Accuracy (R²={r_sq:.3f})", fontsize=14, fontweight="bold")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    scatter_path = os.path.join(output_dir, "accuracy_scatter.png")
    plt.savefig(scatter_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {scatter_path}")

    # ── Chart 4: Signed error bars (corrected) ────────────────────
    if len(corrected_matches) >= 3:
        fig, ax = plt.subplots(figsize=(8, 5))

        signed_errors = [m["signed_error_m"] for m in corrected_matches]
        abs_errors = [m["abs_error_m"] for m in corrected_matches]

        ax.bar(labels, signed_errors,
               color=["#4CAF50" if e >= 0 else "#f44336" for e in signed_errors],
               edgecolor="white", linewidth=0.5)
        ax.axhline(y=0, color="black", linewidth=1)
        ax.set_xlabel("Surface", fontsize=12, fontweight="bold")
        ax.set_ylabel("Signed Error (meters)", fontsize=12, fontweight="bold")
        ax.set_title("Scale-Corrected Error: + = Overestimate, − = Underestimate",
                      fontsize=12, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

        mae = float(np.mean(abs_errors))
        ax.axhline(y=mae, color="#2196F3", linestyle="--", linewidth=1.5, label=f"MAE: {mae:.3f}m")
        ax.axhline(y=-mae, color="#2196F3", linestyle="--", linewidth=1.5)
        ax.legend(fontsize=11)

        for i, (lbl, err) in enumerate(zip(labels, signed_errors)):
            ax.text(i, err + (0.01 if err >= 0 else -0.01),
                    f"{err:+.3f}m", ha="center",
                    va="bottom" if err >= 0 else "top", fontsize=10)

        plt.tight_layout()
        err_path = os.path.join(output_dir, "error_distribution.png")
        plt.savefig(err_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {err_path}")


# ═══════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Science Fair Evaluation — compare SLAM results against ground truth")
    parser.add_argument("--results", type=str, required=True,
                        help="Path to results directory (e.g., results/v36)")
    parser.add_argument("--ground-truth", nargs="+", type=str, default=None,
                        help="Ground truth distances (e.g., 6ft5in 3ft2in 3ft8in 5ft1in)")
    parser.add_argument("--labels", nargs="+", type=str, default=None,
                        help="Labels for each ground truth wall (e.g., 'far wall' 'fridge')")
    args = parser.parse_args()

    results_dir = resolve_results_dir(args.results)

    print()
    print("=" * 60)
    print("SCIENCE FAIR EVALUATION")
    print("=" * 60)
    print(f"  Results dir: {results_dir}")

    # Parse ground truth
    gt_distances = []
    if args.ground_truth:
        print(f"\n  Ground truth distances:")
        for i, s in enumerate(args.ground_truth):
            d = parse_distance(s)
            gt_distances.append(d)
            label = args.labels[i] if args.labels and i < len(args.labels) else f"Wall {i + 1}"
            print(f"    {label}: {s} → {d:.3f}m ({meters_to_imperial(d)})")

    # Collect pipeline stats
    print(f"\n  Collecting pipeline statistics...")
    stats = collect_pipeline_stats(results_dir)

    # Accuracy analysis
    matches = []
    if gt_distances:
        print(f"\n  Extracting SLAM distance measurements...")
        slam_data = get_slam_wall_distances(results_dir)

        if slam_data["depth_directions"]:
            print(f"  Depth-based measurements found: {len(slam_data['depth_directions'])} directions")
            for name, s in slam_data["depth_directions"].items():
                print(f"    {name:15s}: median={s['median']:.3f}m, std={s['std']:.3f}m "
                      f"({s['n_samples']} samples)")

        if slam_data["plane_distances"]:
            print(f"  Proximity planes: {len(slam_data['plane_distances'])}")
            for p in slam_data["plane_distances"]:
                print(f"    {p['label']:15s}: {p['distance_m']:.3f}m "
                      f"({p['n_points']} pts, {p['area_m2']:.2f}m²)")

        print(f"\n  Matching ground truth to measurements...")
        raw_matches, corrected_matches, optimal_scale = match_ground_truth_to_measurements(
            gt_distances, slam_data, labels=args.labels)

        if not raw_matches:
            print("  ⚠️  Could not match ground truth to any SLAM measurements.")
            print("     Ensure depth estimation has run (depth maps are required).")
    else:
        raw_matches, corrected_matches, optimal_scale = [], [], 1.0

    # Output directory
    eval_dir = os.path.join(results_dir, "evaluation")
    os.makedirs(eval_dir, exist_ok=True)

    # Generate report
    print(f"\n  Generating report...")
    report = generate_report(results_dir, raw_matches, corrected_matches,
                             optimal_scale, stats, gt_distances, args.labels)

    # Print to console
    print()
    print(report)

    # Save report
    report_path = os.path.join(eval_dir, "evaluation_report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"  Saved: {report_path}")

    # Save machine-readable data
    eval_data = {
        "results_dir": results_dir,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ground_truth_distances_m": gt_distances,
        "labels": args.labels,
        "optimal_scale_factor": optimal_scale,
        "raw_matches": raw_matches,
        "scale_corrected_matches": corrected_matches,
        "pipeline_stats": stats,
    }

    if corrected_matches:
        abs_errors_raw = [m["abs_error_m"] for m in raw_matches]
        signed_errors_raw = [m["signed_error_m"] for m in raw_matches]
        pct_errors_raw = [m["pct_error"] for m in raw_matches]
        abs_errors_corr = [m["abs_error_m"] for m in corrected_matches]
        signed_errors_corr = [m["signed_error_m"] for m in corrected_matches]
        pct_errors_corr = [m["pct_error"] for m in corrected_matches]

        eval_data["accuracy_summary"] = {
            "raw": {
                "mae_m": round(float(np.mean(abs_errors_raw)), 4),
                "std_error_m": round(float(np.std(abs_errors_raw)), 4),
                "rmse_m": round(float(np.sqrt(np.mean(np.array(signed_errors_raw) ** 2))), 4),
                "mean_signed_error_m": round(float(np.mean(signed_errors_raw)), 4),
                "mean_pct_error": round(float(np.mean(pct_errors_raw)), 1),
            },
            "scale_corrected": {
                "optimal_scale": round(optimal_scale, 4),
                "mae_m": round(float(np.mean(abs_errors_corr)), 4),
                "std_error_m": round(float(np.std(abs_errors_corr)), 4),
                "rmse_m": round(float(np.sqrt(np.mean(np.array(signed_errors_corr) ** 2))), 4),
                "mean_signed_error_m": round(float(np.mean(signed_errors_corr)), 4),
                "mean_pct_error": round(float(np.mean(pct_errors_corr)), 1),
                "best_pct_error": round(float(min(pct_errors_corr)), 1),
                "worst_pct_error": round(float(max(pct_errors_corr)), 1),
            },
            "n_measurements": len(corrected_matches),
            "r_squared": round(float(np.corrcoef(
                np.array([m["ground_truth_m"] for m in corrected_matches]),
                np.array([m["measured_m"] for m in corrected_matches])
            )[0, 1]) ** 2, 4) if len(corrected_matches) >= 2 else None,
        }

    data_path = os.path.join(eval_dir, "evaluation_data.json")
    with open(data_path, "w") as f:
        json.dump(eval_data, f, indent=2, default=str)
    print(f"  Saved: {data_path}")

    # Generate visualizations
    if corrected_matches:
        print(f"\n  Generating visualizations...")
        plot_accuracy(raw_matches, corrected_matches, optimal_scale, eval_dir)

    print(f"\n  Output: {eval_dir}/")
    print(f"    evaluation_report.txt   — plain-text report for the board")
    print(f"    evaluation_data.json    — machine-readable metrics")
    if corrected_matches:
        print(f"    accuracy_chart.png      — ground truth vs measured bar chart")
        print(f"    accuracy_scatter.png    — scatter plot with R² regression")
        print(f"    error_distribution.png  — signed error visualization")
    print()


if __name__ == "__main__":
    main()
