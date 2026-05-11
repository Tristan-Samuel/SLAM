#!/usr/bin/env python3
"""
Proximity Analysis — Plane Smoothing + Continuous Distance Measurement
=======================================================================
Detects structural planes (walls, floor, ceiling) and obstacle clusters
from SLAM results, projects noisy points onto detected planes to create
clean flat surfaces, then computes device-centric distance measurements
from the camera to every detected surface for every frame.

Key capabilities:
  1. Multi-plane RANSAC — finds walls, floor, ceiling in the point cloud
  2. Plane-snapping — projects inlier points onto their planes for smooth geometry
  3. DBSCAN obstacle clustering — groups non-plane points into obstacles
  4. Continuous distance — camera-to-surface distance for ALL tracked frames,
     interpolated where no direct depth measurement exists
  5. Smoothed PLY output — a clean point cloud with flat plane surfaces

Inputs (from a completed SLAM + depth run):
  - summary.json          — camera params, video path
  - poses.npy             — all tracked camera poses (Nx4x4 Twc)
  - map_points.npy        — sparse 3D map points
  - depth/manifest.json   — depth estimation metadata
  - depth/depth_XXXX.npy  — per-keyframe metric depth maps
  - dense/dense_pointcloud.ply (optional — used if available)

Outputs:
  - proximity/planes.json           — detected planes with normals, labels, areas
  - proximity/obstacles.json        — detected obstacle clusters
  - proximity/distances.npy         — NxS array of per-frame distances (N=frames, S=surfaces)
  - proximity/distances.json        — human-readable per-frame distance summary
  - proximity/distance_labels.json  — ordered list of surface labels matching columns
  - proximity/proximity_plot.png    — distance-over-time visualization
  - proximity/smoothed_cloud.ply    — point cloud with plane points snapped flat
  - proximity/nearest_surface.npy   — Nx1 minimum distance to any structural surface

Usage:
  python proximity_analysis.py --results results/v23
  python proximity_analysis.py --results results     # auto-detects latest vN
"""

import os
import sys
import json
import argparse
import time
import numpy as np

try:
    import open3d as o3d
except ImportError:
    print("ERROR: open3d is required. Install it with: pip install open3d")
    sys.exit(1)


# CV convention (Y-down, Z-forward) → World/viewer convention (Y-up, Z-backward)
_CV2WORLD = np.array([[1, 0, 0, 0],
                       [0, -1, 0, 0],
                       [0, 0, -1, 0],
                       [0, 0, 0, 1]], dtype=np.float64)

# Semantic colors for structural plane types (uint8, RGB) used in point_type_colors.npy
_PLANE_TYPE_COLORS = {
    "floor":   np.array([ 43,  90, 139], dtype=np.uint8),  # brown
    "ceiling": np.array([200, 200, 200], dtype=np.uint8),  # light gray
    "wall":    np.array([ 70, 130, 180], dtype=np.uint8),  # steel blue
    "surface": np.array([210, 180, 140], dtype=np.uint8),  # tan
}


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
#  Plane Detection + Smoothing
# ═══════════════════════════════════════════════════════════════════

def classify_plane(normal, up=np.array([0, -1, 0])):
    """
    Classify a plane by its normal direction.

    Convention (typical SLAM):
      Y-axis points down (gravity), X-right, Z-forward
      Floor normal ~ (0, -1, 0), Ceiling ~ (0, 1, 0)
      Walls have near-zero Y-component in their normal
    """
    cos_up = np.dot(normal, up)
    ny = abs(normal[1])

    if abs(cos_up) > 0.8:
        return "floor" if cos_up > 0 else "ceiling"
    elif ny < 0.3:
        return "wall"
    else:
        return "surface"


def estimate_plane_area(points, normal):
    """Estimate the area of a plane segment by projecting to 2D and computing convex hull."""
    if len(points) < 3:
        return 0.0

    if abs(normal[0]) < 0.9:
        ref = np.array([1, 0, 0])
    else:
        ref = np.array([0, 1, 0])

    u = np.cross(normal, ref)
    u = u / np.linalg.norm(u)
    v = np.cross(normal, u)

    center = points.mean(axis=0)
    pts_centered = points - center
    proj_u = pts_centered @ u
    proj_v = pts_centered @ v
    pts_2d = np.column_stack([proj_u, proj_v])

    try:
        from scipy.spatial import ConvexHull
        hull = ConvexHull(pts_2d)
        return hull.volume  # In 2D, "volume" = area
    except Exception:
        span_u = proj_u.max() - proj_u.min()
        span_v = proj_v.max() - proj_v.min()
        return span_u * span_v * 0.7


def detect_planes_ransac(points, colors=None, max_planes=8, min_points=500,
                          distance_threshold=0.03, ransac_n=3, num_iterations=3000):
    """
    Detect multiple planes from a point cloud using iterative RANSAC.

    Returns list of dicts with plane parameters and inlier information,
    plus a per-point array mapping each point to its plane index (-1 = no plane).
    """
    n_total = len(points)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(colors)

    # Track which original points belong to which plane
    point_plane_ids = np.full(n_total, -1, dtype=int)

    remaining = pcd
    remaining_indices = np.arange(n_total)  # maps remaining -> original index
    planes = []

    for plane_idx in range(max_planes):
        if len(remaining.points) < min_points:
            break

        plane_model, inlier_indices = remaining.segment_plane(
            distance_threshold=distance_threshold,
            ransac_n=ransac_n,
            num_iterations=num_iterations,
        )

        if len(inlier_indices) < min_points:
            break

        a, b, c, d = plane_model
        normal = np.array([a, b, c])
        normal_len = np.linalg.norm(normal)
        if normal_len < 1e-8:
            break
        normal = normal / normal_len
        d = d / normal_len

        # Map back to original indices
        original_inlier_indices = remaining_indices[inlier_indices]
        inlier_pts = points[original_inlier_indices]
        center = inlier_pts.mean(axis=0)
        area = estimate_plane_area(inlier_pts, normal)

        # Average color of inlier points
        avg_color = [128, 128, 128]
        if colors is not None:
            avg_color = (colors[original_inlier_indices].mean(axis=0) * 255).astype(int).tolist()

        label = classify_plane(normal)
        same_base = sum(1 for p in planes if p["label"] == label or p["label"].startswith(label + "-"))
        if same_base > 0:
            display_label = f"{label}-{same_base + 1}"
        else:
            display_label = label

        # Record plane assignment
        point_plane_ids[original_inlier_indices] = plane_idx

        planes.append({
            "id": plane_idx,
            "normal": normal.tolist(),
            "d": float(d),
            "center": center.tolist(),
            "label": display_label,
            "n_points": len(inlier_indices),
            "area_m2": round(area, 2),
            "avg_color": avg_color,
            "inlier_indices": original_inlier_indices.tolist(),
        })

        # Remove inliers from remaining
        outlier_mask = np.ones(len(remaining.points), dtype=bool)
        outlier_mask[inlier_indices] = False
        remaining_indices = remaining_indices[outlier_mask]
        remaining = remaining.select_by_index(inlier_indices, invert=True)

    return planes, point_plane_ids


def snap_points_to_planes(points, colors, planes, point_plane_ids):
    """
    Snap points to their assigned planes to create smooth flat surfaces.

    For each point assigned to a plane, projects it onto the plane surface.
    Non-plane points are left unchanged.

    Returns (smoothed_points, smoothed_colors) -- same shape as input.
    """
    smoothed = points.copy()

    for plane in planes:
        normal = np.array(plane["normal"])
        d = plane["d"]
        mask = point_plane_ids == plane["id"]

        if mask.sum() == 0:
            continue

        plane_pts = points[mask]

        # Project each point onto the plane: p_proj = p - (n.p + d) * n
        signed_dist = plane_pts @ normal + d
        projected = plane_pts - signed_dist[:, np.newaxis] * normal[np.newaxis, :]

        smoothed[mask] = projected

    return smoothed, colors


# ═══════════════════════════════════════════════════════════════════
#  Obstacle Clustering
# ═══════════════════════════════════════════════════════════════════

def detect_obstacles(points, colors=None, point_plane_ids=None,
                     eps=0.15, min_cluster_points=50):
    """
    Cluster non-plane points into obstacle groups using DBSCAN.
    """
    if point_plane_ids is not None:
        non_plane_mask = point_plane_ids == -1
        obstacle_pts = points[non_plane_mask]
        obstacle_colors = colors[non_plane_mask] if colors is not None else None
    else:
        obstacle_pts = points
        obstacle_colors = colors

    if len(obstacle_pts) < min_cluster_points:
        return []

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(obstacle_pts)

    labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_cluster_points))

    if len(labels) == 0 or labels.max() < 0:
        return []

    obstacles = []
    for cluster_id in range(labels.max() + 1):
        mask = labels == cluster_id
        cluster_pts = obstacle_pts[mask]

        center = cluster_pts.mean(axis=0)
        bbox_min = cluster_pts.min(axis=0)
        bbox_max = cluster_pts.max(axis=0)
        extent = bbox_max - bbox_min

        avg_color = [128, 128, 128]
        if obstacle_colors is not None:
            c = obstacle_colors[mask].mean(axis=0)
            if c.max() <= 1.0:
                avg_color = (c * 255).astype(int).tolist()
            else:
                avg_color = c.astype(int).tolist()

        obstacles.append({
            "center": center.tolist(),
            "extent": extent.tolist(),
            "n_points": int(mask.sum()),
            "label": f"obstacle-{cluster_id + 1}",
            "bbox_min": bbox_min.tolist(),
            "bbox_max": bbox_max.tolist(),
            "avg_color": avg_color,
        })

    obstacles.sort(key=lambda o: o["n_points"], reverse=True)
    return obstacles[:20]


# ═══════════════════════════════════════════════════════════════════
#  Continuous Distance Computation
# ═══════════════════════════════════════════════════════════════════

def compute_continuous_distances(poses, planes, obstacles):
    """
    Compute continuous distances from camera to all surfaces for EVERY frame.

    Returns:
        distances: dict mapping surface labels -> 1D arrays (one distance per frame)
        nearest_surface: 1D array -- minimum distance to any plane for each frame
    """
    n_frames = len(poses)
    distances = {}
    cam_positions = poses[:, :3, 3]

    # Distance to each plane (vectorized)
    all_plane_dists = []
    for plane in planes:
        normal = np.array(plane["normal"])
        d = plane["d"]
        label = plane["label"]

        # Absolute perpendicular distance from camera to plane
        dists = np.abs(cam_positions @ normal + d)
        distances[label] = dists
        all_plane_dists.append(dists)

    # Nearest structural surface (minimum of all plane distances)
    if all_plane_dists:
        nearest_surface = np.min(np.stack(all_plane_dists), axis=0)
    else:
        nearest_surface = np.full(n_frames, np.nan)

    # Distance to each obstacle
    for obs in obstacles:
        label = obs["label"]
        bbox_min = np.array(obs["bbox_min"])
        bbox_max = np.array(obs["bbox_max"])

        # Vectorized: clamp each position to bbox, compute distance
        closest = np.clip(cam_positions, bbox_min, bbox_max)
        dists = np.linalg.norm(cam_positions - closest, axis=1)
        distances[label] = dists

    return distances, nearest_surface


def compute_directional_clearance(poses, planes, cam):
    """
    For each frame, compute clearance in camera-relative directions
    by ray-plane intersection.

    Directions: forward, left, right, up, down (in camera space).

    Returns dict of {direction_label: 1D array of clearance distances}.
    """
    n_frames = len(poses)
    fx, fy = cam["fx"], cam["fy"]
    cx, cy = cam["cx"], cam["cy"]
    w, h = int(cam["width"]), int(cam["height"])

    # Camera-space ray directions for key points
    ray_defs = {
        "forward":  (w // 2, h // 2),
        "left":     (w // 6, h // 2),
        "right":    (w * 5 // 6, h // 2),
        "up":       (w // 2, h // 6),
        "down":     (w // 2, h * 5 // 6),
    }

    clearances = {name: np.full(n_frames, np.nan) for name in ray_defs}

    # Pre-compute plane normals and d values
    plane_normals = np.array([p["normal"] for p in planes])  # M x 3
    plane_ds = np.array([p["d"] for p in planes])  # M

    if len(planes) == 0:
        return clearances

    for frame_idx in range(n_frames):
        Twc = poses[frame_idx]
        R = Twc[:3, :3]
        cam_pos = Twc[:3, 3]

        for name, (px, py) in ray_defs.items():
            # Ray direction in camera space
            ray_cam = np.array([(px - cx) / fx, (py - cy) / fy, 1.0])
            ray_cam /= np.linalg.norm(ray_cam)

            # Transform to world space
            ray_world = R @ ray_cam

            # Vectorized intersection with all planes
            denoms = plane_normals @ ray_world  # M
            valid_denom = np.abs(denoms) > 1e-8

            if not valid_denom.any():
                continue

            ts = -(plane_normals @ cam_pos + plane_ds) / np.where(valid_denom, denoms, 1.0)
            # Only forward intersections
            valid = valid_denom & (ts > 0.01)

            if valid.any():
                clearances[name][frame_idx] = float(ts[valid].min())

    return clearances


def depth_based_distances(results_dir, poses, cam):
    """
    Compute per-frame clearance directly from depth maps (when available).

    Prefers depth_metric/ (raw vitl metric predictions, true meters) over
    depth/ (SLAM-scale aligned depths).  Falls back to depth/ when
    depth_metric/ is missing.

    Returns dict of {direction: array} with NaN for frames without depth.
    """
    # Prefer depth_metric/ (true meters) over SLAM-scale depth/
    metric_dir = os.path.join(results_dir, "depth_metric")
    depth_dir   = os.path.join(results_dir, "depth")
    manifest_path = os.path.join(depth_dir, "manifest.json")

    if not os.path.isfile(manifest_path):
        return {}

    use_metric = os.path.isdir(metric_dir) and len(os.listdir(metric_dir)) > 0
    active_dir = metric_dir if use_metric else depth_dir
    if use_metric:
        print(f"  Depth clearance: using depth_metric/ (true meters)")

    with open(manifest_path) as f:
        manifest = json.load(f)

    frame_indices = set(manifest.get("frame_indices", []))
    if not frame_indices:
        return {}

    w, h = int(cam["width"]), int(cam["height"])

    sample_points = {
        "depth_forward": (w // 2, h // 2),
        "depth_left":    (w // 6, h // 2),
        "depth_right":   (w * 5 // 6, h // 2),
        "depth_up":      (w // 2, h // 6),
        "depth_down":    (w // 2, h * 5 // 6),
    }

    depth_distances = {name: np.full(len(poses), np.nan) for name in sample_points}
    depth_distances["depth_nearest"] = np.full(len(poses), np.nan)

    tracking_path = os.path.join(results_dir, "tracking_data.npz")
    if not os.path.isfile(tracking_path):
        return depth_distances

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

        depth_path = os.path.join(active_dir, f"depth_{frame_idx:06d}.npy")
        if not os.path.isfile(depth_path):
            # Fallback to the other dir
            depth_path = os.path.join(depth_dir, f"depth_{frame_idx:06d}.npy")
            if not os.path.isfile(depth_path):
                continue

        depth = np.load(depth_path)

        for name, (sx, sy) in sample_points.items():
            patch = depth[max(0, sy - 5):sy + 5, max(0, sx - 5):sx + 5]
            valid = patch[patch > 0.01]
            if len(valid) > 0:
                depth_distances[name][pose_idx] = float(np.median(valid))

        valid_depth = depth[depth > 0.05]
        if len(valid_depth) > 0:
            depth_distances["depth_nearest"][pose_idx] = float(np.percentile(valid_depth, 5))

    return depth_distances


def interpolate_distances(distances, max_gap=10):
    """
    Linearly interpolate NaN gaps in distance arrays for smooth timeseries.
    Only fills gaps of up to max_gap consecutive NaN values.
    """
    interpolated = {}
    for label, dists in distances.items():
        arr = dists.copy()
        nans = np.isnan(arr)
        if not nans.any():
            interpolated[label] = arr
            continue

        valid_mask = ~nans
        if valid_mask.sum() < 2:
            interpolated[label] = arr
            continue

        valid_idx = np.where(valid_mask)[0]
        valid_vals = arr[valid_mask]

        # Interpolate all positions
        interp = np.interp(np.arange(len(arr)), valid_idx, valid_vals)

        # But don't fill gaps that are too large
        in_gap = False
        gap_start = 0
        for i in range(len(arr)):
            if nans[i] and not in_gap:
                gap_start = i
                in_gap = True
            elif not nans[i] and in_gap:
                gap_len = i - gap_start
                if gap_len > max_gap:
                    interp[gap_start:i] = np.nan
                in_gap = False
        if in_gap:
            gap_len = len(arr) - gap_start
            if gap_len > max_gap:
                interp[gap_start:] = np.nan

        interpolated[label] = interp

    return interpolated


# ═══════════════════════════════════════════════════════════════════
#  Visualization
# ═══════════════════════════════════════════════════════════════════

def plot_distances(all_distances, timestamps, output_path, planes, obstacles):
    """Plot distance measurements over time -- clean, publication-quality."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Separate into categories
    plane_labels = {p["label"] for p in planes}
    obstacle_labels = {o["label"] for o in obstacles}

    plane_dists = {k: v for k, v in all_distances.items() if k in plane_labels}
    depth_dists = {k: v for k, v in all_distances.items() if k.startswith("depth_")}
    obstacle_dists = {k: v for k, v in all_distances.items() if k in obstacle_labels}
    directional_dists = {k: v for k, v in all_distances.items()
                         if k in ("forward", "left", "right", "up", "down")}

    # How many rows?
    n_rows = 0
    if plane_dists:
        n_rows += 1
    if directional_dists:
        n_rows += 1
    if depth_dists:
        n_rows += 1
    if obstacle_dists:
        n_rows += 1
    n_rows = max(n_rows, 1)

    fig, axes = plt.subplots(n_rows, 1, figsize=(14, 3.5 * n_rows), squeeze=False)
    n = len(list(all_distances.values())[0]) if all_distances else 0
    t = timestamps[:n] if timestamps is not None and len(timestamps) >= n else np.arange(n)

    row = 0
    colors_cycle = plt.cm.tab10.colors

    # Plot 1: Plane distances
    if plane_dists:
        ax = axes[row, 0]
        for idx, (label, dists) in enumerate(sorted(plane_dists.items())):
            color = colors_cycle[idx % len(colors_cycle)]
            valid = ~np.isnan(dists)
            if valid.sum() > 0:
                ax.plot(t[valid], dists[valid], linewidth=1.2, alpha=0.85,
                        label=label, color=color)
        ax.set_ylabel("Distance (m)")
        ax.set_title("Camera Distance to Structural Surfaces (Planes)")
        ax.legend(loc='upper right', fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)
        row += 1

    # Plot 2: Directional clearance
    if directional_dists and row < n_rows:
        ax = axes[row, 0]
        for idx, (label, dists) in enumerate(sorted(directional_dists.items())):
            color = colors_cycle[idx % len(colors_cycle)]
            valid = ~np.isnan(dists)
            if valid.sum() > 0:
                ax.plot(t[valid], dists[valid], linewidth=1.0, alpha=0.8,
                        label=label, color=color)
        ax.set_ylabel("Distance (m)")
        ax.set_title("Directional Clearance (ray-plane intersection)")
        ax.legend(loc='upper right', fontsize=8, ncol=3)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)
        row += 1

    # Plot 3: Depth-based clearance
    if depth_dists and row < n_rows:
        ax = axes[row, 0]
        for name, dists in sorted(depth_dists.items()):
            valid = ~np.isnan(dists)
            if valid.sum() > 0:
                ax.plot(t[valid], dists[valid], linewidth=1.0, alpha=0.7, label=name)
        ax.set_ylabel("Depth (m)")
        ax.set_title("Depth-Based Clearance (from depth maps)")
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)
        row += 1

    # Plot 4: Obstacle distances
    if obstacle_dists and row < n_rows:
        ax = axes[row, 0]
        for idx, (label, dists) in enumerate(sorted(obstacle_dists.items())[:5]):
            valid = ~np.isnan(dists)
            if valid.sum() > 0:
                ax.plot(t[valid], dists[valid], linewidth=1.0, alpha=0.7, label=label)
        ax.set_ylabel("Distance (m)")
        ax.set_title("Camera Distance to Obstacles")
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)
        row += 1

    axes[-1, 0].set_xlabel("Frame" if timestamps is None else "Time (s)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


# ═══════════════════════════════════════════════════════════════════
#  Main Pipeline
# ═══════════════════════════════════════════════════════════════════

def run_proximity_analysis(args):
    results_dir = os.path.abspath(args.results)
    print("=" * 60)
    print("PROXIMITY ANALYSIS -- Planes, Smoothing, Continuous Distance")
    print("=" * 60)
    print(f"  Results dir: {results_dir}")

    # Load data
    summary_path = os.path.join(results_dir, "summary.json")
    if not os.path.isfile(summary_path):
        print(f"ERROR: summary.json not found in {results_dir}")
        sys.exit(1)

    with open(summary_path) as f:
        summary = json.load(f)

    cam = summary["camera"]
    poses = np.load(os.path.join(results_dir, "poses.npy"))
    map_points = np.load(os.path.join(results_dir, "map_points.npy"))

    map_colors = None
    mc_path = os.path.join(results_dir, "map_colors.npy")
    if os.path.isfile(mc_path):
        map_colors = np.load(mc_path).astype(np.float64) / 255.0

    timestamps = None
    ts_path = os.path.join(results_dir, "timestamps.npy")
    if os.path.isfile(ts_path):
        timestamps = np.load(ts_path)

    print(f"  Poses: {len(poses)}")
    print(f"  Map points: {len(map_points)}")

    # Load point cloud
    dense_pcd_path = os.path.join(results_dir, "dense", "dense_pointcloud.ply")
    using_dense = False

    if os.path.isfile(dense_pcd_path) and not args.sparse_only:
        print(f"  Using dense point cloud for analysis")
        pcd = o3d.io.read_point_cloud(dense_pcd_path)
        points = np.asarray(pcd.points)
        colors = np.asarray(pcd.colors) if pcd.has_colors() else None

        if len(points) > 200000:
            pcd_down = pcd.voxel_down_sample(voxel_size=0.03)
            points = np.asarray(pcd_down.points)
            colors = np.asarray(pcd_down.colors) if pcd_down.has_colors() else None
            print(f"  Downsampled to {len(points):,} points for analysis")

        using_dense = True
    else:
        print(f"  Using sparse map points for analysis")
        points = map_points
        colors = map_colors

    prox_dir = os.path.join(results_dir, "proximity")
    os.makedirs(prox_dir, exist_ok=True)

    t_start = time.time()

    # ═══════════════════════════════════════════════════════════════
    #  Step 1: Multi-Plane RANSAC Detection
    # ═══════════════════════════════════════════════════════════════
    print(f"\n  Step 1: Multi-Plane RANSAC Detection")

    min_pts = max(100, len(points) // 100)
    planes, point_plane_ids = detect_planes_ransac(
        points, colors,
        max_planes=args.max_planes,
        min_points=min_pts,
        distance_threshold=args.plane_threshold,
        num_iterations=3000,
    )

    n_on_planes = int((point_plane_ids >= 0).sum())
    n_unassigned = int((point_plane_ids == -1).sum())

    if planes:
        print(f"  Found {len(planes)} planes ({n_on_planes:,} points on planes, "
              f"{n_unassigned:,} unassigned)")
        for p in planes:
            print(f"    {p['label']:12s} -- {p['n_points']:6,} pts, "
                  f"~{p['area_m2']:.1f} m2, "
                  f"normal=[{p['normal'][0]:.2f}, {p['normal'][1]:.2f}, {p['normal'][2]:.2f}]")
    else:
        print("  No planes detected")

    # Save planes (without bulky inlier_indices)
    planes_save = []
    for p in planes:
        p_copy = {k: v for k, v in p.items() if k != "inlier_indices"}
        planes_save.append(p_copy)
    planes_path = os.path.join(prox_dir, "planes.json")
    with open(planes_path, "w") as f:
        json.dump(planes_save, f, indent=2)

    # ── Export plane-based semantic colors for sparse map_points (used by map_viewer) ──
    if planes and len(map_points) > 0:
        # Assign each sparse map point to the first plane it falls within threshold
        sparse_pt_plane = np.full(len(map_points), -1, dtype=int)
        for plane in planes:
            normal  = np.array(plane["normal"])
            d_val   = plane["d"]
            dists   = np.abs(map_points @ normal + d_val)
            close   = dists < args.plane_threshold * 3.0
            unassigned = sparse_pt_plane == -1
            sparse_pt_plane[close & unassigned] = plane["id"]

        # Start from original map colors (uint8)
        if os.path.isfile(mc_path):
            sparse_colors_save = np.load(mc_path).astype(np.uint8)
        else:
            sparse_colors_save = np.full((len(map_points), 3), 128, dtype=np.uint8)

        # Override with plane-type color
        for plane in planes:
            label_base = plane["label"].split("-")[0]
            pcolor = _PLANE_TYPE_COLORS.get(label_base)
            if pcolor is not None:
                mask = sparse_pt_plane == plane["id"]
                sparse_colors_save[mask] = pcolor

        ptc_path = os.path.join(prox_dir, "point_type_colors.npy")
        np.save(ptc_path, sparse_colors_save)
        n_colored = int((sparse_pt_plane >= 0).sum())
        print(f"  Saved: proximity/point_type_colors.npy "
              f"({n_colored:,}/{len(map_points):,} plane-colored points)")

    # ═══════════════════════════════════════════════════════════════
    #  Step 2: Plane Smoothing -- Snap Points to Flat Surfaces
    # ═══════════════════════════════════════════════════════════════
    print(f"\n  Step 2: Plane Smoothing -- Snapping points to flat surfaces")

    if planes:
        smoothed_points, smoothed_colors = snap_points_to_planes(
            points, colors, planes, point_plane_ids
        )

        if n_on_planes > 0:
            displacements = np.linalg.norm(smoothed_points - points, axis=1)
            plane_displacements = displacements[point_plane_ids >= 0]
            print(f"  Snapped {n_on_planes:,} points onto planes")
            print(f"    Mean displacement: {plane_displacements.mean():.4f}m")
            print(f"    Max displacement:  {plane_displacements.max():.4f}m")
            print(f"    Median displacement: {np.median(plane_displacements):.4f}m")

        # Save smoothed point cloud
        smooth_pcd = o3d.geometry.PointCloud()
        smooth_pcd.points = o3d.utility.Vector3dVector(smoothed_points)
        if smoothed_colors is not None:
            sc = smoothed_colors
            if sc.max() > 1.0:
                sc = sc / 255.0
            smooth_pcd.colors = o3d.utility.Vector3dVector(sc)

        smooth_path = os.path.join(prox_dir, "smoothed_cloud.ply")
        smooth_pcd.transform(_CV2WORLD)
        o3d.io.write_point_cloud(smooth_path, smooth_pcd)
        print(f"  Saved: {smooth_path} ({len(smoothed_points):,} points)")

        # Generate mesh from smoothed point cloud
        print(f"  Generating mesh from smoothed cloud...")
        try:
            # Estimate normals (required for surface reconstruction)
            smooth_pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
            )
            # Orient normals consistently (towards camera positions if available)
            cam_center = poses[:, :3, 3].mean(axis=0) if len(poses) > 0 else np.array([0, 0, 0])
            smooth_pcd.orient_normals_towards_camera_location(cam_center)

            # Poisson surface reconstruction
            mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                smooth_pcd, depth=8, width=0, scale=1.1, linear_fit=False
            )

            # Remove low-density vertices (removes spurious triangles at edges)
            densities = np.asarray(densities)
            density_threshold = np.percentile(densities, 5)
            vertices_to_remove = densities < density_threshold
            mesh.remove_vertices_by_mask(vertices_to_remove)
            mesh.compute_vertex_normals()

            # Remove small disconnected components
            if len(mesh.triangles) > 100:
                triangle_clusters, cluster_n_triangles, _ = mesh.cluster_connected_triangles()
                triangle_clusters = np.asarray(triangle_clusters)
                cluster_n_triangles = np.asarray(cluster_n_triangles)
                # Keep clusters with at least 5% of total triangles
                min_cluster = max(50, int(len(mesh.triangles) * 0.05))
                keep_mask = cluster_n_triangles[triangle_clusters] >= min_cluster
                mesh.remove_triangles_by_mask(~keep_mask)
                mesh.remove_unreferenced_vertices()
                mesh.compute_vertex_normals()

            mesh_path = os.path.join(prox_dir, "smoothed_mesh.ply")
            mesh.transform(_CV2WORLD)
            o3d.io.write_triangle_mesh(mesh_path, mesh)
            print(f"  Saved: {mesh_path} ({len(mesh.vertices):,} vertices, "
                  f"{len(mesh.triangles):,} triangles)")
        except Exception as e:
            print(f"  Mesh generation failed: {e}")
            print(f"  (smoothed point cloud still saved)")
    else:
        print("  No planes to smooth -- skipping")

    # ═══════════════════════════════════════════════════════════════
    #  Step 3: Obstacle Clustering
    # ═══════════════════════════════════════════════════════════════
    print(f"\n  Step 3: Obstacle Clustering (DBSCAN)")

    obstacles = detect_obstacles(
        points, colors,
        point_plane_ids=point_plane_ids,
        eps=args.cluster_eps,
        min_cluster_points=max(30, len(points) // 200),
    )

    # ── Semantic enrichment: label obstacle clusters with recognized objects ──
    sem_map_path = os.path.join(results_dir, "semantics", "object_map_3d.json")
    if os.path.isfile(sem_map_path) and obstacles:
        try:
            with open(sem_map_path, "r") as f:
                sem_objects = json.load(f)
            if sem_objects:
                sem_positions = np.array([o["position_3d"] for o in sem_objects])
                matched = 0
                for obs in obstacles:
                    obs_center = np.array(obs["center"])
                    dists = np.linalg.norm(sem_positions - obs_center, axis=1)
                    best_idx = int(np.argmin(dists))
                    best_dist = float(dists[best_idx])
                    # Match if semantic object is within 1.0 m of obstacle centroid
                    if best_dist < 1.0:
                        sem_obj = sem_objects[best_idx]
                        obs["semantic_label"] = sem_obj["label"]
                        obs["semantic_confidence"] = sem_obj.get("confidence", 0)
                        obs["risk_level"] = sem_obj.get("risk_level", 0)
                        obs["object_type"] = sem_obj.get("object_type", "unknown")
                        obs["movable"] = sem_obj.get("movable", True)
                        obs["label"] = f"{sem_obj['label']}-{obs['label']}"
                        matched += 1
                print(f"  Semantic enrichment: {matched}/{len(obstacles)} obstacles matched to recognized objects")
        except Exception as e:
            print(f"  Semantic enrichment skipped (error: {e})")

    if obstacles:
        print(f"  Found {len(obstacles)} obstacle clusters:")
        for o in obstacles[:5]:
            ext = o["extent"]
            sem_tag = f" [{o.get('semantic_label', '')}]" if o.get("semantic_label") else ""
            print(f"    {o['label']:25s} -- {o['n_points']:6,} pts, "
                  f"size {ext[0]:.2f}x{ext[1]:.2f}x{ext[2]:.2f}m{sem_tag}")
        if len(obstacles) > 5:
            print(f"    ... and {len(obstacles) - 5} more")
    else:
        print("  No obstacle clusters detected")

    obstacles_path = os.path.join(prox_dir, "obstacles.json")
    with open(obstacles_path, "w") as f:
        json.dump(obstacles, f, indent=2)

    # ═══════════════════════════════════════════════════════════════
    #  Step 4: Continuous Distance Computation
    # ═══════════════════════════════════════════════════════════════
    print(f"\n  Step 4: Continuous distances (geometry-based, all {len(poses)} frames)")

    geo_distances, nearest_surface = compute_continuous_distances(poses, planes, obstacles)

    np.save(os.path.join(prox_dir, "nearest_surface.npy"), nearest_surface)

    # ═══════════════════════════════════════════════════════════════
    #  Step 5: Directional Clearance (ray-plane intersection)
    # ═══════════════════════════════════════════════════════════════
    print(f"\n  Step 5: Directional clearance (ray-plane intersection)")
    directional = compute_directional_clearance(poses, planes, cam)
    for name, dists in directional.items():
        valid = ~np.isnan(dists)
        if valid.sum() > 0:
            med = np.nanmedian(dists)
            mn = np.nanmin(dists)
            print(f"    {name:10s}: median={med:.2f}m, min={mn:.2f}m")

    # ═══════════════════════════════════════════════════════════════
    #  Step 6: Depth-Based Clearance
    # ═══════════════════════════════════════════════════════════════
    print(f"\n  Step 6: Depth-based clearance")
    depth_dists = depth_based_distances(results_dir, poses, cam)

    if depth_dists:
        for name, dists in depth_dists.items():
            valid = ~np.isnan(dists)
            if valid.sum() > 0:
                med = np.nanmedian(dists)
                mn = np.nanmin(dists)
                print(f"    {name:15s}: median={med:.2f}m, min={mn:.2f}m "
                      f"({valid.sum()} frames)")
    else:
        print("  No depth maps available")

    # ═══════════════════════════════════════════════════════════════
    #  Step 7: Merge + Interpolate All Distances
    # ═══════════════════════════════════════════════════════════════
    print(f"\n  Step 7: Merging and interpolating distances")

    all_distances = {}
    all_distances.update(geo_distances)
    all_distances.update(directional)
    all_distances.update(depth_dists)

    # Interpolate NaN gaps for depth/directional measurements
    interp_keys = [k for k in all_distances
                   if k.startswith("depth_") or k in directional]
    if interp_keys:
        interp_dists = interpolate_distances(
            {k: all_distances[k] for k in interp_keys}, max_gap=15
        )
        all_distances.update(interp_dists)
        n_interp = sum(1 for k in interp_keys if not np.isnan(all_distances[k]).all())
        print(f"  Interpolated {n_interp} distance channels")

    # ═══════════════════════════════════════════════════════════════
    #  Step 8: Save All Distance Data
    # ═══════════════════════════════════════════════════════════════
    print(f"\n  Step 8: Saving results")

    all_labels = sorted(all_distances.keys())
    label_path = os.path.join(prox_dir, "distance_labels.json")
    with open(label_path, "w") as f:
        json.dump(all_labels, f, indent=2)

    if all_distances:
        dist_array = np.column_stack([all_distances[label] for label in all_labels])
        np.save(os.path.join(prox_dir, "distances.npy"), dist_array)

    dist_summary = {
        "labels": all_labels,
        "num_frames": len(poses),
        "planes_detected": len(planes),
        "obstacles_detected": len(obstacles),
        "points_on_planes": n_on_planes,
        "points_unassigned": n_unassigned,
        "using_dense_cloud": using_dense,
        "statistics": {},
    }

    for label in all_labels:
        dists = all_distances[label]
        valid = dists[~np.isnan(dists)] if np.any(np.isnan(dists)) else dists
        if len(valid) > 0:
            dist_summary["statistics"][label] = {
                "min": round(float(np.min(valid)), 3),
                "max": round(float(np.max(valid)), 3),
                "mean": round(float(np.mean(valid)), 3),
                "median": round(float(np.median(valid)), 3),
                "std": round(float(np.std(valid)), 3),
                "coverage": round(float(len(valid)) / len(poses), 3),
            }

    dist_json_path = os.path.join(prox_dir, "distances.json")
    with open(dist_json_path, "w") as f:
        json.dump(dist_summary, f, indent=2)
    print(f"  Saved: {dist_json_path}")

    # ═══════════════════════════════════════════════════════════════
    #  Step 9: Visualization
    # ═══════════════════════════════════════════════════════════════
    if all_distances:
        print(f"\n  Step 9: Plotting distances over time")
        plot_path = os.path.join(prox_dir, "proximity_plot.png")
        plot_distances(all_distances, timestamps, plot_path, planes, obstacles)

    total_time = time.time() - t_start

    # Summary
    print(f"\n  Done in {total_time:.1f}s")
    print(f"\n  Output: {prox_dir}/")
    print(f"    planes.json           -- detected structural planes")
    print(f"    obstacles.json        -- detected obstacle clusters")
    print(f"    smoothed_cloud.ply    -- point cloud with planes flattened")
    print(f"    distances.npy         -- per-frame distance matrix ({len(poses)} x {len(all_labels)})")
    print(f"    distance_labels.json  -- column labels for distances.npy")
    print(f"    distances.json        -- statistics + metadata")
    print(f"    nearest_surface.npy   -- min distance to any plane per frame")
    print(f"    proximity_plot.png    -- distance over time visualization")

    # Summary table
    if all_distances:
        print(f"\n  {'Surface':<20s} {'Min':>8s} {'Median':>8s} {'Max':>8s} {'Cov%':>8s}")
        print(f"  {'='*20} {'='*8} {'='*8} {'='*8} {'='*8}")

        for plane in planes:
            label = plane["label"]
            if label in all_distances:
                d = all_distances[label]
                valid = d[~np.isnan(d)] if np.any(np.isnan(d)) else d
                if len(valid) > 0:
                    cov = 100 * len(valid) / len(poses)
                    print(f"  {label:<20s} {valid.min():>7.2f}m {np.median(valid):>7.2f}m "
                          f"{valid.max():>7.2f}m {cov:>7.1f}%")

        if not np.isnan(nearest_surface).all():
            v = nearest_surface[~np.isnan(nearest_surface)]
            cov = 100 * len(v) / len(poses)
            print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
            print(f"  {'NEAREST SURFACE':<20s} {v.min():>7.2f}m {np.median(v):>7.2f}m "
                  f"{v.max():>7.2f}m {cov:>7.1f}%")

        if "depth_nearest" in all_distances:
            d = all_distances["depth_nearest"]
            valid = d[~np.isnan(d)]
            if len(valid) > 0:
                cov = 100 * len(valid) / len(poses)
                print(f"  {'DEPTH NEAREST':<20s} {valid.min():>7.2f}m {np.median(valid):>7.2f}m "
                      f"{valid.max():>7.2f}m {cov:>7.1f}%")


def main():
    parser = argparse.ArgumentParser(
        description="Proximity Analysis -- Plane Detection, Smoothing, Continuous Distance",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results", type=str, required=True,
                        help="Path to SLAM results directory")
    parser.add_argument("--max-planes", type=int, default=8,
                        help="Maximum number of planes to detect (default: 8)")
    parser.add_argument("--plane-threshold", type=float, default=0.03,
                        help="RANSAC distance threshold for plane fitting (default: 0.03m)")
    parser.add_argument("--cluster-eps", type=float, default=0.15,
                        help="DBSCAN epsilon for obstacle clustering (default: 0.15m)")
    parser.add_argument("--sparse-only", action="store_true",
                        help="Use only sparse map points (skip dense point cloud)")

    args = parser.parse_args()
    args.results = resolve_results_dir(args.results)

    if not os.path.isdir(args.results):
        print(f"ERROR: Results directory not found: {args.results}")
        sys.exit(1)

    run_proximity_analysis(args)


if __name__ == "__main__":
    main()
