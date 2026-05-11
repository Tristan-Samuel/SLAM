#!/usr/bin/env python3
"""
Navigation Metrics — Semantic-Aware Autonomous Navigation Analysis
====================================================================
Fuses all available pipeline data to produce per-frame navigation metrics
that an autonomous system could use for path planning and obstacle avoidance.

Combines:
  - Semantic object map (from semantic_segmentation.py)
  - Proximity distances to planes/obstacles (from proximity_analysis.py)
  - Depth maps (from depth_estimation.py)
  - Camera poses + trajectory (from SLAM)

Produces:
  - Per-frame traversability score (0–1, higher = safer to move forward)
  - Per-frame risk assessment (what objects/surfaces are nearby)
  - Object-aware clearance (distance to nearest semantic object in each direction)
  - Spatial risk map (which areas of the scene are high-risk)
  - Navigation summary with zone-by-zone safety ratings
  - Visualization: navigation timeline + annotated overhead map

Outputs (in navigation/ subdirectory):
  - navigation/nav_metrics.npy              — Nx7 array of per-frame metrics
  - navigation/nav_metrics.json             — human-readable metrics + stats
  - navigation/nav_timeline.png             — traversability + risk over time
  - navigation/nav_overhead_map.png         — top-down risk-annotated map
  - navigation/zone_safety.json             — spatial zone ratings
  - navigation/frame_details.json           — detailed per-frame breakdown

Usage:
  python navigation_metrics.py --results results/v28
  python navigation_metrics.py --results results          # auto-detects latest
"""

import os
import sys
import json
import argparse
import time
import numpy as np
import cv2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.collections import LineCollection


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
#  Constants
# ═══════════════════════════════════════════════════════════════════

# Object risk weights (how much each nearby object type affects navigation)
RISK_WEIGHTS = {
    "person":       5.0,   # highest risk — dynamic, unpredictable
    "dog":          4.0,
    "cat":          3.0,
    "bicycle":      3.5,
    "car":          5.0,
    "motorcycle":   4.5,
    "chair":        1.5,   # furniture — static but blocks path
    "couch":        1.5,
    "dining table": 2.0,   # large, at torso height
    "bed":          1.0,   # low risk, usually avoidable
    "potted plant": 1.0,
    "tv":           0.5,
    "refrigerator": 1.5,
    "toilet":       1.0,
    "sink":         0.5,
    "oven":         1.0,
    "microwave":    0.5,
    "bottle":       0.5,
    "cup":          0.3,
    "book":         0.1,
    "laptop":       0.5,
    "suitcase":     2.0,   # tripping hazard
    "backpack":     1.5,   # floor obstacle
    "bench":        1.5,
    "scissors":     1.0,   # small hazard
}

# Minimum safe distances by surface type (meters)
SAFE_DISTANCES = {
    "wall":      0.3,
    "floor":     0.0,   # floor distance isn't a collision risk
    "ceiling":   0.0,   # ceiling distance isn't a collision risk
    "obstacle":  0.5,
    "furniture": 0.4,
    "person":    1.0,
    "vehicle":   1.5,
}


# ═══════════════════════════════════════════════════════════════════
#  Data Loading
# ═══════════════════════════════════════════════════════════════════

def load_all_data(results_dir):
    """Load all available pipeline data from results directory."""
    data = {}

    # Core SLAM data
    data["poses"] = np.load(os.path.join(results_dir, "poses.npy"))
    data["map_points"] = np.load(os.path.join(results_dir, "map_points.npy"))

    with open(os.path.join(results_dir, "summary.json")) as f:
        data["summary"] = json.load(f)
    data["cam"] = data["summary"]["camera"]

    ts_path = os.path.join(results_dir, "timestamps.npy")
    if os.path.isfile(ts_path):
        data["timestamps"] = np.load(ts_path)
    else:
        data["timestamps"] = np.arange(len(data["poses"]), dtype=np.float64) / 30.0

    # Proximity data
    prox_dir = os.path.join(results_dir, "proximity")
    if os.path.isdir(prox_dir):
        planes_path = os.path.join(prox_dir, "planes.json")
        if os.path.isfile(planes_path):
            with open(planes_path) as f:
                data["planes"] = json.load(f)

        obstacles_path = os.path.join(prox_dir, "obstacles.json")
        if os.path.isfile(obstacles_path):
            with open(obstacles_path) as f:
                data["obstacles"] = json.load(f)

        nearest_path = os.path.join(prox_dir, "nearest_surface.npy")
        if os.path.isfile(nearest_path):
            data["nearest_surface"] = np.load(nearest_path)

        dist_path = os.path.join(prox_dir, "distances.npy")
        labels_path = os.path.join(prox_dir, "distance_labels.json")
        if os.path.isfile(dist_path) and os.path.isfile(labels_path):
            data["distances"] = np.load(dist_path)
            with open(labels_path) as f:
                data["distance_labels"] = json.load(f)

    # Semantic data
    sem_dir = os.path.join(results_dir, "semantics")
    if os.path.isdir(sem_dir):
        obj_map_path = os.path.join(sem_dir, "object_map_3d.json")
        if os.path.isfile(obj_map_path):
            with open(obj_map_path) as f:
                data["object_map"] = json.load(f)

        inv_path = os.path.join(sem_dir, "object_inventory.json")
        if os.path.isfile(inv_path):
            with open(inv_path) as f:
                data["object_inventory"] = json.load(f)

        det_path = os.path.join(sem_dir, "detections.json")
        if os.path.isfile(det_path):
            with open(det_path) as f:
                data["detections"] = json.load(f)

        summary_path = os.path.join(sem_dir, "semantic_summary.json")
        if os.path.isfile(summary_path):
            with open(summary_path) as f:
                data["semantic_summary"] = json.load(f)

    # Depth data
    depth_dir = os.path.join(results_dir, "depth")
    if os.path.isdir(depth_dir):
        manifest_path = os.path.join(depth_dir, "manifest.json")
        if os.path.isfile(manifest_path):
            with open(manifest_path) as f:
                data["depth_manifest"] = json.load(f)
            data["depth_dir"] = depth_dir

    return data


# ═══════════════════════════════════════════════════════════════════
#  Per-Frame Metric Computation
# ═══════════════════════════════════════════════════════════════════

def compute_wall_proximity_score(frame_idx, data):
    """
    Score from 0 (too close to walls) to 1 (comfortable distance).
    Uses proximity data if available.
    """
    if "distances" not in data or "distance_labels" not in data:
        return 0.5  # unknown

    labels = data["distance_labels"]
    dists = data["distances"]

    if frame_idx >= len(dists):
        return 0.5

    wall_score = 1.0
    for i, label in enumerate(labels):
        if "wall" in label.lower():
            d = dists[frame_idx, i]
            if np.isnan(d):
                continue
            # Score: 1.0 if d >= 0.6m, 0.0 if d <= 0.15m
            s = np.clip((d - 0.15) / (0.6 - 0.15), 0.0, 1.0)
            wall_score = min(wall_score, s)

    return float(wall_score)


def compute_obstacle_proximity_score(frame_idx, data):
    """
    Score from 0 (too close to obstacles) to 1 (all clear).
    Uses proximity obstacle distances.
    """
    if "distances" not in data or "distance_labels" not in data:
        return 0.5

    labels = data["distance_labels"]
    dists = data["distances"]

    if frame_idx >= len(dists):
        return 0.5

    obs_score = 1.0
    for i, label in enumerate(labels):
        if "obstacle" in label.lower():
            d = dists[frame_idx, i]
            if np.isnan(d):
                continue
            s = np.clip((d - 0.2) / (0.8 - 0.2), 0.0, 1.0)
            obs_score = min(obs_score, s)

    return float(obs_score)


def compute_semantic_risk_score(frame_idx, cam_pos, data):
    """
    Risk score from 0 (no risky objects nearby) to 1 (high risk).
    Based on distance to semantically-identified objects weighted by danger.
    """
    if "object_map" not in data:
        return 0.0

    risk = 0.0
    for obj in data["object_map"]:
        pos = np.array(obj["position_3d"])
        dist = np.linalg.norm(cam_pos - pos)

        weight = RISK_WEIGHTS.get(obj["label"], 0.5)
        conf = obj.get("confidence", 0.5)

        # Risk contribution: weight * confidence / distance^2
        # Clamped to [0, 1] per object, then summed
        if dist > 0.1:
            contribution = weight * conf / (dist * dist)
        else:
            contribution = weight * conf * 10  # very close
        risk += min(contribution, 1.0)

    # Normalize: cap at 1.0
    return min(float(risk), 1.0)


def compute_depth_clearance_score(frame_idx, data):
    """
    Forward clearance score from depth maps.
    Score: 1.0 if forward depth > 2m, 0.0 if < 0.3m.
    """
    if "distances" not in data or "distance_labels" not in data:
        return 0.5

    labels = data["distance_labels"]
    dists = data["distances"]

    if frame_idx >= len(dists):
        return 0.5

    # Look for depth_forward or forward channels
    for target in ("depth_forward", "forward"):
        if target in labels:
            idx = labels.index(target)
            d = dists[frame_idx, idx]
            if not np.isnan(d):
                return float(np.clip((d - 0.3) / (2.0 - 0.3), 0.0, 1.0))

    return 0.5


def compute_motion_smoothness(frame_idx, data, window=5):
    """
    Motion smoothness score: how consistent the camera motion is.
    Jerky motion = harder to navigate, likely lost/confused.
    Score: 1.0 = smooth, 0.0 = very jerky.
    """
    poses = data["poses"]
    n = len(poses)

    if frame_idx < 2 or frame_idx >= n:
        return 0.5

    start = max(0, frame_idx - window)
    end = min(n, frame_idx + 1)

    positions = poses[start:end, :3, 3]
    if len(positions) < 3:
        return 0.5

    # Compute velocity vectors
    velocities = np.diff(positions, axis=0)
    speeds = np.linalg.norm(velocities, axis=1)

    if speeds.max() < 1e-8:
        return 1.0  # stationary = smooth

    # Compute acceleration
    accelerations = np.diff(velocities, axis=0)
    accel_magnitudes = np.linalg.norm(accelerations, axis=1)

    # Smoothness = inverse of acceleration magnitude (normalized)
    mean_accel = accel_magnitudes.mean()
    mean_speed = speeds.mean()

    if mean_speed < 1e-8:
        return 1.0

    # Jerk ratio: accel / speed — lower is smoother
    jerk_ratio = mean_accel / mean_speed
    # Map to [0, 1]: jerk_ratio > 2.0 → very jerky
    smoothness = np.clip(1.0 - jerk_ratio / 2.0, 0.0, 1.0)

    return float(smoothness)


def compute_object_directional_clearance(cam_pos, cam_forward, data):
    """
    Compute clearance to nearest semantic object in the forward direction.
    Returns (distance_to_nearest, label_of_nearest) or (inf, None).
    """
    if "object_map" not in data:
        return float("inf"), None

    min_dist = float("inf")
    nearest_label = None

    for obj in data["object_map"]:
        pos = np.array(obj["position_3d"])
        to_obj = pos - cam_pos
        # Project onto forward direction
        forward_dist = np.dot(to_obj, cam_forward)

        if forward_dist < 0.1:  # behind camera
            continue

        # Lateral distance
        lateral = to_obj - forward_dist * cam_forward
        lateral_dist = np.linalg.norm(lateral)

        # Only consider objects roughly in front (within 45° cone)
        if lateral_dist > forward_dist:
            continue

        dist = np.linalg.norm(to_obj)
        if dist < min_dist:
            min_dist = dist
            nearest_label = obj["label"]

    return float(min_dist), nearest_label


def compute_traversability(wall_score, obs_score, sem_risk, depth_score,
                            smoothness):
    """
    Compute overall traversability score from component scores.
    Returns float in [0, 1] where 1 = perfectly safe to traverse.

    Weights:
      - Wall proximity:   25% (structural safety)
      - Obstacle distance: 25% (obstacle avoidance)
      - Semantic risk:     20% (object-aware)
      - Depth clearance:   20% (forward path clear)
      - Motion smoothness: 10% (navigation quality)
    """
    traversability = (
        0.25 * wall_score +
        0.25 * obs_score +
        0.20 * (1.0 - sem_risk) +
        0.20 * depth_score +
        0.10 * smoothness
    )
    return float(np.clip(traversability, 0.0, 1.0))


# ═══════════════════════════════════════════════════════════════════
#  Zone Safety Analysis
# ═══════════════════════════════════════════════════════════════════

def compute_zone_safety(data, n_zones_x=4, n_zones_z=4):
    """
    Divide the traversed space into a grid and rate each zone's safety.
    Uses camera trajectory + nearby object positions.
    """
    poses = data["poses"]
    cam_positions = poses[:, :3, 3]

    # Compute bounding box of trajectory
    traj_min = cam_positions.min(axis=0)
    traj_max = cam_positions.max(axis=0)
    margin = 0.5
    traj_min -= margin
    traj_max += margin

    # Use X-Z plane (top-down) for zone grid
    x_edges = np.linspace(traj_min[0], traj_max[0], n_zones_x + 1)
    z_edges = np.linspace(traj_min[2], traj_max[2], n_zones_z + 1)

    zones = []
    for ix in range(n_zones_x):
        for iz in range(n_zones_z):
            zone = {
                "zone_id": f"zone_{ix}_{iz}",
                "x_range": [float(x_edges[ix]), float(x_edges[ix + 1])],
                "z_range": [float(z_edges[iz]), float(z_edges[iz + 1])],
                "center_x": float((x_edges[ix] + x_edges[ix + 1]) / 2),
                "center_z": float((z_edges[iz] + z_edges[iz + 1]) / 2),
                "frames_in_zone": 0,
                "objects_in_zone": [],
                "safety_score": 1.0,
                "risk_factors": [],
            }

            # Count frames in this zone
            in_zone = (
                (cam_positions[:, 0] >= x_edges[ix]) &
                (cam_positions[:, 0] < x_edges[ix + 1]) &
                (cam_positions[:, 2] >= z_edges[iz]) &
                (cam_positions[:, 2] < z_edges[iz + 1])
            )
            zone["frames_in_zone"] = int(in_zone.sum())

            # Find objects in this zone
            if "object_map" in data:
                for obj in data["object_map"]:
                    pos = obj["position_3d"]
                    if (x_edges[ix] <= pos[0] < x_edges[ix + 1] and
                            z_edges[iz] <= pos[2] < z_edges[iz + 1]):
                        zone["objects_in_zone"].append({
                            "label": obj["label"],
                            "risk_level": obj.get("risk_level", 0),
                        })

            # Compute zone safety
            safety = 1.0
            for obj in zone["objects_in_zone"]:
                weight = RISK_WEIGHTS.get(obj["label"], 0.5)
                penalty = weight * 0.1  # each object reduces safety
                safety -= penalty
                if weight >= 3.0:
                    zone["risk_factors"].append(f"dynamic: {obj['label']}")
                elif weight >= 1.5:
                    zone["risk_factors"].append(f"obstacle: {obj['label']}")

            zone["safety_score"] = round(max(0.0, min(1.0, safety)), 3)
            zones.append(zone)

    return zones, x_edges, z_edges


# ═══════════════════════════════════════════════════════════════════
#  Visualization
# ═══════════════════════════════════════════════════════════════════

def plot_navigation_timeline(metrics, timestamps, output_path):
    """Plot per-frame navigation metrics over time."""
    n = len(metrics)
    t = timestamps[:n] if len(timestamps) >= n else np.arange(n)

    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

    # 1. Overall traversability
    ax = axes[0]
    traversability = metrics[:, 0]
    colors = plt.cm.RdYlGn(traversability)
    for i in range(n - 1):
        ax.plot(t[i:i + 2], traversability[i:i + 2],
                color=colors[i], linewidth=2)
    ax.fill_between(t, 0, traversability, alpha=0.15, color="green")
    ax.axhline(y=0.7, color="green", linestyle="--", alpha=0.4, label="Safe threshold")
    ax.axhline(y=0.3, color="red", linestyle="--", alpha=0.4, label="Danger threshold")
    ax.set_ylabel("Traversability")
    ax.set_title("Navigation Metrics Over Time", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # 2. Component scores
    ax = axes[1]
    labels_comp = ["Wall Clearance", "Obstacle Clearance", "Depth Forward", "Smoothness"]
    cols_comp = [1, 2, 4, 5]
    for label, col in zip(labels_comp, cols_comp):
        valid = ~np.isnan(metrics[:, col])
        if valid.sum() > 0:
            ax.plot(t[valid], metrics[valid, col], linewidth=1.0, alpha=0.8, label=label)
    ax.set_ylabel("Score (0–1)")
    ax.set_title("Component Scores")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)

    # 3. Semantic risk
    ax = axes[2]
    sem_risk = metrics[:, 3]
    ax.fill_between(t, 0, sem_risk, alpha=0.4, color="red", label="Semantic Risk")
    ax.plot(t, sem_risk, color="darkred", linewidth=1.0)
    ax.set_ylabel("Risk Level")
    ax.set_title("Semantic Object Risk (higher = more dangerous objects nearby)")
    ax.set_ylim(0, max(1.0, sem_risk.max() * 1.1))
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # 4. Forward clearance to nearest object
    ax = axes[3]
    fwd_clear = metrics[:, 6]
    valid = fwd_clear < 50  # filter out inf
    if valid.sum() > 0:
        ax.plot(t[valid], fwd_clear[valid], color="#2196F3", linewidth=1.0,
                alpha=0.8, label="Forward Object Clearance")
        ax.axhline(y=1.0, color="orange", linestyle="--", alpha=0.5,
                    label="1m warning")
        ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.5,
                    label="0.5m danger")
    ax.set_ylabel("Distance (m)")
    ax.set_xlabel("Time (s)" if timestamps is not None else "Frame")
    ax.set_title("Forward Clearance to Nearest Semantic Object")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    if valid.sum() > 0:
        ax.set_ylim(0, min(10.0, fwd_clear[valid].max() * 1.2))

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


def plot_overhead_map(data, zones, x_edges, z_edges, output_path):
    """Plot top-down annotated navigation map with trajectory + objects + zones."""
    poses = data["poses"]
    cam_positions = poses[:, :3, 3]

    fig, ax = plt.subplots(1, 1, figsize=(10, 10))

    # Draw zone grid with safety coloring
    for zone in zones:
        x_lo, x_hi = zone["x_range"]
        z_lo, z_hi = zone["z_range"]
        safety = zone["safety_score"]
        color = plt.cm.RdYlGn(safety)
        rect = plt.Rectangle((x_lo, z_lo), x_hi - x_lo, z_hi - z_lo,
                              facecolor=color, alpha=0.3, edgecolor="gray",
                              linewidth=0.5)
        ax.add_patch(rect)

        # Label high-risk zones
        if safety < 0.5:
            ax.text((x_lo + x_hi) / 2, (z_lo + z_hi) / 2, "⚠️",
                    ha="center", va="center", fontsize=14)

    # Draw trajectory
    ax.plot(cam_positions[:, 0], cam_positions[:, 2],
            color="#2196F3", linewidth=1.5, alpha=0.7, label="Camera Path", zorder=3)
    ax.scatter(cam_positions[0, 0], cam_positions[0, 2],
               color="#4CAF50", s=80, zorder=5, edgecolors="white",
               linewidth=2, label="Start")
    ax.scatter(cam_positions[-1, 0], cam_positions[-1, 2],
               color="#F44336", s=80, zorder=5, edgecolors="white",
               linewidth=2, label="End")

    # Draw sparse map points
    if "map_points" in data:
        pts = data["map_points"]
        if len(pts) > 500:
            idx = np.random.choice(len(pts), 500, replace=False)
            pts = pts[idx]
        ax.scatter(pts[:, 0], pts[:, 2], c="gray", s=1, alpha=0.3, zorder=1)

    # Draw semantic objects
    if "object_map" in data:
        for obj in data["object_map"]:
            pos = obj["position_3d"]
            risk = obj.get("risk_level", 0)
            label = obj["label"]

            if risk >= 3:
                color, size = "red", 120
            elif risk >= 2:
                color, size = "orange", 80
            elif risk >= 1:
                color, size = "gold", 60
            else:
                color, size = "lightblue", 40

            ax.scatter(pos[0], pos[2], c=color, s=size, zorder=4,
                       edgecolors="black", linewidth=0.5, alpha=0.8)
            ax.annotate(label, (pos[0], pos[2]),
                        textcoords="offset points", xytext=(5, 5),
                        fontsize=6, alpha=0.7)

    ax.set_xlabel("X (meters)", fontsize=12)
    ax.set_ylabel("Z (meters)", fontsize=12)
    ax.set_title("Navigation Overhead Map — Semantic Risk Zones", fontsize=14,
                 fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


# ═══════════════════════════════════════════════════════════════════
#  Main Pipeline
# ═══════════════════════════════════════════════════════════════════

def run_navigation_metrics(args):
    results_dir = os.path.abspath(args.results)
    print("=" * 60)
    print("NAVIGATION METRICS — Semantic-Aware Autonomous Nav Analysis")
    print("=" * 60)
    print(f"  Results dir: {results_dir}")

    # ── Load all data ────────────────────────────────────────────
    print(f"\n  Loading pipeline data...")
    data = load_all_data(results_dir)

    n_frames = len(data["poses"])
    print(f"  Frames: {n_frames}")
    print(f"  Proximity data: {'✓' if 'planes' in data else '✗'}")
    print(f"  Semantic data:  {'✓' if 'object_map' in data else '✗'}")
    print(f"  Depth data:     {'✓' if 'depth_manifest' in data else '✗'}")

    has_semantics = "object_map" in data
    has_proximity = "distances" in data
    n_objects = len(data.get("object_map", []))

    if has_semantics:
        print(f"  Semantic objects: {n_objects}")
    if has_proximity:
        print(f"  Proximity channels: {len(data.get('distance_labels', []))}")

    # ── Setup output ─────────────────────────────────────────────
    nav_dir = os.path.join(results_dir, "navigation")
    os.makedirs(nav_dir, exist_ok=True)

    t_start = time.time()

    # ── Compute per-frame metrics ────────────────────────────────
    print(f"\n  Computing per-frame navigation metrics...")

    # Metrics array: N x 7
    # [0] traversability, [1] wall_score, [2] obstacle_score,
    # [3] semantic_risk, [4] depth_clearance, [5] smoothness,
    # [6] forward_object_clearance
    metrics = np.zeros((n_frames, 7), dtype=np.float64)
    frame_details = []

    for i in range(n_frames):
        cam_pos = data["poses"][i, :3, 3]
        cam_R = data["poses"][i, :3, :3]
        cam_forward = cam_R[:, 2]  # Z-axis in camera frame = forward

        wall_score = compute_wall_proximity_score(i, data)
        obs_score = compute_obstacle_proximity_score(i, data)
        sem_risk = compute_semantic_risk_score(i, cam_pos, data)
        depth_score = compute_depth_clearance_score(i, data)
        smoothness = compute_motion_smoothness(i, data)

        traversability = compute_traversability(
            wall_score, obs_score, sem_risk, depth_score, smoothness
        )

        fwd_clear, nearest_label = compute_object_directional_clearance(
            cam_pos, cam_forward, data
        )

        metrics[i] = [traversability, wall_score, obs_score,
                      sem_risk, depth_score, smoothness,
                      min(fwd_clear, 999.0)]

        # Detailed per-frame info (sample every 10 frames to keep size reasonable)
        if i % 10 == 0:
            detail = {
                "frame": i,
                "traversability": round(traversability, 3),
                "wall_clearance": round(wall_score, 3),
                "obstacle_clearance": round(obs_score, 3),
                "semantic_risk": round(sem_risk, 3),
                "depth_forward": round(depth_score, 3),
                "smoothness": round(smoothness, 3),
                "fwd_object_dist_m": round(fwd_clear, 2) if fwd_clear < 50 else None,
                "nearest_object": nearest_label,
            }
            frame_details.append(detail)

        if i % 100 == 0:
            print(f"    Frame {i:5d}/{n_frames} | "
                  f"Trav: {traversability:.2f} | "
                  f"Wall: {wall_score:.2f} | "
                  f"Risk: {sem_risk:.2f} | "
                  f"Fwd: {fwd_clear:.1f}m")

    # ── Zone safety analysis ─────────────────────────────────────
    print(f"\n  Computing zone safety ratings...")
    zones, x_edges, z_edges = compute_zone_safety(data)

    safe_zones = sum(1 for z in zones if z["safety_score"] >= 0.7)
    caution_zones = sum(1 for z in zones if 0.3 <= z["safety_score"] < 0.7)
    danger_zones = sum(1 for z in zones if z["safety_score"] < 0.3)
    print(f"    Safe zones: {safe_zones}, Caution: {caution_zones}, "
          f"Danger: {danger_zones}")

    # ── Compute aggregate statistics ─────────────────────────────
    trav = metrics[:, 0]
    overall_stats = {
        "traversability": {
            "mean": round(float(trav.mean()), 3),
            "median": round(float(np.median(trav)), 3),
            "min": round(float(trav.min()), 3),
            "max": round(float(trav.max()), 3),
            "std": round(float(trav.std()), 3),
            "pct_safe": round(float((trav >= 0.7).mean() * 100), 1),
            "pct_caution": round(float(((trav >= 0.3) & (trav < 0.7)).mean() * 100), 1),
            "pct_danger": round(float((trav < 0.3).mean() * 100), 1),
        },
        "semantic_risk": {
            "mean": round(float(metrics[:, 3].mean()), 3),
            "max": round(float(metrics[:, 3].max()), 3),
            "frames_with_risk": int((metrics[:, 3] > 0.1).sum()),
        },
        "forward_clearance": {
            "min_m": round(float(metrics[:, 6][metrics[:, 6] < 50].min()), 2)
            if (metrics[:, 6] < 50).any() else None,
            "median_m": round(float(np.median(metrics[:, 6][metrics[:, 6] < 50])), 2)
            if (metrics[:, 6] < 50).any() else None,
        },
        "motion_smoothness": {
            "mean": round(float(metrics[:, 5].mean()), 3),
            "min": round(float(metrics[:, 5].min()), 3),
        },
    }

    # Navigation rating (A–F letter grade)
    mean_trav = trav.mean()
    if mean_trav >= 0.85:
        nav_grade = "A"
    elif mean_trav >= 0.7:
        nav_grade = "B"
    elif mean_trav >= 0.55:
        nav_grade = "C"
    elif mean_trav >= 0.4:
        nav_grade = "D"
    else:
        nav_grade = "F"

    # ── Identify critical moments ────────────────────────────────
    critical_moments = []
    for i in range(n_frames):
        if metrics[i, 0] < 0.3:
            critical_moments.append({
                "frame": i,
                "traversability": round(float(metrics[i, 0]), 3),
                "reason": [],
            })
            if metrics[i, 1] < 0.3:
                critical_moments[-1]["reason"].append("wall_too_close")
            if metrics[i, 2] < 0.3:
                critical_moments[-1]["reason"].append("obstacle_too_close")
            if metrics[i, 3] > 0.5:
                critical_moments[-1]["reason"].append("high_semantic_risk")
            if metrics[i, 4] < 0.3:
                critical_moments[-1]["reason"].append("path_blocked")

    # Deduplicate consecutive critical frames into episodes
    episodes = []
    if critical_moments:
        ep_start = critical_moments[0]["frame"]
        ep_reasons = set()
        for cm in critical_moments:
            ep_reasons.update(cm["reason"])
        prev_frame = critical_moments[0]["frame"]

        for cm in critical_moments[1:]:
            if cm["frame"] - prev_frame <= 3:
                ep_reasons.update(cm["reason"])
            else:
                episodes.append({
                    "start_frame": ep_start,
                    "end_frame": prev_frame,
                    "duration_frames": prev_frame - ep_start + 1,
                    "reasons": sorted(ep_reasons),
                })
                ep_start = cm["frame"]
                ep_reasons = set(cm["reason"])
            prev_frame = cm["frame"]

        episodes.append({
            "start_frame": ep_start,
            "end_frame": prev_frame,
            "duration_frames": prev_frame - ep_start + 1,
            "reasons": sorted(ep_reasons),
        })

    # ── Save results ─────────────────────────────────────────────
    print(f"\n  Saving results...")

    np.save(os.path.join(nav_dir, "nav_metrics.npy"), metrics)

    nav_summary = {
        "num_frames": n_frames,
        "navigation_grade": nav_grade,
        "has_semantic_data": has_semantics,
        "has_proximity_data": has_proximity,
        "num_semantic_objects": n_objects,
        "statistics": overall_stats,
        "critical_episodes": episodes[:20],
        "num_critical_frames": len(critical_moments),
        "metric_columns": [
            "traversability", "wall_score", "obstacle_score",
            "semantic_risk", "depth_clearance", "smoothness",
            "forward_object_clearance_m",
        ],
    }
    with open(os.path.join(nav_dir, "nav_metrics.json"), "w") as f:
        json.dump(nav_summary, f, indent=2)

    with open(os.path.join(nav_dir, "frame_details.json"), "w") as f:
        json.dump(frame_details, f, indent=2)

    zone_data = {
        "zones": zones,
        "grid": {"n_x": len(x_edges) - 1, "n_z": len(z_edges) - 1},
    }
    with open(os.path.join(nav_dir, "zone_safety.json"), "w") as f:
        json.dump(zone_data, f, indent=2)

    # ── Visualizations ───────────────────────────────────────────
    print(f"\n  Generating visualizations...")

    plot_navigation_timeline(
        metrics, data["timestamps"],
        os.path.join(nav_dir, "nav_timeline.png"),
    )

    plot_overhead_map(
        data, zones, x_edges, z_edges,
        os.path.join(nav_dir, "nav_overhead_map.png"),
    )

    total_time = time.time() - t_start

    # ── Print summary ────────────────────────────────────────────
    print(f"\n  Done in {total_time:.1f}s")

    print(f"\n  ┌─────────────────────────────────────────────────────┐")
    print(f"  │  NAVIGATION REPORT — Grade: {nav_grade}                       │")
    print(f"  ├─────────────────────────────────────────────────────┤")
    stats = overall_stats["traversability"]
    print(f"  │  Traversability:  mean={stats['mean']:.2f}  "
          f"min={stats['min']:.2f}  max={stats['max']:.2f}    │")
    print(f"  │  Safe frames:     {stats['pct_safe']:>5.1f}%                          │")
    print(f"  │  Caution frames:  {stats['pct_caution']:>5.1f}%                          │")
    print(f"  │  Danger frames:   {stats['pct_danger']:>5.1f}%                          │")
    print(f"  │  Critical episodes: {len(episodes):3d}                            │")
    sr = overall_stats["semantic_risk"]
    print(f"  │  Semantic risk:   mean={sr['mean']:.2f}  "
          f"max={sr['max']:.2f}                │")
    fc = overall_stats["forward_clearance"]
    if fc["min_m"] is not None:
        print(f"  │  Fwd clearance:   min={fc['min_m']:.1f}m  "
              f"median={fc['median_m']:.1f}m             │")
    print(f"  │  Objects detected: {n_objects:3d}                            │")
    print(f"  │  Zone safety:     {safe_zones} safe, {caution_zones} caution, "
          f"{danger_zones} danger   │")
    print(f"  └─────────────────────────────────────────────────────┘")

    if episodes:
        print(f"\n  Critical Navigation Episodes:")
        for i, ep in enumerate(episodes[:5]):
            reasons = ", ".join(ep["reasons"])
            print(f"    {i + 1}. Frames {ep['start_frame']}–{ep['end_frame']} "
                  f"({ep['duration_frames']} frames): {reasons}")
        if len(episodes) > 5:
            print(f"    ... and {len(episodes) - 5} more")

    print(f"\n  Output: {nav_dir}/")
    print(f"    nav_metrics.npy        — per-frame metrics ({n_frames}×7)")
    print(f"    nav_metrics.json       — summary + statistics + grade")
    print(f"    nav_timeline.png       — traversability over time")
    print(f"    nav_overhead_map.png   — top-down risk map")
    print(f"    zone_safety.json       — spatial zone ratings")
    print(f"    frame_details.json     — per-frame breakdown (every 10 frames)")


def main():
    parser = argparse.ArgumentParser(
        description="Navigation Metrics — Semantic-Aware Autonomous Nav Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results", type=str, required=True,
                        help="Path to SLAM results directory")

    args = parser.parse_args()
    args.results = resolve_results_dir(args.results)

    if not os.path.isdir(args.results):
        print(f"ERROR: Results directory not found: {args.results}")
        sys.exit(1)

    run_navigation_metrics(args)


if __name__ == "__main__":
    main()
