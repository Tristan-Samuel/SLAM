#!/usr/bin/env python3
"""
Science Fair Graphs — Publication-Ready Visualizations
=======================================================
Generates a full suite of graphs for a science fair results board from
SLAM pipeline outputs and ground-truth evaluation data.

Produces the following figures:

  1. MAE & Mean % Error — bar chart of overall accuracy metrics
  2. Per-Surface Accuracy — GT vs measured with error annotations
  3. Distance vs Error — scatter showing error grows with distance
  4. Std Dev of Error — bar chart of measurement uncertainty
  5. Plane Distance MAE — per-plane accuracy from proximity analysis
  6. Frame-to-Frame Depth Variance — temporal consistency over N frames
  7. Pipeline Statistics Dashboard — keyframes, map points, % localized
  8. Tracking State Timeline — SLAM state across all frames
  9. Keypoints per Frame — feature tracking over time
 10. Depth Alignment Quality — scale & confidence over keyframes

Usage:
  python science_fair_graphs.py --results results/v36 \\
      --ground-truth 6ft5in 3ft2in 3ft8in 5ft1in \\
      --labels "far wall" "fridge" "right wall" "left wall"
"""

import os
import sys
import json
import re
import glob
import argparse
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch

# ── Consistent style ─────────────────────────────────────────────
COLORS = {
    "blue":   "#2196F3",
    "orange": "#FF9800",
    "green":  "#4CAF50",
    "red":    "#f44336",
    "purple": "#9C27B0",
    "teal":   "#009688",
    "amber":  "#FFC107",
    "grey":   "#607D8B",
    "pink":   "#E91E63",
    "indigo": "#3F51B5",
}
FONT_TITLE = 16
FONT_LABEL = 13
FONT_TICK = 11
FONT_ANNOT = 10
DPI = 200


# ═══════════════════════════════════════════════════════════════════
#  Utilities
# ═══════════════════════════════════════════════════════════════════

def resolve_results_dir(path):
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


def parse_distance(s):
    s = s.strip().lower().replace('"', 'in').replace("'", 'ft')
    m = re.match(r'^([\d.]+)\s*m$', s)
    if m: return float(m.group(1))
    m = re.match(r'^([\d.]+)\s*ft\s*([\d.]+)\s*in?$', s)
    if m: return (float(m.group(1)) * 12 + float(m.group(2))) * 0.0254
    m = re.match(r'^([\d.]+)\s*ft$', s)
    if m: return float(m.group(1)) * 0.3048
    m = re.match(r'^([\d.]+)\s*in$', s)
    if m: return float(m.group(1)) * 0.0254
    m = re.match(r'^([\d.]+)\s*cm$', s)
    if m: return float(m.group(1)) * 0.01
    try: return float(s)
    except ValueError:
        raise ValueError(f"Cannot parse distance: '{s}'")


def ft_in(meters):
    total_in = meters / 0.0254
    ft = int(total_in // 12)
    inch = total_in % 12
    return f"{ft}'{inch:.1f}\""


def save_fig(fig, path, tight=True):
    if tight:
        fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white",
                    edgecolor="none")
    else:
        fig.savefig(path, dpi=DPI, facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  ✅ {os.path.basename(path)}")


# ═══════════════════════════════════════════════════════════════════
#  Data Loading
# ═══════════════════════════════════════════════════════════════════

def load_all_data(results_dir, gt_distances=None, labels=None):
    """Load every data source we might need."""
    data = {"results_dir": results_dir}

    # Summary
    sp = os.path.join(results_dir, "summary.json")
    if os.path.isfile(sp):
        with open(sp) as f:
            data["summary"] = json.load(f)

    # Evaluation data (pre-computed)
    ep = os.path.join(results_dir, "evaluation", "evaluation_data.json")
    if os.path.isfile(ep):
        with open(ep) as f:
            data["eval"] = json.load(f)

    # Tracking data
    tp = os.path.join(results_dir, "tracking_data.npz")
    if os.path.isfile(tp):
        t = np.load(tp, allow_pickle=True)
        data["tracking"] = {
            "video_idxs": t["video_idxs"],
            "states": t["states"],
            "num_kps": t["num_kps"],
        }

    # Poses
    pp = os.path.join(results_dir, "poses.npy")
    if os.path.isfile(pp):
        data["poses"] = np.load(pp)

    # Depth alignment stats
    ap = os.path.join(results_dir, "depth", "alignment_stats.json")
    if os.path.isfile(ap):
        with open(ap) as f:
            data["alignment_stats"] = json.load(f)

    # Depth manifest
    mp = os.path.join(results_dir, "depth", "manifest.json")
    if os.path.isfile(mp):
        with open(mp) as f:
            data["depth_manifest"] = json.load(f)

    # Planes
    plp = os.path.join(results_dir, "proximity", "planes.json")
    if os.path.isfile(plp):
        with open(plp) as f:
            data["planes"] = json.load(f)

    # Depth maps themselves (for frame-to-frame variance)
    depth_dir = os.path.join(results_dir, "depth")
    depth_files = sorted(glob.glob(os.path.join(depth_dir, "depth_*.npy")))
    # Exclude depth_poses.npy
    depth_files = [f for f in depth_files if "poses" not in os.path.basename(f)]
    data["depth_files"] = depth_files

    # Ground truth
    data["gt_distances"] = gt_distances or []
    data["labels"] = labels or []

    return data


# ═══════════════════════════════════════════════════════════════════
#  Graph 1: MAE & Mean % Error Overview
# ═══════════════════════════════════════════════════════════════════

def graph_mae_overview(data, out_dir):
    """Big headline numbers: MAE (m), Mean % Error, RMSE, Std Dev."""
    ev = data.get("eval", {})
    acc = ev.get("accuracy_summary", {})
    raw = acc.get("raw", {})
    corr = acc.get("scale_corrected", {})
    if not raw or not corr:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: bar chart comparing raw vs corrected for MAE, RMSE, StdDev
    metrics = ["MAE", "RMSE", "Std Dev"]
    raw_vals = [raw["mae_m"], raw["rmse_m"], raw["std_error_m"]]
    corr_vals = [corr["mae_m"], corr["rmse_m"], corr["std_error_m"]]

    x = np.arange(len(metrics))
    w = 0.35
    bars1 = axes[0].bar(x - w/2, raw_vals, w, label="Raw (no scale ref.)",
                         color=COLORS["orange"], edgecolor="white", alpha=0.85)
    bars2 = axes[0].bar(x + w/2, corr_vals, w,
                         label=f"Scale-Corrected (×{corr['optimal_scale']:.2f})",
                         color=COLORS["green"], edgecolor="white")

    axes[0].set_ylabel("Meters", fontsize=FONT_LABEL, fontweight="bold")
    axes[0].set_title("Distance Error Metrics", fontsize=FONT_TITLE, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics, fontsize=FONT_TICK)
    axes[0].legend(fontsize=FONT_ANNOT)
    axes[0].grid(axis="y", alpha=0.3)

    for bar in bars1:
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.015,
                     f"{bar.get_height():.3f}m", ha="center", va="bottom",
                     fontsize=FONT_ANNOT, fontweight="bold")
    for bar in bars2:
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.015,
                     f"{bar.get_height():.3f}m", ha="center", va="bottom",
                     fontsize=FONT_ANNOT, fontweight="bold")

    # Right: % error comparison
    pct_metrics = ["Mean %\nError", "Best\nSurface", "Worst\nSurface"]
    raw_pcts = [raw["mean_pct_error"], raw["mean_pct_error"], raw["mean_pct_error"]]
    corr_pcts = [corr["mean_pct_error"], corr["best_pct_error"], corr["worst_pct_error"]]

    colors_bar = [COLORS["blue"], COLORS["green"], COLORS["red"]]
    bars3 = axes[1].bar(pct_metrics, corr_pcts, color=colors_bar, edgecolor="white",
                         width=0.6)

    axes[1].set_ylabel("% Error", fontsize=FONT_LABEL, fontweight="bold")
    axes[1].set_title("Scale-Corrected Percentage Error", fontsize=FONT_TITLE,
                       fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)

    for bar, val in zip(bars3, corr_pcts):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     f"{val:.1f}%", ha="center", va="bottom",
                     fontsize=FONT_LABEL, fontweight="bold")

    # Add R² annotation
    r_sq = acc.get("r_squared")
    if r_sq is not None:
        axes[1].text(0.98, 0.95, f"R² = {r_sq:.3f}",
                     transform=axes[1].transAxes, ha="right", va="top",
                     fontsize=14, fontweight="bold", color=COLORS["purple"],
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                               edgecolor=COLORS["purple"], alpha=0.9))

    plt.tight_layout()
    save_fig(fig, os.path.join(out_dir, "01_mae_overview.png"))


# ═══════════════════════════════════════════════════════════════════
#  Graph 2: Per-Surface Accuracy (GT vs Measured)
# ═══════════════════════════════════════════════════════════════════

def graph_per_surface_accuracy(data, out_dir):
    ev = data.get("eval", {})
    matches = ev.get("scale_corrected_matches", [])
    if not matches:
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    labels = [m["label"] for m in matches]
    gt = [m["ground_truth_m"] for m in matches]
    meas = [m["measured_m"] for m in matches]
    pct = [m["pct_error"] for m in matches]

    x = np.arange(len(labels))
    w = 0.35

    bars1 = ax.bar(x - w/2, gt, w, label="Ground Truth (hand measured)",
                    color=COLORS["blue"], edgecolor="white")
    bars2 = ax.bar(x + w/2, meas, w, label="SLAM Estimate (scale-corrected)",
                    color=COLORS["green"], edgecolor="white")

    # Add % error annotations
    for i in range(len(labels)):
        mid_x = x[i]
        top = max(gt[i], meas[i])
        ax.annotate(f"{pct[i]:.1f}% err", xy=(mid_x, top + 0.04),
                    ha="center", fontsize=FONT_ANNOT, fontweight="bold",
                    color=COLORS["red"] if pct[i] > 20 else COLORS["green"])

    # Value labels
    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.01,
                f"{h:.2f}m", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.01,
                f"{h:.2f}m", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Surface", fontsize=FONT_LABEL, fontweight="bold")
    ax.set_ylabel("Distance (meters)", fontsize=FONT_LABEL, fontweight="bold")
    ax.set_title("Per-Surface Distance Accuracy", fontsize=FONT_TITLE, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=FONT_TICK)
    ax.legend(fontsize=FONT_ANNOT, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    save_fig(fig, os.path.join(out_dir, "02_per_surface_accuracy.png"))


# ═══════════════════════════════════════════════════════════════════
#  Graph 3: Distance vs Error (scatter + trend)
# ═══════════════════════════════════════════════════════════════════

def graph_distance_vs_error(data, out_dir):
    """Show that error increases with distance — key science fair finding."""
    ev = data.get("eval", {})
    corr = ev.get("scale_corrected_matches", [])
    raw = ev.get("raw_matches", [])
    if not corr:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- Left: Absolute error vs GT distance ---
    gt = np.array([m["ground_truth_m"] for m in corr])
    abs_err = np.array([m["abs_error_m"] for m in corr])
    labels = [m["label"] for m in corr]

    axes[0].scatter(gt, abs_err, s=150, c=COLORS["blue"], edgecolors="white",
                    linewidth=1.5, zorder=5)

    # Trend line
    if len(gt) >= 2:
        z = np.polyfit(gt, abs_err, 1)
        x_fit = np.linspace(gt.min() * 0.8, gt.max() * 1.1, 50)
        axes[0].plot(x_fit, np.polyval(z, x_fit), "--", color=COLORS["red"],
                     linewidth=2, alpha=0.7, label=f"Trend (slope={z[0]:.2f})")

    for i, lbl in enumerate(labels):
        axes[0].annotate(lbl, (gt[i], abs_err[i]), textcoords="offset points",
                         xytext=(8, 8), fontsize=FONT_ANNOT)

    axes[0].set_xlabel("Ground Truth Distance (m)", fontsize=FONT_LABEL, fontweight="bold")
    axes[0].set_ylabel("Absolute Error (m)", fontsize=FONT_LABEL, fontweight="bold")
    axes[0].set_title("Error Increases with Distance", fontsize=FONT_TITLE, fontweight="bold")
    axes[0].legend(fontsize=FONT_ANNOT)
    axes[0].grid(alpha=0.3)

    # Divide into "near" and "far" groups
    if len(gt) >= 4:
        median_dist = np.median(gt)
        near_mask = gt <= median_dist
        far_mask = gt > median_dist
        near_mae = abs_err[near_mask].mean() if near_mask.any() else 0
        far_mae = abs_err[far_mask].mean() if far_mask.any() else 0

        # Add shaded regions
        axes[0].axvspan(gt.min() * 0.9, median_dist, alpha=0.08, color=COLORS["green"])
        axes[0].axvspan(median_dist, gt.max() * 1.05, alpha=0.08, color=COLORS["red"])
        axes[0].text(gt[near_mask].mean(), axes[0].get_ylim()[1] * 0.9,
                     f"Near: avg {near_mae:.3f}m err", ha="center",
                     fontsize=FONT_ANNOT, color=COLORS["green"], fontweight="bold")
        axes[0].text(gt[far_mask].mean(), axes[0].get_ylim()[1] * 0.9,
                     f"Far: avg {far_mae:.3f}m err", ha="center",
                     fontsize=FONT_ANNOT, color=COLORS["red"], fontweight="bold")

    # --- Right: % error vs distance ---
    pct_err = np.array([m["pct_error"] for m in corr])
    bar_colors = [COLORS["green"] if p < 15 else COLORS["orange"] if p < 30
                  else COLORS["red"] for p in pct_err]
    sorted_idx = np.argsort(gt)

    axes[1].bar(range(len(labels)), pct_err[sorted_idx], color=[bar_colors[i] for i in sorted_idx],
                edgecolor="white", width=0.6)
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_xticklabels([labels[i] for i in sorted_idx], fontsize=FONT_TICK)
    axes[1].set_xlabel("Surface (sorted by distance)", fontsize=FONT_LABEL, fontweight="bold")
    axes[1].set_ylabel("% Error", fontsize=FONT_LABEL, fontweight="bold")
    axes[1].set_title("% Error by Surface (nearest → farthest)", fontsize=FONT_TITLE,
                       fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)

    for i, idx in enumerate(sorted_idx):
        axes[1].text(i, pct_err[idx] + 0.5, f"{pct_err[idx]:.1f}%",
                     ha="center", fontsize=FONT_ANNOT, fontweight="bold")

    # Add distance annotation below each bar
    for i, idx in enumerate(sorted_idx):
        axes[1].text(i, -2.5, f"({gt[idx]:.2f}m)", ha="center",
                     fontsize=8, color=COLORS["grey"])

    plt.tight_layout()
    save_fig(fig, os.path.join(out_dir, "03_distance_vs_error.png"))


# ═══════════════════════════════════════════════════════════════════
#  Graph 4: Standard Deviation of Measurements
# ═══════════════════════════════════════════════════════════════════

def graph_std_deviation(data, out_dir):
    """Bar chart showing measurement std dev per direction from depth maps."""
    ev = data.get("eval", {})
    ps = ev.get("pipeline_stats", {}).get("depth", {})

    # Get per-direction std from raw matches
    raw_matches = ev.get("raw_matches", [])
    if not raw_matches:
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    labels = [m["label"] for m in raw_matches]
    stds = [m["measurement_std"] for m in raw_matches]
    n_samples = [m["n_samples"] for m in raw_matches]

    x = np.arange(len(labels))
    bars = ax.bar(x, stds, color=COLORS["indigo"], edgecolor="white", width=0.6)

    for bar, val, ns in zip(bars, stds, n_samples):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{val:.4f}m\n(n={ns})", ha="center", va="bottom",
                fontsize=FONT_ANNOT, fontweight="bold")

    ax.set_xlabel("Surface", fontsize=FONT_LABEL, fontweight="bold")
    ax.set_ylabel("Std Dev of Depth Measurement (m)", fontsize=FONT_LABEL, fontweight="bold")
    ax.set_title("Measurement Variability Across Depth Frames",
                  fontsize=FONT_TITLE, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=FONT_TICK)
    ax.grid(axis="y", alpha=0.3)

    # Overall std annotation
    overall_std = ps.get("scale_std", np.mean(stds))
    ax.axhline(y=np.mean(stds), color=COLORS["red"], linestyle="--", linewidth=2,
               label=f"Mean Std Dev: {np.mean(stds):.4f}m")
    ax.legend(fontsize=FONT_ANNOT)

    save_fig(fig, os.path.join(out_dir, "04_std_deviation.png"))


# ═══════════════════════════════════════════════════════════════════
#  Graph 5: Plane Distance Accuracy
# ═══════════════════════════════════════════════════════════════════

def graph_plane_distances(data, out_dir):
    """Show distances from camera to each detected plane."""
    planes = data.get("planes", [])
    poses = data.get("poses")
    if not planes or poses is None:
        return

    mean_cam = poses[:, :3, 3].mean(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Compute camera-to-plane distances
    plane_labels = []
    plane_dists = []
    plane_sizes = []
    plane_colors_list = []
    for p in planes:
        n = np.array(p["normal"])
        d_val = p["d"]
        dist = abs(np.dot(n, mean_cam) - d_val) / np.linalg.norm(n)
        plane_labels.append(p["label"])
        plane_dists.append(dist)
        plane_sizes.append(p.get("n_points", 100))
        if "wall" in p["label"].lower():
            plane_colors_list.append(COLORS["blue"])
        elif "floor" in p["label"].lower():
            plane_colors_list.append(COLORS["green"])
        else:
            plane_colors_list.append(COLORS["orange"])

    # Left: bar chart of plane distances
    sorted_idx = np.argsort(plane_dists)
    ax = axes[0]
    y = np.arange(len(plane_labels))
    bars = ax.barh(y, [plane_dists[i] for i in sorted_idx],
                    color=[plane_colors_list[i] for i in sorted_idx],
                    edgecolor="white", height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([plane_labels[i] for i in sorted_idx], fontsize=FONT_TICK)
    ax.set_xlabel("Distance from Camera (m)", fontsize=FONT_LABEL, fontweight="bold")
    ax.set_title("Camera-to-Plane Distances", fontsize=FONT_TITLE, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    for bar, idx in zip(bars, sorted_idx):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f"{plane_dists[idx]:.3f}m ({plane_sizes[idx]} pts)",
                va="center", fontsize=FONT_ANNOT)

    # Right: plane areas
    ax2 = axes[1]
    areas = [planes[i].get("area_m2", 0) for i in sorted_idx]
    bars2 = ax2.barh(y, areas, color=[plane_colors_list[i] for i in sorted_idx],
                      edgecolor="white", height=0.6, alpha=0.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels([plane_labels[i] for i in sorted_idx], fontsize=FONT_TICK)
    ax2.set_xlabel("Detected Area (m²)", fontsize=FONT_LABEL, fontweight="bold")
    ax2.set_title("Detected Plane Areas", fontsize=FONT_TITLE, fontweight="bold")
    ax2.grid(axis="x", alpha=0.3)

    for bar, area in zip(bars2, areas):
        ax2.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                 f"{area:.2f}m²", va="center", fontsize=FONT_ANNOT)

    plt.tight_layout()
    save_fig(fig, os.path.join(out_dir, "05_plane_distances.png"))


# ═══════════════════════════════════════════════════════════════════
#  Graph 6: Frame-to-Frame Depth Variance (Temporal Consistency)
# ═══════════════════════════════════════════════════════════════════

def graph_frame_to_frame_variance(data, out_dir):
    """
    Load consecutive depth maps and compute how much the center-of-frame
    depth changes from frame to frame in a static scene.
    """
    depth_files = data.get("depth_files", [])
    if len(depth_files) < 3:
        return

    print(f"  Loading {len(depth_files)} depth maps for variance analysis...")

    # Extract frame indices and load center depth values
    frame_indices = []
    center_depths = []
    patch_stds = []

    for f in depth_files:
        basename = os.path.basename(f)
        # Extract frame number
        m = re.match(r"depth_(\d+)\.npy", basename)
        if not m:
            continue
        frame_idx = int(m.group(1))
        d = np.load(f)
        h, w = d.shape
        # Center patch (20x20)
        cy, cx = h // 2, w // 2
        patch = d[cy-10:cy+10, cx-10:cx+10]
        valid = patch[patch > 0.05]
        if len(valid) < 10:
            continue

        frame_indices.append(frame_idx)
        center_depths.append(float(np.median(valid)))
        patch_stds.append(float(np.std(valid)))

    if len(center_depths) < 3:
        return

    center_depths = np.array(center_depths)
    frame_indices = np.array(frame_indices)
    patch_stds = np.array(patch_stds)

    # Frame-to-frame differences
    diffs = np.abs(np.diff(center_depths))
    mean_variance = float(diffs.mean())
    max_fluctuation = float(diffs.max())

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [2, 1]})

    # Top: center depth over keyframes
    ax1 = axes[0]
    ax1.plot(range(len(center_depths)), center_depths, "-o", color=COLORS["blue"],
             markersize=4, linewidth=1.5, label="Center depth (median)")
    ax1.fill_between(range(len(center_depths)),
                     center_depths - patch_stds,
                     center_depths + patch_stds,
                     alpha=0.15, color=COLORS["blue"], label="±1 std (patch)")
    ax1.set_ylabel("Depth (m, SLAM scale)", fontsize=FONT_LABEL, fontweight="bold")
    ax1.set_title(f"Depth Measurement Over {len(center_depths)} Consecutive Keyframes "
                  f"(Static Scene)", fontsize=FONT_TITLE, fontweight="bold")
    ax1.legend(fontsize=FONT_ANNOT)
    ax1.grid(alpha=0.3)

    # Annotate key stats
    ax1.text(0.02, 0.95,
             f"Mean depth: {center_depths.mean():.4f}m\n"
             f"Depth range: {center_depths.min():.4f}–{center_depths.max():.4f}m",
             transform=ax1.transAxes, va="top", fontsize=FONT_ANNOT,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                       edgecolor=COLORS["amber"]))

    # Bottom: frame-to-frame change
    ax2 = axes[1]
    ax2.bar(range(len(diffs)), diffs, color=COLORS["teal"], edgecolor="white",
            width=1.0, alpha=0.8)
    ax2.axhline(y=mean_variance, color=COLORS["red"], linestyle="--", linewidth=2,
                label=f"Mean variance: {mean_variance:.4f}m")
    ax2.axhline(y=max_fluctuation, color=COLORS["purple"], linestyle=":",
                linewidth=1.5, alpha=0.7,
                label=f"Max fluctuation: {max_fluctuation:.4f}m")
    ax2.set_xlabel("Keyframe Pair Index", fontsize=FONT_LABEL, fontweight="bold")
    ax2.set_ylabel("Frame-to-Frame\nDepth Change (m)", fontsize=FONT_LABEL,
                    fontweight="bold")
    ax2.set_title("Temporal Consistency: Frame-to-Frame Depth Variance",
                  fontsize=FONT_TITLE-2, fontweight="bold")
    ax2.legend(fontsize=FONT_ANNOT)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_fig(fig, os.path.join(out_dir, "06_frame_to_frame_variance.png"))


# ═══════════════════════════════════════════════════════════════════
#  Graph 7: Pipeline Statistics Dashboard
# ═══════════════════════════════════════════════════════════════════

def graph_pipeline_dashboard(data, out_dir):
    """Big-number dashboard of pipeline stats."""
    s = data.get("summary", {})
    ev = data.get("eval", {})
    ps = ev.get("pipeline_stats", {})
    slam = ps.get("slam", {})
    tracking = ps.get("tracking", {})
    depth = ps.get("depth", {})

    if not slam:
        return

    fig = plt.figure(figsize=(16, 9))
    gs = GridSpec(3, 4, figure=fig, hspace=0.4, wspace=0.4)

    def make_stat_box(ax, value, label, color=COLORS["blue"], fmt=None):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        if fmt:
            val_str = fmt.format(value)
        elif isinstance(value, float):
            val_str = f"{value:.1f}"
        elif isinstance(value, int):
            val_str = f"{value:,}"
        else:
            val_str = str(value)
        ax.text(0.5, 0.6, val_str, ha="center", va="center",
                fontsize=28, fontweight="bold", color=color)
        ax.text(0.5, 0.2, label, ha="center", va="center",
                fontsize=12, color=COLORS["grey"], fontweight="bold")
        # Box border
        rect = FancyBboxPatch((0.05, 0.05), 0.9, 0.9, boxstyle="round,pad=0.05",
                               facecolor="white", edgecolor=color, linewidth=2)
        ax.add_patch(rect)

    stats_grid = [
        (slam.get("total_frames", 0), "Total Frames", COLORS["blue"]),
        (slam.get("pct_localized", 0), "% Localized", COLORS["green"], "{:.1f}%"),
        (slam.get("num_keyframes", 0), "SLAM Keyframes", COLORS["indigo"]),
        (slam.get("num_map_points", 0), "3D Map Points", COLORS["purple"]),
        (tracking.get("mean_keypoints_per_frame", 0), "Avg Keypoints/Frame", COLORS["teal"], "{:.0f}"),
        (slam.get("processing_fps", 0), "Processing FPS", COLORS["orange"], "{:.1f}"),
        (depth.get("num_depth_maps", 0), "Depth Maps", COLORS["blue"]),
        (depth.get("mean_alignment_confidence", 0), "Depth Confidence", COLORS["green"], "{:.1%}"),
        (slam.get("relocalization_events", 0), "Relocalization Events", COLORS["amber"]),
        (ps.get("proximity", {}).get("num_planes_detected", 0), "Planes Detected", COLORS["indigo"]),
        (slam.get("processing_time_sec", 0), "Processing Time", COLORS["grey"], "{:.0f}s"),
        (slam.get("frames_lost", 0), "Frames Lost", COLORS["red"]),
    ]

    for i, item in enumerate(stats_grid):
        row, col = divmod(i, 4)
        ax = fig.add_subplot(gs[row, col])
        if len(item) == 4:
            make_stat_box(ax, item[0], item[1], item[2], fmt=item[3])
        else:
            make_stat_box(ax, item[0], item[1], item[2])

    fig.suptitle("SLAM Pipeline Performance Dashboard", fontsize=20,
                 fontweight="bold", y=0.98)

    save_fig(fig, os.path.join(out_dir, "07_pipeline_dashboard.png"), tight=False)


# ═══════════════════════════════════════════════════════════════════
#  Graph 8: Tracking State Timeline
# ═══════════════════════════════════════════════════════════════════

def graph_tracking_timeline(data, out_dir):
    """Color-coded timeline of SLAM tracking states across all frames."""
    t = data.get("tracking")
    if t is None:
        return

    states = t["states"]
    vidx = t["video_idxs"]

    state_map = {"OK": 3, "RELOCALIZE": 2, "LOST": 1, "NOT_INITIALIZED": 0}
    state_colors = {
        "OK": COLORS["green"],
        "RELOCALIZE": COLORS["orange"],
        "LOST": COLORS["red"],
        "NOT_INITIALIZED": COLORS["grey"],
    }
    state_nums = np.array([state_map.get(s, 0) for s in states])

    fig, axes = plt.subplots(2, 1, figsize=(16, 6), gridspec_kw={"height_ratios": [1, 2]})

    # Top: state timeline (scatter strip)
    ax1 = axes[0]
    for state_name, state_val in state_map.items():
        mask = state_nums == state_val
        if mask.any():
            count = mask.sum()
            ax1.scatter(vidx[mask], np.ones(mask.sum()) * state_val,
                        c=state_colors[state_name], s=2, alpha=0.7,
                        label=f"{state_name} ({count})")
    ax1.set_yticks(list(state_map.values()))
    ax1.set_yticklabels(list(state_map.keys()), fontsize=FONT_TICK)
    ax1.set_xlabel("Frame Index", fontsize=FONT_LABEL, fontweight="bold")
    ax1.set_title("SLAM Tracking State Over Time", fontsize=FONT_TITLE, fontweight="bold")
    ax1.legend(fontsize=FONT_ANNOT, loc="upper right", ncol=4, markerscale=5)
    ax1.grid(axis="x", alpha=0.2)

    # Bottom: keypoints per frame
    ax2 = axes[1]
    num_kps = t["num_kps"]
    ok_mask = states == "OK"

    ax2.fill_between(vidx, 0, num_kps, alpha=0.3, color=COLORS["blue"])
    ax2.plot(vidx, num_kps, linewidth=0.5, color=COLORS["blue"])

    # Mark non-OK frames
    for state_name in ["LOST", "RELOCALIZE"]:
        mask = states == state_name
        if mask.any():
            ax2.scatter(vidx[mask], num_kps[mask], c=state_colors[state_name],
                        s=20, zorder=5, label=state_name)

    ax2.set_xlabel("Frame Index", fontsize=FONT_LABEL, fontweight="bold")
    ax2.set_ylabel("Keypoints Tracked", fontsize=FONT_LABEL, fontweight="bold")
    ax2.set_title("Feature Keypoints Per Frame", fontsize=FONT_TITLE-2, fontweight="bold")
    ax2.legend(fontsize=FONT_ANNOT)
    ax2.grid(alpha=0.3)

    mean_kps = num_kps[ok_mask].mean() if ok_mask.any() else 0
    ax2.axhline(y=mean_kps, color=COLORS["purple"], linestyle="--", linewidth=1.5,
                alpha=0.7)
    ax2.text(vidx.max() * 0.02, mean_kps + 50,
             f"Mean: {mean_kps:.0f}", fontsize=FONT_ANNOT, color=COLORS["purple"])

    plt.tight_layout()
    save_fig(fig, os.path.join(out_dir, "08_tracking_timeline.png"))


# ═══════════════════════════════════════════════════════════════════
#  Graph 9: Depth Alignment Quality Over Keyframes
# ═══════════════════════════════════════════════════════════════════

def graph_depth_alignment(data, out_dir):
    """Scale and confidence of depth-to-SLAM alignment over keyframes."""
    astats = data.get("alignment_stats", [])
    if not astats or len(astats) < 3:
        return

    scales = [a["scale"] for a in astats]
    confs = [a["confidence"] for a in astats]

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

    x = range(len(scales))

    # Top: alignment scale
    ax1 = axes[0]
    ax1.plot(x, scales, "-o", color=COLORS["blue"], markersize=4, linewidth=1.5)
    ax1.axhline(y=np.median(scales), color=COLORS["red"], linestyle="--", linewidth=2,
                label=f"Median scale: {np.median(scales):.3f}")
    ax1.set_ylabel("Alignment Scale", fontsize=FONT_LABEL, fontweight="bold")
    ax1.set_title("Depth-to-SLAM Scale Factor Per Keyframe", fontsize=FONT_TITLE,
                  fontweight="bold")
    ax1.legend(fontsize=FONT_ANNOT)
    ax1.grid(alpha=0.3)

    # Bottom: confidence
    ax2 = axes[1]
    bar_colors = [COLORS["green"] if c > 0.8 else COLORS["orange"] if c > 0.5
                  else COLORS["red"] for c in confs]
    ax2.bar(x, confs, color=bar_colors, edgecolor="white", width=1.0)
    ax2.axhline(y=np.mean(confs), color=COLORS["purple"], linestyle="--", linewidth=2,
                label=f"Mean confidence: {np.mean(confs):.3f}")
    ax2.set_xlabel("Keyframe Index", fontsize=FONT_LABEL, fontweight="bold")
    ax2.set_ylabel("Alignment Confidence", fontsize=FONT_LABEL, fontweight="bold")
    ax2.set_title("Depth Alignment Confidence Per Keyframe", fontsize=FONT_TITLE-2,
                  fontweight="bold")
    ax2.set_ylim(0, 1.05)
    ax2.legend(fontsize=FONT_ANNOT)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_fig(fig, os.path.join(out_dir, "09_depth_alignment.png"))


# ═══════════════════════════════════════════════════════════════════
#  Graph 10: R² Scatter (GT vs Measured with perfect line)
# ═══════════════════════════════════════════════════════════════════

def graph_r_squared_scatter(data, out_dir):
    ev = data.get("eval", {})
    corr = ev.get("scale_corrected_matches", [])
    raw = ev.get("raw_matches", [])
    if not corr:
        return

    fig, ax = plt.subplots(figsize=(8, 8))

    gt = np.array([m["ground_truth_m"] for m in corr])
    meas_corr = np.array([m["measured_m"] for m in corr])
    meas_raw = np.array([m["measured_raw_m"] for m in corr])
    labels = [m["label"] for m in corr]

    # Perfect line
    lim = max(gt.max(), meas_corr.max()) * 1.15
    ax.plot([0, lim], [0, lim], "k--", alpha=0.4, linewidth=2, label="Perfect accuracy")

    # Scatter: raw
    ax.scatter(gt, meas_raw, s=120, color=COLORS["orange"], alpha=0.6,
               edgecolors="white", linewidth=1, label="Raw (unscaled)", zorder=3)

    # Scatter: corrected
    ax.scatter(gt, meas_corr, s=150, color=COLORS["green"],
               edgecolors="white", linewidth=1.5, label="Scale-corrected", zorder=4)

    # Regression line
    if len(gt) >= 2:
        slope, intercept = np.polyfit(gt, meas_corr, 1)
        x_fit = np.linspace(0, lim, 100)
        ax.plot(x_fit, slope * x_fit + intercept, color=COLORS["green"],
                linestyle="-", linewidth=2, alpha=0.5)

    # Label corrected points
    for i, lbl in enumerate(labels):
        ax.annotate(lbl, (gt[i], meas_corr[i]), textcoords="offset points",
                    xytext=(10, 10), fontsize=FONT_ANNOT, fontweight="bold")

    r_sq = ev.get("accuracy_summary", {}).get("r_squared", 0)
    ax.set_xlabel("Ground Truth Distance (m)", fontsize=FONT_LABEL, fontweight="bold")
    ax.set_ylabel("SLAM Estimated Distance (m)", fontsize=FONT_LABEL, fontweight="bold")
    ax.set_title(f"Distance Estimation Accuracy\nR² = {r_sq:.3f}",
                 fontsize=FONT_TITLE, fontweight="bold")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.legend(fontsize=FONT_ANNOT, loc="upper left")
    ax.grid(alpha=0.3)

    save_fig(fig, os.path.join(out_dir, "10_r_squared_scatter.png"))


# ═══════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Generate science fair graphs")
    parser.add_argument("--results", type=str, required=True)
    parser.add_argument("--ground-truth", nargs="+", type=str, default=None)
    parser.add_argument("--labels", nargs="+", type=str, default=None)
    args = parser.parse_args()

    results_dir = resolve_results_dir(args.results)
    out_dir = os.path.join(results_dir, "evaluation", "graphs")
    os.makedirs(out_dir, exist_ok=True)

    gt = [parse_distance(d) for d in args.ground_truth] if args.ground_truth else []

    print()
    print("=" * 60)
    print("SCIENCE FAIR GRAPHS")
    print("=" * 60)
    print(f"  Results: {results_dir}")
    print(f"  Output:  {out_dir}/")
    print()

    print("  Loading data...")
    data = load_all_data(results_dir, gt, args.labels)

    print("  Generating graphs...")
    print()

    graph_mae_overview(data, out_dir)
    graph_per_surface_accuracy(data, out_dir)
    graph_distance_vs_error(data, out_dir)
    graph_std_deviation(data, out_dir)
    graph_plane_distances(data, out_dir)
    graph_frame_to_frame_variance(data, out_dir)
    graph_pipeline_dashboard(data, out_dir)
    graph_tracking_timeline(data, out_dir)
    graph_depth_alignment(data, out_dir)
    graph_r_squared_scatter(data, out_dir)

    print()
    print(f"  All graphs saved to: {out_dir}/")
    print(f"  Total: {len(glob.glob(os.path.join(out_dir, '*.png')))} PNG files")
    print()


if __name__ == "__main__":
    main()
