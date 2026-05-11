#!/usr/bin/env python3
"""
Visualize SLAM Results
======================
Generates outputs from a completed SLAM run:

  1. trajectory_plot.png  — Top-down (XZ) plot of the estimated camera path
  2. tracked_video.mp4    — Original video with tracked feature points (green circles)

The tracked video reads pre-saved tracking data (no SLAM re-run needed).
The trajectory plot only needs the saved poses.npy.

Usage:
  python visualize.py --video data/video2.mp4 --results results/
  python visualize.py --video data/video2.mp4 --results results/ --trajectory-only
"""

import sys
import os
import glob
import argparse
import time
import json
import numpy as np
import cv2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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


# region Trajectory plot

def plot_trajectory(poses_np, output_path):
    """
    Plot the estimated camera trajectory as a top-down (XZ) path.
    Also shows a side view (XY) as a secondary subplot.
    Converts from CV convention (Y-down, Z-forward) to display (Y-up, Z-backward).
    """
    if len(poses_np) == 0:
        print("  ⚠️  No poses to plot.")
        return

    # Extract translation components from 4x4 camera-to-world transforms
    # Convert from CV (Y-down, Z-forward) to world (Y-up, Z-backward)
    tx = poses_np[:, 0, 3]
    ty = -poses_np[:, 1, 3]   # flip Y
    tz = -poses_np[:, 2, 3]   # flip Z

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Top-down view (X vs Z)
    ax1 = axes[0]
    ax1.plot(tx, tz, color="#2196F3", linewidth=1.5, alpha=0.8, label="Camera path")
    ax1.scatter(tx[0], tz[0], color="#4CAF50", s=100, zorder=5,
                edgecolors="white", linewidth=2, label="Start")
    ax1.scatter(tx[-1], tz[-1], color="#F44336", s=100, zorder=5,
                edgecolors="white", linewidth=2, label="End")
    # Draw direction arrows every N frames
    n_arrows = min(20, len(tx) // 5)
    if n_arrows > 0:
        step = max(1, len(tx) // n_arrows)
        for i in range(0, len(tx) - 1, step):
            dx = tx[min(i + step, len(tx) - 1)] - tx[i]
            dz = tz[min(i + step, len(tz) - 1)] - tz[i]
            if abs(dx) + abs(dz) > 1e-6:
                ax1.annotate("", xy=(tx[i] + dx * 0.5, tz[i] + dz * 0.5),
                             xytext=(tx[i], tz[i]),
                             arrowprops=dict(arrowstyle="->", color="#2196F3",
                                             alpha=0.4, lw=1.2))
    ax1.set_xlabel("X (meters)", fontsize=12)
    ax1.set_ylabel("Z (meters)", fontsize=12)
    ax1.set_title("Estimated Camera Path — Top Down (XZ)", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.set_aspect("equal")
    ax1.grid(True, alpha=0.3)

    # Side view (X vs Y)
    ax2 = axes[1]
    ax2.plot(tx, ty, color="#FF9800", linewidth=1.5, alpha=0.8, label="Camera path")
    ax2.scatter(tx[0], ty[0], color="#4CAF50", s=100, zorder=5,
                edgecolors="white", linewidth=2, label="Start")
    ax2.scatter(tx[-1], ty[-1], color="#F44336", s=100, zorder=5,
                edgecolors="white", linewidth=2, label="End")
    ax2.set_xlabel("X (meters)", fontsize=12)
    ax2.set_ylabel("Y (meters)", fontsize=12)
    ax2.set_title("Estimated Camera Path — Side View (XY)", fontsize=14, fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.set_aspect("equal")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Trajectory plot saved to: {output_path}")


# endregion
# region Sparse map with trajectory

def save_ply_with_trajectory(map_points, map_colors, poses_np, output_path):
    """
    Save a PLY combining the sparse map points and the camera trajectory.
    Trajectory is rendered as a dense trail of bright red points plus
    edge elements (lines) so it's clearly visible in any 3D viewer.
    """
    if len(poses_np) == 0:
        print("  ⚠️  No poses — skipping PLY with trajectory.")
        return

    # Extract camera positions from 4x4 transforms
    traj_positions = poses_np[:, :3, 3]  # (N, 3)

    # Densify the trajectory: interpolate extra points between consecutive poses
    # so the trajectory appears as a thick, continuous path in point-cloud viewers
    densified = [traj_positions[0]]
    for i in range(1, len(traj_positions)):
        seg_len = np.linalg.norm(traj_positions[i] - traj_positions[i - 1])
        # Add ~5 interpolated points per segment (more for longer segments)
        n_interp = max(2, int(seg_len / 0.005))
        n_interp = min(n_interp, 20)  # cap to avoid huge files
        for t in np.linspace(0, 1, n_interp, endpoint=False)[1:]:
            densified.append(traj_positions[i - 1] * (1 - t) + traj_positions[i] * t)
        densified.append(traj_positions[i])
    traj_dense = np.array(densified)

    # Combine map points + dense trajectory points
    n_map = len(map_points) if len(map_points) > 0 else 0
    all_positions = np.vstack([map_points, traj_dense]) if n_map > 0 else traj_dense
    traj_color = np.array([255, 30, 30], dtype=np.uint8)  # bright red
    traj_colors = np.tile(traj_color, (len(traj_dense), 1))
    all_colors = np.vstack([map_colors, traj_colors]) if n_map > 0 else traj_colors

    # Build edges connecting consecutive trajectory points (for viewers that support edges)
    n_traj = len(traj_dense)
    edges = [(n_map + i, n_map + i + 1) for i in range(n_traj - 1)]

    n_verts = len(all_positions)
    n_edges = len(edges)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n_verts}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        if n_edges > 0:
            f.write(f"element edge {n_edges}\n")
            f.write("property int vertex1\n")
            f.write("property int vertex2\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
        f.write("end_header\n")
        for pt, c in zip(all_positions, all_colors):
            # CV→World: X stays, Y flips, Z flips
            f.write(f"{pt[0]:.6f} {-pt[1]:.6f} {-pt[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
        for v1, v2 in edges:
            f.write(f"{v1} {v2} 255 30 30\n")
    print(f"  PLY with trajectory saved to: {output_path} "
          f"({n_verts} verts, {n_traj} trajectory pts, {n_edges} edges)")


def plot_sparse_map_3d(map_points, map_colors, poses_np, output_dir):
    """
    Render two side-by-side 3D views: sparse map WITHOUT trajectory, and WITH trajectory.
    Saves as a PNG image. Uses matplotlib 3D projection.
    """
    if len(map_points) == 0 and len(poses_np) == 0:
        print("  ⚠️  No data to plot.")
        return

    # Subsample map points if too many (for readable plots)
    max_map_pts = 8000
    if len(map_points) > max_map_pts:
        idx = np.random.default_rng(42).choice(len(map_points), max_map_pts, replace=False)
        pts_plot = map_points[idx]
        cols_plot = map_colors[idx]
    else:
        pts_plot = map_points
        cols_plot = map_colors

    # Normalize colors to [0, 1] for matplotlib
    cols_norm = cols_plot.astype(np.float32) / 255.0 if len(cols_plot) > 0 else None

    # Camera positions — convert from CV (Y-down, Z-forward) to world (Y-up, Z-backward)
    traj = poses_np[:, :3, 3].copy() if len(poses_np) > 0 else np.empty((0, 3))
    if len(traj) > 0:
        traj[:, 1] *= -1
        traj[:, 2] *= -1

    # Also convert map points for display
    if len(pts_plot) > 0:
        pts_plot = pts_plot.copy()
        pts_plot[:, 1] *= -1
        pts_plot[:, 2] *= -1

    # Compute shared axis limits
    all_pts = np.vstack([p for p in [pts_plot, traj] if len(p) > 0])
    center = np.median(all_pts, axis=0)
    spread = np.percentile(np.abs(all_pts - center), 95, axis=0).max() * 1.2
    lims = [(center[i] - spread, center[i] + spread) for i in range(3)]

    fig = plt.figure(figsize=(20, 9))

    for subplot_idx, (title, show_traj) in enumerate([
        ("Sparse Map — Points Only", False),
        ("Sparse Map — With Camera Trajectory", True),
    ], start=1):
        ax = fig.add_subplot(1, 2, subplot_idx, projection="3d")

        # Plot map points
        if len(pts_plot) > 0:
            ax.scatter(pts_plot[:, 0], pts_plot[:, 1], pts_plot[:, 2],
                       c=cols_norm, s=0.3, alpha=0.5, depthshade=True)

        # Plot trajectory
        if show_traj and len(traj) > 0:
            ax.plot(traj[:, 0], traj[:, 1], traj[:, 2],
                    color="#FF1E1E", linewidth=2, alpha=0.9, label="Camera path")
            ax.scatter(traj[0, 0], traj[0, 1], traj[0, 2],
                       color="#4CAF50", s=80, zorder=5, edgecolors="white",
                       linewidth=1.5, label="Start", depthshade=False)
            ax.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2],
                       color="#F44336", s=80, zorder=5, edgecolors="white",
                       linewidth=1.5, label="End", depthshade=False)
            ax.legend(fontsize=9, loc="upper left")

        ax.set_xlim(lims[0])
        ax.set_ylim(lims[1])
        ax.set_zlim(lims[2])
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.view_init(elev=-70, azim=-90)  # top-down-ish view

    plt.tight_layout()
    out_path = os.path.join(output_dir, "sparse_map_comparison.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  3D comparison saved to: {out_path}")


# endregion
# region Tracked video

def draw_tracked_features(img, keypoints, status_color=(0, 255, 0)):
    """Draw small circles at tracked keypoint locations on the image."""
    vis = img.copy()
    for kp in keypoints:
        x, y = int(round(kp[0])), int(round(kp[1]))
        # Outer ring
        cv2.circle(vis, (x, y), 4, status_color, 1, cv2.LINE_AA)
        # Inner dot
        cv2.circle(vis, (x, y), 1, status_color, -1, cv2.LINE_AA)
    return vis


def create_tracked_video(video_path, results_dir, output_path,
                         camera_settings, max_frames=None):
    """
    Create a video with tracked keypoints overlaid on the original video frames.
    Reads pre-saved tracking_data.npz from the SLAM run (no re-run needed).
    """
    tracking_data_path = os.path.join(results_dir, "tracking_data.npz")
    if not os.path.isfile(tracking_data_path):
        print(f"  ERROR: tracking_data.npz not found in {results_dir}")
        print("  Re-run main.py to generate tracking data (requires latest version).")
        return

    # Load tracking data
    data = np.load(tracking_data_path, allow_pickle=True)
    video_idxs = data["video_idxs"]     # frame indices that were fed to SLAM
    states = data["states"]              # tracking state per frame ("OK", "LOST", etc.)
    num_kps = data["num_kps"]            # number of keypoints per frame
    kps_array = data["kps"]              # object array of Nx2 keypoint arrays

    # Build lookup: video_idx → (state, keypoints)
    frame_data = {}
    for i in range(len(video_idxs)):
        frame_data[int(video_idxs[i])] = {
            "state": str(states[i]),
            "kps": kps_array[i] if kps_array[i] is not None else np.empty((0, 2)),
        }

    cam = camera_settings
    target_w = cam["width"]
    target_h = cam["height"]

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ERROR: Cannot open video: {video_path}")
        return

    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Setup writer — try avc1 first (macOS), fall back to mp4v
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    if os.path.exists(output_path):
        os.remove(output_path)  # Remove stale file to avoid codec issues
    for codec in ["avc1", "mp4v", "XVID"]:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(output_path, fourcc, vid_fps, (target_w, target_h))
        if writer.isOpened():
            break
        writer.release()

    if not writer.isOpened():
        print(f"  ERROR: Cannot create video writer for {output_path}")
        print("  Tried codecs: avc1, mp4v, XVID")
        cap.release()
        return

    print(f"  Generating tracked video: {target_w}x{target_h} @ {vid_fps:.1f} fps")
    print(f"  Tracking data: {len(frame_data)} frames with keypoints")

    t_start = time.time()
    frame_idx = 0
    n_written = 0

    # Stats
    state_colors = {
        "OK": (0, 255, 0),           # Green
        "LOST": (0, 0, 255),         # Red
        "RELOCALIZE": (0, 255, 255), # Yellow
    }

    total_kf = 0
    total_pts = 0
    if os.path.isfile(os.path.join(results_dir, "summary.json")):
        with open(os.path.join(results_dir, "summary.json"), "r") as f:
            summary = json.load(f)
        total_kf = summary.get("num_keyframes", 0)
        total_pts = summary.get("num_map_points", 0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize to match SLAM camera config (handles scaling + rotation metadata)
        if frame.shape[1] != target_w or frame.shape[0] != target_h:
            frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

        # Look up tracking data for this frame
        fd = frame_data.get(frame_idx, None)
        if fd is not None:
            state_name = fd["state"]
            keypoints = fd["kps"]
            color = state_colors.get(state_name, (128, 128, 128))
            n_kps = len(keypoints)
        else:
            # Frame was skipped (e.g., blurry)
            state_name = "SKIPPED"
            keypoints = np.empty((0, 2))
            color = (128, 128, 128)  # Gray
            n_kps = 0

        # Draw features
        vis = draw_tracked_features(frame, keypoints, status_color=color)

        # HUD overlay
        cv2.putText(vis, f"Frame {frame_idx}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis, f"State: {state_name}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(vis, f"Features: {n_kps}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis, f"KFs: {total_kf}  Pts: {total_pts}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        writer.write(vis)
        n_written += 1

        if frame_idx % 100 == 0:
            elapsed = time.time() - t_start
            fps_actual = n_written / elapsed if elapsed > 0 else 0
            print(f"    Frame {frame_idx:5d}/{total_frames} | {state_name:12s} | "
                  f"Features: {n_kps:4d} | {fps_actual:.1f} fps")

        frame_idx += 1
        if max_frames and frame_idx >= max_frames:
            break

    cap.release()
    writer.release()
    total_time = time.time() - t_start
    print(f"  Tracked video saved to: {output_path} "
          f"({n_written} frames in {total_time:.1f}s)")


# endregion
# region Main

def main():
    parser = argparse.ArgumentParser(
        description="Visualize SLAM results: trajectory plot + tracked feature video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python visualize.py --results results/
  python visualize.py --results results/ --trajectory-only
  python visualize.py --video data/video2.mp4 --results results/ --max-frames 200
        """,
    )
    parser.add_argument("--video", type=str, default=None,
                        help="Path to the original video file (auto: first video in data/)")
    parser.add_argument("--results", type=str, default="results",
                        help="Path to the results directory (default: results/)")
    parser.add_argument("--trajectory-only", action="store_true",
                        help="Only generate the trajectory plot (skip tracked video)")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Max frames to process for tracked video (useful for testing)")

    args = parser.parse_args()

    results_dir = resolve_results_dir(args.results)

    poses_path = os.path.join(results_dir, "poses.npy")
    summary_path = os.path.join(results_dir, "summary.json")

    if not os.path.isfile(poses_path):
        print(f"ERROR: poses.npy not found in {results_dir}")
        print("Run main.py first to generate SLAM results.")
        sys.exit(1)

    # Auto-discover video if not specified
    if args.video is None:
        # Try summary.json first
        if os.path.isfile(summary_path):
            with open(summary_path, "r") as f:
                s = json.load(f)
            vid = s.get("video")
            if vid and os.path.isfile(vid):
                args.video = vid
                print(f"Auto-detected video from summary: {args.video}")

    if args.video is None:
        # Fall back to data/ directory
        data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
        video_exts = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
        found = []
        if os.path.isdir(data_dir):
            for entry in os.listdir(data_dir):
                if os.path.splitext(entry)[1].lower() in video_exts:
                    found.append(os.path.join(data_dir, entry))
        if len(found) == 1:
            args.video = found[0]
            print(f"Auto-detected video: {args.video}")
        elif len(found) > 1:
            print(f"Multiple videos in data/. Specify one with --video:")
            for v in sorted(found):
                print(f"  {v}")
            sys.exit(1)

    if args.video and not os.path.isfile(args.video):
        print(f"ERROR: Video not found: {args.video}")
        sys.exit(1)

    # Load data
    poses_np = np.load(poses_path)
    print(f"Loaded {len(poses_np)} poses from {poses_path}")

    camera_settings = None
    if os.path.isfile(summary_path):
        with open(summary_path, "r") as f:
            summary = json.load(f)
        camera_settings = summary.get("camera", None)
        print(f"Video: {summary.get('video', '?')}")
        print(f"Frames tracked: {summary.get('num_frames_tracked', '?')}, "
              f"Keyframes: {summary.get('num_keyframes', '?')}, "
              f"Map points: {summary.get('num_map_points', '?')}")

    # 1. Trajectory plot
    print("\n" + "=" * 60)
    print("Generating trajectory plot")
    print("=" * 60)
    plot_path = os.path.join(results_dir, "trajectory_plot.png")
    plot_trajectory(poses_np, plot_path)

    # 2. Sparse map with/without trajectory
    print("\n" + "=" * 60)
    print("Generating sparse map + trajectory visualizations")
    print("=" * 60)

    map_points_path = os.path.join(results_dir, "map_points.npy")
    map_colors_path = os.path.join(results_dir, "map_colors.npy")
    if os.path.isfile(map_points_path) and os.path.isfile(map_colors_path):
        map_points = np.load(map_points_path)
        map_colors = np.load(map_colors_path)
        print(f"  Loaded {len(map_points)} map points")

        # PLY with trajectory embedded (viewable in MeshLab / CloudCompare)
        save_ply_with_trajectory(
            map_points, map_colors, poses_np,
            os.path.join(results_dir, "sparse_map_with_trajectory.ply"),
        )

        # Side-by-side 3D comparison image (without vs with trajectory)
        plot_sparse_map_3d(map_points, map_colors, poses_np, results_dir)
    else:
        print("  ⚠️  map_points.npy / map_colors.npy not found — skipping")

    # 3. Tracked video
    if not args.trajectory_only:
        if args.video is None:
            print("\n  ⚠️  No video found. Skipping tracked video.")
            print("  Use --video to specify the video, or place it in data/")
        else:
            print("\n" + "=" * 60)
            print("Generating tracked feature video")
            print("=" * 60)

            if camera_settings is None:
                print("  WARNING: No camera settings in summary.json, using auto-detect")
                cap = cv2.VideoCapture(args.video)
                ret, frame = cap.read()
                if ret and frame is not None:
                    h, w = frame.shape[:2]
                else:
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                camera_settings = {
                    "width": w, "height": h,
                    "fx": 500.0, "fy": 500.0,
                    "cx": w / 2, "cy": h / 2,
                }
                cap.release()

            tracked_path = os.path.join(results_dir, "tracked_video.mp4")
            create_tracked_video(
                video_path=args.video,
                results_dir=results_dir,
                output_path=tracked_path,
                camera_settings=camera_settings,
                max_frames=args.max_frames,
            )

    # Done
    print("\n" + "=" * 60)
    print("Visualization complete!")
    print("=" * 60)
    print(f"\nOutputs in: {results_dir}/")
    print(f"  trajectory_plot.png                — Camera path (top-down + side view)")
    print(f"  sparse_map_comparison.png          — 3D map without vs with trajectory")
    print(f"  sparse_map_with_trajectory.ply     — PLY with trajectory (open in MeshLab)")
    if not args.trajectory_only:
        print(f"  tracked_video.mp4                  — Video with tracked features (green circles)")


# endregion

if __name__ == "__main__":
    main()
