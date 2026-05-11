#!/usr/bin/env python3
"""
SLAM Replay Video
==================
Generates a side-by-side video showing:
  LEFT:  Original video frames with tracked keypoints overlay
  RIGHT: 3D map view with camera frustum moving through space,
         trajectory growing, and map points appearing progressively
         as each keyframe observes them.

This lets you compare the camera motion in the real video with the
reconstructed 3D scene in real time.

Usage:
  python slam_replay.py --results results/v23
  python slam_replay.py --results results/v23 --fps 15         # faster playback
  python slam_replay.py --results results/v23 --map-size 800   # larger 3D view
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
    print("ERROR: open3d required. Install with: pip install open3d")
    sys.exit(1)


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


# ---------------------------------------------------------------------------
# Map-point visibility: which points are "seen" by a given camera pose
# ---------------------------------------------------------------------------

def compute_visible_points(Twc, cam, map_points, max_depth=15.0):
    """
    Return indices of map points visible from a given camera pose.
    A point is visible if it projects inside the image and is in front of the camera.
    """
    fx, fy = cam["fx"], cam["fy"]
    cx, cy = cam["cx"], cam["cy"]
    w, h = int(cam["width"]), int(cam["height"])

    Tcw = np.linalg.inv(Twc)
    pts_cam = (Tcw[:3, :3] @ map_points.T).T + Tcw[:3, 3]

    # In front of camera
    in_front = pts_cam[:, 2] > 0.1
    # Not too far
    not_far = pts_cam[:, 2] < max_depth

    # Projects inside image (with margin)
    u = fx * pts_cam[:, 0] / np.maximum(pts_cam[:, 2], 0.01) + cx
    v = fy * pts_cam[:, 1] / np.maximum(pts_cam[:, 2], 0.01) + cy
    margin = 20
    in_image = (u >= -margin) & (u < w + margin) & (v >= -margin) & (v < h + margin)

    return np.where(in_front & not_far & in_image)[0]


# ---------------------------------------------------------------------------
# 3D scene rendering with matplotlib (no GPU needed, works on all systems)
# ---------------------------------------------------------------------------

def render_3d_frame_matplotlib(ax, map_points, map_colors, revealed_mask,
                                trajectory_so_far, current_pose, cam,
                                view_elev, view_azim, view_center, view_radius):
    """
    Render a single frame of the 3D map view using matplotlib 3D.
    Returns the figure as a numpy RGB image.
    """
    ax.cla()

    # Plot revealed map points
    if revealed_mask.any():
        pts = map_points[revealed_mask]
        cols = map_colors[revealed_mask] / 255.0
        # Downsample for speed if too many
        if len(pts) > 5000:
            idx = np.random.default_rng(0).choice(len(pts), 5000, replace=False)
            pts, cols = pts[idx], cols[idx]
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                   c=cols, s=0.3, alpha=0.6, rasterized=True)

    # Plot trajectory
    if len(trajectory_so_far) >= 2:
        traj = np.array(trajectory_so_far)
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2],
                color='red', linewidth=1.0, alpha=0.8)

    # Plot current camera as a frustum
    if current_pose is not None:
        _draw_frustum_mpl(ax, current_pose, cam, scale=0.15, color='blue')

    # Set view
    ax.set_xlim(view_center[0] - view_radius, view_center[0] + view_radius)
    ax.set_ylim(view_center[1] - view_radius, view_center[1] + view_radius)
    ax.set_zlim(view_center[2] - view_radius, view_center[2] + view_radius)

    ax.view_init(elev=view_elev, azim=view_azim)
    ax.set_facecolor((0.05, 0.05, 0.1))
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(False)
    ax.set_axis_off()


def _draw_frustum_mpl(ax, Twc, cam, scale=0.15, color='blue'):
    """Draw a camera frustum on a matplotlib 3D axis."""
    fx, fy = cam["fx"], cam["fy"]
    cx, cy = cam["cx"], cam["cy"]
    w, h = cam["width"], cam["height"]

    z = 1.0
    corners_cam = np.array([
        [0, 0, 0],
        [(0 - cx) / fx * z * scale, (0 - cy) / fy * z * scale, z * scale],
        [(w - cx) / fx * z * scale, (0 - cy) / fy * z * scale, z * scale],
        [(w - cx) / fx * z * scale, (h - cy) / fy * z * scale, z * scale],
        [(0 - cx) / fx * z * scale, (h - cy) / fy * z * scale, z * scale],
    ])

    R = Twc[:3, :3]
    t = Twc[:3, 3]
    corners_w = (R @ corners_cam.T).T + t

    cw_plot = corners_w.copy()

    # Lines from apex to corners
    for i in range(1, 5):
        ax.plot([cw_plot[0, 0], cw_plot[i, 0]],
                [cw_plot[0, 1], cw_plot[i, 1]],
                [cw_plot[0, 2], cw_plot[i, 2]],
                color=color, linewidth=1.5, alpha=0.9)
    # Rectangle
    for i, j in [(1, 2), (2, 3), (3, 4), (4, 1)]:
        ax.plot([cw_plot[i, 0], cw_plot[j, 0]],
                [cw_plot[i, 1], cw_plot[j, 1]],
                [cw_plot[i, 2], cw_plot[j, 2]],
                color=color, linewidth=1.5, alpha=0.9)


# ---------------------------------------------------------------------------
# OpenCV-based 3D rendering (fast, no GPU needed)
# ---------------------------------------------------------------------------

def project_points_to_view(points_3d, view_R, view_t, focal, cx, cy):
    """Project 3D points to 2D given a virtual camera view."""
    pts_cam = (view_R @ points_3d.T).T + view_t
    # Only in front
    mask = pts_cam[:, 2] > 0.01
    u = np.full(len(points_3d), -1.0)
    v = np.full(len(points_3d), -1.0)
    depth = np.full(len(points_3d), np.inf)

    u[mask] = focal * pts_cam[mask, 0] / pts_cam[mask, 2] + cx
    v[mask] = focal * pts_cam[mask, 1] / pts_cam[mask, 2] + cy
    depth[mask] = pts_cam[mask, 2]
    return u, v, depth, mask


def render_3d_frame_cv(img, map_points, map_colors, revealed_mask,
                       trajectory_positions, current_pose, cam,
                       view_R, view_t, view_focal, kf_frustum_poses=None):
    """
    Render the 3D map view onto an image using simple OpenCV drawing.
    Fast enough for real-time frame generation.
    """
    h, w = img.shape[:2]
    cx_view, cy_view = w / 2.0, h / 2.0

    # --- Draw revealed map points ---
    if revealed_mask.any():
        pts = map_points[revealed_mask]
        cols = map_colors[revealed_mask]

        u, v, depth, vis = project_points_to_view(
            pts, view_R, view_t, view_focal, cx_view, cy_view)

        # Sort by depth (far first) for painter's algorithm
        valid = vis & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        idx = np.where(valid)[0]
        if len(idx) > 0:
            order = np.argsort(-depth[idx])
            idx = idx[order]

            # Limit to avoid slowdown
            if len(idx) > 15000:
                idx = idx[np.linspace(0, len(idx)-1, 15000, dtype=int)]

            for i in idx:
                px, py = int(u[i]), int(v[i])
                c = cols[i]
                cv2.circle(img, (px, py), 1,
                           (int(c[2]), int(c[1]), int(c[0])), -1)

    # --- Draw past keyframe frustums (faded) ---
    if kf_frustum_poses is not None and len(kf_frustum_poses) > 0:
        for pose in kf_frustum_poses:
            _draw_frustum_cv(img, pose, cam, view_R, view_t, view_focal,
                             cx_view, cy_view, w, h,
                             color=(80, 80, 80), scale=0.08, thickness=1)

    # --- Draw trajectory ---
    if len(trajectory_positions) >= 2:
        traj = np.array(trajectory_positions)
        u_t, v_t, _, vis_t = project_points_to_view(
            traj, view_R, view_t, view_focal, cx_view, cy_view)
        for i in range(len(traj) - 1):
            if vis_t[i] and vis_t[i+1]:
                p1 = (int(u_t[i]), int(v_t[i]))
                p2 = (int(u_t[i+1]), int(v_t[i+1]))
                if (0 <= p1[0] < w and 0 <= p1[1] < h and
                    0 <= p2[0] < w and 0 <= p2[1] < h):
                    cv2.line(img, p1, p2, (50, 50, 230), 2, cv2.LINE_AA)

    # --- Draw current camera frustum (bright blue) ---
    if current_pose is not None:
        _draw_frustum_cv(img, current_pose, cam, view_R, view_t, view_focal,
                         cx_view, cy_view, w, h,
                         color=(255, 160, 30), scale=0.15, thickness=2)

    return img


def _draw_frustum_cv(img, Twc, cam, view_R, view_t, view_focal,
                     cx_view, cy_view, w, h, color, scale, thickness):
    """Draw a camera frustum on an OpenCV image."""
    fx, fy = cam["fx"], cam["fy"]
    cx_c, cy_c = cam["cx"], cam["cy"]
    wc, hc = cam["width"], cam["height"]

    z = 1.0
    corners_cam = np.array([
        [0, 0, 0],
        [(0 - cx_c) / fx * z * scale, (0 - cy_c) / fy * z * scale, z * scale],
        [(wc - cx_c) / fx * z * scale, (0 - cy_c) / fy * z * scale, z * scale],
        [(wc - cx_c) / fx * z * scale, (hc - cy_c) / fy * z * scale, z * scale],
        [(0 - cx_c) / fx * z * scale, (hc - cy_c) / fy * z * scale, z * scale],
    ])

    R = Twc[:3, :3]
    t = Twc[:3, 3]
    corners_w = (R @ corners_cam.T).T + t

    # Project to view
    u, v, _, vis = project_points_to_view(
        corners_w, view_R, view_t, view_focal, cx_view, cy_view)

    if not vis.all():
        return

    pts = [(int(u[i]), int(v[i])) for i in range(5)]

    # Check all in bounds
    for px, py in pts:
        if not (0 <= px < w and 0 <= py < h):
            return

    # Apex to corners
    for i in range(1, 5):
        cv2.line(img, pts[0], pts[i], color, thickness, cv2.LINE_AA)
    # Rectangle
    for i, j in [(1, 2), (2, 3), (3, 4), (4, 1)]:
        cv2.line(img, pts[i], pts[j], color, thickness, cv2.LINE_AA)


def compute_orbit_view(center, radius, elevation_deg, azimuth_deg):
    """
    Compute a virtual camera (R, t) orbiting around center.
    Assumes Y-up world convention for the display coordinate system.
    Returns (R, t) for the virtual view camera (world-to-camera).
    """
    elev = np.radians(elevation_deg)
    azim = np.radians(azimuth_deg)

    # Camera position on a sphere (Y-up convention)
    eye = center + radius * np.array([
        np.cos(elev) * np.sin(azim),
        np.sin(elev),
        np.cos(elev) * np.cos(azim),
    ])

    # Look at center
    forward = center - eye
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 1.0, 0.0])  # Y-up convention
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        up = np.array([0.0, 0.0, 1.0])
        right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    # R: world to camera rotation
    # For rendering, we want right=X, down=Y (screen), forward=Z
    R = np.array([right, -up, forward])
    t = -R @ eye

    return R, t


# ---------------------------------------------------------------------------
# Main replay
# ---------------------------------------------------------------------------

def generate_replay(args):
    results_dir = os.path.abspath(args.results)

    # Load data
    with open(os.path.join(results_dir, "summary.json")) as f:
        summary = json.load(f)

    cam = summary["camera"]
    video_path = summary["video"]

    poses = np.load(os.path.join(results_dir, "poses.npy"))
    map_points = np.load(os.path.join(results_dir, "map_points.npy"))
    map_colors = np.load(os.path.join(results_dir, "map_colors.npy"))
    kf_ids = np.load(os.path.join(results_dir, "keyframe_ids.npy"))
    kf_poses = np.load(os.path.join(results_dir, "keyframe_poses.npy"))

    # Keep original CV-convention data for visibility checks (camera projection)
    poses_cv = poses.copy()
    map_points_cv = map_points.copy()
    kf_poses_cv = kf_poses.copy()

    # Convert from CV convention (Y-down, Z-forward) to display convention
    # (Y-up, Z-backward) so the 3D view matches real-world orientation.
    # Transform: flip Y and Z axes via 180° rotation around X.
    R_cv2disp = np.diag([1.0, -1.0, -1.0])

    # Transform map points for display: p_disp = R * p_cv
    if len(map_points) > 0:
        map_points = (R_cv2disp @ map_points.T).T

    # Transform poses for display
    R44 = np.eye(4)
    R44[:3, :3] = R_cv2disp
    for i in range(len(poses)):
        poses[i] = R44 @ poses[i] @ np.linalg.inv(R44)
    for i in range(len(kf_poses)):
        kf_poses[i] = R44 @ kf_poses[i] @ np.linalg.inv(R44)

    tracking = np.load(os.path.join(results_dir, "tracking_data.npz"), allow_pickle=True)
    video_idxs = tracking["video_idxs"]
    states = tracking["states"]
    kps_all = tracking["kps"]

    n_frames_total = len(video_idxs)
    n_map_pts = len(map_points)

    print("=" * 60)
    print("SLAM REPLAY VIDEO")
    print("=" * 60)
    print(f"  Results: {results_dir}")
    print(f"  Video: {video_path}")
    print(f"  Frames: {n_frames_total}, Tracked: {summary['num_frames_tracked']}")
    print(f"  Keyframes: {len(kf_ids)}, Map points: {n_map_pts}")

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video: {video_path}")
        sys.exit(1)

    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vid_fps = cap.get(cv2.CAP_PROP_FPS)
    scale_factor = summary.get("scale_factor", 1.0)

    # Target frame size for the video panel
    panel_h = args.map_size  # height of each panel
    panel_w_video = int(panel_h * cam["width"] / cam["height"])
    panel_w_map = args.map_size

    # Ensure even dimensions for video codec compatibility
    panel_w_video = panel_w_video + (panel_w_video % 2)
    panel_w_map = panel_w_map + (panel_w_map % 2)
    panel_h = panel_h + (panel_h % 2)

    total_w = panel_w_video + panel_w_map
    total_h = panel_h

    print(f"  Output: {total_w}x{total_h} ({panel_w_video}+{panel_w_map} wide)")

    # Output video
    output_path = os.path.join(results_dir, "slam_replay.mp4")
    out_fps = args.fps
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    writer = cv2.VideoWriter(output_path, fourcc, out_fps, (total_w, total_h))
    if not writer.isOpened():
        # Fallback to MJPG/AVI if avc1 not available
        output_path = os.path.join(results_dir, "slam_replay.avi")
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        writer = cv2.VideoWriter(output_path, fourcc, out_fps, (total_w, total_h))
    if not writer.isOpened():
        print("ERROR: Cannot create output video")
        sys.exit(1)

    # ---------- Precompute which map points each keyframe reveals ----------
    # For each keyframe, find which map points are visible from it
    # Use CV-convention data for visibility checks (camera projection math)
    print(f"\n  Computing point visibility per keyframe...")
    revealed_mask = np.zeros(n_map_pts, dtype=bool)
    kf_reveals = {}  # kf_frame_idx -> set of new point indices

    kf_set = set(kf_ids.tolist())
    kf_id_to_pose_cv = dict(zip(kf_ids.tolist(), kf_poses_cv))
    kf_id_to_pose = dict(zip(kf_ids.tolist(), kf_poses))

    for ki, kf_idx in enumerate(kf_ids):
        if kf_idx not in kf_id_to_pose_cv:
            continue
        pose_cv = kf_id_to_pose_cv[kf_idx]
        visible = compute_visible_points(pose_cv, cam, map_points_cv, max_depth=20.0)
        new_pts = set(visible.tolist()) - set(np.where(revealed_mask)[0])
        kf_reveals[int(kf_idx)] = new_pts
        revealed_mask[list(new_pts)] = True

    print(f"  Keyframes reveal points: {sum(len(v) for v in kf_reveals.values()):,} "
          f"of {n_map_pts:,} total")
    unrevealed = n_map_pts - revealed_mask.sum()
    if unrevealed > 0:
        print(f"  {unrevealed:,} points not visible from any keyframe (will appear at end)")

    # ---------- Compute virtual camera view ----------
    # Orbit around the scene center — use trajectory + core points (not outliers)
    all_positions = poses[:, :3, 3]

    # Robust scene bounds: use trajectory + 5-95th percentile of map points
    core_mask = np.ones(n_map_pts, dtype=bool)
    for dim in range(3):
        lo, hi = np.percentile(map_points[:, dim], [5, 95])
        core_mask &= (map_points[:, dim] >= lo) & (map_points[:, dim] <= hi)
    core_pts = map_points[core_mask]

    combined = np.vstack([core_pts, all_positions])
    scene_center = combined.mean(axis=0)
    spread = combined.max(0) - combined.min(0)
    scene_radius = np.linalg.norm(spread) * 0.8

    # Slow orbit: rotate azimuth over the course of the video
    orbit_speed = 30.0  # degrees total rotation over video
    base_elev = 35.0    # viewing from above
    base_azim = -60.0   # starting azimuth

    print(f"  Scene center: {scene_center}")
    print(f"  Scene radius: {scene_radius:.2f}")

    # ---------- Build mapping: video frame -> tracked pose index ----------
    # video_idxs[i] is the video frame index for the i-th SLAM frame
    # poses[j] is the j-th tracked frame pose (only OK frames have valid poses)
    ok_indices = []
    ok_video_frames = []
    for i, (vidx, state) in enumerate(zip(video_idxs, states)):
        if state == "OK":
            ok_indices.append(len(ok_video_frames))
            ok_video_frames.append(int(vidx))
        else:
            ok_indices.append(-1)

    # Map from video frame index to pose index
    vframe_to_pose_idx = {}
    pose_counter = 0
    for i, (vidx, state) in enumerate(zip(video_idxs, states)):
        if state == "OK":
            if pose_counter < len(poses):
                vframe_to_pose_idx[int(vidx)] = pose_counter
            pose_counter += 1

    # ---------- Render frames ----------
    print(f"\n  Rendering {n_frames_total} frames...")
    t_start = time.time()

    # Progressive state
    current_revealed = np.zeros(n_map_pts, dtype=bool)
    trajectory_positions = []
    past_kf_poses = []
    frame_count = 0
    kf_count = 0

    # Speed control: process every N-th video frame
    step = max(1, int(vid_fps / out_fps))

    for frame_i in range(n_frames_total):
        # Read video frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_i)
        ret, raw_frame = cap.read()
        if not ret or raw_frame is None:
            continue

        # Skip frames for speed
        if frame_i % step != 0:
            continue

        vidx = int(video_idxs[frame_i]) if frame_i < len(video_idxs) else frame_i
        state = states[frame_i] if frame_i < len(states) else "?"

        # Resize video frame to panel size
        video_frame = cv2.resize(raw_frame, (panel_w_video, panel_h),
                                 interpolation=cv2.INTER_AREA)

        # Draw keypoints on video frame
        if frame_i < len(kps_all) and kps_all[frame_i] is not None and state == "OK":
            kps = np.array(kps_all[frame_i])
            if len(kps) > 0:
                # Scale keypoints to panel size
                # Keypoints are at SLAM resolution (cam width/height), NOT raw video resolution
                kps_scaled = kps.copy()
                kps_scaled[:, 0] *= (panel_w_video / cam["width"])
                kps_scaled[:, 1] *= (panel_h / cam["height"])
                # Draw a subset for speed
                n_draw = min(300, len(kps_scaled))
                for j in range(0, len(kps_scaled), max(1, len(kps_scaled) // n_draw)):
                    px, py = int(kps_scaled[j, 0]), int(kps_scaled[j, 1])
                    cv2.circle(video_frame, (px, py), 2, (0, 255, 0), -1)

        # Draw tracking status
        status_color = (0, 255, 0) if state == "OK" else (0, 0, 255)
        cv2.putText(video_frame, f"Frame {vidx}  [{state}]",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        # Update current pose and trajectory
        current_pose = None
        if vidx in vframe_to_pose_idx:
            pi = vframe_to_pose_idx[vidx]
            if pi < len(poses):
                current_pose = poses[pi]
                trajectory_positions.append(current_pose[:3, 3].copy())

        # Reveal points for this keyframe
        if vidx in kf_reveals:
            new_pts = kf_reveals[vidx]
            for idx in new_pts:
                current_revealed[idx] = True
            past_kf_poses.append(kf_id_to_pose[vidx])
            kf_count += 1

        # Compute virtual camera view with slow orbit
        progress = frame_i / max(n_frames_total - 1, 1)
        azim = base_azim + orbit_speed * progress
        view_R, view_t = compute_orbit_view(
            scene_center, scene_radius, base_elev, azim)

        # Render 3D map panel
        map_frame = np.zeros((panel_h, panel_w_map, 3), dtype=np.uint8)
        map_frame[:] = (13, 13, 26)  # dark background

        # Virtual camera focal length (controls FOV)
        view_focal = panel_w_map * 0.8

        map_frame = render_3d_frame_cv(
            map_frame, map_points, map_colors, current_revealed,
            trajectory_positions, current_pose, cam,
            view_R, view_t, view_focal,
            kf_frustum_poses=past_kf_poses[-20:] if len(past_kf_poses) > 1 else None,
        )

        # Draw stats on map panel
        n_revealed = current_revealed.sum()
        cv2.putText(map_frame, f"Points: {n_revealed:,}/{n_map_pts:,}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(map_frame, f"KF: {kf_count}/{len(kf_ids)}",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        # Draw border between panels
        cv2.line(video_frame, (panel_w_video - 1, 0), (panel_w_video - 1, panel_h),
                 (100, 100, 100), 1)

        # Combine
        combined = np.hstack([video_frame, map_frame])
        writer.write(combined)
        frame_count += 1

        if frame_count % 50 == 0 or frame_count == 1:
            elapsed = time.time() - t_start
            fps_actual = frame_count / elapsed if elapsed > 0 else 0
            pct = 100.0 * frame_i / n_frames_total
            print(f"    Frame {frame_count:5d} ({pct:.0f}%) | "
                  f"{n_revealed:,} pts revealed | {fps_actual:.1f} fps")

    cap.release()
    writer.release()

    # Reveal remaining points at the end — show the full map for a few seconds
    if not current_revealed.all():
        current_revealed[:] = True

    total_time = time.time() - t_start
    print(f"\n  Done! {frame_count} frames in {total_time:.1f}s")
    print(f"  Output: {output_path}")
    print(f"  Duration: {frame_count / out_fps:.1f}s at {out_fps} fps")
    print(f"\n  Play it:")
    print(f"    open {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="SLAM Replay Video — side-by-side video + 3D map replay",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results", type=str, default="results",
                        help="Path to SLAM results directory")
    parser.add_argument("--fps", type=int, default=15,
                        help="Output video fps (default: 15)")
    parser.add_argument("--map-size", type=int, default=700,
                        help="Height/width of the 3D map panel in pixels (default: 700)")

    args = parser.parse_args()
    args.results = resolve_results_dir(args.results)

    if not os.path.isdir(args.results):
        print(f"ERROR: Results directory not found: {args.results}")
        sys.exit(1)

    generate_replay(args)


if __name__ == "__main__":
    main()
