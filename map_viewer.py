#!/usr/bin/env python3
"""
3D Map Viewer — ORB-SLAM3-style visualization
==============================================
Renders an interactive 3D view showing:
  - Sparse map points (colored)
  - Camera trajectory path (red line)
  - Camera frustums at keyframes (blue wireframes showing position + orientation)

Uses Open3D for rendering. Saves a screenshot and optionally opens an interactive window.

Usage:
  python map_viewer.py --results results/v22
  python map_viewer.py --results results           # auto-detects latest vN
  python map_viewer.py --results results/v22 --no-interactive   # save image only
  python map_viewer.py --results results/v22 --every-n 5        # show every 5th keyframe frustum
"""

import os
import sys
import json
import argparse
import numpy as np

try:
    import open3d as o3d
except ImportError:
    print("ERROR: open3d is required. Install with: pip install open3d")
    sys.exit(1)

# CV convention (Y-down, Z-forward) → World/viewer convention (Y-up, Z-backward)
_CV2WORLD = np.array([[1, 0, 0, 0],
                       [0, -1, 0, 0],
                       [0, 0, -1, 0],
                       [0, 0, 0, 1]], dtype=np.float64)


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


# region Camera frustum geometry

def create_camera_frustum(Twc, fx, fy, cx, cy, width, height,
                          scale=0.08, color=(0.1, 0.4, 1.0)):
    """
    Create a wireframe camera frustum (pyramid) showing the camera's pose and field of view.

    Args:
        Twc: 4x4 camera-to-world transform
        fx, fy, cx, cy: camera intrinsics
        width, height: image dimensions
        scale: frustum size scaling factor (meters — how long the frustum extends)
        color: RGB tuple for the wireframe color
    Returns:
        o3d.geometry.LineSet representing the camera frustum
    """
    # Frustum corners in normalized image coordinates, projected to depth=1
    # Then scaled to desired frustum length
    # Four corners of the image plane at unit depth
    z = 1.0
    x0, y0 = (0 - cx) / fx * z, (0 - cy) / fy * z
    x1, y1 = (width - cx) / fx * z, (0 - cy) / fy * z
    x2, y2 = (width - cx) / fx * z, (height - cy) / fy * z
    x3, y3 = (0 - cx) / fx * z, (height - cy) / fy * z

    # Scale the frustum
    pts_cam = np.array([
        [0, 0, 0],                          # camera center (apex)
        [x0 * scale, y0 * scale, z * scale],  # top-left
        [x1 * scale, y1 * scale, z * scale],  # top-right
        [x2 * scale, y2 * scale, z * scale],  # bottom-right
        [x3 * scale, y3 * scale, z * scale],  # bottom-left
    ])

    # Transform to world coordinates
    R = Twc[:3, :3]
    t = Twc[:3, 3]
    pts_world = (R @ pts_cam.T).T + t

    # Lines: apex to each corner + rectangle around the image plane
    lines = [
        [0, 1], [0, 2], [0, 3], [0, 4],  # apex to corners
        [1, 2], [2, 3], [3, 4], [4, 1],   # image plane rectangle
    ]

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(pts_world)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([color] * len(lines))

    return line_set


def create_trajectory_line(poses, color=(0.9, 0.1, 0.1)):
    """
    Create a line connecting consecutive camera positions (trajectory path).

    Args:
        poses: Nx4x4 array of Twc camera poses
        color: RGB tuple for the trajectory line
    Returns:
        o3d.geometry.LineSet for the trajectory
    """
    positions = poses[:, :3, 3]

    # Filter out any NaN or inf poses
    valid = np.all(np.isfinite(positions), axis=1)
    positions = positions[valid]

    if len(positions) < 2:
        return o3d.geometry.LineSet()

    lines = [[i, i + 1] for i in range(len(positions) - 1)]

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(positions)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([color] * len(lines))

    return line_set


def create_map_point_cloud(map_points, map_colors):
    """
    Create an Open3D point cloud from sparse map points.

    Args:
        map_points: Mx3 array of 3D positions
        map_colors: Mx3 array of RGB colors (0-255 uint8)
    Returns:
        o3d.geometry.PointCloud
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(map_points)

    if map_colors is not None and len(map_colors) == len(map_points):
        colors_float = map_colors.astype(np.float64) / 255.0
        pcd.colors = o3d.utility.Vector3dVector(colors_float)
    else:
        # Default gray
        pcd.colors = o3d.utility.Vector3dVector(
            np.full((len(map_points), 3), 0.6)
        )

    return pcd


# endregion
# region Viewer

def build_scene(results_dir, frustum_every_n=3, frustum_scale=0.08):
    """
    Load SLAM results and build the full 3D scene with points, trajectory, and frustums.

    Returns:
        list of Open3D geometries, camera settings dict
    """
    geometries = []

    # Load summary for camera intrinsics
    summary_path = os.path.join(results_dir, "summary.json")
    if not os.path.isfile(summary_path):
        print(f"ERROR: summary.json not found in {results_dir}")
        sys.exit(1)

    with open(summary_path, "r") as f:
        summary = json.load(f)

    cam = summary.get("camera", {})
    fx = cam.get("fx", 500)
    fy = cam.get("fy", 500)
    cx = cam.get("cx", 320)
    cy = cam.get("cy", 240)
    width = cam.get("width", 640)
    height = cam.get("height", 480)

    print(f"Camera: {width}x{height}, fx={fx:.1f}, fy={fy:.1f}")
    print(f"Video: {summary.get('video', '?')}")
    print(f"Frames tracked: {summary.get('num_frames_tracked', '?')}, "
          f"Keyframes: {summary.get('num_keyframes', '?')}, "
          f"Map points: {summary.get('num_map_points', '?')}")

    # 1. Sparse map points
    map_points_path = os.path.join(results_dir, "map_points.npy")
    map_colors_path = os.path.join(results_dir, "map_colors.npy")
    if os.path.isfile(map_points_path):
        map_points = np.load(map_points_path)
        map_colors = np.load(map_colors_path) if os.path.isfile(map_colors_path) else None
        print(f"  Map points: {len(map_points)}")

        # Override colors with plane-type semantic colors if available
        ptc_path = os.path.join(results_dir, "proximity", "point_type_colors.npy")
        if os.path.isfile(ptc_path):
            ptc = np.load(ptc_path)
            if len(ptc) == len(map_points):
                map_colors = ptc
                print(f"  Using plane-type semantic colors (wall=blue, floor=brown, ceiling=gray)")
            else:
                print(f"  point_type_colors size mismatch ({len(ptc)} vs {len(map_points)}), skipping")

        # Statistical outlier removal for cleaner display
        pcd = create_map_point_cloud(map_points, map_colors)
        if len(map_points) > 100:
            pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
            print(f"  After outlier removal: {len(pcd.points)} points")
        geometries.append(pcd)
    else:
        print("  ⚠️  map_points.npy not found")

    # 2. All tracked poses — trajectory line
    poses_path = os.path.join(results_dir, "poses.npy")
    if os.path.isfile(poses_path):
        all_poses = np.load(poses_path)
        print(f"  All poses: {len(all_poses)}")

        traj_line = create_trajectory_line(all_poses, color=(0.9, 0.1, 0.1))
        geometries.append(traj_line)

        # Start/end markers
        start_pos = all_poses[0, :3, 3]
        end_pos = all_poses[-1, :3, 3]

        start_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=frustum_scale * 0.5)
        start_sphere.translate(start_pos)
        start_sphere.paint_uniform_color([0.2, 0.8, 0.2])  # green = start
        start_sphere.compute_vertex_normals()
        geometries.append(start_sphere)

        end_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=frustum_scale * 0.5)
        end_sphere.translate(end_pos)
        end_sphere.paint_uniform_color([0.9, 0.2, 0.2])  # red = end
        end_sphere.compute_vertex_normals()
        geometries.append(end_sphere)

    # 3. Keyframe frustums
    kf_poses_path = os.path.join(results_dir, "keyframe_poses.npy")
    if os.path.isfile(kf_poses_path):
        kf_poses = np.load(kf_poses_path)
        n_frustums = len(kf_poses[::frustum_every_n])
        print(f"  Keyframe frustums: {n_frustums} (every {frustum_every_n} of {len(kf_poses)} keyframes)")

        for i, Twc in enumerate(kf_poses[::frustum_every_n]):
            if not np.all(np.isfinite(Twc)):
                continue
            frustum = create_camera_frustum(
                Twc, fx, fy, cx, cy, width, height,
                scale=frustum_scale,
                color=(0.1, 0.4, 1.0),  # blue
            )
            geometries.append(frustum)
    elif os.path.isfile(poses_path):
        # Fall back to all poses, subsampled
        all_poses = np.load(poses_path)
        step = max(1, len(all_poses) // 50)  # ~50 frustums max
        print(f"  Using all poses for frustums (every {step}th, {len(all_poses[::step])} total)")
        for Twc in all_poses[::step]:
            if not np.all(np.isfinite(Twc)):
                continue
            frustum = create_camera_frustum(
                Twc, fx, fy, cx, cy, width, height,
                scale=frustum_scale,
                color=(0.1, 0.4, 1.0),
            )
            geometries.append(frustum)

    # 4. Current camera (last pose) — highlighted in yellow, slightly larger
    if os.path.isfile(poses_path):
        all_poses = np.load(poses_path)
        last_pose = all_poses[-1]
        if np.all(np.isfinite(last_pose)):
            current_frustum = create_camera_frustum(
                last_pose, fx, fy, cx, cy, width, height,
                scale=frustum_scale * 1.5,
                color=(1.0, 0.8, 0.0),  # yellow = current
            )
            geometries.append(current_frustum)

    # 5. Semantic object markers from object_map_3d.json
    obj_map_path = os.path.join(results_dir, "semantics", "object_map_3d.json")
    if os.path.isfile(obj_map_path):
        try:
            with open(obj_map_path) as f:
                object_inventory = json.load(f)
            # Risk-level colors (RGB float 0-1)
            _risk_colors = {
                0: [0.55, 0.55, 0.55],  # gray   — irrelevant
                1: [1.00, 0.50, 0.00],  # orange — furniture
                2: [1.00, 0.27, 0.00],  # deep-orange — movable
                3: [0.90, 0.10, 0.10],  # red    — dynamic
                4: [0.70, 0.00, 0.80],  # purple — hazard
            }
            n_markers = 0
            for obj in object_inventory:
                pos = obj.get("position_3d")
                if pos is None:
                    continue
                risk  = obj.get("risk_level", 0)
                color = _risk_colors.get(risk, [0.55, 0.55, 0.55])
                sphere = o3d.geometry.TriangleMesh.create_sphere(
                    radius=frustum_scale * 0.45
                )
                sphere.translate(np.array(pos))
                sphere.paint_uniform_color(color)
                sphere.compute_vertex_normals()
                geometries.append(sphere)
                n_markers += 1
            if n_markers > 0:
                print(f"  Semantic object markers: {n_markers} "
                      f"(orange=furniture, red=dynamic)")
        except Exception as e:
            print(f"  Semantic markers skipped ({e})")

    # Transform all geometries from CV (Y-down, Z-forward) to world (Y-up, Z-backward)
    for g in geometries:
        g.transform(_CV2WORLD)

    return geometries, cam


def render_to_image(geometries, output_path, width=1920, height=1080):
    """Render the scene to a PNG image using Open3D's offscreen renderer."""
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=width, height=height, visible=False)

    for g in geometries:
        vis.add_geometry(g)

    # Set rendering options
    opt = vis.get_render_option()
    opt.background_color = np.array([0.05, 0.05, 0.1])  # dark background
    opt.point_size = 2.0
    opt.line_width = 2.0

    # Set a reasonable viewpoint
    ctr = vis.get_view_control()
    ctr.set_zoom(0.5)

    # Render
    vis.poll_events()
    vis.update_renderer()
    vis.capture_screen_image(output_path, do_render=True)
    vis.destroy_window()

    print(f"  Screenshot saved: {output_path}")


def show_interactive(geometries):
    """Open an interactive Open3D window with the scene."""
    # Set up custom visualization with dark background
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="SLAM Map Viewer", width=1280, height=800)

    for g in geometries:
        vis.add_geometry(g)

    opt = vis.get_render_option()
    opt.background_color = np.array([0.05, 0.05, 0.1])  # dark navy background
    opt.point_size = 2.0
    opt.line_width = 2.0

    # Add coordinate frame for reference (small, at origin)
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.15)
    vis.add_geometry(coord_frame)

    print("\n  Interactive viewer opened.")
    print("  Controls:")
    print("    Left-click + drag   — Rotate")
    print("    Scroll              — Zoom")
    print("    Middle-click + drag — Pan")
    print("    R                   — Reset view")
    print("    Q / Esc             — Close")
    print()

    vis.run()
    vis.destroy_window()


# endregion
# region CLI

def main():
    parser = argparse.ArgumentParser(
        description="3D Map Viewer — ORB-SLAM3-style visualization with camera frustums",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Shows:
  • Sparse map points (colored)           — from map_points.npy
  • Camera trajectory (red line)          — from poses.npy
  • Keyframe frustums (blue wireframes)   — from keyframe_poses.npy
  • Start marker (green sphere)
  • End / current camera (yellow frustum)

Examples:
  python map_viewer.py --results results/v22
  python map_viewer.py --results results            # auto-detect latest
  python map_viewer.py --results results --no-interactive
  python map_viewer.py --results results --every-n 5 --frustum-scale 0.15
        """,
    )
    parser.add_argument("--results", type=str, default="results",
                        help="Path to SLAM results directory (default: results/)")
    parser.add_argument("--every-n", type=int, default=3,
                        help="Show a frustum every N keyframes (default: 3)")
    parser.add_argument("--frustum-scale", type=float, default=0.08,
                        help="Size of camera frustums in meters (default: 0.08)")
    parser.add_argument("--no-interactive", action="store_true",
                        help="Save screenshot only, don't open interactive window")
    parser.add_argument("--width", type=int, default=1920,
                        help="Screenshot width (default: 1920)")
    parser.add_argument("--height", type=int, default=1080,
                        help="Screenshot height (default: 1080)")

    args = parser.parse_args()
    args.results = resolve_results_dir(args.results)

    if not os.path.isdir(args.results):
        print(f"ERROR: Results directory not found: {args.results}")
        sys.exit(1)

    print("=" * 60)
    print("3D Map Viewer")
    print("=" * 60)
    print(f"Results: {args.results}")
    print()

    # Build scene
    geometries, cam = build_scene(
        args.results,
        frustum_every_n=args.every_n,
        frustum_scale=args.frustum_scale,
    )

    if not geometries:
        print("ERROR: No geometries to display. Check that SLAM results exist.")
        sys.exit(1)

    # Save screenshot
    screenshot_path = os.path.join(args.results, "map_viewer.png")
    print(f"\nRendering screenshot...")
    render_to_image(geometries, screenshot_path, args.width, args.height)

    # Interactive viewer
    if not args.no_interactive:
        print("Opening interactive viewer...")
        show_interactive(geometries)

    print("\nDone!")


if __name__ == "__main__":
    main()
