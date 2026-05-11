#!/usr/bin/env python3
"""
Offline Monocular SLAM Pipeline
================================
Uses pySLAM to process a video file offline and extract:
  1. Camera poses (position & orientation) per frame
  2. Sparse 3D map of feature points

Outputs:
  - results/trajectory.txt    (TUM format: timestamp tx ty tz qx qy qz qw)
  - results/map_points.ply    (sparse 3D point cloud with color)
  - results/poses.npy         (Nx4x4 numpy array of camera-to-world transforms)
  - results/map_points.npy    (Mx3 numpy array of 3D point positions)
  - results/map_colors.npy    (Mx3 numpy array of point colors, 0-255 uint8)

Usage:
  # First, activate the pyslam environment:
  cd pyslam && source pyenv-activate.sh && cd ..

  # Run on a video with default settings:
  python main.py --video path/to/video.mp4

  # Run on an image folder:
  python main.py --images path/to/image_folder/ --pattern "*.jpg"

  # Specify camera intrinsics (if you know them):
  python main.py --video video.mp4 --fx 500 --fy 500 --cx 320 --cy 240 --width 640 --height 480
"""

import sys
import os
import glob
import argparse
import time
import json
import numpy as np

# pySLAM must be on the path
# Use the build directory (space-free path where pySLAM was installed & compiled)
PYSLAM_DIR_LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pyslam")
PYSLAM_DIR_BUILD = os.path.expanduser("~/Documents/dev/pyslam_build")

# Prefer the build directory (has compiled C++ core + all deps)
if os.path.isdir(PYSLAM_DIR_BUILD) and os.path.isdir(
    os.path.join(PYSLAM_DIR_BUILD, "pyslam", "slam", "cpp", "lib")
):
    PYSLAM_DIR = PYSLAM_DIR_BUILD
elif os.path.isdir(PYSLAM_DIR_LOCAL):
    PYSLAM_DIR = PYSLAM_DIR_LOCAL
else:
    print("ERROR: pySLAM directory not found.")
    print("Expected at:")
    print(f"  {PYSLAM_DIR_BUILD}  (build directory)")
    print(f"  {PYSLAM_DIR_LOCAL}  (local clone)")
    print("\nSee README.md for installation instructions.")
    sys.exit(1)

print(f"Using pySLAM from: {PYSLAM_DIR}")
sys.path.insert(0, PYSLAM_DIR)

# Defer heavy pySLAM imports — only needed in SLAM subprocess, not the
# parent pipeline process.  Importing them loads C++ shared libraries
# (g2o, DBoW, etc.) which can cause hangs on exit if not used.
_pyslam_imported = False

def _import_pyslam():
    """Lazily import pySLAM modules (heavy C++ libraries)."""
    global _pyslam_imported
    if _pyslam_imported:
        return
    global Config, Slam, SlamState, PinholeCamera, groundtruth_factory
    global dataset_factory, SensorType, FeatureTrackerConfigs
    global LoopDetectorConfigs, Parameters, Printer
    global force_kill_all_and_exit, LoggerQueue
    from pyslam.config import Config
    from pyslam.slam.slam import Slam, SlamState
    from pyslam.slam import PinholeCamera
    from pyslam.io.ground_truth import groundtruth_factory
    from pyslam.io.dataset_factory import dataset_factory
    from pyslam.io.dataset_types import SensorType
    from pyslam.local_features.feature_tracker_configs import FeatureTrackerConfigs
    from pyslam.loop_closing.loop_detector_configs import LoopDetectorConfigs
    from pyslam.config_parameters import Parameters
    from pyslam.utilities.logging import Printer
    from pyslam.utilities.system import force_kill_all_and_exit
    from pyslam.utilities.logging import LoggerQueue
    _pyslam_imported = True

import cv2


# region Helper functions

def rotation_matrix_to_quaternion(R):
    """Convert a 3x3 rotation matrix to quaternion (qx, qy, qz, qw)."""
    trace = np.trace(R)
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (R[2, 1] - R[1, 2]) * s
        qy = (R[0, 2] - R[2, 0]) * s
        qz = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    return np.array([qx, qy, qz, qw])


def save_trajectory_tum(poses, timestamps, filepath):
    """Save trajectory in TUM format: timestamp tx ty tz qx qy qz qw."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        for Twc, ts in zip(poses, timestamps):
            t = Twc[:3, 3]
            q = rotation_matrix_to_quaternion(Twc[:3, :3])
            f.write(f"{ts:.6f} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} "
                    f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")
    print(f"  Trajectory saved to: {filepath}")


def save_point_cloud_ply(points, colors, filepath):
    """Save a colored point cloud as a PLY file.

    Applies a coordinate transform from CV convention (Y-down, Z-forward)
    to standard 3D viewer convention (Y-up, Z-backward) so the cloud
    appears right-side-up in MeshLab, CloudCompare, etc.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    n = len(points)
    with open(filepath, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for pt, c in zip(points, colors):
            r, g, b = int(c[0]), int(c[1]), int(c[2])
            # CV→World: X stays, Y flips, Z flips
            f.write(f"{pt[0]:.6f} {-pt[1]:.6f} {-pt[2]:.6f} {r} {g} {b}\n")
    print(f"  Point cloud saved to: {filepath} ({n} points)")


def extract_map_points(slam):
    """Extract all 3D map points and their colors from the SLAM map.

    Works with both C++ MapPoint (pt() method, color attribute)
    and Python MapPoint (position() method / _pt attribute).
    """
    map_points = slam.map.get_points()
    positions = []
    colors = []
    for mp in map_points:
        if mp.is_bad():
            continue
        # C++ MapPoint: .pt() or ._pt;  Python MapPoint: .position() or ._pt
        if hasattr(mp, 'pt'):
            pos = mp.pt()
        elif hasattr(mp, 'position'):
            pos = mp.position()
        else:
            pos = mp._pt
        positions.append(np.asarray(pos))

        color = getattr(mp, 'color', None)
        if color is not None:
            colors.append(np.asarray(color, dtype=np.uint8))
        else:
            colors.append(np.array([128, 128, 128], dtype=np.uint8))

    if len(positions) == 0:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.uint8)
    return np.array(positions), np.array(colors, dtype=np.uint8)


def create_temp_video_config(video_path, settings_path, pyslam_dir):
    """Create a temporary config.yaml pointing to the user's video.

    IMPORTANT: pySLAM's Config class joins base_path with its root_folder.
    Since we pass root_folder=pyslam_dir, we use absolute paths for
    base_path and settings so os.path.join(root, abs_path) = abs_path.
    """
    import yaml

    config_path = os.path.join(pyslam_dir, "config.yaml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Set dataset to VIDEO_DATASET
    config["DATASET"]["type"] = "VIDEO_DATASET"

    # Configure the video dataset section
    # Use ABSOLUTE paths — Config.get_dataset_settings() does:
    #   os.path.join(self.root_folder, base_path)
    # Since os.path.join("/root", "/absolute") == "/absolute", this is safe.
    video_dir = os.path.dirname(os.path.abspath(video_path))
    video_name = os.path.basename(video_path)
    config["VIDEO_DATASET"] = {
        "type": "video",
        "sensor_type": "mono",
        "base_path": video_dir,
        "name": video_name,
        "settings": os.path.abspath(settings_path),
        "groundtruth_file": "",
    }

    # Enable trajectory saving (optional — we also extract our own)
    config["SAVE_TRAJECTORY"] = {
        "save_trajectory": False,
        "format_type": "tum",
        "output_folder": "results/metrics",
        "basename": "trajectory",
    }

    # Write to a temp config in the pyslam dir (so relative paths in
    # the original config.yaml for SYSTEM_STATE etc. still resolve)
    temp_config_path = os.path.join(pyslam_dir, "config_run.yaml")
    with open(temp_config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    return temp_config_path


def create_camera_settings(fx, fy, cx, cy, width, height, fps, output_path):
    """Create a pySLAM-compatible camera settings YAML file.

    Uses plain YAML format (no %YAML directive — PyYAML doesn't support that).
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    content = f"""#--------------------------------------------------------------------------------------------
# Viewer Parameters
#--------------------------------------------------------------------------------------------
# Viewer.on: 0 = OFF (headless)
Viewer.on: 0

Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3
Viewer.ViewpointX: 0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500

#--------------------------------------------------------------------------------------------
# Camera Parameters
#--------------------------------------------------------------------------------------------
Camera.fx: {fx}
Camera.fy: {fy}
Camera.cx: {cx}
Camera.cy: {cy}

Camera.k1: 0.0
Camera.k2: 0.0
Camera.p1: 0.0
Camera.p2: 0.0

Camera.width: {width}
Camera.height: {height}

Camera.fps: {fps}

Camera.bf: 40.0
Camera.RGB: 1

ThDepth: 40.0
DepthMapFactor: 1.0
"""
    with open(output_path, "w") as f:
        f.write(content)
    print(f"  Camera settings saved to: {output_path}")
    return output_path


def auto_detect_camera_params(video_path):
    """Read video to get resolution, fps, and guess reasonable intrinsics."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    # Don't trust CAP_PROP_FRAME_WIDTH/HEIGHT — phone videos often have
    # rotation metadata that makes these values wrong (e.g. 607x1080 when
    # the actual decoded frames are 1080x1080). Read the first frame instead.
    ret, first_frame = cap.read()
    if not ret or first_frame is None:
        raise RuntimeError(f"Cannot read first frame from: {video_path}")
    height, width = first_frame.shape[:2]  # actual decoded dimensions

    fps = cap.get(cv2.CAP_PROP_FPS)
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    meta_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    meta_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if meta_w != width or meta_h != height:
        print(f"  ⚠️  Metadata says {meta_w}x{meta_h} but actual frames are {width}x{height}")
        print(f"     Using actual frame dimensions (rotation metadata detected)")

    cap.release()

    # Reasonable default: focal length ~ 0.8 * max(width, height)
    focal = 0.8 * max(width, height)
    cx = width / 2.0
    cy = height / 2.0

    print(f"  Video: {width}x{height}, {fps:.1f} fps, {num_frames} frames")
    print(f"  Auto intrinsics: fx={focal:.1f}, fy={focal:.1f}, cx={cx:.1f}, cy={cy:.1f}")
    return focal, focal, cx, cy, width, height, fps, num_frames


# endregion 
# region Main pipeline

def run_slam_offline(args):
    """
    Run pySLAM in offline/headless mode on a video or image folder.
    Extract camera poses and sparse 3D map points.
    """
    _import_pyslam()  # Load C++ libraries (only done once)

    output_dir = os.path.abspath(args.output)
    os.makedirs(output_dir, exist_ok=True)

    # Step 1: Determine camera parameters
    print("\n" + "=" * 60)
    print("STEP 1: Camera Setup")
    print("=" * 60)

    if args.video:
        auto_fx, auto_fy, auto_cx, auto_cy, auto_w, auto_h, auto_fps, num_frames = \
            auto_detect_camera_params(args.video)
        fx = args.fx if args.fx else auto_fx
        fy = args.fy if args.fy else auto_fy
        cx = args.cx if args.cx else auto_cx
        cy = args.cy if args.cy else auto_cy
        width = args.width if args.width else auto_w
        height = args.height if args.height else auto_h
        fps = auto_fps

        # Auto-downscale if resolution is too high for SLAM to handle well.
        # High-res frames cause poor tracking (too many features, slow matching).
        # Target: longest side ≤ 960px. User can override with --scale.
        scale = args.scale
        if scale is None:
            max_dim = max(width, height)
            if max_dim > 960:
                scale = 960.0 / max_dim
                print(f"  Auto-downscale: {width}x{height} is too large for SLAM")

        if scale is not None and scale != 1.0:
            fx *= scale
            fy *= scale
            cx *= scale
            cy *= scale
            width = int(width * scale)
            height = int(height * scale)
            print(f"  Scaled to {width}x{height} (factor {scale:.3f})")
            print(f"  Scaled intrinsics: fx={fx:.1f}, fy={fy:.1f}, "
                  f"cx={cx:.1f}, cy={cy:.1f}")
        else:
            scale = None  # no scaling
    else:
        # For image folder, user must provide intrinsics or we guess
        fx = args.fx if args.fx else 500.0
        fy = args.fy if args.fy else 500.0
        cx = args.cx if args.cx else 320.0
        cy = args.cy if args.cy else 240.0
        width = args.width if args.width else 640
        height = args.height if args.height else 480
        fps = args.fps if args.fps else 30.0
        num_frames = -1
        scale = args.scale  # may be None

    settings_path = os.path.join(output_dir, "camera_settings.yaml")
    create_camera_settings(fx, fy, cx, cy, width, height, fps, settings_path)

    # Step 2: Configure pySLAM
    print("\n" + "=" * 60)
    print("STEP 2: Configuring pySLAM")
    print("=" * 60)

    # We operate from inside the pyslam directory so all relative paths work
    original_cwd = os.getcwd()
    os.chdir(PYSLAM_DIR)

    try:
        config_path = create_temp_video_config(
            video_path=args.video if args.video else args.images,
            settings_path=settings_path,
            pyslam_dir=PYSLAM_DIR,
        )

        # Config needs config_libs.yaml (for library paths) and root_folder
        config_libs_path = os.path.join(PYSLAM_DIR, "config_libs.yaml")
        config = Config(
            config_path=config_path,
            config_libs_path=config_libs_path,
            root_folder=PYSLAM_DIR,
        )
        dataset = dataset_factory(config)
        is_monocular = dataset.sensor_type == SensorType.MONOCULAR
        camera = PinholeCamera(config)

        print(f"  Sensor type: {dataset.sensor_type}")
        print(f"  Camera: fx={camera.fx:.1f}, fy={camera.fy:.1f}, "
              f"cx={camera.cx:.1f}, cy={camera.cy:.1f}")

        # Feature tracker: ORB2 is robust and fast
        feature_tracker_config = FeatureTrackerConfigs.ORB2

        # Loop closing: use iBoW (vocabulary-free, works immediately)
        # NOTE: DBOW2/DBOW3 use boost deserialization which is very slow on macOS
        loop_detection_config = LoopDetectorConfigs.IBOW

        # Override from settings file if present
        if config.feature_tracker_config_name is not None:
            feature_tracker_config = FeatureTrackerConfigs.get_config_from_name(
                config.feature_tracker_config_name
            )
        if config.loop_detection_config_name is not None:
            loop_detection_config = LoopDetectorConfigs.get_config_from_name(
                config.loop_detection_config_name
            )

        # Set number of features based on resolution or --features flag
        if args.features:
            num_features = args.features
        elif width * height > 800 * 600:
            num_features = 4000  # many more features for rotation survival
        else:
            num_features = 3000
        feature_tracker_config['num_features'] = num_features
        Parameters.kNumFeatures = num_features

        # --- Aggressive tracking robustness tuning ---
        # These parameters are tuned specifically for handheld phone video
        # where the user may turn around, causing large viewpoint changes.
        # The key insight: monocular SLAM loses tracking because during
        # rotation, features shift far from their predicted positions.
        # We widen search windows and lower failure thresholds.

        # 1. Wider search windows for feature matching (default: 7/15/3/5/3)
        #    During rotation, features can shift 20-30+ pixels between frames.
        Parameters.kMaxReprojectionDistanceFrame = 15          # stereo projection (was 7)
        Parameters.kMaxReprojectionDistanceFrameNonStereo = 30 # mono projection (was 15) ← KEY
        Parameters.kMaxReprojectionDistanceMap = 7             # local map search (was 3)
        Parameters.kMaxReprojectionDistanceMapReloc = 10       # reloc search (was 5)
        Parameters.kMaxReprojectionDistanceFuse = 7            # fuse radius (was 3)

        # 2. More permissive matching ratio tests (Lowe's test)
        #    Higher = accept more matches (at cost of some false positives)
        Parameters.kMatchRatioTestMap = 0.9                    # was 0.8
        Parameters.kMatchRatioTestFrameByProjection = 0.95     # was 0.9
        Parameters.kMatchRatioTest = 0.8                       # global ratio test (was 0.7)

        # 3. Minimum match thresholds — lowered from defaults but kept safe.
        #    Too low (< 15) causes g2o optimizer SIGTRAP crash with too few constraints.
        #    Too high means tracking gives up too easily during rotation.
        Parameters.kMinNumMatchedFeaturesSearchFrameByProjection = 15  # was 20, default too strict
        Parameters.kMinNumMatchedFeaturesSearchReferenceFrame = 12     # was 15, slightly relaxed

        # 4. Aggressive keyframe insertion (denser map = better tracking)
        #    During rotation, if we don't insert KFs fast enough,
        #    the local map becomes stale and matching fails.
        Parameters.kThNewKfRefRatioMonocular = 0.75            # was 0.9 ← much more frequent
        Parameters.kNumMinPointsForNewKf = 12                  # was 15, slightly relaxed

        # 5. Larger local map (more context for matching during turns)
        Parameters.kMaxNumOfKeyframesInLocalMap = 150          # was 80

        # 6. Relocalization: make it easier to recover when tracking IS lost
        Parameters.kMinNumMatchedFeaturesForRelocalization = 12  # was 15

        # 7. Pose optimization tolerance (accept more outliers)
        Parameters.kMaxOutliersRatioToAcceptPoseOptimization = 0.95  # was 0.9

        # 8. Motion model: ensure it's enabled for better pose prediction
        Parameters.kUseMotionModel = True
        Parameters.kUseSearchFrameByProjection = True

        print(f"  Tracking robustness: AGGRESSIVE tuning for handheld rotation")
        print(f"    Features: {num_features}, Search window: 30px, "
              f"Min matches: 15/12, KF ratio: 0.75")

        # Store back into config (some subsystems read from here)
        config.feature_tracker_config = feature_tracker_config
        config.loop_detection_config = loop_detection_config
        config.semantic_mapping_config = None

        print(f"  Feature tracker: {feature_tracker_config.get('name', 'ORB2')}")
        print(f"  Loop closing: {loop_detection_config.get('name', 'IBOW')}")
        print(f"  Num features: {num_features}")

        # Step 3: Initialize SLAM
        print("\n" + "=" * 60)
        print("STEP 3: Initializing SLAM")
        print("=" * 60)

        slam = Slam(
            camera,
            feature_tracker_config,
            loop_detection_config,
            None,  # no semantic mapping
            dataset.sensorType(),
            environment_type=dataset.environmentType(),
            config=config,
            headless=True,  # no GUI — offline processing
        )

        # Step 4: Process all frames
        print("\n" + "=" * 60)
        print("STEP 4: Processing frames (offline)")
        print("=" * 60)

        num_processed = 0
        num_lost = 0
        num_skipped = 0
        num_relocalize = 0
        video_idx = 0        # index into the video/dataset (may have gaps)
        slam_frame_id = 0    # sequential ID passed to SLAM (must be consecutive)
        blur_threshold = args.skip_blurry  # None if not set
        t_start = time.time()
        last_state = None

        # Per-frame tracking data for visualization (saved for tracked video)
        frame_tracking_data = []  # list of dicts per frame

        while dataset.is_ok:
            img = dataset.getImageColor(video_idx)
            if img is None:
                break  # no more frames

            timestamp = dataset.getTimestamp()
            if timestamp is None:
                timestamp = video_idx / fps

            # Ensure image matches expected camera dimensions.
            # This handles: auto-downscaling, rotation metadata mismatch,
            # and any case where the dataset returns a differently-sized frame.
            if img.shape[1] != width or img.shape[0] != height:
                img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)

            # Skip blurry frames if threshold is set
            if blur_threshold is not None:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
                laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
                if laplacian_var < blur_threshold:
                    num_skipped += 1
                    video_idx += 1
                    continue

            # Run SLAM tracking on this frame
            # IMPORTANT: slam_frame_id must be consecutive (SLAM asserts this)
            slam.track(img, None, None, slam_frame_id, timestamp)

            # Report progress
            state = slam.tracking.state
            if state == SlamState.OK:
                num_processed += 1
            elif state == SlamState.LOST:
                num_lost += 1
            elif state == SlamState.RELOCALIZE:
                num_relocalize += 1

            # Capture per-frame keypoints for tracked video visualization
            kps = np.empty((0, 2), dtype=np.float32)
            try:
                f_cur = slam.tracking.f_cur
                if f_cur is not None and f_cur.kps is not None:
                    kps = np.array(f_cur.kps, dtype=np.float32)
                    if kps.ndim == 1:
                        kps = kps.reshape(-1, 2)
            except (AttributeError, Exception):
                pass
            frame_tracking_data.append({
                "video_idx": video_idx,
                "state": state.name,
                "num_kps": len(kps),
                "kps": kps,
            })

            # Print state changes
            if state != last_state and last_state is not None:
                print(f"  Frame {video_idx:5d} (slam#{slam_frame_id}) | "
                      f"*** State changed: {last_state.name} → {state.name} ***")
            last_state = state

            if slam_frame_id % 50 == 0 or slam_frame_id < 10:
                elapsed = time.time() - t_start
                n_kf = slam.map.num_keyframes()
                n_pts = slam.map.num_points()
                fps_actual = (video_idx + 1) / elapsed if elapsed > 0 else 0
                skip_str = f" Skip: {num_skipped}" if num_skipped > 0 else ""
                print(f"  Frame {video_idx:5d} (slam#{slam_frame_id:4d}) | "
                      f"State: {state.name:12s} | "
                      f"KFs: {n_kf:4d} | Points: {n_pts:6d} | "
                      f"Speed: {fps_actual:.1f} fps{skip_str}")

            video_idx += 1
            slam_frame_id += 1

        total_time = time.time() - t_start
        total_video_frames = video_idx
        print(f"\n  Done! Processed {total_video_frames} video frames "
              f"({slam_frame_id} fed to SLAM) in {total_time:.1f}s "
              f"({total_video_frames / total_time:.1f} fps)")
        print(f"  Tracking OK: {num_processed}, Lost: {num_lost}, "
              f"Relocalize: {num_relocalize}, Skipped (blur): {num_skipped}")
        print(f"  Keyframes: {slam.map.num_keyframes()}, "
              f"Map points: {slam.map.num_points()}")
        if num_processed < slam_frame_id * 0.3:
            print()
            print("  ⚠️  WARNING: Less than 30% of frames were tracked successfully.")
            print("  Possible fixes:")
            print("    • Re-record with slower, steadier camera motion")
            print("    • Use --scale 0.5 to downscale (reduces blur impact)")
            print("    • Use --skip-blurry 20 to skip blurry frames")
            print("    • Ensure good lighting and textured surfaces")

        # Step 5: Extract results
        print("\n" + "=" * 60)
        print("STEP 5: Extracting results")
        print("=" * 60)

        # 5a. Get the final (optimized) camera trajectory
        poses, timestamps, ids = slam.get_final_trajectory()
        print(f"  Final trajectory: {len(poses)} poses")

        # Convert to numpy array for easy downstream use
        poses_np = np.array(poses)  # (N, 4, 4) camera-to-world transforms

        # 5b. Extract sparse 3D map points
        map_positions, map_colors = extract_map_points(slam)
        print(f"  Sparse map: {len(map_positions)} 3D points")

        # 5c. Filter outlier map points (removes "triangle into floor" artifacts)
        if len(map_positions) > 100:
            pts = np.array(map_positions)
            keep = np.ones(len(pts), dtype=bool)
            for ax in range(3):
                p2, p98 = np.percentile(pts[:, ax], [2, 98])
                iqr = p98 - p2
                margin = 2.0 * iqr
                keep &= (pts[:, ax] >= p2 - margin) & (pts[:, ax] <= p98 + margin)
            n_removed = int((~keep).sum())
            if n_removed > 0:
                map_positions = [map_positions[i] for i in range(len(map_positions)) if keep[i]]
                map_colors = [map_colors[i] for i in range(len(map_colors)) if keep[i]]
                print(f"  Outlier filter: removed {n_removed} extreme points, "
                      f"kept {len(map_positions)}")

        # Step 6: Save outputs
        print("\n" + "=" * 60)
        print("STEP 6: Saving outputs")
        print("=" * 60)

        # Trajectory in TUM format
        save_trajectory_tum(poses, timestamps,
                            os.path.join(output_dir, "trajectory_tum.txt"))

        # Sparse point cloud as PLY
        if len(map_positions) > 0:
            save_point_cloud_ply(map_positions, map_colors,
                                 os.path.join(output_dir, "sparse_map.ply"))

        # Numpy arrays for programmatic use in next pipeline steps
        np.save(os.path.join(output_dir, "poses.npy"), poses_np)
        np.save(os.path.join(output_dir, "timestamps.npy"), np.array(timestamps))
        np.save(os.path.join(output_dir, "map_points.npy"), map_positions)
        np.save(os.path.join(output_dir, "map_colors.npy"), map_colors)

        # 5c. Extract keyframe data for depth estimation / dense reconstruction
        keyframes = slam.map.get_keyframes()
        kf_list = sorted(keyframes, key=lambda kf: kf.id)
        kf_ids = np.array([kf.id for kf in kf_list], dtype=np.int64)
        kf_poses = np.array([kf.Twc() for kf in kf_list], dtype=np.float64)
        kf_timestamps = np.array([kf.timestamp for kf in kf_list], dtype=np.float64)
        print(f"  Keyframes: {len(kf_ids)} (IDs: {kf_ids[0]}..{kf_ids[-1]})" if len(kf_ids) > 0 else "  Keyframes: 0")

        # Save keyframe data
        np.save(os.path.join(output_dir, "keyframe_ids.npy"), kf_ids)
        np.save(os.path.join(output_dir, "keyframe_poses.npy"), kf_poses)
        np.save(os.path.join(output_dir, "keyframe_timestamps.npy"), kf_timestamps)

        # Save per-frame tracking data (keypoints + state) for tracked video
        tracking_video_idxs = np.array([d["video_idx"] for d in frame_tracking_data])
        tracking_states = np.array([d["state"] for d in frame_tracking_data])
        tracking_num_kps = np.array([d["num_kps"] for d in frame_tracking_data])
        # Keypoints are variable-length, so store as object array
        tracking_kps = np.empty(len(frame_tracking_data), dtype=object)
        for i, d in enumerate(frame_tracking_data):
            tracking_kps[i] = d["kps"]
        np.savez(
            os.path.join(output_dir, "tracking_data.npz"),
            video_idxs=tracking_video_idxs,
            states=tracking_states,
            num_kps=tracking_num_kps,
            kps=tracking_kps,
        )
        print(f"  Numpy arrays + tracking data + keyframe data saved to {output_dir}/")

        # Save a summary
        summary = {
            "video": args.video or args.images,
            "num_frames_total": total_video_frames,
            "num_frames_fed_to_slam": slam_frame_id,
            "num_frames_tracked": num_processed,
            "num_frames_lost": num_lost,
            "num_frames_relocalize": num_relocalize,
            "num_frames_skipped_blur": num_skipped,
            "scale_factor": scale,
            "num_keyframes": len(kf_ids),
            "num_map_points": len(map_positions),
            "num_trajectory_poses": len(poses),
            "processing_time_sec": round(total_time, 2),
            "processing_fps": round(total_video_frames / total_time, 2),
            "camera": {
                "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                "width": width, "height": height,
            },
        }
        summary_path = os.path.join(output_dir, "summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"  Summary saved to: {summary_path}")

        # Done
        print("\n" + "=" * 60)
        print("SLAM COMPLETE!")
        print("=" * 60)
        print(f"\nSLAM output files in: {output_dir}/")
        print(f"  trajectory_tum.txt  - Camera poses (TUM format)")
        print(f"  sparse_map.ply      - 3D point cloud (open in MeshLab/CloudCompare)")
        print(f"  poses.npy           - Poses as Nx4x4 numpy array")
        print(f"  map_points.npy      - Map points as Mx3 numpy array")
        print(f"  map_colors.npy      - Point colors as Mx3 numpy array")
        print(f"  summary.json        - Run statistics")
        print()
        print("Continuing to full pipeline (depth → dense → proximity → viz)...")
        print()

    finally:
        # Clean up — follow pySLAM's shutdown order
        os.chdir(original_cwd)
        try:
            slam.quit()
            time.sleep(0.5)
            LoggerQueue.stop_all_instances()
            time.sleep(1.0)
        except Exception:
            pass


# endregion
# region Auto-versioning

def next_version_dir(base_dir):
    """
    Given a base directory (e.g. 'results'), find existing v* subdirectories
    and return the path for the next version (e.g. 'results/v3').

    If the base directory doesn't exist or has no v* subdirs, starts at v1.
    """
    base_dir = os.path.abspath(base_dir)
    os.makedirs(base_dir, exist_ok=True)

    existing = []
    for entry in os.listdir(base_dir):
        if entry.startswith("v") and entry[1:].isdigit():
            existing.append(int(entry[1:]))

    next_num = max(existing) + 1 if existing else 1
    return os.path.join(base_dir, f"v{next_num}")


# endregion
# region CLI

def main():
    parser = argparse.ArgumentParser(
        description="Offline Monocular SLAM — Extract camera poses + sparse 3D map",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --video recording.mp4
  python main.py --video recording.mp4 --fx 500 --fy 500 --cx 320 --cy 240
  python main.py --video recording.mp4 --output my_results/
        """,
    )

    # Input source (auto-discovered from data/ if not specified)
    input_group = parser.add_mutually_exclusive_group(required=False)
    input_group.add_argument("--video", type=str, help="Path to input video file (auto: first video in data/)")
    input_group.add_argument("--images", type=str, help="Path to image folder")

    # Camera intrinsics (optional — auto-detected from video if not provided)
    parser.add_argument("--fx", type=float, default=None, help="Focal length x (pixels)")
    parser.add_argument("--fy", type=float, default=None, help="Focal length y (pixels)")
    parser.add_argument("--cx", type=float, default=None, help="Principal point x (pixels)")
    parser.add_argument("--cy", type=float, default=None, help="Principal point y (pixels)")
    parser.add_argument("--width", type=int, default=None, help="Image width")
    parser.add_argument("--height", type=int, default=None, help="Image height")
    parser.add_argument("--fps", type=float, default=30.0, help="FPS for image folder input")

    # Processing options
    parser.add_argument("--scale", type=float, default=None,
                        help="Downscale factor (e.g. 0.5 = half resolution)")
    parser.add_argument("--features", type=int, default=None,
                        help="Number of ORB features per frame (default: auto based on resolution)")
    parser.add_argument("--skip-blurry", type=float, default=None, metavar="THRESHOLD",
                        help="Skip frames with laplacian variance below THRESHOLD "
                             "(try 15-30; lower = keep more frames)")

    # Output
    parser.add_argument("--output", type=str, default="results",
                        help="Output directory (default: results/)")

    # Image pattern for folder input
    parser.add_argument("--pattern", type=str, default="*.png",
                        help="Glob pattern for image folder (default: *.png)")

    # Pipeline control
    parser.add_argument("--slam-only", action="store_true",
                        help="Run SLAM only, don't continue to depth/dense/proximity/viz")
    parser.add_argument("--no-dense", action="store_true",
                        help="Skip dense reconstruction step")
    parser.add_argument("--no-proximity", action="store_true",
                        help="Skip proximity analysis step")
    parser.add_argument("--no-viewer", action="store_true",
                        help="Skip 3D map viewer step")
    parser.add_argument("--no-semantics", action="store_true",
                        help="Skip semantic segmentation and navigation metrics steps")

    # Evaluation (ground truth comparison)
    parser.add_argument("--ground-truth", nargs="+", type=str, default=None,
                        help="Ground truth distances for evaluation (e.g., 6ft5in 3ft2in 1.956m)")
    parser.add_argument("--labels", nargs="+", type=str, default=None,
                        help="Labels for each ground truth wall (e.g., 'far wall' 'fridge')")

    args = parser.parse_args()

    # Detect subprocess mode: parent pipeline spawns us with _SLAM_SUBPROCESS=1
    # to isolate C++ crashes. In this mode, run SLAM directly (no retry/subprocess).
    is_slam_subprocess = os.environ.get("_SLAM_SUBPROCESS") == "1"

    # Auto-discover video from data/ if neither --video nor --images specified
    if args.video is None and args.images is None:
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
            print(f"ERROR: Multiple videos found in data/. Specify one with --video:")
            for v in sorted(found):
                print(f"  {v}")
            sys.exit(1)
        else:
            print("ERROR: No video found in data/ and no --video or --images specified.")
            print("Place a video file in data/ or use: python main.py --video path/to/video.mp4")
            sys.exit(1)

    # Validate input
    if args.video and not os.path.isfile(args.video):
        print(f"ERROR: Video file not found: {args.video}")
        sys.exit(1)
    if args.images and not os.path.isdir(args.images):
        print(f"ERROR: Image folder not found: {args.images}")
        sys.exit(1)

    # Auto-version: create results/v1, results/v2, etc.
    # Skip when running as SLAM subprocess (parent already set the output dir)
    if not is_slam_subprocess:
        args.output = next_version_dir(args.output)
    print(f"Output directory: {args.output}")

    # If running as SLAM subprocess, run SLAM directly and exit.
    # This isolates the C++ SLAM code in its own process — if g2o crashes
    # (SIGTRAP), only this subprocess dies, not the parent pipeline.
    if is_slam_subprocess:
        exit_code = 0
        try:
            run_slam_offline(args)
        except Exception as e:
            print(f"\n❌ SLAM failed with exception: {e}")
            import traceback
            traceback.print_exc()
            exit_code = 1
        if args.slam_only:
            print("\n--slam-only specified. Stopping after SLAM.")
        # Force exit to kill lingering C++ threads from pySLAM
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            os.close(2)
        except Exception:
            pass
        os._exit(exit_code)

    # Step 1: SLAM (with automatic retry on poor tracking or crash)
    # SLAM has non-deterministic elements — sometimes tracking fails at
    # the same video section purely due to randomness in initialization,
    # keyframe selection, and local optimization ordering.
    # We also run SLAM as a subprocess so that C++ crashes (SIGTRAP from
    # g2o optimizer, segfaults, etc.) don't kill the parent pipeline.
    max_attempts = 3
    slam_succeeded = False
    for attempt in range(1, max_attempts + 1):
        if attempt > 1:
            print(f"\n{'=' * 60}")
            print(f"SLAM RETRY (attempt {attempt}/{max_attempts})")
            print(f"{'=' * 60}")
            # Re-create output dir for this attempt
            import shutil
            if os.path.isdir(args.output):
                shutil.rmtree(args.output)
            os.makedirs(args.output, exist_ok=True)

        # Run SLAM as a subprocess so C++ crashes are survivable
        import subprocess
        script_dir = os.path.dirname(os.path.abspath(__file__))
        slam_cmd = [
            sys.executable, os.path.join(script_dir, "main.py"),
            "--slam-only",
            "--output", args.output,
        ]
        if args.video:
            slam_cmd.extend(["--video", args.video])
        if args.images:
            slam_cmd.extend(["--images", args.images])
        if args.fx:
            slam_cmd.extend(["--fx", str(args.fx)])
        if args.fy:
            slam_cmd.extend(["--fy", str(args.fy)])
        if args.cx:
            slam_cmd.extend(["--cx", str(args.cx)])
        if args.cy:
            slam_cmd.extend(["--cy", str(args.cy)])
        if args.width:
            slam_cmd.extend(["--width", str(args.width)])
        if args.height:
            slam_cmd.extend(["--height", str(args.height)])
        if args.scale:
            slam_cmd.extend(["--scale", str(args.scale)])
        if args.features:
            slam_cmd.extend(["--features", str(args.features)])
        if args.skip_blurry:
            slam_cmd.extend(["--skip-blurry", str(args.skip_blurry)])

        # Pass special env var so the subprocess knows it IS the SLAM worker
        # (prevents infinite recursion — worker calls run_slam_offline directly)
        env = os.environ.copy()
        env["_SLAM_SUBPROCESS"] = "1"

        print(f"\n  Launching SLAM subprocess (attempt {attempt}/{max_attempts})...")
        result = subprocess.run(slam_cmd, cwd=script_dir, env=env)

        if result.returncode != 0:
            # Process crashed (SIGTRAP=133 on macOS, SEGFAULT=139, etc.)
            sig = result.returncode
            if sig < 0:
                sig_name = {-5: "SIGTRAP", -6: "SIGABRT", -11: "SIGSEGV"}.get(sig, f"signal {-sig}")
            else:
                sig_name = {133: "SIGTRAP", 134: "SIGABRT", 139: "SIGSEGV"}.get(sig, f"exit code {sig}")
            print(f"\n  ⚠️  SLAM crashed ({sig_name}, code {result.returncode})")
            if attempt < max_attempts:
                print(f"     Retrying ({attempt}/{max_attempts})...")
                continue
            else:
                print(f"     All {max_attempts} attempts failed. Aborting.")
                sys.exit(1)

        # Check tracking quality from summary
        summary_path = os.path.join(args.output, "summary.json")
        if os.path.isfile(summary_path):
            with open(summary_path) as f:
                summary = json.load(f)
            tracked = summary.get("num_frames_tracked", 0)
            total = summary.get("num_frames_fed_to_slam", 1)
            ratio = tracked / total if total > 0 else 0
            if ratio >= 0.7 or attempt == max_attempts:
                if ratio < 0.7:
                    print(f"\n⚠️  Tracking still poor after {max_attempts} attempts "
                          f"({ratio:.0%} tracked). Proceeding anyway.")
                else:
                    if attempt > 1:
                        print(f"\n✅ Tracking succeeded on attempt {attempt} "
                              f"({ratio:.0%} tracked)")
                slam_succeeded = True
                break
            else:
                print(f"\n⚠️  Poor tracking: {tracked}/{total} ({ratio:.0%}). "
                      f"Retrying ({attempt}/{max_attempts})...")
        else:
            print(f"\n⚠️  No summary.json found — SLAM may have crashed silently")
            if attempt < max_attempts:
                continue
            slam_succeeded = True  # proceed anyway
            break

    if args.slam_only:
        print("\n--slam-only specified. Stopping after SLAM.")
        return

    # Continue full pipeline
    run_full_pipeline(args.output, skip_dense=args.no_dense,
                      skip_proximity=args.no_proximity,
                      skip_viewer=args.no_viewer,
                      skip_semantics=args.no_semantics,
                      ground_truth=args.ground_truth,
                      gt_labels=args.labels)


def run_full_pipeline(output_dir, skip_dense=False, skip_proximity=False,
                      skip_viewer=False, skip_semantics=False,
                      ground_truth=None, gt_labels=None):
    """
    Run the full pipeline after SLAM:
      depth → dense → semantic → proximity → nav metrics → visualize → map viewer → replay → evaluation.
    Each step is run via subprocess so it works even if SLAM modified sys.path/globals.
    """
    import subprocess

    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.abspath(output_dir)

    steps = []

    # Step 2: Depth estimation
    steps.append(("Depth Estimation", [
        sys.executable, os.path.join(script_dir, "depth_estimation.py"),
        "--results", output_dir,
    ]))

    # Step 3: Dense reconstruction
    if not skip_dense:
        steps.append(("Dense Reconstruction", [
            sys.executable, os.path.join(script_dir, "dense_reconstruction.py"),
            "--results", output_dir,
        ]))

    # Step 4: Semantic segmentation (object/furniture detection)
    if not skip_semantics:
        sem_script = os.path.join(script_dir, "semantic_segmentation.py")
        if os.path.isfile(sem_script):
            steps.append(("Semantic Segmentation", [
                sys.executable, sem_script,
                "--results", output_dir,
            ]))

    # Step 5: Proximity analysis
    if not skip_proximity:
        steps.append(("Proximity Analysis", [
            sys.executable, os.path.join(script_dir, "proximity_analysis.py"),
            "--results", output_dir,
        ]))

    # Step 6: Navigation metrics (fuses all prior data)
    if not skip_semantics:
        nav_script = os.path.join(script_dir, "navigation_metrics.py")
        if os.path.isfile(nav_script):
            steps.append(("Navigation Metrics", [
                sys.executable, nav_script,
                "--results", output_dir,
            ]))

    # Step 7: Visualization
    steps.append(("Visualization", [
        sys.executable, os.path.join(script_dir, "visualize.py"),
        "--results", output_dir,
    ]))

    # Step 8: 3D Map Viewer (non-interactive when auto-running)
    if not skip_viewer:
        steps.append(("3D Map Viewer", [
            sys.executable, os.path.join(script_dir, "map_viewer.py"),
            "--results", output_dir,
            "--no-interactive",
        ]))

    # Step 9: SLAM Replay Video (side-by-side original + 3D map)
    replay_script = os.path.join(script_dir, "slam_replay.py")
    if os.path.isfile(replay_script):
        steps.append(("SLAM Replay Video", [
            sys.executable, replay_script,
            "--results", output_dir,
        ]))

    # Step 10: Science Fair Evaluation (always runs — ground truth optional)
    eval_script = os.path.join(script_dir, "science_fair_evaluation.py")
    if os.path.isfile(eval_script):
        eval_cmd = [sys.executable, eval_script, "--results", output_dir]
        if ground_truth:
            eval_cmd += ["--ground-truth"] + ground_truth
        if gt_labels:
            eval_cmd += ["--labels"] + gt_labels
        steps.append(("Science Fair Evaluation", eval_cmd))

    # Step 11: Science Fair Graphs (generates all visualizations)
    graphs_script = os.path.join(script_dir, "science_fair_graphs.py")
    if os.path.isfile(graphs_script):
        graphs_cmd = [sys.executable, graphs_script, "--results", output_dir]
        if ground_truth:
            graphs_cmd += ["--ground-truth"] + ground_truth
        if gt_labels:
            graphs_cmd += ["--labels"] + gt_labels
        steps.append(("Science Fair Graphs", graphs_cmd))

    for step_name, cmd in steps:
        print("\n" + "=" * 60)
        print(f"PIPELINE: {step_name}")
        print("=" * 60)
        try:
            result = subprocess.run(cmd, cwd=script_dir)
            if result.returncode != 0:
                print(f"\n⚠️  {step_name} exited with code {result.returncode}")
                print(f"   Continuing to next step...")
        except Exception as e:
            print(f"\n⚠️  {step_name} failed: {e}")
            print(f"   Continuing to next step...")

    print("\n" + "=" * 60)
    print("FULL PIPELINE COMPLETE!")
    print("=" * 60)
    print(f"\nAll outputs in: {output_dir}/")
    print(f"  poses.npy / map_points.npy    — SLAM results")
    print(f"  depth/                         — Depth maps")
    print(f"  dense/                         — Dense 3D reconstruction")
    print(f"  semantics/                     — Object detection & segmentation")
    print(f"  proximity/                     — Distance measurements")
    print(f"  navigation/                    — Navigation metrics & safety scores")
    print(f"  trajectory_plot.png            — Camera trajectory visualization")
    print(f"  map_viewer.png                 — 3D map with camera frustums")
    print(f"  slam_replay/                   — Side-by-side replay video")
    print(f"  evaluation/                    — Science fair evaluation report")
    print(f"  evaluation/graphs/             — Science fair graphs (10 figures)")
    print()

    # Force exit — the parent process may have imported some C++ libs
    # indirectly, and subprocesses may leave zombie resources.
    # os._exit() is the safest way to ensure clean shutdown.
    print("Exiting (cleaning up lingering C++ threads)...")
    sys.stdout.flush()
    sys.stderr.flush()
    # Close stderr to suppress resource_tracker warnings from child process
    try:
        os.close(2)
    except Exception:
        pass
    os._exit(0)


if __name__ == "__main__":
    main()
