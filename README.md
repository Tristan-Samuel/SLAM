# Monocular SLAM Pipeline — ISEF Project

Offline monocular visual SLAM pipeline that processes a phone video and produces:
- **Camera trajectory** (position + orientation for each frame)
- **Sparse 3D point cloud** of the environment
- **Per-keyframe metric depth maps** (Depth Anything V2, RANSAC-aligned to SLAM scale)
- **Dense 3D mesh + point cloud** (Confidence-weighted TSDF fusion with geometric consistency)
- **Semantic object & furniture recognition** (YOLO v8 + DeepLabV3 detection, 3D object inventory)
- **Proximity measurements** — distance to detected walls, floor, ceiling, and obstacles per frame
- **Autonomous navigation metrics** — per-frame traversability score, zone safety grid, navigation grade
- **Side-by-side SLAM replay** video with synchronized 3D map view
- **Real-time streaming** — Flask MJPEG server with YOLO detection, depth-based floor/wall coloring, and BEV floor danger map
- **Semantic-colored 3D map** — walls (steel blue), floor (brown), ceiling (gray), furniture markers (orange/red)

Built on [pySLAM](https://github.com/luigifreda/pyslam) with ORB2 features, iBoW loop closing, g2o graph optimization, Depth Anything V2 for metric depth, and PyTorch-based semantic recognition.

## Quick Start

```bash
# Activate the pySLAM environment
source ~/.python/venvs/pyslam/bin/activate

# Place your video (.mp4, .mov, etc.) in data/ and run:
python main.py                   # runs FULL pipeline automatically → results/vN

# That's it! main.py auto-continues through all 9 steps:
#   1. SLAM (poses + sparse map)
#   2. Depth estimation (Depth Anything V2 on keyframes)
#   3. Dense reconstruction (TSDF mesh + point cloud)
#   4. Semantic segmentation (YOLO object detection + DeepLabV3 pixel segmentation)
#   5. Proximity analysis (surfaces + distances + semantic labels)
#   6. Navigation metrics (traversability scoring + zone safety)
#   7. Visualization (trajectory plot + tracked video)
#   8. 3D Map Viewer (camera frustums + trajectory + points screenshot)
#   9. SLAM Replay (side-by-side original video + 3D map video)
```

Each run of `main.py` automatically creates a new versioned subdirectory (`results/v1`, `results/v2`, …).

### Run individual steps separately

If you want to re-run a specific step (e.g. with different settings), each script works standalone:

```bash
python depth_estimation.py --results results/v1             # re-run depth with new settings
python dense_reconstruction.py --results results/v1         # re-run dense reconstruction
python semantic_segmentation.py --results results/v1        # re-run semantic detection (YOLO default)
python semantic_segmentation.py --results results/v1 --legacy # use FasterRCNN instead of YOLO
python proximity_analysis.py --results results/v1           # re-run proximity analysis
python navigation_metrics.py --results results/v1           # re-run navigation scoring
python visualize.py --results results/v1                    # re-run visualization
python map_viewer.py --results results/v1                   # interactive 3D viewer
python slam_replay.py --results results/v1                  # re-render replay video
```

All scripts auto-detect the latest `vN` when given a base directory like `results`.

All defaults are tuned for indoor room scans — no extra arguments needed:

| Script | Defaults | What it does |
|---|---|---|
| `main.py` | Auto-detect video, auto-downscale to ≤960px, 4000 ORB features, auto-guess intrinsics | SLAM → poses + sparse map, then auto-continues full pipeline |
| `depth_estimation.py` | `vitb` encoder, 10m max depth, all keyframes, RANSAC scale-aligned | Metric depth on each keyframe |
| `dense_reconstruction.py` | 2cm voxel TSDF, confidence-weighted, geometric consistency filter | Dense 3D mesh + point cloud |
| `semantic_segmentation.py` | YOLOv8x detector, DeepLabV3, 0.4 confidence, 0.5m merge radius | Object detection + pixel segmentation + 3D object map |
| `proximity_analysis.py` | 6 planes max, DBSCAN obstacles, depth-based clearance, semantic enrichment | Surfaces + per-frame distances + labeled obstacles |
| `navigation_metrics.py` | 7 metric channels, zone grid, A–F grading | Per-frame traversability + zone safety + navigation report |
| `map_viewer.py` | Blue frustums every 3rd keyframe, dark background, red trajectory | ORB-SLAM3-style 3D map view |
| `slam_replay.py` | 30 fps, 600px map panel | Side-by-side original + synchronized 3D map video |

Output is auto-versioned. Override the base folder with `--output`:

```bash
python main.py                       # → results/v1, results/v2, results/v3, …
python main.py --output experiments  # → experiments/v1, experiments/v2, …
```

### Common Options

```bash
# Pipeline control
python main.py --slam-only                                   # SLAM only, skip rest
python main.py --no-dense                                    # skip dense reconstruction
python main.py --no-proximity                                # skip proximity analysis
python main.py --no-semantics                                # skip semantic + navigation steps
python main.py --no-viewer                                   # skip 3D map viewer

# SLAM options
python main.py --video data/video3.mp4                      # specific video
python main.py --video data/video3.mp4 --fx 500 --fy 500   # known intrinsics
python main.py --features 4000                               # more features (slower)
python main.py --skip-blurry 20                              # skip blurry frames

# Depth estimation options (pass the versioned path printed by main.py)
python depth_estimation.py --results results/v1 --encoder vitl    # best quality
python depth_estimation.py --results results/v1 --encoder vits    # fastest
python depth_estimation.py --results results/v1 --max-depth 5     # close-range
python depth_estimation.py --results results/v1 --every-n 2       # every 2nd keyframe
python depth_estimation.py --results results/v1 --all-frames      # all tracked frames
python depth_estimation.py --results results/v1 --no-align        # skip scale alignment

# Dense reconstruction options
python dense_reconstruction.py --results results/v1 --voxel-size 0.01  # finer detail
python dense_reconstruction.py --results results/v1 --voxel-size 0.05  # coarser/faster
python dense_reconstruction.py --results results/v1 --no-mesh          # point cloud only
python dense_reconstruction.py --results results/v1 --no-filter        # skip consistency filter

# Semantic segmentation options
python semantic_segmentation.py --results results/v1 --confidence 0.3  # more detections (lower threshold)
python semantic_segmentation.py --results results/v1 --confidence 0.6  # fewer, higher-quality detections
python semantic_segmentation.py --results results/v1 --every-n 3       # every 3rd keyframe (faster)
python semantic_segmentation.py --results results/v1 --merge-radius 1  # larger dedup radius
python semantic_segmentation.py --results results/v1 --legacy          # use FasterRCNN instead of YOLO

# Proximity analysis options
python proximity_analysis.py --results results/v1 --max-planes 8       # more planes
python proximity_analysis.py --results results/v1 --sparse-only        # use sparse map only

# Visualization options
python visualize.py --results results/v1 --trajectory-only   # just the plot (fast)
python visualize.py --results results/v1 --max-frames 100    # test with few frames

# 3D Map Viewer options
python map_viewer.py --results results/v1                     # interactive viewer + screenshot
python map_viewer.py --results results/v1 --no-interactive    # save screenshot only
python map_viewer.py --results results/v1 --every-n 1         # frustum at every keyframe
python map_viewer.py --results results/v1 --frustum-scale 0.15  # larger frustums

# SLAM Replay options
python slam_replay.py --results results/v1                    # default 30fps replay
python slam_replay.py --results results/v1 --fps 15           # slower playback
python slam_replay.py --results results/v1 --map-size 800     # larger 3D panel
```

### Real-time Streaming

The real-time streaming server runs YOLO + depth estimation on a live camera feed and displays
a side-by-side view: annotated video (left) + bird's-eye floor danger map (right).

```bash
# Webcam (default)
python realtime_stream.py

# Phone camera (DroidCam, IP Webcam, etc.)
python realtime_stream.py --source "http://192.168.1.10:4747/video"

# Video file (loops automatically)
python realtime_stream.py --source data/test.mp4

# With visual odometry for accumulated 3D point cloud
python realtime_stream.py --source 0 --enable-vo

# Skip depth estimation for maximum FPS
python realtime_stream.py --source 0 --no-depth

# Custom resolution + port
python realtime_stream.py --source 0 --width 1280 --height 720 --port 8080

# All options
python realtime_stream.py --source 0 --confidence 0.3 --jpeg-quality 80 \
  --map-save my_map.npz --enable-vo --map3d-save my_3d.npz
```

Open `http://localhost:5000` in any browser (phone or computer) to view the stream.

| Endpoint | Description |
|----------|-------------|
| `/`          | Full-screen MJPEG viewer page |
| `/stream`    | Raw MJPEG stream (embed in `<img>` tags) |
| `/status`    | JSON: fps, frame_count, detections, map_cells_explored |
| `/map.png`   | BEV semantic danger map snapshot (PNG) |
| `/map3d.png` | Top-down 3D point cloud view (requires `--enable-vo`) |

The BEV floor map uses 4 danger levels:
- **Green** = safe floor
- **Yellow** = wall / structural obstacle nearby
- **Orange** = furniture detected by YOLO
- **Red** = person or moving object

The semantic map auto-saves to `semantic_map.npz` every 30 frames and loads it on restart,
so your map accumulates across sessions.

## Pipeline Overview

```
                        ┌──────────────────────────────┐
  Video ──────────────► │  1. main.py (SLAM)           │
                        │  ORB2 features + iBoW loop   │
                        │  closing + g2o optimization   │
                        └──────────┬───────────────────┘
                                   │  (auto-continues ▼)
                    poses.npy, keyframe_ids.npy,
                    keyframe_poses.npy, map_points.npy
                                   │
                        ┌──────────▼───────────────────┐
  Video ──────────────► │  2. depth_estimation.py      │
                        │  Depth Anything V2 (metric)  │
                        │  RANSAC scale+shift alignment│
                        │  Global scale consistency    │
                        └──────────┬───────────────────┘
                                   │
                         depth/*.npy (per-keyframe
                         metric depth maps in meters)
                         depth/alignment_stats.json
                                   │
                        ┌──────────▼───────────────────┐
  Video ──────────────► │  3. dense_reconstruction.py  │
                        │  Pose quality scoring        │
                        │  Confidence-weighted TSDF    │
                        │  Geometric consistency filter│
                        │  Small component removal     │
                        └──────────┬───────────────────┘
                                   │
                         dense/dense_mesh.ply
                         dense/dense_pointcloud.ply
                                   │
                        ┌──────────▼───────────────────┐
  Video + depth ──────► │  4. semantic_segmentation.py │
                        │  YOLOv8x object detection    │
                        │  DeepLabV3 pixel segmentation│
                        │  3D back-projection + merge  │
                        └──────────┬───────────────────┘
                                   │
                         semantics/object_map_3d.json
                         semantics/object_inventory.json
                                   │
                        ┌──────────▼───────────────────┐
                        │  5. proximity_analysis.py    │
                        │  RANSAC plane detection      │
                        │  DBSCAN obstacle clustering  │
                        │  Semantic obstacle labeling  │
                        │  Per-frame distance to walls │
                        └──────────┬───────────────────┘
                                   │
                         proximity/distances.json
                         proximity/planes.json
                         proximity/obstacles.json (+ semantic labels)
                                   │
                        ┌──────────▼───────────────────┐
                        │  6. navigation_metrics.py    │
                        │  Traversability scoring      │
                        │  Zone safety grid analysis   │
                        │  Navigation grade (A–F)      │
                        └──────────┬───────────────────┘
                                   │
                         navigation/nav_metrics.json
                         navigation/nav_timeline.png
                         navigation/nav_overhead_map.png
                                   │
                        ┌──────────▼───────────────────┐
                        │  7. visualize.py             │
                        │  Trajectory plot + tracked   │
                        │  video + sparse map PLY      │
                        └──────────┬───────────────────┘
                                   │
                        ┌──────────▼───────────────────┐
                        │  8. map_viewer.py            │
                        │  3D viewer with camera       │
                        │  frustums + trajectory +     │
                        │  sparse points (ORB-SLAM3    │
                        │  style visualization)        │
                        └──────────┬───────────────────┘
                                   │
                        ┌──────────▼───────────────────┐
                        │  9. slam_replay.py           │
                        │  Side-by-side replay video   │
                        │  Original + synchronized 3D  │
                        │  map view with trajectory    │
                        └──────────────────────────────┘
```

Each step reads the video file independently (for color frames) plus the outputs of the previous step. Re-running depth estimation with different settings and then re-running dense reconstruction will update the final 3D model. Semantic segmentation enriches proximity analysis with object labels, and navigation metrics fuse all prior data into a single traversability score.

## Output Files

### SLAM (`main.py`)

| File | Description |
|------|-------------|
| `trajectory_tum.txt` | Camera poses in TUM format (timestamp tx ty tz qx qy qz qw) |
| `sparse_map.ply` | Colored sparse 3D point cloud (viewable in MeshLab / CloudCompare) |
| `poses.npy` | All tracked frame poses as Nx4×4 numpy arrays (camera-to-world) |
| `keyframe_ids.npy` | Video frame indices that are SLAM keyframes |
| `keyframe_poses.npy` | Keyframe poses as Kx4×4 numpy arrays |
| `keyframe_timestamps.npy` | Keyframe timestamps |
| `map_points.npy` | 3D point positions as Mx3 numpy array |
| `map_colors.npy` | Point colors as Mx3 uint8 numpy array |
| `tracking_data.npz` | Per-frame tracking state + keypoints (for visualization) |
| `summary.json` | Run statistics (frames, keyframes, points, timing) |

### Depth Estimation (`depth_estimation.py`)

| File | Description |
|------|-------------|
| `depth/depth_XXXXXX.npy` | RANSAC-aligned metric depth per keyframe (float32, meters) |
| `depth/depth_XXXXXX.png` | Colorized depth visualization |
| `depth/depth_poses.npy` | 4×4 Twc poses for each depth map |
| `depth/alignment_stats.json` | Per-frame RANSAC alignment quality (scale, shift, confidence) |
| `depth/manifest.json` | Frame indices, encoder, processing metadata |

### Dense Reconstruction (`dense_reconstruction.py`)

| File | Description |
|------|-------------|
| `dense/dense_mesh.ply` | Confidence-weighted TSDF triangle mesh (open in MeshLab) |
| `dense/dense_pointcloud.ply` | Dense colored point cloud |
| `dense/dense_summary.json` | Reconstruction statistics (vertices, triangles, confidence, timing) |

### Semantic Segmentation (`semantic_segmentation.py`)

| File | Description |
|------|-------------|
| `semantics/detections.json` | Per-keyframe 2D bounding boxes with class labels + confidence |
| `semantics/object_map_3d.json` | Deduplicated 3D object map with world-space positions |
| `semantics/object_inventory.json` | Scene object inventory with risk levels + navigation types |
| `semantics/segmentation_stats.json` | Per-keyframe pixel-wise class distribution |
| `semantics/semantic_summary.json` | Overall statistics (object counts, risk summary) |
| `semantics/annotated_frames/` | Keyframes with detection bounding boxes overlaid |
| `semantics/semantic_masks/` | Per-keyframe pixel-level semantic segmentation masks |

### Proximity Analysis (`proximity_analysis.py`)

| File | Description |
|------|-------------|
| `proximity/planes.json` | Detected structural planes (normal, label, area, center) |
| `proximity/obstacles.json` | Obstacle clusters with semantic labels, risk levels, extents |
| `proximity/distances.npy` | Per-frame distance matrix (frames × surfaces) |
| `proximity/distances.json` | Statistics + labels for all distance channels |
| `proximity/nearest_surface.npy` | Minimum distance to any structural surface per frame |
| `proximity/smoothed_cloud.ply` | Plane-snapped point cloud |
| `proximity/smoothed_mesh.ply` | Poisson-reconstructed mesh from smoothed cloud |
| `proximity/proximity_plot.png` | Distance over time visualization |
| `proximity/point_type_colors.npy` | Per-point semantic colors (wall=blue, floor=brown, ceiling=gray) |

### Navigation Metrics (`navigation_metrics.py`)

| File | Description |
|------|-------------|
| `navigation/nav_metrics.npy` | Per-frame metric array (Nx7: traversability, wall, obstacle, semantic risk, depth clearance, smoothness, forward clearance) |
| `navigation/nav_metrics.json` | Summary statistics, navigation grade (A–F), critical episodes |
| `navigation/nav_timeline.png` | Traversability score over time plot |
| `navigation/nav_overhead_map.png` | Top-down zone safety heat map |
| `navigation/zone_safety.json` | Spatial zone grid with safety ratings |
| `navigation/frame_details.json` | Per-frame metric breakdown (sampled every 10 frames) |

### Visualization (`visualize.py`)

| File | Description |
|------|-------------|
| `trajectory_plot.png` | Top-down + side-view camera path plot |
| `sparse_map_comparison.png` | Side-by-side sparse map views |
| `sparse_map_with_trajectory.ply` | Sparse map + trajectory as colored PLY |
| `tracked_video.mp4` | Original video with tracked features overlaid |

### 3D Map Viewer (`map_viewer.py`)

| File | Description |
|------|-------------|
| `map_viewer.png` | Screenshot of 3D scene with frustums, trajectory, and map points |

### SLAM Replay (`slam_replay.py`)

| File | Description |
|------|-------------|
| `slam_replay.mp4` | Side-by-side video: original footage + synchronized 3D map view |

## Installation

### Prerequisites
- macOS (tested on Apple Silicon / Sequoia)
- Python 3.11
- Homebrew

### Setup

1. **Clone pySLAM** (already done in `~/Documents/dev/pyslam_build/`):
   ```bash
   git clone --recursive https://github.com/luigifreda/pyslam.git ~/Documents/dev/pyslam_build
   ```

2. **Install pySLAM**:
   ```bash
   cd ~/Documents/dev/pyslam_build
   /bin/bash ./install_all.sh
   ```

3. **Build the C++ core** (if not already built by install):
   ```bash
   cd ~/Documents/dev/pyslam_build
   source ~/.python/venvs/pyslam/bin/activate
   cd pyslam/slam/cpp && /bin/bash build.sh
   ```

4. **Fix TensorFlow segfault** (macOS-specific):
   ```bash
   source ~/.python/venvs/pyslam/bin/activate
   pip uninstall tensorflow tensorflow-macos -y
   ```
   This only affects unused TF-based feature extractors (geodesc, delf, etc.).
   ORB2 features (our default) don't need TensorFlow.

### Dependencies

The pipeline uses these key libraries (all installed in the pySLAM venv):

| Library | Version | Purpose |
|---|---|---|
| PyTorch | 2.8+ | Depth estimation + semantic models (MPS/CUDA/CPU) |
| torchvision | 0.23+ | FasterRCNN, DeepLabV3 pretrained models |
| Open3D | 0.19+ | TSDF fusion, point cloud ops, mesh reconstruction |
| OpenCV | 4.13+ | Video I/O, image processing, visualization |
| NumPy | 1.x/2.x | Array operations throughout |
| Matplotlib | 3.x | Trajectory plots, navigation timelines |

## Camera Calibration

If you don't provide camera intrinsics, the pipeline estimates them from the video resolution:
- `fx = fy = 0.8 × max(width, height)` (reasonable for phone cameras)
- `cx = width / 2`, `cy = height / 2`

For better results, calibrate your camera with a checkerboard pattern and provide the exact values:
```bash
python main.py --video video.mp4 --fx 1234.5 --fy 1234.5 --cx 640 --cy 360
```

## Architecture

```
Video → Frame extraction → ORB2 feature detection → Feature matching
  → Pose estimation (PnP + RANSAC) → Local bundle adjustment
  → Loop closure (iBoW) → Global optimization → Trajectory + 3D map
  → Depth Anything V2 on keyframes → Open3D TSDF fusion → Dense mesh
  → FasterRCNN + DeepLabV3 semantic recognition → 3D object inventory
  → Proximity analysis + semantic obstacle labeling → Distance measurements
  → Navigation metric fusion → Traversability score + zone safety grid
```

### Tracking Robustness

The SLAM pipeline tunes pySLAM's internal parameters for handheld phone video:
- **4000 ORB features** per frame with wider search windows (30px)
- **Minimum match thresholds** of 15/12 (prevents SIGTRAP crashes on low-texture scenes)
- **Aggressive keyframe spawning** (ratio 0.75) — maintains map coverage during fast motion
- **Larger local map** (120 vs 80 keyframes) — more context for tracking
- **Subprocess isolation** — SLAM runs in a child process for crash resilience
- **Retry mechanism** — up to 3 attempts if <70% of frames are tracked

These settings significantly reduce LOST → RELOCALIZE failures on slow handheld video
at the cost of slightly less precise feature matches.

### Depth Estimation

Uses [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) with metric depth
(indoor/hypersim model). Runs on Apple Silicon MPS or CUDA. Three encoder sizes:
- `vits` — fastest (~30 fps on MPS), lower quality
- `vitb` — balanced (~15 fps on MPS), good quality ← **default**
- `vitl` — best quality (~5 fps on MPS), slowest

**RANSAC depth alignment**: Each depth map is robustly aligned to the sparse SLAM map using
RANSAC (300 iterations). For each frame, visible SLAM map points are projected into the camera
and a scale + shift correction is fitted: `z_aligned = scale × z_predicted + shift`.
RANSAC makes this robust to outlier map points and misaligned regions.

**Global scale consistency**: After per-frame RANSAC alignment, a smoothing pass detects
tracking gaps (large frame-index jumps) and segments the keyframe sequence into contiguous
clusters. Within each cluster, scales and shifts are smoothed using a confidence-weighted
bidirectional running average. This prevents scale drift within clusters and avoids blending
scales across disconnected trajectory segments.

**Per-frame confidence**: Each frame gets a confidence score based on RANSAC inlier ratio ×
point density × scale sanity × residual quality. Degenerate scales (>10×) are rejected.
The confidence is passed downstream to weight TSDF integration.

Disable alignment with `--no-align`.

### Dense Reconstruction

Uses [Open3D](http://www.open3d.org/) Scalable TSDF Volume integration with confidence weighting.
Inspired by Rosinol et al. (2022) "Probabilistic Volumetric Fusion for Dense Monocular SLAM":

1. **Pose quality analysis**: Detects tracking gaps, scores each pose based on trajectory
   smoothness, penalises frames near gap boundaries and sudden position/rotation jumps.
2. **Confidence scoring**: Combines pose quality with depth alignment confidence into a
   per-frame weight ∈ [0, 1]. Frames with confidence < 0.15 are skipped entirely.
3. **Adaptive depth clamping**: Per-frame 95th percentile capping prevents outlier depth
   values from creating distant phantom geometry. Low-confidence frames get even tighter
   depth range to reduce noise contribution.
4. **Geometric consistency filtering**: Each depth pixel is checked against ±4 neighboring
   keyframes (up from ±2). Cross-gap reprojections (frame-index gap > 100) are skipped
   to avoid false consistency across disconnected trajectory segments.
5. **Confidence-weighted TSDF integration**: Depth maps are integrated with per-frame
   confidence-adaptive depth truncation — noisy frames contribute less to the TSDF.
6. **Small component removal**: After mesh extraction, disconnected triangle clusters
   smaller than 1% of the total mesh are removed (floating artifact cleanup).

Disable filtering with `--no-filter`. Use `--no-mesh` for direct point cloud fusion (faster).

### Semantic Segmentation

Runs two complementary neural networks on each processed keyframe:

1. **FasterRCNN MobileNetV3** (91 COCO classes) — bounding box object detection. Recognizes
   people, chairs, couches, beds, tables, TVs, laptops, refrigerators, sinks, toilets, and 80+
   other everyday objects with confidence scores.

> **Note**: As of v2, **YOLOv8x is the default detector** for both the offline pipeline and
> real-time streaming. YOLOv8x provides better speed and accuracy than FasterRCNN. Use `--legacy`
> to fall back to FasterRCNN if needed.
   other everyday objects with confidence scores.
2. **DeepLabV3 MobileNetV3** (21 VOC classes) — pixel-wise semantic segmentation. Labels every
   pixel as person, chair, sofa, table, TV monitor, potted plant, background, etc.

**3D back-projection**: Each 2D detection is projected into 3D world space using the depth map
and camera pose. The center pixel's depth places the object at its real-world position.

**Object deduplication**: Objects seen from multiple keyframes are merged using greedy
nearest-neighbor clustering (configurable merge radius, default 0.5m). The highest-confidence
observation becomes the representative, with a weighted-average 3D position.

**Navigation risk categories**: Every detected object is tagged with a navigation risk level:
- `risk=3` (high) — people, animals, vehicles
- `risk=2` (medium) — movable furniture (chairs, potted plants)
- `risk=1` (low) — static fixtures (couch, bed, toilet, sink)
- `risk=0` — background / unknown

### Proximity Analysis

Detects structural surfaces and computes per-frame distance measurements:

1. **RANSAC plane detection** on the dense (or sparse) point cloud → identifies walls, floor,
   ceiling with normals, areas, and labels
2. **DBSCAN obstacle clustering** on non-plane points → groups obstacles by proximity
3. **Semantic enrichment** — if semantic segmentation data exists, each obstacle cluster is
   matched to the nearest recognized object (within 1.0m) and annotated with its class label,
   risk level, object type, and movability
4. **Geometric distances** from each camera position to each detected plane/obstacle
5. **Depth-based clearance** (if depth maps exist) → samples the depth map in 5 directions
   (forward, left, right, up, down) plus nearest-obstacle distance

Outputs a per-frame distance table like:
```
Surface                   Min   Median      Max
floor                    0.95m    1.15m    1.32m
wall                     0.42m    1.85m    3.21m
depth/forward            1.18m    3.24m    5.41m
depth/nearest            0.53m    1.03m    1.40m
```

### Navigation Metrics

Fuses **all prior pipeline data** into a single per-frame traversability score for autonomous
navigation assessment. Computes 7 sub-metrics per frame:

| Metric | Weight | Source | Measures |
|---|---|---|---|
| Wall score | 25% | Proximity planes | Distance to nearest wall (0=touching, 1=far) |
| Obstacle score | 25% | Proximity obstacles | Distance to nearest obstacle |
| Semantic risk | 20% | Semantic objects | Risk from nearby detected objects |
| Depth clearance | 20% | Depth maps | Forward/nearest depth-based clearance |
| Smoothness | 10% | Poses | Camera motion smoothness (jerky = danger) |

**Traversability score** = weighted combination of all sub-metrics ∈ [0, 1].
Values ≥ 0.7 are "safe", 0.4–0.7 are "caution", and < 0.4 are "danger".

**Zone safety grid**: Divides the traversed area into a spatial grid and rates each zone as
safe / caution / danger based on the mean traversability of frames within that zone.

**Navigation grade**: An A–F letter grade summarizing the overall environment suitability:
- **A** (≥0.8): Excellent — wide open, few obstacles, safe for autonomous navigation
- **B** (≥0.7): Good — mostly clear with minor obstacles
- **C** (≥0.6): Fair — moderate obstacles, requires careful path planning
- **D** (≥0.5): Poor — cluttered environment, limited safe paths
- **F** (<0.5): Fail — too dangerous for autonomous navigation

### Coordinate System

All 3D outputs (point clouds, poses, mesh, object positions) use a consistent **world
coordinate frame** with the CV→World transform applied:
- **X** = right
- **Y** = up (gravity-opposite)
- **Z** = forward (into the scene)

This is converted from OpenCV's camera convention (Y-down, Z-forward) via a 180° rotation
about the X-axis, applied consistently across all pipeline stages.

## Tips

- **Auto-downscale**: Videos with max dimension > 960px are automatically downscaled. Override with `--scale`.
- **Auto-detect video**: If there's exactly one video in `data/`, it's used automatically.
- **Re-run depth → dense**: You can re-run `depth_estimation.py` with different settings (encoder, max-depth) and then re-run `dense_reconstruction.py` to get an updated mesh without re-running SLAM.
- **Re-run semantics**: Re-running `semantic_segmentation.py` will update the object inventory, and subsequent `proximity_analysis.py` will pick up the new labels.
- **YOLO vs FasterRCNN**: YOLO is the default detector. Use `--legacy` to switch to FasterRCNN for the offline pipeline.
- **Real-time streaming**: Run `python realtime_stream.py` and open `http://localhost:5000` in a browser. Works on phone too.
- **View results**: Open `.ply` files in MeshLab, CloudCompare, or Blender.
- **Navigation report**: Check `navigation/nav_metrics.json` for the overall grade and `navigation/nav_overhead_map.png` for a visual safety map.
- **Skip heavy steps**: Use `--no-dense --no-semantics` for a fast SLAM + depth + proximity only run.
