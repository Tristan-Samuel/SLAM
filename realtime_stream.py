#!/usr/bin/env python3
"""
Real-time Semantic Streaming Server
=====================================
Flask MJPEG server with:
  - YOLO object detection + DeepLab segmentation overlay
  - Per-frame floor / wall pixel coloring
  - Depth Anything V2 metric depth estimation (vits, fast)
  - Side-by-side stream: annotated camera feed | BEV floor danger map
  - Optional visual odometry (--enable-vo) for accumulated 3-D map
  - Separate /map3d.png endpoint when VO is enabled
  - Auto-saving semantic map to disk every 30 frames

Input sources:
  --source 0                   webcam (default)
  --source "http://ip/video"   IP camera / DroidCam phone stream
  --source path/to/video.mp4   video file (loops)

Usage:
  python realtime_stream.py                         # webcam on port 5000
  python realtime_stream.py --source 0              # explicit webcam
  python realtime_stream.py --source "http://192.168.1.10:4747/video"
  python realtime_stream.py --source data/test.mp4
  python realtime_stream.py --source 0 --enable-vo  # with visual odometry
  python realtime_stream.py --source 0 --port 5001 --width 1280 --height 720
  python realtime_stream.py --source 0 --no-depth   # skip depth (fastest)

Open in your browser:  http://<computer-ip>:5000
Phone stream from app: DroidCam (Android/iOS) or IP Webcam (Android)

Endpoints:
  /           — full-screen MJPEG viewer page
  /stream     — raw MJPEG stream (multipart/x-mixed-replace)
  /status     — JSON: fps, frame_count, detections, map cells explored
  /map.png    — latest BEV semantic danger map as PNG (snapshot)
  /map3d.png  — top-down 3-D point-cloud view (requires --enable-vo)
"""

import os
import sys
import time
import signal
import threading
import argparse
import numpy as np
import cv2

import torch
from flask import Flask, Response, jsonify, abort

# ── pySLAM path setup (needed for depth_estimation imports) ──────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PYSLAM_DIR = os.path.join(_SCRIPT_DIR, "pyslam")
if _PYSLAM_DIR not in sys.path:
    sys.path.insert(0, _PYSLAM_DIR)

from semantic_segmentation import (
    YOLODetector,
    load_segmentation_model,
    run_segmentation,
    draw_annotated_frame,
    NAVIGATION_CATEGORIES,
)
from realtime_semantic_map import SemanticMap2D
from realtime_vo_map import RealtimeVO, RealtimeMap3D


# ════════════════════════════════════════════════════════════════════════
#  Depth model loader (re-uses depth_estimation.py infrastructure)
# ════════════════════════════════════════════════════════════════════════

def _load_depth_model(device):
    """Load Depth Anything V2 vits (smallest / fastest) from the pySLAM thirdparty."""
    pyslam_dir = _PYSLAM_DIR
    da_path = os.path.join(pyslam_dir, "thirdparty", "depth_anything_v2", "metric_depth")
    if da_path not in sys.path:
        sys.path.insert(0, da_path)

    from depth_anything_v2.dpt import DepthAnythingV2  # type: ignore  # noqa

    MODEL_CFG = {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]}
    ckpt = os.path.join(da_path, "checkpoints",
                        "depth_anything_v2_metric_hypersim_vits.pth")
    if not os.path.isfile(ckpt):
        print(f"  WARNING: Depth model checkpoint not found at {ckpt}")
        print("  Depth estimation will be disabled.")
        return None

    model = DepthAnythingV2(**{**MODEL_CFG, "max_depth": 10})
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model.to(device).eval()


# ════════════════════════════════════════════════════════════════════════
#  Per-frame floor / wall pixel overlay
# ════════════════════════════════════════════════════════════════════════

def _floor_wall_overlay(frame_bgr: np.ndarray, depth_map: np.ndarray,
                        intrinsics: dict, alpha: float = 0.30) -> np.ndarray:
    """
    Color floor pixels with a brown tint and wall/obstacle pixels with a blue tint.
    Returns the blended BGR frame.
    """
    H, W = frame_bgr.shape[:2]
    fx, fy = intrinsics["fx"], intrinsics["fy"]
    cx, cy = intrinsics["cx"], intrinsics["cy"]

    step = 4
    u = np.arange(0, W, step)
    v = np.arange(0, H, step)
    uu, vv = np.meshgrid(u, v)
    d = depth_map[vv, uu]
    valid = (d > 0.05) & (d < 10.0)

    Yc = (vv[valid] - cy) * d[valid] / fy

    # Estimate floor Y
    lower_v = vv[valid] >= (H * 0.75)
    floor_y = float(np.median(Yc[lower_v]) if lower_v.sum() > 20 else np.median(Yc))

    # Build sub-sampled floor / wall masks then upsample to full resolution
    # valid, vv, uu are all the same shape (sub-grid H/step × W/step)
    Yc_full = np.full(vv.shape, np.nan, dtype=np.float32)
    Yc_full[valid] = Yc

    floor_sub = (np.abs(Yc_full - floor_y) < 0.25) & valid
    wall_sub  = (~floor_sub) & valid

    # Upsample masks to full resolution
    floor_mask_full = cv2.resize(
        floor_sub.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    wall_mask_full  = cv2.resize(
        wall_sub.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST
    ).astype(bool)

    vis = frame_bgr.copy()
    overlay = frame_bgr.copy()
    overlay[floor_mask_full] = [43,  90, 139]   # brown — floor
    overlay[wall_mask_full]  = [180, 130,  70]  # steel-blue — wall

    any_colored = floor_mask_full | wall_mask_full
    vis[any_colored] = cv2.addWeighted(
        frame_bgr, 1 - alpha, overlay, alpha, 0
    )[any_colored]

    return vis


def _estimate_intrinsics(w: int, h: int) -> dict:
    """Estimate camera intrinsics from image size (reasonable default)."""
    f = max(w, h) * 0.9
    return {"fx": f, "fy": f, "cx": w / 2.0, "cy": h / 2.0,
            "width": w, "height": h}


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ════════════════════════════════════════════════════════════════════════
#  Shared stream state
# ════════════════════════════════════════════════════════════════════════

class _State:
    def __init__(self):
        self.frame:        np.ndarray | None = None  # composed side-by-side BGR
        self.map3d_frame:  np.ndarray | None = None  # 3D top-down render
        self.lock          = threading.Lock()
        self.fps           = 0.0
        self.frame_count   = 0
        self.detection_count = 0
        self.running       = True


# ════════════════════════════════════════════════════════════════════════
#  Background processing thread
# ════════════════════════════════════════════════════════════════════════

def _processing_loop(args, state: _State, sem_map: SemanticMap2D,
                     vo: "RealtimeVO | None", map3d: "RealtimeMap3D | None"):
    """
    Main capture + inference loop. Runs in a daemon thread.
    Produces side-by-side frames: annotated camera (left) | BEV map (right).
    """
    # ── Open capture ─────────────────────────────────────────────────────────
    src = args.source
    if src.isdigit():
        cap = cv2.VideoCapture(int(src))
    else:
        cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        print(f"ERROR: Cannot open source: {src}")
        state.running = False
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

    # ── Device ───────────────────────────────────────────────────────────────
    device = _get_device()
    print(f"  Device: {device}")

    # ── Load models ───────────────────────────────────────────────────────────
    print("  Loading YOLO detector…")
    yolo = YOLODetector(conf_threshold=args.confidence, device=device)

    seg_model = None
    if not args.no_seg:
        print("  Loading segmentation model (DeepLabV3)…")
        seg_model, _ = load_segmentation_model(device)

    depth_model = None
    if not args.no_depth:
        print("  Loading Depth Anything V2 (vits)…")
        depth_model = _load_depth_model(device)
        if depth_model is None:
            print("  Depth model unavailable — floor overlay disabled.")

    print("  All models loaded. Starting stream…\n")

    intrinsics = None
    fps_counter = 0
    fps_timer   = time.time()
    last_seg_map   = None
    last_depth_map = None
    seg_interval   = 3    # run segmentation every N frames
    depth_interval = 2    # run depth every N frames

    while state.running:
        ret, frame_bgr = cap.read()
        if not ret:
            if src.isdigit():
                time.sleep(0.01)
                continue
            else:
                # Loop video files
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

        H, W = frame_bgr.shape[:2]
        if intrinsics is None:
            intrinsics = _estimate_intrinsics(W, H)
            print(f"  Frame size: {W}×{H}  fx≈{intrinsics['fx']:.0f}")

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        fi = state.frame_count

        # ── YOLO detection ────────────────────────────────────────────────────
        detections = yolo.detect(frame_bgr)
        state.detection_count = len(detections)

        # ── Depth estimation ──────────────────────────────────────────────────
        if depth_model is not None and fi % depth_interval == 0:
            with torch.no_grad():
                last_depth_map = depth_model.infer_image(frame_rgb)

        # ── Segmentation ──────────────────────────────────────────────────────
        if seg_model is not None and fi % seg_interval == 0:
            last_seg_map, _ = run_segmentation(seg_model, frame_rgb, device)

        # ── VO tracking ───────────────────────────────────────────────────────
        camera_pose = None
        if vo is not None:
            camera_pose = vo.track(frame_bgr, last_depth_map)

        # ── Semantic map update ───────────────────────────────────────────────
        if last_depth_map is not None:
            sem_map.update_from_frame(
                last_depth_map, intrinsics,
                detections=detections,
                camera_pose=camera_pose,
                frame_idx=fi,
            )

        # ── 3-D map update ────────────────────────────────────────────────────
        if map3d is not None and last_depth_map is not None and camera_pose is not None:
            map3d.add_frame(frame_bgr, last_depth_map, intrinsics,
                            camera_pose, detections)

        # ── Build annotated left panel ────────────────────────────────────────
        if last_depth_map is not None:
            annotated = _floor_wall_overlay(frame_bgr, last_depth_map, intrinsics)
        else:
            annotated = frame_bgr.copy()

        annotated = draw_annotated_frame(annotated, detections, last_seg_map)

        # HUD: fps + status
        vo_state = ""
        if vo is not None:
            vo_state = " | VO: LOST" if vo.is_lost else " | VO: OK"
        hud = (f"FPS: {state.fps:.1f} | Det: {state.detection_count}"
               f"{vo_state}")
        cv2.putText(annotated, hud, (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 0), 1, cv2.LINE_AA)

        # ── Build BEV right panel ─────────────────────────────────────────────
        bev_w = W // 2
        bev_h = H
        bev   = sem_map.get_danger_image(bev_w, bev_h)

        # Divider line
        divider = np.full((H, 3, 3), 60, dtype=np.uint8)

        # Side-by-side composition
        # Ensure heights match
        if annotated.shape[0] != H:
            annotated = cv2.resize(annotated, (W, H))
        composed = np.hstack([annotated, divider, bev])

        # ── 3-D map render ────────────────────────────────────────────────────
        if map3d is not None and fi % 15 == 0:
            map3d_img = map3d.render_top_down(480, 480)
            with state.lock:
                state.map3d_frame = map3d_img

        # ── Write to shared state ─────────────────────────────────────────────
        with state.lock:
            state.frame       = composed
            state.frame_count = fi + 1

        # ── FPS counter ───────────────────────────────────────────────────────
        fps_counter += 1
        elapsed = time.time() - fps_timer
        if elapsed >= 1.0:
            state.fps   = fps_counter / elapsed
            fps_counter = 0
            fps_timer   = time.time()

        # ── Auto-save semantic map ────────────────────────────────────────────
        if fi % 30 == 0 and args.map_save:
            sem_map.save(args.map_save)

        # ── Auto-save 3D map ──────────────────────────────────────────────────
        if map3d is not None and fi % 150 == 0 and args.map3d_save:
            map3d.save(args.map3d_save)

    cap.release()
    # Final saves
    if args.map_save:
        sem_map.save(args.map_save)
        print(f"  Semantic map saved → {args.map_save}")
    if map3d is not None and args.map3d_save:
        map3d.save(args.map3d_save)
        print(f"  3-D map saved → {args.map3d_save}")


# ════════════════════════════════════════════════════════════════════════
#  Flask application
# ════════════════════════════════════════════════════════════════════════

app   = Flask(__name__)
_state:   _State         = None   # set in main()
_sem_map: SemanticMap2D  = None
_map3d:   RealtimeMap3D  = None

_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>SLAM Real-time Stream</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: #0d0d0d;
      display: flex;
      flex-direction: column;
      align-items: center;
      min-height: 100vh;
      font-family: monospace;
      color: #c0c0c0;
    }
    h1 { font-size: 1rem; padding: 8px; opacity: 0.7; }
    #stream-wrap {
      width: 100%;
      max-width: 1400px;
      display: flex;
      justify-content: center;
    }
    #stream-wrap img {
      width: 100%;
      image-rendering: pixelated;
      border: 1px solid #333;
    }
    #status-bar {
      font-size: 0.75rem;
      padding: 4px 12px;
      opacity: 0.6;
    }
  </style>
</head>
<body>
  <h1>&#9679; SLAM Real-time Stream — <span id="fps">…</span> fps</h1>
  <div id="stream-wrap">
    <img id="feed" src="/stream" alt="stream">
  </div>
  <div id="status-bar" id="status">Connecting…</div>
  <script>
    async function poll() {
      try {
        const r = await fetch("/status");
        const d = await r.json();
        document.getElementById("fps").textContent = d.fps.toFixed(1);
        document.getElementById("status-bar").textContent =
          `frames: ${d.frame_count}  detections: ${d.detections}`;
      } catch (e) {}
      setTimeout(poll, 1000);
    }
    poll();
  </script>
</body>
</html>
"""


@app.route("/")
def index():
    return _INDEX_HTML


@app.route("/stream")
def stream():
    """MJPEG stream endpoint."""
    def generate():
        while _state.running:
            with _state.lock:
                frame = _state.frame

            if frame is None:
                time.sleep(0.04)
                continue

            ok, jpeg = cv2.imencode(
                ".jpg", frame,
                [cv2.IMWRITE_JPEG_QUALITY, _args.jpeg_quality],
            )
            if not ok:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + jpeg.tobytes()
                + b"\r\n"
            )

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/status")
def status():
    return jsonify({
        "fps":         round(_state.fps, 1),
        "frame_count": _state.frame_count,
        "detections":  _state.detection_count,
        "map_cells_explored": int(
            (_sem_map.danger != 255).sum()
        ) if _sem_map is not None else 0,
        "vo_enabled":  _map3d is not None,
    })


@app.route("/map.png")
def map_png():
    """Return the current BEV semantic danger map as a PNG snapshot."""
    if _sem_map is None:
        abort(503)
    img = _sem_map.get_danger_image(600, 600)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        abort(500)
    return Response(buf.tobytes(), mimetype="image/png")


@app.route("/map3d.png")
def map3d_png():
    """Return the 3-D accumulated point cloud top-down render as PNG."""
    if _map3d is None:
        abort(404)
    with _state.lock:
        img = _state.map3d_frame
    if img is None:
        img = _map3d.render_top_down(600, 600)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        abort(500)
    return Response(buf.tobytes(), mimetype="image/png")


# ════════════════════════════════════════════════════════════════════════
#  Entry point
# ════════════════════════════════════════════════════════════════════════

_args = None  # set in main()


def main():
    global _state, _sem_map, _map3d, _args

    parser = argparse.ArgumentParser(
        description="Real-time Semantic SLAM Streaming Server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--source", type=str, default="0",
                        help="'0' = webcam, URL = IP cam, path = video file")
    parser.add_argument("--port",   type=int, default=5000,
                        help="Flask server port (default: 5000)")
    parser.add_argument("--width",  type=int, default=640,
                        help="Requested capture width (default: 640)")
    parser.add_argument("--height", type=int, default=480,
                        help="Requested capture height (default: 480)")
    parser.add_argument("--confidence", type=float, default=0.4,
                        help="YOLO detection confidence threshold (default: 0.4)")
    parser.add_argument("--jpeg-quality", type=int, default=70,
                        help="MJPEG output quality 1-100 (default: 70)")
    parser.add_argument("--map-save", type=str, default="semantic_map.npz",
                        help="Path to auto-save/load semantic danger map")
    parser.add_argument("--map3d-save", type=str, default="live_map3d.npz",
                        help="Path to auto-save 3-D point cloud (requires --enable-vo)")
    parser.add_argument("--enable-vo", action="store_true",
                        help="Enable visual odometry for accumulated 3-D map")
    parser.add_argument("--no-depth", action="store_true",
                        help="Disable depth estimation (faster, no floor overlay)")
    parser.add_argument("--no-seg", action="store_true",
                        help="Disable segmentation overlay (faster)")

    _args = parser.parse_args()

    print("=" * 60)
    print("Real-time Semantic Streaming Server")
    print("=" * 60)
    print(f"  Source:   {_args.source}")
    print(f"  Resolution: {_args.width} × {_args.height}")
    print(f"  VO:       {'enabled' if _args.enable_vo else 'disabled'}")
    print(f"  Depth:    {'disabled' if _args.no_depth else 'Depth Anything V2 vits'}")
    print(f"  Port:     {_args.port}")
    print()

    # ── Semantic map (load previous if exists) ────────────────────────────────
    _sem_map = SemanticMap2D()
    if _args.map_save and os.path.isfile(_args.map_save):
        try:
            _sem_map = SemanticMap2D.load(_args.map_save)
            explored = int((_sem_map.danger != 255).sum())
            print(f"  Loaded semantic map: {explored:,} explored cells")
        except Exception as e:
            print(f"  Could not load map ({e}), starting fresh.")
            _sem_map = SemanticMap2D()

    # ── VO + 3-D map ──────────────────────────────────────────────────────────
    _vo_obj  = None
    _map3d   = None
    if _args.enable_vo:
        # Intrinsics: estimated at capture time, use placeholder for init
        _intrinsics_placeholder = {
            "fx": _args.width * 0.9, "fy": _args.width * 0.9,
            "cx": _args.width / 2,   "cy": _args.height / 2,
        }
        _vo_obj = RealtimeVO(_intrinsics_placeholder)
        _map3d  = RealtimeMap3D(max_points=200_000)

        # Load previous 3-D map if it exists
        if _args.map3d_save and os.path.isfile(_args.map3d_save):
            try:
                _map3d.load(_args.map3d_save)
                print(f"  Loaded 3-D map: {_map3d._n_valid:,} points")
            except Exception as e:
                print(f"  Could not load 3-D map ({e}), starting fresh.")

    # ── Shared state ──────────────────────────────────────────────────────────
    _state = _State()

    # ── SIGINT handler: clean shutdown ────────────────────────────────────────
    def _shutdown(sig, frame):
        print("\n  Shutting down…")
        _state.running = False

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # ── Start processing thread ───────────────────────────────────────────────
    proc_thread = threading.Thread(
        target=_processing_loop,
        args=(_args, _state, _sem_map, _vo_obj, _map3d),
        daemon=True,
    )
    proc_thread.start()

    # ── Start Flask (blocking) ────────────────────────────────────────────────
    print(f"\n  Streaming at  http://0.0.0.0:{_args.port}")
    print(f"  BEV map:      http://0.0.0.0:{_args.port}/map.png")
    if _args.enable_vo:
        print(f"  3-D map:      http://0.0.0.0:{_args.port}/map3d.png")
    print(f"  Status JSON:  http://0.0.0.0:{_args.port}/status")
    print()

    app.run(
        host="0.0.0.0",
        port=_args.port,
        debug=False,
        use_reloader=False,
        threaded=True,
    )

    _state.running = False
    proc_thread.join(timeout=5.0)
    print("Done.")


if __name__ == "__main__":
    main()
