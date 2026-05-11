#!/usr/bin/env python3
"""
Semantic Object & Furniture Recognition
=========================================
Runs object detection (FasterRCNN) and pixel-wise semantic segmentation
(DeepLabV3) on SLAM keyframes to identify objects and furniture in the scene.

Uses depth maps + camera poses to back-project 2D detections into 3D,
building a persistent object inventory with world-space positions.

Inputs (from completed SLAM + depth run):
  - summary.json            — camera params, video path
  - keyframe_ids.npy        — keyframe video indices
  - keyframe_poses.npy      — keyframe 4x4 Twc poses
  - depth/depth_XXXX.npy    — per-keyframe metric depth maps
  - depth/manifest.json     — depth metadata

Outputs (in semantics/ subdirectory):
  - semantics/detections.json       — all 2D detections per keyframe
  - semantics/object_map_3d.json    — 3D object map (positions in world)
  - semantics/semantic_masks/       — per-keyframe semantic mask PNGs
  - semantics/annotated_frames/     — keyframes with detection overlays
  - semantics/object_inventory.json — deduplicated scene object list
  - semantics/semantic_summary.json — overall statistics

Usage:
  python semantic_segmentation.py --results results/v28
  python semantic_segmentation.py --results results         # auto-detects latest
  python semantic_segmentation.py --results results/v28 --confidence 0.5
  python semantic_segmentation.py --results results/v28 --every-n 3  # every 3rd KF
"""

import os
import sys
import json
import argparse
import time
import numpy as np
import cv2

import torch
import torchvision
from torchvision.transforms import functional as TF

# ─── COCO class names (91 categories for FasterRCNN) ────────────────────
COCO_CLASSES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "N/A",
    "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",
    "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "N/A",
    "backpack", "umbrella", "N/A", "N/A", "handbag", "tie", "suitcase",
    "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "N/A", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "N/A",
    "dining table", "N/A", "N/A", "toilet", "N/A", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster",
    "sink", "refrigerator", "N/A", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]

# VOC class names (21 categories for DeepLabV3)
VOC_CLASSES = [
    "__background__", "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow", "diningtable", "dog", "horse",
    "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]

# Navigation-relevant categories and their properties
# risk_level: 0 = background/irrelevant, 1 = static furniture, 2 = movable object,
#             3 = dynamic/person/animal, 4 = hazard
NAVIGATION_CATEGORIES = {
    "person":       {"risk": 3, "type": "dynamic",   "movable": True},
    "bicycle":      {"risk": 2, "type": "vehicle",   "movable": True},
    "car":          {"risk": 3, "type": "vehicle",   "movable": True},
    "motorcycle":   {"risk": 3, "type": "vehicle",   "movable": True},
    "bench":        {"risk": 1, "type": "furniture", "movable": False},
    "backpack":     {"risk": 1, "type": "object",    "movable": True},
    "suitcase":     {"risk": 2, "type": "object",    "movable": True},
    "bottle":       {"risk": 1, "type": "object",    "movable": True},
    "cup":          {"risk": 1, "type": "object",    "movable": True},
    "chair":        {"risk": 1, "type": "furniture", "movable": True},
    "couch":        {"risk": 1, "type": "furniture", "movable": False},
    "potted plant": {"risk": 1, "type": "furniture", "movable": True},
    "bed":          {"risk": 1, "type": "furniture", "movable": False},
    "dining table": {"risk": 1, "type": "furniture", "movable": False},
    "toilet":       {"risk": 1, "type": "fixture",   "movable": False},
    "tv":           {"risk": 1, "type": "furniture", "movable": False},
    "laptop":       {"risk": 1, "type": "object",    "movable": True},
    "keyboard":     {"risk": 1, "type": "object",    "movable": True},
    "cell phone":   {"risk": 1, "type": "object",    "movable": True},
    "microwave":    {"risk": 1, "type": "appliance", "movable": False},
    "oven":         {"risk": 1, "type": "appliance", "movable": False},
    "toaster":      {"risk": 1, "type": "appliance", "movable": True},
    "sink":         {"risk": 1, "type": "fixture",   "movable": False},
    "refrigerator": {"risk": 1, "type": "appliance", "movable": False},
    "book":         {"risk": 0, "type": "object",    "movable": True},
    "clock":        {"risk": 0, "type": "object",    "movable": False},
    "vase":         {"risk": 1, "type": "object",    "movable": True},
    "scissors":     {"risk": 2, "type": "hazard",    "movable": True},
    "dog":          {"risk": 3, "type": "dynamic",   "movable": True},
    "cat":          {"risk": 2, "type": "dynamic",   "movable": True},
}

# ─── YOLO Detector ──────────────────────────────────────────────────────────
_YOLO_DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolov8x.pt")

# Detection box colors keyed by risk level (BGR)
_RISK_BOX_COLORS = {
    0: (140, 140, 140),  # gray        — irrelevant / background
    1: (0,   140, 255),  # orange      — furniture / fixture
    2: (0,    80, 220),  # deep-orange — movable hazard
    3: (30,   30, 220),  # red         — dynamic (person / animal)
    4: (180,   0, 200),  # magenta     — extreme hazard
}
_UNKNOWN_BOX_COLOR = (0, 200, 200)  # yellow — unrecognised class


class YOLODetector:
    """
    Drop-in replacement for FasterRCNN using YOLOv8.
    Returns detections in the same schema as run_detection():
      {label, class_id, score, bbox, risk_level, object_type}
    """

    def __init__(self, model_path=None, conf_threshold=0.4, device=None):
        from ultralytics import YOLO
        path = model_path or _YOLO_DEFAULT_PATH
        if not os.path.isfile(path):
            raise FileNotFoundError(f"YOLO model not found: {path}")
        self.model = YOLO(path)
        self.conf  = conf_threshold
        self._device = str(device) if device is not None else "cpu"

    def detect(self, frame_bgr):
        """
        Run YOLO inference on a BGR frame.
        Returns list of detection dicts compatible with run_detection() output.
        """
        results = self.model(
            frame_bgr, conf=self.conf, device=self._device, verbose=False
        )
        detections = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                score  = float(box.conf[0])
                cls_id = int(box.cls[0])
                label  = self.model.names[cls_id].lower().replace("_", " ")
                nav = NAVIGATION_CATEGORIES.get(
                    label, {"risk": 0, "type": "unknown", "movable": True}
                )
                detections.append({
                    "label":       label,
                    "class_id":    cls_id,
                    "score":       round(score, 3),
                    "bbox":        [round(x1, 1), round(y1, 1),
                                    round(x2, 1), round(y2, 1)],
                    "risk_level":  nav.get("risk", 0),
                    "object_type": nav.get("type", "unknown"),
                })
        return detections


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
#  Model Loading
# ═══════════════════════════════════════════════════════════════════

def load_detection_model(device):
    """Load FasterRCNN MobileNetV3 for object detection (91 COCO classes)."""
    from torchvision.models.detection import (
        fasterrcnn_mobilenet_v3_large_fpn,
        FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    )
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
    model.eval()
    model.to(device)
    return model, weights.transforms()


def load_segmentation_model(device):
    """Load DeepLabV3 MobileNetV3 for pixel-wise semantic segmentation."""
    from torchvision.models.segmentation import (
        deeplabv3_mobilenet_v3_large,
        DeepLabV3_MobileNet_V3_Large_Weights,
    )
    weights = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
    model = deeplabv3_mobilenet_v3_large(weights=weights)
    model.eval()
    model.to(device)
    return model, weights.transforms()


# ═══════════════════════════════════════════════════════════════════
#  Inference
# ═══════════════════════════════════════════════════════════════════

def run_detection(model, frame_rgb, device, confidence_threshold=0.4):
    """
    Run FasterRCNN on a single frame.
    Returns list of detections: [{label, score, bbox, class_id}]
    """
    img_tensor = TF.to_tensor(frame_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)[0]

    detections = []
    boxes = outputs["boxes"].cpu().numpy()
    labels = outputs["labels"].cpu().numpy()
    scores = outputs["scores"].cpu().numpy()

    for box, label_id, score in zip(boxes, labels, scores):
        if score < confidence_threshold:
            continue
        class_name = COCO_CLASSES[label_id] if label_id < len(COCO_CLASSES) else "unknown"
        if class_name in ("N/A", "__background__"):
            continue
        x1, y1, x2, y2 = box.tolist()
        nav = NAVIGATION_CATEGORIES.get(class_name, {"risk": 0, "type": "unknown"})
        detections.append({
            "label":       class_name,
            "class_id":    int(label_id),
            "score":       round(float(score), 3),
            "bbox":        [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "risk_level":  nav.get("risk", 0),
            "object_type": nav.get("type", "unknown"),
        })

    return detections


def run_segmentation(model, frame_rgb, device):
    """
    Run DeepLabV3 on a single frame.
    Returns (class_map, confidences) where class_map is HxW int array
    of VOC class IDs and confidences is HxW float array of max softmax scores.
    """
    h, w = frame_rgb.shape[:2]
    img_tensor = TF.to_tensor(frame_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)["out"]  # (1, 21, H, W)
        probs = torch.softmax(output, dim=1)

    class_map = probs.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    confidences = probs.max(dim=1).values.squeeze(0).cpu().numpy().astype(np.float32)

    # Resize back to original frame size if needed
    if class_map.shape[0] != h or class_map.shape[1] != w:
        class_map = cv2.resize(class_map, (w, h), interpolation=cv2.INTER_NEAREST)
        confidences = cv2.resize(confidences, (w, h), interpolation=cv2.INTER_LINEAR)

    return class_map, confidences


# ═══════════════════════════════════════════════════════════════════
#  3D Back-Projection
# ═══════════════════════════════════════════════════════════════════

def backproject_detection_to_3d(bbox, depth_map, Twc, cam):
    """
    Back-project a 2D bounding box detection into 3D using the depth map.
    Returns (center_3d, min_depth, median_depth) or (None, None, None) if no valid depth.
    """
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    h, w = depth_map.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    if x2 <= x1 or y2 <= y1:
        return None, None, None

    patch = depth_map[y1:y2, x1:x2]
    valid = patch[(patch > 0.05) & (patch < 20.0)]

    if len(valid) < 3:
        return None, None, None

    median_depth = float(np.median(valid))
    min_depth = float(np.percentile(valid, 10))

    # Center pixel of bbox
    cx_px = (x1 + x2) / 2.0
    cy_px = (y1 + y2) / 2.0

    fx, fy = cam["fx"], cam["fy"]
    cx, cy = cam["cx"], cam["cy"]

    # Back-project center to 3D (camera frame)
    z = median_depth
    x_cam = (cx_px - cx) / fx * z
    y_cam = (cy_px - cy) / fy * z

    pt_cam = np.array([x_cam, y_cam, z, 1.0])
    pt_world = Twc @ pt_cam

    return pt_world[:3].tolist(), float(min_depth), float(median_depth)


# ═══════════════════════════════════════════════════════════════════
#  Object Deduplication / 3D Merge
# ═══════════════════════════════════════════════════════════════════

def merge_3d_objects(all_objects_3d, merge_radius=0.5):
    """
    Merge nearby 3D detections of the same class into a single object instance.
    Uses simple greedy nearest-neighbor clustering.
    """
    if not all_objects_3d:
        return []

    # Group by class
    by_class = {}
    for obj in all_objects_3d:
        cls = obj["label"]
        if cls not in by_class:
            by_class[cls] = []
        by_class[cls].append(obj)

    merged = []
    instance_id = 0

    for cls, objects in by_class.items():
        positions = np.array([o["position_3d"] for o in objects])
        scores = np.array([o["score"] for o in objects])
        used = np.zeros(len(objects), dtype=bool)

        for i in range(len(objects)):
            if used[i]:
                continue
            # Find all nearby detections of the same class
            dists = np.linalg.norm(positions - positions[i], axis=1)
            cluster_mask = (dists < merge_radius) & (~used)
            cluster_indices = np.where(cluster_mask)[0]

            used[cluster_indices] = True

            # Weighted average position (by score)
            w = scores[cluster_indices]
            w_sum = w.sum()
            avg_pos = (positions[cluster_indices] * w[:, np.newaxis]).sum(axis=0) / w_sum
            max_score = float(scores[cluster_indices].max())
            mean_score = float(scores[cluster_indices].mean())

            # Aggregate depth stats
            all_depths = [objects[j]["median_depth"] for j in cluster_indices
                          if objects[j]["median_depth"] is not None]
            all_min_depths = [objects[j]["min_depth"] for j in cluster_indices
                              if objects[j]["min_depth"] is not None]

            # Keyframes that observed this object
            kf_set = set()
            for j in cluster_indices:
                kf_set.add(objects[j]["keyframe_idx"])

            nav_info = NAVIGATION_CATEGORIES.get(cls, {
                "risk": 0, "type": "unknown", "movable": True
            })

            merged.append({
                "instance_id": instance_id,
                "label": cls,
                "position_3d": avg_pos.tolist(),
                "confidence": round(max_score, 3),
                "mean_confidence": round(mean_score, 3),
                "num_observations": int(cluster_mask.sum()),
                "observed_in_keyframes": sorted(kf_set),
                "median_depth_m": round(float(np.median(all_depths)), 2) if all_depths else None,
                "min_depth_m": round(float(np.min(all_min_depths)), 2) if all_min_depths else None,
                "risk_level": nav_info["risk"],
                "object_type": nav_info["type"],
                "movable": nav_info["movable"],
            })
            instance_id += 1

    # Sort by confidence
    merged.sort(key=lambda o: o["confidence"], reverse=True)
    return merged


# ═══════════════════════════════════════════════════════════════════
#  Annotated Frame Rendering
# ═══════════════════════════════════════════════════════════════════

# Semantic-aware VOC segmentation palette (RGB).
# Color families: furniture/static = orange-amber, dynamic = red, vehicles = blue
_SEG_PALETTE = np.array([
    [  0,   0,   0],  # 0  background
    [120, 120, 120],  # 1  aeroplane     — gray
    [  0, 180, 180],  # 2  bicycle       — cyan
    [ 60, 160,  90],  # 3  bird          — teal-green
    [ 30,  80, 160],  # 4  boat          — dark blue
    [ 80, 140, 200],  # 5  bottle        — light blue
    [ 60,  80, 180],  # 6  bus           — indigo
    [ 40,  80, 200],  # 7  car           — blue
    [180, 130,  50],  # 8  cat           — golden
    [220, 100,  20],  # 9  chair         — ORANGE  (furniture)
    [150,  80,  20],  # 10 cow           — brown
    [210, 130,  10],  # 11 diningtable   — AMBER   (furniture)
    [160, 100,  30],  # 12 dog           — golden-brown
    [140,  90,  30],  # 13 horse         — brown
    [200,  50,  10],  # 14 motorbike     — deep orange
    [220,  30,  30],  # 15 person        — RED  (dynamic)
    [100, 180,  80],  # 16 pottedplant   — light green
    [190, 170, 120],  # 17 sheep         — cream
    [220, 110,  10],  # 18 sofa          — ORANGE  (furniture)
    [ 80,  80,  80],  # 19 train         — dark gray
    [140,  40, 180],  # 20 tvmonitor     — purple  (furniture)
], dtype=np.uint8)


def draw_annotated_frame(frame_bgr, detections, seg_map=None, alpha=0.35):
    """Draw bounding boxes + labels, optionally overlay segmentation mask."""
    vis = frame_bgr.copy()

    # Overlay segmentation mask
    if seg_map is not None:
        overlay = np.zeros_like(vis)
        for cls_id in range(1, len(VOC_CLASSES)):
            mask = seg_map == cls_id
            if mask.any():
                color = _SEG_PALETTE[cls_id].tolist()
                overlay[mask] = color
        # Blend
        non_bg = seg_map > 0
        vis[non_bg] = cv2.addWeighted(vis, 1 - alpha, overlay, alpha, 0)[non_bg]

    # Draw detection boxes
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        label = det["label"]
        score = det["score"]
        risk  = det.get(
            "risk_level",
            NAVIGATION_CATEGORIES.get(det["label"], {}).get("risk", 0),
        )
        color = _RISK_BOX_COLORS.get(risk, _UNKNOWN_BOX_COLOR)

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        text = f"{label} {score:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(vis, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(vis, text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)

    return vis


# ═══════════════════════════════════════════════════════════════════
#  Semantic Mask Saving
# ═══════════════════════════════════════════════════════════════════

def save_semantic_mask(seg_map, output_path):
    """Save semantic segmentation mask as a colorized PNG."""
    h, w = seg_map.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id in range(len(VOC_CLASSES)):
        mask = seg_map == cls_id
        if mask.any():
            vis[mask] = _SEG_PALETTE[cls_id] if cls_id < len(_SEG_PALETTE) else [128, 128, 128]
    cv2.imwrite(output_path, vis)


# ═══════════════════════════════════════════════════════════════════
#  Main Pipeline
# ═══════════════════════════════════════════════════════════════════

def run_semantic_segmentation(args):
    results_dir = os.path.abspath(args.results)
    print("=" * 60)
    print("SEMANTIC SEGMENTATION — Object & Furniture Recognition")
    print("=" * 60)
    print(f"  Results dir: {results_dir}")

    # ── Load SLAM data ──────────────────────────────────────────
    summary_path = os.path.join(results_dir, "summary.json")
    if not os.path.isfile(summary_path):
        print(f"ERROR: summary.json not found in {results_dir}")
        sys.exit(1)

    with open(summary_path) as f:
        summary = json.load(f)

    cam = summary["camera"]
    video_path = summary.get("video")
    if not video_path or not os.path.isfile(video_path):
        # Try to find video in data/
        data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
        video_exts = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
        for entry in os.listdir(data_dir):
            if os.path.splitext(entry)[1].lower() in video_exts:
                video_path = os.path.join(data_dir, entry)
                break
    if not video_path or not os.path.isfile(video_path):
        print(f"ERROR: Cannot find video file")
        sys.exit(1)

    print(f"  Video: {video_path}")
    print(f"  Camera: {cam['width']}x{cam['height']}, fx={cam['fx']:.1f}")

    # Load keyframe data
    kf_ids = np.load(os.path.join(results_dir, "keyframe_ids.npy"))
    kf_poses = np.load(os.path.join(results_dir, "keyframe_poses.npy"))
    print(f"  Keyframes: {len(kf_ids)}")

    # Check for depth maps
    depth_dir = os.path.join(results_dir, "depth")
    has_depth = os.path.isdir(depth_dir) and os.path.isfile(
        os.path.join(depth_dir, "manifest.json")
    )
    if has_depth:
        with open(os.path.join(depth_dir, "manifest.json")) as f:
            depth_manifest = json.load(f)
        depth_frame_indices = set(depth_manifest.get("frame_indices", []))
        print(f"  Depth maps available: {len(depth_frame_indices)} frames")
    else:
        depth_frame_indices = set()
        print(f"  No depth maps found — 3D back-projection will be limited")

    # Subsample keyframes
    every_n = args.every_n
    kf_indices_to_process = list(range(0, len(kf_ids), every_n))
    print(f"  Processing {len(kf_indices_to_process)} keyframes (every {every_n})")

    # ── Setup output directories ─────────────────────────────────
    sem_dir = os.path.join(results_dir, "semantics")
    mask_dir = os.path.join(sem_dir, "semantic_masks")
    anno_dir = os.path.join(sem_dir, "annotated_frames")
    os.makedirs(mask_dir, exist_ok=True)
    os.makedirs(anno_dir, exist_ok=True)

    # ── Select device ────────────────────────────────────────────
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"  Device: MPS (Apple Silicon GPU)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"  Device: CUDA")
    else:
        device = torch.device("cpu")
        print(f"  Device: CPU")

    # ── Load models ──────────────────────────────────────────────
    if getattr(args, "legacy", False):
        print(f"\n  Loading detection model (FasterRCNN MobileNetV3)  [legacy mode]...")
        t0 = time.time()
        _frcnn, _frcnn_tf = load_detection_model(device)
        detect_fn = lambda bgr, rgb: run_detection(
            _frcnn, rgb, device, confidence_threshold=args.confidence
        )
        print(f"    Loaded in {time.time() - t0:.1f}s")
    else:
        print(f"\n  Loading YOLO detector (yolov8x)...")
        t0 = time.time()
        _yolo = YOLODetector(conf_threshold=args.confidence, device=device)
        detect_fn = lambda bgr, rgb: _yolo.detect(bgr)
        print(f"    Loaded in {time.time() - t0:.1f}s")

    print(f"  Loading segmentation model (DeepLabV3 MobileNetV3)...")
    t0 = time.time()
    seg_model, seg_transform = load_segmentation_model(device)
    print(f"    Loaded in {time.time() - t0:.1f}s")

    # ── Open video ───────────────────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video: {video_path}")
        sys.exit(1)

    scale_factor = summary.get("scale_factor")
    target_w, target_h = int(cam["width"]), int(cam["height"])

    # ── Process keyframes ────────────────────────────────────────
    print(f"\n  Processing keyframes...")
    t_start = time.time()

    all_detections = {}  # keyframe_idx -> list of detections
    all_seg_stats = {}   # keyframe_idx -> dict of class pixel counts
    all_objects_3d = []  # list of 3D-positioned objects

    # Class occurrence counter
    class_counts = {}

    for proc_idx, kf_local_idx in enumerate(kf_indices_to_process):
        kf_video_idx = int(kf_ids[kf_local_idx])
        kf_pose = kf_poses[kf_local_idx]

        # Read frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, kf_video_idx)
        ret, frame_bgr = cap.read()
        if not ret or frame_bgr is None:
            continue

        # Resize to SLAM resolution
        if frame_bgr.shape[1] != target_w or frame_bgr.shape[0] != target_h:
            frame_bgr = cv2.resize(frame_bgr, (target_w, target_h),
                                   interpolation=cv2.INTER_AREA)

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # ── Object Detection ─────────────────────────────────────
        detections = detect_fn(frame_bgr, frame_rgb)

        # Count classes
        for det in detections:
            cls = det["label"]
            class_counts[cls] = class_counts.get(cls, 0) + 1

        # ── Semantic Segmentation ────────────────────────────────
        seg_map, seg_conf = run_segmentation(seg_model, frame_rgb, device)

        # Compute pixel counts per class
        seg_stats = {}
        for cls_id in range(1, len(VOC_CLASSES)):
            count = int((seg_map == cls_id).sum())
            if count > 0:
                seg_stats[VOC_CLASSES[cls_id]] = count

        # ── 3D Back-Projection ───────────────────────────────────
        depth_map = None
        depth_path = os.path.join(depth_dir, f"depth_{kf_video_idx:06d}.npy")
        if os.path.isfile(depth_path):
            depth_map = np.load(depth_path)

        for det in detections:
            if depth_map is not None:
                pos_3d, min_d, med_d = backproject_detection_to_3d(
                    det["bbox"], depth_map, kf_pose, cam
                )
            else:
                pos_3d, min_d, med_d = None, None, None

            det["position_3d"] = pos_3d
            det["min_depth"] = min_d
            det["median_depth"] = med_d

            if pos_3d is not None:
                all_objects_3d.append({
                    "label": det["label"],
                    "score": det["score"],
                    "position_3d": pos_3d,
                    "min_depth": min_d,
                    "median_depth": med_d,
                    "keyframe_idx": kf_video_idx,
                })

        # Store results
        all_detections[str(kf_video_idx)] = detections
        all_seg_stats[str(kf_video_idx)] = seg_stats

        # ── Save visualizations ──────────────────────────────────
        # Annotated frame
        anno = draw_annotated_frame(frame_bgr, detections, seg_map)
        anno_path = os.path.join(anno_dir, f"annotated_{kf_video_idx:06d}.jpg")
        cv2.imwrite(anno_path, anno, [cv2.IMWRITE_JPEG_QUALITY, 85])

        # Semantic mask
        mask_path = os.path.join(mask_dir, f"segmask_{kf_video_idx:06d}.png")
        save_semantic_mask(seg_map, mask_path)

        # Progress
        if proc_idx % 5 == 0 or proc_idx == len(kf_indices_to_process) - 1:
            elapsed = time.time() - t_start
            fps = (proc_idx + 1) / elapsed if elapsed > 0 else 0
            n_det = len(detections)
            n_seg = len(seg_stats)
            print(f"    KF {kf_video_idx:5d} ({proc_idx + 1}/{len(kf_indices_to_process)}) | "
                  f"Det: {n_det:2d} objects | Seg: {n_seg:2d} classes | "
                  f"{fps:.1f} KF/s")

    cap.release()
    total_time = time.time() - t_start

    # ── Merge 3D objects ─────────────────────────────────────────
    print(f"\n  Merging 3D detections into object inventory...")
    object_inventory = merge_3d_objects(all_objects_3d, merge_radius=args.merge_radius)
    print(f"  {len(all_objects_3d)} raw detections → {len(object_inventory)} unique objects")

    # ── Save results ─────────────────────────────────────────────
    print(f"\n  Saving results...")

    # Per-keyframe detections
    det_path = os.path.join(sem_dir, "detections.json")
    # Convert detections for JSON (remove numpy types)
    det_save = {}
    for kf_key, dets in all_detections.items():
        det_save[kf_key] = []
        for d in dets:
            d_clean = {k: v for k, v in d.items()}
            det_save[kf_key].append(d_clean)
    with open(det_path, "w") as f:
        json.dump(det_save, f, indent=2)

    # 3D object map
    obj_map_path = os.path.join(sem_dir, "object_map_3d.json")
    with open(obj_map_path, "w") as f:
        json.dump(object_inventory, f, indent=2)

    # Object inventory (summary table)
    inv_path = os.path.join(sem_dir, "object_inventory.json")
    inventory_summary = []
    for obj in object_inventory:
        inventory_summary.append({
            "instance_id": obj["instance_id"],
            "label": obj["label"],
            "position_3d": [round(v, 3) for v in obj["position_3d"]],
            "confidence": obj["confidence"],
            "observations": obj["num_observations"],
            "depth_m": obj["median_depth_m"],
            "risk_level": obj["risk_level"],
            "type": obj["object_type"],
            "movable": obj["movable"],
        })
    with open(inv_path, "w") as f:
        json.dump(inventory_summary, f, indent=2)

    # Segmentation statistics
    seg_path = os.path.join(sem_dir, "segmentation_stats.json")
    with open(seg_path, "w") as f:
        json.dump(all_seg_stats, f, indent=2)

    # Overall summary
    summary_data = {
        "processing_time_sec": round(total_time, 2),
        "keyframes_processed": len(kf_indices_to_process),
        "total_2d_detections": sum(len(d) for d in all_detections.values()),
        "total_3d_objects": len(all_objects_3d),
        "unique_objects": len(object_inventory),
        "detection_confidence_threshold": args.confidence,
        "merge_radius_m": args.merge_radius,
        "device": str(device),
        "class_occurrence_counts": class_counts,
        "unique_classes_detected": sorted(set(class_counts.keys())),
        "objects_by_type": {},
        "risk_summary": {
            "dynamic_objects": sum(1 for o in object_inventory if o["risk_level"] >= 3),
            "movable_obstacles": sum(1 for o in object_inventory
                                     if o["movable"] and o["risk_level"] >= 1),
            "static_furniture": sum(1 for o in object_inventory
                                    if not o["movable"] and o["risk_level"] >= 1),
        },
    }

    # Count objects by type
    for obj in object_inventory:
        t = obj["object_type"]
        summary_data["objects_by_type"][t] = summary_data["objects_by_type"].get(t, 0) + 1

    summary_out = os.path.join(sem_dir, "semantic_summary.json")
    with open(summary_out, "w") as f:
        json.dump(summary_data, f, indent=2)

    # ── Print summary ────────────────────────────────────────────
    print(f"\n  Done in {total_time:.1f}s "
          f"({len(kf_indices_to_process) / total_time:.1f} KF/s)")

    print(f"\n  Object Inventory ({len(object_inventory)} unique objects):")
    print(f"  {'ID':>3s}  {'Label':<18s} {'Conf':>5s} {'Obs':>4s} "
          f"{'Depth':>6s} {'Risk':>4s} {'Type':<10s}")
    print(f"  {'─' * 3}  {'─' * 18} {'─' * 5} {'─' * 4} "
          f"{'─' * 6} {'─' * 4} {'─' * 10}")

    for obj in object_inventory[:20]:
        depth_str = f"{obj['median_depth_m']:.1f}m" if obj["median_depth_m"] else "  —"
        risk_str = "●" * obj["risk_level"] if obj["risk_level"] > 0 else "○"
        print(f"  {obj['instance_id']:3d}  {obj['label']:<18s} "
              f"{obj['confidence']:>5.0%} {obj['num_observations']:>4d} "
              f"{depth_str:>6s} {risk_str:>4s} {obj['object_type']:<10s}")

    if len(object_inventory) > 20:
        print(f"  ... and {len(object_inventory) - 20} more objects")

    print(f"\n  Risk Summary:")
    rs = summary_data["risk_summary"]
    print(f"    Dynamic objects (people/animals): {rs['dynamic_objects']}")
    print(f"    Movable obstacles:                {rs['movable_obstacles']}")
    print(f"    Static furniture/fixtures:         {rs['static_furniture']}")

    print(f"\n  Output: {sem_dir}/")
    print(f"    detections.json           — per-keyframe 2D detections")
    print(f"    object_map_3d.json        — 3D object map with positions")
    print(f"    object_inventory.json     — deduplicated scene inventory")
    print(f"    segmentation_stats.json   — per-keyframe pixel class counts")
    print(f"    semantic_summary.json     — overall statistics")
    print(f"    annotated_frames/         — keyframes with detection overlays")
    print(f"    semantic_masks/           — per-keyframe semantic masks")

    print(f"\n  Next step:")
    print(f"    python navigation_metrics.py --results {results_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Semantic Object & Furniture Recognition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results", type=str, required=True,
                        help="Path to SLAM results directory")
    parser.add_argument("--confidence", type=float, default=0.4,
                        help="Detection confidence threshold (default: 0.4)")
    parser.add_argument("--every-n", type=int, default=1,
                        help="Process every Nth keyframe (default: 1 = all)")
    parser.add_argument("--merge-radius", type=float, default=0.5,
                        help="3D merge radius for deduplication (default: 0.5m)")
    parser.add_argument("--legacy", action="store_true",
                        help="Use FasterRCNN MobileNetV3 instead of YOLO (legacy)")

    args = parser.parse_args()
    args.results = resolve_results_dir(args.results)

    if not os.path.isdir(args.results):
        print(f"ERROR: Results directory not found: {args.results}")
        sys.exit(1)

    run_semantic_segmentation(args)


if __name__ == "__main__":
    main()
