#!/usr/bin/env python3
"""
Real-time Visual Odometry + Incremental 3D Map
================================================
Lightweight monocular VO using OpenCV ORB features:
  - Detects features each frame
  - Matches to previous frame
  - If a depth map is available: uses PnP (metric scale)
  - If no depth: uses Essential-matrix decomposition (scale-ambiguous)
  - Accumulates colored 3D points in a rolling buffer (200 k max → ~5 MB RAM)
  - Semantic coloring: floor=brown, wall=steel-blue, YOLO-furniture=orange, person=red

Designed to run in a background thread and be consumed by realtime_stream.py.

Thread safety:
  All public methods that read/write shared state hold self._lock.

Usage:
    from realtime_vo_map import RealtimeVO, RealtimeMap3D

    intrinsics = {"fx": 600, "fy": 600, "cx": 320, "cy": 240}
    vo   = RealtimeVO(intrinsics)
    map3d = RealtimeMap3D(max_points=200_000)

    for frame_bgr, depth_map, detections in stream:
        pose  = vo.track(frame_bgr, depth_map)       # 4×4 Twc
        map3d.add_frame(frame_bgr, depth_map, intrinsics, pose, detections)

    top_down = map3d.render_top_down(600, 600)       # BGR image
    map3d.save("live_map.npz")
"""

import threading
import numpy as np
import cv2

try:
    from semantic_segmentation import NAVIGATION_CATEGORIES
except ImportError:
    NAVIGATION_CATEGORIES = {}

# ── Semantic point colors (BGR) ───────────────────────────────────────────────
_COLOR_FLOOR     = np.array([43,  90,  139], dtype=np.uint8)   # brown
_COLOR_WALL      = np.array([180, 130,  70], dtype=np.uint8)   # steel-blue
_COLOR_FURNITURE = np.array([0,  140,  255], dtype=np.uint8)   # orange
_COLOR_DYNAMIC   = np.array([20,   20, 220], dtype=np.uint8)   # red
_COLOR_DEFAULT   = np.array([160, 160, 160], dtype=np.uint8)   # gray


# ════════════════════════════════════════════════════════════════════════
#  Lightweight Monocular VO
# ════════════════════════════════════════════════════════════════════════

class RealtimeVO:
    """
    Frame-to-frame ORB-based visual odometry with optional metric scale recovery.

    When a depth map is supplied:
      - Back-projects detected keypoints in frame t-1 to 3D using the depth map
      - Runs PnP to find the relative pose from frame t-1 to t (metric scale)

    Without depth:
      - Recovers pose via essential-matrix decomposition (unit-norm translation)
    """

    def __init__(self, intrinsics: dict):
        self.fx = intrinsics["fx"]
        self.fy = intrinsics["fy"]
        self.cx = intrinsics["cx"]
        self.cy = intrinsics["cy"]
        self.K  = np.array([
            [self.fx, 0,       self.cx],
            [0,       self.fy, self.cy],
            [0,       0,       1      ],
        ], dtype=np.float64)

        self.orb = cv2.ORB_create(
            nfeatures=1200,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=15,
            patchSize=31,
        )
        self.bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        # Previous-frame state
        self._prev_gray  = None
        self._prev_kps   = None
        self._prev_desc  = None
        self._prev_depth = None   # depth map of previous frame (optional)

        # Current accumulated pose (Twc: camera-to-world, CV convention)
        self.pose   = np.eye(4, dtype=np.float64)
        self._lock  = threading.Lock()
        self.is_lost = False
        self._fail_count = 0

    def track(self, frame_bgr: np.ndarray,
              depth_map: np.ndarray = None) -> np.ndarray:
        """
        Track one frame.
        Returns current Twc 4×4 (copy, thread-safe).
        """
        gray  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        kps, desc = self.orb.detectAndCompute(gray, None)

        with self._lock:
            # First frame or reinitialise after loss
            if (self._prev_kps is None
                    or desc is None
                    or len(kps) < 10
                    or self._prev_desc is None):
                self._store(gray, kps, desc, depth_map)
                return self.pose.copy()

            # ── Feature matching ────────────────────────────────────────────
            matches = self.bf.knnMatch(self._prev_desc, desc, k=2)
            good = [m for pair in matches if len(pair) == 2
                    for m, n in [pair] if m.distance < 0.75 * n.distance]

            if len(good) < 10:
                self._fail_count += 1
                if self._fail_count > 5:
                    self.is_lost = True
                self._store(gray, kps, desc, depth_map)
                return self.pose.copy()

            self.is_lost   = False
            self._fail_count = 0

            pts1 = np.float64([self._prev_kps[m.queryIdx].pt for m in good])
            pts2 = np.float64([kps[m.trainIdx].pt          for m in good])

            # ── Metric PnP (when previous-frame depth is available) ─────────
            updated = False
            if self._prev_depth is not None:
                updated = self._track_pnp(pts1, pts2, kps, depth_map)

            # ── Fallback: Essential matrix (unit-norm translation) ──────────
            if not updated:
                self._track_essential(pts1, pts2)

            self._store(gray, kps, desc, depth_map)
            return self.pose.copy()

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _store(self, gray, kps, desc, depth_map):
        self._prev_gray  = gray
        self._prev_kps   = kps
        self._prev_desc  = desc
        self._prev_depth = depth_map

    def _track_pnp(self, pts1, pts2, curr_kps, curr_depth) -> bool:
        """PnP with 3-D points from previous-frame depth. Returns success."""
        pts3d, pts2d_curr = [], []
        H, W = self._prev_depth.shape
        for i, pt1 in enumerate(pts1[:300]):
            px, py = int(round(pt1[0])), int(round(pt1[1]))
            if not (0 <= py < H and 0 <= px < W):
                continue
            d = float(self._prev_depth[py, px])
            if not (0.05 < d < 10.0):
                continue
            x3d = (pt1[0] - self.cx) * d / self.fx
            y3d = (pt1[1] - self.cy) * d / self.fy
            pts3d.append([x3d, y3d, d])
            pts2d_curr.append(pts2[i])

        if len(pts3d) < 6:
            return False

        pts3d_arr = np.array(pts3d,     dtype=np.float64)
        pts2d_arr = np.array(pts2d_curr, dtype=np.float64)

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts3d_arr, pts2d_arr, self.K, None,
            iterationsCount=150,
            reprojectionError=3.0,
            confidence=0.995,
        )
        if not ok or inliers is None or len(inliers) < 6:
            return False

        R_rel, _ = cv2.Rodrigues(rvec)
        t_rel    = tvec.ravel()

        # solvePnP returns R, t such that  X_cam = R @ X_world + t
        # where "world" = previous camera frame.
        # So T_curr_prev = [R | t], and T_prev_curr = [R^T | -R^T t]
        T_prev_curr = np.eye(4, dtype=np.float64)
        T_prev_curr[:3, :3] = R_rel.T
        T_prev_curr[:3, 3]  = -(R_rel.T @ t_rel)

        # Sanity-check: reject very large jumps (> 2 m or > 45° rotation)
        angle = float(np.arccos(np.clip(
            (np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0
        )))
        dist  = float(np.linalg.norm(t_rel))
        if dist > 2.0 or angle > np.radians(45):
            return False

        self.pose = self.pose @ T_prev_curr
        return True

    def _track_essential(self, pts1, pts2):
        """Essential-matrix decomposition (unit translation)."""
        E, mask = cv2.findEssentialMat(
            pts1, pts2, self.K,
            method=cv2.RANSAC, prob=0.999, threshold=1.0,
        )
        if E is None or mask is None:
            return

        in_mask = mask.ravel() == 1
        if in_mask.sum() < 8:
            return

        _, R, t, _ = cv2.recoverPose(E, pts1[in_mask], pts2[in_mask], self.K)

        angle = float(np.arccos(np.clip(
            (np.trace(R) - 1.0) / 2.0, -1.0, 1.0
        )))
        if angle > np.radians(45):
            return

        T_prev_curr = np.eye(4, dtype=np.float64)
        T_prev_curr[:3, :3] = R.T
        T_prev_curr[:3, 3]  = -(R.T @ t.ravel())
        self.pose = self.pose @ T_prev_curr

    def reset(self):
        """Reset VO to identity pose (new scene)."""
        with self._lock:
            self.pose        = np.eye(4, dtype=np.float64)
            self._prev_gray  = None
            self._prev_kps   = None
            self._prev_desc  = None
            self._prev_depth = None
            self.is_lost     = False
            self._fail_count = 0


# ════════════════════════════════════════════════════════════════════════
#  Incremental 3D Point Map
# ════════════════════════════════════════════════════════════════════════

class RealtimeMap3D:
    """
    Rolling colored 3-D point buffer accumulated from depth maps + VO poses.

    Semantic coloring:
      - Floor pixels (near floor Y) → brown
      - Wall pixels (non-floor, non-detected) → steel-blue
      - YOLO furniture bboxes → orange
      - YOLO person/dynamic bboxes → red

    Limits total stored points to max_points (drops oldest when full).
    Thread-safe for add_frame() / render_top_down() concurrent access.
    """

    def __init__(self, max_points: int = 200_000):
        self.max_points = max_points
        self._pts    = np.zeros((max_points, 3), dtype=np.float32)
        self._colors = np.zeros((max_points, 3), dtype=np.uint8)   # BGR
        self._write_ptr = 0    # circular write position
        self._n_valid   = 0    # how many valid points are stored
        self._lock      = threading.Lock()

    def add_frame(
        self,
        frame_bgr:   np.ndarray,           # HxW x3 uint8
        depth_map:   np.ndarray,           # HxW float32 metres
        intrinsics:  dict,
        camera_pose: np.ndarray,           # 4×4 Twc
        detections:  list = None,          # [{label, bbox, risk_level?, …}]
        max_new_pts: int  = 2000,
    ):
        """
        Unproject a sub-sampled depth map to world space, assign semantic colors,
        and append to the rolling buffer.
        """
        if not np.all(np.isfinite(camera_pose)):
            return

        fx, fy = intrinsics["fx"], intrinsics["fy"]
        cx, cy = intrinsics["cx"], intrinsics["cy"]
        H, W   = depth_map.shape

        # Build a label mask for YOLO detections (0 = no detection)
        # 1 = furniture, 2 = dynamic
        det_mask = np.zeros((H, W), dtype=np.uint8)
        if detections:
            for det in detections:
                label = det["label"]
                risk  = det.get(
                    "risk_level",
                    NAVIGATION_CATEGORIES.get(label, {}).get("risk", 1),
                )
                x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(W, x2), min(H, y2)
                tag = 2 if risk >= 3 else 1
                if x2 > x1 and y2 > y1:
                    det_mask[y1:y2, x1:x2] = np.maximum(
                        det_mask[y1:y2, x1:x2], tag
                    )

        # Sub-sample depth grid
        step = max(1, int(np.sqrt(H * W / max_new_pts)))
        u = np.arange(0, W, step)
        v = np.arange(0, H, step)
        uu, vv = np.meshgrid(u, v)
        d = depth_map[vv, uu]
        valid = (d > 0.05) & (d < 10.0)

        Xc = (uu[valid] - cx) * d[valid] / fx
        Yc = (vv[valid] - cy) * d[valid] / fy
        Zc = d[valid]

        pts_cam = np.stack([Xc, Yc, Zc, np.ones_like(Xc)], axis=1)  # Nx4
        pts_w   = (camera_pose @ pts_cam.T).T                         # Nx4

        # ── Classify each point ───────────────────────────────────────────────
        Yw = pts_w[:, 1]
        vv_v  = vv[valid]
        uu_v  = uu[valid]
        tags  = det_mask[vv_v, uu_v]

        # Estimate floor Y
        lower_v = vv_v >= (H * 0.75)
        floor_y = float(np.median(Yw[lower_v]) if lower_v.sum() > 20 else np.median(Yw))

        floor_mask = np.abs(Yw - floor_y) < 0.25
        wall_mask  = (~floor_mask) & (Zc < 6.0) & (tags == 0)

        # Build color array
        colors = np.full((pts_w.shape[0], 3), _COLOR_DEFAULT, dtype=np.uint8)
        colors[floor_mask]           = _COLOR_FLOOR
        colors[wall_mask]            = _COLOR_WALL
        colors[(tags == 1) & ~floor_mask] = _COLOR_FURNITURE
        colors[(tags == 2) & ~floor_mask] = _COLOR_DYNAMIC

        pts_3d = pts_w[:, :3].astype(np.float32)

        with self._lock:
            n = len(pts_3d)
            if n == 0:
                return
            n = min(n, self.max_points)
            end = (self._write_ptr + n) % self.max_points

            if end > self._write_ptr:
                self._pts[self._write_ptr:end]    = pts_3d[:n]
                self._colors[self._write_ptr:end] = colors[:n]
            else:
                # Wrap around
                first = self.max_points - self._write_ptr
                self._pts[self._write_ptr:]    = pts_3d[:first]
                self._colors[self._write_ptr:] = colors[:first]
                self._pts[:end]    = pts_3d[first:n]
                self._colors[:end] = colors[first:n]

            self._write_ptr = end
            self._n_valid   = min(self._n_valid + n, self.max_points)

    def render_top_down(self, width: int, height: int,
                        meters_shown: float = 12.0) -> np.ndarray:
        """
        Project the accumulated 3D point cloud top-down (XZ plane) to a BGR image.
        Camera origin (0,0,0 in world space) is at image centre.
        """
        img = np.full((height, width, 3), 30, dtype=np.uint8)  # dark background

        with self._lock:
            if self._n_valid == 0:
                return img
            pts    = self._pts[:self._n_valid].copy()
            colors = self._colors[:self._n_valid].copy()

        # Project to image: X → col, Z → row  (floor points at floor_y)
        scale = width / (2.0 * meters_shown)
        col = (( pts[:, 0]) * scale + width  / 2).astype(np.int32)
        row = (( pts[:, 2]) * scale + height / 2).astype(np.int32)

        in_bounds = (col >= 0) & (col < width) & (row >= 0) & (row < height)
        img[row[in_bounds], col[in_bounds]] = colors[in_bounds]

        # Camera marker at centre
        cv2.drawMarker(img, (width // 2, height // 2),
                       (255, 255, 255), cv2.MARKER_CROSS, 14, 2)

        # Legend
        legend = [
            ("Floor",     _COLOR_FLOOR),
            ("Wall",      _COLOR_WALL),
            ("Furniture", _COLOR_FURNITURE),
            ("Person",    _COLOR_DYNAMIC),
        ]
        y = 18
        for txt, bgr in legend:
            cv2.rectangle(img, (8, y - 10), (22, y + 2), bgr.tolist(), -1)
            cv2.putText(img, txt, (27, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.37,
                        (200, 200, 200), 1, cv2.LINE_AA)
            y += 17

        txt = f"{self._n_valid:,} pts"
        cv2.putText(img, txt, (10, height - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    (160, 160, 160), 1, cv2.LINE_AA)
        return img

    def save(self, path: str):
        """Save point buffer to compressed .npz."""
        with self._lock:
            n = self._n_valid
            np.savez_compressed(
                path,
                pts    = self._pts[:n],
                colors = self._colors[:n],
            )

    def load(self, path: str):
        """Load from a previous .npz save (merges into current buffer)."""
        data = np.load(path)
        pts    = data["pts"]
        colors = data["colors"]
        # Add in chunks
        chunk = 5000
        for i in range(0, len(pts), chunk):
            with self._lock:
                n   = len(pts[i:i + chunk])
                end = (self._write_ptr + n) % self.max_points
                if end > self._write_ptr:
                    self._pts[self._write_ptr:end]    = pts[i:i + n]
                    self._colors[self._write_ptr:end] = colors[i:i + n]
                else:
                    first = self.max_points - self._write_ptr
                    self._pts[self._write_ptr:]    = pts[i:i + first]
                    self._colors[self._write_ptr:] = colors[i:i + first]
                    self._pts[:end]    = pts[i + first:i + n]
                    self._colors[:end] = colors[i + first:i + n]
                self._write_ptr = end
                self._n_valid   = min(self._n_valid + n, self.max_points)
