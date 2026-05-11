#!/usr/bin/env python3
"""
Compact 2D Semantic Danger Map for Real-time Streaming
=======================================================
Grid-based bird's-eye view floor danger map.

  Grid:     400 × 400 cells
  Cell:     5 cm × 5 cm  → 20 m × 20 m total area
  Storage:  ~50-100 KB compressed (.npz) per session

Danger levels (stored per cell):
  0 = SAFE       — explored floor, no hazard
  1 = CAUTION    — wall / structural obstacle nearby
  2 = FURNITURE  — static furniture detected by YOLO
  3 = DYNAMIC    — person or moving object detected by YOLO
  255= UNKNOWN   — not yet visited

Auto-saves every N frames and on clean shutdown.
Loads previous session on startup if a save path is given.
"""

import os
import numpy as np
import cv2

try:
    from semantic_segmentation import NAVIGATION_CATEGORIES
except ImportError:
    NAVIGATION_CATEGORIES = {}

# ── Danger constants ──────────────────────────────────────────────────────────
DANGER_UNKNOWN   = 255
DANGER_SAFE      = 0
DANGER_CAUTION   = 1
DANGER_FURNITURE = 2
DANGER_DYNAMIC   = 3

# BGR colors for rendering
_DANGER_BGR = {
    DANGER_UNKNOWN:   (40,  40,  40 ),   # dark gray  — unexplored
    DANGER_SAFE:      (30, 160,  30 ),   # green      — safe floor
    DANGER_CAUTION:   (0,  200, 200 ),   # yellow     — caution
    DANGER_FURNITURE: (0,  130, 255 ),   # orange     — furniture
    DANGER_DYNAMIC:   (20,  20, 220 ),   # red        — person / animal
}


class SemanticMap2D:
    """
    400×400 grid (5 cm/cell → 20 m × 20 m area).
    Each cell stores danger level (uint8) and last-update frame index (uint32).

    Usage:
        sem_map = SemanticMap2D()
        sem_map.update_from_frame(depth_map, intrinsics, detections,
                                  camera_pose=Twc, frame_idx=i)
        bev_img = sem_map.get_danger_image(480, 480)
        sem_map.save("semantic_map.npz")
    """

    def __init__(self, grid_size: int = 400, cell_size: float = 0.05):
        self.grid_size = grid_size
        self.cell_size = cell_size
        self.half      = grid_size // 2

        self.danger      = np.full((grid_size, grid_size), DANGER_UNKNOWN, dtype=np.uint8)
        self.age         = np.zeros((grid_size, grid_size), dtype=np.uint32)
        self.frame_count = 0

        # World-space origin: (x_world, z_world) at grid centre
        self._origin: "tuple[float, float] | None" = None

    # ── coordinate helpers ────────────────────────────────────────────────────

    def _world_to_rc(self, x_w: np.ndarray, z_w: np.ndarray):
        """World (x, z) arrays → grid (row, col) arrays (int32)."""
        if self._origin is None:
            self._origin = (float(x_w.flat[0]), float(z_w.flat[0]))
        ox, oz = self._origin
        col = ((x_w - ox) / self.cell_size + self.half).astype(np.int32)
        row = ((z_w - oz) / self.cell_size + self.half).astype(np.int32)
        return row, col

    def _cam_to_rc(self, x_c: np.ndarray, z_c: np.ndarray):
        """Camera-relative (x, z) → grid (row, col) with camera at centre."""
        col = (x_c / self.cell_size + self.half).astype(np.int32)
        row = (z_c / self.cell_size + self.half).astype(np.int32)
        return row, col

    def _paint(self, rows: np.ndarray, cols: np.ndarray,
               danger: int, frame_idx: int):
        """
        Vectorised paint: upgrade cell danger level (never downgrade explored cells).
        UNKNOWN cells can always be overwritten.
        """
        G = self.grid_size
        in_bounds = (rows >= 0) & (rows < G) & (cols >= 0) & (cols < G)
        r, c = rows[in_bounds], cols[in_bounds]
        upgrade = (self.danger[r, c] == DANGER_UNKNOWN) | (self.danger[r, c] < danger)
        self.danger[r[upgrade], c[upgrade]] = danger
        self.age[r, c] = frame_idx

    # ── public API ────────────────────────────────────────────────────────────

    def update_from_frame(
        self,
        depth_map:   np.ndarray,           # HxW float32 metres
        intrinsics:  dict,                 # {fx, fy, cx, cy}
        detections:  list       = None,    # [{label, bbox, risk_level?, …}]
        camera_pose: np.ndarray = None,    # 4×4 Twc; None → camera-centred
        frame_idx:   int        = 0,
    ):
        """
        Back-project the depth map onto the floor plane and update the danger grid.
        YOLO detections add FURNITURE / DYNAMIC markers around each detection centre.
        """
        self.frame_count += 1
        fx, fy = intrinsics["fx"], intrinsics["fy"]
        cx, cy = intrinsics["cx"], intrinsics["cy"]
        H, W   = depth_map.shape
        using_world = camera_pose is not None and np.all(np.isfinite(camera_pose))

        # ── Sub-sample depth (every 8th pixel for real-time speed) ────────────
        step = 8
        u = np.arange(0, W, step)
        v = np.arange(0, H, step)
        uu, vv = np.meshgrid(u, v)
        d = depth_map[vv, uu]
        valid = (d > 0.05) & (d < 10.0)

        Xc =  (uu[valid] - cx) * d[valid] / fx
        Yc =  (vv[valid] - cy) * d[valid] / fy
        Zc =  d[valid]

        if using_world:
            pts = np.stack([Xc, Yc, Zc, np.ones_like(Xc)], axis=1)  # Nx4
            pw  = (camera_pose @ pts.T).T                             # Nx4
            Xw, Yw, Zw = pw[:, 0], pw[:, 1], pw[:, 2]
        else:
            # Camera-centred: reset origin so camera stays at map centre
            self._origin = None
            Xw, Yw, Zw = Xc, Yc, Zc

        # ── Estimate floor Y (camera-Y) level ────────────────────────────────
        lower_v = vv[valid] >= (H * 0.75)
        floor_y = float(np.median(Yw[lower_v]) if lower_v.sum() > 20 else np.median(Yw))

        floor_mask = np.abs(Yw - floor_y) < 0.25   # within 25 cm of floor
        wall_mask  = (~floor_mask) & (Zw < 6.0)    # non-floor points in range

        # ── Paint floor cells as SAFE ─────────────────────────────────────────
        if floor_mask.any():
            rows, cols = (
                self._world_to_rc(Xw[floor_mask], Zw[floor_mask]) if using_world
                else self._cam_to_rc(Xc[floor_mask], Zc[floor_mask])
            )
            self._paint(rows, cols, DANGER_SAFE, frame_idx)

        # ── Paint obstacle cells as CAUTION ──────────────────────────────────
        if wall_mask.any():
            rows, cols = (
                self._world_to_rc(Xw[wall_mask], Zw[wall_mask]) if using_world
                else self._cam_to_rc(Xc[wall_mask], Zc[wall_mask])
            )
            self._paint(rows, cols, DANGER_CAUTION, frame_idx)

        # ── Paint YOLO detections ─────────────────────────────────────────────
        if detections:
            radius = max(2, int(0.4 / self.cell_size))   # ≈ 40 cm footprint
            for det in detections:
                label = det["label"]
                risk  = det.get(
                    "risk_level",
                    NAVIGATION_CATEGORIES.get(label, {}).get("risk", 1),
                )
                danger = DANGER_DYNAMIC if risk >= 3 else DANGER_FURNITURE

                x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
                x1c, y1c = max(0, x1), max(0, y1)
                x2c, y2c = min(W, x2), min(H, y2)
                if x2c <= x1c or y2c <= y1c:
                    continue

                patch_d = depth_map[y1c:y2c, x1c:x2c]
                valid_d = patch_d[(patch_d > 0.05) & (patch_d < 10.0)]
                if len(valid_d) < 3:
                    continue

                med_d = float(np.median(valid_d))
                cxd   = (x1 + x2) / 2.0
                cyd   = (y1 + y2) / 2.0
                Xdet  = (cxd - cx) * med_d / fx
                Zdet  = med_d

                if using_world:
                    Ydet  = (cyd - cy) * med_d / fy
                    pt    = camera_pose @ np.array([Xdet, Ydet, Zdet, 1.0])
                    dr, dc = self._world_to_rc(np.array([pt[0]]), np.array([pt[2]]))
                else:
                    dr, dc = self._cam_to_rc(np.array([Xdet]), np.array([Zdet]))

                rr = np.arange(dr[0] - radius, dr[0] + radius + 1)
                cc = np.arange(dc[0] - radius, dc[0] + radius + 1)
                rrg, ccg = np.meshgrid(rr, cc)
                self._paint(rrg.ravel(), ccg.ravel(), danger, frame_idx)

    def get_danger_image(self, width: int, height: int) -> np.ndarray:
        """
        Render the current danger grid as a BGR BEV image (width × height).
        Camera / map origin is shown at the image centre (white cross).
        """
        G   = self.grid_size
        img = np.zeros((G, G, 3), dtype=np.uint8)

        for level, bgr in _DANGER_BGR.items():
            mask = self.danger == level
            if mask.any():
                img[mask] = bgr

        # Camera marker
        cv2.drawMarker(img, (self.half, self.half),
                       (255, 255, 255), cv2.MARKER_CROSS, 14, 2)

        out = cv2.resize(img, (width, height), interpolation=cv2.INTER_NEAREST)

        # Legend
        legend = [
            ("Safe floor",      _DANGER_BGR[DANGER_SAFE]),
            ("Caution",         _DANGER_BGR[DANGER_CAUTION]),
            ("Furniture",       _DANGER_BGR[DANGER_FURNITURE]),
            ("Person / Dynamic", _DANGER_BGR[DANGER_DYNAMIC]),
        ]
        y = 18
        for txt, bgr in legend:
            cv2.rectangle(out, (8, y - 10), (22, y + 2), bgr, -1)
            cv2.putText(out, txt, (27, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.37,
                        (230, 230, 230), 1, cv2.LINE_AA)
            y += 17

        # Scale bar
        map_m  = self.grid_size * self.cell_size   # total map metres
        scale_m = 5.0
        bar_px  = int(scale_m / map_m * width)
        bx, by  = 10, height - 14
        cv2.line(out, (bx, by), (bx + bar_px, by), (220, 220, 220), 2)
        cv2.putText(out, f"{scale_m:.0f} m",
                    (bx + bar_px + 4, by + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    (220, 220, 220), 1, cv2.LINE_AA)

        # Title
        cv2.putText(out, "Floor Danger Map (BEV)",
                    (width // 2 - 82, height - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37,
                    (180, 180, 180), 1, cv2.LINE_AA)

        return out

    def reset(self):
        """Clear the map (new scene)."""
        self.danger[:]   = DANGER_UNKNOWN
        self.age[:]      = 0
        self.frame_count = 0
        self._origin     = None

    def save(self, path: str):
        """Save map state to compressed .npz (~50-100 KB)."""
        meta = np.array([
            float(self.grid_size),
            float(self.cell_size),
            float(self._origin[0]) if self._origin else 0.0,
            float(self._origin[1]) if self._origin else 0.0,
            1.0 if self._origin is not None else 0.0,
            float(self.frame_count),
        ])
        np.savez_compressed(path, danger=self.danger, age=self.age, meta=meta)

    @classmethod
    def load(cls, path: str) -> "SemanticMap2D":
        """Load map state from .npz file."""
        data = np.load(path, allow_pickle=True)
        meta = data["meta"]
        obj  = cls(grid_size=int(meta[0]), cell_size=float(meta[1]))
        obj.danger      = data["danger"]
        obj.age         = data["age"]
        obj.frame_count = int(meta[5])
        if meta[4]:
            obj._origin = (float(meta[2]), float(meta[3]))
        return obj
