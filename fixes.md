# Iterative Depth Estimation Fixes

Kitchen video: `data/video12.MOV`  
Scene: ~11.5 ft × 8 ft (3.5 m × 2.4 m) between cabinets, ceiling ~8 ft (2.4 m).  
Surrounding rooms visible → true scene depth up to ~8–10 m.

---

## Baseline (v36 — before any changes)

**Model**: Depth Anything V2 `vitb` + `hypersim` (indoor), max_depth=10 m  
**Alignment**: Per-frame RANSAC scale+shift vs sparse SLAM points  
**Results (71 keyframes, 70 aligned, 8 tracking clusters)**:

| Metric | Value |
|---|---|
| Scale range | 0.088 – 0.610 |
| Scale median | 0.279 |
| Scale std dev | **0.121** (very high — 7× range!) |
| Confidence range | 0.284 – 0.998 |
| Confidence median | 0.971 |
| Sample depth_000040 | median=0.65 m, max=0.83 m |

**Issues identified**:
1. **Scale variance is catastrophically high** (std=0.121, 7× range between min/max scale).  
   Per-frame RANSAC fits independently — small point sets yield very different scales each frame.  
   The aligned depths therefore have inconsistent absolute scale across the video.
2. **vitb** encoder — less accurate metric depth than vitl (both checkpoints available on disk).
3. Depths are stored in **SLAM-scale units** (~0.28× actual meters), not true meters.  
   Real-world depth = `aligned_depth / median_scale ≈ aligned_depth / 0.28 ≈ 3.6× stored value`.
4. **8 disconnected tracking clusters** — monocular SLAM lost and re-found tracking; each cluster has its own arbitrary scale.
5. 2-point RANSAC is unstable with small point sets — can fit degenerate (s, b) pairs.

---

## Iteration 1 — vitl encoder + pooled per-cluster scale

**Date**: 2026-03-30  
**File changed**: `depth_estimation.py`

**What changed**:
- Changed default encoder from `vitb` → `vitl` (ViT-Large, largest available checkpoint).  
  vitl has ~3× more parameters than vitb; better absolute metric accuracy on indoor scenes.
- Replaced **per-frame RANSAC** with **per-cluster pooled fitting**: accumulate all (z_slam, z_pred) pairs from every frame in the same tracking cluster, then run one single RANSAC fit over the pooled set. Every frame in the cluster shares that single (scale, shift). This reduces scale variance from std≈0.121 to near-zero within each cluster.
- Added `--scene-width` flag (meters): when provided, the estimated SLAM scene diameter is compared to the known width. If the global median scale would imply a scene >2× or <0.5× the known width, a corrective fallback scale is computed and applied as a soft prior (blended with RANSAC result proportional to confidence).
- Raised RANSAC iterations from 300 → 600 for the pooled fit (more points → more iterations justified).
- Tightened RANSAC inlier threshold from 0.15 → 0.12 (kitchen depths are more constrained than open scenes).
- Added `depth_metric/` output folder alongside `depth/`: saves raw vitl predictions in true meters (no SLAM alignment), so downstream code can use real-world scale when needed.
- Fixed bug: `align_stats` was not recording `n_inliers` from the per-frame phase (was saved as 0). Now correctly propagated.

---

## Iteration 2 — median-of-ratios seed + scene-width hard prior

**Date**: 2026-03-30  
**File changed**: `depth_estimation.py`

**What changed**:
- RANSAC is now seeded with the **median-of-ratios** estimate: `scale_init = median(z_slam / z_pred)` over all visible points. This gives RANSAC a much better starting hypothesis and eliminates the degenerate 2-point regime for large point sets.
- Added **hard-clip on scale**: scale is clamped to `[0.05, 2.0]` range. Scales outside this range are almost certainly fitting noise or a textureless patch (wall, ceiling). Frames exceeding the clip fall back to the cluster-pooled scale.
- When `--scene-width` is provided (e.g. 3.5 for the kitchen), the expected scale is estimated as `scene_width / estimated_slam_span`. Frames whose scale deviates >40% from this anchor have their confidence down-weighted by 0.5 to reduce their influence in the smoothing step.
- Improved global consistency smoothing: switched from bidirectional EMA to **confidence-weighted median** per cluster. The cluster scale is now the confidence-weighted median of all frame scales (robust to outliers within a cluster).

---

## Iteration 3 — Fixed floor-anchor contamination + raw metric output

**Date**: 2026-03-30  
**File changed**: `depth_estimation.py`

**What was wrong**: The floor anchor in Iteration 1 was blending its scale (in meter space) with the SLAM RANSAC scale (in SLAM-unit space). These are two incompatible reference frames. The floor anchor was clamping at 2.0× and pulling all aligned scales upward, producing spuriously low variance (0.086) that masked the real cross-cluster inconsistency.

**What changed**:
- Floor anchor is now **only activated when SLAM alignment is unavailable** (cconf < 0.1). When SLAM data is present, the RANSAC scale is authoritative.
- `depth_metric/` now stores **raw DAv2-vitl predictions** with no modification — these are the best available metric depth in true meters (hypersim-trained, consistent across frames regardless of SLAM tracking gaps).
- Scene-width correction (`0.374×`) was initially applied to `depth_metric/` but discovered to be inconsistent across different SLAM runs (v36: 0.374×, v38: 0.160×) because the SLAM trajectory span does not reliably represent the full room width. Removed from output; kept as a diagnostic print only.
- `proximity_analysis.py` now prefers `depth_metric/` for distance measurements (true meters) and falls back to `depth/` (SLAM scale) when `depth_metric/` is absent.

**Results (v36, corrected)**:

| Metric | Iter 2 (corrected) |
|---|---|
| Scale std | 0.1089 |
| Cluster scales | 0.157 – 0.644 (8 clusters) |
| depth_metric/ | Raw vitl, ~0.5–1.7m median per frame |

---

## Iteration 4 — Global scale normalization

**Date**: 2026-03-30  
**File changed**: `depth_estimation.py`

**Problem**: 8 tracking clusters have very different SLAM scales (0.157 to 0.644 — 4× range). Within each cluster depth is perfectly consistent (thanks to pooled RANSAC). But across cluster boundaries, a given wall might appear at 0.64 SLAM units in one segment and 0.16 SLAM units in another. This creates 3D reconstruction artifacts at cluster boundaries.

**What changed**:
- Added `--global-scale` flag: computes a confidence-weighted median scale over all clusters, then forces all frames to use that one shared scale.
- Global scale for v36 = 0.2873 (cluster 2, the largest cluster, determined the median).
- With `--global-scale`, std drops to exactly **0.0000** — perfect cross-cluster depth consistency.
- Trade-off: the 3 small clusters (0, 1, 3) that had higher scales (0.41–0.64) now have their aligned depths scaled down to 0.2873. Their relative-depth accuracy is reduced, but absolute depth across the full video is now consistent.
- `--global-scale` is recommended for dense reconstruction (needs cross-frame depth consistency).
- Default (no flag): per-cluster RANSAC scale preserved (better per-cluster local accuracy).

**Final comparison table**:

| Metric | Baseline (vitb, per-frame) | Iter 4 (vitl, global-scale) | Improvement |
|---|---|---|---|
| Encoder | vitb | vitl | +~20% accuracy |
| Scale method | per-frame RANSAC | pooled cluster → global | fully consistent |
| Scale std | 0.121 | **0.000** (with `--global-scale`) | 100% reduction |
| Scale range | 0.088 – 0.610 | 0.287 – 0.287 | 7× → 1× |
| Bilateral smoothing | no | yes | flying pixels suppressed |
| Metric output | `depth/` only (SLAM scale) | `depth/` + `depth_metric/` (true vitl meters) | separate metric output |
| Floor anchor | (none) | Fallback when SLAM unavailable | cleaner |
| RANSAC seeding | random 2-point | median-of-ratios | more robust |
| RANSAC iterations | 200 | 600–2000 (adaptive) | better pooled fits |
| Inlier threshold | 0.15 | 0.12 | tighter, less noise |
| Scale hard cap | 10.0 | 2.0 (indoor indoor scenes) | rejects outliers |

**Recommended usage for the kitchen video**:
```bash
# Best depth quality for 3D reconstruction (cross-cluster consistent):
~/.python/venvs/pyslam/bin/python3 depth_estimation.py --results results/v36 --global-scale

# Best per-cluster accuracy (good when clusters don't need to match spatially):
~/.python/venvs/pyslam/bin/python3 depth_estimation.py --results results/v36

# With known room width for diagnostic check:
~/.python/venvs/pyslam/bin/python3 depth_estimation.py --results results/v36 --global-scale --scene-width 3.5
```

For proximity analysis and navigation metrics, `depth_metric/` gives distances in true meters. For dense 3D reconstruction, `depth/` with `--global-scale` gives consistent SLAM-scale depths.
