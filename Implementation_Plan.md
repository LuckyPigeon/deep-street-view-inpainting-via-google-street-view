# streetview_inpaint

Removes obstacles (vehicles) from Google Street View images by leveraging
background information visible in adjacent-angle frames, with AI inpainting
as a fallback for residual holes.

---

## Pipeline overview

```
data_loader.py      — fetch frames from Street View API, cache to disk
projection.py       — equirectangular ↔ perspective, K matrix, rotation matrix
segmentation.py     — YOLOv8-seg obstacle masks
matching.py         — LightGlue feature matching → rotation matrix R
depth.py            — ZoeDepth metric depth estimation
pixel_transfer.py   — warp reference pixels into target frame holes  ★ core
inpainting.py       — LaMa inpainting for residual holes
pipeline.py         — end-to-end orchestration + evaluation metrics
```

Data flow:

```
StreetViewClient
    └── MultiViewScene
            ├── target:     StreetViewFrame  ──► segmentation.py → SegmentationResult (hole mask)
            │                                ──► matching.py     → MatchResult (R matrix)
            │                                ──► depth.py        → DepthResult
            └── references: StreetViewFrame[]──► pixel_transfer.py → TransferResult
                                                     └── inpainting.py  → final output
```

---

## Implementation status

| Module            | Status    | Phase |
|-------------------|-----------|-------|
| data_loader.py    | stub      | 0     |
| projection.py     | ✅ done   | 1     |
| segmentation.py   | stub      | 2     |
| matching.py       | stub      | 2     |
| depth.py          | stub      | 2     |
| pixel_transfer.py | stub      | 3     |
| inpainting.py     | stub      | 4     |
| pipeline.py       | stub      | 5     |

---

## Implementation plan

### Phase 0 — Directory structure and environment (done)

Establishes the empty project skeleton.
All modules exist as stubs with correct dataclass definitions and
`NotImplementedError` bodies, so `import streetview_inpaint` passes cleanly.

Produces: directory layout, `requirements.txt`, `.env.example`, `README.md`.

---

### Phase 1 — `projection.py` (done)

The geometric foundation for all downstream modules.
Must be completed before any other module that touches camera geometry.

**Functions implemented:**

`build_camera_matrix(width, height, fov_deg) → K`
Derives the (3×3) intrinsic matrix from image size and horizontal FOV:
`f = W / (2 · tan(fov/2))`, `cx = W/2`, `cy = H/2`.

`build_rotation_matrix(heading_deg, pitch_deg) → R_cam`
Rotation from camera space to world space: `R_cam = Rx(pitch) · Ry(heading)`.
World convention: +X East, +Y Up, +Z South.

`rotation_matrix_between_views(h1, p1, h2, p2) → R`
Analytic rotation from camera-1 to camera-2: `R = R2ᵀ · R1`.
Used by `pipeline.py` as a ground-truth baseline to validate the
feature-based R recovered by `matching.py`.

`equirect_to_perspective(equirect_img, heading, pitch, fov, out_size)`
Vectorized crop from a 360° equirectangular panorama. Builds a
`(map_x, map_y)` coordinate grid over all output pixels in one NumPy
pass, then calls `cv2.remap` once with `BORDER_WRAP` for seamless
longitude wraparound.

`perspective_to_equirect_coords(pts_2d, heading, pitch, fov, out_size, equirect_size)`
Inverse of the above. Maps perspective image points to their equirect
coordinates. Used by `pixel_transfer.py` to look up source pixel
positions in the reference panorama for each hole pixel.

**Sanity checks (all pass):**
- Centre pixel round-trip error: 0.0000 px
- Rotation matrix orthogonality / det: `7e-18` / `0`
- Same-view rotation = identity: `1e-16`
- R(1→2) and R(2→1) are mutual transposes: `0`

**Consumed by:**
`matching.py`, `pixel_transfer.py`, `pipeline.py`

---

### Phase 2 — Detection and matching modules (not started)

Three modules in dependency order: `segmentation.py` → `matching.py` → `depth.py`.
`matching.py` design is already finalised from prior discussion; paste directly.

#### `segmentation.py`

YOLOv8-seg instance segmentation for cars (class 2) and buses (class 5).

Key design decisions:
- **Singleton model loading** via `ModelRegistry`. The YOLO model is loaded
  once and cached; subsequent calls reuse the same instance.
- **Mask resize** to original image resolution before returning. YOLOv8 outputs
  masks at a reduced resolution; they must be upsampled to (H, W) to align
  with the input image pixel grid.
- **Mask dilation** by `dilation_px` (default 8) to ensure obstacle edges are
  fully covered. Undilated masks often leave a 1–3 px fringe of obstacle pixels
  around the boundary.
- **`combined_mask`**: binary union of all instance masks (uint8, 0 or 255).
  This single mask is what downstream modules consume.

Output `SegmentationResult` fields:
```
masks:         (N, H, W) float32  — per-instance masks
bboxes:        (N, 4)    float32  — [x1, y1, x2, y2]
classes:       (N,)      int      — class IDs
combined_mask: (H, W)    uint8    — union mask, 0 or 255
```

Consumed by: `pixel_transfer.py` (defines hole pixels),
`matching.py` (filters keypoints on the obstacle).

#### `matching.py`

SuperPoint + LightGlue feature matching, followed by rotation matrix
estimation via Essential Matrix decomposition.

Key design decision — **Essential Matrix over Homography**:
Street View frames share the same camera origin (pure rotation model).
`cv2.findEssentialMat` + `cv2.recoverPose` is geometrically correct.
`cv2.findHomography` introduces increasing distortion beyond ~30° heading
delta and should not be used.

Key design decision — **obstacle mask filtering**:
Before calling `estimate_rotation`, keypoints that fall inside
`SegmentationResult.combined_mask` on the target frame are removed.
Obstacle-surface keypoints corrupt the R estimate because the obstacle
occupies different positions across frames.

Quality gates in `match_views()`:
- Raises `ValueError` if inlier count < `min_inliers` (default 20).
- Prints a warning if mean reprojection error > 3.0 px.
- `pipeline.py` additionally compares the feature-based R against the
  analytic R from `projection.rotation_matrix_between_views()`;
  angular deviation > 2° triggers a quality warning.

Output `MatchResult` fields:
```
R:                   (3, 3) float64  — rotation matrix ref → target
kpts_ref:            (N, 2) float32
kpts_target:         (N, 2) float32
inlier_mask:         (N,)   bool
num_matches:         int
reprojection_error:  float  (px)
```

Consumed by: `pixel_transfer.py` (R matrix), `pipeline.py` (quality metrics).

#### `depth.py`

Monocular depth estimation. ZoeDepth is preferred because it outputs
**metric depth in metres**, making values comparable across frames.
MiDaS is the fallback and outputs relative inverse depth, which requires
`scale_align()` before cross-frame comparison.

`scale_align(depth_ref, depth_target, overlap_mask)` adjusts the scale of
`depth_ref` to match `depth_target` in the region where both frames overlap.
Only meaningful for MiDaS (relative depth). ZoeDepth metric output can be
compared directly.

Consumed by: `pixel_transfer.py` (occlusion check: if a reference pixel's
depth exceeds the expected background depth at the warp destination, that
pixel is behind another surface and must not be transferred).

---

### Phase 3 — `pixel_transfer.py` (not started)

The core module. Fills obstacle holes in the target frame by warping pixels
from reference frames using the rotation matrix R from `matching.py`.

**Algorithm per hole pixel `(u, v)` in target:**

```
1. Back-project to ray:    d_t = normalize(K⁻¹ · [u, v, 1]ᵀ)
2. Rotate to ref view:     d_r = R.T · d_t        (R.T = R⁻¹ for rotation matrices)
3. Project to ref image:   p_r = K · (d_r / d_r[2])
4. Validity checks:
     a. p_r is within ref image bounds
     b. ref pixel at p_r is not itself occluded (depth check via depth.py)
5. If valid:   output[u, v] = bilinear_sample(ref_image, p_r)
   If invalid: mark as residual → passed to inpainting.py
```

Note: step 2 uses `R.T` (the inverse of R), because `matching.py` computes
R in the direction ref → target, but pixel transfer needs the reverse:
given a target hole pixel, find its corresponding position in the ref frame.

**Key implementation detail — vectorization:**
The algorithm above is written per-pixel for clarity, but the implementation
must be fully vectorized. Extract all hole pixel coordinates from
`combined_mask` as an (M, 2) array, apply steps 1–3 as batch matrix
operations, then filter and sample in bulk using `bilinear_sample()`.

**Multi-reference strategy:**
When multiple reference frames are available, `transfer_pixels()` is called
once per reference. Each reference fills as many hole pixels as it can;
pixels already filled by a previous reference are skipped. The order of
references should be sorted by heading delta (smallest delta first) since
closer views yield better-quality transfers.

Output `TransferResult` fields:
```
output:         (H, W, 3) BGR  — target with holes partially filled
residual_mask:  (H, W)   uint8 — pixels still empty after all references
coverage:       float          — fraction of hole pixels filled (0–1)
```

Consumed by: `inpainting.py` (residual mask), `pipeline.py` (coverage metric).

---

### Phase 4 — `inpainting.py` (not started)

Fills residual holes remaining after `pixel_transfer.py` using LaMa
(Large Mask inpainting). These residual holes occur when no valid reference
pixel was found (reference frame also occluded, or outside image bounds).

**Edge feathering:**
The boundary between transferred pixels and original pixels is feathered
(Gaussian blur on the mask edge, `feather_px` default 8) before passing
to LaMa. Without feathering, a sharp seam is visible at the boundary.

**Fallback:**
`cv2.inpaint` (Telea algorithm) is available as a fast fallback that
requires no additional model weights. Quality is lower but useful for
rapid iteration during development.

LaMa setup: loaded as a local checkpoint. See
`https://github.com/advimman/lama` for installation instructions.

Output `InpaintResult` fields:
```
output:  (H, W, 3) BGR
method:  "lama" or "cv2_telea"
```

---

### Phase 5 — `pipeline.py` and evaluation (not started)

End-to-end orchestration that wires all modules together and computes
evaluation metrics.

**Full pipeline call sequence:**

```python
scene     = StreetViewClient.fetch_multi_view(lat, lng, target_heading, ref_headings)
seg       = segment_obstacles(scene.target.image)
depth_t   = estimate_depth(scene.target.image)

results = []
for ref in scene.references:
    match   = match_views(ref.image, scene.target.image, scene.target.K,
                          obstacle_mask=seg.combined_mask)
    depth_r = estimate_depth(ref.image)
    result  = transfer_pixels(scene.target.image, ref.image,
                               seg.combined_mask, match.R, scene.target.K, depth_r)
    results.append(result)

# Merge results (smallest delta first, skip already-filled pixels)
merged = merge_transfer_results(results)
final  = inpaint_residual(merged.output, merged.residual_mask)
```

**Evaluation metrics:**

| Metric | Requires ground truth | Description |
|---|---|---|
| `coverage_rate` | No | Fraction of hole pixels filled by pixel_transfer |
| `reprojection_error` | No | Mean px error from MatchResult |
| `R_angular_error` | No | Angle between feature-based R and analytic R |
| `SSIM` | Yes | Structural similarity vs clean reference image |
| `PSNR` | Yes | Peak signal-to-noise ratio vs clean reference image |

**Quality warning thresholds:**

| Check | Threshold | Action |
|---|---|---|
| `num_matches` | < 20 | Skip this reference frame |
| `reprojection_error` | > 3.0 px | Print warning, still use |
| `R_angular_error` | > 2° | Print warning, prefer analytic R |
| `coverage_rate` | < 0.5 | Print warning (heavy reliance on inpainting) |

---

## Key technical decisions

**Why Essential Matrix instead of Homography for matching:**
Street View frames share the same physical camera origin — adjacent headings
differ only by rotation, not translation. Essential Matrix decomposition
(`cv2.findEssentialMat` + `cv2.recoverPose`) correctly models pure rotation.
Homography assumes a planar scene or pure rotation, but accumulates
significant distortion for heading deltas beyond ~30°.

**Why ZoeDepth over MiDaS:**
MiDaS outputs relative inverse depth (unitless). Values are not comparable
across frames without scale alignment, making cross-frame occlusion checks
unreliable. ZoeDepth outputs metric depth in metres, comparable directly
across frames.

**Recommended heading delta range for reference frames:**
20°–45°. Below 10°: the reference barely reveals new background behind the
obstacle. Above 60°: feature matching quality drops, pixel transfer
coverage falls, and the analytic R from `projection.py` should be used
instead of the feature-based R.

**Panorama ID caching strategy:**
Google's `pano_id` can change when imagery is refreshed. The disk cache
uses `(lat, lng, heading, pitch, fov, size)` as the primary key (MD5
hashed to a filename), never `pano_id`. The actual lat/lng snapped by the
API (returned in metadata) is stored in the cache JSON for reference.
