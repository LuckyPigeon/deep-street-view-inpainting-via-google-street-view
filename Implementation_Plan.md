# streetview_inpaint — Implementation Plan

Removes obstacles (vehicles) from Google Street View images by using
background visible from **neighbouring panoramas along the street**
(different camera positions), with AI inpainting as a fallback for
residual holes.

> Source of truth for maths and decisions: `MILESTONE.md` (decision log D1–D15).
> This file tracks phases, interfaces and status. Revised 2026-11-05.

---

## Pipeline overview

```
src/data_loader.py      — fetch frames + metadata from Street View API, disk cache
src/projection.py       — K matrix, camera rotation, equirect ↔ perspective, lat/lng → ENU
src/segmentation.py     — YOLOv8-seg obstacle masks
src/matching.py         — SuperPoint + LightGlue → relative pose (R, t̂)
src/depth.py            — ZoeDepth metric depth (MiDaS fallback, relative only)
src/pixel_transfer.py   — warp reference pixels into target holes  ★ core
src/inpainting.py       — LaMa / Telea for residual holes
src/pipeline.py         — end-to-end orchestration + evaluation metrics
```

Data flow (after D6):

```
StreetViewClient
    ├── fetch_frame(lat, lng, heading)                 → target
    └── fetch_neighbor_frames(lat, lng, heading, ±d)   → references (different positions)

target ──► segmentation.py → SegmentationResult (hole mask)
       ──► depth.py        → target depth (background depth for occlusion test)
ref_i  ──► depth.py        → metric ref depth (for forward warp)
(ref_i, target) ──► matching.py → R, t̂     + GPS baseline (metadata) → t
ref_i ──► pixel_transfer.py (v2) → TransferResult
                └── merge → inpainting.py → final output
```

---

## Implementation status

| Module               | Status                         | Phase |
|----------------------|--------------------------------|-------|
| data_loader.py       | stub → P5-2                    | 0 / 5 |
| projection.py        | done; conventions wrong (D10)  | 1 / 6 |
| segmentation.py      | done                           | 2     |
| matching.py          | done (pure-rotation assumption)| 2 / 6 |
| depth.py             | done                           | 2     |
| pixel_transfer.py    | done (v1, pure rotation)       | 3 / 6 |
| inpainting.py        | done; mask handling → P5-3     | 4 / 5 |
| tests / lint         | none → P5-1, P5-4              | 5     |
| pipeline.py          | stub                           | 7     |

---

## Implementation plan

### Phase 0 — Directory structure and environment (done)

Layout: `src/` (package), `utils/`, `requirements.txt`, `.env.example`, `README.md`.
Run everything from the repo root as modules: `python -m src.<module>` (D13).

Known issues (fixed in P5-1):
- `.gitignore` ignores `env.example` (so the template is never versioned) and
  lists `pycache/` instead of `__pycache__/`.
- README says `cp .env.example .env` but the file is named `env.example`.

---

### Phase 1 — `projection.py` (done; conventions to be fixed in Phase 6-1)

`build_camera_matrix(width, height, fov_deg) → K`
`f = W / (2 · tan(fov/2))`, `cx = W/2`, `cy = H/2`. Correct.

`build_rotation_matrix(heading_deg, pitch_deg) → R_cam` (camera → world)
World: +X East, +Y Up, +Z South. Camera: x right, y down, z forward.
- **Current code** `Rx(pitch) · Ry(heading)` is wrong on three counts
  (heading 0 faces South; pitch rotates about the world X axis; image v maps to world up).
- **Target (D10)**: `R_cam = [r | d | f]` with
  `f = (sin h cos p, sin p, −cos h cos p)`, `r = (cos h, 0, sin h)`, `d = f × r`.
  See MILESTONE §3.

`rotation_matrix_between_views(h1, p1, h2, p2) → R = R2ᵀ · R1`
Formula is correct; result becomes correct once `R_cam` is fixed. Still valid across
different positions because Static API imagery is north-aligned.

`equirect_to_perspective(...)`, `perspective_to_equirect_coords(...)`
Longitude must become `atan2(X, −Z)` (D10). Not on the main path (Static API returns
perspective crops). The old note "used by pixel_transfer to look up the reference
panorama" is wrong: references are perspective frames.

**Sanity checks**: the existing four pass but none tests direction. Direction cases are
added in Phase 6-1 (heading 0/90/180/270, pitch ±30, turning right moves content left,
v increases downward).

---

### Phase 2 — Detection, matching, depth (done)

#### `segmentation.py`

YOLOv8-seg for cars (class 2) and buses (class 5); singleton `ModelRegistry`;
masks resized to (H, W); dilation by `dilation_px` (default 8);
`combined_mask` = union, uint8 0/255.

```
masks:         (N, H, W) float32
bboxes:        (N, 4)    float32  — [x1, y1, x2, y2]
classes:       (N,)      int
combined_mask: (H, W)    uint8    — 0 or 255
```

Open question: trucks (class 7) and motorcycles (class 3) are common obstacles in
Taiwanese street scenes; whether to include them is undecided (future_work).

#### `matching.py`

SuperPoint + LightGlue; keypoints inside the target obstacle mask are dropped before
pose estimation.

**Corrected rationale** (replaces "Essential Matrix over Homography"):
- Pure rotation (same pano): `H = K R K⁻¹` is exact for any angle; the Essential
  Matrix degenerates (`E = [t]× R = 0`). Use homography or the analytic R (D9).
- Neighbouring panos (translation, D6): Essential Matrix is correct; `recoverPose`
  returns `R` and unit `t̂`; scale comes from the GPS baseline (D7).

Current code uses `findEssentialMat` + `recoverPose` and **discards t**; it also
assumes pure rotation in `_compute_reprojection_error`. Phase 6-2 adds:
- `estimate_pose(...) → (R, t_unit, inlier_mask)`
- reprojection error replaced by Sampson / point-to-epipolar-line distance
- pure-rotation detection (small baseline / parallax) → fall back to analytic R

Quality gates: inliers < 20 → skip ref; error > 3 px → warn;
angle(R, analytic R) > 2° → warn, prefer analytic;
angle(t̂, GPS t) > 15° (provisional) → warn, prefer GPS direction.

```
R:                   (3, 3) float64  — d_target = R · d_ref
kpts_ref:            (N, 2) float32
kpts_target:         (N, 2) float32
inlier_mask:         (N,)   bool
num_matches:         int
reprojection_error:  float  (px)
t_unit:              (3,)   float64  — added in Phase 6-2
```

#### `depth.py`

ZoeDepth (metric, metres) preferred; MiDaS fallback (relative inverse depth).
`scale_align(depth_ref, depth_target, overlap_mask)` aligns MiDaS scale.

**Occlusion rule (corrected)**: a reference pixel is rejected when it is **closer**
than the expected background behind the obstacle
(`depth < (1 − τ) · expected_bg`, τ = 0.2), because a closer surface is the obstacle
itself or another occluder. The old text said "exceeds", which was backwards; the code
is correct.

D15: v2 forward warp requires metric depth. MiDaS output is not allowed into v2 until
it is scale-aligned to sparse triangulated points (future_work).

---

### Phase 3 — `pixel_transfer.py` v1 (done, pure rotation)

Backward mapping per hole pixel: `d_r = R.T · K⁻¹ p_t`, `p_r = K d_r / d_r.z`, bounds
check, ring-median occlusion check, bilinear sample. Fully vectorised.
Merge strategies: `merge_transfer_results_first_win`, `merge_transfer_results_weighted`.

Limitation: under pure rotation a ray through the obstacle still hits the obstacle in
every view, so v1 can only fill parts of the hole that come from **outside the
target's field of view**. It cannot reveal background behind the car. v1 is kept for
that purpose (D9); the main path becomes v2.

```
output:         (H, W, 3) BGR
residual_mask:  (H, W)   uint8
coverage:       float    [0, 1]
```

---

### Phase 4 — `inpainting.py` (done; mask handling fixed in P5-3)

LaMa via subprocess (`method="lama"`), `lama_python` stub → Telea, `cv2_telea` fallback.

Issues found in review (2026-11-05), fixed by D12 in P5-3:
1. Feathered mask passed to LaMa → LaMa binarises (> 0) → the hole grows
   (1×1 → 89 px at `feather_px=8`) and overwrites good transferred pixels.
   Fix: hard mask (optionally dilated 3 px) to LaMa, soft alpha blend on our side.
2. Script path: LaMa's entry point is `bin/predict.py`, run with `PYTHONPATH=<lama repo>`.
3. Config: `--config-name=predict_config` does not exist; LaMa uses
   `configs/prediction/default.yaml`. Default becomes "do not pass a config name".
4. Output name follows the mask file name (`frame_mask.png`), not `frame.png`.
5. Hard-coded `"python"`; make the interpreter configurable (default `sys.executable`).
6. Unused imports (`os`, `Optional`).

Items 2–4 follow the upstream repo layout and must be confirmed once on the machine
that has LaMa installed (manual step in P5-3).

```
output:  (H, W, 3) BGR
method:  "lama" | "lama_python" | "cv2_telea"
```

---

### Phase 5 — Infrastructure, data_loader, inpainting fixes (in progress, Codex)

Handoff: `handoff/2026-11-03_p5_infra.md`. Branch `p5-infra`.
- P5-1 pytest + ruff, `.gitignore` / `.env.example` fix, port projection sanity checks
- P5-2 `data_loader.py` (metadata-first, disk cache, retries, `fetch_neighbor_frames`)
- P5-3 `inpainting.py` fixes per D12
- P5-4 model-free unit tests for existing modules, README status, wrap-up PR

---

### Phase 6 — Multi-position geometry (Claude, spec in MILESTONE §8)

- 6-1 `projection.py`: fix conventions (D10), add `latlng_to_local_xyz`, direction tests
- 6-2 `matching.py`: `estimate_pose` with translation, epipolar error, GPS scale (D7)
- 6-3 `pixel_transfer.py` v2: forward warp with metric ref depth, z-buffer,
  crack handling, occlusion rule (D8, D15)

Each sub-phase delivers formulas + numerically verified test cases; Claude writes the
core function or a precise spec, Codex writes the tests.

---

### Phase 7 — `pipeline.py` and evaluation

```python
target = client.fetch_frame(lat, lng, heading)
refs   = client.fetch_neighbor_frames(lat, lng, heading, offsets_m=[-10, -5, 5, 10])
seg    = segment_obstacles(target.image)
dep_t  = estimate_depth(target.image)

results = []
for ref in refs:
    pose  = estimate_pose(ref, target, obstacle_mask=seg.combined_mask)   # R, t (GPS scale)
    dep_r = estimate_depth(ref.image)                                     # metric (D15)
    results.append(transfer_pixels_v2(target.image, ref.image, seg.combined_mask,
                                      pose.R, pose.t, target.K, dep_r.depth, dep_t.depth))

merged = merge_transfer_results_first_win(results)    # order: shortest baseline first
final  = inpaint_residual(merged.output, merged.residual_mask)
```

Interfaces above are indicative; exact signatures are fixed in Phase 6.

**Evaluation metrics:**

| Metric | Ground truth | Description |
|---|---|---|
| `coverage_rate` | No | Fraction of hole pixels filled by pixel_transfer |
| `epipolar_error` | No | Mean px distance to epipolar line (inliers) |
| `R_angular_error` | No | Angle between estimated R and analytic R |
| `t_angular_error` | No | Angle between t̂ and GPS direction |
| `SSIM` / `PSNR` | Yes | vs. an obstacle-free capture of the same place (e.g. other date) |

**Quality thresholds:**

| Check | Threshold | Action |
|---|---|---|
| `num_matches` | < 20 | Skip this reference |
| `epipolar_error` | > 3.0 px | Warn, still use |
| `R_angular_error` | > 2° | Warn, use analytic R |
| `t_angular_error` | > 15° (provisional) | Warn, use GPS direction |
| `coverage_rate` | < 0.5 | Warn (heavy reliance on inpainting) |

---

## Key technical decisions (summary — details in MILESTONE)

- **References from neighbouring positions** (D6): translation is required to see
  behind an obstacle.
- **Pose** (D7): Essential Matrix for R, t̂; GPS baseline for scale; analytic R and GPS
  direction as validation.
- **Homography vs Essential Matrix**: homography is exact for pure rotation; Essential
  Matrix is for translation. The legacy claim about homography failing beyond 30° was
  wrong.
- **Forward warp with metric depth** (D8, D15): ZoeDepth required.
- **Reference selection**: by baseline distance (provisional 5–15 m), not heading delta.
- **Cache** (D1): key on request parameters, never `pano_id`; image request uses the
  metadata `pano` id so image and metadata match.
- **Inpainting** (D12): hard mask to LaMa, soft blend on our side.
