# streetview_inpaint — Implementation Plan

Removes obstacles (vehicles) from street-level images by using
background visible from **neighbouring capture points along the street**
(different camera positions), with AI inpainting as a fallback for
residual holes. Data: Mapillary (CC BY-SA 4.0) and own photos (D23);
Google Street View is not used.

> Source of truth for maths and decisions: `MILESTONE.md` (decision log D1–D22).
> This file tracks stages, interfaces and status. Revised 2026-12-16: the roadmap is
> now **Stages 1–6** (D16). Legacy Phases 0–4 describe code that already exists.

---

## Pipeline overview

```
src/data_loader.py      — Mapillary images + metadata (cached), local photos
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
MapillaryClient                                       LocalPhotoSource
    ├── fetch_frame(image_id)              → target        load_folder(dir) → frames
    └── fetch_neighbor_frames(image_id)    → references (same sequence, different positions)

target ──► segmentation.py → SegmentationResult (hole mask)
       ──► depth.py        → target depth (background depth for occlusion test)
ref_i  ──► segmentation.py → ref obstacle mask (excluded from transfer, D18)
(ref_i, target) ──► pose_from_metadata → R, t   (Stage 2; matching refine only if needed, D20)
ref_i ──► pixel_transfer.py (v2, model chosen in Stage 3, D19) → TransferResult
                └── merge → inpainting.py → final output
```

---

## Implementation status

| Module / work        | Status                                   | Stage |
|----------------------|------------------------------------------|-------|
| tests / lint         | P5-1 done (PR #2 awaiting merge)         | 1     |
| data_loader.py       | stub → P5-2                              | 1     |
| inpainting.py        | done; mask handling → P5-3               | 1     |
| projection.py        | done; conventions wrong (D10)            | 2     |
| pose_from_metadata   | new                                      | 2     |
| feasibility spike    | not started (`spike/`)                   | 3     |
| matching.py          | done (pure-rotation); refine only if needed | 4  |
| segmentation.py      | done; also applied to refs (D18)         | 5     |
| depth.py             | done; model choice revisited (D19)       | 3 / 5 |
| pixel_transfer.py    | v1 done (pure rotation); v2 → Stage 5    | 5     |
| pipeline.py          | stub                                     | 6     |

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

### Phase 1 — `projection.py` (done; conventions to be fixed in Stage 2)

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
different positions when each frame's heading / pitch is referenced to true north and the horizon
(Mapillary's SfM-computed values are; own photos need feature-based pose, D26).

`equirect_to_perspective(...)`, `perspective_to_equirect_coords(...)`
Longitude must become `atan2(X, −Z)` (D10). Back on the main path: many Mapillary images are
spherical panoramas, which can be cut into a perspective view aimed at any heading (F4). The old note "used by pixel_transfer to look up the reference
panorama" is wrong: references are perspective frames.

**Sanity checks**: the existing four pass but none tests direction. Direction cases are
added in Stage 2 (heading 0/90/180/270, pitch ±30, turning right moves content left,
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
assumes pure rotation in `_compute_reprojection_error`. Stage 4 (only if Stage 3 shows
metadata poses are not accurate enough, D20) adds:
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
t_unit:              (3,)   float64  — added in Stage 4 (if needed)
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

## Roadmap — Stages 1–6 (D16, revised 2026-12-16)

The old Phase 5–7 plan assumed the geometry was settled. Several core assumptions
turned out wrong (pure rotation, projection conventions, feathered LaMa mask), so the
method is now validated on real data (Stage 3) before the core algorithm is built.

### Stage 1 — Infrastructure (Codex) — `handoff/2026-11-03_p5_infra.md`

- P5-1 pytest + ruff, `.gitignore`, `.env.example` — **done, PR #2**
- P5-2 `data_loader.py`: Mapillary client + local photos (D23), token only in the auth header (D24),
  redaction in errors / logs (D17), attribution on every frame (D25)
- P5-3 `inpainting.py` mask fixes (D12)
- P5-4 reduced: tests only for modules that stay (segmentation, depth `scale_align`),
  dependency pinning (D21), README status

### Stage 2 — Geometry foundations (Claude; Codex writes tests)

- Fix `projection.py` conventions (D10, MILESTONE §3, §6) with direction tests.
- `latlng_to_local_xyz` (MILESTONE §8.2).
- `pose_from_metadata(ref_frame, target_frame) → (R, t)`: R from heading / pitch,
  t from GPS (D20). No feature matching.

### Stage 3 — Feasibility spike (Claude leads, user decides) — MILESTONE §10

- Prerequisite (Claude, "Stage 2b"): convert Mapillary `computed_rotation` / `computed_compass_angle`
  into this project's `R_cam`, verify the `camera_parameters` focal convention, cut panoramas into
  perspective views (F4); feature-based pose for own photos (D26).
- 5–10 user-chosen Mapillary locations plus own photo sets, refs at ±5 / ±10 / ±15 m.
- Compare: LaMa-only baseline vs plane-induced homography (road + facade) vs depth
  forward warp; all with ref obstacle exclusion (D18).
- Synthetic-hole evaluation (PSNR / SSIM inside hole + 8 px ring).
- Check metadata pose accuracy (median point-to-epipolar-line distance).
- Output: `spike/REPORT.md` with go / no-go, chosen geometry model, baseline range.
- Code in `spike/`, never imported by `src/`; images in `spike/outputs/` (ignored) (D22).
- Data is fetched by the user locally (the Mapillary token stays with the user).

### Stage 4 — Pose refinement (Claude) — only if Stage 3 requires it

Essential Matrix → R, t̂; GPS baseline for scale; epipolar error; fallback to
metadata pose (MILESTONE §8.3).

### Stage 5 — Pixel transfer v2 (Claude core; Codex tests)

- Geometry model chosen in Stage 3 (D19).
- Ref obstacle exclusion (D18), occlusion rule, crack handling, multi-ref merge
  ordered by baseline, residual mask for inpainting.

### Stage 6 — Pipeline and evaluation (Codex; Claude defines metrics)

- `pipeline.py` end-to-end, CLI, batch over locations.
- Promote the Stage 3 synthetic-hole evaluation into a benchmark with per-location
  reports.

Indicative flow:

```python
target = client.fetch_frame(lat, lng, heading)
refs   = client.fetch_neighbor_frames(lat, lng, heading, offsets_m=[-10, -5, 5, 10])
seg_t  = segment_obstacles(target.image)

results = []
for ref in sorted(refs, key=baseline_to(target)):
    R, t  = pose_from_metadata(ref, target)                 # Stage 2 (refined in Stage 4 if needed)
    seg_r = segment_obstacles(ref.image)                    # D18
    results.append(transfer_v2(target, ref, seg_t.combined_mask, seg_r.combined_mask, R, t))

merged = merge_transfer_results_first_win(results)
final  = inpaint_residual(merged.output, merged.residual_mask)
```

**Evaluation metrics (Stage 3 / 6):**

| Metric | Ground truth | Description |
|---|---|---|
| `coverage_rate` | No | Fraction of hole pixels filled by pixel transfer |
| `epipolar_error` | No | Median px distance to epipolar line under the pose used |
| `psnr_hole`, `ssim_hole` | Yes (synthetic holes) | Inside hole + 8 px ring vs original |
| `gain_vs_lama` | Yes (synthetic holes) | PSNR difference against LaMa-only baseline |

---

## Key technical decisions (summary — details in MILESTONE)

- **References from neighbouring positions** (D6): translation is required to see
  behind an obstacle.
- **Pose** (D20): metadata first (heading / pitch → R, GPS → t); Essential Matrix
  refinement (D7) only if Stage 3 shows it is needed.
- **Homography vs Essential Matrix**: homography is exact for pure rotation; Essential
  Matrix is for translation. The legacy claim about homography failing beyond 30° was
  wrong.
- **Geometry model** (D19): plane-induced homography vs metric-depth forward warp,
  decided by Stage 3. D8 / D15 are provisional.
- **Ref obstacles** (D18): refs are segmented too; their obstacle pixels are never transferred.
- **Secrets** (D17): the API key never appears in exceptions, tracebacks or logs.
- **Dependencies** (D21): pinned versions / commits / hub tags.
- **Reference selection**: by baseline distance (provisional 5–15 m), not heading delta.
- **Data source** (D23–D26): Mapillary (CC BY-SA 4.0) + own photos; cache by Mapillary image id;
  token only in the auth header; attribution kept with every image and output.
- **Inpainting** (D12): hard mask to LaMa, soft blend on our side.
