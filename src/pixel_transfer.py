"""
pixel_transfer.py  [Phase 3]

The core module. Fills obstacle holes in the target frame by warping pixels
from reference frames using the rotation matrix R from matching.py.

Algorithm per hole pixel (u, v) in target:

    1. Back-project to camera ray:  d_t = normalize(K^-1 · [u, v, 1]^T)
    2. Rotate to ref view:          d_r = R^T · d_t
                                    (R from matching.py is ref -> target;
                                     we need the inverse, so use R^T.)
    3. Project to ref image:        p_r = K · (d_r / d_r.z)
    4. Validity checks:
         a. d_r.z > eps               (ref ray points forward)
         b. p_r within ref image      (after clip: within [0, W-1]x[0, H-1])
         c. ref pixel not occluded    (depth check vs expected background)
    5. If valid:  output[u, v] = bilinear_sample(ref_image, p_r)
       If invalid: pixel stays in residual mask, passed to inpainting.py

Occlusion check (simple v1 — documented in future_work.md for precise version):
    expected_bg_depth is the median depth of a ring-shaped region surrounding
    the hole (dilated mask minus original mask). A ref pixel is rejected if
    its depth is noticeably smaller than expected_bg_depth, because that
    means the ref also has an obstacle closer to camera at that location.

Multi-reference strategy:
    transfer_pixels() is called once per reference frame. Each call produces
    one TransferResult. merge_transfer_results_first_win() combines them
    (smallest heading delta first, skip already-filled pixels).
    merge_transfer_results_weighted() is provided as an alternative; use
    first-win as the default and switch to weighted after validation.

Consumed by: inpainting.py (residual_mask), pipeline.py (coverage metric).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------

@dataclass
class TransferResult:
    """
    Output of a single transfer_pixels() call (one reference frame).

    Fields
    ------
    output : (H, W, 3) uint8 BGR
        Target image with hole pixels filled in from the reference frame
        where possible. Pixels that could not be transferred are left as
        the original target pixels (which are obstacle pixels — these will
        be overwritten by merge + inpaint downstream).
    filled_mask : (H, W) uint8
        Binary mask: 255 where this call successfully transferred a pixel,
        0 elsewhere. Used by merge_transfer_results_first_win() to decide
        which pixels are already filled by earlier references.
    residual_mask : (H, W) uint8
        Binary mask: 255 where a hole pixel remains unfilled after this
        transfer. residual_mask = hole_mask AND NOT filled_mask.
    coverage : float
        Fraction of hole pixels filled by this single call in [0, 1].
    """
    output: np.ndarray
    filled_mask: np.ndarray
    residual_mask: np.ndarray
    coverage: float


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _estimate_expected_background_depth(
    target_depth: np.ndarray,
    hole_mask: np.ndarray,
    ring_px: int = 8,
) -> float:
    """
    Estimate the expected background depth behind the obstacle by taking
    the median depth of a ring-shaped region immediately surrounding
    the hole.

    The ring is defined as (dilated_hole_mask) AND NOT (hole_mask) —
    pixels that are close to the obstacle but not on it. These pixels
    are assumed to be background and their median depth is taken as
    the reference depth for occlusion checking.

    Parameters
    ----------
    target_depth : (H, W) float32
        Depth map of the target frame.
    hole_mask : (H, W) uint8
        Obstacle mask (255 = hole, 0 = valid).
    ring_px : int
        Ring width in pixels (dilation radius).

    Returns
    -------
    float
        Median depth in the ring. Returns NaN if the ring is empty
        (hole covers the entire image, which would be a degenerate case).
    """
    # Build dilation kernel (circular for uniform expansion)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1)
    )
    dilated = cv2.dilate(hole_mask, kernel, iterations=1)

    # Ring = dilated_hole_mask AND NOT hole_mask
    ring = (dilated > 0) & (hole_mask == 0)

    if not np.any(ring):
        logger.warning(
            "[_estimate_expected_background_depth] Ring region is empty. "
            "Returning NaN; occlusion check will be disabled."
        )
        return float("nan")

    ring_depth_values = target_depth[ring]
    # Filter out zero/negative depths (invalid pixels from the depth model)
    valid = ring_depth_values > 0
    if not np.any(valid):
        logger.warning(
            "[_estimate_expected_background_depth] Ring has no valid "
            "(positive) depth values. Returning NaN."
        )
        return float("nan")

    return float(np.median(ring_depth_values[valid]))


def _bilinear_sample(
    image: np.ndarray,
    uv: np.ndarray,
) -> np.ndarray:
    """
    Bilinearly sample an image at floating-point (u, v) coordinates.

    Uses cv2.remap internally, which supports sub-pixel bilinear
    interpolation. Input coordinates are assumed to already be within
    image bounds (caller is responsible for clipping).

    Parameters
    ----------
    image : (H, W, 3) uint8 BGR
    uv : (M, 2) float32  [u, v] pixel coordinates

    Returns
    -------
    (M, 3) uint8 BGR sampled colors.
    """
    # Reshape to a (1, M, 2) grid-like form that cv2.remap accepts:
    # we build two (1, M) float32 maps for x and y.
    map_x = uv[:, 0].astype(np.float32).reshape(1, -1)
    map_y = uv[:, 1].astype(np.float32).reshape(1, -1)

    sampled = cv2.remap(
        image,
        map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,   # fallback for any residual sub-pixel overshoot
    )
    # sampled has shape (1, M, 3); squeeze to (M, 3)
    return sampled.reshape(-1, 3)


# ---------------------------------------------------------------------------
# Core function: single-reference transfer
# ---------------------------------------------------------------------------

def transfer_pixels(
    target_image: np.ndarray,
    ref_image: np.ndarray,
    hole_mask: np.ndarray,
    R: np.ndarray,
    K: np.ndarray,
    ref_depth: Optional[np.ndarray] = None,
    target_depth: Optional[np.ndarray] = None,
    occlusion_tolerance: float = 0.2,
    bounds_margin: float = 2.0,
    ring_px: int = 8,
) -> TransferResult:
    """
    Fill obstacle holes in target_image by warping from ref_image.

    Parameters
    ----------
    target_image : (H, W, 3) uint8 BGR
        Target frame containing the obstacle.
    ref_image : (H, W, 3) uint8 BGR
        Reference frame (should be same dimensions as target for shared K).
    hole_mask : (H, W) uint8
        Obstacle mask from segmentation.py (255 = hole).
    R : (3, 3) float64
        Rotation matrix from matching.py, in direction ref -> target.
        This function uses R.T internally to warp target hole pixels
        back to the reference frame.
    K : (3, 3) float64
        Shared camera intrinsic matrix (target and ref have same FOV/size).
    ref_depth : (H, W) float32 or None
        Depth map of the reference frame. If provided along with
        target_depth, occlusion checking is enabled.
    target_depth : (H, W) float32 or None
        Depth map of the target frame. Used to derive the expected
        background depth via a dilated ring around the hole.
    occlusion_tolerance : float
        Relative tolerance for occlusion check. A ref pixel is rejected
        if its depth is less than (1 - tolerance) * expected_bg_depth.
        Default 0.2 (i.e. ref depth must be at least 80% of background
        depth to be accepted).
    bounds_margin : float
        A hole pixel's projection is considered invalid if it falls
        outside [-margin, W + margin] x [-margin, H + margin]. Points
        within this margin but outside [0, W-1] x [0, H-1] are clipped.
    ring_px : int
        Dilation radius for the background-depth estimation ring.

    Returns
    -------
    TransferResult

    Raises
    ------
    ValueError
        If input shapes/dtypes are invalid.
    """
    # --- Input validation ---
    if target_image.ndim != 3 or target_image.shape[2] != 3:
        raise ValueError(
            f"target_image must be (H, W, 3), got {target_image.shape}."
        )
    if ref_image.ndim != 3 or ref_image.shape[2] != 3:
        raise ValueError(
            f"ref_image must be (H, W, 3), got {ref_image.shape}."
        )
    if target_image.dtype != np.uint8 or ref_image.dtype != np.uint8:
        raise ValueError("target_image and ref_image must be uint8.")
    if target_image.shape != ref_image.shape:
        raise ValueError(
            f"target_image {target_image.shape} and ref_image "
            f"{ref_image.shape} must have identical dimensions "
            "(shared camera intrinsics)."
        )
    if hole_mask.shape != target_image.shape[:2]:
        raise ValueError(
            f"hole_mask shape {hole_mask.shape} must match image "
            f"spatial dims {target_image.shape[:2]}."
        )
    if R.shape != (3, 3) or K.shape != (3, 3):
        raise ValueError(
            f"R and K must be (3, 3); got {R.shape} and {K.shape}."
        )

    H, W = target_image.shape[:2]
    hole_bool = hole_mask > 0
    num_hole_pixels = int(hole_bool.sum())

    # Fast path: no holes -> return target unchanged
    if num_hole_pixels == 0:
        logger.debug("[transfer_pixels] No hole pixels; returning target as-is.")
        return TransferResult(
            output=target_image.copy(),
            filled_mask=np.zeros((H, W), dtype=np.uint8),
            residual_mask=np.zeros((H, W), dtype=np.uint8),
            coverage=0.0,
        )

    # --- Extract hole pixel coordinates ---
    # np.where returns (rows, cols) = (v, u). We want (u, v) pairs.
    v_coords, u_coords = np.where(hole_bool)              # both (M,)
    M = len(u_coords)

    # Homogeneous pixel coordinates, shape (3, M)
    pts_h = np.stack(
        [u_coords.astype(np.float64),
         v_coords.astype(np.float64),
         np.ones(M, dtype=np.float64)],
        axis=0,
    )

    # --- Step 1: back-project target pixels to unit rays in target camera frame ---
    K_inv = np.linalg.inv(K)
    rays_t = K_inv @ pts_h                                # (3, M)
    # Normalize each ray to unit length
    norms = np.linalg.norm(rays_t, axis=0, keepdims=True)  # (1, M)
    # Guard against degenerate zero rays (shouldn't happen but defensive)
    norms = np.where(norms < 1e-12, 1.0, norms)
    rays_t = rays_t / norms

    # --- Step 2: rotate rays into ref camera frame using R.T ---
    # R from matching.py: d_target = R · d_ref  ->  d_ref = R^T · d_target
    rays_r = R.T @ rays_t                                 # (3, M)

    # --- Step 3: project ref rays to ref image plane ---
    # For pinhole projection we need z > 0 (ray pointing forward).
    z_r = rays_r[2, :]                                    # (M,)
    forward_mask = z_r > 1e-6                             # (M,) bool

    # Preallocate ref pixel coords; invalid slots will be filled but filtered out
    uv_r = np.full((M, 2), -1.0, dtype=np.float64)

    if np.any(forward_mask):
        # Only project rays that point forward (avoid division by zero)
        rays_r_fwd = rays_r[:, forward_mask]              # (3, K)
        z_fwd = rays_r_fwd[2, :]                          # (K,)
        # Perspective divide then apply K
        rays_r_norm = rays_r_fwd / z_fwd                  # (3, K), z becomes 1
        uv_h = K @ rays_r_norm                            # (3, K)
        uv_r[forward_mask, 0] = uv_h[0, :]                # u
        uv_r[forward_mask, 1] = uv_h[1, :]                # v

    # --- Step 4a: bounds check with margin, then clip ---
    # Accept pixels that fall within [-margin, W + margin] x [-margin, H + margin].
    # Pixels in that accepted range are clipped to [0, W-1] x [0, H-1] to
    # handle sub-pixel overshoot at image edges.
    in_margin = (
        forward_mask
        & (uv_r[:, 0] >= -bounds_margin)
        & (uv_r[:, 0] <= W - 1 + bounds_margin)
        & (uv_r[:, 1] >= -bounds_margin)
        & (uv_r[:, 1] <= H - 1 + bounds_margin)
    )

    # Clip in-margin points to exact image bounds for safe sampling.
    uv_r[:, 0] = np.clip(uv_r[:, 0], 0.0, W - 1.0)
    uv_r[:, 1] = np.clip(uv_r[:, 1], 0.0, H - 1.0)

    # --- Step 4b: occlusion check ---
    occlusion_enabled = (ref_depth is not None) and (target_depth is not None)
    if occlusion_enabled:
        if ref_depth.shape != (H, W):
            raise ValueError(
                f"ref_depth shape {ref_depth.shape} must match image "
                f"spatial dims ({H}, {W})."
            )
        if target_depth.shape != (H, W):
            raise ValueError(
                f"target_depth shape {target_depth.shape} must match image "
                f"spatial dims ({H}, {W})."
            )

        expected_bg = _estimate_expected_background_depth(
            target_depth, hole_mask, ring_px=ring_px
        )

        if np.isnan(expected_bg) or expected_bg <= 0:
            logger.warning(
                "[transfer_pixels] Could not estimate expected background "
                "depth; skipping occlusion check."
            )
            not_occluded = np.ones(M, dtype=bool)
        else:
            # Sample ref_depth at the (integer-rounded) projected positions.
            # Bilinear interpolation of depth is avoided because depth
            # boundaries are not smooth (they represent surface discontinuities).
            u_int = np.clip(np.round(uv_r[:, 0]).astype(int), 0, W - 1)
            v_int = np.clip(np.round(uv_r[:, 1]).astype(int), 0, H - 1)
            sampled_ref_depth = ref_depth[v_int, u_int]    # (M,)

            min_acceptable = expected_bg * (1.0 - occlusion_tolerance)
            # A ref pixel is "not occluded" if its depth is at least the
            # minimum acceptable background depth. Zero/negative depth
            # values are treated as unknown and passed through.
            not_occluded = (sampled_ref_depth >= min_acceptable) | (sampled_ref_depth <= 0)

            logger.debug(
                "[transfer_pixels] Occlusion check: expected_bg=%.2f, "
                "min_acceptable=%.2f, rejected %d / %d pixels.",
                expected_bg, min_acceptable,
                int(M - not_occluded.sum()), M,
            )
    else:
        not_occluded = np.ones(M, dtype=bool)

    # --- Combine all validity checks ---
    valid = in_margin & not_occluded                      # (M,) bool
    num_valid = int(valid.sum())

    # --- Step 5: bilinear sample ref_image at valid positions ---
    output = target_image.copy()
    filled_mask = np.zeros((H, W), dtype=np.uint8)

    if num_valid > 0:
        uv_valid = uv_r[valid].astype(np.float32)         # (K, 2)
        sampled_colors = _bilinear_sample(ref_image, uv_valid)  # (K, 3) uint8

        # Write sampled colors back to the output at original hole positions
        valid_u_target = u_coords[valid]
        valid_v_target = v_coords[valid]
        output[valid_v_target, valid_u_target] = sampled_colors
        filled_mask[valid_v_target, valid_u_target] = 255

    coverage = num_valid / num_hole_pixels

    # Residual mask = hole_mask AND NOT filled_mask
    residual_mask = np.where(
        (hole_bool) & (filled_mask == 0),
        np.uint8(255),
        np.uint8(0),
    )

    logger.info(
        "[transfer_pixels] Filled %d / %d hole pixels (coverage %.1f%%).",
        num_valid, num_hole_pixels, coverage * 100,
    )

    return TransferResult(
        output=output,
        filled_mask=filled_mask,
        residual_mask=residual_mask,
        coverage=coverage,
    )


# ---------------------------------------------------------------------------
# Multi-reference merging — first-win strategy (default)
# ---------------------------------------------------------------------------

def merge_transfer_results_first_win(
    target_image: np.ndarray,
    hole_mask: np.ndarray,
    results: list[TransferResult],
) -> TransferResult:
    """
    Merge multiple TransferResults using a first-win strategy.

    For each hole pixel, the first reference (in the order of `results`)
    that successfully transferred it is used. Callers should sort `results`
    by heading delta ascending (smallest delta first) so that closer views
    take precedence over farther ones.

    Parameters
    ----------
    target_image : (H, W, 3) uint8 BGR
        Original target image (used as the initial canvas).
    hole_mask : (H, W) uint8
        Original obstacle mask (255 = hole).
    results : list[TransferResult]
        One result per reference frame. List order matters (first wins).

    Returns
    -------
    TransferResult
        Merged result. `coverage` is fraction of hole pixels filled
        across all references.
    """
    if target_image.ndim != 3 or target_image.shape[2] != 3:
        raise ValueError(
            f"target_image must be (H, W, 3), got {target_image.shape}."
        )
    if hole_mask.shape != target_image.shape[:2]:
        raise ValueError(
            f"hole_mask shape {hole_mask.shape} must match image "
            f"spatial dims {target_image.shape[:2]}."
        )
    if len(results) == 0:
        raise ValueError("Cannot merge an empty list of results.")

    H, W = target_image.shape[:2]
    hole_bool = hole_mask > 0
    num_hole_pixels = int(hole_bool.sum())

    output = target_image.copy()
    merged_filled = np.zeros((H, W), dtype=np.uint8)

    for i, res in enumerate(results):
        # Pixels to take from this reference:
        #   hole pixel AND not yet filled AND filled by this reference
        take = (hole_bool) & (merged_filled == 0) & (res.filled_mask > 0)
        if np.any(take):
            output[take] = res.output[take]
            merged_filled[take] = 255
            logger.debug(
                "[merge_first_win] Ref %d contributed %d pixels.",
                i, int(take.sum()),
            )

    residual_mask = np.where(
        (hole_bool) & (merged_filled == 0),
        np.uint8(255),
        np.uint8(0),
    )
    coverage = (
        float(merged_filled.sum() // 255) / num_hole_pixels
        if num_hole_pixels > 0 else 0.0
    )

    logger.info(
        "[merge_first_win] Merged %d references. Final coverage: %.1f%% "
        "(%d / %d hole pixels).",
        len(results), coverage * 100,
        int(merged_filled.sum() // 255), num_hole_pixels,
    )

    return TransferResult(
        output=output,
        filled_mask=merged_filled,
        residual_mask=residual_mask,
        coverage=coverage,
    )


# ---------------------------------------------------------------------------
# Multi-reference merging — weighted strategy (alternative, validate after first-win)
# ---------------------------------------------------------------------------
#
# merge_transfer_results_weighted() is provided as an alternative to first-win.
# It averages contributions from multiple references using per-reference weights,
# which can produce smoother results when several references have comparable
# quality but differ in noise.
#
# Recommended validation order:
#   1. Use merge_transfer_results_first_win() as the default for pipeline.py.
#   2. After the first-win path is verified end-to-end, switch to
#      merge_transfer_results_weighted() and compare SSIM / PSNR.
#   3. Weight scheme: inverse of heading delta (closer views have higher
#      weight). The `weights` argument here is expected to be pre-computed
#      by the caller (pipeline.py) from the heading deltas.
#
def merge_transfer_results_weighted(
    target_image: np.ndarray,
    hole_mask: np.ndarray,
    results: list[TransferResult],
    weights: list[float],
) -> TransferResult:
    """
    Merge multiple TransferResults using per-reference weighted averaging.

    For each hole pixel, the output color is a weighted average of all
    references that successfully transferred that pixel. Pixels filled
    by zero references become residual.

    Parameters
    ----------
    target_image : (H, W, 3) uint8 BGR
    hole_mask : (H, W) uint8
    results : list[TransferResult]
    weights : list[float]
        One weight per reference, must be same length as `results`.
        Weights should be positive. Typical scheme: w_i = 1 / heading_delta_i.

    Returns
    -------
    TransferResult
    """
    if len(results) != len(weights):
        raise ValueError(
            f"len(results) = {len(results)} != len(weights) = {len(weights)}."
        )
    if len(results) == 0:
        raise ValueError("Cannot merge an empty list of results.")
    if any(w <= 0 for w in weights):
        raise ValueError("All weights must be positive.")

    H, W = target_image.shape[:2]
    hole_bool = hole_mask > 0
    num_hole_pixels = int(hole_bool.sum())

    # Accumulate weighted color sum and total weight per pixel.
    # Use float64 to avoid overflow when summing many refs × uint8 values.
    color_accum  = np.zeros((H, W, 3), dtype=np.float64)
    weight_accum = np.zeros((H, W),    dtype=np.float64)

    for res, w in zip(results, weights):
        # Only accumulate where this reference actually contributed a pixel
        filled_bool = res.filled_mask > 0
        # Broadcast weight over the three color channels
        color_accum[filled_bool] += res.output[filled_bool].astype(np.float64) * w
        weight_accum[filled_bool] += w

    # Compose output: weighted average where possible, else keep target pixel.
    output = target_image.copy()
    has_contrib = weight_accum > 0

    if np.any(has_contrib):
        averaged = color_accum[has_contrib] / weight_accum[has_contrib, None]
        # Clip to uint8 range (should already be within due to input dtype)
        averaged = np.clip(np.round(averaged), 0, 255).astype(np.uint8)
        output[has_contrib] = averaged

    # filled_mask: 255 wherever at least one ref contributed to a hole pixel
    filled_mask = np.where(
        (hole_bool) & has_contrib,
        np.uint8(255),
        np.uint8(0),
    )
    residual_mask = np.where(
        (hole_bool) & ~has_contrib,
        np.uint8(255),
        np.uint8(0),
    )
    coverage = (
        float(filled_mask.sum() // 255) / num_hole_pixels
        if num_hole_pixels > 0 else 0.0
    )

    logger.info(
        "[merge_weighted] Merged %d references. Final coverage: %.1f%% "
        "(%d / %d hole pixels).",
        len(results), coverage * 100,
        int(filled_mask.sum() // 255), num_hole_pixels,
    )

    return TransferResult(
        output=output,
        filled_mask=filled_mask,
        residual_mask=residual_mask,
        coverage=coverage,
    )
