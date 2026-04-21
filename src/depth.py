"""
depth.py  [Phase 2]

Monocular depth estimation using ZoeDepth (preferred) or MiDaS as fallback.

ZoeDepth vs MiDaS:
  ZoeDepth outputs metric depth in metres — values are comparable across
  frames, which is required for 3D box estimation and occlusion checking
  in pixel_transfer.py.
  MiDaS outputs relative (inverse) depth — values are not comparable
  across frames without additional scale alignment.

Design notes:
  - Singleton model loading (same pattern as ModelRegistry in segmentation.py).
  - scale_align() adjusts the depth map of a reference frame to match the
    scale of the target frame using overlapping region statistics.
  - DepthResult is consumed by pixel_transfer.py for occlusion checking:
    if a reference pixel's depth is greater than the target background depth
    at the warp destination, that pixel is behind another surface and should
    not be transferred.

Occlusion check logic (used in pixel_transfer.py):
  Given a hole pixel (u, v) in the target frame and its corresponding
  position p_r in the reference frame:
    - depth_ref[p_r]  = depth of the scene point visible in the reference
    - depth_target_bg = expected background depth at (u, v) in the target
  If depth_ref[p_r] > depth_target_bg * occlusion_tolerance, the reference
  pixel is *behind* the background surface (occluded by something in ref)
  and must not be transferred.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------

@dataclass
class DepthResult:
    depth: np.ndarray   # (H, W) float32
                        #   ZoeDepth: metric depth in metres (positive = forward)
                        #   MiDaS:    relative inverse depth (unitless)
    is_metric: bool     # True  → ZoeDepth metric metres
                        # False → MiDaS relative inverse depth
    image_h: int
    image_w: int


# ---------------------------------------------------------------------------
# Singleton depth model registry
# ---------------------------------------------------------------------------

class _DepthModelRegistry:
    """
    Lazily loads and caches depth models (ZoeDepth / MiDaS).
    Keys are model type strings: "zoedepth" or "midas".
    """
    _cache: dict = {}

    @classmethod
    def get_zoedepth(cls):
        if "zoedepth" not in cls._cache:
            try:
                import torch
                from zoedepth.models.builder import build_model       # type: ignore
                from zoedepth.utils.config import get_config          # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "ZoeDepth is required for metric depth estimation.\n"
                    "Install with: pip install git+https://github.com/isl-org/ZoeDepth.git"
                ) from exc

            logger.info("[DepthRegistry] Loading ZoeDepth (ZoeD_N) …")
            conf  = get_config("zoedepth", "infer")
            model = build_model(conf)
            model.eval()
            if torch.cuda.is_available():
                model = model.cuda()
            cls._cache["zoedepth"] = model
            logger.info("[DepthRegistry] ZoeDepth loaded.")

        return cls._cache["zoedepth"]

    @classmethod
    def get_midas(cls):
        if "midas" not in cls._cache:
            try:
                import timm  # noqa: F401 — confirms timm is installed
            except ImportError as exc:
                raise ImportError(
                    "timm is required for MiDaS.\n"
                    "Install with: pip install timm"
                ) from exc

            logger.info("[DepthRegistry] Loading MiDaS (DPT_Large) …")
            model = torch.hub.load(
                "intel-isl/MiDaS", "DPT_Large", pretrained=True, verbose=False
            )
            model.eval()
            if torch.cuda.is_available():
                model = model.cuda()

            # Store transform alongside model for convenience
            transforms = torch.hub.load(
                "intel-isl/MiDaS", "transforms", verbose=False
            )
            cls._cache["midas"] = (model, transforms.dpt_transform)
            logger.info("[DepthRegistry] MiDaS loaded.")

        return cls._cache["midas"]

    @classmethod
    def clear(cls) -> None:
        cls._cache.clear()


# ---------------------------------------------------------------------------
# Internal inference helpers
# ---------------------------------------------------------------------------

def _run_zoedepth(image_bgr: np.ndarray) -> np.ndarray:
    """
    Run ZoeDepth inference.

    Parameters
    ----------
    image_bgr : (H, W, 3) uint8

    Returns
    -------
    depth : (H, W) float32  metric depth in metres
    """
    import PIL.Image  # type: ignore

    model  = _DepthModelRegistry.get_zoedepth()
    device = next(model.parameters()).device

    # ZoeDepth expects a PIL RGB image
    rgb_pil = PIL.Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))

    with torch.no_grad():
        depth_tensor = model.infer_pil(rgb_pil)   # returns (H, W) tensor or ndarray

    if isinstance(depth_tensor, torch.Tensor):
        depth = depth_tensor.squeeze().cpu().numpy()
    else:
        depth = np.asarray(depth_tensor).squeeze()

    return depth.astype(np.float32)


def _run_midas(image_bgr: np.ndarray) -> np.ndarray:
    """
    Run MiDaS DPT_Large inference.

    Returns
    -------
    depth : (H, W) float32  relative inverse depth (larger = closer)
    """
    H, W = image_bgr.shape[:2]
    model, transform = _DepthModelRegistry.get_midas()
    device = next(model.parameters()).device

    # MiDaS transform expects RGB uint8 numpy array
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    input_tensor = transform(rgb).to(device)     # (1, 3, H', W')

    with torch.no_grad():
        prediction = model(input_tensor)         # (1, H', W') or (H', W')
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1) if prediction.ndim == 3 else prediction.unsqueeze(0).unsqueeze(0),
            size=(H, W),
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth = prediction.cpu().numpy().astype(np.float32)
    return depth


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def estimate_depth(
    image: np.ndarray,
    prefer_zoedepth: bool = True,
) -> DepthResult:
    """
    Estimate per-pixel depth for a perspective image.

    Tries ZoeDepth first (metric, metres) if prefer_zoedepth=True.
    Falls back to MiDaS (relative inverse depth) if ZoeDepth import fails.

    Parameters
    ----------
    image : np.ndarray
        BGR image, shape (H, W, 3), dtype uint8.
    prefer_zoedepth : bool
        If True, attempt ZoeDepth first.  Falls back to MiDaS on ImportError.
        If False, use MiDaS directly (useful for fast iteration).

    Returns
    -------
    DepthResult

    Raises
    ------
    ValueError
        If image shape or dtype is invalid.
    RuntimeError
        If both ZoeDepth and MiDaS fail to load.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Expected BGR image (H, W, 3), got shape {image.shape}."
        )
    if image.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 image, got dtype {image.dtype}."
        )

    H, W = image.shape[:2]

    if prefer_zoedepth:
        try:
            depth_map = _run_zoedepth(image)
            # Boundary check: ZoeDepth should return positive values; clamp negatives.
            depth_map = np.clip(depth_map, 0.0, None)
            is_metric = True
            logger.debug("[estimate_depth] ZoeDepth inference complete. "
                         "depth range [%.2f, %.2f] m", depth_map.min(), depth_map.max())
        except (ImportError, Exception) as exc:
            logger.warning(
                "[estimate_depth] ZoeDepth failed (%s). Falling back to MiDaS.", exc
            )
            try:
                depth_map = _run_midas(image)
                is_metric = False
                logger.debug("[estimate_depth] MiDaS fallback complete.")
            except Exception as exc2:
                raise RuntimeError(
                    f"Both ZoeDepth and MiDaS failed.\n"
                    f"  ZoeDepth error: {exc}\n"
                    f"  MiDaS error:    {exc2}"
                ) from exc2
    else:
        try:
            depth_map = _run_midas(image)
            is_metric = False
        except Exception as exc:
            raise RuntimeError(f"MiDaS inference failed: {exc}") from exc

    # Validate output shape
    if depth_map.shape != (H, W):
        raise RuntimeError(
            f"Depth map shape {depth_map.shape} does not match input image ({H}, {W})."
        )

    return DepthResult(
        depth=depth_map.astype(np.float32),
        is_metric=is_metric,
        image_h=H,
        image_w=W,
    )


def scale_align(
    depth_ref: DepthResult,
    depth_target: DepthResult,
    overlap_mask: np.ndarray,
) -> DepthResult:
    """
    Align the scale of depth_ref to match depth_target in the overlapping region.

    This function is only meaningful when is_metric=False (MiDaS relative depth),
    because MiDaS values are not comparable across frames without alignment.
    For ZoeDepth metric depth, no alignment is needed and this function returns
    a copy of depth_ref unchanged.

    Algorithm (median-ratio scale alignment):
    -----------------------------------------
    We want scalar s such that:
        s · depth_ref ≈ depth_target  in the overlap region.

    Using median ratio (rather than least-squares) because:
      - It is robust to outliers and depth boundary artefacts.
      - The overlap region often contains large homogeneous areas where depth
        is constant (sky, walls), which would make least-squares ill-conditioned.

        s = median( depth_target[overlap] / depth_ref[overlap] )

    Boundary check:
      - depth_ref values of 0 in the overlap region are excluded to avoid
        division-by-zero.
      - If the overlap region is empty or all-zero in depth_ref, a warning
        is issued and depth_ref is returned unchanged.

    Parameters
    ----------
    depth_ref : DepthResult
        Depth map of the reference frame to be rescaled.
    depth_target : DepthResult
        Depth map of the target frame (the scale reference).
    overlap_mask : np.ndarray
        (H, W) uint8 mask: 255 = pixels that are visible in both frames.
        Typically computed from the warped valid-pixel region in pixel_transfer.py.

    Returns
    -------
    DepthResult
        A new DepthResult with depth_ref.depth rescaled to match depth_target.
        `is_metric` remains False (scale alignment does not produce metric depth).
    """
    # ZoeDepth metric depth: no alignment needed
    if depth_ref.is_metric:
        logger.debug("[scale_align] depth_ref is metric; no alignment needed.")
        return copy.copy(depth_ref)

    # Validate shapes
    if depth_ref.depth.shape != depth_target.depth.shape:
        raise ValueError(
            f"depth_ref shape {depth_ref.depth.shape} != "
            f"depth_target shape {depth_target.depth.shape}."
        )
    if overlap_mask.shape != depth_ref.depth.shape:
        raise ValueError(
            f"overlap_mask shape {overlap_mask.shape} != "
            f"depth shape {depth_ref.depth.shape}."
        )

    bool_mask = overlap_mask > 0
    ref_vals    = depth_ref.depth[bool_mask].astype(np.float64)
    target_vals = depth_target.depth[bool_mask].astype(np.float64)

    # Exclude zero or negative ref depths to avoid division-by-zero
    valid = ref_vals > 0
    if valid.sum() == 0:
        logger.warning(
            "[scale_align] No valid (non-zero) depth_ref pixels in overlap region. "
            "Returning depth_ref unchanged."
        )
        return copy.copy(depth_ref)

    ratios = target_vals[valid] / ref_vals[valid]

    # Filter extreme outliers before median (values outside [1e-3, 1e3])
    ratios = ratios[(ratios > 1e-3) & (ratios < 1e3)]
    if len(ratios) == 0:
        logger.warning(
            "[scale_align] All ratio values are extreme outliers. "
            "Returning depth_ref unchanged."
        )
        return copy.copy(depth_ref)

    scale = float(np.median(ratios))

    logger.debug(
        "[scale_align] Scale factor = %.4f (computed over %d overlap pixels).",
        scale, int(valid.sum()),
    )

    aligned_depth = (depth_ref.depth.astype(np.float64) * scale).astype(np.float32)

    return DepthResult(
        depth=aligned_depth,
        is_metric=False,   # still relative depth, just scale-aligned
        image_h=depth_ref.image_h,
        image_w=depth_ref.image_w,
    )
