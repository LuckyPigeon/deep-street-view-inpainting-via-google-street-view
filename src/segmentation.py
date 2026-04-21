"""
segmentation.py  [Phase 2]

Instance segmentation using YOLOv8-seg.
Detects cars (class 2) and buses (class 5) as obstacle candidates.

Design notes:
  - Singleton model loading via ModelRegistry (load once, reuse across calls).
  - Masks are resized to the original image resolution before returning.
  - combined_mask is a binary union of all instance masks, dilated by
    dilation_px pixels to ensure obstacle edges are fully covered.
  - combined_mask is consumed by pixel_transfer.py (defines hole pixels)
    and matching.py (filters out keypoints on the obstacle).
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
class SegmentationResult:
    masks: np.ndarray           # (N, H, W) float32 — one mask per instance
    bboxes: np.ndarray          # (N, 4) float32 — [x1, y1, x2, y2]
    classes: np.ndarray         # (N,)  int — class IDs (2=car, 5=bus)
    combined_mask: np.ndarray   # (H, W) uint8 — union mask, values 0 or 255
    image_h: int
    image_w: int

    @property
    def num_detections(self) -> int:
        return len(self.bboxes)


# ---------------------------------------------------------------------------
# Singleton model registry
# ---------------------------------------------------------------------------

class ModelRegistry:
    """
    Lazily loads and caches YOLO models by model_path.

    Pattern: first call loads from disk; subsequent calls return the cached
    instance directly. This avoids the ~1-2 s overhead of repeated disk I/O
    and GPU memory allocation when segment_obstacles() is called in a loop.
    """
    _cache: dict = {}

    @classmethod
    def get(cls, model_path: str):
        """
        Returns a cached YOLO model instance, loading it if necessary.

        Parameters
        ----------
        model_path : str
            Model filename (e.g. "yolov8n-seg.pt") or absolute path to
            a local checkpoint.
        """
        if model_path not in cls._cache:
            try:
                from ultralytics import YOLO  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "ultralytics is required for segmentation.\n"
                    "Install with: pip install ultralytics"
                ) from exc

            logger.info("[ModelRegistry] Loading YOLO model: %s", model_path)
            cls._cache[model_path] = YOLO(model_path)
            logger.info("[ModelRegistry] Model loaded and cached.")

        return cls._cache[model_path]

    @classmethod
    def clear(cls) -> None:
        """Evict all cached models (useful in tests)."""
        cls._cache.clear()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _make_dilation_kernel(radius: int) -> np.ndarray:
    """
    Build a circular morphological kernel of the given pixel radius.

    A circular kernel (ellipse shape in OpenCV) is preferred over a square
    kernel because it dilates uniformly in all directions, avoiding the
    'squared-off corners' artefact of a rectangular structuring element.
    """
    size = 2 * radius + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _build_empty_result(H: int, W: int) -> SegmentationResult:
    """Return a zero-detection SegmentationResult with the correct shapes."""
    return SegmentationResult(
        masks=np.zeros((0, H, W), dtype=np.float32),
        bboxes=np.zeros((0, 4), dtype=np.float32),
        classes=np.zeros((0,), dtype=int),
        combined_mask=np.zeros((H, W), dtype=np.uint8),
        image_h=H,
        image_w=W,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def segment_obstacles(
    image: np.ndarray,
    model_path: str = "yolov8n-seg.pt",
    target_classes: list[int] = [2, 5],
    dilation_px: int = 8,
    conf_threshold: float = 0.25,
) -> SegmentationResult:
    """
    Detect and segment obstacle vehicles in a perspective image.

    Parameters
    ----------
    image : np.ndarray
        BGR image, shape (H, W, 3), dtype uint8.
    model_path : str
        YOLOv8-seg checkpoint name or path.
    target_classes : list[int]
        YOLO class IDs to treat as obstacles.
        Default: [2 (car), 5 (bus)].
    dilation_px : int
        Dilation radius in pixels applied to each instance mask before
        computing the union. Covers the 1–3 px boundary fringe typical
        of undilated YOLOv8 outputs.
    conf_threshold : float
        Minimum detection confidence to keep an instance.

    Returns
    -------
    SegmentationResult
        If no vehicles are detected, all arrays are empty and combined_mask
        is all zeros — callers do not need to special-case this.

    Raises
    ------
    ValueError
        If `image` is not a 3-channel uint8 array.
    """
    # --- Input validation ---
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Expected BGR image with shape (H, W, 3), got shape {image.shape}."
        )
    if image.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 image, got dtype {image.dtype}. "
            "Convert with image.astype(np.uint8) if values are in [0, 255]."
        )

    H, W = image.shape[:2]
    target_class_set = set(target_classes)

    # --- Model inference ---
    model = ModelRegistry.get(model_path)
    yolo_results = model(image, conf=conf_threshold, verbose=False)

    # Guard: no predictions at all
    if not yolo_results or yolo_results[0].masks is None:
        logger.debug("[segment_obstacles] No detections.")
        return _build_empty_result(H, W)

    result = yolo_results[0]

    # --- Filter by target class ---
    # result.boxes.cls  : (N_all,) float tensor on device
    # result.boxes.xyxy : (N_all, 4) float tensor
    # result.masks.data : (N_all, mask_H, mask_W) float tensor
    detected_classes = result.boxes.cls.cpu().numpy().astype(int)   # (N_all,)
    keep_indices = [
        i for i, cls_id in enumerate(detected_classes)
        if cls_id in target_class_set
    ]

    if not keep_indices:
        logger.debug("[segment_obstacles] No vehicle-class detections.")
        return _build_empty_result(H, W)

    # --- Extract bboxes and classes for kept instances ---
    kept_classes = detected_classes[keep_indices]                        # (N,)
    kept_bboxes  = result.boxes.xyxy.cpu().numpy()[keep_indices]         # (N, 4)

    # Boundary check: clamp bboxes to image dimensions
    kept_bboxes[:, [0, 2]] = np.clip(kept_bboxes[:, [0, 2]], 0, W)
    kept_bboxes[:, [1, 3]] = np.clip(kept_bboxes[:, [1, 3]], 0, H)

    # --- Resize masks to original image resolution ---
    # YOLOv8 outputs masks at a reduced resolution (typically 160×160).
    # We resize each mask to (H, W) using bilinear interpolation so that
    # mask coordinates align exactly with the input image pixel grid.
    raw_masks = result.masks.data.cpu().numpy()[keep_indices]    # (N, mH, mW)
    N = len(keep_indices)
    resized_masks = np.zeros((N, H, W), dtype=np.float32)

    for i in range(N):
        resized_masks[i] = cv2.resize(
            raw_masks[i],
            (W, H),                      # cv2.resize takes (width, height)
            interpolation=cv2.INTER_LINEAR,
        )

    # Threshold soft masks → binary (threshold at 0.5 matches ultralytics default)
    binary_masks = (resized_masks > 0.5).astype(np.float32)    # (N, H, W)

    # --- Build combined mask with dilation ---
    # Union of all binary instance masks, then dilate to cover edge fringes.
    union = np.any(binary_masks > 0, axis=0).astype(np.uint8) * 255   # (H, W)

    if dilation_px > 0:
        kernel = _make_dilation_kernel(dilation_px)
        union = cv2.dilate(union, kernel, iterations=1)

    logger.debug(
        "[segment_obstacles] Detected %d vehicle(s). "
        "Mask coverage: %.1f%%",
        N,
        float(union.sum()) / (255 * H * W) * 100,
    )

    return SegmentationResult(
        masks=binary_masks,
        bboxes=kept_bboxes.astype(np.float32),
        classes=kept_classes,
        combined_mask=union,
        image_h=H,
        image_w=W,
    )
