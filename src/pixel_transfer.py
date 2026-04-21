"""
pixel_transfer.py  [Phase 3]  ★ core module

Fills obstacle holes in the target frame by warping pixels from reference
frames using the rotation matrix R from matching.py.

Algorithm per hole pixel (u, v) in target:
  1. Back-project to ray:    d_t = K⁻¹ · [u, v, 1]ᵀ,  normalize
  2. Rotate to ref view:     d_r = R.T · d_t   (R.T = R⁻¹ for rotation matrices)
  3. Project to ref image:   p_r = K · (d_r / d_r[2])
  4. Validity check:
       a. p_r is within ref image bounds
       b. ref pixel at p_r is not itself occluded (depth check)
  5. If valid: output[u, v] = bilinear_sample(ref_image, p_r)
     Else:     mark pixel as residual → passed to inpainting.py

Consumed by:
  pipeline.py   — calls transfer_pixels(), receives TransferResult
  inpainting.py — receives TransferResult.residual_mask
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class TransferResult:
    output: np.ndarray          # (H, W, 3) BGR — target with holes partially filled
    residual_mask: np.ndarray   # (H, W) uint8 — pixels still empty after transfer
    coverage: float             # fraction of hole pixels successfully filled (0–1)


def transfer_pixels(
    image_target: np.ndarray,
    image_ref: np.ndarray,
    hole_mask: np.ndarray,
    R: np.ndarray,
    K: np.ndarray,
    depth_ref: "DepthResult | None" = None,
) -> TransferResult:
    raise NotImplementedError


def bilinear_sample(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """
    Sample image at sub-pixel coordinates using bilinear interpolation.

    Args:
        image: (H, W, 3) uint8
        pts:   (N, 2) float, [x, y] coordinates

    Returns:
        (N, 3) uint8 sampled pixel values
    """
    raise NotImplementedError
