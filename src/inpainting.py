"""
inpainting.py  [Phase 4]

Fills residual holes remaining after pixel_transfer.py using LaMa
(Large Mask inpainting). Handles cases where no valid reference pixel
was available (reference also occluded, or out of frame bounds).

Design notes:
  - Input mask should be feathered (Gaussian blur on edges) before passing
    to LaMa to avoid sharp seams between transferred and inpainted regions.
  - LaMa is loaded as a local checkpoint; see README for setup.
  - Fallback: cv2.inpaint (Telea / Navier-Stokes) for quick testing
    without the LaMa dependency.

Consumed by:
  pipeline.py — final step before saving output image
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class InpaintResult:
    output: np.ndarray      # (H, W, 3) BGR — fully filled image
    method: str             # "lama" or "cv2_telea" (fallback)


def inpaint_residual(
    image: np.ndarray,
    residual_mask: np.ndarray,
    method: str = "lama",
    feather_px: int = 8,
) -> InpaintResult:
    raise NotImplementedError
