"""
inpainting.py  [Phase 4]

Fills residual holes remaining after pixel_transfer.py using LaMa
(Large Mask inpainting). Handles cases where no valid reference pixel
was available (reference also occluded, or out of frame bounds).

Design notes:
  - Input mask is feathered (Gaussian blur on edges) before passing to LaMa
    to avoid sharp seams between transferred and inpainted regions.
  - LaMa is invoked via subprocess (method="lama"), so no direct import of
    LaMa internals is required. Input image and mask are written to a temp
    directory; LaMa's predict.py is called as a subprocess; the output is
    read back into memory and the temp files are cleaned up.
  - method="lama_python" is a stub reserved for future direct-import
    integration. See future_work.md for details.
  - Fallback: method="cv2_telea" uses cv2.inpaint (Telea algorithm).
    No model weights required; useful for rapid iteration.

LaMa mask convention (慣例 A — white = hole):
  LaMa's predict.py reads the mask with img_as_float and uses it directly
  without inversion. 255 = inpaint region.
  If your checkpoint behaves differently, pass invert_mask=True.

Consumed by:
  pipeline.py — final step before saving output image
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------

@dataclass
class InpaintResult:
    output: np.ndarray   # (H, W, 3) BGR — fully inpainted image
    method: str          # "lama" | "lama_python" | "cv2_telea"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _feather_mask(mask: np.ndarray, feather_px: int) -> np.ndarray:
    """
    Apply Gaussian blur to the edges of a binary mask to create a soft
    transition zone. The blurred mask is passed to LaMa so the model
    perceives a gradual boundary rather than a hard edge.

    Kernel size is derived from feather_px: size = 2 * feather_px + 1
    (must be odd for GaussianBlur). sigma=0 lets OpenCV auto-compute sigma
    from kernel size (sigma ≈ 0.3 * ((ksize-1)*0.5 - 1) + 0.8).

    Parameters
    ----------
    mask : (H, W) uint8
        Binary mask: 255 = inpaint region, 0 = keep.
    feather_px : int
        Blur radius in pixels. 0 = no feathering (returns mask unchanged).

    Returns
    -------
    (H, W) uint8 feathered mask.
    """
    if feather_px <= 0:
        return mask.copy()

    ksize = 2 * feather_px + 1
    feathered = cv2.GaussianBlur(
        mask.astype(np.float32),
        ksize=(ksize, ksize),
        sigmaX=0,
    )
    # Clip back to [0, 255] and convert to uint8.
    # Values at the hard centre of the hole remain close to 255;
    # values at the boundary gradient down toward 0.
    return np.clip(feathered, 0, 255).astype(np.uint8)


def _run_lama_subprocess(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    lama_repo_dir: str,
    lama_config: str,
    lama_checkpoint: str,
    invert_mask: bool,
    device: str,
) -> np.ndarray:
    """
    Run LaMa inpainting via subprocess call to LaMa's predict.py.

    Flow
    ----
    1. Write image (PNG) and mask (PNG) to a temp input directory.
    2. Call:
         python predict.py \\
             model.path=<checkpoint> \\
             indir=<tmp_in> outdir=<tmp_out> \\
             dataset.img_suffix=.png
    3. Read the output PNG back into memory.
    4. Clean up temp directories.

    LaMa predict.py expects the mask filename to be
    <stem>_mask.png alongside <stem>.png in the same indir.

    Parameters
    ----------
    image_bgr : (H, W, 3) uint8
    mask      : (H, W) uint8 — feathered, 255 = inpaint region
    lama_repo_dir  : path to the cloned LaMa repository root
    lama_config    : config name, e.g. "predict_config" (no .yaml extension)
    lama_checkpoint: path to the LaMa checkpoint directory
    invert_mask    : if True, write (255 - mask) so that 0 = inpaint region
    device         : "cpu" or "cuda"

    Returns
    -------
    (H, W, 3) uint8 BGR inpainted image.

    Raises
    ------
    RuntimeError
        If LaMa subprocess exits with non-zero status, or output file
        is not found after the call.
    FileNotFoundError
        If lama_repo_dir or lama_checkpoint does not exist.
    """
    lama_repo = Path(lama_repo_dir).resolve()
    if not lama_repo.exists():
        raise FileNotFoundError(
            f"LaMa repo directory not found: {lama_repo}\n"
            "Clone with: git clone https://github.com/advimman/lama.git"
        )

    checkpoint_path = Path(lama_checkpoint).resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"LaMa checkpoint not found: {checkpoint_path}\n"
            "Download weights from the LaMa releases page."
        )

    # --- Write temp files ---
    tmp_root = Path(tempfile.mkdtemp(prefix="lama_inpaint_"))
    tmp_in   = tmp_root / "input"
    tmp_out  = tmp_root / "output"
    tmp_in.mkdir()
    tmp_out.mkdir()

    stem = "frame"
    img_path  = tmp_in / f"{stem}.png"
    mask_path = tmp_in / f"{stem}_mask.png"

    try:
        # LaMa expects mask convention: 255 = inpaint region (white = hole).
        # Invert if the checkpoint uses the opposite convention.
        mask_to_write = (255 - mask) if invert_mask else mask

        cv2.imwrite(str(img_path),  image_bgr)
        cv2.imwrite(str(mask_path), mask_to_write)

        # --- Build subprocess command ---
        predict_script = lama_repo / "predict.py"
        cmd = [
            "python", str(predict_script),
            f"model.path={checkpoint_path}",
            f"indir={tmp_in}",
            f"outdir={tmp_out}",
            "dataset.img_suffix=.png",
            f"device={device}",
        ]
        if lama_config:
            cmd.append(f"--config-name={lama_config}")

        logger.info("[_run_lama_subprocess] Running LaMa: %s", " ".join(cmd))

        result = subprocess.run(
            cmd,
            cwd=str(lama_repo),
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"LaMa predict.py exited with code {result.returncode}.\n"
                f"stdout:\n{result.stdout}\n"
                f"stderr:\n{result.stderr}"
            )

        # --- Read output ---
        # LaMa writes output as <stem>.png in outdir.
        output_path = tmp_out / f"{stem}.png"
        if not output_path.exists():
            # Some LaMa versions suffix the output differently; try a glob.
            candidates = list(tmp_out.glob("*.png"))
            if not candidates:
                raise RuntimeError(
                    f"LaMa produced no output PNG in {tmp_out}.\n"
                    f"LaMa stdout:\n{result.stdout}\n"
                    f"LaMa stderr:\n{result.stderr}"
                )
            output_path = candidates[0]
            logger.warning(
                "[_run_lama_subprocess] Expected %s but found %s; using it.",
                tmp_out / f"{stem}.png", output_path,
            )

        output_bgr = cv2.imread(str(output_path))
        if output_bgr is None:
            raise RuntimeError(
                f"cv2.imread failed to read LaMa output: {output_path}"
            )

        return output_bgr

    finally:
        # Always clean up temp directory, even on error.
        shutil.rmtree(tmp_root, ignore_errors=True)


def _run_cv2_telea(
    image_bgr: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """
    Fast inpainting fallback using OpenCV's Telea algorithm.

    cv2.inpaint expects mask: 255 = inpaint region (same as LaMa convention A).
    Radius 3 is the standard default; larger values produce smoother but
    slower results and are rarely needed for small residual holes.

    Parameters
    ----------
    image_bgr : (H, W, 3) uint8
    mask      : (H, W) uint8 — 255 = inpaint region (not feathered;
                cv2.inpaint requires a hard binary mask)

    Returns
    -------
    (H, W, 3) uint8 inpainted image.
    """
    # cv2.inpaint requires the mask to be a strict binary uint8.
    # Binarise in case a feathered mask is passed in accidentally.
    binary_mask = (mask > 0).astype(np.uint8) * 255

    return cv2.inpaint(
        image_bgr,
        binary_mask,
        inpaintRadius=3,
        flags=cv2.INPAINT_TELEA,
    )


def _run_lama_python_stub(
    image_bgr: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """
    Stub for direct Python import of LaMa (method="lama_python").

    Not yet implemented. See future_work.md for the planned integration.
    Falls back to cv2_telea with a warning so the pipeline does not crash
    if this method is accidentally selected.
    """
    logger.warning(
        "[inpainting] method='lama_python' is not yet implemented. "
        "Falling back to cv2_telea. See future_work.md for details."
    )
    return _run_cv2_telea(image_bgr, mask)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def inpaint_residual(
    image: np.ndarray,
    residual_mask: np.ndarray,
    method: str = "lama",
    feather_px: int = 8,
    invert_mask: bool = False,
    lama_repo_dir: str = "lama",
    lama_config: str = "predict_config",
    lama_checkpoint: str = "lama/big-lama",
    device: str = "cpu",
) -> InpaintResult:
    """
    Fill residual holes in `image` using the specified inpainting method.

    The residual_mask marks pixels that pixel_transfer.py could not fill
    (reference frame also occluded, or projected outside image bounds).
    This function is the final step before the pipeline saves its output.

    Feathering
    ----------
    Before calling LaMa, the residual_mask is feathered with a Gaussian
    blur of radius feather_px. This softens the boundary so LaMa generates
    a gradual transition rather than a sharp seam at the edge of the
    inpainted region.
    cv2_telea does NOT use feathering (it requires a hard binary mask).

    Parameters
    ----------
    image : (H, W, 3) uint8 BGR
        Target image with residual holes. Obstacle pixels in the hole
        region are still present (as wrong values); LaMa will overwrite them.
    residual_mask : (H, W) uint8
        Binary mask: 255 = pixel needs inpainting, 0 = pixel is valid.
        Comes from TransferResult.residual_mask.
    method : str
        "lama"        — subprocess call to LaMa predict.py (default)
        "lama_python" — direct Python import of LaMa (stub; see future_work.md)
        "cv2_telea"   — OpenCV Telea fallback (no model weights required)
    feather_px : int
        Gaussian blur radius for mask feathering (LaMa only). 0 = no feather.
    invert_mask : bool
        If True, invert the mask before writing (255 → 0, 0 → 255).
        Use when your LaMa checkpoint treats 0 as the inpaint region.
        Default False (LaMa convention A: 255 = inpaint region).
    lama_repo_dir : str
        Path to the cloned LaMa repository root. Used by method="lama".
    lama_config : str
        LaMa config name passed to predict.py via --config-name.
    lama_checkpoint : str
        Path to the LaMa checkpoint directory.
    device : str
        "cpu" or "cuda". Passed to LaMa predict.py.

    Returns
    -------
    InpaintResult

    Raises
    ------
    ValueError
        If image or residual_mask shape / dtype is invalid, or if an
        unknown method string is provided.
    RuntimeError
        If LaMa subprocess fails (method="lama").
    """
    # --- Input validation ---
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"image must be (H, W, 3) BGR, got shape {image.shape}."
        )
    if image.dtype != np.uint8:
        raise ValueError(
            f"image must be uint8, got dtype {image.dtype}."
        )
    if residual_mask.shape != image.shape[:2]:
        raise ValueError(
            f"residual_mask shape {residual_mask.shape} must match "
            f"image spatial dims {image.shape[:2]}."
        )
    if residual_mask.dtype != np.uint8:
        raise ValueError(
            f"residual_mask must be uint8, got dtype {residual_mask.dtype}."
        )

    valid_methods = {"lama", "lama_python", "cv2_telea"}
    if method not in valid_methods:
        raise ValueError(
            f"Unknown method '{method}'. Valid options: {valid_methods}."
        )

    H, W = image.shape[:2]
    num_residual = int((residual_mask > 0).sum())

    # Fast path: nothing to inpaint.
    if num_residual == 0:
        logger.debug("[inpaint_residual] No residual pixels; returning image unchanged.")
        return InpaintResult(output=image.copy(), method=method)

    logger.info(
        "[inpaint_residual] method=%s  residual_pixels=%d  feather_px=%d",
        method, num_residual, feather_px,
    )

    # --- Dispatch ---
    if method == "lama":
        feathered = _feather_mask(residual_mask, feather_px)
        output = _run_lama_subprocess(
            image_bgr=image,
            mask=feathered,
            lama_repo_dir=lama_repo_dir,
            lama_config=lama_config,
            lama_checkpoint=lama_checkpoint,
            invert_mask=invert_mask,
            device=device,
        )
        # Boundary check: LaMa should return same spatial dims.
        if output.shape[:2] != (H, W):
            raise RuntimeError(
                f"LaMa output shape {output.shape[:2]} != input ({H}, {W}). "
                "Check LaMa config for output resolution settings."
            )

    elif method == "lama_python":
        feathered = _feather_mask(residual_mask, feather_px)
        output = _run_lama_python_stub(image, feathered)

    else:  # cv2_telea
        # cv2.inpaint requires hard binary mask; skip feathering.
        output = _run_cv2_telea(image, residual_mask)

    return InpaintResult(output=output, method=method)
