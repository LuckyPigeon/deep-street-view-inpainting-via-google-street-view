"""
utils/format_converter.py

Converts images between the three formats used in this project:
  - OpenCV (BGR, HWC, uint8)       — default internal format
  - LightGlue (RGB, CHW, float32)  — required by SuperPoint / LightGlue
  - Ultralytics (RGB, BCHW, float32 640x640) — required by YOLOv8 direct tensor input

Always load images with cv2.imread() (OpenCV BGR) as the canonical format,
then convert to the target format just before calling the respective model.

Bugs fixed from eval_model.py:
  - to_ultralytics: parameter was named 'image' but body used 'img' (NameError)
"""

import cv2
import torch
import numpy as np


def to_lightglue(image: np.ndarray) -> torch.Tensor:
    """
    Convert OpenCV BGR image to LightGlue tensor.

    Args:
        image: (H, W, 3) BGR uint8 ndarray

    Returns:
        (3, H, W) float32 tensor in [0, 1], RGB channel order
    """
    assert image is not None and image.size > 0, "Empty image"
    assert image.ndim == 3 and image.shape[2] == 3, \
        f"Expected (H, W, 3), got {image.shape}"
    assert image.dtype == np.uint8, f"Expected uint8, got {image.dtype}"

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(
        rgb.astype(np.float32) / 255.0
    ).permute(2, 0, 1)  # HWC → CHW
    return tensor


def from_lightglue(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert LightGlue tensor back to OpenCV BGR image.

    Args:
        tensor: (3, H, W) float32 tensor in [0, 1]

    Returns:
        (H, W, 3) BGR uint8 ndarray
    """
    assert tensor.ndim == 3 and tensor.shape[0] == 3, \
        f"Expected (3, H, W), got {tensor.shape}"

    np_img = tensor.cpu().numpy().transpose(1, 2, 0)  # CHW → HWC
    np_img = (np_img * 255.0).clip(0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
    return bgr


def to_ultralytics(image: np.ndarray, size: int = 640) -> torch.Tensor:
    """
    Convert OpenCV BGR image to Ultralytics YOLOv8 input tensor.

    Args:
        image: (H, W, 3) BGR uint8 ndarray
        size:  target size (must be a multiple of 32)

    Returns:
        (1, 3, size, size) float32 tensor in [0, 1], RGB channel order

    Bug fixed: original code used 'img' inside function but parameter was 'image'.
    """
    assert image is not None and image.size > 0, "Empty image"
    assert image.ndim == 3 and image.shape[2] == 3, \
        f"Expected (H, W, 3), got {image.shape}"
    assert size % 32 == 0, f"Size must be a multiple of 32, got {size}"

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)           # BGR → RGB
    resized = cv2.resize(rgb, (size, size))                # resize to model input
    tensor = torch.from_numpy(resized).permute(2, 0, 1)   # HWC → CHW
    tensor = tensor.float() / 255.0                        # normalize [0, 1]
    tensor = tensor.unsqueeze(0)                           # CHW → BCHW (batch=1)
    return tensor


def format_converter(image: np.ndarray, fmt: str, **kwargs) -> torch.Tensor | np.ndarray:
    """
    Unified entry point matching the original eval_model.py interface.
    Prefer calling to_lightglue / from_lightglue / to_ultralytics directly.

    Args:
        image:  input image
        fmt:    "to_lightglue" | "to_cv" | "to_ultralytics"
    """
    dispatch = {
        "to_lightglue":   to_lightglue,
        "to_cv":          from_lightglue,
        "to_ultralytics": to_ultralytics,
    }
    if fmt not in dispatch:
        raise ValueError(
            f"Unknown format '{fmt}'. "
            f"Valid options: {list(dispatch.keys())}"
        )
    return dispatch[fmt](image, **kwargs)
