"""
data_loader.py

Fetches Street View frames from the Google Street View Static API,
manages disk caching, and exposes StreetViewFrame / MultiViewScene
as the standard data containers used throughout the pipeline.

Full implementation: discussed and ready.
See implementation plan for usage notes.
"""

import os
import cv2
import math
import time
import json
import hashlib
import requests
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


# ─────────────────────────────────────────────
# Data containers (used by all downstream modules)
# ─────────────────────────────────────────────

@dataclass
class StreetViewFrame:
    """
    Single Street View frame with image data and camera parameters.
    All downstream modules (projection, matching, segmentation) consume this.
    """
    image: np.ndarray      # (H, W, 3) BGR uint8
    K: np.ndarray          # (3, 3) camera intrinsic matrix
    heading: float         # compass heading, degrees (0–360)
    pitch: float           # camera pitch, degrees
    fov: float             # horizontal field of view, degrees
    width: int
    height: int
    pano_id: str
    lat: float
    lng: float
    date: str
    cache_key: str


@dataclass
class MultiViewScene:
    """
    Target frame + reference frames for a single scene.
    Input to the full pipeline.
    """
    target: StreetViewFrame
    references: list[StreetViewFrame]
    location_tag: str


# ─────────────────────────────────────────────
# Stubs — to be implemented
# ─────────────────────────────────────────────

def build_intrinsic_matrix(width: int, height: int, fov_deg: float) -> np.ndarray:
    raise NotImplementedError


class FrameCache:
    def __init__(self, cache_dir: str = ".streetview_cache"):
        raise NotImplementedError


class StreetViewClient:
    def __init__(self, api_key: str, **kwargs):
        raise NotImplementedError

    def fetch_frame(self, lat, lng, heading, **kwargs) -> StreetViewFrame:
        raise NotImplementedError

    def fetch_multi_view(self, lat, lng, target_heading,
                         reference_headings, **kwargs) -> MultiViewScene:
        raise NotImplementedError
