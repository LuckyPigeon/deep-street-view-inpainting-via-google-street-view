from __future__ import annotations

import numpy as np
import pytest

from src.projection import build_camera_matrix


@pytest.fixture
def rng() -> np.random.Generator:
    """Return a reproducible random number generator."""
    return np.random.default_rng(0)


@pytest.fixture
def K640() -> np.ndarray:
    """Return the (3, 3) float64 camera matrix for a 640px, 90 degree view."""
    return build_camera_matrix(640, 640, 90)
