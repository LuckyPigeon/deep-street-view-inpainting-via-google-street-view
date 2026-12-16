from __future__ import annotations

import numpy as np

from src.projection import perspective_to_equirect_coords, rotation_matrix_between_views


def test_centre_pixel_round_trip() -> None:
    """Preserve the original centre-pixel sanity check and its 1px threshold."""
    pts = np.array([[320.0, 320.0]], dtype=np.float32)
    eq_coords = perspective_to_equirect_coords(
        pts,
        90.0,
        0.0,
        90.0,
        out_size=(640, 640),
        equirect_size=(4096, 2048),
    )
    assert abs(eq_coords[0, 0] - 3072.0) < 1.0
    assert abs(eq_coords[0, 1] - 1024.0) < 1.0


def test_rotation_matrix_validity() -> None:
    """Preserve the original orthogonality and determinant thresholds."""
    rotation = rotation_matrix_between_views(0.0, 0.0, 30.0, 0.0)
    assert float(np.max(np.abs(rotation.T @ rotation - np.eye(3)))) < 1e-10
    assert abs(float(np.linalg.det(rotation)) - 1.0) < 1e-10


def test_same_view_identity() -> None:
    """Preserve the original same-view identity threshold."""
    rotation = rotation_matrix_between_views(45.0, 5.0, 45.0, 5.0)
    assert float(np.max(np.abs(rotation - np.eye(3)))) < 1e-10


def test_inverse_consistency() -> None:
    """Preserve the original inverse-consistency threshold."""
    forward = rotation_matrix_between_views(0.0, 0.0, 45.0, 10.0)
    backward = rotation_matrix_between_views(45.0, 10.0, 0.0, 0.0)
    assert float(np.max(np.abs(forward - backward.T))) < 1e-10
