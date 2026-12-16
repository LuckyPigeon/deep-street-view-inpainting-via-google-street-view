"""Direction, pose and plane-homography tests for src/projection.py (Stage 2, D10, D20).

Each test states the convention it pins down. MILESTONE §3, §6, §8.2, §10.3.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.projection import (
    build_camera_matrix,
    build_rotation_matrix,
    equirect_to_perspective,
    ground_plane_in_camera,
    latlng_to_local_xyz,
    perspective_to_equirect_coords,
    plane_homography,
    pose_from_metadata,
    relative_pose,
    rotation_matrix_between_views,
)

S30 = 0.5
C30 = math.sqrt(3.0) / 2.0


def _forward(heading: float, pitch: float) -> np.ndarray:
    return build_rotation_matrix(heading, pitch)[:, 2]


# ─── Camera orientation ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("heading", "expected"),
    [
        (0.0, (0.0, 0.0, -1.0)),  # North = -Z
        (90.0, (1.0, 0.0, 0.0)),  # East = +X
        (180.0, (0.0, 0.0, 1.0)),  # South = +Z
        (270.0, (-1.0, 0.0, 0.0)),  # West = -X
        (360.0, (0.0, 0.0, -1.0)),  # wraps
        (-90.0, (-1.0, 0.0, 0.0)),
    ],
)
def test_heading_forward_direction(heading: float, expected: tuple[float, float, float]) -> None:
    np.testing.assert_allclose(_forward(heading, 0.0), expected, atol=1e-12)


@pytest.mark.parametrize(
    ("heading", "pitch", "expected"),
    [
        (0.0, 30.0, (0.0, S30, -C30)),
        (0.0, -30.0, (0.0, -S30, -C30)),
        (90.0, 30.0, (C30, S30, 0.0)),  # pitch must act on every heading
        (90.0, -30.0, (C30, -S30, 0.0)),
    ],
)
def test_pitch_tilts_forward(heading: float, pitch: float, expected: tuple) -> None:
    np.testing.assert_allclose(_forward(heading, pitch), expected, atol=1e-12)


@pytest.mark.parametrize("heading", [0.0, 37.0, 90.0, 200.0, 315.0])
def test_image_down_is_world_down_at_zero_pitch(heading: float) -> None:
    down = build_rotation_matrix(heading, 0.0)[:, 1]
    np.testing.assert_allclose(down, (0.0, -1.0, 0.0), atol=1e-12)


@pytest.mark.parametrize("heading", [0.0, 37.0, 90.0, 200.0, 315.0])
def test_image_right_is_clockwise_of_forward(heading: float) -> None:
    """Right = forward rotated 90° clockwise in plan view, i.e. heading + 90."""
    right = build_rotation_matrix(heading, 0.0)[:, 0]
    np.testing.assert_allclose(right, _forward(heading + 90.0, 0.0), atol=1e-12)


@pytest.mark.parametrize("heading", np.arange(0.0, 360.0, 45.0))
@pytest.mark.parametrize("pitch", [-60.0, -10.0, 0.0, 25.0, 89.0])
def test_rotation_is_proper(heading: float, pitch: float) -> None:
    R = build_rotation_matrix(heading, pitch)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert abs(np.linalg.det(R) - 1.0) < 1e-12


def test_turning_right_moves_content_left(K640: np.ndarray) -> None:
    """The centre of a heading-0 view appears left of centre after turning right 30°."""
    R = rotation_matrix_between_views(0.0, 0.0, 30.0, 0.0)
    p = K640 @ (R @ np.array([0.0, 0.0, 1.0]))
    u = p[0] / p[2]
    expected = 320.0 - 320.0 * math.tan(math.radians(30.0))
    assert abs(u - expected) < 1e-9


def test_tilting_up_moves_content_down(K640: np.ndarray) -> None:
    R = rotation_matrix_between_views(0.0, 0.0, 0.0, 20.0)
    p = K640 @ (R @ np.array([0.0, 0.0, 1.0]))
    v = p[1] / p[2]
    assert v > 320.0
    assert abs(v - (320.0 + 320.0 * math.tan(math.radians(20.0)))) < 1e-9


def test_pixel_above_centre_points_up(K640: np.ndarray) -> None:
    ray_cam = np.linalg.inv(K640) @ np.array([320.0, 100.0, 1.0])
    ray_world = build_rotation_matrix(123.0, 0.0) @ ray_cam
    assert ray_world[1] > 0


@pytest.mark.parametrize("pitch", [-90.1, 90.5])
def test_pitch_out_of_range_raises(pitch: float) -> None:
    with pytest.raises(ValueError):
        build_rotation_matrix(0.0, pitch)


@pytest.mark.parametrize(("w", "h", "fov"), [(640, 640, 0.0), (640, 640, 121.0), (0, 640, 90.0)])
def test_camera_matrix_invalid_raises(w: int, h: int, fov: float) -> None:
    with pytest.raises(ValueError):
        build_camera_matrix(w, h, fov)


# ─── Equirectangular mapping ──────────────────────────────────────────


@pytest.mark.parametrize("heading", [0.0, 90.0, 200.0, 315.0])
def test_centre_maps_to_heading_longitude(heading: float) -> None:
    eq_w, eq_h = 4096, 2048
    pts = np.array([[320.0, 320.0]], dtype=np.float32)
    u_eq, v_eq = perspective_to_equirect_coords(pts, heading, 0.0, 90.0, (640, 640), (eq_w, eq_h))[
        0
    ]
    lon_deg = (heading + 180.0) % 360.0 - 180.0  # lon = heading, wrapped to [-180, 180)
    assert abs(u_eq - (lon_deg / 360.0 + 0.5) * eq_w) < 1e-2
    assert abs(v_eq - eq_h / 2) < 1e-2


def _stripe_panorama(eq_w: int, eq_h: int, lon_deg: float) -> np.ndarray:
    pano = np.zeros((eq_h, eq_w, 3), dtype=np.uint8)
    u = int(round(((lon_deg + 180.0) % 360.0 - 180.0) / 360.0 * eq_w + eq_w / 2)) % eq_w
    pano[:, max(u - 4, 0) : u + 5] = 255
    return pano


@pytest.mark.parametrize("heading", [0.0, 90.0, 200.0])
def test_crop_centre_sees_heading_stripe(heading: float) -> None:
    pano = _stripe_panorama(1024, 512, heading)
    crop = equirect_to_perspective(pano, heading, 0.0, 90.0, (128, 96))
    assert crop[48, 64].min() == 255  # centre column on the stripe
    assert crop[48, 0].max() == 0  # edges are 45° away from it
    assert crop[48, 127].max() == 0


def test_crop_is_upright() -> None:
    pano = np.zeros((512, 1024, 3), dtype=np.uint8)
    pano[:256] = 255  # northern hemisphere (sky side) white
    crop = equirect_to_perspective(pano, 37.0, 0.0, 90.0, (128, 96))
    assert crop[2, 64].min() == 255  # top of the crop is above the horizon
    assert crop[93, 64].max() == 0  # bottom is below it


def test_equirect_input_validation() -> None:
    with pytest.raises(ValueError):
        equirect_to_perspective(np.zeros((10, 20), np.uint8), 0, 0, 90, (8, 8))
    with pytest.raises(ValueError):
        equirect_to_perspective(np.zeros((10, 20, 3), np.float32), 0, 0, 90, (8, 8))
    with pytest.raises(ValueError):
        perspective_to_equirect_coords(np.array([[-1.0, 0.0]]), 0, 0, 90, (8, 8), (20, 10))


# ─── lat/lng → local metres ───────────────────────────────────────────

M_PER_DEG_LAT = 6378137.0 * math.pi / 180.0


def test_north_is_negative_z() -> None:
    xyz = latlng_to_local_xyz(25.0 + 10.0 / M_PER_DEG_LAT, 121.0, 25.0, 121.0)
    np.testing.assert_allclose(xyz, (0.0, 0.0, -10.0), atol=1e-9)


def test_east_is_positive_x() -> None:
    dlng = 10.0 / (M_PER_DEG_LAT * math.cos(math.radians(25.0)))
    xyz = latlng_to_local_xyz(25.0, 121.0 + dlng, 25.0, 121.0)
    np.testing.assert_allclose(xyz, (10.0, 0.0, 0.0), atol=1e-9)


def test_antimeridian_wraps() -> None:
    a = latlng_to_local_xyz(0.0, -179.9999, 0.0, 179.9999)
    assert 0 < a[0] < 30  # ~22 m east, not ~40 000 km west


@pytest.mark.parametrize(
    "args",
    [(91.0, 0.0, 0.0, 0.0), (0.0, 181.0, 0.0, 0.0), (89.0, 0.0, 90.0, 0.0)],
)
def test_latlng_invalid_raises(args: tuple[float, float, float, float]) -> None:
    with pytest.raises(ValueError):
        latlng_to_local_xyz(*args)


# ─── Relative pose ────────────────────────────────────────────────────


def test_same_frame_gives_identity_pose() -> None:
    R, t = relative_pose(42.0, 3.0, 25.03, 121.56, 42.0, 3.0, 25.03, 121.56)
    np.testing.assert_allclose(R, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(t, np.zeros(3), atol=1e-9)


def test_reference_ahead_is_positive_z() -> None:
    """Both face North; the reference 10 m further North sits on the target's +z axis."""
    R, t = relative_pose(0.0, 0.0, 25.0 + 10.0 / M_PER_DEG_LAT, 121.0, 0.0, 0.0, 25.0, 121.0)
    np.testing.assert_allclose(R, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(t, (0.0, 0.0, 10.0), atol=1e-9)


def test_pose_maps_points_between_cameras(rng: np.random.Generator) -> None:
    """X_tgt = R·X_ref + t for world points seen by two cameras at different places."""
    lat0, lng0 = 25.0, 121.0
    ref = dict(heading=80.0, pitch=-5.0, lat=lat0 + 8.0 / M_PER_DEG_LAT, lng=lng0)
    tgt = dict(heading=95.0, pitch=2.0, lat=lat0, lng=lng0)
    R, t = relative_pose(
        ref["heading"], ref["pitch"], ref["lat"], ref["lng"],
        tgt["heading"], tgt["pitch"], tgt["lat"], tgt["lng"],
    )  # fmt: skip
    C_r = latlng_to_local_xyz(ref["lat"], ref["lng"], lat0, lng0)
    R_r = build_rotation_matrix(ref["heading"], ref["pitch"])
    R_t = build_rotation_matrix(tgt["heading"], tgt["pitch"])
    Xw = rng.uniform(-30, 30, size=(100, 3))
    X_ref = (R_r.T @ (Xw - C_r).T).T
    X_tgt = (R_t.T @ Xw.T).T
    np.testing.assert_allclose((R @ X_ref.T).T + t, X_tgt, atol=1e-9)


def test_pose_from_metadata_matches_relative_pose() -> None:
    ref = SimpleNamespace(heading=10.0, pitch=1.0, lat=25.0001, lng=121.0002)
    tgt = SimpleNamespace(heading=15.0, pitch=0.0, lat=25.0, lng=121.0)
    R1, t1 = pose_from_metadata(ref, tgt)
    R2, t2 = relative_pose(10.0, 1.0, 25.0001, 121.0002, 15.0, 0.0, 25.0, 121.0)
    np.testing.assert_allclose(R1, R2)
    np.testing.assert_allclose(t1, t2)


# ─── Ground plane and plane-induced homography ────────────────────────


def test_ground_plane_level_camera() -> None:
    n, d = ground_plane_in_camera(123.0, 0.0, 2.5)
    np.testing.assert_allclose(n, (0.0, 1.0, 0.0), atol=1e-12)  # camera +y is down
    assert d == 2.5


def test_ground_plane_invalid_height() -> None:
    with pytest.raises(ValueError):
        ground_plane_in_camera(0.0, 0.0, 0.0)


@pytest.mark.parametrize(("h_ref", "h_tgt", "pitch"), [(90.0, 90.0, -10.0), (0.0, 20.0, -5.0)])
def test_ground_homography_maps_road_points(
    rng: np.random.Generator, K640: np.ndarray, h_ref: float, h_tgt: float, pitch: float
) -> None:
    """Road points seen from two positions 8 m apart map exactly through H."""
    cam_h = 2.5
    lat0, lng0 = 25.0, 121.0
    ref_lat = lat0 - 8.0 / M_PER_DEG_LAT  # reference 8 m South of the target
    R, t = relative_pose(h_ref, pitch, ref_lat, lng0, h_tgt, pitch, lat0, lng0)
    n, d = ground_plane_in_camera(h_ref, pitch, cam_h)
    H = plane_homography(K640, K640, R, t, n, d)

    C_r = latlng_to_local_xyz(ref_lat, lng0, lat0, lng0)
    R_r = build_rotation_matrix(h_ref, pitch)
    R_t = build_rotation_matrix(h_tgt, pitch)
    errs = []
    for _ in range(300):
        Xw = np.array([rng.uniform(-30, 30), -cam_h, rng.uniform(-40, 10)]) + C_r * [1, 0, 1]
        Xr = R_r.T @ (Xw - C_r)
        Xt = R_t.T @ Xw
        if Xr[2] < 1.0 or Xt[2] < 1.0:
            continue
        pr = K640 @ Xr
        pt = K640 @ Xt
        q = H @ (pr / pr[2])
        errs.append(np.abs(q[:2] / q[2] - pt[:2] / pt[2]).max())
    assert len(errs) > 50
    assert max(errs) < 1e-6


def test_plane_homography_pure_rotation_equals_KRKinv(K640: np.ndarray) -> None:
    R = rotation_matrix_between_views(0.0, 0.0, 30.0, 5.0)
    H = plane_homography(K640, K640, R, np.zeros(3), np.array([0.0, 0.0, 1.0]), 10.0)
    expected = K640 @ R @ np.linalg.inv(K640)
    np.testing.assert_allclose(H, expected / expected[2, 2], atol=1e-9)


def test_plane_homography_validation(K640: np.ndarray) -> None:
    with pytest.raises(ValueError):
        plane_homography(K640, K640, np.eye(3), np.zeros(3), np.array([0, 0, 1.0]), 0.0)
    with pytest.raises(ValueError):
        plane_homography(K640, K640, np.eye(3), np.zeros(3), np.zeros(3), 1.0)
    with pytest.raises(ValueError):
        plane_homography(K640, K640, np.eye(2), np.zeros(3), np.array([0, 0, 1.0]), 1.0)
