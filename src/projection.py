"""
projection.py  [Stage 2 — conventions fixed per D10]

Camera geometry for Street View frames: intrinsics, camera orientation,
equirectangular <-> perspective mapping, local metric coordinates from
lat/lng, relative pose between two frames, and plane-induced homographies.

Public API:
    build_camera_matrix(width, height, fov_deg)
        -> K: (3, 3) float64

    build_rotation_matrix(heading_deg, pitch_deg)
        -> R_cam: (3, 3) float64  [camera coords -> world coords]

    rotation_matrix_between_views(heading1, pitch1, heading2, pitch2)
        -> R: (3, 3) float64  [camera-1 coords -> camera-2 coords]

    equirect_to_perspective(equirect_img, heading, pitch, fov, out_size)
        -> perspective crop: (H, W, 3) uint8

    perspective_to_equirect_coords(pts_2d, heading, pitch, fov, out_size, equirect_size)
        -> equirect pixel coords: (N, 2) float32

    latlng_to_local_xyz(lat, lng, lat0, lng0)
        -> (3,) float64 world position in metres, origin at (lat0, lng0)

    relative_pose(ref_heading, ref_pitch, ref_lat, ref_lng,
                  tgt_heading, tgt_pitch, tgt_lat, tgt_lng)
        -> (R, t): X_tgt = R · X_ref + t   [camera coords, metres]

    pose_from_metadata(ref, target)
        -> (R, t)  same as relative_pose, from objects with
           .heading / .pitch / .lat / .lng (e.g. StreetViewFrame)

    ground_plane_in_camera(heading_deg, pitch_deg, camera_height_m)
        -> (n, d): ground plane n·X = d in that camera's coords

    plane_homography(K_ref, K_tgt, R, t, n, d)
        -> H: (3, 3) float64  [ref pixels -> target pixels for points on the plane]

Conventions (MILESTONE §2–§3, §6, §8.2, §10.3):
    World (right-handed):  +X East, +Y Up, +Z South  (North = -Z)
    Camera (OpenCV):       +x right, +y down, +z forward
    heading: 0 = North, 90 = East (clockwise); pitch: positive = up
    R_cam = [r | d | f]  (columns = camera x, y, z axes in world coords)
        f = ( sin h·cos p,  sin p,  -cos h·cos p )
        r = ( cos h,        0,       sin h       )
        d = f × r

Equirectangular layout used by this module:
    lon = atan2(X, -Z)  (0 = North, +π/2 = East)  →  u_eq = (lon/2π + 0.5)·W
    lat = arcsin(Y)                               →  v_eq = (0.5 - lat/π)·H
    So u = W/2 is North and u = 0 / W is South. Google's own panorama tiles
    are centred on the capture direction instead; see future_work F4.
"""

from __future__ import annotations

import math
from typing import Protocol

import cv2
import numpy as np

EARTH_RADIUS_M = 6378137.0  # WGS-84 equatorial radius

# ─────────────────────────────────────────────
# Input validation helpers
# ─────────────────────────────────────────────


def _check_fov(fov_deg: float) -> None:
    if not (0 < fov_deg <= 120):
        raise ValueError(f"fov_deg must be in (0, 120], got {fov_deg}")


def _check_size(width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise ValueError(f"image size must be positive, got width={width}, height={height}")


def _check_latlng(lat: float, lng: float) -> None:
    if not (-90.0 <= lat <= 90.0):
        raise ValueError(f"lat must be in [-90, 90], got {lat}")
    if not (-180.0 <= lng <= 180.0):
        raise ValueError(f"lng must be in [-180, 180], got {lng}")


# ─────────────────────────────────────────────
# Camera intrinsics
# ─────────────────────────────────────────────


def build_camera_matrix(width: int, height: int, fov_deg: float) -> np.ndarray:
    """
    Build the intrinsic matrix K from image size and horizontal FOV.

    A pixel at the right edge (u = W) subtends fov/2 from the optical axis:
        tan(fov/2) = (W/2) / f   ->   f = W / (2 · tan(fov/2))

    Parameters
    ----------
    width, height : int
        Image size in pixels, both > 0.
    fov_deg : float
        Horizontal field of view in degrees, (0, 120].

    Returns
    -------
    K : (3, 3) float64

    Raises
    ------
    ValueError
        If the size or FOV is out of range.
    """
    _check_fov(fov_deg)
    _check_size(width, height)

    f = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    cx = width / 2.0
    cy = height / 2.0

    return np.array(
        [
            [f, 0, cx],
            [0, f, cy],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )


# ─────────────────────────────────────────────
# Rotation matrices
# ─────────────────────────────────────────────


def build_rotation_matrix(heading_deg: float, pitch_deg: float) -> np.ndarray:
    """
    Rotation from camera coordinates to world coordinates (D10).

    Built directly from the camera axes expressed in world coordinates:
        f (forward, camera +z) = ( sin h·cos p,  sin p,  -cos h·cos p )
        r (right,   camera +x) = ( cos h,        0,       sin h       )
        d (down,    camera +y) = f × r      (so that r × d = f, right-handed)
        R_cam = [r | d | f]

    Checks: h=0,p=0 → f = (0,0,-1) North, d = (0,-1,0) world down;
            h=90 → f = (1,0,0) East;  p>0 → f has Y>0 (looking up).

    Parameters
    ----------
    heading_deg : float
        Compass heading, 0 = North, 90 = East. Any real value (wraps).
    pitch_deg : float
        Pitch, positive = up, in [-90, 90].

    Returns
    -------
    R_cam : (3, 3) float64, det = +1

    Raises
    ------
    ValueError
        If pitch is outside [-90, 90].
    """
    if not (-90.0 <= pitch_deg <= 90.0):
        raise ValueError(f"pitch_deg must be in [-90, 90], got {pitch_deg}")

    h = math.radians(heading_deg)
    p = math.radians(pitch_deg)

    f = np.array([math.sin(h) * math.cos(p), math.sin(p), -math.cos(h) * math.cos(p)])
    r = np.array([math.cos(h), 0.0, math.sin(h)])
    d = np.cross(f, r)

    return np.stack([r, d, f], axis=1).astype(np.float64)


def rotation_matrix_between_views(
    heading1_deg: float,
    pitch1_deg: float,
    heading2_deg: float,
    pitch2_deg: float,
) -> np.ndarray:
    """
    Rotation from camera-1 coordinates to camera-2 coordinates.

        d_world = R1 · d1 = R2 · d2   ->   d2 = R2ᵀ · R1 · d1   ->   R = R2ᵀ · R1

    Street View Static API imagery is north-aligned, so this analytic R is
    valid between frames taken at different positions too.

    Parameters
    ----------
    heading1_deg, pitch1_deg : float
        Camera-1 (reference) orientation.
    heading2_deg, pitch2_deg : float
        Camera-2 (target) orientation.

    Returns
    -------
    R : (3, 3) float64
    """
    R1 = build_rotation_matrix(heading1_deg, pitch1_deg)
    R2 = build_rotation_matrix(heading2_deg, pitch2_deg)
    return R2.T @ R1


# ─────────────────────────────────────────────
# Rays ↔ equirectangular coordinates
# ─────────────────────────────────────────────


def _world_rays_to_equirect(
    rays_world: np.ndarray, eq_w: int, eq_h: int
) -> tuple[np.ndarray, np.ndarray]:
    """(3, N) unit world rays -> (u_eq, v_eq) float64 arrays; lon = atan2(X, -Z)."""
    X, Y, Z = rays_world[0], rays_world[1], rays_world[2]
    lat = np.arcsin(np.clip(Y, -1.0, 1.0))  # [-π/2, π/2]
    lon = np.arctan2(X, -Z)  # [-π, π], 0 = North
    u_eq = (lon / (2.0 * np.pi) + 0.5) * eq_w
    v_eq = (0.5 - lat / np.pi) * eq_h
    return u_eq, v_eq


def _pixels_to_world_rays(
    pts_h: np.ndarray, K: np.ndarray, heading_deg: float, pitch_deg: float
) -> np.ndarray:
    """(3, N) homogeneous pixels -> (3, N) unit rays in world coordinates."""
    rays_cam = np.linalg.inv(K) @ pts_h
    rays_cam /= np.linalg.norm(rays_cam, axis=0, keepdims=True)
    return build_rotation_matrix(heading_deg, pitch_deg) @ rays_cam


# ─────────────────────────────────────────────
# Equirectangular → Perspective
# ─────────────────────────────────────────────


def equirect_to_perspective(
    equirect_img: np.ndarray,
    heading_deg: float,
    pitch_deg: float,
    fov_deg: float,
    out_size: tuple[int, int],
) -> np.ndarray:
    """
    Sample a perspective crop from an equirectangular panorama (backward mapping).

    Per output pixel (u, v):
        1. d    = normalize(K⁻¹ · [u, v, 1]ᵀ)        camera ray
        2. d_w  = R_cam · d                          world ray
        3. lat  = arcsin(Y),  lon = atan2(X, -Z)
        4. u_eq = (lon/2π + 0.5)·W_eq,  v_eq = (0.5 - lat/π)·H_eq
    then one cv2.remap call; BORDER_WRAP handles the longitude seam.

    Parameters
    ----------
    equirect_img : (H_eq, W_eq, 3) uint8
        Full 360° panorama in this module's layout (u = W/2 is North).
    heading_deg, pitch_deg, fov_deg : float
        Crop orientation and horizontal FOV.
    out_size : (width, height)
        Output size in pixels.

    Returns
    -------
    (height, width, 3) uint8

    Raises
    ------
    ValueError
        On empty / wrongly shaped / non-uint8 input or out-of-range parameters.
    """
    if equirect_img is None or equirect_img.size == 0:
        raise ValueError("equirect_img is empty")
    if equirect_img.ndim != 3 or equirect_img.shape[2] != 3:
        raise ValueError(f"equirect_img must be (H, W, 3), got shape {equirect_img.shape}")
    if equirect_img.dtype != np.uint8:
        raise ValueError(f"equirect_img must be uint8, got dtype {equirect_img.dtype}")
    _check_fov(fov_deg)
    out_w, out_h = out_size
    _check_size(out_w, out_h)

    eq_h, eq_w = equirect_img.shape[:2]

    us, vs = np.meshgrid(
        np.arange(out_w, dtype=np.float64),
        np.arange(out_h, dtype=np.float64),
    )
    pts_h = np.stack([us.ravel(), vs.ravel(), np.ones(us.size)], axis=0)  # (3, N)

    K = build_camera_matrix(out_w, out_h, fov_deg)
    rays_world = _pixels_to_world_rays(pts_h, K, heading_deg, pitch_deg)
    u_eq, v_eq = _world_rays_to_equirect(rays_world, eq_w, eq_h)

    map_x = u_eq.astype(np.float32).reshape(out_h, out_w)
    map_y = np.clip(v_eq, 0.0, eq_h - 1.0).astype(np.float32).reshape(out_h, out_w)

    return cv2.remap(
        equirect_img,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )


# ─────────────────────────────────────────────
# Perspective coords → Equirectangular coords
# ─────────────────────────────────────────────


def perspective_to_equirect_coords(
    pts_2d: np.ndarray,
    heading_deg: float,
    pitch_deg: float,
    fov_deg: float,
    out_size: tuple[int, int],
    equirect_size: tuple[int, int],
) -> np.ndarray:
    """
    Map perspective image points to equirectangular pixel coordinates.

    Same mapping as equirect_to_perspective, for a sparse set of points.

    Parameters
    ----------
    pts_2d : (N, 2) float
        [u, v] in the perspective image; must be >= 0.
    heading_deg, pitch_deg, fov_deg : float
        Orientation and FOV of the perspective crop.
    out_size : (width, height)
        Size of the perspective crop.
    equirect_size : (width, height)
        Size of the panorama.

    Returns
    -------
    eq_coords : (N, 2) float32
        [u_eq, v_eq]; v_eq is clipped to [0, H_eq - 1]; u_eq is not wrapped.

    Raises
    ------
    ValueError
        If pts_2d is not (N, 2) or has negative coordinates.
    """
    if pts_2d.ndim != 2 or pts_2d.shape[1] != 2:
        raise ValueError(f"pts_2d must be (N, 2), got shape {pts_2d.shape}")
    if np.any(pts_2d < 0):
        raise ValueError("pts_2d contains negative pixel coordinates")

    out_w, out_h = out_size
    eq_w, eq_h = equirect_size
    _check_size(out_w, out_h)
    _check_size(eq_w, eq_h)

    K = build_camera_matrix(out_w, out_h, fov_deg)
    pts_h = np.hstack([pts_2d.astype(np.float64), np.ones((len(pts_2d), 1))]).T
    rays_world = _pixels_to_world_rays(pts_h, K, heading_deg, pitch_deg)
    u_eq, v_eq = _world_rays_to_equirect(rays_world, eq_w, eq_h)

    v_eq = np.clip(v_eq, 0.0, eq_h - 1.0)
    return np.stack([u_eq, v_eq], axis=1).astype(np.float32)


# ─────────────────────────────────────────────
# Positions and relative pose (MILESTONE §8.2–§8.3, D20)
# ─────────────────────────────────────────────


def latlng_to_local_xyz(lat: float, lng: float, lat0: float, lng0: float) -> np.ndarray:
    """
    Position of (lat, lng) in world metres, with (lat0, lng0) as origin.

    Local flat-earth (ENU) approximation, valid for tens of metres:
        ΔE = R_e · cos(lat0) · Δlng      (radians)
        ΔN = R_e · Δlat
        world = ( ΔE, 0, -ΔN )           (+Z is South, so North is negative)
    Height difference is assumed 0 (metadata has no altitude; future_work F9).
    Δlng is wrapped to [-180, 180) so the antimeridian is handled.

    Parameters
    ----------
    lat, lng : float
        Point, degrees.
    lat0, lng0 : float
        Origin, degrees; |lat0| must not be at a pole.

    Returns
    -------
    (3,) float64

    Raises
    ------
    ValueError
        On out-of-range coordinates or an origin at a pole.
    """
    _check_latlng(lat, lng)
    _check_latlng(lat0, lng0)
    cos_lat0 = math.cos(math.radians(lat0))
    if abs(cos_lat0) < 1e-6:
        raise ValueError(f"origin latitude {lat0} is at a pole")

    dlat = math.radians(lat - lat0)
    dlng_deg = (lng - lng0 + 180.0) % 360.0 - 180.0
    dlng = math.radians(dlng_deg)

    east = EARTH_RADIUS_M * cos_lat0 * dlng
    north = EARTH_RADIUS_M * dlat
    return np.array([east, 0.0, -north], dtype=np.float64)


def relative_pose(
    ref_heading: float,
    ref_pitch: float,
    ref_lat: float,
    ref_lng: float,
    tgt_heading: float,
    tgt_pitch: float,
    tgt_lat: float,
    tgt_lng: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Relative pose of the reference camera with respect to the target camera.

    With the target at the world origin (C_t = 0) and C_r from lat/lng:
        R = R_tᵀ · R_r
        t = R_tᵀ · (C_r - C_t)
    so that a point satisfies  X_tgt = R · X_ref + t  (camera coordinates, metres).
    Same convention as cv2.recoverPose(E, pts_ref, pts_tgt) and MatchResult.R.

    Parameters
    ----------
    ref_heading, ref_pitch, ref_lat, ref_lng : float
        Reference frame orientation (degrees) and snapped position (degrees).
    tgt_heading, tgt_pitch, tgt_lat, tgt_lng : float
        Target frame orientation and position.

    Returns
    -------
    R : (3, 3) float64
    t : (3,) float64, metres

    Raises
    ------
    ValueError
        On out-of-range angles or coordinates.
    """
    R_r = build_rotation_matrix(ref_heading, ref_pitch)
    R_t = build_rotation_matrix(tgt_heading, tgt_pitch)
    C_r = latlng_to_local_xyz(ref_lat, ref_lng, tgt_lat, tgt_lng)
    R = R_t.T @ R_r
    t = R_t.T @ C_r
    return R, t


class _HasPose(Protocol):
    heading: float
    pitch: float
    lat: float
    lng: float


def pose_from_metadata(ref: _HasPose, target: _HasPose) -> tuple[np.ndarray, np.ndarray]:
    """
    relative_pose() from two frame-like objects (e.g. data_loader.StreetViewFrame).

    Uses .heading / .pitch (request values) and .lat / .lng (metadata snapped
    position). No feature matching (D20).

    Returns
    -------
    R : (3, 3) float64
    t : (3,) float64, metres;  X_tgt = R · X_ref + t
    """
    return relative_pose(
        ref.heading, ref.pitch, ref.lat, ref.lng,
        target.heading, target.pitch, target.lat, target.lng,
    )  # fmt: skip


# ─────────────────────────────────────────────
# Plane-induced homography (MILESTONE §10.3)
# ─────────────────────────────────────────────


def ground_plane_in_camera(
    heading_deg: float, pitch_deg: float, camera_height_m: float
) -> tuple[np.ndarray, float]:
    """
    The road surface as a plane n·X = d in a camera's coordinates.

    In world coordinates (camera at the origin) the road is Y = -h, i.e.
    (0, 1, 0)·X_w = -h. With X_w = R_cam · X_c:
        (R_camᵀ · (0,1,0))·X_c = -h   ->   n = -R_camᵀ·(0,1,0),  d = h

    Parameters
    ----------
    heading_deg, pitch_deg : float
        Camera orientation.
    camera_height_m : float
        Camera height above the road, > 0 (provisional 2.5 m, MILESTONE §10.3).

    Returns
    -------
    n : (3,) float64 unit normal
    d : float, metres

    Raises
    ------
    ValueError
        If camera_height_m <= 0.
    """
    if camera_height_m <= 0:
        raise ValueError(f"camera_height_m must be > 0, got {camera_height_m}")
    R_cam = build_rotation_matrix(heading_deg, pitch_deg)
    n = -(R_cam.T @ np.array([0.0, 1.0, 0.0]))
    return n, float(camera_height_m)


def plane_homography(
    K_ref: np.ndarray,
    K_tgt: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    n: np.ndarray,
    d: float,
) -> np.ndarray:
    """
    Homography mapping reference pixels to target pixels for points on a plane.

    Plane in reference camera coordinates: n·X_ref = d (n unit, d > 0).
    With X_tgt = R·X_ref + t:
        X_tgt = (R + t·nᵀ/d) · X_ref   ->   H = K_tgt · (R + t·nᵀ/d) · K_ref⁻¹

    Parameters
    ----------
    K_ref, K_tgt : (3, 3) float
        Intrinsics.
    R : (3, 3) float
        Rotation, reference -> target camera.
    t : (3,) float
        Translation, metres (X_tgt = R·X_ref + t).
    n : (3,) float
        Plane normal in reference camera coordinates (normalised internally).
    d : float
        Distance from the reference camera centre to the plane, > 0.

    Returns
    -------
    H : (3, 3) float64, normalised so H[2, 2] = 1 when possible.

    Raises
    ------
    ValueError
        On wrong shapes, d <= 0 or a zero normal.
    """
    for name, M in (("K_ref", K_ref), ("K_tgt", K_tgt), ("R", R)):
        if np.shape(M) != (3, 3):
            raise ValueError(f"{name} must be (3, 3), got shape {np.shape(M)}")
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    n = np.asarray(n, dtype=np.float64).reshape(-1)
    if t.shape != (3,) or n.shape != (3,):
        raise ValueError(f"t and n must be (3,), got {t.shape} and {n.shape}")
    if d <= 0:
        raise ValueError(f"d must be > 0, got {d}")
    norm = np.linalg.norm(n)
    if norm < 1e-12:
        raise ValueError("n must be non-zero")
    n = n / norm

    H = np.asarray(K_tgt, np.float64) @ (np.asarray(R, np.float64) + np.outer(t, n) / d)
    H = H @ np.linalg.inv(np.asarray(K_ref, np.float64))
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


# ─────────────────────────────────────────────
# Sanity checks
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Sanity checks for projection.py ===\n")

    eq_w, eq_h = 4096, 2048
    out_w, out_h = 640, 640
    heading, pitch, fov = 90.0, 0.0, 90.0

    # Check 1: centre pixel round-trip
    # For heading=90 (East), the optical axis points to lon=π/2.
    # Expected equirect u = (0.25 + 0.5) * 4096 = 3072, v = 1024
    cx, cy = out_w / 2.0, out_h / 2.0
    pts = np.array([[cx, cy]], dtype=np.float32)
    eq_coords = perspective_to_equirect_coords(
        pts,
        heading,
        pitch,
        fov,
        out_size=(out_w, out_h),
        equirect_size=(eq_w, eq_h),
    )
    u_err = abs(eq_coords[0, 0] - 3072.0)
    v_err = abs(eq_coords[0, 1] - 1024.0)
    status = "PASS" if u_err < 1.0 and v_err < 1.0 else "FAIL"
    print(f"[{status}] Centre pixel round-trip  u_err={u_err:.4f}px  v_err={v_err:.4f}px")

    # Check 2: R orthogonality and determinant
    R = rotation_matrix_between_views(0.0, 0.0, 30.0, 0.0)
    orth_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
    det_err = abs(float(np.linalg.det(R)) - 1.0)
    status = "PASS" if orth_err < 1e-10 and det_err < 1e-10 else "FAIL"
    print(f"[{status}] Rotation matrix validity  orth_err={orth_err:.2e}  det_err={det_err:.2e}")

    # Check 3: same heading/pitch → identity
    R_id = rotation_matrix_between_views(45.0, 5.0, 45.0, 5.0)
    id_err = float(np.max(np.abs(R_id - np.eye(3))))
    status = "PASS" if id_err < 1e-10 else "FAIL"
    print(f"[{status}] Identity (same view)       err={id_err:.2e}")

    # Check 4: inverse consistency — R(1→2) and R(2→1) should be transposes
    R_12 = rotation_matrix_between_views(0.0, 0.0, 45.0, 10.0)
    R_21 = rotation_matrix_between_views(45.0, 10.0, 0.0, 0.0)
    inv_err = float(np.max(np.abs(R_12 - R_21.T)))
    status = "PASS" if inv_err < 1e-10 else "FAIL"
    print(f"[{status}] Inverse consistency        err={inv_err:.2e}")

    print("\nDone.")
