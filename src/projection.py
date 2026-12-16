"""
projection.py  [Phase 1]

Geometric transforms between equirectangular panoramas and perspective crops.

Public API:
    build_camera_matrix(width, height, fov_deg)
        → K: (3,3) float64

    build_rotation_matrix(heading_deg, pitch_deg)
        → R_cam: (3,3) float64  [camera coords → world coords]

    rotation_matrix_between_views(heading1, pitch1, heading2, pitch2)
        → R: (3,3) float64  [ref camera coords → target camera coords]

    equirect_to_perspective(equirect_img, heading, pitch, fov, out_size)
        → perspective crop: (H, W, 3) uint8

    perspective_to_equirect_coords(pts_2d, heading, pitch, fov, out_size, equirect_size)
        → equirect pixel coords: (N, 2) float32

World coordinate convention (right-hand):
    +X  East
    +Y  Up
    +Z  South   (heading=0 looks toward -Z in camera space)

Equirectangular layout:
    u=0     → lon = -π  (West)
    u=W/2   → lon =  0
    v=0     → lat =  π/2 (North pole)
    v=H/2   → lat =  0   (equator)
"""

import math

import cv2
import numpy as np

# ─────────────────────────────────────────────
# Camera intrinsics
# ─────────────────────────────────────────────


def build_camera_matrix(width: int, height: int, fov_deg: float) -> np.ndarray:
    """
    Build the (3,3) intrinsic matrix K from image dimensions and horizontal FOV.

    Derivation:
        A pixel at the right edge (u = W) subtends angle fov/2 from the
        optical axis, so:
            tan(fov/2) = (W/2) / f  →  f = W / (2 · tan(fov/2))

    Args:
        width:   image width in pixels
        height:  image height in pixels
        fov_deg: horizontal field of view in degrees  (0, 120]

    Returns:
        K: (3, 3) float64
    """
    assert 0 < fov_deg <= 120, f"FOV must be in (0, 120], got {fov_deg}"
    assert width > 0 and height > 0, "Image dimensions must be positive"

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


def _Ry(theta_deg: float) -> np.ndarray:
    """Rotation about the Y-axis (heading). Right-hand convention."""
    t = math.radians(theta_deg)
    c, s = math.cos(t), math.sin(t)
    return np.array(
        [
            [c, 0, s],
            [0, 1, 0],
            [-s, 0, c],
        ],
        dtype=np.float64,
    )


def _Rx(phi_deg: float) -> np.ndarray:
    """Rotation about the X-axis (pitch). Positive = tilt up."""
    p = math.radians(phi_deg)
    c, s = math.cos(p), math.sin(p)
    return np.array(
        [
            [1, 0, 0],
            [0, c, -s],
            [0, s, c],
        ],
        dtype=np.float64,
    )


def build_rotation_matrix(heading_deg: float, pitch_deg: float) -> np.ndarray:
    """
    Rotation matrix from camera space to world space.

        R_cam = Rx(pitch) · Ry(heading)

    Heading 0° aligns the camera optical axis with -Z in world space (North).
    Heading 90° points East (+X). Consistent with Google Street View compass.

    Returns:
        R_cam: (3, 3) float64
    """
    return _Rx(pitch_deg) @ _Ry(heading_deg)


def rotation_matrix_between_views(
    heading1_deg: float,
    pitch1_deg: float,
    heading2_deg: float,
    pitch2_deg: float,
) -> np.ndarray:
    """
    Rotation matrix from camera-1 coordinates to camera-2 coordinates.

    Derivation:
        d_world = R1 · d1  and  d_world = R2 · d2
        → d2 = R2ᵀ · R1 · d1
        → R = R2ᵀ · R1

    This is the analytic ground-truth R. matching.py attempts to recover
    the same R from feature correspondences. pipeline.py can compare the
    two as a quality check: large deviation indicates poor feature matching.

    Args:
        heading1_deg, pitch1_deg: reference (source) camera orientation
        heading2_deg, pitch2_deg: target camera orientation

    Returns:
        R: (3, 3) float64  [camera-1 → camera-2]
    """
    R1 = build_rotation_matrix(heading1_deg, pitch1_deg)
    R2 = build_rotation_matrix(heading2_deg, pitch2_deg)
    return R2.T @ R1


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
    Sample a perspective crop from an equirectangular panorama.

    Fully vectorized: builds a (map_x, map_y) coordinate grid over all
    output pixels in one NumPy pass, then calls cv2.remap once.
    BORDER_WRAP handles 360° longitude wraparound seamlessly.

    Per output pixel (u, v):
        1. d     = normalize(K⁻¹ · [u, v, 1]ᵀ)       camera ray
        2. d_w   = R_cam · d                           world ray
        3. lat   = arcsin(Y),  lon = atan2(X, Z)
        4. u_eq  = (lon/2π + 0.5) · W_eq
           v_eq  = (0.5 - lat/π) · H_eq

    Args:
        equirect_img: (H_eq, W_eq, 3) BGR uint8 — full 360° panorama
        heading_deg:  camera heading (0 = North, 90 = East)
        pitch_deg:    camera tilt (positive = up)
        fov_deg:      horizontal field of view  (0, 120]
        out_size:     (width, height) of the output perspective image

    Returns:
        (height, width, 3) BGR uint8 perspective crop
    """
    assert equirect_img is not None and equirect_img.size > 0, "Empty panorama"
    assert equirect_img.ndim == 3 and equirect_img.shape[2] == 3, (
        f"Expected (H, W, 3), got {equirect_img.shape}"
    )
    assert equirect_img.dtype == np.uint8, f"Expected uint8, got {equirect_img.dtype}"
    assert 0 < fov_deg <= 120, f"FOV must be in (0, 120], got {fov_deg}"

    out_w, out_h = out_size
    eq_h, eq_w = equirect_img.shape[:2]

    # Output pixel grid: us and vs are each (out_h, out_w)
    us, vs = np.meshgrid(
        np.arange(out_w, dtype=np.float64),
        np.arange(out_h, dtype=np.float64),
    )

    # Step 1: back-project to unit rays in camera space
    K = build_camera_matrix(out_w, out_h, fov_deg)
    K_inv = np.linalg.inv(K)

    ones = np.ones_like(us.ravel())
    pts_h = np.stack([us.ravel(), vs.ravel(), ones], axis=0)  # (3, N)

    rays_cam = K_inv @ pts_h
    rays_cam /= np.linalg.norm(rays_cam, axis=0, keepdims=True)

    # Step 2: rotate to world space
    R_cam = build_rotation_matrix(heading_deg, pitch_deg)
    rays_world = R_cam @ rays_cam  # (3, N)

    X, Y, Z = rays_world[0], rays_world[1], rays_world[2]

    # Step 3: world ray → lat/lon
    lat = np.arcsin(np.clip(Y, -1.0, 1.0))  # [-π/2, π/2]
    lon = np.arctan2(X, Z)  # [-π,   π]

    # Step 4: lat/lon → equirectangular pixel coords
    map_x = ((lon / (2.0 * np.pi)) + 0.5) * eq_w
    map_y = (0.5 - lat / np.pi) * eq_h

    map_x = map_x.astype(np.float32).reshape(out_h, out_w)
    map_y = np.clip(map_y, 0.0, eq_h - 1.0).astype(np.float32).reshape(out_h, out_w)

    # Sample with bilinear interpolation; BORDER_WRAP handles lon wraparound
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
    Map 2D perspective image points to their corresponding pixel
    coordinates in an equirectangular panorama.

    Inverse of equirect_to_perspective. Used by pixel_transfer.py to
    look up source pixel positions in the reference panorama for each
    hole pixel in the target perspective crop.

    Args:
        pts_2d:        (N, 2) float32 — [u, v] in perspective image
        heading_deg:   camera heading of the perspective crop
        pitch_deg:     camera pitch of the perspective crop
        fov_deg:       horizontal FOV of the perspective crop
        out_size:      (width, height) of the perspective crop
        equirect_size: (width, height) of the equirectangular panorama

    Returns:
        eq_coords: (N, 2) float32 — [u_eq, v_eq] in panorama pixel space
    """
    assert pts_2d.ndim == 2 and pts_2d.shape[1] == 2, f"Expected (N, 2), got {pts_2d.shape}"
    assert np.all(pts_2d >= 0), "Negative pixel coordinates in pts_2d"

    out_w, out_h = out_size
    eq_w, eq_h = equirect_size

    K = build_camera_matrix(out_w, out_h, fov_deg)
    K_inv = np.linalg.inv(K)
    R_cam = build_rotation_matrix(heading_deg, pitch_deg)

    ones = np.ones((len(pts_2d), 1), dtype=np.float64)
    pts_h = np.hstack([pts_2d.astype(np.float64), ones]).T  # (3, N)

    rays_cam = K_inv @ pts_h
    rays_cam /= np.linalg.norm(rays_cam, axis=0, keepdims=True)
    rays_world = R_cam @ rays_cam

    X, Y, Z = rays_world[0], rays_world[1], rays_world[2]

    lat = np.arcsin(np.clip(Y, -1.0, 1.0))
    lon = np.arctan2(X, Z)

    u_eq = ((lon / (2.0 * np.pi)) + 0.5) * eq_w
    v_eq = np.clip((0.5 - lat / np.pi) * eq_h, 0.0, eq_h - 1.0)

    return np.stack([u_eq, v_eq], axis=1).astype(np.float32)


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
