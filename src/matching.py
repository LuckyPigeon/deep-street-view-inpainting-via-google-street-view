"""
matching.py  [Phase 2]

Feature matching via SuperPoint + LightGlue, followed by rotation matrix
estimation via Essential Matrix decomposition.

Key design decision:
  Uses cv2.findEssentialMat + cv2.recoverPose instead of cv2.findHomography.
  Street View frames share the same camera origin (pure rotation model),
  so Essential Matrix is geometrically correct; Homography introduces
  increasing distortion beyond ~30° heading delta.

Key design decision — obstacle mask filtering:
  Keypoints that fall inside the target frame's combined_mask (from
  segmentation.py) are removed before rotation estimation. Obstacle-surface
  keypoints corrupt the R estimate because the obstacle occupies different
  world positions across frames.

Consumed by:
  pixel_transfer.py — uses MatchResult.R to warp reference pixels
  pipeline.py       — quality gate on MatchResult.reprojection_error

Mathematical note — R direction convention:
  R in MatchResult is defined as  d_target = R · d_ref,
  i.e. it rotates a direction vector from the reference camera frame into
  the target camera frame.
  pixel_transfer.py therefore uses R.T (= R⁻¹) to map target hole pixels
  back to the reference frame.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------

@dataclass
class MatchResult:
    R: np.ndarray              # (3, 3) float64 — rotation matrix: ref → target
    kpts_ref: np.ndarray       # (N, 2) float32 — matched keypoints in ref image
    kpts_target: np.ndarray    # (N, 2) float32 — matched keypoints in target image
    inlier_mask: np.ndarray    # (N,)  bool     — RANSAC inliers
    num_matches: int           # number of inlier matches
    reprojection_error: float  # mean reprojection error in pixels


# ---------------------------------------------------------------------------
# Singleton FeatureMatcher
# ---------------------------------------------------------------------------

class FeatureMatcher:
    """
    Singleton wrapper around SuperPoint + LightGlue.

    Calling FeatureMatcher() always returns the same instance, so the
    neural network weights are loaded exactly once per process.

    Usage
    -----
    matcher = FeatureMatcher(max_keypoints=2048)
    feats0  = matcher.extract(image0)
    feats1  = matcher.extract(image1)
    matches = matcher.match(feats0, feats1)
    """

    _instance: Optional["FeatureMatcher"] = None

    def __new__(cls, max_keypoints: int = 2048, device: str = "auto") -> "FeatureMatcher":
        if cls._instance is not None:
            return cls._instance

        self = super().__new__(cls)
        self._init(max_keypoints, device)
        cls._instance = self
        return self

    def _init(self, max_keypoints: int, device: str) -> None:
        try:
            from lightglue import LightGlue, SuperPoint  # type: ignore
            from lightglue.utils import rbd               # type: ignore
        except ImportError as exc:
            raise ImportError(
                "LightGlue is required for matching.\n"
                "Install with: pip install git+https://github.com/cvg/LightGlue.git"
            ) from exc

        # Resolve device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        logger.info("[FeatureMatcher] Initialising on device: %s", self.device)

        self.extractor = (
            SuperPoint(max_num_keypoints=max_keypoints)
            .eval()
            .to(self.device)
        )
        self.matcher = (
            LightGlue(features="superpoint")
            .eval()
            .to(self.device)
        )
        self._rbd = rbd   # remove_batch_dim utility
        logger.info("[FeatureMatcher] SuperPoint + LightGlue ready.")

    def extract(self, image_bgr: np.ndarray) -> dict:
        """
        Extract SuperPoint features from a BGR image.

        Parameters
        ----------
        image_bgr : np.ndarray
            Shape (H, W, 3), uint8.

        Returns
        -------
        dict
            LightGlue feature dict with keys 'keypoints', 'descriptors', etc.,
            batched on self.device.
        """
        # SuperPoint expects a grayscale or RGB float32 tensor [0, 1], shape (1, C, H, W)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)           # (H, W)
        tensor = (
            torch.from_numpy(gray.astype(np.float32) / 255.0)
            .unsqueeze(0).unsqueeze(0)                                # (1, 1, H, W)
            .to(self.device)
        )
        with torch.no_grad():
            feats = self.extractor.extract(tensor)
        return feats

    def match(self, feats0: dict, feats1: dict) -> dict:
        """
        Run LightGlue matching between two extracted feature sets.

        Returns
        -------
        dict
            Keys include 'matches0', 'matching_scores0', etc.
        """
        with torch.no_grad():
            matches = self.matcher({"image0": feats0, "image1": feats1})
        return matches

    @classmethod
    def reset(cls) -> None:
        """Force re-initialisation on next instantiation (useful in tests)."""
        cls._instance = None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_matched_keypoints(
    feats_ref: dict,
    feats_target: dict,
    matches_dict: dict,
    rbd,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pull out the matched (u, v) coordinates from LightGlue output.

    Returns
    -------
    kpts_ref : (M, 2) float32
    kpts_target : (M, 2) float32
    """
    # Remove batch dimension from all tensors
    feats0   = rbd(feats_ref)
    feats1   = rbd(feats_target)
    matches  = rbd(matches_dict)

    # LightGlue stores valid matches in 'matches': (M, 2) index pairs
    match_indices = matches["matches"]                           # (M, 2) int64

    kpts0_all = feats0["keypoints"].cpu().numpy()               # (N0, 2) float
    kpts1_all = feats1["keypoints"].cpu().numpy()               # (N1, 2) float

    kpts_ref    = kpts0_all[match_indices[:, 0]].astype(np.float32)
    kpts_target = kpts1_all[match_indices[:, 1]].astype(np.float32)

    return kpts_ref, kpts_target


def _compute_reprojection_error(
    kpts_ref: np.ndarray,
    kpts_target: np.ndarray,
    R: np.ndarray,
    K: np.ndarray,
    inlier_mask: np.ndarray,
) -> float:
    """
    Compute mean symmetric reprojection error for inlier correspondences.

    For a pure-rotation model:
      p1_reproj = K · R · K⁻¹ · p0
    where p0, p1 are homogeneous pixel coordinates.

    The error is the mean Euclidean distance between the reprojected point
    and the actual observed point, averaged over both directions.

    Parameters
    ----------
    kpts_ref, kpts_target : (N, 2) float32
    R : (3, 3) float64  rotation ref → target
    K : (3, 3) float64
    inlier_mask : (N,) bool

    Returns
    -------
    float  Mean reprojection error in pixels (over inliers only).
    """
    if inlier_mask.sum() == 0:
        return float("inf")

    K_inv = np.linalg.inv(K)
    H_fwd = K @ R @ K_inv        # homography for pure rotation: ref → target
    H_bwd = K @ R.T @ K_inv      # reverse: target → ref

    pts_ref    = kpts_ref[inlier_mask]       # (M, 2)
    pts_target = kpts_target[inlier_mask]    # (M, 2)

    def reproject(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """Apply 3×3 homography to (M, 2) points → (M, 2) reprojected."""
        N = pts.shape[0]
        pts_h = np.hstack([pts, np.ones((N, 1), dtype=np.float64)])  # (M, 3)
        proj  = (H @ pts_h.T).T                                       # (M, 3)
        proj  = proj[:, :2] / proj[:, 2:3]                           # dehomogenise
        return proj

    reproj_target = reproject(H_fwd, pts_ref.astype(np.float64))
    reproj_ref    = reproject(H_bwd, pts_target.astype(np.float64))

    err_fwd = np.linalg.norm(reproj_target - pts_target.astype(np.float64), axis=1)
    err_bwd = np.linalg.norm(reproj_ref    - pts_ref.astype(np.float64),    axis=1)

    return float((err_fwd.mean() + err_bwd.mean()) / 2.0)


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def estimate_rotation(
    kpts_ref: np.ndarray,
    kpts_target: np.ndarray,
    K: np.ndarray,
    ransac_threshold: float = 1.0,
) -> MatchResult:
    """
    Estimate the rotation matrix R (ref → target) from point correspondences
    using Essential Matrix decomposition.

    Why Essential Matrix over Homography:
      Street View frames share the same physical camera origin — adjacent
      headings differ by pure rotation without translation.
      cv2.findEssentialMat + cv2.recoverPose correctly models this.
      cv2.findHomography assumes a planar scene and accumulates distortion
      for heading deltas beyond ~30°.

    Parameters
    ----------
    kpts_ref : (N, 2) float32
        Matched keypoints in the reference image (pixel coords).
    kpts_target : (N, 2) float32
        Matched keypoints in the target image (pixel coords).
    K : (3, 3) float64
        Shared camera intrinsic matrix (same for both frames — Street View
        images with identical FOV/resolution share one K).
    ransac_threshold : float
        RANSAC reprojection threshold in pixels (default 1.0).

    Returns
    -------
    MatchResult
        R is float64.  inlier_mask is a boolean array of length N.

    Raises
    ------
    ValueError
        If fewer than 5 point pairs are provided (minimum for 5-point algorithm).
    """
    if len(kpts_ref) < 5:
        raise ValueError(
            f"Need at least 5 point correspondences for Essential Matrix, "
            f"got {len(kpts_ref)}."
        )

    # cv2.findEssentialMat expects float64
    pts_ref    = kpts_ref.astype(np.float64)
    pts_target = kpts_target.astype(np.float64)

    # --- Essential Matrix via 5-point RANSAC ---
    # focal and pp are derived from K for the OpenCV API variant that accepts them.
    focal = float(K[0, 0])
    pp    = (float(K[0, 2]), float(K[1, 2]))

    E, cv_inlier_mask = cv2.findEssentialMat(
        pts_ref,
        pts_target,
        focal=focal,
        pp=pp,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=ransac_threshold,
    )

    if E is None:
        raise ValueError("cv2.findEssentialMat failed to find a solution.")

    # cv2.findEssentialMat may return multiple (stacked) E matrices;
    # keep only the first 3×3 block.
    E = E[:3, :3]

    # cv_inlier_mask is (N, 1) uint8 from OpenCV; flatten to (N,) bool
    inlier_mask = cv_inlier_mask.ravel().astype(bool)

    # --- Recover R from E ---
    # recoverPose decomposes E into R, t and selects the physically valid
    # solution (positive depth for inliers).  For pure rotation, t ≈ 0
    # but recoverPose still returns the correct R.
    _, R, _t, pose_inlier_mask = cv2.recoverPose(
        E,
        pts_ref,
        pts_target,
        focal=focal,
        pp=pp,
        mask=cv_inlier_mask.copy(),
    )

    # pose_inlier_mask refines inliers further (cheirality check)
    final_inlier_mask = pose_inlier_mask.ravel().astype(bool)

    num_inliers = int(final_inlier_mask.sum())

    reprojection_error = _compute_reprojection_error(
        kpts_ref, kpts_target, R, K, final_inlier_mask
    )

    if reprojection_error > 3.0:
        logger.warning(
            "[estimate_rotation] High reprojection error: %.2f px "
            "(threshold 3.0 px). R may be unreliable.",
            reprojection_error,
        )

    return MatchResult(
        R=R.astype(np.float64),
        kpts_ref=kpts_ref,
        kpts_target=kpts_target,
        inlier_mask=final_inlier_mask,
        num_matches=num_inliers,
        reprojection_error=reprojection_error,
    )


def match_views(
    image_ref: np.ndarray,
    image_target: np.ndarray,
    K: np.ndarray,
    min_inliers: int = 20,
    obstacle_mask: Optional[np.ndarray] = None,
) -> MatchResult:
    """
    End-to-end feature matching pipeline: extract → match → filter → R.

    Parameters
    ----------
    image_ref : np.ndarray
        Reference frame, BGR uint8, shape (H, W, 3).
    image_target : np.ndarray
        Target frame (with obstacle), BGR uint8, shape (H, W, 3).
    K : (3, 3) float64
        Camera intrinsic matrix.
    min_inliers : int
        Minimum number of RANSAC inliers required.  Raises ValueError if
        the count falls below this threshold.
    obstacle_mask : np.ndarray | None
        Optional (H, W) uint8 mask (255 = obstacle) from segmentation.py.
        Keypoints on the target frame that lie inside this mask are removed
        before passing to estimate_rotation, because obstacle pixels are not
        part of the static scene and will corrupt the R estimate.

    Returns
    -------
    MatchResult

    Raises
    ------
    ValueError
        If `num_matches` after inlier filtering < `min_inliers`.
    """
    # --- Input validation ---
    for name, img in [("image_ref", image_ref), ("image_target", image_target)]:
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(
                f"{name} must be a BGR image with shape (H, W, 3), got {img.shape}."
            )
        if img.dtype != np.uint8:
            raise ValueError(f"{name} must be uint8, got {img.dtype}.")

    # --- Feature extraction ---
    matcher = FeatureMatcher()
    feats_ref    = matcher.extract(image_ref)
    feats_target = matcher.extract(image_target)

    # --- LightGlue matching ---
    try:
        from lightglue.utils import rbd  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "LightGlue is required.\n"
            "Install with: pip install git+https://github.com/cvg/LightGlue.git"
        ) from exc

    matches_dict = matcher.match(feats_ref, feats_target)
    kpts_ref, kpts_target = _extract_matched_keypoints(
        feats_ref, feats_target, matches_dict, rbd
    )

    if len(kpts_ref) < 5:
        raise ValueError(
            f"LightGlue returned only {len(kpts_ref)} matches "
            f"(minimum 5 needed for Essential Matrix)."
        )

    # --- Obstacle mask filtering (target frame only) ---
    # Keypoints whose pixel location in the *target* frame falls inside the
    # obstacle mask are removed.  We do not filter the reference frame
    # because the obstacle may not be present there.
    if obstacle_mask is not None:
        H_t, W_t = image_target.shape[:2]
        u = np.clip(kpts_target[:, 0].astype(int), 0, W_t - 1)
        v = np.clip(kpts_target[:, 1].astype(int), 0, H_t - 1)
        on_obstacle = obstacle_mask[v, u] > 0        # True if inside mask
        keep = ~on_obstacle
        kpts_ref    = kpts_ref[keep]
        kpts_target = kpts_target[keep]
        logger.debug(
            "[match_views] Obstacle mask removed %d / %d keypoints from target.",
            int(on_obstacle.sum()),
            len(on_obstacle),
        )

    if len(kpts_ref) < 5:
        raise ValueError(
            "After obstacle mask filtering, fewer than 5 keypoints remain. "
            "Cannot estimate rotation."
        )

    # --- Rotation estimation ---
    result = estimate_rotation(kpts_ref, kpts_target, K)

    # --- Quality gate ---
    if result.num_matches < min_inliers:
        raise ValueError(
            f"Insufficient inliers: {result.num_matches} < {min_inliers}. "
            "Consider using the analytic R from projection.rotation_matrix_between_views()."
        )

    logger.debug(
        "[match_views] R estimated. Inliers: %d, reprojection error: %.3f px.",
        result.num_matches,
        result.reprojection_error,
    )

    return result
