"""
data_loader.py

Fetches Street View frames from the Google Street View Static API,
manages disk caching, and exposes StreetViewFrame / MultiViewScene
as the standard data containers used throughout the pipeline.

Do not enable DEBUG logging for urllib3: request URLs contain the API key.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import requests
from dotenv import load_dotenv

from .projection import build_camera_matrix

load_dotenv()
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Data containers (used by all downstream modules)
# ─────────────────────────────────────────────


@dataclass
class StreetViewFrame:
    """
    Single Street View frame with image data and camera parameters.
    All downstream modules (projection, matching, segmentation) consume this.
    """

    image: np.ndarray  # (H, W, 3) BGR uint8
    K: np.ndarray  # (3, 3) camera intrinsic matrix
    heading: float  # compass heading, degrees (0–360)
    pitch: float  # camera pitch, degrees
    fov: float  # horizontal field of view, degrees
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
# Validation and disk cache
# ─────────────────────────────────────────────


def build_intrinsic_matrix(width: int, height: int, fov_deg: float) -> np.ndarray:
    """Build intrinsics using the shared projection implementation.

    Parameters
    ----------
    width, height : int
        Image dimensions in pixels, each in [1, 640].
    fov_deg : float
        Horizontal field of view in degrees, in (0, 120].

    Returns
    -------
    (3, 3) float64 ndarray
        Camera intrinsic matrix.

    Raises
    ------
    ValueError
        If the view parameters are invalid.
    """
    _validate_view_params(0, 0, 0, 0, fov_deg, (width, height))
    return build_camera_matrix(width, height, fov_deg)


def _finite(value: float, name: str) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _validate_view_params(
    lat: float, lng: float, heading: float, pitch: float, fov: float, size: tuple[int, int]
) -> tuple[float, float, float, float, float, tuple[int, int]]:
    lat, lng = _finite(lat, "lat"), _finite(lng, "lng")
    heading, pitch, fov = (
        _finite(heading, "heading"),
        _finite(pitch, "pitch"),
        _finite(fov, "fov"),
    )
    if not -90 <= lat <= 90 or not -180 <= lng <= 180:
        raise ValueError("lat must be in [-90, 90] and lng in [-180, 180]")
    if not -90 <= pitch <= 90 or not 0 < fov <= 120:
        raise ValueError("pitch must be in [-90, 90] and fov in (0, 120]")
    if (
        not isinstance(size, (tuple, list))
        or len(size) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 640 for v in size)
    ):
        raise ValueError("size must contain two integers in [1, 640]")
    return lat, lng, heading % 360.0, pitch, fov, (size[0], size[1])


def _decode_image(image_bytes: bytes) -> np.ndarray | None:
    if not image_bytes:
        return None
    try:
        return cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None


class FrameCache:
    """Store original image bytes and JSON metadata under parameter-based keys."""

    def __init__(self, cache_dir: str | Path = ".streetview_cache") -> None:
        """Create a cache directory if necessary.

        Parameters
        ----------
        cache_dir : str or Path
            Directory for image and JSON pairs.

        Raises
        ------
        OSError
            If the directory cannot be created.
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_key(
        lat: float, lng: float, heading: float, pitch: float, fov: float, size: tuple[int, int]
    ) -> str:
        """Return the MD5 key of the normalized request.

        Parameters
        ----------
        lat, lng : float
            Requested coordinates in degrees.
        heading, pitch, fov : float
            Requested view angles in degrees.
        size : tuple[int, int]
            Requested (width, height), each in [1, 640].

        Returns
        -------
        str
            Lowercase MD5 hex digest; panorama identity is excluded.

        Raises
        ------
        ValueError
            If any request parameter is invalid.
        """
        lat, lng, heading, pitch, fov, (w, h) = _validate_view_params(
            lat, lng, heading, pitch, fov, size
        )
        value = f"{lat:.7f},{lng:.7f},{heading:.2f},{pitch:.2f},{fov:.2f},{w}x{h}"
        return hashlib.md5(value.encode("utf-8")).hexdigest()

    def _paths(self, key: str) -> tuple[Path, Path]:
        if len(key) != 32 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("cache key must be a lowercase MD5 hex digest")
        return self.cache_dir / f"{key}.jpg", self.cache_dir / f"{key}.json"

    def get(self, key: str) -> tuple[np.ndarray, dict] | None:
        """Read a complete cache entry, treating unreadable entries as misses.

        Parameters
        ----------
        key : str
            MD5 hex digest returned by make_key.

        Returns
        -------
        tuple[(H, W, 3) uint8 ndarray, dict] or None
            BGR image and metadata, or None for missing/corrupt entries.

        Raises
        ------
        ValueError
            If key is not a lowercase MD5 hex digest.
        """
        image_path, meta_path = self._paths(key)
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            image = _decode_image(image_path.read_bytes())
            if not isinstance(meta, dict) or image is None:
                raise ValueError("Invalid cache entry")
        except (OSError, ValueError, UnicodeError):
            logger.warning("Street View cache entry missing or unreadable")
            return None
        return image, meta

    def put(self, key: str, image_bytes: bytes, meta: dict) -> None:
        """Replace an entry using temporary files and atomic per-file renames.

        Parameters
        ----------
        key : str
            MD5 hex digest returned by make_key.
        image_bytes : bytes
            Original API image payload, without re-encoding.
        meta : dict
            Panorama identity, snapped coordinates, request and UTC fetched_at.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If key or JSON metadata is invalid.
        OSError
            If the cache cannot be written.
        """
        image_path, meta_path = self._paths(key)
        payload = json.dumps(meta, ensure_ascii=False, allow_nan=False).encode("utf-8")
        pending: list[Path] = []
        try:
            for content in (image_bytes, payload):
                with tempfile.NamedTemporaryFile(
                    dir=self.cache_dir, suffix=".tmp", delete=False
                ) as f:
                    pending.append(Path(f.name))
                    f.write(content)
            for source, destination in zip(pending, (image_path, meta_path), strict=True):
                os.replace(source, destination)
        finally:
            for path in pending:
                path.unlink(missing_ok=True)


class StreetViewClient:
    """Fetch metadata before paid images, with caching and sanitized failures."""

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: str | Path = ".streetview_cache",
        size: tuple[int, int] = (640, 640),
        fov: float = 90.0,
        pitch: float = 0.0,
        timeout: float = 10.0,
        max_retries: int = 2,
        source: str = "outdoor",
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Initialize request defaults and cache without making HTTP requests.

        Parameters
        ----------
        api_key : str or None
            Explicit key, or GOOGLE_MAPS_API_KEY from the environment.
        cache_dir : str or Path
            Directory for disk cache entries.
        size : tuple[int, int]
            Default (width, height), each in [1, 640].
        fov, pitch : float
            Default view angles in degrees.
        timeout : float
            Positive HTTP timeout in seconds.
        max_retries : int
            Nonnegative retries after the initial request.
        source : str
            Metadata source filter, default outdoor.
        sleep : callable
            Injected delay function; retries wait 1, 2, 4, ... seconds.

        Raises
        ------
        RuntimeError
            If no API key is available.
        ValueError
            If defaults, timeout or retry count are invalid.
        OSError
            If the cache directory cannot be created.
        """
        self._api_key = api_key if api_key is not None else os.getenv("GOOGLE_MAPS_API_KEY")
        if not self._api_key:
            raise RuntimeError("GOOGLE_MAPS_API_KEY is not set")
        _, _, _, self.pitch, self.fov, self.size = _validate_view_params(0, 0, 0, pitch, fov, size)
        self.timeout = _finite(timeout, "timeout")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        self.max_retries, self.source, self._sleep = max_retries, source, sleep
        self.cache = FrameCache(cache_dir)

    def _get(self, url: str, params: dict, endpoint_name: str) -> requests.Response:
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                retryable = isinstance(exc, (requests.Timeout, requests.ConnectionError))
                if not retryable or attempt == self.max_retries:
                    raise RuntimeError(
                        f"Street View {endpoint_name} request failed: {type(exc).__name__}"
                    ) from None
                logger.warning("Street View %s request retry %d", endpoint_name, attempt + 1)
                self._sleep(2**attempt)
                continue
            code = response.status_code
            if 200 <= code < 300:
                return response
            if 500 <= code < 600 and attempt < self.max_retries:
                logger.warning("Street View %s HTTP %d retry %d", endpoint_name, code, attempt + 1)
                self._sleep(2**attempt)
                continue
            raise RuntimeError(f"Street View {endpoint_name} request failed: HTTP {code}") from None
        raise AssertionError("Unreachable retry state")

    def fetch_metadata(self, lat: float, lng: float, radius: float = 50) -> dict:
        """Fetch free metadata for a requested location.

        Parameters
        ----------
        lat, lng : float
            Requested coordinates in degrees.
        radius : float
            Positive search radius in metres.

        Returns
        -------
        dict
            Metadata with status OK.

        Raises
        ------
        ValueError
            If coordinates or radius are invalid.
        LookupError
            If no panorama exists at the requested location.
        RuntimeError
            If HTTP, JSON or API status indicates failure.
        """
        lat, lng, *_ = _validate_view_params(lat, lng, 0, self.pitch, self.fov, self.size)
        radius = _finite(radius, "radius")
        if radius <= 0:
            raise ValueError("radius must be positive")
        response = self._get(
            "https://maps.googleapis.com/maps/api/streetview/metadata",
            {
                "location": f"{lat},{lng}",
                "radius": radius,
                "source": self.source,
                "key": self._api_key,
            },
            "metadata",
        )
        try:
            meta = response.json()
        except ValueError:
            raise RuntimeError("Street View metadata returned invalid JSON") from None
        status = meta.get("status") if isinstance(meta, dict) else None
        if status == "OK":
            return meta
        if status in ("ZERO_RESULTS", "NOT_FOUND"):
            raise LookupError(f"Street View metadata status: {status}") from None
        # Never echo arbitrary response content, which may include credentials.
        known = (
            "OVER_DAILY_LIMIT",
            "OVER_QUERY_LIMIT",
            "REQUEST_DENIED",
            "INVALID_REQUEST",
            "UNKNOWN_ERROR",
        )
        safe_status = status if status in known else "UNKNOWN_STATUS"
        raise RuntimeError(f"Street View metadata status: {safe_status}") from None

    def _view(
        self,
        lat: float,
        lng: float,
        heading: float,
        pitch: float | None = None,
        fov: float | None = None,
        size: tuple[int, int] | None = None,
    ) -> tuple[float, float, float, float, float, tuple[int, int]]:
        return _validate_view_params(
            lat,
            lng,
            heading,
            self.pitch if pitch is None else pitch,
            self.fov if fov is None else fov,
            self.size if size is None else size,
        )

    def _frame(self, image: np.ndarray, meta: dict, view: tuple, key: str) -> StreetViewFrame:
        _, _, heading, pitch, fov, (w, h) = view
        if image.ndim != 3 or image.shape != (h, w, 3) or image.dtype != np.uint8:
            raise RuntimeError(
                f"Street View image expected shape {(h, w, 3)} uint8; "
                f"got {image.shape} {image.dtype}"
            )
        try:
            pano_id = meta["pano_id"]
            lat, lng = _finite(meta["lat"], "lat"), _finite(meta["lng"], "lng")
            if not isinstance(pano_id, str) or not pano_id:
                raise ValueError("Invalid panorama identity")
            _validate_view_params(lat, lng, heading, pitch, fov, (w, h))
        except (KeyError, TypeError, ValueError):
            raise RuntimeError("Street View metadata fields are invalid") from None
        return StreetViewFrame(
            image,
            build_intrinsic_matrix(w, h, fov),
            heading,
            pitch,
            fov,
            w,
            h,
            pano_id,
            lat,
            lng,
            meta.get("date", ""),
            key,
        )

    @staticmethod
    def _pano_id(metadata: dict) -> str:
        pano_id = metadata.get("pano_id")
        if not isinstance(pano_id, str) or not pano_id:
            raise RuntimeError("Street View metadata fields are invalid") from None
        return pano_id

    def fetch_frame(
        self,
        lat: float,
        lng: float,
        heading: float,
        pitch: float | None = None,
        fov: float | None = None,
        size: tuple[int, int] | None = None,
    ) -> StreetViewFrame:
        """Fetch one BGR frame, using disk cache before any HTTP request.

        Parameters
        ----------
        lat, lng : float
            Requested coordinates in degrees.
        heading : float
            Compass heading in degrees; normalized modulo 360.
        pitch, fov : float or None
            View angles in degrees, or client defaults.
        size : tuple[int, int] or None
            (width, height), or client default.

        Returns
        -------
        StreetViewFrame
            (H, W, 3) uint8 BGR image, intrinsics and snapped metadata.

        Raises
        ------
        ValueError
            If view parameters are invalid.
        LookupError
            If no panorama is available.
        RuntimeError
            If metadata, HTTP, decoding or image shape is invalid.
        OSError
            If cache writing fails.
        """
        view = self._view(lat, lng, heading, pitch, fov, size)
        lat, lng, heading, pitch, fov, (w, h) = view
        key = self.cache.make_key(*view)
        cached = self.cache.get(key)
        if cached is not None:
            try:
                return self._frame(*cached, view, key)
            except RuntimeError:
                logger.warning("Street View cache metadata or image shape invalid")
        metadata = self.fetch_metadata(lat, lng)
        try:
            meta = {
                "pano_id": self._pano_id(metadata),
                "lat": metadata["location"]["lat"],
                "lng": metadata["location"]["lng"],
                "date": metadata.get("date", ""),
            }
            # Validate metadata before issuing a paid image request.
            _validate_view_params(meta["lat"], meta["lng"], heading, pitch, fov, (w, h))
        except (KeyError, TypeError, ValueError):
            raise RuntimeError("Street View metadata fields are invalid") from None
        response = self._get(
            "https://maps.googleapis.com/maps/api/streetview",
            {
                "pano": meta["pano_id"],
                "heading": heading,
                "pitch": pitch,
                "fov": fov,
                "size": f"{w}x{h}",
                "key": self._api_key,
            },
            "image",
        )
        image = _decode_image(response.content)
        if image is None:
            raise RuntimeError("Street View image decoding failed") from None
        frame = self._frame(image, meta, view, key)
        meta["request"] = {
            "lat": lat,
            "lng": lng,
            "heading": heading,
            "pitch": pitch,
            "fov": fov,
            "size": [w, h],
        }
        meta["fetched_at"] = (
            datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        )
        self.cache.put(key, response.content, meta)
        return frame

    def fetch_multi_view(
        self,
        lat: float,
        lng: float,
        target_heading: float,
        reference_headings: Sequence[float],
        **kwargs: float | tuple[int, int] | None,
    ) -> MultiViewScene:
        """Fetch a target and references sorted by circular heading difference.

        Parameters
        ----------
        lat, lng : float
            Requested coordinates in degrees.
        target_heading : float
            Target compass heading in degrees.
        reference_headings : sequence of float
            Nonempty reference compass headings in degrees.
        **kwargs
            pitch, fov and size overrides for fetch_frame.

        Returns
        -------
        MultiViewScene
            Target and sorted references, each with (H, W, 3) uint8 BGR images.

        Raises
        ------
        ValueError
            If headings or view parameters are invalid or references are empty.
        LookupError, RuntimeError, OSError
            If frame fetching fails.
        """
        view = self._view(lat, lng, target_heading, **kwargs)
        if len(reference_headings) == 0:
            raise ValueError("reference_headings must not be empty")
        headings = [self._view(lat, lng, h, **kwargs)[2] for h in reference_headings]
        target_heading = view[2]
        headings.sort(key=lambda h: min(abs(h - target_heading), 360 - abs(h - target_heading)))
        target = self.fetch_frame(lat, lng, target_heading, **kwargs)
        refs = [self.fetch_frame(lat, lng, h, **kwargs) for h in headings]
        return MultiViewScene(target, refs, f"{view[0]:.6f},{view[1]:.6f}")

    def fetch_neighbor_frames(
        self,
        lat: float,
        lng: float,
        heading: float,
        offsets_m: Sequence[float],
        **kwargs: float | tuple[int, int] | None,
    ) -> list[StreetViewFrame]:
        """Fetch distinct neighboring panoramas along a requested heading.

        Parameters
        ----------
        lat, lng : float
            Origin coordinates in degrees.
        heading : float
            Compass heading in degrees, shared by all frames.
        offsets_m : sequence of float
            Nonempty signed displacements in metres; zero is invalid.
        **kwargs
            pitch, fov and size overrides for fetch_frame.

        Returns
        -------
        list[StreetViewFrame]
            Distinct neighbors in offset order, with (H, W, 3) uint8 BGR images.

        Raises
        ------
        ValueError
            If coordinates, offsets or near-pole approximation are invalid.
        LookupError, RuntimeError, OSError
            If origin metadata or retained frame fetching fails.
        """
        lat, lng, heading, *_ = self._view(lat, lng, heading, **kwargs)
        offsets = [_finite(d, "offset") for d in offsets_m]
        cosine = math.cos(math.radians(lat))
        if not offsets or any(d == 0 for d in offsets) or abs(cosine) < 1e-6:
            raise ValueError("offsets must be nonempty and nonzero; origin must be away from poles")
        angle, radius = math.radians(heading), 6378137
        locations = [
            (
                lat + math.degrees(d * math.cos(angle) / radius),
                lng + math.degrees(d * math.sin(angle) / (radius * cosine)),
            )
            for d in offsets
        ]
        for new_lat, new_lng in locations:
            self._view(new_lat, new_lng, heading, **kwargs)
        seen = {self._pano_id(self.fetch_metadata(lat, lng))}
        frames = []
        for new_lat, new_lng in locations:
            try:
                metadata = self.fetch_metadata(new_lat, new_lng)
            except LookupError:
                logger.info("Street View neighbor unavailable; skipping")
                continue
            pano_id = self._pano_id(metadata)
            if pano_id in seen:
                continue
            seen.add(pano_id)
            frames.append(self.fetch_frame(new_lat, new_lng, heading, **kwargs))
        return frames
