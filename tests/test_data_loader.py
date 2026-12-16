from __future__ import annotations

import hashlib
import json
import logging
import traceback
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pytest
import requests
import responses

# Collection must never read a real .env file.
with patch("dotenv.load_dotenv"):
    from src.data_loader import FrameCache, StreetViewClient, build_intrinsic_matrix

METADATA = "https://maps.googleapis.com/maps/api/streetview/metadata"
IMAGE = "https://maps.googleapis.com/maps/api/streetview"
VIEW = (25.0, 121.0, 0.0, 0.0, 90.0, (640, 640))


def metadata(pano: str = "pano-a", status: str = "OK") -> dict:
    return {
        "status": status,
        "pano_id": pano,
        "location": {"lat": 25.00001, "lng": 121.00002},
        "date": "2026-12",
    }


@pytest.fixture
def http():
    with responses.RequestsMock() as mock:
        yield mock


@pytest.fixture
def jpeg() -> bytes:
    ok, encoded = cv2.imencode(".jpg", np.full((640, 640, 3), 77, dtype=np.uint8))
    assert ok
    return encoded.tobytes()


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StreetViewClient:
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "TEST_KEY")
    return StreetViewClient(cache_dir=tmp_path, sleep=Mock())


def add_frame(http, jpeg: bytes, pano: str = "pano-a") -> None:
    http.get(METADATA, json=metadata(pano))
    http.get(IMAGE, body=jpeg, content_type="image/jpeg")


def assert_sanitized(exc: Exception, caplog: pytest.LogCaptureFixture) -> None:
    rendered = "".join(traceback.format_exception(exc))
    assert "TEST_KEY" not in rendered + caplog.text
    assert "key=" not in rendered + caplog.text
    assert exc.__suppress_context__ is True


def test_01_key_is_repeatable() -> None:
    key = FrameCache.make_key(*VIEW)
    assert key == FrameCache.make_key(*VIEW)
    assert key == hashlib.md5(b"25.0000000,121.0000000,0.00,0.00,90.00,640x640").hexdigest()


@pytest.mark.parametrize("a,b", [(0, 360), (-10, 350)])
def test_02_equivalent_headings(a: float, b: float) -> None:
    assert FrameCache.make_key(25, 121, a, *VIEW[3:]) == FrameCache.make_key(25, 121, b, *VIEW[3:])


def test_03_fov_changes_key() -> None:
    assert FrameCache.make_key(*VIEW) != FrameCache.make_key(25, 121, 0, 0, 91, (640, 640))


def test_04_pano_identity_not_in_key(http, jpeg: bytes, tmp_path: Path) -> None:
    a = StreetViewClient("TEST_KEY", cache_dir=tmp_path / "a")
    b = StreetViewClient("TEST_KEY", cache_dir=tmp_path / "b")
    add_frame(http, jpeg)
    first = a.fetch_frame(25, 121, 0)
    http.replace(responses.GET, METADATA, json=metadata("pano-b"))
    second = b.fetch_frame(25, 121, 0)
    assert first.pano_id != second.pano_id
    assert first.cache_key == second.cache_key


def test_05_corrupt_json_is_refetched(client, http, jpeg: bytes, tmp_path: Path) -> None:
    add_frame(http, jpeg)
    frame = client.fetch_frame(25, 121, 0)
    (tmp_path / f"{frame.cache_key}.json").write_text("{bad", encoding="utf-8")
    assert client.cache.get(frame.cache_key) is None
    before = len(http.calls)
    client.fetch_frame(25, 121, 0)
    assert len(http.calls) - before == 2


@pytest.mark.parametrize("status", ["ZERO_RESULTS", "NOT_FOUND"])
def test_06_no_metadata_means_no_image(client, http, status: str) -> None:
    http.get(METADATA, json={"status": status})
    with pytest.raises(LookupError, match=status):
        client.fetch_frame(25, 121, 0)
    assert len(http.calls) == 1


def test_07_missing_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_MAPS_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GOOGLE_MAPS_API_KEY is not set") as caught:
        StreetViewClient(cache_dir=tmp_path)
    assert "TEST_KEY" not in str(caught.value)


def test_08_cache_hit_has_no_http(client, http, jpeg: bytes, tmp_path: Path) -> None:
    add_frame(http, jpeg)
    first = client.fetch_frame(25, 121, 0)
    http.reset()
    second = client.fetch_frame(25, 121, 360)
    assert len(http.calls) == 0
    np.testing.assert_array_equal(first.image, second.image)
    assert (tmp_path / f"{first.cache_key}.jpg").read_bytes() == jpeg
    meta = json.loads((tmp_path / f"{first.cache_key}.json").read_text(encoding="utf-8"))
    assert meta["request"] == dict(
        zip(("lat", "lng", "heading", "pitch", "fov", "size"), (*VIEW[:5], [640, 640]), strict=True)
    )
    assert meta["fetched_at"].endswith("Z")
    assert "TEST_KEY" not in json.dumps(meta)


def test_09_image_500_retries(client, http, jpeg: bytes) -> None:
    http.get(METADATA, json=metadata())
    http.get(IMAGE, status=500)
    http.get(IMAGE, body=jpeg)
    client.fetch_frame(25, 121, 0)
    assert len(http.calls) == 3
    client._sleep.assert_called_once_with(1)


def test_10_image_403_not_retried(client, http) -> None:
    http.get(METADATA, json=metadata())
    http.get(IMAGE, status=403)
    with pytest.raises(RuntimeError, match="image.*403"):
        client.fetch_frame(25, 121, 0)
    assert len(http.calls) == 2
    client._sleep.assert_not_called()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lat": 91},
        {"size": (641, 640)},
        {"fov": 0},
        {"pitch": -91},
        {"lng": -181},
        {"heading": float("nan")},
        {"size": (True, 640)},
        {"size": (2.5, 640)},
        {"fov": float("inf")},
    ],
)
def test_11_invalid_view_before_http(client, http, kwargs: dict) -> None:
    params = {"lat": 25, "lng": 121, "heading": 0} | kwargs
    with pytest.raises(ValueError):
        client.fetch_frame(**params)
    assert len(http.calls) == 0


@pytest.mark.parametrize("payload", [b"not a jpeg", b""])
def test_12_bad_image_not_cached(client, http, tmp_path: Path, payload: bytes) -> None:
    http.get(METADATA, json=metadata())
    http.get(IMAGE, body=payload)
    with pytest.raises(RuntimeError, match="decoding"):
        client.fetch_frame(25, 121, 0)
    assert list(tmp_path.iterdir()) == []


def test_13_multi_view_circular_order(client, http, jpeg: bytes) -> None:
    add_frame(http, jpeg)
    scene = client.fetch_multi_view(25, 121, 350, [10, 300, 340])
    assert [f.heading for f in scene.references] == [340, 10, 300]
    assert scene.target.heading == 350
    assert scene.location_tag == "25.000000,121.000000"


def test_14_neighbor_coordinates(client, http, jpeg: bytes) -> None:
    http.get(METADATA, json=metadata("origin"))
    http.get(METADATA, json=metadata("neighbor"))
    http.get(IMAGE, body=jpeg)
    frames = client.fetch_neighbor_frames(25, 121, 0, [10])
    location = parse_qs(urlparse(http.calls[1].request.url).query)["location"][0]
    lat, lng = map(float, location.split(","))
    assert lat - 25 == pytest.approx(8.983e-5, rel=1e-3)
    assert lng == 121
    assert len(frames) == 1 and frames[0].heading == 0


def test_15_same_pano_is_skipped(client, http) -> None:
    http.get(METADATA, json=metadata())
    assert client.fetch_neighbor_frames(25, 121, 0, [10]) == []
    assert len(http.calls) == 2


@pytest.mark.parametrize(
    "status",
    ["REQUEST_DENIED", "INVALID_REQUEST", "OVER_QUERY_LIMIT", "UNKNOWN_ERROR", "?key=TEST_KEY"],
)
def test_16_metadata_status_is_sanitized(client, http, caplog, status: str) -> None:
    http.get(METADATA, json={"status": status, "error_message": "?key=TEST_KEY"})
    with pytest.raises(RuntimeError) as caught:
        client.fetch_metadata(25, 121)
    # The source call itself contains no credential text.
    assert_sanitized(caught.value, caplog)


def test_17_frame_fields(client, http, jpeg: bytes) -> None:
    add_frame(http, jpeg)
    frame = client.fetch_frame(25, 121, -10)
    assert frame.K[0, 0] == pytest.approx(320)
    assert (frame.lat, frame.lng) == (25.00001, 121.00002)
    assert (frame.heading, frame.pitch, frame.fov) == (350, 0, 90)
    assert frame.date == "2026-12" and frame.pano_id == "pano-a"
    assert frame.image.shape == (640, 640, 3) and frame.image.dtype == np.uint8
    query = parse_qs(urlparse(http.calls[1].request.url).query)
    assert query["pano"] == [frame.pano_id]
    assert [urlparse(call.request.url).path for call in http.calls] == [
        "/maps/api/streetview/metadata",
        "/maps/api/streetview",
    ]


def test_18_403_traceback_sanitized(client, http, caplog) -> None:
    http.get(METADATA, json=metadata())
    http.get(IMAGE, status=403)
    with pytest.raises(RuntimeError) as caught:
        client.fetch_frame(25, 121, 0)
    assert_sanitized(caught.value, caplog)


def test_19_connection_failure_sanitized(client, http, caplog) -> None:
    http.get(METADATA, json=metadata())
    http.get(IMAGE, body=requests.ConnectionError("https://example.invalid/?key=TEST_KEY"))
    with pytest.raises(RuntimeError, match="image.*ConnectionError") as caught:
        client.fetch_frame(25, 121, 0)
    assert_sanitized(caught.value, caplog)
    assert len(http.calls) == 4
    assert [c.args for c in client._sleep.call_args_list] == [(1,), (2,)]


def test_20_timeout_sanitized(client, http, caplog) -> None:
    http.get(METADATA, body=requests.Timeout("https://example.invalid/?key=TEST_KEY"))
    with pytest.raises(RuntimeError, match="metadata.*Timeout") as caught:
        client.fetch_metadata(25, 121)
    assert_sanitized(caught.value, caplog)
    assert len(http.calls) == 3
    assert [c.args for c in client._sleep.call_args_list] == [(1,), (2,)]


@pytest.mark.parametrize("kind", ["missing_json", "missing_image", "bad_image", "json_list"])
def test_incomplete_cache_is_miss(tmp_path: Path, jpeg: bytes, kind: str) -> None:
    cache = FrameCache(tmp_path)
    key = cache.make_key(*VIEW)
    cache.put(key, jpeg, metadata())
    if kind == "missing_json":
        (tmp_path / f"{key}.json").unlink()
    elif kind == "missing_image":
        (tmp_path / f"{key}.jpg").unlink()
    elif kind == "bad_image":
        (tmp_path / f"{key}.jpg").write_bytes(b"bad")
    else:
        (tmp_path / f"{key}.json").write_text("[]", encoding="utf-8")
    assert cache.get(key) is None


def test_wrong_image_shape_not_cached(client, http, tmp_path: Path) -> None:
    ok, encoded = cv2.imencode(".jpg", np.zeros((20, 30, 3), dtype=np.uint8))
    assert ok
    add_frame(http, encoded.tobytes())
    with pytest.raises(RuntimeError, match="shape"):
        client.fetch_frame(25, 121, 0)
    assert list(tmp_path.iterdir()) == []


def test_cache_write_failure_cleans_temp(tmp_path: Path, jpeg: bytes) -> None:
    cache = FrameCache(tmp_path)
    with patch("src.data_loader.os.replace", side_effect=OSError("disk full")):
        with pytest.raises(OSError):
            cache.put(cache.make_key(*VIEW), jpeg, metadata())
    assert list(tmp_path.iterdir()) == []


def test_existing_cache_entry_is_replaced(tmp_path: Path, jpeg: bytes) -> None:
    cache = FrameCache(tmp_path)
    key = cache.make_key(*VIEW)
    cache.put(key, jpeg, {"pano_id": "old"})
    cache.put(key, jpeg, {"pano_id": "new"})
    assert cache.get(key)[1] == {"pano_id": "new"}
    assert len(list(tmp_path.iterdir())) == 2


@pytest.mark.parametrize("payload", [b"not json", b"[]"])
def test_bad_metadata_json_is_sanitized(client, http, caplog, payload: bytes) -> None:
    http.get(METADATA, body=payload)
    with pytest.raises(RuntimeError) as caught:
        client.fetch_metadata(25, 121)
    assert_sanitized(caught.value, caplog)
    assert len(http.calls) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"status": "OK"},
        {"status": "OK", "pano_id": []},
        {"status": "OK", "pano_id": "a", "location": {"lat": 91, "lng": 121}},
    ],
)
def test_invalid_metadata_fields_prevent_image(client, http, payload: dict) -> None:
    http.get(METADATA, json=payload)
    with pytest.raises(RuntimeError, match="fields"):
        client.fetch_frame(25, 121, 0)
    assert len(http.calls) == 1


def test_custom_defaults_and_overrides(http, tmp_path: Path) -> None:
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    image[:, :, 0] = 180
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    add_frame(http, encoded.tobytes())
    client = StreetViewClient("TEST_KEY", cache_dir=tmp_path, size=(32, 24), pitch=5, fov=80)
    frame = client.fetch_frame(25, 121, 360)
    assert (frame.width, frame.height, frame.heading, frame.pitch, frame.fov) == (32, 24, 0, 5, 80)
    assert frame.image[0, 0, 0] > frame.image[0, 0, 2]
    overridden = client.fetch_frame(25, 121, 0, pitch=-5, fov=90)
    assert overridden.pitch == -5 and overridden.fov == 90
    assert overridden.cache_key != frame.cache_key


@pytest.mark.parametrize("kwargs", [{"timeout": 0}, {"max_retries": -1}, {"max_retries": True}])
def test_invalid_transport_defaults(tmp_path: Path, kwargs: dict) -> None:
    with pytest.raises(ValueError):
        StreetViewClient("TEST_KEY", cache_dir=tmp_path, **kwargs)


@pytest.mark.parametrize(
    "method,args",
    [
        ("fetch_multi_view", (25, 121, 0, [])),
        ("fetch_multi_view", (25, 121, 0, [float("nan")])),
        ("fetch_neighbor_frames", (25, 121, 0, [])),
        ("fetch_neighbor_frames", (25, 121, 0, [0])),
        ("fetch_neighbor_frames", (90, 121, 0, [10])),
        ("fetch_neighbor_frames", (25, 121, 0, [float("inf")])),
    ],
)
def test_invalid_collection_before_http(client, http, method: str, args: tuple) -> None:
    with pytest.raises(ValueError):
        getattr(client, method)(*args)
    assert len(http.calls) == 0


def test_neighbor_deduplication_and_no_result(client, http, jpeg: bytes, caplog) -> None:
    caplog.set_level(logging.INFO, logger="src.data_loader")
    for pano, status in [
        ("origin", "OK"),
        ("a", "OK"),
        ("a", "OK"),
        ("a", "OK"),
        ("none", "ZERO_RESULTS"),
        ("b", "OK"),
        ("b", "OK"),
    ]:
        http.get(METADATA, json=metadata(pano, status))
    http.get(IMAGE, body=jpeg)
    frames = client.fetch_neighbor_frames(25, 121, 0, [-10, -5, 5, 10])
    assert [f.pano_id for f in frames] == ["a", "b"]
    assert "skipping" in caplog.text


def test_intrinsics_delegate() -> None:
    with patch("src.data_loader.build_camera_matrix", return_value=np.eye(3)) as build:
        np.testing.assert_array_equal(build_intrinsic_matrix(640, 640, 90), np.eye(3))
    build.assert_called_once_with(640, 640, 90)


@pytest.mark.network
def test_live_taipei_metadata(tmp_path: Path) -> None:
    """Explicitly opted-in metadata-only integration test; never requests an image."""
    client = StreetViewClient(cache_dir=tmp_path)
    assert client.fetch_metadata(25.0330, 121.5654)["status"] == "OK"
