"""End to end through the HTTP service with the REAL MediaPipe Full landmark model running in OpenCV 5.

Only the person detector is stubbed (its model file is hosted on Git LFS and may be unreachable from CI);
the person's starting position is supplied instead. Everything after that is real: JPEG decoding, the rotated
crop, the network, landmark decoding, tracking from the auxiliary points, smoothing and the JSON response.
"""
import urllib.request
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as service
import mimic_cv_pose as M

pytestmark = pytest.mark.network
CACHE = Path(__file__).parent / ".cache"
PHOTO_URL = "https://raw.githubusercontent.com/opencv/opencv/4.10.0/samples/data/messi5.jpg"
START = np.array([0, 0, 0, 0, 270, 240, 221, -5, 0, 0, 0, 0, 1.0])   # hip centre and scale point of the person in the photo


class Stub:
    def setPreferableBackend(self, *a): pass
    def setPreferableTarget(self, *a): pass


@pytest.fixture(scope="module")
def model_file():
    CACHE.mkdir(exist_ok=True)
    try:
        return M._save_verified(str(CACHE / "pose_landmark_full.tflite"), M.CV_FULL_MODEL["sha256"], [M._fetch_full_from_wheel])
    except Exception as e:
        pytest.skip(f"cannot download the Full model: {e}")


@pytest.fixture(scope="module")
def photo_bytes():
    CACHE.mkdir(exist_ok=True)
    p = CACHE / "messi5.jpg"
    if not p.exists():
        try:
            req = urllib.request.Request(PHOTO_URL, headers={"User-Agent": "Mimic tests"})
            p.write_bytes(urllib.request.urlopen(req, timeout=30).read())
        except Exception as e:
            pytest.skip(f"cannot download the sample photo: {e}")
    return p.read_bytes()


@pytest.fixture
def client(model_file, monkeypatch):
    real = cv2.dnn.readNet

    def engine():
        with mock.patch.object(cv2.dnn, "readNet", side_effect=lambda p, *a: Stub() if p == "DET" else real(p, *a)):
            e = M.CvPoseEngine("DET", model_file)
        e.tracked = START.copy()
        return e

    monkeypatch.setattr(service, "make_engine", engine)
    service._sessions.clear()
    return TestClient(service.app)


def test_photo_over_http_finds_a_plausible_skeleton(client, photo_bytes):
    j = client.post("/v1/pose", content=photo_bytes, headers={"X-Session-Id": "t"}).json()
    assert j["found"] and len(j["landmarks"]) == 33 and len(j["world"]) == 33
    assert j["redetected"] is False                                   # started from the supplied position
    w = np.array(j["world"])
    shoulders = np.linalg.norm(w[11] - w[12])
    assert 0.2 < shoulders < 0.6, f"shoulder width {shoulders:.2f} m is not human-sized"
    assert w[[11, 12], 1].mean() < w[[23, 24], 1].mean(), "MediaPipe's y axis points down: shoulders must be above hips"
    lm = np.array(j["landmarks"])
    nose, left_hip = lm[0], lm[23]
    assert 0.1 < nose[0] < 0.9 and nose[1] < left_hip[1], "nose should be above the hip, inside the picture"
    assert j["inference_ms"] > 0


def test_second_frame_is_tracked_without_the_detector(client, photo_bytes):
    h = {"X-Session-Id": "t2"}
    a = client.post("/v1/pose", content=photo_bytes, headers=h).json()
    b = client.post("/v1/pose", content=photo_bytes, headers=h).json()
    assert a["found"] and b["found"] and b["redetected"] is False
    drift = np.abs(np.array(a["landmarks"])[:, :2] - np.array(b["landmarks"])[:, :2]).max()
    assert drift < 0.05, "a still photo should give nearly the same landmarks twice"


def test_video_of_the_photo(client, photo_bytes, tmp_path):
    img = cv2.imdecode(np.frombuffer(photo_bytes, np.uint8), cv2.IMREAD_COLOR)
    path = str(tmp_path / "still.mp4")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (img.shape[1], img.shape[0]))
    for _ in range(12):
        w.write(img)
    w.release()
    with open(path, "rb") as f:
        j = client.post("/v1/video", files={"file": ("still.mp4", f, "video/mp4")}).json()
    assert j["video"]["frames"] == 12
    assert j["summary"]["frames_with_person_pct"] >= 90.0
    assert j["summary"]["redetect_pct"] == 0.0
    assert j["environment"]["opencv"].startswith("5.")
