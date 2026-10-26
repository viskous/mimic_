import os
import tempfile
import threading

import pytest

import app as service
from fakes import FakeEngine


def test_health_reports_opencv_5_and_the_machine(client):
    j = client.get("/health").json()
    assert j["status"] == "ok"
    env = j["environment"]
    assert env["opencv"].startswith("5."), "the service is meant to run on OpenCV 5"
    assert env["machine"] and env["cpu_count"] and env["opencv_build_sha256"]
    assert j["limits"]["api_key_required"] is False


def test_index_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Mimic" in r.text and "/v1/video" in r.text


def test_pose_returns_33_landmarks_and_keeps_the_session(client, jpeg):
    h = {"X-Session-Id": "abc"}
    a = client.post("/v1/pose", content=jpeg, headers=h).json()
    b = client.post("/v1/pose", content=jpeg, headers=h).json()
    assert a["found"] and len(a["landmarks"]) == 33 and len(a["world"]) == 33
    assert a["landmarks"][0] == [0.5, 0.1, 0.0, 0.9]
    assert a["redetected"] is True and b["redetected"] is False       # second frame reused the tracked engine
    assert a["session"] == b["session"] == "abc"
    assert a["frame"] == {"width": 128, "height": 96}


def test_pose_without_session_header_gets_one(client, jpeg):
    j = client.post("/v1/pose", content=jpeg).json()
    assert len(j["session"]) == 32


def test_pose_rejects_a_body_that_is_not_an_image(client):
    r = client.post("/v1/pose", content=b"this is not a picture")
    assert r.status_code == 400


def test_pose_rejects_oversized_frames(client, jpeg, monkeypatch):
    monkeypatch.setattr(service, "MAX_FRAME_MB", 0.00001)
    assert client.post("/v1/pose", content=jpeg).status_code == 413


def test_api_key_protects_v1_but_not_health(client, jpeg, monkeypatch):
    monkeypatch.setattr(service, "API_KEY", "secret")
    assert client.post("/v1/pose", content=jpeg).status_code == 401
    assert client.post("/v1/pose", content=jpeg, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/v1/pose", content=jpeg, headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_oldest_idle_session_is_dropped_at_the_limit(client, jpeg, monkeypatch):
    monkeypatch.setattr(service, "MAX_SESSIONS", 2)
    for sid in ("a", "b", "c"):
        client.post("/v1/pose", content=jpeg, headers={"X-Session-Id": sid})
    assert list(service._sessions) == ["b", "c"]


def test_idle_sessions_expire(client, jpeg, monkeypatch):
    monkeypatch.setattr(service, "SESSION_TTL", -1)           # everything is already stale
    client.post("/v1/pose", content=jpeg, headers={"X-Session-Id": "old"})
    client.post("/v1/pose", content=jpeg, headers={"X-Session-Id": "new"})
    assert list(service._sessions) == ["new"]


def post_video(client, path, name="clip.mp4"):
    with open(path, "rb") as f:
        return client.post("/v1/video", files={"file": (name, f, "video/mp4")})


def test_video_returns_every_frame_and_statistics(client, video_path):
    r = post_video(client, video_path)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["video"]["frames"] == 20 and j["video"]["width"] == 64 and j["video"]["truncated"] is False
    assert len(j["frames"]) == 20 and len(j["frames"][0]["lm"]) == 33 and len(j["frames"][0]["world"]) == 33
    assert j["frames"][1]["t"] > j["frames"][0]["t"]
    s = j["summary"]
    assert s["frames_with_person_pct"] == 100.0 and s["redetect_pct"] == 5.0     # detector ran once in 20 frames
    assert s["throughput_fps"] > 0 and s["inference_ms_p95"] >= s["inference_ms_p50"] >= 0
    assert j["environment"]["opencv"].startswith("5.")


def test_video_with_nobody_in_it(client, video_path, monkeypatch):
    monkeypatch.setattr(service, "make_engine", lambda: FakeEngine(person=False))
    j = post_video(client, video_path).json()
    assert j["summary"]["frames_with_person_pct"] == 0.0 and j["frames"][0]["lm"] is None


def test_video_is_cut_at_the_frame_limit(client, video_path, monkeypatch):
    monkeypatch.setattr(service, "MAX_FRAMES", 5)
    j = post_video(client, video_path).json()
    assert j["video"]["frames"] == 5 and j["video"]["truncated"] is True


def test_upload_is_deleted_after_processing(client, video_path, monkeypatch):
    seen = []
    real = tempfile.mkstemp
    monkeypatch.setattr(tempfile, "mkstemp", lambda *a, **k: (lambda r: (seen.append(r[1]), r)[1])(real(*a, **k)))
    assert post_video(client, video_path).status_code == 200
    assert seen and not any(os.path.exists(p) for p in seen)


def test_oversized_upload_is_refused_and_removed(client, video_path, monkeypatch):
    seen = []
    real = tempfile.mkstemp
    monkeypatch.setattr(tempfile, "mkstemp", lambda *a, **k: (lambda r: (seen.append(r[1]), r)[1])(real(*a, **k)))
    monkeypatch.setattr(service, "MAX_UPLOAD_MB", 0.0001)
    assert post_video(client, video_path).status_code == 413
    assert seen and not any(os.path.exists(p) for p in seen)


def test_garbage_upload_is_a_clean_400(client, tmp_path):
    bad = tmp_path / "x.mp4"
    bad.write_bytes(b"not a video at all" * 100)
    assert post_video(client, str(bad)).status_code == 400


def test_a_second_video_waits_then_gets_503_when_the_server_is_busy(client, video_path, monkeypatch):
    monkeypatch.setattr(service, "BUSY_WAIT", 0.2)
    assert service._video_slots.acquire(timeout=1)             # pretend another video is being processed
    try:
        assert post_video(client, video_path).status_code == 503
    finally:
        service._video_slots.release()
    assert post_video(client, video_path).status_code == 200


def test_requests_without_a_key_are_refused_for_video_too(client, video_path, monkeypatch):
    monkeypatch.setattr(service, "API_KEY", "secret")
    assert post_video(client, video_path).status_code == 401
