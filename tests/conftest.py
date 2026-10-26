import os
import threading

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as service
from fakes import FakeEngine


@pytest.fixture
def fake():
    return FakeEngine


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(service, "make_engine", lambda: FakeEngine())
    service._sessions.clear()
    monkeypatch.setattr(service, "_video_slots", threading.BoundedSemaphore(1))
    return TestClient(service.app)


@pytest.fixture
def jpeg():
    img = np.random.RandomState(0).randint(0, 255, (96, 128, 3), np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


@pytest.fixture
def video_path(tmp_path):
    path = str(tmp_path / "clip.mp4")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (64, 48))
    rng = np.random.RandomState(1)
    for _ in range(20):
        w.write(rng.randint(0, 255, (48, 64, 3), np.uint8))
    w.release()
    assert os.path.getsize(path) > 0
    return path
