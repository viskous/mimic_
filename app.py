"""Mimic cloud service: OpenCV 5 pose inference over HTTP.

  GET  /            small web page: upload a video, see the skeleton drawn over it
  GET  /health      status plus an environment fingerprint (CPU, OpenCV build) for benchmark evidence
  POST /v1/pose     one JPEG frame in the request body -> 33 landmarks (send the same X-Session-Id each frame)
  POST /v1/video    multipart video upload -> the whole animation as JSON plus timing statistics

Privacy: frames and uploads are processed in memory or in a temporary file that is deleted straight away.
Nothing is stored, and nothing is logged beyond request counts.
"""
import hashlib
import os
import platform
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

import mimic_cv_pose as M

MODEL = os.environ.get("MIMIC_MODEL", "zoo")                    # zoo | full
MODEL_DIR = os.environ.get("MIMIC_MODEL_DIR", "/models")
API_KEY = os.environ.get("MIMIC_API_KEY", "")                   # empty = open endpoint
MAX_SESSIONS = int(os.environ.get("MIMIC_MAX_SESSIONS", "8"))
SESSION_TTL = float(os.environ.get("MIMIC_SESSION_TTL", "60"))  # seconds of silence before a session is dropped
MAX_FRAME_MB = float(os.environ.get("MIMIC_MAX_FRAME_MB", "5"))
MAX_UPLOAD_MB = float(os.environ.get("MIMIC_MAX_UPLOAD_MB", "50"))
MAX_FRAMES = int(os.environ.get("MIMIC_MAX_FRAMES", "1800"))    # about a minute at 30 fps
MAX_SIDE = int(os.environ.get("MIMIC_MAX_SIDE", "1280"))        # larger frames are shrunk first
VIDEO_JOBS = int(os.environ.get("MIMIC_VIDEO_JOBS", "1"))       # videos processed at once
BUSY_WAIT = float(os.environ.get("MIMIC_BUSY_WAIT", "30"))      # seconds a video waits for a free slot

app = FastAPI(title="Mimic cloud service", version="0.1.0")

_paths = None
_paths_lock = threading.Lock()
_video_slots = threading.BoundedSemaphore(VIDEO_JOBS)
_sessions = OrderedDict()                                      # id -> [engine, lock, last_used]
_sessions_lock = threading.Lock()
_counters = {"pose_requests": 0, "videos": 0, "frames_processed": 0}


def model_paths():
    """Detector and landmark model files, downloaded once and checked against their SHA-256."""
    global _paths
    with _paths_lock:
        if _paths is None:
            os.makedirs(MODEL_DIR, exist_ok=True)
            _paths = M.fetch_cv_models(MODEL_DIR, full=(MODEL == "full"))
        return _paths


def make_engine():
    return M.CvPoseEngine(*model_paths())


def fingerprint():
    """What the benchmark needs to prove where, and on what, the workload ran."""
    info = cv2.getBuildInformation().splitlines()
    keep = [ln.strip() for ln in info if ln.strip().startswith(
        ("Version control", "Parallel framework", "Baseline", "Dispatched", "C++ Compiler", "Build type"))]
    return {
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "opencv_module": cv2.__file__,
        "opencv_threads": cv2.getNumThreads(),
        "opencv_cpu_features": cv2.getCPUFeaturesLine() if hasattr(cv2, "getCPUFeaturesLine") else "",
        "opencv_build": keep,
        "opencv_build_sha256": hashlib.sha256("\n".join(info).encode()).hexdigest()[:16],
        "model": MODEL,
    }


def check_key(x_api_key):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Missing or wrong X-API-Key")


def shrink(frame):
    h, w = frame.shape[:2]
    if max(h, w) <= MAX_SIDE:
        return frame
    s = MAX_SIDE / max(h, w)
    return cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def pack(res):
    """CvResult -> plain lists. Screen landmarks are normalised x, y, z, visibility; world landmarks are metres."""
    if not res.pose_landmarks:
        return None, None
    lm = [[round(p.x, 5), round(p.y, 5), round(p.z, 5), round(p.visibility, 3)] for p in res.pose_landmarks[0]]
    wl = [[round(p.x, 5), round(p.y, 5), round(p.z, 5)] for p in res.pose_world_landmarks[0]]
    return lm, wl


def get_session(sid):
    now = time.monotonic()
    with _sessions_lock:
        for k in [k for k, v in _sessions.items() if now - v[2] > SESSION_TTL and not v[1].locked()]:
            del _sessions[k]
        if sid in _sessions:
            entry = _sessions[sid]
            entry[2] = now
            _sessions.move_to_end(sid)
            return entry
        while len(_sessions) >= MAX_SESSIONS:
            idle = next((k for k, v in _sessions.items() if not v[1].locked()), None)
            if idle is None:
                raise HTTPException(status_code=503, detail="Too many active sessions; try again shortly")
            del _sessions[idle]
        entry = [make_engine(), threading.Lock(), now]
        _sessions[sid] = entry
        return entry


def run_pose(data, sid, frame_time):
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Body is not a decodable image (send a JPEG or PNG)")
    frame = shrink(frame)
    entry = get_session(sid)
    with entry[1]:
        eng = entry[0]
        t = frame_time if frame_time is not None else time.perf_counter()
        t0 = time.perf_counter()
        res = eng.infer(frame, t)
        ms = (time.perf_counter() - t0) * 1000
        redetected = eng.ran_detector
    lm, wl = pack(res)
    _counters["pose_requests"] += 1
    return {"session": sid, "found": lm is not None, "landmarks": lm, "world": wl,
            "inference_ms": round(ms, 2), "redetected": bool(redetected),
            "frame": {"width": frame.shape[1], "height": frame.shape[0]}}


def percentile(values, q):
    return float(np.percentile(values, q)) if values else 0.0


def run_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Could not open that video file")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 1 else 30.0
    eng = make_engine()
    frames, infer_ms, decode_ms = [], [], []
    redetects = found = 0
    size = (0, 0)
    wall0, cpu0 = time.perf_counter(), time.process_time()
    while len(frames) < MAX_FRAMES:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        decode_ms.append((time.perf_counter() - t0) * 1000)
        if not ok:
            break
        frame = shrink(frame)
        size = (frame.shape[1], frame.shape[0])
        i = len(frames)
        t1 = time.perf_counter()
        res = eng.infer(frame, i / fps)
        infer_ms.append((time.perf_counter() - t1) * 1000)
        redetects += bool(eng.ran_detector)
        lm, wl = pack(res)
        found += lm is not None
        frames.append({"t": round(i / fps, 4), "lm": lm, "world": wl})
    cap.release()
    wall = time.perf_counter() - wall0
    cpu = time.process_time() - cpu0
    n = len(frames)
    if n == 0:
        raise HTTPException(status_code=400, detail="The video has no readable frames")
    _counters["videos"] += 1
    _counters["frames_processed"] += n
    return {
        "video": {"fps": round(fps, 3), "width": size[0], "height": size[1], "frames": n,
                  "truncated": n >= MAX_FRAMES},
        "summary": {
            "frames_with_person_pct": round(100.0 * found / n, 1),
            "redetect_pct": round(100.0 * redetects / n, 1),
            "inference_ms_mean": round(float(np.mean(infer_ms)), 2),
            "inference_ms_p50": round(percentile(infer_ms, 50), 2),
            "inference_ms_p95": round(percentile(infer_ms, 95), 2),
            "decode_ms_mean": round(float(np.mean(decode_ms)), 2),
            "throughput_fps": round(n / wall, 2),
            "wall_seconds": round(wall, 2),
            "avg_cpu_cores_busy": round(cpu / wall, 2) if wall > 0 else 0.0,
        },
        "environment": fingerprint(),
        "frames": frames,
    }


@app.get("/health")
def health():
    return {"status": "ok", "environment": fingerprint(), "counters": _counters,
            "limits": {"max_frames": MAX_FRAMES, "max_upload_mb": MAX_UPLOAD_MB, "max_side": MAX_SIDE,
                       "video_jobs": VIDEO_JOBS, "api_key_required": bool(API_KEY)}}


@app.post("/v1/pose")
async def pose(request: Request, x_session_id: str = Header(default=""), x_api_key: str = Header(default=""),
               x_frame_time: float = Header(default=None)):
    check_key(x_api_key)
    data = await request.body()
    if len(data) > MAX_FRAME_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Frame is larger than {MAX_FRAME_MB:g} MB")
    sid = x_session_id[:64] or uuid.uuid4().hex
    return await run_in_threadpool(run_pose, data, sid, x_frame_time)


@app.post("/v1/video")
async def video(file: UploadFile = File(...), x_api_key: str = Header(default="")):
    check_key(x_api_key)
    limit = int(MAX_UPLOAD_MB * 1024 * 1024)
    fd, path = tempfile.mkstemp(suffix=Path(file.filename or "clip.mp4").suffix or ".mp4")
    try:
        size = 0
        with os.fdopen(fd, "wb") as out:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(status_code=413, detail=f"Video is larger than {MAX_UPLOAD_MB:g} MB")
                out.write(chunk)

        def job():
            if not _video_slots.acquire(timeout=BUSY_WAIT):
                raise HTTPException(status_code=503, detail="The server is busy with another video; try again shortly")
            try:
                return run_video(path)
            finally:
                _video_slots.release()

        return await run_in_threadpool(job)
    finally:
        try:
            os.remove(path)                      # never keep an upload
        except OSError:
            pass


@app.get("/")
def page():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
