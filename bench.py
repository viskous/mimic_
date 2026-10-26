"""Benchmark the core workload (OpenCV 5 pose inference on a video) and print one JSON result.

Run the same command on each machine you want to compare (Graviton vs x86, standard OpenCV vs COOL):

    python bench.py --video clip.mp4 --passes 3 --hourly-usd 0.0725 --label graviton-c7g-large-standard --out result.json

Everything is measured around the same code path the service uses (mimic_cv_pose.CvPoseEngine), so decoding,
preprocessing, both networks and post-processing are all inside the numbers. --hourly-usd is the on-demand price
of the instance in your region (look it up yourself; it is only used to turn speed into cost).
"""
import argparse
import json
import os
import platform
import time

import cv2
import numpy as np

import mimic_cv_pose as M


def fingerprint(model):
    info = cv2.getBuildInformation().splitlines()
    return {
        "machine": platform.machine(), "cpu_count": os.cpu_count(), "python": platform.python_version(),
        "numpy": np.__version__, "opencv": cv2.__version__, "opencv_module": cv2.__file__,
        "opencv_threads": cv2.getNumThreads(),
        "opencv_cpu_features": cv2.getCPUFeaturesLine() if hasattr(cv2, "getCPUFeaturesLine") else "",
        "opencv_build": [ln.strip() for ln in info if ln.strip().startswith(
            ("Version control", "Parallel framework", "Baseline", "Dispatched", "C++ Compiler", "Build type"))],
        "model": model,
    }


def pct(values, q):
    return round(float(np.percentile(values, q)), 2) if len(values) else 0.0


def run(video, make_engine, passes=3, warmup=10, max_frames=0):
    """Return measurements for `passes` full passes over the video (a fresh engine per pass, as a new upload would get)."""
    infer_ms, decode_ms, frames_done, redetects, found = [], [], 0, 0, 0
    wall = cpu = 0.0
    for p in range(passes + 1):                      # pass 0 is a warm-up and is not counted
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            raise SystemExit(f"Cannot open {video}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        eng = make_engine()
        i = 0
        w0, c0 = time.perf_counter(), time.process_time()
        while not max_frames or i < max_frames:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            d = (time.perf_counter() - t0) * 1000
            if not ok:
                break
            t1 = time.perf_counter()
            res = eng.infer(frame, i / fps)
            ms = (time.perf_counter() - t1) * 1000
            if p > 0 and i >= warmup:
                infer_ms.append(ms); decode_ms.append(d)
                redetects += bool(eng.ran_detector); found += bool(res.pose_landmarks)
            i += 1
        if p > 0:
            wall += time.perf_counter() - w0
            cpu += time.process_time() - c0
            frames_done += i
        cap.release()
    n = len(infer_ms)
    return {
        "frames_measured": n, "frames_total_incl_warmup_frames": frames_done,
        "inference_ms": {"mean": round(float(np.mean(infer_ms)), 2) if n else 0, "p50": pct(infer_ms, 50),
                         "p95": pct(infer_ms, 95), "p99": pct(infer_ms, 99)},
        "decode_ms_mean": round(float(np.mean(decode_ms)), 2) if n else 0,
        "throughput_fps": round(frames_done / wall, 2) if wall else 0,
        "avg_cpu_cores_busy": round(cpu / wall, 2) if wall else 0,
        "frames_with_person_pct": round(100.0 * found / n, 1) if n else 0,
        "redetect_pct": round(100.0 * redetects / n, 1) if n else 0,
        "wall_seconds": round(wall, 2),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", default=os.environ.get("MIMIC_MODEL", "zoo"), choices=["zoo", "full"])
    ap.add_argument("--model-dir", default=os.environ.get("MIMIC_MODEL_DIR", "/models"))
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=10, help="frames at the start of each pass to leave out")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0, help="set OpenCV's thread count (0 = leave as is)")
    ap.add_argument("--hourly-usd", type=float, default=0.0)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.threads:
        cv2.setNumThreads(a.threads)
    paths = M.fetch_cv_models(a.model_dir, full=(a.model == "full"))
    result = {"label": a.label, "environment": fingerprint(a.model), "video": a.video,
              "passes": a.passes, "results": run(a.video, lambda: M.CvPoseEngine(*paths), a.passes, a.warmup, a.max_frames)}
    fps = result["results"]["throughput_fps"]
    if a.hourly_usd and fps:
        result["cost"] = {"hourly_usd": a.hourly_usd,
                          "usd_per_1000_frames": round(a.hourly_usd / 3600.0 * 1000.0 / fps, 6),
                          "usd_per_minute_of_30fps_video": round(a.hourly_usd / 3600.0 * 1800.0 / fps, 6)}
    text = json.dumps(result, indent=2)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
