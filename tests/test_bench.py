import json
import sys

import bench
from fakes import FakeEngine


def test_run_counts_frames_and_reports_percentiles(video_path):
    r = bench.run(video_path, FakeEngine, passes=2, warmup=2)
    assert r["frames_measured"] == 2 * (20 - 2)
    assert r["throughput_fps"] > 0 and r["avg_cpu_cores_busy"] >= 0
    assert r["inference_ms"]["p99"] >= r["inference_ms"]["p50"] >= 0
    assert r["frames_with_person_pct"] == 100.0
    assert r["redetect_pct"] == 0.0          # the fake runs its detector on frame 0 only, which is a warm-up frame


def test_cli_writes_a_result_with_cost(video_path, tmp_path, monkeypatch):
    out = tmp_path / "r.json"
    monkeypatch.setattr(bench.M, "fetch_cv_models", lambda *a, **k: ("det", "pose"))
    monkeypatch.setattr(bench.M, "CvPoseEngine", lambda *a, **k: FakeEngine())
    monkeypatch.setattr(sys, "argv", ["bench.py", "--video", video_path, "--passes", "1", "--warmup", "1",
                                      "--hourly-usd", "0.07", "--label", "unit-test", "--out", str(out)])
    bench.main()
    j = json.loads(out.read_text())
    assert j["label"] == "unit-test" and j["environment"]["opencv"].startswith("5.")
    fps = j["results"]["throughput_fps"]
    assert j["cost"]["usd_per_1000_frames"] == round(0.07 / 3600 * 1000 / fps, 6)
