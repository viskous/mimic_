# Mimic cloud service

Mimic's OpenCV 5 pose engine behind a small web API. Send it a video or a stream of frames, and it returns 33 body landmarks per frame. The same container builds on **AWS Graviton (arm64)** and on **x86 (amd64)**, so the two can be benchmarked against each other.

It uses the same engine as the Mimic Blender add-on (`webcam_mocap.py`): MediaPipe's person-detection and pose-landmark networks, run by OpenCV 5's own DNN module.

> **Status:** the service code is written and tested (22 tests under OpenCV 5.0.0). The Docker build and the AWS deployment have **not** been tested yet. See [DEPLOY.md](DEPLOY.md).

## What it does

| Endpoint | What it does |
|---|---|
| `GET /` | Web page: upload a video, see the skeleton drawn over it |
| `GET /health` | Status, limits, and a fingerprint of the machine and the OpenCV build |
| `POST /v1/pose` | One JPEG or PNG frame in the request body, 33 landmarks back |
| `POST /v1/video` | A video upload (multipart field `file`), every frame's landmarks plus timing statistics |

- **Tracking across frames.** Send the same `X-Session-Id` header with every frame of a stream. The server keeps a tracking engine per session, so the person detector only runs when tracking is lost.
- **Benchmark evidence.** `/health` and every video result include the CPU architecture, CPU features, thread count and OpenCV build details, so each number can be traced back to the setup that produced it.
- **Privacy.** Frames are processed in memory. Uploaded videos go to a temporary file that is deleted as soon as processing finishes. Nothing is stored.

## Quick start

### With Docker

```bash
docker build -t mimic-cloud .            # downloads the models and checks their SHA-256 checksums
docker run -p 8000:8000 mimic-cloud
```

Open `http://localhost:8000/` and upload a short clip.

### Without Docker

Needs Python 3.12 and internet access (the models download on the first request).

```bash
python -m venv .venv
source .venv/bin/activate                # Windows: .venv\Scripts\activate
pip install -r requirements.txt
MIMIC_MODEL_DIR=./models uvicorn app:app --port 8000
```

On Windows PowerShell, set the variable first with `$env:MIMIC_MODEL_DIR="./models"`.

## Calling the API

```bash
# Health and environment fingerprint
curl http://localhost:8000/health

# One frame (reuse the same session id for every frame of a stream)
curl -X POST --data-binary @frame.jpg -H "Content-Type: image/jpeg" \
     -H "X-Session-Id: demo" http://localhost:8000/v1/pose

# A whole video
curl -F "file=@clip.mp4" http://localhost:8000/v1/video -o result.json
```

If the server was started with `MIMIC_API_KEY`, add `-H "X-API-Key: <key>"` to the `/v1/` calls.

A `/v1/pose` reply looks like this (example values, shortened):

```json
{
  "session": "demo",
  "found": true,
  "landmarks": [[0.512, 0.183, -0.021, 0.998], "... 33 rows: x, y, z, visibility"],
  "world":     [[0.004, -0.612, -0.157],        "... 33 rows: x, y, z in metres"],
  "inference_ms": 38.5,
  "redetected": false,
  "frame": {"width": 640, "height": 480}
}
```

- **Landmark order** follows MediaPipe's 33-point body model (0 nose, 11 and 12 shoulders, 23 and 24 hips, 27 and 28 ankles, and so on).
- **`landmarks`:** x and y are fractions of the frame's width and height, z is relative depth, and visibility runs from 0 to 1.
- **`world`:** metres, centred between the hips, with y pointing down.
- **`redetected`:** `true` when the person detector had to run on this frame.

A `/v1/video` reply contains `video` (frame rate, size, frame count, and whether it was cut at the limit), `summary` (time per frame, throughput, CPU use, re-detect rate, frames with a person), `environment` (the fingerprint) and `frames` (time and landmarks for every frame).

## Configuration

Set these as environment variables (for example `docker run -e MIMIC_API_KEY=secret ...`).

| Variable | Default | Meaning |
|---|---|---|
| `MIMIC_MODEL` | `zoo` | `zoo` (OpenCV Zoo model) or `full` (MediaPipe Full model; also build with `--build-arg MIMIC_MODEL=full`) |
| `MIMIC_MODEL_DIR` | `/models` | Where the model files are kept |
| `MIMIC_API_KEY` | empty | If set, `/v1/` endpoints require a matching `X-API-Key` header |
| `MIMIC_MAX_UPLOAD_MB` | `50` | Largest video upload accepted |
| `MIMIC_MAX_FRAMES` | `1800` | Frames processed per video (about a minute at 30 fps) |
| `MIMIC_MAX_FRAME_MB` | `5` | Largest single frame accepted |
| `MIMIC_MAX_SIDE` | `1280` | Frames larger than this (in pixels) are shrunk first |
| `MIMIC_MAX_SESSIONS` | `8` | Live tracking sessions kept at once |
| `MIMIC_SESSION_TTL` | `60` | Seconds of silence before a session is dropped |
| `MIMIC_VIDEO_JOBS` | `1` | Videos processed at the same time |
| `MIMIC_BUSY_WAIT` | `30` | Seconds a video waits for a free slot before the server replies "busy" |

## Benchmarking

`bench.py` measures the core workload (decoding, preprocessing, both networks and post-processing) on a video and writes one JSON result: time per frame (mean, 50th, 95th and 99th percentile), throughput, average CPU cores busy, re-detect rate, optional cost per 1,000 frames, and the environment fingerprint.

```bash
python bench.py --video clip.mp4 --passes 3 --label my-laptop --out result.json
```

Run the same command, with the same clip, on every machine you want to compare. [DEPLOY.md](DEPLOY.md) shows how to do this on Graviton and x86 instances, and how COOL fits in.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

- **What the 22 tests cover:** every endpoint, the upload and frame limits, the API key, session handling, cleanup of uploads, and the benchmark script.
- **Real-model tests:** three tests send a real photo over HTTP through MediaPipe's real Full model under OpenCV 5. They download about 6 MB the first time, and skip automatically if there is no internet.
- **Stand-in detector:** the person detector is a stand-in in those tests, because its model file isn't always reachable from test machines.

## Files

| File | Purpose |
|---|---|
| `app.py` | The web service |
| `mimic_cv_pose.py` | The OpenCV 5 pose engine (identical to the one embedded in the Blender add-on; keep them in sync) |
| `bench.py` | Benchmark script |
| `static/index.html` | The upload page |
| `Dockerfile` | Container for Graviton and x86 |
| `requirements.txt`, `requirements-dev.txt` | Pinned dependencies |
| `tests/` | Test suite |
| `DEPLOY.md` | AWS deployment and benchmarking guide |

## Known limitations

- **Not yet built or run in Docker, or on AWS.** If the build reports a missing system library, add it to the Dockerfile's `apt-get` line.
- **The upload page has not been tried in a browser yet.** Its JavaScript has only been syntax-checked.
- **Browser webcam streaming needs HTTPS**, which this service does not set up by itself. The upload page works over plain HTTP.
- **One person per frame.** No hands or face.
- **COOL is not integrated yet.** [DEPLOY.md](DEPLOY.md) lists the planned steps.

## Credits

- [OpenCV](https://opencv.org) 5 (Apache 2.0).
- [OpenCV Zoo](https://github.com/opencv/opencv_zoo) (Apache 2.0): the person detector and pose landmark models, and the pre- and post-processing the engine adapts.
- [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache 2.0): the original pose models, including the optional Full model.

Part of **Mimic**, by Vishnu (team leader), Dakshita Singh, Tanmay Tyagi and Aditya Bora.
