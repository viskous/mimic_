# Deploying the Mimic cloud service on AWS

This service runs Mimic's OpenCV 5 pose engine behind a small web API, in a container that builds the same way on **AWS Graviton (arm64)** and on **x86 (amd64)**.

| Endpoint | What it does |
|---|---|
| `GET /` | Web page: upload a video, see the skeleton drawn over it |
| `GET /health` | Status plus a fingerprint of the machine and the OpenCV build (use it as benchmark evidence) |
| `POST /v1/pose` | One JPEG frame in the body, 33 landmarks back. Send the same `X-Session-Id` header on every frame of a stream |
| `POST /v1/video` | Upload a video (multipart field `file`), get every frame's landmarks plus timing statistics |

If `MIMIC_API_KEY` is set, `/v1/*` needs an `X-API-Key` header. Uploads are written to a temporary file and deleted straight away; nothing is stored.

## Status: what has and has not been tested

- Tested: the service code, limits, sessions, uploads, the benchmark script, and the real MediaPipe Full model through the HTTP API under OpenCV 5.0.0 (`pytest`, see below).
- **Not yet tested: the Dockerfile build, and everything on AWS.** If `docker build` or `import cv2` complains about a missing system library, install the library it names in the Dockerfile's `apt-get` line.
- The web page's JavaScript has been syntax-checked but not run in a browser yet.

## 1. Before you start

1. An AWS account, and the region you will use for everything (pick one close to you).
2. **A billing alert.** In the AWS console open **Billing > Budgets** and create a budget with an email alert at a small amount (for example $10). Do this first.
3. Decide your test clip: a 10 to 30 second video of one person, whole body in frame. Use the same clip on every machine you compare.

## 2. Launch a Graviton instance

In **EC2 > Launch instance**:

- **Name:** `mimic-graviton`
- **AMI:** Amazon Linux 2023, architecture **64-bit (Arm)**
- **Instance type:** `c7g.large` (2 vCPUs). Use the same size on every machine you compare.
- **Key pair:** create one and keep the `.pem` file safe.
- **Network, security group:** allow **SSH (22) from My IP**, and add **Custom TCP 80 from Anywhere** if judges need to reach it (use My IP while testing).
- **Storage:** 20 GB.

Launch it and note the **public IPv4 address**.

## 3. Install Docker and run the service

```bash
ssh -i mimic.pem ec2-user@<public-ip>

sudo dnf install -y docker git
sudo systemctl enable --now docker
sudo usermod -aG docker ec2-user
exit                                  # log in again so the docker group applies
```

Copy this folder to the instance (`git clone <your repo>`, or `scp -r mimic-cloud-alt ec2-user@<ip>:`), then:

```bash
cd mimic-cloud-alt
docker build -t mimic-cloud .         # downloads the models and checks their SHA-256; a few minutes
docker run -d --name mimic --restart unless-stopped -p 80:8000 \
  -e MIMIC_API_KEY=choose-a-secret mimic-cloud
curl http://localhost/health
```

In the `/health` reply, `"machine": "aarch64"` confirms you are on Graviton, and `"opencv": "5.0.0"` confirms OpenCV 5.

From your own computer, open `http://<public-ip>/`, choose a clip, enter the key and click Analyze.

Options (environment variables on `docker run`): `MIMIC_MODEL=full` uses MediaPipe's Full model (also build with `--build-arg MIMIC_MODEL=full`), `MIMIC_MAX_UPLOAD_MB`, `MIMIC_MAX_FRAMES`, `MIMIC_VIDEO_JOBS`.

## 4. Benchmark

The benchmark runs the same code path as the service and writes one JSON file. Run it on the Graviton instance, then repeat on an x86 instance of the same size (for example `c7i.large`, Amazon Linux 2023 **x86_64**, same steps as above) with the **same clip**.

```bash
mkdir -p results
docker run --rm -v $PWD/clip.mp4:/clip.mp4:ro -v $PWD/results:/results mimic-cloud \
  python bench.py --video /clip.mp4 --passes 3 \
  --label graviton-c7g.large-standard-opencv --hourly-usd <price> --out /results/graviton-standard.json
```

- `<price>` is the on-demand price per hour of that instance in your region. Look it up on the EC2 pricing page; it is only used to turn speed into cost.
- The result holds time per frame (mean, 50th, 95th and 99th percentile), throughput, average CPU cores busy, how often the detector re-ran, the cost per 1,000 frames, and a fingerprint of the CPU and the OpenCV build.
- Run every setup at least 3 times and report the average. Keep the JSON files; they are your evidence.
- To test scaling, add `--threads 1`, `--threads 2` and so on.

## 5. COOL (Cloud-Optimized OpenCV Library)

**Not done yet.** The steps below are a plan; they need COOL's own documentation from its AWS Marketplace page.

1. Subscribe to COOL in AWS Marketplace and follow its install instructions for Graviton.
2. Make a copy of the Dockerfile (`Dockerfile.cool`) that installs COOL's OpenCV in place of `opencv-python-headless`. Everything else stays the same.
3. Build it on the Graviton instance, start it, and check `/health`: `opencv`, `opencv_module` and `opencv_build` must show the COOL build, which is the proof that COOL is running the workload.
4. Run the exact benchmark command from step 4 with a new `--label`, on the same instance type and the same clip.
5. Compare against the standard-OpenCV Graviton result and the x86 result.

## 6. HTTPS

Browsers only allow webcam access on HTTPS pages, so live-camera streaming from a browser needs HTTPS. The upload page works fine over plain HTTP. For HTTPS, put an Application Load Balancer or CloudFront with an AWS Certificate Manager certificate in front of the instance (this needs a domain name).

## 7. Security and cost

- Keep `MIMIC_API_KEY` set on anything public. Without it, anyone who finds the address can use your compute.
- Limit the security group to the addresses that need access whenever you can.
- The service never stores uploads, but the instance's network traffic is still your responsibility.
- **Stop instances when you are not benchmarking.** Terminate them when you are done, release any Elastic IP addresses, delete leftover volumes, and check the Billing page.

## Development

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest                                                   # network tests download a model and a photo, and skip if offline
uvicorn app:app --reload                                 # needs the models in /models (or set MIMIC_MODEL_DIR)
```
