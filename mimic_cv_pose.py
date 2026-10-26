"""Mimic: OpenCV DNN pose engine. Shared by the Blender add-on and the cloud service.
Needs only numpy and OpenCV (pinned: opencv-python-headless==5.0.0.93)."""
import hashlib
import io
import json
import math
import os
import time
import urllib.request
import zipfile

# ==== BEGIN OPENCV DNN BACKEND (no Blender code in this block; reused by the cloud service) ====
# Runs MediaPipe's person-detection + pose-landmark networks (ONNX, converted by the OpenCV Zoo,
# Apache-2.0) through OpenCV's own DNN module instead of MediaPipe's runtime.
# Pre/post-processing follows opencv_zoo/models/pose_estimation_mediapipe and person_detection_mediapipe.
CV_PINNED_VERSION = "5.0.0.93"
CV_ZOO_COMMIT = "48b10fa505aeb51fbd127fc60a5c660040e823b7"
CV_MODELS = {  # key: (path inside the zoo repo, sha256, size in bytes)
    "det": ("person_detection_mediapipe/person_detection_mediapipe_2023mar.onnx",
            "47fd5599d6fa17608f03e0eb0ae230baa6e597d7e8a2c8199fe00abea55a701f", 11990159),
    "pose": ("pose_estimation_mediapipe/pose_estimation_mediapipe_2023mar.onnx",
             "9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f", 5557238),
}

# MediaPipe's own "Full" landmark model (the one its runtime uses), read straight out of the pinned
# MediaPipe wheel on PyPI with HTTP range requests (about 6 MB instead of the whole 36 MB wheel).
CV_FULL_MODEL = {
    "wheel": "https://files.pythonhosted.org/packages/9f/99/5da7ae7f7e25847383bc2fe5a9adc7ce150dd371682f486c0666b407cad7/mediapipe-0.10.21-cp312-cp312-manylinux_2_28_x86_64.whl",
    "member": "mediapipe/modules/pose_landmark/pose_landmark_full.tflite",
    "sha256": "e9a5c5cb17f736fafd4c2ec1da3b3d331d6edbe8a0d32395855aeb2cdfd64b9f",
    "size": 6440512,
}


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file via HTTP Range requests, so zipfile can pull one member."""

    def __init__(self, url, timeout=60):
        self.url, self.timeout, self.pos = url, timeout, 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mimic"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            self.size = int(r.headers["Content-Length"])
            if r.headers.get("Accept-Ranges", "").lower() != "bytes":
                raise OSError("server does not support range requests")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": "Mimic"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            if r.status != 206:
                raise OSError("range request ignored by server")
            data = r.read()
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def _sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_raw(rel):
    url = f"https://github.com/opencv/opencv_zoo/raw/{CV_ZOO_COMMIT}/models/{rel}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Mimic)"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def _fetch_lfs(rel, sha, size):
    req = urllib.request.Request(
        "https://github.com/opencv/opencv_zoo.git/info/lfs/objects/batch",
        data=json.dumps({"operation": "download", "transfers": ["basic"],
                         "objects": [{"oid": sha, "size": size}]}).encode(),
        headers={"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"})
    href = json.load(urllib.request.urlopen(req, timeout=30))["objects"][0]["actions"]["download"]["href"]
    with urllib.request.urlopen(href, timeout=120) as r:
        return r.read()


def _fetch_full_from_wheel():
    with zipfile.ZipFile(HttpRangeFile(CV_FULL_MODEL["wheel"])) as z:
        return z.read(CV_FULL_MODEL["member"])


def _save_verified(dest, sha, fetchers):
    """Keep dest if it already matches sha; otherwise try each fetcher until one returns matching bytes."""
    if os.path.exists(dest) and _sha256_of(dest) == sha:
        return dest
    errors = []
    for fetch in fetchers:
        try:
            blob = fetch()
            if hashlib.sha256(blob).hexdigest() == sha:
                with open(dest + ".part", "wb") as f:
                    f.write(blob)
                os.replace(dest + ".part", dest)
                return dest
            errors.append("downloaded file failed its checksum")
        except Exception as e:
            errors.append(str(e))
    raise RuntimeError(f"Couldn't get {os.path.basename(dest)} ({'; '.join(errors)})")


def fetch_cv_models(folder, full=True, local_mediapipe_dir=None):
    """Return (detector_path, landmark_path), downloading and checksum-verifying anything missing.
    full=True uses MediaPipe's Full landmark model (TFLite); full=False uses the OpenCV Zoo ONNX model."""
    paths = {}
    for key, (rel, sha, size) in CV_MODELS.items():
        if key == "pose" and full:
            continue
        paths[key] = _save_verified(os.path.join(folder, os.path.basename(rel)), sha,
                                    [lambda rel=rel: _fetch_raw(rel), lambda rel=rel, sha=sha, size=size: _fetch_lfs(rel, sha, size)])
    if full:
        fetchers = []
        if local_mediapipe_dir:                      # an installed MediaPipe usually ships the same file
            local = os.path.join(local_mediapipe_dir, "modules", "pose_landmark", "pose_landmark_full.tflite")
            fetchers.append(lambda: open(local, "rb").read())
        fetchers.append(_fetch_full_from_wheel)
        paths["pose"] = _save_verified(os.path.join(folder, "pose_landmark_full.tflite"), CV_FULL_MODEL["sha256"], fetchers)
    return paths["det"], paths["pose"]


class _ArrayOneEuro:
    """One Euro filter over a whole numpy array. value_scale makes speed relative to body size, as MediaPipe does."""

    def __init__(self, np, min_cutoff, beta, d_cutoff=1.0):
        self.np, self.min_cutoff, self.beta, self.d_cutoff = np, min_cutoff, beta, d_cutoff
        self.x = None

    def reset(self):
        self.x = None

    @staticmethod
    def _alpha(cutoff, dt):
        return 1.0 / (1.0 + (1.0 / (2 * math.pi * cutoff)) / dt)

    def __call__(self, x, t, value_scale=1.0):
        np = self.np
        if self.x is None or self.x.shape != x.shape:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) * value_scale / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        a = self._alpha(self.min_cutoff + self.beta * np.abs(self.dx), dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x.copy()


def cv_ssd_anchors():
    """The 2254 fixed SSD anchor centres of MediaPipe's pose detector (generated, not stored)."""
    strides, min_s, max_s, size = [8, 16, 32, 32, 32], 0.1484375, 0.75, 224
    n, out, layer = len(strides), [], 0
    while layer < n:
        per_cell, last = 0, layer
        while last < n and strides[last] == strides[layer]:
            per_cell += 2  # one anchor at this layer's scale, one interpolated to the next scale
            last += 1
        fm = math.ceil(size / strides[layer])
        for y in range(fm):
            for x in range(fm):
                out.extend([((x + 0.5) / fm, (y + 0.5) / fm)] * per_cell)
        layer = last
    return out


class CvLandmark:
    __slots__ = ("x", "y", "z", "visibility")

    def __init__(self, x, y, z, visibility):
        self.x, self.y, self.z, self.visibility = float(x), float(y), float(z), float(visibility)


class CvResult:
    """Same shape as MediaPipe's PoseLandmarkerResult, so the rest of the add-on needs no changes."""

    def __init__(self, landmarks=None, world=None):
        self.pose_landmarks = [landmarks] if landmarks else []
        self.pose_world_landmarks = [world] if world else []


class CvPoseEngine:
    DET_SIZE = 224
    POSE_SIZE = 256

    def __init__(self, det_path, pose_path, conf=0.5, roi_scale=1.25, smooth=True):
        import cv2
        import numpy
        self.cv, self.np = cv2, numpy
        self.det = cv2.dnn.readNet(det_path)
        self.pose_nchw = pose_path.lower().endswith(".tflite")
        if self.pose_nchw:
            if not hasattr(cv2.dnn, "readNetFromTFLite"):
                raise RuntimeError(f"OpenCV {cv2.__version__} can't read TFLite models; use the Zoo model instead")
            classic = getattr(cv2.dnn, "ENGINE_CLASSIC", None)
            self.pose = (cv2.dnn.readNetFromTFLite(pose_path, classic) if classic is not None
                         else cv2.dnn.readNetFromTFLite(pose_path))
        else:
            self.pose = cv2.dnn.readNet(pose_path)
        self.model_name = "MediaPipe Full" if self.pose_nchw else "OpenCV Zoo"
        for net in (self.det, self.pose):
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.anchors = numpy.array(cv_ssd_anchors(), dtype=numpy.float64)
        self.conf, self.roi_scale = conf, roi_scale
        self.score_thr, self.nms_thr = 0.5, 0.3
        self.tracked = None          # person row carried over from the previous frame
        self.det_ms = self.pose_ms = 0.0
        self.ran_detector = False
        # MediaPipe's default smoothing (pose_landmark_filtering graph): landmarks, world landmarks,
        # the two auxiliary points that place next frame's crop, and visibility.
        self.smooth = smooth
        self.f_lm = _ArrayOneEuro(numpy, 0.05, 80.0)
        self.f_world = _ArrayOneEuro(numpy, 0.1, 40.0)
        self.f_aux = _ArrayOneEuro(numpy, 0.01, 10.0)
        self.vis = None
        self.frames_run = self.detector_runs = 0

    # -- plumbing -----------------------------------------------------------
    def _run(self, net, blob):
        net.setInput(blob)
        return net.forward(net.getUnconnectedOutLayersNames())

    def _pick(self, outs, size):
        """Find a network output by how many values it holds, so output order never matters."""
        for o in outs:
            if o.size == size:
                return self.np.asarray(o)
        raise RuntimeError(f"No model output with {size} values; got sizes {[o.size for o in outs]}")

    # -- stage 1: find the person (only when we are not already tracking one) ----------------
    def _detect(self, bgr):
        cv, np = self.cv, self.np
        h, w = bgr.shape[:2]
        S = self.DET_SIZE
        img = (cv.cvtColor(bgr, cv.COLOR_BGR2RGB).astype(np.float32) / 255.0 - 0.5) * 2
        ratio = min(S / h, S / w)
        nh, nw = int(h * ratio), int(w * ratio)
        pad = np.zeros(2)
        if (h, w) != (S, S):
            img = cv.resize(img, (nw, nh))
            pad_w, pad_h = S - nw, S - nh
            left, top = pad_w // 2, pad_h // 2
            img = cv.copyMakeBorder(img, top, pad_h - top, left, pad_w - left, cv.BORDER_CONSTANT, None, (0, 0, 0))
            pad = np.array([left, top], dtype=np.float64) / ratio
        outs = self._run(self.det, np.transpose(img, (2, 0, 1))[np.newaxis].astype(np.float32))

        A = len(self.anchors)
        raw = self._pick(outs, A * 12).reshape(A, 12).astype(np.float64)
        score = self._pick(outs, A).reshape(A).astype(np.float64)
        score = 1.0 / (1.0 + np.exp(-np.clip(score, -100, 100)))
        keep = np.where(score > self.score_thr)[0]
        if len(keep) == 0:
            return None
        scale = max(h, w)
        anc = self.anchors[keep]
        c = raw[keep, :2] / S
        wh = raw[keep, 2:4] / S
        xy1 = (c - wh / 2 + anc) * scale - pad
        xy2 = (c + wh / 2 + anc) * scale - pad
        rects = np.concatenate([xy1, xy2 - xy1], axis=1).astype(np.float32)   # x, y, w, h for NMS
        idx = cv.dnn.NMSBoxes(rects, score[keep].astype(np.float32), self.score_thr, self.nms_thr, top_k=5000)
        idx = np.array(idx).reshape(-1)
        if len(idx) == 0:
            return None
        best = idx[int(np.argmax(score[keep][idx]))]
        kp = (raw[keep][best, 4:].reshape(4, 2) / S + anc[best]) * scale - pad
        return np.concatenate([xy1[best], xy2[best], kp.reshape(-1), [score[keep][best]]])

    # -- stage 2: landmarks inside a rotated crop around the person ----------------------------
    def _pose_preprocess(self, image, person):
        cv, np = self.cv, self.np
        h, w = image.shape[:2]
        S = self.POSE_SIZE
        kp = person[4:12].reshape(-1, 2).astype(np.float64)
        hip, full = kp[0].copy(), kp[1].copy()
        dist = float(np.linalg.norm(hip - full))
        if not np.isfinite(dist) or dist < 4:
            return None
        half = dist * self.roi_scale
        if half > 2 * max(h, w):                         # an ROI far bigger than the frame means tracking has drifted
            return None
        full_bbox = np.array([hip - half, hip + half]).astype(np.int32)
        box = full_bbox.copy()
        box[:, 0] = np.clip(box[:, 0], 0, w)
        box[:, 1] = np.clip(box[:, 1], 0, h)
        if box[1][0] <= box[0][0] or box[1][1] <= box[0][1]:
            return None                                    # person is entirely outside the frame
        crop = image[box[0][1]:box[1][1], box[0][0]:box[1][0], :]
        left, top = box[0] - full_bbox[0]
        right, bottom = full_bbox[1] - box[1]
        crop = cv.copyMakeBorder(crop, int(top), int(bottom), int(left), int(right), cv.BORDER_CONSTANT, None, (0, 0, 0))
        pad_bias = full_bbox[0].astype(np.int32)
        hip -= pad_bias
        full -= pad_bias
        radians = np.pi / 2 - np.arctan2(-(full[1] - hip[1]), full[0] - hip[0])
        radians = radians - 2 * np.pi * np.floor((radians + np.pi) / (2 * np.pi))
        angle = float(np.rad2deg(radians))
        rot = cv.getRotationMatrix2D((float(hip[0]), float(hip[1])), angle, 1.0)
        rotated = cv.warpAffine(crop, rot, (crop.shape[1], crop.shape[0]))
        blob = cv.resize(rotated, (S, S), interpolation=cv.INTER_AREA).astype(np.float32)
        blob = cv.cvtColor(blob, cv.COLOR_BGR2RGB) / 255.0
        rbox = np.array([[0, 0], [crop.shape[1], crop.shape[0]]], dtype=np.int32)
        return blob[np.newaxis].astype(np.float32), rbox, angle, rot, pad_bias

    def _pose(self, image, person):
        np, cv = self.np, self.cv
        pre = self._pose_preprocess(image, person.copy())    # copy: the reference code edits it in place
        if pre is None:
            return None
        blob, rbox, angle, rot, pad_bias = pre
        if self.pose_nchw:
            blob = np.ascontiguousarray(np.transpose(blob, (0, 3, 1, 2)))
        outs = self._run(self.pose, blob)
        conf = float(self._pick(outs, 1).reshape(-1)[0])
        if conf < self.conf:
            return None
        S = self.POSE_SIZE
        lm = self._pick(outs, 39 * 5).reshape(-1, 5).astype(np.float64)
        wl = self._pick(outs, 39 * 3).reshape(-1, 3).astype(np.float64)
        lm[:, 3:] = 1.0 / (1.0 + np.exp(-lm[:, 3:]))         # visibility and presence are logits

        scale_factor = (rbox[1] - rbox[0]) / S
        lm[:, :2] = (lm[:, :2] - S / 2) * scale_factor
        lm[:, 2] = lm[:, 2] * max(scale_factor)
        back = cv.getRotationMatrix2D((0, 0), angle, 1.0)
        rotated_xy = np.dot(lm[:, :2], back[:, :2])
        world = np.c_[np.dot(wl[:, :2], back[:, :2]), wl[:, 2]]

        comp = np.array([[rot[0][0], rot[1][0]], [rot[0][1], rot[1][1]]])
        trans = np.array([rot[0][2], rot[1][2]])
        inv = np.c_[comp, np.array([-np.dot(comp[0], trans), -np.dot(comp[1], trans)])]
        centre = np.append(np.sum(rbox, axis=0) / 2, 1)
        original_centre = np.array([np.dot(centre, inv[0]), np.dot(centre, inv[1])])
        lm[:, :2] = rotated_xy + original_centre + pad_bias
        return lm, world, conf, float(max(rbox[1] - rbox[0]))

    # -- public ----------------------------------------------------------------------------------
    def _reset_filters(self):
        for f in (self.f_lm, self.f_world, self.f_aux):
            f.reset()
        self.vis = None

    def infer(self, bgr, t=None):
        """One BGR frame in, a CvResult (33 screen + 33 world landmarks) out. Empty result if no one is found."""
        np = self.np
        t0 = time.perf_counter()
        t = t0 if t is None else t
        h, w = bgr.shape[:2]
        self.ran_detector = False
        self.det_ms = 0.0
        out = None
        if self.tracked is not None:                         # follow the person from the last frame
            out = self._pose(bgr, self.tracked)
        if out is None:                                      # lost, or first frame: run the detector
            t1 = time.perf_counter()
            person = self._detect(bgr)
            self.det_ms = (time.perf_counter() - t1) * 1000
            self.ran_detector = True
            out = self._pose(bgr, person) if person is not None else None
        self.pose_ms = (time.perf_counter() - t0) * 1000 - self.det_ms
        self.frames_run += 1
        self.detector_runs += self.ran_detector
        if out is None:
            self.tracked = None
            self._reset_filters()
            return CvResult()
        lm, world, conf, crop_px = out
        if self.smooth:
            if self.ran_detector:                            # a new acquisition: don't smooth across the jump
                self._reset_filters()
            scale = 1.0 / max(crop_px, 1.0)
            lm[:33, :3] = self.f_lm(lm[:33, :3], t, scale)
            lm[33:35, :2] = self.f_aux(lm[33:35, :2], t, scale)
            world = self.f_world(world, t)
            self.vis = lm[:33, 3].copy() if self.vis is None else 0.1 * lm[:33, 3] + 0.9 * self.vis
            lm[:33, 3] = self.vis
        nxt = np.concatenate([[0, 0, 0, 0], lm[33, :2], lm[34, :2], [0, 0, 0, 0], [conf]])  # aux points 33/34 = hip centre + scale point
        self.tracked = nxt if np.all(np.isfinite(nxt)) else None
        screen = [CvLandmark(lm[i, 0] / w, lm[i, 1] / h, lm[i, 2] / w, lm[i, 3]) for i in range(33)]
        metres = [CvLandmark(world[i, 0], world[i, 1], world[i, 2], lm[i, 3]) for i in range(33)]
        return CvResult(screen, metres)

    def selftest(self):
        """Run both networks once on blank input and describe what comes out (for the Test button)."""
        np = self.np
        lines = [f"OpenCV {self.cv.__version__}, numpy {np.__version__}"]
        d = self._run(self.det, np.zeros((1, 3, self.DET_SIZE, self.DET_SIZE), np.float32))
        A = len(self.anchors)
        lines.append(f"Detector outputs {[tuple(o.shape) for o in d]} (expect {A} anchors)")
        self._pick(d, A * 12), self._pick(d, A)
        shape = (1, 3, self.POSE_SIZE, self.POSE_SIZE) if self.pose_nchw else (1, self.POSE_SIZE, self.POSE_SIZE, 3)
        p = self._run(self.pose, np.zeros(shape, np.float32))
        lines.append(f"Landmark model: {self.model_name}. Outputs {[tuple(o.shape) for o in p]}")
        for size in (195, 1, 117):
            self._pick(p, size)
        lines.append("Both networks loaded and produced the expected outputs.")
        return lines
# ==== END OPENCV DNN BACKEND ====
