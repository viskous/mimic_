# Mimic cloud service. One image for both architectures:
#   Graviton (linux/arm64) and x86 (linux/amd64); build it natively on each machine.
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENCV_LOG_LEVEL=ERROR \
    MIMIC_MODEL_DIR=/models

RUN apt-get update \
 && apt-get install -y --no-install-recommends libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 1000 mimic \
 && mkdir -p /models && chown mimic:mimic /models

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY mimic_cv_pose.py app.py bench.py ./
COPY static ./static

# The pose models are downloaded here, once, and checked against pinned SHA-256 checksums
# (the build fails if a file does not match). Use --build-arg MIMIC_MODEL=full for MediaPipe's Full model.
ARG MIMIC_MODEL=zoo
ENV MIMIC_MODEL=${MIMIC_MODEL}
RUN python -c "import os, mimic_cv_pose as m; print(m.fetch_cv_models('/models', full=os.environ['MIMIC_MODEL']=='full'))" \
 && chown -R mimic:mimic /models

USER mimic
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

# One worker on purpose: OpenCV's DNN already uses every core for each inference.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
