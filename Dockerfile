# upgrade: skip
FROM python:3.13-slim

# upgrade: pypi kokoro-onnx
ARG KOKORO_ONNX_VERSION=0.6.1
# upgrade: pypi onnxruntime
ARG ONNXRUNTIME_VERSION=1.32.0
# upgrade: pypi starlette
ARG STARLETTE_VERSION=1.10.0
# upgrade: pypi uvicorn
ARG UVICORN_VERSION=0.57.0
# upgrade: pypi soundfile
ARG SOUNDFILE_VERSION=0.14.0

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PORT=8080
WORKDIR /app

RUN pip install --no-cache-dir \
      "kokoro-onnx==$KOKORO_ONNX_VERSION" "onnxruntime==$ONNXRUNTIME_VERSION" \
      "starlette==$STARLETTE_VERSION" "uvicorn==$UVICORN_VERSION" "soundfile==$SOUNDFILE_VERSION"

# The Kokoro-82M v1.0 model (Apache-2.0) as ONNX, from kokoro-onnx's release, in two
# precisions: 8-bit for small services, full for services with 2 GB or more. Baked in,
# so a deploy never waits on a download and never fails on one.
# The folder is made first: ADD --chmod would give a folder it creates the files' mode.
RUN mkdir -p /app/models
ADD --chmod=644 --checksum=sha256:6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb \
    https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx /app/models/
ADD --chmod=644 --checksum=sha256:7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5 \
    https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx /app/models/
ADD --chmod=644 --checksum=sha256:bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d \
    https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin /app/models/

COPY server.py index.html /app/
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8080
CMD ["python", "/app/server.py"]
