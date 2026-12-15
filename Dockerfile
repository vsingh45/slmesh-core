# SLMesh core as SLMesh Guard's detection engine (`slmesh guard`), with the model inside, so it runs offline.
#
# The weights are not in the repo. Give the build a folder holding model.onnx, tokenizer.json and guard_version.txt
# (research/guard/export_onnx.py makes it). The same three files in a `tools` subfolder add a second model for tool calls:
#
#   docker build --build-context model=/path/to/onnx -t slmesh-core .
#   docker run -p 8000:8000 -e SLMESH_SERVICE_TOKEN=... slmesh-core
#
# CPU by default. For an NVIDIA GPU add --build-arg ONNXRUNTIME=onnxruntime-gpu and run with --gpus all (untested; it also
# needs the CUDA libraries that onnxruntime-gpu expects).
FROM python:3.11-slim

ARG ONNXRUNTIME=onnxruntime
RUN pip install --no-cache-dir "pyyaml>=6" "numpy>=1.24" "${ONNXRUNTIME}==1.*" "tokenizers==0.22.*"

WORKDIR /app
COPY slmesh ./slmesh
COPY --from=model . /model/

RUN useradd --system --no-create-home slmesh
USER slmesh
ENV PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8000/v1/health', timeout=2)"]
CMD ["python", "-m", "slmesh.cli", "guard", "--host", "0.0.0.0", "--port", "8000", "--model", "/model"]
