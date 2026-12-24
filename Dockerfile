# The simulator, the experiments and the live dashboard (CPU only). The vLLM plug-in needs a CUDA GPU
# and vLLM's own image instead (see docs/VLLM.md).
#
#   docker build -t kv-cache-manager .
#   docker run --rm -p 127.0.0.1:8000:8000 kv-cache-manager             # live dashboard on http://localhost:8000 (no login: this machine only)
#   docker run --rm kv-cache-manager python -m src.demo --help          # any other entry point
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1
# The core needs only the standard library; the dashboard needs FastAPI and uvicorn (the "live" extra).
RUN pip install --no-cache-dir "fastapi>=0.100" "uvicorn>=0.23"

COPY pyproject.toml README.md ./
COPY src ./src
COPY data/real ./data/real
COPY results/gpu ./results/gpu

EXPOSE 8000
CMD ["python", "-m", "src.live", "--host", "0.0.0.0", "--port", "8000"]
