FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-dev python3-pip \
        libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3.11 /usr/local/bin/python

WORKDIR /app

# Install Python dependencies first (layer-cached)
COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[train]"

# Copy source
COPY eye_vlm/ ./eye_vlm/
COPY app/     ./app/
COPY configs/ ./configs/
COPY scripts/ ./scripts/

# Non-root user
RUN useradd -m eyevlm && chown -R eyevlm:eyevlm /app
USER eyevlm

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["python", "-m", "uvicorn", "app.main:app", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
