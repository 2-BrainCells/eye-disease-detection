"""FastAPI server: /predict, /health, /metrics endpoints."""

from __future__ import annotations

import base64
import io
import logging
import os
import time
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Security, UploadFile
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from PIL import Image
from prometheus_client import Counter, Gauge, Histogram, generate_latest
from starlette.responses import Response

from eye_vlm import config, pipeline
from eye_vlm.gradcam import cam_boxes_from_image
from eye_vlm.schemas import InferenceResult
from eye_vlm.utils import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Eye VLM API",
    description="Fundus image analysis: disease classification + clinical report generation",
    version=config.__import__("eye_vlm").__version__,
)

# ── Auth ──────────────────────────────────────────────────────────────────────
_api_key_header = APIKeyHeader(name=config.api["api_key_header"], auto_error=False)
_VALID_KEY = os.getenv("EYE_API_KEY", "")


def require_api_key(key: str = Security(_api_key_header)) -> str:
    if not _VALID_KEY:
        # No key configured — open access (dev mode); log a warning once at startup
        return key or ""
    if not key or key != _VALID_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return key


# ── Prometheus metrics ────────────────────────────────────────────────────────
_predict_total   = Counter("eye_vlm_predict_total",   "Total predict calls")
_predict_errors  = Counter("eye_vlm_predict_errors",  "Failed predict calls")
_predict_latency = Histogram("eye_vlm_predict_latency_ms",
                             "Predict latency (ms)",
                             buckets=[100, 300, 500, 1000, 2000, 5000, 10000, 30000])
_class_counter   = Counter("eye_vlm_diagnosis_total", "Diagnoses by class",
                            labelnames=["diagnosis"])
_models_loaded   = Gauge("eye_vlm_models_loaded", "1 if models are loaded")


# ── Startup ───────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup_event() -> None:
    logger.info("Loading models at startup …")
    pipeline.load_models()
    _models_loaded.set(1)
    logger.info("Server ready.")


# ── /health ───────────────────────────────────────────────────────────────────
@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "model_version": config.models["model_version"],
        "vit_repo": config.models["vit_repo_id"],
        "vlm_repo": config.models["vlm_repo_id"],
        "uptime_s": round(time.time() - _startup_time, 1),
    }


_startup_time = time.time()


# ── /metrics (Prometheus) ─────────────────────────────────────────────────────
@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type="text/plain")


# ── /predict ──────────────────────────────────────────────────────────────────
_MAX_BYTES = config.api["max_image_bytes"]
_ALLOWED   = set(config.api["allowed_image_types"])


@app.post("/predict", response_model=None)
async def predict(
    image: UploadFile = File(...),
    _key: str = Depends(require_api_key),
) -> JSONResponse:
    _predict_total.inc()
    t0 = time.perf_counter()

    # Validate upload
    if image.content_type not in _ALLOWED:
        _predict_errors.inc()
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported image type '{image.content_type}'. Accepted: {sorted(_ALLOWED)}"
        )

    data = await image.read()
    if len(data) > _MAX_BYTES:
        _predict_errors.inc()
        raise HTTPException(status_code=413, detail="Image exceeds maximum size limit")

    # Verify the uploaded bytes are actually a valid image (not just Content-Type header)
    try:
        from PIL import Image as _PilCheck, UnidentifiedImageError
        _check = _PilCheck.open(io.BytesIO(data))
        _check.verify()
    except Exception:
        _predict_errors.inc()
        raise HTTPException(status_code=422, detail="Uploaded file is not a valid image")

    # Write to temp file with a UUID name (never trust user-supplied filename)
    import tempfile
    import uuid
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".jpg", prefix=f"eyevlm_{uuid.uuid4().hex}_",
            dir=tempfile.gettempdir(), delete=False
        ) as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        result: InferenceResult = pipeline.predict(tmp_path)
    except ValueError as e:
        _predict_errors.inc()
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        _predict_errors.inc()
        logger.exception("Unhandled inference error for image_id=%s",
                         getattr(result, "image_id", "unknown") if "result" in dir() else "unknown")
        raise HTTPException(status_code=500, detail="Internal inference error") from e
    finally:
        if tmp_path:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except Exception:
                logger.critical("Failed to delete temp file %s — manual cleanup required", tmp_path)

    elapsed_ms = (time.perf_counter() - t0) * 1000
    _predict_latency.observe(elapsed_ms)
    _class_counter.labels(diagnosis=result.report.diagnosis).inc()

    # Optionally attach GradCAM overlay as base64
    cam_b64: str | None = None
    try:
        pil_img = Image.open(io.BytesIO(data)).convert("RGB")
        vit = pipeline._get_vit("cpu")
        _, overlay = cam_boxes_from_image(
            pil_img, vit,
            target_class_idx=config.CLASS_TO_ID[result.report.diagnosis],
            device="cpu",
        )
        from PIL import Image as PilImage
        import numpy as np
        buf = io.BytesIO()
        PilImage.fromarray(overlay).save(buf, format="JPEG", quality=85)
        cam_b64 = base64.b64encode(buf.getvalue()).decode()
    except Exception:
        pass  # GradCAM overlay is best-effort

    return JSONResponse({
        "report": result.report.model_dump(),
        "priors": [p.model_dump() for p in result.priors],
        "model_version": result.model_version,
        "latency_ms": round(elapsed_ms, 1),
        "image_id": result.image_id,
        "gradcam_overlay_jpeg_b64": cam_b64,
        "disclaimer": (
            "This output is a clinical decision-support tool only. "
            "Final diagnosis must be confirmed by a qualified ophthalmologist."
        ),
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=config.api["host"],
        port=config.api["port"],
        workers=config.api["workers"],
    )
