# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Eye VLM is a production-ready medical AI pipeline for eye disease detection and clinical report generation from fundus photographs. It combines a Vision Transformer (ViT) classifier with a Vision Language Model (VLM) in two sequential stages.

**Goal:** Help doctors in under-resourced settings (e.g. Bangladesh) diagnose eye diseases quickly from fundus images, including deployment on edge devices with no internet.

## Architecture

### Two-Stage Pipeline
```
Fundus image → [SwinV2 ViT classifier] → top-3 calibrated priors
                                        ↓
                         [Qwen2.5-VL-3B + priors + ROIs] → clinical JSON report
```

**Stage 1 — ViT Disease Classifier** (`eye_vlm/classifier.py`)
- Model: `microsoft/swinv2-tiny-patch4-window16-256`, fine-tuned on 9 eye disease classes
- Temperature scaling calibrated on a **held-out calibration split** (not val — prevents data leakage)
- Published checkpoint: `Ken0965/eye_fundus_swinV2_tiny_ViT_model`

**Stage 2 — VLM Report Generator** (`eye_vlm/vlm.py`)
- Model: `Qwen/Qwen2.5-VL-3B-Instruct` fine-tuned with LoRA (r=16, lora_alpha=16, dropout=0.05)
- Input: fundus image + GradCAM ROI crops + top-3 priors from Stage 1
- Output: structured JSON validated by `EyeReport` Pydantic schema
- Published adapter: `Ken0965/Qwen-2.5-VL-3B-eye-fundus_V2`

**GradCAM ROI extraction** (`eye_vlm/gradcam.py`)
- SwinV2 attention maps via GradCAM → bounding boxes → 280×280 crops fed to VLM

## Commands

### Install
```bash
pip install -e ".[dev]"          # development
pip install -e ".[train]"        # training (adds unsloth, trl, bert-score)
pip install -e ".[edge]"         # edge deployment (adds onnxruntime, llama-cpp-python)
```

### Run Tests (no GPU required)
```bash
pytest tests/ -m "not gpu and not integration"    # fast unit tests
pytest tests/test_schemas.py -v                    # schema tests only
pytest tests/ --cov=eye_vlm                        # with coverage
```

### Lint & Type Check
```bash
ruff check eye_vlm/ tests/
mypy eye_vlm/
```

### Training (requires GPU + Kaggle/cloud dataset)
```bash
# Set dataset root
export EYE_DATA_ROOT=/path/to/dataset   # must contain train/ val/ test/ subdirs

# Train ViT classifier (saves calibration-fitted temp scaler too)
python scripts/train_vit.py [--push-to-hub]

# Fine-tune VLM (requires trained ViT)
python scripts/train_vlm.py [--push-to-hub]
```

### Inference
```bash
# Server GPU inference
python scripts/run_inference.py --image fundus.jpg [--json]

# Edge inference (no GPU, no internet)
python edge/run_edge.py --image fundus.jpg \
    --vit-model edge_models/vit_fundus_int8.onnx \
    --vlm-model edge_models/qwen_eye_q4km.gguf
```

### FastAPI Server
```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
# POST /predict  (multipart image upload, returns EyeReport JSON + GradCAM overlay)
# GET  /health
# GET  /metrics  (Prometheus)
```

### Docker
```bash
docker build -f app/Dockerfile -t eye-vlm-server .
docker run -p 8000:8000 -e EYE_API_KEY=secret eye-vlm-server

# ARM64 edge image (for Jetson / Raspberry Pi)
docker buildx build --platform linux/arm64 -f edge/Dockerfile.edge -t eye-vlm-edge .
```

### Edge Model Export
```bash
# Export SwinV2 → ONNX FP32 + INT8 (~11 MB)
python edge/export_onnx.py --output-dir edge_models

# Convert VLM adapter → GGUF Q4_K_M (~2 GB) for llama.cpp
python edge/quantize.py --llama-cpp-dir /path/to/llama.cpp
```

## Key Files

| File | Purpose |
|------|---------|
| `configs/default.yaml` | All hyperparameters, model IDs, paths — single source of truth |
| `eye_vlm/config.py` | Loads YAML + env var overrides; exposes `CLASSES`, `CAPTIONS`, etc. |
| `eye_vlm/schemas.py` | Pydantic `EyeReport` model; `parse_vlm_output()` with JSON extraction |
| `eye_vlm/pipeline.py` | End-to-end inference: validates image → ViT → GradCAM → VLM → EyeReport |
| `eye_vlm/classifier.py` | `TempScaling`, `fit_temperature()`, `get_topk_priors()`, training utils |
| `eye_vlm/gradcam.py` | `cam_boxes_from_image()`, `crop_and_resize_rois()`, `generate_rois()` |
| `eye_vlm/vlm.py` | `build_vlm_messages()`, `load_vlm()`, `generate_report_text()` |
| `eye_vlm/dataset.py` | `create_hf_dataset()` with calibration split; transform builders |
| `eye_vlm/utils.py` | `load_and_validate_image()`, `timer()`, `setup_logging()` |
| `app/main.py` | FastAPI server |
| `edge/run_edge.py` | Offline edge inference via ONNX + llama.cpp |
| `edge/export_onnx.py` | ONNX export + INT8 quantization |
| `edge/quantize.py` | LoRA merge + GGUF conversion |

## Disease Classes (9)

`Central Serous Chorioretinopathy`, `Diabetic Retinopathy`, `Disc Edema`, `Glaucoma`, `Healthy`, `Macular Scar`, `Myopia`, `Retinal Detachment`, `Retinitis Pigmentosa`

## Environment Variables

| Variable | Purpose |
|----------|---------|
| `EYE_DATA_ROOT` | Dataset root (must contain `train/`, `val/`, `test/` subdirs) |
| `EYE_OUTPUT_ROOT` | Where training outputs and checkpoints are saved |
| `EYE_API_KEY` | API key for server authentication (empty = no auth) |
| `HF_TOKEN` | HuggingFace token for model upload |

## Configuration

All hyperparameters and model IDs live in `configs/default.yaml`. Do not hardcode values in Python files — read from `eye_vlm.config` instead.

Notable defaults:
- **Calibration fraction:** 15% of train set held back for temperature scaling (not val — avoids data leakage)
- **VLM epochs:** 3 (up from original 1)
- **LoRA dropout:** 0.05 (up from 0 for regularization)
- **VLM temperature:** 0.1 / greedy decoding for clinical consistency
- **JSON retry:** 1 retry attempt on VLM parse failure; falls back to ViT-only report

## Dataset

- **Source:** Anwara Hamida Eye Hospital & BNS Zahrul Haque Eye Hospital (Bangladesh)
- **Size:** 5,335 original + 16,242 augmented = 21,577 total images
- **License:** Confirm with source hospitals before commercial deployment
- **Note:** Dataset description mentions Pterygium as a 10th class — verify whether images exist before adding as a class

## CI/CD

Three GitHub Actions workflows:
1. **`ci.yml`** — Runs on every push: lint (ruff), type-check (mypy), unit tests, security scan (bandit)
2. **`model-eval.yml`** — Runs on merge to main: evaluates ViT F1-macro (gate: ≥0.82) and per-class F1 (gate: ≥0.70 each), tags model on HuggingFace Hub
3. **`deploy.yml`** — Runs after model-eval passes: builds server + edge Docker images, exports ONNX/GGUF to S3, smoke-tests the deployed container

Required GitHub secrets: `HF_TOKEN`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`

## Medical Disclaimer

This system is a **clinical decision-support tool only**. All outputs must be reviewed and confirmed by a qualified ophthalmologist before clinical action.
