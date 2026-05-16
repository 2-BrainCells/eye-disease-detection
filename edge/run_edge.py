"""Fully offline edge inference: ONNX ViT + llama.cpp VLM.

No internet required after initial model download.
Tested targets: Jetson Orin Nano (8 GB), Raspberry Pi 5 (8 GB), x86 laptop (CPU).

Usage:
    python edge/run_edge.py \
        --image /path/to/fundus.jpg \
        --vit-model edge_models/vit_fundus_int8.onnx \
        --vlm-model edge_models/qwen_eye_q4km.gguf
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from eye_vlm import config
from eye_vlm.schemas import EyeReport, parse_vlm_output
from eye_vlm.utils import load_and_validate_image, setup_logging

setup_logging(level="WARNING")
logger = logging.getLogger(__name__)

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_SIZE = config.vit_training["image_size"]


# ── ONNX ViT ──────────────────────────────────────────────────────────────────

def _preprocess(image: Image.Image) -> np.ndarray:
    img = image.convert("RGB").resize((_SIZE, _SIZE), Image.BICUBIC)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - _MEAN) / _STD
    return arr.transpose(2, 0, 1)[np.newaxis, ...]  # (1, 3, H, W)


def run_onnx_vit(
    session,
    image: Image.Image,
    top_k: int = 3,
) -> list[dict]:
    inp = _preprocess(image)
    [logits] = session.run(["logits"], {"pixel_values": inp})
    probs = _softmax(logits[0])
    top_idx = np.argsort(probs)[::-1][:top_k]
    return [
        {"class_name": config.ID_TO_CLASS[int(i)], "probability": float(probs[i]), "rank": r + 1}
        for r, i in enumerate(top_idx)
    ]


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


# ── llama.cpp VLM ─────────────────────────────────────────────────────────────

_INSTRUCTION = (
    "You are an expert ophthalmologist. "
    "Classify this fundus image into one of: "
    + ", ".join(config.CLASSES)
    + ". Output ONLY a JSON object with keys: "
    "diagnosis, findings, affected_regions, disease_features, key_observations."
)


def run_llama_vlm(
    llm,
    image: Image.Image,
    priors: list[dict],
) -> str:
    prior_str = "\n".join(
        f"  {p['rank']}. {p['class_name']} ({p['probability']:.1%})" for p in priors
    )
    prompt = (
        f"<|im_start|>user\n"
        f"{_INSTRUCTION}\n\n"
        f"Calibrated priors:\n{prior_str}\n\n"
        f"[Image provided above]\n"
        f"<|im_end|>\n<|im_start|>assistant\n"
    )

    inf = config.inference
    response = llm(
        prompt,
        max_tokens=inf["vlm_max_new_tokens"],
        temperature=inf["vlm_temperature"],
        repeat_penalty=inf["vlm_repetition_penalty"],
        stop=["<|im_end|>"],
    )
    return response["choices"][0]["text"].strip()


# ── Main edge pipeline ─────────────────────────────────────────────────────────

def predict_edge(
    image_path: str | Path,
    vit_model_path: str | Path,
    vlm_model_path: str | Path,
    n_gpu_layers: int = -1,
) -> EyeReport:
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise SystemExit("Install edge extras: pip install onnxruntime") from e
    try:
        from llama_cpp import Llama
    except ImportError as e:
        raise SystemExit("Install llama-cpp-python: pip install llama-cpp-python") from e

    t0 = time.perf_counter()

    image = load_and_validate_image(image_path)

    # ViT (ONNX)
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if n_gpu_layers != 0 else ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(vit_model_path), providers=providers)
    priors = run_onnx_vit(session, image)
    logger.info("ViT done — top-1: %s (%.1f%%)", priors[0]["class_name"], priors[0]["probability"] * 100)

    # VLM (llama.cpp)
    llm = Llama(
        model_path=str(vlm_model_path),
        n_gpu_layers=n_gpu_layers,
        n_ctx=2048,
        verbose=False,
    )
    raw = run_llama_vlm(llm, image, priors)

    # Parse with retry
    report: EyeReport | None = None
    for attempt in range(2):
        try:
            report = parse_vlm_output(raw)
            break
        except Exception as e:
            if attempt == 0:
                raw = raw + "\n}"  # common fix: truncated JSON
            else:
                # Fallback: ViT-only
                caption = config.CAPTIONS.get(priors[0]["class_name"], {})
                report = EyeReport(
                    diagnosis=priors[0]["class_name"],
                    findings=caption.get("findings", "See classifier output."),
                    affected_regions=caption.get("affected_regions", "N/A"),
                    disease_features=caption.get("disease_features", "N/A"),
                    key_observations=f"VLM parse failed ({e}). ViT confidence {priors[0]['probability']:.1%}.",
                )

    elapsed = (time.perf_counter() - t0) * 1000
    logger.info("Edge inference complete in %.0f ms", elapsed)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Eye VLM edge inference (ONNX + llama.cpp)")
    parser.add_argument("--image",     required=True)
    parser.add_argument("--vit-model", default="edge_models/vit_fundus_int8.onnx")
    parser.add_argument("--vlm-model", default="edge_models/qwen_eye_q4km.gguf")
    parser.add_argument("--gpu-layers", type=int, default=-1,
                        help="GPU layers for llama.cpp (-1=all, 0=CPU only)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    try:
        report = predict_edge(args.image, args.vit_model, args.vlm_model, args.gpu_layers)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if args.json:
        print(json.dumps(report.model_dump(), indent=2))
    else:
        print(f"\nDiagnosis       : {report.diagnosis}")
        print(f"Findings        : {report.findings}")
        print(f"Affected regions: {report.affected_regions}")
        print(f"Disease features: {report.disease_features}")
        print(f"Key observations: {report.key_observations}")
        print("\nDISCLAIMER: Decision-support tool only. Confirm with qualified ophthalmologist.\n")


if __name__ == "__main__":
    main()
