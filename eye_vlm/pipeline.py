"""End-to-end inference pipeline: image → validated EyeReport.

This is the module that was missing from the original notebook (Cell 33 loaded
the model but contained no inference logic).
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

from PIL import Image

from eye_vlm import config
from eye_vlm.schemas import EyeReport, InferenceResult, parse_vlm_output
from eye_vlm.schemas import ClassifierPrior
from eye_vlm.utils import image_id, load_and_validate_image, timer

logger = logging.getLogger(__name__)

# Module-level model cache so repeated calls don't reload from disk
_vit_model = None
_temp_scaler = None
_vlm = None
_tok = None


def _get_vit(device: str):
    global _vit_model
    if _vit_model is None:
        from eye_vlm.classifier import load_vit_model
        _vit_model = load_vit_model().to(device)
        _vit_model.eval()
    return _vit_model


def _get_temp_scaler():
    global _temp_scaler
    return _temp_scaler


def _get_vlm(device: str):
    global _vlm, _tok
    if _vlm is None:
        from eye_vlm.vlm import load_vlm
        _vlm, _tok = load_vlm(device=device)
    return _vlm, _tok


def load_models(device: str | None = None) -> None:
    """Eagerly load all models into the module cache (call at server startup)."""
    import torch
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Loading models onto %s …", dev)
    _get_vit(dev)
    _get_vlm(dev)
    logger.info("All models loaded.")


def predict(
    image_path: str | Path,
    device: str | None = None,
    roi_dir: str | Path | None = None,
) -> InferenceResult:
    """Full inference pipeline: image → validated EyeReport.

    Args:
        image_path: Path to the fundus image (JPEG/PNG/TIFF).
        device: 'cuda', 'cpu', or None (auto-detect).
        roi_dir: Directory to write GradCAM ROI crops. Uses temp dir if None.

    Returns:
        InferenceResult with report, priors, latency, and model version.

    Raises:
        FileNotFoundError: if image_path does not exist.
        ValueError: if the image is corrupt or VLM output is unparseable after retry.
    """
    import torch
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    img_id = image_id(image_path)

    with timer("total_inference") as t_total:
        # 1. Load and validate image
        image = load_and_validate_image(image_path)

        # 2. ViT classification → calibrated priors
        with timer("vit_inference") as t_vit:
            vit = _get_vit(dev)
            ts  = _get_temp_scaler()
            from eye_vlm.classifier import get_topk_priors
            priors = get_topk_priors(vit, image, temp_scaler=ts, device=dev)

        logger.info(
            "ViT done in %.1f ms — top-1: %s (%.1f%%)",
            t_vit["ms"], priors[0].class_name, priors[0].probability * 100,
        )

        # 3. GradCAM ROIs
        with timer("gradcam") as t_cam:
            _roi_dir = Path(roi_dir) if roi_dir else Path(tempfile.mkdtemp())
            from eye_vlm.gradcam import generate_rois
            roi_paths = generate_rois(
                image_path, image, vit,
                top_class_idx=config.CLASS_TO_ID[priors[0].class_name],
                roi_dir=_roi_dir,
                device=dev,
            )
            roi_images = [Image.open(p).convert("RGB") for p in roi_paths]

        logger.debug("GradCAM done in %.1f ms — %d ROIs", t_cam["ms"], len(roi_images))

        # 4. VLM report generation (with one retry on JSON parse failure)
        with timer("vlm_inference") as t_vlm:
            vlm, tok = _get_vlm(dev)
            from eye_vlm.vlm import build_vlm_messages, generate_report_text

            messages = build_vlm_messages(image, priors, roi_images)
            raw = generate_report_text(vlm, tok, messages, device=dev)

            report: EyeReport | None = None
            for attempt in range(config.inference["json_retry_attempts"] + 1):
                try:
                    report = parse_vlm_output(raw)
                    break
                except (ValueError, Exception) as e:
                    if attempt == 0:
                        logger.warning(
                            "VLM JSON parse failed (%s) — retrying with correction prompt", e
                        )
                        correction = (
                            "Your previous response was not valid JSON. "
                            "Please output ONLY the JSON object, with no additional text:\n"
                            + raw
                        )
                        messages.append({"role": "assistant", "content": [{"type": "text", "text": raw}]})
                        messages.append({"role": "user", "content": [{"type": "text", "text": correction}]})
                        raw = generate_report_text(vlm, tok, messages, device=dev)
                    else:
                        logger.error("VLM JSON parse failed after retry — falling back to ViT diagnosis")
                        report = _fallback_report(priors)

        logger.info("VLM done in %.1f ms", t_vlm["ms"])

    logger.info(
        "Inference complete in %.1f ms | image_id=%s | diagnosis=%s | confidence=%.1f%% | model_version=%s",
        t_total["ms"], img_id,
        report.diagnosis if report else "unknown",
        priors[0].probability * 100,
        config.models["model_version"],
    )

    return InferenceResult(
        report=report,
        priors=[
            ClassifierPrior(class_name=p.class_name, probability=p.probability, rank=p.rank)
            for p in priors
        ],
        model_version=config.models["model_version"],
        latency_ms=t_total["ms"],
        image_id=img_id,
    )


def _fallback_report(priors) -> EyeReport:
    """Minimal report constructed from ViT priors when VLM fails to produce valid JSON."""
    top = priors[0]
    caption = config.CAPTIONS.get(top.class_name, {})
    return EyeReport(
        diagnosis=top.class_name,
        findings=caption.get("findings", "See classifier output."),
        affected_regions=caption.get("affected_regions", "Not determined."),
        disease_features=caption.get("disease_features", "Not determined."),
        key_observations=(
            f"VLM report generation failed. Diagnosis based on ViT classifier "
            f"(confidence {top.probability:.1%}). Manual review recommended."
        ),
    )
