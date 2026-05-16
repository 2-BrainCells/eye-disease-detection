"""Unit tests for the inference pipeline with mocked models — no GPU required."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from eye_vlm import config
from eye_vlm.classifier import Prior
from eye_vlm.schemas import EyeReport, InferenceResult, parse_vlm_output

_VALID_REPORT = {
    "diagnosis": "Glaucoma",
    "findings": "Enlarged optic cup with CDR exceeding 0.7.",
    "affected_regions": "Optic nerve head",
    "disease_features": "Increased CDR, rim thinning, peripapillary atrophy",
    "key_observations": "Correlate with IOP and visual field testing.",
}

_MOCK_PRIORS = [
    Prior(class_name="Glaucoma",            probability=0.75, rank=1),
    Prior(class_name="Disc Edema",          probability=0.15, rank=2),
    Prior(class_name="Retinal Detachment",  probability=0.05, rank=3),
]


def test_parse_vlm_output_valid():
    raw = json.dumps(_VALID_REPORT)
    report = parse_vlm_output(raw)
    assert isinstance(report, EyeReport)
    assert report.diagnosis == "Glaucoma"


def test_parse_vlm_output_invalid_then_fallback():
    from eye_vlm.pipeline import _fallback_report
    report = _fallback_report(_MOCK_PRIORS)
    assert report.diagnosis == "Glaucoma"
    assert "VLM report generation failed" in report.key_observations


def test_inference_result_model():
    report = EyeReport(**_VALID_REPORT)
    from eye_vlm.schemas import ClassifierPrior
    result = InferenceResult(
        report=report,
        priors=[ClassifierPrior(class_name=p.class_name, probability=p.probability, rank=p.rank)
                for p in _MOCK_PRIORS],
        model_version="v1.0",
        latency_ms=1234.5,
        image_id="abc123def456",
    )
    assert result.model_version == "v1.0"
    assert len(result.priors) == 3
    assert result.priors[0].class_name == "Glaucoma"


@patch("eye_vlm.pipeline._get_vit")
@patch("eye_vlm.pipeline._get_temp_scaler")
@patch("eye_vlm.pipeline._get_vlm")
@patch("eye_vlm.classifier.get_topk_priors")
@patch("eye_vlm.gradcam.generate_rois")
@patch("eye_vlm.vlm.generate_report_text")
def test_predict_full_pipeline_mock(
    mock_generate, mock_rois, mock_priors,
    mock_get_vlm, mock_get_ts, mock_get_vit,
    sample_rgb_image,
):
    # Wire up mocks
    mock_get_vit.return_value = MagicMock()
    mock_get_ts.return_value  = None
    mock_get_vlm.return_value = (MagicMock(), MagicMock())
    mock_priors.return_value  = _MOCK_PRIORS
    mock_rois.return_value    = []
    mock_generate.return_value = json.dumps(_VALID_REPORT)

    from eye_vlm.pipeline import predict
    result = predict(sample_rgb_image)

    assert isinstance(result, InferenceResult)
    assert result.report.diagnosis == "Glaucoma"
    assert result.latency_ms > 0


@patch("eye_vlm.pipeline._get_vit")
@patch("eye_vlm.pipeline._get_temp_scaler")
@patch("eye_vlm.pipeline._get_vlm")
@patch("eye_vlm.classifier.get_topk_priors")
@patch("eye_vlm.gradcam.generate_rois")
@patch("eye_vlm.vlm.generate_report_text")
def test_predict_falls_back_on_bad_json(
    mock_generate, mock_rois, mock_priors,
    mock_get_vlm, mock_get_ts, mock_get_vit,
    sample_rgb_image,
):
    mock_get_vit.return_value = MagicMock()
    mock_get_ts.return_value  = None
    mock_get_vlm.return_value = (MagicMock(), MagicMock())
    mock_priors.return_value  = _MOCK_PRIORS
    mock_rois.return_value    = []
    mock_generate.return_value = "This is not JSON at all."

    from eye_vlm.pipeline import predict
    result = predict(sample_rgb_image)

    # Should fall back to ViT-only report, not raise
    assert result.report.diagnosis == "Glaucoma"
    assert "VLM report generation failed" in result.report.key_observations


def test_predict_missing_image_raises():
    from eye_vlm.pipeline import predict
    with pytest.raises(FileNotFoundError):
        predict("/nonexistent/path/fundus.jpg")
