"""Unit tests for EyeReport schema validation — no GPU required."""

from __future__ import annotations

import json

import pytest

from eye_vlm.schemas import EyeReport, parse_vlm_output


VALID_JSON = json.dumps({
    "diagnosis": "Glaucoma",
    "findings": "Enlarged cup with CDR > 0.7 and rim thinning.",
    "affected_regions": "Optic nerve head, neuroretinal rim",
    "disease_features": "Increased CDR, peripapillary atrophy, ISNT rule violation",
    "key_observations": "Correlate with visual field loss and IOP measurement.",
})

VALID_JSON_IN_PROSE = (
    "Here is my assessment:\n"
    "```json\n" + VALID_JSON + "\n```\n"
    "Please consult a specialist."
)


def test_valid_report_parses():
    report = EyeReport.model_validate_json(VALID_JSON)
    assert report.diagnosis == "Glaucoma"
    assert len(report.findings) > 0


def test_parse_vlm_output_clean_json():
    report = parse_vlm_output(VALID_JSON)
    assert report.diagnosis == "Glaucoma"


def test_parse_vlm_output_with_prose_wrapper():
    report = parse_vlm_output(VALID_JSON_IN_PROSE)
    assert report.diagnosis == "Glaucoma"


def test_parse_vlm_output_strips_markdown_fences():
    fenced = "```json\n" + VALID_JSON + "\n```"
    report = parse_vlm_output(fenced)
    assert report.diagnosis == "Glaucoma"


def test_invalid_diagnosis_raises():
    bad = json.dumps({
        "diagnosis": "Invented Disease XYZ",
        "findings": "Some findings",
        "affected_regions": "Macula",
        "disease_features": "Features",
        "key_observations": "Notes",
    })
    with pytest.raises(Exception):
        EyeReport.model_validate_json(bad)


def test_missing_field_raises():
    incomplete = json.dumps({
        "diagnosis": "Glaucoma",
        "findings": "Findings here",
        # missing: affected_regions, disease_features, key_observations
    })
    with pytest.raises(Exception):
        EyeReport.model_validate_json(incomplete)


def test_no_json_in_output_raises():
    with pytest.raises(ValueError, match="No JSON object found"):
        parse_vlm_output("Sorry, I cannot determine the diagnosis.")


def test_empty_string_raises():
    with pytest.raises(ValueError):
        parse_vlm_output("")


@pytest.mark.parametrize("cls_name", [
    "Healthy",
    "Diabetic Retinopathy",
    "Retinitis Pigmentosa",
    "Central Serous Chorioretinopathy",
])
def test_all_valid_class_names_accepted(cls_name):
    data = {
        "diagnosis": cls_name,
        "findings": "Some clinical findings observed in the image.",
        "affected_regions": "Posterior pole",
        "disease_features": "Disease-specific pathological features",
        "key_observations": "Key clinical notes for the ophthalmologist",
    }
    report = EyeReport.model_validate(data)
    assert report.diagnosis == cls_name
