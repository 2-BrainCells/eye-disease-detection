"""Pydantic models for validated inference outputs."""

from __future__ import annotations

import json
import re
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator

from eye_vlm.config import CLASSES

_ClassLiteral = Literal[
    "Central Serous Chorioretinopathy",
    "Diabetic Retinopathy",
    "Disc Edema",
    "Glaucoma",
    "Healthy",
    "Macular Scar",
    "Myopia",
    "Retinal Detachment",
    "Retinitis Pigmentosa",
]


class EyeReport(BaseModel):
    diagnosis: _ClassLiteral
    findings: Annotated[str, Field(min_length=5)]
    affected_regions: Annotated[str, Field(min_length=3)]
    disease_features: Annotated[str, Field(min_length=5)]
    key_observations: Annotated[str, Field(min_length=5)]

    @field_validator("diagnosis", mode="before")
    @classmethod
    def normalize_diagnosis(cls, v: str) -> str:
        v = v.strip()
        # Fuzzy match: accept prefix or case-insensitive match
        v_lower = v.lower()
        for cls_name in CLASSES:
            if cls_name.lower() == v_lower or cls_name.lower().startswith(v_lower[:10]):
                return cls_name
        return v  # let Pydantic reject it with a clean error


class ClassifierPrior(BaseModel):
    class_name: str
    probability: Annotated[float, Field(ge=0.0, le=1.0)]
    rank: Annotated[int, Field(ge=1)]


class InferenceResult(BaseModel):
    report: EyeReport
    priors: list[ClassifierPrior]
    model_version: str
    latency_ms: float
    image_id: str = ""


def parse_vlm_output(raw: str) -> EyeReport:
    """Extract and parse the JSON block from raw VLM text output.

    Raises ValueError if the JSON is missing or fails schema validation.
    """
    # Strip markdown code fences if present
    cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip()
    cleaned = re.sub(r"```\s*$", "", cleaned).strip()

    # Find the outermost JSON object
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if not match:
        raise ValueError(f"No JSON object found in VLM output: {raw[:200]!r}")

    data = json.loads(match.group())
    return EyeReport.model_validate(data)
