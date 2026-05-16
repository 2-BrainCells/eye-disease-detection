"""VLM loading, prompt construction, and text generation."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from PIL import Image

from eye_vlm import config
from eye_vlm.classifier import Prior

logger = logging.getLogger(__name__)

_INSTRUCTION = (
    "You are an expert ophthalmologist specializing in retinal diseases. "
    "You are presented with a fundus photograph. "
    "First, classify the image into exactly one of the following categories:\n"
    + "\n".join(f"  - {c}" for c in config.CLASSES)
    + "\n\nThen, provide your response strictly in the following JSON format:\n"
    "{\n"
    '  "diagnosis": "<Predicted category>",\n'
    '  "findings": "<Visible abnormal findings or \'No abnormalities detected\' if Healthy>",\n'
    '  "affected_regions": "<Anatomical regions involved>",\n'
    '  "disease_features": "<Pathological signs characteristic of the predicted disease>",\n'
    '  "key_observations": "<Additional relevant notes based strictly on visible evidence>"\n'
    "}\n\n"
    "Only use evidence visible in the image. Use precise ophthalmic terminology."
)


def build_vlm_messages(
    image: Image.Image,
    priors: list[Prior],
    roi_images: list[Image.Image] | None = None,
) -> list[dict]:
    """Build the multi-turn conversation list for Qwen2.5-VL inference."""
    prior_str = "Calibrated disease priors from classifier:\n" + "\n".join(
        f"  {p.rank}. {p.class_name} ({p.probability:.1%})" for p in priors
    )
    content: list[dict] = [
        {"type": "text", "text": _INSTRUCTION},
        {"type": "text", "text": prior_str},
        {"type": "image", "image": image},
    ]
    for roi in (roi_images or []):
        content.append({"type": "image", "image": roi})

    return [{"role": "user", "content": content}]


def load_vlm(
    repo_or_path: str | None = None,
    load_in_4bit: bool | None = None,
    device: str | torch.device | None = None,
):
    """Load Qwen2.5-VL model and processor via Unsloth FastVisionModel."""
    try:
        from unsloth import FastVisionModel
    except ImportError as e:
        raise ImportError(
            "unsloth is required for VLM loading. Install with: pip install unsloth"
        ) from e

    mid  = repo_or_path  or config.models["vlm_repo_id"]
    q4   = load_in_4bit if load_in_4bit is not None else config.vlm_training["load_in_4bit"]
    dev  = device or ("cuda" if torch.cuda.is_available() else "cpu")

    try:
        vlm, tok = FastVisionModel.from_pretrained(mid, load_in_4bit=q4)
        FastVisionModel.for_inference(vlm)
        vlm = vlm.eval().to(dev)
        logger.info("Loaded VLM from %s (4bit=%s)", mid, q4)
        return vlm, tok
    except Exception as e:
        raise RuntimeError(f"Failed to load VLM from '{mid}': {e}") from e


def generate_report_text(
    vlm,
    tok,
    messages: list[dict],
    device: str | torch.device | None = None,
) -> str:
    """Run VLM generation and return raw text output."""
    from transformers import GenerationConfig

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    inf = config.inference

    try:
        from qwen_vl_utils import process_vision_info
        text_input = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = tok(
            text=[text_input],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(device)
    except Exception as e:
        raise RuntimeError(f"VLM tokenization failed: {e}") from e

    gen_cfg = GenerationConfig(
        max_new_tokens=inf["vlm_max_new_tokens"],
        temperature=inf["vlm_temperature"],
        do_sample=inf["vlm_do_sample"],
        repetition_penalty=inf["vlm_repetition_penalty"],
    )

    with torch.no_grad():
        out_ids = vlm.generate(**inputs, generation_config=gen_cfg)

    # Strip the input tokens from the output
    input_len = inputs["input_ids"].shape[1]
    new_ids = out_ids[:, input_len:]
    return tok.decode(new_ids[0], skip_special_tokens=True).strip()
