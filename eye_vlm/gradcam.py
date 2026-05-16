"""GradCAM-based region-of-interest extraction for SwinV2 fundus images."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from eye_vlm import config

logger = logging.getLogger(__name__)

# ImageNet normalization constants used by SwinV2 processor
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_SIZE = config.vit_training["image_size"]


class HFImgClsWrapper(nn.Module):
    """Thin wrapper around a HuggingFace image classifier for GradCAM compatibility."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=x).logits


def reshape_transform(tensor: torch.Tensor, height: int = 8, width: int = 8) -> torch.Tensor:
    """Reshape SwinV2 window-attention tokens into a spatial feature map.

    SwinV2-Tiny-256 produces 64 tokens (8×8 grid) at the deepest stage.
    """
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    return result.transpose(2, 3).transpose(1, 2)


def _preprocess_for_cam(image: Image.Image) -> torch.Tensor:
    """Return a (1, 3, H, W) tensor normalised with ImageNet stats."""
    img = image.convert("RGB").resize((_SIZE, _SIZE), Image.BICUBIC)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - _MEAN) / _STD
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def cam_boxes_from_image(
    image: Image.Image,
    model: nn.Module,
    target_class_idx: int,
    cam_method: str | None = None,
    threshold: float | None = None,
    device: str | torch.device | None = None,
) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    """Compute GradCAM heatmap and return bounding boxes + overlay.

    Returns:
        boxes: list of (x0, y0, x1, y1) pixel coords in original image space
        overlay: H×W×3 uint8 array with heatmap blended on top
    """
    from pytorch_grad_cam import EigenCAM, GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image

    cam_method = cam_method or config.gradcam_cfg["method"]
    threshold  = threshold  or config.gradcam_cfg["threshold"]
    device     = device     or ("cuda" if torch.cuda.is_available() else "cpu")

    wrapped = HFImgClsWrapper(model).to(device).eval()

    # SwinV2: target the last norm layer of the last stage
    try:
        target_layers = [wrapped.model.swinv2.layernorm]
    except AttributeError:
        target_layers = [list(wrapped.modules())[-2]]

    CamCls = GradCAM if cam_method == "GradCAM" else EigenCAM
    input_tensor = _preprocess_for_cam(image).to(device)

    with CamCls(model=wrapped, target_layers=target_layers,
                reshape_transform=reshape_transform) as cam:
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
        grayscale = cam(
            input_tensor=input_tensor,
            targets=[ClassifierOutputTarget(target_class_idx)],
        )[0]

    # Denormalise for overlay
    rgb_arr = (input_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy() * _STD + _MEAN)
    rgb_arr = np.clip(rgb_arr, 0, 1).astype(np.float32)
    overlay = show_cam_on_image(rgb_arr, grayscale, use_rgb=True)

    # Threshold → binary mask → contours → boxes
    mask = (grayscale >= threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    orig_w, orig_h = image.size
    scale_x = orig_w / _SIZE
    scale_y = orig_h / _SIZE

    boxes: list[tuple[int, int, int, int]] = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(c)
        boxes.append((
            int(x * scale_x), int(y * scale_y),
            int((x + w) * scale_x), int((y + h) * scale_y),
        ))

    return boxes, overlay


def crop_and_resize_rois(
    image: Image.Image,
    boxes: list[tuple[int, int, int, int]],
    out_dir: str | Path,
    stem: str,
    max_rois: int | None = None,
    pad: int | None = None,
    out_size: int | None = None,
) -> list[Path]:
    """Crop ROI boxes from image, pad, resize, and save as PNG files.

    Returns list of saved file paths.
    """
    max_rois = max_rois or config.gradcam_cfg["max_rois"]
    pad      = pad      or config.gradcam_cfg["roi_pad_px"]
    out_size = out_size or config.gradcam_cfg["roi_output_size"]
    out_dir  = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    w, h = image.size
    roi_paths: list[Path] = []

    for i, (x0, y0, x1, y1) in enumerate(boxes[:max_rois]):
        x0p = max(0, x0 - pad)
        y0p = max(0, y0 - pad)
        x1p = min(w, x1 + pad)
        y1p = min(h, y1 + pad)

        crop = image.crop((x0p, y0p, x1p, y1p)).resize(
            (out_size, out_size), Image.BICUBIC
        )
        out_path = out_dir / f"{stem}.roi{i}.png"  # Fixed: was using undefined `roi_p`
        crop.save(out_path)
        roi_paths.append(out_path)

    return roi_paths


def generate_rois(
    image_path: str | Path,
    image: Image.Image,
    model: nn.Module,
    top_class_idx: int,
    roi_dir: str | Path,
    device: str | torch.device | None = None,
) -> list[Path]:
    """Full ROI pipeline: GradCAM → boxes → cropped PNGs. Returns file paths."""
    stem = Path(image_path).stem
    try:
        boxes, _ = cam_boxes_from_image(image, model, top_class_idx, device=device)
        if not boxes:
            logger.warning("No ROI contours found for %s — using full image", stem)
            return []
        return crop_and_resize_rois(image, boxes, roi_dir, stem)
    except Exception as e:
        logger.warning("GradCAM failed for %s: %s — skipping ROIs", stem, e)
        return []
