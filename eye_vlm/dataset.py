"""Dataset creation and preprocessing for both ViT and VLM training stages."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2
from datasets import Dataset, DatasetDict, load_from_disk
from PIL import Image
from transformers import AutoImageProcessor

from eye_vlm import config

logger = logging.getLogger(__name__)


def _collect_samples(folder: str | Path, split: str) -> list[dict]:
    folder = Path(folder)
    samples = []
    for class_name in config.CLASSES:
        class_dir = folder / class_name
        if not class_dir.exists():
            logger.warning("Class directory missing: %s — skipping", class_dir)
            continue
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".tiff", ".bmp"}:
                continue
            caption = config.CAPTIONS.get(class_name, {})
            samples.append({
                "image": str(img_path),
                "label": class_name,
                "label_id": config.CLASS_TO_ID[class_name],
                "split": split,
                "findings": caption.get("findings", ""),
                "affected_regions": caption.get("affected_regions", ""),
                "disease_features": caption.get("disease_features", ""),
                "key_observations": caption.get("key_observations", ""),
            })
    return samples


def create_hf_dataset(
    train_folder: str | Path,
    val_folder: str | Path,
    test_folder: str | Path,
    cache_path: str | Path | None = None,
    calibration_fraction: float | None = None,
) -> DatasetDict:
    """Build a HuggingFace DatasetDict with train / val / test / calibration splits.

    The calibration split is carved from train *before* training begins and is
    used exclusively for temperature scaling — preventing data leakage onto val.
    """
    if cache_path and Path(cache_path).exists():
        logger.info("Loading cached dataset from %s", cache_path)
        return load_from_disk(str(cache_path))

    frac = calibration_fraction or config.data["calibration_fraction"]

    train_samples = _collect_samples(train_folder, "train")
    val_samples   = _collect_samples(val_folder, "val")
    test_samples  = _collect_samples(test_folder, "test")

    logger.info("Collected %d train / %d val / %d test samples",
                len(train_samples), len(val_samples), len(test_samples))

    # Split calibration from train (stratified by label_id)
    from sklearn.model_selection import train_test_split
    labels = [s["label_id"] for s in train_samples]
    train_core, calibration = train_test_split(
        train_samples, test_size=frac, stratify=labels,
        random_state=config.SEED
    )

    logger.info("Calibration split: %d samples (%.0f%% of train)", len(calibration), frac * 100)

    ds = DatasetDict({
        "train":       Dataset.from_list(train_core),
        "validation":  Dataset.from_list(val_samples),
        "test":        Dataset.from_list(test_samples),
        "calibration": Dataset.from_list(calibration),
    })

    if cache_path:
        ds.save_to_disk(str(cache_path))
        logger.info("Dataset cached to %s", cache_path)

    return ds


# ── ViT image transforms ───────────────────────────────────────────────────────

def build_transforms(model_id: str | None = None) -> tuple[A.Compose, A.Compose]:
    """Return (train_transform, val_transform) for the ViT classifier."""
    mid = model_id or config.models["vit_base_id"]
    processor = AutoImageProcessor.from_pretrained(mid)
    mean = processor.image_mean
    std  = processor.image_std
    size = processor.size.get("height", config.vit_training["image_size"])

    train_tfms = A.Compose([
        A.RandomResizedCrop(size=(size, size), scale=(0.9, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, p=0.4),
        A.CoarseDropout(max_holes=8, max_height=16, max_width=16, min_holes=4, p=0.5),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])
    val_tfms = A.Compose([
        A.Resize(height=size, width=size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])
    return train_tfms, val_tfms


def make_transform_fn(tfms: A.Compose):
    """Return a HuggingFace .map()-compatible batch transform function."""
    def transform_fn(batch: dict) -> dict:
        images = []
        for img_path in batch["image"]:
            try:
                img = Image.open(img_path).convert("RGB")
                images.append(np.array(img))
            except Exception as e:
                logger.warning("Skipping corrupt image %s: %s", img_path, e)
                images.append(np.zeros((256, 256, 3), dtype=np.uint8))
        batch["pixel_values"] = [
            tfms(image=img)["image"] for img in images
        ]
        return batch
    return transform_fn


def compute_class_weights(dataset: Dataset) -> list[float]:
    """Return inverse-frequency class weights for weighted cross-entropy loss."""
    from collections import Counter
    counts = Counter(dataset["label_id"])
    total = sum(counts.values())
    weights = [total / (config.NUM_CLASSES * counts.get(i, 1))
               for i in range(config.NUM_CLASSES)]
    return weights
