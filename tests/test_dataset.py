"""Unit tests for dataset creation — no GPU required."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from eye_vlm import config
from eye_vlm.dataset import compute_class_weights, create_hf_dataset


def _make_fake_dataset(root: Path, n_per_class: int = 3) -> None:
    """Create a minimal fake dataset directory structure."""
    for split in ("train", "val", "test"):
        for cls in config.CLASSES:
            cls_dir = root / split / cls
            cls_dir.mkdir(parents=True)
            for i in range(n_per_class):
                arr = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
                Image.fromarray(arr).save(cls_dir / f"img_{i:03d}.jpg")


def test_create_hf_dataset_splits(tmp_path):
    _make_fake_dataset(tmp_path)
    ds = create_hf_dataset(
        train_folder=tmp_path / "train",
        val_folder=tmp_path / "val",
        test_folder=tmp_path / "test",
        calibration_fraction=0.2,
    )
    assert "train" in ds
    assert "validation" in ds
    assert "test" in ds
    assert "calibration" in ds


def test_calibration_split_not_in_train(tmp_path):
    _make_fake_dataset(tmp_path, n_per_class=10)
    ds = create_hf_dataset(
        train_folder=tmp_path / "train",
        val_folder=tmp_path / "val",
        test_folder=tmp_path / "test",
        calibration_fraction=0.15,
    )
    total = len(ds["train"]) + len(ds["calibration"])
    # All original train images are accounted for
    assert total == 10 * config.NUM_CLASSES


def test_dataset_has_required_columns(tmp_path):
    _make_fake_dataset(tmp_path)
    ds = create_hf_dataset(
        train_folder=tmp_path / "train",
        val_folder=tmp_path / "val",
        test_folder=tmp_path / "test",
    )
    required = {"image", "label", "label_id", "findings", "affected_regions",
                "disease_features", "key_observations"}
    assert required.issubset(set(ds["train"].column_names))


def test_label_ids_are_valid(tmp_path):
    _make_fake_dataset(tmp_path)
    ds = create_hf_dataset(
        train_folder=tmp_path / "train",
        val_folder=tmp_path / "val",
        test_folder=tmp_path / "test",
    )
    for split in ("train", "validation", "test"):
        for lid in ds[split]["label_id"]:
            assert 0 <= lid < config.NUM_CLASSES, f"Invalid label_id {lid} in {split}"


def test_missing_class_dir_warns_not_crashes(tmp_path):
    # Only create some classes
    for split in ("train", "val", "test"):
        cls_dir = tmp_path / split / config.CLASSES[0]
        cls_dir.mkdir(parents=True)
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr).save(cls_dir / "img.jpg")

    ds = create_hf_dataset(
        train_folder=tmp_path / "train",
        val_folder=tmp_path / "val",
        test_folder=tmp_path / "test",
    )
    assert len(ds["train"]) > 0  # didn't crash


def test_compute_class_weights_length(tmp_path):
    _make_fake_dataset(tmp_path)
    ds = create_hf_dataset(
        train_folder=tmp_path / "train",
        val_folder=tmp_path / "val",
        test_folder=tmp_path / "test",
    )
    weights = compute_class_weights(ds["train"])
    assert len(weights) == config.NUM_CLASSES
    assert all(w > 0 for w in weights)


def test_dataset_caching(tmp_path):
    _make_fake_dataset(tmp_path)
    cache_dir = tmp_path / "cache"
    ds1 = create_hf_dataset(
        train_folder=tmp_path / "train",
        val_folder=tmp_path / "val",
        test_folder=tmp_path / "test",
        cache_path=cache_dir,
    )
    # Second call should load from cache
    ds2 = create_hf_dataset(
        train_folder=tmp_path / "train",
        val_folder=tmp_path / "val",
        test_folder=tmp_path / "test",
        cache_path=cache_dir,
    )
    assert len(ds1["train"]) == len(ds2["train"])
