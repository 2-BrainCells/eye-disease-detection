"""Unit tests for utility functions — no GPU required."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from eye_vlm.utils import image_id, load_and_validate_image, timer


def test_load_valid_image(sample_rgb_image):
    img = load_and_validate_image(sample_rgb_image)
    assert img.mode == "RGB"
    assert img.size == (256, 256)


def test_load_nonexistent_raises():
    with pytest.raises(FileNotFoundError):
        load_and_validate_image("/nonexistent/path/image.jpg")


def test_load_corrupt_raises(tiny_corrupt_file):
    with pytest.raises(ValueError, match="Corrupt|Cannot identify"):
        load_and_validate_image(tiny_corrupt_file)


def test_load_too_large_raises(tmp_path):
    big = tmp_path / "big.jpg"
    # Write a file just over 20 MB
    big.write_bytes(b"X" * (21 * 1_000_000))
    with pytest.raises(ValueError, match="too large"):
        load_and_validate_image(big)


def test_rgba_converted_to_rgb(tmp_path):
    p = tmp_path / "rgba.png"
    Image.fromarray(
        np.full((64, 64, 4), 128, dtype=np.uint8), mode="RGBA"
    ).save(p)
    img = load_and_validate_image(p)
    assert img.mode == "RGB"


def test_image_id_is_deterministic(sample_rgb_image):
    id1 = image_id(sample_rgb_image)
    id2 = image_id(sample_rgb_image)
    assert id1 == id2
    assert len(id1) == 16


def test_image_id_differs_for_different_files(sample_rgb_image, tmp_path):
    other = tmp_path / "other.jpg"
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(other)
    assert image_id(sample_rgb_image) != image_id(other)


def test_timer_measures_nonzero():
    import time
    with timer("test") as t:
        time.sleep(0.01)
    assert t["ms"] >= 10.0


def test_timer_result_available_after_block():
    with timer() as t:
        pass
    assert "ms" in t
