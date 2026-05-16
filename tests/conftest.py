"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def sample_rgb_image(fixtures_dir: Path, tmp_path_factory) -> Path:
    """256x256 solid-green JPEG — stand-in for a fundus image."""
    img_dir = tmp_path_factory.mktemp("fixtures")
    p = img_dir / "sample_fundus.jpg"
    arr = np.full((256, 256, 3), fill_value=[30, 150, 30], dtype=np.uint8)
    Image.fromarray(arr).save(p, format="JPEG")
    return p


@pytest.fixture(scope="session")
def tiny_corrupt_file(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("corrupt") / "bad.jpg"
    p.write_bytes(b"this is not an image")
    return p
