"""Shared utilities: logging, image I/O, error handling."""

from __future__ import annotations

import hashlib
import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

from PIL import Image, UnidentifiedImageError

from eye_vlm.config import api, logging_cfg

# ── Logging setup ─────────────────────────────────────────────────────────────

def setup_logging(level: str | None = None) -> None:
    log_level = getattr(logging, (level or logging_cfg["level"]).upper(), logging.INFO)

    if logging_cfg.get("format") == "json":
        try:
            from pythonjsonlogger import jsonlogger
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(jsonlogger.JsonFormatter(
                "%(asctime)s %(levelname)s %(name)s %(message)s"
            ))
        except ImportError:
            handler = logging.StreamHandler(sys.stdout)
    else:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
        ))

    root = logging.getLogger()
    root.setLevel(log_level)
    root.handlers.clear()
    root.addHandler(handler)


logger = logging.getLogger(__name__)

# ── Image loading & validation ─────────────────────────────────────────────────

_MAX_BYTES = api.get("max_image_bytes", 20_000_000)
_ALLOWED_MODES = {"RGB", "RGBA", "L"}


def load_and_validate_image(path: str | Path) -> Image.Image:
    """Load a PIL image with basic validation.

    Raises:
        FileNotFoundError: if path does not exist
        ValueError: if the file is too large, not an image, or unsupported mode
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    size = path.stat().st_size
    if size > _MAX_BYTES:
        raise ValueError(f"Image too large ({size / 1e6:.1f} MB > {_MAX_BYTES / 1e6:.0f} MB): {path}")

    try:
        img = Image.open(path)
        img.verify()            # catches truncated / corrupt files
        img = Image.open(path)  # re-open after verify (verify closes the file)
    except UnidentifiedImageError as e:
        raise ValueError(f"Cannot identify image file: {path}") from e
    except Exception as e:
        raise ValueError(f"Corrupt or unreadable image: {path}: {e}") from e

    if img.mode not in _ALLOWED_MODES:
        img = img.convert("RGB")

    if img.mode != "RGB":
        img = img.convert("RGB")

    return img


def image_id(path: str | Path) -> str:
    """Return a short SHA-256 hex digest of the file content for audit logging."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# ── Timing context manager ────────────────────────────────────────────────────

@contextmanager
def timer(label: str = "") -> Generator[dict, None, None]:
    """Context manager that measures elapsed wall time in milliseconds.

    Usage:
        with timer() as t:
            do_work()
        print(t["ms"])
    """
    result: dict = {}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["ms"] = (time.perf_counter() - start) * 1000
        if label:
            logger.debug("%s took %.1f ms", label, result["ms"])
