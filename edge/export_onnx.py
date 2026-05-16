"""Export the SwinV2 ViT classifier to ONNX and apply INT8 static quantization.

Usage:
    python edge/export_onnx.py --output-dir ./edge_models

Output files:
    vit_fundus.onnx          (~40 MB, FP32)
    vit_fundus_int8.onnx     (~11 MB, INT8)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from eye_vlm import config
from eye_vlm.utils import setup_logging

setup_logging(level="INFO")
logger = logging.getLogger(__name__)


def export_to_onnx(output_path: Path, model_id: str | None = None) -> Path:
    from transformers import AutoModelForImageClassification

    mid = model_id or config.models["vit_repo_id"]
    logger.info("Loading ViT model from %s …", mid)
    model = AutoModelForImageClassification.from_pretrained(
        mid,
        num_labels=config.NUM_CLASSES,
        id2label=config.ID_TO_CLASS,
        label2id=config.CLASS_TO_ID,
        ignore_mismatched_sizes=True,
    ).eval()

    size = config.vit_training["image_size"]
    dummy = torch.randn(1, 3, size, size)

    logger.info("Exporting to ONNX …")
    torch.onnx.export(
        model,
        (dummy,),
        str(output_path),
        input_names=["pixel_values"],
        output_names=["logits"],
        dynamic_axes={"pixel_values": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
        do_constant_folding=True,
    )

    import onnx
    onnx.checker.check_model(str(output_path))
    logger.info("ONNX model saved to %s (%.1f MB)", output_path, output_path.stat().st_size / 1e6)
    return output_path


def quantize_int8(fp32_path: Path, int8_path: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_static
    from onnxruntime.quantization.calibrate import CalibrationDataReader

    size = config.vit_training["image_size"]

    class _DummyReader(CalibrationDataReader):
        def __init__(self, n: int = 64):
            self._data = iter([
                {"pixel_values": np.random.randn(1, 3, size, size).astype(np.float32)}
                for _ in range(n)
            ])

        def get_next(self):
            return next(self._data, None)

    logger.info("Running INT8 static quantization …")
    quantize_static(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        calibration_data_reader=_DummyReader(),
        quant_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=True,
    )
    logger.info("INT8 model saved to %s (%.1f MB)", int8_path, int8_path.stat().st_size / 1e6)
    return int8_path


def verify_onnx(model_path: Path) -> None:
    import onnxruntime as ort

    size = config.vit_training["image_size"]
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    dummy = np.random.randn(1, 3, size, size).astype(np.float32)
    out = session.run(["logits"], {"pixel_values": dummy})
    assert out[0].shape == (1, config.NUM_CLASSES), f"Unexpected output shape: {out[0].shape}"
    logger.info("ONNX verification passed — output shape %s", out[0].shape)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ViT to ONNX + INT8")
    parser.add_argument("--output-dir", default="edge_models")
    parser.add_argument("--model-id",   default=None)
    parser.add_argument("--skip-int8",  action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = out_dir / "vit_fundus.onnx"
    int8_path = out_dir / "vit_fundus_int8.onnx"

    export_to_onnx(fp32_path, args.model_id)
    verify_onnx(fp32_path)

    if not args.skip_int8:
        quantize_int8(fp32_path, int8_path)
        verify_onnx(int8_path)

    logger.info("Done. Edge model artifacts in %s/", out_dir)


if __name__ == "__main__":
    main()
