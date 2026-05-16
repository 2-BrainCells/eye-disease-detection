"""Convert the fine-tuned Qwen2.5-VL LoRA adapter to GGUF (Q4_K_M) for llama.cpp.

Steps:
  1. Merge LoRA adapter weights into base model (full float merge)
  2. Save merged model in HuggingFace format
  3. Convert to GGUF using llama.cpp convert_hf_to_gguf.py
  4. Quantize to Q4_K_M

Prerequisites:
    pip install unsloth transformers torch
    git clone https://github.com/ggerganov/llama.cpp  (must be in PATH or --llama-cpp-dir)

Usage:
    python edge/quantize.py \
        --adapter-repo Ken0965/Qwen-2.5-VL-3B-eye-fundus_V2 \
        --output-dir ./edge_models \
        --llama-cpp-dir /path/to/llama.cpp
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
from pathlib import Path

from eye_vlm import config
from eye_vlm.utils import setup_logging

setup_logging(level="INFO")
logger = logging.getLogger(__name__)


def merge_lora(adapter_repo: str, merged_dir: Path) -> None:
    """Merge LoRA adapter into the base model and save."""
    try:
        from unsloth import FastVisionModel
    except ImportError as e:
        raise SystemExit("Install unsloth: pip install unsloth") from e

    logger.info("Loading adapter from %s …", adapter_repo)
    model, tok = FastVisionModel.from_pretrained(
        adapter_repo,
        load_in_4bit=False,   # merge requires full precision
    )

    logger.info("Merging LoRA weights …")
    model = model.merge_and_unload()

    merged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(merged_dir))
    tok.save_pretrained(str(merged_dir))
    logger.info("Merged model saved to %s", merged_dir)


def convert_to_gguf(merged_dir: Path, gguf_path: Path, llama_cpp_dir: Path) -> None:
    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not convert_script.exists():
        raise FileNotFoundError(
            f"llama.cpp convert script not found: {convert_script}\n"
            "Clone llama.cpp and pass --llama-cpp-dir."
        )

    fp16_path = gguf_path.with_suffix(".f16.gguf")
    logger.info("Converting to GGUF F16 …")
    subprocess.run(
        ["python", str(convert_script), str(merged_dir), "--outfile", str(fp16_path), "--outtype", "f16"],
        check=True,
    )
    logger.info("F16 GGUF saved to %s (%.1f GB)", fp16_path, fp16_path.stat().st_size / 1e9)

    quantize_bin = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    if not quantize_bin.exists():
        quantize_bin = shutil.which("llama-quantize") or ""
    if not quantize_bin:
        logger.warning("llama-quantize not found — skipping Q4_K_M quantization. Build llama.cpp first.")
        return

    logger.info("Quantizing to Q4_K_M …")
    subprocess.run(
        [str(quantize_bin), str(fp16_path), str(gguf_path), "Q4_K_M"],
        check=True,
    )
    logger.info("Q4_K_M GGUF saved to %s (%.1f GB)", gguf_path, gguf_path.stat().st_size / 1e9)
    fp16_path.unlink()  # remove intermediate


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert VLM adapter to GGUF for edge deployment")
    parser.add_argument("--adapter-repo",  default=config.models["vlm_repo_id"])
    parser.add_argument("--output-dir",    default="edge_models")
    parser.add_argument("--llama-cpp-dir", default="llama.cpp")
    parser.add_argument("--skip-merge",    action="store_true",
                        help="Skip merge step (use if merged_model/ already exists)")
    args = parser.parse_args()

    out_dir      = Path(args.output_dir)
    merged_dir   = out_dir / "merged_model"
    gguf_path    = out_dir / "qwen_eye_q4km.gguf"
    llama_dir    = Path(args.llama_cpp_dir)

    if not args.skip_merge:
        merge_lora(args.adapter_repo, merged_dir)

    convert_to_gguf(merged_dir, gguf_path, llama_dir)
    logger.info("GGUF model ready: %s", gguf_path)


if __name__ == "__main__":
    main()
