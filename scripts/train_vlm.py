"""CLI: fine-tune Qwen2.5-VL with LoRA on the eye fundus instruction dataset."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from eye_vlm import config
from eye_vlm.utils import setup_logging


def main() -> None:
    setup_logging()
    logger = logging.getLogger(__name__)

    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-VL for eye report generation")
    parser.add_argument("--data-root",  default=os.getenv("EYE_DATA_ROOT", config.data["root"]))
    parser.add_argument("--vit-model",  default=config.models["vit_repo_id"])
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-repo", default=config.models["vlm_repo_id"])
    args = parser.parse_args()

    # Validate HF_TOKEN early — fail before wasting GPU hours on training
    if args.push_to_hub and not os.getenv("HF_TOKEN"):
        raise SystemExit("HF_TOKEN environment variable is required when --push-to-hub is set")

    try:
        from unsloth import FastVisionModel, is_bf16_supported
        from trl import SFTConfig, SFTTrainer
    except ImportError as e:
        raise SystemExit(f"Install train extras: pip install 'eye-vlm[train]'\n{e}") from e

    data_root = Path(args.data_root)
    out_root  = Path(args.output_dir or config.models["output_root"])
    vlm_out   = out_root / config.models["vlm_output_dir"]
    cache_dir = out_root / config.data["hf_cache_dir"]
    roi_dir   = out_root / "rois"

    # Load dataset
    from eye_vlm.dataset import build_transforms, create_hf_dataset, make_transform_fn
    ds = create_hf_dataset(
        train_folder=data_root / config.data["train_dir"],
        val_folder=data_root   / config.data["val_dir"],
        test_folder=data_root  / config.data["test_dir"],
        cache_path=cache_dir,
    )

    # Load trained ViT for prior extraction during dataset construction
    import torch
    from eye_vlm.classifier import TempScaling, get_topk_priors, load_vit_model
    vit = load_vit_model(args.vit_model)
    vit_best_dir = out_root / config.models["vit_best_dir"]
    ts_path = vit_best_dir / "temp_scaler.pt"
    ts: TempScaling | None = None
    if ts_path.exists():
        ts = TempScaling()
        ts.load_state_dict(torch.load(ts_path, map_location="cpu"))
        logger.info("Loaded temperature scaler (T=%.4f)", ts.temperature)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    def convert_to_conversation(sample: dict) -> dict:
        from PIL import Image
        from eye_vlm.gradcam import generate_rois
        from eye_vlm.vlm import build_vlm_messages

        try:
            image = Image.open(sample["image"]).convert("RGB")
            priors = get_topk_priors(vit, image, temp_scaler=ts, device=device)
            roi_paths = generate_rois(
                sample["image"], image, vit,
                top_class_idx=config.CLASS_TO_ID[priors[0].class_name],
                roi_dir=roi_dir / sample["split"],
                device=device,
            )
            roi_images = [Image.open(p).convert("RGB") for p in roi_paths]
        except Exception as e:
            logger.warning("Skipping %s: %s", sample["image"], e)
            return {"messages": []}

        import json
        ground_truth = json.dumps({
            "diagnosis":        sample["label"],
            "findings":         sample["findings"],
            "affected_regions": sample["affected_regions"],
            "disease_features": sample["disease_features"],
            "key_observations": sample["key_observations"],
        }, indent=2)

        messages = build_vlm_messages(image, priors, roi_images)
        messages.append({"role": "assistant", "content": [{"type": "text", "text": ground_truth}]})
        return {"messages": messages}

    logger.info("Converting dataset to VLM conversation format …")
    train_vlm = ds["train"].map(convert_to_conversation, remove_columns=ds["train"].column_names)
    val_vlm   = ds["validation"].map(convert_to_conversation, remove_columns=ds["validation"].column_names)
    # Filter empty (failed) samples
    train_vlm = train_vlm.filter(lambda x: len(x["messages"]) > 0)
    val_vlm   = val_vlm.filter(lambda x: len(x["messages"]) > 0)

    logger.info("Train: %d samples, Val: %d samples", len(train_vlm), len(val_vlm))

    # Load and configure VLM
    t = config.vlm_training
    vlm, tok = FastVisionModel.from_pretrained(
        config.models["vlm_base_id"],
        load_in_4bit=t["load_in_4bit"],
        use_gradient_checkpointing="unsloth",
    )
    vlm = FastVisionModel.get_peft_model(
        vlm,
        finetune_vision_layers=True,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=t["lora_r"],
        lora_alpha=t["lora_alpha"],
        lora_dropout=t["lora_dropout"],
        bias="none",
        random_state=config.SEED,
    )

    sft_cfg = SFTConfig(
        per_device_train_batch_size=t["batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        warmup_steps=t["warmup_steps"],
        num_train_epochs=t["num_epochs"],
        learning_rate=t["learning_rate"],
        weight_decay=t["weight_decay"],
        fp16=not is_bf16_supported(),
        bf16=is_bf16_supported(),
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=t["eval_steps"],
        save_strategy="steps",
        save_steps=t["save_steps"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        optim="adamw_bnb_8bit",
        lr_scheduler_type=t["lr_scheduler"],
        output_dir=str(vlm_out),
        remove_unused_columns=False,
        dataset_text_field="messages",
        max_seq_length=t["max_seq_len"],
        seed=config.SEED,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=vlm,
        tokenizer=tok,
        train_dataset=train_vlm,
        eval_dataset=val_vlm,
        args=sft_cfg,
    )

    logger.info("Fine-tuning VLM …")
    trainer.train()
    vlm.save_pretrained(str(vlm_out))
    tok.save_pretrained(str(vlm_out))
    logger.info("VLM saved to %s", vlm_out)

    if args.push_to_hub:
        from huggingface_hub import HfApi
        token = os.getenv("HF_TOKEN")
        if not token:
            raise SystemExit("Set HF_TOKEN environment variable to push to Hub")
        api = HfApi(token=token)
        api.create_repo(args.hub_repo, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(vlm_out), repo_id=args.hub_repo, repo_type="model")
        logger.info("VLM pushed to Hub: %s", args.hub_repo)

    logger.info("VLM training complete.")


if __name__ == "__main__":
    main()
