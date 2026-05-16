"""CLI: train the SwinV2 ViT classifier and push to HuggingFace Hub."""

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

    parser = argparse.ArgumentParser(description="Train SwinV2 ViT eye disease classifier")
    parser.add_argument("--data-root", default=os.getenv("EYE_DATA_ROOT", config.data["root"]))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-repo", default=config.models["vit_repo_id"])
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_root  = Path(args.output_dir or config.models["output_root"])
    vit_out   = out_root / config.models["vit_output_dir"]
    vit_best  = out_root / config.models["vit_best_dir"]
    cache_dir = out_root / config.data["hf_cache_dir"]

    logger.info("Building dataset from %s …", data_root)
    from eye_vlm.dataset import build_transforms, compute_class_weights, create_hf_dataset, make_transform_fn
    ds = create_hf_dataset(
        train_folder=data_root / config.data["train_dir"],
        val_folder=data_root   / config.data["val_dir"],
        test_folder=data_root  / config.data["test_dir"],
        cache_path=cache_dir,
    )

    train_tfms, val_tfms = build_transforms()
    ds["train"]       = ds["train"].map(make_transform_fn(train_tfms), batched=True, batch_size=32)
    ds["validation"]  = ds["validation"].map(make_transform_fn(val_tfms), batched=True, batch_size=32)
    ds["calibration"] = ds["calibration"].map(make_transform_fn(val_tfms), batched=True, batch_size=32)
    for split in ds:
        ds[split].set_format("torch", columns=["pixel_values", "label_id"])

    logger.info("Loading base ViT model …")
    from eye_vlm.classifier import build_training_args, compute_metrics, load_vit_model
    model = load_vit_model(config.models["vit_base_id"])

    import torch
    import torch.nn as nn
    from transformers import Trainer

    class_weights = torch.tensor(compute_class_weights(ds["train"]), dtype=torch.float32)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("label_id")
            outputs = model(**inputs)
            loss = nn.CrossEntropyLoss(weight=class_weights.to(model.device))(
                outputs.logits, labels
            )
            return (loss, outputs) if return_outputs else loss

    training_args = build_training_args(vit_out)
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        compute_metrics=compute_metrics,
    )

    logger.info("Training ViT …")
    trainer.train()
    trainer.save_model(str(vit_best))
    logger.info("Best model saved to %s", vit_best)

    # Fit temperature scaler on calibration set (NOT val)
    logger.info("Fitting temperature scaling on calibration set …")
    from eye_vlm.classifier import fit_temperature
    ts = fit_temperature(model, ds["calibration"])
    torch.save(ts.state_dict(), vit_best / "temp_scaler.pt")
    logger.info("Temperature scaler saved (T=%.4f)", ts.temperature)

    if args.push_to_hub:
        logger.info("Pushing to Hub: %s …", args.hub_repo)
        trainer.push_to_hub(args.hub_repo)

    logger.info("ViT training complete.")


if __name__ == "__main__":
    main()
