"""ViT classifier: SwinV2 fine-tuning, temperature scaling, and top-k priors."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from PIL import Image
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, AutoModelForImageClassification, Trainer, TrainingArguments

from eye_vlm import config
from eye_vlm.dataset import build_transforms, make_transform_fn

logger = logging.getLogger(__name__)


# ── Temperature Scaling ────────────────────────────────────────────────────────

class TempScaling(nn.Module):
    def __init__(self, init_T: float = 1.0):
        super().__init__()
        self.log_T = nn.Parameter(torch.tensor(float(init_T)).log().unsqueeze(0))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.log_T.exp()

    @property
    def temperature(self) -> float:
        return float(self.log_T.exp().item())


def fit_temperature(
    model: nn.Module,
    calibration_ds: Dataset,
    device: str | torch.device | None = None,
    batch_size: int = 64,
) -> TempScaling:
    """Fit temperature scalar on the CALIBRATION set (not val/test).

    Uses LBFGS to minimize NLL. Returns fitted TempScaling module.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)

    _, val_tfms = build_transforms()
    transform_fn = make_transform_fn(val_tfms)
    ds = calibration_ds.map(transform_fn, batched=True, batch_size=32,
                             remove_columns=["image"])
    ds.set_format("torch", columns=["pixel_values", "label_id"])
    loader = DataLoader(ds, batch_size=batch_size)

    all_logits, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            px = batch["pixel_values"].to(device)
            out = model(pixel_values=px)
            all_logits.append(out.logits.cpu())
            all_labels.append(batch["label_id"].cpu())

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)

    ts = TempScaling(init_T=1.0)
    optimizer = torch.optim.LBFGS(ts.parameters(), lr=0.01, max_iter=50)
    criterion = nn.CrossEntropyLoss()

    def _step():
        optimizer.zero_grad()
        loss = criterion(ts(logits), labels)
        loss.backward()
        return loss

    optimizer.step(_step)
    logger.info("Temperature scaling fitted: T=%.4f", ts.temperature)
    return ts


# ── Prior extraction ────────────────────────────────────────────────────────────

class Prior(NamedTuple):
    class_name: str
    probability: float
    rank: int


def get_topk_priors(
    model: nn.Module,
    image: Image.Image,
    temp_scaler: TempScaling | None = None,
    k: int | None = None,
    device: str | torch.device | None = None,
) -> list[Prior]:
    """Run ViT inference and return top-k calibrated disease priors."""
    k = k or config.inference["top_k_priors"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)

    processor = AutoImageProcessor.from_pretrained(config.models["vit_base_id"])
    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        logits = model(**inputs).logits
        if temp_scaler is not None:
            logits = temp_scaler(logits)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu()

    topk = torch.topk(probs, k=min(k, config.NUM_CLASSES))
    return [
        Prior(
            class_name=config.ID_TO_CLASS[int(idx)],
            probability=float(prob),
            rank=rank + 1,
        )
        for rank, (prob, idx) in enumerate(zip(topk.values, topk.indices))
    ]


# ── Model loading & training ────────────────────────────────────────────────────

def load_vit_model(
    repo_or_path: str | None = None,
    num_labels: int = config.NUM_CLASSES,
) -> nn.Module:
    """Load SwinV2 model from HuggingFace Hub or local path."""
    mid = repo_or_path or config.models["vit_repo_id"]
    try:
        model = AutoModelForImageClassification.from_pretrained(
            mid,
            num_labels=num_labels,
            id2label=config.ID_TO_CLASS,
            label2id=config.CLASS_TO_ID,
            ignore_mismatched_sizes=True,
        )
        logger.info("Loaded ViT from %s", mid)
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load ViT model from '{mid}': {e}") from e


def compute_metrics(eval_pred) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy":  accuracy_score(labels, preds),
        "f1_macro":  f1_score(labels, preds, average="macro", zero_division=0),
        "precision": precision_score(labels, preds, average="macro", zero_division=0),
        "recall":    recall_score(labels, preds, average="macro", zero_division=0),
    }


def build_training_args(output_dir: str | Path) -> TrainingArguments:
    t = config.vit_training
    return TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=t["batch_size_train"],
        per_device_eval_batch_size=t["batch_size_eval"],
        learning_rate=t["learning_rate"],
        num_train_epochs=t["num_epochs"],
        lr_scheduler_type=t["lr_scheduler"],
        warmup_ratio=t["warmup_ratio"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=t["metric_for_best"],
        greater_is_better=True,
        fp16=t["fp16"],
        seed=t["seed"],
        remove_unused_columns=False,
        logging_steps=20,
        report_to="none",
    )
