"""Minimal PyTorch trainer for WaveFormer / WaveFormer-Edge with slim checkpoints."""

from __future__ import annotations

import csv
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from waveformer_edge import CLASS_NAMES_6
from waveformer_edge.model import WaveFormer


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 1e-3,
) -> LambdaLR:
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, int(warmup_steps))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps + 1)
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
        return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _metrics(logits: np.ndarray, targets: np.ndarray, num_classes: int) -> dict[str, Any]:
    if len(targets) == 0:
        return {"val_acc": 0.0, "val_balanced_acc": 0.0, "val_macro_f1": 0.0, "val_auroc": 0.0, "per_class_acc": {}}
    probs = torch.softmax(torch.from_numpy(logits).float(), dim=-1).numpy()
    preds = np.argmax(probs, axis=-1)
    cm = confusion_matrix(targets, preds, labels=list(range(num_classes)))
    per_cls = {
        CLASS_NAMES_6[c]: float(cm[c, c] / cm[c].sum()) if cm[c].sum() > 0 else 0.0 for c in range(num_classes)
    }
    try:
        auroc = float(roc_auc_score(targets, probs, multi_class="ovr", average="macro")) if len(np.unique(targets)) == num_classes else 0.0
    except Exception:
        auroc = 0.0
    return {
        "val_acc": float(accuracy_score(targets, preds)),
        "val_balanced_acc": float(balanced_accuracy_score(targets, preds)),
        "val_macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
        "val_precision": float(precision_score(targets, preds, average="macro", zero_division=0)),
        "val_recall": float(recall_score(targets, preds, average="macro", zero_division=0)),
        "val_auroc": auroc,
        "per_class_acc": per_cls,
        "confusion_matrix": cm.tolist(),
    }


def save_slim_checkpoint(
    path: str | Path,
    model: WaveFormer,
    args_dict: dict[str, Any],
    epoch: int,
    best_score: float,
    metrics: dict[str, Any],
) -> Path:
    """Save weights-only checkpoint (omits AdamW optimizer buffers for ~3x smaller .pt files)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "waveformer",
            "model_state_dict": model.state_dict(),
            "model_info": {},
            "args_dict": dict(args_dict),
            "class_names": list(CLASS_NAMES_6[: model.num_classes]),
            "epoch": int(epoch),
            "best_score": float(best_score),
            "metrics": dict(metrics),
        },
        out,
    )
    return out


class WaveFormerTrainer:
    def __init__(
        self,
        model: WaveFormer,
        lr: float = 8e-4,
        min_lr: float = 1e-6,
        weight_decay: float = 0.01,
        warmup_epochs: int = 3,
        label_smoothing: float = 0.05,
        grad_clip: float = 1.0,
        class_weights: Sequence[float] | None = None,
        device: str = "auto",
    ) -> None:
        self.device = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) or (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.model = model.to(self.device)
        self.lr, self.min_lr = float(lr), float(min_lr)
        self.warmup_epochs = int(warmup_epochs)
        self.grad_clip = float(grad_clip)
        cw = torch.as_tensor(class_weights, dtype=torch.float32, device=self.device) if class_weights is not None else None
        self.criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=float(label_smoothing))
        self.optimizer = AdamW(self.model.parameters(), lr=self.lr, weight_decay=float(weight_decay))
        self.scheduler: LambdaLR | None = None
        self._use_bf16 = bool(self.device.type == "cuda" and torch.cuda.is_bf16_supported())

    def _amp(self):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16) if self._use_bf16 else nullcontext()

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        epochs: int,
        output_dir: str | Path,
        args_dict: dict[str, Any],
    ) -> list[dict[str, float]]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        total_steps = max(1, epochs * max(1, len(train_loader)))
        warmup_steps = max(0, int(round(self.warmup_epochs * max(1, len(train_loader)))))
        self.scheduler = build_cosine_warmup_scheduler(
            self.optimizer, total_steps, warmup_steps, max(1e-5, self.min_lr / max(1e-9, self.lr))
        )

        best_score = -1.0
        history: list[dict[str, float]] = []
        for ep in range(1, epochs + 1):
            self.model.train()
            loss_sum, correct, total = 0.0, 0, 0
            for xb, yb in train_loader:
                xb = xb.to(self.device, dtype=torch.float32, non_blocking=True)
                yb = yb.to(self.device, dtype=torch.long, non_blocking=True)
                self.optimizer.zero_grad(set_to_none=True)
                with self._amp():
                    logits = self.model(xb)
                    loss = self.criterion(logits, yb)
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
                self.scheduler.step()
                n = int(yb.size(0))
                loss_sum += float(loss.detach().item()) * n
                correct += int((logits.detach().argmax(-1) == yb).sum().item())
                total += n

            val_m: dict[str, Any] = {"val_loss": loss_sum / max(1, total), "val_acc": correct / max(1, total), "val_balanced_acc": correct / max(1, total), "val_macro_f1": correct / max(1, total), "val_auroc": 0.0}
            if val_loader is not None:
                self.model.eval()
                vl_sum, vn = 0.0, 0
                l_all, t_all = [], []
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb = xb.to(self.device, dtype=torch.float32, non_blocking=True)
                        yb = yb.to(self.device, dtype=torch.long, non_blocking=True)
                        with self._amp():
                            logits = self.model(xb)
                            vl_sum += float(F.cross_entropy(logits, yb, reduction="sum").item())
                        vn += int(yb.size(0))
                        l_all.append(logits.float().cpu().numpy())
                        t_all.append(yb.cpu().numpy())
                val_m = _metrics(np.concatenate(l_all), np.concatenate(t_all), self.model.num_classes)
                val_m["val_loss"] = vl_sum / max(1, vn)

            row = {
                "epoch": float(ep),
                "train_loss": loss_sum / max(1, total),
                "train_acc": correct / max(1, total),
                "val_loss": float(val_m["val_loss"]),
                "val_acc": float(val_m["val_acc"]),
                "val_balanced_acc": float(val_m["val_balanced_acc"]),
                "val_macro_f1": float(val_m["val_macro_f1"]),
                "val_auroc": float(val_m["val_auroc"]),
                "lr": float(self.optimizer.param_groups[0]["lr"]),
            }
            history.append(row)
            print(
                f"[Epoch {ep:2d}/{epochs}] tr_loss={row['train_loss']:.4f} tr_acc={row['train_acc']:.4f} | "
                f"va_loss={row['val_loss']:.4f} va_acc={row['val_acc']:.4f} va_f1={row['val_macro_f1']:.4f}",
                flush=True,
            )
            if row["val_macro_f1"] >= best_score:
                best_score = row["val_macro_f1"]
                save_slim_checkpoint(out / "best_model.pt", self.model, args_dict, ep, best_score, val_m)

        with (out / "history.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)
        return history
