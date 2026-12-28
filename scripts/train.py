#!/usr/bin/env python3
"""Train WaveFormer-Base or WaveFormer-Edge on EMG-EPN-612 (subject-disjoint)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from waveformer_edge.dataset import WaveFormerDataset, discover_epn612_subjects  # noqa: E402
from waveformer_edge.model import WaveFormer, count_parameters  # noqa: E402
from waveformer_edge.trainer import WaveFormerTrainer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WaveFormer on EMG-EPN-612")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "waveformer_edge.yaml")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    prep, mcfg, tcfg = cfg["preprocessing"], cfg["model"], cfg["train"]
    data_root = args.data_root or Path(tcfg["data_root"])
    seed = int(tcfg.get("seeds", [42])[0])
    torch.manual_seed(seed)
    np.random.seed(seed)

    splits = discover_epn612_subjects(
        data_root=data_root,
        epn_subset_percentage=float(tcfg.get("epn_subset_percentage", 1.0)),
        val_split_ratio=float(tcfg.get("val_split_ratio", 0.10)),
        seed=seed,
    )
    if not splits["train"]:
        raise RuntimeError(f"No EMG-EPN-612 trainingJSON_user* folders found under {data_root}")

    win_sz = int(mcfg["window_size"])
    chans = int(mcfg["channels"])
    n_cls = int(mcfg["num_classes"])
    cache_dir = Path(tcfg.get("cache_dir", "data/cache"))

    train_ds = WaveFormerDataset(
        splits["train"],
        window_size=win_sz,
        channels=chans,
        num_classes=n_cls,
        scale_divisor=float(prep["scale_divisor"]),
        hand_choice=str(prep["hand_choice"]),
        remove_dc=bool(prep["remove_dc"]),
        stride=int(tcfg.get("window_stride", 40)),
        train=True,
        rescaling_range=tuple(tcfg.get("rescaling_range", [0.55, 1.80])),
        jitter_sigma=float(tcfg.get("jitter_sigma", 0.004)),
        channel_roll_prob=float(tcfg.get("channel_roll_prob", 0.0)),
        channel_roll_max=int(tcfg.get("channel_roll_max", 1)),
        cache_dir=cache_dir,
        seed=seed,
    )
    val_ds = WaveFormerDataset(
        splits["val"],
        window_size=win_sz,
        channels=chans,
        num_classes=n_cls,
        scale_divisor=float(prep["scale_divisor"]),
        hand_choice=str(prep["hand_choice"]),
        remove_dc=bool(prep["remove_dc"]),
        stride=int(tcfg.get("window_stride", 40)),
        train=False,
        cache_dir=cache_dir,
        seed=seed,
    )

    counts = train_ds.class_counts()
    total_cnt = max(1, sum(counts))
    raw_w = [(total_cnt / max(1, n_cls * c)) ** 0.5 if c > 0 else 1.0 for c in counts]
    mean_w = float(np.mean(raw_w))
    class_weights = [w / max(1e-6, mean_w) for w in raw_w]

    model = WaveFormer(
        channels=chans,
        num_classes=n_cls,
        window_size=win_sz,
        patch_size=tuple(mcfg["patch_size"]),
        input_channels=int(mcfg.get("input_channels", 1)),
        embed_dim=int(mcfg["embed_dim"]),
        depth=int(mcfg["depth"]),
        num_heads=int(mcfg["num_heads"]),
        mlp_ratio=float(mcfg.get("mlp_ratio", 2.0)),
        wt_levels=int(mcfg.get("wt_levels", 2)),
        wt_type=str(mcfg.get("wt_type", "db1")),
        wt_kernel_size=int(mcfg.get("wt_kernel_size", 3)),
        highfreq_dropout=float(mcfg.get("highfreq_dropout", 0.1)),
        dropout=float(mcfg.get("dropout", 0.1)),
        drop_path=float(mcfg.get("drop_path", 0.05)),
    )
    pinfo = count_parameters(model)
    print(f"Model params: {pinfo['total']:,} | Train windows: {len(train_ds)} | Val windows: {len(val_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=int(tcfg.get("batch_size", 256)), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=int(tcfg.get("batch_size", 256)), shuffle=False) if len(val_ds) else None

    trainer = WaveFormerTrainer(
        model=model,
        lr=float(tcfg.get("lr", 8e-4)),
        min_lr=float(tcfg.get("min_lr", 1e-6)),
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
        warmup_epochs=int(tcfg.get("warmup_epochs", 3)),
        label_smoothing=float(tcfg.get("label_smoothing", 0.05)),
        grad_clip=float(tcfg.get("grad_clip", 1.0)),
        class_weights=class_weights,
        device=args.device or str(tcfg.get("device", "auto")),
    )
    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=int(args.epochs or tcfg.get("epochs", 20)),
        output_dir=args.output_dir,
        args_dict={**mcfg, **prep},
    )
    (args.output_dir / "summary.json").write_text(json.dumps({"params": pinfo, "epochs": len(history)}, indent=2))
    print(f"Saved best checkpoint to {args.output_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()
