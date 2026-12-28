"""EMG-EPN-612 subject-disjoint window dataset with circular pod-roll augmentation."""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from waveformer_edge.preprocess import preprocess_waveformer_window


def _extract_emg_and_gt_from_csv(path: Path, channels: int) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    emg_cols: list[object] = []
    for prefix in ("emg_", "emg", "ch_", "ch", "channel_"):
        cand = [cols_lower[f"{prefix}{i}"] for i in range(channels) if f"{prefix}{i}" in cols_lower]
        if len(cand) == channels:
            emg_cols = cand
            break
    if not emg_cols:
        excluded = {"gt", "label", "action", "target", "timestamp", "time", "index", "unnamed: 0"}
        emg_cols = [
            c
            for c in df.columns
            if str(c).strip().lower() not in excluded and pd.api.types.is_numeric_dtype(df[c])
        ][:channels]
    raw_emg = df[emg_cols].to_numpy(dtype=np.float32)
    gt_col = next((cols_lower[k] for k in ("gt", "label", "action", "target") if k in cols_lower), None)
    actions = (
        np.full(len(df), -1, dtype=np.int64)
        if gt_col is None
        else pd.to_numeric(df[gt_col], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
    )
    return raw_emg, actions


def _extract_emg_and_gt_from_npy(path: Path, channels: int) -> tuple[np.ndarray, np.ndarray]:
    arr = np.load(path)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array in {path}, got {arr.shape}")
    if arr.shape[1] == channels + 1:
        return arr[:, 1 : 1 + channels].astype(np.float32), arr[:, 0].astype(np.int64)
    if arr.shape[1] == channels:
        return arr[:, :channels].astype(np.float32), np.full(arr.shape[0], -1, dtype=np.int64)
    raise ValueError(f"Unexpected column count in {path}: {arr.shape}")


def load_raw_recording(path: str | Path, channels: int = 8, num_classes: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Load raw unscaled sEMG ``(T, C)`` float32 and valid labels ``(T,)`` int64."""
    p = Path(path)
    if p.suffix.lower() == ".csv":
        raw_emg, actions = _extract_emg_and_gt_from_csv(p, channels)
    elif p.suffix.lower() == ".npy":
        raw_emg, actions = _extract_emg_and_gt_from_npy(p, channels)
    else:
        raise ValueError(f"Unsupported format {p.suffix!r} for {p}")
    valid = (actions >= 0) & (actions < int(num_classes))
    return raw_emg, np.where(valid, actions, -1).astype(np.int64, copy=False)


def discover_epn612_subjects(
    data_root: str | Path,
    epn_subset_percentage: float = 1.0,
    val_split_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, list[Path]]:
    """Subject-disjoint train/val split over ``EMG-EPN-612/trainingJSON_user*`` folders."""
    root = Path(data_root)
    epn_root = root / "EMG-EPN-612" if (root / "EMG-EPN-612").is_dir() else root
    if not epn_root.is_dir():
        return {"train": [], "val": []}

    user_dirs = sorted(
        e.path for e in os.scandir(epn_root) if e.is_dir() and e.name.lower().startswith("trainingjson_user")
    )
    if len(user_dirs) < 2:
        return {"train": [], "val": []}

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(user_dirs))
    keep = min(len(user_dirs), max(2, int(round(len(user_dirs) * min(1.0, max(0.01, epn_subset_percentage))))))
    selected = [Path(user_dirs[int(i)]) for i in perm[:keep]]
    n_val = max(1, min(len(selected) - 1, int(round(len(selected) * val_split_ratio)))) if val_split_ratio > 0 else 0

    def _collect(dirs: Sequence[Path]) -> list[Path]:
        out: list[Path] = []
        for d in dirs:
            for e in sorted(os.scandir(d), key=lambda x: x.name):
                if e.is_file() and e.name.lower().endswith((".npy", ".csv")):
                    out.append(Path(e.path))
        return out

    return {"train": _collect(selected[n_val:]), "val": _collect(selected[:n_val])}


def extract_windows(
    raw_emg: np.ndarray,
    gt: np.ndarray,
    window_size: int,
    channels: int = 8,
    num_classes: int = 6,
    scale_divisor: float = 128.0,
    hand_choice: str = "right",
    remove_dc: bool = True,
    stride: int = 40,
    include_pre_rest: bool = True,
) -> tuple[list[np.ndarray], list[int]]:
    """Extract balanced sustained, onset-edge, pre-rest, and offset-release windows ``(C, W)``."""
    t_len = raw_emg.shape[0]
    if t_len == 0:
        return [], []
    if t_len < window_size:
        reps = (window_size // t_len) + 1
        raw_emg = np.tile(raw_emg, (reps, 1))[:window_size]
        gt = np.tile(gt, reps)[:window_size]
        t_len = window_size

    def _cond(slc: np.ndarray) -> np.ndarray:
        return preprocess_waveformer_window(
            slc, scale_divisor=scale_divisor, hand_choice=hand_choice, remove_dc=remove_dc, channels=channels
        ).T

    windows: list[np.ndarray] = []
    labels: list[int] = []
    valid_gt = gt[gt >= 0]
    if valid_gt.size == 0:
        return [], []

    active_cls = int(np.max(valid_gt))
    if active_cls <= 0:
        starts = sorted({0, max(0, (t_len - window_size) // 2), max(0, t_len - window_size)})
        if t_len >= window_size + 100 and len(starts) == 3:
            starts = [50, max(0, (t_len - window_size) // 2), max(0, t_len - window_size - 50)]
        for s in starts:
            windows.append(_cond(raw_emg[s : s + window_size]))
            labels.append(0)
        return windows, labels

    idx = np.where(gt == active_cls)[0]
    g_start, g_end = int(idx[0]), int(idx[-1]) + 1
    act_len = g_end - g_start

    # 1. Sustained active window (oversample Open / class 1 by 2x to address weak recall)
    if act_len >= window_size:
        s_sus = min(max(0, g_start + (act_len - window_size) // 2), t_len - window_size)
        act_seg = raw_emg[s_sus : s_sus + window_size]
        windows.append(_cond(act_seg))
        labels.append(active_cls)
        if active_cls == 1:
            windows.append(_cond(np.roll(act_seg, shift=max(1, len(act_seg) // 2), axis=0)))
            labels.append(active_cls)
    else:
        seg = raw_emg[g_start:g_end]
        reps = (window_size // len(seg)) + 1
        windows.append(_cond(np.tile(seg, (reps, 1))[:window_size]))
        labels.append(active_cls)
        if active_cls == 1:
            rolled = np.roll(seg, shift=max(1, len(seg) // 2), axis=0)
            windows.append(_cond(np.tile(rolled, (reps, 1))[:window_size]))
            labels.append(active_cls)

    # 2. Natural centered gesture window
    s_nat = min(max(0, (g_start + g_end) // 2 - window_size // 2), t_len - window_size)
    windows.append(_cond(raw_emg[s_nat : s_nat + window_size]))
    labels.append(active_cls)

    # 3. Onset-edge window (~65% trailing active gesture for fast reaction)
    onset_tail = min(act_len, max(1, int(round(0.65 * window_size))))
    e_onset = min(t_len, max(window_size, g_start + onset_tail))
    s_onset = e_onset - window_size
    if s_onset != s_nat and g_start < e_onset:
        windows.append(_cond(raw_emg[s_onset:e_onset]))
        labels.append(active_cls)
    else:
        s_alt = min(max(0, g_end - window_size), t_len - window_size)
        windows.append(_cond(raw_emg[s_alt : s_alt + window_size]))
        labels.append(active_cls)

    # 4. Pre-onset / post-offset pure Rest window
    if include_pre_rest:
        if g_start >= window_size + 15:
            s_rest = max(0, g_start - window_size - 15)
            if np.all(gt[s_rest : s_rest + window_size] == 0):
                windows.append(_cond(raw_emg[s_rest : s_rest + window_size]))
                labels.append(0)
        elif (t_len - g_end) >= window_size + 30:
            s_rest = g_end + 30
            if s_rest + window_size <= t_len and np.all(gt[s_rest : s_rest + window_size] == 0):
                windows.append(_cond(raw_emg[s_rest : s_rest + window_size]))
                labels.append(0)

    # 5. Offset-to-relax cooldown window (prevents hanging in previous gesture after release)
    release_tail = min(90, max(35, int(round(0.55 * window_size))))
    e_rel = g_end + release_tail
    if window_size <= e_rel <= t_len and np.all(gt[g_end:e_rel] == 0):
        windows.append(_cond(raw_emg[e_rel - window_size : e_rel]))
        labels.append(0)

    return windows, labels


class WaveFormerDataset(Dataset):
    """RAM-cached WaveFormer dataset with amplitude, noise, temporal shift, and pod-roll aug."""

    def __init__(
        self,
        file_paths: Sequence[str | Path],
        window_size: int = 100,
        channels: int = 8,
        num_classes: int = 6,
        scale_divisor: float = 128.0,
        hand_choice: str = "right",
        remove_dc: bool = True,
        stride: int = 40,
        train: bool = True,
        rescaling_range: tuple[float, float] = (0.55, 1.80),
        jitter_sigma: float = 0.004,
        channel_roll_prob: float = 0.30,
        channel_roll_max: int = 1,
        cache_dir: str | Path | None = None,
        seed: int = 42,
    ) -> None:
        self.file_paths = [Path(p) for p in file_paths]
        self.window_size = int(window_size)
        self.channels = int(channels)
        self.num_classes = int(num_classes)
        self.scale_divisor = float(scale_divisor)
        self.hand_choice = str(hand_choice)
        self.remove_dc = bool(remove_dc)
        self.stride = max(1, int(stride))
        self.train = bool(train)
        self.rescaling_range = (float(rescaling_range[0]), float(rescaling_range[1]))
        self.jitter_sigma = float(jitter_sigma)
        self.channel_roll_prob = float(channel_roll_prob)
        self.channel_roll_max = max(0, int(channel_roll_max))
        self._rng = np.random.default_rng(int(seed))
        self.x_data, self.y_data = self._load_or_build(cache_dir)

    def _cache_file(self, cache_dir: str | Path) -> Path:
        sig = f"v2|w={self.window_size}|c={self.channels}|k={self.num_classes}|dc={self.remove_dc}|tr={self.train}|n={len(self.file_paths)}"
        h = hashlib.sha256(sig.encode())
        for p in self.file_paths[:5] + self.file_paths[-5:]:
            h.update(str(p).encode())
        return Path(cache_dir) / f"waveformer_{'train' if self.train else 'val'}_{h.hexdigest()[:12]}.pt"

    def _load_or_build(self, cache_dir: str | Path | None) -> tuple[torch.Tensor, torch.Tensor]:
        cache_path = self._cache_file(cache_dir) if cache_dir and len(self.file_paths) > 100 else None
        if cache_path and cache_path.is_file():
            payload = torch.load(cache_path, map_location="cpu", weights_only=True)
            return payload["x"], payload["y"]

        def _proc(item: tuple[int, Path]) -> tuple[list[np.ndarray], list[int]]:
            idx_i, p = item
            try:
                raw, gt = load_raw_recording(p, self.channels, self.num_classes)
            except Exception:
                return [], []
            return extract_windows(
                raw,
                gt,
                window_size=self.window_size,
                channels=self.channels,
                num_classes=self.num_classes,
                scale_divisor=self.scale_divisor,
                hand_choice=self.hand_choice,
                remove_dc=self.remove_dc,
                stride=self.stride,
                include_pre_rest=not self.train or (idx_i % 2 == 0),
            )

        items = list(enumerate(self.file_paths))
        wins: list[np.ndarray] = []
        lbls: list[int] = []
        if len(items) > 50:
            with ThreadPoolExecutor(max_workers=16) as pool:
                for w_l, y_l in tqdm(pool.map(_proc, items, chunksize=32), total=len(items), desc="Extracting windows"):
                    wins.extend(w_l)
                    lbls.extend(y_l)
        else:
            for item in items:
                w_l, y_l = _proc(item)
                wins.extend(w_l)
                lbls.extend(y_l)

        x_t = torch.from_numpy(np.stack(wins, axis=0)).to(torch.float16) if wins else torch.zeros((0, self.channels, self.window_size), dtype=torch.float16)
        y_t = torch.from_numpy(np.asarray(lbls, dtype=np.int64)) if lbls else torch.zeros((0,), dtype=torch.long)
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"x": x_t, "y": y_t}, cache_path)
        return x_t, y_t

    def class_counts(self) -> list[int]:
        return [int(c) for c in torch.bincount(self.y_data, minlength=self.num_classes).tolist()]

    def __len__(self) -> int:
        return int(self.y_data.numel())

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.x_data[idx].to(dtype=torch.float32)
        y = self.y_data[idx]
        if self.train:
            lo, hi = self.rescaling_range
            global_gain = float(np.exp(self._rng.uniform(np.log(lo), np.log(hi))))
            ch_gain = torch.from_numpy(self._rng.uniform(0.85, 1.15, size=(self.channels, 1)).astype(np.float32))
            x = x * (global_gain * ch_gain)
            if self.jitter_sigma > 0.0:
                x = x + torch.randn_like(x) * self.jitter_sigma
            if self._rng.random() < 0.5:
                shift = int(self._rng.integers(-15, 16))
                if shift != 0:
                    x = torch.roll(x, shifts=shift, dims=-1)
            if self.channel_roll_prob > 0.0 and self.channel_roll_max > 0 and self._rng.random() < self.channel_roll_prob:
                cs = int(self._rng.integers(-self.channel_roll_max, self.channel_roll_max + 1))
                if cs != 0:
                    x = torch.roll(x, shifts=cs, dims=0)
            if self.remove_dc:
                x = x - x.mean(dim=-1, keepdim=True)
        return x.unsqueeze(0), y
