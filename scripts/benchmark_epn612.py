#!/usr/bin/env python3
"""Standalone EMG-EPN-612 online streaming benchmark (zero subject leakage).

Reproduces `benchmarks/results/epn612_online_benchmark.json` across the exact 8 unseen
validation subjects (384 trials) strictly disjoint from WaveFormer-Edge training subjects.

Download EMG-EPN-612 separately (not bundled in this repo) and pass `--data-root`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from waveformer_edge import CLASS_NAMES_6  # noqa: E402
from waveformer_edge.dataset import discover_epn612_subjects, load_raw_recording  # noqa: E402
from waveformer_edge.runtime_onnx import WaveFormerONNXClassifier  # noqa: E402


def _load_unseen_val_recordings(data_root: Path, calib_per_class: int = 2, test_per_class: int = 8):
    s25 = discover_epn612_subjects(data_root, epn_subset_percentage=0.25, val_split_ratio=0.10, seed=42)
    s100 = discover_epn612_subjects(data_root, epn_subset_percentage=1.00, val_split_ratio=0.10, seed=42)
    overlap = {p.parent.name for p in s25["val"]} & {p.parent.name for p in s100["train"]}
    if overlap:
        raise RuntimeError(f"Subject leakage detected: {sorted(overlap)}")

    by_subj_cls: dict[str, dict[int, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for p in sorted(s25["val"]):
        raw, gt = load_raw_recording(p, channels=8, num_classes=6)
        valid = gt[gt >= 0]
        if len(raw) < 220 or valid.size == 0:
            continue
        cls_id = int(np.max(valid))
        if 0 <= cls_id < 6:
            by_subj_cls[p.parent.name][cls_id].append(p)

    calib, test = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for subj in sorted(by_subj_cls):
        for cls_id in range(6):
            paths = sorted(by_subj_cls[subj].get(cls_id, []))
            for p in paths[:calib_per_class]:
                calib[subj][cls_id].append(load_raw_recording(p, channels=8, num_classes=6))
            for p in paths[calib_per_class : calib_per_class + test_per_class]:
                test[subj][cls_id].append(load_raw_recording(p, channels=8, num_classes=6))
    return calib, test


def _metrics(preds: list[int], targets: list[int]) -> dict[str, Any]:
    yt, yp = np.asarray(targets, dtype=np.int64), np.asarray(preds, dtype=np.int64)
    return {
        "step_acc": float(accuracy_score(yt, yp)),
        "balanced_acc": float(balanced_accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "per_class_acc": {CLASS_NAMES_6[c]: float(np.mean(yp[yt == c] == c)) if np.any(yt == c) else 0.0 for c in range(6)},
        "num_steps": int(len(yt)),
    }


def _eval_zero_shot(clf: WaveFormerONNXClassifier, test_data: dict, step_size: int = 20) -> dict[str, Any]:
    clf.clear_calibration()
    clf.prob_ema_alpha = 1.0
    w_len = int(clf.window_size)
    all_p, all_t = [], []
    trial_ok = trial_n = 0
    for subj in sorted(test_data):
        for cls_id in range(6):
            for raw, gt in test_data[subj].get(cls_id, []):
                wins, tgts = [], []
                for e in range(200, len(raw) + 1, step_size):
                    vt = gt[e - 20 : e]
                    vt = vt[(vt >= 0) & (vt < 6)]
                    if vt.size == 0:
                        continue
                    w = raw[e - w_len : e].T
                    w = (w - np.mean(w, axis=1, keepdims=True)) / 128.0
                    wins.append(w.astype(np.float32))
                    tgts.append(int(np.bincount(vt.astype(np.int64), minlength=6).argmax()))
                if not wins:
                    continue
                logits, _ = clf._run_backbone_batch(np.stack(wins, axis=0)[:, None, :, :])
                preds = np.argmax(logits, axis=-1).tolist()
                all_p.extend(preds)
                all_t.extend(tgts)
                pa = np.asarray(preds, dtype=np.int64)
                act = [i for i, y in enumerate(tgts) if y == cls_id]
                pred_tr = int(np.bincount(pa[act] if (cls_id > 0 and act) else pa, minlength=6).argmax())
                trial_ok += int(pred_tr == cls_id)
                trial_n += 1
    out = _metrics(all_p, all_t)
    out["trial_acc"] = float(trial_ok / max(1, trial_n))
    out["num_trials"] = trial_n
    return out


def _eval_calibrated(
    clf: WaveFormerONNXClassifier, calib_data: dict, test_data: dict, step_size: int = 20, rotate: bool = False
) -> dict[str, Any]:
    clf.prob_ema_alpha = 0.55
    w_len = int(clf.window_size)
    all_p, all_t = [], []
    onsets, offsets = [], []
    miss_on = miss_off = trial_ok = trial_n = b_calls = r_skips = 0
    for s_idx, subj in enumerate(sorted(test_data)):
        shift = ((s_idx * 3 + 1) % 8) if rotate else 0
        segs = {}
        for c in range(6):
            cl = []
            for raw, gt in calib_data[subj].get(c, []):
                seg = raw[gt == c] if c > 0 and np.any(gt == c) else raw
                cl.append(np.roll(seg.T, shift, axis=0) if shift else seg.T)
            if cl:
                segs[c] = cl
        clf.fit_user_calibration(segs)
        for cls_id in range(6):
            for raw, gt in test_data[subj].get(cls_id, []):
                cw = np.roll(raw.T, shift, axis=0) if shift else raw.T
                clf.reset()
                tp, tt, te = [], [], []
                for e in range(200, len(raw) + 1, step_size):
                    vt = gt[e - 20 : e]
                    vt = vt[(vt >= 0) & (vt < 6)]
                    if vt.size == 0:
                        continue
                    pid, _, _ = clf.predict_intent_step(cw[:, e - w_len : e])
                    tp.append(int(pid))
                    tt.append(int(np.bincount(vt.astype(np.int64), minlength=6).argmax()))
                    te.append(e)
                b_calls += int(clf._backbone_calls)
                r_skips += int(clf._rest_short_circuits)
                if not tp:
                    continue
                all_p.extend(tp)
                all_t.extend(tt)
                pa = np.asarray(tp, dtype=np.int64)
                act = [i for i, y in enumerate(tt) if y == cls_id]
                pred_tr = int(np.bincount(pa[act] if (cls_id > 0 and act) else pa, minlength=6).argmax())
                trial_ok += int(pred_tr == cls_id)
                trial_n += 1
                if cls_id > 0:
                    idx = np.where(gt == cls_id)[0]
                    if idx.size > 0:
                        gs, ge = int(idx[0]), int(idx[-1]) + 1
                        if gs >= 200:
                            hit = [e for p, e in zip(tp, te) if gs <= e <= ge and p == cls_id]
                            if hit:
                                onsets.append((hit[0] - gs) / 200.0 * 1000.0)
                            else:
                                miss_on += 1
                        if ge + 40 <= len(raw) and np.all(gt[ge : ge + 40] == 0):
                            hit_o = [e for p, e in zip(tp, te) if e >= ge and p == 0]
                            if hit_o:
                                offsets.append((hit_o[0] - ge) / 200.0 * 1000.0)
                            else:
                                miss_off += 1
    out = _metrics(all_p, all_t)
    out.update(
        {
            "trial_acc": float(trial_ok / max(1, trial_n)),
            "num_trials": trial_n,
            "rest_short_circuit_pct": float(100.0 * r_skips / max(1, b_calls + r_skips)),
            "onset_median_ms": float(np.median(onsets)) if onsets else None,
            "offset_median_ms": float(np.median(offsets)) if offsets else None,
            "missed_onsets": miss_on,
            "missed_offsets": miss_off,
        }
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce EMG-EPN-612 online streaming benchmark.")
    parser.add_argument("--data-root", type=Path, required=True, help="Path containing EMG-EPN-612/trainingJSON_user*")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "results" / "epn612_reproduced.json")
    parser.add_argument("--models", nargs="+", default=["base_int8", "edge_fp32", "edge_int8"])
    args = parser.parse_args()

    calib, test = _load_unseen_val_recordings(args.data_root)
    print(f"Loaded {len(test)} unseen subjects, {sum(len(v) for s in test.values() for v in s.values())} trials.")
    catalog = {
        "base_int8": ("waveformer_base_int8.onnx", [20]),
        "edge_fp32": ("waveformer_pi5_compact_fp32.onnx", [20, 10]),
        "edge_int8": ("waveformer_pi5_compact_int8.onnx", [20, 10]),
    }
    report: dict[str, Any] = {"unseen_subjects": sorted(test), "models": {}}
    t0 = time.monotonic()
    for key in args.models:
        fname, steps = catalog[key]
        clf = WaveFormerONNXClassifier(ROOT / "models" / fname, intra_op_num_threads=4)
        entry: dict[str, Any] = {}
        for step in steps:
            hz = int(round(200 / step))
            zs = _eval_zero_shot(clf, test, step_size=step)
            cc = _eval_calibrated(clf, calib, test, step_size=step, rotate=False)
            cr = _eval_calibrated(clf, calib, test, step_size=step, rotate=True)
            entry[f"cadence_{hz}hz"] = {"zero_shot": zs, "calibrated_canonical": cc, "calibrated_rotated": cr}
            print(
                f"[{key} @ {hz}Hz] ZS f1={zs['macro_f1']*100:.2f}% trial={zs['trial_acc']*100:.2f}% | "
                f"Cal f1={cc['macro_f1']*100:.2f}% onset={cc['onset_median_ms']:.0f}ms "
                f"offset={cc['offset_median_ms']:.0f}ms rest_skip={cc['rest_short_circuit_pct']:.1f}%"
            )
        report["models"][key] = entry
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {args.output} ({time.monotonic() - t0:.1f}s)")


if __name__ == "__main__":
    main()
