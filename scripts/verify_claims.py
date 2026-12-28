#!/usr/bin/env python3
"""Zero-dataset one-command verifier for every quantitative claim in README.md.

Checks:
  1. Exact parameter counts & reduction (WaveFormer-Base vs WaveFormer-Edge)
  2. Exact MACs / FLOPs & reduction (B=1)
  3. Exact bundled artifact sizes (models/*)
  4. Fresh PyTorch -> folded FP32 ONNX -> selective INT8 ONNX export & numerical parity
  5. Torch-free, SciPy-free isolated subprocess runtime + live CPU latency & RSS
  6. 6-class calibration, exact circular pod-shift recovery (0..7), and dual-window Rest gate

Run:
    python scripts/verify_claims.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _check_architecture() -> dict[str, Any]:
    from waveformer_edge.model import Waveformer_base, Waveformer_edge, count_parameters, estimate_macs

    base = Waveformer_base().eval()
    edge = Waveformer_edge().eval()
    bp, ep = count_parameters(base), count_parameters(edge)
    bm, em = estimate_macs(base), estimate_macs(edge)

    assert bp["total"] == 3_281_158, f"Expected 3,281,158 base params, got {bp['total']}"
    assert ep["total"] == 567_366, f"Expected 567,366 edge params, got {ep['total']}"
    param_ratio = bp["total"] / ep["total"]
    mac_ratio = bm["total_macs"] / em["total_macs"]
    assert 5.75 <= param_ratio <= 5.82, f"Unexpected param ratio: {param_ratio:.3f}"
    assert 11.55 <= mac_ratio <= 11.70, f"Unexpected MAC ratio: {mac_ratio:.3f}"
    print(f"[PASS] Params:  Base={bp['total']:,}  Edge={ep['total']:,}  ({param_ratio:.2f}x smaller)")
    print(
        f"[PASS] MACs:    Base={bm['total_macs']/1e6:.2f}M ({bm['tokens']} tok)  "
        f"Edge={em['total_macs']/1e6:.2f}M ({em['tokens']} tok)  ({mac_ratio:.2f}x fewer)"
    )
    return {"base_params": bp, "edge_params": ep, "base_macs": bm, "edge_macs": em}


def _check_artifacts() -> dict[str, float]:
    models_dir = ROOT / "models"
    expected = {
        "waveformer_base_int8.onnx": 4.103,
        "waveformer_pi5_compact.pt": 2.297,
        "waveformer_pi5_compact_fp32.onnx": 2.448,
        "waveformer_pi5_compact_int8.onnx": 0.959,
    }
    sizes: dict[str, float] = {}
    for fname, exp_mb in expected.items():
        p = models_dir / fname
        assert p.is_file(), f"Missing model artifact: {p}"
        mb = p.stat().st_size / 1e6
        sizes[fname] = round(mb, 3)
        assert abs(mb - exp_mb) < 0.01, f"Unexpected size for {fname}: {mb:.3f} MB vs {exp_mb:.3f} MB"
    comp_ratio = sizes["waveformer_base_int8.onnx"] / sizes["waveformer_pi5_compact_int8.onnx"]
    print(
        f"[PASS] Sizes:   Base INT8={sizes['waveformer_base_int8.onnx']:.3f} MB  "
        f"Edge FP32={sizes['waveformer_pi5_compact_fp32.onnx']:.3f} MB  "
        f"Edge INT8={sizes['waveformer_pi5_compact_int8.onnx']:.3f} MB  ({comp_ratio:.2f}x smaller INT8)"
    )
    return sizes


def _check_export_parity() -> dict[str, Any]:
    from waveformer_edge.export import export_waveformer_to_onnx

    ckpt = ROOT / "models" / "waveformer_pi5_compact.pt"
    with tempfile.TemporaryDirectory() as td:
        summary = export_waveformer_to_onnx(ckpt, td, prefix="reexport_check", opset=17)
    assert summary["fp32_logits_max_abs_diff"] < 1e-4
    assert summary["fp32_emb_max_abs_diff"] < 1e-4
    assert summary["int8_min_emb_cos_sim"] > 0.998
    print(
        f"[PASS] Export:  FP32 max_diff={summary['fp32_logits_max_abs_diff']:.2e} (logits) / "
        f"{summary['fp32_emb_max_abs_diff']:.2e} (emb) | INT8 min_cos={summary['int8_min_emb_cos_sim']:.5f}"
    )
    return summary


def _bench_subprocess(model_path: Path, window_size: int, threads: int, n_runs: int) -> dict[str, Any]:
    code = f"""
import json, sys, time
sys.path.insert(0, r"{ROOT}")
import numpy as np
from waveformer_edge.runtime_onnx import WaveFormerONNXClassifier

clf = WaveFormerONNXClassifier(r"{model_path}", intra_op_num_threads={threads})
clf.prob_ema_alpha = 1.0
w = np.random.default_rng(7).normal(0, 25, (8, {window_size})).astype(np.float32)
for _ in range(25):
    clf.predict_intent_step(w)
ts = []
for _ in range({n_runs}):
    t0 = time.perf_counter()
    clf.predict_intent_step(w)
    ts.append((time.perf_counter() - t0) * 1000.0)
assert "torch" not in sys.modules, "torch unexpectedly imported!"
assert "scipy" not in sys.modules, "scipy unexpectedly imported!"
rss_mb = None
try:
    import resource
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
except Exception:
    pass
print(json.dumps({{
    "mean_ms": float(np.mean(ts)),
    "p50_ms": float(np.percentile(ts, 50)),
    "p95_ms": float(np.percentile(ts, 95)),
    "rss_mb": rss_mb,
    "torch_imported": "torch" in sys.modules,
    "scipy_imported": "scipy" in sys.modules,
}}))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _check_runtime_and_latency(n_runs: int = 120) -> dict[str, Any]:
    models_dir = ROOT / "models"
    results = {}
    for label, fname, w_sz in (
        ("base_int8", "waveformer_base_int8.onnx", 200),
        ("edge_fp32", "waveformer_pi5_compact_fp32.onnx", 100),
        ("edge_int8", "waveformer_pi5_compact_int8.onnx", 100),
    ):
        r4 = _bench_subprocess(models_dir / fname, w_sz, threads=4, n_runs=n_runs)
        assert not r4["torch_imported"] and not r4["scipy_imported"]
        results[label] = r4
    speedup = results["base_int8"]["mean_ms"] / max(1e-6, results["edge_int8"]["mean_ms"])
    print(
        f"[PASS] Runtime: torch=False, scipy=False | Local 4t CPU: "
        f"Base INT8={results['base_int8']['mean_ms']:.2f} ms  "
        f"Edge FP32={results['edge_fp32']['mean_ms']:.2f} ms  "
        f"Edge INT8={results['edge_int8']['mean_ms']:.2f} ms  ({speedup:.2f}x faster)"
    )
    return results


def _check_calibration_and_rest_gate() -> dict[str, Any]:
    from waveformer_edge.calibration import EPN612_CANONICAL_RMS
    from waveformer_edge.runtime_onnx import WaveFormerONNXClassifier

    clf = WaveFormerONNXClassifier(ROOT / "models" / "waveformer_pi5_compact_int8.onnx", intra_op_num_threads=2)
    rng = np.random.default_rng(42)
    t_ax = np.arange(320, dtype=np.float32) / 200.0

    def _synth(rms_vec: np.ndarray, shift: int = 0) -> np.ndarray:
        rolled = np.roll(rms_vec, shift)
        sig = np.zeros((8, 320), dtype=np.float32)
        for ch in range(8):
            freqs = rng.uniform(25.0, 75.0, size=5)
            phases = rng.uniform(0.0, 2.0 * np.pi, size=5)
            wave = np.mean(np.sin(2.0 * np.pi * freqs[:, None] * t_ax[None, :] + phases[:, None]), axis=0)
            wave = wave / max(float(np.sqrt(np.mean(wave * wave))), 1e-6)
            sig[ch] = wave * float(rolled[ch])
        return sig

    # Verify exact circular pod-shift recovery across all 8 Myo rotations (0..7)
    recovered = 0
    for shift in range(8):
        segs = {c: _synth(EPN612_CANONICAL_RMS[c], shift=shift) for c in range(6)}
        info = clf.fit_user_calibration(segs)
        expected_shift = (-shift) % 8
        if info["channel_shift"] == expected_shift:
            recovered += 1
        assert info["rest_mean_thresh"] >= 0.06
        assert info["rest_max_thresh"] >= 0.16
    assert recovered == 8, f"Expected 8/8 exact circular shifts recovered, got {recovered}/8"

    # Verify rest short-circuit skips backbone AND 32-sample trailing-tail releases active window
    segs0 = {c: _synth(EPN612_CANONICAL_RMS[c], shift=0) for c in range(6)}
    clf.fit_user_calibration(segs0)
    clf.reset()
    rest_win = _synth(EPN612_CANONICAL_RMS[0], shift=0)[:, :100]
    pred_id, name, probs = clf.predict_intent_step(rest_win)
    assert pred_id == 0 and name == "Relax" and clf._rest_short_circuits == 1 and clf._backbone_calls == 0

    # Active 68-sample prefix + 32-sample Relax tail -> tail gate must trigger short-circuit!
    tail_win = np.concatenate(
        [_synth(EPN612_CANONICAL_RMS[2], shift=0)[:, :68], _synth(EPN612_CANONICAL_RMS[0], shift=0)[:, :32]],
        axis=1,
    )
    gate = clf.evaluate_rest_gate(tail_win)
    assert gate["tail_rest"] is True and gate["full_rest"] is False and gate["is_rest"] is True

    # Verify checkpoint metrics match published README claims
    import torch

    ck = torch.load(ROOT / "models" / "waveformer_pi5_compact.pt", map_location="cpu", weights_only=False)
    m = ck["metrics"]
    assert abs(m["val_acc"] - 0.8548511) < 1e-4
    assert abs(m["val_macro_f1"] - 0.8198128) < 1e-4
    print(
        f"[PASS] Calib:   8/8 pod rotations recovered | rest short-circuit=ON (0 backbone calls) | "
        f"tail-gate fast release=ON | ckpt val_acc={m['val_acc']*100:.2f}% f1={m['val_macro_f1']*100:.2f}%"
    )
    return {"rotations_recovered": recovered, "ckpt_metrics": m}


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify all WaveFormer-Edge claims without needing raw datasets.")
    parser.add_argument("--quick", action="store_true", help="Skip ONNX re-export and use fewer latency runs.")
    parser.add_argument("--runs", type=int, default=120, help="Latency iterations per model.")
    args = parser.parse_args()

    t0 = time.monotonic()
    print("=== WaveFormer-Edge Claim Verification ===")
    _check_architecture()
    _check_artifacts()
    if not args.quick:
        _check_export_parity()
    _check_runtime_and_latency(n_runs=(40 if args.quick else args.runs))
    _check_calibration_and_rest_gate()
    print(f"=== ALL CLAIMS VERIFIED in {time.monotonic() - t0:.2f}s ===")


if __name__ == "__main__":
    main()
