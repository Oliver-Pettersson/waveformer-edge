"""Tests for ONNX FP32/INT8 export parity and torch-free/scipy-free edge runtime."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from waveformer_edge.export import export_waveformer_to_onnx

ROOT = Path(__file__).resolve().parents[1]


def test_export_parity_matches_bundled_checkpoint(tmp_path: Path) -> None:
    ckpt = ROOT / "models" / "waveformer_pi5_compact.pt"
    summary = export_waveformer_to_onnx(ckpt, tmp_path, prefix="test_edge", opset=17)
    assert summary["fp32_logits_max_abs_diff"] < 1e-4
    assert summary["fp32_emb_max_abs_diff"] < 1e-4
    assert summary["int8_min_emb_cos_sim"] > 0.998


def test_onnx_runtime_is_strictly_torch_and_scipy_free() -> None:
    code = f"""
import sys, numpy as np
sys.path.insert(0, r"{ROOT}")
from waveformer_edge.runtime_onnx import WaveFormerONNXClassifier
clf = WaveFormerONNXClassifier(r"{ROOT / 'models' / 'waveformer_pi5_compact_int8.onnx'}", intra_op_num_threads=2)
win = np.random.default_rng(0).normal(0, 20, (8, 100)).astype(np.float32)
pid, name, probs = clf.predict_intent_step(win)
assert 0 <= pid < 6 and isinstance(name, str) and probs.shape == (6,)
assert abs(float(probs.sum()) - 1.0) < 1e-4
assert "torch" not in sys.modules
assert "scipy" not in sys.modules
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
