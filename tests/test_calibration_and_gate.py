"""Tests for preprocessing, circular pod alignment, calibration persistence, and dual-window Rest gate."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from waveformer_edge.calibration import EPN612_CANONICAL_RMS
from waveformer_edge.preprocess import LEFT_HAND_REMAP, preprocess_waveformer_window
from waveformer_edge.runtime_onnx import WaveFormerONNXClassifier

ROOT = Path(__file__).resolve().parents[1]


def _synth(rms_vec: np.ndarray, length: int = 320, shift: int = 0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t_ax = np.arange(length, dtype=np.float32) / 200.0
    rolled = np.roll(rms_vec, shift)
    sig = np.zeros((8, length), dtype=np.float32)
    for ch in range(8):
        freqs = rng.uniform(24.0, 78.0, size=5)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=5)
        wave = np.mean(np.sin(2.0 * np.pi * freqs[:, None] * t_ax[None, :] + phases[:, None]), axis=0)
        wave /= max(float(np.sqrt(np.mean(wave * wave))), 1e-6)
        sig[ch] = wave * float(rolled[ch])
    return sig


def test_preprocess_dc_removal_and_left_hand_remap() -> None:
    raw = np.arange(8 * 100, dtype=np.float32).reshape(100, 8) + 25.0
    out_r = preprocess_waveformer_window(raw, hand_choice="right", remove_dc=True)
    out_l = preprocess_waveformer_window(raw, hand_choice="left", remove_dc=True)
    assert out_r.shape == (100, 8)
    assert np.allclose(np.mean(out_r, axis=0), 0.0, atol=1e-5)
    assert np.allclose(out_l, out_r[:, list(LEFT_HAND_REMAP)], atol=1e-6)


def test_calibration_pod_rotation_rest_gate_and_persistence(tmp_path: Path) -> None:
    clf = WaveFormerONNXClassifier(ROOT / "models" / "waveformer_pi5_compact_int8.onnx", intra_op_num_threads=2)

    for shift in range(8):
        segs = {c: _synth(EPN612_CANONICAL_RMS[c], shift=shift, seed=100 + c) for c in range(6)}
        info = clf.fit_user_calibration(segs)
        assert info["channel_shift"] == (-shift) % 8

    # Rest short-circuit skips ONNX backbone entirely
    clf.reset()
    pid, name, probs = clf.predict_intent_step(_synth(EPN612_CANONICAL_RMS[0], length=100, shift=7, seed=100))
    assert pid == 0 and name == "Relax" and float(probs[0]) > 0.99
    assert clf._rest_short_circuits == 1 and clf._backbone_calls == 0

    # Trailing 32-sample relax tail triggers fast release even when first 68 samples are active Close
    mixed = np.concatenate(
        [
            _synth(EPN612_CANONICAL_RMS[2], length=68, shift=7, seed=102),
            _synth(EPN612_CANONICAL_RMS[0], length=32, shift=7, seed=100),
        ],
        axis=1,
    )
    gate = clf.evaluate_rest_gate(mixed)
    assert gate["tail_rest"] is True and gate["is_rest"] is True

    # Save -> backup -> load round-trip
    out_file = tmp_path / "calib.json"
    clf.save_calibration(out_file)
    clf.save_calibration(out_file)
    assert tmp_path.joinpath("calib.prev.json").is_file()
    clf.clear_calibration()
    assert not clf.is_user_calibrated
    assert clf.load_calibration(out_file) is True
    assert clf.is_user_calibrated
