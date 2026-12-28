"""Signal conditioning for WaveFormer (bipolar signed sEMG, NumPy only)."""

from __future__ import annotations

import numpy as np

LEFT_HAND_REMAP: tuple[int, ...] = (6, 5, 4, 3, 2, 1, 0, 7)


def preprocess_waveformer_window(
    emg: np.ndarray,
    scale_divisor: float = 128.0,
    hand_choice: str = "right",
    remove_dc: bool = True,
    channels: int = 8,
    return_nchw: bool = False,
) -> np.ndarray:
    """Condition an sEMG sequence while preserving signed bipolar phase & amplitude.

    Unlike classical EMG pipelines that rectify and bandpass-filter signals, WaveFormer
    operates directly on signed bipolar waveforms so the learnable 2D wavelet filters
    can decompose both phase and multi-scale frequency structure.

    Steps:
      1. Optional left-hand electrode mirroring ``(6, 5, 4, 3, 2, 1, 0, 7)``.
      2. Per-window, per-channel DC mean subtraction (preserves contraction RMS).
      3. Divide by ``scale_divisor`` (``128.0`` maps signed int8 Myo samples to ``[-1, 1]``).

    Args:
        emg: 2D array shaped ``(T, C)`` or ``(C, T)``.
        scale_divisor: Scaling constant (default ``128.0`` for Thalmic Myo int8).
        hand_choice: ``"right"`` or ``"left"``.
        remove_dc: Subtract per-channel window mean when ``True``.
        channels: Number of sEMG channels (default ``8``).
        return_nchw: Return ``(1, C, T)`` if ``True``, else ``(T, C)`` float32.
    """
    arr = np.asarray(emg, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D EMG array, got shape {arr.shape}")

    if arr.shape[1] == channels:
        emg_tc = arr.copy()
    elif arr.shape[0] == channels:
        emg_tc = arr.T.copy()
    else:
        raise ValueError(f"Neither axis matches channels={channels}: got shape {arr.shape}")

    choice = str(hand_choice).lower()
    if choice not in ("right", "left"):
        raise ValueError(f"hand_choice must be 'right' or 'left', got {hand_choice!r}")
    if choice == "left" and channels == 8:
        emg_tc = emg_tc[:, list(LEFT_HAND_REMAP)]

    if remove_dc:
        emg_tc = emg_tc - np.mean(emg_tc, axis=0, keepdims=True)

    emg_tc = (emg_tc / float(scale_divisor)).astype(np.float32, copy=False)
    if return_nchw:
        return emg_tc.T[np.newaxis, :, :].astype(np.float32, copy=False)
    return emg_tc
