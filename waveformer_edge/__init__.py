"""WaveFormer-Edge: Compressed INT8 sEMG gesture recognition for embedded devices.

Imports are resolved lazily so edge inference (``WaveFormerONNXClassifier``,
``preprocess_waveformer_window``) never pulls in PyTorch or SciPy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

CLASS_NAMES_6: tuple[str, ...] = (
    "Relax",
    "Open",
    "Close",
    "Wave-In",
    "Wave-Out",
    "Pinch",
)

__all__ = [
    "__version__",
    "CLASS_NAMES_6",
    "LEFT_HAND_REMAP",
    "preprocess_waveformer_window",
    "WaveFormerCalibrationMixin",
    "EPN612_CANONICAL_RMS",
    "WaveFormerONNXClassifier",
    "WaveFormer",
    "Waveformer_base",
    "Waveformer_edge",
    "count_parameters",
    "estimate_macs",
]

if TYPE_CHECKING:
    from waveformer_edge.calibration import EPN612_CANONICAL_RMS, WaveFormerCalibrationMixin
    from waveformer_edge.model import (
        WaveFormer,
        Waveformer_base,
        Waveformer_edge,
        count_parameters,
        estimate_macs,
    )
    from waveformer_edge.preprocess import LEFT_HAND_REMAP, preprocess_waveformer_window
    from waveformer_edge.runtime_onnx import WaveFormerONNXClassifier


def __getattr__(name: str) -> Any:
    if name in ("LEFT_HAND_REMAP", "preprocess_waveformer_window"):
        from waveformer_edge import preprocess

        return getattr(preprocess, name)
    if name in ("EPN612_CANONICAL_RMS", "WaveFormerCalibrationMixin"):
        from waveformer_edge import calibration

        return getattr(calibration, name)
    if name == "WaveFormerONNXClassifier":
        from waveformer_edge import runtime_onnx

        return runtime_onnx.WaveFormerONNXClassifier
    if name in ("WaveFormer", "Waveformer_base", "Waveformer_edge", "count_parameters", "estimate_macs"):
        from waveformer_edge import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
