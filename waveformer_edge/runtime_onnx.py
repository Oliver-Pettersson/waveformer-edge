"""Pure ONNX Runtime WaveFormer 6-class classifier (zero PyTorch, zero SciPy)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort

from waveformer_edge import CLASS_NAMES_6
from waveformer_edge.calibration import WaveFormerCalibrationMixin


def _resolve_meta_path(onnx_path: Path, meta_path: str | Path | None) -> Path | None:
    if meta_path is not None:
        p = Path(meta_path)
        return p if p.is_file() else None
    stem_base = re.sub(r"_(fp32|int8)$", "", onnx_path.stem)
    for cand in (
        onnx_path.with_name(f"{stem_base}_meta.json"),
        onnx_path.with_name(f"{onnx_path.stem}_meta.json"),
    ):
        if cand.is_file():
            return cand
    return None


class WaveFormerONNXClassifier(WaveFormerCalibrationMixin):
    """Streaming WaveFormer / WaveFormer-Edge classifier using ONNX Runtime CPU EP."""

    def __init__(
        self,
        onnx_path: str | Path,
        meta_path: str | Path | None = None,
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
        providers: Sequence[str] | None = None,
        prob_ema_alpha: float | None = None,
        scale_divisor: float | None = None,
        hand_choice: str | None = None,
        remove_dc: bool | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"WaveFormer ONNX model not found: {self.onnx_path}")

        meta_file = _resolve_meta_path(self.onnx_path, meta_path)
        meta: dict[str, Any] = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file else {}

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = max(1, int(intra_op_num_threads))
        opts.inter_op_num_threads = max(1, int(inter_op_num_threads))
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=list(providers or ["CPUExecutionProvider"]),
        )
        in_info = self.session.get_inputs()[0]
        out_infos = self.session.get_outputs()
        self._input_name: str = in_info.name
        self._logits_name: str = out_infos[0].name
        self._emb_name: str = out_infos[1].name

        in_shape = in_info.shape
        out_logits_shape = out_infos[0].shape
        out_emb_shape = out_infos[1].shape

        inferred_c = int(in_shape[2]) if len(in_shape) == 4 and isinstance(in_shape[2], int) else 8
        inferred_w = int(in_shape[3]) if len(in_shape) == 4 and isinstance(in_shape[3], int) else 100
        inferred_k = int(out_logits_shape[1]) if len(out_logits_shape) == 2 and isinstance(out_logits_shape[1], int) else 6
        inferred_d = int(out_emb_shape[1]) if len(out_emb_shape) == 2 and isinstance(out_emb_shape[1], int) else 128

        self.channels = int(meta.get("channels", inferred_c))
        self.window_size = int(meta.get("window_size", inferred_w))
        self.num_classes = int(meta.get("num_classes", inferred_k))
        self.embed_dim = int(meta.get("embed_dim", inferred_d))
        self.scale_divisor = float(scale_divisor if scale_divisor is not None else meta.get("scale_divisor", 128.0))
        self.hand_choice = str(hand_choice if hand_choice is not None else meta.get("hand_choice", "right"))
        self.remove_dc = bool(remove_dc if remove_dc is not None else meta.get("remove_dc", True))
        self.prob_ema_alpha = float(prob_ema_alpha if prob_ema_alpha is not None else meta.get("prob_ema_alpha", 0.55))

        raw_names = meta.get("class_names", CLASS_NAMES_6)
        self.class_names = tuple(str(n) for n in raw_names[: self.num_classes])
        self._init_intent_calibration_state()

    def _run_backbone_batch(self, x_nchw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.ascontiguousarray(x_nchw, dtype=np.float32)
        logits_np, emb_np = self.session.run(
            [self._logits_name, self._emb_name],
            {self._input_name: arr},
        )
        return np.asarray(logits_np, dtype=np.float32), np.asarray(emb_np, dtype=np.float32)
