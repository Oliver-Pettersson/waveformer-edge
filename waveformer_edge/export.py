"""Export a WaveFormer PyTorch checkpoint to folded FP32 and selective INT8 ONNX."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic

from waveformer_edge import CLASS_NAMES_6
from waveformer_edge.model import WaveFormer


class _ONNXExportWrapper(nn.Module):
    """Exposes ``(emg) -> (logits, fc_norm_embedding)`` for dual-output ONNX export."""

    def __init__(self, backbone: WaveFormer) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, emg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.backbone.forward_with_embedding(emg)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a.reshape(-1), b.reshape(-1)) / (na * nb))


def load_checkpoint(checkpoint_path: str | Path, device: str = "cpu") -> tuple[WaveFormer, dict[str, Any]]:
    """Instantiate ``WaveFormer`` from checkpoint metadata and load weights."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    args_dict = dict(ckpt.get("args_dict", {}))
    patch_raw = args_dict.get("patch_size", [1, 20])
    model = WaveFormer(
        channels=int(args_dict.get("channels", 8)),
        num_classes=int(args_dict.get("num_classes", 6)),
        window_size=int(args_dict.get("window_size", 100)),
        patch_size=(int(patch_raw[0]), int(patch_raw[1])),
        input_channels=int(args_dict.get("input_channels", 1)),
        embed_dim=int(args_dict.get("embed_dim", 128)),
        depth=int(args_dict.get("depth", 4)),
        num_heads=int(args_dict.get("num_heads", 4)),
        mlp_ratio=float(args_dict.get("mlp_ratio", 2.0)),
        wt_levels=int(args_dict.get("wt_levels", 2)),
        wt_type=str(args_dict.get("wt_type", "db1")),
        wt_kernel_size=int(args_dict.get("wt_kernel_size", 3)),
        highfreq_dropout=float(args_dict.get("highfreq_dropout", 0.1)),
        dropout=float(args_dict.get("dropout", 0.1)),
        drop_path=float(args_dict.get("drop_path", 0.05)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt


def export_waveformer_to_onnx(
    checkpoint_path: str | Path,
    out_dir: str | Path,
    prefix: str = "waveformer_edge",
    opset: int = 17,
) -> dict[str, Any]:
    """Fold scales, freeze pos/RoPE tables, export FP32 + selective INT8 ONNX, and verify parity."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    backbone, ckpt = load_checkpoint(checkpoint_path, device="cpu")
    args_dict = dict(ckpt.get("args_dict", {}))
    folded = backbone.export_folded_copy().cpu().eval()
    wrapper = _ONNXExportWrapper(folded).eval()

    c_ch, w_len = int(folded.channels), int(folded.window_size)
    dummy = torch.randn(1, 1, c_ch, w_len, dtype=torch.float32)

    fp32_path = out_root / f"{prefix}_fp32.onnx"
    int8_path = out_root / f"{prefix}_int8.onnx"
    meta_path = out_root / f"{prefix}_meta.json"

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(fp32_path),
            dynamo=False,
            export_params=True,
            opset_version=int(opset),
            do_constant_folding=True,
            input_names=["emg"],
            output_names=["logits", "embedding"],
            dynamic_axes={"emg": {0: "batch"}, "logits": {0: "batch"}, "embedding": {0: "batch"}},
        )

    onnx.checker.check_model(onnx.load(str(fp32_path)))

    # Selective dynamic INT8 quantization: quantize dense MatMul/Gemm layers while keeping
    # sensitive WTConv2d wavelet filters and LayerNorm layers in FP32.
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    rng = np.random.default_rng(12345)
    t1 = rng.normal(0.0, 0.25, size=(1, 1, c_ch, w_len)).astype(np.float32)
    t4 = rng.normal(0.0, 0.25, size=(4, 1, c_ch, w_len)).astype(np.float32)

    with torch.no_grad():
        pt_l1, pt_e1 = folded.forward_with_embedding(torch.from_numpy(t1))
        pt_l4, pt_e4 = folded.forward_with_embedding(torch.from_numpy(t4))
        pt_l1_np, pt_e1_np = pt_l1.numpy(), pt_e1.numpy()
        pt_l4_np, pt_e4_np = pt_l4.numpy(), pt_e4.numpy()

    s_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    f_l1, f_e1 = s_fp32.run(["logits", "embedding"], {"emg": t1})
    f_l4, f_e4 = s_fp32.run(["logits", "embedding"], {"emg": t4})
    fp32_logits_diff = float(max(np.max(np.abs(f_l1 - pt_l1_np)), np.max(np.abs(f_l4 - pt_l4_np))))
    fp32_emb_diff = float(max(np.max(np.abs(f_e1 - pt_e1_np)), np.max(np.abs(f_e4 - pt_e4_np))))
    if fp32_logits_diff >= 1e-4 or fp32_emb_diff >= 1e-4:
        raise RuntimeError(f"FP32 ONNX parity failed: logits={fp32_logits_diff:.2e}, emb={fp32_emb_diff:.2e}")

    s_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    i_l1, i_e1 = s_int8.run(["logits", "embedding"], {"emg": t1})
    i_l4, i_e4 = s_int8.run(["logits", "embedding"], {"emg": t4})
    emb_cos = [_cosine_sim(pt_e1_np[0], i_e1[0])] + [_cosine_sim(pt_e4_np[k], i_e4[k]) for k in range(4)]
    min_cos = float(min(emb_cos))
    if min_cos <= 0.998:
        raise RuntimeError(f"INT8 embedding cosine similarity too low: min={min_cos:.5f}")

    meta = {
        "version": 1,
        "arch": "waveformer",
        "channels": c_ch,
        "num_classes": int(folded.num_classes),
        "window_size": w_len,
        "patch_size": [int(folded.patch_size[0]), int(folded.patch_size[1])],
        "embed_dim": int(folded.embed_dim),
        "scale_divisor": float(args_dict.get("scale_divisor", 128.0)),
        "hand_choice": str(args_dict.get("hand_choice", "right")),
        "remove_dc": bool(args_dict.get("remove_dc", True)),
        "class_names": list(ckpt.get("class_names", CLASS_NAMES_6[: folded.num_classes])),
        "prob_ema_alpha": 0.55,
        "fp32_onnx": fp32_path.name,
        "int8_onnx": int8_path.name,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "fp32_path": str(fp32_path),
        "fp32_mb": round(fp32_path.stat().st_size / 1e6, 3),
        "int8_path": str(int8_path),
        "int8_mb": round(int8_path.stat().st_size / 1e6, 3),
        "meta_path": str(meta_path),
        "fp32_logits_max_abs_diff": fp32_logits_diff,
        "fp32_emb_max_abs_diff": fp32_emb_diff,
        "int8_min_emb_cos_sim": min_cos,
        "int8_logits_max_abs_diff": float(max(np.max(np.abs(i_l1 - pt_l1_np)), np.max(np.abs(i_l4 - pt_l4_np)))),
    }
