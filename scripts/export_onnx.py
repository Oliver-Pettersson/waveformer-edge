#!/usr/bin/env python3
"""CLI wrapper to export a WaveFormer .pt checkpoint to folded FP32 & selective INT8 ONNX."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from waveformer_edge.export import export_waveformer_to_onnx  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Export WaveFormer .pt checkpoint to FP32 + INT8 ONNX")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--prefix", type=str, default="waveformer_edge")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    summary = export_waveformer_to_onnx(args.checkpoint, args.out_dir, prefix=args.prefix, opset=args.opset)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
