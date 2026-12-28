# WaveFormer-Edge: Compressing WaveFormer for Real-Time Embedded sEMG Prosthetic Control

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Runtime: ONNX Runtime (Zero PyTorch/SciPy)](https://img.shields.io/badge/runtime-ONNX%20INT8%20(zero%20torch%2Fscipy)-0f766e.svg)](#quick-start--claim-verification)
[![Target: Raspberry Pi 5](https://img.shields.io/badge/target-Raspberry%20Pi%205%20(Cortex--A76)-c2410c.svg)](#measured-raspberry-pi-5-performance)
[![Demo: Live ORCA Hand](https://img.shields.io/badge/demo-YouTube%20(ORCA%20Hand%20V2.1)-dc2626.svg)](https://www.youtube.com/watch?v=kL7VsRMthss)

An embedded-deployment study and standalone model release extending **WaveFormer** (*Chen et al., ["WaveFormer: A Lightweight Transformer Model for sEMG-based Gesture Recognition"](https://arxiv.org/abs/2506.11168), arXiv:2506.11168v3*, ETH Zurich Integrated Systems Laboratory / University of Bologna / University of Modena and Reggio Emilia) for **real-time closed-loop control of a 17-DOF anthropomorphic robotic hand on a headless Raspberry Pi 5 (4 GB)**.

> **Core finding:** By combining **500 ms windowing**, **width/depth scaling to fit inside the Cortex-A76's 2 MB L3 cache**, **`WTConv2d` scale folding + static RoPE/positional caching**, **selective `QInt8` quantization**, **100% EMG-EPN-612 training with ±1 pod circular-roll augmentation**, and a **dual-window Rest short-circuit**, **`WaveFormer-Edge` shrinks the original `3.28M`-param / `281.5 MMAC` model by `5.78×` in parameters and `11.62×` in MACs (`0.96 MB` INT8 ONNX)** — running in **`2.60 ms` active / `1.10 ms` mixed on a Raspberry Pi 5 CPU** while **outperforming the `3.28M` baseline in zero-leakage unseen-subject online streaming** (`72.05%` vs `71.08%` zero-shot macro-F1; **`+4.16 pp`** calibrated macro-F1; **`2.24×` faster gesture release**; **`2.9×` fewer missed releases @ 10 Hz, `4.4×` @ 20 Hz**).

---

## Executive Summary of Results & Milestones

All EMG-EPN-612 streaming evaluations below use the **exact same 8 unseen validation subjects** (`384` trials, `15,071` steps @ `10 Hz`, `30,079` steps @ `20 Hz`) strictly disjoint from both `Base` and `Edge` training splits (zero subject leakage — see [`benchmarks/results/epn612_online_benchmark.json`](benchmarks/results/epn612_online_benchmark.json)).

| Metric | Paper Ref. (`WaveFormer-Base`) | Our Baseline (`Base INT8`, `W=200`) | **`WaveFormer-Edge` FP32 (`W=100`)** | **`WaveFormer-Edge` INT8 (`W=100`)** | Change (`Base INT8 → Edge INT8`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Parameters** | ~3.10M | 3,281,158 | 567,366 | **567,366** | **5.78× fewer** |
| **Compute (MACs / FLOPs)** | — | 281.53M / 563.07M | 24.23M / 48.47M | **24.23M / 48.47M** | **11.62× fewer** |
| **Tokens (8 ch × time bins)** | — | 81 (`1.0 s`) | 41 (`0.5 s`) | **41 (`0.5 s`)** | **2.0× shorter sequence** |
| **Serialized Model Size** | — | 4.103 MB *(39.5 MB `.pt`)* | 2.448 MB | **0.959 MB** *(2.30 MB `.pt`)* | **4.28× smaller** *(fits 2 MB L3)* |
| **Active CPU Latency (Pi 5, 4t)** | 6.75 ms *(Intel x86)* | — | — | **2.60 ms** *(p50 `2.56`, p95 `2.77`)* | **2.60× faster than x86 ref** |
| **Mixed Online Latency (Pi 5, 4t)** | — | — | — | **1.10 ms** *(66.5% rest skip)* | **6.1× faster than x86 ref** |
| **Process RSS (Pi 5, no PyTorch)** | — | — | — | **76.9 MB** *(zero `torch`/`scipy`)* | **~7× lower than PyTorch** |
| **Zero-Shot Streaming Step Acc** | — | 86.68% | 87.74% | **87.77%** *(10 Hz)* | **+1.09 pp** |
| **Zero-Shot Streaming Macro-F1** | — | 71.08% | 71.97% | **72.05%** *(10 Hz)* | **+0.97 pp** |
| **Zero-Shot Trial Acc (384 trials)** | — | 92.19% | 94.27% | **94.53%** *(10 Hz)* | **+2.34 pp** |
| **Calibrated Streaming Step Acc** | — | 80.57% | 85.98% | **85.96%** *(10 Hz)* / **86.07%** *(20 Hz)* | **+5.39 / +5.50 pp** |
| **Calibrated Streaming Macro-F1** | — | 66.98% | 71.20% | **71.14%** *(10 Hz)* / **70.93%** *(20 Hz)* | **+4.16 / +3.95 pp** |
| **Onset Median Latency** | — | 402.5 ms | 345.0 ms | **345.0 ms** *(10 Hz)* / **285.0 ms** *(20 Hz)* | **−117.5 ms @ 20 Hz** |
| **Release / Offset Median Latency** | — | 695.0 ms | 310.0 ms | **310.0 ms** *(10 Hz)* / **285.0 ms** *(20 Hz)* | **2.24× / 2.44× faster** |
| **Missed Gesture Releases (of 384)** | — | 84 | 29 | **29** *(10 Hz)* / **19** *(20 Hz)* | **2.9× / 4.4× fewer** |

> **Honesty note on offline vs online accuracy:** On static offline validation windows, the larger `WaveFormer-Base` (`25%` EPN-612 split, `200`-sample window, epoch `5`) reaches **`92.63%` acc / `91.08%` macro-F1 / `0.9915` AUROC**, whereas `WaveFormer-Edge` (`100%` EPN-612, `100`-sample window, epoch `11`, strictly harder 31-subject val set) reaches **`85.49%` acc / `81.98%` macro-F1 / `0.9724` AUROC**. However, when evaluated in **realistic causal sliding-window online streaming** on the exact same 8 unseen subjects, `WaveFormer-Edge` **beats `WaveFormer-Base` on every streaming metric** — see [Why a 5.8× Smaller Model Outperformed the Baseline Online](#why-a-58-smaller-model-outperformed-the-baseline-online).

![Architecture Comparison](docs/figures/architecture_comparison.png)

![Pareto Accuracy vs Latency](docs/figures/pareto_accuracy_latency.png)

---

## Measured Raspberry Pi 5 Performance

Measured on a headless **Raspberry Pi 5 (4 GB, Broadcom BCM2712, 4× ARM Cortex-A76 @ 2.4 GHz, 2 MB shared L3 cache, Ubuntu Server 24.04 `aarch64`)** running `waveformer_pi5_compact_int8.onnx` with `onnxruntime` CPU EP (zero `torch`, zero `scipy`). Full raw records are in [`benchmarks/results/rpi5_hardware_benchmark.json`](benchmarks/results/rpi5_hardware_benchmark.json).

| ORT Threads | Active Mean | Active p50 | Active p95 | Active Max | Mixed Mean (66.5% Rest Skip) | Mixed p50 | Process RSS |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | 3.29 ms | 3.28 ms | 3.32 ms | 3.45 ms | 1.33 ms | 0.37 ms | 76.7 MB |
| `2` | 2.85 ms | 2.83 ms | 2.93 ms | 5.01 ms | 1.19 ms | 0.38 ms | 76.7 MB |
| **`4`** | **2.60 ms** | **2.56 ms** | **2.77 ms** | **3.17 ms** | **1.10 ms** | **0.38 ms** | **76.9 MB** |

- **Live UDP mock stream (`10 Hz`):** `21/21` valid 80-byte packets, `0` dropped, `3.07 ms` mean compute, `3.18 ms` mean transport, `78.3 MB` RSS.
- **Full ROS 2 Jazzy closed-loop deployment (`40 Hz` decoder, `threads=2`):** `174–204 Hz` raw Myo BLE EMG (IMU disabled to reclaim BLE throughput), **`40.3 Hz` decoder cadence**, **`3.92–4.63 ms` total compute per step** (including rest gate, ONNX inference, calibration projection, and ROS publishing).

![Raspberry Pi 5 Latency Breakdown](docs/figures/rpi5_latency_breakdown.png)

---

## How `WaveFormer-Edge` Deviates from the Original Paper (and Why)

We preserved the core scientific contribution of **Chen et al. (arXiv:2506.11168v3)** — bipolar raw-waveform conditioning, `PatchEmbed`, learnable multi-level 2D Haar `WTConv2d`, factored 2D spatial/sinusoidal positional embeddings, and `RoPEAttention` Transformer blocks — and applied three principled optimization tiers (`P0`, `P1`, `P2`) plus live calibration fixes. See [`docs/architecture.md`](docs/architecture.md) for the complete mathematical derivation.

| Tier | Change | Original Paper / Baseline | `WaveFormer-Edge` | Engineering Reasoning & Measured Effect |
| :--- | :--- | :--- | :--- | :--- |
| **P0** | **Graph Cleanup & Folding** | Dynamic `_ScaleModule`, runtime `pos_2d` & RoPE `cos/sin` construction | `WTConv2d.fold_scales_inplace()` + frozen `_static_pos_2d` / RoPE tables | Bit-exact equivalence (`< 1e-5` max diff vs PyTorch), eliminates runtime `Range/Cos/Sin/Expand` graph overhead for static ONNX export. |
| **P0** | **Torch-Free ONNX Runtime** | PyTorch (`~550 MB` RSS, `39.5 MB` `.pt`) | `onnxruntime` CPU EP (`76.9 MB` RSS on Pi 5, zero `torch`/`scipy`) | Removes ~470 MB memory footprint and dependency bloat; 1-line `pip install numpy onnxruntime`. |
| **P0** | **Selective `QInt8` Quantization** | Full FP32 or naive global quantization | Dynamic `QInt8` on `MatMul`/`Gemm` **only**; `WTConv2d` & `LayerNorm` kept FP32 | Dense linear layers hold **90.5%** of MACs (`254.8M/281.5M`) and quantize cleanly (`cos_sim > 0.999`). Keeping wavelet filters & norms in FP32 avoids high-frequency sub-band distortion. |
| **P1** | **Dual-Window Rest Short-Circuit** | Run backbone unconditionally on every window | Full-window + **32-sample (160 ms) trailing-tail** RMS gate (`0.85×` thresh) | Skips **`~66.5–67.2%`** of backbone calls at rest, cutting average Pi 5 latency from `2.60 ms → 1.10 ms`, AND detects release **before** the full window empties — preventing ghost gestures during transitions. |
| **P2** | **L3-Cache-Sized Backbone** | `embed_dim=256, depth=6, heads=8, wt=3` (`3.28M` params) | **`embed_dim=128, depth=4, heads=4, wt=2`** (`567,366` params) | `0.959 MB` INT8 ONNX fits comfortably inside the Pi 5 Cortex-A76's **2 MB shared L3 cache**, keeping weights resident on-chip instead of stalling on LPDDR4X memory bandwidth. |
| **P2** | **Half-Length Causal Window** | `W=200` (`1.0 s` → `81` tokens) | **`W=100` (`500 ms` → `41` tokens)** | Cuts quadratic self-attention cost `4×` and halves intrinsic reaction lag (release latency **`695 ms → 285 ms`**, missed releases **`84 → 19`**). |
| **P2** | **Data Scaling & Pod-Roll Aug** | `25%` EPN-612 (~77 subj), no pod-roll aug | **`100%` EPN-612 (~306 subj)** + `p=0.30` `±1` circular pod-roll aug + `2×` `Open` oversampling | Compensates for smaller capacity, directly teaches electrode-slip invariance, and improves weakest-class (`Open`) recall. |
| **Calib** | **6-Class User Adaptation** | Zero-shot `Linear(256, 6)` head | `160`-d multimodal prototype (`128`-d `fc_norm` + 4×8 RMS spatial vectors) + circular pod-shift alignment + adaptive quantile rest thresholds | Handles real-world Myo donning rotation (8/8 shifts recovered), skin-impedance differences, and elevated resting noise in ~107 ms calibration time. |

### Why a 5.8× Smaller Model Outperformed the Baseline Online

Three compounding factors explain why `WaveFormer-Edge` (`567K` params) beat `WaveFormer-Base` (`3.28M` params) on real-time causal streaming despite lower static offline validation scores:
1. **Window transition purity:** With `W=200` (`1.0 s`), the first `500 ms` of every gesture onset and release is contaminated by the previous posture. With `W=100` (`500 ms`), the trailing majority reflects the true current intent **twice as fast** — which is why `Base` suffered `84` missed releases (`695 ms` median offset) vs `19` (`285 ms`) for `Edge @ 20 Hz`.
2. **4× more training subjects + invariance augmentation:** Training the smaller model on **all ~306 EPN-612 subjects** (vs `~77` for `Base`) with `±1` circular pod-roll augmentation and `Open` oversampling produced a markedly better-generalized embedding space for unseen subjects (`Open` zero-shot step acc rose `53.98% → 58.52%`, `Pinch` `61.66% → 70.63%`, `Wave-In` `65.46% → 69.73%`).
3. **Cache-friendly INT8 parity:** Selective `QInt8` quantization incurred essentially zero degradation relative to FP32 (`87.77%` vs `87.74%` step acc, `72.05%` vs `71.97%` macro-F1, `cos_sim > 0.999` on embeddings).

---

## Quick Start & Claim Verification

Every quantitative claim in this README (architecture, MACs, file sizes, ONNX export parity, torch-free/scipy-free runtime, local CPU latency, 8/8 circular pod-rotation recovery, rest-gate short-circuiting, and checkpoint metrics) can be verified **with zero external dataset** in ~15 seconds:

```bash
git clone https://github.com/Oliver-Pettersson/waveformer-edge.git
cd waveformer-edge

# Minimal edge inference (zero PyTorch, zero SciPy)
pip install numpy onnxruntime

# Full verification (adds PyTorch/ONNX/pytest to re-export & verify parity)
pip install -e ".[dev]"
python scripts/verify_claims.py
pytest
```

### Reproducing the EMG-EPN-612 Streaming Benchmark

Download the public EMG-EPN-612 dataset (we do not redistribute third-party datasets) and run:

```bash
pip install -e ".[train]"
python scripts/benchmark_epn612.py --data-root /path/to/EMG-EPN-612
```

> **Note on symmetric pod-alignment cleanup:** Zero-shot results reproduce `epn612_online_benchmark.json` bit-for-bit (`87.77%` step acc, `72.05%` macro-F1, `94.53%` trial acc @ `10 Hz`). For calibrated runs, this standalone release also fixes an asymmetry in the original circular pod-alignment scoring (normalizing both user and canonical extensor/flexor profiles identically), which raises `WaveFormer-Edge INT8` calibrated streaming even further to **`73.26%` macro-F1 / `94.01%` trial acc / `295 ms` onset / `185 ms` offset @ `10 Hz`** (`72.55%` / `235 ms` / `165 ms` @ `20 Hz`, exact rotation invariance across `calibrated_canonical` and `calibrated_rotated`). The comparison table above retains the historical apples-to-apples run against `Base INT8`.

### Exporting or Training from Scratch

```bash
# Re-export folded FP32 + selective QInt8 ONNX from any .pt checkpoint
python scripts/export_onnx.py --checkpoint models/waveformer_pi5_compact.pt --out-dir out --prefix my_edge

# Train WaveFormer-Edge or WaveFormer-Base (subject-disjoint EPN-612)
python scripts/train.py --config configs/waveformer_edge.yaml --data-root /path/to/EMG-EPN-612 --output-dir runs/edge
```

### Minimal Python Usage (Zero PyTorch / Zero SciPy)

```python
import numpy as np
from waveformer_edge import WaveFormerONNXClassifier

clf = WaveFormerONNXClassifier("models/waveformer_pi5_compact_int8.onnx", intra_op_num_threads=4)
raw_window = np.zeros((8, 100), dtype=np.float32)  # 8-ch Myo int8 [-128, 127], 500 ms @ 200 Hz
intent_id, intent_name, probs = clf.predict_intent_step(raw_window)
print(intent_name, probs.round(3))
```

---

## Real-Time Robotic Hand Control Implementation

As part of the **ETH Robotics Club HRI** project, `WaveFormer-Edge` was deployed end-to-end on a headless **Raspberry Pi 5 (4 GB)** reading a **Thalmic Myo armband** over BLE and controlling a **tendon-driven 17-DOF ORCA Hand V2.1** over ROS 2 Jazzy.

**[Watch the live ORCA Hand V2.1 deployment demo on YouTube](https://www.youtube.com/watch?v=kL7VsRMthss)**

Key systems highlights (full write-up in [`docs/robotic_hand_case_study.md`](docs/robotic_hand_case_study.md)):
- **Single-board headless inference:** Only `numpy`, `onnxruntime`, `bleak`/`dl-myo`, and ROS 2 Jazzy run on the Pi; disabling the Myo IMU lifted BLE throughput to **`174–204 Hz`**, sustaining **`40 Hz` WaveFormer decoding** (`~3.9–4.6 ms` total per step).
- **Safe prosthetic actuation:** Per-grip confidence/confirmation gating (`pinch: 0.62/5f`, `wave_in: 0.62/5f`, `wave_out: 0.68/5f`, others `0.30/2f`), two-phase power-grip thumb staging (fingers lead before thumb wraps), and singleton Myo driver sharing via `fcntl.flock()`.
- **Split laptop dashboard:** React 19 + FastAPI + MuJoCo/Viser 3D **ORCA Hand V2** digital twin running on the operator's laptop, streaming live 8-ch EMG, probabilities/thresholds, guided 6-class calibration, live joint pose tuning, and 17-servo temperature telemetry from the Pi.

---

## Repository Structure

```text
waveformer-edge/
├── waveformer_edge/
│   ├── preprocess.py          # Bipolar raw sEMG conditioning (NumPy only)
│   ├── model.py               # WaveFormer & WaveFormer-Edge + scale folding + MAC accounting
│   ├── calibration.py         # 6-class multimodal calibration + circular pod alignment + tail gate
│   ├── runtime_onnx.py        # Torch-free, SciPy-free ONNX Runtime streaming engine
│   ├── export.py              # Folded FP32 -> selective QInt8 ONNX exporter + parity checks
│   ├── dataset.py             # Subject-disjoint EMG-EPN-612 loader + pod-roll augmentation
│   └── trainer.py             # Standalone PyTorch trainer with slim weights-only checkpoints
├── models/                    # Bundled checkpoints & ONNX models (9.35 MiB total, no LFS)
├── configs/                   # waveformer_base.yaml & waveformer_edge.yaml
├── scripts/                   # verify_claims.py, benchmark_epn612.py, export_onnx.py, train.py, generate_figures.py
├── benchmarks/results/        # Recorded EPN-612 & Raspberry Pi 5 hardware benchmark JSONs
├── docs/                      # architecture.md, robotic_hand_case_study.md, figures/*.png
├── tests/                     # Unit tests for folding, ONNX parity, torch-free runtime & calibration
├── CITATION.cff
└── LICENSE
```

---

## Acknowledgments & Citation

This work builds directly on **WaveFormer** by **Yanlong Chen, Mattia Orlandi, Pierangelo Maria Rapa, Simone Benatti, Luca Benini, and Yawei Li** ([arXiv:2506.11168v3](https://arxiv.org/abs/2506.11168), [`ForeverBlue816/WaveFormer`](https://github.com/ForeverBlue816/WaveFormer)). We are grateful for the open architecture and insights that made sub-millisecond-scale Transformer sEMG control feasible on a Raspberry Pi 5.

```bibtex
@article{chen2025waveformer,
  title   = {WaveFormer: A Lightweight Transformer Model for sEMG-based Gesture Recognition},
  author  = {Chen, Yanlong and Orlandi, Mattia and Rapa, Pierangelo Maria and Benatti, Simone and Benini, Luca and Li, Yawei},
  journal = {arXiv preprint arXiv:2506.11168},
  year    = {2025},
  url     = {https://arxiv.org/abs/2506.11168}
}
```
