# Architecture Deep Dive: WaveFormer-Base vs WaveFormer-Edge

This document details every component of `waveformer_edge` and explains how each modification from **Chen et al. (*WaveFormer*, arXiv:2506.11168v3)** affects model capacity, memory hierarchy behavior on ARM Cortex-A76, numerical precision, and real-time streaming responsiveness.

---

## 1. Signal Conditioning (`waveformer_edge/preprocess.py`)

Unlike classical sEMG classifiers that rectify and bandpass-filter signals (discarding phase and fine spectral structure), WaveFormer operates directly on signed bipolar waveforms from the Thalmic Myo armband (`8` channels, `200 Hz`, signed `int8` in `[-128, 127]`):

1. Optional left-hand mirror permutation: `(6, 5, 4, 3, 2, 1, 0, 7)`.
2. Per-channel, per-window DC removal: $x_c(t) \leftarrow x_c(t) - \frac{1}{W}\sum_{\tau=1}^{W} x_c(\tau)$. Preserves oscillatory AC contraction RMS without amplifying baseline rest drift.
3. Scaling by `1 / 128.0` into `[-1, 1]` `float32`, shaped `(B, 1, 8, W)`.

No `scipy` filtering is needed anywhere in the edge runtime.

---

## 2. Exact Structural & Compute Comparison (`B = 1`)

Verified deterministically by `python scripts/verify_claims.py`:

| Parameter / Cost | `WaveFormer-Base` | `WaveFormer-Edge` | Ratio |
| :--- | :---: | :---: | :---: |
| Input window `(C, W)` | `(8, 200)` (`1.0 s`) | `(8, 100)` (`0.5 s`) | `2.0×` shorter |
| Patch size `(Hp, Wp)` | `(1, 20)` (`100 ms` bins) | `(1, 20)` (`100 ms` bins) | — |
| Sequence length `N` (`1 + C'·T'`) | `1 + 8×10 = 81` | `1 + 8×5 = 41` | `1.98×` shorter |
| Embedding dim `D` | `256` | `128` | `2.0×` narrower |
| Transformer depth `L` | `6` | `4` | `1.5×` shallower |
| Attention heads `H` (`head_dim=32`) | `8` | `4` | `2.0×` fewer |
| MLP expansion ratio | `2.0` (`512` hidden) | `2.0` (`256` hidden) | — |
| `WTConv2d` Haar levels | `3` | `2` | `−1` level |
| **Total Parameters** | **3,281,158** | **567,366** | **5.78× smaller** |
| — `patch_embed` | 5,888 | 2,944 | `2.00×` |
| — `wavelet_conv` (`WTConv2d` + `1×1`) | 107,264 | 32,128 | `3.34×` |
| — `pos_embed_x/y` + `cls_token` | 2,816 | 1,088 | `2.59×` |
| — `transformer_blocks` | 3,162,624 (`96.4%`) | 529,920 (`93.4%`) | `5.97×` |
| — `norm` + `fc_norm` + `head` | 2,566 | 1,286 | `2.00×` |
| **Total MACs (FLOPs = 2×)** | **281.53M** (563.07M) | **24.23M** (48.47M) | **11.62× fewer** |
| — Dense `Linear` (QKV + Proj + MLP) | 254.81M (`90.5%`) | 21.50M (`88.7%`) | `11.85×` |
| — Attention (`Q·Kᵀ` + `A·V`) | 20.16M (`7.2%`) | 1.72M (`7.1%`) | `11.71×` |
| — `PatchEmbed` + `WTConv2d` convs | 6.34M (`2.3%`) | 0.95M (`3.9%`) | `6.67×` |
| — Haar DWT / IDWT (`2×2` filters) | 0.23M (`0.1%`) | 0.07M (`0.3%`) | `3.50×` |

> **Why `wt_levels=2` for `W=100`?** After patching `(1, 20)`, the spatial-temporal map is `(8, 5)`. Level 1 decomposes `(8, 5) → (4, 3)`, and Level 2 decomposes `(4, 3) → (2, 2)`. A 3rd level (`(2, 2) → (1, 1)`) collapses the entire map to a single pixel with almost no spectral gain while still paying reconstruction overhead.

---

## 3. Inference Graph Cleanup & Scale Folding (`P0`)

During training, `WTConv2d` applies learnable per-channel affine scales (`_ScaleModule`) immediately after each depthwise convolution (`base_conv` and `wavelet_convs[lvl]`). At inference time, `WTConv2d.fold_scales_inplace()` absorbs every scale vector $s$ directly into the preceding depthwise conv's kernel and bias:

$$W'_c = s_c \cdot W_c, \qquad b'_c = s_c \cdot b_c$$

In addition, `WaveFormer.export_folded_copy()` precomputes and freezes:
- `_static_pos_2d`: the factored spatial (`pos_embed_y`) + sinusoidal temporal (`pos_embed_x`) tensor for `(Hp, Wp)`.
- `rope_q._static_cos/sin` and `rope_k._static_cos/sin`: precomputed rotary embedding tables for `seq_len = 1 + Hp·Wp`.

This eliminates runtime `Range`, `Cos`, `Sin`, `Unsqueeze`, `Expand`, and `Concat` graph nodes while remaining numerically identical to PyTorch eager evaluation (`max_abs_diff < 1e-5`).

---

## 4. Selective `QInt8` Quantization & ARM Cortex-A76 L3 Cache Fit (`P0` / `P2`)

The Broadcom BCM2712 on the Raspberry Pi 5 contains **4× ARM Cortex-A76 cores** sharing a **2 MB L3 cache** (with NEON dot-product extensions, `SDOT`/`UDOT`).

- **Why selective quantization (`op_types_to_quantize=["MatMul", "Gemm"]`)?**
  - Over `88–90%` of MACs and `93–96%` of weights live in dense `Linear` projections (`qkv`, `proj`, `fc1`, `fc2`).
  - Dynamic `QInt8` quantization compresses those weights `~4×` while preserving embedding geometry (`min cosine similarity > 0.998`, typically `> 0.9994` across test batches).
  - Keeping `WTConv2d` (Haar decomposition/reconstruction + small depthwise filters) and `LayerNorm` in **FP32** preserves sensitivity to subtle high-frequency motor-unit action potentials (`Open` vs `Pinch` vs `Relax`).
- **Cache-residency payoff:**
  - `WaveFormer-Base` INT8 (`4.103 MB`) exceeds the Pi 5's `2 MB` shared L3 cache by more than `2×`, forcing repeated LPDDR4X cache refills on every inference step.
  - `WaveFormer-Edge` INT8 (**`0.959 MB`**) fits completely inside the **2 MB L3 cache** with >1 MB headroom for activations, OS buffers, and ROS 2 middleware.

---

## 5. Multimodal Calibration & Circular Electrode Alignment (`waveformer_edge/calibration.py`)

Zero-shot cross-subject logits degrade in live Myo deployments because of:
1. **Donning rotation** around the forearm (arbitrary offset of the 8 pods),
2. **Skin-impedance / contact-pressure gain differences** across sessions and users,
3. **Elevated resting noise** compared to clean laboratory recordings.

To address all three without GPU fine-tuning on the Pi (`~107 ms` total calibration time on CPU):
1. **Per-pod baseline & excursion normalization:** From guided holds of the 6 gestures, compute per-pod median rest RMS $b_c$ and active excursion $a_c = \max(\text{med}_g(\text{RMS}_{g,c}) - b_c, 5.0)$, giving normalized activation $u_c = \text{clip}((r_c - b_c)/a_c, 0, 2)$.
2. **Circular pod-shift alignment:** Test all 8 circular shifts $\pi_s = \text{roll}([0..7], s)$ and select the shift maximizing cosine similarity between the wearer's extensor (`Open`, `Wave-Out`) and flexor (`Close`, `Wave-In`) activation vectors and canonical `EMG-EPN-612` profiles (`EPN612_CANONICAL_RMS`). Recovers `8/8` integer pod rotations deterministically.
3. **Multimodal prototype vector (`160`-dim for `Edge`, `288`-dim for `Base`):** Concatenate the L2-normalized WaveFormer `fc_norm` embedding with four complementary spatial RMS views:
   $$v = \text{norm}\!\left[\,1.0\,\hat{e},\; 0.9\,u_{\text{rot}},\; 1.8\,\frac{u_{\text{rot}}}{\sum u_{\text{rot}}},\; 0.8\,\frac{\log(1 + r_{\text{rot}})}{4},\; 1.8\,\frac{r_{\text{rot}}}{\sum r_{\text{rot}}}\,\right]$$
   Average per class into 6 unit prototypes $P \in \mathbb{R}^{6 \times (D+32)}$ and score online via cosine logits $\ell = 16 \cdot (Pv + b)$.
4. **Adaptive rest thresholds:** Computed per user as the midpoint between the `90th` percentile of `Relax` activations and the `10th` percentile of the weakest active class, clamped to `[0.06, 0.12]` (mean) and `[0.16, 0.28]` (max).

---

## 6. Dual-Window Rest Short-Circuit (`P1` + Fast Release)

Before running the ONNX backbone on any window, `evaluate_rest_gate()` checks both:
- **Full window (`W=100`, `500 ms`):** `u_mean < θ_mean` and `u_max < θ_max`.
- **Trailing tail (`32` samples, `160 ms`):** `u_tail_mean < 0.85·θ_mean` and `u_tail_max < 0.85·θ_max`.

If **either** fires, the backbone is skipped completely (`logits = [6, -2, -2, -2, -2, -2]`). This yields two simultaneous wins:
- **Compute savings:** Skips **`~66.5–67.2%`** of backbone invocations during typical rest-heavy prosthetic use (`2.60 ms → 1.10 ms` average latency on Pi 5).
- **Ghost-transition suppression:** When a user relaxes from an `Open` or `Close` hold, the trailing `160 ms` drops to rest immediately — cutting release latency and preventing intermediate poses like `Pinch` from firing while muscles are unwinding.

---

## 7. Known Limitations & Next Research Directions

1. **Continuous virtual-band interpolation:** Current pod alignment corrects integer `45°` increments; a `22.5°` slip leaves every pod straddling two muscles. Continuous Gaussian circular interpolation over the 8-electrode ring would remove this quantization error.
2. **Trained few-shot adapter vs nearest-prototype:** Fitting a regularized logistic regression / ridge probe or lightweight LoRA adapter on the `160`-dim features (instead of hand-weighted cosine similarity) could push calibrated macro-F1 past the zero-shot baseline while retaining low calibration time.
3. **EMG + IMU fusion:** Forearm pronation/supination shifts `Wave-In`, `Wave-Out`, and `Pinch` muscle recruitment. Fusing the Myo's 9-DoF orientation when BLE bandwidth permits (e.g., `25 Hz` IMU) can address the limb-position effect.
4. **Proportional amplitude modulation:** Scaling grasp closure smoothly by normalized contraction RMS $u_{\text{rot}}$ allows continuous force/aperture control while keeping discrete classification reliability.
