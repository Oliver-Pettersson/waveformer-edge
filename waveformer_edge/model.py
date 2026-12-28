"""WaveFormer & WaveFormer-Edge PyTorch architecture.

Implements the WaveFormer backbone from Chen et al. (arXiv:2506.11168v3;
https://github.com/ForeverBlue816/WaveFormer) together with edge-deployment
enhancements for ARM Cortex-A76 CPUs (Raspberry Pi 5):
  - Pure-PyTorch Haar (db1) / db2 initialization (no PyWavelets required)
  - Scale folding (``WTConv2d.fold_scales_inplace()``) for zero-overhead inference
  - Frozen static 2D positional & RoPE cos/sin caches (``export_folded_copy()``)
  - Compact ``Waveformer_edge()`` preset (567K params, 24.2 MMACs, 500 ms window)
  - Exact parameter and MAC/FLOP accounting helpers
"""

from __future__ import annotations

import copy
import math
from functools import partial
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import pywt as _pywt
except ImportError:  # pragma: no cover - optional; pure-PyTorch db1/db2 included
    _pywt = None


def trunc_normal_(
    tensor: torch.Tensor, mean: float = 0.0, std: float = 1.0, a: float = -2.0, b: float = 2.0
) -> torch.Tensor:
    """Truncated normal initializer matching ``timm.layers.trunc_normal_``."""
    with torch.no_grad():
        return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=mean + a * std, b=mean + b * std)


def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    """Compute 1D sine-cosine positional embeddings for positions ``pos``."""
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000.0**omega)
    out = np.einsum("m,d->md", pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_1d_sincos_pos_embed(embed_dim: int, grid_size: int, cls_token: bool = False) -> np.ndarray:
    """Generate 1D sine-cosine positional embeddings of length ``grid_size`` (+1 if ``cls_token``)."""
    grid_w = np.arange(grid_size, dtype=np.float32)
    pos_embed = get_1d_sincos_pos_embed_from_grid(embed_dim, grid_w)
    if cls_token:
        pos_embed = np.concatenate([np.zeros((1, embed_dim), dtype=np.float32), pos_embed], axis=0)
    return pos_embed


def _wavelet_coefficients(wave: str) -> tuple[list[float], list[float], list[float], list[float]]:
    """Return ``(dec_lo, dec_hi, rec_lo, rec_hi)`` without requiring PyWavelets."""
    if _pywt is not None:
        w = _pywt.Wavelet(wave)
        return list(w.dec_lo), list(w.dec_hi), list(w.rec_lo), list(w.rec_hi)

    name = str(wave).lower()
    if name in ("db1", "haar"):
        s = 2.0**-0.5
        return [s, s], [-s, s], [s, s], [s, -s]
    if name == "db2":
        sq3 = math.sqrt(3.0)
        denom = 4.0 * math.sqrt(2.0)
        rec_lo = [(1.0 + sq3) / denom, (3.0 + sq3) / denom, (3.0 - sq3) / denom, (1.0 - sq3) / denom]
        rec_hi = [rec_lo[3], -rec_lo[2], rec_lo[1], -rec_lo[0]]
        return rec_lo[::-1], rec_hi[::-1], rec_lo, rec_hi
    raise ValueError(f"Unsupported wavelet {wave!r} without PyWavelets installed; use 'db1' or 'db2'.")


class PatchEmbed(nn.Module):
    """Multi-variate sEMG signal to 2D patch embedding ``(B, 1, C, T) -> (B, D, C', T')``."""

    def __init__(
        self,
        input_channels: int = 1,
        patch_size: tuple[int, int] = (1, 20),
        embed_dim: int = 256,
        norm_layer: type[nn.Module] | None = nn.LayerNorm,
        activation_fct: type[nn.Module] | None = nn.GELU,
        flatten: bool = False,
    ) -> None:
        super().__init__()
        self.patch_size = (int(patch_size[0]), int(patch_size[1]))
        self.embed_dim = int(embed_dim)
        self.flatten = bool(flatten)

        self.proj = nn.Conv2d(input_channels, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.norm = norm_layer(self.embed_dim) if norm_layer is not None else nn.Identity()
        self.act_ft = activation_fct() if activation_fct is not None else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = self.act_ft(self.norm(x.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)
        return x


def create_learnable_wavelet_filter(
    wave: str,
    in_size: int,
    out_size: int,
    init_scale: float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> tuple[nn.Parameter, nn.Parameter]:
    """Initialize learnable 2D wavelet decomposition and reconstruction filter banks."""
    dec_lo_l, dec_hi_l, rec_lo_l, rec_hi_l = _wavelet_coefficients(wave)

    dec_hi = torch.tensor(dec_hi_l[::-1], dtype=dtype)
    dec_lo = torch.tensor(dec_lo_l[::-1], dtype=dtype)
    dec_2d = torch.stack(
        [
            dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1),
            dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1),
            dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1),
            dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1),
        ],
        dim=0,
    )
    dec_2d = dec_2d[:, None].repeat(in_size, 1, 1, 1) * float(init_scale)

    rec_hi = torch.tensor(rec_hi_l[::-1], dtype=dtype).flip(dims=[0])
    rec_lo = torch.tensor(rec_lo_l[::-1], dtype=dtype).flip(dims=[0])
    rec_2d = torch.stack(
        [
            rec_lo.unsqueeze(0) * rec_lo.unsqueeze(1),
            rec_lo.unsqueeze(0) * rec_hi.unsqueeze(1),
            rec_hi.unsqueeze(0) * rec_lo.unsqueeze(1),
            rec_hi.unsqueeze(0) * rec_hi.unsqueeze(1),
        ],
        dim=0,
    )
    rec_2d = rec_2d[:, None].repeat(out_size, 1, 1, 1) * float(init_scale)

    return nn.Parameter(dec_2d, requires_grad=True), nn.Parameter(rec_2d, requires_grad=True)


def wavelet_transform(x: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
    """2D depthwise wavelet decomposition splitting each channel into ``[LL, LH, HL, HH]``."""
    _b, c, _h, _w = x.shape
    pad = (filters.shape[-1] // 2, filters.shape[-2] // 2)
    out = F.conv2d(x, filters, bias=None, stride=2, groups=c, padding=pad)
    b_out, _c_out, new_h, new_w = out.shape
    return out.view(b_out, c, 4, new_h, new_w)


def inverse_wavelet_transform(x: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
    """2D depthwise inverse wavelet reconstruction from ``(B, C, 4, hh, ww)``."""
    b, c, _four, hh, ww = x.shape
    out = x.reshape(b, c * 4, hh, ww)
    pad = (filters.shape[3] // 2, filters.shape[2] // 2)
    return F.conv_transpose2d(out, filters, stride=2, groups=c, padding=pad)


class _ScaleModule(nn.Module):
    """Channel-wise learnable affine scaling parameter (foldable into preceding conv)."""

    def __init__(self, dims: list[int], init_scale: float = 1.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(*dims) * float(init_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x


class WTConv2d(nn.Module):
    """Multi-level learnable 2D Wavelet Convolution with high-frequency subband dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        bias: bool = True,
        wt_levels: int = 3,
        wt_type: str = "db1",
        init_scale: float = 1.0,
        highfreq_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert in_channels == out_channels, "WTConv2d requires in_channels == out_channels"
        self.in_channels = int(in_channels)
        self.wt_levels = int(wt_levels)
        self.stride = int(stride)
        self.highfreq_dropout = float(highfreq_dropout)

        dec_filters, rec_filters = create_learnable_wavelet_filter(
            wave=wt_type,
            in_size=self.in_channels,
            out_size=self.in_channels,
            init_scale=init_scale,
        )
        self.wt_filter = dec_filters
        self.iwt_filter = rec_filters

        conv_pad: int | str = kernel_size // 2 if (int(kernel_size) % 2 == 1) else "same"
        self.base_conv = nn.Conv2d(
            self.in_channels,
            self.in_channels,
            kernel_size=kernel_size,
            padding=conv_pad,
            stride=1,
            dilation=1,
            groups=self.in_channels,
            bias=bias,
        )
        self.base_scale = _ScaleModule([1, self.in_channels, 1, 1], init_scale=1.0)

        self.wavelet_convs = nn.ModuleList(
            [
                nn.Conv2d(
                    self.in_channels * 4,
                    self.in_channels * 4,
                    kernel_size=kernel_size,
                    padding=conv_pad,
                    stride=1,
                    dilation=1,
                    groups=self.in_channels * 4,
                    bias=False,
                )
                for _ in range(self.wt_levels)
            ]
        )
        self.wavelet_scale = nn.ModuleList(
            [_ScaleModule([1, self.in_channels * 4, 1, 1], init_scale=0.1) for _ in range(self.wt_levels)]
        )

    @torch.no_grad()
    def fold_scales_inplace(self) -> None:
        """Fold ``_ScaleModule`` weights into preceding depthwise convs for zero-overhead inference."""
        if isinstance(self.base_scale, _ScaleModule):
            s_base = self.base_scale.weight.detach().reshape(-1)
            self.base_conv.weight.mul_(s_base.view(-1, 1, 1, 1))
            if self.base_conv.bias is not None:
                self.base_conv.bias.mul_(s_base)
            self.base_scale = nn.Identity()

        for lvl in range(self.wt_levels):
            sc = self.wavelet_scale[lvl]
            conv = self.wavelet_convs[lvl]
            if isinstance(sc, _ScaleModule):
                s_lvl = sc.weight.detach().reshape(-1)
                conv.weight.mul_(s_lvl.view(-1, 1, 1, 1))
                if conv.bias is not None:
                    conv.bias.mul_(s_lvl)
                self.wavelet_scale[lvl] = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_ll_in_levels: list[torch.Tensor] = []
        x_h_in_levels: list[torch.Tensor] = []
        shapes_in_levels: list[torch.Size] = []

        curr_x_ll = x
        for lvl in range(self.wt_levels):
            curr_shape = curr_x_ll.shape
            shapes_in_levels.append(curr_shape)

            if (curr_shape[2] % 2 != 0) or (curr_shape[3] % 2 != 0):
                curr_x_ll = F.pad(curr_x_ll, (0, curr_shape[3] % 2, 0, curr_shape[2] % 2))

            dec_out = wavelet_transform(curr_x_ll, self.wt_filter)
            flat = dec_out.view(dec_out.shape[0], dec_out.shape[1] * 4, dec_out.shape[3], dec_out.shape[4])
            flat = self.wavelet_scale[lvl](self.wavelet_convs[lvl](flat))
            out_reshape = flat.view(*dec_out.shape)

            curr_x_ll = out_reshape[:, :, 0, :, :]
            hf = out_reshape[:, :, 1:4, :, :]
            if self.highfreq_dropout > 0.0 and self.training:
                hf = F.dropout(hf, p=self.highfreq_dropout, training=True)

            x_ll_in_levels.append(curr_x_ll)
            x_h_in_levels.append(hf)

        next_x_ll: torch.Tensor | int = 0
        for lvl in reversed(range(self.wt_levels)):
            curr_x_ll = x_ll_in_levels[lvl] + next_x_ll
            curr_x_h = x_h_in_levels[lvl]
            curr_shape = shapes_in_levels[lvl]

            cat_4 = torch.cat([curr_x_ll.unsqueeze(2), curr_x_h], dim=2)
            recon = inverse_wavelet_transform(cat_4, self.iwt_filter)
            next_x_ll = recon[:, :, : curr_shape[2], : curr_shape[3]]

        return self.base_scale(self.base_conv(x)) + next_x_ll


class DepthwiseSeparableConvWithWTConv2d(nn.Module):
    """Depthwise multi-level ``WTConv2d`` followed by ``1x1`` pointwise channel mixing."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        wt_levels: int = 3,
        wt_type: str = "db1",
        highfreq_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.depthwise = WTConv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            wt_levels=wt_levels,
            wt_type=wt_type,
            highfreq_dropout=highfreq_dropout,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class DropPath(nn.Module):
    """Stochastic Depth drop path per sample."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0:
            random_tensor.div_(keep_prob)
        return x * random_tensor


class Mlp(nn.Module):
    """Transformer feed-forward block (FC -> GELU -> Drop -> FC -> Drop)."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer: type[nn.Module] = nn.GELU,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) operating on ``(B, H, N, D)``."""

    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        assert dim % 2 == 0, "RoPE dimension must be even"
        self.dim = int(dim)
        self.base = float(base)
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32) / self.dim))
        self.register_buffer("_inv_freq", inv_freq, persistent=False)
        self._cached_seq_len: int = 0
        self._cached_cos: torch.Tensor | None = None
        self._cached_sin: torch.Tensor | None = None
        self._static_cos: torch.Tensor | None = None
        self._static_sin: torch.Tensor | None = None

    def freeze_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> None:
        """Freeze cos/sin tables into static tensors so ONNX export eliminates dynamic Range/Cos/Sin nodes."""
        cos_val, sin_val = self._get_cos_sin(seq_len, device, dtype)
        self._static_cos = cos_val.detach().clone()
        self._static_sin = sin_val.detach().clone()

    def _get_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._static_cos is not None
            and self._static_sin is not None
            and self._static_cos.shape[2] >= seq_len
            and self._static_cos.device == device
            and self._static_cos.dtype == dtype
        ):
            return self._static_cos[:, :, :seq_len, :], self._static_sin[:, :, :seq_len, :]
        if (
            self._cached_cos is None
            or self._cached_sin is None
            or self._cached_seq_len < seq_len
            or self._cached_cos.device != device
            or self._cached_cos.dtype != dtype
        ):
            pos = torch.arange(seq_len, dtype=torch.float32, device=device)
            freqs = pos[:, None] * self._inv_freq.to(device=device)[None, :]
            self._cached_cos = torch.cos(freqs).to(dtype).unsqueeze(0).unsqueeze(0)
            self._cached_sin = torch.sin(freqs).to(dtype).unsqueeze(0).unsqueeze(0)
            self._cached_seq_len = seq_len
        return self._cached_cos[:, :, :seq_len, :], self._cached_sin[:, :, :seq_len, :]

    def forward(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
        b, h, n, d = x.shape
        cos_val, sin_val = self._get_cos_sin(seq_len, x.device, x.dtype)
        xr = x.reshape(b, h, n, d // 2, 2)
        xe, xo = xr[..., 0], xr[..., 1]
        return torch.stack((xe * cos_val - xo * sin_val, xe * sin_val + xo * cos_val), dim=-1).reshape(b, h, n, d)


class RoPEAttention(nn.Module):
    """Multi-head self-attention with Rotary Positional Embeddings on Q and K."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        rope_dim: int | None = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = int(num_heads)
        self.dim = int(dim)
        self.head_dim = self.dim // self.num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(self.dim, self.dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.rope_dim = self.head_dim if rope_dim is None else int(rope_dim)
        assert self.rope_dim % 2 == 0
        self.rope_q = RotaryEmbedding(self.rope_dim)
        self.rope_k = RotaryEmbedding(self.rope_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if 0 < self.rope_dim <= self.head_dim:
            qr, qrem = q[..., : self.rope_dim], q[..., self.rope_dim :]
            kr, krem = k[..., : self.rope_dim], k[..., self.rope_dim :]
            q = torch.cat([self.rope_q(qr, seq_len=n), qrem], dim=-1)
            k = torch.cat([self.rope_k(kr, seq_len=n), krem], dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        if mask is not None:
            attn = attn + mask
        attn = self.attn_drop(torch.softmax(attn, dim=-1))
        return self.proj_drop(self.proj((attn @ v).transpose(1, 2).reshape(b, n, c)))


class WaveFormerBlock(nn.Module):
    """Pre-Norm Transformer block using ``RoPEAttention`` and ``Mlp``."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 2.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = RoPEAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * float(mlp_ratio)),
            act_layer=nn.GELU,
            drop=drop,
        )
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.drop_path1(self.attn(self.norm1(x), attn_mask))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class WaveFormer(nn.Module):
    """WaveFormer sEMG gesture classifier (`PatchEmbed` + `WTConv2d` + `RoPE` Transformer)."""

    def __init__(
        self,
        channels: int = 8,
        num_classes: int = 6,
        window_size: int = 200,
        time_steps: int | None = None,
        patch_size: tuple[int, int] = (1, 20),
        input_channels: int = 1,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        wt_levels: int = 3,
        wt_type: str = "db1",
        wt_kernel_size: int = 3,
        highfreq_dropout: float = 0.1,
        dropout: float = 0.1,
        drop_path: float = 0.1,
        norm_layer: type[nn.Module] | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__()
        _ = kwargs
        self.channels = int(channels)
        self.num_classes = int(num_classes)
        self.window_size = int(time_steps if time_steps is not None else window_size)
        self.input_channels = int(input_channels)
        self.patch_size = (int(patch_size[0]), int(patch_size[1]))
        self.embed_dim = int(embed_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.wt_levels = int(wt_levels)
        self.wt_type = str(wt_type)
        self.wt_kernel_size = int(wt_kernel_size)
        self.highfreq_dropout = float(highfreq_dropout)
        self.dropout = float(dropout)
        self.drop_path = float(drop_path)

        if norm_layer is None:
            norm_layer = partial(nn.LayerNorm, eps=1e-6)
        assert self.embed_dim % 2 == 0, "embed_dim must be even"

        self.patch_embed = PatchEmbed(
            input_channels=self.input_channels,
            patch_size=self.patch_size,
            embed_dim=self.embed_dim,
            flatten=False,
        )
        self.wavelet_conv = DepthwiseSeparableConvWithWTConv2d(
            in_channels=self.embed_dim,
            out_channels=self.embed_dim,
            kernel_size=self.wt_kernel_size,
            wt_levels=self.wt_levels,
            wt_type=self.wt_type,
            highfreq_dropout=self.highfreq_dropout,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))

        # Factored 2D spatial (electrode pod) + temporal (sin/cos) positional encoding
        self.grid_height = max(1, self.channels // self.patch_size[0])
        self.max_num_patches_x = max(1, self.window_size // self.patch_size[1])
        self.pos_embed_x = nn.Parameter(
            torch.zeros(1, self.max_num_patches_x + 1, self.embed_dim // 2), requires_grad=False
        )
        self.pos_embed_y = nn.Embedding(self.grid_height + 1, self.embed_dim // 2, padding_idx=0)

        dpr = np.linspace(0.0, self.drop_path, self.depth).tolist() if self.depth > 0 else []
        self.blocks = nn.ModuleList(
            [
                WaveFormerBlock(
                    dim=self.embed_dim,
                    num_heads=self.num_heads,
                    mlp_ratio=self.mlp_ratio,
                    qkv_bias=True,
                    drop=self.dropout,
                    attn_drop=0.0,
                    drop_path=float(dpr[i]),
                    norm_layer=norm_layer,
                )
                for i in range(self.depth)
            ]
        )
        self.norm = norm_layer(self.embed_dim)
        self.fc_norm = nn.LayerNorm(self.embed_dim, eps=1e-6)
        self.head = nn.Linear(self.embed_dim, self.num_classes)
        self._static_pos_2d: torch.Tensor | None = None
        self._cached_pos_2d: torch.Tensor | None = None
        self._cached_pos_key: tuple[int, int, torch.device, torch.dtype] | None = None

        self.initialize_weights()

    def initialize_weights(self) -> None:
        _pos_y = torch.randn(self.pos_embed_y.num_embeddings - 1, self.pos_embed_y.embedding_dim) * 0.02
        trunc_normal_(_pos_y, std=0.02)
        with torch.no_grad():
            self.pos_embed_y.weight[1:] = _pos_y
        _pos_x = get_1d_sincos_pos_embed(
            self.pos_embed_x.shape[-1], self.pos_embed_x.shape[-2] - 1, cls_token=True
        )
        self.pos_embed_x.data.copy_(torch.from_numpy(_pos_x).float().unsqueeze(0))

        w = self.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)
        trunc_normal_(self.head.weight, std=0.01)
        if self.head.bias is not None:
            nn.init.constant_(self.head.bias, 0.0)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0.0)
            nn.init.constant_(m.weight, 1.0)

    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            return x
        if x.dim() == 3:
            if x.shape[1] == self.channels:
                return x.unsqueeze(1)
            if x.shape[2] == self.channels:
                return x.transpose(1, 2).unsqueeze(1)
        raise ValueError(
            f"Expected input shape (B, 1, {self.channels}, T), (B, {self.channels}, T), or (B, T, {self.channels}); "
            f"got {tuple(x.shape)}"
        )

    def _build_pos_2d(self, hp: int, wp: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        y_ids = torch.arange(1, hp + 1, device=device, dtype=torch.long)
        pos_y = self.pos_embed_y(y_ids.clamp(max=self.grid_height)).unsqueeze(1).expand(hp, wp, -1).unsqueeze(0)
        if wp <= self.max_num_patches_x:
            pos_x_seq = self.pos_embed_x[:, 1 : 1 + wp, :]
        else:
            pos_x_seq = F.interpolate(
                self.pos_embed_x[:, 1:, :].transpose(1, 2), size=wp, mode="linear", align_corners=False
            ).transpose(1, 2)
        pos_x = pos_x_seq.unsqueeze(1).expand(1, hp, wp, -1)
        return torch.cat([pos_y, pos_x], dim=-1).reshape(1, hp * wp, self.embed_dim).to(dtype=dtype)

    def export_folded_copy(self) -> WaveFormer:
        """Return an eval copy with folded ``WTConv2d`` scales and frozen static pos/RoPE tables."""
        model_copy = copy.deepcopy(self).eval()
        model_copy.wavelet_conv.depthwise.fold_scales_inplace()
        dev = model_copy.patch_embed.proj.weight.device
        dtype = model_copy.patch_embed.proj.weight.dtype
        hp, wp = model_copy.grid_height, model_copy.max_num_patches_x
        model_copy._static_pos_2d = model_copy._build_pos_2d(hp=hp, wp=wp, device=dev, dtype=dtype).detach()
        seq_len = 1 + hp * wp
        for blk in model_copy.blocks:
            blk.attn.rope_q.freeze_cache(seq_len=seq_len, device=dev, dtype=dtype)
            blk.attn.rope_k.freeze_cache(seq_len=seq_len, device=dev, dtype=dtype)
        return model_copy

    def forward_encoder_all_patches(
        self,
        x: torch.Tensor,
        pos_embed_y_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_4d = self._prepare_input(x)
        x = self.wavelet_conv(self.patch_embed(x_4d))
        bsz, dim, hp, wp = x.shape

        if pos_embed_y_ids is None:
            if (
                self._static_pos_2d is not None
                and self._static_pos_2d.shape == (1, hp * wp, dim)
                and self._static_pos_2d.device == x.device
                and self._static_pos_2d.dtype == x.dtype
            ):
                pos_2d = self._static_pos_2d
            elif not self.training and not torch.is_grad_enabled():
                key = (hp, wp, x.device, x.dtype)
                if self._cached_pos_2d is None or self._cached_pos_key != key:
                    self._cached_pos_2d = self._build_pos_2d(hp=hp, wp=wp, device=x.device, dtype=x.dtype).detach()
                    self._cached_pos_key = key
                pos_2d = self._cached_pos_2d
            else:
                pos_2d = self._build_pos_2d(hp=hp, wp=wp, device=x.device, dtype=x.dtype)
        else:
            pos_y = self.pos_embed_y(pos_embed_y_ids.clamp(max=self.grid_height))
            if wp <= self.max_num_patches_x:
                pos_x_seq = self.pos_embed_x[:, 1 : 1 + wp, :]
            else:
                pos_x_seq = F.interpolate(
                    self.pos_embed_x[:, 1:, :].transpose(1, 2), size=wp, mode="linear", align_corners=False
                ).transpose(1, 2)
            pos_x = pos_x_seq.unsqueeze(1).expand(bsz, hp, wp, -1)
            pos_2d = torch.cat([pos_y, pos_x], dim=-1).reshape(bsz, hp * wp, dim).to(dtype=x.dtype)

        x_tokens = x.flatten(2).transpose(1, 2) + pos_2d
        cls_token = self.cls_token.expand(bsz, -1, -1)
        x_seq = torch.cat((cls_token, x_tokens), dim=1)
        for blk in self.blocks:
            x_seq = blk(x_seq)
        return self.norm(x_seq)

    def forward_features(self, x: torch.Tensor, pos_embed_y: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_encoder_all_patches(x, pos_embed_y_ids=pos_embed_y)[:, 0]

    def forward_head(self, x: torch.Tensor, pre_logits: bool = False) -> torch.Tensor:
        x = self.fc_norm(x)
        return x if pre_logits else self.head(x)

    def forward_with_embedding(
        self, x: torch.Tensor, pos_embed_y: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(logits, fc_norm_embedding)`` in a single forward pass."""
        emb = self.fc_norm(self.forward_features(x, pos_embed_y=pos_embed_y))
        return self.head(emb), emb

    def forward(self, x: torch.Tensor, pos_embed_y: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_head(self.forward_features(x, pos_embed_y=pos_embed_y))


def Waveformer_base(**kwargs: object) -> WaveFormer:
    """WaveFormer-Base matching Chen et al. (arXiv:2506.11168v3; 3.28M params, W=200)."""
    defaults: dict[str, object] = {
        "channels": 8,
        "num_classes": 6,
        "window_size": 200,
        "patch_size": (1, 20),
        "embed_dim": 256,
        "depth": 6,
        "num_heads": 8,
        "mlp_ratio": 2.0,
        "wt_levels": 3,
        "wt_type": "db1",
        "wt_kernel_size": 3,
        "highfreq_dropout": 0.1,
        "dropout": 0.1,
        "drop_path": 0.1,
    }
    defaults.update(kwargs)
    return WaveFormer(**defaults)  # type: ignore[arg-type]


def Waveformer_edge(**kwargs: object) -> WaveFormer:
    """WaveFormer-Edge (Small-Compact) targeting ARM Cortex-A76 (567K params, W=100)."""
    defaults: dict[str, object] = {
        "channels": 8,
        "num_classes": 6,
        "window_size": 100,
        "patch_size": (1, 20),
        "embed_dim": 128,
        "depth": 4,
        "num_heads": 4,
        "mlp_ratio": 2.0,
        "wt_levels": 2,
        "wt_type": "db1",
        "wt_kernel_size": 3,
        "highfreq_dropout": 0.1,
        "dropout": 0.1,
        "drop_path": 0.05,
    }
    defaults.update(kwargs)
    return WaveFormer(**defaults)  # type: ignore[arg-type]


def count_parameters(model: WaveFormer) -> dict[str, int]:
    """Return total, trainable, and per-module parameter counts."""
    return {
        "total": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "patch_embed": sum(p.numel() for p in model.patch_embed.parameters()),
        "wavelet_conv": sum(p.numel() for p in model.wavelet_conv.parameters()),
        "pos_and_cls": model.cls_token.numel() + model.pos_embed_x.numel() + model.pos_embed_y.weight.numel(),
        "transformer_blocks": sum(p.numel() for p in model.blocks.parameters()),
        "norm_and_head": (
            sum(p.numel() for p in model.norm.parameters())
            + sum(p.numel() for p in model.fc_norm.parameters())
            + sum(p.numel() for p in model.head.parameters())
        ),
    }


def estimate_macs(model: WaveFormer) -> dict[str, Any]:
    """Compute exact per-window MACs & FLOPs for batch size ``B=1``."""
    was_training = model.training
    model.eval()
    macs: dict[str, int] = {"conv": 0, "linear": 0, "attn_qk_av": 0, "wt_dwt_idwt": 0}
    hooks = []

    def _h_conv(mod: nn.Conv2d, _inp: Any, out: torch.Tensor) -> None:
        b, cout, oh, ow = out.shape
        kh, kw = mod.kernel_size if isinstance(mod.kernel_size, tuple) else (mod.kernel_size, mod.kernel_size)
        macs["conv"] += b * cout * oh * ow * (mod.in_channels // mod.groups) * kh * kw

    def _h_lin(mod: nn.Linear, inp: Any, _out: torch.Tensor) -> None:
        x = inp[0]
        macs["linear"] += (x.numel() // mod.in_features) * mod.in_features * mod.out_features

    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(_h_conv))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(_h_lin))

    dummy = torch.zeros(1, model.input_channels, model.channels, model.window_size)
    with torch.no_grad():
        _ = model(dummy)
    for h in hooks:
        h.remove()

    hp = model.channels // model.patch_size[0]
    wp = model.window_size // model.patch_size[1]
    n_tok = 1 + hp * wp
    macs["attn_qk_av"] = model.depth * (2 * n_tok * n_tok * model.embed_dim)

    ch, cw = hp, wp
    d_dim = model.embed_dim
    k_wt = model.wavelet_conv.depthwise.wt_filter.shape[-1] * model.wavelet_conv.depthwise.wt_filter.shape[-2]
    wt_macs = 0
    for _ in range(model.wt_levels):
        ch_p = ch + (ch % 2)
        cw_p = cw + (cw % 2)
        nh, nw = ch_p // 2, cw_p // 2
        wt_macs += 2 * (4 * d_dim * nh * nw * k_wt)
        ch, cw = nh, nw
    macs["wt_dwt_idwt"] = wt_macs

    if was_training:
        model.train()

    total_macs = sum(macs.values())
    return {
        "tokens": n_tok,
        "grid_hw": (hp, wp),
        "total_macs": total_macs,
        "total_flops": 2 * total_macs,
        "breakdown": macs,
    }
