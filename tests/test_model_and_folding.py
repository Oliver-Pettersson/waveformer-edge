"""Tests for WaveFormer-Base / WaveFormer-Edge architecture, scale folding, and MAC counts."""

from __future__ import annotations

import torch

from waveformer_edge.model import (
    Waveformer_base,
    Waveformer_edge,
    count_parameters,
    estimate_macs,
)


def test_parameter_counts_and_macs() -> None:
    base = Waveformer_base().eval()
    edge = Waveformer_edge().eval()
    assert count_parameters(base)["total"] == 3_281_158
    assert count_parameters(edge)["total"] == 567_366

    bm, em = estimate_macs(base), estimate_macs(edge)
    assert bm["tokens"] == 81
    assert em["tokens"] == 41
    assert bm["total_macs"] / em["total_macs"] > 11.5


def test_scale_folding_and_frozen_cache_exact_equivalence() -> None:
    edge = Waveformer_edge().eval()
    folded = edge.export_folded_copy().eval()

    x = torch.randn(3, 1, 8, 100)
    with torch.no_grad():
        l_ref, e_ref = edge.forward_with_embedding(x)
        l_fld, e_fld = folded.forward_with_embedding(x)

    assert torch.max(torch.abs(l_ref - l_fld)).item() < 1e-5
    assert torch.max(torch.abs(e_ref - e_fld)).item() < 1e-5
    assert isinstance(folded.wavelet_conv.depthwise.base_scale, torch.nn.Identity)
    for sc in folded.wavelet_conv.depthwise.wavelet_scale:
        assert isinstance(sc, torch.nn.Identity)
