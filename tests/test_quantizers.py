"""Unit tests for symmetric INT8/FP16 quantization and size accounting."""

from __future__ import annotations

import torch
import torch.nn as nn

from vlm_quant_lab.models import CrossModalVLM
from vlm_quant_lab.quantizers import (
    SUPPORTED_METHODS,
    apply_quantization,
    estimate_model_size_mb,
    quantize_tensor_symmetric,
)


def test_perchannel_reduces_error_on_outlier_weight() -> None:
    w = torch.randn(32, 64) * 0.1
    w[0, :] *= 25.0  # One heavy outlier output channel.
    dq_pt, _ = quantize_tensor_symmetric(w, per_channel=False, num_bits=8)
    dq_pc, _ = quantize_tensor_symmetric(w, per_channel=True, num_bits=8)
    err_pt = float((w - dq_pt).pow(2).mean().item())
    err_pc = float((w - dq_pc).pow(2).mean().item())
    assert err_pc < err_pt * 0.25


def test_apply_quantization_does_not_mutate_base_model() -> None:
    base = CrossModalVLM(dim=64, depth=2).eval()
    orig = {k: v.clone() for k, v in base.state_dict().items()}
    for method in SUPPORTED_METHODS:
        q_model, p_map = apply_quantization(base, method=method, protected_layers=["classifier"])
        assert len(p_map) > 0
        assert q_model is not base
    for k, v in base.state_dict().items():
        assert torch.equal(v, orig[k]), f"Base model mutated on {k}"


def test_size_ordering_matches_precision_levels() -> None:
    base = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 128)).eval()
    m_fp32, p_fp32 = apply_quantization(base, "fp32")
    m_fp16, p_fp16 = apply_quantization(base, "fp16")
    m_mix, p_mix = apply_quantization(base, "mixed_precision_sensitivity", protected_layers=["2"])
    m_i8, p_i8 = apply_quantization(base, "int8_perchannel_weight")
    m_i4m, p_i4m = apply_quantization(base, "int4_mixed_sensitivity", protected_layers=["2"])

    s_fp32, ref = estimate_model_size_mb(m_fp32, p_fp32)
    s_fp16, _ = estimate_model_size_mb(m_fp16, p_fp16)
    s_mix, _ = estimate_model_size_mb(m_mix, p_mix)
    s_i8, _ = estimate_model_size_mb(m_i8, p_i8)
    s_i4m, _ = estimate_model_size_mb(m_i4m, p_i4m)

    assert abs(s_fp32 - ref) < 1e-6
    assert s_i4m < s_i8 < s_mix < s_fp16 < s_fp32
    assert p_mix["2"] == "fp16"
    assert p_mix["0"] == "int8_perchannel"
    assert p_i4m["0"] == "int4_perchannel"
