"""Clean-room post-training quantization recipes and exact footprint accounting."""

from __future__ import annotations

import copy
from typing import Dict, Iterable, Set

import torch
import torch.nn as nn

from .models import iter_linear_layers

SUPPORTED_METHODS = (
    "fp32",
    "fp16",
    "int8_pertensor_naive",
    "int8_perchannel_weight",
    "mixed_precision_sensitivity",
    "int4_pertensor_naive",
    "int4_mixed_sensitivity",
)


def quantize_tensor_symmetric(
    tensor: torch.Tensor,
    per_channel: bool = False,
    num_bits: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fake-quantize a weight tensor symmetrically and return (dequantized_fp32, scale)."""
    qmax = float((1 << (num_bits - 1)) - 1)
    w = tensor.detach().float()
    if per_channel and w.ndim >= 2:
        max_abs = w.abs().amax(dim=tuple(range(1, w.ndim)), keepdim=True)
    else:
        max_abs = w.abs().max()
    scale = torch.clamp(max_abs / qmax, min=1e-8)
    q = torch.clamp(torch.round(w / scale), min=-qmax, max=qmax)
    return q * scale, scale


def _apply_fp16_roundtrip(layer: nn.Linear) -> None:
    with torch.no_grad():
        layer.weight.copy_(layer.weight.detach().to(torch.float16).to(torch.float32))
        if layer.bias is not None:
            layer.bias.copy_(layer.bias.detach().to(torch.float16).to(torch.float32))


def _apply_int_weight_quant(layer: nn.Linear, per_channel: bool, num_bits: int = 8) -> None:
    with torch.no_grad():
        dq, _ = quantize_tensor_symmetric(
            layer.weight,
            per_channel=per_channel,
            num_bits=num_bits,
        )
        layer.weight.copy_(dq)


def apply_quantization(
    base_model: nn.Module,
    method: str,
    protected_layers: Iterable[str] | None = None,
) -> tuple[nn.Module, Dict[str, str]]:
    """Return a quantized deep copy of ``base_model`` plus its per-layer precision map."""
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported quantization method: {method!r}")

    model = copy.deepcopy(base_model).eval()
    protected: Set[str] = set(protected_layers or ())
    precision_map: Dict[str, str] = {}

    for name, layer in iter_linear_layers(model):
        if method == "fp32":
            precision_map[name] = "fp32"
        elif method == "fp16":
            _apply_fp16_roundtrip(layer)
            precision_map[name] = "fp16"
        elif method == "int8_pertensor_naive":
            _apply_int_weight_quant(layer, per_channel=False, num_bits=8)
            precision_map[name] = "int8_pertensor"
        elif method == "int8_perchannel_weight":
            _apply_int_weight_quant(layer, per_channel=True, num_bits=8)
            precision_map[name] = "int8_perchannel"
        elif method == "mixed_precision_sensitivity":
            if name in protected:
                _apply_fp16_roundtrip(layer)
                precision_map[name] = "fp16"
            else:
                _apply_int_weight_quant(layer, per_channel=True, num_bits=8)
                precision_map[name] = "int8_perchannel"
        elif method == "int4_pertensor_naive":
            _apply_int_weight_quant(layer, per_channel=False, num_bits=4)
            precision_map[name] = "int4_pertensor"
        elif method == "int4_mixed_sensitivity":
            if name in protected:
                _apply_fp16_roundtrip(layer)
                precision_map[name] = "fp16"
            else:
                _apply_int_weight_quant(layer, per_channel=True, num_bits=4)
                precision_map[name] = "int4_perchannel"

    return model, precision_map


def estimate_model_size_mb(
    model: nn.Module,
    precision_map: Dict[str, str],
) -> tuple[float, float]:
    """Estimate effective stored model size in MB (weights + scale overhead) and FP32 baseline MB.

    Linear layers are accounted according to ``precision_map``:
      - ``fp32``: 4 bytes/param
      - ``fp16``: 2 bytes/param
      - ``int8_pertensor``: 1 byte/param + 2 bytes per tensor (FP16 scale)
      - ``int8_perchannel``: 1 byte/param + 2 bytes per output channel (FP16 scale)
      - ``int4_pertensor``: 0.5 bytes/param + 2 bytes per tensor (FP16 scale)
      - ``int4_perchannel``: 0.5 bytes/param + 2 bytes per output channel (FP16 scale)
    Non-linear parameters (embeddings, layernorms, biases) stay in FP16 for compressed schemes
    and FP32 for the ``fp32`` baseline.
    """
    is_baseline = all(v == "fp32" for v in precision_map.values()) if precision_map else True
    linear_weight_ids = {id(layer.weight) for _, layer in iter_linear_layers(model)}
    linear_by_id = {id(layer.weight): (name, layer) for name, layer in iter_linear_layers(model)}

    total_bytes = 0.0
    fp32_bytes = 0.0
    for param in model.parameters():
        n = param.numel()
        fp32_bytes += n * 4.0
        pid = id(param)
        if pid in linear_weight_ids:
            name, layer = linear_by_id[pid]
            scheme = precision_map.get(name, "fp32")
            if scheme == "fp32":
                total_bytes += n * 4.0
            elif scheme == "fp16":
                total_bytes += n * 2.0
            elif scheme == "int8_pertensor":
                total_bytes += n * 1.0 + 2.0
            elif scheme == "int8_perchannel":
                total_bytes += n * 1.0 + layer.out_features * 2.0
            elif scheme == "int4_pertensor":
                total_bytes += n * 0.5 + 2.0
            elif scheme == "int4_perchannel":
                total_bytes += n * 0.5 + layer.out_features * 2.0
            else:
                total_bytes += n * 4.0
        else:
            total_bytes += n * (4.0 if is_baseline else 2.0)

    mb = 1024.0 * 1024.0
    return total_bytes / mb, fp32_bytes / mb
