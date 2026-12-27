"""Forward-hook activation kurtosis & weight SQNR layer sensitivity profiler."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn

from .datasets import VQASample
from .models import iter_linear_layers
from .quantizers import quantize_tensor_symmetric


@dataclass
class LayerSensitivity:
    """Quantization fragility diagnostics for a single nn.Linear layer."""

    name: str
    params: int
    sqnr_pertensor_db: float
    sqnr_perchannel_db: float
    act_kurtosis: float
    weight_outlier_ratio: float
    composite_sensitivity: float

    def to_dict(self) -> dict:
        return asdict(self)


def _sqnr_db(original: torch.Tensor, quantized: torch.Tensor) -> float:
    w = original.detach().float()
    err = w - quantized.detach().float()
    signal_p = float((w * w).sum().item())
    noise_p = float((err * err).sum().item())
    if noise_p <= 1e-18:
        return 100.0
    return float(10.0 * np.log10(max(signal_p, 1e-18) / noise_p))


def _excess_kurtosis(x: torch.Tensor) -> float:
    flat = x.detach().float().reshape(-1)
    if flat.numel() < 16:
        return 0.0
    mean = flat.mean()
    centered = flat - mean
    var = (centered * centered).mean()
    if float(var.item()) <= 1e-12:
        return 0.0
    fourth = (centered * centered * centered * centered).mean()
    return float(torch.clamp(fourth / (var * var) - 3.0, min=-3.0, max=500.0).item())


def _zscore(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return np.zeros_like(arr)
    std = float(arr.std())
    if std <= 1e-12:
        return np.zeros_like(arr)
    return (arr - float(arr.mean())) / std


@torch.no_grad()
def profile_linear_sensitivity(
    wrapper: object,
    model: nn.Module,
    calibration_samples: Sequence[VQASample],
    batch_size: int = 8,
) -> List[LayerSensitivity]:
    """Profile all nn.Linear layers over a small calibration slice using forward hooks."""
    model.eval()
    linear_layers = iter_linear_layers(model)
    kurt_acc: Dict[str, List[float]] = {name: [] for name, _ in linear_layers}
    hooks = []

    def _make_hook(layer_name: str):
        def _hook(_mod: nn.Module, inputs: tuple, _output: torch.Tensor) -> None:
            if inputs and isinstance(inputs[0], torch.Tensor):
                kurt_acc[layer_name].append(_excess_kurtosis(inputs[0]))

        return _hook

    for name, layer in linear_layers:
        hooks.append(layer.register_forward_hook(_make_hook(name)))

    try:
        for start in range(0, len(calibration_samples), batch_size):
            batch = calibration_samples[start : start + batch_size]
            if batch:
                wrapper.forward_samples(model, batch)
    finally:
        for h in hooks:
            h.remove()

    names: List[str] = []
    params_list: List[int] = []
    sqnr_pt_list: List[float] = []
    sqnr_pc_list: List[float] = []
    kurt_list: List[float] = []
    outlier_list: List[float] = []

    for name, layer in linear_layers:
        w = layer.weight.detach().float()
        dq_pt, _ = quantize_tensor_symmetric(w, per_channel=False, num_bits=8)
        dq_pc, _ = quantize_tensor_symmetric(w, per_channel=True, num_bits=8)
        names.append(name)
        params_list.append(int(w.numel()))
        sqnr_pt_list.append(_sqnr_db(w, dq_pt))
        sqnr_pc_list.append(_sqnr_db(w, dq_pc))
        k_vals = kurt_acc.get(name) or [0.0]
        kurt_list.append(float(np.mean(k_vals)))
        outlier_list.append(float(w.abs().max().item() / (w.std().item() + 1e-8)))

    # Lower SQNR => higher fragility; higher kurtosis & outlier ratio => higher fragility.
    z_sqnr = -_zscore(sqnr_pt_list)
    z_kurt = _zscore([np.log1p(max(k, 0.0)) for k in kurt_list])
    z_out = _zscore([np.log1p(max(o, 0.0)) for o in outlier_list])
    composite = 0.40 * z_sqnr + 0.35 * z_kurt + 0.25 * z_out

    profiles = [
        LayerSensitivity(
            name=names[i],
            params=params_list[i],
            sqnr_pertensor_db=round(sqnr_pt_list[i], 3),
            sqnr_perchannel_db=round(sqnr_pc_list[i], 3),
            act_kurtosis=round(kurt_list[i], 3),
            weight_outlier_ratio=round(outlier_list[i], 3),
            composite_sensitivity=round(float(composite[i]), 4),
        )
        for i in range(len(names))
    ]
    profiles.sort(key=lambda p: p.composite_sensitivity, reverse=True)
    return profiles


def select_protected_layers(
    profiles: Sequence[LayerSensitivity],
    keep_fp16_frac: float = 0.15,
) -> List[str]:
    """Select the most sensitive fraction of linear layers to keep at FP16 precision."""
    if not profiles or keep_fp16_frac <= 0.0:
        return []
    frac = min(max(keep_fp16_frac, 0.0), 1.0)
    k = max(1, int(round(len(profiles) * frac)))
    ordered = sorted(profiles, key=lambda p: p.composite_sensitivity, reverse=True)
    return [p.name for p in ordered[:k]]
