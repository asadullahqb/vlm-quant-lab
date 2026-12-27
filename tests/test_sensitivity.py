"""Unit tests for forward-hook activation kurtosis and SQNR sensitivity profiling."""

from __future__ import annotations

import torch

from vlm_quant_lab.datasets import build_synthetic_vqa_dataset
from vlm_quant_lab.models import CrossModalVLM, SyntheticVLMWrapper
from vlm_quant_lab.sensitivity import profile_linear_sensitivity, select_protected_layers


def test_sensitivity_profiler_ranks_all_linear_layers() -> None:
    _, eval_s = build_synthetic_vqa_dataset(n_train=0, n_eval=24, seed=7)
    model = CrossModalVLM(dim=64, depth=2).eval()
    wrapper = SyntheticVLMWrapper(model)
    profiles = profile_linear_sensitivity(wrapper, model, eval_s, batch_size=8)

    assert len(profiles) >= 8
    scores = [p.composite_sensitivity for p in profiles]
    assert scores == sorted(scores, reverse=True)
    assert all(p.sqnr_perchannel_db >= p.sqnr_pertensor_db - 1e-2 for p in profiles)


def test_outlier_layer_detected_as_more_sensitive() -> None:
    _, eval_s = build_synthetic_vqa_dataset(n_train=0, n_eval=24, seed=11)
    torch.manual_seed(0)
    model = CrossModalVLM(dim=64, depth=2).eval()
    with torch.no_grad():
        # Inject an extreme outlier row into the classifier head.
        model.classifier.weight[0, :] *= 40.0
    wrapper = SyntheticVLMWrapper(model)
    profiles = profile_linear_sensitivity(wrapper, model, eval_s, batch_size=8)
    protected = select_protected_layers(profiles, keep_fp16_frac=0.25)
    assert "classifier" in protected
