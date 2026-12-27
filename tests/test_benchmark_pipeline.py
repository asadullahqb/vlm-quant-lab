"""Integration tests for datasets, calibration metrics, benchmark, and plots."""

from __future__ import annotations

from pathlib import Path

from vlm_quant_lab.benchmark import check_release_gates, compute_ece, run_benchmark
from vlm_quant_lab.datasets import (
    build_synthetic_vqa_dataset,
    infer_category,
    normalize_answer,
    vqa_soft_accuracy,
)
from vlm_quant_lab.models import SyntheticVLMWrapper, train_synthetic_vlm
from vlm_quant_lab.plots import generate_all_plots


def test_vqa_normalization_and_soft_accuracy() -> None:
    assert normalize_answer("Two!") == "2"
    assert infer_category(["yes", "yes", "no"], "is it red?") == "yes/no"
    assert infer_category(["three", "3", "3"], "how many cats?") == "number"
    assert vqa_soft_accuracy("2", ["two", "2", "2", "1"]) == 1.0
    assert abs(vqa_soft_accuracy("blue", ["blue", "red", "red"]) - 1.0 / 3.0) < 1e-6


def test_ece_zero_for_perfect_calibration() -> None:
    assert compute_ece([1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0]) < 1e-6
    assert compute_ece([0.9, 0.9, 0.9, 0.9], [0.0, 0.0, 0.0, 0.0]) > 0.8


def test_offline_benchmark_and_plots_end_to_end(tmp_path: Path) -> None:
    train_s, eval_all = build_synthetic_vqa_dataset(n_train=120, n_eval=60, seed=42)
    model = train_synthetic_vlm(train_s, epochs=2, batch_size=32, seed=42)
    wrapper = SyntheticVLMWrapper(model)
    out_json = tmp_path / "bench.json"
    report = run_benchmark(
        wrapper=wrapper,
        cal_samples=eval_all[:16],
        eval_samples=eval_all[16:],
        dataset_label="synthetic-test",
        batch_size=16,
        out_path=out_json,
    )
    assert out_json.is_file()
    assert "mixed_precision_sensitivity" in report["methods"]
    verdict = check_release_gates(
        report["methods"]["mixed_precision_sensitivity"],
        report["methods"]["fp32"],
    )
    assert "gates" in verdict
    paths = generate_all_plots(report, tmp_path / "plots")
    assert all(p.is_file() and p.stat().st_size > 1000 for p in paths)
