"""End-to-end quantization benchmark, calibration metrics, and regression gates."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from .datasets import VQASample, vqa_soft_accuracy
from .quantizers import SUPPORTED_METHODS, apply_quantization, estimate_model_size_mb
from .sensitivity import profile_linear_sensitivity, select_protected_layers


def compute_ece(
    confidences: Sequence[float],
    accuracies: Sequence[float],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    confs = np.asarray(confidences, dtype=np.float64)
    accs = np.asarray(accuracies, dtype=np.float64)
    if confs.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        if np.any(mask):
            ece += (float(mask.sum()) / confs.size) * abs(
                float(accs[mask].mean()) - float(confs[mask].mean())
            )
    return float(ece)


def evaluate_model(
    wrapper: object,
    model: object,
    samples: Sequence[VQASample],
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Evaluate accuracy, per-slice scores, ECE, and latency percentiles."""
    latencies_ms: List[float] = []
    confs: List[float] = []
    accs: List[float] = []
    by_cat: Dict[str, List[float]] = {"yes/no": [], "number": [], "other": []}

    # One tiny warm-up pass reduces cold-start skew in latency timing.
    if samples:
        wrapper.predict_batch(model, samples[: min(2, len(samples))])

    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        t0 = time.perf_counter()
        pred = wrapper.predict_batch(model, batch)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_sample_ms = elapsed_ms / max(len(batch), 1)
        for sample, ans, conf in zip(batch, pred.answers, pred.confidences):
            score = vqa_soft_accuracy(ans, sample.answers)
            accs.append(score)
            confs.append(conf)
            latencies_ms.append(per_sample_ms)
            by_cat.setdefault(sample.category, []).append(score)

    slice_acc = {
        cat: round(float(np.mean(vals)), 4) if vals else 0.0
        for cat, vals in by_cat.items()
    }
    return {
        "overall_accuracy": round(float(np.mean(accs)) if accs else 0.0, 4),
        "slice_accuracy": slice_acc,
        "ece": round(compute_ece(confs, accs), 4),
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0, 2),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0, 2),
        "n_eval": len(samples),
    }


def check_release_gates(
    method_metrics: Dict[str, Any],
    fp32_metrics: Dict[str, Any],
    max_overall_drop: float = 0.015,
    max_worst_slice_drop: float = 0.03,
    min_compression_ratio: float = 2.8,
) -> Dict[str, Any]:
    """Evaluate deployment regression gates relative to the FP32 baseline."""
    overall_drop = fp32_metrics["overall_accuracy"] - method_metrics["overall_accuracy"]
    slice_drops = {
        cat: round(fp32_metrics["slice_accuracy"][cat] - method_metrics["slice_accuracy"][cat], 4)
        for cat in ("yes/no", "number", "other")
    }
    worst_slice_drop = max(slice_drops.values()) if slice_drops else 0.0
    comp = method_metrics["compression_ratio"]
    gates = {
        "overall_drop": {
            "value": round(overall_drop, 4),
            "limit": f"<= {max_overall_drop:.3f}",
            "pass": overall_drop <= max_overall_drop,
        },
        "worst_slice_drop": {
            "value": round(worst_slice_drop, 4),
            "limit": f"<= {max_worst_slice_drop:.3f}",
            "pass": worst_slice_drop <= max_worst_slice_drop,
        },
        "compression_ratio": {
            "value": round(comp, 2),
            "limit": f">= {min_compression_ratio:.1f}x",
            "pass": comp >= min_compression_ratio,
        },
    }
    return {
        "overall_drop": round(overall_drop, 4),
        "slice_drops": slice_drops,
        "worst_slice_drop": round(worst_slice_drop, 4),
        "gates": gates,
        "all_pass": all(g["pass"] for g in gates.values()),
    }


def run_benchmark(
    wrapper: object,
    cal_samples: Sequence[VQASample],
    eval_samples: Sequence[VQASample],
    dataset_label: str,
    methods: Sequence[str] = SUPPORTED_METHODS,
    keep_fp16_frac: float = 0.15,
    batch_size: int = 8,
    out_path: str | Path | None = None,
) -> Dict[str, Any]:
    """Profile layer sensitivity and benchmark all requested quantization recipes."""
    base_model = wrapper.model
    profiles = profile_linear_sensitivity(wrapper, base_model, cal_samples, batch_size=batch_size)
    protected = select_protected_layers(profiles, keep_fp16_frac=keep_fp16_frac)

    results: Dict[str, Dict[str, Any]] = {}
    for method in methods:
        q_model, p_map = apply_quantization(
            base_model,
            method=method,
            protected_layers=protected
            if method in {"mixed_precision_sensitivity", "int4_mixed_sensitivity"}
            else None,
        )
        size_mb, fp32_mb = estimate_model_size_mb(q_model, p_map)
        metrics = evaluate_model(wrapper, q_model, eval_samples, batch_size=batch_size)
        metrics["effective_size_mb"] = round(size_mb, 2)
        metrics["fp32_size_mb"] = round(fp32_mb, 2)
        metrics["compression_ratio"] = round(fp32_mb / max(size_mb, 1e-6), 2)
        metrics["n_fp16_layers"] = sum(1 for v in p_map.values() if v == "fp16")
        metrics["n_int8_layers"] = sum(1 for v in p_map.values() if v.startswith("int8"))
        metrics["n_int4_layers"] = sum(1 for v in p_map.values() if v.startswith("int4"))
        results[method] = metrics

    fp32_ref = results.get("fp32")
    if fp32_ref is not None:
        for method, m in results.items():
            m["verdict"] = check_release_gates(m, fp32_ref)

    report = {
        "model": getattr(wrapper, "model_name", "unknown"),
        "dataset": dataset_label,
        "n_calibration": len(cal_samples),
        "n_eval": len(eval_samples),
        "keep_fp16_frac": keep_fp16_frac,
        "protected_layers": protected,
        "layer_profiles": [p.to_dict() for p in profiles],
        "methods": results,
    }

    if out_path is not None:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report
