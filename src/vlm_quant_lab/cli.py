"""Command-line interface for vlm-quant-lab."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from .benchmark import run_benchmark
from .datasets import build_synthetic_vqa_dataset, load_public_vqa_samples
from .models import HFViLTWrapper, SyntheticVLMWrapper, train_synthetic_vlm
from .plots import generate_all_plots
from .sensitivity import profile_linear_sensitivity, select_protected_layers


def _load_backend(backend: str, n_samples: int, n_cal: int, seed: int, dataset_name: str | None):
    if backend == "hf-vilt":
        samples, ds_label = load_public_vqa_samples(
            n_samples=n_samples + n_cal,
            seed=seed,
            dataset_name=dataset_name,
        )
        cal_samples = samples[:n_cal]
        eval_samples = samples[n_cal : n_cal + n_samples]
        wrapper = HFViLTWrapper()
        return wrapper, cal_samples, eval_samples, ds_label
    train_s, eval_all = build_synthetic_vqa_dataset(
        n_train=600,
        n_eval=n_samples + n_cal,
        seed=seed,
    )
    cal_samples = eval_all[:n_cal]
    eval_samples = eval_all[n_cal : n_cal + n_samples]
    model = train_synthetic_vlm(train_s, seed=seed)
    wrapper = SyntheticVLMWrapper(model)
    return wrapper, cal_samples, eval_samples, "synthetic-shapes-vqa"


def _print_summary(report: dict) -> None:
    print(f"\n=== vlm-quant-lab Benchmark: {report['model']} | {report['dataset']} ===")
    prot = report["protected_layers"]
    print(f"Protected FP16 layers ({len(prot)}): {prot[:6]}...")
    header = (
        f"{'method':<29} {'acc':>7} {'yes/no':>7} {'num':>7} {'other':>7} "
        f"{'ece':>6} {'MB':>7} {'ratio':>6} {'p50ms':>6} {'gate':>5}"
    )
    print(header)
    print("-" * len(header))
    for name, m in report["methods"].items():
        s = m["slice_accuracy"]
        gate = "PASS" if m.get("verdict", {}).get("all_pass") else "FAIL"
        print(
            f"{name:<29} {m['overall_accuracy']*100:>6.2f}% {s['yes/no']*100:>6.2f}% "
            f"{s['number']*100:>6.2f}% {s['other']*100:>6.2f}% {m['ece']:>6.3f} "
            f"{m['effective_size_mb']:>7.2f} {m['compression_ratio']:>5.2f}x "
            f"{m['latency_p50_ms']:>6.1f} {gate:>5}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vlm-quant-bench",
        description="Post-training quantization benchmark for multimodal VQA models.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run full quantization benchmark and generate plots.")
    run_p.add_argument("--backend", choices=("hf-vilt", "synthetic"), default="synthetic")
    run_p.add_argument("--n-samples", type=int, default=180)
    run_p.add_argument("--n-cal", type=int, default=32)
    run_p.add_argument("--keep-fp16-frac", type=float, default=0.15)
    run_p.add_argument("--batch-size", type=int, default=8)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--dataset", default=None)
    run_p.add_argument("--out", default="results/benchmark.json")
    run_p.add_argument("--plots-dir", default="docs/assets")

    prof_p = sub.add_parser("profile", help="Profile per-layer quantization sensitivity.")
    prof_p.add_argument("--backend", choices=("hf-vilt", "synthetic"), default="synthetic")
    prof_p.add_argument("--n-cal", type=int, default=32)
    prof_p.add_argument("--keep-fp16-frac", type=float, default=0.15)
    prof_p.add_argument("--seed", type=int, default=42)
    prof_p.add_argument("--top-k", type=int, default=12)

    args = parser.parse_args(argv)
    if args.cmd == "run":
        wrapper, cal_s, eval_s, label = _load_backend(
            args.backend, args.n_samples, args.n_cal, args.seed, args.dataset
        )
        report = run_benchmark(
            wrapper=wrapper,
            cal_samples=cal_s,
            eval_samples=eval_s,
            dataset_label=label,
            keep_fp16_frac=args.keep_fp16_frac,
            batch_size=args.batch_size,
            out_path=args.out,
        )
        plots = generate_all_plots(report, args.plots_dir)
        _print_summary(report)
        print(f"\nSaved JSON: {args.out}")
        print("Saved plots:", ", ".join(str(p) for p in plots))
        return 0

    wrapper, cal_s, _, _ = _load_backend(args.backend, 16, args.n_cal, args.seed, None)
    profiles = profile_linear_sensitivity(wrapper, wrapper.model, cal_s)
    protected = select_protected_layers(profiles, keep_fp16_frac=args.keep_fp16_frac)
    print(
        json.dumps(
            {
                "protected_layers": protected,
                "top_profiles": [p.to_dict() for p in profiles[: args.top_k]],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
