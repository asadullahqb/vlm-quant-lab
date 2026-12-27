# vlm-quant-lab

**Clean-room post-training quantization, activation-sensitivity profiling, and slice-aware release gating for multimodal Vision-Language (VQA) models.**

![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

`vlm-quant-lab` benchmarks **7 precision regimes** (`FP32`, `FP16`, `INT8`, and `INT4` — including **sensitivity-guided mixed precision**) on real pretrained **[`dandelin/vilt-b32-finetuned-vqa`](https://huggingface.co/dandelin/vilt-b32-finetuned-vqa)** evaluated on real human-annotated **VQAv2** examples (`merve/vqav2-small`), alongside a deterministic offline synthetic benchmark for fast CI.

---

## Key Findings (Real Pretrained ViLT on VQAv2)

- **At INT8, per-channel scaling removes subtle counting drift:** All three INT8 variants preserve overall accuracy (`69.44%` vs. `68.89%` FP32) at **`2.80×–3.27×`** compression, while per-channel quantization improves **Counting (`number`)** from `60.34%` (naive per-tensor) to **`63.79%`** (`+1.72 pp` over FP32).
- **Naive 4-bit quantization catastrophically collapses:** **`INT4 Per-Tensor`** drops overall VQA accuracy from **`68.89% → 12.22%`** (`0.00%` on `Other`, `6.90%` on `Counting`).
- **Four encoder output projections dominate outlier kurtosis:** Forward-hook profiling reveals `vilt.encoder.layer.{6,7,8,9}.output.dense` have **excess activation kurtosis ≥ 500** and the lowest per-tensor weight SQNR (`15–21 dB`).
- **Mixed INT4/FP16 recovers `+52.22 pp` — and slice-level gates catch the remaining gap:** Protecting just the top **15% (11 layers)** in FP16 with per-channel INT4 on the remaining 85% restores **`Yes/No` to exact FP32 (`92.86%`)** and **`Other` above FP32 (`56.06%`)** at **`3.50×` compression (`128.11 MB`)**. However, **`Counting`** still drops `-15.52 pp` (`62.07% → 46.55%`), so the automated slice regression gate **correctly blocks INT4/FP16 from shipping** while passing **INT8 Per-Channel (`3.27×`, `137.18 MB`)**.

---

## Measured Benchmark Results

Evaluated on **`merve/vqav2-small:validation`** (`32` calibration samples + `180` stratified held-out eval samples across `Yes/No`, `Counting`, and `Other`), CPU batch size `8`:

| Method | Overall Acc | Yes / No | Counting | Other | ECE | Est. Size (MB) | Ratio | P50 (ms/ex) | Release Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `fp32` (baseline) | 68.89% | 92.86% | 62.07% | 54.55% | 0.076 | 448.56 | 1.00× | 44.0 | — *(ref)* |
| `fp16` | 68.89% | 92.86% | 62.07% | 54.55% | 0.076 | 224.28 | 2.00× | 43.8 | FAIL *(size)* |
| `int8_pertensor_naive` | 69.44% | 94.64% | 60.34% | 56.06% | 0.074 | 137.01 | 3.27× | 43.8 | PASS |
| **`int8_perchannel_weight`** | **69.44%** | **92.86%** | **63.79%** | **54.55%** | **0.072** | **137.18** | **3.27×** | **44.2** | **PASS** |
| `mixed_precision_sensitivity` (INT8/FP16) | 69.44% | 92.86% | 63.79% | 54.55% | 0.078 | 160.22 | 2.80× | 44.5 | PASS |
| `int4_pertensor_naive` | 12.22% | 32.14% | 6.90% | 0.00% | 0.045 | 93.38 | 4.80× | 43.8 | FAIL *(acc)* |
| `int4_mixed_sensitivity` (INT4/FP16) | 64.44% | 92.86% | 46.55% | 56.06% | 0.074 | 128.11 | 3.50× | 44.5 | FAIL *(slice)* |

> *Release gates:* `overall_drop <= 1.5 pp`, `worst_slice_drop <= 3.0 pp`, `compression_ratio >= 2.8×`. Raw numbers are stored in [`results/vilt_vqa_benchmark.json`](results/vilt_vqa_benchmark.json).  
> *Note on latency:* Fake-quantized evaluation runs in FP32 kernels on CPU to isolate pure numerical degradation without backend-specific packing variance; footprint accounting includes exact FP16 per-tensor / per-channel scale overhead.

---

## Visual Diagnostics

### Accuracy vs. Effective Model Footprint
![Quantization Accuracy-Size Tradeoff](docs/assets/pareto_frontier.png)

### Per-Layer Weight SQNR & Activation Outlier Kurtosis
![Top-18 Most Sensitive Linear Layers](docs/assets/layer_sensitivity.png)

### Reasoning Slice Breakdown (`Overall`, `Yes/No`, `Counting`, `Other`)
![Accuracy Breakdown by Reasoning Slice](docs/assets/slice_breakdown.png)

---

## Architecture

```mermaid
flowchart LR
    A["Public VQAv2 Stream<br/>(or Offline Synthetic)"] --> B["Stratified Splits<br/>(Cal + Eval by Slice)"]
    B --> C["Forward-Hook Profiler<br/>(SQNR + Act Kurtosis + Outliers)"]
    C --> D["Top-15% Sensitive Layers<br/>(Protected in FP16)"]
    B --> E["7 Quantization Recipes<br/>(FP32/FP16/INT8/INT4/Mixed)"]
    D --> E
    E --> F["Slice-Aware Evaluator<br/>(Soft VQA Acc, ECE, Size, Latency)"]
    F --> G["Regression Gates + JSON<br/>+ Publication Plots"]
```

---

## Quickstart

```bash
git clone https://github.com/asadullahqb/vlm-quant-lab.git
cd vlm-quant-lab

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[hf,dev]"

# Run the real pretrained ViLT benchmark on streamed VQAv2 validation samples
vlm-quant-bench run --backend hf-vilt --n-samples 180 --n-cal 32 --batch-size 8 \
  --out results/vilt_vqa_benchmark.json --plots-dir docs/assets

# Profile only the most sensitive layers (prints JSON ranking)
vlm-quant-bench profile --backend hf-vilt --top-k 12

# Run the fast offline synthetic benchmark (no downloads required)
vlm-quant-bench run --backend synthetic --n-samples 120 --n-cal 24
```

### Testing & Lint

```bash
ruff check src tests
pytest -v
```

---

## Project Structure

```text
vlm-quant-lab/
├── .github/workflows/ci.yml      # Ruff lint, pytest, and offline CLI smoke test
├── docs/assets/                  # Generated Pareto, sensitivity, and slice charts
├── results/                      # Reproducible JSON benchmark outputs
├── src/vlm_quant_lab/
│   ├── datasets.py               # HF VQAv2 streaming + stratified synthetic generator
│   ├── models.py                 # HFViLTWrapper + offline CrossModalVLM
│   ├── quantizers.py             # FP16, INT8/INT4 per-tensor & per-channel, mixed precision
│   ├── sensitivity.py            # Forward-hook SQNR + activation kurtosis profiler
│   ├── benchmark.py              # Soft VQA acc, ECE, footprint accounting, release gates
│   ├── plots.py                  # Matplotlib publication-grade plots
│   └── cli.py                    # `vlm-quant-bench` CLI
└── tests/                        # Unit and end-to-end integration tests
```

## License

[MIT](LICENSE)
