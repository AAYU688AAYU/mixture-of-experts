# Transformer-MoE Routing Ablations on WikiText-103

This extension of [`davidmrau/mixture-of-experts`](https://github.com/davidmrau/mixture-of-experts) benchmarks three MoE routing paradigms side by side on a decoder-only Transformer-MoE (`d_model=256`, `6` layers, `4` heads, RoPE, RMSNorm, SiLU, `seq_len=256`, GPT-2 BPE tokenizer) trained on WikiText-103 (`4.92M` tokens/run, `600` steps, `seed=42`).

## Final Results (All 7/7 Runs Complete — Full WikiText-103 Test Split)

> *"In our initial WikiText-103 runs at 64-expert capacity (115.31M total / ~17.8M active parameters), adding an always-active shared expert with fine-grained routing and auxiliary-loss-free balancing reduced test perplexity by **56.88 points** (`261.36 → 204.48`, −21.8%) compared to Shazeer's Noisy Top-2 gating — beating even the dense baseline by **36.86 points** (`241.34 → 204.48`) — while maintaining `2.01×` max/mean load and `0.0%` dead experts."*

| Variant | Total Params | Active Params | Val PPL | **Test PPL** | Δ vs. Dense | Δ vs. `shazeer_n64` | Max/Mean Load | CV² Load | Norm. Entropy | Dead Experts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_matched` | 17.60M | 17.60M | 241.87 | **241.34** | baseline | −20.02 | — | — | — | — |
| `shazeer_n8` | 27.06M | 17.62M | 232.12 | **231.35** | **−9.99 (−4.14%)** | −30.01 | 1.01× | 0.0002 | 1.000 | 0.0% |
| `shazeer_n32` | 64.88M | 17.70M | 246.84 | **246.61** | +5.27 (+2.18%) | −14.75 | 1.02× | 0.0002 | 1.000 | 0.0% |
| `shazeer_n64` | 115.31M | 17.80M | 260.93 | **261.36** | +20.02 (+8.29%) | baseline | 1.05× | 0.0011 | 1.000 | 0.0% |
| `shazeer_n128` | 216.17M | 17.99M | 283.96 | **285.06** | +43.72 (+18.12%) | +23.70 | 1.05× | 0.0013 | 1.000 | 0.0% |
| `shazeer_n64_noloss` | 115.31M | 17.80M | 245.71 | **246.41** | +5.07 (+2.10%) | −14.95 | **18.16×** | **10.2300** | **0.554** | 0.0% |
| **`deepseek_n64eq`** | **115.31M** | **17.79M** | **204.99** | **204.48** | **−36.86 (−15.27%)** | **−56.88 (−21.76%)** | **2.01×** | **0.0349** | **0.997** | **0.0%** |

## Key Findings

1. **Excessive-Sparsity Inflection Point (Table 8 Analog):** At fixed active compute (`17.6M–18.0M`), `shazeer_n8` beats `dense_matched` by `9.99` PPL, then `N = 32 → 64 → 128` degrades monotonically (`231.35 → 246.61 → 261.36 → 285.06`) despite `0.0%` dead experts and `≤1.05×` load balance, driven by per-expert data starvation (`4.69 → 0.29` tokens/param) and a `4.4×` surge in peak auxiliary loss (`0.00141 → 0.00627`).
2. **Auxiliary-Loss Interference Confirmed (`shazeer_n64_noloss`):** Removing `CV²` penalties causes `18.16×` load collapse (matching Shazeer Table 6's `17.80×`), yet *reduces* test PPL by `14.95` points (`261.36 → 246.41`), proving that forcing uniform load across starved experts actively hurts LM quality.
3. **Modern Fix (`deepseek_n64eq`):** Exact parameter match to `shazeer_n64` (`115.31M` total, `17.79M` active; 1 shared `h=256` + 127 fine-grained routed `h=256, k=3`, zero aux loss, dynamic bias balancing). Cuts test PPL to **`204.48`** (`−56.88` vs. `shazeer_n64`, `−41.93` vs. `shazeer_n64_noloss`) with `9×` tighter load balance than no-loss (`2.01×` vs. `18.16×`).
4. **Upstream Bug Fixed & `33.6×` Kernel Speedup:** Fixed the pre-/post-softmax threshold mismatch in [`../moe.py`](../moe.py) inside [`moe_layers.py`](moe_layers.py) and added a zero-token-drop padded `torch.bmm` kernel (`322.2 ms → 9.6 ms` at `N=128` on Apple M5 MPS; max forward diff `6.29e-9` at `N=16`).

## Files & Reproduction

- [`moe_layers.py`](moe_layers.py), [`aa_alf_moe.py`](aa_alf_moe.py) (proposed anisotropy-adaptive loss-free balancer), [`model.py`](model.py), [`train.py`](train.py) (auto-checkpointing every 150 steps), [`run_suite.py`](run_suite.py), [`plot_results.py`](plot_results.py)
- [`prepare_data.py`](prepare_data.py) (WikiText-103), [`prepare_second_dataset.py`](prepare_second_dataset.py) (FineWeb-Edu / OpenWebText), [`aggregate_multiseed.py`](aggregate_multiseed.py) (`mean ± std` + paired *t*-tests)
- [`colab_kaggle_repro.ipynb`](colab_kaggle_repro.ipynb) & [`tnnls_colab_runner.ipynb`](tnnls_colab_runner.ipynb) (multi-seed × dual-dataset GPU runner)
- [`paper/main.pdf`](paper/main.pdf), [`paper/main.tex`](paper/main.tex), [`paper/references.bib`](paper/references.bib), [`paper/overleaf_project.zip`](paper/overleaf_project.zip)
