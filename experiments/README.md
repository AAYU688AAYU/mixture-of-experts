# Transformer-MoE Routing Ablations on WikiText-103

This extension of [`davidmrau/mixture-of-experts`](https://github.com/davidmrau/mixture-of-experts) benchmarks three MoE routing paradigms side by side on a decoder-only Transformer-MoE (`d_model=256`, `6` layers, `4` heads, RoPE, RMSNorm, `seq_len=256`, GPT-2 BPE tokenizer) trained on WikiText-103:

1. **Baseline — Shazeer / Mirhoseini et al. (2017)** (`shazeer_n8`, `shazeer_n32`, `shazeer_n64`, `shazeer_n128`): Noisy Top-2 gating with `CV²` importance and load losses (`w_importance = w_load = 0.1`), plus a no-loss collapse ablation (`shazeer_n64_noloss`).
2. **Excessive Sparsity Test (Table 8 Analog)**: Scales expert count `N = 8 → 32 → 64 → 128` while holding active parameters fixed (`~17.6M–18.0M` active).
3. **Modern Fix — DeepSeek-MoE / DeepSeek-V3 Style** (`deepseek_n64eq`): `1` always-active shared expert (`d_shared = 256`) + `127` fine-grained routed experts (`d_routed = 256`, `k_routed = 3`), sigmoid affinity gating, and **auxiliary-loss-free** dynamic bias load balancing (`aux_loss = 0.0`). Exact total (`115.3M`) and active (`17.8M`) FFN capacity match to `shazeer_n64`.

## Notable Bug Fixed from Upstream `moe.py`

In upstream [`../moe.py`](../moe.py), `noisy_top_k_gating` applies `self.softmax(logits)` **before** `topk`, and then passes post-softmax probabilities `top_logits` into `_prob_in_top_k` alongside pre-softmax `clean_logits` and `noisy_logits`. Our [`moe_layers.py`](moe_layers.py) implements Equations (3)–(11) of Shazeer et al. (2017) faithfully with `KeepTopK` *before* `Softmax` and pre-softmax thresholds inside `_prob_in_top_k`.

## Results (WikiText-103, 4.92M tokens/run — Partial, In Progress)

Evaluated on the full WikiText-103 validation and test splits:

| Variant | Total Params | Active Params | Val PPL | Test PPL | Max/Mean Load | CV² Load | Norm Entropy | Dead Experts | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_matched` | 17.6M | 17.6M | 241.87 | **241.34** | — | — | — | — | 234 |
| `shazeer_n8` | 27.1M | 17.6M | 232.12 | **231.35** | 1.01x | 0.0002 | 1.000 | 0.0% | 319 |
| `shazeer_n32` | 64.9M | 17.7M | 246.84 | **246.61** | 1.02x | 0.0002 | 1.000 | 0.0% | 371 |
| `shazeer_n64` | 115.3M | 17.8M | *pending* | *pending* | — | — | — | — | — |
| `shazeer_n128` | 216.2M | 18.0M | *pending* | *pending* | — | — | — | — | — |
| `shazeer_n64_noloss` | 115.3M | 17.8M | *pending* | *pending* | — | — | — | — | — |
| `deepseek_n64eq` | 115.3M | 17.8M | *pending* | *pending* | — | — | — | — | — |

Even with just `N=8` vs `N=32` at `4.92M` tokens, the sparsity inflection is clear: `shazeer_n8` beats the compute-matched dense baseline by **9.99 PPL** (`241.34 → 231.35`), while `shazeer_n32` degrades by **+15.26 PPL** (`231.35 → 246.61`) with fixed active parameters.

## Reproducing Locally or on Colab/Kaggle

```bash
pip install torch numpy matplotlib tiktoken datasets tqdm
cd experiments
python prepare_data.py
python run_suite.py --skip-existing
```

Or open [`colab_kaggle_repro.ipynb`](colab_kaggle_repro.ipynb) on a free Google Colab / Kaggle GPU to run the full 7-model suite and regenerate plots (`figures/sparsity_scaling.png`, `figures/routing_comparison.png`, `figures/expert_load_hist.png`).

## Files

- [`moe_layers.py`](moe_layers.py) — `DenseFFN`, `ShazeerNoisyTopKMoE`, `DeepSeekMoE`, and vectorized padded-`bmm` `BatchedExperts` (33× faster on Apple MPS than per-expert looping, zero token dropping).
- [`model.py`](model.py) — Decoder-only Transformer-MoE (`RMSNorm`, RoPE, causal SDPA, weight tying, uniform GPT-2 residual scaling).
- [`prepare_data.py`](prepare_data.py) — Downloads and tokenizes WikiText-103 into `uint16` memmap binaries.
- [`train.py`](train.py) — Single-run trainer with cosine LR, AMP (`bf16`/`fp16`), periodic val eval, full test eval, and routing telemetry JSON output.
- [`run_suite.py`](run_suite.py) — Runs all 7 configurations with `--skip-existing` resumability and calls `plot_results.py`.
- [`plot_results.py`](plot_results.py) — Builds summary markdown table and plots.
- [`colab_kaggle_repro.ipynb`](colab_kaggle_repro.ipynb) — One-click Colab/Kaggle reproduction notebook.
