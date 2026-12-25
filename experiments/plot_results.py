"""Generate publication-quality plots and markdown summary table from JSON results."""

import glob
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_results(results_dir):
    data = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(path) as f:
            r = json.load(f)
        data[r["name"]] = r
    return data


def main():
    base_dir = os.path.dirname(__file__)
    results_dir = os.path.join(base_dir, "results")
    fig_dir = os.path.join(base_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    results = load_results(results_dir)
    if not results:
        print("No JSON results found!")
        return

    # Global clean styling
    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # 1. Sparsity Scaling Plot (Table 8 analog): Test PPL vs Expert Count N
    sparsity_keys = [
        (8, "shazeer_n8"),
        (32, "shazeer_n32"),
        (64, "shazeer_n64"),
        (128, "shazeer_n128"),
    ]
    ns, ppls, labels = [], [], []
    for n, k in sparsity_keys:
        if k in results:
            ns.append(n)
            ppls.append(results[k]["test_ppl"])
            labels.append(f"N={n}\n({results[k]['params']['total_params']/1e6:.0f}M)")

    if ns:
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        ax.plot(range(len(ns)), ppls, marker="o", linewidth=2.5, markersize=8, color="#2563eb", label="Shazeer (2017) Noisy Top-2 + CV²")
        if "dense_matched" in results:
            ax.axhline(results["dense_matched"]["test_ppl"], linestyle="--", color="#64748b", linewidth=1.8, label=f"Compute-Matched Dense ({results['dense_matched']['test_ppl']:.2f})")
        if "deepseek_n64eq" in results and 64 in ns:
            idx64 = ns.index(64)
            ds_ppl = results["deepseek_n64eq"]["test_ppl"]
            ax.scatter([idx64], [ds_ppl], marker="*", s=260, color="#059669", zorder=5, label=f"DeepSeek-MoE/V3 N=64-eq ({ds_ppl:.2f})")
        for i, p in enumerate(ppls):
            ax.annotate(f"{p:.2f}", (i, p), textcoords="offset points", xytext=(0, 10), ha="center", fontweight="bold", color="#1e3a8a")
        ax.set_xticks(range(len(ns)))
        ax.set_xticklabels(labels)
        ax.set_ylabel("WikiText-103 Test Perplexity (↓ better)")
        ax.set_xlabel("Number of Experts (Fixed Active Parameters)")
        ax.set_title("Sparsity Scaling & Perplexity Inflection Point (Table 8 Analog)")
        ax.legend(frameon=True)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "sparsity_scaling.png"), dpi=160)
        plt.close(fig)

    # 2. Validation Perplexity Curves + Load Balance Comparison at N=64-eq
    compare_runs = [
        ("dense_matched", "Dense Baseline", "#64748b", "--"),
        ("shazeer_n64_noloss", "Noisy Top-2 (No Aux Loss)", "#dc2626", ":"),
        ("shazeer_n64", "Shazeer-2017 Top-2 (CV² Aux)", "#2563eb", "-"),
        ("deepseek_n64eq", "DeepSeek-MoE/V3 (Shared + Bias)", "#059669", "-"),
    ]
    present = [c for c in compare_runs if c[0] in results]
    if present:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
        for key, label, color, ls in present:
            h = results[key]["history"]
            axes[0].plot(h["val_steps"], h["val_ppl"], label=label, color=color, linestyle=ls, linewidth=2.2, marker="o", markersize=4)
        axes[0].set_xlabel("Training Step")
        axes[0].set_ylabel("Validation Perplexity (↓ better)")
        axes[0].set_title("Convergence Curve (Fixed Active & Total Capacity)")
        axes[0].legend(fontsize=9)

        # Bar chart of max/mean load ratio (only MoE runs)
        moe_present = [c for c in present if results[c[0]]["routing_summary"]]
        names_bar = [c[1].replace(" (", "\n(") for c in moe_present]
        ratios = [results[c[0]]["routing_summary"]["max_mean_load_ratio"] for c in moe_present]
        colors_bar = [c[2] for c in moe_present]
        bars = axes[1].bar(range(len(names_bar)), ratios, color=colors_bar, alpha=0.88, width=0.6)
        axes[1].axhline(1.0, linestyle="--", color="#334155", linewidth=1.2, label="Ideal Balance (1.0)")
        axes[1].set_xticks(range(len(names_bar)))
        axes[1].set_xticklabels(names_bar, fontsize=8.5)
        axes[1].set_ylabel("Max / Mean Expert Load Ratio (↓ balanced)")
        axes[1].set_title("Expert Load Balance (Lower = More Uniform)")
        for b, val in zip(bars, ratios):
            axes[1].text(b.get_x() + b.get_width() / 2, val + 0.04, f"{val:.2f}x", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
        axes[1].legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "routing_comparison.png"), dpi=160)
        plt.close(fig)

    # 3. Expert Load Distribution Histogram (Layer 0)
    hist_runs = [
        ("shazeer_n64_noloss", "Noisy Top-2 (No Aux Loss) — Collapse", "#dc2626"),
        ("shazeer_n64", "Shazeer-2017 (CV² Aux Loss, N=64)", "#2563eb"),
        ("deepseek_n64eq", "DeepSeek-MoE/V3 (Aux-Loss-Free Bias, N_r=126)", "#059669"),
    ]
    hist_present = [h for h in hist_runs if h[0] in results and results[h[0]]["routing_summary"].get("layer0_load_dist")]
    if hist_present:
        fig, axes = plt.subplots(1, len(hist_present), figsize=(4.5 * len(hist_present), 3.8), sharey=False)
        if len(hist_present) == 1:
            axes = [axes]
        for ax, (key, title, color) in zip(axes, hist_present):
            dist = np.array(results[key]["routing_summary"]["layer0_load_dist"]) * 100.0
            uniform = 100.0 / len(dist)
            ax.bar(range(len(dist)), dist, color=color, width=1.0, alpha=0.85)
            ax.axhline(uniform, linestyle="--", color="black", linewidth=1.2, label=f"Uniform ({uniform:.2f}%)")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Expert ID (Layer 0)")
            ax.set_ylabel("Token Share (%)")
            ax.legend(fontsize=8.5)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "expert_load_hist.png"), dpi=160)
        plt.close(fig)

    # Print markdown table
    print("\n### Results Table\n")
    print("| Variant | Total Params | Active Params | Val PPL | Test PPL | Max/Mean Load | CV² Load | Norm Entropy | Dead Experts | Time (s) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    order = [
        "dense_matched",
        "shazeer_n8",
        "shazeer_n32",
        "shazeer_n64",
        "shazeer_n128",
        "shazeer_n64_noloss",
        "deepseek_n64eq",
    ]
    all_keys = [k for k in order if k in results] + [k for k in results if k not in order]
    for k in all_keys:
        r = results[k]
        rs = r["routing_summary"]
        mm = f"{rs['max_mean_load_ratio']:.2f}x" if rs else "—"
        cvl = f"{rs['cv_load']:.4f}" if rs else "—"
        ent = f"{rs['norm_entropy']:.3f}" if rs else "—"
        dead = f"{rs['dead_expert_frac']*100:.1f}%" if rs else "—"
        print(
            f"| `{k}` | {r['params']['total_params']/1e6:.1f}M | {r['params']['active_params']/1e6:.1f}M | "
            f"{r['final_val_ppl']:.2f} | **{r['test_ppl']:.2f}** | {mm} | {cvl} | {ent} | {dead} | {r['total_time_sec']:.0f} |"
        )


if __name__ == "__main__":
    main()

