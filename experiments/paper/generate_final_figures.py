"""Generate final 7/7 300-DPI figures directly from saved WikiText-103 JSON logs."""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(HERE, "..", "results")
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def load(name):
    with open(os.path.join(RES_DIR, f"{name}.json")) as f:
        return json.load(f)


def main():
    dense = load("dense_matched")
    n8 = load("shazeer_n8")
    n32 = load("shazeer_n32")
    n64 = load("shazeer_n64")
    n128 = load("shazeer_n128")
    noloss = load("shazeer_n64_noloss")
    ds = load("deepseek_n64eq")

    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 10.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.edgecolor": "#cbd5e1",
    })

    C_DENSE = "#475569"
    C_N8 = "#0284c7"
    C_N32 = "#2563eb"
    C_N64 = "#1e3a8a"
    C_N128 = "#7c3aed"
    C_NOL = "#dc2626"
    C_DS = "#059669"

    # --- Fig 1: Complete Table 8 Inflection Curve (N = 8, 32, 64, 128) + Dense + NoLoss + DeepSeek ---
    fig, ax = plt.subplots(figsize=(6.8, 4.15))
    shz = [n8, n32, n64, n128]
    ns = [8, 32, 64, 128]
    ppls = [r["test_ppl"] for r in shz]
    totals = [r["params"]["total_params"] / 1e6 for r in shz]
    x = np.arange(4)

    ax.plot(x, ppls, "-o", color=C_N32, linewidth=2.4, markersize=8,
            label="Shazeer (2017) Noisy Top-2 + CV²")
    ax.axhline(dense["test_ppl"], color=C_DENSE, linestyle="--", linewidth=1.7,
               label=f"Dense Baseline (17.6M, {dense['test_ppl']:.2f})")
    ax.scatter([2], [noloss["test_ppl"]], marker="X", s=130, color=C_NOL, zorder=5,
               label=f"No-Loss N=64 ({noloss['test_ppl']:.2f}, 18.2x load)")
    ax.scatter([2], [ds["test_ppl"]], marker="*", s=260, color=C_DS, zorder=6,
               label=f"DeepSeek-MoE/V3 N=64-eq ({ds['test_ppl']:.2f}, 2.0x load)")

    for i, (p, t) in enumerate(zip(ppls, totals)):
        dx = -6 if i == 0 else (6 if i == 3 else 0)
        dy = 10 if i != 2 else 11
        ha = "left" if i == 0 else ("right" if i == 3 else "center")
        ax.annotate(f"{p:.2f}\n({t:.0f}M)", (i, p), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, va="bottom", fontsize=8.1, fontweight="bold", color="#0f172a")
    ax.annotate(f"{noloss['test_ppl']:.2f}", (2, noloss["test_ppl"]), textcoords="offset points",
                xytext=(10, -4), ha="left", va="center", fontsize=8.0, fontweight="bold", color=C_NOL)
    ax.annotate(f"{ds['test_ppl']:.2f}", (2, ds["test_ppl"]), textcoords="offset points",
                xytext=(11, 0), ha="left", va="center", fontsize=8.3, fontweight="bold", color=C_DS)

    ax.set_xticks(x)
    ax.set_xticklabels(["N = 8\n(1.23M tok/exp)", "N = 32\n(307K tok/exp)", "N = 64\n(154K tok/exp)", "N = 128\n(77K tok/exp)"])
    ax.set_xlim(-0.35, 3.35)
    ax.set_ylim(192, 304)
    ax.set_ylabel("WikiText-103 Test Perplexity (lower is better)")
    ax.set_xlabel("Expert Count N (Fixed ~17.6M–18.0M Active Params, 4.92M Train Tokens)")
    ax.set_title("Sparsity Scaling & Routing Comparison (All 7 Completed Runs)", fontsize=11.0, fontweight="bold", pad=9)
    ax.legend(loc="upper left", fontsize=7.6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_sparsity_inflection.png"), dpi=300)
    plt.close(fig)

    # --- Fig 2: Full 600-Step Convergence Curves (All 7 Models) ---
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    series = [
        (dense, "Dense Baseline (17.6M)", C_DENSE, "--", "s"),
        (n8, "Shazeer N=8 (27.1M)", C_N8, "-", "o"),
        (n32, "Shazeer N=32 (64.9M)", C_N32, "-", "^"),
        (n64, "Shazeer N=64 (115.3M)", C_N64, "-", "D"),
        (n128, "Shazeer N=128 (216.2M)", C_N128, "-", "v"),
        (noloss, "No-Loss N=64 (115.3M)", C_NOL, ":", "X"),
        (ds, "DeepSeek-MoE N=64-eq (115.3M)", C_DS, "-", "*"),
    ]
    for r, lbl, col, ls, mk in series:
        h = r["history"]
        ms = 8.0 if mk == "*" else 4.8
        lw = 2.3 if r is ds else 1.75
        axes[0].plot(h["val_steps"], h["val_ppl"], label=lbl, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=ms)
        axes[1].plot(h["steps"][1:], h["train_lm_loss"][1:], label=lbl, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=ms * 0.85)

    axes[0].set_title("(A) Validation Perplexity (Steps 150–600)", fontsize=10.6, fontweight="bold")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Validation Perplexity (lower is better)")
    axes[0].set_xticks([150, 300, 450, 600])
    axes[0].legend(fontsize=7.0, loc="upper right")

    axes[1].set_title("(B) Training LM Loss (Steps 75–600)", fontsize=10.6, fontweight="bold")
    axes[1].set_xlabel("Training Step")
    axes[1].set_ylabel("Cross-Entropy Loss (nats)")
    axes[1].set_xticks([75, 150, 300, 450, 600])
    axes[1].set_ylim(5.25, 8.6)
    axes[1].legend(fontsize=7.0, loc="upper right")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(FIG_DIR, "fig2_training_convergence.png"), dpi=300)
    plt.close(fig)

    # --- Fig 3: Aux Loss Scaling (N=8..128) & Routing Balance Comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    for r, lbl, col, mk in [
        (n8, "N=8 (peak 0.00141)", C_N8, "o"),
        (n32, "N=32 (peak 0.00281)", C_N32, "^"),
        (n64, "N=64 (peak 0.00446)", C_N64, "D"),
        (n128, "N=128 (peak 0.00627)", C_N128, "v"),
    ]:
        h = r["history"]
        axes[0].plot(h["steps"], h["train_aux_loss"], label=lbl, color=col, marker=mk, linewidth=1.9, markersize=4.5)
    axes[0].set_title("(A) Auxiliary Balancing Loss Over Training", fontsize=10.4, fontweight="bold")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Aux Loss (w_imp·CV² + w_load·CV²)")
    axes[0].legend(fontsize=7.8)

    bar_models = [n8, n32, n64, n128, ds, noloss]
    bar_labels = ["N=8\nCV²", "N=32\nCV²", "N=64\nCV²", "N=128\nCV²", "DeepSeek\nN=64-eq", "No-Loss\nN=64"]
    bar_cols = [C_N8, C_N32, C_N64, C_N128, C_DS, C_NOL]
    ratios = [r["routing_summary"]["max_mean_load_ratio"] for r in bar_models]
    bars = axes[1].bar(range(len(ratios)), ratios, color=bar_cols, width=0.62, alpha=0.9)
    axes[1].axhline(1.0, linestyle="--", color="#0f172a", linewidth=1.1, label="Ideal (1.00×)")
    for b, v in zip(bars, ratios):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f}×", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    axes[1].set_xticks(range(len(bar_labels)))
    axes[1].set_xticklabels(bar_labels, fontsize=7.6)
    axes[1].set_ylabel("Max / Mean Expert Load Ratio")
    axes[1].set_ylim(0, 21.0)
    axes[1].set_title("(B) Load Imbalance Ratio Across All MoE Runs", fontsize=10.4, fontweight="bold")
    axes[1].legend(fontsize=7.8, loc="upper left")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(FIG_DIR, "fig3_aux_loss_and_imbalance.png"), dpi=300)
    plt.close(fig)

    # --- Fig 4: Layer-0 Token Share Distributions (Balanced vs Collapse vs DeepSeek) ---
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.35))
    for ax, (r, title, col) in zip(axes, [
        (n64, "Shazeer N=64 CV² (1.05×, H=1.000)", C_N64),
        (noloss, "No-Loss N=64 (18.16×, H=0.554)", C_NOL),
        (ds, "DeepSeek N=64-eq (2.01×, H=0.997)", C_DS),
    ]):
        dist = np.array(r["routing_summary"]["layer0_load_dist"]) * 100.0
        uni = 100.0 / len(dist)
        ax.bar(range(len(dist)), dist, color=col, width=0.95, alpha=0.88)
        ax.axhline(uni, color="#0f172a", linestyle="--", linewidth=1.1, label=f"Uniform ({uni:.2f}%)")
        ax.set_title(title, fontsize=9.2, fontweight="bold")
        ax.set_xlabel("Expert ID (Layer 0)")
        ax.set_ylabel("Token Share (%)")
        ax.legend(fontsize=7.6, loc="upper right")
    fig.tight_layout(w_pad=1.6)
    fig.savefig(os.path.join(FIG_DIR, "fig4_layer0_load_distribution.png"), dpi=300)
    plt.close(fig)
    print("Generated all 4 final 7/7 figures successfully.")


if __name__ == "__main__":
    main()
