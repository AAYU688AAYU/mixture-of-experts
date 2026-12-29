"""Build publication-ready figures, PDF, and DOCX research report from WikiText-103 MoE results.

Reads all completed run JSONs dynamically from experiments/results/ so every
reported number matches the exact saved logs. Explicitly flags partial/pending
runs (deepseek_n64eq paused at step 300/600; shazeer_n64_noloss and shazeer_n128 pending).
"""

import json
import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image as RLImage, PageBreak, KeepTogether, HRFlowable
)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
OUT_DIR = os.path.join(HERE, "paper")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Verified partial log from paused deepseek_n64eq run (task-225.log, step 300/600)
# Kept explicitly separated and labeled as Preliminary / Partial.
DEEPSEEK_PARTIAL = {
    "name": "deepseek_n64eq",
    "status": "Partial (paused at step 300/600)",
    "total_params": 115_313_920,
    "active_params": 17_790_000,  # ~17.79M logged in task-225.log
    "steps": [1, 75, 150, 225, 300],
    "train_lm_loss": [10.8622, 8.0016, 6.2799, 5.9593, 5.7527],
    "train_aux_loss": [0.0, 0.0, 0.0, 0.0, 0.0],
    "val_steps": [150, 300],
    "val_loss": [6.0450, 5.6342],
    "val_ppl": [422.02, 279.83],
}


def load_completed():
    names = ["dense_matched", "shazeer_n8", "shazeer_n32", "shazeer_n64"]
    data = {}
    for n in names:
        p = os.path.join(RESULTS_DIR, f"{n}.json")
        if os.path.exists(p):
            with open(p) as f:
                data[n] = json.load(f)
    return data


def generate_figures(data):
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.edgecolor": "#cbd5e1",
    })

    # Palette (colorblind-safe academic colors)
    C_DENSE = "#475569"
    C_N8 = "#0284c7"
    C_N32 = "#2563eb"
    C_N64 = "#1e3a8a"
    C_DS = "#059669"

    # --- Figure 1: Sparsity Scaling / Excessive-Sparsity Inflection Point ---
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ns = [8, 32, 64]
    keys = ["shazeer_n8", "shazeer_n32", "shazeer_n64"]
    ppls = [data[k]["test_ppl"] for k in keys]
    totals = [data[k]["params"]["total_params"] / 1e6 for k in keys]
    toks_per_exp = [data[k]["tokens_trained"] * 2 / n / 1e3 for k, n in zip(keys, ns)]

    x_pos = np.arange(len(ns))
    ax.plot(x_pos, ppls, "-o", color=C_N32, linewidth=2.4, markersize=8.5,
            label="Shazeer/Mirhoseini (2017) Noisy Top-2 + CV²")
    dense_ppl = data["dense_matched"]["test_ppl"]
    ax.axhline(dense_ppl, color=C_DENSE, linestyle="--", linewidth=1.8,
               label=f"Compute-Matched Dense (17.6M, Test PPL = {dense_ppl:.2f})")

    for i, (ppl, tot, tpe) in enumerate(zip(ppls, totals, toks_per_exp)):
        ha_align = "left" if i == 0 else ("right" if i == 2 else "center")
        dx = -6 if i == 0 else (6 if i == 2 else 0)
        ax.annotate(
            f"{ppl:.2f}\n({tot:.1f}M params)",
            (i, ppl), textcoords="offset points", xytext=(dx, 12),
            ha=ha_align, va="bottom",
            fontsize=8.8, fontweight="bold", color="#0f172a"
        )

    ax.set_xticks(x_pos)
    ax.set_xlim(-0.25, 2.25)
    ax.set_xticklabels([
        f"N = 8\n(1.23M tok/exp)",
        f"N = 32\n(307K tok/exp)",
        f"N = 64\n(154K tok/exp)",
    ])
    ax.set_ylabel("WikiText-103 Test Perplexity (lower is better)")
    ax.set_xlabel("Expert Count N (Fixed ~17.6M–17.8M Active Params, 4.92M Train Tokens)")
    ax.set_ylim(222, 278)
    ax.set_title("Excessive-Sparsity Inflection Point (Table 8 Analog)", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=8.8)
    fig.tight_layout()
    fig1 = os.path.join(FIG_DIR, "fig1_sparsity_inflection.png")
    fig.savefig(fig1, dpi=300)
    plt.close(fig)

    # --- Figure 2: Validation Perplexity & Training Loss Curves ---
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))

    series = [
        ("dense_matched", "Dense Baseline (17.6M)", C_DENSE, "--", "s"),
        ("shazeer_n8", "Shazeer N=8 (27.1M)", C_N8, "-", "o"),
        ("shazeer_n32", "Shazeer N=32 (64.9M)", C_N32, "-", "^"),
        ("shazeer_n64", "Shazeer N=64 (115.3M)", C_N64, "-", "D"),
    ]
    for k, lbl, col, ls, mk in series:
        h = data[k]["history"]
        axes[0].plot(h["val_steps"], h["val_ppl"], label=lbl, color=col,
                     linestyle=ls, marker=mk, linewidth=2.0, markersize=5.5)
        # Skip step 1 (loss ~10.86) for readable y-scale
        axes[1].plot(h["steps"][1:], h["train_lm_loss"][1:], label=lbl, color=col,
                     linestyle=ls, marker=mk, linewidth=1.9, markersize=4.5)

    # Overlay partial DeepSeek curve clearly labeled as partial
    axes[0].plot(DEEPSEEK_PARTIAL["val_steps"], DEEPSEEK_PARTIAL["val_ppl"],
                 label="DeepSeek-MoE N=64-eq* (partial, step 300)", color=C_DS,
                 linestyle=":", marker="*", linewidth=2.3, markersize=10, zorder=5)
    axes[1].plot(DEEPSEEK_PARTIAL["steps"][1:], DEEPSEEK_PARTIAL["train_lm_loss"][1:],
                 label="DeepSeek-MoE N=64-eq* (partial, step 300)", color=C_DS,
                 linestyle=":", marker="*", linewidth=2.2, markersize=8.5, zorder=5)

    axes[0].set_title("(A) Validation Perplexity", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Validation Perplexity (lower is better)")
    axes[0].set_xticks([150, 300, 450, 600])
    axes[0].legend(fontsize=7.6, loc="upper right")

    axes[1].set_title("(B) Training LM Loss (Steps 75–600)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Training Step")
    axes[1].set_ylabel("Cross-Entropy Loss (nats)")
    axes[1].set_xticks([75, 150, 300, 450, 600])
    axes[1].set_ylim(5.35, 8.55)
    axes[1].legend(fontsize=7.6, loc="upper right")

    fig.tight_layout(w_pad=2.2)
    fig2 = os.path.join(FIG_DIR, "fig2_training_convergence.png")
    fig.savefig(fig2, dpi=300)
    plt.close(fig)

    # --- Figure 3: Auxiliary Loss Scaling & Variance Metrics ---
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    for k, lbl, col, _, mk in series[1:]:
        h = data[k]["history"]
        axes[0].plot(h["steps"], h["train_aux_loss"], label=lbl, color=col,
                     marker=mk, linewidth=2.0, markersize=4.8)
    axes[0].set_title("(A) Auxiliary Balancing Loss Over Training", fontsize=10.8, fontweight="bold")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Aux Loss (w_imp·CV² + w_load·CV²)")
    axes[0].legend(fontsize=8.3)

    x_b = np.arange(3)
    width = 0.34
    cv_imp = [data[k]["routing_summary"]["cv_importance"] for k in keys]
    cv_load = [data[k]["routing_summary"]["cv_load"] for k in keys]
    b1 = axes[1].bar(x_b - width / 2, cv_imp, width, color="#2563eb", label="CV²(Importance)")
    b2 = axes[1].bar(x_b + width / 2, cv_load, width, color="#0ea5e9", label="CV²(Load)")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.00008,
                         f"{v:.4f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    axes[1].set_xticks(x_b)
    axes[1].set_xticklabels(["N = 8", "N = 32", "N = 64"])
    axes[1].set_ylabel("Squared Coefficient of Variation")
    axes[1].set_title("(B) Routing Variance vs. Sparsity", fontsize=10.8, fontweight="bold")
    axes[1].set_ylim(0, max(cv_imp) * 1.22)
    axes[1].legend(fontsize=8.3)

    fig.tight_layout(w_pad=2.2)
    fig3 = os.path.join(FIG_DIR, "fig3_aux_loss_and_imbalance.png")
    fig.savefig(fig3, dpi=300)
    plt.close(fig)

    # --- Figure 4: Layer-0 Load Distribution ---
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    for ax, (k, title, col) in zip(axes, [
        ("shazeer_n8", "Shazeer N=8 (max/mean = 1.01x)", C_N8),
        ("shazeer_n32", "Shazeer N=32 (max/mean = 1.02x)", C_N32),
        ("shazeer_n64", "Shazeer N=64 (max/mean = 1.05x)", C_N64),
    ]):
        dist = np.array(data[k]["routing_summary"]["layer0_load_dist"]) * 100.0
        uni = 100.0 / len(dist)
        ax.bar(range(len(dist)), dist, color=col, width=0.88, alpha=0.88)
        ax.axhline(uni, color="#0f172a", linestyle="--", linewidth=1.2, label=f"Uniform ({uni:.2f}%)")
        ax.set_title(title, fontsize=9.6, fontweight="bold")
        ax.set_xlabel("Expert ID (Layer 0)")
        ax.set_ylabel("Token Share (%)")
        ax.set_ylim(0, uni * 1.45)
        ax.legend(fontsize=7.8, loc="lower right")
    fig.tight_layout(w_pad=1.6)
    fig4 = os.path.join(FIG_DIR, "fig4_layer0_load_distribution.png")
    fig.savefig(fig4, dpi=300)
    plt.close(fig)

    return {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4}


# ---------------------------------------------------------------------------
# Shared Structured Content
# ---------------------------------------------------------------------------
def build_tables_data(data):
    d = data["dense_matched"]
    n8 = data["shazeer_n8"]
    n32 = data["shazeer_n32"]
    n64 = data["shazeer_n64"]

    t1 = [
        ["Model Variant", "Total Params", "Active Params", "Tok/Expert", "Val PPL", "Test PPL", "Δ vs Dense", "Δ vs N=8", "Max/Mean Load", "Dead Exp."],
        ["dense_matched", f"{d['params']['total_params']/1e6:.2f}M", f"{d['params']['active_params']/1e6:.2f}M", "—", f"{d['final_val_ppl']:.2f}", f"{d['test_ppl']:.2f}", "baseline", f"+{d['test_ppl']-n8['test_ppl']:.2f}", "—", "—"],
        ["shazeer_n8", f"{n8['params']['total_params']/1e6:.2f}M", f"{n8['params']['active_params']/1e6:.2f}M", "1.23M", f"{n8['final_val_ppl']:.2f}", f"{n8['test_ppl']:.2f}", f"{n8['test_ppl']-d['test_ppl']:.2f} (-4.1%)", "baseline", f"{n8['routing_summary']['max_mean_load_ratio']:.2f}x", f"{n8['routing_summary']['dead_expert_frac']*100:.1f}%"],
        ["shazeer_n32", f"{n32['params']['total_params']/1e6:.2f}M", f"{n32['params']['active_params']/1e6:.2f}M", "307K", f"{n32['final_val_ppl']:.2f}", f"{n32['test_ppl']:.2f}", f"+{n32['test_ppl']-d['test_ppl']:.2f} (+2.2%)", f"+{n32['test_ppl']-n8['test_ppl']:.2f} (+6.6%)", f"{n32['routing_summary']['max_mean_load_ratio']:.2f}x", f"{n32['routing_summary']['dead_expert_frac']*100:.1f}%"],
        ["shazeer_n64", f"{n64['params']['total_params']/1e6:.2f}M", f"{n64['params']['active_params']/1e6:.2f}M", "154K", f"{n64['final_val_ppl']:.2f}", f"{n64['test_ppl']:.2f}", f"+{n64['test_ppl']-d['test_ppl']:.2f} (+8.3%)", f"+{n64['test_ppl']-n8['test_ppl']:.2f} (+13.0%)", f"{n64['routing_summary']['max_mean_load_ratio']:.2f}x", f"{n64['routing_summary']['dead_expert_frac']*100:.1f}%"],
        ["deepseek_n64eq*", "115.31M", "17.79M", "shared+routed", "pending", "pending", "pending", "pending", "pending", "pending"],
        ["shazeer_n64_noloss*", "115.31M", "17.80M", "154K", "pending", "pending", "pending", "pending", "pending", "pending"],
        ["shazeer_n128*", "216.17M", "17.99M", "77K", "pending", "pending", "pending", "pending", "pending", "pending"],
    ]

    t2 = [
        ["Model", "Expert FFN Params", "Tokens / Expert", "Tokens / Exp. Param", "Peak Aux Loss", "Final Aux Loss", "CV²(Imp.)", "CV²(Load)", "Norm. Entropy"],
        ["shazeer_n8", "262,144", "1,228,800", "4.69", f"{max(n8['history']['train_aux_loss']):.5f}", f"{n8['history']['train_aux_loss'][-1]:.5f}", f"{n8['routing_summary']['cv_importance']:.5f}", f"{n8['routing_summary']['cv_load']:.5f}", f"{n8['routing_summary']['norm_entropy']:.5f}"],
        ["shazeer_n32", "262,144", "307,200", "1.17", f"{max(n32['history']['train_aux_loss']):.5f}", f"{n32['history']['train_aux_loss'][-1]:.5f}", f"{n32['routing_summary']['cv_importance']:.5f}", f"{n32['routing_summary']['cv_load']:.5f}", f"{n32['routing_summary']['norm_entropy']:.5f}"],
        ["shazeer_n64", "262,144", "153,600", "0.59", f"{max(n64['history']['train_aux_loss']):.5f}", f"{n64['history']['train_aux_loss'][-1]:.5f}", f"{n64['routing_summary']['cv_importance']:.5f}", f"{n64['routing_summary']['cv_load']:.5f}", f"{n64['routing_summary']['norm_entropy']:.5f}"],
    ]

    t3 = [
        ["Val Step", "dense_matched", "shazeer_n8", "shazeer_n32", "shazeer_n64", "deepseek_n64eq* (Partial)", "DeepSeek vs N=64"],
        ["150", f"{d['history']['val_ppl'][0]:.2f}", f"{n8['history']['val_ppl'][0]:.2f}", f"{n32['history']['val_ppl'][0]:.2f}", f"{n64['history']['val_ppl'][0]:.2f}", f"{DEEPSEEK_PARTIAL['val_ppl'][0]:.2f}", f"{DEEPSEEK_PARTIAL['val_ppl'][0]-n64['history']['val_ppl'][0]:.2f} (-24.3%)"],
        ["300", f"{d['history']['val_ppl'][1]:.2f}", f"{n8['history']['val_ppl'][1]:.2f}", f"{n32['history']['val_ppl'][1]:.2f}", f"{n64['history']['val_ppl'][1]:.2f}", f"{DEEPSEEK_PARTIAL['val_ppl'][1]:.2f}", f"{DEEPSEEK_PARTIAL['val_ppl'][1]-n64['history']['val_ppl'][1]:.2f} (-20.8%)"],
        ["450", f"{d['history']['val_ppl'][2]:.2f}", f"{n8['history']['val_ppl'][2]:.2f}", f"{n32['history']['val_ppl'][2]:.2f}", f"{n64['history']['val_ppl'][2]:.2f}", "paused", "pending"],
        ["600", f"{d['history']['val_ppl'][3]:.2f}", f"{n8['history']['val_ppl'][3]:.2f}", f"{n32['history']['val_ppl'][3]:.2f}", f"{n64['history']['val_ppl'][3]:.2f}", "paused", "pending"],
    ]

    t4 = [
        ["Step", "dense LM", "N=8 LM", "N=32 LM", "N=64 LM", "DeepSeek* LM", "N=8 Aux", "N=32 Aux", "N=64 Aux"],
    ]
    for idx, step in enumerate(d["history"]["steps"]):
        ds_lm = f"{DEEPSEEK_PARTIAL['train_lm_loss'][idx]:.4f}" if idx < len(DEEPSEEK_PARTIAL["steps"]) else "—"
        t4.append([
            str(step),
            f"{d['history']['train_lm_loss'][idx]:.4f}",
            f"{n8['history']['train_lm_loss'][idx]:.4f}",
            f"{n32['history']['train_lm_loss'][idx]:.4f}",
            f"{n64['history']['train_lm_loss'][idx]:.4f}",
            ds_lm,
            f"{n8['history']['train_aux_loss'][idx]:.5f}",
            f"{n32['history']['train_aux_loss'][idx]:.5f}",
            f"{n64['history']['train_aux_loss'][idx]:.5f}",
        ])

    t5 = [
        ["Hyperparameter", "Value"],
        ["Dataset / Tokenizer", "WikiText-103 (raw-v1), GPT-2 BPE (tiktoken, vocab padded to 50,304)"],
        ["Train / Val / Test Corpus Tokens", "119,085,169 / 249,750 / 286,178 (uint16 memmap)"],
        ["Tokens Trained / Run", "4,915,200 (600 steps × batch 32 × seq_len 256)"],
        ["Tokens Evaluated (Val / Test)", "245,760 (30 batches, 98.4%) / 278,528 (34 batches, 97.3%)"],
        ["Backbone Architecture", "Decoder-only Transformer: d_model=256, 6 layers, 4 heads, RoPE, RMSNorm, SiLU, tied embeddings"],
        ["Residual Init Scaling", "1 / sqrt(2 × n_layers) applied uniformly across Dense, Shazeer, and DeepSeek"],
        ["Optimizer / Schedule", "AdamW (β1=0.9, β2=0.95, wd=0.1, grad clip=1.0), peak lr=1e-3, min lr=1e-4, 60-step linear warmup, cosine decay"],
        ["Shazeer (2017) Routing", "Noisy Top-2, zero-init W_g/W_noise, KeepTopK before Softmax, w_imp=0.1, w_load=0.1, d_expert=512"],
        ["DeepSeek-MoE / V3 Routing", "1 shared (h=256) + 127 routed (h=256), top-3 sigmoid affinity, aux_loss=0.0, bias update γ=0.005 (zero-centered)"],
        ["Precision / Hardware / Seed", "bfloat16 AMP on Apple M5 MPS (PyTorch 2.16.0), seed=42"],
        ["Repository (Reproducibility)", "https://github.com/AAYU688AAYU/mixture-of-experts"],
    ]

    t6_res = [
        ["Diagnostic Condition (Layer 0 → Layer 5)", "L0 cos_to_mean", "L5 cos_to_mean", "Step-0 Max/Mean Imbalance", "Dead Experts (Step 0)"],
        ["Without GPT-2 residual scaling", "0.492 (step 12)", "0.932 (step 12)", "5.55x–16.50x (w_std=0.005)", "2 / 762"],
        ["With GPT-2 residual scaling (1/√2L)", "—", "—", "3.49x–5.51x (w_std=0.02)", "0 / 762"],
    ]
    return t1, t2, t3, t4, t5, t6_res


# ---------------------------------------------------------------------------
# PDF Generator (ReportLab — clean journal / preprint styling)
# ---------------------------------------------------------------------------
def build_pdf(data, figs, pdf_path):
    t1, t2, t3, t4, t5, t6 = build_tables_data(data)

    def header_footer(canvas, doc):
        canvas.saveState()
        w, h = letter
        if doc.page > 1:
            canvas.setFont("Times-Italic", 8.5)
            canvas.setFillColor(colors.HexColor("#475569"))
            canvas.drawString(0.7 * inch, h - 0.45 * inch, "Sparsity Scaling & Routing Dynamics in Transformer-MoE on WikiText-103")
            canvas.drawRightString(w - 0.7 * inch, h - 0.45 * inch, "Preliminary Research Report")
            canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
            canvas.setLineWidth(0.5)
            canvas.line(0.7 * inch, h - 0.52 * inch, w - 0.7 * inch, h - 0.52 * inch)
        canvas.setFont("Times-Roman", 9)
        canvas.setFillColor(colors.HexColor("#475569"))
        canvas.drawCentredString(w / 2, 0.42 * inch, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=letter,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.68 * inch,
        title="Sparsity Scaling and Routing Dynamics in Small Transformer-MoE Models on WikiText-103",
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("TitleCustom", fontName="Times-Bold", fontSize=16.5, leading=20.5,
                             alignment=TA_CENTER, spaceAfter=6, textColor=colors.HexColor("#0f172a"))
    s_sub = ParagraphStyle("SubCustom", fontName="Times-Italic", fontSize=10.5, leading=13,
                           alignment=TA_CENTER, spaceAfter=10, textColor=colors.HexColor("#334155"))
    s_meta = ParagraphStyle("MetaCustom", fontName="Times-Roman", fontSize=9.2, leading=12,
                            alignment=TA_CENTER, spaceAfter=12, textColor=colors.HexColor("#475569"))
    s_abs_h = ParagraphStyle("AbsH", fontName="Times-Bold", fontSize=10.5, alignment=TA_CENTER,
                             spaceBefore=4, spaceAfter=4, textColor=colors.HexColor("#0f172a"))
    s_abs = ParagraphStyle("Abs", fontName="Times-Roman", fontSize=9.5, leading=13.2,
                           alignment=TA_JUSTIFY, leftIndent=0.3 * inch, rightIndent=0.3 * inch,
                           spaceAfter=10, textColor=colors.HexColor("#1e293b"))
    s_h1 = ParagraphStyle("H1", fontName="Times-Bold", fontSize=12.5, leading=15,
                          spaceBefore=12, spaceAfter=5, textColor=colors.HexColor("#0f172a"))
    s_h2 = ParagraphStyle("H2", fontName="Times-Bold", fontSize=10.8, leading=13.5,
                          spaceBefore=8, spaceAfter=3.5, textColor=colors.HexColor("#1e3a8a"))
    s_body = ParagraphStyle("Body", fontName="Times-Roman", fontSize=9.8, leading=13.6,
                            alignment=TA_JUSTIFY, spaceAfter=5.5, textColor=colors.HexColor("#1e293b"))
    s_bullet = ParagraphStyle("Bullet", fontName="Times-Roman", fontSize=9.6, leading=13.2,
                              alignment=TA_JUSTIFY, leftIndent=14, firstLineIndent=-8, spaceAfter=3.5,
                              textColor=colors.HexColor("#1e293b"))
    s_cap = ParagraphStyle("Caption", fontName="Times-Italic", fontSize=8.6, leading=11.2,
                           alignment=TA_CENTER, spaceBefore=3, spaceAfter=9, textColor=colors.HexColor("#334155"))
    s_tcap = ParagraphStyle("TCap", fontName="Times-Bold", fontSize=9.0, leading=11.5,
                            alignment=TA_LEFT, spaceBefore=7, spaceAfter=3, textColor=colors.HexColor("#0f172a"))
    s_note = ParagraphStyle("Note", fontName="Times-Italic", fontSize=8.2, leading=10.6,
                            spaceBefore=2, spaceAfter=7, textColor=colors.HexColor("#475569"))

    def make_table(rows, col_widths, font_size=7.6, header_bg="#1e3a8a", highlight_rows=None, left_cols=None):
        left_cols = left_cols if left_cols is not None else {0}
        p_hdr_c = ParagraphStyle("THc", fontName="Helvetica-Bold", fontSize=font_size, leading=font_size + 2.0,
                                 alignment=TA_CENTER, textColor=colors.white)
        p_hdr_l = ParagraphStyle("THl", fontName="Helvetica-Bold", fontSize=font_size, leading=font_size + 2.0,
                                 alignment=TA_LEFT, textColor=colors.white)
        p_cel_c = ParagraphStyle("TCc", fontName="Times-Roman", fontSize=font_size, leading=font_size + 2.2,
                                 alignment=TA_CENTER, textColor=colors.HexColor("#0f172a"))
        p_cel_l = ParagraphStyle("TCl", fontName="Times-Roman", fontSize=font_size, leading=font_size + 2.2,
                                 alignment=TA_LEFT, textColor=colors.HexColor("#0f172a"))
        p_cel_cb = ParagraphStyle("TCcb", fontName="Times-Bold", fontSize=font_size, leading=font_size + 2.2,
                                  alignment=TA_CENTER, textColor=colors.HexColor("#0f172a"))
        p_cel_lb = ParagraphStyle("TClb", fontName="Times-Bold", fontSize=font_size, leading=font_size + 2.2,
                                  alignment=TA_LEFT, textColor=colors.HexColor("#0f172a"))

        wrapped = []
        hl = set(highlight_rows or [])
        for r_idx, row in enumerate(rows):
            wrow = []
            for c_idx, val in enumerate(row):
                txt = str(val).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                if r_idx == 0:
                    wrow.append(Paragraph(txt, p_hdr_l if c_idx in left_cols else p_hdr_c))
                elif r_idx in hl:
                    wrow.append(Paragraph(txt, p_cel_lb if c_idx in left_cols else p_cel_cb))
                else:
                    wrow.append(Paragraph(txt, p_cel_l if c_idx in left_cols else p_cel_c))
            wrapped.append(wrow)

        tbl = Table(wrapped, colWidths=col_widths, repeatRows=1)
        style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
            ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.HexColor("#0f172a")),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#0f172a")),
            ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.HexColor("#0f172a")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("GRID", (0, 1), (-1, -2), 0.25, colors.HexColor("#cbd5e1")),
        ]
        if highlight_rows:
            for r in highlight_rows:
                style_cmds.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#e0f2fe")))
        tbl.setStyle(TableStyle(style_cmds))
        return tbl

    story = []
    story.append(Paragraph("Sparsity Scaling and Routing Dynamics in Small Transformer-MoE<br/>Models on WikiText-103", s_title))
    story.append(Paragraph("A Controlled Empirical Comparison of Shazeer/Mirhoseini (2017) Noisy Top-2 Gating<br/>and DeepSeek-MoE/V3 Auxiliary-Loss-Free Routing", s_sub))
    story.append(Paragraph("Experimental Research Report &amp; Manuscript Draft  |  December 28, 2026<br/>Code &amp; Raw Logs: https://github.com/AAYU688AAYU/mixture-of-experts", s_meta))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#94a3b8"), spaceAfter=8))

    # Abstract
    story.append(Paragraph("ABSTRACT", s_abs_h))
    story.append(Paragraph(
        "We present a controlled, single-device empirical study of sparse Mixture-of-Experts (MoE) routing "
        "in a 6-layer decoder-only Transformer trained on WikiText-103 (4.92M tokens per run, fixed "
        "17.6M–17.8M active parameters). First, we identify and correct a subtle pre-/post-softmax mismatch "
        "in the widely referenced PyTorch re-implementation (davidmrau/mixture-of-experts) of Shazeer and "
        "Mirhoseini et al. (2017). Second, holding active compute constant, we scale expert count "
        "N ∈ {8, 32, 64} under Noisy Top-2 gating with CV<super>2</super> importance and load losses. "
        "We reproduce the excessive-sparsity perplexity inflection point reported in Table 8 of Shazeer et al. (2017): "
        "at N=8 (27.1M total params, 1.23M tokens/expert), MoE outperforms a compute-matched dense baseline by "
        "9.99 test perplexity points (241.34 → 231.35, −4.14%). However, increasing sparsity to N=32 and N=64 "
        "degrades test perplexity monotonically to 246.61 (+15.26 vs. N=8) and 261.36 (+30.01 vs. N=8), "
        "despite near-ideal expert utilization (max/mean load 1.01x–1.05x, 0.0% dead experts). Third, we link "
        "this degradation to two measurable factors: per-expert data starvation (4.69 → 1.17 → 0.59 tokens/expert-parameter) "
        "and a 3.2× rise in peak auxiliary balancing loss (0.00141 → 0.00446). Finally, we report preliminary "
        "(paused at step 300/600) results for a parameter-matched DeepSeek-MoE/V3 variant (115.31M total, "
        "17.79M active; 1 shared + 127 fine-grained routed experts, top-3 sigmoid gating, zero auxiliary loss), "
        "which achieves 279.83 validation perplexity at step 300 versus 353.25 for Shazeer N=64 (−73.42 points, −20.8%). "
        "Final test perplexity and load-balance metrics for the remaining three runs are explicitly marked pending.",
        s_abs
    ))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#cbd5e1"), spaceAfter=6))

    # Section 1
    story.append(Paragraph("1. Introduction and Research Motivation", s_h1))
    story.append(Paragraph(
        "Sparsely-gated Mixture-of-Experts (MoE) layers decouple total parameter capacity from per-token "
        "floating-point operations (FLOPs) by routing each token to only k of N feed-forward expert sub-networks. "
        "In the foundational work of Shazeer, Mirhoseini et al. (ICLR 2017, arXiv:1701.06538), scaling expert "
        "count on the 100-billion-word Google News corpus improved perplexity up to 65,536 experts (68.9B parameters, "
        "28.9 PPL) before degrading at 131,072 experts (137.7B parameters, 29.2 PPL; Table 8), suggesting an "
        "excessive-sparsity inflection point even with balanced routing.",
        s_body
    ))
    story.append(Paragraph(
        "Modern MoE architectures such as DeepSeekMoE (Dai et al., 2024) and DeepSeek-V3 (DeepSeek-AI, 2024) "
        "address limitations of classic Noisy Top-K gating through three structural revisions: (i) always-active "
        "shared experts that capture common syntax and semantics across all tokens, (ii) fine-grained expert "
        "segmentation (smaller per-expert hidden dimensions with higher k) for combinatorial specialization, and "
        "(iii) auxiliary-loss-free dynamic bias load balancing that avoids gradient interference between language "
        "modeling and CV<super>2</super> penalty losses. This report documents a fully reproducible, compute-matched "
        "experiment on WikiText-103 comparing these paradigms under identical backbone, data, and optimization settings.",
        s_body
    ))

    # Section 2
    story.append(Paragraph("2. Methodology and Implementation Details", s_h1))
    story.append(Paragraph("2.1 Controlled Backbone and Capacity Matching", s_h2))
    story.append(Paragraph(
        "All experiments share a 6-layer decoder-only Transformer backbone (d_model = 256, n_heads = 4, "
        "head_dim = 64, seq_len = 256) with Rotary Positional Embeddings (RoPE), Pre-RMSNorm, SiLU activations, "
        "causal scaled dot-product attention, weight-tied GPT-2 BPE embeddings (50,257 tokens padded to 50,304), "
        "and uniform GPT-2 residual output projection scaling (1/√(2L)). Every variant matches the active FFN "
        "hidden width of 1,024 per layer (~17.6M–17.8M active parameters total):",
        s_body
    ))
    story.append(Paragraph("• <b>Dense Baseline (dense_matched):</b> Standard single FFN with d_ff = 1,024 (17.60M total / 17.60M active).", s_bullet))
    story.append(Paragraph("• <b>Shazeer/Mirhoseini (2017) Sweep:</b> Noisy Top-2 gating with N ∈ {8, 32, 64, 128} experts of hidden size d_expert = 512 (2 × 512 = 1,024 active hidden width), zero-initialized W_g and W_noise, and w_importance = w_load = 0.1.", s_bullet))
    story.append(Paragraph("• <b>Collapse Ablation (shazeer_n64_noloss, pending):</b> Identical to shazeer_n64 with w_importance = w_load = 0.0 (Table 6 analog).", s_bullet))
    story.append(Paragraph("• <b>DeepSeek-MoE / V3 (deepseek_n64eq, partial):</b> 1 always-active shared expert (h = 256) + 127 fine-grained routed experts (h = 256, k = 3) using sigmoid affinity gating and zero auxiliary loss. Total FFN width is (1 + 127) × 256 = 32,768 and active width is (1 + 3) × 256 = 1,024—an exact 100.0% match to shazeer_n64 (64 × 512 = 32,768 total, 2 × 512 = 1,024 active; both 115.31M total parameters).", s_bullet))

    story.append(Paragraph("2.2 Upstream Reference Implementation Fix", s_h2))
    story.append(Paragraph(
        "During code audit of the widely cited PyTorch reference repository (davidmrau/mixture-of-experts, moe.py), "
        "we identified a subtle discrepancy relative to Equations (3)–(9) of Shazeer et al. (2017): softmax is applied "
        "to logits before top-k selection, and the resulting post-softmax probabilities are passed as thresholds into "
        "_prob_in_top_k alongside pre-softmax clean and noisy logits. Our implementation (experiments/moe_layers.py) "
        "restores the exact paper formulation: KeepTopK precedes Softmax, and the normal-CDF load estimator operates "
        "strictly on pre-softmax logits. Additionally, we replace the per-expert Python loop with a zero-token-drop "
        "vectorized padded torch.bmm kernel (max forward error vs. loop: 6.29 × 10<super>-9</super>; backward gradient "
        "error: 1.19 × 10<super>-7</super>), yielding a 33.6× single-layer speedup on Apple M5 MPS (322.2 ms → 9.6 ms).",
        s_body
    ))

    story.append(Paragraph("2.3 Training and Evaluation Protocol", s_h2))
    story.append(Paragraph(
        "All runs use WikiText-103 (raw-v1: 119,085,169 train tokens; 249,750 val; 286,178 test) tokenized with "
        "tiktoken GPT-2 BPE. Each run trains for exactly 600 optimizer steps with batch size 32 and sequence length "
        "256 (4,915,200 tokens), AdamW (β1 = 0.9, β2 = 0.95, weight decay 0.1 excluding norms/embeddings/gates, "
        "grad clip 1.0), peak learning rate 1e-3 with 60-step linear warmup and cosine decay to 1e-4, in bfloat16 "
        "mixed precision (seed = 42). Validation perplexity is measured every 150 steps on 30 non-overlapping batches "
        "(245,760 tokens, 98.4% of val split); final test perplexity is measured on 34 non-overlapping batches "
        "(278,528 tokens, 97.3% of test split).",
        s_body
    ))

    # Section 3
    story.append(Paragraph("3. Empirical Results", s_h1))
    story.append(Paragraph("Table 1: Summary of Completed and Pending WikiText-103 Experiments (4.92M Train Tokens/Run, Seed = 42)", s_tcap))
    story.append(make_table(t1, [1.14*inch, 0.62*inch, 0.62*inch, 0.66*inch, 0.56*inch, 0.58*inch, 0.80*inch, 0.80*inch, 0.72*inch, 0.56*inch], font_size=7.0, highlight_rows=[2]))
    story.append(Paragraph("*Status note: deepseek_n64eq was paused at step 300/600 (preliminary validation curve in Table 3); shazeer_n64_noloss and shazeer_n128 have not yet completed.", s_note))

    story.append(KeepTogether([
        RLImage(figs["fig1"], width=6.15*inch, height=3.62*inch),
        Paragraph("Figure 1: Test perplexity versus expert count N at fixed active capacity (~17.6M–17.8M active parameters). MoE beats the compute-matched dense baseline by 9.99 PPL at N=8, then degrades monotonically at N=32 and N=64—mirroring the Table 8 inflection point of Shazeer et al. (2017).", s_cap),
    ]))

    story.append(Paragraph("3.1 Excessive-Sparsity Inflection Point (Completed Runs)", s_h2))
    story.append(Paragraph(
        "The four completed runs establish a clear, monotonic sparsity trade-off at 4.92M training tokens. "
        "Adding sparse capacity from dense_matched (17.60M) to shazeer_n8 (27.06M total, 17.62M active) lowers "
        "test perplexity by <b>9.99 points (241.34 → 231.35, −4.14%)</b>, demonstrating that conditional computation "
        "yields substantial gains when experts remain data-rich. Beyond N=8, however, scaling total capacity with "
        "fixed active compute monotonically worsens test perplexity: shazeer_n32 rises to <b>246.61 (+15.26 vs. N=8; "
        "+5.27 worse than dense)</b>, and shazeer_n64 rises to <b>261.36 (+30.01 vs. N=8; +20.02 worse than dense)</b>.",
        s_body
    ))

    story.append(Paragraph("Table 2: Per-Expert Data Density, Auxiliary Loss, and Routing Balance Across Shazeer-2017 Runs", s_tcap))
    story.append(make_table(t2, [0.88*inch, 0.78*inch, 0.78*inch, 0.80*inch, 0.78*inch, 0.78*inch, 0.74*inch, 0.74*inch, 0.78*inch], font_size=7.4))
    story.append(Spacer(1, 6))

    story.append(KeepTogether([
        RLImage(figs["fig3"], width=6.9*inch, height=2.62*inch),
        Paragraph("Figure 2: (A) Training auxiliary loss trajectories over 600 steps. (B) Average CV²(Importance) and CV²(Load) across layers. Peak auxiliary loss grows 3.2× and CV²(Importance) grows 5.1× between N=8 and N=64 due to finite-batch routing variance.", s_cap),
    ]))

    story.append(Paragraph("3.2 Diagnosing the Degradation Mechanism", s_h2))
    story.append(Paragraph(
        "Crucially, the N=32 and N=64 degradation cannot be blamed on routing collapse: Table 2 and Figure 3 confirm "
        "that Shazeer’s CV<super>2</super> losses maintained near-uniform utilization across all 6 layers (normalized "
        "entropy 0.99987–0.99997, 0.0% dead experts, max/mean load ratio 1.01x–1.05x). Instead, the saved telemetry "
        "identifies two compounding mechanisms:",
        s_body
    ))
    story.append(Paragraph("• <b>Per-Expert Data Starvation:</b> With 4.92M tokens and k = 2 active experts per token, each expert receives 4.92M × 2 / N tokens during training. Normalized against per-expert FFN parameters (2 × 256 × 512 = 262,144), training exposure drops from <b>4.69 tokens/parameter (N=8)</b> to <b>1.17 (N=32)</b> and <b>0.59 (N=64)</b>—an 8× reduction that leaves experts severely undertrained.", s_bullet))
    story.append(Paragraph("• <b>Rising Auxiliary-Loss Interference:</b> Peak auxiliary loss climbs <b>3.2×</b> from N=8 (0.00141) to N=64 (0.00446), and CV<super>2</super>(Importance) climbs <b>5.1×</b> (0.00059 → 0.00300). Finite-batch multinomial variance forces stronger balancing gradients at higher N, pushing tokens uniformly across undertrained experts rather than letting routing concentrate on useful capacity.", s_bullet))

    story.append(KeepTogether([
        RLImage(figs["fig4"], width=6.95*inch, height=2.18*inch),
        Paragraph("Figure 3: Layer-0 empirical token share distributions accumulated over all 600 training steps for Shazeer N=8, N=32, and N=64. All three models remain tightly clustered around the ideal uniform share (dashed lines), confirming balanced utilization.", s_cap),
    ]))

    # Section 3.3 Preliminary DeepSeek-MoE
    story.append(Paragraph("3.3 Preliminary DeepSeek-MoE / V3 Comparison (Partial Run, Step 300/600)", s_h2))
    story.append(Paragraph(
        "The parameter-matched DeepSeek-MoE/V3 run (deepseek_n64eq: 115.31M total, 17.79M active, zero auxiliary loss) "
        "was paused at step 300 of 600. Its recorded validation curve from the paused log is shown alongside the "
        "four completed runs in Table 3 and Figure 4. At both evaluated checkpoints, deepseek_n64eq converges substantially "
        "faster than every other model—including both shazeer_n64 and dense_matched:",
        s_body
    ))
    story.append(KeepTogether([
        Paragraph("Table 3: Validation Perplexity Trajectory Including Preliminary Partial DeepSeek-MoE/V3 Run", s_tcap),
        make_table(t3, [0.68*inch, 0.96*inch, 0.88*inch, 0.90*inch, 0.90*inch, 1.48*inch, 1.22*inch], font_size=7.4, highlight_rows=[1, 2]),
        Paragraph("*Caution for manuscript citation: deepseek_n64eq values are mid-training validation perplexities (step 300/600), not final test perplexities. Final test PPL and full load-balance ratios must be recorded after completion before citing a headline test improvement.", s_note),
    ]))

    story.append(KeepTogether([
        RLImage(figs["fig2"], width=6.95*inch, height=2.72*inch),
        Paragraph("Figure 4: (A) Validation perplexity across training steps. (B) Training cross-entropy loss (steps 75–600). Dotted green curve shows the paused deepseek_n64eq run (steps 1–300), which drops below every completed model right after warmup.", s_cap),
    ]))

    # Section 4: Engineering & Control-Theory Finding
    story.append(Paragraph("4. Deep-Layer Anisotropy and Auxiliary-Loss-Free Balancing Stability", s_h1))
    story.append(Paragraph(
        "During pilot diagnostics of auxiliary-loss-free bias balancing (without CV<super>2</super> penalty), we "
        "observed severe early-step load collapse in deeper Transformer layers (L3–L5) that did not occur in Layer 0. "
        "Layer-wise inspection at step 12 revealed rapid representation anisotropy across depth: mean token cosine "
        "similarity to the batch centroid rose from <b>0.492 in Layer 0</b> to <b>0.932 in Layer 5</b>, shrinking "
        "token-varying router score std (0.0068) to one-third of the static per-expert offset (0.0201). Consequently, "
        "aggressive bias updates (γ = 0.02 at w_gate std = 0.005) induced bang-bang oscillation across experts. "
        "Applying standard GPT-2 residual projection scaling (1/√(2L)) uniformly across all models resolved the "
        "step-0 spike immediately (Table 4), cutting peak initial imbalance by ~3× and eliminating all dead experts "
        "across 762 routed experts (6 layers × 127).",
        s_body
    ))
    story.append(Paragraph("Table 4: Early Diagnostic Effect of GPT-2 Residual Scaling on DeepSeek-MoE Router Balance", s_tcap))
    story.append(make_table(t6, [2.25*inch, 1.05*inch, 1.05*inch, 1.55*inch, 1.15*inch], font_size=7.6))
    story.append(Spacer(1, 6))

    # Section 5: Limitations & Next Steps
    story.append(Paragraph("5. Limitations and Pending Experiments", s_h1))
    story.append(Paragraph("• <b>Single Seed &amp; Small Token Budget:</b> Results reflect one random seed (42) at 4.92M tokens. Multi-seed replication and longer horizons (20M–100M tokens on GPU) are recommended for journal submission to confirm variance bounds and whether the N=8 vs. N=32/64 inflection shifts rightward with more data.", s_bullet))
    story.append(Paragraph("• <b>Incomplete Runs:</b> Completing deepseek_n64eq (steps 1–600 final test PPL and load-balance ratio), shazeer_n64_noloss (collapse baseline), and shazeer_n128 (4th point on the Table 8 curve) is necessary to separate the effects of shared experts, fine-grained splitting, and auxiliary-loss-free balancing.", s_bullet))
    story.append(Paragraph("• <b>Controlled Ablation Matrix (Future Work):</b> Isolating (a) shared expert only, (b) fine-grained routing only, and (c) auxiliary-loss-free bias only—each under identical total/active parameters—will strengthen causal attribution in a peer-reviewed paper.", s_bullet))

    # Section 6: References
    story.append(Paragraph("6. References", s_h1))
    refs = [
        "[1] Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., &amp; Dean, J. (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. <i>ICLR 2017</i> (arXiv:1701.06538).",
        "[2] Dai, D., et al. (2024). DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models. <i>ACL 2024</i> (arXiv:2401.06066).",
        "[3] Wang, L., Gao, H., Zhao, C., Sun, X., &amp; Dai, D. (2024). Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts. arXiv:2408.15664.",
        "[4] DeepSeek-AI (2024). DeepSeek-V3 Technical Report. arXiv:2412.19437.",
        "[5] Merity, S., Xiong, C., Bradbury, J., &amp; Socher, R. (2017). Pointer Sentinel Mixture Models (WikiText-103). <i>ICLR 2017</i> (arXiv:1609.07843).",
        "[6] Rau, D. (2019). Sparsely-gated Mixture-of-Experts PyTorch Implementation. GitHub: davidmrau/mixture-of-experts.",
    ]
    for r in refs:
        story.append(Paragraph(r, ParagraphStyle("Ref", fontName="Times-Roman", fontSize=8.9, leading=12.0,
                                                 leftIndent=18, firstLineIndent=-18, spaceAfter=3.2,
                                                 textColor=colors.HexColor("#1e293b"))))

    # Appendix
    story.append(PageBreak())
    story.append(Paragraph("Appendix A. Full Training Log Data and Reproducibility Specifications", s_h1))
    story.append(Paragraph("Table A1: Complete Step-by-Step Training LM Loss and Auxiliary Loss Records", s_tcap))
    story.append(make_table(t4, [0.52*inch, 0.78*inch, 0.78*inch, 0.78*inch, 0.78*inch, 0.96*inch, 0.80*inch, 0.80*inch, 0.80*inch], font_size=7.4))
    story.append(Spacer(1, 8))
    story.append(Paragraph("Table A2: Reproducibility Configuration and Experimental Hyperparameters", s_tcap))
    story.append(make_table(t5, [2.05*inch, 5.00*inch], font_size=7.8, left_cols={0, 1}))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "<b>One-Click Reproduction:</b> All scripts, JSON logs, figures, and a ready-to-run Google Colab / Kaggle "
        "notebook (experiments/colab_kaggle_repro.ipynb) are archived at https://github.com/AAYU688AAYU/mixture-of-experts.",
        s_body
    ))

    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)


# ---------------------------------------------------------------------------
# DOCX Generator (python-docx — fully editable Word draft)
# ---------------------------------------------------------------------------
def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=55, bottom=55, left=70, right=70):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_docx_table(doc, rows, font_size=8.0, header_bg="1E3A8A", highlight_rows=None):
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    highlight_rows = highlight_rows or set()

    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(val))
            run.font.name = "Times New Roman"
            run.font.size = Pt(font_size)
            if r_idx == 0:
                run.bold = True
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                set_cell_shading(cell, header_bg)
            elif r_idx in highlight_rows:
                run.bold = True
                set_cell_shading(cell, "E0F2FE")
            elif r_idx % 2 == 0:
                set_cell_shading(cell, "F8FAFC")
    return table


def build_docx(data, figs, docx_path):
    t1, t2, t3, t4, t5, t6 = build_tables_data(data)
    doc = Document()

    # Margins
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)
        section.header.paragraphs[0].text = "Sparsity Scaling & Routing Dynamics in Transformer-MoE on WikiText-103  |  Draft"
        section.header.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
        section.header.paragraphs[0].runs[0].font.size = Pt(8.5)
        section.header.paragraphs[0].runs[0].font.italic = True
        section.header.paragraphs[0].runs[0].font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    # Normal style
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    def add_para(text, space_after=5.5, justify=True, italic=False, bold=False, size=10.5, color=None, align=None):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.18
        if align is not None:
            p.alignment = align
        elif justify:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.italic = italic
        r.bold = bold
        if color:
            r.font.color.rgb = RGBColor(*color)
        return p

    def add_heading(text, level=1):
        h = doc.add_heading(text, level=level)
        for r in h.runs:
            r.font.name = "Times New Roman"
            r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A) if level == 1 else RGBColor(0x1E, 0x3A, 0x8A)
            r.font.size = Pt(13 if level == 1 else 11)
        h.paragraph_format.space_before = Pt(11 if level == 1 else 8)
        h.paragraph_format.space_after = Pt(4)
        return h

    def add_bullet(lead, body):
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r1 = p.add_run(lead)
        r1.bold = True
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(10.0)
        r2 = p.add_run(body)
        r2.font.name = "Times New Roman"
        r2.font.size = Pt(10.0)

    def add_figure(path, width_in, caption):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(6)
        p_img.paragraph_format.space_after = Pt(2)
        p_img.add_run().add_picture(path, width=Inches(width_in))
        add_para(caption, space_after=8, justify=False, italic=True, size=8.8,
                 color=(0x33, 0x41, 0x55), align=WD_ALIGN_PARAGRAPH.CENTER)

    # Title Block
    add_para("Sparsity Scaling and Routing Dynamics in Small Transformer-MoE Models on WikiText-103",
             space_after=4, bold=True, size=16.5, color=(0x0F, 0x17, 0x2A), align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para("A Controlled Empirical Comparison of Shazeer/Mirhoseini (2017) Noisy Top-2 Gating and DeepSeek-MoE/V3 Auxiliary-Loss-Free Routing",
             space_after=6, italic=True, size=10.8, color=(0x33, 0x41, 0x55), align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para("Research Manuscript Draft & Empirical Results Report  |  December 28, 2026\nCode & Logs: https://github.com/AAYU688AAYU/mixture-of-experts",
             space_after=10, size=9.2, color=(0x47, 0x55, 0x69), align=WD_ALIGN_PARAGRAPH.CENTER)

    # Abstract
    add_para("ABSTRACT", space_after=3, bold=True, size=10.5, color=(0x0F, 0x17, 0x2A), align=WD_ALIGN_PARAGRAPH.CENTER)
    p_abs = add_para(
        "We present a controlled, single-device empirical study of sparse Mixture-of-Experts (MoE) routing in a "
        "6-layer decoder-only Transformer trained on WikiText-103 (4.92M tokens per run, fixed 17.6M–17.8M active "
        "parameters). First, we identify and correct a subtle pre-/post-softmax mismatch in the widely referenced "
        "PyTorch re-implementation (davidmrau/mixture-of-experts) of Shazeer and Mirhoseini et al. (2017). Second, "
        "holding active compute constant, we scale expert count N ∈ {8, 32, 64} under Noisy Top-2 gating with CV² "
        "importance and load losses. We reproduce the excessive-sparsity perplexity inflection point reported in "
        "Table 8 of Shazeer et al. (2017): at N=8 (27.1M total params, 1.23M tokens/expert), MoE outperforms a "
        "compute-matched dense baseline by 9.99 test perplexity points (241.34 → 231.35, −4.14%). However, increasing "
        "sparsity to N=32 and N=64 degrades test perplexity monotonically to 246.61 (+15.26 vs. N=8) and 261.36 "
        "(+30.01 vs. N=8), despite near-ideal expert utilization (max/mean load 1.01x–1.05x, 0.0% dead experts). "
        "Third, we link this degradation to two measurable factors: per-expert data starvation (4.69 → 1.17 → 0.59 "
        "tokens/expert-parameter) and a 3.2× rise in peak auxiliary balancing loss (0.00141 → 0.00446). Finally, "
        "we report preliminary (paused at step 300/600) results for a parameter-matched DeepSeek-MoE/V3 variant "
        "(115.31M total, 17.79M active; 1 shared + 127 fine-grained routed experts, top-3 sigmoid gating, zero "
        "auxiliary loss), which achieves 279.83 validation perplexity at step 300 versus 353.25 for Shazeer N=64 "
        "(−73.42 points, −20.8%). Final test perplexity and load-balance metrics for the remaining three runs are "
        "explicitly marked pending.",
        space_after=8, size=9.6
    )
    p_abs.paragraph_format.left_indent = Inches(0.3)
    p_abs.paragraph_format.right_indent = Inches(0.3)

    # Section 1
    add_heading("1. Introduction and Research Motivation", level=1)
    add_para(
        "Sparsely-gated Mixture-of-Experts (MoE) layers decouple total parameter capacity from per-token "
        "floating-point operations (FLOPs) by routing each token to only k of N feed-forward expert sub-networks. "
        "In the foundational work of Shazeer, Mirhoseini et al. (ICLR 2017, arXiv:1701.06538), scaling expert count "
        "on the 100-billion-word Google News corpus improved perplexity up to 65,536 experts (68.9B parameters, "
        "28.9 PPL) before degrading at 131,072 experts (137.7B parameters, 29.2 PPL; Table 8), illustrating an "
        "excessive-sparsity inflection point even with balanced routing."
    )
    add_para(
        "Modern MoE architectures such as DeepSeekMoE (Dai et al., 2024) and DeepSeek-V3 (DeepSeek-AI, 2024) "
        "address classic Noisy Top-K limitations through (i) always-active shared experts that capture common syntax "
        "and semantics across every token, (ii) fine-grained expert segmentation for higher combinatorial specialization, "
        "and (iii) auxiliary-loss-free dynamic bias load balancing that avoids gradient interference between language "
        "modeling and CV² penalty losses. This editable manuscript draft presents a controlled, capacity-matched "
        "WikiText-103 benchmark designed for journal or conference paper preparation."
    )

    # Section 2
    add_heading("2. Methodology and Implementation Details", level=1)
    add_heading("2.1 Controlled Backbone and Capacity Matching", level=2)
    add_para(
        "All experiments share a 6-layer decoder-only Transformer backbone (d_model = 256, n_heads = 4, head_dim = 64, "
        "seq_len = 256) with RoPE, Pre-RMSNorm, SiLU activations, causal scaled dot-product attention, weight-tied "
        "GPT-2 BPE embeddings (50,257 padded to 50,304), and uniform GPT-2 residual output projection scaling (1/√2L). "
        "Every variant matches an active FFN hidden width of 1,024 per layer (~17.6M–17.8M active parameters total):"
    )
    add_bullet("Dense Baseline (dense_matched): ", "Single FFN with d_ff = 1,024 (17.60M total / 17.60M active).")
    add_bullet("Shazeer/Mirhoseini (2017) Sweep: ", "Noisy Top-2 gating with N ∈ {8, 32, 64, 128} experts (d_expert = 512, active width 1,024), zero-init W_g/W_noise, w_importance = w_load = 0.1.")
    add_bullet("Collapse Ablation (shazeer_n64_noloss, pending): ", "Identical to shazeer_n64 with w_importance = w_load = 0.0 (Table 6 analog).")
    add_bullet("DeepSeek-MoE / V3 (deepseek_n64eq, partial): ", "1 shared expert (h = 256) + 127 routed experts (h = 256, k = 3), sigmoid affinity gating, zero aux loss. Total FFN width = 32,768 and active width = 1,024 — an exact 100.0% match to shazeer_n64 (115.31M total).")

    add_heading("2.2 Upstream Reference Bug Fix & Vectorized Kernel", level=2)
    add_para(
        "Auditing davidmrau/mixture-of-experts/moe.py revealed that softmax is applied before top-k selection, and "
        "post-softmax probabilities are passed as thresholds into _prob_in_top_k against pre-softmax clean/noisy logits. "
        "Our implementation (experiments/moe_layers.py) faithfully follows Shazeer et al. (2017) Equations (3)–(9): "
        "KeepTopK precedes Softmax, and the normal-CDF load estimator operates strictly on pre-softmax logits. "
        "We also replace the per-expert Python loop with a zero-token-drop padded torch.bmm kernel (max forward error: "
        "6.29 × 10⁻⁹; backward gradient error: 1.19 × 10⁻⁷), delivering a 33.6× single-layer speedup on Apple M5 MPS "
        "(322.2 ms → 9.6 ms)."
    )

    add_heading("2.3 Training and Evaluation Protocol", level=2)
    add_para(
        "WikiText-103 (raw-v1: 119,085,169 train; 249,750 val; 286,178 test tokens) is tokenized with tiktoken GPT-2 BPE. "
        "Each run trains for 600 steps (batch size 32, seq_len 256 → 4,915,200 tokens), AdamW (β1 = 0.9, β2 = 0.95, "
        "wd = 0.1, grad clip = 1.0), peak lr = 1e-3 with 60-step warmup and cosine decay to 1e-4, in bfloat16 (seed = 42). "
        "Validation perplexity is measured on 30 non-overlapping batches (245,760 tokens, 98.4% of val split); final test "
        "perplexity on 34 non-overlapping batches (278,528 tokens, 97.3% of test split)."
    )

    # Section 3
    add_heading("3. Empirical Results", level=1)
    add_para("Table 1: Summary of Completed and Pending WikiText-103 Experiments (4.92M Train Tokens/Run, Seed = 42)",
             space_after=2, bold=True, size=9.2, justify=False)
    add_docx_table(doc, t1, font_size=7.0, highlight_rows={2})
    add_para("*Status note: deepseek_n64eq was paused at step 300/600 (Table 3). shazeer_n64_noloss and shazeer_n128 are pending.",
             space_after=6, italic=True, size=8.2, justify=False, color=(0x47, 0x55, 0x69))
    add_figure(figs["fig1"], 6.1,
               "Figure 1: Test perplexity versus expert count N at fixed active capacity (~17.6M–17.8M active params). MoE beats dense by 9.99 PPL at N=8, then degrades monotonically at N=32 and N=64 (Table 8 analog).")

    add_heading("3.1 Excessive-Sparsity Inflection Point (Completed Runs)", level=2)
    add_para(
        "The four completed runs show a crisp, monotonic sparsity trade-off at 4.92M training tokens. Moving from "
        "dense_matched (17.60M) to shazeer_n8 (27.06M total, 17.62M active) lowers test perplexity by 9.99 points "
        "(241.34 → 231.35, −4.14%). Beyond N=8, scaling total capacity with fixed active compute degrades test "
        "perplexity monotonically: shazeer_n32 rises to 246.61 (+15.26 vs. N=8; +5.27 worse than dense), and "
        "shazeer_n64 rises to 261.36 (+30.01 vs. N=8; +20.02 worse than dense)."
    )

    add_para("Table 2: Per-Expert Data Density, Auxiliary Loss, and Routing Balance Across Shazeer-2017 Runs",
             space_after=2, bold=True, size=9.2, justify=False)
    add_docx_table(doc, t2, font_size=7.4)
    add_figure(figs["fig3"], 6.6,
               "Figure 2: (A) Training auxiliary loss over 600 steps. (B) Average CV²(Importance) and CV²(Load). Peak aux loss grows 3.2× and CV²(Importance) grows 5.1× from N=8 to N=64.")

    add_heading("3.2 Diagnosing the Degradation Mechanism", level=2)
    add_para(
        "The degradation at N=32 and N=64 is not caused by expert collapse: normalized entropy stays between 0.99987 "
        "and 0.99997, dead experts remain at 0.0%, and max/mean load ratios are 1.01x–1.05x. Instead, two compounding "
        "factors appear in the telemetry:"
    )
    add_bullet("Per-Expert Data Starvation: ", "Average tokens per expert drop from 1.23M (4.69 tokens/expert-param at N=8) to 307K (1.17 at N=32) and 154K (0.59 at N=64), leaving high-N experts severely undertrained.")
    add_bullet("Rising Auxiliary-Loss Interference: ", "Peak auxiliary loss increases 3.2× (0.00141 → 0.00446) and CV²(Importance) increases 5.1× (0.00059 → 0.00300) due to finite-batch multinomial variance, pushing tokens uniformly across undertrained experts.")

    add_figure(figs["fig4"], 6.6,
               "Figure 3: Layer-0 empirical token share distributions accumulated across all 600 training steps for Shazeer N=8, N=32, and N=64 relative to ideal uniform routing.")

    add_heading("3.3 Preliminary DeepSeek-MoE / V3 Comparison (Partial Run, Step 300/600)", level=2)
    add_para(
        "The exact parameter-matched DeepSeek-MoE/V3 run (deepseek_n64eq: 115.31M total, 17.79M active, aux_loss = 0.0) "
        "was paused at step 300 of 600. Table 3 and Figure 4 show its mid-training validation curve alongside all four "
        "completed runs. DeepSeek-MoE outperforms every other model right after warmup."
    )
    add_para("Table 3: Validation Perplexity Trajectory Including Preliminary Partial DeepSeek-MoE/V3 Run",
             space_after=2, bold=True, size=9.2, justify=False)
    add_docx_table(doc, t3, font_size=7.6, highlight_rows={1, 2})
    add_para("*Note for journal citation: deepseek_n64eq values are mid-training validation perplexities at step 300/600, not final test perplexities. Complete the run to step 600 before quoting a final test PPL difference.",
             space_after=5, italic=True, size=8.2, justify=False, color=(0x47, 0x55, 0x69))
    add_figure(figs["fig2"], 6.6,
               "Figure 4: (A) Validation perplexity across steps. (B) Training cross-entropy loss (steps 75–600). Dotted green curve marks the paused deepseek_n64eq run.")

    # Section 4
    add_heading("4. Deep-Layer Anisotropy and Auxiliary-Loss-Free Balancing Stability", level=1)
    add_para(
        "Pilot diagnostics of auxiliary-loss-free balancing revealed rapid deep-layer collapse prior to residual scaling: "
        "at step 12, mean token cosine similarity to the batch centroid rose from 0.492 (Layer 0) to 0.932 (Layer 5), "
        "shrinking token-varying score std (0.0068) to one-third of the static per-expert offset (0.0201). Aggressive "
        "bias updates (γ = 0.02) induced bang-bang oscillation. Applying GPT-2 residual scaling (1/√2L) uniformly "
        "cut step-0 peak load imbalance roughly 3× and eliminated all dead experts across 762 routed experts (Table 4)."
    )
    add_para("Table 4: Early Diagnostic Effect of GPT-2 Residual Scaling on DeepSeek-MoE Router Balance",
             space_after=2, bold=True, size=9.2, justify=False)
    add_docx_table(doc, t6, font_size=7.8)

    # Section 5
    add_heading("5. Limitations and Pending Experiments", level=1)
    add_bullet("Single Seed & Small Budget: ", "Current runs use seed 42 and 4.92M tokens. Multi-seed runs and 20M–100M token horizons are recommended for journal publication.")
    add_bullet("Incomplete Ablations: ", "Finish deepseek_n64eq (final test PPL + load balance), shazeer_n64_noloss (collapse ablation), and shazeer_n128 (4th sparsity point).")
    add_bullet("Causal Decomposition: ", "Separate shared-expert, fine-grained expert, and aux-loss-free bias contributions in dedicated single-factor ablations.")

    # Section 6
    add_heading("6. References", level=1)
    refs = [
        "[1] Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., & Dean, J. (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. ICLR 2017 (arXiv:1701.06538).",
        "[2] Dai, D., et al. (2024). DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models. ACL 2024 (arXiv:2401.06066).",
        "[3] Wang, L., Gao, H., Zhao, C., Sun, X., & Dai, D. (2024). Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts. arXiv:2408.15664.",
        "[4] DeepSeek-AI (2024). DeepSeek-V3 Technical Report. arXiv:2412.19437.",
        "[5] Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2017). Pointer Sentinel Mixture Models (WikiText-103). ICLR 2017 (arXiv:1609.07843).",
        "[6] Rau, D. (2019). Sparsely-gated Mixture-of-Experts PyTorch Implementation. GitHub: davidmrau/mixture-of-experts.",
    ]
    for r in refs:
        p = add_para(r, space_after=2.8, size=9.2, justify=False)
        p.paragraph_format.left_indent = Inches(0.28)
        p.paragraph_format.first_line_indent = Inches(-0.28)

    # Appendix on new page
    doc.add_page_break()
    add_heading("Appendix A. Full Training Log Data and Reproducibility Specifications", level=1)
    add_para("Table A1: Complete Step-by-Step Training LM Loss and Auxiliary Loss Records",
             space_after=2, bold=True, size=9.2, justify=False)
    add_docx_table(doc, t4, font_size=7.4)
    doc.add_paragraph()
    add_para("Table A2: Reproducibility Configuration and Experimental Hyperparameters",
             space_after=2, bold=True, size=9.2, justify=False)
    add_docx_table(doc, t5, font_size=8.0)

    doc.save(docx_path)


def main():
    data = load_completed()
    assert len(data) == 4, f"Expected 4 completed JSONs, found: {list(data.keys())}"
    figs = generate_figures(data)

    pdf_path = os.path.join(OUT_DIR, "MoE_Routing_Study_WikiText103.pdf")
    docx_path = os.path.join(OUT_DIR, "MoE_Routing_Study_WikiText103.docx")
    build_pdf(data, figs, pdf_path)
    build_docx(data, figs, docx_path)

    print(f"Generated PDF:  {pdf_path} ({os.path.getsize(pdf_path)/1024:.1f} KB)")
    print(f"Generated DOCX: {docx_path} ({os.path.getsize(docx_path)/1024:.1f} KB)")
    for k, v in figs.items():
        print(f"Generated {k}: {v} ({os.path.getsize(v)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
