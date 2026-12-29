"""Aggregate multi-seed experiment JSONs into mean +/- std, paired t-test, and LaTeX table rows."""

import argparse
import glob
import json
import math
import os
import re
from collections import defaultdict
import numpy as np


def paired_ttest_p(x, y):
    """Exact two-sided paired t-test using normal/Student approximation (no scipy needed)."""
    d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    n = len(d)
    if n < 2:
        return float("nan"), float("nan")
    std = d.std(ddof=1)
    if std == 0:
        return 0.0, 0.0 if d.mean() != 0 else 1.0
    t_stat = d.mean() / (std / math.sqrt(n))
    # Two-sided normal-approx p-value (for small n, use scipy if available)
    try:
        from scipy import stats
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    except ImportError:
        p_val = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
    return float(t_stat), p_val


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default=os.path.join(os.path.dirname(__file__), "results"))
    parser.add_argument("--baseline", type=str, default="dense_matched")
    args = parser.parse_args()

    groups = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(args.results_dir, "*.json"))):
        with open(path) as f:
            r = json.load(f)
        # Strip trailing _seed<N> to group across seeds
        base = re.sub(r"_seed\d+$", "", r["name"])
        groups[base].append(r)

    if not groups:
        print("No result JSONs found.")
        return

    print("\n### Multi-Seed Aggregated Summary\n")
    print("| Variant | Seeds (n) | Test PPL (mean ± std) | Test Loss (mean ± std) | Max/Mean Load | Dead Exp. | Δ vs Baseline (p-value) |")
    print("|---|---:|---:|---:|---:|---:|---:|")

    base_map = {}
    if args.baseline in groups:
        for r in groups[args.baseline]:
            base_map[r["args"].get("seed", 42)] = r["test_ppl"]

    for name in sorted(groups.keys()):
        runs = groups[name]
        ppls = np.array([r["test_ppl"] for r in runs], dtype=np.float64)
        losses = np.array([r["test_loss"] for r in runs], dtype=np.float64)
        n = len(runs)
        ppl_str = f"{ppls.mean():.2f}" if n == 1 else f"{ppls.mean():.2f} ± {ppls.std(ddof=1):.2f}"
        loss_str = f"{losses.mean():.4f}" if n == 1 else f"{losses.mean():.4f} ± {losses.std(ddof=1):.4f}"

        mms = [r["routing_summary"]["max_mean_load_ratio"] for r in runs if r.get("routing_summary")]
        deads = [r["routing_summary"]["dead_expert_frac"] * 100 for r in runs if r.get("routing_summary")]
        mm_str = f"{np.mean(mms):.2f}x" if mms else "—"
        dead_str = f"{np.mean(deads):.1f}%" if deads else "—"

        # Paired comparison against baseline on shared seeds
        paired_x, paired_y = [], []
        for r in runs:
            s = r["args"].get("seed", 42)
            if s in base_map and name != args.baseline:
                paired_x.append(r["test_ppl"])
                paired_y.append(base_map[s])
        if len(paired_x) >= 2:
            delta = np.mean(np.array(paired_x) - np.array(paired_y))
            _, pval = paired_ttest_p(paired_x, paired_y)
            cmp_str = f"{delta:+.2f} (p={pval:.4f})"
        elif len(paired_x) == 1:
            cmp_str = f"{paired_x[0] - paired_y[0]:+.2f} (n=1)"
        else:
            cmp_str = "baseline" if name == args.baseline else "—"

        print(f"| `{name}` | {n} | **{ppl_str}** | {loss_str} | {mm_str} | {dead_str} | {cmp_str} |")


if __name__ == "__main__":
    main()

