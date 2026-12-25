"""Run the full Transformer-MoE routing comparison suite on WikiText-103."""

import argparse
import os
import subprocess
import sys


def run_cmd(cmd):
    print("\n" + "=" * 80)
    print("RUNNING:", " ".join(cmd))
    print("=" * 80, flush=True)
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--eval-interval", type=int, default=150)
    parser.add_argument("--eval-batches", type=int, default=30)
    parser.add_argument("--test-batches", type=int, default=34)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bias-update-speed", type=float, default=5e-3)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    train_py = os.path.join(here, "train.py")
    results_dir = os.path.join(here, "results")
    py = sys.executable

    common = [
        "--device", args.device,
        "--dtype", args.dtype,
        "--d-model", str(args.d_model),
        "--n-layers", str(args.n_layers),
        "--n-heads", str(args.n_heads),
        "--seq-len", str(args.seq_len),
        "--batch-size", str(args.batch_size),
        "--grad-accum", str(args.grad_accum),
        "--max-steps", str(args.max_steps),
        "--eval-interval", str(args.eval_interval),
        "--eval-batches", str(args.eval_batches),
        "--test-batches", str(args.test_batches),
        "--lr", str(args.lr),
        "--min-lr", str(args.min_lr),
        "--warmup-steps", str(args.warmup_steps),
        "--seed", str(args.seed),
        "--act", "silu",
        "--log-interval", str(max(args.max_steps // 8, 1)),
    ]

    # Exact capacity matching:
    # Active FFN hidden dim = 1024 per layer
    # N=64 Shazeer: 64 * 512 = 32,768 total hidden, k=2 -> 1,024 active hidden
    # DeepSeek N=64-eq: 1 shared (256) + 127 routed (256) = 32,768 total hidden, 1 + 3 = 1,024 active hidden
    runs = {
        "dense_matched": [
            "--routing", "dense", "--d-ff-dense", "1024",
        ],
        "shazeer_n8": [
            "--routing", "shazeer", "--num-experts", "8", "--d-expert", "512",
            "--top-k", "2", "--w-importance", "0.1", "--w-load", "0.1",
        ],
        "shazeer_n32": [
            "--routing", "shazeer", "--num-experts", "32", "--d-expert", "512",
            "--top-k", "2", "--w-importance", "0.1", "--w-load", "0.1",
        ],
        "shazeer_n64": [
            "--routing", "shazeer", "--num-experts", "64", "--d-expert", "512",
            "--top-k", "2", "--w-importance", "0.1", "--w-load", "0.1",
        ],
        "shazeer_n128": [
            "--routing", "shazeer", "--num-experts", "128", "--d-expert", "512",
            "--top-k", "2", "--w-importance", "0.1", "--w-load", "0.1",
        ],
        "shazeer_n64_noloss": [
            "--routing", "shazeer", "--num-experts", "64", "--d-expert", "512",
            "--top-k", "2", "--w-importance", "0.0", "--w-load", "0.0",
        ],
        "deepseek_n64eq": [
            "--routing", "deepseek",
            "--num-shared-experts", "1", "--d-shared-hidden", "256",
            "--num-routed-experts", "127", "--d-routed-hidden", "256",
            "--k-routed", "3",
            "--bias-update-speed", str(args.bias_update_speed),
        ],
    }

    selected = args.only if args.only else list(runs.keys())
    for name in selected:
        if name not in runs:
            raise ValueError(f"Unknown run: {name}")
        out_json = os.path.join(results_dir, f"{name}.json")
        if args.skip_existing and os.path.exists(out_json):
            print(f"Skipping {name} (already exists at {out_json})")
            continue
        run_cmd([py, train_py, "--name", name] + common + runs[name])

    # Generate plots & markdown summary
    plot_py = os.path.join(here, "plot_results.py")
    run_cmd([py, plot_py])


if __name__ == "__main__":
    main()
