"""Reproducible training & evaluation script for Transformer-MoE experiments on WikiText-103."""

import argparse
import json
import math
import os
import random
import time
import numpy as np
import torch

from model import ModelConfig, TransformerMoE


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class MemmapBatcher:
    """Random contiguous sequence batcher over uint16 token files."""

    def __init__(self, path: str, seq_len: int, device: torch.device, seed: int = 42):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.device = device
        self.rng = np.random.default_rng(seed)

    def get_batch(self, batch_size: int):
        max_start = len(self.data) - self.seq_len - 1
        ix = self.rng.integers(0, max_start, size=batch_size)
        x = np.stack([self.data[i : i + self.seq_len].astype(np.int64) for i in ix])
        y = np.stack([self.data[i + 1 : i + 1 + self.seq_len].astype(np.int64) for i in ix])
        return torch.from_numpy(x).to(self.device), torch.from_numpy(y).to(self.device)

    def get_sequential_batches(self, batch_size: int, max_batches: int = None):
        """Deterministic non-overlapping eval pass over split."""
        stride = batch_size * self.seq_len
        n_batches = (len(self.data) - 1) // stride
        if max_batches is not None:
            n_batches = min(n_batches, max_batches)
        for b in range(n_batches):
            base = b * stride
            xs, ys = [], []
            for i in range(batch_size):
                s = base + i * self.seq_len
                xs.append(self.data[s : s + self.seq_len].astype(np.int64))
                ys.append(self.data[s + 1 : s + 1 + self.seq_len].astype(np.int64))
            yield torch.from_numpy(np.stack(xs)).to(self.device), torch.from_numpy(np.stack(ys)).to(self.device)


def get_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(warmup_steps, 1)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def evaluate(model: TransformerMoE, batcher: MemmapBatcher, batch_size: int, max_batches: int, amp_dtype):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for x, y in batcher.get_sequential_batches(batch_size, max_batches=max_batches):
        if amp_dtype is not None:
            with torch.autocast(device_type=x.device.type, dtype=amp_dtype):
                _, lm_loss, _, _ = model(x, y)
        else:
            _, lm_loss, _, _ = model(x, y)
        n = y.numel()
        total_loss += lm_loss.item() * n
        total_tokens += n
    avg_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(min(avg_loss, 20.0))
    model.train()
    return avg_loss, ppl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default=os.path.join(os.path.dirname(__file__), "data", "wikitext103"))
    parser.add_argument("--out-dir", type=str, default=os.path.join(os.path.dirname(__file__), "results"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--seed", type=int, default=42)

    # Model architecture
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--routing", type=str, default="shazeer", choices=["dense", "shazeer", "deepseek"])
    parser.add_argument("--moe-layers", type=str, default="all", choices=["all", "every2"])
    parser.add_argument("--act", type=str, default="silu", choices=["relu", "gelu", "silu"])

    # Dense
    parser.add_argument("--d-ff-dense", type=int, default=1024)

    # Shazeer (2017)
    parser.add_argument("--num-experts", type=int, default=64)
    parser.add_argument("--d-expert", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--w-importance", type=float, default=0.1)
    parser.add_argument("--w-load", type=float, default=0.1)
    parser.add_argument("--no-noisy-gating", action="store_true")

    # DeepSeek-MoE / V3
    parser.add_argument("--num-shared-experts", type=int, default=1)
    parser.add_argument("--d-shared-hidden", type=int, default=256)
    parser.add_argument("--num-routed-experts", type=int, default=127)
    parser.add_argument("--d-routed-hidden", type=int, default=256)
    parser.add_argument("--k-routed", type=int, default=3)
    parser.add_argument("--bias-update-speed", type=float, default=1e-3)
    parser.add_argument("--no-bias-balancing", action="store_true")
    parser.add_argument("--routed-scaling-factor", type=float, default=1.0)

    # Training
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--test-batches", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--ckpt-dir", type=str, default=os.path.join(os.path.dirname(__file__), "checkpoints"))
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(args.seed)
    device = get_device(args.device)

    amp_dtype = None
    if args.dtype == "bf16" and device.type in ("cuda", "mps"):
        amp_dtype = torch.bfloat16
    elif args.dtype == "fp16" and device.type in ("cuda",):
        amp_dtype = torch.float16

    cfg = ModelConfig(
        seq_len=args.seq_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
        routing=args.routing,
        moe_layers=args.moe_layers,
        act=args.act,
        d_ff_dense=args.d_ff_dense,
        num_experts=args.num_experts,
        d_expert=args.d_expert,
        top_k=args.top_k,
        w_importance=args.w_importance,
        w_load=args.w_load,
        noisy_gating=not args.no_noisy_gating,
        num_shared_experts=args.num_shared_experts,
        d_shared_hidden=args.d_shared_hidden,
        num_routed_experts=args.num_routed_experts,
        d_routed_hidden=args.d_routed_hidden,
        k_routed=args.k_routed,
        bias_update_speed=args.bias_update_speed,
        use_bias_balancing=not args.no_bias_balancing,
        routed_scaling_factor=args.routed_scaling_factor,
    )

    model = TransformerMoE(cfg).to(device)
    pcounts = model.count_parameters()
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len

    print(
        f"=== Run: {args.name} | device={device} | amp={amp_dtype} | "
        f"routing={cfg.routing} | total={pcounts['total_params']/1e6:.2f}M | "
        f"active={pcounts['active_params']/1e6:.2f}M | tok/step={tokens_per_step:,} | "
        f"total_tokens={tokens_per_step * args.max_steps / 1e6:.2f}M ==="
    )

    # Separate weight decay: apply to 2D+ matrices (excluding gates/biases/norms)
    decay_params, nodecay_params = [], []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2 and "w_gate" not in name and "w_noise" not in name and "tok_emb" not in name:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    train_batcher = MemmapBatcher(os.path.join(args.data_dir, "train.bin"), args.seq_len, device, seed=args.seed)
    val_batcher = MemmapBatcher(os.path.join(args.data_dir, "val.bin"), args.seq_len, device, seed=1234)
    test_batcher = MemmapBatcher(os.path.join(args.data_dir, "test.bin"), args.seq_len, device, seed=5678)

    history = {
        "steps": [],
        "train_lm_loss": [],
        "train_aux_loss": [],
        "val_steps": [],
        "val_loss": [],
        "val_ppl": [],
    }

    t_start = time.time()
    t_log = t_start
    elapsed_prior = 0.0
    start_step = 0
    running_lm = 0.0
    running_aux = 0.0
    model.reset_telemetry()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(args.ckpt_dir, f"{args.name}.pt")
    if (not args.no_resume) and os.path.exists(ckpt_path):
        print(f"Resuming from checkpoint: {ckpt_path}", flush=True)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        history = ckpt["history"]
        elapsed_prior = ckpt.get("elapsed_sec", 0.0)
        if "train_rng_state" in ckpt:
            train_batcher.rng.bit_generator.state = ckpt["train_rng_state"]
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        for blk, tel in zip(model.blocks, ckpt.get("telemetry", [])):
            if blk.is_moe and tel is not None:
                blk.ffn.accum_load.copy_(tel["accum_load"].to(device))
                blk.ffn.accum_imp.copy_(tel["accum_imp"].to(device))
                blk.ffn.accum_steps = tel["accum_steps"]
        print(f"  Resumed at step {start_step}/{args.max_steps} (prior elapsed {elapsed_prior:.1f}s)", flush=True)

    model.train()

    for step in range(start_step, args.max_steps):
        lr = get_lr(step, args.max_steps, args.warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_lm = 0.0
        step_aux = 0.0

        for _ in range(args.grad_accum):
            x, y = train_batcher.get_batch(args.batch_size)
            if amp_dtype is not None:
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    _, lm_loss, aux_loss, _ = model(x, y)
            else:
                _, lm_loss, aux_loss, _ = model(x, y)
            loss = (lm_loss + aux_loss) / args.grad_accum
            loss.backward()
            step_lm += lm_loss.item() / args.grad_accum
            step_aux += aux_loss.item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        # Auxiliary-loss-free bias update (no-op for dense & shazeer)
        model.update_balance_biases()

        running_lm += step_lm
        running_aux += step_aux

        if (step + 1) % args.log_interval == 0 or step == 0:
            denom = 1 if step == 0 else args.log_interval
            avg_lm = running_lm / denom
            avg_aux = running_aux / denom
            dt = time.time() - t_log
            tok_s = (tokens_per_step * denom) / max(dt, 1e-6)
            if step > 0:
                running_lm = 0.0
                running_aux = 0.0
            else:
                running_lm = 0.0
                running_aux = 0.0
            t_log = time.time()
            history["steps"].append(step + 1)
            history["train_lm_loss"].append(round(avg_lm, 4))
            history["train_aux_loss"].append(round(avg_aux, 5))
            print(
                f"step {step+1:4d}/{args.max_steps} | lm={avg_lm:.4f} | aux={avg_aux:.5f} | "
                f"lr={lr:.2e} | {tok_s:,.0f} tok/s | elapsed={time.time()-t_start:.1f}s",
                flush=True,
            )

        if (step + 1) % args.eval_interval == 0 or (step + 1) == args.max_steps:
            if device.type == "mps":
                torch.mps.empty_cache()
            val_loss, val_ppl = evaluate(model, val_batcher, args.batch_size, args.eval_batches, amp_dtype)
            if device.type == "mps":
                torch.mps.empty_cache()
            history["val_steps"].append(step + 1)
            history["val_loss"].append(round(val_loss, 4))
            history["val_ppl"].append(round(val_ppl, 2))
            print(f"  [VAL] step {step+1:4d} | val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f}", flush=True)
            # Save resumable checkpoint (skip final step since we write JSON right after)
            if (step + 1) < args.max_steps:
                telemetry = []
                for blk in model.blocks:
                    if blk.is_moe:
                        telemetry.append({
                            "accum_load": blk.ffn.accum_load.detach().cpu(),
                            "accum_imp": blk.ffn.accum_imp.detach().cpu(),
                            "accum_steps": blk.ffn.accum_steps,
                        })
                    else:
                        telemetry.append(None)
                torch.save({
                    "step": step + 1,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "history": history,
                    "elapsed_sec": elapsed_prior + (time.time() - t_start),
                    "train_rng_state": train_batcher.rng.bit_generator.state,
                    "torch_rng_state": torch.get_rng_state(),
                    "telemetry": telemetry,
                }, ckpt_path)
                print(f"  [CKPT] saved {ckpt_path} at step {step+1}", flush=True)

    # Final routing telemetry from full training window
    routing_summary = model.get_routing_summary()

    # Final test evaluation (deterministic full pass up to test_batches)
    test_loss, test_ppl = evaluate(model, test_batcher, args.batch_size, args.test_batches, amp_dtype)
    total_time = elapsed_prior + (time.time() - t_start)
    print(
        f"==> DONE {args.name} | test_loss={test_loss:.4f} | test_ppl={test_ppl:.2f} | "
        f"time={total_time:.1f}s | max/mean_load={routing_summary.get('max_mean_load_ratio', 0):.2f} | "
        f"cv_load={routing_summary.get('cv_load', 0):.4f} | dead={routing_summary.get('dead_expert_frac', 0):.3f}",
        flush=True,
    )

    result = {
        "name": args.name,
        "args": vars(args),
        "params": pcounts,
        "tokens_trained": tokens_per_step * args.max_steps,
        "total_time_sec": round(total_time, 2),
        "avg_tok_per_sec": round((tokens_per_step * args.max_steps) / max(total_time, 1e-6), 1),
        "final_val_loss": history["val_loss"][-1],
        "final_val_ppl": history["val_ppl"][-1],
        "test_loss": round(test_loss, 4),
        "test_ppl": round(test_ppl, 2),
        "routing_summary": routing_summary,
        "history": history,
    }
    out_path = os.path.join(args.out_dir, f"{args.name}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved result to {out_path}", flush=True)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
        print(f"Cleaned up checkpoint {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()

