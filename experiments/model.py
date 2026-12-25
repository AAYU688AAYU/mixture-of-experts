"""Decoder-only Transformer-MoE language model (RMSNorm + RoPE + SDPA)."""

import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_layers import DenseFFN, ShazeerNoisyTopKMoE, DeepSeekMoE


@dataclass
class ModelConfig:
    vocab_size: int = 50304          # GPT-2 50257 padded to multiple of 64
    seq_len: int = 256
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    dropout: float = 0.0
    # Routing variant: "dense" | "shazeer" | "deepseek"
    routing: str = "shazeer"
    moe_layers: str = "all"          # "all" | "every2"
    act: str = "silu"                # keep identical across variants for fair ablation
    # Dense FFN hidden dim
    d_ff_dense: int = 1024
    # Shazeer (2017) params
    num_experts: int = 64
    d_expert: int = 512
    top_k: int = 2
    w_importance: float = 0.1
    w_load: float = 0.1
    noisy_gating: bool = True
    # DeepSeek-MoE / V3 params
    num_shared_experts: int = 1
    d_shared_hidden: int = 256
    num_routed_experts: int = 127
    d_routed_hidden: int = 256
    k_routed: int = 3
    bias_update_speed: float = 1e-3
    use_bias_balancing: bool = True
    routed_scaling_factor: float = 1.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope(seq_len: int, head_dim: int, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(seq_len).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    T = x.size(2)
    c = cos[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

        nn.init.normal_(self.qkv.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        y = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


def build_ffn(cfg: ModelConfig, layer_idx: int) -> nn.Module:
    use_moe = (cfg.moe_layers == "all") or (layer_idx % 2 == 1)
    if cfg.routing == "dense" or not use_moe:
        return DenseFFN(cfg.d_model, cfg.d_ff_dense, act=cfg.act, dropout=cfg.dropout)
    if cfg.routing == "shazeer":
        return ShazeerNoisyTopKMoE(
            d_model=cfg.d_model,
            num_experts=cfg.num_experts,
            d_hidden=cfg.d_expert,
            k=cfg.top_k,
            w_importance=cfg.w_importance,
            w_load=cfg.w_load,
            noisy_gating=cfg.noisy_gating,
            act=cfg.act,
            dropout=cfg.dropout,
        )
    if cfg.routing == "deepseek":
        return DeepSeekMoE(
            d_model=cfg.d_model,
            num_routed_experts=cfg.num_routed_experts,
            d_routed_hidden=cfg.d_routed_hidden,
            k_routed=cfg.k_routed,
            num_shared_experts=cfg.num_shared_experts,
            d_shared_hidden=cfg.d_shared_hidden,
            bias_update_speed=cfg.bias_update_speed,
            act=cfg.act,
            dropout=cfg.dropout,
            use_bias_balancing=cfg.use_bias_balancing,
            routed_scaling_factor=cfg.routed_scaling_factor,
        )
    raise ValueError(f"Unknown routing: {cfg.routing}")


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = build_ffn(cfg, layer_idx)
        self.is_moe = isinstance(self.ffn, (ShazeerNoisyTopKMoE, DeepSeekMoE))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        x = x + self.attn(self.norm1(x), cos, sin)
        ffn_out, aux_loss, stats = self.ffn(self.norm2(x))
        x = x + ffn_out
        return x, aux_loss, stats


class TransformerMoE(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList([TransformerBlock(cfg, i) for i in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        cos, sin = precompute_rope(cfg.seq_len, cfg.d_model // cfg.n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # Standard GPT-2 residual projection scaling applied uniformly to all variants
        resid_scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)
        with torch.no_grad():
            for blk in self.blocks:
                blk.attn.proj.weight.mul_(resid_scale)
                if isinstance(blk.ffn, DenseFFN):
                    blk.ffn.fc2.weight.mul_(resid_scale)
                elif isinstance(blk.ffn, ShazeerNoisyTopKMoE):
                    blk.ffn.experts.w2.mul_(resid_scale)
                elif isinstance(blk.ffn, DeepSeekMoE):
                    blk.ffn.experts.w2.mul_(resid_scale)
                    if blk.ffn.shared_fc2 is not None:
                        blk.ffn.shared_fc2.weight.mul_(resid_scale)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        x = self.tok_emb(idx)
        total_aux = x.new_zeros((), dtype=torch.float32)
        layer_stats = []
        n_moe = 0
        for blk in self.blocks:
            x, aux, stats = blk(x, self.rope_cos, self.rope_sin)
            if blk.is_moe:
                total_aux = total_aux + aux
                layer_stats.append(stats)
                n_moe += 1

        if n_moe > 0:
            total_aux = total_aux / n_moe

        x = self.norm_f(x)
        logits = self.lm_head(x)

        lm_loss = None
        if targets is not None:
            lm_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, lm_loss, total_aux, layer_stats

    def update_balance_biases(self):
        for blk in self.blocks:
            if blk.is_moe:
                blk.ffn.update_balance_bias()

    def reset_telemetry(self):
        for blk in self.blocks:
            if blk.is_moe:
                blk.ffn.reset_telemetry()

    def get_routing_summary(self):
        """Aggregate routing balance metrics accumulated during training/eval."""
        cv_imps, cv_loads, max_means, dead_fracs, entropies = [], [], [], [], []
        per_layer_loads = []
        for blk in self.blocks:
            if not blk.is_moe:
                continue
            ffn = blk.ffn
            if ffn.accum_steps == 0:
                continue
            load = ffn.accum_load.cpu().float()
            imp = ffn.accum_imp.cpu().float()
            n_exp = load.numel()
            mean_load = load.mean().item()
            if mean_load > 0:
                cv_loads.append((load.std(unbiased=False) / (load.mean() + 1e-10)).pow(2).item())
                cv_imps.append((imp.std(unbiased=False) / (imp.mean() + 1e-10)).pow(2).item())
                max_means.append((load.max() / (load.mean() + 1e-10)).item())
                dead_fracs.append((load == 0).float().mean().item())
                p = load / (load.sum() + 1e-12)
                ent = -(p * torch.log(p + 1e-12)).sum().item()
                entropies.append(ent / math.log(max(n_exp, 2)))  # normalized in [0, 1]
                per_layer_loads.append((load / (load.sum() + 1e-12)).tolist())

        if not cv_loads:
            return {}
        return {
            "cv_importance": sum(cv_imps) / len(cv_imps),
            "cv_load": sum(cv_loads) / len(cv_loads),
            "max_mean_load_ratio": sum(max_means) / len(max_means),
            "dead_expert_frac": sum(dead_fracs) / len(dead_fracs),
            "norm_entropy": sum(entropies) / len(entropies),
            "layer0_load_dist": per_layer_loads[0],
        }

    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        # Active parameters per token (exact)
        active = self.tok_emb.weight.numel() + self.norm_f.weight.numel()
        non_emb_total = total - self.tok_emb.weight.numel()
        for blk in self.blocks:
            active += sum(p.numel() for p in blk.norm1.parameters())
            active += sum(p.numel() for p in blk.attn.parameters())
            active += sum(p.numel() for p in blk.norm2.parameters())
            if isinstance(blk.ffn, DenseFFN):
                active += sum(p.numel() for p in blk.ffn.parameters())
            elif isinstance(blk.ffn, ShazeerNoisyTopKMoE):
                # Gate + noise matrices + k active experts
                active += blk.ffn.w_gate.numel() + blk.ffn.w_noise.numel()
                active += blk.ffn.k * 2 * blk.ffn.d_model * blk.ffn.d_hidden
            elif isinstance(blk.ffn, DeepSeekMoE):
                active += blk.ffn.w_gate.numel()
                if blk.ffn.shared_fc1 is not None:
                    active += blk.ffn.shared_fc1.weight.numel() + blk.ffn.shared_fc2.weight.numel()
                active += blk.ffn.k * 2 * blk.ffn.d_model * blk.ffn.d_routed_hidden
        return {
            "total_params": total,
            "active_params": active,
            "non_emb_total_params": non_emb_total,
        }

