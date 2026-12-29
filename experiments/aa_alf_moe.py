"""Anisotropy-Adaptive Auxiliary-Loss-Free Load Balancing (AA-ALF) MoE Layer.

Standalone module (keeps upstream/running moe_layers.py untouched).
Implements:
  - Proposition 1 diagnostic telemetry: live cosine-to-centroid anisotropy (rho),
    token-varying score dispersion (sigma_tok), and static expert offset (sigma_exp).
  - AA-ALF update rule (Algorithm 1 in paper):
      gamma_{l,t} = kappa * sigma_tok(s_{l,t})
      L_hat_{l}   = ema * L_hat_{l} + (1 - ema) * L_{l,t}
      b_{l,i}    <- b_{l,i} + gamma_{l,t} * clip((mean(L_hat) - L_hat_i) / mean(L_hat), -1, 1)
      b_{l}      <- b_{l} - mean(b_{l})
    Strictly zero auxiliary loss (L_aux = 0), zero autograd on biases, unbiased top-k weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_layers import BatchedExperts, cv_squared


class AAALFMoE(nn.Module):
    """DeepSeek-style MoE with Anisotropy-Adaptive Auxiliary-Loss-Free Balancing."""

    def __init__(
        self,
        d_model: int,
        num_routed_experts: int,
        d_routed_hidden: int,
        k_routed: int,
        num_shared_experts: int = 1,
        d_shared_hidden: int = 256,
        kappa: float = 0.05,
        ema_decay: float = 0.9,
        gamma_min: float = 1e-5,
        gamma_max: float = 2e-2,
        act: str = "silu",
        dropout: float = 0.0,
        routed_scaling_factor: float = 1.0,
    ):
        super().__init__()
        assert k_routed <= num_routed_experts
        self.d_model = d_model
        self.num_experts = num_routed_experts
        self.d_routed_hidden = d_routed_hidden
        self.k = k_routed
        self.kappa = kappa
        self.ema_decay = ema_decay
        self.gamma_min = gamma_min
        self.gamma_max = gamma_max
        self.act = act
        self.routed_scaling_factor = routed_scaling_factor

        if num_shared_experts > 0 and d_shared_hidden > 0:
            total_s = num_shared_experts * d_shared_hidden
            self.shared_fc1 = nn.Linear(d_model, total_s, bias=False)
            self.shared_fc2 = nn.Linear(total_s, d_model, bias=False)
            nn.init.normal_(self.shared_fc1.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.shared_fc2.weight, mean=0.0, std=0.02)
        else:
            self.shared_fc1 = None
            self.shared_fc2 = None

        self.experts = BatchedExperts(num_routed_experts, d_model, d_routed_hidden, act=act)
        self.w_gate = nn.Parameter(torch.empty(d_model, num_routed_experts))
        nn.init.normal_(self.w_gate, mean=0.0, std=0.02)

        self.register_buffer("expert_bias", torch.zeros(num_routed_experts, dtype=torch.float32))
        self.register_buffer("load_ema", torch.zeros(num_routed_experts, dtype=torch.float32))
        self.register_buffer("pending_load", torch.zeros(num_routed_experts, dtype=torch.float32), persistent=False)
        self._ema_initialized = False
        self._has_pending_load = False
        self._last_sigma_tok = 0.02
        self._last_rho = 0.0

        self.drop = nn.Dropout(dropout)
        self.register_buffer("accum_load", torch.zeros(num_routed_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("accum_imp", torch.zeros(num_routed_experts, dtype=torch.float32), persistent=False)
        self.accum_steps = 0

    def _activate(self, h: torch.Tensor) -> torch.Tensor:
        if self.act == "relu":
            return F.relu(h)
        if self.act == "gelu":
            return F.gelu(h)
        return F.silu(h)

    def forward(self, x: torch.Tensor):
        orig_shape = x.shape
        xf = x.reshape(-1, orig_shape[-1])

        if self.shared_fc1 is not None:
            shared_out = self.shared_fc2(self._activate(self.shared_fc1(xf)))
        else:
            shared_out = 0.0

        raw_logits = xf.float() @ self.w_gate.float()
        scores = torch.sigmoid(raw_logits)
        scores_for_choice = scores + self.expert_bias.unsqueeze(0)

        _, top_k_idx = torch.topk(scores_for_choice, self.k, dim=-1)
        top_k_scores = torch.gather(scores, 1, top_k_idx)
        top_k_gates = (top_k_scores / (top_k_scores.sum(dim=-1, keepdim=True) + 1e-12)) * self.routed_scaling_factor

        with torch.no_grad():
            hard_load = torch.bincount(top_k_idx.reshape(-1), minlength=self.num_experts).float()
            imp_vec = torch.zeros(self.num_experts, device=x.device, dtype=torch.float32)
            imp_vec.scatter_add_(0, top_k_idx.reshape(-1), top_k_gates.reshape(-1))
            if self.training:
                # Live geometry telemetry for Algorithm 1 (zero autograd cost)
                self._last_sigma_tok = float(scores.std(dim=0).mean().item())
                h_f = xf.float()
                centroid = h_f.mean(dim=0, keepdim=True)
                self._last_rho = float(F.cosine_similarity(h_f, centroid, dim=-1).mean().item())
                self.pending_load += hard_load
                self._has_pending_load = True
                self.accum_load += hard_load
                self.accum_imp += imp_vec
                self.accum_steps += 1

        routed_out = self.experts.forward_sparse(xf, top_k_idx, top_k_gates)
        y = self.drop(routed_out + shared_out).reshape(orig_shape)

        zero_loss = x.new_zeros((), dtype=torch.float32)
        stats = {
            "hard_load": hard_load.detach(),
            "importance": imp_vec.detach(),
            "cv_imp": cv_squared(imp_vec).detach(),
            "cv_load": cv_squared(hard_load).detach(),
            "rho": self._last_rho,
            "sigma_tok": self._last_sigma_tok,
        }
        return y, zero_loss, stats

    @torch.no_grad()
    def update_balance_bias(self):
        """Algorithm 1: Anisotropy-Adaptive Auxiliary-Loss-Free Bias Update."""
        if not self._has_pending_load:
            return
        load = self.pending_load
        if not self._ema_initialized:
            self.load_ema.copy_(load)
            self._ema_initialized = True
        else:
            self.load_ema.mul_(self.ema_decay).add_(load, alpha=1.0 - self.ema_decay)

        mean_load = self.load_ema.mean()
        rel_err = ((mean_load - self.load_ema) / (mean_load + 1e-6)).clamp(-1.0, 1.0)
        # Scale step size dynamically by live token-varying score dispersion
        gamma_eff = max(self.gamma_min, min(self.gamma_max, self.kappa * self._last_sigma_tok))
        self.expert_bias.add_(gamma_eff * rel_err)
        self.expert_bias.sub_(self.expert_bias.mean())
        self.pending_load.zero_()
        self._has_pending_load = False

    def reset_telemetry(self):
        self.accum_load.zero_()
        self.accum_imp.zero_()
        self.accum_steps = 0

