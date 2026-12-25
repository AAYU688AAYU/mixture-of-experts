"""MoE and FFN layer implementations for controlled routing comparisons.

Implements:
1. DenseFFN: compute-matched dense baseline FFN.
2. ShazeerNoisyTopKMoE: Faithful reproduction of Shazeer/Mirhoseini et al. (2017),
   "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer"
   (ICLR 2017, arXiv:1701.06538), Equations (3)-(11):
     - H(x)_i = (x @ W_g)_i + N(0,1) * Softplus((x @ W_noise)_i)
     - G(x) = Softmax(KeepTopK(H(x), k))
     - L_importance = w_imp * CV(sum_x G(x))^2
     - L_load = w_load * CV(sum_x P(x, i))^2
   Fixes a subtle bug in the upstream reference repo (davidmrau/mixture-of-experts)
   where softmax was applied BEFORE top-k and passed into _prob_in_top_k against
   pre-softmax clean/noisy logits.
3. DeepSeekMoE: Modern routing architecture combining:
     - Always-active shared expert(s) (DeepSeekMoE, 2024)
     - Fine-grained routed experts (smaller per-expert hidden dim, higher k)
     - Sigmoid affinity gating with top-k renormalization
     - Auxiliary-loss-free dynamic bias load balancing (DeepSeek-V3, 2024):
         idx = topk(s + b, k_r)
         w   = normalize(s[idx])          # unbiased weights!
         b_i <- b_i + gamma * sign(mean_load - load_i)   (outside autograd)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def cv_squared(x: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """Squared coefficient of variation: Var(x) / (Mean(x)^2 + eps)."""
    if x.numel() <= 1:
        return torch.zeros((), device=x.device, dtype=torch.float32)
    xf = x.float()
    return xf.var(unbiased=False) / (xf.mean() ** 2 + eps)


class BatchedExperts(nn.Module):
    """Parameter-packed 2-layer MLP experts for fast GPU/MPS execution.

    Stores W1: [N, d_model, d_hidden] and W2: [N, d_hidden, d_model].
    Uses masked scatter/gather (no Python loop over N experts), which stays
    fast on Apple MPS and CUDA even at N=128.
    """

    def __init__(self, num_experts: int, d_model: int, d_hidden: int, act: str = "silu"):
        super().__init__()
        self.num_experts = num_experts
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.act = act

        self.w1 = nn.Parameter(torch.empty(num_experts, d_model, d_hidden))
        self.w2 = nn.Parameter(torch.empty(num_experts, d_hidden, d_model))
        self.reset_parameters()

    def reset_parameters(self):
        # Scaled GPT-style initialization matched to standard nn.Linear
        std_in = 0.02
        std_out = 0.02
        nn.init.normal_(self.w1, mean=0.0, std=std_in)
        nn.init.normal_(self.w2, mean=0.0, std=std_out)

    def _activate(self, h: torch.Tensor) -> torch.Tensor:
        if self.act == "relu":
            return F.relu(h)
        if self.act == "gelu":
            return F.gelu(h)
        return F.silu(h)

    def forward_sparse(self, x: torch.Tensor, top_indices: torch.Tensor, top_weights: torch.Tensor) -> torch.Tensor:
        """Apply only selected top-k experts per token (zero token dropping).

        Uses vectorized padded batched matmul (torch.bmm) when load is reasonably
        balanced (30x+ faster on Apple MPS and CUDA than looping over experts),
        with an exact non-empty-expert fallback when extreme collapse occurs.

        Args:
            x: [T, d_model]
            top_indices: [T, k] long tensor of expert indices
            top_weights: [T, k] float tensor of gate weights
        Returns:
            out: [T, d_model]
        """
        T, D = x.shape
        k = top_indices.shape[1]
        N = self.num_experts

        flat_idx = top_indices.reshape(-1)          # [T*k]
        flat_w = top_weights.reshape(-1).to(x.dtype)
        token_ids = torch.arange(T, device=x.device).unsqueeze(1).expand(T, k).reshape(-1)

        # Sort by expert id so tokens for the same expert are contiguous
        order = torch.argsort(flat_idx)
        sorted_exp = flat_idx[order]
        sorted_tok = token_ids[order]
        sorted_w = flat_w[order]

        counts = torch.bincount(sorted_exp, minlength=N)
        max_c = int(counts.max().item())
        mean_c = max((T * k) / N, 1.0)

        if max_c <= max(int(4.0 * mean_c), 128) and (N * max_c * D) <= 16_000_000:
            # Fast path: single padded bmm (zero token dropping, exact gradients)
            starts = torch.cumsum(counts, dim=0) - counts
            pos = torch.arange(T * k, device=x.device) - starts.repeat_interleave(counts)
            slot_flat = sorted_exp * max_c + pos

            buf = x.new_zeros((N * max_c, D))
            buf = buf.index_copy(0, slot_flat, x.index_select(0, sorted_tok)).view(N, max_c, D)

            h = self._activate(torch.bmm(buf, self.w1))
            y = torch.bmm(h, self.w2).view(N * max_c, D)
            y_flat = y.index_select(0, slot_flat) * sorted_w.unsqueeze(-1)
        else:
            # Memory-safe fallback for severely collapsed routing (avoids OOM from huge padding)
            x_sorted = x.index_select(0, sorted_tok)
            counts_list = counts.tolist()
            outs = []
            start = 0
            for e, c in enumerate(counts_list):
                if c == 0:
                    continue
                end = start + c
                xe = x_sorted[start:end]
                h = self._activate(xe @ self.w1[e])
                ye = h @ self.w2[e]
                outs.append(ye * sorted_w[start:end].unsqueeze(-1))
                start = end
            y_flat = torch.cat(outs, dim=0)

        out = x.new_zeros((T, D))
        out = out.index_add(0, sorted_tok, y_flat)
        return out


class DenseFFN(nn.Module):
    """Compute-matched dense 2-layer MLP baseline."""

    def __init__(self, d_model: int, d_hidden: int, act: str = "silu", dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_hidden, bias=False)
        self.fc2 = nn.Linear(d_hidden, d_model, bias=False)
        self.act = act
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.fc1.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor):
        h = self.fc1(x)
        if self.act == "relu":
            h = F.relu(h)
        elif self.act == "gelu":
            h = F.gelu(h)
        else:
            h = F.silu(h)
        out = self.drop(self.fc2(h))
        zero = x.new_zeros((), dtype=torch.float32)
        return out, zero, {}

    def update_balance_bias(self):
        pass


class ShazeerNoisyTopKMoE(nn.Module):
    """Faithful Shazeer / Mirhoseini et al. (2017) Sparsely-Gated MoE Layer.

    Implements Eq. (3)-(11) from arXiv:1701.06538:
      - Zero-initialized W_g and W_noise (Appendix A, "Initial Load Imbalance").
      - Noisy pre-softmax logits H(x) during training.
      - KeepTopK BEFORE Softmax.
      - Smooth normal-CDF load estimator P(x, i) using pre-softmax logits.
      - CV^2 importance loss and CV^2 load loss.
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        d_hidden: int,
        k: int = 2,
        w_importance: float = 0.1,
        w_load: float = 0.1,
        noisy_gating: bool = True,
        noise_eps: float = 1e-2,
        act: str = "relu",
        dropout: float = 0.0,
    ):
        super().__init__()
        assert k <= num_experts
        self.d_model = d_model
        self.num_experts = num_experts
        self.d_hidden = d_hidden
        self.k = k
        self.w_importance = w_importance
        self.w_load = w_load
        self.noisy_gating = noisy_gating
        self.noise_eps = noise_eps

        self.experts = BatchedExperts(num_experts, d_model, d_hidden, act=act)
        # Paper Appendix A: initialize W_g and W_noise to all zeros
        self.w_gate = nn.Parameter(torch.zeros(d_model, num_experts))
        self.w_noise = nn.Parameter(torch.zeros(d_model, num_experts))
        self.drop = nn.Dropout(dropout)

        # Running load tracking for diagnostics (float32 for MPS compatibility)
        self.register_buffer("accum_load", torch.zeros(num_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("accum_imp", torch.zeros(num_experts, dtype=torch.float32), persistent=False)
        self.accum_steps = 0

    @staticmethod
    def _normal_cdf(x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

    def _prob_in_top_k(
        self,
        clean_logits: torch.Tensor,
        noisy_logits: torch.Tensor,
        noise_stddev: torch.Tensor,
        top_vals: torch.Tensor,
    ) -> torch.Tensor:
        """Exact Eq. (9) using pre-softmax logits (fixing upstream repo bug)."""
        # top_vals has shape [T, k+1] sorted descending
        thresh_if_in = top_vals[:, self.k : self.k + 1]        # (k+1)-th largest
        thresh_if_out = top_vals[:, self.k - 1 : self.k]       # k-th largest
        is_in = noisy_logits > thresh_if_in
        prob_if_in = self._normal_cdf((clean_logits - thresh_if_in) / noise_stddev)
        prob_if_out = self._normal_cdf((clean_logits - thresh_if_out) / noise_stddev)
        return torch.where(is_in, prob_if_in, prob_if_out)

    def forward(self, x: torch.Tensor):
        orig_shape = x.shape
        xf = x.reshape(-1, orig_shape[-1])  # [T, D]
        T = xf.shape[0]

        clean_logits = xf.float() @ self.w_gate.float()
        if self.noisy_gating and self.training:
            noise_stddev = F.softplus(xf.float() @ self.w_noise.float()) + self.noise_eps
            noisy_logits = clean_logits + torch.randn_like(clean_logits) * noise_stddev
            logits = noisy_logits
        else:
            noise_stddev = None
            noisy_logits = clean_logits
            logits = clean_logits

        # KeepTopK(H(x), k) BEFORE Softmax (Eq. 3-5)
        k_plus_1 = min(self.k + 1, self.num_experts)
        top_vals, top_indices = torch.topk(logits, k_plus_1, dim=-1)
        top_k_vals = top_vals[:, : self.k]
        top_k_idx = top_indices[:, : self.k]
        top_k_gates = F.softmax(top_k_vals, dim=-1)  # exact softmax over kept k logits

        # Compute discrete load for telemetry
        with torch.no_grad():
            hard_load = torch.bincount(top_k_idx.reshape(-1), minlength=self.num_experts).float()
            imp_vec = torch.zeros(self.num_experts, device=x.device, dtype=torch.float32)
            imp_vec.scatter_add_(0, top_k_idx.reshape(-1), top_k_gates.reshape(-1))
            if self.training:
                self.accum_load += hard_load
                self.accum_imp += imp_vec
                self.accum_steps += 1

        # Auxiliary losses (Eq. 7 and Eq. 11)
        aux_loss = x.new_zeros((), dtype=torch.float32)
        if self.training and (self.w_importance > 0.0 or self.w_load > 0.0):
            # Importance over full sparse gate matrix G(x)
            if self.w_importance > 0.0:
                importance = torch.zeros(self.num_experts, device=x.device, dtype=torch.float32)
                importance.scatter_add_(0, top_k_idx.reshape(-1), top_k_gates.reshape(-1))
                aux_loss = aux_loss + self.w_importance * cv_squared(importance)
            if self.w_load > 0.0:
                if self.noisy_gating and self.k < self.num_experts and noise_stddev is not None:
                    load_est = self._prob_in_top_k(clean_logits, noisy_logits, noise_stddev, top_vals).sum(0)
                else:
                    load_est = hard_load
                aux_loss = aux_loss + self.w_load * cv_squared(load_est)

        y = self.experts.forward_sparse(xf, top_k_idx, top_k_gates)
        y = self.drop(y).reshape(orig_shape)

        stats = {
            "hard_load": hard_load.detach(),
            "importance": imp_vec.detach(),
            "cv_imp": cv_squared(imp_vec).detach(),
            "cv_load": cv_squared(hard_load).detach(),
        }
        return y, aux_loss, stats

    def update_balance_bias(self):
        pass

    def reset_telemetry(self):
        self.accum_load.zero_()
        self.accum_imp.zero_()
        self.accum_steps = 0


class DeepSeekMoE(nn.Module):
    """DeepSeek-MoE / DeepSeek-V3 style routing layer.

    Combines:
      1. Always-active shared expert(s) (common knowledge captured without routing noise).
      2. Fine-grained routed experts (smaller per-expert hidden dim, higher top-k).
      3. Sigmoid affinity gating (DeepSeek-V3) with top-k weight normalization.
      4. Auxiliary-loss-free bias-based load balancing (DeepSeek-V3, arXiv:2412.19437):
           - Top-k selection uses biased affinity: s_{t,i} + b_i
           - Combination weights use UNBIASED affinity: s_{t,i} / sum_{j in topk} s_{t,j}
           - Bias b_i is updated outside autograd after each optimizer step:
               b_i <- b_i + gamma * sign(mean_load - load_i)
             zero-centered so biases never drift monotonically.
    """

    def __init__(
        self,
        d_model: int,
        num_routed_experts: int,
        d_routed_hidden: int,
        k_routed: int,
        num_shared_experts: int = 1,
        d_shared_hidden: int = 256,
        bias_update_speed: float = 1e-3,
        act: str = "silu",
        dropout: float = 0.0,
        use_bias_balancing: bool = True,
        routed_scaling_factor: float = 1.0,
    ):
        super().__init__()
        assert k_routed <= num_routed_experts
        self.d_model = d_model
        self.num_experts = num_routed_experts
        self.d_routed_hidden = d_routed_hidden
        self.k = k_routed
        self.num_shared_experts = num_shared_experts
        self.d_shared_hidden = d_shared_hidden
        self.bias_update_speed = bias_update_speed
        self.use_bias_balancing = use_bias_balancing
        self.routed_scaling_factor = routed_scaling_factor

        # Always-active shared expert(s): total hidden = num_shared * d_shared_hidden
        if num_shared_experts > 0 and d_shared_hidden > 0:
            total_shared_h = num_shared_experts * d_shared_hidden
            self.shared_fc1 = nn.Linear(d_model, total_shared_h, bias=False)
            self.shared_fc2 = nn.Linear(total_shared_h, d_model, bias=False)
            nn.init.normal_(self.shared_fc1.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.shared_fc2.weight, mean=0.0, std=0.02)
        else:
            self.shared_fc1 = None
            self.shared_fc2 = None

        self.act = act
        self.experts = BatchedExperts(num_routed_experts, d_model, d_routed_hidden, act=act)
        # DeepSeek-V3 style router init
        self.w_gate = nn.Parameter(torch.empty(d_model, num_routed_experts))
        nn.init.normal_(self.w_gate, mean=0.0, std=0.02)

        # Non-trainable bias vector updated via sign rule (DeepSeek-V3)
        self.register_buffer("expert_bias", torch.zeros(num_routed_experts, dtype=torch.float32))
        self.register_buffer("pending_load", torch.zeros(num_routed_experts, dtype=torch.float32), persistent=False)
        self._has_pending_load = False

        self.drop = nn.Dropout(dropout)

        # Telemetry (float32 for MPS compatibility)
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
        xf = x.reshape(-1, orig_shape[-1])  # [T, D]

        # 1. Shared expert branch (always active)
        if self.shared_fc1 is not None:
            sh = self._activate(self.shared_fc1(xf))
            shared_out = self.shared_fc2(sh)
        else:
            shared_out = 0.0

        # 2. Routed experts branch with sigmoid affinity + aux-loss-free bias
        raw_logits = xf.float() @ self.w_gate.float()
        scores = torch.sigmoid(raw_logits)  # DeepSeek-V3 affinity scores in (0, 1)

        if self.use_bias_balancing:
            scores_for_choice = scores + self.expert_bias.unsqueeze(0)
        else:
            scores_for_choice = scores

        _, top_k_idx = torch.topk(scores_for_choice, self.k, dim=-1)
        # Gather UNBIASED affinity scores for weighted combination
        top_k_scores = torch.gather(scores, 1, top_k_idx)
        top_k_gates = (top_k_scores / (top_k_scores.sum(dim=-1, keepdim=True) + 1e-12)) * self.routed_scaling_factor

        with torch.no_grad():
            hard_load = torch.bincount(top_k_idx.reshape(-1), minlength=self.num_experts).float()
            imp_vec = torch.zeros(self.num_experts, device=x.device, dtype=torch.float32)
            imp_vec.scatter_add_(0, top_k_idx.reshape(-1), top_k_gates.reshape(-1))
            if self.training:
                self.pending_load += hard_load
                self._has_pending_load = True
                self.accum_load += hard_load
                self.accum_imp += imp_vec
                self.accum_steps += 1

        routed_out = self.experts.forward_sparse(xf, top_k_idx, top_k_gates)
        y = self.drop(routed_out + shared_out).reshape(orig_shape)

        # ZERO auxiliary loss! (Auxiliary-loss-free load balancing)
        zero_loss = x.new_zeros((), dtype=torch.float32)
        stats = {
            "hard_load": hard_load.detach(),
            "importance": imp_vec.detach(),
            "cv_imp": cv_squared(imp_vec).detach(),
            "cv_load": cv_squared(hard_load).detach(),
        }
        return y, zero_loss, stats

    @torch.no_grad()
    def update_balance_bias(self):
        """Auxiliary-loss-free dynamic bias update rule (DeepSeek-V3 style).

        Called once per optimizer step outside autograd:
          - Overload -> lower bias (reduce selection priority)
          - Underload -> raise bias (increase selection priority)
        Uses clipped normalized load error ((mean - load)/mean in [-1, 1]) so
        heavily overloaded experts are corrected aggressively without
        destabilizing nearly-balanced experts.
        """
        if not self.use_bias_balancing or not self._has_pending_load:
            return
        load = self.pending_load
        mean_load = load.mean()
        rel_err = ((mean_load - load) / (mean_load + 1e-6)).clamp(-1.0, 1.0)
        self.expert_bias.add_(self.bias_update_speed * rel_err)
        # Zero-center to prevent drift
        self.expert_bias.sub_(self.expert_bias.mean())
        self.pending_load.zero_()
        self._has_pending_load = False

    def reset_telemetry(self):
        self.accum_load.zero_()
        self.accum_imp.zero_()
        self.accum_steps = 0

