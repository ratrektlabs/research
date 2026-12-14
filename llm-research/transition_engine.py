"""
transition_engine.py -- prototype of the "Generative Compression" architecture.

    x_{1:T}  --Encoder(causal, stride r)-->  z_{1:S}
             --Quantizer(VQ-EMA + STE)   -->  c_{1:S}  (discrete, K symbols)
             --TransitionEngine(weight-tied, N steps) --> h_{1:S}
                   |                                        |
                   |-- prior head: p_psi(c_{s+1} | c_{<=s})  (the RATE model)
                   `-- Expander(causal decoder): p_theta(x | c, x_<)  (the DISTORTION model)

Objective is a rate-distortion / two-part-MDL code:

    L = L_dist + lambda * L_rate + beta * L_commit

    total codelength per token = L_dist + L_rate     <-- THE metric.
    Compare it, at equal parameter count, against a plain autoregressive LM.
    Note: because the encoder is a hard argmax there are no bits-back, so
    L_dist + L_rate >= the codelength a direct model of p(x) would achieve at
    equal capacity. Gains must come from parameter efficiency, not from
    information theory. See the writeup.

Causality / why the two-part code is valid:
    code c_s is produced from tokens in chunk s and earlier. The decoder for a
    token in chunk s is conditioned on c_{<=s}. That is legal because the codes
    are transmitted FIRST (priced by p_psi), then the tokens are transmitted
    conditioned on them. The concatenation is a valid prefix code for x.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- bottleneck

class CausalChunkEncoder(nn.Module):
    """Tokens -> one continuous latent per chunk of r tokens. Causal."""

    def __init__(self, vocab, d, r, n_conv=3):
        super().__init__()
        self.r = r
        self.emb = nn.Embedding(vocab, d)
        self.convs = nn.ModuleList(nn.Conv1d(d, d, 3) for _ in range(n_conv))
        self.norms = nn.ModuleList(nn.GroupNorm(1, d) for _ in range(n_conv))
        self.pool = nn.Conv1d(d, d, r, stride=r)

    def forward(self, x):                       # (B, T)
        h = self.emb(x).transpose(1, 2)         # (B, d, T)
        for conv, norm in zip(self.convs, self.norms):
            h = h + F.silu(norm(conv(F.pad(h, (2, 0)))))   # left-pad => causal
        return self.pool(h).transpose(1, 2)     # (B, S, d), S = T // r


class VectorQuantizerEMA(nn.Module):
    """VQ-VAE quantizer, EMA codebook, straight-through, dead-code restart.

    FSQ (Mentzer et al. 2023) is a drop-in replacement that removes the codebook
    entirely and cannot collapse; prefer it if you see perplexity crater.
    """

    def __init__(self, K, d, decay=0.99, eps=1e-5, commit=0.25):
        super().__init__()
        self.K, self.d, self.decay, self.eps, self.commit = K, d, decay, eps, commit
        emb = torch.randn(K, d) * 0.02
        self.register_buffer("embed", emb)
        self.register_buffer("embed_avg", emb.clone())
        self.register_buffer("cluster_size", torch.zeros(K))

    def forward(self, z):                       # (B, S, d)
        flat = z.reshape(-1, self.d)
        fd = flat.detach()
        d2 = (fd.pow(2).sum(1, keepdim=True)
              - 2 * fd @ self.embed.t()
              + self.embed.pow(2).sum(1))
        idx = d2.argmin(1)
        zq = self.embed[idx].view_as(z)

        if self.training:
            with torch.no_grad():
                onehot = F.one_hot(idx, self.K).to(fd.dtype)
                self.cluster_size.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
                self.embed_avg.mul_(self.decay).add_(onehot.t() @ fd, alpha=1 - self.decay)
                n = self.cluster_size.sum()
                cs = (self.cluster_size + self.eps) / (n + self.K * self.eps) * n
                self.embed.copy_(self.embed_avg / cs.unsqueeze(1))
                dead = self.cluster_size < 1e-2
                if dead.any():
                    pick = torch.randint(0, fd.size(0), (int(dead.sum()),), device=fd.device)
                    self.embed[dead] = fd[pick]
                    self.embed_avg[dead] = fd[pick]
                    self.cluster_size[dead] = 1.0

        commit = self.commit * F.mse_loss(z, zq.detach())
        zq = z + (zq - z).detach()                          # straight-through
        p = torch.bincount(idx, minlength=self.K).float()
        p = p / p.sum()
        perplexity = torch.exp(-(p * (p + 1e-10).log()).sum())
        return zq, idx.view(z.shape[:-1]), commit, perplexity


# ---------------------------------------------------- the transition operator

class SelectiveRecurrentCell(nn.Module):
    """ONE weight-tied block: input-dependent diagonal linear recurrence
    (Mamba-flavoured, selective) over the sequence, then a gated MLP.

    The sequential scan below is O(S) python-loop -- correct but slow. Replace
    with an associative parallel scan for real training runs.
    """

    def __init__(self, d, expand=2):
        super().__init__()
        di = d * expand
        self.di = di
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 3 * di)     # -> b, gate, decay_logit
        self.out_proj = nn.Linear(di, d)
        self.mlp = nn.Sequential(nn.Linear(d, di), nn.SiLU(), nn.Linear(di, d))

    def forward(self, u):                       # (B, S, d)
        b, g, a_logit = self.in_proj(self.n1(u)).chunk(3, dim=-1)
        a = torch.sigmoid(a_logit)              # per-token, per-channel decay
        b = (1 - a) * b                         # normalised input gain
        h = u.new_zeros(u.size(0), self.di)
        out = []
        for s in range(u.size(1)):
            h = a[:, s] * h + b[:, s]
            out.append(h)
        y = torch.stack(out, 1) * F.silu(g)
        u = u + self.out_proj(y)
        return u + self.mlp(self.n2(u))


class TransitionEngine(nn.Module):
    """Applies the SAME cell N times. This is the parameter lock.

    mode="unrolled": backprop through all N steps (stable, N x memory).
    mode="deq":      N-1 steps under no_grad + 1 step with grad. This is the
                     phantom / 1-step gradient (Geng et al. 2021) -- O(1) memory,
                     an approximation to the implicit-function-theorem gradient.
                     Cheap way to get DEQ behaviour without a root solver.
    """

    def __init__(self, d, n_steps=8, mode="unrolled", expand=2):
        super().__init__()
        self.cell = SelectiveRecurrentCell(d, expand)       # <- single copy
        self.n_steps, self.mode = n_steps, mode
        self.step_emb = nn.Parameter(torch.zeros(n_steps, d))   # n_steps*d params

    def forward(self, u):
        if self.mode == "deq":
            with torch.no_grad():
                for i in range(self.n_steps - 1):
                    u = self.cell(u + self.step_emb[i])
            u = self.cell(u.detach() + self.step_emb[-1])
        else:
            for i in range(self.n_steps):
                u = self.cell(u + self.step_emb[i])
        return u


# ------------------------------------------------------------------ expander

class CausalBlock(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, h, mask):
        a = self.n1(h)
        h = h + self.attn(a, a, a, attn_mask=mask, need_weights=False)[0]
        return h + self.mlp(self.n2(h))


class Expander(nn.Module):
    """p_theta(x_t | x_<t, c_<=chunk(t)). Small causal decoder, code-conditioned."""

    def __init__(self, vocab, d, r, n_layers=2, n_heads=4, max_T=4096):
        super().__init__()
        self.r = r
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_T, d)
        self.blocks = nn.ModuleList(CausalBlock(d, n_heads) for _ in range(n_layers))
        self.nf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, x_in, cond):              # (B, T), (B, S, d)
        B, T = x_in.shape
        c = cond.repeat_interleave(self.r, dim=1)[:, :T]     # broadcast chunk code
        pos = torch.arange(T, device=x_in.device)
        h = self.emb(x_in) + self.pos(pos)[None] + c
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x_in.device), 1)
        for blk in self.blocks:
            h = blk(h, mask)
        return self.head(self.nf(h))


# -------------------------------------------------------------- the whole rig

class GenerativeCompressor(nn.Module):
    def __init__(self, vocab, d=256, r=8, K=512, n_steps=8, mode="unrolled",
                 dec_layers=2, dec_heads=4, commit=0.25, bos=0):
        super().__init__()
        self.r, self.bos = r, bos
        self.encoder = CausalChunkEncoder(vocab, d, r)
        self.quant = VectorQuantizerEMA(K, d, commit=commit)
        self.engine = TransitionEngine(d, n_steps, mode)
        self.prior_head = nn.Linear(d, K)       # p_psi(c_{s+1} | c_{<=s})
        self.expander = Expander(vocab, d, r, dec_layers, dec_heads)

    def forward(self, x, lam=1.0):              # x: (B, T), T % r == 0
        B, T = x.shape
        z = self.encoder(x)                                  # (B, S, d)
        zq, idx, commit, ppl = self.quant(z)                 # (B, S, d), (B, S)

        h = self.engine(zq)                                  # weight-tied N steps

        # RATE: h_s predicts c_{s+1}. First code is priced at log K (uniform).
        logits_c = self.prior_head(h[:, :-1])                # (B, S-1, K)
        rate_nats = F.cross_entropy(
            logits_c.reshape(-1, logits_c.size(-1)), idx[:, 1:].reshape(-1))
        S = idx.size(1)
        rate_per_chunk = (rate_nats * (S - 1) + math.log(self.quant.K)) / S
        rate_per_token = rate_per_chunk / self.r

        # DISTORTION: decode tokens given codes + causal prefix.
        x_in = torch.cat([x.new_full((B, 1), self.bos), x[:, :-1]], dim=1)
        logits_x = self.expander(x_in, zq + h)
        dist_nats = F.cross_entropy(
            logits_x.reshape(-1, logits_x.size(-1)), x.reshape(-1))

        loss = dist_nats + lam * rate_per_token + commit
        bpt = (dist_nats + rate_per_token) / math.log(2)      # <-- THE metric
        return {
            "loss": loss, "distortion": dist_nats, "rate": rate_per_token,
            "commit": commit, "perplexity": ppl,
            "bits_per_token": bpt, "codes": idx,
        }

    def param_report(self):
        g = lambda m: sum(p.numel() for p in m.parameters())
        return {
            "encoder": g(self.encoder),
            "codebook": self.quant.embed.numel(),
            "engine (WEIGHT-TIED, x%d steps)" % self.engine.n_steps: g(self.engine),
            "prior_head": g(self.prior_head),
            "expander": g(self.expander),
            "total_trainable": g(self),
        }


if __name__ == "__main__":
    torch.manual_seed(0)
    V, B, T, R = 256, 8, 64, 8
    m = GenerativeCompressor(V, d=128, r=R, K=256, n_steps=6, mode="unrolled")

    for k, v in m.param_report().items():
        print(f"  {k:44s} {v:>10,}")

    # Learnable toy task: a periodic sequence. A low-MDL "law" exists, so the
    # weight-tied operator should find it and bits/token should crash.
    base = torch.randint(0, V, (R,))
    x = base.repeat(T // R).unsqueeze(0).expand(B, T).contiguous()

    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    print("\n step |    loss |  distort |    rate |  bits/tok | cb_ppl")
    for step in range(301):
        out = m(x, lam=1.0)
        opt.zero_grad(); out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 50 == 0:
            print(f" {step:4d} | {out['loss']:7.4f} | {out['distortion']:8.4f} | "
                  f"{out['rate']:7.4f} | {out['bits_per_token']:9.4f} | "
                  f"{out['perplexity']:6.2f}")
