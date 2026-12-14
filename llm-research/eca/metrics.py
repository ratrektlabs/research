import math
import torch.nn.functional as F

def rollout_bits_per_token(logits, tokens, cfg, code_bits: float = 0.0):
    """Codelength of rows C..H-1 in bits/token, including the code charge.

    Arms 1 and 2 pass code_bits=0.0. Arm 3 pays its code at the uniform
    (conservative) rate, so its bottleneck is never free.
    """
    start = cfg.C * cfg.W
    lp = F.log_softmax(logits[:, start:], dim=-1)
    tgt = tokens[:, start:]
    nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)       # nats, (B, n)
    bits = nll.sum(dim=-1) / math.log(2)                       # bits per sequence
    return (bits + code_bits) / cfg.rollout_tokens

def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _linear(n_positions, d_in, d_out):
    return 2 * n_positions * d_in * d_out

def _transformer_block(n_positions, d):
    qkv_out = 4 * _linear(n_positions, d, d)                 # q, k, v, out
    mlp = _linear(n_positions, d, 4 * d) + _linear(n_positions, 4 * d, d)
    attn = 2 * (2 * n_positions * n_positions * d)           # scores + aggregation
    return qkv_out + mlp + attn

def _engine(n_positions, d, expand, n_steps):
    di = d * expand
    per_step = (_linear(n_positions, d, 3 * di)              # in_proj
                + _linear(n_positions, di, d)                # out_proj
                + _linear(n_positions, d, di)                # mlp up
                + _linear(n_positions, di, d))               # mlp down
    return n_steps * per_step

def forward_flops(cfg, arm: str) -> int:
    """Forward-pass FLOPs for one sequence. Elementwise ops ignored."""
    T, d = cfg.T, cfg.d_model
    total = cfg.n_layers * _transformer_block(T, d) + _linear(T, d, 2)
    if arm == "baseline":
        return total
    total += _engine(cfg.H, d, cfg.engine_expand, cfg.n_steps)
    if arm == "full":
        n_dims = (len(cfg.fsq_levels) if cfg.quantizer == "fsq" else cfg.n_code_dims)
        total += _transformer_block(cfg.context_tokens, d)   # ContextEncoder block
        if getattr(cfg, "encoder_pool", "mean") == "attention":
            ctx = cfg.context_tokens
            # single-query cross-attention pool: q/out on 1 position, k/v on
            # the context block; mirrors _transformer_block's attn costing
            # but non-square (1 x ctx) since it is not self-attention.
            total += _linear(1, d, d) + 2 * _linear(ctx, d, d)   # q, k, v proj
            total += 2 * (2 * 1 * ctx * d)                       # scores + aggregation
            total += _linear(1, d, d)                            # out_proj
        total += _linear(1, d, n_dims)                       # encoder proj (pooled first)
        total += _linear(1, n_dims, d)                       # code_proj
    return total

def flops_per_token(cfg, arm: str) -> float:
    return forward_flops(cfg, arm) / cfg.T
