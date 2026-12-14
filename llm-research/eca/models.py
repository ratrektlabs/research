import torch
import torch.nn as nn

from eca.engine import TransitionEngine
from eca.quantizers import make_quantizer

BOS = 2   # input vocabulary is {0, 1, BOS}; output vocabulary is {0, 1}


class CausalBlock(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, h, mask):
        a = self.n1(h)
        h = h + self.attn(a, a, a, attn_mask=mask, need_weights=False)[0]
        return h + self.mlp(self.n2(h))


class Expander(nn.Module):
    """Causal next-cell predictor over the flattened token stream.

    Shared by every arm. The ONLY structural difference between arms is what,
    if anything, is passed as `cond`.
    """

    def __init__(self, cfg, n_layers: int):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.tok = nn.Embedding(3, d)
        self.row_pos = nn.Embedding(cfg.H, d)
        self.col_pos = nn.Embedding(cfg.W, d)
        self.blocks = nn.ModuleList(CausalBlock(d, cfg.n_heads) for _ in range(n_layers))
        self.nf = nn.LayerNorm(d)
        self.head = nn.Linear(d, 2, bias=False)

    def forward(self, tokens, cond=None):
        B, T = tokens.shape
        W = self.cfg.W
        x_in = torch.cat([tokens.new_full((B, 1), BOS), tokens[:, :-1]], dim=1)
        pos = torch.arange(T, device=tokens.device)
        h = self.tok(x_in) + self.row_pos(pos // W)[None] + self.col_pos(pos % W)[None]
        if cond is not None:
            h = h + cond
        mask = torch.triu(torch.full((T, T), float("-inf"), device=tokens.device), 1)
        for blk in self.blocks:
            h = blk(h, mask)
        return self.head(self.nf(h))


class BaselineModel(nn.Module):
    """Arm 1: a plain causal transformer. No bottleneck, no weight tying."""

    code_bits = 0.0

    def __init__(self, cfg):
        super().__init__()
        self.expander = Expander(cfg, n_layers=cfg.n_layers)

    def forward(self, tokens):
        return self.expander(tokens, cond=None)


class ContextEncoder(nn.Module):
    """Reads the C x W context grid and mean-pools to a single vector.

    Pooling is deliberate: the rule is a global, time-invariant property of the
    sequence, so the code must not be positional. Non-causal is fine here --
    the context window is fully observed before any scored row.
    """

    def __init__(self, cfg, n_dims: int):
        super().__init__()
        self.cfg = cfg
        self.pool = getattr(cfg, "encoder_pool", "mean")
        assert self.pool in ("mean", "attention"), f"unknown encoder_pool {self.pool!r}"
        d = cfg.d_model
        self.cell_emb = nn.Embedding(2, d)
        self.row_pos = nn.Embedding(cfg.C, d)
        self.col_pos = nn.Embedding(cfg.W, d)
        self.block = CausalBlock(d, cfg.n_heads)
        self.nf = nn.LayerNorm(d)
        self.proj = nn.Linear(d, n_dims)
        if self.pool == "attention":
            # Collapse-diagnosis hypothesis 4 remedy: a single learned query
            # attends over the (post-block) context representations instead
            # of averaging them, so positions can be weighted by content
            # rather than washed out into a permutation-invariant summary.
            self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.pool_attn = nn.MultiheadAttention(d, cfg.n_heads, batch_first=True)

    def forward(self, ctx_tokens):
        B, L = ctx_tokens.shape
        W = self.cfg.W
        pos = torch.arange(L, device=ctx_tokens.device)
        h = (self.cell_emb(ctx_tokens)
             + self.row_pos(pos // W)[None]
             + self.col_pos(pos % W)[None])
        h = self.block(h, mask=None)          # non-causal over the context window
        h = self.nf(h)
        if self.pool == "attention":
            q = self.query.expand(B, -1, -1)
            pooled = self.pool_attn(q, h, h, need_weights=False)[0].squeeze(1)
        else:
            pooled = h.mean(dim=1)
        return self.proj(pooled)


class TransitionModel(nn.Module):
    """Arm 3 when use_code=True, Arm 2 (ablation) when use_code=False.

    One class with one flag, so the ablation cannot drift away from the
    full model in any respect other than the code path.
    """

    def __init__(self, cfg, use_code: bool):
        super().__init__()
        self.cfg = cfg
        self.use_code = use_code
        self.code_scale = 1.0                 # test hook; always 1.0 in experiments
        d = cfg.d_model
        self.cell_emb = nn.Embedding(2, d)
        self.engine = TransitionEngine(d, cfg.n_steps, expand=cfg.engine_expand)
        self.expander = Expander(cfg, n_layers=cfg.n_layers)
        self.last_code_indices = None
        self.last_code_vec = None
        self.last_pre_quant_z = None

        if use_code:
            self.quantizer = make_quantizer(cfg)
            assert self.quantizer is not None, "arm 'full' requires a quantizer"
            self.encoder = ContextEncoder(cfg, self.quantizer.n_dims)
            self.code_proj = nn.Linear(self.quantizer.n_dims, d)
            self.code_bits = float(self.quantizer.n_bits)
        else:
            self.quantizer = None
            self.code_bits = 0.0

    def forward(self, tokens):
        B, T = tokens.shape
        cfg = self.cfg
        H, W, C = cfg.H, cfg.W, cfg.C
        d = cfg.d_model

        # mean-pooled representation of each row's actual cells
        rows = self.cell_emb(tokens).view(B, H, W, d).mean(dim=2)      # (B, H, d)

        if self.use_code:
            z = self.encoder(tokens[:, : C * W])
            code_vec, idx = self.quantizer(z)
            self.last_code_vec, self.last_code_indices = code_vec, idx
            self.last_pre_quant_z = z
            # Gate: the code enters only from row C-1, so it first reaches the
            # OUTPUT at row C -- the first scored row. Prevents backwards leak.
            gate = (torch.arange(H, device=tokens.device) >= (C - 1)).float()
            rows = rows + self.code_scale * gate[None, :, None] * self.code_proj(code_vec)[:, None, :]
        else:
            self.last_code_vec, self.last_code_indices = None, None

        h = self.engine(rows)                                          # (B, H, d)

        # engine state at row t conditions row t+1; row 0 gets nothing
        shifted = torch.cat([h.new_zeros(B, 1, d), h[:, :-1]], dim=1)  # (B, H, d)
        cond = shifted.repeat_interleave(W, dim=1)                     # (B, T, d)
        return self.expander(tokens, cond=cond)


def build_model(cfg):
    if cfg.arm == "baseline":
        return BaselineModel(cfg)
    if cfg.arm == "ablation":
        return TransitionModel(cfg, use_code=False)
    if cfg.arm == "full":
        return TransitionModel(cfg, use_code=True)
    raise ValueError(f"unknown arm {cfg.arm!r}")
