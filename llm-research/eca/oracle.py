import numpy as np

RULE_TABLE = np.array(
    [[(r >> i) & 1 for i in range(8)] for r in range(256)], dtype=np.uint8
)

def _neighbourhood_indices(prev_row: np.ndarray) -> np.ndarray:
    p = prev_row.astype(np.int64)
    return (np.roll(p, 1) << 2) | (p << 1) | np.roll(p, -1)

def neighbourhoods_seen(grid: np.ndarray, upto_row: int) -> set:
    """Distinct neighbourhood indices whose outcome is visible in rows 0..upto_row-1."""
    seen = set()
    for t in range(1, upto_row):
        seen |= set(_neighbourhood_indices(grid[t - 1]).tolist())
    return seen

def oracle_bits_per_token(tokens: np.ndarray, cfg) -> np.ndarray:
    """Exact Bayes-optimal codelength for rows C..H-1, in bits/token.

    Uniform prior over all 256 rules; the oracle is unaware of the
    train/held-out split and is the ceiling for both.
    """
    B = tokens.shape[0]
    grids = tokens.reshape(B, cfg.H, cfg.W)
    out = np.zeros(B, dtype=np.float64)
    for b in range(B):
        mask = np.ones(256, dtype=bool)
        total = 0.0
        g = grids[b]
        for t in range(1, cfg.H):
            idx = _neighbourhood_indices(g[t - 1])
            preds = RULE_TABLE[:, idx]                      # (256, W)
            for j in range(cfg.W):
                actual = int(g[t, j])
                n = int(mask.sum())
                assert n > 0, "grid is inconsistent with every ECA rule"
                p1 = float((preds[mask, j] == 1).sum()) / n
                p = p1 if actual == 1 else 1.0 - p1
                if t >= cfg.C:
                    total += -np.log2(max(p, 1e-12))
                mask = mask & (preds[:, j] == actual)
        out[b] = total / (cfg.W * (cfg.H - cfg.C))
    return out
