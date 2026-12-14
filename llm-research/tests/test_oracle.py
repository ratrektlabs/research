import math
import numpy as np
from eca.config import ExpConfig
from eca.data import spacetime, sample_batch
from eca.oracle import oracle_bits_per_token, neighbourhoods_seen, RULE_TABLE

def test_rule_table_matches_bit_extraction():
    assert RULE_TABLE.shape == (256, 8)
    for r in (0, 30, 90, 110, 255):
        for i in range(8):
            assert RULE_TABLE[r, i] == ((r >> i) & 1)

def test_single_scored_cell_costs_exactly_one_bit():
    """W=1, H=2, C=1: nothing has been observed, so the 256 rules split
    exactly 128/128 on the queried neighbourhood -> p=0.5 -> 1 bit."""
    cfg = ExpConfig(W=1, H=2, C=1)
    init = np.zeros(1, dtype=np.uint8)
    tokens = spacetime(30, init, 2).reshape(1, 2).astype(np.int64)
    assert oracle_bits_per_token(tokens, cfg)[0] == 1.0

def test_second_cell_is_free_once_the_bit_is_pinned():
    """W=1, H=3, C=1 from an all-zero start: cell 1 costs 1 bit and pins
    rule bit 0; cell 2 queries the same neighbourhood so costs 0.
    Total 1 bit over 2 scored cells = 0.5 bits/token."""
    cfg = ExpConfig(W=1, H=3, C=1)
    init = np.zeros(1, dtype=np.uint8)
    tokens = spacetime(0, init, 3).reshape(1, 3).astype(np.int64)
    assert abs(oracle_bits_per_token(tokens, cfg)[0] - 0.5) < 1e-9

def test_zero_bits_once_all_neighbourhoods_observed():
    cfg = ExpConfig(W=64, H=12, C=6, batch_size=8)
    rng = np.random.default_rng(0)
    tokens, _ = sample_batch(rng, [30, 110, 90, 45], cfg)
    grids = tokens.reshape(-1, cfg.H, cfg.W)
    bits = oracle_bits_per_token(tokens, cfg)
    for b in range(tokens.shape[0]):
        if len(neighbourhoods_seen(grids[b], cfg.C)) == 8:
            assert bits[b] == 0.0, "fully determined rule must cost nothing"

def test_nontrivial_case_matches_brute_force_telescoped_identity():
    """W=3, H=5, C=2: derive the expected bits/token independently, by
    brute-force enumerating all 256 rules and using the telescoped identity

        bits/token = log2(N_context / N_full) / (W*(H-C))

    where N_context is the count of rules consistent with the context rows
    (0..C-1) and N_full is the count consistent with the entire grid. This
    holds because at every scored cell p = N_after/N_before, so
    -log2(p) = log2(N_before/N_after) telescopes across all scored cells.
    This enumeration is independent of oracle.py's sequential/vectorised
    implementation -- it re-derives consistency from scratch using plain
    Python loops and explicit bit-index math, not RULE_TABLE or
    _neighbourhood_indices."""
    cfg = ExpConfig(W=3, H=5, C=2)
    rng = np.random.default_rng(1)
    init = rng.integers(0, 2, size=cfg.W).astype(np.uint8)
    grid = spacetime(30, init, cfg.H)
    tokens = grid.reshape(1, cfg.T).astype(np.int64)

    def n_consistent_rules(upto_row):
        count = 0
        for rule in range(256):
            ok = True
            for t in range(1, upto_row):
                row = grid[t - 1]
                for j in range(cfg.W):
                    l, c, r = row[(j - 1) % cfg.W], row[j], row[(j + 1) % cfg.W]
                    idx = (int(l) << 2) | (int(c) << 1) | int(r)
                    if ((rule >> idx) & 1) != grid[t, j]:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                count += 1
        return count

    n_context = n_consistent_rules(cfg.C)
    n_full = n_consistent_rules(cfg.H)
    expected = math.log2(n_context / n_full) / (cfg.W * (cfg.H - cfg.C))
    assert expected > 0.01, "test fixture must exercise a nontrivial case"

    bits = oracle_bits_per_token(tokens, cfg)[0]
    assert abs(bits - expected) < 1e-9

def test_oracle_is_never_negative_and_never_above_one():
    """The true ceiling is log2(256)/(W*(H-C)) = 8/(W*(H-C)) bits/token: the
    total scored cost telescopes to at most 8 bits (identifying one rule out
    of 256), so a bound of 1.0 is loose by ~42x at this cfg."""
    cfg = ExpConfig(W=24, H=20, C=6, batch_size=8)
    rng = np.random.default_rng(3)
    tokens, _ = sample_batch(rng, list(range(256)), cfg)
    bits = oracle_bits_per_token(tokens, cfg)
    ceiling = 8.0 / (cfg.W * (cfg.H - cfg.C))
    assert (bits >= 0).all() and (bits <= ceiling + 1e-9).all()
