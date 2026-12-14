import numpy as np
from math import comb
from eca.data import step_row, spacetime

def test_rule90_reproduces_pascals_triangle_mod_2():
    """Rule 90 is next[i] = left XOR right. From a single 1 it generates
    Pascal's triangle mod 2 (the Sierpinski gasket)."""
    W, H, p = 64, 16, 32
    init = np.zeros(W, dtype=np.uint8)
    init[p] = 1
    st = spacetime(90, init, H)
    for t in range(H):
        expected = {(p - t + 2 * k) % W for k in range(t + 1) if comb(t, k) % 2 == 1}
        assert set(np.nonzero(st[t])[0].tolist()) == expected, f"row {t} mismatch"

def test_rule30_first_row_hand_verified():
    """Rule 30 from a single 1 produces exactly three live cells on row 1."""
    W, p = 32, 16
    init = np.zeros(W, dtype=np.uint8)
    init[p] = 1
    st = spacetime(30, init, 2)
    assert set(np.nonzero(st[1])[0].tolist()) == {p - 1, p, p + 1}

def test_rule0_and_rule255_are_constant():
    init = np.random.default_rng(0).integers(0, 2, 32, dtype=np.uint8)
    assert (spacetime(0, init, 5)[1:] == 0).all()
    assert (spacetime(255, init, 5)[1:] == 1).all()

def test_spacetime_shape_and_dtype():
    init = np.zeros(24, dtype=np.uint8)
    st = spacetime(110, init, 20)
    assert st.shape == (20, 24)
    assert st.dtype == np.uint8
    assert st[0].tolist() == init.tolist()

from eca.data import mirror, complement, orbit, equivalence_classes, rule_split, rule_subset

def test_mirror_and_complement_are_involutions():
    for r in range(256):
        assert mirror(mirror(r)) == r
        assert complement(complement(r)) == r

def test_known_mirror_pair():
    """Rule 30 and Rule 86 are mirror images -- the classic leak case."""
    assert mirror(30) == 86

def test_there_are_exactly_88_equivalence_classes():
    classes = equivalence_classes()
    assert len(classes) == 88
    assert sum(len(c) for c in classes) == 256
    assert set().union(*classes) == set(range(256))

def test_split_is_disjoint_and_orbit_closed():
    train, held = rule_split(seed=0, n_train_classes=70)
    assert set(train).isdisjoint(set(held))
    assert len(set(train) | set(held)) == 256
    # the real requirement: no held-out rule has ANY orbit member in training
    for r in held:
        assert orbit(r).isdisjoint(set(train)), f"rule {r} leaks via symmetry"

def test_split_is_deterministic():
    assert rule_split(seed=0, n_train_classes=70) == rule_split(seed=0, n_train_classes=70)
    assert rule_split(seed=0, n_train_classes=70) != rule_split(seed=1, n_train_classes=70)

def test_documented_per_seed_split_sizes():
    """Pins the exact measured evidence behind Critical A: seeds 0/1/2 give
    different train/held partitions (198/58, 206/50, 207/49 rules)."""
    assert [len(t) for t, h in (rule_split(s, 70) for s in (0, 1, 2))] == [198, 206, 207]
    assert [len(h) for t, h in (rule_split(s, 70) for s in (0, 1, 2))] == [58, 50, 49]

def test_rule_subset_is_a_prefix_of_rule_splits_own_ordering():
    """rule_subset must never be a second, independent random draw -- it
    must be a strict prefix of the same deterministic class ordering
    rule_split uses, so a positive-control run's training rules are a
    genuine subset of the full training set, not a different sample."""
    train, _ = rule_split(seed=0, n_train_classes=70)
    subset = rule_subset(seed=0, n_train_classes=70, subset=20)
    assert set(subset) <= set(train)
    assert 0 < len(subset) < len(train)

def test_rule_subset_grows_monotonically_and_reaches_full_train_set():
    train, _ = rule_split(seed=0, n_train_classes=70)
    small = set(rule_subset(0, 70, 5))
    big = set(rule_subset(0, 70, 20))
    full = set(rule_subset(0, 70, 70))
    assert small <= big <= full == set(train)

def test_rule_subset_zero_or_negative_returns_the_full_train_set():
    train, _ = rule_split(seed=0, n_train_classes=70)
    assert rule_subset(0, 70, 0) == train
    assert rule_subset(0, 70, -1) == train

def test_rule_subset_is_deterministic():
    assert rule_subset(0, 70, 20) == rule_subset(0, 70, 20)

from eca.config import ExpConfig
from eca.data import sample_batch

def test_batch_shapes_and_values():
    cfg = ExpConfig(batch_size=8)
    rng = np.random.default_rng(0)
    tokens, rule_ids = sample_batch(rng, [30, 90, 110], cfg)
    assert tokens.shape == (8, cfg.T)
    assert tokens.dtype == np.int64
    assert set(np.unique(tokens).tolist()) <= {0, 1}
    assert rule_ids.shape == (8,)
    assert set(rule_ids.tolist()) <= {30, 90, 110}

def test_batch_rows_actually_follow_their_rule():
    cfg = ExpConfig(batch_size=4)
    rng = np.random.default_rng(1)
    tokens, rule_ids = sample_batch(rng, [30, 110], cfg)
    grids = tokens.reshape(4, cfg.H, cfg.W).astype(np.uint8)
    for b in range(4):
        for t in range(1, cfg.H):
            expected = step_row(grids[b, t - 1], int(rule_ids[b]))
            assert (grids[b, t] == expected).all()

def test_batches_are_not_repeated():
    cfg = ExpConfig(batch_size=4)
    rng = np.random.default_rng(2)
    a, _ = sample_batch(rng, [30], cfg)
    b, _ = sample_batch(rng, [30], cfg)
    assert not (a == b).all(), "initial conditions must be resampled"
