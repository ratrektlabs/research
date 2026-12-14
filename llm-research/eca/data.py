import numpy as np

def step_row(row: np.ndarray, rule: int) -> np.ndarray:
    """Apply one elementary-CA step with cyclic boundaries."""
    r64 = row.astype(np.int64)
    left = np.roll(r64, 1)
    right = np.roll(r64, -1)
    idx = (left << 2) | (r64 << 1) | right
    return np.right_shift(int(rule), idx).astype(np.uint8) & np.uint8(1)

def spacetime(rule: int, init_row: np.ndarray, H: int) -> np.ndarray:
    """Full (H, W) spacetime diagram. Row 0 is init_row."""
    rows = np.empty((H, init_row.shape[0]), dtype=np.uint8)
    rows[0] = init_row
    for t in range(1, H):
        rows[t] = step_row(rows[t - 1], rule)
    return rows

def mirror(rule: int) -> int:
    """Left-right reflection: neighbourhood (l,c,r) maps to (r,c,l)."""
    out = 0
    for i in range(8):
        l, c, r = (i >> 2) & 1, (i >> 1) & 1, i & 1
        j = (r << 2) | (c << 1) | l
        out |= ((rule >> i) & 1) << j
    return out

def complement(rule: int) -> int:
    """0/1 conjugation: f'(x) = 1 - f(1-x), and flipping all three
    neighbourhood bits maps index i to 7-i."""
    out = 0
    for i in range(8):
        out |= (1 - ((rule >> (7 - i)) & 1)) << i
    return out

def orbit(rule: int) -> frozenset:
    """Closure of {rule} under mirror and complement (at most 4 elements)."""
    s = {rule}
    for _ in range(3):
        s = s | {mirror(r) for r in s} | {complement(r) for r in s}
    return frozenset(s)

def equivalence_classes() -> list:
    seen, classes = set(), []
    for rule in range(256):
        if rule in seen:
            continue
        o = orbit(rule)
        seen |= o
        classes.append(o)
    return classes

def _ordered_train_classes(seed: int, n_train_classes: int):
    """The deterministic, seeded permutation shared by `rule_split` and
    `rule_subset`, so a subset of training classes is always a prefix of the
    exact same ordering the full split uses -- never a second, potentially
    divergent, random draw."""
    classes = equivalence_classes()
    perm = np.random.default_rng(seed).permutation(len(classes))
    train_cls = [classes[i] for i in perm[:n_train_classes]]
    held_cls = [classes[i] for i in perm[n_train_classes:]]
    return train_cls, held_cls

def rule_split(seed: int = 0, n_train_classes: int = 70):
    """Partition the 88 equivalence classes, then expand to member rules."""
    train_cls, held_cls = _ordered_train_classes(seed, n_train_classes)
    train = sorted(set().union(*train_cls))
    held = sorted(set().union(*held_cls))
    return train, held

def rule_subset(seed: int, n_train_classes: int, subset: int):
    """Rules belonging to the first `subset` training classes, in the same
    deterministic order `rule_split` uses. `subset <= 0` returns the full
    training rule set (no-op). Used by the positive control: training on
    fewer classes than the full 70 should generalise worse to held-out
    rules, which is the known-correct, clearly-positive gap the pilot's
    instrument must be able to detect."""
    train_cls, _ = _ordered_train_classes(seed, n_train_classes)
    chosen = train_cls[:subset] if subset > 0 else train_cls
    return sorted(set().union(*chosen)) if chosen else []

def sample_batch(rng, rules, cfg):
    """Fresh initial conditions and uniformly drawn rules. Infinite data."""
    B = cfg.batch_size
    rule_ids = rng.choice(np.asarray(rules, dtype=np.int64), size=B)
    init = rng.integers(0, 2, size=(B, cfg.W)).astype(np.uint8)
    grids = np.stack([spacetime(int(rule_ids[b]), init[b], cfg.H) for b in range(B)])
    tokens = grids.reshape(B, cfg.T).astype(np.int64)
    return tokens, rule_ids
