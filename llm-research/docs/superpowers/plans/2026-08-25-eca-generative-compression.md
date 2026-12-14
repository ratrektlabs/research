# ECA Generative Compression Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the 4-arm experiment that tests whether a weight-tied transition operator over a factorised discrete base state infers and applies an unseen elementary-CA rule more efficiently than a plain transformer.

**Architecture:** A `eca/` package of small single-responsibility modules. Data and the Bayes oracle are pure numpy. Models are pure torch, all exposing an identical `forward(tokens) -> logits (B,T,2)` interface so the arms are directly comparable. A trainer runs one config; a sweep driver runs the grid to `results/results.jsonl`; a plot script renders the two Pareto fronts and the code-diagnostic matrix.

**Tech Stack:** Python 3, torch 2.13 (CPU only, no CUDA), numpy 2.5, matplotlib 3.11, pytest 9.1. **scipy and sklearn are NOT installed** — do not import them; the linear probe in Task 12 is implemented in torch.

**Spec:** `docs/superpowers/specs/2026-08-25-eca-generative-compression-design.md`

## Global Constraints

- CPU only. Never call `.cuda()`, never branch on `torch.cuda.is_available()`. Device is always `"cpu"`.
- No scipy, no sklearn, no tqdm, no einops. Standard library + torch + numpy + matplotlib only.
- All experiment dimensions come from `ExpConfig`. Never hardcode `W`, `H`, `C`, `d_model`, or step counts inside a module.
- **Fairness invariant:** every arm exposes exactly `forward(tokens: LongTensor (B,T)) -> logits: FloatTensor (B,T,2)` where `logits[:, t]` predicts `tokens[:, t]` from `tokens[:, :t]` only. No arm may receive a per-cell conditional-independence head. Any change to one arm's token interface must be applied to all.
- **Scoring region** is always rows `C..H-1`, i.e. token indices `C*W:`. Training loss covers all tokens; scoring never does.
- Default sizes from the spec: `W=24, H=20, C=6, T=480, rollout_tokens=336`.
- Every task ends with a commit. Commit messages use `feat:` / `test:` / `fix:` prefixes.

---

## File Structure

| File | Responsibility |
|---|---|
| `eca/config.py` | `ExpConfig` dataclass; the single source of every dimension |
| `eca/data.py` | ECA rule application, spacetime generation, equivalence classes, splits, batch sampling |
| `eca/oracle.py` | Exact Bayes-optimal predictor over the 256 rules (Arm 0) |
| `eca/quantizers.py` | `FSQ` (levels >= 3) and `BinaryQuantizer` (LFQ, exactly 1 bit/dim) |
| `eca/engine.py` | `SelectiveRecurrentCell`, `TransitionEngine` — the parameter lock |
| `eca/models.py` | `Expander`, `BaselineModel` (Arm 1), `TransitionModel` (Arms 2 and 3) |
| `eca/metrics.py` | rollout bits/token, analytic FLOP counter |
| `eca/diagnostics.py` | mutual-information matrix, torch linear probe, code usage |
| `eca/train.py` | single-run trainer, returns a metrics dict |
| `eca/sweep.py` | parameter-target solver, sweep grid, writes `results/results.jsonl` |
| `eca/timing.py` | the §11 timing gate — measures, reports, and stops |
| `eca/plot.py` | dual Pareto fronts, depth curve, MI matrix |
| `tests/test_*.py` | one test module per source module |

`transition_engine.py` at repo root is the original prototype. Task 7 migrates its two classes into `eca/engine.py`; the prototype file stays as-is for reference and is not imported by the package.

---

## Deviations from the spec (decided during planning, carried into the tasks)

Three implementation realities that change the spec's letter but not its intent. Each is called out again in the task that implements it.

1. **`levels=[2]*8` cannot use FSQ.** FSQ's bounding function computes `atanh(offset/half_l)`, which for `L=2` evaluates `atanh(1.0) = inf`. The FSQ paper assumes `L >= 3`. The `[2]*8` "tight" variant is therefore implemented as **LFQ / sign-based binary quantization** instead (Task 6). This is arguably more faithful to the spec's stated intent — one binary latent per rule-table entry — but it is a different mechanism and must be reported as such.

2. **`I(code ; rule_id)` as a single plug-in number is not estimable.** The `[4]*8` code has 65536 values and there are 256 rules; a plug-in MI estimate over a 65536x256 joint is dominated by finite-sample bias at any batch size reachable on CPU. It is replaced by three quantities that answer C3 directly and are cheap: the 8x8 `I(code_dim_j ; rule_bit_k)` matrix, per-bit linear-probe accuracy, and exact-rule recovery rate (Task 12).

3. **`TransitionEngine` drops the prototype's `step_emb` parameter.** It contributed `n_steps * d_model` parameters, which would have broken the spec's parameter-lock test ("engine param count invariant to `N`"). Removing it makes the lock exact.

---

### Task 1: Scaffolding and config

**Files:**
- Create: `eca/__init__.py`, `eca/config.py`, `tests/__init__.py`, `tests/test_config.py`, `pytest.ini`, `.gitignore`

**Interfaces:**
- Consumes: nothing
- Produces: `ExpConfig` dataclass with fields `W, H, C, seed, n_train_classes, arm, d_model, n_layers, n_heads, n_steps, quantizer, fsq_levels, n_code_dims, engine_expand, steps, batch_size, lr, eval_batches, device`; properties `T -> int`, `rollout_tokens -> int`, `context_tokens -> int`, `code_bits -> float`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py
from eca.config import ExpConfig

def test_default_dimensions_match_spec():
    c = ExpConfig()
    assert (c.W, c.H, c.C) == (24, 20, 6)
    assert c.T == 480
    assert c.rollout_tokens == 336
    assert c.context_tokens == 144
    assert c.device == "cpu"

def test_code_bits_fsq_and_binary():
    assert ExpConfig(quantizer="fsq", fsq_levels=(4,) * 8).code_bits == 16.0
    assert ExpConfig(quantizer="binary", n_code_dims=8).code_bits == 8.0
    assert ExpConfig(quantizer="none").code_bits == 0.0

def test_arm_presets_are_distinct():
    assert ExpConfig(arm="baseline").arm != ExpConfig(arm="full").arm
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_config.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'eca'`

- [ ] **Step 3: Write the implementation**

```python
# eca/config.py
from dataclasses import dataclass, field
import math

@dataclass
class ExpConfig:
    # ---- data ----
    W: int = 24
    H: int = 20
    C: int = 6
    seed: int = 0
    n_train_classes: int = 70

    # ---- model ----
    arm: str = "full"                 # "baseline" | "ablation" | "full"
    d_model: int = 128
    n_layers: int = 2                 # expander blocks
    n_heads: int = 4
    n_steps: int = 8                  # engine recurrent depth (the parameter lock)
    engine_expand: int = 2
    quantizer: str = "fsq"            # "fsq" | "binary" | "none"
    fsq_levels: tuple = (4,) * 8
    n_code_dims: int = 8              # used when quantizer == "binary"

    # ---- training ----
    steps: int = 4000
    batch_size: int = 32
    lr: float = 3e-4
    eval_batches: int = 20
    device: str = "cpu"

    @property
    def T(self) -> int:
        return self.W * self.H

    @property
    def context_tokens(self) -> int:
        return self.W * self.C

    @property
    def rollout_tokens(self) -> int:
        return self.W * (self.H - self.C)

    @property
    def code_bits(self) -> float:
        """Uniform (conservative) charge for transmitting the code, in bits."""
        if self.quantizer == "fsq":
            return float(sum(math.log2(l) for l in self.fsq_levels))
        if self.quantizer == "binary":
            return float(self.n_code_dims)
        return 0.0
```

```ini
# pytest.ini
[pytest]
testpaths = tests
python_files = test_*.py
```

```
# .gitignore
__pycache__/
*.pyc
results/*.jsonl
results/*.png
.pytest_cache/
```

`eca/__init__.py` and `tests/__init__.py` are empty files.

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_config.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
mkdir -p results
git add eca tests pytest.ini .gitignore
git commit -m "feat: ExpConfig and package scaffolding"
```

---

### Task 2: ECA generation

**Files:**
- Create: `eca/data.py`, `tests/test_data.py`

**Interfaces:**
- Consumes: `ExpConfig`
- Produces: `step_row(row: np.ndarray, rule: int) -> np.ndarray`, `spacetime(rule: int, init_row: np.ndarray, H: int) -> np.ndarray` returning shape `(H, W)` uint8

Background for the implementer: an elementary CA rule is an 8-bit integer. The three cells `(left, centre, right)` form an index `i = 4*left + 2*centre + right`, and the next value of the centre cell is bit `i` of the rule. Boundaries are cyclic.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_data.py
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
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_data.py -v`
Expected: FAIL, `ImportError: cannot import name 'step_row'`

- [ ] **Step 3: Write the implementation**

```python
# eca/data.py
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
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_data.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add eca/data.py tests/test_data.py
git commit -m "feat: elementary CA generation with Pascal-mod-2 verification"
```

---

### Task 3: Equivalence classes and rule splits

**Files:**
- Modify: `eca/data.py` (append)
- Modify: `tests/test_data.py` (append)

**Interfaces:**
- Consumes: nothing from earlier tasks
- Produces: `mirror(rule: int) -> int`, `complement(rule: int) -> int`, `orbit(rule: int) -> frozenset[int]`, `equivalence_classes() -> list[frozenset[int]]`, `rule_split(seed: int, n_train_classes: int) -> tuple[list[int], list[int]]`

Background: ECA rules are closed under left-right mirroring and 0/1 complementation. The 256 rules collapse into exactly 88 equivalence classes. Splitting on raw rule index leaks — training on Rule 30 and holding out its mirror Rule 86 lets a model generalise by symmetry. The split must be over classes.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_data.py  (append)
from eca.data import mirror, complement, orbit, equivalence_classes, rule_split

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
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_data.py -v`
Expected: FAIL, `ImportError: cannot import name 'mirror'`

- [ ] **Step 3: Write the implementation**

```python
# eca/data.py  (append)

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

def rule_split(seed: int = 0, n_train_classes: int = 70):
    """Partition the 88 equivalence classes, then expand to member rules."""
    classes = equivalence_classes()
    perm = np.random.default_rng(seed).permutation(len(classes))
    train_cls = [classes[i] for i in perm[:n_train_classes]]
    held_cls = [classes[i] for i in perm[n_train_classes:]]
    train = sorted(set().union(*train_cls))
    held = sorted(set().union(*held_cls))
    return train, held
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_data.py -v`
Expected: 9 passed

- [ ] **Step 5: Commit**

```bash
git add eca/data.py tests/test_data.py
git commit -m "feat: ECA equivalence classes and leak-free rule split"
```

---

### Task 4: Batch sampler

**Files:**
- Modify: `eca/data.py` (append)
- Modify: `tests/test_data.py` (append)

**Interfaces:**
- Consumes: `spacetime`, `ExpConfig`
- Produces: `sample_batch(rng: np.random.Generator, rules: list[int], cfg: ExpConfig) -> tuple[np.ndarray, np.ndarray]` returning `(tokens (B, T) int64, rule_ids (B,) int64)`

Data is generated fresh every call and is effectively infinite. This is deliberate: sample memorisation is impossible, so the only thing a model can memorise is the rule set.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_data.py  (append)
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
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_data.py -v`
Expected: FAIL, `ImportError: cannot import name 'sample_batch'`

- [ ] **Step 3: Write the implementation**

```python
# eca/data.py  (append)

def sample_batch(rng, rules, cfg):
    """Fresh initial conditions and uniformly drawn rules. Infinite data."""
    B = cfg.batch_size
    rule_ids = rng.choice(np.asarray(rules, dtype=np.int64), size=B)
    init = rng.integers(0, 2, size=(B, cfg.W)).astype(np.uint8)
    grids = np.stack([spacetime(int(rule_ids[b]), init[b], cfg.H) for b in range(B)])
    tokens = grids.reshape(B, cfg.T).astype(np.int64)
    return tokens, rule_ids
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_data.py -v`
Expected: 12 passed

- [ ] **Step 5: Commit**

```bash
git add eca/data.py tests/test_data.py
git commit -m "feat: on-the-fly batch sampler over a rule pool"
```

---

### Task 5: Bayes-optimal oracle (Arm 0)

**Files:**
- Create: `eca/oracle.py`, `tests/test_oracle.py`

**Interfaces:**
- Consumes: `ExpConfig`
- Produces: `RULE_TABLE: np.ndarray (256, 8) uint8`, `oracle_bits_per_token(tokens: np.ndarray, cfg: ExpConfig) -> np.ndarray (B,)`, `neighbourhoods_seen(grid: np.ndarray, upto_row: int) -> set[int]`

The dynamics are deterministic, so the posterior over rules is a uniform distribution over the consistent subset. Scan tokens row-major; row `t-1` is fully observed before row `t` begins, so every neighbourhood index is known. Score only rows `C..H-1`, but keep updating the consistency mask through the context rows too.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_oracle.py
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

def test_oracle_is_never_negative_and_never_above_one():
    cfg = ExpConfig(W=24, H=20, C=6, batch_size=8)
    rng = np.random.default_rng(3)
    tokens, _ = sample_batch(rng, list(range(256)), cfg)
    bits = oracle_bits_per_token(tokens, cfg)
    assert (bits >= 0).all() and (bits <= 1.0 + 1e-9).all()
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_oracle.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'eca.oracle'`

- [ ] **Step 3: Write the implementation**

```python
# eca/oracle.py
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
                p1 = float((preds[mask, j] == 1).sum()) / n
                p = p1 if actual == 1 else 1.0 - p1
                if t >= cfg.C:
                    total += -np.log2(max(p, 1e-12))
                mask = mask & (preds[:, j] == actual)
        out[b] = total / (cfg.W * (cfg.H - cfg.C))
    return out
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_oracle.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add eca/oracle.py tests/test_oracle.py
git commit -m "feat: exact Bayes-optimal oracle over the 256 ECA rules"
```

---

### Task 6: Quantizers (FSQ and binary/LFQ)

**Files:**
- Create: `eca/quantizers.py`, `tests/test_quantizers.py`

**Interfaces:**
- Consumes: nothing
- Produces: `FSQ(levels: tuple)` and `BinaryQuantizer(n_dims: int)`, both `nn.Module` with `forward(z: Tensor (B, D)) -> tuple[Tensor (B, D), Tensor (B,) long]` returning `(normalised_codes, indices)`, and attributes `n_dims: int`, `n_codes: int`, `n_bits: float`. Also `make_quantizer(cfg) -> nn.Module | None`.

**Spec deviation implemented here (deviation 1).** FSQ's bound computes `atanh(offset / half_l)`; at `L=2` that is `atanh(1.0) = inf`. FSQ requires `L >= 3`. The spec's `[2]*8` tight variant is therefore `BinaryQuantizer` (sign-based LFQ), which gives exactly 1 bit per dimension with no bounding function. `FSQ.__init__` asserts `L >= 3` so this can never be got wrong silently.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_quantizers.py
import math
import pytest
import torch
from eca.config import ExpConfig
from eca.quantizers import FSQ, BinaryQuantizer, make_quantizer

def test_fsq_rejects_two_levels():
    """L=2 makes FSQ's atanh bound infinite -- must fail loudly, not silently."""
    with pytest.raises(AssertionError):
        FSQ((2, 2, 2))

def test_fsq_uses_every_level_per_dimension():
    q = FSQ((4,) * 8)
    z = torch.linspace(-8, 8, 2001).unsqueeze(1).repeat(1, 8)
    zq, _ = q(z)
    for d in range(8):
        assert len(torch.unique(zq[:, d])) == 4

def test_fsq_indices_in_range_and_bijective_on_the_lattice():
    q = FSQ((4,) * 8)
    assert q.n_codes == 4 ** 8
    assert q.n_bits == 16.0
    z = torch.randn(512, 8) * 3
    _, idx = q(z)
    assert idx.min() >= 0 and idx.max() < q.n_codes

def test_binary_quantizer_is_exactly_one_bit_per_dim():
    q = BinaryQuantizer(8)
    assert q.n_codes == 256
    assert q.n_bits == 8.0
    z = torch.randn(256, 8)
    zq, idx = q(z)
    assert set(torch.unique(zq).tolist()) <= {-1.0, 1.0}
    assert idx.min() >= 0 and idx.max() < 256

def test_binary_indices_match_sign_pattern():
    q = BinaryQuantizer(3)
    z = torch.tensor([[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])
    _, idx = q(z)
    assert idx.tolist() == [0, 1, 7]

def test_straight_through_gradients_flow():
    for q in (FSQ((4,) * 8), BinaryQuantizer(8)):
        z = torch.randn(16, 8, requires_grad=True)
        zq, _ = q(z)
        zq.sum().backward()
        assert z.grad is not None
        assert torch.isfinite(z.grad).all()
        assert z.grad.abs().sum() > 0

def test_quantization_is_idempotent():
    q = FSQ((5,) * 4)
    z = torch.randn(64, 4) * 2
    zq1, i1 = q(z)
    zq2, i2 = q(zq1 * ((q._levels - 1) / 2) * 10)   # push hard toward the same cells
    assert (i1 == i2).all()

def test_make_quantizer_dispatch():
    assert isinstance(make_quantizer(ExpConfig(quantizer="fsq")), FSQ)
    assert isinstance(make_quantizer(ExpConfig(quantizer="binary")), BinaryQuantizer)
    assert make_quantizer(ExpConfig(quantizer="none")) is None
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_quantizers.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'eca.quantizers'`

- [ ] **Step 3: Write the implementation**

```python
# eca/quantizers.py
import math
import torch
import torch.nn as nn

class FSQ(nn.Module):
    """Finite Scalar Quantization (Mentzer et al. 2023).

    Factorised by construction: each dimension is quantised independently,
    so a held-out combination is a novel arrangement of familiar per-dimension
    symbols rather than a missing codebook entry. Requires levels >= 3;
    at L=2 the atanh bound diverges -- use BinaryQuantizer instead.
    """

    def __init__(self, levels, eps: float = 1e-3):
        super().__init__()
        assert all(l >= 3 for l in levels), (
            "FSQ requires levels >= 3 (atanh bound diverges at L=2); "
            "use BinaryQuantizer for 1-bit dimensions"
        )
        self.register_buffer("_levels", torch.tensor(levels, dtype=torch.float32))
        self.register_buffer(
            "_basis",
            torch.cumprod(
                torch.tensor([1] + list(levels[:-1]), dtype=torch.long), dim=0
            ),
        )
        self.n_dims = len(levels)
        self.n_codes = int(math.prod(levels))
        self.n_bits = float(sum(math.log2(l) for l in levels))
        self.eps = eps

    def _bound(self, z):
        half = (self._levels - 1) * (1 - self.eps) / 2
        offset = torch.where(self._levels % 2 == 0, 0.5, 0.0)
        shift = torch.atanh(offset / half)
        return torch.tanh(z + shift) * half - offset

    def forward(self, z):
        zb = self._bound(z)
        zq = zb + (torch.round(zb) - zb).detach()          # straight-through
        half = (self._levels - 1) / 2
        return zq / half, self._indices(zq)

    def _indices(self, zq):
        shift = torch.where(self._levels % 2 == 0, self._levels / 2,
                            (self._levels - 1) / 2)
        digits = (zq + shift).round().long().clamp_(min=0)
        digits = torch.minimum(digits, (self._levels.long() - 1))
        return (digits * self._basis).sum(-1)


class BinaryQuantizer(nn.Module):
    """Lookup-free binary quantization: one bit per dimension, sign-based.

    This is the exact instantiation of 'one binary latent per rule-table
    entry'. No codebook, no bounding function, cannot collapse.
    """

    def __init__(self, n_dims: int):
        super().__init__()
        self.n_dims = n_dims
        self.n_codes = 2 ** n_dims
        self.n_bits = float(n_dims)
        self.register_buffer("_basis", 2 ** torch.arange(n_dims, dtype=torch.long))

    def forward(self, z):
        s = torch.where(z >= 0, 1.0, -1.0)
        zq = z + (s - z).detach()                          # straight-through
        bits = (zq > 0).long()
        return zq, (bits * self._basis).sum(-1)


def make_quantizer(cfg):
    if cfg.quantizer == "fsq":
        return FSQ(tuple(cfg.fsq_levels))
    if cfg.quantizer == "binary":
        return BinaryQuantizer(cfg.n_code_dims)
    if cfg.quantizer == "none":
        return None
    raise ValueError(f"unknown quantizer {cfg.quantizer!r}")
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_quantizers.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add eca/quantizers.py tests/test_quantizers.py
git commit -m "feat: FSQ and binary/LFQ quantizers

FSQ asserts levels>=3; the spec's [2]*8 tight variant is implemented as
sign-based binary quantization because FSQ's atanh bound diverges at L=2."
```

---

### Task 7: Transition engine (the parameter lock)

**Files:**
- Create: `eca/engine.py`, `tests/test_engine.py`

**Interfaces:**
- Consumes: nothing
- Produces: `SelectiveRecurrentCell(d: int, expand: int)` with `forward(u: Tensor (B,S,d)) -> Tensor (B,S,d)`; `TransitionEngine(d: int, n_steps: int, mode: str, expand: int)` with the same signature

**Spec deviation implemented here (deviation 3).** The prototype's `step_emb` parameter is dropped: it contributed `n_steps * d_model` parameters and would have falsified the parameter-lock test. The engine now holds exactly one `SelectiveRecurrentCell` and nothing else.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_engine.py
import torch
from eca.engine import SelectiveRecurrentCell, TransitionEngine

def _n(m):
    return sum(p.numel() for p in m.parameters())

def test_parameter_count_is_invariant_to_depth():
    """THE parameter lock. If this fails the whole experiment is void."""
    counts = {n: _n(TransitionEngine(64, n_steps=n)) for n in (1, 2, 4, 8, 16, 32)}
    assert len(set(counts.values())) == 1, counts

def test_engine_holds_exactly_one_cell_worth_of_parameters():
    assert _n(TransitionEngine(64, n_steps=8)) == _n(SelectiveRecurrentCell(64))

def test_shape_is_preserved():
    e = TransitionEngine(32, n_steps=4)
    u = torch.randn(3, 20, 32)
    assert e(u).shape == (3, 20, 32)

def test_output_is_finite_at_large_depth():
    e = TransitionEngine(32, n_steps=32)
    out = e(torch.randn(2, 20, 32))
    assert torch.isfinite(out).all()

def test_recurrence_is_causal_along_the_sequence():
    """Changing position s must not change outputs at positions < s."""
    torch.manual_seed(0)
    e = TransitionEngine(16, n_steps=1).eval()
    u = torch.randn(1, 10, 16)
    a = e(u)
    u2 = u.clone()
    u2[0, 7] += 5.0
    b = e(u2)
    assert torch.allclose(a[0, :7], b[0, :7], atol=1e-5)
    assert not torch.allclose(a[0, 7], b[0, 7], atol=1e-5)

def test_deq_mode_gradients_flow_but_memory_is_one_step():
    e = TransitionEngine(16, n_steps=8, mode="deq")
    u = torch.randn(2, 10, 16, requires_grad=True)
    e(u).sum().backward()
    assert u.grad is None or torch.isfinite(u.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in e.parameters() if p.grad is not None)

def test_unrolled_mode_gradients_flow_to_input():
    e = TransitionEngine(16, n_steps=4, mode="unrolled")
    u = torch.randn(2, 10, 16, requires_grad=True)
    e(u).sum().backward()
    assert u.grad is not None and u.grad.abs().sum() > 0
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_engine.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'eca.engine'`

- [ ] **Step 3: Write the implementation**

```python
# eca/engine.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class SelectiveRecurrentCell(nn.Module):
    """One weight-tied block: an input-dependent diagonal linear recurrence
    (Mamba-flavoured, selective) along the sequence, then a gated MLP.

    The scan is a python loop -- correct but O(S) sequential. At S=H=20 rows
    this is not the bottleneck; replace with an associative scan if profiling
    says otherwise.
    """

    def __init__(self, d: int, expand: int = 2):
        super().__init__()
        di = d * expand
        self.di = di
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 3 * di)      # -> b, gate, decay_logit
        self.out_proj = nn.Linear(di, d)
        self.mlp = nn.Sequential(nn.Linear(d, di), nn.SiLU(), nn.Linear(di, d))

    def forward(self, u):
        b, g, a_logit = self.in_proj(self.n1(u)).chunk(3, dim=-1)
        a = torch.sigmoid(a_logit)
        b = (1 - a) * b
        h = u.new_zeros(u.size(0), self.di)
        out = []
        for s in range(u.size(1)):
            h = a[:, s] * h + b[:, s]
            out.append(h)
        y = torch.stack(out, 1) * F.silu(g)
        u = u + self.out_proj(y)
        return u + self.mlp(self.n2(u))


class TransitionEngine(nn.Module):
    """Applies ONE cell n_steps times. Parameter count is independent of
    n_steps -- that invariance is the entire point and is asserted in tests.

    mode="unrolled": backprop through all steps.
    mode="deq":      n_steps-1 steps under no_grad plus one with grad
                     (phantom / 1-step gradient), O(1) memory in depth.
    """

    def __init__(self, d: int, n_steps: int = 8, mode: str = "unrolled",
                 expand: int = 2):
        super().__init__()
        self.cell = SelectiveRecurrentCell(d, expand)
        self.n_steps = n_steps
        self.mode = mode

    def forward(self, u):
        if self.mode == "deq":
            with torch.no_grad():
                for _ in range(self.n_steps - 1):
                    u = self.cell(u)
            return self.cell(u.detach())
        for _ in range(self.n_steps):
            u = self.cell(u)
        return u
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_engine.py -v`
Expected: 7 passed

- [ ] **Step 5: Commit**

```bash
git add eca/engine.py tests/test_engine.py
git commit -m "feat: weight-tied TransitionEngine with exact parameter lock

Drops the prototype's step_emb so parameter count is truly invariant to depth."
```

---

### Task 8: Expander and Arm 1 baseline

**Files:**
- Create: `eca/models.py`, `tests/test_models.py`

**Interfaces:**
- Consumes: `ExpConfig`
- Produces: `Expander(cfg, n_layers)` with `forward(tokens (B,T) long, cond (B,T,d) | None) -> logits (B,T,2)`; `BaselineModel(cfg)` with `forward(tokens) -> logits`, attribute `code_bits = 0.0`

The token input is shifted internally with a BOS symbol (id 2) so that `logits[:, t]` predicts `tokens[:, t]` from `tokens[:, :t]` only. Input vocabulary is 3, output vocabulary is 2. Positional information is a sum of a row embedding and a column embedding, which gives the model the grid geometry without giving it the CA rule.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_models.py
import torch
from eca.config import ExpConfig
from eca.models import Expander, BaselineModel

def test_baseline_output_shape():
    cfg = ExpConfig(d_model=32, n_layers=2, n_heads=4, batch_size=2)
    m = BaselineModel(cfg)
    tokens = torch.randint(0, 2, (2, cfg.T))
    assert m(tokens).shape == (2, cfg.T, 2)
    assert m.code_bits == 0.0

def test_baseline_is_causal():
    """Changing token t must not change logits at positions <= t."""
    torch.manual_seed(0)
    cfg = ExpConfig(d_model=32, n_layers=2, n_heads=4)
    m = BaselineModel(cfg).eval()
    tokens = torch.randint(0, 2, (1, cfg.T))
    a = m(tokens)
    t = 300
    tokens2 = tokens.clone()
    tokens2[0, t] = 1 - tokens2[0, t]
    b = m(tokens2)
    assert torch.allclose(a[0, : t + 1], b[0, : t + 1], atol=1e-5), "leak: future token visible"
    assert not torch.allclose(a[0, t + 1], b[0, t + 1], atol=1e-5), "token had no effect at all"

def test_expander_accepts_and_uses_conditioning():
    torch.manual_seed(0)
    cfg = ExpConfig(d_model=32, n_layers=1, n_heads=4)
    e = Expander(cfg, n_layers=1).eval()
    tokens = torch.randint(0, 2, (1, cfg.T))
    a = e(tokens, cond=None)
    b = e(tokens, cond=torch.randn(1, cfg.T, cfg.d_model))
    assert not torch.allclose(a, b, atol=1e-5)

def test_parameter_count_grows_with_width_and_depth():
    n = lambda m: sum(p.numel() for p in m.parameters())
    small = n(BaselineModel(ExpConfig(d_model=32, n_layers=2)))
    wide = n(BaselineModel(ExpConfig(d_model=64, n_layers=2)))
    deep = n(BaselineModel(ExpConfig(d_model=32, n_layers=4)))
    assert wide > small and deep > small
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_models.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'eca.models'`

- [ ] **Step 3: Write the implementation**

```python
# eca/models.py
import torch
import torch.nn as nn
import torch.nn.functional as F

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
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_models.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add eca/models.py tests/test_models.py
git commit -m "feat: shared causal Expander and Arm 1 baseline transformer"
```

---

### Task 9: TransitionModel — Arms 2 and 3

**Files:**
- Modify: `eca/models.py` (append)
- Modify: `tests/test_models.py` (append)

**Interfaces:**
- Consumes: `Expander`, `TransitionEngine`, `make_quantizer`, `ExpConfig`
- Produces: `ContextEncoder(cfg, n_dims)` with `forward(ctx_tokens (B, C*W)) -> Tensor (B, n_dims)`; `TransitionModel(cfg, use_code: bool)` with `forward(tokens) -> logits (B,T,2)`, attributes `code_bits: float`, `last_code_indices: LongTensor (B,) | None`, `last_code_vec: Tensor (B, n_dims) | None`; `build_model(cfg) -> nn.Module` dispatching on `cfg.arm`

**Arm 2 is `TransitionModel(cfg, use_code=False)`.** Building the ablation as the same class with one flag is what guarantees the spec's requirement that the arms are identical except for the code — it cannot drift.

**Two causality requirements the implementer must get exactly right:**

1. The engine reads mean-pooled row embeddings. Engine output at row `t` conditions the *next* row, `t+1`. So `cond` for row 0 is zero and `cond` for row `t` is `h[:, t-1]`.
2. The code is derived from context rows `0..C-1`. If it were added at every row, predicting row 1 would use information from row 5 — a leak. The code is therefore gated into the engine input only at rows `>= C-1`, so it first reaches the output at row `C`, the first scored row. This exactly matches the two-part code: the code is transmitted, then the rollout is decoded.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_models.py  (append)
from eca.models import TransitionModel, ContextEncoder, build_model

def test_ablation_and_full_differ_only_by_the_code():
    cfg = ExpConfig(d_model=32, n_layers=1, n_heads=4)
    abl = TransitionModel(cfg, use_code=False)
    full = TransitionModel(cfg, use_code=True)
    assert abl.code_bits == 0.0
    assert full.code_bits == cfg.code_bits == 16.0
    abl_names = {n for n, _ in abl.named_parameters()}
    full_names = {n for n, _ in full.named_parameters()}
    # the ablation's parameters are a strict subset; the extra ones are the code path
    assert abl_names < full_names
    assert all(n.startswith(("encoder", "code_proj")) for n in full_names - abl_names)

def test_transition_model_output_shape():
    cfg = ExpConfig(d_model=32, n_layers=1, n_heads=4)
    m = TransitionModel(cfg, use_code=True)
    tokens = torch.randint(0, 2, (2, cfg.T))
    assert m(tokens).shape == (2, cfg.T, 2)
    assert m.last_code_indices.shape == (2,)

def test_code_does_not_leak_into_context_rows():
    """Perturbing a context row must not change logits for rows before C.
    If it does, the code is leaking backwards and scoring is invalid."""
    torch.manual_seed(0)
    cfg = ExpConfig(d_model=32, n_layers=1, n_heads=4)
    m = TransitionModel(cfg, use_code=True).eval()
    tokens = torch.randint(0, 2, (1, cfg.T))
    a = m(tokens)
    tokens2 = tokens.clone()
    last_ctx = cfg.C * cfg.W - 1          # final context token
    tokens2[0, last_ctx] = 1 - tokens2[0, last_ctx]
    b = m(tokens2)
    assert torch.allclose(a[0, : last_ctx + 1], b[0, : last_ctx + 1], atol=1e-5)

def test_code_does_reach_the_rollout():
    """Sanity counterpart: the code must actually influence scored rows."""
    torch.manual_seed(0)
    cfg = ExpConfig(d_model=32, n_layers=1, n_heads=4)
    m = TransitionModel(cfg, use_code=True).eval()
    tokens = torch.randint(0, 2, (1, cfg.T))
    start = cfg.C * cfg.W
    with torch.no_grad():
        base = m(tokens)[0, start:]
        m.code_scale = 0.0                # disable the code path
        off = m(tokens)[0, start:]
    assert not torch.allclose(base, off, atol=1e-5)

def test_transition_model_is_causal():
    torch.manual_seed(0)
    cfg = ExpConfig(d_model=32, n_layers=1, n_heads=4)
    m = TransitionModel(cfg, use_code=False).eval()
    tokens = torch.randint(0, 2, (1, cfg.T))
    a = m(tokens)
    t = 300
    tokens2 = tokens.clone()
    tokens2[0, t] = 1 - tokens2[0, t]
    b = m(tokens2)
    assert torch.allclose(a[0, : t + 1], b[0, : t + 1], atol=1e-5)

def test_build_model_dispatch():
    assert isinstance(build_model(ExpConfig(arm="baseline", d_model=32)), BaselineModel)
    assert build_model(ExpConfig(arm="ablation", d_model=32)).code_bits == 0.0
    assert build_model(ExpConfig(arm="full", d_model=32)).code_bits == 16.0

def test_engine_parameters_do_not_grow_with_n_steps_inside_the_model():
    n = lambda m: sum(p.numel() for p in m.engine.parameters())
    a = TransitionModel(ExpConfig(d_model=32, n_steps=2), use_code=True)
    b = TransitionModel(ExpConfig(d_model=32, n_steps=32), use_code=True)
    assert n(a) == n(b)
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_models.py -v`
Expected: FAIL, `ImportError: cannot import name 'TransitionModel'`

- [ ] **Step 3: Write the implementation**

```python
# eca/models.py  (append)

class ContextEncoder(nn.Module):
    """Reads the C x W context grid and mean-pools to a single vector.

    Pooling is deliberate: the rule is a global, time-invariant property of the
    sequence, so the code must not be positional. Non-causal is fine here --
    the context window is fully observed before any scored row.
    """

    def __init__(self, cfg, n_dims: int):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.cell_emb = nn.Embedding(2, d)
        self.row_pos = nn.Embedding(cfg.C, d)
        self.col_pos = nn.Embedding(cfg.W, d)
        self.block = CausalBlock(d, cfg.n_heads)
        self.nf = nn.LayerNorm(d)
        self.proj = nn.Linear(d, n_dims)

    def forward(self, ctx_tokens):
        B, L = ctx_tokens.shape
        W = self.cfg.W
        pos = torch.arange(L, device=ctx_tokens.device)
        h = (self.cell_emb(ctx_tokens)
             + self.row_pos(pos // W)[None]
             + self.col_pos(pos % W)[None])
        h = self.block(h, mask=None)          # non-causal over the context window
        return self.proj(self.nf(h).mean(dim=1))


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
```

Note for the implementer: `CausalBlock.forward` already accepts `mask=None`, which `nn.MultiheadAttention` treats as full (non-causal) attention. No change to `CausalBlock` is needed.

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_models.py -v`
Expected: 11 passed

- [ ] **Step 5: Commit**

```bash
git add eca/models.py tests/test_models.py
git commit -m "feat: TransitionModel for arms 2 and 3 with leak-free code gating"
```

---

### Task 10: Scoring metrics

**Files:**
- Create: `eca/metrics.py`, `tests/test_metrics.py`

**Interfaces:**
- Consumes: `ExpConfig`
- Produces: `rollout_bits_per_token(logits: Tensor (B,T,2), tokens: Tensor (B,T), cfg, code_bits: float = 0.0) -> Tensor (B,)`, `count_parameters(model) -> int`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_metrics.py
import math
import torch
from eca.config import ExpConfig
from eca.metrics import rollout_bits_per_token, count_parameters
from eca.models import build_model

def test_uniform_logits_cost_exactly_one_bit_per_token():
    cfg = ExpConfig()
    logits = torch.zeros(4, cfg.T, 2)
    tokens = torch.randint(0, 2, (4, cfg.T))
    b = rollout_bits_per_token(logits, tokens, cfg)
    assert torch.allclose(b, torch.ones(4), atol=1e-6)

def test_code_charge_is_amortised_over_rollout_tokens():
    cfg = ExpConfig()
    logits = torch.zeros(2, cfg.T, 2)
    tokens = torch.randint(0, 2, (2, cfg.T))
    b = rollout_bits_per_token(logits, tokens, cfg, code_bits=16.0)
    expected = 1.0 + 16.0 / cfg.rollout_tokens
    assert torch.allclose(b, torch.full((2,), expected), atol=1e-6)

def test_perfect_prediction_costs_nothing():
    cfg = ExpConfig()
    tokens = torch.randint(0, 2, (2, cfg.T))
    logits = torch.full((2, cfg.T, 2), -30.0)
    logits.scatter_(2, tokens.unsqueeze(-1), 30.0)
    assert rollout_bits_per_token(logits, tokens, cfg).max() < 1e-4

def test_context_rows_are_excluded_from_scoring():
    """Garbage predictions on context rows must not change the score."""
    cfg = ExpConfig()
    tokens = torch.randint(0, 2, (1, cfg.T))
    logits = torch.full((1, cfg.T, 2), -30.0)
    logits.scatter_(2, tokens.unsqueeze(-1), 30.0)
    good = rollout_bits_per_token(logits, tokens, cfg)
    logits[:, : cfg.C * cfg.W] = torch.randn(1, cfg.C * cfg.W, 2) * 10
    assert torch.allclose(good, rollout_bits_per_token(logits, tokens, cfg), atol=1e-6)

def test_count_parameters_matches_manual_sum():
    m = build_model(ExpConfig(arm="baseline", d_model=32, n_layers=2))
    assert count_parameters(m) == sum(p.numel() for p in m.parameters() if p.requires_grad)
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_metrics.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'eca.metrics'`

- [ ] **Step 3: Write the implementation**

```python
# eca/metrics.py
import math
import torch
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
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_metrics.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add eca/metrics.py tests/test_metrics.py
git commit -m "feat: rollout bits/token scoring with amortised code charge"
```

---

### Task 11: Analytic FLOP counter

**Files:**
- Modify: `eca/metrics.py` (append)
- Modify: `tests/test_metrics.py` (append)

**Interfaces:**
- Consumes: `ExpConfig`
- Produces: `forward_flops(cfg, arm: str) -> int` — forward-pass FLOPs for one sequence; `flops_per_token(cfg, arm: str) -> float`

Convention, applied uniformly so the arms stay comparable: a linear layer `(in -> out)` applied at `n` positions costs `2*n*in*out`. Attention costs `2*T*T*d` for the score matrix plus `2*T*T*d` for the value aggregation. Elementwise operations are ignored. This measures compute, not wall-clock, and pre-empts the ALBERT objection that weight-tying merely trades parameters for FLOPs.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_metrics.py  (append)
from eca.metrics import forward_flops, flops_per_token

def test_expander_block_flops_match_hand_calculation():
    """One block: qkv+out projections 8*T*d^2, MLP 16*T*d^2, attention 4*T^2*d."""
    cfg = ExpConfig(arm="baseline", d_model=64, n_layers=1, W=4, H=5, C=2)
    T, d = cfg.T, cfg.d_model
    expected_block = 8 * T * d * d + 16 * T * d * d + 4 * T * T * d
    expected_head = 2 * T * d * 2
    assert forward_flops(cfg, "baseline") == expected_block + expected_head

def test_flops_scale_linearly_with_expander_depth():
    a = forward_flops(ExpConfig(arm="baseline", d_model=64, n_layers=1), "baseline")
    b = forward_flops(ExpConfig(arm="baseline", d_model=64, n_layers=2), "baseline")
    c = forward_flops(ExpConfig(arm="baseline", d_model=64, n_layers=4), "baseline")
    assert b - a == c - b

def test_engine_flops_scale_linearly_with_n_steps():
    """The parameter lock is free in parameters but NOT in FLOPs.
    This is the whole reason the FLOPs axis exists."""
    f = lambda n: forward_flops(ExpConfig(arm="ablation", d_model=64, n_steps=n), "ablation")
    assert f(4) - f(2) == f(8) - f(6)
    assert f(8) > f(2)

def test_full_arm_costs_more_than_ablation():
    cfg_a = ExpConfig(arm="ablation", d_model=64)
    cfg_f = ExpConfig(arm="full", d_model=64)
    assert forward_flops(cfg_f, "full") > forward_flops(cfg_a, "ablation")

def test_flops_per_token_divides_by_T():
    cfg = ExpConfig(arm="baseline", d_model=64)
    assert flops_per_token(cfg, "baseline") == forward_flops(cfg, "baseline") / cfg.T
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_metrics.py -v`
Expected: FAIL, `ImportError: cannot import name 'forward_flops'`

- [ ] **Step 3: Write the implementation**

```python
# eca/metrics.py  (append)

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
        total += _linear(cfg.context_tokens, d, n_dims)      # encoder proj
        total += _linear(1, n_dims, d)                       # code_proj
    return total

def flops_per_token(cfg, arm: str) -> float:
    return forward_flops(cfg, arm) / cfg.T
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_metrics.py -v`
Expected: 10 passed

- [ ] **Step 5: Commit**

```bash
git add eca/metrics.py tests/test_metrics.py
git commit -m "feat: analytic FLOP counter for the second Pareto axis"
```

---

### Task 12: Code diagnostics

**Files:**
- Create: `eca/diagnostics.py`, `tests/test_diagnostics.py`

**Interfaces:**
- Consumes: `ExpConfig`
- Produces: `mutual_information(x: np.ndarray, y: np.ndarray, nx: int, ny: int) -> float`; `code_rule_mi_matrix(code_digits: np.ndarray (N, D), rule_ids: np.ndarray (N,), n_levels: int) -> np.ndarray (D, 8)`; `linear_probe(codes: np.ndarray (N, D), rule_ids: np.ndarray (N,), steps: int) -> dict` returning `{"per_bit_acc": list[float], "exact_rule_acc": float}`; `code_usage(indices: np.ndarray, n_codes: int) -> dict`

**Spec deviation implemented here (deviation 2).** The spec asks for `I(code ; rule_id)`. A plug-in estimate over a 65536-way code and 256 rules is dominated by finite-sample bias at CPU-reachable sample sizes, so it would report a large number regardless of whether the code is informative. It is replaced by the 8x8 per-dimension MI matrix (which answers C3 directly), per-bit probe accuracy, and exact-rule recovery rate. **The probe is implemented in torch — sklearn is not installed.**

- [ ] **Step 1: Write the failing test**

```python
# tests/test_diagnostics.py
import numpy as np
from eca.diagnostics import (mutual_information, code_rule_mi_matrix,
                             linear_probe, code_usage)

def test_mi_of_identical_variables_is_log2_n():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 4, 20000)
    assert abs(mutual_information(x, x.copy(), 4, 4) - 2.0) < 0.01

def test_mi_of_independent_variables_is_near_zero():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 4, 40000)
    y = rng.integers(0, 4, 40000)
    assert mutual_information(x, y, 4, 4) < 0.01

def test_mi_matrix_is_diagonal_for_a_perfectly_factorised_code():
    """Code dimension j copies rule bit j -> the matrix must be diagonal."""
    rng = np.random.default_rng(0)
    rule_ids = rng.integers(0, 256, 20000)
    digits = np.stack([(rule_ids >> j) & 1 for j in range(8)], axis=1)
    m = code_rule_mi_matrix(digits, rule_ids, n_levels=2)
    assert m.shape == (8, 8)
    assert np.all(np.diag(m) > 0.9)
    off = m - np.diag(np.diag(m))
    assert off.max() < 0.05

def test_mi_matrix_is_flat_for_a_constant_code():
    rng = np.random.default_rng(0)
    rule_ids = rng.integers(0, 256, 5000)
    digits = np.zeros((5000, 8), dtype=np.int64)
    assert code_rule_mi_matrix(digits, rule_ids, n_levels=2).max() < 1e-6

def test_probe_recovers_rule_bits_from_an_informative_code():
    rng = np.random.default_rng(0)
    rule_ids = rng.integers(0, 256, 4000)
    codes = np.stack([((rule_ids >> j) & 1) * 2.0 - 1.0 for j in range(8)], axis=1)
    res = linear_probe(codes, rule_ids, steps=400)
    assert min(res["per_bit_acc"]) > 0.95
    assert res["exact_rule_acc"] > 0.9

def test_probe_fails_on_an_uninformative_code():
    rng = np.random.default_rng(0)
    rule_ids = rng.integers(0, 256, 4000)
    codes = rng.normal(size=(4000, 8))
    res = linear_probe(codes, rule_ids, steps=400)
    assert res["exact_rule_acc"] < 0.05

def test_code_usage_detects_collapse():
    collapsed = code_usage(np.zeros(1000, dtype=np.int64), 256)
    assert collapsed["n_used"] == 1
    assert collapsed["entropy_bits"] < 1e-6
    spread = code_usage(np.arange(1000) % 256, 256)
    assert spread["n_used"] == 256
    assert spread["entropy_bits"] > 7.9
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_diagnostics.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'eca.diagnostics'`

- [ ] **Step 3: Write the implementation**

```python
# eca/diagnostics.py
import numpy as np
import torch
import torch.nn as nn

def mutual_information(x, y, nx: int, ny: int) -> float:
    """Plug-in MI in bits. Only reliable when nx*ny is small relative to N."""
    joint = np.zeros((nx, ny), dtype=np.float64)
    np.add.at(joint, (np.asarray(x), np.asarray(y)), 1.0)
    joint /= joint.sum()
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log2(joint[nz] / (px @ py)[nz])).sum())

def code_rule_mi_matrix(code_digits, rule_ids, n_levels: int) -> np.ndarray:
    """I(code_dim_j ; rule_bit_k) in bits. Near-diagonal (up to permutation)
    is the evidence for claim C3, compositionality."""
    D = code_digits.shape[1]
    out = np.zeros((D, 8))
    for j in range(D):
        for k in range(8):
            bit = (np.asarray(rule_ids) >> k) & 1
            out[j, k] = mutual_information(code_digits[:, j], bit, n_levels, 2)
    return out

def linear_probe(codes, rule_ids, steps: int = 400, lr: float = 0.1) -> dict:
    """Logistic regression from the code to each of the 8 rule bits.
    Implemented in torch -- sklearn is not available in this environment."""
    X = torch.as_tensor(np.asarray(codes), dtype=torch.float32)
    bits = np.stack([(np.asarray(rule_ids) >> k) & 1 for k in range(8)], axis=1)
    Y = torch.as_tensor(bits, dtype=torch.float32)
    model = nn.Linear(X.shape[1], 8)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(steps):
        opt.zero_grad()
        loss = lossf(model(X), Y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = (model(X) > 0).float()
    per_bit = (pred == Y).float().mean(dim=0).tolist()
    exact = (pred == Y).all(dim=1).float().mean().item()
    return {"per_bit_acc": per_bit, "exact_rule_acc": exact}

def code_usage(indices, n_codes: int) -> dict:
    counts = np.bincount(np.asarray(indices), minlength=n_codes).astype(np.float64)
    p = counts / counts.sum()
    nz = p > 0
    entropy = float(-(p[nz] * np.log2(p[nz])).sum())
    return {"n_used": int(nz.sum()), "entropy_bits": entropy,
            "perplexity": float(2.0 ** entropy)}
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_diagnostics.py -v`
Expected: 7 passed

- [ ] **Step 5: Commit**

```bash
git add eca/diagnostics.py tests/test_diagnostics.py
git commit -m "feat: code/rule MI matrix, torch linear probe, collapse detection

Replaces the spec's single I(code;rule_id) number, which is not estimable
over a 65536-way code at CPU-reachable sample sizes."
```

---

### Task 13: Trainer

**Files:**
- Create: `eca/train.py`, `tests/test_train.py`

**Interfaces:**
- Consumes: everything above
- Produces: `evaluate(model, rules, cfg, rng, n_batches) -> dict`; `run_training(cfg, log_every: int = 0) -> dict`

`run_training` returns a flat dict suitable for one JSONL row: config echo, `params`, `flops_per_token`, `bits_seen`, `bits_heldout`, `gap`, `oracle_seen`, `oracle_heldout`, `pct_of_oracle_heldout`, plus diagnostics for the `full` arm.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_train.py
import numpy as np
from eca.config import ExpConfig
from eca.train import run_training, evaluate
from eca.models import build_model
from eca.data import rule_split

def _tiny(**kw):
    base = dict(W=8, H=6, C=2, d_model=16, n_layers=1, n_heads=2, n_steps=2,
                steps=30, batch_size=4, eval_batches=2)
    base.update(kw)
    return ExpConfig(**base)

def test_evaluate_returns_finite_bits_in_range():
    cfg = _tiny(arm="baseline")
    model = build_model(cfg)
    train_rules, _ = rule_split(cfg.seed, cfg.n_train_classes)
    res = evaluate(model, train_rules, cfg, np.random.default_rng(0), 2)
    assert np.isfinite(res["bits"]) and 0.0 <= res["bits"] <= 2.0
    assert np.isfinite(res["oracle"]) and 0.0 <= res["oracle"] <= 1.0

def test_training_reduces_loss():
    out = run_training(_tiny(arm="baseline", steps=60))
    assert out["final_train_loss"] < out["initial_train_loss"]

def test_all_three_arms_run_and_report_the_same_keys():
    keys = None
    for arm in ("baseline", "ablation", "full"):
        cfg = _tiny(arm=arm, fsq_levels=(4,) * 4)
        out = run_training(cfg)
        assert np.isfinite(out["bits_seen"]) and np.isfinite(out["bits_heldout"])
        assert out["params"] > 0 and out["flops_per_token"] > 0
        if keys is None:
            keys = set(out)
        else:
            assert set(out) == keys, f"arm {arm} reports different keys"

def test_full_arm_pays_its_code_charge():
    cfg = _tiny(arm="full", fsq_levels=(4,) * 4)
    out = run_training(cfg)
    assert out["code_bits"] == 8.0
    assert out["code_bits_per_token"] == 8.0 / cfg.rollout_tokens

def test_ablation_reports_zero_code_bits():
    assert run_training(_tiny(arm="ablation"))["code_bits"] == 0.0

def test_heldout_rules_are_never_seen_in_training():
    cfg = _tiny()
    train_rules, held_rules = rule_split(cfg.seed, cfg.n_train_classes)
    assert set(train_rules).isdisjoint(set(held_rules))
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_train.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'eca.train'`

- [ ] **Step 3: Write the implementation**

```python
# eca/train.py
import math
import numpy as np
import torch
import torch.nn.functional as F

from eca.data import rule_split, sample_batch
from eca.models import build_model
from eca.metrics import rollout_bits_per_token, count_parameters, flops_per_token
from eca.oracle import oracle_bits_per_token
from eca.diagnostics import code_rule_mi_matrix, linear_probe, code_usage


@torch.no_grad()
def evaluate(model, rules, cfg, rng, n_batches):
    model.eval()
    bits, oracle, codes, digits, rule_ids, idxs = [], [], [], [], [], []
    for _ in range(n_batches):
        tok_np, rid = sample_batch(rng, rules, cfg)
        tokens = torch.as_tensor(tok_np)
        logits = model(tokens)
        bits.append(rollout_bits_per_token(logits, tokens, cfg, model.code_bits))
        oracle.append(torch.as_tensor(oracle_bits_per_token(tok_np, cfg)))
        rule_ids.append(rid)
        if getattr(model, "last_code_vec", None) is not None:
            codes.append(model.last_code_vec.clone())
            idxs.append(model.last_code_indices.clone())
    model.train()
    out = {"bits": float(torch.cat(bits).mean()),
           "oracle": float(torch.cat(oracle).mean())}
    if codes:
        out["_codes"] = torch.cat(codes).numpy()
        out["_indices"] = torch.cat(idxs).numpy()
        out["_rule_ids"] = np.concatenate(rule_ids)
    return out


def run_training(cfg, log_every: int = 0) -> dict:
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(8)
    train_rules, held_rules = rule_split(cfg.seed, cfg.n_train_classes)
    model = build_model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    rng = np.random.default_rng(cfg.seed + 1)

    initial_loss = final_loss = None
    for step in range(cfg.steps):
        tok_np, _ = sample_batch(rng, train_rules, cfg)
        tokens = torch.as_tensor(tok_np)
        logits = model(tokens)
        # training loss covers ALL tokens for dense signal; scoring never does
        loss = F.cross_entropy(logits.reshape(-1, 2), tokens.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 0:
            initial_loss = float(loss)
        final_loss = float(loss)
        if log_every and step % log_every == 0:
            print(f"  step {step:5d}  loss {float(loss):.4f}")

    eval_rng = np.random.default_rng(cfg.seed + 999)
    seen = evaluate(model, train_rules, cfg, eval_rng, cfg.eval_batches)
    held = evaluate(model, held_rules, cfg, eval_rng, cfg.eval_batches)

    n_dims = (len(cfg.fsq_levels) if cfg.quantizer == "fsq" else cfg.n_code_dims)
    out = {
        "arm": cfg.arm, "d_model": cfg.d_model, "n_layers": cfg.n_layers,
        "n_steps": cfg.n_steps, "quantizer": cfg.quantizer if cfg.arm == "full" else "none",
        "W": cfg.W, "H": cfg.H, "C": cfg.C, "seed": cfg.seed, "steps": cfg.steps,
        "params": count_parameters(model),
        "flops_per_token": flops_per_token(cfg, cfg.arm),
        "code_bits": float(model.code_bits),
        "code_bits_per_token": float(model.code_bits) / cfg.rollout_tokens,
        "initial_train_loss": initial_loss, "final_train_loss": final_loss,
        "bits_seen": seen["bits"], "bits_heldout": held["bits"],
        "gap": held["bits"] - seen["bits"],
        "oracle_seen": seen["oracle"], "oracle_heldout": held["oracle"],
        "mi_matrix": None, "probe_per_bit_acc": None,
        "probe_exact_rule_acc": None, "code_n_used": None, "code_entropy_bits": None,
    }
    out["pct_of_oracle_heldout"] = (
        None if out["bits_heldout"] <= 0 else out["oracle_heldout"] / out["bits_heldout"]
    )

    if "_codes" in held:
        n_levels = (max(cfg.fsq_levels) if cfg.quantizer == "fsq" else 2)
        digits = _codes_to_digits(held["_codes"], cfg, n_levels)
        out["mi_matrix"] = code_rule_mi_matrix(digits, held["_rule_ids"], n_levels).tolist()
        probe = linear_probe(held["_codes"], held["_rule_ids"])
        out["probe_per_bit_acc"] = probe["per_bit_acc"]
        out["probe_exact_rule_acc"] = probe["exact_rule_acc"]
        n_codes = int(np.prod(cfg.fsq_levels)) if cfg.quantizer == "fsq" else 2 ** n_dims
        usage = code_usage(held["_indices"], n_codes)
        out["code_n_used"] = usage["n_used"]
        out["code_entropy_bits"] = usage["entropy_bits"]
    return out


def _codes_to_digits(codes, cfg, n_levels: int):
    """Map normalised code values back to integer digits for the MI matrix."""
    if cfg.quantizer == "binary":
        return (codes > 0).astype(np.int64)
    lv = np.asarray(cfg.fsq_levels)
    half = (lv - 1) / 2
    return np.clip(np.round(codes * half + half), 0, lv - 1).astype(np.int64)
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_train.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add eca/train.py tests/test_train.py
git commit -m "feat: single-run trainer with seen/held-out scoring and diagnostics"
```

---

### Task 14: Timing gate (spec §11 — STOP HERE)

**Files:**
- Create: `eca/timing.py`

**Interfaces:**
- Consumes: `run_training`, `ExpConfig`
- Produces: a printed table and a projected total. **Produces no sweep.**

This task exists to satisfy the spec's process requirement: measure before committing to 21 runs. **The implementer must run this, report the numbers, and stop.** Do not proceed to Task 15 without the human's decision on the grid.

- [ ] **Step 1: Write the timing script**

```python
# eca/timing.py
"""Spec §11 timing gate. Measures real cost, projects the sweep, and stops.

Run:  python3 -m eca.timing
"""
import time
from dataclasses import replace
from eca.config import ExpConfig
from eca.train import run_training
from eca.metrics import count_parameters
from eca.models import build_model

PROBE_STEPS = 50
SWEEP_STEPS = 4000
N_RUNS = 21

def main():
    base = ExpConfig(steps=PROBE_STEPS, eval_batches=2)
    rows = []
    for arm in ("baseline", "ablation", "full"):
        for d_model in (32, 64, 128):
            cfg = replace(base, arm=arm, d_model=d_model)
            params = count_parameters(build_model(cfg))
            t0 = time.perf_counter()
            run_training(cfg)
            dt = time.perf_counter() - t0
            per_step = dt / PROBE_STEPS
            rows.append((arm, d_model, params, per_step, per_step * SWEEP_STEPS / 60))
            print(f"{arm:9s} d={d_model:4d}  params={params:>9,}  "
                  f"{per_step*1000:7.1f} ms/step  -> {per_step*SWEEP_STEPS/60:6.1f} min/run")

    mean_min = sum(r[4] for r in rows) / len(rows)
    print(f"\nmean projected run: {mean_min:.1f} min")
    print(f"projected total for {N_RUNS} runs: {mean_min * N_RUNS / 60:.1f} hours")
    print("\nSTOP. Report these numbers and get a decision on the grid "
          "before running eca/sweep.py.")

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the full test suite first**

Run: `python3 -m pytest -q`
Expected: all tests pass (52 total across tasks 1-13)

- [ ] **Step 3: Run the timing gate**

Run: `python3 -m eca.timing`
Expected: a 9-row table and a projected total in hours

- [ ] **Step 4: Commit and STOP**

```bash
git add eca/timing.py
git commit -m "feat: timing gate before committing to the full sweep"
```

**Report the measured numbers to the human and wait.** If the projection exceeds the available budget, the spec's stated order of cuts is: reduce the parameter sweep to 3 points before dropping any arm.

---

### Task 15: Sweep driver

**Files:**
- Create: `eca/sweep.py`, `tests/test_sweep.py`

**Interfaces:**
- Consumes: `run_training`, `ExpConfig`, `count_parameters`, `build_model`
- Produces: `solve_d_model(target_params: int, cfg, lo: int = 8, hi: int = 512) -> int`; `build_grid(cfg, targets, depths) -> list[ExpConfig]`; `main(out_path: str)` writing one JSON object per line

- [ ] **Step 1: Write the failing test**

```python
# tests/test_sweep.py
from dataclasses import replace
from eca.config import ExpConfig
from eca.models import build_model
from eca.metrics import count_parameters
from eca.sweep import solve_d_model, build_grid

def test_solver_hits_the_target_within_tolerance():
    cfg = ExpConfig(arm="baseline", n_layers=2)
    for target in (50_000, 150_000, 500_000):
        d = solve_d_model(target, cfg)
        got = count_parameters(build_model(replace(cfg, d_model=d)))
        assert 0.5 * target <= got <= 2.0 * target, (target, d, got)

def test_solver_returns_a_head_divisible_width():
    cfg = ExpConfig(arm="full", n_heads=4)
    assert solve_d_model(200_000, cfg) % cfg.n_heads == 0

def test_grid_covers_the_spec_run_count():
    cfg = ExpConfig()
    grid = build_grid(cfg, targets=(50_000, 150_000, 500_000, 1_500_000, 4_000_000),
                      depths=(2, 4, 8, 16, 32))
    arms = [c.arm for c in grid]
    assert arms.count("baseline") == 5
    assert arms.count("ablation") == 5
    assert arms.count("full") == 11        # 5 param + 5 depth + 1 binary variant
    assert len(grid) == 21

def test_grid_includes_the_binary_quantizer_variant():
    grid = build_grid(ExpConfig(), targets=(500_000,), depths=())
    assert any(c.quantizer == "binary" for c in grid)
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_sweep.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'eca.sweep'`

- [ ] **Step 3: Write the implementation**

```python
# eca/sweep.py
"""Runs the experiment grid to results/results.jsonl.

Run:  python3 -m eca.sweep
Only after the Task 14 timing gate has been reviewed.
"""
import json
import time
from dataclasses import replace, asdict
from eca.config import ExpConfig
from eca.models import build_model
from eca.metrics import count_parameters
from eca.train import run_training

TARGETS = (50_000, 150_000, 500_000, 1_500_000, 4_000_000)
DEPTHS = (2, 4, 8, 16, 32)
DEPTH_TARGET = 500_000

def solve_d_model(target_params: int, cfg, lo: int = 8, hi: int = 512) -> int:
    """Smallest head-divisible width whose parameter count reaches the target."""
    h = cfg.n_heads
    lo = max(h, (lo // h) * h)
    hi = (hi // h) * h
    best = lo
    while lo <= hi:
        mid = ((lo + hi) // 2 // h) * h
        mid = max(mid, h)
        n = count_parameters(build_model(replace(cfg, d_model=mid)))
        if n < target_params:
            best = mid
            lo = mid + h
        else:
            hi = mid - h
    upper = min(best + h, (512 // h) * h)
    n_lo = count_parameters(build_model(replace(cfg, d_model=best)))
    n_hi = count_parameters(build_model(replace(cfg, d_model=upper)))
    return best if abs(n_lo - target_params) <= abs(n_hi - target_params) else upper

def build_grid(cfg, targets=TARGETS, depths=DEPTHS):
    grid = []
    for arm in ("baseline", "ablation", "full"):
        for t in targets:
            base = replace(cfg, arm=arm)
            grid.append(replace(base, d_model=solve_d_model(t, base)))
    for n in depths:                                  # depth sweep, arm 3 only
        base = replace(cfg, arm="full", n_steps=n)
        grid.append(replace(base, d_model=solve_d_model(DEPTH_TARGET, base)))
    if targets:                                       # binary-quantizer variant
        base = replace(cfg, arm="full", quantizer="binary", n_code_dims=8)
        grid.append(replace(base, d_model=solve_d_model(targets[len(targets) // 2], base)))
    return grid

def main(out_path: str = "results/results.jsonl"):
    grid = build_grid(ExpConfig())
    print(f"{len(grid)} runs queued")
    with open(out_path, "w") as f:
        for i, cfg in enumerate(grid, 1):
            print(f"[{i}/{len(grid)}] arm={cfg.arm} d={cfg.d_model} N={cfg.n_steps} "
                  f"q={cfg.quantizer}", flush=True)
            t0 = time.perf_counter()
            row = run_training(cfg)
            row["wall_seconds"] = time.perf_counter() - t0
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"    bits seen={row['bits_seen']:.4f} held={row['bits_heldout']:.4f} "
                  f"gap={row['gap']:+.4f}  ({row['wall_seconds']/60:.1f} min)", flush=True)

if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_sweep.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add eca/sweep.py tests/test_sweep.py
git commit -m "feat: sweep driver with parameter-target solver"
```

---

### Task 16: Plots

**Files:**
- Create: `eca/plot.py`

**Interfaces:**
- Consumes: `results/results.jsonl`
- Produces: `results/pareto.png`, `results/depth.png`, `results/mi_matrix.png`

- [ ] **Step 1: Write the plotting script**

```python
# eca/plot.py
"""Renders the figures from results/results.jsonl.

Run:  python3 -m eca.plot
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"baseline": "#4C6EF5", "ablation": "#F59F00", "full": "#12B886"}

def load(path="results/results.jsonl"):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

def pareto(rows, path="results/pareto.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for xkey, ax, xlabel in ((("params"), axes[0], "parameters"),
                             (("flops_per_token"), axes[1], "forward FLOPs / token")):
        for arm in ("baseline", "ablation", "full"):
            pts = sorted([r for r in rows if r["arm"] == arm and r["n_steps"] == 8],
                         key=lambda r: r[xkey])
            if not pts:
                continue
            x = [r[xkey] for r in pts]
            ax.plot(x, [r["bits_heldout"] for r in pts], "o-",
                    color=COLORS[arm], label=f"{arm} (held-out)")
            ax.plot(x, [r["bits_seen"] for r in pts], "o--", alpha=0.45,
                    color=COLORS[arm], label=f"{arm} (seen)")
        oracle = np.mean([r["oracle_heldout"] for r in rows])
        ax.axhline(oracle, ls=":", c="k", label=f"Bayes optimal ({oracle:.3f})")
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("bits / token (rollout rows)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[0].set_title("C1: parameter efficiency")
    axes[1].set_title("C1 control: is it just FLOPs?")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"wrote {path}")

def depth(rows, path="results/depth.png"):
    pts = sorted([r for r in rows if r["arm"] == "full"], key=lambda r: r["n_steps"])
    by_n = {}
    for r in pts:
        by_n.setdefault(r["n_steps"], []).append(r["bits_heldout"])
    if len(by_n) < 2:
        print("skipping depth plot: need >=2 distinct n_steps")
        return
    ns = sorted(by_n)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(ns, [np.mean(by_n[n]) for n in ns], "o-", color=COLORS["full"])
    ax.set_xscale("log", base=2)
    ax.set_xlabel("recurrent depth N (fixed parameters)")
    ax.set_ylabel("bits / token, held-out")
    ax.set_title("C4: compute substituting for parameters")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"wrote {path}")

def mi_matrix(rows, path="results/mi_matrix.png"):
    cand = [r for r in rows if r.get("mi_matrix")]
    if not cand:
        print("skipping MI plot: no run reported a code")
        return
    r = min(cand, key=lambda r: r["bits_heldout"])
    m = np.array(r["mi_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(m, cmap="magma", aspect="auto")
    ax.set_xlabel("rule table bit k")
    ax.set_ylabel("code dimension j")
    ax.set_title(f"C3: I(code_j ; rule_bit_k), bits\n"
                 f"exact-rule probe acc = {r['probe_exact_rule_acc']:.3f}")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"wrote {path}")

if __name__ == "__main__":
    rows = load()
    pareto(rows)
    depth(rows)
    mi_matrix(rows)
```

- [ ] **Step 2: Verify it runs on a synthetic results file**

```bash
python3 - <<'EOF'
import json, random
rows = []
for arm in ("baseline", "ablation", "full"):
    for p in (5e4, 1.5e5, 5e5, 1.5e6, 4e6):
        rows.append({"arm": arm, "params": int(p), "flops_per_token": p * 3,
                     "n_steps": 8, "bits_seen": 0.3 - 0.04 * (p / 1e6),
                     "bits_heldout": 0.5 - 0.03 * (p / 1e6),
                     "oracle_heldout": 0.02, "mi_matrix": None,
                     "probe_exact_rule_acc": None})
rows.append({"arm": "full", "params": 500000, "flops_per_token": 1.5e6, "n_steps": 16,
             "bits_seen": 0.2, "bits_heldout": 0.25, "oracle_heldout": 0.02,
             "mi_matrix": [[random.random() for _ in range(8)] for _ in range(8)],
             "probe_exact_rule_acc": 0.71})
open("results/results.jsonl", "w").write("\n".join(json.dumps(r) for r in rows))
EOF
python3 -m eca.plot
ls -la results/*.png
rm results/results.jsonl results/*.png
```

Expected: three PNGs written, no exceptions.

- [ ] **Step 3: Commit**

```bash
git add eca/plot.py
git commit -m "feat: Pareto, depth, and MI-matrix figures"
```

---

## Self-Review

**Spec coverage.** Every numbered spec section maps to a task: §4 data to Tasks 2-4 (equivalence-class split in Task 3, infinite data in Task 4); §5 Arm 0 to Task 5, Arm 1 to Task 8, Arms 2-3 to Task 9; §5's fairness constraint is enforced by the shared `Expander` in Task 8 and asserted by `test_all_three_arms_run_and_report_the_same_keys` in Task 13; §6 scoring to Task 10 (including the code charge and context exclusion); §7 sweep to Task 15; §8 metrics to Tasks 10-12; §9 layout to the File Structure table; §10 testing to the tests in every task; §11 timing gate to Task 14. §12 and §13 are interpretation and future work — no code.

**Three spec requirements are implemented differently than written**, each recorded in the Deviations section and again at its task: FSQ cannot do `L=2` (Task 6), `I(code;rule_id)` is not estimable as a single plug-in number (Task 12), and `step_emb` had to be removed for the parameter lock to hold exactly (Task 7). All three should be reflected back into the spec after implementation.

**Placeholder scan.** No TBD/TODO markers; every code step contains complete runnable code; no step says "similar to Task N".

**Type consistency.** `ExpConfig` field and property names are used identically across Tasks 8-16. `forward(tokens) -> logits (B,T,2)` holds for `BaselineModel` and `TransitionModel`. `code_bits` is a float attribute on every model (class attribute on `BaselineModel`, instance attribute on `TransitionModel`). `make_quantizer` returns `None` for `quantizer="none"`, and `TransitionModel` asserts non-None only when `use_code=True`. `rollout_bits_per_token` takes `code_bits` as its fourth positional argument in both Task 10's tests and Task 13's caller.

**One known gap, deliberately left.** `run_training` reports `pct_of_oracle_heldout` as `oracle/bits`, which is undefined when a model reaches exactly zero bits. It returns `None` in that case rather than dividing. If any run hits zero the ratio is meaningless anyway and the raw bits should be read directly.
