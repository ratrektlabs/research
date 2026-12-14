# Generative Compression on Elementary Cellular Automata — Experiment Design

Date: 2026-08-25
Status: approved design, pending implementation plan

## 1. Motivation

The parent proposal ("Transition Engine") argues for a parameter-efficient
architecture that stores no facts in its weights: a discrete bottleneck holds a
minimal base state, and a small weight-tied operator computes transitions.

Two constraints bound what that proposal can claim, and both are accepted here
rather than argued with:

1. **The two-part code inequality.** For a deterministic (hard-argmax) encoder,
   `-log p(c) - log p(x|c) = -log p(x,c) >= -log p(x)`. A hard bottleneck can
   never beat an equal-capacity direct model on compression of `x`. Any gain must
   be argued as parameter efficiency or inductive bias, never as
   information-theoretic optimality.
2. **Knowledge capacity.** Transformers store ~2 bits of factual knowledge per
   parameter, roughly invariant to architecture (Allen-Zhu & Li, arXiv 2404.05405).
   Weight-tying trades parameters for FLOPs at approximately fair value (ALBERT,
   Universal Transformer). Facts cost parameters.

Constraint 2 is why this experiment does not use natural language. It uses a
domain whose generator genuinely has low description length, so that
"find the law rather than memorise the surface" is literally achievable and the
2-bits/param wall is not the binding constraint.

Note: the thermodynamic and Goedelian framing in the parent proposal is
explicitly out of scope. It does not constrain the architecture. The operative
framework is MDL / rate-distortion.

## 2. Research question

> At equal parameter count, does a weight-tied transition operator over a
> discrete, factorised base state infer and apply an unseen dynamical law more
> efficiently than a plain autoregressive transformer?

### Falsifiable claims

- **C1 (efficiency).** On the bits/token vs parameters Pareto front, Arm 3 lies
  strictly left of Arm 1 over at least one order of magnitude of parameter count.
- **C2 (generalisation).** The gap between held-out-class and seen-class
  bits/token is smaller for Arm 3 than for Arm 1. This is the headline claim:
  the baseline is expected to memorise rule tables in weights and fall off on
  held-out classes; a parameter-starved operator has no room to and must induce.
- **C3 (compositionality).** The per-dimension mutual information matrix
  `I(fsq_dim_j ; rule_bit_k)` is near-diagonal up to permutation, i.e. the code
  factorises along the rule table rather than memorising rule identities.
- **C4 (compute-for-parameters).** At fixed parameter count, bits/token improves
  monotonically with recurrent depth `N` over some range.

Each claim can fail independently and each failure is informative. In particular
C1 failing while C4 holds means the advantage is purely a FLOPs trade, which is
the ALBERT result and worth reporting as such.

## 3. Non-goals

- Natural language. Not in this experiment.
- Beating any published model on any public benchmark.
- Hypernetwork/FiLM modulation of the operator by the code (deferred; see §12).
- A learned prior over the code (deferred; the code is charged at its uniform
  upper bound, see §6).

## 4. Data

Elementary cellular automata, radius 1, cyclic boundary conditions.

| Parameter | Value | Rationale |
|---|---|---|
| Width `W` | 24 | CPU budget |
| Height `H` | 20 | 6 context + 14 rollout rows |
| Context rows `C` | 6 | Enough to observe all 8 neighbourhoods with high probability |
| Sequence length `T` | 480 (`W*H`) | Flattened row-major |
| Vocabulary | 2 | Binary cells |
| Rollout tokens scored | 336 (`W*(H-C)`) | The evaluation region |

Row 0 is a uniform-random binary initial condition. Rows 1..H-1 follow the rule.
Sequences are flattened row-major into a single token stream.

**Data is generated on the fly and is effectively infinite.** Fresh initial
conditions every batch. This is a deliberate experimental property: sample
memorisation is impossible, so the *only* thing a model can memorise is the rule
set. That isolates exactly the variable under test.

### Rule splits

ECA rules are closed under left-right mirroring and 0/1 complementation,
collapsing the 256 rules into **88 equivalence classes** (Li-Packard).

Splitting on raw rule index leaks: training on Rule 30 and holding out its mirror
Rule 86 lets the model generalise by symmetry, and the held-out number would be
meaningless. **The split is over equivalence classes:**

- Train: 70 classes (all member rules available)
- Held out: 18 classes (never seen in any form during training)

The class partition is deterministic, seeded, and asserted in tests.

## 5. Arms

### Arm 0 — Bayes-optimal oracle (no training)

Enumerate all 256 rules; retain those consistent with the observed context rows;
predict each subsequent cell by posterior-weighted averaging over the consistent
set. Exactly computable at this rule-space size.

This yields the true per-sample information-theoretic ceiling, including the
residual uncertainty when a neighbourhood pattern has not yet appeared in the
context. Every trained result is reported as a percentage of this ceiling, which
removes all ambiguity about whether a number is good.

The oracle is unaware of the train/held-out split and is the ceiling for both.

### Arm 1 — Baseline transformer

Decoder-only causal transformer over the flattened token stream, with separate
row and column positional embeddings. No bottleneck, no weight tying. Swept over
`d_model` and `n_layers` to hit parameter targets.

### Arm 2 — Ablation: weight-tied operator, no bottleneck

The `TransitionEngine` (single `SelectiveRecurrentCell` applied `N` times) plus
the same expander as Arm 3, with no encoder and no quantiser. The engine consumes
the same mean-pooled row embeddings as in Arm 3 and its output is broadcast
identically; the *only* difference from Arm 3 is that no code is added. Isolates
depth-recurrence from compression. This is also, structurally, the "streaming"
variant considered and rejected during design: its per-row bottleneck would have
to be either lossy (fatal for chaotic dynamics) or full-rate (no compression), so
it degenerates into exactly this arm.

### Arm 3 — Full pipeline

1. **Encoder**: reads the `C x W` context grid, small conv/attention stack,
   **mean-pools to a single vector**. Pooling enforces that the code is global and
   time-invariant — the rule is a property of the sequence, not of a position.
2. **Quantiser**: FSQ (Finite Scalar Quantization, Mentzer et al. 2023),
   `levels=[4]*8` (16 bits). FSQ is chosen over a VQ codebook for two reasons:
   it cannot collapse, and it is natively **factorised** — a held-out rule is a
   novel combination of familiar per-dimension symbols rather than a missing
   codebook entry. A monolithic 256-way codebook would make held-out rules
   literally unrepresentable and would produce a false negative on C2.
   A tight `levels=[2]*8` variant (exactly 8 bits, one binary latent per rule
   table entry) is run as a second configuration.
3. **Engine**: `TransitionEngine`, weight-tied, `N` steps. Operates on the **row
   axis** (`S = H` positions): its input at row `t` is the mean-pooled token
   embedding of row `t`, plus the code. Its output at row `t` is broadcast to all
   `W` token positions of row `t+1` and added to the expander's input embedding
   there. This is the only path by which the code reaches the output.
4. **Expander**: causal transformer head over the token stream (`T` positions),
   taking token embeddings plus the broadcast engine state.

### Fairness constraint (applies to all arms)

Given the previous row and the rule, cells within a row are conditionally
independent. It is tempting to build this into Arm 3's expander as a cheap
per-cell head. **This is prohibited.** It is an inductive bias Arm 1 does not
receive and would hand Arm 3 the result for free.

**All arms are plain causal next-cell predictors over the identical flattened
token stream.** Arm 3's only structural advantage is access to the code. If the
conditional-independence factorisation is useful, a model must learn it.

All trained arms receive an identical optimisation budget: same number of steps,
same batch size, same optimiser and schedule. Equal steps rather than equal
wall-clock, since the comparison is over parameters.

## 6. Objective and scoring

Training loss for all trained arms is cross-entropy over **all** tokens
(context and rollout), which gives dense gradient signal.

**Scoring is over rollout tokens only** (rows `C..H-1`), on a test set of fresh
initial conditions:

```
bits_per_token = CE_rollout / ln(2)
```

Arm 3 additionally pays for transmitting its code:

```
bits_per_token(Arm 3) = CE_rollout / ln(2) + log2(prod(levels)) / 336
```

which is 0.0476 bits/token for `[4]*8` and 0.0238 for `[2]*8`. The code is
charged at its **uniform** cost. This is an upper bound on its true rate and is
therefore conservative: Arm 3 never gets its bottleneck for free. Arms 1 and 2
pay zero code rate.

A learned prior over the code could reduce this charge but would be miscalibrated
on held-out classes; deferred.

## 7. Sweep

**Primary — parameter sweep.** 5 targets x 3 trained arms = 15 runs.

| Target | ~50K | ~150K | ~500K | ~1.5M | ~4M |

Arm 1 scales `d_model` and `n_layers`. Arms 2 and 3 scale `d_model` at fixed `N`.

**Secondary — depth sweep.** Arm 3 only, fixed parameters, `N` in {2, 4, 8, 16, 32}
= 5 runs. Tests C4.

**Tertiary — FSQ level variant.** Arm 3, `[2]*8` vs `[4]*8` at one parameter
target = 1 additional run.

Total: 21 runs.

## 8. Metrics and diagnostics

Written to `results/results.jsonl`, one record per run.

| Metric | Purpose |
|---|---|
| bits/token, seen classes | Baseline competence |
| bits/token, held-out classes | Generalisation |
| **held-out minus seen gap** | **Headline (C2)** |
| % of Bayes-optimal (Arm 0) | Absolute calibration |
| Parameter count | Pareto axis 1 (C1) |
| Analytic inference FLOPs/token | Pareto axis 2 — pre-empts the ALBERT objection |
| `I(code ; rule_id)` | Does the code identify the law at all |
| `I(fsq_dim_j ; rule_bit_k)`, 8x8 | **Compositionality (C3)** |
| FSQ code usage / entropy | Collapse detection |

Both Pareto fronts (vs parameters and vs FLOPs) are reported from the same runs.
Reporting only parameters would leave the central objection unanswered, since
weight-tying trades parameters for FLOPs.

## 9. Repository layout

```
nothing-new/
  transition_engine.py          # existing prototype; SelectiveRecurrentCell and
                                # TransitionEngine migrate into eca/engine.py
  eca/
    __init__.py
    data.py         # ECA generation, equivalence classes, splits, batching
    oracle.py       # exact Bayes-optimal predictor
    quantizers.py   # FSQ (+ VQ-EMA retained from prototype)
    engine.py       # SelectiveRecurrentCell, TransitionEngine
    models.py       # Arm1Baseline, Arm2Ablation, Arm3Full
    metrics.py      # bits/token, FLOP counter, mutual-information diagnostics
    train.py        # single-run trainer
    sweep.py        # sweep driver -> results/results.jsonl
    plot.py         # dual Pareto fronts, MI matrix, depth curve
  configs/
  results/
  tests/
  docs/superpowers/specs/
```

## 10. Testing strategy

TDD. This domain supplies unusually strong test oracles:

| Test | Oracle |
|---|---|
| ECA generator correctness | Rule 90 spacetime diagram equals Pascal's triangle mod 2 from a single-1 initial condition; Rule 30 first rows hand-verified |
| Equivalence classes | Count is exactly 88 |
| Split integrity | No held-out class shares a mirror/complement with any training class |
| Bayes oracle | Returns 0 bits/token once all 8 neighbourhoods appear in context; returns exactly 1 bit on a cell whose consistent rule set splits 50/50 on the relevant neighbourhood, and `H(p)` for a `p`-weighted split |
| FSQ | Round-trip is idempotent; gradients flow through straight-through; distinct code count equals `prod(levels)` |
| TransitionEngine | Parameter count is invariant to `N` (this is the parameter lock) |
| FLOP counter | Matches hand-computed value for one small config |
| Fairness | All arms expose an identical `(tokens_in) -> logits` interface over the same stream |

## 11. Compute budget and risks

CPU only (torch 2.13+cpu, no CUDA). Sizes above were chosen for this.

**Process requirement: after implementation, time a single small run and report
actual wall-clock before launching the full 21-run sweep.** The grid gets cut
based on measured cost, not estimated cost.

Known risks:

| Risk | Mitigation |
|---|---|
| Task too easy; all arms saturate near Bayes-optimal, no separation | Difficulty knobs available: raise radius to r=2 (2^32 rules, memorisation impossible), shrink context `C`, widen `W` |
| Task too hard at 50K params; all arms near-chance | Add a smaller-difficulty point; verify Arm 0 gap is nonzero |
| FSQ code ignored by the engine (posterior collapse of conditioning) | `I(code ; rule_id)` diagnostic catches this directly; it is a reported metric, not an afterthought |
| Python sequential scan in `SelectiveRecurrentCell` dominates runtime | Known ~100x slowdown vs an associative parallel scan; acceptable at `S=20` rows, revisit if profiling says otherwise |
| CPU budget overrun | Timing gate above; cut the parameter sweep to 3 points before cutting arms |

## 12. Interpreting outcomes

| Result | Meaning |
|---|---|
| C1 and C2 hold | The central thesis survives its first real test. Proceed to hypernetwork modulation and then to external-memory language experiments |
| C2 holds, C1 fails | The architecture generalises better but is not more parameter-efficient. Still interesting; reframe around compositional generalisation rather than efficiency |
| C1 holds in parameters, fails in FLOPs | The ALBERT result reproduced. Report honestly; the thesis as stated does not hold |
| Arm 2 matches Arm 3 | The bottleneck is decorative. Depth-recurrence is doing all the work. Drop the VQ stage from the architecture |
| C3 fails but C2 holds | Generalisation is happening by some non-compositional route. Investigate before claiming the mechanism |

## 13. Deferred work

- Hypernetwork/FiLM modulation of the operator by the code (approach C).
- Learned prior over the code to reduce its charged rate.
- Radius-2 ECA (2^32 rules) as a memorisation-proof difficulty setting.
- Stack-VM execution traces as a second domain.
- External memory (product-key / retrieval) plus a small weight-tied core, as the
  route to natural language under the 2-bits-per-parameter constraint.
