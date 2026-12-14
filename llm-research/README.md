# Generative compression on elementary cellular automata

At equal parameter count, does a **weight-tied transition operator over a discrete,
factorised code** infer and apply an unseen dynamical law more efficiently than a plain
autoregressive transformer?

The domain is the 256 elementary cellular automata (ECA): a world whose generator has a
genuinely short description, so "find the law rather than memorise the surface" is
achievable in principle. Full design: [docs/superpowers/specs](docs/superpowers/specs/2026-08-25-eca-generative-compression-design.md).

## Arms

| Arm | Model |
|---|---|
| `baseline` (1) | Plain causal transformer |
| `ablation` (2) | Same transition model with the code switched off (`use_code=False`) |
| `full` (3) | Context encoder → FSQ code → weight-tied transition engine → expander |

## Claims and results (41 runs, 16.6 h, CPU)

Validity gate passed: the positive control detected the known gap
(+0.90 / +1.60 / +1.39 bits/token), so the nulls below are real nulls.

| Claim | Result |
|---|---|
| **C1** Arm 3 lies left of Arm 1 on the bits/token vs params front | **Refuted.** Baseline best at every target (50K, 500K, 4M); at 4M, 0.0052 vs 0.1799 b/t, and it used more FLOPs. |
| **C2** Arm 3 has a smaller held-out vs seen gap | **Not resolved.** Contrast +0.023, 95% interval [-0.097, +0.143]; seed variance dominates. |
| **C3** Code factorises along the rule table | **Confounded.** Code collapsed to 10–53 of 65,536 symbols, flat from step 500. |
| **C4** More recurrent depth helps at fixed params | **Refuted.** Depth 2 → 32 takes b/t from 0.248 to 0.783. |

Raw output: [results/experiment.log](results/experiment.log).

## Diagnosis: the collapse is an encoder failure

Four interventions, 1,500-step probes, exact-rule probe accuracy (chance 0.39%):

| Variant | Codes used | Probe |
|---|---|---|
| FSQ (4)^8 baseline | 11 / 65,536 | 4.4% |
| Binary quantiser, 8 bits | 7 / 256 | 2.8% |
| + code entropy bonus | 24 / 65,536 | 3.8% |
| Attention pooling | 13 / 65,536 | 3.4% |

Without any quantiser, a probe on the full context grid reaches 9.3% but on a mean-pooled
scalar only 1.9%. The trained encoder's output is >99% explained by an affine function of
context bit-density (~4.6 bits, where ~8 are needed to name a rule). So C1 and C2 measured
an architecture that cannot identify the rule in context, not the weight-tying thesis
itself.

**Open next steps:** fix the encoder so the code carries rule identity; fix the
train/held-out split bias (rule difficulty explains 59% of per-rule accuracy). Probe at
small scale before re-running the grid.

## Run it

```bash
pip install torch numpy matplotlib pytest
cd llm-research
python3 -m pytest -q             # full test suite
python3 -m eca.demo              # small demo
python3 -m eca.experiment        # the full 41-run grid (~17 h on 8 CPU threads)
```

`transition_engine.py` is the original standalone prototype of the architecture.
