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
