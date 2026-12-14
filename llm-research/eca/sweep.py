"""Runs the experiment grid to results/results.jsonl.

Run:  python3 -m eca.sweep
Only after the Task 14 timing gate has been reviewed.
"""
import json
import os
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
    """Returns a list of (ExpConfig, sweep_type) pairs.

    sweep_type is one of "param", "depth", "quantizer" -- explicit provenance
    tagging, not something a plotting script should reconstruct from a
    coincidence of arm/n_steps/quantizer values.

    NOTE ON THE DUPLICATE: DEPTH_TARGET (500_000) is deliberately the same as
    the middle value in TARGETS, so the "full" arm's param-sweep row at
    target=500_000 and its depth-sweep row at n_steps=8 solve to the exact
    same ExpConfig (same seed too) -- their asdict() should be byte-identical
    and run_training on them must produce identical output. Do NOT
    "optimise" this away by skipping one of them: it is a free end-to-end
    determinism check on the whole pipeline. If those two rows ever disagree
    after a real sweep, something in the pipeline is nondeterministic and
    every other number in that sweep is suspect. It costs about one extra run
    out of 21 (~15 min out of ~4.7 hours) -- cheap for that guarantee.
    """
    grid = []
    for arm in ("baseline", "ablation", "full"):
        for t in targets:
            base = replace(cfg, arm=arm)
            grid.append((replace(base, d_model=solve_d_model(t, base)), "param"))
    for n in depths:                                  # depth sweep, arm 3 only
        base = replace(cfg, arm="full", n_steps=n)
        grid.append((replace(base, d_model=solve_d_model(DEPTH_TARGET, base)), "depth"))
    if targets:                                       # binary-quantizer variant
        base = replace(cfg, arm="full", quantizer="binary", n_code_dims=8)
        grid.append((replace(base, d_model=solve_d_model(targets[len(targets) // 2], base)),
                      "quantizer"))
    return grid

def _find_intended_duplicate(grid):
    """Locate the one deliberate duplicate ExpConfig documented in
    build_grid's docstring (the full-arm param row at target=500_000 and the
    depth row at n_steps=8). Returns a (i, j) index pair or None."""
    dicts = [asdict(c) for c, _ in grid]
    seen = {}
    for i, d in enumerate(dicts):
        key = tuple(sorted(d.items()))
        if key in seen:
            return seen[key], i
        seen[key] = i
    return None

def main(out_path: str = "results/results.jsonl", overwrite: bool = False):
    if (not overwrite) and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        raise FileExistsError(
            f"{out_path} already exists and is non-empty -- refusing to overwrite "
            "a (possibly ~5 hour) previous sweep. Pass overwrite=True if this is "
            "intentional."
        )
    grid = build_grid(ExpConfig())
    print(f"{len(grid)} runs queued")
    dup = _find_intended_duplicate(grid)
    rows = []
    with open(out_path, "w") as f:
        for i, (cfg, sweep_type) in enumerate(grid, 1):
            print(f"[{i}/{len(grid)}] arm={cfg.arm} d={cfg.d_model} N={cfg.n_steps} "
                  f"q={cfg.quantizer} type={sweep_type}", flush=True)
            t0 = time.perf_counter()
            row = run_training(cfg)
            row["sweep_type"] = sweep_type
            row["wall_seconds"] = time.perf_counter() - t0
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"    bits seen={row['bits_seen']:.4f} held={row['bits_heldout']:.4f} "
                  f"gap={row['gap']:+.4f}  ({row['wall_seconds']/60:.1f} min)", flush=True)

    if dup is not None:
        i, j = dup
        ignore = {"sweep_type", "wall_seconds"}
        row_i, row_j = rows[i], rows[j]
        diffs = {k: (row_i[k], row_j[k]) for k in row_i
                 if k not in ignore and row_i.get(k) != row_j.get(k)}
        if diffs:
            print("WARNING: determinism check FAILED -- the two rows built from "
                  "the identical ExpConfig (see build_grid docstring) disagree. "
                  "Something in the pipeline is nondeterministic; every other "
                  f"number in this sweep is suspect. Differing keys: {sorted(diffs)}",
                  flush=True)
        else:
            print("Determinism check passed: duplicate-config rows are identical.",
                  flush=True)
    else:
        print("WARNING: no duplicate-config pair found in the grid -- the "
              "determinism check could not run.", flush=True)
    return rows

if __name__ == "__main__":
    main()
