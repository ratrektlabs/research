"""Merged experiment: one combined pass returning both the bias correction
(C2) and the result (C1/C3/C4), replacing the standalone pilot-then-sweep
sequence.

Why merged: claim C2 is `gap = bits_heldout - bits_seen`, and `gap` carries a
~-0.046 b/t bias because the train/held split is a random draw over
Li-Packard classes and nearly every chaotic rule landed in train. The Bayes
oracle cannot detect this bias (it reads ~0 b/t on both pools). A pre-run
review found the standalone pilot debiased only 1 of the sweep's 5 parameter
targets while C1/C2 are Pareto-front claims -- so the pilot cost more than
the sweep it gated and left four fifths of the front uncorrected.

Controller Ruling 15 -- where controls are actually needed: the pool-
difficulty bias shifts every arm equally at a given (target, split), so it
CANCELS in the between-arm comparison C1 makes. It does NOT cancel in `gap`,
a within-arm difference between two differently-biased pools. So: Pareto-
front rows (C1/C3/C4) are measurement-only; paired controls attach to the C2
claim, at EVERY parameter target.

Run:  python3 -m eca.experiment
"""
import json
import math
import os
import statistics
import time
from dataclasses import replace

from eca.config import ExpConfig
from eca.sweep import (
    solve_d_model, build_grid as build_sweep_grid, TARGETS as SPEC_TARGETS,
    DEPTHS, DEPTH_TARGET,
)
from eca.train import run_training

ARMS = ("baseline", "ablation", "full")
SEEDS = (0, 1, 2)
REFERENCE_TARGET = 500_000
STEPS = 4000
CODE_HEALTH_EVERY = 500

# The spec defines FIVE parameter targets (SPEC_TARGETS, imported above as the
# design of record). This experiment RUNS three of them. That reduction is a
# wall-clock decision, not a scientific one: the pre-run estimate for the
# full 5-target design (with paired C2 controls at every target and a 3-seed
# error bar at the reference target) was 23.36h; the human reviewed that
# figure and approved dropping 150_000 and 1_500_000 specifically, keeping
# the endpoints (50_000, 4_000_000) plus the reference target (500_000) so
# the Pareto front's SPAN is preserved -- only its resolution between the
# endpoints and the reference point drops. See
# .superpowers/sdd/2026-08-25-eca-generative-compression/experiment-report.md
# Part 3 for the full cut-list and the reasoning for this specific pair.
# A later reader must not mistake this reduced sweep for the designed one --
# hence keeping SPEC_TARGETS (5) visible and separate from EXPERIMENT_TARGETS
# (3), rather than just editing eca.sweep.TARGETS or hardcoding a 3-tuple
# with no trace of what was dropped.
EXPERIMENT_TARGETS = (50_000, 500_000, 4_000_000)
DROPPED_TARGETS = tuple(t for t in SPEC_TARGETS if t not in EXPERIMENT_TARGETS)

# Positive control (F4): properly paired, 20 classes gives +0.003 (noise
# floor); 5 classes gives +0.154 and the model still learns (bits_seen
# better than the full-pool model's). Use 5, not 20.
POSITIVE_CONTROL_TRAIN_CLASSES = 5

# F2: a row drifting past this many minutes/row should be visible early. The
# old 17.6 threshold fired on every baseline row by construction (it was
# measured FROM baseline rows); 21 min/row leaves real headroom.
WALL_MINUTES_WARN_THRESHOLD = 21

# F2: Student's t multiplier for a 95% CI on a sample of n paired
# differences, keyed by n. scipy is not installed, so this is a hardcoded
# lookup rather than a call to scipy.stats.t.ppf. At n=3 (this experiment's
# reference-target seed count), using 2.0 (the large-sample/normal
# approximation) understates the interval and gives an 18.4% false-positive
# rate, not 5%.
T_MULTIPLIER = {2: 12.706, 3: 4.3027, 4: 3.1824, 5: 2.7764}
T_MULTIPLIER_DEFAULT = 1.96  # n>=6 fallback (large-sample normal approx)

# F2: below this, a paired-diff sample sd is treated as a DATA-CORRUPTION
# check, not a statistical guard -- it does not bound any real false-positive
# rate. Under a genuine (non-degenerate) noise process, a sample sd landing
# this close to exactly 0 at n=3 has probability on the order of ~0.0009 (a
# chi-squared tail), so when it fires the far more likely explanation is that
# two rows are byte-identical because of a wiring bug (e.g. control rows
# accidentally folded into measurement), not real data.
DEGENERATE_SD_EPS = 1e-4


def _t_multiplier(n: int) -> float:
    return T_MULTIPLIER.get(n, T_MULTIPLIER_DEFAULT)


def _base_for(cfg, arm, target):
    """Solve d_model exactly as eca.sweep.build_grid does, so this
    experiment's architectures match the Pareto front's per-arm-per-target
    widths precisely."""
    base = replace(cfg, arm=arm, steps=STEPS)
    base = replace(base, d_model=solve_d_model(target, base))
    if arm == "full":
        base = replace(base, code_health_every=CODE_HEALTH_EVERY)
    return base


def build_grid(cfg=None):
    """Returns a list of (ExpConfig, run_kind, sweep_type, target_params).

    run_kind is one of "measurement" (control=False, ordinary Pareto-front /
    depth row), "control" (control=True, paired to a measurement
    row at the same arm+seed+target -- F1/Ruling 15, attaches to C2 only),
    "positive_control" (seed=0, control=False, train_class_subset=
    POSITIVE_CONTROL_TRAIN_CLASSES), or "positive_control_baseline" (F1: the
    positive control's OWN paired baseline -- same arm, seed, and
    train_class_subset, but control=True -- corrected against, instead of
    the ordinary control, so the seen-pool identity matches exactly).

    sweep_type is "param" or "depth", matching eca.sweep.build_grid's own
    tagging (the depth rows are reused verbatim from it). There is no
    "quantizer" row: the binary-quantizer variant was cut from this
    experiment's scope (see EXPERIMENT_TARGETS above) -- it is not one of
    C1-C4 and was the cheapest thing to drop.

    target_params is the parameter target that drove solve_d_model for this
    row (REFERENCE_TARGET/DEPTH_TARGET for depth rows, matching
    eca.sweep.build_grid) -- kept separate from the row's measured `params`
    so grouping by intended target doesn't depend on solve_d_model's
    tolerance band landing on a round number.

    41 rows total: 20 measurement + 15 control + 3 positive_control + 3
    positive_control_baseline. Order: the 500K reference block FIRST
    (measurement+control at 3 seeds per arm, then the positive-control pair
    per arm -- 24 rows, arm-interleaved within each seed/kind group), then
    the other 2 EXPERIMENT_TARGETS (50K, 4M) at seed 0 only
    (measurement+control per arm, arm-interleaved -- 12 rows), then the
    5-point depth sweep. Any prefix of the sequence is informative about all
    three arms, and the most decision-relevant rows (the reference target,
    where C2's error bar actually comes from) land earliest.

    Scope note (approved cut, see EXPERIMENT_TARGETS docstring above): this
    is 3 of the 5 SPEC_TARGETS and 0 of 1 quantizer variants. Everything else
    from the original design is unchanged -- paired C2 controls at every
    target this experiment DOES run, the 3-seed reference-target error bar,
    and the full 5-point depth sweep.
    """
    cfg = cfg if cfg is not None else ExpConfig()
    grid = []

    # ---- 500K reference block FIRST ----
    ref_bases = {arm: _base_for(cfg, arm, REFERENCE_TARGET) for arm in ARMS}
    for seed in SEEDS:
        for arm in ARMS:
            grid.append((replace(ref_bases[arm], seed=seed, control=False),
                         "measurement", "param", REFERENCE_TARGET))
        for arm in ARMS:
            grid.append((replace(ref_bases[arm], seed=seed, control=True),
                         "control", "param", REFERENCE_TARGET))
    for arm in ARMS:
        grid.append((replace(ref_bases[arm], seed=0, control=False,
                              train_class_subset=POSITIVE_CONTROL_TRAIN_CLASSES),
                     "positive_control", "param", REFERENCE_TARGET))
    for arm in ARMS:
        grid.append((replace(ref_bases[arm], seed=0, control=True,
                              train_class_subset=POSITIVE_CONTROL_TRAIN_CLASSES),
                     "positive_control_baseline", "param", REFERENCE_TARGET))

    # ---- other EXPERIMENT_TARGETS (50K, 4M -- NOT the dropped 150K/1.5M),
    # seed 0 only ----
    other_targets = [t for t in EXPERIMENT_TARGETS if t != REFERENCE_TARGET]
    for t in other_targets:
        bases = {arm: _base_for(cfg, arm, t) for arm in ARMS}
        for arm in ARMS:
            grid.append((replace(bases[arm], seed=0, control=False),
                         "measurement", "param", t))
        for arm in ARMS:
            grid.append((replace(bases[arm], seed=0, control=True),
                         "control", "param", t))

    # ---- depth sweep: measurement-only, reused verbatim from
    # eca.sweep.build_grid (Ruling 15: C4 is not a C2 claim, no control
    # needed). No binary-quantizer variant this run (cut, see above).
    #
    # Called with targets=() so this doesn't re-solve d_model for 15 param
    # rows just to throw them away: `targets=()` emits no param rows at all,
    # only the 5 depth rows. This was measured costing ~1.6s per
    # build_grid() call before this fix, visible directly in every
    # grid-shape test's runtime.
    for c, sweep_type in build_sweep_grid(replace(cfg, steps=STEPS), targets=(), depths=DEPTHS):
        c = replace(c, code_health_every=CODE_HEALTH_EVERY)
        grid.append((c, "measurement", "depth", DEPTH_TARGET))

    return grid


# Measured per-step training cost (ms) and per-row eval overhead (s) at
# eval_batches=20, from a clean (uncontended -- confirmed via `pgrep -fa
# python3` before and during) ~30-step probe per distinct architecture
# config. See the "Part 3" timing table in
# .superpowers/sdd/2026-08-25-eca-generative-compression/experiment-report.md
# for the full methodology (min-of-2-repetitions, torch.get_num_threads()
# confirmed as 8). Keyed by (arm, d_model, n_steps, quantizer).
#
# Deliberately includes ALL 21 originally-measured configs -- the three
# dropped parameter targets (150K, 1.5M) and the binary-quantizer variant --
# even though none of them appear in the current EXPERIMENT_TARGETS grid, so
# this table stays valid without re-probing if the sweep is ever widened
# back toward SPEC_TARGETS.
MEASURED_COST_MS_PER_STEP_AND_EVAL_OVERHEAD_SEC = {
    ("full", 100, 2, "fsq"): (260.82, 6.30),
    ("full", 100, 4, "fsq"): (299.21, 5.96),
    ("full", 100, 8, "fsq"): (283.64, 6.19),
    ("full", 100, 16, "fsq"): (281.92, 6.21),
    ("full", 100, 32, "fsq"): (359.11, 7.07),
    ("baseline", 44, 8, "fsq"): (145.71, 4.88),
    ("ablation", 36, 8, "fsq"): (158.81, 4.90),
    ("full", 32, 8, "fsq"): (269.08, 7.05),
    ("baseline", 76, 8, "fsq"): (166.53, 5.14),
    ("ablation", 64, 8, "fsq"): (143.90, 5.13),
    ("full", 56, 8, "fsq"): (171.13, 5.35),
    ("baseline", 144, 8, "fsq"): (333.75, 7.41),
    ("ablation", 116, 8, "fsq"): (282.71, 6.27),
    ("baseline", 248, 8, "fsq"): (670.85, 11.73),
    ("ablation", 204, 8, "fsq"): (573.73, 11.42),
    ("full", 176, 8, "fsq"): (469.31, 9.08),
    ("baseline", 408, 8, "fsq"): (1170.42, 19.74),
    ("ablation", 332, 8, "fsq"): (1062.07, 18.06),
    ("full", 288, 8, "fsq"): (935.42, 15.64),
    ("full", 100, 8, "binary"): (284.94, 6.67),
}


def _estimate_minutes(cfg):
    """Projected minutes for one row using the measured table above, or None
    if this exact architecture wasn't measured (e.g. a future edit to the
    grid introduces a new width/depth/quantizer combination)."""
    key = (cfg.arm, cfg.d_model, cfg.n_steps, cfg.quantizer)
    cost = MEASURED_COST_MS_PER_STEP_AND_EVAL_OVERHEAD_SEC.get(key)
    if cost is None:
        return None
    ms_per_step, eval_overhead_sec = cost
    return (ms_per_step / 1000.0 * cfg.steps + eval_overhead_sec) / 60.0


def describe_grid(grid):
    """Human-readable composition summary: run count, targets, arms, seeds,
    run_kind breakdown, and a projected wall-clock from the measured cost
    table -- so the log itself records what was actually run and estimated
    to run, without anyone having to reconstruct it from the code after an
    18-hour job. Falls back to flagging unmeasured configs explicitly rather
    than silently omitting them from the projected total."""
    lines = [f"{len(grid)} experiment runs queued"]
    lines.append(f"  spec targets (design of record): {SPEC_TARGETS}")
    lines.append(f"  experiment targets (this run):   {EXPERIMENT_TARGETS}  "
                 f"(dropped {DROPPED_TARGETS} -- wall-clock decision, not scientific, "
                 f"see build_grid docstring)")
    lines.append(f"  arms: {ARMS}")
    lines.append(f"  seeds: reference target {REFERENCE_TARGET} uses {SEEDS}; "
                 f"other targets use seed 0 only")
    kind_counts = {}
    for _, kind, _, _ in grid:
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
    lines.append(f"  run_kind breakdown: {kind_counts}")

    total_min = 0.0
    unmeasured = []
    for cfg, kind, sweep_type, target in grid:
        est = _estimate_minutes(cfg)
        if est is None:
            unmeasured.append((cfg.arm, cfg.d_model, cfg.n_steps, cfg.quantizer))
        else:
            total_min += est
    lines.append(f"  projected wall-clock (measured-cost table): "
                 f"{total_min:.1f} min = {total_min / 60:.2f} hours"
                 + (f"  ({len(unmeasured)} row(s) UNMEASURED, excluded from this total: "
                    f"{sorted(set(unmeasured))})" if unmeasured else ""))
    return "\n".join(lines)


def main(out_path: str = "results/experiment.jsonl", overwrite: bool = False):
    if (not overwrite) and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        raise FileExistsError(
            f"{out_path} already exists and is non-empty -- refusing to overwrite "
            "a previous experiment run. Pass overwrite=True if this is intentional."
        )
    grid = build_grid()
    print(describe_grid(grid), flush=True)
    rows = []
    with open(out_path, "w") as f:
        for i, (cfg, run_kind, sweep_type, target_params) in enumerate(grid, 1):
            print(f"[{i}/{len(grid)}] arm={cfg.arm} seed={cfg.seed} "
                  f"target={target_params} control={cfg.control} "
                  f"train_class_subset={cfg.train_class_subset} d={cfg.d_model} "
                  f"kind={run_kind} type={sweep_type}", flush=True)
            t0 = time.perf_counter()
            row = run_training(cfg)
            row["run_kind"] = run_kind
            row["sweep_type"] = sweep_type
            row["target_params"] = target_params
            row["wall_seconds"] = time.perf_counter() - t0
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            mins = row["wall_seconds"] / 60
            warn = " *** SLOW ROW ***" if mins > WALL_MINUTES_WARN_THRESHOLD else ""
            print(f"    bits seen={row['bits_seen']:.4f} held={row['bits_heldout']:.4f} "
                  f"gap={row['gap']:+.4f}  ({mins:.1f} min){warn}", flush=True)
    return rows


def load(path: str = "results/experiment.jsonl"):
    """Parses every line as JSON, skipping (and counting) undecodable ones
    instead of raising. A full-arm row exceeds an 8KB line buffer in some
    write paths, so a kill mid-write leaves a partial trailing line; the old
    pilot's `load()` died on that with `json.JSONDecodeError`, taking the
    whole summary down with it, even though every prior row was intact and
    readable."""
    rows = []
    skipped = 0
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                skipped += 1
    if skipped:
        print(f"WARNING: skipped {skipped} undecodable line(s) in {path} "
              "(likely a partial row from an interrupted write).")
    return rows


def _mean_sd(vals):
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return mean, sd


def _paired_interval(vals):
    """Returns (mean, sd, n, lo, hi) for a resolvability interval on a list
    of paired differences, using the correct per-n t-multiplier (F2) rather
    than a flat `2*sd`. `sd` is computed even at n=1 (0.0) so callers can
    always unpack the tuple; the caller decides how to react to n<2 or a
    degenerate sd."""
    n = len(vals)
    mean, sd = _mean_sd(vals)
    if n < 2:
        return mean, sd, n, None, None
    se = sd * math.sqrt(1.0 / n)
    t = _t_multiplier(n)
    return mean, sd, n, mean - t * se, mean + t * se


def experiment_summary(path: str = "results/experiment.jsonl"):
    """Prints, per arm, per parameter target:

      - C1 (Pareto, measurement-only, no correction needed -- Ruling 15):
        bits_heldout/bits_seen mean (+sd where n>1 seeds) and params/d_model.
      - C2 per-arm pool-difficulty bias: each available seed's paired
        difference `paired_diff_s = gap_s - control_gap_s`, printed
        individually, then mean/sd/resolvability interval using the correct
        per-n t-multiplier (F2). The degenerate-sd tripwire is described as a
        data-corruption check, not a statistical guard.
      - F3, the actual C2 CONTRAST: `paired_diff(full,s) - paired_diff(arm,s)`
        for arm in {baseline, ablation}, per seed, with its own interval --
        the single most decision-relevant number in the experiment, computed
        wherever full and the comparison arm share a seed at that target.
      - F1 positive control: pos_corrected = pos["gap"] -
        positive_control_baseline["gap"] (matched on train_class_subset and
        control=True, NOT the ordinary all-pool control), with an explicit
        DETECTED / DID NOT detect verdict.
      - For the full arm: code health at the reference target.
      - wall_seconds summary against the F2 21 min/row threshold.

    Handles a partial/truncated file gracefully throughout: a missing arm,
    target, or seed is reported by name, never silently producing `nan` or
    raising.
    """
    rows = load(path)
    targets = sorted({r["target_params"] for r in rows if r.get("sweep_type") == "param"})

    for arm in ARMS:
        print(f"\n=== arm={arm} ===")
        arm_rows = [r for r in rows if r["arm"] == arm]
        if not arm_rows:
            print(f"  NO ROWS FOUND for arm={arm} -- entirely missing from {path}.")
            continue

        for target in targets:
            t_rows = [r for r in arm_rows if r.get("target_params") == target]
            meas = {r["seed"]: r for r in t_rows if r["run_kind"] == "measurement"}
            ctrl = {r["seed"]: r for r in t_rows if r["run_kind"] == "control"}
            if not meas and not ctrl:
                continue
            print(f"  -- target={target} --")

            if meas:
                helds = [meas[s]["bits_heldout"] for s in sorted(meas)]
                seens = [meas[s]["bits_seen"] for s in sorted(meas)]
                mean_held, sd_held = _mean_sd(helds)
                mean_seen, sd_seen = _mean_sd(seens)
                any_row = next(iter(meas.values()))
                print(f"    [C1] d_model={any_row['d_model']} params={any_row['params']}  "
                      f"bits_heldout: mean={mean_held:.4f} sd={sd_held:.4f} (n={len(helds)})  "
                      f"bits_seen: mean={mean_seen:.4f} sd={sd_seen:.4f} (n={len(seens)})")
            else:
                print(f"    MISSING measurement rows for target={target}.")

            paired_seeds = sorted(s for s in meas if s in ctrl)
            missing_ctrl = sorted(s for s in meas if s not in ctrl)
            if missing_ctrl:
                print(f"    MISSING control rows for seeds {missing_ctrl}.")
            if not paired_seeds:
                print("    [C2] No seed has both a measurement AND a control row -- "
                      "cannot compute any paired difference.")
                continue

            paired = {s: meas[s]["gap"] - ctrl[s]["gap"] for s in paired_seeds}
            for s in paired_seeds:
                print(f"    [C2] seed={s}: gap={meas[s]['gap']:+.4f}  "
                      f"control_gap={ctrl[s]['gap']:+.4f}  paired_diff={paired[s]:+.4f}")

            vals = [paired[s] for s in paired_seeds]
            mean_p, sd_p, n, lo, hi = _paired_interval(vals)
            print(f"    [C2] paired_diff: mean={mean_p:+.4f}  sd={sd_p:.4f}  (n={n})")
            if n < 2:
                print("    [C2] resolvable: cannot assess with fewer than 2 paired seeds "
                      "(only a point estimate at this target).")
            elif sd_p < DEGENERATE_SD_EPS:
                print(f"    [C2] resolvable: sd={sd_p:.6f} < {DEGENERATE_SD_EPS:g} -- this is "
                      "a DATA-CORRUPTION check (near-zero spread at this n is not a real "
                      "statistical guard; it fires with probability ~0.0009 on real data), "
                      "not interpretable as a resolvability result.")
            else:
                t = _t_multiplier(n)
                print(f"    [C2] paired_diff interval (t({n-1},0.975)={t}, "
                      f"se=sd*sqrt(1/n)): [{lo:+.4f}, {hi:+.4f}]")
                print(f"    [C2] resolvable (interval excludes 0): {lo > 0 or hi < 0}")

        # ---- F1: positive control, corrected against its OWN matched baseline ----
        pos = next((r for r in arm_rows if r["run_kind"] == "positive_control"), None)
        base = next((r for r in arm_rows if r["run_kind"] == "positive_control_baseline"), None)
        if pos is None or base is None:
            missing = [n for n, r in (("positive_control", pos),
                                       ("positive_control_baseline", base)) if r is None]
            print(f"  positive control: MISSING {missing} -- cannot check whether the "
                  "instrument can detect a known-positive gap.")
        else:
            pos_corrected = pos["gap"] - base["gap"]
            print(f"  positive control corrected gap = {pos_corrected:+.4f} "
                  f"(train_class_subset={pos.get('train_class_subset')}, corrected against "
                  "its own matched control=True baseline at the SAME train_class_subset, "
                  "per F1 -- not the ordinary all-pool control)")
            if pos_corrected > 0:
                print("  positive control DETECTED the known-positive gap "
                      "(corrected gap > 0).")
            else:
                print("  positive control DID NOT detect the known-positive gap. "
                      "the experiment's main result is uninterpretable regardless of "
                      "what it says.")

        # ---- F3: the actual C2 contrast between arms ----
        if arm != "full":
            full_rows = [r for r in rows if r["arm"] == "full"]
            for target in targets:
                full_t = [r for r in full_rows if r.get("target_params") == target]
                arm_t = [r for r in arm_rows if r.get("target_params") == target]
                fm = {r["seed"]: r for r in full_t if r["run_kind"] == "measurement"}
                fc = {r["seed"]: r for r in full_t if r["run_kind"] == "control"}
                am = {r["seed"]: r for r in arm_t if r["run_kind"] == "measurement"}
                ac = {r["seed"]: r for r in arm_t if r["run_kind"] == "control"}
                seeds = sorted(set(fm) & set(fc) & set(am) & set(ac))
                if not seeds:
                    continue
                contrast = {s: (fm[s]["gap"] - fc[s]["gap"]) - (am[s]["gap"] - ac[s]["gap"])
                            for s in seeds}
                print(f"  [C2 CONTRAST full vs {arm}] target={target}:")
                for s in seeds:
                    print(f"    seed={s}: contrast={contrast[s]:+.4f}")
                cvals = [contrast[s] for s in seeds]
                mean_c, sd_c, n, lo, hi = _paired_interval(cvals)
                print(f"    mean={mean_c:+.4f}  sd={sd_c:.4f}  (n={n})")
                if n >= 2 and sd_c >= DEGENERATE_SD_EPS:
                    t = _t_multiplier(n)
                    print(f"    contrast interval (t({n-1},0.975)={t}): [{lo:+.4f}, {hi:+.4f}]")
                    print(f"    C2 resolved (full's gap smaller, interval excludes 0 "
                          f"on the negative side): {hi < 0}")
                elif n >= 2:
                    print(f"    sd={sd_c:.6f} < {DEGENERATE_SD_EPS:g} -- data-corruption "
                          "check, not interpretable as a resolvability result.")
                else:
                    print("    n<2: point estimate only, no interval possible at this target.")

        if arm == "full":
            # sweep_type=="param" excludes the depth-sweep row at n_steps=8,
            # which also carries target_params==REFERENCE_TARGET (both equal
            # 500K by design) and would otherwise duplicate seed 0's entry.
            ref_meas = [r for r in arm_rows
                        if r["run_kind"] == "measurement" and r.get("target_params") == REFERENCE_TARGET
                        and r.get("sweep_type") == "param"]
            for r in sorted(ref_meas, key=lambda r: r["seed"]):
                ceb = r.get("code_entropy_bits")
                cec = r.get("code_entropy_ceiling_bits_heldout")
                ceb_s = f"{ceb:.4f}" if ceb is not None else "None"
                cec_s = f"{cec:.4f}" if cec is not None else "None"
                print(f"  seed={r['seed']}: code_n_used={r['code_n_used']}  "
                      f"code_entropy_bits={ceb_s}  "
                      f"code_entropy_ceiling_bits_heldout={cec_s}")
                print(f"    code_health_trace={r['code_health_trace']}")

        wall = [r["wall_seconds"] for r in arm_rows if r.get("wall_seconds") is not None]
        if wall:
            slow = [w for w in wall if w / 60 > WALL_MINUTES_WARN_THRESHOLD]
            print(f"  wall_seconds: mean={statistics.mean(wall):.1f}s  "
                  f"max={max(wall):.1f}s ({max(wall) / 60:.1f} min/row)"
                  + (f"  *** {len(slow)} row(s) over {WALL_MINUTES_WARN_THRESHOLD} min/row ***"
                     if slow else ""))


if __name__ == "__main__":
    main()
    experiment_summary()
