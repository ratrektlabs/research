import json
import math

from dataclasses import replace

from eca.config import ExpConfig
from eca.sweep import solve_d_model, TARGETS, DEPTHS, DEPTH_TARGET, build_grid as build_sweep_grid
import eca.experiment
from eca.experiment import (
    build_grid, ARMS, REFERENCE_TARGET, SEEDS,
    POSITIVE_CONTROL_TRAIN_CLASSES, T_MULTIPLIER, WALL_MINUTES_WARN_THRESHOLD,
    DEGENERATE_SD_EPS, SPEC_TARGETS, EXPERIMENT_TARGETS, DROPPED_TARGETS,
    describe_grid,
)


# ---- approved cut: 5 SPEC_TARGETS -> 3 EXPERIMENT_TARGETS, quantizer variant dropped ----

def test_spec_targets_is_the_full_five_and_unchanged_by_the_cut():
    """The cut must not lose the original design -- SPEC_TARGETS stays the
    full 5-point spec grid regardless of what this experiment actually
    runs."""
    assert SPEC_TARGETS == TARGETS == (50_000, 150_000, 500_000, 1_500_000, 4_000_000)


def test_experiment_targets_is_the_approved_3_point_reduction():
    assert EXPERIMENT_TARGETS == (50_000, 500_000, 4_000_000)
    assert DROPPED_TARGETS == (150_000, 1_500_000)
    # endpoints of the spec grid are both kept -- the front's SPAN survives,
    # only its resolution between the endpoints and the reference drops
    assert EXPERIMENT_TARGETS[0] == SPEC_TARGETS[0]
    assert EXPERIMENT_TARGETS[-1] == SPEC_TARGETS[-1]


# ---- Part 2: grid shape ----

def test_grid_has_41_rows_in_the_documented_categories():
    grid = build_grid(ExpConfig())
    assert len(grid) == 41
    kinds = [k for _, k, _, _ in grid]
    assert kinds.count("measurement") == 20
    assert kinds.count("control") == 15
    assert kinds.count("positive_control") == 3
    assert kinds.count("positive_control_baseline") == 3


def test_grid_covers_exactly_the_3_experiment_targets_not_5():
    """Pins the approved cut at the grid level, not just the constant:
    exactly EXPERIMENT_TARGETS' 3 values appear as target_params among the
    param rows, and neither dropped target (150K, 1.5M) appears anywhere."""
    grid = build_grid(ExpConfig())
    param_targets = {t for c, k, st, t in grid if st == "param"}
    assert param_targets == set(EXPERIMENT_TARGETS)
    for dropped in DROPPED_TARGETS:
        assert dropped not in param_targets, dropped
        assert not any(t == dropped for c, k, st, t in grid), \
            f"dropped target {dropped} still appears in the grid"


def test_grid_has_no_binary_quantizer_row():
    """The quantizer variant is cut entirely from this experiment's scope."""
    grid = build_grid(ExpConfig())
    assert not any(c.quantizer == "binary" for c, k, st, t in grid)
    assert not any(st == "quantizer" for c, k, st, t in grid)


def test_reference_target_has_3_seeds_of_measurement_and_control_per_arm():
    """Filtered to sweep_type=="param": DEPTH_TARGET also equals
    REFERENCE_TARGET (500K) by design (mirrors eca.sweep.build_grid's own
    intentional duplicate), so the depth-sweep row at n_steps=8 also carries
    target_params==500000 -- it must not be counted as a reference-block
    measurement seed.

    Deliberately asserts against the LITERAL {0, 1, 2}, not the imported
    `SEEDS` constant: comparing a mutated grid against the same mutated
    constant it was built from is tautological and cannot fail (caught by
    running exactly that mutation -- shrinking SEEDS to (0, 1) -- against the
    old version of this test, which passed when it should not have)."""
    assert tuple(SEEDS) == (0, 1, 2), \
        "this test hardcodes 3 seeds independently of SEEDS -- update both if this ever changes"
    grid = build_grid(ExpConfig())
    for arm in ARMS:
        meas = [c for c, k, st, t in grid
                if c.arm == arm and k == "measurement" and t == REFERENCE_TARGET and st == "param"]
        ctrl = [c for c, k, st, t in grid
                if c.arm == arm and k == "control" and t == REFERENCE_TARGET and st == "param"]
        assert sorted(c.seed for c in meas) == [0, 1, 2], (arm, meas)
        assert sorted(c.seed for c in ctrl) == [0, 1, 2], (arm, ctrl)


def test_other_targets_have_seed_0_only_measurement_and_control():
    grid = build_grid(ExpConfig())
    other_targets = [t for t in EXPERIMENT_TARGETS if t != REFERENCE_TARGET]
    assert other_targets == [50_000, 4_000_000]
    for arm in ARMS:
        for t in other_targets:
            meas = [c for c, k, st, tt in grid
                    if c.arm == arm and k == "measurement" and tt == t]
            ctrl = [c for c, k, st, tt in grid
                    if c.arm == arm and k == "control" and tt == t]
            assert [c.seed for c in meas] == [0], (arm, t, meas)
            assert [c.seed for c in ctrl] == [0], (arm, t, ctrl)


def test_every_param_target_has_a_paired_control_per_arm():
    """C2 requirement: at EVERY parameter target, every measurement seed has
    a control counterpart -- same arm, same seed, same target, control=True."""
    grid = build_grid(ExpConfig())
    param_rows = [(c, k) for c, k, st, t in grid if st == "param"]
    meas_keys = {(c.arm, c.seed, c.d_model) for c, k in param_rows if k == "measurement"}
    ctrl_keys = {(c.arm, c.seed, c.d_model) for c, k in param_rows if k == "control"}
    assert meas_keys == ctrl_keys


def test_widths_match_build_grids_solve_d_model_per_arm_per_target():
    grid = build_grid(ExpConfig())
    for arm in ARMS:
        for t in EXPERIMENT_TARGETS:
            base = replace(ExpConfig(), arm=arm)
            expected_d = solve_d_model(t, base)
            widths = {c.d_model for c, k, st, tt in grid
                      if c.arm == arm and tt == t and st == "param"}
            assert widths == {expected_d}, (arm, t, widths, expected_d)


def test_depth_sweep_is_measurement_only_and_reused_from_sweep():
    grid = build_grid(ExpConfig())
    depth_rows = [(c, k) for c, k, st, t in grid if st == "depth"]
    assert len(depth_rows) == len(DEPTHS) == 5
    assert all(k == "measurement" for c, k in depth_rows)
    assert {c.n_steps for c, k in depth_rows} == set(DEPTHS)
    assert all(c.arm == "full" for c, k in depth_rows)


def test_positive_control_block_is_500k_seed_0_subset_5_all_arms_with_matched_baseline():
    """F1/F4: positive_control and its own positive_control_baseline share
    arm, seed, target, and train_class_subset -- differing ONLY in `control`
    -- so the baseline correctly isolates pool-difficulty bias at the
    SUBSET's seen pool, not the full pool's."""
    grid = build_grid(ExpConfig())
    pos = {c.arm: c for c, k, st, t in grid if k == "positive_control"}
    base = {c.arm: c for c, k, st, t in grid if k == "positive_control_baseline"}
    assert set(pos) == set(base) == set(ARMS)
    for arm in ARMS:
        p, b = pos[arm], base[arm]
        assert p.seed == b.seed == 0
        assert p.train_class_subset == b.train_class_subset == POSITIVE_CONTROL_TRAIN_CLASSES
        assert POSITIVE_CONTROL_TRAIN_CLASSES == 5   # F4: 5, not 20
        assert p.control is False
        assert b.control is True
        # same target (d_model) as the 500K reference block
        assert p.d_model == b.d_model
        ref_meas = next(c for c, k, st, t in grid
                         if c.arm == arm and k == "measurement" and t == REFERENCE_TARGET)
        assert p.d_model == ref_meas.d_model


def test_all_rows_share_split_seed_0():
    grid = build_grid(ExpConfig())
    assert {c.split_seed for c, k, st, t in grid} == {0}


def test_all_rows_use_the_real_sweep_step_budget():
    grid = build_grid(ExpConfig())
    assert all(c.steps == 4000 for c, k, st, t in grid)


def test_reference_target_block_comes_first_and_is_arm_interleaved():
    """Any prefix of the run sequence must be informative about all three
    arms, and the 500K reference block (the most decision-relevant rows)
    must land earliest."""
    grid = build_grid(ExpConfig())
    assert all(t == REFERENCE_TARGET for c, k, st, t in grid[:24])
    seen = set()
    first_full_coverage = None
    for i, (c, k, st, t) in enumerate(grid):
        seen.add(c.arm)
        if first_full_coverage is None and seen == set(ARMS):
            first_full_coverage = i
    assert first_full_coverage <= 2, first_full_coverage


def test_only_full_arm_rows_carry_code_health_every():
    grid = build_grid(ExpConfig())
    for c, k, st, t in grid:
        if c.arm == "full":
            assert c.code_health_every == eca.experiment.CODE_HEALTH_EVERY
        else:
            assert c.code_health_every == 0


# ---- describe_grid(): the composition summary emitted at main()'s start ----

def test_describe_grid_reports_run_count_targets_arms_seeds_and_run_kind_breakdown():
    grid = build_grid(ExpConfig())
    out = describe_grid(grid)
    assert "41 experiment runs queued" in out
    assert str(SPEC_TARGETS) in out
    assert str(EXPERIMENT_TARGETS) in out
    assert str(DROPPED_TARGETS) in out
    for arm in ARMS:
        assert arm in out
    assert "'measurement': 20" in out
    assert "'control': 15" in out
    assert "'positive_control': 3" in out
    assert "'positive_control_baseline': 3" in out


def test_describe_grid_reports_a_projected_wall_clock_in_hours():
    grid = build_grid(ExpConfig())
    out = describe_grid(grid)
    assert "projected wall-clock" in out
    assert "hours" in out
    # sanity: the approved-cut estimate is ~18h, not the pre-cut ~23.36h
    import re
    m = re.search(r"= (\d+\.\d+) hours", out)
    assert m is not None, out
    hours = float(m.group(1))
    assert 15.0 < hours < 21.0, hours


def test_describe_grid_flags_unmeasured_configs_instead_of_silently_dropping_them():
    """If a row's architecture isn't in the measured-cost table, describe_grid
    must say so explicitly rather than silently excluding it from the total
    (which would understate the projection with no visible sign)."""
    fake_cfg = replace(ExpConfig(), arm="full", d_model=9999, n_steps=8, quantizer="fsq")
    fake_grid = [(fake_cfg, "measurement", "param", 999_000_000)]
    out = describe_grid(fake_grid)
    assert "UNMEASURED" in out
    assert "9999" in out


def test_main_prints_the_grid_composition_at_start(tmp_path, monkeypatch):
    """The log itself must record what was actually run -- run() calls
    describe_grid() and prints it before executing any row."""
    calls = []
    monkeypatch.setattr(eca.experiment, "describe_grid",
                         lambda g: calls.append(g) or "FAKE COMPOSITION SUMMARY")
    monkeypatch.setattr(eca.experiment, "build_grid",
                         lambda *a, **kw: [(_tiny_cfg(arm="baseline", seed=0), "measurement", "param", 50_000)])
    out_path = str(tmp_path / "experiment.jsonl")

    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        eca.experiment.main(out_path=out_path)
    assert "FAKE COMPOSITION SUMMARY" in buf.getvalue()
    assert len(calls) == 1


# ---- main() / load() ----

def _tiny_cfg(**kw):
    base = dict(W=8, H=6, C=2, d_model=16, n_layers=1, n_heads=2, n_steps=2,
                steps=5, batch_size=4, eval_batches=1, fsq_levels=(4,) * 2)
    base.update(kw)
    return ExpConfig(**base)


def _mini_grid():
    return [
        (_tiny_cfg(arm="baseline", seed=0, control=False), "measurement", "param", 500_000),
        (_tiny_cfg(arm="full", seed=0, control=False, code_health_every=2), "measurement", "param", 500_000),
        (_tiny_cfg(arm="baseline", seed=0, control=True), "control", "param", 500_000),
        (_tiny_cfg(arm="full", seed=0, control=True, code_health_every=2), "control", "param", 500_000),
        (_tiny_cfg(arm="baseline", seed=0, control=False, train_class_subset=5), "positive_control", "param", 500_000),
        (_tiny_cfg(arm="baseline", seed=0, control=True, train_class_subset=5), "positive_control_baseline", "param", 500_000),
    ]


def test_main_writes_run_kind_sweep_type_and_target_params_per_row(tmp_path, monkeypatch):
    mini_grid = _mini_grid()
    monkeypatch.setattr(eca.experiment, "build_grid", lambda *a, **kw: mini_grid)
    out_path = str(tmp_path / "experiment.jsonl")
    rows = eca.experiment.main(out_path=out_path)

    with open(out_path) as f:
        written = [json.loads(line) for line in f if line.strip()]
    assert len(written) == 6 == len(rows)
    for (cfg, kind, st, target), row in zip(mini_grid, written):
        assert row["run_kind"] == kind
        assert row["sweep_type"] == st
        assert row["target_params"] == target
        assert row["control"] == cfg.control
        assert row["arm"] == cfg.arm
        assert "n_training_pool_rules" in row


def test_main_refuses_to_overwrite_a_nonempty_results_file(tmp_path, monkeypatch):
    monkeypatch.setattr(eca.experiment, "build_grid",
                         lambda *a, **kw: [(_tiny_cfg(arm="baseline", seed=0), "measurement", "param", 50_000)])
    out_path = tmp_path / "experiment.jsonl"
    out_path.write_text('{"already": "here"}\n')
    try:
        eca.experiment.main(out_path=str(out_path))
        assert False, "expected main() to refuse to overwrite a non-empty file"
    except FileExistsError:
        pass
    assert out_path.read_text() == '{"already": "here"}\n'
    eca.experiment.main(out_path=str(out_path), overwrite=True)
    with open(out_path) as f:
        assert len([1 for line in f if line.strip()]) == 1


def test_load_skips_undecodable_lines_with_a_count_instead_of_raising(tmp_path, capsys):
    """F: load() must skip undecodable lines with a count rather than
    raising -- a full-arm row exceeds the 8KB line buffer, so a kill
    mid-write leaves a partial line and the summary must not die on it."""
    path = tmp_path / "experiment.jsonl"
    path.write_text(
        '{"arm": "baseline", "seed": 0}\n'
        '{"arm": "full", "seed": 1, "truncated": tr\n'   # malformed, mid-write kill
        '{"arm": "ablation", "seed": 2}\n'
    )
    rows = eca.experiment.load(str(path))
    assert len(rows) == 2
    assert [r["arm"] for r in rows] == ["baseline", "ablation"]
    out = capsys.readouterr().out
    assert "skipped 1" in out


def test_load_handles_a_clean_file_without_any_warning(tmp_path, capsys):
    path = tmp_path / "experiment.jsonl"
    path.write_text('{"arm": "baseline"}\n{"arm": "full"}\n')
    rows = eca.experiment.load(str(path))
    assert len(rows) == 2
    out = capsys.readouterr().out
    assert "skipped" not in out


def test_wall_minutes_warn_threshold_is_21_not_17_6():
    """F2 note: 17.6 fired on every baseline row by construction (it was
    measured FROM baseline rows)."""
    assert WALL_MINUTES_WARN_THRESHOLD == 21


def test_t_multiplier_lookup_matches_the_documented_values():
    """F2: hardcode the t-multiplier per n rather than pulling in scipy."""
    assert T_MULTIPLIER[2] == 12.706
    assert T_MULTIPLIER[3] == 4.3027
    assert T_MULTIPLIER[4] == 3.1824
    assert T_MULTIPLIER[5] == 2.7764
    assert eca.experiment._t_multiplier(3) == 4.3027
    assert eca.experiment._t_multiplier(100) == 1.96  # else -> 1.96


# ---- experiment_summary(): hand-computed synthetic fixtures (F1, F2, F3) ----

def _row(arm, seed, run_kind, gap, bits_heldout, bits_seen, control,
         target_params=500_000, sweep_type="param", train_class_subset=0,
         code_n_used=None, code_entropy_bits=None,
         code_entropy_ceiling_bits_heldout=None, code_health_trace=None,
         wall_seconds=100.0, d_model=100, params=500_000):
    return {
        "arm": arm, "seed": seed, "run_kind": run_kind, "gap": gap,
        "bits_heldout": bits_heldout, "bits_seen": bits_seen, "control": control,
        "target_params": target_params, "sweep_type": sweep_type,
        "train_class_subset": train_class_subset,
        "code_n_used": code_n_used, "code_entropy_bits": code_entropy_bits,
        "code_entropy_ceiling_bits_heldout": code_entropy_ceiling_bits_heldout,
        "code_health_trace": code_health_trace, "wall_seconds": wall_seconds,
        "d_model": d_model, "params": params,
    }


def _write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# F2 hand-computed fixture: paired_diff = [0.01, 0.02, 0.03] -> mean=0.02,
# sample sd (n-1) = 0.01 exactly. control_gaps vary per seed.
CONTROL_GAPS = {"baseline": [-0.05, -0.04, -0.03], "ablation": [-0.04, -0.03, -0.02],
                "full": [-0.06, -0.05, -0.04]}
PAIRED_DIFFS = {"baseline": [0.06, 0.07, 0.08], "ablation": [0.03, 0.04, 0.05],
                "full": [0.01, 0.02, 0.03]}
BITS_SEEN = [1.00, 1.02, 0.98]
BITS_HELDOUT = [0.96, 1.02, 0.99]


def _full_synthetic_file(tmp_path, pos_gap=0.20, pos_baseline_gap=0.05):
    rows = []
    for arm in ARMS:
        for s in range(3):
            gap = CONTROL_GAPS[arm][s] + PAIRED_DIFFS[arm][s]
            code_kw = (dict(code_n_used=10 + s, code_entropy_bits=2.5 + 0.1 * s,
                             code_entropy_ceiling_bits_heldout=5.858,
                             code_health_trace=[{"step": 0, "code_n_used": 1}])
                       if arm == "full" else {})
            rows.append(_row(arm, s, "measurement", gap, BITS_HELDOUT[s], BITS_SEEN[s], False,
                              **code_kw))
            rows.append(_row(arm, s, "control", CONTROL_GAPS[arm][s], BITS_HELDOUT[s] - 0.01,
                              BITS_SEEN[s] - 0.01, True))
        rows.append(_row(arm, 0, "positive_control", pos_gap, 0.0, 0.0, False,
                          train_class_subset=5))
        rows.append(_row(arm, 0, "positive_control_baseline", pos_baseline_gap, 0.0, 0.0, True,
                          train_class_subset=5))
    path = str(tmp_path / "experiment.jsonl")
    _write_jsonl(path, rows)
    return path


def test_summary_prints_hand_computed_paired_diff_mean_sd_per_arm(tmp_path, capsys):
    path = _full_synthetic_file(tmp_path)
    eca.experiment.experiment_summary(path=path)
    out = capsys.readouterr().out
    assert "mean=+0.0700  sd=0.0100" in out   # baseline: [0.06,0.07,0.08]
    assert "mean=+0.0400  sd=0.0100" in out   # ablation: [0.03,0.04,0.05]
    assert "mean=+0.0200  sd=0.0100" in out   # full: [0.01,0.02,0.03]


def test_summary_uses_correct_t_multiplier_at_n_3_not_flat_2sd(tmp_path, capsys):
    """F2: at n=3, se=sd*sqrt(1/3)=0.0057735, t(2,0.975)=4.3027 ->
    interval=[mean-4.3027*se, mean+4.3027*se]. For the full arm
    (mean=0.02, sd=0.01): [0.02 - 0.024845, 0.02 + 0.024845] =
    [-0.0048, +0.0448]. The old (wrong) 2*se scale would give a visibly
    different, narrower [+0.0085, +0.0315]."""
    path = _full_synthetic_file(tmp_path)
    eca.experiment.experiment_summary(path=path)
    out = capsys.readouterr().out
    assert "[-0.0048, +0.0448]" in out
    assert "[+0.0085, +0.0315]" not in out
    assert "t(2,0.975)=4.3027" in out


def test_summary_degenerate_sd_is_described_as_a_data_corruption_check(tmp_path, capsys):
    """F2: the tripwire must be described accurately -- it is NOT a
    statistical guard (it does not bound a real false-positive rate)."""
    rows = []
    tiny_spread = {"baseline": [0.02, 0.02 + 1e-7, 0.02 - 1e-7],
                   "ablation": [0.02, 0.02 + 1e-7, 0.02 - 1e-7],
                   "full": [0.02, 0.02 + 1e-7, 0.02 - 1e-7]}
    for arm in ARMS:
        for s in range(3):
            gap = CONTROL_GAPS[arm][s] + tiny_spread[arm][s]
            rows.append(_row(arm, s, "measurement", gap, BITS_HELDOUT[s], BITS_SEEN[s], False))
            rows.append(_row(arm, s, "control", CONTROL_GAPS[arm][s], BITS_HELDOUT[s] - 0.01,
                              BITS_SEEN[s] - 0.01, True))
        rows.append(_row(arm, 0, "positive_control", 0.2, 0.0, 0.0, False, train_class_subset=5))
        rows.append(_row(arm, 0, "positive_control_baseline", 0.05, 0.0, 0.0, True, train_class_subset=5))
    path = str(tmp_path / "experiment.jsonl")
    _write_jsonl(path, rows)
    eca.experiment.experiment_summary(path=path)
    out = capsys.readouterr().out
    assert "data-corruption" in out
    assert "not a real" in out or "not interpretable" in out
    assert "resolvable (interval excludes 0): True" not in out


def test_summary_f1_positive_control_corrected_against_its_own_matched_baseline(tmp_path, capsys):
    """F1: corrected = pos['gap'] - positive_control_baseline['gap'], NOT the
    ordinary control's gap at seed 0. pos_gap=0.20, baseline_gap=0.05 ->
    corrected=+0.15, detected."""
    path = _full_synthetic_file(tmp_path, pos_gap=0.20, pos_baseline_gap=0.05)
    eca.experiment.experiment_summary(path=path)
    out = capsys.readouterr().out
    assert "corrected gap = +0.1500" in out
    assert "DETECTED the known-positive gap" in out
    # must NOT have used the ordinary control's seed-0 gap (-0.05 for
    # baseline) for the correction: that would give 0.20-(-0.05)=+0.25
    assert "corrected gap = +0.2500" not in out


def test_summary_f1_reports_instrument_failure_when_baseline_corrected_gap_not_positive(tmp_path, capsys):
    path = _full_synthetic_file(tmp_path, pos_gap=0.05, pos_baseline_gap=0.20)  # corrected = -0.15
    eca.experiment.experiment_summary(path=path)
    out = capsys.readouterr().out
    assert "DID NOT detect the known-positive gap" in out
    assert "uninterpretable" in out


def test_summary_f3_contrast_full_vs_baseline_and_full_vs_ablation(tmp_path, capsys):
    """F3: the actual C2 CONTRAST is
    (gap_full,s - control_gap_full,s) - (gap_arm,s - control_gap_arm,s), i.e.
    paired_diff(full,s) - paired_diff(arm,s). full's paired_diffs are
    [0.01,0.02,0.03]; baseline's are [0.06,0.07,0.08] -> contrast
    full-vs-baseline = [-0.05,-0.05,-0.05] exactly (mean=-0.05, sd=0,
    degenerate -- proves it's on the RIGHT scale, not accidentally reading
    raw gaps). ablation's are [0.03,0.04,0.05] -> contrast full-vs-ablation
    = [-0.02,-0.02,-0.02]."""
    path = _full_synthetic_file(tmp_path)
    eca.experiment.experiment_summary(path=path)
    out = capsys.readouterr().out
    assert "[C2 CONTRAST full vs baseline]" in out
    assert "contrast=-0.0500" in out
    assert "[C2 CONTRAST full vs ablation]" in out
    assert "contrast=-0.0200" in out


def test_summary_handles_an_entirely_missing_arm(tmp_path, capsys):
    rows = []
    for s in range(3):
        gap = CONTROL_GAPS["baseline"][s] + PAIRED_DIFFS["baseline"][s]
        rows.append(_row("baseline", s, "measurement", gap, BITS_HELDOUT[s], BITS_SEEN[s], False))
        rows.append(_row("baseline", s, "control", CONTROL_GAPS["baseline"][s],
                          BITS_HELDOUT[s] - 0.01, BITS_SEEN[s] - 0.01, True))
    path = str(tmp_path / "experiment.jsonl")
    _write_jsonl(path, rows)
    eca.experiment.experiment_summary(path=path)  # must not raise
    out = capsys.readouterr().out
    assert "NO ROWS FOUND for arm=ablation" in out
    assert "NO ROWS FOUND for arm=full" in out
    assert "nan" not in out.lower()


def test_summary_handles_a_completely_empty_file_without_raising(tmp_path, capsys):
    path = tmp_path / "experiment.jsonl"
    path.write_text("")
    eca.experiment.experiment_summary(path=str(path))  # must not raise
    out = capsys.readouterr().out
    assert "NO ROWS FOUND" in out


# ---- F1 executed for real: "the positive control cannot fail" defect ----
#
# The review's F1 finding was demonstrated by executing code, not by a
# synthetic fixture: a `control=True, train_class_subset=N` run --
# generalisation structurally impossible, since control=True trains on ALL
# 256 rules including the held ones -- still yielded a spurious positive
# corrected gap under the OLD correction (against the ordinary all-pool
# control). These two tests re-run that check by execution against the NEW
# grid/summary design.

import eca.train
from eca.data import rule_split, rule_subset


def _real_tiny(**kw):
    """Small-but-REAL architecture: genuine 88 Li-Packard-class rule split
    (not a synthetic fixture), just cheap enough to execute in a test."""
    base = dict(d_model=16, n_layers=1, n_heads=2, n_steps=2, engine_expand=1,
                steps=40, batch_size=4, eval_batches=3, fsq_levels=(4,) * 2)
    base.update(kw)
    return ExpConfig(**base)


def test_f1_positive_control_and_its_matched_baseline_score_byte_identical_eval_batches():
    """Executed check: seen_rules/held_rules and the eval rng seed depend
    only on (split_seed, seed, train_class_subset) -- NOT on `control` -- so
    a positive_control row and its positive_control_baseline partner (same
    arm/seed/split_seed/train_class_subset, differing only in `control`)
    must be scored on byte-identical seen AND held batches, for both pools.
    This is what makes F1's correction (subtracting one from the other)
    valid: only the TRAINED MODEL differs, not what it's evaluated on."""
    calls = []
    real = eca.train.sample_batch

    def spy(rng, rules, cfg):
        tok, rid = real(rng, rules, cfg)
        calls.append((tuple(rules), tok.copy()))
        return tok, rid

    import pytest
    mp = pytest.MonkeyPatch()
    mp.setattr(eca.train, "sample_batch", spy)
    try:
        cfg_pos = _real_tiny(arm="baseline", seed=0, split_seed=0, control=False,
                              train_class_subset=5)
        run_training = eca.train.run_training
        row_pos = run_training(cfg_pos)
        calls_pos = calls[-2 * cfg_pos.eval_batches:]
        calls.clear()

        cfg_base = replace(cfg_pos, control=True)
        row_base = run_training(cfg_base)
        calls_base = calls[-2 * cfg_base.eval_batches:]
    finally:
        mp.undo()

    assert len(calls_pos) == len(calls_base) == 2 * cfg_pos.eval_batches
    for (rules_p, tok_p), (rules_b, tok_b) in zip(calls_pos, calls_base):
        assert rules_p == rules_b
        assert (tok_p == tok_b).all()

    # sanity: the two rows really did train on different pools (control
    # changes n_training_pool_rules), so this isn't trivially true because
    # the runs were identical in every respect
    assert row_pos["n_training_pool_rules"] != row_base["n_training_pool_rules"]
    assert row_pos["n_training_pool_rules"] == len(
        rule_subset(cfg_pos.split_seed, cfg_pos.n_train_classes, 5))
    train_rules, held_rules = rule_split(cfg_pos.split_seed, cfg_pos.n_train_classes)
    assert row_base["n_training_pool_rules"] == len(train_rules) + len(held_rules)


def test_f1_correction_returns_exactly_zero_for_a_structurally_impossible_pair():
    """Executed check, real run_training: take TWO runs that are both
    `control=True, train_class_subset=5` -- i.e. BOTH structurally incapable
    of showing real generalisation, since training already covers the held
    pool entirely. Under F1's matched-baseline rule (same arm/seed/
    train_class_subset, differing only in `control`), correcting one against
    the other means correcting an identical config against itself: given
    CPU determinism (fixed torch.manual_seed, no nondeterministic ops), the
    two runs are bit-for-bit identical, so the corrected gap is EXACTLY
    zero -- proof the fix reports "no signal" on a case designed to have
    none, unlike the old formula (mismatched full-pool control), which the
    review measured returning +0.078 and printing "DETECTED" on exactly
    this kind of row."""
    cfg = _real_tiny(arm="baseline", seed=0, split_seed=0, control=True,
                      train_class_subset=5)
    row_a = eca.train.run_training(cfg)
    row_b = eca.train.run_training(replace(cfg))

    assert row_a["gap"] == row_b["gap"], \
        "expected CPU-deterministic replay; if this fails, determinism itself is broken"
    corrected = row_a["gap"] - row_b["gap"]
    assert corrected == 0.0

    # Contrast: the OLD (buggy) correction used the ORDINARY control's gap
    # (train_class_subset=0, scored on the full 198-rule seen pool) as the
    # baseline for a subset-trained/subset-scored row -- a seen-pool
    # mismatch. Reproduce that mismatch directly and confirm it does NOT
    # generally land at zero, i.e. the bug is real and F1's fix (matching
    # train_class_subset in the baseline) is what makes the zero above
    # meaningful rather than a coincidence.
    ordinary_control_cfg = _real_tiny(arm="baseline", seed=0, split_seed=0, control=True,
                                       train_class_subset=0)
    ordinary_control_row = eca.train.run_training(ordinary_control_cfg)
    old_style_corrected = row_a["gap"] - ordinary_control_row["gap"]
    assert old_style_corrected != 0.0, (
        "the mismatched-seen-pool (old-style) correction should generally NOT "
        "cancel to zero -- if it does, this particular seed/config coincidentally "
        "produced no bias and does not demonstrate the defect"
    )
