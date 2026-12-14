import math

import numpy as np
import torch
import eca.train
from eca.config import ExpConfig
from eca.metrics import flops_per_token
from eca.train import run_training, evaluate
from eca.models import build_model
from eca.data import rule_split, rule_subset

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

def test_reported_digits_come_from_the_quantizer_not_a_reimplementation():
    """Regression guard for a plan bug: an inline inverse used the wrong shift
    for EVEN levels, collapsing 4 digits into 2 under banker's rounding, which
    would have silently corrupted the compositionality diagnostic."""
    cfg = _tiny(arm="full", fsq_levels=(4,) * 4)
    model = build_model(cfg)
    train_rules, _ = rule_split(cfg.seed, cfg.n_train_classes)
    res = evaluate(model, train_rules, cfg, np.random.default_rng(0), 2)
    expected = model.quantizer.digits(torch.as_tensor(res["_codes"])).numpy()
    assert (res["_digits"] == expected).all()
    assert res["_digits"].min() >= 0
    assert (res["_digits"] < 4).all()

def test_training_and_scoring_use_the_correct_rule_sets(monkeypatch):
    """Regression guard: swapping which rule set feeds `seen` vs `held` inverts
    the experiment's headline gap while producing entirely plausible numbers.
    Every other test in this file passes under that swap."""
    cfg = _tiny(arm="baseline", steps=4, eval_batches=1)
    train_rules, held_rules = rule_split(cfg.seed, cfg.n_train_classes)
    calls = []
    real = eca.train.sample_batch

    def spy(rng, rules, c):
        calls.append(tuple(rules))
        return real(rng, rules, c)

    monkeypatch.setattr(eca.train, "sample_batch", spy)
    run_training(cfg)

    train_calls, eval_calls = calls[:cfg.steps], calls[cfg.steps:]
    assert train_calls and all(c == tuple(train_rules) for c in train_calls), \
        "training must draw only from the training rule set"
    assert len(eval_calls) == 2, f"expected one seen + one held eval batch, got {len(eval_calls)}"
    assert eval_calls[0] == tuple(train_rules), "`seen` must be scored on the TRAINING rules"
    assert eval_calls[1] == tuple(held_rules), "`held` must be scored on the HELD-OUT rules"


def test_code_charge_wire_matches_model_code_bits_for_every_arm(monkeypatch):
    """Fix 1.1. `evaluate()` must always charge `model.code_bits` -- non-zero
    for arm='full', exactly 0.0 for 'baseline' and 'ablation'. This must
    catch BOTH a dropped charge (full stops paying) and an over-charge (the
    ablation gets billed the full-arm rate while its row still reports
    code_bits: 0.0)."""
    real = eca.train.rollout_bits_per_token
    for arm in ("baseline", "ablation", "full"):
        calls = []

        def spy(logits, tokens, cfg, code_bits=0.0, _calls=calls):
            _calls.append(code_bits)
            return real(logits, tokens, cfg, code_bits)

        monkeypatch.setattr(eca.train, "rollout_bits_per_token", spy)
        cfg = _tiny(arm=arm, fsq_levels=(4,) * 4, steps=4, eval_batches=2)
        expected = float(build_model(cfg).code_bits)
        run_training(cfg)

        assert calls, f"rollout_bits_per_token was never called for arm={arm}"
        assert all(c == expected for c in calls), (arm, calls, expected)
        if arm == "full":
            assert expected > 0.0
        else:
            assert expected == 0.0


def test_flops_per_token_wire_matches_arm_and_is_distinct_across_arms():
    """Fix 1.2. Catches a hardcoded flops_per_token(cfg, "baseline") call:
    that mutation both breaks the per-arm identity for ablation/full AND
    collapses all three arms to the same value."""
    values = {}
    for arm in ("baseline", "ablation", "full"):
        cfg = _tiny(arm=arm, fsq_levels=(4,) * 4, steps=4, eval_batches=1)
        out = run_training(cfg)
        assert out["flops_per_token"] == flops_per_token(cfg, cfg.arm)
        values[arm] = out["flops_per_token"]
    assert len(set(values.values())) == 3, values


def test_seen_and_held_eval_passes_draw_identical_initial_conditions(monkeypatch):
    """Fix 2. Consuming one shared eval_rng sequentially (the old behaviour)
    scores `seen` and `held` on DIFFERENT initial conditions, adding
    unpaired noise to the headline `gap` (measured at +-0.041 95% CI)."""
    cfg = _tiny(arm="baseline", steps=2, eval_batches=1)
    calls = []
    real = eca.train.sample_batch

    def spy(rng, rules, c):
        tok, rid = real(rng, rules, c)
        calls.append(tok[:, : c.W].copy())
        return tok, rid

    monkeypatch.setattr(eca.train, "sample_batch", spy)
    run_training(cfg)

    # calls = [cfg.steps training draws..., seen eval draw, held eval draw]
    seen_init, held_init = calls[-2], calls[-1]
    assert np.array_equal(seen_init, held_init), \
        "seen and held eval passes must draw identical initial conditions"


def test_ce_bits_equals_bits_minus_code_charge_for_every_arm():
    """Fix 4. ce_bits_* must be exactly bits_* minus the code charge, and for
    arms that pay no code charge the two must be identical."""
    for arm in ("baseline", "ablation", "full"):
        cfg = _tiny(arm=arm, fsq_levels=(4,) * 4, steps=4, eval_batches=1)
        out = run_training(cfg)
        assert out["ce_bits_seen"] == out["bits_seen"] - out["code_bits_per_token"]
        assert out["ce_bits_heldout"] == out["bits_heldout"] - out["code_bits_per_token"]
        if arm in ("baseline", "ablation"):
            assert out["ce_bits_seen"] == out["bits_seen"]
            assert out["ce_bits_heldout"] == out["bits_heldout"]


def test_seen_pool_diagnostics_reported_for_full_arm_only():
    """Fix 5. Every arm reports the same key set (None where inapplicable),
    but only the full arm -- which actually has a code -- fills them in."""
    full_out = run_training(_tiny(arm="full", fsq_levels=(4,) * 4, eval_batches=2))
    for key in ("mi_matrix_seen", "probe_exact_rule_acc_seen", "code_n_used_seen",
                "code_entropy_bits_seen", "code_entropy_ceiling_bits_seen",
                "code_entropy_ceiling_bits_heldout"):
        assert full_out[key] is not None, key

    for arm in ("baseline", "ablation"):
        out = run_training(_tiny(arm=arm, eval_batches=2))
        for key in ("mi_matrix_seen", "probe_exact_rule_acc_seen", "code_n_used_seen",
                    "code_entropy_bits_seen", "code_entropy_ceiling_bits_seen",
                    "code_entropy_ceiling_bits_heldout"):
            assert out[key] is None, (arm, key)


def test_code_entropy_ceiling_matches_the_pool_size_not_the_eval_draw():
    """Controller Ruling 14. code_entropy_ceiling_bits_* must equal
    log2(distinct rules the POOL CONTAINS) -- not log2(distinct rule ids
    that happened to appear in the eval draw). The sample-based definition
    is a function of eval_batches and reads low whenever the draw
    under-samples the pool; the pool-based ceiling is exact."""
    cfg = _tiny(arm="full", fsq_levels=(4,) * 4, eval_batches=3)
    train_rules, held_rules = rule_split(cfg.seed, cfg.n_train_classes)

    out = run_training(cfg)
    assert out["code_entropy_ceiling_bits_heldout"] == math.log2(len(held_rules))
    assert out["code_entropy_ceiling_bits_seen"] == math.log2(len(train_rules))


def test_code_entropy_ceiling_is_independent_of_eval_batches():
    """Controller Ruling 14. The whole point of the pool-based definition is
    that it does NOT depend on how many eval batches were drawn -- the old
    sample-based definition did, since a bigger draw sees more distinct
    rules. Compute at two different eval_batches and assert equality."""
    small = run_training(_tiny(arm="full", fsq_levels=(4,) * 4, eval_batches=1))
    large = run_training(_tiny(arm="full", fsq_levels=(4,) * 4, eval_batches=6))
    assert small["code_entropy_ceiling_bits_heldout"] == large["code_entropy_ceiling_bits_heldout"]
    assert small["code_entropy_ceiling_bits_seen"] == large["code_entropy_ceiling_bits_seen"]


def test_control_flag_trains_on_all_256_rules_but_scores_unchanged(monkeypatch):
    """Part 1a. With control=False, training draws exactly from train_rules,
    and the two eval calls are train_rules then held_rules (unchanged).
    With control=True, training draws from ALL 256 rules, but the eval
    calls are IDENTICAL to the control=False case -- scoring must not move.
    This is the exact bug class (swapping which rule set feeds training vs
    scoring) that passed 87 tests earlier on this branch."""
    cfg_base = _tiny(arm="baseline", steps=4, eval_batches=1)
    train_rules, held_rules = rule_split(cfg_base.seed, cfg_base.n_train_classes)
    all_rules = sorted(set(train_rules) | set(held_rules))
    real = eca.train.sample_batch

    def run_and_capture(control):
        calls = []

        def spy(rng, rules, c):
            calls.append(tuple(rules))
            return real(rng, rules, c)

        monkeypatch.setattr(eca.train, "sample_batch", spy)
        cfg = _tiny(arm="baseline", steps=4, eval_batches=1, control=control)
        out = run_training(cfg)
        return calls, out

    calls, out = run_and_capture(control=False)
    train_calls, eval_calls = calls[:cfg_base.steps], calls[cfg_base.steps:]
    assert all(c == tuple(train_rules) for c in train_calls)
    assert eval_calls == [tuple(train_rules), tuple(held_rules)]
    assert out["control"] is False

    calls, out = run_and_capture(control=True)
    train_calls, eval_calls = calls[:cfg_base.steps], calls[cfg_base.steps:]
    assert all(c == tuple(all_rules) for c in train_calls), \
        "control=True must train on all 256 rules"
    assert eval_calls == [tuple(train_rules), tuple(held_rules)], \
        "control=True must NOT change which pool seen/held are scored on"
    assert out["control"] is True


def test_code_health_trace_records_at_every_multiple_of_code_health_every():
    """Part 1d. code_health_every>0 with a quantiser must record
    {'step','code_n_used','code_entropy_bits','n_samples'} at every multiple
    of that many steps (plus, per the review's item 3, the final step -- here
    step 9 is already a multiple of 3, so this test alone doesn't exercise
    that; see test_code_health_trace_always_records_the_final_step),
    measured from training-time codes (no extra eval batches)."""
    cfg = _tiny(arm="full", fsq_levels=(4,) * 4, steps=10, code_health_every=3)
    out = run_training(cfg)
    trace = out["code_health_trace"]
    assert trace is not None
    assert [pt["step"] for pt in trace] == [0, 3, 6, 9]
    for pt in trace:
        assert set(pt) == {"step", "code_n_used", "code_entropy_bits", "n_samples"}
        assert pt["code_n_used"] >= 1
        assert pt["code_entropy_bits"] >= 0.0
        assert pt["n_samples"] >= pt["code_n_used"]


def test_code_health_trace_always_records_the_final_step():
    """Review item 3: the trace must record the FINAL step even when
    code_health_every does not divide (steps - 1) -- e.g. the real sweep
    budget steps=4000, code_health_every=500 records 0..3500 and would never
    record 3999 without this. Here steps=10, code_health_every=4: without
    the fix the trace is [0, 4, 8] and never reaches step 9."""
    cfg = _tiny(arm="full", fsq_levels=(4,) * 4, steps=10, code_health_every=4)
    out = run_training(cfg)
    steps_recorded = [pt["step"] for pt in out["code_health_trace"]]
    assert steps_recorded[-1] == cfg.steps - 1 == 9, steps_recorded
    assert steps_recorded == [0, 4, 8, 9], steps_recorded


def test_code_health_trace_accumulates_over_recent_batches_not_just_one():
    """Review item 2: code_health_trace used to be computed from a single
    batch_size-sample training batch, so code_n_used <= batch_size and
    code_entropy_bits <= log2(batch_size) ALWAYS -- a code that had actually
    recovered to many more distinct codes would still read as collapsed.
    With a small batch_size and a reading accumulated over several
    consecutive batches, n_samples (and potentially code_n_used) must be
    able to exceed batch_size."""
    cfg = _tiny(arm="full", fsq_levels=(4,) * 6, batch_size=2, steps=20,
                code_health_every=1)
    out = run_training(cfg)
    trace = out["code_health_trace"]
    assert trace, "expected a non-empty trace"
    assert max(pt["n_samples"] for pt in trace) > cfg.batch_size, (
        "n_samples must be able to exceed batch_size once several batches "
        "have accumulated -- a single-batch reading cannot")
    # every trace entry must report a sample size that is never silently
    # comparable to a fixed ceiling computed for a different sample size
    for pt in trace:
        assert pt["n_samples"] % cfg.batch_size == 0
        assert pt["code_n_used"] <= pt["n_samples"]


def test_code_health_trace_is_none_when_disabled_or_no_quantizer():
    """Part 1d. code_health_trace must be None (not []) when tracking is off,
    and None for arms without a quantiser even if code_health_every is set,
    so the schema stays uniform across arms."""
    cfg_off = _tiny(arm="full", fsq_levels=(4,) * 4, steps=6, code_health_every=0)
    assert run_training(cfg_off)["code_health_trace"] is None

    for arm in ("baseline", "ablation"):
        cfg = _tiny(arm=arm, steps=6, code_health_every=2)
        assert run_training(cfg)["code_health_trace"] is None


def test_excess_bits_heldout_is_computed_from_the_heldout_oracle_not_the_seen_oracle(monkeypatch):
    """Part 1c regression guard. excess_bits_seen/heldout must each be
    computed from their OWN pool's oracle. Mutating heldout to subtract
    seen['oracle'] instead of held['oracle'] is a plausible copy-paste bug
    that produces a plausible-looking number. Fake evaluate() to return
    DISTINCT, known oracle values for the seen vs held calls so the
    assertion cannot pass by coincidence (the real oracle can tie at tiny
    configs -- this test must not depend on that not happening)."""
    cfg = _tiny(arm="baseline", steps=2, eval_batches=1)
    calls = {"n": 0}

    def fake_evaluate(model, rules, c, rng, n_batches):
        calls["n"] += 1
        # 1st call is `seen`, 2nd is `held` (see run_training's call order).
        return {"bits": 1.0, "oracle": 0.2 if calls["n"] == 1 else 0.5}

    monkeypatch.setattr(eca.train, "evaluate", fake_evaluate)
    out = run_training(cfg)
    assert out["excess_bits_seen"] == 1.0 - 0.2
    assert out["excess_bits_heldout"] == 1.0 - 0.5

def test_eca_threads_env_var_is_respected(monkeypatch):
    """Part 1c regression guard. ECA_THREADS must actually reach
    torch.set_num_threads -- a hardcoded value would silently ignore the
    env var while still passing every other test."""
    monkeypatch.setenv("ECA_THREADS", "3")
    calls = []

    def spy(n):
        calls.append(n)

    monkeypatch.setattr(eca.train.torch, "set_num_threads", spy)
    run_training(_tiny(arm="baseline", steps=2))
    assert calls and calls[0] == 3, calls


# ---- Critical A: the seed changes the SPLIT, not just the initialisation ----

def test_run_training_uses_split_seed_not_seed_for_the_rule_split(monkeypatch):
    """Critical A. `eca/train.py` used to call `rule_split(cfg.seed, ...)`,
    so seeds 0/1/2 produced DIFFERENT train/held partitions (198/58, 206/50,
    207/49 rules -- confirmed by direct measurement). Spy on
    `eca.train.rule_split` to capture the exact `seed` arg it is invoked
    with: it must be `cfg.split_seed`, not `cfg.seed`, regardless of what
    `cfg.seed` is."""
    calls = []
    real = eca.train.rule_split

    def spy(seed, n_train_classes):
        calls.append(seed)
        return real(seed, n_train_classes)

    monkeypatch.setattr(eca.train, "rule_split", spy)

    run_training(_tiny(arm="baseline", steps=2, eval_batches=1, seed=0, split_seed=5))
    run_training(_tiny(arm="baseline", steps=2, eval_batches=1, seed=1, split_seed=5))

    assert calls == [5, 5], calls


def test_split_is_invariant_to_seed_and_varies_with_split_seed(monkeypatch):
    """Critical A, behavioural version: two configs sharing split_seed but
    differing in seed must train/eval on the IDENTICAL rule pools; two
    configs sharing seed but differing in split_seed must NOT."""
    def pools_used(seed, split_seed):
        calls = []
        real = eca.train.sample_batch

        def spy(rng, rules, c):
            calls.append(tuple(rules))
            return real(rng, rules, c)

        monkeypatch.setattr(eca.train, "sample_batch", spy)
        cfg = _tiny(arm="baseline", steps=2, eval_batches=1, seed=seed, split_seed=split_seed)
        run_training(cfg)
        # calls = [training draws..., seen eval, held eval]
        return calls[-2], calls[-1]

    same_split_seed0 = pools_used(seed=0, split_seed=7)
    same_split_seed1 = pools_used(seed=1, split_seed=7)
    assert same_split_seed0 == same_split_seed1, \
        "same split_seed must give the identical train/held pools regardless of seed"

    diff_split = pools_used(seed=0, split_seed=8)
    assert diff_split != same_split_seed0, \
        "different split_seed must give a different train/held pool"


def test_default_split_seed_reproduces_the_documented_198_58_split():
    """Critical A: behaviour at the defaults must be unchanged (seed 0 ->
    198/58 rules)."""
    cfg = _tiny(arm="baseline", steps=2, eval_batches=1)
    assert cfg.split_seed == 0
    train_rules, held_rules = rule_split(cfg.split_seed, cfg.n_train_classes)
    assert (len(train_rules), len(held_rules)) == (198, 58)


def test_n_train_and_n_held_rules_are_echoed_in_every_row():
    """Critical A: n_train_rules/n_held_rules must be recoverable from every
    row (previously unrecoverable for baseline/ablation rows, since the
    ceiling fields are None there) -- this is the field most needed to
    diagnose a seed-changes-the-split-class bug post hoc."""
    for arm in ("baseline", "ablation", "full"):
        cfg = _tiny(arm=arm, fsq_levels=(4,) * 4, steps=2, eval_batches=1, split_seed=1)
        out = run_training(cfg)
        train_rules, held_rules = rule_split(cfg.split_seed, cfg.n_train_classes)
        assert out["n_train_rules"] == len(train_rules) == 206
        assert out["n_held_rules"] == len(held_rules) == 50
        assert out["split_seed"] == 1


def test_n_training_pool_rules_reflects_the_actual_training_draw():
    """F4/data-integrity fix (merged-experiment review): every row must
    report the pool the model ACTUALLY trained on -- n_train_rules/
    n_held_rules describe the SPLIT (always 198/58 at the defaults) and stay
    constant even when control=True trains on 256 rules or
    train_class_subset restricts training to a handful of classes. Before
    this fix, n_training_pool_rules did not exist and every row's only
    pool-size fields (n_train_rules/n_held_rules) read 198/58 regardless of
    what was actually trained on."""
    cfg = _tiny(arm="baseline", steps=2, eval_batches=1)
    out = run_training(cfg)
    train_rules, held_rules = rule_split(cfg.split_seed, cfg.n_train_classes)
    assert out["n_training_pool_rules"] == len(train_rules)

    cfg_ctrl = _tiny(arm="baseline", steps=2, eval_batches=1, control=True)
    out_ctrl = run_training(cfg_ctrl)
    assert out_ctrl["n_training_pool_rules"] == len(train_rules) + len(held_rules)

    cfg_subset = _tiny(arm="baseline", steps=2, eval_batches=1, train_class_subset=2)
    out_subset = run_training(cfg_subset)
    subset_rules = rule_subset(cfg_subset.split_seed, cfg_subset.n_train_classes, 2)
    assert out_subset["n_training_pool_rules"] == len(subset_rules)
    assert out_subset["n_training_pool_rules"] < len(train_rules)


# ---- Positive control: train_class_subset ----

def test_train_class_subset_restricts_training_and_seen_pool_but_leaves_held_alone(monkeypatch):
    """New positive control mechanism. When train_class_subset > 0, training
    AND the `seen` scoring draw must pull only from the first N training
    classes (deterministic order); `held` must be completely untouched."""
    cfg = _tiny(arm="baseline", steps=4, eval_batches=1, train_class_subset=2)
    train_rules, held_rules = rule_split(cfg.split_seed, cfg.n_train_classes)
    subset_rules = rule_subset(cfg.split_seed, cfg.n_train_classes, cfg.train_class_subset)
    assert 0 < len(subset_rules) < len(train_rules)

    calls = []
    real = eca.train.sample_batch

    def spy(rng, rules, c):
        calls.append(tuple(rules))
        return real(rng, rules, c)

    monkeypatch.setattr(eca.train, "sample_batch", spy)
    run_training(cfg)

    train_calls, eval_calls = calls[:cfg.steps], calls[cfg.steps:]
    assert all(c == tuple(subset_rules) for c in train_calls), \
        "training must draw only from the reduced subset when train_class_subset>0"
    assert eval_calls == [tuple(subset_rules), tuple(held_rules)], \
        "`seen` must be scored on the subset; `held` must be unchanged"


def test_train_class_subset_zero_is_a_no_op():
    """train_class_subset=0 (the default) must reproduce the un-subsetted
    behaviour exactly -- no accidental narrowing at the default."""
    cfg_default = _tiny(arm="baseline", steps=2, eval_batches=1)
    cfg_explicit_zero = _tiny(arm="baseline", steps=2, eval_batches=1, train_class_subset=0)
    train_rules, _ = rule_split(cfg_default.split_seed, cfg_default.n_train_classes)
    assert cfg_default.train_class_subset == 0
    out = run_training(cfg_explicit_zero)
    assert out["n_train_rules"] == len(train_rules)


# ---- Collapse-diagnosis: code_entropy_bonus (hypothesis 2) ----

def test_code_entropy_bonus_is_subtracted_from_the_training_loss(monkeypatch):
    """The bonus must be SUBTRACTED from the loss, scaled by the configured
    coefficient, and only computed when the arm actually has a quantiser and
    the coefficient is nonzero. Verified by forcing a known constant entropy
    reading and checking the two runs' initial_train_loss differ by exactly
    coefficient * constant -- catches a dropped wire, a flipped sign, and an
    ignored coefficient, not just "was it called"."""
    import eca.quantizers as q
    calls = []

    def fake_entropy(self, z, tau=0.5):
        calls.append(1)
        return torch.tensor(100.0)

    monkeypatch.setattr(q.FSQ, "soft_batch_entropy_bits", fake_entropy)

    cfg_off = _tiny(arm="full", fsq_levels=(4,) * 4, steps=5, code_entropy_bonus=0.0)
    cfg_on = _tiny(arm="full", fsq_levels=(4,) * 4, steps=5, code_entropy_bonus=2.0)

    out_off = run_training(cfg_off)
    assert not calls, "soft_batch_entropy_bits must not be called when the bonus is disabled"

    out_on = run_training(cfg_on)
    assert calls, "soft_batch_entropy_bits must be called when the bonus is enabled"

    diff = out_off["initial_train_loss"] - out_on["initial_train_loss"]
    assert abs(diff - 200.0) < 1e-3, diff


def test_code_entropy_bonus_is_a_noop_for_arms_without_a_quantizer(monkeypatch):
    """ablation/baseline have no quantiser; the bonus coefficient must never
    be applied to them even if left nonzero by mistake."""
    import eca.quantizers as q
    calls = []
    monkeypatch.setattr(q.FSQ, "soft_batch_entropy_bits",
                         lambda self, z, tau=0.5: calls.append(1) or torch.tensor(100.0))
    for arm in ("baseline", "ablation"):
        run_training(_tiny(arm=arm, steps=3, code_entropy_bonus=5.0))
    assert not calls
