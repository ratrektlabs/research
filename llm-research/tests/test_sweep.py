import json

from dataclasses import replace, asdict
from eca.config import ExpConfig
from eca.models import build_model
from eca.metrics import count_parameters
from eca.sweep import solve_d_model, build_grid
import eca.sweep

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
    arms = [c.arm for c, _ in grid]
    assert arms.count("baseline") == 5
    assert arms.count("ablation") == 5
    assert arms.count("full") == 11        # 5 param + 5 depth + 1 binary variant
    assert len(grid) == 21

def test_grid_includes_the_binary_quantizer_variant():
    grid = build_grid(ExpConfig(), targets=(500_000,), depths=())
    assert any(c.quantizer == "binary" for c, _ in grid)

def test_solver_is_strictly_monotonic_in_target():
    """A larger target must solve to a STRICTLY larger width for every adjacent
    pair on the spec's own target grid. A weaker (non-strict, endpoints-only)
    version of this check passes for a solver that flatlines above some
    threshold -- e.g. one that returns the same width for both 1.5M and 4M --
    because a non-strict/endpoints check never inspects the interior pairs.
    Strict, pairwise comparison closes that hole."""
    cfg = ExpConfig(arm="full")
    targets = (50_000, 150_000, 500_000, 1_500_000, 4_000_000)
    widths = [solve_d_model(t, cfg) for t in targets]
    for a, b in zip(widths, widths[1:]):
        assert a < b, (widths, targets)

def test_grid_tags_depth_rows_with_the_right_n_steps_and_sweep_type():
    """The 5 depth-sweep rows must carry exactly the spec's n_steps grid and
    be tagged sweep_type=="depth" -- not inferred from arm=="full" alone,
    since the param sweep and the quantizer variant also use arm=="full"."""
    grid = build_grid(ExpConfig(), targets=(50_000, 150_000, 500_000, 1_500_000, 4_000_000),
                      depths=(2, 4, 8, 16, 32))
    depth_rows = [(c, t) for c, t in grid if t == "depth"]
    assert len(depth_rows) == 5
    assert sorted(c.n_steps for c, _ in depth_rows) == [2, 4, 8, 16, 32]
    assert all(c.arm == "full" for c, _ in depth_rows)

def test_grid_tags_exactly_one_quantizer_row_and_it_is_binary():
    """The binary-quantizer variant must be the ONLY row with quantizer=="binary",
    and it must be tagged sweep_type=="quantizer"."""
    grid = build_grid(ExpConfig(), targets=(50_000, 150_000, 500_000, 1_500_000, 4_000_000),
                      depths=(2, 4, 8, 16, 32))
    binary_rows = [(c, t) for c, t in grid if c.quantizer == "binary"]
    assert len(binary_rows) == 1
    cfg, sweep_type = binary_rows[0]
    assert sweep_type == "quantizer"
    quantizer_tagged = [(c, t) for c, t in grid if t == "quantizer"]
    assert quantizer_tagged == binary_rows

def test_grid_param_rows_are_tagged_param_and_cover_every_arm_five_times():
    grid = build_grid(ExpConfig(), targets=(50_000, 150_000, 500_000, 1_500_000, 4_000_000),
                      depths=(2, 4, 8, 16, 32))
    param_rows = [(c, t) for c, t in grid if t == "param"]
    assert len(param_rows) == 15
    for arm in ("baseline", "ablation", "full"):
        assert sum(1 for c, _ in param_rows if c.arm == arm) == 5

# Keys eca/plot.py actually reads off a row (grepped from eca/plot.py --
# pareto(), depth(), mi_matrix(), gap()). If any of these is missing from a
# written row, a figure crashes or silently mis-renders.
PLOT_REQUIRED_KEYS = (
    "arm", "sweep_type", "params", "flops_per_token", "bits_heldout",
    "bits_seen", "oracle_heldout", "n_steps", "mi_matrix", "quantizer",
    "d_model", "probe_exact_rule_acc", "gap",
)

def test_sweep_main_writes_the_correct_sweep_type_tag_per_row(tmp_path, monkeypatch):
    """Fix 1.4. sweep.main() is the only module with no test that executes
    it. Drive it over a miniature 3-row grid (one of each sweep_type) and
    assert the row it writes for each config carries THAT config's own tag
    -- not a hardcoded one (regression guard for the Ruling 13-family bug:
    `row["sweep_type"] = "param"` would pass every other test in this file,
    since those only check build_grid's output, never what main() writes).
    Also assert every key eca/plot.py reads is present in every row."""
    tiny = dict(W=8, H=6, C=2, d_model=8, n_layers=1, n_heads=2,
                steps=3, batch_size=4, eval_batches=1)
    cfg_param = ExpConfig(arm="baseline", n_steps=2, **tiny)
    cfg_depth = ExpConfig(arm="full", fsq_levels=(4,) * 2, n_steps=4, **tiny)
    cfg_quant = ExpConfig(arm="full", quantizer="binary", n_code_dims=2, n_steps=2, **tiny)
    mini_grid = [(cfg_param, "param"), (cfg_depth, "depth"), (cfg_quant, "quantizer")]

    monkeypatch.setattr(eca.sweep, "build_grid", lambda *a, **kw: mini_grid)

    out_path = str(tmp_path / "results.jsonl")
    rows = eca.sweep.main(out_path=out_path)

    with open(out_path) as f:
        written = [json.loads(line) for line in f if line.strip()]

    assert len(written) == 3 == len(rows)
    for (cfg, expected_tag), row in zip(mini_grid, written):
        assert row["sweep_type"] == expected_tag, (cfg.arm, expected_tag, row["sweep_type"])
        assert row["arm"] == cfg.arm
        for key in PLOT_REQUIRED_KEYS:
            assert key in row, f"row for arm={cfg.arm} tag={expected_tag} missing key {key!r}"

def test_sweep_main_refuses_to_overwrite_a_nonempty_results_file(tmp_path, monkeypatch):
    """Fix 8. sweep.main() used to open with 'w' unconditionally, destroying
    a previous (possibly ~5 hour) sweep with no backup."""
    monkeypatch.setattr(eca.sweep, "build_grid",
                         lambda *a, **kw: [(ExpConfig(W=8, H=6, C=2, d_model=8, n_layers=1,
                                                       n_heads=2, n_steps=2, steps=2,
                                                       batch_size=4, eval_batches=1,
                                                       arm="baseline"), "param")])
    out_path = tmp_path / "results.jsonl"
    out_path.write_text('{"already": "here"}\n')

    try:
        eca.sweep.main(out_path=str(out_path))
        assert False, "expected main() to refuse to overwrite a non-empty file"
    except FileExistsError:
        pass

    assert out_path.read_text() == '{"already": "here"}\n', \
        "the pre-existing file must be untouched after the refusal"

    # overwrite=True must still work
    eca.sweep.main(out_path=str(out_path), overwrite=True)
    with open(out_path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert len(rows) == 1

def test_sweep_main_warns_when_the_duplicate_config_rows_disagree(tmp_path, monkeypatch, capsys):
    """Fix 8. The deliberate duplicate-config determinism check (see
    build_grid's docstring) must actually be compared by main() -- nothing
    did before this fix."""
    cfg = ExpConfig(W=8, H=6, C=2, d_model=8, n_layers=1, n_heads=2, n_steps=2,
                     steps=2, batch_size=4, eval_batches=1, arm="baseline")
    dup_grid = [(cfg, "param"), (cfg, "depth")]
    monkeypatch.setattr(eca.sweep, "build_grid", lambda *a, **kw: dup_grid)

    calls = {"n": 0}

    def fake_run_training(c, log_every=0):
        calls["n"] += 1
        bits = 1.0 if calls["n"] == 1 else 2.0  # force the two "identical" rows to disagree
        return {"arm": c.arm, "bits_seen": bits, "bits_heldout": bits, "gap": 0.0}

    monkeypatch.setattr(eca.sweep, "run_training", fake_run_training)
    eca.sweep.main(out_path=str(tmp_path / "results.jsonl"))
    assert "determinism check FAILED" in capsys.readouterr().out

def test_sweep_main_confirms_when_the_duplicate_config_rows_agree(tmp_path, monkeypatch, capsys):
    cfg = ExpConfig(W=8, H=6, C=2, d_model=8, n_layers=1, n_heads=2, n_steps=2,
                     steps=2, batch_size=4, eval_batches=1, arm="baseline")
    dup_grid = [(cfg, "param"), (cfg, "depth")]
    monkeypatch.setattr(eca.sweep, "build_grid", lambda *a, **kw: dup_grid)
    monkeypatch.setattr(eca.sweep, "run_training",
                         lambda c, log_every=0: {"arm": c.arm, "bits_seen": 1.0,
                                                  "bits_heldout": 1.0, "gap": 0.0})
    eca.sweep.main(out_path=str(tmp_path / "results.jsonl"))
    assert "Determinism check passed" in capsys.readouterr().out

def test_grid_has_exactly_one_duplicate_config_the_intended_one():
    """DEPTH_TARGET==500_000 coincides with the middle TARGETS value, so the
    full-arm param-sweep row at target=500_000 and the depth-sweep row at
    n_steps=8 are meant to be the exact same ExpConfig -- a deliberate,
    documented determinism check (see build_grid's docstring). Assert there is
    EXACTLY one such duplicate pair in the whole grid, so an accidental
    second collision (a real bug) is caught rather than silently tolerated."""
    grid = build_grid(ExpConfig(), targets=(50_000, 150_000, 500_000, 1_500_000, 4_000_000),
                      depths=(2, 4, 8, 16, 32))
    dicts = [asdict(c) for c, _ in grid]
    seen = {}
    dup_pairs = []
    for i, d in enumerate(dicts):
        key = tuple(sorted(d.items()))
        if key in seen:
            dup_pairs.append((seen[key], i))
        else:
            seen[key] = i
    assert len(dup_pairs) == 1, dup_pairs
    i, j = dup_pairs[0]
    types = {grid[i][1], grid[j][1]}
    assert types == {"param", "depth"}
