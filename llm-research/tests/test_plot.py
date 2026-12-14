import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import eca.plot


def _row(**kw):
    base = dict(arm="full", d_model=64, quantizer="fsq", sweep_type="param",
                bits_heldout=1.0, mi_matrix=[[0.0]], probe_exact_rule_acc=0.5)
    base.update(kw)
    return base


def test_mi_matrix_picks_the_best_param_sweep_row_not_the_binary_variant(tmp_path):
    """Part 1c regression guard. eca/plot.py's mi_matrix() must restrict its
    row selection to sweep_type=="param" before taking the min over
    bits_heldout. The binary quantizer's uniform code charge is 0.0238 b/t
    lower than FSQ's, so at IDENTICAL model quality the binary variant's row
    always wins an unfiltered `min` -- give it a strictly lower bits_heldout
    here so an unfiltered min would incorrectly pick it."""
    row_param = _row(quantizer="fsq", bits_heldout=1.0, d_model=64)
    row_quantizer_variant = _row(quantizer="binary", sweep_type="quantizer",
                                  bits_heldout=0.9, d_model=999)
    rows = [row_param, row_quantizer_variant]

    eca.plot.mi_matrix(rows, path=str(tmp_path / "mi.png"))

    title = plt.gcf().axes[0].get_title()
    assert "quantizer=fsq" in title, title
    assert "999" not in title, title


def test_plot_main_calls_gap(monkeypatch):
    """Part 1c regression guard. main()'s call to gap(rows) is easy to drop
    silently (no other function's output depends on it) -- assert it is
    actually wired in."""
    rows = [_row()]
    calls = []
    monkeypatch.setattr(eca.plot, "load", lambda: rows)
    monkeypatch.setattr(eca.plot, "pareto", lambda r: calls.append(("pareto", r)))
    monkeypatch.setattr(eca.plot, "depth", lambda r: calls.append(("depth", r)))
    monkeypatch.setattr(eca.plot, "mi_matrix", lambda r: calls.append(("mi_matrix", r)))
    monkeypatch.setattr(eca.plot, "gap", lambda r: calls.append(("gap", r)))

    eca.plot.main()

    names = [c[0] for c in calls]
    assert "gap" in names, names
    assert all(c[1] is rows for c in calls)
