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


def test_linear_probe_uses_a_held_out_split_not_train_equals_test():
    """Part 1c regression guard. linear_probe must score on samples the
    probe never trained on. With n=40 samples and D=32 pure-noise features,
    there is essentially no true signal, but a probe evaluated on its own
    training data (train==test) can memorise the noise and score near 1.0.
    A correct held-out split must score near chance. The existing probe
    tests (n=4000, D=8) have no memorisation capacity to detect this --
    that is exactly why they didn't catch it."""
    import torch
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n, D = 40, 32
    rule_ids = rng.integers(0, 256, n)
    codes = rng.normal(size=(n, D))
    res = linear_probe(codes, rule_ids, steps=400)
    # Pure noise, correctly held out: per-bit accuracy near chance (0.5).
    assert max(res["per_bit_acc"]) < 0.85, res["per_bit_acc"]
