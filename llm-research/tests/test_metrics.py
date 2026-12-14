import math
import torch
from eca.config import ExpConfig
from eca.metrics import rollout_bits_per_token, count_parameters
from eca.models import build_model

def test_uniform_logits_cost_exactly_one_bit_per_token():
    cfg = ExpConfig()
    logits = torch.zeros(4, cfg.T, 2)
    tokens = torch.randint(0, 2, (4, cfg.T))
    b = rollout_bits_per_token(logits, tokens, cfg)
    assert torch.allclose(b, torch.ones(4), atol=1e-6)

def test_code_charge_is_amortised_over_rollout_tokens():
    cfg = ExpConfig()
    logits = torch.zeros(2, cfg.T, 2)
    tokens = torch.randint(0, 2, (2, cfg.T))
    b = rollout_bits_per_token(logits, tokens, cfg, code_bits=16.0)
    expected = 1.0 + 16.0 / cfg.rollout_tokens
    assert torch.allclose(b, torch.full((2,), expected), atol=1e-6)

def test_perfect_prediction_costs_nothing():
    cfg = ExpConfig()
    tokens = torch.randint(0, 2, (2, cfg.T))
    logits = torch.full((2, cfg.T, 2), -30.0)
    logits.scatter_(2, tokens.unsqueeze(-1), 30.0)
    assert rollout_bits_per_token(logits, tokens, cfg).max() < 1e-4

def test_context_rows_are_excluded_from_scoring():
    """Garbage predictions on context rows must not change the score."""
    cfg = ExpConfig()
    tokens = torch.randint(0, 2, (1, cfg.T))
    logits = torch.full((1, cfg.T, 2), -30.0)
    logits.scatter_(2, tokens.unsqueeze(-1), 30.0)
    good = rollout_bits_per_token(logits, tokens, cfg)
    logits[:, : cfg.C * cfg.W] = torch.randn(1, cfg.C * cfg.W, 2) * 10
    assert torch.allclose(good, rollout_bits_per_token(logits, tokens, cfg), atol=1e-6)

def test_count_parameters_matches_manual_sum():
    m = build_model(ExpConfig(arm="baseline", d_model=32, n_layers=2))
    assert count_parameters(m) == sum(p.numel() for p in m.parameters() if p.requires_grad)

def test_count_parameters_includes_the_encoder_submodule():
    """Fix 1.3. arm='baseline' has no encoder, so a filter that silently
    drops a submodule (e.g. everything under `encoder.`) can't be caught by
    testing baseline alone. Use arm='full', which does have one, and check
    BOTH that count_parameters matches the fully unfiltered sum AND that it
    strictly exceeds the same model's count with the encoder excluded."""
    m = build_model(ExpConfig(arm="full", d_model=32, n_layers=2, fsq_levels=(4,) * 4))
    unfiltered = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert count_parameters(m) == unfiltered

    without_encoder = sum(p.numel() for n, p in m.named_parameters()
                           if p.requires_grad and not n.startswith("encoder."))
    assert without_encoder > 0, "test setup: model has no encoder parameters at all"
    assert count_parameters(m) > without_encoder

from eca.metrics import forward_flops, flops_per_token

def test_expander_block_flops_match_hand_calculation():
    """One block: qkv+out projections 8*T*d^2, MLP 16*T*d^2, attention 4*T^2*d."""
    cfg = ExpConfig(arm="baseline", d_model=64, n_layers=1, W=4, H=5, C=2)
    T, d = cfg.T, cfg.d_model
    expected_block = 8 * T * d * d + 16 * T * d * d + 4 * T * T * d
    expected_head = 2 * T * d * 2
    assert forward_flops(cfg, "baseline") == expected_block + expected_head

def test_flops_scale_linearly_with_expander_depth():
    # NOTE: brief used n_layers=1,2,4 (unequal deltas of 1 and 2), which makes
    # b-a==c-b unsatisfiable for ANY implementation linear in n_layers --
    # verified against the brief's own reference formula. Using equally
    # spaced depths (1,2,3) here so the test actually exercises linearity.
    a = forward_flops(ExpConfig(arm="baseline", d_model=64, n_layers=1), "baseline")
    b = forward_flops(ExpConfig(arm="baseline", d_model=64, n_layers=2), "baseline")
    c = forward_flops(ExpConfig(arm="baseline", d_model=64, n_layers=3), "baseline")
    assert b - a == c - b

def test_engine_flops_scale_linearly_with_n_steps():
    """The parameter lock is free in parameters but NOT in FLOPs.
    This is the whole reason the FLOPs axis exists."""
    f = lambda n: forward_flops(ExpConfig(arm="ablation", d_model=64, n_steps=n), "ablation")
    assert f(4) - f(2) == f(8) - f(6)
    assert f(8) > f(2)

def test_full_arm_costs_more_than_ablation():
    cfg_a = ExpConfig(arm="ablation", d_model=64)
    cfg_f = ExpConfig(arm="full", d_model=64)
    assert forward_flops(cfg_f, "full") > forward_flops(cfg_a, "ablation")

def test_attention_pool_costs_more_than_mean_pool():
    """Collapse-diagnosis fix (hypothesis 4): encoder_pool='attention' adds
    a real cross-attention pass over the context block and must be charged
    for it -- otherwise switching pooling mode would look free on the FLOPs
    Pareto axis, which it is not."""
    cfg_mean = ExpConfig(arm="full", d_model=64, encoder_pool="mean")
    cfg_attn = ExpConfig(arm="full", d_model=64, encoder_pool="attention")
    assert forward_flops(cfg_attn, "full") > forward_flops(cfg_mean, "full")

def test_flops_per_token_divides_by_T():
    cfg = ExpConfig(arm="baseline", d_model=64)
    assert flops_per_token(cfg, "baseline") == forward_flops(cfg, "baseline") / cfg.T

def test_shared_backbone_charge_is_identical_across_arms():
    """The FLOPs axis only answers 'is the weight-tied arm cheating on compute?'
    if every arm is charged exactly the same amount for the shared Expander
    backbone. An arm-specific miscount would rig that comparison silently --
    nothing else in the results would look anomalous. Pin each arm-to-arm
    delta to exactly the module the next arm adds, using the same private
    helpers forward_flops uses internally, so the shared backbone term is
    forced to cancel identically in the subtraction."""
    from eca.metrics import _engine, _transformer_block, _linear
    cfg = ExpConfig(d_model=64)
    base = forward_flops(cfg, "baseline")
    abln = forward_flops(cfg, "ablation")
    full = forward_flops(cfg, "full")

    engine_term = _engine(cfg.H, cfg.d_model, cfg.engine_expand, cfg.n_steps)
    assert abln - base == engine_term

    n_dims = len(cfg.fsq_levels) if cfg.quantizer == "fsq" else cfg.n_code_dims
    encoder_term = (_transformer_block(cfg.context_tokens, cfg.d_model)
                    + _linear(1, cfg.d_model, n_dims)
                    + _linear(1, n_dims, cfg.d_model))
    assert full - abln == encoder_term
