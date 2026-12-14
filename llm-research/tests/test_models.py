import torch
from eca.config import ExpConfig
from eca.models import Expander, BaselineModel

def test_baseline_output_shape():
    cfg = ExpConfig(d_model=32, n_layers=2, n_heads=4, batch_size=2)
    m = BaselineModel(cfg)
    tokens = torch.randint(0, 2, (2, cfg.T))
    assert m(tokens).shape == (2, cfg.T, 2)
    assert m.code_bits == 0.0

def test_baseline_is_causal():
    """Changing token t must not change logits at positions <= t."""
    torch.manual_seed(0)
    cfg = ExpConfig(d_model=32, n_layers=2, n_heads=4)
    m = BaselineModel(cfg).eval()
    tokens = torch.randint(0, 2, (1, cfg.T))
    a = m(tokens)
    t = 300
    tokens2 = tokens.clone()
    tokens2[0, t] = 1 - tokens2[0, t]
    b = m(tokens2)
    assert torch.allclose(a[0, : t + 1], b[0, : t + 1], atol=1e-5), "leak: future token visible"
    assert not torch.allclose(a[0, t + 1], b[0, t + 1], atol=1e-5), "token had no effect at all"

def test_expander_accepts_and_uses_conditioning():
    torch.manual_seed(0)
    cfg = ExpConfig(d_model=32, n_layers=1, n_heads=4)
    e = Expander(cfg, n_layers=1).eval()
    tokens = torch.randint(0, 2, (1, cfg.T))
    a = e(tokens, cond=None)
    b = e(tokens, cond=torch.randn(1, cfg.T, cfg.d_model))
    assert not torch.allclose(a, b, atol=1e-5)

def test_parameter_count_grows_with_width_and_depth():
    n = lambda m: sum(p.numel() for p in m.parameters())
    small = n(BaselineModel(ExpConfig(d_model=32, n_layers=2)))
    wide = n(BaselineModel(ExpConfig(d_model=64, n_layers=2)))
    deep = n(BaselineModel(ExpConfig(d_model=32, n_layers=4)))
    assert wide > small and deep > small

from eca.models import TransitionModel, ContextEncoder, build_model

def test_ablation_and_full_differ_only_by_the_code():
    cfg = ExpConfig(d_model=32, n_layers=1, n_heads=4)
    abl = TransitionModel(cfg, use_code=False)
    full = TransitionModel(cfg, use_code=True)
    assert abl.code_bits == 0.0
    assert full.code_bits == cfg.code_bits == 16.0
    abl_names = {n for n, _ in abl.named_parameters()}
    full_names = {n for n, _ in full.named_parameters()}
    # the ablation's parameters are a strict subset; the extra ones are the code path
    assert abl_names < full_names
    assert all(n.startswith(("encoder", "code_proj")) for n in full_names - abl_names)


# ---- Collapse-diagnosis: encoder_pool (hypothesis 4) ----

def test_context_encoder_attention_pool_output_shape():
    cfg = ExpConfig(d_model=32, n_heads=4, encoder_pool="attention")
    enc = ContextEncoder(cfg, n_dims=8)
    ctx = torch.randint(0, 2, (3, cfg.C * cfg.W))
    assert enc(ctx).shape == (3, 8)

def test_context_encoder_rejects_unknown_pool():
    import pytest
    cfg = ExpConfig(d_model=32, n_heads=4, encoder_pool="max")
    with pytest.raises(AssertionError):
        ContextEncoder(cfg, n_dims=8)

def test_context_encoder_attention_pool_adds_a_learned_query_and_attention_params():
    """The whole point of the fix: attention pooling must add genuinely new
    trainable parameters (the query + pooling attention), not just relabel
    the mean pool -- otherwise it could not possibly behave differently."""
    cfg_mean = ExpConfig(d_model=32, n_heads=4, encoder_pool="mean")
    cfg_attn = ExpConfig(d_model=32, n_heads=4, encoder_pool="attention")
    n_mean = sum(p.numel() for p in ContextEncoder(cfg_mean, n_dims=8).parameters())
    n_attn = sum(p.numel() for p in ContextEncoder(cfg_attn, n_dims=8).parameters())
    assert n_attn > n_mean

def test_context_encoder_attention_pool_gradient_flows_to_the_query():
    cfg = ExpConfig(d_model=32, n_heads=4, encoder_pool="attention")
    enc = ContextEncoder(cfg, n_dims=8)
    ctx = torch.randint(0, 2, (4, cfg.C * cfg.W))
    enc(ctx).sum().backward()
    assert enc.query.grad is not None
    assert torch.isfinite(enc.query.grad).all()
    assert enc.query.grad.abs().sum() > 0

def test_transition_model_output_shape():
    cfg = ExpConfig(d_model=32, n_layers=1, n_heads=4)
    m = TransitionModel(cfg, use_code=True)
    tokens = torch.randint(0, 2, (2, cfg.T))
    assert m(tokens).shape == (2, cfg.T, 2)
    assert m.last_code_indices.shape == (2,)

def _find_context_flip_that_changes_the_code(cfg, seed):
    """One (model init, base context) trial: search every context-token flip
    for one that changes the quantised code. Returns (a, b, idx) or None.

    Row 0 is deliberately excluded from the search: cond for row 0 is always
    the zero vector (nothing conditions the very first row), so a flip
    confined to row 0 can NEVER demonstrate a leak regardless of whether the
    gate is correct -- it would make the leak assertion vacuously true for a
    different reason than the one this test guards against. Confirmed
    empirically: with row 0 included, the search can return an idx (e.g.
    seed=19, idx=13, which lands in row 0) whose leak assertion passes even
    under the deliberately-broken (ungated) implementation -- a false
    negative. Restricting to idx >= W fixes this."""
    torch.manual_seed(seed)
    m = TransitionModel(cfg, use_code=True).eval()
    tokens = torch.randint(0, 2, (1, cfg.T))
    W, ctx_len = cfg.W, cfg.C * cfg.W
    with torch.no_grad():
        a = m(tokens)
        base_idx = m.last_code_indices.clone()
        for idx in range(W, ctx_len):
            tokens2 = tokens.clone()
            tokens2[0, idx] = 1 - tokens2[0, idx]
            b = m(tokens2)
            if not torch.equal(m.last_code_indices, base_idx):
                return a, b, idx
    return None

def test_code_does_not_leak_into_context_rows():
    """Perturbing a context row must not change logits for rows before C.
    If it does, the code is leaking backwards and scoring is invalid.

    Precondition: the perturbation must actually change the quantised code,
    otherwise the assertion below would be vacuously true regardless of
    whether the gate is correct. Empirically, at torch.manual_seed(0) the
    ContextEncoder + FSQ quantiser maps EVERY iid-random binary context
    (verified across 200 independent draws, including full-context
    replacement, not just single-bit flips) to the identical code bin -- an
    initialisation-luck dead zone, not a bit-flip-luck problem, so no amount
    of single-token searching on that one seed could ever succeed, and a
    cheap 'do two fresh contexts differ' pre-filter turned out not to predict
    single-bit-flip sensitivity either (checked empirically). We therefore
    search over (model-init seed, context-token index) pairs directly --
    the full single-token-flip search for each seed in turn -- until one
    actually changes the code, and fail loudly if none of the trial seeds
    works rather than silently passing."""
    cfg = ExpConfig(d_model=32, n_layers=1, n_heads=4)
    result = None
    for seed in range(40):
        result = _find_context_flip_that_changes_the_code(cfg, seed)
        if result is not None:
            break
    assert result is not None, (
        "no (model seed, context-token flip) pair in 40 trials changed the "
        "code -- test would be vacuous"
    )
    a, b, found = result

    # Compare up to and including the perturbed token itself: Expander's BOS
    # shift means logit[idx] is computed from tokens[:idx], never tokens[idx],
    # so under correct (non-leaky) causality nothing at position <= idx can
    # possibly change -- any difference here can only come from the cond/code
    # path. (Positions strictly after idx are expected to change via ordinary
    # forward causal attention and are intentionally excluded.)
    assert torch.allclose(a[0, : found + 1], b[0, : found + 1], atol=1e-5)

def test_code_gate_is_deterministic_and_blocks_context_rows():
    """Toggling the code path on and off must leave every context-row logit
    bit-identical while changing the rollout.

    NOTE on the second assertion: 'the code path reaches the rollout' here
    means only that SOME code-path term reaches the rollout -- at this seed
    the natural context quantises to the zero-digit FSQ bin (verified: every
    iid-random context does, see test_code_does_not_leak_into_context_rows's
    docstring), so the only thing distinguishing on/off is code_proj.bias, a
    constant carrying no information about the context. That is a real but
    weaker claim than 'the rollout depends on code CONTENT' -- the first
    assertion (context rows bit-identical via torch.equal) is unaffected by
    this and remains exact regardless of quantiser luck; see
    test_rollout_depends_on_code_content_not_merely_code_presence for the
    content-dependence guarantee this test does not provide."""
    torch.manual_seed(0)
    cfg = ExpConfig(d_model=32, n_layers=1, n_heads=4)
    m = TransitionModel(cfg, use_code=True).eval()
    tokens = torch.randint(0, 2, (1, cfg.T))
    start = cfg.C * cfg.W
    with torch.no_grad():
        m.code_scale = 1.0
        on = m(tokens)
        m.code_scale = 0.0
        off = m(tokens)
    assert torch.equal(on[:, :start], off[:, :start]), "code leaked into context rows"
    assert not torch.allclose(on[:, start:], off[:, start:], atol=1e-6), "code never reached the rollout"

def test_code_does_reach_the_rollout():
    """Sanity counterpart: the code must actually influence scored rows."""
    torch.manual_seed(0)
    cfg = ExpConfig(d_model=32, n_layers=1, n_heads=4)
    m = TransitionModel(cfg, use_code=True).eval()
    tokens = torch.randint(0, 2, (1, cfg.T))
    start = cfg.C * cfg.W
    with torch.no_grad():
        base = m(tokens)[0, start:]
        m.code_scale = 0.0                # disable the code path
        off = m(tokens)[0, start:]
    assert not torch.allclose(base, off, atol=1e-5)

def test_transition_model_is_causal():
    torch.manual_seed(0)
    cfg = ExpConfig(d_model=32, n_layers=1, n_heads=4)
    m = TransitionModel(cfg, use_code=False).eval()
    tokens = torch.randint(0, 2, (1, cfg.T))
    a = m(tokens)
    t = 300
    tokens2 = tokens.clone()
    tokens2[0, t] = 1 - tokens2[0, t]
    b = m(tokens2)
    assert torch.allclose(a[0, : t + 1], b[0, : t + 1], atol=1e-5), "leak: future token visible"
    assert not torch.allclose(a[0, t + 1], b[0, t + 1], atol=1e-5), "token had no effect at all"

def test_build_model_dispatch():
    assert isinstance(build_model(ExpConfig(arm="baseline", d_model=32)), BaselineModel)
    assert build_model(ExpConfig(arm="ablation", d_model=32)).code_bits == 0.0
    assert build_model(ExpConfig(arm="full", d_model=32)).code_bits == 16.0

def test_engine_parameters_do_not_grow_with_n_steps_inside_the_model():
    n = lambda m: sum(p.numel() for p in m.engine.parameters())
    a = TransitionModel(ExpConfig(d_model=32, n_steps=2), use_code=True)
    b = TransitionModel(ExpConfig(d_model=32, n_steps=32), use_code=True)
    assert n(a) == n(b)

class _ConstEncoder(torch.nn.Module):
    """Returns a fixed pre-quantisation vector, so the test controls the code exactly."""
    def __init__(self, n_dims, val):
        super().__init__()
        self.n_dims, self.val = n_dims, val
    def forward(self, ctx_tokens):
        return torch.full((ctx_tokens.shape[0], self.n_dims), self.val)

def test_rollout_depends_on_code_content_not_merely_code_presence():
    """Two DIFFERENT codes on identical tokens must change the rollout while
    leaving context rows bit-identical. Unlike an input-perturbation test this
    cannot go vacuous when the quantiser maps the natural context to the zero
    bin -- the test sets the code itself.
    Also pins the gate edge to exactly C-1 by asserting the FIRST rollout row
    differs: a gate of `>= C` would decode row C without the code and pass a
    whole-rollout assertion."""
    torch.manual_seed(0)
    cfg = ExpConfig(d_model=32, n_layers=1, n_heads=4)
    m = TransitionModel(cfg, use_code=True).eval()
    tokens = torch.randint(0, 2, (1, cfg.T))
    start, W = cfg.C * cfg.W, cfg.W
    outs, idxs = [], []
    for val in (2.0, -2.0):
        m.encoder = _ConstEncoder(m.quantizer.n_dims, val)
        with torch.no_grad():
            outs.append(m(tokens))
        idxs.append(m.last_code_indices.clone())
        assert m.last_code_vec.abs().max() > 0, "substituted code must be non-zero"
    assert not torch.equal(idxs[0], idxs[1]), "the two substituted codes must quantise differently"
    assert torch.equal(outs[0][:, :start], outs[1][:, :start]), "code leaked into context rows"
    assert not torch.allclose(outs[0][:, start:start + W], outs[1][:, start:start + W], atol=1e-6), \
        "first rollout row does not depend on code content -- gate edge may be wrong"

def test_cond_for_row_t_is_specifically_h_of_row_t_minus_1():
    """Row t's conditioning must come from exactly h[t-1], not merely 'some
    earlier row'.

    An end-to-end behavioural test (perturb row r's tokens, check row r+1's
    logits change) was tried first and rejected: it passes identically under
    the correct shift AND under a deliberately broken two-row-offset shift
    (verified empirically), because Expander's own ordinary causal attention
    over the flattened token stream already carries row r's tokens into row
    r+1's logits directly -- independent of cond entirely. So an end-to-end
    assertion cannot isolate the shift; it would be decoration, not a guard.

    Instead this inspects cond and h directly via forward hooks (test-side
    only -- no change to eca/models.py, and TransitionModel already documents
    this exact relationship as requirement 1 in the task brief: 'cond for
    row t is h[:, t-1]'). This pins the offset exactly rather than merely
    'somewhere downstream'."""
    torch.manual_seed(0)
    cfg = ExpConfig(d_model=32, n_layers=1, n_heads=4)
    m = TransitionModel(cfg, use_code=False).eval()
    tokens = torch.randint(0, 2, (1, cfg.T))
    W, H, d = cfg.W, cfg.H, cfg.d_model

    captured = {}
    def capture_cond(module, args, kwargs):
        captured["cond"] = kwargs["cond"]
    def capture_h(module, args, output):
        captured["h"] = output

    hook1 = m.expander.register_forward_pre_hook(capture_cond, with_kwargs=True)
    hook2 = m.engine.register_forward_hook(capture_h)
    try:
        with torch.no_grad():
            m(tokens)
    finally:
        hook1.remove()
        hook2.remove()

    cond, h = captured["cond"], captured["h"]
    assert torch.equal(cond[0, :W], torch.zeros(W, d)), "row 0 must get zero conditioning"
    for t in range(1, H):
        expected = h[0, t - 1].expand(W, d)
        assert torch.equal(cond[0, t * W : (t + 1) * W], expected), \
            f"row {t}'s cond must equal h[t-1] exactly"
