import pytest
import torch
from eca.engine import SelectiveRecurrentCell, TransitionEngine

def _n(m):
    return sum(p.numel() for p in m.parameters())

def test_parameter_count_is_invariant_to_depth():
    """THE parameter lock. If this fails the whole experiment is void."""
    counts = {n: _n(TransitionEngine(64, n_steps=n)) for n in (1, 2, 4, 8, 16, 32)}
    assert len(set(counts.values())) == 1, counts

def test_engine_holds_exactly_one_cell_worth_of_parameters():
    assert _n(TransitionEngine(64, n_steps=8)) == _n(SelectiveRecurrentCell(64))

def test_shape_is_preserved():
    e = TransitionEngine(32, n_steps=4)
    u = torch.randn(3, 20, 32)
    assert e(u).shape == (3, 20, 32)

def test_output_is_finite_at_large_depth():
    e = TransitionEngine(32, n_steps=32)
    out = e(torch.randn(2, 20, 32))
    assert torch.isfinite(out).all()

def test_recurrence_is_causal_along_the_sequence():
    """Changing position s must not change outputs at positions < s."""
    torch.manual_seed(0)
    e = TransitionEngine(16, n_steps=1).eval()
    u = torch.randn(1, 10, 16)
    a = e(u)
    u2 = u.clone()
    u2[0, 7] += 5.0
    b = e(u2)
    assert torch.allclose(a[0, :7], b[0, :7], atol=1e-5)
    assert not torch.allclose(a[0, 7], b[0, 7], atol=1e-5)

def test_deq_mode_trains_the_cell_but_never_the_input():
    """deq's phantom (1-step) gradient must train every cell parameter, and
    must NOT reach the engine's input -- that is the actual, testable
    consequence of running n_steps-1 iterations under no_grad (see
    TransitionEngine's docstring warning). A vacuous 'grad is None or
    finite' assertion would pass even if no gradient flowed anywhere."""
    e = TransitionEngine(16, n_steps=8, mode="deq")
    u = torch.randn(2, 10, 16, requires_grad=True)
    e(u).sum().backward()

    params = list(e.parameters())
    grads = [p.grad for p in params if p.grad is not None]
    assert len(grads) == len(params), "every cell parameter must receive a gradient"
    assert all(torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0

    assert u.grad is None, (
        "deq's no_grad loop severs d(loss)/d(input) entirely -- "
        "this must stay zero (None), not merely finite"
    )

def test_invalid_mode_is_rejected():
    with pytest.raises(AssertionError):
        TransitionEngine(16, n_steps=4, mode="DEQ")

def test_unrolled_mode_gradients_flow_to_input():
    e = TransitionEngine(16, n_steps=4, mode="unrolled")
    u = torch.randn(2, 10, 16, requires_grad=True)
    e(u).sum().backward()
    assert u.grad is not None and u.grad.abs().sum() > 0
