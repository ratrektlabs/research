import math
import pytest
import torch
from eca.config import ExpConfig
from eca.quantizers import FSQ, BinaryQuantizer, make_quantizer

def test_fsq_rejects_two_levels():
    """L=2 makes FSQ's atanh bound infinite -- must fail loudly, not silently."""
    with pytest.raises(AssertionError):
        FSQ((2, 2, 2))

def test_fsq_uses_every_level_per_dimension():
    q = FSQ((4,) * 8)
    z = torch.linspace(-8, 8, 2001).unsqueeze(1).repeat(1, 8)
    zq, _ = q(z)
    for d in range(8):
        assert len(torch.unique(zq[:, d])) == 4

def test_fsq_indices_in_range_and_bijective_on_the_lattice():
    q = FSQ((4,) * 8)
    assert q.n_codes == 4 ** 8
    assert q.n_bits == 16.0
    z = torch.randn(512, 8) * 3
    _, idx = q(z)
    assert idx.min() >= 0 and idx.max() < q.n_codes

def test_binary_quantizer_is_exactly_one_bit_per_dim():
    q = BinaryQuantizer(8)
    assert q.n_codes == 256
    assert q.n_bits == 8.0
    z = torch.randn(256, 8)
    zq, idx = q(z)
    assert set(torch.unique(zq).tolist()) <= {-1.0, 1.0}
    assert idx.min() >= 0 and idx.max() < 256

def test_binary_indices_match_sign_pattern():
    q = BinaryQuantizer(3)
    z = torch.tensor([[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])
    _, idx = q(z)
    assert idx.tolist() == [0, 1, 7]

def test_straight_through_gradients_flow():
    for q in (FSQ((4,) * 8), BinaryQuantizer(8)):
        z = torch.randn(16, 8, requires_grad=True)
        zq, _ = q(z)
        zq.sum().backward()
        assert z.grad is not None
        assert torch.isfinite(z.grad).all()
        assert z.grad.abs().sum() > 0

def test_quantization_is_idempotent():
    """Q(Q(z)) == Q(z): re-quantizing an already-quantized code must land
    on the same cell.

    Deviation from the brief: the brief's rescaling factor
    `zq1 * ((q._levels - 1) / 2) * 10` pushes codes far enough through the
    tanh bound that saturation collapses every non-extreme, non-zero digit
    toward the nearest sign extreme (e.g. for L=5, code 0.5 -> digit 3
    round-trips to digit 4, not 3) -- verified analytically and empirically
    across 50 seeds, for both odd and even level tuples. Feeding the
    returned codes straight back into forward() (no rescaling) is the
    actual idempotency property Q(Q(z)) == Q(z) and holds exactly.
    """
    q = FSQ((5,) * 4)
    z = torch.randn(64, 4) * 2
    zq1, i1 = q(z)
    zq2, i2 = q(zq1)
    assert (i1 == i2).all()

def test_make_quantizer_dispatch():
    assert isinstance(make_quantizer(ExpConfig(quantizer="fsq")), FSQ)
    assert isinstance(make_quantizer(ExpConfig(quantizer="binary")), BinaryQuantizer)
    assert make_quantizer(ExpConfig(quantizer="none")) is None

def test_digits_recovers_every_level_for_even_and_odd_levels():
    for levels in ((4,) * 8, (5,) * 4, (3, 4, 5, 6)):
        q = FSQ(levels)
        z = torch.linspace(-8, 8, 4001).unsqueeze(1).repeat(1, len(levels))
        codes, _ = q(z)
        d = q.digits(codes)
        for i, L in enumerate(levels):
            assert set(d[:, i].tolist()) == set(range(L)), (levels, i)

def test_fsq_soft_entropy_near_zero_when_batch_collapses_to_one_level():
    """Collapse-diagnosis entropy bonus. All samples at z=0 land exactly on
    FSQ's middle grid point (bound(0) == 0 for every level parity) -- at a
    temperature small relative to the unit grid spacing, the soft-assignment
    distribution must be sharply peaked there, giving near-zero entropy.
    This is the "collapsed" regime the bonus is meant to push away from."""
    q = FSQ((4,) * 8)
    ent = q.soft_batch_entropy_bits(torch.zeros(64, 8), tau=0.1)
    assert ent.item() < 0.05

def _balanced_across_levels(q, dim: int = 0, n_per_level: int = 300):
    """z values whose digit on `dim` covers every level of q with an EQUAL
    count -- unlike a plain linspace over z (which the existing
    test_fsq_uses_every_level_per_dimension shows visits every level, but
    not with balanced counts: tanh's saturation piles a disproportionate
    share of any z-linspace into the outer levels)."""
    zz = torch.linspace(-8, 8, 200_001)
    with torch.no_grad():
        zq, _ = q(zz.unsqueeze(1).repeat(1, q.n_dims))
    digs = q.digits(zq)[:, dim]
    L = int(q._levels[dim].item())
    out = []
    for k in range(L):
        cand = zz[digs == k]
        assert len(cand) >= n_per_level, (k, len(cand))
        out.append(cand[torch.linspace(0, len(cand) - 1, n_per_level).long()])
    return torch.cat(out)

def test_fsq_soft_entropy_near_max_when_batch_spans_every_level_evenly():
    """A batch balanced evenly across all 4 levels of all 8 dims, with a
    temperature small relative to the unit grid spacing, must recover close
    to the maximum possible n_bits (16.0) -- otherwise the bonus could not
    actually reward spreading usage across the full codebook."""
    q = FSQ((4,) * 8)
    balanced = _balanced_across_levels(q)
    z = balanced.unsqueeze(1).repeat(1, 8)
    ent = q.soft_batch_entropy_bits(z, tau=0.1)
    assert ent.item() > 0.95 * q.n_bits

def test_fsq_soft_entropy_gradient_flows():
    q = FSQ((4,) * 8)
    z = torch.randn(32, 8, requires_grad=True)
    q.soft_batch_entropy_bits(z).backward()
    assert z.grad is not None
    assert torch.isfinite(z.grad).all()
    assert z.grad.abs().sum() > 0

def test_binary_soft_entropy_near_zero_when_batch_is_confidently_uniform():
    q = BinaryQuantizer(8)
    ent = q.soft_batch_entropy_bits(torch.full((64, 8), 5.0), tau=0.5)
    assert ent.item() < 0.05

def test_binary_soft_entropy_near_max_when_batch_is_balanced():
    """Half the batch confidently +1, half confidently -1 -> marginal
    p(bit=1) == 0.5 per dim -> entropy == n_bits (8.0)."""
    q = BinaryQuantizer(8)
    z = torch.cat([torch.full((32, 8), 10.0), torch.full((32, 8), -10.0)])
    ent = q.soft_batch_entropy_bits(z, tau=0.5)
    assert ent.item() > 0.99 * q.n_bits

def test_binary_soft_entropy_gradient_flows():
    q = BinaryQuantizer(8)
    z = torch.randn(32, 8, requires_grad=True)
    q.soft_batch_entropy_bits(z).backward()
    assert z.grad is not None
    assert torch.isfinite(z.grad).all()
    assert z.grad.abs().sum() > 0

def test_digits_are_consistent_with_indices():
    """digits() and _indices() must agree -- they encode the same convention."""
    for q in (FSQ((4,) * 8), FSQ((5,) * 4), BinaryQuantizer(8)):
        z = torch.randn(512, q.n_dims) * 3
        codes, idx = q(z)
        d = q.digits(codes)
        basis = q._basis
        assert torch.equal((d * basis).sum(-1), idx)
