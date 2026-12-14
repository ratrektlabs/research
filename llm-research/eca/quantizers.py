import math
import torch
import torch.nn as nn

class FSQ(nn.Module):
    """Finite Scalar Quantization (Mentzer et al. 2023).

    Factorised by construction: each dimension is quantised independently,
    so a held-out combination is a novel arrangement of familiar per-dimension
    symbols rather than a missing codebook entry. Requires levels >= 3;
    at L=2 the atanh bound diverges -- use BinaryQuantizer instead.
    """

    def __init__(self, levels, eps: float = 1e-3):
        super().__init__()
        assert all(l >= 3 for l in levels), (
            "FSQ requires levels >= 3 (atanh bound diverges at L=2); "
            "use BinaryQuantizer for 1-bit dimensions"
        )
        self.register_buffer("_levels", torch.tensor(levels, dtype=torch.float32))
        self.register_buffer(
            "_basis",
            torch.cumprod(
                torch.tensor([1] + list(levels[:-1]), dtype=torch.long), dim=0
            ),
        )
        self.n_dims = len(levels)
        self.n_codes = int(math.prod(levels))
        self.n_bits = float(sum(math.log2(l) for l in levels))
        self.eps = eps

    def _bound(self, z):
        half = (self._levels - 1) * (1 - self.eps) / 2
        offset = torch.where(self._levels % 2 == 0, 0.5, 0.0)
        shift = torch.atanh(offset / half)
        return torch.tanh(z + shift) * half - offset

    def forward(self, z):
        zb = self._bound(z)
        zq = zb + (torch.round(zb) - zb).detach()          # straight-through
        half = (self._levels - 1) / 2
        return zq / half, self._indices(zq)

    def _indices(self, zq):
        shift = torch.where(self._levels % 2 == 0, self._levels / 2,
                            (self._levels - 1) / 2)
        digits = (zq + shift).round().long().clamp_(min=0)
        digits = torch.minimum(digits, (self._levels.long() - 1))
        return (digits * self._basis).sum(-1)

    def digits(self, codes):
        """Integer digits 0..L-1 from the normalised codes returned by forward()."""
        half = (self._levels - 1) / 2
        shift = torch.where(self._levels % 2 == 0, self._levels / 2,
                            (self._levels - 1) / 2)
        d = (codes * half + shift).round().long().clamp_(min=0)
        return torch.minimum(d, self._levels.long() - 1)

    def soft_batch_entropy_bits(self, z, tau: float = 0.5):
        """Differentiable proxy for batch-level code usage entropy, in bits,
        summed over dimensions (max possible = self.n_bits).

        Used only as an optional training-time entropy bonus (collapse
        diagnosis hypothesis 2: nothing in the loss currently rewards code
        usage). Not used anywhere unless a caller opts in -- see
        `ExpConfig.code_entropy_bonus`.

        Soft-assigns each sample's PRE-ROUND bounded value to its L
        quantisation levels via a temperature-scaled softmax over squared
        distance (a continuous relaxation of the hard `round()` the
        straight-through estimator actually uses), then averages the
        per-sample soft distribution over the batch to get each dimension's
        marginal usage distribution. This is differentiable end-to-end in z,
        unlike the hard `indices` the reported `code_usage` diagnostic uses.
        """
        zb = self._bound(z)                                        # (B, D)
        shift = torch.where(self._levels % 2 == 0, self._levels / 2,
                            (self._levels - 1) / 2)
        max_L = int(self._levels.max().item())
        grid = torch.arange(max_L, dtype=z.dtype, device=z.device)  # (max_L,)
        grid_per_dim = grid[None, :] - shift[:, None]                # (D, max_L)
        valid = grid[None, :] < self._levels[:, None]                 # (D, max_L)
        dist2 = (zb[:, :, None] - grid_per_dim[None, :, :]) ** 2       # (B,D,max_L)
        dist2 = dist2.masked_fill(~valid[None], float("inf"))
        probs = torch.softmax(-dist2 / tau, dim=-1)                    # (B,D,max_L)
        marginal = probs.mean(dim=0)                                   # (D, max_L)
        ent = -(marginal * torch.log2(marginal.clamp_min(1e-12))).sum(dim=-1)
        return ent.sum()


class BinaryQuantizer(nn.Module):
    """Lookup-free binary quantization: one bit per dimension, sign-based.

    This is the exact instantiation of 'one binary latent per rule-table
    entry'. No codebook, no bounding function, cannot collapse.
    """

    def __init__(self, n_dims: int):
        super().__init__()
        self.n_dims = n_dims
        self.n_codes = 2 ** n_dims
        self.n_bits = float(n_dims)
        self.register_buffer("_basis", 2 ** torch.arange(n_dims, dtype=torch.long))

    def forward(self, z):
        s = torch.where(z >= 0, 1.0, -1.0)
        zq = z + (s - z).detach()                          # straight-through
        bits = (zq > 0).long()
        return zq, (bits * self._basis).sum(-1)

    def digits(self, codes):
        """Integer digits 0..1 from the codes returned by forward()."""
        return (codes > 0).long()

    def soft_batch_entropy_bits(self, z, tau: float = 0.5):
        """Differentiable proxy for batch-level code usage entropy, in bits,
        summed over dimensions (max possible = self.n_bits). See
        FSQ.soft_batch_entropy_bits for the rationale; this is the sign-bit
        analogue -- p(bit=1) is a temperature-scaled sigmoid of z, its batch
        mean is the marginal usage rate per dimension, and the bonus is the
        binary entropy of that marginal, summed over dimensions.
        """
        p1 = torch.sigmoid(z / tau).mean(dim=0).clamp(1e-6, 1 - 1e-6)  # (D,)
        ent = -(p1 * torch.log2(p1) + (1 - p1) * torch.log2(1 - p1))
        return ent.sum()


def make_quantizer(cfg):
    if cfg.quantizer == "fsq":
        return FSQ(tuple(cfg.fsq_levels))
    if cfg.quantizer == "binary":
        return BinaryQuantizer(cfg.n_code_dims)
    if cfg.quantizer == "none":
        return None
    raise ValueError(f"unknown quantizer {cfg.quantizer!r}")
