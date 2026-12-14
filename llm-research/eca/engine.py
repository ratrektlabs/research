import torch
import torch.nn as nn
import torch.nn.functional as F

class SelectiveRecurrentCell(nn.Module):
    """One weight-tied block: an input-dependent diagonal linear recurrence
    (Mamba-flavoured, selective) along the sequence, then a gated MLP.

    The scan is a python loop -- correct but O(S) sequential. At S=H=20 rows
    this is not the bottleneck; replace with an associative scan if profiling
    says otherwise.
    """

    def __init__(self, d: int, expand: int = 2):
        super().__init__()
        di = d * expand
        self.di = di
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 3 * di)      # -> b, gate, decay_logit
        self.out_proj = nn.Linear(di, d)
        self.mlp = nn.Sequential(nn.Linear(d, di), nn.SiLU(), nn.Linear(di, d))

    def forward(self, u):
        b, g, a_logit = self.in_proj(self.n1(u)).chunk(3, dim=-1)
        a = torch.sigmoid(a_logit)
        b = (1 - a) * b
        h = u.new_zeros(u.size(0), self.di)
        out = []
        for s in range(u.size(1)):
            h = a[:, s] * h + b[:, s]
            out.append(h)
        y = torch.stack(out, 1) * F.silu(g)
        u = u + self.out_proj(y)
        return u + self.mlp(self.n2(u))


class TransitionEngine(nn.Module):
    """Applies ONE cell n_steps times. Parameter count is independent of
    n_steps -- that invariance is the entire point and is asserted in tests.

    mode="unrolled": backprop through all steps.
    mode="deq":      n_steps-1 steps under no_grad plus one with grad
                     (phantom / 1-step gradient), O(1) memory in depth.

    WARNING -- deq's input gradient is identically zero. Because this cell
    has no separate input-injection argument (u is both the recurrent state
    and the only place new information enters), the no_grad loop severs
    d(loss)/d(input) entirely: only the final self.cell(u.detach()) call
    carries gradient, and it flows to self.cell's parameters, never to u.
    Do NOT use mode="deq" in any configuration where a module upstream of
    the engine (an encoder, a quantizer, an input embedding) needs to be
    trained through it -- that module would receive zero gradient while the
    loss still looks plausible, leaving it silently untrained. Using deq
    safely there would first require giving SelectiveRecurrentCell a
    separate input-injection argument f(z, x) so x can stay attached to the
    graph independent of the no_grad state rollout.
    """

    def __init__(self, d: int, n_steps: int = 8, mode: str = "unrolled",
                 expand: int = 2):
        super().__init__()
        assert mode in ("unrolled", "deq"), f"unknown mode {mode!r}"
        self.cell = SelectiveRecurrentCell(d, expand)
        self.n_steps = n_steps
        self.mode = mode

    def forward(self, u):
        if self.mode == "deq":
            with torch.no_grad():
                for _ in range(self.n_steps - 1):
                    u = self.cell(u)
            return self.cell(u.detach())
        for _ in range(self.n_steps):
            u = self.cell(u)
        return u
