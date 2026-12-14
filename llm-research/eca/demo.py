"""Train a small model and watch it predict a cellular automaton it has never seen.

    python3 -m eca.demo                 # held-out rule, full arm
    python3 -m eca.demo --rule 110      # a specific rule
    python3 -m eca.demo --arm baseline --steps 3000

Prints the true spacetime diagram beside the model's prediction, so you can see
WHERE it gets the rule right and where it breaks down. Context rows are the ones
it is allowed to infer the rule from; everything below is prediction.
"""
import argparse
import numpy as np
import torch
import torch.nn.functional as F

from eca.config import ExpConfig
from eca.data import rule_split, sample_batch, spacetime
from eca.models import build_model

FILLED, EMPTY = "██", "  "


def render(true_grid, pred_grid, cfg, rule, correct):
    """Side-by-side spacetime diagrams: truth | prediction."""
    w = cfg.W * 2
    print(f"\n  rule {rule}   context = first {cfg.C} rows   "
          f"rollout accuracy = {correct:.1%}\n")
    print(f"  {'TRUE'.center(w)}    {'PREDICTED'.center(w)}")
    print(f"  {'-' * w}    {'-' * w}")
    for t in range(cfg.H):
        left = "".join(FILLED if c else EMPTY for c in true_grid[t])
        right = "".join(FILLED if c else EMPTY for c in pred_grid[t])
        if t < cfg.C:
            mark = " ctx"
        else:
            row_ok = (true_grid[t] == pred_grid[t]).all()
            mark = "   ." if row_ok else "   X"
        print(f"  {left}    {right}{mark}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="full", choices=("baseline", "ablation", "full"))
    ap.add_argument("--rule", type=int, default=None,
                    help="specific ECA rule; default picks a HELD-OUT one")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--d-model", type=int, default=64)
    args = ap.parse_args()

    cfg = ExpConfig(arm=args.arm, d_model=args.d_model, n_layers=2,
                    n_heads=4, n_steps=4, steps=args.steps, batch_size=16)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(2)          # be polite if the sweep is running

    train_rules, held_rules = rule_split(cfg.split_seed, cfg.n_train_classes)
    rule = args.rule if args.rule is not None else int(held_rules[0])
    unseen = rule in held_rules

    print(f"  arm={args.arm}  d_model={cfg.d_model}  steps={cfg.steps}")
    print(f"  training on {len(train_rules)} rules; demo rule {rule} is "
          f"{'HELD OUT (never trained on)' if unseen else 'in the training set'}")

    model = build_model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    rng = np.random.default_rng(cfg.seed + 1)
    for step in range(cfg.steps):
        tok, _ = sample_batch(rng, train_rules, cfg)
        tokens = torch.as_tensor(tok)
        loss = F.cross_entropy(model(tokens).reshape(-1, 2), tokens.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 250 == 0:
            print(f"    step {step:5d}  loss {float(loss):.4f}")

    # one fresh spacetime diagram from the demo rule
    init = rng.integers(0, 2, size=cfg.W).astype(np.uint8)
    true_grid = spacetime(rule, init, cfg.H)
    tokens = torch.as_tensor(true_grid.reshape(1, cfg.T).astype(np.int64))

    model.eval()
    with torch.no_grad():
        pred = model(tokens).argmax(-1)[0].numpy().reshape(cfg.H, cfg.W)
    pred_grid = true_grid.copy()
    pred_grid[cfg.C:] = pred[cfg.C:]          # context is given, not predicted

    start = cfg.C * cfg.W
    correct = float((pred.reshape(-1)[start:] == true_grid.reshape(-1)[start:]).mean())
    render(true_grid, pred_grid, cfg, rule, correct)
    print(f"\n  chance = 50%.  A model that induced the rule scores ~100%.")
    print(f"  Note each row is predicted from the TRUE previous row (teacher forcing),")
    print(f"  so errors do not compound -- this shows rule inference, not free rollout.\n")


if __name__ == "__main__":
    main()
