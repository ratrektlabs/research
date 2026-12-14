import os
import math
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from eca.data import rule_split, rule_subset, sample_batch
from eca.models import build_model
from eca.metrics import rollout_bits_per_token, count_parameters, flops_per_token
from eca.oracle import oracle_bits_per_token
from eca.diagnostics import code_rule_mi_matrix, linear_probe, code_usage


@torch.no_grad()
def evaluate(model, rules, cfg, rng, n_batches):
    model.eval()
    bits, oracle, codes, digs, rule_ids, idxs = [], [], [], [], [], []
    for _ in range(n_batches):
        tok_np, rid = sample_batch(rng, rules, cfg)
        tokens = torch.as_tensor(tok_np)
        logits = model(tokens)
        bits.append(rollout_bits_per_token(logits, tokens, cfg, model.code_bits))
        oracle.append(torch.as_tensor(oracle_bits_per_token(tok_np, cfg)))
        rule_ids.append(rid)
        if getattr(model, "last_code_vec", None) is not None:
            codes.append(model.last_code_vec.clone())
            idxs.append(model.last_code_indices.clone())
            # Digits come from the quantizer's own inverse mapping, never a
            # reimplementation -- see Ruling 1 in the task-13 brief review.
            digs.append(model.quantizer.digits(model.last_code_vec).clone())
    model.train()
    out = {"bits": float(torch.cat(bits).mean()),
           "oracle": float(torch.cat(oracle).mean())}
    if codes:
        out["_codes"] = torch.cat(codes).numpy()
        out["_indices"] = torch.cat(idxs).numpy()
        out["_rule_ids"] = np.concatenate(rule_ids)
        out["_digits"] = torch.cat(digs).numpy()
    return out


def run_training(cfg, log_every: int = 0) -> dict:
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(int(os.environ.get("ECA_THREADS", 8)))
    # `split_seed`, not `seed`, decides which rule classes are train vs held.
    # `seed` alone used to feed rule_split too, which meant every seed was a
    # different experiment: 198/58 vs 206/50 vs 207/49 rules, with different
    # chaotic-rule composition. Keeping the split fixed across seeds is what
    # makes a per-seed measurement/control PAIRING meaningful (Critical B).
    train_rules, held_rules = rule_split(cfg.split_seed, cfg.n_train_classes)

    # Positive control: restrict training AND the `seen` scoring pool to the
    # first `train_class_subset` training classes (deterministic order).
    # `held` is untouched. Disabled (full train pool) when subset <= 0.
    seen_rules = (rule_subset(cfg.split_seed, cfg.n_train_classes, cfg.train_class_subset)
                  if cfg.train_class_subset > 0 else train_rules)

    # A `control` run draws its TRAINING batches from all 256 rules, removing
    # any possibility of generalisation -- scoring below is completely
    # unchanged (`seen` still evaluates on seen_rules, `held` still on
    # held_rules). This measures pure pool-difficulty asymmetry. This is the
    # same bug class as swapping which rule set feeds training vs scoring,
    # done here deliberately and only to the training draw.
    training_pool = (sorted(set(train_rules) | set(held_rules))
                      if cfg.control else seen_rules)
    model = build_model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    rng = np.random.default_rng(cfg.seed + 1)

    n_dims = (len(cfg.fsq_levels) if cfg.quantizer == "fsq" else cfg.n_code_dims)
    n_codes = int(np.prod(cfg.fsq_levels)) if cfg.quantizer == "fsq" else 2 ** n_dims

    has_quantizer = getattr(model, "quantizer", None) is not None
    code_health_trace = [] if (cfg.code_health_every > 0 and has_quantizer) else None
    # A single `batch_size`-sample training batch caps code_n_used at
    # batch_size and code_entropy_bits at log2(batch_size) -- a code that had
    # actually recovered to e.g. 200 distinct codes would still read
    # "32, 5.0" and look collapsed. Accumulate over the last few consecutive
    # training batches (rolling window) so usage can exceed batch_size, and
    # record how many samples the reading is over so it's never silently
    # compared against a fixed ceiling that assumes a different sample size.
    RECENT_BATCHES = 4
    recent_indices = deque(maxlen=RECENT_BATCHES) if code_health_trace is not None else None

    step_losses = []
    for step in range(cfg.steps):
        tok_np, _ = sample_batch(rng, training_pool, cfg)
        tokens = torch.as_tensor(tok_np)
        logits = model(tokens)
        # training loss covers ALL tokens for dense signal; scoring never does
        loss = F.cross_entropy(logits.reshape(-1, 2), tokens.reshape(-1))
        if cfg.code_entropy_bonus and has_quantizer:
            # Collapse-diagnosis hypothesis 2 (entropy bonus): subtracting
            # entropy from the loss rewards higher batch-level code usage.
            # Uses the pre-round, differentiable soft assignment -- not the
            # hard `last_code_indices` used for the reported diagnostics.
            ent_bits = model.quantizer.soft_batch_entropy_bits(model.last_pre_quant_z)
            loss = loss - cfg.code_entropy_bonus * ent_bits
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss_val = loss.item()
        step_losses.append(loss_val)
        if recent_indices is not None:
            recent_indices.append(model.last_code_indices.detach().numpy())
        # Always record the final step: "is the code still collapsed at the
        # full training budget" is the question, and code_health_every does
        # not in general divide (steps - 1) -- e.g. steps=4000,
        # code_health_every=500 records 0..3500 and never 3999 unless forced.
        is_last_step = step == cfg.steps - 1
        if code_health_trace is not None and (step % cfg.code_health_every == 0 or is_last_step):
            # Measured from the codes produced during recent training forward
            # passes -- no extra evaluation batches.
            indices = np.concatenate(list(recent_indices))
            usage = code_usage(indices, n_codes)
            code_health_trace.append({
                "step": step,
                "code_n_used": usage["n_used"],
                "code_entropy_bits": usage["entropy_bits"],
                "n_samples": int(indices.shape[0]),
            })
        if log_every and step % log_every == 0:
            print(f"  step {step:5d}  loss {loss_val:.4f}")

    # A single fresh minibatch (batch_size as small as 4, drawn from up to 70
    # rule classes) is too noisy to compare step 0 against the last step directly
    # -- that single-sample comparison can go either way even when training is
    # working. Average over a window at each end to smooth the sampling noise
    # while staying sensitive to a genuine learning trend.
    k = max(1, min(10, cfg.steps // 4))
    initial_loss = float(np.mean(step_losses[:k]))
    final_loss = float(np.mean(step_losses[-k:]))

    # Each pass gets its own freshly-seeded generator (same seed) so `seen`
    # and `held` are scored on IDENTICAL initial conditions -- only the rule
    # pool differs. Consuming one shared generator sequentially (the old
    # behaviour) scored them on different ICs and added unpaired noise to
    # the headline `gap` (measured at +-0.041 95% CI -- comparable to any
    # plausible effect size).
    seen = evaluate(model, seen_rules, cfg, np.random.default_rng(cfg.seed + 999), cfg.eval_batches)
    held = evaluate(model, held_rules, cfg, np.random.default_rng(cfg.seed + 999), cfg.eval_batches)

    code_bits_per_token = float(model.code_bits) / cfg.rollout_tokens
    out = {
        "arm": cfg.arm, "d_model": cfg.d_model, "n_layers": cfg.n_layers,
        "n_steps": cfg.n_steps, "quantizer": cfg.quantizer if cfg.arm == "full" else "none",
        "W": cfg.W, "H": cfg.H, "C": cfg.C, "seed": cfg.seed, "steps": cfg.steps,
        "control": cfg.control,
        # Echoed so the train/held split composition (which varies by
        # split_seed -- 198/58, 206/50, 207/49 -- is recoverable from a
        # results row after the fact; previously unrecoverable for
        # baseline/ablation rows since the ceiling fields are None there.
        "split_seed": cfg.split_seed,
        "train_class_subset": cfg.train_class_subset,
        "n_train_rules": len(train_rules),
        "n_held_rules": len(held_rules),
        # The SPLIT sizes above are constant regardless of what was actually
        # trained on. This is the ACTUAL pool size the training loop drew
        # from this run: 198 normally, 256 under control=True (train+held),
        # or the subset size under train_class_subset>0. Merged-experiment
        # review found every row previously said 198 even when it trained on
        # 256 or 59 -- this field makes the real training pool recoverable
        # from the row itself.
        "n_training_pool_rules": len(training_pool),
        "code_health_trace": code_health_trace,
        "params": count_parameters(model),
        "flops_per_token": flops_per_token(cfg, cfg.arm),
        "code_bits": float(model.code_bits),
        "code_bits_per_token": code_bits_per_token,
        "initial_train_loss": initial_loss, "final_train_loss": final_loss,
        "bits_seen": seen["bits"], "bits_heldout": held["bits"],
        "gap": held["bits"] - seen["bits"],
        # Raw cross-entropy WITHOUT the code charge, so a reader can separate
        # "the architecture didn't help" from "the code was overcharged"
        # (the code is charged at its uniform bound, which can be far above
        # its measured entropy -- see Fix 4 in the fix-wave report).
        "ce_bits_seen": seen["bits"] - code_bits_per_token,
        "ce_bits_heldout": held["bits"] - code_bits_per_token,
        "oracle_seen": seen["oracle"], "oracle_heldout": held["oracle"],
        # Bayes-oracle bits/token is ~0 at this config (determinism, not
        # learnability), so oracle/bits is a rescaled reciprocal of bits, not
        # a calibration. Report the additive gap to the ceiling instead.
        "excess_bits_seen": seen["bits"] - seen["oracle"],
        "excess_bits_heldout": held["bits"] - held["oracle"],
        "mi_matrix": None, "probe_per_bit_acc": None,
        "probe_exact_rule_acc": None, "code_n_used": None, "code_entropy_bits": None,
        "code_entropy_ceiling_bits_heldout": None,
        "mi_matrix_seen": None, "probe_exact_rule_acc_seen": None,
        "code_n_used_seen": None, "code_entropy_bits_seen": None,
        "code_entropy_ceiling_bits_seen": None,
    }

    n_levels = (max(cfg.fsq_levels) if cfg.quantizer == "fsq" else 2)

    def _diagnostics(pool, pool_rules):
        # Ruling 1: digits come straight from evaluate()'s quantizer-delegated
        # capture -- never reimplement the normalised-code-to-digit inverse.
        digits = pool["_digits"]
        mi = code_rule_mi_matrix(digits, pool["_rule_ids"], n_levels).tolist()
        probe = linear_probe(pool["_codes"], pool["_rule_ids"])
        usage = code_usage(pool["_indices"], n_codes)
        # A perfect code cannot exceed log2(distinct rules the POOL contains)
        # -- not distinct rules that happened to appear in this eval draw.
        # The sample-based version (Controller Ruling 14) is a function of
        # eval_batches and reads low whenever the draw under-samples the
        # pool; the pool-based ceiling is exact and independent of the draw.
        ceiling = math.log2(len(pool_rules))
        return mi, probe, usage, ceiling

    if "_codes" in held:
        mi, probe, usage, ceiling = _diagnostics(held, held_rules)
        out["mi_matrix"] = mi
        out["probe_per_bit_acc"] = probe["per_bit_acc"]
        out["probe_exact_rule_acc"] = probe["exact_rule_acc"]
        out["code_n_used"] = usage["n_used"]
        out["code_entropy_bits"] = usage["entropy_bits"]
        out["code_entropy_ceiling_bits_heldout"] = ceiling

    if "_codes" in seen:
        mi, probe, usage, ceiling = _diagnostics(seen, seen_rules)
        out["mi_matrix_seen"] = mi
        out["probe_exact_rule_acc_seen"] = probe["exact_rule_acc"]
        out["code_n_used_seen"] = usage["n_used"]
        out["code_entropy_bits_seen"] = usage["entropy_bits"]
        out["code_entropy_ceiling_bits_seen"] = ceiling

    return out
