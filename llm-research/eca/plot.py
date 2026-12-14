"""Renders the figures from results/results.jsonl.

Run:  python3 -m eca.plot
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"baseline": "#4C6EF5", "ablation": "#F59F00", "full": "#12B886"}

def load(path="results/results.jsonl"):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

def pareto(rows, path="results/pareto.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for xkey, ax, xlabel in ((("params"), axes[0], "parameters"),
                             (("flops_per_token"), axes[1], "forward FLOPs / token")):
        for arm in ("baseline", "ablation", "full"):
            pts = sorted([r for r in rows if r["arm"] == arm and r.get("sweep_type") == "param"],
                         key=lambda r: r[xkey])
            if not pts:
                continue
            x = [r[xkey] for r in pts]
            ax.plot(x, [r["bits_heldout"] for r in pts], "o-",
                    color=COLORS[arm], label=f"{arm} (held-out)")
            ax.plot(x, [r["bits_seen"] for r in pts], "o--", alpha=0.45,
                    color=COLORS[arm], label=f"{arm} (seen)")
        oracle = np.mean([r["oracle_heldout"] for r in rows])
        ax.axhline(oracle, ls=":", c="k", label=f"Bayes optimal ({oracle:.3f})")
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("bits / token (rollout rows)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[0].set_title("C1: parameter efficiency")
    axes[1].set_title("C1 control: is it just FLOPs?")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"wrote {path}")

def depth(rows, path="results/depth.png"):
    pts = sorted([r for r in rows if r.get("sweep_type") == "depth"], key=lambda r: r["n_steps"])
    by_n = {}
    for r in pts:
        by_n.setdefault(r["n_steps"], []).append(r["bits_heldout"])
    if len(by_n) < 2:
        print("skipping depth plot: need >=2 distinct n_steps")
        return
    ns = sorted(by_n)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(ns, [np.mean(by_n[n]) for n in ns], "o-", color=COLORS["full"])
    ax.set_xscale("log", base=2)
    ax.set_xlabel("recurrent depth N (fixed parameters)")
    ax.set_ylabel("bits / token, held-out")
    ax.set_title("C4: compute substituting for parameters")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"wrote {path}")

def mi_matrix(rows, path="results/mi_matrix.png"):
    # Restrict to the primary parameter sweep before picking a row. The
    # binary quantizer's uniform code charge (8/336) is exactly 0.0238 b/t
    # lower than FSQ's (16/336), so at identical model quality the binary
    # variant's row always wins a `min` taken over every sweep -- the same
    # provenance-inference bug family as Ruling 13. Restricting to
    # sweep_type=="param" also excludes the depth sweep, whose rows share
    # the FSQ quantizer but are not part of the intended comparison here.
    cand = [r for r in rows if r.get("mi_matrix") and r.get("sweep_type") == "param"]
    if not cand:
        print("skipping MI plot: no param-sweep run reported a code")
        return
    r = min(cand, key=lambda r: r["bits_heldout"])
    m = np.array(r["mi_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(m, cmap="magma", aspect="auto")
    ax.set_xlabel("rule table bit k")
    ax.set_ylabel("code dimension j")
    ax.set_title(f"C3: I(code_j ; rule_bit_k), bits -- arm={r['arm']} "
                 f"d_model={r['d_model']} quantizer={r['quantizer']}\n"
                 f"exact-rule probe acc = {r['probe_exact_rule_acc']:.3f}")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"wrote {path}")

def gap(rows, path="results/gap.png"):
    """C2 headline: held-minus-seen gap vs parameters, one series per arm.
    Previously only readable as the vertical distance between two lines on
    the Pareto plot -- this makes it a first-class figure."""
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for arm in ("baseline", "ablation", "full"):
        pts = sorted([r for r in rows if r["arm"] == arm and r.get("sweep_type") == "param"],
                     key=lambda r: r["params"])
        if not pts:
            continue
        ax.plot([r["params"] for r in pts], [r["gap"] for r in pts], "o-",
                color=COLORS[arm], label=arm)
    ax.axhline(0.0, ls=":", c="k", label="gap = 0")
    ax.set_xscale("log")
    ax.set_xlabel("parameters")
    ax.set_ylabel("gap = bits_heldout - bits_seen")
    ax.set_title("C2: held-minus-seen generalisation gap")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"wrote {path}")

def main():
    rows = load()
    pareto(rows)
    depth(rows)
    mi_matrix(rows)
    gap(rows)

if __name__ == "__main__":
    main()
