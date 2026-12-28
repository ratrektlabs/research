"""Pre-registered analysis of outer-loop experiment 4 (see report/log.md, E11). python3 lab/analyse_train.py RUN_DIR"""
import json, math, pathlib, random, statistics as st, sys
R = {(r["arm"], r["task"], r["seed"]): r for r in (json.loads(f.read_text()) for f in pathlib.Path(sys.argv[1]).glob("*__x*.json"))}
TASKS, ARMS, SEEDS = ["x1_mid_load", "x2_smooth_uphill", "x3_loaded_downhill", "x4_weak_smooth"], ["random", "replay", "base", "control", "gen1", "gen2"], range(10)
missing = [k for k in ((a, t, s) for a in ARMS for t in TASKS for s in SEEDS) if k not in R or R[k]["done"] < 10]
if missing: sys.exit(f"not finished: {len(missing)} runs missing, for example {missing[:3]}")
B = {k: max(x["score"] for x in r["log"]) for k, r in R.items()}; ref = {t: st.mean(B["random", t, s] for s in SEEDS) for t in TASKS}
val = {(a, s): st.mean(math.log2((B[a, t, s] + 10) / (ref[t] + 10)) for t in TASKS) for a in ARMS for s in SEEDS}


def hits(r):
    for x in r["log"]:
        if x["gen"] > 1: yield x["score"] > max(y["score"] for y in r["log"] if y["gen"] < x["gen"])


print("best score, median [min-max] of 10 seeds"); print(f"{'arm':9}" + "".join(f"{t:>24}" for t in TASKS) + "   primary  typical  robots  fell in all 5  beat best so far")
for a in ARMS:
    c = [[B[a, t, s] for s in SEEDS] for t in TASKS]; rs = [R[a, t, s] for t in TASKS for s in SEEDS]; X = [x for r in rs for x in r["log"][1:]]; v = st.mean(val[a, s] for s in SEEDS)
    print(f"{a:9}" + "".join(f"{st.median(q):.1f} [{min(q):.0f}-{max(q):.0f}]".rjust(24) for q in c) + f"{v:>10.2f}{2 ** v:>8.2f}x{len(X):>8}{st.mean(x['falls'] == 5 for x in X):>15.0%}{st.mean(h for r in rs for h in hits(r)):>18.1%}")
rng = random.Random(0)
for q, a, b in (("A. PRIMARY self-improvement", "gen2", "base"), ("B. PRIMARY beats luck with the same memory", "gen2", "replay"), ("beats plain luck", "gen2", "random"), ("second round adds", "gen2", "gen1"), ("choosing wins matters", "gen2", "control"), ("first round", "gen1", "base"), ("untrained against luck", "base", "random"), ("memory for luck", "replay", "random")):
    d = [val[a, s] - val[b, s] for s in SEEDS]; bs = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(20000)); w = [(B[a, t, s] > B[b, t, s]) - (B[a, t, s] < B[b, t, s]) for t in TASKS for s in SEEDS]
    flips = [abs(sum(v if i >> k & 1 else -v for k, v in enumerate(d))) for i in range(1024)]; p = st.mean(f >= abs(sum(d)) - 1e-9 for f in flips)
    print(f"{q}: {a} minus {b}: {st.mean(d):+.2f}, 90% interval {bs[1000]:+.2f} to {bs[19000]:+.2f} (x{2 ** st.mean(d):.2f}), sign-flip p {p:.3f}, seeds up {sum(v > 0 for v in d)}/10, wins {w.count(1)} ties {w.count(0)} losses {w.count(-1)}")
