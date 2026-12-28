"""Pre-registered analysis of outer-loop experiment 2 (see report/log.md, E9). python3 lab/analyse_edit.py RUN_DIR"""
import json, math, pathlib, random, statistics as st, sys
R = {(r["arm"], r["task"], r["seed"]): r for r in (json.loads(f.read_text()) for f in pathlib.Path(sys.argv[1]).glob("*.json"))}
TASKS, ARMS, SEEDS = ["v1_smooth_load", "v2_slick_downhill", "v3_loaded_uphill", "v4_weak_load"], ["random", "rewrite", "edit"], range(10)
missing = [k for k in ((a, t, s) for a in ARMS for t in TASKS for s in SEEDS) if k not in R or R[k]["done"] < 10]
if missing: sys.exit(f"not finished: {len(missing)} runs missing, for example {missing[:3]}")
B = {k: max(x["score"] for x in r["log"]) for k, r in R.items()}
ref = {t: st.mean(B["random", t, s] for s in SEEDS) for t in TASKS}
val = {(a, s): st.mean(math.log2((B[a, t, s] + 10) / (ref[t] + 10)) for t in TASKS) for a in ARMS for s in SEEDS}
print("best score, median [min-max] of 10 seeds"); print(f"{'arm':10}" + "".join(f"{t:>24}" for t in TASKS) + "   primary  robots  fell in all 5  unreadable")
for a in ARMS:
    c = [[B[a, t, s] for s in SEEDS] for t in TASKS]; rs = [R[a, t, s] for t in TASKS for s in SEEDS]; X = [x for r in rs for x in r["log"][1:]]
    print(f"{a:10}" + "".join(f"{st.median(v):.1f} [{min(v):.0f}-{max(v):.0f}]".rjust(24) for v in c) + f"{st.mean(val[a, s] for s in SEEDS):>10.2f}{len(X):>8}{st.mean(x['falls'] == 5 for x in X):>15.0%}{sum(bool(x['error']) for r in rs for x in r['answers']):>12}")
rng = random.Random(0)
for a, b in (("edit", "random"), ("edit", "rewrite"), ("rewrite", "random")):
    d = [val[a, s] - val[b, s] for s in SEEDS]; bs = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(20000))
    w = [(B[a, t, s] > B[b, t, s]) - (B[a, t, s] < B[b, t, s]) for t in TASKS for s in SEEDS]
    print(f"{a} minus {b}: {st.mean(d):+.2f}, 90% interval {bs[1000]:+.2f} to {bs[19000]:+.2f}, per seed {[round(x, 2) for x in d]}, wins {w.count(1)} ties {w.count(0)} losses {w.count(-1)}")
