"""Pre-registered analysis of outer-loop experiment 3 (see report/log.md, E10). python3 lab/analyse_library.py RUN_DIR"""
import json, math, pathlib, random, statistics as st, sys
R = {(r["arm"], r["task"], r["seed"]): r for r in (json.loads(f.read_text()) for f in pathlib.Path(sys.argv[1]).glob("*.json"))}
TASKS, ARMS, SEEDS = ["w1_heavy_flat", "w2_uphill", "w3_weak_downhill", "w4_slick_load"], ["random", "edit", "random_lib", "random_ailib", "edit_lib"], range(10)
missing = [k for k in ((a, t, s) for a in ARMS for t in TASKS for s in SEEDS) if k not in R or R[k]["done"] < 10]
if missing: sys.exit(f"not finished: {len(missing)} runs missing, for example {missing[:3]}")
B = {k: max(x["score"] for x in r["log"]) for k, r in R.items()}
ref = {t: st.mean(B["random", t, s] for s in SEEDS) for t in TASKS}
val = {(a, s): st.mean(math.log2((B[a, t, s] + 10) / (ref[t] + 10)) for t in TASKS) for a in ARMS for s in SEEDS}
print("best score, median [min-max] of 10 seeds"); print(f"{'arm':14}" + "".join(f"{t:>24}" for t in TASKS) + "   primary  robots  fell in all 5  no robots  continued")
for a in ARMS:
    c = [[B[a, t, s] for s in SEEDS] for t in TASKS]; rs = [R[a, t, s] for t in TASKS for s in SEEDS]; X = [x for r in rs for x in r["log"][1:]]; A = [y for r in rs for y in r["answers"]]
    print(f"{a:14}" + "".join(f"{st.median(v):.1f} [{min(v):.0f}-{max(v):.0f}]".rjust(24) for v in c) + f"{st.mean(val[a, s] for s in SEEDS):>10.2f}{len(X):>8}{st.mean(x['falls'] == 5 for x in X):>15.0%}{sum(bool(y['error']) for y in A):>11}{sum(y['forced'] for y in A):>11}")
rng = random.Random(0)
for q, a, b in (("A. PRIMARY self-improvement", "edit_lib", "edit"), ("B. PRIMARY beats luck", "edit_lib", "random_lib"), ("whose robots are better", "random_ailib", "random_lib"), ("who builds on them better", "edit_lib", "random_ailib"), ("library for dice", "random_lib", "random"), ("no library", "edit", "random")):
    d = [val[a, s] - val[b, s] for s in SEEDS]; bs = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(20000)); w = [(B[a, t, s] > B[b, t, s]) - (B[a, t, s] < B[b, t, s]) for t in TASKS for s in SEEDS]
    print(f"{q}: {a} minus {b}: {st.mean(d):+.2f}, 90% interval {bs[1000]:+.2f} to {bs[19000]:+.2f}, per seed {[round(x, 2) for x in d]}, wins {w.count(1)} ties {w.count(0)} losses {w.count(-1)}")
print("practice, median best per task:", {a: {t: round(st.median(max(x["score"] for x in R[a, t, s]["log"]) for s in SEEDS), 1) for t in ("t1_flat", "t2_smooth", "t3_load", "t4_uphill")} for a in ("random_practice", "edit_practice")})
print("score right after testing the library, before any change (median over runs):", {a: round(st.median(max(x["score"] for x in R[a, t, s]["log"] if x["gen"] <= 2) for t in TASKS for s in SEEDS), 1) for a in ("random_lib", "edit_lib")})
