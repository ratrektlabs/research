"""Not pre-registered: do the E10 conclusions survive other statistics, and how do scores grow? python3 lab/check_library.py RUN_DIR"""
import itertools, json, math, pathlib, statistics as st, sys
R = [json.loads(f.read_text()) for f in pathlib.Path(sys.argv[1]).glob("*.json")]; T = sorted({r["task"] for r in R if r["task"][0] == "w"}); ARMS = ["random", "edit", "random_lib", "random_ailib", "edit_lib"]
bst = lambda r, g=10: max(x["score"] for x in r["log"] if x["gen"] <= g); ref = {t: st.mean(bst(r) for r in R if r["arm"] == "random" and r["task"] == t) for t in T}
def diff(a, b, drop=None, off=10):
    v = {(r["arm"], r["seed"], r["task"]): math.log2((bst(r) + off) / (ref[r["task"]] + off)) for r in R if r["arm"] in (a, b)}
    return [st.mean(v[a, s, t] - v[b, s, t] for t in T if t != drop) for s in range(10)]
out = {}
for a, b in (("edit_lib", "edit"), ("edit_lib", "random_lib"), ("edit", "random")):
    d = diff(a, b); m, h = st.mean(d), 1.833 * st.stdev(d) / 10 ** .5
    flips = [abs(st.mean(x * y for x, y in zip(d, s))) >= abs(m) - 1e-12 for s in itertools.product((1, -1), repeat=10)]
    out[f"{a} minus {b}"] = dict(mean=round(m, 2), t_interval_90=[round(m - h, 2), round(m + h, 2)], sign_flip_p_two_sided=round(st.mean(flips), 3), median_seed=round(st.median(d), 2), without_one_task={t: round(st.mean(diff(a, b, t)), 2) for t in T}, offset_1=round(st.mean(diff(a, b, off=1)), 2), offset_50=round(st.mean(diff(a, b, off=50)), 2))
out["typical score after each generation, 1 = mean of random at the end"] = {a: [round(2 ** st.mean(math.log2((bst(r, g) + 10) / (ref[r["task"]] + 10)) for r in R if r["arm"] == a and r["task"] in T), 2) for g in range(1, 11)] for a in ARMS}
print(json.dumps(out, indent=1))
