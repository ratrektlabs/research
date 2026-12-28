"""Not pre-registered: how the arms of experiment 2 behaved. python3 lab/describe_edit.py RUN_DIR"""
import json, pathlib, statistics as st, sys
D = [json.loads(f.read_text()) for f in pathlib.Path(sys.argv[1]).glob("*__*.json")]; out = {}
for a in ("random", "rewrite", "edit"):
    X, changed, better = [], [], 0
    for r in (r for r in D if r["arm"] == a):
        b = r["log"][0]
        for g in range(2, 11):
            G = [x for x in r["log"] if x["gen"] == g]; X += G
            changed += [sum(x["genes"][k] != b["genes"][k] for k in b["genes"]) for x in G]; better += sum(x["score"] > b["score"] for x in G); b = max([b, *G], key=lambda x: x["score"])
    out[a] = dict(new_robots=len(X), fell_in_all_builds=round(st.mean(x["falls"] == 5 for x in X), 3), genes_changed_mean=round(st.mean(changed), 1), beat_the_best_so_far=round(better / len(X), 3), runs_that_never_improved=sum(max(x["score"] for x in r["log"]) == r["log"][0]["score"] for r in D if r["arm"] == a))
print(json.dumps(out, indent=1))
