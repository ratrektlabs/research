"""Exploratory, not pre-registered: gen2 against replay after every generation. python3 lab/early_lead.py RUN_DIR OUT.json"""
import json, math, pathlib, random, statistics as st, sys
R = {(r["arm"], r["task"], r["seed"]): r["log"] for r in (json.loads(f.read_text()) for f in pathlib.Path(sys.argv[1]).glob("*__x*.json"))}
T = sorted({k[1] for k in R}); best = lambda a, t, s, g: max(x["score"] for x in R[a, t, s] if x["gen"] <= g); rng = random.Random(0); out = []
for g in range(2, 11):
    d = [st.mean(math.log2((best("gen2", t, s, g) + 10) / (best("replay", t, s, g) + 10)) for t in T) for s in range(10)]; b = sorted(st.mean(rng.choices(d, k=10)) for _ in range(20000))
    out.append(dict(generation=g, ratio=round(2 ** st.mean(d), 2), low90=round(2 ** b[1000], 2), high90=round(2 ** b[19000], 2), seeds_up=sum(v > 0 for v in d))); print(out[-1])
pathlib.Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
