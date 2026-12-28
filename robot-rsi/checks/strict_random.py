"""Random baseline scored with speed-limited motors (strict simulator copy), then how fragile each winner is to 1% gene changes.
python3 checks/strict_random.py SEED OUT.json"""
import json, os, pathlib, random, sys, statistics as st
from concurrent.futures import ThreadPoolExecutor
R = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(R)); import evolve as e
os.environ["TS_CURVE"] = "1"; run = e.subprocess.run
e.subprocess = type("S", (), {"run": staticmethod(lambda c, **k: run([str(x).replace("node_modules/phyx3d/dist", "checks/sim_strict") for x in c], **k))})
seed = int(sys.argv[1]); rng = random.Random(seed); g0 = e.clean(e.START); log = [{"gen": 1, "genes": g0, **e.simulate(g0)}]
with ThreadPoolExecutor(2) as ex:
    for gen in range(2, 11):
        best = max(log, key=lambda r: r["score"]); rs = [e.mutate(best["genes"], rng) for _ in range(4)]
        log += [{"gen": gen, "genes": g, **x} for g, x in zip(rs, ex.map(e.simulate, rs))]
    best = max(log, key=lambda r: r["score"])
    near = list(ex.map(e.simulate, [e.clean({k: v * rng.uniform(.99, 1.01) for k, v in best["genes"].items()}) for _ in range(8)]))
out = {"seed": seed, "log": log, "near_best_1pct": [x["score"] for x in near]}; pathlib.Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
print(seed, "best", best["score"], "first", log[0]["score"], "errors", sum("error" in x for x in log), "| 1% neighbours", out["near_best_1pct"])
