"""Best robot of each run with speed-limited motors, plus 8 copies with genes off by up to 1%. python3 checks/strict_winners.py OUT.json RUN..."""
import json, os, pathlib, random, sys, statistics as st
from concurrent.futures import ThreadPoolExecutor
R = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(R)); import evolve as e
os.environ["TS_CURVE"] = "1"; run = e.subprocess.run
e.subprocess = type("S", (), {"run": staticmethod(lambda c, **k: run([str(x).replace("node_modules/phyx3d/dist", "checks/sim_strict") for x in c], **k))})
rng, out = random.Random(0), {}
with ThreadPoolExecutor(5) as ex:
    for n in sys.argv[2:]:
        b = max(json.loads((R / f"runs/{n}.json").read_text())["log"], key=lambda r: r["score"]); g = b["genes"]
        s = [x["score"] for x in ex.map(e.simulate, [g] + [e.clean({k: v * rng.uniform(.99, 1.01) for k, v in g.items()}) for _ in range(8)])]
        out[n] = {"ideal": b["score"], "strict": s[0], "strict_1pct": s[1:]}; print(n, out[n], flush=True)
pathlib.Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
