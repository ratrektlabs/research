"""Trusted scoring for the outer-loop experiments. The agent never sees or edits this file: it only returns text.
Score of a robot = mean over 5 builds (as designed + 4 with every gene off by up to 1%) of max(0, forward - |sideways| / 2), 0 for a fall."""
import hashlib, json, pathlib, queue, random, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
LAB = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(LAB.parent)); import evolve as e
BUILDS = 5


def T(text, start, preset="MG90S", **env): return {"text": text, "start": e.clean({**e.START, **start}), "preset": preset, "env": {"friction": 0.6, **env}}


TRAIN = {
    "t1_flat": T("Flat floor with normal grip (friction 0.6). Servos: MG90S, 0.22 N·m.", {}),
    "t2_smooth": T("Flat, smooth floor with low grip (friction 0.35). Servos: MG90S, 0.22 N·m.", {"body_len": 90, "thigh": 30, "shin": 40, "hip_amp": 10}, friction=0.35),
    "t3_load": T("Flat floor, normal grip (friction 0.6). The robot carries 60 g of cargo. Servos: MG90S, 0.22 N·m.", {"body_len": 130, "body_w": 80, "leg_t": 10}, cargo=60),
    "t4_uphill": T("Uphill slope of 3 degrees, normal grip (friction 0.6). Servos: MG90S, 0.22 N·m.", {"body_w": 75, "thigh": 40, "shin": 30, "freq": 0.8}, slope=-3)}
TEST = {
    "u1_heavy": T("Flat floor, normal grip (friction 0.6). The robot carries 120 g of cargo. Servos: MG90S, 0.22 N·m.", {"body_len": 150, "body_w": 70, "leg_t": 9}, cargo=120),
    "u2_downhill": T("Downhill slope of 5 degrees, normal grip (friction 0.6). Servos: MG90S, 0.22 N·m.", {"body_len": 80, "thigh": 25, "shin": 25}, slope=5),
    "u3_ice": T("Flat, very slippery floor (friction 0.2). Servos: MG90S, 0.22 N·m.", {"body_len": 120, "body_w": 50, "thigh": 45, "shin": 35}, friction=0.2),
    "u4_weak_uphill": T("Uphill slope of 4 degrees, good grip (friction 0.7). Weaker servos: SG90, 0.18 N·m.", {"body_len": 110, "leg_x": 0.6, "freq": 1.4}, "SG90", slope=-4, friction=0.7)}
TASKS = {**TRAIN, **TEST}


def spec(genes, task):
    m = e.mech(genes, **task["env"])
    for j in m["joints"]: j["motor"]["preset"] = task["preset"]
    for p in m["parts"]:
        if p["id"].startswith("shin"): p["friction"] = task["env"]["friction"]   # contact = average of foot and floor, so make both the stated value
    return m


def fingerprint():
    h = hashlib.sha256()
    for f in sorted([LAB / "scorer.py", LAB / "sim_worker.mjs", LAB.parent / "evolve.py", *(LAB / "sim").glob("*.js")]): h.update(f.read_bytes())
    return h.hexdigest()[:16]


class Scorer:
    def __init__(self, workers=6):
        self.free = queue.Queue(); self.ex = ThreadPoolExecutor(workers)
        for _ in range(workers): self.free.put(self._start())

    def _start(self): return subprocess.Popen(["node", str(LAB / "sim_worker.mjs")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=LAB)

    def _sim(self, s):
        p = self.free.get()
        try:
            p.stdin.write(json.dumps(s) + "\n"); p.stdin.flush(); line = p.stdout.readline()
            if not line: raise OSError("worker died")
            return json.loads(line)
        except OSError as err:
            p.kill(); p = self._start(); return {"error": str(err)}
        finally: self.free.put(p)

    def score(self, jobs):
        """jobs: [(genes, task name)] -> one result per robot"""
        sims = []
        for g, t in jobs:
            rng = random.Random(json.dumps([g, t], sort_keys=True))           # same robot, same builds, every time
            sims += [spec(g, TASKS[t])] + [spec(e.clean({k: v * rng.uniform(.99, 1.01) for k, v in g.items()}), TASKS[t]) for _ in range(BUILDS - 1)]
        r, out = list(self.ex.map(self._sim, sims)), []
        for i in range(0, len(r), BUILDS):
            b = r[i:i + BUILDS]; s = [0.0 if "error" in x or x["fell"] else max(0.0, x["dx"] - abs(x["dy"]) / 2) for x in b]; n = b[0]
            out.append({"score": round(sum(s) / BUILDS, 1), "builds": [round(x, 1) for x in s], "falls": sum(bool(x.get("fell")) for x in b), "forward_mm": n.get("dx"), "sideways_mm": n.get("dy"),
                        "max_tilt_deg": n.get("tilt"), "peak_torque_share": round(n["torque"], 2) if "torque" in n else None, "errors": [x["error"] for x in b if "error" in x]})
        return out
