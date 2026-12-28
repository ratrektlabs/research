#!/usr/bin/env python3
"""Self-redesigning robot: propose bodies and gaits, test them in phyx3d, keep the best.

  evolve.py ai|random RUN_NAME [--gens 10] [--pop 4] [--seed 0] [--model sonnet]
  evolve.py heldout RUN_NAME      test the first and best robot on unseen conditions
"""
import argparse, json, math, pathlib, random, re, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).parent
# name: (low, high, meaning)
GENES = {
    "body_len": (60, 160, "body length, mm"), "body_w": (40, 100, "body width, mm"),
    "leg_x": (0.5, 0.95, "how far legs sit toward the body ends, fraction of half length"),
    "thigh": (20, 60, "thigh length, mm"), "shin": (20, 60, "shin length, mm"),
    "leg_t": (6, 12, "leg thickness, mm"), "freq": (0.4, 3.0, "gait frequency, Hz"),
    "hip_amp": (0, 45, "hip swing amplitude, deg"), "hip_bias": (-15, 15, "hip centre angle, deg"),
    "knee_amp": (0, 70, "knee lift amplitude, deg"),
    "knee_phase": (-180, 180, "knee phase relative to hip, deg"),
    "ph_fr": (0, 360, "front right leg phase vs front left, deg"),
    "ph_rl": (0, 360, "rear left leg phase, deg"), "ph_rr": (0, 360, "rear right leg phase, deg"),
}
START = dict(body_len=100, body_w=60, leg_x=0.8, thigh=35, shin=35, leg_t=8, freq=1.0, hip_amp=15,
             hip_bias=0, knee_amp=0, knee_phase=0, ph_fr=0, ph_rl=0, ph_rr=0)
HELDOUT = {"flat": {}, "slippery floor (0.3)": {"friction": 0.3}, "uphill 5 deg": {"slope": -5},
           "downhill 5 deg": {"slope": 5}, "100 g cargo": {"cargo": 100}}


def clean(g):
    return {k: round(min(hi, max(lo, float(g[k]))), 3) for k, (lo, hi, _) in GENES.items()}


def mech(g, friction=0.8, slope=0, cargo=0):
    hip_z, x0 = g["thigh"] + g["shin"], g["body_len"] / 2 * g["leg_x"]
    y0, t = g["body_w"] / 2 + g["leg_t"] / 2 + 2, g["leg_t"]
    body = {"id": "body", "shape": {"box": [g["body_len"], g["body_w"], 16]}, "position": [0, 0, hip_z],
            "extraMass": 80, "color": "#ff6b35"}
    if cargo:
        body["payloads"] = [{"mass": cargo, "at": [0, 0, hip_z + 12], "label": "cargo"}]
    parts, joints = [body], []
    for leg, sx, sy, ph in (("fl", 1, 1, 0), ("fr", 1, -1, g["ph_fr"]), ("rl", -1, 1, g["ph_rl"]), ("rr", -1, -1, g["ph_rr"])):
        x, y = sx * x0, sy * y0
        w = f"2*pi*{g['freq']}*t + {math.radians(ph):.4f}"
        parts += [{"id": f"thigh_{leg}", "shape": {"box": [t, t, g["thigh"]]}, "position": [x, y, g["shin"] + g["thigh"] / 2], "color": "#1a1a2e"},
                  {"id": f"shin_{leg}", "shape": {"box": [t, t, g["shin"]]}, "position": [x, y, g["shin"] / 2], "color": "#f5b041"}]
        joints += [{"id": f"hip_{leg}", "type": "revolute", "parent": "body", "child": f"thigh_{leg}", "anchor": [x, y, hip_z],
                    "axis": [0, 1, 0], "limits": [-60, 60],
                    "motor": {"preset": "MG90S", "target": f"ramp(t,0,0.5)*({g['hip_bias']} + {g['hip_amp']}*sin({w}))"}},
                   {"id": f"knee_{leg}", "type": "revolute", "parent": f"thigh_{leg}", "child": f"shin_{leg}", "anchor": [x, y, g["shin"]],
                    "axis": [0, 1, 0], "limits": [-10, 90],
                    "motor": {"preset": "MG90S", "target": f"ramp(t,0,0.5)*{g['knee_amp']}*max(0,sin({w} + {math.radians(g['knee_phase']):.4f}))"}}]
    return {"name": "robot", "duration": 6, "material": "PLA", "parts": parts, "joints": joints,
            "environment": {"friction": friction, "slope": slope}, "track": "body"}


def simulate(g, png=None, **env):
    """Score = mm travelled forward minus half the sideways drift; a robot that falls scores 0."""
    with tempfile.TemporaryDirectory() as d:
        f = pathlib.Path(d) / "robot.mech.json"
        f.write_text(json.dumps(mech(g, **env)))
        cmd = ["node", str(ROOT / "node_modules/phyx3d/dist/cli.js"), "mech", str(f), "--json", "--no-save"]
        p = subprocess.run(cmd + (["--png", str(png)] if png else []), capture_output=True, text=True, timeout=120)
    if not p.stdout.strip().startswith("{"):
        return {"score": 0.0, "error": (p.stderr or p.stdout)[-300:]}
    r = json.loads(p.stdout); d = r["data"]
    dx, dy = d["displacement"][:2]
    warn = [x["message"] for x in r["findings"] if x["status"] in ("warn", "fail")]
    return {"score": 0.0 if d["fell"] else round(max(0, dx - abs(dy) / 2), 1), "forward_mm": dx, "sideways_mm": dy,
            "fell": d["fell"], "max_tilt_deg": d["maxTilt"], "turned_deg": d["headingChange"],
            "peak_torque_share": round(max(m["peakDemand"] / m["rated"] for m in d["motors"]), 2), "warnings": warn[:3]}


def build_prompt(history, pop):
    genes = "\n".join(f"- {k}: {lo} to {hi} ({m})" for k, (lo, hi, m) in GENES.items())
    return f"""You redesign a small 3D-printed four-legged robot so it walks forward (+X) as far as possible in 6 seconds on a flat floor.
Score = forward mm minus half the sideways drift. A robot that falls scores 0. Servos are MG90S (0.22 N·m).
Joint targets for each leg, with w = 2*pi*freq*t + leg phase: hip = hip_bias + hip_amp*sin(w); knee = knee_amp*max(0, sin(w + knee_phase)).
Positive hip angle swings the foot toward -X. Positive knee angle folds the shin toward -X.
Genes and limits:
{genes}

All robots tested so far, with results:
{json.dumps(history)}

Reason briefly from the evidence, then propose {pop} new, different robots to test next.
End with one JSON object and nothing after it: {{"lesson": "one sentence on what the results taught you", "robots": [{{all genes}}, ...]}}"""


def ask_ai(history, pop, model):
    prompt = build_prompt(history, pop)
    p = subprocess.run(["claude", "-p", "--model", model, "--tools", "", "--output-format", "json"], input=prompt,
                       capture_output=True, text=True, timeout=300, cwd=tempfile.gettempdir())
    out = json.loads(p.stdout)
    text = out["result"]
    start = text.rfind('{"lesson"')
    data = json.loads(re.sub(r"```\s*$", "", text[start:].strip()))
    return [clean({**START, **r}) for r in data["robots"][:pop]], data["lesson"]


def mutate(parent, rng):
    g = dict(parent)
    for k in rng.sample(list(GENES), rng.randint(1, 4)):
        lo, hi, _ = GENES[k]
        g[k] = rng.uniform(lo, hi) if rng.random() < 0.3 else g[k] + rng.gauss(0, 0.15 * (hi - lo))
    return clean(g)


def evolve(a):
    out = ROOT / "runs" / f"{a.name}.json"; out.parent.mkdir(exist_ok=True)
    rng = random.Random(a.seed)
    log = [{"gen": 1, "genes": clean(START), **simulate(clean(START))}]
    lessons = []
    print(f"gen 1: {log[0]['score']}", flush=True)
    for gen in range(2, a.gens + 1):
        best = max(log, key=lambda r: r["score"])
        if a.mode == "ai":
            robots, lesson = ask_ai(log, a.pop, a.model); lessons.append({"gen": gen, "lesson": lesson})
        else:
            robots, lesson = [mutate(best["genes"], rng) for _ in range(a.pop)], ""
        with ThreadPoolExecutor(2) as ex:
            res = list(ex.map(simulate, robots))
        log += [{"gen": gen, "genes": g, **r} for g, r in zip(robots, res)]
        out.write_text(json.dumps({"mode": a.mode, "model": a.model if a.mode == "ai" else None, "log": log, "lessons": lessons}, indent=1))
        print(f"gen {gen}: tried {[r['score'] for r in res]} best {max(r['score'] for r in log)} {lesson}", flush=True)


def heldout(a):
    p = ROOT / "runs" / f"{a.name}.json"; run = json.loads(p.read_text())
    first, best = run["log"][0], max(run["log"], key=lambda r: r["score"])
    run["heldout"] = {n: {"first": simulate(first["genes"], **e), "best": simulate(best["genes"], **e)} for n, e in HELDOUT.items()}
    p.write_text(json.dumps(run, indent=1))
    for n, r in run["heldout"].items():
        print(a.name, "|", n, "| first", r["first"]["score"], "| best", r["best"]["score"], "| fell", r["best"]["fell"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ai", "random", "heldout"]); ap.add_argument("name")
    ap.add_argument("--gens", type=int, default=10); ap.add_argument("--pop", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--model", default="sonnet")
    a = ap.parse_args()
    heldout(a) if a.mode == "heldout" else evolve(a)
