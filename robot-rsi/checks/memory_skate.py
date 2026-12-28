"""Do the best robots of the memory experiment step or skate? python3 checks/memory_skate.py RUN_DIR OUT_PREFIX TASK [ARM,ARM]
For the best robots of each test task: how fast the best-gripping planted foot slides, time airborne, whether the limp robot
(all swings set to zero) also travels, and whether the recorded distance matches the scored one."""
import base64, json, math, os, pathlib, statistics as st, struct, subprocess, sys
R = pathlib.Path(__file__).resolve().parent.parent; sys.path[:0] = [str(R / "lab"), str(R)]; import scorer as S, tasks2, tasks3, tasks4
D = [json.loads(f.read_text()) for f in pathlib.Path(sys.argv[1]).glob("*.json")]
def rot(q, v):
    x, y, z, w = q; n = (x*x+y*y+z*z+w*w)**.5; x, y, z, w = x/n, y/n, z/n, w/n
    t = [2*(y*v[2]-z*v[1]), 2*(z*v[0]-x*v[2]), 2*(x*v[1]-y*v[0])]
    return [v[0]+w*t[0]+y*t[2]-z*t[1], v[1]+w*t[1]+z*t[0]-x*t[2], v[2]+w*t[2]+x*t[1]-y*t[0]]
jobs, meta = [], []
for t in [sys.argv[3]]:
    for a in (sys.argv[4].split(",") if len(sys.argv) > 4 else ("random_warm", "random", "notes", "none")):
        rows = [(max(r["log"], key=lambda x: x["score"]), r["seed"]) for r in D if r["arm"] == a and r["task"] == t]
        x, s = max(rows, key=lambda q: q[0]["score"]); limp = {**x["genes"], "hip_amp": 0, "knee_amp": 0}
        for kind, g in (("walk", x["genes"]), ("limp", limp)): jobs.append({"key": len(jobs), "spec": S.spec(g, S.TASKS[t])}); meta.append((t, a, s, kind, x))
p = subprocess.run(["node", str(R / "viewer/record.mjs")], input=json.dumps(jobs), capture_output=True, text=True, env={**os.environ, "TS_CURVE": "1"}, cwd=R / "viewer")
if p.returncode: sys.exit(p.stderr[-800:])
res = [json.loads(l) for l in p.stdout.splitlines()]; out = []
for i in range(0, len(res), 2):
    p, limp, (t, a, s, _, x) = res[i], res[i + 1], meta[i]; raw = base64.b64decode(p["poses"]); P = struct.unpack(f"<{len(raw)//2}h", raw); nb = len(p["bodies"])
    def foot(f, j):
        o = (f*nb+j)*7; at, h = p["at"][j], p["sizes"][j]; c = []
        for sg in (-1, 1): v = rot([q/32000 for q in P[o+3:o+7]], [at[0]+sg*h[0]/2, at[1], at[2]-h[2]/2]); c.append([v[k]+P[o+k]/10 for k in range(3)])
        return min(c, key=lambda v: v[2])
    feet = [j for j, b in enumerate(p["bodies"]) if b.startswith("shin")]; F = [[foot(f, j) for j in feet] for f in range(p["frames"])]
    tan = math.tan(math.radians(S.TASKS[t]["env"].get("slope", 0))); F = [[[v[0], v[1], v[2] + v[0]*tan] for v in f] for f in F]   # height above the sloping floor
    grip, air = [], 0
    for A, B in zip(F, F[1:]):
        v = [abs(b[0]-q[0])/p["dt"] for q, b in zip(A, B) if q[2] < 1.5 and b[2] < 1.5]; air += not v
        if v: grip.append(min(v))
    g = x["genes"]; sweep = 2*(g["thigh"]+g["shin"])*math.sin(math.radians(g["hip_amp"]))
    o = dict(task=t, arm=a, seed=s, score=x["score"], scored_mm=x["forward_mm"], recorded_mm=p["dx"], body_mm_s=round(p["dx"]/6), best_grip_slide_mm_s=round(st.median(grip)) if grip else None, airborne=round(air/(p["frames"]-1), 2), mm_per_cycle=round(p["dx"]/6/g["freq"]), foot_sweep_mm=round(sweep), limp_mm=limp["dx"], lowest_foot_z=[round(min(v[2] for v in F[k]), 1) for k in (20, -1)])
    out.append(o); print(o)
pathlib.Path(f"{sys.argv[2]}_{sys.argv[3]}.json").write_text(json.dumps(out, indent=1))
