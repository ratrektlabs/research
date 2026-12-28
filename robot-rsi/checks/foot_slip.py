"""How much do planted feet slide, from the recorded motion? (a skating robot would be an exploit)"""
import base64, json, struct, sys, pathlib
R = pathlib.Path(__file__).resolve().parent.parent; D = json.loads((R/"viewer/data.json").read_text())
def rot(q, v):
    x, y, z, w = q; n = (x*x+y*y+z*z+w*w)**.5; x, y, z, w = x/n, y/n, z/n, w/n
    t = [2*(y*v[2]-z*v[1]), 2*(z*v[0]-x*v[2]), 2*(x*v[1]-y*v[0])]
    return [v[0]+w*t[0]+y*t[2]-z*t[1], v[1]+w*t[1]+z*t[0]-x*t[2], v[2]+w*t[2]+x*t[1]-y*t[0]]
for r in D["runs"]:
    for name, k in (("best", r["gens"][-1]["replay"]), ("realistic servo", r.get("strict_replay"))):
        if not k: continue
        p = D["replays"][k]; raw = base64.b64decode(p["poses"]); P = struct.unpack(f"<{len(raw)//2}h", raw); nb = len(p["bodies"]); slip = tot = air = 0; grip = []; back = 0
        def foot(f, j):
            o = (f*nb+j)*7; hx = p["sizes"][j][0]/2; at = p["at"][j]
            c = [rot([a/32000 for a in P[o+3:o+7]], [at[0]+s*hx, at[1], at[2]-p["sizes"][j][2]/2]) for s in (-1, 1)]
            c = [[v[i]+P[o+i]/10 for i in range(3)] for v in c]; return min(c, key=lambda v: v[2])
        feet = [j for j, b in enumerate(p["bodies"]) if b.startswith("shin")]
        for f in range(p["frames"]-1):
            down = 0; v = []
            for j in feet:
                a, b = foot(f, j), foot(f+1, j)
                if a[2] < 1 and b[2] < 1:
                    down += 1; slip += abs(b[0]-a[0]); tot += 1; v.append((b[0]-a[0])/p['dt'])
            air += down == 0
            if v: grip.append(min(map(abs, v))); back += min(v) < -30
        print(f"{r['id']:6} {name:16} travelled {p['dx']:7} mm | planted feet slide {slip/max(tot,1)/p['dt']:.0f} mm/s vs body {p['dx']/6:.0f} mm/s | best-gripping foot slides {sorted(grip)[len(grip)//2]:.0f} mm/s (median) | some foot pushing backwards {100*back/(p['frames']-1):.0f}% | all feet off ground {100*air/(p['frames']-1):.0f}% of time")
