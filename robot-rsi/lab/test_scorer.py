import json, time, scorer as s, pathlib
e = s.e; S = s.Scorer(8); t = time.time()
best = max(json.loads((s.LAB.parent / "runs/ai0.json").read_text())["log"], key=lambda r: r["score"])["genes"]
q = json.loads((s.LAB.parent / "runs/rnd1.json").read_text())["log"]; q = max(q, key=lambda r: r["score"])["genes"]
jobs = [(v["start"], k) for k, v in s.TASKS.items()] + [(best, "t1_flat"), (q, "t1_flat"), (best, "u3_ice"), (q, "u1_heavy"), (best, "u4_weak_uphill"), (q, "u4_weak_uphill")]
a = S.score(jobs); dt = time.time() - t; b = S.score(jobs[::-1])[::-1]
assert a == b, "not repeatable"; assert not any(x["errors"] for x in a)
assert s.spec(q, s.TEST["u4_weak_uphill"])["joints"][0]["motor"]["preset"] == "SG90" and not {json.dumps(v["start"]) for v in s.TRAIN.values()} & {json.dumps(v["start"]) for v in s.TEST.values()}
bad = S.score([({**q, "freq": float("nan")}, "t1_flat")])[0]; print("bad input ->", bad["score"], bad["errors"][:1])
for (g, k), x in zip(jobs, a): print(k, x["score"], x["builds"], "falls", x["falls"])
print(f"{len(jobs) * 5 / dt:.1f} sims/s", s.fingerprint())
