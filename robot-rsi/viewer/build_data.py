#!/usr/bin/env python3
"""Collect every run into viewer/data.json: scores, lessons, held-out tests and packed 3D replays (cached by genes)."""
import hashlib, json, os, pathlib, statistics, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
V = pathlib.Path(__file__).resolve().parent; R = V.parent; sys.path.insert(0, str(R)); import evolve as e
sys.path.insert(0, str(R / "lab")); import scorer as S, tasks3
CACHE = V / "cache"; CACHE.mkdir(exist_ok=True)


def replay(genes, strict=False):
    key = hashlib.sha1(json.dumps([genes, strict], sort_keys=True).encode()).hexdigest()[:12]
    f = CACHE / f"{key}.json"
    if not f.exists():
        env = {**os.environ, **({"TS_CURVE": "1"} if strict else {})}
        p = subprocess.run(["node", str(V / "record.mjs")], input=json.dumps([{"key": key, "spec": e.mech(genes)}]), capture_output=True, text=True, env=env, cwd=V)
        if p.returncode: raise RuntimeError(p.stderr[-500:])
        f.write_text(p.stdout)
    return key, json.loads(f.read_text())


def replay_task(genes, task):
    """Replay on an experiment task: its cargo, floor and motors, with realistic motors."""
    key = hashlib.sha1(json.dumps([genes, task], sort_keys=True).encode()).hexdigest()[:12]; f = CACHE / f"{key}.json"
    if not f.exists():
        p = subprocess.run(["node", str(V / "record.mjs")], input=json.dumps([{"key": key, "spec": S.spec(genes, S.TASKS[task])}]), capture_output=True, text=True, env={**os.environ, "TS_CURVE": "1"}, cwd=V)
        if p.returncode: raise RuntimeError(p.stderr[-500:])
        f.write_text(p.stdout)
    return key, json.loads(f.read_text())


def build():
    runs, jobs = [], []
    for f in sorted((R / "runs").glob("*.json")):
        r = json.loads(f.read_text())
        if "partial" in f.stem or not isinstance(r, dict) or "log" not in r: continue
        les, best, gens = {l["gen"]: l["lesson"] for l in r.get("lessons", [])}, None, []
        for g in sorted({x["gen"] for x in r["log"]}):
            rows = [x for x in r["log"] if x["gen"] == g]
            top = max(rows, key=lambda x: x["score"])
            if best is None or top["score"] > best["score"]: best = top
            gens.append({"gen": g, "scores": [x["score"] for x in rows], "best": best["score"], "lesson": les.get(g, ""), "genes": best["genes"], "_i": len(jobs)})
            jobs.append((best["genes"], False))
        run = {"id": f.stem, "mode": r["mode"], "model": r.get("model"), "gens": gens,
               "heldout": {k: {w: v[w]["score"] for w in v} for k, v in r.get("heldout", {}).items()}}
        if r["mode"] == "ai":
            run["_strict"] = len(jobs); jobs.append((best["genes"], True))
        runs.append(run)
    with ThreadPoolExecutor(6) as ex: out = list(ex.map(lambda j: replay(*j), jobs))
    for r in runs:
        for g in r["gens"]: g["replay"] = out[g.pop("_i")][0]
        if "_strict" in r: r["strict_replay"] = out[r.pop("_strict")][0]
    data = {"runs": runs, "replays": dict(out)}
    b = R / "runs" / "bench_scored.json"
    if b.exists():
        data["bench"] = [{k: x.get(k) for k in ("model", "think", "case", "tps", "solo_gb", "tokens", "error")} | {"scores": [y["score"] for y in x["results"]]} for x in json.loads(b.read_text())]
    mem = []
    for f in sorted((R / "runs" / "memory").glob("*.json")):
        x = json.loads(f.read_text()); mem.append({k: x[k] for k in ("arm", "task", "seed", "done")} | {"best": max((y["score"] for y in x["log"]), default=0), "notes": x.get("notes_after", ""), "robots": len(x["log"]) - 1, "fell": sum(y["falls"] == 5 for y in x["log"][1:])})
    if mem: data["memory"] = mem
    way = []
    for f in sorted((R / "runs" / "edit").glob("*__*.json")):
        x = json.loads(f.read_text()); b, ch, up = x["log"][0], 0, 0
        for g in range(2, 11):
            G = [y for y in x["log"] if y["gen"] == g]; ch += sum(y["genes"][k] != b["genes"][k] for y in G for k in b["genes"]); up += sum(y["score"] > b["score"] for y in G); b = max([b, *G], key=lambda y: y["score"])
        way.append({k: x[k] for k in ("arm", "task", "seed")} | {"best": b["score"], "robots": len(x["log"]) - 1, "fell": sum(y["falls"] == 5 for y in x["log"][1:]), "changed": ch, "better": up})
    if way: data["way"] = way
    L = [json.loads(f.read_text()) for f in sorted((R / "runs" / "library").glob("*__w*.json"))]; top = lambda r, g=10: max(y["score"] for y in r["log"] if y["gen"] <= g)
    if len(L) == 200 and all(r["done"] == 10 for r in L):
        data["lib"] = [{k: r[k] for k in ("arm", "task", "seed")} | {"curve": [top(r, g) for g in range(1, 11)], "robots": len(r["log"]) - 1, "fell": sum(y["falls"] == 5 for y in r["log"][1:])} for r in L]
        # hero: on one flat task, the run closest to the median of its arm, not the best one
        data["learned"] = []
        for a in ("start", "edit", "edit_lib"):
            q = [r for r in L if r["arm"] == ("edit" if a == "start" else a) and r["task"] == "w1_heavy_flat"]; md = statistics.median(top(r) for r in q); r = min(q, key=lambda r: abs(top(r) - md)); b = r["log"][0] if a == "start" else max(r["log"], key=lambda y: y["score"])
            k, rep = replay_task(b["genes"], "w1_heavy_flat"); data["replays"][k] = rep; data["learned"].append({"arm": a, "seed": r["seed"], "score": b["score"], "replay": k})
    tmp = V / "data.tmp"; tmp.write_text(json.dumps(data)); tmp.replace(V / "data.json")
    return data


if __name__ == "__main__":
    d = build(); print([(r["id"], len(r["gens"])) for r in d["runs"]], len(d["replays"]), "replays", (V / "data.json").stat().st_size // 1024, "KB")
