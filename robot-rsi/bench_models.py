#!/usr/bin/env python3
"""Ask each local model for robots, then simulate them. Same prompts for every model.
Histories come only from the start robot and random search (rnd0.json), never from Claude.
  bench_models.py gen MODEL OUT.jsonl [--think] [--max-tokens N] [--n 4]   LLM only (clean speed numbers)
  bench_models.py score OUT.jsonl...                                       simulate, print a summary
"""
import argparse, json, pathlib, random, statistics as st, subprocess
from concurrent.futures import ThreadPoolExecutor
import evolve as e

ROOT = pathlib.Path(__file__).parent
RND = json.loads((ROOT / "rnd0.json").read_text())["log"]
HIST = {"cold": RND[:1], "warm": RND[:21]}


def parse(text):
    """Last JSON object that holds "robots", ignoring anything the model thought out loud first."""
    text = text.split("</think>")[-1]
    dec, data, i = json.JSONDecoder(), None, text.find("{")
    while i >= 0:
        try:
            d, end = dec.raw_decode(text[i:])
            if isinstance(d, dict) and "robots" in d:
                data = d
            i = text.find("{", i + end)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
    if data is None:
        raise ValueError("no JSON answer")
    if not data["robots"]:
        raise ValueError("empty robot list")
    robots, known, nested = [], [], []
    for r in data["robots"][:4]:
        if isinstance(r.get("genes"), dict):    # copied the history layout: readable, but not the requested format
            r = r["genes"]; nested.append(1)
        known.append(len(set(r) & set(e.GENES)))
        robots.append(e.clean({**e.START, **{k: v for k, v in r.items() if k in e.GENES}}))
    return robots, str(data.get("lesson", "")), known, len(nested)


def gen(a):
    cases = ["cold"] * a.n + ["warm"] * a.n
    job = {"prompts": [e.build_prompt(HIST[c], 4) for c in cases], "max_tokens": a.max_tokens, "think": a.think, "speed_test": True}
    p = subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "local_llm.py"), a.model], input=json.dumps(job), capture_output=True, text=True)
    rows = [json.loads(l[7:]) for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    if len(rows) < len(cases):
        print(a.model, "ONLY", len(rows), "answers", p.stderr[-600:])
    with open(a.out, "w") as f:
        for c, r in zip(cases, rows):
            f.write(json.dumps({"model": a.model.split("/")[-1], "think": a.think, "max_tokens": a.max_tokens, "case": c, **r}) + "\n")
    print("done", a.model, "think" if a.think else "plain", [r["tokens"] for r in rows], flush=True)


def score(a):
    rows = [json.loads(l) for f in a.files for l in open(f)]
    rng = random.Random(0)                       # two no-brain baselines on the same cases
    for name in ("fully random", "random mutation"):
        for c in ["cold"] * 4 + ["warm"] * 4:
            top = max(HIST[c], key=lambda h: h["score"])["genes"]
            rows.append({"model": name, "think": False, "case": c, "tps": 0, "prompt_tps": 0, "solo_gb": 0, "tokens": 0, "known": [14] * 4, "nested": 0,
                         "robots": [e.clean({k: rng.uniform(lo, hi) for k, (lo, hi, _) in e.GENES.items()}) if name == "fully random" else e.mutate(top, rng) for _ in range(4)]})
    jobs = []
    for r in rows:
        if "robots" in r: jobs += [(r, g) for g in r["robots"]]; continue
        try:
            r["robots"], r["lesson"], r["known"], r["nested"] = parse(r["text"])
        except Exception as err:
            r["error"], r["robots"] = f"{type(err).__name__}: {err}", []
        jobs += [(r, g) for g in r["robots"]]
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda j: e.simulate(j[1]), jobs))
    for r in rows:
        old = [h["genes"] for h in HIST[r["case"]]]
        r["copies"] = sum(g in old for g in r["robots"]); r["results"] = []
    for (r, _), x in zip(jobs, res):
        r["results"].append(x)
    pathlib.Path(a.save).write_text(json.dumps(rows, indent=1))
    for m, th in dict.fromkeys((r["model"], r["think"]) for r in rows):
        rs = [r for r in rows if (r["model"], r["think"]) == (m, th)]
        print(f"\n{m} think={th}: valid {sum('error' not in r for r in rs)}/{len(rs)}, all genes {sum(k == 14 for r in rs for k in r.get('known', []))}/{sum(len(r['robots']) for r in rs)}, "
              f"tps {st.median(r['tps'] for r in rs)}, prompt tps {st.median(r['prompt_tps'] for r in rs)}, gb {max(r['solo_gb'] for r in rs)}, tokens {[r['tokens'] for r in rs]}")
        print(f"   nested format {sum(r.get('nested', 0) > 0 for r in rs)}/{len(rs)}, copied an old robot {sum(r['copies'] for r in rs)}")
        for c in ("cold", "warm"):
            xs = [x["score"] for r in rs if r["case"] == c for x in r["results"]]
            if xs: print(f"    {c} mean {st.mean(xs):.1f} best {max(xs)} share>0 {sum(x > 1 for x in xs)}/{len(xs)} fell {sum(bool(x.get('fell')) for r in rs if r['case'] == c for x in r['results'])}")
            print("  ", c, [[x["score"] for x in r["results"]] if "error" not in r else r["error"][:40] for r in rs if r["case"] == c])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen"); g.add_argument("model"); g.add_argument("out"); g.add_argument("--think", action="store_true")
    g.add_argument("--max-tokens", type=int, default=2500); g.add_argument("--n", type=int, default=4)
    s = sub.add_parser("score"); s.add_argument("files", nargs="+"); s.add_argument("--save", default="runs/bench_scored.json")
    a = ap.parse_args(); {"gen": gen, "score": score}[a.cmd](a)
