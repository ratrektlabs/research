#!/usr/bin/env python3
"""Outer loop, experiment 2: does a better harness make the same small model beat random mutation?
  edit_exp.py random|agent OUT_DIR [--tasks new|train] [--seeds 10] [--arms edit,rewrite]
Arms: random  = dice change 1-4 genes of the best robot (evolve.mutate)
      edit    = the model changes 1-4 genes of the best robot; distances of robots that fell in every build are hidden
      rewrite = the unimproved agent of experiment 1 without a notebook: it writes whole robots
The model only returns text; this program parses JSON from it. Finished generations are saved, so a stopped run continues."""
import argparse, json, pathlib, random, time
import tasks2, memory_exp as m
S, e = m.S, m.e; MAX_CHANGES = 4


def history(log):
    """Each robot as a change from the best robot before its generation."""
    rows, bases = [], {}
    for i, x in enumerate(log):
        old = [y for y in log if y["gen"] < x["gen"]]; b = max(old, key=lambda y: y["score"]) if old else None
        what = "starting robot" if b is None else ", ".join(f"{k} {b['genes'][k]:g} -> {x['genes'][k]:g}" for k in m.COLS if x["genes"][k] != b["genes"][k]) or "no change"
        if x["falls"] == S.BUILDS: res = "fell in 5 of 5 builds, score 0"
        else: res = f"score {x['score']:g}, fell in {x['falls']} of 5" + (f", drifted {abs(x['sideways_mm']):g} mm sideways" if x["falls"] == 0 else "")
        if b is not None: res += f" (robot {log.index(b) + 1} before the change: {b['score']:g})"
        rows.append(f"{i + 1}. {what}: {res}")
    return "\n".join(rows)


def edit_prompt(r):
    b = m.best(r); n = r["log"].index(b) + 1
    return f"""{m.rules(r['task'])}

Best robot so far is robot {n}, score {b['score']:g}, fell in {b['falls']} of 5 builds:
{json.dumps(b['genes'])}

All tests so far. Each robot was made by changing a few genes of the best robot at that time:
{history(r['log'])}

Propose {m.POP} different variants of robot {n} to test next. Each variant changes 1 to {MAX_CHANGES} genes and keeps the rest. Reason briefly from the tests: build on changes that raised the score, do not repeat changes that caused falls.
End with one JSON object and nothing after it, listing only the changed genes: {{"lesson": "one sentence on what the tests taught you", "robots": [{{"leg_x": .., "freq": ..}}, {{"body_w": ..}}, {{"knee_phase": .., "ph_rl": .., "shin": ..}}, {{"hip_bias": .., "leg_t": ..}}]}}
The gene names in that line only show the format; choose your own genes and values."""


def parse_edit(text, base):
    dec, data, i = json.JSONDecoder(), None, text.find("{")
    while i >= 0:
        try:
            d, end = dec.raw_decode(text[i:])
            if isinstance(d, dict) and isinstance(d.get("robots"), list): data = d
            i = text.find("{", i + end)
        except json.JSONDecodeError: i = text.find("{", i + 1)
    if data is None: raise ValueError("no JSON answer")
    out = []
    for c in data["robots"][:m.POP]:
        if isinstance(c.get("genes"), dict): c = c["genes"]
        c = [(k, float(v)) for k, v in c.items() if k in e.GENES]; c = [(k, v) for k, v in c if e.clean({**base, k: v})[k] != base[k]][:MAX_CHANGES]
        if c: out.append(e.clean({**base, **dict(c)}))
    if not out: raise ValueError("no usable change")
    return out, str(data.get("lesson", ""))


def play_edit(brain, sc, runs, salt):
    m.start(sc, runs)
    while todo := [r for r in runs if r["done"] < m.GENS]:
        g = min(r["done"] for r in todo); todo = [r for r in todo if r["done"] == g]; designs = []
        for r, (text, n) in zip(todo, brain.ask([edit_prompt(r) for r in todo], salt * 1000 + g)):
            try: robots, lesson = parse_edit(text, m.best(r)["genes"]); err = None
            except Exception as x: robots, lesson, err = [], "", f"{type(x).__name__}: {x}"[:200]
            r["answers"].append({"gen": g + 1, "tokens": n, "lesson": lesson, "error": err, "text": text}); designs.append(robots)
        m.step(sc, todo, designs); print(f"edit gen {g + 1} runs {len(todo)} unreadable {sum(not d for d in designs)} mean best {sum(m.best(r)['score'] for r in todo) / len(todo):.1f} {time.strftime('%H:%M')}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("who", choices=["random", "agent"]); p.add_argument("out"); p.add_argument("--tasks", default="new"); p.add_argument("--seeds", type=int, default=10); p.add_argument("--arms", default="edit,rewrite"); a = p.parse_args()
    m.OUT = pathlib.Path(a.out).resolve(); m.OUT.mkdir(parents=True, exist_ok=True); tasks = tasks2.NEW if a.tasks == "new" else S.TRAIN
    opened = lambda arm, seeds: [m.open_run(arm, t, s) for s in seeds for t in tasks]
    if a.who == "random":
        sc = S.Scorer(4); runs = opened("random", range(a.seeds)); m.start(sc, runs)
        while todo := [r for r in runs if r["done"] < m.GENS]:
            m.step(sc, todo, [[e.mutate(m.best(r)["genes"], random.Random(f"x2{r['task']}{r['seed']}{r['done']}{i}")) for i in range(m.POP)] for r in todo]); print("random gen", todo[0]["done"], time.strftime("%H:%M"), flush=True)
    else:
        brain, sc = m.Brain(), S.Scorer(5)
        for k in range(0, a.seeds, 5):                      # both arms finish a block of seeds before the next block starts
            block = range(k, min(k + 5, a.seeds))
            if "edit" in a.arms: play_edit(brain, sc, opened("edit", block), 200 + k)
            if "rewrite" in a.arms: m.play(brain, sc, opened("rewrite", block), 300 + k)
            print("BLOCK DONE", k, flush=True)
    print(a.who.upper() + "_DONE", flush=True)
