#!/usr/bin/env python3
"""Outer loop, experiment 3: does the agent get better on unseen tasks when it keeps its own best robots?
  library_exp.py random|agent OUT_DIR [--seeds 10] [--pilot]
Practice: 4 training tasks in a row. After each task the best robot goes into the library; the next task starts by testing the library.
Test on 4 unseen tasks, always at most 37 robots. Testing the 4 library robots uses up one generation of that budget.
Arms: random, edit             = no library (dice / the model change 1-4 genes of the best robot)
      random_lib, edit_lib     = start with the robots each of them saved during its own practice
      random_ailib             = dice, starting with the robots the model saved
The model only returns text; this program parses JSON from it. Finished generations are saved, so a stopped run continues."""
import argparse, pathlib, random, time
import tasks2, tasks3, edit_exp as x
m, S, e = x.m, x.S, x.e
FORCE = '\n\nFinal answer:\n{"lesson": "'


def history(r):
    """As in experiment 2, but robots from the library are named as such."""
    lib = {str(y["genes"]): y for y in r["library"]}; rows = x.history(r["log"]).split("\n")
    for i, y in enumerate(r["log"]):
        if y["gen"] == 2 and str(y["genes"]) in lib:
            res = "fell in 5 of 5 builds, score 0" if y["falls"] == S.BUILDS else f"score {y['score']:g}, fell in {y['falls']} of 5"
            rows[i] = f"{i + 1}. your saved robot from an earlier task ({S.TASKS[lib[str(y['genes'])]['task']]['text']}): {res} on this task"
    return "\n".join(rows)


def prompt(r):
    p = x.edit_prompt(r)
    if not r["library"] or r["done"] < 2: return p
    a, b = "Each robot was made by changing a few genes of the best robot at that time:", x.history(r["log"]); assert a in p and b in p
    return p.replace(b, history(r)).replace(a, "You first tried robots you saved from earlier tasks. Every other robot was made by changing a few genes of the best robot at that time:")


def usable(text, base):
    try: return (*x.parse_edit(text, base), None)
    except Exception as err: return [], "", f"{type(err).__name__}: {err}"[:200]


def ask(brain, runs, salt):
    """An answer without usable robots is continued once from 'Final answer:', so talking too long no longer costs a generation."""
    P = [prompt(r) for r in runs]; base = [m.best(r)["genes"] for r in runs]; A = [[t, n, False] for t, n in brain.ask(P, salt)]
    bad = [i for i, a in enumerate(A) if usable(a[0], base[i])[2]]
    if bad:
        ids = [brain.tok.apply_chat_template([{"role": "user", "content": P[i]}], add_generation_prompt=True, enable_thinking=False) + brain.tok.encode(A[i][0] + FORCE, add_special_tokens=False) for i in bad]
        brain.mx.random.seed(salt + 500000); o = brain.gen(brain.model, brain.tok, ids, max_tokens=500, sampler=brain.sampler, return_token_ids=True)
        for i, t, k in zip(bad, o.texts, o.token_ids): A[i] = [A[i][0] + FORCE + t, A[i][1] + len(k), True]
        brain.mx.clear_cache()
    return [(*usable(t, b), t, n, f) for (t, n, f), b in zip(A, base)]


def play(sc, runs, brain=None, salt=0):
    m.start(sc, runs)
    while todo := [r for r in runs if r["done"] < m.GENS]:
        g = min(r["done"] for r in todo); todo = [r for r in todo if r["done"] == g]; D = {}
        think = [r for r in todo if not (g == 1 and r["library"])]
        for r in todo:
            if r not in think: D[id(r)] = [y["genes"] for y in r["library"]]
            elif not brain: D[id(r)] = [e.mutate(m.best(r)["genes"], random.Random(f"x3{r['arm']}{r['task']}{r['seed']}{g}{i}")) for i in range(m.POP)]
        if brain and think:
            for r, (robots, lesson, err, text, n, forced) in zip(think, ask(brain, think, salt * 1000 + g)):
                r["answers"].append({"gen": g + 1, "tokens": n, "lesson": lesson, "error": err, "forced": forced, "text": text}); D[id(r)] = robots
        m.step(sc, todo, [D[id(r)] for r in todo])
        print(f"{'+'.join(sorted({r['arm'] for r in todo}))} gen {g + 1} runs {len(todo)} no robots {sum(not D[id(r)] for r in todo)} mean best {sum(m.best(r)['score'] for r in todo) / len(todo):.1f} {time.strftime('%H:%M')}", flush=True)


def practise(arm, sc, seeds, train, brain=None, salt=0):
    lib = {s: [] for s in seeds}
    for k, t in enumerate(train):
        runs = [m.open_run(arm, t, s, library=list(lib[s])) for s in seeds]; play(sc, runs, brain, salt + k)
        for r in runs:                                     # best robot of this task that is not in the library yet
            have = [y["genes"] for y in lib[r["seed"]]]; b = max((y for y in r["log"] if y["genes"] not in have), key=lambda y: y["score"])
            lib[r["seed"]].append({"task": t, "score": b["score"], "genes": b["genes"]})
        print("PRACTISED", arm, t, flush=True)
    return lib


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("who", choices=["random", "agent"]); p.add_argument("out"); p.add_argument("--seeds", type=int, default=10); p.add_argument("--pilot", action="store_true"); a = p.parse_args()
    m.OUT = pathlib.Path(a.out).resolve(); m.OUT.mkdir(parents=True, exist_ok=True); seeds = range(a.seeds); train, test = list(S.TRAIN), list(tasks3.NEW)
    if a.pilot: train, test, m.GENS = train[:2], list(tasks2.NEW)[:2], 4        # never touches the new tasks
    opened = lambda arm, lib, ss=seeds: [m.open_run(arm, t, s, library=lib[s] if lib else []) for s in ss for t in test]
    if a.who == "random":
        sc = S.Scorer(4); lib = practise("random_practice", sc, seeds, train); play(sc, opened("random", None) + opened("random_lib", lib))
    else:
        brain, sc = m.Brain(), S.Scorer(5); lib = practise("edit_practice", sc, seeds, train, brain, 400); play(sc, opened("random_ailib", lib))
        for k in range(0, a.seeds, 5):                     # both arms finish a block of seeds before the next block starts
            block = range(k, min(k + 5, a.seeds)); play(sc, opened("edit_lib", lib, block), brain, 420 + k); play(sc, opened("edit", None, block), brain, 440 + k); print("BLOCK DONE", k, flush=True)
    print(a.who.upper() + "_DONE", flush=True)
