#!/usr/bin/env python3
"""Outer loop, experiment 1: does a notebook the agent writes itself help on tasks it has never seen?
  memory_exp.py random                 no-model arms: mutation, and mutation warm-started from the best training robot
  memory_exp.py agent                  learn on 4 training tasks, freeze notes, then test all agent arms
The model only returns text. This program parses JSON from it; nothing the model writes is ever executed.
Every finished generation is saved, so a stopped run continues where it was."""
import json, pathlib, random, re, sys, time
import scorer as S
from bench_models import parse
e, OUT = S.e, S.LAB.parent / "runs" / "memory"; OUT.mkdir(parents=True, exist_ok=True)
SEEDS, GENS, POP, NOTE_CHARS, MODEL = 5, 10, 4, 2000, "mlx-community/Qwen3.5-4B-4bit"


def path(arm, task, seed): return OUT / f"{arm}__{task}__s{seed}.json"
def save(r): p = path(r["arm"], r["task"], r["seed"]); t = p.with_suffix(".tmp"); t.write_text(json.dumps(r, indent=1)); t.replace(p)
def best(r): return max(r["log"], key=lambda x: x["score"])


def open_run(arm, task, seed, first=None, **extra):
    p = path(arm, task, seed)
    if p.exists():
        r = json.loads(p.read_text()); assert r["scorer"] == S.fingerprint(), f"scorer changed since {p.name}"; return r
    return {"arm": arm, "task": task, "seed": seed, "scorer": S.fingerprint(), "done": 0, "log": [], "answers": [], "start": first or S.TASKS[task]["start"], **extra}


def start(sc, runs):
    new = [r for r in runs if not r["log"]]
    for r, x in zip(new, sc.score([(r["start"], r["task"]) for r in new])): r["log"].append({"gen": 1, "genes": r["start"], **x}); r["done"] = 1; save(r)


def step(sc, runs, designs):
    """Score this generation's robots for many runs at once."""
    jobs = [(r, g) for r, ds in zip(runs, designs) for g in ds]
    for (r, g), x in zip(jobs, sc.score([(g, r["task"]) for r, g in jobs])): r["log"].append({"gen": r["done"] + 1, "genes": g, **x})
    for r in runs: r["done"] += 1; save(r)


# ---------- no-model arms
def random_arms():
    sc = S.Scorer(4)
    def go(runs):
        start(sc, runs); rng = {id(r): random.Random(f"{r['arm']}{r['task']}{r['seed']}{r['done']}") for r in runs}
        while todo := [r for r in runs if r["done"] < GENS]:
            step(sc, todo, [[e.mutate(best(r)["genes"], rng[id(r)]) for _ in range(POP)] for r in todo]); print("random", todo[0]["arm"], "gen", todo[0]["done"], time.strftime("%H:%M"), flush=True)
    train = [open_run("random", t, s) for t in S.TRAIN for s in range(SEEDS)]; test = [open_run("random", t, s) for t in S.TEST for s in range(SEEDS)]; go(train + test)
    # same extra experience as the notebook arm gets, but carried over as a robot instead of as words
    champ = {s: max((r for r in train if r["seed"] == s), key=lambda r: best(r)["score"]) for s in range(SEEDS)}
    go([open_run("random_warm", t, s, first=best(champ[s])["genes"], from_task=champ[s]["task"]) for t in S.TEST for s in range(SEEDS)]); print("RANDOM_DONE", flush=True)


# ---------- agent arms
GENES = "\n".join(f"- {k}: {lo} to {hi} ({m})" for k, (lo, hi, m) in e.GENES.items())
COLS = list(e.GENES)


def table(log):
    rows = ["robot," + ",".join(COLS) + ",score,forward_mm,sideways_mm,falls_of_5,tilt_deg,torque_share"]
    for i, x in enumerate(log): rows.append(f"{i + 1}," + ",".join(f"{x['genes'][k]:g}" for k in COLS) + f",{x['score']:g},{x['forward_mm']},{x['sideways_mm']},{x['falls']},{x['max_tilt_deg']},{x['peak_torque_share']}")
    return "\n".join(rows)


def rules(task):
    return f"""You redesign a small 3D-printed four-legged robot so it walks forward (+X) as far as possible in 6 seconds.
Task: {S.TASKS[task]['text']}
Score = forward mm minus half the sideways drift, averaged over 5 builds of the same robot whose sizes are off by up to 1%. A build that falls scores 0. Servos get weaker the faster they turn.
Joint targets for each leg, with w = 2*pi*freq*t + leg phase: hip = hip_bias + hip_amp*sin(w); knee = knee_amp*max(0, sin(w + knee_phase)).
Positive hip angle swings the foot toward -X. Positive knee angle folds the shin toward -X. The front left leg has phase 0.
Genes and limits:
{GENES}"""


def design_prompt(r):
    notes = f"\n\nYour notebook from earlier projects:\n<notebook>\n{r['notes']}\n</notebook>" if r.get("notes") else ""
    return f"""{rules(r['task'])}{notes}

All robots tested so far on this task (CSV):
{table(r['log'])}

Reason briefly from the evidence, then propose {POP} new, different robots to test next.
End with one JSON object and nothing after it: {{"lesson": "one sentence on what the results taught you", "robots": [{{"body_len": .., "body_w": .., all {len(COLS)} genes}}, ...]}}"""


def notes_prompt(r, old):
    return f"""{rules(r['task'])}

This project is finished. All robots tested (CSV):
{table(r['log'])}

Your notebook so far:
<notebook>
{old or '(empty)'}
</notebook>

Rewrite your notebook. You will use it later on different tasks: other floors, slopes, loads, servos and starting robots. Keep what still holds, correct what this project disproved, add what it taught you. Be concrete. At most 250 words.
Reply with the new notebook only, between <notebook> and </notebook>."""


def scramble(text, seed):
    """Control: same length and style, wrong content. Gene names trade places and directions flip."""
    rng = random.Random(seed); names = COLS[:]
    while any(a == b for a, b in zip(names, COLS)): rng.shuffle(names)
    m = dict(zip(COLS, names))
    for pair in "high low|higher lower|increase decrease|increases decreases|increasing decreasing|increased decreased|large small|larger smaller|long short|longer shorter|positive negative|more less|fast slow|faster slower|improves worsens|avoid use|wide narrow|wider narrower|maximum minimum|best worst".split("|"):
        a, b = pair.split(); m[a], m[b] = b, a
    def sub(x): w = x.group(0); y = m[w.lower()]; return y.capitalize() if w[0].isupper() else y
    return re.sub(r"\b(" + "|".join(sorted(map(re.escape, m), key=len, reverse=True)) + r")\b", sub, text, flags=re.I)


class Brain:
    def __init__(self):
        import mlx.core as mx
        from mlx_lm import load, batch_generate
        from mlx_lm.sample_utils import make_sampler
        self.mx, self.gen, self.sampler = mx, batch_generate, make_sampler(0.7); self.model, self.tok = load(MODEL)

    def ask(self, prompts, seed, cap=2000):
        self.mx.random.seed(seed); ids = [self.tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, enable_thinking=False) for p in prompts]
        t = time.time(); o = self.gen(self.model, self.tok, ids, max_tokens=cap, sampler=self.sampler, return_token_ids=True)
        n = [len(x) for x in o.token_ids]; self.mx.clear_cache(); print(f"   asked {len(ids)}, prompt tokens max {max(map(len, ids))}, answer tokens mean {sum(n) / len(n):.0f}, {time.time() - t:.0f}s", flush=True); return list(zip(o.texts, n))


def play(brain, sc, runs, salt):
    start(sc, runs)
    while todo := [r for r in runs if r["done"] < GENS]:
        todo = [r for r in todo if r["done"] == min(x["done"] for x in todo)]; designs = []
        for r, (text, n) in zip(todo, brain.ask([design_prompt(r) for r in todo], salt * 1000 + todo[0]["done"])):
            try: robots, lesson, *_ = parse(text); err = None
            except Exception as x: robots, lesson, err = [], "", f"{type(x).__name__}: {x}"[:200]
            r["answers"].append({"gen": r["done"] + 1, "tokens": n, "lesson": lesson, "error": err, "text": text}); designs.append(robots)
        step(sc, todo, designs)
        print(f"{todo[0]['arm']}.. gen {todo[0]['done']} runs {len(todo)} unreadable {sum(not d for d in designs)} mean best {sum(best(r)['score'] for r in todo) / len(todo):.1f} {time.strftime('%H:%M')}", flush=True)


def agent_arms():
    brain, sc = Brain(), S.Scorer(7); notes = {s: "" for s in range(SEEDS)}
    for i, t in enumerate(S.TRAIN):                                   # learning: one notebook per seed, revised after each task
        runs = [open_run("learn", t, s, notes=notes[s]) for s in range(SEEDS)]; play(brain, sc, runs, 10 + i)
        need = [r for r in runs if "notes_after" not in r]
        for r, (text, n) in zip(need, brain.ask([notes_prompt(r, notes[r["seed"]]) for r in need], 90 + i, 900) if need else []):
            m = re.search(r"<notebook>(.*?)(</notebook>|$)", text, re.S); new = (m.group(1) if m else text).strip()[:NOTE_CHARS]
            r["notes_raw"] = text; r["notes_after"] = new or notes[r["seed"]]; save(r)
        for r in runs: notes[r["seed"]] = r["notes_after"]
        print("LEARNED", t, flush=True)
    arms = {"none": lambda s: "", "notes": lambda s: notes[s], "wrong_notes": lambda s: scramble(notes[s], s)}
    for s in range(SEEDS):                                            # a seed is complete across all arms before the next starts
        play(brain, sc, [open_run(a, t, s, notes=f(s)) for a, f in arms.items() for t in S.TEST], 20 + s); print("TESTED seed", s, flush=True)
    print("AGENT_DONE", flush=True)


if __name__ == "__main__": {"random": random_arms, "agent": agent_arms}[sys.argv[1]]()
