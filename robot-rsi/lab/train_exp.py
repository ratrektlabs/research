#!/usr/bin/env python3
"""Outer loop, experiment 4: does the model get better on unseen tasks when it is trained (LoRA) on its own best trials?
  train_exp.py data OUT                              collect the model's own trials from experiments 2 and 3
  train_exp.py fit OUT NAME POOL [--iters N]         train an adapter on OUT/POOL.jsonl
  train_exp.py practise OUT NAME                     round 2: the trained model practises on old tasks, its trials join the pool
  train_exp.py test OUT ARM [--seeds 10]             random, replay, base, or the name of an adapter; new tasks only
Every arm changes 1-4 genes of the best robot so far and tests at most 37 robots. A model answer is one change, so every trial has its own score.
replay = luck with the same memory: it applies a random winning change from the pool the final adapter was trained on.
The model only returns text; this program parses JSON from it. Finished generations are saved, so a stopped run continues."""
import argparse, copy, json, math, pathlib, random, time
import tasks2, tasks3, tasks4, edit_exp as x
m, S, e = x.m, x.S, x.e
WIN, SAMPLES, PREFIX = 0.1, 8, '{"'                 # a win raises log2(score + 10) by at least 0.1, about 7%
OLD = [t for t in S.TASKS if t not in tasks4.NEW and not t.startswith("u")]


def prompt(task, log):
    b = m.best({"log": log}); n = log.index(b) + 1
    return f"""{m.rules(task)}

Best robot so far is robot {n}, score {b['score']:g}, fell in {b['falls']} of 5 builds:
{json.dumps(b['genes'])}

All tests so far. Each robot was made by changing a few genes of the best robot at that time:
{x.history(log)}

Propose one variant of robot {n} to test next. Change 1 to {x.MAX_CHANGES} genes and keep the rest.
Answer with one JSON object that lists only the changed genes and their new values. No other text."""


def trials(r):
    """Every robot the model proposed in a run, with the state it was proposed in."""
    for y in r["log"]:
        if y["gen"] < 2: continue
        old = [z for z in r["log"] if z["gen"] < y["gen"]]; b = m.best({"log": old}); change = {k: y["genes"][k] for k in m.COLS if y["genes"][k] != b["genes"][k]}
        if 1 <= len(change) <= x.MAX_CHANGES:
            yield {"run": f"{r['arm']}/{r['task']}/{r['seed']}", "gain": round(math.log2((y["score"] + 10) / (b["score"] + 10)), 3), "before": {k: b["genes"][k] for k in change}, "change": change, "prompt": prompt(r["task"], old)}


def write(path, rows): path.write_text("".join(json.dumps(r) + "\n" for r in rows))
def read(path): return [json.loads(l) for l in path.read_text().splitlines()]


def pools(out, rows, tag):
    """won = trials that clearly helped; any = as many trials drawn without looking at the score (control)."""
    won = [r for r in rows if r["gain"] >= WIN]; write(out / f"won{tag}.jsonl", won); write(out / f"any{tag}.jsonl", random.Random(4).sample(rows, len(won)))
    print(f"pool {tag}: {len(rows)} own trials, {len(won)} wins ({len(won) / len(rows):.1%})", flush=True)


def data(out):
    rows = []
    for d, arms in (("edit", ["edit"]), ("library", ["edit_practice", "edit", "edit_lib"])):
        for a in arms:
            for f in sorted((S.LAB.parent / "runs" / d).glob(f"{a}__*.json")): r = json.loads(f.read_text()); assert r["scorer"] == S.fingerprint(); rows += trials(r)
    assert not any(t in r["run"] for r in rows for t in tasks4.NEW) and not any("random" in r["run"] for r in rows)
    write(out / "trials1.jsonl", rows); pools(out, rows, 1)


def number(v): return int(v) if float(v).is_integer() else v


def encode(tok, r):
    p = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], add_generation_prompt=True, enable_thinking=False)
    return p, tok.encode(json.dumps({k: number(v) for k, v in r["change"].items()}), add_special_tokens=False) + [tok.convert_tokens_to_ids("<|im_end|>")]


def fit(out, name, pool, iters, epochs=2, batch=4, lr=5e-5, window=96):
    """The stock trainer keeps one large state per token for this model and runs out of memory on long prompts. Here the prompt is read
    without gradients, and gradients flow through its last WINDOW tokens and the answer (truncated backpropagation). The loss itself is exact."""
    import mlx.core as mx, mlx.nn as nn, mlx.optimizers as opt
    from mlx.utils import tree_flatten, tree_map
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers
    mx.random.seed(0); model, tok = load(m.MODEL); rows = read(out / f"{pool}.jsonl"); runs = sorted({r["run"] for r in rows}); hold = set(random.Random(7).sample(runs, len(runs) // 10))
    tr, va = [encode(tok, r) for r in rows if r["run"] not in hold], [encode(tok, r) for r in rows if r["run"] in hold]; cfg = {"rank": 16, "scale": 10.0, "dropout": 0.05}; layers = 16
    d = out / "adapters" / name; d.mkdir(parents=True, exist_ok=True); model.freeze(); linear_to_lora_layers(model, layers, cfg); steps = iters or math.ceil(epochs * len(tr) / batch)
    (d / "adapter_config.json").write_text(json.dumps({"fine_tune_type": "lora", "num_layers": layers, "lora_parameters": cfg, "model": m.MODEL, "pool": pool, "examples": len(tr), "steps": steps, "batch": batch, "lr": lr, "window": window}, indent=1))

    def prefix(p):
        model.eval(); cache = model.make_cache(); model(mx.array([p[:-window]]), cache=cache); mx.eval([c.state for c in cache]); return cache
    def loss(mod, ids, n, cache):
        logits = mod(ids[:, :-1], cache=cache)[:, -n:]; return nn.losses.cross_entropy(logits.astype(mx.float32), ids[:, -n:]).mean()
    def valid(q): return sum(loss(model, mx.array([p[-window:] + c]), len(c), prefix(p)).item() for p, c in q) / len(q)

    print(name, "train", len(tr), "valid", len(va), "steps", steps, "weights", sum(v.size for _, v in tree_flatten(model.trainable_parameters())), flush=True)
    o = opt.AdamW(learning_rate=opt.join_schedules([opt.linear_schedule(0, lr, max(1, steps // 10)), opt.cosine_decay(lr, steps)], [max(1, steps // 10)])); vg = nn.value_and_grad(model, loss); rng = random.Random(0); order = []; hist = [{"step": 0, "valid": valid(va)}]; print(hist[-1], flush=True); t = time.time(); run = []
    for s in range(1, steps + 1):
        total = None
        for _ in range(batch):
            if not order: order = rng.sample(range(len(tr)), len(tr))
            p, c = tr[order.pop()]; cache = prefix(p); model.train(); l, g = vg(model, mx.array([p[-window:] + c]), len(c), cache); total = g if total is None else tree_map(mx.add, total, g); mx.eval(l, total); run.append(l.item()); mx.clear_cache()
        total, _ = opt.clip_grad_norm(tree_map(lambda v: v / batch, total), 1.0); o.update(model, total); mx.eval(model.parameters(), o.state)
        if s % max(1, steps // 12) == 0 or s == steps:
            hist.append({"step": s, "train": sum(run) / len(run), "valid": valid(va), "gb": mx.get_peak_memory() / 1e9, "seconds": round(time.time() - t)}); run = []; print(hist[-1], flush=True)
    mx.save_safetensors(str(d / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters()))); (d / "history.json").write_text(json.dumps(hist, indent=1)); print("FIT_DONE", name, flush=True)


class Tuned(m.Brain):
    def __init__(self, adapter=None):
        import mlx.core as mx
        from mlx_lm import load, batch_generate
        from mlx_lm.sample_utils import make_sampler
        self.mx, self.gen, self.sampler = mx, batch_generate, make_sampler(0.7); self.model, self.tok = load(m.MODEL, adapter_path=str(adapter) if adapter else None)

    def sample(self, ids, n):
        """Reads each prompt once, then writes n answers from it."""
        caches = []
        for q in ids:
            c = self.model.make_cache()
            for k in range(0, len(q) - 1, 1024): self.model(self.mx.array([q[k:min(k + 1024, len(q) - 1)]]), cache=c); self.mx.eval([v.state for v in c])
            caches.append(c)
        out = self.gen(self.model, self.tok, [q[-1:] for q in ids for _ in range(n)], prompt_caches=[copy.deepcopy(c) for c in caches for _ in range(n)], max_tokens=100, sampler=self.sampler).texts
        self.mx.clear_cache(); return [PREFIX + a for a in out]

    def propose(self, runs, seed):
        """8 one-line answers per run; the first 4 different, untested robots are used."""
        self.mx.random.seed(seed); pre = self.tok.encode(PREFIX, add_special_tokens=False); ids = []
        for r in runs: ids.append(self.tok.apply_chat_template([{"role": "user", "content": prompt(r["task"], r["log"])}], add_generation_prompt=True, enable_thinking=False) + pre)
        t = time.time(); texts = []; D = []
        for k in range(0, len(ids), 5): texts += self.sample(ids[k:k + 5], SAMPLES)
        for i, r in enumerate(runs):
            seen, out, bad = [y["genes"] for y in r["log"]], [], 0; base = m.best(r)["genes"]
            for a in texts[i * SAMPLES:(i + 1) * SAMPLES]:
                g = one(a, base); bad += g is None
                if g and g not in seen and len(out) < m.POP: out.append(g); seen.append(g)
            r["answers"].append({"gen": r["done"] + 1, "unusable": bad, "kept": len(out), "texts": texts[i * SAMPLES:(i + 1) * SAMPLES]}); D.append(out)
        print(f"   {len(ids)} answers, longest prompt {max(map(len, ids))}, {time.time() - t:.0f}s", flush=True); return D


def one(text, base):
    try: return x.parse_edit(json.dumps({"robots": [json.JSONDecoder().raw_decode(text)[0]]}), base)[0][0]
    except Exception: return None


def replay(pool, base, rng):
    """Half the time the winner's step, half the time the winner's end value."""
    w = rng.choice(pool); step = rng.random() < .5; return e.clean({**base, **{k: base[k] + v - w["before"][k] if step else v for k, v in w["change"].items()}})


def play(sc, runs, brain=None, salt=0, pool=None):
    m.start(sc, runs)
    while todo := [r for r in runs if r["done"] < m.GENS]:
        g = min(r["done"] for r in todo); todo = [r for r in todo if r["done"] == g]
        if brain: D = brain.propose(todo, salt * 1000 + g)
        else:
            rng = [random.Random(f"x4{r['arm']}{r['task']}{r['seed']}{g}") for r in todo]
            D = [[replay(pool, m.best(r)["genes"], q) if pool else e.mutate(m.best(r)["genes"], q) for _ in range(m.POP)] for r, q in zip(todo, rng)]
        m.step(sc, todo, D); print(f"{todo[0]['arm']} gen {g + 1} runs {len(todo)} robots {sum(map(len, D))} mean best {sum(m.best(r)['score'] for r in todo) / len(todo):.1f} {time.strftime('%H:%M')}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("do", choices=["data", "fit", "practise", "test"]); p.add_argument("out"); p.add_argument("name", nargs="?"); p.add_argument("pool", nargs="?")
    p.add_argument("--iters", type=int); p.add_argument("--seeds", type=int, default=10); p.add_argument("--workers", type=int, default=6); p.add_argument("--pilot", action="store_true"); a = p.parse_args()
    out = pathlib.Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True); adapter = out / "adapters" / a.name if a.name not in (None, "base", "random", "replay") else None
    if a.do == "data": data(out)
    if a.do == "fit": fit(out, a.name, a.pool, a.iters)
    if a.do == "practise":
        m.OUT = out / "practice"; m.OUT.mkdir(exist_ok=True); runs = [m.open_run(a.name, t, s) for t in OLD for s in range(a.seeds)]; play(S.Scorer(a.workers), runs, Tuned(adapter), 700)
        new = [q for r in runs for q in trials(r)]; write(out / "trials2.jsonl", new); print(f"round 2: {len(new)} trials, wins {sum(q['gain'] >= WIN for q in new) / len(new):.1%}"); pools(out, read(out / "trials1.jsonl") + new, 2)
    if a.do == "test":
        m.OUT = out / ("pilot" if a.pilot else "test"); m.OUT.mkdir(exist_ok=True); tasks = list(tasks3.NEW)[:2] if a.pilot else list(tasks4.NEW)      # the pilot never touches the new tasks
        if a.pilot: m.GENS = 4
        runs = [m.open_run(a.name, t, s) for s in range(a.seeds) for t in tasks]
        play(S.Scorer(a.workers), runs, None if a.name in ("random", "replay") else Tuned(adapter), 800, read(out / f"{a.pool or 'won2'}.jsonl") if a.name == "replay" else None)
    print("DONE", a.do, a.name, flush=True)
