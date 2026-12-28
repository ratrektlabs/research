#!/usr/bin/env python3
"""Inner loop with a local model as the designer, same budget as evolve.py (1 + 9 x 4 robots). Seeds run side by side in one batch.
  .venv/bin/python local_evolve.py MODEL RUN_PREFIX [--seeds 3] [--think] [--max-tokens 2500]
An unreadable answer costs that generation (no robots, no retry) and is logged."""
import argparse, json, re, time
from concurrent.futures import ThreadPoolExecutor
import mlx.core as mx
from mlx_lm import load, batch_generate
from mlx_lm.sample_utils import make_sampler
import evolve as e
from bench_models import parse

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("name"); ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--think", action="store_true"); ap.add_argument("--max-tokens", type=int, default=2500); ap.add_argument("--gens", type=int, default=10)
a = ap.parse_args(); model, tok = load(a.model); mx.random.seed(0)
start = {"gen": 1, "genes": e.clean(e.START), **e.simulate(e.clean(e.START))}
runs = [{"mode": "local", "model": a.model.split("/")[-1] + (" (thinking)" if a.think else ""), "log": [dict(start)], "lessons": [], "raw": []} for _ in range(a.seeds)]
for gen in range(2, a.gens + 1):
    t = time.time()
    ids = [tok.apply_chat_template([{"role": "user", "content": e.build_prompt(r["log"], 4)}], add_generation_prompt=True, enable_thinking=a.think) for r in runs]
    out = batch_generate(model, tok, ids, max_tokens=a.max_tokens, sampler=make_sampler(0.7), return_token_ids=True)
    jobs = []
    for r, text, toks in zip(runs, out.texts, out.token_ids):
        r["raw"].append({"gen": gen, "tokens": len(toks), "text": text})
        try:
            robots, lesson, *_ = parse(text)
        except Exception as err:
            robots, lesson = [], f"[unreadable answer: {err}]"
        r["lessons"].append({"gen": gen, "lesson": lesson}); jobs += [(r, g) for g in robots]
    with ThreadPoolExecutor(6) as ex: res = list(ex.map(lambda j: e.simulate(j[1]), jobs))
    for (r, g), x in zip(jobs, res): r["log"].append({"gen": gen, "genes": g, **x})
    for i, r in enumerate(runs): (e.ROOT / "runs" / f"{a.name}{i}.json").write_text(json.dumps(r, indent=1))
    print(f"gen {gen} ({time.time() - t:.0f}s):", " | ".join(f"best {max(x['score'] for x in r['log'])} tried {[x['score'] for x in r['log'] if x['gen'] == gen]}" for r in runs), flush=True)
