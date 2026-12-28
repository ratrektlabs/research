#!/usr/bin/env python3
"""Runs on the MacBook. stdin: {"prompts": [...], "max_tokens": n, "think": bool, "seed": n, "batch": bool, "speed_test": bool}
Prints one "RESULT {json}" line per prompt. Batching answers many prompts at once; speed is always measured on one prompt alone."""
import json, sys, time
import mlx.core as mx

name, job = sys.argv[1], json.load(sys.stdin)
think, temp, cap = job.get("think", False), job.get("temperature", 0.7), job.get("max_tokens", 3000)
prompts = job["prompts"]
mx.random.seed(job.get("seed", 0))
try:
    from mlx_lm import load, stream_generate, batch_generate
    from mlx_lm.sample_utils import make_sampler
    model, tok = load(name)
    lib = "mlx-lm"
except ValueError:                      # architecture only in mlx-vlm (LFM3)
    lib = "mlx-vlm"


def emit(i, text, n, extra):
    print("RESULT " + json.dumps({"i": i, "text": text, "tokens": n, "lib": lib, "gb": round(mx.get_peak_memory() / 1e9, 2), **extra}), flush=True)


if lib == "mlx-lm":
    ids = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, enable_thinking=think) for p in prompts]
    speed = {}
    if job.get("speed_test"):
        for r in stream_generate(model, tok, ids[-1], max_tokens=300, sampler=make_sampler(temp)):
            pass
        speed = {"tps": round(r.generation_tps, 1), "prompt_tps": round(r.prompt_tps, 1), "solo_gb": round(r.peak_memory, 2)}
    t = time.time()
    out = batch_generate(model, tok, ids, max_tokens=cap, sampler=make_sampler(temp), return_token_ids=True)
    for i, (text, toks) in enumerate(zip(out.texts, out.token_ids)):
        emit(i, text, len(toks), {"prompt_tokens": len(ids[i]), "batch_seconds": round(time.time() - t, 1), **speed})
else:
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template
    model, processor = load(name)
    for i, p in enumerate(prompts):
        mx.random.seed(job.get("seed", 0) + i)
        t = time.time()
        o = generate(model, processor, apply_chat_template(processor, model.config, p, num_images=0, enable_thinking=think), max_tokens=cap, temperature=temp, verbose=False)
        emit(i, o.text, o.generation_tokens, {"prompt_tokens": o.prompt_tokens, "batch_seconds": round(time.time() - t, 1),
             "tps": round(o.generation_tps, 1), "prompt_tps": round(o.prompt_tps, 1), "solo_gb": round(o.peak_memory, 2)})
