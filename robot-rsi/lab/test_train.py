"""PYTHONPATH=lab:. .venv/bin/python lab/test_train.py [ADAPTER_DIR]. Checks experiment 4 on old tasks only."""
import random, sys, time, pathlib, train_exp as t
m, S = t.m, t.S; assert S.fingerprint() == "6e6c8aee8e20afb4"
R = pathlib.Path("runs/training"); T, W = t.read(R / "trials1.jsonl"), t.read(R / "won1.jsonl"); assert W and all(r["gain"] >= t.WIN for r in W) and len(t.read(R / "any1.jsonl")) == len(W)
assert not any(v["text"] in r["prompt"] for r in T for k, v in S.TASKS.items() if k in t.tasks4.NEW), "a new task leaked into training"
assert not {str(v["start"]) for k, v in S.TASKS.items() if k in t.tasks4.NEW} & {str(v["start"]) for k, v in S.TASKS.items() if k not in t.tasks4.NEW}
b = S.TASKS["t1_flat"]["start"]; assert t.one('{"freq": 2, "nope": 1}', b)["freq"] == 2 and t.one("{oops", b) is None and t.one('{"freq": 1}', b) is None
g = t.replay(W, b, random.Random(1)); assert 0 <= sum(g[k] != b[k] for k in b) <= 4
B = t.Tuned(sys.argv[1] if len(sys.argv) > 1 else None); q = random.Random(2).sample(T, 5)
p = [B.tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], add_generation_prompt=True, enable_thinking=False) + B.tok.encode(t.PREFIX, add_special_tokens=False) for r in q]
e = t.encode(B.tok, q[0]); assert B.tok.decode(e[1]).startswith(t.PREFIX) and e[1][:len(p[0]) - len(e[0])] == p[0][len(e[0]):], "training answers must start with the same tokens as the forced prefix"
s = B.sampler; B.sampler = lambda v: v.argmax(-1); one = B.sample(p, 2); full = [t.PREFIX + a for a in B.gen(B.model, B.tok, p[:2], max_tokens=100, sampler=B.sampler).texts]; print(one[0], "|", full[0]); assert one[0] == one[1]; print("cached equals uncached:", one[0] == full[0], one[2] == full[1])
B.sampler = s; z = time.time(); A = B.sample(p, 8); print(f"{len(A)} answers in {time.time() - z:.0f}s, longest prompt {max(map(len, p))}"); print("\n".join(A[:8]))
print("usable", sum(t.one(a, {k: 1.23 for k in b}) is not None for a in A), "of", len(A)); print("OK")
