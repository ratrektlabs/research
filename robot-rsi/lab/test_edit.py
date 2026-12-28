import edit_exp as x
S, m = x.S, x.m; b = S.TASKS["v1_smooth_load"]["start"]
L = [{"gen": 1, "genes": b, "score": 2.0, "forward_mm": 3, "sideways_mm": 1, "falls": 0}, {"gen": 2, "genes": {**b, "freq": 2.0}, "score": 0.0, "forward_mm": 987.6, "sideways_mm": 5, "falls": 5}]
p = x.edit_prompt({"task": "v1_smooth_load", "log": L}); print(p[-1900:])
assert "987.6" not in p and "freq 1 -> 2" in p and "robot 1," in p and "v1_smooth" not in p
r, _ = x.parse_edit('Think {x}. {"lesson":"a","robots":[{"freq":1.5},{"genes":{"hip_amp":99}},{"freq":1.0},{"bogus":1},{"freq":2}]}', b)
assert len(r) == 2 and r[0]["freq"] == 1.5 and r[1]["hip_amp"] == 45 and r[0]["thigh"] == b["thigh"]
r, _ = x.parse_edit('{"robots":[{"freq":1.5,"hip_amp":20,"knee_amp":9,"thigh":31,"shin":36}]}', b); assert sum(r[0][k] != b[k] for k in b) == 4
assert S.fingerprint() == "6e6c8aee8e20afb4" and all(t in S.TASKS for t in x.tasks2.NEW); print("OK")
