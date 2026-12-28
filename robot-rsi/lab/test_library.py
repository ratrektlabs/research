import library_exp as l
S, m = l.S, l.m; b = S.TASKS["w1_heavy_flat"]["start"]; g = {**b, "freq": 2.0, "thigh": 50}
L = [{"gen": 1, "genes": b, "score": 2.0, "forward_mm": 3, "sideways_mm": 1, "falls": 0}, {"gen": 2, "genes": g, "score": 90.0, "forward_mm": 95, "sideways_mm": 5, "falls": 0}, {"gen": 3, "genes": {**g, "shin": 30}, "score": 0.0, "forward_mm": 987.6, "sideways_mm": 5, "falls": 5}]
r = {"arm": "edit_lib", "task": "w1_heavy_flat", "seed": 0, "log": L, "done": 3, "library": [{"task": "t4_uphill", "score": 50, "genes": g}]}
p = l.prompt(r); print(p[-2200:])
assert "2. your saved robot from an earlier task (Uphill slope of 3 degrees" in p and "3. shin 25 -> 30: fell" in p and "987.6" not in p and "robot 2, score 90" in p
assert "saved" not in l.prompt({**r, "library": []})
assert l.usable("no json", b)[2] and l.usable(l.FORCE + 'x", "robots": [{"freq": 2}]}', b)[0][0]["freq"] == 2
assert S.fingerprint() == "6e6c8aee8e20afb4"
# a crude fake brain checks the budget and the library without the model
import pathlib, tempfile, types; m.OUT = pathlib.Path(tempfile.mkdtemp()); m.GENS = 3; sc = S.Scorer(5); T = list(S.TRAIN)[:2]
lib = l.practise("random_practice", sc, [0, 1], T); assert all([y["task"] for y in v] == T and v[0]["genes"] != v[1]["genes"] for v in lib.values())
q = m.open_run("random_lib", "v1_smooth_load", 0, library=lib[0]); l.play(sc, [q]); assert [y["genes"] for y in q["log"][1:3]] == [y["genes"] for y in lib[0]] and len(q["log"]) == 7
assert m.open_run("random_lib", "v1_smooth_load", 0)["done"] == 3; print("OK")
