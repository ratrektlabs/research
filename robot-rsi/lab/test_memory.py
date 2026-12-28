import memory_exp as m, json
x = "Use a longer body_len and high freq. Increase hip_amp; knee_phase best near -90."
y = m.scramble(x, 0); print(y); assert y != x and "longer" not in y and all(m.scramble(x, s) == m.scramble(x, s) for s in range(5))
r = {"task": "u1_heavy", "notes": "NOTE", "log": [{"genes": m.S.TASKS["u1_heavy"]["start"], "score": 1.5, "forward_mm": 2, "sideways_mm": 1, "falls": 0, "max_tilt_deg": 3, "peak_torque_share": .2}]}
p = m.design_prompt(r); assert "NOTE" in p and "u1_heavy" not in p; r["notes"] = ""; q = m.design_prompt(r); assert "notebook" not in q; print(q[-900:])
t = m.notes_prompt(r, ""); assert not any(v["text"] in t for k, v in m.S.TEST.items() if k != "u1_heavy")
