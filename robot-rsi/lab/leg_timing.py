"""Descriptive, not pre-registered: do the final robots step with legs out of time, and which single changes brought the distance? python3 lab/leg_timing.py RUN_DIR OUT.json"""
import collections, json, pathlib, sys
R = [json.loads(f.read_text()) for f in sorted(pathlib.Path(sys.argv[1]).glob("*__x*.json"))]; out = {}
off = lambda a: min(a % 360, 360 - a % 360)                       # degrees away from moving together
GROUP = {"ph_fr": "leg timing", "ph_rl": "leg timing", "ph_rr": "leg timing"}
for arm in ("base", "random", "control", "gen1", "gen2", "replay"):
    runs = [r for r in R if r["arm"] == arm]; best = [max(r["log"], key=lambda x: x["score"]) for r in runs]; timed = [max(off(b["genes"][k]) for k in ("ph_fr", "ph_rl", "ph_rr")) >= 30 for b in best]
    pair = sum(off(b["genes"]["ph_rl"]) >= 30 and off(b["genes"]["ph_rl"] - b["genes"]["ph_rr"]) < 30 and off(b["genes"]["ph_fr"]) < 30 for b in best)
    gain, tried, won = collections.Counter(), 0, 0
    for r in runs:
        b = r["log"][0]
        for g in range(2, 11):
            G = [x for x in r["log"] if x["gen"] == g]
            for x in G:
                c = {k for k in b["genes"] if x["genes"][k] != b["genes"][k]}
                if c & set(GROUP) and max(off(b["genes"][k]) for k in GROUP) < 30: tried += 1; won += x["score"] > b["score"]
            y = max(G + [b], key=lambda x: x["score"])
            if y is not b:
                for k in {GROUP.get(k, k) for k in b["genes"] if y["genes"][k] != b["genes"][k]}: gain[k] += (y["score"] - b["score"]) / len({GROUP.get(k, k) for k in b["genes"] if y["genes"][k] != b["genes"][k]})
                b = y
    tot = sum(gain.values()); m = lambda q: round(sorted(q)[len(q) // 2], 1) if q else None
    out[arm] = dict(runs=len(runs), final_robot_legs_out_of_time=sum(timed), of_which_back_pair_together=pair, median_score_if_out_of_time=m([b["score"] for b, t in zip(best, timed) if t]), median_score_if_together=m([b["score"] for b, t in zip(best, timed) if not t]), share_of_points_by_change={k: round(v / tot, 2) for k, v in gain.most_common(5)}, first_timing_changes=tried, first_timing_changes_that_helped=won); print(arm, out[arm])
pathlib.Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
