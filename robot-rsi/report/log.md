# Lab notebook

All paths are relative to the project folder. "Score" = forward mm minus half the sideways drift after 6 simulated seconds; a fall scores 0.
Trial budget of one full run = 37 robots (1 start robot + 9 generations x 4). Simulator: phyx3d 0.2.2 (Rapier engine).
Raw results are frozen per day in `report/data/<date>/`; files there are never overwritten.

## 2026-12-27

### E0. First designs: Claude Sonnet as a reference (done before this notebook started; written up afterwards)
- Question: can a language model that sees all past results redesign a 14-parameter quadruped?
- Command: `python3 evolve.py ai ai0`. Model: Claude Sonnet through the `claude` CLI, exact version not recorded. One run, 37 robots.
- Result: best 1917.8. Data: `report/data/2026-12-27/ai0.json`. See E3 before quoting this number.
- Limits: one run only, no spread. Reference only: never training data.

### E1. Random mutation baseline, three seeds
- Question: how far does the same budget get with no intelligence at all?
- Command: `python3 evolve.py random rndN --seed N` for N = 0, 1, 2. Mutates 1-4 genes of the best robot so far.
- Result: best 132.2, 101.1, 13.9 (median 101.1). Data: `rnd0.json`, `rnd1.json`, `rnd2.json`.
- Note: seed 2 had been stopped at generation 7. The full rerun gave identical values for generations 1-7 (`rnd2_partial.json`), so runs are repeatable.

### E2. Held-out conditions, best robot of each run
- Question: do the winners only work on the floor they were tuned on?
- Command: `python3 evolve.py heldout NAME`. Same data files, key `heldout`.

| condition | Sonnet (1 run) | random 0 | random 1 | random 2 |
|---|---|---|---|---|
| flat | 1917.8 | 132.2 | 101.1 | 13.9 |
| slippery | 1670.5 | 126.9 | 92.1 | 10.4 |
| uphill 5 deg | 1447.5 | 92.5 | 3.8 | 0 |
| downhill 5 deg | 2092.4 | 0 (fell) | 97.8 | 36.0 |
| 100 g cargo | 1725.2 | 25.8 | 103.3 | 16.9 |

- Caveat found while reading the simulator: friction is the average of floor and foot. "Slippery 0.3" with PLA feet (0.45) is really 0.375, and the normal floor is 0.625.

### E3. Is the 1917.8 robot a simulator exploit?
- Question: 1.9 m in 6 s is about 2 body lengths per second for a hobby-servo robot. Real or a trick?
- Command: `python3 checks/exploit.py ai0 OUT.json` (a stricter copy of the simulator in `checks/sim_strict`; the scoring simulator is untouched) and `python3 checks/foot_slip.py`. Deterministic, one simulation per row. Data: `exploit_check_ai0.json`, `foot_slip.txt`.

| change | forward mm |
|---|---|
| none | 1947.7 |
| time step / 2, / 4 | 1942.3, 1929.1 |
| friction really 0.3, 0.15 | 1319.3, 1016.4 |
| run 12 s | 3996.1 |
| **motor torque falls with speed, as in a real servo** | **294.0** |
| 0.15 N m, 450 deg/s, constant torque | -324.6, fell |
| 0.15 N m, 450 deg/s, torque falls with speed | 867.8 |
| 0.11 N m, 400 deg/s, torque falls with speed | 1076.1 |

- Not a numerical glitch: finer time steps agree within 1%. It really steps: the best-gripping foot slides about 30 mm/s (median) while the body moves 325 mm/s. Simple geometry (80 mm legs, 60 deg swing, 2 Hz, two strides per cycle) also gives about 1.9 m.
- But it depends on an unrealistic motor. The simulator gives full torque at any speed. Peak joint speed was 784 deg/s against a 600 deg/s rating. With torque falling linearly to zero at rated speed, it loses 85% of its distance.
- Surprise: the weaker motors with a torque curve went further than the standard motor with one. So distance under realistic motors is erratic, and one number per setting proves little.
- Verdict: NOT cleared. It may be quoted only as a result of an idealised motor, next to the 294 mm.

### E4. Five small local models, one answer each time
- Question: which small open model can follow the format and propose useful robots?
- Setup: MacBook M1 Max, 64 GB. All models 4-bit MLX (`mlx-community`). 8 prompts per model: 4 "cold" (start robot only) and 4 "warm" (21 random-search results, best 14.8). Temperature 0.7, seed 0, thinking off, max 2,500 tokens. Two no-model baselines on the same cases.
- Command: `sh run_bench.sh`, then `python3 bench_models.py score runs/bench/plain_*.jsonl`. mlx-lm 0.32.2; LFM3 through mlx-vlm 0.8.6. Speed measured on one prompt alone.
- Data: `bench_plain/`, `bench_plain_scored.json`.

| model | readable answers | cold mean / best | warm mean / best | warm robots above 1 | tokens/s | GB |
|---|---|---|---|---|---|---|
| LFM3-1.7B | 8/8 | 0.9 / 14.6 | 4.8 / 47.7 | 6/16 | 136 | 2.5 |
| MiniCPM5-2B | 1/8 | 0 / 0 | none | none | 118 | 2.5 |
| Qwen3.5-2B | 7/8 | 0.6 / 8.8 | 10.9 / 33.8 | 9/12 | 172 | 2.7 |
| Qwen3.5-4B | 8/8 | 5.0 / 79.2 | 3.0 / 14.9 | 4/13 | 82 | 4.9 |
| gemma-4-e4b | 8/8 | 0 / 0 | 12.8 / 24.2 | 11/16 | 60 | 5.3 |
| uniform random | - | 2.7 / 43.9 | 1.1 / 11.5 | 2/16 | - | - |
| random mutation | - | 1.2 / 19.7 | 18.8 / 58.6 | 13/16 | - | - |

- No model beat random mutation on the warm mean. Samples are small, so the order of the models is weak evidence.
- Our own bug: the first scoring gave almost every model 0. They had nested each robot under `"genes"`, copying the layout of the history in the prompt, and the parser silently replaced those with the start robot. Fixed in `bench_models.py`. The prompt invites this mistake.
- Qwen3.5-2B and LFM3 re-submitted robots already in the history (12 and 6 times) and sometimes invented scores for untested robots. MiniCPM5 mostly returned an empty robot list.

- The parser fix came after the raw answers were saved, so nothing was regenerated.

### E5. Same models, thinking on
- Same 8 prompts, seed 0, max 8,000 tokens. Command: second half of `run_bench.sh`. Data: `bench_think/`, `bench_all_scored.json`, `bench_all_summary.txt`.

| model | readable | cold mean / best | warm mean / best | answers that hit the 8,000 limit |
|---|---|---|---|---|
| LFM3-1.7B | 7/8 | 3.6 / 41.3 | 1.3 / 8.1 | 5/8 |
| MiniCPM5-2B | 2/8 | 41.7 / 125.0 (3 robots) | 0 / 0 (4 robots) | 1/8 |
| Qwen3.5-2B | 0/8 | none | none | 8/8 |
| Qwen3.5-4B | 2/8 | none | 14.7 / 59.0 (8 robots) | 6/8 |
| gemma-4-e4b | 8/8 | 0 / 0 | 9.4 / 33.3 | 0/8 |

- Thinking mostly made things worse: the Qwen models thought until the token limit and never answered. Speeds from this run are not usable, because other jobs shared the GPU.
- For answers cut off mid-thought, the parser accepts a complete JSON draft found inside the thinking text. This helps LFM3.

### E6. Full inner loop with local models, unimproved agent
- Question: over 10 generations, does a small model beat random mutation?
- Setup: thinking off, temperature 0.7, 3 seeds each run as one batch (global seed 0), up to 37 robots per seed. An unreadable answer costs that generation, so some seeds tested fewer robots.
- Command: `.venv/bin/python local_evolve.py mlx-community/MODEL PREFIX`, then `python3 evolve.py heldout NAME`. Data: `gemmaE4B_*.json`, `qwen4B_*.json`, `qwen2B_*.json` (raw answers included).

| designer | best score per seed | median | robots tested | robots that fell |
|---|---|---|---|---|
| random mutation | 132.2, 101.1, 13.9 | 101.1 | 37, 37, 37 | not compared |
| Qwen3.5-4B | 39.5, 12.8, 59.3 | 39.5 | 37, 33, 33 | 42/100 |
| Qwen3.5-2B | 0, 15.7, 0 | 0 | 22, 30, 27 | 48/76 |
| gemma-4-e4b | 0, 0, 0 | 0 | 37, 37, 37 | 107/108 |

- **No local model beat random mutation.** Three seeds per arm is too few for a firm ranking.
- Surprise: Gemma looked best in E4 (warm) and was worst here. It proposed 108 robots, 107 fell, and it kept writing confident lessons about "the highest scores" although every score was 0. One-shot tests did not predict the closed loop.
- Decision: use Qwen3.5-4B as the brain. It makes some progress and has a lot of room to improve.

### E7. Do scores survive a realistic motor?
- Command: `python3 checks/strict_random.py SEED OUT` and `python3 checks/strict_winners.py OUT RUNS`. Data: `strict_random_*.json`, `strict_winners.json`. Motor torque falls linearly to zero at rated speed.
- Random search re-run from scratch gave exactly the same 37 robots and scores for all three seeds. That looked like a bug, so we counted how often the limit was hit on 14 of the robots: never. They move at 64-181 deg/s, far below the 600 deg/s rating.
- The three Qwen3.5-4B winners also keep their scores: 39.5, 12.8, 59.3.
- The Sonnet robot scores 290.2. With every gene off by up to 1%, eight copies score 274, 214, 301, 331, 0, 0, 177, 434. It is fast but fragile. The Qwen3.5-4B winners vary by a few mm in the same test.
- Consequence: score future experiments with the realistic motor and with small build errors. Needs the owner's approval first.

### Tooling
- Dashboard with 3D replays: `python3 viewer/serve.py`. Video: `node viewer/video.mjs OUT.mp4`. First version drew every robot upside down, because recorded poses are relative to the assembled position; fixed before any figure was used.

## 2026-12-27, second session

### E8. Outer loop 1: a notebook the agent writes itself (protocol written before any agent result existed)
- Approved by the project owner: the experiment, and the new scoring below.
- Question: does Qwen3.5-4B design better robots on unseen tasks when it carries a notebook written from its own earlier trials?
- New scoring (`lab/scorer.py`, fingerprint 6e6c8aee8e20afb4): motor torque falls with speed; foot friction equals the stated floor friction; score = mean over 5 builds, one as designed and four with every gene off by up to 1%. Scores are NOT comparable with E0-E7.
- Learning: 5 independent seeds. Each works through 4 training tasks (flat, smooth floor, 60 g load, 3 deg uphill), 37 robots each, and rewrites its own notebook (max 2,000 characters) after each task. Then the notebook is frozen.
- Test: 4 unseen tasks (120 g load, 5 deg downhill, very slippery floor, 4 deg uphill with weaker servos), all with other starting robots. 5 seeds, 37 robots per run. The task text tells every arm the conditions; no task results leak between arms.
- Arms: (A) no notebook; (B) own notebook; (C) the same notebook with gene names swapped around and directions flipped, same length; (R) random mutation; (W) random mutation started from the best robot of that seed's random runs on the training tasks, so "carry over a robot" can be compared with "carry over words".
- An unreadable answer costs that generation, in every agent arm.
- Primary measure, fixed now: per run, log2((best score + 10) / (mean best of R on that task + 10)), averaged over the 4 tasks, compared per seed. Logs, because one task can score ten times higher than another.
- The notebook counts as helpful only if B beats A and B beats C on this measure, each with a 90% bootstrap interval over the 5 seeds above zero. We also report wins out of 20 task-seed pairs, and R and W whatever they show.
- Known limits: one model, 5 seeds, simulation only. B has seen 148 extra robots during learning; R has not, W has.
- Commands: `python3 lab/memory_exp.py random` and `.venv/bin/python lab/memory_exp.py agent`. Data: `runs/memory/`, copied to `report/data/` when finished.
- Changed for all agent arms compared with E6: the history is a compact table instead of JSON.
- Seen while testing the scorer: the fragile Sonnet robot scores 1616 on the very slippery floor but 305 on the normal one. Skating may be a cheap trick on that task; to be checked.
- 2026-12-27: dashboard and video rebuilt in English as three short stories (evolution, small models, reality check) plus the live experiment.
- 20:41, first notebooks written, after training task `t1_flat` only (no test run exists yet). Best scores there were 11.2, 10.9, 15.7, 2.3, 11.6; nearly every robot scored 0. Yet notebooks quote "scores" such as 1110.5 (seed 0), ">600mm" (seed 1) and "> 300" (seed 4). These are not scores: 881.5 is the `forward_mm` of robot 8 (fell in 5 of 5 builds, score 0) and 1110.5 is the `peak_torque_share` of robot 11 (fell in 4 of 5, score 1.4). Fallen robots score 0 but the table still shows how far they tumbled. The table is labelled correctly and the prompt says a fall scores 0; the model mixes the two up. The notebooks also contradict each other (seed 0: 2.5-3.0 Hz is best; seed 4: below 1.5 Hz).
- Decision: no change to the prompt or table during the run, since the protocol is fixed. If the notebook does not help, "it wrote down lessons from tumbling robots" is a leading explanation, and hiding `forward_mm` for fallen robots is a candidate for a separate follow-up experiment.

### E8 results (finished 2026-12-27 23:31; 140 runs, 1,400 generations, scorer fingerprint 6e6c8aee8e20afb4)
Data: `report/data/2026-12-27-memory/` (raw), `report/data/2026-12-27-memory-analysis/` (analysis, falls, skating check). Regenerate: `python3 lab/analyse_memory.py report/data/2026-12-27-memory`.

**Verdict by the rule fixed beforehand: the notebook did not help.** Best score, median [min-max] of 5 seeds:

| arm | 120 g load | downhill | very slippery | uphill, weak servos | primary measure |
|---|---|---|---|---|---|
| no notebook | 0.9 [1-105] | 0 [0-330] | 87.7 [8-191] | 45.9 [0-128] | -1.35 |
| own notebook | 1.2 [1-634] | 0 [0-45] | 18.1 [1-120] | 0 [0-44] | -1.87 |
| scrambled notebook | 0.9 [1-67] | 0 [0-69] | 28.6 [1-147] | 0 [0-24] | -1.93 |
| random mutation | 249.0 [4-502] | 121.6 [11-556] | 59.5 [14-132] | 0 [0-15] | -0.48 |
| random mutation from a carried-over robot | 347.0 [140-556] | 517.9 [281-1663] | 281.1 [101-571] | 135.1 [106-314] | +1.89 |

Differences in the primary measure (1.0 = a factor of two), 90% bootstrap interval over 5 seeds:
- own notebook minus none: -0.52 (-1.29 to +0.37), 7 wins, 5 ties, 8 losses
- own notebook minus scrambled: +0.06 (-1.10 to +1.38), 7 wins, 5 ties, 8 losses
- own notebook minus random: -1.39 (-2.24 to -0.46), 6 wins, 3 ties, 11 losses
- own notebook minus carried-over robot: -3.77 (-4.46 to -3.05), 1 win, 19 losses
- none minus random: -0.87 (-1.13 to -0.62), 7 wins, 13 losses

What surprised us:
- The first test seed looked like a success (own notebook beat no notebook on 3 of 4 tasks, 633.5 against 105 on the load task). The next seeds reversed it. One seed would have given the wrong answer.
- Carrying over a robot beat everything. That arm uses random search experience, the notebook arm uses the agent's own, so this is not a pure "words against robots" test: the agent had few good robots to carry over.
- Likely reason the agent loses (observation, not tested): its robots fall. Fell in all 5 builds: no notebook 86%, own notebook 94%, scrambled 82%, random mutation 34% over training and test tasks (41% on the test tasks alone, the fair comparison), carried-over 16%. In 11 of 20 notebook runs no robot ever beat the starting one. Random mutation makes changes around a robot that already stands; the model writes whole new robots.
- The final notebooks disagree across seeds on basics (best frequency: 2.85-3.0 Hz, 1.4-1.5 Hz, at most 1.1 Hz) and are written with full confidence. They were learned from data in which 94% of robots fell in every build.
- Skating check (`checks/memory_skate.py`, best robot of four arms on each task): the high scorers step. The 1663 downhill robot moves at 304 mm/s while its best-gripping foot slides at 17 mm/s; with its joints held still it does not move. The best robot on the slippery floor: 98 against 5 mm/s. Weaker winners do slide (no-notebook downhill: 95 against 69 mm/s). First version of this check ignored the slope of the floor and was corrected.
- Fragility remains: the 633.5 robot scored 385, 948, 0, 1060, 774 across its five builds, and the notebook arm's best uphill robot (43.9) goes 596 mm backwards as designed; its score comes from other builds.

Limits: one model, 5 seeds, one notebook format, simulation only.
- Dashboard headline and caption updated with the E8 result.

### E9. Outer loop 2: does a better harness make the same model beat dice? (protocol written before any run on the new tasks)
- Approved by the project owner after E8.
- Question: E8 suggests the model loses because it writes whole robots and most fall. If it may only change 1-4 genes of the best robot so far, exactly what random mutation does, does its choice of genes beat dice?
- Arms: `random` (mutation), `rewrite` (the unimproved agent of E8, no notebook), `edit` (new harness: change 1-4 genes of the best robot, history written as changes, distance of robots that fell in every build hidden). `edit` bundles these changes, so it cannot say which one helped.
- Tasks: 4 new ones (`lab/tasks2.py`), never used before, because the E8 test tasks informed this design. 10 seeds instead of 5, because E8 varied a lot between seeds. 10 generations, 4 robots each, same scorer (fingerprint 6e6c8aee8e20afb4) and model.
- Primary measure as in E8. The harness counts as better only if `edit` beats `random` AND `rewrite`, each with a 90% bootstrap interval over seeds above zero. Unreadable answers cost the generation.
- Development used training tasks only. Pilot 1: every answer in its one completed round was unusable, because the format example contained the literal word "gene" and the model copied it. Our mistake, fixed; kept in `runs/edit_pilot_v1_bad_format/`. Pilot 2: 2 seeds, `runs/edit_pilot/`.
- Commands: `python3 lab/edit_exp.py random runs/edit` and `.venv/bin/python lab/edit_exp.py agent runs/edit` (PYTHONPATH=lab:.). Analysis: `python3 lab/analyse_edit.py runs/edit`.
- 23:50: pilot 2 stopped after 6-7 of 10 generations; all answers readable from generation 3 on. Its scores are on training tasks and are not evidence. Main run started.
- 2026-12-28: dashboard rebuilt as a story: how it works (two-loop diagram), a workshop that replays each designer's recorded robots per generation with the numbers it changed, small models against luck, the notes test, what the notebooks claimed, and three findings. The step-speed chart quotes the five final notebooks. `node viewer/check_page.mjs` clicks every control and checks every tooltip.

### E9 results (finished 2026-12-28 02:43; 120 runs, scorer fingerprint 6e6c8aee8e20afb4)
Data: `report/data/2026-12-28-edit/` (raw), `report/data/2026-12-28-edit-analysis/` (analysis, behaviour, skating check). Regenerate: `python3 lab/analyse_edit.py report/data/2026-12-28-edit`, `python3 lab/describe_edit.py report/data/2026-12-28-edit`.

**Verdict by the rule fixed beforehand: not passed.** The new harness scored highest on the primary measure, but both intervals include zero. Best score, median [min-max] of 10 seeds:

| arm | smooth floor, 90 g | slick downhill | uphill, 40 g | weak servos, 80 g | primary measure |
|---|---|---|---|---|---|
| random mutation | 105.7 [18-300] | 74.6 [19-364] | 19.7 [0-42] | 79.5 [14-254] | -0.31 |
| rewrite (unimproved agent) | 102.5 [0-450] | 105.3 [0-620] | 6.2 [0-56] | 37.3 [0-219] | -0.55 |
| edit (new harness) | 37.8 [21-222] | 109.0 [5-390] | 24.8 [6-210] | 59.5 [21-400] | -0.15 |

Differences in the primary measure (1.0 = a factor of two), 90% bootstrap interval over 10 seeds:
- edit minus random: +0.15 (-0.31 to +0.57), 22 wins, 18 losses
- edit minus rewrite: +0.39 (-0.12 to +0.95), 27 wins, 13 losses
- rewrite minus random: -0.24 (-0.47 to -0.03), 17 wins, 1 tie, 22 losses

How the arms behaved (descriptive, not pre-registered):

| | random | rewrite | edit |
|---|---|---|---|
| numbers changed per new robot, mean | 2.3 | 12.3 | 2.2 |
| new robots that fell in all 5 builds | 33% | 80% | 34% |
| new robots that beat the best so far | 21.0% | 5.5% | 24.0% |
| runs that never beat the starting robot, of 40 | 1 | 8 | 0 |

What we take from it:
- The harness changed the model's behaviour a lot (falls 80% to 34%), but that only brought it level with random mutation. The model's choice of which number to change is not shown to be better than dice.
- 26 of the 360 answers of `edit` were unreadable, 25 of them because the model wrote its thoughts into the answer until it hit the 2,000-token limit. So `edit` tested 1,326 new robots against 1,440 for random. The protocol says unreadable answers cost the generation, so the verdict stands; this may hide a small gain.
- One seed (seed 1) pulls the comparison down by 1.8. Resolving a true gain of 0.15 with this spread would need roughly 90 seeds, so simply adding seeds is not a good next step.
- By medians, `edit` is worst on the smooth floor and best on two of four tasks.
- Skating check (best robot per arm and task): all four `edit` winners step (best-gripping foot slides at 1-7 mm/s, body moves at 35-68 mm/s). Two `rewrite` winners slide: 167 against 147 mm/s on the smooth floor, 104 against 165 mm/s downhill. With joints held still, no winner travels more than 8.3 mm.
- Very high `peak_torque_share` values (up to 2,111) checked: this is torque asked for by the controller, not delivered. The simulator clamps delivered torque to the servo limit and lowers it with speed, so it is not an exploit. The extremes come from robots that tumble.

Limits: one model, 10 seeds, simulation only, and `edit` bundles three changes. We designed this harness by hand; the agent did not improve itself here.

Idea for the next experiment (not approved yet): in E8, starting from a carried-over robot was worth far more than notes (+1.89 against -0.48 for random). Let the agent keep its own best robots as a skill library, and compare with random mutation that keeps its own robots too.

### E10. Outer loop 3: does the agent get better by keeping its own best robots? (protocol written before any run on the new tasks)
- Approved by the project owner after E9. This is the last experiment of this round; whatever it shows is the conclusion we publish.
- Question: words did not carry experience to new tasks (E8). Do the agent's own robots?
- Practice: the 4 training tasks in a row, 10 independent seeds. After each task the best robot not yet saved goes into the library. The next task starts by testing the library, so experience can compound. The model fills the library with its own trials only.
- Test: 4 new tasks (`lab/tasks3.py`), never used before. At most 37 robots per run in every arm. Testing the 4 library robots uses one generation of that budget; 8 generations of changes remain, against 9 without a library.
- Arms: `random` and `edit` (E9 harness), no library; `random_lib` and `edit_lib`, each with the library from its own practice; `random_ailib`, dice starting from the model's library, to separate "who saves better robots" from "who builds on them better".
- Two primary comparisons, same measure as E8 and E9, 90% bootstrap interval over 10 seeds, read separately:
  - A, self-improvement: `edit_lib` minus `edit` above zero means the agent got better on unseen tasks through its own earlier work.
  - B, beats luck: `edit_lib` minus `random_lib` above zero means the model adds something over dice with the same chance to practise.
- If A holds and B does not, we say: keeping good robots helps, and the AI is not needed for that.
- Fix after E9: an answer without usable robots is continued once from the words "Final answer:" (at most 500 more tokens), so talking too long no longer costs a generation. Applies to both agent arms and is counted.
- Known limits: the library arms have seen up to 148 extra robots in practice. The rule "save the best robot, test it first" was written by us; only the content is the agent's. One model, simulation only.
- Same scorer (fingerprint 6e6c8aee8e20afb4) and model (Qwen3.5-4B, 4-bit, thinking off, temperature 0.7).
- Commands (PYTHONPATH=lab:.): `.venv/bin/python lab/library_exp.py random runs/library`, `.venv/bin/python lab/library_exp.py agent runs/library`. Analysis: `python3 lab/analyse_library.py runs/library`. Pilot on practice tasks and two E9 tasks only: `runs/library_pilot/`.
- 03:12: pilot (2 seeds, 4 generations, practice and E9 tasks only) ran without errors; forced continuation tested. Protocol unchanged. Main run started. Pilot scores are not evidence.

### E10 results (finished 2026-12-28 08:17; 200 test runs and 80 practice runs, scorer fingerprint 6e6c8aee8e20afb4)
Data: `report/data/2026-12-28-library/` (raw), `report/data/2026-12-28-library-analysis/` (analysis, robustness, skating check). Regenerate: `python3 lab/analyse_library.py report/data/2026-12-28-library`, `python3 lab/check_library.py report/data/2026-12-28-library`.

**Verdict by the rules fixed beforehand: A passed, B did not.** The agent got better on unseen tasks by keeping its own best robots. Dice with the same chance to practise did at least as well.

| arm | 100 g load | uphill | downhill, weak servos | very smooth, 30 g | primary measure | typical score |
|---|---|---|---|---|---|---|
| random | 38.9 [21-98] | 19.6 [9-87] | 150.9 [38-255] | 79.1 [10-194] | -0.22 | 0.86x |
| edit (AI) | 181.6 [13-420] | 37.0 [11-270] | 156.5 [33-357] | 193.4 [5-792] | +0.52 | 1.44x |
| random_lib | 231.7 [81-352] | 181.8 [28-321] | 280.6 [111-394] | 182.1 [74-348] | +1.32 | 2.50x |
| random_ailib | 220.6 [40-512] | 141.8 [35-427] | 282.1 [47-502] | 206.8 [39-416] | +1.19 | 2.28x |
| edit_lib (AI, own robots) | 238.5 [51-524] | 155.2 [15-428] | 239.2 [38-486] | 221.2 [39-434] | +1.11 | 2.15x |

Best score, median [min-max] of 10 seeds. Differences, 90% bootstrap interval:
- **A. edit_lib minus edit: +0.59 (+0.12 to +0.99), about 1.5 times the score; 27 wins, 13 losses; 8 of 10 seeds up. Passed.**
- **B. edit_lib minus random_lib: -0.22 (-0.89 to +0.38), 23 wins, 17 losses. Not passed.**
- Secondary: random_lib minus random +1.55 (+1.20 to +1.88); edit minus random +0.74 (+0.36 to +1.10); random_ailib minus random_lib -0.14 (-0.73 to +0.40); edit_lib minus random_ailib -0.08 (-0.19 to +0.02).

What it means:
- One step of self-improvement, measured on unseen tasks, with unchanged weights. Experience carried over as robots, not as advice.
- The gain is mostly a head start. After testing the library (5 robots in) the AI stands at 1.74x against 0.33x without one; at the end 2.15x against 1.44x.
- No sign that the AI saves better robots than dice, or builds on them better.
- A is not overwhelming: a t interval gives +0.07 to +1.10 and an exact sign-flip test p = 0.074 (two-sided). Its sign holds without any single task (+0.32 to +0.69).
- Surprise: without a library, the AI beat dice here (+0.74), which E9 did not show (+0.15, interval across zero). The harness is the same except that unusable answers are now continued, and the tasks differ. This was a secondary comparison, so we call it promising, not proven.
- Two bad library seeds (0 and 5) pull B down. In those the AI had saved weaker robots.
- Continued answers: 35 (edit) and 70 (edit_lib) of 360 and 320; only 2 and 6 generations stayed without robots. The library arm tested 1,393 new robots, the others 1,423-1,440.
- Skating check (best robot per task for edit, random_lib, edit_lib): all step. Best-gripping foot slides at 1-4 mm/s, on the very smooth floor at 4-38 mm/s, while bodies move at 45-131 mm/s. With joints held still none travels more than 10.5 mm.
- Library arms had up to 148 extra robots of practice. We did not test spending those robots directly on the new task. The rule "save the best robot, test it first" is ours.

### E11. Outer loop 4: does training on its own best trials make the model better? (protocol written before any run on the new tasks)
- Approved by the project owner after E10.
- Question: E8 to E10 left the weights alone, and luck kept up. If the model is trained on the changes of its own that worked, does it choose better on tasks it has never seen, and does it then beat luck that has the same memory?
- Harness: as `edit` in E9 and E10 (change 1-4 genes of the best robot), but one answer is one change, without written reasoning. So every trial has its own score to learn from. 8 answers are sampled per generation at temperature 0.7; the first 4 different, untested robots are used. At most 37 robots per run in every arm. The answer is forced to start with `{"` in every model arm.
- Training data: only robots proposed by the local model itself, from E9 (`edit`) and E10 (`edit_practice`, `edit`, `edit_lib`): 5,278 trials. No Claude output, no random-search output. A win raises log2(score + 10) by at least 0.1: 527 trials (10.0%).
- Round 1: LoRA on the wins -> `gen1`. Round 2: `gen1` practises on the 12 old tasks (4 seeds each), its own new trials join the pool, and a fresh LoRA is trained on all wins -> `gen2`.
- Test: 4 new tasks (`lab/tasks4.py`), never used before, 10 seeds, no saved robots in any arm. The E8 to E10 tasks t, v and w count as practice now.
- Arms: `random` (dice); `replay` (luck with the same memory: applies a random winning change from the pool `gen2` was trained on); `base` (untrained model, same harness); `control` (same training, same number of examples, but trials drawn without looking at the score); `gen1`; `gen2`.
- Two primary comparisons, measure and 90% bootstrap interval as in E10, read separately:
  - A, self-improvement: `gen2` minus `base` above zero.
  - B, beats luck: `gen2` minus `replay` above zero.
- Secondary, reported whatever they show: gen2 against random, gen1 and control; gen1 against base; base against random; replay against random; share of robots that beat the best so far.
- LoRA settings, fixed now: rank 16, scale 10, dropout 0.05, last 16 layers, AdamW, peak learning rate 5e-5 with warm-up and cosine decay, batch 4, 2 epochs. 10% of the runs are held out to watch the loss; the last step is used, no picking of checkpoints.
- The stock mlx-lm trainer ran out of memory: this architecture keeps a large state per token while training. `fit` in `lab/train_exp.py` reads the prompt without gradients and sends gradients through its last 96 tokens and the answer only (truncated backpropagation).
- Known limits: each adapter is trained once, so the interval covers test seeds, not training luck. The harness, the win rule and the training recipe are ours. One model, simulation only.
- Same scorer (fingerprint 6e6c8aee8e20afb4). Commands: `sh lab/run_train.sh` (PYTHONPATH=lab:.). Analysis: `python3 lab/analyse_train.py runs/training/test`.
- 2026-12-28: data of E8 to E10 published at https://huggingface.co/datasets/ratrektlabs/robot-rsi-trials (19,542 robots, 540 runs, 2,450 model answers). The early Claude reference run is not in it.

#### E11 results (2026-12-28, finished about 21:06)
- Raw data `report/data/2026-12-28-training/`, analysis `report/data/2026-12-28-training-analysis/analysis.txt` (same output from the frozen copy). Adapter weights are not in the data folder; hashes are in `adapters/SHA256SUMS`.
- Training: gen1 on 527 wins; practice gave 1,698 trials, 16.5% wins; gen2 on 808 wins of 6,976 trials. Held-out loss of gen2: 1.115 to 0.540.
- Typical score (random mean = 1.00x): base 0.30x, random 0.78x, control 1.00x, gen1 1.83x, replay 2.46x, gen2 2.56x.
- A, self-improvement: PASSED. gen2 minus base +3.11 (+2.54 to +3.60, x8.65), 10 of 10 seeds up, sign-flip p 0.002.
- B, beats luck with the same memory: NOT PASSED. gen2 minus replay +0.06 (-0.35 to +0.47, x1.04), 4 of 10 seeds up, p 0.84.
- Secondary: gen2 minus random +1.72 (+1.40 to +2.03); minus control +1.35 (+0.88 to +1.81); minus gen1 +0.49 (-0.03 to +1.00, not clear); gen1 minus base +2.62 (+2.15 to +3.10); base minus random -1.40 (-1.77 to -1.00); replay minus random +1.66 (+1.25 to +2.08).
- Share of robots that beat the best so far: base 9.7%, random 16.2%, control 21.6%, replay 23.8%, gen1 31.2%, gen2 32.9%. Falls in all 5 builds: base 51%, replay 22%, gen2 11%.
- Surprise 1: the untrained model is far worse than luck in the short-answer harness. It changes 4 genes in most answers (2,185 of 2,880) and 18% of its answers are unusable (gen2: 1.1%, mostly 1 or 2 genes). So part of the 8.65x is learning small, valid steps, not robot knowledge. The control points the same way: training on trials picked blind to the score already reaches 1.00x.
- Surprise 2: gen2 beats its best more often per robot than replay (32.9% against 23.8%), yet ends level. Not explained; smaller gains per hit is one guess, not tested.
- Skating check on the best robot of every task and arm (`skate_check_*.json`): the best-gripping foot slides 1 to 4 mm/s, never airborne, limp versions move about 8 mm or less. No exploit found.
- Model https://huggingface.co/ratrektlabs/robot-rsi-qwen3.5-4b-lora and data (experiment 4 added) published with the owner's OK.
- Exploratory, not planned: gen2 is ahead of replay early on: x1.65 after generation 3, x1.69 after 4, x1.58 after 5 (1.08 to 2.25, 8 of 10 seeds), then the gap closes to x1.04 at 10. A hint only; nine generations were looked at. Script: `lab/early_lead.py`.
- Correction: the main ratio is x8.648, so it rounds to 8.6, not 8.7.
- Descriptive, not planned: leg timing (`ph_fr`, `ph_rl`, `ph_rr`) brought 80% of the points gen2 gained, against 18% for base, 30% random, 63% control, 71% gen1, 64% replay. In 29 of 40 gen2 runs the best robot has legs out of time by 30 degrees or more (base 9 of 40). The start robots swing all legs together. When a robot changed several things at once, the gain is split equally. Script: `lab/leg_timing.py`.
