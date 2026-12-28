# robot-rsi

**Can a small AI make itself smarter?** A 4B open model designs four-legged walking robots in simulation, then tries to get better at it from its own earlier work. Its weights never change. Every step is compared with random changes at the same trial budget.

- **Interactive story:** https://research.ratrektlabs.com/robot/
- **Article:** https://www.ratrektlabs.com/blog/small-ai-self-improvement/
- **Lab notebook**, with protocols, failures and dead ends: [report/log.md](report/log.md)

## Results

1.0x is the average of random search on the same task. All tests are on tasks not used in practice.

| What the AI carried over | Seeds | Result |
|---|---|---|
| 1. Its own written notes | 5 | No clear gain: 0.27x with notes, 0.39x without |
| 2. A new way of working, designed by us | 10 | Falls dropped from 80% to 34%, but it was not shown to beat random changes (0.90x against 0.81x) |
| 3. Its own best robots | 10 | **1.5 times the score of the same AI without them** (90% interval 1.1 to 2.0): 2.15x against 1.44x |

**The catch:** random changes with the same memory scored 2.50x. The memory did the work. We could not show that the AI's judgement did.

**Limits:** one model, simulation only, one step of improvement. Result 3 passed the rule we fixed beforehand, but it is borderline on a stricter test (sign-flip p = 0.074). We wrote the rule "save the best robot, test it first"; only the robots are the AI's own.

## How it works

- **Inner loop:** the model reads its past trials and proposes 4 robots per generation, for 10 generations. A robot is 14 numbers for body and gait.
- **Outer loop:** something carries over from practice tasks to new tasks: notes or saved robots.
- **Judge:** `lab/scorer.py`. Each robot is built 5 times, four of them with up to 1% error in every number. The score is distance forward minus half the sideways drift, and a fall scores 0. The model only sends numbers. It cannot touch the simulator, the scoring or the test tasks.
- **Brain:** `mlx-community/Qwen3.5-4B-4bit`, thinking off, temperature 0.7.
- **Simulator:** [phyx3d](https://www.npmjs.com/package/phyx3d) 0.2.2, built on the Rapier physics engine. `lab/sim` and `checks/sim_strict` are copies with a more realistic motor: torque falls as speed rises.

## Run it

Needs Node 20+ and Python 3.12. The model part needs a Mac with Apple silicon.

```sh
./setup.sh                                                             # simulator, plus published results into runs/
python3 lab/analyse_library.py report/data/2026-12-28-library          # result 3 from the raw data
python3 lab/analyse_edit.py report/data/2026-12-28-edit                # result 2
python3 lab/analyse_memory.py report/data/2026-12-27-memory            # result 1
```

Run experiment 3 again from scratch:

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export PYTHONPATH=lab:.
python3 lab/library_exp.py random runs/library_new
.venv/bin/python lab/library_exp.py agent runs/library_new             # took us about 5 hours on an M1 Max
```

Build the interactive page: `python3 viewer/build_data.py && node viewer/build.mjs`, then open `viewer/dashboard.html`.

## What is where

| Path | Content |
|---|---|
| `lab/` | scorer, tasks, the three experiments, their analysis and tests |
| `checks/` | is it an exploit? Motor, foot-slip and skating checks |
| `report/data/` | raw results behind every number, including the model's answers |
| `viewer/` | the interactive page |
| `evolve.py`, `local_evolve.py`, `bench_models.py` | first experiments and the comparison of small models |

`report/data/2026-12-27/ai0.json` and `exploit_check_ai0.json` come from one early reference run with Claude Sonnet. No model was trained on them. Its 1.9 m result depends on an unrealistic motor; see E3 in the notebook.

MIT licensed. The simulator copies keep their own MIT licence.
