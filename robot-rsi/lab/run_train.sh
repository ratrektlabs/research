#!/bin/sh
# Experiment 4 from start to finish. Safe to start again: finished adapters and generations are kept.
cd "$(dirname "$0")/.." && export PYTHONPATH=lab:.
O=runs/training; L=runs/logs; PY=.venv/bin/python; X=lab/train_exp.py
fit() { [ -f $O/adapters/$1/adapters.safetensors ] || $PY $X fit $O $1 $2 > $L/train_fit_$1.log 2>&1 || exit 1; }
python3 $X test $O random --workers 5 > $L/train_test_random.log 2>&1 &
fit gen1 won1
[ -f $O/won2.jsonl ] || $PY $X practise $O gen1 --seeds 4 --workers 6 > $L/train_practise.log 2>&1 || exit 1
python3 $X test $O replay --workers 5 > $L/train_test_replay.log 2>&1 &
fit gen2 won2
fit control any2
for a in base gen2 control gen1; do $PY $X test $O $a --workers 7 > $L/train_test_$a.log 2>&1 || exit 1; done
wait
echo TRAIN_EXPERIMENT_DONE
