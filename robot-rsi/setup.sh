#!/bin/sh
# Installs the simulator and puts the published raw results where the scripts expect them (runs/).
set -e
cd "$(dirname "$0")"
npm ci
(cd viewer && npm ci)
mkdir -p runs/memory runs/edit runs/library runs/training
D=report/data
cp $D/2026-12-27/ai0.json $D/2026-12-27/rnd*.json $D/2026-12-27/qwen*.json $D/2026-12-27/gemma*.json runs/
sed "s/acak total/fully random/; s/mutasi acak/random mutation/" $D/2026-12-27/bench_all_scored.json > runs/bench_scored.json
cp $D/2026-12-27-memory/*.json runs/memory/
cp $D/2026-12-28-edit/*.json runs/edit/
cp $D/2026-12-28-library/*.json runs/library/
cp -R $D/2026-12-28-training/test $D/2026-12-28-training/practice $D/2026-12-28-training/*.jsonl runs/training/
echo "ready"
