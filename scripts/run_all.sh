#!/usr/bin/env bash
# Run every C-MAPSS experiment for several seeds, a small DP noise sweep and the
# explanation step, then write results/RESULTS.md.
#   bash scripts/run_all.sh            (SEEDS="0 1 2" by default)
#   SEEDS="0" bash scripts/run_all.sh  (quick single-seed run)
set -euo pipefail
PY=${PY:-python}
SEEDS=${SEEDS:-"0 1 2"}
for s in $SEEDS; do
  $PY -m fedkg.train_local --config configs/local.yaml --set seed=$s name=local_s$s
  $PY -m fedkg.train_centralized --config configs/centralized.yaml --set seed=$s name=centralized_s$s
  for e in fedavg fedprox fedavg_dp; do
    $PY -m fedkg.fl.run_simulation --config configs/$e.yaml --set seed=$s name=${e}_s$s
  done
done

# Privacy-utility trade-off: other noise multipliers (the default is 0.1), first seed only.
s0=${SEEDS%% *}
for z in 0.01 0.5; do
  $PY -m fedkg.fl.run_simulation --config configs/fedavg_dp.yaml \
    --set seed=$s0 privacy.noise_multiplier=$z name=fedavg_dp_z${z}_s$s0
done

$PY -m fedkg.llm.explain --config configs/explain.yaml --set explain.source_experiment=fedavg_s$s0
$PY scripts/summarize_results.py
