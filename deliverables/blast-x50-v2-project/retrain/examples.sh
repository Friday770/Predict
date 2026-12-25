#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
python -m retrain.forecast examples/inputs.csv --model compare -o retrain/examples/comparison.csv
python -m retrain.forecast examples/inputs.csv --model all -o retrain/examples/outputs.csv
python -m retrain.forecast examples/heldout_inputs.csv --stage replay --model all -o retrain/examples/replay.csv
for key in A B C; do
    python -m retrain.forecast "retrain/examples/batch_${key}.csv" --stage "$key" --model all -o "retrain/examples/output_${key}.csv"
done
python - <<'PY'
from retrain.base import read, FIELDS, csv, HERE
raw,d=read()
csv(raw[raw.group.isin(d.group[d.split=='test'])][['sample_id',*FIELDS,'x50_m']],HERE/'examples'/'replay_events_21.csv')
csv(raw[raw.group.isin(d.group[d.split!='test'])][['sample_id',*FIELDS,'x50_m']],HERE/'examples'/'replay_train_89.csv')
PY
