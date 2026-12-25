#!/usr/bin/env bash
# Rerun from the local project using the previously frozen V3/V4 data and checkpoints.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source env.sh
workers="${WORKERS:-12}"
stage="${1:-verify}"
base="comparison_v4"
mkdir -p "$base/results/scores" "$base/logs"
case "$stage" in
    verify)
        python "$base/recheck_scores.py"
        exit 0
        ;;
    all|report) ;;
    *) printf '%s\n' "Usage: bash comparison_v4/run.sh [verify|report|all]" >&2; exit 2 ;;
esac
sha256sum --check "$base/results/design.sha256"
if [[ $stage == all ]]; then
    python -m comparison_v4.point --methods bp &
    neural_pid=$!
    python -m comparison_v4.point --methods rf svr cat lgb seven nobd free --workers "$workers"
    wait "$neural_pid"
    python -m comparison_v4.ablate_point --workers "$workers"
    python -m comparison_v4.interval --mode direct --workers "$workers"
    python -m comparison_v4.interval --mode ablate --workers "$workers"
    python -m comparison_v4.residual --workers "$workers"
    python -m comparison_v4.score_point --mode priority
    python -m comparison_v4.score_interval --mode priority
    python -m comparison_v4.support --priority
    python -m comparison_v4.score_point --mode all
    python -m comparison_v4.score_interval --mode all
    python -m comparison_v4.grid --workers "$workers"
    python -m comparison_v4.optimizer --workers "$workers"
    python -m comparison_v4.score_optimizer
    python -m comparison_v4.audit --workers "$workers"
    python -m comparison_v4.paired --mode all
    python -m comparison_v4.support
    python -m comparison_v4.diagnostics
fi
cp -- poa_typical/results/observations.csv "$base/results/scores/observations.csv"
python -m comparison_v4.short
python -m comparison_v4.figures
python -m comparison_v4.document
python -m comparison_v4.paper_tables
python -m comparison_v4.workbook
python -m comparison_v4.verify_delivery --render --package
