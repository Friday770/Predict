#!/usr/bin/env bash
# From a project checkout: bash retrain/run.sh all
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source env.sh
mkdir -p retrain/logs

run_step() {
    local name="$1"
    shift
    printf '\n[%s] %s\n' "$(date -u +'%H:%M:%S UTC')" "$name"
    "$@" 2>&1 | tee "retrain/logs/${name}.log"
}

workers_step() {
    local module="$1" count="$2" label="$1"
    shift 2
    if ((count > ceiling)); then count="$ceiling"; fi
    if [[ "$module" == consensus_search ]]; then label=consensus_prepare; fi
    run_step "$label" python -m "retrain.$module" --workers "$count" "$@"
}

pick_gpu() {
    # Explicit BLAST_GPU takes priority. Respect scheduler visibility if set.
    if [[ -n ${BLAST_GPU:-} || ! -v CUDA_VISIBLE_DEVICES ]]; then
        python src/select_gpu.py "$@"
    elif [[ -n ${CUDA_VISIBLE_DEVICES:-} && ${CUDA_VISIBLE_DEVICES} != -1 ]]; then
        local cards
        IFS=',' read -ra cards <<< "$CUDA_VISIBLE_DEVICES"
        printf '%s\n' "${cards[$#]:-}"
    else
        printf '\n'
    fi
}

first_search() {
    local first second="" rc=0 pid_one pid_two
    first=$(pick_gpu)
    if [[ -n "$first" && -z ${BLAST_GPU:-} ]]; then
        second=$(pick_gpu "$first")
    fi
    if [[ -n "$second" && "$first" != "$second" ]]; then
        run_step pso_0 env CUDA_VISIBLE_DEVICES="$first" python -m retrain.pso --phase run --shard 0 --count 2 &
        pid_one=$!
        run_step pso_1 env CUDA_VISIBLE_DEVICES="$second" python -m retrain.pso --phase run --shard 1 --count 2 &
        pid_two=$!
        wait "$pid_one" || rc=$?
        wait "$pid_two" || rc=$?
        if ((rc)); then return "$rc"; fi
        run_step pso_summary python -m retrain.pso --phase summarize --count 2
    else
        run_step pso_single env CUDA_VISIBLE_DEVICES="$first" python -m retrain.pso
    fi
}

gpu_step() {
    local module="$1" card
    shift
    card=$(pick_gpu)
    run_step "$module" env CUDA_VISIBLE_DEVICES="$card" python -m "retrain.$module" "$@"
}

fit_models() {
    local ceiling
    ceiling=${MAX_WORKERS:-$(python -c 'import os;print(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)')}
    [[ "$ceiling" =~ ^[1-9][0-9]*$ ]] || { echo 'MAX_WORKERS 需要为正整数。' >&2; return 2; }
    run_step prepare python -m retrain.prepare
    workers_step fixed 24
    workers_step crossfit 26
    first_search
    workers_step resample 20
    workers_step strata_eval 24
    run_step power_eval python -m retrain.power_eval
    run_step joint_eval python -m retrain.joint_eval
    workers_step factors 26
    gpu_step factor_swarm
    run_step analysis python -m retrain.analysis
    workers_step recheck 20
    run_step batch_data python -m retrain.batch_data
    workers_step batch_fit 24
    gpu_step batch_swarm
    workers_step tpe 40
    run_step tpe_report python -m retrain.tpe_report
    workers_step ablation 36
    workers_step consensus_eval 28
    workers_step consensus_search 32 --phase prepare
    gpu_step consensus_search --phase search
    workers_step contrast 16
    workers_step robust_eval 24
    run_step consolidate python -m retrain.consolidate
    run_step export python -m retrain.export
    run_step examples bash retrain/examples.sh
}

make_report() {
    run_step figures python -m retrain.figures
    run_step workbook python -m retrain.workbook
}

case "${1:-all}" in
    fit) fit_models ;;
    report) make_report ;;
    verify) python -m retrain.verify ;;
    sanity) python -m retrain.sanity ;;
    pack) python -m retrain.package ;;
    fresh)
        [[ $# == 2 && -n "$2" ]] || { echo '请提供未创建的项目目录。' >&2; exit 2; }
        python -m retrain.package --fresh "$2"
        (cd -- "$2"; unset PYTHONPATH; bash retrain/run.sh all)
        ;;
    all) fit_models; make_report; run_step verify python -m retrain.verify ;;
    *) echo '用法 bash retrain/run.sh [fit|report|verify|sanity|pack|all|fresh 新目录]' >&2; exit 2 ;;
esac
