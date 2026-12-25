#!/usr/bin/env bash
# Offline, foreground pipeline. Each completed experiment has its own files.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./env.sh
workers="${BLAST_WORKERS:-12}"
if ! [[ "$workers" =~ ^[1-9][0-9]*$ ]]; then
    printf 'BLAST_WORKERS 必须是正整数。\n' >&2
    exit 2
fi
mkdir -p logs results models
mode="${1:-help}"
case "$mode" in
    quick|research|compare|grid|iterate|explore|refine|report|verify|all|calibrate|validate) ;;
    *) printf '%s\n' '用法  bash run.sh quick|research|compare|grid|iterate|explore|refine|report|verify|all' \
         '增量校准  bash run.sh calibrate 新实测.csv 新模型目录' \
         '新批次检验  bash run.sh validate 待测.csv 新结果目录 [--model-dir 现场模型目录]' \
         '环境变量  BLAST_GPU=cpu 或显卡编号，BLAST_WORKERS=12。默认优先选空闲的 5 号。'
       if [[ "$mode" != help ]]; then exit 2; fi
       exit 0 ;;
esac
shift
logdir=$(mktemp -d "logs/${mode}_$(date +%Y%m%d_%H%M%S)_XXXXXX")
printf '本次日志 %s\n' "$logdir"
run_step() {
    local name="$1"
    shift
    printf '\n[%s] %s\n' "$(date +%T)" "$name"
    python "$@" 2>&1 | tee "$logdir/$name.log"
}
select_device() {
    CUDA_VISIBLE_DEVICES=$(python src/select_gpu.py 2> >(tee -a "$logdir/device.log" >&2))
    export CUDA_VISIBLE_DEVICES
    printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-CPU}" | tee -a "$logdir/device.log"
}
need_cuda() {
    select_device
    if [[ -z "$CUDA_VISIBLE_DEVICES" ]]; then
        printf '这一组开发对照需要可用的 CUDA 显卡。正式模型可用 BLAST_GPU=cpu bash run.sh quick 训练。\n' >&2
        return 1
    fi
}
refresh_examples() {
    run_step demo predict.py examples/inputs.csv --model all -o examples/outputs.csv
    run_step replay predict.py examples/heldout_inputs.csv --stage heldout --model all -o examples/heldout_outputs.csv
}
fit_main() {
    run_step audit src/prepare.py
    sha256sum -c data/locked.sha256
    select_device
    run_step fit src/fit.py
    run_step material_fit src/material_fit.py
    run_step evaluation src/evaluate.py
    run_step pso_check src/check_search.py
    run_step scores src/summarize.py
}
benchmarks() {
    need_cuda
    run_step compare_cpu src/research.py --suite nested --workers "$workers" &
    local job=$!
    local status=0
    run_step compare_pso src/gpu_search.py --suite nested --kind pso || status=$?
    run_step compare_net src/gpu_search.py --suite nested --kind net || status=$?
    wait "$job" || status=$?
    if ((status)); then return "$status"; fi
    run_step transfer_baselines src/research.py --suite transfer --families base --workers "$workers"
}
development() {
    need_cuda
    (
        run_step baseline src/bench.py
        run_step tpe src/tuning.py --trials 120 --workers "$workers" --fold-repeats 2
        run_step gp src/kernels.py
        run_step prefix_dev src/generalization.py
        run_step pilot_cpu src/research.py --suite pilot --workers "$workers"
        run_step trends src/trends.py
    ) &
    local job=$!
    local status=0
    (
        for act in silu relu tanh; do
            run_step "mlp_$act" src/mlp.py --activation "$act" --batch 48 --seeds 4
        done
        run_step pso src/pso.py
        for kind in pso net; do
            run_step "pilot_$kind" src/gpu_search.py --suite pilot --kind "$kind"
        done
        for script in local mixed regularized_net swarm dimensions sensitivity confirmation prior_search; do
            run_step "$script" "src/$script.py"
        done
        if [[ "${BLAST_TABICL:-0}" == 1 ]]; then
            run_step tabicl src/screen_tabicl.py
        fi
    ) &
    local gpu_job=$!
    wait "$gpu_job" || status=$?
    wait "$job" || status=$?
    if ((status)); then return "$status"; fi
}
paper_grid() {
    run_step paper_grid src/paper_grid.py --workers "$workers"
    run_step optimizers src/optimizers.py --workers "$workers"
    run_step grid_summary src/grid_summary.py --workers "$workers"
}
iterate() {
    run_step folds src/ensemble.py --step prepare --workers "$workers"
    select_device
    run_step ensemble src/ensemble.py --step optimize
    run_step evolution src/evolution.py
}
exploration() {
    iterate
    run_step shape src/check_shape.py
    run_step context src/context_search.py
    run_step transfer src/transfer_search.py
    select_device
    run_step calibration src/calibration.py
    run_step learning_curve src/learning_curve.py
    run_step input_stability src/input_stability.py
    run_step large_blocks src/large_blocks.py --workers "$workers"
}
refine() {
    # Train CPU forests while a separate device (or CPU) handles GP search.
    select_device
    local card2="" status=0
    if [[ -n "$CUDA_VISIBLE_DEVICES" && -z "${BLAST_GPU:-}" ]]; then
        card2=$(python src/select_gpu.py "$CUDA_VISIBLE_DEVICES" 2> >(tee -a "$logdir/device.log" >&2))
    fi
    run_step forests src/forest_oob.py --workers "$workers" &
    local forests_job=$!
    if [[ -n "$card2" ]]; then
        CUDA_VISIBLE_DEVICES="$card2" run_step gp_1 src/pareto_gp.py --phase fit --shards 2 --index 1 &
        local gp_job=$!
        run_step gp_0 src/pareto_gp.py --phase fit --shards 2 --index 0 || status=$?
        wait "$gp_job" || status=$?
    else
        run_step gp_0 src/pareto_gp.py --phase fit || status=$?
    fi
    wait "$forests_job" || status=$?
    if ((status)); then return "$status"; fi
    run_step gp_summary src/pareto_gp.py --phase summarize
    run_step rock src/rock_eval.py
    run_step rock_cache src/rock_cache.py --workers "$workers"
    select_device
    run_step rock_pso src/rock_pso.py
    run_step material_cache src/material_cache.py --workers "$workers"
    run_step material_basis src/material_basis.py --workers "$workers"
    select_device
    run_step material_search src/material_search.py
    run_step material_eval src/material_eval.py --workers "$workers"
    run_step material_fit src/material_fit.py
    run_step material_stats src/material_stats.py
    select_device
    run_step domain src/domain_eval.py
    run_step trend src/trend_search.py
    select_device
    run_step support src/support_study.py --workers "$workers"
    run_step neighbors src/neighbor_check.py --workers "$workers"
    refresh_examples
}
report() {
    run_step material_stats src/material_stats.py
    run_step scores src/summarize.py
    refresh_examples
    run_step diagnostics src/diagnostics.py
    run_step figures src/figures.py
    run_step workbook src/workbook.py
    run_step brief src/brief.py
    run_step verify src/verify.py --full
}
if [[ "$mode" != calibrate && "$mode" != validate && $# -ne 0 ]]; then
    printf '请用 bash run.sh help 查看可用选项。\n' >&2
    exit 2
fi
sha256sum -c data/locked.sha256
case "$mode" in
    quick) fit_main; refresh_examples; run_step verify src/verify.py ;;
    compare) benchmarks; run_step summary src/summarize.py ;;
    research) development ;;
    grid) paper_grid ;;
    iterate) iterate ;;
    explore) exploration ;;
    refine) refine ;;
    verify) run_step verify src/verify.py --full ;;
    report) report ;;
    calibrate) select_device; run_step calibrate src/calibrate.py "$@" ;;
    validate) run_step validate src/validate_batch.py "$@" ;;
    all) development; fit_main; benchmarks; paper_grid; exploration; refine; report ;;
esac
