#!/usr/bin/env bash
# Keep generated models and logs under poa_typical/. No commands remove previous data.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
source "$project_root/env.sh"
workers="${WORKERS:-16}"
if ! [[ "$workers" =~ ^[1-9][0-9]*$ ]]; then
    printf 'WORKERS must be a positive integer.\n' >&2
    exit 2
fi
case "${1:-help}" in
    init)
        [[ $# -eq 2 ]] || { printf 'bash poa_typical/run.sh init NEW_DIRECTORY\n' >&2; exit 2; }
        python -m poa_typical.package --init "$2"
        exit ;;
    package)
        python -m poa_typical.package
        exit ;;
    verify)
        python -m poa_typical.verify --workers "$workers"
        exit ;;
    deep)
        python -m poa_typical.verify --deep --workers "$workers"
        exit ;;
    reports)
        python -m poa_typical.figures
        python -m poa_typical.workbook
        python -m poa_typical.document
        python -m poa_typical.office
        exit ;;
    all|core) ;;
    *)
        printf '%s\n' 'bash poa_typical/run.sh {verify|deep|core|all|reports|package|init NEW_DIRECTORY}' \
          'core   主模型固定训练、全量训练及三次外层五折，含两套区间' \
          'all    运行全部对照、消融、稳定性试验、复核及报告，复用已有结果' \
          'init   在新文件夹仅复制源码和原始输入，供无缓存复现' \
          'verify 复核数据、轨迹、结果与保存模型    deep 另回放 POA 并重拟合选中的树模型'
        exit ;;
esac
mkdir -p poa_typical/logs
log_dir="$(mktemp -d "$project_root/poa_typical/logs/run-XXXXXX")"
printf '日志保存至 %s\n' "$log_dir"
run_stage() {
    local module="$1"
    shift
    python -m "poa_typical.$module" "$@" 2>&1 | tee -a "$log_dir/$module.log"
}
run_stage base
if [[ "$1" == core ]]; then
    run_stage point --suites fixed full cv --kinds poa --workers "$workers"
    run_stage interval --suites fixed full cv --kinds rq actual --workers "$workers"
    run_stage export --core
    run_stage core
    exit
fi
run_stage point --suites fixed full cv cv_more balanced source elastic near --kinds poa mixed --workers "$workers"
run_stage point --suites fixed full cv --kinds events means seven nobd free diverse --workers "$workers"
run_stage benchmark --workers "$workers"
run_stage neural
run_stage baselines --workers "$workers"
run_stage responsive --workers "$workers"
run_stage interval --suites fixed full cv --workers "$workers"
run_stage interval --suites source elastic --kinds rq actual mixed mixed_actual --workers "$workers"
run_stage interval --suites cv_more balanced near --kinds rq actual --workers "$workers"
run_stage stability --workers "$workers"
run_stage resplit --workers "$workers"
run_stage summary
run_stage resampling
run_stage export
run_stage core
run_stage verify --deep --workers "$workers"
run_stage figures
run_stage workbook
run_stage document
run_stage office
