#!/usr/bin/env bash
# Run from a checkout or the extracted research archive. init never reuses a directory.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source ./env.sh
set -u
WORKERS="${WORKERS:-12}"
PREP_WORKERS="${PREP_WORKERS:-6}"
run_points() {
    python -m poa_refine.core --export-only
    python -m poa_refine.learner --suites fixed full cv --kinds mono flex batch mild --workers "$WORKERS"
}
run_core() {
    run_points
    python -m poa_refine.interval --suites fixed full cv --kinds mild mono flex batch guarded --workers "$WORKERS"
    python -m poa_refine.core
}
run_limited() {
    python -m poa_refine.core --export-only
    python -m poa_refine.learner --suites fixed full cv --kinds capmat capped caplocal --workers "$WORKERS"
    python -m poa_refine.interval --suites fixed full cv --kinds capmat --workers "$WORKERS"
    python -m poa_refine.core --bounded
}
run_light() {
    python -m poa_refine.core --export-only
    python -m poa_refine.learner --suites fixed full cv --kinds lightmat --workers "$WORKERS"
    python -m poa_refine.light_score --core
}
run_development() {
    python -m repeat_check.develop --workers "$PREP_WORKERS"
    python -m repeat_check.check
    python -m poa_refine.development
    python -m poa_refine.screen
    python -m poa_refine.dev_adapt
    python -m poa_refine.dev_surface
    python -m poa_refine.kernel_fit --dev --workers "$PREP_WORKERS"
    python -m poa_refine.dev_rank
    python -m poa_refine.dev_direction
    python -m poa_refine.dev_shape
    python -m poa_refine.kriging
}
run_training() {
    python -m poa_refine.prepare --workers "$PREP_WORKERS"
    python -m poa_refine.limited_data
    python -m poa_refine.reference --workers "$WORKERS"
    python -m poa_refine.learner --suites all --kinds mild eprior mono flex batch capmat capped caplocal lightmat --workers "$WORKERS"
    python -m poa_refine.kernel_fit --workers "$PREP_WORKERS"
    python -m poa_refine.wide --workers "$PREP_WORKERS"
    python -m poa_refine.controls --workers "$PREP_WORKERS"
    python -m poa_refine.stack --workers "$PREP_WORKERS"
    python -m poa_refine.gp_nested --workers "$PREP_WORKERS"
    python -m poa_refine.interval --suites fixed full cv --kinds mild mono flex batch guarded capmat --workers "$WORKERS"
    python -m poa_refine.interval --suites cv_more --kinds batch guarded capmat --workers "$WORKERS"
    python -m poa_refine.interval --suites fresh balanced near --kinds batch capmat --workers "$WORKERS"
}
run_scoring() {
    python -m poa_refine.transfer
    python -m poa_refine.core
    python -m poa_refine.core --bounded
    python -m poa_refine.review --core --plus --workers "$PREP_WORKERS"
    python -m poa_refine.review --plus --workers "$PREP_WORKERS"
    python -m poa_refine.extended --plus
    python -m poa_refine.resampling --core
    python -m poa_refine.resampling
    python -m poa_refine.diagnostics --core
    python -m poa_refine.diagnostics
    python -m poa_refine.peers --plus
    python -m poa_refine.fit_moderate --workers "$PREP_WORKERS"
    python -m poa_refine.light_score --core
    python -m poa_refine.light_score
    python -m poa_refine.light_pairs
}
run_verification() {
    # gp_checks also exports the 64 configurations for the fixed and full estimators.
    python -m poa_refine.gp_checks --core --deep --workers "$PREP_WORKERS"
    python -m poa_refine.gp_checks --deep --workers "$PREP_WORKERS"
    python -m poa_refine.ice
    python -m poa_refine.check_prediction --plus
    python -m poa_refine.check_moderate --workers "$PREP_WORKERS"
    python -m poa_refine.verify --deep --workers "$WORKERS"
}
run_reports() {
    python -m poa_refine.figures
    python -m poa_refine.document
    python -m poa_refine.workbook
    python -m poa_refine.office
}
run_package() {
    python -m poa_refine.package all
    python -m poa_refine.release_check predict
    python -m poa_refine.release_check project
    (cd deliverables && sha256sum -c SHA256SUMS-v4)
}
case "${1:-core}" in
    init) python -m poa_refine.package init --path "${2:?give a new directory}" "${@:3}" ;;
    points) run_points; python -m poa_refine.core --point-only ;;
    core) run_core ;;
    limited) run_limited ;;
    light) run_light ;;
    development) run_development ;;
    score) run_scoring ;;
    verify) run_verification ;;
    reports) run_reports ;;
    package) run_package ;;
    all)
        if [[ ! -f poa_typical/results/outer_targets.csv.gz ]]; then
            printf '%s\n' 'Full comparisons require the bundled historical controls. Use init NEW_DIRECTORY --refs from the research archive.' >&2
            exit 2
        fi
        run_development
        run_training
        run_scoring
        run_verification
        run_reports ;;
    *) printf '%s\n' 'Use init, points, core, limited, light, development, score, verify, reports, package, or all.' >&2; exit 2 ;;
esac
