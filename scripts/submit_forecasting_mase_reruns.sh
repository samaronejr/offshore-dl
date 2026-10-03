#!/bin/bash
# Deploy committed forecasting MASE repair code and submit controlled reruns to SLURM.

set -euo pipefail

: "${EXPECTED_ARTIFACTS:?Set EXPECTED_ARTIFACTS to the local approved expected-path manifest}"
: "${REPORT_BUNDLE:?Set REPORT_BUNDLE to a new remote TAR path}"
if [[ ! -f "${EXPECTED_ARTIFACTS}" || ! -r "${EXPECTED_ARTIFACTS}" ]]; then
    echo "ERROR: EXPECTED_ARTIFACTS must be a readable local file" >&2
    exit 2
fi

REMOTE="${REMOTE:-LPS_loginServer}"
REMOTE_DIR="${REMOTE_DIR:-~/offshore-dl}"
THROTTLE="${THROTTLE:-6}"
WELLS_PER_CHUNK="${WELLS_PER_CHUNK:-10}"
RESULTS_ROOT="${RESULTS_ROOT:-results/post_fix}"
CAMPAIGN_ID="${CAMPAIGN_ID:-forecast_preproc_$(date -u +%Y%m%dT%H%M%SZ)}"
PREPROCESSING_PROFILES="${PREPROCESSING_PROFILES:-A0_current_baseline}"
EVALUATION_TRACKS="${EVALUATION_TRACKS:-all_period}"
RESOURCE_HINT="${RESOURCE_HINT:-gpu}"
DRY_RUN="${DRY_RUN:-0}"
LOCAL_MANIFEST="logs/${CAMPAIGN_ID}_manifest.tsv"
REMOTE_MANIFEST="logs/${CAMPAIGN_ID}_manifest.tsv"
REMOTE_EXPECTED_ARTIFACTS="logs/${CAMPAIGN_ID}_expected_artifacts.json"
printf -v EXPECTED_PATH_QUOTED '%q' "${REMOTE_EXPECTED_ARTIFACTS}"
printf -v REPORT_PATH_QUOTED '%q' "${REPORT_BUNDLE}"
# Use inherited environment values, not comma-delimited Slurm assignments, for paths.
# Resolve PROJECT after remote cd rather than inheriting another checkout.
printf -v POST_ENV 'env PROJECT="$(pwd -P)" EXPECTED_ARTIFACTS=%q REPORT_BUNDLE=%q' \
    "${REMOTE_EXPECTED_ARTIFACTS}" "${REPORT_BUNDLE}"
printf -v POST_EXPORT '%q' "--export=ALL,RESULTS_ROOT=${RESULTS_ROOT},CAMPAIGN_ID=${CAMPAIGN_ID}"

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "ERROR: run from the offshore-dl git checkout" >&2
    exit 2
fi

python scripts/build_forecasting_mase_manifest.py \
    --output "${LOCAL_MANIFEST}" \
    --wells-per-chunk "${WELLS_PER_CHUNK}" \
    --campaign-id "${CAMPAIGN_ID}" \
    --preprocessing-profiles ${PREPROCESSING_PROFILES} \
    --evaluation-tracks ${EVALUATION_TRACKS} \
    --results-root "${RESULTS_ROOT}" \
    --resource-hint "${RESOURCE_HINT}"
TASKS=$(( $(wc -l < "${LOCAL_MANIFEST}") - 1 ))
if (( TASKS < 1 )); then
    echo "ERROR: manifest has no tasks" >&2
    exit 3
fi
ARRAY_SPEC="0-$((TASKS - 1))%${THROTTLE}"

if [[ "${DRY_RUN}" == "1" || "${DRY_RUN}" == "true" ]]; then
    printf '═══ DRY RUN: forecasting rerun array ═══\n'
    printf 'manifest=%s tasks=%s array=%s\n' "${LOCAL_MANIFEST}" "${TASKS}" "${ARRAY_SPEC}"
    printf 'remote=%s remote_dir=%s results_root=%s\n' "${REMOTE}" "${REMOTE_DIR}" "${RESULTS_ROOT}"
    printf 'campaign_id=%s profiles=%s tracks=%s resource=%s\n' \
        "${CAMPAIGN_ID}" "${PREPROCESSING_PROFILES}" "${EVALUATION_TRACKS}" "${RESOURCE_HINT}"
    printf 'array command: cd %s && env PROJECT="$(pwd -P)" sbatch --parsable --job-name=forecast-mase-rerun --array=%s --export=ALL,RESULTS_ROOT=%s scripts/slurm_forecasting_mase_rerun_array.sh %s\n' \
        "${REMOTE_DIR}" "${ARRAY_SPEC}" "${RESULTS_ROOT}" "${REMOTE_MANIFEST}"
    printf 'expected_artifacts=%s remote_expected_artifacts=%s report_bundle=%s\n' \
        "${EXPECTED_ARTIFACTS}" "${REMOTE_EXPECTED_ARTIFACTS}" "${REPORT_BUNDLE}"
    printf 'post command: cd %s && %s sbatch --parsable %q %s scripts/slurm_forecasting_mase_postprocess.sh\n' \
        "${REMOTE_DIR}" "${POST_ENV}" '--dependency=afterok:<ARRAY_JOB>' "${POST_EXPORT}"
    exit 0
fi

# Check new evidence destinations before the legacy deployment touches the remote tree.
# Relative paths follow the existing REMOTE_DIR/project convention, not local HOME.
ssh "${REMOTE}" "expected=${REMOTE_DIR}/${EXPECTED_PATH_QUOTED}; bundle=${REPORT_PATH_QUOTED};
    case \"\$bundle\" in /*) ;; *) bundle=${REMOTE_DIR}/\"\$bundle\" ;; esac
    if [ -e \"\$expected\" ] || [ -L \"\$expected\" ] || [ -e \"\$bundle\" ] || [ -L \"\$bundle\" ]; then
        echo 'ERROR: remote expected manifest and report bundle destinations must be new' >&2
        exit 2
    fi
    if [ ! -d \"\${bundle%/*}\" ]; then
        echo 'ERROR: remote report bundle parent must exist' >&2
        exit 2
    fi"

printf '═══ Deploying committed tree to %s:%s ═══\n' "${REMOTE}" "${REMOTE_DIR}"
git archive --format=tar HEAD | ssh "${REMOTE}" "mkdir -p ${REMOTE_DIR} && cd ${REMOTE_DIR} && tar xf - && mkdir -p logs ${RESULTS_ROOT} reports"
rsync -avz "${LOCAL_MANIFEST}" "${REMOTE}:${REMOTE_DIR}/logs/"
# Stream the approved file unchanged; noclobber also refuses a concurrent replacement.
ssh "${REMOTE}" "cd ${REMOTE_DIR} && set -C && cat > ${EXPECTED_PATH_QUOTED}" < "${EXPECTED_ARTIFACTS}"

printf '═══ Submitting forecasting rerun array (%s tasks, throttle %s) ═══\n' "${TASKS}" "${THROTTLE}"
ARRAY_JOB=$(ssh "${REMOTE}" "cd ${REMOTE_DIR} && env PROJECT=\"\$(pwd -P)\" sbatch --parsable --job-name=forecast-mase-rerun --array=${ARRAY_SPEC} --export=ALL,RESULTS_ROOT=${RESULTS_ROOT} scripts/slurm_forecasting_mase_rerun_array.sh ${REMOTE_MANIFEST}")
printf 'Array job: %s\n' "${ARRAY_JOB}"

printf '═══ Submitting dependent postprocess job ═══\n'
POST_JOB=$(ssh "${REMOTE}" "cd ${REMOTE_DIR} && ${POST_ENV} sbatch --parsable --dependency=afterok:${ARRAY_JOB} ${POST_EXPORT} scripts/slurm_forecasting_mase_postprocess.sh")
printf 'Postprocess job: %s\n' "${POST_JOB}"

SUBMISSION_LOG="logs/${CAMPAIGN_ID}_submission.txt"
{
    echo "campaign_id=${CAMPAIGN_ID}"
    echo "commit=$(git rev-parse HEAD)"
    echo "manifest=${LOCAL_MANIFEST}"
    echo "expected_artifacts=${EXPECTED_ARTIFACTS}"
    echo "remote_expected_artifacts=${REMOTE_EXPECTED_ARTIFACTS}"
    echo "report_bundle=${REPORT_BUNDLE}"
    echo "tasks=${TASKS}"
    echo "throttle=${THROTTLE}"
    echo "results_root=${RESULTS_ROOT}"
    echo "preprocessing_profiles=${PREPROCESSING_PROFILES}"
    echo "evaluation_tracks=${EVALUATION_TRACKS}"
    echo "resource_hint=${RESOURCE_HINT}"
    echo "array_job=${ARRAY_JOB}"
    echo "postprocess_job=${POST_JOB}"
    echo "remote=${REMOTE}"
    echo "remote_dir=${REMOTE_DIR}"
} > "${SUBMISSION_LOG}"

printf '\nSubmission log: %s\n' "${SUBMISSION_LOG}"
printf 'Monitor: ssh %s "squeue -u \\$USER"\n' "${REMOTE}"
printf 'Tail:    ssh %s "tail -f %s/logs/forecasting_mase_%s_*.out"\n' "${REMOTE}" "${REMOTE_DIR}" "${ARRAY_JOB}"
printf 'Fetch:   rsync -avz %s:%s/%s/ ./results/post_fix/ && rsync -avz %s:%s/reports/ ./reports/\n' \
    "${REMOTE}" "${REMOTE_DIR}" "${RESULTS_ROOT}" "${REMOTE}" "${REMOTE_DIR}"
