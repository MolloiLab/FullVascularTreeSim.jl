#!/usr/bin/env bash
set -euo pipefail

ARTIN_ROOT="/media/molloi-lab/2TB4/Artin"
STAMP="$(date +%Y%m%d_%H%M%S)"
WORK_ROOT="${VTS_WORK_ROOT:-${ARTIN_ROOT}/full_vascular_heart_8um}"
REPO="${VTS_REPO:-${WORK_ROOT}/repo/FullVascularTreeSim.jl}"
INPUT="${VTS_XCAT_NRB_PATH:-${WORK_ROOT}/input/vmale50_heart.nrb}"
OUTPUT="${VTS_OUTPUT_DIR:-${WORK_ROOT}/output/coronary_8um_${STAMP}}"
LOG_ROOT="${VTS_LOG_ROOT:-${WORK_ROOT}/logs}"
LOG="${VTS_LOG_PATH:-${LOG_ROOT}/coronary_8um_${STAMP}.log}"
CONFIG="${VTS_CONFIG_PATH:-${REPO}/configs/coronary_8um_flow.toml}"
GROWTH_CHECKPOINT="${VTS_GROWTH_CHECKPOINT_PATH:-}"
EXPECTED_GROWTH_CHECKPOINT_SHA256="${VTS_EXPECTED_GROWTH_CHECKPOINT_SHA256:-}"
EXPECTED_SHA256="6a082f348528320e6151f65384acf0fe66b48e7095ebd510e342c8a1aa07de75"
ARTIN_LIMIT_KIB="${VTS_ARTIN_LIMIT_KIB:-209715200}"
PROJECTED_RUN_KIB="${VTS_PROJECTED_RUN_KIB:-104857600}"
GPU_INDEX="${CUDA_VISIBLE_DEVICES:-0}"
MIN_FREE_GPU_MIB="${VTS_MIN_FREE_GPU_MIB:-20000}"
MAX_GPU_UTILIZATION="${VTS_MAX_GPU_UTILIZATION:-10}"

for path in "${WORK_ROOT}" "${REPO}" "${INPUT}" "${OUTPUT}" "${LOG_ROOT}" "${CONFIG}"; do
    case "${path}" in
        "${ARTIN_ROOT}"/*) ;;
        *)
            echo "Refusing path outside the Artin shared-mount directory: ${path}" >&2
            exit 2
            ;;
    esac
done
if [[ -n "${GROWTH_CHECKPOINT}" ]]; then
    case "${GROWTH_CHECKPOINT}" in
        "${ARTIN_ROOT}"/*) ;;
        *)
            echo "Refusing growth checkpoint outside the Artin directory: ${GROWTH_CHECKPOINT}" >&2
            exit 2
            ;;
    esac
    [[ -f "${GROWTH_CHECKPOINT}" ]] || {
        echo "Missing growth checkpoint: ${GROWTH_CHECKPOINT}" >&2
        exit 2
    }
    ACTUAL_GROWTH_CHECKPOINT_SHA256="$(sha256sum "${GROWTH_CHECKPOINT}" | awk '{print $1}')"
    if [[ -n "${EXPECTED_GROWTH_CHECKPOINT_SHA256}" &&
          "${ACTUAL_GROWTH_CHECKPOINT_SHA256}" != "${EXPECTED_GROWTH_CHECKPOINT_SHA256}" ]]; then
        echo "Growth checkpoint SHA-256 mismatch: ${ACTUAL_GROWTH_CHECKPOINT_SHA256}" >&2
        exit 2
    fi
else
    ACTUAL_GROWTH_CHECKPOINT_SHA256=""
fi

[[ -d "${REPO}" ]] || { echo "Missing repository: ${REPO}" >&2; exit 2; }
[[ -f "${INPUT}" ]] || { echo "Missing XCAT input: ${INPUT}" >&2; exit 2; }
[[ -f "${CONFIG}" ]] || { echo "Missing config: ${CONFIG}" >&2; exit 2; }
[[ ! -e "${OUTPUT}" ]] || { echo "Refusing to reuse output directory: ${OUTPUT}" >&2; exit 2; }
[[ ! -e "${LOG}" ]] || { echo "Refusing to overwrite log: ${LOG}" >&2; exit 2; }

ACTUAL_SHA256="$(sha256sum "${INPUT}" | awk '{print $1}')"
[[ "${ACTUAL_SHA256}" == "${EXPECTED_SHA256}" ]] || {
    echo "XCAT SHA-256 mismatch: ${ACTUAL_SHA256}" >&2
    exit 2
}

# Some old Artin-owned validation artifacts have restrictive modes. GNU du
# still emits the aggregate before returning nonzero; retain that aggregate
# while suppressing only its permission diagnostics.
ARTIN_USED_KIB="$(du -sk "${ARTIN_ROOT}" 2>/dev/null | awk 'END {print $1}' || true)"
[[ "${ARTIN_USED_KIB}" =~ ^[0-9]+$ ]] || {
    echo "Could not determine current Artin usage safely" >&2
    exit 2
}
FILESYSTEM_FREE_KIB="$(df -Pk "${ARTIN_ROOT}" | awk 'NR==2 {print $4}')"
if (( ARTIN_USED_KIB + PROJECTED_RUN_KIB > ARTIN_LIMIT_KIB )); then
    echo "Artin usage plus projected run exceeds the 200 GiB allocation" >&2
    exit 2
fi
if (( FILESYSTEM_FREE_KIB < PROJECTED_RUN_KIB )); then
    echo "Shared filesystem has insufficient free space for the projected run" >&2
    exit 2
fi

GPU_LINE="$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F',' -v idx="${GPU_INDEX}" '$1+0 == idx+0 {gsub(/ /, "", $2); gsub(/ /, "", $3); print $2 "," $3}')"
[[ -n "${GPU_LINE}" ]] || { echo "GPU ${GPU_INDEX} was not found" >&2; exit 2; }
GPU_FREE_MIB="${GPU_LINE%,*}"
GPU_UTILIZATION="${GPU_LINE#*,}"
if (( GPU_FREE_MIB < MIN_FREE_GPU_MIB || GPU_UTILIZATION > MAX_GPU_UTILIZATION )); then
    echo "GPU ${GPU_INDEX} is not launch-safe: free=${GPU_FREE_MIB} MiB utilization=${GPU_UTILIZATION}%" >&2
    nvidia-smi >&2
    exit 2
fi

mkdir -p "${OUTPUT}" "${LOG_ROOT}"
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-${ARTIN_ROOT}/julia_depot}"
export JULIA_NUM_THREADS="${JULIA_NUM_THREADS:-16}"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export CUDA_VISIBLE_DEVICES="${GPU_INDEX}"
export VTS_REQUIRE_GPU="true"
export VTS_USE_GPU="true"
export VTS_REQUIRE_COVERAGE_GOAL="true"
export VTS_REQUIRE_ZERO_UNPLACEABLE_SUBDIVISION_BRANCHES="true"
export VTS_MAX_PROJECTED_CSV_GIB="${VTS_MAX_PROJECTED_CSV_GIB:-100}"
export VTS_CHECKPOINT_DIR="${VTS_CHECKPOINT_DIR:-${OUTPUT}/checkpoints}"
export VTS_CHECKPOINT_INTERVAL_SECONDS="${VTS_CHECKPOINT_INTERVAL_SECONDS:-1800}"
# Preserve all coronary checkpoints by default. A smaller value is allowed only
# as an explicit operator override; the production launcher itself does not
# silently prune failed or intermediate scientific evidence.
export VTS_CHECKPOINT_KEEP="${VTS_CHECKPOINT_KEEP:-1000000}"

{
    echo "launcher=launch_coronary_8um_flow_full.sh"
    echo "started=$(date --iso-8601=seconds)"
    echo "repo=${REPO}"
    echo "config=${CONFIG}"
    echo "input=${INPUT}"
    echo "input_sha256=${ACTUAL_SHA256}"
    echo "growth_checkpoint=${GROWTH_CHECKPOINT}"
    echo "growth_checkpoint_sha256=${ACTUAL_GROWTH_CHECKPOINT_SHA256}"
    echo "output=${OUTPUT}"
    echo "gpu_index=${GPU_INDEX}"
    echo "gpu_free_mib=${GPU_FREE_MIB}"
    echo "gpu_utilization_percent=${GPU_UTILIZATION}"
    echo "artin_used_kib_before=${ARTIN_USED_KIB}"
    echo "filesystem_free_kib_before=${FILESYSTEM_FREE_KIB}"
    echo "checkpoint_keep=${VTS_CHECKPOINT_KEEP}"
} > "${OUTPUT}/launcher_manifest.txt"

cd "${REPO}"
/home/molloi-lab/.juliaup/bin/julia --project=. --threads=auto \
    examples/run_coronary_8um_flow.jl "${CONFIG}" "${INPUT}" "${OUTPUT}" \
    > "${LOG}" 2>&1

for tree in lad lcx rca; do
    python3 scripts/audit_coronary_flow_csv.py \
        "${OUTPUT}/${tree}_segments.csv" \
        --expected-terminal-um 8.0 \
        --summary "${OUTPUT}/${tree}_full_csv_audit.json" \
        >> "${LOG}" 2>&1
done

{
    echo "completed=$(date --iso-8601=seconds)"
    echo "full_csv_audits=pass"
} >> "${OUTPUT}/launcher_manifest.txt"

echo "Coronary 8 um arterial run and FlowContrastSim CSV audits passed: ${OUTPUT}"
