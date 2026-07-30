#!/usr/bin/env bash
set -euo pipefail

ARTIN_ROOT="/media/molloi-lab/2TB4/Artin"
WORK_ROOT="${ARTIN_ROOT}/full_vascular_heart_8um"
REPO="${WORK_ROOT}/repo/FullVascularTreeSim.jl"
RESOLVED_RUN="${1:?resolved construction run directory is required}"
HYBRID_CONFIG="${2:-${REPO}/configs/coronary_hybrid_perfusion.toml}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT="${3:-${WORK_ROOT}/output/hybrid_coronary_perfusion_${STAMP}}"
LOG_ROOT="${WORK_ROOT}/logs"
LOG="${VTS_LOG_PATH:-${LOG_ROOT}/hybrid_coronary_perfusion_${STAMP}.log}"
LAUNCH_RECORD="${LOG}.launcher.txt"
PHYSICAL_GPU="${VTS_PHYSICAL_GPUS:-2}"
MIN_FREE_GPU_MIB="${VTS_MIN_FREE_GPU_MIB:-20000}"
MAX_GPU_UTILIZATION="${VTS_MAX_GPU_UTILIZATION:-10}"
ARTIN_LIMIT_KIB=209715200
PROJECTED_RUN_KIB=10485760

for path in "${WORK_ROOT}" "${REPO}" "${RESOLVED_RUN}" \
            "${HYBRID_CONFIG}" "${OUTPUT}" "${LOG_ROOT}" "${LOG}" \
            "${LAUNCH_RECORD}"; do
    case "${path}" in
        "${ARTIN_ROOT}"/*) ;;
        *)
            echo "Refusing path outside the Artin shared-mount directory: ${path}" >&2
            exit 2
            ;;
    esac
done

[[ "${PHYSICAL_GPU}" =~ ^[0-9]+$ ]] || {
    echo "Shared-host runs require exactly one numeric physical GPU index" >&2
    exit 2
}
[[ -d "${REPO}" ]] || { echo "Missing repository: ${REPO}" >&2; exit 2; }
[[ -d "${RESOLVED_RUN}" ]] || {
    echo "Missing resolved run: ${RESOLVED_RUN}" >&2
    exit 2
}
[[ -f "${RESOLVED_RUN}/run_manifest.toml" ]] || {
    echo "Resolved run has no completion manifest" >&2
    exit 2
}
[[ -f "${HYBRID_CONFIG}" ]] || {
    echo "Missing hybrid config: ${HYBRID_CONFIG}" >&2
    exit 2
}
[[ ! -e "${OUTPUT}" ]] || {
    echo "Refusing to reuse output directory: ${OUTPUT}" >&2
    exit 2
}
[[ ! -e "${LOG}" ]] || { echo "Refusing to overwrite log: ${LOG}" >&2; exit 2; }
[[ ! -e "${LAUNCH_RECORD}" ]] || {
    echo "Refusing to overwrite launch record: ${LAUNCH_RECORD}" >&2
    exit 2
}

ARTIN_USED_KIB="$(du -sk "${ARTIN_ROOT}" 2>/dev/null | awk 'END {print $1}' || true)"
[[ "${ARTIN_USED_KIB}" =~ ^[0-9]+$ ]] || {
    echo "Could not determine current Artin usage safely" >&2
    exit 2
}
FILESYSTEM_FREE_KIB="$(df -Pk "${ARTIN_ROOT}" | awk 'NR==2 {print $4}')"
if (( ARTIN_USED_KIB + PROJECTED_RUN_KIB > ARTIN_LIMIT_KIB )); then
    echo "Artin usage plus projected hybrid output exceeds the 200 GiB allocation" >&2
    exit 2
fi
if (( FILESYSTEM_FREE_KIB < PROJECTED_RUN_KIB )); then
    echo "Shared filesystem has insufficient free space" >&2
    exit 2
fi

line="$(nvidia-smi \
    --query-gpu=index,name,uuid,memory.free,utilization.gpu \
    --format=csv,noheader,nounits | \
    awk -F',' -v idx="${PHYSICAL_GPU}" '$1+0 == idx+0 {
        gsub(/^ +| +$/, "", $2);
        gsub(/^ +| +$/, "", $3);
        gsub(/ /, "", $4);
        gsub(/ /, "", $5);
        print $2 "," $3 "," $4 "," $5
    }')"
[[ -n "${line}" ]] || {
    echo "GPU ${PHYSICAL_GPU} was not found" >&2
    exit 2
}
GPU_NAME="${line%%,*}"
remaining="${line#*,}"
GPU_UUID="${remaining%%,*}"
remaining="${remaining#*,}"
GPU_FREE_MIB="${remaining%%,*}"
GPU_UTILIZATION="${remaining##*,}"
if (( GPU_FREE_MIB < MIN_FREE_GPU_MIB || \
      GPU_UTILIZATION > MAX_GPU_UTILIZATION )); then
    echo "GPU ${PHYSICAL_GPU} is not launch-safe: free=${GPU_FREE_MIB} MiB utilization=${GPU_UTILIZATION}%" >&2
    nvidia-smi >&2
    exit 2
fi
ACTIVE_COMPUTE="$(nvidia-smi -i "${PHYSICAL_GPU}" \
    --query-compute-apps=pid,process_name,used_memory \
    --format=csv,noheader,nounits)"
[[ -z "${ACTIVE_COMPUTE}" ]] || {
    echo "GPU ${PHYSICAL_GPU} has an active compute process:" >&2
    printf "%s\n" "${ACTIVE_COMPUTE}" >&2
    exit 2
}

mkdir -p "${LOG_ROOT}"
{
    echo "launcher=launch_hybrid_coronary_perfusion.sh"
    echo "status=started"
    echo "started=$(date --iso-8601=seconds)"
    echo "repo=${REPO}"
    echo "resolved_run=${RESOLVED_RUN}"
    echo "hybrid_config=${HYBRID_CONFIG}"
    echo "hybrid_config_sha256=$(sha256sum "${HYBRID_CONFIG}" | awk '{print $1}')"
    echo "output=${OUTPUT}"
    echo "physical_gpu=${PHYSICAL_GPU}"
    echo "gpu_name=${GPU_NAME}"
    echo "gpu_uuid=${GPU_UUID}"
    echo "gpu_free_mib=${GPU_FREE_MIB}"
    echo "gpu_utilization_percent=${GPU_UTILIZATION}"
    echo "gpu_active_compute_processes=none"
    echo "artin_used_kib_before=${ARTIN_USED_KIB}"
    echo "filesystem_free_kib_before=${FILESYSTEM_FREE_KIB}"
    echo "projected_run_kib=${PROJECTED_RUN_KIB}"
} > "${LAUNCH_RECORD}"
trap 'status=$?; printf "exit_status=%s\nfinished=%s\n" "${status}" "$(date --iso-8601=seconds)" >> "${LAUNCH_RECORD}"; exit "${status}"' EXIT

export JULIA_DEPOT_PATH="${ARTIN_ROOT}/julia_depot"
export JULIA_NUM_THREADS="${JULIA_NUM_THREADS:-32}"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export CUDA_VISIBLE_DEVICES="${PHYSICAL_GPU}"
export VTS_PHYSICAL_GPUS="${PHYSICAL_GPU}"
export VTS_EXPECTED_GPU_UUID="${GPU_UUID}"

cd "${REPO}"
/usr/bin/time -v /home/molloi-lab/.juliaup/bin/julia \
    --project=. --threads="${JULIA_NUM_THREADS}" \
    examples/run_hybrid_coronary_perfusion.jl \
    "${RESOLVED_RUN}" "${HYBRID_CONFIG}" "${OUTPUT}" \
    2>&1 | tee "${LOG}"

[[ -f "${OUTPUT}/completion_manifest.toml" ]] || {
    echo "Hybrid runner returned without a completion manifest" >&2
    exit 2
}
(
    cd "${OUTPUT}"
    sha256sum -c completion_manifest.toml.sha256
)
{
    echo "status=passed"
    echo "completion_manifest=${OUTPUT}/completion_manifest.toml"
} >> "${LAUNCH_RECORD}"

echo "Hybrid coronary perfusion run passed: ${OUTPUT}"
