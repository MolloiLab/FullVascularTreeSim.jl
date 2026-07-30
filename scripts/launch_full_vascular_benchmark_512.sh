#!/usr/bin/env bash
set -euo pipefail

ARTIN_ROOT="/media/molloi-lab/2TB4/Artin"
WORK_ROOT="${ARTIN_ROOT}/full_vascular_heart_8um"
REPO="${WORK_ROOT}/repo/FullVascularTreeSim.jl"
INPUT="${WORK_ROOT}/input/vmale50_heart.nrb"
CONFIG="${1:-${REPO}/configs/coronary_full_vascular_benchmark_512.toml}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT="${VTS_OUTPUT_DIR:-${WORK_ROOT}/output/coronary_full_vascular_benchmark_512_${STAMP}}"
LOG_ROOT="${WORK_ROOT}/logs"
LOG="${VTS_LOG_PATH:-${LOG_ROOT}/coronary_full_vascular_benchmark_512_${STAMP}.log}"
LOG_DIR="${LOG%/*}"
ROUTE_GRAPH_SEED="${VTS_ROUTE_GRAPH_SEED:-}"
CHECKPOINT_SEED="${VTS_CHECKPOINT_SEED:-}"
EXPECTED_SHA256="6a082f348528320e6151f65384acf0fe66b48e7095ebd510e342c8a1aa07de75"
ARTIN_LIMIT_KIB=209715200
PROJECTED_RUN_KIB=5242880
PHYSICAL_GPUS="${VTS_PHYSICAL_GPUS:-2}"
MIN_FREE_GPU_MIB="${VTS_MIN_FREE_GPU_MIB:-20000}"
MAX_GPU_UTILIZATION="${VTS_MAX_GPU_UTILIZATION:-10}"

for path in "${WORK_ROOT}" "${REPO}" "${INPUT}" "${CONFIG}" \
            "${OUTPUT}" "${LOG_ROOT}" "${LOG_DIR}" "${LOG}"; do
    case "${path}" in
        "${ARTIN_ROOT}"/*) ;;
        *)
            echo "Refusing path outside the Artin shared-mount directory: ${path}" >&2
            exit 2
            ;;
    esac
done

if [[ -n "${ROUTE_GRAPH_SEED}" ]]; then
    case "${ROUTE_GRAPH_SEED}" in
        "${ARTIN_ROOT}"/*) ;;
        *)
            echo "Refusing route-graph seed outside the Artin directory: ${ROUTE_GRAPH_SEED}" >&2
            exit 2
            ;;
    esac
    [[ -f "${ROUTE_GRAPH_SEED}" ]] || {
        echo "Missing route-graph seed: ${ROUTE_GRAPH_SEED}" >&2
        exit 2
    }
fi

CHECKPOINT_SEED_FILE_COUNT=0
CHECKPOINT_SEED_DIGEST=""
if [[ -n "${CHECKPOINT_SEED}" ]]; then
    case "${CHECKPOINT_SEED}" in
        "${ARTIN_ROOT}"/*) ;;
        *)
            echo "Refusing checkpoint seed outside the Artin directory: ${CHECKPOINT_SEED}" >&2
            exit 2
            ;;
    esac
    [[ -d "${CHECKPOINT_SEED}" ]] || {
        echo "Missing checkpoint seed directory: ${CHECKPOINT_SEED}" >&2
        exit 2
    }
    CHECKPOINT_SEED="$(realpath -e "${CHECKPOINT_SEED}")"
    OUTPUT_CANONICAL="$(realpath -m "${OUTPUT}")"
    case "${OUTPUT_CANONICAL}" in
        "${CHECKPOINT_SEED}"|"${CHECKPOINT_SEED}"/*)
            echo "Refusing output inside its checkpoint seed: ${OUTPUT_CANONICAL}" >&2
            exit 2
            ;;
    esac
    [[ -n "$(find "${CHECKPOINT_SEED}" -type f -print -quit)" ]] || {
        echo "Checkpoint seed contains no files: ${CHECKPOINT_SEED}" >&2
        exit 2
    }
    CHECKPOINT_SEED_FILE_COUNT="$(
        find "${CHECKPOINT_SEED}" -type f -printf '1\n' | wc -l | tr -d ' ')"
    CHECKPOINT_SEED_DIGEST="$(
        find "${CHECKPOINT_SEED}" -type f -print0 | sort -z | \
        xargs -0 sha256sum | sha256sum | awk '{print $1}')"
fi

[[ -d "${REPO}" ]] || { echo "Missing repository: ${REPO}" >&2; exit 2; }
[[ -f "${INPUT}" ]] || { echo "Missing XCAT input: ${INPUT}" >&2; exit 2; }
[[ -f "${CONFIG}" ]] || { echo "Missing config: ${CONFIG}" >&2; exit 2; }
[[ ! -e "${OUTPUT}" ]] || {
    echo "Refusing to reuse output directory: ${OUTPUT}" >&2
    exit 2
}
[[ ! -e "${LOG}" ]] || { echo "Refusing to overwrite log: ${LOG}" >&2; exit 2; }

ACTUAL_SHA256="$(sha256sum "${INPUT}" | awk '{print $1}')"
[[ "${ACTUAL_SHA256}" == "${EXPECTED_SHA256}" ]] || {
    echo "XCAT SHA-256 mismatch: ${ACTUAL_SHA256}" >&2
    exit 2
}

ARTIN_USED_KIB="$(du -sk "${ARTIN_ROOT}" 2>/dev/null | awk 'END {print $1}' || true)"
[[ "${ARTIN_USED_KIB}" =~ ^[0-9]+$ ]] || {
    echo "Could not determine current Artin usage safely" >&2
    exit 2
}
FILESYSTEM_FREE_KIB="$(df -Pk "${ARTIN_ROOT}" | awk 'NR==2 {print $4}')"
if (( ARTIN_USED_KIB + PROJECTED_RUN_KIB > ARTIN_LIMIT_KIB )); then
    echo "Artin usage plus projected benchmark exceeds the 200 GiB allocation" >&2
    exit 2
fi
if (( FILESYSTEM_FREE_KIB < PROJECTED_RUN_KIB )); then
    echo "Shared filesystem has insufficient free space for the benchmark" >&2
    exit 2
fi

IFS=',' read -r -a GPU_INDICES <<< "${PHYSICAL_GPUS}"
[[ "${#GPU_INDICES[@]}" -eq 1 ]] || {
    echo "Shared-host runs require exactly one explicitly selected GPU" >&2
    exit 2
}
declare -A SEEN_GPUS=()
GPU_PREFLIGHT=""
EXPECTED_GPU_UUID=""
for raw_index in "${GPU_INDICES[@]}"; do
    index="${raw_index//[[:space:]]/}"
    [[ "${index}" =~ ^[0-9]+$ ]] || {
        echo "Invalid GPU index: ${raw_index}" >&2
        exit 2
    }
    [[ -z "${SEEN_GPUS[${index}]:-}" ]] || {
        echo "Duplicate GPU index: ${index}" >&2
        exit 2
    }
    SEEN_GPUS[${index}]=1
    line="$(nvidia-smi \
        --query-gpu=index,name,uuid,memory.free,utilization.gpu \
        --format=csv,noheader,nounits | \
        awk -F',' -v idx="${index}" '$1+0 == idx+0 {
            gsub(/^ +| +$/, "", $2);
            gsub(/^ +| +$/, "", $3);
            gsub(/ /, "", $4);
            gsub(/ /, "", $5);
            print $2 "," $3 "," $4 "," $5
        }')"
    [[ -n "${line}" ]] || { echo "GPU ${index} was not found" >&2; exit 2; }
    name="${line%%,*}"
    remaining="${line#*,}"
    gpu_uuid="${remaining%%,*}"
    remaining="${remaining#*,}"
    free_mib="${remaining%%,*}"
    utilization="${remaining##*,}"
    if (( free_mib < MIN_FREE_GPU_MIB || utilization > MAX_GPU_UTILIZATION )); then
        echo "GPU ${index} is not launch-safe: free=${free_mib} MiB utilization=${utilization}%" >&2
        nvidia-smi >&2
        exit 2
    fi
    active_compute="$(nvidia-smi -i "${index}" \
        --query-compute-apps=pid,process_name,used_memory \
        --format=csv,noheader,nounits)"
    [[ -z "${active_compute}" ]] || {
        echo "GPU ${index} has an active compute process:" >&2
        printf "%s\n" "${active_compute}" >&2
        exit 2
    }
    EXPECTED_GPU_UUID="${gpu_uuid}"
    GPU_PREFLIGHT+="physical_gpu_${index}=${name},uuid=${gpu_uuid},free_mib=${free_mib},utilization_percent=${utilization}"$'\n'
    GPU_PREFLIGHT+="physical_gpu_${index}_active_compute_processes=none"$'\n'
done

# The availability query above is intentionally adjacent to launch. Only the
# output/log directories and an explicitly validated checkpoint seed are
# copied between preflight and Julia startup.
mkdir -p "${OUTPUT}" "${LOG_ROOT}" "${LOG_DIR}"
if [[ -n "${ROUTE_GRAPH_SEED}" ]]; then
    cp --no-clobber "${ROUTE_GRAPH_SEED}" "${OUTPUT}/route_graph.jls"
fi
if [[ -n "${CHECKPOINT_SEED}" ]]; then
    mkdir -p "${OUTPUT}/checkpoints"
    cp -a --no-clobber "${CHECKPOINT_SEED}/." "${OUTPUT}/checkpoints/"
fi
LAUNCHER_MANIFEST="${OUTPUT}/launcher_manifest.txt"
trap 'status=$?; printf "exit_status=%s\nfinished=%s\n" "${status}" "$(date --iso-8601=seconds)" >> "${LAUNCHER_MANIFEST}"; exit "${status}"' EXIT

{
    echo "launcher=launch_full_vascular_benchmark_512.sh"
    echo "status=started"
    echo "started=$(date --iso-8601=seconds)"
    echo "repo=${REPO}"
    echo "config=${CONFIG}"
    echo "input=${INPUT}"
    echo "input_sha256=${ACTUAL_SHA256}"
    echo "output=${OUTPUT}"
    echo "physical_gpus=${PHYSICAL_GPUS}"
    echo "expected_gpu_uuid=${EXPECTED_GPU_UUID}"
    echo "route_graph_seed=${ROUTE_GRAPH_SEED}"
    if [[ -n "${ROUTE_GRAPH_SEED}" ]]; then
        echo "route_graph_seed_sha256=$(sha256sum "${ROUTE_GRAPH_SEED}" | awk '{print $1}')"
    fi
    echo "checkpoint_seed=${CHECKPOINT_SEED}"
    echo "checkpoint_seed_file_count=${CHECKPOINT_SEED_FILE_COUNT}"
    echo "checkpoint_seed_digest=${CHECKPOINT_SEED_DIGEST}"
    printf "%s" "${GPU_PREFLIGHT}"
    echo "artin_used_kib_before=${ARTIN_USED_KIB}"
    echo "filesystem_free_kib_before=${FILESYSTEM_FREE_KIB}"
    echo "projected_run_kib=${PROJECTED_RUN_KIB}"
    echo "planned_source_sha256=$(sha256sum "${REPO}/src/planned_hierarchical_growth.jl" | awk '{print $1}')"
    echo "cuda_extension_sha256=$(sha256sum "${REPO}/ext/VascularTreeSimCUDAExt.jl" | awk '{print $1}')"
    echo "config_sha256=$(sha256sum "${CONFIG}" | awk '{print $1}')"
} > "${LAUNCHER_MANIFEST}"

export JULIA_DEPOT_PATH="${ARTIN_ROOT}/julia_depot"
export JULIA_NUM_THREADS="${JULIA_NUM_THREADS:-16}"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export CUDA_VISIBLE_DEVICES="${PHYSICAL_GPUS}"
export VTS_PHYSICAL_GPUS="${PHYSICAL_GPUS}"
export VTS_EXPECTED_GPU_UUID="${EXPECTED_GPU_UUID}"

cd "${REPO}"
/usr/bin/time -v /home/molloi-lab/.juliaup/bin/julia \
    --project=. --threads="${JULIA_NUM_THREADS}" \
    examples/run_coronary_full_vascular.jl "${CONFIG}" "${OUTPUT}" \
    2>&1 | tee "${LOG}"

/home/molloi-lab/.juliaup/bin/julia \
    --project=. --threads="${JULIA_NUM_THREADS}" \
    scripts/audit_full_vascular_export.jl "${OUTPUT}" "${CONFIG}" \
    2>&1 | tee -a "${LOG}"

{
    echo "status=passed"
    echo "audit=passed"
} >> "${LAUNCHER_MANIFEST}"

echo "Full vascular 512-bed benchmark and export audit passed: ${OUTPUT}"
