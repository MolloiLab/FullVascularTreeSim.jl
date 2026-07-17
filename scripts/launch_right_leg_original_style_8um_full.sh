#!/usr/bin/env bash
set -euo pipefail

RUN_DATE="$(date +%Y%m%d)"
WORK_ROOT="${VTS_WORK_ROOT:-/media/molloi-lab/2TB4/Artin/right_leg_grounded_full_8um_${RUN_DATE}}"
REPO="${VTS_REPO:-${WORK_ROOT}/repo/VascularTreeSim.jl}"
INPUT="${VTS_INPUT_ROOT:-/media/molloi-lab/2TB4/Artin/right_leg_corrected_50um_full_20260615_1453/input/both_legs_xcat_input}"
STAMP="$(date +%Y%m%d_%H%M%S)"

TERMINAL_UM="${VTS_TERMINAL_UM:-8.0}"
CONSTRUCTION_QUOTA="${VTS_CONSTRUCTION_QUOTA:-66}"
# 8 * 66^(1/3) um: the bounded fixed-point construction envelope for at most
# sixty-six 8 um leaves. Spatial resolution is set separately below. The q=66
# confirmation observed a maximum nearest-Voronoi load of 60, and predicted
# diameters may only shrink after demand assignment.
EXPLICIT_TERMINAL_UM="${VTS_EXPLICIT_TERMINAL_UM:-32.32992016497752}"
TARGET_FINAL_TERMINALS="${VTS_TARGET_BRANCHES:-20000000}"
MIN_ROUTED_BRANCHES="${VTS_MIN_ROUTED_BRANCHES:-$(((TARGET_FINAL_TERMINALS + 16) / 17))}"
RUN_LABEL="${VTS_RUN_LABEL:-right_leg_grounded_8um_20m_everything_${STAMP}}"
OUT="${VTS_OUTPUT_DIR:-${WORK_ROOT}/output/${RUN_LABEL}}"
LOG_DIR="${VTS_LOG_DIR:-${WORK_ROOT}/logs}"
LOG="${VTS_LOG_PATH:-${LOG_DIR}/${RUN_LABEL}.log}"
PREFLIGHT_LOG="${VTS_PREFLIGHT_LOG_PATH:-${LOG_DIR}/${RUN_LABEL}.preflight.log}"

mkdir -p "${OUT}" "${LOG_DIR}"
cd "${REPO}"

SIMULATOR_SOURCE_SHA256="$(python3 -c '
import hashlib
import pathlib
import sys

root = pathlib.Path(sys.argv[1]).resolve()
paths = [root / "Project.toml", root / "Manifest.toml"]
for directory in ("src", "examples", "scripts"):
    paths.extend(
        path for path in (root / directory).rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix in {".jl", ".py", ".sh"}
    )
digest = hashlib.sha256()
for path in sorted(paths):
    relative = path.relative_to(root).as_posix().encode("utf-8")
    digest.update(relative)
    digest.update(b"\0")
    digest.update(path.read_bytes())
    digest.update(b"\0")
print(digest.hexdigest())
' "${REPO}")"

export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-/media/molloi-lab/2TB4/Artin/julia_depot}"
export JULIA_NUM_THREADS="${JULIA_NUM_THREADS:-16}"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VTS_CHECKPOINT_DIR="${VTS_CHECKPOINT_DIR:-${OUT}/checkpoints}"
export VTS_CHECKPOINT_INTERVAL_SECONDS="${VTS_CHECKPOINT_INTERVAL_SECONDS:-1800}"
export VTS_CHECKPOINT_KEEP="${VTS_CHECKPOINT_KEEP:-3}"
export VTS_WORK_ROOT="${WORK_ROOT}"
export VTS_INPUT_ROOT="${INPUT}"
export VTS_TERMINAL_UM="${TERMINAL_UM}"
export VTS_CONSTRUCTION_QUOTA="${CONSTRUCTION_QUOTA}"
export VTS_TARGET_BRANCHES="${TARGET_FINAL_TERMINALS}"
export VTS_MIN_ROUTED_BRANCHES="${MIN_ROUTED_BRANCHES}"

# Route the q=66 construction envelope at an independently declared spatial
# resolution, then partition the exact final demand set among routed terminals.
# The sixty-six-leaf Murray reserve is a hard upper bound; final group loads
# may be smaller, and compact diameters may only shrink during recomputation.
# The final streamed CSV, rather than the compact scaffold, is independently
# audited against the target mask before the launcher can succeed.
export VTS_BIOLOGY_FIRST="${VTS_BIOLOGY_FIRST:-false}"
export VTS_TARGET_BRANCH_COUNT_MODE="${VTS_TARGET_BRANCH_COUNT_MODE:-final_subdivision}"
export VTS_ALLOW_POST_GROWTH_SUBDIVISION="${VTS_ALLOW_POST_GROWTH_SUBDIVISION:-true}"
export VTS_TERMINAL_BED_MODE="${VTS_TERMINAL_BED_MODE:-false}"
export VTS_EXPLICIT_TERMINAL_UM="${EXPLICIT_TERMINAL_UM}"
export VTS_TERMINAL_BED_DIAMETER_UM="${VTS_TERMINAL_BED_DIAMETER_UM:-${TERMINAL_UM}}"

export VTS_XCAT_NRB_PATH="${VTS_XCAT_NRB_PATH:-${INPUT}/both_legs_1.nrb}"
export VTS_XCAT_VESSEL_SOURCE="${VTS_XCAT_VESSEL_SOURCE:-nrb}"
export VTS_ARTERIAL_SCAFFOLD_MODE="${VTS_ARTERIAL_SCAFFOLD_MODE:-connected}"
export VTS_ARTERIAL_SCAFFOLD_MAX_CONNECTOR_CM="${VTS_ARTERIAL_SCAFFOLD_MAX_CONNECTOR_CM:-0.5}"
export VTS_REQUIRE_SINGLE_ARTERIAL_COMPONENT="${VTS_REQUIRE_SINGLE_ARTERIAL_COMPONENT:-true}"
export VTS_NRB_DOMAIN_VOXEL_SPACING_CM="${VTS_NRB_DOMAIN_VOXEL_SPACING_CM:-0.1}"
export VTS_NRB_DOMAIN_SAMPLES="${VTS_NRB_DOMAIN_SAMPLES:-48,48}"
export VTS_ROUTE_DILATION_VOXELS="${VTS_ROUTE_DILATION_VOXELS:-0}"
export VTS_MAX_GRAPH_BLOCK_SIZE="${VTS_MAX_GRAPH_BLOCK_SIZE:-1}"
export VTS_MIN_GRAPH_LARGEST_COMPONENT_FRACTION="${VTS_MIN_GRAPH_LARGEST_COMPONENT_FRACTION:-0.95}"
export VTS_MAX_UNCLAIMED_TARGET_FRACTION="${VTS_MAX_UNCLAIMED_TARGET_FRACTION:-0.02}"
export VTS_EFFECTIVE_SUPPLY_RADIUS_CM="${VTS_EFFECTIVE_SUPPLY_RADIUS_CM:-auto}"
# The routed tree is an intermediate spatial scaffold. Its p95 gate uses the
# exact centered equal-volume cube quantile; the final streamed CSV retains the
# stricter equal-volume-sphere gate below.
export VTS_GROWTH_P95_BENCHMARK="${VTS_GROWTH_P95_BENCHMARK:-centered_cube}"

export VTS_TARGET_TISSUE_MODE="${VTS_TARGET_TISSUE_MODE:-soft}"
export VTS_TARGET_DEMAND_MODE="${VTS_TARGET_DEMAND_MODE:-uniform}"
export VTS_TARGET_DEMAND_PROFILE="${VTS_TARGET_DEMAND_PROFILE:-uniform_voxel_volume}"
case "${VTS_TARGET_DEMAND_PROFILE}" in
    uniform_voxel_volume)
        DEFAULT_TARGET_DEMAND_WEIGHTS="muscle=1.0,nonmuscle_soft=1.0"
        DEFAULT_TARGET_DEMAND_BASIS="uniform voxel-volume demand density; no tissue perfusion prior"
        ;;
    resting_metabolic_proxy)
        DEFAULT_TARGET_DEMAND_WEIGHTS="muscle=1.0,nonmuscle_soft=0.923076923"
        DEFAULT_TARGET_DEMAND_BASIS="resting metabolic-rate proxy; muscle=13 and aggregate nonmuscle soft=12 kcal/kg/day; not a direct perfusion law and does not resolve adipose separately"
        ;;
    explicit_user_prior)
        if [[ -z "${VTS_TARGET_DEMAND_WEIGHTS:-}" ]]; then
            echo "VTS_TARGET_DEMAND_PROFILE=explicit_user_prior requires VTS_TARGET_DEMAND_WEIGHTS" >&2
            exit 2
        fi
        DEFAULT_TARGET_DEMAND_WEIGHTS="${VTS_TARGET_DEMAND_WEIGHTS}"
        DEFAULT_TARGET_DEMAND_BASIS="explicit user-supplied relative demand density; provenance must be external to the code"
        ;;
    legacy_relative_prior)
        DEFAULT_TARGET_DEMAND_WEIGHTS="muscle=1.0,nonmuscle_soft=0.1"
        DEFAULT_TARGET_DEMAND_BASIS="legacy relative demand prior; muscle-dominant soft-target weighting retained for compatibility; not physiology-derived"
        ;;
    *)
        echo "Unknown VTS_TARGET_DEMAND_PROFILE=${VTS_TARGET_DEMAND_PROFILE}" >&2
        exit 2
        ;;
esac
export VTS_TARGET_DEMAND_WEIGHTS="${VTS_TARGET_DEMAND_WEIGHTS:-${DEFAULT_TARGET_DEMAND_WEIGHTS}}"
export VTS_TARGET_DEMAND_BASIS="${VTS_TARGET_DEMAND_BASIS:-${DEFAULT_TARGET_DEMAND_BASIS}}"
export VTS_TARGET_SAMPLING_METHOD="${VTS_TARGET_SAMPLING_METHOD:-bcc}"
export VTS_TARGET_ROI_BOUNDS_CM="${VTS_TARGET_ROI_BOUNDS_CM:-}"
export VTS_MAX_COVERAGE_POINTS="${VTS_MAX_COVERAGE_POINTS:-25000000}"
export VTS_COVERAGE_SAMPLE_COUNT="${VTS_COVERAGE_SAMPLE_COUNT:-}"

export VTS_DISTAL_MURRAY_GAMMA="${VTS_DISTAL_MURRAY_GAMMA:-3.0}"
# Use a piecewise diameter law: distal beds follow the Murray/Poiseuille cubic
# law, while conduit-scale capacity uses the right-leg predictor's explicit
# proximal exponent. The launch metadata records both exponents.
export VTS_PROXIMAL_MURRAY_GAMMA="${VTS_PROXIMAL_MURRAY_GAMMA:-2.0}"
export VTS_MURRAY_TRANSITION_UM="${VTS_MURRAY_TRANSITION_UM:-200.0}"
export VTS_SUBDIVISION_BRANCH_HALF_ANGLE_DEG="${VTS_SUBDIVISION_BRANCH_HALF_ANGLE_DEG:-murray}"
export VTS_SUBDIVISION_MODE="${VTS_SUBDIVISION_MODE:-demand_conditioned}"
export VTS_SUBDIVISION_LD_RATIO="${VTS_SUBDIVISION_LD_RATIO:-auto_equal_volume}"
export VTS_SUBDIVISION_MAX_LD_RATIO="${VTS_SUBDIVISION_MAX_LD_RATIO:-25.0}"
export VTS_SUBDIVISION_CLIP_BELOW_UM="${VTS_SUBDIVISION_CLIP_BELOW_UM:-0.0}"
export VTS_SUBDIVIDE_XCAT_TERMINALS="${VTS_SUBDIVIDE_XCAT_TERMINALS:-false}"

# FlowSim should use this full arterial CSV for the explicit 8um tree. The
# combined CSV with veins remains off by default to avoid feeding veins into an
# arterial flow solve.
export VTS_EXPORT_FULL_GEOMETRY_CSV="${VTS_EXPORT_FULL_GEOMETRY_CSV:-false}"
export VTS_EXPORT_FULL_ARTERIAL_CSV="${VTS_EXPORT_FULL_ARTERIAL_CSV:-true}"
export VTS_STREAM_SUBDIVISION_EXPORT="${VTS_STREAM_SUBDIVISION_EXPORT:-true}"
export VTS_STREAM_SUBDIVISION_CHUNK_ROWS="${VTS_STREAM_SUBDIVISION_CHUNK_ROWS:-1000000}"
export VTS_MIN_STREAMED_FINAL_LEAF_FRACTION="${VTS_MIN_STREAMED_FINAL_LEAF_FRACTION:-1.0}"
export VTS_FLOW_EXPLICIT_MIN_DIAMETER_UM="${VTS_FLOW_EXPLICIT_MIN_DIAMETER_UM:-8.0}"
export VTS_TOPOLOGY_AUDIT_MIN_DIAMETER_UM="${VTS_TOPOLOGY_AUDIT_MIN_DIAMETER_UM:-8.0}"
export VTS_TERMINAL_PATH_AUDIT_MAX_ROWS="${VTS_TERMINAL_PATH_AUDIT_MAX_ROWS:-1000000}"
export VTS_TERMINAL_PATH_AUDIT_INCLUDE_SEGMENTS="${VTS_TERMINAL_PATH_AUDIT_INCLUDE_SEGMENTS:-false}"
export VTS_WRITE_HEMODYNAMIC_CSV="${VTS_WRITE_HEMODYNAMIC_CSV:-true}"
export VTS_WRITE_TERMINAL_BED_CSV="${VTS_WRITE_TERMINAL_BED_CSV:-false}"
export VTS_WRITE_TOPOLOGY_AUDIT_CSV="${VTS_WRITE_TOPOLOGY_AUDIT_CSV:-true}"
export VTS_WRITE_TERMINAL_PATH_AUDIT_CSV="${VTS_WRITE_TERMINAL_PATH_AUDIT_CSV:-true}"
export VTS_WRITE_ROOT_TERRITORY_AUDIT_CSV="${VTS_WRITE_ROOT_TERRITORY_AUDIT_CSV:-true}"
export VTS_WRITE_DIAMETER_ORDER_AUDIT_CSV="${VTS_WRITE_DIAMETER_ORDER_AUDIT_CSV:-true}"
export VTS_TERMINAL_BIFURCATION_SPLIT_FRACTION="${VTS_TERMINAL_BIFURCATION_SPLIT_FRACTION:-0.5}"

# Uncalibrated combinations of resistance, path depth, and length are disabled
# in the reference model. They remain explicit opt-in sensitivity parameters.
export VTS_HYDRAULIC_COST_WEIGHT="${VTS_HYDRAULIC_COST_WEIGHT:-0.0}"
export VTS_HYDRAULIC_RANK_CANDIDATE_FACTOR="${VTS_HYDRAULIC_RANK_CANDIDATE_FACTOR:-0}"
export VTS_HYDRAULIC_EXISTING_PATH_WEIGHT="${VTS_HYDRAULIC_EXISTING_PATH_WEIGHT:-0.0}"
export VTS_PATH_LENGTH_COST_WEIGHT="${VTS_PATH_LENGTH_COST_WEIGHT:-0.0}"
export VTS_BRANCHPOINT_DEPTH_COST_WEIGHT="${VTS_BRANCHPOINT_DEPTH_COST_WEIGHT:-0.0}"
export VTS_MIN_HYDRAULIC_SCORE_CM="${VTS_MIN_HYDRAULIC_SCORE_CM:-0.0}"
export VTS_MAX_NEW_BRANCH_RESISTANCE_REL="${VTS_MAX_NEW_BRANCH_RESISTANCE_REL:-Inf}"
export VTS_MAX_TERMINAL_PATH_RESISTANCE_REL="${VTS_MAX_TERMINAL_PATH_RESISTANCE_REL:-Inf}"
export VTS_MAX_TERMINAL_PATH_LENGTH_CM="${VTS_MAX_TERMINAL_PATH_LENGTH_CM:-Inf}"
export VTS_MAX_BRANCHPOINT_GENERATION="${VTS_MAX_BRANCHPOINT_GENERATION:-9223372036854775807}"
export VTS_BLOOD_VISCOSITY_POISE="${VTS_BLOOD_VISCOSITY_POISE:-0.035}"
export VTS_ADAPTIVE_BRANCH_CAPS="${VTS_ADAPTIVE_BRANCH_CAPS:-false}"
export VTS_MIN_INITIAL_TERRITORY_FRACTION="${VTS_MIN_INITIAL_TERRITORY_FRACTION:-0.02}"
export VTS_MAX_INITIAL_TERRITORY_POINTS="${VTS_MAX_INITIAL_TERRITORY_POINTS:-8192}"
export VTS_MAINTAIN_INITIAL_TERRITORY_FLOOR="${VTS_MAINTAIN_INITIAL_TERRITORY_FLOOR:-true}"
export VTS_MAX_STALL_ROUNDS="${VTS_MAX_STALL_ROUNDS:-25}"
export VTS_STALL_WARMUP_ROUNDS="${VTS_STALL_WARMUP_ROUNDS:-25}"
export VTS_STALL_MIN_IMPROVEMENT_CM="${VTS_STALL_MIN_IMPROVEMENT_CM:-0.00001}"
export VTS_STALL_MIN_GAP_REDUCTION_FRACTION="${VTS_STALL_MIN_GAP_REDUCTION_FRACTION:-0.01}"
export VTS_REQUIRE_COVERAGE_GOAL="${VTS_REQUIRE_COVERAGE_GOAL:-true}"
export VTS_MAX_ROUTE_TORTUOSITY="${VTS_MAX_ROUTE_TORTUOSITY:-4.0}"
export VTS_ALLOW_POSTHOC_ROUTE_REPAIR="${VTS_ALLOW_POSTHOC_ROUTE_REPAIR:-false}"

FRONTIER_BATCH="${VTS_FRONTIER_BATCH:-4096}"
GRAPH_BLOCK_SIZE="${VTS_GRAPH_BLOCK_SIZE:-1}"
MIN_FRONTIER_SEPARATION_CM="${VTS_MIN_FRONTIER_SEPARATION_CM:-auto}"
MAX_SEGMENT_LENGTH_CM="${VTS_MAX_SEGMENT_LENGTH_CM:-0.05}"
GRAPH_NEIGHBORS="${VTS_GRAPH_NEIGHBORS:-26}"
MAX_PATH_NODES="${VTS_MAX_PATH_NODES:-48}"
export VTS_SMOOTH_PASSES="${VTS_SMOOTH_PASSES:-0}"
export VTS_SPLINE_DENSITY="${VTS_SPLINE_DENSITY:-1}"
GRAPH_JITTER_CM="${VTS_GRAPH_JITTER_CM:-0.0}"
export VTS_TURN_PENALTY="${VTS_TURN_PENALTY:-0.0}"
export VTS_ROUTE_SHELL_BALANCE_WEIGHT="${VTS_ROUTE_SHELL_BALANCE_WEIGHT:-0.0}"
export VTS_ANCHOR_SPLIT_RANGE="${VTS_ANCHOR_SPLIT_RANGE:-0.0,1.0}"
SNAP_TERMINAL_TO_TARGET="${VTS_SNAP_TERMINAL_TO_TARGET:-true}"
MAX_TERMINAL_SNAP_CM="${VTS_MAX_TERMINAL_SNAP_CM:-0.15}"
COVERAGE_MULTIPLIER="${VTS_COVERAGE_MULTIPLIER:-1.0}"
USE_INDEXED_ANCHOR="${VTS_USE_INDEXED_ANCHOR:-true}"
USE_ASTAR_ROUTING="${VTS_USE_ASTAR_ROUTING:-true}"
FRONTIER_CANDIDATE_FACTOR="${VTS_FRONTIER_CANDIDATE_FACTOR:-64}"
FIXED_VEIN_EXPORTS="${VTS_FIXED_VEIN_EXPORTS:-6}"
MAX_ANCHOR_GAP_CM="${VTS_MAX_ANCHOR_GAP_CM:-auto}"
GROWTH_ARTERY_SEEDS="${VTS_GROWTH_ARTERY_SEEDS:-0}"
GROWTH_ARTERY_MIN_LENGTH_CM="${VTS_GROWTH_ARTERY_MIN_LENGTH_CM:-3.0}"
FIXED_ARTERY_MIN_LENGTH_CM="${VTS_FIXED_ARTERY_MIN_LENGTH_CM:-3.0}"
FIXED_VEIN_MIN_LENGTH_CM="${VTS_FIXED_VEIN_MIN_LENGTH_CM:-8.0}"
FINAL_AUDIT_SAMPLES="${VTS_FINAL_AUDIT_SAMPLES:-200000}"
FINAL_AUDIT_CONFIDENCE="${VTS_FINAL_AUDIT_CONFIDENCE:-0.99}"
FINAL_AUDIT_MAX_P95_MM="${VTS_FINAL_AUDIT_MAX_P95_MM:-auto}"
FINAL_AUDIT_MAX_PRIMITIVE_MM="${VTS_FINAL_AUDIT_MAX_PRIMITIVE_MM:-1.0}"
CLEARANCE_AUDIT_WORKERS="${VTS_CLEARANCE_AUDIT_WORKERS:-16}"
CLEARANCE_AUDIT_BATCH_SIZE="${VTS_CLEARANCE_AUDIT_BATCH_SIZE:-10000}"
RUN_PREFLIGHT="${VTS_RUN_PREFLIGHT:-true}"

case "${RUN_PREFLIGHT}" in
    true|TRUE|1|yes|YES)
        /home/molloi-lab/.juliaup/bin/julia --project=. \
            scripts/right_leg_original_style_preflight.jl \
            > "${PREFLIGHT_LOG}" 2>&1
        ;;
    false|FALSE|0|no|NO)
        ;;
    *)
        echo "VTS_RUN_PREFLIGHT must be true or false, got ${RUN_PREFLIGHT}" >&2
        exit 2
        ;;
esac

{
    echo "run=right_leg_original_style_8um_full"
    echo "started=$(date --iso-8601=seconds)"
    echo "repo=${REPO}"
    echo "input=${INPUT}"
    echo "xcat_nrb_path=${VTS_XCAT_NRB_PATH}"
    echo "output=${OUT}"
    echo "log=${LOG}"
    echo "preflight_enabled=${RUN_PREFLIGHT}"
    echo "preflight_log=${PREFLIGHT_LOG}"
    echo "simulator_source_sha256=${SIMULATOR_SOURCE_SHA256}"
    echo "julia_version=$(/home/molloi-lab/.juliaup/bin/julia --version)"
    echo "python_version=$(python3 --version 2>&1)"
    echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
    echo "terminal_um=${TERMINAL_UM}"
    echo "construction_quota=${VTS_CONSTRUCTION_QUOTA}"
    echo "explicit_terminal_um=${VTS_EXPLICIT_TERMINAL_UM}"
    echo "target_final_terminals=${TARGET_FINAL_TERMINALS}"
    echo "minimum_routed_branches=${MIN_ROUTED_BRANCHES}"
    echo "target_branch_count_mode=${VTS_TARGET_BRANCH_COUNT_MODE}"
    echo "allow_post_growth_subdivision=${VTS_ALLOW_POST_GROWTH_SUBDIVISION}"
    echo "terminal_bed_mode=${VTS_TERMINAL_BED_MODE}"
    echo "arterial_scaffold_mode=${VTS_ARTERIAL_SCAFFOLD_MODE}"
    echo "arterial_scaffold_max_connector_cm=${VTS_ARTERIAL_SCAFFOLD_MAX_CONNECTOR_CM}"
    echo "require_single_arterial_component=${VTS_REQUIRE_SINGLE_ARTERIAL_COMPONENT}"
    echo "subdivision_ld_ratio=${VTS_SUBDIVISION_LD_RATIO}"
    echo "subdivision_mode=${VTS_SUBDIVISION_MODE}"
    echo "subdivision_max_ld_ratio=${VTS_SUBDIVISION_MAX_LD_RATIO}"
    echo "subdivision_clip_below_um=${VTS_SUBDIVISION_CLIP_BELOW_UM}"
    echo "export_full_arterial_csv=${VTS_EXPORT_FULL_ARTERIAL_CSV}"
    echo "full_arterial_csv_scope=complete_flow_geometry_including_streamed_subdivision"
    echo "stream_subdivision_export=${VTS_STREAM_SUBDIVISION_EXPORT}"
    echo "stream_subdivision_chunk_rows=${VTS_STREAM_SUBDIVISION_CHUNK_ROWS}"
    echo "min_streamed_final_leaf_fraction=${VTS_MIN_STREAMED_FINAL_LEAF_FRACTION}"
    echo "flow_explicit_min_diameter_um=${VTS_FLOW_EXPLICIT_MIN_DIAMETER_UM}"
    echo "write_hemodynamic_csv=${VTS_WRITE_HEMODYNAMIC_CSV}"
    echo "hemodynamic_csv_scope=compact_routed_scaffold_excludes_streamed_subdivision"
    echo "write_terminal_bed_csv=${VTS_WRITE_TERMINAL_BED_CSV}"
    echo "write_topology_audit_csv=${VTS_WRITE_TOPOLOGY_AUDIT_CSV}"
    echo "write_terminal_path_audit_csv=${VTS_WRITE_TERMINAL_PATH_AUDIT_CSV}"
    echo "write_root_territory_audit_csv=${VTS_WRITE_ROOT_TERRITORY_AUDIT_CSV}"
    echo "write_diameter_order_audit_csv=${VTS_WRITE_DIAMETER_ORDER_AUDIT_CSV}"
    echo "graph_block_size=${GRAPH_BLOCK_SIZE}"
    echo "smooth_passes=${VTS_SMOOTH_PASSES}"
    echo "spline_density=${VTS_SPLINE_DENSITY}"
    echo "graph_jitter_cm=${GRAPH_JITTER_CM}"
    echo "turn_penalty=${VTS_TURN_PENALTY}"
    echo "route_shell_balance_weight=${VTS_ROUTE_SHELL_BALANCE_WEIGHT}"
    echo "anchor_split_range=${VTS_ANCHOR_SPLIT_RANGE}"
    echo "terminal_bifurcation_split_fraction=${VTS_TERMINAL_BIFURCATION_SPLIT_FRACTION}"
    echo "frontier_batch=${FRONTIER_BATCH}"
    echo "coverage_multiplier=${COVERAGE_MULTIPLIER}"
    echo "coverage_sample_count=${VTS_COVERAGE_SAMPLE_COUNT}"
    echo "effective_supply_radius_cm=${VTS_EFFECTIVE_SUPPLY_RADIUS_CM}"
    echo "growth_p95_benchmark=${VTS_GROWTH_P95_BENCHMARK}"
    echo "target_tissue_mode=${VTS_TARGET_TISSUE_MODE}"
    echo "target_demand_mode=${VTS_TARGET_DEMAND_MODE}"
    echo "target_demand_profile=${VTS_TARGET_DEMAND_PROFILE}"
    echo "target_demand_weights=${VTS_TARGET_DEMAND_WEIGHTS}"
    echo "target_demand_basis=${VTS_TARGET_DEMAND_BASIS}"
    echo "target_sampling_method=${VTS_TARGET_SAMPLING_METHOD}"
    echo "target_roi_bounds_cm=${VTS_TARGET_ROI_BOUNDS_CM}"
    echo "max_coverage_points=${VTS_MAX_COVERAGE_POINTS}"
    echo "max_stall_rounds=${VTS_MAX_STALL_ROUNDS}"
    echo "stall_warmup_rounds=${VTS_STALL_WARMUP_ROUNDS}"
    echo "stall_min_improvement_cm=${VTS_STALL_MIN_IMPROVEMENT_CM}"
    echo "stall_min_gap_reduction_fraction=${VTS_STALL_MIN_GAP_REDUCTION_FRACTION}"
    echo "require_coverage_goal=${VTS_REQUIRE_COVERAGE_GOAL}"
    echo "maintain_initial_territory_floor=${VTS_MAINTAIN_INITIAL_TERRITORY_FLOOR}"
    echo "max_route_tortuosity=${VTS_MAX_ROUTE_TORTUOSITY}"
    echo "allow_posthoc_route_repair=${VTS_ALLOW_POSTHOC_ROUTE_REPAIR}"
    echo "distal_murray_gamma=${VTS_DISTAL_MURRAY_GAMMA}"
    echo "proximal_murray_gamma=${VTS_PROXIMAL_MURRAY_GAMMA}"
    echo "murray_transition_um=${VTS_MURRAY_TRANSITION_UM}"
    echo "subdivision_branch_half_angle_deg=${VTS_SUBDIVISION_BRANCH_HALF_ANGLE_DEG}"
    echo "hydraulic_cost_weight=${VTS_HYDRAULIC_COST_WEIGHT}"
    echo "hydraulic_rank_candidate_factor=${VTS_HYDRAULIC_RANK_CANDIDATE_FACTOR}"
    echo "hydraulic_existing_path_weight=${VTS_HYDRAULIC_EXISTING_PATH_WEIGHT}"
    echo "path_length_cost_weight=${VTS_PATH_LENGTH_COST_WEIGHT}"
    echo "branchpoint_depth_cost_weight=${VTS_BRANCHPOINT_DEPTH_COST_WEIGHT}"
    echo "max_terminal_path_length_cm=${VTS_MAX_TERMINAL_PATH_LENGTH_CM}"
    echo "max_branchpoint_generation=${VTS_MAX_BRANCHPOINT_GENERATION}"
    echo "checkpoint_dir=${VTS_CHECKPOINT_DIR}"
    echo "checkpoint_interval_seconds=${VTS_CHECKPOINT_INTERVAL_SECONDS}"
    echo "checkpoint_keep=${VTS_CHECKPOINT_KEEP}"
    echo "final_audit_samples=${FINAL_AUDIT_SAMPLES}"
    echo "final_audit_confidence=${FINAL_AUDIT_CONFIDENCE}"
    echo "final_audit_max_p95_mm=${FINAL_AUDIT_MAX_P95_MM}"
    echo "final_audit_max_primitive_mm=${FINAL_AUDIT_MAX_PRIMITIVE_MM}"
    echo "compact_clearance_audit=true"
    echo "cross_chunk_clearance_audit=true"
    echo "clearance_audit_workers=${CLEARANCE_AUDIT_WORKERS}"
    echo "clearance_audit_batch_size=${CLEARANCE_AUDIT_BATCH_SIZE}"
} > "${OUT}/run_metadata.txt"

/home/molloi-lab/.juliaup/bin/julia --project=. \
    examples/right_leg_xcat_50um_gpu.jl \
    "${TERMINAL_UM}" \
    "${OUT}" \
    "${VTS_XCAT_NRB_PATH}" \
    "${TARGET_FINAL_TERMINALS}" \
    "${FRONTIER_BATCH}" \
    "${GRAPH_BLOCK_SIZE}" \
    "${MIN_FRONTIER_SEPARATION_CM}" \
    "${MAX_SEGMENT_LENGTH_CM}" \
    "${GRAPH_NEIGHBORS}" \
    "${MAX_PATH_NODES}" \
    "${GRAPH_JITTER_CM}" \
    "${SNAP_TERMINAL_TO_TARGET}" \
    "${MAX_TERMINAL_SNAP_CM}" \
    "${COVERAGE_MULTIPLIER}" \
    "${USE_INDEXED_ANCHOR}" \
    "${USE_ASTAR_ROUTING}" \
    "${FRONTIER_CANDIDATE_FACTOR}" \
    "${FIXED_VEIN_EXPORTS}" \
    "${MAX_ANCHOR_GAP_CM}" \
    "${GROWTH_ARTERY_SEEDS}" \
    "${GROWTH_ARTERY_MIN_LENGTH_CM}" \
    "${FIXED_ARTERY_MIN_LENGTH_CM}" \
    "${FIXED_VEIN_MIN_LENGTH_CM}" \
    > "${LOG}" 2>&1

python3 scripts/audit_final_geometry_coverage.py "${OUT}" \
    --target-samples "${FINAL_AUDIT_SAMPLES}" \
    --confidence "${FINAL_AUDIT_CONFIDENCE}" \
    --expected-terminals "${TARGET_FINAL_TERMINALS}" \
    --max-p95-mm "${FINAL_AUDIT_MAX_P95_MM}" \
    --max-primitive-length-mm "${FINAL_AUDIT_MAX_PRIMITIVE_MM}" \
    --max-children 2 \
    --max-length-diameter-ratio "${VTS_SUBDIVISION_MAX_LD_RATIO}" \
    >> "${LOG}" 2>&1

mapfile -t ARTERIAL_CSV_CANDIDATES < <(
    find "${OUT}" -maxdepth 1 -type f \
        -name 'xcat_right_leg_corrected_*_arterial_segments.csv' -print
)
if [[ "${#ARTERIAL_CSV_CANDIDATES[@]}" -ne 1 ]]; then
    echo "Expected exactly one flow-facing arterial CSV, found ${#ARTERIAL_CSV_CANDIDATES[@]}" \
        >> "${LOG}"
    exit 2
fi
ARTERIAL_CSV="${ARTERIAL_CSV_CANDIDATES[0]}"

python3 scripts/audit_compact_tree_clearance.py "${ARTERIAL_CSV}" \
    --workers "${CLEARANCE_AUDIT_WORKERS}" \
    --batch-size "${CLEARANCE_AUDIT_BATCH_SIZE}" \
    --output-json "${OUT}/compact_tree_clearance_audit.json" \
    >> "${LOG}" 2>&1

python3 scripts/audit_cross_chunk_clearance.py "${ARTERIAL_CSV}" \
    --workers "${CLEARANCE_AUDIT_WORKERS}" \
    --batch-size "${CLEARANCE_AUDIT_BATCH_SIZE}" \
    --output-json "${OUT}/cross_chunk_clearance_audit.json" \
    >> "${LOG}" 2>&1

printf 'completed=%s\n' "$(date --iso-8601=seconds)" >> "${OUT}/run_metadata.txt"
