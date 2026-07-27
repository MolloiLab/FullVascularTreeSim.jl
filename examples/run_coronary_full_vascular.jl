"""
Directly construct coronary arterial and venous trees from fixed XCAT trunks.

Usage:
    julia --project=. --threads=auto examples/run_coronary_full_vascular.jl \
        [config.toml] [output_directory]

The run is fail-closed. It performs no terminal subdivision, relocation,
pruning, repair, or other post-construction geometry mutation.
"""

using CUDA
using Dates
using LinearAlgebra
using SHA
using StaticArrays
using TOML
using VascularTreeSim

const PROJECT_ROOT = dirname(@__DIR__)
const CONFIG_PATH = length(ARGS) >= 1 ? abspath(ARGS[1]) :
    joinpath(PROJECT_ROOT, "configs", "coronary_full_vascular.toml")
const OUTPUT_DIR = length(ARGS) >= 2 ? abspath(ARGS[2]) :
    joinpath(PROJECT_ROOT, "output", "coronary_full_vascular_" *
        Dates.format(Dates.now(), "yyyymmdd_HHMMSS"))
const RUN_STARTED_AT = Dates.now()
const RUN_STARTED_MONOTONIC = time()

function _file_sha256(path::AbstractString)
    return open(path, "r") do io
        bytes2hex(SHA.sha256(io))
    end
end

function _required_table(parsed, name)
    haskey(parsed, name) || error("configuration is missing [$(name)]")
    return parsed[name]
end

println("[full-vascular] config=$(CONFIG_PATH)")
parsed = TOML.parsefile(CONFIG_PATH)
config = load_organ_config(CONFIG_PATH)
full = _required_table(parsed, "full_vascular")
provenance = _required_table(parsed, "provenance")

config.terminal_diameter_cm == 8.0e-4 || error(
    "full coronary reference requires direct 8 um construction")
Bool(get(full, "equal_terminal_flow_required", false)) || error(
    "prospective Murray construction currently requires equal-flow beds")
String(get(full, "construction_order", "")) ==
    "arteries_then_veins_decreasing_demand" || error(
    "unsupported coupled construction order")

mapping_validated = Bool(get(
    full, "venous_xcat_identifier_mapping_validated", false))
ack_required = Bool(get(
    full, "require_provisional_venous_mapping_acknowledgement", true))
acknowledged = get(ENV,
    "VTS_ACKNOWLEDGE_PROVISIONAL_VENOUS_MAPPING", "0") == "1"
(mapping_validated || !ack_required || acknowledged) || error(
    "dias_cor_vein1/2 remain provisional identifiers. Inspect their geometry " *
    "and outlet relation first; then set " *
    "VTS_ACKNOWLEDGE_PROVISIONAL_VENOUS_MAPPING=1 for a labeled provisional run")

config.construction.gpu_mode === :required || error(
    "full vascular reference configuration must require CUDA")
CUDA.functional() || error("CUDA is required but no functional device is visible")
gpu_available() || error("VascularTreeSim CUDA extension did not initialize")

isfile(config.nrb_path) || error("XCAT NRB not found: $(config.nrb_path)")
observed_hash = _file_sha256(config.nrb_path)
expected_hash = lowercase(String(provenance["expected_nrb_sha256"]))
observed_hash == expected_hash || error(
    "XCAT NRB SHA-256 mismatch: expected $(expected_hash), got $(observed_hash)")

validation_evidence = nothing
if mapping_validated
    relative_evidence = String(get(full, "venous_validation_evidence", ""))
    isempty(relative_evidence) && error(
        "validated venous mapping requires full_vascular.venous_validation_evidence")
    work_root = dirname(dirname(config.nrb_path))
    evidence_path = isabspath(relative_evidence) ? relative_evidence :
        joinpath(work_root, "output", relative_evidence)
    isfile(evidence_path) || error(
        "venous validation evidence not found: $(evidence_path)")
    validation_evidence = TOML.parsefile(evidence_path)
    lowercase(String(validation_evidence["nrb_sha256"])) == observed_hash ||
        error("venous validation evidence belongs to a different XCAT NRB")
    String(validation_evidence["cardiac_phase"]) == "diastolic" ||
        error("venous validation evidence is not diastolic")
    String(validation_evidence["validated_input_role"]) ==
        "fixed_coronary_venous_surfaces" || error(
        "venous validation evidence did not accept the fixed venous role")
    Set(String.(validation_evidence["accepted_network_names"])) ==
        Set(["dias_cor_vein1", "dias_cor_vein2"]) || error(
        "venous validation evidence does not cover cor_vein1/2")
    println("[full-vascular] accepted venous evidence=$(evidence_path)")
end

surfaces = parse_xcat_nrb(config.nrb_path)
objects = xcat_object_dict(surfaces)
required_surfaces = unique(vcat(
    [config.outer_surface], config.cavity_surfaces,
    [config.reference_surface],
    [spec.root_anchor_surface for spec in config.vessel_trees],
    reduce(vcat, [spec.surface_names for spec in config.vessel_trees];
           init=String[])))
missing_surfaces = filter(name -> !haskey(objects, name), required_surfaces)
isempty(missing_surfaces) || error(
    "XCAT NRB is missing required surfaces: $(join(missing_surfaces, ", "))")

println("[full-vascular] building myocardial domain")
domain = build_voxel_shell_domain_floodfill(
    objects[config.outer_surface],
    [objects[name] for name in config.cavity_surfaces];
    coordinate_scale=config.coordinate_scale,
    voxel_spacing_cm=config.voxel_spacing_cm,
    outer_samples=config.outer_samples,
    cavity_samples=config.cavity_samples,
    dilation_radius=config.dilation_radius,
    tube_cavity_max_distance_cm=config.tube_cavity_max_distance_cm,
    coarse_seed_cm=config.coarse_seed_cm)

centerline_names = unique(vcat(
    [config.reference_surface],
    [spec.root_anchor_surface for spec in config.vessel_trees],
    reduce(vcat, [spec.surface_names for spec in config.vessel_trees];
           init=String[])))
centerlines = [xcat_centerline_from_surface(objects[name])
               for name in centerline_names]
xcat_trees = build_vessel_trees(centerlines, config)

growth_trees = Dict{String, GrowthTree}()
venous_outlet_audits = Dict{String, Any}()
spec_by_name = Dict(spec.name => spec for spec in config.vessel_trees)
for spec in config.vessel_trees
    haskey(xcat_trees, spec.name) || error(
        "fixed XCAT tree $(spec.name) could not be assembled")
    tree = growth_tree_from_xcat(
        spec.name, xcat_trees[spec.name];
        terminal_diameter_cm=config.terminal_diameter_cm,
        root_diameter_cm=spec.root_capacity_diameter_cm > 0.0 ?
            spec.root_capacity_diameter_cm : nothing,
        root_capacity_diameter_mode=spec.root_capacity_diameter_mode)
    if spec.role === :venous
        anchor_surface = objects[spec.root_anchor_surface]
        anchor_samples, _, _, _ = xcat_sample_surface(
            anchor_surface; n_u=96, n_v=72, orient_outward=false)
        best_distance_cm = Inf
        best_vertex = 0
        for vertex in eachindex(tree.vertices), raw_point in anchor_samples
            anchor_point_cm = config.coordinate_scale * raw_point
            distance_cm = norm(tree.vertices[vertex] - anchor_point_cm)
            distance_cm < best_distance_cm || continue
            best_distance_cm = distance_cm
            best_vertex = vertex
        end
        maximum_outlet_distance_cm = Float64(get(
            full, "venous_outlet_max_distance_cm", 0.05))
        best_distance_cm <= maximum_outlet_distance_cm || error(
            "venous network $(spec.name) has no fixed centerline point within " *
            "$(10 * maximum_outlet_distance_cm) mm of " *
            "$(spec.root_anchor_surface); observed $(10 * best_distance_cm) mm")
        reroot_fixed_tree!(tree, best_vertex)
        venous_outlet_audits[spec.name] = (
            root_vertex=best_vertex,
            root_point_cm=tree.vertices[best_vertex],
            distance_to_anchor_cm=best_distance_cm,
            anchor_surface=spec.root_anchor_surface,
        )
        println("[full-vascular] venous outlet network=$(spec.name) " *
                "root_vertex=$(best_vertex) distance_to_ra_mm=" *
                "$(round(10 * best_distance_cm; digits=4))")
    end
    growth_trees[spec.name] = tree
    assert_tree_topology!(tree)
end

# Retain only complete six-face tissue components reached by at least one fixed
# vessel point. Outside fixed points are reported by the component audit rather
# than silently projected into the myocardium.
fixed_points = reduce(vcat,
    [reduce(vcat, [reshape(collect(point), 1, 3) for point in tree.vertices])
     for tree in values(growth_trees)])
component_result = restrict_domain_to_seeded_components(
    domain, fixed_points; require_all_seeds_in_domain=false)
domain = component_result.domain
println("[full-vascular] domain_voxels=$(count(domain.mask)) " *
        "components=$(component_result.seeded_component_count) " *
        "outside_fixed_points=$(component_result.outside_seed_count)")

arteries = Dict{String, VascularNetwork}()
veins = Dict{String, VascularNetwork}()
for (name, tree) in growth_trees
    network = VascularNetwork(spec_by_name[name], tree)
    destination = network.role === :arterial ? arteries : veins
    destination[name] = network
end
isempty(arteries) && error("no fixed arterial networks were assembled")
isempty(veins) && error("no fixed venous networks were assembled")

fixed_obstacles = Tuple(growth_collision_obstacle(network)
    for network in vcat(collect(values(arteries)), collect(values(veins))))
bed_count = Int(full["bed_count"])
audit_count = Int(full["demand_quadrature_count"])
bed_count > 0 || error("full_vascular.bed_count must be positive")
audit_count > 0 || error(
    "full_vascular.demand_quadrature_count must be positive")

println("[full-vascular] planning $(bed_count) prescribed paired beds")
bed_candidate_multiplier = Float64(get(
    full, "bed_candidate_multiplier", 1.02))
bed_candidate_multiplier >= 1.0 && isfinite(bed_candidate_multiplier) ||
    error("full_vascular.bed_candidate_multiplier must be finite and at least one")
bed_candidate_count = max(bed_count,
    ceil(Int, bed_candidate_multiplier * bed_count))
bed_centers_cm = sample_domain_points(
    domain, bed_candidate_count; method=:bcc)
bed_plan = plan_perfusion_beds(
    domain, bed_centers_cm;
    arterial_terminal_diameter_cm=
        Float64(full["arterial_terminal_diameter_cm"]),
    venous_terminal_diameter_cm=
        Float64(full["venous_terminal_diameter_cm"]),
    minimum_exchange_gap_cm=Float64(full["minimum_exchange_gap_cm"]),
    angular_candidates=Int(full["bed_orientation_candidates"]),
    fixed_collision_obstacles=fixed_obstacles,
    reject_infeasible_candidates=true,
    maximum_accepted_beds=bed_count)
println("[full-vascular] accepted_beds=$(length(bed_plan.beds)) " *
        "candidate_pool=$(bed_plan.source_candidate_count) " *
        "rejected_candidates=$(bed_plan.rejected_candidate_count) " *
        "candidate_order=$(bed_plan.candidate_order_policy) " *
        "candidate_stride=$(bed_plan.candidate_order_stride)")

audit_method = Symbol(String(full["demand_sampling_method"]))
coverage_audit_points_cm = sample_domain_points(
    domain, audit_count; method=audit_method)
graph_block_size = config.graph_stride
graph_block_size > 0 || error(
    "direct full-vascular construction requires a positive graph_stride")
graph_points_cm = coverage_target_points_blockwise(
    domain; block_size=graph_block_size)

function partition_weights(networks)
    return Dict(name => network.tree.root_diameter_cm
                for (name, network) in networks)
end

mkpath(OUTPUT_DIR)
checkpoint_root = joinpath(OUTPUT_DIR, "checkpoints")
route_graph_cache = joinpath(OUTPUT_DIR, "route_graph.jls")
println("[full-vascular] constructing arteries then veins; gpu=true")
construction_started_at = time()
result = grow_coupled_vascular_networks!(
    arteries, veins, domain;
    bed_plan=bed_plan,
    graph_points_cm=graph_points_cm,
    coverage_audit_points_cm=coverage_audit_points_cm,
    arterial_weights=partition_weights(arteries),
    venous_weights=partition_weights(veins),
    graph_neighbors=config.graph_neighbors,
    route_shell_balance_weight=config.route_shell_balance_weight,
    gamma=config.murray_gamma,
    proximal_gamma=config.proximal_murray_gamma,
    murray_transition_diameter_cm=config.murray_transition_diameter_cm,
    max_segment_length_cm=config.max_segment_length_cm,
    max_path_nodes=config.max_path_nodes,
    smooth_passes=config.smooth_passes,
    spline_density=config.spline_density,
    target_p95_distance_cm=config.target_p95_distance_cm,
    target_max_distance_cm=config.target_max_distance_cm,
    max_anchor_gap_cm=config.construction.max_anchor_gap_cm,
    max_terminal_snap_cm=config.construction.max_terminal_snap_cm,
    use_gpu=true,
    gpu_device_count=config.construction.gpu_device_count,
    speculative_batch_size=config.construction.speculative_batch_size,
    gpu_collision_min_pairs=config.construction.gpu_collision_min_pairs,
    root_anchor_candidate_count=config.construction.anchor_candidate_count,
    bifurcation_search_hops=Int(get(
        full, "bifurcation_search_hops", 4)),
    bifurcation_candidate_count=Int(get(
        full, "bifurcation_candidate_count", 64)),
    route_graph_require_six_face_connectivity=Bool(get(
        full, "route_graph_require_six_face_connectivity", true)),
    route_graph_connectivity_block_size=graph_block_size,
    route_graph_cache_path=route_graph_cache,
    checkpoint_root=checkpoint_root,
    checkpoint_interval_seconds=Float64(
        full["checkpoint_interval_seconds"]),
    checkpoint_keep=Int(full["checkpoint_keep"]))
construction_seconds = time() - construction_started_at

networks = vcat(
    [arteries[name] for name in sort(collect(keys(arteries)))],
    [veins[name] for name in sort(collect(keys(veins)))])
network_csv = write_full_vascular_csv(
    joinpath(OUTPUT_DIR, "full_vascular_segments.csv"), networks)
bed_csv = write_perfusion_bed_csv(
    joinpath(OUTPUT_DIR, "perfusion_beds.csv"), result.beds)

viewer_path = ""
if Bool(get(full, "write_viewer", false))
    viewer_stats = Dict{String, NamedTuple}()
    for network in networks
        viewer_stats[network.name] =
            result.network_results[network.name].stats["__global__"]
    end
    color_map = Dict(spec.name => spec.color for spec in config.vessel_trees)
    viewer_path = growth_viewer_html(
        joinpath(OUTPUT_DIR, "index.html"), domain, growth_trees,
        viewer_stats, color_map;
        domain_stride=Int(get(full, "viewer_domain_stride", 8)))
end

network_metrics = Dict{String, Any}()
for network in networks
    network_result = result.network_results[network.name]
    global_stats = network_result.stats["__global__"]
    network_metrics[network.name] = Dict{String, Any}(
        "role" => String(network.role),
        "assigned_beds" => length(network_result.bed_indices),
        "construction_seconds" => network_result.construction_seconds,
        "segments" => length(network.tree.segment_start),
        "predicted_terminals" => global_stats.predicted_terminal_count,
        "coverage_p50_cm" => global_stats.p50,
        "coverage_p95_cm" => global_stats.p95,
        "coverage_max_cm" => global_stats.max,
        "coverage_goal_reached" => global_stats.coverage_goal_reached,
        "construction_batches" => global_stats.planned_construction_batches,
        "preparation_workers" => global_stats.planned_preparation_workers,
        "gpu_device_count" => global_stats.planned_gpu_device_count,
        "conflict_deferrals" => global_stats.planned_conflict_deferrals,
        "revalidation_deferrals" =>
            global_stats.planned_revalidation_deferrals,
        "gpu_collision_queries" => global_stats.gpu_collision_queries,
        "gpu_collision_pairs" => global_stats.gpu_collision_pairs,
        "gpu_collision_seconds" => global_stats.gpu_collision_seconds,
        "prepare_seconds" => global_stats.growth_prepare_seconds,
        "conflict_seconds" => global_stats.growth_conflict_seconds,
        "commit_seconds" => global_stats.growth_commit_seconds,
    )
end

manifest = Dict{String, Any}(
    "schema_version" => 1,
    "started_at" => string(RUN_STARTED_AT),
    "created_at" => string(Dates.now()),
    "model" => "direct_coupled_coronary_arterial_venous_construction",
    "nrb_path" => config.nrb_path,
    "nrb_sha256" => observed_hash,
    "venous_mapping_validated" => mapping_validated,
    "venous_validation_evidence" => String(get(
        full, "venous_validation_evidence", "")),
    "provisional_venous_mapping_acknowledged" => acknowledged,
    "terminal_diameter_cm" => config.terminal_diameter_cm,
    "bed_count" => length(result.beds),
    "bed_candidate_count" => bed_plan.source_candidate_count,
    "rejected_bed_candidate_count" => bed_plan.rejected_candidate_count,
    "coverage_audit_count" => size(coverage_audit_points_cm, 1),
    "construction_order" => String(result.construction_order),
    "gpu_screening_requested" => result.gpu_screening_requested,
    "gpu_device_count" => config.construction.gpu_device_count,
    "speculative_batch_size" =>
        config.construction.speculative_batch_size,
    "post_construction_geometry_modification" => false,
    "construction_seconds" => construction_seconds,
    "runner_elapsed_seconds" => time() - RUN_STARTED_MONOTONIC,
    "network_metrics" => network_metrics,
    "network_csv" => network_csv,
    "perfusion_bed_csv" => bed_csv,
    "viewer_html" => viewer_path,
    "venous_outlet_distance_mm" => Dict(
        name => 10 * audit.distance_to_anchor_cm
        for (name, audit) in venous_outlet_audits),
    "network_segment_counts" => Dict(
        network.name => length(network.tree.segment_start)
        for network in networks),
)
open(joinpath(OUTPUT_DIR, "run_manifest.toml"), "w") do io
    TOML.print(io, manifest; sorted=true)
end
println("[full-vascular] complete output=$(OUTPUT_DIR)")
