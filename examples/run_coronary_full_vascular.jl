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

function _source_contract_hashes(project_root::AbstractString)
    relative_paths = String["Project.toml", "Manifest.toml",
                            "examples/run_coronary_full_vascular.jl"]
    for directory in ("src", "ext")
        for (root, _, files) in walkdir(joinpath(project_root, directory))
            for file in files
                endswith(file, ".jl") || continue
                push!(relative_paths, relpath(joinpath(root, file), project_root))
            end
        end
    end
    sort!(unique!(relative_paths))
    hashes = Dict{String, String}()
    for relative_path in relative_paths
        path = joinpath(project_root, relative_path)
        isfile(path) || error(
            "source-contract file disappeared: $(relative_path)")
        hashes[relative_path] = _file_sha256(path)
    end
    return hashes
end

function _source_contract_digest(hashes::Dict{String, String})
    canonical = join(
        [path * "=" * hashes[path] for path in sort!(collect(keys(hashes)))],
        '\n')
    return bytes2hex(SHA.sha256(Vector{UInt8}(codeunits(canonical))))
end

function _write_or_validate_input_snapshot(
        source::AbstractString, destination::AbstractString)
    source_hash = _file_sha256(source)
    if isfile(destination)
        _file_sha256(destination) == source_hash || error(
            "output directory contains a different input_config.toml; " *
            "resume is fail-closed")
    else
        cp(source, destination; force=false)
    end
    return source_hash
end

_toml_ready(value::NamedTuple) = Dict(
    String(key) => _toml_ready(field) for (key, field) in pairs(value))
_toml_ready(value::AbstractDict) = Dict(
    string(key) => _toml_ready(field) for (key, field) in pairs(value))
_toml_ready(value::AbstractVector) = [_toml_ready(field) for field in value]
_toml_ready(value::Tuple) = [_toml_ready(field) for field in value]
_toml_ready(value::Symbol) = String(value)
_toml_ready(value) = value

function _required_table(parsed, name)
    haskey(parsed, name) || error("configuration is missing [$(name)]")
    return parsed[name]
end

println("[full-vascular] config=$(CONFIG_PATH)")
parsed = TOML.parsefile(CONFIG_PATH)
config = load_organ_config(CONFIG_PATH)
full = _required_table(parsed, "full_vascular")
microvascular = _required_table(parsed, "microvascular")
provenance = _required_table(parsed, "provenance")

microvascular_parameters = MicrovascularExchangeParameters(
    capillary_diameter_cm=Float64(
        microvascular["capillary_diameter_cm"]),
    capillary_segment_length_cm=Float64(
        microvascular["capillary_segment_length_cm"]),
    functional_path_length_cm=Float64(
        microvascular["functional_path_length_cm"]),
    cross_connection_spacing_cm=Float64(
        microvascular["cross_connection_spacing_cm"]),
    capillary_length_density_cm_per_cm3=Float64(
        microvascular["capillary_length_density_cm_per_cm3"]),
    plasma_viscosity_pa_s=Float64(
        microvascular["plasma_viscosity_pa_s"]),
    discharge_hematocrit=Float64(
        microvascular["discharge_hematocrit"]),
    myocardial_density_g_per_cm3=Float64(get(
        microvascular, "myocardial_density_g_per_cm3", 1.055)),
    resting_perfusion_ml_min_g=Float64(get(
        microvascular, "resting_perfusion_ml_min_g", 0.8)),
    aortic_root_pressure_mmhg=Float64(get(
        microvascular, "aortic_root_pressure_mmhg", 95.0)),
    arterial_interface_pressure_mmhg=Float64(get(
        microvascular, "arterial_interface_pressure_mmhg", 32.0)),
    venous_interface_pressure_mmhg=Float64(get(
        microvascular, "venous_interface_pressure_mmhg", 18.0)),
    right_atrial_pressure_mmhg=Float64(get(
        microvascular, "right_atrial_pressure_mmhg", 5.0)),
    reference_capillary_transit_time_s=Float64(get(
        microvascular, "reference_capillary_transit_time_s", 1.21)),
    arteriolar_resistance_fraction=Float64(get(
        microvascular, "arteriolar_resistance_fraction", 0.60)),
    capillary_resistance_fraction=Float64(get(
        microvascular, "capillary_resistance_fraction", 0.30)),
    venular_resistance_fraction=Float64(get(
        microvascular, "venular_resistance_fraction", 0.10)),
    provenance=String(microvascular["provenance"]),
)

config.terminal_diameter_cm == 8.0e-4 || error(
    "full coronary reference requires an 8 um implicit microvascular scale")
Bool(get(full, "equal_terminal_flow_required", false)) || error(
    "prospective Murray construction currently requires equal-flow beds")
String(get(full, "construction_order", "")) ==
    "arteries_then_veins_decreasing_demand" || error(
    "unsupported coupled construction order")
fixed_segment_flow_policy = Symbol(lowercase(String(get(
    full, "fixed_segment_flow_policy", "hard_murray_capacity"))))
fixed_segment_flow_policy in
    (:hard_murray_capacity, :measured_resistance) || error(
    "full_vascular.fixed_segment_flow_policy must be " *
    "hard_murray_capacity or measured_resistance")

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

cuda_devices = collect(CUDA.devices())
length(cuda_devices) == config.construction.gpu_device_count || error(
    "the run must expose exactly $(config.construction.gpu_device_count) " *
    "approved CUDA devices; observed $(length(cuda_devices))")
config.construction.gpu_device_count == 1 || error(
    "current shared-host policy permits exactly one GPU")
get(ENV, "CUDA_DEVICE_ORDER", "") == "PCI_BUS_ID" || error(
    "CUDA_DEVICE_ORDER=PCI_BUS_ID is required for stable NVML/CUDA mapping")
physical_gpu = strip(get(ENV, "VTS_PHYSICAL_GPUS", ""))
occursin(r"^[0-9]+$", physical_gpu) || error(
    "VTS_PHYSICAL_GPUS must name exactly one checked physical GPU index")
strip(get(ENV, "CUDA_VISIBLE_DEVICES", "")) == physical_gpu || error(
    "CUDA_VISIBLE_DEVICES must equal the checked VTS_PHYSICAL_GPUS index")
expected_gpu_uuid = lowercase(replace(strip(get(
    ENV, "VTS_EXPECTED_GPU_UUID", "")), r"^GPU-"i => ""))
isempty(expected_gpu_uuid) && error(
    "VTS_EXPECTED_GPU_UUID must record the adjacent NVML preflight UUID")
observed_gpu_uuid = lowercase(string(CUDA.uuid(only(cuda_devices))))
observed_gpu_uuid == expected_gpu_uuid || error(
    "visible CUDA UUID $(observed_gpu_uuid) does not match the checked NVML " *
    "UUID $(expected_gpu_uuid)")
cuda_inventory = [Dict{String, Any}(
    "visible_ordinal" => position - 1,
    "uuid" => string(CUDA.uuid(device)),
    "name" => CUDA.name(device),
    "total_memory_bytes" => Int(CUDA.totalmem(device)))
    for (position, device) in enumerate(cuda_devices)]

mkpath(OUTPUT_DIR)
run_stamp = Dates.format(RUN_STARTED_AT, "yyyymmdd_HHMMSS")
run_process_path = joinpath(
    OUTPUT_DIR,
    "run_process_$(run_stamp)_" *
    "pid$(getpid()).toml")
visible_cuda_devices = get(ENV, "CUDA_VISIBLE_DEVICES", "unset")
run_process = Dict{String, Any}(
    "pid" => getpid(),
    "started_at" => string(RUN_STARTED_AT),
    "config_path" => CONFIG_PATH,
    "output_directory" => OUTPUT_DIR,
    "cuda_visible_devices" => visible_cuda_devices,
    "physical_gpu" => parse(Int, physical_gpu),
    "gpu_uuid" => observed_gpu_uuid,
    "julia_num_threads" => Threads.nthreads(),
)
isfile(run_process_path) && error(
    "refusing to overwrite process record $(run_process_path)")
open(run_process_path, "w") do io
    TOML.print(io, run_process; sorted=true)
end
println("[full-vascular] pid=$(getpid()) " *
        "cuda_visible=$(visible_cuda_devices) " *
        "output=$(OUTPUT_DIR)")
input_config_snapshot = joinpath(OUTPUT_DIR, "input_config.toml")
input_config_sha256 = _write_or_validate_input_snapshot(
    CONFIG_PATH, input_config_snapshot)
source_contract_hashes = _source_contract_hashes(PROJECT_ROOT)
source_contract_sha256 = _source_contract_digest(source_contract_hashes)
source_contract_path = joinpath(OUTPUT_DIR, "source_contract.toml")
source_contract = Dict{String, Any}(
    "schema_version" => 1,
    "aggregate_sha256" => source_contract_sha256,
    "files" => source_contract_hashes)
if isfile(source_contract_path)
    TOML.parsefile(source_contract_path) == source_contract || error(
        "output directory was created by a different source contract; " *
        "resume is fail-closed")
else
    open(source_contract_path, "w") do io
        TOML.print(io, source_contract; sorted=true)
    end
end
println("[full-vascular] config_sha256=$(input_config_sha256) " *
        "source_contract_sha256=$(source_contract_sha256) " *
        "cuda_visible=$(get(ENV, "CUDA_VISIBLE_DEVICES", "unset"))")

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

myocardial_volume_cm3 = domain_volume_cm3(domain)
interface_mode = Symbol(lowercase(String(get(
    full, "terminal_interface_mode", "direct_microscopic"))))
implicit_arteriolar_diameter_cm = Float64(get(
    full, "implicit_arteriolar_diameter_cm",
    full["arterial_terminal_diameter_cm"]))
implicit_venular_diameter_cm = Float64(get(
    full, "implicit_venular_diameter_cm",
    full["venous_terminal_diameter_cm"]))
arterial_names_for_capacity = sort!(collect(keys(arteries)))
venous_names_for_capacity = sort!(collect(keys(veins)))
interface = calibrate_resolved_microvascular_interface(
    [arteries[name].tree.root_diameter_cm
     for name in arterial_names_for_capacity],
    [veins[name].tree.root_diameter_cm
     for name in venous_names_for_capacity];
    bed_count=bed_count,
    tissue_volume_cm3=myocardial_volume_cm3,
    parameters=microvascular_parameters,
    gamma=config.murray_gamma,
    implicit_arteriolar_diameter_cm=implicit_arteriolar_diameter_cm,
    implicit_venular_diameter_cm=implicit_venular_diameter_cm,
    mode=interface_mode,
    maximum_relative_mismatch=Float64(get(
        full, "root_morphometry_maximum_relative_mismatch", 0.15)))
if interface_mode === :murray_morphometry_bundle
    assert_resolved_microvascular_interface!(interface)
end
for network in values(arteries)
    set_fixed_tree_terminal_diameter!(network.tree,
        interface.resolved_arterial_terminal_diameter_cm)
end
for network in values(veins)
    set_fixed_tree_terminal_diameter!(network.tree,
        interface.resolved_venous_terminal_diameter_cm)
end
println("[full-vascular-interface] mode=$(interface.mode) " *
        "resolved_arterial_um=$(round(1.0e4 * interface.resolved_arterial_terminal_diameter_cm; digits=4)) " *
        "resolved_venous_um=$(round(1.0e4 * interface.resolved_venous_terminal_diameter_cm; digits=4)) " *
        "morphometric_bundle_um=$(round(1.0e4 * interface.morphometric_equivalent_bundle_diameter_cm; digits=4)) " *
        "arterial_quotas=$(Dict(arterial_names_for_capacity[index] => interface.arterial_root_bed_quotas[index] for index in eachindex(arterial_names_for_capacity))) " *
        "capillary_paths_per_bed=$(round(interface.morphometric_capillary_paths_per_bed; digits=4)) " *
        "consistent=$(interface.capacity_morphometry_consistent)")
flush(stdout)

println("[full-vascular] planning $(bed_count) prescribed paired beds")
bed_candidate_multiplier = Float64(get(
    full, "bed_candidate_multiplier", 1.02))
bed_candidate_multiplier >= 1.0 && isfinite(bed_candidate_multiplier) ||
    error("full_vascular.bed_candidate_multiplier must be finite and at least one")
bed_candidate_count = max(bed_count,
    ceil(Int, bed_candidate_multiplier * bed_count))
bed_sampling = sample_domain_points(
    domain, bed_candidate_count; method=:bcc,
    use_gpu=true,
    gpu_device_count=config.construction.gpu_device_count,
    return_audit=true)
bed_centers_cm = bed_sampling.points
bed_sampling.audit.minimum_site_separation_cm === nothing && error(
    "production BCC bed sampling did not return its separation certificate")
bed_plan = plan_perfusion_beds(
    domain, bed_centers_cm;
    arterial_terminal_diameter_cm=
        interface.resolved_arterial_terminal_diameter_cm,
    venous_terminal_diameter_cm=
        interface.resolved_venous_terminal_diameter_cm,
    minimum_exchange_gap_cm=Float64(full["minimum_exchange_gap_cm"]),
    angular_candidates=Int(full["bed_orientation_candidates"]),
    fixed_collision_obstacles=fixed_obstacles,
    reject_infeasible_candidates=true,
    maximum_accepted_beds=bed_count,
    use_gpu=true,
    gpu_device_count=config.construction.gpu_device_count,
    center_minimum_separation_cm=
        bed_sampling.audit.minimum_site_separation_cm)
println("[full-vascular] accepted_beds=$(length(bed_plan.beds)) " *
        "candidate_pool=$(bed_plan.source_candidate_count) " *
        "rejected_candidates=$(bed_plan.rejected_candidate_count) " *
        "candidate_order=$(bed_plan.candidate_order_policy) " *
        "candidate_stride=$(bed_plan.candidate_order_stride) " *
        "planner=$(bed_plan.candidate_planning_audit.backend) " *
        "gpu_certified=$(bed_plan.candidate_planning_audit.gpu_certified_candidates) " *
        "cpu_rechecked=$(bed_plan.candidate_planning_audit.cpu_rechecked_candidates) " *
        "separation_audit=$(bed_plan.site_separation_audit_method)")

audit_method = Symbol(String(full["demand_sampling_method"]))
coverage_audit_points_cm = sample_domain_points(
    domain, audit_count; method=audit_method,
    use_gpu=audit_method === :bcc,
    gpu_device_count=config.construction.gpu_device_count)
graph_block_size = config.graph_stride
graph_block_size > 0 || error(
    "direct full-vascular construction requires a positive graph_stride")
graph_points_cm = coverage_target_points_blockwise(
    domain; block_size=graph_block_size)
anchor_gap_contract =
    VascularTreeSim._construction_anchor_gap_contract(config)
println("[full-vascular] XCAT entry physical_limit_mm=" *
        "$(10 * anchor_gap_contract.physical_limit_cm) " *
        "discretization_margin=" *
        "$(anchor_gap_contract.mode) " *
        "discretization_margin_mm=" *
        "$(10 * anchor_gap_contract.discretization_margin_cm) " *
        "effective_limit_mm=" *
        "$(10 * anchor_gap_contract.effective_limit_cm)")

function partition_weights(networks)
    return Dict(name => network.tree.root_diameter_cm
                for (name, network) in networks)
end

checkpoint_root = joinpath(OUTPUT_DIR, "checkpoints")
route_graph_cache = joinpath(OUTPUT_DIR, "route_graph.jls")
descendant_construction_backend = Symbol(lowercase(String(get(
    full, "descendant_construction_backend", "serial_speculative"))))
global_reroute_wave_limit = Int(get(
    full, "global_reroute_wave_limit", 64))
root_ingress_portals_per_anchor = Int(get(
    full, "root_ingress_portals_per_anchor", 4))
root_ingress_portals_per_anchor >= 1 || error(
    "full_vascular.root_ingress_portals_per_anchor must be positive")
root_assignment_maximum_relative_gap_ppm = Int(get(
    full, "root_assignment_maximum_relative_gap_ppm", 0))
root_assignment_neighborhood_passes = Int(get(
    full, "root_assignment_neighborhood_passes", 2))
root_assignment_neighborhood_node_limit = Int(get(
    full, "root_assignment_neighborhood_node_limit", 65_536))
root_assignment_global_node_limit = Int(get(
    full, "root_assignment_global_node_limit", 500_000))
root_assignment_maximum_relative_gap_ppm >= 0 || error(
    "full_vascular.root_assignment_maximum_relative_gap_ppm must be " *
    "nonnegative")
root_assignment_neighborhood_passes >= 0 || error(
    "full_vascular.root_assignment_neighborhood_passes must be nonnegative")
root_assignment_neighborhood_node_limit >= 1 || error(
    "full_vascular.root_assignment_neighborhood_node_limit must be positive")
root_assignment_global_node_limit >= 1 || error(
    "full_vascular.root_assignment_global_node_limit must be positive")
root_exit_certificate_mode =
    VascularTreeSim._planned_root_exit_certificate_mode(
        descendant_construction_backend)
println("[full-vascular] constructing arteries then veins; gpu=true " *
        "descendant_backend=$(descendant_construction_backend) " *
        "root_exit_certificate=$(root_exit_certificate_mode) " *
        "root_ingress_portals_per_anchor=$(root_ingress_portals_per_anchor) " *
        "root_objective_gap_ppm=" *
        "$(root_assignment_maximum_relative_gap_ppm)")
construction_started_at = time()
result = grow_coupled_vascular_networks!(
    arteries, veins, domain;
    bed_plan=bed_plan,
    graph_points_cm=graph_points_cm,
    coverage_audit_points_cm=coverage_audit_points_cm,
    arterial_weights=partition_weights(arteries),
    venous_weights=partition_weights(veins),
    arterial_target_counts=interface.resolution_consistent ?
        interface.arterial_root_bed_quotas : nothing,
    venous_target_counts=interface.resolution_consistent ?
        interface.venous_root_bed_quotas : nothing,
    use_gpu_for_partition=Bool(get(
        full, "gpu_capacity_partition", interface.resolution_consistent)),
    partition_gpu_device_count=config.construction.gpu_device_count,
    graph_neighbors=config.graph_neighbors,
    route_shell_balance_weight=config.route_shell_balance_weight,
    gamma=config.murray_gamma,
    proximal_gamma=config.proximal_murray_gamma,
    murray_transition_diameter_cm=config.murray_transition_diameter_cm,
    max_segment_length_cm=config.max_segment_length_cm,
    max_path_nodes=config.max_path_nodes,
    smooth_passes=config.smooth_passes,
    spline_density=config.spline_density,
    self_clearance_conflict_state_limit=Int(get(
        full, "self_clearance_conflict_state_limit", 256)),
    target_p95_distance_cm=config.target_p95_distance_cm,
    target_max_distance_cm=config.target_max_distance_cm,
    max_anchor_gap_cm=anchor_gap_contract.effective_limit_cm,
    max_terminal_snap_cm=config.construction.max_terminal_snap_cm,
    use_gpu=true,
    gpu_device_count=config.construction.gpu_device_count,
    speculative_batch_size=config.construction.speculative_batch_size,
    route_worker_count=config.construction.route_worker_count,
    route_workspace_memory_budget_mb=
        config.construction.route_workspace_memory_budget_mb,
    hierarchy_partition_method=
        config.construction.hierarchy_partition_method,
    descendant_construction_backend=descendant_construction_backend,
    global_reroute_wave_limit=global_reroute_wave_limit,
    gpu_collision_min_pairs=config.construction.gpu_collision_min_pairs,
    root_anchor_candidate_count=config.construction.anchor_candidate_count,
    root_ingress_portals_per_anchor=root_ingress_portals_per_anchor,
    root_assignment_maximum_relative_gap_ppm=
        root_assignment_maximum_relative_gap_ppm,
    root_assignment_neighborhood_passes=
        root_assignment_neighborhood_passes,
    root_assignment_neighborhood_node_limit=
        root_assignment_neighborhood_node_limit,
    root_assignment_global_node_limit=
        root_assignment_global_node_limit,
    bifurcation_search_hops=Int(get(
        full, "bifurcation_search_hops", 4)),
    bifurcation_candidate_count=Int(get(
        full, "bifurcation_candidate_count", 64)),
    fixed_segment_flow_policy=fixed_segment_flow_policy,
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

exchanges = build_microvascular_exchanges(
    networks, result.beds;
    tissue_volume_cm3=myocardial_volume_cm3,
    parameters=microvascular_parameters)
hemodynamic_calibration = calibrate_closed_loop_reference_hemodynamics(
    networks, exchanges;
    parameters=microvascular_parameters,
    maximum_quantile_sample_count=Int(get(
        full, "morphometry_maximum_quantile_sample_count", 250_000)),
    sample_seed=Int(get(full, "morphometry_sample_seed", 20260728)))
hemodynamic_audit_path = joinpath(
    OUTPUT_DIR, "reference_hemodynamic_audit.toml")
open(hemodynamic_audit_path, "w") do io
    TOML.print(io, Dict{String, Any}(
        "schema_version" => 1,
        "status" => hemodynamic_calibration.audit.valid ?
            "accepted" : "rejected",
        "audit" => _toml_ready(hemodynamic_calibration.audit)); sorted=true)
end
hemodynamic_calibration.audit.valid || error(
    "reference-flow pressure/laminar audit failed; inspect " *
    hemodynamic_audit_path)
exchanges = hemodynamic_calibration.exchanges
println("[full-vascular-hemodynamics] total_pressure_drop_mmhg=" *
        "$(hemodynamic_calibration.audit.total_boundary_pressure_drop_mmhg) " *
        "minimum_exchange_drop_mmhg=" *
        "$(round(hemodynamic_calibration.audit.minimum_exchange_pressure_drop_mmhg; digits=4)) " *
        "balance_residual_pa=" *
        "$(hemodynamic_calibration.audit.maximum_pressure_balance_residual_pa)")
reference_coronary_flow_ml_min =
    sum(exchange.reference_flow_m3_s for exchange in exchanges) * 60.0e6
structural_capillary_blood_volume_cm3 =
    sum(exchange.blood_volume_cm3 for exchange in exchanges)
reference_transport_blood_volume_cm3 =
    sum(exchange.reference_transport_blood_volume_cm3 for exchange in exchanges)
reference_perfused_capillary_fraction =
    reference_transport_blood_volume_cm3 /
    structural_capillary_blood_volume_cm3
closed_audit = audit_closed_coronary_circulation(networks, exchanges)
closed_audit.valid || error(
    "constructed artery-exchange-vein graph is not closed: " *
    "missing_terminals=$(closed_audit.missing_predicted_terminal_count), " *
    "dangling=$(closed_audit.dangling_internal_node_count), " *
    "components=$(closed_audit.component_count), " *
    "cycles=$(closed_audit.cycle_rank)")

morphometry_sample_count = Int(get(
    full, "morphometry_maximum_quantile_sample_count", 250_000))
morphometry_sample_seed = Int(get(
    full, "morphometry_sample_seed", 20260728))
morphometry_audits = Dict{String, Any}()
for (network_position, network) in enumerate(networks)
    audit = audit_vascular_morphometry(
        network;
        gamma=config.murray_gamma,
        proximal_gamma=config.proximal_murray_gamma,
        transition_diameter_cm=config.murray_transition_diameter_cm,
        plasma_viscosity_pa_s=
            microvascular_parameters.plasma_viscosity_pa_s,
        discharge_hematocrit=
            microvascular_parameters.discharge_hematocrit,
        maximum_quantile_sample_count=morphometry_sample_count,
        sample_seed=morphometry_sample_seed + network_position)
    assert_vascular_morphometry!(audit)
    assigned_beds = length(result.network_results[network.name].bed_indices)
    audit.terminal_count == assigned_beds || error(
        "morphometry terminal count for $(network.name) is " *
        "$(audit.terminal_count), expected $(assigned_beds) assigned beds")
    morphometry_audits[network.name] = audit
    println("[full-vascular-morphometry] network=$(network.name) " *
            "segments=$(audit.active_segment_count) " *
            "terminals=$(audit.terminal_count) " *
            "length_m=$(round(audit.total_length_cm / 100; digits=3)) " *
            "Murray_max=$(audit.maximum_murray_segment_relative_residual) " *
            "path_tortuosity_p95=" *
            "$(round(audit.terminal_path_tortuosity.p95; digits=4))")
end
morphometry_audit_path = joinpath(OUTPUT_DIR, "morphometry_audit.toml")
open(morphometry_audit_path, "w") do io
    TOML.print(io, Dict{String, Any}(
        "schema_version" => 1,
        "status" => "accepted",
        "quantile_sampling" =>
            "uniform reservoir sampling (Algorithm R); exact counts, extrema, means, and validity residuals",
        "networks" => _toml_ready(morphometry_audits)); sorted=true)
end

network_csv = write_full_vascular_csv(
    joinpath(OUTPUT_DIR, "full_vascular_segments.csv"), networks)
bed_csv = write_perfusion_bed_csv(
    joinpath(OUTPUT_DIR, "perfusion_beds.csv"), result.beds)
exchange_csv = write_microvascular_exchange_csv(
    joinpath(OUTPUT_DIR, "microvascular_exchanges.csv"), exchanges)
closed_graph = write_closed_circulation_graph(
    joinpath(OUTPUT_DIR, "closed_circulation_nodes.csv"),
    joinpath(OUTPUT_DIR, "closed_circulation_edges.csv"),
    networks, exchanges;
    discharge_hematocrit=microvascular_parameters.discharge_hematocrit,
    plasma_viscosity_pa_s=
        microvascular_parameters.plasma_viscosity_pa_s)
closed_audit_path = joinpath(OUTPUT_DIR, "closed_circulation_audit.toml")
open(closed_audit_path, "w") do io
    TOML.print(io, Dict{String, Any}(
        "status" => "accepted",
        "network_count" => closed_audit.network_count,
        "exchange_count" => closed_audit.exchange_count,
        "active_vessel_segment_count" =>
            closed_audit.active_vessel_segment_count,
        "active_vertex_count" => closed_audit.active_vertex_count,
        "boundary_node_count" => closed_audit.boundary_node_count,
        "component_count" => closed_audit.component_count,
        "cycle_rank" => closed_audit.cycle_rank,
        "missing_predicted_terminal_count" =>
            closed_audit.missing_predicted_terminal_count,
        "dangling_internal_node_count" =>
            closed_audit.dangling_internal_node_count,
        "excluded_zero_demand_fixed_segments" =>
            closed_audit.excluded_zero_demand_fixed_segments,
        "myocardial_volume_cm3" => myocardial_volume_cm3,
        "microvascular_blood_volume_cm3" =>
            structural_capillary_blood_volume_cm3,
        "reference_transport_blood_volume_cm3" =>
            reference_transport_blood_volume_cm3,
        "reference_perfused_capillary_fraction" =>
            reference_perfused_capillary_fraction,
        "reference_coronary_flow_ml_min" =>
            reference_coronary_flow_ml_min,
        "reference_resting_perfusion_ml_min_g" =>
            microvascular_parameters.resting_perfusion_ml_min_g,
        "reference_arterial_interface_pressure_mmhg" =>
            microvascular_parameters.arterial_interface_pressure_mmhg,
        "reference_venous_interface_pressure_mmhg" =>
            microvascular_parameters.venous_interface_pressure_mmhg,
        "reference_capillary_transit_time_s" =>
            microvascular_parameters.reference_capillary_transit_time_s,
        "mean_structural_volume_flow_transit_time_s" =>
            sum(exchange.structural_volume_flow_transit_time_s *
                exchange.reference_flow_m3_s for exchange in exchanges) /
            sum(exchange.reference_flow_m3_s for exchange in exchanges),
        "microvascular_exchange_surface_area_cm2" =>
            sum(exchange.exchange_surface_area_cm2 for exchange in exchanges),
        "terminal_interface_mode" => String(interface.mode),
        "implicit_arteriolar_diameter_um" =>
            1.0e4 * interface.implicit_arteriolar_diameter_cm,
        "implicit_venular_diameter_um" =>
            1.0e4 * interface.implicit_venular_diameter_cm,
        "resolved_arterial_terminal_diameter_um" =>
            1.0e4 * interface.resolved_arterial_terminal_diameter_cm,
        "resolved_venous_terminal_diameter_um" =>
            1.0e4 * interface.resolved_venous_terminal_diameter_cm,
        "morphometric_equivalent_bundle_diameter_um" =>
            1.0e4 * interface.morphometric_equivalent_bundle_diameter_cm,
        "morphometric_capillary_paths_per_bed" =>
            interface.morphometric_capillary_paths_per_bed,
        "capacity_morphometry_consistent" =>
            interface.capacity_morphometry_consistent,
        "parameter_provenance" => microvascular_parameters.provenance,
        "boundary_contract" =>
            "aortic inlets and right-atrial outlet remain declared pressure/flow boundaries",
    ); sorted=true)
end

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
        "hierarchy_partition_method" =>
            String(global_stats.hierarchy_partition_method),
        "descendant_construction_backend" =>
            String(global_stats.descendant_construction_backend),
        "root_exit_certificate_mode" =>
            String(global_stats.root_exit_certificate_mode),
        "root_assignment_policy" =>
            String(global_stats.root_assignment_policy),
        "root_connector_scope" =>
            String(global_stats.root_connector_scope),
        "root_ingress_portals_per_anchor" =>
            global_stats.root_ingress_portals_per_anchor,
        "root_assignment_maximum_relative_gap_ppm" =>
            global_stats.root_assignment_maximum_relative_gap_ppm,
        "root_assignment_neighborhood_passes" =>
            global_stats.root_assignment_neighborhood_passes,
        "root_assignment_neighborhood_node_limit" =>
            global_stats.root_assignment_neighborhood_node_limit,
        "root_assignment_global_node_limit" =>
            global_stats.root_assignment_global_node_limit,
        "global_descendant_handoff" =>
            String(global_stats.global_descendant_handoff),
        "global_reroute_wave_limit" =>
            global_stats.global_reroute_wave_limit,
        "conflict_deferrals" => global_stats.planned_conflict_deferrals,
        "revalidation_deferrals" =>
            global_stats.planned_revalidation_deferrals,
        "joint_root_refinements" =>
            global_stats.planned_joint_root_refinements,
        "root_assignment" => _toml_ready(
            global_stats.planned_root_assignment_audit),
        "gpu_collision_queries" => global_stats.gpu_collision_queries,
        "gpu_collision_pairs" => global_stats.gpu_collision_pairs,
        "gpu_collision_seconds" => global_stats.gpu_collision_seconds,
        "route_astar_calls" => global_stats.route_astar_calls,
        "route_astar_seconds" => global_stats.route_astar_seconds,
        "route_gpu_field_calls" => global_stats.route_gpu_field_calls,
        "route_gpu_field_seconds" => global_stats.route_gpu_field_seconds,
        "route_gpu_field_certified_calls" =>
            global_stats.route_gpu_field_certified_calls,
        "route_astar_budget_exhaustions" =>
            global_stats.route_astar_budget_exhaustions,
        "route_bidirectional_fallbacks" =>
            global_stats.route_bidirectional_fallbacks,
        "route_path_edges_checked" =>
            global_stats.route_path_edges_checked,
        "route_newly_blocked_edges" =>
            global_stats.route_newly_blocked_edges,
        "route_reroutes" => global_stats.route_reroutes,
        "route_gpu_screen_calls" =>
            global_stats.route_gpu_screen_calls,
        "route_gpu_screen_pairs" =>
            global_stats.route_gpu_screen_pairs,
        "route_gpu_screen_seconds" =>
            global_stats.route_gpu_screen_seconds,
        "route_gpu_candidate_seconds" =>
            global_stats.route_gpu_candidate_seconds,
        "route_gpu_confirmed_edges" =>
            global_stats.route_gpu_confirmed_edges,
        "route_gpu_certified_edges" =>
            global_stats.route_gpu_certified_edges,
        "route_cpu_clearance_checks" =>
            global_stats.route_cpu_clearance_checks,
        "route_cpu_clearance_seconds" =>
            global_stats.route_cpu_clearance_seconds,
        "route_success_cache_hits" =>
            global_stats.route_success_cache_hits,
        "route_failure_cache_hits" =>
            global_stats.route_failure_cache_hits,
        "route_graph_setup_seconds" =>
            global_stats.route_graph_setup_seconds,
        "root_planning_seconds" =>
            global_stats.growth_root_planning_seconds,
        "gpu_epoch_sync_calls" =>
            global_stats.gpu_epoch_sync_calls,
        "gpu_epoch_sync_segments" =>
            global_stats.gpu_epoch_sync_segments,
        "gpu_epoch_sync_seconds" =>
            global_stats.gpu_epoch_sync_seconds,
        "prepare_seconds" => global_stats.growth_prepare_seconds,
        "conflict_seconds" => global_stats.growth_conflict_seconds,
        "commit_seconds" => global_stats.growth_commit_seconds,
        "morphometry" => _toml_ready(morphometry_audits[network.name]),
    )
end

manifest = Dict{String, Any}(
    "schema_version" => 3,
    "started_at" => string(RUN_STARTED_AT),
    "created_at" => string(Dates.now()),
    "model" =>
        "direct_coronary_arterial_microvascular_venous_construction",
    "nrb_path" => config.nrb_path,
    "nrb_sha256" => observed_hash,
    "input_config_path" => CONFIG_PATH,
    "input_config_snapshot" => input_config_snapshot,
    "input_config_sha256" => input_config_sha256,
    "source_contract_path" => source_contract_path,
    "source_contract_sha256" => source_contract_sha256,
    "cuda_visible_devices" => get(
        ENV, "CUDA_VISIBLE_DEVICES", "unset"),
    "cuda_inventory" => cuda_inventory,
    "venous_mapping_validated" => mapping_validated,
    "venous_validation_evidence" => String(get(
        full, "venous_validation_evidence", "")),
    "provisional_venous_mapping_acknowledged" => acknowledged,
    "terminal_diameter_cm" => config.terminal_diameter_cm,
    "xcat_entry_physical_limit_cm" =>
        anchor_gap_contract.physical_limit_cm,
    "xcat_entry_discretization_margin_mode" =>
        String(anchor_gap_contract.mode),
    "xcat_entry_discretization_margin_cm" =>
        anchor_gap_contract.discretization_margin_cm,
    "xcat_entry_effective_limit_cm" =>
        anchor_gap_contract.effective_limit_cm,
    "hierarchy_partition_method" =>
        String(config.construction.hierarchy_partition_method),
    "descendant_construction_backend" =>
        String(descendant_construction_backend),
    "root_exit_certificate_mode" => String(root_exit_certificate_mode),
    "root_assignment_policy" =>
        "continuous_fixed_xcat_ingress_portals_certified_binary_csp_v5",
    "root_connector_scope" => "short_xcat_to_myocardium_ingress",
    "root_ingress_portals_per_anchor" =>
        root_ingress_portals_per_anchor,
    "root_assignment_maximum_relative_gap_ppm" =>
        root_assignment_maximum_relative_gap_ppm,
    "root_assignment_neighborhood_passes" =>
        root_assignment_neighborhood_passes,
    "root_assignment_neighborhood_node_limit" =>
        root_assignment_neighborhood_node_limit,
    "root_assignment_global_node_limit" =>
        root_assignment_global_node_limit,
    "global_descendant_handoff" => "whole_selected_root_cluster",
    "global_reroute_wave_limit" => global_reroute_wave_limit,
    "terminal_interface_mode" => String(interface.mode),
    "fixed_segment_flow_policy" => String(fixed_segment_flow_policy),
    "implicit_arteriolar_diameter_cm" =>
        interface.implicit_arteriolar_diameter_cm,
    "implicit_venular_diameter_cm" =>
        interface.implicit_venular_diameter_cm,
    "resolved_arterial_terminal_diameter_cm" =>
        interface.resolved_arterial_terminal_diameter_cm,
    "resolved_venous_terminal_diameter_cm" =>
        interface.resolved_venous_terminal_diameter_cm,
    "arterial_equivalent_root_diameter_cm" =>
        interface.arterial_equivalent_root_diameter_cm,
    "venous_equivalent_root_diameter_cm" =>
        interface.venous_equivalent_root_diameter_cm,
    "morphometric_equivalent_bundle_diameter_cm" =>
        interface.morphometric_equivalent_bundle_diameter_cm,
    "morphometric_capillary_paths_per_bed" =>
        interface.morphometric_capillary_paths_per_bed,
    "implicit_arteriolar_units_per_bed" =>
        interface.implicit_arteriolar_units_per_bed,
    "implicit_venular_units_per_bed" =>
        interface.implicit_venular_units_per_bed,
    "capacity_morphometry_consistent" =>
        interface.capacity_morphometry_consistent,
    "arterial_root_bed_quotas" => Dict(
        arterial_names_for_capacity[index] =>
            interface.arterial_root_bed_quotas[index]
        for index in eachindex(arterial_names_for_capacity)),
    "venous_root_bed_quotas" => Dict(
        venous_names_for_capacity[index] =>
            interface.venous_root_bed_quotas[index]
        for index in eachindex(venous_names_for_capacity)),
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
    "microvascular_exchange_csv" => exchange_csv,
    "closed_circulation_node_csv" => closed_graph.nodes,
    "closed_circulation_edge_csv" => closed_graph.edges,
    "closed_circulation_audit" => closed_audit_path,
    "morphometry_audit" => morphometry_audit_path,
    "reference_hemodynamic_audit" => hemodynamic_audit_path,
    "reference_hemodynamics_valid" =>
        hemodynamic_calibration.audit.valid,
    "closed_circulation_cycle_rank" => closed_audit.cycle_rank,
    "closed_circulation_component_count" => closed_audit.component_count,
    "closed_circulation_dangling_internal_nodes" =>
        closed_audit.dangling_internal_node_count,
    "myocardial_volume_cm3" => myocardial_volume_cm3,
    "microvascular_blood_volume_cm3" =>
        structural_capillary_blood_volume_cm3,
    "reference_transport_blood_volume_cm3" =>
        reference_transport_blood_volume_cm3,
    "reference_perfused_capillary_fraction" =>
        reference_perfused_capillary_fraction,
    "reference_coronary_flow_ml_min" => reference_coronary_flow_ml_min,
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
