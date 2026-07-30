"""
Build and solve the closed resolved-vessel / two-compartment Darcy coronary
graph from an already completed direct-construction run.

Usage:
    julia --project=. --threads=auto examples/run_hybrid_coronary_perfusion.jl \
        RESOLVED_RUN_DIR HYBRID_CONFIG.toml OUTPUT_DIR

The resolved trees are loaded from exact, hash-validated completion shards.
The script never changes their topology, coordinates, or diameters. OUTPUT_DIR
must not exist; an interrupted output is retained and is incomplete unless the
top-level completion_manifest.toml is present.
"""

using CUDA
using Dates
using SHA
using StaticArrays
using TOML
using VascularTreeSim

length(ARGS) == 3 || error(
    "usage: run_hybrid_coronary_perfusion.jl " *
    "RESOLVED_RUN_DIR HYBRID_CONFIG.toml OUTPUT_DIR")

const PROJECT_ROOT = dirname(@__DIR__)
const RESOLVED_RUN_DIR = normpath(abspath(ARGS[1]))
const HYBRID_CONFIG_PATH = normpath(abspath(ARGS[2]))
const OUTPUT_DIR = normpath(abspath(ARGS[3]))
const STARTED_AT = Dates.now(Dates.UTC)
const STARTED_MONOTONIC = time()

function _file_sha256(path::AbstractString)
    return open(path, "r") do io
        bytes2hex(SHA.sha256(io))
    end
end

_toml_ready(value::NamedTuple) = Dict(
    String(key) => _toml_ready(field) for (key, field) in pairs(value))
_toml_ready(value::AbstractDict) = Dict(
    string(key) => _toml_ready(field) for (key, field) in pairs(value))
_toml_ready(value::AbstractVector) = [_toml_ready(field) for field in value]
_toml_ready(value::Tuple) = [_toml_ready(field) for field in value]
_toml_ready(value::Symbol) = String(value)
_toml_ready(value) = value

function _required_table(parsed::AbstractDict, name::AbstractString)
    haskey(parsed, name) || error("configuration is missing [$(name)]")
    table = parsed[name]
    table isa AbstractDict || error("configuration [$(name)] is not a table")
    return table
end

function _confined_existing_file(root::AbstractString, path::AbstractString)
    absolute = isabspath(path) ? normpath(path) :
        normpath(joinpath(root, path))
    relative = relpath(absolute, root)
    (!isempty(splitpath(relative)) && first(splitpath(relative)) == "..") &&
        error("resolved-run artifact escapes its run directory: $(path)")
    isfile(absolute) || error("resolved-run artifact is missing: $(absolute)")
    return absolute
end

function _one_gpu_contract()
    visible = strip(get(ENV, "CUDA_VISIBLE_DEVICES", ""))
    physical = strip(get(ENV, "VTS_PHYSICAL_GPUS", ""))
    occursin(r"^[0-9]+$", visible) || error(
        "CUDA_VISIBLE_DEVICES must name exactly one checked physical GPU index")
    occursin(r"^[0-9]+$", physical) || error(
        "VTS_PHYSICAL_GPUS must name exactly one checked physical GPU index")
    visible == physical || error(
        "CUDA_VISIBLE_DEVICES and VTS_PHYSICAL_GPUS disagree")
    get(ENV, "CUDA_DEVICE_ORDER", "") == "PCI_BUS_ID" || error(
        "CUDA_DEVICE_ORDER=PCI_BUS_ID is required for stable NVML/CUDA mapping")
    CUDA.functional() || error("a functional CUDA device is required")
    devices = collect(CUDA.devices())
    length(devices) == 1 || error(
        "hybrid coronary solve requires exactly one visible CUDA device; " *
        "observed $(length(devices))")
    gpu_available() || error(
        "VascularTreeSim CUDA extension did not initialize")
    device = only(devices)
    expected_uuid = lowercase(replace(strip(get(
        ENV, "VTS_EXPECTED_GPU_UUID", "")), r"^GPU-"i => ""))
    isempty(expected_uuid) && error(
        "VTS_EXPECTED_GPU_UUID must record the adjacent NVML preflight UUID")
    observed_uuid = lowercase(string(CUDA.uuid(device)))
    observed_uuid == expected_uuid || error(
        "visible CUDA UUID $(observed_uuid) does not match the checked NVML " *
        "UUID $(expected_uuid)")
    return Dict{String, Any}(
        "physical_index" => parse(Int, physical),
        "visible_ordinal" => 0,
        "uuid" => observed_uuid,
        "name" => CUDA.name(device),
        "total_memory_bytes" => Int(CUDA.totalmem(device)),
    )
end

function _current_source_contract()
    relative_paths = String[
        "Project.toml", "Manifest.toml",
        "examples/run_hybrid_coronary_perfusion.jl",
    ]
    for directory in ("src", "ext")
        for (root, _, files) in walkdir(joinpath(PROJECT_ROOT, directory))
            for file in files
                endswith(file, ".jl") || continue
                push!(relative_paths,
                    relpath(joinpath(root, file), PROJECT_ROOT))
            end
        end
    end
    sort!(unique!(relative_paths))
    hashes = Dict{String, String}()
    for relative in relative_paths
        hashes[relative] = _file_sha256(joinpath(PROJECT_ROOT, relative))
    end
    canonical = join(
        [path * "=" * hashes[path] for path in sort!(collect(keys(hashes)))],
        '\n')
    return Dict{String, Any}(
        "schema_version" => 1,
        "aggregate_sha256" => bytes2hex(
            SHA.sha256(Vector{UInt8}(codeunits(canonical)))),
        "files" => hashes,
    )
end

function _exchange_parameters(table::AbstractDict)
    return MicrovascularExchangeParameters(
        capillary_diameter_cm=Float64(table["capillary_diameter_cm"]),
        capillary_segment_length_cm=Float64(
            table["capillary_segment_length_cm"]),
        functional_path_length_cm=Float64(
            table["functional_path_length_cm"]),
        cross_connection_spacing_cm=Float64(
            table["cross_connection_spacing_cm"]),
        capillary_length_density_cm_per_cm3=Float64(
            table["capillary_length_density_cm_per_cm3"]),
        plasma_viscosity_pa_s=Float64(table["plasma_viscosity_pa_s"]),
        discharge_hematocrit=Float64(table["discharge_hematocrit"]),
        myocardial_density_g_per_cm3=Float64(get(
            table, "myocardial_density_g_per_cm3", 1.055)),
        resting_perfusion_ml_min_g=Float64(get(
            table, "resting_perfusion_ml_min_g", 0.8)),
        aortic_root_pressure_mmhg=Float64(get(
            table, "aortic_root_pressure_mmhg", 95.0)),
        arterial_interface_pressure_mmhg=Float64(get(
            table, "arterial_interface_pressure_mmhg", 32.0)),
        venous_interface_pressure_mmhg=Float64(get(
            table, "venous_interface_pressure_mmhg", 18.0)),
        right_atrial_pressure_mmhg=Float64(get(
            table, "right_atrial_pressure_mmhg", 5.0)),
        reference_capillary_transit_time_s=Float64(get(
            table, "reference_capillary_transit_time_s", 1.21)),
        arteriolar_resistance_fraction=Float64(get(
            table, "arteriolar_resistance_fraction", 0.60)),
        capillary_resistance_fraction=Float64(get(
            table, "capillary_resistance_fraction", 0.30)),
        venular_resistance_fraction=Float64(get(
            table, "venular_resistance_fraction", 0.10)),
        provenance=String(table["provenance"]),
    )
end

function _network_points(networks::AbstractVector{VascularNetwork})
    point_count = sum(length(network.tree.vertices) for network in networks)
    points = Matrix{Float64}(undef, point_count, 3)
    position = 0
    for network in networks, point in network.tree.vertices
        position += 1
        points[position, :] .= point
    end
    position == point_count || error("network point count changed")
    return points
end

function _bed_points(beds::AbstractVector{PerfusionBed}, field::Symbol)
    points = Matrix{Float64}(undef, length(beds), 3)
    for (index, bed) in enumerate(beds)
        point = getfield(bed, field)
        points[index, :] .= point
    end
    return points
end

println("[hybrid-perfusion] resolved_run=$(RESOLVED_RUN_DIR)")
println("[hybrid-perfusion] config=$(HYBRID_CONFIG_PATH)")
isdir(RESOLVED_RUN_DIR) || error("resolved run directory does not exist")
isfile(HYBRID_CONFIG_PATH) || error("hybrid configuration does not exist")
ispath(OUTPUT_DIR) && error(
    "refusing to overwrite existing hybrid output $(OUTPUT_DIR)")
mkpath(dirname(OUTPUT_DIR))
mkdir(OUTPUT_DIR)

gpu_contract = _one_gpu_contract()
println("[hybrid-perfusion] physical_gpu=$(gpu_contract["physical_index"]) " *
        "device=$(gpu_contract["name"]) visible_devices=1")

resolved_manifest_path = _confined_existing_file(
    RESOLVED_RUN_DIR, "run_manifest.toml")
resolved_manifest = TOML.parsefile(resolved_manifest_path)
Int(get(resolved_manifest, "schema_version", 0)) == 3 || error(
    "resolved construction manifest schema is unsupported")
Bool(get(resolved_manifest,
    "post_construction_geometry_modification", true)) && error(
    "resolved construction reports post-construction geometry modification")
String(get(resolved_manifest, "terminal_interface_mode", "")) ==
    "murray_morphometry_bundle" || error(
    "hybrid production requires a Murray/morphometry bundle interface")
Bool(get(resolved_manifest,
    "capacity_morphometry_consistent", false)) || error(
    "resolved construction failed its capacity/morphometry audit")
Int(get(resolved_manifest, "gpu_device_count", 0)) == 1 || error(
    "resolved construction was not a one-GPU run")
Int(get(resolved_manifest,
    "closed_circulation_component_count", 0)) == 1 || error(
    "resolved construction is not one closed component")
Int(get(resolved_manifest,
    "closed_circulation_dangling_internal_nodes", -1)) == 0 || error(
    "resolved construction contains dangling active hydraulic nodes")

resolved_config_path = _confined_existing_file(
    RESOLVED_RUN_DIR, "input_config.toml")
_file_sha256(resolved_config_path) ==
    String(resolved_manifest["input_config_sha256"]) || error(
    "resolved input configuration hash does not match its manifest")
resolved_config = load_organ_config(resolved_config_path)
resolved_parsed = TOML.parsefile(resolved_config_path)
resolved_microvascular = _required_table(resolved_parsed, "microvascular")
exchange_parameters = _exchange_parameters(resolved_microvascular)

hybrid_parsed = TOML.parsefile(HYBRID_CONFIG_PATH)
hybrid = _required_table(hybrid_parsed, "hybrid_perfusion")
hybrid_provenance = _required_table(hybrid_parsed, "provenance")
Bool(get(hybrid, "enabled", false)) || error(
    "hybrid_perfusion.enabled must be true")
String(get(hybrid, "model", "")) ==
    "resolved_1d_two_compartment_darcy" || error(
    "unsupported hybrid perfusion model")

isfile(resolved_config.nrb_path) || error(
    "XCAT NRB is missing: $(resolved_config.nrb_path)")
nrb_sha256 = _file_sha256(resolved_config.nrb_path)
nrb_sha256 == lowercase(String(
    hybrid_provenance["expected_nrb_sha256"])) || error(
    "hybrid configuration belongs to a different XCAT input")
nrb_sha256 == lowercase(String(resolved_manifest["nrb_sha256"])) || error(
    "resolved construction belongs to a different XCAT input")

source_contract = _current_source_contract()
source_contract_path = joinpath(OUTPUT_DIR, "source_contract.toml")
open(source_contract_path, "w") do io
    TOML.print(io, source_contract; sorted=true)
end
process_path = joinpath(OUTPUT_DIR, "run_process.toml")
open(process_path, "w") do io
    TOML.print(io, Dict{String, Any}(
        "pid" => getpid(),
        "started_utc" => string(STARTED_AT),
        "resolved_run_directory" => RESOLVED_RUN_DIR,
        "hybrid_config_path" => HYBRID_CONFIG_PATH,
        "output_directory" => OUTPUT_DIR,
        "cuda_visible_devices" => get(ENV, "CUDA_VISIBLE_DEVICES", ""),
        "physical_gpu" => gpu_contract["physical_index"],
        "julia_threads" => Threads.nthreads(),
    ); sorted=true)
end

network_metrics = resolved_manifest["network_metrics"]
networks = VascularNetwork[]
for spec in resolved_config.vessel_trees
    role_directory = spec.role === :arterial ? "arterial" :
        spec.role === :venous ? "venous" : error(
            "unsupported vascular role $(spec.role)")
    checkpoint_directory = joinpath(
        RESOLVED_RUN_DIR, "checkpoints", role_directory, spec.name)
    tree = load_completed_planned_hierarchy_tree(
        checkpoint_directory; expected_tree_name=spec.name)
    metrics = network_metrics[spec.name]
    tree.subtree_terminal_count[tree.root_vertex] ==
        Int(metrics["predicted_terminals"]) || error(
        "completed tree terminal count disagrees with manifest for $(spec.name)")
    expected_terminal_diameter = spec.role === :arterial ?
        Float64(resolved_manifest[
            "resolved_arterial_terminal_diameter_cm"]) :
        Float64(resolved_manifest[
            "resolved_venous_terminal_diameter_cm"])
    tree.terminal_diameter_cm == expected_terminal_diameter || error(
        "completed tree terminal diameter disagrees with manifest for $(spec.name)")
    push!(networks, VascularNetwork(spec, tree))
end
count(network -> network.role === :arterial, networks) >= 1 || error(
    "resolved run contains no arterial network")
count(network -> network.role === :venous, networks) >= 1 || error(
    "resolved run contains no venous network")

println("[hybrid-perfusion] rebuilding immutable XCAT myocardial support")
surfaces = parse_xcat_nrb(resolved_config.nrb_path)
objects = xcat_object_dict(surfaces)
domain = build_voxel_shell_domain_floodfill(
    objects[resolved_config.outer_surface],
    [objects[name] for name in resolved_config.cavity_surfaces];
    coordinate_scale=resolved_config.coordinate_scale,
    voxel_spacing_cm=resolved_config.voxel_spacing_cm,
    outer_samples=resolved_config.outer_samples,
    cavity_samples=resolved_config.cavity_samples,
    dilation_radius=resolved_config.dilation_radius,
    tube_cavity_max_distance_cm=
        resolved_config.tube_cavity_max_distance_cm,
    coarse_seed_cm=resolved_config.coarse_seed_cm)
component_result = restrict_domain_to_seeded_components(
    domain, _network_points(networks); require_all_seeds_in_domain=false)
domain = component_result.domain
component_result.seeded_component_count == 1 || error(
    "resolved networks do not select exactly one myocardial component")
myocardial_volume_cm3 = domain_volume_cm3(domain)
isapprox(myocardial_volume_cm3,
    Float64(resolved_manifest["myocardial_volume_cm3"]);
    rtol=1.0e-12, atol=0.0) || error(
    "rebuilt myocardial volume disagrees with resolved construction")
println("[hybrid-perfusion] active_cells=$(count(domain.mask)) " *
        "volume_cm3=$(myocardial_volume_cm3)")

bed_path = _confined_existing_file(
    RESOLVED_RUN_DIR, String(resolved_manifest["perfusion_bed_csv"]))
beds = read_perfusion_bed_csv(bed_path)
length(beds) == Int(resolved_manifest["bed_count"]) || error(
    "perfusion-bed count disagrees with resolved manifest")
exchanges = build_microvascular_exchanges(
    networks, beds; tissue_volume_cm3=myocardial_volume_cm3,
    parameters=exchange_parameters)
hemodynamics = calibrate_closed_loop_reference_hemodynamics(
    networks, exchanges; parameters=exchange_parameters,
    maximum_quantile_sample_count=Int(get(
        hybrid, "maximum_quantile_sample_count", 250_000)),
    sample_seed=Int(get(hybrid, "sample_seed", 20260728)))
hemodynamics.audit.valid || error(
    "resolved reference-flow hemodynamic calibration failed")
exchanges = hemodynamics.exchanges

perfusion_parameters = MicrovascularPerfusionParameters(
    arterial_permeability_m2=Float64(
        hybrid["arterial_permeability_m2"]),
    venous_permeability_m2=Float64(
        hybrid["venous_permeability_m2"]),
    plasma_viscosity_pa_s=exchange_parameters.plasma_viscosity_pa_s,
    discharge_hematocrit=exchange_parameters.discharge_hematocrit,
    representative_microvessel_diameter_cm=Float64(
        hybrid["representative_transit_vessel_diameter_cm"]),
    myocardial_density_g_per_cm3=
        exchange_parameters.myocardial_density_g_per_cm3,
    resting_perfusion_ml_min_g=
        exchange_parameters.resting_perfusion_ml_min_g,
    arterial_interface_pressure_mmhg=
        exchange_parameters.arterial_interface_pressure_mmhg,
    venous_interface_pressure_mmhg=
        exchange_parameters.venous_interface_pressure_mmhg,
    capillary_resistance_fraction=
        exchange_parameters.capillary_resistance_fraction,
    provenance=String(hybrid["permeability_provenance"]),
)

println("[hybrid-perfusion] building compact two-compartment finite-volume graph")
graph_started = time()
graph = build_microvascular_perfusion_graph(
    domain; parameters=perfusion_parameters,
    worker_count=Threads.nthreads(), require_six_face_connected=true)
graph_seconds = time() - graph_started
graph_audit = audit_microvascular_perfusion_graph(graph)
graph_audit.valid || error("microvascular graph audit failed")
redistribution_length_cm = microvascular_redistribution_length_cm(graph)

coverage_points_cm = sample_domain_points(
    domain, Int(hybrid["coverage_audit_count"]); method=:bcc)
support_coverage = microvascular_support_coverage(
    graph, coverage_points_cm)
arterial_source_coverage = microvascular_source_coverage(
    coverage_points_cm, _bed_points(beds, :arterial_endpoint_cm))
venous_source_coverage = microvascular_source_coverage(
    coverage_points_cm, _bed_points(beds, :venous_endpoint_cm))
maximum_source_ratio = max(
    arterial_source_coverage.p95_cm,
    venous_source_coverage.p95_cm) / redistribution_length_cm
support_coverage.p95_cm <= Float64(
    hybrid["target_support_p95_distance_cm"]) || error(
    "finite-volume support missed its p95 target: " *
    "$(support_coverage.p95_cm) cm")
maximum_source_ratio <= Float64(
    hybrid["maximum_source_p95_to_redistribution_ratio"]) || error(
    "resolved interface spacing exceeds the declared redistribution-length " *
    "criterion: ratio=$(maximum_source_ratio)")
println("[hybrid-perfusion] support_p95_mm=" *
        "$(10 * support_coverage.p95_cm) source_p95_mm=" *
        "$(10 * max(arterial_source_coverage.p95_cm, venous_source_coverage.p95_cm)) " *
        "redistribution_mm=$(10 * redistribution_length_cm) " *
        "ratio=$(maximum_source_ratio)")

sensitivity = Dict{String, Any}()
for multiplier_value in hybrid["permeability_sensitivity_multipliers"]
    multiplier = Float64(multiplier_value)
    isfinite(multiplier) && multiplier > 0.0 || error(
        "permeability sensitivity multipliers must be positive")
    # Both transit permeabilities scale together, hence ell scales as sqrt(K).
    sensitivity[string(multiplier)] = Dict{String, Any}(
        "arterial_permeability_m2" =>
            multiplier * perfusion_parameters.arterial_permeability_m2,
        "venous_permeability_m2" =>
            multiplier * perfusion_parameters.venous_permeability_m2,
        "redistribution_length_cm" =>
            sqrt(multiplier) * redistribution_length_cm,
        "maximum_source_p95_to_redistribution_ratio" =>
            maximum_source_ratio / sqrt(multiplier),
    )
end

println("[hybrid-perfusion] constructing conservative terminal couplings")
couplings = build_microvascular_terminal_couplings(
    graph, networks, exchanges;
    arterial_support_radius_cm=Float64(
        hybrid["arterial_support_radius_cm"]),
    venous_support_radius_cm=Float64(
        hybrid["venous_support_radius_cm"]),
    worker_count=Threads.nthreads())
coupling_audit = audit_microvascular_terminal_couplings(graph, couplings)
coupling_audit.valid || error("terminal coupling audit failed")

system = build_coupled_perfusion_system(
    networks, graph, couplings;
    aortic_pressure_mmhg=exchange_parameters.aortic_root_pressure_mmhg,
    right_atrial_pressure_mmhg=
        exchange_parameters.right_atrial_pressure_mmhg,
    discharge_hematocrit=exchange_parameters.discharge_hematocrit,
    plasma_viscosity_pa_s=exchange_parameters.plasma_viscosity_pa_s)
system_audit = audit_coupled_perfusion_system(system)
system_audit.valid || error("closed coupled system audit failed")
println("[hybrid-perfusion] nodes=$(system_audit.node_count) " *
        "edges=$(system_audit.edge_count) cycles=$(system_audit.cycle_rank) " *
        "dangling=$(system_audit.dangling_interior_node_count)")

GC.gc()
CUDA.reclaim()
println("[hybrid-perfusion] solving steady pressure on one GPU")
solution = solve_coupled_perfusion(
    system; backend=:gpu,
    relative_tolerance=Float64(hybrid["solver_relative_tolerance"]),
    maximum_iterations=Int(hybrid["solver_maximum_iterations"]))
solution.converged || error(
    "coupled pressure solve did not converge in " *
    "$(solution.iterations) iterations")
flow_tolerance = Float64(hybrid["maximum_relative_flow_residual"])
solution_audit = audit_coupled_perfusion_solution(
    system, solution;
    maximum_relative_mass_residual=flow_tolerance,
    maximum_relative_node_residual=flow_tolerance)
solution_audit.valid || error("coupled pressure solution audit failed")
field_audit = audit_coupled_perfusion_field(
    system, solution;
    maximum_quantile_sample_count=Int(get(
        hybrid, "maximum_quantile_sample_count", 250_000)),
    sample_seed=Int(get(hybrid, "sample_seed", 20260728)),
    maximum_relative_flow_residual=flow_tolerance,
    reverse_flow_relative_tolerance=Float64(
        hybrid["reverse_flow_relative_tolerance"]))
field_audit.valid || error("local perfusion-field audit failed")
field_audit.reference_perfusion_relative_error <= Float64(
    hybrid["maximum_reference_perfusion_relative_error"]) || error(
    "solved mean perfusion differs from the declared reference by " *
    "$(field_audit.reference_perfusion_relative_error)")

audit_path = joinpath(OUTPUT_DIR, "hybrid_perfusion_audit.toml")
open(audit_path, "w") do io
    TOML.print(io, Dict{String, Any}(
        "schema_version" => 1,
        "status" => "accepted",
        "support_coverage" => _toml_ready(Base.structdiff(
            support_coverage, (distances_cm=support_coverage.distances_cm,))),
        "arterial_source_coverage" => _toml_ready(Base.structdiff(
            arterial_source_coverage,
            (distances_cm=arterial_source_coverage.distances_cm,))),
        "venous_source_coverage" => _toml_ready(Base.structdiff(
            venous_source_coverage,
            (distances_cm=venous_source_coverage.distances_cm,))),
        "redistribution_length_cm" => redistribution_length_cm,
        "maximum_source_p95_to_redistribution_ratio" =>
            maximum_source_ratio,
        "permeability_sensitivity" => sensitivity,
        "microvascular_graph" => _toml_ready(graph_audit),
        "terminal_couplings" => _toml_ready(coupling_audit),
        "closed_system" => _toml_ready(system_audit),
        "pressure_solution" => _toml_ready(solution_audit),
        "perfusion_field" => _toml_ready(Base.structdiff(
            field_audit, (solution_audit=field_audit.solution_audit,))),
        "reference_hemodynamics" => _toml_ready(hemodynamics.audit),
    ); sorted=true)
end

graph_export = write_coupled_perfusion_graph_shards(
    joinpath(OUTPUT_DIR, "coupled_graph"), system; solution=solution,
    maximum_shard_bytes=Int(hybrid["maximum_shard_bytes"]),
    require_valid_solution=true)

completion_manifest = Dict{String, Any}(
    "schema" => "fullvascular-hybrid-coronary-production-v1",
    "complete" => true,
    "status" => "accepted_computational_hypothesis",
    "created_utc" => string(Dates.now(Dates.UTC)),
    "elapsed_seconds" => time() - STARTED_MONOTONIC,
    "resolved_run_directory" => RESOLVED_RUN_DIR,
    "resolved_run_manifest_sha256" =>
        _file_sha256(resolved_manifest_path),
    "resolved_source_contract_sha256" =>
        String(resolved_manifest["source_contract_sha256"]),
    "hybrid_config_path" => HYBRID_CONFIG_PATH,
    "hybrid_config_sha256" => _file_sha256(HYBRID_CONFIG_PATH),
    "hybrid_source_contract_sha256" =>
        source_contract["aggregate_sha256"],
    "nrb_sha256" => nrb_sha256,
    "gpu" => gpu_contract,
    "bed_count" => length(beds),
    "implicit_terminal_diameter_um" => 8.0,
    "resolved_arterial_terminal_diameter_um" => 1.0e4 * Float64(
        resolved_manifest["resolved_arterial_terminal_diameter_cm"]),
    "resolved_venous_terminal_diameter_um" => 1.0e4 * Float64(
        resolved_manifest["resolved_venous_terminal_diameter_cm"]),
    "myocardial_volume_cm3" => myocardial_volume_cm3,
    "support_p95_distance_mm" => 10.0 * support_coverage.p95_cm,
    "resolved_arterial_source_p95_distance_mm" =>
        10.0 * arterial_source_coverage.p95_cm,
    "resolved_venous_source_p95_distance_mm" =>
        10.0 * venous_source_coverage.p95_cm,
    "redistribution_length_mm" => 10.0 * redistribution_length_cm,
    "maximum_source_p95_to_redistribution_ratio" =>
        maximum_source_ratio,
    "node_count" => system_audit.node_count,
    "edge_count" => system_audit.edge_count,
    "cycle_rank" => system_audit.cycle_rank,
    "component_count" => system_audit.component_count,
    "dangling_interior_node_count" =>
        system_audit.dangling_interior_node_count,
    "solver_backend" => String(solution.backend),
    "solver_preconditioner" =>
        "exact_local_arterial_venous_2x2_block_jacobi",
    "solver_iterations" => solution.iterations,
    "solver_relative_residual" => solution.relative_residual,
    "solver_seconds" => solution.solve_seconds,
    "mean_perfusion_ml_min_g" => field_audit.perfusion_ml_min_g.mean,
    "p05_perfusion_ml_min_g" => field_audit.perfusion_ml_min_g.p05,
    "p95_perfusion_ml_min_g" => field_audit.perfusion_ml_min_g.p95,
    "materially_reversed_cell_count" =>
        field_audit.materially_reversed_cell_count,
    "relative_mass_residual" => solution_audit.relative_mass_residual,
    "maximum_exchange_relative_residual" =>
        field_audit.maximum_exchange_relative_residual,
    "post_construction_geometry_modification" => false,
    "individual_capillaries_explicitly_reconstructed" => false,
    "support_metric_is_resolved_centerline_accuracy" => false,
    "graph_build_seconds" => graph_seconds,
    "audit_path" => audit_path,
    "coupled_graph_manifest" => graph_export.manifest,
    "coupled_graph_manifest_sha256" => graph_export.manifest_sha256,
)
completion_path = joinpath(OUTPUT_DIR, "completion_manifest.toml")
open(completion_path, "w") do io
    TOML.print(io, completion_manifest; sorted=true)
end
open(joinpath(OUTPUT_DIR, "completion_manifest.toml.sha256"), "w") do io
    println(io, _file_sha256(completion_path), "  completion_manifest.toml")
end
println("[hybrid-perfusion] accepted output=$(OUTPUT_DIR)")
