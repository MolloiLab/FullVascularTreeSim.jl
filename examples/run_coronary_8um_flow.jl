"""
    run_coronary_8um_flow.jl

Grow immutable-XCAT-seeded LAD, LCX, and RCA trees, partition a deterministic
myocardial demand quadrature, plan memory-bounded demand-conditioned arterial
trees to 8 um, and write one authoritative FlowContrastSim CSV per tree.

Usage:
    julia --project=. --threads=auto examples/run_coronary_8um_flow.jl \
        [config.toml] [heart.nrb] [output_dir]

The full `*_segments.csv` files are the FlowContrastSim inputs. Files named
`*_hemodynamic_diagnostic.csv` describe only the compact routed scaffold.
"""

using Dates
using Random
using Serialization
using SHA
using StaticArrays
using TOML
using VascularTreeSim

function parse_bool(value, name)
    normalized = lowercase(strip(String(value)))
    normalized in ("1", "true", "yes", "on") && return true
    normalized in ("0", "false", "no", "off") && return false
    error("$(name) must be true or false, got $(repr(value))")
end

env_bool(name, default) = haskey(ENV, name) ? parse_bool(ENV[name], name) : default
env_int(name, default) = haskey(ENV, name) ? parse(Int, ENV[name]) : default
env_float(name, default) = haskey(ENV, name) ? parse(Float64, ENV[name]) : default

function sha256_file(path)
    open(path, "r") do io
        return bytes2hex(SHA.sha256(io))
    end
end

function require_new_file(path)
    ispath(path) && error("Refusing to overwrite existing artifact: $(path)")
    ispath(path * ".partial") &&
        error("A prior partial artifact already exists: $(path).partial")
end

function atomic_toml(path, data)
    require_new_file(path)
    partial = path * ".partial"
    open(partial, "w") do io
        TOML.print(io, data; sorted=true)
        println(io)
    end
    mv(partial, path)
    return path
end

function write_validated_compact_growth_checkpoint(path, trees;
        round_num::Int,
        total_added::Dict{String, Int},
        current_p95_cm::Float64,
        current_max_cm::Float64,
        coverage_distance_mode::Symbol,
        stop_reason::AbstractString)
    round_num > 0 || error(
        "A validated compact-growth checkpoint must record a positive growth round")
    isfinite(current_p95_cm) && current_p95_cm >= 0.0 || error(
        "Validated compact-growth checkpoint p95 must be finite and nonnegative")
    isfinite(current_max_cm) && current_max_cm >= current_p95_cm || error(
        "Validated compact-growth checkpoint maximum must be finite and at least p95")
    sort(collect(keys(trees))) == sort(collect(keys(total_added))) || error(
        "Validated compact-growth checkpoint tree/addition keys differ")
    coverage_distance_mode in (:centerline, :terminal_tips) || error(
        "Validated compact-growth checkpoint has an invalid coverage observable")
    require_new_file(path)
    partial = path * ".partial"
    payload = Dict{String, Any}(
        "schema_version" => 1,
        "checkpoint_class" => "accepted_compact_growth_scaffold",
        "acceptance_basis" => "coverage, topology, immutable XCAT geometry, Murray capacity, and in-domain capsule audits passed before serialization",
        "created_at" => string(now()),
        "round" => round_num,
        "total_added" => copy(total_added),
        "current_p95_cm" => current_p95_cm,
        "current_max_cm" => current_max_cm,
        "coverage_distance_mode" => String(coverage_distance_mode),
        "stop_reason" => String(stop_reason),
        "tree_names" => sort(collect(keys(trees))),
        "total_segments" => sum(length(tree.segment_start) for tree in values(trees)),
        "total_vertices" => sum(length(tree.vertices) for tree in values(trees)),
        "trees" => trees,
    )
    open(partial, "w") do io
        Serialization.serialize(io, payload)
    end
    mv(partial, path; force=false)
    return path
end

function write_fixed_input_csv(path, branch, snapshot)
    require_new_file(path)
    partial = path * ".partial"
    open(partial, "w") do io
        println(io, "branch,source_segment,x1_cm,y1_cm,z1_cm,x2_cm,y2_cm,z2_cm,length_mm,diameter_um,label")
        for row in snapshot
            label = replace(row.label, '"' => "\"\"")
            println(io, join((
                branch,
                row.source_segment,
                row.start[1], row.start[2], row.start[3],
                row.stop[1], row.stop[2], row.stop[3],
                10.0 * row.length_cm,
                1.0e4 * row.diameter_cm,
                "\"$(label)\"",
            ), ','))
        end
    end
    mv(partial, path)
    return path
end

function write_demand_partition_audit_csv(path, audits)
    require_new_file(path)
    partial = path * ".partial"
    open(partial, "w") do io
        println(io, "tree,demand_points,fraction,normalized_weight,p50_distance_mm,p95_distance_mm,max_distance_mm")
        for audit in audits
            println(io, join((
                audit.name,
                audit.points,
                audit.fraction,
                audit.normalized_weight,
                10.0 * audit.p50_distance_cm,
                10.0 * audit.p95_distance_cm,
                10.0 * audit.max_distance_cm,
            ), ','))
        end
    end
    mv(partial, path)
    return path
end

function write_terminal_demand_audit_csv(path, audit)
    require_new_file(path)
    partial = path * ".partial"
    open(partial, "w") do io
        println(io, "tree,terminal_position,vertex,x_cm,y_cm,z_cm,demand_points,murray_capacity,capacity_utilization,empty,overloaded")
        for position in eachindex(audit.terminals)
            capacity = audit.capacities[position]
            utilization = capacity == 0 ? Inf :
                audit.counts[position] / capacity
            println(io, join((
                audit.tree_name,
                position,
                audit.terminals[position],
                audit.terminal_points_cm[position, 1],
                audit.terminal_points_cm[position, 2],
                audit.terminal_points_cm[position, 3],
                audit.counts[position],
                capacity,
                utilization,
                audit.counts[position] == 0,
                audit.counts[position] > capacity,
            ), ','))
        end
    end
    mv(partial, path)
    return path
end

function write_refinement_proposal_csv(path, proposals_by_tree)
    require_new_file(path)
    partial = path * ".partial"
    open(partial, "w") do io
        println(io, "tree,proposal_index,x_cm,y_cm,z_cm")
        for name in sort(collect(keys(proposals_by_tree)))
            points = proposals_by_tree[name]
            for row in axes(points, 1)
                println(io, join((name, row, points[row, 1],
                    points[row, 2], points[row, 3]), ','))
            end
        end
    end
    mv(partial, path)
    return path
end

function write_domain_component_summary_csv(path, restriction)
    require_new_file(path)
    partial = path * ".partial"
    selected_component = findfirst(
        ==(restriction.largest_component_voxels),
        restriction.component_voxels)
    selected_component === nothing && error(
        "Largest domain component is missing from its component audit")
    open(partial, "w") do io
        println(io, "component,seed_linear,voxels,volume_cm3,selected")
        voxel_volume_cm3 = restriction.full_volume_cm3 /
            restriction.full_voxels
        for component in eachindex(restriction.component_voxels)
            voxels = restriction.component_voxels[component]
            println(io, join((
                component,
                restriction.component_seed_linear[component],
                voxels,
                voxels * voxel_volume_cm3,
                component == selected_component,
            ), ','))
        end
    end
    mv(partial, path)
    return path
end

function write_excluded_domain_voxels_csv(path, full_domain, eligible_domain)
    size(full_domain.mask) == size(eligible_domain.mask) || error(
        "Full and eligible domain masks must have identical dimensions")
    require_new_file(path)
    partial = path * ".partial"
    excluded = 0
    open(partial, "w") do io
        println(io, "voxel_i,voxel_j,voxel_k,x_cm,y_cm,z_cm")
        for k in axes(full_domain.mask, 3),
                j in axes(full_domain.mask, 2),
                i in axes(full_domain.mask, 1)
            full_domain.mask[i, j, k] && !eligible_domain.mask[i, j, k] ||
                continue
            excluded += 1
            point = full_domain.origin_cm + SVector(
                (i - 0.5) * full_domain.spacing_cm[1],
                (j - 0.5) * full_domain.spacing_cm[2],
                (k - 0.5) * full_domain.spacing_cm[3],
            )
            println(io, join((i, j, k, point[1], point[2], point[3]), ','))
        end
    end
    mv(partial, path)
    return excluded
end

"""
    normalize_flow_root!(tree; inlet_length_cm=1.0e-5)

FlowContrastSim reconstructs one start vertex for every CSV segment whose
`parent_segment_id` is zero. A valid `GrowthTree` can instead have two segments
leave the same root vertex, which would be serialized as two disconnected
FlowContrastSim roots. When that happens, prepend one positive-length numerical
inlet so the shared anatomical root becomes an ordinary downstream junction.

The inlet is deliberately much shorter than the 8 um terminal diameter and is
labelled as numerical, not XCAT anatomy. No supplied XCAT point or diameter is
changed. Returns `true` only when an inlet was added.
"""
function normalize_flow_root!(tree; inlet_length_cm=1.0e-5)
    inlet_length_cm > 1.0e-6 || error(
        "Numerical flow inlet must exceed the topology degeneracy threshold")
    old_root = tree.root_vertex
    root_children = tree.children[old_root]
    length(root_children) > 1 || return false

    reference_child = first(root_children)
    reference_segment = tree.incoming_segment[reference_child]
    for child in Iterators.drop(root_children, 1)
        segment = tree.incoming_segment[child]
        if tree.segment_diameter_cm[segment] >
                tree.segment_diameter_cm[reference_segment]
            reference_child = child
            reference_segment = segment
        end
    end
    downstream = tree.vertices[reference_child] - tree.vertices[old_root]
    downstream_length = sqrt(sum(abs2, downstream))
    downstream_length > 1.0e-6 || error(
        "Cannot orient numerical flow inlet from a degenerate root child")
    new_position = tree.vertices[old_root] -
        inlet_length_cm * downstream / downstream_length

    new_root = length(tree.vertices) + 1
    new_segment = length(tree.segment_start) + 1
    root_child_diameter = maximum(
        tree.segment_diameter_cm[tree.incoming_segment[child]]
        for child in root_children)

    push!(tree.vertices, new_position)
    push!(tree.parent_vertex, 0)
    push!(tree.incoming_segment, 0)
    push!(tree.children, Int[old_root])
    push!(tree.subtree_terminal_count, tree.subtree_terminal_count[old_root])
    push!(tree.segment_start, new_root)
    push!(tree.segment_end, old_root)
    push!(tree.segment_diameter_cm,
        max(tree.root_diameter_cm, root_child_diameter))
    push!(tree.segment_label, "virtual_flow_inlet")
    push!(tree.is_xcat, false)

    tree.parent_vertex[old_root] = new_root
    tree.incoming_segment[old_root] = new_segment
    tree.root_vertex = new_root
    return true
end

# The production launcher declares GPU intent explicitly. Load CUDA and the
# VascularTreeSim CUDA extension before `main` is defined so all extension
# methods are in the function's compilation world. The invokelatest boundary
# on growth below also protects direct config-driven invocations that do not
# set VTS_USE_GPU before starting Julia.
const PRELOAD_CUDA_FOR_RUN = lowercase(strip(get(ENV, "VTS_USE_GPU", ""))) in
    ("1", "true", "yes", "on")
PRELOAD_CUDA_FOR_RUN && (@eval using CUDA)

function main(args=ARGS)
repo_root = dirname(@__DIR__)
config_path = abspath(length(args) >= 1 ? args[1] :
    joinpath(repo_root, "configs", "coronary_8um_flow.toml"))
raw_config = TOML.parsefile(config_path)
config = load_organ_config(config_path)
run_config = get(raw_config, "coronary_flow_run", Dict{String, Any}())
nrb_path = abspath(length(args) >= 2 ? args[2] : config.nrb_path)
output_dir = abspath(length(args) >= 3 ? args[3] :
    joinpath(repo_root, "output", "coronary_8um_$(Dates.format(now(), "yyyymmdd_HHMMSS"))"))

required_names = String.(get(run_config, "required_tree_names", ["LAD", "LCX", "RCA"]))
expected_nrb_sha256 = lowercase(String(get(run_config, "expected_nrb_sha256", "")))
final_terminal_um = Float64(get(run_config, "required_final_terminal_diameter_um", 8.0))
final_terminal_cm = final_terminal_um / 1.0e4
subdivision_mode = String(get(run_config, "subdivision_mode", "demand_conditioned"))
subdivision_mode == "demand_conditioned" || error(
    "Coronary production requires subdivision_mode=demand_conditioned")
subdivision_ld_ratio = Float64(get(run_config, "subdivision_length_to_diameter", 12.0))
clip_attempts = Int(get(run_config, "subdivision_clip_orientation_attempts", 16))
demand_sampling_method = lowercase(String(get(
    run_config, "demand_sampling_method", "bcc")))
demand_sampling_method == "bcc" || error(
    "Coronary production demand sampling must be deterministic BCC")
morphometric_reference_segments = Dict{String, Int}(
    String(name) => Int(count)
    for (name, count) in get(run_config,
        "morphometric_reference_segments_by_tree", Dict{String, Any}()))
sort(collect(keys(morphometric_reference_segments))) == sort(required_names) ||
    error("Morphometric reference segment counts must cover exactly $(required_names)")
all(count > 0 for count in values(morphometric_reference_segments)) ||
    error("Morphometric reference segment counts must be positive")
morphometric_binary_equivalent_outlets = sum(
    fld(count + 1, 2) for count in values(morphometric_reference_segments))
demand_target_count = env_int("VTS_DEMAND_TARGET_COUNT",
    Int(get(run_config, "demand_target_count",
        morphometric_binary_equivalent_outlets)))
require_morphometric_target_count = env_bool(
    "VTS_REQUIRE_MORPHOMETRIC_TARGET_COUNT",
    Bool(get(run_config, "require_morphometric_target_count", true)))
require_morphometric_target_count &&
    demand_target_count != morphometric_binary_equivalent_outlets && error(
        "Production demand_target_count=$(demand_target_count) does not equal " *
        "the declared binary-equivalent morphometric prior " *
        "$(morphometric_binary_equivalent_outlets)")
demand_target_count > 0 || error("Demand target count must be positive")
maximum_nearest_reassignments = Int(get(
    run_config, "maximum_nearest_demand_reassignments", 0))
maximum_nearest_reassignments == 0 || error(
    "Production forbids transporting demand away from its nearest compact terminal")
endpoint_offset_radius_multiplier = Float64(get(
    run_config, "maximum_endpoint_offset_supply_radius_multiplier", 1.0))
isfinite(endpoint_offset_radius_multiplier) &&
    endpoint_offset_radius_multiplier >= 0.0 || error(
        "maximum endpoint-offset radius multiplier must be finite and nonnegative")
demand_refinement_enabled = Bool(get(
    run_config, "demand_guided_compact_refinement", true))
compact_coverage_distance_mode = Symbol(String(get(
    run_config, "compact_coverage_distance_mode", "terminal_tips")))
compact_coverage_distance_mode === :terminal_tips || error(
    "Coronary production requires compact_coverage_distance_mode=terminal_tips; " *
    "complete-centerline distance is only a lower bound on outlet locality")
maximum_demand_refinement_rounds = Int(get(
    run_config, "maximum_demand_refinement_rounds", 4))
maximum_demand_refinement_sites_per_round = Int(get(
    run_config, "maximum_demand_refinement_sites_per_round", 5000))
refinement_use_astar_routing = Bool(get(
    run_config, "refinement_use_astar_routing", true))
refinement_use_astar_routing || error(
    "Demand refinement requires obstacle-aware A* routing")
refinement_snap_terminal_to_proposal = Bool(get(
    run_config, "refinement_snap_terminal_to_proposal", false))
refinement_snap_terminal_to_proposal && error(
    "Demand refinement must terminate on a legal graph voxel and rely on " *
    "the repeated exact demand audit; a final proposal snap can retrace the route")
maximum_demand_refinement_rounds >= 0 || error(
    "maximum_demand_refinement_rounds must be nonnegative")
maximum_demand_refinement_sites_per_round > 0 || error(
    "maximum_demand_refinement_sites_per_round must be positive")
require_coverage = env_bool("VTS_REQUIRE_COVERAGE_GOAL",
    Bool(get(run_config, "require_coverage_goal", true)))
require_zero_unplaceable = env_bool("VTS_REQUIRE_ZERO_UNPLACEABLE_SUBDIVISION_BRANCHES",
    Bool(get(run_config, "require_zero_unplaceable_subdivision_branches", true)))
require_gpu = env_bool("VTS_REQUIRE_GPU", Bool(get(run_config, "require_gpu", true)))
use_gpu = env_bool("VTS_USE_GPU", require_gpu)
max_projected_csv_gib = env_float("VTS_MAX_PROJECTED_CSV_GIB",
    Float64(get(run_config, "max_projected_csv_gib", 100.0)))
estimated_bytes_per_row = Int(get(run_config, "estimated_bytes_per_csv_row", 220))
flow_explicit_min_um = Float64(get(run_config, "flow_explicit_min_diameter_um", 8.0))
terminal_path_max_rows = Int(get(run_config, "terminal_path_audit_max_rows", 100_000))
virtual_flow_inlet_length_cm = Float64(get(
    run_config, "virtual_flow_inlet_length_cm", 1.0e-5))
max_anchor_gap_cm = env_float("VTS_MAX_ANCHOR_GAP_CM",
    Float64(get(run_config, "max_anchor_gap_cm", 0.5)))
max_target_graph_snap_cm = env_float("VTS_MAX_TARGET_GRAPH_SNAP_CM",
    Float64(get(run_config, "max_target_graph_snap_cm", 0.5)))
min_graph_component_fraction = Float64(get(
    run_config, "min_graph_largest_component_fraction", 0.95))
max_unclaimed_target_fraction = Float64(get(
    run_config, "max_unclaimed_target_fraction", 0.02))
require_six_face_connected_route_graph = Bool(get(
    run_config, "require_six_face_connected_route_graph", true))
require_six_face_connected_route_graph || error(
    "Coronary production requires a six-face connectivity-preserving route graph")
domain_component_policy = String(get(
    run_config, "domain_component_policy", "full_mask"))
domain_component_policy == "largest_six_face_component" || error(
    "Coronary production requires " *
    "domain_component_policy=largest_six_face_component")
minimum_largest_domain_component_fraction = Float64(get(
    run_config, "minimum_largest_domain_component_fraction", 0.99))
0.0 <= minimum_largest_domain_component_fraction <= 1.0 || error(
    "minimum_largest_domain_component_fraction must lie in [0, 1]")
use_astar_routing = env_bool("VTS_USE_ASTAR_ROUTING",
    Bool(get(run_config, "use_astar_routing", false)))
use_astar_routing || error(
    "Coronary terminal-tip construction requires obstacle-aware A* routing " *
    "from the first predicted branch")
exhaustive_frontier_search = Bool(get(
    run_config, "exhaustive_frontier_search", false))
exhaustive_frontier_search || error(
    "Coronary production requires finite exhaustive owner-frontier search; " *
    "a bounded farthest-point pool cannot certify physical saturation")
max_new_branches = env_int("VTS_MAX_NEW_BRANCHES_PER_TREE", config.max_new_branches_per_tree)
coverage_stride = env_int("VTS_COVERAGE_STRIDE", config.coverage_stride)
graph_stride = env_int("VTS_GRAPH_STRIDE", config.graph_stride)
frontier_batch = env_int("VTS_FRONTIER_BATCH", config.frontier_batch)
checkpoint_dir = get(ENV, "VTS_CHECKPOINT_DIR", joinpath(output_dir, "checkpoints"))
checkpoint_interval = env_float("VTS_CHECKPOINT_INTERVAL_SECONDS", 1800.0)
checkpoint_keep = env_int("VTS_CHECKPOINT_KEEP", 1_000_000)
checkpoint_keep > 0 || error("VTS_CHECKPOINT_KEEP must be positive")
growth_checkpoint_path = strip(get(ENV, "VTS_GROWTH_CHECKPOINT_PATH", ""))
growth_checkpoint_path = isempty(growth_checkpoint_path) ? "" :
    abspath(growth_checkpoint_path)

isfile(config_path) || error("Configuration does not exist: $(config_path)")
isfile(nrb_path) || error("XCAT input does not exist: $(nrb_path)")
config.growth_mode == :continue_from_xcat ||
    error("Coronary production requires continue_from_xcat")
config.subdivision_terminal_diameter_cm == final_terminal_cm || error(
    "Config subdivision target $(config.subdivision_terminal_diameter_cm * 1e4) um does not equal required $(final_terminal_um) um")
construction_levels = murray_binary_subdivision_levels(
    config.terminal_diameter_cm, final_terminal_cm; gamma=config.murray_gamma)
required_construction_cm = final_terminal_cm *
    2.0^(construction_levels / config.murray_gamma)
subdivision_diameter_ratio = 2.0^(-1.0 / config.murray_gamma)
subdivision_path_reach_cm = subdivision_ld_ratio * sum(
    config.terminal_diameter_cm * subdivision_diameter_ratio^level
    for level in 1:construction_levels)
config.terminal_diameter_cm > final_terminal_cm || error(
    "The compact routed terminal diameter must exceed the final demand diameter")
all(spec.root_diameter_override_cm == 0.0 for spec in config.vessel_trees) || error(
    "root_diameter_override_cm must be zero: supplied XCAT diameters are immutable")
coverage_stride > 0 || error("VTS_COVERAGE_STRIDE must be positive")
graph_stride > 0 || error("VTS_GRAPH_STRIDE must be positive")
max_new_branches >= 0 || error("VTS_MAX_NEW_BRANCHES_PER_TREE must be nonnegative")
max_anchor_gap_cm > 0.0 || error("VTS_MAX_ANCHOR_GAP_CM must be positive for A* routing")
max_target_graph_snap_cm >= 0.0 || error("VTS_MAX_TARGET_GRAPH_SNAP_CM must be nonnegative")
max_projected_csv_gib > 0.0 || error("VTS_MAX_PROJECTED_CSV_GIB must be positive")
virtual_flow_inlet_length_cm > 1.0e-6 || error(
    "virtual_flow_inlet_length_cm must exceed 1e-6 cm")
if require_coverage && String(get(run_config, "coverage_basis", "")) ==
        "demand_conditioned_construction_envelope"
    isapprox(config.target_p95_distance_cm, subdivision_path_reach_cm;
        rtol=1.0e-10, atol=1.0e-12) || error(
        "p95 coverage target must equal the one-path subdivision reach " *
        "$(subdivision_path_reach_cm) cm")
    isapprox(config.target_max_distance_cm, 2.0 * subdivision_path_reach_cm;
        rtol=1.0e-10, atol=1.0e-12) || error(
        "max coverage target must equal two subdivision path reaches " *
        "$(2.0 * subdivision_path_reach_cm) cm")
end

actual_nrb_sha256 = sha256_file(nrb_path)
isempty(expected_nrb_sha256) || actual_nrb_sha256 == expected_nrb_sha256 || error(
    "XCAT SHA-256 mismatch: expected $(expected_nrb_sha256), got $(actual_nrb_sha256)")

if use_gpu
    @eval using CUDA
    # CUDA is loaded dynamically so CPU-only smoke runs need not initialize it.
    # Invoke newly loaded methods in the latest world to avoid Julia's dynamic
    # import world-age boundary inside `main`.
    Base.invokelatest(CUDA.functional) ||
        error("CUDA was requested but is not functional")
    cuda_device = Base.invokelatest(CUDA.device)
    cuda_device_name = Base.invokelatest(CUDA.name, cuda_device)
    println("[gpu] device=$(cuda_device_name)")
elseif require_gpu
    error("Production configuration requires a GPU; VTS_USE_GPU=false is not allowed")
else
    println("[gpu] disabled (reduced/smoke execution)")
end

mkpath(output_dir)
mkpath(checkpoint_dir)
manifest_path = joinpath(output_dir, "run_manifest.toml")
require_new_file(manifest_path)

println("=" ^ 72)
println("FullVascularTreeSim coronary arterial 8 um workflow")
println("config: $(config_path)")
println("XCAT: $(nrb_path)")
println("XCAT SHA-256: $(actual_nrb_sha256)")
println("output: $(output_dir)")
println("GPU: $(use_gpu)")
println("subdivision path reach: $(subdivision_path_reach_cm * 10) mm")
!isempty(growth_checkpoint_path) &&
    println("growth checkpoint source: $(growth_checkpoint_path)")
println("full scientific gates: coverage=$(require_coverage), zero-unplaceable=$(require_zero_unplaceable)")
println("=" ^ 72)
flush(stdout)

surfaces = parse_xcat_nrb(nrb_path)
objects = xcat_object_dict(surfaces)
required_surfaces = unique(vcat(
    [config.outer_surface, config.reference_surface],
    config.cavity_surfaces,
    reduce(vcat, (spec.surface_names for spec in config.vessel_trees); init=String[])))
missing_surfaces = filter(name -> !haskey(objects, name), required_surfaces)
isempty(missing_surfaces) ||
    error("Required XCAT surfaces are missing: $(join(missing_surfaces, ", "))")

println("[domain] building myocardium shell")
full_domain = build_voxel_shell_domain_floodfill(
    objects[config.outer_surface],
    [objects[name] for name in config.cavity_surfaces];
    coordinate_scale=config.coordinate_scale,
    voxel_spacing_cm=config.voxel_spacing_cm,
    outer_samples=config.outer_samples,
    cavity_samples=config.cavity_samples,
    dilation_radius=config.dilation_radius,
    tube_cavity_max_distance_cm=config.tube_cavity_max_distance_cm,
    coarse_seed_cm=config.coarse_seed_cm)
full_domain_voxels = count(full_domain.mask)
full_domain_voxels > 0 || error("Full myocardium domain is empty")
println("[domain] selecting largest six-face tissue component")
domain_restriction = restrict_domain_to_largest_component(full_domain;
    minimum_fraction=minimum_largest_domain_component_fraction)
domain = domain_restriction.domain
domain_component_path = joinpath(output_dir, "domain_components.csv")
excluded_domain_path = joinpath(output_dir, "excluded_domain_voxels.csv")
write_domain_component_summary_csv(domain_component_path, domain_restriction)
excluded_written = write_excluded_domain_voxels_csv(
    excluded_domain_path, full_domain, domain)
excluded_written == domain_restriction.excluded_voxels || error(
    "Excluded-domain voxel export did not conserve the restriction")
domain_component_sha256 = sha256_file(domain_component_path)
excluded_domain_sha256 = sha256_file(excluded_domain_path)
full_domain = nothing
GC.gc()
domain_voxels = count(domain.mask)
domain_voxels > 0 || error("Myocardium domain is empty")
myocardium_volume_cm3 = domain_volume_cm3(domain)
final_supply_radius_cm = equivalent_sphere_supply_radius_cm(
    myocardium_volume_cm3, demand_target_count)
maximum_endpoint_offset_cm =
    endpoint_offset_radius_multiplier * final_supply_radius_cm
println("[domain] full_voxels=$(full_domain_voxels) " *
    "eligible_voxels=$(domain_voxels) " *
    "excluded_voxels=$(domain_restriction.excluded_voxels) " *
    "components=$(domain_restriction.component_count) " *
    "largest_fraction=$(domain_restriction.largest_component_fraction) " *
    "spacing_cm=$(domain.spacing_cm) volume_cm3=$(myocardium_volume_cm3)")
println("[demand] targets=$(demand_target_count), sampling=$(demand_sampling_method), " *
    "representative_volume_mm3=$(1000 * myocardium_volume_cm3 / demand_target_count), " *
    "equivalent_sphere_radius_mm=$(10 * final_supply_radius_cm)")
flush(stdout)

vessel_surface_names = unique(vcat(
    [config.reference_surface],
    reduce(vcat, (spec.surface_names for spec in config.vessel_trees); init=String[])))
centerlines = [xcat_centerline_from_surface(objects[name]) for name in vessel_surface_names]
xcat_trees = build_vessel_trees(centerlines, config)
trees = Dict{String, GrowthTree}()
fixed_references = Dict{String, Any}()
for spec in config.vessel_trees
    haskey(xcat_trees, spec.name) || error("Could not construct XCAT tree $(spec.name)")
    tree = growth_tree_from_xcat(spec.name, xcat_trees[spec.name];
        terminal_diameter_cm=config.terminal_diameter_cm,
        root_diameter_cm=spec.root_capacity_diameter_cm > 0.0 ?
            spec.root_capacity_diameter_cm : nothing,
        root_capacity_diameter_mode=spec.root_capacity_diameter_mode)
    assert_tree_topology!(tree)
    trees[spec.name] = tree
    fixed_references[spec.name] = fixed_segment_geometry_snapshot(tree)
    println("[XCAT] $(spec.name): $(length(tree.segment_start)) fixed segments; capacity prior=$(tree.root_diameter_cm * 10) mm")
end
sort(collect(keys(trees))) == sort(required_names) || error(
    "Expected trees $(join(required_names, ",")), got $(join(sort(collect(keys(trees))), ","))")

checkpoint_source_sha256 = ""
checkpoint_source_round = 0
checkpoint_total_added = Dict{String, Int}()
accepted_compact_checkpoint_path = ""
accepted_compact_checkpoint_sha256 = ""
accepted_compact_checkpoint_round = 0
accepted_compact_checkpoint_total_added = Dict{String, Int}()
graph_points = coverage_target_points_blockwise(domain;
    block_size=graph_stride)
graph_points = VascularTreeSim._jitter_points_in_domain(graph_points, domain;
    max_jitter_cm=config.graph_jitter_cm,
    rng=Random.MersenneTwister(config.graph_jitter_seed))
tree_weights = Dict(spec.name => spec.target_flow_ml_min
    for spec in config.vessel_trees if spec.target_flow_ml_min > 0.0)
territory_weights = Dict(spec.name => spec.root_capacity_diameter_cm
    for spec in config.vessel_trees if spec.root_capacity_diameter_cm > 0.0)
route_graph = nothing
if isempty(growth_checkpoint_path)
    coverage_points = coverage_target_points_blockwise(domain;
        block_size=coverage_stride)
    println("[growth] coverage_points=$(size(coverage_points, 1)) graph_points=$(size(graph_points, 1)) max_new_branches_per_tree=$(max_new_branches)")
    flush(stdout)

    progress_csv = joinpath(output_dir, "growth_progress.csv")
    require_new_file(progress_csv)

    route_graph, _, stats = Base.invokelatest(grow_trees_mcp!, trees, domain;
        coverage_points_cm=coverage_points,
        graph_points_cm=graph_points,
        effective_supply_radius_cm=config.effective_supply_radius_cm,
        capillary_diameter_cm=config.capillary_diameter_cm,
        max_new_branches_per_tree=max_new_branches,
        graph_neighbors=config.graph_neighbors,
        min_frontier_separation_cm=config.min_frontier_separation_cm,
        max_path_nodes=config.max_path_nodes,
        frontier_batch=frontier_batch,
        gamma=config.murray_gamma,
        proximal_gamma=config.proximal_murray_gamma,
        murray_transition_diameter_cm=config.murray_transition_diameter_cm,
        smooth_passes=config.smooth_passes,
        spline_density=config.spline_density,
        max_segment_length_cm=config.max_segment_length_cm,
        target_p95_distance_cm=config.target_p95_distance_cm,
        target_max_distance_cm=config.target_max_distance_cm,
        coverage_distance_mode=compact_coverage_distance_mode,
        stop_on_coverage_goal=true,
        max_stall_rounds=config.max_stall_rounds,
        stall_warmup_rounds=config.stall_warmup_rounds,
        turn_penalty=config.turn_penalty,
        route_shell_balance_weight=config.route_shell_balance_weight,
        anchor_split_range=config.anchor_split_range,
        terminal_bifurcation_split_fraction=config.terminal_bifurcation_split_fraction,
        graph_jitter_cm=0.0,
        graph_jitter_seed=config.graph_jitter_seed,
        use_gpu=use_gpu,
        use_indexed_anchor=true,
        use_astar_routing=use_astar_routing,
        frontier_candidate_factor=64,
        exhaustive_frontier_search=exhaustive_frontier_search,
        component_reachability=true,
        ensure_six_face_graph_connectivity=
            require_six_face_connected_route_graph,
        graph_connectivity_block_size=graph_stride,
        max_anchor_gap_cm=max_anchor_gap_cm,
        precompute_target_graph_indices=true,
        max_target_graph_snap_cm=max_target_graph_snap_cm,
        min_graph_largest_component_fraction=min_graph_component_fraction,
        max_unclaimed_target_fraction=max_unclaimed_target_fraction,
        tree_weights=isempty(tree_weights) ? nothing : tree_weights,
        territory_weights=isempty(territory_weights) ? nothing : territory_weights,
        hydraulic_cost_weight=config.hydraulic_cost_weight,
        hydraulic_rank_candidate_factor=config.hydraulic_rank_candidate_factor,
        hydraulic_reference_length_cm=config.hydraulic_reference_length_cm,
        hydraulic_existing_path_weight=config.hydraulic_existing_path_weight,
        min_hydraulic_score_cm=config.min_hydraulic_score_cm,
        max_new_branch_resistance_rel=config.max_new_branch_resistance_rel,
        max_terminal_path_resistance_rel=config.max_terminal_path_resistance_rel,
        blood_viscosity_poise=config.blood_viscosity_poise,
        min_initial_territory_fraction=config.min_initial_territory_fraction,
        max_initial_territory_points_per_tree=config.max_initial_territory_points_per_tree,
        maintain_initial_territory_floor=config.maintain_initial_territory_floor,
        progress_csv_path=progress_csv,
        checkpoint_dir=checkpoint_dir,
        checkpoint_interval_seconds=checkpoint_interval,
        checkpoint_keep=checkpoint_keep)
    global_stats = stats["__global__"]
else
    isfile(growth_checkpoint_path) || error(
        "Growth checkpoint does not exist: $(growth_checkpoint_path)")
    checkpoint_source_sha256 = sha256_file(growth_checkpoint_path)
    payload = open(Serialization.deserialize, growth_checkpoint_path)
    get(payload, "schema_version", 0) == 1 || error(
        "Unsupported growth checkpoint schema")
    Symbol(String(get(payload, "coverage_distance_mode", "unspecified"))) ===
        compact_coverage_distance_mode || error(
        "Growth checkpoint coverage observable does not match required " *
        "$(compact_coverage_distance_mode); a centerline-optimized scaffold " *
        "cannot be promoted to terminal-tip coverage")
    checkpoint_names = sort(String.(get(payload, "tree_names", String[])))
    checkpoint_names == sort(required_names) || error(
        "Growth checkpoint trees $(checkpoint_names) do not match $(sort(required_names))")
    loaded_trees = get(payload, "trees", nothing)
    loaded_trees isa AbstractDict || error("Growth checkpoint has no tree payload")
    trees = Dict{String, GrowthTree}(
        String(name) => tree for (name, tree) in loaded_trees)
    checkpoint_source_round = Int(get(payload, "round", 0))
    checkpoint_source_round > 0 || error("Growth checkpoint round is invalid")
    checkpoint_total_added = Dict{String, Int}(
        String(name) => Int(value)
        for (name, value) in get(payload, "total_added", Dict()))
    checkpoint_p95 = Float64(get(payload, "current_p95_cm", Inf))
    checkpoint_max = Float64(get(payload, "current_max_cm", Inf))
    checkpoint_coverage =
        checkpoint_p95 <= config.target_p95_distance_cm &&
        checkpoint_max <= config.target_max_distance_cm
    global_stats = (
        stop_reason="loaded_validated_growth_checkpoint",
        coverage_goal_reached=checkpoint_coverage,
        p95=checkpoint_p95,
        max=checkpoint_max,
    )
    println("[growth-checkpoint] round=$(checkpoint_source_round) " *
        "sha256=$(checkpoint_source_sha256) added=$(checkpoint_total_added) " *
        "p95_mm=$(checkpoint_p95 * 10) max_mm=$(checkpoint_max * 10)")
end

println("[growth] stop_reason=$(global_stats.stop_reason) p95_mm=$(global_stats.p95 * 10) max_mm=$(global_stats.max * 10)")
compact_domain_audits = Dict{String, Any}()
for name in required_names
    assert_tree_topology!(trees[name])
    assert_fixed_segment_geometry_preserved!(trees[name], fixed_references[name])
    assert_fixed_segment_capacity!(trees[name];
        gamma=config.murray_gamma,
        proximal_gamma=config.proximal_murray_gamma,
        transition_diameter_cm=config.murray_transition_diameter_cm)
    domain_audit = assert_growth_domain!(trees[name], domain;
        max_xcat_entry_gap_cm=max_anchor_gap_cm)
    compact_domain_audits[name] = Dict{String, Any}(
        "valid" => domain_audit.valid,
        "predicted_segments" => domain_audit.predicted_segments,
        "allowed_xcat_entries" => domain_audit.allowed_xcat_entries,
        "invalid_count" => domain_audit.invalid_count,
        "max_invalid_length_cm" => domain_audit.max_invalid_length_cm,
    )
end
require_coverage && !global_stats.coverage_goal_reached && error(
    "Production coverage goal was not reached (stop_reason=$(global_stats.stop_reason), p95=$(global_stats.p95 * 10) mm, max=$(global_stats.max * 10) mm)")

# Preserve the first fully accepted scaffold before demand-guided refinement.
# This is deliberately written only after every compact topology, immutable
# XCAT, Murray-capacity, domain-capsule, and coverage gate above has passed.
if isempty(growth_checkpoint_path)
    accepted_compact_checkpoint_path = joinpath(
        output_dir, "accepted_compact_growth_checkpoint.jls")
    accepted_compact_checkpoint_round = global_stats.rounds
    accepted_compact_checkpoint_total_added = Dict(
        name => stats[name].added for name in required_names)
    write_validated_compact_growth_checkpoint(
        accepted_compact_checkpoint_path, trees;
        round_num=accepted_compact_checkpoint_round,
        total_added=accepted_compact_checkpoint_total_added,
        current_p95_cm=global_stats.p95,
        current_max_cm=global_stats.max,
        coverage_distance_mode=compact_coverage_distance_mode,
        stop_reason=global_stats.stop_reason)
    accepted_compact_checkpoint_sha256 =
        sha256_file(accepted_compact_checkpoint_path)
else
    accepted_compact_checkpoint_path = growth_checkpoint_path
    accepted_compact_checkpoint_sha256 = checkpoint_source_sha256
    accepted_compact_checkpoint_round = checkpoint_source_round
    accepted_compact_checkpoint_total_added = copy(checkpoint_total_added)
end
println("[growth-checkpoint] accepted compact scaffold path=" *
    "$(accepted_compact_checkpoint_path) sha256=" *
    "$(accepted_compact_checkpoint_sha256)")

# Final outlet locations are a deterministic quadrature of the complete
# myocardium, not random bifurcation endpoints. Partition the common quadrature
# once so LAD/LCX/RCA demand sets are disjoint and exactly conserve demand.
println("[demand] constructing deterministic $(demand_sampling_method) quadrature")
demand_points = sample_domain_points(domain, demand_target_count;
    method=Symbol(demand_sampling_method))
demand_points_sha256 = bytes2hex(SHA.sha256(
    reinterpret(UInt8, vec(demand_points))))
ordered_trees = GrowthTree[trees[name] for name in required_names]
ordered_territory_weights = Float64[
    get(territory_weights, name, 1.0) for name in required_names]
demand_partition = nothing
demand_points_by_tree = Dict{String, Matrix{Float64}}()
nearest_terminal_audits = Dict{String, Any}()
refinement_history = Dict{String, Any}()
refinement_total_added = Dict(name => 0 for name in required_names)
new_terminal_capacity_float = murray_terminal_capacity(
    config.terminal_diameter_cm, final_terminal_cm;
    gamma=config.murray_gamma,
    proximal_gamma=config.proximal_murray_gamma,
    transition_diameter_cm=config.murray_transition_diameter_cm)
new_terminal_capacity = floor(Int, new_terminal_capacity_float +
    16eps(max(new_terminal_capacity_float, 1.0)))
new_terminal_capacity > 0 || error(
    "The compact terminal diameter provides zero final-demand capacity")

for audit_round in 0:maximum_demand_refinement_rounds
    ordered_trees = GrowthTree[trees[name] for name in required_names]
    demand_partition = partition_demand_points_by_tree(
        ordered_trees, demand_points;
        weights=ordered_territory_weights,
        names=required_names)
    sum(demand_partition.counts) == demand_target_count || error(
        "Coronary territory partition did not conserve final demand")
    demand_points_by_tree = Dict{String, Matrix{Float64}}(
        name => demand_partition.points_by_tree[index]
        for (index, name) in enumerate(required_names))
    partition_round_path = joinpath(output_dir,
        "coronary_demand_partition_round$(lpad(audit_round, 3, '0')).csv")
    write_demand_partition_audit_csv(
        partition_round_path, demand_partition.audits)

    proposals_by_tree = Dict{String, Matrix{Float64}}()
    all_terminal_gates_pass = true
    for name in required_names
        audit = nearest_terminal_demand_audit(
            trees[name], demand_points_by_tree[name];
            target_diameter_cm=final_terminal_cm,
            gamma=config.murray_gamma,
            proximal_gamma=config.proximal_murray_gamma,
            transition_diameter_cm=config.murray_transition_diameter_cm,
            skip_xcat=true)
        nearest_terminal_audits[name] = audit
        terminal_audit_path = joinpath(output_dir,
            "$(lowercase(name))_nearest_terminal_demand_round" *
            "$(lpad(audit_round, 3, '0')).csv")
        write_terminal_demand_audit_csv(terminal_audit_path, audit)
        isempty(audit.empty_terminals) || error(
            "$(name) has $(length(audit.empty_terminals)) compact terminal(s) " *
            "with no production demand at round $(audit_round). Redundant " *
            "compact branches must be explained or pruned explicitly; they " *
            "may not be hidden by demand transport.")
        capacity_pass = isempty(audit.overloaded_terminals)
        p95_pass = !require_coverage ||
            audit.p95_distance_cm <= config.target_p95_distance_cm
        max_pass = !require_coverage ||
            audit.max_distance_cm <= config.target_max_distance_cm
        println("[terminal-demand-audit] $(name) round=$(audit_round) " *
            "terminals=$(length(audit.terminals)) demand=$(sum(audit.counts)) " *
            "overloaded=$(length(audit.overloaded_terminals)) " *
            "max_utilization=$(round(audit.max_capacity_utilization; digits=6)) " *
            "p95_mm=$(round(10 * audit.p95_distance_cm; digits=6)) " *
            "max_mm=$(round(10 * audit.max_distance_cm; digits=6))")
        if capacity_pass && p95_pass && max_pass
            proposals_by_tree[name] = Matrix{Float64}(undef, 0, 3)
            continue
        end
        all_terminal_gates_pass = false
        demand_refinement_enabled || error(
            "$(name) nearest-terminal demand gates failed and " *
            "demand_guided_compact_refinement=false")
        audit_round < maximum_demand_refinement_rounds || error(
            "Demand-guided compact refinement exhausted " *
            "$(maximum_demand_refinement_rounds) rounds without satisfying " *
            "$(name) capacity/locality gates")
        proposal = propose_terminal_refinement_points(
            demand_points_by_tree[name], audit;
            new_terminal_capacity=new_terminal_capacity,
            target_p95_distance_cm=require_coverage ?
                config.target_p95_distance_cm : Inf,
            target_max_distance_cm=require_coverage ?
                config.target_max_distance_cm : Inf,
            maximum_new_sites=maximum_demand_refinement_sites_per_round)
        proposals_by_tree[name] = proposal.points_cm
        println("[terminal-demand-refinement] $(name) ideal_new_sites=" *
            "$(size(proposal.points_cm, 1)) ideal_p95_mm=" *
            "$(10 * proposal.p95_distance_cm) ideal_max_mm=" *
            "$(10 * proposal.max_distance_cm)")
    end
    all_terminal_gates_pass && break

    refinement_round = audit_round + 1
    refinement_caps = Dict(name => size(proposals_by_tree[name], 1)
        for name in required_names)
    total_refinement_sites = sum(values(refinement_caps))
    0 < total_refinement_sites <=
        maximum_demand_refinement_sites_per_round * length(required_names) ||
        error("Demand refinement proposal count is outside its resource guard")
    refinement_points = reduce(vcat,
        (proposals_by_tree[name] for name in required_names))
    proposal_path = joinpath(output_dir,
        "demand_refinement_proposals_round" *
        "$(lpad(refinement_round, 3, '0')).csv")
    write_refinement_proposal_csv(proposal_path, proposals_by_tree)
    refinement_progress_path = joinpath(output_dir,
        "demand_refinement_growth_round" *
        "$(lpad(refinement_round, 3, '0')).csv")
    refinement_checkpoint_dir = joinpath(output_dir,
        "demand_refinement_checkpoints_round" *
        "$(lpad(refinement_round, 3, '0'))")
    route_graph, _, refinement_stats = Base.invokelatest(
        grow_trees_mcp!, trees, domain;
        coverage_points_cm=refinement_points,
        graph_points_cm=graph_points,
        effective_supply_radius_cm=0.0,
        capillary_diameter_cm=config.capillary_diameter_cm,
        max_new_branches_per_tree=refinement_caps,
        graph_neighbors=config.graph_neighbors,
        min_frontier_separation_cm=config.min_frontier_separation_cm,
        max_path_nodes=config.max_path_nodes,
        frontier_batch=config.frontier_batch,
        gamma=config.murray_gamma,
        proximal_gamma=config.proximal_murray_gamma,
        murray_transition_diameter_cm=config.murray_transition_diameter_cm,
        smooth_passes=config.smooth_passes,
        spline_density=config.spline_density,
        max_segment_length_cm=config.max_segment_length_cm,
        target_p95_distance_cm=Inf,
        target_max_distance_cm=Inf,
        coverage_distance_mode=compact_coverage_distance_mode,
        stop_on_coverage_goal=false,
        max_stall_rounds=0,
        stall_warmup_rounds=0,
        turn_penalty=config.turn_penalty,
        route_shell_balance_weight=config.route_shell_balance_weight,
        anchor_split_range=config.anchor_split_range,
        terminal_bifurcation_split_fraction=
            config.terminal_bifurcation_split_fraction,
        graph_jitter_cm=0.0,
        graph_jitter_seed=config.graph_jitter_seed,
        snap_terminal_to_target=refinement_snap_terminal_to_proposal,
        max_terminal_snap_cm=max_target_graph_snap_cm,
        use_gpu=use_gpu,
        use_indexed_anchor=true,
        use_astar_routing=refinement_use_astar_routing,
        frontier_candidate_factor=64,
        exhaustive_frontier_search=exhaustive_frontier_search,
        component_reachability=true,
        ensure_six_face_graph_connectivity=
            require_six_face_connected_route_graph,
        graph_connectivity_block_size=graph_stride,
        max_anchor_gap_cm=max_anchor_gap_cm,
        precompute_target_graph_indices=true,
        max_target_graph_snap_cm=max_target_graph_snap_cm,
        min_graph_largest_component_fraction=min_graph_component_fraction,
        max_unclaimed_target_fraction=0.0,
        tree_weights=isempty(tree_weights) ? nothing : tree_weights,
        territory_weights=isempty(territory_weights) ? nothing :
            territory_weights,
        hydraulic_cost_weight=config.hydraulic_cost_weight,
        hydraulic_rank_candidate_factor=
            config.hydraulic_rank_candidate_factor,
        hydraulic_reference_length_cm=
            config.hydraulic_reference_length_cm,
        hydraulic_existing_path_weight=
            config.hydraulic_existing_path_weight,
        min_hydraulic_score_cm=config.min_hydraulic_score_cm,
        max_new_branch_resistance_rel=
            config.max_new_branch_resistance_rel,
        max_terminal_path_resistance_rel=
            config.max_terminal_path_resistance_rel,
        blood_viscosity_poise=config.blood_viscosity_poise,
        min_initial_territory_fraction=0.0,
        max_initial_territory_points_per_tree=0,
        maintain_initial_territory_floor=false,
        progress_csv_path=refinement_progress_path,
        checkpoint_dir=refinement_checkpoint_dir,
        checkpoint_interval_seconds=checkpoint_interval,
        checkpoint_keep=checkpoint_keep)
    refinement_global = refinement_stats["__global__"]
    refinement_added = Dict(name => refinement_stats[name].added
        for name in required_names)
    total_refinement_added = sum(values(refinement_added))
    total_refinement_added > 0 || error(
        "Demand-guided compact refinement round $(refinement_round) made no " *
        "physically admissible progress; the repeated exact demand audit " *
        "cannot improve")
    for name in required_names
        refinement_total_added[name] += refinement_added[name]
        assert_tree_topology!(trees[name])
        assert_fixed_segment_geometry_preserved!(
            trees[name], fixed_references[name])
        assert_fixed_segment_capacity!(trees[name];
            gamma=config.murray_gamma,
            proximal_gamma=config.proximal_murray_gamma,
            transition_diameter_cm=config.murray_transition_diameter_cm)
    end
    refinement_history["round_$(lpad(refinement_round, 3, '0'))"] = Dict(
        "proposal_csv" => basename(proposal_path),
        "progress_csv" => basename(refinement_progress_path),
        "proposed_by_tree" => refinement_caps,
        "added_by_tree" => refinement_added,
        "total_proposed" => total_refinement_sites,
        "total_added" => total_refinement_added,
        "unfilled_obstacle_free_proposals" =>
            refinement_global.branch_cap_unfilled,
        "acceptance_rule" => "Proposal count is not conserved. Only physically admissible branches are retained; demand is repartitioned and the exact nearest-terminal capacity/p95/maximum gates are recomputed before acceptance.",
        "growth_stop_reason" => refinement_global.stop_reason,
    )
end

demand_partition_path = joinpath(output_dir,
    "coronary_demand_partition_audit.csv")
write_demand_partition_audit_csv(
    demand_partition_path, demand_partition.audits)
if require_coverage
    for audit in demand_partition.audits
        audit.p95_distance_cm <= config.target_p95_distance_cm || error(
            "Dense demand p95 for $(audit.name) is " *
            "$(10 * audit.p95_distance_cm) mm, above the declared " *
            "construction envelope $(10 * config.target_p95_distance_cm) mm")
        audit.max_distance_cm <= config.target_max_distance_cm || error(
            "Dense demand maximum for $(audit.name) is " *
            "$(10 * audit.max_distance_cm) mm, above the declared " *
            "construction envelope $(10 * config.target_max_distance_cm) mm")
    end
end

if route_graph === nothing
    println("[graph] rebuilding deterministic route graph for checkpoint export")
    route_graph = build_domain_graph(graph_points, domain;
        k=config.graph_neighbors,
        shell_balance_weight=config.route_shell_balance_weight,
        ensure_six_face_connectivity=
            require_six_face_connected_route_graph,
        connectivity_block_size=graph_stride)
end
route_graph_labels, route_graph_component_count =
    VascularTreeSim.graph_connected_components(route_graph)
route_graph_component_count == 1 || error(
    "Topology-preserving production route graph has " *
    "$(route_graph_component_count) components")
all(==(1), route_graph_labels) || error(
    "Production route-graph component labels are inconsistent")
route_graph_node_count = length(route_graph.points)
route_graph_edge_count = sum(length, route_graph.neighbors) ÷ 2
println("[graph-topology] accepted production graph nodes=" *
    "$(route_graph_node_count) edges=$(route_graph_edge_count) components=1")
flush(stdout)

# Normalize only roots that would otherwise serialize as multiple disconnected
# FlowContrastSim roots. This occurs after growth, so the numerical inlet cannot
# attract branches, and before subdivision/Murray recomputation, so its diameter
# is derived consistently from downstream demand.
virtual_flow_inlet_added = Dict{String, Bool}()
for name in required_names
    tree = trees[name]
    added = normalize_flow_root!(tree;
        inlet_length_cm=virtual_flow_inlet_length_cm)
    virtual_flow_inlet_added[name] = added
    assert_tree_topology!(tree)
    assert_fixed_segment_geometry_preserved!(tree, fixed_references[name])
    added && println(
        "[flow-root] $(name): added $(virtual_flow_inlet_length_cm * 1e4) um numerical inlet")
end

plans = Dict{String, Any}()
expected_leaves = Dict{String, Int128}()
projected_logical_rows = Int128(0)
for name in required_names
    tree = trees[name]
    expected = size(demand_points_by_tree[name], 1)
    eligible = count(eachindex(tree.vertices)) do vertex
        isempty(tree.children[vertex]) || return false
        segment = tree.incoming_segment[vertex]
        segment > 0 && !tree.is_xcat[segment]
    end
    plan = prepare_streamed_terminal_subdivision!(tree;
        target_diameter_cm=final_terminal_cm,
        gamma=config.murray_gamma,
        proximal_gamma=config.proximal_murray_gamma,
        transition_diameter_cm=config.murray_transition_diameter_cm,
        ld_ratio=subdivision_ld_ratio,
        clip_below_diameter_cm=config.subdivision_clip_below_diameter_cm,
        clip_orientation_attempts=clip_attempts,
        skip_xcat=true,
        domain=domain,
        routing_graph=route_graph,
        maximum_nearest_reassignments=maximum_nearest_reassignments,
        maximum_demand_endpoint_offset_cm=maximum_endpoint_offset_cm,
        target_points_cm=demand_points_by_tree[name])
    plan.leaf_terminals == expected || error(
        "$(name) demand conservation failed: expected $(expected), planned $(plan.leaf_terminals)")
    require_zero_unplaceable && plan.clipped_branches != 0 && error(
        "$(name) has $(plan.clipped_branches) unplaceable subdivision branches")
    plan.capacity_reassigned_targets == 0 || error(
        "$(name) transported $(plan.capacity_reassigned_targets) demand points " *
        "away from their nearest compact-terminal territory")
    if require_coverage
        plan.p95_assignment_distance_cm <= config.target_p95_distance_cm || error(
            "$(name) terminal-assignment p95 exceeds the construction envelope")
        plan.max_assignment_distance_cm <= config.target_max_distance_cm || error(
            "$(name) terminal-assignment maximum exceeds the construction envelope")
    end
    plan.max_territory_projection_cm <= maximum_endpoint_offset_cm || error(
        "$(name) territory projection exceeds one final supply radius")
    plan.max_demand_endpoint_offset_cm <= maximum_endpoint_offset_cm || error(
        "$(name) collision-driven endpoint offset exceeds one final supply radius")
    plans[name] = plan
    expected_leaves[name] = Int128(plan.leaf_terminals)
    projected_logical_rows += length(tree.segment_start) + Int128(plan.generated_segments)
    println("[plan] $(name): eligible_compact_terminals=$(eligible), " *
        "final_demand_outlets=$(plan.leaf_terminals), " *
        "generated_segments=$(plan.generated_segments), " *
        "capacity_spare=$(plan.capacity_spare), " *
        "p95_assignment_mm=$(10 * plan.p95_assignment_distance_cm), " *
        "max_assignment_mm=$(10 * plan.max_assignment_distance_cm), " *
        "unplaceable=$(plan.clipped_branches)")
end

projected_csv_gib = Float64(projected_logical_rows * estimated_bytes_per_row) / 2.0^30
println("[storage] projected logical rows=$(projected_logical_rows), conservative CSV estimate=$(round(projected_csv_gib; digits=2)) GiB")
projected_csv_gib <= max_projected_csv_gib || error(
    "Projected CSV size $(projected_csv_gib) GiB exceeds VTS_MAX_PROJECTED_CSV_GIB=$(max_projected_csv_gib)")

tree_manifest = Dict{String, Any}()
for name in required_names
    tree = trees[name]
    lower = lowercase(name)
    full_csv = joinpath(output_dir, "$(lower)_segments.csv")
    partial_csv = full_csv * ".partial"
    require_new_file(full_csv)
    export_stats = write_streamed_subdivided_arterial_csv(
        partial_csv, name, tree, [tree], [0], [plans[name]];
        target_diameter_cm=final_terminal_cm,
        gamma=config.murray_gamma,
        proximal_gamma=config.proximal_murray_gamma,
        transition_diameter_cm=config.murray_transition_diameter_cm,
        ld_ratio=subdivision_ld_ratio,
        max_ld_ratio=config.subdivision_max_ld_ratio,
        clip_below_diameter_cm=config.subdivision_clip_below_diameter_cm,
        clip_orientation_attempts=clip_attempts,
        skip_xcat=true,
        domain=domain,
        chunk_rows=1_000_000)
    mv(partial_csv, full_csv)

    hemodynamic_csv = joinpath(output_dir, "$(lower)_hemodynamic_diagnostic.csv")
    topology_csv = joinpath(output_dir, "$(lower)_compact_topology_audit.csv")
    terminal_path_csv = joinpath(output_dir, "$(lower)_compact_terminal_path_audit.csv")
    root_csv = joinpath(output_dir, "$(lower)_compact_root_territory_audit.csv")
    diameter_csv = joinpath(output_dir, "$(lower)_compact_diameter_order_audit.csv")
    fixed_csv = joinpath(output_dir, "$(lower)_fixed_xcat_input.csv")
    for path in (hemodynamic_csv, topology_csv, terminal_path_csv, root_csv,
                 diameter_csv, fixed_csv)
        require_new_file(path)
    end
    write_hemodynamic_tree_csv(hemodynamic_csv, name, tree;
        min_explicit_diameter_um=flow_explicit_min_um,
        viscosity_poise=config.blood_viscosity_poise)
    write_flow_topology_audit_csv(topology_csv, name, tree;
        viscosity_poise=config.blood_viscosity_poise)
    write_terminal_path_audit_csv(terminal_path_csv, name, tree;
        max_rows=terminal_path_max_rows,
        include_path_segments=false,
        viscosity_poise=config.blood_viscosity_poise)
    write_root_territory_audit_csv(root_csv, name, tree)
    write_diameter_order_audit_csv(diameter_csv, name, tree;
        viscosity_poise=config.blood_viscosity_poise)
    write_fixed_input_csv(fixed_csv, name, fixed_references[name])

    tree_manifest[name] = Dict(
        "flow_csv" => basename(full_csv),
        "flow_csv_rows" => export_stats.rows,
        "flow_csv_bytes" => filesize(full_csv),
        "final_predicted_leaves" => string(expected_leaves[name]),
        "compact_segments" => length(tree.segment_start),
        "fixed_xcat_segments" => count(tree.is_xcat),
        "virtual_flow_inlet_added" => virtual_flow_inlet_added[name],
        "virtual_flow_inlet_length_cm" =>
            virtual_flow_inlet_added[name] ? virtual_flow_inlet_length_cm : 0.0,
        "generated_logical_subdivision_segments" => plans[name].generated_segments,
        "unplaceable_subdivision_branches" => plans[name].clipped_branches,
        "demand_points" => plans[name].leaf_terminals,
        "demand_fraction" => plans[name].leaf_terminals / demand_target_count,
        "demand_partition_normalized_weight" =>
            demand_partition.audits[findfirst(==(name), required_names)].normalized_weight,
        "demand_partition_p50_distance_mm" =>
            10.0 * demand_partition.audits[findfirst(==(name), required_names)].p50_distance_cm,
        "demand_partition_p95_distance_mm" =>
            10.0 * demand_partition.audits[findfirst(==(name), required_names)].p95_distance_cm,
        "demand_partition_max_distance_mm" =>
            10.0 * demand_partition.audits[findfirst(==(name), required_names)].max_distance_cm,
        "total_terminal_murray_capacity" => string(plans[name].total_terminal_capacity),
        "terminal_murray_capacity_spare" => string(plans[name].capacity_spare),
        "nearest_terminal_reassigned_demands" =>
            plans[name].capacity_reassigned_targets,
        "assignment_p50_distance_mm" =>
            10.0 * plans[name].p50_assignment_distance_cm,
        "assignment_p95_distance_mm" =>
            10.0 * plans[name].p95_assignment_distance_cm,
        "assignment_max_distance_mm" =>
            10.0 * plans[name].max_assignment_distance_cm,
        "territory_projected_demand_endpoints" =>
            plans[name].territory_projected_demand_endpoints,
        "max_territory_projection_mm" =>
            10.0 * plans[name].max_territory_projection_cm,
        "collision_displaced_demand_endpoints" =>
            plans[name].displaced_demand_endpoints,
        "max_demand_endpoint_offset_mm" =>
            10.0 * plans[name].max_demand_endpoint_offset_cm,
        "graph_routed_groups" => plans[name].graph_routed_groups,
        "graph_waypoint_segments" => plans[name].graph_waypoint_segments,
        "compact_lumen_territory_exceptions" =>
            plans[name].compact_lumen_territory_exceptions,
        "final_nearest_terminal_demand_points" =>
            sum(nearest_terminal_audits[name].counts),
        "final_nearest_terminal_count" =>
            length(nearest_terminal_audits[name].terminals),
        "final_empty_terminal_territories" =>
            length(nearest_terminal_audits[name].empty_terminals),
        "final_overloaded_terminal_territories" =>
            length(nearest_terminal_audits[name].overloaded_terminals),
        "final_max_terminal_capacity_utilization" =>
            nearest_terminal_audits[name].max_capacity_utilization,
        "final_nearest_terminal_p50_distance_mm" =>
            10.0 * nearest_terminal_audits[name].p50_distance_cm,
        "final_nearest_terminal_p95_distance_mm" =>
            10.0 * nearest_terminal_audits[name].p95_distance_cm,
        "final_nearest_terminal_max_distance_mm" =>
            10.0 * nearest_terminal_audits[name].max_distance_cm,
        "hemodynamic_diagnostic" => basename(hemodynamic_csv),
        "compact_topology_audit" => basename(topology_csv),
        "fixed_input_audit" => basename(fixed_csv),
    )
    println("[export] $(name): $(export_stats.rows) rows -> $(full_csv)")
    flush(stdout)
end

manifest = Dict{String, Any}(
    "status" => "geometry_export_complete_pending_full_csv_audit",
    "created_at" => string(now()),
    "repository" => "FullVascularTreeSim.jl",
    "scope" => "LAD_LCX_RCA_arterial_prediction_only",
    "scientific_interpretation" => "physics-constrained hypothesis; not measured ground truth and not a completed artery-vein circulation",
    "config_path" => config_path,
    "xcat_path" => nrb_path,
    "xcat_sha256" => actual_nrb_sha256,
    "xcat_fixed_geometry_immutable" => true,
    "flow_root_normalization" => "When multiple segments leave one anatomical root vertex, a labelled 0.1 um numerical inlet is prepended so FlowContrastSim reconstructs one connected root; it is not XCAT anatomy.",
    "virtual_flow_inlet_length_cm" => virtual_flow_inlet_length_cm,
    "final_terminal_diameter_um" => final_terminal_um,
    "subdivision_mode" => subdivision_mode,
    "subdivision_length_to_diameter" => subdivision_ld_ratio,
    "subdivision_path_reach_cm" => subdivision_path_reach_cm,
    "subdivision_path_reach_interpretation" => "Reference Euclidean scaffold-coverage threshold obtained by summing hypothetical L/D=12 symmetric Murray levels; it is not a proof of, or generator for, demand-conditioned path length.",
    "coverage_basis" => String(get(run_config, "coverage_basis", "configured_absolute_distance")),
    "coverage_goal_required" => require_coverage,
    "coverage_goal_reached" => global_stats.coverage_goal_reached,
    "growth_stop_reason" => global_stats.stop_reason,
    "growth_p95_mm" => global_stats.p95 * 10.0,
    "growth_max_mm" => global_stats.max * 10.0,
    "growth_checkpoint_source" => growth_checkpoint_path,
    "growth_checkpoint_sha256" => checkpoint_source_sha256,
    "growth_checkpoint_round" => checkpoint_source_round,
    "growth_checkpoint_total_added" => checkpoint_total_added,
    "accepted_compact_growth_checkpoint" =>
        accepted_compact_checkpoint_path,
    "accepted_compact_growth_checkpoint_sha256" =>
        accepted_compact_checkpoint_sha256,
    "accepted_compact_growth_checkpoint_round" =>
        accepted_compact_checkpoint_round,
    "accepted_compact_growth_checkpoint_total_added" =>
        accepted_compact_checkpoint_total_added,
    "checkpoint_keep" => checkpoint_keep,
    "compact_growth_domain_audits" => compact_domain_audits,
    "graph_jitter_cm" => config.graph_jitter_cm,
    "require_six_face_connected_route_graph" =>
        require_six_face_connected_route_graph,
    "route_graph_connectivity_proof" => "One representative is required for every occupied coarse block; every within-block six-face tissue component is represented; already legal graph edges are unioned; remaining quotient groups are joined by deterministic chains of positive-face-adjacent myocardial voxel centers; final graph component count must equal one.",
    "route_graph_connectivity_block_size" => graph_stride,
    "route_graph_node_count" => route_graph_node_count,
    "route_graph_edge_count" => route_graph_edge_count,
    "route_graph_component_count" => route_graph_component_count,
    "max_unclaimed_target_fraction" => max_unclaimed_target_fraction,
    "domain_component_policy" => domain_component_policy,
    "domain_connectivity" => "six_face_voxel",
    "domain_component_count" => domain_restriction.component_count,
    "minimum_largest_domain_component_fraction" =>
        minimum_largest_domain_component_fraction,
    "largest_domain_component_fraction" =>
        domain_restriction.largest_component_fraction,
    "full_domain_voxels" => domain_restriction.full_voxels,
    "eligible_domain_voxels" =>
        domain_restriction.largest_component_voxels,
    "excluded_domain_voxels" => domain_restriction.excluded_voxels,
    "full_domain_volume_cm3" => domain_restriction.full_volume_cm3,
    "excluded_domain_volume_cm3" => domain_restriction.excluded_volume_cm3,
    "domain_components_csv" => basename(domain_component_path),
    "domain_components_csv_sha256" => domain_component_sha256,
    "excluded_domain_voxels_csv" => basename(excluded_domain_path),
    "excluded_domain_voxels_csv_sha256" => excluded_domain_sha256,
    "domain_policy_interpretation" => "The modeled myocardium is declared one connected tissue compartment. Only the largest positive-face-connected voxel component is eligible for routing and demand; edge/corner contacts have zero shared area. Excluded voxels are preserved in the hashed CSV.",
    "demand_sampling_method" => demand_sampling_method,
    "demand_target_count" => demand_target_count,
    "demand_points_sha256" => demand_points_sha256,
    "demand_partition_audit" => basename(demand_partition_path),
    "demand_partition_rule" => "argmin_i distance(point, complete_tree_i) / normalized_root_capacity_diameter_i; input-order tie break",
    "demand_partition_exactly_conserved" =>
        sum(demand_partition.counts) == demand_target_count,
    "morphometric_reference" => "Mittal et al., Ann Biomed Eng 2005, doi:10.1007/s10439-005-5758-z; porcine whole-coronary reconstruction, used only as a provisional segment-count prior",
    "morphometric_reference_segments_by_tree" =>
        morphometric_reference_segments,
    "morphometric_binary_equivalent_outlets" =>
        morphometric_binary_equivalent_outlets,
    "morphometric_prior_is_human_ground_truth" => false,
    "myocardium_volume_cm3" => myocardium_volume_cm3,
    "representative_volume_per_demand_mm3" =>
        1000.0 * myocardium_volume_cm3 / demand_target_count,
    "equivalent_sphere_supply_radius_mm" => 10.0 * final_supply_radius_cm,
    "maximum_nearest_demand_reassignments" => maximum_nearest_reassignments,
    "maximum_endpoint_offset_supply_radius_multiplier" =>
        endpoint_offset_radius_multiplier,
    "maximum_endpoint_offset_mm" => 10.0 * maximum_endpoint_offset_cm,
    "demand_guided_compact_refinement_enabled" =>
        demand_refinement_enabled,
    "compact_coverage_distance_mode" =>
        String(compact_coverage_distance_mode),
    "exhaustive_frontier_search" => exhaustive_frontier_search,
    "compact_coverage_rule" => "Weighted complete-centerline distance selects LAD/LCX/RCA territory; distance to predicted compact terminal tips selects growth frontiers and the compact p95/maximum stop gate. Exact BCC nearest-terminal capacity and locality are re-audited before distal construction.",
    "maximum_demand_refinement_rounds" =>
        maximum_demand_refinement_rounds,
    "maximum_demand_refinement_sites_per_round" =>
        maximum_demand_refinement_sites_per_round,
    "refinement_use_astar_routing" => refinement_use_astar_routing,
    "refinement_snap_terminal_to_proposal" =>
        refinement_snap_terminal_to_proposal,
    "refinement_terminal_location_rule" => "Compact refinement terminals end on the nearest legal topology-preserving graph voxel (bounded by max_target_graph_snap_cm); obstacle-free proposal coordinates are not conserved outlets. Exact demand partition, capacity, and distance gates are recomputed after every partial refinement round.",
    "demand_refinement_new_terminal_capacity" =>
        new_terminal_capacity,
    "demand_refinement_total_added_by_tree" =>
        refinement_total_added,
    "demand_refinement_history" => refinement_history,
    "explicit_capillary_plexus_modeled" => false,
    "explicit_coronary_veins_modeled" => false,
    "projected_csv_gib" => projected_csv_gib,
    "flowsim_loader" => "FlowContrastSim.load_tree(name, <tree>_segments.csv); parent_segment_id is authoritative",
    "trees" => tree_manifest,
)
atomic_toml(manifest_path, manifest)

println("=" ^ 72)
println("Geometry export complete. Run scripts/audit_coronary_flow_csv.py on all three *_segments.csv files before promotion.")
println("FlowContrastSim input directory: $(output_dir)")
println("Manifest: $(manifest_path)")
println("=" ^ 72)
return manifest
end

main()
