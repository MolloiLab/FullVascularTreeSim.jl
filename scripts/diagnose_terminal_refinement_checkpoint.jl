#!/usr/bin/env julia

using VascularTreeSim
using Serialization
using StaticArrays
using LinearAlgebra
using CUDA

length(ARGS) >= 5 || error(
    "usage: diagnose_terminal_refinement_checkpoint.jl OUTPUT_DIR X Y Z RADIUS_CM [RADIUS_CM ...]")

output_dir = abspath(ARGS[1])
target_cm = SVector{3, Float64}(parse.(Float64, ARGS[2:4]))
refinement_radii_cm = parse.(Float64, ARGS[5:end])
all(radius -> isfinite(radius) && radius >= 0.0,
    refinement_radii_cm) || error(
        "diagnostic refinement radii must be finite and nonnegative")

function load_checkpoint_tree(checkpoint_dir::AbstractString)
    pointer_path = joinpath(checkpoint_dir, "latest_hierarchy_checkpoint.txt")
    isfile(pointer_path) || error("missing checkpoint pointer: $(pointer_path)")
    checkpoint_path = strip(read(pointer_path, String))
    payload = open(deserialize, checkpoint_path)
    trees = VascularTreeSim._load_planned_tree_shards(
        checkpoint_dir, payload)
    return only(values(trees)), checkpoint_path
end

route_payload = open(deserialize, joinpath(output_dir, "route_graph.jls"))
graph = route_payload["graph"]::VascularTreeSim.DomainGraph
mask = route_payload["domain_mask"]::BitArray{3}
origin_cm = route_payload["domain_origin_cm"]::SVector{3, Float64}
spacing_cm = route_payload["domain_spacing_cm"]::SVector{3, Float64}
dummy_grid = VascularTreeSim.PointCloudGrid(
    1.0, (0.0, 0.0, 0.0), (1, 1, 1), Dict{Int, Vector{Int}}())
domain = VascularTreeSim.VoxelShellDomain(
    mask, origin_cm, spacing_cm,
    origin_cm + 0.5 .* spacing_cm .* SVector{3, Float64}(size(mask)),
    zeros(0, 3), zeros(0, 3), Matrix{Float64}[], Matrix{Float64}[],
    dummy_grid, VascularTreeSim.PointCloudGrid[])
sgrid = VascularTreeSim._build_graph_spatial_grid(graph)

venous_dir = joinpath(
    output_dir, "checkpoints", "venous", "CoronaryVenousSystem")
venous_tree, venous_checkpoint = load_checkpoint_tree(venous_dir)
venous_index = build_segment_index(venous_tree)
use_gpu = get(ENV, "VTS_DIAGNOSTIC_USE_GPU", "0") == "1"
gpu_device_count = parse(Int, get(ENV, "VTS_GPU_DEVICE_COUNT", "4"))
use_gpu && !CUDA.functional() && error("CUDA diagnostic was requested but is not functional")
use_gpu && length(collect(CUDA.devices())) != gpu_device_count && error(
    "visible CUDA device count does not match VTS_GPU_DEVICE_COUNT")
collision_state = VascularTreeSim.GrowthCollisionState(
    venous_tree;
    use_gpu=use_gpu,
    segment_index=venous_index,
    gpu_device_count=use_gpu ? gpu_device_count : 1,
    gpu_min_pairs=1,
    gpu_source_mode=:always)

external_obstacles = NamedTuple[]
arterial_checkpoints = String[]
for name in ("LAD", "LCX", "RCA")
    checkpoint_dir = joinpath(output_dir, "checkpoints", "arterial", name)
    tree, checkpoint_path = load_checkpoint_tree(checkpoint_dir)
    radii_cm = 0.5 .* tree.segment_diameter_cm
    push!(external_obstacles, (
        name=name,
        tree=tree,
        segment_index=build_segment_index(tree),
        radii_cm=radii_cm,
        maximum_radius_cm=maximum(radii_cm; init=0.0),
    ))
    push!(arterial_checkpoints, checkpoint_path)
end
obstacles = Tuple(external_obstacles)
gpu_obstacles = use_gpu ?
    VascularTreeSim._planned_attach_external_gpu_screens(
        obstacles, gpu_device_count) : obstacles

println("diagnostic_scope=read_only_root_checkpoint_lower_obstacle_bound")
println("venous_checkpoint=$(venous_checkpoint)")
println("arterial_checkpoints=$(join(arterial_checkpoints, ','))")
println("target_cm=$(target_cm)")
println("candidate_radius_cm=0.0004")
println("gpu=$(use_gpu)")

try
    for refinement_radius_cm in refinement_radii_cm
        started_at = time()
        result = VascularTreeSim._planned_refined_terminal_graph_goals(
            venous_tree, venous_index, collision_state,
            graph, sgrid, domain, target_cm, 0.0004,
            refinement_radius_cm;
            external_collision_obstacles=gpu_obstacles,
            routing_cache=VascularTreeSim.GrowthRoutingCache())
        diagnostic = result.refinement_diagnostic
        println("radius_cm=$(refinement_radius_cm) " *
                "goals=$(length(result.indices)) " *
                "reason=$(diagnostic.reason) " *
                "fine_nodes=$(get(diagnostic, :fine_nodes, 0)) " *
                "interface_goals=$(get(diagnostic, :interface_graph_goals, 0)) " *
                "clear_edges=$(get(diagnostic, :clear_edges, 0)) " *
                "target_candidate_edges=$(get(diagnostic, :target_candidate_edges, 0)) " *
                "target_clear_edges=$(get(diagnostic, :target_clear_edges, 0)) " *
                "target_component_nodes=$(get(diagnostic, :target_component_nodes, 0)) " *
                "target_component_fine_nodes=$(get(diagnostic, :target_component_fine_nodes, 0)) " *
                "target_component_interface_nodes=$(get(diagnostic, :target_component_interface_nodes, 0)) " *
                "interface_clear_degree=$(get(diagnostic, :interface_clear_degree, 0)) " *
                "closest_interface_gap_cm=$(get(diagnostic, :closest_interface_gap_cm, Inf)) " *
                "gpu_pairs=$(get(diagnostic, :gpu_screen_pairs, 0)) " *
                "elapsed_seconds=$(round(time() - started_at; digits=6))")
        flush(stdout)
    end
finally
    if use_gpu
        VascularTreeSim._planned_free_external_gpu_screens!(gpu_obstacles)
        collision_state.gpu_state === nothing ||
            VascularTreeSim._gpu_free_growth_collision_state!(
                collision_state.gpu_state)
    end
end
