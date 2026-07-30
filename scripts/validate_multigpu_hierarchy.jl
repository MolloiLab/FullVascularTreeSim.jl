using CUDA
using LinearAlgebra
using Random
using StaticArrays
using VascularTreeSim

CUDA.functional() || error("CUDA is not functional")
const GPU_DEVICE_COUNT = parse(Int, get(ENV, "VTS_GPU_DEVICE_COUNT", "1"))
GPU_DEVICE_COUNT >= 1 || error("VTS_GPU_DEVICE_COUNT must be positive")
length(collect(CUDA.devices())) == GPU_DEVICE_COUNT || error(
    "validation requires exactly $(GPU_DEVICE_COUNT) visible CUDA devices")

spacing = SVector(0.1, 0.1, 0.1)
origin = SVector(0.0, 0.0, 0.0)
mask = trues(20, 20, 3)
dummy_points = reshape([0.0, 0.0, 0.0], 1, 3)
dummy_normals = reshape([1.0, 0.0, 0.0], 1, 3)
dummy_grid = VascularTreeSim._build_point_grid(
    dummy_points, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
domain = VoxelShellDomain(
    mask, origin, spacing, SVector(1.0, 1.0, 0.15),
    dummy_points, dummy_normals,
    Matrix{Float64}[], Matrix{Float64}[],
    dummy_grid, VascularTreeSim.PointCloudGrid[])

function unit_tree(name)
    return GrowthTree(
        name,
        SVector{3, Float64}[
            SVector(0.15, 0.15, 0.15),
            SVector(0.15, 0.45, 0.15),
        ],
        [0, 1], [0, 1], [Int[2], Int[]],
        [1], [2], [0.20], ["supplied_artery"], Bool[true], [0, 0],
        0.02, 1, 0.20)
end

sites_cm = [
    1.35 0.25 0.15
    1.45 0.45 0.15
    1.35 0.65 0.15
    1.45 0.85 0.15
    1.35 1.05 0.15
    1.45 1.25 0.15
    1.35 1.45 0.15
    1.45 1.65 0.15
]
graph_points_cm = voxel_mask_points(domain)

obstacle_tree = GrowthTree(
    "ExternalVein",
    SVector{3, Float64}[
        SVector(0.8, 0.5, 0.15),
        SVector(0.8, 1.3, 0.15),
    ],
    [0, 1], [0, 1], [Int[2], Int[]],
    [1], [2], [0.12], ["fixed_vein"], Bool[true], [0, 0],
    0.02, 1, 0.12)
obstacle_radii_cm = 0.5 .* obstacle_tree.segment_diameter_cm
external_obstacle = (
    name=obstacle_tree.name,
    tree=obstacle_tree,
    segment_index=build_segment_index(obstacle_tree),
    radii_cm=obstacle_radii_cm,
    maximum_radius_cm=maximum(obstacle_radii_cm),
)

function construct(use_gpu::Bool)
    tree = unit_tree(use_gpu ? "HierarchyGPU" : "HierarchyCPU")
    _, _, stats = grow_planned_hierarchy!(
        Dict(tree.name => tree), domain;
        coverage_points_cm=copy(sites_cm),
        planned_frontier_points_cm=copy(sites_cm),
        graph_points_cm=graph_points_cm,
        graph_neighbors=26,
        max_segment_length_cm=0.1,
        max_path_nodes=64,
        smooth_passes=0,
        spline_density=1,
        target_p95_distance_cm=1.0e-10,
        max_anchor_gap_cm=Inf,
        max_terminal_snap_cm=0.2,
        use_gpu=use_gpu,
        gpu_device_count=use_gpu ? GPU_DEVICE_COUNT : 1,
        speculative_batch_size=8,
        gpu_collision_min_pairs=1,
        external_collision_obstacles=(external_obstacle,))
    return tree, stats["__global__"]
end

cpu_tree, cpu_stats = construct(false)
gpu_tree, gpu_stats = construct(true)

cpu_tree.vertices == gpu_tree.vertices || error(
    "CPU/GPU hierarchy vertices differ")
cpu_tree.segment_start == gpu_tree.segment_start || error(
    "CPU/GPU hierarchy starts differ")
cpu_tree.segment_end == gpu_tree.segment_end || error(
    "CPU/GPU hierarchy ends differ")
cpu_tree.segment_diameter_cm == gpu_tree.segment_diameter_cm || error(
    "CPU/GPU hierarchy Murray diameters differ")
gpu_stats.predicted_terminal_count == size(sites_cm, 1) || error(
    "GPU hierarchy terminal count is wrong")
gpu_stats.coverage_goal_reached || error(
    "GPU hierarchy failed its exact coverage gate")
gpu_stats.gpu_collision_pairs > 0 || error(
    "GPU hierarchy did not exercise route-edge capsule screening")
gpu_stats.gpu_epoch_sync_calls > 0 || error(
    "GPU hierarchy did not synchronize a committed construction epoch")
gpu_stats.gpu_epoch_sync_calls <= gpu_stats.planned_construction_batches + 1 ||
    error("GPU hierarchy synchronized more than once per construction epoch")

# Variable-radius speculative screening now receives only the complete sparse
# AABB candidate list. Pair shards use every explicitly visible GPU; device
# positives are advisory and exact CPU precommit remains authoritative.
variable_pair_conflicts =
    VascularTreeSim._gpu_variable_radius_conflict_pairs(
        Int32[1, 1, 2, 3], Int32[2, 3, 3, 4],
        Int32[1, 2, 3, 4, 5],
        Float64[0.0, 0.5, 0.0, 0.5],
        Float64[0.0, -0.5, 2.0, 1.5],
        Float64[0.0, 0.0, 0.0, 0.0],
        Float64[1.0, 0.5, 1.0, 0.5],
        Float64[0.0, 0.5, 2.0, 2.5],
        Float64[0.0, 0.0, 0.0, 0.0],
        Float64[0.1, 0.1, 0.1, 0.1];
        gpu_device_count=GPU_DEVICE_COUNT)
variable_pair_conflicts == Bool[true, false, false, true] || error(
    "distributed sparse variable-radius GPU decisions are incorrect: " *
    string(variable_pair_conflicts))

# Exercise the terminal-local stride-1 fallback itself. The direct coarse
# portal-to-target chord intersects this arterial capsule, while a bounded
# in-domain voxel route exists around it.
refinement_tree = GrowthTree(
    "TerminalRefinementVein",
    SVector{3, Float64}[
        SVector(0.05, 0.05, 0.15),
        SVector(0.15, 0.05, 0.15),
    ],
    [0, 1], [0, 1], [Int[2], Int[]],
    [1], [2], [0.02], ["fixed_vein"], Bool[true], [0, 0],
    0.02, 1, 0.02)
blocking_tree = GrowthTree(
    "TerminalBlockingArtery",
    SVector{3, Float64}[
        SVector(0.65, 0.45, 0.15),
        SVector(0.65, 0.65, 0.15),
    ],
    [0, 1], [0, 1], [Int[2], Int[]],
    [1], [2], [0.06], ["fixed_artery"], Bool[true], [0, 0],
    0.06, 1, 0.06)
blocking_radii_cm = 0.5 .* blocking_tree.segment_diameter_cm
blocking_obstacle = (
    name=blocking_tree.name,
    tree=blocking_tree,
    segment_index=build_segment_index(blocking_tree),
    radii_cm=blocking_radii_cm,
    maximum_radius_cm=maximum(blocking_radii_cm),
)
portal = SVector(0.55, 0.55, 0.15)
target = SVector(0.75, 0.55, 0.15)
terminal_graph = VascularTreeSim.DomainGraph(
    SVector{3, Float64}[portal], [Int[]], [Float64[]])
terminal_sgrid = VascularTreeSim._build_graph_spatial_grid(terminal_graph)
refinement_index = build_segment_index(refinement_tree)

cpu_collision_state = VascularTreeSim.GrowthCollisionState(
    refinement_tree; use_gpu=false, segment_index=refinement_index)
cpu_refinement = VascularTreeSim._planned_refined_terminal_graph_goals(
    refinement_tree, refinement_index, cpu_collision_state,
    terminal_graph, terminal_sgrid, domain, target, 0.01, 0.25;
    external_collision_obstacles=(blocking_obstacle,),
    routing_cache=VascularTreeSim.GrowthRoutingCache())

gpu_collision_state = VascularTreeSim.GrowthCollisionState(
    refinement_tree; use_gpu=true, segment_index=refinement_index,
    gpu_device_count=GPU_DEVICE_COUNT, gpu_min_pairs=1,
    gpu_source_mode=:always)
gpu_obstacles = VascularTreeSim._planned_attach_external_gpu_screens(
    (blocking_obstacle,), GPU_DEVICE_COUNT)
gpu_refinement = Ref{Any}(nothing)
try
    # One identical call per configured replica advances the same-tree and
    # external pools through every visible device. Every replica must return
    # the same exact connector as the CPU reference.
    for replica_trial in 1:GPU_DEVICE_COUNT
        trial = VascularTreeSim._planned_refined_terminal_graph_goals(
            refinement_tree, refinement_index, gpu_collision_state,
            terminal_graph, terminal_sgrid, domain, target, 0.01, 0.25;
            external_collision_obstacles=gpu_obstacles,
            routing_cache=VascularTreeSim.GrowthRoutingCache())
        trial.indices == cpu_refinement.indices || error(
            "CPU/GPU terminal-refinement portals differ on replica trial " *
            string(replica_trial))
        trial.connector_costs_cm == cpu_refinement.connector_costs_cm || error(
            "CPU/GPU terminal-refinement costs differ on replica trial " *
            string(replica_trial))
        trial.connector_paths == cpu_refinement.connector_paths || error(
            "CPU/GPU terminal-refinement paths differ on replica trial " *
            string(replica_trial))
        trial.refinement_diagnostic.gpu_screen_pairs > 0 || error(
            "terminal refinement did not exercise GPU capsule screening on " *
            "replica trial " * string(replica_trial))
        gpu_refinement[] = trial
    end
finally
    VascularTreeSim._planned_free_external_gpu_screens!(gpu_obstacles)
    VascularTreeSim._gpu_free_growth_collision_state!(
        gpu_collision_state.gpu_state)
end
gpu_refinement[] === nothing && error("GPU terminal refinement did not run")

# Randomized completeness test for the append-only swept-cell grid.  A CUDA
# negative is allowed to eliminate work only when the exact CPU capsule test is
# also negative.  Inflated CUDA positives are intentionally permitted because
# authoritative rejection remains on the CPU. One call per configured device
# traverses the round-robin replicas, and the later endpoint motion exercises the monotone
# occupied-cell-union proof rather than only the initial index geometry.
rng = MersenneTwister(20260728)
obstacle_count = 512
query_count = 256
starts = [SVector{3, Float64}(10.0 .* rand(rng, 3))
          for _ in 1:obstacle_count]
stops = [start + SVector{3, Float64}(0.35 .* (rand(rng, 3) .- 0.5))
         for start in starts]
radii = 0.002 .+ 0.028 .* rand(rng, obstacle_count)
query_starts = [SVector{3, Float64}(10.0 .* rand(rng, 3))
                for _ in 1:query_count]
query_stops = [start + SVector{3, Float64}(0.35 .* (rand(rng, 3) .- 0.5))
               for start in query_starts]
query_radii = 0.002 .+ 0.028 .* rand(rng, query_count)
for query in 1:32
    query_starts[query] = starts[query]
    query_stops[query] = stops[query]
    query_radii[query] = radii[query]
end
excluded = Int[500, 501]

function exact_query_collisions(query_starts, query_stops, query_radii,
                                starts, stops, radii, excluded)
    excluded_set = Set(excluded)
    return BitVector([
        any(obstacle -> !(obstacle in excluded_set) &&
            VascularTreeSim._distance_segment_segment_cm(
                query_starts[query], query_stops[query],
                starts[obstacle], stops[obstacle]) <
            (query_radii[query] + radii[obstacle]) * (1.0 - 1.0e-9),
            eachindex(starts))
        for query in eachindex(query_starts)])
end

ax = getindex.(starts, 1); ay = getindex.(starts, 2)
az = getindex.(starts, 3)
bx = getindex.(stops, 1); by = getindex.(stops, 2)
bz = getindex.(stops, 3)
grid_pool = VascularTreeSim._gpu_init_growth_collision_state_pool(
    ax, ay, az, bx, by, bz, radii, GPU_DEVICE_COUNT;
    grid_cell_size_cm=0.25,
    grid_origin_cm=(-1.0, -1.0, -1.0),
    grid_dims=(52, 52, 52))
try
    exact = exact_query_collisions(
        query_starts, query_stops, query_radii,
        starts, stops, radii, excluded)
    for replica_trial in 1:GPU_DEVICE_COUNT
        screened = VascularTreeSim._gpu_growth_queries_maybe_collide_nonlocal(
            grid_pool, query_starts, query_stops, query_radii, excluded)
        all(screened.maybe_collisions[exact]) || error(
            "swept-cell GPU screen produced a false-negative capsule " *
            "decision on replica trial $(replica_trial)")
        any(screened.maybe_collisions) && any(.!screened.maybe_collisions) ||
            error("randomized swept-cell test did not span both outcomes")
        screened.candidate_pairs < screened.exhaustive_pairs || error(
            "swept-cell grid did not prune any obstacle pairs")
    end

    # Move one endpoint far from its original cells.  Expanding the monotone
    # occupied-cell union must keep a collision near the moved endpoint in the
    # search, without deleting any historical entries.
    stops[1] = SVector(9.25, 9.25, 9.25)
    bx[1], by[1], bz[1] = stops[1]
    VascularTreeSim._gpu_update_growth_collision_state!(
        grid_pool, ax, ay, az, bx, by, bz, radii, Int[1])
    moved_queries_a = SVector{3, Float64}[SVector(9.20, 9.20, 9.20)]
    moved_queries_b = SVector{3, Float64}[SVector(9.30, 9.30, 9.30)]
    moved_radii = Float64[0.01]
    moved_exact = exact_query_collisions(
        moved_queries_a, moved_queries_b, moved_radii,
        starts, stops, radii, Int[])
    only(moved_exact) || error(
        "endpoint-motion validator did not create its intended collision")
    for replica_trial in 1:GPU_DEVICE_COUNT
        screened = VascularTreeSim._gpu_growth_queries_maybe_collide_nonlocal(
            grid_pool, moved_queries_a, moved_queries_b, moved_radii, Int[])
        only(screened.maybe_collisions) || error(
            "swept-cell update missed moved endpoint on replica " *
            string(replica_trial))
    end
finally
    VascularTreeSim._gpu_free_growth_collision_state!(grid_pool)
end

# The production linear hierarchy performs one globally unique integer sort.
# Sort disjoint runs on every configured GPU, merge deterministically, and
# require the exact same UInt64 order as the CPU reference.
spatial_keys = UInt64[
    UInt64(index) * UInt64(0x9e3779b97f4a7c15)
    for index in 1:250_000]
shuffle!(rng, spatial_keys)
cpu_spatial_keys = sort(copy(spatial_keys))
gpu_spatial_sort = VascularTreeSim._gpu_sort_unique_spatial_keys(
    spatial_keys, GPU_DEVICE_COUNT)
gpu_spatial_sort.keys == cpu_spatial_keys || error(
    "distributed GPU spatial-key sort differs from exact CPU UInt64 order")
expected_sort_backend = GPU_DEVICE_COUNT == 1 ?
    :gpu_quicksort_cpu_verify :
    :multigpu_quicksort_deterministic_cpu_merge
gpu_spatial_sort.backend === expected_sort_backend || error(
    "spatial-key validation used $(gpu_spatial_sort.backend), expected " *
    string(expected_sort_backend))

println("GPU_HIERARCHY_PASS devices=$(GPU_DEVICE_COUNT) " *
        "segments=$(length(gpu_tree.segment_start)) " *
        "terminals=$(gpu_stats.predicted_terminal_count) " *
        "batches=$(gpu_stats.planned_construction_batches) " *
        "gpu_epoch_sync_calls=$(gpu_stats.gpu_epoch_sync_calls) " *
        "gpu_pairs=$(gpu_stats.gpu_collision_pairs) " *
        "terminal_refinement_pairs=" *
        "$(gpu_refinement[].refinement_diagnostic.gpu_screen_pairs) " *
        "prepare_seconds=$(gpu_stats.growth_prepare_seconds) " *
        "commit_seconds=$(gpu_stats.growth_commit_seconds)")
