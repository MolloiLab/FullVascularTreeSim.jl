using CUDA
using LinearAlgebra
using StaticArrays
using VascularTreeSim

CUDA.functional() || error("CUDA is not functional")
length(collect(CUDA.devices())) == 4 || error(
    "validation requires exactly four visible CUDA devices")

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
        gpu_device_count=use_gpu ? 4 : 1,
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

println("MULTIGPU_HIERARCHY_PASS segments=$(length(gpu_tree.segment_start)) " *
        "terminals=$(gpu_stats.predicted_terminal_count) " *
        "batches=$(gpu_stats.planned_construction_batches) " *
        "gpu_pairs=$(gpu_stats.gpu_collision_pairs) " *
        "prepare_seconds=$(gpu_stats.growth_prepare_seconds) " *
        "commit_seconds=$(gpu_stats.growth_commit_seconds)")
