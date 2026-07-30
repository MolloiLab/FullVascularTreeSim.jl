using CUDA
using StaticArrays
using VascularTreeSim

CUDA.functional() || error("CUDA is not functional")
const GPU_DEVICE_COUNT = parse(Int, get(ENV, "VTS_GPU_DEVICE_COUNT", "1"))
GPU_DEVICE_COUNT >= 1 || error("VTS_GPU_DEVICE_COUNT must be positive")
length(collect(CUDA.devices())) == GPU_DEVICE_COUNT || error(
    "validation requires exactly $(GPU_DEVICE_COUNT) visible CUDA devices")

tree = GrowthTree(
    "gpu_pool",
    SVector{3, Float64}[
        SVector(0.0, 0.0, 0.0),
        SVector(1.0, 0.0, 0.0),
    ],
    [0, 1], [0, 1], [Int[2], Int[]],
    [1], [2], [0.1], ["xcat"], Bool[true], [0, 0],
    0.01, 1, 0.1)
index = VascularTreeSim.build_segment_index(tree)
state = VascularTreeSim.GrowthCollisionState(
    tree;
    use_gpu=true,
    segment_index=index,
    gpu_device_count=GPU_DEVICE_COUNT,
    gpu_min_pairs=1,
    gpu_source_mode=:always)
pool = state.gpu_state

try
    length(pool.states) == GPU_DEVICE_COUNT || error(
        "collision pool did not create $(GPU_DEVICE_COUNT) replicas")
    results = Vector{Tuple{Bool, Bool}}(undef, 32)
    @sync for task in 1:32
        Threads.@spawn begin
            near = VascularTreeSim._gpu_growth_pair_maybe_collisions(
                pool,
                SVector{3, Float64}[SVector(0.5, -0.01, 0.0)],
                SVector{3, Float64}[SVector(0.5, 0.01, 0.0)],
                Float64[0.01], Int32[1], Int32[1])
            far = VascularTreeSim._gpu_growth_pair_maybe_collisions(
                pool,
                SVector{3, Float64}[SVector(0.5, 1.0, 0.0)],
                SVector{3, Float64}[SVector(0.5, 2.0, 0.0)],
                Float64[0.01], Int32[1], Int32[1])
            results[task] = (only(near), only(far))
        end
    end
    all(result -> result == (true, false), results) || error(
        "concurrent multi-GPU pair screening disagreed with expected capsules")

    VascularTreeSim._gpu_update_growth_collision_state!(
        pool,
        index.ax, index.ay, index.az,
        index.bx, index.by, index.bz,
        Float64[0.05], Int[1])

    obstacle = (
        name="external_test",
        tree=tree,
        segment_index=index,
        radii_cm=Float64[0.05],
        maximum_radius_cm=0.05,
        gpu_state=pool,
    )
    external_result =
        VascularTreeSim._growth_gpu_external_route_edge_screen!(
            VascularTreeSim.GrowthRoutingCache(),
            SVector{3, Float64}[
                SVector(0.5, -0.01, 0.0),
                SVector(0.5, 1.0, 0.0),
            ],
            SVector{3, Float64}[
                SVector(0.5, 0.01, 0.0),
                SVector(0.5, 2.0, 0.0),
            ],
            0.01, (obstacle,))
    external_result == BitVector([true, false]) || error(
        "external artery/vein GPU screen returned $(external_result)")

    devices = String[string(replica.device) for replica in pool.states]
    println("GPU_POOL_PASS replicas=$(GPU_DEVICE_COUNT) " *
            "concurrent_tasks=32 devices=" * join(devices, ','))
finally
    VascularTreeSim._gpu_free_growth_collision_state!(pool)
end
