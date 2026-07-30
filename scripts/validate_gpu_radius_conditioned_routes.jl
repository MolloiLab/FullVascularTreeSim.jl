#!/usr/bin/env julia

using CUDA
using StaticArrays
using VascularTreeSim

const VTS = VascularTreeSim

function checked_gpu!()
    CUDA.functional() || error("CUDA is not functional")
    VTS.gpu_available() || error("VascularTreeSim CUDA extension is inactive")
    devices = collect(CUDA.devices())
    length(devices) == 1 || error(
        "radius-conditioned route validation requires one visible GPU")
    physical_gpu = get(ENV, "VTS_PHYSICAL_GPUS", "")
    occursin(r"^[0-9]+$", physical_gpu) || error(
        "VTS_PHYSICAL_GPUS must identify one checked physical GPU")
    get(ENV, "CUDA_DEVICE_ORDER", "") == "PCI_BUS_ID" || error(
        "CUDA_DEVICE_ORDER=PCI_BUS_ID is required")
    get(ENV, "CUDA_VISIBLE_DEVICES", "") == physical_gpu || error(
        "CUDA_VISIBLE_DEVICES must equal the checked physical GPU")
    expected_uuid = lowercase(replace(strip(get(
        ENV, "VTS_EXPECTED_GPU_UUID", "")), r"^GPU-"i => ""))
    observed_uuid = lowercase(string(CUDA.uuid(only(devices))))
    observed_uuid == expected_uuid || error(
        "visible CUDA UUID does not match the approved NVML UUID")
    return observed_uuid
end

function fixture()
    mask = trues(7, 7, 1)
    mask[4, 3, 1] = false
    empty_grid = VTS.PointCloudGrid(
        1.0, (0.0, 0.0, 0.0), (1, 1, 1),
        Dict{Int, Vector{Int}}())
    domain = VTS.VoxelShellDomain(
        mask,
        SVector(0.0, 0.0, 0.0),
        SVector(1.0, 1.0, 2.0),
        SVector(3.5, 3.5, 1.0),
        zeros(0, 3), zeros(0, 3),
        Matrix{Float64}[], Matrix{Float64}[],
        empty_grid, VTS.PointCloudGrid[])
    screened = (
        starts_cm=[1.5 3.5 1.0],
        stops_cm=[5.5 3.5 1.0],
        start_vertices=Int32[1],
        end_vertices=Int32[2],
        terminal_counts=[1],
        diameters_cm=[1.02],
        terminal_edges=BitVector([true]),
        selected=BitVector([false]),
        requires_constrained_fallback=BitVector([true]),
        hierarchy_audit=(valid=true, terminal_count=1,
            portal_vertex_count=1, topology_binary=true),
        audit=(valid=true,),
    )
    return domain, screened
end

function run_backend(domain, screened; use_gpu::Bool)
    compact = VTS._compact_voxel_routing_domain(domain)
    result = nothing
    seconds = @elapsed result =
        VTS._route_certified_global_fallback_hierarchy(
            screened, [1], compact, domain;
            grid_cell_size_cm=1.1,
            use_gpu=use_gpu,
            maximum_reroute_waves=8)
    result.audit.valid || error("radius-conditioned route did not certify")
    result.audit.positive_radius_voxel_routes_certified || error(
        "route omitted its positive-radius certificate")
    result.audit.radius_domain_reroute_waves >= 1 || error(
        "fixture did not exercise radius-conditioned rerouting")
    first(result.audit.radius_domain_invalid_history) > 0 || error(
        "fixture did not reject its centerline-only shortest path")
    last(result.audit.radius_domain_invalid_history) == 0 || error(
        "final raw route retained a radius-domain failure")
    result.mixed.audit.valid || error(
        "final mixed hierarchy did not certify")
    return result, seconds
end

function main()
    uuid = checked_gpu!()
    domain, screened = fixture()
    # Warm the complete device path before measuring the second execution.
    warm, _ = run_backend(domain, screened; use_gpu=true)
    gpu, gpu_seconds = run_backend(domain, screened; use_gpu=true)
    cpu, cpu_seconds = run_backend(domain, screened; use_gpu=false)
    gpu.routed.points_cm == cpu.routed.points_cm || error(
        "CPU/GPU radius-conditioned route coordinates differ")
    gpu.routed.path_offsets == cpu.routed.path_offsets || error(
        "CPU/GPU radius-conditioned route offsets differ")
    gpu.routed.hierarchy_edge_ids == cpu.routed.hierarchy_edge_ids || error(
        "CPU/GPU radius-conditioned hierarchy identities differ")
    warm.audit.radius_conditioned_forbidden_transitions ==
        gpu.audit.radius_conditioned_forbidden_transitions || error(
        "warmed GPU rerun changed its intrinsic exclusion count")

    println("[gpu-radius-conditioned-route-validation]")
    println("cuda_uuid=$(uuid)")
    println("gpu_seconds=$(gpu_seconds)")
    println("cpu_seconds=$(cpu_seconds)")
    println("gpu_radius_domain_waves=$(gpu.audit.radius_domain_reroute_waves)")
    println("radius_classes=$(gpu.audit.radius_classes)")
    println("radius_conditioned_forbidden_transitions=" *
        "$(gpu.audit.radius_conditioned_forbidden_transitions)")
    println("final_path_primitives=$(gpu.mixed.audit.path_primitives)")
    println("cpu_gpu_geometry_identical=true")
    println("positive_radius_final_certificate=true")
end

main()

