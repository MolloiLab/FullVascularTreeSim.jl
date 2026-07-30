#!/usr/bin/env julia

using CUDA
using Serialization
using StaticArrays
using VascularTreeSim

const VTS = VascularTreeSim

function checked_gpu!()
    CUDA.functional() || error("CUDA is not functional")
    VTS.gpu_available() || error("VascularTreeSim CUDA extension is inactive")
    devices = collect(CUDA.devices())
    length(devices) == 1 || error(
        "heart capsule-domain validation requires one visible GPU")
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

function domain_from_route_payload(payload)
    mask = BitArray(payload["domain_mask"])
    origin = SVector{3, Float64}(payload["domain_origin_cm"])
    spacing = SVector{3, Float64}(payload["domain_spacing_cm"])
    dims = size(mask)
    center = origin + 0.5 .* spacing .* SVector{3, Float64}(dims)
    empty_grid = VTS.PointCloudGrid(
        1.0, (0.0, 0.0, 0.0), (1, 1, 1),
        Dict{Int, Vector{Int}}())
    return VTS.VoxelShellDomain(
        mask, origin, spacing, center,
        zeros(0, 3), zeros(0, 3),
        Matrix{Float64}[], Matrix{Float64}[],
        empty_grid, VTS.PointCloudGrid[])
end

function unique_graph_segments(graph)
    edge_count = sum(length, graph.neighbors) ÷ 2
    starts_cm = Matrix{Float64}(undef, edge_count, 3)
    stops_cm = similar(starts_cm)
    edge = 0
    for first in eachindex(graph.points)
        for second in graph.neighbors[first]
            first < second || continue
            edge += 1
            starts_cm[edge, :] .= graph.points[first]
            stops_cm[edge, :] .= graph.points[second]
        end
    end
    edge == edge_count || error("route-graph edge count changed")
    return starts_cm, stops_cm
end

function validate_batch(domain, starts_cm, stops_cm, radii_cm, label)
    warm_count = min(length(radii_cm), 4_096)
    warm = VTS._certified_gpu_capsule_domain_screen(
        domain, starts_cm[1:warm_count, :], stops_cm[1:warm_count, :],
        radii_cm[1:warm_count]; use_gpu=true,
        verify_gpu_certificates=true)
    warm.audit.valid || error("$(label) capsule warm-up failed")
    gpu = nothing
    gpu_seconds = @elapsed gpu =
        VTS._certified_gpu_capsule_domain_screen(
            domain, starts_cm, stops_cm, radii_cm; use_gpu=true)
    cpu = nothing
    cpu_seconds = @elapsed cpu =
        VTS._certified_gpu_capsule_domain_screen(
            domain, starts_cm, stops_cm, radii_cm; use_gpu=false)
    gpu.valid == cpu.valid || error(
        "$(label) GPU/CPU capsule-domain decisions differ")
    return (
        label=label,
        gpu=gpu,
        gpu_seconds=gpu_seconds,
        cpu_seconds=cpu_seconds,
    )
end

function main()
    length(ARGS) == 1 || error(
        "usage: validate_heart_capsule_domain.jl ROUTE_GRAPH_JLS")
    uuid = checked_gpu!()
    payload = deserialize(only(ARGS))
    payload isa AbstractDict || error("route-graph payload must be a mapping")
    domain = domain_from_route_payload(payload)
    graph = payload["graph"]
    starts_cm, stops_cm = unique_graph_segments(graph)
    segment_count = size(starts_cm, 1)
    segment_count > 0 || error("heart route graph has no edges")
    all(segment -> VTS._segment_stays_in_voxel_domain(
            domain,
            SVector{3, Float64}(starts_cm[segment, :]),
            SVector{3, Float64}(stops_cm[segment, :])),
        1:segment_count) || error(
        "saved heart route graph contains a centerline-illegal edge")

    terminal_radius_cm = 0.0004
    distal_radii = fill(terminal_radius_cm, segment_count)
    terminal_loads = Int[1, 8, 64, 512, 4_096, 32_768,
        262_144, 2_097_152]
    multiscale_radii = Vector{Float64}(undef, segment_count)
    for segment in 1:segment_count
        load = terminal_loads[mod1(segment, length(terminal_loads))]
        multiscale_radii[segment] = 0.5 *
            VTS.murray_diameter_from_terminals(
                load, 2.0terminal_radius_cm)
    end
    distal = validate_batch(
        domain, starts_cm, stops_cm, distal_radii, :distal_8um)
    multiscale = validate_batch(
        domain, starts_cm, stops_cm, multiscale_radii,
        :murray_multiscale_stress)

    println("[heart-capsule-domain-validation]")
    println("cuda_uuid=$(uuid)")
    println("scope=real_heart_mask_and_route_graph_numerical_validation")
    println("mask_dimensions=$(size(domain.mask))")
    println("foreground_voxels=$(count(domain.mask))")
    println("route_graph_segments=$(segment_count)")
    for result in (distal, multiscale)
        prefix = String(result.label)
        println("$(prefix)_backend=$(result.gpu.audit.backend)")
        println("$(prefix)_gpu_seconds=$(result.gpu_seconds)")
        println("$(prefix)_cpu_seconds=$(result.cpu_seconds)")
        println("$(prefix)_speedup=$(result.cpu_seconds / result.gpu_seconds)")
        println("$(prefix)_gpu_certified_valid=" *
            "$(result.gpu.audit.gpu_certified_valid)")
        println("$(prefix)_cpu_rechecks=$(result.gpu.audit.cpu_rechecks)")
        println("$(prefix)_accepted=$(result.gpu.audit.accepted_segments)")
        println("$(prefix)_rejected=$(result.gpu.audit.rejected_segments)")
        println("$(prefix)_all_results_match_exact_cpu=true")
    end
end

main()
