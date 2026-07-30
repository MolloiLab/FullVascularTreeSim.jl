#!/usr/bin/env julia

using CUDA
using Serialization
using StaticArrays
using VascularTreeSim

const VTS = VascularTreeSim

function checked_gpu!()
    CUDA.functional() || error("CUDA is not functional")
    VTS.gpu_available() || error(
        "VascularTreeSim CUDA extension is inactive")
    devices = collect(CUDA.devices())
    length(devices) == 1 || error(
        "BCC validation requires exactly one visible GPU")
    physical_gpu = get(ENV, "VTS_PHYSICAL_GPUS", "")
    occursin(r"^[0-9]+$", physical_gpu) || error(
        "VTS_PHYSICAL_GPUS must identify one checked physical GPU")
    get(ENV, "CUDA_DEVICE_ORDER", "") == "PCI_BUS_ID" || error(
        "CUDA_DEVICE_ORDER=PCI_BUS_ID is required")
    get(ENV, "CUDA_VISIBLE_DEVICES", "") == physical_gpu || error(
        "CUDA_VISIBLE_DEVICES must equal the checked physical GPU index")
    expected_uuid = lowercase(replace(strip(get(
        ENV, "VTS_EXPECTED_GPU_UUID", "")), r"^GPU-"i => ""))
    isempty(expected_uuid) && error(
        "VTS_EXPECTED_GPU_UUID must record the adjacent NVML UUID")
    observed_uuid = lowercase(string(CUDA.uuid(only(devices))))
    observed_uuid == expected_uuid || error(
        "CUDA UUID $(observed_uuid) does not match NVML UUID " *
        "$(expected_uuid)")
    return physical_gpu, observed_uuid
end

function domain_from_route_payload(payload)
    payload isa Dict || error(
        "route graph payload does not contain its voxel-domain contract")
    mask = payload["domain_mask"]::BitArray{3}
    origin_cm = payload["domain_origin_cm"]::SVector{3, Float64}
    spacing_cm = payload["domain_spacing_cm"]::SVector{3, Float64}
    dummy_grid = VTS.PointCloudGrid(
        1.0, (0.0, 0.0, 0.0), (1, 1, 1),
        Dict{Int, Vector{Int}}())
    return VTS.VoxelShellDomain(
        mask, origin_cm, spacing_cm,
        origin_cm + 0.5 .* spacing_cm .* SVector{3, Float64}(size(mask)),
        zeros(0, 3), zeros(0, 3),
        Matrix{Float64}[], Matrix{Float64}[],
        dummy_grid, VTS.PointCloudGrid[])
end

function main()
    length(ARGS) in (1, 2) || error(
        "usage: validate_gpu_bcc_completion.jl ROUTE_GRAPH_JLS " *
        "[POINT_COUNT]")
    graph_path = abspath(ARGS[1])
    point_count = length(ARGS) == 2 ? parse(Int, ARGS[2]) : 100_000
    point_count > 0 || error("POINT_COUNT must be positive")
    physical_gpu, observed_uuid = checked_gpu!()
    payload = open(deserialize, graph_path)
    domain = domain_from_route_payload(payload)

    # Compile the reduction and update kernel outside the measured run. These
    # scores contain an exact tie, so this also checks the lowest-index rule.
    warm_candidates = [
        0.0 0.0 0.0
        1.0 0.0 0.0
        0.0 1.0 0.0
        0.0 0.0 1.0
    ]
    warm_scores = [1.0, 2.0, 2.0, 0.5]
    warm = VTS._gpu_complete_bcc_farthest_points(
        warm_candidates, warm_scores, 2)
    warm.selected_indices == [2, 3] || error(
        "GPU BCC completion does not preserve the lowest-index tie rule")

    cpu_points = nothing
    cpu_seconds = @elapsed cpu_points = VTS.sample_domain_points(
        domain, point_count; method=:bcc, use_gpu=false)
    gpu_points = nothing
    gpu_seconds = @elapsed gpu_points = VTS.sample_domain_points(
        domain, point_count; method=:bcc, use_gpu=true,
        gpu_device_count=1)

    size(cpu_points) == size(gpu_points) || error(
        "CPU and GPU BCC outputs have different shapes")
    mismatch = findfirst(
        index -> cpu_points[index] != gpu_points[index],
        eachindex(cpu_points))
    mismatch === nothing || error(
        "CPU/GPU BCC sequence differs at linear element $(mismatch): " *
        "cpu=$(cpu_points[mismatch]) gpu=$(gpu_points[mismatch])")
    println("[gpu-bcc-validation] valid=true physical_gpu=$(physical_gpu) " *
        "uuid=$(observed_uuid) points=$(point_count) " *
        "cpu_seconds=$(round(cpu_seconds; digits=6)) " *
        "gpu_seconds=$(round(gpu_seconds; digits=6)) " *
        "speedup=$(round(cpu_seconds / gpu_seconds; digits=4)) " *
        "exact_sequence=true")
end

main()
