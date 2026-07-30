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
        "BCC stage profiling requires exactly one visible GPU")
    get(ENV, "CUDA_DEVICE_ORDER", "") == "PCI_BUS_ID" || error(
        "CUDA_DEVICE_ORDER=PCI_BUS_ID is required")
    physical = strip(get(ENV, "VTS_PHYSICAL_GPUS", ""))
    get(ENV, "CUDA_VISIBLE_DEVICES", "") == physical || error(
        "CUDA_VISIBLE_DEVICES must equal VTS_PHYSICAL_GPUS")
    expected = lowercase(replace(strip(get(
        ENV, "VTS_EXPECTED_GPU_UUID", "")), r"^GPU-"i => ""))
    observed = lowercase(string(CUDA.uuid(only(devices))))
    !isempty(expected) && observed == expected || error(
        "visible CUDA UUID does not match VTS_EXPECTED_GPU_UUID")
    return physical, observed
end

function domain_from_payload(payload)
    mask = payload["domain_mask"]::BitArray{3}
    origin = payload["domain_origin_cm"]::SVector{3, Float64}
    spacing = payload["domain_spacing_cm"]::SVector{3, Float64}
    dummy_grid = VTS.PointCloudGrid(
        1.0, (0.0, 0.0, 0.0), (1, 1, 1),
        Dict{Int, Vector{Int}}())
    return VTS.VoxelShellDomain(
        mask, origin, spacing,
        origin + 0.5 .* spacing .* SVector{3, Float64}(size(mask)),
        zeros(0, 3), zeros(0, 3),
        Matrix{Float64}[], Matrix{Float64}[],
        dummy_grid, VTS.PointCloudGrid[])
end

function main()
    length(ARGS) in (1, 2) || error(
        "usage: profile_bcc_sampling_stages.jl ROUTE_GRAPH_JLS " *
        "[TERMINAL_COUNT]")
    graph_path = abspath(ARGS[1])
    requested = length(ARGS) == 2 ? parse(Int, ARGS[2]) : 2_545_000
    physical, uuid = checked_gpu!()
    payload = open(deserialize, graph_path)
    payload isa Dict || error("route graph checkpoint lacks domain payload")
    domain = domain_from_payload(payload)

    foreground = UInt32[]
    foreground_seconds = @elapsed foreground =
        VTS._mask_foreground_indices(domain.mask)
    bounds = nothing
    bounds_seconds = @elapsed bounds =
        VTS._mask_foreground_bounds(domain.mask, foreground)
    lattice_spacing_cm = NaN
    base_count = 0
    ideal_spacing_cm = NaN
    tuning_seconds = @elapsed begin
        lattice_spacing_cm, base_count, ideal_spacing_cm =
            VTS._bcc_spacing_at_or_below_count(domain, requested, bounds)
    end
    points = Matrix{Float64}(undef, requested, 3)
    fill_seconds = @elapsed VTS._fill_bcc_lattice_points!(
        points, domain, lattice_spacing_cm, bounds, base_count)

    deficit = requested - base_count
    lo, hi = VTS._bcc_physical_bounds(domain, bounds)
    max_extent_cm = maximum(hi[axis] - lo[axis] for axis in 1:3)
    max_ring = ceil(Int, max_extent_cm / lattice_spacing_cm) + 2
    completion = nothing
    completion_seconds = @elapsed completion =
        VTS._gpu_complete_bcc_from_foreground(
            domain, foreground, lattice_spacing_cm, max_ring, deficit)
    CUDA.synchronize()
    repeated_completion = nothing
    repeated_completion_seconds = @elapsed repeated_completion =
        VTS._gpu_complete_bcc_from_foreground(
            domain, foreground, lattice_spacing_cm, max_ring, deficit)
    CUDA.synchronize()
    repeated_completion.selected_indices == completion.selected_indices ||
        error("repeated BCC completion changed its selected sequence")
    repeated_completion.insertion_distance2 ==
        completion.insertion_distance2 || error(
            "repeated BCC completion changed its insertion distances")

    println("[bcc-stage-profile]")
    println("physical_gpu=$(physical)")
    println("cuda_uuid=$(uuid)")
    println("mask_voxels=$(length(domain.mask))")
    println("foreground_voxels=$(length(foreground))")
    println("requested=$(requested)")
    println("base_count=$(base_count)")
    println("deficit=$(deficit)")
    println("spacing_mm=$(10lattice_spacing_cm)")
    println("ideal_spacing_mm=$(10ideal_spacing_cm)")
    println("foreground_seconds=$(foreground_seconds)")
    println("bounds_seconds=$(bounds_seconds)")
    println("lattice_tuning_seconds=$(tuning_seconds)")
    println("lattice_fill_seconds=$(fill_seconds)")
    println("gpu_completion_seconds=$(completion_seconds)")
    println("gpu_repeated_completion_seconds=" *
        string(repeated_completion_seconds))
    println("profiled_total_seconds=" * string(
        foreground_seconds + bounds_seconds + tuning_seconds +
        fill_seconds + completion_seconds))
    println("completion_backend=$(completion.backend)")
end

main()
