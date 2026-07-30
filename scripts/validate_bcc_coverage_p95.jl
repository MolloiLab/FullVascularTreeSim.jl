#!/usr/bin/env julia

using CUDA
using Serialization
using StaticArrays
using Statistics
using VascularTreeSim

const VTS = VascularTreeSim

function checked_gpu!()
    CUDA.functional() || error("CUDA is not functional")
    VTS.gpu_available() || error(
        "VascularTreeSim CUDA extension is inactive")
    devices = collect(CUDA.devices())
    length(devices) == 1 || error(
        "BCC coverage validation requires exactly one visible GPU")
    physical_gpu = get(ENV, "VTS_PHYSICAL_GPUS", "")
    occursin(r"^[0-9]+$", physical_gpu) || error(
        "VTS_PHYSICAL_GPUS must identify one checked physical GPU")
    get(ENV, "CUDA_DEVICE_ORDER", "") == "PCI_BUS_ID" || error(
        "CUDA_DEVICE_ORDER=PCI_BUS_ID is required")
    get(ENV, "CUDA_VISIBLE_DEVICES", "") == physical_gpu || error(
        "CUDA_VISIBLE_DEVICES must equal the checked physical GPU index")
    expected_uuid = lowercase(replace(strip(get(
        ENV, "VTS_EXPECTED_GPU_UUID", "")), r"^GPU-"i => ""))
    observed_uuid = lowercase(string(CUDA.uuid(only(devices))))
    observed_uuid == expected_uuid || error(
        "CUDA UUID $(observed_uuid) does not match NVML UUID " *
        "$(expected_uuid)")
    return physical_gpu, observed_uuid
end

function domain_from_route_payload(payload)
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
    length(ARGS) in (1, 2, 3) || error(
        "usage: validate_bcc_coverage_p95.jl ROUTE_GRAPH_JLS " *
        "[SITE_COUNT] [SAMPLES_PER_VOXEL]")
    graph_path = abspath(ARGS[1])
    site_count = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 2_545_000
    samples_per_voxel = length(ARGS) == 3 ? parse(Int, ARGS[3]) : 4
    site_count > 0 || error("SITE_COUNT must be positive")
    samples_per_voxel >= 1 || error(
        "SAMPLES_PER_VOXEL must be positive")
    physical_gpu, observed_uuid = checked_gpu!()
    payload = open(deserialize, graph_path)
    domain = domain_from_route_payload(payload)
    foreground_count = count(domain.mask)

    bounds = VTS._mask_foreground_bounds(domain.mask)
    lattice_spacing_cm, base_count, ideal_spacing_cm =
        VTS._bcc_spacing_at_or_below_count(domain, site_count, bounds)
    sites_cm = nothing
    site_seconds = @elapsed sites_cm = VTS.sample_domain_points(
        domain, site_count; method=:bcc, use_gpu=true,
        gpu_device_count=1)
    supplement_count = site_count - base_count
    supplement_points_cm = supplement_count == 0 ?
        zeros(Float64, 0, 3) :
        Matrix{Float64}(@view sites_cm[(base_count + 1):end, :])

    audit_count = Base.checked_mul(foreground_count, samples_per_voxel)
    audit_points_cm = nothing
    audit_generation_seconds = @elapsed audit_points_cm =
        VTS.sample_domain_points(
            domain, audit_count; method=:deterministic)
    lo, hi = VTS._bcc_physical_bounds(domain, bounds)
    max_extent_cm = maximum(hi[d] - lo[d] for d in 1:3)
    max_ring = ceil(Int, max_extent_cm / lattice_spacing_cm) + 2
    scored = nothing
    base_score_seconds = @elapsed scored =
        VTS._gpu_score_bcc_completion_candidates(
            domain, audit_points_cm, lattice_spacing_cm, max_ring)
    updated = nothing
    supplement_score_seconds = @elapsed updated =
        VTS._gpu_update_nearest_point_distance2(
            audit_points_cm, scored.nearest_site_distance2,
            supplement_points_cm)
    distances2 = updated.nearest_distance2

    sample_indices = unique!(round.(Int,
        range(1, audit_count; length=min(audit_count, 8_192))))
    maximum_cpu_gpu_absolute_difference = 0.0
    for query in sample_indices
        point = SVector{3, Float64}(
            audit_points_cm[query, 1],
            audit_points_cm[query, 2],
            audit_points_cm[query, 3])
        cpu_distance2 = VTS._nearest_retained_bcc_distance2(
            domain, point, lattice_spacing_cm, max_ring)
        for site in axes(supplement_points_cm, 1)
            dx = point[1] - supplement_points_cm[site, 1]
            dy = point[2] - supplement_points_cm[site, 2]
            dz = point[3] - supplement_points_cm[site, 3]
            cpu_distance2 = min(
                cpu_distance2, dx^2 + dy^2 + dz^2)
        end
        difference = abs(cpu_distance2 - distances2[query])
        maximum_cpu_gpu_absolute_difference = max(
            maximum_cpu_gpu_absolute_difference, difference)
        difference <= 256eps(max(abs(cpu_distance2), 1.0)) || error(
            "GPU coverage distance failed CPU audit at query $(query)")
    end

    maximum_distance_cm = sqrt(maximum(distances2))
    squared_quantiles = quantile!(distances2, [0.50, 0.95])
    p50_cm = sqrt(squared_quantiles[1])
    p95_cm = sqrt(squared_quantiles[2])
    target_p95_cm = 0.05
    println("[bcc-coverage-p95-validation]")
    println("valid=$(p95_cm <= target_p95_cm)")
    println("scope=deterministic_subvoxel_quadrature_not_vessel_localization_error")
    println("physical_gpu=$(physical_gpu)")
    println("cuda_uuid=$(observed_uuid)")
    println("foreground_voxels=$(foreground_count)")
    println("site_count=$(site_count)")
    println("base_bcc_sites=$(base_count)")
    println("supplement_sites=$(supplement_count)")
    println("lattice_spacing_mm=$(10lattice_spacing_cm)")
    println("ideal_spacing_mm=$(10ideal_spacing_cm)")
    println("samples_per_voxel=$(samples_per_voxel)")
    println("audit_points=$(audit_count)")
    println("p50_mm=$(10p50_cm)")
    println("p95_mm=$(10p95_cm)")
    println("maximum_mm=$(10maximum_distance_cm)")
    println("target_p95_mm=$(10target_p95_cm)")
    println("target_met=$(p95_cm <= target_p95_cm)")
    println("cpu_audit_queries=$(length(sample_indices))")
    println("maximum_cpu_gpu_distance2_difference=" *
        "$(maximum_cpu_gpu_absolute_difference)")
    println("site_generation_seconds=$(site_seconds)")
    println("audit_generation_seconds=$(audit_generation_seconds)")
    println("base_score_seconds=$(base_score_seconds)")
    println("supplement_score_seconds=$(supplement_score_seconds)")
end

main()
