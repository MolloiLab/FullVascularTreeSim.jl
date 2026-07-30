#!/usr/bin/env julia

using CUDA
using StaticArrays
using VascularTreeSim

const VTS = VascularTreeSim

function checked_gpu!()
    CUDA.functional() || error("CUDA is not functional")
    VTS.gpu_available() || error(
        "VascularTreeSim CUDA extension is inactive")
    devices = collect(CUDA.devices())
    length(devices) == 1 || error(
        "voxel-domain validation requires exactly one visible GPU")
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

function domain_from_mask(mask::BitArray{3}; spacing_cm=0.05)
    empty_grid = VTS.PointCloudGrid(
        1.0, (0.0, 0.0, 0.0), (1, 1, 1),
        Dict{Int, Vector{Int}}())
    dims = size(mask)
    spacing = SVector(spacing_cm, spacing_cm, spacing_cm)
    return VTS.VoxelShellDomain(
        mask, SVector(0.0, 0.0, 0.0), spacing,
        spacing .* SVector{3, Float64}(dims) ./ 2.0,
        zeros(0, 3), zeros(0, 3),
        Matrix{Float64}[], Matrix{Float64}[],
        empty_grid, VTS.PointCloudGrid[])
end

function adversarial_contract()
    mask = trues(2, 2, 1)
    mask[2, 2, 1] = false
    domain = domain_from_mask(mask; spacing_cm=1.0)
    starts = [
        0.5 1.5 0.5
        0.2 0.2 0.5
        0.5 1.5 0.5
        0.0 0.5 0.5
    ]
    stops = [
        1.5 0.5 0.5
        0.8 0.8 0.5
        1.5 1.5 0.5
        0.8 0.5 0.5
    ]
    raw = VTS._gpu_segments_in_voxel_domain_supercover(
        domain, starts, stops; batch_size=2)
    raw.status == UInt8[2, 1, 2, 2] || error(
        "adversarial supercover statuses changed: $(raw.status)")
    exact = VTS._certified_gpu_segment_domain_screen(
        domain, starts, stops; use_gpu=true,
        gpu_batch_size=2, verify_gpu_certificates=true)
    exact.valid == BitVector([true, true, false, true]) || error(
        "adversarial exact domain decisions changed: $(exact.valid)")
    radii_cm = fill(0.1, size(starts, 1))
    capsule = VTS._certified_gpu_capsule_domain_screen(
        domain, starts, stops, radii_cm;
        use_gpu=true, gpu_batch_size=2,
        verify_gpu_certificates=true)
    capsule.valid == BitVector([false, true, false, false]) || error(
        "adversarial capsule-domain decisions changed: $(capsule.valid)")
    return (centerline=exact, capsule=capsule)
end

function synthetic_myocardial_shell()
    dims = (192, 192, 96)
    mask = falses(dims)
    center = SVector(96.5, 96.5, 48.5)
    outer_axes = SVector(88.0, 82.0, 43.0)
    inner_axes = SVector(52.0, 45.0, 28.0)
    for k in 1:dims[3], j in 1:dims[2], i in 1:dims[1]
        p = SVector(Float64(i), Float64(j), Float64(k)) - center
        outer = sum(abs2, p ./ outer_axes)
        inner = sum(abs2, p ./ inner_axes)
        mask[i, j, k] = outer <= 1.0 && inner >= 1.0
    end
    return domain_from_mask(mask), findall(vec(mask))
end

@inline signed_byte(code::UInt64, shift::Int) =
    Float64((code >> shift) & UInt64(0xff)) / 255.0 - 0.5

function deterministic_segments(domain, legal_linear, segment_count::Int)
    dims = size(domain.mask)
    spacing = domain.spacing_cm
    starts = Matrix{Float64}(undef, segment_count, 3)
    stops = similar(starts)
    for segment in 1:segment_count
        code = UInt64(segment) * UInt64(0x9e3779b97f4a7c15)
        linear = legal_linear[mod1(65_537 * segment, length(legal_linear))]
        zero_based = linear - 1
        i = mod(zero_based, dims[1]) + 1
        quotient = zero_based ÷ dims[1]
        j = mod(quotient, dims[2]) + 1
        k = quotient ÷ dims[2] + 1
        @inbounds begin
            starts[segment, 1] =
                (i - 0.5 + 0.35 * signed_byte(code, 0)) * spacing[1]
            starts[segment, 2] =
                (j - 0.5 + 0.35 * signed_byte(code, 8)) * spacing[2]
            starts[segment, 3] =
                (k - 0.5 + 0.35 * signed_byte(code, 16)) * spacing[3]
            # Submillimetre-to-millimetre chords resembling one construction
            # level. This validates throughput and exact predicate agreement;
            # it is not a biological coronary sample.
            stops[segment, 1] = starts[segment, 1] +
                0.18 * signed_byte(code, 24)
            stops[segment, 2] = starts[segment, 2] +
                0.18 * signed_byte(code, 32)
            stops[segment, 3] = starts[segment, 3] +
                0.18 * signed_byte(code, 40)
        end
    end
    return starts, stops
end

function main()
    length(ARGS) <= 1 || error(
        "usage: validate_gpu_domain_screen.jl [SEGMENT_COUNT]")
    segment_count = isempty(ARGS) ? 5_001_938 : parse(Int, only(ARGS))
    segment_count >= 1 || error("segment count must be positive")
    physical_gpu, observed_uuid = checked_gpu!()
    adversarial = adversarial_contract()
    domain, legal_linear = synthetic_myocardial_shell()
    starts, stops = deterministic_segments(
        domain, legal_linear, segment_count)
    radii_cm = fill(0.002, segment_count)

    warm_count = min(segment_count, 4_096)
    warm = VTS._certified_gpu_segment_domain_screen(
        domain, starts[1:warm_count, :], stops[1:warm_count, :];
        use_gpu=true, verify_gpu_certificates=true)
    warm.audit.valid || error("GPU voxel-domain warm-up failed")

    gpu_result = nothing
    gpu_seconds = @elapsed gpu_result =
        VTS._certified_gpu_segment_domain_screen(
            domain, starts, stops; use_gpu=true)
    cpu_result = nothing
    cpu_seconds = @elapsed cpu_result =
        VTS._certified_gpu_segment_domain_screen(
            domain, starts, stops; use_gpu=false)
    gpu_result.valid == cpu_result.valid || error(
        "GPU-first and authoritative CPU domain decisions differ")
    capsule_warm = VTS._certified_gpu_capsule_domain_screen(
        domain, starts[1:warm_count, :], stops[1:warm_count, :],
        radii_cm[1:warm_count]; use_gpu=true,
        verify_gpu_certificates=true)
    capsule_warm.audit.valid || error(
        "GPU capsule-domain warm-up failed")
    capsule_result = nothing
    capsule_seconds = @elapsed capsule_result =
        VTS._certified_gpu_capsule_domain_screen(
            domain, starts, stops, radii_cm; use_gpu=true)
    capsule_cpu_result = nothing
    capsule_cpu_seconds = @elapsed capsule_cpu_result =
        VTS._certified_gpu_capsule_domain_screen(
            domain, starts, stops, radii_cm; use_gpu=false)
    capsule_result.valid == capsule_cpu_result.valid || error(
        "GPU-first and authoritative CPU capsule decisions differ")

    println("[gpu-voxel-domain-validator]")
    println("cuda_device=$(CUDA.name(CUDA.device()))")
    println("physical_gpu=$(physical_gpu)")
    println("cuda_uuid=$(observed_uuid)")
    println("julia_threads=$(Threads.nthreads())")
    println("scope=throughput_fixture_not_biological_geometry")
    println("segments=$(segment_count)")
    println("mask_dimensions=$(size(domain.mask))")
    println("mask_voxels=$(count(domain.mask))")
    println("adversarial_contract_valid=" *
        "$(adversarial.centerline.audit.valid && adversarial.capsule.audit.valid)")
    println("backend=$(gpu_result.audit.backend)")
    println("gpu_first_seconds=$(gpu_seconds)")
    println("gpu_first_segments_per_second=$(segment_count / gpu_seconds)")
    println("cpu_exact_seconds=$(cpu_seconds)")
    println("cpu_exact_segments_per_second=$(segment_count / cpu_seconds)")
    println("gpu_certified_valid=$(gpu_result.audit.gpu_certified_valid)")
    println("cpu_rechecks=$(gpu_result.audit.cpu_rechecks)")
    println("accepted_segments=$(gpu_result.audit.accepted_segments)")
    println("rejected_segments=$(gpu_result.audit.rejected_segments)")
    println("all_results_match_exact_cpu=true")
    println("capsule_radius_cm=0.002")
    println("capsule_backend=$(capsule_result.audit.backend)")
    println("capsule_gpu_first_seconds=$(capsule_seconds)")
    println("capsule_gpu_first_segments_per_second=" *
        "$(segment_count / capsule_seconds)")
    println("capsule_cpu_exact_seconds=$(capsule_cpu_seconds)")
    println("capsule_gpu_certified_valid=" *
        "$(capsule_result.audit.gpu_certified_valid)")
    println("capsule_cpu_rechecks=$(capsule_result.audit.cpu_rechecks)")
    println("capsule_accepted_segments=" *
        "$(capsule_result.audit.accepted_segments)")
    println("capsule_rejected_segments=" *
        "$(capsule_result.audit.rejected_segments)")
    println("all_capsule_results_match_exact_cpu=true")
end

main()
