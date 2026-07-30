#!/usr/bin/env julia

using CUDA
using Printf
using VascularTreeSim

const VTS = VascularTreeSim

function checked_gpu!()
    CUDA.functional() || error("CUDA is not functional")
    VTS.gpu_available() || error(
        "VascularTreeSim CUDA extension is inactive")
    devices = collect(CUDA.devices())
    length(devices) == 1 || error(
        "Murray junction benchmark requires exactly one visible GPU")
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

@inline function signed_byte(code::UInt64, shift::Int)
    return Float64((code >> shift) & UInt64(0xff)) / 255.0 - 0.5
end

function deterministic_fixture(junction_count::Int)
    junction_count >= 1 || error("junction count must be positive")
    anchors = Matrix{Float64}(undef, junction_count, 3)
    first = similar(anchors)
    second = similar(anchors)
    first_counts = Vector{Int}(undef, junction_count)
    second_counts = Vector{Int}(undef, junction_count)
    for junction in 1:junction_count
        code = UInt64(junction) * UInt64(0x9e3779b97f4a7c15)
        x = 12.0 + 4.0 * signed_byte(code, 0)
        y = 20.0 + 4.0 * signed_byte(code, 8)
        z = 27.0 + 4.0 * signed_byte(code, 16)
        @inbounds begin
            anchors[junction, 1] = x
            anchors[junction, 2] = y
            anchors[junction, 3] = z
            # Millimetre-scale noncollinear daughter centroids. This is only a
            # numerical throughput fixture, not a coronary geometry sample.
            # Both daughters lie downstream of the anchor and subtend a
            # nondegenerate acute angle. Balanced hierarchy splits differ by
            # at most one terminal, so the fixture mirrors that load shape.
            first[junction, 1] = x + 0.05 + 0.01 * signed_byte(code, 24)
            first[junction, 2] = y + 0.015 + 0.01 * signed_byte(code, 32)
            first[junction, 3] = z + 0.01 * signed_byte(code, 40)
            second[junction, 1] = x + 0.05 + 0.01 * signed_byte(code, 32)
            second[junction, 2] = y - 0.015 + 0.01 * signed_byte(code, 40)
            second[junction, 3] = z - 0.01 * signed_byte(code, 48)
            first_counts[junction] = 1 + Int(code & UInt64(0x1f))
            count_offset = Int((code >> 5) & UInt64(0x01))
            second_counts[junction] = first_counts[junction] + count_offset
        end
    end
    return anchors, first, second, first_counts, second_counts
end

function main()
    length(ARGS) <= 1 || error(
        "usage: benchmark_gpu_murray_junctions.jl [JUNCTION_COUNT]")
    junction_count = isempty(ARGS) ? 2_545_000 : parse(Int, only(ARGS))
    physical_gpu, observed_uuid = checked_gpu!()
    fixture = deterministic_fixture(junction_count)

    warm_count = min(junction_count, 4_096)
    warm = VTS._batched_murray_bifurcation_points(
        fixture[1][1:warm_count, :], fixture[2][1:warm_count, :],
        fixture[3][1:warm_count, :], fixture[4][1:warm_count],
        fixture[5][1:warm_count], 0.0039; use_gpu=true)
    warm.audit.valid || error("Murray junction warm-up audit failed")

    result = nothing
    elapsed_seconds = @elapsed result =
        VTS._batched_murray_bifurcation_points(
            fixture..., 0.0039; use_gpu=true)
    result.audit.valid || error("Murray junction batch audit failed")

    println("[gpu-murray-junction-benchmark]")
    println("cuda_device=$(CUDA.name(CUDA.device()))")
    println("physical_gpu=$(physical_gpu)")
    println("cuda_uuid=$(observed_uuid)")
    println("scope=throughput_fixture_not_biological_geometry")
    println("junctions=$(junction_count)")
    println("backend=$(result.audit.backend)")
    println("elapsed_seconds=$(elapsed_seconds)")
    println("junctions_per_second=$(junction_count / elapsed_seconds)")
    println("cpu_recomputations=$(result.audit.cpu_recomputations)")
    println("high_precision_recomputations=" *
            "$(result.audit.high_precision_recomputations)")
    println("gpu_device_unconverged=$(result.audit.gpu_device_unconverged)")
    println("endpoint_minimizers=$(result.audit.endpoint_minimizers)")
    println("maximum_normalized_kkt_residual=" *
            "$(result.audit.maximum_normalized_kkt_residual)")
    println("kkt_tolerance=$(result.audit.relative_kkt_tolerance)")
    println("all_junctions_cpu_certified=$(result.audit.valid)")
end

main()
