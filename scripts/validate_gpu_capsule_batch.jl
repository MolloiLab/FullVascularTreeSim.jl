#!/usr/bin/env julia

using CUDA
using VascularTreeSim

const VTS = VascularTreeSim

function checked_gpu!()
    CUDA.functional() || error("CUDA is not functional")
    VTS.gpu_available() || error(
        "VascularTreeSim CUDA extension is inactive")
    devices = collect(CUDA.devices())
    length(devices) == 1 || error(
        "capsule-batch validation requires exactly one visible GPU")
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

function deterministic_level(segment_count::Int)
    segment_count >= 1 || error("segment count must be positive")
    side = ceil(Int, cbrt(segment_count))
    spacing_cm = 0.08
    length_cm = 0.04
    starts = Matrix{Float64}(undef, segment_count, 3)
    stops = similar(starts)
    radii = Vector{Float64}(undef, segment_count)
    start_vertices = Vector{Int32}(undef, segment_count)
    end_vertices = similar(start_vertices)
    for segment in 1:segment_count
        zero_based = segment - 1
        x = mod(zero_based, side)
        y = mod(zero_based ÷ side, side)
        z = zero_based ÷ (side * side)
        center_x = (x + 0.5) * spacing_cm
        center_y = (y + 0.5) * spacing_cm
        center_z = (z + 0.5) * spacing_cm
        orientation = mod(segment, 3)
        dx = orientation == 0 ? 0.5length_cm : 0.0
        dy = orientation == 1 ? 0.5length_cm : 0.0
        dz = orientation == 2 ? 0.5length_cm : 0.0
        if segment > 1 && mod(segment, 1024) == 0
            # Controlled nonincident crossing with the preceding segment.
            starts[segment, :] .= @view starts[segment - 1, :]
            stops[segment, :] .= @view stops[segment - 1, :]
            midpoint_x = 0.5 * (starts[segment, 1] + stops[segment, 1])
            midpoint_y = 0.5 * (starts[segment, 2] + stops[segment, 2])
            midpoint_z = 0.5 * (starts[segment, 3] + stops[segment, 3])
            starts[segment, :] .=
                (midpoint_x, midpoint_y - 0.5length_cm, midpoint_z)
            stops[segment, :] .=
                (midpoint_x, midpoint_y + 0.5length_cm, midpoint_z)
        else
            @inbounds begin
                starts[segment, 1] = center_x - dx
                starts[segment, 2] = center_y - dy
                starts[segment, 3] = center_z - dz
                stops[segment, 1] = center_x + dx
                stops[segment, 2] = center_y + dy
                stops[segment, 3] = center_z + dz
            end
        end
        radii[segment] = 0.001 + 0.0002 * mod(segment, 7)
        start_vertices[segment] = Int32(2segment - 1)
        end_vertices[segment] = Int32(2segment)
    end
    return starts, stops, radii, start_vertices, end_vertices
end

function main()
    length(ARGS) <= 1 || error(
        "usage: validate_gpu_capsule_batch.jl [SEGMENT_COUNT]")
    segment_count = isempty(ARGS) ? 2_500_000 : parse(Int, only(ARGS))
    2segment_count <= typemax(Int32) || error(
        "fixture topology exceeds Int32 vertices")
    physical_gpu, observed_uuid = checked_gpu!()
    fixture = deterministic_level(segment_count)

    warm_count = min(segment_count, 20_000)
    warm = VTS._certified_gpu_nonincident_segment_conflicts(
        fixture[1][1:warm_count, :], fixture[2][1:warm_count, :],
        fixture[3][1:warm_count], fixture[4][1:warm_count],
        fixture[5][1:warm_count];
        grid_cell_size_cm=0.08, use_gpu=true,
        verify_gpu_negatives=true)
    warm.audit.valid || error("GPU capsule warm-up failed")

    bipartite_warm_count = min(segment_count, 10_000)
    warm_candidates = collect(1:2:bipartite_warm_count)
    warm_obstacles = collect(2:2:bipartite_warm_count)
    bipartite_warm =
        VTS._certified_gpu_bipartite_segment_conflicts(
            fixture[1][warm_candidates, :], fixture[2][warm_candidates, :],
            fixture[3][warm_candidates], fixture[4][warm_candidates],
            fixture[5][warm_candidates],
            fixture[1][warm_obstacles, :], fixture[2][warm_obstacles, :],
            fixture[3][warm_obstacles], fixture[4][warm_obstacles],
            fixture[5][warm_obstacles];
            grid_cell_size_cm=0.08, use_gpu=true,
            verify_gpu_negatives=true)
    bipartite_warm.audit.valid || error(
        "GPU bipartite capsule warm-up failed")

    result = nothing
    elapsed_seconds = @elapsed result =
        VTS._certified_gpu_nonincident_segment_conflicts(
            fixture...;
            grid_cell_size_cm=0.08, use_gpu=true)
    result.audit.valid || error("GPU capsule audit failed")
    selected = VTS._deterministic_nonconflicting_segment_batch(
        segment_count, result.pair_first, result.pair_second)
    candidate_indices = collect(1:2:segment_count)
    obstacle_indices = collect(2:2:segment_count)
    bipartite = nothing
    bipartite_seconds = @elapsed bipartite =
        VTS._certified_gpu_bipartite_segment_conflicts(
            fixture[1][candidate_indices, :], fixture[2][candidate_indices, :],
            fixture[3][candidate_indices], fixture[4][candidate_indices],
            fixture[5][candidate_indices],
            fixture[1][obstacle_indices, :], fixture[2][obstacle_indices, :],
            fixture[3][obstacle_indices], fixture[4][obstacle_indices],
            fixture[5][obstacle_indices];
            grid_cell_size_cm=0.08, use_gpu=true)
    bipartite.audit.valid || error("GPU bipartite capsule audit failed")

    println("[gpu-capsule-batch-validator]")
    println("cuda_device=$(CUDA.name(CUDA.device()))")
    println("physical_gpu=$(physical_gpu)")
    println("cuda_uuid=$(observed_uuid)")
    println("julia_threads=$(Threads.nthreads())")
    println("scope=throughput_fixture_not_biological_geometry")
    println("segments=$(segment_count)")
    println("backend=$(result.audit.backend)")
    println("elapsed_seconds=$(elapsed_seconds)")
    println("segments_per_second=$(segment_count / elapsed_seconds)")
    println("grid_entries=$(result.audit.grid_entries)")
    println("device_positive_pairs=$(result.audit.device_positive_pairs)")
    println("cpu_exact_pairs=$(result.audit.cpu_exact_pairs)")
    println("exact_conflict_pairs=$(result.audit.exact_conflict_pairs)")
    println("selected_segments=$(selected.audit.selected_count)")
    println("warm_gpu_negatives_verified=$(warm.audit.gpu_negatives_verified)")
    println("bipartite_backend=$(bipartite.audit.backend)")
    println("bipartite_candidate_segments=$(length(candidate_indices))")
    println("bipartite_obstacle_segments=$(length(obstacle_indices))")
    println("bipartite_seconds=$(bipartite_seconds)")
    println("bipartite_grid_entries=$(bipartite.audit.grid_entries)")
    println("bipartite_device_positive_pairs=" *
        "$(bipartite.audit.device_positive_pairs)")
    println("bipartite_exact_conflict_pairs=" *
        "$(bipartite.audit.exact_conflict_pairs)")
    println("bipartite_warm_gpu_negatives_verified=" *
        "$(bipartite_warm.audit.gpu_negatives_verified)")
end

main()
