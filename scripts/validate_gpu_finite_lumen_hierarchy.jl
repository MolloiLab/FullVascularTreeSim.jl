#!/usr/bin/env julia

using CUDA
using LinearAlgebra
using StaticArrays
using VascularTreeSim

const VTS = VascularTreeSim

function checked_gpu!()
    CUDA.functional() || error("CUDA is not functional")
    VTS.gpu_available() || error("VascularTreeSim CUDA extension is inactive")
    devices = collect(CUDA.devices())
    length(devices) == 1 || error(
        "finite-lumen validation requires exactly one visible GPU")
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
        "visible CUDA UUID $(observed_uuid) does not match approved UUID " *
        "$(expected_uuid)")
    return observed_uuid
end

function deterministic_lattice(side::Int)
    count = side^3
    points_cm = Matrix{Float64}(undef, count, 3)
    position = 0
    for k in 0:(side - 1), j in 0:(side - 1), i in 0:(side - 1)
        position += 1
        # Irrational-looking deterministic offsets avoid symmetry-only tests
        # while retaining a known positive terminal separation.
        points_cm[position, 1] = 0.02i + 1.0e-5 * mod(position * 17, 13)
        points_cm[position, 2] = 0.02j + 1.0e-5 * mod(position * 29, 11)
        points_cm[position, 3] = 0.02k + 1.0e-5 * mod(position * 43, 7)
    end
    return points_cm
end

function flatten(levels, field::Symbol)
    return reduce(vcat, [getproperty(level, field) for level in levels])
end

function hierarchy_ranges_at_level(terminal_count::Int, level::Int)
    level >= 1 || error("hierarchy diagnostic level must be positive")
    ranges = Tuple{Int, Int}[(1, terminal_count)]
    for _ in 2:level
        next_ranges = Tuple{Int, Int}[]
        for (first_position, last_position) in ranges
            count = last_position - first_position + 1
            count == 1 && continue
            first_count = count ÷ 2
            split_position = first_position + first_count - 1
            push!(next_ranges, (first_position, split_position))
            push!(next_ranges, (split_position + 1, last_position))
        end
        ranges = next_ranges
    end
    return ranges
end

function main()
    uuid = checked_gpu!()
    side = length(ARGS) == 1 ? parse(Int, only(ARGS)) : 40
    side >= 4 || error("validation lattice side must be at least four")
    terminals = deterministic_lattice(side)
    terminal_count = size(terminals, 1)
    initial_order = Int32.(1:terminal_count)
    offsets = Int32[1, terminal_count + 1]
    ordered = VTS._grouped_local_morton_order(
        terminals, offsets, initial_order; use_gpu=true, gpu_device_count=1)
    portal = reshape([-0.05, 0.5 * 0.02side, 0.5 * 0.02side], 1, 3)

    cpu_seconds = @elapsed cpu =
        VTS._stream_level_synchronous_murray_hierarchy(
            terminals, portal, ordered.group_offsets,
            ordered.terminal_permutation, 0.0008;
            minimum_branch_length_to_diameter_ratio=0.5,
            contract_unresolved_junctions=false,
            use_gpu=false, materialize=true)
    gpu_seconds = @elapsed gpu =
        VTS._stream_level_synchronous_murray_hierarchy(
            terminals, portal, ordered.group_offsets,
            ordered.terminal_permutation, 0.0008;
            minimum_branch_length_to_diameter_ratio=0.5,
            contract_unresolved_junctions=false,
            use_gpu=true, gpu_device_count=1, materialize=true)

    cpu.audit.valid && gpu.audit.valid || error("hierarchy audit failed")
    cpu.audit.topology_binary && gpu.audit.topology_binary || error(
        "finite-lumen hierarchy is not binary")
    cpu.audit.contracted_internal_edge_count == 0 ==
        gpu.audit.contracted_internal_edge_count || error(
        "finite-lumen hierarchy contracted an internal edge")
    gpu.audit.centroid_backend ==
        :cuda_resident_compensated_segmented_hybrid || error(
        "GPU hierarchy did not use the resident segmented centroid backend")
    gpu.audit.gpu_finite_parent_sphere_proposals > 0 || error(
        "GPU validation did not exercise finite-parent constrained junctions")
    gpu.audit.maximum_normalized_kkt_residual <= 1.0e-10 || error(
        "GPU hierarchy exceeded the declared KKT tolerance")
    cpu.audit.edge_count == gpu.audit.edge_count || error(
        "CPU/GPU hierarchy edge counts differ")
    for field in (:start_vertices, :end_vertices, :terminal_counts,
                  :terminal_edges)
        flatten(cpu.levels, field) == flatten(gpu.levels, field) || error(
            "CPU/GPU hierarchy topology differs in $(field)")
    end
    cpu_stops = flatten(cpu.levels, :stops_cm)
    gpu_stops = flatten(gpu.levels, :stops_cm)
    maximum_coordinate_difference_cm = maximum(abs, cpu_stops .- gpu_stops)
    println("[gpu-finite-lumen-hierarchy-diagnostic]")
    println("cpu_centroid_backend=$(cpu.audit.centroid_backend)")
    println("gpu_centroid_backend=$(gpu.audit.centroid_backend)")
    println("cpu_finite_parent_sphere_junctions=" *
        "$(cpu.audit.finite_parent_sphere_junctions)")
    println("gpu_finite_parent_sphere_junctions=" *
        "$(gpu.audit.finite_parent_sphere_junctions)")
    println("gpu_cpu_junction_recomputations=" *
        "$(gpu.audit.cpu_junction_recomputations)")
    println("gpu_cpu_constrained_recomputations=" *
        "$(gpu.audit.cpu_constrained_junction_recomputations)")
    println("gpu_device_unconverged=$(gpu.audit.gpu_device_unconverged)")
    println("precheck_maximum_cpu_gpu_coordinate_difference_cm=" *
        "$(maximum_coordinate_difference_cm)")
    first_divergent_level = 0
    for level in eachindex(cpu.levels)
        cpu_level = cpu.levels[level]
        gpu_level = gpu.levels[level]
        coordinate_difference = abs.(
            cpu_level.stops_cm .- gpu_level.stops_cm)
        level_difference = maximum(coordinate_difference; init=0.0)
        println("level_$(level)_maximum_difference_cm=$(level_difference)")
        if level_difference > 1.0e-8
            linear_index = argmax(coordinate_difference)
            row = Tuple(linear_index)[1]
            cpu_start = vec(cpu_level.starts_cm[row, :])
            gpu_start = vec(gpu_level.starts_cm[row, :])
            cpu_stop = vec(cpu_level.stops_cm[row, :])
            gpu_stop = vec(gpu_level.stops_cm[row, :])
            diameter_cm = cpu_level.diameters_cm[row]
            guard_cm = 0.5diameter_cm
            println("level_$(level)_maximum_row=$(row)")
            println("level_$(level)_terminal_count=" *
                "$(cpu_level.terminal_counts[row])")
            println("level_$(level)_diameter_cm=$(diameter_cm)")
            println("level_$(level)_guard_cm=$(guard_cm)")
            println("level_$(level)_cpu_start=$(cpu_start)")
            println("level_$(level)_gpu_start=$(gpu_start)")
            println("level_$(level)_cpu_stop=$(cpu_stop)")
            println("level_$(level)_gpu_stop=$(gpu_stop)")
            println("level_$(level)_cpu_parent_length_cm=" *
                "$(norm(cpu_stop - cpu_start))")
            println("level_$(level)_gpu_parent_length_cm=" *
                "$(norm(gpu_stop - gpu_start))")
            println("level_$(level)_cpu_finite_parent_sphere_junctions=" *
                "$(cpu_level.audit.junction_audit.finite_parent_sphere_junctions)")
            println("level_$(level)_gpu_finite_parent_sphere_junctions=" *
                "$(gpu_level.audit.junction_audit.finite_parent_sphere_junctions)")
            println("level_$(level)_gpu_cpu_recomputations=" *
                "$(gpu_level.audit.junction_audit.cpu_recomputations)")
            println("level_$(level)_gpu_cpu_constrained_recomputations=" *
                "$(gpu_level.audit.junction_audit.cpu_constrained_recomputations)")
            println("level_$(level)_gpu_device_unconverged=" *
                "$(gpu_level.audit.junction_audit.gpu_device_unconverged)")
            println("level_$(level)_cpu_canonical_ties=" *
                "$(cpu_level.audit.junction_audit.canonical_boundary_equal_work_ties)")
            println("level_$(level)_gpu_canonical_ties=" *
                "$(gpu_level.audit.junction_audit.canonical_boundary_equal_work_ties)")
            println("level_$(level)_cpu_canonical_replacements=" *
                "$(cpu_level.audit.junction_audit.canonical_boundary_replacements)")
            println("level_$(level)_gpu_canonical_replacements=" *
                "$(gpu_level.audit.junction_audit.canonical_boundary_replacements)")
            if first_divergent_level == 0
                first_divergent_level = level
                first_position, last_position =
                    hierarchy_ranges_at_level(terminal_count, level)[row]
                count = last_position - first_position + 1
                first_count = count ÷ 2
                split_position = first_position + first_count - 1
                centroid_result = VTS._ordered_terminal_range_centroids_cpu(
                    terminals, ordered.terminal_permutation,
                    Int32[first_position, split_position + 1],
                    Int32[split_position, last_position])
                gpu_centroid_state =
                    VTS._gpu_init_ordered_terminal_centroid_state(
                        terminals, ordered.terminal_permutation)
                gpu_centroid_result = try
                    VTS._gpu_ordered_terminal_range_centroids!(
                        gpu_centroid_state,
                        Int32[first_position, split_position + 1],
                        Int32[split_position, last_position])
                finally
                    VTS._gpu_free_ordered_terminal_centroid_state!(
                        gpu_centroid_state)
                end
                positions = (
                    SVector{3, Float64}(cpu_start),
                    SVector{3, Float64}(centroid_result.centroids_cm[1, :]),
                    SVector{3, Float64}(centroid_result.centroids_cm[2, :]))
                gpu_positions = (
                    SVector{3, Float64}(gpu_start),
                    SVector{3, Float64}(
                        gpu_centroid_result.centroids_cm[1, :]),
                    SVector{3, Float64}(
                        gpu_centroid_result.centroids_cm[2, :]))
                weights = VTS._murray_junction_weights(
                    first_count, count - first_count, 0.0008)
                cpu_candidate = SVector{3, Float64}(cpu_stop)
                gpu_candidate = SVector{3, Float64}(gpu_stop)
                cpu_objective = VTS._weighted_murray_junction_objective(
                    cpu_candidate, positions, weights)
                gpu_objective = VTS._weighted_murray_junction_objective(
                    gpu_candidate, positions, weights)
                cpu_certificate =
                    VTS._minimum_parent_sphere_junction_certificate(
                        cpu_candidate, positions, weights, guard_cm)
                gpu_certificate =
                    VTS._minimum_parent_sphere_junction_certificate(
                        gpu_candidate, gpu_positions, weights, guard_cm)
                gpu_objective_on_gpu_geometry =
                    VTS._weighted_murray_junction_objective(
                        gpu_candidate, gpu_positions, weights)
                gpu_unconstrained = VTS._weighted_geometric_median3(
                    gpu_positions, weights; maximum_iterations=128)
                gpu_cpu_reference, gpu_cpu_reference_certificate =
                    VTS._minimum_parent_sphere_murray_junction(
                        gpu_positions, weights, guard_cm;
                        unconstrained_candidate=gpu_unconstrained)
                gpu_cpu_canonical =
                    VTS._canonicalize_minimum_parent_sphere_candidate(
                        gpu_cpu_reference, gpu_cpu_reference_certificate,
                        gpu_positions, weights, guard_cm)
                first_direction = positions[2] - positions[1]
                second_direction = positions[3] - positions[1]
                pull = weights[2] * first_direction / norm(first_direction) +
                    weights[3] * second_direction / norm(second_direction)
                daughter_direction_cosine = dot(
                    first_direction, second_direction) /
                    (norm(first_direction) * norm(second_direction))
                cpu_offset = cpu_candidate - positions[1]
                gpu_offset = gpu_candidate - positions[1]
                candidate_direction_cosine = dot(cpu_offset, gpu_offset) /
                    (norm(cpu_offset) * norm(gpu_offset))
                println("first_divergent_range=$(first_position):$(last_position)")
                println("first_divergent_first_centroid=$(positions[2])")
                println("first_divergent_second_centroid=$(positions[3])")
                println("first_divergent_gpu_first_centroid=$(gpu_positions[2])")
                println("first_divergent_gpu_second_centroid=$(gpu_positions[3])")
                println("first_divergent_weights=$(weights)")
                println("first_divergent_daughter_direction_cosine=" *
                    "$(daughter_direction_cosine)")
                println("first_divergent_pull_norm=$(norm(pull))")
                println("first_divergent_candidate_direction_cosine=" *
                    "$(candidate_direction_cosine)")
                println("first_divergent_cpu_objective=$(cpu_objective)")
                println("first_divergent_gpu_objective=$(gpu_objective)")
                println("first_divergent_gpu_objective_on_gpu_geometry=" *
                    "$(gpu_objective_on_gpu_geometry)")
                println("first_divergent_objective_difference=" *
                    "$(cpu_objective - gpu_objective)")
                println("first_divergent_cpu_certificate=$(cpu_certificate)")
                println("first_divergent_gpu_certificate=$(gpu_certificate)")
                println("first_divergent_gpu_cpu_reference=" *
                    "$(gpu_cpu_reference)")
                println("first_divergent_gpu_cpu_reference_certificate=" *
                    "$(gpu_cpu_reference_certificate)")
                println("first_divergent_gpu_cpu_canonical=" *
                    "$(gpu_cpu_canonical)")
            end
        end
    end
    maximum_coordinate_difference_cm <= 1.0e-8 || error(
        "CPU/GPU certified junctions differ by " *
        "$(maximum_coordinate_difference_cm) cm")

    println("[gpu-finite-lumen-hierarchy-validation]")
    println("cuda_uuid=$(uuid)")
    println("terminals=$(terminal_count)")
    println("edges=$(gpu.audit.edge_count)")
    println("centroid_backend=$(gpu.audit.centroid_backend)")
    println("finite_parent_sphere_junctions=" *
        "$(gpu.audit.finite_parent_sphere_junctions)")
    println("gpu_finite_parent_sphere_proposals=" *
        "$(gpu.audit.gpu_finite_parent_sphere_proposals)")
    println("cpu_constrained_recomputations=" *
        "$(gpu.audit.cpu_constrained_junction_recomputations)")
    println("constrained_fallbacks=$(gpu.audit.constrained_fallback_count)")
    println("maximum_normalized_kkt_residual=" *
        "$(gpu.audit.maximum_normalized_kkt_residual)")
    println("maximum_cpu_gpu_coordinate_difference_cm=" *
        "$(maximum_coordinate_difference_cm)")
    println("cpu_seconds=$(cpu_seconds)")
    println("gpu_seconds=$(gpu_seconds)")
end

main()
