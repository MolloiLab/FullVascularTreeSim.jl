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
        "root-assignment validation requires exactly one visible GPU")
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

"""
Construct independent two-territory root-assignment components before exact
dominance and arc-consistency reduction.

Each first territory has one cheaper horizontal capsule that intersects every
vertical alternative in the second territory and seven clear alternatives.
The closest clear alternative is exactly tangent to the vertical endpoint.
The radius-inflated AABBs therefore still overlap, forcing the conservative
GPU screen and exact CPU predicate to distinguish contact from penetration.
Components are translated far enough apart to be exactly independent.
"""
function fixture(; component_count::Int=64, alternatives::Int=8)
    component_count > 0 || error("component count must be positive")
    alternatives >= 2 || error("at least two alternatives are required")
    groups = Vector{Vector{VTS._PlannedRootCandidate}}()
    serial = 0
    artery_radius_cm = 1.0 / 16.0
    vein_radius_cm = 1.0 / 32.0
    tangent_y_cm = artery_radius_cm + vein_radius_cm + 1.0 / 32.0
    for component in 1:component_count
        base_x = 3.0 * (component - 1)
        artery_group = VTS._PlannedRootCandidate[]
        artery_vertex = 2 * component - 1
        for alternative in 1:alternatives
            serial += 1
            y = alternative == 1 ? 0.0 : tangent_y_cm
            anchor = VTS.GrowthAnchor(
                artery_vertex, 0, SVector(base_x, y, 0.0))
            push!(artery_group, VTS._PlannedRootCandidate(
                serial, anchor,
                SVector{3, Float64}[SVector(base_x + 1.0, y, 0.0)],
                artery_radius_cm, Float64(alternative), 1, Int[]))
        end
        push!(groups, artery_group)

        vein_group = VTS._PlannedRootCandidate[]
        vein_vertex = 2 * component
        for alternative in 1:alternatives
            serial += 1
            anchor = VTS.GrowthAnchor(
                vein_vertex, 0, SVector(base_x + 0.5, -0.5, 0.0))
            push!(vein_group, VTS._PlannedRootCandidate(
                serial, anchor,
                SVector{3, Float64}[
                    SVector(base_x + 0.5, 1.0 / 32.0, 0.0)],
                vein_radius_cm, Float64(alternative), 1, Int[]))
        end
        push!(groups, vein_group)
    end
    return groups
end

function solve(; use_gpu::Bool)
    groups = fixture()
    diagnostic = Ref{Any}(nothing)
    selected = nothing
    seconds = @elapsed selected = VTS._select_compatible_planned_roots(
        groups;
        use_gpu=use_gpu,
        gpu_device_count=1,
        gpu_minimum_pairs=512,
        diagnostic_ref=diagnostic)
    return selected, diagnostic[], seconds
end

function main()
    uuid = checked_gpu!()
    # Compile and allocate the complete device path before timing it.
    warm_selected, warm_audit, _ = solve(use_gpu=true)
    gpu_selected, gpu_audit, gpu_seconds = solve(use_gpu=true)
    cpu_selected, cpu_audit, cpu_seconds = solve(use_gpu=false)

    warm_audit.backend ==
        :single_gpu_sparse_pair_screen_cpu_exact_positive || error(
        "warm execution did not exercise the GPU sparse-pair backend")
    gpu_audit.valid || error("GPU root assignment did not certify")
    cpu_audit.valid || error("CPU root assignment did not certify")
    gpu_audit.exact_float64_minimum || error(
        "GPU-screened root assignment omitted its exact minimum proof")
    cpu_audit.exact_float64_minimum || error(
        "CPU root assignment omitted its exact minimum proof")
    gpu_audit.backend ==
        :single_gpu_sparse_pair_screen_cpu_exact_positive || error(
        "GPU root assignment did not use sparse device screening")
    cpu_audit.backend == :cpu_sweep_exact || error(
        "CPU reference did not use the exact sweep backend")
    gpu_audit.candidate_count == 1024 || error(
        "root-assignment fixture candidate count changed")
    gpu_audit.broad_phase_pairs == 4096 || error(
        "root-assignment fixture broad-phase count changed")
    gpu_audit.gpu_screened_pairs == 4096 || error(
        "not every sparse broad-phase pair reached the GPU")
    gpu_audit.exact_conflict_pairs == 512 || error(
        "root-assignment exact conflict graph changed")
    gpu_audit.candidate_count_after_reduction == 128 || error(
        "root-assignment exact reduction count changed")
    gpu_audit.dominated_candidates == 832 || error(
        "root-assignment dominance proof count changed")
    gpu_audit.arc_inconsistent_candidates == 64 || error(
        "root-assignment arc-consistency proof count changed")
    gpu_audit.component_count == 128 || error(
        "reduced root-assignment conflict components changed")
    gpu_audit.largest_component_groups == 1 || error(
        "reduced root-assignment component factorization changed")

    gpu_serials = [candidate.serial for candidate in gpu_selected]
    cpu_serials = [candidate.serial for candidate in cpu_selected]
    warm_serials = [candidate.serial for candidate in warm_selected]
    gpu_serials == cpu_serials || error(
        "CPU/GPU-screened exact root assignments differ")
    gpu_serials == warm_serials || error(
        "warmed GPU root assignment is not deterministic")
    all(gpu_serials[2 * component - 1] ==
            16 * (component - 1) + 2 for component in 1:64) || error(
        "selector did not choose the lowest-cost clear arterial alternative")
    all(gpu_serials[2 * component] ==
            16 * (component - 1) + 9 for component in 1:64) || error(
        "selector did not choose the lowest-cost venous alternative")

    println("[gpu-root-assignment-component-validation]")
    println("cuda_uuid=$(uuid)")
    println("gpu_seconds=$(gpu_seconds)")
    println("cpu_seconds=$(cpu_seconds)")
    println("candidate_count=$(gpu_audit.candidate_count)")
    println("broad_phase_pairs=$(gpu_audit.broad_phase_pairs)")
    println("gpu_positive_pairs=$(gpu_audit.gpu_positive_pairs)")
    println("cpu_exact_pairs=$(gpu_audit.cpu_exact_pairs)")
    println("exact_conflict_pairs=$(gpu_audit.exact_conflict_pairs)")
    println("candidate_count_after_reduction=" *
        "$(gpu_audit.candidate_count_after_reduction)")
    println("dominated_candidates=$(gpu_audit.dominated_candidates)")
    println("arc_inconsistent_candidates=" *
        "$(gpu_audit.arc_inconsistent_candidates)")
    println("component_count=$(gpu_audit.component_count)")
    println("largest_component_groups=$(gpu_audit.largest_component_groups)")
    println("search_nodes=$(gpu_audit.search_nodes)")
    println("cpu_gpu_assignment_identical=true")
    println("exact_float64_minimum=true")
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
