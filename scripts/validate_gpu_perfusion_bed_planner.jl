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
        "perfusion-bed validation requires exactly one visible GPU")
    physical_gpu = strip(get(ENV, "VTS_PHYSICAL_GPUS", ""))
    occursin(r"^[0-9]+$", physical_gpu) || error(
        "VTS_PHYSICAL_GPUS must name exactly one checked physical GPU")
    get(ENV, "CUDA_DEVICE_ORDER", "") == "PCI_BUS_ID" || error(
        "CUDA_DEVICE_ORDER=PCI_BUS_ID is required")
    get(ENV, "CUDA_VISIBLE_DEVICES", "") == physical_gpu || error(
        "CUDA_VISIBLE_DEVICES must equal VTS_PHYSICAL_GPUS")
    expected_uuid = lowercase(replace(strip(get(
        ENV, "VTS_EXPECTED_GPU_UUID", "")), r"^GPU-"i => ""))
    observed_uuid = lowercase(string(CUDA.uuid(only(devices))))
    observed_uuid == expected_uuid || error(
        "visible CUDA UUID does not match the adjacent NVML preflight")
    return physical_gpu, observed_uuid
end

function validation_domain()
    mask = trues(24, 24, 24)
    origin = SVector(0.0, 0.0, 0.0)
    spacing = SVector(0.05, 0.05, 0.05)
    outer_points = [
        0.0 0.6 0.6
        1.2 0.6 0.6
        0.6 0.0 0.6
        0.6 1.2 0.6
        0.6 0.6 0.0
        0.6 0.6 1.2
    ]
    outer_normals = [
        -1.0 0.0 0.0
         1.0 0.0 0.0
         0.0 -1.0 0.0
         0.0 1.0 0.0
         0.0 0.0 -1.0
         0.0 0.0 1.0
    ]
    outer_grid = VTS._exact_site_grid(outer_points)
    return VTS.VoxelShellDomain(
        mask, origin, spacing, SVector(0.6, 0.6, 0.6),
        outer_points, outer_normals,
        Matrix{Float64}[], Matrix{Float64}[],
        outer_grid, VTS.PointCloudGrid[])
end

function validation_centers()
    values = collect(0.20:0.08:1.00)
    centers = Matrix{Float64}(undef, length(values)^3, 3)
    row = 0
    for z in values, y in values, x in values
        row += 1
        centers[row, 1] = x
        centers[row, 2] = y
        centers[row, 3] = z
    end
    return centers
end

function fixed_obstacle()
    tree = VTS.GrowthTree(
        "fixed-obstacle",
        SVector{3, Float64}[
            SVector(0.20, 0.20, 0.12),
            SVector(0.20, 0.20, 0.28),
        ],
        [0, 1], [0, 1], Vector{Int}[Int[2], Int[]],
        [1], [2], [0.04], ["xcat"], [true], [0, 0],
        0.01, 1, 0.04)
    network = VTS.VascularNetwork(
        "fixed-obstacle", :arterial, :away_from_root, "fixture",
        tree; provenance=:xcat)
    return VTS.growth_collision_obstacle(network)
end

function main()
    physical_gpu, observed_uuid = checked_gpu!()
    domain = validation_domain()
    centers = validation_centers()
    obstacles = (fixed_obstacle(),)
    common = (
        separation_cm=0.019,
        arterial_terminal_radius_cm=0.005,
        venous_terminal_radius_cm=0.006,
        angular_candidates=16,
        fixed_collision_obstacles=obstacles,
        gpu_device_count=1,
    )
    cpu = VTS._plan_perfusion_bed_candidates(
        domain, centers; common..., use_gpu=false)
    gpu = VTS._plan_perfusion_bed_candidates(
        domain, centers; common..., use_gpu=true)
    cpu.feasible == gpu.feasible || error(
        "CPU/GPU perfusion feasibility differs")
    cpu.orientation_indices == gpu.orientation_indices || error(
        "CPU/GPU earliest feasible orientations differ")
    isapprox(cpu.arterial_points_cm, gpu.arterial_points_cm;
        rtol=2.0e-13, atol=2.0e-13) || error(
        "CPU/GPU arterial endpoint coordinates differ")
    isapprox(cpu.venous_points_cm, gpu.venous_points_cm;
        rtol=2.0e-13, atol=2.0e-13) || error(
        "CPU/GPU venous endpoint coordinates differ")
    gpu.audit.gpu_certified_candidates > 0 || error(
        "GPU validation did not exercise a certified candidate")
    gpu.audit.cpu_rechecked_candidates > 0 || error(
        "GPU validation did not exercise exact CPU fallback")
    println("[gpu-perfusion-bed-validation]")
    println("physical_gpu=$(physical_gpu)")
    println("cuda_uuid=$(observed_uuid)")
    println("candidates=$(size(centers, 1))")
    println("feasible=$(count(gpu.feasible))")
    println("gpu_certified=$(gpu.audit.gpu_certified_candidates)")
    println("cpu_rechecked=$(gpu.audit.cpu_rechecked_candidates)")
    println("surface_ambiguous=$(gpu.audit.surface_ambiguous_candidates)")
    println("conservative_prefix=$(gpu.audit.conservative_prefix_candidates)")
    println("status=accepted")
end

main()

