using Test
using VascularTreeSim
using CUDA
using StaticArrays
using Statistics
using LinearAlgebra
using Random
using Serialization
using TOML

CUDA.functional() || error(
    "coupled perfusion GPU validation requires functional CUDA")
devices = collect(CUDA.devices())
length(devices) == 1 || error(
    "coupled perfusion validation requires exactly one visible GPU")
physical_gpu = get(ENV, "VTS_PHYSICAL_GPUS", "")
occursin(r"^[0-9]+$", physical_gpu) || error(
    "VTS_PHYSICAL_GPUS must identify exactly one checked physical GPU")
get(ENV, "CUDA_DEVICE_ORDER", "") == "PCI_BUS_ID" || error(
    "CUDA_DEVICE_ORDER=PCI_BUS_ID is required for stable GPU identity")
get(ENV, "CUDA_VISIBLE_DEVICES", "") == physical_gpu || error(
    "CUDA_VISIBLE_DEVICES must equal the checked physical GPU index")
expected_uuid = lowercase(replace(strip(get(
    ENV, "VTS_EXPECTED_GPU_UUID", "")), r"^GPU-"i => ""))
isempty(expected_uuid) && error(
    "VTS_EXPECTED_GPU_UUID must record the adjacent NVML preflight UUID")
observed_uuid = lowercase(string(CUDA.uuid(only(devices))))
observed_uuid == expected_uuid || error(
    "CUDA UUID $(observed_uuid) does not match checked NVML UUID " *
    "$(expected_uuid)")

include(joinpath(
    dirname(@__DIR__), "test", "test_microvascular_perfusion_graph.jl"))

println(
    "COUPLED_PERFUSION_GPU_PASS physical_gpu=$(physical_gpu) " *
    "gpu_uuid=$(observed_uuid) visible_devices=$(length(devices))")
