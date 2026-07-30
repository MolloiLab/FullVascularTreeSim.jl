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
        "route-portal benchmark requires exactly one visible GPU")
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

function deterministic_queries(graph::VTS.DomainGraph, count::Int)
    count >= 1 || error("query count must be positive")
    node_count = length(graph.points)
    node_count >= 1 || error("route graph must not be empty")
    points_cm = Matrix{Float64}(undef, count, 3)
    # A coprime multiplicative permutation distributes queries over the full
    # heart graph. The bounded offsets are only a throughput fixture; this
    # script does not claim a biological outlet distribution or coverage
    # measurement.
    for query in 1:count
        node = mod1(65_537 * query, node_count)
        base = graph.points[node]
        code = UInt64(query) * UInt64(0x9e3779b97f4a7c15)
        @inbounds for axis in 1:3
            byte = Float64((code >> (8 * (axis - 1))) & UInt64(0xff))
            offset_cm = (byte / 255.0 - 0.5) * 0.02
            points_cm[query, axis] = base[axis] + offset_cm
        end
    end
    return points_cm
end

function main()
    length(ARGS) in (1, 2) || error(
        "usage: benchmark_gpu_route_portal_partition.jl " *
        "ROUTE_GRAPH_JLS [QUERY_COUNT]")
    graph_path = abspath(ARGS[1])
    isfile(graph_path) || error(
        "route graph does not exist: $(graph_path)")
    query_count = length(ARGS) == 2 ? parse(Int, ARGS[2]) : 2_545_000
    physical_gpu, observed_uuid = checked_gpu!()

    payload = open(deserialize, graph_path)
    graph = payload isa VTS.DomainGraph ? payload :
        get(payload, "graph", nothing)
    graph isa VTS.DomainGraph || error(
        "route graph checkpoint does not contain a DomainGraph")
    queries = deterministic_queries(graph, query_count)

    # Exclude compilation with a tiny invocation on the same graph.
    VTS._gpu_seeded_route_portal_partition(
        queries[1:min(query_count, 4_096), :], graph; use_gpu=true)
    result = nothing
    elapsed_seconds = @elapsed result =
        VTS._gpu_seeded_route_portal_partition(
            queries, graph; use_gpu=true)
    result.audit.valid || error("route-portal partition audit failed")

    println("[gpu-route-portal-partition-benchmark]")
    println("cuda_device=$(CUDA.name(CUDA.device()))")
    println("physical_gpu=$(physical_gpu)")
    println("cuda_uuid=$(observed_uuid)")
    println("scope=throughput_fixture_not_biological_coverage")
    println("graph_nodes=$(length(graph.points))")
    println("terminal_queries=$(query_count)")
    println("active_portals=$(result.audit.active_portals)")
    println("maximum_portal_load=$(result.audit.maximum_portal_load)")
    println("ambiguous_cpu_rechecks=" *
            "$(result.audit.ambiguous_cpu_rechecks)")
    println("nearest_backend=$(result.audit.nearest_backend)")
    println("grouping_backend=$(result.audit.grouping_backend)")
    println("nearest_kernel_and_rechecks_seconds=" *
            "$(result.audit.nearest_seconds)")
    println("partition_and_grouping_seconds=$(elapsed_seconds)")
    println("p95_fixture_connector_mm=" *
            "$(10result.audit.p95_nearest_connector_cm)")
    println("maximum_fixture_connector_mm=" *
            "$(10result.audit.maximum_nearest_connector_cm)")
    println("terminal_load_conservation=" *
            "$(sum(result.portal_loads; init=0) == query_count)")
end

main()
