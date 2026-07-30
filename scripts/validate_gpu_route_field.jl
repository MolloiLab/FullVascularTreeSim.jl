#!/usr/bin/env julia

using CUDA
using Serialization
using StaticArrays
using VascularTreeSim

const VTS = VascularTreeSim

CUDA.functional() || error("CUDA is not functional")
VTS.gpu_available() || error("VascularTreeSim CUDA extension is inactive")
devices = collect(CUDA.devices())
length(devices) == 1 || error(
    "GPU route-field validation requires exactly one visible GPU")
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
    "CUDA UUID $(observed_uuid) does not match NVML UUID $(expected_uuid)")

function synthetic_graph(side::Int)
    side >= 2 || error("synthetic graph side must be at least two")
    points = SVector{3, Float64}[]
    for z in 1:side, y in 1:side, x in 1:side
        push!(points, SVector(Float64(x), Float64(y), Float64(z)))
    end
    node(x, y, z) = x + (y - 1) * side + (z - 1) * side^2
    neighbors = [Int[] for _ in points]
    costs = [Float64[] for _ in points]
    for z in 1:side, y in 1:side, x in 1:side
        current = node(x, y, z)
        for (dx, dy, dz) in
                ((-1, 0, 0), (1, 0, 0), (0, -1, 0),
                 (0, 1, 0), (0, 0, -1), (0, 0, 1))
            xx, yy, zz = x + dx, y + dy, z + dz
            1 <= xx <= side && 1 <= yy <= side && 1 <= zz <= side ||
                continue
            push!(neighbors[current], node(xx, yy, zz))
            push!(costs[current], 1.0)
        end
    end
    return VTS.DomainGraph(points, neighbors, costs)
end

function load_graph()
    isempty(ARGS) && return synthetic_graph(20)
    length(ARGS) == 1 || error(
        "usage: validate_gpu_route_field.jl [ROUTE_GRAPH_JLS]")
    payload = open(deserialize, abspath(only(ARGS)))
    graph = payload isa VTS.DomainGraph ? payload : get(payload, "graph", nothing)
    graph isa VTS.DomainGraph || error(
        "route graph checkpoint does not contain a DomainGraph")
    return graph
end

graph = load_graph()
node_count = length(graph.points)
sources = sort!(unique!(clamp.(
    [1, fld(node_count, 4), fld(node_count, 2),
     fld(3node_count, 4), node_count], 1, node_count)))

println("[gpu-route-field-validator]")
println("cuda_device=$(CUDA.name(CUDA.device()))")
println("physical_gpu=$(physical_gpu)")
println("cuda_uuid=$(observed_uuid)")
println("nodes=$(node_count)")
println("directed_edges=$(sum(length, graph.neighbors; init=0))")
println("sources=$(sources)")
flush(stdout)

# Compile the kernel on a bounded graph before timing the requested workload.
warm_graph = synthetic_graph(4)
warm = VTS._gpu_certified_multisource_shortest_paths(
    warm_graph, [1, length(warm_graph.points)])
warm.audit.valid || error("GPU route-field warm-up certificate failed")

csr = VTS._domain_graph_csr(graph)
device_result = nothing
gpu_seconds = @elapsed device_result =
    VTS._gpu_multisource_shortest_distances(
        csr.offsets, csr.neighbors, csr.costs, Int32.(sources))
gpu_distances = Vector{Float64}(device_result.distances)
gpu_predecessors = VTS._deterministic_shortest_path_predecessors(
    csr, sources, gpu_distances)
gpu_audit = VTS._audit_multisource_shortest_path_certificate(
    csr, sources, gpu_distances, gpu_predecessors)

cpu_result = nothing
cpu_seconds = @elapsed cpu_result =
    VTS._multisource_shortest_paths_cpu(csr, sources)
cpu_audit = VTS._audit_multisource_shortest_path_certificate(
    csr, sources, cpu_result.distances, cpu_result.predecessors)
cpu_audit.valid || error("CPU Dijkstra reference certificate failed")

finite_nodes = findall(isfinite, cpu_result.distances)
gpu_audit.reachable_nodes == length(finite_nodes) || error(
    "CPU/GPU reachable-node counts differ")
maximum_absolute_error = maximum(
    abs(gpu_distances[node] - cpu_result.distances[node])
    for node in finite_nodes; init=0.0)
maximum_relative_error = maximum(
    abs(gpu_distances[node] - cpu_result.distances[node]) /
        max(abs(cpu_result.distances[node]), 1.0)
    for node in finite_nodes; init=0.0)
if !gpu_audit.valid || maximum_relative_error > 1.0e-10
    mismatches = sort!(collect(finite_nodes); by=node ->
        abs(gpu_distances[node] - cpu_result.distances[node]), rev=true)
    resize!(mismatches, min(length(mismatches), 8))
    println("gpu_seconds=$(gpu_seconds)")
    println("cpu_seconds=$(cpu_seconds)")
    println("gpu_iterations=$(device_result.iterations)")
    println("gpu_relaxations=$(device_result.relaxations)")
    println("gpu_audit=$(gpu_audit)")
    for node in mismatches
        difference = gpu_distances[node] - cpu_result.distances[node]
        difference == 0.0 && continue
        println("mismatch_node=$(node) gpu=$(gpu_distances[node]) " *
            "cpu=$(cpu_result.distances[node]) difference=$(difference)")
    end
    flush(stdout)
end
gpu_audit.valid || error("GPU route-field certificate failed")
maximum_relative_error <= 1.0e-10 || error(
    "GPU route distances disagree with CPU Dijkstra: " *
    "absolute=$(maximum_absolute_error), relative=$(maximum_relative_error)")

source_costs = [0.01 * (index - 1) for index in eachindex(sources)]
weighted_gpu = nothing
weighted_gpu_seconds = @elapsed weighted_gpu =
    VTS._gpu_certified_multisource_shortest_paths(
        csr, sources; source_costs=source_costs)
weighted_cpu = VTS._multisource_shortest_paths_cpu(
    csr, sources; source_costs=source_costs)
weighted_error = maximum(abs.(
    weighted_gpu.distances .- weighted_cpu.distances))
weighted_error == 0.0 || error(
    "weighted GPU route field disagrees with exact CPU Dijkstra")

goals = [max(1, fld(node_count, 3))]
goal_costs = [0.02 * (index - 1) for index in eachindex(goals)]
connector_result = VTS._gpu_certified_shortest_path_candidates(
    graph, sources, source_costs, goals, goal_costs)
isempty(connector_result.path) && error(
    "GPU connector route unexpectedly has no path")
cpu_connector_path = VTS._shortest_path_astar_candidates!(
    VTS.RouteWorkspace(node_count), graph,
    sources, source_costs, goals, goal_costs,
    graph.points[first(goals)])
isempty(cpu_connector_path) && error(
    "CPU connector route unexpectedly has no path")
source_cost_by_node = Dict{Int, Float64}()
for (source, cost) in zip(sources, source_costs)
    source_cost_by_node[source] = min(
        get(source_cost_by_node, source, Inf), cost)
end
goal_cost_by_node = Dict{Int, Float64}()
for (goal, cost) in zip(goals, goal_costs)
    goal_cost_by_node[goal] = min(
        get(goal_cost_by_node, goal, Inf), cost)
end
function connector_total(path)
    total = source_cost_by_node[first(path)] +
        goal_cost_by_node[last(path)]
    for position in 1:(length(path) - 1)
        source = path[position]
        destination = path[position + 1]
        edge = findfirst(==(destination), graph.neighbors[source])
        edge === nothing && error("connector path contains a nonedge")
        total += graph.costs[source][edge]
    end
    return total
end
cpu_connector_total = connector_total(cpu_connector_path)
isapprox(connector_result.total_cost, cpu_connector_total;
         rtol=1.0e-12, atol=1.0e-12) || error(
    "GPU and CPU connector-route optima disagree")

forbidden_connector_total = NaN
if length(connector_result.path) >= 2
    middle = max(1, fld(length(connector_result.path), 2))
    forbidden = Set([VTS._route_undirected_edge_key(
        connector_result.path[middle], connector_result.path[middle + 1])])
    forbidden_gpu = VTS._gpu_certified_shortest_path_candidates(
        graph, sources, source_costs, goals, goal_costs;
        forbidden_edges=forbidden)
    forbidden_cpu = VTS._shortest_path_astar_candidates!(
        VTS.RouteWorkspace(node_count), graph,
        sources, source_costs, goals, goal_costs,
        graph.points[first(goals)]; forbidden_edges=forbidden)
    isempty(forbidden_gpu.path) == isempty(forbidden_cpu) || error(
        "GPU/CPU forbidden-edge reachability differs")
    if !isempty(forbidden_cpu)
        forbidden_connector_total = connector_total(forbidden_cpu)
        isapprox(forbidden_gpu.total_cost, forbidden_connector_total;
                 rtol=1.0e-12, atol=1.0e-12) || error(
            "GPU/CPU forbidden-edge connector optima disagree")
    end
end

println("gpu_seconds=$(gpu_seconds)")
println("cpu_seconds=$(cpu_seconds)")
println("speedup=$(cpu_seconds / gpu_seconds)")
println("gpu_iterations=$(device_result.iterations)")
println("gpu_relaxations=$(device_result.relaxations)")
println("maximum_absolute_error=$(maximum_absolute_error)")
println("maximum_relative_error=$(maximum_relative_error)")
println("weighted_gpu_seconds=$(weighted_gpu_seconds)")
println("weighted_maximum_absolute_error=$(weighted_error)")
println("connector_total=$(connector_result.total_cost)")
println("forbidden_connector_total=$(forbidden_connector_total)")
println("certificate_valid=true")
