#!/usr/bin/env julia
using CUDA
using LinearAlgebra
using Serialization
using StaticArrays
using Statistics
using VascularTreeSim

const VTS = VascularTreeSim

function main()
length(ARGS) == 2 || error(
    "usage: validate_gpu_route_forest_checkpoint.jl " *
    "ROOT_CHECKPOINT_DIR ROUTE_GRAPH_JLS")
checkpoint_dir = abspath(ARGS[1])
graph_path = abspath(ARGS[2])
isdir(checkpoint_dir) || error(
    "root checkpoint directory does not exist: $(checkpoint_dir)")
isfile(graph_path) || error("route graph does not exist: $(graph_path)")

CUDA.functional() || error("CUDA is not functional")
VTS.gpu_available() || error("VascularTreeSim CUDA extension is inactive")
devices = collect(CUDA.devices())
length(devices) == 1 || error(
    "GPU route-forest validation requires exactly one visible GPU")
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

graph_payload = open(deserialize, graph_path)
graph = graph_payload isa VTS.DomainGraph ? graph_payload :
    get(graph_payload, "graph", nothing)
graph isa VTS.DomainGraph || error(
    "route graph checkpoint does not contain a DomainGraph")
static_path = joinpath(checkpoint_dir, "hierarchy_static_contract.jls")
isfile(static_path) || error(
    "root checkpoint lacks hierarchy_static_contract.jls")
static_payload = open(deserialize, static_path)
points_cm = Matrix{Float64}(static_payload["planned_frontier_points_cm"])
contract = static_payload["contract"]

shard_names = sort!(filter(readdir(checkpoint_dir)) do name
    startswith(name, "hierarchy_root_territory_") &&
        endswith(name, ".jls")
end)
isempty(shard_names) && error("root checkpoint contains no territory shards")
candidate_groups = Vector{Vector{VTS._PlannedRootCandidate}}()
for name in shard_names
    payload = open(deserialize, joinpath(checkpoint_dir, name))
    append!(candidate_groups, payload["candidate_groups"])
end
all(!isempty, candidate_groups) || error(
    "root checkpoint contains an empty candidate group")

sgrid = VTS._build_graph_spatial_grid(graph)
source_cost_by_node = Dict{Int, Float64}()
anchor_count = 0
maximum_anchor_connector_cm = 0.0
for candidates in candidate_groups, candidate in candidates
    anchor_count += 1
    node, distance_cm = VTS._nearest_graph_index(sgrid, candidate.anchor.point)
    source_cost_by_node[node] = min(
        get(source_cost_by_node, node, Inf), distance_cm)
    maximum_anchor_connector_cm = max(
        maximum_anchor_connector_cm, distance_cm)
end
sources = sort!(collect(keys(source_cost_by_node)))
source_costs = [source_cost_by_node[source] for source in sources]

terminal_nodes = Int[]
terminal_connector_cm = Float64[]
for row in axes(points_cm, 1)
    point = SVector(points_cm[row, 1], points_cm[row, 2], points_cm[row, 3])
    node, distance_cm = VTS._nearest_graph_index(sgrid, point)
    push!(terminal_nodes, node)
    push!(terminal_connector_cm, distance_cm)
end
terminal_loads = ones(Int, length(terminal_nodes))

# Kernel compilation is excluded from the measured checkpoint solve.
warm_graph = VTS.DomainGraph(
    SVector{3, Float64}[SVector(0.0, 0.0, 0.0),
                        SVector(1.0, 0.0, 0.0)],
    Vector{Int}[[2], [1]], Vector{Float64}[[1.0], [1.0]])
VTS._gpu_certified_multisource_shortest_paths(warm_graph, [1])

csr = VTS._domain_graph_csr(graph)
cold_route_field = nothing
cold_route_field_seconds = @elapsed cold_route_field =
    VTS._gpu_certified_multisource_shortest_paths(
        csr, sources; source_costs=source_costs)
workspace = nothing
workspace_initialization_seconds = @elapsed workspace =
    VTS._init_certified_gpu_route_field_workspace(csr)
route_field = nothing
route_field_seconds = 0.0
persistent_repeat_seconds = Float64[]
try
    route_field_seconds = @elapsed route_field =
        VTS._gpu_certified_multisource_shortest_paths(
            csr, sources;
            source_costs=source_costs,
            workspace=workspace)
    for _ in 1:8
        push!(persistent_repeat_seconds, @elapsed begin
            repeated = VTS._gpu_certified_multisource_shortest_paths(
                csr, sources;
                source_costs=source_costs,
                workspace=workspace)
            repeated.distances == route_field.distances || error(
                "persistent route workspace changed certified distances")
            repeated.predecessors == route_field.predecessors || error(
                "persistent route workspace changed deterministic predecessors")
        end)
    end
finally
    workspace === nothing ||
        VTS._free_certified_gpu_route_field_workspace!(workspace)
end
cold_route_field.distances == route_field.distances || error(
    "cold and persistent route fields disagree")
cold_route_field.predecessors == route_field.predecessors || error(
    "cold and persistent route predecessors disagree")
forest = nothing
forest_seconds = @elapsed forest = VTS._assemble_certified_route_forest(
    graph, route_field, terminal_nodes, terminal_loads;
    terminal_diameter_cm=contract.terminal_diameter_cm,
    gamma=contract.gamma,
    proximal_gamma=contract.proximal_gamma,
    transition_diameter_cm=contract.murray_transition_diameter_cm,
    route_csr=csr)
self_clearance = nothing
self_clearance_seconds = @elapsed self_clearance =
    VTS._audit_certified_route_forest_self_clearance(
        graph, forest;
        use_gpu=true,
        gpu_device_count=1,
        gpu_minimum_pairs=1)
self_clearance_cpu = VTS._audit_certified_route_forest_self_clearance(
    graph, forest; use_gpu=false)
self_clearance_cpu.conflict_pairs == self_clearance.conflict_pairs || error(
    "GPU-screened and CPU route-forest conflicts disagree")

# Classify the exact conflicts before trying any remedy. A zero-distance
# intersection of nonincident graph edges is a discretization-topology defect;
# a positive-distance violation is instead a finite-radius clearance defect.
# Keeping those mechanisms separate is essential when selecting a constructive
# correction.
route_root = zeros(Int, length(graph.points))
for node in findall(forest.active_nodes)
    current = node
    for _ in 1:length(graph.points)
        predecessor = Int(route_field.predecessors[current])
        if predecessor == 0
            route_root[node] = current
            break
        end
        current = predecessor
    end
    route_root[node] != 0 || error(
        "active route-forest node has no certified source root")
end
conflict_diagnostics = map(self_clearance.conflict_pairs) do pair
    first_edge = forest.edges[pair[1]]
    second_edge = forest.edges[pair[2]]
    first_start = graph.points[Int(first_edge.parent)]
    first_stop = graph.points[Int(first_edge.child)]
    second_start = graph.points[Int(second_edge.parent)]
    second_stop = graph.points[Int(second_edge.child)]
    distance_cm = VTS._distance_segment_segment_cm(
        first_start, first_stop, second_start, second_stop)
    clearance_cm = 0.5 *
        (first_edge.diameter_cm + second_edge.diameter_cm)
    return (
        positions=pair,
        graph_edges=((first_edge.parent, first_edge.child),
                     (second_edge.parent, second_edge.child)),
        loads=(first_edge.terminal_count, second_edge.terminal_count),
        lengths_mm=(10first_edge.length_cm, 10second_edge.length_cm),
        distance_mm=10distance_cm,
        clearance_mm=10clearance_cm,
        same_source=route_root[Int(first_edge.parent)] ==
            route_root[Int(second_edge.parent)],
        directions_mm=(10 .* (first_stop - first_start),
                       10 .* (second_stop - second_start)),
    )
end
zero_distance_conflicts = count(
    diagnostic -> diagnostic.distance_mm <= 1.0e-10,
    conflict_diagnostics)
same_source_conflicts = count(
    diagnostic -> diagnostic.same_source, conflict_diagnostics)
cover_replan = nothing
cover_replan_seconds = @elapsed cover_replan =
    VTS._gpu_self_clear_route_forest_cover_replan(
    graph, sources, source_costs, terminal_nodes, terminal_loads;
    terminal_diameter_cm=contract.terminal_diameter_cm,
    gamma=contract.gamma,
    proximal_gamma=contract.proximal_gamma,
    transition_diameter_cm=contract.murray_transition_diameter_cm,
    maximum_rounds=64,
    gpu_device_count=1,
    gpu_minimum_pairs=512)

independent_edge_traversals = 0
for terminal in terminal_nodes
    node = terminal
    for _ in 1:length(graph.points)
        predecessor = Int(route_field.predecessors[node])
        predecessor == 0 && break
        independent_edge_traversals += 1
        node = predecessor
    end
end
shared_edge_fraction = independent_edge_traversals == 0 ? 0.0 :
    1.0 - length(forest.edges) / independent_edge_traversals
maximum_diameter_cm = maximum(
    edge.diameter_cm for edge in forest.edges; init=0.0)
source_load_values = collect(values(forest.source_loads))

println("[gpu-route-forest-checkpoint-validator]")
println("cuda_device=$(CUDA.name(CUDA.device()))")
println("physical_gpu=$(physical_gpu)")
println("cuda_uuid=$(observed_uuid)")
println("graph_nodes=$(length(graph.points))")
println("directed_edges=$(sum(length, graph.neighbors; init=0))")
println("territory_shards=$(length(shard_names))")
println("candidate_groups=$(length(candidate_groups))")
println("anchor_candidates=$(anchor_count)")
println("unique_graph_sources=$(length(sources))")
println("terminal_portals=$(length(terminal_nodes))")
println("unique_terminal_graph_nodes=$(length(unique(terminal_nodes)))")
println("maximum_anchor_connector_mm=$(10maximum_anchor_connector_cm)")
println("terminal_connector_p95_mm=$(10quantile(terminal_connector_cm, 0.95))")
println("cold_route_field_seconds=$(cold_route_field_seconds)")
println("workspace_initialization_seconds=$(workspace_initialization_seconds)")
println("route_field_seconds=$(route_field_seconds)")
println("persistent_route_field_median_seconds=" *
        "$(median(persistent_repeat_seconds))")
println("persistent_route_field_minimum_seconds=" *
        "$(minimum(persistent_repeat_seconds))")
println("route_field_iterations=$(route_field.device_iterations)")
println("route_field_certificate_valid=$(route_field.audit.valid)")
println("forest_assembly_seconds=$(forest_seconds)")
println("forest_active_nodes=$(forest.audit.active_nodes)")
println("forest_edges=$(forest.audit.edges)")
println("independent_edge_traversals=$(independent_edge_traversals)")
println("shared_edge_fraction=$(shared_edge_fraction)")
println("active_sources=$(forest.audit.active_sources)")
println("source_load_minimum=$(minimum(source_load_values))")
println("source_load_median=$(median(source_load_values))")
println("source_load_maximum=$(maximum(source_load_values))")
println("maximum_branch_degree=$(forest.audit.maximum_branch_degree)")
println("nonbinary_branch_nodes=$(forest.audit.nonbinary_branch_nodes)")
println("maximum_outlet_degree=$(forest.audit.maximum_outlet_degree)")
println("nonbinary_outlet_nodes=$(forest.audit.nonbinary_outlet_nodes)")
println("self_clearance_seconds=$(self_clearance_seconds)")
println("self_clearance_broad_phase_pairs=" *
        "$(self_clearance.audit.broad_phase_pairs)")
println("self_clearance_gpu_screened_pairs=" *
        "$(self_clearance.audit.gpu_screened_pairs)")
println("self_clearance_gpu_positive_pairs=" *
        "$(self_clearance.audit.gpu_positive_pairs)")
println("self_clearance_cpu_exact_pairs=" *
        "$(self_clearance.audit.cpu_exact_pairs)")
println("self_clearance_exact_contact_pairs=" *
        "$(self_clearance.audit.exact_contact_pairs)")
println("self_clearance_local_connected_overlap_pairs=" *
        "$(self_clearance.audit.local_connected_overlap_pairs)")
println("self_clearance_exact_conflicts=" *
        "$(self_clearance.audit.exact_conflict_pairs)")
println("self_clearance_zero_distance_conflicts=$(zero_distance_conflicts)")
println("self_clearance_positive_distance_conflicts=" *
        "$(length(conflict_diagnostics) - zero_distance_conflicts)")
println("self_clearance_same_source_conflicts=$(same_source_conflicts)")
println("self_clearance_cross_source_conflicts=" *
        "$(length(conflict_diagnostics) - same_source_conflicts)")
println("self_clearance_conflict_diagnostics=$(conflict_diagnostics)")
println("self_clearance_valid=$(self_clearance.audit.valid)")
println("self_clearance_gpu_cpu_identical=true")
println("cover_replan_seconds=$(cover_replan_seconds)")
println("cover_replan_status=$(cover_replan.status)")
println("cover_replan_valid=$(cover_replan.audit.valid)")
println("cover_replan_rounds=$(cover_replan.audit.rounds)")
println("cover_replan_fields_solved=$(cover_replan.audit.fields_solved)")
println("cover_replan_search_nodes=" *
        "$(cover_replan.audit.total_cover_search_nodes)")
println("cover_replan_conflict_history=" *
        "$(cover_replan.audit.conflict_history)")
println("cover_replan_cover_sizes=$(cover_replan.audit.cover_sizes)")
println("cover_replan_conservative_edge_exclusions=" *
        "$(cover_replan.audit.conservative_edge_exclusions)")
println("maximum_murray_diameter_mm=$(10maximum_diameter_cm)")
println("normalized_minimum_work_cm=" *
        "$(forest.audit.normalized_minimum_work_cm)")
println("forest_conservation_valid=$(forest.audit.valid)")
println("scope=topology_and_load_prototype_not_collision_accepted_construction")
end

main()
