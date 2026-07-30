"""
GPU-planned, CPU-certified route fields for the static myocardial graph.

The device is responsible for parallel relaxation. It is deliberately not the
scientific authority: deterministic predecessors are reconstructed on the host
and a complete Bellman/path certificate proves global shortest-path optimality
before a field can be consumed by vascular construction.
"""

"""
Deterministic compressed-sparse-row representation of a `DomainGraph`.

Offsets use Julia's one-based convention: neighbors of node `v` occupy
`offsets[v]:(offsets[v + 1] - 1)`. Each row is sorted by neighbor identifier,
which makes CPU certificates and GPU inputs independent of dictionary order.
"""
struct _DomainGraphCSR
    offsets::Vector{Int32}
    neighbors::Vector{Int32}
    costs::Vector{Float64}
    incoming_offsets::Vector{Int32}
    incoming_neighbors::Vector{Int32}
    incoming_costs::Vector{Float64}
    incoming_edges::Vector{Int32}
end

"""
Core-owned identity wrapper around one persistent CUDA route workspace.

Holding the CSR beside the opaque extension state prevents a device buffer
from being reused with a different graph that happens to have the same shape.
Every solve still reconstructs predecessors and runs the complete CPU
certificate before returning.
"""
mutable struct _CertifiedGPURouteFieldWorkspace
    csr::_DomainGraphCSR
    graph::Union{Nothing, DomainGraph}
    state::Any
    closed::Bool
end

function _init_certified_gpu_route_field_workspace(csr::_DomainGraphCSR)
    gpu_available() || error(
        "persistent GPU route fields require a loaded functional backend")
    state = _gpu_init_route_field_state(
        csr.offsets, csr.neighbors, csr.costs)
    return _CertifiedGPURouteFieldWorkspace(csr, nothing, state, false)
end

function _init_certified_gpu_route_field_workspace(graph::DomainGraph)
    workspace = _init_certified_gpu_route_field_workspace(
        _domain_graph_csr(graph))
    workspace.graph = graph
    return workspace
end

function _free_certified_gpu_route_field_workspace!(
        workspace::_CertifiedGPURouteFieldWorkspace)
    workspace.closed && return nothing
    _gpu_free_route_field_state!(workspace.state)
    workspace.state = nothing
    workspace.closed = true
    return nothing
end

function _assert_route_workspace_graph(
        workspace::_CertifiedGPURouteFieldWorkspace,
        csr::_DomainGraphCSR)
    workspace.closed && error("GPU route-field workspace has been closed")
    workspace.csr.offsets === csr.offsets &&
        workspace.csr.neighbors === csr.neighbors &&
        workspace.csr.costs === csr.costs || error(
            "GPU route-field workspace belongs to a different CSR graph")
    return nothing
end

function _domain_graph_csr(graph::DomainGraph)
    node_count = length(graph.points)
    node_count <= typemax(Int32) || error(
        "GPU route CSR supports at most $(typemax(Int32)) nodes")
    length(graph.neighbors) == node_count || error(
        "route graph neighbor rows do not match its points")
    length(graph.costs) == node_count || error(
        "route graph cost rows do not match its points")
    directed_edge_count = sum(length, graph.neighbors; init=0)
    directed_edge_count + 1 <= typemax(Int32) || error(
        "GPU route CSR has too many directed edges for Int32 offsets")
    offsets = Vector{Int32}(undef, node_count + 1)
    neighbors = Vector{Int32}(undef, directed_edge_count)
    costs = Vector{Float64}(undef, directed_edge_count)
    cursor = 1
    for node in 1:node_count
        offsets[node] = Int32(cursor)
        length(graph.neighbors[node]) == length(graph.costs[node]) || error(
            "route graph neighbor/cost row mismatch at node $(node)")
        row = collect(zip(graph.neighbors[node], graph.costs[node]))
        sort!(row; by=entry -> entry[1])
        for (neighbor, cost) in row
            1 <= neighbor <= node_count || error(
                "route graph neighbor $(neighbor) is outside 1:$(node_count)")
            isfinite(cost) && cost > 0.0 || error(
                "route graph edges must have finite positive costs")
            neighbors[cursor] = Int32(neighbor)
            costs[cursor] = cost
            cursor += 1
        end
    end
    offsets[end] = Int32(cursor)
    cursor == directed_edge_count + 1 || error(
        "route graph CSR cursor did not consume every directed edge")
    indegree = zeros(Int, node_count)
    for neighbor in neighbors
        indegree[Int(neighbor)] += 1
    end
    incoming_offsets = Vector{Int32}(undef, node_count + 1)
    incoming_offsets[1] = Int32(1)
    for node in 1:node_count
        incoming_offsets[node + 1] = Int32(
            Int(incoming_offsets[node]) + indegree[node])
    end
    incoming_neighbors = Vector{Int32}(undef, directed_edge_count)
    incoming_costs = Vector{Float64}(undef, directed_edge_count)
    incoming_edges = Vector{Int32}(undef, directed_edge_count)
    incoming_cursor = Int.(incoming_offsets[1:end-1])
    for source in 1:node_count
        for edge in Int(offsets[source]):(Int(offsets[source + 1]) - 1)
            destination = Int(neighbors[edge])
            position = incoming_cursor[destination]
            incoming_neighbors[position] = Int32(source)
            incoming_costs[position] = costs[edge]
            incoming_edges[position] = Int32(edge)
            incoming_cursor[destination] += 1
        end
    end
    # Route rows have small degree. Insertion sorting the parallel incoming
    # arrays avoids one allocation per graph node while fixing tie order.
    for node in 1:node_count
        first_edge = Int(incoming_offsets[node])
        last_edge = Int(incoming_offsets[node + 1]) - 1
        for position in (first_edge + 1):last_edge
            source = incoming_neighbors[position]
            cost = incoming_costs[position]
            forward_edge = incoming_edges[position]
            insertion = position
            while insertion > first_edge
                previous = insertion - 1
                previous_key = (
                    incoming_neighbors[previous],
                    incoming_costs[previous],
                    incoming_edges[previous])
                (source, cost, forward_edge) < previous_key || break
                incoming_neighbors[insertion] =
                    incoming_neighbors[previous]
                incoming_costs[insertion] = incoming_costs[previous]
                incoming_edges[insertion] = incoming_edges[previous]
                insertion = previous
            end
            incoming_neighbors[insertion] = source
            incoming_costs[insertion] = cost
            incoming_edges[insertion] = forward_edge
        end
    end
    return _DomainGraphCSR(
        offsets, neighbors, costs,
        incoming_offsets, incoming_neighbors, incoming_costs, incoming_edges)
end

function _validate_shortest_path_edge_mask(
        csr::_DomainGraphCSR, edge_enabled)
    edge_enabled === nothing && return nothing
    length(edge_enabled) == length(csr.neighbors) || error(
        "route edge mask must match the CSR directed-edge count")
    all(value -> value == 0 || value == 1, edge_enabled) || error(
        "route edge mask values must be zero or one")
    return nothing
end

function _normalize_shortest_path_sources(
        node_count::Int, sources, source_costs=nothing)
    raw_sources = collect(Int, sources)
    isempty(raw_sources) && error(
        "multi-source shortest paths require at least one source")
    all(source -> 1 <= source <= node_count, raw_sources) || error(
        "multi-source shortest-path source is outside the graph")
    raw_costs = source_costs === nothing ?
        zeros(Float64, length(raw_sources)) :
        collect(Float64, source_costs)
    length(raw_costs) == length(raw_sources) || error(
        "multi-source shortest-path source costs do not match sources")
    all(cost -> isfinite(cost) && cost >= 0.0, raw_costs) || error(
        "multi-source shortest-path source costs must be finite and " *
        "nonnegative")
    order = sortperm(eachindex(raw_sources); by=index ->
        (raw_sources[index], raw_costs[index], index))
    normalized_sources = Int[]
    normalized_costs = Float64[]
    for index in order
        source = raw_sources[index]
        cost = raw_costs[index]
        if isempty(normalized_sources) || last(normalized_sources) != source
            push!(normalized_sources, source)
            push!(normalized_costs, cost)
        else
            normalized_costs[end] = min(normalized_costs[end], cost)
        end
    end
    return normalized_sources, normalized_costs
end

_validate_shortest_path_sources(node_count::Int, sources) =
    first(_normalize_shortest_path_sources(node_count, sources))

@inline function _shortest_path_heap_push!(
        heap::Vector{Tuple{Float64, Int}}, item::Tuple{Float64, Int})
    push!(heap, item)
    position = length(heap)
    while position > 1
        parent = position >> 1
        heap[parent] <= heap[position] && break
        heap[parent], heap[position] = heap[position], heap[parent]
        position = parent
    end
    return nothing
end

@inline function _shortest_path_heap_pop!(
        heap::Vector{Tuple{Float64, Int}})
    item = heap[1]
    last_item = pop!(heap)
    if !isempty(heap)
        heap[1] = last_item
        position = 1
        while true
            smallest = position
            left = position << 1
            right = left + 1
            left <= length(heap) && heap[left] < heap[smallest] &&
                (smallest = left)
            right <= length(heap) && heap[right] < heap[smallest] &&
                (smallest = right)
            smallest == position && break
            heap[position], heap[smallest] = heap[smallest], heap[position]
            position = smallest
        end
    end
    return item
end

"""Exact deterministic CPU reference for the GPU route-field primitive."""
function _multisource_shortest_paths_cpu(
        csr::_DomainGraphCSR, sources;
        source_costs=nothing,
        edge_enabled=nothing)
    node_count = length(csr.offsets) - 1
    normalized_sources, normalized_source_costs =
        _normalize_shortest_path_sources(
            node_count, sources, source_costs)
    _validate_shortest_path_edge_mask(csr, edge_enabled)
    distances = fill(Inf, node_count)
    predecessors = zeros(Int32, node_count)
    seed_cost = fill(Inf, node_count)
    seed_cost[normalized_sources] .= normalized_source_costs
    heap = Tuple{Float64, Int}[]
    for (source, connector_cost) in
            zip(normalized_sources, normalized_source_costs)
        distances[source] = connector_cost
        _shortest_path_heap_push!(heap, (connector_cost, source))
    end
    while !isempty(heap)
        distance, node = _shortest_path_heap_pop!(heap)
        distance == distances[node] || continue
        for edge in Int(csr.offsets[node]):(Int(csr.offsets[node + 1]) - 1)
            edge_enabled !== nothing && edge_enabled[edge] == 0 && continue
            neighbor = Int(csr.neighbors[edge])
            candidate = distance + csr.costs[edge]
            if candidate < distances[neighbor] ||
                    (candidate == distances[neighbor] &&
                     candidate != seed_cost[neighbor] &&
                     (predecessors[neighbor] == 0 ||
                      node < predecessors[neighbor]))
                distances[neighbor] = candidate
                predecessors[neighbor] = Int32(node)
                _shortest_path_heap_push!(heap, (candidate, neighbor))
            end
        end
    end
    return (
        distances=distances,
        predecessors=predecessors,
        sources=normalized_sources,
        source_costs=normalized_source_costs,
        backend=:cpu_dijkstra,
    )
end

function _deterministic_shortest_path_predecessors(
        csr::_DomainGraphCSR,
        sources,
        distances::Vector{Float64};
        source_costs=nothing,
        edge_enabled=nothing)
    node_count = length(csr.offsets) - 1
    length(distances) == node_count || error(
        "shortest-path distance count does not match the graph")
    _validate_shortest_path_edge_mask(csr, edge_enabled)
    normalized_sources, normalized_source_costs =
        _normalize_shortest_path_sources(
            node_count, sources, source_costs)
    seed_cost = fill(Inf, node_count)
    seed_cost[normalized_sources] .= normalized_source_costs
    predecessors = zeros(Int32, node_count)
    for node in 1:node_count
        isfinite(distances[node]) || continue
        best_value = seed_cost[node]
        best_neighbor = 0
        incoming_range = Int(csr.incoming_offsets[node]):(Int(
            csr.incoming_offsets[node + 1]) - 1)
        for incoming in incoming_range
            forward_edge = Int(csr.incoming_edges[incoming])
            edge_enabled !== nothing &&
                edge_enabled[forward_edge] == 0 && continue
            neighbor = Int(csr.incoming_neighbors[incoming])
            isfinite(distances[neighbor]) || continue
            value = distances[neighbor] + csr.incoming_costs[incoming]
            if value < best_value ||
                    (value == best_value && best_neighbor != 0 &&
                     neighbor < best_neighbor)
                best_value = value
                best_neighbor = neighbor
            end
        end
        isfinite(best_value) || error(
            "finite route node $(node) has no finite seed or enabled " *
            "incoming predecessor")
        predecessors[node] = Int32(best_neighbor)
    end
    return predecessors
end

"""
Verify a complete primal/dual certificate for nonnegative shortest paths.

Bellman inequalities prove that each reported label is no greater than any
source-to-node path cost. Strictly descending predecessor chains realize the
same labels as actual enabled paths, proving the reverse inequality. Together
they certify global optimality without rerunning Dijkstra on the CPU.
"""
function _audit_multisource_shortest_path_certificate(
        csr::_DomainGraphCSR,
        sources,
        distances::Vector{Float64},
        predecessors::Vector{Int32};
        source_costs=nothing,
        edge_enabled=nothing,
        relative_tolerance::Float64=1.0e-10,
        absolute_tolerance::Float64=1.0e-12)
    node_count = length(csr.offsets) - 1
    normalized_sources, normalized_source_costs =
        _normalize_shortest_path_sources(
            node_count, sources, source_costs)
    length(distances) == node_count || error(
        "certificate distance count does not match the graph")
    length(predecessors) == node_count || error(
        "certificate predecessor count does not match the graph")
    _validate_shortest_path_edge_mask(csr, edge_enabled)
    isfinite(relative_tolerance) && relative_tolerance >= 0.0 || error(
        "certificate relative tolerance must be finite and nonnegative")
    isfinite(absolute_tolerance) && absolute_tolerance >= 0.0 || error(
        "certificate absolute tolerance must be finite and nonnegative")
    seed_cost = fill(Inf, node_count)
    seed_cost[normalized_sources] .= normalized_source_costs
    invalid_sources = Int[]
    invalid_predecessors = Int[]
    bellman_violations = 0
    maximum_bellman_violation = 0.0
    maximum_predecessor_residual = 0.0
    for (source, connector_cost) in
            zip(normalized_sources, normalized_source_costs)
        distance = distances[source]
        tolerance = absolute_tolerance + relative_tolerance *
            max(abs(distance), connector_cost, 1.0)
        isfinite(distance) && distance >= 0.0 &&
            distance <= connector_cost + tolerance ||
            push!(invalid_sources, source)
    end
    for node in 1:node_count
        distance = distances[node]
        (isfinite(distance) && distance >= 0.0) || distance == Inf ||
            push!(invalid_predecessors, node)
        if isfinite(distance)
            predecessor = Int(predecessors[node])
            if predecessor == 0
                connector_cost = seed_cost[node]
                tolerance = absolute_tolerance + relative_tolerance *
                    max(abs(distance), connector_cost, 1.0)
                isfinite(connector_cost) &&
                    abs(distance - connector_cost) <= tolerance ||
                    push!(invalid_predecessors, node)
                continue
            end
            if !(1 <= predecessor <= node_count)
                push!(invalid_predecessors, node)
                continue
            end
            matching_cost = Inf
            incoming_range = Int(csr.incoming_offsets[node]):(Int(
                csr.incoming_offsets[node + 1]) - 1)
            for incoming in incoming_range
                forward_edge = Int(csr.incoming_edges[incoming])
                edge_enabled !== nothing &&
                    edge_enabled[forward_edge] == 0 && continue
                Int(csr.incoming_neighbors[incoming]) == predecessor ||
                    continue
                matching_cost = min(
                    matching_cost, csr.incoming_costs[incoming])
            end
            if !isfinite(matching_cost) ||
                    !isfinite(distances[predecessor]) ||
                    !(distances[predecessor] < distance)
                push!(invalid_predecessors, node)
                continue
            end
            residual = abs(
                distances[predecessor] + matching_cost - distance)
            maximum_predecessor_residual = max(
                maximum_predecessor_residual, residual)
            tolerance = absolute_tolerance + relative_tolerance *
                max(abs(distance), abs(distances[predecessor]), matching_cost)
            residual <= tolerance || push!(invalid_predecessors, node)
        elseif predecessors[node] != 0
            push!(invalid_predecessors, node)
        end
    end
    for node in 1:node_count
        source_distance = distances[node]
        isfinite(source_distance) || continue
        for edge in Int(csr.offsets[node]):(Int(csr.offsets[node + 1]) - 1)
            edge_enabled !== nothing && edge_enabled[edge] == 0 && continue
            neighbor = Int(csr.neighbors[edge])
            bound = source_distance + csr.costs[edge]
            if !isfinite(distances[neighbor])
                bellman_violations += 1
                maximum_bellman_violation = Inf
                continue
            end
            violation = distances[neighbor] - bound
            tolerance = absolute_tolerance + relative_tolerance *
                max(abs(distances[neighbor]), abs(bound), csr.costs[edge])
            if !(violation <= tolerance)
                bellman_violations += 1
                maximum_bellman_violation = max(
                    maximum_bellman_violation, violation)
            end
        end
    end
    unique!(invalid_sources)
    unique!(invalid_predecessors)
    return (
        valid=isempty(invalid_sources) &&
            isempty(invalid_predecessors) && bellman_violations == 0,
        source_count=length(normalized_sources),
        reachable_nodes=count(isfinite, distances),
        unreachable_nodes=count(isinf, distances),
        invalid_sources=invalid_sources,
        invalid_predecessors=invalid_predecessors,
        bellman_violations=bellman_violations,
        maximum_bellman_violation=maximum_bellman_violation,
        maximum_predecessor_residual=maximum_predecessor_residual,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
    )
end

function _gpu_certified_multisource_shortest_paths(
        csr::_DomainGraphCSR, sources;
        source_costs=nothing,
        edge_enabled=nothing,
        workspace::Union{Nothing, _CertifiedGPURouteFieldWorkspace}=nothing)
    gpu_available() || error(
        "GPU route fields require a loaded functional GPU backend")
    node_count = length(csr.offsets) - 1
    normalized_sources, normalized_source_costs =
        _normalize_shortest_path_sources(
            node_count, sources, source_costs)
    _validate_shortest_path_edge_mask(csr, edge_enabled)
    device_result = if workspace === nothing
        _gpu_multisource_shortest_distances(
            csr.offsets, csr.neighbors, csr.costs,
            Int32.(normalized_sources);
            source_costs=normalized_source_costs,
            edge_enabled=edge_enabled)
    else
        _assert_route_workspace_graph(workspace, csr)
        _gpu_multisource_shortest_distances!(
            workspace.state, Int32.(normalized_sources);
            source_costs=normalized_source_costs,
            edge_enabled=edge_enabled)
    end
    distances = Vector{Float64}(device_result.distances)
    predecessors = _deterministic_shortest_path_predecessors(
        csr, normalized_sources, distances;
        source_costs=normalized_source_costs,
        edge_enabled=edge_enabled)
    audit = _audit_multisource_shortest_path_certificate(
        csr, normalized_sources, distances, predecessors;
        source_costs=normalized_source_costs,
        edge_enabled=edge_enabled)
    audit.valid || error(
        "GPU multi-source route field failed its exact CPU certificate: " *
        "$(audit)")
    return (
        distances=distances,
        predecessors=predecessors,
        sources=normalized_sources,
        source_costs=normalized_source_costs,
        audit=audit,
        backend=:gpu_relaxation_cpu_bellman_path_certificate,
        device_iterations=device_result.iterations,
        device_relaxations=device_result.relaxations,
    )
end

function _gpu_certified_multisource_shortest_paths(
        graph::DomainGraph, sources;
        source_costs=nothing,
        edge_enabled=nothing,
        workspace::Union{Nothing, _CertifiedGPURouteFieldWorkspace}=nothing)
    if workspace !== nothing
        workspace.graph === graph || error(
            "GPU route-field workspace belongs to a different DomainGraph")
        # The workspace owns the canonical CSR. Avoid rebuilding an equal but
        # identity-distinct host graph on every repeated solve.
        return _gpu_certified_multisource_shortest_paths(
            workspace.csr, sources;
            source_costs=source_costs,
            edge_enabled=edge_enabled,
            workspace=workspace)
    end
    return _gpu_certified_multisource_shortest_paths(
        _domain_graph_csr(graph), sources;
        source_costs=source_costs,
        edge_enabled=edge_enabled)
end

"""Build the directed CSR mask induced by undirected forbidden route edges."""
function _route_field_edge_mask(
        csr::_DomainGraphCSR,
        forbidden_edges::AbstractSet{UInt64})
    isempty(forbidden_edges) && return nothing
    edge_enabled = ones(UInt8, length(csr.neighbors))
    for node in 1:(length(csr.offsets) - 1)
        for edge in Int(csr.offsets[node]):(Int(csr.offsets[node + 1]) - 1)
            key = _route_undirected_edge_key(
                node, Int(csr.neighbors[edge]))
            key in forbidden_edges && (edge_enabled[edge] = UInt8(0))
        end
    end
    return edge_enabled
end

function _route_field_predecessor_path(
        predecessors::Vector{Int32}, goal::Int)
    1 <= goal <= length(predecessors) || error(
        "route-field goal is outside the predecessor array")
    reverse_path = Int[]
    node = goal
    for _ in 1:length(predecessors)
        push!(reverse_path, node)
        predecessor = Int(predecessors[node])
        predecessor == 0 && return reverse!(reverse_path)
        node = predecessor
    end
    error("certified route-field predecessor chain contains a cycle")
end

"""
Solve the exact connector-to-connector route problem on CUDA.

Source and goal connector lengths are part of the objective. The returned path
is accepted only after the complete CPU Bellman/path certificate proves the
device distance field; exact geometric collision and construction checks still
belong to the caller.
"""
function _gpu_certified_shortest_path_candidates(
        csr::_DomainGraphCSR,
        sources,
        source_costs,
        goals,
        goal_costs;
        forbidden_edges::AbstractSet{UInt64}=Set{UInt64}(),
        workspace::Union{Nothing, _CertifiedGPURouteFieldWorkspace}=nothing)
    raw_goals = collect(Int, goals)
    raw_goal_costs = collect(Float64, goal_costs)
    length(raw_goals) == length(raw_goal_costs) || error(
        "route-field goal connector count does not match goal cost count")
    isempty(raw_goals) && return (
        path=Int[], total_cost=Inf, selected_goal=0, route_field=nothing)
    node_count = length(csr.offsets) - 1
    all(goal -> 1 <= goal <= node_count, raw_goals) || error(
        "route-field goal is outside the graph")
    all(cost -> isfinite(cost) && cost >= 0.0, raw_goal_costs) || error(
        "route-field goal connector costs must be finite and nonnegative")
    goal_cost_by_node = Dict{Int, Float64}()
    for (goal, cost) in zip(raw_goals, raw_goal_costs)
        goal_cost_by_node[goal] = min(
            get(goal_cost_by_node, goal, Inf), cost)
    end

    edge_enabled = _route_field_edge_mask(csr, forbidden_edges)
    route_field = _gpu_certified_multisource_shortest_paths(
        csr, sources;
        source_costs=source_costs,
        edge_enabled=edge_enabled,
        workspace=workspace)
    selected_goal = 0
    selected_total = Inf
    for goal in sort!(collect(keys(goal_cost_by_node)))
        distance = route_field.distances[goal]
        isfinite(distance) || continue
        total = distance + goal_cost_by_node[goal]
        if total < selected_total ||
                (total == selected_total && goal < selected_goal)
            selected_goal = goal
            selected_total = total
        end
    end
    selected_goal == 0 && return (
        path=Int[], total_cost=Inf, selected_goal=0,
        route_field=route_field)
    path = _route_field_predecessor_path(
        route_field.predecessors, selected_goal)
    first(path) in route_field.sources || error(
        "certified connector route did not terminate at a declared source")
    return (
        path=path,
        total_cost=selected_total,
        selected_goal=selected_goal,
        route_field=route_field,
    )
end

function _gpu_certified_shortest_path_candidates(
        graph::DomainGraph,
        sources,
        source_costs,
        goals,
        goal_costs;
        forbidden_edges::AbstractSet{UInt64}=Set{UInt64}(),
        workspace::Union{Nothing, _CertifiedGPURouteFieldWorkspace}=nothing)
    csr = workspace === nothing ? _domain_graph_csr(graph) : workspace.csr
    return _gpu_certified_shortest_path_candidates(
        csr,
        sources, source_costs, goals, goal_costs;
        forbidden_edges=forbidden_edges,
        workspace=workspace)
end
