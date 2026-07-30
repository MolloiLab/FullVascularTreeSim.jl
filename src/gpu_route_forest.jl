"""
Certified shared route forests for prospective vascular construction.

The forest is assembled only from a CPU-certified shortest-path field. Paths
from multiple outlet portals may share graph edges; downstream equal-flow bed
loads are accumulated before Murray diameters and normalized minimum work are
evaluated. This is the graph-theoretic base for replacing mutually colliding
independent root routes with one load-bearing arborescence.
"""

struct _CertifiedRouteForestEdge
    parent::Int32
    child::Int32
    terminal_count::Int
    diameter_cm::Float64
    length_cm::Float64
    normalized_work_cm::Float64
    route_cost::Float64
end

function _route_graph_points_matrix(graph::DomainGraph)
    points_cm = Matrix{Float64}(undef, length(graph.points), 3)
    for node in eachindex(graph.points)
        point = graph.points[node]
        @inbounds begin
            points_cm[node, 1] = point[1]
            points_cm[node, 2] = point[2]
            points_cm[node, 3] = point[3]
        end
    end
    return points_cm
end

"""
Build a compact deterministic nearest-portal seed partition for a large outlet
set.

The exact expanding-cell CUDA search handles the O(number of outlets) nearest
graph-node work and sends only numerically ambiguous queries to the CPU. A
GPU integer sort then groups terminal identifiers into compact portal ranges.
The returned nearest portals are *seeds*, not accepted connectors: callers must
still construct every bounded domain/capsule-valid connector group with
`_planned_terminal_graph_goals` (and its conforming refinement) before route
selection. This separation lets millions of outlets be streamed by portal
without granting a nearest-node approximation scientific authority.
"""
function _gpu_seeded_route_portal_partition(
        terminal_points_cm::Matrix{Float64},
        graph::DomainGraph;
        use_gpu::Bool=false,
        gpu_device_count::Int=1)
    size(terminal_points_cm, 2) == 3 || error(
        "route-portal terminal points must have three columns")
    all(isfinite, terminal_points_cm) || error(
        "route-portal terminal points must be finite")
    isempty(graph.points) && error(
        "route-portal partition requires a nonempty graph")
    gpu_device_count == 1 || error(
        "route-portal partition currently requires exactly one visible GPU")
    _require_gpu_backend(use_gpu)
    query_count = size(terminal_points_cm, 1)
    query_count >= 1 || error(
        "route-portal partition requires at least one terminal")
    query_count + 1 <= typemax(Int32) || error(
        "route-portal compact ranges exceed Int32 capacity")
    graph_points_cm = _route_graph_points_matrix(graph)

    gpu_state = use_gpu ? _gpu_init_distance_state(terminal_points_cm) : nothing
    partition = try
        _nearest_site_partition_for_growth(
            terminal_points_cm, graph_points_cm;
            use_gpu=use_gpu, gpu_state=gpu_state)
    finally
        gpu_state === nothing || _gpu_free!(gpu_state)
    end
    use_gpu && partition.backend !== :gpu_guarded && error(
        "required GPU nearest-portal partition fell back to the CPU")

    terminal_bits = max(1,
        64 - leading_zeros(UInt64(query_count)))
    graph_bits = max(1,
        64 - leading_zeros(UInt64(length(graph.points))))
    terminal_bits + graph_bits <= 64 || error(
        "route-portal owner/site key exceeds UInt64 capacity")
    terminal_mask = (UInt64(1) << terminal_bits) - UInt64(1)
    keys = Vector{UInt64}(undef, query_count)
    Threads.@threads for terminal in 1:query_count
        owner = Int(partition.owners[terminal])
        1 <= owner <= length(graph.points) || error(
            "route-portal partition returned an invalid graph node")
        keys[terminal] = (UInt64(owner) << terminal_bits) |
            UInt64(terminal)
    end
    sorted_result = if use_gpu && query_count >= 4_096
        _gpu_sort_unique_spatial_keys(keys, gpu_device_count)
    else
        (keys=sort!(keys), backend=:cpu_uint64_sort)
    end
    sorted_keys = sorted_result.keys
    length(sorted_keys) == query_count || error(
        "route-portal key sort returned the wrong number of terminals")
    terminal_permutation = Vector{Int32}(undef, query_count)
    sorted_owners = Vector{Int32}(undef, query_count)
    seen = falses(query_count)
    for position in eachindex(sorted_keys)
        key = sorted_keys[position]
        terminal = Int(key & terminal_mask)
        owner = Int(key >> terminal_bits)
        1 <= terminal <= query_count || error(
            "route-portal key decoded an invalid terminal")
        1 <= owner <= length(graph.points) || error(
            "route-portal key decoded an invalid graph node")
        seen[terminal] && error(
            "route-portal key sort duplicated terminal $(terminal)")
        Int(partition.owners[terminal]) == owner || error(
            "route-portal key sort changed nearest ownership")
        seen[terminal] = true
        terminal_permutation[position] = Int32(terminal)
        sorted_owners[position] = Int32(owner)
    end
    all(seen) || error("route-portal key sort omitted a terminal")
    issorted(sorted_owners) || error(
        "route-portal key sort did not group graph owners")

    portal_nodes = findall(>(0), partition.counts)
    portal_loads = partition.counts[portal_nodes]
    group_offsets = Vector{Int32}(undef, length(portal_nodes) + 1)
    cursor = 1
    for (group, node) in enumerate(portal_nodes)
        group_offsets[group] = Int32(cursor)
        terminal_count = portal_loads[group]
        last_position = cursor + terminal_count - 1
        all(position -> Int(sorted_owners[position]) == node,
            cursor:last_position) || error(
            "route-portal compact range does not match its owner")
        cursor = last_position + 1
    end
    group_offsets[end] = Int32(cursor)
    cursor == query_count + 1 || error(
        "route-portal compact ranges do not cover every terminal")
    sum(portal_loads; init=0) == query_count || error(
        "route-portal loads do not conserve terminal demand")

    p95_connector_cm = sqrt(quantile(partition.distances2, 0.95))
    maximum_connector_cm = sqrt(maximum(partition.distances2))
    return (
        portal_nodes=portal_nodes,
        portal_loads=portal_loads,
        group_offsets=group_offsets,
        terminal_permutation=terminal_permutation,
        owner_by_terminal=partition.owners,
        connector_distances2_cm=partition.distances2,
        audit=(
            valid=true,
            scope=:nearest_portal_seed_not_connector_acceptance,
            terminal_count=query_count,
            graph_node_count=length(graph.points),
            active_portals=length(portal_nodes),
            maximum_portal_load=maximum(portal_loads),
            p95_nearest_connector_cm=p95_connector_cm,
            maximum_nearest_connector_cm=maximum_connector_cm,
            ambiguous_cpu_rechecks=partition.ambiguous_queries,
            nearest_backend=partition.backend,
            grouping_backend=Symbol(sorted_result.backend),
            nearest_seconds=partition.seconds,
        ),
    )
end

"""
Choose one exact terminal connector per prescribed outlet from a certified
route field.

`goal_offsets` is one-based CSR over `goal_nodes`/`goal_costs_cm`. The selected
connector minimizes certified graph distance plus its exact Euclidean connector
cost. The complete host scan is also the optimality certificate for the portal
choice; a future CUDA selector may propose indices but cannot replace it.
"""
function _select_certified_route_forest_portals(
        route_field,
        goal_offsets,
        goal_nodes,
        goal_costs_cm)
    hasproperty(route_field, :audit) && route_field.audit.valid || error(
        "route-forest portal selection requires a certified route field")
    offsets = collect(Int, goal_offsets)
    nodes = collect(Int, goal_nodes)
    costs = collect(Float64, goal_costs_cm)
    length(nodes) == length(costs) || error(
        "route-forest goal nodes and connector costs have unequal length")
    length(offsets) >= 2 || error(
        "route-forest portal CSR requires at least one terminal group")
    offsets[1] == 1 && offsets[end] == length(nodes) + 1 || error(
        "route-forest portal CSR offsets are invalid")
    all(position -> offsets[position] <= offsets[position + 1],
        1:(length(offsets) - 1)) || error(
        "route-forest portal CSR offsets are not monotone")
    all(node -> 1 <= node <= length(route_field.distances), nodes) || error(
        "route-forest terminal portal lies outside the route field")
    all(cost -> isfinite(cost) && cost >= 0.0, costs) || error(
        "route-forest connector costs must be finite and nonnegative")

    terminal_count = length(offsets) - 1
    selected_nodes = Vector{Int}(undef, terminal_count)
    selected_positions = Vector{Int}(undef, terminal_count)
    selected_connector_costs_cm = Vector{Float64}(undef, terminal_count)
    selected_total_costs_cm = Vector{Float64}(undef, terminal_count)
    unreachable = Int[]
    for terminal in 1:terminal_count
        first_goal = offsets[terminal]
        last_goal = offsets[terminal + 1] - 1
        first_goal <= last_goal || error(
            "route-forest terminal $(terminal) has no admissible connector")
        best_position = 0
        best_node = 0
        best_total = Inf
        for position in first_goal:last_goal
            node = nodes[position]
            distance_cm = route_field.distances[node]
            isfinite(distance_cm) || continue
            total_cm = distance_cm + costs[position]
            if total_cm < best_total ||
                    (total_cm == best_total &&
                     (best_node == 0 || node < best_node ||
                      (node == best_node && position < best_position)))
                best_position = position
                best_node = node
                best_total = total_cm
            end
        end
        if best_position == 0
            push!(unreachable, terminal)
            selected_nodes[terminal] = 0
            selected_positions[terminal] = 0
            selected_connector_costs_cm[terminal] = Inf
            selected_total_costs_cm[terminal] = Inf
            continue
        end
        selected_nodes[terminal] = best_node
        selected_positions[terminal] = best_position
        selected_connector_costs_cm[terminal] = costs[best_position]
        selected_total_costs_cm[terminal] = best_total
    end
    isempty(unreachable) || error(
        "route forest has unreachable terminal connector groups: " *
        join(first(unreachable, min(length(unreachable), 16)), ", "))
    return (
        nodes=selected_nodes,
        candidate_positions=selected_positions,
        connector_costs_cm=selected_connector_costs_cm,
        total_costs_cm=selected_total_costs_cm,
        candidate_count=length(nodes),
        terminal_count=terminal_count,
        audit=(
            valid=true,
            unreachable_terminals=unreachable,
            connector_candidate_count=length(nodes),
            terminal_count=terminal_count,
            total_route_and_connector_cost_cm=sum(
                selected_total_costs_cm; init=0.0),
        ),
    )
end

function _route_forest_forward_edge_cost(
        csr::_DomainGraphCSR, parent::Int, child::Int)
    best = Inf
    for incoming in Int(csr.incoming_offsets[child]):(Int(
            csr.incoming_offsets[child + 1]) - 1)
        Int(csr.incoming_neighbors[incoming]) == parent || continue
        best = min(best, csr.incoming_costs[incoming])
    end
    isfinite(best) || error(
        "route-forest predecessor is not a directed graph edge")
    return best
end

"""
Assemble and audit a shared, load-bearing forest from a certified route field.

`terminal_loads` are integer equal-flow units at graph portals. A portal may
also lie on another portal's path; its local demand is then a side outlet and
flow conservation remains `parent load = local demand + child loads`.
"""
function _assemble_certified_route_forest(
        graph::DomainGraph,
        route_field,
        terminal_nodes,
        terminal_loads;
        terminal_diameter_cm::Float64,
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf,
        route_csr::Union{Nothing, _DomainGraphCSR}=nothing)
    hasproperty(route_field, :audit) && route_field.audit.valid || error(
        "route forest requires a valid shortest-path certificate")
    node_count = length(graph.points)
    length(route_field.distances) == node_count || error(
        "route-field distance count does not match the graph")
    length(route_field.predecessors) == node_count || error(
        "route-field predecessor count does not match the graph")
    raw_terminals = collect(Int, terminal_nodes)
    raw_loads = collect(Int, terminal_loads)
    length(raw_terminals) == length(raw_loads) || error(
        "route-forest terminal loads do not match terminal nodes")
    isempty(raw_terminals) && error(
        "route forest requires at least one terminal portal")
    all(node -> 1 <= node <= node_count, raw_terminals) || error(
        "route-forest terminal portal is outside the graph")
    all(>(0), raw_loads) || error(
        "route-forest terminal loads must be positive integers")

    local_load = zeros(Int, node_count)
    terminal_multiplicity = zeros(Int, node_count)
    for (node, load) in zip(raw_terminals, raw_loads)
        local_load[node] <= typemax(Int) - load || error(
            "route-forest local terminal load overflow")
        local_load[node] += load
        terminal_multiplicity[node] += 1
    end
    active = falses(node_count)
    terminal_source = Dict{Int, Int}()
    source_set = Set{Int}(route_field.sources)
    for terminal in sort!(unique!(copy(raw_terminals)))
        isfinite(route_field.distances[terminal]) || error(
            "route-forest terminal $(terminal) is unreachable")
        node = terminal
        for _ in 1:node_count
            active[node] = true
            predecessor = Int(route_field.predecessors[node])
            if predecessor == 0
                node in source_set || error(
                    "route-forest path terminated outside its source set")
                terminal_source[terminal] = node
                break
            end
            route_field.distances[predecessor] <
                route_field.distances[node] || error(
                "route-forest predecessor labels do not strictly decrease")
            node = predecessor
        end
        haskey(terminal_source, terminal) || error(
            "route-forest predecessor chain exceeded the graph size")
    end

    downstream_load = copy(local_load)
    descending_nodes = sort!(findall(active); by=node ->
        (-route_field.distances[node], -node))
    for node in descending_nodes
        predecessor = Int(route_field.predecessors[node])
        predecessor == 0 && continue
        downstream_load[predecessor] <=
            typemax(Int) - downstream_load[node] || error(
            "route-forest downstream load overflow")
        downstream_load[predecessor] += downstream_load[node]
    end

    csr = route_csr === nothing ? _domain_graph_csr(graph) : route_csr
    length(csr.offsets) == node_count + 1 || error(
        "route-forest CSR node count does not match the graph")
    edges = _CertifiedRouteForestEdge[]
    child_load_sum = zeros(Int, node_count)
    child_count = zeros(Int, node_count)
    for child in sort!(findall(active))
        parent = Int(route_field.predecessors[child])
        parent == 0 && continue
        load = downstream_load[child]
        load > 0 || error("active route-forest edge carries zero load")
        diameter_cm = murray_diameter_from_terminals(
            load, terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
        length_cm = norm(graph.points[child] - graph.points[parent])
        length_cm > DEGENERATE_SEGMENT_LENGTH_CM || error(
            "route forest contains a degenerate graph edge")
        density = _normalized_minimum_work_density(
            load, diameter_cm, terminal_diameter_cm)
        push!(edges, _CertifiedRouteForestEdge(
            Int32(parent), Int32(child), load, diameter_cm, length_cm,
            length_cm * density,
            _route_forest_forward_edge_cost(csr, parent, child)))
        child_load_sum[parent] += load
        child_count[parent] += 1
    end

    invalid_conservation_nodes = Int[]
    for node in findall(active)
        downstream_load[node] ==
            local_load[node] + child_load_sum[node] ||
            push!(invalid_conservation_nodes, node)
    end
    source_loads = Dict{Int, Int}()
    invalid_roots = Int[]
    for node in findall(active)
        Int(route_field.predecessors[node]) == 0 || continue
        if node in source_set
            source_loads[node] = downstream_load[node]
        else
            push!(invalid_roots, node)
        end
    end
    total_terminal_load = sum(raw_loads)
    total_source_load = sum(values(source_loads); init=0)
    total_source_load == total_terminal_load || error(
        "route-forest source load does not equal terminal load")
    outlet_degree = child_count .+ terminal_multiplicity
    audit = (
        valid=isempty(invalid_conservation_nodes) && isempty(invalid_roots),
        terminal_portals=length(unique(raw_terminals)),
        total_terminal_load=total_terminal_load,
        active_nodes=count(active),
        edges=length(edges),
        active_sources=length(source_loads),
        maximum_graph_child_count=maximum(child_count; init=0),
        nonbinary_graph_branch_nodes=count(>(2), child_count),
        maximum_outlet_degree=maximum(outlet_degree; init=0),
        nonbinary_outlet_nodes=count(>(2), outlet_degree),
        # Compatibility aliases retained while the prototype consumers move
        # to the explicit graph/outlet distinction.
        maximum_branch_degree=maximum(child_count; init=0),
        nonbinary_branch_nodes=count(>(2), child_count),
        invalid_conservation_nodes=invalid_conservation_nodes,
        invalid_roots=invalid_roots,
        normalized_minimum_work_cm=sum(
            edge.normalized_work_cm for edge in edges; init=0.0),
    )
    audit.valid || error("route-forest conservation audit failed: $(audit)")
    return (
        edges=edges,
        downstream_load=downstream_load,
        local_load=local_load,
        terminal_multiplicity=terminal_multiplicity,
        active_nodes=active,
        source_loads=source_loads,
        terminal_source=terminal_source,
        audit=audit,
        shortest_path_audit=route_field.audit,
    )
end

function _gpu_certified_route_forest(
        graph::DomainGraph,
        sources,
        source_costs,
        terminal_nodes,
        terminal_loads;
        terminal_diameter_cm::Float64,
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf,
        edge_enabled=nothing,
        workspace::Union{Nothing, _CertifiedGPURouteFieldWorkspace}=nothing)
    route_field = _gpu_certified_multisource_shortest_paths(
        graph, sources;
        source_costs=source_costs,
        edge_enabled=edge_enabled,
        workspace=workspace)
    return _assemble_certified_route_forest(
        graph, route_field, terminal_nodes, terminal_loads;
        terminal_diameter_cm=terminal_diameter_cm,
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm,
        route_csr=workspace === nothing ? nothing : workspace.csr)
end

"""
Construct a certified forest when every terminal has multiple prevalidated
connector portals. Connector generation remains an exact geometry task owned
by the caller; this method jointly optimizes the discrete graph path and the
connector cost without snapping to a merely nearest graph node.
"""
function _gpu_certified_route_forest(
        graph::DomainGraph,
        sources,
        source_costs,
        terminal_goal_offsets,
        terminal_goal_nodes,
        terminal_goal_costs_cm,
        terminal_loads;
        terminal_diameter_cm::Float64,
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf,
        edge_enabled=nothing,
        workspace::Union{Nothing, _CertifiedGPURouteFieldWorkspace}=nothing)
    route_field = _gpu_certified_multisource_shortest_paths(
        graph, sources;
        source_costs=source_costs,
        edge_enabled=edge_enabled,
        workspace=workspace)
    selection = _select_certified_route_forest_portals(
        route_field, terminal_goal_offsets,
        terminal_goal_nodes, terminal_goal_costs_cm)
    length(terminal_loads) == selection.terminal_count || error(
        "route-forest terminal load count does not match portal groups")
    forest = _assemble_certified_route_forest(
        graph, route_field, selection.nodes, terminal_loads;
        terminal_diameter_cm=terminal_diameter_cm,
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm,
        route_csr=workspace === nothing ? nothing : workspace.csr)
    return (; forest..., portal_selection=selection)
end

"""
Audit every final-Murray forest edge against the accepted local tree and any
immutable artery/vein obstacles.

CUDA evaluates all variable-radius capsules in one reused-buffer batch.
Device negatives are conservative clearance certificates; every positive (or
any backend unavailability) is rechecked by the authoritative Float64 CPU
predicate. The function is read-only and returns the exact blocked graph edges
for a subsequent prospective replan.
"""
function _audit_certified_route_forest_obstacle_clearance(
        graph::DomainGraph,
        forest,
        tree::GrowthTree,
        segment_index::SegmentSpatialIndex,
        collision_state::GrowthCollisionState;
        external_collision_obstacles=(),
        routing_cache::GrowthRoutingCache=GrowthRoutingCache())
    forest.audit.valid || error(
        "obstacle clearance requires a valid route forest")
    edge_starts = SVector{3, Float64}[
        graph.points[Int(edge.parent)] for edge in forest.edges]
    edge_stops = SVector{3, Float64}[
        graph.points[Int(edge.child)] for edge in forest.edges]
    candidate_radii_cm = Float64[
        0.5 * edge.diameter_cm for edge in forest.edges]
    local_maybe = _growth_gpu_route_edge_screen!(
        routing_cache, collision_state, segment_index,
        edge_starts, edge_stops, candidate_radii_cm,
        collision_state.maximum_obstacle_radius_cm)
    external_maybe = _growth_gpu_external_route_edge_screen!(
        routing_cache, edge_starts, edge_stops,
        candidate_radii_cm, external_collision_obstacles)
    gpu_maybe = _combine_growth_gpu_route_screens(
        local_maybe, external_maybe)

    clear = trues(length(forest.edges))
    cpu_exact_positions = Int[]
    gpu_certified_positions = Int[]
    blocked_positions = Int[]
    blocked_edges = Set{UInt64}()
    for position in eachindex(forest.edges)
        if gpu_maybe !== nothing && !gpu_maybe[position]
            push!(gpu_certified_positions, position)
            routing_cache.gpu_certified_edges += 1
            continue
        end
        push!(cpu_exact_positions, position)
        edge_clear = _growth_route_edge_is_clear_cpu!(
            routing_cache, tree, segment_index,
            edge_starts[position], edge_stops[position],
            candidate_radii_cm[position],
            collision_state.obstacle_radii_cm,
            collision_state.maximum_obstacle_radius_cm,
            external_collision_obstacles)
        clear[position] = edge_clear
        edge_clear && continue
        push!(blocked_positions, position)
        edge = forest.edges[position]
        push!(blocked_edges, _route_undirected_edge_key(
            Int(edge.parent), Int(edge.child)))
        gpu_maybe === nothing ||
            (routing_cache.gpu_confirmed_edges += 1)
    end
    return (
        clear=clear,
        blocked_positions=blocked_positions,
        blocked_edges=blocked_edges,
        audit=(
            valid=isempty(blocked_positions),
            edge_count=length(forest.edges),
            gpu_certified_clear_edges=length(gpu_certified_positions),
            cpu_exact_edges=length(cpu_exact_positions),
            exact_blocked_edges=length(blocked_positions),
            maximum_candidate_radius_cm=maximum(
                candidate_radii_cm; init=0.0),
            gpu_backend_used=gpu_maybe !== nothing,
        ),
    )
end

"""
Audit nonincident final-radius forest capsules against one another.

An inflated-AABB sweep is a complete broad phase. CUDA screens only the sparse
candidate pair list; every positive is evaluated again by the exact Float64
segment-distance predicate. Edges sharing a graph endpoint are intentionally
excluded because their connected lumen intersection is topological, not a
collision. This audit does not authorize a commit at a nonbinary node.
"""
function _route_forest_topology(graph::DomainGraph, forest)
    node_count = length(graph.points)
    length(forest.active_nodes) == node_count || error(
        "route-forest active-node mask does not match the graph")
    parent = zeros(Int32, node_count)
    parent_length_cm = zeros(Float64, node_count)
    for edge in forest.edges
        child = Int(edge.child)
        edge_parent = Int(edge.parent)
        forest.active_nodes[child] && forest.active_nodes[edge_parent] || error(
            "route-forest edge contains an inactive endpoint")
        parent[child] == 0 || error(
            "route forest contains more than one parent for a graph node")
        parent[child] = Int32(edge_parent)
        parent_length_cm[child] = edge.length_cm
    end

    root = zeros(Int32, node_count)
    depth_cm = zeros(Float64, node_count)
    level = zeros(Int32, node_count)
    active_count = count(forest.active_nodes)
    for node in findall(forest.active_nodes)
        root[node] != 0 && continue
        chain = Int[]
        current = node
        while root[current] == 0 && parent[current] != 0
            push!(chain, current)
            length(chain) <= active_count || error(
                "route-forest topology contains a predecessor cycle")
            current = Int(parent[current])
            forest.active_nodes[current] || error(
                "route-forest predecessor leaves the active forest")
        end
        if root[current] == 0
            parent[current] == 0 || error(
                "route-forest root discovery stopped at a nonroot node")
            root[current] = Int32(current)
            depth_cm[current] = 0.0
            level[current] = 0
        end
        for child in Iterators.reverse(chain)
            edge_parent = Int(parent[child])
            root[child] = root[edge_parent]
            depth_cm[child] = depth_cm[edge_parent] +
                parent_length_cm[child]
            level[child] = Base.checked_add(level[edge_parent], Int32(1))
        end
    end

    ancestors = Vector{Vector{Int32}}([copy(parent)])
    maximum_level = maximum(level; init=Int32(0))
    while (Int64(1) << length(ancestors)) <= maximum_level
        previous = ancestors[end]
        current = zeros(Int32, node_count)
        for node in findall(forest.active_nodes)
            middle = Int(previous[node])
            current[node] = middle == 0 ? Int32(0) : previous[middle]
        end
        push!(ancestors, current)
    end
    return (
        parent=parent,
        parent_length_cm=parent_length_cm,
        root=root,
        depth_cm=depth_cm,
        level=level,
        ancestors=ancestors,
    )
end

@inline function _route_forest_lca(topology, first::Int, second::Int)
    topology.root[first] == topology.root[second] || return 0
    topology.root[first] != 0 || return 0
    if topology.level[first] < topology.level[second]
        first, second = second, first
    end
    difference = Int(topology.level[first] - topology.level[second])
    bit = 1
    while difference > 0
        isodd(difference) &&
            (first = Int(topology.ancestors[bit][first]))
        difference >>= 1
        bit += 1
    end
    first == second && return first
    for ancestor_level in Iterators.reverse(eachindex(topology.ancestors))
        first_ancestor = Int(topology.ancestors[ancestor_level][first])
        second_ancestor = Int(topology.ancestors[ancestor_level][second])
        first_ancestor == second_ancestor && continue
        first = first_ancestor
        second = second_ancestor
    end
    return Int(topology.parent[first])
end

@inline function _route_forest_topological_distance_cm(
        topology, first::Int, second::Int)
    ancestor = _route_forest_lca(topology, first, second)
    ancestor == 0 && return Inf
    return topology.depth_cm[first] + topology.depth_cm[second] -
        2.0 * topology.depth_cm[ancestor]
end

"""
Return whether a raw capsule contact is confined to the connected lumen
neighborhood of one route-forest component.

Graph edges are a polyline discretization, not independent vessels. For the
deeper edge, the same arclength argument used by the authoritative committed
`GrowthTree` audit permits only the portion satisfying
`candidate_depth + tree_gap <= radius_sum`. The remaining distal edge is
checked by the ordinary Euclidean capsule predicate. This prevents graph-step
subdivision and tight but connected bends from being mislabeled as branch
collisions while retaining every nonlocal crossing as a conflict.
"""
function _route_forest_overlap_is_local(
        graph::DomainGraph,
        forest,
        topology,
        first_position::Int,
        second_position::Int,
        clearance_cm::Float64;
        relative_tolerance::Float64=1.0e-9)
    first_edge = forest.edges[first_position]
    second_edge = forest.edges[second_position]
    first_start_depth = topology.depth_cm[Int(first_edge.parent)]
    second_start_depth = topology.depth_cm[Int(second_edge.parent)]
    candidate_position, obstacle_position =
        if first_start_depth > second_start_depth
            (first_position, second_position)
        elseif second_start_depth > first_start_depth
            (second_position, first_position)
        elseif first_position > second_position
            (first_position, second_position)
        else
            (second_position, first_position)
        end
    candidate = forest.edges[candidate_position]
    obstacle = forest.edges[obstacle_position]
    anchor = Int(candidate.parent)
    topological_gap_cm = min(
        _route_forest_topological_distance_cm(
            topology, anchor, Int(obstacle.parent)),
        _route_forest_topological_distance_cm(
            topology, anchor, Int(obstacle.child)))
    isfinite(topological_gap_cm) || return false
    local_allowance_cm = max(clearance_cm - topological_gap_cm, 0.0)
    candidate_start = graph.points[anchor]
    candidate_end = graph.points[Int(candidate.child)]
    candidate_length_cm = candidate.length_cm
    local_allowance_cm >= candidate_length_cm *
        (1.0 - relative_tolerance) && return true
    checked_start = local_allowance_cm > 0.0 ?
        candidate_start + (local_allowance_cm / candidate_length_cm) *
            (candidate_end - candidate_start) : candidate_start
    obstacle_start = graph.points[Int(obstacle.parent)]
    obstacle_end = graph.points[Int(obstacle.child)]
    return _distance_segment_segment_cm(
        checked_start, candidate_end, obstacle_start, obstacle_end) >=
            clearance_cm * (1.0 - relative_tolerance)
end

function _audit_certified_route_forest_self_clearance(
        graph::DomainGraph,
        forest;
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        gpu_minimum_pairs::Int=512,
        relative_tolerance::Float64=1.0e-9)
    forest.audit.valid || error(
        "self-clearance requires a valid route forest")
    gpu_device_count >= 1 || error(
        "route-forest self-clearance GPU count must be positive")
    gpu_minimum_pairs >= 1 || error(
        "route-forest self-clearance GPU pair threshold must be positive")
    0.0 <= relative_tolerance < 1.0 || error(
        "route-forest self-clearance tolerance must lie in [0, 1)")
    edge_count = length(forest.edges)
    topology = _route_forest_topology(graph, forest)
    components = Vector{Vector{NamedTuple}}(undef, edge_count)
    bounds = Vector{NamedTuple{(:lo, :hi), Tuple{
        SVector{3, Float64}, SVector{3, Float64}}}}(undef, edge_count)
    for (position, edge) in enumerate(forest.edges)
        start = graph.points[Int(edge.parent)]
        stop = graph.points[Int(edge.child)]
        radius = 0.5 * edge.diameter_cm
        component = (start=start,
                     path=SVector{3, Float64}[stop],
                     radius=radius)
        components[position] = NamedTuple[component]
        bounds[position] = _planned_component_bounds(
            start, component.path, radius)
    end

    pair_first = Int32[]
    pair_second = Int32[]
    order = sort!(collect(1:edge_count); by=position ->
        (bounds[position].lo[1], position))
    for first_order in 1:(edge_count - 1)
        first = order[first_order]
        first_edge = forest.edges[first]
        first_bounds = bounds[first]
        for second_order in (first_order + 1):edge_count
            second = order[second_order]
            second_bounds = bounds[second]
            second_bounds.lo[1] > first_bounds.hi[1] && break
            (second_bounds.lo[2] > first_bounds.hi[2] ||
             first_bounds.lo[2] > second_bounds.hi[2] ||
             second_bounds.lo[3] > first_bounds.hi[3] ||
             first_bounds.lo[3] > second_bounds.hi[3]) && continue
            second_edge = forest.edges[second]
            (first_edge.parent == second_edge.parent ||
             first_edge.parent == second_edge.child ||
             first_edge.child == second_edge.parent ||
             first_edge.child == second_edge.child) && continue
            ordered_first, ordered_second = minmax(first, second)
            push!(pair_first, Int32(ordered_first))
            push!(pair_second, Int32(ordered_second))
        end
    end
    use_sparse_gpu = use_gpu && gpu_available() &&
        length(pair_first) >= gpu_minimum_pairs
    gpu_maybe = if use_sparse_gpu
        inputs = _planned_variable_radius_gpu_inputs(components)
        _gpu_variable_radius_conflict_pairs(
            pair_first, pair_second, inputs...;
            gpu_device_count=gpu_device_count)
    else
        trues(length(pair_first))
    end
    exact_pairs = Tuple{Int, Int}[]
    cpu_exact_pairs = 0
    exact_contact_pairs = 0
    local_connected_overlap_pairs = 0
    for position in eachindex(pair_first)
        gpu_maybe[position] || continue
        first = Int(pair_first[position])
        second = Int(pair_second[position])
        cpu_exact_pairs += 1
        first_edge = forest.edges[first]
        second_edge = forest.edges[second]
        first_start = graph.points[Int(first_edge.parent)]
        first_stop = graph.points[Int(first_edge.child)]
        second_start = graph.points[Int(second_edge.parent)]
        second_stop = graph.points[Int(second_edge.child)]
        clearance_cm = 0.5 *
            (first_edge.diameter_cm + second_edge.diameter_cm) *
            (1.0 - relative_tolerance)
        _distance_segment_segment_cm(
            first_start, first_stop, second_start, second_stop) <
            clearance_cm || continue
        exact_contact_pairs += 1
        if _route_forest_overlap_is_local(
                graph, forest, topology, first, second, clearance_cm;
                relative_tolerance=relative_tolerance)
            local_connected_overlap_pairs += 1
            continue
        end
        push!(exact_pairs, (first, second))
    end
    return (
        conflict_pairs=exact_pairs,
        audit=(
            valid=isempty(exact_pairs),
            edge_count=edge_count,
            broad_phase_pairs=length(pair_first),
            gpu_screened_pairs=use_sparse_gpu ? length(pair_first) : 0,
            gpu_positive_pairs=use_sparse_gpu ? count(gpu_maybe) : 0,
            cpu_exact_pairs=cpu_exact_pairs,
            exact_contact_pairs=exact_contact_pairs,
            local_connected_overlap_pairs=local_connected_overlap_pairs,
            exact_conflict_pairs=length(exact_pairs),
            backend=use_sparse_gpu ?
                :single_gpu_sparse_pair_screen_cpu_exact_positive :
                :cpu_sweep_exact,
        ),
    )
end

@inline function _route_forest_cbs_state_key(state)
    return (
        state.self_clearance.audit.exact_conflict_pairs,
        length(state.forbidden_edges),
        state.forest.audit.normalized_minimum_work_cm,
        state.serial,
    )
end

"""
Search deterministic graph-edge exclusions until the certified forest is
self-clear or a declared finite state budget is exhausted.

For an exact nonincident capsule conflict `(a,b)`, any route forest inside the
current graph that retains both final-radius edges is inadmissible. The two CBS
children exclude `a` or exclude `b`; every child is solved by the persistent
GPU field and then fully CPU-certified. Murray loads and radii are recomputed
from scratch before the next exact collision audit. No physical tolerance,
diameter, or terminal demand is altered.

The graph-edge exclusions are deliberately conservative when a later topology
could use the same geometric edge at a smaller load. Therefore a successful
result is a valid construction candidate, while budget exhaustion is
`search_incomplete` rather than evidence that no physical forest exists.
"""
function _gpu_self_clear_route_forest_cbs(
        graph::DomainGraph,
        sources,
        source_costs,
        terminal_nodes,
        terminal_loads;
        terminal_diameter_cm::Float64,
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf,
        maximum_states::Int=256,
        workspace::Union{Nothing, _CertifiedGPURouteFieldWorkspace}=nothing,
        gpu_device_count::Int=1,
        gpu_minimum_pairs::Int=512)
    maximum_states >= 1 || error(
        "route-forest CBS state budget must be positive")
    gpu_device_count >= 1 || error(
        "route-forest CBS GPU count must be positive")
    local_workspace = workspace === nothing ?
        _init_certified_gpu_route_field_workspace(graph) : workspace
    workspace === nothing || workspace.graph === graph || error(
        "route-forest CBS workspace belongs to a different graph")
    owns_workspace = workspace === nothing
    queue = Any[]
    visited = Set{Tuple}()
    serial = 0
    generated_states = 0
    unreachable_states = 0
    maximum_queue_size = 0

    function prepare_state(forbidden_edges::Set{UInt64})
        edge_enabled = _route_field_edge_mask(
            local_workspace.csr, forbidden_edges)
        route_field = _gpu_certified_multisource_shortest_paths(
            local_workspace.csr, sources;
            source_costs=source_costs,
            edge_enabled=edge_enabled,
            workspace=local_workspace)
        if any(node -> !isfinite(route_field.distances[Int(node)]),
                terminal_nodes)
            unreachable_states += 1
            return nothing
        end
        forest = _assemble_certified_route_forest(
            graph, route_field, terminal_nodes, terminal_loads;
            terminal_diameter_cm=terminal_diameter_cm,
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm,
            route_csr=local_workspace.csr)
        self_clearance = _audit_certified_route_forest_self_clearance(
            graph, forest;
            use_gpu=true,
            gpu_device_count=gpu_device_count,
            gpu_minimum_pairs=gpu_minimum_pairs)
        serial += 1
        generated_states += 1
        return (
            serial=serial,
            forbidden_edges=forbidden_edges,
            route_field=route_field,
            forest=forest,
            self_clearance=self_clearance,
        )
    end

    try
        initial_forbidden = Set{UInt64}()
        push!(visited, ())
        initial = prepare_state(initial_forbidden)
        initial === nothing || push!(queue, initial)
        expanded_states = 0
        while !isempty(queue) && expanded_states < maximum_states
            sort!(queue; by=_route_forest_cbs_state_key)
            state = popfirst!(queue)
            expanded_states += 1
            if state.self_clearance.audit.valid
                return (
                    status=:feasible,
                    forest=state.forest,
                    route_field=state.route_field,
                    self_clearance=state.self_clearance,
                    forbidden_edges=state.forbidden_edges,
                    audit=(
                        valid=true,
                        search_complete=false,
                        expanded_states=expanded_states,
                        generated_states=generated_states,
                        unreachable_states=unreachable_states,
                        maximum_queue_size=maximum_queue_size,
                        remaining_queue_states=length(queue),
                        state_budget=maximum_states,
                        conservative_edge_exclusions=
                            length(state.forbidden_edges),
                    ),
                )
            end
            conflict = first(state.self_clearance.conflict_pairs)
            conflict_edges = [
                state.forest.edges[conflict[1]],
                state.forest.edges[conflict[2]],
            ]
            # Try moving the smaller-flow edge first. Preserving a shared
            # high-load trunk is also favored by Murray's concave work law.
            sort!(conflict_edges; by=edge -> (
                edge.terminal_count,
                edge.normalized_work_cm,
                min(edge.parent, edge.child),
                max(edge.parent, edge.child)))
            for edge in conflict_edges
                key = _route_undirected_edge_key(
                    Int(edge.parent), Int(edge.child))
                key in state.forbidden_edges && continue
                forbidden = copy(state.forbidden_edges)
                push!(forbidden, key)
                signature = Tuple(sort!(collect(forbidden)))
                signature in visited && continue
                push!(visited, signature)
                child = prepare_state(forbidden)
                child === nothing || push!(queue, child)
            end
            maximum_queue_size = max(maximum_queue_size, length(queue))
        end
        return (
            status=isempty(queue) ? :infeasible_in_conservative_search :
                :search_incomplete,
            forest=nothing,
            route_field=nothing,
            self_clearance=nothing,
            forbidden_edges=Set{UInt64}(),
            audit=(
                valid=false,
                search_complete=isempty(queue),
                expanded_states=expanded_states,
                generated_states=generated_states,
                unreachable_states=unreachable_states,
                maximum_queue_size=maximum_queue_size,
                remaining_queue_states=length(queue),
                state_budget=maximum_states,
                conservative_edge_exclusions=0,
            ),
        )
    finally
        owns_workspace &&
            _free_certified_gpu_route_field_workspace!(local_workspace)
    end
end

"""
Solve the weighted minimum vertex cover of the current forest-conflict graph.

Each conflict is an edge between two geometric route edges, and selecting a
vertex means excluding that route edge on the next prospective solve. Connected
components are solved independently by deterministic branch-and-bound. The
weight is the edge's current normalized Murray work, so the exact cover favors
moving small distal branches over shared high-flow trunks without altering any
physical quantity.
"""
function _minimum_weight_route_forest_conflict_cover(
        forest,
        conflict_pairs;
        maximum_search_nodes::Int=1_000_000)
    maximum_search_nodes >= 1 || error(
        "conflict-cover search-node budget must be positive")
    pairs = Tuple{Int, Int}[
        minmax(Int(pair[1]), Int(pair[2])) for pair in conflict_pairs]
    sort!(pairs)
    unique!(pairs)
    isempty(pairs) && return (
        selected_positions=Int[],
        selected_edge_keys=Tuple{Int32, Int32}[],
        total_removed_work_cm=0.0,
        audit=(valid=true, exact=true, conflict_pairs=0,
               components=0, search_nodes=0,
               search_node_budget=maximum_search_nodes))
    all(pair -> 1 <= pair[1] < pair[2] <= length(forest.edges), pairs) ||
        error("route-forest conflict cover contains an invalid edge position")
    weights = [edge.normalized_work_cm for edge in forest.edges]
    all(weight -> isfinite(weight) && weight > 0.0, weights) || error(
        "route-forest conflict-cover weights must be finite and positive")

    conflict_vertices = sort!(unique!(reduce(vcat,
        ([pair[1], pair[2]] for pair in pairs); init=Int[])))
    adjacency = Dict(vertex => Int[] for vertex in conflict_vertices)
    for (first_vertex, second_vertex) in pairs
        push!(adjacency[first_vertex], second_vertex)
        push!(adjacency[second_vertex], first_vertex)
    end
    components = Vector{Vector{Int}}()
    unseen = Set(conflict_vertices)
    while !isempty(unseen)
        seed = minimum(unseen)
        delete!(unseen, seed)
        component = Int[]
        stack = [seed]
        while !isempty(stack)
            vertex = pop!(stack)
            push!(component, vertex)
            for neighbor in adjacency[vertex]
                neighbor in unseen || continue
                delete!(unseen, neighbor)
                push!(stack, neighbor)
            end
        end
        sort!(component)
        push!(components, component)
    end
    sort!(components; by=component -> component[1])

    selected = Int[]
    search_nodes = 0
    exact = true
    function selection_better(cost, vertices, best_cost, best_vertices)
        cost < best_cost && return true
        cost > best_cost && return false
        length(vertices) < length(best_vertices) && return true
        length(vertices) > length(best_vertices) && return false
        return Tuple(vertices) < Tuple(best_vertices)
    end
    for component in components
        component_set = Set(component)
        local_pairs = Tuple{Int, Int}[
            pair for pair in pairs if pair[1] in component_set]

        # Deterministic feasible upper bound.
        greedy_selected = Int[]
        greedy_remaining = copy(local_pairs)
        while !isempty(greedy_remaining)
            first_vertex, second_vertex = Base.first(greedy_remaining)
            choice = (weights[first_vertex], first_vertex) <=
                (weights[second_vertex], second_vertex) ?
                first_vertex : second_vertex
            push!(greedy_selected, choice)
            filter!(pair -> pair[1] != choice && pair[2] != choice,
                greedy_remaining)
        end
        sort!(greedy_selected)
        unique!(greedy_selected)
        best_vertices = greedy_selected
        best_cost = sum(weights[vertex] for vertex in best_vertices;
                        init=0.0)

        function lower_bound(remaining)
            used = BitSet()
            bound = 0.0
            for (first_vertex, second_vertex) in remaining
                (first_vertex in used || second_vertex in used) && continue
                push!(used, first_vertex)
                push!(used, second_vertex)
                bound += min(
                    weights[first_vertex], weights[second_vertex])
            end
            return bound
        end
        function search!(remaining, chosen::Vector{Int}, cost::Float64)
            search_nodes += 1
            if search_nodes > maximum_search_nodes
                exact = false
                return
            end
            cost + lower_bound(remaining) > best_cost && return
            if isempty(remaining)
                ordered = sort!(unique!(copy(chosen)))
                if selection_better(
                        cost, ordered, best_cost, best_vertices)
                    best_cost = cost
                    best_vertices = ordered
                end
                return
            end
            degree = Dict{Int, Int}()
            for (first_vertex, second_vertex) in remaining
                degree[first_vertex] = get(degree, first_vertex, 0) + 1
                degree[second_vertex] = get(degree, second_vertex, 0) + 1
            end
            branch_pair = remaining[1]
            branch_key = (
                degree[branch_pair[1]] + degree[branch_pair[2]],
                -min(weights[branch_pair[1]], weights[branch_pair[2]]),
                -branch_pair[1], -branch_pair[2])
            for pair in @view remaining[2:end]
                key = (
                    degree[pair[1]] + degree[pair[2]],
                    -min(weights[pair[1]], weights[pair[2]]),
                    -pair[1], -pair[2])
                key > branch_key || continue
                branch_pair = pair
                branch_key = key
            end
            choices = [branch_pair[1], branch_pair[2]]
            sort!(choices; by=vertex -> (weights[vertex], vertex))
            for vertex in choices
                next_cost = cost + weights[vertex]
                next_cost > best_cost && continue
                next_remaining = Tuple{Int, Int}[
                    pair for pair in remaining
                    if pair[1] != vertex && pair[2] != vertex]
                push!(chosen, vertex)
                search!(next_remaining, chosen, next_cost)
                pop!(chosen)
                exact || return
            end
        end
        search!(local_pairs, Int[], 0.0)
        exact || break
        append!(selected, best_vertices)
    end
    sort!(selected)
    unique!(selected)
    selected_keys = Tuple{Int32, Int32}[
        minmax(forest.edges[position].parent,
               forest.edges[position].child)
        for position in selected]
    return (
        selected_positions=selected,
        selected_edge_keys=selected_keys,
        total_removed_work_cm=sum(
            weights[position] for position in selected; init=0.0),
        audit=(
            valid=exact,
            exact=exact,
            conflict_pairs=length(pairs),
            components=length(components),
            search_nodes=search_nodes,
            search_node_budget=maximum_search_nodes,
        ),
    )
end

"""
Resolve all current self-conflicts per round with an exact weighted cover, then
rerun the certified GPU forest. This replaces exponential one-conflict CBS as
the production-oriented bounded planner while keeping CBS available as a
diagnostic completeness reference.
"""
function _gpu_self_clear_route_forest_cover_replan(
        graph::DomainGraph,
        sources,
        source_costs,
        terminal_nodes,
        terminal_loads;
        terminal_diameter_cm::Float64,
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf,
        maximum_rounds::Int=64,
        maximum_cover_search_nodes::Int=1_000_000,
        workspace::Union{Nothing, _CertifiedGPURouteFieldWorkspace}=nothing,
        gpu_device_count::Int=1,
        gpu_minimum_pairs::Int=512)
    maximum_rounds >= 0 || error(
        "route-forest cover-replan round budget must be nonnegative")
    local_workspace = workspace === nothing ?
        _init_certified_gpu_route_field_workspace(graph) : workspace
    workspace === nothing || workspace.graph === graph || error(
        "route-forest cover workspace belongs to a different graph")
    owns_workspace = workspace === nothing
    forbidden_edges = Set{UInt64}()
    total_cover_search_nodes = 0
    conflict_history = Int[]
    cover_sizes = Int[]
    fields_solved = 0
    try
        for round in 0:maximum_rounds
            edge_enabled = _route_field_edge_mask(
                local_workspace.csr, forbidden_edges)
            route_field = _gpu_certified_multisource_shortest_paths(
                local_workspace.csr, sources;
                source_costs=source_costs,
                edge_enabled=edge_enabled,
                workspace=local_workspace)
            fields_solved += 1
            if any(node -> !isfinite(route_field.distances[Int(node)]),
                    terminal_nodes)
                return (
                    status=:terminal_unreachable,
                    forest=nothing, route_field=route_field,
                    self_clearance=nothing,
                    forbidden_edges=forbidden_edges,
                    audit=(valid=false, rounds=round,
                        fields_solved=fields_solved,
                        total_cover_search_nodes=total_cover_search_nodes,
                        conflict_history=conflict_history,
                        cover_sizes=cover_sizes,
                        conservative_edge_exclusions=length(forbidden_edges)))
            end
            forest = _assemble_certified_route_forest(
                graph, route_field, terminal_nodes, terminal_loads;
                terminal_diameter_cm=terminal_diameter_cm,
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=transition_diameter_cm,
                route_csr=local_workspace.csr)
            self_clearance = _audit_certified_route_forest_self_clearance(
                graph, forest;
                use_gpu=true,
                gpu_device_count=gpu_device_count,
                gpu_minimum_pairs=gpu_minimum_pairs)
            push!(conflict_history,
                self_clearance.audit.exact_conflict_pairs)
            if self_clearance.audit.valid
                return (
                    status=:feasible,
                    forest=forest,
                    route_field=route_field,
                    self_clearance=self_clearance,
                    forbidden_edges=forbidden_edges,
                    audit=(valid=true, rounds=round,
                        fields_solved=fields_solved,
                        total_cover_search_nodes=total_cover_search_nodes,
                        conflict_history=conflict_history,
                        cover_sizes=cover_sizes,
                        conservative_edge_exclusions=length(forbidden_edges)))
            end
            round == maximum_rounds && break
            cover = _minimum_weight_route_forest_conflict_cover(
                forest, self_clearance.conflict_pairs;
                maximum_search_nodes=maximum_cover_search_nodes)
            total_cover_search_nodes += cover.audit.search_nodes
            cover.audit.exact || return (
                status=:cover_search_incomplete,
                forest=forest, route_field=route_field,
                self_clearance=self_clearance,
                forbidden_edges=forbidden_edges,
                audit=(valid=false, rounds=round,
                    fields_solved=fields_solved,
                    total_cover_search_nodes=total_cover_search_nodes,
                    conflict_history=conflict_history,
                    cover_sizes=cover_sizes,
                    conservative_edge_exclusions=length(forbidden_edges)))
            push!(cover_sizes, length(cover.selected_positions))
            isempty(cover.selected_positions) && error(
                "nonempty route-forest conflict graph has an empty cover")
            previous_count = length(forbidden_edges)
            for (first, second) in cover.selected_edge_keys
                push!(forbidden_edges, _route_undirected_edge_key(
                    Int(first), Int(second)))
            end
            length(forbidden_edges) > previous_count || error(
                "route-forest cover replan made no finite progress")
        end
        return (
            status=:round_budget_exhausted,
            forest=nothing, route_field=nothing,
            self_clearance=nothing,
            forbidden_edges=forbidden_edges,
            audit=(valid=false, rounds=maximum_rounds,
                fields_solved=fields_solved,
                total_cover_search_nodes=total_cover_search_nodes,
                conflict_history=conflict_history,
                cover_sizes=cover_sizes,
                conservative_edge_exclusions=length(forbidden_edges)))
    finally
        owns_workspace &&
            _free_certified_gpu_route_field_workspace!(local_workspace)
    end
end
