"""
Prospective construction for a fixed outlet plan.

Unlike incremental CCO insertion, this constructor knows every subtree's
terminal demand before drawing its parent vessel. Predicted radii are therefore
final Murray radii at first collision evaluation and never expand into geometry
that was routed under a smaller clearance envelope.
"""

struct _PlannedPerfusionCluster
    site_order::Vector{Int}
    first_position::Int
    last_position::Int
    centroid_cm::SVector{3, Float64}
end

"""
Compact view of the prescribed sites owned by one hierarchy node.

Every source territory owns one shared permutation. Descendants retain only a
pair of inclusive positions into that permutation, so the live hierarchy uses
O(N) site-index storage instead of copying every subtree's members into an
eager O(N log N) schedule. Splitting reorders only the node's disjoint slice.
"""
@inline function Base.getproperty(cluster::_PlannedPerfusionCluster,
                                  name::Symbol)
    if name === :site_indices
        order = getfield(cluster, :site_order)
        first_position = getfield(cluster, :first_position)
        last_position = getfield(cluster, :last_position)
        return @view order[first_position:last_position]
    end
    return getfield(cluster, name)
end

Base.propertynames(::_PlannedPerfusionCluster, private::Bool=false) =
    private ? (:site_order, :first_position, :last_position, :centroid_cm,
               :site_indices) :
              (:first_position, :last_position, :centroid_cm, :site_indices)

struct _PlannedPerfusionTask
    anchor::GrowthAnchor
    cluster::_PlannedPerfusionCluster
    source_label::String
    depth::Int
    schedule_rank::Int
end

"""
Immutable geometry prepared against one accepted-tree snapshot.

No field mutates `GrowthTree`. A proposal becomes authoritative only after it
passes pairwise batch exclusion and the exact serial precommit predicates
against the then-current tree.
"""
struct _PreparedPlannedProposal
    task::_PlannedPerfusionTask
    diameter_cm::Float64
    exact_target::Bool
    first_cluster::Union{Nothing, _PlannedPerfusionCluster}
    second_cluster::Union{Nothing, _PlannedPerfusionCluster}
    parent_path::Vector{SVector{3, Float64}}
    terminal_paths::Vector{Tuple{
        _PlannedPerfusionCluster, Vector{SVector{3, Float64}}}}
    objective::Float64
end

@inline _planned_task_heap_key(task::_PlannedPerfusionTask) =
    (task.schedule_rank, minimum(task.cluster.site_indices))

function _planned_task_heap_push!(
        heap::Vector{_PlannedPerfusionTask}, task::_PlannedPerfusionTask)
    push!(heap, task)
    position = length(heap)
    while position > 1
        parent = position >> 1
        _planned_task_heap_key(heap[parent]) <=
            _planned_task_heap_key(heap[position]) && break
        heap[parent], heap[position] = heap[position], heap[parent]
        position = parent
    end
    return heap
end

function _planned_task_heap_pop!(heap::Vector{_PlannedPerfusionTask})
    isempty(heap) && error("cannot pop an empty planned-task heap")
    first_task = heap[1]
    last_task = pop!(heap)
    if !isempty(heap)
        heap[1] = last_task
        position = 1
        while true
            smallest = position
            left = position << 1
            right = left + 1
            left <= length(heap) &&
                _planned_task_heap_key(heap[left]) <
                    _planned_task_heap_key(heap[smallest]) &&
                (smallest = left)
            right <= length(heap) &&
                _planned_task_heap_key(heap[right]) <
                    _planned_task_heap_key(heap[smallest]) &&
                (smallest = right)
            smallest == position && break
            heap[position], heap[smallest] = heap[smallest], heap[position]
            position = smallest
        end
    end
    return first_task
end

function _assert_disjoint_planned_task_ranges(
        tasks::Vector{_PlannedPerfusionTask})
    ranges_by_permutation = IdDict{Vector{Int}, Vector{UnitRange{Int}}}()
    for task in tasks
        cluster = task.cluster
        ranges = get!(ranges_by_permutation, cluster.site_order) do
            UnitRange{Int}[]
        end
        push!(ranges, cluster.first_position:cluster.last_position)
    end
    for ranges in values(ranges_by_permutation)
        sort!(ranges; by=first)
        for position in 2:length(ranges)
            last(ranges[position - 1]) < first(ranges[position]) || error(
                "speculative planned tasks overlap one compact site range")
        end
    end
    return true
end

struct _PlannedRootCandidate
    serial::Int
    anchor::GrowthAnchor
    path_points::Vector{SVector{3, Float64}}
    radius_cm::Float64
    objective::Float64
    terminal_count::Int
    fixed_ancestor_segments::Vector{Int}
end

function _planned_root_fixed_ancestors(
        tree::GrowthTree, anchor::GrowthAnchor)
    fixed_segments = Int[]
    vertex = anchor.vertex
    if anchor.segment != 0
        tree.is_xcat[anchor.segment] && push!(fixed_segments, anchor.segment)
        vertex = tree.segment_start[anchor.segment]
    end
    while vertex != 0
        segment = tree.incoming_segment[vertex]
        segment != 0 && tree.is_xcat[segment] &&
            push!(fixed_segments, segment)
        vertex = tree.parent_vertex[vertex]
    end
    unique!(fixed_segments)
    return fixed_segments
end

function _planned_root_candidates_overlap(
        first::_PlannedRootCandidate,
        second::_PlannedRootCandidate;
        relative_tolerance::Float64=1.0e-9)
    _growth_proposals_share_mutable_anchor(
        first.anchor, second.anchor) && return true
    first_positions = _growth_proposal_positions(
        first.anchor, first.path_points)
    second_positions = _growth_proposal_positions(
        second.anchor, second.path_points)
    clearance_cm = (first.radius_cm + second.radius_cm) *
        (1.0 - relative_tolerance)
    first_lo, first_hi = _growth_proposal_aabb(
        first.anchor, first.path_points, first.radius_cm)
    second_lo, second_hi = _growth_proposal_aabb(
        second.anchor, second.path_points, second.radius_cm)
    any(first_hi[axis] < second_lo[axis] ||
        second_hi[axis] < first_lo[axis] for axis in 1:3) && return false
    @inbounds for first_edge in 1:(length(first_positions) - 1)
        first_a = first_positions[first_edge]
        first_b = first_positions[first_edge + 1]
        for second_edge in 1:(length(second_positions) - 1)
            second_a = second_positions[second_edge]
            second_b = second_positions[second_edge + 1]
            _growth_segment_aabbs_may_collide(
                first_a, first_b, second_a, second_b,
                clearance_cm) || continue
            _distance_segment_segment_cm(
                first_a, first_b, second_a, second_b) <
                    clearance_cm && return true
        end
    end
    return false
end

"""
Choose one root route per supplied arterial territory before mutating the tree.

The search is an exact, deterministic branch-and-bound over the small set of
anatomical source territories. It minimizes the summed normalized minimum-work
objective subject to pairwise finite-radius capsule exclusion. Consequently,
whether a source can be connected does not depend on dictionary or insertion
order.
"""
function _select_compatible_planned_roots(
        candidate_groups::Vector{Vector{_PlannedRootCandidate}};
        fixed_capacity_remaining::Union{Nothing, Vector{Int}}=nothing,
        root_capacity_remaining::Int=typemax(Int))
    isempty(candidate_groups) && return _PlannedRootCandidate[]
    all(!isempty, candidate_groups) || error(
        "every planned root territory must have at least one candidate")
    root_capacity_remaining >= 0 || error(
        "planned-root remaining root capacity must be nonnegative")
    group_terminal_counts = Int[]
    for candidates in candidate_groups
        terminal_count = first(candidates).terminal_count
        all(candidate.terminal_count == terminal_count
            for candidate in candidates) || error(
            "root alternatives in one territory must carry equal demand")
        push!(group_terminal_counts, terminal_count)
        sort!(candidates; by=candidate ->
            (candidate.objective, candidate.serial))
    end
    sum(group_terminal_counts) <= root_capacity_remaining || error(
        "planned root territories exceed supplied root Murray capacity")
    if fixed_capacity_remaining !== nothing
        all(>=(0), fixed_capacity_remaining) || error(
            "planned-root fixed capacity margins must be nonnegative")
        for candidates in candidate_groups, candidate in candidates,
                segment in candidate.fixed_ancestor_segments
            checkbounds(fixed_capacity_remaining, segment)
        end
    end
    group_order = sort(collect(eachindex(candidate_groups)); by=group -> (
        length(candidate_groups[group]),
        -maximum(candidate.radius_cm for candidate in candidate_groups[group]),
        group))
    lower_bound = zeros(Float64, length(group_order) + 1)
    for position in reverse(eachindex(group_order))
        lower_bound[position] = lower_bound[position + 1] +
            first(candidate_groups[group_order[position]]).objective
    end
    conflict_cache = Dict{Tuple{Int, Int}, Bool}()
    function conflicts(first::_PlannedRootCandidate,
                       second::_PlannedRootCandidate)
        key = minmax(first.serial, second.serial)
        return get!(conflict_cache, key) do
            _planned_root_candidates_overlap(first, second)
        end
    end

    selected = Union{Nothing, _PlannedRootCandidate}[
        nothing for _ in eachindex(candidate_groups)]
    best = copy(selected)
    best_objective = Ref(Inf)
    fixed_load = fixed_capacity_remaining === nothing ? Int[] :
        zeros(Int, length(fixed_capacity_remaining))
    function search(position::Int, objective::Float64)
        objective + lower_bound[position] >=
            best_objective[] * (1.0 - 1.0e-14) && return
        if position > length(group_order)
            best_objective[] = objective
            best .= selected
            return
        end
        group = group_order[position]
        for candidate in candidate_groups[group]
            next_objective = objective + candidate.objective
            next_objective + lower_bound[position + 1] >=
                best_objective[] * (1.0 - 1.0e-14) && break
            any(existing !== nothing && conflicts(
                    candidate, existing::_PlannedRootCandidate)
                for existing in selected) && continue
            if fixed_capacity_remaining !== nothing && any(
                    fixed_load[segment] + candidate.terminal_count >
                        fixed_capacity_remaining[segment]
                    for segment in candidate.fixed_ancestor_segments)
                continue
            end
            selected[group] = candidate
            if fixed_capacity_remaining !== nothing
                for segment in candidate.fixed_ancestor_segments
                    fixed_load[segment] += candidate.terminal_count
                end
            end
            search(position + 1, next_objective)
            if fixed_capacity_remaining !== nothing
                for segment in candidate.fixed_ancestor_segments
                    fixed_load[segment] -= candidate.terminal_count
                end
            end
            selected[group] = nothing
        end
    end
    search(1, 0.0)
    all(candidate -> candidate !== nothing, best) || error(
        "no pairwise-clear root-route assignment exists for all supplied " *
        "arterial territories")
    return _PlannedRootCandidate[candidate::_PlannedRootCandidate
        for candidate in best]
end

function _planned_bifurcation_weights(
        first::_PlannedPerfusionCluster,
        second::_PlannedPerfusionCluster,
        terminal_diameter_cm::Float64;
        gamma::Float64,
        proximal_gamma::Float64,
        transition_diameter_cm::Float64)
    counts = (
        length(first.site_indices) + length(second.site_indices),
        length(first.site_indices),
        length(second.site_indices),
    )
    return ntuple(3) do position
        diameter_cm = murray_diameter_from_terminals(
            counts[position], terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
        _normalized_minimum_work_density(
            counts[position], diameter_cm, terminal_diameter_cm)
    end
end

function _planned_cluster_range(points_cm::Matrix{Float64},
                                site_order::Vector{Int},
                                first_position::Int,
                                last_position::Int)
    1 <= first_position <= last_position <= length(site_order) || error(
        "planned perfusion cluster range is invalid")
    centroid = zeros(Float64, 3)
    for position in first_position:last_position
        index = site_order[position]
        @inbounds for axis in 1:3
            centroid[axis] += points_cm[index, axis]
        end
    end
    centroid ./= last_position - first_position + 1
    return _PlannedPerfusionCluster(
        site_order, first_position, last_position,
        SVector{3, Float64}(centroid))
end

function _planned_cluster(points_cm::Matrix{Float64}, indices::Vector{Int})
    isempty(indices) && error("planned perfusion cluster cannot be empty")
    return _planned_cluster_range(
        points_cm, indices, firstindex(indices), lastindex(indices))
end

function _planned_outlet_point_grid(points_cm::Matrix{Float64})
    size(points_cm, 2) == 3 || error(
        "planned outlet points must have three columns")
    size(points_cm, 1) > 0 || error(
        "planned outlet point grid cannot be empty")
    lo = ntuple(axis -> minimum(@view points_cm[:, axis]), 3)
    hi = ntuple(axis -> maximum(@view points_cm[:, axis]), 3)
    return _build_point_grid(points_cm, lo, hi)
end

"""
Return whether a candidate centerline edge preserves a finite-radius access
port around every unserved prescribed outlet. A terminal branch may exempt its
own endpoint, but no internal or unrelated branch may occupy that outlet's
future lumen.
"""
function _planned_edge_preserves_outlet_access(
        edge_start::SVector{3, Float64},
        edge_stop::SVector{3, Float64},
        candidate_radius_cm::Float64,
        terminal_radius_cm::Float64,
        outlet_points_cm::Matrix{Float64},
        outlet_grid::PointCloudGrid,
        completed_sites::BitVector;
        exempt_sites=(),
        relative_tolerance::Float64=1.0e-9)
    length(completed_sites) == size(outlet_points_cm, 1) || error(
        "planned outlet completion ledger has the wrong length")
    candidate_radius_cm > 0.0 || error(
        "planned outlet-access candidate radius must be positive")
    terminal_radius_cm > 0.0 || error(
        "planned outlet-access terminal radius must be positive")
    clearance_cm = candidate_radius_cm + terminal_radius_cm
    midpoint = 0.5 * (edge_start + edge_stop)
    broad_radius_cm = 0.5 * norm(edge_stop - edge_start) + clearance_cm
    candidates = _point_grid_radius_candidates(
        outlet_points_cm, outlet_grid, midpoint, broad_radius_cm)
    for site in candidates
        completed_sites[site] && continue
        site in exempt_sites && continue
        point = SVector(
            outlet_points_cm[site, 1],
            outlet_points_cm[site, 2],
            outlet_points_cm[site, 3])
        _distance_point_segment_cm(point, edge_start, edge_stop) >=
            clearance_cm * (1.0 - relative_tolerance) || return false
    end
    return true
end

"""
Return whether a candidate edge preserves every outlet owned by a different
vascular network.  Unlike the same-tree ledger above, cross-network outlets
never become exempt while this tree is under construction: their future
finite-radius lumens must remain available until their own network is built.
The radii are per outlet so coupled construction remains valid when arterial
and venous terminal diameters differ.
"""
function _planned_edge_preserves_reserved_outlet_access(
        edge_start::SVector{3, Float64},
        edge_stop::SVector{3, Float64},
        candidate_radius_cm::Float64,
        outlet_points_cm::Matrix{Float64},
        outlet_radii_cm::Vector{Float64},
        outlet_grid::PointCloudGrid;
        relative_tolerance::Float64=1.0e-9)
    length(outlet_radii_cm) == size(outlet_points_cm, 1) || error(
        "reserved outlet radii must match the point count")
    candidate_radius_cm > 0.0 || error(
        "reserved outlet-access candidate radius must be positive")
    all(radius -> isfinite(radius) && radius > 0.0, outlet_radii_cm) ||
        error("reserved outlet radii must be finite and positive")
    isempty(outlet_radii_cm) && return true
    midpoint = 0.5 * (edge_start + edge_stop)
    broad_radius_cm = 0.5 * norm(edge_stop - edge_start) +
        candidate_radius_cm + maximum(outlet_radii_cm)
    candidates = _point_grid_radius_candidates(
        outlet_points_cm, outlet_grid, midpoint, broad_radius_cm)
    for site in candidates
        point = SVector(
            outlet_points_cm[site, 1],
            outlet_points_cm[site, 2],
            outlet_points_cm[site, 3])
        clearance_cm = candidate_radius_cm + outlet_radii_cm[site]
        _distance_point_segment_cm(point, edge_start, edge_stop) >=
            clearance_cm * (1.0 - relative_tolerance) || return false
    end
    return true
end

function _split_planned_cluster(
        points_cm::Matrix{Float64}, cluster::_PlannedPerfusionCluster)
    count = length(cluster.site_indices)
    count >= 2 || error("a singleton planned cluster cannot be split")
    covariance = zeros(Float64, 3, 3)
    for index in cluster.site_indices
        point = SVector(
            points_cm[index, 1], points_cm[index, 2], points_cm[index, 3])
        offset = point - cluster.centroid_cm
        covariance .+= offset * transpose(offset)
    end
    principal = SVector{3, Float64}(
        eigen(Symmetric(covariance)).vectors[:, end])
    ordered = cluster.site_indices
    sort!(ordered; by=index -> (
        dot(SVector(points_cm[index, 1], points_cm[index, 2],
                    points_cm[index, 3]) - cluster.centroid_cm, principal),
        index))
    midpoint = count ÷ 2
    midpoint >= 1 || error("planned cluster split produced an empty daughter")
    first_position = cluster.first_position
    split_position = first_position + midpoint - 1
    left = _planned_cluster_range(
        points_cm, cluster.site_order, first_position, split_position)
    right = _planned_cluster_range(
        points_cm, cluster.site_order, split_position + 1,
        cluster.last_position)
    return left, right
end

function _minimum_work_bifurcation_point(
        anchor_cm::SVector{3, Float64},
        first::_PlannedPerfusionCluster,
        second::_PlannedPerfusionCluster,
        terminal_diameter_cm::Float64;
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf,
        maximum_iterations::Int=64)
    positions = (anchor_cm, first.centroid_cm, second.centroid_cm)
    weights = _planned_bifurcation_weights(
        first, second, terminal_diameter_cm;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
    point = sum(weights[i] * positions[i] for i in 1:3) / sum(weights)
    tolerance_cm = 1.0e-10
    for _ in 1:maximum_iterations
        coincident = findfirst(i ->
            norm(point - positions[i]) <= tolerance_cm, 1:3)
        coincident === nothing || return positions[coincident]
        denominator = sum(weights[i] / norm(point - positions[i]) for i in 1:3)
        next_point = sum(
            (weights[i] / norm(point - positions[i])) * positions[i]
            for i in 1:3) / denominator
        norm(next_point - point) <= tolerance_cm && return next_point
        point = next_point
    end
    return point
end

function _planned_cluster_target_candidates(
        graph::DomainGraph,
        sgrid::GraphSpatialGrid,
        anchor_cm::SVector{3, Float64},
        first_cluster::_PlannedPerfusionCluster,
        second_cluster::_PlannedPerfusionCluster,
        terminal_diameter_cm::Float64;
        gamma::Float64,
        proximal_gamma::Float64,
        transition_diameter_cm::Float64,
        minimum_branch_length_cm::Float64,
        search_hops::Int=4,
        maximum_candidates::Int=64)
    minimum_branch_length_cm > DEGENERATE_SEGMENT_LENGTH_CM || error(
        "planned minimum branch length must exceed the degenerate-edge guard")
    search_hops >= 0 || error(
        "planned bifurcation graph-search hops must be nonnegative")
    maximum_candidates >= 1 || error(
        "planned bifurcation candidate count must be positive")
    positions = (anchor_cm, first_cluster.centroid_cm,
                 second_cluster.centroid_cm)
    weights = _planned_bifurcation_weights(
        first_cluster, second_cluster, terminal_diameter_cm;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
    desired = _minimum_work_bifurcation_point(
        anchor_cm, first_cluster, second_cluster, terminal_diameter_cm;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
    start_index = first(_nearest_graph_index(sgrid, desired))
    queue = Tuple{Int, Int}[(start_index, 0)]
    visited = BitSet((start_index,))
    candidates = NamedTuple[]
    head = 1
    while head <= length(queue)
        graph_index, depth = queue[head]
        head += 1
        point = graph.points[graph_index]
        if all(norm(point - position) >= minimum_branch_length_cm *
                (1.0 - 1.0e-9) for position in positions)
            objective_cm = sum(
                weights[index] * norm(point - positions[index])
                for index in 1:3)
            push!(candidates, (
                point=point,
                graph_index=graph_index,
                straight_objective=objective_cm,
            ))
        end
        depth >= search_hops && continue
        for neighbor in graph.neighbors[graph_index]
            neighbor in visited && continue
            push!(visited, neighbor)
            push!(queue, (neighbor, depth + 1))
        end
    end
    isempty(candidates) && error(
        "no topologically resolvable bifurcation node was found within " *
        "$(search_hops) route-graph hops of the continuous minimum")
    sort!(candidates; by=candidate -> (
        candidate.straight_objective, candidate.graph_index))
    length(candidates) > maximum_candidates &&
        resize!(candidates, maximum_candidates)
    return candidates
end

function _planned_cluster_target(args...; kwargs...)
    candidate = first(_planned_cluster_target_candidates(args...; kwargs...))
    return candidate.point, candidate.graph_index
end

@inline function _hierarchical_path_length_cm(
    anchor::GrowthAnchor, points::Vector{SVector{3, Float64}})
    return _path_length_from_anchor(anchor.point, points)
end

"""
Audit the exact piecewise-linear representation that will be committed.

Construction stores every path after `_densify_path`; therefore admissibility
of only the unsplit chord is insufficient.  The audit deliberately applies the
same exact voxel predicate to every final subsegment before any tree mutation.
"""
function _planned_commit_path_domain_audit(
        domain::VoxelShellDomain,
        start_cm::SVector{3, Float64},
        path_points::Vector{SVector{3, Float64}},
        max_segment_length_cm::Float64)
    max_segment_length_cm > 0.0 || error(
        "planned commit segment length must be positive")
    committed = _densify_path(
        vcat(SVector{3, Float64}[start_cm], path_points),
        max_segment_length_cm)
    for edge in 1:(length(committed) - 1)
        _segment_stays_in_voxel_domain(
            domain, committed[edge], committed[edge + 1]) && continue
        return (
            valid=false,
            invalid_edge=edge,
            edge_start=committed[edge],
            edge_stop=committed[edge + 1],
            committed_points=committed,
        )
    end
    return (
        valid=true,
        invalid_edge=0,
        edge_start=start_cm,
        edge_stop=start_cm,
        committed_points=committed,
    )
end

"""
Use the Euclidean route-prefix shortcut only when the exact representation that
would be committed remains inside the voxel domain.

The nearest projection on a later graph edge minimizes connector length in
unconstrained Euclidean space, but a myocardial shell is generally nonconvex.
The straight connector to that projection can therefore cross a cavity even
when the original graph route is legal. In that case retaining the original
route is the constrained, topology-preserving solution; no boundary tolerance
or anatomical mask is relaxed.
"""
function _planned_domain_admissible_prefix_trim(
        domain::VoxelShellDomain,
        start_cm::SVector{3, Float64},
        path_points::Vector{SVector{3, Float64}},
        max_segment_length_cm::Float64)
    original = _remove_degenerate_path_edges(start_cm, path_points)
    isempty(original) && return original
    trimmed = _remove_degenerate_path_edges(
        start_cm, _trim_growth_route_prefix(start_cm, original))
    isempty(trimmed) && return trimmed
    trimmed == original && return original
    trimmed_audit = _planned_commit_path_domain_audit(
        domain, start_cm, trimmed, max_segment_length_cm)
    trimmed_audit.valid && return trimmed
    original_audit = _planned_commit_path_domain_audit(
        domain, start_cm, original, max_segment_length_cm)
    return original_audit.valid ? original : trimmed
end

function _route_hierarchical_branch(
        tree::GrowthTree,
        segment_index::SegmentSpatialIndex,
        collision_state::GrowthCollisionState,
        graph::DomainGraph,
        sgrid::GraphSpatialGrid,
        route_workspace::RouteWorkspace,
        domain::VoxelShellDomain,
        anchor::GrowthAnchor,
        target_cm::SVector{3, Float64},
        candidate_radius_cm::Float64;
        target_graph_index::Union{Nothing, Int}=nothing,
        exact_target::Bool=false,
        max_anchor_gap_cm::Float64=Inf,
        max_terminal_snap_cm::Float64=Inf,
        max_path_nodes::Int=64,
        max_segment_length_cm::Float64=0.05,
        smooth_passes::Int=0,
        spline_density::Int=1,
        external_collision_obstacles=(),
        additional_edge_clearance=(edge_start, edge_stop) -> true,
        routing_cache::Union{Nothing, GrowthRoutingCache}=nothing,
        diagnostic_ref=nothing)
    reject(reason) = begin
        diagnostic_ref === nothing || (diagnostic_ref[] = reason)
        nothing
    end
    _growth_anchor_matches_tree(tree, anchor) ||
        return reject((reason=:stale_anchor, anchor=anchor))
    _anchor_accepts_binary_child(tree, anchor) ||
        return reject((reason=:binary_anchor_full, anchor=anchor))
    direct = _growth_direct_path_is_admissible(
        tree, anchor, target_cm, segment_index, collision_state, domain;
        candidate_radius_cm=candidate_radius_cm,
        max_anchor_gap_cm=max_anchor_gap_cm,
        external_collision_obstacles=external_collision_obstacles) &&
        additional_edge_clearance(anchor.point, target_cm)
    path_points = if direct
        SVector{3, Float64}[target_cm]
    else
        graph_index = target_graph_index === nothing ?
            first(_nearest_graph_index(sgrid, target_cm)) : target_graph_index
        active_routing_cache = routing_cache === nothing ?
            GrowthRoutingCache() : routing_cache
        path_ids = _growth_shortest_path_astar_compact!(
            route_workspace, graph, sgrid, domain, tree, segment_index,
            anchor, graph_index;
            candidate_radius_cm=candidate_radius_cm,
            max_anchor_gap_cm=max_anchor_gap_cm,
            collision_state=collision_state,
            routing_cache=active_routing_cache,
            allow_route_failure_cache=true,
            external_collision_obstacles=external_collision_obstacles,
            additional_edge_clearance=additional_edge_clearance)
        isempty(path_ids) && return reject((
            reason=:route_empty,
            anchor=anchor,
            target_cm=target_cm,
            candidate_radius_cm=candidate_radius_cm,
        ))
        raw = SVector{3, Float64}[graph.points[index] for index in path_ids]
        prepared = _prepare_branch_path(raw, domain;
            max_nodes=max_path_nodes,
            smooth_passes=smooth_passes,
            spline_density=spline_density)
        prepared = _planned_domain_admissible_prefix_trim(
            domain, anchor.point, prepared, max_segment_length_cm)
        if exact_target
            _snap_growth_path_terminal!(
                prepared, anchor.point, target_cm, domain,
                max_terminal_snap_cm) === :rejected && return reject((
                    reason=:terminal_snap_rejected,
                    anchor=anchor,
                    target_cm=target_cm,
                ))
        end
        prepared
    end
    path_points = _remove_degenerate_path_edges(anchor.point, path_points)
    isempty(path_points) && return reject((
        reason=:degenerate_path,
        anchor=anchor,
        target_cm=target_cm,
    ))
    exact_target &&
        norm(last(path_points) - target_cm) > DEGENERATE_SEGMENT_LENGTH_CM &&
        return reject((
            reason=:inexact_terminal,
            target_error_cm=norm(last(path_points) - target_cm),
        ))
    commit_domain_audit = _planned_commit_path_domain_audit(
        domain, anchor.point, path_points, max_segment_length_cm)
    commit_domain_audit.valid || return reject((
        reason=:outside_domain_at_commit_resolution,
        invalid_edge=commit_domain_audit.invalid_edge,
        edge_start=commit_domain_audit.edge_start,
        edge_stop=commit_domain_audit.edge_stop,
        max_segment_length_cm=max_segment_length_cm,
    ))
    collisions = _growth_path_compact_collisions(
        tree, anchor, path_points;
        candidate_radius_cm=candidate_radius_cm,
        segment_index=segment_index,
        obstacle_radii_cm=collision_state.obstacle_radii_cm,
        maximum_obstacle_radius_cm=
            collision_state.maximum_obstacle_radius_cm,
        maximum_xcat_radius_cm=collision_state.maximum_xcat_radius_cm,
        obstacle_radii_validated=true)
    isempty(collisions) || return reject((
        reason=:compact_collision,
        collisions=collisions,
        anchor=anchor,
        target_cm=target_cm,
        candidate_radius_cm=candidate_radius_cm,
    ))
    external_collisions = _growth_path_external_tree_collisions(
        anchor.point, path_points, candidate_radius_cm,
        external_collision_obstacles)
    isempty(external_collisions) || return reject((
        reason=:cross_network_collision,
        collisions=external_collisions,
        anchor=anchor,
        target_cm=target_cm,
        candidate_radius_cm=candidate_radius_cm,
    ))
    previous = anchor.point
    for point in path_points
        additional_edge_clearance(previous, point) || return reject((
            reason=:outlet_access_collision,
            edge_start=previous,
            edge_stop=point,
            candidate_radius_cm=candidate_radius_cm,
        ))
        previous = point
    end
    _growth_path_has_self_clearance(
        anchor.point, path_points, candidate_radius_cm) || return reject((
            reason=:self_clearance,
            anchor=anchor,
            target_cm=target_cm,
            candidate_radius_cm=candidate_radius_cm,
        ))
    diagnostic_ref === nothing || (diagnostic_ref[] = (reason=:ready,))
    return path_points
end

@inline function _planned_terminal_connector_limit_cm(
        domain::VoxelShellDomain, max_terminal_snap_cm::Float64)
    connector_limit_cm = isfinite(max_terminal_snap_cm) ?
        max_terminal_snap_cm : 2.0 * maximum(domain.spacing_cm)
    connector_limit_cm >= 0.0 || error(
        "terminal connector limit must be nonnegative")
    return connector_limit_cm
end

function _planned_terminal_graph_candidate_indices(
        graph::DomainGraph,
        sgrid::GraphSpatialGrid,
        domain::VoxelShellDomain,
        target_cm::SVector{3, Float64},
        connector_limit_cm::Float64)
    candidate_indices = Int[]
    point_ids = graph.voxel_index_map
    if point_ids === nothing
        candidate_count = min(length(graph.points), 64)
        while candidate_count > 0
            nearest = _exact_k_nearest_point_indices(
                sgrid.points, sgrid.grid, target_cm, candidate_count)
            empty!(candidate_indices)
            append!(candidate_indices, nearest)
            candidate_count == length(graph.points) && break
            maximum(norm(graph.points[index] - target_cm)
                    for index in nearest) > connector_limit_cm && break
            candidate_count = min(length(graph.points), 2 * candidate_count)
        end
    else
        size(point_ids) == size(domain.mask) || error(
            "planned terminal route graph and domain dimensions differ")
        ci, cj, ck = _point_to_voxel_index(
            domain.origin_cm, domain.spacing_cm,
            size(domain.mask), target_cm)
        search_ring = max(1, ceil(Int,
            connector_limit_cm / minimum(domain.spacing_cm)) + 1)
        for k in max(1, ck - search_ring):min(size(point_ids, 3), ck + search_ring),
                j in max(1, cj - search_ring):min(size(point_ids, 2), cj + search_ring),
                i in max(1, ci - search_ring):min(size(point_ids, 1), ci + search_ring)
            graph_index = Int(point_ids[i, j, k])
            graph_index > 0 && push!(candidate_indices, graph_index)
        end
    end
    unique!(candidate_indices)
    filter!(graph_index ->
        norm(graph.points[graph_index] - target_cm) <=
            connector_limit_cm * (1.0 + 1.0e-12), candidate_indices)
    sort!(candidate_indices; by=graph_index -> (
        norm(graph.points[graph_index] - target_cm), graph_index))
    return candidate_indices
end

function _planned_terminal_graph_goals(
        tree::GrowthTree,
        segment_index::SegmentSpatialIndex,
        collision_state::GrowthCollisionState,
        graph::DomainGraph,
        sgrid::GraphSpatialGrid,
        domain::VoxelShellDomain,
        target_cm::SVector{3, Float64},
        candidate_radius_cm::Float64,
        max_terminal_snap_cm::Float64;
        external_collision_obstacles=(),
        additional_edge_clearance=(edge_start, edge_stop) -> true)
    connector_limit_cm = _planned_terminal_connector_limit_cm(
        domain, max_terminal_snap_cm)
    candidate_indices = _planned_terminal_graph_candidate_indices(
        graph, sgrid, domain, target_cm, connector_limit_cm)
    goals = Tuple{Float64, Int}[]
    connector_paths = Dict{Int, Vector{SVector{3, Float64}}}()
    obstacle_radii_cm = collision_state.obstacle_radii_cm
    maximum_obstacle_radius_cm = collision_state.maximum_obstacle_radius_cm
    for graph_index in candidate_indices
        graph_point = graph.points[graph_index]
        connector_length_cm = norm(target_cm - graph_point)
        connector_length_cm <= connector_limit_cm * (1.0 + 1.0e-12) ||
            continue
        if connector_length_cm > DEGENERATE_SEGMENT_LENGTH_CM
            _segment_stays_in_domain(
                domain, graph_point, target_cm) || continue
            additional_edge_clearance(graph_point, target_cm) || continue
            _growth_graph_edge_has_compact_clearance(
                tree, graph_point, target_cm, candidate_radius_cm,
                obstacle_radii_cm, maximum_obstacle_radius_cm;
                segment_index=segment_index) || continue
        else
            additional_edge_clearance(graph_point, graph_point) || continue
            _growth_graph_edge_has_compact_clearance(
                tree, graph_point, graph_point, candidate_radius_cm,
                obstacle_radii_cm, maximum_obstacle_radius_cm;
                segment_index=segment_index) || continue
        end
        isempty(_growth_point_external_tree_collisions(
            target_cm, candidate_radius_cm,
            external_collision_obstacles)) || continue
        connector_length_cm <= DEGENERATE_SEGMENT_LENGTH_CM ||
            isempty(_growth_path_external_tree_collisions(
                graph_point, SVector{3, Float64}[target_cm],
                candidate_radius_cm, external_collision_obstacles)) || continue
        push!(goals, (connector_length_cm, graph_index))
        connector_paths[graph_index] = SVector{3, Float64}[target_cm]
    end
    sort!(goals; by=goal -> (goal[1], goal[2]))
    return (
        indices=[goal[2] for goal in goals],
        connector_costs_cm=[goal[1] for goal in goals],
        connector_paths=connector_paths,
        refinement=false,
        refinement_diagnostic=nothing,
    )
end

"""
Return the deterministic coarse-edge transitions required for a conforming
interface with a closed terminal-refinement ball.

A coarse edge can intersect the refinement ball even when neither endpoint is
inside it. Restricting portals to in-ball vertices therefore does not preserve
connectivity under local mesh refinement. For every intersecting edge, expose
one boundary transition for each endpoint outside the ball. The associated
partial coarse edge is subsequently screened and revalidated exactly like all
other candidate construction edges.
"""
function _planned_terminal_edge_transitions(
        graph::DomainGraph,
        target_cm::SVector{3, Float64},
        connector_limit_cm::Float64)
    connector_limit_cm >= 0.0 || error(
        "terminal transition radius must be nonnegative")
    radius2 = connector_limit_cm^2
    tolerance2 = 128.0 * eps(Float64) * max(radius2, 1.0)
    transitions = NamedTuple{
        (:graph_index, :other_graph_index, :point),
        Tuple{Int, Int, SVector{3, Float64}}}[]
    crossing_edges = 0
    for first_graph_index in eachindex(graph.points)
        first_point = graph.points[first_graph_index]
        first_offset = first_point - target_cm
        first_distance2 = sum(abs2, first_offset)
        for second_graph_index in graph.neighbors[first_graph_index]
            first_graph_index < second_graph_index || continue
            second_point = graph.points[second_graph_index]
            second_offset = second_point - target_cm
            second_distance2 = sum(abs2, second_offset)
            first_outside = first_distance2 > radius2 + tolerance2
            second_outside = second_distance2 > radius2 + tolerance2
            (!first_outside && !second_outside) && continue

            direction = second_point - first_point
            direction2 = sum(abs2, direction)
            direction2 > DEGENERATE_SEGMENT_LENGTH2_CM || continue
            offset_dot_direction = dot(first_offset, direction)
            closest_parameter = clamp(
                -offset_dot_direction / direction2, 0.0, 1.0)
            closest_point = first_point + closest_parameter * direction
            sum(abs2, closest_point - target_cm) <=
                radius2 + tolerance2 || continue

            discriminant = offset_dot_direction^2 - direction2 *
                (first_distance2 - radius2)
            discriminant >= -tolerance2 * direction2 || continue
            root = sqrt(max(discriminant, 0.0))
            lower_parameter = clamp(
                (-offset_dot_direction - root) / direction2, 0.0, 1.0)
            upper_parameter = clamp(
                (-offset_dot_direction + root) / direction2, 0.0, 1.0)
            crossing_edges += 1
            if first_outside
                push!(transitions, (
                    graph_index=first_graph_index,
                    other_graph_index=second_graph_index,
                    point=first_point + lower_parameter * direction,
                ))
            end
            if second_outside
                push!(transitions, (
                    graph_index=second_graph_index,
                    other_graph_index=first_graph_index,
                    point=first_point + upper_parameter * direction,
                ))
            end
        end
    end
    sort!(transitions; by=transition -> (
        transition.graph_index,
        transition.other_graph_index,
        transition.point[1], transition.point[2], transition.point[3]))
    return transitions, crossing_edges
end

function _planned_terminal_escape_spacings(
        candidate_radius_cm::Float64,
        refinement_ball_radius_cm::Float64)
    candidate_radius_cm > 0.0 || error(
        "terminal escape grid requires a positive candidate radius")
    refinement_ball_radius_cm > 0.0 || error(
        "terminal escape grid requires a positive refinement radius")
    finest_spacing_cm = max(
        2.0 * candidate_radius_cm,
        2.0 * DEGENERATE_SEGMENT_LENGTH_CM)
    finest_spacing_cm >= refinement_ball_radius_cm &&
        return Float64[refinement_ball_radius_cm]
    spacings_cm = Float64[finest_spacing_cm]
    while 2.0 * last(spacings_cm) <
            refinement_ball_radius_cm * (1.0 - 1.0e-12)
        push!(spacings_cm, 2.0 * last(spacings_cm))
        length(spacings_cm) <= 64 || error(
            "terminal escape grid exceeded its finite dyadic level bound")
    end
    return spacings_cm
end

"""
Construct an exact stride-1 terminal connector inside the voxel closure of the
closed coarse terminal neighborhood.

The global route graph remains streamed and coarse. Only after its direct
terminal connectors fail do we enumerate base-resolution myocardial voxels
whose cells intersect the configured connector ball. All local 26-neighbor
edges, portal links, and exact-target links retain the same domain, outlet, and
finite-radius capsule predicates. Local and external capsule broad phases are
GPU-batched; conservative device negatives may certify an edge, while device
positives fall back to the CPU and the selected path is revalidated again by
serial precommit.
"""
function _planned_refined_terminal_graph_goals(
        tree::GrowthTree,
        segment_index::SegmentSpatialIndex,
        collision_state::GrowthCollisionState,
        graph::DomainGraph,
        sgrid::GraphSpatialGrid,
        domain::VoxelShellDomain,
        target_cm::SVector{3, Float64},
        candidate_radius_cm::Float64,
        max_terminal_snap_cm::Float64;
        external_collision_obstacles=(),
        additional_edge_clearance=(edge_start, edge_stop) -> true,
        routing_cache::Union{Nothing, GrowthRoutingCache}=nothing,
        refinement_cache::Union{Nothing, Base.RefValue{Any}}=nothing)
    if refinement_cache !== nothing && refinement_cache[] !== nothing
        return refinement_cache[]
    end
    cache = routing_cache === nothing ? GrowthRoutingCache() : routing_cache
    connector_limit_cm = _planned_terminal_connector_limit_cm(
        domain, max_terminal_snap_cm)
    vertex_portal_graph_indices = _planned_terminal_graph_candidate_indices(
        graph, sgrid, domain, target_cm, connector_limit_cm)
    interface_scan_started_at = time_ns()
    edge_transitions, crossing_edge_count =
        _planned_terminal_edge_transitions(
            graph, target_cm, connector_limit_cm)
    interface_scan_nanoseconds = time_ns() - interface_scan_started_at
    empty_result(reason; kwargs...) = (
        indices=Int[],
        connector_costs_cm=Float64[],
        connector_paths=Dict{Int, Vector{SVector{3, Float64}}}(),
        refinement=true,
        refinement_diagnostic=(; reason=reason, kwargs...),
    )
    if isempty(vertex_portal_graph_indices) && isempty(edge_transitions)
        result = empty_result(:no_coarse_interface,
            coarse_vertex_portals=0,
            crossing_graph_edges=0,
            edge_transition_portals=0,
            interface_scan_seconds=interface_scan_nanoseconds / 1.0e9)
        refinement_cache === nothing || (refinement_cache[] = result)
        return result
    end

    # The target itself must be an admissible lumen point. A nonzero connector
    # would include this endpoint, but the explicit point predicate also covers
    # the exact-target-is-a-voxel-center case with no final edge.
    target_clear = additional_edge_clearance(target_cm, target_cm) &&
        _growth_graph_edge_has_compact_clearance(
            tree, target_cm, target_cm, candidate_radius_cm,
            collision_state.obstacle_radii_cm,
            collision_state.maximum_obstacle_radius_cm;
            segment_index=segment_index) &&
        isempty(_growth_point_external_tree_collisions(
            target_cm, candidate_radius_cm,
            external_collision_obstacles))
    if !target_clear
        result = empty_result(:target_point_blocked)
        refinement_cache === nothing || (refinement_cache[] = result)
        return result
    end

    spacing = domain.spacing_cm
    half_spacing = 0.5 .* spacing
    half_voxel_diagonal_cm = norm(half_spacing)
    refinement_radius_cm = connector_limit_cm + half_voxel_diagonal_cm
    dims = size(domain.mask)
    bounds = ntuple(3) do axis
        lower = max(1, floor(Int,
            (target_cm[axis] - refinement_radius_cm -
             domain.origin_cm[axis]) / spacing[axis]) + 1)
        upper = min(dims[axis], floor(Int,
            (target_cm[axis] + refinement_radius_cm -
             domain.origin_cm[axis]) / spacing[axis]) + 1)
        lower:upper
    end
    local_points = SVector{3, Float64}[]
    voxel_to_local = Dict{NTuple{3, Int}, Int}()
    for k in bounds[3], j in bounds[2], i in bounds[1]
        domain.mask[i, j, k] || continue
        point = voxel_center_cm(domain, i, j, k)
        # Exact sphere/AABB intersection: retain precisely the stride-1 cells
        # whose closed voxel intersects B(target, connector_limit). Their
        # centers can be at most half a voxel diagonal outside that ball, which
        # is the declared discretization envelope rather than a larger snap.
        point_to_cell = max.(abs.(point - target_cm) .- half_spacing, 0.0)
        sum(abs2, point_to_cell) <=
            connector_limit_cm^2 * (1.0 + 2.0e-12) || continue
        push!(local_points, point)
        voxel_to_local[(i, j, k)] = length(local_points)
    end
    fine_node_count = length(local_points)
    if fine_node_count == 0
        result = empty_result(:no_local_domain_voxels,
            refinement_radius_cm=refinement_radius_cm)
        refinement_cache === nothing || (refinement_cache[] = result)
        return result
    end

    coordinate_tolerance_cm = max(
        1.0e-10, minimum(spacing) * 1.0e-9)
    portal_local_indices = Dict{Int, Int}()
    fine_link_nodes = Int[]
    for graph_index in vertex_portal_graph_indices
        point = graph.points[graph_index]
        voxel = ntuple(axis -> round(Int,
            (point[axis] - domain.origin_cm[axis]) / spacing[axis] + 0.5), 3)
        local_index = get(voxel_to_local, voxel, 0)
        if local_index > 0 &&
                norm(local_points[local_index] - point) <=
                    coordinate_tolerance_cm
            portal_local_indices[graph_index] = local_index
        else
            push!(local_points, point)
            local_index = length(local_points)
            portal_local_indices[graph_index] = local_index
            push!(fine_link_nodes, local_index)
        end
    end

    edge_pairs = Tuple{Int, Int}[]
    function diagonal_has_clearance(i::Int, j::Int, k::Int,
                                    dx::Int, dy::Int, dz::Int)
        if dx != 0 && dy != 0
            domain.mask[i + dx, j, k] && domain.mask[i, j + dy, k] ||
                return false
        end
        if dx != 0 && dz != 0
            domain.mask[i + dx, j, k] && domain.mask[i, j, k + dz] ||
                return false
        end
        if dy != 0 && dz != 0
            domain.mask[i, j + dy, k] && domain.mask[i, j, k + dz] ||
                return false
        end
        if dx != 0 && dy != 0 && dz != 0
            domain.mask[i + dx, j + dy, k] &&
                domain.mask[i + dx, j, k + dz] &&
                domain.mask[i, j + dy, k + dz] || return false
        end
        return true
    end
    for voxel in sort!(collect(keys(voxel_to_local)))
        i, j, k = voxel
        local_index = voxel_to_local[voxel]
        for dz in -1:1, dy in -1:1, dx in -1:1
            dx == 0 && dy == 0 && dz == 0 && continue
            neighbor = get(voxel_to_local, (i + dx, j + dy, k + dz), 0)
            neighbor > local_index || continue
            diagonal_has_clearance(i, j, k, dx, dy, dz) || continue
            push!(edge_pairs, (local_index, neighbor))
        end
    end

    # A conforming coarse/fine interface includes every coarse graph edge that
    # intersects the closed refinement ball. The outside endpoint remains the
    # A* goal; its connector begins with the exact partial coarse edge to the
    # boundary transition, then continues only through stride-1 domain cells.
    for transition in edge_transitions
        graph_index = transition.graph_index
        graph_local_index = get(portal_local_indices, graph_index, 0)
        if graph_local_index == 0
            push!(local_points, graph.points[graph_index])
            graph_local_index = length(local_points)
            portal_local_indices[graph_index] = graph_local_index
        end
        push!(local_points, transition.point)
        transition_local_index = length(local_points)
        push!(fine_link_nodes, transition_local_index)
        if norm(local_points[graph_local_index] - transition.point) >
                DEGENERATE_SEGMENT_LENGTH_CM
            push!(edge_pairs, (
                min(graph_local_index, transition_local_index),
                max(graph_local_index, transition_local_index)))
        end
    end

    local_link_limit_cm = 2.0 * maximum(spacing)
    target_local_index = findfirst(point ->
        norm(point - target_cm) <= DEGENERATE_SEGMENT_LENGTH_CM,
        local_points)
    if target_local_index === nothing
        push!(local_points, target_cm)
        target_local_index = length(local_points)
    else
        target_local_index = Int(target_local_index)
    end
    interface_link_nodes = copy(fine_link_nodes)

    # Terminal radii and paired exchange gaps can be far below the myocardial
    # voxel spacing. A legal exact endpoint may then have no clear chord to a
    # voxel center even though a curved route exists around the paired capsule.
    # Resolve this scale separation with a deterministic nested Cartesian grid.
    # Its finest 26-neighbor lattice spacing is one terminal diameter; spacing
    # doubles by level, and the [-4,4]^3 cubes provide a two-cell overlap across
    # adjacent levels while sharing boundary nodes exactly. The last level
    # covers the already configured refinement ball. This is an
    # implicit octree-like transition, not a larger biological search radius,
    # and every edge retains the exact predicates below.
    escape_spacings_cm = _planned_terminal_escape_spacings(
        candidate_radius_cm, connector_limit_cm)
    finest_escape_spacing_cm = first(escape_spacings_cm)
    escape_nodes_by_key = Dict{NTuple{3, Int}, Int}(
        (0, 0, 0) => target_local_index)
    escape_node_count = 0
    escape_edge_count_before = length(edge_pairs)
    for (level_index, spacing_cm) in enumerate(escape_spacings_cm)
        scale = 1 << (level_index - 1)
        level_nodes = Dict{NTuple{3, Int}, Int}()
        for dz in -4:4, dy in -4:4, dx in -4:4
            key = (dx * scale, dy * scale, dz * scale)
            point = target_cm + finest_escape_spacing_cm *
                SVector{3, Float64}(key)
            norm(point - target_cm) <=
                connector_limit_cm * (1.0 + 1.0e-12) || continue
            point_in_domain(domain, point) || continue
            node = get(escape_nodes_by_key, key, 0)
            if node == 0
                push!(local_points, point)
                node = length(local_points)
                escape_nodes_by_key[key] = node
                push!(fine_link_nodes, node)
                escape_node_count += 1
            end
            level_nodes[key] = node
        end
        for (key, node) in sort!(collect(level_nodes); by=first)
            for dz in -1:1, dy in -1:1, dx in -1:1
                dx == 0 && dy == 0 && dz == 0 && continue
                neighbor_key = (
                    key[1] + dx * scale,
                    key[2] + dy * scale,
                    key[3] + dz * scale)
                neighbor = get(level_nodes, neighbor_key, 0)
                neighbor > node || continue
                push!(edge_pairs, (node, neighbor))
            end
        end
    end
    escape_edge_count = length(edge_pairs) - escape_edge_count_before

    # Non-voxel coarse-edge transitions and off-center coarse vertices are
    # members of the same local conforming complex as the escape grid. Linking
    # both only through myocardial voxel centers can create an artificial cut:
    # two admissible local vertices may be micrometres apart while their shared
    # 400-µm-scale center lies across a vessel capsule. Propose every nearby
    # interface/escape chord, then retain only the chords that pass the same
    # exact domain, reserved-outlet, and capsule predicates as all other edges.
    # This closes a discretization gap without weakening physical clearance.
    escape_interface_edge_count_before = length(edge_pairs)
    escape_local_indices = sort!(unique!(collect(values(
        escape_nodes_by_key))))
    for interface_node in interface_link_nodes
        for escape_node in escape_local_indices
            interface_node == escape_node && continue
            distance_cm = norm(local_points[interface_node] -
                               local_points[escape_node])
            DEGENERATE_SEGMENT_LENGTH_CM < distance_cm <=
                local_link_limit_cm * (1.0 + 1.0e-12) || continue
            push!(edge_pairs, (min(interface_node, escape_node),
                               max(interface_node, escape_node)))
        end
    end
    escape_interface_edge_count =
        length(edge_pairs) - escape_interface_edge_count_before

    push!(fine_link_nodes, target_local_index)
    sort!(fine_link_nodes)
    unique!(fine_link_nodes)
    for fine_link_node in fine_link_nodes
        portal = local_points[fine_link_node]
        for fine_index in 1:fine_node_count
            fine_link_node == fine_index && continue
            distance_cm = norm(local_points[fine_index] - portal)
            DEGENERATE_SEGMENT_LENGTH_CM < distance_cm <=
                local_link_limit_cm * (1.0 + 1.0e-12) || continue
            push!(edge_pairs, (min(fine_link_node, fine_index),
                               max(fine_link_node, fine_index)))
        end
    end
    sort!(edge_pairs)
    unique!(edge_pairs)
    target_candidate_edge_count = count(edge_pairs) do pair
        pair[1] == target_local_index || pair[2] == target_local_index
    end

    admissible_pairs = Tuple{Int, Int}[]
    for (first_node, second_node) in edge_pairs
        edge_start = local_points[first_node]
        edge_stop = local_points[second_node]
        _segment_stays_in_domain(domain, edge_start, edge_stop) || continue
        additional_edge_clearance(edge_start, edge_stop) || continue
        push!(admissible_pairs, (first_node, second_node))
    end
    edge_starts = SVector{3, Float64}[
        local_points[first_node] for (first_node, _) in admissible_pairs]
    edge_stops = SVector{3, Float64}[
        local_points[second_node] for (_, second_node) in admissible_pairs]
    gpu_pairs_before = cache.gpu_screen_pairs
    local_gpu_maybe = _growth_gpu_route_edge_screen!(
        cache, collision_state, segment_index,
        edge_starts, edge_stops, candidate_radius_cm,
        collision_state.maximum_obstacle_radius_cm)
    external_gpu_maybe = _growth_gpu_external_route_edge_screen!(
        cache, edge_starts, edge_stops, candidate_radius_cm,
        external_collision_obstacles)
    gpu_maybe = _combine_growth_gpu_route_screens(
        local_gpu_maybe, external_gpu_maybe)

    neighbors = [Int[] for _ in eachindex(local_points)]
    costs = [Float64[] for _ in eachindex(local_points)]
    clear_edge_count = 0
    target_clear_edge_count = 0
    for edge_position in eachindex(admissible_pairs)
        first_node, second_node = admissible_pairs[edge_position]
        clear = if gpu_maybe === nothing
            _growth_route_edge_is_clear_cpu!(
                cache, tree, segment_index,
                edge_starts[edge_position], edge_stops[edge_position],
                candidate_radius_cm,
                collision_state.obstacle_radii_cm,
                collision_state.maximum_obstacle_radius_cm,
                external_collision_obstacles)
        elseif gpu_maybe[edge_position]
            cpu_clear = _growth_route_edge_is_clear_cpu!(
                cache, tree, segment_index,
                edge_starts[edge_position], edge_stops[edge_position],
                candidate_radius_cm,
                collision_state.obstacle_radii_cm,
                collision_state.maximum_obstacle_radius_cm,
                external_collision_obstacles)
            !cpu_clear && (cache.gpu_confirmed_edges += 1)
            cpu_clear
        else
            cache.gpu_certified_edges += 1
            true
        end
        clear || continue
        distance_cm = norm(
            local_points[first_node] - local_points[second_node])
        push!(neighbors[first_node], second_node)
        push!(costs[first_node], distance_cm)
        push!(neighbors[second_node], first_node)
        push!(costs[second_node], distance_cm)
        clear_edge_count += 1
        (first_node == target_local_index ||
            second_node == target_local_index) &&
            (target_clear_edge_count += 1)
    end
    for node in eachindex(neighbors)
        order = sortperm(neighbors[node])
        neighbors[node] = neighbors[node][order]
        costs[node] = costs[node][order]
    end

    distance = fill(Inf, length(local_points))
    previous = zeros(Int, length(local_points))
    distance[target_local_index] = 0.0
    heap = Tuple{Float64, Int}[(0.0, target_local_index)]
    while !isempty(heap)
        current_distance, node = _heap_pop!(heap)
        current_distance > distance[node] && continue
        for (neighbor, edge_cost) in zip(neighbors[node], costs[node])
            alternate = current_distance + edge_cost
            if isfinite(distance[neighbor])
                tolerance_cm = 64.0 * eps(Float64) *
                    max(alternate, distance[neighbor], 1.0)
                better = alternate < distance[neighbor] - tolerance_cm
                tied = abs(alternate - distance[neighbor]) <= tolerance_cm &&
                    (previous[neighbor] == 0 || node < previous[neighbor])
            else
                better = true
                tied = false
            end
            (better || tied) || continue
            distance[neighbor] = alternate
            previous[neighbor] = node
            _heap_push!(heap, (alternate, neighbor))
        end
    end

    goals = Tuple{Float64, Int}[]
    connector_paths = Dict{Int, Vector{SVector{3, Float64}}}()
    interface_graph_indices = sort!(collect(keys(portal_local_indices)))
    for graph_index in interface_graph_indices
        local_index = portal_local_indices[graph_index]
        isfinite(distance[local_index]) || continue
        path = SVector{3, Float64}[]
        node = local_index
        while node != target_local_index
            node = previous[node]
            node != 0 || error(
                "local terminal predecessor chain ended before the target")
            push!(path, local_points[node])
        end
        isempty(path) && push!(path, target_cm)
        norm(last(path) - target_cm) <= DEGENERATE_SEGMENT_LENGTH_CM || error(
            "local terminal refinement did not end at the prescribed target")
        push!(goals, (distance[local_index], graph_index))
        connector_paths[graph_index] = path
    end
    sort!(goals; by=goal -> (goal[1], goal[2]))
    target_component_nodes = findall(isfinite, distance)
    target_component_fine_nodes = count(
        local_index -> local_index <= fine_node_count,
        target_component_nodes)
    interface_local_indices = sort!(unique!(Int[
        portal_local_indices[graph_index]
        for graph_index in interface_graph_indices]))
    target_component_interface_nodes = count(
        local_index -> isfinite(distance[local_index]),
        interface_local_indices)
    interface_clear_degree = sum(
        local_index -> length(neighbors[local_index]),
        interface_local_indices; init=0)
    closest_interface_gap_cm = isempty(interface_local_indices) ? Inf :
        minimum(norm(local_points[component_node] -
                     local_points[interface_node])
            for component_node in target_component_nodes
            for interface_node in interface_local_indices)
    diagnostic = (
        reason=isempty(goals) ? :no_refined_goals : :ready,
        connector_limit_cm=connector_limit_cm,
        refinement_radius_cm=refinement_radius_cm,
        fine_nodes=fine_node_count,
        total_nodes=length(local_points),
        coarse_portals=length(vertex_portal_graph_indices),
        coarse_vertex_portals=length(vertex_portal_graph_indices),
        crossing_graph_edges=crossing_edge_count,
        edge_transition_portals=length(edge_transitions),
        interface_graph_goals=length(interface_graph_indices),
        interface_scan_seconds=interface_scan_nanoseconds / 1.0e9,
        terminal_escape_stencil_neighbors=26,
        terminal_escape_level_count=length(escape_spacings_cm),
        terminal_escape_finest_spacing_cm=first(escape_spacings_cm),
        terminal_escape_coarsest_spacing_cm=last(escape_spacings_cm),
        terminal_escape_nodes=escape_node_count,
        terminal_escape_candidate_edges=escape_edge_count,
        escape_interface_candidate_edges=escape_interface_edge_count,
        candidate_edges=length(edge_pairs),
        target_candidate_edges=target_candidate_edge_count,
        domain_and_outlet_edges=length(admissible_pairs),
        clear_edges=clear_edge_count,
        target_clear_edges=target_clear_edge_count,
        target_component_nodes=length(target_component_nodes),
        target_component_fine_nodes=target_component_fine_nodes,
        target_component_interface_nodes=target_component_interface_nodes,
        interface_clear_degree=interface_clear_degree,
        closest_interface_gap_cm=closest_interface_gap_cm,
        refined_goals=length(goals),
        gpu_screen_pairs=cache.gpu_screen_pairs - gpu_pairs_before,
    )
    result = (
        indices=[goal[2] for goal in goals],
        connector_costs_cm=[goal[1] for goal in goals],
        connector_paths=connector_paths,
        refinement=true,
        refinement_diagnostic=diagnostic,
    )
    println("[planned-terminal-refinement] target=$(target_cm) " *
            "nodes=$(diagnostic.total_nodes) " *
            "candidate_edges=$(diagnostic.candidate_edges) " *
            "clear_edges=$(diagnostic.clear_edges) " *
            "portals=$(diagnostic.coarse_portals) " *
            "crossing_edges=$(diagnostic.crossing_graph_edges) " *
            "transition_portals=$(diagnostic.edge_transition_portals) " *
            "goals=$(diagnostic.refined_goals) " *
            "gpu_pairs=$(diagnostic.gpu_screen_pairs)")
    flush(stdout)
    refinement_cache === nothing || (refinement_cache[] = result)
    return result
end

function _planned_shortest_path_multi_goal_compact!(
        route_workspace::RouteWorkspace,
        graph::DomainGraph,
        source_graph_index::Int,
        goals::Vector{Int},
        goal_connector_costs_cm::Vector{Float64},
        target_cm::SVector{3, Float64},
        tree::GrowthTree,
        segment_index::SegmentSpatialIndex,
        collision_state::GrowthCollisionState,
        candidate_radius_cm::Float64;
        external_collision_obstacles=(),
        diagnostic_ref=nothing,
        additional_edge_clearance=(edge_start, edge_stop) -> true,
        routing_cache::Union{Nothing, GrowthRoutingCache}=nothing)
    report(detail) = begin
        diagnostic_ref === nothing || (diagnostic_ref[] = detail)
        nothing
    end
    if isempty(goals)
        report((reason=:no_goals, goal_count=0, blocked_edge_count=0,
                reroutes=0))
        return Int[]
    end
    cache = routing_cache === nothing ? GrowthRoutingCache() : routing_cache
    route_key = _growth_route_cache_key(
        :planned_multi_goal, Int[source_graph_index], goals,
        goal_connector_costs_cm, target_cm, candidate_radius_cm)
    if route_key in cache.failed_routes
        cache.failed_route_hits += 1
        report((reason=:cached_route_empty,
                goal_count=length(goals),
                blocked_edge_count=length(cache.blocked_edges),
                reroutes=cache.reroutes))
        return Int[]
    end
    cached_candidate = get(cache.successful_routes, route_key, nothing)
    while true
        cache_usable = cached_candidate !== nothing && all(
            _route_undirected_edge_key(
                cached_candidate[position], cached_candidate[position + 1]) ∉
                cache.blocked_edges
            for position in 1:(length(cached_candidate) - 1))
        path = if cache_usable
            cache.successful_route_hits += 1
            path_from_cache = copy(cached_candidate)
            cached_candidate = nothing
            path_from_cache
        else
            astar_started_at = time_ns()
            proposed = _shortest_path_astar_candidates!(
                route_workspace, graph,
                [source_graph_index], [0.0],
                goals, goal_connector_costs_cm, target_cm;
                forbidden_edges=cache.blocked_edges)
            cache.astar_nanoseconds += time_ns() - astar_started_at
            cache.astar_calls += 1
            proposed
        end
        if isempty(path)
            push!(cache.failed_routes, route_key)
            report((
                reason=:route_empty,
                goal_count=length(goals),
                blocked_edge_count=length(cache.blocked_edges),
                reroutes=cache.reroutes,
                cpu_clearance_checks=cache.cpu_clearance_checks,
                gpu_screen_pairs=cache.gpu_screen_pairs,
            ))
            return Int[]
        end
        edge_starts = SVector{3, Float64}[
            graph.points[path[position]]
            for position in 1:(length(path) - 1)]
        edge_stops = SVector{3, Float64}[
            graph.points[path[position + 1]]
            for position in 1:(length(path) - 1)]
        local_gpu_maybe = _growth_gpu_route_edge_screen!(
            cache, collision_state, segment_index,
            edge_starts, edge_stops,
            candidate_radius_cm,
            collision_state.maximum_obstacle_radius_cm)
        external_gpu_maybe = _growth_gpu_external_route_edge_screen!(
            cache, edge_starts, edge_stops, candidate_radius_cm,
            external_collision_obstacles)
        gpu_maybe = _combine_growth_gpu_route_screens(
            local_gpu_maybe, external_gpu_maybe)
        newly_blocked_edges = 0
        for edge_position in eachindex(edge_starts)
            clear = if gpu_maybe === nothing
                _growth_route_edge_is_clear_cpu!(
                    cache, tree, segment_index,
                    edge_starts[edge_position], edge_stops[edge_position],
                    candidate_radius_cm,
                    collision_state.obstacle_radii_cm,
                    collision_state.maximum_obstacle_radius_cm,
                    external_collision_obstacles)
            elseif gpu_maybe[edge_position]
                cpu_clear = _growth_route_edge_is_clear_cpu!(
                    cache, tree, segment_index,
                    edge_starts[edge_position], edge_stops[edge_position],
                    candidate_radius_cm,
                    collision_state.obstacle_radii_cm,
                    collision_state.maximum_obstacle_radius_cm,
                    external_collision_obstacles)
                !cpu_clear && (cache.gpu_confirmed_edges += 1)
                cpu_clear
            else
                # Complete, inflated local and external screens jointly certify
                # this routing edge. Serial exact precommit remains authority.
                cache.gpu_certified_edges += 1
                true
            end
            clear = clear && additional_edge_clearance(
                edge_starts[edge_position], edge_stops[edge_position])
            clear && continue
            edge = _route_undirected_edge_key(
                path[edge_position], path[edge_position + 1])
            edge in cache.blocked_edges && continue
            push!(cache.blocked_edges, edge)
            cache.newly_blocked_edges += 1
            newly_blocked_edges += 1
        end
        if newly_blocked_edges == 0
            cache.successful_routes[route_key] = copy(path)
            report((
                reason=:ready,
                goal_count=length(goals),
                blocked_edge_count=length(cache.blocked_edges),
                reroutes=cache.reroutes,
                cpu_clearance_checks=cache.cpu_clearance_checks,
                gpu_screen_pairs=cache.gpu_screen_pairs,
            ))
            return path
        end
        delete!(cache.successful_routes, route_key)
        cache.reroutes += 1
    end
end

"""
Route an exact terminal daughter prospectively from a proposed graph-node
bifurcation. The bifurcation is not yet part of `tree`, so every edge uses the
ordinary compact-capsule predicate without a junction exemption. Clearance
from the proposed parent and any sister daughter is checked separately before
the complete local bifurcation is committed.
"""
function _route_planned_terminal_from_graph_node(
        tree::GrowthTree,
        segment_index::SegmentSpatialIndex,
        collision_state::GrowthCollisionState,
        graph::DomainGraph,
        sgrid::GraphSpatialGrid,
        route_workspace::RouteWorkspace,
        domain::VoxelShellDomain,
        source_graph_index::Int,
        target_graph_index::Int,
        target_cm::SVector{3, Float64},
        candidate_radius_cm::Float64;
        max_terminal_snap_cm::Float64=Inf,
        max_path_nodes::Int=64,
        max_segment_length_cm::Float64=0.05,
        smooth_passes::Int=0,
        spline_density::Int=1,
        external_collision_obstacles=(),
        additional_edge_clearance=(edge_start, edge_stop) -> true,
        routing_cache::Union{Nothing, GrowthRoutingCache}=nothing,
        refinement_cache::Union{Nothing, Base.RefValue{Any}}=nothing,
        diagnostic_ref=nothing)
    reject(reason) = begin
        diagnostic_ref === nothing || (diagnostic_ref[] = reason)
        nothing
    end
    checkbounds(graph.points, source_graph_index)
    checkbounds(graph.points, target_graph_index)
    source_cm = graph.points[source_graph_index]
    obstacle_radii_cm = collision_state.obstacle_radii_cm
    maximum_obstacle_radius_cm = collision_state.maximum_obstacle_radius_cm
    direct = norm(target_cm - source_cm) > DEGENERATE_SEGMENT_LENGTH_CM &&
        _segment_stays_in_domain(domain, source_cm, target_cm) &&
        additional_edge_clearance(source_cm, target_cm) &&
        _growth_graph_edge_has_compact_clearance(
            tree, source_cm, target_cm, candidate_radius_cm,
            obstacle_radii_cm, maximum_obstacle_radius_cm;
            segment_index=segment_index) &&
        isempty(_growth_path_external_tree_collisions(
            source_cm, SVector{3, Float64}[target_cm],
            candidate_radius_cm, external_collision_obstacles))
    path_points = if direct
        SVector{3, Float64}[target_cm]
    else
        coarse_goals = _planned_terminal_graph_goals(
            tree, segment_index, collision_state,
            graph, sgrid, domain, target_cm,
            candidate_radius_cm, max_terminal_snap_cm;
            external_collision_obstacles=external_collision_obstacles,
            additional_edge_clearance=additional_edge_clearance)
        coarse_route_diagnostic = Ref{Any}(nothing)
        path_ids = _planned_shortest_path_multi_goal_compact!(
            route_workspace, graph, source_graph_index,
            coarse_goals.indices, coarse_goals.connector_costs_cm, target_cm,
            tree, segment_index, collision_state,
            candidate_radius_cm;
            external_collision_obstacles=external_collision_obstacles,
            diagnostic_ref=coarse_route_diagnostic,
            additional_edge_clearance=additional_edge_clearance,
            routing_cache=routing_cache)
        goals = coarse_goals
        refined_route_diagnostic = Ref{Any}(nothing)
        if isempty(path_ids)
            goals = _planned_refined_terminal_graph_goals(
                tree, segment_index, collision_state,
                graph, sgrid, domain, target_cm,
                candidate_radius_cm, max_terminal_snap_cm;
                external_collision_obstacles=external_collision_obstacles,
                additional_edge_clearance=additional_edge_clearance,
                routing_cache=routing_cache,
                refinement_cache=refinement_cache)
            if !isempty(goals.indices)
                path_ids = _planned_shortest_path_multi_goal_compact!(
                    route_workspace, graph, source_graph_index,
                    goals.indices, goals.connector_costs_cm, target_cm,
                    tree, segment_index, collision_state,
                    candidate_radius_cm;
                    external_collision_obstacles=external_collision_obstacles,
                    diagnostic_ref=refined_route_diagnostic,
                    additional_edge_clearance=additional_edge_clearance,
                    routing_cache=routing_cache)
            end
        end
        isempty(path_ids) && return reject((
            reason=:route_empty,
            source_graph_index=source_graph_index,
            coarse_goal_count=length(coarse_goals.indices),
            refined_goal_count=goals.refinement ? length(goals.indices) : 0,
            target_cm=target_cm,
            candidate_radius_cm=candidate_radius_cm,
            coarse_route_diagnostic=coarse_route_diagnostic[],
            refinement_diagnostic=goals.refinement_diagnostic,
            refined_route_diagnostic=refined_route_diagnostic[],
        ))
        selected_portal = last(path_ids)
        haskey(goals.connector_paths, selected_portal) || error(
            "planned terminal route ended at an unregistered connector portal")
        coarse_raw = SVector{3, Float64}[
            graph.points[index] for index in path_ids]
        prepared = _prepare_branch_path(coarse_raw, domain;
            max_nodes=max_path_nodes,
            smooth_passes=smooth_passes,
            spline_density=spline_density)
        prepared = _planned_domain_admissible_prefix_trim(
            domain, source_cm, prepared, max_segment_length_cm)
        append!(prepared, goals.connector_paths[selected_portal])
        prepared
    end
    path_points = _remove_degenerate_path_edges(source_cm, path_points)
    isempty(path_points) && return reject((
        reason=:degenerate_path,
        source_graph_index=source_graph_index,
        target_cm=target_cm,
    ))
    norm(last(path_points) - target_cm) <= DEGENERATE_SEGMENT_LENGTH_CM ||
        return reject((
            reason=:inexact_terminal,
            target_error_cm=norm(last(path_points) - target_cm),
        ))
    commit_domain_audit = _planned_commit_path_domain_audit(
        domain, source_cm, path_points, max_segment_length_cm)
    commit_domain_audit.valid || return reject((
        reason=:outside_domain_at_commit_resolution,
        invalid_edge=commit_domain_audit.invalid_edge,
        edge_start=commit_domain_audit.edge_start,
        edge_stop=commit_domain_audit.edge_stop,
        max_segment_length_cm=max_segment_length_cm,
    ))
    previous = source_cm
    for point in path_points
        _segment_stays_in_domain(domain, previous, point) || return reject((
            reason=:outside_domain,
            edge_start=previous,
            edge_stop=point,
        ))
        _growth_graph_edge_has_compact_clearance(
            tree, previous, point, candidate_radius_cm,
            obstacle_radii_cm, maximum_obstacle_radius_cm;
            segment_index=segment_index) || return reject((
                reason=:compact_collision,
                edge_start=previous,
                edge_stop=point,
            candidate_radius_cm=candidate_radius_cm,
        ))
        isempty(_growth_path_external_tree_collisions(
            previous, SVector{3, Float64}[point], candidate_radius_cm,
            external_collision_obstacles)) || return reject((
            reason=:cross_network_collision,
            edge_start=previous,
            edge_stop=point,
            candidate_radius_cm=candidate_radius_cm,
        ))
        additional_edge_clearance(previous, point) || return reject((
            reason=:outlet_access_collision,
            edge_start=previous,
            edge_stop=point,
            candidate_radius_cm=candidate_radius_cm,
        ))
        previous = point
    end
    _growth_path_has_self_clearance(
        source_cm, path_points, candidate_radius_cm) || return reject((
            reason=:self_clearance,
            source_graph_index=source_graph_index,
            target_cm=target_cm,
            candidate_radius_cm=candidate_radius_cm,
        ))
    diagnostic_ref === nothing || (diagnostic_ref[] = (
        reason=:ready,
        terminal_refinement=path_points !== nothing &&
            !direct && goals.refinement,
        refinement_diagnostic=direct ? nothing :
            goals.refinement_diagnostic,
    ))
    return path_points
end

"""
Return whether two finite-radius daughter centerlines that intentionally meet at
`junction_cm` separate into disjoint distal capsules. Only the connected lumen
at the shared junction is exempt; every other edge pair obeys radius-sum
clearance.
"""
function _planned_connected_paths_have_clearance(
        junction_cm::SVector{3, Float64},
        first_path::Vector{SVector{3, Float64}},
        first_radius_cm::Float64,
        second_path::Vector{SVector{3, Float64}},
        second_radius_cm::Float64;
        relative_tolerance::Float64=1.0e-9)
    isempty(first_path) && return false
    isempty(second_path) && return false
    isfinite(first_radius_cm) && first_radius_cm > 0.0 || return false
    isfinite(second_radius_cm) && second_radius_cm > 0.0 || return false
    clearance_cm = first_radius_cm + second_radius_cm
    _growth_direct_connected_edges_are_resolved(
        first_path[1], junction_cm, second_path[1], clearance_cm;
        relative_tolerance=relative_tolerance) || return false
    first_positions = vcat(SVector{3, Float64}[junction_cm], first_path)
    second_positions = vcat(SVector{3, Float64}[junction_cm], second_path)
    @inbounds for first_edge in 1:(length(first_positions) - 1)
        first_a = first_positions[first_edge]
        first_b = first_positions[first_edge + 1]
        for second_edge in 1:(length(second_positions) - 1)
            first_edge == 1 && second_edge == 1 && continue
            second_a = second_positions[second_edge]
            second_b = second_positions[second_edge + 1]
            _growth_segment_aabbs_may_collide(
                first_a, first_b, second_a, second_b,
                clearance_cm) || continue
            _distance_segment_segment_cm(
                first_a, first_b, second_a, second_b) >=
                    clearance_cm * (1.0 - relative_tolerance) || return false
        end
    end
    return true
end

function _planned_component_bounds(
        start_cm::SVector{3, Float64},
        path::Vector{SVector{3, Float64}}, radius_cm::Float64)
    isempty(path) && error("planned proposal component must not be empty")
    lo = start_cm
    hi = start_cm
    for point in path
        lo = min.(lo, point)
        hi = max.(hi, point)
    end
    padding = SVector(radius_cm, radius_cm, radius_cm)
    return (lo=lo - padding, hi=hi + padding)
end

function _planned_proposal_components(
        proposal::_PreparedPlannedProposal,
        terminal_diameter_cm::Float64)
    junction_cm = last(proposal.parent_path)
    components = [(
        start=proposal.task.anchor.point,
        path=proposal.parent_path,
        radius=0.5 * proposal.diameter_cm,
    )]
    for (_, terminal_path) in proposal.terminal_paths
        push!(components, (
            start=junction_cm,
            path=terminal_path,
            radius=0.5 * terminal_diameter_cm,
        ))
    end
    return components
end

function _planned_components_overlap(first, second;
                                     relative_tolerance::Float64=1.0e-9)
    first_positions = vcat(
        SVector{3, Float64}[first.start], first.path)
    second_positions = vcat(
        SVector{3, Float64}[second.start], second.path)
    clearance_cm = (first.radius + second.radius) *
        (1.0 - relative_tolerance)
    @inbounds for first_edge in 1:(length(first_positions) - 1)
        first_a = first_positions[first_edge]
        first_b = first_positions[first_edge + 1]
        for second_edge in 1:(length(second_positions) - 1)
            second_a = second_positions[second_edge]
            second_b = second_positions[second_edge + 1]
            _growth_segment_aabbs_may_collide(
                first_a, first_b, second_a, second_b,
                clearance_cm) || continue
            _distance_segment_segment_cm(
                first_a, first_b, second_a, second_b) <
                    clearance_cm && return true
        end
    end
    return false
end

"""
Build the exact conflict graph for one speculative snapshot.

An x-axis sweep rejects distant proposal pairs before variable-radius capsule
tests. The sweep changes only complexity, not the exact collision predicate.
"""
function _planned_proposal_conflict_matrix(
        proposals::Vector{_PreparedPlannedProposal},
        terminal_diameter_cm::Float64)
    proposal_count = length(proposals)
    conflicts = falses(proposal_count, proposal_count)
    proposal_count <= 1 && return conflicts
    components = [_planned_proposal_components(
        proposal, terminal_diameter_cm) for proposal in proposals]
    bounds = Vector{NamedTuple{(:lo, :hi), Tuple{
        SVector{3, Float64}, SVector{3, Float64}}}}(undef, proposal_count)
    for proposal in 1:proposal_count
        component_bounds = [_planned_component_bounds(
            component.start, component.path, component.radius)
            for component in components[proposal]]
        bounds[proposal] = (
            lo=reduce((a, b) -> min.(a, b),
                      (bound.lo for bound in component_bounds)),
            hi=reduce((a, b) -> max.(a, b),
                      (bound.hi for bound in component_bounds)),
        )
    end
    order = sort(collect(1:proposal_count); by=index ->
        (bounds[index].lo[1], index))
    for first_position in 1:(proposal_count - 1)
        first = order[first_position]
        first_bounds = bounds[first]
        for second_position in (first_position + 1):proposal_count
            second = order[second_position]
            second_bounds = bounds[second]
            second_bounds.lo[1] > first_bounds.hi[1] && break
            (second_bounds.lo[2] > first_bounds.hi[2] ||
             first_bounds.lo[2] > second_bounds.hi[2] ||
             second_bounds.lo[3] > first_bounds.hi[3] ||
             first_bounds.lo[3] > second_bounds.hi[3]) && continue
            if _growth_proposals_share_mutable_anchor(
                    proposals[first].task.anchor,
                    proposals[second].task.anchor) || any(
                    _planned_components_overlap(first_component,
                                                second_component)
                    for first_component in components[first]
                    for second_component in components[second])
                conflicts[first, second] = true
                conflicts[second, first] = true
            end
        end
    end
    return conflicts
end

function _planned_attached_path_is_still_admissible(
        tree::GrowthTree,
        segment_index::SegmentSpatialIndex,
        collision_state::GrowthCollisionState,
        domain::VoxelShellDomain,
        anchor::GrowthAnchor,
        path::Vector{SVector{3, Float64}},
        candidate_radius_cm::Float64,
        max_segment_length_cm::Float64;
        external_collision_obstacles=(),
        additional_edge_clearance=(edge_start, edge_stop) -> true)
    _growth_anchor_matches_tree(tree, anchor) || return false
    _anchor_accepts_binary_child(tree, anchor) || return false
    audit = _planned_commit_path_domain_audit(
        domain, anchor.point, path, max_segment_length_cm)
    audit.valid || return false
    isempty(_growth_path_compact_collisions(
        tree, anchor, path;
        candidate_radius_cm=candidate_radius_cm,
        segment_index=segment_index,
        obstacle_radii_cm=collision_state.obstacle_radii_cm,
        maximum_obstacle_radius_cm=
            collision_state.maximum_obstacle_radius_cm,
        maximum_xcat_radius_cm=collision_state.maximum_xcat_radius_cm,
        obstacle_radii_validated=true)) || return false
    isempty(_growth_path_external_tree_collisions(
        anchor.point, path, candidate_radius_cm,
        external_collision_obstacles)) || return false
    previous = anchor.point
    for point in path
        additional_edge_clearance(previous, point) || return false
        previous = point
    end
    return _growth_path_has_self_clearance(
        anchor.point, path, candidate_radius_cm)
end

function _planned_unattached_path_is_still_admissible(
        tree::GrowthTree,
        segment_index::SegmentSpatialIndex,
        collision_state::GrowthCollisionState,
        domain::VoxelShellDomain,
        start_cm::SVector{3, Float64},
        path::Vector{SVector{3, Float64}},
        candidate_radius_cm::Float64,
        max_segment_length_cm::Float64;
        external_collision_obstacles=(),
        additional_edge_clearance=(edge_start, edge_stop) -> true)
    audit = _planned_commit_path_domain_audit(
        domain, start_cm, path, max_segment_length_cm)
    audit.valid || return false
    previous = start_cm
    for point in path
        _growth_graph_edge_has_compact_clearance(
            tree, previous, point, candidate_radius_cm,
            collision_state.obstacle_radii_cm,
            collision_state.maximum_obstacle_radius_cm;
            segment_index=segment_index) || return false
        additional_edge_clearance(previous, point) || return false
        previous = point
    end
    isempty(_growth_path_external_tree_collisions(
        start_cm, path, candidate_radius_cm,
        external_collision_obstacles)) || return false
    return _growth_path_has_self_clearance(
        start_cm, path, candidate_radius_cm)
end

function _append_hierarchical_branch!(
        tree::GrowthTree,
        segment_index::SegmentSpatialIndex,
        collision_state::GrowthCollisionState,
        anchor::GrowthAnchor,
        path_points::Vector{SVector{3, Float64}},
        terminal_count::Int,
        diameter_cm::Float64;
        max_segment_length_cm::Float64,
        domain::VoxelShellDomain)
    terminal_count >= 1 || error(
        "hierarchical branch terminal count must be positive")
    isfinite(diameter_cm) && diameter_cm > 0.0 || error(
        "hierarchical branch diameter must be finite and positive")
    _growth_anchor_matches_tree(tree, anchor) || error(
        "hierarchical branch anchor became stale")
    _anchor_accepts_binary_child(tree, anchor) || error(
        "hierarchical branch would violate binary topology")
    commit_domain_audit = _planned_commit_path_domain_audit(
        domain, anchor.point, path_points, max_segment_length_cm)
    commit_domain_audit.valid || error(
        "hierarchical branch reached commit with an out-of-domain final " *
        "subsegment $(commit_domain_audit.invalid_edge)")
    old_segment_count = length(tree.segment_start)
    split_segment = anchor.segment
    attachment_vertex = _commit_growth_anchor!(tree, anchor)
    norm(tree.vertices[attachment_vertex] - anchor.point) <=
        DEGENERATE_SEGMENT_LENGTH_CM || error(
        "hierarchical committed anchor moved from its prospective point")
    points = commit_domain_audit.committed_points[2:end]
    isempty(points) && error("hierarchical branch path became degenerate")

    previous_vertex = attachment_vertex
    appended_predicted = Int[]
    for point in points
        push!(tree.vertices, point)
        vertex = length(tree.vertices)
        push!(tree.parent_vertex, previous_vertex)
        push!(tree.incoming_segment, length(tree.segment_start) + 1)
        push!(tree.children, Int[])
        push!(tree.subtree_terminal_count, terminal_count)
        push!(tree.segment_start, previous_vertex)
        push!(tree.segment_end, vertex)
        push!(tree.segment_diameter_cm, diameter_cm)
        push!(tree.segment_label, "planned_hierarchy")
        push!(tree.is_xcat, false)
        push!(tree.children[previous_vertex], vertex)
        push!(appended_predicted, length(tree.segment_start))
        previous_vertex = vertex
    end

    if split_segment != 0
        _refresh_segment_index_segment!(segment_index, tree, split_segment)
    end
    first_new_segment = old_segment_count + 1
    segment_index = update_segment_index!(
        segment_index, tree, first_new_segment)
    commit_info = (
        old_segment_count=old_segment_count,
        new_segment_count=length(tree.segment_start),
        diameter_changed_segments=Int[],
        endpoint_changed_segments=split_segment == 0 ? Int[] : [split_segment],
        appended_segments=collect(
            (old_segment_count + 1):length(tree.segment_start)),
    )
    _update_growth_collision_state!(
        collision_state, tree, commit_info;
        segment_index=segment_index)
    return (
        endpoint_vertex=previous_vertex,
        attachment_vertex=attachment_vertex,
        segment_index=segment_index,
        appended_segments=appended_predicted,
    )
end

function _increment_hierarchical_fixed_ancestors!(
        tree::GrowthTree, attachment_vertex::Int, terminal_count::Int)
    vertex = attachment_vertex
    while vertex != 0
        tree.subtree_terminal_count[vertex] += terminal_count
        vertex = tree.parent_vertex[vertex]
    end
    return tree
end

function _recompute_hierarchical_terminal_counts!(
        tree::GrowthTree;
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf)
    counts = zeros(Int, length(tree.vertices))
    function visit(vertex::Int)
        if isempty(tree.children[vertex])
            incoming = tree.incoming_segment[vertex]
            counts[vertex] = incoming != 0 && !tree.is_xcat[incoming] ? 1 : 0
            return counts[vertex]
        end
        counts[vertex] = sum(visit, tree.children[vertex]; init=0)
        return counts[vertex]
    end
    visit(tree.root_vertex)
    tree.subtree_terminal_count .= counts
    for segment in eachindex(tree.segment_start)
        tree.is_xcat[segment] && continue
        expected = murray_diameter_from_terminals(
            counts[tree.segment_end[segment]], tree.terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
        isapprox(tree.segment_diameter_cm[segment], expected;
            rtol=1.0e-11, atol=1.0e-14) || error(
            "prospective subtree count disagrees with final Murray diameter " *
            "on segment $(segment)")
        tree.segment_diameter_cm[segment] = expected
    end
    return counts[tree.root_vertex]
end

function _planned_source_label(segment_label::AbstractString)
    startswith(segment_label, "inferred_connector__") && return nothing
    return String(segment_label)
end

function _planned_graph_cache_matches(
        payload,
        graph_points_cm::Matrix{Float64},
        domain::VoxelShellDomain,
        graph_neighbors::Int,
        route_shell_balance_weight::Float64,
        ensure_six_face_connectivity::Bool,
        connectivity_block_size::Int)
    payload isa Dict{String, Any} || return false
    get(payload, "schema_version", 0) == 2 || return false
    get(payload, "graph_neighbors", 0) == graph_neighbors || return false
    get(payload, "route_shell_balance_weight", NaN) ==
        route_shell_balance_weight || return false
    get(payload, "ensure_six_face_connectivity", false) ==
        ensure_six_face_connectivity || return false
    get(payload, "connectivity_block_size", 0) ==
        connectivity_block_size || return false
    get(payload, "domain_origin_cm", nothing) == domain.origin_cm || return false
    get(payload, "domain_spacing_cm", nothing) == domain.spacing_cm || return false
    get(payload, "domain_mask", nothing) == domain.mask || return false
    graph = get(payload, "graph", nothing)
    graph isa DomainGraph || return false
    length(graph.points) >= size(graph_points_cm, 1) || return false
    @inbounds for index in axes(graph_points_cm, 1)
        point = graph.points[index]
        point[1] == graph_points_cm[index, 1] || return false
        point[2] == graph_points_cm[index, 2] || return false
        point[3] == graph_points_cm[index, 3] || return false
    end
    return true
end

function _load_or_build_planned_graph(
        graph_points_cm::Matrix{Float64},
        domain::VoxelShellDomain;
        graph_neighbors::Int,
        route_shell_balance_weight::Float64,
        ensure_six_face_connectivity::Bool=false,
        connectivity_block_size::Int=0,
        cache_path::Union{Nothing, AbstractString}=nothing)
    if cache_path !== nothing && isfile(cache_path)
        try
            payload = open(deserialize, cache_path)
            if _planned_graph_cache_matches(
                    payload, graph_points_cm, domain, graph_neighbors,
                    route_shell_balance_weight,
                    ensure_six_face_connectivity,
                    connectivity_block_size)
                println("[planned-hierarchy] loaded validated route graph cache " *
                        "$(cache_path)")
                flush(stdout)
                return payload["graph"]::DomainGraph
            end
            println("[planned-hierarchy] route graph cache contract mismatch; " *
                    "rebuilding $(cache_path)")
            flush(stdout)
        catch exception
            println(stderr,
                "[planned-hierarchy] route graph cache unreadable; rebuilding " *
                "$(cache_path): $(sprint(showerror, exception))")
            flush(stderr)
        end
    end
    graph = build_domain_graph(
        graph_points_cm, domain;
        k=graph_neighbors,
        shell_balance_weight=route_shell_balance_weight,
        ensure_six_face_connectivity=ensure_six_face_connectivity,
        connectivity_block_size=connectivity_block_size)
    if cache_path !== nothing
        mkpath(dirname(cache_path))
        temporary_path = cache_path * ".tmp"
        payload = Dict{String, Any}(
            "schema_version" => 2,
            "created_at" => string(Dates.now()),
            "graph_neighbors" => graph_neighbors,
            "route_shell_balance_weight" => route_shell_balance_weight,
            "ensure_six_face_connectivity" =>
                ensure_six_face_connectivity,
            "connectivity_block_size" => connectivity_block_size,
            "domain_origin_cm" => domain.origin_cm,
            "domain_spacing_cm" => domain.spacing_cm,
            "domain_mask" => copy(domain.mask),
            "graph" => graph,
        )
        open(temporary_path, "w") do io
            serialize(io, payload)
        end
        mv(temporary_path, cache_path; force=true)
        println("[planned-hierarchy] wrote validated route graph cache " *
                "$(cache_path)")
        flush(stdout)
    end
    return graph
end

function _prune_planned_hierarchy_checkpoints!(
        checkpoint_dir::AbstractString, keep_last::Int)
    keep_last <= 0 && return
    files = filter(readdir(checkpoint_dir)) do name
        startswith(name, "hierarchy_checkpoint_task") &&
            endswith(name, ".jls")
    end
    sort!(files)
    for name in first(files, max(length(files) - keep_last, 0))
        rm(joinpath(checkpoint_dir, name); force=true)
    end
    return nothing
end

function _planned_checkpoint_mask_fingerprint(mask)
    io = IOBuffer()
    serialize(io, mask)
    return bytes2hex(SHA.sha256(take!(io)))
end

function _planned_file_sha256(path::AbstractString)
    return bytes2hex(open(SHA.sha256, path))
end

"""
Write or validate the immutable checkpoint shard.

The prescribed outlets, domain identity, construction contract, and fixed-XCAT
reference do not change during growth. Persisting them once prevents every
interval checkpoint from duplicating O(N) plan data and the complete voxel
mask. A mismatch fails closed rather than replacing evidence in place.
"""
function _ensure_planned_hierarchy_static_checkpoint!(
        checkpoint_dir::AbstractString;
        fixed_reference,
        planned_frontier_points_cm::Matrix{Float64},
        domain::VoxelShellDomain,
        contract::NamedTuple)
    static_path = joinpath(checkpoint_dir, "hierarchy_static_contract.jls")
    expected = Dict{String, Any}(
        "schema_version" => 1,
        "checkpoint_scope" => "exact_planned_hierarchy_static_contract",
        "fixed_reference" => fixed_reference,
        "planned_frontier_points_cm" => planned_frontier_points_cm,
        "domain_origin_cm" => domain.origin_cm,
        "domain_spacing_cm" => domain.spacing_cm,
        "domain_mask_sha256" =>
            _planned_checkpoint_mask_fingerprint(domain.mask),
        "contract" => contract,
    )
    if isfile(static_path)
        observed = open(deserialize, static_path)
        observed == expected || error(
            "immutable hierarchy checkpoint contract does not match this run")
        return static_path, _planned_file_sha256(static_path)
    end
    temporary_path = static_path * ".tmp"
    open(temporary_path, "w") do io
        serialize(io, expected)
    end
    mv(temporary_path, static_path; force=false)
    return static_path, _planned_file_sha256(static_path)
end

function _ensure_planned_tree_base_checkpoint!(
        checkpoint_dir::AbstractString,
        trees::Dict{String, GrowthTree})
    base_path = joinpath(checkpoint_dir, "hierarchy_tree_base.jls")
    if !isfile(base_path)
        temporary_path = base_path * ".tmp"
        payload = Dict{String, Any}(
            "schema_version" => 1,
            "checkpoint_scope" => "planned_hierarchy_root_tree_base",
            "trees" => deepcopy(trees),
        )
        open(temporary_path, "w") do io
            serialize(io, payload)
        end
        mv(temporary_path, base_path; force=false)
    end
    payload = open(deserialize, base_path)
    get(payload, "schema_version", 0) == 1 &&
        get(payload, "checkpoint_scope", "") ==
            "planned_hierarchy_root_tree_base" || error(
        "hierarchy root-tree base shard has an unsupported schema")
    base_trees = get(payload, "trees", nothing)
    base_trees isa Dict{String, GrowthTree} || error(
        "hierarchy root-tree base shard is missing its trees")
    base_tree = only(values(base_trees))
    return (
        path=base_path,
        sha256=_planned_file_sha256(base_path),
        vertex_count=length(base_tree.vertices),
        segment_count=length(base_tree.segment_start),
    )
end

function _planned_previous_tree_shard_state(
        checkpoint_dir::AbstractString, tree_base_sha256::String,
        base_vertex_count::Int, base_segment_count::Int)
    pointer_path = joinpath(
        checkpoint_dir, "latest_hierarchy_checkpoint.txt")
    isfile(pointer_path) || return (
        shards=Any[], vertex_count=base_vertex_count,
        segment_count=base_segment_count)
    checkpoint_path = strip(read(pointer_path, String))
    isfile(checkpoint_path) || error(
        "hierarchy checkpoint pointer references a missing dynamic shard")
    payload = open(deserialize, checkpoint_path)
    get(payload, "schema_version", 0) == 5 || error(
        "hierarchy checkpoint tree-shard schema is not supported")
    get(payload, "tree_base_sha256", "") == tree_base_sha256 || error(
        "hierarchy checkpoint tree-base hash changed within one run")
    return (
        shards=copy(get(payload, "tree_shards", Any[])),
        vertex_count=Int(get(payload, "tree_vertex_count", 0)),
        segment_count=Int(get(payload, "tree_segment_count", 0)),
    )
end

function _write_planned_tree_delta_checkpoint!(
        checkpoint_dir::AbstractString,
        tree::GrowthTree,
        previous_vertex_count::Int,
        previous_segment_count::Int)
    current_vertex_count = length(tree.vertices)
    current_segment_count = length(tree.segment_start)
    current_vertex_count >= previous_vertex_count || error(
        "planned hierarchy checkpoints require monotone vertex append")
    current_segment_count >= previous_segment_count || error(
        "planned hierarchy checkpoints require monotone segment append")
    current_vertex_count == previous_vertex_count &&
        current_segment_count == previous_segment_count && return nothing
    current_vertex_count - previous_vertex_count ==
        current_segment_count - previous_segment_count || error(
        "planned hierarchy delta must append one vertex per segment")
    payload = Dict{String, Any}(
        "schema_version" => 1,
        "checkpoint_scope" => "planned_hierarchy_tree_append_delta",
        "previous_vertex_count" => previous_vertex_count,
        "previous_segment_count" => previous_segment_count,
        "vertex_count" => current_vertex_count,
        "segment_count" => current_segment_count,
        "vertices" => copy(tree.vertices[(previous_vertex_count + 1):end]),
        "subtree_terminal_count" => copy(
            tree.subtree_terminal_count[(previous_vertex_count + 1):end]),
        "segment_start" => copy(
            tree.segment_start[(previous_segment_count + 1):end]),
        "segment_end" => copy(
            tree.segment_end[(previous_segment_count + 1):end]),
        "segment_diameter_cm" => copy(
            tree.segment_diameter_cm[(previous_segment_count + 1):end]),
        "segment_label" => copy(
            tree.segment_label[(previous_segment_count + 1):end]),
        "is_xcat" => copy(tree.is_xcat[(previous_segment_count + 1):end]),
    )
    buffer = IOBuffer()
    serialize(buffer, payload)
    bytes = take!(buffer)
    sha256 = bytes2hex(SHA.sha256(bytes))
    filename = "hierarchy_tree_delta_v$(previous_vertex_count + 1)-" *
        "$(current_vertex_count)_s$(previous_segment_count + 1)-" *
        "$(current_segment_count)_$(sha256[1:16]).jls"
    path = joinpath(checkpoint_dir, filename)
    if isfile(path)
        _planned_file_sha256(path) == sha256 || error(
            "existing hierarchy tree delta has a hash collision")
    else
        temporary_path = path * ".tmp"
        open(temporary_path, "w") do io
            write(io, bytes)
        end
        mv(temporary_path, path; force=false)
    end
    return (
        file=filename,
        sha256=sha256,
        previous_vertex_count=previous_vertex_count,
        previous_segment_count=previous_segment_count,
        vertex_count=current_vertex_count,
        segment_count=current_segment_count,
    )
end

function _load_planned_tree_shards(
        checkpoint_dir::AbstractString, payload::Dict{String, Any})
    base_name = get(payload, "tree_base_shard", "")
    basename(base_name) == base_name && !isempty(base_name) || error(
        "hierarchy checkpoint tree-base shard must be a local basename")
    base_path = joinpath(checkpoint_dir, base_name)
    isfile(base_path) || error(
        "hierarchy checkpoint root-tree base shard is missing")
    _planned_file_sha256(base_path) ==
        get(payload, "tree_base_sha256", "") || error(
        "hierarchy checkpoint root-tree base hash does not match")
    base_payload = open(deserialize, base_path)
    get(base_payload, "schema_version", 0) == 1 &&
        get(base_payload, "checkpoint_scope", "") ==
            "planned_hierarchy_root_tree_base" || error(
        "hierarchy checkpoint root-tree base schema is unsupported")
    loaded_trees = deepcopy(base_payload["trees"])
    loaded_trees isa Dict{String, GrowthTree} || error(
        "hierarchy checkpoint root-tree base has invalid trees")
    tree = only(values(loaded_trees))
    for descriptor in get(payload, "tree_shards", Any[])
        filename = String(descriptor.file)
        basename(filename) == filename || error(
            "hierarchy tree delta must be a local basename")
        path = joinpath(checkpoint_dir, filename)
        isfile(path) || error(
            "hierarchy tree delta shard is missing: $(filename)")
        _planned_file_sha256(path) == descriptor.sha256 || error(
            "hierarchy tree delta hash does not match: $(filename)")
        delta = open(deserialize, path)
        get(delta, "schema_version", 0) == 1 &&
            get(delta, "checkpoint_scope", "") ==
                "planned_hierarchy_tree_append_delta" || error(
            "hierarchy tree delta schema is unsupported")
        length(tree.vertices) == delta["previous_vertex_count"] || error(
            "hierarchy tree delta vertex chain is discontinuous")
        length(tree.segment_start) ==
            delta["previous_segment_count"] || error(
            "hierarchy tree delta segment chain is discontinuous")
        append!(tree.vertices, delta["vertices"])
        append!(tree.subtree_terminal_count,
                delta["subtree_terminal_count"])
        append!(tree.segment_start, delta["segment_start"])
        append!(tree.segment_end, delta["segment_end"])
        append!(tree.segment_diameter_cm,
                delta["segment_diameter_cm"])
        append!(tree.segment_label, delta["segment_label"])
        append!(tree.is_xcat, delta["is_xcat"])
    end
    vertex_count = length(tree.vertices)
    tree.parent_vertex = zeros(Int, vertex_count)
    tree.incoming_segment = zeros(Int, vertex_count)
    tree.children = [Int[] for _ in 1:vertex_count]
    for segment in eachindex(tree.segment_start)
        start_vertex = tree.segment_start[segment]
        end_vertex = tree.segment_end[segment]
        tree.parent_vertex[end_vertex] == 0 || error(
            "hierarchy tree shard reconstruction found two parents")
        tree.parent_vertex[end_vertex] = start_vertex
        tree.incoming_segment[end_vertex] = segment
        push!(tree.children[start_vertex], end_vertex)
    end
    length(tree.vertices) == get(payload, "tree_vertex_count", 0) || error(
        "hierarchy checkpoint final vertex count does not match shards")
    length(tree.segment_start) ==
        get(payload, "tree_segment_count", 0) || error(
        "hierarchy checkpoint final segment count does not match shards")
    assert_tree_topology!(tree)
    return loaded_trees
end

function _write_planned_pending_shards!(
        checkpoint_dir::AbstractString,
        pending::Vector{_PlannedPerfusionTask})
    permutation_ids = IdDict{Vector{Int}, String}()
    descriptors = Dict{String, Any}()
    records = Any[]
    for task in pending
        cluster = task.cluster
        permutation_sha256 = get(permutation_ids, cluster.site_order, "")
        if isempty(permutation_sha256)
            permutation_payload = Dict{String, Any}(
                "schema_version" => 1,
                "checkpoint_scope" =>
                    "planned_hierarchy_site_permutation",
                "site_order" => cluster.site_order,
            )
            buffer = IOBuffer()
            serialize(buffer, permutation_payload)
            bytes = take!(buffer)
            permutation_sha256 = bytes2hex(SHA.sha256(bytes))
            filename = "hierarchy_site_permutation_" *
                permutation_sha256[1:24] * ".jls"
            path = joinpath(checkpoint_dir, filename)
            if isfile(path)
                _planned_file_sha256(path) == permutation_sha256 || error(
                    "existing hierarchy permutation shard has a hash collision")
            else
                temporary_path = path * ".tmp"
                open(temporary_path, "w") do io
                    write(io, bytes)
                end
                mv(temporary_path, path; force=false)
            end
            permutation_ids[cluster.site_order] = permutation_sha256
            descriptors[permutation_sha256] = (
                file=filename,
                sha256=permutation_sha256,
                length=length(cluster.site_order),
            )
        end
        push!(records, (
            anchor=task.anchor,
            permutation_sha256=permutation_sha256,
            first_position=cluster.first_position,
            last_position=cluster.last_position,
            centroid_cm=cluster.centroid_cm,
            source_label=task.source_label,
            depth=task.depth,
            schedule_rank=task.schedule_rank,
        ))
    end
    return (
        records=records,
        descriptors=sort!(collect(values(descriptors));
                          by=descriptor -> descriptor.sha256),
    )
end

function _load_planned_pending_shards(
        checkpoint_dir::AbstractString, payload::Dict{String, Any})
    permutations = Dict{String, Vector{Int}}()
    for descriptor in get(payload, "permutation_shards", Any[])
        filename = String(descriptor.file)
        basename(filename) == filename || error(
            "hierarchy permutation shard must be a local basename")
        path = joinpath(checkpoint_dir, filename)
        isfile(path) || error(
            "hierarchy permutation shard is missing: $(filename)")
        _planned_file_sha256(path) == descriptor.sha256 || error(
            "hierarchy permutation shard hash does not match: $(filename)")
        permutation_payload = open(deserialize, path)
        get(permutation_payload, "schema_version", 0) == 1 &&
            get(permutation_payload, "checkpoint_scope", "") ==
                "planned_hierarchy_site_permutation" || error(
            "hierarchy permutation shard schema is unsupported")
        site_order = permutation_payload["site_order"]
        site_order isa Vector{Int} || error(
            "hierarchy permutation shard has an invalid order")
        length(site_order) == descriptor.length || error(
            "hierarchy permutation shard length does not match")
        permutations[String(descriptor.sha256)] = site_order
    end
    pending = _PlannedPerfusionTask[]
    for record in get(payload, "pending_tasks", Any[])
        permutation_sha256 = String(record.permutation_sha256)
        haskey(permutations, permutation_sha256) || error(
            "hierarchy pending task references a missing permutation")
        cluster = _PlannedPerfusionCluster(
            permutations[permutation_sha256],
            Int(record.first_position), Int(record.last_position),
            record.centroid_cm)
        push!(pending, _PlannedPerfusionTask(
            record.anchor, cluster, String(record.source_label),
            Int(record.depth), Int(record.schedule_rank)))
    end
    return pending
end

function _write_planned_hierarchy_checkpoint!(
        checkpoint_dir::AbstractString,
        trees::Dict{String, GrowthTree};
        task_head::Int,
        pending::Vector{_PlannedPerfusionTask},
        next_schedule_rank::Int,
        completed_sites::BitVector,
        branch_paths::Int,
        root_subtrees::Int,
        source_territory_count::Int,
        fixed_reference,
        planned_frontier_points_cm::Matrix{Float64},
        domain::VoxelShellDomain,
        contract::NamedTuple,
        keep_last::Int,
        stage::Symbol)
    mkpath(checkpoint_dir)
    stamp = Dates.format(Dates.now(), "yyyymmdd_HHMMSS")
    stage_order = stage === :roots ? 0 :
        stage === :interval ? 1 :
        stage === :complete ? 9 : 5
    base = "hierarchy_checkpoint_task" *
        lpad(string(task_head - 1), 8, '0') *
        "_s$(stage_order)_$(stage)_$(stamp).jls"
    temporary_path = joinpath(checkpoint_dir, base * ".tmp")
    final_path = joinpath(checkpoint_dir, base)
    static_path, static_sha256 =
        _ensure_planned_hierarchy_static_checkpoint!(checkpoint_dir;
            fixed_reference=fixed_reference,
            planned_frontier_points_cm=planned_frontier_points_cm,
            domain=domain,
            contract=contract)
    tree_base = _ensure_planned_tree_base_checkpoint!(
        checkpoint_dir, trees)
    previous_tree_state = _planned_previous_tree_shard_state(
        checkpoint_dir, tree_base.sha256,
        tree_base.vertex_count, tree_base.segment_count)
    tree = only(values(trees))
    tree_delta = _write_planned_tree_delta_checkpoint!(
        checkpoint_dir, tree,
        previous_tree_state.vertex_count,
        previous_tree_state.segment_count)
    tree_shards = previous_tree_state.shards
    tree_delta === nothing || push!(tree_shards, tree_delta)
    pending_shards = _write_planned_pending_shards!(
        checkpoint_dir, pending)
    payload = Dict{String, Any}(
        "schema_version" => 5,
        "checkpoint_scope" => "exact_planned_hierarchy_resume",
        "created_at" => string(Dates.now()),
        "static_shard" => basename(static_path),
        "static_shard_sha256" => static_sha256,
        "tree_base_shard" => basename(tree_base.path),
        "tree_base_sha256" => tree_base.sha256,
        "tree_shards" => tree_shards,
        "tree_vertex_count" => length(tree.vertices),
        "tree_segment_count" => length(tree.segment_start),
        "stage" => stage,
        "task_head" => task_head,
        "pending_tasks" => pending_shards.records,
        "permutation_shards" => pending_shards.descriptors,
        "next_schedule_rank" => next_schedule_rank,
        "completed_sites" => copy(completed_sites),
        "branch_paths" => branch_paths,
        "root_subtrees" => root_subtrees,
        "source_territory_count" => source_territory_count,
    )
    open(temporary_path, "w") do io
        serialize(io, payload)
    end
    mv(temporary_path, final_path; force=true)
    open(joinpath(checkpoint_dir, "latest_hierarchy_checkpoint.txt"), "w") do io
        println(io, final_path)
    end
    _prune_planned_hierarchy_checkpoints!(checkpoint_dir, keep_last)
    return final_path
end

function _load_planned_hierarchy_checkpoint(
        checkpoint_dir::Union{Nothing, AbstractString},
        trees::Dict{String, GrowthTree},
        planned_frontier_points_cm::Matrix{Float64},
        domain::VoxelShellDomain,
        contract::NamedTuple)
    checkpoint_dir === nothing && return nothing
    latest_path = joinpath(
        checkpoint_dir, "latest_hierarchy_checkpoint.txt")
    isfile(latest_path) || return nothing
    checkpoint_path = strip(read(latest_path, String))
    isfile(checkpoint_path) || error(
        "hierarchy checkpoint pointer references missing file $(checkpoint_path)")
    payload = open(deserialize, checkpoint_path)
    payload isa Dict{String, Any} || error(
        "hierarchy checkpoint payload has an invalid container type")
    get(payload, "schema_version", 0) == 5 || error(
        "hierarchy checkpoint schema is not supported")
    get(payload, "checkpoint_scope", "") ==
        "exact_planned_hierarchy_resume" || error(
        "hierarchy checkpoint is not an exact-resume snapshot")
    static_name = get(payload, "static_shard", "")
    isempty(static_name) && error(
        "hierarchy checkpoint is missing its immutable static shard")
    basename(static_name) == static_name || error(
        "hierarchy checkpoint static shard must be a local basename")
    static_path = joinpath(dirname(checkpoint_path), static_name)
    isfile(static_path) || error(
        "hierarchy checkpoint immutable static shard is missing")
    _planned_file_sha256(static_path) ==
        get(payload, "static_shard_sha256", "") || error(
        "hierarchy checkpoint immutable static shard hash does not match")
    static_payload = open(deserialize, static_path)
    static_payload isa Dict{String, Any} || error(
        "hierarchy checkpoint immutable shard has an invalid container type")
    get(static_payload, "schema_version", 0) == 1 &&
        get(static_payload, "checkpoint_scope", "") ==
            "exact_planned_hierarchy_static_contract" || error(
        "hierarchy checkpoint immutable shard schema is not supported")
    get(static_payload, "contract", nothing) == contract || error(
        "hierarchy checkpoint numerical contract does not match this run")
    get(static_payload, "planned_frontier_points_cm", nothing) ==
            planned_frontier_points_cm || error(
        "hierarchy checkpoint outlet plan does not match this run")
    get(static_payload, "domain_origin_cm", nothing) == domain.origin_cm || error(
        "hierarchy checkpoint domain origin does not match this run")
    get(static_payload, "domain_spacing_cm", nothing) == domain.spacing_cm || error(
        "hierarchy checkpoint domain spacing does not match this run")
    get(static_payload, "domain_mask_sha256", nothing) ==
            _planned_checkpoint_mask_fingerprint(domain.mask) || error(
        "hierarchy checkpoint route domain does not match this run")
    fixed_reference = get(static_payload, "fixed_reference", nothing)
    fixed_reference === nothing && error(
        "hierarchy checkpoint is missing its fixed-anatomy reference")
    current_tree = only(values(trees))
    fixed_segment_geometry_audit(current_tree, fixed_reference).valid || error(
        "hierarchy checkpoint fixed anatomy does not match this run")
    loaded_trees = _load_planned_tree_shards(
        dirname(checkpoint_path), payload)
    pending = _load_planned_pending_shards(
        dirname(checkpoint_path), payload)
    println("[planned-hierarchy] resuming exact checkpoint $(checkpoint_path)")
    flush(stdout)
    payload["fixed_reference"] = fixed_reference
    payload["trees"] = loaded_trees
    payload["pending"] = pending
    return payload
end

"""
    constrain_planned_outlets_to_fixed_clearance(tree, sites, candidates;
        minimum_site_separation_cm)

Certify a prescribed outlet plan against the immutable supplied-vessel
capsules before construction. Sites that already satisfy finite-radius
clearance are unchanged. Each illegal site is replaced by the nearest legal
candidate point that preserves the declared inter-site resolution. This is a
construction-plan feasibility operation; it never changes a built vessel.
"""
function constrain_planned_outlets_to_fixed_clearance(
        tree::GrowthTree,
        sites_cm::Matrix{Float64},
        candidate_points_cm::Matrix{Float64};
        minimum_site_separation_cm::Float64)
    size(sites_cm, 2) == 3 || error(
        "planned outlet sites must have three columns")
    size(candidate_points_cm, 2) == 3 || error(
        "planned outlet clearance candidates must have three columns")
    !isempty(tree.segment_start) || error(
        "planned outlet fixed-clearance certification requires supplied vessels")
    minimum_site_separation_cm >= 0.0 &&
        isfinite(minimum_site_separation_cm) || error(
        "planned outlet minimum separation must be finite and nonnegative")

    candidate_radius_cm = 0.5 * tree.terminal_diameter_cm
    padding_cm = [
        tree.is_xcat[segment] ?
            candidate_radius_cm + 0.5 * tree.segment_diameter_cm[segment] : 0.0
        for segment in eachindex(tree.segment_start)
    ]
    fixed_index = build_segment_index(
        tree; segment_padding_cm=padding_cm)

    function overlaps_fixed_capsule(point::SVector{3, Float64})
        for segment in _segment_index_aabb_candidates(
                fixed_index, point, point)
            tree.is_xcat[segment] || continue
            clearance_cm = candidate_radius_cm +
                0.5 * tree.segment_diameter_cm[segment]
            _distance_point_segment_cm(
                point,
                tree.vertices[tree.segment_start[segment]],
                tree.vertices[tree.segment_end[segment]]) <
                    clearance_cm * (1.0 - 1.0e-9) || continue
            return true
        end
        return false
    end

    site_is_legal = BitVector(undef, size(sites_cm, 1))
    Threads.@threads for site in axes(sites_cm, 1)
        point = SVector(
            sites_cm[site, 1], sites_cm[site, 2], sites_cm[site, 3])
        site_is_legal[site] = !overlaps_fixed_capsule(point)
    end
    invalid_sites = findall(!, site_is_legal)
    isempty(invalid_sites) && return copy(sites_cm), (
        original_sites=size(sites_cm, 1),
        invalid_original_sites=0,
        replaced_sites=0,
        maximum_replacement_distance_cm=0.0,
        terminal_radius_cm=candidate_radius_cm,
        minimum_site_separation_cm=minimum_site_separation_cm,
    )

    candidate_is_legal = BitVector(undef, size(candidate_points_cm, 1))
    Threads.@threads for candidate in axes(candidate_points_cm, 1)
        point = SVector(
            candidate_points_cm[candidate, 1],
            candidate_points_cm[candidate, 2],
            candidate_points_cm[candidate, 3])
        candidate_is_legal[candidate] = !overlaps_fixed_capsule(point)
    end
    any(candidate_is_legal) || error(
        "no target-domain candidate satisfies fixed-vessel outlet clearance")

    constrained = copy(sites_cm)
    valid_sites = findall(site_is_legal)
    nearest_selected2 = if isempty(valid_sites)
        fill(Inf, size(candidate_points_cm, 1))
    else
        selected = sites_cm[valid_sites, :]
        _exact_nearest_site_partition_cpu(
            candidate_points_cm, selected).distances2
    end
    minimum_separation2 = minimum_site_separation_cm^2
    used_candidates = falses(size(candidate_points_cm, 1))
    maximum_replacement_distance2 = 0.0
    for site in invalid_sites
        best_candidate = 0
        best_distance2 = Inf
        sx = sites_cm[site, 1]
        sy = sites_cm[site, 2]
        sz = sites_cm[site, 3]
        @inbounds for candidate in axes(candidate_points_cm, 1)
            candidate_is_legal[candidate] || continue
            used_candidates[candidate] && continue
            nearest_selected2[candidate] >=
                minimum_separation2 * (1.0 - 1.0e-9) || continue
            dx = candidate_points_cm[candidate, 1] - sx
            dy = candidate_points_cm[candidate, 2] - sy
            dz = candidate_points_cm[candidate, 3] - sz
            distance2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
            if (distance2, candidate) < (best_distance2, best_candidate)
                best_distance2 = distance2
                best_candidate = candidate
            end
        end
        best_candidate != 0 || error(
            "fixed-vessel outlet clearance has no separation-compatible " *
            "replacement for planned site $(site)")
        constrained[site, :] .= candidate_points_cm[best_candidate, :]
        used_candidates[best_candidate] = true
        maximum_replacement_distance2 = max(
            maximum_replacement_distance2, best_distance2)
        bx = candidate_points_cm[best_candidate, 1]
        by = candidate_points_cm[best_candidate, 2]
        bz = candidate_points_cm[best_candidate, 3]
        Threads.@threads for candidate in axes(candidate_points_cm, 1)
            @inbounds begin
                dx = candidate_points_cm[candidate, 1] - bx
                dy = candidate_points_cm[candidate, 2] - by
                dz = candidate_points_cm[candidate, 3] - bz
                distance2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                distance2 < nearest_selected2[candidate] &&
                    (nearest_selected2[candidate] = distance2)
            end
        end
    end

    separation = _minimum_site_separation(constrained)
    separation.distance_cm >= minimum_site_separation_cm *
        (1.0 - 1.0e-9) || error(
        "fixed-clearance outlet replacements violated site separation")
    return constrained, (
        original_sites=size(sites_cm, 1),
        invalid_original_sites=length(invalid_sites),
        replaced_sites=length(invalid_sites),
        maximum_replacement_distance_cm=
            sqrt(maximum_replacement_distance2),
        terminal_radius_cm=candidate_radius_cm,
        minimum_site_separation_cm=minimum_site_separation_cm,
    )
end

function _assign_sites_to_fixed_sources(
        tree::GrowthTree, segment_index::SegmentSpatialIndex,
        sites_cm::Matrix{Float64})
    assignments = Dict{String, Vector{Int}}()
    for site in axes(sites_cm, 1)
        target = SVector(
            sites_cm[site, 1], sites_cm[site, 2], sites_cm[site, 3])
        candidates = _indexed_nearest_segment_projection_candidates(
            segment_index, target;
            maximum_candidates=1,
            accept_segment=(segment, _) ->
                tree.is_xcat[segment] &&
                _planned_source_label(tree.segment_label[segment]) !== nothing)
        isempty(candidates) && error(
            "planned site $(site) has no supplied anatomical artery source")
        label = _planned_source_label(
            tree.segment_label[only(candidates).segment])::String
        push!(get!(assignments, label, Int[]), site)
    end
    return assignments
end

function _planned_external_obstacle_fingerprint(external_obstacles)
    io = IOBuffer()
    names = Set{String}()
    for obstacle in external_obstacles
        tree = obstacle.tree
        name = String(obstacle.name)
        name in names && error(
            "external collision obstacle names must be unique: $(name)")
        push!(names, name)
        length(obstacle.radii_cm) == length(tree.segment_start) || error(
            "external collision obstacle radii do not match its tree")
        serialize(io, name)
        serialize(io, tree.vertices)
        serialize(io, tree.segment_start)
        serialize(io, tree.segment_end)
        serialize(io, tree.segment_diameter_cm)
        serialize(io, tree.is_xcat)
        serialize(io, collect(obstacle.radii_cm))
    end
    return bytes2hex(SHA.sha256(take!(io)))
end

function _planned_reserved_outlet_fingerprint(
        points_cm::Matrix{Float64}, radii_cm::Vector{Float64})
    size(points_cm, 2) == 3 || error(
        "reserved outlet points must have three coordinate columns")
    length(radii_cm) == size(points_cm, 1) || error(
        "reserved outlet radii must match the point count")
    io = IOBuffer()
    serialize(io, points_cm)
    serialize(io, radii_cm)
    return bytes2hex(SHA.sha256(take!(io)))
end

function _planned_attach_external_gpu_screens(
        external_collision_obstacles, gpu_device_count::Int)
    screened = Any[]
    try
        for obstacle in external_collision_obstacles
            index = obstacle.segment_index
            gpu_state = if gpu_device_count == 1
                _gpu_init_growth_collision_state(
                    index.ax, index.ay, index.az,
                    index.bx, index.by, index.bz,
                    obstacle.radii_cm)
            else
                _gpu_init_growth_collision_state_pool(
                    index.ax, index.ay, index.az,
                    index.bx, index.by, index.bz,
                    obstacle.radii_cm, gpu_device_count)
            end
            push!(screened, merge(obstacle, (gpu_state=gpu_state,)))
        end
    catch
        for obstacle in screened
            try
                _gpu_free_growth_collision_state!(obstacle.gpu_state)
            catch
            end
        end
        rethrow()
    end
    return Tuple(screened)
end

function _planned_free_external_gpu_screens!(external_collision_obstacles)
    for obstacle in external_collision_obstacles
        hasproperty(obstacle, :gpu_state) || continue
        obstacle.gpu_state === nothing && continue
        _gpu_free_growth_collision_state!(obstacle.gpu_state)
    end
    return nothing
end

function _root_anchor_candidates(
        tree::GrowthTree, segment_index::SegmentSpatialIndex,
        target_cm::SVector{3, Float64}, source_label::String,
        terminal_count::Int, diameter_cm::Float64;
        gamma::Float64,
        proximal_gamma::Float64,
        transition_diameter_cm::Float64,
        maximum_candidates::Int=16)
    projections = _indexed_nearest_segment_projection_candidates(
        segment_index, target_cm;
        maximum_candidates=maximum_candidates,
        accept_segment=(segment, _) ->
            tree.is_xcat[segment] &&
            tree.segment_label[segment] == source_label &&
            tree.segment_diameter_cm[segment] + 1.0e-14 >= diameter_cm)
    anchors = GrowthAnchor[]
    for candidate in projections
        anchor = _growth_anchor_from_projection(
            tree, candidate.segment, candidate.fraction,
            candidate.projection, target_cm;
            split_range=(0.0, 1.0),
            terminal_bifurcation_split_fraction=0.5)
        _anchor_accepts_binary_child(tree, anchor) || continue
        _can_add_terminal_at_anchor(
            tree, anchor;
            added=terminal_count,
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm) || continue
        push!(anchors, anchor)
    end
    return anchors
end

"""
Construct one connected vascular tree for an exact outlet plan using final-load
hierarchical branches. Supplied fixed-vessel labels define source territories;
PCA median splits define deterministic, balanced equal-demand subtrees.
"""
function grow_planned_hierarchy!(
        trees::Dict{String, GrowthTree}, domain::VoxelShellDomain;
        coverage_points_cm::Matrix{Float64},
        planned_frontier_points_cm::Matrix{Float64},
        graph_points_cm::Matrix{Float64},
        graph_neighbors::Int=26,
        route_shell_balance_weight::Float64=0.0,
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        murray_transition_diameter_cm::Float64=Inf,
        max_segment_length_cm::Float64=0.05,
        max_path_nodes::Int=64,
        smooth_passes::Int=0,
        spline_density::Int=1,
        target_p95_distance_cm::Float64=Inf,
        target_max_distance_cm::Float64=Inf,
        max_anchor_gap_cm::Float64=Inf,
        max_terminal_snap_cm::Float64=Inf,
        use_gpu::Bool=gpu_available(),
        gpu_device_count::Int=1,
        speculative_batch_size::Int=1,
        gpu_collision_min_pairs::Int=512,
        external_collision_obstacles=(),
        reserved_outlet_points_cm::Matrix{Float64}=zeros(Float64, 0, 3),
        reserved_outlet_radii_cm::Vector{Float64}=Float64[],
        root_anchor_candidate_count::Int=16,
        bifurcation_search_hops::Int=4,
        bifurcation_candidate_count::Int=64,
        route_graph_require_six_face_connectivity::Bool=false,
        route_graph_connectivity_block_size::Int=0,
        route_graph_cache_path::Union{Nothing, AbstractString}=nothing,
        checkpoint_dir::Union{Nothing, AbstractString}=nothing,
        checkpoint_interval_seconds::Real=Inf,
        checkpoint_keep::Int=2)
    length(trees) == 1 || error(
        "planned hierarchical construction currently requires one connected tree")
    size(coverage_points_cm, 2) == 3 || error(
        "coverage points must have three columns")
    size(planned_frontier_points_cm, 2) == 3 || error(
        "planned outlet points must have three columns")
    size(graph_points_cm, 2) == 3 || error(
        "route graph points must have three columns")
    size(reserved_outlet_points_cm, 2) == 3 || error(
        "reserved outlet points must have three coordinate columns")
    length(reserved_outlet_radii_cm) ==
        size(reserved_outlet_points_cm, 1) || error(
        "reserved outlet radii must match the point count")
    all(isfinite, reserved_outlet_points_cm) || error(
        "reserved outlet points must be finite")
    all(radius -> isfinite(radius) && radius > 0.0,
        reserved_outlet_radii_cm) || error(
        "reserved outlet radii must be finite and positive")
    max_segment_length_cm > 0.0 || error(
        "hierarchical maximum segment length must be positive")
    route_shell_balance_weight >= 0.0 || error(
        "hierarchical route shell-balance weight must be nonnegative")
    target_p95_distance_cm >= 0.0 || error(
        "hierarchical target p95 distance must be nonnegative")
    target_max_distance_cm >= target_p95_distance_cm || error(
        "hierarchical maximum-distance target must be at least the p95 target")
    root_anchor_candidate_count >= 1 || error(
        "hierarchical root anchor candidate count must be positive")
    bifurcation_search_hops >= 0 || error(
        "hierarchical bifurcation search hops must be nonnegative")
    bifurcation_candidate_count >= 1 || error(
        "hierarchical bifurcation candidate count must be positive")
    gpu_device_count >= 1 || error(
        "hierarchical GPU device count must be positive")
    speculative_batch_size >= 1 || error(
        "hierarchical speculative batch size must be positive")
    !use_gpu && gpu_device_count != 1 && error(
        "hierarchical gpu_device_count > 1 requires use_gpu=true")
    route_graph_require_six_face_connectivity &&
        route_graph_connectivity_block_size <= 0 && error(
        "route-graph connectivity block size must be positive when exact " *
        "six-face connectivity is required")
    checkpoint_interval = Float64(checkpoint_interval_seconds)
    checkpoint_keep = max(checkpoint_keep, 1)
    checkpoint_enabled = checkpoint_dir !== nothing &&
        isfinite(checkpoint_interval) && checkpoint_interval > 0.0
    tree = only(values(trees))
    checkpoint_contract = (
        algorithm_version=23,
        terminal_local_refinement_policy=
            :conforming_edge_stitched_graded_cartesian_escape_v7,
        terminal_diameter_cm=tree.terminal_diameter_cm,
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        murray_transition_diameter_cm=murray_transition_diameter_cm,
        max_segment_length_cm=max_segment_length_cm,
        max_path_nodes=max_path_nodes,
        smooth_passes=smooth_passes,
        spline_density=spline_density,
        target_p95_distance_cm=target_p95_distance_cm,
        target_max_distance_cm=target_max_distance_cm,
        max_anchor_gap_cm=max_anchor_gap_cm,
        max_terminal_snap_cm=max_terminal_snap_cm,
        graph_neighbors=graph_neighbors,
        route_shell_balance_weight=route_shell_balance_weight,
        root_anchor_candidate_count=root_anchor_candidate_count,
        bifurcation_search_hops=bifurcation_search_hops,
        bifurcation_candidate_count=bifurcation_candidate_count,
        gpu_device_count=gpu_device_count,
        speculative_batch_size=speculative_batch_size,
        route_graph_require_six_face_connectivity=
            route_graph_require_six_face_connectivity,
        route_graph_connectivity_block_size=
            route_graph_connectivity_block_size,
        external_collision_obstacle_fingerprint=
            _planned_external_obstacle_fingerprint(
                external_collision_obstacles),
        reserved_outlet_fingerprint=
            _planned_reserved_outlet_fingerprint(
                reserved_outlet_points_cm, reserved_outlet_radii_cm),
    )
    resume_state = _load_planned_hierarchy_checkpoint(
        checkpoint_dir, trees, planned_frontier_points_cm,
        domain, checkpoint_contract)
    fixed_reference = if resume_state === nothing
        fixed_segment_geometry_snapshot(tree)
    else
        loaded_trees = resume_state["trees"]::Dict{String, GrowthTree}
        empty!(trees)
        merge!(trees, loaded_trees)
        tree = only(values(trees))
        resume_state["fixed_reference"]
    end

    graph = _load_or_build_planned_graph(
        graph_points_cm, domain;
        graph_neighbors=graph_neighbors,
        route_shell_balance_weight=route_shell_balance_weight,
        ensure_six_face_connectivity=
            route_graph_require_six_face_connectivity,
        connectivity_block_size=route_graph_connectivity_block_size,
        cache_path=route_graph_cache_path)
    graph_components, graph_component_count =
        graph_connected_components(graph)
    graph_diag = _graph_component_diagnostics(
        graph, graph_components, graph_component_count)
    graph_diag.components == 1 || error(
        "planned hierarchical construction requires one connected route graph")
    sgrid = _build_graph_spatial_grid(graph)
    workspace = RouteWorkspace(length(graph.points))
    domain_hi_cm = domain.origin_cm +
        domain.spacing_cm .* SVector{3, Float64}(size(domain.mask))
    segment_index = build_segment_index(
        tree;
        cell_size=max(3.0 * max_segment_length_cm,
                      maximum(domain.spacing_cm)),
        spatial_bounds_cm=(lo=domain.origin_cm, hi=domain_hi_cm))
    collision_state = GrowthCollisionState(
        tree;
        use_gpu=use_gpu,
        segment_index=segment_index,
        gpu_device_count=gpu_device_count,
        gpu_min_pairs=gpu_collision_min_pairs,
        gpu_source_mode=:always)
    if use_gpu && !isempty(external_collision_obstacles)
        external_collision_obstacles =
            _planned_attach_external_gpu_screens(
                external_collision_obstacles, gpu_device_count)
    end
    target_graph_indices = _coverage_graph_indices(
        planned_frontier_points_cm, sgrid)
    completed_sites = resume_state === nothing ?
        falses(size(planned_frontier_points_cm, 1)) :
        copy(resume_state["completed_sites"]::BitVector)
    outlet_grid = _planned_outlet_point_grid(planned_frontier_points_cm)
    reserved_outlet_grid = isempty(reserved_outlet_radii_cm) ? nothing :
        _planned_outlet_point_grid(reserved_outlet_points_cm)
    terminal_radius_cm = 0.5 * tree.terminal_diameter_cm
    outlet_edge_clearance(candidate_radius_cm::Float64; exempt_sites=()) =
        (edge_start, edge_stop) -> begin
            _planned_edge_preserves_outlet_access(
                edge_start, edge_stop, candidate_radius_cm,
                terminal_radius_cm, planned_frontier_points_cm,
                outlet_grid, completed_sites;
                exempt_sites=exempt_sites) || return false
            reserved_outlet_grid === nothing && return true
            return _planned_edge_preserves_reserved_outlet_access(
                edge_start, edge_stop, candidate_radius_cm,
                reserved_outlet_points_cm, reserved_outlet_radii_cm,
                reserved_outlet_grid::PointCloudGrid)
        end
    branch_paths = resume_state === nothing ? 0 :
        resume_state["branch_paths"]::Int
    root_subtrees = resume_state === nothing ? 0 :
        resume_state["root_subtrees"]::Int
    source_territory_count = resume_state === nothing ? 0 :
        resume_state["source_territory_count"]::Int
    pending = resume_state === nothing ? _PlannedPerfusionTask[] :
        copy(resume_state["pending"]::Vector{_PlannedPerfusionTask})
    next_schedule_rank = resume_state === nothing ? 0 :
        Int(resume_state["next_schedule_rank"])
    task_head = resume_state === nothing ? 1 :
        resume_state["task_head"]::Int
    task_head >= 1 || error(
        "hierarchy checkpoint processed-task cursor is invalid")
    length(completed_sites) == size(planned_frontier_points_cm, 1) || error(
        "hierarchy checkpoint completion ledger has the wrong length")
    function allocate_task_rank!()
        next_schedule_rank += 1
        return next_schedule_rank
    end

    function prepare_cluster_root(
            task::_PlannedPerfusionTask,
            local_workspace::RouteWorkspace,
            local_collision_state::GrowthCollisionState)
        anchor = task.anchor
        cluster = task.cluster
        source_label = task.source_label
        depth = task.depth
        terminal_count = length(cluster.site_indices)
        diameter_cm = murray_diameter_from_terminals(
            terminal_count, tree.terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=murray_transition_diameter_cm)
        first_cluster = nothing
        second_cluster = nothing
        exact_target = terminal_count == 1
        target_candidates = if exact_target
            site = only(cluster.site_indices)
            target = SVector(
                planned_frontier_points_cm[site, 1],
                planned_frontier_points_cm[site, 2],
                planned_frontier_points_cm[site, 3])
            [(
                point=target,
                graph_index=target_graph_indices[site],
                straight_objective=0.0,
            )]
        else
            first_cluster, second_cluster =
                _split_planned_cluster(planned_frontier_points_cm, cluster)
            _planned_cluster_target_candidates(
                graph, sgrid,
                anchor.point, first_cluster, second_cluster,
                tree.terminal_diameter_cm;
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=murray_transition_diameter_cm,
                minimum_branch_length_cm=maximum(domain.spacing_cm),
                search_hops=bifurcation_search_hops,
                maximum_candidates=bifurcation_candidate_count)
        end
        parent_exempt_sites = exact_target ?
            (only(cluster.site_indices),) : ()
        parent_outlet_clearance = outlet_edge_clearance(
            0.5 * diameter_cm; exempt_sites=parent_exempt_sites)
        route_diagnostic = Ref{Any}(nothing)
        parent_routing_cache = GrowthRoutingCache()
        selected_path = nothing
        selected_terminal_paths =
            Tuple{_PlannedPerfusionCluster,
                  Vector{SVector{3, Float64}}}[]
        selected_objective = Inf
        attempted_branchpoints = 0
        prospective_rejections = Dict{Symbol, Int}()
        prospective_rejection_examples = Dict{Symbol, Any}()
        terminal_routing_caches = Dict{Int, GrowthRoutingCache}()
        terminal_refinement_caches =
            Dict{Int, Base.RefValue{Any}}()
        weights = exact_target ? nothing : _planned_bifurcation_weights(
            first_cluster::_PlannedPerfusionCluster,
            second_cluster::_PlannedPerfusionCluster,
            tree.terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=murray_transition_diameter_cm)
        for candidate in target_candidates
            !exact_target && candidate.straight_objective >=
                selected_objective * (1.0 - 1.0e-14) && break
            attempted_branchpoints += 1
            candidate_path = _route_hierarchical_branch(
                tree, segment_index, local_collision_state,
                graph, sgrid, local_workspace, domain,
                anchor, candidate.point, 0.5 * diameter_cm;
                target_graph_index=candidate.graph_index,
                exact_target=exact_target,
                max_anchor_gap_cm=max_anchor_gap_cm,
                max_terminal_snap_cm=max_terminal_snap_cm,
                max_path_nodes=max_path_nodes,
                max_segment_length_cm=max_segment_length_cm,
                smooth_passes=smooth_passes,
                spline_density=spline_density,
                external_collision_obstacles=
                    external_collision_obstacles,
                additional_edge_clearance=parent_outlet_clearance,
                routing_cache=parent_routing_cache,
                diagnostic_ref=route_diagnostic)
            candidate_path === nothing && continue
            objective = if exact_target
                _hierarchical_path_length_cm(anchor, candidate_path)
            else
                (weights::NTuple{3, Float64})[1] *
                    _hierarchical_path_length_cm(anchor, candidate_path)
            end
            candidate_terminal_paths =
                Tuple{_PlannedPerfusionCluster,
                      Vector{SVector{3, Float64}}}[]
            prospective_ok = true
            if !exact_target
                children = (
                    first_cluster::_PlannedPerfusionCluster,
                    second_cluster::_PlannedPerfusionCluster)
                for (child_position, child) in enumerate(children)
                    child_weight = (weights::NTuple{3, Float64})[
                        child_position + 1]
                    if length(child.site_indices) == 1
                        site = only(child.site_indices)
                        target = SVector(
                            planned_frontier_points_cm[site, 1],
                            planned_frontier_points_cm[site, 2],
                            planned_frontier_points_cm[site, 3])
                        terminal_diagnostic = Ref{Any}(nothing)
                        terminal_path =
                            _route_planned_terminal_from_graph_node(
                                tree, segment_index, local_collision_state,
                                graph, sgrid, local_workspace, domain,
                                candidate.graph_index,
                                target_graph_indices[site], target,
                                0.5 * tree.terminal_diameter_cm;
                                max_terminal_snap_cm=max_terminal_snap_cm,
                                max_path_nodes=max_path_nodes,
                                max_segment_length_cm=
                                    max_segment_length_cm,
                                smooth_passes=smooth_passes,
                                spline_density=spline_density,
                                external_collision_obstacles=
                                    external_collision_obstacles,
                                additional_edge_clearance=
                                    outlet_edge_clearance(
                                        terminal_radius_cm;
                                        exempt_sites=(site,)),
                                routing_cache=get!(
                                    terminal_routing_caches, site) do
                                    GrowthRoutingCache()
                                end,
                                refinement_cache=get!(
                                    terminal_refinement_caches, site) do
                                    Ref{Any}(nothing)
                                end,
                                diagnostic_ref=terminal_diagnostic)
                        if terminal_path === nothing
                            reason = terminal_diagnostic[] === nothing ?
                                :terminal_route_unknown : Symbol(
                                    "terminal_" * String(get(
                                        terminal_diagnostic[], :reason,
                                        :route_unknown)))
                            prospective_rejections[reason] =
                                get(prospective_rejections, reason, 0) + 1
                            get!(prospective_rejection_examples, reason,
                                 terminal_diagnostic[])
                            prospective_ok = false
                            break
                        end
                        terminal_path = terminal_path::
                            Vector{SVector{3, Float64}}
                        push!(candidate_terminal_paths,
                            (child, terminal_path))
                        objective += child_weight *
                            _path_length_from_anchor(
                                candidate.point, terminal_path)
                    else
                        objective += child_weight *
                            norm(candidate.point - child.centroid_cm)
                    end
                end
            end
            prospective_ok || continue
            if !isempty(candidate_terminal_paths)
                parent_positions = _growth_proposal_positions(
                    anchor, candidate_path)
                parent_from_junction = reverse(parent_positions)[2:end]
                parent_radius_cm = 0.5 * diameter_cm
                terminal_radius_cm = 0.5 * tree.terminal_diameter_cm
                for (_, terminal_path) in candidate_terminal_paths
                    if !_planned_connected_paths_have_clearance(
                            candidate.point,
                            parent_from_junction, parent_radius_cm,
                            terminal_path, terminal_radius_cm)
                        prospective_rejections[:parent_terminal_clearance] =
                            get(prospective_rejections,
                                :parent_terminal_clearance, 0) + 1
                        prospective_ok = false
                        break
                    end
                end
                if prospective_ok && length(candidate_terminal_paths) == 2
                    first_terminal_path = candidate_terminal_paths[1][2]
                    second_terminal_path = candidate_terminal_paths[2][2]
                    if !_planned_connected_paths_have_clearance(
                            candidate.point,
                            first_terminal_path, terminal_radius_cm,
                            second_terminal_path, terminal_radius_cm)
                        prospective_rejections[:sister_terminal_clearance] =
                            get(prospective_rejections,
                                :sister_terminal_clearance, 0) + 1
                        prospective_ok = false
                    end
                end
            end
            prospective_ok || continue
            if objective < selected_objective
                selected_path = candidate_path
                selected_terminal_paths = candidate_terminal_paths
                selected_objective = objective
            end
        end
        selected_path === nothing && error(
            "hierarchical route failed in source $(source_label) at depth " *
            "$(depth) for a $(terminal_count)-site subtree: " *
            "sites=$(cluster.site_indices) " *
            "attempted_branchpoints=$(attempted_branchpoints) " *
            "prospective_rejections=$(prospective_rejections) " *
            "prospective_rejection_examples=$(prospective_rejection_examples) " *
            "last_parent_rejection=$(route_diagnostic[])")
        return _PreparedPlannedProposal(
            task, diameter_cm, exact_target, first_cluster, second_cluster,
            selected_path::Vector{SVector{3, Float64}},
            selected_terminal_paths, selected_objective)
    end

    function prepared_proposal_is_still_valid(
            proposal::_PreparedPlannedProposal)
        task = proposal.task
        terminal_count = length(task.cluster.site_indices)
        expected_diameter_cm = murray_diameter_from_terminals(
            terminal_count, tree.terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=murray_transition_diameter_cm)
        proposal.diameter_cm == expected_diameter_cm || return false
        parent_exempt_sites = proposal.exact_target ?
            (only(task.cluster.site_indices),) : ()
        _planned_attached_path_is_still_admissible(
            tree, segment_index, collision_state, domain,
            task.anchor, proposal.parent_path,
            0.5 * proposal.diameter_cm, max_segment_length_cm;
            external_collision_obstacles=external_collision_obstacles,
            additional_edge_clearance=outlet_edge_clearance(
                0.5 * proposal.diameter_cm;
                exempt_sites=parent_exempt_sites)) || return false
        proposal.exact_target && return true

        junction_cm = last(proposal.parent_path)
        for (terminal_cluster, terminal_path) in proposal.terminal_paths
            site = only(terminal_cluster.site_indices)
            _planned_unattached_path_is_still_admissible(
                tree, segment_index, collision_state, domain,
                junction_cm, terminal_path, terminal_radius_cm,
                max_segment_length_cm;
                external_collision_obstacles=external_collision_obstacles,
                additional_edge_clearance=outlet_edge_clearance(
                    terminal_radius_cm; exempt_sites=(site,))) || return false
            parent_positions = _growth_proposal_positions(
                task.anchor, proposal.parent_path)
            parent_from_junction = reverse(parent_positions)[2:end]
            _planned_connected_paths_have_clearance(
                junction_cm,
                parent_from_junction, 0.5 * proposal.diameter_cm,
                terminal_path, terminal_radius_cm) || return false
        end
        if length(proposal.terminal_paths) == 2
            _planned_connected_paths_have_clearance(
                junction_cm,
                proposal.terminal_paths[1][2], terminal_radius_cm,
                proposal.terminal_paths[2][2], terminal_radius_cm) ||
                return false
        end
        return true
    end

    function commit_prepared_proposal!(
            proposal::_PreparedPlannedProposal)
        prepared_proposal_is_still_valid(proposal) || return nothing
        task = proposal.task
        terminal_count = length(task.cluster.site_indices)
        appended = _append_hierarchical_branch!(
            tree, segment_index, collision_state,
            task.anchor, proposal.parent_path,
            terminal_count, proposal.diameter_cm;
            max_segment_length_cm=max_segment_length_cm,
            domain=domain)
        segment_index = appended.segment_index
        branch_paths += 1
        if proposal.exact_target
            completed_sites[only(task.cluster.site_indices)] = true
            return (committed=true, children=_PlannedPerfusionCluster[],
                    branchpoint=nothing)
        end

        branchpoint = GrowthAnchor(
            appended.endpoint_vertex, 0,
            tree.vertices[appended.endpoint_vertex])
        for (terminal_cluster, terminal_path) in proposal.terminal_paths
            terminal_appended = _append_hierarchical_branch!(
                tree, segment_index, collision_state,
                branchpoint, terminal_path, 1,
                tree.terminal_diameter_cm;
                max_segment_length_cm=max_segment_length_cm,
                domain=domain)
            segment_index = terminal_appended.segment_index
            branch_paths += 1
            completed_sites[only(terminal_cluster.site_indices)] = true
        end
        children = (
            proposal.first_cluster::_PlannedPerfusionCluster,
            proposal.second_cluster::_PlannedPerfusionCluster)
        unfinished_children = [child for child in children
                               if length(child.site_indices) > 1]
        child_order = sort(unfinished_children; by=child -> (
            -norm(child.centroid_cm - branchpoint.point),
            minimum(child.site_indices)))
        return (committed=true, children=child_order,
                branchpoint=branchpoint)
    end

    if resume_state === nothing
    assignments = _assign_sites_to_fixed_sources(
        tree, segment_index, planned_frontier_points_cm)
    source_territory_count = length(assignments)
    source_summary = join(
        ["$(label)=$(length(indices))" for
         (label, indices) in sort(collect(assignments))], " ")
    println("[planned-hierarchy] source territories=[$(source_summary)]")
    flush(stdout)
    roots = sort(collect(assignments); by=first)
    root_plans = NamedTuple[]
    root_candidate_groups = Vector{Vector{_PlannedRootCandidate}}()
    candidate_serial = 0
    function plan_root_cluster!(
            source_label::String,
            cluster::_PlannedPerfusionCluster,
            refinement_depth::Int)
        site_indices = cluster.site_indices
        first_cluster = nothing
        second_cluster = nothing
        exact_root = length(site_indices) == 1
        anchor_search_target_cm = if exact_root
            site = only(site_indices)
            SVector(
                planned_frontier_points_cm[site, 1],
                planned_frontier_points_cm[site, 2],
                planned_frontier_points_cm[site, 3])
        else
            first_cluster, second_cluster =
                _split_planned_cluster(planned_frontier_points_cm, cluster)
            cluster.centroid_cm
        end
        root_diameter_cm = murray_diameter_from_terminals(
            length(site_indices), tree.terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=murray_transition_diameter_cm)
        anchors = _root_anchor_candidates(
            tree, segment_index, anchor_search_target_cm, source_label,
            length(site_indices), root_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=murray_transition_diameter_cm,
            maximum_candidates=root_anchor_candidate_count)
        candidates = _PlannedRootCandidate[]
        rejection_counts = Dict{Symbol, Int}()
        isempty(anchors) && (rejection_counts[:no_capacity_anchor] = 1)
        root_weights = exact_root ? nothing : _planned_bifurcation_weights(
            first_cluster::_PlannedPerfusionCluster,
            second_cluster::_PlannedPerfusionCluster,
            tree.terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=murray_transition_diameter_cm)
        root_exempt_sites = exact_root ? (only(site_indices),) : ()
        root_outlet_clearance = outlet_edge_clearance(
            0.5 * root_diameter_cm; exempt_sites=root_exempt_sites)
        root_routing_cache = GrowthRoutingCache()
        for anchor in anchors
            target_candidates = if exact_root
                [(
                    point=anchor_search_target_cm,
                    graph_index=target_graph_indices[only(site_indices)],
                    straight_objective=0.0,
                )]
            else
                _planned_cluster_target_candidates(
                    graph, sgrid, anchor.point,
                    first_cluster::_PlannedPerfusionCluster,
                    second_cluster::_PlannedPerfusionCluster,
                    tree.terminal_diameter_cm;
                    gamma=gamma,
                    proximal_gamma=proximal_gamma,
                    transition_diameter_cm=murray_transition_diameter_cm,
                    minimum_branch_length_cm=maximum(domain.spacing_cm),
                    search_hops=bifurcation_search_hops,
                    maximum_candidates=bifurcation_candidate_count)
            end
            best_path = nothing
            best_objective = Inf
            for target_candidate in target_candidates
                !exact_root && target_candidate.straight_objective >=
                    best_objective * (1.0 - 1.0e-14) && break
                route_diagnostic = Ref{Any}(nothing)
                path = _route_hierarchical_branch(
                    tree, segment_index, collision_state,
                    graph, sgrid, workspace, domain,
                    anchor, target_candidate.point, 0.5 * root_diameter_cm;
                    target_graph_index=target_candidate.graph_index,
                    exact_target=exact_root,
                    max_anchor_gap_cm=max_anchor_gap_cm,
                    max_terminal_snap_cm=max_terminal_snap_cm,
                    max_path_nodes=max_path_nodes,
                    max_segment_length_cm=max_segment_length_cm,
                    smooth_passes=smooth_passes,
                    spline_density=spline_density,
                    external_collision_obstacles=
                        external_collision_obstacles,
                    additional_edge_clearance=root_outlet_clearance,
                    routing_cache=root_routing_cache,
                    diagnostic_ref=route_diagnostic)
                if path === nothing
                    reason = route_diagnostic[] === nothing ? :unknown :
                        get(route_diagnostic[], :reason, :unknown)
                    rejection_counts[reason] =
                        get(rejection_counts, reason, 0) + 1
                    continue
                end
                objective = if exact_root
                    _normalized_minimum_work_density(
                        1, root_diameter_cm,
                        tree.terminal_diameter_cm) *
                    _hierarchical_path_length_cm(anchor, path)
                else
                    weights = root_weights::NTuple{3, Float64}
                    weights[1] * _hierarchical_path_length_cm(anchor, path) +
                        weights[2] * norm(
                            target_candidate.point -
                            first_cluster.centroid_cm) +
                        weights[3] * norm(
                            target_candidate.point -
                            second_cluster.centroid_cm)
                end
                if objective < best_objective
                    best_path = path
                    best_objective = objective
                end
            end
            best_path === nothing && continue
            candidate_serial += 1
            push!(candidates, _PlannedRootCandidate(
                candidate_serial, anchor,
                best_path::Vector{SVector{3, Float64}},
                0.5 * root_diameter_cm, best_objective,
                length(site_indices),
                _planned_root_fixed_ancestors(tree, anchor)))
        end
        if isempty(candidates)
            length(site_indices) > 1 || error(
                "prescribed outlet $(only(site_indices)) cannot route from its " *
                "nearest supplied vessel $(source_label) at final radius; " *
                "candidate_rejections=$(rejection_counts)")
            left, right = _split_planned_cluster(
                planned_frontier_points_cm, cluster)
            println("[planned-hierarchy] refining inaccessible root " *
                    "source=$(source_label) sites=$(length(site_indices)) " *
                    "into $(length(left.site_indices))+$(length(right.site_indices)) " *
                    "at refinement_depth=$(refinement_depth) " *
                    "rejections=$(rejection_counts)")
            flush(stdout)
            plan_root_cluster!(source_label, left, refinement_depth + 1)
            plan_root_cluster!(source_label, right, refinement_depth + 1)
            return nothing
        end
        push!(root_plans, (
            source_label=source_label,
            site_indices=site_indices,
            first_cluster=first_cluster,
            second_cluster=second_cluster,
            root_diameter_cm=root_diameter_cm,
        ))
        push!(root_candidate_groups, candidates)
        println("[planned-hierarchy] root candidates source=$(source_label) " *
                "sites=$(length(site_indices)) " *
                "refinement_depth=$(refinement_depth) " *
                "feasible=$(length(candidates))/$(length(anchors)) " *
                "rejections=$(rejection_counts)")
        flush(stdout)
        return nothing
    end
    for (source_label, site_indices) in roots
        cluster = _planned_cluster(
            planned_frontier_points_cm, copy(site_indices))
        plan_root_cluster!(source_label, cluster, 0)
    end

    fixed_capacity_remaining = fill(
        typemax(Int), length(tree.segment_start))
    for segment in eachindex(tree.segment_start)
        tree.is_xcat[segment] || continue
        capacity = _terminal_capacity_limit(
            tree.segment_diameter_cm[segment], tree.terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=murray_transition_diameter_cm)
        fixed_capacity_remaining[segment] = capacity -
            tree.subtree_terminal_count[tree.segment_end[segment]]
    end
    root_capacity = tree.root_diameter_cm > 0.0 ?
        _terminal_capacity_limit(
            tree.root_diameter_cm, tree.terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=murray_transition_diameter_cm) : typemax(Int)
    root_capacity_remaining = root_capacity -
        tree.subtree_terminal_count[tree.root_vertex]
    selected_roots = _select_compatible_planned_roots(
        root_candidate_groups;
        fixed_capacity_remaining=fixed_capacity_remaining,
        root_capacity_remaining=root_capacity_remaining)
    implicit_cluster_count = sum(
        max(2 * length(plan.site_indices) - 2, 0) for plan in root_plans;
        init=0)
    println("[planned-hierarchy] selected a simultaneous pairwise-clear root " *
            "plan for $(length(selected_roots)) source territories")
    println("[planned-hierarchy] implicit streamed schedule represents " *
            "$(implicit_cluster_count) descendant clusters without an " *
            "eager subtree-key dictionary")
    flush(stdout)
    for root_index in eachindex(root_plans)
        plan = root_plans[root_index]
        selected = selected_roots[root_index]
        source_label = plan.source_label
        site_indices = plan.site_indices
        _can_add_terminal_at_anchor(
            tree, selected.anchor;
            added=length(site_indices),
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=murray_transition_diameter_cm) || error(
            "simultaneous root plan violated cumulative supplied capacity " *
            "before commit for source $(source_label)")
        appended = _append_hierarchical_branch!(
            tree, segment_index, collision_state,
            selected.anchor, selected.path_points, length(site_indices),
            plan.root_diameter_cm;
            max_segment_length_cm=max_segment_length_cm,
            domain=domain)
        segment_index = appended.segment_index
        _increment_hierarchical_fixed_ancestors!(
            tree, appended.attachment_vertex, length(site_indices))
        branch_paths += 1
        root_subtrees += 1
        if length(site_indices) == 1
            completed_sites[only(site_indices)] = true
        else
            branchpoint = GrowthAnchor(
                appended.endpoint_vertex, 0,
                tree.vertices[appended.endpoint_vertex])
            children = (
                plan.first_cluster::_PlannedPerfusionCluster,
                plan.second_cluster::_PlannedPerfusionCluster)
            child_order = sort(collect(children); by=child -> (
                -norm(child.centroid_cm - branchpoint.point),
                minimum(child.site_indices)))
            for child in child_order
                _planned_task_heap_push!(pending, _PlannedPerfusionTask(
                    branchpoint, child, source_label, 1,
                    allocate_task_rank!()))
            end
        end
        println("[planned-hierarchy] initialized source=$(source_label) " *
                "sites=$(length(site_indices)) pending=$(length(pending)) " *
                "segments=$(length(tree.segment_start))")
        flush(stdout)
    end
    if checkpoint_enabled
        checkpoint_path = _write_planned_hierarchy_checkpoint!(
            checkpoint_dir::AbstractString, trees;
            task_head=task_head,
            pending=pending,
            next_schedule_rank=next_schedule_rank,
            completed_sites=completed_sites,
            branch_paths=branch_paths,
            root_subtrees=root_subtrees,
            source_territory_count=source_territory_count,
            fixed_reference=fixed_reference,
            planned_frontier_points_cm=planned_frontier_points_cm,
            domain=domain,
            contract=checkpoint_contract,
            keep_last=checkpoint_keep,
            stage=:roots)
        println("[planned-hierarchy] wrote exact checkpoint $(checkpoint_path)")
        flush(stdout)
    end
    else
        println("[planned-hierarchy] resumed completed_tasks=$(task_head - 1) " *
                "pending=$(length(pending)) completed=$(count(completed_sites))/" *
                "$(length(completed_sites)) segments=$(length(tree.segment_start))")
        flush(stdout)
    end

    preparation_worker_count = min(
        Threads.nthreads(), speculative_batch_size,
        max(1, 2 * gpu_device_count))
    route_workspaces = [RouteWorkspace(length(graph.points))
                        for _ in 1:preparation_worker_count]
    length(unique(objectid.(route_workspaces))) == preparation_worker_count ||
        error("speculative hierarchy route workspaces must not alias")
    last_checkpoint_at = time()
    batch_serial = 0
    revalidation_deferrals = 0
    conflict_deferrals = 0
    preparation_nanoseconds = Int64(0)
    conflict_nanoseconds = Int64(0)
    commit_nanoseconds = Int64(0)
    while !isempty(pending)
        batch_serial += 1
        batch_count = min(speculative_batch_size, length(pending))
        tasks = [_planned_task_heap_pop!(pending) for _ in 1:batch_count]
        _assert_disjoint_planned_task_ranges(tasks)
        proposals = Vector{_PreparedPlannedProposal}(undef, batch_count)
        active_workers = min(preparation_worker_count, batch_count)
        screening_clones = [_growth_collision_screening_clone(collision_state)
                            for _ in 1:active_workers]
        preparation_started_at = time_ns()
        @sync for worker_index in 1:active_workers
            let worker = worker_index,
                    workspace = route_workspaces[worker_index],
                    local_collision_state = screening_clones[worker_index]
                Threads.@spawn begin
                    for proposal_index in worker:active_workers:batch_count
                        proposals[proposal_index] = prepare_cluster_root(
                            tasks[proposal_index], workspace,
                            local_collision_state)
                    end
                end
            end
        end
        preparation_nanoseconds += time_ns() - preparation_started_at
        for clone in screening_clones
            _merge_growth_collision_screening_counters!(
                collision_state, clone)
        end

        conflict_started_at = time_ns()
        conflicts = _planned_proposal_conflict_matrix(
            proposals, tree.terminal_diameter_cm)
        selected = BitSet(_select_nonconflicting_growth_proposals(conflicts))
        conflict_nanoseconds += time_ns() - conflict_started_at
        committed_in_batch = 0
        commit_started_at = time_ns()
        for proposal_index in eachindex(proposals)
            task = tasks[proposal_index]
            if proposal_index ∉ selected
                _planned_task_heap_push!(pending, task)
                conflict_deferrals += 1
                continue
            end
            result = commit_prepared_proposal!(proposals[proposal_index])
            if result === nothing
                # Another accepted proposal changed the tree after snapshot
                # preparation. Re-route from the new exact state next wave.
                _planned_task_heap_push!(pending, task)
                revalidation_deferrals += 1
                continue
            end
            committed_in_batch += 1
            task_head += 1
            for child in result.children
                _planned_task_heap_push!(pending, _PlannedPerfusionTask(
                    result.branchpoint::GrowthAnchor, child,
                    task.source_label, task.depth + 1,
                    allocate_task_rank!()))
            end
        end
        commit_nanoseconds += time_ns() - commit_started_at
        committed_in_batch > 0 || error(
            "speculative hierarchy batch made no exact progress")
        completed = count(completed_sites)
        if batch_serial == 1 || batch_serial % 32 == 0 || isempty(pending)
            println("[planned-hierarchy] batch=$(batch_serial) " *
                    "prepared=$(batch_count) committed=$(committed_in_batch) " *
                    "conflict_deferrals=$(conflict_deferrals) " *
                    "revalidation_deferrals=$(revalidation_deferrals) " *
                    "construction_tasks=$(task_head - 1) " *
                    "pending=$(length(pending)) completed=$(completed)/" *
                    "$(length(completed_sites)) " *
                    "segments=$(length(tree.segment_start))")
            flush(stdout)
        end
        if completed > 0 && (completed % 1024 == 0 ||
                completed == length(completed_sites))
            println("[planned-hierarchy] completed=$(completed)/" *
                    "$(length(completed_sites)) tasks=$(task_head - 1) " *
                    "pending=$(length(pending)) segments=$(length(tree.segment_start))")
            flush(stdout)
        end
        if checkpoint_enabled &&
                time() - last_checkpoint_at >= checkpoint_interval
            checkpoint_path = _write_planned_hierarchy_checkpoint!(
                checkpoint_dir::AbstractString, trees;
                task_head=task_head,
                pending=pending,
                next_schedule_rank=next_schedule_rank,
                completed_sites=completed_sites,
                branch_paths=branch_paths,
                root_subtrees=root_subtrees,
                source_territory_count=source_territory_count,
                fixed_reference=fixed_reference,
                planned_frontier_points_cm=planned_frontier_points_cm,
                domain=domain,
                contract=checkpoint_contract,
                keep_last=checkpoint_keep,
                stage=:interval)
            println("[planned-hierarchy] wrote exact checkpoint " *
                    "$(checkpoint_path)")
            flush(stdout)
            last_checkpoint_at = time()
        end
    end

    all(completed_sites) || error(
        "planned hierarchical construction left " *
        "$(count(!, completed_sites)) exact sites unserved")
    if checkpoint_enabled
        checkpoint_path = _write_planned_hierarchy_checkpoint!(
            checkpoint_dir::AbstractString, trees;
            task_head=task_head,
            pending=pending,
            next_schedule_rank=next_schedule_rank,
            completed_sites=completed_sites,
            branch_paths=branch_paths,
            root_subtrees=root_subtrees,
            source_territory_count=source_territory_count,
            fixed_reference=fixed_reference,
            planned_frontier_points_cm=planned_frontier_points_cm,
            domain=domain,
            contract=checkpoint_contract,
            keep_last=checkpoint_keep,
            stage=:complete)
        println("[planned-hierarchy] wrote exact checkpoint $(checkpoint_path)")
        flush(stdout)
    end
    predicted_terminals = _recompute_hierarchical_terminal_counts!(
        tree;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=murray_transition_diameter_cm)
    predicted_terminals == size(planned_frontier_points_cm, 1) || error(
        "hierarchical terminal count $(predicted_terminals) does not match " *
        "the prescribed site count $(size(planned_frontier_points_cm, 1))")
    assert_tree_topology!(tree)
    assert_fixed_segment_geometry_preserved!(tree, fixed_reference)
    assert_fixed_segment_capacity!(
        tree;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=murray_transition_diameter_cm)
    assert_growth_domain!(
        tree, domain;
        max_xcat_entry_gap_cm=max_anchor_gap_cm)

    cross_network_collisions = _growth_affected_external_tree_collisions(
        tree, eachindex(tree.segment_start), external_collision_obstacles)
    external_by_name = Dict(
        String(obstacle.name) => obstacle
        for obstacle in external_collision_obstacles)
    predicted_cross_network_collisions = [collision
        for collision in cross_network_collisions
        if !tree.is_xcat[collision.affected_segment] ||
           !external_by_name[String(collision.other_tree)].tree.is_xcat[
                collision.other_segment]]
    isempty(predicted_cross_network_collisions) || error(
        "planned hierarchy final audit found " *
        "$(length(predicted_cross_network_collisions)) cross-network " *
        "capsule overlaps involving predicted geometry")

    _planned_free_external_gpu_screens!(external_collision_obstacles)
    if collision_state.gpu_state !== nothing &&
            collision_state.gpu_state_owner
        _gpu_free_growth_collision_state!(collision_state.gpu_state)
        collision_state.gpu_state = nothing
    end

    final_index = build_segment_index(tree)
    distance_state = use_gpu ?
        _gpu_init_distance_state(coverage_points_cm) : nothing
    distances_cm = if distance_state !== nothing
        _gpu_full_distance_scan!(distance_state, final_index, 1)
        distances, _ = _gpu_download_distances(distance_state)
        _gpu_free!(distance_state)
        distances
    else
        [_indexed_segment_distance(
            final_index, coverage_points_cm[i, 1],
            coverage_points_cm[i, 2], coverage_points_cm[i, 3])
         for i in axes(coverage_points_cm, 1)]
    end
    p50 = quantile(copy(distances_cm), 0.50)
    p95 = quantile(copy(distances_cm), 0.95)
    maximum_distance = maximum(distances_cm)
    coverage_goal_reached = p95 <= target_p95_distance_cm &&
        maximum_distance <= target_max_distance_cm
    collision_totals = (
        queries=collision_state.gpu_query_count,
        pairs=collision_state.gpu_pair_count,
        seconds=collision_state.gpu_nanoseconds / 1.0e9,
    )
    total_sites = size(planned_frontier_points_cm, 1)
    global_stats = (
        added=total_sites,
        p50=p50,
        p95=p95,
        max=maximum_distance,
        unclaimed_targets=0,
        coverage_points=size(coverage_points_cm, 1),
        planned_frontier_points=total_sites,
        planned_frontier_priority=:hierarchical,
        planned_completion_anchor_search=false,
        planned_completion_ready_anchor_count=0,
        unserved_planned_frontiers=0,
        branch_cap_total=total_sites,
        initial_branch_cap_total=total_sites,
        branch_cap_unfilled=0,
        stop_reason=coverage_goal_reached ?
            "hierarchical_plan_complete" :
            "hierarchical_plan_complete_before_coverage_gate",
        coverage_goal_reached=coverage_goal_reached,
        predicted_terminal_count=predicted_terminals,
        cross_network_predicted_overlap_count=
            length(predicted_cross_network_collisions),
        cross_network_fixed_input_overlap_count=
            length(cross_network_collisions) -
            length(predicted_cross_network_collisions),
        target_p95_distance_cm=target_p95_distance_cm,
        target_max_distance_cm=target_max_distance_cm,
        construction_objective=:minimum_work,
        construction_anchor_candidate_count=root_anchor_candidate_count,
        construction_bifurcation_search_hops=bifurcation_search_hops,
        construction_bifurcation_candidate_count=
            bifurcation_candidate_count,
        construction_comparable_diameter_ratio=NaN,
        construction_comparable_length_ratio=NaN,
        construction_optimize_branchpoint=true,
        construction_anchor_candidates_evaluated=0,
        construction_completion_anchor_candidates_evaluated=0,
        construction_branchpoint_refinement_attempts=branch_paths,
        construction_branchpoint_refinements_selected=branch_paths,
        construction_ranked_candidate_rejections=0,
        construction_ranked_fallback_commits=0,
        nearest_terminal_capacity_ready=true,
        nearest_terminal_load_minimum=0,
        nearest_terminal_load_maximum=0,
        speculative_growth_batch_size=speculative_batch_size,
        gpu_growth_conflict_screening=false,
        planned_construction_batches=batch_serial,
        planned_preparation_workers=preparation_worker_count,
        planned_gpu_device_count=gpu_device_count,
        planned_conflict_deferrals=conflict_deferrals,
        planned_revalidation_deferrals=revalidation_deferrals,
        planned_conflict_backend=:cpu_sweep_exact,
        gpu_collision_queries=collision_totals.queries,
        gpu_collision_pairs=collision_totals.pairs,
        gpu_collision_seconds=collision_totals.seconds,
        growth_prepare_seconds=preparation_nanoseconds / 1.0e9,
        growth_conflict_seconds=conflict_nanoseconds / 1.0e9,
        growth_commit_seconds=commit_nanoseconds / 1.0e9,
        graph_components=graph_diag.components,
        graph_largest_component_nodes=graph_diag.largest_component_nodes,
        graph_largest_component_fraction=graph_diag.largest_component_fraction,
        graph_isolated_nodes=graph_diag.isolated_nodes,
        graph_edges=graph_diag.edges,
        hierarchical_root_subtrees=root_subtrees,
        hierarchical_branch_paths=branch_paths,
        hierarchical_source_territories=source_territory_count,
    )
    tree_stats = (
        terminals=length(_branch_terminals(tree)),
        p50=p50,
        p95=p95,
        max=maximum_distance,
        added=total_sites,
        accepted_paths=branch_paths,
        initial_branch_cap=total_sites,
        branch_cap=total_sites,
        unused_branch_cap=0,
        branch_cap_fraction=1.0,
        initial_territory_points=size(coverage_points_cm, 1),
        initial_territory_fraction=1.0,
        territory_bootstrap_points=0,
        territory_floor_points=0,
        territory_floor_maintenance_points=0,
        territory_points=size(coverage_points_cm, 1),
        territory_fraction=1.0,
        saturated=false,
        stall_rounds=0,
    )
    stats = Dict{String, Any}(
        "__global__" => global_stats,
        tree.name => tree_stats)
    territories = Dict(tree.name => collect(axes(coverage_points_cm, 1)))
    return graph, territories, stats
end
