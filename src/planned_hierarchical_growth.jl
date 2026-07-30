"""
Prospective construction for a fixed outlet plan.

Unlike incremental CCO insertion, this constructor knows every subtree's
terminal demand before drawing its parent vessel. Predicted radii are therefore
final Murray radii at first collision evaluation and never expand into geometry
that was routed under a smaller clearance envelope.
"""

struct _PlannedCompensatedRangeSums
    origin_cm::SVector{3, Float64}
    leaf_count::Int
    leaf_base::Int
    sums_cm::NTuple{3, Vector{Float64}}
end

struct _PlannedPerfusionCluster
    site_order::Vector{Int}
    first_position::Int
    last_position::Int
    centroid_cm::SVector{3, Float64}
    prefix_sums_cm::Union{Nothing, _PlannedCompensatedRangeSums}
    partition_method::Symbol
    ordering_backend::Symbol
end

"""
Compact view of the prescribed sites owned by one hierarchy node.

Every source territory owns one shared permutation. Descendants retain only a
pair of inclusive positions into that permutation, so the live hierarchy uses
O(N) site-index storage instead of copying every subtree's members into an
eager O(N log N) schedule. Recursive PCA nodes reorder only their disjoint
slice. Balanced linear-Morton nodes share a pairwise compensated range tree.
Its O(log N) query avoids subtracting two heart-scale global prefix sums,
which can erase the small coordinate differences of distal ranges.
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
               :prefix_sums_cm, :partition_method, :ordering_backend,
               :site_indices) :
              (:first_position, :last_position, :centroid_cm,
               :partition_method, :ordering_backend, :site_indices)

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

"""
Resumable nearest-source search for a prospective daughter connector.

The state retains the exact nearest-prefix order, conservative GPU screening
results for the current page, and the already certified source prefix. Raising
the requested source limit therefore continues the finite proof instead of
repeating every graph query and collision predicate from the beginning.
"""
mutable struct _ProspectiveJunctionSourceSearch
    nearest_indices::Vector{Int}
    candidate_count::Int
    pending_indices::Vector{Int}
    pending_tree_maybe::Any
    pending_external_maybe::Any
    pending_position::Int
    sources::Vector{Int}
    examined::Int
    eligible::Int
    used_gpu_tree_screen::Bool
    used_gpu_external_screen::Bool
    complete::Bool
end

_ProspectiveJunctionSourceSearch() =
    _ProspectiveJunctionSourceSearch(
        Int[], 0, Int[], nothing, nothing, 1, Int[], 0, 0,
        false, false, false)

"""
One worker-private exact state for prospective root feasibility audits.

The accepted fixed tree is immutable throughout root planning. Reusing one
private clone per logical route worker is therefore equivalent to cloning for
each branchpoint, provided every append is transactionally rolled back before
the next audit. `in_use` makes accidental aliasing a hard error even when Julia
tasks migrate between scheduler threads.
"""
mutable struct _ProspectiveRootAuditScratch
    tree::GrowthTree
    segment_index::SegmentSpatialIndex
    collision_state::GrowthCollisionState
    in_use::Bool
    audit_count::Int
    rebuild_count::Int
end

"""
Exact cache contract for immutable root-planning graph searches.

During the root-planning phase the accepted tree, external obstacles, and
completed-outlet ledger do not change.  A graph edge rejected at a given
finite radius and outlet exemption is therefore rejected for every anchor
under the same contract.  The raw Float64 radius bits prevent accidental
aliasing between Murray radii, while singleton outlets receive independent
contracts because their access-clearance exemption is site-specific.
"""
@inline function _planned_root_route_cache_contract(
        candidate_radius_cm::Float64,
        exact_site::Int)
    isfinite(candidate_radius_cm) && candidate_radius_cm > 0.0 || error(
        "root route-cache radius must be finite and positive")
    exact_site >= 0 || error(
        "root route-cache outlet identifier must be nonnegative")
    return (reinterpret(UInt64, candidate_radius_cm), exact_site)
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

"""
Select the certificate that is allowed to authorize a planned root route.

Serial speculative descendants need the local depth-one look-ahead because
that constructor has no later complete-epoch feasibility proof.  The global
routed backend instead treats the accepted roots as immutable obstacles and
certifies every descendant capsule together before materialization; applying
the local sufficient preflight as an additional necessary condition can reject
a hierarchy that the complete solver can route.
"""
function _planned_root_exit_certificate_mode(
        descendant_construction_backend::Symbol)
    descendant_construction_backend === :serial_speculative &&
        return :local_depth1_preflight
    descendant_construction_backend === :gpu_global_routed &&
        return :complete_global_routed_hierarchy
    error("unsupported descendant construction backend " *
          "$(descendant_construction_backend)")
end

function _planned_root_candidates_overlap(
        first::_PlannedRootCandidate,
        second::_PlannedRootCandidate;
        relative_tolerance::Float64=1.0e-9,
        allow_shared_fixed_xcat_rebase::Bool=false)
    if _growth_proposals_share_mutable_anchor(
            first.anchor, second.anchor)
        rebasable_fixed_segment =
            allow_shared_fixed_xcat_rebase &&
            first.anchor.segment != 0 &&
            first.anchor.segment == second.anchor.segment &&
            first.anchor.segment in first.fixed_ancestor_segments &&
            second.anchor.segment in second.fixed_ancestor_segments
        if !rebasable_fixed_segment ||
                norm(first.anchor.point - second.anchor.point) <=
                    DEGENERATE_SEGMENT_LENGTH_CM
            return true
        end
    end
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

"""Assign globally unique deterministic serials after parallel root planning."""
function _reserial_planned_root_candidate_groups!(
        candidate_groups::Vector{Vector{_PlannedRootCandidate}},
        previous_serial::Int=0)
    serial = previous_serial
    for candidates in candidate_groups
        for position in eachindex(candidates)
            candidate = candidates[position]
            serial += 1
            candidates[position] = _PlannedRootCandidate(
                serial,
                candidate.anchor,
                candidate.path_points,
                candidate.radius_cm,
                candidate.objective,
                candidate.terminal_count,
                candidate.fixed_ancestor_segments)
        end
    end
    return serial
end

"""
Choose one root route per supplied vascular territory before mutating the tree.

The candidate conflict graph is constructed once from radius-inflated AABB
broad-phase pairs. CUDA may conservatively screen that sparse pair list, but
every positive is rechecked by the exact Float64 capsule predicate. With no
choice-dependent fixed-capacity constraint, connected components of the exact
territory conflict graph are independent optimization problems. Deterministic
branch-and-bound is therefore exact on each component instead of exponential
in the total number of anatomical source territories.
"""
function _planned_root_candidate_conflict_graph(
        candidate_groups::Vector{Vector{_PlannedRootCandidate}};
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        gpu_minimum_pairs::Int=512,
        relative_tolerance::Float64=1.0e-9,
        allow_shared_fixed_xcat_rebase::Bool=false)
    group_count = length(candidate_groups)
    candidate_ids_by_group = [Int[] for _ in 1:group_count]
    candidates = _PlannedRootCandidate[]
    candidate_group = Int[]
    for group in eachindex(candidate_groups)
        for candidate in candidate_groups[group]
            push!(candidates, candidate)
            push!(candidate_group, group)
            push!(candidate_ids_by_group[group], length(candidates))
        end
    end
    candidate_count = length(candidates)
    adjacency = [BitSet() for _ in 1:candidate_count]
    candidate_count <= 1 && return (
        candidates=candidates,
        candidate_ids_by_group=candidate_ids_by_group,
        candidate_group=candidate_group,
        adjacency=adjacency,
        group_adjacency=[BitSet() for _ in 1:group_count],
        audit=(valid=true, candidate_count=candidate_count,
            broad_phase_pairs=0, gpu_screened_pairs=0,
            gpu_positive_pairs=0, cpu_exact_pairs=0,
            exact_conflict_pairs=0, direct_anchor_conflict_pairs=0,
            rebasable_shared_fixed_pairs=0, backend=:trivial))

    bounds = Vector{NamedTuple{(:lo, :hi), Tuple{
        SVector{3, Float64}, SVector{3, Float64}}}}(
            undef, candidate_count)
    for candidate_id in 1:candidate_count
        candidate = candidates[candidate_id]
        lo, hi = _growth_proposal_aabb(
            candidate.anchor, candidate.path_points, candidate.radius_cm)
        bounds[candidate_id] = (lo=lo, hi=hi)
    end

    pair_first = Int32[]
    pair_second = Int32[]
    direct_anchor_conflict_pairs = 0
    rebasable_shared_fixed_pairs = 0

    # Mutable-anchor identity is a topological constraint, not a geometric
    # broad-phase condition. Continuous ports on one segment can have disjoint
    # AABBs, so enumerate shared segment/vertex buckets before the sweep.
    mutable_anchor_buckets = Dict{Tuple{Symbol, Int}, Vector{Int}}()
    for candidate_id in eachindex(candidates)
        anchor = candidates[candidate_id].anchor
        key = anchor.segment == 0 ?
            (:vertex, anchor.vertex) : (:segment, anchor.segment)
        push!(get!(mutable_anchor_buckets, key, Int[]), candidate_id)
    end
    for candidate_ids in values(mutable_anchor_buckets)
        length(candidate_ids) <= 1 && continue
        for first_position in 1:(length(candidate_ids) - 1)
            first = candidate_ids[first_position]
            for second_position in (first_position + 1):length(candidate_ids)
                second = candidate_ids[second_position]
                candidate_group[first] == candidate_group[second] && continue
                segment = candidates[first].anchor.segment
                rebasable_fixed_segment =
                    allow_shared_fixed_xcat_rebase && segment != 0 &&
                    segment in candidates[first].fixed_ancestor_segments &&
                    segment in candidates[second].fixed_ancestor_segments &&
                    norm(candidates[first].anchor.point -
                         candidates[second].anchor.point) >
                        DEGENERATE_SEGMENT_LENGTH_CM
                if rebasable_fixed_segment
                    rebasable_shared_fixed_pairs += 1
                else
                    push!(adjacency[first], second)
                    push!(adjacency[second], first)
                    direct_anchor_conflict_pairs += 1
                end
            end
        end
    end

    order = sort(collect(1:candidate_count); by=candidate_id ->
        (bounds[candidate_id].lo[1], candidate_id))
    for first_position in 1:(candidate_count - 1)
        first = order[first_position]
        first_bounds = bounds[first]
        for second_position in (first_position + 1):candidate_count
            second = order[second_position]
            second_bounds = bounds[second]
            second_bounds.lo[1] > first_bounds.hi[1] && break
            candidate_group[first] == candidate_group[second] && continue
            second in adjacency[first] && continue
            (second_bounds.lo[2] > first_bounds.hi[2] ||
             first_bounds.lo[2] > second_bounds.hi[2] ||
             second_bounds.lo[3] > first_bounds.hi[3] ||
             first_bounds.lo[3] > second_bounds.hi[3]) && continue
            ordered_first, ordered_second = minmax(first, second)
            push!(pair_first, Int32(ordered_first))
            push!(pair_second, Int32(ordered_second))
        end
    end
    geometry_pair_count = length(pair_first)
    use_sparse_gpu = use_gpu && gpu_available() &&
        geometry_pair_count >= gpu_minimum_pairs
    gpu_flags = if use_sparse_gpu
        components = [[(
            start=candidate.anchor.point,
            path=candidate.path_points,
            radius=candidate.radius_cm,
        )] for candidate in candidates]
        inputs = _planned_variable_radius_gpu_inputs(components)
        _gpu_variable_radius_conflict_pairs(
            pair_first, pair_second, inputs...;
            relative_tolerance=relative_tolerance,
            gpu_device_count=gpu_device_count)
    else
        trues(geometry_pair_count)
    end
    gpu_positive_pairs = use_sparse_gpu ? count(gpu_flags) : 0
    cpu_exact_pairs = 0
    exact_geometry_conflicts = 0
    for pair in eachindex(pair_first)
        gpu_flags[pair] || continue
        first = Int(pair_first[pair])
        second = Int(pair_second[pair])
        cpu_exact_pairs += 1
        _planned_root_candidates_overlap(
            candidates[first], candidates[second];
            relative_tolerance=relative_tolerance,
            allow_shared_fixed_xcat_rebase=
                allow_shared_fixed_xcat_rebase) || continue
        push!(adjacency[first], second)
        push!(adjacency[second], first)
        exact_geometry_conflicts += 1
    end

    group_adjacency = [BitSet() for _ in 1:group_count]
    for first in 1:candidate_count
        first_group = candidate_group[first]
        for second in adjacency[first]
            second <= first && continue
            second_group = candidate_group[second]
            first_group == second_group && continue
            push!(group_adjacency[first_group], second_group)
            push!(group_adjacency[second_group], first_group)
        end
    end
    return (
        candidates=candidates,
        candidate_ids_by_group=candidate_ids_by_group,
        candidate_group=candidate_group,
        adjacency=adjacency,
        group_adjacency=group_adjacency,
        audit=(
            valid=true,
            candidate_count=candidate_count,
            broad_phase_pairs=
                direct_anchor_conflict_pairs + geometry_pair_count,
            gpu_screened_pairs=use_sparse_gpu ? geometry_pair_count : 0,
            gpu_positive_pairs=gpu_positive_pairs,
            cpu_exact_pairs=cpu_exact_pairs,
            exact_conflict_pairs=
                direct_anchor_conflict_pairs + exact_geometry_conflicts,
            direct_anchor_conflict_pairs=direct_anchor_conflict_pairs,
            rebasable_shared_fixed_pairs=rebasable_shared_fixed_pairs,
            backend=use_sparse_gpu ?
                :single_gpu_sparse_pair_screen_cpu_exact_positive :
                :cpu_sweep_exact,
        ),
    )
end

function _planned_root_group_components(group_adjacency::Vector{BitSet})
    group_count = length(group_adjacency)
    seen = falses(group_count)
    components = Vector{Vector{Int}}()
    for seed in 1:group_count
        seen[seed] && continue
        component = Int[]
        stack = Int[seed]
        seen[seed] = true
        while !isempty(stack)
            group = pop!(stack)
            push!(component, group)
            for neighbor in group_adjacency[group]
                seen[neighbor] && continue
                seen[neighbor] = true
                push!(stack, neighbor)
            end
        end
        sort!(component)
        push!(components, component)
    end
    sort!(components; by=first)
    return components
end

"""Find one pairwise-feasible assignment without optimizing its objective."""
function _planned_first_feasible_root_component!(
        selected_ids::Vector{Int}, component::Vector{Int},
        conflict_graph, active::BitVector)
    group_count = length(conflict_graph.candidate_ids_by_group)
    candidate_count = length(conflict_graph.candidates)
    assigned = falses(group_count)
    blocked_count = zeros(Int, candidate_count)
    available_count = zeros(Int, group_count)
    constraint_weight = zeros(Int, group_count)
    for group in component
        for candidate_id in conflict_graph.candidate_ids_by_group[group]
            active[candidate_id] || continue
            available_count[group] += 1
            for neighbor in conflict_graph.adjacency[candidate_id]
                active[neighbor] && (constraint_weight[group] += 1)
            end
        end
        available_count[group] > 0 || return (
            valid=false, search_nodes=0, conflict_prunes=0,
            forward_prunes=0)
    end

    search_nodes = Ref(0)
    conflict_prunes = Ref(0)
    forward_prunes = Ref(0)
    function search(depth::Int)
        search_nodes[] += 1
        depth > length(component) && return true
        group = 0
        best_available = typemax(Int)
        best_weight = typemin(Int)
        for possible_group in component
            assigned[possible_group] && continue
            available = available_count[possible_group]
            weight = constraint_weight[possible_group]
            if group == 0 || available < best_available ||
                    (available == best_available && weight > best_weight) ||
                    (available == best_available && weight == best_weight &&
                     possible_group < group)
                group = possible_group
                best_available = available
                best_weight = weight
            end
        end
        group != 0 || error(
            "feasible root search lost an unassigned group")
        for candidate_id in conflict_graph.candidate_ids_by_group[group]
            active[candidate_id] || continue
            if blocked_count[candidate_id] != 0
                conflict_prunes[] += 1
                continue
            end
            selected_ids[group] = candidate_id
            assigned[group] = true
            forward_ok = true
            for neighbor in conflict_graph.adjacency[candidate_id]
                active[neighbor] || continue
                neighbor_group = conflict_graph.candidate_group[neighbor]
                if blocked_count[neighbor] == 0
                    available_count[neighbor_group] -= 1
                    !assigned[neighbor_group] &&
                        available_count[neighbor_group] == 0 &&
                        (forward_ok = false)
                end
                blocked_count[neighbor] += 1
            end
            found = forward_ok && search(depth + 1)
            !forward_ok && (forward_prunes[] += 1)
            for neighbor in conflict_graph.adjacency[candidate_id]
                active[neighbor] || continue
                blocked_count[neighbor] -= 1
                if blocked_count[neighbor] == 0
                    available_count[
                        conflict_graph.candidate_group[neighbor]] += 1
                end
            end
            assigned[group] = false
            found && return true
            selected_ids[group] = 0
        end
        return false
    end
    valid = search(1)
    return (valid=valid, search_nodes=search_nodes[],
        conflict_prunes=conflict_prunes[],
        forward_prunes=forward_prunes[])
end

@inline function _planned_root_component_objective(
        selected_ids::Vector{Int}, component::Vector{Int},
        objective_units::Vector{T}) where {T<:Integer}
    total = zero(T)
    for group in component
        candidate_id = selected_ids[group]
        candidate_id != 0 || error(
            "root objective received an unassigned territory")
        total += objective_units[candidate_id]
    end
    return total
end

"""Deterministic feasible 1- and 2-territory objective descent."""
function _planned_improve_feasible_root_assignment!(
        selected_ids::Vector{Int}, conflict_graph, active::BitVector,
        objective_units::Vector{T}, group_adjacency::Vector{BitSet}) where
        {T<:Integer}
    selected = falses(length(conflict_graph.candidates))
    for candidate_id in selected_ids
        candidate_id != 0 || error(
            "root local descent requires a complete feasible assignment")
        selected[candidate_id] = true
    end
    compatible_with_selected(candidate_id::Int) = all(
        neighbor -> !selected[neighbor],
        conflict_graph.adjacency[candidate_id])

    single_switches = 0
    changed = true
    while changed
        changed = false
        for group in eachindex(selected_ids)
            current = selected_ids[group]
            selected[current] = false
            replacement = current
            for candidate_id in conflict_graph.candidate_ids_by_group[group]
                active[candidate_id] || continue
                objective_units[candidate_id] <
                    objective_units[replacement] || continue
                compatible_with_selected(candidate_id) || continue
                replacement = candidate_id
            end
            selected_ids[group] = replacement
            selected[replacement] = true
            if replacement != current
                single_switches += 1
                changed = true
            end
        end
    end

    pair_switches = 0
    changed = true
    while changed
        changed = false
        for first_group in eachindex(selected_ids)
            for second_group in group_adjacency[first_group]
                second_group > first_group || continue
                first_current = selected_ids[first_group]
                second_current = selected_ids[second_group]
                current_sum = objective_units[first_current] +
                    objective_units[second_current]
                selected[first_current] = false
                selected[second_current] = false
                best_first = first_current
                best_second = second_current
                best_sum = current_sum
                for first_id in
                        conflict_graph.candidate_ids_by_group[first_group]
                    active[first_id] || continue
                    compatible_with_selected(first_id) || continue
                    objective_units[first_id] < best_sum || continue
                    for second_id in
                            conflict_graph.candidate_ids_by_group[second_group]
                        active[second_id] || continue
                        trial_sum = objective_units[first_id] +
                            objective_units[second_id]
                        trial_sum < best_sum || continue
                        second_id in conflict_graph.adjacency[first_id] &&
                            continue
                        compatible_with_selected(second_id) || continue
                        best_first = first_id
                        best_second = second_id
                        best_sum = trial_sum
                    end
                end
                selected_ids[first_group] = best_first
                selected_ids[second_group] = best_second
                selected[best_first] = true
                selected[best_second] = true
                if best_sum < current_sum
                    pair_switches += 1
                    changed = true
                end
            end
        end
    end
    return (single_switches=single_switches,
        pair_switches=pair_switches)
end

"""
Optimize a component by branching on conflicting cheapest alternatives.

If two current group minima conflict, every feasible descendant must exclude
at least one. The two exclusion branches are exhaustive. A deterministic node
limit makes this an anytime upper-bound improver; `truncated=false` certifies
the exact component optimum.
"""
function _planned_conflict_branch_root_component!(
        seed_ids::Vector{Int}, component::Vector{Int}, conflict_graph,
        active::BitVector, objective_units::Vector{T};
        maximum_nodes::Int=typemax(Int)) where {T<:Integer}
    maximum_nodes >= 1 || error(
        "maximum root conflict-branch nodes must be positive")
    allowed = copy(active)
    group_count = length(conflict_graph.candidate_ids_by_group)
    minimum_id = zeros(Int, group_count)
    replacement_delta = fill(zero(T), group_count)
    missing_replacement = falses(group_count)
    forward_residual = fill(zero(T), group_count)
    reverse_residual = fill(zero(T), group_count)
    best_ids = copy(seed_ids)
    best_objective = Ref(_planned_root_component_objective(
        seed_ids, component, objective_units))
    search_nodes = Ref(0)
    objective_prunes = Ref(0)
    infeasible_prunes = Ref(0)
    truncated = Ref(false)

    function search()
        search_nodes[] += 1
        if search_nodes[] > maximum_nodes
            truncated[] = true
            return
        end
        floor = zero(T)
        for group in component
            first_id = 0
            second_id = 0
            for candidate_id in conflict_graph.candidate_ids_by_group[group]
                allowed[candidate_id] || continue
                if first_id == 0
                    first_id = candidate_id
                else
                    second_id = candidate_id
                    break
                end
            end
            if first_id == 0
                infeasible_prunes[] += 1
                return
            end
            minimum_id[group] = first_id
            floor += objective_units[first_id]
            missing_replacement[group] = second_id == 0
            replacement_delta[group] = second_id == 0 ? zero(T) :
                objective_units[second_id] - objective_units[first_id]
        end
        if floor >= best_objective[]
            objective_prunes[] += 1
            return
        end
        slack = best_objective[] - floor
        for group in component
            missing_replacement[group] &&
                (replacement_delta[group] = slack)
            forward_residual[group] = replacement_delta[group]
            reverse_residual[group] = replacement_delta[group]
        end

        conflict_count = 0
        branch_first = 0
        branch_second = 0
        branch_penalty = zero(T)
        forward_penalty = zero(T)
        for first_position in 1:(length(component) - 1)
            first_group = component[first_position]
            first_id = minimum_id[first_group]
            for second_position in (first_position + 1):length(component)
                second_group = component[second_position]
                second_id = minimum_id[second_group]
                second_id in conflict_graph.adjacency[first_id] || continue
                conflict_count += 1
                penalty = min(replacement_delta[first_group],
                    replacement_delta[second_group])
                if branch_first == 0 || penalty > branch_penalty ||
                        (penalty == branch_penalty &&
                         (first_group, second_group) <
                         (branch_first, branch_second))
                    branch_first = first_group
                    branch_second = second_group
                    branch_penalty = penalty
                end
                allocation = min(forward_residual[first_group],
                    forward_residual[second_group])
                forward_penalty += allocation
                forward_residual[first_group] -= allocation
                forward_residual[second_group] -= allocation
            end
        end
        if conflict_count == 0
            best_objective[] = floor
            for group in component
                best_ids[group] = minimum_id[group]
            end
            return
        end

        reverse_penalty = zero(T)
        for first_position in length(component):-1:2
            first_group = component[first_position]
            first_id = minimum_id[first_group]
            for second_position in (first_position - 1):-1:1
                second_group = component[second_position]
                second_id = minimum_id[second_group]
                second_id in conflict_graph.adjacency[first_id] || continue
                allocation = min(reverse_residual[first_group],
                    reverse_residual[second_group])
                reverse_penalty += allocation
                reverse_residual[first_group] -= allocation
                reverse_residual[second_group] -= allocation
            end
        end
        floor + max(forward_penalty, reverse_penalty) < best_objective[] ||
            begin
                objective_prunes[] += 1
                return
            end

        first_id = minimum_id[branch_first]
        second_id = minimum_id[branch_second]
        first_delta = replacement_delta[branch_first]
        second_delta = replacement_delta[branch_second]
        if (second_delta, branch_second) < (first_delta, branch_first)
            first_id, second_id = second_id, first_id
        end
        allowed[first_id] = false
        search()
        allowed[first_id] = true
        truncated[] && return
        allowed[second_id] = false
        search()
        allowed[second_id] = true
    end

    search()
    return (best_ids=best_ids, best_objective=best_objective[],
        search_nodes=search_nodes[], objective_prunes=objective_prunes[],
        infeasible_prunes=infeasible_prunes[], truncated=truncated[])
end

"""Improve a feasible assignment with deterministic exact local subproblems."""
function _planned_root_neighborhood_descent!(
        selected_ids::Vector{Int}, components::Vector{Vector{Int}},
        group_adjacency::Vector{BitSet}, conflict_graph,
        active::BitVector, objective_units::Vector{T};
        passes::Int=2, maximum_nodes_per_neighborhood::Int=65_536) where
        {T<:Integer}
    passes >= 0 || error("root neighborhood passes must be nonnegative")
    maximum_nodes_per_neighborhood >= 1 || error(
        "root neighborhood node limit must be positive")
    improvements = 0
    truncated_neighborhoods = 0
    search_nodes = 0
    for _ in 1:passes
        changed = false
        for component in components, center in component
            neighborhood = sort!(collect(union(
                BitSet((center,)), group_adjacency[center])))
            neighborhood_set = BitSet(neighborhood)
            local_active = copy(active)
            for group in neighborhood
                for candidate_id in
                        conflict_graph.candidate_ids_by_group[group]
                    local_active[candidate_id] || continue
                    blocked_outside = false
                    for neighbor in conflict_graph.adjacency[candidate_id]
                        neighbor_group =
                            conflict_graph.candidate_group[neighbor]
                        neighbor_group in neighborhood_set && continue
                        if selected_ids[neighbor_group] == neighbor
                            blocked_outside = true
                            break
                        end
                    end
                    blocked_outside && (local_active[candidate_id] = false)
                end
            end
            all(group -> any(candidate_id -> local_active[candidate_id],
                    conflict_graph.candidate_ids_by_group[group]),
                neighborhood) || error(
                "feasible root assignment lost a local candidate domain")
            old_objective = _planned_root_component_objective(
                selected_ids, neighborhood, objective_units)
            result = _planned_conflict_branch_root_component!(
                selected_ids, neighborhood, conflict_graph, local_active,
                objective_units;
                maximum_nodes=maximum_nodes_per_neighborhood)
            search_nodes += result.search_nodes
            result.truncated && (truncated_neighborhoods += 1)
            result.best_objective < old_objective || continue
            for group in neighborhood
                selected_ids[group] = result.best_ids[group]
            end
            improvements += 1
            changed = true
        end
        changed || break
    end
    return (improvements=improvements,
        truncated_neighborhoods=truncated_neighborhoods,
        search_nodes=search_nodes)
end

"""
Lower-bound a root component with two independently valid packing duals.

The cheapest active candidate of each group defines a baseline. Every conflict
between two baseline candidates forces at least one endpoint group to change.
The fractional packing uses per-group replacement costs as dual capacities.
The pair packing uses exact two-group compatible minima on vertex-disjoint
baseline-conflict edges. Either construction is an admissible lower bound;
their maximum is therefore admissible too.
"""
function _planned_root_component_packing_lower_bound(
        selected_ids::Vector{Int}, component::Vector{Int},
        conflict_graph, active::BitVector,
        objective_units::Vector{T}) where {T<:Integer}
    group_count = length(conflict_graph.candidate_ids_by_group)
    baseline_id = zeros(Int, group_count)
    replacement_delta = fill(zero(T), group_count)
    missing_replacement = falses(group_count)
    floor = zero(T)
    for group in component
        first_id = 0
        second_id = 0
        for candidate_id in conflict_graph.candidate_ids_by_group[group]
            active[candidate_id] || continue
            if first_id == 0
                first_id = candidate_id
            else
                second_id = candidate_id
                break
            end
        end
        first_id != 0 || error(
            "root lower bound received an empty active domain")
        baseline_id[group] = first_id
        floor += objective_units[first_id]
        missing_replacement[group] = second_id == 0
        replacement_delta[group] = second_id == 0 ? zero(T) :
            objective_units[second_id] - objective_units[first_id]
    end
    upper = _planned_root_component_objective(
        selected_ids, component, objective_units)
    upper >= floor || error(
        "feasible root objective is below its unconstrained floor")
    cap = upper - floor
    for group in component
        missing_replacement[group] && (replacement_delta[group] = cap)
    end

    baseline_pairs = Tuple{Int, Int}[]
    pair_penalty_edges = Tuple{T, Int, Int}[]
    for first_position in 1:(length(component) - 1)
        first_group = component[first_position]
        first_id = baseline_id[first_group]
        for second_position in (first_position + 1):length(component)
            second_group = component[second_position]
            second_id = baseline_id[second_group]
            second_id in conflict_graph.adjacency[first_id] || continue
            push!(baseline_pairs, (first_group, second_group))
            pair_found = false
            pair_minimum = zero(T)
            for first_candidate in
                    conflict_graph.candidate_ids_by_group[first_group]
                active[first_candidate] || continue
                for second_candidate in
                        conflict_graph.candidate_ids_by_group[second_group]
                    active[second_candidate] || continue
                    second_candidate in
                        conflict_graph.adjacency[first_candidate] && continue
                    pair_sum = objective_units[first_candidate] +
                        objective_units[second_candidate]
                    if !pair_found || pair_sum < pair_minimum
                        pair_minimum = pair_sum
                        pair_found = true
                    end
                end
            end
            pair_found || error(
                "arc-consistent root groups have no compatible pair")
            pair_penalty = pair_minimum -
                objective_units[first_id] - objective_units[second_id]
            push!(pair_penalty_edges,
                (pair_penalty, first_group, second_group))
        end
    end

    forward_residual = copy(replacement_delta)
    forward_penalty = zero(T)
    for (first_group, second_group) in baseline_pairs
        allocation = min(forward_residual[first_group],
            forward_residual[second_group])
        forward_penalty += allocation
        forward_residual[first_group] -= allocation
        forward_residual[second_group] -= allocation
    end
    reverse_residual = copy(replacement_delta)
    reverse_penalty = zero(T)
    for (first_group, second_group) in Iterators.reverse(baseline_pairs)
        allocation = min(reverse_residual[first_group],
            reverse_residual[second_group])
        reverse_penalty += allocation
        reverse_residual[first_group] -= allocation
        reverse_residual[second_group] -= allocation
    end
    fractional_bound = floor + max(forward_penalty, reverse_penalty)

    sort!(pair_penalty_edges; by=edge ->
        (edge[1], -edge[2], -edge[3]), rev=true)
    matched = falses(group_count)
    pair_penalty = zero(T)
    pair_matching_edges = 0
    for (penalty, first_group, second_group) in pair_penalty_edges
        matched[first_group] && continue
        matched[second_group] && continue
        matched[first_group] = true
        matched[second_group] = true
        pair_penalty += penalty
        pair_matching_edges += 1
    end
    pair_bound = floor + pair_penalty
    lower_bound = max(fractional_bound, pair_bound)
    lower_bound <= upper || error(
        "root packing lower bound exceeds a feasible upper bound")
    return (lower_bound=lower_bound, upper_bound=upper,
        unconstrained_floor=floor,
        baseline_conflicts=length(baseline_pairs),
        pair_matching_edges=pair_matching_edges,
        fractional_bound=fractional_bound,
        pair_bound=pair_bound)
end

function _planned_integer_relative_gap_ppm(
        upper::Integer, lower::Integer)
    upper >= lower || error(
        "root objective upper bound must not be below its lower bound")
    upper == lower && return 0
    lower > 0 || return typemax(Int)
    gap = cld((BigInt(upper) - BigInt(lower)) * BigInt(1_000_000),
        BigInt(lower))
    return gap > typemax(Int) ? typemax(Int) : Int(gap)
end

"""Construct and certify a bounded-gap exact-geometry root assignment."""
function _planned_solve_root_components_with_certified_gap!(
        selected_ids::Vector{Int}, components::Vector{Vector{Int}},
        conflict_graph, active::BitVector,
        objective_units::Vector{T}, group_adjacency::Vector{BitSet};
        maximum_relative_gap_ppm::Int,
        neighborhood_passes::Int,
        neighborhood_node_limit::Int,
        global_node_limit::Int) where {T<:Integer}
    maximum_relative_gap_ppm > 0 || error(
        "certified root gap must be positive in bounded mode")
    first_feasible_nodes = 0
    conflict_prunes = 0
    forward_prunes = 0
    for component in components
        result = _planned_first_feasible_root_component!(
            selected_ids, component, conflict_graph, active)
        first_feasible_nodes += result.search_nodes
        conflict_prunes += result.conflict_prunes
        forward_prunes += result.forward_prunes
        result.valid || return (valid=false, certified=false,
            search_nodes=first_feasible_nodes, objective_prunes=0,
            conflict_prunes=conflict_prunes,
            forward_prunes=forward_prunes)
    end

    improvement = _planned_improve_feasible_root_assignment!(
        selected_ids, conflict_graph, active, objective_units,
        group_adjacency)
    neighborhood = _planned_root_neighborhood_descent!(
        selected_ids, components, group_adjacency, conflict_graph,
        active, objective_units;
        passes=neighborhood_passes,
        maximum_nodes_per_neighborhood=neighborhood_node_limit)
    post_neighborhood_improvement =
        _planned_improve_feasible_root_assignment!(
            selected_ids, conflict_graph, active, objective_units,
            group_adjacency)

    function bounds()
        lower = zero(T)
        upper = zero(T)
        unconstrained_floor = zero(T)
        baseline_conflicts = 0
        pair_matching_edges = 0
        fractional_bound = zero(T)
        pair_bound = zero(T)
        for component in components
            component_bound =
                _planned_root_component_packing_lower_bound(
                    selected_ids, component, conflict_graph, active,
                    objective_units)
            lower += component_bound.lower_bound
            upper += component_bound.upper_bound
            unconstrained_floor += component_bound.unconstrained_floor
            baseline_conflicts += component_bound.baseline_conflicts
            pair_matching_edges += component_bound.pair_matching_edges
            fractional_bound += component_bound.fractional_bound
            pair_bound += component_bound.pair_bound
        end
        return (lower=lower, upper=upper,
            unconstrained_floor=unconstrained_floor,
            baseline_conflicts=baseline_conflicts,
            pair_matching_edges=pair_matching_edges,
            fractional_bound=fractional_bound,
            pair_bound=pair_bound,
            gap_ppm=_planned_integer_relative_gap_ppm(upper, lower))
    end
    certificate = bounds()
    global_search_nodes = 0
    global_objective_prunes = 0
    global_infeasible_prunes = 0
    global_search_truncated = false
    exact_minimum = certificate.upper == certificate.lower
    if certificate.gap_ppm > maximum_relative_gap_ppm
        exact_minimum = true
        for component in components
            result = _planned_conflict_branch_root_component!(
                selected_ids, component, conflict_graph, active,
                objective_units; maximum_nodes=global_node_limit)
            for group in component
                selected_ids[group] = result.best_ids[group]
            end
            global_search_nodes += result.search_nodes
            global_objective_prunes += result.objective_prunes
            global_infeasible_prunes += result.infeasible_prunes
            global_search_truncated |= result.truncated
            exact_minimum &= !result.truncated
        end
        certificate = bounds()
        if exact_minimum
            certificate = merge(certificate, (
                lower=certificate.upper, gap_ppm=0))
        end
    end
    return (valid=true,
        certified=certificate.gap_ppm <= maximum_relative_gap_ppm,
        exact_minimum=exact_minimum,
        search_nodes=first_feasible_nodes + neighborhood.search_nodes +
            global_search_nodes,
        first_feasible_nodes=first_feasible_nodes,
        conflict_prunes=conflict_prunes,
        forward_prunes=forward_prunes,
        objective_prunes=global_objective_prunes,
        infeasible_prunes=global_infeasible_prunes,
        single_switches=improvement.single_switches +
            post_neighborhood_improvement.single_switches,
        pair_switches=improvement.pair_switches +
            post_neighborhood_improvement.pair_switches,
        neighborhood_improvements=neighborhood.improvements,
        neighborhood_search_nodes=neighborhood.search_nodes,
        truncated_neighborhoods=neighborhood.truncated_neighborhoods,
        global_search_nodes=global_search_nodes,
        global_search_truncated=global_search_truncated,
        objective_lower_bound_units=certificate.lower,
        objective_upper_bound_units=certificate.upper,
        unconstrained_floor_units=certificate.unconstrained_floor,
        fractional_packing_bound_units=certificate.fractional_bound,
        pair_packing_bound_units=certificate.pair_bound,
        baseline_conflicts=certificate.baseline_conflicts,
        pair_matching_edges=certificate.pair_matching_edges,
        certified_relative_gap_ppm=certificate.gap_ppm)
end

@inline function _planned_float64_binary_integer(value::Float64)
    value == 0.0 && return (mantissa=UInt64(0), exponent=0)
    bits = reinterpret(UInt64, value)
    fraction_mask = (UInt64(1) << 52) - UInt64(1)
    fraction = bits & fraction_mask
    exponent_bits = (bits >> 52) & UInt64(0x7ff)
    if exponent_bits == 0
        return (mantissa=fraction, exponent=-1074)
    end
    return (
        mantissa=(UInt64(1) << 52) | fraction,
        exponent=Int(exponent_bits) - 1023 - 52,
    )
end

"""Represent every Float64 root objective as an exact common-scale integer."""
function _planned_exact_root_objective_units(conflict_graph)
    terms = [_planned_float64_binary_integer(candidate.objective)
             for candidate in conflict_graph.candidates]
    nonzero_exponents = [term.exponent for term in terms
                         if term.mantissa != 0]
    common_exponent = isempty(nonzero_exponents) ? 0 :
        minimum(nonzero_exponents)
    big_units = Vector{BigInt}(undef, length(terms))
    for index in eachindex(terms)
        term = terms[index]
        big_units[index] = term.mantissa == 0 ? BigInt(0) :
            BigInt(term.mantissa) << (term.exponent - common_exponent)
    end
    maximum_total = BigInt(0)
    for candidate_ids in conflict_graph.candidate_ids_by_group
        group_maximum = BigInt(0)
        for candidate_id in candidate_ids
            big_units[candidate_id] > group_maximum &&
                (group_maximum = big_units[candidate_id])
        end
        maximum_total += group_maximum
    end
    if maximum_total <= BigInt(typemax(UInt128))
        return (
            units=UInt128[UInt128(value) for value in big_units],
            common_exponent=common_exponent,
            backend=:exact_binary_uint128,
        )
    end
    return (
        units=big_units,
        common_exponent=common_exponent,
        backend=:exact_binary_bigint,
    )
end

function _planned_active_conflicts_subset(
        first_id::Int, second_id::Int,
        adjacency::Vector{BitSet}, active::BitVector)
    for neighbor in adjacency[first_id]
        active[neighbor] || continue
        neighbor in adjacency[second_id] || return false
    end
    return true
end

"""
Delete only alternatives proved irrelevant by binary-constraint logic.

Dominance replaces a route by a no-more-expensive route with a subset of its
active conflicts. Arc consistency deletes a route that has no compatible
alternative in one neighboring territory. Both transformations preserve the
exact feasible optimum and are iterated because one deletion may prove
another.
"""
function _planned_reduce_root_candidates!(
        active::BitVector, conflict_graph, objective_units;
        capacity_sensitive::Bool=false)
    dominated = 0
    arc_inconsistent = 0
    changed = true
    while changed
        changed = false
        for candidate_ids in conflict_graph.candidate_ids_by_group
            for second_id in candidate_ids
                active[second_id] || continue
                second = conflict_graph.candidates[second_id]
                for first_id in candidate_ids
                    first_id == second_id && continue
                    active[first_id] || continue
                    first = conflict_graph.candidates[first_id]
                    objective_units[first_id] <=
                        objective_units[second_id] || continue
                    (objective_units[first_id] <
                            objective_units[second_id] ||
                     first.serial < second.serial) || continue
                    capacity_sensitive &&
                        first.fixed_ancestor_segments !=
                            second.fixed_ancestor_segments && continue
                    _planned_active_conflicts_subset(
                        first_id, second_id,
                        conflict_graph.adjacency, active) || continue
                    active[second_id] = false
                    dominated += 1
                    changed = true
                    break
                end
            end
        end
        for candidate_ids in conflict_graph.candidate_ids_by_group
            any(candidate_id -> active[candidate_id], candidate_ids) ||
                return (valid=false, dominated=dominated,
                    arc_inconsistent=arc_inconsistent)
        end
        for (group, candidate_ids) in
                enumerate(conflict_graph.candidate_ids_by_group)
            for candidate_id in candidate_ids
                active[candidate_id] || continue
                supported_everywhere = true
                for other_group in conflict_graph.group_adjacency[group]
                    supported = false
                    for other_id in
                            conflict_graph.candidate_ids_by_group[other_group]
                        active[other_id] || continue
                        other_id in conflict_graph.adjacency[candidate_id] &&
                            continue
                        supported = true
                        break
                    end
                    if !supported
                        supported_everywhere = false
                        break
                    end
                end
                supported_everywhere && continue
                active[candidate_id] = false
                arc_inconsistent += 1
                changed = true
            end
            any(candidate_id -> active[candidate_id], candidate_ids) ||
                return (valid=false, dominated=dominated,
                    arc_inconsistent=arc_inconsistent)
        end
    end
    return (valid=true, dominated=dominated,
        arc_inconsistent=arc_inconsistent)
end

function _planned_active_root_group_adjacency(
        conflict_graph, active::BitVector)
    group_adjacency = [BitSet() for _ in
                       conflict_graph.candidate_ids_by_group]
    for first_id in eachindex(conflict_graph.candidates)
        active[first_id] || continue
        first_group = conflict_graph.candidate_group[first_id]
        for second_id in conflict_graph.adjacency[first_id]
            second_id <= first_id && continue
            active[second_id] || continue
            second_group = conflict_graph.candidate_group[second_id]
            first_group == second_group && continue
            push!(group_adjacency[first_group], second_group)
            push!(group_adjacency[second_group], first_group)
        end
    end
    return group_adjacency
end

"""Solve one exact root-conflict component without per-node allocations."""
function _planned_solve_root_component!(
        selected_ids::Vector{Int}, component::Vector{Int},
        conflict_graph, active::BitVector,
        objective_units::Vector{T},
        fixed_capacity_remaining::Union{Nothing, Vector{Int}},
        fixed_load::Vector{Int}) where {T<:Integer}
    group_count = length(conflict_graph.candidate_ids_by_group)
    candidate_count = length(conflict_graph.candidates)
    assigned = falses(group_count)
    blocked_count = zeros(Int, candidate_count)
    available_count = zeros(Int, group_count)
    constraint_weight = zeros(Int, group_count)
    for group in component
        for candidate_id in conflict_graph.candidate_ids_by_group[group]
            active[candidate_id] || continue
            available_count[group] += 1
            for neighbor in conflict_graph.adjacency[candidate_id]
                active[neighbor] && (constraint_weight[group] += 1)
            end
        end
        available_count[group] > 0 || return (
            valid=false, search_nodes=0, objective_prunes=0,
            conflict_prunes=0, capacity_prunes=0, forward_prunes=0)
    end

    best_ids = zeros(Int, group_count)
    best_found = Ref(false)
    best_objective = Ref(zero(T))
    search_nodes = Ref(0)
    objective_prunes = Ref(0)
    conflict_prunes = Ref(0)
    capacity_prunes = Ref(0)
    forward_prunes = Ref(0)

    function objective_lower_bound()
        total = zero(T)
        for group in component
            candidate_id = selected_ids[group]
            if candidate_id == 0
                for possible_id in
                        conflict_graph.candidate_ids_by_group[group]
                    active[possible_id] || continue
                    blocked_count[possible_id] == 0 || continue
                    candidate_id = possible_id
                    break
                end
            end
            candidate_id != 0 || error(
                "root forward-check count lost an available candidate")
            total += objective_units[candidate_id]
        end
        return total
    end

    absolute_floor = objective_lower_bound()
    function search(depth::Int)
        search_nodes[] += 1
        lower_bound = objective_lower_bound()
        if best_found[] && lower_bound >= best_objective[]
            objective_prunes[] += 1
            return
        end
        if depth > length(component)
            best_found[] = true
            best_objective[] = lower_bound
            for group in component
                best_ids[group] = selected_ids[group]
            end
            return
        end

        group = 0
        best_available = typemax(Int)
        best_weight = typemin(Int)
        for possible_group in component
            assigned[possible_group] && continue
            available = available_count[possible_group]
            weight = constraint_weight[possible_group]
            if group == 0 || available < best_available ||
                    (available == best_available && weight > best_weight) ||
                    (available == best_available && weight == best_weight &&
                     possible_group < group)
                group = possible_group
                best_available = available
                best_weight = weight
            end
        end
        group != 0 || error("root component search lost an unassigned group")

        for candidate_id in conflict_graph.candidate_ids_by_group[group]
            active[candidate_id] || continue
            if blocked_count[candidate_id] != 0
                conflict_prunes[] += 1
                continue
            end
            candidate = conflict_graph.candidates[candidate_id]
            capacity_ok = true
            if fixed_capacity_remaining !== nothing
                for segment in candidate.fixed_ancestor_segments
                    if fixed_load[segment] + candidate.terminal_count >
                            fixed_capacity_remaining[segment]
                        capacity_ok = false
                        break
                    end
                end
            end
            if !capacity_ok
                capacity_prunes[] += 1
                continue
            end

            selected_ids[group] = candidate_id
            assigned[group] = true
            if fixed_capacity_remaining !== nothing
                for segment in candidate.fixed_ancestor_segments
                    fixed_load[segment] += candidate.terminal_count
                end
            end
            forward_ok = true
            for neighbor in conflict_graph.adjacency[candidate_id]
                active[neighbor] || continue
                neighbor_group = conflict_graph.candidate_group[neighbor]
                if blocked_count[neighbor] == 0
                    available_count[neighbor_group] -= 1
                    !assigned[neighbor_group] &&
                        available_count[neighbor_group] == 0 &&
                        (forward_ok = false)
                end
                blocked_count[neighbor] += 1
            end
            if forward_ok
                search(depth + 1)
            else
                forward_prunes[] += 1
            end
            for neighbor in conflict_graph.adjacency[candidate_id]
                active[neighbor] || continue
                blocked_count[neighbor] -= 1
                if blocked_count[neighbor] == 0
                    neighbor_group = conflict_graph.candidate_group[neighbor]
                    available_count[neighbor_group] += 1
                end
            end
            if fixed_capacity_remaining !== nothing
                for segment in candidate.fixed_ancestor_segments
                    fixed_load[segment] -= candidate.terminal_count
                end
            end
            assigned[group] = false
            selected_ids[group] = 0
            best_found[] && best_objective[] == absolute_floor && break
        end
    end
    search(1)
    if best_found[]
        for group in component
            selected_ids[group] = best_ids[group]
        end
    end
    return (
        valid=best_found[],
        search_nodes=search_nodes[],
        objective_prunes=objective_prunes[],
        conflict_prunes=conflict_prunes[],
        capacity_prunes=capacity_prunes[],
        forward_prunes=forward_prunes[],
    )
end

function _select_compatible_planned_roots(
        candidate_groups::Vector{Vector{_PlannedRootCandidate}};
        fixed_capacity_remaining::Union{Nothing, Vector{Int}}=nothing,
        root_capacity_remaining::Int=typemax(Int),
        return_nothing_on_infeasible::Bool=false,
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        gpu_minimum_pairs::Int=512,
        maximum_relative_objective_gap_ppm::Int=0,
        neighborhood_passes::Int=2,
        neighborhood_node_limit::Int=65_536,
        global_conflict_branch_node_limit::Int=500_000,
        diagnostic_ref::Union{Nothing, Base.RefValue}=nothing)
    isempty(candidate_groups) && return _PlannedRootCandidate[]
    all(!isempty, candidate_groups) || error(
        "every planned root territory must have at least one candidate")
    root_capacity_remaining >= 0 || error(
        "planned-root remaining root capacity must be nonnegative")
    maximum_relative_objective_gap_ppm >= 0 || error(
        "planned-root objective gap must be nonnegative")
    neighborhood_passes >= 0 || error(
        "planned-root neighborhood passes must be nonnegative")
    neighborhood_node_limit >= 1 || error(
        "planned-root neighborhood node limit must be positive")
    global_conflict_branch_node_limit >= 1 || error(
        "planned-root global conflict-branch node limit must be positive")
    maximum_relative_objective_gap_ppm > 0 &&
        fixed_capacity_remaining !== nothing && error(
        "certified-gap root selection is unavailable with coupled fixed " *
        "segment capacities; request the exact objective instead")
    group_terminal_counts = Int[]
    for candidates in candidate_groups
        terminal_count = first(candidates).terminal_count
        all(candidate.terminal_count == terminal_count
            for candidate in candidates) || error(
            "root alternatives in one territory must carry equal demand")
        all(isfinite(candidate.objective) && candidate.objective >= 0.0
            for candidate in candidates) || error(
            "planned-root objectives must be finite and nonnegative")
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
    conflict_graph = _planned_root_candidate_conflict_graph(
        candidate_groups;
        use_gpu=use_gpu,
        gpu_device_count=gpu_device_count,
        gpu_minimum_pairs=gpu_minimum_pairs,
        allow_shared_fixed_xcat_rebase=
            fixed_capacity_remaining === nothing)
    exact_objective = _planned_exact_root_objective_units(conflict_graph)
    active = trues(length(conflict_graph.candidates))
    reduction = _planned_reduce_root_candidates!(
        active, conflict_graph, exact_objective.units;
        capacity_sensitive=fixed_capacity_remaining !== nothing)
    active_group_adjacency = _planned_active_root_group_adjacency(
        conflict_graph, active)
    components = fixed_capacity_remaining === nothing ?
        _planned_root_group_components(active_group_adjacency) :
        [collect(eachindex(candidate_groups))]
    selected_ids = zeros(Int, length(candidate_groups))
    fixed_load = fixed_capacity_remaining === nothing ? Int[] :
        zeros(Int, length(fixed_capacity_remaining))
    search_nodes = 0
    objective_prunes = 0
    conflict_prunes = 0
    capacity_prunes = 0
    forward_prunes = 0
    bounded_result = nothing
    if reduction.valid && maximum_relative_objective_gap_ppm > 0
        bounded_result =
            _planned_solve_root_components_with_certified_gap!(
                selected_ids, components, conflict_graph, active,
                exact_objective.units, active_group_adjacency;
                maximum_relative_gap_ppm=
                    maximum_relative_objective_gap_ppm,
                neighborhood_passes=neighborhood_passes,
                neighborhood_node_limit=neighborhood_node_limit,
                global_node_limit=global_conflict_branch_node_limit)
        search_nodes = bounded_result.search_nodes
        objective_prunes = bounded_result.objective_prunes
        conflict_prunes = bounded_result.conflict_prunes
        forward_prunes = bounded_result.forward_prunes
        if !bounded_result.valid
            audit = merge(conflict_graph.audit, (
                valid=false,
                territory_count=length(candidate_groups),
                component_count=length(components),
                largest_component_groups=
                    maximum(length, components; init=0),
                candidate_count_after_reduction=count(active),
                dominated_candidates=reduction.dominated,
                arc_inconsistent_candidates=reduction.arc_inconsistent,
                capacity_factorization=:independent_components,
                search_nodes=search_nodes,
                objective_prunes=objective_prunes,
                conflict_prunes=conflict_prunes,
                capacity_prunes=capacity_prunes,
                forward_prunes=forward_prunes,
                objective_semantics=
                    :exact_binary_sum_of_float64_candidate_objectives,
                exact_objective_backend=exact_objective.backend,
                objective_common_binary_exponent=
                    exact_objective.common_exponent,
                optimality_policy=:certified_relative_gap,
                requested_relative_gap_ppm=
                    maximum_relative_objective_gap_ppm,
                certified_relative_gap_ppm=typemax(Int),
                objective_certificate_valid=false,
                physical_constraints_exact=true,
                exact_float64_minimum=false,
            ))
            diagnostic_ref === nothing || (diagnostic_ref[] = audit)
            return_nothing_on_infeasible && return nothing
            error("no pairwise-clear root-route assignment exists for all " *
                  "supplied vascular territories")
        end
    else
    for component in components
        result = reduction.valid ?
            _planned_solve_root_component!(
                selected_ids, component, conflict_graph, active,
                exact_objective.units,
                fixed_capacity_remaining, fixed_load) :
            (valid=false, search_nodes=0, objective_prunes=0,
             conflict_prunes=0, capacity_prunes=0, forward_prunes=0)
        search_nodes += result.search_nodes
        objective_prunes += result.objective_prunes
        conflict_prunes += result.conflict_prunes
        capacity_prunes += result.capacity_prunes
        forward_prunes += result.forward_prunes
        if !result.valid
            audit = merge(conflict_graph.audit, (
                valid=false,
                territory_count=length(candidate_groups),
                component_count=length(components),
                largest_component_groups=maximum(length, components; init=0),
                candidate_count_after_reduction=count(active),
                dominated_candidates=reduction.dominated,
                arc_inconsistent_candidates=reduction.arc_inconsistent,
                capacity_factorization=
                    fixed_capacity_remaining === nothing ?
                    :independent_components : :disabled_global_capacity,
                search_nodes=search_nodes,
                objective_prunes=objective_prunes,
                conflict_prunes=conflict_prunes,
                capacity_prunes=capacity_prunes,
                forward_prunes=forward_prunes,
                objective_semantics=
                    :exact_binary_sum_of_float64_candidate_objectives,
                exact_objective_backend=exact_objective.backend,
                objective_common_binary_exponent=
                    exact_objective.common_exponent,
                exact_float64_minimum=false,
            ))
            diagnostic_ref === nothing || (diagnostic_ref[] = audit)
            return_nothing_on_infeasible && return nothing
            error("no pairwise-clear root-route assignment exists for all " *
                  "supplied vascular territories")
        end
        for group in component
            if fixed_capacity_remaining !== nothing
                candidate = conflict_graph.candidates[selected_ids[group]]
                for segment in candidate.fixed_ancestor_segments
                    fixed_load[segment] += candidate.terminal_count
                end
            end
        end
    end
    end
    all(!=(0), selected_ids) || error(
        "component root selector omitted a supplied territory")
    selected_objective_units = zero(eltype(exact_objective.units))
    for candidate_id in selected_ids
        selected_objective_units += exact_objective.units[candidate_id]
    end
    objective_lower_bound_units = bounded_result === nothing ?
        selected_objective_units :
        bounded_result.objective_lower_bound_units
    objective_upper_bound_units = bounded_result === nothing ?
        selected_objective_units :
        bounded_result.objective_upper_bound_units
    certified_relative_gap_ppm = bounded_result === nothing ? 0 :
        bounded_result.certified_relative_gap_ppm
    exact_float64_minimum = bounded_result === nothing ? true :
        bounded_result.exact_minimum
    objective_certificate_valid = bounded_result === nothing ? true :
        bounded_result.certified
    audit = merge(conflict_graph.audit, (
        valid=true,
        territory_count=length(candidate_groups),
        component_count=length(components),
        largest_component_groups=maximum(length, components; init=0),
        candidate_count_after_reduction=count(active),
        dominated_candidates=reduction.dominated,
        arc_inconsistent_candidates=reduction.arc_inconsistent,
        capacity_factorization=fixed_capacity_remaining === nothing ?
            :independent_components : :disabled_global_capacity,
        search_nodes=search_nodes,
        objective_prunes=objective_prunes,
        conflict_prunes=conflict_prunes,
        capacity_prunes=capacity_prunes,
        forward_prunes=forward_prunes,
        objective_semantics=
            :exact_binary_sum_of_float64_candidate_objectives,
        exact_objective_backend=exact_objective.backend,
        objective_common_binary_exponent=
            exact_objective.common_exponent,
        optimality_policy=bounded_result === nothing ?
            :exact_global_minimum : :certified_relative_gap,
        requested_relative_gap_ppm=
            maximum_relative_objective_gap_ppm,
        certified_relative_gap_ppm=certified_relative_gap_ppm,
        objective_certificate_valid=objective_certificate_valid,
        objective_lower_bound_units=string(objective_lower_bound_units),
        objective_upper_bound_units=string(objective_upper_bound_units),
        unconstrained_floor_units=bounded_result === nothing ?
            string(selected_objective_units) :
            string(bounded_result.unconstrained_floor_units),
        fractional_packing_bound_units=bounded_result === nothing ?
            string(selected_objective_units) :
            string(bounded_result.fractional_packing_bound_units),
        pair_packing_bound_units=bounded_result === nothing ?
            string(selected_objective_units) :
            string(bounded_result.pair_packing_bound_units),
        baseline_minimum_conflicts=bounded_result === nothing ? 0 :
            bounded_result.baseline_conflicts,
        pair_matching_edges=bounded_result === nothing ? 0 :
            bounded_result.pair_matching_edges,
        first_feasible_nodes=bounded_result === nothing ? search_nodes :
            bounded_result.first_feasible_nodes,
        single_switches=bounded_result === nothing ? 0 :
            bounded_result.single_switches,
        pair_switches=bounded_result === nothing ? 0 :
            bounded_result.pair_switches,
        neighborhood_improvements=bounded_result === nothing ? 0 :
            bounded_result.neighborhood_improvements,
        neighborhood_search_nodes=bounded_result === nothing ? 0 :
            bounded_result.neighborhood_search_nodes,
        truncated_neighborhoods=bounded_result === nothing ? 0 :
            bounded_result.truncated_neighborhoods,
        global_conflict_branch_search_nodes=
            bounded_result === nothing ? 0 :
            bounded_result.global_search_nodes,
        global_conflict_branch_truncated=
            bounded_result === nothing ? false :
            bounded_result.global_search_truncated,
        physical_constraints_exact=true,
        exact_float64_minimum=exact_float64_minimum,
    ))
    diagnostic_ref === nothing || (diagnostic_ref[] = audit)
    if !objective_certificate_valid
        error("planned-root feasible assignment failed its configured exact " *
              "integer objective-gap certificate: certified=" *
              "$(certified_relative_gap_ppm) ppm requested=" *
              "$(maximum_relative_objective_gap_ppm) ppm")
    end
    return _PlannedRootCandidate[
        conflict_graph.candidates[candidate_id]
        for candidate_id in selected_ids]
end

"""
Count pairwise-infeasible root-territory relationships.

Two groups are pairwise feasible if at least one alternative pair is both
capsule-disjoint and within every shared fixed-segment capacity. A positive
pressure is therefore a deterministic certificate that the current coarse
territory cannot participate in any global assignment without refinement.
Zero pressure does not prove global feasibility because three or more loads
may jointly saturate a cut; the exact selector remains the authority.
"""
function _planned_root_group_incompatibility_pressure(
        candidate_groups::Vector{Vector{_PlannedRootCandidate}},
        fixed_capacity_remaining::Union{Nothing, Vector{Int}})
    pressure = zeros(Int, length(candidate_groups))
    for first_group in 1:(length(candidate_groups) - 1)
        for second_group in (first_group + 1):length(candidate_groups)
            pair_feasible = false
            for first in candidate_groups[first_group]
                for second in candidate_groups[second_group]
                    _planned_root_candidates_overlap(
                        first, second;
                        allow_shared_fixed_xcat_rebase=
                            fixed_capacity_remaining === nothing) && continue
                    if fixed_capacity_remaining !== nothing
                        shared_capacity_ok = true
                        for segment in first.fixed_ancestor_segments
                            segment in second.fixed_ancestor_segments || continue
                            if first.terminal_count + second.terminal_count >
                                    fixed_capacity_remaining[segment]
                                shared_capacity_ok = false
                                break
                            end
                        end
                        shared_capacity_ok || continue
                    end
                    pair_feasible = true
                    break
                end
                pair_feasible && break
            end
            pair_feasible && continue
            pressure[first_group] += 1
            pressure[second_group] += 1
        end
    end
    return pressure
end

function _planned_bifurcation_weights(
        first::_PlannedPerfusionCluster,
        second::_PlannedPerfusionCluster,
        terminal_diameter_cm::Float64;
        gamma::Float64,
        proximal_gamma::Float64,
        transition_diameter_cm::Float64)
    return _murray_junction_weights(
        length(first.site_indices), length(second.site_indices),
        terminal_diameter_cm;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
end

function _planned_cluster_range(
        points_cm::Matrix{Float64}, site_order::Vector{Int},
        first_position::Int, last_position::Int;
        prefix_sums_cm::Union{Nothing, _PlannedCompensatedRangeSums}=nothing,
        partition_method::Symbol=:pca_median,
        ordering_backend::Symbol=:recursive_cpu_pca)
    1 <= first_position <= last_position <= length(site_order) || error(
        "planned perfusion cluster range is invalid")
    count = last_position - first_position + 1
    centroid = if count == 1
        index = site_order[first_position]
        SVector{3, Float64}(
            points_cm[index, 1], points_cm[index, 2], points_cm[index, 3])
    elseif prefix_sums_cm === nothing
        total = zeros(Float64, 3)
        for position in first_position:last_position
            index = site_order[position]
            @inbounds for axis in 1:3
                total[axis] += points_cm[index, axis]
            end
        end
        SVector{3, Float64}(total ./ count)
    else
        _planned_compensated_range_centroid(
            prefix_sums_cm, first_position, last_position)
    end
    return _PlannedPerfusionCluster(
        site_order, first_position, last_position, centroid,
        prefix_sums_cm, partition_method, ordering_backend)
end

@inline function _planned_morton_code(
        x::UInt64, y::UInt64, z::UInt64, coordinate_bits::Int)
    result = UInt64(0)
    @inbounds for bit in 0:(coordinate_bits - 1)
        result |= ((x >> bit) & UInt64(1)) << (3bit)
        result |= ((y >> bit) & UInt64(1)) << (3bit + 1)
        result |= ((z >> bit) & UInt64(1)) << (3bit + 2)
    end
    return result
end

@inline function _planned_quantized_coordinate(
        value::Float64, lower::Float64, upper::Float64,
        coordinate_mask::UInt64)
    upper > lower || return UInt64(0)
    normalized = clamp((value - lower) / (upper - lower), 0.0, 1.0)
    return min(UInt64(floor(normalized * Float64(coordinate_mask))),
               coordinate_mask)
end

function _planned_balanced_morton_order(
        points_cm::Matrix{Float64}, indices::Vector{Int};
        use_gpu::Bool=false, gpu_device_count::Int=1)
    isempty(indices) && error("Morton hierarchy cannot order an empty site set")
    maximum_site = maximum(indices)
    maximum_site >= 1 || error("Morton hierarchy site ids must be positive")
    index_bits = max(1, 64 - leading_zeros(UInt64(maximum_site)))
    coordinate_bits = (64 - index_bits) ÷ 3
    coordinate_bits >= 10 || error(
        "site ids leave fewer than ten spatial bits per axis in the UInt64 " *
        "hierarchy key")
    coordinate_bits = min(coordinate_bits, 20)
    coordinate_mask = (UInt64(1) << coordinate_bits) - UInt64(1)
    index_mask = (UInt64(1) << index_bits) - UInt64(1)
    lower = ntuple(axis -> minimum(points_cm[index, axis]
        for index in indices), 3)
    upper = ntuple(axis -> maximum(points_cm[index, axis]
        for index in indices), 3)
    keys = Vector{UInt64}(undef, length(indices))
    Threads.@threads for position in eachindex(indices)
        @inbounds begin
            site = indices[position]
            qx = _planned_quantized_coordinate(
                points_cm[site, 1], lower[1], upper[1], coordinate_mask)
            qy = _planned_quantized_coordinate(
                points_cm[site, 2], lower[2], upper[2], coordinate_mask)
            qz = _planned_quantized_coordinate(
                points_cm[site, 3], lower[3], upper[3], coordinate_mask)
            spatial_code = _planned_morton_code(
                qx, qy, qz, coordinate_bits)
            keys[position] = (spatial_code << index_bits) | UInt64(site)
        end
    end
    sorted_result = nothing
    if use_gpu && gpu_available() && length(keys) >= 4096
        sorted_result = try
            _gpu_sort_unique_spatial_keys(keys, gpu_device_count)
        catch exception
            @warn "multi-GPU spatial hierarchy sort failed; using the bit-identical CPU integer sort" exception=exception
            nothing
        end
    end
    sorted_keys = if sorted_result === nothing
        sort!(keys)
    else
        result = sorted_result.keys
        length(result) == length(keys) || error(
            "GPU spatial-key sort returned the wrong number of keys")
        issorted(result) || error("GPU spatial-key sort is not ordered")
        result
    end
    backend = sorted_result === nothing ? :cpu_uint64_sort :
        Symbol(sorted_result.backend)
    ordered_indices = Vector{Int}(undef, length(sorted_keys))
    seen = falses(size(points_cm, 1))
    @inbounds for position in eachindex(sorted_keys)
        key = sorted_keys[position]
        site = Int(key & index_mask)
        1 <= site <= size(points_cm, 1) || error(
            "spatial hierarchy key decoded an invalid site id")
        seen[site] && error("spatial hierarchy sort duplicated site $(site)")
        qx = _planned_quantized_coordinate(
            points_cm[site, 1], lower[1], upper[1], coordinate_mask)
        qy = _planned_quantized_coordinate(
            points_cm[site, 2], lower[2], upper[2], coordinate_mask)
        qz = _planned_quantized_coordinate(
            points_cm[site, 3], lower[3], upper[3], coordinate_mask)
        expected_key = (_planned_morton_code(
            qx, qy, qz, coordinate_bits) << index_bits) | UInt64(site)
        key == expected_key || error(
            "spatial hierarchy sort corrupted the key for site $(site)")
        seen[site] = true
        ordered_indices[position] = site
    end
    all(seen[index] for index in indices) || error(
        "spatial hierarchy sort omitted an input site")
    return ordered_indices, backend, coordinate_bits
end

function _planned_compensated_range_centroid(
        tree::_PlannedCompensatedRangeSums,
        first_position::Int, last_position::Int)
    1 <= first_position <= last_position <= tree.leaf_count || error(
        "planned compensated centroid range is invalid")
    left = tree.leaf_base + first_position - 1
    right = tree.leaf_base + last_position - 1
    left_total = MVector{3, Float64}(0.0, 0.0, 0.0)
    left_correction = MVector{3, Float64}(0.0, 0.0, 0.0)
    right_total = MVector{3, Float64}(0.0, 0.0, 0.0)
    right_correction = MVector{3, Float64}(0.0, 0.0, 0.0)
    while left <= right
        if isodd(left)
            @inbounds for axis in 1:3
                left_total[axis], left_correction[axis] = _neumaier_add(
                    left_total[axis], left_correction[axis],
                    tree.sums_cm[axis][left])
            end
            left += 1
        end
        if iseven(right)
            @inbounds for axis in 1:3
                # Right-side segment-tree nodes are discovered in reverse
                # spatial order, so keep their compensation independent.
                right_total[axis], right_correction[axis] = _neumaier_add(
                    right_total[axis], right_correction[axis],
                    tree.sums_cm[axis][right])
            end
            right -= 1
        end
        left >>= 1
        right >>= 1
    end
    count = last_position - first_position + 1
    return SVector{3, Float64}(ntuple(axis -> begin
        total, correction = _neumaier_add(
            left_total[axis], left_correction[axis],
            right_total[axis] + right_correction[axis])
        tree.origin_cm[axis] + (total + correction) / count
    end, 3))
end

"""
Build a pairwise range-sum tree around a local coordinate origin.

The historical name is retained for checkpoint field compatibility. This is
not an ordinary prefix sum: no query subtracts two O(N)-magnitude totals.
"""
function _planned_prefix_sums(
        points_cm::Matrix{Float64}, site_order::Vector{Int})
    isempty(site_order) && error(
        "planned compensated range tree cannot be empty")
    lower = ntuple(axis -> minimum(
        points_cm[site, axis] for site in site_order), 3)
    upper = ntuple(axis -> maximum(
        points_cm[site, axis] for site in site_order), 3)
    origin = SVector{3, Float64}(ntuple(
        axis -> lower[axis] + 0.5 * (upper[axis] - lower[axis]), 3))
    leaf_count = length(site_order)
    leaf_base = nextpow(2, leaf_count)
    sums = ntuple(_ -> zeros(Float64, 2leaf_base), 3)
    Threads.@threads for position in eachindex(site_order)
        site = site_order[position]
        leaf = leaf_base + position - 1
        @inbounds for axis in 1:3
            sums[axis][leaf] = points_cm[site, axis] - origin[axis]
        end
    end
    level_first = leaf_base >> 1
    level_last = leaf_base - 1
    while level_first >= 1
        Threads.@threads for node in level_first:level_last
            @inbounds for axis in 1:3
                sums[axis][node] =
                    sums[axis][node << 1] + sums[axis][(node << 1) + 1]
            end
        end
        level_first == 1 && break
        level_last = level_first - 1
        level_first >>= 1
    end
    return _PlannedCompensatedRangeSums(
        origin, leaf_count, leaf_base, sums)
end

function _planned_cluster(
        points_cm::Matrix{Float64}, indices::Vector{Int};
        partition_method::Symbol=:pca_median,
        use_gpu::Bool=false, gpu_device_count::Int=1)
    isempty(indices) && error("planned perfusion cluster cannot be empty")
    partition_method in (:pca_median, :balanced_morton) || error(
        "planned hierarchy partition method must be pca_median or " *
        "balanced_morton")
    site_order = indices
    prefix_sums = nothing
    backend = :recursive_cpu_pca
    if partition_method === :balanced_morton
        site_order, backend, coordinate_bits =
            _planned_balanced_morton_order(
                points_cm, indices;
                use_gpu=use_gpu, gpu_device_count=gpu_device_count)
        prefix_sums = _planned_prefix_sums(points_cm, site_order)
        println("[planned-hierarchy-order] method=balanced_morton " *
                "sites=$(length(site_order)) coordinate_bits=$(coordinate_bits) " *
                "backend=$(backend)")
        flush(stdout)
    end
    return _planned_cluster_range(
        points_cm, site_order, firstindex(site_order), lastindex(site_order);
        prefix_sums_cm=prefix_sums,
        partition_method=partition_method,
        ordering_backend=backend)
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
    if cluster.partition_method === :pca_median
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
        # Preserve the complete deterministic projection order, not merely the
        # two median daughter sets. Descendant reductions depend on summation
        # order, so PCA mode retains its established numerical contract.
        sort!(ordered; by=index -> (
            dot(SVector(points_cm[index, 1], points_cm[index, 2],
                        points_cm[index, 3]) - cluster.centroid_cm, principal),
            index))
    elseif cluster.partition_method === :balanced_morton
        cluster.prefix_sums_cm === nothing && error(
            "balanced Morton cluster is missing its shared prefix sums")
        # The one-time linear spatial order is already locality preserving.
        # A median range split conserves equal terminal demand, has depth
        # ceil(log2(N)), and requires no descendant sort or reduction.
    else
        error("unknown planned hierarchy partition method " *
              string(cluster.partition_method))
    end
    midpoint = count ÷ 2
    midpoint >= 1 || error("planned cluster split produced an empty daughter")
    first_position = cluster.first_position
    split_position = first_position + midpoint - 1
    left = _planned_cluster_range(
        points_cm, cluster.site_order, first_position, split_position;
        prefix_sums_cm=cluster.prefix_sums_cm,
        partition_method=cluster.partition_method,
        ordering_backend=cluster.ordering_backend)
    right = _planned_cluster_range(
        points_cm, cluster.site_order, split_position + 1,
        cluster.last_position;
        prefix_sums_cm=cluster.prefix_sums_cm,
        partition_method=cluster.partition_method,
        ordering_backend=cluster.ordering_backend)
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
        maximum_iterations::Int=32)
    maximum_iterations >= 1 || error(
        "minimum-work bifurcation iteration count must be positive")
    positions = (anchor_cm, first.centroid_cm, second.centroid_cm)
    weights = _planned_bifurcation_weights(
        first, second, terminal_diameter_cm;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
    return _weighted_geometric_median3(
        positions, weights; maximum_iterations=maximum_iterations)
end

function _planned_bifurcation_target_problem(
        anchor_cm::SVector{3, Float64},
        first_cluster::_PlannedPerfusionCluster,
        second_cluster::_PlannedPerfusionCluster,
        terminal_diameter_cm::Float64;
        gamma::Float64,
        proximal_gamma::Float64,
        transition_diameter_cm::Float64)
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
    return positions, weights, desired
end

"""
Return the unconstrained Murray minimum-work bifurcation before route-grid
quantization.  The caller may accept this point only through the ordinary exact
domain, outlet-access, and finite-radius predicates.  `nothing` denotes the
weighted-geometric-median degeneracy in which the optimum coincides too closely
with an incident endpoint and a graph fallback is required.
"""
function _planned_continuous_target_candidate(
        sgrid::GraphSpatialGrid,
        anchor_cm::SVector{3, Float64},
        first_cluster::_PlannedPerfusionCluster,
        second_cluster::_PlannedPerfusionCluster,
        terminal_diameter_cm::Float64;
        gamma::Float64,
        proximal_gamma::Float64,
        transition_diameter_cm::Float64,
        minimum_branch_length_cm::Float64)
    minimum_branch_length_cm > DEGENERATE_SEGMENT_LENGTH_CM || error(
        "planned minimum branch length must exceed the degenerate-edge guard")
    positions, weights, desired = _planned_bifurcation_target_problem(
        anchor_cm, first_cluster, second_cluster, terminal_diameter_cm;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
    all(norm(desired - position) >= minimum_branch_length_cm *
        (1.0 - 1.0e-9) for position in positions) || return nothing
    objective_cm = sum(
        weights[index] * norm(desired - positions[index]) for index in 1:3)
    return (
        point=desired,
        graph_index=first(_nearest_graph_index(sgrid, desired)),
        straight_objective=objective_cm,
        direct_only=true,
    )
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
    positions, weights, desired = _planned_bifurcation_target_problem(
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
                direct_only=false,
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
of only the unsplit chord is insufficient. Ordinary predicted geometry is
checked edge-by-edge with the exact voxel predicate. A fixed-XCAT anchor may
instead contribute one straight, explicitly labelled ingress prefix ending at
the first in-domain path point. That prefix is accepted only when its free
length beyond the connected union of finite-radius XCAT capsules is within the
declared anchor-gap contract. No later edge receives this exception.
"""
function _planned_commit_path_domain_audit(
        domain::VoxelShellDomain,
        start_cm::SVector{3, Float64},
        path_points::Vector{SVector{3, Float64}},
        max_segment_length_cm::Float64;
        tree::Union{Nothing, GrowthTree}=nothing,
        anchor::Union{Nothing, GrowthAnchor}=nothing,
        candidate_radius_cm::Float64=0.0,
        max_anchor_gap_cm::Float64=0.0,
        segment_index=nothing,
        obstacle_radii_cm=nothing,
        maximum_xcat_radius_cm=nothing)
    max_segment_length_cm > 0.0 || error(
        "planned commit segment length must be positive")
    isempty(path_points) && return (
        valid=false,
        invalid_edge=0,
        edge_start=start_cm,
        edge_stop=start_cm,
        committed_points=SVector{3, Float64}[start_cm],
        xcat_ingress_segment_count=0,
        xcat_exit_excess_cm=Inf,
    )
    committed = _densify_path(
        vcat(SVector{3, Float64}[start_cm], path_points),
        max_segment_length_cm)
    for edge in 1:(length(committed) - 1)
        _segment_stays_in_voxel_domain(
            domain, committed[edge], committed[edge + 1]) && continue
        # The only non-myocardial representation admitted by the planned
        # constructor is the one connected exit from supplied XCAT anatomy.
        # Its endpoint is the first original route point, not an arbitrary
        # densified point; all original route geometry after that endpoint is
        # audited normally below.
        special_entry = tree !== nothing && anchor !== nothing &&
            !_point_in_domain(domain, start_cm) &&
            _growth_anchor_matches_tree(tree, anchor) &&
            norm(anchor.point - start_cm) <= DEGENERATE_SEGMENT_LENGTH_CM &&
            _anchor_touches_xcat(tree, anchor) &&
            isfinite(candidate_radius_cm) && candidate_radius_cm > 0.0 &&
            (isfinite(max_anchor_gap_cm) && max_anchor_gap_cm >= 0.0 ||
             max_anchor_gap_cm == Inf) &&
            _point_in_domain(domain, first(path_points))
        if !special_entry
            return (
                valid=false,
                invalid_edge=edge,
                edge_start=committed[edge],
                edge_stop=committed[edge + 1],
                committed_points=committed,
                xcat_ingress_segment_count=0,
                xcat_exit_excess_cm=Inf,
            )
        end

        ingress_endpoint = first(path_points)
        exit_excess_cm = _growth_xcat_exit_excess_length_cm(
            tree, anchor, ingress_endpoint, candidate_radius_cm;
            segment_index=segment_index,
            obstacle_radii_cm=obstacle_radii_cm,
            maximum_xcat_radius_cm=maximum_xcat_radius_cm)
        if exit_excess_cm > max_anchor_gap_cm * (1.0 + 1.0e-9)
            return (
                valid=false,
                invalid_edge=edge,
                edge_start=committed[edge],
                edge_stop=committed[edge + 1],
                committed_points=committed,
                xcat_ingress_segment_count=0,
                xcat_exit_excess_cm=exit_excess_cm,
            )
        end

        ingress_points = _densify_path(
            SVector{3, Float64}[start_cm, ingress_endpoint],
            max_segment_length_cm)
        entered_domain = false
        for ingress_edge in 1:(length(ingress_points) - 1)
            edge_in_domain = _segment_stays_in_voxel_domain(
                domain, ingress_points[ingress_edge],
                ingress_points[ingress_edge + 1])
            if entered_domain && !edge_in_domain
                return (
                    valid=false,
                    invalid_edge=ingress_edge,
                    edge_start=ingress_points[ingress_edge],
                    edge_stop=ingress_points[ingress_edge + 1],
                    committed_points=committed,
                    xcat_ingress_segment_count=0,
                    xcat_exit_excess_cm=exit_excess_cm,
                )
            end
            entered_domain |= edge_in_domain
        end
        tail_points = _densify_path(path_points, max_segment_length_cm)
        committed = vcat(ingress_points, tail_points[2:end])
        ingress_segment_count = length(ingress_points) - 1
        for tail_edge in ingress_segment_count + 1:(length(committed) - 1)
            _segment_stays_in_voxel_domain(
                domain, committed[tail_edge],
                committed[tail_edge + 1]) && continue
            return (
                valid=false,
                invalid_edge=tail_edge,
                edge_start=committed[tail_edge],
                edge_stop=committed[tail_edge + 1],
                committed_points=committed,
                xcat_ingress_segment_count=ingress_segment_count,
                xcat_exit_excess_cm=exit_excess_cm,
            )
        end
        return (
            valid=true,
            invalid_edge=0,
            edge_start=start_cm,
            edge_stop=start_cm,
            committed_points=committed,
            xcat_ingress_segment_count=ingress_segment_count,
            xcat_exit_excess_cm=exit_excess_cm,
        )
    end
    return (
        valid=true,
        invalid_edge=0,
        edge_start=start_cm,
        edge_stop=start_cm,
        committed_points=committed,
        xcat_ingress_segment_count=0,
        xcat_exit_excess_cm=0.0,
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
        max_segment_length_cm::Float64;
        tree::Union{Nothing, GrowthTree}=nothing,
        anchor::Union{Nothing, GrowthAnchor}=nothing,
        candidate_radius_cm::Float64=0.0,
        max_anchor_gap_cm::Float64=0.0,
        segment_index=nothing,
        obstacle_radii_cm=nothing,
        maximum_xcat_radius_cm=nothing)
    original = _remove_degenerate_path_edges(start_cm, path_points)
    isempty(original) && return original
    trimmed = _remove_degenerate_path_edges(
        start_cm, _trim_growth_route_prefix(start_cm, original))
    isempty(trimmed) && return trimmed
    trimmed == original && return original
    trimmed_audit = _planned_commit_path_domain_audit(
        domain, start_cm, trimmed, max_segment_length_cm;
        tree=tree, anchor=anchor,
        candidate_radius_cm=candidate_radius_cm,
        max_anchor_gap_cm=max_anchor_gap_cm,
        segment_index=segment_index,
        obstacle_radii_cm=obstacle_radii_cm,
        maximum_xcat_radius_cm=maximum_xcat_radius_cm)
    trimmed_audit.valid && return trimmed
    original_audit = _planned_commit_path_domain_audit(
        domain, start_cm, original, max_segment_length_cm;
        tree=tree, anchor=anchor,
        candidate_radius_cm=candidate_radius_cm,
        max_anchor_gap_cm=max_anchor_gap_cm,
        segment_index=segment_index,
        obstacle_radii_cm=obstacle_radii_cm,
        maximum_xcat_radius_cm=maximum_xcat_radius_cm)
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
        allow_graph_routing::Bool=true,
        max_anchor_gap_cm::Float64=Inf,
        max_terminal_snap_cm::Float64=Inf,
        max_path_nodes::Int=64,
        max_segment_length_cm::Float64=0.05,
        smooth_passes::Int=0,
        spline_density::Int=1,
        self_clearance_conflict_state_limit::Int=256,
        external_collision_obstacles=(),
        additional_edge_clearance=(edge_start, edge_stop) -> true,
        routing_cache::Union{Nothing, GrowthRoutingCache}=nothing,
        route_field_csr::Union{Nothing, _DomainGraphCSR}=nothing,
        route_source_cache::Union{Nothing,Base.RefValue{Any}}=nothing,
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
        allow_graph_routing || return reject((
            reason=:continuous_minimum_inadmissible,
            anchor=anchor,
            target_cm=target_cm,
            candidate_radius_cm=candidate_radius_cm,
        ))
        active_routing_cache = routing_cache === nothing ?
            GrowthRoutingCache() : routing_cache
        graph_route_diagnostic = Ref{Any}(nothing)
        connector_paths = nothing
        terminal_refinement_diagnostic = nothing
        path_ids = if exact_target
            # A nearest-node snap is not a complete terminal routing method:
            # its one connector can be blocked by the paired venous/arterial
            # outlet even when another portal within the declared snap ball is
            # admissible.  Optimize jointly over every exact anchor connector
            # and every exact terminal connector.  This changes only the
            # discretization of the search, never a physical predicate.
            source_contract = (
                anchor=anchor,
                candidate_radius_cm=candidate_radius_cm,
                max_anchor_gap_cm=max_anchor_gap_cm,
                tree_segment_count=length(tree.segment_start),
                graph_node_count=length(graph.points),
            )
            cached_sources = route_source_cache === nothing ? nothing :
                route_source_cache[]
            if cached_sources !== nothing &&
                    cached_sources.contract != source_contract
                error("growth graph-source cache was reused under a different " *
                      "exact-terminal route contract")
            end
            source_diagnostic = Ref{Any}(nothing)
            if cached_sources === nothing
                sources = _growth_free_graph_sources(
                    graph, domain, tree, segment_index, anchor,
                    candidate_radius_cm,
                    collision_state.obstacle_radii_cm,
                    collision_state.maximum_obstacle_radius_cm,
                    collision_state.maximum_xcat_radius_cm;
                    max_anchor_gap_cm=max_anchor_gap_cm,
                    sgrid=sgrid,
                    collision_state=collision_state,
                    routing_cache=active_routing_cache,
                    external_collision_obstacles=
                        external_collision_obstacles,
                    additional_edge_clearance=additional_edge_clearance,
                    diagnostic_ref=source_diagnostic)
                source_connector_costs_cm = [
                    norm(graph.points[source] - anchor.point)
                    for source in sources]
                route_source_cache === nothing || (route_source_cache[] = (
                    contract=source_contract,
                    sources=sources,
                    connector_costs_cm=source_connector_costs_cm,
                    diagnostic=source_diagnostic[],
                ))
            else
                sources = cached_sources.sources
                source_connector_costs_cm =
                    cached_sources.connector_costs_cm
                source_diagnostic[] = get(
                    cached_sources, :diagnostic, nothing)
            end
            isempty(sources) && return reject((
                reason=:no_free_graph_sources,
                anchor=anchor,
                target_cm=target_cm,
                candidate_radius_cm=candidate_radius_cm,
                source_search=source_diagnostic[],
            ))

            coarse_goals = _planned_terminal_graph_goals(
                tree, segment_index, collision_state,
                graph, sgrid, domain, target_cm,
                candidate_radius_cm, max_terminal_snap_cm;
                external_collision_obstacles=
                    external_collision_obstacles,
                additional_edge_clearance=additional_edge_clearance)
            coarse_route_diagnostic = Ref{Any}(nothing)
            exact_path_ids =
                _planned_shortest_self_clear_path_multi_connector_compact!(
                    route_workspace, graph,
                    sources, source_connector_costs_cm,
                    coarse_goals.indices,
                    coarse_goals.connector_costs_cm,
                    coarse_goals.connector_paths,
                    anchor.point, target_cm,
                    tree, segment_index, collision_state,
                    candidate_radius_cm;
                    external_collision_obstacles=
                        external_collision_obstacles,
                    diagnostic_ref=coarse_route_diagnostic,
                    additional_edge_clearance=additional_edge_clearance,
                    routing_cache=active_routing_cache,
                    route_field_csr=route_field_csr,
                    maximum_conflict_states=
                        self_clearance_conflict_state_limit)
            goals = coarse_goals
            refined_route_diagnostic = Ref{Any}(nothing)
            if isempty(exact_path_ids)
                goals = _planned_refined_terminal_graph_goals(
                    tree, segment_index, collision_state,
                    graph, sgrid, domain, target_cm,
                    candidate_radius_cm, max_terminal_snap_cm;
                    external_collision_obstacles=
                        external_collision_obstacles,
                    additional_edge_clearance=additional_edge_clearance,
                    routing_cache=active_routing_cache)
                terminal_refinement_diagnostic =
                    goals.refinement_diagnostic
                if !isempty(goals.indices)
                    exact_path_ids =
                        _planned_shortest_self_clear_path_multi_connector_compact!(
                            route_workspace, graph,
                            sources, source_connector_costs_cm,
                            goals.indices, goals.connector_costs_cm,
                            goals.connector_paths,
                            anchor.point, target_cm, tree, segment_index,
                            collision_state, candidate_radius_cm;
                            external_collision_obstacles=
                                external_collision_obstacles,
                            diagnostic_ref=refined_route_diagnostic,
                            additional_edge_clearance=
                                additional_edge_clearance,
                            routing_cache=active_routing_cache,
                            route_field_csr=route_field_csr,
                            maximum_conflict_states=
                                self_clearance_conflict_state_limit)
                end
            end
            isempty(exact_path_ids) && return reject((
                reason=:route_empty,
                anchor=anchor,
                target_cm=target_cm,
                candidate_radius_cm=candidate_radius_cm,
                source_search=source_diagnostic[],
                coarse_goal_count=length(coarse_goals.indices),
                refined_goal_count=goals.refinement ?
                    length(goals.indices) : 0,
                coarse_route_diagnostic=coarse_route_diagnostic[],
                refinement_diagnostic=goals.refinement_diagnostic,
                refined_route_diagnostic=refined_route_diagnostic[],
            ))
            connector_paths = goals.connector_paths
            graph_route_diagnostic[] = (
                reason=:ready,
                source_search=source_diagnostic[],
                terminal_refinement=goals.refinement,
                refinement_diagnostic=goals.refinement_diagnostic,
            )
            exact_path_ids
        else
            graph_index = target_graph_index === nothing ?
                first(_nearest_graph_index(sgrid, target_cm)) :
                target_graph_index
            ordinary_path_ids = _growth_shortest_path_astar_compact!(
                route_workspace, graph, sgrid, domain, tree, segment_index,
                anchor, graph_index;
                candidate_radius_cm=candidate_radius_cm,
                max_anchor_gap_cm=max_anchor_gap_cm,
                collision_state=collision_state,
                routing_cache=active_routing_cache,
                source_cache=route_source_cache,
                allow_route_failure_cache=true,
                external_collision_obstacles=external_collision_obstacles,
                additional_edge_clearance=additional_edge_clearance,
                diagnostic_ref=graph_route_diagnostic)
            isempty(ordinary_path_ids) && return reject((
                reason=:route_empty,
                anchor=anchor,
                target_cm=target_cm,
                candidate_radius_cm=candidate_radius_cm,
                graph_route_diagnostic=graph_route_diagnostic[],
            ))
            ordinary_path_ids
        end
        if exact_target
            selected_portal = last(path_ids)
            connector_paths === nothing && error(
                "exact terminal route did not retain connector paths")
            haskey(connector_paths, selected_portal) || error(
                "exact terminal route ended at an unregistered connector portal")
            exact_path = SVector{3, Float64}[
                graph.points[index] for index in path_ids]
            append!(exact_path, connector_paths[selected_portal])
            _remove_degenerate_path_edges(anchor.point, exact_path)
        else
            raw = SVector{3, Float64}[
                graph.points[index] for index in path_ids]
            prepared = _prepare_branch_path(raw, domain;
                max_nodes=max_path_nodes,
                smooth_passes=smooth_passes,
                spline_density=spline_density)
            _planned_domain_admissible_prefix_trim(
                domain, anchor.point, prepared, max_segment_length_cm;
                tree=tree, anchor=anchor,
                candidate_radius_cm=candidate_radius_cm,
                max_anchor_gap_cm=max_anchor_gap_cm,
                segment_index=segment_index,
                obstacle_radii_cm=collision_state.obstacle_radii_cm,
                maximum_xcat_radius_cm=
                    collision_state.maximum_xcat_radius_cm)
        end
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
        domain, anchor.point, path_points, max_segment_length_cm;
        tree=tree, anchor=anchor,
        candidate_radius_cm=candidate_radius_cm,
        max_anchor_gap_cm=max_anchor_gap_cm,
        segment_index=segment_index,
        obstacle_radii_cm=collision_state.obstacle_radii_cm,
        maximum_xcat_radius_cm=collision_state.maximum_xcat_radius_cm)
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
    self_clearance_violation = Ref{Any}(nothing)
    _growth_path_has_self_clearance(
        anchor.point, path_points, candidate_radius_cm;
        violation_ref=self_clearance_violation) || return reject((
            reason=:self_clearance,
            anchor=anchor,
            target_cm=target_cm,
            candidate_radius_cm=candidate_radius_cm,
            violation=self_clearance_violation[],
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
        sgrid::GraphSpatialGrid,
        target_cm::SVector{3, Float64},
        connector_limit_cm::Float64)
    connector_limit_cm >= 0.0 || error(
        "terminal transition radius must be nonnegative")
    length(sgrid.points) == length(graph.points) || error(
        "terminal transition spatial grid does not match the route graph")
    maximum_edge_length_cm = sgrid.maximum_edge_length_cm
    isfinite(maximum_edge_length_cm) && maximum_edge_length_cm >= 0.0 ||
        error("terminal transition query requires a finite graph-edge bound")
    radius2 = connector_limit_cm^2
    tolerance2 = 128.0 * eps(Float64) * max(radius2, 1.0)
    transitions = NamedTuple{
        (:graph_index, :other_graph_index, :point),
        Tuple{Int, Int, SVector{3, Float64}}}[]
    # If segment [a,b] intersects B(t,R), each endpoint is within R+|a-b|
    # of t.  Querying graph vertices out to R+Lmax is therefore a complete
    # broad phase for every crossing edge, but avoids an O(|E|) whole-graph
    # scan for each of millions of possible terminal refinements.
    broad_radius_cm = connector_limit_cm + maximum_edge_length_cm
    broad_radius_cm += 256eps(Float64) * max(broad_radius_cm, 1.0)
    candidate_vertices = _point_grid_radius_candidates(
        sgrid.points, sgrid.grid, target_cm, broad_radius_cm)
    sort!(unique!(candidate_vertices))
    crossing_edges = 0
    for first_graph_index in candidate_vertices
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

# Convenience path for focused callers.  Production constructs the spatial
# grid once and calls the four-argument method above.
function _planned_terminal_edge_transitions(
        graph::DomainGraph,
        target_cm::SVector{3, Float64},
        connector_limit_cm::Float64)
    return _planned_terminal_edge_transitions(
        graph, _build_graph_spatial_grid(graph),
        target_cm, connector_limit_cm)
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
            graph, sgrid, target_cm, connector_limit_cm)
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

"""
Find the globally minimum graph route between admissible off-graph source and
goal connector sets, lazily removing only graph edges that fail the exact
finite-radius predicates.

Both connector costs participate in the A* objective.  Source connectors are
screened by the caller because an attached tree anchor has a connected-lumen
exemption that ordinary graph edges do not; goal connectors are likewise
constructed and screened by the terminal-interface planner.  Every returned
piecewise-linear path is still revalidated by the serial precommit audit.
"""
function _planned_shortest_path_multi_connector_compact!(
        route_workspace::RouteWorkspace,
        graph::DomainGraph,
        sources::Vector{Int},
        source_connector_costs_cm::Vector{Float64},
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
        routing_cache::Union{Nothing, GrowthRoutingCache}=nothing,
        route_field_csr::Union{Nothing, _DomainGraphCSR}=nothing,
        additional_forbidden_edges::Union{Nothing, Set{UInt64}}=nothing)
    report(detail) = begin
        diagnostic_ref === nothing || (diagnostic_ref[] = detail)
        nothing
    end
    if isempty(sources) || isempty(goals)
        report((reason=isempty(sources) ? :no_sources : :no_goals,
                source_count=length(sources), goal_count=length(goals),
                blocked_edge_count=0,
                reroutes=0))
        return Int[]
    end
    length(sources) == length(source_connector_costs_cm) || error(
        "planned source connector count does not match source count")
    length(goals) == length(goal_connector_costs_cm) || error(
        "planned goal connector count does not match goal count")
    exact_forbidden_edges = additional_forbidden_edges === nothing ?
        Set{UInt64}() : additional_forbidden_edges
    constraint_contract = isempty(exact_forbidden_edges) ? nothing :
        sort!(collect(exact_forbidden_edges))
    cache = routing_cache === nothing ? GrowthRoutingCache() : routing_cache
    route_key = _growth_route_cache_key(
        :planned_multi_connector, sources, goals,
        vcat(source_connector_costs_cm, goal_connector_costs_cm),
        target_cm, candidate_radius_cm, 0.0, constraint_contract)
    if route_key in cache.failed_routes
        cache.failed_route_hits += 1
        report((reason=:cached_route_empty,
                source_count=length(sources),
                goal_count=length(goals),
                exact_forbidden_edge_count=length(exact_forbidden_edges),
                blocked_edge_count=length(cache.blocked_edges),
                reroutes=cache.reroutes))
        return Int[]
    end
    cached_candidate = get(cache.successful_routes, route_key, nothing)
    while true
        cache_usable = cached_candidate !== nothing && all(begin
            edge = _route_undirected_edge_key(
                cached_candidate[position], cached_candidate[position + 1])
            edge ∉ cache.blocked_edges && edge ∉ exact_forbidden_edges
        end for position in 1:(length(cached_candidate) - 1))
        path = if cache_usable
            cache.successful_route_hits += 1
            path_from_cache = copy(cached_candidate)
            cached_candidate = nothing
            path_from_cache
        else
            forbidden_edges = isempty(exact_forbidden_edges) ?
                cache.blocked_edges :
                union(cache.blocked_edges, exact_forbidden_edges)
            if route_field_csr !== nothing &&
                    collision_state.gpu_enabled && gpu_available() &&
                    length(graph.points) >= 4_096
                route_field_started_at = time_ns()
                cache.gpu_route_field_calls += 1
                result = try
                    _gpu_certified_shortest_path_candidates(
                        route_field_csr::_DomainGraphCSR,
                        sources, source_connector_costs_cm,
                        goals, goal_connector_costs_cm;
                        forbidden_edges=forbidden_edges)
                finally
                    cache.gpu_route_field_nanoseconds +=
                        time_ns() - route_field_started_at
                end
                result.route_field === nothing ||
                    (cache.gpu_route_field_certified_calls += 1)
                result.path
            else
                astar_started_at = time_ns()
                proposed = _shortest_path_astar_candidates!(
                    route_workspace, graph,
                    sources, source_connector_costs_cm,
                    goals, goal_connector_costs_cm, target_cm;
                    forbidden_edges=forbidden_edges)
                cache.astar_nanoseconds += time_ns() - astar_started_at
                cache.astar_calls += 1
                proposed
            end
        end
        if isempty(path)
            push!(cache.failed_routes, route_key)
            report((
                reason=:route_empty,
                source_count=length(sources),
                goal_count=length(goals),
                exact_forbidden_edge_count=length(exact_forbidden_edges),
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
                source_count=length(sources),
                goal_count=length(goals),
                exact_forbidden_edge_count=length(exact_forbidden_edges),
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

const _PLANNED_ROUTE_PRIMITIVE = Tuple{Symbol, UInt64}

function _planned_route_constraint_key(
        excluded_sources::BitSet,
        excluded_goals::BitSet,
        forbidden_edges::Set{UInt64})
    io = IOBuffer()
    serialize(io, collect(excluded_sources))
    serialize(io, collect(excluded_goals))
    serialize(io, sort!(collect(forbidden_edges)))
    return bytes2hex(SHA.sha256(take!(io)))
end

function _planned_connector_route_geometry(
        graph::DomainGraph,
        path::Vector{Int},
        source_cm::SVector{3, Float64},
        connector_paths::AbstractDict{Int, Vector{SVector{3, Float64}}})
    isempty(path) && return (
        points=SVector{3, Float64}[],
        primitives=_PLANNED_ROUTE_PRIMITIVE[])
    selected_goal = last(path)
    haskey(connector_paths, selected_goal) || error(
        "self-clearance route ended at an unregistered connector portal")
    positions = SVector{3, Float64}[source_cm]
    primitives = _PLANNED_ROUTE_PRIMITIVE[]
    function append_edge!(point::SVector{3, Float64}, primitive)
        norm(point - positions[end]) > DEGENERATE_SEGMENT_LENGTH_CM ||
            return nothing
        push!(positions, point)
        push!(primitives, primitive)
        return nothing
    end
    append_edge!(graph.points[first(path)],
        (:source, UInt64(first(path))))
    for position in 1:(length(path) - 1)
        first_node = path[position]
        second_node = path[position + 1]
        append_edge!(graph.points[second_node],
            (:edge, _route_undirected_edge_key(first_node, second_node)))
    end
    for point in connector_paths[selected_goal]
        append_edge!(point, (:goal, UInt64(selected_goal)))
    end
    length(primitives) == length(positions) - 1 || error(
        "route primitive provenance does not match route geometry")
    return (
        points=positions[2:end],
        primitives=primitives,
    )
end

function _planned_route_self_clearance_conflict(
        graph::DomainGraph,
        path::Vector{Int},
        source_cm::SVector{3, Float64},
        connector_paths::AbstractDict{Int, Vector{SVector{3, Float64}}},
        candidate_radius_cm::Float64)
    geometry = _planned_connector_route_geometry(
        graph, path, source_cm, connector_paths)
    violation = Ref{Any}(nothing)
    _growth_path_has_self_clearance(
        source_cm, geometry.points, candidate_radius_cm;
        violation_ref=violation) && return nothing
    detail = violation[]
    detail === nothing && error(
        "self-clearance rejection did not identify its conflicting edges")
    first_edge = hasproperty(detail, :first_edge) ?
        detail.first_edge : detail.prior_edge
    second_edge = hasproperty(detail, :second_edge) ?
        detail.second_edge : length(geometry.primitives)
    1 <= first_edge <= length(geometry.primitives) || error(
        "self-clearance first-edge provenance is outside the route")
    1 <= second_edge <= length(geometry.primitives) || error(
        "self-clearance second-edge provenance is outside the route")
    return (
        first_primitive=geometry.primitives[first_edge],
        second_primitive=geometry.primitives[second_edge],
        violation=detail,
    )
end

function _planned_connector_route_objective(
        graph::DomainGraph,
        path::Vector{Int},
        sources::Vector{Int},
        source_connector_costs_cm::Vector{Float64},
        goals::Vector{Int},
        goal_connector_costs_cm::Vector{Float64})
    isempty(path) && return Inf
    source_cost = Dict{Int, Float64}()
    for (source, cost) in zip(sources, source_connector_costs_cm)
        source_cost[source] = min(get(source_cost, source, Inf), cost)
    end
    goal_cost = Dict{Int, Float64}()
    for (goal, cost) in zip(goals, goal_connector_costs_cm)
        goal_cost[goal] = min(get(goal_cost, goal, Inf), cost)
    end
    objective = get(source_cost, first(path), Inf) +
        get(goal_cost, last(path), Inf)
    isfinite(objective) || error(
        "routed path endpoints do not belong to the active connector sets")
    for position in 1:(length(path) - 1)
        first_node = path[position]
        second_node = path[position + 1]
        edge_position = findfirst(==(second_node), graph.neighbors[first_node])
        edge_position === nothing && error(
            "routed path contains a non-graph edge")
        objective += graph.costs[first_node][edge_position]
    end
    return objective
end

"""
Return the minimum-objective connector route whose complete finite-radius
polyline is self-clear, subject to a deterministic state limit.

An ordinary A* node label is insufficient because capsule self-clearance is a
path-history constraint. This routine uses conflict-based search. Whenever the
exact CPU audit finds two conflicting route primitives, every feasible route
must omit at least one of them. Two child searches therefore forbid the first
or the second primitive. A primitive is one source connector, one undirected
graph edge, or one terminal connector. The frontier is ordered by the exact A*
objective, so an unlimited search returns the globally minimum feasible route
on the finite graph. Reaching the configured state limit fails closed.
"""
function _planned_shortest_self_clear_path_multi_connector_compact!(
        route_workspace::RouteWorkspace,
        graph::DomainGraph,
        sources::Vector{Int},
        source_connector_costs_cm::Vector{Float64},
        goals::Vector{Int},
        goal_connector_costs_cm::Vector{Float64},
        connector_paths::AbstractDict{Int, Vector{SVector{3, Float64}}},
        source_cm::SVector{3, Float64},
        target_cm::SVector{3, Float64},
        tree::GrowthTree,
        segment_index::SegmentSpatialIndex,
        collision_state::GrowthCollisionState,
        candidate_radius_cm::Float64;
        external_collision_obstacles=(),
        diagnostic_ref=nothing,
        additional_edge_clearance=(edge_start, edge_stop) -> true,
        routing_cache::Union{Nothing, GrowthRoutingCache}=nothing,
        route_field_csr::Union{Nothing, _DomainGraphCSR}=nothing,
        maximum_conflict_states::Int=256)
    maximum_conflict_states >= 1 || error(
        "self-clearance conflict-state limit must be positive")
    length(sources) == length(source_connector_costs_cm) || error(
        "self-clearance source connector count mismatch")
    length(goals) == length(goal_connector_costs_cm) || error(
        "self-clearance goal connector count mismatch")
    allunique(sources) || error(
        "self-clearance routing requires unique source graph nodes")
    allunique(goals) || error(
        "self-clearance routing requires unique goal graph nodes")

    report(detail) = begin
        diagnostic_ref === nothing || (diagnostic_ref[] = detail)
        nothing
    end
    cache = routing_cache === nothing ? GrowthRoutingCache() : routing_cache
    cache.self_clearance_searches += 1
    frontier = NamedTuple[]
    visited = Set{String}()
    generated_states = 0
    physical_route_diagnostics = Any[]
    function record_search!(expanded::Int, conflicts::Int;
                            state_limit_exhausted::Bool=false)
        cache.self_clearance_expanded_states += expanded
        cache.self_clearance_generated_states += generated_states
        cache.self_clearance_conflicts += conflicts
        state_limit_exhausted &&
            (cache.self_clearance_state_limit_exhaustions += 1)
        return nothing
    end

    function solve_state(excluded_sources::BitSet,
                         excluded_goals::BitSet,
                         forbidden_edges::Set{UInt64})
        state_key = _planned_route_constraint_key(
            excluded_sources, excluded_goals, forbidden_edges)
        state_key in visited && return nothing
        push!(visited, state_key)
        source_positions = Int[index for index in eachindex(sources)
                               if sources[index] ∉ excluded_sources]
        goal_positions = Int[index for index in eachindex(goals)
                             if goals[index] ∉ excluded_goals]
        isempty(source_positions) && return nothing
        isempty(goal_positions) && return nothing
        active_sources = sources[source_positions]
        active_source_costs = source_connector_costs_cm[source_positions]
        active_goals = goals[goal_positions]
        active_goal_costs = goal_connector_costs_cm[goal_positions]
        physical_diagnostic = Ref{Any}(nothing)
        path = _planned_shortest_path_multi_connector_compact!(
            route_workspace, graph,
            active_sources, active_source_costs,
            active_goals, active_goal_costs,
            target_cm, tree, segment_index, collision_state,
            candidate_radius_cm;
            external_collision_obstacles=external_collision_obstacles,
            diagnostic_ref=physical_diagnostic,
            additional_edge_clearance=additional_edge_clearance,
            routing_cache=cache,
            route_field_csr=route_field_csr,
            additional_forbidden_edges=forbidden_edges)
        push!(physical_route_diagnostics, physical_diagnostic[])
        isempty(path) && return nothing
        objective = _planned_connector_route_objective(
            graph, path,
            active_sources, active_source_costs,
            active_goals, active_goal_costs)
        generated_states += 1
        return (
            objective=objective,
            state_key=state_key,
            path=path,
            excluded_sources=excluded_sources,
            excluded_goals=excluded_goals,
            forbidden_edges=forbidden_edges,
        )
    end

    root = solve_state(BitSet(), BitSet(), Set{UInt64}())
    if root === nothing
        record_search!(0, 0)
        report((
            reason=:route_empty,
            self_clearance_conflict_states=0,
            physical_route_diagnostics=physical_route_diagnostics,
        ))
        return Int[]
    end
    push!(frontier, root)
    expanded_states = 0
    conflict_count = 0
    while !isempty(frontier)
        sort!(frontier; by=state -> (state.objective, state.state_key))
        state = popfirst!(frontier)
        expanded_states += 1
        conflict = _planned_route_self_clearance_conflict(
            graph, state.path, source_cm, connector_paths,
            candidate_radius_cm)
        if conflict === nothing
            record_search!(expanded_states, conflict_count)
            report((
                reason=:ready,
                self_clearance_conflict_states=expanded_states,
                self_clearance_generated_states=generated_states,
                self_clearance_conflicts=conflict_count,
                self_clearance_objective=state.objective,
                physical_route_diagnostics=physical_route_diagnostics,
            ))
            return state.path
        end
        conflict_count += 1
        if expanded_states >= maximum_conflict_states
            record_search!(expanded_states, conflict_count;
                state_limit_exhausted=true)
            report((
                reason=:self_clearance_state_limit,
                self_clearance_conflict_states=expanded_states,
                self_clearance_generated_states=generated_states,
                self_clearance_conflicts=conflict_count,
                maximum_conflict_states=maximum_conflict_states,
                final_conflict=conflict,
                physical_route_diagnostics=physical_route_diagnostics,
            ))
            return Int[]
        end

        primitives = conflict.first_primitive == conflict.second_primitive ?
            _PLANNED_ROUTE_PRIMITIVE[conflict.first_primitive] :
            _PLANNED_ROUTE_PRIMITIVE[
                conflict.first_primitive, conflict.second_primitive]
        sort!(primitives; by=primitive -> (String(primitive[1]), primitive[2]))
        for primitive in primitives
            excluded_sources = copy(state.excluded_sources)
            excluded_goals = copy(state.excluded_goals)
            forbidden_edges = copy(state.forbidden_edges)
            kind, identifier = primitive
            if kind === :source
                push!(excluded_sources, Int(identifier))
            elseif kind === :goal
                push!(excluded_goals, Int(identifier))
            elseif kind === :edge
                push!(forbidden_edges, identifier)
            else
                error("unknown route self-clearance primitive $(kind)")
            end
            child = solve_state(
                excluded_sources, excluded_goals, forbidden_edges)
            child === nothing || push!(frontier, child)
        end
    end
    record_search!(expanded_states, conflict_count)
    report((
        reason=:self_clearance_route_empty,
        self_clearance_conflict_states=expanded_states,
        self_clearance_generated_states=generated_states,
        self_clearance_conflicts=conflict_count,
        physical_route_diagnostics=physical_route_diagnostics,
    ))
    return Int[]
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
        kwargs...)
    return _planned_shortest_path_multi_connector_compact!(
        route_workspace, graph,
        Int[source_graph_index], Float64[0.0],
        goals, goal_connector_costs_cm, target_cm,
        tree, segment_index, collision_state, candidate_radius_cm;
        kwargs...)
end

"""
Route an exact terminal daughter prospectively from a proposed bifurcation.
The default source is `graph.points[source_graph_index]`.  A continuous
minimum-work bifurcation may instead provide `source_cm_override`, but it is
accepted only as a direct, exactly audited connector when
`allow_graph_routing=false`; an inadmissible continuous connector must fall
back to a graph-node bifurcation rather than silently snapping its source.

The bifurcation is not yet part of `tree`, so every edge uses the ordinary
compact-capsule predicate without a junction exemption. Clearance from the
proposed parent and any sister daughter is checked separately before the
complete local bifurcation is committed.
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
        source_cm_override::Union{Nothing, SVector{3, Float64}}=nothing,
        allow_graph_routing::Bool=true,
        max_terminal_snap_cm::Float64=Inf,
        max_path_nodes::Int=64,
        max_segment_length_cm::Float64=0.05,
        smooth_passes::Int=0,
        spline_density::Int=1,
        self_clearance_conflict_state_limit::Int=256,
        external_collision_obstacles=(),
        additional_edge_clearance=(edge_start, edge_stop) -> true,
        routing_cache::Union{Nothing, GrowthRoutingCache}=nothing,
        route_field_csr::Union{Nothing, _DomainGraphCSR}=nothing,
        refinement_cache::Union{Nothing, Base.RefValue{Any}}=nothing,
        diagnostic_ref=nothing)
    reject(reason) = begin
        diagnostic_ref === nothing || (diagnostic_ref[] = reason)
        nothing
    end
    checkbounds(graph.points, source_graph_index)
    checkbounds(graph.points, target_graph_index)
    source_cm = source_cm_override === nothing ?
        graph.points[source_graph_index] : source_cm_override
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
        allow_graph_routing || return reject((
            reason=:continuous_terminal_inadmissible,
            source_cm=source_cm,
            target_cm=target_cm,
            candidate_radius_cm=candidate_radius_cm,
        ))
        source_cm_override === nothing ||
            norm(source_cm - graph.points[source_graph_index]) <=
                DEGENERATE_SEGMENT_LENGTH_CM || error(
                    "off-grid planned terminal sources cannot enter graph " *
                    "routing; reject the continuous bifurcation first")
        coarse_goals = _planned_terminal_graph_goals(
            tree, segment_index, collision_state,
            graph, sgrid, domain, target_cm,
            candidate_radius_cm, max_terminal_snap_cm;
            external_collision_obstacles=external_collision_obstacles,
            additional_edge_clearance=additional_edge_clearance)
        coarse_route_diagnostic = Ref{Any}(nothing)
        path_ids = _planned_shortest_self_clear_path_multi_connector_compact!(
            route_workspace, graph,
            Int[source_graph_index], Float64[0.0],
            coarse_goals.indices, coarse_goals.connector_costs_cm,
            coarse_goals.connector_paths, source_cm, target_cm,
            tree, segment_index, collision_state,
            candidate_radius_cm;
            external_collision_obstacles=external_collision_obstacles,
            diagnostic_ref=coarse_route_diagnostic,
            additional_edge_clearance=additional_edge_clearance,
            routing_cache=routing_cache,
            route_field_csr=route_field_csr,
            maximum_conflict_states=self_clearance_conflict_state_limit)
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
                path_ids = _planned_shortest_self_clear_path_multi_connector_compact!(
                    route_workspace, graph,
                    Int[source_graph_index], Float64[0.0],
                    goals.indices, goals.connector_costs_cm,
                    goals.connector_paths, source_cm, target_cm,
                    tree, segment_index, collision_state,
                    candidate_radius_cm;
                    external_collision_obstacles=external_collision_obstacles,
                    diagnostic_ref=refined_route_diagnostic,
                    additional_edge_clearance=additional_edge_clearance,
                    routing_cache=routing_cache,
                    route_field_csr=route_field_csr,
                    maximum_conflict_states=
                        self_clearance_conflict_state_limit)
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
        exact_path = SVector{3, Float64}[
            graph.points[index] for index in path_ids]
        append!(exact_path, goals.connector_paths[selected_portal])
        _remove_degenerate_path_edges(source_cm, exact_path)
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
    self_clearance_violation = Ref{Any}(nothing)
    _growth_path_has_self_clearance(
        source_cm, path_points, candidate_radius_cm;
        violation_ref=self_clearance_violation) || return reject((
            reason=:self_clearance,
            source_graph_index=source_graph_index,
            target_cm=target_cm,
            candidate_radius_cm=candidate_radius_cm,
            violation=self_clearance_violation[],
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

function _planned_variable_radius_gpu_inputs(components)
    proposal_count = length(components)
    offsets = Vector{Int32}(undef, proposal_count + 1)
    ax = Float64[]; ay = Float64[]; az = Float64[]
    bx = Float64[]; by = Float64[]; bz = Float64[]
    radii = Float64[]
    for proposal in 1:proposal_count
        offsets[proposal] = Int32(length(ax) + 1)
        for component in components[proposal]
            previous = component.start
            for point in component.path
                push!(ax, previous[1]); push!(ay, previous[2])
                push!(az, previous[3]); push!(bx, point[1])
                push!(by, point[2]); push!(bz, point[3])
                push!(radii, component.radius)
                previous = point
            end
        end
    end
    offsets[end] = Int32(length(ax) + 1)
    length(ax) <= typemax(Int32) || error(
        "planned proposal batch has too many edges for CUDA indexing")
    return (offsets, ax, ay, az, bx, by, bz, radii)
end

"""
Build the exact sparse conflict graph for one speculative snapshot.

An x-axis sweep produces every pair whose radius-inflated boxes overlap.
Capsule intersection implies overlap on all three inflated coordinate
intervals, so pairs rejected by the sweep are mathematically certified clear.
CUDA screens only the remaining sparse pair list; every device positive is
rechecked by the exact Float64 CPU predicate. Mutable-anchor conflicts are
inserted directly. The result is an adjacency list, avoiding the O(B^2) memory
and host scan of a dense speculative batch matrix.
"""
function _planned_proposal_conflict_graph(
        proposals::Vector{_PreparedPlannedProposal},
        terminal_diameter_cm::Float64;
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        gpu_minimum_pairs::Int=512)
    proposal_count = length(proposals)
    adjacency = [BitSet() for _ in 1:proposal_count]
    proposal_count <= 1 && return (
        adjacency=adjacency,
        broad_phase_pairs=0,
        gpu_screened_pairs=0,
        gpu_positive_pairs=0,
        cpu_exact_pairs=0,
        exact_conflict_pairs=0,
        backend=:trivial)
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

    # Conflicting mutations can share an anchor even when their outgoing
    # capsules point in opposite directions and their padded boxes do not
    # overlap. Build those unavoidable graph edges in linear grouping time.
    anchor_groups = Dict{Tuple{Int, Int}, Vector{Int}}()
    for proposal in 1:proposal_count
        anchor = proposals[proposal].task.anchor
        key = anchor.segment != 0 ?
            (1, anchor.segment) : (2, anchor.vertex)
        push!(get!(anchor_groups, key, Int[]), proposal)
    end
    shared_anchor_pairs = 0
    for group in values(anchor_groups)
        length(group) <= 1 && continue
        for first_position in 1:(length(group) - 1)
            first = group[first_position]
            for second_position in (first_position + 1):length(group)
                second = group[second_position]
                push!(adjacency[first], second)
                push!(adjacency[second], first)
                shared_anchor_pairs += 1
            end
        end
    end

    pair_first = Int32[]
    pair_second = Int32[]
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
            second in adjacency[first] && continue
            ordered_first, ordered_second = minmax(first, second)
            push!(pair_first, Int32(ordered_first))
            push!(pair_second, Int32(ordered_second))
        end
    end
    geometry_pair_count = length(pair_first)
    broad_phase_pairs = shared_anchor_pairs + geometry_pair_count
    use_sparse_gpu = use_gpu && gpu_available() &&
        geometry_pair_count >= gpu_minimum_pairs
    gpu_flags = if use_sparse_gpu
        inputs = _planned_variable_radius_gpu_inputs(components)
        _gpu_variable_radius_conflict_pairs(
            pair_first, pair_second, inputs...;
            gpu_device_count=gpu_device_count)
    else
        trues(geometry_pair_count)
    end
    gpu_positive_pairs = use_sparse_gpu ? count(gpu_flags) : 0
    cpu_exact_pairs = 0
    exact_geometry_conflicts = 0
    for pair in eachindex(pair_first)
        gpu_flags[pair] || continue
        first = Int(pair_first[pair])
        second = Int(pair_second[pair])
        cpu_exact_pairs += 1
        any(_planned_components_overlap(first_component, second_component)
            for first_component in components[first]
            for second_component in components[second]) || continue
        push!(adjacency[first], second)
        push!(adjacency[second], first)
        exact_geometry_conflicts += 1
    end
    return (
        adjacency=adjacency,
        broad_phase_pairs=broad_phase_pairs,
        gpu_screened_pairs=use_sparse_gpu ? geometry_pair_count : 0,
        gpu_positive_pairs=gpu_positive_pairs,
        cpu_exact_pairs=cpu_exact_pairs,
        exact_conflict_pairs=shared_anchor_pairs + exact_geometry_conflicts,
        backend=use_sparse_gpu ?
            :multigpu_sparse_pair_screen_cpu_exact_positive :
            :cpu_sweep_exact)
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
        max_anchor_gap_cm::Float64=0.0,
        external_collision_obstacles=(),
        additional_edge_clearance=(edge_start, edge_stop) -> true)
    _growth_anchor_matches_tree(tree, anchor) || return false
    _anchor_accepts_binary_child(tree, anchor) || return false
    audit = _planned_commit_path_domain_audit(
        domain, anchor.point, path, max_segment_length_cm;
        tree=tree, anchor=anchor,
        candidate_radius_cm=candidate_radius_cm,
        max_anchor_gap_cm=max_anchor_gap_cm,
        segment_index=segment_index,
        obstacle_radii_cm=collision_state.obstacle_radii_cm,
        maximum_xcat_radius_cm=collision_state.maximum_xcat_radius_cm)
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

"""
Re-identify the immutable XCAT subsegment containing a planned attachment.

Splitting supplied anatomy preserves its centerline, label, diameter, and XCAT
identity but gives the distal half a new segment identifier. Distinct root
attachments planned against the same original segment are therefore rebased
by their unchanged physical point before serial commit. An ambiguous or lost
point fails closed rather than snapping to a different trunk.
"""
function _planned_rebase_fixed_xcat_anchor(
        tree::GrowthTree, candidate::_PlannedRootCandidate)
    anchor = candidate.anchor
    anchor.segment == 0 && return (anchor=anchor, rebased=false)
    1 <= anchor.segment <= length(tree.segment_start) || error(
        "planned fixed-XCAT anchor references an invalid original segment")
    tree.is_xcat[anchor.segment] &&
        anchor.segment in candidate.fixed_ancestor_segments || error(
        "planned segment anchor is not a certified fixed-XCAT attachment")
    _growth_anchor_matches_tree(tree, anchor) &&
        return (anchor=anchor, rebased=false)

    original_label = tree.segment_label[anchor.segment]
    original_diameter_bits = reinterpret(
        UInt64, tree.segment_diameter_cm[anchor.segment])
    matches = Int[]
    for segment in eachindex(tree.segment_start)
        tree.is_xcat[segment] || continue
        tree.segment_label[segment] == original_label || continue
        reinterpret(UInt64, tree.segment_diameter_cm[segment]) ==
            original_diameter_bits || continue
        start_point = tree.vertices[tree.segment_start[segment]]
        end_point = tree.vertices[tree.segment_end[segment]]
        projection = _closest_point_on_segment_cm(
            anchor.point, start_point, end_point)
        norm(anchor.point - projection) <=
            DEGENERATE_SEGMENT_LENGTH_CM || continue
        norm(anchor.point - start_point) >
            DEGENERATE_SEGMENT_LENGTH_CM || continue
        norm(anchor.point - end_point) >
            DEGENERATE_SEGMENT_LENGTH_CM || continue
        push!(matches, segment)
    end
    length(matches) == 1 || error(
        "planned fixed-XCAT attachment point has $(length(matches)) exact " *
        "subsegment matches after earlier root splits")
    rebased = GrowthAnchor(0, only(matches), anchor.point)
    _growth_anchor_matches_tree(tree, rebased) || error(
        "rebased fixed-XCAT root anchor failed exact centerline identity")
    return (anchor=rebased, rebased=true)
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
        domain::VoxelShellDomain,
        max_anchor_gap_cm::Float64=0.0,
        synchronize_gpu::Bool=true)
    terminal_count >= 1 || error(
        "hierarchical branch terminal count must be positive")
    isfinite(diameter_cm) && diameter_cm > 0.0 || error(
        "hierarchical branch diameter must be finite and positive")
    _growth_anchor_matches_tree(tree, anchor) || error(
        "hierarchical branch anchor became stale")
    _anchor_accepts_binary_child(tree, anchor) || error(
        "hierarchical branch would violate binary topology")
    commit_domain_audit = _planned_commit_path_domain_audit(
        domain, anchor.point, path_points, max_segment_length_cm;
        tree=tree, anchor=anchor,
        candidate_radius_cm=0.5 * diameter_cm,
        max_anchor_gap_cm=max_anchor_gap_cm,
        segment_index=segment_index,
        obstacle_radii_cm=collision_state.obstacle_radii_cm,
        maximum_xcat_radius_cm=collision_state.maximum_xcat_radius_cm)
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
    for (path_segment, point) in enumerate(points)
        push!(tree.vertices, point)
        vertex = length(tree.vertices)
        push!(tree.parent_vertex, previous_vertex)
        push!(tree.incoming_segment, length(tree.segment_start) + 1)
        push!(tree.children, Int[])
        push!(tree.subtree_terminal_count, terminal_count)
        push!(tree.segment_start, previous_vertex)
        push!(tree.segment_end, vertex)
        push!(tree.segment_diameter_cm, diameter_cm)
        push!(tree.segment_label,
            path_segment <= commit_domain_audit.xcat_ingress_segment_count ?
                PREDICTED_XCAT_INGRESS_LABEL : "planned_hierarchy")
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
    collision_update = _update_growth_collision_state!(
        collision_state, tree, commit_info;
        segment_index=segment_index,
        synchronize_gpu=synchronize_gpu)
    return (
        endpoint_vertex=previous_vertex,
        attachment_vertex=attachment_vertex,
        segment_index=segment_index,
        xcat_ingress_segment_count=
            commit_domain_audit.xcat_ingress_segment_count,
        xcat_exit_excess_cm=commit_domain_audit.xcat_exit_excess_cm,
        appended_segments=appended_predicted,
        collision_update=collision_update,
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
    get(payload, "schema_version", 0) == 3 || return false
    get(payload, "base_graph_policy", nothing) ===
        :adjacent_occupied_blocks_exact_domain_v1 || return false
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
            "schema_version" => 3,
            "created_at" => string(Dates.now()),
            "base_graph_policy" =>
                :adjacent_occupied_blocks_exact_domain_v1,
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

@inline function _planned_root_territory_contract(territory)
    return (
        source_id=String(territory.source_id),
        source_label=String(territory.source_label),
        home_segment=Int(territory.home_segment),
        site_indices=collect(Int, territory.site_indices),
    )
end

function _planned_root_territory_shard_prefix(territory_index::Int)
    territory_index >= 1 || error(
        "root-territory checkpoint index must be positive")
    return "hierarchy_root_territory_" *
        lpad(string(territory_index), 8, '0') * "_"
end

"""
Write one completed immutable root-territory plan exactly once.

The content hash is part of the filename, so the restart path can verify the
shard without a mutable whole-schedule manifest.  A territory is written only
after all of its recursive refinements finish; interruption leaves at most an
ignored `.tmp` file and never advertises a partial schedule.
"""
function _write_planned_root_territory_shard!(
        checkpoint_dir::AbstractString,
        territory_index::Int,
        territory,
        root_plans::Vector{NamedTuple},
        candidate_groups::Vector{Vector{_PlannedRootCandidate}},
        static_sha256::String)
    length(root_plans) == length(candidate_groups) || error(
        "root-territory checkpoint plan/candidate counts do not match")
    isempty(root_plans) && error(
        "completed root territory must contain at least one refined plan")
    length(static_sha256) == 64 || error(
        "root-territory checkpoint requires a full static-contract hash")
    payload = Dict{String, Any}(
        "schema_version" => 1,
        "checkpoint_scope" => "exact_planned_root_territory",
        "static_shard_sha256" => static_sha256,
        "territory_index" => territory_index,
        "territory_contract" =>
            _planned_root_territory_contract(territory),
        "root_plans" => root_plans,
        "candidate_groups" => candidate_groups,
    )
    buffer = IOBuffer()
    serialize(buffer, payload)
    bytes = take!(buffer)
    sha256 = bytes2hex(SHA.sha256(bytes))
    prefix = _planned_root_territory_shard_prefix(territory_index)
    existing = filter(name ->
        startswith(name, prefix) && endswith(name, ".jls"),
        readdir(checkpoint_dir))
    if !isempty(existing)
        length(existing) == 1 || error(
            "multiple root-territory checkpoint shards exist for index " *
            "$(territory_index)")
        existing_path = joinpath(checkpoint_dir, only(existing))
        _planned_file_sha256(existing_path) == sha256 || error(
            "existing root-territory checkpoint differs from the exact " *
            "recomputed plan for index $(territory_index)")
        return existing_path
    end
    filename = prefix * sha256[1:16] * ".jls"
    final_path = joinpath(checkpoint_dir, filename)
    temporary_path = final_path * ".tmp"
    open(temporary_path, "w") do io
        write(io, bytes)
    end
    mv(temporary_path, final_path; force=false)
    return final_path
end

"""Load every completed, hash-verified root-territory shard for this run."""
function _load_planned_root_territory_shards(
        checkpoint_dir::AbstractString,
        roots,
        static_sha256::String)
    plans_by_territory = [NamedTuple[] for _ in roots]
    groups_by_territory = [
        Vector{Vector{_PlannedRootCandidate}}() for _ in roots]
    completed = falses(length(roots))
    for territory_index in eachindex(roots)
        prefix = _planned_root_territory_shard_prefix(territory_index)
        filenames = filter(name ->
            startswith(name, prefix) && endswith(name, ".jls"),
            readdir(checkpoint_dir))
        isempty(filenames) && continue
        length(filenames) == 1 || error(
            "multiple root-territory checkpoint shards exist for index " *
            "$(territory_index)")
        filename = only(filenames)
        path = joinpath(checkpoint_dir, filename)
        observed_sha256 = _planned_file_sha256(path)
        hash_suffix = splitext(filename)[1][(lastindex(prefix) + 1):end]
        length(hash_suffix) == 16 &&
            startswith(observed_sha256, hash_suffix) || error(
                "root-territory checkpoint filename hash does not match " *
                "index $(territory_index)")
        payload = open(deserialize, path)
        payload isa Dict{String, Any} || error(
            "root-territory checkpoint has an invalid container")
        get(payload, "schema_version", 0) == 1 &&
            get(payload, "checkpoint_scope", "") ==
                "exact_planned_root_territory" || error(
                    "root-territory checkpoint schema is unsupported")
        get(payload, "static_shard_sha256", "") == static_sha256 || error(
            "root-territory checkpoint static contract does not match")
        get(payload, "territory_index", 0) == territory_index || error(
            "root-territory checkpoint index does not match its filename")
        get(payload, "territory_contract", nothing) ==
            _planned_root_territory_contract(roots[territory_index]) || error(
                "root-territory checkpoint anatomical assignment changed")
        plans = get(payload, "root_plans", nothing)
        groups = get(payload, "candidate_groups", nothing)
        plans isa Vector{NamedTuple} || error(
            "root-territory checkpoint contains invalid plans")
        groups isa Vector{Vector{_PlannedRootCandidate}} || error(
            "root-territory checkpoint contains invalid candidate groups")
        length(plans) == length(groups) && !isempty(plans) || error(
            "root-territory checkpoint plan/candidate counts are invalid")
        plans_by_territory[territory_index] = plans
        groups_by_territory[territory_index] = groups
        completed[territory_index] = true
    end
    return (
        plans=plans_by_territory,
        groups=groups_by_territory,
        completed=completed,
    )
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

"""
    load_completed_planned_hierarchy_tree(checkpoint_dir; expected_tree_name)

Load an exact completed tree from the incremental hierarchy checkpoint shards.
Every referenced shard is schema- and SHA-256-validated. The pointer is
required to remain inside `checkpoint_dir`, the checkpoint must be at the
`:complete` stage, and no pending or incomplete sites are accepted. This is a
read-only reconstruction; it does not resume or modify construction.
"""
function load_completed_planned_hierarchy_tree(
        checkpoint_dir::AbstractString;
        expected_tree_name::Union{Nothing, AbstractString}=nothing)
    directory = normpath(abspath(checkpoint_dir))
    isdir(directory) || error(
        "completed hierarchy checkpoint directory does not exist: $(directory)")
    pointer_path = joinpath(directory, "latest_hierarchy_checkpoint.txt")
    isfile(pointer_path) || error(
        "completed hierarchy checkpoint pointer is missing")
    checkpoint_path = normpath(strip(read(pointer_path, String)))
    isabspath(checkpoint_path) ||
        (checkpoint_path = normpath(joinpath(directory, checkpoint_path)))
    dirname(checkpoint_path) == directory || error(
        "hierarchy checkpoint pointer escapes its declared directory")
    isfile(checkpoint_path) || error(
        "completed hierarchy checkpoint file is missing")
    payload = open(deserialize, checkpoint_path)
    payload isa Dict{String, Any} || error(
        "completed hierarchy checkpoint has an invalid container")
    get(payload, "schema_version", 0) == 5 &&
        get(payload, "checkpoint_scope", "") ==
            "exact_planned_hierarchy_resume" || error(
        "completed hierarchy checkpoint schema is unsupported")
    get(payload, "stage", nothing) === :complete || error(
        "hierarchy checkpoint is not marked complete")
    isempty(get(payload, "pending_tasks", Any[])) || error(
        "completed hierarchy checkpoint still contains pending tasks")
    completed_sites = get(payload, "completed_sites", nothing)
    completed_sites isa BitVector && !isempty(completed_sites) &&
        all(completed_sites) || error(
        "completed hierarchy checkpoint has incomplete prescribed sites")
    loaded_trees = _load_planned_tree_shards(directory, payload)
    length(loaded_trees) == 1 || error(
        "completed hierarchy checkpoint must contain exactly one tree")
    tree = only(values(loaded_trees))
    if expected_tree_name !== nothing
        tree.name == expected_tree_name || error(
            "completed hierarchy tree $(tree.name) does not match " *
            "$(expected_tree_name)")
    end
    assert_tree_topology!(tree)
    return tree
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
                "schema_version" => 3,
                "checkpoint_scope" =>
                    "planned_hierarchy_site_permutation",
                "site_order" => cluster.site_order,
                "prefix_sums_cm" => cluster.prefix_sums_cm,
                "partition_method" => cluster.partition_method,
                "ordering_backend" => cluster.ordering_backend,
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
    permutations = Dict{String, NamedTuple}()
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
        get(permutation_payload, "schema_version", 0) == 3 &&
            get(permutation_payload, "checkpoint_scope", "") ==
                "planned_hierarchy_site_permutation" || error(
            "hierarchy permutation shard schema is unsupported")
        site_order = permutation_payload["site_order"]
        site_order isa Vector{Int} || error(
            "hierarchy permutation shard has an invalid order")
        length(site_order) == descriptor.length || error(
            "hierarchy permutation shard length does not match")
        prefix_sums_cm = get(permutation_payload, "prefix_sums_cm", nothing)
        prefix_sums_cm === nothing ||
            (prefix_sums_cm isa _PlannedCompensatedRangeSums &&
             prefix_sums_cm.leaf_count == length(site_order) &&
             prefix_sums_cm.leaf_base >= prefix_sums_cm.leaf_count &&
             all(length(values) == 2prefix_sums_cm.leaf_base
                 for values in prefix_sums_cm.sums_cm)) || error(
            "hierarchy permutation shard has invalid compensated range sums")
        partition_method = Symbol(get(
            permutation_payload, "partition_method", :pca_median))
        ordering_backend = Symbol(get(
            permutation_payload, "ordering_backend", :recursive_cpu_pca))
        permutations[String(descriptor.sha256)] = (
            site_order=site_order,
            prefix_sums_cm=prefix_sums_cm,
            partition_method=partition_method,
            ordering_backend=ordering_backend,
        )
    end
    pending = _PlannedPerfusionTask[]
    for record in get(payload, "pending_tasks", Any[])
        permutation_sha256 = String(record.permutation_sha256)
        haskey(permutations, permutation_sha256) || error(
            "hierarchy pending task references a missing permutation")
        permutation = permutations[permutation_sha256]
        cluster = _PlannedPerfusionCluster(
            permutation.site_order,
            Int(record.first_position), Int(record.last_position),
            record.centroid_cm, permutation.prefix_sums_cm,
            permutation.partition_method, permutation.ordering_backend)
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
        root_assignment_refinement_count::Int,
        root_assignment_audit,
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
        "root_assignment_refinement_count" =>
            root_assignment_refinement_count,
        "root_assignment_audit" => root_assignment_audit,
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
    assignments = Dict{Tuple{String, Int}, Vector{Int}}()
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
        home_segment = only(candidates).segment
        label = _planned_source_label(
            tree.segment_label[home_segment])::String
        push!(get!(assignments, (label, home_segment), Int[]), site)
    end
    territories = NamedTuple[]
    for ((source_label, home_segment), site_indices) in
            sort!(collect(assignments); by=first)
        push!(territories, (
            source_id="$(source_label)/fixed-segment-$(home_segment)",
            source_label=source_label,
            home_segment=home_segment,
            site_indices=site_indices,
        ))
    end
    return territories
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
                    obstacle.radii_cm;
                    grid_cell_size_cm=index.cell_size,
                    grid_origin_cm=index.origin,
                    grid_dims=index.dims)
            else
                _gpu_init_growth_collision_state_pool(
                    index.ax, index.ay, index.az,
                    index.bx, index.by, index.bz,
                    obstacle.radii_cm, gpu_device_count;
                    grid_cell_size_cm=index.cell_size,
                    grid_origin_cm=index.origin,
                    grid_dims=index.dims)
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

"""
Construct a finite-lumen side-root port on an immutable XCAT segment.

XCAT centerline vertices discretize a smooth supplied vessel; they are not a
finite set of biological branch ports. A nearest-point projection that lands
on such a sampling vertex is therefore moved only along the same supplied
centerline, before routing, to a strictly interior point. The axial guard is
one daughter radius (with a numerical floor), capped at one quarter of the
sampling segment so the displacement is bounded and both split pieces remain
macroscopic. Every route and exact capsule certificate is recomputed from the
returned point; this helper does not repair accepted geometry.
"""
function _planned_fixed_xcat_side_root_anchor(
        tree::GrowthTree, segment::Int, projection_fraction::Real,
        candidate_radius_cm::Float64)
    1 <= segment <= length(tree.segment_start) || error(
        "planned side-root segment is outside the supplied tree")
    tree.is_xcat[segment] || error(
        "planned side-root ports require immutable XCAT segments")
    isfinite(candidate_radius_cm) && candidate_radius_cm > 0.0 || error(
        "planned side-root radius must be finite and positive")
    fraction = Float64(projection_fraction)
    isfinite(fraction) && 0.0 <= fraction <= 1.0 || error(
        "planned side-root projection fraction must be finite and in [0, 1]")

    start_point = tree.vertices[tree.segment_start[segment]]
    stop_point = tree.vertices[tree.segment_end[segment]]
    direction = stop_point - start_point
    segment_length_cm = norm(direction)
    segment_length_cm > 4.0 * DEGENERATE_SEGMENT_LENGTH_CM ||
        return nothing
    axial_guard_cm = min(
        0.25 * segment_length_cm,
        max(candidate_radius_cm,
            2.0 * DEGENERATE_SEGMENT_LENGTH_CM))
    guarded_fraction = axial_guard_cm / segment_length_cm
    safe_fraction = clamp(fraction, guarded_fraction,
        1.0 - guarded_fraction)
    point = start_point + safe_fraction * direction
    _segment_split_is_nondegenerate(tree, segment, point) || return nothing
    return GrowthAnchor(0, segment, point)
end

function _root_anchor_candidates(
        tree::GrowthTree, segment_index::SegmentSpatialIndex,
        target_cm::SVector{3, Float64}, source_label::String,
        terminal_count::Int, diameter_cm::Float64;
        gamma::Float64,
        proximal_gamma::Float64,
        transition_diameter_cm::Float64,
        enforce_fixed_segment_capacity::Bool=true,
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
        anchor = _planned_fixed_xcat_side_root_anchor(
            tree, candidate.segment, candidate.fraction,
            0.5 * diameter_cm)
        anchor === nothing && continue
        _anchor_accepts_binary_child(tree, anchor) || continue
        _can_add_terminal_at_anchor(
            tree, anchor;
            added=terminal_count,
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm,
            enforce_fixed_segment_capacity=
                enforce_fixed_segment_capacity) || continue
        push!(anchors, anchor::GrowthAnchor)
    end
    return anchors
end

"""
Enumerate short, exact XCAT-to-myocardium ingress connectors for one root.

The global routed backend must own the complete load-bearing hierarchy.  A
root candidate therefore ends at a legal nearby route-graph portal instead of
preconstructing a long independent path to the territory centroid.  Every
connector is screened at its final Murray radius against the fixed tree,
opposite-role obstacles, protected outlets, the XCAT-exit contract, and the
voxel domain before it can enter the simultaneous root CSP.
"""
function _planned_global_root_ingress_candidates(
        tree::GrowthTree,
        segment_index::SegmentSpatialIndex,
        collision_state::GrowthCollisionState,
        graph::DomainGraph,
        sgrid::GraphSpatialGrid,
        domain::VoxelShellDomain,
        anchor::GrowthAnchor,
        terminal_count::Int,
        diameter_cm::Float64,
        max_anchor_gap_cm::Float64,
        max_segment_length_cm::Float64;
        source_limit::Int=4,
        routing_cache::Union{Nothing, GrowthRoutingCache}=nothing,
        external_collision_obstacles=(),
        additional_edge_clearance=(edge_start, edge_stop) -> true)
    source_limit >= 1 || error(
        "global root ingress source limit must be positive")
    terminal_count >= 1 || error(
        "global root ingress terminal count must be positive")
    isfinite(diameter_cm) && diameter_cm > 0.0 || error(
        "global root ingress diameter must be finite and positive")
    candidate_radius_cm = 0.5 * diameter_cm
    source_diagnostic = Ref{Any}(nothing)
    sources = _growth_free_graph_sources(
        graph, domain, tree, segment_index, anchor,
        candidate_radius_cm,
        collision_state.obstacle_radii_cm,
        collision_state.maximum_obstacle_radius_cm,
        collision_state.maximum_xcat_radius_cm;
        max_anchor_gap_cm=max_anchor_gap_cm,
        source_limit=source_limit,
        sgrid=sgrid,
        collision_state=collision_state,
        routing_cache=routing_cache,
        external_collision_obstacles=external_collision_obstacles,
        additional_edge_clearance=additional_edge_clearance,
        diagnostic_ref=source_diagnostic)
    work_density = _normalized_minimum_work_density(
        terminal_count, diameter_cm, tree.terminal_diameter_cm)
    candidates = NamedTuple[]
    rejection_counts = Dict{Symbol, Int}()
    for source in sources
        portal = graph.points[source]
        if norm(portal - anchor.point) < DEGENERATE_SEGMENT_LENGTH_CM
            rejection_counts[:degenerate_ingress_connector] =
                get(rejection_counts, :degenerate_ingress_connector, 0) + 1
            continue
        end
        path_points = SVector{3, Float64}[portal]
        commit_audit = _planned_commit_path_domain_audit(
            domain, anchor.point, path_points, max_segment_length_cm;
            tree=tree,
            anchor=anchor,
            candidate_radius_cm=candidate_radius_cm,
            max_anchor_gap_cm=max_anchor_gap_cm,
            segment_index=segment_index,
            obstacle_radii_cm=collision_state.obstacle_radii_cm,
            maximum_xcat_radius_cm=
                collision_state.maximum_xcat_radius_cm)
        if !commit_audit.valid
            rejection_counts[:outside_domain_at_commit_resolution] =
                get(rejection_counts,
                    :outside_domain_at_commit_resolution, 0) + 1
            continue
        end
        _growth_path_has_self_clearance(
            anchor.point, path_points, candidate_radius_cm) || begin
            rejection_counts[:self_clearance] =
                get(rejection_counts, :self_clearance, 0) + 1
            continue
        end
        push!(candidates, (
            anchor=anchor,
            path=path_points,
            objective=work_density * norm(portal - anchor.point),
            graph_source=source,
        ))
    end
    isempty(sources) && (rejection_counts[:no_free_graph_sources] = 1)
    sort!(candidates; by=candidate -> (
        candidate.objective, candidate.graph_source))
    return (
        candidates=candidates,
        rejection_counts=rejection_counts,
        source_diagnostic=source_diagnostic[],
        requested_sources=source_limit,
        returned_sources=length(sources),
    )
end

"""
Construct one connected vascular tree for an exact outlet plan using final-load
hierarchical branches. A nearest-fixed-segment Voronoi atlas distributes demand
along the full supplied centerline instead of duplicating each named anatomical
trunk with one synthetic root. The declared partition method proposes
deterministic balanced equal-demand subtrees; all geometry still passes the same
prospective physical predicates.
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
        self_clearance_conflict_state_limit::Int=256,
        target_p95_distance_cm::Float64=Inf,
        target_max_distance_cm::Float64=Inf,
        max_anchor_gap_cm::Float64=Inf,
        max_terminal_snap_cm::Float64=Inf,
        use_gpu::Bool=gpu_available(),
        gpu_device_count::Int=1,
        speculative_batch_size::Int=1,
        route_worker_count::Int=0,
        route_workspace_memory_budget_mb::Int=4096,
        hierarchy_partition_method::Symbol=:pca_median,
        descendant_construction_backend::Symbol=:serial_speculative,
        global_reroute_wave_limit::Int=64,
        gpu_collision_min_pairs::Int=512,
        external_collision_obstacles=(),
        reserved_outlet_points_cm::Matrix{Float64}=zeros(Float64, 0, 3),
        reserved_outlet_radii_cm::Vector{Float64}=Float64[],
        root_anchor_candidate_count::Int=16,
        root_ingress_portals_per_anchor::Int=4,
        root_assignment_maximum_relative_gap_ppm::Int=0,
        root_assignment_neighborhood_passes::Int=2,
        root_assignment_neighborhood_node_limit::Int=65_536,
        root_assignment_global_node_limit::Int=500_000,
        bifurcation_search_hops::Int=4,
        bifurcation_candidate_count::Int=64,
        fixed_segment_flow_policy::Symbol=:hard_murray_capacity,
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
    self_clearance_conflict_state_limit >= 1 || error(
        "hierarchical self-clearance conflict-state limit must be positive")
    target_p95_distance_cm >= 0.0 || error(
        "hierarchical target p95 distance must be nonnegative")
    target_max_distance_cm >= target_p95_distance_cm || error(
        "hierarchical maximum-distance target must be at least the p95 target")
    root_anchor_candidate_count >= 1 || error(
        "hierarchical root anchor candidate count must be positive")
    root_ingress_portals_per_anchor >= 1 || error(
        "hierarchical root ingress portals per anchor must be positive")
    root_assignment_maximum_relative_gap_ppm >= 0 || error(
        "hierarchical root-assignment objective gap must be nonnegative")
    root_assignment_neighborhood_passes >= 0 || error(
        "hierarchical root-assignment neighborhood passes must be nonnegative")
    root_assignment_neighborhood_node_limit >= 1 || error(
        "hierarchical root-assignment neighborhood node limit must be positive")
    root_assignment_global_node_limit >= 1 || error(
        "hierarchical root-assignment global node limit must be positive")
    bifurcation_search_hops >= 0 || error(
        "hierarchical bifurcation search hops must be nonnegative")
    bifurcation_candidate_count >= 1 || error(
        "hierarchical bifurcation candidate count must be positive")
    fixed_segment_flow_policy in
        (:hard_murray_capacity, :measured_resistance) || error(
        "fixed_segment_flow_policy must be hard_murray_capacity or " *
        "measured_resistance")
    enforce_fixed_segment_capacity =
        fixed_segment_flow_policy === :hard_murray_capacity
    root_assignment_maximum_relative_gap_ppm > 0 &&
        enforce_fixed_segment_capacity && error(
        "certified-gap root assignment requires measured_resistance fixed " *
        "segments; hard Murray capacities retain exact global selection")
    gpu_device_count >= 1 || error(
        "hierarchical GPU device count must be positive")
    speculative_batch_size >= 1 || error(
        "hierarchical speculative batch size must be positive")
    route_worker_count >= 0 || error(
        "hierarchical route worker count must be nonnegative")
    route_workspace_memory_budget_mb >= 64 || error(
        "hierarchical route-workspace memory budget must be at least 64 MiB")
    hierarchy_partition_method in (:pca_median, :balanced_morton) || error(
        "hierarchy_partition_method must be pca_median or balanced_morton")
    descendant_construction_backend in
        (:serial_speculative, :gpu_global_routed) || error(
        "descendant_construction_backend must be serial_speculative or " *
        "gpu_global_routed")
    descendant_construction_backend === :gpu_global_routed && !use_gpu &&
        error("gpu_global_routed descendant construction requires use_gpu=true")
    root_exit_certificate_mode = _planned_root_exit_certificate_mode(
        descendant_construction_backend)
    global_reroute_wave_limit >= 0 || error(
        "global_reroute_wave_limit must be nonnegative")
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
        algorithm_version=47,
        root_exit_certificate_mode=root_exit_certificate_mode,
        root_assignment_policy=
            :continuous_fixed_xcat_ingress_portals_certified_binary_csp_v5,
        graph_source_policy=
            :voxel_local_gpu_then_exact_global_cpu_fallback_v2,
        fixed_source_partition_policy=
            :nearest_fixed_segment_voronoi_interior_side_roots_v2,
        root_recursive_feasibility_policy=
            root_exit_certificate_mode === :local_depth1_preflight ?
            :immutable_contract_cached_adaptive_gpu_paged_exact_depth1_exit_v5 :
            :short_ingress_portals_pairwise_capsules_complete_global_descendants_v2,
        terminal_local_refinement_policy=
            :conforming_edge_stitched_graded_cartesian_escape_v7,
        exact_terminal_connector_policy=
            :joint_exact_connectors_gpu_bellman_certified_cbs_v3,
        speculative_conflict_policy=
            :sparse_aabb_pairs_multigpu_screen_cpu_exact_v1,
        route_graph_base_policy=
            :adjacent_occupied_blocks_exact_domain_v1,
        fixed_xcat_ingress_policy=
            :connected_capsule_exit_voxel_margin_labeled_prefix_v1,
        terminal_diameter_cm=tree.terminal_diameter_cm,
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        murray_transition_diameter_cm=murray_transition_diameter_cm,
        max_segment_length_cm=max_segment_length_cm,
        max_path_nodes=max_path_nodes,
        smooth_passes=smooth_passes,
        spline_density=spline_density,
        self_clearance_conflict_state_limit=
            self_clearance_conflict_state_limit,
        target_p95_distance_cm=target_p95_distance_cm,
        target_max_distance_cm=target_max_distance_cm,
        max_anchor_gap_cm=max_anchor_gap_cm,
        max_terminal_snap_cm=max_terminal_snap_cm,
        graph_neighbors=graph_neighbors,
        route_shell_balance_weight=route_shell_balance_weight,
        root_anchor_candidate_count=root_anchor_candidate_count,
        root_ingress_portals_per_anchor=root_ingress_portals_per_anchor,
        root_assignment_maximum_relative_gap_ppm=
            root_assignment_maximum_relative_gap_ppm,
        root_assignment_neighborhood_passes=
            root_assignment_neighborhood_passes,
        root_assignment_neighborhood_node_limit=
            root_assignment_neighborhood_node_limit,
        root_assignment_global_node_limit=
            root_assignment_global_node_limit,
        bifurcation_search_hops=bifurcation_search_hops,
        bifurcation_candidate_count=bifurcation_candidate_count,
        fixed_segment_flow_policy=fixed_segment_flow_policy,
        gpu_device_count=gpu_device_count,
        speculative_batch_size=speculative_batch_size,
        hierarchy_partition_method=hierarchy_partition_method,
        descendant_construction_backend=descendant_construction_backend,
        global_reroute_wave_limit=global_reroute_wave_limit,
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

    graph_setup_started_at = time_ns()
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
    route_field_csr = use_gpu ? _domain_graph_csr(graph) : nothing
    graph_setup_nanoseconds = time_ns() - graph_setup_started_at
    # Six persistent node arrays consume 32 bytes/node.  Reserve a further
    # 16 bytes/node for the indexed heap's worst useful working set.  This is
    # an explicit memory bound, not a GPU-count heuristic: CPU route searches
    # are independent while their edge screens dispatch through the GPU pool.
    workspace_bytes = max(48 * length(graph.points), 1)
    memory_limited_workers = max(1, fld(
        route_workspace_memory_budget_mb * 1024^2, workspace_bytes))
    requested_route_workers = route_worker_count == 0 ?
        Threads.nthreads() : route_worker_count
    preparation_worker_count = min(
        Threads.nthreads(), requested_route_workers,
        max(speculative_batch_size, root_anchor_candidate_count),
        memory_limited_workers)
    route_workspaces = [RouteWorkspace(length(graph.points))
                        for _ in 1:preparation_worker_count]
    routing_worker_totals = [GrowthRoutingCache()
                             for _ in 1:preparation_worker_count]
    # Each route workspace is exclusive to one worker.  Root planning reads an
    # immutable accepted-tree snapshot, so the worker may retain exact blocked
    # edges and successful/failed routes for later anchors that have precisely
    # the same radius and outlet-access contract.  Descendant construction is
    # intentionally excluded because its accepted tree changes after commits.
    root_routing_caches = [
        Dict{Tuple{UInt64, Int}, GrowthRoutingCache}()
        for _ in 1:preparation_worker_count]
    # Workers keep independent mutable route caches, but publish only exact
    # CPU-proved invalid graph edges.  Import/export uses copies under a short
    # lock, so A* and GPU screening remain concurrent and no Set is read while
    # another task mutates it.  Sharing an invalid edge cannot remove a valid
    # route; it only avoids rediscovering the same proof on another worker.
    root_blocked_edge_registry =
        Dict{Tuple{UInt64, Int}, Set{UInt64}}()
    root_blocked_edge_registry_lock = ReentrantLock()
    function import_root_blocked_edges!(
            cache::GrowthRoutingCache,
            contract::Tuple{UInt64, Int})
        lock(root_blocked_edge_registry_lock)
        try
            union!(cache.blocked_edges, get!(
                root_blocked_edge_registry, contract, Set{UInt64}()))
        finally
            unlock(root_blocked_edge_registry_lock)
        end
        return cache
    end
    function publish_root_blocked_edges!(
            cache::GrowthRoutingCache,
            contract::Tuple{UInt64, Int})
        lock(root_blocked_edge_registry_lock)
        try
            union!(get!(root_blocked_edge_registry, contract,
                        Set{UInt64}()), cache.blocked_edges)
        finally
            unlock(root_blocked_edge_registry_lock)
        end
        return cache
    end
    length(unique(objectid.(route_workspaces))) == preparation_worker_count ||
        error("hierarchical route workspaces must not alias")
    println("[planned-hierarchy] route_workers=$(preparation_worker_count) " *
            "threads=$(Threads.nthreads()) graph_nodes=$(length(graph.points)) " *
            "graph_edges=$(graph_diag.edges) " *
            "graph_max_edge_mm=$(round(10 * sgrid.maximum_edge_length_cm; digits=6)) " *
            "workspace_budget_mib=$(route_workspace_memory_budget_mb) " *
            "workspace_bound_mib=$(round(workspace_bytes / 1024^2; digits=2))")
    flush(stdout)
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
    root_audit_scratches =
        Vector{Union{Nothing, _ProspectiveRootAuditScratch}}(
            undef, preparation_worker_count)
    fill!(root_audit_scratches, nothing)
    function root_audit_scratch(worker::Int)
        1 <= worker <= length(root_audit_scratches) || error(
            "prospective-root scratch worker is out of bounds")
        scratch = root_audit_scratches[worker]
        if scratch === nothing
            candidate_tree = deepcopy(tree)
            candidate_index = build_segment_index(
                candidate_tree;
                cell_size=segment_index.cell_size,
                spatial_bounds_cm=(lo=domain.origin_cm, hi=domain_hi_cm))
            candidate_state = GrowthCollisionState(
                candidate_tree;
                use_gpu=false,
                segment_index=candidate_index,
                gpu_source_mode=:never)
            scratch = _ProspectiveRootAuditScratch(
                candidate_tree, candidate_index, candidate_state,
                false, 0, 0)
            root_audit_scratches[worker] = scratch
        end
        return scratch::_ProspectiveRootAuditScratch
    end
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
    root_assignment_refinement_count = resume_state === nothing ? 0 :
        Int(get(resume_state, "root_assignment_refinement_count", 0))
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

    """
    Return the same deterministic nearest legal graph-source prefix used by
    `_growth_free_graph_sources`, but screen generic-graph pages on the
    immutable accepted-tree GPU replica before exact CPU fallback.

    The replica does not contain the prospective root. Therefore every CUDA
    negative is still checked exactly against all newly appended root segments
    and the connected local junction neighborhood. CUDA positives are checked
    against the complete cloned candidate tree. External-network negatives
    have the same conservative role. No GPU result can authorize a source.
    """
    function prospective_junction_sources(
            candidate_tree::GrowthTree,
            candidate_index::SegmentSpatialIndex,
            candidate_state::GrowthCollisionState,
            junction::GrowthAnchor,
            prospective_segments::Vector{Int},
            candidate_radius_cm::Float64,
            source_limit::Int,
            base_collision_state::GrowthCollisionState,
            routing_cache::GrowthRoutingCache,
            additional_edge_clearance;
            search_state::Union{Nothing, Base.RefValue{Any}}=nothing)
        source_limit >= 1 || error(
            "prospective junction source limit must be positive")
        isempty(graph.points) && return (sources=Int[], diagnostic=(
            examined=0,
            eligible=0,
            source_count=0,
            maximum_source_connector_cm=0.0,
            backend=:empty_graph,
        ))

        local_segments = _growth_anchor_local_collision_segments(
            candidate_tree, junction, candidate_radius_cm,
            candidate_state.obstacle_radii_cm,
            candidate_state.maximum_obstacle_radius_cm)
        append!(local_segments, prospective_segments)
        sort!(unique!(local_segments))

        function full_tree_clear(graph_point::SVector{3, Float64})
            _growth_graph_edge_has_compact_clearance(
                candidate_tree, graph_point, graph_point,
                candidate_radius_cm,
                candidate_state.obstacle_radii_cm,
                candidate_state.maximum_obstacle_radius_cm;
                segment_index=candidate_index) || return false
            return isempty(_growth_path_compact_collisions(
                candidate_tree, junction,
                SVector{3, Float64}[graph_point];
                candidate_radius_cm=candidate_radius_cm,
                segment_index=candidate_index,
                obstacle_radii_cm=candidate_state.obstacle_radii_cm,
                maximum_obstacle_radius_cm=
                    candidate_state.maximum_obstacle_radius_cm,
                maximum_xcat_radius_cm=
                    candidate_state.maximum_xcat_radius_cm,
                obstacle_radii_validated=true))
        end

        function prospective_local_clear(
                graph_point::SVector{3, Float64})
            return isempty(_growth_path_compact_collisions(
                candidate_tree, junction,
                SVector{3, Float64}[graph_point];
                candidate_radius_cm=candidate_radius_cm,
                segment_index=candidate_index,
                obstacle_radii_cm=candidate_state.obstacle_radii_cm,
                maximum_obstacle_radius_cm=
                    candidate_state.maximum_obstacle_radius_cm,
                maximum_xcat_radius_cm=
                    candidate_state.maximum_xcat_radius_cm,
                candidate_segments_override=local_segments,
                obstacle_radii_validated=true))
        end

        state = if search_state === nothing
            _ProspectiveJunctionSourceSearch()
        elseif search_state[] === nothing
            created = _ProspectiveJunctionSourceSearch()
            search_state[] = created
            created
        else
            search_state[]::_ProspectiveJunctionSourceSearch
        end
        graph_count = length(graph.points)
        function diagnostic()
            return (
                examined=state.examined,
                eligible=state.eligible,
                source_count=length(state.sources),
                maximum_source_connector_cm=
                    isempty(state.sources) ? 0.0 : maximum(
                        norm(graph.points[source] - junction.point)
                        for source in state.sources),
                backend=state.used_gpu_tree_screen ||
                    state.used_gpu_external_screen ?
                    :gpu_conservative_cpu_exact : :cpu_exact,
                resumed=search_state !== nothing,
                complete=state.complete,
            )
        end
        while length(state.sources) < source_limit && !state.complete
            if state.pending_position > length(state.pending_indices)
                if state.candidate_count == graph_count
                    state.complete = true
                    break
                end
                previous_count = state.candidate_count
                next_count = previous_count == 0 ?
                    min(graph_count, max(64, 8 * min(source_limit, 2))) :
                    min(graph_count, 2 * previous_count)
                nearest = _exact_k_nearest_point_indices(
                    sgrid.points, sgrid.grid, junction.point, next_count)
                if previous_count > 0
                    nearest[1:previous_count] ==
                        state.nearest_indices || error(
                        "resumed prospective source order changed")
                end
                state.nearest_indices = nearest
                state.candidate_count = next_count
                eligible_indices = Int[]
                for position in (previous_count + 1):next_count
                    graph_index = nearest[position]
                    state.examined += 1
                    graph_point = graph.points[graph_index]
                    _segment_stays_in_domain(
                        domain, junction.point, graph_point) || continue
                    push!(eligible_indices, graph_index)
                end
                state.eligible += length(eligible_indices)

                tree_maybe = nothing
                external_maybe = nothing
                if !isempty(eligible_indices)
                query_starts = fill(junction.point, length(eligible_indices))
                query_stops = SVector{3, Float64}[
                    graph.points[index] for index in eligible_indices]
                query_radii_cm = fill(
                    candidate_radius_cm, length(eligible_indices))
                tree_screen = _growth_gpu_queries_maybe_collide_nonlocal!(
                    base_collision_state,
                    query_starts, query_stops, query_radii_cm, Int[])
                tree_maybe = tree_screen === nothing ? nothing :
                    tree_screen.maybe_collisions
                state.used_gpu_tree_screen |= tree_maybe !== nothing
                external_maybe =
                    _growth_gpu_external_route_edge_screen!(
                        routing_cache,
                        query_starts, query_stops,
                        candidate_radius_cm,
                        external_collision_obstacles)
                state.used_gpu_external_screen |= external_maybe !== nothing
                end
                state.pending_indices = eligible_indices
                state.pending_tree_maybe = tree_maybe
                state.pending_external_maybe = external_maybe
                state.pending_position = 1
                isempty(eligible_indices) && continue
            end

            while state.pending_position <= length(state.pending_indices) &&
                    length(state.sources) < source_limit
                    position = state.pending_position
                    state.pending_position += 1
                    graph_index = state.pending_indices[position]
                    graph_point = graph.points[graph_index]
                    tree_clear = if state.pending_tree_maybe === nothing ||
                            state.pending_tree_maybe[position]
                        full_tree_clear(graph_point)
                    else
                        prospective_local_clear(graph_point)
                    end
                    tree_clear || continue
                    external_clear =
                        state.pending_external_maybe !== nothing &&
                        !state.pending_external_maybe[position] || isempty(
                            _growth_path_external_tree_collisions(
                                junction.point,
                                SVector{3, Float64}[graph_point],
                                candidate_radius_cm,
                                external_collision_obstacles))
                    external_clear || continue
                    additional_edge_clearance(
                        junction.point, graph_point) || continue
                    push!(state.sources, graph_index)
            end
            if state.pending_position > length(state.pending_indices) &&
                    state.candidate_count == graph_count
                state.complete = true
            end
        end
        return (
            sources=copy(state.sources),
            diagnostic=diagnostic(),
        )
    end

    """
    Certify that a prospective nonterminal root can emit both immediate
    Murray-sized daughters before the root is committed.

    The check runs on an isolated exact tree clone, so the proposed root is
    represented as the connected parent lumen without mutating accepted state.
    Both daughters must have an ordinary admissible graph-source connector and
    at least one source pair must separate beyond the intentional connected
    junction neighborhood.  This is a necessary one-level recursive
    feasibility certificate for the serial descendant constructor, not a
    global-backend necessity or a global-optimality claim.
    """
    function root_depth1_exit_audit(
            root_anchor::GrowthAnchor,
            root_path::Vector{SVector{3, Float64}},
            root_terminal_count::Int,
            root_diameter_cm::Float64,
            first_child::_PlannedPerfusionCluster,
            second_child::_PlannedPerfusionCluster,
            base_collision_state::GrowthCollisionState,
            routing_cache::GrowthRoutingCache,
            scratch::_ProspectiveRootAuditScratch)
        scratch.in_use && error(
            "prospective-root audit scratch was aliased concurrently")
        candidate_tree = scratch.tree
        candidate_index = scratch.segment_index
        candidate_state = scratch.collision_state
        base_segment_count = length(tree.segment_start)
        length(candidate_tree.segment_start) == base_segment_count || error(
            "prospective-root scratch tree was not rolled back")
        length(candidate_index.ax) == base_segment_count || error(
            "prospective-root scratch segment index was not rolled back")
        length(candidate_state.obstacle_radii_cm) == base_segment_count ||
            error("prospective-root scratch collision state was not rolled back")
        tree_transaction = _growth_anchor_transaction_snapshot(
            candidate_tree, root_anchor)
        collision_transaction =
            _growth_collision_append_snapshot(candidate_state)
        base_index = candidate_index
        active_index = candidate_index
        scratch.in_use = true
        scratch.audit_count += 1
        try
        appended = _append_hierarchical_branch!(
            candidate_tree, candidate_index, candidate_state,
            root_anchor, root_path, root_terminal_count, root_diameter_cm;
            max_segment_length_cm=max_segment_length_cm,
            domain=domain,
            max_anchor_gap_cm=max_anchor_gap_cm,
            synchronize_gpu=false)
        active_index = appended.segment_index
        candidate_index = active_index
        junction = GrowthAnchor(
            appended.endpoint_vertex, 0,
            candidate_tree.vertices[appended.endpoint_vertex])
        children = (first_child, second_child)
        child_sources = [Int[], Int[]]
        child_radii_cm = zeros(Float64, 2)
        source_diagnostics = Vector{Any}(undef, 2)
        fill!(source_diagnostics, nothing)
        child_exempt_sites = Vector{Tuple}(undef, 2)
        for child_position in 1:2
            child = children[child_position]
            child_count = length(child.site_indices)
            child_diameter_cm = murray_diameter_from_terminals(
                child_count, candidate_tree.terminal_diameter_cm;
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=murray_transition_diameter_cm)
            child_radius_cm = 0.5 * child_diameter_cm
            child_radii_cm[child_position] = child_radius_cm
            child_exempt_sites[child_position] = child_count == 1 ?
                (only(child.site_indices),) : ()
        end

        # The certificate asks an existence question: does at least one legal
        # connector pair leave the prospective junction? Requesting the full
        # configured connector cap before testing that predicate forced every
        # feasible candidate to scan far beyond its first proof. Test powers of
        # two and resume the same exact nearest-prefix search at each stage.
        # Equal-demand nonterminal daughters share the same radius and outlet
        # exemptions, so their source predicate is identical and one certified
        # prefix is reused. The final finite cap and accepted/rejected set are
        # unchanged.
        source_exhausted = falses(2)
        source_limits = zeros(Int, 2)
        source_search_states = Base.RefValue{Any}[
            Ref{Any}(nothing), Ref{Any}(nothing)]
        shared_source_contract =
            child_radii_cm[1] == child_radii_cm[2] &&
            child_exempt_sites[1] == child_exempt_sites[2]
        shared_source_contract &&
            (source_search_states[2] = source_search_states[1])
        function load_child_sources!(child_position::Int, source_limit::Int)
            source_limits[child_position] >= source_limit && return
            source_exhausted[child_position] && return
            source_result = prospective_junction_sources(
                candidate_tree, candidate_index, candidate_state,
                junction, appended.appended_segments,
                child_radii_cm[child_position], source_limit,
                base_collision_state, routing_cache,
                outlet_edge_clearance(
                    child_radii_cm[child_position];
                    exempt_sites=child_exempt_sites[child_position]);
                search_state=source_search_states[child_position])
            child_sources[child_position] = source_result.sources
            source_diagnostics[child_position] = source_result.diagnostic
            source_limits[child_position] = source_limit
            source_exhausted[child_position] =
                length(child_sources[child_position]) < source_limit
            return
        end

        function child_source_pair_exists()
            for first_source in child_sources[1]
                first_path = SVector{3, Float64}[
                    graph.points[first_source]]
                for second_source in child_sources[2]
                    second_path = SVector{3, Float64}[
                        graph.points[second_source]]
                    _planned_connected_paths_have_clearance(
                        junction.point,
                        first_path, child_radii_cm[1],
                        second_path, child_radii_cm[2]) || continue
                    return true
                end
            end
            return false
        end

        source_stages = Int[]
        source_limit = min(2, bifurcation_candidate_count)
        while true
            push!(source_stages, source_limit)
            source_limit == bifurcation_candidate_count && break
            source_limit = min(
                bifurcation_candidate_count, 2 * source_limit)
        end
        for source_limit in source_stages
            for child_position in 1:2
                load_child_sources!(child_position, source_limit)
                isempty(child_sources[child_position]) && return (
                    valid=false,
                    reason=Symbol(
                        "depth1_child_$(child_position)_no_exit"),
                    first_source_count=length(child_sources[1]),
                    second_source_count=length(child_sources[2]),
                    source_limits=copy(source_limits),
                    source_diagnostics=copy(source_diagnostics),
                    shared_source_contract=shared_source_contract,
                )
            end
            child_source_pair_exists() && return (
                valid=true,
                reason=:ready,
                first_source_count=length(child_sources[1]),
                second_source_count=length(child_sources[2]),
                source_limits=copy(source_limits),
                source_diagnostics=copy(source_diagnostics),
                shared_source_contract=shared_source_contract,
            )
            all(source_exhausted) && break
        end
        return (
            valid=false,
            reason=:depth1_no_pairwise_clear_exit,
            first_source_count=length(child_sources[1]),
            second_source_count=length(child_sources[2]),
            source_limits=copy(source_limits),
            source_diagnostics=copy(source_diagnostics),
            shared_source_contract=shared_source_contract,
        )
        finally
            try
                try
                    if active_index === base_index
                        _rollback_segment_index_append!(
                            base_index, base_segment_count)
                    end
                finally
                    _rollback_growth_anchor_transaction!(
                        candidate_tree, tree_transaction)
                    _rollback_growth_collision_append!(
                        candidate_state, collision_transaction)
                end
                if active_index === base_index
                    if tree_transaction.split_segment != 0
                        _refresh_segment_index_segment!(
                            base_index, candidate_tree,
                            tree_transaction.split_segment)
                    end
                    scratch.segment_index = base_index
                else
                    # The domain-reserved index should make this unreachable,
                    # but rebuilding from the restored tree is an exact safe
                    # fallback if a future routing domain exceeds its reserve.
                    scratch.segment_index = build_segment_index(
                        candidate_tree;
                        cell_size=segment_index.cell_size,
                        spatial_bounds_cm=(
                            lo=domain.origin_cm, hi=domain_hi_cm))
                    scratch.rebuild_count += 1
                end
            finally
                scratch.in_use = false
            end
        end
    end

    function prepare_cluster_root(
            task::_PlannedPerfusionTask,
            local_workspace::RouteWorkspace,
            local_collision_state::GrowthCollisionState,
            local_routing_totals::GrowthRoutingCache)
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
        continuous_fallback_pending = false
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
                direct_only=false,
            )]
        else
            first_cluster, second_cluster =
                _split_planned_cluster(planned_frontier_points_cm, cluster)
            continuous = _planned_continuous_target_candidate(
                sgrid, anchor.point, first_cluster, second_cluster,
                tree.terminal_diameter_cm;
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=murray_transition_diameter_cm,
                minimum_branch_length_cm=maximum(domain.spacing_cm))
            if continuous === nothing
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
            else
                continuous_fallback_pending = true
                [continuous]
            end
        end
        graph_fallback_candidates() =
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
        parent_exempt_sites = exact_target ?
            (only(cluster.site_indices),) : ()
        parent_outlet_clearance = outlet_edge_clearance(
            0.5 * diameter_cm; exempt_sites=parent_exempt_sites)
        route_diagnostic = Ref{Any}(nothing)
        parent_routing_cache = GrowthRoutingCache()
        parent_route_source_cache = Ref{Any}(nothing)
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
        while true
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
                allow_graph_routing=!candidate.direct_only,
                max_anchor_gap_cm=max_anchor_gap_cm,
                max_terminal_snap_cm=max_terminal_snap_cm,
                max_path_nodes=max_path_nodes,
                max_segment_length_cm=max_segment_length_cm,
                smooth_passes=smooth_passes,
                spline_density=spline_density,
                self_clearance_conflict_state_limit=
                    self_clearance_conflict_state_limit,
                external_collision_obstacles=
                    external_collision_obstacles,
                    additional_edge_clearance=parent_outlet_clearance,
                    routing_cache=parent_routing_cache,
                    route_field_csr=route_field_csr,
                    route_source_cache=parent_route_source_cache,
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
                                source_cm_override=candidate.direct_only ?
                                    candidate.point : nothing,
                                allow_graph_routing=!candidate.direct_only,
                                max_terminal_snap_cm=max_terminal_snap_cm,
                                max_path_nodes=max_path_nodes,
                                max_segment_length_cm=
                                    max_segment_length_cm,
                                smooth_passes=smooth_passes,
                                spline_density=spline_density,
                                self_clearance_conflict_state_limit=
                                    self_clearance_conflict_state_limit,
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
                                route_field_csr=route_field_csr,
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
            selected_path === nothing && continuous_fallback_pending || break
            target_candidates = graph_fallback_candidates()
            continuous_fallback_pending = false
        end
        _merge_growth_routing_counters!(
            local_routing_totals, parent_routing_cache)
        for cache in values(terminal_routing_caches)
            _merge_growth_routing_counters!(local_routing_totals, cache)
        end
        site_preview = first(
            cluster.site_indices, min(16, terminal_count))
        selected_path === nothing && error(
            "hierarchical route failed in source $(source_label) at depth " *
            "$(depth) for a $(terminal_count)-site subtree: " *
            "site_preview=$(site_preview) " *
            "site_range=$(extrema(cluster.site_indices)) " *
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
            max_anchor_gap_cm=max_anchor_gap_cm,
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
            domain=domain,
            max_anchor_gap_cm=max_anchor_gap_cm,
            synchronize_gpu=false)
        segment_index = appended.segment_index
        gpu_changed_segments = copy(
            appended.collision_update.gpu_changed_segments)
        gpu_full_refresh = appended.collision_update.gpu_full_refresh
        branch_paths += 1
        if proposal.exact_target
            completed_sites[only(task.cluster.site_indices)] = true
            return (committed=true, children=_PlannedPerfusionCluster[],
                    branchpoint=nothing,
                    gpu_changed_segments=gpu_changed_segments,
                    gpu_full_refresh=gpu_full_refresh)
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
                domain=domain,
                max_anchor_gap_cm=max_anchor_gap_cm,
                synchronize_gpu=false)
            segment_index = terminal_appended.segment_index
            union!(gpu_changed_segments,
                terminal_appended.collision_update.gpu_changed_segments)
            gpu_full_refresh |=
                terminal_appended.collision_update.gpu_full_refresh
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
                branchpoint=branchpoint,
                gpu_changed_segments=gpu_changed_segments,
                gpu_full_refresh=gpu_full_refresh)
    end

    gpu_epoch_sync_nanoseconds = Int64(0)
    gpu_epoch_sync_calls = 0
    gpu_epoch_sync_segments = 0
    root_planning_nanoseconds = Int64(0)
    root_route_cache_contract_count = 0
    root_shared_blocked_edge_contract_count = 0
    root_shared_blocked_edge_count = 0
    empty_root_assignment_audit = (
        valid=true,
        candidate_count=0,
        territory_count=0,
        component_count=0,
        largest_component_groups=0,
        broad_phase_pairs=0,
        gpu_screened_pairs=0,
        gpu_positive_pairs=0,
        cpu_exact_pairs=0,
        exact_conflict_pairs=0,
        backend=:trivial,
        capacity_factorization=:not_applicable,
        search_nodes=0,
        objective_prunes=0,
        conflict_prunes=0,
        capacity_prunes=0,
        forward_prunes=0,
        candidate_count_after_reduction=0,
        dominated_candidates=0,
        arc_inconsistent_candidates=0,
        direct_anchor_conflict_pairs=0,
        rebasable_shared_fixed_pairs=0,
        objective_semantics=
            :exact_binary_sum_of_float64_candidate_objectives,
        exact_objective_backend=:exact_binary_uint128,
        objective_common_binary_exponent=0,
        optimality_policy=root_assignment_maximum_relative_gap_ppm == 0 ?
            :exact_global_minimum : :certified_relative_gap,
        requested_relative_gap_ppm=
            root_assignment_maximum_relative_gap_ppm,
        certified_relative_gap_ppm=0,
        objective_certificate_valid=true,
        objective_lower_bound_units="0",
        objective_upper_bound_units="0",
        unconstrained_floor_units="0",
        fractional_packing_bound_units="0",
        pair_packing_bound_units="0",
        baseline_minimum_conflicts=0,
        pair_matching_edges=0,
        first_feasible_nodes=0,
        single_switches=0,
        pair_switches=0,
        neighborhood_improvements=0,
        neighborhood_search_nodes=0,
        truncated_neighborhoods=0,
        global_conflict_branch_search_nodes=0,
        global_conflict_branch_truncated=false,
        physical_constraints_exact=true,
        exact_float64_minimum=true,
        fixed_xcat_anchor_rebases=0,
    )
    root_assignment_audit_ref = Ref{Any}(
        resume_state === nothing ? empty_root_assignment_audit :
        get(resume_state, "root_assignment_audit",
            merge(empty_root_assignment_audit, (
                capacity_factorization=:resumed_legacy_checkpoint,))))
    if resume_state === nothing
    root_planning_started_at = time_ns()
    assignments = _assign_sites_to_fixed_sources(
        tree, segment_index, planned_frontier_points_cm)
    source_territory_count = length(assignments)
    source_totals = Dict{String, Tuple{Int, Int}}()
    for territory in assignments
        territory_count, site_count = get(
            source_totals, territory.source_label, (0, 0))
        source_totals[territory.source_label] = (
            territory_count + 1,
            site_count + length(territory.site_indices))
    end
    source_summary = join(
        ["$(label): territories=$(counts[1]), sites=$(counts[2])" for
         (label, counts) in sort!(collect(source_totals); by=first)], "; ")
    println("[planned-hierarchy] fixed-segment source atlas=[$(source_summary)]")
    flush(stdout)
    roots = assignments
    root_plans = NamedTuple[]
    root_candidate_groups = Vector{Vector{_PlannedRootCandidate}}()
    candidate_serial = 0
    root_collision_counter_lock = ReentrantLock()
    function plan_root_cluster!(
            source_id::String,
            source_label::String,
            home_segment::Int,
            cluster::_PlannedPerfusionCluster,
            refinement_depth::Int,
            worker_indices::Vector{Int},
            destination_root_plans::Vector{NamedTuple},
            destination_candidate_groups::
                Vector{Vector{_PlannedRootCandidate}})
        isempty(worker_indices) && error(
            "root planning requires at least one exclusive worker context")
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
            enforce_fixed_segment_capacity=
                enforce_fixed_segment_capacity,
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
        # Root alternatives all read the same immutable construction snapshot.
        # Give each worker independent A* scratch, blocked-edge cache, and
        # collision counters; collect in anchor order before assigning serials.
        # This preserves the exact deterministic root-selection problem while
        # removing the formerly dominant serial venous root-search wall time.
        anchor_results = Vector{Any}(undef, length(anchors))
        fill!(anchor_results, nothing)
        anchor_rejections = [Dict{Symbol, Int}() for _ in anchors]
        anchor_route_rejection_examples =
            [Dict{Symbol, Any}() for _ in anchors]
        anchor_depth1_examples = [Dict{Symbol, Any}() for _ in anchors]
        active_root_workers = min(length(worker_indices), length(anchors))
        root_screening_clones = [
            _growth_collision_screening_clone(collision_state)
            for _ in 1:active_root_workers]
        @sync for local_worker_index in 1:active_root_workers
            let worker = worker_indices[local_worker_index],
                    local_worker = local_worker_index,
                    local_workspace = route_workspaces[worker],
                    local_collision_state =
                        root_screening_clones[local_worker_index]
                Threads.@spawn begin
                    for anchor_index in
                            local_worker:active_root_workers:length(anchors)
                        anchor = anchors[anchor_index]
                        exact_site = exact_root ? only(site_indices) : 0
                        root_cache_contract =
                            _planned_root_route_cache_contract(
                                0.5 * root_diameter_cm, exact_site)
                        root_routing_cache = get!(
                            root_routing_caches[worker],
                            root_cache_contract) do
                            GrowthRoutingCache()
                        end
                        import_root_blocked_edges!(
                            root_routing_cache, root_cache_contract)
                        local_rejections =
                            anchor_rejections[anchor_index]
                        if root_exit_certificate_mode ===
                                :complete_global_routed_hierarchy
                            ingress =
                                _planned_global_root_ingress_candidates(
                                    tree, segment_index,
                                    local_collision_state,
                                    graph, sgrid, domain, anchor,
                                    length(site_indices), root_diameter_cm,
                                    max_anchor_gap_cm,
                                    max_segment_length_cm;
                                    source_limit=
                                        root_ingress_portals_per_anchor,
                                    routing_cache=root_routing_cache,
                                    external_collision_obstacles=
                                        external_collision_obstacles,
                                    additional_edge_clearance=
                                        root_outlet_clearance)
                            for (reason, count) in
                                    ingress.rejection_counts
                                local_rejections[reason] =
                                    get(local_rejections, reason, 0) + count
                            end
                            if isempty(ingress.candidates)
                                anchor_route_rejection_examples[
                                    anchor_index][:ingress_portal] = (
                                    reason=:no_certified_ingress_portal,
                                    source_search=
                                        ingress.source_diagnostic,
                                    requested_sources=
                                        ingress.requested_sources,
                                    returned_sources=
                                        ingress.returned_sources,
                                )
                            else
                                anchor_results[anchor_index] =
                                    ingress.candidates
                            end
                            publish_root_blocked_edges!(
                                root_routing_cache,
                                root_cache_contract)
                            continue
                        end
                        root_route_source_cache = Ref{Any}(nothing)
                        continuous_fallback_pending = false
                        target_candidates = if exact_root
                            [(
                                point=anchor_search_target_cm,
                                graph_index=target_graph_indices[
                                    only(site_indices)],
                                straight_objective=0.0,
                                direct_only=false,
                            )]
                        else
                            continuous =
                                _planned_continuous_target_candidate(
                                    sgrid, anchor.point,
                                    first_cluster::_PlannedPerfusionCluster,
                                    second_cluster::_PlannedPerfusionCluster,
                                    tree.terminal_diameter_cm;
                                    gamma=gamma,
                                    proximal_gamma=proximal_gamma,
                                    transition_diameter_cm=
                                        murray_transition_diameter_cm,
                                    minimum_branch_length_cm=
                                        maximum(domain.spacing_cm))
                            if continuous === nothing
                                _planned_cluster_target_candidates(
                                    graph, sgrid, anchor.point,
                                    first_cluster::_PlannedPerfusionCluster,
                                    second_cluster::_PlannedPerfusionCluster,
                                    tree.terminal_diameter_cm;
                                    gamma=gamma,
                                    proximal_gamma=proximal_gamma,
                                    transition_diameter_cm=
                                        murray_transition_diameter_cm,
                                    minimum_branch_length_cm=
                                        maximum(domain.spacing_cm),
                                    search_hops=bifurcation_search_hops,
                                    maximum_candidates=
                                        bifurcation_candidate_count)
                            else
                                continuous_fallback_pending = true
                                [continuous]
                            end
                        end
                        graph_fallback_candidates() =
                            _planned_cluster_target_candidates(
                                graph, sgrid, anchor.point,
                                first_cluster::_PlannedPerfusionCluster,
                                second_cluster::_PlannedPerfusionCluster,
                                tree.terminal_diameter_cm;
                                gamma=gamma,
                                proximal_gamma=proximal_gamma,
                                transition_diameter_cm=
                                    murray_transition_diameter_cm,
                                minimum_branch_length_cm=
                                    maximum(domain.spacing_cm),
                                search_hops=bifurcation_search_hops,
                                maximum_candidates=
                                    bifurcation_candidate_count)
                        best_path = nothing
                        best_objective = Inf
                        while true
                            for target_candidate in target_candidates
                                !exact_root &&
                                    target_candidate.straight_objective >=
                                    best_objective * (1.0 - 1.0e-14) && break
                                route_diagnostic = Ref{Any}(nothing)
                                path = _route_hierarchical_branch(
                                tree, segment_index, local_collision_state,
                                graph, sgrid, local_workspace, domain,
                                anchor, target_candidate.point,
                                0.5 * root_diameter_cm;
                                target_graph_index=
                                    target_candidate.graph_index,
                                exact_target=exact_root,
                                allow_graph_routing=
                                    !target_candidate.direct_only,
                                max_anchor_gap_cm=max_anchor_gap_cm,
                                max_terminal_snap_cm=max_terminal_snap_cm,
                                max_path_nodes=max_path_nodes,
                                max_segment_length_cm=max_segment_length_cm,
                                smooth_passes=smooth_passes,
                                spline_density=spline_density,
                                self_clearance_conflict_state_limit=
                                    self_clearance_conflict_state_limit,
                                external_collision_obstacles=
                                    external_collision_obstacles,
                                additional_edge_clearance=
                                    root_outlet_clearance,
                                routing_cache=root_routing_cache,
                                route_field_csr=route_field_csr,
                                route_source_cache=
                                    root_route_source_cache,
                                diagnostic_ref=route_diagnostic)
                                if path === nothing
                                    reason = route_diagnostic[] === nothing ?
                                        :unknown : get(
                                            route_diagnostic[], :reason,
                                            :unknown)
                                    local_rejections[reason] =
                                        get(local_rejections, reason, 0) + 1
                                    route_diagnostic[] === nothing || get!(
                                        anchor_route_rejection_examples[
                                            anchor_index],
                                        reason, route_diagnostic[])
                                    continue
                                end
                                if !exact_root &&
                                        root_exit_certificate_mode ===
                                            :local_depth1_preflight
                                    audit = root_depth1_exit_audit(
                                        anchor, path,
                                        length(site_indices),
                                        root_diameter_cm,
                                        first_cluster::_PlannedPerfusionCluster,
                                        second_cluster::_PlannedPerfusionCluster,
                                        local_collision_state,
                                        root_routing_cache,
                                        root_audit_scratch(worker))
                                    if !audit.valid
                                        local_rejections[audit.reason] =
                                            get(local_rejections,
                                                audit.reason, 0) + 1
                                        get!(
                                            anchor_depth1_examples[
                                                anchor_index],
                                            audit.reason, audit)
                                        continue
                                    end
                                end
                                objective = if exact_root
                                _normalized_minimum_work_density(
                                    1, root_diameter_cm,
                                    tree.terminal_diameter_cm) *
                                _hierarchical_path_length_cm(anchor, path)
                            else
                                weights = root_weights::NTuple{3, Float64}
                                weights[1] * _hierarchical_path_length_cm(
                                    anchor, path) +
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
                            best_path === nothing &&
                                continuous_fallback_pending || break
                            target_candidates = graph_fallback_candidates()
                            continuous_fallback_pending = false
                        end
                        best_path === nothing ||
                            (anchor_results[anchor_index] = [(
                                anchor=anchor,
                                path=best_path::Vector{
                                    SVector{3, Float64}},
                                objective=best_objective,
                            )])
                        publish_root_blocked_edges!(
                            root_routing_cache, root_cache_contract)
                    end
                end
            end
        end
        lock(root_collision_counter_lock)
        try
            for clone in root_screening_clones
                _merge_growth_collision_screening_counters!(
                    collision_state, clone)
            end
        finally
            unlock(root_collision_counter_lock)
        end
        for local_rejections in anchor_rejections
            for (reason, count) in local_rejections
                rejection_counts[reason] =
                    get(rejection_counts, reason, 0) + count
            end
        end
        depth1_rejection_examples = Dict{Symbol, Any}()
        for examples in anchor_depth1_examples
            for (reason, example) in examples
                get!(depth1_rejection_examples, reason, example)
            end
        end
        route_rejection_examples = NamedTuple[]
        for (anchor_index, examples) in
                enumerate(anchor_route_rejection_examples)
            for (reason, diagnostic) in examples
                push!(route_rejection_examples, (
                    anchor_index=anchor_index,
                    reason=reason,
                    diagnostic=diagnostic,
                ))
            end
        end
        sort!(route_rejection_examples; by=example ->
            (example.anchor_index, String(example.reason)))
        for anchor_index in eachindex(anchor_results)
            results = anchor_results[anchor_index]
            results === nothing && continue
            for result in results
                anchor = result.anchor::GrowthAnchor
                push!(candidates, _PlannedRootCandidate(
                    0, anchor, result.path,
                    0.5 * root_diameter_cm, result.objective,
                    length(site_indices),
                    _planned_root_fixed_ancestors(tree, anchor)))
            end
        end
        if isempty(candidates)
            length(site_indices) > 1 || error(
                "prescribed outlet $(only(site_indices)) cannot route from its " *
                "fixed-segment territory $(source_id) at final radius; " *
                "candidate_rejections=$(rejection_counts); " *
                "candidate_rejection_examples=$(route_rejection_examples)")
            left, right = _split_planned_cluster(
                planned_frontier_points_cm, cluster)
            println("[planned-hierarchy] refining inaccessible root " *
                    "source=$(source_id) sites=$(length(site_indices)) " *
                    "into $(length(left.site_indices))+$(length(right.site_indices)) " *
                    "at refinement_depth=$(refinement_depth) " *
                    "rejections=$(rejection_counts)")
            flush(stdout)
            plan_root_cluster!(
                source_id, source_label, home_segment,
                left, refinement_depth + 1,
                worker_indices, destination_root_plans,
                destination_candidate_groups)
            plan_root_cluster!(
                source_id, source_label, home_segment,
                right, refinement_depth + 1,
                worker_indices, destination_root_plans,
                destination_candidate_groups)
            return nothing
        end
        push!(destination_root_plans, (
            source_id=source_id,
            source_label=source_label,
            home_segment=home_segment,
            cluster=cluster,
            site_indices=site_indices,
            first_cluster=first_cluster,
            second_cluster=second_cluster,
            root_diameter_cm=root_diameter_cm,
            refinement_depth=refinement_depth,
        ))
        push!(destination_candidate_groups, candidates)
        attempted_candidate_count = length(anchors) *
            (root_exit_certificate_mode ===
                :complete_global_routed_hierarchy ?
             root_ingress_portals_per_anchor : 1)
        println("[planned-hierarchy] root candidates source=$(source_id) " *
                "sites=$(length(site_indices)) " *
                "refinement_depth=$(refinement_depth) " *
                "feasible=$(length(candidates))/" *
                "$(attempted_candidate_count) " *
                "rejections=$(rejection_counts)")
        isempty(depth1_rejection_examples) || println(
            "[planned-hierarchy] depth1 root rejection examples=" *
            "$(depth1_rejection_examples)")
        flush(stdout)
        return nothing
    end
    if !isempty(roots)
        # Root territories all read the same immutable fixed-tree snapshot.
        # Give each concurrently planned territory an exclusive group of route
        # workspaces and counter-local collision views. Results are stored by
        # anatomical territory index, flattened in that order, and only then
        # receive globally unique serials. Scheduling therefore cannot alter
        # root choice or later topology authority.
        desired_workers_per_lane = min(
            preparation_worker_count, max(1, root_anchor_candidate_count))
        root_planning_lane_count = min(
            length(roots), max(1, fld(
                preparation_worker_count, desired_workers_per_lane)))
        workers_per_lane = fld(
            preparation_worker_count, root_planning_lane_count)
        extra_workers = rem(
            preparation_worker_count, root_planning_lane_count)
        root_worker_groups = Vector{Vector{Int}}(
            undef, root_planning_lane_count)
        worker_cursor = 1
        for lane in 1:root_planning_lane_count
            lane_size = workers_per_lane + (lane <= extra_workers ? 1 : 0)
            root_worker_groups[lane] = collect(
                worker_cursor:(worker_cursor + lane_size - 1))
            worker_cursor += lane_size
        end
        worker_cursor == preparation_worker_count + 1 || error(
            "root planning worker partition did not cover every worker")
        root_static_sha256 = ""
        restored_root_shards = if checkpoint_enabled
            mkpath(checkpoint_dir::AbstractString)
            _, root_static_sha256 =
                _ensure_planned_hierarchy_static_checkpoint!(
                    checkpoint_dir::AbstractString;
                    fixed_reference=fixed_reference,
                    planned_frontier_points_cm=planned_frontier_points_cm,
                    domain=domain,
                    contract=checkpoint_contract)
            _load_planned_root_territory_shards(
                checkpoint_dir::AbstractString, roots,
                root_static_sha256)
        else
            (
                plans=[NamedTuple[] for _ in roots],
                groups=[Vector{Vector{_PlannedRootCandidate}}()
                        for _ in roots],
                completed=falses(length(roots)),
            )
        end
        root_plans_by_territory = restored_root_shards.plans
        root_groups_by_territory = restored_root_shards.groups
        root_territory_completed = Vector{Bool}(
            restored_root_shards.completed)
        restored_root_count = count(root_territory_completed)
        restored_root_count == 0 || println(
            "[planned-hierarchy] restored $(restored_root_count)/" *
            "$(length(roots)) hash-verified root-territory shards")
        root_checkpoint_write_lock = ReentrantLock()
        next_root_territory = Threads.Atomic{Int}(1)
        println("[planned-hierarchy] root_planning_lanes=" *
                "$(root_planning_lane_count) workers_per_lane=" *
                "$(join(length.(root_worker_groups), ',')) " *
                "territories=$(length(roots))")
        flush(stdout)
        @sync for lane in 1:root_planning_lane_count
            let worker_indices = root_worker_groups[lane]
                Threads.@spawn begin
                    while true
                        territory_index = Threads.atomic_add!(
                            next_root_territory, 1)
                        territory_index > length(roots) && break
                        root_territory_completed[territory_index] && continue
                        territory = roots[territory_index]
                        cluster = _planned_cluster(
                            planned_frontier_points_cm,
                            copy(territory.site_indices);
                            partition_method=hierarchy_partition_method,
                            use_gpu=use_gpu,
                            gpu_device_count=gpu_device_count)
                        plan_root_cluster!(
                            territory.source_id, territory.source_label,
                            territory.home_segment, cluster, 0,
                            worker_indices,
                            root_plans_by_territory[territory_index],
                            root_groups_by_territory[territory_index])
                        if checkpoint_enabled
                            lock(root_checkpoint_write_lock)
                            try
                                shard_path =
                                    _write_planned_root_territory_shard!(
                                        checkpoint_dir::AbstractString,
                                        territory_index, territory,
                                        root_plans_by_territory[
                                            territory_index],
                                        root_groups_by_territory[
                                            territory_index],
                                        root_static_sha256)
                                root_territory_completed[territory_index] = true
                                println(
                                    "[planned-hierarchy] wrote root-territory " *
                                    "shard $(shard_path)")
                                flush(stdout)
                            finally
                                unlock(root_checkpoint_write_lock)
                            end
                        else
                            root_territory_completed[territory_index] = true
                        end
                    end
                end
            end
        end
        root_audit_scratch_count = 0
        root_depth1_audit_count = 0
        root_audit_rebuild_count = 0
        for maybe_scratch in root_audit_scratches
            maybe_scratch === nothing && continue
            scratch = maybe_scratch::_ProspectiveRootAuditScratch
            root_audit_scratch_count += 1
            root_depth1_audit_count += scratch.audit_count
            root_audit_rebuild_count += scratch.rebuild_count
        end
        println("[planned-hierarchy] root_depth1_audits=" *
                "$(root_depth1_audit_count) reusable_worker_scratches=" *
                "$(root_audit_scratch_count) index_rebuild_fallbacks=" *
                "$(root_audit_rebuild_count) exit_certificate_mode=" *
                "$(root_exit_certificate_mode)")
        flush(stdout)
        all(root_territory_completed) || error(
            "root planning ended with incomplete territory shards")
        for territory_index in eachindex(roots)
            append!(root_plans,
                root_plans_by_territory[territory_index])
            append!(root_candidate_groups,
                root_groups_by_territory[territory_index])
        end
        candidate_serial = _reserial_planned_root_candidate_groups!(
            root_candidate_groups, candidate_serial)
    end

    fixed_capacity_remaining = enforce_fixed_segment_capacity ?
        fill(typemax(Int), length(tree.segment_start)) : nothing
    if fixed_capacity_remaining !== nothing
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
    end
    root_capacity = tree.root_diameter_cm > 0.0 ?
        _terminal_capacity_limit(
            tree.root_diameter_cm, tree.terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=murray_transition_diameter_cm) : typemax(Int)
    root_capacity_remaining = root_capacity -
        tree.subtree_terminal_count[tree.root_vertex]
    selected_roots = nothing
    while selected_roots === nothing
        selected_roots = _select_compatible_planned_roots(
            root_candidate_groups;
            fixed_capacity_remaining=fixed_capacity_remaining,
            root_capacity_remaining=root_capacity_remaining,
            return_nothing_on_infeasible=true,
            use_gpu=use_gpu,
            gpu_device_count=gpu_device_count,
            gpu_minimum_pairs=gpu_collision_min_pairs,
            maximum_relative_objective_gap_ppm=
                root_assignment_maximum_relative_gap_ppm,
            neighborhood_passes=root_assignment_neighborhood_passes,
            neighborhood_node_limit=
                root_assignment_neighborhood_node_limit,
            global_conflict_branch_node_limit=
                root_assignment_global_node_limit,
            diagnostic_ref=root_assignment_audit_ref)
        root_assignment_audit = root_assignment_audit_ref[]
        println("[planned-root-assignment] valid=" *
            "$(root_assignment_audit.valid) territories=" *
            "$(root_assignment_audit.territory_count) candidates=" *
            "$(root_assignment_audit.candidate_count) components=" *
            "$(root_assignment_audit.component_count) largest_component=" *
            "$(root_assignment_audit.largest_component_groups) " *
            "active_candidates=" *
            "$(root_assignment_audit.candidate_count_after_reduction) " *
            "dominated=$(root_assignment_audit.dominated_candidates) " *
            "arc_removed=" *
            "$(root_assignment_audit.arc_inconsistent_candidates) " *
            "rebasable_fixed_pairs=" *
            "$(root_assignment_audit.rebasable_shared_fixed_pairs) " *
            "broad_pairs=$(root_assignment_audit.broad_phase_pairs) " *
            "exact_conflicts=$(root_assignment_audit.exact_conflict_pairs) " *
            "search_nodes=$(root_assignment_audit.search_nodes) " *
            "objective_gap_ppm=" *
            "$(get(root_assignment_audit, :certified_relative_gap_ppm, 0)) " *
            "objective_certificate=" *
            "$(get(root_assignment_audit, :objective_certificate_valid, true)) " *
            "backend=$(root_assignment_audit.backend)")
        flush(stdout)
        selected_roots === nothing || break
        pressure = _planned_root_group_incompatibility_pressure(
            root_candidate_groups, fixed_capacity_remaining)
        refinable = [index for index in eachindex(root_plans)
                     if length(root_plans[index].site_indices) > 1]
        isempty(refinable) && error(
            "no pairwise-clear root-route assignment exists even after " *
            "refining every supplied territory to singleton demand")
        refinement_group = first(sort!(refinable; by=index -> (
            -pressure[index],
            -length(root_plans[index].site_indices),
            root_plans[index].source_id,
            minimum(root_plans[index].site_indices))))
        plan = root_plans[refinement_group]
        deleteat!(root_plans, refinement_group)
        deleteat!(root_candidate_groups, refinement_group)
        root_assignment_refinement_count += 1
        root_assignment_refinement_count <
            size(planned_frontier_points_cm, 1) || error(
            "joint root refinement exceeded the finite binary hierarchy bound")
        left = plan.first_cluster::_PlannedPerfusionCluster
        right = plan.second_cluster::_PlannedPerfusionCluster
        println("[planned-hierarchy] refining joint-incompatible root " *
                "source=$(plan.source_id) " *
                "sites=$(length(plan.site_indices)) into " *
                "$(length(left.site_indices))+$(length(right.site_indices)) " *
                "pairwise_pressure=$(pressure[refinement_group]) " *
                "joint_refinements=$(root_assignment_refinement_count)")
        flush(stdout)
        replacement_root_plans = NamedTuple[]
        replacement_candidate_groups =
            Vector{Vector{_PlannedRootCandidate}}()
        replacement_workers = collect(1:preparation_worker_count)
        plan_root_cluster!(
            plan.source_id, plan.source_label, plan.home_segment,
            left, plan.refinement_depth + 1,
            replacement_workers, replacement_root_plans,
            replacement_candidate_groups)
        plan_root_cluster!(
            plan.source_id, plan.source_label, plan.home_segment,
            right, plan.refinement_depth + 1,
            replacement_workers, replacement_root_plans,
            replacement_candidate_groups)
        candidate_serial = _reserial_planned_root_candidate_groups!(
            replacement_candidate_groups, candidate_serial)
        append!(root_plans, replacement_root_plans)
        append!(root_candidate_groups, replacement_candidate_groups)
    end
    # Merge each persistent root cache exactly once.  Merging after every use
    # would double-count its cumulative instrumentation; retaining it beyond
    # root planning would be invalid because descendant commits mutate the
    # collision snapshot.
    for worker in eachindex(root_routing_caches)
        root_route_cache_contract_count += length(root_routing_caches[worker])
        for cache in values(root_routing_caches[worker])
            _merge_growth_routing_counters!(
                routing_worker_totals[worker], cache)
        end
        empty!(root_routing_caches[worker])
    end
    root_shared_blocked_edge_contract_count =
        length(root_blocked_edge_registry)
    root_shared_blocked_edge_count = sum(
        length, values(root_blocked_edge_registry); init=0)
    empty!(root_blocked_edge_registry)
    selected_roots = selected_roots::Vector{_PlannedRootCandidate}
    implicit_cluster_count = sum(
        descendant_construction_backend === :gpu_global_routed ?
            2 * length(plan.site_indices) - 1 :
            max(2 * length(plan.site_indices) - 2, 0)
        for plan in root_plans;
        init=0)
    println("[planned-hierarchy] selected a simultaneous pairwise-clear root " *
            "plan for $(length(selected_roots)) source territories")
    println("[planned-hierarchy] implicit streamed schedule represents " *
            "$(implicit_cluster_count) descendant clusters without an " *
            "eager subtree-key dictionary")
    flush(stdout)
    root_gpu_changed_segments = BitSet()
    root_gpu_full_refresh = false
    root_fixed_xcat_anchor_rebases = 0
    for root_index in eachindex(root_plans)
        plan = root_plans[root_index]
        selected = selected_roots[root_index]
        commit_attachment = _planned_rebase_fixed_xcat_anchor(
            tree, selected)
        commit_anchor = commit_attachment.anchor
        root_fixed_xcat_anchor_rebases += commit_attachment.rebased
        source_id = plan.source_id
        site_indices = plan.site_indices
        _can_add_terminal_at_anchor(
            tree, commit_anchor;
            added=length(site_indices),
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=murray_transition_diameter_cm,
            enforce_fixed_segment_capacity=
                enforce_fixed_segment_capacity) || error(
            "simultaneous root plan violated cumulative root/flow policy " *
            "before commit for source $(source_id)")
        appended = _append_hierarchical_branch!(
            tree, segment_index, collision_state,
            commit_anchor, selected.path_points, length(site_indices),
            plan.root_diameter_cm;
            max_segment_length_cm=max_segment_length_cm,
            domain=domain,
            max_anchor_gap_cm=max_anchor_gap_cm,
            synchronize_gpu=false)
        segment_index = appended.segment_index
        union!(root_gpu_changed_segments,
            appended.collision_update.gpu_changed_segments)
        root_gpu_full_refresh |=
            appended.collision_update.gpu_full_refresh
        _increment_hierarchical_fixed_ancestors!(
            tree, appended.attachment_vertex, length(site_indices))
        branch_paths += 1
        root_subtrees += 1
        branchpoint = GrowthAnchor(
            appended.endpoint_vertex, 0,
            tree.vertices[appended.endpoint_vertex])
        if descendant_construction_backend === :gpu_global_routed
            _planned_task_heap_push!(pending, _PlannedPerfusionTask(
                branchpoint,
                plan.cluster::_PlannedPerfusionCluster,
                source_id, 1, allocate_task_rank!()))
        elseif length(site_indices) == 1
            completed_sites[only(site_indices)] = true
        else
            children = (
                plan.first_cluster::_PlannedPerfusionCluster,
                plan.second_cluster::_PlannedPerfusionCluster)
            child_order = sort(collect(children); by=child -> (
                -norm(child.centroid_cm - branchpoint.point),
                minimum(child.site_indices)))
            for child in child_order
                _planned_task_heap_push!(pending, _PlannedPerfusionTask(
                    branchpoint, child, source_id, 1,
                    allocate_task_rank!()))
            end
        end
        println("[planned-hierarchy] initialized source=$(source_id) " *
                "home_segment=$(plan.home_segment) " *
                "anchor_segment=$(commit_anchor.segment) " *
                "anchor_rebased=$(commit_attachment.rebased) " *
                "sites=$(length(site_indices)) pending=$(length(pending)) " *
                "segments=$(length(tree.segment_start))")
        flush(stdout)
    end
    root_assignment_audit_ref[] = merge(
        root_assignment_audit_ref[],
        (fixed_xcat_anchor_rebases=root_fixed_xcat_anchor_rebases,))
    if !isempty(root_gpu_changed_segments)
        gpu_was_enabled = collision_state.gpu_enabled &&
            collision_state.gpu_state !== nothing
        if gpu_was_enabled
            sync_started_at = time_ns()
            _synchronize_growth_collision_gpu!(
                collision_state, tree, segment_index,
                root_gpu_changed_segments;
                full_refresh=root_gpu_full_refresh)
            gpu_epoch_sync_nanoseconds += time_ns() - sync_started_at
            gpu_epoch_sync_calls += 1
            gpu_epoch_sync_segments += length(root_gpu_changed_segments)
        end
    end
    root_planning_nanoseconds = time_ns() - root_planning_started_at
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
            root_assignment_refinement_count=
                root_assignment_refinement_count,
            root_assignment_audit=root_assignment_audit_ref[],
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

    last_checkpoint_at = time()
    batch_serial = 0
    revalidation_deferrals = 0
    conflict_deferrals = 0
    preparation_nanoseconds = Int64(0)
    conflict_nanoseconds = Int64(0)
    commit_nanoseconds = Int64(0)
    conflict_broad_phase_pairs = 0
    conflict_gpu_screened_pairs = 0
    conflict_gpu_positive_pairs = 0
    conflict_cpu_exact_pairs = 0
    conflict_exact_pairs = 0
    conflict_gpu_batches = 0
    global_descendant_audit = nothing
    if descendant_construction_backend === :gpu_global_routed &&
            !isempty(pending)
        batch_serial = 1
        global_started_at = time_ns()
        global_epoch = _prepare_global_routed_descendant_hierarchy(
            tree, pending, planned_frontier_points_cm, domain;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=murray_transition_diameter_cm,
            minimum_branch_length_cm=DEGENERATE_SEGMENT_LENGTH_CM,
            minimum_branch_length_to_diameter_ratio=0.5,
            clearance_grid_cell_size_cm=max(
                max_segment_length_cm, maximum(domain.spacing_cm)),
            external_collision_obstacles=external_collision_obstacles,
            reserved_outlet_points_cm=reserved_outlet_points_cm,
            reserved_outlet_radii_cm=reserved_outlet_radii_cm,
            use_gpu=true,
            gpu_device_count=gpu_device_count,
            maximum_reroute_waves=global_reroute_wave_limit)
        preparation_nanoseconds += time_ns() - global_started_at
        global_descendant_audit = global_epoch.audit
        if !global_epoch.audit.ready_for_materialization
            conflicts = global_epoch.mixed_geometry.
                conflicting_hierarchy_edges
            preview = first(conflicts, min(length(conflicts), 16))
            error("global GPU descendant epoch exhausted " *
                "$(global_reroute_wave_limit) exact conflict reroute waves; " *
                "the final mixed geometry certificate still rejects " *
                "$(length(conflicts)) hierarchy " *
                "edges (first ids $(preview)); serial per-edge fallback " *
                "remains disabled")
        end
        commit_started_at = time_ns()
        materialized = _bulk_append_certified_mixed_hierarchy!(
            tree, global_epoch.screened, global_epoch.routed,
            global_epoch.mixed_geometry,
            global_epoch.portal_tree_vertices;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=murray_transition_diameter_cm,
            max_segment_length_cm=max_segment_length_cm,
            require_obstacle_certificate=true)
        commit_nanoseconds += time_ns() - commit_started_at
        for (local_terminal, original_site) in
                enumerate(global_epoch.local_to_original_site)
            1 <= original_site <= length(completed_sites) || error(
                "global descendant terminal map references an invalid site")
            completed_sites[original_site] && error(
                "global descendant terminal map re-completed a site")
            materialized.terminal_tree_vertices[local_terminal] > 0 || error(
                "global descendant materializer omitted a terminal vertex")
            completed_sites[original_site] = true
        end
        branch_paths += materialized.audit.hierarchy_edges
        task_head += materialized.audit.hierarchy_edges
        empty!(pending)
        conflict_gpu_batches = 1
        conflict_gpu_positive_pairs =
            global_epoch.mixed_geometry.audit.nonincident_capsules.
                device_positive_pairs +
            global_epoch.mixed_geometry.audit.domain_and_immutable_obstacles.
                device_positive_pairs
        conflict_cpu_exact_pairs = conflict_gpu_positive_pairs
        conflict_exact_pairs =
            global_epoch.mixed_geometry.audit.nonincident_conflict_pairs +
            global_epoch.mixed_geometry.audit.
                independent_rejected_primitives
        println("[planned-hierarchy-global] terminals=" *
            "$(length(global_epoch.local_to_original_site)) edges=" *
            "$(materialized.audit.hierarchy_edges) straight=" *
            "$(materialized.audit.straight_edges) routed=" *
            "$(materialized.audit.routed_edges) route_fields=" *
            "$(materialized.audit.route_fields) appended_segments=" *
            "$(materialized.audit.appended_segments) exact_valid=true")
        flush(stdout)
    elseif descendant_construction_backend === :gpu_global_routed
        global_descendant_audit = (
            valid=true,
            ready_for_materialization=true,
            empty_descendant_epoch=true,
        )
    else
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
                    local_collision_state = screening_clones[worker_index],
                    local_routing_totals =
                        routing_worker_totals[worker_index]
                Threads.@spawn begin
                    for proposal_index in worker:active_workers:batch_count
                        proposals[proposal_index] = prepare_cluster_root(
                            tasks[proposal_index], workspace,
                            local_collision_state, local_routing_totals)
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
        conflict_graph = _planned_proposal_conflict_graph(
            proposals, tree.terminal_diameter_cm;
            use_gpu=use_gpu,
            gpu_device_count=gpu_device_count,
            gpu_minimum_pairs=gpu_collision_min_pairs)
        conflict_broad_phase_pairs += conflict_graph.broad_phase_pairs
        conflict_gpu_screened_pairs += conflict_graph.gpu_screened_pairs
        conflict_gpu_positive_pairs += conflict_graph.gpu_positive_pairs
        conflict_cpu_exact_pairs += conflict_graph.cpu_exact_pairs
        conflict_exact_pairs += conflict_graph.exact_conflict_pairs
        conflict_gpu_batches += conflict_graph.gpu_screened_pairs > 0
        selected = BitSet(_select_nonconflicting_growth_proposals(
            conflict_graph.adjacency))
        conflict_nanoseconds += time_ns() - conflict_started_at
        committed_in_batch = 0
        batch_gpu_changed_segments = BitSet()
        batch_gpu_full_refresh = false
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
            union!(batch_gpu_changed_segments,
                result.gpu_changed_segments)
            batch_gpu_full_refresh |= result.gpu_full_refresh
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
        gpu_was_enabled = collision_state.gpu_enabled &&
            collision_state.gpu_state !== nothing
        if gpu_was_enabled
            sync_started_at = time_ns()
            _synchronize_growth_collision_gpu!(
                collision_state, tree, segment_index,
                batch_gpu_changed_segments;
                full_refresh=batch_gpu_full_refresh)
            gpu_epoch_sync_nanoseconds += time_ns() - sync_started_at
            gpu_epoch_sync_calls += 1
            gpu_epoch_sync_segments += length(batch_gpu_changed_segments)
        end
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
                root_assignment_refinement_count=
                    root_assignment_refinement_count,
                root_assignment_audit=root_assignment_audit_ref[],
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
            root_assignment_refinement_count=
                root_assignment_refinement_count,
            root_assignment_audit=root_assignment_audit_ref[],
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
    fixed_capacity_audit = fixed_segment_capacity_audit(
        tree;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=murray_transition_diameter_cm)
    enforce_fixed_segment_capacity && !fixed_capacity_audit.valid &&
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
    routing_totals_cache = GrowthRoutingCache()
    for worker_totals in routing_worker_totals
        _merge_growth_routing_counters!(
            routing_totals_cache, worker_totals)
    end
    println("[planned-hierarchy] timing graph_setup_s=" *
            "$(round(graph_setup_nanoseconds / 1.0e9; digits=3)) " *
            "root_wall_s=$(round(root_planning_nanoseconds / 1.0e9; digits=3)) " *
            "prepare_wall_s=$(round(preparation_nanoseconds / 1.0e9; digits=3)) " *
            "conflict_wall_s=$(round(conflict_nanoseconds / 1.0e9; digits=3)) " *
            "commit_wall_s=$(round(commit_nanoseconds / 1.0e9; digits=3)) " *
            "astar_worker_s=$(round(routing_totals_cache.astar_nanoseconds / 1.0e9; digits=3)) " *
            "astar_calls=$(routing_totals_cache.astar_calls) " *
            "gpu_route_field_s=$(round(routing_totals_cache.gpu_route_field_nanoseconds / 1.0e9; digits=3)) " *
            "gpu_route_field_calls=$(routing_totals_cache.gpu_route_field_calls) " *
            "gpu_route_field_certified=$(routing_totals_cache.gpu_route_field_certified_calls) " *
            "self_clear_searches=$(routing_totals_cache.self_clearance_searches) " *
            "self_clear_states=$(routing_totals_cache.self_clearance_expanded_states) " *
            "self_clear_conflicts=$(routing_totals_cache.self_clearance_conflicts) " *
            "route_gpu_pairs=$(routing_totals_cache.gpu_screen_pairs) " *
            "conflict_broad_pairs=$(conflict_broad_phase_pairs) " *
            "conflict_gpu_pairs=$(conflict_gpu_screened_pairs) " *
            "conflict_cpu_exact_pairs=$(conflict_cpu_exact_pairs) " *
            "gpu_epoch_sync_calls=$(gpu_epoch_sync_calls) " *
            "gpu_epoch_sync_s=" *
            "$(round(gpu_epoch_sync_nanoseconds / 1.0e9; digits=3))")
    flush(stdout)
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
        gpu_growth_conflict_screening=
            conflict_gpu_batches > 0,
        planned_construction_batches=batch_serial,
        planned_preparation_workers=preparation_worker_count,
        planned_gpu_device_count=gpu_device_count,
        hierarchy_partition_method=hierarchy_partition_method,
        descendant_construction_backend=descendant_construction_backend,
        root_exit_certificate_mode=root_exit_certificate_mode,
        root_assignment_policy=
            :continuous_fixed_xcat_ingress_portals_certified_binary_csp_v5,
        root_connector_scope=:short_xcat_to_myocardium_ingress,
        root_ingress_portals_per_anchor=root_ingress_portals_per_anchor,
        root_assignment_maximum_relative_gap_ppm=
            root_assignment_maximum_relative_gap_ppm,
        root_assignment_neighborhood_passes=
            root_assignment_neighborhood_passes,
        root_assignment_neighborhood_node_limit=
            root_assignment_neighborhood_node_limit,
        root_assignment_global_node_limit=
            root_assignment_global_node_limit,
        global_descendant_handoff=:whole_selected_root_cluster,
        global_reroute_wave_limit=global_reroute_wave_limit,
        gpu_global_descendant_audit=global_descendant_audit,
        planned_conflict_deferrals=conflict_deferrals,
        planned_revalidation_deferrals=revalidation_deferrals,
        planned_joint_root_refinements=root_assignment_refinement_count,
        planned_root_assignment_audit=root_assignment_audit_ref[],
        planned_root_fixed_xcat_anchor_rebases=get(
            root_assignment_audit_ref[], :fixed_xcat_anchor_rebases, 0),
        planned_root_route_cache_contracts=root_route_cache_contract_count,
        planned_root_shared_blocked_edge_contracts=
            root_shared_blocked_edge_contract_count,
        planned_root_shared_blocked_edges=root_shared_blocked_edge_count,
        fixed_segment_flow_policy=fixed_segment_flow_policy,
        fixed_segment_murray_capacity_valid=fixed_capacity_audit.valid,
        fixed_segment_murray_overloaded_count=
            fixed_capacity_audit.overloaded_count,
        fixed_segment_murray_maximum_utilization=
            fixed_capacity_audit.max_utilization,
        planned_conflict_backend=
            conflict_gpu_batches > 0 ?
            :multigpu_sparse_pair_screen_cpu_exact_positive :
            :cpu_sweep_exact,
        planned_conflict_broad_phase_pairs=conflict_broad_phase_pairs,
        planned_conflict_gpu_screened_pairs=
            conflict_gpu_screened_pairs,
        planned_conflict_gpu_positive_pairs=
            conflict_gpu_positive_pairs,
        planned_conflict_cpu_exact_pairs=conflict_cpu_exact_pairs,
        planned_conflict_exact_pairs=conflict_exact_pairs,
        planned_conflict_gpu_batches=conflict_gpu_batches,
        gpu_collision_queries=collision_totals.queries,
        gpu_collision_pairs=collision_totals.pairs,
        gpu_collision_seconds=collision_totals.seconds,
        route_astar_calls=routing_totals_cache.astar_calls,
        route_astar_seconds=
            routing_totals_cache.astar_nanoseconds / 1.0e9,
        route_gpu_field_calls=
            routing_totals_cache.gpu_route_field_calls,
        route_gpu_field_seconds=
            routing_totals_cache.gpu_route_field_nanoseconds / 1.0e9,
        route_gpu_field_certified_calls=
            routing_totals_cache.gpu_route_field_certified_calls,
        route_astar_budget_exhaustions=
            routing_totals_cache.astar_budget_exhaustions,
        route_bidirectional_fallbacks=
            routing_totals_cache.bidirectional_fallbacks,
        route_path_edges_checked=
            routing_totals_cache.path_edges_checked,
        route_newly_blocked_edges=
            routing_totals_cache.newly_blocked_edges,
        route_reroutes=routing_totals_cache.reroutes,
        route_gpu_screen_calls=
            routing_totals_cache.gpu_screen_calls,
        route_gpu_screen_pairs=
            routing_totals_cache.gpu_screen_pairs,
        route_gpu_screen_seconds=
            routing_totals_cache.gpu_screen_nanoseconds / 1.0e9,
        route_gpu_candidate_seconds=
            routing_totals_cache.gpu_candidate_nanoseconds / 1.0e9,
        route_gpu_confirmed_edges=
            routing_totals_cache.gpu_confirmed_edges,
        route_gpu_certified_edges=
            routing_totals_cache.gpu_certified_edges,
        route_cpu_clearance_checks=
            routing_totals_cache.cpu_clearance_checks,
        route_cpu_clearance_seconds=
            routing_totals_cache.cpu_clearance_nanoseconds / 1.0e9,
        route_self_clearance_searches=
            routing_totals_cache.self_clearance_searches,
        route_self_clearance_expanded_states=
            routing_totals_cache.self_clearance_expanded_states,
        route_self_clearance_generated_states=
            routing_totals_cache.self_clearance_generated_states,
        route_self_clearance_conflicts=
            routing_totals_cache.self_clearance_conflicts,
        route_self_clearance_state_limit_exhaustions=
            routing_totals_cache.self_clearance_state_limit_exhaustions,
        route_success_cache_hits=
            routing_totals_cache.successful_route_hits,
        route_failure_cache_hits=
            routing_totals_cache.failed_route_hits,
        route_graph_setup_seconds=graph_setup_nanoseconds / 1.0e9,
        growth_root_planning_seconds=
            root_planning_nanoseconds / 1.0e9,
        gpu_epoch_sync_calls=gpu_epoch_sync_calls,
        gpu_epoch_sync_segments=gpu_epoch_sync_segments,
        gpu_epoch_sync_seconds=gpu_epoch_sync_nanoseconds / 1.0e9,
        growth_prepare_seconds=preparation_nanoseconds / 1.0e9,
        growth_conflict_seconds=conflict_nanoseconds / 1.0e9,
        growth_commit_seconds=commit_nanoseconds / 1.0e9,
        graph_components=graph_diag.components,
        graph_largest_component_nodes=graph_diag.largest_component_nodes,
        graph_largest_component_fraction=graph_diag.largest_component_fraction,
        graph_isolated_nodes=graph_diag.isolated_nodes,
        graph_edges=graph_diag.edges,
        graph_maximum_edge_length_cm=sgrid.maximum_edge_length_cm,
        route_graph_base_policy=
            :adjacent_occupied_blocks_exact_domain_v1,
        hierarchical_root_subtrees=root_subtrees,
        hierarchical_branch_paths=branch_paths,
        hierarchical_source_territories=source_territory_count,
    )
    tree_stats = (
        terminals=length(_eligible_terminal_vertices(
            tree; skip_xcat=true)),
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
