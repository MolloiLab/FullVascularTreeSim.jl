"""
    Flow-oriented exports and audits.

The geometry CSV is useful for visualization, but flow solvers need a stricter
arterial network and diagnostics for path depth, resistance, and topology.
These helpers do not change the grown geometry. They create separate flow-ready
artifacts so distal beds can be lumped/pruned without hiding what the generator
actually produced.
"""

const DEFAULT_BLOOD_VISCOSITY_POISE = 0.035  # 3.5 cP
const DEFAULT_BLOOD_DENSITY_G_PER_CM3 = 1.06
const STANDARD_GRAVITY_CM_PER_S2 = 980.665
const MMHG_TO_DYN_PER_CM2 = 1333.22

_segment_length_cm(tree::GrowthTree, s::Int) =
    norm(tree.vertices[tree.segment_end[s]] - tree.vertices[tree.segment_start[s]])

function _segment_parent_ids(tree::GrowthTree)
    parent_ids = zeros(Int, length(tree.segment_start))
    for s in eachindex(tree.segment_start)
        start_v = tree.segment_start[s]
        parent_ids[s] = tree.incoming_segment[start_v]
    end
    return parent_ids
end

function _segment_role(tree::GrowthTree, s::Int)
    label = lowercase(tree.segment_label[s])
    if occursin("vein", label) || occursin("ven", label)
        return "vein"
    elseif tree.is_xcat[s]
        return "fixed_artery"
    else
        return "grown_artery"
    end
end

_is_vein_segment(tree::GrowthTree, s::Int) = _segment_role(tree, s) == "vein"

function _is_arterial_segment(tree::GrowthTree, s::Int;
                              include_fixed_arteries::Bool=true,
                              include_grown::Bool=true)
    _is_vein_segment(tree, s) && return false
    tree.is_xcat[s] ? include_fixed_arteries : include_grown
end

function _poiseuille_resistance(length_cm::Float64, diameter_cm::Float64;
                                viscosity_poise::Float64=DEFAULT_BLOOD_VISCOSITY_POISE)
    diameter_cm <= 0.0 && return Inf
    radius_cm = 0.5 * diameter_cm
    return 8.0 * viscosity_poise * length_cm / (pi * radius_cm^4)
end

function _children_segments(tree::GrowthTree; arterial_only::Bool=false)
    children = [Int[] for _ in eachindex(tree.vertices)]
    for s in eachindex(tree.segment_start)
        arterial_only && !_is_arterial_segment(tree, s) && continue
        push!(children[tree.segment_start[s]], s)
    end
    return children
end

function _tree_topology_metrics(tree::GrowthTree; arterial_only::Bool=false,
                                viscosity_poise::Float64=DEFAULT_BLOOD_VISCOSITY_POISE)
    nseg = length(tree.segment_start)
    nv = length(tree.vertices)
    parent_ids = _segment_parent_ids(tree)
    child_segments = _children_segments(tree; arterial_only=arterial_only)
    generation = zeros(Int, nseg)
    branchpoint_generation = zeros(Int, nseg)
    root_vertex = zeros(Int, nv)
    path_length_cm = zeros(Float64, nv)
    path_resistance = zeros(Float64, nv)

    root_vertices = [v for v in eachindex(tree.vertices) if tree.parent_vertex[v] == 0]
    stack = Tuple{Int, Int, Int}[]
    for root in root_vertices
        root_vertex[root] = root
        for s in child_segments[root]
            push!(stack, (s, 1, root))
        end
        while !isempty(stack)
            s, gen, root = pop!(stack)
            start_v = tree.segment_start[s]
            end_v = tree.segment_end[s]
            generation[s] = gen
            parent_seg = parent_ids[s]
            if parent_seg == 0
                branchpoint_generation[s] = 1
            else
                parent_branch_gen = branchpoint_generation[parent_seg]
                parent_branch_gen == 0 && (parent_branch_gen = 1)
                # Degree-2 vertices are polyline samples along the same vessel,
                # not new physiological generations. Increment only when a
                # segment leaves a true branchpoint.
                branchpoint_generation[s] = parent_branch_gen +
                    (length(child_segments[start_v]) == 1 ? 0 : 1)
            end
            root_vertex[end_v] = root
            len_cm = _segment_length_cm(tree, s)
            path_length_cm[end_v] = path_length_cm[start_v] + len_cm
            path_resistance[end_v] = path_resistance[start_v] +
                _poiseuille_resistance(len_cm, tree.segment_diameter_cm[s];
                    viscosity_poise=viscosity_poise)
            for child_s in child_segments[end_v]
                push!(stack, (child_s, gen + 1, root))
            end
        end
    end

    vertex_order = ones(Int, nv)
    visited = falses(nv)
    function strahler_vertex(v::Int)
        visited[v] && return vertex_order[v]
        orders = Int[]
        for s in child_segments[v]
            push!(orders, strahler_vertex(tree.segment_end[s]))
        end
        if isempty(orders)
            vertex_order[v] = 1
        else
            max_order = maximum(orders)
            vertex_order[v] = count(==(max_order), orders) >= 2 ? max_order + 1 : max_order
        end
        visited[v] = true
        return vertex_order[v]
    end
    for root in root_vertices
        strahler_vertex(root)
    end
    segment_order = [vertex_order[tree.segment_end[s]] for s in 1:nseg]

    return (
        parent_ids=parent_ids,
        generation=generation,
        branchpoint_generation=branchpoint_generation,
        strahler_order=segment_order,
        root_vertex=root_vertex,
        path_length_cm=path_length_cm,
        path_resistance=path_resistance,
        children_segments=child_segments,
    )
end

function _csv_text(value)
    text = string(value)
    if occursin(",", text) || occursin("\"", text) ||
            occursin("\n", text) || occursin("\r", text)
        return "\"" * replace(text, "\"" => "\"\"") * "\""
    end
    return text
end

function _path_chain_stats(tree::GrowthTree, path_segments::Vector{Int}, metrics)
    isempty(path_segments) && return (0, 0, 0)
    degree2_count = 0
    current_run = 0
    max_run = 0
    for s in path_segments
        current_run += 1
        # `path_segments` is root-to-terminal. A segment remains in the same
        # unbranched chain when its end vertex has exactly one arterial child.
        end_v = tree.segment_end[s]
        if length(metrics.children_segments[end_v]) == 1
            degree2_count += 1
        else
            max_run = max(max_run, current_run)
            current_run = 0
        end
    end
    max_run = max(max_run, current_run)
    return (length(path_segments), degree2_count, max_run)
end

function _write_segment_row(io, branch::String, tree::GrowthTree, s::Int, parent_seg_id::Int)
    a = tree.vertices[tree.segment_start[s]]
    b = tree.vertices[tree.segment_end[s]]
    length_cm = norm(b - a)
    diameter_cm = tree.segment_diameter_cm[s]
    println(io, join((
        _csv_text(branch), s, parent_seg_id,
        a[1], a[2], a[3],
        b[1], b[2], b[3],
        (a[1] + b[1]) / 2,
        (a[2] + b[2]) / 2,
        (a[3] + b[3]) / 2,
        10.0 * length_cm,
        1.0e4 * diameter_cm,
        _csv_text(tree.segment_label[s]),
    ), ","))
end

function write_arterial_growth_csv(path::AbstractString, branch::String, tree::GrowthTree;
                                   include_fixed_arteries::Bool=true,
                                   include_grown::Bool=true)
    parent_ids = _segment_parent_ids(tree)
    open(path, "w") do io
        println(io, "branch,segment_id,parent_segment_id,x1_cm,y1_cm,z1_cm,x2_cm,y2_cm,z2_cm,xmid_cm,ymid_cm,zmid_cm,length_mm,diameter_um,label")
        for s in eachindex(tree.segment_start)
            _is_arterial_segment(tree, s;
                include_fixed_arteries=include_fixed_arteries,
                include_grown=include_grown) || continue
            parent = parent_ids[s]
            parent > 0 && !_is_arterial_segment(tree, parent;
                include_fixed_arteries=include_fixed_arteries,
                include_grown=include_grown) && (parent = 0)
            _write_segment_row(io, branch, tree, s, parent)
        end
    end
    return path
end

function _stream_subdivision_terminals(tree::GrowthTree; skip_xcat::Bool=false)
    terminals = Int[]
    for v in eachindex(tree.vertices)
        isempty(tree.children[v]) || continue
        seg = tree.incoming_segment[v]
        seg == 0 && continue
        skip_xcat && tree.is_xcat[seg] && continue
        push!(terminals, v)
    end
    return terminals
end

@inline function _target_terminal_distance2(target_points_cm::Matrix{Float64},
                                            target::Int,
                                            terminal_points_cm::Matrix{Float64},
                                            terminal::Int)
    dx = target_points_cm[target, 1] - terminal_points_cm[terminal, 1]
    dy = target_points_cm[target, 2] - terminal_points_cm[terminal, 2]
    dz = target_points_cm[target, 3] - terminal_points_cm[terminal, 3]
    return dx * dx + dy * dy + dz * dz
end

function _terminal_demand_capacities(tree::GrowthTree, terminals::Vector{Int},
                                     target_diameter_cm::Float64;
                                     gamma::Float64,
                                     proximal_gamma::Float64,
                                     transition_diameter_cm::Float64)
    capacities = Vector{Int}(undef, length(terminals))
    for (position, terminal) in enumerate(terminals)
        segment = tree.incoming_segment[terminal]
        segment > 0 || error("Routed terminal $(terminal) has no incoming segment")
        capacities[position] = _terminal_capacity_limit(
            tree.segment_diameter_cm[segment], target_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
    end
    return capacities
end

function _deferred_acceptance_target_owners(
        target_points_cm::Matrix{Float64},
        terminal_points_cm::Matrix{Float64},
        preferences::Matrix{Int32}, capacities::Vector{Int})
    n_targets, candidate_count = size(preferences)
    owners = zeros(Int32, n_targets)
    next_preference = zeros(Int, n_targets)
    held_targets = [Int32[] for _ in capacities]
    queue = Int32[target for target in 1:n_targets]
    head = 1
    proposals = 0
    while head <= length(queue)
        target = Int(queue[head])
        head += 1
        while owners[target] == 0 && next_preference[target] < candidate_count
            next_preference[target] += 1
            terminal = Int(preferences[target, next_preference[target]])
            proposals += 1
            capacities[terminal] == 0 && continue
            held = held_targets[terminal]
            if length(held) < capacities[terminal]
                push!(held, Int32(target))
                owners[target] = Int32(terminal)
                break
            end

            worst_position = 1
            worst_target = Int(held[1])
            worst_distance2 = _target_terminal_distance2(
                target_points_cm, worst_target, terminal_points_cm, terminal)
            for position in 2:length(held)
                accepted_target = Int(held[position])
                distance2 = _target_terminal_distance2(
                    target_points_cm, accepted_target,
                    terminal_points_cm, terminal)
                if distance2 > worst_distance2 ||
                        (distance2 == worst_distance2 && accepted_target > worst_target)
                    worst_position = position
                    worst_target = accepted_target
                    worst_distance2 = distance2
                end
            end
            proposed_distance2 = _target_terminal_distance2(
                target_points_cm, target, terminal_points_cm, terminal)
            if proposed_distance2 < worst_distance2 ||
                    (proposed_distance2 == worst_distance2 && target < worst_target)
                held[worst_position] = Int32(target)
                owners[target] = Int32(terminal)
                owners[worst_target] = 0
                push!(queue, Int32(worst_target))
                break
            end
        end
    end
    return owners, proposals
end

"""
Assign demand points to diameter-limited routed terminals by many-to-one
deferred acceptance. Demand points and terminals rank one another by exact
Euclidean distance. Terminal quotas are hard Murray capacities. Every target
starts with a small exact nearest-neighbor list; only a displaced target that
exhausts its list expands that exact list and continues proposing. Once an
assigned target lies within its exact list, omitted sites are farther than its
owner and cannot form a blocking pair.
"""
function _capacitated_stable_target_owners(
        target_points_cm::Matrix{Float64},
        terminal_points::Vector{SVector{3, Float64}},
        terminal_points_cm::Matrix{Float64}, terminal_grid::PointCloudGrid,
        capacities::Vector{Int}; initial_candidate_count::Int=8)
    n_targets = size(target_points_cm, 1)
    n_terminals = length(terminal_points)
    length(capacities) == n_terminals || error(
        "Terminal capacity vector does not match the terminal point set")
    total_capacity = sum(Int128(capacity) for capacity in capacities)
    total_capacity >= n_targets || error(
        "Demand-conditioned subdivision is Murray-infeasible before geometry " *
        "construction: $(n_targets) final demands exceed the routed terminals' " *
        "total reserved capacity $(total_capacity). Increase the explicit routed " *
        "terminal diameter or complete more routed terminals.")
    zero_capacity = findall(==(0), capacities)
    isempty(zero_capacity) || error(
        "Demand-conditioned subdivision has $(length(zero_capacity)) routed " *
        "terminal(s) with zero Murray capacity at the final diameter; first " *
        "terminal positions: $(first(zero_capacity, min(10, length(zero_capacity))))")

    initial_count = min(n_terminals, max(1, initial_candidate_count))
    println("[demand-subdivide-match] building exact $(initial_count)-nearest " *
            "initial preferences for $(n_targets) targets and $(n_terminals) terminals")
    flush(stdout)
    initial_preferences = Matrix{Int32}(undef, n_targets, initial_count)
    Threads.@threads for target in axes(target_points_cm, 1)
        point = SVector(target_points_cm[target, 1],
                        target_points_cm[target, 2],
                        target_points_cm[target, 3])
        nearest = _exact_k_nearest_point_indices(
            terminal_points, terminal_grid, point, initial_count)
        for rank in eachindex(nearest)
            initial_preferences[target, rank] = Int32(nearest[rank])
        end
    end
    nearest_counts = zeros(Int, n_terminals)
    for target in axes(initial_preferences, 1)
        nearest_counts[Int(initial_preferences[target, 1])] += 1
    end
    nearest_overloaded_terminals = count(terminal ->
        nearest_counts[terminal] > capacities[terminal], eachindex(capacities))

    owners = zeros(Int32, n_targets)
    next_preference = zeros(Int32, n_targets)
    held_targets = [Int32[] for _ in capacities]
    queue = collect(Int32(1):Int32(n_targets))
    expanded_preferences = Dict{Int32, Vector{Int32}}()
    head = 1
    proposals = 0
    max_candidate_count = initial_count
    while head <= length(queue)
        target32 = queue[head]
        target = Int(target32)
        head += 1
        while owners[target] == 0
            expanded = get(expanded_preferences, target32, nothing)
            available = expanded === nothing ? initial_count : length(expanded)
            if next_preference[target] >= available
                available == n_terminals && error(
                    "Capacitated deferred acceptance exhausted every terminal " *
                    "for target $(target) despite sufficient aggregate capacity; " *
                    "this indicates an internal matching error")
                candidate_count = min(
                    n_terminals, max(available + 1, 2 * available))
                point = SVector(target_points_cm[target, 1],
                                target_points_cm[target, 2],
                                target_points_cm[target, 3])
                nearest = _exact_k_nearest_point_indices(
                    terminal_points, terminal_grid, point, candidate_count)
                expanded = Int32.(nearest)
                expanded_preferences[target32] = expanded
                max_candidate_count = max(max_candidate_count, candidate_count)
            end

            next_preference[target] += 1
            rank = Int(next_preference[target])
            terminal = Int(expanded === nothing ?
                initial_preferences[target, rank] : expanded[rank])
            proposals += 1
            capacities[terminal] == 0 && continue
            held = held_targets[terminal]
            if length(held) < capacities[terminal]
                push!(held, target32)
                owners[target] = Int32(terminal)
                break
            end

            worst_position = 1
            worst_target = Int(held[1])
            worst_distance2 = _target_terminal_distance2(
                target_points_cm, worst_target, terminal_points_cm, terminal)
            for position in 2:length(held)
                accepted_target = Int(held[position])
                distance2 = _target_terminal_distance2(
                    target_points_cm, accepted_target,
                    terminal_points_cm, terminal)
                if distance2 > worst_distance2 ||
                        (distance2 == worst_distance2 && accepted_target > worst_target)
                    worst_position = position
                    worst_target = accepted_target
                    worst_distance2 = distance2
                end
            end
            proposed_distance2 = _target_terminal_distance2(
                target_points_cm, target, terminal_points_cm, terminal)
            if proposed_distance2 < worst_distance2 ||
                    (proposed_distance2 == worst_distance2 && target < worst_target)
                held[worst_position] = target32
                owners[target] = Int32(terminal)
                owners[worst_target] = 0
                push!(queue, Int32(worst_target))
                break
            end
        end
    end

    nearest_reassignments = count(target ->
        owners[target] != initial_preferences[target, 1], eachindex(owners))
    max_distance2 = maximum((
        _target_terminal_distance2(
            target_points_cm, target, terminal_points_cm,
            Int(owners[target]))
        for target in eachindex(owners)); init=0.0)
    println("[demand-subdivide-match] complete proposals=$(proposals) " *
            "expanded_targets=$(length(expanded_preferences)) " *
            "max_candidate_count=$(max_candidate_count) " *
            "nearest_group_range=$(minimum(nearest_counts)):$(maximum(nearest_counts)) " *
            "nearest_overloaded_terminals=$(nearest_overloaded_terminals)")
    flush(stdout)
    return (
        owners=owners,
        candidate_count=max_candidate_count,
        proposals=proposals,
        nearest_reassignments=nearest_reassignments,
        nearest_group_minimum=minimum(nearest_counts),
        nearest_group_maximum=maximum(nearest_counts),
        nearest_overloaded_terminals=nearest_overloaded_terminals,
        max_assignment_distance_cm=sqrt(max_distance2),
    )
end

function _assert_demand_assignment_locality(
        assignment, maximum_nearest_reassignments::Int)
    maximum_nearest_reassignments >= 0 || error(
        "maximum_nearest_reassignments must be nonnegative")
    assignment.nearest_reassignments <= maximum_nearest_reassignments || error(
        "Demand-conditioned assignment would move " *
        "$(assignment.nearest_reassignments) target(s) away from their exact " *
        "nearest routed terminal before geometry construction; allowed=" *
        "$(maximum_nearest_reassignments), nearest_group_range=" *
        "$(assignment.nearest_group_minimum):$(assignment.nearest_group_maximum), " *
        "nearest_overloaded_terminals=" *
        "$(assignment.nearest_overloaded_terminals). The construction envelope " *
        "must be increased and growth rerun; capacity may not transport demand " *
        "between Voronoi territories.")
    return assignment
end

function _assign_targets_to_terminals(tree::GrowthTree, terminals::Vector{Int},
                                      target_points_cm::Matrix{Float64};
                                      target_diameter_cm::Float64,
                                      gamma::Float64=3.0,
                                      proximal_gamma::Float64=gamma,
                                      transition_diameter_cm::Float64=Inf)
    isempty(terminals) && error("Demand-conditioned subdivision has no routed terminals")
    size(target_points_cm, 1) >= length(terminals) ||
        error("Demand-conditioned subdivision needs at least one target per routed terminal")
    terminal_points = [tree.vertices[terminal] for terminal in terminals]
    terminal_matrix = Matrix{Float64}(undef, length(terminals), 3)
    for index in eachindex(terminals)
        terminal_matrix[index, 1] = terminal_points[index][1]
        terminal_matrix[index, 2] = terminal_points[index][2]
        terminal_matrix[index, 3] = terminal_points[index][3]
    end
    pad = 1.0e-9
    lo = ntuple(axis -> minimum(@view terminal_matrix[:, axis]) - pad, 3)
    hi = ntuple(axis -> maximum(@view terminal_matrix[:, axis]) + pad, 3)
    grid = _build_point_grid(terminal_matrix, lo, hi; max_extent_divisor=0.0)
    capacities = _terminal_demand_capacities(
        tree, terminals, target_diameter_cm;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
    assignment = _capacitated_stable_target_owners(
        target_points_cm, terminal_points, terminal_matrix, grid, capacities)
    owners = assignment.owners
    counts = zeros(Int, length(terminals))
    for owner in owners
        counts[Int(owner)] += 1
    end
    empty_terminals = findall(==(0), counts)
    isempty(empty_terminals) ||
        error("Demand-conditioned subdivision left $(length(empty_terminals)) routed terminal(s) without target demand; first terminal positions: $(first(empty_terminals, min(10, length(empty_terminals))))")
    overloaded_terminals = findall(position ->
        counts[position] > capacities[position], eachindex(counts))
    isempty(overloaded_terminals) || error(
        "Demand-conditioned assignment exceeded hard Murray capacity at " *
        "$(length(overloaded_terminals)) terminal(s); first terminal positions: " *
        "$(first(overloaded_terminals, min(10, length(overloaded_terminals))))")
    offsets = zeros(Int, length(terminals) + 1)
    for terminal in eachindex(terminals)
        offsets[terminal + 1] = offsets[terminal] + counts[terminal]
    end
    cursor = copy(offsets[1:end-1])
    target_order = Vector{Int32}(undef, length(owners))
    for target in eachindex(owners)
        owner = Int(owners[target])
        cursor[owner] += 1
        target_order[cursor[owner]] = Int32(target)
    end
    total_capacity = sum(Int128(capacity) for capacity in capacities)
    println("[demand-subdivide] assigned $(length(owners)) targets to $(length(terminals)) " *
            "terminals by capacitated Euclidean deferred acceptance; " *
            "group_range=$(minimum(counts)):$(maximum(counts)) " *
            "capacity_range=$(minimum(capacities)):$(maximum(capacities)) " *
            "capacity_spare=$(total_capacity - length(owners)) " *
            "nearest_reassignments=$(assignment.nearest_reassignments) " *
            "nearest_group_range=$(assignment.nearest_group_minimum):$(assignment.nearest_group_maximum) " *
            "nearest_overloaded_terminals=$(assignment.nearest_overloaded_terminals) " *
            "candidate_count=$(assignment.candidate_count) " *
            "proposals=$(assignment.proposals)")
    flush(stdout)
    return target_order, offsets, counts, owners, terminal_matrix, grid,
        capacities, assignment
end

function _demand_point_has_territory_clearance(
        point::SVector{3, Float64}, owner::Int,
        terminal_points_cm::Matrix{Float64}, terminal_grid::PointCloudGrid,
        vessel_radius_cm::Float64)
    1 <= owner <= size(terminal_points_cm, 1) ||
        error("Demand-territory owner is outside the terminal point set")
    vessel_radius_cm >= 0.0 || error("Demand-territory vessel radius must be nonnegative")
    site = SVector(terminal_points_cm[owner, 1],
                   terminal_points_cm[owner, 2],
                   terminal_points_cm[owner, 3])
    displacement = point - site
    distance_to_site_cm = norm(displacement)

    # For another site u at distance D from the owner site t, the signed
    # distance from x to their Voronoi bisector is
    # D/2 - dot(x-t, (u-t)/D). Sites with D >= 2(|x-t|+r) therefore cannot
    # constrain an r-radius tube around x and need not be enumerated.
    search_radius_cm = 2.0 * (distance_to_site_cm + vessel_radius_cm)
    candidates = _point_grid_radius_candidates(
        terminal_points_cm, terminal_grid, site, search_radius_cm)
    required_margin_cm = vessel_radius_cm * (1.0 + 1.0e-9)
    for other in candidates
        other == owner && continue
        separation = SVector(terminal_points_cm[other, 1],
                             terminal_points_cm[other, 2],
                             terminal_points_cm[other, 3]) - site
        site_distance_cm = norm(separation)
        site_distance_cm > DEGENERATE_SEGMENT_LENGTH_CM || return false
        bisector_margin_cm = 0.5 * site_distance_cm -
            dot(displacement, separation) / site_distance_cm
        bisector_margin_cm >= required_margin_cm || return false
    end
    return true
end

function _halfspace_candidate_is_feasible(
        candidate::SVector{3, Float64}, normals::Vector{SVector{3, Float64}},
        bounds::Vector{Float64}, constraints, tolerance_cm::Float64)
    for constraint in constraints
        dot(normals[constraint], candidate) - bounds[constraint] <= tolerance_cm ||
            return false
    end
    return true
end

function _project_onto_working_halfspaces(
        point::SVector{3, Float64}, normals::Vector{SVector{3, Float64}},
        bounds::Vector{Float64}, working::Vector{Int}, tolerance_cm::Float64)
    _halfspace_candidate_is_feasible(
        point, normals, bounds, working, tolerance_cm) && return point

    best = SVector(Inf, Inf, Inf)
    best_distance2 = Inf
    dual_tolerance_cm = tolerance_cm
    independence_tolerance = 1.0e-12

    function retain_candidate(candidate::SVector{3, Float64})
        _halfspace_candidate_is_feasible(
            candidate, normals, bounds, working, tolerance_cm) || return
        distance2 = sum(abs2, candidate - point)
        if distance2 < best_distance2
            best = candidate
            best_distance2 = distance2
        end
        return
    end

    for first_position in eachindex(working)
        first_constraint = working[first_position]
        first_normal = normals[first_constraint]
        first_rhs = dot(first_normal, point) - bounds[first_constraint]
        first_rhs >= -dual_tolerance_cm &&
            retain_candidate(point - max(first_rhs, 0.0) * first_normal)

        for second_position in (first_position + 1):length(working)
            second_constraint = working[second_position]
            second_normal = normals[second_constraint]
            second_rhs = dot(second_normal, point) - bounds[second_constraint]
            cross_dot = dot(first_normal, second_normal)
            gram_determinant = 1.0 - cross_dot * cross_dot
            if gram_determinant > independence_tolerance
                first_multiplier =
                    (first_rhs - cross_dot * second_rhs) / gram_determinant
                second_multiplier =
                    (second_rhs - cross_dot * first_rhs) / gram_determinant
                if first_multiplier >= -dual_tolerance_cm &&
                        second_multiplier >= -dual_tolerance_cm
                    retain_candidate(point - max(first_multiplier, 0.0) * first_normal -
                        max(second_multiplier, 0.0) * second_normal)
                end
            end

            for third_position in (second_position + 1):length(working)
                third_constraint = working[third_position]
                third_normal = normals[third_constraint]
                gram = @SMatrix [
                    1.0 cross_dot dot(first_normal, third_normal)
                    cross_dot 1.0 dot(second_normal, third_normal)
                    dot(first_normal, third_normal) dot(second_normal, third_normal) 1.0
                ]
                abs(det(gram)) > independence_tolerance || continue
                rhs = @SVector [
                    first_rhs,
                    second_rhs,
                    dot(third_normal, point) - bounds[third_constraint],
                ]
                multipliers = gram \ rhs
                minimum(multipliers) >= -dual_tolerance_cm || continue
                retain_candidate(point -
                    max(multipliers[1], 0.0) * first_normal -
                    max(multipliers[2], 0.0) * second_normal -
                    max(multipliers[3], 0.0) * third_normal)
            end
        end
    end
    isfinite(best_distance2) || error(
        "Active-set halfspace projection found no feasible KKT candidate for " *
        "$(length(working)) working constraints")
    return best
end

function _project_point_onto_halfspaces(
        point::SVector{3, Float64}, normals::Vector{SVector{3, Float64}},
        bounds::Vector{Float64}, tolerance_cm::Float64)
    candidate = point
    working = Int[]
    in_working_set = falses(length(normals))
    for iteration in 0:length(normals)
        most_violated = 0
        maximum_violation_cm = -Inf
        for constraint in eachindex(normals)
            violation_cm = dot(normals[constraint], candidate) - bounds[constraint]
            if violation_cm > maximum_violation_cm
                maximum_violation_cm = violation_cm
                most_violated = constraint
            end
        end
        maximum_violation_cm <= tolerance_cm &&
            return candidate, length(working), maximum_violation_cm
        iteration == length(normals) && error(
            "Active-set halfspace projection exhausted all $(length(normals)) " *
            "constraints with maximum_violation_cm=$(maximum_violation_cm)")
        in_working_set[most_violated] && error(
            "Active-set halfspace projection retained a violated working " *
            "constraint: index=$(most_violated) violation_cm=$(maximum_violation_cm) " *
            "working_constraints=$(length(working))")
        push!(working, most_violated)
        in_working_set[most_violated] = true
        candidate = _project_onto_working_halfspaces(
            point, normals, bounds, working, tolerance_cm)
    end
    error("Active-set halfspace projection reached an unreachable loop exit")
end

function _project_demand_point_to_territory(
        point::SVector{3, Float64}, owner::Int,
        terminal_points_cm::Matrix{Float64}, terminal_grid::PointCloudGrid,
        vessel_radius_cm::Float64)
    _demand_point_has_territory_clearance(
        point, owner, terminal_points_cm, terminal_grid, vessel_radius_cm) &&
        return point, 0.0

    site = SVector(terminal_points_cm[owner, 1],
                   terminal_points_cm[owner, 2],
                   terminal_points_cm[owner, 3])
    point_distance_cm = norm(point - site)
    scale_cm = max(norm(point), norm(site), point_distance_cm,
        vessel_radius_cm, 1.0)
    # The feasibility tolerance is 0.01 nm, far below this model's 8 um
    # resolution. The active-set solve enforces KKT optimality algebraically;
    # it does not rely on a scale-dependent displacement stopping rule.
    projection_tolerance_cm = max(
        1.0e-9, 4096.0 * eps(Float64) * scale_cm)
    numerical_guard_cm = 1.1 * projection_tolerance_cm
    required_margin_cm =
        vessel_radius_cm * (1.0 + 2.0e-9) + numerical_guard_cm

    # The owner site is a feasible reference point. Therefore the Euclidean
    # projection moves no farther than |point-site|, and its distance to the
    # site is at most twice that value. Any competitor farther than
    # 2(2|point-site|+r) cannot bind the projection because its bisector margin
    # throughout that ball is at least r.
    search_radius_cm = 2.0 * (2.0 * point_distance_cm + required_margin_cm)
    candidates = _point_grid_radius_candidates(
        terminal_points_cm, terminal_grid, site, search_radius_cm)
    normals = SVector{3, Float64}[]
    bounds = Float64[]
    for other in candidates
        other == owner && continue
        other_site = SVector(terminal_points_cm[other, 1],
                             terminal_points_cm[other, 2],
                             terminal_points_cm[other, 3])
        separation = other_site - site
        site_distance_cm = norm(separation)
        site_distance_cm > DEGENERATE_SEGMENT_LENGTH_CM ||
            error("Demand territories contain coincident routed terminal sites")
        site_distance_cm >= 2.0 * required_margin_cm ||
            error("A routed terminal has no finite-radius Voronoi core at the requested vessel radius")
        normal = separation / site_distance_cm
        # owner halfspace: normal dot x <= normal dot midpoint - radius
        push!(normals, normal)
        push!(bounds,
            dot(normal, 0.5 * (site + other_site)) - required_margin_cm)
    end
    isempty(normals) &&
        error("No Voronoi constraint was found for a territory-invalid demand point")

    # In R^3, the projection KKT normal is generated by at most three
    # independent active halfspaces. Constraint generation adds the most
    # violated plane and exactly re-solves that fixed-dimensional QP, avoiding
    # pathological cycling over thousands of inactive Voronoi planes.
    projected, _, _ = _project_point_onto_halfspaces(
        point, normals, bounds, projection_tolerance_cm)
    _demand_point_has_territory_clearance(
        projected, owner, terminal_points_cm, terminal_grid, vessel_radius_cm) ||
        error("Projected demand outlet does not satisfy its finite-radius Voronoi territory")
    return projected, norm(projected - point)
end

function _project_demand_outlets_to_territories(
        target_points_cm::Matrix{Float64}, owners::Vector{Int32},
        terminal_points_cm::Matrix{Float64}, terminal_grid::PointCloudGrid,
        vessel_radius_cm::Float64)
    size(target_points_cm, 1) == length(owners) ||
        error("Demand outlet owner count does not match target count")
    outlet_points_cm = copy(target_points_cm)
    displacements_cm = zeros(Float64, length(owners))
    Threads.@threads for target in eachindex(owners)
        point = _demand_target_point(target_points_cm, target)
        owner = Int(owners[target])
        projected, displacement_cm = try
            _project_demand_point_to_territory(
                point, owner, terminal_points_cm, terminal_grid,
                vessel_radius_cm)
        catch exception
            error("Demand outlet projection failed for target=$(target), " *
                  "owner=$(owner), point=$(point): " * sprint(showerror, exception))
        end
        outlet_points_cm[target, 1] = projected[1]
        outlet_points_cm[target, 2] = projected[2]
        outlet_points_cm[target, 3] = projected[3]
        displacements_cm[target] = displacement_cm
    end
    projected_count = count(>(0.0), displacements_cm)
    max_displacement_cm = maximum(displacements_cm; init=0.0)
    println("[demand-territory] projected=$(projected_count)/$(length(owners)) " *
            "max_displacement_mm=$(round(10.0 * max_displacement_cm; digits=6))")
    flush(stdout)
    return outlet_points_cm, projected_count, max_displacement_cm
end

function _demand_group_position(target_points_cm::Matrix{Float64},
                                target_indices::Vector{Int})
    position = SVector(0.0, 0.0, 0.0)
    for target in target_indices
        position += SVector(target_points_cm[target, 1],
                            target_points_cm[target, 2],
                            target_points_cm[target, 3])
    end
    return position / length(target_indices)
end

function _demand_group_split_candidates(target_points_cm::Matrix{Float64},
                                        target_indices)
    length(target_indices) >= 2 ||
        error("Demand-conditioned split requires at least two targets")
    indices = Int[target for target in target_indices]
    length(indices) == 2 && return [(
        groups=(Int[indices[1]], Int[indices[2]]),
        score=0.0,
        range=norm(_demand_target_point(target_points_cm, indices[1]) -
                   _demand_target_point(target_points_cm, indices[2])),
        axis=0,
        cut=1,
    )]
    ranges = ntuple(axis -> begin
        values = (target_points_cm[target, axis] for target in indices)
        maximum(values) - minimum(target_points_cm[target, axis] for target in indices)
    end, 3)

    function partition_sse(first_group, second_group)
        score = 0.0
        for group in (first_group, second_group)
            centroid = _demand_group_position(target_points_cm, group)
            for target in group
                score += sum(abs2,
                    _demand_target_point(target_points_cm, target) - centroid)
            end
        end
        return score
    end

    middle = length(indices) ÷ 2
    cuts = iseven(length(indices)) ? (middle,) : (middle, middle + 1)
    candidates = NamedTuple[]
    for axis in 1:3
        ordered = sort(copy(indices);
            by=target -> (target_points_cm[target, axis], target))
        for cut in cuts
            first_group = copy(ordered[1:cut])
            second_group = copy(ordered[(cut + 1):end])
            score = partition_sse(first_group, second_group)
            push!(candidates, (
                groups=(first_group, second_group),
                score=score,
                range=ranges[axis],
                axis=axis,
                cut=cut,
            ))
        end
    end
    ranked = NamedTuple[]
    while !isempty(candidates)
        best = 1
        for candidate in 2:length(candidates)
            current = candidates[candidate]
            incumbent = candidates[best]
            score_tolerance = 64.0 * eps(Float64) *
                max(abs(current.score), abs(incumbent.score), 1.0)
            range_tolerance = 64.0 * eps(Float64) *
                max(abs(current.range), abs(incumbent.range), 1.0)
            better_score = current.score < incumbent.score - score_tolerance
            tied_score = abs(current.score - incumbent.score) <= score_tolerance
            better_tie = tied_score &&
                (current.range > incumbent.range + range_tolerance ||
                 (abs(current.range - incumbent.range) <= range_tolerance &&
                  (current.axis < incumbent.axis ||
                   (current.axis == incumbent.axis && current.cut < incumbent.cut))))
            (better_score || better_tie) && (best = candidate)
        end
        push!(ranked, candidates[best])
        deleteat!(candidates, best)
    end
    isempty(ranked) && error("Demand-conditioned split search failed")
    return ranked
end

function _split_demand_group(target_points_cm::Matrix{Float64},
                             target_indices)
    return first(_demand_group_split_candidates(
        target_points_cm, target_indices)).groups
end

function _weighted_demand_junction(
        points::NTuple{3, SVector{3, Float64}},
        weights::NTuple{3, Float64})
    all(isfinite, weights) && all(>(0.0), weights) ||
        error("Demand-junction weights must be finite and positive")
    scale_cm = maximum(norm(points[first] - points[second])
        for first in 1:2 for second in (first + 1):3)
    scale_cm <= DEGENERATE_SEGMENT_LENGTH_CM && return points[1]
    tolerance_cm = max(1.0e-12, 1.0e-8 * scale_cm)

    # A weighted Fermat-Weber minimizer may coincide with an anchor. The
    # subgradient condition detects that case exactly before Weiszfeld updates.
    for anchor in 1:3
        coincident_weight = 0.0
        residual = SVector(0.0, 0.0, 0.0)
        for other in 1:3
            displacement = points[other] - points[anchor]
            distance_cm = norm(displacement)
            if distance_cm <= tolerance_cm
                coincident_weight += weights[other]
            else
                residual += weights[other] * displacement / distance_cm
            end
        end
        norm(residual) <= coincident_weight * (1.0 + 1.0e-12) &&
            return points[anchor]
    end

    total_weight = sum(weights)
    position = sum(weights[index] * points[index] for index in 1:3) / total_weight
    for _ in 1:64
        near_anchor = findfirst(index ->
            norm(position - points[index]) <= tolerance_cm, 1:3)
        next_position = if near_anchor === nothing
            denominator = 0.0
            numerator = SVector(0.0, 0.0, 0.0)
            for index in 1:3
                inverse_distance_weight = weights[index] /
                    norm(position - points[index])
                denominator += inverse_distance_weight
                numerator += inverse_distance_weight * points[index]
            end
            numerator / denominator
        else
            anchor_point = points[near_anchor]
            coincident_weight = 0.0
            residual = SVector(0.0, 0.0, 0.0)
            denominator = 0.0
            numerator = SVector(0.0, 0.0, 0.0)
            for index in 1:3
                displacement = points[index] - anchor_point
                distance_cm = norm(displacement)
                if distance_cm <= tolerance_cm
                    coincident_weight += weights[index]
                else
                    residual += weights[index] * displacement / distance_cm
                    inverse_distance_weight = weights[index] / distance_cm
                    denominator += inverse_distance_weight
                    numerator += inverse_distance_weight * points[index]
                end
            end
            residual_norm = norm(residual)
            residual_norm <= coincident_weight * (1.0 + 1.0e-12) &&
                return anchor_point
            unmodified = numerator / denominator
            beta = min(1.0, coincident_weight / residual_norm)
            beta * anchor_point + (1.0 - beta) * unmodified
        end
        norm(next_position - position) <= tolerance_cm &&
            return next_position
        position = next_position
    end
    return position
end

function _demand_junction_is_resolved(
        upstream::SVector{3, Float64},
        junction::SVector{3, Float64},
        first_position::SVector{3, Float64},
        second_position::SVector{3, Float64},
        parent_diameter_cm::Float64,
        first_diameter_cm::Float64,
        second_diameter_cm::Float64)
    norm(junction - upstream) >= parent_diameter_cm * (1.0 - 1.0e-9) ||
        return false
    norm(first_position - junction) > DEGENERATE_SEGMENT_LENGTH_CM || return false
    norm(second_position - junction) > DEGENERATE_SEGMENT_LENGTH_CM || return false
    parent_segment = Tuple{SVector{3, Float64}, SVector{3, Float64}, Float64}[
        (upstream, junction, 0.5 * parent_diameter_cm),
    ]
    first_segment = Tuple{SVector{3, Float64}, SVector{3, Float64}, Float64}[
        (junction, first_position, 0.5 * first_diameter_cm),
    ]
    return _demand_path_has_clearance(
               junction, SVector{3, Float64}[first_position], parent_segment,
               0.5 * first_diameter_cm) &&
           _demand_path_has_clearance(
               junction, SVector{3, Float64}[second_position], parent_segment,
               0.5 * second_diameter_cm) &&
           _demand_path_has_clearance(
               junction, SVector{3, Float64}[second_position], first_segment,
               0.5 * second_diameter_cm)
end

struct _DemandForbiddenSegment
    start::SVector{3, Float64}
    stop::SVector{3, Float64}
    radius_cm::Float64
    allow_initial_exit::Bool
    allow_shared_junction::Bool
end

_demand_forbidden_segment_parts(segment::_DemandForbiddenSegment) = (
    segment.start, segment.stop, segment.radius_cm,
    segment.allow_initial_exit, segment.allow_shared_junction)

function _demand_forbidden_segment_parts(segment)
    length(segment) == 3 ||
        error("Demand forbidden-segment tuples must contain start, stop, and radius")
    # Ordinary tuples represent segments already created within the same
    # demand subtree, where a shared endpoint is a real topological junction.
    return segment[1], segment[2], segment[3], false, true
end

function _demand_mark_ancestral_initial_exit(
        forbidden_segments,
        node::Int,
        parent::Vector{Int},
        incoming_collision_segment::Vector{Int})
    length(parent) == length(incoming_collision_segment) ||
        error("Demand ancestry arrays have inconsistent lengths")
    1 <= node <= length(parent) ||
        error("Demand route node $(node) is outside its ancestry arrays")
    marked = Any[segment for segment in forbidden_segments]
    current = node
    while parent[current] > 0
        segment_index = incoming_collision_segment[current]
        1 <= segment_index <= length(marked) ||
            error("Demand route ancestry has no collision segment for node $(current)")
        start, stop, radius_cm, _, allow_shared_junction =
            _demand_forbidden_segment_parts(marked[segment_index])
        marked[segment_index] = _DemandForbiddenSegment(
            start, stop, radius_cm, true, allow_shared_junction)
        current = parent[current]
    end
    return marked
end

function _demand_mark_all_initial_exit(forbidden_segments)
    marked = Any[]
    for segment in forbidden_segments
        start, stop, radius_cm, _, allow_shared_junction =
            _demand_forbidden_segment_parts(segment)
        push!(marked, _DemandForbiddenSegment(
            start, stop, radius_cm, true, allow_shared_junction))
    end
    return marked
end

function _demand_point_has_clearance(
        point::SVector{3, Float64}, forbidden_segments,
        candidate_radius_cm::Float64)
    forbidden_segments === nothing && return true
    for segment in forbidden_segments
        segment_start, segment_end, segment_radius_cm, _, _ =
            _demand_forbidden_segment_parts(segment)
        required_clearance_cm = candidate_radius_cm + segment_radius_cm
        _distance_point_segment_cm(point, segment_start, segment_end) >=
            required_clearance_cm * (1.0 - 1.0e-9) || return false
    end
    return true
end

function _demand_point_inside_strict_compact_lumen(
        point::SVector{3, Float64}, forbidden_segments,
        candidate_radius_cm::Float64)
    forbidden_segments === nothing && return false
    for segment in forbidden_segments
        segment_start, segment_end, segment_radius_cm, _,
            allow_shared_junction = _demand_forbidden_segment_parts(segment)
        allow_shared_junction && continue
        required_clearance_cm = candidate_radius_cm + segment_radius_cm
        _distance_point_segment_cm(point, segment_start, segment_end) <
            required_clearance_cm * (1.0 - 1.0e-9) && return true
    end
    return false
end

function _demand_group_junction_for_split(
        upstream::SVector{3, Float64},
        target_points_cm::Matrix{Float64},
        target_indices,
        demand_diameter_cm,
        split_candidate;
        forbidden_segments=nothing,
        territory_clearance=nothing,
        territory_site=nothing,
        endpoint_is_legal=nothing)
    first_group, second_group = split_candidate.groups
    first_position = _demand_group_position(target_points_cm, first_group)
    second_position = _demand_group_position(target_points_cm, second_group)
    parent_diameter_cm = demand_diameter_cm(length(target_indices))
    first_diameter_cm = demand_diameter_cm(length(first_group))
    second_diameter_cm = demand_diameter_cm(length(second_group))
    centroid = _demand_group_position(
        target_points_cm, Int[target for target in target_indices])
    centroid_is_resolved =
        (endpoint_is_legal === nothing || endpoint_is_legal(centroid)) &&
        (territory_clearance === nothing ||
         territory_clearance(centroid, 0.5 * parent_diameter_cm)) &&
        _demand_point_has_clearance(
        centroid, forbidden_segments, 0.5 * parent_diameter_cm) &&
        _demand_junction_is_resolved(
            upstream, centroid, first_position, second_position,
            parent_diameter_cm, first_diameter_cm, second_diameter_cm)
    centroid_is_resolved && return (
        position=centroid,
        used_weighted_junction=false,
        used_minimum_spacing=false,
        split_groups=(copy(first_group), copy(second_group)),
        split_score=split_candidate.score,
        split_axis=split_candidate.axis,
        split_cut=split_candidate.cut,
    )

    junction = _weighted_demand_junction(
        (upstream, first_position, second_position),
        (parent_diameter_cm^2, first_diameter_cm^2, second_diameter_cm^2))
    junction_distance_cm = norm(junction - upstream)
    direction = junction_distance_cm > DEGENERATE_SEGMENT_LENGTH_CM ?
        (junction - upstream) / junction_distance_cm :
        SVector(0.0, 0.0, 0.0)
    if norm(direction) <= DEGENERATE_SEGMENT_LENGTH_CM
        for (position, diameter_cm) in
                ((first_position, first_diameter_cm),
                 (second_position, second_diameter_cm))
            displacement = position - upstream
            distance_cm = norm(displacement)
            distance_cm <= DEGENERATE_SEGMENT_LENGTH_CM && continue
            direction += diameter_cm^2 * displacement / distance_cm
        end
        if norm(direction) <= DEGENERATE_SEGMENT_LENGTH_CM
            centroid_direction = centroid - upstream
            direction = norm(centroid_direction) > DEGENERATE_SEGMENT_LENGTH_CM ?
                centroid_direction : first_position - second_position
        end
        norm(direction) > DEGENERATE_SEGMENT_LENGTH_CM || return nothing
        direction /= norm(direction)
    end
    minimum_spacing_junction = upstream + parent_diameter_cm * direction

    base_direction = centroid - upstream
    norm(base_direction) <= DEGENERATE_SEGMENT_LENGTH_CM &&
        (base_direction = first_position + second_position - 2.0 * upstream)
    norm(base_direction) <= DEGENERATE_SEGMENT_LENGTH_CM &&
        (base_direction = first_position - second_position)
    norm(base_direction) > DEGENERATE_SEGMENT_LENGTH_CM || return nothing
    base_direction /= norm(base_direction)
    search_directions = SVector{3, Float64}[base_direction, -base_direction]
    append!(search_directions, _demand_offset_directions(base_direction))
    if territory_site !== nothing
        inward_displacement = territory_site - upstream
        if norm(inward_displacement) > DEGENERATE_SEGMENT_LENGTH_CM
            inward_direction = inward_displacement / norm(inward_displacement)
            filter!(candidate -> norm(candidate - inward_direction) > 1.0e-9,
                search_directions)
            pushfirst!(search_directions, inward_direction)
        end
    end
    maximum_radius_cm = max(
        norm(first_position - upstream),
        norm(second_position - upstream),
        parent_diameter_cm)
    upstream_search_radii =
        maximum_radius_cm <= parent_diameter_cm * (1.0 + 1.0e-12) ?
        [parent_diameter_cm] :
        collect(range(parent_diameter_cm, maximum_radius_cm; length=24))
    minimum_offset_cm = max(0.125 * parent_diameter_cm, 1.0e-12)
    centroid_offset_radii = maximum_radius_cm <= minimum_offset_cm * (1.0 + 1.0e-12) ?
        [minimum_offset_cm] :
        exp.(range(log(minimum_offset_cm), log(maximum_radius_cm); length=24))
    best_junction = nothing
    best_centroid_displacement = Inf
    best_objective = Inf
    best_used_weighted = false
    best_used_minimum_spacing = false
    weights = (parent_diameter_cm^2,
               first_diameter_cm^2,
               second_diameter_cm^2)

    function consider_junction!(candidate;
                                used_weighted::Bool=false,
                                used_minimum_spacing::Bool=true)
        (endpoint_is_legal === nothing || endpoint_is_legal(candidate)) || return
        (territory_clearance === nothing ||
         territory_clearance(candidate, 0.5 * parent_diameter_cm)) || return
        _demand_point_has_clearance(
            candidate, forbidden_segments, 0.5 * parent_diameter_cm) || return
        _demand_junction_is_resolved(
            upstream, candidate, first_position, second_position,
            parent_diameter_cm, first_diameter_cm, second_diameter_cm) || return
        centroid_displacement = norm(candidate - centroid)
        objective = weights[1] * norm(candidate - upstream) +
                    weights[2] * norm(candidate - first_position) +
                    weights[3] * norm(candidate - second_position)
        displacement_tolerance = 64.0 * eps(Float64) *
            max(abs(centroid_displacement), abs(best_centroid_displacement), 1.0)
        objective_tolerance = 64.0 * eps(Float64) *
            max(abs(objective), abs(best_objective), 1.0)
        better_displacement = centroid_displacement <
            best_centroid_displacement - displacement_tolerance
        tied_displacement = isfinite(best_centroid_displacement) &&
            abs(centroid_displacement - best_centroid_displacement) <=
                displacement_tolerance
        if best_junction === nothing || better_displacement ||
                (tied_displacement && objective < best_objective - objective_tolerance)
            best_junction = candidate
            best_centroid_displacement = centroid_displacement
            best_objective = objective
            best_used_weighted = used_weighted
            best_used_minimum_spacing = used_minimum_spacing
        end
        return
    end

    consider_junction!(junction;
        used_weighted=true, used_minimum_spacing=false)
    consider_junction!(minimum_spacing_junction)
    for radius_cm in centroid_offset_radii, search_direction in search_directions
        consider_junction!(centroid + radius_cm * search_direction)
    end
    for radius_cm in upstream_search_radii, search_direction in search_directions
        consider_junction!(upstream + radius_cm * search_direction)
    end
    best_junction === nothing && return nothing
    return (
        position=best_junction,
        used_weighted_junction=best_used_weighted,
        used_minimum_spacing=best_used_minimum_spacing,
        split_groups=(copy(first_group), copy(second_group)),
        split_score=split_candidate.score,
        split_axis=split_candidate.axis,
        split_cut=split_candidate.cut,
    )
end

function _demand_group_junction_solution(
        upstream::SVector{3, Float64},
        target_points_cm::Matrix{Float64},
        target_indices,
        demand_diameter_cm;
        forbidden_segments=nothing,
        territory_clearance=nothing,
        territory_site=nothing,
        endpoint_is_legal=nothing)
    length(target_indices) >= 2 ||
        return (
            position=_demand_target_point(target_points_cm, first(target_indices)),
            used_weighted_junction=false,
            used_minimum_spacing=false,
            split_groups=nothing,
            split_score=0.0,
            split_axis=0,
            split_cut=0,
        )
    split_candidates = _demand_group_split_candidates(
        target_points_cm, target_indices)
    for split_candidate in split_candidates
        solution = _demand_group_junction_for_split(
            upstream, target_points_cm, target_indices,
            demand_diameter_cm, split_candidate;
            forbidden_segments=forbidden_segments,
            territory_clearance=territory_clearance,
            territory_site=territory_site,
            endpoint_is_legal=endpoint_is_legal)
        solution === nothing || return solution
    end
    split_diagnostics = [(
        score=candidate.score,
        axis=candidate.axis,
        cut=candidate.cut,
        first_position=_demand_group_position(
            target_points_cm, candidate.groups[1]),
        second_position=_demand_group_position(
            target_points_cm, candidate.groups[2]),
    ) for candidate in split_candidates]
    error("Demand-conditioned group has no locally resolved binary junction " *
          "for any balanced minimum-SSE partition: upstream=$(upstream), " *
          "targets=$(target_indices), splits=$(split_diagnostics)")
end

_demand_group_junction_position(args...) =
    _demand_group_junction_solution(args...).position

_demand_target_point(target_points_cm::Matrix{Float64}, target::Int) =
    SVector(target_points_cm[target, 1],
            target_points_cm[target, 2],
            target_points_cm[target, 3])

function _demand_target_candidates(target_points_cm::Matrix{Float64},
                                   target_indices::Vector{Int},
                                   centroid::SVector{3, Float64})
    return sort(copy(target_indices);
        by=target -> (sum(abs2, _demand_target_point(target_points_cm, target) - centroid),
                      target))
end

function _visible_demand_graph_indices(graph::DomainGraph, domain::VoxelShellDomain,
                                       point::SVector{3, Float64})
    point_ids = graph.voxel_index_map
    point_ids === nothing &&
        error("Demand graph routing requires the complete voxel-center route graph")
    size(point_ids) == size(domain.mask) ||
        error("Demand route graph and route domain dimensions differ")
    ci, cj, ck = _point_to_voxel_index(
        domain.origin_cm, domain.spacing_cm, size(domain.mask), point)
    candidates = Tuple{Float64, Int}[]
    for dk in -2:2, dj in -2:2, di in -2:2
        i, j, k = ci + di, cj + dj, ck + dk
        (1 <= i <= size(point_ids, 1) &&
         1 <= j <= size(point_ids, 2) &&
         1 <= k <= size(point_ids, 3)) || continue
        graph_index = Int(point_ids[i, j, k])
        graph_index > 0 || continue
        graph_point = graph.points[graph_index]
        _segment_stays_in_domain(domain, point, graph_point) || continue
        push!(candidates, (norm(graph_point - point), graph_index))
    end
    sort!(candidates; by=value -> (value[1], value[2]))
    unique_indices = Int[]
    for (_, graph_index) in candidates
        graph_index in unique_indices || push!(unique_indices, graph_index)
        length(unique_indices) >= 16 && break
    end
    return unique_indices
end

function _demand_graph_component_at_point(graph::DomainGraph,
                                          domain::VoxelShellDomain,
                                          point::SVector{3, Float64})
    point_ids = graph.voxel_index_map
    point_ids === nothing && return Int32(0)
    i, j, k = _point_to_voxel_index(
        domain.origin_cm, domain.spacing_cm, size(domain.mask), point)
    graph_index = Int(point_ids[i, j, k])
    graph_index > 0 || return Int32(0)
    labels = _ensure_graph_component_labels!(graph)
    return labels[graph_index]
end

function _exact_demand_graph_index(graph::DomainGraph, domain::VoxelShellDomain,
                                   point::SVector{3, Float64})
    point_ids = graph.voxel_index_map
    point_ids === nothing && return 0
    i, j, k = _point_to_voxel_index(
        domain.origin_cm, domain.spacing_cm, size(domain.mask), point)
    graph_index = Int(point_ids[i, j, k])
    graph_index > 0 && graph.points[graph_index] == point ? graph_index : 0
end

_demand_position_forbidden(forbidden_positions, point) =
    forbidden_positions === nothing ? false :
    forbidden_positions isa AbstractDict ? haskey(forbidden_positions, point) :
    point in forbidden_positions

function _separate_segments_from_junction(
        a::SVector{3, Float64}, b::SVector{3, Float64},
        other_a::SVector{3, Float64}, other_b::SVector{3, Float64},
        junction::SVector{3, Float64}, clearance_cm::Float64)
    a_is_junction = norm(a - junction) <= DEGENERATE_SEGMENT_LENGTH_CM
    b_is_junction = norm(b - junction) <= DEGENERATE_SEGMENT_LENGTH_CM
    other_a_is_junction =
        norm(other_a - junction) <= DEGENERATE_SEGMENT_LENGTH_CM
    other_b_is_junction =
        norm(other_b - junction) <= DEGENERATE_SEGMENT_LENGTH_CM
    (a_is_junction || b_is_junction) || return nothing
    (other_a_is_junction || other_b_is_junction) || return nothing
    far = a_is_junction ? b : a
    other_far = other_a_is_junction ? other_b : other_a
    first_vector = far - junction
    second_vector = other_far - junction
    first_length_cm = norm(first_vector)
    second_length_cm = norm(second_vector)
    first_length_cm > DEGENERATE_SEGMENT_LENGTH_CM || return nothing
    second_length_cm > DEGENERATE_SEGMENT_LENGTH_CM || return nothing
    first_direction = first_vector / first_length_cm
    second_direction = second_vector / second_length_cm
    cosine = clamp(dot(first_direction, second_direction), -1.0, 1.0)
    sine_half_angle = sqrt(max(0.0, 0.5 * (1.0 - cosine)))
    sine_half_angle > 64.0 * eps(Float64) || return nothing
    separation_length_cm = clearance_cm / (2.0 * sine_half_angle)
    first_length_cm >= separation_length_cm * (1.0 - 1.0e-9) || return nothing
    second_length_cm >= separation_length_cm * (1.0 - 1.0e-9) || return nothing
    endpoint_clearance_cm = clearance_cm * (1.0 - 1.0e-9)
    _distance_point_segment_cm(far, other_a, other_b) >=
        endpoint_clearance_cm || return nothing
    _distance_point_segment_cm(other_far, a, b) >=
        endpoint_clearance_cm || return nothing
    return (
        junction + separation_length_cm * first_direction,
        far,
        junction + separation_length_cm * second_direction,
        other_far,
    )
end

function _demand_segment_aabbs_may_collide(a0, a1, b0, b1, clearance_cm::Float64)
    for axis in 1:3
        gap = max(min(a0[axis], a1[axis]), min(b0[axis], b1[axis])) -
              min(max(a0[axis], a1[axis]), max(b0[axis], b1[axis]))
        gap > clearance_cm && return false
    end
    return true
end

function _demand_path_has_clearance(origin::SVector{3, Float64},
                                    path::Vector{SVector{3, Float64}},
                                    forbidden_segments,
                                    candidate_radius_cm::Float64;
                                    failure_ref=nothing)
    forbidden_segments === nothing && return true
    segments = collect(forbidden_segments)
    initial_exit_active = any(segments) do segment
        other_a, other_b, other_radius_cm, allow_initial_exit, _ =
            _demand_forbidden_segment_parts(segment)
        clearance_cm = candidate_radius_cm + other_radius_cm
        allow_initial_exit &&
            _distance_point_segment_cm(origin, other_a, other_b) <
                clearance_cm * (1.0 - 1.0e-9)
    end
    previous = origin
    for (path_segment, point) in enumerate(path)
        parameter_tolerance = 1.0e-9
        initial_exit_intervals = Dict{Int,Tuple{Float64,Float64}}()
        initial_exit_allowed_until = -Inf
        if initial_exit_active
            ordered_intervals = Tuple{Float64,Float64,Int}[]
            for (obstacle_segment, segment) in enumerate(segments)
                other_a, other_b, other_radius_cm, allow_initial_exit, _ =
                    _demand_forbidden_segment_parts(segment)
                allow_initial_exit || continue
                clearance_cm = (candidate_radius_cm + other_radius_cm) *
                    (1.0 - 1.0e-9)
                # Initial-exit permission is radius-specific. A smaller child
                # may begin inside its immediate parent capsule while already
                # lying outside an adjacent ancestor capsule. Treating every
                # topologically local ancestor selected at the larger group
                # radius as part of this child's exit union permits the child
                # to tunnel backward into that ancestor after leaving its
                # actual parent lumen.
                _distance_point_segment_cm(origin, other_a, other_b) <
                    clearance_cm || continue
                interval = _growth_segment_capsule_parameter_interval(
                    previous, point, other_a, other_b, clearance_cm)
                interval === nothing && continue
                initial_exit_intervals[obstacle_segment] = interval
                push!(ordered_intervals,
                    (interval[1], interval[2], obstacle_segment))
            end
            sort!(ordered_intervals; by=first)
            initial_exit_allowed_until = 0.0
            for (interval_start, interval_end, _) in ordered_intervals
                interval_start <= initial_exit_allowed_until +
                        parameter_tolerance || break
                initial_exit_allowed_until = max(
                    initial_exit_allowed_until, interval_end)
            end
        end

        for (obstacle_segment, segment) in enumerate(segments)
            other_a, other_b, other_radius_cm, allow_initial_exit,
                allow_shared_junction =
                _demand_forbidden_segment_parts(segment)
            clearance_cm = candidate_radius_cm + other_radius_cm
            if allow_initial_exit && initial_exit_active &&
                    haskey(initial_exit_intervals, obstacle_segment) &&
                    initial_exit_intervals[obstacle_segment][1] <=
                        initial_exit_allowed_until + parameter_tolerance
                continue
            end
            candidate_a, candidate_b = previous, point
            existing_a, existing_b = other_a, other_b
            junction = nothing
            if allow_shared_junction
                for candidate_endpoint in (candidate_a, candidate_b),
                        existing_endpoint in (existing_a, existing_b)
                    if norm(candidate_endpoint - existing_endpoint) <=
                            DEGENERATE_SEGMENT_LENGTH_CM
                        junction = 0.5 *
                            (candidate_endpoint + existing_endpoint)
                        break
                    end
                end
            end
            if junction !== nothing
                separated = _separate_segments_from_junction(
                    candidate_a, candidate_b, existing_a, existing_b,
                    junction, clearance_cm)
                if separated === nothing
                    failure_ref !== nothing && (failure_ref[] = (
                        reason=:unresolved_junction,
                        path_segment=path_segment,
                        obstacle_segment=obstacle_segment,
                        required_clearance_cm=clearance_cm,
                        candidate_segment=(candidate_a, candidate_b),
                        obstacle=(existing_a, existing_b, other_radius_cm),
                    ))
                    return false
                end
                candidate_a, candidate_b, existing_a, existing_b = separated
            end
            _demand_segment_aabbs_may_collide(
                candidate_a, candidate_b, existing_a, existing_b, clearance_cm) || continue
            actual_clearance_cm = _distance_segment_segment_cm(
                candidate_a, candidate_b, existing_a, existing_b)
            if actual_clearance_cm < clearance_cm * (1.0 - 1.0e-9)
                failure_ref !== nothing && (failure_ref[] = (
                    reason=:tube_overlap,
                    path_segment=path_segment,
                    obstacle_segment=obstacle_segment,
                    required_clearance_cm=clearance_cm,
                    actual_clearance_cm=actual_clearance_cm,
                    candidate_segment=(candidate_a, candidate_b),
                    obstacle=(existing_a, existing_b, other_radius_cm),
                ))
                return false
            end
        end
        initial_exit_active = initial_exit_active &&
            initial_exit_allowed_until >= 1.0 - parameter_tolerance
        previous = point
    end
    if initial_exit_active
        failure_ref !== nothing && (failure_ref[] = (
            reason=:initial_exit_incomplete,
            path_segment=length(path),
            obstacle_segment=0,
            required_clearance_cm=NaN,
            candidate_segment=isempty(path) ? nothing : (origin, last(path)),
            obstacle=nothing,
        ))
        return false
    end
    return true
end

function _demand_offset_directions(path_direction::SVector{3, Float64})
    directions = SVector{3, Float64}[]
    u, v = _perp_pair(path_direction)
    for angle_index in 0:23
        theta = 2π * angle_index / 24
        push!(directions, cos(theta) * u + sin(theta) * v)
    end
    for dz in -1:1, dy in -1:1, dx in -1:1
        (dx == 0 && dy == 0 && dz == 0) && continue
        direction = SVector(Float64(dx), Float64(dy), Float64(dz))
        direction /= norm(direction)
        all(norm(direction - existing) > 1.0e-9 for existing in directions) &&
            push!(directions, direction)
    end
    return directions
end

function _demand_blocking_capsule_offset(
        origin::SVector{3, Float64},
        base_path::Vector{SVector{3, Float64}},
        forbidden_segments,
        candidate_radius_cm::Float64)
    forbidden_segments === nothing && return nothing
    clearance_failure = Ref{Any}(nothing)
    _demand_path_has_clearance(
        origin, base_path, forbidden_segments, candidate_radius_cm;
        failure_ref=clearance_failure) && return nothing
    failure = clearance_failure[]
    failure === nothing && return nothing
    failure.reason == :tube_overlap || return nothing
    1 <= failure.path_segment <= length(base_path) || return nothing
    1 <= failure.obstacle_segment <= length(forbidden_segments) || return nothing

    candidate_start = failure.path_segment == 1 ? origin :
        base_path[failure.path_segment - 1]
    candidate_stop = base_path[failure.path_segment]
    obstacle_start, obstacle_stop, _, _, _ =
        _demand_forbidden_segment_parts(
            forbidden_segments[failure.obstacle_segment])
    candidate_point, obstacle_point = _closest_points_segment_segment_cm(
        candidate_start, candidate_stop, obstacle_start, obstacle_stop)
    separation = candidate_point - obstacle_point
    norm(separation) > DEGENERATE_SEGMENT_LENGTH_CM || return nothing
    candidate_delta = candidate_stop - candidate_start
    denominator = dot(candidate_delta, candidate_delta)
    denominator > DEGENERATE_SEGMENT_LENGTH2_CM || return nothing
    path_fraction = clamp(
        dot(candidate_point - candidate_start, candidate_delta) / denominator,
        0.0, 1.0)
    return (
        direction=separation / norm(separation),
        path_segment=failure.path_segment,
        path_fraction=path_fraction,
        obstacle_segment=failure.obstacle_segment,
    )
end

function _local_demand_outlet_direction(
        origin::SVector{3, Float64},
        target_points_cm::Matrix{Float64},
        remaining_target_indices)
    demand_directions = SVector{3, Float64}[]
    for target in remaining_target_indices
        displacement = _demand_target_point(target_points_cm, target) - origin
        distance_cm = norm(displacement)
        distance_cm <= DEGENERATE_SEGMENT_LENGTH_CM && continue
        push!(demand_directions, displacement / distance_cm)
    end
    isempty(demand_directions) && return SVector(1.0, 0.0, 0.0)
    resultant = sum(demand_directions)
    norm(resultant) <= DEGENERATE_SEGMENT_LENGTH_CM &&
        (resultant = demand_directions[1])
    resultant /= norm(resultant)
    candidates = SVector{3, Float64}[-resultant, resultant]
    append!(candidates, _demand_offset_directions(resultant))
    best_direction = first(candidates)
    best_separation = -Inf
    for candidate in candidates
        separation = minimum(1.0 - dot(candidate, demand_direction)
            for demand_direction in demand_directions)
        if separation > best_separation + 64.0 * eps(Float64)
            best_direction = candidate
            best_separation = separation
        end
    end
    return best_direction
end

function _demand_route_workspace!(workspace_ref, graph::DomainGraph)
    workspace_ref[] === nothing &&
        (workspace_ref[] = RouteWorkspace(length(graph.points)))
    return workspace_ref[]::RouteWorkspace
end

function _demand_graph_edge_has_clearance(
        edge_start::SVector{3, Float64}, edge_stop::SVector{3, Float64},
        forbidden_segments, candidate_radius_cm::Float64)
    forbidden_segments === nothing && return true
    for segment in forbidden_segments
        obstacle_start, obstacle_stop, obstacle_radius_cm, _, _ =
            _demand_forbidden_segment_parts(segment)
        required_clearance_cm = candidate_radius_cm + obstacle_radius_cm
        _demand_segment_aabbs_may_collide(
            edge_start, edge_stop, obstacle_start, obstacle_stop,
            required_clearance_cm) || continue
        _distance_segment_segment_cm(
            edge_start, edge_stop, obstacle_start, obstacle_stop) >=
            required_clearance_cm * (1.0 - 1.0e-9) || return false
    end
    return true
end

function _demand_graph_polyline(origin::SVector{3, Float64},
                                target::SVector{3, Float64},
                                domain::VoxelShellDomain,
                                graph::DomainGraph,
                                workspace_ref;
                                forbidden_graph_nodes::Union{Nothing, AbstractSet{Int}}=nothing,
                                forbidden_segments=nothing,
                                territory_clearance=nothing,
                                candidate_radius_cm::Float64=0.0)
    sources = _visible_demand_graph_indices(graph, domain, origin)
    goals = _visible_demand_graph_indices(graph, domain, target)
    isempty(sources) && return nothing
    isempty(goals) && return nothing
    workspace = _demand_route_workspace!(workspace_ref, graph)
    labels = _ensure_graph_component_labels!(graph)
    edge_is_forbidden =
        forbidden_segments === nothing && territory_clearance === nothing ?
        nothing : (u, v) ->
            (territory_clearance !== nothing &&
             !territory_clearance(graph.points[v], candidate_radius_cm)) ||
            !_demand_graph_edge_has_clearance(
                graph.points[u], graph.points[v], forbidden_segments,
                candidate_radius_cm)
    valid_goals = Int[]
    goal_connector_costs_cm = Float64[]
    for goal in goals
        goal_point = graph.points[goal]
        forbidden_graph_nodes !== nothing && goal in forbidden_graph_nodes && continue
        if territory_clearance !== nothing
            territory_clearance(goal_point, candidate_radius_cm) || continue
            territory_clearance(target, candidate_radius_cm) || return nothing
        end
        _demand_path_has_clearance(
            goal_point, SVector{3, Float64}[target], forbidden_segments,
            candidate_radius_cm) || continue
        push!(valid_goals, goal)
        push!(goal_connector_costs_cm, norm(target - goal_point))
    end
    isempty(valid_goals) && return nothing
    goal_components = BitSet(Int(labels[goal]) for goal in valid_goals)

    valid_sources = Int[]
    source_connector_costs_cm = Float64[]
    for source in sources
        source_point = graph.points[source]
        if forbidden_graph_nodes !== nothing
            source in forbidden_graph_nodes &&
                norm(source_point - origin) > DEGENERATE_SEGMENT_LENGTH_CM &&
                continue
        end
        Int(labels[source]) in goal_components || continue
        if territory_clearance !== nothing
            territory_clearance(source_point, candidate_radius_cm) || continue
        end
        # Reach a graph node only after fully leaving any explicitly permitted
        # local parent lumen. Every graph edge thereafter is a new vessel
        # capsule and must clear all reserved capsules exactly. The territory
        # predicate is also enforced during expansion so A* searches the legal
        # eroded Voronoi cell instead of rejecting an out-of-territory path only
        # after a whole-domain search.
        _demand_path_has_clearance(
            origin, SVector{3, Float64}[source_point], forbidden_segments,
            candidate_radius_cm) || continue
        push!(valid_sources, source)
        push!(source_connector_costs_cm, norm(source_point - origin))
    end
    isempty(valid_sources) && return nothing

    graph_path = _shortest_path_astar_candidates!(
        workspace, graph, valid_sources, source_connector_costs_cm,
        valid_goals, goal_connector_costs_cm, target;
        turn_penalty=0.0,
        forbidden_nodes=forbidden_graph_nodes,
        edge_is_forbidden=edge_is_forbidden)
    isempty(graph_path) && return nothing
    polyline = SVector{3, Float64}[origin]
    append!(polyline, (graph.points[index] for index in graph_path))
    push!(polyline, target)
    polyline = _dedupe_path(polyline)
    all(_segment_stays_in_domain(domain, polyline[index - 1], polyline[index])
        for index in 2:length(polyline)) || return nothing
    (territory_clearance === nothing ||
     all(territory_clearance(point, candidate_radius_cm)
         for point in polyline)) || return nothing
    _demand_path_has_clearance(
        origin, polyline[2:end], forbidden_segments,
        candidate_radius_cm) || return nothing
    return polyline[2:end]
end

function _offset_demand_collision_path(
        origin::SVector{3, Float64},
        base_path::Vector{SVector{3, Float64}},
        domain::VoxelShellDomain,
        forbidden_positions,
        clearance_cm::Float64;
        forbidden_segments=nothing,
        candidate_radius_cm::Float64=0.5 * clearance_cm,
        preferred_offset_direction=nothing,
        territory_offset_direction=nothing,
        territory_clearance=nothing,
        diagnostics_ref=nothing)
    isempty(base_path) && return nothing
    clearance_cm > 0.0 || return nothing
    existing = forbidden_positions === nothing ? SVector{3, Float64}[] :
        SVector{3, Float64}[point for point in
            (forbidden_positions isa AbstractDict ? keys(forbidden_positions) :
             forbidden_positions)]
    target = last(base_path)
    shift_target = _demand_position_forbidden(forbidden_positions, target) ||
        !_demand_point_has_clearance(
            target, forbidden_segments, candidate_radius_cm) ||
        (territory_clearance !== nothing &&
         !territory_clearance(target, candidate_radius_cm))
    chord = target - origin
    direction = norm(chord) > DEGENERATE_SEGMENT_LENGTH_CM ?
        chord / norm(chord) : SVector(1.0, 0.0, 0.0)
    max_offset_cm = (0.5 - 1.0e-6) * minimum(domain.spacing_cm)
    first_offset_cm = min(max(candidate_radius_cm, 1.0e-12), max_offset_cm)
    radial_samples = min(16,
        max(1, ceil(Int, max_offset_cm / first_offset_cm)))
    radii = radial_samples == 1 ? [first_offset_cm] :
        exp.(range(log(first_offset_cm), log(max_offset_cm);
            length=radial_samples))
    offset_directions = _demand_offset_directions(direction)
    if preferred_offset_direction !== nothing &&
            norm(preferred_offset_direction) > DEGENERATE_SEGMENT_LENGTH_CM
        preferred = preferred_offset_direction / norm(preferred_offset_direction)
        filter!(candidate -> norm(candidate - preferred) > 1.0e-9,
            offset_directions)
        pushfirst!(offset_directions, preferred)
    end
    if territory_offset_direction !== nothing &&
            norm(territory_offset_direction) > DEGENERATE_SEGMENT_LENGTH_CM
        inward = territory_offset_direction / norm(territory_offset_direction)
        filter!(candidate -> norm(candidate - inward) > 1.0e-9,
            offset_directions)
        pushfirst!(offset_directions, inward)
    end
    # Preserve every existing accepted route by trying this direction last.
    # When the discrete angular stencil misses a narrow legal passage, the
    # exact closest-point normal is the local steepest-clearance direction away
    # from the first capsule that blocks the unshifted path.
    blocking_offset = _demand_blocking_capsule_offset(
        origin, base_path, forbidden_segments, candidate_radius_cm)
    blocking_direction_index = 0
    if blocking_offset !== nothing
        # The closest-point waypoint is distinct even when its direction
        # happens to equal one member of the angular stencil.
        push!(offset_directions, blocking_offset.direction)
        blocking_direction_index = length(offset_directions)
    end
    rejected_degenerate = 0
    rejected_domain = 0
    rejected_territory = 0
    rejected_segment_clearance = 0
    rejected_point_clearance = 0
    rejected_point_segment_clearance = 0
    segment_rejection_counts = diagnostics_ref === nothing ? nothing :
        Dict{Tuple{Symbol, Int}, Int}()

    for radius_cm in radii,
            (direction_index, offset_direction) in enumerate(offset_directions)
        offset = radius_cm * offset_direction
        candidate = if length(base_path) == 1 && !shift_target
            waypoint_fraction = direction_index == blocking_direction_index ?
                blocking_offset.path_fraction : 0.5
            waypoint = origin + waypoint_fraction * (target - origin) + offset
            SVector{3, Float64}[waypoint, target]
        else
            shifted = copy(base_path)
            for index in eachindex(shifted)
                if index < length(shifted) || shift_target
                    shifted[index] += offset
                end
            end
            shifted
        end
        full_path = SVector{3, Float64}[origin]
        append!(full_path, candidate)
        if !all(norm(full_path[index] - full_path[index - 1]) >
                DEGENERATE_SEGMENT_LENGTH_CM for index in 2:length(full_path))
            rejected_degenerate += 1
            continue
        end
        if !all(_segment_stays_in_domain(
                domain, full_path[index - 1], full_path[index])
                for index in 2:length(full_path))
            rejected_domain += 1
            continue
        end
        if territory_clearance !== nothing &&
                !all(territory_clearance(point, candidate_radius_cm)
                     for point in full_path)
            rejected_territory += 1
            continue
        end
        path_has_clearance = if diagnostics_ref === nothing
            _demand_path_has_clearance(
                origin, candidate, forbidden_segments, candidate_radius_cm)
        else
            clearance_failure = Ref{Any}(nothing)
            accepted = _demand_path_has_clearance(
                origin, candidate, forbidden_segments, candidate_radius_cm;
                failure_ref=clearance_failure)
            if !accepted && clearance_failure[] !== nothing
                failure = clearance_failure[]
                key = (failure.reason, failure.obstacle_segment)
                segment_rejection_counts[key] =
                    get(segment_rejection_counts, key, 0) + 1
            end
            accepted
        end
        if !path_has_clearance
            rejected_segment_clearance += 1
            continue
        end
        if !all(norm(point - existing_point) >= clearance_cm * (1.0 - 1.0e-9)
                for point in candidate, existing_point in existing
                if norm(existing_point - origin) >
                    clearance_cm * (1.0 + 1.0e-9))
            rejected_point_clearance += 1
            continue
        end
        if !all(_distance_point_segment_cm(existing_point,
                    full_path[index - 1], full_path[index]) >=
                    clearance_cm * (1.0 - 1.0e-9)
                for index in 2:length(full_path), existing_point in existing
                if norm(existing_point - origin) >
                    clearance_cm * (1.0 + 1.0e-9))
            rejected_point_segment_clearance += 1
            continue
        end
        return candidate, norm(offset), shift_target ? norm(offset) : 0.0
    end
    if diagnostics_ref !== nothing
        rejection_hotspots = sort(collect(segment_rejection_counts);
            by=entry -> (-last(entry), first(entry)[2], string(first(entry)[1])))
        diagnostics_ref[] = (
            candidates=length(radii) * length(offset_directions),
            radial_samples=radial_samples,
            direction_samples=length(offset_directions),
            max_offset_mm=10.0 * max_offset_cm,
            existing_positions=length(existing),
            forbidden_segments=forbidden_segments === nothing ? 0 :
                length(forbidden_segments),
            rejected_degenerate=rejected_degenerate,
            rejected_domain=rejected_domain,
            rejected_territory=rejected_territory,
            rejected_segment_clearance=rejected_segment_clearance,
            segment_rejection_hotspots=first(
                rejection_hotspots, min(8, length(rejection_hotspots))),
            rejected_point_clearance=rejected_point_clearance,
            rejected_point_segment_clearance=rejected_point_segment_clearance,
        )
    end
    return nothing
end

function _demand_strict_forbidden_segments(forbidden_segments)
    forbidden_segments === nothing && return Any[]
    return map(forbidden_segments) do segment
        start, stop, radius_cm, _, _ =
            _demand_forbidden_segment_parts(segment)
        _DemandForbiddenSegment(start, stop, radius_cm, false, false)
    end
end

function _compact_lumen_local_grid_path(
        domain::VoxelShellDomain,
        origin::SVector{3, Float64},
        target::SVector{3, Float64},
        forbidden_positions,
        forbidden_segments,
        candidate_radius_cm::Float64,
        maximum_endpoint_offset_cm::Float64;
        preserve_endpoint::Bool=false,
        territory_clearance=nothing,
        diagnostics_ref=nothing)
    if !isfinite(candidate_radius_cm) || candidate_radius_cm < 0.0
        diagnostics_ref !== nothing &&
            (diagnostics_ref[] = (status=:invalid_candidate_radius,))
        return nothing
    end
    if !isfinite(maximum_endpoint_offset_cm) || maximum_endpoint_offset_cm <= 0.0
        diagnostics_ref !== nothing &&
            (diagnostics_ref[] = (status=:invalid_endpoint_bound,))
        return nothing
    end
    if forbidden_segments === nothing
        diagnostics_ref !== nothing &&
            (diagnostics_ref[] = (status=:no_forbidden_segments,))
        return nothing
    end

    relevant_radii_cm = Float64[]
    for segment in forbidden_segments
        start, stop, radius_cm, _, allow_shared_junction =
            _demand_forbidden_segment_parts(segment)
        if preserve_endpoint
            required_clearance_cm = candidate_radius_cm + radius_cm
            _distance_segment_segment_cm(origin, target, start, stop) <
                    required_clearance_cm * (1.0 - 1.0e-9) &&
                push!(relevant_radii_cm, radius_cm)
        else
            allow_shared_junction && continue
            _distance_point_segment_cm(target, start, stop) <
                    (candidate_radius_cm + radius_cm) * (1.0 - 1.0e-9) &&
                push!(relevant_radii_cm, radius_cm)
        end
    end
    if isempty(relevant_radii_cm)
        diagnostics_ref !== nothing &&
            (diagnostics_ref[] = (status=preserve_endpoint ?
                :direct_path_not_blocked : :target_not_in_strict_compact_lumen,))
        return nothing
    end
    if preserve_endpoint && (
            !point_in_domain(domain, target) ||
            _demand_position_forbidden(forbidden_positions, target) ||
            !_demand_point_has_clearance(
                target, forbidden_segments, candidate_radius_cm) ||
            (territory_clearance !== nothing &&
             !territory_clearance(target, candidate_radius_cm)))
        diagnostics_ref !== nothing &&
            (diagnostics_ref[] = (status=:illegal_fixed_endpoint,))
        return nothing
    end

    grid_step_cm = max(candidate_radius_cm,
        min(minimum(domain.spacing_cm) / 20.0,
            maximum_endpoint_offset_cm / 10.0))
    padding_cm = maximum_endpoint_offset_cm +
        maximum(relevant_radii_cm) + candidate_radius_cm
    lo = min.(origin, target) .- padding_cm
    hi = max.(origin, target) .+ padding_cm
    dims = ntuple(axis ->
        floor(Int, (hi[axis] - lo[axis]) / grid_step_cm) + 1, 3)
    node_count = prod(dims)
    if node_count > 1_000_000
        diagnostics_ref !== nothing && (diagnostics_ref[] = (
            status=:node_limit,
            dims=dims,
            nodes=node_count,
            grid_step_mm=10.0 * grid_step_cm,
        ))
        return nothing
    end

    cartesian = CartesianIndices(dims)
    linear = LinearIndices(dims)
    point(index) = SVector{3, Float64}(
        ntuple(axis -> lo[axis] + (index[axis] - 1) * grid_step_cm, 3))
    strict_segments = _demand_strict_forbidden_segments(forbidden_segments)
    free_state = fill(Int8(-1), node_count)
    parent = fill(0, node_count)
    queue = Int[]

    function point_is_free(linear_index::Int)
        free_state[linear_index] == -1 ||
            return free_state[linear_index] == 1
        candidate = point(cartesian[linear_index])
        free = point_in_domain(domain, candidate) &&
            !_demand_position_forbidden(forbidden_positions, candidate) &&
            _demand_point_has_clearance(
                candidate, strict_segments, candidate_radius_cm) &&
            (territory_clearance === nothing ||
             territory_clearance(candidate, candidate_radius_cm))
        free_state[linear_index] = free ? 1 : 0
        return free
    end

    seed_radius_cm = max(maximum_endpoint_offset_cm, 4.0 * grid_step_cm)
    for index in cartesian
        candidate = point(index)
        norm(candidate - origin) <= seed_radius_cm || continue
        linear_index = linear[index]
        point_is_free(linear_index) || continue
        _segment_stays_in_domain(domain, origin, candidate) || continue
        _demand_path_has_clearance(
            origin, SVector{3, Float64}[candidate], forbidden_segments,
            candidate_radius_cm) || continue
        parent[linear_index] = -1
        push!(queue, linear_index)
    end
    if isempty(queue)
        diagnostics_ref !== nothing && (diagnostics_ref[] = (
            status=:no_initial_exit_seed,
            dims=dims,
            nodes=node_count,
            grid_step_mm=10.0 * grid_step_cm,
        ))
        return nothing
    end

    neighbor_offsets = CartesianIndex{3}[]
    for dx in -1:1, dy in -1:1, dz in -1:1
        dx == 0 && dy == 0 && dz == 0 && continue
        push!(neighbor_offsets, CartesianIndex(dx, dy, dz))
    end
    head = 1
    best_goal = 0
    best_goal_offset_cm = Inf
    offset_tolerance_cm = 64.0 * eps(Float64) *
        max(maximum_endpoint_offset_cm, 1.0)
    while head <= length(queue)
        current_linear = queue[head]
        head += 1
        current_index = cartesian[current_linear]
        current_point = point(current_index)
        endpoint_offset_cm = norm(current_point - target)
        endpoint_connector_is_clear = !preserve_endpoint ||
            (endpoint_offset_cm <= DEGENERATE_SEGMENT_LENGTH_CM ||
             (_segment_stays_in_domain(domain, current_point, target) &&
              _demand_path_has_clearance(
                  current_point, SVector{3, Float64}[target],
                  strict_segments, candidate_radius_cm)))
        if endpoint_offset_cm <= maximum_endpoint_offset_cm + offset_tolerance_cm &&
                endpoint_connector_is_clear &&
                (endpoint_offset_cm < best_goal_offset_cm - offset_tolerance_cm ||
                 (abs(endpoint_offset_cm - best_goal_offset_cm) <=
                      offset_tolerance_cm &&
                  (best_goal == 0 || current_linear < best_goal)))
            best_goal = current_linear
            best_goal_offset_cm = endpoint_offset_cm
        end
        for offset in neighbor_offsets
            neighbor_index = current_index + offset
            checkbounds(Bool, cartesian, neighbor_index) || continue
            neighbor_linear = linear[neighbor_index]
            parent[neighbor_linear] == 0 || continue
            point_is_free(neighbor_linear) || continue
            neighbor_point = point(neighbor_index)
            _segment_stays_in_domain(
                domain, current_point, neighbor_point) || continue
            _demand_path_has_clearance(
                current_point, SVector{3, Float64}[neighbor_point],
                strict_segments, candidate_radius_cm) || continue
            parent[neighbor_linear] = current_linear
            push!(queue, neighbor_linear)
        end
    end
    if best_goal == 0
        diagnostics_ref !== nothing && (diagnostics_ref[] = (
            status=:no_reachable_endpoint,
            dims=dims,
            nodes=node_count,
            visited=length(queue),
            grid_step_mm=10.0 * grid_step_cm,
        ))
        return nothing
    end

    path = SVector{3, Float64}[]
    current = best_goal
    while current > 0
        push!(path, point(cartesian[current]))
        current = parent[current]
    end
    reverse!(path)
    if preserve_endpoint
        if norm(last(path) - target) <= DEGENERATE_SEGMENT_LENGTH_CM
            path[end] = target
        else
            push!(path, target)
        end
    end
    _demand_path_has_clearance(
        origin, path, forbidden_segments, candidate_radius_cm) ||
        error("Compact-lumen local grid route failed its complete capsule check")
    all(_segment_stays_in_domain(
            domain, index == 1 ? origin : path[index - 1], path[index])
        for index in eachindex(path)) ||
        error("Compact-lumen local grid route failed its complete domain check")
    if territory_clearance !== nothing
        territory_clearance(origin, candidate_radius_cm) &&
            all(territory_clearance(point, candidate_radius_cm) for point in path) ||
            error("Compact-lumen local grid route failed its complete territory check")
    end
    endpoint_offset_cm = preserve_endpoint ? 0.0 : best_goal_offset_cm
    diagnostics_ref !== nothing && (diagnostics_ref[] = (
        status=:accepted,
        preserve_endpoint=preserve_endpoint,
        dims=dims,
        nodes=node_count,
        visited=length(queue),
        grid_step_mm=10.0 * grid_step_cm,
        path_points=length(path),
        endpoint_offset_mm=10.0 * endpoint_offset_cm,
        endpoint_connector_mm=10.0 * best_goal_offset_cm,
    ))
    return path, endpoint_offset_cm
end

function _legal_demand_group_path(domain, origin::SVector{3, Float64},
                                  target_points_cm::Matrix{Float64},
                                  target_indices::Vector{Int},
                                  centroid::SVector{3, Float64};
                                  routing_graph::Union{Nothing, DomainGraph}=nothing,
                                  routing_workspace_ref=nothing,
                                  forbidden_positions=nothing,
                                  forbidden_graph_nodes::Union{Nothing, AbstractSet{Int}}=nothing,
                                  forbidden_segments=nothing,
                                  collision_clearance_cm::Float64=0.0,
                                  coincident_outlet_direction=nothing,
                                  territory_clearance=nothing,
                                  territory_site=nothing,
                                  preserve_endpoint::Bool=false,
                                  compact_lumen_territory_exception_ref=nothing,
                                  compact_lumen_subvoxel_route_ref=nothing,
                                  maximum_demand_endpoint_offset_cm::Float64=Inf)
    candidate_radius_cm = 0.5 * collision_clearance_cm
    if domain !== nothing &&
            norm(centroid - origin) <= DEGENERATE_SEGMENT_LENGTH_CM &&
            collision_clearance_cm > 0.0
        offset_result = _offset_demand_collision_path(
            origin, SVector{3, Float64}[centroid], domain,
            forbidden_positions, collision_clearance_cm;
            forbidden_segments=forbidden_segments,
            candidate_radius_cm=candidate_radius_cm,
            preferred_offset_direction=coincident_outlet_direction,
            territory_offset_direction=territory_site === nothing ? nothing :
                territory_site - centroid,
            territory_clearance=territory_clearance)
        if offset_result !== nothing
            path, offset_cm, endpoint_offset_cm = offset_result
            demand_endpoint_offset_cm = length(target_indices) == 1 ?
                endpoint_offset_cm : 0.0
            return path, true, false, offset_cm, demand_endpoint_offset_cm
        end
    end
    centroid_component_compatible = true
    if routing_graph !== nothing && domain !== nothing
        target_component = _demand_graph_component_at_point(
            routing_graph, domain,
            _demand_target_point(target_points_cm, first(target_indices)))
        centroid_component = _demand_graph_component_at_point(
            routing_graph, domain, centroid)
        centroid_component_compatible = target_component > 0 &&
            centroid_component == target_component
    end
    if !_demand_position_forbidden(forbidden_positions, centroid) &&
            norm(centroid - origin) > DEGENERATE_SEGMENT_LENGTH_CM &&
            centroid_component_compatible &&
            (territory_clearance === nothing ||
             territory_clearance(centroid, candidate_radius_cm)) &&
            (domain === nothing || _segment_stays_in_domain(domain, origin, centroid)) &&
            _demand_path_has_clearance(origin, SVector{3, Float64}[centroid],
                forbidden_segments, candidate_radius_cm)
        return SVector{3, Float64}[centroid], false, false, 0.0, 0.0
    end
    if preserve_endpoint
        endpoint_is_legal =
            !_demand_position_forbidden(forbidden_positions, centroid) &&
            norm(centroid - origin) > DEGENERATE_SEGMENT_LENGTH_CM &&
            centroid_component_compatible &&
            (territory_clearance === nothing ||
             territory_clearance(centroid, candidate_radius_cm)) &&
            _demand_point_has_clearance(
                centroid, forbidden_segments, candidate_radius_cm)
        endpoint_is_legal ||
            error("Solved demand junction is not a legal route endpoint: " *
                  "origin=$(origin), junction=$(centroid), " *
                  "group_size=$(length(target_indices))")
        domain === nothing &&
            error("Demand-conditioned subdivision cannot route to its solved junction")

        direct_offset_diagnostics = Ref{Any}(nothing)
        if collision_clearance_cm > 0.0
            offset_result = _offset_demand_collision_path(
                origin, SVector{3, Float64}[centroid], domain,
                forbidden_positions, collision_clearance_cm;
                forbidden_segments=forbidden_segments,
                candidate_radius_cm=candidate_radius_cm,
                territory_offset_direction=territory_site === nothing ? nothing :
                    territory_site - centroid,
                territory_clearance=territory_clearance,
                diagnostics_ref=direct_offset_diagnostics)
            if offset_result !== nothing
                path, offset_cm, endpoint_offset_cm = offset_result
                endpoint_offset_cm <= DEGENERATE_SEGMENT_LENGTH_CM &&
                    norm(last(path) - centroid) <= DEGENERATE_SEGMENT_LENGTH_CM ||
                    error("Internal demand-junction routing displaced its solved endpoint")
                return path, true, false, offset_cm, 0.0
            end
        end

        routing_graph === nothing &&
            error("Demand-conditioned subdivision needs the route graph to reach its solved junction")
        workspace_ref = routing_workspace_ref === nothing ? Ref{Any}(nothing) :
            routing_workspace_ref
        path = _demand_graph_polyline(
            origin, centroid, domain, routing_graph, workspace_ref;
            forbidden_graph_nodes=forbidden_graph_nodes,
            forbidden_segments=forbidden_segments,
            territory_clearance=territory_clearance,
            candidate_radius_cm=candidate_radius_cm)
        if path !== nothing && _demand_path_has_clearance(
                origin, path, forbidden_segments, candidate_radius_cm)
            return path, true, true, 0.0, 0.0
        end

        base_path = _demand_graph_polyline(
            origin, centroid, domain, routing_graph, workspace_ref)
        graph_offset_diagnostics = Ref{Any}(nothing)
        if base_path !== nothing && collision_clearance_cm > 0.0
            offset_result = _offset_demand_collision_path(
                origin, base_path, domain, forbidden_positions,
                collision_clearance_cm;
                forbidden_segments=forbidden_segments,
                candidate_radius_cm=candidate_radius_cm,
                territory_offset_direction=territory_site === nothing ? nothing :
                    territory_site - centroid,
                territory_clearance=territory_clearance,
                diagnostics_ref=graph_offset_diagnostics)
            if offset_result !== nothing
                offset_path, offset_cm, endpoint_offset_cm = offset_result
                endpoint_offset_cm <= DEGENERATE_SEGMENT_LENGTH_CM &&
                    norm(last(offset_path) - centroid) <=
                        DEGENERATE_SEGMENT_LENGTH_CM ||
                    error("Internal demand-junction graph routing displaced its solved endpoint")
                return offset_path, true, true, offset_cm, 0.0
            end
        end
        # A legal solved junction can sit across a subvoxel capsule barrier.
        # Search only for intermediate waypoints; never move the junction.
        local_grid_diagnostics = Ref{Any}(nothing)
        if domain isa VoxelShellDomain &&
                isfinite(maximum_demand_endpoint_offset_cm) &&
                maximum_demand_endpoint_offset_cm > 0.0
            local_result = _compact_lumen_local_grid_path(
                domain, origin, centroid, forbidden_positions,
                forbidden_segments, candidate_radius_cm,
                maximum_demand_endpoint_offset_cm;
                preserve_endpoint=true,
                territory_clearance=territory_clearance,
                diagnostics_ref=local_grid_diagnostics)
            if local_result !== nothing
                local_path, endpoint_offset_cm = local_result
                endpoint_offset_cm == 0.0 || error(
                    "Internal demand-junction local routing displaced its solved endpoint")
                norm(last(local_path) - centroid) <=
                        DEGENERATE_SEGMENT_LENGTH_CM || error(
                    "Internal demand-junction local routing missed its solved endpoint")
                route_offset_cm = maximum(
                    _distance_point_segment_cm(point, origin, centroid)
                    for point in local_path)
                compact_lumen_subvoxel_route_ref !== nothing &&
                    (compact_lumen_subvoxel_route_ref[] += 1)
                return local_path, true, true, route_offset_cm, 0.0
            end
        end
        direct_clearance_failure = Ref{Any}(nothing)
        direct_has_clearance = _demand_path_has_clearance(
            origin, SVector{3, Float64}[centroid], forbidden_segments,
            candidate_radius_cm; failure_ref=direct_clearance_failure)
        base_clearance_failure = Ref{Any}(nothing)
        base_has_clearance = base_path !== nothing &&
            _demand_path_has_clearance(
                origin, base_path, forbidden_segments, candidate_radius_cm;
                failure_ref=base_clearance_failure)
        diagnostic_segments = Any[]
        if forbidden_segments !== nothing
            for (index, segment) in enumerate(forbidden_segments)
                start, stop, radius_cm, allow_initial_exit,
                    allow_shared_junction =
                    _demand_forbidden_segment_parts(segment)
                push!(diagnostic_segments, (
                    index=index,
                    start=start,
                    stop=stop,
                    radius_um=1.0e4 * radius_cm,
                    allow_initial_exit=allow_initial_exit,
                    allow_shared_junction=allow_shared_junction,
                ))
                length(diagnostic_segments) >= 12 && break
            end
        end
        error("Demand-conditioned subdivision found no in-domain collision-free " *
              "route to its solved internal junction: origin=$(origin), " *
              "junction=$(centroid), group_size=$(length(target_indices)), " *
              "candidate_radius_um=$(1.0e4 * candidate_radius_cm), " *
              "direct_in_domain=$(_segment_stays_in_domain(domain, origin, centroid)), " *
              "direct_has_clearance=$(direct_has_clearance), " *
              "direct_failure=$(direct_clearance_failure[]), " *
              "direct_offset=$(direct_offset_diagnostics[]), " *
              "constrained_graph_path_found=$(path !== nothing), " *
              "base_graph_points=$(base_path === nothing ? 0 : length(base_path)), " *
              "base_has_clearance=$(base_has_clearance), " *
              "base_failure=$(base_clearance_failure[]), " *
              "graph_offset=$(graph_offset_diagnostics[]), " *
              "local_grid=$(local_grid_diagnostics[]), " *
              "forbidden_graph_nodes=$(forbidden_graph_nodes === nothing ? 0 : length(forbidden_graph_nodes)), " *
              "forbidden_segment_count=$(forbidden_segments === nothing ? 0 : length(forbidden_segments)), " *
              "diagnostic_segments=$(diagnostic_segments)")
    end
    candidates = _demand_target_candidates(target_points_cm, target_indices, centroid)
    for target in candidates
        point = _demand_target_point(target_points_cm, target)
        _demand_position_forbidden(forbidden_positions, point) && continue
        norm(point - origin) > DEGENERATE_SEGMENT_LENGTH_CM || continue
        (territory_clearance === nothing ||
         territory_clearance(point, candidate_radius_cm)) || continue
        (domain === nothing || _segment_stays_in_domain(domain, origin, point)) &&
            _demand_path_has_clearance(origin, SVector{3, Float64}[point],
                forbidden_segments, candidate_radius_cm) &&
            return SVector{3, Float64}[point], true, false, 0.0, 0.0
    end
    if domain !== nothing && collision_clearance_cm > 0.0
        for target in candidates
            point = _demand_target_point(target_points_cm, target)
            norm(point - origin) > DEGENERATE_SEGMENT_LENGTH_CM || continue
            _segment_stays_in_domain(domain, origin, point) || continue
            # A territory-valid endpoint may still need an in-territory dogleg
            # when its direct chord intersects a reserved sibling. The offset
            # solver keeps a clear endpoint fixed and only displaces it when the
            # endpoint itself is geometrically infeasible.
            offset_result = _offset_demand_collision_path(
                origin, SVector{3, Float64}[point], domain,
                forbidden_positions, collision_clearance_cm;
                forbidden_segments=forbidden_segments,
                candidate_radius_cm=candidate_radius_cm,
                territory_offset_direction=territory_site === nothing ? nothing :
                    territory_site - point,
                territory_clearance=territory_clearance)
            offset_result === nothing && continue
            path, offset_cm, terminal_offset_cm = offset_result
            demand_endpoint_offset_cm = length(target_indices) == 1 ?
                terminal_offset_cm : 0.0
            return path, true, false, offset_cm, demand_endpoint_offset_cm
        end
    end
    domain === nothing &&
        error("Demand-conditioned subdivision cannot connect a nondegenerate target group")
    routing_graph === nothing &&
        error("Demand-conditioned subdivision needs the route graph to bend around a nonconvex domain boundary")
    workspace_ref = routing_workspace_ref === nothing ? Ref{Any}(nothing) :
        routing_workspace_ref
    for target in candidates
        point = _demand_target_point(target_points_cm, target)
        _demand_position_forbidden(forbidden_positions, point) && continue
        norm(point - origin) > DEGENERATE_SEGMENT_LENGTH_CM || continue
        path = _demand_graph_polyline(
            origin, point, domain, routing_graph, workspace_ref;
            forbidden_graph_nodes=forbidden_graph_nodes,
            forbidden_segments=forbidden_segments,
            territory_clearance=territory_clearance,
            candidate_radius_cm=candidate_radius_cm)
        path === nothing && continue
        _demand_path_has_clearance(
            origin, path, forbidden_segments, candidate_radius_cm) || continue
        return path, true, true, 0.0, 0.0
    end
    for target in candidates
        point = _demand_target_point(target_points_cm, target)
        norm(point - origin) > DEGENERATE_SEGMENT_LENGTH_CM || continue
        base_path = _demand_graph_polyline(
            origin, point, domain, routing_graph, workspace_ref)
        base_path === nothing && continue
        offset_result = _offset_demand_collision_path(
            origin, base_path, domain, forbidden_positions,
            collision_clearance_cm;
            forbidden_segments=forbidden_segments,
            candidate_radius_cm=candidate_radius_cm,
            territory_offset_direction=territory_site === nothing ? nothing :
                territory_site - point,
            territory_clearance=territory_clearance)
        offset_result === nothing && continue
        path, offset_cm, terminal_offset_cm = offset_result
        return path, true, true, offset_cm, terminal_offset_cm
    end
    # A quadrature outlet can fall inside compact arterial lumen because the
    # numerical demand mask is sampled before the predicted compact tree
    # exists. In that case the ordinary terminal-site Voronoi cell is only a
    # sufficient cross-chunk separation construction, not a physical wall.
    # Permit one bounded graph-route displacement outside that cell only after
    # all territory-constrained routes fail, and only when the original outlet
    # is provably inside a strict compact capsule. Exact capsule, domain, final
    # displacement, and global cross-chunk audits remain mandatory.
    compact_lumen_local_diagnostics = Ref{Any}(nothing)
    if length(target_indices) == 1 && territory_clearance !== nothing
        target = only(target_indices)
        point = _demand_target_point(target_points_cm, target)
        if territory_clearance(point, candidate_radius_cm) &&
                _demand_point_inside_strict_compact_lumen(
                    point, forbidden_segments, candidate_radius_cm)
            base_path = norm(point - origin) <= DEGENERATE_SEGMENT_LENGTH_CM ?
                nothing : _demand_graph_polyline(
                    origin, point, domain, routing_graph, workspace_ref)
            if base_path !== nothing
                offset_result = _offset_demand_collision_path(
                    origin, base_path, domain, forbidden_positions,
                    collision_clearance_cm;
                    forbidden_segments=forbidden_segments,
                    candidate_radius_cm=candidate_radius_cm,
                    territory_offset_direction=territory_site === nothing ?
                        nothing : territory_site - point)
                if offset_result !== nothing
                    path, offset_cm, terminal_offset_cm = offset_result
                    terminal_offset_cm > 0.0 || error(
                        "Compact-lumen territory exception did not displace its outlet")
                    offset_tolerance_cm = 64.0 * eps(Float64) *
                        max(maximum_demand_endpoint_offset_cm, 1.0)
                    if terminal_offset_cm <=
                            maximum_demand_endpoint_offset_cm +
                                offset_tolerance_cm
                        compact_lumen_territory_exception_ref !== nothing &&
                            (compact_lumen_territory_exception_ref[] += 1)
                        return path, true, true, offset_cm, terminal_offset_cm
                    end
                end
            end
            if domain isa VoxelShellDomain
                local_result = _compact_lumen_local_grid_path(
                    domain, origin, point, forbidden_positions,
                    forbidden_segments, candidate_radius_cm,
                    maximum_demand_endpoint_offset_cm;
                    diagnostics_ref=compact_lumen_local_diagnostics)
                if local_result !== nothing
                    path, terminal_offset_cm = local_result
                    compact_lumen_territory_exception_ref !== nothing &&
                        (compact_lumen_territory_exception_ref[] += 1)
                    compact_lumen_subvoxel_route_ref !== nothing &&
                        (compact_lumen_subvoxel_route_ref[] += 1)
                    return path, true, true, terminal_offset_cm,
                        terminal_offset_cm
                end
            end
        end
    end
    diagnostic_targets = map(candidates) do target
        point = _demand_target_point(target_points_cm, target)
        base_path = norm(point - origin) <= DEGENERATE_SEGMENT_LENGTH_CM ? nothing :
            _demand_graph_polyline(
                origin, point, domain, routing_graph, workspace_ref)
        offset_diagnostics = Ref{Any}(nothing)
        if base_path !== nothing
            _offset_demand_collision_path(
                origin, base_path, domain, forbidden_positions,
                collision_clearance_cm;
                forbidden_segments=forbidden_segments,
                candidate_radius_cm=candidate_radius_cm,
                territory_offset_direction=territory_site === nothing ? nothing :
                    territory_site - point,
                territory_clearance=territory_clearance,
                diagnostics_ref=offset_diagnostics)
        end
        (
            target=target,
            point=point,
            point_forbidden=_demand_position_forbidden(forbidden_positions, point),
            direct_in_domain=norm(point - origin) > DEGENERATE_SEGMENT_LENGTH_CM &&
                _segment_stays_in_domain(domain, origin, point),
            direct_has_territory_clearance=territory_clearance === nothing ||
                territory_clearance(point, candidate_radius_cm),
            direct_has_clearance=_demand_path_has_clearance(
                origin, SVector{3, Float64}[point], forbidden_segments,
                candidate_radius_cm),
            graph_path_points=base_path === nothing ? 0 : length(base_path),
            graph_path=base_path,
            graph_path_has_clearance=base_path !== nothing &&
                _demand_path_has_clearance(
                    origin, base_path, forbidden_segments, candidate_radius_cm),
            offset=offset_diagnostics[],
        )
    end
    error("Demand-conditioned subdivision found no in-domain collision-free route " *
          "to a target group (size=$(length(target_indices)), origin=$(origin), " *
          "centroid=$(centroid), clearance_mm=$(10.0 * collision_clearance_cm), " *
          "existing_positions=$(forbidden_positions === nothing ? 0 : length(forbidden_positions)), " *
          "forbidden_graph_nodes=$(forbidden_graph_nodes === nothing ? 0 : length(forbidden_graph_nodes)), " *
          "forbidden_segments=$(forbidden_segments === nothing ? 0 : length(forbidden_segments)), " *
          "compact_lumen_local_search=$(compact_lumen_local_diagnostics[]), " *
          "diagnostic_targets=$(diagnostic_targets), " *
          "diagnostic_segments=$(forbidden_segments))")
end

function _build_demand_conditioned_subdivision_chunk_once(
        origin::SVector{3, Float64},
        target_points_cm::Matrix{Float64},
        target_indices_input;
        domain::Union{Nothing, VoxelShellDomain}=nothing,
        routing_graph::Union{Nothing, DomainGraph}=nothing,
        routing_workspace_ref=nothing,
        territory_owner::Union{Nothing, Int}=nothing,
        territory_terminal_points_cm::Union{Nothing, Matrix{Float64}}=nothing,
        territory_terminal_grid::Union{Nothing, PointCloudGrid}=nothing,
        compact_forbidden_segments=Tuple{SVector{3, Float64}, SVector{3, Float64}, Float64}[],
        target_diameter_cm::Float64=8.0e-4,
        gamma::Float64=3.0,
        maximum_demand_endpoint_offset_cm::Float64=Inf)
    target_indices = Int[target for target in target_indices_input]
    isempty(target_indices) && error("Demand-conditioned subdivision group is empty")
    positions = SVector{3, Float64}[origin]
    parent = Int[0]
    children = Vector{Int}[Int[]]
    creation_diameter = Float64[0.0]
    incoming_collision_segment = Int[0]
    position_nodes = Dict{SVector{3, Float64}, Int}(origin => 1)
    forbidden_graph_nodes = Set{Int}()
    collision_segments = Any[segment for segment in compact_forbidden_segments]
    if routing_graph !== nothing && domain !== nothing
        root_graph_index = _exact_demand_graph_index(routing_graph, domain, origin)
        root_graph_index > 0 && push!(forbidden_graph_nodes, root_graph_index)
    end
    legal_target_fallbacks = Ref(0)
    graph_routed_groups = Ref(0)
    collision_offset_routes = Ref(0)
    displaced_demand_endpoints = Ref(0)
    compact_lumen_territory_exceptions = Ref(0)
    compact_lumen_subvoxel_routes = Ref(0)
    weighted_junction_routes = Ref(0)
    minimum_spacing_junction_routes = Ref(0)
    local_demand_outlets = Ref(0)
    max_collision_offset_cm = Ref(0.0)
    max_demand_endpoint_offset_cm = Ref(0.0)
    workspace_ref = routing_workspace_ref === nothing ? Ref{Any}(nothing) :
        routing_workspace_ref
    territory_inputs = (territory_owner !== nothing,
                        territory_terminal_points_cm !== nothing,
                        territory_terminal_grid !== nothing)
    all(territory_inputs) || !any(territory_inputs) ||
        error("Demand-territory owner, terminal points, and grid must be supplied together")
    territory_clearance = territory_owner === nothing ? nothing :
        (point, vessel_radius_cm) -> _demand_point_has_territory_clearance(
            point, territory_owner, territory_terminal_points_cm,
            territory_terminal_grid, vessel_radius_cm)
    territory_site = territory_owner === nothing ? nothing :
        SVector(territory_terminal_points_cm[territory_owner, 1],
                territory_terminal_points_cm[territory_owner, 2],
                territory_terminal_points_cm[territory_owner, 3])

    demand_diameter_cm(count::Int) = target_diameter_cm * count^(1.0 / gamma)

    function append_path!(node::Int, path::Vector{SVector{3, Float64}},
                          diameter_cm::Float64;
                          enforce_territory::Bool=true)
        current = node
        for point in path
            norm(point - positions[current]) <= DEGENERATE_SEGMENT_LENGTH_CM && continue
            haskey(position_nodes, point) &&
                error("Demand-conditioned child routes reuse an existing centerline point")
            domain !== nothing &&
                !_segment_stays_in_domain(domain, positions[current], point) &&
                error("Demand-conditioned routed waypoint edge leaves the route domain")
            if enforce_territory && territory_clearance !== nothing
                vessel_radius_cm = 0.5 * diameter_cm
                territory_clearance(positions[current], vessel_radius_cm) &&
                    territory_clearance(point, vessel_radius_cm) ||
                    error("Demand-conditioned segment leaves its finite-radius terminal Voronoi territory")
            end
            push!(positions, point)
            child = length(positions)
            push!(parent, current)
            push!(children, Int[])
            push!(creation_diameter, diameter_cm)
            push!(children[current], child)
            push!(collision_segments,
                _DemandForbiddenSegment(
                    positions[current], point, 0.5 * diameter_cm,
                    false, true))
            push!(incoming_collision_segment, length(collision_segments))
            position_nodes[point] = child
            if routing_graph !== nothing && domain !== nothing
                graph_index = _exact_demand_graph_index(routing_graph, domain, point)
                graph_index > 0 && push!(forbidden_graph_nodes, graph_index)
            end
            current = child
        end
        return current
    end

    function append_group!(node::Int, indices::Vector{Int}; preferred_split=nothing)
        if length(indices) == 1
            target = indices[1]
            point = _demand_target_point(target_points_cm, target)
            norm(point - positions[node]) <= DEGENERATE_SEGMENT_LENGTH_CM && return
            territory_exception_before =
                compact_lumen_territory_exceptions[]
            path, used_fallback, used_graph, offset_cm, endpoint_offset_cm =
                _legal_demand_group_path(
                domain, positions[node], target_points_cm, indices, point;
                routing_graph=routing_graph,
                routing_workspace_ref=workspace_ref,
                forbidden_positions=position_nodes,
                forbidden_graph_nodes=forbidden_graph_nodes,
                forbidden_segments=_demand_mark_ancestral_initial_exit(
                    collision_segments, node, parent,
                    incoming_collision_segment),
                collision_clearance_cm=target_diameter_cm,
                territory_clearance=territory_clearance,
                territory_site=territory_site,
                compact_lumen_territory_exception_ref=
                    compact_lumen_territory_exceptions,
                compact_lumen_subvoxel_route_ref=
                    compact_lumen_subvoxel_routes,
                maximum_demand_endpoint_offset_cm=
                    maximum_demand_endpoint_offset_cm)
            used_territory_exception =
                compact_lumen_territory_exceptions[] >
                    territory_exception_before
            used_fallback && (legal_target_fallbacks[] += 1)
            used_graph && (graph_routed_groups[] += 1)
            offset_cm > 0.0 && (collision_offset_routes[] += 1)
            endpoint_offset_cm > 0.0 && (displaced_demand_endpoints[] += 1)
            max_collision_offset_cm[] = max(max_collision_offset_cm[], offset_cm)
            max_demand_endpoint_offset_cm[] =
                max(max_demand_endpoint_offset_cm[], endpoint_offset_cm)
            append_path!(node, path, target_diameter_cm;
                enforce_territory=!used_territory_exception)
            return
        end

        # A quadrature point inside the combined exclusion radius of the
        # incoming vessel and an 8 um outlet cannot be realized as a distinct
        # centerline endpoint without overlapping the vessel already present at
        # this node. Serve the nearest such point locally and let the existing
        # collision solver place a finite, explicitly tracked outlet stub.
        local_exclusion_cm = 0.5 * (
            demand_diameter_cm(length(indices)) + target_diameter_cm)
        local_candidates = Int[target for target in indices
            if norm(_demand_target_point(target_points_cm, target) -
                    positions[node]) <= local_exclusion_cm * (1.0 + 1.0e-9)]
        coincident_targets = isempty(local_candidates) ? Int[] : Int[
            first(sort(local_candidates; by=target -> (
                norm(_demand_target_point(target_points_cm, target) -
                     positions[node]), target)))
        ]
        child_groups = if isempty(coincident_targets)
            if preferred_split === nothing
                _split_demand_group(target_points_cm, indices)
            else
                preferred_targets = sort(vcat(
                    preferred_split[1], preferred_split[2]))
                preferred_targets == sort(indices) ||
                    error("Preferred demand split does not conserve its target group")
                (copy(preferred_split[1]), copy(preferred_split[2]))
            end
        else
            local_target = only(coincident_targets)
            remaining_targets = Int[target for target in indices
                if target != local_target]
            local_demand_outlets[] += 1
            (Int[local_target], remaining_targets)
        end
        child_paths = Vector{SVector{3, Float64}}[]
        child_fallbacks = Bool[]
        child_graph_routes = Bool[]
        child_collision_offsets = Float64[]
        child_endpoint_offsets = Float64[]
        child_territory_exceptions = Bool[]
        child_diameters_cm = Float64[]
        child_preferred_splits = Any[]
        for (child_number, child_indices) in enumerate(child_groups)
            child_diameter_cm = demand_diameter_cm(length(child_indices))
            is_local_outlet = !isempty(coincident_targets) &&
                length(child_indices) == 1 &&
                first(child_indices) == only(coincident_targets)
            local_outlet_direction = is_local_outlet ?
                _local_demand_outlet_direction(
                    positions[node], target_points_cm,
                    child_groups[3 - child_number]) : nothing
            target_component = routing_graph === nothing || domain === nothing ?
                Int32(0) : _demand_graph_component_at_point(
                    routing_graph, domain,
                    _demand_target_point(target_points_cm, first(child_indices)))
            junction_endpoint_is_legal = point -> begin
                _demand_position_forbidden(position_nodes, point) && return false
                (routing_graph === nothing || domain === nothing) && return true
                target_component > 0 &&
                    _demand_graph_component_at_point(routing_graph, domain, point) ==
                        target_component
            end
            junction_solution = length(child_indices) == 1 ? (
                position=_demand_target_point(
                    target_points_cm, first(child_indices)),
                used_weighted_junction=false,
                used_minimum_spacing=false,
                split_groups=nothing,
                split_score=0.0,
                split_axis=0,
                split_cut=0,
            ) : _demand_group_junction_solution(
                    positions[node], target_points_cm, child_indices,
                    demand_diameter_cm;
                    forbidden_segments=collision_segments,
                    territory_clearance=territory_clearance,
                    territory_site=territory_site,
                    endpoint_is_legal=junction_endpoint_is_legal)
            representative = junction_solution.position
            territory_exception_before =
                compact_lumen_territory_exceptions[]
            path, used_fallback, used_graph, offset_cm, endpoint_offset_cm =
                _legal_demand_group_path(
                domain, positions[node], target_points_cm, child_indices,
                representative;
                routing_graph=routing_graph,
                routing_workspace_ref=workspace_ref,
                forbidden_positions=position_nodes,
                forbidden_graph_nodes=forbidden_graph_nodes,
                forbidden_segments=_demand_mark_ancestral_initial_exit(
                    collision_segments, node, parent,
                    incoming_collision_segment),
                collision_clearance_cm=child_diameter_cm,
                coincident_outlet_direction=local_outlet_direction,
                territory_clearance=territory_clearance,
                territory_site=territory_site,
                preserve_endpoint=length(child_indices) > 1,
                compact_lumen_territory_exception_ref=
                    compact_lumen_territory_exceptions,
                compact_lumen_subvoxel_route_ref=
                    compact_lumen_subvoxel_routes,
                maximum_demand_endpoint_offset_cm=
                    maximum_demand_endpoint_offset_cm)
            used_territory_exception =
                compact_lumen_territory_exceptions[] >
                    territory_exception_before
            isempty(path) && error("Demand-conditioned child path is empty")
            representative_realized =
                norm(last(path) - representative) <= DEGENERATE_SEGMENT_LENGTH_CM
            representative_realized && junction_solution.used_weighted_junction &&
                (weighted_junction_routes[] += 1)
            representative_realized && junction_solution.used_minimum_spacing &&
                (minimum_spacing_junction_routes[] += 1)
            push!(child_paths, path)
            push!(child_fallbacks, used_fallback)
            push!(child_graph_routes, used_graph)
            push!(child_collision_offsets, offset_cm)
            push!(child_endpoint_offsets, endpoint_offset_cm)
            push!(child_territory_exceptions, used_territory_exception)
            push!(child_diameters_cm, child_diameter_cm)
            push!(child_preferred_splits, junction_solution.split_groups)
        end

        common_prefix = 0
        while common_prefix < min(length(child_paths[1]), length(child_paths[2])) &&
                norm(child_paths[1][common_prefix + 1] -
                     child_paths[2][common_prefix + 1]) <= DEGENERATE_SEGMENT_LENGTH_CM
            common_prefix += 1
        end
        branch_position = common_prefix == 0 ? positions[node] :
            child_paths[1][common_prefix]

        function routed_segments(start_position, path, radius_cm)
            segments = Tuple{SVector{3, Float64}, SVector{3, Float64}, Float64}[]
            previous = start_position
            for point in path
                push!(segments, (previous, point, radius_cm))
                previous = point
            end
            return segments
        end
        tail_segments(path, radius_cm) =
            routed_segments(branch_position, path, radius_cm)
        shared_prefix_path = child_paths[1][1:common_prefix]
        shared_trunk_segments = routed_segments(
            positions[node], shared_prefix_path,
            0.5 * demand_diameter_cm(length(indices)))

        for child_number in 1:2
            child_group = child_groups[child_number]
            singleton_at_branch = length(child_group) == 1 &&
                norm(_demand_target_point(
                        target_points_cm, only(child_group)) - branch_position) <=
                    DEGENERATE_SEGMENT_LENGTH_CM
            tail_is_empty = length(child_paths[child_number]) == common_prefix
            (singleton_at_branch || tail_is_empty) || continue
            other_number = 3 - child_number
            other_tail = child_paths[other_number][(common_prefix + 1):end]
            obstacles = _demand_mark_ancestral_initial_exit(
                collision_segments, node, parent,
                incoming_collision_segment)
            append!(obstacles, (_DemandForbiddenSegment(
                start, stop, radius_cm, true, true)
                for (start, stop, radius_cm) in shared_trunk_segments))
            append!(obstacles, _demand_mark_all_initial_exit(tail_segments(
                other_tail, 0.5 * child_diameters_cm[other_number])))
            occupied = Set{SVector{3, Float64}}(keys(position_nodes))
            union!(occupied, shared_prefix_path)
            union!(occupied, other_tail)
            push!(occupied, branch_position)
            preferred_direction = _local_demand_outlet_direction(
                branch_position, target_points_cm, child_groups[other_number])
            stub_result = _offset_demand_collision_path(
                branch_position, SVector{3, Float64}[branch_position], domain,
                occupied, child_diameters_cm[child_number];
                forbidden_segments=obstacles,
                candidate_radius_cm=0.5 * child_diameters_cm[child_number],
                preferred_offset_direction=preferred_direction,
                territory_offset_direction=territory_site === nothing ? nothing :
                    territory_site - branch_position,
                territory_clearance=territory_clearance)
            if stub_result === nothing
                stub_diagnostics = Ref{Any}(nothing)
                _offset_demand_collision_path(
                    branch_position, SVector{3, Float64}[branch_position], domain,
                    occupied, child_diameters_cm[child_number];
                    forbidden_segments=obstacles,
                    candidate_radius_cm=0.5 * child_diameters_cm[child_number],
                    preferred_offset_direction=preferred_direction,
                    territory_offset_direction=territory_site === nothing ? nothing :
                        territory_site - branch_position,
                    territory_clearance=territory_clearance,
                    diagnostics_ref=stub_diagnostics)
                error("Demand-conditioned shared trunk has no legal terminal " *
                      "outlet: branch_position=$(branch_position), " *
                      "child_group=$(child_group), other_tail=$(other_tail), " *
                      "child_diameters_cm=$(child_diameters_cm), " *
                      "diagnostics=$(stub_diagnostics[])")
            end
            stub_path, offset_cm, endpoint_offset_cm = stub_result
            child_paths[child_number] = vcat(
                child_paths[child_number][1:common_prefix], stub_path)
            child_collision_offsets[child_number] = max(
                child_collision_offsets[child_number], offset_cm)
            if singleton_at_branch
                was_parent_coincident = !isempty(coincident_targets) &&
                    only(child_group) == only(coincident_targets)
                !was_parent_coincident && (local_demand_outlets[] += 1)
                child_endpoint_offsets[child_number] = max(
                    child_endpoint_offsets[child_number], endpoint_offset_cm)
            end
        end

        child_tails = [child_paths[child][(common_prefix + 1):end] for child in 1:2]
        sibling_clearance_cm = 0.5 *
            (child_diameters_cm[1] + child_diameters_cm[2])

        for child_number in 1:2
            other_number = 3 - child_number
            other_tail_segments = tail_segments(
                child_tails[other_number],
                0.5 * child_diameters_cm[other_number])
            obstacles = _demand_mark_ancestral_initial_exit(
                collision_segments, node, parent,
                incoming_collision_segment)
            append!(obstacles, (_DemandForbiddenSegment(
                start, stop, radius_cm, true, true)
                for (start, stop, radius_cm) in shared_trunk_segments))
            append!(obstacles,
                _demand_mark_all_initial_exit(other_tail_segments))
            tail_overlap = any(
                norm(point - other_point) <= DEGENERATE_SEGMENT_LENGTH_CM
                for point in child_tails[child_number],
                    other_point in child_tails[other_number])
            tail_is_clear = !tail_overlap && _demand_path_has_clearance(
                branch_position, child_tails[child_number], obstacles,
                0.5 * child_diameters_cm[child_number])
            tail_is_clear && continue

            occupied = Set{SVector{3, Float64}}(keys(position_nodes))
            union!(occupied, shared_prefix_path)
            union!(occupied, child_tails[other_number])
            push!(occupied, branch_position)
            preferred_direction = _local_demand_outlet_direction(
                branch_position, target_points_cm,
                child_groups[other_number])
            offset_result = _offset_demand_collision_path(
                branch_position, child_tails[child_number], domain, occupied,
                max(child_diameters_cm[child_number], sibling_clearance_cm);
                forbidden_segments=obstacles,
                candidate_radius_cm=0.5 * child_diameters_cm[child_number],
                preferred_offset_direction=preferred_direction,
                territory_offset_direction=territory_site === nothing ? nothing :
                    territory_site - last(child_tails[child_number]),
                territory_clearance=territory_clearance)
            if offset_result === nothing
                offset_diagnostics = Ref{Any}(nothing)
                _offset_demand_collision_path(
                    branch_position, child_tails[child_number], domain, occupied,
                    max(child_diameters_cm[child_number], sibling_clearance_cm);
                    forbidden_segments=obstacles,
                    candidate_radius_cm=0.5 * child_diameters_cm[child_number],
                    preferred_offset_direction=preferred_direction,
                    territory_offset_direction=territory_site === nothing ? nothing :
                        territory_site - last(child_tails[child_number]),
                    territory_clearance=territory_clearance,
                    diagnostics_ref=offset_diagnostics)
                error("Demand-conditioned child tail cannot clear its incoming " *
                      "trunk, sibling, and reserved vessels: " *
                      "branch_position=$(branch_position), " *
                      "child_number=$(child_number), " *
                      "child_groups=$(child_groups), child_tails=$(child_tails), " *
                      "child_diameters_cm=$(child_diameters_cm), " *
                      "tail_overlap=$(tail_overlap), " *
                      "diagnostics=$(offset_diagnostics[])")
            end
            offset_path, offset_cm, endpoint_offset_cm = offset_result
            child_paths[child_number] = vcat(
                child_paths[child_number][1:common_prefix], offset_path)
            child_tails[child_number] = offset_path
            child_collision_offsets[child_number] = max(
                child_collision_offsets[child_number], offset_cm)
            if length(child_groups[child_number]) == 1
                child_endpoint_offsets[child_number] = max(
                    child_endpoint_offsets[child_number], endpoint_offset_cm)
            end
        end

        branch_node = common_prefix == 0 ? node :
            append_path!(node, child_paths[1][1:common_prefix],
                demand_diameter_cm(length(indices)))
        child_nodes = Int[]
        for child_number in 1:2
            path = child_paths[child_number][(common_prefix + 1):end]
            isempty(path) && error("Demand-conditioned child route ended at its branchpoint")
            child_fallbacks[child_number] && (legal_target_fallbacks[] += 1)
            child_graph_routes[child_number] && (graph_routed_groups[] += 1)
            child_collision_offsets[child_number] > 0.0 &&
                (collision_offset_routes[] += 1)
            child_endpoint_offsets[child_number] > 0.0 &&
                (displaced_demand_endpoints[] += 1)
            max_collision_offset_cm[] = max(max_collision_offset_cm[],
                child_collision_offsets[child_number])
            max_demand_endpoint_offset_cm[] = max(max_demand_endpoint_offset_cm[],
                child_endpoint_offsets[child_number])
            child = append_path!(branch_node, path,
                child_diameters_cm[child_number];
                enforce_territory=!child_territory_exceptions[child_number])
            child == branch_node &&
                error("Demand-conditioned child route is degenerate")
            push!(child_nodes, child)
        end
        for child_number in 1:2
            if length(child_groups[child_number]) == 1 &&
                    child_endpoint_offsets[child_number] > 0.0
                continue
            end
            append_group!(child_nodes[child_number], child_groups[child_number];
                preferred_split=child_preferred_splits[child_number])
        end
    end

    append_group!(1, target_indices)
    counts = ones(Int, length(positions))
    for node in length(positions):-1:1
        counts[node] = isempty(children[node]) ? 1 : sum(counts[child] for child in children[node])
    end
    counts[1] == length(target_indices) ||
        error("Demand-conditioned subdivision leaf count mismatch")
    minimum_segments = if length(target_indices) == 1
        norm(_demand_target_point(target_points_cm, target_indices[1]) - origin) >
            DEGENERATE_SEGMENT_LENGTH_CM ? 1 : 0
    else
        2 * length(target_indices) - 2
    end
    graph_waypoint_segments = max(length(positions) - 1 - minimum_segments, 0)
    return (
        positions=positions,
        parent=parent,
        children=children,
        creation_diameter=creation_diameter,
        counts=counts,
        clipped=0,
        shortened=0,
        steered=0,
        legal_target_fallbacks=legal_target_fallbacks[],
        graph_routed_groups=graph_routed_groups[],
        graph_waypoint_segments=graph_waypoint_segments,
        collision_offset_routes=collision_offset_routes[],
        displaced_demand_endpoints=displaced_demand_endpoints[],
        compact_lumen_territory_exceptions=
            compact_lumen_territory_exceptions[],
        compact_lumen_subvoxel_routes=compact_lumen_subvoxel_routes[],
        weighted_junction_routes=weighted_junction_routes[],
        minimum_spacing_junction_routes=minimum_spacing_junction_routes[],
        local_demand_outlets=local_demand_outlets[],
        max_collision_offset_cm=max_collision_offset_cm[],
        max_demand_endpoint_offset_cm=max_demand_endpoint_offset_cm[],
    )
end

struct _DemandCompactObstacleField
    tree::GrowthTree
    index::SegmentSpatialIndex
    radii_cm::Vector{Float64}
end

function _demand_compact_obstacle_field(tree::GrowthTree;
                                        radii_cm=nothing)
    resolved_radii_cm = radii_cm === nothing ?
        0.5 .* tree.segment_diameter_cm : Float64.(radii_cm)
    length(resolved_radii_cm) == length(tree.segment_start) ||
        error("Compact arterial obstacle radii must match the tree segments")
    all(isfinite(radius) && radius > 0.0 for radius in resolved_radii_cm) ||
        error("Compact arterial obstacle radii must be finite and positive")
    return _DemandCompactObstacleField(
        tree,
        build_segment_index(tree; segment_padding_cm=resolved_radii_cm),
        resolved_radii_cm,
    )
end

function _tip_ancestor_distances_cm(tree::GrowthTree, tip_vertex::Int)
    1 <= tip_vertex <= length(tree.vertices) ||
        error("compact-obstacle tip vertex $(tip_vertex) is outside the tree")
    distances = Dict{Int, Float64}()
    current = tip_vertex
    distance_cm = 0.0
    while current > 0
        distances[current] = distance_cm
        parent = tree.parent_vertex[current]
        parent == 0 && break
        distance_cm += norm(tree.vertices[current] - tree.vertices[parent])
        current = parent
    end
    return distances
end

function _tip_to_vertex_tree_distance_cm(
        tree::GrowthTree,
        tip_ancestor_distances::Dict{Int, Float64},
        vertex::Int,
        cache::Dict{Int, Float64})
    haskey(cache, vertex) && return cache[vertex]
    current = vertex
    distance_cm = 0.0
    while current > 0 && !haskey(tip_ancestor_distances, current)
        parent = tree.parent_vertex[current]
        if parent == 0
            current = 0
            break
        end
        distance_cm += norm(tree.vertices[current] - tree.vertices[parent])
        current = parent
    end
    result = current == 0 ? Inf :
        distance_cm + tip_ancestor_distances[current]
    cache[vertex] = result
    return result
end

function _compact_segment_allows_initial_exit(
        field::_DemandCompactObstacleField,
        tip_vertex::Int,
        segment::Int,
        maximum_candidate_radius_cm::Float64,
        tip_ancestors::Dict{Int, Float64},
        _vertex_distance_cache::Dict{Int, Float64};
        relative_tolerance::Float64=1.0e-9)
    clearance_cm = maximum_candidate_radius_cm + field.radii_cm[segment]
    segment_start = field.tree.segment_start[segment]
    segment_end = field.tree.segment_end[segment]
    # Only the direct upstream chain is part of the supplied parent lumen.
    # Tree-path distance is not a valid containment surrogate at a bend: an
    # adjacent ancestor capsule can contain the tip even when the intervening
    # centerline is longer than the radius sum. Exact origin containment below
    # handles that case, while requiring both endpoints on the ancestor chain
    # excludes sibling branches that happen to pass nearby.
    haskey(tip_ancestors, segment_start) &&
        haskey(tip_ancestors, segment_end) || return false
    origin = field.tree.vertices[tip_vertex]
    obstacle_a = field.tree.vertices[segment_start]
    obstacle_b = field.tree.vertices[segment_end]
    return _distance_point_segment_cm(origin, obstacle_a, obstacle_b) <
        clearance_cm * (1.0 - relative_tolerance)
end

function _demand_chunk_compact_collisions(
        chunk,
        field::_DemandCompactObstacleField,
        tip_vertex::Int;
        relative_tolerance::Float64=1.0e-9,
        details_ref=nothing)
    length(chunk.positions) == length(chunk.parent) ==
        length(chunk.creation_diameter) ||
        error("Demand chunk geometry arrays have inconsistent lengths")
    norm(chunk.positions[1] - field.tree.vertices[tip_vertex]) <=
        DEGENERATE_SEGMENT_LENGTH_CM ||
        error("Demand chunk origin does not match its compact-tree tip")
    0.0 <= relative_tolerance < 1.0 ||
        error("compact-demand relative_tolerance must be in [0, 1)")

    tip_ancestors = _tip_ancestor_distances_cm(field.tree, tip_vertex)
    vertex_distance_cache = Dict{Int, Float64}()
    initial_exit_active = falses(length(chunk.positions))
    initial_exit_active[1] = true
    collisions = BitSet()
    collision_details = details_ref === nothing ? nothing : Any[]

    for node in 2:length(chunk.positions)
        parent_node = chunk.parent[node]
        1 <= parent_node < node ||
            error("Demand chunk parent order is not topological at node $(node)")
        candidate_a = chunk.positions[parent_node]
        candidate_b = chunk.positions[node]
        edge_length_cm = norm(candidate_b - candidate_a)
        edge_length_cm > DEGENERATE_SEGMENT_LENGTH_CM ||
            error("Demand chunk contains a degenerate segment at node $(node)")
        candidate_radius_cm = 0.5 * chunk.creation_diameter[node]
        padding = SVector(
            candidate_radius_cm, candidate_radius_cm, candidate_radius_cm)
        lo = min.(candidate_a, candidate_b) - padding
        hi = max.(candidate_a, candidate_b) + padding
        candidates = _segment_index_aabb_candidates(field.index, lo, hi)

        parameter_tolerance = max(
            relative_tolerance, 128.0 * eps(Float64))
        local_intervals = Dict{Int,Tuple{Float64,Float64}}()
        local_allowed_until = -Inf
        if initial_exit_active[parent_node]
            ordered_intervals = Tuple{Float64,Float64,Int}[]
            for segment in candidates
                _compact_segment_allows_initial_exit(
                    field, tip_vertex, segment, candidate_radius_cm,
                    tip_ancestors, vertex_distance_cache;
                    relative_tolerance=relative_tolerance) || continue
                obstacle_a = field.tree.vertices[field.tree.segment_start[segment]]
                obstacle_b = field.tree.vertices[field.tree.segment_end[segment]]
                clearance_cm = (candidate_radius_cm + field.radii_cm[segment]) *
                    (1.0 - relative_tolerance)
                interval = _growth_segment_capsule_parameter_interval(
                    candidate_a, candidate_b, obstacle_a, obstacle_b,
                    clearance_cm)
                interval === nothing && continue
                local_intervals[segment] = interval
                push!(ordered_intervals, (interval[1], interval[2], segment))
            end
            sort!(ordered_intervals; by=first)
            local_allowed_until = 0.0
            for (interval_start, interval_end, _) in ordered_intervals
                interval_start <= local_allowed_until +
                        parameter_tolerance || break
                local_allowed_until = max(local_allowed_until, interval_end)
            end
        end

        for segment in candidates
            obstacle_a = field.tree.vertices[field.tree.segment_start[segment]]
            obstacle_b = field.tree.vertices[field.tree.segment_end[segment]]
            clearance_cm = candidate_radius_cm + field.radii_cm[segment]
            _demand_segment_aabbs_may_collide(
                candidate_a, candidate_b, obstacle_a, obstacle_b,
                clearance_cm) || continue
            if initial_exit_active[parent_node] &&
                    haskey(local_intervals, segment) &&
                    local_intervals[segment][1] <=
                        local_allowed_until + parameter_tolerance
                continue
            end
            centerline_distance_cm = _distance_segment_segment_cm(
                candidate_a, candidate_b, obstacle_a, obstacle_b)
            centerline_distance_cm < clearance_cm *
                (1.0 - relative_tolerance) || continue
            push!(collisions, segment)
            collision_details !== nothing && push!(collision_details, (
                reason=:nonlocal_overlap,
                node=node,
                parent_node=parent_node,
                segment=segment,
                candidate=(candidate_a, candidate_b),
                candidate_diameter_um=2.0e4 * candidate_radius_cm,
                obstacle=(obstacle_a, obstacle_b),
                obstacle_diameter_um=2.0e4 * field.radii_cm[segment],
                centerline_distance_um=1.0e4 * centerline_distance_cm,
                required_clearance_um=1.0e4 * clearance_cm,
                parent_initial_exit_active=initial_exit_active[parent_node],
                local_interval=get(local_intervals, segment, nothing),
                local_allowed_until=local_allowed_until,
            ))
        end

        initial_exit_active[node] = initial_exit_active[parent_node] &&
            local_allowed_until >= 1.0 - parameter_tolerance
        if isempty(chunk.children[node]) && initial_exit_active[node]
            # A final outlet still inside the local compact-lumen union is not
            # a resolved vessel, even though internal branch nodes may remain
            # inside that union while their descendants continue outward.
            for (segment, interval) in local_intervals
                interval[1] <= local_allowed_until + parameter_tolerance &&
                    interval[2] >= 1.0 - parameter_tolerance &&
                    begin
                        push!(collisions, segment)
                        collision_details !== nothing &&
                            push!(collision_details, (
                                reason=:unresolved_leaf_exit,
                                node=node,
                                parent_node=parent_node,
                                segment=segment,
                                candidate=(candidate_a, candidate_b),
                                candidate_diameter_um=
                                    2.0e4 * candidate_radius_cm,
                                obstacle=(
                                    field.tree.vertices[
                                        field.tree.segment_start[segment]],
                                    field.tree.vertices[
                                        field.tree.segment_end[segment]],
                                ),
                                obstacle_diameter_um=
                                    2.0e4 * field.radii_cm[segment],
                                centerline_distance_um=1.0e4 *
                                    _distance_point_segment_cm(
                                        candidate_b,
                                        field.tree.vertices[
                                            field.tree.segment_start[segment]],
                                        field.tree.vertices[
                                            field.tree.segment_end[segment]]),
                                required_clearance_um=1.0e4 *
                                    (candidate_radius_cm +
                                     field.radii_cm[segment]),
                                parent_initial_exit_active=
                                    initial_exit_active[parent_node],
                                local_interval=interval,
                                local_allowed_until=local_allowed_until,
                            ))
                    end
            end
        end
    end
    details_ref !== nothing && (details_ref[] = collision_details)
    return collect(collisions)
end

function _build_demand_conditioned_subdivision_chunk(
        origin::SVector{3, Float64},
        target_points_cm::Matrix{Float64},
        target_indices_input;
        compact_obstacle_field::Union{Nothing, _DemandCompactObstacleField}=nothing,
        compact_tip_vertex::Int=0,
        max_compact_obstacle_passes::Int=32,
        kwargs...)
    max_compact_obstacle_passes >= 1 ||
        error("max_compact_obstacle_passes must be at least 1")
    compact_obstacle_field === nothing &&
        return _build_demand_conditioned_subdivision_chunk_once(
            origin, target_points_cm, target_indices_input; kwargs...)
    compact_tip_vertex > 0 ||
        error("compact_tip_vertex is required with compact_obstacle_field")

    target_count = length(target_indices_input)
    target_count >= 1 || error("Demand-conditioned subdivision group is empty")
    target_diameter_cm = Float64(get(kwargs, :target_diameter_cm, 8.0e-4))
    gamma = Float64(get(kwargs, :gamma, 3.0))
    isfinite(target_diameter_cm) && target_diameter_cm > 0.0 ||
        error("target_diameter_cm must be finite and positive")
    isfinite(gamma) && gamma > 0.0 ||
        error("gamma must be finite and positive")
    maximum_candidate_radius_cm =
        0.5 * target_diameter_cm * target_count^(1.0 / gamma)
    tip_ancestors = _tip_ancestor_distances_cm(
        compact_obstacle_field.tree, compact_tip_vertex)
    vertex_distance_cache = Dict{Int, Float64}()

    reserved_segments = Int[]
    reserved_set = BitSet()
    for pass in 1:max_compact_obstacle_passes
        compact_forbidden_segments = [_DemandForbiddenSegment(
            compact_obstacle_field.tree.vertices[
                compact_obstacle_field.tree.segment_start[segment]],
            compact_obstacle_field.tree.vertices[
                compact_obstacle_field.tree.segment_end[segment]],
            compact_obstacle_field.radii_cm[segment],
            _compact_segment_allows_initial_exit(
                compact_obstacle_field, compact_tip_vertex, segment,
                maximum_candidate_radius_cm, tip_ancestors,
                vertex_distance_cache),
            false,
        ) for segment in reserved_segments]
        chunk = _build_demand_conditioned_subdivision_chunk_once(
            origin, target_points_cm, target_indices_input;
            compact_forbidden_segments=compact_forbidden_segments,
            kwargs...)
        collision_details = Ref{Any}(nothing)
        collisions = _demand_chunk_compact_collisions(
            chunk, compact_obstacle_field, compact_tip_vertex;
            details_ref=collision_details)
        if isempty(collisions)
            return merge(chunk, (
                compact_obstacle_passes=pass,
                compact_obstacles_reserved=length(reserved_segments),
            ))
        end
        new_collisions = sort!(Int[segment for segment in collisions
            if !(segment in reserved_set)])
        if isempty(new_collisions)
            unresolved_details = collision_details[] === nothing ? Any[] :
                first(collision_details[], min(12, length(collision_details[])))
            reserved_details = [(
                segment=segment,
                allow_initial_exit=compact_forbidden_segments[index].allow_initial_exit,
                allow_shared_junction=
                    compact_forbidden_segments[index].allow_shared_junction,
                start=compact_forbidden_segments[index].start,
                stop=compact_forbidden_segments[index].stop,
                radius_um=1.0e4 * compact_forbidden_segments[index].radius_cm,
            ) for (index, segment) in enumerate(reserved_segments)
                if segment in collisions]
            error("Demand-conditioned subdivision still overlaps previously " *
                  "reserved compact-scaffold capsules on pass $(pass); " *
                  "collisions=$(sort!(collect(collisions))), " *
                  "reserved_segments=$(reserved_segments), " *
                  "reserved_details=$(reserved_details), " *
                  "collision_details=$(unresolved_details)")
        end
        union!(reserved_set, new_collisions)
        append!(reserved_segments, new_collisions)
        sort!(reserved_segments)
    end
    error("Demand-conditioned subdivision did not reach compact-scaffold " *
          "capsule clearance after $(max_compact_obstacle_passes) monotone " *
          "obstacle passes; reserved_segments=$(reserved_segments)")
end

function _demand_conditioned_subdivision_plan(tree::GrowthTree;
                                              target_diameter_cm::Float64,
                                              gamma::Float64=3.0,
                                              proximal_gamma::Float64=gamma,
                                              transition_diameter_cm::Float64=Inf,
                                              target_points_cm::Matrix{Float64},
                                              skip_xcat::Bool=false,
                                              domain::Union{Nothing, VoxelShellDomain}=nothing,
                                              routing_graph::Union{Nothing, DomainGraph}=nothing,
                                              maximum_nearest_reassignments::Int=typemax(Int),
                                              maximum_demand_endpoint_offset_cm::Float64=Inf)
    terminals = _stream_subdivision_terminals(tree; skip_xcat=skip_xcat)
    target_order, target_offsets, group_counts, target_owners,
        territory_terminal_points_cm, territory_terminal_grid,
        terminal_capacities, assignment =
        _assign_targets_to_terminals(tree, terminals, target_points_cm;
            target_diameter_cm=target_diameter_cm,
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
    _assert_demand_assignment_locality(
        assignment, maximum_nearest_reassignments)
    outlet_points_cm, territory_projected_demand_endpoints,
        max_territory_projection_cm =
        _project_demand_outlets_to_territories(
            target_points_cm, target_owners, territory_terminal_points_cm,
            territory_terminal_grid, 0.5 * target_diameter_cm)
    terminal_counts = Dict{Int, Int}()
    terminal_parent_diameter_cm = Dict{Int, Float64}()
    terminal_generated_segments = Dict{Int, Int}()
    generated_segments = 0
    legal_target_fallbacks = 0
    graph_routed_groups = 0
    graph_waypoint_segments = 0
    collision_offset_routes = 0
    displaced_demand_endpoints = 0
    compact_lumen_territory_exceptions = 0
    compact_lumen_subvoxel_routes = 0
    weighted_junction_routes = 0
    minimum_spacing_junction_routes = 0
    local_demand_outlets = 0
    max_collision_offset_cm = 0.0
    max_demand_endpoint_offset_cm = 0.0
    routing_workspace_ref = Ref{Any}(nothing)
    compact_obstacle_field = _demand_compact_obstacle_field(tree)
    for (terminal_position, tip_v) in enumerate(terminals)
        segment = tree.incoming_segment[tip_v]
        terminal_parent_diameter_cm[tip_v] = tree.segment_diameter_cm[segment]
        count = group_counts[terminal_position]
        lo = target_offsets[terminal_position] + 1
        hi = target_offsets[terminal_position + 1]
        chunk_target_indices = Int[target for target in @view(target_order[lo:hi])]
        chunk = try
            _build_demand_conditioned_subdivision_chunk(
                tree.vertices[tip_v], outlet_points_cm, chunk_target_indices;
                domain=domain,
                routing_graph=routing_graph,
                routing_workspace_ref=routing_workspace_ref,
                territory_owner=terminal_position,
                territory_terminal_points_cm=territory_terminal_points_cm,
                territory_terminal_grid=territory_terminal_grid,
                compact_obstacle_field=compact_obstacle_field,
                compact_tip_vertex=tip_v,
                target_diameter_cm=target_diameter_cm,
                gamma=gamma,
                maximum_demand_endpoint_offset_cm=
                    maximum_demand_endpoint_offset_cm)
        catch exception
            chunk_target_points = join((
                "$(target)=(quadrature=$(_demand_target_point(target_points_cm, target))," *
                " outlet=$(_demand_target_point(outlet_points_cm, target)))"
                for target in chunk_target_indices), "; ")
            println("[demand-chunk-debug] terminal_position=$(terminal_position) " *
                    "tip_v=$(tip_v) count=$(count) origin=$(tree.vertices[tip_v]) " *
                    "targets=$(chunk_target_points)")
            flush(stdout)
            @error "Demand-conditioned terminal chunk failed" terminal_position tip_v count origin=tree.vertices[tip_v] chunk_target_points exception=(exception, catch_backtrace())
            rethrow()
        end
        generated = length(chunk.positions) - 1
        terminal_counts[tip_v] = count
        terminal_generated_segments[tip_v] = generated
        generated_segments += generated
        legal_target_fallbacks += chunk.legal_target_fallbacks
        graph_routed_groups += chunk.graph_routed_groups
        graph_waypoint_segments += chunk.graph_waypoint_segments
        collision_offset_routes += chunk.collision_offset_routes
        displaced_demand_endpoints += chunk.displaced_demand_endpoints
        compact_lumen_territory_exceptions +=
            chunk.compact_lumen_territory_exceptions
        compact_lumen_subvoxel_routes +=
            chunk.compact_lumen_subvoxel_routes
        weighted_junction_routes += chunk.weighted_junction_routes
        minimum_spacing_junction_routes +=
            chunk.minimum_spacing_junction_routes
        local_demand_outlets += chunk.local_demand_outlets
        max_collision_offset_cm = max(max_collision_offset_cm,
            chunk.max_collision_offset_cm)
        max_demand_endpoint_offset_cm = max(max_demand_endpoint_offset_cm,
            chunk.max_demand_endpoint_offset_cm)
    end
    return (
        mode=:demand_conditioned,
        terminals=terminals,
        terminal_counts=terminal_counts,
        terminal_parent_diameter_cm=terminal_parent_diameter_cm,
        terminal_generated_segments=terminal_generated_segments,
        generated_segments=generated_segments,
        leaf_terminals=size(target_points_cm, 1),
        clipped_branches=0,
        shortened_branches=0,
        steered_branches=0,
        legal_target_fallbacks=legal_target_fallbacks,
        graph_routed_groups=graph_routed_groups,
        graph_waypoint_segments=graph_waypoint_segments,
        collision_offset_routes=collision_offset_routes,
        displaced_demand_endpoints=displaced_demand_endpoints,
        compact_lumen_territory_exceptions=
            compact_lumen_territory_exceptions,
        compact_lumen_subvoxel_routes=compact_lumen_subvoxel_routes,
        weighted_junction_routes=weighted_junction_routes,
        minimum_spacing_junction_routes=minimum_spacing_junction_routes,
        local_demand_outlets=local_demand_outlets,
        max_collision_offset_cm=max_collision_offset_cm,
        max_demand_endpoint_offset_cm=max_demand_endpoint_offset_cm,
        territory_projected_demand_endpoints=territory_projected_demand_endpoints,
        max_territory_projection_cm=max_territory_projection_cm,
        target_points_cm=outlet_points_cm,
        target_order=target_order,
        target_offsets=target_offsets,
        group_counts=group_counts,
        terminal_capacities=terminal_capacities,
        total_terminal_capacity=sum(Int128(capacity) for capacity in terminal_capacities),
        capacity_spare=sum(Int128(capacity) for capacity in terminal_capacities) -
            size(target_points_cm, 1),
        capacity_reassigned_targets=assignment.nearest_reassignments,
        assignment_candidate_count=assignment.candidate_count,
        assignment_proposals=assignment.proposals,
        max_assignment_distance_cm=assignment.max_assignment_distance_cm,
        territory_terminal_points_cm=territory_terminal_points_cm,
        territory_terminal_grid=territory_terminal_grid,
        routing_graph=routing_graph,
        routing_workspace_ref=routing_workspace_ref,
        compact_obstacle_radii_cm=copy(compact_obstacle_field.radii_cm),
        maximum_demand_endpoint_offset_cm=
            maximum_demand_endpoint_offset_cm,
    )
end

function _build_streamed_subdivision_chunk(origin::SVector{3, Float64},
                                           direction::SVector{3, Float64},
                                           parent_diameter_cm::Float64;
                                           target_diameter_cm::Float64,
                                           gamma::Float64=3.0,
                                           branch_half_angle=nothing,
                                           ld_ratio::Float64=12.0,
                                           clip_below_diameter_cm::Float64=0.0,
                                           clip_orientation_attempts::Int=8,
                                           domain::Union{Nothing, VoxelShellDomain}=nothing,
                                           rng::Random.AbstractRNG=Random.default_rng())
    clip_orientation_attempts >= 1 || error("clip_orientation_attempts must be at least 1")
    positions = SVector{3, Float64}[origin]
    parent = Int[0]
    children = Vector{Int}[Int[]]
    creation_diameter = Float64[0.0]
    clipped = Ref(0)
    shortened = Ref(0)
    steered = Ref(0)
    resolved_half_angle = _resolve_branch_half_angle(branch_half_angle, gamma)

    function append_children!(node::Int, levels_remaining::Int, dir::SVector{3, Float64})
        levels_remaining <= 0 && return nothing
        child_d_cm = target_diameter_cm * 2.0^((levels_remaining - 1) / gamma)

        apply_clip = domain !== nothing &&
            (clip_below_diameter_cm <= 0.0 || child_d_cm < clip_below_diameter_cm)

        t = tan(resolved_half_angle)
        seg_len = child_d_cm * ld_ratio
        node_origin = positions[node]

        dir1 = SVector(0.0, 0.0, 0.0)
        dir2 = SVector(0.0, 0.0, 0.0)
        length1 = 0.0
        length2 = 0.0
        best_min_length = -Inf
        best_total_length = -Inf
        selected_axis = dir
        max_attempts = apply_clip ? clip_orientation_attempts : 1
        axes = SVector{3, Float64}[dir]
        axis_index = 1
        full_length_pair = false
        while axis_index <= length(axes)
            axis = axes[axis_index]
            u, v = _perp_pair(axis)
            for _ in 1:max_attempts
                theta = rand(rng) * 2π
                perp = cos(theta) * u + sin(theta) * v
                c1 = LinearAlgebra.normalize(axis + t * perp)
                c2 = LinearAlgebra.normalize(axis - t * perp)
                candidate_length1 = apply_clip ?
                    _max_legal_segment_prefix_cm(domain, node_origin, c1, seg_len) : seg_len
                candidate_length2 = apply_clip ?
                    _max_legal_segment_prefix_cm(domain, node_origin, c2, seg_len) : seg_len
                candidate_min = min(candidate_length1, candidate_length2)
                candidate_total = candidate_length1 + candidate_length2
                if candidate_min > best_min_length + 1.0e-12 ||
                        (abs(candidate_min - best_min_length) <= 1.0e-12 &&
                         candidate_total > best_total_length)
                    best_min_length = candidate_min
                    best_total_length = candidate_total
                    selected_axis = axis
                    dir1, dir2 = c1, c2
                    length1, length2 = candidate_length1, candidate_length2
                end
                if candidate_min >= seg_len * (1.0 - 1.0e-12)
                    full_length_pair = true
                    break
                end
            end
            full_length_pair && break
            if apply_clip && length(axes) == 1
                append!(axes, Iterators.drop(
                    _subdivision_axis_candidates(domain, node_origin, dir, seg_len), 1))
            end
            axis_index += 1
        end
        apply_clip &&
            dot(LinearAlgebra.normalize(dir), selected_axis) < 1.0 - 1.0e-9 &&
            (steered[] += 1)

        for (child_dir, child_length) in ((dir1, length1), (dir2, length2))
            if child_length <= DEGENERATE_SEGMENT_LENGTH_CM
                clipped[] += 1
                continue
            end
            apply_clip && child_length < seg_len * (1.0 - 1.0e-9) &&
                (shortened[] += 1)
            new_pos = node_origin + child_length * child_dir
            apply_clip && !_segment_stays_in_domain(domain, node_origin, new_pos) &&
                error("Boundary-constrained streamed subdivision produced an out-of-domain segment")
            push!(positions, new_pos)
            child = length(positions)
            push!(parent, node)
            push!(children, Int[])
            push!(creation_diameter, child_d_cm)
            push!(children[node], child)
            append_children!(child, levels_remaining - 1, child_dir)
        end
        return nothing
    end

    levels = murray_binary_subdivision_levels(parent_diameter_cm, target_diameter_cm; gamma=gamma)
    append_children!(1, levels, direction)
    counts = ones(Int, length(positions))
    for node in length(positions):-1:1
        counts[node] = isempty(children[node]) ? 1 : sum(counts[c] for c in children[node])
    end
    return (
        positions=positions,
        parent=parent,
        children=children,
        creation_diameter=creation_diameter,
        counts=counts,
        clipped=clipped[],
        shortened=shortened[],
        steered=steered[],
    )
end

function _streamed_subdivision_plan(tree::GrowthTree;
                                    target_diameter_cm::Float64,
                                    gamma::Float64=3.0,
                                    proximal_gamma::Float64=gamma,
                                    transition_diameter_cm::Float64=Inf,
                                    branch_half_angle=nothing,
                                    ld_ratio::Float64=12.0,
                                    clip_below_diameter_cm::Float64=0.0,
                                    clip_orientation_attempts::Int=8,
                                    skip_xcat::Bool=false,
                                    domain::Union{Nothing, VoxelShellDomain}=nothing,
                                    target_points_cm::Union{Nothing, Matrix{Float64}}=nothing,
                                    routing_graph::Union{Nothing, DomainGraph}=nothing,
                                    maximum_nearest_reassignments::Int=typemax(Int),
                                    maximum_demand_endpoint_offset_cm::Float64=Inf)
    clip_orientation_attempts >= 1 || error("clip_orientation_attempts must be at least 1")
    target_points_cm !== nothing &&
        return _demand_conditioned_subdivision_plan(tree;
            target_diameter_cm=target_diameter_cm,
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm,
            target_points_cm=target_points_cm,
            skip_xcat=skip_xcat,
            domain=domain,
            routing_graph=routing_graph,
            maximum_nearest_reassignments=maximum_nearest_reassignments,
            maximum_demand_endpoint_offset_cm=
                maximum_demand_endpoint_offset_cm)
    terminals = _stream_subdivision_terminals(tree; skip_xcat=skip_xcat)
    terminal_counts = Dict{Int, Int}()
    terminal_parent_diameter_cm = Dict{Int, Float64}()
    terminal_generated_segments = Dict{Int, Int}()
    total_generated = 0
    total_clipped = 0
    total_shortened = 0
    total_steered = 0
    total_leaf_terminals = 0
    rng = _stable_tree_rng(tree, "streamed-subdivision-plan")

    for tip_v in terminals
        seg = tree.incoming_segment[tip_v]
        seg == 0 && continue
        d_cm = tree.segment_diameter_cm[seg]
        terminal_parent_diameter_cm[tip_v] = d_cm
        leaves = 1
        generated = 0
        clipped = 0
        shortened = 0
        steered = 0
        if d_cm > target_diameter_cm
            pv = tree.parent_vertex[tip_v]
            dir = tree.vertices[tip_v] - tree.vertices[pv]
            len = norm(dir)
            if len >= 1e-12
                chunk = _build_streamed_subdivision_chunk(tree.vertices[tip_v], dir / len, d_cm;
                    target_diameter_cm=target_diameter_cm,
                    gamma=gamma,
                    branch_half_angle=branch_half_angle,
                    ld_ratio=ld_ratio,
                    clip_below_diameter_cm=clip_below_diameter_cm,
                    clip_orientation_attempts=clip_orientation_attempts,
                    domain=domain,
                    rng=rng)
                leaves = chunk.counts[1]
                generated = length(chunk.positions) - 1
                clipped = chunk.clipped
                shortened = chunk.shortened
                steered = chunk.steered
            end
        end
        terminal_counts[tip_v] = leaves
        terminal_generated_segments[tip_v] = generated
        total_leaf_terminals += leaves
        total_generated += generated
        total_clipped += clipped
        total_shortened += shortened
        total_steered += steered
    end

    return (
        mode=:symmetric_murray,
        terminals=terminals,
        terminal_counts=terminal_counts,
        terminal_parent_diameter_cm=terminal_parent_diameter_cm,
        terminal_generated_segments=terminal_generated_segments,
        generated_segments=total_generated,
        leaf_terminals=total_leaf_terminals,
        clipped_branches=total_clipped,
        shortened_branches=total_shortened,
        steered_branches=total_steered,
        legal_target_fallbacks=0,
        graph_routed_groups=0,
        graph_waypoint_segments=0,
        collision_offset_routes=0,
        displaced_demand_endpoints=0,
        compact_lumen_territory_exceptions=0,
        compact_lumen_subvoxel_routes=0,
        weighted_junction_routes=0,
        minimum_spacing_junction_routes=0,
        local_demand_outlets=0,
        max_collision_offset_cm=0.0,
        max_demand_endpoint_offset_cm=0.0,
        territory_projected_demand_endpoints=0,
        max_territory_projection_cm=0.0,
        terminal_capacities=Int[],
        total_terminal_capacity=0,
        capacity_spare=0,
        capacity_reassigned_targets=0,
        assignment_candidate_count=0,
        assignment_proposals=0,
        max_assignment_distance_cm=0.0,
        maximum_demand_endpoint_offset_cm=
            maximum_demand_endpoint_offset_cm,
    )
end

function _apply_streamed_subdivision_murray!(tree::GrowthTree, plan;
                                             target_diameter_cm::Float64,
                                             gamma::Float64=3.0,
                                             proximal_gamma::Float64=gamma,
                                             transition_diameter_cm::Float64=Inf)
    fill!(tree.subtree_terminal_count, 0)
    visited = falses(length(tree.vertices))
    order = Int[]
    sizehint!(order, length(tree.vertices))
    roots = [v for v in eachindex(tree.vertices) if tree.parent_vertex[v] == 0]
    for root in roots
        stack = Tuple{Int, Bool}[(root, false)]
        while !isempty(stack)
            v, processed = pop!(stack)
            if processed
                push!(order, v)
                continue
            end
            visited[v] && continue
            visited[v] = true
            push!(stack, (v, true))
            for c in tree.children[v]
                visited[c] || push!(stack, (c, false))
            end
        end
    end

    for v in order
        if isempty(tree.children[v])
            tree.subtree_terminal_count[v] = get(plan.terminal_counts, v, 1)
        else
            tree.subtree_terminal_count[v] = sum(tree.subtree_terminal_count[c] for c in tree.children[v])
        end
        seg = tree.incoming_segment[v]
        if seg != 0
            n = tree.subtree_terminal_count[v]
            murray_d = murray_diameter_from_terminals(n, target_diameter_cm;
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=transition_diameter_cm)
            tree.is_xcat[seg] || (tree.segment_diameter_cm[seg] = murray_d)
        end
    end

    tree.terminal_diameter_cm = target_diameter_cm
    return tree
end

"""
    prepare_streamed_terminal_subdivision!(tree; target_diameter_cm, ...)

Compute a memory-bounded plan for post-growth terminal subdivision and update
the compact tree's Murray counts/diameters as if the explicit subdivision had
been materialized. The generated terminal subtrees are not kept in memory; they
are rebuilt one terminal at a time by `write_streamed_subdivided_arterial_csv`.
"""
function prepare_streamed_terminal_subdivision!(tree::GrowthTree;
                                                target_diameter_cm::Float64,
                                                gamma::Float64=3.0,
                                                proximal_gamma::Float64=gamma,
                                                transition_diameter_cm::Float64=Inf,
                                                branch_half_angle=nothing,
                                                ld_ratio::Float64=12.0,
                                                clip_below_diameter_cm::Float64=0.0,
                                                clip_orientation_attempts::Int=8,
                                                skip_xcat::Bool=false,
                                                domain::Union{Nothing, VoxelShellDomain}=nothing,
                                                target_points_cm::Union{Nothing, Matrix{Float64}}=nothing,
                                                routing_graph::Union{Nothing, DomainGraph}=nothing,
                                                maximum_nearest_reassignments::Int=typemax(Int),
                                                maximum_demand_endpoint_offset_cm::Float64=Inf)
    clip_orientation_attempts >= 1 || error("clip_orientation_attempts must be at least 1")
    if target_diameter_cm >= tree.terminal_diameter_cm
        target_points_cm === nothing || error(
            "target_points_cm cannot be represented when target_diameter_cm " *
            "($(target_diameter_cm) cm) is not smaller than the compact-tree " *
            "terminal diameter ($(tree.terminal_diameter_cm) cm); demand-conditioned " *
            "subdivision must refine the compact terminals")
        plan = _streamed_subdivision_plan(tree;
            target_diameter_cm=target_diameter_cm,
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm,
            branch_half_angle=branch_half_angle,
            ld_ratio=ld_ratio,
            clip_below_diameter_cm=clip_below_diameter_cm,
            clip_orientation_attempts=clip_orientation_attempts,
            skip_xcat=skip_xcat,
            domain=domain)
        return merge(plan, (mode=:none,))
    end
    plan = _streamed_subdivision_plan(tree;
        target_diameter_cm=target_diameter_cm,
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm,
        branch_half_angle=branch_half_angle,
        ld_ratio=ld_ratio,
        clip_below_diameter_cm=clip_below_diameter_cm,
        clip_orientation_attempts=clip_orientation_attempts,
        skip_xcat=skip_xcat,
        domain=domain,
        target_points_cm=target_points_cm,
        routing_graph=routing_graph,
        maximum_nearest_reassignments=maximum_nearest_reassignments,
        maximum_demand_endpoint_offset_cm=
            maximum_demand_endpoint_offset_cm)
    compact_diameters_before = copy(tree.segment_diameter_cm)
    compact_counts_before = copy(tree.subtree_terminal_count)
    compact_terminal_diameter_before = tree.terminal_diameter_cm
    try
        _apply_streamed_subdivision_murray!(tree, plan;
            target_diameter_cm=target_diameter_cm,
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
        increased_segments = Int[]
        changed_fixed_segments = Int[]
        for segment in eachindex(tree.segment_diameter_cm)
            before = compact_diameters_before[segment]
            tolerance = 64.0 * eps(Float64) * max(before, 1.0)
            if tree.is_xcat[segment]
                abs(tree.segment_diameter_cm[segment] - before) <= tolerance ||
                    push!(changed_fixed_segments, segment)
            elseif tree.segment_diameter_cm[segment] > before + tolerance
                push!(increased_segments, segment)
            end
        end
        isempty(changed_fixed_segments) || error(
            "Post-subdivision Murray recomputation changed $(length(changed_fixed_segments)) " *
            "fixed XCAT segment diameter(s); first segment ids: " *
            "$(first(changed_fixed_segments, min(10, length(changed_fixed_segments))))")
        isempty(increased_segments) || error(
            "Post-subdivision Murray recomputation enlarged $(length(increased_segments)) " *
            "compact grown segment(s) beyond their construction diameters; first " *
            "segment ids: $(first(increased_segments, min(10, length(increased_segments)))). " *
            "The routed scaffold did not reserve enough final-demand capacity.")
        assert_tree_topology!(tree)
        assert_fixed_segment_capacity!(tree;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
    catch
        tree.segment_diameter_cm .= compact_diameters_before
        tree.subtree_terminal_count .= compact_counts_before
        tree.terminal_diameter_cm = compact_terminal_diameter_before
        rethrow()
    end
    println("[stream-subdivide-plan] $(tree.name): mode=$(plan.mode) $(length(plan.terminals)) terminals -> $(plan.leaf_terminals) leaves, $(plan.generated_segments) generated segments ($(plan.steered_branches) boundary-steered, $(plan.shortened_branches) boundary-shortened, $(plan.clipped_branches) unplaceable, $(plan.legal_target_fallbacks) centroid-nearest legal-target fallbacks, $(plan.graph_routed_groups) graph-routed groups, $(plan.graph_waypoint_segments) graph waypoint segments, $(plan.local_demand_outlets) co-located demand outlets, $(plan.weighted_junction_routes) Murray-weighted junctions, $(plan.minimum_spacing_junction_routes) minimum-spacing junctions, $(plan.collision_offset_routes) subvoxel collision offsets, $(plan.displaced_demand_endpoints) collision-displaced demand endpoints, $(plan.compact_lumen_territory_exceptions) compact-lumen territory exceptions, $(plan.compact_lumen_subvoxel_routes) compact-lumen local subvoxel routes, $(plan.territory_projected_demand_endpoints) minimum-displacement territory projections, $(plan.capacity_reassigned_targets) quota-reassigned demands, capacity spare $(plan.capacity_spare), assignment k=$(plan.assignment_candidate_count), max assignment distance $(round(plan.max_assignment_distance_cm * 10; digits=6)) mm, max collision offset $(round(plan.max_collision_offset_cm * 10; digits=4)) mm, max territory projection $(round(plan.max_territory_projection_cm * 10; digits=6)) mm)")
    flush(stdout)
    return plan
end

function _write_csv_segment_row(io, branch::String, segment_id::Int, parent_segment_id::Int,
                                a::SVector{3, Float64}, b::SVector{3, Float64},
                                diameter_cm::Float64, label::AbstractString)
    length_cm = norm(b - a)
    @printf(io,
        "%s,%d,%d,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.6f,%s\n",
        _csv_text(branch), segment_id, parent_segment_id,
        a[1], a[2], a[3],
        b[1], b[2], b[3],
        (a[1] + b[1]) / 2,
        (a[2] + b[2]) / 2,
        (a[3] + b[3]) / 2,
        10.0 * length_cm,
        1.0e4 * diameter_cm,
        _csv_text(label))
end

function _write_segment_chain!(io, branch::String, next_segment_id::Base.RefValue{Int},
                               row_count::Base.RefValue{Int}, parent_segment_id::Int,
                               a::SVector{3, Float64}, b::SVector{3, Float64},
                               diameter_cm::Float64, label::AbstractString;
                               max_ld_ratio::Float64=0.0,
                               chunk_rows::Int=1_000_000,
                               progress_prefix::AbstractString="")
    length_cm = norm(b - a)
    pieces = 1
    if max_ld_ratio > 0.0 && diameter_cm > 0.0 && length_cm > 0.0
        pieces = max(1, Int(ceil((length_cm / diameter_cm) / max_ld_ratio)))
    end
    parent = parent_segment_id
    last_id = parent_segment_id
    prev = a
    for k in 1:pieces
        t = k / pieces
        point = (1.0 - t) * a + t * b
        next_segment_id[] += 1
        sid = next_segment_id[]
        _write_csv_segment_row(io, branch, sid, parent, prev, point, diameter_cm, label)
        row_count[] += 1
        if chunk_rows > 0 && row_count[] % chunk_rows == 0
            flush(io)
            !isempty(progress_prefix) &&
                println("$(progress_prefix) rows=$(row_count[]) last_segment_id=$(sid)")
            flush(stdout)
        end
        parent = sid
        last_id = sid
        prev = point
    end
    return last_id
end

function _write_streamed_generated_chunks!(io, branch::String, tree::GrowthTree, plan,
                                           original_to_output_last::Vector{Int},
                                           next_segment_id::Base.RefValue{Int},
                                           row_count::Base.RefValue{Int};
                                           target_diameter_cm::Float64,
                                           gamma::Float64=3.0,
                                           proximal_gamma::Float64=gamma,
                                           transition_diameter_cm::Float64=Inf,
                                           branch_half_angle=nothing,
                                           ld_ratio::Float64=12.0,
                                           max_ld_ratio::Float64=0.0,
                                           clip_below_diameter_cm::Float64=0.0,
                                           clip_orientation_attempts::Int=8,
                                           skip_xcat::Bool=false,
                                           domain::Union{Nothing, VoxelShellDomain}=nothing,
                                           chunk_rows::Int=1_000_000,
                                           progress_prefix::AbstractString="")
    rng = _stable_tree_rng(tree, "streamed-subdivision-plan")
    compact_obstacle_field = nothing
    if plan.mode == :demand_conditioned
        reserved_radii_cm = plan.compact_obstacle_radii_cm
        length(reserved_radii_cm) == length(tree.segment_start) ||
            error("Demand subdivision plan obstacle radii no longer match the compact tree")
        enlarged_segments = Int[]
        changed_fixed_segments = Int[]
        for segment in eachindex(tree.segment_start)
            final_radius_cm = 0.5 * tree.segment_diameter_cm[segment]
            tolerance = 64.0 * eps(Float64) * max(reserved_radii_cm[segment], 1.0)
            if tree.is_xcat[segment]
                abs(final_radius_cm - reserved_radii_cm[segment]) <= tolerance ||
                    push!(changed_fixed_segments, segment)
            elseif final_radius_cm > reserved_radii_cm[segment] + tolerance
                push!(enlarged_segments, segment)
            end
        end
        isempty(changed_fixed_segments) || error(
            "Fixed XCAT scaffold radii changed after demand subdivision planning; " *
            "first segment ids: " *
            "$(first(changed_fixed_segments, min(10, length(changed_fixed_segments))))")
        isempty(enlarged_segments) || error(
            "Compact scaffold enlarged beyond the radii reserved by the demand " *
            "subdivision plan; first segment ids: " *
            "$(first(enlarged_segments, min(10, length(enlarged_segments))))")
        # Replay against the construction capsules. Final Murray radii may be
        # smaller, so this preserves deterministic geometry conservatively.
        compact_obstacle_field = _demand_compact_obstacle_field(tree;
            radii_cm=reserved_radii_cm)
    end
    written_generated = 0
    written_rows_before = row_count[]
    for (terminal_position, tip_v) in enumerate(plan.terminals)
        seg = tree.incoming_segment[tip_v]
        seg == 0 && continue
        skip_xcat && tree.is_xcat[seg] && continue
        chunk = if plan.mode == :demand_conditioned
            lo = plan.target_offsets[terminal_position] + 1
            hi = plan.target_offsets[terminal_position + 1]
            _build_demand_conditioned_subdivision_chunk(
                tree.vertices[tip_v], plan.target_points_cm,
                @view(plan.target_order[lo:hi]);
                domain=domain,
                routing_graph=plan.routing_graph,
                routing_workspace_ref=plan.routing_workspace_ref,
                territory_owner=terminal_position,
                territory_terminal_points_cm=plan.territory_terminal_points_cm,
                territory_terminal_grid=plan.territory_terminal_grid,
                compact_obstacle_field=compact_obstacle_field,
                compact_tip_vertex=tip_v,
                target_diameter_cm=target_diameter_cm,
                gamma=gamma,
                maximum_demand_endpoint_offset_cm=
                    plan.maximum_demand_endpoint_offset_cm)
        else
            d_cm = get(plan.terminal_parent_diameter_cm, tip_v, tree.segment_diameter_cm[seg])
            d_cm <= target_diameter_cm && continue
            pv = tree.parent_vertex[tip_v]
            dir = tree.vertices[tip_v] - tree.vertices[pv]
            len = norm(dir)
            len < 1e-12 && continue
            _build_streamed_subdivision_chunk(tree.vertices[tip_v], dir / len, d_cm;
                target_diameter_cm=target_diameter_cm,
                gamma=gamma,
                branch_half_angle=branch_half_angle,
                ld_ratio=ld_ratio,
                clip_below_diameter_cm=clip_below_diameter_cm,
                clip_orientation_attempts=clip_orientation_attempts,
                domain=domain,
                rng=rng)
        end
        generated_in_chunk = length(chunk.positions) - 1
        expected_in_chunk = get(plan.terminal_generated_segments, tip_v, -1)
        generated_in_chunk == expected_in_chunk || error(
            "Streamed subdivision replay changed terminal $(tip_v) from " *
            "$(expected_in_chunk) planned segments to $(generated_in_chunk)")
        local_to_output_last = zeros(Int, length(chunk.positions))
        local_to_output_last[1] = original_to_output_last[seg]
        for node in 2:length(chunk.positions)
            parent_node = chunk.parent[node]
            parent_output = local_to_output_last[parent_node]
            leaves = chunk.counts[node]
            diameter_cm = murray_diameter_from_terminals(leaves, target_diameter_cm;
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=transition_diameter_cm)
            last_id = _write_segment_chain!(io, branch, next_segment_id, row_count,
                parent_output, chunk.positions[parent_node], chunk.positions[node],
                diameter_cm, "subdivided";
                max_ld_ratio=max_ld_ratio,
                chunk_rows=chunk_rows,
                progress_prefix=progress_prefix)
            local_to_output_last[node] = last_id
            written_generated += 1
        end
    end
    expected = plan.generated_segments
    written_generated == expected || error(
        "Streamed subdivision replay wrote $(written_generated) generated " *
        "segments, but the accepted plan contains $(expected)")
    return (logical_generated_segments=written_generated,
            physical_generated_rows=row_count[] - written_rows_before)
end

function _arterial_segment_topological_order(tree::GrowthTree;
                                             include_fixed_arteries::Bool=true,
                                             include_grown::Bool=true)
    parent_ids = _segment_parent_ids(tree)
    children = [Int[] for _ in eachindex(tree.segment_start)]
    roots = Int[]
    arterial = falses(length(tree.segment_start))
    for segment in eachindex(tree.segment_start)
        arterial[segment] = _is_arterial_segment(tree, segment;
            include_fixed_arteries=include_fixed_arteries,
            include_grown=include_grown)
    end
    for segment in eachindex(tree.segment_start)
        arterial[segment] || continue
        parent = parent_ids[segment]
        if parent > 0 && arterial[parent]
            push!(children[parent], segment)
        else
            push!(roots, segment)
        end
    end
    order = Int[]
    sizehint!(order, count(arterial))
    queue = copy(roots)
    head = 1
    while head <= length(queue)
        segment = queue[head]
        head += 1
        push!(order, segment)
        append!(queue, children[segment])
    end
    length(order) == count(arterial) ||
        error("Cannot topologically order arterial segments; the parent graph is cyclic or inconsistent")
    return order, parent_ids
end

"""
    write_streamed_subdivided_arterial_csv(path, branch, compact_tree, source_trees, source_segment_offsets, plans; ...)

Write a flow-ready arterial CSV for very large post-growth subdivisions without
materializing the subdivided tree. `compact_tree` is the merged tree after
`prepare_streamed_terminal_subdivision!` updated each source tree's final
Murray counts/diameters. `source_segment_offsets` map each source tree's local
segment ids into the compact merged tree.
"""
function write_streamed_subdivided_arterial_csv(path::AbstractString, branch::String,
                                                compact_tree::GrowthTree,
                                                source_trees::AbstractVector{GrowthTree},
                                                source_segment_offsets::AbstractVector{Int},
                                                plans::AbstractVector;
                                                target_diameter_cm::Float64,
                                                gamma::Float64=3.0,
                                                proximal_gamma::Float64=gamma,
                                                transition_diameter_cm::Float64=Inf,
                                                branch_half_angle=nothing,
                                                ld_ratio::Float64=12.0,
                                                max_ld_ratio::Float64=0.0,
                                                clip_below_diameter_cm::Float64=0.0,
                                                clip_orientation_attempts::Int=8,
                                                skip_xcat::Bool=false,
                                                domain::Union{Nothing, VoxelShellDomain}=nothing,
                                                include_fixed_arteries::Bool=true,
                                                include_grown::Bool=true,
                                                chunk_rows::Int=1_000_000)
    length(source_trees) == length(source_segment_offsets) == length(plans) ||
        error("source_trees, source_segment_offsets, and plans must have equal length")

    segment_order, parent_ids = _arterial_segment_topological_order(compact_tree;
        include_fixed_arteries=include_fixed_arteries,
        include_grown=include_grown)
    original_to_output_last = zeros(Int, length(compact_tree.segment_start))
    next_segment_id = Ref(0)
    row_count = Ref(0)
    logical_generated = 0
    physical_generated_rows = 0

    open(path, "w") do io
        println(io, "branch,segment_id,parent_segment_id,x1_cm,y1_cm,z1_cm,x2_cm,y2_cm,z2_cm,xmid_cm,ymid_cm,zmid_cm,length_mm,diameter_um,label")
        for s in segment_order
            parent = parent_ids[s]
            if parent > 0 && !_is_arterial_segment(compact_tree, parent;
                    include_fixed_arteries=include_fixed_arteries,
                    include_grown=include_grown)
                parent = 0
            end
            parent_output = parent > 0 ? original_to_output_last[parent] : 0
            a = compact_tree.vertices[compact_tree.segment_start[s]]
            b = compact_tree.vertices[compact_tree.segment_end[s]]
            original_to_output_last[s] = _write_segment_chain!(io, branch, next_segment_id,
                row_count, parent_output, a, b, compact_tree.segment_diameter_cm[s],
                compact_tree.segment_label[s];
                max_ld_ratio=max_ld_ratio,
                chunk_rows=chunk_rows,
                progress_prefix="[stream-export compact]")
        end

        for (tree, offset, plan) in zip(source_trees, source_segment_offsets, plans)
            local_original_to_output_last = zeros(Int, length(tree.segment_start))
            for s in eachindex(tree.segment_start)
                global_s = offset + s
                global_s <= length(original_to_output_last) || continue
                local_original_to_output_last[s] = original_to_output_last[global_s]
            end
            stats = _write_streamed_generated_chunks!(io, branch, tree, plan,
                local_original_to_output_last, next_segment_id, row_count;
                target_diameter_cm=target_diameter_cm,
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=transition_diameter_cm,
                branch_half_angle=branch_half_angle,
                ld_ratio=ld_ratio,
                max_ld_ratio=max_ld_ratio,
                clip_below_diameter_cm=clip_below_diameter_cm,
                clip_orientation_attempts=clip_orientation_attempts,
                skip_xcat=skip_xcat,
                domain=domain,
                chunk_rows=chunk_rows,
                progress_prefix="[stream-export $(tree.name)]")
            logical_generated += stats.logical_generated_segments
            physical_generated_rows += stats.physical_generated_rows
            flush(io)
            println("[stream-export] $(tree.name): logical_generated=$(stats.logical_generated_segments) physical_rows=$(stats.physical_generated_rows)")
            flush(stdout)
        end
    end

    println("[stream-export] wrote $(row_count[]) arterial rows to $(path) ($(logical_generated) generated logical subdivision segments, $(physical_generated_rows) generated physical rows after L/D splitting)")
    flush(stdout)
    return (
        path=path,
        rows=row_count[],
        max_segment_id=next_segment_id[],
        logical_generated_segments=logical_generated,
        physical_generated_rows=physical_generated_rows,
    )
end

function write_flow_topology_audit_csv(path::AbstractString, branch::String, tree::GrowthTree;
                                       arterial_only::Bool=true,
                                       min_diameter_um::Float64=0.0,
                                       viscosity_poise::Float64=DEFAULT_BLOOD_VISCOSITY_POISE)
    metrics = _tree_topology_metrics(tree;
        arterial_only=arterial_only,
        viscosity_poise=viscosity_poise)
    min_diameter_cm = max(0.0, min_diameter_um / 1.0e4)
    open(path, "w") do io
        println(io, "branch,segment_id,parent_segment_id,start_vertex,end_vertex,root_vertex,role,label,is_xcat,generation,branchpoint_generation,strahler_order,child_segments,subtree_terminals,length_mm,diameter_um,length_to_diameter,path_length_mm,path_resistance_abs,orphan_grown_root")
        for s in eachindex(tree.segment_start)
            arterial_only && !_is_arterial_segment(tree, s) && continue
            start_v = tree.segment_start[s]
            end_v = tree.segment_end[s]
            len_cm = _segment_length_cm(tree, s)
            d_cm = tree.segment_diameter_cm[s]
            min_diameter_cm > 0.0 && !tree.is_xcat[s] && d_cm < min_diameter_cm && continue
            parent = metrics.parent_ids[s]
            role = _segment_role(tree, s)
            orphan_grown_root = !tree.is_xcat[s] && parent == 0
            println(io, join((
                _csv_text(branch),
                s,
                parent,
                start_v,
                end_v,
                metrics.root_vertex[end_v],
                role,
                _csv_text(tree.segment_label[s]),
                tree.is_xcat[s],
                metrics.generation[s],
                metrics.branchpoint_generation[s],
                metrics.strahler_order[s],
                length(metrics.children_segments[end_v]),
                tree.subtree_terminal_count[end_v],
                10.0 * len_cm,
                1.0e4 * d_cm,
                d_cm > 0 ? len_cm / d_cm : Inf,
                10.0 * metrics.path_length_cm[end_v],
                metrics.path_resistance[end_v],
                orphan_grown_root,
            ), ","))
        end
    end
    return path
end

function write_terminal_path_audit_csv(path::AbstractString, branch::String, tree::GrowthTree;
                                       arterial_only::Bool=true,
                                       max_rows::Union{Nothing, Int}=nothing,
                                       include_path_segments::Bool=true,
                                       viscosity_poise::Float64=DEFAULT_BLOOD_VISCOSITY_POISE)
    if max_rows !== nothing && max_rows <= 0
        open(path, "w") do io
            println(io, "branch,terminal_vertex,root_vertex,incoming_segment,role,label,generation,branchpoint_generation,strahler_order,path_length_mm,path_resistance_abs,min_path_diameter_um,max_path_diameter_um,path_segment_count,degree2_segment_count,max_degree2_chain_segments,path_segments")
        end
        return path
    end

    metrics = _tree_topology_metrics(tree;
        arterial_only=arterial_only,
        viscosity_poise=viscosity_poise)
    total_terminals = 0
    for v in eachindex(tree.vertices)
        isempty(metrics.children_segments[v]) || continue
        incoming = tree.incoming_segment[v]
        incoming == 0 && continue
        arterial_only && !_is_arterial_segment(tree, incoming) && continue
        total_terminals += 1
    end
    sample_stride = max_rows === nothing ? 1 :
        max(1, ceil(Int, total_terminals / max(max_rows, 1)))
    terminal_index = 0
    written = 0

    open(path, "w") do io
        println(io, "branch,terminal_vertex,root_vertex,incoming_segment,role,label,generation,branchpoint_generation,strahler_order,path_length_mm,path_resistance_abs,min_path_diameter_um,max_path_diameter_um,path_segment_count,degree2_segment_count,max_degree2_chain_segments,path_segments")
        for v in eachindex(tree.vertices)
            isempty(metrics.children_segments[v]) || continue
            incoming = tree.incoming_segment[v]
            incoming == 0 && continue
            arterial_only && !_is_arterial_segment(tree, incoming) && continue
            terminal_index += 1
            ((terminal_index - 1) % sample_stride == 0) || continue
            if max_rows !== nothing && written >= max_rows
                break
            end
            path_segments = Int[]
            min_d = Inf
            max_d = 0.0
            cursor = incoming
            while cursor != 0
                if !arterial_only || _is_arterial_segment(tree, cursor)
                    push!(path_segments, cursor)
                    d_um = 1.0e4 * tree.segment_diameter_cm[cursor]
                    min_d = min(min_d, d_um)
                    max_d = max(max_d, d_um)
                end
                cursor = metrics.parent_ids[cursor]
            end
            reverse!(path_segments)
            path_segment_count, degree2_segment_count, max_degree2_chain_segments =
                _path_chain_stats(tree, path_segments, metrics)
            println(io, join((
                _csv_text(branch),
                v,
                metrics.root_vertex[v],
                incoming,
                _segment_role(tree, incoming),
                _csv_text(tree.segment_label[incoming]),
                metrics.generation[incoming],
                metrics.branchpoint_generation[incoming],
                metrics.strahler_order[incoming],
                10.0 * metrics.path_length_cm[v],
                metrics.path_resistance[v],
                min_d,
                max_d,
                path_segment_count,
                degree2_segment_count,
                max_degree2_chain_segments,
                include_path_segments ? _csv_text(join(path_segments, ";")) : "",
            ), ","))
            written += 1
        end
    end
    return path
end

function write_root_territory_audit_csv(path::AbstractString, branch::String, tree::GrowthTree;
                                        arterial_only::Bool=true)
    metrics = _tree_topology_metrics(tree; arterial_only=arterial_only)
    roots = sort(unique(v for v in metrics.root_vertex if v > 0))
    open(path, "w") do io
        println(io, "branch,root_vertex,root_segments,segment_count,terminal_count,max_generation,max_branchpoint_generation,max_path_length_mm,max_path_resistance_abs,root_max_diameter_mm,roles")
        for root in roots
            segs = [s for s in eachindex(tree.segment_start)
                if metrics.root_vertex[tree.segment_end[s]] == root &&
                   (!arterial_only || _is_arterial_segment(tree, s))]
            isempty(segs) && continue
            terminals = [tree.segment_end[s] for s in segs if isempty(metrics.children_segments[tree.segment_end[s]])]
            roles = sort(unique(_segment_role(tree, s) for s in segs))
            root_children = metrics.children_segments[root]
            println(io, join((
                _csv_text(branch),
                root,
                _csv_text(join(root_children, ";")),
                length(segs),
                length(terminals),
                maximum(metrics.generation[s] for s in segs),
                maximum(metrics.branchpoint_generation[s] for s in segs),
                maximum(10.0 * metrics.path_length_cm[tree.segment_end[s]] for s in segs),
                maximum(metrics.path_resistance[tree.segment_end[s]] for s in segs),
                maximum(10.0 * tree.segment_diameter_cm[s] for s in segs),
                _csv_text(join(roles, ";")),
            ), ","))
        end
    end
    return path
end

function _quantile_triplet(values::Vector{Float64})
    isempty(values) && return (NaN, NaN, NaN)
    q = Statistics.quantile(copy(values), [0.25, 0.50, 0.75])
    return (q[1], q[2], q[3])
end

mutable struct DiameterOrderAccumulator
    segment_count::Int
    grown_count::Int
    fixed_artery_count::Int
    diameters_um::Vector{Float64}
    lengths_mm::Vector{Float64}
    max_length_to_diameter::Float64
    max_generation::Int
    max_branchpoint_generation::Int
    max_path_length_mm::Float64
    max_path_resistance_rel::Float64
end

DiameterOrderAccumulator() = DiameterOrderAccumulator(
    0,
    0,
    0,
    Float64[],
    Float64[],
    -Inf,
    0,
    0,
    -Inf,
    -Inf,
)

function write_diameter_order_audit_csv(path::AbstractString, branch::String, tree::GrowthTree;
                                        arterial_only::Bool=true,
                                        include_fixed_arteries::Bool=true,
                                        include_grown::Bool=true,
                                        viscosity_poise::Float64=DEFAULT_BLOOD_VISCOSITY_POISE)
    metrics = _tree_topology_metrics(tree;
        arterial_only=arterial_only,
        viscosity_poise=viscosity_poise)
    segment_filter(s::Int) = (!arterial_only || _is_arterial_segment(tree, s;
            include_fixed_arteries=include_fixed_arteries,
            include_grown=include_grown))
    accumulators = Dict{Int, DiameterOrderAccumulator}()
    for s in eachindex(tree.segment_start)
        segment_filter(s) || continue
        order = metrics.strahler_order[s]
        acc = get!(accumulators, order, DiameterOrderAccumulator())
        len_cm = _segment_length_cm(tree, s)
        d_cm = tree.segment_diameter_cm[s]
        len_mm = 10.0 * len_cm
        diameter_um = 1.0e4 * d_cm
        acc.segment_count += 1
        tree.is_xcat[s] ? (acc.fixed_artery_count += 1) : (acc.grown_count += 1)
        push!(acc.diameters_um, diameter_um)
        push!(acc.lengths_mm, len_mm)
        acc.max_length_to_diameter = max(acc.max_length_to_diameter,
            d_cm > 0.0 ? len_cm / d_cm : Inf)
        acc.max_generation = max(acc.max_generation, metrics.generation[s])
        acc.max_branchpoint_generation = max(acc.max_branchpoint_generation,
            metrics.branchpoint_generation[s])
        end_v = tree.segment_end[s]
        acc.max_path_length_mm = max(acc.max_path_length_mm,
            10.0 * metrics.path_length_cm[end_v])
        acc.max_path_resistance_rel = max(acc.max_path_resistance_rel,
            metrics.path_resistance[end_v])
    end
    orders = sort(collect(keys(accumulators)))

    open(path, "w") do io
        println(io, "branch,strahler_order,segment_count,grown_count,fixed_artery_count,min_diameter_um,p25_diameter_um,median_diameter_um,p75_diameter_um,max_diameter_um,mean_length_mm,median_length_mm,max_length_to_diameter,max_generation,max_branchpoint_generation,max_path_length_mm,max_path_resistance_abs")
        for order in orders
            acc = accumulators[order]
            p25, median_d, p75 = _quantile_triplet(acc.diameters_um)
            _, median_len, _ = _quantile_triplet(acc.lengths_mm)
            println(io, join((
                _csv_text(branch),
                order,
                acc.segment_count,
                acc.grown_count,
                acc.fixed_artery_count,
                minimum(acc.diameters_um),
                p25,
                median_d,
                p75,
                maximum(acc.diameters_um),
                sum(acc.lengths_mm) / length(acc.lengths_mm),
                median_len,
                acc.max_length_to_diameter,
                acc.max_generation,
                acc.max_branchpoint_generation,
                acc.max_path_length_mm,
                acc.max_path_resistance_rel,
            ), ","))
        end
    end
    return path
end

function _equiv_diameter_for_resistance(total_length_cm::Float64, resistance_sum::Float64;
                                        viscosity_poise::Float64=DEFAULT_BLOOD_VISCOSITY_POISE)
    (total_length_cm <= 0.0 || !isfinite(resistance_sum) || resistance_sum <= 0.0) && return 0.0
    radius_cm = (8.0 * viscosity_poise * total_length_cm / (pi * resistance_sum))^(0.25)
    return 2.0 * radius_cm
end

"""
    write_hemodynamic_tree_csv(path, branch, tree; ...)

Write a resistance-preserving, optionally degree-2-collapsed representation of
the supplied in-memory `GrowthTree`. The function does not know about rows
materialized later by the streamed subdivision exporter. Consequently, in the
extreme right-leg workflow this file is a compact routed-scaffold diagnostic;
the full arterial segment CSV is the authoritative complete FlowSim geometry.
"""
function write_hemodynamic_tree_csv(path::AbstractString, branch::String, tree::GrowthTree;
                                    min_explicit_diameter_um::Float64=50.0,
                                    include_fixed_arteries::Bool=true,
                                    include_grown::Bool=true,
                                    collapse_degree2::Bool=true,
                                    add_virtual_inlets::Bool=true,
                                    viscosity_poise::Float64=DEFAULT_BLOOD_VISCOSITY_POISE,
                                    blood_density_g_per_cm3::Float64=DEFAULT_BLOOD_DENSITY_G_PER_CM3,
                                    gravity_cm_per_s2::Float64=STANDARD_GRAVITY_CM_PER_S2)
    min_explicit_cm = min_explicit_diameter_um / 1.0e4
    metrics = _tree_topology_metrics(tree;
        arterial_only=true,
        viscosity_poise=viscosity_poise)
    child_segments = metrics.children_segments
    exportable(s::Int) = _is_arterial_segment(tree, s;
            include_fixed_arteries=include_fixed_arteries,
            include_grown=include_grown) &&
        (tree.is_xcat[s] || tree.segment_diameter_cm[s] >= min_explicit_cm)

    flow_id = 0
    rows = Vector{NamedTuple}()

    function add_virtual_inlet(root::Int, child_ids::Vector{Int})
        flow_id += 1
        this_id = flow_id
        max_d = maximum(tree.segment_diameter_cm[s] for s in child_ids)
        total_terms = sum(tree.subtree_terminal_count[tree.segment_end[s]] for s in child_ids)
        push!(rows, (
            flow_segment_id=this_id,
            parent_flow_segment_id=0,
            source_segment_ids="virtual_inlet_root$(root)",
            start_vertex=root,
            end_vertex=root,
            x1=tree.vertices[root][1],
            y1=tree.vertices[root][2],
            z1=tree.vertices[root][3],
            x2=tree.vertices[root][1],
            y2=tree.vertices[root][2],
            z2=tree.vertices[root][3],
            path_length_mm=0.0,
            chord_length_mm=0.0,
            tortuosity=1.0,
            equiv_diameter_um=1.0e4 * max_d,
            min_source_diameter_um=1.0e4 * max_d,
            max_source_diameter_um=1.0e4 * max_d,
            resistance_abs=0.0,
            delta_z_cm=0.0,
            gravity_head_mmHg=0.0,
            generation=0,
            strahler_order=isempty(child_ids) ? 1 : maximum(metrics.strahler_order[s] for s in child_ids),
            subtree_terminals=total_terms,
            exported_child_count=length(child_ids),
            pruned_child_count=0,
            terminal_bed=false,
            xcat_segment_count=0,
            grown_segment_count=0,
            labels="virtual_inlet",
        ))
        return this_id
    end

    function emit_chain(first_seg::Int, parent_flow_id::Int, flow_generation::Int)
        exportable(first_seg) || return
        source_ids = Int[]
        labels = String[]
        start_v = tree.segment_start[first_seg]
        end_v = tree.segment_end[first_seg]
        total_len = 0.0
        resistance = 0.0
        min_d = Inf
        max_d = 0.0
        xcat_count = 0
        grown_count = 0
        orders = Int[]
        current = first_seg
        pruned_children = Int[]   # sub-threshold beds lumped at EVERY vertex along the conduit

        while true
            push!(source_ids, current)
            push!(labels, tree.segment_label[current])
            len_cm = _segment_length_cm(tree, current)
            d_cm = tree.segment_diameter_cm[current]
            total_len += len_cm
            resistance += _poiseuille_resistance(len_cm, d_cm; viscosity_poise=viscosity_poise)
            min_d = min(min_d, d_cm)
            max_d = max(max_d, d_cm)
            tree.is_xcat[current] ? (xcat_count += 1) : (grown_count += 1)
            push!(orders, metrics.strahler_order[current])
            end_v = tree.segment_end[current]

            # Lump sub-threshold (pruned) arterial children at THIS vertex into the
            # conduit — including interior vertices we collapse through — so their
            # terminals are not silently dropped from the flow accounting.
            for s in child_segments[end_v]
                (_is_arterial_segment(tree, s) && !exportable(s)) && push!(pruned_children, s)
            end

            next_children = filter(exportable, child_segments[end_v])
            if !(collapse_degree2 && length(next_children) == 1)
                break
            end
            current = only(next_children)
        end

        flow_id += 1
        this_id = flow_id
        exported_children = filter(exportable, child_segments[end_v])
        chord = norm(tree.vertices[end_v] - tree.vertices[start_v])
        equiv_d = _equiv_diameter_for_resistance(total_len, resistance; viscosity_poise=viscosity_poise)
        delta_z_cm = tree.vertices[start_v][3] - tree.vertices[end_v][3]
        gravity_head_mmHg = blood_density_g_per_cm3 * gravity_cm_per_s2 * delta_z_cm / MMHG_TO_DYN_PER_CM2
        push!(rows, (
            flow_segment_id=this_id,
            parent_flow_segment_id=parent_flow_id,
            source_segment_ids=join(source_ids, ";"),
            start_vertex=start_v,
            end_vertex=end_v,
            x1=tree.vertices[start_v][1],
            y1=tree.vertices[start_v][2],
            z1=tree.vertices[start_v][3],
            x2=tree.vertices[end_v][1],
            y2=tree.vertices[end_v][2],
            z2=tree.vertices[end_v][3],
            path_length_mm=10.0 * total_len,
            chord_length_mm=10.0 * chord,
            tortuosity=chord > 1e-12 ? total_len / chord : 1.0,
            equiv_diameter_um=1.0e4 * equiv_d,
            min_source_diameter_um=1.0e4 * min_d,
            max_source_diameter_um=1.0e4 * max_d,
            resistance_abs=resistance,
            delta_z_cm=delta_z_cm,
            gravity_head_mmHg=gravity_head_mmHg,
            generation=flow_generation,
            strahler_order=isempty(orders) ? 1 : maximum(orders),
            subtree_terminals=tree.subtree_terminal_count[tree.segment_end[first_seg]],
            exported_child_count=length(exported_children),
            pruned_child_count=length(pruned_children),
            terminal_bed=isempty(exported_children),
            xcat_segment_count=xcat_count,
            grown_segment_count=grown_count,
            labels=join(sort(unique(labels)), "|"),
        ))
        for child in exported_children
            emit_chain(child, this_id, flow_generation + 1)
        end
    end

    root_vertices = [v for v in eachindex(tree.vertices) if tree.parent_vertex[v] == 0]
    for root in root_vertices
        root_children = filter(exportable, child_segments[root])
        parent = add_virtual_inlets && !isempty(root_children) ?
            add_virtual_inlet(root, root_children) : 0
        for s in root_children
            emit_chain(s, parent, 1)
        end
    end

    open(path, "w") do io
        println(io, "branch,flow_segment_id,parent_flow_segment_id,source_segment_ids,start_vertex,end_vertex,x1_cm,y1_cm,z1_cm,x2_cm,y2_cm,z2_cm,path_length_mm,chord_length_mm,tortuosity,equiv_diameter_um,min_source_diameter_um,max_source_diameter_um,resistance_abs,delta_z_cm,gravity_head_mmHg,generation,strahler_order,subtree_terminals,exported_child_count,pruned_child_count,terminal_bed,xcat_segment_count,grown_segment_count,labels")
        for r in rows
            println(io, join((
                _csv_text(branch),
                r.flow_segment_id,
                r.parent_flow_segment_id,
                _csv_text(r.source_segment_ids),
                r.start_vertex,
                r.end_vertex,
                r.x1, r.y1, r.z1,
                r.x2, r.y2, r.z2,
                r.path_length_mm,
                r.chord_length_mm,
                r.tortuosity,
                r.equiv_diameter_um,
                r.min_source_diameter_um,
                r.max_source_diameter_um,
                r.resistance_abs,
                r.delta_z_cm,
                r.gravity_head_mmHg,
                r.generation,
                r.strahler_order,
                r.subtree_terminals,
                r.exported_child_count,
                r.pruned_child_count,
                r.terminal_bed,
                r.xcat_segment_count,
                r.grown_segment_count,
                _csv_text(r.labels),
            ), ","))
        end
    end
    return path
end

function write_terminal_bed_audit_csv(path::AbstractString, branch::String, tree::GrowthTree;
                                      bed_terminal_diameter_um::Float64=8.0,
                                      min_explicit_diameter_um::Float64=50.0,
                                      terminal_bed_length_cm::Float64=0.05,
                                      gamma::Float64=3.0,
                                      proximal_gamma::Float64=gamma,
                                      transition_diameter_cm::Float64=Inf,
                                      include_fixed_arteries::Bool=true,
                                      include_grown::Bool=true,
                                      viscosity_poise::Float64=DEFAULT_BLOOD_VISCOSITY_POISE)
    bed_terminal_diameter_um > 0.0 || error("bed_terminal_diameter_um must be positive")
    min_explicit_cm = min_explicit_diameter_um / 1.0e4
    bed_terminal_cm = bed_terminal_diameter_um / 1.0e4
    terminal_bed_length_cm > 0.0 || error("terminal_bed_length_cm must be positive")
    metrics = _tree_topology_metrics(tree;
        arterial_only=true,
        viscosity_poise=viscosity_poise)
    child_segments = metrics.children_segments
    exportable(s::Int) = _is_arterial_segment(tree, s;
            include_fixed_arteries=include_fixed_arteries,
            include_grown=include_grown) &&
        (tree.is_xcat[s] || tree.segment_diameter_cm[s] >= min_explicit_cm)

    open(path, "w") do io
        println(io, "branch,bed_id,bed_root_vertex,incoming_segment,root_vertex,x_cm,y_cm,z_cm,entry_diameter_um,bed_terminal_diameter_um,estimated_parallel_terminals,tree_subtree_terminals,pruned_child_count,explicit_min_diameter_um,terminal_bed_length_mm,single_terminal_resistance_rel,lumped_parallel_resistance_rel,path_length_mm,path_resistance_rel,generation,branchpoint_generation,strahler_order,role,label")
        bed_id = 0
        for s in eachindex(tree.segment_start)
            exportable(s) || continue
            end_v = tree.segment_end[s]
            exported_children = filter(exportable, child_segments[end_v])
            isempty(exported_children) || continue
            pruned_children = [child for child in child_segments[end_v]
                if _is_arterial_segment(tree, child) && !exportable(child)]
            entry_diameter_um = 1.0e4 * tree.segment_diameter_cm[s]
            estimated_terms = max(1, ceil(Int, murray_terminal_capacity(
                max(tree.segment_diameter_cm[s], bed_terminal_cm),
                bed_terminal_cm;
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=transition_diameter_cm)))
            subtree_terms = max(tree.subtree_terminal_count[end_v], estimated_terms)
            single_r = _poiseuille_resistance(terminal_bed_length_cm, bed_terminal_cm;
                viscosity_poise=viscosity_poise)
            lumped_r = single_r / max(subtree_terms, 1)
            p = tree.vertices[end_v]
            bed_id += 1
            println(io, join((
                _csv_text(branch),
                bed_id,
                end_v,
                s,
                metrics.root_vertex[end_v],
                p[1], p[2], p[3],
                entry_diameter_um,
                bed_terminal_diameter_um,
                estimated_terms,
                tree.subtree_terminal_count[end_v],
                length(pruned_children),
                min_explicit_diameter_um,
                10.0 * terminal_bed_length_cm,
                single_r,
                lumped_r,
                10.0 * metrics.path_length_cm[end_v],
                metrics.path_resistance[end_v],
                metrics.generation[s],
                metrics.branchpoint_generation[s],
                metrics.strahler_order[s],
                _segment_role(tree, s),
                _csv_text(tree.segment_label[s]),
            ), ","))
        end
    end
    return path
end
