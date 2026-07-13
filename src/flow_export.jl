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
    if occursin(",", text) || occursin("\"", text) || occursin("\n", text)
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
        branch, s, parent_seg_id,
        a[1], a[2], a[3],
        b[1], b[2], b[3],
        (a[1] + b[1]) / 2,
        (a[2] + b[2]) / 2,
        (a[3] + b[3]) / 2,
        10.0 * length_cm,
        1.0e4 * diameter_cm,
        tree.segment_label[s],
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

function _assign_targets_to_terminals(tree::GrowthTree, terminals::Vector{Int},
                                      target_points_cm::Matrix{Float64})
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
    owners = Vector{Int32}(undef, size(target_points_cm, 1))
    Threads.@threads for target in axes(target_points_cm, 1)
        point = SVector(target_points_cm[target, 1],
                        target_points_cm[target, 2],
                        target_points_cm[target, 3])
        owner, _ = _exact_nearest_point_index(terminal_points, grid, point)
        owner > 0 || error("Could not assign demand target $(target) to a routed terminal")
        owners[target] = Int32(owner)
    end
    counts = zeros(Int, length(terminals))
    for owner in owners
        counts[Int(owner)] += 1
    end
    empty_terminals = findall(==(0), counts)
    isempty(empty_terminals) ||
        error("Demand-conditioned subdivision left $(length(empty_terminals)) routed terminal(s) without target demand; first terminal positions: $(first(empty_terminals, min(10, length(empty_terminals))))")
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
    println("[demand-subdivide] assigned $(length(owners)) targets to $(length(terminals)) terminals; group_range=$(minimum(counts)):$(maximum(counts))")
    flush(stdout)
    return target_order, offsets, counts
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

function _split_demand_group(target_points_cm::Matrix{Float64},
                             target_indices)
    length(target_indices) >= 2 ||
        error("Demand-conditioned split requires at least two targets")
    indices = Int[target for target in target_indices]
    ranges = ntuple(axis -> begin
        values = (target_points_cm[target, axis] for target in indices)
        maximum(values) - minimum(target_points_cm[target, axis] for target in indices)
    end, 3)
    split_axis = argmax(SVector(ranges))
    sort!(indices; by=target -> (target_points_cm[target, split_axis], target))
    middle = length(indices) ÷ 2
    iseven(length(indices)) &&
        return copy(indices[1:middle]), copy(indices[(middle + 1):end])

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

    lower_small = copy(indices[1:middle])
    upper_large = copy(indices[(middle + 1):end])
    lower_large = copy(indices[1:(middle + 1)])
    upper_small = copy(indices[(middle + 2):end])
    small_first_score = partition_sse(lower_small, upper_large)
    large_first_score = partition_sse(lower_large, upper_small)
    score_tolerance = 64.0 * eps(Float64) *
        max(abs(small_first_score), abs(large_first_score), 1.0)
    return large_first_score < small_first_score - score_tolerance ?
        (lower_large, upper_small) : (lower_small, upper_large)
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

function _demand_group_junction_solution(
        upstream::SVector{3, Float64},
        target_points_cm::Matrix{Float64},
        target_indices,
        demand_diameter_cm)
    length(target_indices) >= 2 ||
        return (
            position=_demand_target_point(target_points_cm, first(target_indices)),
            used_weighted_junction=false,
            used_minimum_spacing=false,
        )
    first_group, second_group =
        _split_demand_group(target_points_cm, target_indices)
    first_position = _demand_group_position(target_points_cm, first_group)
    second_position = _demand_group_position(target_points_cm, second_group)
    parent_diameter_cm = demand_diameter_cm(length(target_indices))
    first_diameter_cm = demand_diameter_cm(length(first_group))
    second_diameter_cm = demand_diameter_cm(length(second_group))
    centroid = _demand_group_position(
        target_points_cm, Int[target for target in target_indices])
    parent_segment = Tuple{SVector{3, Float64}, SVector{3, Float64}, Float64}[
        (upstream, centroid, 0.5 * parent_diameter_cm),
    ]
    first_segment = Tuple{SVector{3, Float64}, SVector{3, Float64}, Float64}[
        (centroid, first_position, 0.5 * first_diameter_cm),
    ]
    centroid_is_resolved =
        norm(centroid - upstream) >= parent_diameter_cm * (1.0 - 1.0e-9) &&
        norm(first_position - centroid) > DEGENERATE_SEGMENT_LENGTH_CM &&
        norm(second_position - centroid) > DEGENERATE_SEGMENT_LENGTH_CM &&
        _demand_path_has_clearance(
            centroid, SVector{3, Float64}[first_position], parent_segment,
            0.5 * first_diameter_cm) &&
        _demand_path_has_clearance(
            centroid, SVector{3, Float64}[second_position], parent_segment,
            0.5 * second_diameter_cm) &&
        _demand_path_has_clearance(
            centroid, SVector{3, Float64}[second_position], first_segment,
            0.5 * second_diameter_cm)
    centroid_is_resolved && return (
        position=centroid,
        used_weighted_junction=false,
        used_minimum_spacing=false,
    )

    junction = _weighted_demand_junction(
        (upstream, first_position, second_position),
        (parent_diameter_cm^2, first_diameter_cm^2, second_diameter_cm^2))
    junction_distance_cm = norm(junction - upstream)
    junction_distance_cm >= parent_diameter_cm * (1.0 - 1.0e-9) &&
        return (
            position=junction,
            used_weighted_junction=true,
            used_minimum_spacing=false,
        )

    # The unconstrained minimum can collapse onto the upstream bifurcation.
    # Keeping successive binary junction centers one local diameter apart avoids
    # a hidden trifurcation and separates their finite-radius fusion regions.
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
        norm(direction) > DEGENERATE_SEGMENT_LENGTH_CM ||
            error("Demand-conditioned junction has no nondegenerate direction")
        direction /= norm(direction)
    end
    return (
        position=upstream + parent_diameter_cm * direction,
        used_weighted_junction=true,
        used_minimum_spacing=true,
    )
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

function _distance_segment_segment_cm(a0::SVector{3, Float64}, a1::SVector{3, Float64},
                                      b0::SVector{3, Float64}, b1::SVector{3, Float64})
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    aa = dot(u, u)
    bb = dot(u, v)
    cc = dot(v, v)
    dd = dot(u, w)
    ee = dot(v, w)
    tol = 64.0 * eps(Float64) * max(aa, cc, 1.0)
    aa <= tol && return _distance_point_segment_cm(a0, b0, b1)
    cc <= tol && return _distance_point_segment_cm(b0, a0, a1)

    denominator = aa * cc - bb * bb
    s_numerator = 0.0
    s_denominator = denominator
    t_numerator = 0.0
    t_denominator = denominator
    if denominator <= tol
        s_numerator = 0.0
        s_denominator = 1.0
        t_numerator = ee
        t_denominator = cc
    else
        s_numerator = bb * ee - cc * dd
        t_numerator = aa * ee - bb * dd
        if s_numerator < 0.0
            s_numerator = 0.0
            t_numerator = ee
            t_denominator = cc
        elseif s_numerator > s_denominator
            s_numerator = s_denominator
            t_numerator = ee + bb
            t_denominator = cc
        end
    end
    if t_numerator < 0.0
        t_numerator = 0.0
        if -dd < 0.0
            s_numerator = 0.0
        elseif -dd > aa
            s_numerator = s_denominator
        else
            s_numerator = -dd
            s_denominator = aa
        end
    elseif t_numerator > t_denominator
        t_numerator = t_denominator
        if -dd + bb < 0.0
            s_numerator = 0.0
        elseif -dd + bb > aa
            s_numerator = s_denominator
        else
            s_numerator = -dd + bb
            s_denominator = aa
        end
    end
    s = abs(s_numerator) <= tol ? 0.0 : s_numerator / s_denominator
    t = abs(t_numerator) <= tol ? 0.0 : t_numerator / t_denominator
    return norm(w + s * u - t * v)
end

function _trim_segment_from_junction(a::SVector{3, Float64}, b::SVector{3, Float64},
                                     junction::SVector{3, Float64}, trim_cm::Float64)
    a_is_junction = norm(a - junction) <= DEGENERATE_SEGMENT_LENGTH_CM
    b_is_junction = norm(b - junction) <= DEGENERATE_SEGMENT_LENGTH_CM
    (a_is_junction || b_is_junction) || return a, b, false
    near, far = a_is_junction ? (a, b) : (b, a)
    length_cm = norm(far - near)
    length_cm <= trim_cm * (1.0 + 1.0e-12) && return near, far, true
    trimmed = near + (trim_cm / length_cm) * (far - near)
    return trimmed, far, false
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
                                    candidate_radius_cm::Float64)
    forbidden_segments === nothing && return true
    previous = origin
    for point in path
        for (other_a, other_b, other_radius_cm) in forbidden_segments
            clearance_cm = candidate_radius_cm + other_radius_cm
            candidate_a, candidate_b = previous, point
            existing_a, existing_b = other_a, other_b
            junction = nothing
            for candidate_endpoint in (candidate_a, candidate_b),
                    existing_endpoint in (existing_a, existing_b)
                if norm(candidate_endpoint - existing_endpoint) <=
                        DEGENERATE_SEGMENT_LENGTH_CM
                    junction = 0.5 * (candidate_endpoint + existing_endpoint)
                    break
                end
            end
            if junction !== nothing
                candidate_a, candidate_b, candidate_inside = _trim_segment_from_junction(
                    candidate_a, candidate_b, junction, clearance_cm)
                existing_a, existing_b, existing_inside = _trim_segment_from_junction(
                    existing_a, existing_b, junction, clearance_cm)
                (candidate_inside || existing_inside) && continue
            end
            _demand_segment_aabbs_may_collide(
                candidate_a, candidate_b, existing_a, existing_b, clearance_cm) || continue
            _distance_segment_segment_cm(candidate_a, candidate_b, existing_a, existing_b) >=
                clearance_cm * (1.0 - 1.0e-9) || return false
        end
        previous = point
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

function _demand_route_workspace!(workspace_ref, graph::DomainGraph)
    workspace_ref[] === nothing &&
        (workspace_ref[] = RouteWorkspace(length(graph.points)))
    return workspace_ref[]::RouteWorkspace
end

function _demand_graph_polyline(origin::SVector{3, Float64},
                                target::SVector{3, Float64},
                                domain::VoxelShellDomain,
                                graph::DomainGraph,
                                workspace_ref;
                                forbidden_graph_nodes::Union{Nothing, AbstractSet{Int}}=nothing)
    sources = _visible_demand_graph_indices(graph, domain, origin)
    goals = _visible_demand_graph_indices(graph, domain, target)
    isempty(sources) && return nothing
    isempty(goals) && return nothing
    workspace = _demand_route_workspace!(workspace_ref, graph)
    labels = _ensure_graph_component_labels!(graph)
    for source in sources, goal in goals
        if forbidden_graph_nodes !== nothing
            source in forbidden_graph_nodes &&
                norm(graph.points[source] - origin) > DEGENERATE_SEGMENT_LENGTH_CM &&
                continue
            goal in forbidden_graph_nodes && continue
        end
        labels[source] == labels[goal] || continue
        graph_path = _shortest_path_astar!(workspace, graph, source, goal;
            turn_penalty=0.0,
            forbidden_nodes=forbidden_graph_nodes)
        isempty(graph_path) && continue
        polyline = SVector{3, Float64}[origin]
        append!(polyline, (graph.points[index] for index in graph_path))
        push!(polyline, target)
        polyline = _dedupe_path(polyline)
        all(_segment_stays_in_domain(domain, polyline[index - 1], polyline[index])
            for index in 2:length(polyline)) || continue
        return polyline[2:end]
    end
    return nothing
end

function _offset_demand_collision_path(
        origin::SVector{3, Float64},
        base_path::Vector{SVector{3, Float64}},
        domain::VoxelShellDomain,
        forbidden_positions,
        clearance_cm::Float64;
        forbidden_segments=nothing,
        candidate_radius_cm::Float64=0.5 * clearance_cm,
        diagnostics_ref=nothing)
    isempty(base_path) && return nothing
    clearance_cm > 0.0 || return nothing
    existing = forbidden_positions === nothing ? SVector{3, Float64}[] :
        SVector{3, Float64}[point for point in
            (forbidden_positions isa AbstractDict ? keys(forbidden_positions) :
             forbidden_positions)]
    target = last(base_path)
    shift_target = _demand_position_forbidden(forbidden_positions, target)
    chord = target - origin
    direction = norm(chord) > DEGENERATE_SEGMENT_LENGTH_CM ?
        chord / norm(chord) : SVector(1.0, 0.0, 0.0)
    max_offset_cm = (0.5 - 1.0e-6) * minimum(domain.spacing_cm)
    radial_samples = min(16, max(1, ceil(Int, max_offset_cm / clearance_cm)))
    radii = radial_samples == 1 ? [clearance_cm] :
        collect(range(clearance_cm, max_offset_cm; length=radial_samples))
    offset_directions = _demand_offset_directions(direction)
    rejected_degenerate = 0
    rejected_domain = 0
    rejected_segment_clearance = 0
    rejected_point_clearance = 0
    rejected_point_segment_clearance = 0

    for radius_cm in radii, offset_direction in offset_directions
        offset = radius_cm * offset_direction
        candidate = if length(base_path) == 1 && !shift_target
            midpoint = 0.5 * (origin + target) + offset
            SVector{3, Float64}[midpoint, target]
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
        if !_demand_path_has_clearance(
                origin, candidate, forbidden_segments, candidate_radius_cm)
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
            rejected_segment_clearance=rejected_segment_clearance,
            rejected_point_clearance=rejected_point_clearance,
            rejected_point_segment_clearance=rejected_point_segment_clearance,
        )
    end
    return nothing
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
                                  collision_clearance_cm::Float64=0.0)
    candidate_radius_cm = 0.5 * collision_clearance_cm
    if domain !== nothing &&
            norm(centroid - origin) <= DEGENERATE_SEGMENT_LENGTH_CM &&
            collision_clearance_cm > 0.0
        offset_result = _offset_demand_collision_path(
            origin, SVector{3, Float64}[centroid], domain,
            forbidden_positions, collision_clearance_cm;
            forbidden_segments=forbidden_segments,
            candidate_radius_cm=candidate_radius_cm)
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
            (domain === nothing || _segment_stays_in_domain(domain, origin, centroid)) &&
            _demand_path_has_clearance(origin, SVector{3, Float64}[centroid],
                forbidden_segments, candidate_radius_cm)
        return SVector{3, Float64}[centroid], false, false, 0.0, 0.0
    end
    candidates = _demand_target_candidates(target_points_cm, target_indices, centroid)
    for target in candidates
        point = _demand_target_point(target_points_cm, target)
        _demand_position_forbidden(forbidden_positions, point) && continue
        norm(point - origin) > DEGENERATE_SEGMENT_LENGTH_CM || continue
        (domain === nothing || _segment_stays_in_domain(domain, origin, point)) &&
            _demand_path_has_clearance(origin, SVector{3, Float64}[point],
                forbidden_segments, candidate_radius_cm) &&
            return SVector{3, Float64}[point], true, false, 0.0, 0.0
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
            forbidden_graph_nodes=forbidden_graph_nodes)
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
        offset_diagnostics = Ref{Any}(nothing)
        offset_result = _offset_demand_collision_path(
            origin, base_path, domain, forbidden_positions,
            collision_clearance_cm;
            forbidden_segments=forbidden_segments,
            candidate_radius_cm=candidate_radius_cm,
            diagnostics_ref=offset_diagnostics)
        offset_result === nothing && continue
        path, offset_cm, terminal_offset_cm = offset_result
        return path, true, true, offset_cm, terminal_offset_cm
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
                diagnostics_ref=offset_diagnostics)
        end
        (
            target=target,
            point=point,
            point_forbidden=_demand_position_forbidden(forbidden_positions, point),
            direct_in_domain=norm(point - origin) > DEGENERATE_SEGMENT_LENGTH_CM &&
                _segment_stays_in_domain(domain, origin, point),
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
          "diagnostic_targets=$(diagnostic_targets), " *
          "diagnostic_segments=$(forbidden_segments))")
end

function _build_demand_conditioned_subdivision_chunk(
        origin::SVector{3, Float64},
        target_points_cm::Matrix{Float64},
        target_indices_input;
        domain::Union{Nothing, VoxelShellDomain}=nothing,
        routing_graph::Union{Nothing, DomainGraph}=nothing,
        routing_workspace_ref=nothing,
        target_diameter_cm::Float64=8.0e-4,
        gamma::Float64=3.0)
    target_indices = Int[target for target in target_indices_input]
    isempty(target_indices) && error("Demand-conditioned subdivision group is empty")
    positions = SVector{3, Float64}[origin]
    parent = Int[0]
    children = Vector{Int}[Int[]]
    creation_diameter = Float64[0.0]
    position_nodes = Dict{SVector{3, Float64}, Int}(origin => 1)
    forbidden_graph_nodes = Set{Int}()
    collision_segments = Tuple{SVector{3, Float64}, SVector{3, Float64}, Float64}[]
    if routing_graph !== nothing && domain !== nothing
        root_graph_index = _exact_demand_graph_index(routing_graph, domain, origin)
        root_graph_index > 0 && push!(forbidden_graph_nodes, root_graph_index)
    end
    legal_target_fallbacks = Ref(0)
    graph_routed_groups = Ref(0)
    collision_offset_routes = Ref(0)
    displaced_demand_endpoints = Ref(0)
    weighted_junction_routes = Ref(0)
    minimum_spacing_junction_routes = Ref(0)
    local_demand_outlets = Ref(0)
    max_collision_offset_cm = Ref(0.0)
    max_demand_endpoint_offset_cm = Ref(0.0)
    workspace_ref = routing_workspace_ref === nothing ? Ref{Any}(nothing) :
        routing_workspace_ref

    demand_diameter_cm(count::Int) = target_diameter_cm * count^(1.0 / gamma)

    function append_path!(node::Int, path::Vector{SVector{3, Float64}},
                          diameter_cm::Float64)
        current = node
        for point in path
            norm(point - positions[current]) <= DEGENERATE_SEGMENT_LENGTH_CM && continue
            haskey(position_nodes, point) &&
                error("Demand-conditioned child routes reuse an existing centerline point")
            domain !== nothing &&
                !_segment_stays_in_domain(domain, positions[current], point) &&
                error("Demand-conditioned routed waypoint edge leaves the route domain")
            push!(positions, point)
            child = length(positions)
            push!(parent, current)
            push!(children, Int[])
            push!(creation_diameter, diameter_cm)
            push!(children[current], child)
            push!(collision_segments,
                (positions[current], point, 0.5 * diameter_cm))
            position_nodes[point] = child
            if routing_graph !== nothing && domain !== nothing
                graph_index = _exact_demand_graph_index(routing_graph, domain, point)
                graph_index > 0 && push!(forbidden_graph_nodes, graph_index)
            end
            current = child
        end
        return current
    end

    function append_group!(node::Int, indices::Vector{Int})
        if length(indices) == 1
            target = indices[1]
            point = _demand_target_point(target_points_cm, target)
            norm(point - positions[node]) <= DEGENERATE_SEGMENT_LENGTH_CM && return
            path, used_fallback, used_graph, offset_cm, endpoint_offset_cm =
                _legal_demand_group_path(
                domain, positions[node], target_points_cm, indices, point;
                routing_graph=routing_graph,
                routing_workspace_ref=workspace_ref,
                forbidden_positions=position_nodes,
                forbidden_graph_nodes=forbidden_graph_nodes,
                forbidden_segments=collision_segments,
                collision_clearance_cm=target_diameter_cm)
            used_fallback && (legal_target_fallbacks[] += 1)
            used_graph && (graph_routed_groups[] += 1)
            offset_cm > 0.0 && (collision_offset_routes[] += 1)
            endpoint_offset_cm > 0.0 && (displaced_demand_endpoints[] += 1)
            max_collision_offset_cm[] = max(max_collision_offset_cm[], offset_cm)
            max_demand_endpoint_offset_cm[] =
                max(max_demand_endpoint_offset_cm[], endpoint_offset_cm)
            append_path!(node, path, target_diameter_cm)
            return
        end

        coincident_targets = Int[target for target in indices
            if norm(_demand_target_point(target_points_cm, target) -
                    positions[node]) <= DEGENERATE_SEGMENT_LENGTH_CM]
        length(coincident_targets) <= 1 ||
            error("Demand quadrature contains multiple points at one branchpoint")
        child_groups = if isempty(coincident_targets)
            _split_demand_group(target_points_cm, indices)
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
        child_diameters_cm = Float64[]
        for child_indices in child_groups
            child_diameter_cm = demand_diameter_cm(length(child_indices))
            junction_solution = length(child_indices) == 1 ? (
                position=_demand_target_point(
                    target_points_cm, first(child_indices)),
                used_weighted_junction=false,
                used_minimum_spacing=false,
            ) : _demand_group_junction_solution(
                    positions[node], target_points_cm, child_indices,
                    demand_diameter_cm)
            representative = junction_solution.position
            path, used_fallback, used_graph, offset_cm, endpoint_offset_cm =
                _legal_demand_group_path(
                domain, positions[node], target_points_cm, child_indices,
                representative;
                routing_graph=routing_graph,
                routing_workspace_ref=workspace_ref,
                forbidden_positions=position_nodes,
                forbidden_graph_nodes=forbidden_graph_nodes,
                forbidden_segments=collision_segments,
                collision_clearance_cm=child_diameter_cm)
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
            push!(child_diameters_cm, child_diameter_cm)
        end

        common_prefix = 0
        while common_prefix < min(length(child_paths[1]), length(child_paths[2])) &&
                norm(child_paths[1][common_prefix + 1] -
                     child_paths[2][common_prefix + 1]) <= DEGENERATE_SEGMENT_LENGTH_CM
            common_prefix += 1
        end
        branch_position = common_prefix == 0 ? positions[node] :
            child_paths[1][common_prefix]

        function tail_segments(path, radius_cm)
            segments = Tuple{SVector{3, Float64}, SVector{3, Float64}, Float64}[]
            previous = branch_position
            for point in path
                push!(segments, (previous, point, radius_cm))
                previous = point
            end
            return segments
        end

        for child_number in 1:2
            length(child_paths[child_number]) == common_prefix || continue
            other_number = 3 - child_number
            other_tail = child_paths[other_number][(common_prefix + 1):end]
            obstacles = copy(collision_segments)
            append!(obstacles, tail_segments(
                other_tail, 0.5 * child_diameters_cm[other_number]))
            occupied = Set{SVector{3, Float64}}(keys(position_nodes))
            union!(occupied, other_tail)
            stub_result = _offset_demand_collision_path(
                branch_position, SVector{3, Float64}[branch_position], domain,
                occupied, child_diameters_cm[child_number];
                forbidden_segments=obstacles,
                candidate_radius_cm=0.5 * child_diameters_cm[child_number])
            stub_result === nothing &&
                error("Demand-conditioned shared trunk has no legal terminal outlet")
            stub_path, offset_cm, endpoint_offset_cm = stub_result
            child_paths[child_number] = vcat(
                child_paths[child_number][1:common_prefix], stub_path)
            child_collision_offsets[child_number] = max(
                child_collision_offsets[child_number], offset_cm)
            if length(child_groups[child_number]) == 1
                child_endpoint_offsets[child_number] = max(
                    child_endpoint_offsets[child_number], endpoint_offset_cm)
            end
        end

        child_tails = [child_paths[child][(common_prefix + 1):end] for child in 1:2]
        first_tail_segments = tail_segments(
            child_tails[1], 0.5 * child_diameters_cm[1])
        sibling_clearance_cm = 0.5 *
            (child_diameters_cm[1] + child_diameters_cm[2])
        sibling_overlap = any(norm(point_a - point_b) <= DEGENERATE_SEGMENT_LENGTH_CM
            for point_a in child_tails[1], point_b in child_tails[2])
        sibling_clear = _demand_path_has_clearance(
            branch_position, child_tails[2], first_tail_segments,
            0.5 * child_diameters_cm[2])
        if sibling_overlap || !sibling_clear
            obstacles = copy(collision_segments)
            append!(obstacles, first_tail_segments)
            occupied = Set{SVector{3, Float64}}(keys(position_nodes))
            union!(occupied, child_tails[1])
            offset_result = _offset_demand_collision_path(
                branch_position, child_tails[2], domain, occupied,
                sibling_clearance_cm;
                forbidden_segments=obstacles,
                candidate_radius_cm=0.5 * child_diameters_cm[2])
            offset_result === nothing &&
                error("Demand-conditioned sibling tails cannot separate after their shared trunk")
            offset_path, offset_cm, endpoint_offset_cm = offset_result
            child_paths[2] = vcat(child_paths[2][1:common_prefix], offset_path)
            child_tails[2] = offset_path
            child_collision_offsets[2] = max(child_collision_offsets[2], offset_cm)
            if length(child_groups[2]) == 1
                child_endpoint_offsets[2] = max(
                    child_endpoint_offsets[2], endpoint_offset_cm)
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
            child = append_path!(branch_node, path, child_diameters_cm[child_number])
            child == branch_node &&
                error("Demand-conditioned child route is degenerate")
            push!(child_nodes, child)
        end
        for child_number in 1:2
            if length(child_groups[child_number]) == 1 &&
                    child_endpoint_offsets[child_number] > 0.0
                continue
            end
            append_group!(child_nodes[child_number], child_groups[child_number])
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
        weighted_junction_routes=weighted_junction_routes[],
        minimum_spacing_junction_routes=minimum_spacing_junction_routes[],
        local_demand_outlets=local_demand_outlets[],
        max_collision_offset_cm=max_collision_offset_cm[],
        max_demand_endpoint_offset_cm=max_demand_endpoint_offset_cm[],
    )
end

function _demand_conditioned_subdivision_plan(tree::GrowthTree;
                                              target_diameter_cm::Float64,
                                              gamma::Float64=3.0,
                                              target_points_cm::Matrix{Float64},
                                              skip_xcat::Bool=false,
                                              domain::Union{Nothing, VoxelShellDomain}=nothing,
                                              routing_graph::Union{Nothing, DomainGraph}=nothing)
    terminals = _stream_subdivision_terminals(tree; skip_xcat=skip_xcat)
    target_order, target_offsets, group_counts =
        _assign_targets_to_terminals(tree, terminals, target_points_cm)
    terminal_counts = Dict{Int, Int}()
    terminal_parent_diameter_cm = Dict{Int, Float64}()
    terminal_generated_segments = Dict{Int, Int}()
    generated_segments = 0
    legal_target_fallbacks = 0
    graph_routed_groups = 0
    graph_waypoint_segments = 0
    collision_offset_routes = 0
    displaced_demand_endpoints = 0
    weighted_junction_routes = 0
    minimum_spacing_junction_routes = 0
    local_demand_outlets = 0
    max_collision_offset_cm = 0.0
    max_demand_endpoint_offset_cm = 0.0
    routing_workspace_ref = Ref{Any}(nothing)
    for (terminal_position, tip_v) in enumerate(terminals)
        segment = tree.incoming_segment[tip_v]
        terminal_parent_diameter_cm[tip_v] = tree.segment_diameter_cm[segment]
        count = group_counts[terminal_position]
        lo = target_offsets[terminal_position] + 1
        hi = target_offsets[terminal_position + 1]
        chunk = _build_demand_conditioned_subdivision_chunk(
            tree.vertices[tip_v], target_points_cm, @view(target_order[lo:hi]);
            domain=domain,
            routing_graph=routing_graph,
            routing_workspace_ref=routing_workspace_ref,
            target_diameter_cm=target_diameter_cm,
            gamma=gamma)
        generated = length(chunk.positions) - 1
        terminal_counts[tip_v] = count
        terminal_generated_segments[tip_v] = generated
        generated_segments += generated
        legal_target_fallbacks += chunk.legal_target_fallbacks
        graph_routed_groups += chunk.graph_routed_groups
        graph_waypoint_segments += chunk.graph_waypoint_segments
        collision_offset_routes += chunk.collision_offset_routes
        displaced_demand_endpoints += chunk.displaced_demand_endpoints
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
        weighted_junction_routes=weighted_junction_routes,
        minimum_spacing_junction_routes=minimum_spacing_junction_routes,
        local_demand_outlets=local_demand_outlets,
        max_collision_offset_cm=max_collision_offset_cm,
        max_demand_endpoint_offset_cm=max_demand_endpoint_offset_cm,
        target_points_cm=target_points_cm,
        target_order=target_order,
        target_offsets=target_offsets,
        group_counts=group_counts,
        routing_graph=routing_graph,
        routing_workspace_ref=routing_workspace_ref,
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
                                    branch_half_angle=nothing,
                                    ld_ratio::Float64=12.0,
                                    clip_below_diameter_cm::Float64=0.0,
                                    clip_orientation_attempts::Int=8,
                                    skip_xcat::Bool=false,
                                    domain::Union{Nothing, VoxelShellDomain}=nothing,
                                    target_points_cm::Union{Nothing, Matrix{Float64}}=nothing,
                                    routing_graph::Union{Nothing, DomainGraph}=nothing)
    clip_orientation_attempts >= 1 || error("clip_orientation_attempts must be at least 1")
    target_points_cm !== nothing &&
        return _demand_conditioned_subdivision_plan(tree;
            target_diameter_cm=target_diameter_cm,
            gamma=gamma,
            target_points_cm=target_points_cm,
            skip_xcat=skip_xcat,
            domain=domain,
            routing_graph=routing_graph)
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
        weighted_junction_routes=0,
        minimum_spacing_junction_routes=0,
        local_demand_outlets=0,
        max_collision_offset_cm=0.0,
        max_demand_endpoint_offset_cm=0.0,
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
                                                routing_graph::Union{Nothing, DomainGraph}=nothing)
    clip_orientation_attempts >= 1 || error("clip_orientation_attempts must be at least 1")
    target_diameter_cm >= tree.terminal_diameter_cm && return (
        mode=:none,
        terminals=Int[],
        terminal_counts=Dict{Int, Int}(),
        terminal_parent_diameter_cm=Dict{Int, Float64}(),
        terminal_generated_segments=Dict{Int, Int}(),
        generated_segments=0,
        leaf_terminals=0,
        clipped_branches=0,
        shortened_branches=0,
        steered_branches=0,
        legal_target_fallbacks=0,
        graph_routed_groups=0,
        graph_waypoint_segments=0,
        collision_offset_routes=0,
        displaced_demand_endpoints=0,
        weighted_junction_routes=0,
        minimum_spacing_junction_routes=0,
        local_demand_outlets=0,
        max_collision_offset_cm=0.0,
        max_demand_endpoint_offset_cm=0.0,
    )
    plan = _streamed_subdivision_plan(tree;
        target_diameter_cm=target_diameter_cm,
        gamma=gamma,
        branch_half_angle=branch_half_angle,
        ld_ratio=ld_ratio,
        clip_below_diameter_cm=clip_below_diameter_cm,
        clip_orientation_attempts=clip_orientation_attempts,
        skip_xcat=skip_xcat,
        domain=domain,
        target_points_cm=target_points_cm,
        routing_graph=routing_graph)
    _apply_streamed_subdivision_murray!(tree, plan;
        target_diameter_cm=target_diameter_cm,
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
    assert_tree_topology!(tree)
    assert_fixed_segment_capacity!(tree;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
    println("[stream-subdivide-plan] $(tree.name): mode=$(plan.mode) $(length(plan.terminals)) terminals -> $(plan.leaf_terminals) leaves, $(plan.generated_segments) generated segments ($(plan.steered_branches) boundary-steered, $(plan.shortened_branches) boundary-shortened, $(plan.clipped_branches) unplaceable, $(plan.legal_target_fallbacks) centroid-nearest legal-target fallbacks, $(plan.graph_routed_groups) graph-routed groups, $(plan.graph_waypoint_segments) graph waypoint segments, $(plan.local_demand_outlets) co-located demand outlets, $(plan.weighted_junction_routes) Murray-weighted junctions, $(plan.minimum_spacing_junction_routes) minimum-spacing junctions, $(plan.collision_offset_routes) subvoxel collision offsets, $(plan.displaced_demand_endpoints) displaced demand endpoints, max offset $(round(plan.max_collision_offset_cm * 10; digits=4)) mm)")
    flush(stdout)
    return plan
end

function _write_csv_segment_row(io, branch::String, segment_id::Int, parent_segment_id::Int,
                                a::SVector{3, Float64}, b::SVector{3, Float64},
                                diameter_cm::Float64, label::AbstractString)
    length_cm = norm(b - a)
    @printf(io,
        "%s,%d,%d,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.6f,%s\n",
        branch, segment_id, parent_segment_id,
        a[1], a[2], a[3],
        b[1], b[2], b[3],
        (a[1] + b[1]) / 2,
        (a[2] + b[2]) / 2,
        (a[3] + b[3]) / 2,
        10.0 * length_cm,
        1.0e4 * diameter_cm,
        label)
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
                target_diameter_cm=target_diameter_cm,
                gamma=gamma)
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
    if written_generated != expected
        @warn "streamed subdivision generated segment count mismatch" tree=tree.name written_generated expected
    end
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
                branch,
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
                branch,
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
                branch,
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
                branch,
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
                branch,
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
                branch,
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
