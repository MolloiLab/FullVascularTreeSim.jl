"""
    GrowthTree struct + manipulation.

Includes tree construction from XCAT centerlines, seed-point initialization,
branch addition, Murray's law updates, and distance helpers.
"""

mutable struct GrowthTree
    name::String
    vertices::Vector{SVector{3, Float64}}
    parent_vertex::Vector{Int}
    incoming_segment::Vector{Int}
    children::Vector{Vector{Int}}
    segment_start::Vector{Int}
    segment_end::Vector{Int}
    segment_diameter_cm::Vector{Float64}
    segment_label::Vector{String}
    is_xcat::Vector{Bool}                  # per-segment: true = from XCAT data; false = grown
    subtree_terminal_count::Vector{Int}    # per-vertex: number of grown terminals downstream
    terminal_diameter_cm::Float64          # tree-wide terminal (leaf) diameter
    root_vertex::Int
    root_diameter_cm::Float64              # locked diameter of root (ostium) segment
end

"""
    reroot_fixed_tree!(tree, new_root; root_diameter_cm=nothing)

Orient an immutable fixed-vessel tree away from a new physiological outlet.
The undirected segment set, vertex coordinates, labels, and diameters are
preserved exactly; only parent/child direction is rebuilt. This is needed when
an XCAT tube meets its outlet at an interior centerline point rather than at a
NURBS cap. Predicted geometry is rejected because rerooting it after
construction would change the construction hypothesis.
"""
function reroot_fixed_tree!(tree::GrowthTree, new_root::Integer;
                            root_diameter_cm=nothing)
    all(tree.is_xcat) || error(
        "reroot_fixed_tree! accepts only immutable fixed-vessel geometry")
    nv = length(tree.vertices)
    ns = length(tree.segment_start)
    1 <= new_root <= nv || error("new fixed-tree root is out of bounds")
    ns == nv - 1 || error(
        "fixed-tree rerooting requires a connected acyclic segment graph")

    adjacency = [Tuple{Int, Int}[] for _ in 1:nv]
    for segment in 1:ns
        first_vertex = tree.segment_start[segment]
        second_vertex = tree.segment_end[segment]
        1 <= first_vertex <= nv && 1 <= second_vertex <= nv || error(
            "fixed-tree segment $(segment) has an invalid vertex")
        first_vertex != second_vertex || error(
            "fixed-tree segment $(segment) is a self-loop")
        push!(adjacency[first_vertex], (second_vertex, segment))
        push!(adjacency[second_vertex], (first_vertex, segment))
    end

    parent_vertex = zeros(Int, nv)
    incoming_segment = zeros(Int, nv)
    children = [Int[] for _ in 1:nv]
    visited = falses(nv)
    visited[new_root] = true
    queue = Int[Int(new_root)]
    cursor = 1
    while cursor <= length(queue)
        vertex = queue[cursor]
        cursor += 1
        for (neighbor, segment) in adjacency[vertex]
            neighbor == parent_vertex[vertex] && continue
            visited[neighbor] && error(
                "fixed-tree rerooting found a cycle or duplicate segment")
            visited[neighbor] = true
            parent_vertex[neighbor] = vertex
            incoming_segment[neighbor] = segment
            push!(children[vertex], neighbor)
            tree.segment_start[segment] = vertex
            tree.segment_end[segment] = neighbor
            push!(queue, neighbor)
        end
    end
    all(visited) || error("fixed-tree rerooting found disconnected geometry")

    tree.parent_vertex = parent_vertex
    tree.incoming_segment = incoming_segment
    tree.children = children
    tree.root_vertex = Int(new_root)
    fill!(tree.subtree_terminal_count, 0)
    incident_segments = [segment for (_, segment) in adjacency[new_root]]
    isempty(incident_segments) && error(
        "fixed-tree outlet root has no incident segment")
    resolved_root_diameter = root_diameter_cm === nothing ?
        maximum(tree.segment_diameter_cm[incident_segments]) :
        Float64(root_diameter_cm)
    isfinite(resolved_root_diameter) && resolved_root_diameter > 0.0 ||
        error("fixed-tree root diameter must be finite and positive")
    tree.root_diameter_cm = resolved_root_diameter
    assert_tree_topology!(tree)
    return tree
end

const DEGENERATE_SEGMENT_LENGTH_CM = 1e-6
const DEGENERATE_SEGMENT_LENGTH2_CM = DEGENERATE_SEGMENT_LENGTH_CM^2

# Predicted centerline pieces that discretize the one connected exit from a
# supplied XCAT lumen are kept distinct from ordinary myocardial branches.
# The label is part of the persisted geometry contract: final domain audits
# may validate the complete, collinear ingress chain against the same exact
# fixed-capsule exit bound used prospectively, while every segment after the
# first in-domain route node remains subject to the ordinary voxel predicate.
const PREDICTED_XCAT_INGRESS_LABEL = "predicted_xcat_ingress_v1"

"""
Non-mutating description of a proposed growth attachment.

`segment == 0` means attach to the existing `vertex`. Otherwise the segment is
split at `point` only after every route, domain, topology, and capacity check has
passed. Keeping this proposal separate from the tree prevents rejected
candidates from leaving degree-2 fragments behind.
"""
struct GrowthAnchor
    vertex::Int
    segment::Int
    point::SVector{3, Float64}
end

# ── Distance helpers ──

function _closest_point_on_segment_cm(point::SVector{3, Float64},
                                      a::SVector{3, Float64},
                                      b::SVector{3, Float64})
    ab = b - a
    denom = dot(ab, ab)
    if denom <= DEGENERATE_SEGMENT_LENGTH2_CM
        return a
    end
    t = clamp(dot(point - a, ab) / denom, 0.0, 1.0)
    return a + t * ab
end

function _distance_point_segment_cm(point::SVector{3, Float64}, a::SVector{3, Float64}, b::SVector{3, Float64})
    return norm(point - _closest_point_on_segment_cm(point, a, b))
end

function _closest_points_segment_segment_cm(
        a0::SVector{3, Float64}, a1::SVector{3, Float64},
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
    aa <= tol && return a0, _closest_point_on_segment_cm(a0, b0, b1)
    cc <= tol && return _closest_point_on_segment_cm(b0, a0, a1), b0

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
    return a0 + s * u, b0 + t * v
end

function _distance_segment_segment_cm(a0::SVector{3, Float64}, a1::SVector{3, Float64},
                                      b0::SVector{3, Float64}, b1::SVector{3, Float64})
    point_a, point_b = _closest_points_segment_segment_cm(a0, a1, b0, b1)
    return norm(point_a - point_b)
end

function _tree_segment_distance_cm(tree::GrowthTree, point::SVector{3, Float64})
    # If tree has no segments yet (seed tree), use distance to root vertex
    if isempty(tree.segment_start)
        return norm(point - tree.vertices[tree.root_vertex])
    end
    best = Inf
    for s in eachindex(tree.segment_start)
        a = tree.vertices[tree.segment_start[s]]
        b = tree.vertices[tree.segment_end[s]]
        best = min(best, _distance_point_segment_cm(point, a, b))
    end
    return best
end

function _nearest_tree_vertex(tree::GrowthTree, point::SVector{3, Float64})
    best_idx = 1
    best_d = Inf
    for (i, p) in enumerate(tree.vertices)
        d = norm(point - p)
        if d < best_d
            best_d = d
            best_idx = i
        end
    end
    return best_idx, best_d
end

function _nearest_tree_segment_projection(
        tree::GrowthTree,
        point::SVector{3, Float64};
        excluded_segments=nothing)
    # If tree has no segments (seed tree), return root vertex info
    if isempty(tree.segment_start)
        return 0, 0.0, tree.vertices[tree.root_vertex], norm(point - tree.vertices[tree.root_vertex])
    end
    best_seg = 0
    best_dist = Inf
    best_t = 0.0
    best_proj = point
    for s in eachindex(tree.segment_start)
        excluded_segments !== nothing && s in excluded_segments && continue
        a = tree.vertices[tree.segment_start[s]]
        b = tree.vertices[tree.segment_end[s]]
        ab = b - a
        denom = dot(ab, ab)
        if denom <= DEGENERATE_SEGMENT_LENGTH2_CM
            d = norm(point - a)
            t = 0.0
            proj = a
        else
            t = clamp(dot(point - a, ab) / denom, 0.0, 1.0)
            proj = a + t * ab
            d = norm(point - proj)
        end
        if d < best_dist
            best_dist = d
            best_seg = s
            best_t = t
            best_proj = proj
        end
    end
    best_seg == 0 && return 0, 0.0, point, Inf
    return best_seg, best_t, best_proj, best_dist
end

# ── Tree modification ──

function _split_segment!(tree::GrowthTree, seg_id::Int, point::SVector{3, Float64})
    1 <= seg_id <= length(tree.segment_start) || error("segment id $(seg_id) is outside the tree")
    start_v = tree.segment_start[seg_id]
    end_v = tree.segment_end[seg_id]
    projected_point = _closest_point_on_segment_cm(
        point, tree.vertices[start_v], tree.vertices[end_v])
    norm(point - projected_point) <= DEGENERATE_SEGMENT_LENGTH_CM ||
        error("segment $(seg_id) cannot be split at a point outside its current centerline")
    point = projected_point
    norm(point - tree.vertices[start_v]) <= DEGENERATE_SEGMENT_LENGTH_CM && return start_v
    norm(point - tree.vertices[end_v]) <= DEGENERATE_SEGMENT_LENGTH_CM && return end_v
    parent_children = tree.children[start_v]
    idx = findfirst(==(end_v), parent_children)
    idx === nothing && error("tree topology is inconsistent: segment $(seg_id) end vertex $(end_v) is not a child of $(start_v)")
    push!(tree.vertices, point)
    mid_v = length(tree.vertices)
    push!(tree.parent_vertex, start_v)
    push!(tree.incoming_segment, seg_id)
    push!(tree.children, Int[end_v])
    push!(tree.subtree_terminal_count, tree.subtree_terminal_count[end_v])
    parent_children[idx] = mid_v
    tree.parent_vertex[end_v] = mid_v
    old_d = tree.segment_diameter_cm[seg_id]
    old_label = tree.segment_label[seg_id]
    old_xcat = tree.is_xcat[seg_id]
    tree.segment_end[seg_id] = mid_v
    push!(tree.segment_start, mid_v)
    push!(tree.segment_end, end_v)
    push!(tree.segment_diameter_cm, old_d)
    push!(tree.segment_label, old_label)
    push!(tree.is_xcat, old_xcat)
    tree.incoming_segment[end_v] = length(tree.segment_start)
    return mid_v
end

function _validate_anchor_split_range(split_range)
    length(split_range) == 2 || error("anchor_split_range must contain exactly two fractions")
    lo = Float64(split_range[1])
    hi = Float64(split_range[2])
    isfinite(lo) && isfinite(hi) && 0.0 <= lo < hi <= 1.0 ||
        error("anchor_split_range must be finite and satisfy 0 <= low < high <= 1")
    return (lo, hi)
end

function _growth_anchor_matches_tree(
        tree::GrowthTree,
        anchor::GrowthAnchor;
        tolerance_cm::Float64=DEGENERATE_SEGMENT_LENGTH_CM)
    isfinite(tolerance_cm) && tolerance_cm >= 0.0 ||
        error("growth-anchor tolerance must be finite and nonnegative")
    if anchor.segment != 0
        1 <= anchor.segment <= length(tree.segment_start) || return false
        start_point = tree.vertices[tree.segment_start[anchor.segment]]
        end_point = tree.vertices[tree.segment_end[anchor.segment]]
        projection = _closest_point_on_segment_cm(
            anchor.point, start_point, end_point)
        return norm(anchor.point - projection) <= tolerance_cm
    end
    1 <= anchor.vertex <= length(tree.vertices) || return false
    return norm(anchor.point - tree.vertices[anchor.vertex]) <= tolerance_cm
end

function _anchor_split_allowed(t::Real, split_range)
    lo, hi = _validate_anchor_split_range(split_range)
    return lo < Float64(t) < hi
end

function _segment_split_is_nondegenerate(tree::GrowthTree, seg_id::Int, point::SVector{3, Float64})
    a = tree.vertices[tree.segment_start[seg_id]]
    b = tree.vertices[tree.segment_end[seg_id]]
    return norm(point - a) > DEGENERATE_SEGMENT_LENGTH_CM &&
        norm(point - b) > DEGENERATE_SEGMENT_LENGTH_CM
end

function _growth_anchor_from_vertex(tree::GrowthTree, vertex::Int;
                                    terminal_bifurcation_split_fraction::Float64=0.5)
    1 <= vertex <= length(tree.vertices) || error("anchor vertex $(vertex) is outside the tree")
    isfinite(terminal_bifurcation_split_fraction) &&
        0.0 < terminal_bifurcation_split_fraction < 1.0 ||
        error("terminal_bifurcation_split_fraction must be finite and in (0, 1)")

    if isempty(tree.children[vertex]) &&
            tree.subtree_terminal_count[vertex] == 1 &&
            tree.incoming_segment[vertex] != 0
        seg = tree.incoming_segment[vertex]
        a = tree.vertices[tree.segment_start[seg]]
        b = tree.vertices[tree.segment_end[seg]]
        point = a + terminal_bifurcation_split_fraction * (b - a)
        if _segment_split_is_nondegenerate(tree, seg, point)
            return GrowthAnchor(0, seg, point)
        end
    end
    return GrowthAnchor(vertex, 0, tree.vertices[vertex])
end

function _growth_anchor_from_projection(tree::GrowthTree, seg_id::Int, t::Float64,
                                        projection::SVector{3, Float64},
                                        query::SVector{3, Float64};
                                        split_range=(0.0, 1.0),
                                        terminal_bifurcation_split_fraction::Float64=0.5)
    split_range = _validate_anchor_split_range(split_range)
    if _anchor_split_allowed(t, split_range) &&
            _segment_split_is_nondegenerate(tree, seg_id, projection)
        return GrowthAnchor(0, seg_id, projection)
    end
    start_v = tree.segment_start[seg_id]
    end_v = tree.segment_end[seg_id]
    vertex = norm(query - tree.vertices[start_v]) <= norm(query - tree.vertices[end_v]) ?
        start_v : end_v
    anchor = _growth_anchor_from_vertex(tree, vertex;
        terminal_bifurcation_split_fraction=terminal_bifurcation_split_fraction)
    if anchor.segment == 0 && length(tree.children[vertex]) >= 2
        # A binary junction cannot accept a third daughter. Preserve binary
        # topology constructively by introducing the new junction on the
        # selected incident segment, using the same declared split fraction as
        # terminal bifurcation. This avoids retrying an impossible vertex while
        # leaving the exact transaction responsible for capacity and clearance.
        fraction = vertex == start_v ? terminal_bifurcation_split_fraction :
            1.0 - terminal_bifurcation_split_fraction
        point = tree.vertices[start_v] +
            fraction * (tree.vertices[end_v] - tree.vertices[start_v])
        if _anchor_split_allowed(fraction, split_range) &&
                _segment_split_is_nondegenerate(tree, seg_id, point)
            return GrowthAnchor(0, seg_id, point)
        end
    end
    return anchor
end

function _find_growth_anchor(tree::GrowthTree, point::SVector{3, Float64};
                             split_range=(0.0, 1.0),
                             terminal_bifurcation_split_fraction::Float64=0.5,
                             excluded_segments=nothing)
    split_range = _validate_anchor_split_range(split_range)
    seg_id, t, proj, _ = _nearest_tree_segment_projection(
        tree, point; excluded_segments=excluded_segments)
    if seg_id == 0
        return GrowthAnchor(tree.root_vertex, 0, tree.vertices[tree.root_vertex])
    end
    return _growth_anchor_from_projection(tree, seg_id, t, proj, point;
        split_range=split_range,
        terminal_bifurcation_split_fraction=terminal_bifurcation_split_fraction)
end

function _commit_growth_anchor!(tree::GrowthTree, anchor::GrowthAnchor)
    if anchor.segment == 0
        return anchor.vertex
    end
    return _split_segment!(tree, anchor.segment, anchor.point)
end

function _choose_anchor_vertex(tree::GrowthTree, point::SVector{3, Float64}; split_range=(0.0, 1.0))
    anchor = _find_growth_anchor(tree, point; split_range=split_range)
    vertex = _commit_growth_anchor!(tree, anchor)
    return vertex, tree.vertices[vertex]
end

"""
    _can_add_terminal_at_anchor(tree, anchor_vertex; gamma=3.0) -> Bool

Check whether the tree has capacity for one more grown terminal. The explicit
root budget is always enforced. With `enforce_fixed_segment_capacity=true`,
every fixed XCAT segment upstream of the proposed anchor is additionally
treated as a discrete Murray-capacity bound. That optional legacy constraint
is appropriate only when the supplied transverse diameters are trusted as
flow-design diameters; it is not a general maximum-flow law.
"""
function _can_add_terminal_at_anchor(tree::GrowthTree, anchor_vertex::Int;
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf,
        enforce_fixed_segment_capacity::Bool=true)
    anchor = _growth_anchor_from_vertex(tree, anchor_vertex)
    return _can_add_terminal_at_anchor(tree, anchor;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm,
        enforce_fixed_segment_capacity=enforce_fixed_segment_capacity)
end

function _terminal_capacity_limit(diameter_cm::Float64, terminal_diameter_cm::Float64;
                                  gamma::Float64,
                                  proximal_gamma::Float64,
                                  transition_diameter_cm::Float64)
    capacity = murray_terminal_capacity(diameter_cm, terminal_diameter_cm;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
    isfinite(capacity) || return typemax(Int)
    return max(0, floor(Int, capacity + 16eps(max(capacity, 1.0))))
end

function _fixed_segment_accepts_terminal(tree::GrowthTree, seg::Int, current_downstream::Int;
                                         added::Int=1,
                                         gamma::Float64,
                                         proximal_gamma::Float64,
                                         transition_diameter_cm::Float64)
    added >= 0 || error("added terminal count must be nonnegative")
    tree.is_xcat[seg] || return true
    limit = _terminal_capacity_limit(tree.segment_diameter_cm[seg], tree.terminal_diameter_cm;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
    return current_downstream + added <= limit
end

function _growth_terminal_count_delta(tree::GrowthTree, anchor::GrowthAnchor)
    anchor.segment != 0 && return 1
    vertex = anchor.vertex
    isempty(tree.children[vertex]) || return 1
    existing = tree.subtree_terminal_count[vertex]
    0 <= existing <= 1 || error(
        "leaf vertex $(vertex) has invalid downstream terminal count $(existing)")
    # A predicted leaf already represents one outlet. Extending it would move
    # that outlet rather than construct another one, so the zero result is an
    # explicit rejection signal for construction code. A fixed seed leaf starts
    # with count zero and its first supplied daughter contributes one terminal.
    return 1 - existing
end

function _can_add_terminal_at_anchor(tree::GrowthTree, anchor::GrowthAnchor;
        added::Int=1,
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf,
        enforce_fixed_segment_capacity::Bool=true)
    _validate_murray_params(tree.terminal_diameter_cm, gamma, proximal_gamma,
        transition_diameter_cm)
    added >= 0 || error("added terminal count must be nonnegative")

    if tree.root_diameter_cm > 0.0
        root_limit = _terminal_capacity_limit(tree.root_diameter_cm, tree.terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
        tree.subtree_terminal_count[tree.root_vertex] + added <= root_limit || return false
    end

    vertex = anchor.vertex
    if anchor.segment != 0
        seg = anchor.segment
        downstream = tree.segment_end[seg]
        if enforce_fixed_segment_capacity
            _fixed_segment_accepts_terminal(
                tree, seg, tree.subtree_terminal_count[downstream];
                added=added,
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=transition_diameter_cm) || return false
        end
        vertex = tree.segment_start[seg]
    end

    while vertex != 0
        seg = tree.incoming_segment[vertex]
        if seg != 0
            if enforce_fixed_segment_capacity
                _fixed_segment_accepts_terminal(
                    tree, seg, tree.subtree_terminal_count[vertex];
                    added=added,
                    gamma=gamma,
                    proximal_gamma=proximal_gamma,
                    transition_diameter_cm=transition_diameter_cm) || return false
            end
        end
        vertex = tree.parent_vertex[vertex]
    end
    return true
end

function _growth_terminal_capacity_rejection(
        tree::GrowthTree,
        anchor::GrowthAnchor;
        added::Int,
        gamma::Float64,
        proximal_gamma::Float64,
        transition_diameter_cm::Float64)
    added >= 0 || error(
        "a Murray-capacity rejection requires a nonnegative terminal increment")

    root_downstream = tree.subtree_terminal_count[tree.root_vertex]
    root_capacity = tree.root_diameter_cm > 0.0 ?
        _terminal_capacity_limit(
            tree.root_diameter_cm, tree.terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm) : typemax(Int)
    root_capacity_saturated = root_downstream + added > root_capacity

    saturated_segments = Int[]
    fixed_capacity_details = NamedTuple[]
    function inspect_fixed_segment!(segment::Int, downstream::Int)
        tree.is_xcat[segment] || return
        capacity = _terminal_capacity_limit(
            tree.segment_diameter_cm[segment], tree.terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
        downstream + added > capacity || return
        push!(saturated_segments, segment)
        push!(fixed_capacity_details, (
            segment=segment,
            downstream_terminals=downstream,
            requested_added_terminals=added,
            integer_capacity=capacity,
            diameter_cm=tree.segment_diameter_cm[segment],
        ))
    end

    vertex = anchor.vertex
    if anchor.segment != 0
        segment = anchor.segment
        inspect_fixed_segment!(segment,
            tree.subtree_terminal_count[tree.segment_end[segment]])
        vertex = tree.segment_start[segment]
    end
    while vertex != 0
        segment = tree.incoming_segment[vertex]
        segment != 0 && inspect_fixed_segment!(
            segment, tree.subtree_terminal_count[vertex])
        vertex = tree.parent_vertex[vertex]
    end
    unique!(saturated_segments)

    root_capacity_saturated || !isempty(saturated_segments) || error(
        "Murray-capacity rejection has no reproducible blocking constraint")
    return (
        reason=:murray_terminal_capacity_exhausted,
        added_terminals=added,
        root_capacity_saturated=root_capacity_saturated,
        root_downstream_terminals=root_downstream,
        root_integer_capacity=root_capacity,
        saturated_segments=saturated_segments,
        fixed_capacity_details=fixed_capacity_details,
        anchor=anchor,
    )
end

"""
    fixed_segment_capacity_audit(tree; gamma=3.0, proximal_gamma=gamma,
                                 transition_diameter_cm=Inf)

Audit predicted terminal demand against every supplied XCAT segment diameter.
The integer capacity is the floor of the continuous Murray-law capacity because
a fractional terminal bed cannot be attached explicitly. This audit never
changes geometry or diameters.
"""
function fixed_segment_capacity_audit(tree::GrowthTree;
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf)
    _validate_murray_params(tree.terminal_diameter_cm, gamma, proximal_gamma,
        transition_diameter_cm)
    overloaded_segments = Int[]
    max_utilization = 0.0
    minimum_margin = typemax(Int)
    fixed_segments = 0
    for seg in eachindex(tree.segment_start)
        tree.is_xcat[seg] || continue
        fixed_segments += 1
        downstream = tree.segment_end[seg]
        demand = tree.subtree_terminal_count[downstream]
        continuous_capacity = murray_terminal_capacity(
            tree.segment_diameter_cm[seg], tree.terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
        capacity = _terminal_capacity_limit(
            tree.segment_diameter_cm[seg], tree.terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
        demand > capacity && push!(overloaded_segments, seg)
        utilization = continuous_capacity > 0.0 ? demand / continuous_capacity :
            (demand == 0 ? 0.0 : Inf)
        max_utilization = max(max_utilization, utilization)
        minimum_margin = min(minimum_margin, capacity - demand)
    end
    fixed_segments == 0 && (minimum_margin = 0)
    return (
        fixed_segments=fixed_segments,
        overloaded_segments=overloaded_segments,
        overloaded_count=length(overloaded_segments),
        max_utilization=max_utilization,
        minimum_terminal_margin=minimum_margin,
        valid=isempty(overloaded_segments),
    )
end

function assert_fixed_segment_capacity!(tree::GrowthTree; kwargs...)
    audit = fixed_segment_capacity_audit(tree; kwargs...)
    audit.valid && return audit
    preview = join(first(audit.overloaded_segments, min(10, audit.overloaded_count)), ", ")
    error("fixed XCAT capacity exceeded on $(audit.overloaded_count) segment(s); first ids: $(preview)")
end

"""
    fixed_segment_geometry_snapshot(tree)

Capture the supplied fixed-vessel centerline capsules and their piecewise-
constant diameters. Growth may split one of these segments to create a
topological attachment, but every resulting piece must remain on the original
centerline and retain exactly the same supplied diameter.
"""
function fixed_segment_geometry_snapshot(tree::GrowthTree)
    return [(
        source_segment=segment,
        start=tree.vertices[tree.segment_start[segment]],
        stop=tree.vertices[tree.segment_end[segment]],
        diameter_cm=tree.segment_diameter_cm[segment],
        label=tree.segment_label[segment],
        length_cm=norm(tree.vertices[tree.segment_end[segment]] -
                       tree.vertices[tree.segment_start[segment]]),
    ) for segment in eachindex(tree.segment_start) if tree.is_xcat[segment]]
end

"""
    fixed_segment_geometry_audit(tree, reference; ...)

Verify that the current fixed segments are an exact geometric partition of a
previous `fixed_segment_geometry_snapshot`. This permits topology-preserving
segment splits while rejecting moved, deleted, added, or re-diametered fixed
anatomy.
"""
function fixed_segment_geometry_audit(
        tree::GrowthTree, reference;
        geometry_atol_cm::Float64=1.0e-9,
        diameter_atol_cm::Float64=1.0e-14,
        diameter_rtol::Float64=1.0e-12,
        length_atol_cm::Float64=1.0e-9,
        length_rtol::Float64=1.0e-10)
    geometry_atol_cm >= 0.0 || error("geometry_atol_cm must be nonnegative")
    diameter_atol_cm >= 0.0 || error("diameter_atol_cm must be nonnegative")
    diameter_rtol >= 0.0 || error("diameter_rtol must be nonnegative")
    length_atol_cm >= 0.0 || error("length_atol_cm must be nonnegative")
    length_rtol >= 0.0 || error("length_rtol must be nonnegative")

    matched_intervals_cm = [Tuple{Float64, Float64}[] for _ in reference]
    unmatched_geometry = Int[]
    changed_diameters = Int[]
    for segment in eachindex(tree.segment_start)
        tree.is_xcat[segment] || continue
        a = tree.vertices[tree.segment_start[segment]]
        b = tree.vertices[tree.segment_end[segment]]
        label = tree.segment_label[segment]
        geometric_candidates = Int[]
        candidate_errors = Float64[]
        for (index, source) in enumerate(reference)
            source.label == label || continue
            start_error = _distance_point_segment_cm(a, source.start, source.stop)
            stop_error = _distance_point_segment_cm(b, source.start, source.stop)
            max(start_error, stop_error) <= geometry_atol_cm || continue
            push!(geometric_candidates, index)
            push!(candidate_errors, start_error + stop_error)
        end
        if isempty(geometric_candidates)
            push!(unmatched_geometry, segment)
            continue
        end

        diameter = tree.segment_diameter_cm[segment]
        diameter_candidates = Int[]
        diameter_candidate_errors = Float64[]
        for (position, index) in enumerate(geometric_candidates)
            source_diameter = reference[index].diameter_cm
            tolerance = diameter_atol_cm +
                diameter_rtol * max(abs(source_diameter), abs(diameter))
            abs(diameter - source_diameter) <= tolerance || continue
            push!(diameter_candidates, index)
            push!(diameter_candidate_errors, candidate_errors[position])
        end
        if isempty(diameter_candidates)
            push!(changed_diameters, segment)
            continue
        end
        best_position = argmin(diameter_candidate_errors)
        source_index = diameter_candidates[best_position]
        source = reference[source_index]
        source_delta = source.stop - source.start
        source_length_cm = source.length_cm
        if source_length_cm <= geometry_atol_cm
            push!(unmatched_geometry, segment)
            continue
        end
        source_direction = source_delta / source_length_cm
        start_coordinate_cm = clamp(
            dot(a - source.start, source_direction), 0.0, source_length_cm)
        stop_coordinate_cm = clamp(
            dot(b - source.start, source_direction), 0.0, source_length_cm)
        push!(matched_intervals_cm[source_index],
            (min(start_coordinate_cm, stop_coordinate_cm),
             max(start_coordinate_cm, stop_coordinate_cm)))
    end

    partition_mismatches = Int[]
    for (index, source) in enumerate(reference)
        tolerance = length_atol_cm + length_rtol * source.length_cm
        intervals = matched_intervals_cm[index]
        if isempty(intervals)
            push!(partition_mismatches, source.source_segment)
            continue
        end
        sort!(intervals; by=interval -> (interval[1], interval[2]))
        covered_stop_cm = 0.0
        partition_valid = true
        for (interval_start_cm, interval_stop_cm) in intervals
            if interval_stop_cm - interval_start_cm <= tolerance ||
                    interval_start_cm > covered_stop_cm + tolerance ||
                    interval_start_cm < covered_stop_cm - tolerance
                partition_valid = false
                break
            end
            covered_stop_cm = max(covered_stop_cm, interval_stop_cm)
        end
        abs(covered_stop_cm - source.length_cm) <= tolerance ||
            (partition_valid = false)
        partition_valid || push!(partition_mismatches, source.source_segment)
    end
    current_fixed_segments = count(tree.is_xcat)
    valid = isempty(unmatched_geometry) && isempty(changed_diameters) &&
        isempty(partition_mismatches)
    return (
        valid=valid,
        reference_fixed_segments=length(reference),
        current_fixed_segments=current_fixed_segments,
        unmatched_geometry=unmatched_geometry,
        changed_diameters=changed_diameters,
        partition_mismatches=partition_mismatches,
    )
end

function assert_fixed_segment_geometry_preserved!(tree::GrowthTree, reference; kwargs...)
    audit = fixed_segment_geometry_audit(tree, reference; kwargs...)
    audit.valid && return audit
    error("fixed XCAT geometry changed: unmatched current segments=" *
          "$(first(audit.unmatched_geometry, min(10, length(audit.unmatched_geometry)))), " *
          "changed-diameter segments=" *
          "$(first(audit.changed_diameters, min(10, length(audit.changed_diameters)))), " *
          "unpreserved source partitions=" *
          "$(first(audit.partition_mismatches, min(10, length(audit.partition_mismatches))))")
end

"""
    tree_topology_audit(tree; degenerate_length_cm=DEGENERATE_SEGMENT_LENGTH_CM)

Check the internal rooted-tree contract without changing the tree. Fixed input
anatomy is allowed to encode a supplied multifurcation, but any junction with a
predicted child must remain binary. Distinct children may not occupy the same
centerline edge: that would be two graph edges representing one physical tube.
"""
function tree_topology_audit(tree::GrowthTree;
                             degenerate_length_cm::Float64=DEGENERATE_SEGMENT_LENGTH_CM)
    nv = length(tree.vertices)
    ns = length(tree.segment_start)
    vertex_arrays_valid = length(tree.parent_vertex) == nv &&
        length(tree.incoming_segment) == nv &&
        length(tree.children) == nv &&
        length(tree.subtree_terminal_count) == nv
    segment_arrays_valid = length(tree.segment_end) == ns &&
        length(tree.segment_diameter_cm) == ns &&
        length(tree.segment_label) == ns &&
        length(tree.is_xcat) == ns
    if !vertex_arrays_valid || !segment_arrays_valid
        return (
            valid=false,
            vertices=nv,
            segments=ns,
            roots=0,
            reachable_vertices=0,
            parent_segment_errors=1,
            child_reference_errors=1,
            repeated_or_cyclic_references=0,
            degenerate_segments=0,
            terminal_count_errors=1,
            max_children=0,
            declared_root_errors=1,
            predicted_multifurcations=Int[],
            duplicate_geometric_child_pairs=Tuple{Int, Int, Int}[],
        )
    end

    roots = findall(==(0), tree.parent_vertex)
    root_mask = falses(nv)
    root_mask[roots] .= true
    parent_segment_errors = 0
    child_reference_errors = 0
    degenerate_segments = 0
    terminal_count_errors = 0
    child_references = zeros(UInt8, nv)
    max_children = 0
    predicted_multifurcations = Int[]
    duplicate_geometric_child_pairs = Tuple{Int, Int, Int}[]
    declared_root_errors =
        1 <= tree.root_vertex <= nv && length(roots) == 1 &&
        tree.root_vertex == only(roots) ? 0 : 1

    for seg in 1:ns
        start_v = tree.segment_start[seg]
        end_v = tree.segment_end[seg]
        if !(1 <= start_v <= nv && 1 <= end_v <= nv)
            parent_segment_errors += 1
            continue
        end
        tree.parent_vertex[end_v] == start_v || (parent_segment_errors += 1)
        tree.incoming_segment[end_v] == seg || (parent_segment_errors += 1)
        norm(tree.vertices[end_v] - tree.vertices[start_v]) <= degenerate_length_cm &&
            (degenerate_segments += 1)
    end

    for vertex in 1:nv
        children = tree.children[vertex]
        terminal_count = tree.subtree_terminal_count[vertex]
        if terminal_count < 0 ||
                (!isempty(children) &&
                 all(child -> 1 <= child <= nv, children) &&
                 terminal_count != sum(
                    tree.subtree_terminal_count[child] for child in children))
            terminal_count_errors += 1
        end
        max_children = max(max_children, length(children))
        has_predicted_child = false
        for child in children
            if !(1 <= child <= nv)
                child_reference_errors += 1
                continue
            end
            child_references[child] < typemax(UInt8) && (child_references[child] += UInt8(1))
            tree.parent_vertex[child] == vertex || (child_reference_errors += 1)
            seg = tree.incoming_segment[child]
            if !(1 <= seg <= ns)
                child_reference_errors += 1
            else
                tree.segment_start[seg] == vertex || (child_reference_errors += 1)
                tree.segment_end[seg] == child || (child_reference_errors += 1)
                has_predicted_child |= !tree.is_xcat[seg]
            end
        end
        has_predicted_child && length(children) > 2 &&
            push!(predicted_multifurcations, vertex)
        if length(children) >= 2
            for first_position in 1:(length(children) - 1)
                first_child = children[first_position]
                1 <= first_child <= nv || continue
                for second_position in (first_position + 1):length(children)
                    second_child = children[second_position]
                    1 <= second_child <= nv || continue
                    norm(tree.vertices[first_child] - tree.vertices[second_child]) <=
                        degenerate_length_cm || continue
                    push!(duplicate_geometric_child_pairs,
                        (vertex, first_child, second_child))
                end
            end
        end
    end

    for vertex in 1:nv
        expected = root_mask[vertex] ? UInt8(0) : UInt8(1)
        child_references[vertex] == expected || (child_reference_errors += 1)
        if root_mask[vertex]
            tree.incoming_segment[vertex] == 0 || (parent_segment_errors += 1)
        elseif !(1 <= tree.incoming_segment[vertex] <= ns)
            parent_segment_errors += 1
        end
    end

    visited = falses(nv)
    repeated_or_cyclic_references = 0
    stack = copy(roots)
    while !isempty(stack)
        vertex = pop!(stack)
        if visited[vertex]
            repeated_or_cyclic_references += 1
            continue
        end
        visited[vertex] = true
        for child in tree.children[vertex]
            1 <= child <= nv && push!(stack, child)
        end
    end
    reachable_vertices = count(visited)
    valid = length(roots) == 1 && reachable_vertices == nv && ns == max(nv - 1, 0) &&
        parent_segment_errors == 0 && child_reference_errors == 0 &&
        repeated_or_cyclic_references == 0 && degenerate_segments == 0 &&
        terminal_count_errors == 0 &&
        declared_root_errors == 0 &&
        isempty(predicted_multifurcations) &&
        isempty(duplicate_geometric_child_pairs)
    return (
        valid=valid,
        vertices=nv,
        segments=ns,
        roots=length(roots),
        reachable_vertices=reachable_vertices,
        parent_segment_errors=parent_segment_errors,
        child_reference_errors=child_reference_errors,
        repeated_or_cyclic_references=repeated_or_cyclic_references,
        degenerate_segments=degenerate_segments,
        terminal_count_errors=terminal_count_errors,
        max_children=max_children,
        declared_root_errors=declared_root_errors,
        predicted_multifurcations=predicted_multifurcations,
        duplicate_geometric_child_pairs=duplicate_geometric_child_pairs,
    )
end

function assert_tree_topology!(tree::GrowthTree; kwargs...)
    audit = tree_topology_audit(tree; kwargs...)
    audit.valid && return audit
    error("invalid topology for $(tree.name): roots=$(audit.roots), reachable=$(audit.reachable_vertices)/$(audit.vertices), " *
          "parent_segment_errors=$(audit.parent_segment_errors), child_reference_errors=$(audit.child_reference_errors), " *
          "repeated_or_cyclic=$(audit.repeated_or_cyclic_references), degenerate=$(audit.degenerate_segments), " *
          "terminal_count_errors=$(audit.terminal_count_errors), " *
          "declared_root_errors=$(audit.declared_root_errors), " *
          "predicted_multifurcations=$(length(audit.predicted_multifurcations)), " *
          "duplicate_geometric_child_pairs=$(length(audit.duplicate_geometric_child_pairs))")
end

"""
    _strict_murray_propagate!(tree, start_vertex; gamma=3.0, added=1)

Walk from start_vertex up to root. Increment subtree_terminal_count by `added`
at every ancestor (including start_vertex itself). Recompute each predicted
segment diameter as:
    d = d_term × N^(1/γ)
where N is the updated subtree terminal count at that segment's end vertex.

Fixed XCAT diameters remain supplied anatomy. Their Murray capacities are hard
constraints checked before insertion rather than values that growth may alter.
"""
function _strict_murray_propagate!(tree::GrowthTree, start_vertex::Int;
        gamma::Float64=3.0,
        added::Int=1,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf)
    v = start_vertex
    while v != 0
        tree.subtree_terminal_count[v] += added
        seg = tree.incoming_segment[v]
        if seg != 0 && !tree.is_xcat[seg]
            n = tree.subtree_terminal_count[v]
            tree.segment_diameter_cm[seg] = murray_diameter_from_terminals(n, tree.terminal_diameter_cm;
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=transition_diameter_cm)
        end
        v = tree.parent_vertex[v]
    end
    return nothing
end

_branch_terminals(tree::GrowthTree) = [i for i in eachindex(tree.vertices) if isempty(tree.children[i])]

"""
Return leaf vertices that have an incoming segment. Fixed XCAT outlets can be
excluded when auditing predicted terminal beds.
"""
function _eligible_terminal_vertices(tree::GrowthTree; skip_xcat::Bool=false)
    terminals = Int[]
    for vertex in eachindex(tree.vertices)
        isempty(tree.children[vertex]) || continue
        segment = tree.incoming_segment[vertex]
        segment == 0 && continue
        skip_xcat && tree.is_xcat[segment] && continue
        push!(terminals, vertex)
    end
    return terminals
end

function _validate_murray_params(terminal_diameter_cm::Float64, gamma::Float64,
                                 proximal_gamma::Float64, transition_diameter_cm::Float64)
    terminal_diameter_cm > 0.0 || error("terminal_diameter_cm must be positive")
    gamma > 0.0 || error("gamma must be positive")
    proximal_gamma > 0.0 || error("proximal_gamma must be positive")
    (transition_diameter_cm > 0.0 || isinf(transition_diameter_cm)) ||
        error("transition_diameter_cm must be positive or Inf")
    return nothing
end

function _use_piecewise_murray(terminal_diameter_cm::Float64, transition_diameter_cm::Float64)
    return isfinite(transition_diameter_cm)
end

function _effective_murray_transition(terminal_diameter_cm::Float64, transition_diameter_cm::Float64)
    return max(terminal_diameter_cm, transition_diameter_cm)
end

"""
    murray_diameter_from_terminals(n, terminal_diameter_cm; gamma=3.0,
        proximal_gamma=gamma, transition_diameter_cm=Inf)

Return the diameter implied by `n` terminal beds. Defaults recover the usual
single-exponent Murray relation. When `transition_diameter_cm` is finite and
at least as large as `terminal_diameter_cm`, diameters up to the transition use
`gamma`; larger conduit/proximal diameters use `proximal_gamma`, continuously.
"""
function murray_diameter_from_terminals(n::Real, terminal_diameter_cm::Float64;
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf)
    _validate_murray_params(terminal_diameter_cm, gamma, proximal_gamma, transition_diameter_cm)
    n_float = Float64(n)
    n_float <= 0.0 && return 0.0
    if !_use_piecewise_murray(terminal_diameter_cm, transition_diameter_cm)
        return terminal_diameter_cm * n_float^(1.0 / gamma)
    end
    effective_transition_cm = _effective_murray_transition(terminal_diameter_cm, transition_diameter_cm)
    n_transition = (effective_transition_cm / terminal_diameter_cm)^gamma
    if n_float <= n_transition
        return terminal_diameter_cm * n_float^(1.0 / gamma)
    end
    return effective_transition_cm * (n_float / n_transition)^(1.0 / proximal_gamma)
end

"""
    murray_terminal_capacity(diameter_cm, terminal_diameter_cm; gamma=3.0,
        proximal_gamma=gamma, transition_diameter_cm=Inf)

Inverse of `murray_diameter_from_terminals`: estimate how many terminal beds a
vessel of `diameter_cm` can support under the selected diameter law.
"""
function murray_terminal_capacity(diameter_cm::Float64, terminal_diameter_cm::Float64;
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf)
    _validate_murray_params(terminal_diameter_cm, gamma, proximal_gamma, transition_diameter_cm)
    diameter_cm <= 0.0 && return 0.0
    if !_use_piecewise_murray(terminal_diameter_cm, transition_diameter_cm) ||
            diameter_cm <= _effective_murray_transition(terminal_diameter_cm, transition_diameter_cm)
        return (diameter_cm / terminal_diameter_cm)^gamma
    end
    effective_transition_cm = _effective_murray_transition(terminal_diameter_cm, transition_diameter_cm)
    n_transition = (effective_transition_cm / terminal_diameter_cm)^gamma
    return n_transition * (diameter_cm / effective_transition_cm)^proximal_gamma
end

# ── Path helpers ──

function _path_total_length(pts::Vector{SVector{3, Float64}})
    s = 0.0
    for i in 2:length(pts)
        s += norm(pts[i] - pts[i-1])
    end
    return s
end

function _densify_path(pts::Vector{SVector{3, Float64}}, max_seg_cm::Float64)
    length(pts) <= 1 && return pts
    out = SVector{3, Float64}[pts[1]]
    for i in 2:length(pts)
        a = out[end]
        b = pts[i]
        seg_len = norm(b - a)
        if seg_len > max_seg_cm
            n_sub = ceil(Int, seg_len / max_seg_cm)
            for k in 1:n_sub
                t = k / n_sub
                push!(out, (1.0 - t) .* a .+ t .* b)
            end
        else
            push!(out, b)
        end
    end
    return out
end

function _remove_degenerate_path_edges(anchor::SVector{3, Float64},
                                       points::Vector{SVector{3, Float64}})
    cleaned = SVector{3, Float64}[]
    sizehint!(cleaned, length(points))
    previous = anchor
    for point in points
        norm(point - previous) > DEGENERATE_SEGMENT_LENGTH_CM || continue
        push!(cleaned, point)
        previous = point
    end
    return cleaned
end

"""
    _canonicalize_growth_path_prefix(tree, anchor, points)

Remove an exact prefix that already exists as a connected path in `tree` and
move the attachment to the end of that prefix. A routed path may begin by
following an existing parent or daughter edge; representing that shared tube a
second time would create duplicate geometry and incorrect parallel conductance.
Only endpoint matches within the numerical degeneracy tolerance are merged.
Near, crossing, or otherwise ambiguous geometry is left for the finite-radius
clearance test rather than being interpreted as an anastomosis.
"""
function _canonicalize_growth_path_prefix(
        tree::GrowthTree,
        anchor::GrowthAnchor,
        points::Vector{SVector{3, Float64}};
        tolerance_cm::Float64=DEGENERATE_SEGMENT_LENGTH_CM)
    isfinite(tolerance_cm) && tolerance_cm >= 0.0 ||
        error("growth-prefix tolerance must be finite and nonnegative")
    current_anchor = anchor
    consumed = 0
    for point in points
        adjacent_vertices = if current_anchor.segment != 0
            segment = current_anchor.segment
            Int[tree.segment_start[segment], tree.segment_end[segment]]
        else
            vertex = current_anchor.vertex
            neighbors = Int[]
            tree.parent_vertex[vertex] != 0 &&
                push!(neighbors, tree.parent_vertex[vertex])
            append!(neighbors, tree.children[vertex])
            neighbors
        end
        matches = Int[vertex for vertex in adjacent_vertices
            if norm(tree.vertices[vertex] - point) <= tolerance_cm]
        isempty(matches) && break
        length(matches) == 1 ||
            error("growth route has an ambiguous existing-tree prefix at $(point); " *
                  "matching adjacent vertices=$(matches)")
        vertex = only(matches)
        current_anchor = GrowthAnchor(vertex, 0, tree.vertices[vertex])
        consumed += 1
    end
    remaining = consumed == length(points) ? SVector{3, Float64}[] :
        copy(points[(consumed + 1):end])
    return current_anchor, remaining, consumed
end

"""
    _trim_growth_route_prefix(anchor_point, points)

Connect an off-graph vascular anchor to the closest projection on its routed
polyline and discard the route prefix before that projection. This is the
minimum Euclidean connector to the fixed route. It prevents the nearest graph
node from introducing an artificial out-and-back edge when the anchor lies on
a later route segment.
"""
function _trim_growth_route_prefix(
        anchor_point::SVector{3, Float64},
        points::Vector{SVector{3, Float64}})
    length(points) <= 1 && return copy(points)
    best_distance_cm = norm(points[1] - anchor_point)
    best_segment = 0
    best_fraction = 0.0
    best_projection = points[1]
    for segment in 1:(length(points) - 1)
        a = points[segment]
        b = points[segment + 1]
        ab = b - a
        denominator = dot(ab, ab)
        fraction = denominator <= DEGENERATE_SEGMENT_LENGTH2_CM ? 0.0 :
            clamp(dot(anchor_point - a, ab) / denominator, 0.0, 1.0)
        projection = a + fraction * ab
        distance_cm = norm(projection - anchor_point)
        tolerance_cm = 64.0 * eps(Float64) *
            max(best_distance_cm, distance_cm, 1.0)
        is_better = distance_cm < best_distance_cm - tolerance_cm
        is_later_tie = abs(distance_cm - best_distance_cm) <= tolerance_cm &&
            (segment > best_segment ||
             (segment == best_segment && fraction > best_fraction))
        if is_better || is_later_tie
            best_distance_cm = distance_cm
            best_segment = segment
            best_fraction = fraction
            best_projection = projection
        end
    end
    best_segment == 0 && return copy(points)
    trimmed = SVector{3, Float64}[]
    next_point = points[best_segment + 1]
    if norm(best_projection - anchor_point) > DEGENERATE_SEGMENT_LENGTH_CM &&
            norm(best_projection - next_point) > DEGENERATE_SEGMENT_LENGTH_CM
        push!(trimmed, best_projection)
    end
    append!(trimmed, points[(best_segment + 1):end])
    return _remove_degenerate_path_edges(anchor_point, trimmed)
end

function _growth_anchor_reference_distances_cm(
        tree::GrowthTree, anchor::GrowthAnchor)
    distances = Dict{Int, Float64}()
    if anchor.segment == 0
        current = anchor.vertex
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

    segment = anchor.segment
    start_vertex = tree.segment_start[segment]
    end_vertex = tree.segment_end[segment]
    distances[end_vertex] = norm(anchor.point - tree.vertices[end_vertex])
    current = start_vertex
    distance_cm = norm(anchor.point - tree.vertices[start_vertex])
    while current > 0
        distances[current] = distance_cm
        parent = tree.parent_vertex[current]
        parent == 0 && break
        distance_cm += norm(tree.vertices[current] - tree.vertices[parent])
        current = parent
    end
    return distances
end

function _growth_anchor_to_vertex_distance_cm(
        tree::GrowthTree,
        reference_distances::Dict{Int, Float64},
        vertex::Int,
        cache::Dict{Int, Float64})
    haskey(cache, vertex) && return cache[vertex]
    current = vertex
    distance_cm = 0.0
    while current > 0 && !haskey(reference_distances, current)
        parent = tree.parent_vertex[current]
        if parent == 0
            current = 0
            break
        end
        distance_cm += norm(tree.vertices[current] - tree.vertices[parent])
        current = parent
    end
    result = current == 0 ? Inf : distance_cm + reference_distances[current]
    cache[vertex] = result
    return result
end

function _growth_segment_aabbs_may_collide(
        a0::SVector{3, Float64}, a1::SVector{3, Float64},
        b0::SVector{3, Float64}, b1::SVector{3, Float64},
        clearance_cm::Float64)
    for axis in 1:3
        gap = max(min(a0[axis], a1[axis]), min(b0[axis], b1[axis])) -
              min(max(a0[axis], a1[axis]), max(b0[axis], b1[axis]))
        gap > clearance_cm && return false
    end
    return true
end

function _growth_point_inside_xcat_capsule(
        tree::GrowthTree,
        point::SVector{3, Float64},
        candidate_radius_cm::Float64,
        obstacle_radii_cm::Vector{Float64};
        segment_index=nothing,
        candidate_segments_override=nothing,
        maximum_xcat_radius_cm::Union{Nothing,Float64}=nothing,
        relative_tolerance::Float64=1.0e-9)
    maximum_radius_cm = if maximum_xcat_radius_cm === nothing
        result = -Inf
        for segment in eachindex(tree.segment_start)
            tree.is_xcat[segment] || continue
            result = max(result, obstacle_radii_cm[segment])
        end
        result
    else
        maximum_xcat_radius_cm
    end
    isfinite(maximum_radius_cm) || return false
    maximum_clearance_cm = candidate_radius_cm + maximum_radius_cm
    padding = SVector(
        maximum_clearance_cm, maximum_clearance_cm, maximum_clearance_cm)
    candidates = candidate_segments_override === nothing ?
        (segment_index === nothing ? eachindex(tree.segment_start) :
            _segment_index_aabb_candidates(
                segment_index, point - padding, point + padding)) :
        candidate_segments_override
    for segment in candidates
        tree.is_xcat[segment] || continue
        obstacle_a = tree.vertices[tree.segment_start[segment]]
        obstacle_b = tree.vertices[tree.segment_end[segment]]
        clearance_cm = candidate_radius_cm + obstacle_radii_cm[segment]
        _distance_point_segment_cm(point, obstacle_a, obstacle_b) <
            clearance_cm * (1.0 - relative_tolerance) && return true
    end
    return false
end

function _growth_quadratic_sublevel_interval(
        offset::SVector{3, Float64},
        direction::SVector{3, Float64},
        radius_cm::Float64)
    quadratic = dot(direction, direction)
    linear = 2.0 * dot(offset, direction)
    constant = dot(offset, offset) - radius_cm^2
    scale = max(quadratic, abs(linear), abs(constant), radius_cm^2, 1.0)
    tolerance = 128.0 * eps(Float64) * scale
    if quadratic <= tolerance
        return constant <= tolerance ? (0.0, 1.0) : nothing
    end
    discriminant = linear^2 - 4.0 * quadratic * constant
    discriminant < -tolerance && return nothing
    root = sqrt(max(discriminant, 0.0))
    lo = max(0.0, (-linear - root) / (2.0 * quadratic))
    hi = min(1.0, (-linear + root) / (2.0 * quadratic))
    return lo <= hi + 128.0 * eps(Float64) ? (lo, hi) : nothing
end

"""
Return the candidate-edge parameter interval whose centerline lies inside a
finite-radius capsule around an existing segment. A capsule is convex, so its
intersection with a line segment is one closed interval (or empty).
"""
function _growth_segment_capsule_parameter_interval(
        candidate_a::SVector{3, Float64},
        candidate_b::SVector{3, Float64},
        obstacle_a::SVector{3, Float64},
        obstacle_b::SVector{3, Float64},
    clearance_cm::Float64)
    direction = candidate_b - candidate_a
    found_interval = false
    interval_lo = Inf
    interval_hi = -Inf
    for center in (obstacle_a, obstacle_b)
        interval = _growth_quadratic_sublevel_interval(
            candidate_a - center, direction, clearance_cm)
        if interval !== nothing
            found_interval = true
            interval_lo = min(interval_lo, interval[1])
            interval_hi = max(interval_hi, interval[2])
        end
    end

    obstacle_direction = obstacle_b - obstacle_a
    obstacle_length2_cm = dot(obstacle_direction, obstacle_direction)
    if obstacle_length2_cm > DEGENERATE_SEGMENT_LENGTH2_CM
        offset = candidate_a - obstacle_a
        projection_start = dot(offset, obstacle_direction) / obstacle_length2_cm
        projection_rate = dot(direction, obstacle_direction) / obstacle_length2_cm
        projection_tolerance = 128.0 * eps(Float64)
        projection_interval = if abs(projection_rate) <= projection_tolerance
            -projection_tolerance <= projection_start <= 1.0 + projection_tolerance ?
                (0.0, 1.0) : nothing
        else
            first_crossing = -projection_start / projection_rate
            second_crossing = (1.0 - projection_start) / projection_rate
            lo = max(0.0, min(first_crossing, second_crossing))
            hi = min(1.0, max(first_crossing, second_crossing))
            lo <= hi + projection_tolerance ? (lo, hi) : nothing
        end
        if projection_interval !== nothing
            perpendicular_offset = offset - projection_start * obstacle_direction
            perpendicular_direction = direction - projection_rate * obstacle_direction
            radial_interval = _growth_quadratic_sublevel_interval(
                perpendicular_offset, perpendicular_direction, clearance_cm)
            if radial_interval !== nothing
                lo = max(projection_interval[1], radial_interval[1])
                hi = min(projection_interval[2], radial_interval[2])
                if lo <= hi + projection_tolerance
                    found_interval = true
                    interval_lo = min(interval_lo, lo)
                    interval_hi = max(interval_hi, hi)
                end
            end
        end
    end

    found_interval || return nothing
    # The sphere and cylinder pieces form one convex capsule. Taking the outer
    # endpoints also absorbs roundoff-sized gaps where those pieces meet.
    return (interval_lo, interval_hi)
end

function _growth_direct_junction_is_resolved(
        tree::GrowthTree,
        anchor::GrowthAnchor,
        candidate_end::SVector{3, Float64},
        obstacle_segment::Int,
        clearance_cm::Float64;
        relative_tolerance::Float64=1.0e-9)
    junction = anchor.point
    obstacle_rays = Tuple{SVector{3, Float64}, Bool}[]
    if anchor.segment == obstacle_segment
        start_vertex = tree.segment_start[obstacle_segment]
        end_vertex = tree.segment_end[obstacle_segment]
        push!(obstacle_rays, (
            tree.vertices[start_vertex],
            tree.incoming_segment[start_vertex] != 0,
        ))
        push!(obstacle_rays, (
            tree.vertices[end_vertex],
            !isempty(tree.children[end_vertex]),
        ))
    elseif anchor.segment == 0
        start_vertex = tree.segment_start[obstacle_segment]
        end_vertex = tree.segment_end[obstacle_segment]
        if start_vertex == anchor.vertex
            push!(obstacle_rays, (
                tree.vertices[end_vertex],
                !isempty(tree.children[end_vertex]),
            ))
        elseif end_vertex == anchor.vertex
            push!(obstacle_rays, (
                tree.vertices[start_vertex],
                tree.incoming_segment[start_vertex] != 0,
            ))
        else
            return nothing
        end
    else
        return nothing
    end

    candidate_vector = candidate_end - junction
    candidate_length_cm = norm(candidate_vector)
    candidate_length_cm > DEGENERATE_SEGMENT_LENGTH_CM || return false
    candidate_direction = candidate_vector / candidate_length_cm
    for (obstacle_far, ray_continues) in obstacle_rays
        obstacle_vector = obstacle_far - junction
        obstacle_length_cm = norm(obstacle_vector)
        obstacle_length_cm > DEGENERATE_SEGMENT_LENGTH_CM || continue
        obstacle_direction = obstacle_vector / obstacle_length_cm
        cosine = clamp(dot(candidate_direction, obstacle_direction), -1.0, 1.0)
        sine_half_angle = sqrt(max(0.0, 0.5 * (1.0 - cosine)))
        # Parallel rays never leave one another's capsule. They represent a
        # duplicated/retracing tube, not a resolved vascular junction.
        sine_half_angle > 64.0 * eps(Float64) || return false
        separation_length_cm = clearance_cm / (2.0 * sine_half_angle)
        # A short candidate edge must carry unresolved separation into its next
        # edge through the path-depth fallback below. A short obstacle ray may
        # delegate that unresolved separation only to a real continuation edge,
        # which is checked on its own topological gap. If the short ray ends at
        # a terminal, accepting it would bury that terminal inside the daughter
        # lumen and create two geometrically indistinguishable outlets.
        candidate_length_cm >= separation_length_cm *
                (1.0 - relative_tolerance) || return false
        if obstacle_length_cm < separation_length_cm *
                (1.0 - relative_tolerance)
            ray_continues || return false
            continue
        end
        candidate_start = junction +
            separation_length_cm * candidate_direction
        obstacle_start = junction +
            separation_length_cm * obstacle_direction
        _distance_segment_segment_cm(
            candidate_start, candidate_end, obstacle_start, obstacle_far) >=
            clearance_cm * (1.0 - relative_tolerance) || return false
    end
    return true
end

"""
Return whether two finite edges that meet at `junction` have separated beyond
their intentional connected-lumen neighborhood.

For rays with included angle `theta`, points at equal arclength `s` from the
junction are `2s*sin(theta/2)` apart. The connected capsule overlap therefore
ends at `s = clearance_cm / (2sin(theta/2))`. Both finite edges must reach that
distance, and their remaining distal portions must obey ordinary radius-sum
clearance. Parallel, retracing rays never resolve.
"""
function _growth_direct_connected_edges_are_resolved(
        first_far::SVector{3, Float64},
        junction::SVector{3, Float64},
        second_far::SVector{3, Float64},
        clearance_cm::Float64;
        relative_tolerance::Float64=1.0e-9)
    first_vector = first_far - junction
    second_vector = second_far - junction
    first_length_cm = norm(first_vector)
    second_length_cm = norm(second_vector)
    first_length_cm > DEGENERATE_SEGMENT_LENGTH_CM || return false
    second_length_cm > DEGENERATE_SEGMENT_LENGTH_CM || return false

    first_direction = first_vector / first_length_cm
    second_direction = second_vector / second_length_cm
    cosine = clamp(dot(first_direction, second_direction), -1.0, 1.0)
    sine_half_angle = sqrt(max(0.0, 0.5 * (1.0 - cosine)))
    sine_half_angle > 64.0 * eps(Float64) || return false
    separation_length_cm = clearance_cm / (2.0 * sine_half_angle)
    first_length_cm >= separation_length_cm *
        (1.0 - relative_tolerance) || return false
    second_length_cm >= separation_length_cm *
        (1.0 - relative_tolerance) || return false

    first_checked = junction + separation_length_cm * first_direction
    second_checked = junction + separation_length_cm * second_direction
    return _distance_segment_segment_cm(
        first_checked, first_far, second_checked, second_far) >=
        clearance_cm * (1.0 - relative_tolerance)
end

"""
    _growth_path_compact_collisions(tree, anchor, points; segment_index=nothing)

Return existing compact-tree segments whose finite-radius capsules overlap a
proposed path outside the connected tubular neighborhood of its attachment.
For a candidate edge at path depth `s` and an existing edge at tree-path gap
`g`, contact with `s + g <= r_new + r_old` belongs to one continuous vascular
junction. Any overlap beyond that local neighborhood is a physical collision.
"""
function _growth_path_compact_collisions(
        tree::GrowthTree,
        anchor::GrowthAnchor,
        points::Vector{SVector{3, Float64}};
        candidate_radius_cm::Float64=0.5 * tree.terminal_diameter_cm,
        segment_index=nothing,
        obstacle_radii_cm=nothing,
        maximum_obstacle_radius_cm=nothing,
        maximum_xcat_radius_cm=nothing,
        candidate_segments_override=nothing,
        obstacle_radii_validated::Bool=false,
        relative_tolerance::Float64=1.0e-9)
    isempty(tree.segment_start) && return Int[]
    0.0 <= relative_tolerance < 1.0 ||
        error("growth-clearance relative_tolerance must be in [0, 1)")
    segment_index !== nothing &&
        length(segment_index.ax) != length(tree.segment_start) &&
        error("growth-clearance segment index is stale")
    candidate_segments_override !== nothing &&
        !all(segment -> 1 <= segment <= length(tree.segment_start),
            candidate_segments_override) &&
        error("growth-clearance candidate override contains an invalid segment")

    isfinite(candidate_radius_cm) && candidate_radius_cm > 0.0 ||
        error("growth candidate radius must be finite and positive")
    radii_cm = obstacle_radii_cm === nothing ?
        0.5 .* tree.segment_diameter_cm : obstacle_radii_cm
    length(radii_cm) == length(tree.segment_start) ||
        error("growth-tree obstacle radii must match the tree segments")
    obstacle_radii_validated ||
        all(isfinite(radius) && radius > 0.0 for radius in radii_cm) ||
        error("growth-tree obstacle radii must be finite and positive")
    maximum_radius_cm = maximum_obstacle_radius_cm === nothing ?
        maximum(radii_cm) : Float64(maximum_obstacle_radius_cm)
    maximum_xcat_cm = if maximum_xcat_radius_cm === nothing
        maximum((radii_cm[segment] for segment in eachindex(tree.segment_start)
            if tree.is_xcat[segment]); init=-Inf)
    else
        Float64(maximum_xcat_radius_cm)
    end
    maximum_clearance_cm = candidate_radius_cm + maximum_radius_cm
    reference_distances = _growth_anchor_reference_distances_cm(tree, anchor)
    vertex_distance_cache = Dict{Int, Float64}()
    compact_gap_cache = Dict{Int, Float64}()
    collisions = BitSet()
    previous = anchor.point
    start_depth_cm = 0.0
    xcat_exit_prefix_active = _growth_point_inside_xcat_capsule(
        tree, previous, candidate_radius_cm, radii_cm;
        segment_index=segment_index,
        candidate_segments_override=candidate_segments_override,
        maximum_xcat_radius_cm=maximum_xcat_cm,
        relative_tolerance=relative_tolerance)

    for point in points
        edge_length_cm = norm(point - previous)
        edge_length_cm > DEGENERATE_SEGMENT_LENGTH_CM || continue
        broadphase_padding = SVector(
            maximum_clearance_cm, maximum_clearance_cm, maximum_clearance_cm)
        lo = min.(previous, point) - broadphase_padding
        hi = max.(previous, point) + broadphase_padding
        candidates = candidate_segments_override === nothing ?
            (segment_index === nothing ? eachindex(tree.segment_start) :
                _segment_index_aabb_candidates(segment_index, lo, hi)) :
            candidate_segments_override
        parameter_tolerance = max(relative_tolerance, 128.0 * eps(Float64))
        xcat_intervals = Dict{Int,Tuple{Float64,Float64}}()
        xcat_allowed_until = -Inf
        if xcat_exit_prefix_active
            ordered_intervals = Tuple{Float64,Float64,Int}[]
            for segment in candidates
                tree.is_xcat[segment] || continue
                obstacle_a = tree.vertices[tree.segment_start[segment]]
                obstacle_b = tree.vertices[tree.segment_end[segment]]
                clearance_cm = (candidate_radius_cm + radii_cm[segment]) *
                    (1.0 - relative_tolerance)
                interval = _growth_segment_capsule_parameter_interval(
                    previous, point, obstacle_a, obstacle_b, clearance_cm)
                interval === nothing && continue
                xcat_intervals[segment] = interval
                push!(ordered_intervals, (interval[1], interval[2], segment))
            end
            sort!(ordered_intervals; by=first)
            xcat_allowed_until = 0.0
            for (interval_start, interval_end, _) in ordered_intervals
                interval_start <= xcat_allowed_until + parameter_tolerance || break
                xcat_allowed_until = max(xcat_allowed_until, interval_end)
            end
        end
        for segment in candidates
            obstacle_a = tree.vertices[tree.segment_start[segment]]
            obstacle_b = tree.vertices[tree.segment_end[segment]]
            clearance_cm = candidate_radius_cm + radii_cm[segment]
            _growth_segment_aabbs_may_collide(
                previous, point, obstacle_a, obstacle_b, clearance_cm) || continue
            if start_depth_cm <= DEGENERATE_SEGMENT_LENGTH_CM
                direct_junction_resolved = _growth_direct_junction_is_resolved(
                    tree, anchor, point, segment, clearance_cm;
                    relative_tolerance=relative_tolerance)
                direct_junction_resolved === true && continue
            end
            compact_gap_cm = get!(compact_gap_cache, segment) do
                segment == anchor.segment && return 0.0
                min(
                    _growth_anchor_to_vertex_distance_cm(
                        tree, reference_distances,
                        tree.segment_start[segment], vertex_distance_cache),
                    _growth_anchor_to_vertex_distance_cm(
                        tree, reference_distances,
                        tree.segment_end[segment], vertex_distance_cache),
                )
            end
            local_allowance_cm = max(
                clearance_cm - (start_depth_cm + compact_gap_cm), 0.0)
            checked_a = if local_allowance_cm >=
                    edge_length_cm * (1.0 - relative_tolerance)
                continue
            elseif local_allowance_cm > 0.0
                previous + (local_allowance_cm / edge_length_cm) *
                    (point - previous)
            else
                previous
            end
            _growth_segment_aabbs_may_collide(
                checked_a, point, obstacle_a, obstacle_b, clearance_cm) || continue
            centerline_distance_cm = _distance_segment_segment_cm(
                checked_a, point, obstacle_a, obstacle_b)
            centerline_distance_cm < clearance_cm *
                (1.0 - relative_tolerance) || continue
            # A daughter centerline originates inside its supplied parent
            # lumen. Preserve that one contiguous exit neighborhood; once the
            # route has cleared every fixed XCAT capsule, later re-entry is a
            # nonlocal crossing and is rejected normally.
            if tree.is_xcat[segment] && xcat_exit_prefix_active &&
                    haskey(xcat_intervals, segment) &&
                    xcat_intervals[segment][1] <=
                        xcat_allowed_until + parameter_tolerance
                continue
            end
            push!(collisions, segment)
        end
        start_depth_cm += edge_length_cm
        previous = point
        xcat_exit_prefix_active = xcat_exit_prefix_active &&
            xcat_allowed_until >= 1.0 - parameter_tolerance
    end

    # Every proposed path endpoint is a newly committed terminal at growth
    # time. Intermediate edges may traverse their connected attachment lumen,
    # but a terminal centerline may not finish inside any pre-existing capsule.
    # This also makes the invariant monotone under later Murray-radius shrinkage.
    endpoint_padding = SVector(
        maximum_clearance_cm, maximum_clearance_cm, maximum_clearance_cm)
    endpoint_candidates = candidate_segments_override === nothing ?
        (segment_index === nothing ? eachindex(tree.segment_start) :
            _segment_index_aabb_candidates(
                segment_index, previous - endpoint_padding,
                previous + endpoint_padding)) :
        candidate_segments_override
    for segment in endpoint_candidates
        obstacle_a = tree.vertices[tree.segment_start[segment]]
        obstacle_b = tree.vertices[tree.segment_end[segment]]
        clearance_cm = candidate_radius_cm + radii_cm[segment]
        _distance_point_segment_cm(previous, obstacle_a, obstacle_b) <
            clearance_cm * (1.0 - relative_tolerance) || continue
        push!(collisions, segment)
    end
    return collect(collisions)
end

function _growth_path_external_tree_collisions(
        anchor_point::SVector{3, Float64},
        points::Vector{SVector{3, Float64}},
        candidate_radius_cm::Float64,
        external_obstacles;
        relative_tolerance::Float64=1.0e-9)
    collisions = NamedTuple[]
    previous = anchor_point
    for point in points
        norm(point - previous) > DEGENERATE_SEGMENT_LENGTH_CM || continue
        for obstacle in external_obstacles
            obstacle_tree = obstacle.tree
            isempty(obstacle_tree.segment_start) && continue
            maximum_clearance_cm = candidate_radius_cm +
                obstacle.maximum_radius_cm
            padding = SVector(maximum_clearance_cm, maximum_clearance_cm,
                maximum_clearance_cm)
            lo = min.(previous, point) - padding
            hi = max.(previous, point) + padding
            candidates = _segment_index_aabb_candidates(
                obstacle.segment_index, lo, hi)
            for segment in candidates
                obstacle_a = obstacle_tree.vertices[
                    obstacle_tree.segment_start[segment]]
                obstacle_b = obstacle_tree.vertices[
                    obstacle_tree.segment_end[segment]]
                clearance_cm = candidate_radius_cm +
                    obstacle.radii_cm[segment]
                _growth_segment_aabbs_may_collide(
                    previous, point, obstacle_a, obstacle_b,
                    clearance_cm) || continue
                centerline_distance_cm = _distance_segment_segment_cm(
                    previous, point, obstacle_a, obstacle_b)
                centerline_distance_cm < clearance_cm *
                    (1.0 - relative_tolerance) || continue
                push!(collisions, (
                    other_tree=obstacle.name,
                    other_segment=segment,
                    centerline_distance_cm=centerline_distance_cm,
                    radius_sum_cm=clearance_cm,
                    candidate_start=previous,
                    candidate_stop=point,
                    obstacle_start=obstacle_a,
                    obstacle_stop=obstacle_b,
                ))
            end
        end
        previous = point
    end
    return collisions
end

function _growth_point_external_tree_collisions(
        point::SVector{3, Float64}, candidate_radius_cm::Float64,
        external_obstacles; relative_tolerance::Float64=1.0e-9)
    collisions = NamedTuple[]
    for obstacle in external_obstacles
        obstacle_tree = obstacle.tree
        isempty(obstacle_tree.segment_start) && continue
        padding_cm = candidate_radius_cm + obstacle.maximum_radius_cm
        padding = SVector(padding_cm, padding_cm, padding_cm)
        candidates = _segment_index_aabb_candidates(
            obstacle.segment_index, point - padding, point + padding)
        for segment in candidates
            obstacle_a = obstacle_tree.vertices[
                obstacle_tree.segment_start[segment]]
            obstacle_b = obstacle_tree.vertices[
                obstacle_tree.segment_end[segment]]
            clearance_cm = candidate_radius_cm + obstacle.radii_cm[segment]
            centerline_distance_cm = _distance_point_segment_cm(
                point, obstacle_a, obstacle_b)
            centerline_distance_cm < clearance_cm *
                (1.0 - relative_tolerance) || continue
            push!(collisions, (
                other_tree=obstacle.name,
                other_segment=segment,
                centerline_distance_cm=centerline_distance_cm,
                radius_sum_cm=clearance_cm,
                candidate_point=point,
                obstacle_start=obstacle_a,
                obstacle_stop=obstacle_b,
            ))
        end
    end
    return collisions
end

function _growth_affected_external_tree_collisions(
        tree::GrowthTree,
        affected_segments,
        external_obstacles;
        relative_tolerance::Float64=1.0e-9)
    collisions = NamedTuple[]
    for affected in affected_segments
        candidate_a = tree.vertices[tree.segment_start[affected]]
        candidate_b = tree.vertices[tree.segment_end[affected]]
        candidate_radius_cm = 0.5 * tree.segment_diameter_cm[affected]
        for obstacle in external_obstacles
            obstacle_tree = obstacle.tree
            isempty(obstacle_tree.segment_start) && continue
            maximum_clearance_cm = candidate_radius_cm +
                obstacle.maximum_radius_cm
            padding = SVector(maximum_clearance_cm, maximum_clearance_cm,
                maximum_clearance_cm)
            candidates = _segment_index_aabb_candidates(
                obstacle.segment_index,
                min.(candidate_a, candidate_b) - padding,
                max.(candidate_a, candidate_b) + padding)
            for segment in candidates
                obstacle_a = obstacle_tree.vertices[
                    obstacle_tree.segment_start[segment]]
                obstacle_b = obstacle_tree.vertices[
                    obstacle_tree.segment_end[segment]]
                clearance_cm = candidate_radius_cm +
                    obstacle.radii_cm[segment]
                _growth_segment_aabbs_may_collide(
                    candidate_a, candidate_b, obstacle_a, obstacle_b,
                    clearance_cm) || continue
                centerline_distance_cm = _distance_segment_segment_cm(
                    candidate_a, candidate_b, obstacle_a, obstacle_b)
                centerline_distance_cm < clearance_cm *
                    (1.0 - relative_tolerance) || continue
                push!(collisions, (
                    affected_segment=affected,
                    other_tree=obstacle.name,
                    other_segment=segment,
                    centerline_distance_cm=centerline_distance_cm,
                    radius_sum_cm=clearance_cm,
                    candidate_start=candidate_a,
                    candidate_stop=candidate_b,
                    obstacle_start=obstacle_a,
                    obstacle_stop=obstacle_b,
                ))
            end
        end
    end
    return collisions
end

"""
Return whether one graph edge is disjoint from every existing compact-tree
capsule. This predicate has no junction exemption: graph routing begins only
after a separately validated source segment has left the connected parent
lumen.
"""
function _growth_graph_edge_has_compact_clearance(
        tree::GrowthTree,
        edge_start::SVector{3, Float64},
        edge_stop::SVector{3, Float64},
        candidate_radius_cm::Float64,
        obstacle_radii_cm::Vector{Float64},
        maximum_obstacle_radius_cm::Float64;
        segment_index=nothing,
        relative_tolerance::Float64=1.0e-9)
    isempty(tree.segment_start) && return true
    padding_cm = candidate_radius_cm + maximum_obstacle_radius_cm
    padding = SVector(padding_cm, padding_cm, padding_cm)
    candidates = segment_index === nothing ? eachindex(tree.segment_start) :
        _segment_index_aabb_candidates(
            segment_index,
            min.(edge_start, edge_stop) - padding,
            max.(edge_start, edge_stop) + padding)
    for segment in candidates
        obstacle_start = tree.vertices[tree.segment_start[segment]]
        obstacle_stop = tree.vertices[tree.segment_end[segment]]
        clearance_cm = candidate_radius_cm + obstacle_radii_cm[segment]
        _growth_segment_aabbs_may_collide(
            edge_start, edge_stop, obstacle_start, obstacle_stop,
            clearance_cm) || continue
        _distance_segment_segment_cm(
            edge_start, edge_stop, obstacle_start, obstacle_stop) >=
            clearance_cm * (1.0 - relative_tolerance) || return false
    end
    return true
end

function _growth_path_has_self_clearance(
        anchor_point::SVector{3, Float64},
        points::Vector{SVector{3, Float64}},
        radius_cm::Float64;
        relative_tolerance::Float64=1.0e-9,
        violation_ref=nothing)
    length(points) <= 1 && return true
    positions = SVector{3, Float64}[anchor_point]
    append!(positions, points)
    depths_cm = zeros(Float64, length(positions))
    for index in 2:length(positions)
        depths_cm[index] = depths_cm[index - 1] +
            norm(positions[index] - positions[index - 1])
    end
    clearance_cm = 2.0 * radius_cm
    edge_count = length(positions) - 1

    for first_edge in 1:(edge_count - 1)
        first_a = positions[first_edge]
        first_b = positions[first_edge + 1]
        for second_edge in (first_edge + 1):edge_count
            second_a = positions[second_edge]
            second_b = positions[second_edge + 1]
            second_length_cm = norm(second_b - second_a)
            if second_edge == first_edge + 1 &&
                    _growth_direct_connected_edges_are_resolved(
                        first_a, first_b, second_b, clearance_cm;
                        relative_tolerance=relative_tolerance)
                continue
            end
            topological_gap_cm = max(
                depths_cm[second_edge] - depths_cm[first_edge + 1], 0.0)
            local_allowance_cm = max(clearance_cm - topological_gap_cm, 0.0)
            checked_a = if local_allowance_cm >=
                    second_length_cm * (1.0 - relative_tolerance)
                continue
            elseif local_allowance_cm > 0.0
                second_a + (local_allowance_cm / second_length_cm) *
                    (second_b - second_a)
            else
                second_a
            end
            _growth_segment_aabbs_may_collide(
                first_a, first_b, checked_a, second_b, clearance_cm) || continue
            centerline_distance_cm = _distance_segment_segment_cm(
                first_a, first_b, checked_a, second_b)
            if centerline_distance_cm <
                    clearance_cm * (1.0 - relative_tolerance)
                violation_ref !== nothing && (violation_ref[] = (
                    first_edge=first_edge,
                    second_edge=second_edge,
                    first_a=first_a,
                    first_b=first_b,
                    second_a=second_a,
                    checked_second_a=checked_a,
                    second_b=second_b,
                    centerline_distance_um=1.0e4 * centerline_distance_cm,
                    clearance_um=1.0e4 * clearance_cm,
                    topological_gap_um=1.0e4 * topological_gap_cm,
                    local_allowance_um=1.0e4 * local_allowance_cm,
                    path=positions,
                ))
                return false
            end
        end
    end

    # Every proposal endpoint is a terminal when committed. The connected-path
    # allowance above permits neighboring polyline edges to share their
    # junction capsule, but it must not permit a short final edge to fold back
    # and leave its terminal inside an earlier edge from the same proposal.
    # Such an endpoint cannot be made physical by later construction.
    terminal_endpoint = positions[end]
    for prior_edge in 1:(edge_count - 1)
        prior_a = positions[prior_edge]
        prior_b = positions[prior_edge + 1]
        endpoint_distance_cm = _distance_point_segment_cm(
            terminal_endpoint, prior_a, prior_b)
        if endpoint_distance_cm < clearance_cm * (1.0 - relative_tolerance)
            violation_ref !== nothing && (violation_ref[] = (
                kind=:buried_terminal_endpoint,
                prior_edge=prior_edge,
                prior_a=prior_a,
                prior_b=prior_b,
                terminal_endpoint=terminal_endpoint,
                endpoint_distance_um=1.0e4 * endpoint_distance_cm,
                clearance_um=1.0e4 * clearance_cm,
                path=positions,
            ))
            return false
        end
    end
    return true
end

function _growth_anchor_transaction_snapshot(
        tree::GrowthTree, anchor::GrowthAnchor)
    old_vertex_count = length(tree.vertices)
    old_segment_count = length(tree.segment_start)
    split_segment = anchor.segment != 0 &&
        _segment_split_is_nondegenerate(tree, anchor.segment, anchor.point) ?
        anchor.segment : 0

    topology_vertex = if split_segment != 0
        tree.segment_start[split_segment]
    elseif anchor.segment == 0
        anchor.vertex
    else
        start_vertex = tree.segment_start[anchor.segment]
        end_vertex = tree.segment_end[anchor.segment]
        norm(anchor.point - tree.vertices[start_vertex]) <=
            norm(anchor.point - tree.vertices[end_vertex]) ? start_vertex : end_vertex
    end
    existing_propagation_start = split_segment != 0 ?
        tree.segment_start[split_segment] : topology_vertex

    count_vertices = Int[]
    diameter_segments = BitSet()
    vertex = existing_propagation_start
    while vertex != 0
        push!(count_vertices, vertex)
        segment = tree.incoming_segment[vertex]
        segment != 0 && !tree.is_xcat[segment] &&
            push!(diameter_segments, segment)
        vertex = tree.parent_vertex[vertex]
    end
    split_segment != 0 && !tree.is_xcat[split_segment] &&
        push!(diameter_segments, split_segment)

    split_end_vertex = split_segment == 0 ? 0 : tree.segment_end[split_segment]
    return (
        vertex_count=old_vertex_count,
        segment_count=old_segment_count,
        topology_vertex=topology_vertex,
        topology_children=copy(tree.children[topology_vertex]),
        split_segment=split_segment,
        split_end_vertex=split_end_vertex,
        split_old_parent=split_segment == 0 ? 0 :
            tree.parent_vertex[split_end_vertex],
        split_old_incoming=split_segment == 0 ? 0 :
            tree.incoming_segment[split_end_vertex],
        split_old_segment_end=split_end_vertex,
        count_vertices=count_vertices,
        count_values=tree.subtree_terminal_count[count_vertices],
        diameter_segments=collect(diameter_segments),
        diameter_values=tree.segment_diameter_cm[collect(diameter_segments)],
    )
end

function _rollback_growth_anchor_transaction!(tree::GrowthTree, snapshot)
    resize!(tree.vertices, snapshot.vertex_count)
    resize!(tree.parent_vertex, snapshot.vertex_count)
    resize!(tree.incoming_segment, snapshot.vertex_count)
    resize!(tree.children, snapshot.vertex_count)
    resize!(tree.subtree_terminal_count, snapshot.vertex_count)
    resize!(tree.segment_start, snapshot.segment_count)
    resize!(tree.segment_end, snapshot.segment_count)
    resize!(tree.segment_diameter_cm, snapshot.segment_count)
    resize!(tree.segment_label, snapshot.segment_count)
    resize!(tree.is_xcat, snapshot.segment_count)

    tree.children[snapshot.topology_vertex] = copy(snapshot.topology_children)
    if snapshot.split_segment != 0
        tree.segment_end[snapshot.split_segment] = snapshot.split_old_segment_end
        tree.parent_vertex[snapshot.split_end_vertex] = snapshot.split_old_parent
        tree.incoming_segment[snapshot.split_end_vertex] = snapshot.split_old_incoming
    end
    for (vertex, value) in zip(snapshot.count_vertices, snapshot.count_values)
        tree.subtree_terminal_count[vertex] = value
    end
    for (segment, value) in
            zip(snapshot.diameter_segments, snapshot.diameter_values)
        tree.segment_diameter_cm[segment] = value
    end
    return nothing
end

function _growth_vertex_root_depth_cm(
        tree::GrowthTree, vertex::Int, cache::Dict{Int, Float64})
    haskey(cache, vertex) && return cache[vertex]
    path = Int[]
    current = vertex
    while current != 0 && !haskey(cache, current)
        push!(path, current)
        current = tree.parent_vertex[current]
    end
    depth_cm = current == 0 ? 0.0 : cache[current]
    for child in reverse(path)
        parent = tree.parent_vertex[child]
        if parent == 0
            depth_cm = 0.0
        else
            depth_cm += norm(tree.vertices[child] - tree.vertices[parent])
        end
        cache[child] = depth_cm
    end
    return cache[vertex]
end

"""
Return whether a committed grown segment's overlap with fixed XCAT anatomy is
part of its one connected initial lumen exit. This mirrors the exact prefix
rule used before insertion, including union across physically overlapping
fixed capsules. Once any preceding grown edge has left that union, later
contact is re-entry and is not local.
"""
function _growth_committed_xcat_exit_overlap_is_local(
        tree::GrowthTree,
        grown_segment::Int,
        xcat_segment::Int,
        radii_cm::AbstractVector{Float64};
        relative_tolerance::Float64=1.0e-9)
    !tree.is_xcat[grown_segment] && tree.is_xcat[xcat_segment] || return false

    chain = Int[grown_segment]
    start_vertex = tree.segment_start[grown_segment]
    while !_anchor_touches_xcat(tree, start_vertex)
        upstream_segment = tree.incoming_segment[start_vertex]
        upstream_segment != 0 && !tree.is_xcat[upstream_segment] || return false
        pushfirst!(chain, upstream_segment)
        start_vertex = tree.segment_start[upstream_segment]
    end

    parameter_tolerance = max(relative_tolerance, 128.0 * eps(Float64))
    prefix_active = true
    for segment in chain
        edge_start = tree.vertices[tree.segment_start[segment]]
        edge_stop = tree.vertices[tree.segment_end[segment]]
        intervals = Tuple{Float64, Float64, Int}[]
        target_interval = nothing
        for obstacle in eachindex(tree.segment_start)
            tree.is_xcat[obstacle] || continue
            clearance_cm = (radii_cm[segment] + radii_cm[obstacle]) *
                (1.0 - relative_tolerance)
            interval = _growth_segment_capsule_parameter_interval(
                edge_start, edge_stop,
                tree.vertices[tree.segment_start[obstacle]],
                tree.vertices[tree.segment_end[obstacle]],
                clearance_cm)
            interval === nothing && continue
            push!(intervals, (interval[1], interval[2], obstacle))
            obstacle == xcat_segment && (target_interval = interval)
        end
        sort!(intervals; by=first)
        allowed_until = 0.0
        for (interval_start, interval_end, _) in intervals
            interval_start <= allowed_until + parameter_tolerance || break
            allowed_until = max(allowed_until, interval_end)
        end
        if segment == grown_segment
            return prefix_active && target_interval !== nothing &&
                target_interval[1] <= allowed_until + parameter_tolerance
        end
        prefix_active = prefix_active &&
            allowed_until >= 1.0 - parameter_tolerance
        prefix_active || return false
    end
    return false
end

"""
Return whether an exact finite-radius overlap between two committed tree
segments is confined to their connected tubular junction neighborhood. The
deeper segment is treated as the candidate, matching the topological ordering
used by the independent compact-tree export audit.
"""
function _growth_committed_overlap_is_local(
        tree::GrowthTree,
        first_segment::Int,
        second_segment::Int,
        clearance_cm::Float64,
        radii_cm::AbstractVector{Float64},
        depth_cache::Dict{Int, Float64};
        relative_tolerance::Float64=1.0e-9)
    if xor(tree.is_xcat[first_segment], tree.is_xcat[second_segment])
        xcat_segment = tree.is_xcat[first_segment] ? first_segment : second_segment
        grown_segment = tree.is_xcat[first_segment] ? second_segment : first_segment
        _growth_committed_xcat_exit_overlap_is_local(
            tree, grown_segment, xcat_segment, radii_cm;
            relative_tolerance=relative_tolerance) && return true
    end
    first_depth_cm = _growth_vertex_root_depth_cm(
        tree, tree.segment_start[first_segment], depth_cache)
    second_depth_cm = _growth_vertex_root_depth_cm(
        tree, tree.segment_start[second_segment], depth_cache)
    candidate, obstacle = if first_depth_cm > second_depth_cm
        (first_segment, second_segment)
    elseif second_depth_cm > first_depth_cm
        (second_segment, first_segment)
    else
        first_segment > second_segment ?
            (first_segment, second_segment) : (second_segment, first_segment)
    end

    attachment = tree.segment_start[candidate]
    candidate_end = tree.vertices[tree.segment_end[candidate]]
    anchor = GrowthAnchor(attachment, 0, tree.vertices[attachment])
    direct_junction_resolved = _growth_direct_junction_is_resolved(
        tree, anchor, candidate_end, obstacle, clearance_cm;
        relative_tolerance=relative_tolerance)
    if tree.segment_start[candidate] == tree.segment_start[obstacle]
        candidate_is_terminal =
            isempty(tree.children[tree.segment_end[candidate]])
        obstacle_is_terminal =
            isempty(tree.children[tree.segment_end[obstacle]])
        junction = tree.vertices[tree.segment_start[candidate]]
        candidate_is_terminal &&
            _distance_point_segment_cm(
                candidate_end, junction,
                tree.vertices[tree.segment_end[obstacle]]) <
                    clearance_cm * (1.0 - relative_tolerance) && return false
        obstacle_is_terminal &&
            _distance_point_segment_cm(
                tree.vertices[tree.segment_end[obstacle]], junction,
                candidate_end) <
                    clearance_cm * (1.0 - relative_tolerance) && return false
        # A sibling ray may delegate unresolved junction separation to a real
        # continuation edge. A terminal ray has no continuation: if the exact
        # direct-junction test fails, its endpoint is swallowed by the opposite
        # daughter's enlarged capsule and the Murray update is inadmissible.
        direct_junction_resolved === false &&
            (candidate_is_terminal || obstacle_is_terminal) && return false
    end
    direct_junction_resolved === true && return true

    reference_distances = _growth_anchor_reference_distances_cm(tree, anchor)
    vertex_distance_cache = Dict{Int, Float64}()
    topological_gap_cm = min(
        _growth_anchor_to_vertex_distance_cm(
            tree, reference_distances,
            tree.segment_start[obstacle], vertex_distance_cache),
        _growth_anchor_to_vertex_distance_cm(
            tree, reference_distances,
            tree.segment_end[obstacle], vertex_distance_cache),
    )
    local_allowance_cm = max(clearance_cm - topological_gap_cm, 0.0)
    candidate_start = tree.vertices[attachment]
    candidate_length_cm = norm(candidate_end - candidate_start)
    local_allowance_cm >= candidate_length_cm *
        (1.0 - relative_tolerance) && return true
    checked_start = local_allowance_cm > 0.0 ?
        candidate_start + (local_allowance_cm / candidate_length_cm) *
            (candidate_end - candidate_start) : candidate_start
    obstacle_start = tree.vertices[tree.segment_start[obstacle]]
    obstacle_end = tree.vertices[tree.segment_end[obstacle]]
    return _distance_segment_segment_cm(
        checked_start, candidate_end, obstacle_start, obstacle_end) >=
        clearance_cm * (1.0 - relative_tolerance)
end

struct _GrowthRadiusOverlay{V<:AbstractVector{Float64}} <: AbstractVector{Float64}
    base_radii_cm::V
    tree::GrowthTree
    base_segment_count::Int
    updated_segments::BitSet
end

Base.IndexStyle(::Type{<:_GrowthRadiusOverlay}) = IndexLinear()
Base.size(radii::_GrowthRadiusOverlay) = (length(radii.tree.segment_start),)
Base.length(radii::_GrowthRadiusOverlay) = length(radii.tree.segment_start)
@inline function Base.getindex(radii::_GrowthRadiusOverlay, segment::Int)
    @boundscheck checkbounds(radii, segment)
    if segment > radii.base_segment_count ||
            segment in radii.updated_segments
        return 0.5 * radii.tree.segment_diameter_cm[segment]
    end
    return radii.base_radii_cm[segment]
end

function _growth_compact_collision_detail(
        tree::GrowthTree,
        affected::Int,
        obstacle::Int,
        radii_cm::AbstractVector{Float64},
        affected_set::BitSet,
        depth_cache::Dict{Int, Float64};
        relative_tolerance::Float64)
    affected_a = tree.vertices[tree.segment_start[affected]]
    affected_b = tree.vertices[tree.segment_end[affected]]
    obstacle_a = tree.vertices[tree.segment_start[obstacle]]
    obstacle_b = tree.vertices[tree.segment_end[obstacle]]
    clearance_cm = radii_cm[affected] + radii_cm[obstacle]
    _growth_segment_aabbs_may_collide(
        affected_a, affected_b, obstacle_a, obstacle_b,
        clearance_cm) || return nothing
    centerline_distance_cm = _distance_segment_segment_cm(
        affected_a, affected_b, obstacle_a, obstacle_b)
    centerline_distance_cm < clearance_cm *
        (1.0 - relative_tolerance) || return nothing
    _growth_committed_overlap_is_local(
        tree, affected, obstacle, clearance_cm,
        radii_cm, depth_cache;
        relative_tolerance=relative_tolerance) && return nothing
    pair = minmax(affected, obstacle)
    return (
        first_segment=pair[1],
        second_segment=pair[2],
        first_affected=pair[1] in affected_set,
        second_affected=pair[2] in affected_set,
        first_is_xcat=tree.is_xcat[pair[1]],
        second_is_xcat=tree.is_xcat[pair[2]],
        first_diameter_um=1.0e4 * tree.segment_diameter_cm[pair[1]],
        second_diameter_um=1.0e4 * tree.segment_diameter_cm[pair[2]],
        centerline_distance_um=1.0e4 * centerline_distance_cm,
        radius_sum_um=1.0e4 * clearance_cm,
        surface_clearance_um=1.0e4 *
            (centerline_distance_cm - clearance_cm),
        first_start=tree.vertices[tree.segment_start[pair[1]]],
        first_stop=tree.vertices[tree.segment_end[pair[1]]],
        second_start=tree.vertices[tree.segment_start[pair[2]]],
        second_stop=tree.vertices[tree.segment_end[pair[2]]],
    )
end

"""
Audit every capsule pair that can have changed after a committed insertion and
Murray update. At least one member of a newly introduced violation must be an
enlarged ancestor or a newly appended split/path segment, so this is exact
without rescanning all pairs in the tree.
"""
function _growth_affected_compact_collisions(
        tree::GrowthTree,
        affected_segments::Vector{Int};
        segment_index=nothing,
        indexed_segment_count::Int=length(tree.segment_start),
        radii_cm=nothing,
        maximum_radius_cm=nothing,
        radii_validated::Bool=false,
        gpu_pair_screen=nothing,
        gpu_obstacle_segment_count::Int=indexed_segment_count,
        relative_tolerance::Float64=1.0e-9)
    isempty(affected_segments) && return NamedTuple[]
    0.0 <= relative_tolerance < 1.0 ||
        error("growth-clearance relative_tolerance must be in [0, 1)")
    segment_index !== nothing && length(segment_index.ax) != indexed_segment_count &&
        error("post-Murray growth-clearance segment index is stale")

    radii_cm = radii_cm === nothing ?
        0.5 .* tree.segment_diameter_cm : radii_cm
    length(radii_cm) == length(tree.segment_start) ||
        error("post-Murray growth radius vector must match the tree")
    if !radii_validated
        all(isfinite(radius) && radius > 0.0 for radius in radii_cm) ||
            error("post-Murray growth-tree radii must be finite and positive")
    end
    maximum_radius_cm = maximum_radius_cm === nothing ?
        maximum(radii_cm) : Float64(maximum_radius_cm)
    isfinite(maximum_radius_cm) && maximum_radius_cm > 0.0 ||
        error("post-Murray maximum growth-tree radius must be finite and positive")
    affected_set = BitSet(affected_segments)
    appended_segments = (indexed_segment_count + 1):length(tree.segment_start)
    seen_pairs = Set{Tuple{Int, Int}}()
    depth_cache = Dict{Int, Float64}()
    collisions = NamedTuple[]
    cpu_pairs = Tuple{Int, Int}[]
    gpu_pair_segments = Tuple{Int, Int}[]
    gpu_query_segments = Int[]
    gpu_query_lookup = Dict{Int, Int32}()
    gpu_pair_query = Int32[]
    gpu_pair_obstacle = Int32[]
    can_screen_gpu = gpu_pair_screen !== nothing &&
        segment_index !== nothing && gpu_obstacle_segment_count > 0

    # Enumerate the complete conservative candidate set once. Pairs against an
    # unchanged mirrored obstacle can use a conservative CUDA negative;
    # changed/appended pairs stay in cpu_pairs.
    for affected in affected_segments
        affected_a = tree.vertices[tree.segment_start[affected]]
        affected_b = tree.vertices[tree.segment_end[affected]]
        padding_cm = radii_cm[affected] + maximum_radius_cm
        padding = SVector(padding_cm, padding_cm, padding_cm)
        candidates = BitSet()
        if segment_index === nothing
            union!(candidates, eachindex(tree.segment_start))
        else
            lo = min.(affected_a, affected_b) - padding
            hi = max.(affected_a, affected_b) + padding
            union!(candidates,
                _segment_index_aabb_candidates(segment_index, lo, hi))
            union!(candidates, appended_segments)
        end
        for obstacle in candidates
            obstacle == affected && continue
            pair = minmax(affected, obstacle)
            pair in seen_pairs && continue
            push!(seen_pairs, pair)
            if can_screen_gpu && obstacle <= gpu_obstacle_segment_count &&
                    !(obstacle in affected_set)
                query_index = get!(gpu_query_lookup, affected) do
                    push!(gpu_query_segments, affected)
                    Int32(length(gpu_query_segments))
                end
                push!(gpu_pair_query, query_index)
                push!(gpu_pair_obstacle, Int32(obstacle))
                push!(gpu_pair_segments, (affected, obstacle))
            else
                push!(cpu_pairs, (affected, obstacle))
            end
        end
    end

    if !isempty(gpu_pair_segments)
        query_starts = SVector{3, Float64}[
            tree.vertices[tree.segment_start[segment]]
            for segment in gpu_query_segments]
        query_stops = SVector{3, Float64}[
            tree.vertices[tree.segment_end[segment]]
            for segment in gpu_query_segments]
        query_radii = Float64[
            radii_cm[segment] for segment in gpu_query_segments]
        maybe_collision = gpu_pair_screen(
            query_starts, query_stops, query_radii,
            gpu_pair_query, gpu_pair_obstacle)
        if maybe_collision === nothing
            append!(cpu_pairs, gpu_pair_segments)
        else
            length(maybe_collision) == length(gpu_pair_segments) || error(
                "GPU post-Murray collision screen returned the wrong pair count")
            for pair_index in eachindex(gpu_pair_segments)
                maybe_collision[pair_index] || continue
                affected, obstacle = gpu_pair_segments[pair_index]
                detail = _growth_compact_collision_detail(
                    tree, affected, obstacle, radii_cm,
                    affected_set, depth_cache;
                    relative_tolerance=relative_tolerance)
                detail === nothing || push!(collisions, detail)
            end
            isempty(collisions) || return collisions
        end
    end

    for (affected, obstacle) in cpu_pairs
        detail = _growth_compact_collision_detail(
            tree, affected, obstacle, radii_cm,
            affected_set, depth_cache;
            relative_tolerance=relative_tolerance)
        detail === nothing || push!(collisions, detail)
    end
    return collisions
end

"""
Return the existing segment subtree whose future attachments would all
propagate through `segment`. If one further terminal makes that segment's
Murray radius collide, monotonicity proves every member of this attachment set
is infeasible until geometry or model parameters change.
"""
function _growth_downstream_attachment_segments(
        tree::GrowthTree, segment::Int)
    1 <= segment <= length(tree.segment_start) ||
        error("saturated growth segment $(segment) is outside the tree")
    result = BitSet((segment,))
    stack = Int[tree.segment_end[segment]]
    while !isempty(stack)
        vertex = pop!(stack)
        for child in tree.children[vertex]
            child_segment = tree.incoming_segment[child]
            child_segment != 0 && push!(result, child_segment)
            push!(stack, child)
        end
    end
    return result
end

"""
Return the length of the straight anchor-to-point entry that lies beyond the
connected union of fixed-artery capsules. The daughter radius is included in
each capsule clearance, so a zero result means its centerline has not yet left
the supplied parent lumen. This is the physically meaningful quantity bounded
by the external-entry gap parameter.
"""
function _growth_xcat_exit_excess_length_cm(
        tree::GrowthTree,
        anchor::GrowthAnchor,
        point::SVector{3, Float64},
        candidate_radius_cm::Float64;
        segment_index=nothing,
        obstacle_radii_cm=nothing,
        maximum_xcat_radius_cm=nothing,
        relative_tolerance::Float64=1.0e-9)
    candidate_radius_cm >= 0.0 && isfinite(candidate_radius_cm) ||
        error("candidate radius must be finite and nonnegative")
    edge_length_cm = norm(point - anchor.point)
    edge_length_cm > DEGENERATE_SEGMENT_LENGTH_CM || return 0.0
    radii_cm = obstacle_radii_cm === nothing ?
        0.5 .* tree.segment_diameter_cm : obstacle_radii_cm
    length(radii_cm) == length(tree.segment_start) ||
        error("XCAT exit radius vector must match the tree segments")
    maximum_xcat_cm = maximum_xcat_radius_cm === nothing ? maximum(
        (radii_cm[segment] for segment in eachindex(tree.segment_start)
            if tree.is_xcat[segment]); init=0.0) : Float64(maximum_xcat_radius_cm)
    padding_cm = candidate_radius_cm + maximum_xcat_cm
    padding = SVector(padding_cm, padding_cm, padding_cm)
    candidates = segment_index === nothing ? eachindex(tree.segment_start) :
        _segment_index_aabb_candidates(
            segment_index,
            min.(anchor.point, point) - padding,
            max.(anchor.point, point) + padding)
    intervals = Tuple{Float64, Float64}[]
    for segment in candidates
        tree.is_xcat[segment] || continue
        obstacle_start = tree.vertices[tree.segment_start[segment]]
        obstacle_stop = tree.vertices[tree.segment_end[segment]]
        clearance_cm = (candidate_radius_cm + radii_cm[segment]) *
            (1.0 - relative_tolerance)
        interval = _growth_segment_capsule_parameter_interval(
            anchor.point, point, obstacle_start, obstacle_stop, clearance_cm)
        interval === nothing || push!(intervals, interval)
    end
    sort!(intervals; by=first)
    parameter_tolerance = max(relative_tolerance, 128.0 * eps(Float64))
    allowed_until = 0.0
    for (interval_start, interval_end) in intervals
        interval_start <= allowed_until + parameter_tolerance || break
        allowed_until = max(allowed_until, interval_end)
    end
    return edge_length_cm * max(1.0 - clamp(allowed_until, 0.0, 1.0), 0.0)
end

function _anchor_touches_xcat(tree::GrowthTree, vertex::Int)
    incoming = tree.incoming_segment[vertex]
    incoming != 0 && tree.is_xcat[incoming] && return true
    for child in tree.children[vertex]
        seg = tree.incoming_segment[child]
        seg != 0 && tree.is_xcat[seg] && return true
    end
    return false
end

function _anchor_touches_xcat(tree::GrowthTree, anchor::GrowthAnchor)
    anchor.segment != 0 && return tree.is_xcat[anchor.segment]
    return _anchor_touches_xcat(tree, anchor.vertex)
end

function _anchor_accepts_binary_child(tree::GrowthTree, anchor::GrowthAnchor)
    anchor.segment != 0 && return true
    return length(tree.children[anchor.vertex]) < 2
end

function _add_branch_path!(tree::GrowthTree, anchor::GrowthAnchor,
                           path_points::Vector{SVector{3, Float64}};
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf,
        max_branch_length_cm::Float64=Inf,
        max_segment_length_cm::Float64=0.1,
        domain=nothing,
        max_anchor_gap_cm::Float64=0.0,
        terminal_bifurcation_split_fraction::Float64=0.5,
        segment_index=nothing,
        obstacle_radii_cm=nothing,
        maximum_obstacle_radius_cm=nothing,
        maximum_xcat_radius_cm=nothing,
        obstacle_radii_validated::Bool=false,
        enforce_compact_clearance::Bool=true,
        external_collision_obstacles=(),
        gpu_post_murray_pair_screen=nothing,
        gpu_obstacle_segment_count::Int=length(tree.segment_start),
        rejection_reason_ref=nothing,
        commit_info_ref=nothing)
    commit_info_ref !== nothing && (commit_info_ref[] = nothing)
    isempty(path_points) && return false
    max_segment_length_cm > 0.0 || error("max_segment_length_cm must be positive")
    max_anchor_gap_cm >= 0.0 || error("max_anchor_gap_cm must be nonnegative; pass an explicit finite value for external fixed-vessel entry")
    isfinite(terminal_bifurcation_split_fraction) &&
        0.0 < terminal_bifurcation_split_fraction < 1.0 ||
        error("terminal_bifurcation_split_fraction must be finite and in (0, 1)")

    if !_growth_anchor_matches_tree(tree, anchor)
        rejection_reason_ref !== nothing && (rejection_reason_ref[] = (
            reason=:stale_growth_anchor,
            anchor=anchor,
        ))
        return false
    end

    anchor_point = anchor.point
    local_pts = _remove_degenerate_path_edges(anchor_point, path_points)
    isempty(local_pts) && return false
    anchor, local_pts, _ = _canonicalize_growth_path_prefix(
        tree, anchor, local_pts)
    anchor_point = anchor.point
    local_pts = _remove_degenerate_path_edges(anchor_point, local_pts)
    isempty(local_pts) && return false
    if !_anchor_accepts_binary_child(tree, anchor)
        rejection_reason_ref !== nothing && (rejection_reason_ref[] = (
            reason=:binary_topology_capacity,
            anchor=anchor,
        ))
        return false
    end

    terminal_count_delta = _growth_terminal_count_delta(tree, anchor)
    if terminal_count_delta != 1
        rejection_reason_ref !== nothing && (rejection_reason_ref[] = (
            reason=:would_replace_existing_terminal,
            anchor=anchor,
        ))
        return false
    end
    if !_can_add_terminal_at_anchor(tree, anchor;
            added=terminal_count_delta,
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
        rejection_reason_ref !== nothing && (rejection_reason_ref[] =
            _growth_terminal_capacity_rejection(
                tree, anchor;
                added=terminal_count_delta,
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=transition_diameter_cm))
        return false
    end

    total_len = _path_total_length(vcat([anchor_point], local_pts))
    if isfinite(max_branch_length_cm) && total_len > max_branch_length_cm
        return false
    end

    if domain !== nothing && _anchor_touches_xcat(tree, anchor)
        # The anatomical XCAT seed can be a voxelized vessel centerline adjacent
        # to the route mask. Bound only the free-space bridge after the daughter
        # centerline exits the supplied parent lumen; parent radius is physical
        # anatomy and cannot consume the bridge allowance.
        external_gap_cm = _growth_xcat_exit_excess_length_cm(
            tree, anchor, local_pts[1], 0.5 * tree.terminal_diameter_cm;
            segment_index=segment_index,
            obstacle_radii_cm=obstacle_radii_cm,
            maximum_xcat_radius_cm=maximum_xcat_radius_cm)
        external_gap_cm <= max_anchor_gap_cm * (1.0 + 1.0e-9) || return false
        full_path = _densify_path(vcat([anchor_point], local_pts), max_segment_length_cm)
        if _path_edges_stay_in_domain(domain, full_path)
            local_pts = full_path[2:end]
        else
            local_pts = _densify_path(local_pts, max_segment_length_cm)
            _path_edges_stay_in_domain(domain, local_pts) || return false
        end
    elseif domain === nothing || _point_in_domain(domain, anchor_point)
        full_path = _densify_path(vcat([anchor_point], local_pts), max_segment_length_cm)
        domain !== nothing && !_path_edges_stay_in_domain(domain, full_path) && return false
        local_pts = full_path[2:end]
    else
        # Predicted geometry may not leave and re-enter the route. The only
        # external-entry exception is the explicit fixed-XCAT case above.
        return false
    end

    local_pts = _remove_degenerate_path_edges(anchor_point, local_pts)
    isempty(local_pts) && return false
    if enforce_compact_clearance
        compact_collisions = _growth_path_compact_collisions(
            tree, anchor, local_pts;
            segment_index=segment_index,
            obstacle_radii_cm=obstacle_radii_cm,
            maximum_obstacle_radius_cm=maximum_obstacle_radius_cm,
            maximum_xcat_radius_cm=maximum_xcat_radius_cm,
            obstacle_radii_validated=obstacle_radii_validated)
        if !isempty(compact_collisions)
            collision_preview = first(compact_collisions,
                min(12, length(compact_collisions)))
            rejection_reason_ref !== nothing && (rejection_reason_ref[] = (
                reason=:compact_capsule_overlap,
                collision_count=length(compact_collisions),
                collision_segments=collision_preview,
                collision_details=[(
                    segment=segment,
                    is_xcat=tree.is_xcat[segment],
                    label=tree.segment_label[segment],
                    diameter_um=1.0e4 * tree.segment_diameter_cm[segment],
                    start=tree.vertices[tree.segment_start[segment]],
                    stop=tree.vertices[tree.segment_end[segment]],
                ) for segment in collision_preview],
                anchor=anchor,
                first_path_point=first(local_pts),
                last_path_point=last(local_pts),
            ))
            return false
        end
        self_clearance_violation = Ref{Any}(nothing)
        if !_growth_path_has_self_clearance(
                anchor_point, local_pts, 0.5 * tree.terminal_diameter_cm;
                violation_ref=self_clearance_violation)
            rejection_reason_ref !== nothing && (rejection_reason_ref[] = (
                reason=:path_self_overlap,
                collision_count=1,
                collision_segments=Int[],
                self_clearance_violation=self_clearance_violation[],
                anchor=anchor,
                first_path_point=first(local_pts),
                last_path_point=last(local_pts),
            ))
            return false
        end
        external_collisions = _growth_path_external_tree_collisions(
            anchor_point, local_pts, 0.5 * tree.terminal_diameter_cm,
            external_collision_obstacles)
        if !isempty(external_collisions)
            rejection_reason_ref !== nothing && (rejection_reason_ref[] = (
                reason=:cross_tree_capsule_overlap,
                collision_count=length(external_collisions),
                collision_details=first(external_collisions,
                    min(12, length(external_collisions))),
                anchor=anchor,
                first_path_point=first(local_pts),
                last_path_point=last(local_pts),
            ))
            return false
        end
    end

    # No tree mutation is allowed before this point. The commit below is a small
    # transaction because Murray propagation changes ancestor radii; those final
    # radii must also satisfy the exact finite-radius exclusion invariant.
    transaction = _growth_anchor_transaction_snapshot(tree, anchor)
    anchor_vertex = _commit_growth_anchor!(tree, anchor)
    if length(tree.children[anchor_vertex]) >= 2
        _rollback_growth_anchor_transaction!(tree, transaction)
        rejection_reason_ref !== nothing && (rejection_reason_ref[] = (
            reason=:binary_topology_capacity,
            anchor=anchor,
        ))
        return false
    end

    d_term = tree.terminal_diameter_cm
    prev = anchor_vertex
    for p in local_pts
        push!(tree.vertices, p)
        vid = length(tree.vertices)
        push!(tree.parent_vertex, prev)
        push!(tree.incoming_segment, length(tree.segment_start) + 1)
        push!(tree.children, Int[])
        push!(tree.subtree_terminal_count, 1)  # this new vertex's subtree currently holds the new terminal
        push!(tree.segment_start, prev)
        push!(tree.segment_end, vid)
        push!(tree.segment_diameter_cm, d_term)  # all new grown segments at terminal diameter
        push!(tree.segment_label, "grown")
        push!(tree.is_xcat, false)
        push!(tree.children[prev], vid)
        prev = vid
    end

    # Cascade subtree_terminal_count upward; for grown segments along the path,
    # recompute diameter via strict Murray d = d_term × N^(1/γ).
    _strict_murray_propagate!(tree, anchor_vertex;
        gamma=gamma,
        added=terminal_count_delta,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
    if enforce_compact_clearance
        affected = BitSet(transaction.diameter_segments)
        radius_updates = copy(affected)
        for segment in (transaction.segment_count + 1):length(tree.segment_start)
            push!(radius_updates, segment)
            # Splitting a fixed XCAT segment only partitions an unchanged
            # supplied capsule. It remains an obstacle to every appended grown
            # segment, but fixed-fixed pairs cannot have been created by this
            # transaction and therefore do not initiate a new scan.
            tree.is_xcat[segment] || push!(affected, segment)
        end
        post_murray_radii_cm = nothing
        post_murray_maximum_radius_cm = nothing
        post_murray_radii_validated = false
        if obstacle_radii_cm !== nothing && obstacle_radii_validated &&
                length(obstacle_radii_cm) == transaction.segment_count
            post_murray_radii_cm = _GrowthRadiusOverlay(
                obstacle_radii_cm, tree, transaction.segment_count,
                radius_updates)
            post_murray_maximum_radius_cm =
                maximum_obstacle_radius_cm === nothing ?
                    maximum(obstacle_radii_cm) :
                    Float64(maximum_obstacle_radius_cm)
            for segment in radius_updates
                radius_cm = post_murray_radii_cm[segment]
                isfinite(radius_cm) && radius_cm > 0.0 ||
                    error("post-Murray growth-tree radii must be finite and positive")
                post_murray_maximum_radius_cm =
                    max(post_murray_maximum_radius_cm, radius_cm)
            end
            post_murray_radii_validated = true
        end
        post_murray_collisions = _growth_affected_compact_collisions(
            tree, collect(affected);
            segment_index=segment_index,
            indexed_segment_count=transaction.segment_count,
            radii_cm=post_murray_radii_cm,
            maximum_radius_cm=post_murray_maximum_radius_cm,
            radii_validated=post_murray_radii_validated,
            gpu_pair_screen=gpu_post_murray_pair_screen,
            gpu_obstacle_segment_count=gpu_obstacle_segment_count)
        if !isempty(post_murray_collisions)
            collision_preview = first(post_murray_collisions,
                min(12, length(post_murray_collisions)))
            saturated_segments = BitSet()
            for collision in post_murray_collisions
                collision.first_affected &&
                    collision.first_segment <= transaction.segment_count &&
                    push!(saturated_segments, collision.first_segment)
                collision.second_affected &&
                    collision.second_segment <= transaction.segment_count &&
                    push!(saturated_segments, collision.second_segment)
            end
            _rollback_growth_anchor_transaction!(tree, transaction)
            rejection_reason_ref !== nothing && (rejection_reason_ref[] = (
                reason=:murray_radius_expansion_overlap,
                collision_count=length(post_murray_collisions),
                collision_details=collision_preview,
                saturated_segments=collect(saturated_segments),
                anchor=anchor,
                first_path_point=first(local_pts),
                last_path_point=last(local_pts),
            ))
            return false
        end
        external_post_murray_collisions =
            _growth_affected_external_tree_collisions(
                tree, collect(affected), external_collision_obstacles)
        if !isempty(external_post_murray_collisions)
            collision_preview = first(external_post_murray_collisions,
                min(12, length(external_post_murray_collisions)))
            _rollback_growth_anchor_transaction!(tree, transaction)
            rejection_reason_ref !== nothing && (rejection_reason_ref[] = (
                reason=:cross_tree_murray_radius_expansion_overlap,
                collision_count=length(external_post_murray_collisions),
                collision_details=collision_preview,
                anchor=anchor,
                first_path_point=first(local_pts),
                last_path_point=last(local_pts),
            ))
            return false
        end
    end
    commit_info_ref !== nothing && (commit_info_ref[] = (
        old_segment_count=transaction.segment_count,
        new_segment_count=length(tree.segment_start),
        diameter_changed_segments=copy(transaction.diameter_segments),
        endpoint_changed_segments=transaction.split_segment == 0 ?
            Int[] : Int[transaction.split_segment],
        appended_segments=collect(
            (transaction.segment_count + 1):length(tree.segment_start)),
        terminal_count_delta=terminal_count_delta,
    ))
    return true
end


function _add_branch_path!(tree::GrowthTree, anchor_vertex::Int,
                           path_points::Vector{SVector{3, Float64}}; kwargs...)
    split_fraction = haskey(kwargs, :terminal_bifurcation_split_fraction) ?
        Float64(kwargs[:terminal_bifurcation_split_fraction]) : 0.5
    anchor = _growth_anchor_from_vertex(tree, anchor_vertex;
        terminal_bifurcation_split_fraction=split_fraction)
    return _add_branch_path!(tree, anchor, path_points; kwargs...)
end

# ── Construction from XCAT centerlines ──

function _validate_root_capacity_diameter_mode(mode)
    symbol_mode = Symbol(mode)
    symbol_mode in (:proximal_root_segment, :maximum_root_segment, :maximum_xcat_segment) ||
        error("root_capacity_diameter_mode must be one of :proximal_root_segment, :maximum_root_segment, :maximum_xcat_segment")
    return symbol_mode
end

function _resolve_root_capacity_diameter_cm(all_segment_diameters_cm::Vector{Float64},
                                            root_segment_diameters_cm::Vector{Float64};
                                            root_diameter_cm=nothing,
                                            root_capacity_diameter_mode=:proximal_root_segment)
    if root_diameter_cm !== nothing
        d = Float64(root_diameter_cm)
        isfinite(d) && d > 0.0 || error("root_diameter_cm must be finite and positive when provided")
        return d
    end

    mode = _validate_root_capacity_diameter_mode(root_capacity_diameter_mode)
    diameters = if mode === :proximal_root_segment
        root_segment_diameters_cm
    elseif mode === :maximum_root_segment
        root_segment_diameters_cm
    else
        all_segment_diameters_cm
    end
    isempty(diameters) && return 0.0

    d = mode === :proximal_root_segment ? first(diameters) : maximum(diameters)
    isfinite(d) && d > 0.0 ||
        error("derived root capacity diameter must be finite and positive")
    return d
end

function growth_tree_from_xcat(name::String, tree::XCATCenterlineTree;
        terminal_diameter_cm::Float64=0.004,
        root_diameter_cm=nothing,
        root_capacity_diameter_mode=:proximal_root_segment)
    vertices = SVector{3, Float64}[]
    parent_vertex = Int[]
    incoming_segment = Int[]
    children = Vector{Int}[]
    segment_start = Int[]
    segment_end = Int[]
    segment_diameter_cm = Float64[]
    segment_label = String[]
    is_xcat = Bool[]
    subtree_terminal_count = Int[]
    root_segment_diameters_cm = Float64[]
    point_map = Dict{Tuple{String, Int}, Int}()

    root = tree.segments[tree.root_segment]
    for (i, p) in enumerate(root.centers)
        push!(vertices, 0.1 .* p)
        push!(parent_vertex, i == 1 ? 0 : i - 1)
        push!(incoming_segment, i == 1 ? 0 : length(segment_start) + 1)
        push!(children, Int[])
        push!(subtree_terminal_count, 0)
        point_map[(root.name, i)] = i
        if i > 1
            d_cm = 0.1 * (root.radii[i - 1] + root.radii[i])
            push!(segment_start, i - 1)
            push!(segment_end, i)
            push!(segment_diameter_cm, d_cm)
            push!(segment_label, root.name)
            push!(is_xcat, true)
            push!(children[i - 1], i)
            push!(root_segment_diameters_cm, d_cm)
        end
    end

    for conn in tree.connections
        parent_seg = tree.segments[conn.parent_segment]
        child_seg = tree.segments[conn.child_segment]
        anchor = point_map[(parent_seg.name, conn.parent_index)]
        point_map[(child_seg.name, 1)] = anchor
        prev = anchor
        for j in 2:length(child_seg.centers)
            push!(vertices, 0.1 .* child_seg.centers[j])
            vid = length(vertices)
            push!(parent_vertex, prev)
            push!(incoming_segment, length(segment_start) + 1)
            push!(children, Int[])
            push!(subtree_terminal_count, 0)
            point_map[(child_seg.name, j)] = vid
            push!(segment_start, prev)
            push!(segment_end, vid)
            push!(segment_diameter_cm, 0.1 * (child_seg.radii[j - 1] + child_seg.radii[j]))
            push!(segment_label, child_seg.name)
            push!(is_xcat, true)
            push!(children[prev], vid)
            prev = vid
        end
    end

    # Root capacity is the Murray budget inlet diameter. By default this is the
    # proximal segment of the fixed root centerline; callers can pass an
    # explicit clinical diameter or request legacy maximum-segment behavior.
    root_d = _resolve_root_capacity_diameter_cm(segment_diameter_cm, root_segment_diameters_cm;
        root_diameter_cm=root_diameter_cm,
        root_capacity_diameter_mode=root_capacity_diameter_mode)
    return GrowthTree(name, vertices, parent_vertex, incoming_segment, children, segment_start, segment_end, segment_diameter_cm, segment_label, is_xcat, subtree_terminal_count, terminal_diameter_cm, 1, root_d)
end

# ── Construction from seed point (for :seed_point mode) ──

"""
    growth_tree_from_seed(name, seed_point_cm)

Create a minimal GrowthTree with a single root vertex at the given seed point.
Branches will be grown from this root during the growth phase.
"""
function growth_tree_from_seed(name::String, seed_point_cm::SVector{3, Float64}; terminal_diameter_cm::Float64=0.004)
    vertices = SVector{3, Float64}[seed_point_cm]
    parent_vertex = Int[0]
    incoming_segment = Int[0]
    children = Vector{Int}[Int[]]
    segment_start = Int[]
    segment_end = Int[]
    segment_diameter_cm = Float64[]
    segment_label = String[]
    is_xcat = Bool[]
    subtree_terminal_count = Int[0]
    return GrowthTree(name, vertices, parent_vertex, incoming_segment, children, segment_start, segment_end, segment_diameter_cm, segment_label, is_xcat, subtree_terminal_count, terminal_diameter_cm, 1, 0.0)
end

"""
    _recompute_all_murray!(tree;
        target_diameter_cm=target_diameter_cm,
        gamma=gamma,
        proximal_gamma=gamma,
        transition_diameter_cm=Inf)

Bottom-up pass: recompute subtree_terminal_count and segment diameters for the
entire tree using `target_diameter_cm` as the new terminal diameter.
"""
function _recompute_all_murray!(tree::GrowthTree;
        target_diameter_cm::Float64,
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf)
    nv = length(tree.vertices)

    # Reset all counts
    fill!(tree.subtree_terminal_count, 0)

    # Bottom-up: leaves first. Use topological sort via DFS post-order.
    visited = falses(nv)
    order = Int[]
    sizehint!(order, nv)

    # Iterative DFS post-order from root
    stack = [(tree.root_vertex, false)]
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

    # Process in post-order (leaves first)
    for v in order
        if isempty(tree.children[v])
            tree.subtree_terminal_count[v] = 1
        else
            tree.subtree_terminal_count[v] = sum(tree.subtree_terminal_count[c] for c in tree.children[v])
        end
        seg = tree.incoming_segment[v]
        if seg != 0
            # Fixed XCAT diameters are supplied anatomy and are not fitted to the
            # prediction. Predicted segments are Murray-derived from
            # the recomputed, post-clipping terminal count.
            n = tree.subtree_terminal_count[v]
            murray_d = murray_diameter_from_terminals(n, target_diameter_cm;
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=transition_diameter_cm)
            tree.is_xcat[seg] || (tree.segment_diameter_cm[seg] = murray_d)
        end
    end

    # Update tree's terminal diameter
    tree.terminal_diameter_cm = target_diameter_cm
    return nothing
end
