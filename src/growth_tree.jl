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

const DEGENERATE_SEGMENT_LENGTH_CM = 1e-6
const DEGENERATE_SEGMENT_LENGTH2_CM = DEGENERATE_SEGMENT_LENGTH_CM^2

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

function _distance_point_segment_cm(point::SVector{3, Float64}, a::SVector{3, Float64}, b::SVector{3, Float64})
    ab = b - a
    denom = dot(ab, ab)
    if denom <= DEGENERATE_SEGMENT_LENGTH2_CM
        return norm(point - a)
    end
    t = clamp(dot(point - a, ab) / denom, 0.0, 1.0)
    proj = a + t * ab
    return norm(point - proj)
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

function _nearest_tree_segment_projection(tree::GrowthTree, point::SVector{3, Float64})
    # If tree has no segments (seed tree), return root vertex info
    if isempty(tree.segment_start)
        return 0, 0.0, tree.vertices[tree.root_vertex], norm(point - tree.vertices[tree.root_vertex])
    end
    best_seg = 1
    best_dist = Inf
    best_t = 0.0
    best_proj = tree.vertices[tree.segment_start[1]]
    for s in eachindex(tree.segment_start)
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
    return best_seg, best_t, best_proj, best_dist
end

# ── Tree modification ──

function _split_segment!(tree::GrowthTree, seg_id::Int, point::SVector{3, Float64})
    1 <= seg_id <= length(tree.segment_start) || error("segment id $(seg_id) is outside the tree")
    start_v = tree.segment_start[seg_id]
    end_v = tree.segment_end[seg_id]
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

    if isempty(tree.children[vertex]) && tree.incoming_segment[vertex] != 0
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
    return _growth_anchor_from_vertex(tree, vertex;
        terminal_bifurcation_split_fraction=terminal_bifurcation_split_fraction)
end

function _find_growth_anchor(tree::GrowthTree, point::SVector{3, Float64};
                             split_range=(0.0, 1.0),
                             terminal_bifurcation_split_fraction::Float64=0.5)
    split_range = _validate_anchor_split_range(split_range)
    seg_id, t, proj, _ = _nearest_tree_segment_projection(tree, point)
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
root budget is enforced, and every fixed XCAT segment upstream of the proposed
anchor is checked against its own supplied diameter. A fixed anatomical segment
is never enlarged to make an otherwise incompatible prediction fit.
"""
function _can_add_terminal_at_anchor(tree::GrowthTree, anchor_vertex::Int;
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf)
    anchor = _growth_anchor_from_vertex(tree, anchor_vertex)
    return _can_add_terminal_at_anchor(tree, anchor;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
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
                                         gamma::Float64,
                                         proximal_gamma::Float64,
                                         transition_diameter_cm::Float64)
    tree.is_xcat[seg] || return true
    limit = _terminal_capacity_limit(tree.segment_diameter_cm[seg], tree.terminal_diameter_cm;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
    return current_downstream + 1 <= limit
end

function _can_add_terminal_at_anchor(tree::GrowthTree, anchor::GrowthAnchor;
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf)
    _validate_murray_params(tree.terminal_diameter_cm, gamma, proximal_gamma,
        transition_diameter_cm)

    if tree.root_diameter_cm > 0.0
        root_limit = _terminal_capacity_limit(tree.root_diameter_cm, tree.terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
        tree.subtree_terminal_count[tree.root_vertex] + 1 <= root_limit || return false
    end

    vertex = anchor.vertex
    if anchor.segment != 0
        seg = anchor.segment
        downstream = tree.segment_end[seg]
        _fixed_segment_accepts_terminal(tree, seg, tree.subtree_terminal_count[downstream];
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm) || return false
        vertex = tree.segment_start[seg]
    end

    while vertex != 0
        seg = tree.incoming_segment[vertex]
        if seg != 0
            _fixed_segment_accepts_terminal(tree, seg, tree.subtree_terminal_count[vertex];
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=transition_diameter_cm) || return false
        end
        vertex = tree.parent_vertex[vertex]
    end
    return true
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
    tree_topology_audit(tree; degenerate_length_cm=DEGENERATE_SEGMENT_LENGTH_CM)

Check the internal rooted-tree contract without changing the tree. Fixed input
anatomy is allowed to encode a supplied multifurcation, but any junction with a
predicted child must remain binary.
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
            max_children=0,
            predicted_multifurcations=Int[],
        )
    end

    roots = findall(==(0), tree.parent_vertex)
    root_mask = falses(nv)
    root_mask[roots] .= true
    parent_segment_errors = 0
    child_reference_errors = 0
    degenerate_segments = 0
    child_references = zeros(UInt8, nv)
    max_children = 0
    predicted_multifurcations = Int[]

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
        isempty(predicted_multifurcations)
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
        max_children=max_children,
        predicted_multifurcations=predicted_multifurcations,
    )
end

function assert_tree_topology!(tree::GrowthTree; kwargs...)
    audit = tree_topology_audit(tree; kwargs...)
    audit.valid && return audit
    error("invalid topology for $(tree.name): roots=$(audit.roots), reachable=$(audit.reachable_vertices)/$(audit.vertices), " *
          "parent_segment_errors=$(audit.parent_segment_errors), child_reference_errors=$(audit.child_reference_errors), " *
          "repeated_or_cyclic=$(audit.repeated_or_cyclic_references), degenerate=$(audit.degenerate_segments), " *
          "predicted_multifurcations=$(length(audit.predicted_multifurcations))")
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
    murray_symmetric_branch_half_angle(; gamma=3.0)

Return the symmetric bifurcation half-angle implied by the same Murray-law
minimum-work geometry used for diameters. For equal children with
`d_parent^gamma = 2d_child^gamma`, and a laminar minimum-power/volume line cost
proportional to `d^2`, junction force balance gives
`2d_child^2 cos(theta) = d_parent^2`.

For the classical vascular value `gamma = 3`, this is about 37.5 degrees.
"""
function murray_symmetric_branch_half_angle(; gamma::Float64=3.0)
    gamma >= 2.0 || error("Murray symmetric branch angle requires gamma >= 2; pass branch_half_angle explicitly for this diameter law")
    cos_theta = clamp(2.0^(2.0 / gamma - 1.0), 0.0, 1.0)
    return acos(cos_theta)
end

function _resolve_branch_half_angle(branch_half_angle, gamma::Float64)
    angle = branch_half_angle === nothing ?
        murray_symmetric_branch_half_angle(gamma=gamma) :
        Float64(branch_half_angle)
    isfinite(angle) && 0.0 <= angle < (π / 2) ||
        error("branch_half_angle must be finite and in [0, pi/2)")
    return angle
end

function _stable_name_seed(name::AbstractString, salt::AbstractString)
    h = UInt64(0xcbf29ce484222325)
    for byte in codeunits(string(salt, '\0', name))
        h = (h ⊻ UInt64(byte)) * UInt64(0x100000001b3)
    end
    return Int(h % UInt64(typemax(Int)))
end

_stable_tree_rng(tree::GrowthTree, salt::AbstractString) =
    Random.MersenneTwister(_stable_name_seed(tree.name, salt))

"""
    murray_binary_subdivision_levels(parent_diameter_cm, target_diameter_cm; gamma=3.0)

Return the number of full symmetric binary levels needed so that leaves with
diameter `target_diameter_cm` have a Murray-equivalent root diameter at least
as large as `parent_diameter_cm`.
"""
function murray_binary_subdivision_levels(parent_diameter_cm::Float64, target_diameter_cm::Float64;
                                          gamma::Float64=3.0)
    parent_diameter_cm > 0.0 || return 0
    target_diameter_cm > 0.0 || error("target_diameter_cm must be positive")
    gamma > 0.0 || error("gamma must be positive")
    parent_diameter_cm <= target_diameter_cm && return 0
    level_float = gamma * log2(parent_diameter_cm / target_diameter_cm)
    return max(0, ceil(Int, level_float - 1e-12))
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
        terminal_bifurcation_split_fraction::Float64=0.5)
    isempty(path_points) && return false
    max_segment_length_cm > 0.0 || error("max_segment_length_cm must be positive")
    max_anchor_gap_cm >= 0.0 || error("max_anchor_gap_cm must be nonnegative; pass an explicit finite value for external fixed-vessel entry")
    isfinite(terminal_bifurcation_split_fraction) &&
        0.0 < terminal_bifurcation_split_fraction < 1.0 ||
        error("terminal_bifurcation_split_fraction must be finite and in (0, 1)")

    _anchor_accepts_binary_child(tree, anchor) || return false
    anchor_point = anchor.point
    local_pts = _remove_degenerate_path_edges(anchor_point, path_points)
    isempty(local_pts) && return false

    total_len = _path_total_length(vcat([anchor_point], local_pts))
    if isfinite(max_branch_length_cm) && total_len > max_branch_length_cm
        return false
    end

    anchor_gap_cm = norm(local_pts[1] - anchor_point)
    if domain !== nothing && _anchor_touches_xcat(tree, anchor)
        # The anatomical XCAT seed can be a voxelized vessel centerline adjacent
        # to the route mask. Allow only a local entry from that seed into the
        # route; long seed-to-route bridges are rejected here.
        anchor_gap_cm <= max_anchor_gap_cm || return false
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

    # No tree mutation is allowed before this point. In particular, a route that
    # fails length/domain checks must not leave a split segment behind.
    _can_add_terminal_at_anchor(tree, anchor;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm) || return false
    anchor_vertex = _commit_growth_anchor!(tree, anchor)
    length(tree.children[anchor_vertex]) < 2 ||
        error("committed growth anchor already has two children")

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
        added=1,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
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

# ── Post-growth junction diameter reconciliation ──

"""
    smooth_junction_taper!(tree; gamma=3.0, proximal_gamma=gamma,
                           transition_diameter_cm=Inf)

Compatibility entry point for older workflows that requested a post-growth
XCAT-to-grown "junction smoothing" pass.

The physically grounded reconciliation is to recompute predicted diameters from
the same Murray terminal-count law used everywhere else in the tree. Fixed XCAT
diameters remain the supplied anatomy; an incompatible terminal load is rejected
by the fixed-segment capacity guard. No visual taper multiplier is applied.
"""
function smooth_junction_taper!(tree::GrowthTree;
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf)
    _recompute_all_murray!(tree;
        target_diameter_cm=tree.terminal_diameter_cm,
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
    return nothing
end

# ── Post-growth terminal subdivision ──

"""
    subdivide_terminals!(tree; target_diameter_cm, gamma=3.0,
                         branch_half_angle=nothing, ld_ratio=12.0,
                         clip_orientation_attempts=8)

Recursively bifurcate each terminal of `tree` until segment diameter reaches
`target_diameter_cm`. Each bifurcation is symmetric (Murray's law: d^γ = 2 d_child^γ),
producing two children at ±`branch_half_angle` radians from the parent direction.
When `branch_half_angle === nothing`, the default angle is derived from
Murray-law minimum-work geometry via `murray_symmetric_branch_half_angle`.

After subdivision, ALL diameters in the tree are recomputed from the new terminal
counts using `d = target_diameter_cm × N^(1/γ)`, so Murray's law is satisfied
at every junction in the entire tree. The number of full binary subdivision
levels is the smallest integer whose Murray-equivalent root diameter is at
least the pre-subdivision terminal diameter; this avoids silently shrinking the
capacity of a routed terminal when the diameter ratio is not an exact power of
two.
"""
function subdivide_terminals!(tree::GrowthTree;
        target_diameter_cm::Float64,
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf,
        branch_half_angle=nothing,
        ld_ratio::Float64=12.0,
        max_ld_ratio::Float64=25.0,
        clip_below_diameter_cm::Float64=0.0,
        clip_orientation_attempts::Int=8,
        skip_xcat::Bool=false,
        domain::Union{Nothing, VoxelShellDomain}=nothing)

    clip_orientation_attempts >= 1 || error("clip_orientation_attempts must be at least 1")
    target_diameter_cm >= tree.terminal_diameter_cm && return nothing
    resolved_half_angle = _resolve_branch_half_angle(branch_half_angle, gamma)

    # Collect current terminals before we start adding new ones. For organ
    # workflows with fixed XCAT conduit seeds, callers can leave pure XCAT
    # outlets unsubdivided so final capillary count is controlled by predicted
    # terminal beds rather than by every anatomical centerline endpoint.
    terminals_all = _branch_terminals(tree)
    terminals = Int[]
    for tip_v in terminals_all
        seg = tree.incoming_segment[tip_v]
        seg == 0 && continue
        skip_xcat && tree.is_xcat[seg] && continue
        push!(terminals, tip_v)
    end
    n_before = length(tree.vertices)
    rng = _stable_tree_rng(tree, "subdivide-terminals")
    clipped = Ref(0)  # count of sub-branches that could not be placed
    shortened = Ref(0)  # domain-constrained branches shorter than nominal L/D
    steered = Ref(0)  # bifurcations redirected by the route boundary

    for tip_v in terminals
        seg = tree.incoming_segment[tip_v]
        seg == 0 && continue
        d_cm = tree.segment_diameter_cm[seg]
        d_cm <= target_diameter_cm && continue

        # Direction from parent → tip
        pv = tree.parent_vertex[tip_v]
        dir = tree.vertices[tip_v] - tree.vertices[pv]
        len = norm(dir)
        len < 1e-12 && continue
        dir = dir / len
        levels = murray_binary_subdivision_levels(d_cm, target_diameter_cm; gamma=gamma)
        levels <= 0 && continue

        _subdivide_recursive!(tree, tip_v, levels, dir, target_diameter_cm, gamma,
                              resolved_half_angle, ld_ratio, rng, domain, clipped, shortened, steered,
                              clip_below_diameter_cm, clip_orientation_attempts)
    end

    # Recompute terminal counts and diameters for the ENTIRE tree
    _recompute_all_murray!(tree;
        target_diameter_cm=target_diameter_cm,
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)

    n_after = length(tree.vertices)
    n_new_terminals = length(_branch_terminals(tree))
    clip_msg = domain === nothing ? "" :
        " ($(steered[]) boundary-steered, $(shortened[]) boundary-shortened, $(clipped[]) unplaceable sub-branches)"
    println("[subdivide] $(tree.name): $(length(terminals)) terminals → $(n_new_terminals) sub-terminals, $(n_after - n_before) new vertices$(clip_msg)")
    flush(stdout)

    # Discretize long, thin logical segments into bounded-aspect-ratio collinear
    # elements. This changes neither geometry nor total Poiseuille resistance:
    # serial pieces have the same total length and diameter as the source edge.
    # It is an export/numerical-mesh condition, not a biological correction.
    if max_ld_ratio > 0.0
        n_split, n_new_segs = _relength_thin_segments!(tree; max_ld_ratio=max_ld_ratio)
        if n_split > 0
            println("[relength] $(tree.name): split $(n_split) segments → $(n_new_segs) new segments (max L/d = $(round(max_ld_ratio, digits=1)))")
            flush(stdout)
        end
    end

    assert_tree_topology!(tree)
    assert_fixed_segment_capacity!(tree;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)

    return nothing
end

"""
    _relength_thin_segments!(tree; max_ld_ratio)

Iterate over every segment; for each with `length / diameter > max_ld_ratio`,
split it into `N = ceil((L/d) / max_ld_ratio)` equal-length pieces along its
straight axis. All pieces inherit the original diameter, so Murray capacity,
centerline geometry, and total series resistance are unchanged. Iteration uses
a snapshot of the original segment count; every new piece has
`L/d <= max_ld_ratio` by construction.
"""
function _relength_thin_segments!(tree::GrowthTree; max_ld_ratio::Float64)
    n_before = length(tree.segment_start)
    n_split = 0
    n_new_segs = 0
    for s in 1:n_before
        a_idx = tree.segment_start[s]
        b_idx = tree.segment_end[s]
        a = tree.vertices[a_idx]
        b = tree.vertices[b_idx]
        L = norm(b - a)
        d = tree.segment_diameter_cm[s]
        (L <= 0.0 || d <= 0.0) && continue
        ratio = L / d
        ratio <= max_ld_ratio && continue

        N = Int(ceil(ratio / max_ld_ratio))   # N pieces, each L/N long
        N < 2 && continue

        step = (b - a) / N  # SVector{3,Float64}
        label = tree.segment_label[s]
        is_xcat = tree.is_xcat[s]
        subtree_count_end = tree.subtree_terminal_count[b_idx]

        # Remove b_idx from a_idx's children list — we'll chain through new vertices
        pos_in_children = findfirst(==(b_idx), tree.children[a_idx])
        pos_in_children !== nothing && deleteat!(tree.children[a_idx], pos_in_children)

        prev_v = a_idx
        for k in 1:(N - 1)
            new_pos = a + k * step
            push!(tree.vertices, new_pos)
            new_v = length(tree.vertices)
            push!(tree.parent_vertex, prev_v)
            push!(tree.children, Int[])
            push!(tree.incoming_segment, 0)
            push!(tree.subtree_terminal_count, subtree_count_end)

            if k == 1
                # First piece: redirect original segment s to end at new_v
                tree.segment_end[s] = new_v
                tree.incoming_segment[new_v] = s
                push!(tree.children[a_idx], new_v)
            else
                # Subsequent pieces: new segment prev_v → new_v
                push!(tree.segment_start, prev_v)
                push!(tree.segment_end, new_v)
                push!(tree.segment_diameter_cm, d)
                push!(tree.segment_label, label)
                push!(tree.is_xcat, is_xcat)
                new_seg = length(tree.segment_start)
                tree.incoming_segment[new_v] = new_seg
                push!(tree.children[prev_v], new_v)
                n_new_segs += 1
            end
            prev_v = new_v
        end

        # Final piece: prev_v → b_idx (reuse existing b_idx, just reconnect)
        push!(tree.segment_start, prev_v)
        push!(tree.segment_end, b_idx)
        push!(tree.segment_diameter_cm, d)
        push!(tree.segment_label, label)
        push!(tree.is_xcat, is_xcat)
        new_seg = length(tree.segment_start)
        tree.incoming_segment[b_idx] = new_seg
        tree.parent_vertex[b_idx] = prev_v
        push!(tree.children[prev_v], b_idx)
        n_new_segs += 1

        n_split += 1
    end
    return (n_split, n_new_segs)
end

function _subdivide_recursive!(tree::GrowthTree, vertex::Int, levels_remaining::Int,
        direction::SVector{3,Float64}, target_d_cm::Float64, gamma::Float64,
        half_angle::Float64, ld_ratio::Float64, rng::Random.AbstractRNG,
        domain::Union{Nothing, VoxelShellDomain}=nothing,
        clipped::Union{Nothing, Ref{Int}}=nothing,
        shortened::Union{Nothing, Ref{Int}}=nothing,
        steered::Union{Nothing, Ref{Int}}=nothing,
        clip_below_diameter_cm::Float64=0.0,
        clip_orientation_attempts::Int=8)

    levels_remaining <= 0 && return
    child_d_cm = target_d_cm * 2.0^((levels_remaining - 1) / gamma)

    # Domain constraints apply below the configured diameter threshold (or to
    # all subdivision branches when the threshold is nonpositive). Fixed input
    # vessels are handled separately and are never moved by this routine.
    apply_clip = domain !== nothing &&
                 (clip_below_diameter_cm <= 0.0 || child_d_cm < clip_below_diameter_cm)

    t = tan(half_angle)
    seg_len = child_d_cm * ld_ratio
    origin = tree.vertices[vertex]

    # Preserve the parent Murray axis when a full pair fits. At a boundary,
    # additional axes derived from the local legal-mask centroid are ranked by
    # max-min legal child length; legal prefixes are used only if full length
    # remains impossible.
    dir1 = SVector(0.0, 0.0, 0.0)
    dir2 = SVector(0.0, 0.0, 0.0)
    length1 = 0.0
    length2 = 0.0
    best_min_length = -Inf
    best_total_length = -Inf
    selected_axis = direction
    max_attempts = apply_clip ? clip_orientation_attempts : 1
    axes = SVector{3, Float64}[direction]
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
                _max_legal_segment_prefix_cm(domain, origin, c1, seg_len) : seg_len
            candidate_length2 = apply_clip ?
                _max_legal_segment_prefix_cm(domain, origin, c2, seg_len) : seg_len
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
                _subdivision_axis_candidates(domain, origin, direction, seg_len), 1))
        end
        axis_index += 1
    end
    apply_clip &&
        dot(LinearAlgebra.normalize(direction), selected_axis) < 1.0 - 1.0e-9 &&
        steered !== nothing && (steered[] += 1)

    for (child_dir, child_length) in ((dir1, length1), (dir2, length2))
        if child_length <= DEGENERATE_SEGMENT_LENGTH_CM
            clipped !== nothing && (clipped[] += 1)
            continue
        end
        apply_clip && child_length < seg_len * (1.0 - 1.0e-9) &&
            shortened !== nothing && (shortened[] += 1)
        new_pos = origin + child_length * child_dir
        apply_clip && !_segment_stays_in_domain(domain, origin, new_pos) &&
            error("Boundary-constrained subdivision produced an out-of-domain segment")

        push!(tree.vertices, new_pos)
        vid = length(tree.vertices)
        push!(tree.parent_vertex, vertex)
        push!(tree.incoming_segment, length(tree.segment_start) + 1)
        push!(tree.children, Int[])
        push!(tree.subtree_terminal_count, 0)  # will be recomputed later
        push!(tree.segment_start, vertex)
        push!(tree.segment_end, vid)
        push!(tree.segment_diameter_cm, child_d_cm)  # temporary, recomputed later
        push!(tree.segment_label, "subdivided")
        push!(tree.is_xcat, false)
        push!(tree.children[vertex], vid)

        _subdivide_recursive!(tree, vid, levels_remaining - 1, child_dir, target_d_cm, gamma,
                              half_angle, ld_ratio, rng, domain, clipped, shortened, steered,
                              clip_below_diameter_cm, clip_orientation_attempts)
    end
end

function _perp_pair(dir::SVector{3,Float64})
    ref = abs(dir[1]) < 0.9 ? SVector(1.0, 0.0, 0.0) : SVector(0.0, 1.0, 0.0)
    u = LinearAlgebra.normalize(cross(dir, ref))
    v = cross(dir, u)
    return u, v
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
            # prediction. Predicted/subdivided segments are Murray-derived from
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
