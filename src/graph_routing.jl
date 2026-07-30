"""
    DomainGraph, Dijkstra shortest path, Catmull-Rom resampling, Laplacian smoothing
"""

struct DomainGraph
    points::Vector{SVector{3, Float64}}
    neighbors::Vector{Vector{Int}}
    costs::Vector{Vector{Float64}}
    voxel_index_map::Union{Nothing, Array{Int32, 3}}
    component_labels::Vector{Int32}
end

DomainGraph(points::Vector{SVector{3, Float64}}, neighbors::Vector{Vector{Int}},
            costs::Vector{Vector{Float64}}) =
    DomainGraph(points, neighbors, costs, nothing, Int32[])

function _store_graph_component_labels!(graph::DomainGraph,
                                        components::AbstractVector{<:Integer})
    length(components) == length(graph.points) ||
        error("Graph component-label count does not match graph point count")
    resize!(graph.component_labels, length(components))
    for index in eachindex(components)
        graph.component_labels[index] = Int32(components[index])
    end
    return graph.component_labels
end

function _ensure_graph_component_labels!(graph::DomainGraph)
    isempty(graph.component_labels) || return graph.component_labels
    components, _ = graph_connected_components(graph)
    return _store_graph_component_labels!(graph, components)
end

struct GraphSpatialGrid
    points::Vector{SVector{3,Float64}}
    grid::PointCloudGrid
    maximum_edge_length_cm::Float64
end

# Compatibility constructor for point-only nearest-neighbour users.  Route
# graphs should be constructed through `_build_graph_spatial_grid`, which also
# records the finite edge-length bound needed by exact local edge queries.
GraphSpatialGrid(points::Vector{SVector{3,Float64}}, grid::PointCloudGrid) =
    GraphSpatialGrid(points, grid, Inf)

function graph_connected_components(graph::DomainGraph)
    n = length(graph.points)
    component = zeros(Int, n)
    comp_count = 0
    queue = Vector{Int}()
    for start in 1:n
        component[start] != 0 && continue
        comp_count += 1
        empty!(queue)
        push!(queue, start)
        component[start] = comp_count
        head = 1
        while head <= length(queue)
            u = queue[head]
            head += 1
            for v in graph.neighbors[u]
                component[v] == 0 || continue
                component[v] = comp_count
                push!(queue, v)
            end
        end
    end
    return component, comp_count
end

mutable struct RouteWorkspace
    dist::Vector{Float64}
    prev::Vector{Int}
    seen::Vector{Int32}
    closed::Vector{Int32}
    stamp::Int32
    heap::Vector{Tuple{Float64, Int}}
    heap_position::Vector{Int32}
    heap_seen::Vector{Int32}
    operation_lock::ReentrantLock
end

function RouteWorkspace(n::Int)
    n <= typemax(Int32) || error("RouteWorkspace supports at most $(typemax(Int32)) graph nodes")
    return RouteWorkspace(fill(Inf, n), zeros(Int, n), zeros(Int32, n),
        zeros(Int32, n), Int32(0), Tuple{Float64, Int}[], zeros(Int32, n),
        zeros(Int32, n), ReentrantLock())
end

function _next_route_stamp!(workspace::RouteWorkspace)
    if workspace.stamp == typemax(Int32)
        fill!(workspace.seen, Int32(0))
        fill!(workspace.closed, Int32(0))
        fill!(workspace.heap_seen, Int32(0))
        fill!(workspace.heap_position, Int32(0))
        workspace.stamp = Int32(0)
    end
    workspace.stamp += Int32(1)
    empty!(workspace.heap)
    return workspace.stamp
end

@inline function _route_heap_swap!(workspace::RouteWorkspace, first::Int,
                                   second::Int)
    workspace.heap[first], workspace.heap[second] =
        workspace.heap[second], workspace.heap[first]
    workspace.heap_position[workspace.heap[first][2]] = Int32(first)
    workspace.heap_position[workspace.heap[second][2]] = Int32(second)
    return nothing
end

function _route_heap_sift_up!(workspace::RouteWorkspace, position::Int)
    while position > 1
        parent = position >> 1
        workspace.heap[parent][1] <= workspace.heap[position][1] && break
        _route_heap_swap!(workspace, parent, position)
        position = parent
    end
    return nothing
end

function _route_heap_sift_down!(workspace::RouteWorkspace, position::Int)
    heap_size = length(workspace.heap)
    while true
        smallest = position
        left = position << 1
        right = left + 1
        left <= heap_size &&
            workspace.heap[left][1] < workspace.heap[smallest][1] &&
            (smallest = left)
        right <= heap_size &&
            workspace.heap[right][1] < workspace.heap[smallest][1] &&
            (smallest = right)
        smallest == position && break
        _route_heap_swap!(workspace, position, smallest)
        position = smallest
    end
    return nothing
end

"""
Insert a graph node into the A* heap or decrease its existing priority. The
per-search stamp avoids clearing the full position array between routes, while
the indexed heap guarantees one live entry per node.
"""
function _route_heap_push_or_decrease!(workspace::RouteWorkspace, node::Int,
                                       priority::Float64, stamp::Int32)
    if workspace.heap_seen[node] == stamp
        position = Int(workspace.heap_position[node])
        if position > 0
            position <= length(workspace.heap) &&
                workspace.heap[position][2] == node || error(
                "RouteWorkspace indexed-heap invariant violated; the " *
                "workspace was concurrently mutated or corrupted")
            priority < workspace.heap[position][1] || return nothing
            workspace.heap[position] = (priority, node)
            _route_heap_sift_up!(workspace, position)
            return nothing
        end
    end
    push!(workspace.heap, (priority, node))
    position = length(workspace.heap)
    workspace.heap_seen[node] = stamp
    workspace.heap_position[node] = Int32(position)
    _route_heap_sift_up!(workspace, position)
    return nothing
end

function _route_heap_pop!(workspace::RouteWorkspace)
    item = workspace.heap[1]
    last = pop!(workspace.heap)
    workspace.heap_position[item[2]] = Int32(0)
    if !isempty(workspace.heap)
        workspace.heap[1] = last
        workspace.heap_position[last[2]] = Int32(1)
        _route_heap_sift_down!(workspace, 1)
    end
    return item
end

@inline function _route_undirected_edge_key(first::Int, second::Int)
    lo = min(first, second)
    hi = max(first, second)
    return (UInt64(lo) << 32) | UInt64(hi)
end

# ── k-nearest neighbor helpers ──

function _sample_k_nearest(points::Vector{SVector{3, Float64}}, i::Int, k::Int)
    pivot = points[i]
    dists = Tuple{Float64, Int}[]
    sizehint!(dists, max(length(points) - 1, 0))
    for j in eachindex(points)
        i == j && continue
        push!(dists, (norm(points[j] - pivot), j))
    end
    sort!(dists, by=first)
    return dists[1:min(k, length(dists))]
end

function _sample_k_nearest_grid(points::Vector{SVector{3, Float64}}, grid::PointCloudGrid,
                                i::Int, k::Int; max_rings::Int=4)
    k > 0 || return Tuple{Float64, Int}[]
    max_rings >= 0 || error("max_rings must be nonnegative")
    pivot = points[i]
    x, y, z = pivot
    cx, cy, cz = _point_grid_coords(grid, x, y, z)
    full_ring_count = _point_grid_max_ring(grid, cx, cy, cz)
    wanted = min(k, max(length(points) - 1, 0))
    wanted == 0 && return Tuple{Float64, Int}[]
    dists = Tuple{Float64, Int}[]
    sizehint!(dists, max(32, 8 * wanted))
    for ring in 0:full_ring_count
        for dz in -ring:ring
            iz = cz + dz
            (iz < 1 || iz > grid.dims[3]) && continue
            for dy in -ring:ring
                iy = cy + dy
                (iy < 1 || iy > grid.dims[2]) && continue
                for dx in -ring:ring
                    max(abs(dx), abs(dy), abs(dz)) == ring || continue
                    ix = cx + dx
                    (ix < 1 || ix > grid.dims[1]) && continue
                    linear = ix + (iy - 1) * grid.dims[1] +
                        (iz - 1) * grid.dims[1] * grid.dims[2]
                    cell = get(grid.cells, linear, nothing)
                    cell === nothing && continue
                    for j in cell
                        i == j && continue
                        push!(dists, (sqrt(_point_grid_distance2(points, j, x, y, z)), j))
                    end
                end
            end
        end
        if length(dists) >= wanted
            sort!(dists, by=x -> (x[1], x[2]))
            unseen_lower2 = _point_grid_unvisited_distance2(
                grid, cx, cy, cz, ring, x, y, z)
            dists[wanted][1]^2 <= unseen_lower2 && return dists[1:wanted]
        end
    end
    sort!(dists, by=x -> (x[1], x[2]))
    return dists[1:min(wanted, length(dists))]
end

# ── Graph construction ──

function _edge_stays_in_domain(domain, a::SVector{3, Float64}, b::SVector{3, Float64})
    return _segment_stays_in_voxel_domain(domain, a, b)
end

function _path_edges_stay_in_domain(domain, points::Vector{SVector{3, Float64}})
    length(points) <= 1 && return true
    for i in 2:length(points)
        _edge_stays_in_domain(domain, points[i - 1], points[i]) || return false
    end
    return true
end

"""
    growth_domain_audit(tree, domain; max_xcat_entry_gap_cm=0.0)

Verify every predicted segment against the complete voxel route. A legacy
single segment or an explicitly labelled collinear hierarchy prefix may enter
the route from a fixed XCAT attachment point. The complete prefix must satisfy
the same connected finite-radius capsule-exit bound used prospectively, and
all geometry after its first in-domain route node must remain in-domain.
"""
function _growth_valid_labeled_xcat_ingress_chain(
        tree::GrowthTree,
        first_segment::Int,
        domain,
        max_xcat_entry_gap_cm::Float64)
    1 <= first_segment <= length(tree.segment_start) || return Int[]
    !tree.is_xcat[first_segment] &&
        tree.segment_label[first_segment] ==
            PREDICTED_XCAT_INGRESS_LABEL || return Int[]
    start_vertex = tree.segment_start[first_segment]
    _anchor_touches_xcat(tree, start_vertex) || return Int[]
    incoming = tree.incoming_segment[start_vertex]
    incoming != 0 && !tree.is_xcat[incoming] &&
        tree.segment_label[incoming] == PREDICTED_XCAT_INGRESS_LABEL &&
        return Int[]

    chain = Int[]
    segment = first_segment
    while true
        !tree.is_xcat[segment] &&
            tree.segment_label[segment] ==
                PREDICTED_XCAT_INGRESS_LABEL || return Int[]
        push!(chain, segment)
        stop_vertex = tree.segment_end[segment]
        predicted_children = Int[]
        same_label_children = Int[]
        for child in tree.children[stop_vertex]
            child_segment = tree.incoming_segment[child]
            tree.is_xcat[child_segment] && continue
            push!(predicted_children, child_segment)
            tree.segment_label[child_segment] ==
                PREDICTED_XCAT_INGRESS_LABEL &&
                push!(same_label_children, child_segment)
        end
        isempty(same_label_children) && break
        length(same_label_children) == 1 &&
            length(predicted_children) == 1 || return Int[]
        segment = only(same_label_children)
    end

    start_cm = tree.vertices[start_vertex]
    stop_cm = tree.vertices[tree.segment_end[last(chain)]]
    _point_in_domain(domain, stop_cm) || return Int[]
    reference_diameter_cm = tree.segment_diameter_cm[first_segment]
    all(segment -> isapprox(
            tree.segment_diameter_cm[segment], reference_diameter_cm;
            rtol=1.0e-11, atol=1.0e-14), chain) || return Int[]
    chord_length_cm = norm(stop_cm - start_cm)
    chord_length_cm > DEGENERATE_SEGMENT_LENGTH_CM || return Int[]
    collinearity_tolerance_cm = max(
        DEGENERATE_SEGMENT_LENGTH_CM, 1.0e-10 * chord_length_cm)
    for segment in chain
        point = tree.vertices[tree.segment_end[segment]]
        _distance_point_segment_cm(point, start_cm, stop_cm) <=
            collinearity_tolerance_cm || return Int[]
    end

    # A chain may cross from the supplied lumen into the voxel mask, but once
    # a complete committed subsegment is in-domain it may not leave again.
    entered_domain = false
    for segment in chain
        edge_in_domain = _edge_stays_in_domain(
            domain,
            tree.vertices[tree.segment_start[segment]],
            tree.vertices[tree.segment_end[segment]])
        entered_domain && !edge_in_domain && return Int[]
        entered_domain |= edge_in_domain
    end

    anchor = GrowthAnchor(start_vertex, 0, start_cm)
    exit_excess_cm = _growth_xcat_exit_excess_length_cm(
        tree, anchor, stop_cm, 0.5 * reference_diameter_cm)
    exit_excess_cm <= max_xcat_entry_gap_cm * (1.0 + 1.0e-9) ||
        return Int[]
    return chain
end

function growth_domain_audit(tree::GrowthTree, domain;
                             max_xcat_entry_gap_cm::Float64=0.0)
    max_xcat_entry_gap_cm >= 0.0 || error("max_xcat_entry_gap_cm must be nonnegative")
    domain === nothing && return (
        valid=true,
        predicted_segments=count(!, tree.is_xcat),
        allowed_xcat_entries=0,
        allowed_xcat_entry_segments=0,
        invalid_segments=Int[],
        invalid_count=0,
        max_invalid_length_cm=0.0,
    )
    predicted_segments = 0
    allowed_xcat_entry_segments = BitSet()
    allowed_xcat_entries = 0
    for segment in eachindex(tree.segment_start)
        tree.is_xcat[segment] && continue
        tree.segment_label[segment] ==
            PREDICTED_XCAT_INGRESS_LABEL || continue
        chain = _growth_valid_labeled_xcat_ingress_chain(
            tree, segment, domain, max_xcat_entry_gap_cm)
        isempty(chain) && continue
        union!(allowed_xcat_entry_segments, chain)
        allowed_xcat_entries += 1
    end
    invalid_segments = Int[]
    max_invalid_length_cm = 0.0
    for seg in eachindex(tree.segment_start)
        tree.is_xcat[seg] && continue
        predicted_segments += 1
        start_v = tree.segment_start[seg]
        end_v = tree.segment_end[seg]
        a = tree.vertices[start_v]
        b = tree.vertices[end_v]
        _edge_stays_in_domain(domain, a, b) && continue
        seg in allowed_xcat_entry_segments && continue
        length_cm = norm(b - a)
        fixed_entry = false
        if _anchor_touches_xcat(tree, start_v) && _point_in_domain(domain, b)
            anchor = GrowthAnchor(start_v, 0, a)
            external_gap_cm = _growth_xcat_exit_excess_length_cm(
                tree, anchor, b, 0.5 * tree.segment_diameter_cm[seg])
            fixed_entry = external_gap_cm <=
                max_xcat_entry_gap_cm * (1.0 + 1.0e-9)
        end
        if fixed_entry
            allowed_xcat_entries += 1
        else
            push!(invalid_segments, seg)
            max_invalid_length_cm = max(max_invalid_length_cm, length_cm)
        end
    end
    return (
        valid=isempty(invalid_segments),
        predicted_segments=predicted_segments,
        allowed_xcat_entries=allowed_xcat_entries,
        allowed_xcat_entry_segments=length(allowed_xcat_entry_segments),
        invalid_segments=invalid_segments,
        invalid_count=length(invalid_segments),
        max_invalid_length_cm=max_invalid_length_cm,
    )
end

function assert_growth_domain!(tree::GrowthTree, domain; kwargs...)
    audit = growth_domain_audit(tree, domain; kwargs...)
    audit.valid && return audit
    preview = join(first(audit.invalid_segments, min(10, audit.invalid_count)), ", ")
    error("$(tree.name) has $(audit.invalid_count) predicted segment(s) outside the route domain; first ids: $(preview)")
end

function _domain_valid_neighbors(points::Vector{SVector{3, Float64}},
                                 candidates::Vector{Int},
                                 i::Int,
                                 k::Int,
                                 domain)
    pivot = points[i]
    valid = Tuple{Float64, Int}[]
    seen = Set{Int}()
    sizehint!(valid, k)
    for j in candidates
        (j == i || j in seen) && continue
        push!(seen, j)
        _edge_stays_in_domain(domain, pivot, points[j]) || continue
        push!(valid, (norm(points[j] - pivot), j))
    end
    sort!(valid, by=first)
    return valid[1:min(k, length(valid))]
end

function _sample_domain_neighbors_grid(points::Vector{SVector{3, Float64}},
                                       grid::PointCloudGrid,
                                       i::Int,
                                       k::Int,
                                       domain;
                                       initial_rings::Int=4,
                                       brute_force_limit::Int=100_000)
    n = length(points)
    n <= 1 && return Tuple{Float64, Int}[]
    initial_rings >= 0 || error("initial_rings must be nonnegative")
    brute_force_limit >= 0 || error("brute_force_limit must be nonnegative")
    wanted = min(k, n - 1)
    pivot = points[i]
    x, y, z = pivot
    cx, cy, cz = _point_grid_coords(grid, x, y, z)
    max_ring = _point_grid_max_ring(grid, cx, cy, cz)
    valid = Tuple{Float64, Int}[]
    sizehint!(valid, max(32, 8 * wanted))
    for ring in 0:max_ring
        for dz in -ring:ring
            iz = cz + dz
            (iz < 1 || iz > grid.dims[3]) && continue
            for dy in -ring:ring
                iy = cy + dy
                (iy < 1 || iy > grid.dims[2]) && continue
                for dx in -ring:ring
                    max(abs(dx), abs(dy), abs(dz)) == ring || continue
                    ix = cx + dx
                    (ix < 1 || ix > grid.dims[1]) && continue
                    linear = ix + (iy - 1) * grid.dims[1] +
                        (iz - 1) * grid.dims[1] * grid.dims[2]
                    cell = get(grid.cells, linear, nothing)
                    cell === nothing && continue
                    for j in cell
                        j == i && continue
                        _edge_stays_in_domain(domain, pivot, points[j]) || continue
                        push!(valid, (norm(points[j] - pivot), j))
                    end
                end
            end
        end
        if length(valid) >= wanted
            sort!(valid, by=x -> (x[1], x[2]))
            unseen_lower2 = _point_grid_unvisited_distance2(
                grid, cx, cy, cz, ring, x, y, z)
            valid[wanted][1]^2 <= unseen_lower2 && return valid[1:wanted]
        end
    end
    sort!(valid, by=x -> (x[1], x[2]))
    return valid[1:min(wanted, length(valid))]
end

function _complete_voxel_index_map(points::Vector{SVector{3, Float64}}, domain)
    n = length(points)
    n == count(domain.mask) || return nothing
    n <= typemax(Int32) || return nothing
    dims = size(domain.mask)
    point_id = zeros(Int32, dims)
    tolerance = max(1.0e-10, minimum(domain.spacing_cm) * 1.0e-9)
    for (id, point) in enumerate(points)
        i = round(Int, (point[1] - domain.origin_cm[1]) / domain.spacing_cm[1] + 0.5)
        j = round(Int, (point[2] - domain.origin_cm[2]) / domain.spacing_cm[2] + 0.5)
        k = round(Int, (point[3] - domain.origin_cm[3]) / domain.spacing_cm[3] + 0.5)
        (1 <= i <= dims[1] && 1 <= j <= dims[2] && 1 <= k <= dims[3]) || return nothing
        domain.mask[i, j, k] || return nothing
        point_id[i, j, k] == 0 || return nothing
        expected = domain.origin_cm +
            SVector((i - 0.5) * domain.spacing_cm[1],
                    (j - 0.5) * domain.spacing_cm[2],
                    (k - 0.5) * domain.spacing_cm[3])
        maximum(abs.(point - expected)) <= tolerance || return nothing
        point_id[i, j, k] = Int32(id)
    end
    return point_id
end

function _build_complete_voxel_first_shell_graph(
        points::Vector{SVector{3, Float64}}, domain, point_id::Array{Int32, 3};
        shell_balance_weight::Float64=0.0)
    n = length(points)
    dims = size(domain.mask)
    neighbors = [Int[] for _ in 1:n]
    costs = [Float64[] for _ in 1:n]
    sx, sy, sz = domain.spacing_cm
    function diagonal_has_clearance(i, j, k, dx, dy, dz)
        if dx != 0 && dy != 0
            point_id[i + dx, j, k] != 0 && point_id[i, j + dy, k] != 0 || return false
        end
        if dx != 0 && dz != 0
            point_id[i + dx, j, k] != 0 && point_id[i, j, k + dz] != 0 || return false
        end
        if dy != 0 && dz != 0
            point_id[i, j + dy, k] != 0 && point_id[i, j, k + dz] != 0 || return false
        end
        if dx != 0 && dy != 0 && dz != 0
            point_id[i + dx, j + dy, k] != 0 || return false
            point_id[i + dx, j, k + dz] != 0 || return false
            point_id[i, j + dy, k + dz] != 0 || return false
        end
        return true
    end
    Threads.@threads for id in 1:n
        point = points[id]
        i = round(Int, (point[1] - domain.origin_cm[1]) / sx + 0.5)
        j = round(Int, (point[2] - domain.origin_cm[2]) / sy + 0.5)
        k = round(Int, (point[3] - domain.origin_cm[3]) / sz + 0.5)
        local_neighbors = Int[]
        local_costs = Float64[]
        sizehint!(local_neighbors, 26)
        sizehint!(local_costs, 26)
        for dz in -1:1, dy in -1:1, dx in -1:1
            (dx == 0 && dy == 0 && dz == 0) && continue
            ni, nj, nk = i + dx, j + dy, k + dz
            (1 <= ni <= dims[1] && 1 <= nj <= dims[2] && 1 <= nk <= dims[3]) || continue
            neighbor = Int(point_id[ni, nj, nk])
            neighbor == 0 && continue
            diagonal_has_clearance(i, j, k, dx, dy, dz) || continue
            distance = sqrt((dx * sx)^2 + (dy * sy)^2 + (dz * sz)^2)
            cost = if shell_balance_weight == 0.0
                distance
            else
                midpoint = 0.5 .* (point + points[neighbor])
                distance * shell_midwall_cost(
                    domain, (midpoint[1], midpoint[2], midpoint[3]), shell_balance_weight)
            end
            push!(local_neighbors, neighbor)
            push!(local_costs, cost)
        end
        neighbors[id] = local_neighbors
        costs[id] = local_costs
    end
    println("[graph] complete voxel-center set detected; using local 26-neighbor first shell")
    flush(stdout)
    return DomainGraph(points, neighbors, costs, point_id, Int32[])
end

"""
Build the bounded local graph associated with one representative per occupied
`block_size^3` voxel block.

The generic sparse-point builder asks for the `k` nearest legal points.  In a
thin myocardial shell, a block can have fewer than `k` nearby representatives,
so that rule can create centimetre-scale chords to unrelated parts of the
heart.  Those chords remain centerline-domain legal but destroy the stated
spatial resolution of the route graph and can cross an earlier part of the
same prospective finite-radius vessel.

For blockwise points the complete local candidate set is known exactly: the at
most 26 representatives in face-, edge-, or corner-adjacent occupied blocks.
The six-face topology augmentation below remains responsible for adding any
missing within-tissue connectivity.  Thus no base edge is introduced merely
to satisfy a requested neighbor count.
"""
function _build_blockwise_local_first_shell_graph(
        points::Vector{SVector{3, Float64}}, domain;
        block_size::Int,
        maximum_neighbors::Int,
        shell_balance_weight::Float64=0.0)
    block_size > 0 || error("blockwise graph size must be positive")
    maximum_neighbors > 0 || error(
        "blockwise graph maximum-neighbor count must be positive")
    shell_balance_weight >= 0.0 || error(
        "shell_balance_weight must be nonnegative")
    length(points) <= typemax(Int32) || error(
        "Blockwise route graph exceeds Int32 node indexing")

    dims = size(domain.mask)
    block_dims = (cld(dims[1], block_size),
                  cld(dims[2], block_size),
                  cld(dims[3], block_size))
    block_slots = zeros(Int32, prod(block_dims))
    block_x = Vector{Int32}(undef, length(points))
    block_y = Vector{Int32}(undef, length(points))
    block_z = Vector{Int32}(undef, length(points))
    tolerance = max(1.0e-10, minimum(domain.spacing_cm) * 1.0e-9)

    for node in eachindex(points)
        point = points[node]
        i = round(Int,
            (point[1] - domain.origin_cm[1]) / domain.spacing_cm[1] + 0.5)
        j = round(Int,
            (point[2] - domain.origin_cm[2]) / domain.spacing_cm[2] + 0.5)
        k = round(Int,
            (point[3] - domain.origin_cm[3]) / domain.spacing_cm[3] + 0.5)
        (1 <= i <= dims[1] && 1 <= j <= dims[2] &&
            1 <= k <= dims[3] && domain.mask[i, j, k]) || error(
            "Blockwise route point $(node) is not a foreground voxel center")
        expected = voxel_center_cm(domain, i, j, k)
        maximum(abs.(point - expected)) <= tolerance || error(
            "Blockwise route point $(node) is not aligned to the voxel lattice")
        bx, by, bz = div(i - 1, block_size) + 1,
                     div(j - 1, block_size) + 1,
                     div(k - 1, block_size) + 1
        block_linear = _route_block_grid_index(bx, by, bz, block_dims)
        block_slots[block_linear] == 0 || error(
            "Blockwise routing requires exactly one point per occupied block")
        block_slots[block_linear] = Int32(node)
        block_x[node] = Int32(bx)
        block_y[node] = Int32(by)
        block_z[node] = Int32(bz)
    end

    neighbors = [Int[] for _ in eachindex(points)]
    costs = [Float64[] for _ in eachindex(points)]
    Threads.@threads for node in eachindex(points)
        bx, by, bz = Int(block_x[node]), Int(block_y[node]), Int(block_z[node])
        candidates = Tuple{Float64, Int}[]
        sizehint!(candidates, 26)
        for dz in -1:1, dy in -1:1, dx in -1:1
            dx == 0 && dy == 0 && dz == 0 && continue
            nx, ny, nz = bx + dx, by + dy, bz + dz
            (1 <= nx <= block_dims[1] &&
                1 <= ny <= block_dims[2] &&
                1 <= nz <= block_dims[3]) || continue
            neighbor = Int(block_slots[
                _route_block_grid_index(nx, ny, nz, block_dims)])
            neighbor == 0 && continue
            _edge_stays_in_domain(
                domain, points[node], points[neighbor]) || continue
            push!(candidates, (norm(points[neighbor] - points[node]), neighbor))
        end
        sort!(candidates; by=candidate -> (candidate[1], candidate[2]))
        length(candidates) > maximum_neighbors &&
            resize!(candidates, maximum_neighbors)
        local_neighbors = Int[candidate[2] for candidate in candidates]
        local_costs = Float64[]
        sizehint!(local_costs, length(candidates))
        for (distance, neighbor) in candidates
            midpoint = 0.5 .* (points[node] + points[neighbor])
            push!(local_costs, distance * shell_midwall_cost(
                domain, (midpoint[1], midpoint[2], midpoint[3]),
                shell_balance_weight))
        end
        neighbors[node] = local_neighbors
        costs[node] = local_costs
    end

    # `maximum_neighbors < 26` can make the directed nearest subset
    # asymmetric. Preserve the package-wide undirected graph contract without
    # changing an already computed edge cost.
    for node in eachindex(points)
        for position in eachindex(neighbors[node])
            neighbor = neighbors[node][position]
            if findfirst(==(node), neighbors[neighbor]) === nothing
                push!(neighbors[neighbor], node)
                push!(costs[neighbor], costs[node][position])
            end
        end
    end
    return DomainGraph(points, neighbors, costs)
end

@inline function _route_block_grid_index(bx::Int, by::Int, bz::Int,
                                         dims::NTuple{3, Int})
    return bx + (by - 1) * dims[1] +
        (bz - 1) * dims[1] * dims[2]
end

@inline function _route_block_local_index(lx::Int, ly::Int, lz::Int,
                                          block_size::Int)
    return lx + (ly - 1) * block_size +
        (lz - 1) * block_size * block_size
end

@inline function _route_block_local_subscripts(local_index::Int,
                                               block_size::Int)
    zero_based = local_index - 1
    lx = (zero_based % block_size) + 1
    ly = (div(zero_based, block_size) % block_size) + 1
    lz = div(zero_based, block_size * block_size) + 1
    return lx, ly, lz
end

function _route_union_find_root!(parent::Vector{Int32}, value::Int)
    root = value
    while Int(parent[root]) != root
        root = Int(parent[root])
    end
    current = value
    while Int(parent[current]) != current
        next = Int(parent[current])
        parent[current] = Int32(root)
        current = next
    end
    return root
end

function _route_union_find_union!(parent::Vector{Int32}, sizes::Vector{Int32},
                                  first::Int, second::Int)
    first_root = _route_union_find_root!(parent, first)
    second_root = _route_union_find_root!(parent, second)
    first_root == second_root && return false
    if sizes[first_root] < sizes[second_root] ||
            (sizes[first_root] == sizes[second_root] && first_root > second_root)
        first_root, second_root = second_root, first_root
    end
    parent[second_root] = Int32(first_root)
    sizes[first_root] += sizes[second_root]
    return true
end

function _route_block_component_path(labels::Vector{UInt8}, base::Int,
                                     block_size::Int, start::Int,
                                     target::Int)
    start == target && return UInt16[UInt16(start)]
    component_label = labels[base + start]
    component_label != 0 || error("Route connector starts outside the domain")
    labels[base + target] == component_label || error(
        "Route connector endpoints are not in the same within-block component")
    block_volume = block_size^3
    block_volume <= typemax(UInt16) || error(
        "Topology-preserving route blocks support at most $(typemax(UInt16)) voxels")
    predecessor = zeros(UInt16, block_volume)
    queue = UInt16[UInt16(start)]
    predecessor[start] = UInt16(start)
    head = 1
    while head <= length(queue)
        local_index = Int(queue[head])
        head += 1
        local_index == target && break
        lx, ly, lz = _route_block_local_subscripts(local_index, block_size)
        for (dx, dy, dz) in ((-1, 0, 0), (1, 0, 0),
                             (0, -1, 0), (0, 1, 0),
                             (0, 0, -1), (0, 0, 1))
            nx, ny, nz = lx + dx, ly + dy, lz + dz
            (1 <= nx <= block_size && 1 <= ny <= block_size &&
                1 <= nz <= block_size) || continue
            neighbor = _route_block_local_index(nx, ny, nz, block_size)
            predecessor[neighbor] == 0 || continue
            labels[base + neighbor] == component_label || continue
            predecessor[neighbor] = UInt16(local_index)
            push!(queue, UInt16(neighbor))
        end
    end
    predecessor[target] != 0 || error(
        "Within-block six-face connector path could not be reconstructed")
    path = UInt16[]
    current = target
    while current != start
        push!(path, UInt16(current))
        current = Int(predecessor[current])
    end
    push!(path, UInt16(start))
    reverse!(path)
    return path
end

function _add_required_domain_graph_edge!(graph::DomainGraph, first::Int,
                                          second::Int, domain;
                                          shell_balance_weight::Float64=0.0)
    first == second && return false
    a = graph.points[first]
    b = graph.points[second]
    _edge_stays_in_domain(domain, a, b) || error(
        "A required topology connector edge leaves the route domain")
    distance = norm(b - a)
    midpoint = 0.5 .* (a + b)
    cost = distance * shell_midwall_cost(
        domain, (midpoint[1], midpoint[2], midpoint[3]),
        shell_balance_weight)
    added = false
    if findfirst(==(second), graph.neighbors[first]) === nothing
        push!(graph.neighbors[first], second)
        push!(graph.costs[first], cost)
        added = true
    end
    if findfirst(==(first), graph.neighbors[second]) === nothing
        push!(graph.neighbors[second], first)
        push!(graph.costs[second], cost)
        added = true
    end
    return added
end

"""
    _augment_blockwise_six_face_connectivity!(graph, domain; block_size, ...)

Constructively make a blockwise route graph connected whenever the voxel
domain is six-face connected. The input must contain exactly one voxel-center
representative for every occupied `block_size^3` block, as produced by
`coverage_target_points_blockwise`.

Each within-block six-face component becomes a quotient node. Existing legal
graph edges are first unioned. The domain is then scanned only at positive
block faces; whenever a face-adjacent voxel pair joins two still-disconnected
quotient groups, the exact within-block six-face paths to that portal are
inserted as required graph edges. Consequently every added edge joins either
two centers in the same foreground voxel or two positive-face-adjacent
foreground voxels. Connectivity is therefore inherited from the tissue graph,
not inferred from a larger Euclidean neighbor count.
"""
function _augment_blockwise_six_face_connectivity!(
        graph::DomainGraph, domain; block_size::Int,
        shell_balance_weight::Float64=0.0)
    block_size > 0 || error("connectivity block_size must be positive")
    shell_balance_weight >= 0.0 || error(
        "shell_balance_weight must be nonnegative")
    original_nodes = length(graph.points)
    original_nodes > 0 || error(
        "Cannot enforce topology on an empty route graph")
    original_nodes <= typemax(Int32) || error(
        "Topology-preserving route graph exceeds Int32 node indexing")
    block_volume = block_size^3
    block_volume <= typemax(UInt8) || error(
        "Topology-preserving block_size=$(block_size) can contain more than " *
        "$(typemax(UInt8)) local components")
    block_volume <= typemax(UInt16) || error(
        "Topology-preserving block_size=$(block_size) exceeds local indexing")

    dims = size(domain.mask)
    block_dims = (cld(dims[1], block_size),
                  cld(dims[2], block_size),
                  cld(dims[3], block_size))
    block_slots = zeros(Int32, prod(block_dims))
    block_bx = Vector{Int32}(undef, original_nodes)
    block_by = Vector{Int32}(undef, original_nodes)
    block_bz = Vector{Int32}(undef, original_nodes)
    existing_local = Vector{UInt16}(undef, original_nodes)
    tolerance = max(1.0e-10, minimum(domain.spacing_cm) * 1.0e-9)

    for node in 1:original_nodes
        point = graph.points[node]
        i = round(Int,
            (point[1] - domain.origin_cm[1]) / domain.spacing_cm[1] + 0.5)
        j = round(Int,
            (point[2] - domain.origin_cm[2]) / domain.spacing_cm[2] + 0.5)
        k = round(Int,
            (point[3] - domain.origin_cm[3]) / domain.spacing_cm[3] + 0.5)
        (1 <= i <= dims[1] && 1 <= j <= dims[2] && 1 <= k <= dims[3] &&
            domain.mask[i, j, k]) || error(
            "Blockwise route point $(node) is not a foreground voxel center")
        expected = voxel_center_cm(domain, i, j, k)
        maximum(abs.(point - expected)) <= tolerance || error(
            "Blockwise route point $(node) is not aligned to the voxel lattice")
        bx, by, bz = div(i - 1, block_size) + 1,
                     div(j - 1, block_size) + 1,
                     div(k - 1, block_size) + 1
        block_linear = _route_block_grid_index(bx, by, bz, block_dims)
        block_slots[block_linear] == 0 || error(
            "Topology-preserving routing requires exactly one point per occupied block")
        block_slots[block_linear] = Int32(node)
        block_bx[node] = Int32(bx)
        block_by[node] = Int32(by)
        block_bz[node] = Int32(bz)
        lx = i - (bx - 1) * block_size
        ly = j - (by - 1) * block_size
        lz = k - (bz - 1) * block_size
        existing_local[node] = UInt16(
            _route_block_local_index(lx, ly, lz, block_size))
    end

    labels = zeros(UInt8, original_nodes * block_volume)
    component_offsets = Vector{Int32}(undef, original_nodes + 1)
    component_representative_local = UInt16[]
    component_block_slot = Int32[]
    local_queue = Int[]
    sizehint!(local_queue, block_volume)
    foreground_visited = 0
    nx, ny, nz = dims

    for slot in 1:original_nodes
        component_offsets[slot] = Int32(length(component_representative_local) + 1)
        bx, by, bz = Int(block_bx[slot]), Int(block_by[slot]), Int(block_bz[slot])
        i0, j0, k0 = (bx - 1) * block_size + 1,
                     (by - 1) * block_size + 1,
                     (bz - 1) * block_size + 1
        i1, j1, k1 = min(i0 + block_size - 1, nx),
                     min(j0 + block_size - 1, ny),
                     min(k0 + block_size - 1, nz)
        ci, cj, ck = i0 + 0.5 * (i1 - i0),
                     j0 + 0.5 * (j1 - j0),
                     k0 + 0.5 * (k1 - k0)
        base = (slot - 1) * block_volume
        local_component_count = 0
        for local_index in 1:block_volume
            labels[base + local_index] == 0 || continue
            lx, ly, lz = _route_block_local_subscripts(local_index, block_size)
            i, j, k = i0 + lx - 1, j0 + ly - 1, k0 + lz - 1
            (i <= nx && j <= ny && k <= nz && domain.mask[i, j, k]) || continue
            local_component_count += 1
            local_component_count <= typemax(UInt8) || error(
                "Within-block component count exceeds UInt8 representation")
            component_label = UInt8(local_component_count)
            empty!(local_queue)
            push!(local_queue, local_index)
            labels[base + local_index] = component_label
            foreground_visited += 1
            best_local = local_index
            best_cost = (i - ci)^2 + (j - cj)^2 + (k - ck)^2
            best_linear = i + (j - 1) * nx + (k - 1) * nx * ny
            head = 1
            while head <= length(local_queue)
                current = local_queue[head]
                head += 1
                cx, cy, cz = _route_block_local_subscripts(current, block_size)
                gi, gj, gk = i0 + cx - 1, j0 + cy - 1, k0 + cz - 1
                current_cost = (gi - ci)^2 + (gj - cj)^2 + (gk - ck)^2
                current_linear = gi + (gj - 1) * nx + (gk - 1) * nx * ny
                if current_cost < best_cost ||
                        (current_cost == best_cost && current_linear < best_linear)
                    best_local = current
                    best_cost = current_cost
                    best_linear = current_linear
                end
                for (dx, dy, dz) in ((-1, 0, 0), (1, 0, 0),
                                     (0, -1, 0), (0, 1, 0),
                                     (0, 0, -1), (0, 0, 1))
                    qx, qy, qz = cx + dx, cy + dy, cz + dz
                    (1 <= qx <= block_size && 1 <= qy <= block_size &&
                        1 <= qz <= block_size) || continue
                    neighbor = _route_block_local_index(
                        qx, qy, qz, block_size)
                    labels[base + neighbor] == 0 || continue
                    ni, nj, nk = i0 + qx - 1, j0 + qy - 1, k0 + qz - 1
                    (ni <= nx && nj <= ny && nk <= nz &&
                        domain.mask[ni, nj, nk]) || continue
                    labels[base + neighbor] = component_label
                    foreground_visited += 1
                    push!(local_queue, neighbor)
                end
            end
            push!(component_representative_local, UInt16(best_local))
            push!(component_block_slot, Int32(slot))
        end
        local_component_count > 0 || error(
            "A supplied blockwise route point belongs to an empty block")
    end
    component_offsets[end] = Int32(length(component_representative_local) + 1)
    foreground_visited == count(domain.mask) || error(
        "Blockwise route points do not cover every foreground domain block: " *
        "visited $(foreground_visited) of $(count(domain.mask)) voxels")

    component_count = length(component_representative_local)
    component_count <= typemax(Int32) || error(
        "Topology quotient exceeds Int32 component indexing")
    component_entry_local = copy(component_representative_local)
    component_graph_node = zeros(Int32, component_count)
    original_node_component = zeros(Int32, original_nodes)

    for slot in 1:original_nodes
        base = (slot - 1) * block_volume
        local_index = Int(existing_local[slot])
        component_label = Int(labels[base + local_index])
        component_label > 0 || error(
            "Existing block representative is not in a local foreground component")
        component = Int(component_offsets[slot]) + component_label - 1
        component_entry_local[component] = UInt16(local_index)
        component_graph_node[component] = Int32(slot)
        original_node_component[slot] = Int32(component)
    end

    for component in 1:component_count
        component_graph_node[component] != 0 && continue
        slot = Int(component_block_slot[component])
        bx, by, bz = Int(block_bx[slot]), Int(block_by[slot]), Int(block_bz[slot])
        lx, ly, lz = _route_block_local_subscripts(
            Int(component_entry_local[component]), block_size)
        i, j, k = (bx - 1) * block_size + lx,
                  (by - 1) * block_size + ly,
                  (bz - 1) * block_size + lz
        push!(graph.points, voxel_center_cm(domain, i, j, k))
        push!(graph.neighbors, Int[])
        push!(graph.costs, Float64[])
        component_graph_node[component] = Int32(length(graph.points))
    end
    added_component_representatives = length(graph.points) - original_nodes

    base_component_labels, base_component_count = graph_connected_components(
        DomainGraph(graph.points[1:original_nodes],
            graph.neighbors[1:original_nodes], graph.costs[1:original_nodes]))
    # The sliced diagnostic graph can retain neighbor ids only in the original
    # range because extra representatives have no edges at this point.
    length(base_component_labels) == original_nodes || error(
        "Base route-graph diagnostic size mismatch")

    union_parent = Int32.(1:component_count)
    union_sizes = ones(Int32, component_count)
    for node in 1:original_nodes
        first_component = Int(original_node_component[node])
        for neighbor in graph.neighbors[node]
            neighbor <= original_nodes || continue
            second_component = Int(original_node_component[neighbor])
            _route_union_find_union!(union_parent, union_sizes,
                first_component, second_component)
        end
    end
    initial_quotient_groups = count(1:component_count) do component
        _route_union_find_root!(union_parent, component) == component
    end

    portal_type = NTuple{6, Int32}
    required_portals = portal_type[]
    function consider_portal(slot_a::Int, local_a::Int,
                             slot_b::Int, local_b::Int)
        slot_a > 0 && slot_b > 0 || return nothing
        base_a = (slot_a - 1) * block_volume
        base_b = (slot_b - 1) * block_volume
        label_a = Int(labels[base_a + local_a])
        label_b = Int(labels[base_b + local_b])
        (label_a > 0 && label_b > 0) || return nothing
        component_a = Int(component_offsets[slot_a]) + label_a - 1
        component_b = Int(component_offsets[slot_b]) + label_b - 1
        if _route_union_find_union!(union_parent, union_sizes,
                                    component_a, component_b)
            push!(required_portals,
                (Int32(component_a), Int32(component_b),
                 Int32(slot_a), Int32(slot_b),
                 Int32(local_a), Int32(local_b)))
        end
        return nothing
    end

    for slot in 1:original_nodes
        bx, by, bz = Int(block_bx[slot]), Int(block_by[slot]), Int(block_bz[slot])
        i0, j0, k0 = (bx - 1) * block_size + 1,
                     (by - 1) * block_size + 1,
                     (bz - 1) * block_size + 1
        lxmax = min(block_size, nx - i0 + 1)
        lymax = min(block_size, ny - j0 + 1)
        lzmax = min(block_size, nz - k0 + 1)
        if bx < block_dims[1]
            neighbor_slot = Int(block_slots[
                _route_block_grid_index(bx + 1, by, bz, block_dims)])
            if neighbor_slot > 0
                for lz in 1:lzmax, ly in 1:lymax
                    consider_portal(slot,
                        _route_block_local_index(lxmax, ly, lz, block_size),
                        neighbor_slot,
                        _route_block_local_index(1, ly, lz, block_size))
                end
            end
        end
        if by < block_dims[2]
            neighbor_slot = Int(block_slots[
                _route_block_grid_index(bx, by + 1, bz, block_dims)])
            if neighbor_slot > 0
                for lz in 1:lzmax, lx in 1:lxmax
                    consider_portal(slot,
                        _route_block_local_index(lx, lymax, lz, block_size),
                        neighbor_slot,
                        _route_block_local_index(lx, 1, lz, block_size))
                end
            end
        end
        if bz < block_dims[3]
            neighbor_slot = Int(block_slots[
                _route_block_grid_index(bx, by, bz + 1, block_dims)])
            if neighbor_slot > 0
                for ly in 1:lymax, lx in 1:lxmax
                    consider_portal(slot,
                        _route_block_local_index(lx, ly, lzmax, block_size),
                        neighbor_slot,
                        _route_block_local_index(lx, ly, 1, block_size))
                end
            end
        end
    end

    quotient_groups = count(1:component_count) do component
        _route_union_find_root!(union_parent, component) == component
    end
    quotient_groups == 1 || error(
        "Six-face tissue quotient has $(quotient_groups) components; " *
        "the supplied route domain is not six-face connected")

    waypoint_nodes = Dict{UInt64, Int32}()
    function graph_node_for_local(slot::Int, local_index::Int)
        base = (slot - 1) * block_volume
        component_label = Int(labels[base + local_index])
        component_label > 0 || error(
            "Required topology waypoint is outside the route domain")
        component = Int(component_offsets[slot]) + component_label - 1
        if Int(component_entry_local[component]) == local_index
            return Int(component_graph_node[component])
        end
        key = (UInt64(slot) << 16) | UInt64(local_index)
        existing = get(waypoint_nodes, key, Int32(0))
        existing != 0 && return Int(existing)
        bx, by, bz = Int(block_bx[slot]), Int(block_by[slot]), Int(block_bz[slot])
        lx, ly, lz = _route_block_local_subscripts(local_index, block_size)
        i, j, k = (bx - 1) * block_size + lx,
                  (by - 1) * block_size + ly,
                  (bz - 1) * block_size + lz
        push!(graph.points, voxel_center_cm(domain, i, j, k))
        push!(graph.neighbors, Int[])
        push!(graph.costs, Float64[])
        node = length(graph.points)
        node <= typemax(Int32) || error(
            "Topology-preserving route graph exceeds Int32 node indexing")
        waypoint_nodes[key] = Int32(node)
        return node
    end

    required_edges_added = 0
    for portal in required_portals
        component_a, component_b = Int(portal[1]), Int(portal[2])
        slot_a, slot_b = Int(portal[3]), Int(portal[4])
        local_a, local_b = Int(portal[5]), Int(portal[6])
        path_a = _route_block_component_path(
            labels, (slot_a - 1) * block_volume, block_size,
            Int(component_entry_local[component_a]), local_a)
        path_b = _route_block_component_path(
            labels, (slot_b - 1) * block_volume, block_size,
            Int(component_entry_local[component_b]), local_b)
        nodes_a = [graph_node_for_local(slot_a, Int(local_index))
                   for local_index in path_a]
        nodes_b = [graph_node_for_local(slot_b, Int(local_index))
                   for local_index in path_b]
        for index in 2:length(nodes_a)
            required_edges_added += _add_required_domain_graph_edge!(
                graph, nodes_a[index - 1], nodes_a[index], domain;
                shell_balance_weight=shell_balance_weight)
        end
        required_edges_added += _add_required_domain_graph_edge!(
            graph, nodes_a[end], nodes_b[end], domain;
            shell_balance_weight=shell_balance_weight)
        for index in length(nodes_b):-1:2
            required_edges_added += _add_required_domain_graph_edge!(
                graph, nodes_b[index], nodes_b[index - 1], domain;
                shell_balance_weight=shell_balance_weight)
        end
    end

    empty!(graph.component_labels)
    final_labels, final_component_count = graph_connected_components(graph)
    final_component_count == 1 || error(
        "Constructed topology connectors left $(final_component_count) route-graph components")
    all(label == 1 for label in final_labels) || error(
        "Final route-graph component labels are inconsistent")
    added_waypoint_nodes = length(graph.points) - original_nodes -
        added_component_representatives
    println("[graph-topology] six-face quotient connected: " *
        "base_components=$(base_component_count) " *
        "block_components=$(component_count) " *
        "initial_quotient_groups=$(initial_quotient_groups) " *
        "required_portals=$(length(required_portals)) " *
        "added_component_representatives=$(added_component_representatives) " *
        "added_waypoint_nodes=$(added_waypoint_nodes) " *
        "required_edges_added=$(required_edges_added) " *
        "final_nodes=$(length(graph.points))")
    flush(stdout)
    return (
        base_components=base_component_count,
        block_components=component_count,
        initial_quotient_groups=initial_quotient_groups,
        required_portals=length(required_portals),
        added_component_representatives=added_component_representatives,
        added_waypoint_nodes=added_waypoint_nodes,
        required_edges_added=required_edges_added,
        final_nodes=length(graph.points),
        final_components=final_component_count,
    )
end

function build_domain_graph(points_cm::Matrix{Float64}, domain; k::Int=10,
                            shell_balance_weight::Float64=0.0,
                            ensure_six_face_connectivity::Bool=false,
                            connectivity_block_size::Int=0)
    k > 0 || error("graph neighbor count k must be positive")
    shell_balance_weight >= 0.0 || error("shell_balance_weight must be nonnegative")
    ensure_six_face_connectivity && connectivity_block_size <= 0 && error(
        "connectivity_block_size must be positive when six-face graph connectivity is required")
    pts = [SVector(points_cm[i, 1], points_cm[i, 2], points_cm[i, 3]) for i in axes(points_cm, 1)]
    if k == 26
        point_id = _complete_voxel_index_map(pts, domain)
        if point_id !== nothing
            graph = _build_complete_voxel_first_shell_graph(
                pts, domain, point_id; shell_balance_weight=shell_balance_weight)
            if ensure_six_face_connectivity
                _, component_count = graph_connected_components(graph)
                component_count == 1 || error(
                    "Complete voxel route graph has $(component_count) components")
            end
            return graph
        end
    end
    if ensure_six_face_connectivity
        graph = _build_blockwise_local_first_shell_graph(
            pts, domain;
            block_size=connectivity_block_size,
            maximum_neighbors=k,
            shell_balance_weight=shell_balance_weight)
        _augment_blockwise_six_face_connectivity!(graph, domain;
            block_size=connectivity_block_size,
            shell_balance_weight=shell_balance_weight)
        return graph
    end
    point_matrix = Matrix{Float64}(undef, length(pts), 3)
    for i in eachindex(pts)
        point_matrix[i, 1] = pts[i][1]
        point_matrix[i, 2] = pts[i][2]
        point_matrix[i, 3] = pts[i][3]
    end
    pad = 1e-6
    lo = (
        minimum(point_matrix[:, 1]) - pad,
        minimum(point_matrix[:, 2]) - pad,
        minimum(point_matrix[:, 3]) - pad,
    )
    hi = (
        maximum(point_matrix[:, 1]) + pad,
        maximum(point_matrix[:, 2]) + pad,
        maximum(point_matrix[:, 3]) + pad,
    )
    grid = _build_point_grid(point_matrix, lo, hi; max_extent_divisor=0.0)
    n = length(pts)
    neighbors = [Int[] for _ in 1:n]
    costs = [Float64[] for _ in 1:n]
    # Threaded graph construction — each thread writes only to its own index
    Threads.@threads for i in 1:n
        local_neighbors = Int[]
        local_costs = Float64[]
        for (d, j) in _sample_domain_neighbors_grid(pts, grid, i, k, domain)
            mid = 0.5 .* (pts[i] + pts[j])
            base_cost = d * shell_midwall_cost(domain, (mid[1], mid[2], mid[3]), shell_balance_weight)
            push!(local_neighbors, j)
            push!(local_costs, base_cost)
        end
        neighbors[i] = local_neighbors
        costs[i] = local_costs
    end
    for i in 1:n
        for idx in eachindex(neighbors[i])
            j = neighbors[i][idx]
            if findfirst(==(i), neighbors[j]) === nothing
                push!(neighbors[j], i)
                push!(costs[j], costs[i][idx])
            end
        end
    end
    graph = DomainGraph(pts, neighbors, costs)
    return graph
end

function _build_graph_spatial_grid(graph::DomainGraph)
    mat = Matrix{Float64}(undef, length(graph.points), 3)
    for i in eachindex(graph.points)
        mat[i, 1] = graph.points[i][1]
        mat[i, 2] = graph.points[i][2]
        mat[i, 3] = graph.points[i][3]
    end
    pad = 1e-6
    lo = (minimum(mat[:, 1]) - pad, minimum(mat[:, 2]) - pad, minimum(mat[:, 3]) - pad)
    hi = (maximum(mat[:, 1]) + pad, maximum(mat[:, 2]) + pad, maximum(mat[:, 3]) + pad)
    grid = _build_point_grid(mat, lo, hi; max_extent_divisor=0.0)
    maximum_edge_length_cm = 0.0
    for first in eachindex(graph.points)
        for second in graph.neighbors[first]
            first < second || continue
            maximum_edge_length_cm = max(
                maximum_edge_length_cm,
                norm(graph.points[second] - graph.points[first]))
        end
    end
    isfinite(maximum_edge_length_cm) || error(
        "route graph has a nonfinite geometric edge length")
    return GraphSpatialGrid(graph.points, grid, maximum_edge_length_cm)
end

function _nearest_graph_index(sgrid::GraphSpatialGrid, point::SVector{3, Float64})
    return _exact_nearest_point_index(sgrid.points, sgrid.grid, point)
end

function _nearest_graph_index(graph::DomainGraph, point::SVector{3, Float64})
    best_idx = 1
    best_d = Inf
    for (i, p) in enumerate(graph.points)
        d = norm(point - p)
        if d < best_d
            best_d = d
            best_idx = i
        end
    end
    return best_idx, best_d
end

# ── Heap-based Dijkstra ──

function _heap_sift_up!(heap::Vector{Tuple{Float64,Int}}, i::Int)
    while i > 1
        p = i >> 1
        heap[p][1] <= heap[i][1] && break
        heap[p], heap[i] = heap[i], heap[p]
        i = p
    end
end

function _heap_sift_down!(heap::Vector{Tuple{Float64,Int}}, i::Int)
    n = length(heap)
    while true
        s = i
        l = 2i
        r = 2i + 1
        l <= n && heap[l][1] < heap[s][1] && (s = l)
        r <= n && heap[r][1] < heap[s][1] && (s = r)
        s == i && break
        heap[s], heap[i] = heap[i], heap[s]
        i = s
    end
end

function _heap_push!(heap::Vector{Tuple{Float64,Int}}, item::Tuple{Float64,Int})
    push!(heap, item)
    _heap_sift_up!(heap, length(heap))
end

function _heap_replace_min!(heap::Vector{Tuple{Float64,Int}}, item::Tuple{Float64,Int})
    heap[1] = item
    _heap_sift_down!(heap, 1)
    return heap
end

function _heap_pop!(heap::Vector{Tuple{Float64,Int}})
    item = heap[1]
    last = pop!(heap)
    if !isempty(heap)
        heap[1] = last
        _heap_sift_down!(heap, 1)
    end
    return item
end

function _shortest_path(graph::DomainGraph, source::Int, target::Int;
                        turn_penalty::Float64=0.0)
    turn_penalty == 0.0 || error("nonzero turn_penalty requires directed-edge path state and is disabled; use 0.0")
    source == target && return [source]
    n = length(graph.points)
    dist = fill(Inf, n)
    prev = fill(0, n)
    dist[source] = 0.0
    heap = Tuple{Float64,Int}[(0.0, source)]
    sizehint!(heap, min(n, 4096))
    while !isempty(heap)
        d_u, u = _heap_pop!(heap)
        d_u > dist[u] && continue
        u == target && break
        for (v, c) in zip(graph.neighbors[u], graph.costs[u])
            alt = dist[u] + c
            if alt < dist[v]
                dist[v] = alt
                prev[v] = u
                _heap_push!(heap, (alt, v))
            end
        end
    end
    prev[target] == 0 && return Int[]
    path = Int[]
    u = target
    while u != 0
        push!(path, u)
        u = prev[u]
    end
    reverse!(path)
    return path
end

# ── Path processing: subsample, dedupe, smooth, Catmull-Rom ──

function _shortest_path_astar!(workspace::RouteWorkspace, graph::DomainGraph,
                               source::Int, target::Int;
                               turn_penalty::Float64=0.0,
                               forbidden_nodes::Union{Nothing, AbstractSet{Int}}=nothing,
                               forbidden_edges::Union{Nothing, Set{UInt64}}=nothing,
                               edge_is_forbidden=nothing)
    turn_penalty == 0.0 || error("nonzero turn_penalty requires directed-edge path state and is disabled; use 0.0")
    source == target && return [source]
    stamp = _next_route_stamp!(workspace)
    target_pt = graph.points[target]

    workspace.dist[source] = 0.0
    workspace.prev[source] = 0
    workspace.seen[source] = stamp
    _route_heap_push_or_decrease!(workspace, source,
        norm(graph.points[source] - target_pt), stamp)

    while !isempty(workspace.heap)
        _, u = _route_heap_pop!(workspace)
        workspace.closed[u] == stamp && continue
        workspace.closed[u] = stamp
        u == target && break

        for (v, c) in zip(graph.neighbors[u], graph.costs[u])
            forbidden_nodes !== nothing && v in forbidden_nodes && continue
            forbidden_edges !== nothing &&
                _route_undirected_edge_key(u, v) in forbidden_edges && continue
            edge_is_forbidden !== nothing && edge_is_forbidden(u, v) && continue
            workspace.closed[v] == stamp && continue
            alt = workspace.dist[u] + c
            if workspace.seen[v] != stamp || alt < workspace.dist[v]
                workspace.seen[v] = stamp
                workspace.dist[v] = alt
                workspace.prev[v] = u
                _route_heap_push_or_decrease!(workspace, v,
                    alt + norm(graph.points[v] - target_pt), stamp)
            end
        end
    end

    workspace.seen[target] == stamp || return Int[]
    path = Int[]
    u = target
    while u != 0
        push!(path, u)
        u = workspace.prev[u]
    end
    reverse!(path)
    return path
end

"""
    _shortest_path_astar_candidates!(workspace, graph, sources, source_costs,
                                     goals, goal_costs, target_point; ...)

Return the globally minimum-cost route across the supplied connector
candidates. `source_costs` and `goal_costs` are the exact off-graph connector
costs. The Euclidean distance to `target_point` remains an admissible and
consistent heuristic because every graph edge costs at least its Euclidean
length and each goal connector is a straight Euclidean segment.
"""
function _shortest_path_astar_candidates!(
        workspace::RouteWorkspace,
        graph::DomainGraph,
        sources::AbstractVector{Int},
        source_costs::AbstractVector{Float64},
        goals::AbstractVector{Int},
        goal_costs::AbstractVector{Float64},
        target_point::SVector{3, Float64};
        turn_penalty::Float64=0.0,
        forbidden_nodes::Union{Nothing, AbstractSet{Int}}=nothing,
        forbidden_edges::Union{Nothing, Set{UInt64}}=nothing,
        edge_is_forbidden=nothing,
        closed_nodes_out::Union{Nothing, Vector{Int}}=nothing,
        maximum_closed_nodes::Int=typemax(Int),
        search_status_out::Union{Nothing, Base.RefValue{Symbol}}=nothing)
    lock(workspace.operation_lock)
    try
    turn_penalty == 0.0 || error(
        "nonzero turn_penalty requires directed-edge path state and is disabled; use 0.0")
    length(sources) == length(source_costs) ||
        error("source connector count does not match source count")
    length(goals) == length(goal_costs) ||
        error("goal connector count does not match goal count")
    isempty(sources) && return Int[]
    isempty(goals) && return Int[]
    node_count = length(graph.points)
    all(source -> 1 <= source <= node_count, sources) ||
        error("candidate source is outside the route graph")
    all(goal -> 1 <= goal <= node_count, goals) ||
        error("candidate goal is outside the route graph")
    all(cost -> isfinite(cost) && cost >= 0.0, source_costs) ||
        error("source connector costs must be finite and nonnegative")
    all(cost -> isfinite(cost) && cost >= 0.0, goal_costs) ||
        error("goal connector costs must be finite and nonnegative")
    maximum_closed_nodes >= 1 || error(
        "maximum closed-node count must be positive")
    search_status_out !== nothing && (search_status_out[] = :searching)
    closed_nodes_out !== nothing && empty!(closed_nodes_out)

    # Goal connectors are sparse (at most the local voxel neighborhood), but
    # the search may close millions of graph nodes. Index them once so goal
    # detection does not rescan every connector for every closed node.
    goal_cost_by_node = Dict{Int, Float64}()
    sizehint!(goal_cost_by_node, length(goals))
    for (goal, connector_cost) in zip(goals, goal_costs)
        goal_cost_by_node[goal] = min(
            get(goal_cost_by_node, goal, Inf), connector_cost)
    end

    stamp = _next_route_stamp!(workspace)
    for (source, connector_cost) in zip(sources, source_costs)
        if workspace.seen[source] != stamp || connector_cost < workspace.dist[source]
            workspace.dist[source] = connector_cost
            workspace.prev[source] = 0
            workspace.seen[source] = stamp
            _route_heap_push_or_decrease!(workspace, source,
                connector_cost + norm(graph.points[source] - target_point), stamp)
        end
    end
    if isempty(workspace.heap)
        search_status_out !== nothing && (search_status_out[] = :unreachable)
        return Int[]
    end

    best_goal = 0
    best_total_cost = Inf
    closed_count = 0
    while !isempty(workspace.heap)
        priority, u = _route_heap_pop!(workspace)
        priority >= best_total_cost && break
        workspace.closed[u] == stamp && continue
        if closed_count >= maximum_closed_nodes
            search_status_out !== nothing &&
                (search_status_out[] = :budget_exhausted)
            return Int[]
        end
        workspace.closed[u] = stamp
        closed_count += 1
        closed_nodes_out !== nothing && push!(closed_nodes_out, u)

        goal_connector_cost = get(goal_cost_by_node, u, Inf)
        if isfinite(goal_connector_cost)
            total_cost = workspace.dist[u] + goal_connector_cost
            if total_cost < best_total_cost
                best_total_cost = total_cost
                best_goal = u
            end
        end

        for (v, cost) in zip(graph.neighbors[u], graph.costs[u])
            forbidden_nodes !== nothing && v in forbidden_nodes && continue
            forbidden_edges !== nothing &&
                _route_undirected_edge_key(u, v) in forbidden_edges && continue
            edge_is_forbidden !== nothing && edge_is_forbidden(u, v) && continue
            workspace.closed[v] == stamp && continue
            alternate_cost = workspace.dist[u] + cost
            if workspace.seen[v] != stamp || alternate_cost < workspace.dist[v]
                workspace.seen[v] = stamp
                workspace.dist[v] = alternate_cost
                workspace.prev[v] = u
                _route_heap_push_or_decrease!(workspace, v,
                    alternate_cost + norm(graph.points[v] - target_point), stamp)
            end
        end
    end

    if best_goal == 0
        search_status_out !== nothing && (search_status_out[] = :unreachable)
        return Int[]
    end
    path = Int[]
    node = best_goal
    while node != 0
        push!(path, node)
        node = workspace.prev[node]
    end
    reverse!(path)
    search_status_out !== nothing && (search_status_out[] = :found)
    return path
    finally
        unlock(workspace.operation_lock)
    end
end

function _route_bidirectional_connectivity_path!(
        forward::RouteWorkspace,
        reverse_workspace::RouteWorkspace,
        graph::DomainGraph,
        sources::AbstractVector{Int},
        source_costs::AbstractVector{Float64},
        target::Int;
        forbidden_edges::Union{Nothing, Set{UInt64}}=nothing)
    forward_stamp = _next_route_stamp!(forward)
    reverse_stamp = _next_route_stamp!(reverse_workspace)
    forward_queue = Int[]
    reverse_queue = Int[target]
    sizehint!(forward_queue, min(length(graph.points), 65_536))
    sizehint!(reverse_queue, min(length(graph.points), 65_536))
    for (source, connector_cost) in zip(sources, source_costs)
        if forward.seen[source] != forward_stamp
            forward.seen[source] = forward_stamp
            forward.prev[source] = 0
            forward.dist[source] = connector_cost
            push!(forward_queue, source)
        elseif connector_cost < forward.dist[source]
            forward.dist[source] = connector_cost
        end
    end
    reverse_workspace.seen[target] = reverse_stamp
    reverse_workspace.prev[target] = 0
    reverse_workspace.dist[target] = 0.0

    meeting = forward.seen[target] == forward_stamp ? target : 0
    forward_head = 1
    reverse_head = 1
    while meeting == 0 &&
            forward_head <= length(forward_queue) &&
            reverse_head <= length(reverse_queue)
        forward_pending = length(forward_queue) - forward_head + 1
        reverse_pending = length(reverse_queue) - reverse_head + 1
        if forward_pending <= reverse_pending
            u = forward_queue[forward_head]
            forward_head += 1
            for (v, edge_cost) in zip(graph.neighbors[u], graph.costs[u])
                forbidden_edges !== nothing &&
                    _route_undirected_edge_key(u, v) in forbidden_edges &&
                    continue
                if forward.seen[v] != forward_stamp
                    forward.seen[v] = forward_stamp
                    forward.prev[v] = u
                    forward.dist[v] = forward.dist[u] + edge_cost
                    push!(forward_queue, v)
                end
                if reverse_workspace.seen[v] == reverse_stamp
                    meeting = v
                    break
                end
            end
        else
            u = reverse_queue[reverse_head]
            reverse_head += 1
            for (v, edge_cost) in zip(graph.neighbors[u], graph.costs[u])
                forbidden_edges !== nothing &&
                    _route_undirected_edge_key(u, v) in forbidden_edges &&
                    continue
                if reverse_workspace.seen[v] != reverse_stamp
                    reverse_workspace.seen[v] = reverse_stamp
                    reverse_workspace.prev[v] = u
                    reverse_workspace.dist[v] =
                        reverse_workspace.dist[u] + edge_cost
                    push!(reverse_queue, v)
                end
                if forward.seen[v] == forward_stamp
                    meeting = v
                    break
                end
            end
        end
    end
    meeting == 0 && return (path=Int[], cost=Inf)

    source_to_meeting = Int[]
    node = meeting
    while node != 0
        push!(source_to_meeting, node)
        node = forward.prev[node]
    end
    reverse!(source_to_meeting)
    meeting_to_target = Int[]
    node = reverse_workspace.prev[meeting]
    while node != 0
        push!(meeting_to_target, node)
        node = reverse_workspace.prev[node]
    end
    append!(source_to_meeting, meeting_to_target)
    return (
        path=source_to_meeting,
        cost=forward.dist[meeting] + reverse_workspace.dist[meeting],
    )
end

"""
Exact bidirectional fallback for an undirected route graph.

A linear-time bidirectional connectivity pass first rejects disconnected
source/target components without heap work. When connected, its valid path is
an initial upper bound for bidirectional Dijkstra. Forward weighted labels
include the off-graph source connector costs; the reverse search starts at the
tissue target with zero cost. Weighted search stops only when the sum of the
two minimum unsettled labels cannot improve the best complete path. It is used
only after both directed A* searches exceed their deterministic expansion
budgets.
"""
function _shortest_path_bidirectional_candidates!(
        forward::RouteWorkspace,
        graph::DomainGraph,
        sources::AbstractVector{Int},
        source_costs::AbstractVector{Float64},
        target::Int;
        forbidden_edges::Union{Nothing, Set{UInt64}}=nothing)
    length(sources) == length(source_costs) || error(
        "source connector count does not match source cost count")
    isempty(sources) && return Int[]
    node_count = length(graph.points)
    1 <= target <= node_count || error("route target is outside the graph")
    all(source -> 1 <= source <= node_count, sources) || error(
        "candidate source is outside the route graph")
    all(cost -> isfinite(cost) && cost >= 0.0, source_costs) || error(
        "source connector costs must be finite and nonnegative")

    reverse_workspace = RouteWorkspace(node_count)
    connectivity = _route_bidirectional_connectivity_path!(
        forward, reverse_workspace, graph, sources, source_costs, target;
        forbidden_edges=forbidden_edges)
    isempty(connectivity.path) && return Int[]

    forward_stamp = _next_route_stamp!(forward)
    reverse_stamp = _next_route_stamp!(reverse_workspace)
    for (source, connector_cost) in zip(sources, source_costs)
        if forward.seen[source] != forward_stamp ||
                connector_cost < forward.dist[source]
            forward.seen[source] = forward_stamp
            forward.dist[source] = connector_cost
            forward.prev[source] = 0
            _route_heap_push_or_decrease!(
                forward, source, connector_cost, forward_stamp)
        end
    end
    reverse_workspace.seen[target] = reverse_stamp
    reverse_workspace.dist[target] = 0.0
    reverse_workspace.prev[target] = 0
    _route_heap_push_or_decrease!(
        reverse_workspace, target, 0.0, reverse_stamp)

    meeting = 0
    best_cost = connectivity.cost

    while !isempty(forward.heap) && !isempty(reverse_workspace.heap)
        forward_lower = forward.heap[1][1]
        reverse_lower = reverse_workspace.heap[1][1]
        forward_lower + reverse_lower >= best_cost && break
        if forward_lower <= reverse_lower
            distance, u = _route_heap_pop!(forward)
            forward.closed[u] == forward_stamp && continue
            forward.closed[u] = forward_stamp
            if reverse_workspace.seen[u] == reverse_stamp
                complete_cost = distance + reverse_workspace.dist[u]
                if complete_cost < best_cost
                    best_cost = complete_cost
                    meeting = u
                end
            end
            for (v, edge_cost) in zip(graph.neighbors[u], graph.costs[u])
                forbidden_edges !== nothing &&
                    _route_undirected_edge_key(u, v) in forbidden_edges &&
                    continue
                forward.closed[v] == forward_stamp && continue
                alternate = distance + edge_cost
                if forward.seen[v] != forward_stamp ||
                        alternate < forward.dist[v]
                    forward.seen[v] = forward_stamp
                    forward.dist[v] = alternate
                    forward.prev[v] = u
                    _route_heap_push_or_decrease!(
                        forward, v, alternate, forward_stamp)
                end
                if reverse_workspace.seen[v] == reverse_stamp
                    complete_cost = alternate + reverse_workspace.dist[v]
                    if complete_cost < best_cost
                        best_cost = complete_cost
                        meeting = v
                    end
                end
            end
        else
            distance, u = _route_heap_pop!(reverse_workspace)
            reverse_workspace.closed[u] == reverse_stamp && continue
            reverse_workspace.closed[u] = reverse_stamp
            if forward.seen[u] == forward_stamp
                complete_cost = distance + forward.dist[u]
                if complete_cost < best_cost
                    best_cost = complete_cost
                    meeting = u
                end
            end
            for (v, edge_cost) in zip(graph.neighbors[u], graph.costs[u])
                forbidden_edges !== nothing &&
                    _route_undirected_edge_key(u, v) in forbidden_edges &&
                    continue
                reverse_workspace.closed[v] == reverse_stamp && continue
                alternate = distance + edge_cost
                if reverse_workspace.seen[v] != reverse_stamp ||
                        alternate < reverse_workspace.dist[v]
                    reverse_workspace.seen[v] = reverse_stamp
                    reverse_workspace.dist[v] = alternate
                    reverse_workspace.prev[v] = u
                    _route_heap_push_or_decrease!(
                        reverse_workspace, v, alternate, reverse_stamp)
                end
                if forward.seen[v] == forward_stamp
                    complete_cost = alternate + forward.dist[v]
                    if complete_cost < best_cost
                        best_cost = complete_cost
                        meeting = v
                    end
                end
            end
        end
    end

    meeting == 0 && return connectivity.path
    source_to_meeting = Int[]
    node = meeting
    while node != 0
        push!(source_to_meeting, node)
        node = forward.prev[node]
    end
    reverse!(source_to_meeting)
    meeting_to_target = Int[]
    node = reverse_workspace.prev[meeting]
    while node != 0
        push!(meeting_to_target, node)
        node = reverse_workspace.prev[node]
    end
    append!(source_to_meeting, meeting_to_target)
    return source_to_meeting
end

function _subsample_path(points::Vector{SVector{3, Float64}}; max_nodes::Int=12)
    n = length(points)
    n <= max_nodes && return points
    idxs = unique(round.(Int, range(1, n; length=max_nodes)))
    return points[idxs]
end

function _point_in_domain(domain, p::SVector{3, Float64})
    dims = size(domain.mask)
    i = floor(Int, (p[1] - domain.origin_cm[1]) / domain.spacing_cm[1]) + 1
    j = floor(Int, (p[2] - domain.origin_cm[2]) / domain.spacing_cm[2]) + 1
    k = floor(Int, (p[3] - domain.origin_cm[3]) / domain.spacing_cm[3]) + 1
    return 1 <= i <= dims[1] && 1 <= j <= dims[2] && 1 <= k <= dims[3] && domain.mask[i, j, k]
end

function _dedupe_path(points::Vector{SVector{3, Float64}};
                      tol::Float64=DEGENERATE_SEGMENT_LENGTH_CM)
    isempty(points) && return points
    out = SVector{3, Float64}[points[1]]
    for p in Iterators.drop(points, 1)
        norm(p - out[end]) > tol && push!(out, p)
    end
    return out
end

function _smooth_path_in_domain(points::Vector{SVector{3, Float64}}, domain; passes::Int=0)
    passes >= 0 || error("smooth passes must be nonnegative")
    length(points) <= 2 && return points
    passes == 0 && return copy(points)
    current = copy(points)
    for _ in 1:passes
        next_pts = copy(current)
        for i in 2:length(current)-1
            candidate = 0.25 * current[i - 1] + 0.5 * current[i] + 0.25 * current[i + 1]
            if _point_in_domain(domain, candidate)
                next_pts[i] = candidate
            end
        end
        current = next_pts
    end
    return current
end

function _catmull_rom_point(p0::SVector{3,Float64}, p1::SVector{3,Float64},
                            p2::SVector{3,Float64}, p3::SVector{3,Float64}, t::Float64)
    t2 = t * t
    t3 = t2 * t
    return 0.5 * ((2.0 .* p1) .+ (-p0 .+ p2) .* t .+
                   (2.0 .* p0 .- 5.0 .* p1 .+ 4.0 .* p2 .- p3) .* t2 .+
                   (-p0 .+ 3.0 .* p1 .- 3.0 .* p2 .+ p3) .* t3)
end

function _catmull_rom_resample(points::Vector{SVector{3,Float64}}; segments_per_span::Int=1)
    segments_per_span >= 1 || error("segments_per_span must be at least 1")
    n = length(points)
    n <= 2 && return copy(points)
    segments_per_span == 1 && return copy(points)
    result = SVector{3,Float64}[points[1]]
    for i in 1:n-1
        p0 = i > 1   ? points[i-1] : 2.0 .* points[i]   .- points[i+1]
        p1 = points[i]
        p2 = points[i+1]
        p3 = i < n-1  ? points[i+2] : 2.0 .* points[i+1] .- points[i]
        for j in 1:segments_per_span
            t = j / segments_per_span
            push!(result, _catmull_rom_point(p0, p1, p2, p3, t))
        end
    end
    return result
end

function _prepare_branch_path(points::Vector{SVector{3, Float64}}, domain;
                              max_nodes::Int=12, smooth_passes::Int=0, spline_density::Int=1)
    max_nodes >= 2 || error("max_nodes must be at least 2")
    smooth_passes >= 0 || error("smooth_passes must be nonnegative")
    spline_density >= 1 || error("spline_density must be at least 1")
    pts = _dedupe_path(points)
    length(pts) <= 1 && return pts
    _path_edges_stay_in_domain(domain, pts) || return SVector{3, Float64}[]
    length(pts) <= 2 && return pts
    waypoints = _subsample_path(pts; max_nodes=max_nodes)
    waypoints = _dedupe_path(waypoints)
    _path_edges_stay_in_domain(domain, waypoints) || (waypoints = pts)
    length(waypoints) <= 2 && return waypoints
    dense = _catmull_rom_resample(waypoints; segments_per_span=spline_density)
    dense = _dedupe_path(dense)
    _path_edges_stay_in_domain(domain, dense) || (dense = waypoints)
    dense = _smooth_path_in_domain(dense, domain; passes=smooth_passes)
    dense = _dedupe_path(dense)
    _path_edges_stay_in_domain(domain, dense) || (dense = waypoints)
    candidate = _dedupe_path(_subsample_path(dense; max_nodes=max_nodes))
    return _path_edges_stay_in_domain(domain, candidate) ? candidate : dense
end

function _jitter_points_in_domain(points::Matrix{Float64}, domain; max_jitter_cm::Float64=0.0,
                                  max_tries::Int=6,
                                  rng::Random.AbstractRNG=Random.MersenneTwister(0))
    max_jitter_cm >= 0.0 || error("max_jitter_cm must be nonnegative")
    max_tries > 0 || error("max_tries must be positive")
    max_jitter_cm == 0.0 && return points
    out = copy(points)
    for i in axes(points, 1)
        base = SVector(points[i, 1], points[i, 2], points[i, 3])
        accepted = false
        for _ in 1:max_tries
            jitter = SVector(
                (rand(rng) - 0.5) * 2 * max_jitter_cm,
                (rand(rng) - 0.5) * 2 * max_jitter_cm,
                (rand(rng) - 0.5) * 2 * max_jitter_cm,
            )
            candidate = base + jitter
            if _point_in_domain(domain, candidate)
                out[i, 1] = candidate[1]
                out[i, 2] = candidate[2]
                out[i, 3] = candidate[3]
                accepted = true
                break
            end
        end
        accepted || continue
    end
    return out
end
