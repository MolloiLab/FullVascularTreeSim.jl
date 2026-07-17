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
end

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
end

function RouteWorkspace(n::Int)
    n <= typemax(Int32) || error("RouteWorkspace supports at most $(typemax(Int32)) graph nodes")
    return RouteWorkspace(fill(Inf, n), zeros(Int, n), zeros(Int32, n),
        zeros(Int32, n), Int32(0), Tuple{Float64, Int}[], zeros(Int32, n),
        zeros(Int32, n))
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
    _point_in_domain(domain, a) || return false
    _point_in_domain(domain, b) || return false
    dist = norm(b - a)
    step = max(minimum(domain.spacing_cm) / 2, 1e-6)
    n = max(1, ceil(Int, dist / step))
    for i in 1:(n - 1)
        t = i / n
        p = (1.0 - t) .* a .+ t .* b
        _point_in_domain(domain, p) || return false
    end
    return true
end

function _path_edges_stay_in_domain(domain, points::Vector{SVector{3, Float64}})
    length(points) <= 1 && return true
    for i in 2:length(points)
        _edge_stays_in_domain(domain, points[i - 1], points[i]) || return false
    end
    return true
end

function _max_legal_segment_prefix_cm(domain,
                                      origin::SVector{3, Float64},
                                      direction::SVector{3, Float64},
                                      requested_length_cm::Float64)
    requested_length_cm > 0.0 || return 0.0
    _point_in_domain(domain, origin) || return 0.0
    direction_norm = norm(direction)
    direction_norm > 0.0 || return 0.0
    unit_direction = direction / direction_norm
    requested_end = origin + requested_length_cm * unit_direction
    _edge_stays_in_domain(domain, origin, requested_end) && return requested_length_cm

    # Locate the first mask exit along the ray at quarter-voxel resolution,
    # then bisect that boundary. A prefix is used rather than endpoint
    # projection so a segment can never leave and re-enter the route domain.
    step_cm = max(minimum(domain.spacing_cm) / 4.0, DEGENERATE_SEGMENT_LENGTH_CM)
    samples = max(2, ceil(Int, requested_length_cm / step_cm))
    last_valid_fraction = 0.0
    first_invalid_fraction = 1.0
    found_exit = false
    for sample in 1:samples
        fraction = sample / samples
        point = origin + (fraction * requested_length_cm) * unit_direction
        if !_point_in_domain(domain, point)
            first_invalid_fraction = fraction
            found_exit = true
            break
        end
        last_valid_fraction = fraction
    end
    found_exit || return 0.0
    for _ in 1:32
        midpoint = 0.5 * (last_valid_fraction + first_invalid_fraction)
        point = origin + (midpoint * requested_length_cm) * unit_direction
        if _point_in_domain(domain, point)
            last_valid_fraction = midpoint
        else
            first_invalid_fraction = midpoint
        end
    end
    candidate = requested_length_cm * last_valid_fraction * (1.0 - 1.0e-9)
    for _ in 1:12
        candidate <= DEGENERATE_SEGMENT_LENGTH_CM && return 0.0
        endpoint = origin + candidate * unit_direction
        _edge_stays_in_domain(domain, origin, endpoint) && return candidate
        candidate *= 0.9
    end
    return 0.0
end

function _subdivision_axis_candidates(domain,
                                      origin::SVector{3, Float64},
                                      parent_direction::SVector{3, Float64},
                                      segment_length_cm::Float64)
    parent_axis = LinearAlgebra.normalize(parent_direction)
    axes = SVector{3, Float64}[parent_axis]
    spacing = domain.spacing_cm
    dims = size(domain.mask)
    i0 = floor(Int, (origin[1] - domain.origin_cm[1]) / spacing[1]) + 1
    j0 = floor(Int, (origin[2] - domain.origin_cm[2]) / spacing[2]) + 1
    k0 = floor(Int, (origin[3] - domain.origin_cm[3]) / spacing[3]) + 1
    radius = max(1, ceil(Int, segment_length_cm / minimum(spacing)) + 1)
    centroid_sum = SVector(0.0, 0.0, 0.0)
    voxel_count = 0
    for k in max(1, k0 - radius):min(dims[3], k0 + radius),
        j in max(1, j0 - radius):min(dims[2], j0 + radius),
        i in max(1, i0 - radius):min(dims[1], i0 + radius)
        domain.mask[i, j, k] || continue
        centroid_sum += domain.origin_cm +
            SVector((i - 0.5) * spacing[1],
                    (j - 0.5) * spacing[2],
                    (k - 0.5) * spacing[3])
        voxel_count += 1
    end
    voxel_count == 0 && return axes
    inward = centroid_sum / voxel_count - origin
    norm(inward) > DEGENERATE_SEGMENT_LENGTH_CM || return axes
    inward_axis = LinearAlgebra.normalize(inward)
    blended = parent_axis + inward_axis
    if norm(blended) > DEGENERATE_SEGMENT_LENGTH_CM
        blended_axis = LinearAlgebra.normalize(blended)
        dot(blended_axis, parent_axis) < 1.0 - 1.0e-12 && push!(axes, blended_axis)
    end
    all(axis -> dot(axis, inward_axis) < 1.0 - 1.0e-12, axes) &&
        push!(axes, inward_axis)
    return axes
end

"""
    growth_domain_audit(tree, domain; max_xcat_entry_gap_cm=0.0)

Verify every predicted segment against the complete voxel route. A single
bounded segment may enter the route from a fixed XCAT attachment point; all
other predicted edges must remain in-domain along their full length.
"""
function growth_domain_audit(tree::GrowthTree, domain;
                             max_xcat_entry_gap_cm::Float64=0.0)
    max_xcat_entry_gap_cm >= 0.0 || error("max_xcat_entry_gap_cm must be nonnegative")
    domain === nothing && return (
        valid=true,
        predicted_segments=count(!, tree.is_xcat),
        allowed_xcat_entries=0,
        invalid_segments=Int[],
        invalid_count=0,
        max_invalid_length_cm=0.0,
    )
    predicted_segments = 0
    allowed_xcat_entries = 0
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

function build_domain_graph(points_cm::Matrix{Float64}, domain; k::Int=10,
                            shell_balance_weight::Float64=0.0)
    k > 0 || error("graph neighbor count k must be positive")
    shell_balance_weight >= 0.0 || error("shell_balance_weight must be nonnegative")
    pts = [SVector(points_cm[i, 1], points_cm[i, 2], points_cm[i, 3]) for i in axes(points_cm, 1)]
    if k == 26
        point_id = _complete_voxel_index_map(pts, domain)
        point_id === nothing || return _build_complete_voxel_first_shell_graph(
            pts, domain, point_id; shell_balance_weight=shell_balance_weight)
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
    return DomainGraph(pts, neighbors, costs)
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
    return GraphSpatialGrid(graph.points, grid)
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
        edge_is_forbidden=nothing)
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
    isempty(workspace.heap) && return Int[]

    best_goal = 0
    best_total_cost = Inf
    while !isempty(workspace.heap)
        priority, u = _route_heap_pop!(workspace)
        priority >= best_total_cost && break
        workspace.closed[u] == stamp && continue
        workspace.closed[u] = stamp

        for goal_position in eachindex(goals)
            goals[goal_position] == u || continue
            total_cost = workspace.dist[u] + goal_costs[goal_position]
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

    best_goal == 0 && return Int[]
    path = Int[]
    node = best_goal
    while node != 0
        push!(path, node)
        node = workspace.prev[node]
    end
    reverse!(path)
    return path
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
