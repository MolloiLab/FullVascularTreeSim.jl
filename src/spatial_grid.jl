"""
    PointCloudGrid — spatial acceleration structure for nearest-neighbor queries.
"""

struct PointCloudGrid
    cell_size::Float64
    origin::NTuple{3, Float64}
    dims::NTuple{3, Int}
    cells::Dict{Int, Vector{Int}}
end

function _point_grid_index(grid::PointCloudGrid, x::Float64, y::Float64, z::Float64)
    ix, iy, iz = _point_grid_coords(grid, x, y, z)
    return ix + (iy - 1) * grid.dims[1] + (iz - 1) * grid.dims[1] * grid.dims[2]
end

function _point_grid_coords(grid::PointCloudGrid, x::Float64, y::Float64, z::Float64)
    ix = clamp(floor(Int, (x - grid.origin[1]) / grid.cell_size) + 1, 1, grid.dims[1])
    iy = clamp(floor(Int, (y - grid.origin[2]) / grid.cell_size) + 1, 1, grid.dims[2])
    iz = clamp(floor(Int, (z - grid.origin[3]) / grid.cell_size) + 1, 1, grid.dims[3])
    return ix, iy, iz
end

function _point_grid_max_ring(grid::PointCloudGrid, cx::Int, cy::Int, cz::Int)
    return max(cx - 1, grid.dims[1] - cx,
               cy - 1, grid.dims[2] - cy,
               cz - 1, grid.dims[3] - cz)
end

"""Squared lower bound from a query point to every cell outside a visited ring cube."""
function _point_grid_unvisited_distance2(grid::PointCloudGrid,
                                         cx::Int, cy::Int, cz::Int, ring::Int,
                                         x::Float64, y::Float64, z::Float64)
    lo_x = max(1, cx - ring); hi_x = min(grid.dims[1], cx + ring)
    lo_y = max(1, cy - ring); hi_y = min(grid.dims[2], cy + ring)
    lo_z = max(1, cz - ring); hi_z = min(grid.dims[3], cz + ring)
    cs = grid.cell_size
    lower2 = Inf
    if lo_x > 1
        boundary = grid.origin[1] + (lo_x - 1) * cs
        lower2 = min(lower2, max(x - boundary, 0.0)^2)
    end
    if hi_x < grid.dims[1]
        boundary = grid.origin[1] + hi_x * cs
        lower2 = min(lower2, max(boundary - x, 0.0)^2)
    end
    if lo_y > 1
        boundary = grid.origin[2] + (lo_y - 1) * cs
        lower2 = min(lower2, max(y - boundary, 0.0)^2)
    end
    if hi_y < grid.dims[2]
        boundary = grid.origin[2] + hi_y * cs
        lower2 = min(lower2, max(boundary - y, 0.0)^2)
    end
    if lo_z > 1
        boundary = grid.origin[3] + (lo_z - 1) * cs
        lower2 = min(lower2, max(z - boundary, 0.0)^2)
    end
    if hi_z < grid.dims[3]
        boundary = grid.origin[3] + hi_z * cs
        lower2 = min(lower2, max(boundary - z, 0.0)^2)
    end
    return lower2
end

@inline function _point_grid_distance2(points::Matrix{Float64}, idx::Int,
                                       x::Float64, y::Float64, z::Float64)
    dx = x - points[idx, 1]
    dy = y - points[idx, 2]
    dz = z - points[idx, 3]
    return dx * dx + dy * dy + dz * dz
end

@inline function _point_grid_distance2(points::Vector{SVector{3,Float64}}, idx::Int,
                                       x::Float64, y::Float64, z::Float64)
    point = points[idx]
    dx = x - point[1]
    dy = y - point[2]
    dz = z - point[3]
    return dx * dx + dy * dy + dz * dz
end

function _exact_nearest_point_index(points, grid::PointCloudGrid, point)
    isempty(points) && return 0, Inf
    x, y, z = Float64(point[1]), Float64(point[2]), Float64(point[3])
    cx, cy, cz = _point_grid_coords(grid, x, y, z)
    max_ring = _point_grid_max_ring(grid, cx, cy, cz)
    best_idx = 0
    best_d2 = Inf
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
                    for idx in cell
                        d2 = _point_grid_distance2(points, idx, x, y, z)
                        if d2 < best_d2 || (d2 == best_d2 && (best_idx == 0 || idx < best_idx))
                            best_idx = idx
                            best_d2 = d2
                        end
                    end
                end
            end
        end
        unseen_lower2 = _point_grid_unvisited_distance2(
            grid, cx, cy, cz, ring, x, y, z)
        best_d2 < unseen_lower2 && break
    end
    return best_idx, sqrt(best_d2)
end

@inline function _point_grid_candidate_precedes(d2_a::Float64, idx_a::Int,
                                                 d2_b::Float64, idx_b::Int)
    return d2_a < d2_b || (d2_a == d2_b && idx_a < idx_b)
end

@inline function _point_grid_candidate_follows(d2_a::Float64, idx_a::Int,
                                                d2_b::Float64, idx_b::Int)
    return d2_a > d2_b || (d2_a == d2_b && idx_a > idx_b)
end

function _point_grid_sift_worst_up!(indices::Vector{Int}, distances2::Vector{Float64},
                                    position::Int)
    while position > 1
        parent = position >>> 1
        _point_grid_candidate_follows(
            distances2[position], indices[position],
            distances2[parent], indices[parent]) || break
        distances2[position], distances2[parent] =
            distances2[parent], distances2[position]
        indices[position], indices[parent] = indices[parent], indices[position]
        position = parent
    end
    return nothing
end

function _point_grid_sift_worst_down!(indices::Vector{Int}, distances2::Vector{Float64},
                                      heap_size::Int)
    position = 1
    while true
        left = position << 1
        left > heap_size && break
        right = left + 1
        worse_child = if right <= heap_size && _point_grid_candidate_follows(
                distances2[right], indices[right],
                distances2[left], indices[left])
            right
        else
            left
        end
        _point_grid_candidate_follows(
            distances2[worse_child], indices[worse_child],
            distances2[position], indices[position]) || break
        distances2[position], distances2[worse_child] =
            distances2[worse_child], distances2[position]
        indices[position], indices[worse_child] =
            indices[worse_child], indices[position]
        position = worse_child
    end
    return nothing
end

"""
Return the exact `k` nearest point indices, ordered by squared Euclidean
distance and then point index. The expanding-cell search stops only when the
current kth distance is strictly below the lower bound for every unvisited
cell, so ties outside the visited cells cannot change the deterministic order.
"""
function _exact_k_nearest_point_indices(points, grid::PointCloudGrid, point,
                                        k::Int)
    k >= 1 || error("k-nearest query requires k >= 1")
    n_points = points isa AbstractMatrix ? size(points, 1) : length(points)
    n_points > 0 || return Int[]
    result_count = min(k, n_points)
    # A worst-first heap keeps insertion O(log k). The previous sorted-array
    # insertion was exact but O(k) per candidate and dominated quota matching
    # when the preference neighborhood had to expand.
    best_indices = Vector{Int}(undef, result_count)
    best_distances2 = Vector{Float64}(undef, result_count)
    n_best = 0

    x, y, z = Float64(point[1]), Float64(point[2]), Float64(point[3])
    cx, cy, cz = _point_grid_coords(grid, x, y, z)
    max_ring = _point_grid_max_ring(grid, cx, cy, cz)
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
                    for idx in cell
                        d2 = _point_grid_distance2(points, idx, x, y, z)
                        if n_best < result_count
                            n_best += 1
                            best_indices[n_best] = idx
                            best_distances2[n_best] = d2
                            _point_grid_sift_worst_up!(
                                best_indices, best_distances2, n_best)
                        elseif _point_grid_candidate_precedes(
                                d2, idx,
                                best_distances2[1], best_indices[1])
                            best_indices[1] = idx
                            best_distances2[1] = d2
                            _point_grid_sift_worst_down!(
                                best_indices, best_distances2, result_count)
                        else
                            continue
                        end
                    end
                end
            end
        end
        unseen_lower2 = _point_grid_unvisited_distance2(
            grid, cx, cy, cz, ring, x, y, z)
        n_best == result_count && best_distances2[1] < unseen_lower2 && break
    end
    n_best == result_count || error(
        "Point-grid k-nearest query visited every cell but found only $(n_best) " *
        "of $(result_count) requested points")
    order = sortperm(eachindex(best_indices);
        by=position -> (best_distances2[position], best_indices[position]))
    return best_indices[order]
end

function _point_grid_dims(lo::NTuple{3, Float64}, hi::NTuple{3, Float64}, cell_size::Float64)
    return (
        max(1, ceil(Int, (hi[1] - lo[1]) / cell_size)),
        max(1, ceil(Int, (hi[2] - lo[2]) / cell_size)),
        max(1, ceil(Int, (hi[3] - lo[3]) / cell_size)),
    )
end

function _default_point_grid_size(points::Matrix{Float64}, lo::NTuple{3, Float64}, hi::NTuple{3, Float64};
                                  max_extent_divisor::Real=64.0)
    dx = hi[1] - lo[1]
    dy = hi[2] - lo[2]
    dz = hi[3] - lo[3]
    extent = max(dx, dy, dz)
    bbox_vol = max(dx * dy * dz, 1e-12)
    nominal_spacing = cbrt(bbox_vol / max(size(points, 1), 1))
    cell_size = max(nominal_spacing * 2.5, 1e-4)
    if isfinite(Float64(max_extent_divisor)) && max_extent_divisor > 0
        cell_size = max(cell_size, extent / Float64(max_extent_divisor))
    end
    return cell_size
end

function _build_point_grid(points::Matrix{Float64}, lo::NTuple{3, Float64}, hi::NTuple{3, Float64};
                           max_extent_divisor::Real=64.0)
    cell_size = _default_point_grid_size(points, lo, hi; max_extent_divisor=max_extent_divisor)
    dims = _point_grid_dims(lo, hi, cell_size)
    cells = Dict{Int, Vector{Int}}()
    grid = PointCloudGrid(cell_size, lo, dims, cells)
    for i in axes(points, 1)
        idx = _point_grid_index(grid, points[i, 1], points[i, 2], points[i, 3])
        push!(get!(cells, idx, Int[]), i)
    end
    return grid
end

function _point_grid_radius_candidates(points, grid::PointCloudGrid, point,
                                       radius::Real)
    radius_cm = Float64(radius)
    radius_cm >= 0.0 || error("Point-grid query radius must be nonnegative")
    x, y, z = Float64(point[1]), Float64(point[2]), Float64(point[3])
    lower = ntuple(axis -> clamp(
        floor(Int, ((x, y, z)[axis] - radius_cm - grid.origin[axis]) /
            grid.cell_size) + 1, 1, grid.dims[axis]), 3)
    upper = ntuple(axis -> clamp(
        floor(Int, ((x, y, z)[axis] + radius_cm - grid.origin[axis]) /
            grid.cell_size) + 1, 1, grid.dims[axis]), 3)
    radius2 = radius_cm^2
    tolerance = 64.0 * eps(Float64) * max(radius2, 1.0)
    candidates = Int[]
    for iz in lower[3]:upper[3], iy in lower[2]:upper[2], ix in lower[1]:upper[1]
        linear = ix + (iy - 1) * grid.dims[1] +
            (iz - 1) * grid.dims[1] * grid.dims[2]
        cell = get(grid.cells, linear, nothing)
        cell === nothing && continue
        for idx in cell
            _point_grid_distance2(points, idx, x, y, z) <= radius2 + tolerance &&
                push!(candidates, idx)
        end
    end
    return candidates
end

function _surface_candidates(grid::PointCloudGrid, point; max_rings::Int=2,
                             min_candidates::Int=32, min_rings::Int=0)
    x, y, z = point
    cx = clamp(floor(Int, (x - grid.origin[1]) / grid.cell_size) + 1, 1, grid.dims[1])
    cy = clamp(floor(Int, (y - grid.origin[2]) / grid.cell_size) + 1, 1, grid.dims[2])
    cz = clamp(floor(Int, (z - grid.origin[3]) / grid.cell_size) + 1, 1, grid.dims[3])
    candidates = Int[]
    min_rings = clamp(min_rings, 0, max_rings)
    for ring in 0:max_rings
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
                    idx = ix + (iy - 1) * grid.dims[1] + (iz - 1) * grid.dims[1] * grid.dims[2]
                    haskey(grid.cells, idx) || continue
                    append!(candidates, grid.cells[idx])
                end
            end
        end
        ring >= min_rings && length(candidates) >= min_candidates && break
    end
    return candidates
end

function _nearest_surface_info(points::Matrix{Float64}, normals::Matrix{Float64}, grid::PointCloudGrid, point)
    px, py, pz = point
    best_idx, euclid_dist = _exact_nearest_point_index(points, grid, point)
    best_idx == 0 && error("cannot query nearest surface point from an empty point set")
    dx = px - points[best_idx, 1]
    dy = py - points[best_idx, 2]
    dz = pz - points[best_idx, 3]
    nx = normals[best_idx, 1]
    ny = normals[best_idx, 2]
    nz = normals[best_idx, 3]
    signed_dist = dx * nx + dy * ny + dz * nz
    return best_idx, signed_dist, euclid_dist
end
