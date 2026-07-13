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
