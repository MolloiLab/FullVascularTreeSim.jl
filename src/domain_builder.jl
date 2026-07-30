"""
    VoxelShellDomain + flood-fill domain construction.

Config-driven: uses config.outer_surface and config.cavity_surfaces instead
of hardcoded constants.
"""

struct VoxelShellDomain
    mask::BitArray{3}
    origin_cm::SVector{3, Float64}
    spacing_cm::SVector{3, Float64}
    center_cm::SVector{3, Float64}
    outer_surface_points::Matrix{Float64}
    outer_surface_normals::Matrix{Float64}
    cavity_surface_points::Vector{Matrix{Float64}}
    cavity_surface_normals::Vector{Matrix{Float64}}
    outer_query_grid::PointCloudGrid
    cavity_query_grids::Vector{PointCloudGrid}
end

# ── Helpers ──

function _normalize_rows!(mat::Matrix{Float64})
    for i in axes(mat, 1)
        nx, ny, nz = mat[i, 1], mat[i, 2], mat[i, 3]
        nrm = sqrt(nx * nx + ny * ny + nz * nz)
        mat[i, 1] = nx / nrm
        mat[i, 2] = ny / nrm
        mat[i, 3] = nz / nrm
    end
    return mat
end

function voxel_center_cm(domain::VoxelShellDomain, i::Int, j::Int, k::Int)
    return domain.origin_cm + SVector((i - 0.5) * domain.spacing_cm[1], (j - 0.5) * domain.spacing_cm[2], (k - 0.5) * domain.spacing_cm[3])
end

"""
    point_in_domain(domain, pt) → Bool

Return true if `pt` (SVector or NTuple in cm) lies inside `domain.mask`.
Used by construction and its complete segment-containment audit.
"""
function point_in_domain(domain::VoxelShellDomain, pt)
    i = floor(Int, (pt[1] - domain.origin_cm[1]) / domain.spacing_cm[1]) + 1
    j = floor(Int, (pt[2] - domain.origin_cm[2]) / domain.spacing_cm[2]) + 1
    k = floor(Int, (pt[3] - domain.origin_cm[3]) / domain.spacing_cm[3]) + 1
    dims = size(domain.mask)
    (1 <= i <= dims[1] && 1 <= j <= dims[2] && 1 <= k <= dims[3]) || return false
    return domain.mask[i, j, k]
end

"""
Return true only when the closed centerline segment traverses legal mask
voxels. This is a three-dimensional voxel DDA: every positive-length voxel
interval intersected by the segment is visited, independent of segment length
or sampling phase. Simultaneous face crossings are advanced together so a
voxel touched only at an edge or corner is not treated as traversed tissue.
"""
@inline function _voxel_interior_cell_index(
        value::Float64, direction::Float64, at_start::Bool)
    direction == 0.0 && return floor(Int, value) + 1
    nearest_boundary = round(Int, value)
    boundary_tolerance = 512.0 * eps(Float64) * max(abs(value), 1.0)
    if abs(value - nearest_boundary) <= boundary_tolerance
        interior_direction = at_start ? direction : -direction
        return nearest_boundary + (interior_direction > 0.0 ? 1 : 0)
    end
    return floor(Int, value) + 1
end

function _segment_stays_in_voxel_domain(
        domain,
        a::SVector{3, Float64},
        b::SVector{3, Float64})
    origin = domain.origin_cm
    spacing = domain.spacing_cm
    dims = size(domain.mask)
    start = (a - origin) ./ spacing
    stop = (b - origin) ./ spacing
    delta = stop - start
    coordinate_scale_vox = max(
        maximum(abs, start), maximum(abs, stop), 1.0)
    # Decide simultaneous grid-plane crossings by a fixed spatial roundoff
    # bound in voxel coordinates, not by a fixed tolerance in segment
    # parameter.  A parameter-space constant changes its physical meaning when
    # an identical chord is subdivided.  The normalized coordinates inherit
    # subtraction/division error from world coordinates and voxel spacing; 512
    # ulps is conservative yet remains many orders of magnitude below the
    # smallest modeled lumen.  Dividing by the largest normalized direction
    # converts that one spatial bound to the current segment parameter.
    crossing_spatial_tolerance_vox = 512eps(coordinate_scale_vox)
    maximum_delta_vox = maximum(abs, delta)
    crossing_parameter_tolerance = crossing_spatial_tolerance_vox /
        max(maximum_delta_vox, crossing_spatial_tolerance_vox)

    # A split point can lie on a voxel face, edge, or corner, with its computed
    # coordinate a few ulps to either side of the exact integer. Half-open
    # endpoint ownership must not change whether the original segment or either
    # subsegment is legal. Select endpoint cells from the one-sided segment
    # interior; all positive-length voxel intervals are still traversed below.
    if all(iszero, delta)
        return _point_in_domain(domain, a)
    end
    cell_x = _voxel_interior_cell_index(start[1], delta[1], true)
    cell_y = _voxel_interior_cell_index(start[2], delta[2], true)
    cell_z = _voxel_interior_cell_index(start[3], delta[3], true)
    final_x = _voxel_interior_cell_index(stop[1], delta[1], false)
    final_y = _voxel_interior_cell_index(stop[2], delta[2], false)
    final_z = _voxel_interior_cell_index(stop[3], delta[3], false)
    (1 <= cell_x <= dims[1] &&
     1 <= cell_y <= dims[2] &&
     1 <= cell_z <= dims[3]) || return false
    domain.mask[cell_x, cell_y, cell_z] || return false
    cell_x == final_x && cell_y == final_y && cell_z == final_z &&
        return true

    step_x = delta[1] > 0.0 ? 1 : delta[1] < 0.0 ? -1 : 0
    step_y = delta[2] > 0.0 ? 1 : delta[2] < 0.0 ? -1 : 0
    step_z = delta[3] > 0.0 ? 1 : delta[3] < 0.0 ? -1 : 0
    t_delta_x = step_x == 0 ? Inf : 1.0 / abs(delta[1])
    t_delta_y = step_y == 0 ? Inf : 1.0 / abs(delta[2])
    t_delta_z = step_z == 0 ? Inf : 1.0 / abs(delta[3])
    t_max_x = if step_x > 0
        (cell_x - start[1]) / delta[1]
    elseif step_x < 0
        (cell_x - 1 - start[1]) / delta[1]
    else
        Inf
    end
    t_max_y = if step_y > 0
        (cell_y - start[2]) / delta[2]
    elseif step_y < 0
        (cell_y - 1 - start[2]) / delta[2]
    else
        Inf
    end
    t_max_z = if step_z > 0
        (cell_z - start[3]) / delta[3]
    elseif step_z < 0
        (cell_z - 1 - start[3]) / delta[3]
    else
        Inf
    end
    t_max_x = max(t_max_x, 0.0)
    t_max_y = max(t_max_y, 0.0)
    t_max_z = max(t_max_z, 0.0)

    maximum_steps = abs(final_x - cell_x) + abs(final_y - cell_y) +
        abs(final_z - cell_z) + 3
    steps = 0
    while cell_x != final_x || cell_y != final_y || cell_z != final_z
        steps += 1
        steps <= maximum_steps || error(
            "voxel traversal exceeded its exact step bound")
        crossing = min(t_max_x, t_max_y, t_max_z)
        isfinite(crossing) || return false
        # Separate subsegments can accumulate a few ulps of cancellation when
        # an on-line branchpoint is inserted. Keep mathematically simultaneous
        # face crossings simultaneous so legal corner/edge contact is invariant
        # under splitting. This remains far below any physical or voxel scale.
        tolerance = crossing_parameter_tolerance
        crossing <= 1.0 + tolerance || return false
        if abs(t_max_x - crossing) <= tolerance
            cell_x += step_x
            t_max_x += t_delta_x
        end
        if abs(t_max_y - crossing) <= tolerance
            cell_y += step_y
            t_max_y += t_delta_y
        end
        if abs(t_max_z - crossing) <= tolerance
            cell_z += step_z
            t_max_z += t_delta_z
        end
        (1 <= cell_x <= dims[1] &&
         1 <= cell_y <= dims[2] &&
         1 <= cell_z <= dims[3]) || return false
        domain.mask[cell_x, cell_y, cell_z] || return false
    end
    return true
end

# Compatibility name retained for the exact voxel-DDA predicate introduced by
# the coronary connectivity work.  Both construction paths now share one
# implementation.
_segment_centerline_stays_in_domain(domain, a, b) =
    _segment_stays_in_voxel_domain(domain, a, b)

function shell_distance_components(domain::VoxelShellDomain, point)
    _, outer_sd, _ = _nearest_surface_info(domain.outer_surface_points, domain.outer_surface_normals, domain.outer_query_grid, point)
    nearest_cavity_sd = Inf
    for i in eachindex(domain.cavity_surface_points)
        _, cavity_sd, _ = _nearest_surface_info(domain.cavity_surface_points[i], domain.cavity_surface_normals[i], domain.cavity_query_grids[i], point)
        nearest_cavity_sd = min(nearest_cavity_sd, cavity_sd)
    end
    return outer_sd, nearest_cavity_sd
end

shell_midwall_cost(domain, point, shell_balance_weight::Real) =
    shell_midwall_cost(domain, point)

function shell_midwall_cost(domain::VoxelShellDomain, point)
    return shell_midwall_cost(domain, point, 0.0)
end

function shell_midwall_cost(domain::VoxelShellDomain, point, shell_balance_weight::Real)
    shell_balance_weight >= 0.0 || error("shell_balance_weight must be nonnegative")
    isempty(domain.cavity_surface_points) && return point_in_domain(domain, point) ? 1.0 : 1e6
    outer_sd, cavity_sd = shell_distance_components(domain, point)
    if outer_sd > 0 || cavity_sd < 0
        return 1e6
    end
    shell_balance_weight == 0.0 && return 1.0
    d_outer = -outer_sd
    d_cavity = cavity_sd
    thickness = d_outer + d_cavity + 1e-9
    balance = abs(d_outer - d_cavity) / thickness
    return 1.0 + shell_balance_weight * balance
end

# ── Point extraction ──

function voxel_mask_points(domain::VoxelShellDomain)
    pts = Matrix{Float64}(undef, count(domain.mask), 3)
    idx = 0
    for k in axes(domain.mask, 3), j in axes(domain.mask, 2), i in axes(domain.mask, 1)
        domain.mask[i, j, k] || continue
        idx += 1
        p = voxel_center_cm(domain, i, j, k)
        pts[idx, 1] = p[1]
        pts[idx, 2] = p[2]
        pts[idx, 3] = p[3]
    end
    return pts
end

domain_volume_cm3(domain::VoxelShellDomain) =
    count(domain.mask) * prod(domain.spacing_cm)

function equivalent_sphere_supply_radius_cm(volume_cm3::Real, terminal_count::Integer)
    volume = Float64(volume_cm3)
    volume >= 0.0 || error("volume_cm3 must be nonnegative")
    terminal_count > 0 || error("terminal_count must be positive")
    volume == 0.0 && return 0.0
    return (3.0 * volume / (4.0 * π * terminal_count))^(1.0 / 3.0)
end

"""
    centered_cube_p95_radius_cm(volume_cm3, terminal_count)

Return the 95th-percentile Euclidean distance from a uniformly distributed
point in an equal-volume cube to the cube center. This is a geometric
tessellation benchmark, not a biological supply radius.

For a unit cube and radius `q` between `1/2` and `1/sqrt(2)`, the sphere exits
the six faces but the excluded spherical caps do not overlap. The enclosed
volume is therefore

    4pi*q^3/3 - 6pi*h^2*(q - h/3),  h = q - 1/2.

The implementation solves for enclosed volume `0.95` by deterministic
bisection and scales the result by the equal-volume cube side length.
"""
function centered_cube_p95_radius_cm(volume_cm3::Real, terminal_count::Integer)
    volume = Float64(volume_cm3)
    volume >= 0.0 || error("volume_cm3 must be nonnegative")
    terminal_count > 0 || error("terminal_count must be positive")
    volume == 0.0 && return 0.0
    lo = 0.5
    hi = inv(sqrt(2.0))
    for _ in 1:80
        q = (lo + hi) / 2.0
        h = q - 0.5
        enclosed = 4.0 * π * q^3 / 3.0 -
            6.0 * π * h^2 * (q - h / 3.0)
        if enclosed < 0.95
            lo = q
        else
            hi = q
        end
    end
    unit_cube_p95 = (lo + hi) / 2.0
    cube_side_cm = cbrt(volume / terminal_count)
    return unit_cube_p95 * cube_side_cm
end

function coverage_target_points(domain::VoxelShellDomain; stride::Int=1)
    stride > 0 || error("coverage stride must be positive")
    collected = Float64[]
    for k in 1:stride:size(domain.mask, 3), j in 1:stride:size(domain.mask, 2), i in 1:stride:size(domain.mask, 1)
        domain.mask[i, j, k] || continue
        p = voxel_center_cm(domain, i, j, k)
        push!(collected, p[1], p[2], p[3])
    end
    n = length(collected) ÷ 3
    return n == 0 ? Matrix{Float64}(undef, 0, 3) : copy(reshape(collected, 3, n)')
end

function _domain_sampling_method(method)
    text = lowercase(strip(String(method)))
    text in ("deterministic", "systematic", "quadrature") && return :deterministic
    text in ("bcc", "body_centered_cubic", "truncated_octahedral") && return :bcc
    text in ("random", "monte_carlo", "legacy_random") && return :random
    error("Unknown domain sampling method `$method`; expected deterministic, bcc, or random")
end

function _mask_foreground_indices(mask::BitArray{3})
    length(mask) <= typemax(UInt32) || error(
        "foreground mask exceeds UInt32 linear indexing")
    foreground = Vector{UInt32}(undef, count(mask))
    output = 0
    # BitArray already stores 64 voxel predicates per machine word. Walking
    # set bits avoids expanding and testing the mostly empty 172-million-voxel
    # heart bounding box one Bool at a time. The resulting order is identical
    # to Julia linear order and costs O(mask_words + foreground_voxels).
    for (chunk_index, stored_chunk) in pairs(mask.chunks)
        chunk = stored_chunk
        chunk_base = (chunk_index - 1) * 64
        while chunk != 0
            bit = trailing_zeros(chunk)
            linear = chunk_base + bit + 1
            linear <= length(mask) || break
            output += 1
            foreground[output] = UInt32(linear)
            chunk &= chunk - one(chunk)
        end
    end
    output == length(foreground) || error(
        "BitArray foreground count changed during compact extraction")
    return foreground
end

function _radical_inverse(index::Int, base::Int)
    inv_base = 1.0 / base
    factor = inv_base
    x = index
    result = 0.0
    while x > 0
        digit = x % base
        result += digit * factor
        x = div(x, base)
        factor *= inv_base
    end
    return result
end

function _linear_index_to_subscripts(idx0::Int, dims::NTuple{3, Int})
    nx, ny, _ = dims
    i = (idx0 % nx) + 1
    j = (div(idx0, nx) % ny) + 1
    k = div(idx0, nx * ny) + 1
    return i, j, k
end

function _mask_foreground_bounds(mask::BitArray{3})
    lo = [typemax(Int), typemax(Int), typemax(Int)]
    hi = [0, 0, 0]
    @inbounds for k in axes(mask, 3), j in axes(mask, 2), i in axes(mask, 1)
        mask[i, j, k] || continue
        lo[1] = min(lo[1], i); hi[1] = max(hi[1], i)
        lo[2] = min(lo[2], j); hi[2] = max(hi[2], j)
        lo[3] = min(lo[3], k); hi[3] = max(hi[3], k)
    end
    hi[1] > 0 || error("Cannot sample from an empty domain mask")
    return (lo=(lo[1], lo[2], lo[3]), hi=(hi[1], hi[2], hi[3]))
end

function _mask_foreground_bounds(
        mask::BitArray{3}, foreground::Vector{UInt32})
    isempty(foreground) && error("Cannot bound an empty domain mask")
    dims = size(mask)
    lo_i = typemax(Int)
    lo_j = typemax(Int)
    lo_k = typemax(Int)
    hi_i = 0
    hi_j = 0
    hi_k = 0
    @inbounds for linear in foreground
        idx0 = Int(linear) - 1
        i, j, k = _linear_index_to_subscripts(idx0, dims)
        lo_i = min(lo_i, i)
        lo_j = min(lo_j, j)
        lo_k = min(lo_k, k)
        hi_i = max(hi_i, i)
        hi_j = max(hi_j, j)
        hi_k = max(hi_k, k)
    end
    lo = (lo_i, lo_j, lo_k)
    hi = (hi_i, hi_j, hi_k)
    all(>(0), hi) || error("Cannot bound an empty domain mask")
    return (lo=lo, hi=hi)
end

@inline function _point_in_mask(mask::BitArray{3}, origin, voxel_spacing,
                                x::Float64, y::Float64, z::Float64)
    i = floor(Int, (x - origin[1]) / voxel_spacing[1]) + 1
    j = floor(Int, (y - origin[2]) / voxel_spacing[2]) + 1
    k = floor(Int, (z - origin[3]) / voxel_spacing[3]) + 1
    return 1 <= i <= size(mask, 1) &&
        1 <= j <= size(mask, 2) &&
        1 <= k <= size(mask, 3) && mask[i, j, k]
end

function _bcc_physical_bounds(domain::VoxelShellDomain, bounds)
    lo = ntuple(d -> domain.origin_cm[d] + (bounds.lo[d] - 1) * domain.spacing_cm[d], 3)
    hi = ntuple(d -> domain.origin_cm[d] + bounds.hi[d] * domain.spacing_cm[d], 3)
    return lo, hi
end

function _bcc_axis_indices(lo::Float64, hi::Float64, base::Float64,
                           lattice_spacing_cm::Float64)
    first_index = floor(Int, (lo - base) / lattice_spacing_cm) - 1
    last_index = ceil(Int, (hi - base) / lattice_spacing_cm) + 1
    return first_index:last_index
end

function _bcc_lattice_count(domain::VoxelShellDomain, lattice_spacing_cm::Float64,
                            bounds)
    lattice_spacing_cm > 0.0 || error("BCC lattice spacing must be positive")
    lo, hi = _bcc_physical_bounds(domain, bounds)
    anchor = domain.origin_cm + 0.5 .* domain.spacing_cm
    count_inside = 0
    @inbounds for sublattice in 0:1
        offset = 0.5 * sublattice * lattice_spacing_cm
        bx, by, bz = anchor[1] + offset, anchor[2] + offset, anchor[3] + offset
        xr = _bcc_axis_indices(lo[1], hi[1], bx, lattice_spacing_cm)
        yr = _bcc_axis_indices(lo[2], hi[2], by, lattice_spacing_cm)
        zr = _bcc_axis_indices(lo[3], hi[3], bz, lattice_spacing_cm)
        for kz in zr, jy in yr, ix in xr
            x = bx + ix * lattice_spacing_cm
            y = by + jy * lattice_spacing_cm
            z = bz + kz * lattice_spacing_cm
            _point_in_mask(domain.mask, domain.origin_cm, domain.spacing_cm, x, y, z) || continue
            count_inside += 1
        end
    end
    return count_inside
end

function _fill_bcc_lattice_points!(points::Matrix{Float64}, domain::VoxelShellDomain,
                                   lattice_spacing_cm::Float64, bounds,
                                   expected_count::Int)
    lo, hi = _bcc_physical_bounds(domain, bounds)
    anchor = domain.origin_cm + 0.5 .* domain.spacing_cm
    row = 0
    @inbounds for sublattice in 0:1
        offset = 0.5 * sublattice * lattice_spacing_cm
        bx, by, bz = anchor[1] + offset, anchor[2] + offset, anchor[3] + offset
        xr = _bcc_axis_indices(lo[1], hi[1], bx, lattice_spacing_cm)
        yr = _bcc_axis_indices(lo[2], hi[2], by, lattice_spacing_cm)
        zr = _bcc_axis_indices(lo[3], hi[3], bz, lattice_spacing_cm)
        for kz in zr, jy in yr, ix in xr
            x = bx + ix * lattice_spacing_cm
            y = by + jy * lattice_spacing_cm
            z = bz + kz * lattice_spacing_cm
            _point_in_mask(domain.mask, domain.origin_cm, domain.spacing_cm, x, y, z) || continue
            row += 1
            row <= size(points, 1) || error("BCC lattice count changed during materialization")
            points[row, 1] = x
            points[row, 2] = y
            points[row, 3] = z
        end
    end
    row == expected_count || error("BCC lattice materialized $row sites, expected $expected_count")
    return row
end

function _bcc_spacing_at_or_below_count(domain::VoxelShellDomain, n::Int, bounds)
    ideal_spacing_cm = cbrt(2.0 * domain_volume_cm3(domain) / n)
    lattice_spacing_cm = ideal_spacing_cm
    best_spacing_cm = NaN
    best_count = -1
    for _ in 1:8
        candidate_count = _bcc_lattice_count(domain, lattice_spacing_cm, bounds)
        if candidate_count <= n && candidate_count > best_count
            best_count = candidate_count
            best_spacing_cm = lattice_spacing_cm
        end
        candidate_count == n && break
        if candidate_count == 0
            lattice_spacing_cm *= 0.8
        else
            next_spacing = lattice_spacing_cm * cbrt(candidate_count / n)
            if next_spacing == lattice_spacing_cm
                lattice_spacing_cm *= candidate_count > n ? 1.001 : 0.999
            else
                lattice_spacing_cm = next_spacing
            end
        end
    end
    if best_count < 0
        lattice_spacing_cm = max(lattice_spacing_cm, ideal_spacing_cm)
        for _ in 1:100
            lattice_spacing_cm *= 1.001
            candidate_count = _bcc_lattice_count(domain, lattice_spacing_cm, bounds)
            if candidate_count <= n
                best_count = candidate_count
                best_spacing_cm = lattice_spacing_cm
                break
            end
        end
    end
    best_count >= 0 || error("Could not tune a BCC lattice at or below $n sites")
    return best_spacing_cm, best_count, ideal_spacing_cm
end

function _nearest_retained_bcc_distance2(domain::VoxelShellDomain,
                                         point::SVector{3, Float64},
                                         lattice_spacing_cm::Float64,
                                         max_ring::Int)
    anchor = domain.origin_cm + 0.5 .* domain.spacing_cm
    best_d2 = Inf
    centers = ntuple(sublattice -> begin
        offset = 0.5 * (sublattice - 1)
        ntuple(d -> round(Int, (point[d] - anchor[d]) / lattice_spacing_cm - offset), 3)
    end, 2)
    @inbounds for ring in 0:max_ring
        for sublattice in 0:1
            offset = 0.5 * sublattice
            center = centers[sublattice + 1]
            for dz in -ring:ring, dy in -ring:ring, dx in -ring:ring
                max(abs(dx), abs(dy), abs(dz)) == ring || continue
                ix = center[1] + dx
                iy = center[2] + dy
                iz = center[3] + dz
                x = anchor[1] + (ix + offset) * lattice_spacing_cm
                y = anchor[2] + (iy + offset) * lattice_spacing_cm
                z = anchor[3] + (iz + offset) * lattice_spacing_cm
                _point_in_mask(domain.mask, domain.origin_cm, domain.spacing_cm, x, y, z) || continue
                d2 = (point[1] - x)^2 + (point[2] - y)^2 + (point[3] - z)^2
                best_d2 = min(best_d2, d2)
            end
        end
        unseen_lower2 = (lattice_spacing_cm * (ring + 0.5))^2
        best_d2 < unseen_lower2 && return best_d2
    end
    isfinite(best_d2) || error("Could not locate a retained BCC site for completion")
    return best_d2
end

function _complete_bcc_sites_farthest!(points::Matrix{Float64}, base_count::Int,
                                       candidate_points::Matrix{Float64},
                                       nearest_site_distance2::Vector{Float64};
                                       use_gpu::Bool=false,
                                       gpu_device_count::Int=1)
    size(candidate_points, 2) == 3 || error(
        "BCC completion candidates must have three coordinate columns")
    size(candidate_points, 1) == length(nearest_site_distance2) || error(
        "BCC completion candidate and distance counts differ")
    0 <= base_count <= size(points, 1) || error(
        "BCC completion base count is outside the output matrix")
    all(isfinite, nearest_site_distance2) || error(
        "BCC completion distances must be finite")
    all(>=(0.0), nearest_site_distance2) || error(
        "BCC completion distances must be nonnegative")
    gpu_device_count == 1 || error(
        "BCC farthest-point completion requires exactly one visible GPU")
    _require_gpu_backend(use_gpu)

    deficit = size(points, 1) - base_count
    if use_gpu && deficit > 0
        result = _gpu_complete_bcc_farthest_points(
            candidate_points, nearest_site_distance2, deficit)
        length(result.selected_indices) == deficit &&
            length(result.insertion_distance2) == deficit || error(
            "GPU BCC completion returned the wrong selection count")
        all(index -> 1 <= index <= size(candidate_points, 1),
            result.selected_indices) || error(
            "GPU BCC completion returned an invalid candidate index")
        length(unique(result.selected_indices)) == deficit || error(
            "GPU BCC completion selected a candidate more than once")
        all(distance2 -> isfinite(distance2) && distance2 > 0.0,
            result.insertion_distance2) || error(
            "GPU BCC completion returned an invalid insertion distance")
        for (offset, selected) in enumerate(result.selected_indices)
            @inbounds points[base_count + offset, :] .=
                @view candidate_points[selected, :]
        end
        return result.insertion_distance2
    end
    insertion_distance2 = Vector{Float64}(undef, deficit)
    for offset in 1:deficit
        best_distance2, selected = findmax(nearest_site_distance2)
        best_distance2 > 0.0 || error(
            "BCC exact-count completion exhausted distinct foreground voxel centers")

        row = base_count + offset
        @inbounds for axis in 1:3
            points[row, axis] = candidate_points[selected, axis]
        end
        insertion_distance2[offset] = best_distance2

        selected_x = candidate_points[selected, 1]
        selected_y = candidate_points[selected, 2]
        selected_z = candidate_points[selected, 3]
        Threads.@threads for candidate in axes(candidate_points, 1)
            @inbounds begin
                dx = candidate_points[candidate, 1] - selected_x
                dy = candidate_points[candidate, 2] - selected_y
                dz = candidate_points[candidate, 3] - selected_z
                distance2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
                if distance2 < nearest_site_distance2[candidate]
                    nearest_site_distance2[candidate] = distance2
                end
            end
        end
    end
    return insertion_distance2
end

function _sample_domain_points_bcc(domain::VoxelShellDomain, n::Int,
                                   foreground::Vector{UInt32};
                                   use_gpu::Bool=false,
                                   gpu_device_count::Int=1,
                                   return_audit::Bool=false)
    bounds = _mask_foreground_bounds(domain.mask, foreground)
    lattice_spacing_cm, base_count, ideal_spacing_cm =
        _bcc_spacing_at_or_below_count(domain, n, bounds)
    deficit = n - base_count
    if base_count == 0 || deficit > length(foreground)
        @warn "BCC exact-count completion is not supported for this sparse request; using systematic quadrature" n base_count foreground_voxels=length(foreground)
        return sample_domain_points(
            domain, n; method=:deterministic,
            return_audit=return_audit)
    end

    points = Matrix{Float64}(undef, n, 3)
    _fill_bcc_lattice_points!(
        points, domain, lattice_spacing_cm, bounds, base_count)
    minimum_site_separation2 = 3.0 * lattice_spacing_cm^2 / 4.0
    completion_backend = use_gpu ?
        :cuda_resident_compact_foreground : :cpu_exact
    if deficit > 0
        dims = size(domain.mask)
        lo, hi = _bcc_physical_bounds(domain, bounds)
        max_extent_cm = maximum(hi[d] - lo[d] for d in 1:3)
        max_ring = ceil(Int, max_extent_cm / lattice_spacing_cm) + 2
        insertion_distance2 = if use_gpu
            result = _gpu_complete_bcc_from_foreground(
                domain, foreground, lattice_spacing_cm, max_ring, deficit)
            length(result.selected_indices) == deficit &&
                length(result.insertion_distance2) == deficit || error(
                "resident GPU BCC completion returned the wrong count")
            length(unique(result.selected_indices)) == deficit || error(
                "resident GPU BCC completion selected a voxel twice")
            all(index -> 1 <= index <= length(foreground),
                result.selected_indices) || error(
                "resident GPU BCC completion returned an invalid voxel")
            all(distance2 -> isfinite(distance2) && distance2 > 0.0,
                result.insertion_distance2) || error(
                "resident GPU BCC completion returned an invalid distance")
            all(index -> result.insertion_distance2[index] <=
                    result.insertion_distance2[index - 1] *
                        (1.0 + 64eps(Float64)),
                2:deficit) || error(
                "resident GPU BCC farthest scores are not monotone")
            selected_subscripts = Vector{NTuple{3, Int}}(undef, deficit)
            for (offset, selected) in enumerate(result.selected_indices)
                idx0 = Int(foreground[selected]) - 1
                i, j, k = _linear_index_to_subscripts(idx0, dims)
                selected_subscripts[offset] = (i, j, k)
                point = voxel_center_cm(domain, i, j, k)
                @inbounds begin
                    points[base_count + offset, 1] = point[1]
                    points[base_count + offset, 2] = point[2]
                    points[base_count + offset, 3] = point[3]
                end
                expected_distance2 = _nearest_retained_bcc_distance2(
                    domain, point, lattice_spacing_cm, max_ring)
                for previous in 1:(offset - 1)
                    pi, pj, pk = selected_subscripts[previous]
                    previous_point = voxel_center_cm(domain, pi, pj, pk)
                    dx = point[1] - previous_point[1]
                    dy = point[2] - previous_point[2]
                    dz = point[3] - previous_point[3]
                    expected_distance2 = min(expected_distance2,
                        muladd(dx, dx, muladd(dy, dy, dz * dz)))
                end
                isapprox(result.insertion_distance2[offset],
                    expected_distance2; rtol=256eps(Float64),
                    atol=256eps(Float64) * max(expected_distance2, 1.0)) ||
                    error("resident GPU BCC selected-score certificate " *
                          "failed at supplement $(offset)")
            end
            result.insertion_distance2
        else
            candidate_points = Matrix{Float64}(
                undef, length(foreground), 3)
            Threads.@threads for position in eachindex(foreground)
                idx0 = Int(foreground[position]) - 1
                i, j, k = _linear_index_to_subscripts(idx0, dims)
                point = voxel_center_cm(domain, i, j, k)
                candidate_points[position, 1] = point[1]
                candidate_points[position, 2] = point[2]
                candidate_points[position, 3] = point[3]
            end
            cpu_scores = Vector{Float64}(undef, length(foreground))
            Threads.@threads for position in eachindex(foreground)
                point = SVector{3, Float64}(
                    candidate_points[position, 1],
                    candidate_points[position, 2],
                    candidate_points[position, 3])
                cpu_scores[position] = _nearest_retained_bcc_distance2(
                    domain, point, lattice_spacing_cm, max_ring)
            end
            _complete_bcc_sites_farthest!(
                points, base_count, candidate_points, cpu_scores;
                use_gpu=false, gpu_device_count=gpu_device_count)
        end
        minimum_site_separation2 = min(
            3.0 * lattice_spacing_cm^2 / 4.0,
            minimum(insertion_distance2))
        println("[sampling-bcc] requested=$n base=$base_count supplements=$deficit " *
            "spacing_mm=$(round(10lattice_spacing_cm; digits=6)) " *
            "ideal_spacing_mm=$(round(10ideal_spacing_cm; digits=6)) " *
            "lattice_backend=cpu_bit_compact_bounds " *
            "completion=$(completion_backend) " *
            "minimum_site_separation_mm=$(round(10sqrt(minimum_site_separation2); digits=6)) " *
            "insertion_distance_mm=$(round(10sqrt(minimum(insertion_distance2)); digits=6)):" *
            "$(round(10sqrt(maximum(insertion_distance2)); digits=6))")
    else
        println("[sampling-bcc] requested=$n base=$base_count supplements=0 " *
            "spacing_mm=$(round(10lattice_spacing_cm; digits=6)) " *
            "ideal_spacing_mm=$(round(10ideal_spacing_cm; digits=6)) " *
            "lattice_backend=cpu_bit_compact_bounds")
    end
    flush(stdout)
    # `minimum_site_separation2` is obtained from Float64 lattice arithmetic
    # and certified insertion scores. Convert it to a one-sided lower bound,
    # rather than reporting a rounded value as an exact metric. The guard is
    # the same scale used by the selected-score certificate above and is many
    # orders of magnitude below a modeled terminal lumen.
    distance2_roundoff_guard_cm2 =
        1024eps(Float64) * max(minimum_site_separation2, 1.0)
    certified_minimum_site_separation_cm = sqrt(max(
        minimum_site_separation2 - distance2_roundoff_guard_cm2, 0.0))
    audit = (
        valid=true,
        method=:bcc,
        requested_count=n,
        base_count=base_count,
        supplement_count=deficit,
        lattice_spacing_cm=lattice_spacing_cm,
        ideal_spacing_cm=ideal_spacing_cm,
        minimum_site_separation_cm=
            certified_minimum_site_separation_cm,
        raw_minimum_site_separation_cm=sqrt(minimum_site_separation2),
        distance2_roundoff_guard_cm2=
            distance2_roundoff_guard_cm2,
        minimum_site_separation_certificate=
            :bcc_lattice_plus_greedy_insertion_distance,
        completion_backend=completion_backend,
    )
    return return_audit ? (points=points, audit=audit) : points
end

"""
    sample_domain_points(domain, n; method=:deterministic, rng_seed=42)

Sample `n` points from the volume represented by `domain.mask`.

The deterministic method is a systematic quadrature over foreground voxels.
Every voxel receives either `floor(n / voxel_count)` or
`ceil(n / voxel_count)` samples, spread across the full mask. Single samples
use the voxel center. Pairs use a symmetric minimax body-diagonal rule, and
higher multiplicities use a small Halton sequence inside the voxel. The random
method preserves the old with-replacement Monte Carlo behavior for explicitly
labeled stochastic runs. The `bcc` method uses a physical body-centered cubic
lattice, whose Voronoi cells are truncated octahedra. A clipped-boundary count
deficit is completed by deterministic greedy farthest-point sampling over
foreground voxel centers. Each added site maximizes its current minimum
distance from the base lattice and every earlier completion site.
"""
function sample_domain_points(domain::VoxelShellDomain, n::Int;
                              method=:deterministic, rng_seed::Int=42,
                              use_gpu::Bool=false,
                              gpu_device_count::Int=1,
                              return_audit::Bool=false)
    n >= 0 || error("sample count must be nonnegative")
    if n == 0
        points = Matrix{Float64}(undef, 0, 3)
        return return_audit ? (
            points=points,
            audit=(valid=true, method=_domain_sampling_method(method),
                requested_count=0,
                minimum_site_separation_cm=Inf,
                minimum_site_separation_certificate=:empty)) : points
    end
    foreground = _mask_foreground_indices(domain.mask)
    m = length(foreground)
    m > 0 || error("Cannot sample from an empty domain mask")
    mode = _domain_sampling_method(method)
    dims = size(domain.mask)
    use_gpu && mode != :bcc && error(
        "GPU domain sampling is currently defined only for BCC completion")
    mode == :bcc && return _sample_domain_points_bcc(
        domain, n, foreground;
        use_gpu=use_gpu, gpu_device_count=gpu_device_count,
        return_audit=return_audit)
    pts = Matrix{Float64}(undef, n, 3)
    if mode == :random
        rng = MersenneTwister(rng_seed)
        @inbounds for row in 1:n
            idx0 = Int(foreground[rand(rng, eachindex(foreground))]) - 1
            i, j, k = _linear_index_to_subscripts(idx0, dims)
            pts[row, 1] = domain.origin_cm[1] + (i - rand(rng)) * domain.spacing_cm[1]
            pts[row, 2] = domain.origin_cm[2] + (j - rand(rng)) * domain.spacing_cm[2]
            pts[row, 3] = domain.origin_cm[3] + (k - rand(rng)) * domain.spacing_cm[3]
        end
    else
        row = 1
        @inbounds while row <= n
            # Systematic allocation works for both under- and over-sampling.
            # When n > m, each foreground voxel receives either floor(n/m) or
            # ceil(n/m) samples, distributed across the full mask rather than
            # concentrating the remainder in a linear-index prefix.
            pos = min(m, floor(Int, (row - 0.5) * m / n) + 1)
            last_row = row
            while last_row < n &&
                    min(m, floor(Int, (last_row + 0.5) * m / n) + 1) == pos
                last_row += 1
            end
            multiplicity = last_row - row + 1
            idx0 = Int(foreground[pos]) - 1
            i, j, k = _linear_index_to_subscripts(idx0, dims)
            diagonal = mod(idx0, 4)
            signs = diagonal == 0 ? (1.0, 1.0, 1.0) :
                diagonal == 1 ? (1.0, 1.0, -1.0) :
                diagonal == 2 ? (1.0, -1.0, 1.0) :
                (-1.0, 1.0, 1.0)
            for current_row in row:last_row
                occurrence = current_row - row + 1
                if multiplicity == 1
                    ox = oy = oz = 0.5
                elseif multiplicity == 2
                    signed_offset = occurrence == 1 ? -1.0 / 6.0 : 1.0 / 6.0
                    ox = 0.5 + signed_offset * signs[1]
                    oy = 0.5 + signed_offset * signs[2]
                    oz = 0.5 + signed_offset * signs[3]
                else
                    ox = _radical_inverse(occurrence, 2)
                    oy = _radical_inverse(occurrence, 3)
                    oz = _radical_inverse(occurrence, 5)
                end
                pts[current_row, 1] =
                    domain.origin_cm[1] + (i - 1 + ox) * domain.spacing_cm[1]
                pts[current_row, 2] =
                    domain.origin_cm[2] + (j - 1 + oy) * domain.spacing_cm[2]
                pts[current_row, 3] =
                    domain.origin_cm[3] + (k - 1 + oz) * domain.spacing_cm[3]
            end
            row = last_row + 1
        end
    end
    return return_audit ? (
        points=pts,
        audit=(
            valid=true,
            method=mode,
            requested_count=n,
            minimum_site_separation_cm=nothing,
            minimum_site_separation_certificate=:not_available,
        )) : pts
end

function coverage_target_points_blockwise(domain::VoxelShellDomain; block_size::Int=3)
    block_size > 0 || error("coverage block_size must be positive")
    block = block_size
    pts = Float64[]
    dims = size(domain.mask)
    for k0 in 1:block:dims[3], j0 in 1:block:dims[2], i0 in 1:block:dims[1]
        chosen = nothing
        best_cost = Inf
        ci = i0 + 0.5 * (min(i0 + block - 1, dims[1]) - i0)
        cj = j0 + 0.5 * (min(j0 + block - 1, dims[2]) - j0)
        ck = k0 + 0.5 * (min(k0 + block - 1, dims[3]) - k0)
        for k in k0:min(k0 + block - 1, dims[3]), j in j0:min(j0 + block - 1, dims[2]), i in i0:min(i0 + block - 1, dims[1])
            domain.mask[i, j, k] || continue
            c = (i - ci)^2 + (j - cj)^2 + (k - ck)^2
            if c < best_cost
                best_cost = c
                chosen = (i, j, k)
            end
        end
        chosen === nothing && continue
        p = voxel_center_cm(domain, chosen...)
        push!(pts, p[1], p[2], p[3])
    end
    n = length(pts) ÷ 3
    return n == 0 ? Matrix{Float64}(undef, 0, 3) : copy(reshape(pts, 3, n)')
end

# ── Surface sampling for domain construction ──

function _surface_sample_matrices_domain(surface::XCATNurbsSurface; n_u::Int, n_v::Int, orient_outward::Bool, coordinate_scale::Float64=1.0)
    pts, nrms, _, _ = xcat_sample_surface(surface; n_u=n_u, n_v=n_v, orient_outward=orient_outward)
    n = length(pts)
    points = Matrix{Float64}(undef, n, 3)
    normals = Matrix{Float64}(undef, n, 3)
    k = 1
    for j in axes(pts, 1), i in axes(pts, 2)
        p = pts[j, i]
        nrm = nrms[j, i]
        points[k, 1] = coordinate_scale * p[1]
        points[k, 2] = coordinate_scale * p[2]
        points[k, 3] = coordinate_scale * p[3]
        normals[k, 1] = nrm[1]
        normals[k, 2] = nrm[2]
        normals[k, 3] = nrm[3]
        k += 1
    end
    return points, normals
end

function _sample_surface_grid_domain(surface::XCATNurbsSurface; n_u::Int, n_v::Int, orient_outward::Bool, coordinate_scale::Float64=0.1)
    pts, nrms, _, _ = xcat_sample_surface(surface; n_u=n_u, n_v=n_v, orient_outward=orient_outward)
    nrows, ncols = size(pts)
    vertices = Vector{SVector{3, Float64}}(undef, nrows * ncols)
    normals = Vector{SVector{3, Float64}}(undef, nrows * ncols)
    idx = 1
    for j in 1:nrows, i in 1:ncols
        p = coordinate_scale .* pts[j, i]
        nrm = nrms[j, i]
        vertices[idx] = SVector{3, Float64}(p[1], p[2], p[3])
        normals[idx] = SVector{3, Float64}(nrm[1], nrm[2], nrm[3])
        idx += 1
    end
    return vertices, normals, nrows, ncols
end

# ── Voxelization helpers ──

function _point_to_voxel_index(origin::SVector{3, Float64}, spacing::SVector{3, Float64}, dims::NTuple{3, Int}, p::SVector{3, Float64})
    i = clamp(round(Int, (p[1] - origin[1]) / spacing[1] + 0.5), 1, dims[1])
    j = clamp(round(Int, (p[2] - origin[2]) / spacing[2] + 0.5), 1, dims[2])
    k = clamp(round(Int, (p[3] - origin[3]) / spacing[3] + 0.5), 1, dims[3])
    return i, j, k
end

function _mark_triangle_voxels!(mask::BitArray{3}, origin::SVector{3, Float64}, spacing::SVector{3, Float64},
                                a::SVector{3, Float64}, b::SVector{3, Float64}, c::SVector{3, Float64})
    max_edge = max(norm(b - a), norm(c - a), norm(c - b))
    nsteps = max(2, ceil(Int, max_edge / minimum(spacing) * 2.5))
    for iu in 0:nsteps
        u = iu / nsteps
        for iv in 0:(nsteps - iu)
            v = iv / nsteps
            w = 1.0 - u - v
            p = w * a + u * b + v * c
            i, j, k = _point_to_voxel_index(origin, spacing, size(mask), p)
            mask[i, j, k] = true
        end
    end
    return mask
end

function _mark_surface_wall!(wall::BitArray{3}, surface::XCATNurbsSurface, origin::SVector{3, Float64},
                             spacing::SVector{3, Float64}, dims::NTuple{3, Int};
                             n_u::Int, n_v::Int, coordinate_scale::Float64=0.1)
    vertices, _, nrows, ncols = _sample_surface_grid_domain(surface; n_u=n_u, n_v=n_v, orient_outward=true, coordinate_scale=coordinate_scale)
    idx_fn(i, j) = (j - 1) * ncols + i
    for j in 1:(nrows - 1), i in 1:(ncols - 1)
        v11 = vertices[idx_fn(i, j)]
        v21 = vertices[idx_fn(i + 1, j)]
        v12 = vertices[idx_fn(i, j + 1)]
        v22 = vertices[idx_fn(i + 1, j + 1)]
        _mark_triangle_voxels!(wall, origin, spacing, v11, v21, v22)
        _mark_triangle_voxels!(wall, origin, spacing, v11, v22, v12)
    end
    return wall
end

function _dilate_mask(mask::BitArray{3}, radius::Int)
    radius <= 0 && return copy(mask)
    out = copy(mask)
    dims = size(mask)
    active = findall(mask)
    for idx in active
        i, j, k = Tuple(idx)
        for dk in -radius:radius, dj in -radius:radius, di in -radius:radius
            max(abs(di), abs(dj), abs(dk)) > radius && continue
            ii = i + di; jj = j + dj; kk = k + dk
            (1 <= ii <= dims[1] && 1 <= jj <= dims[2] && 1 <= kk <= dims[3]) || continue
            out[ii, jj, kk] = true
        end
    end
    return out
end

function _surface_wall_mask(surface::XCATNurbsSurface, origin::SVector{3, Float64}, spacing::SVector{3, Float64}, dims::NTuple{3, Int}; n_u::Int, n_v::Int, coordinate_scale::Float64=0.1, dilation_radius::Int=1)
    wall = falses(dims...)
    _mark_surface_wall!(wall, surface, origin, spacing, dims; n_u=n_u, n_v=n_v, coordinate_scale=coordinate_scale)
    return _dilate_mask(wall, dilation_radius)
end

# ── Flood fill ──

function _flood_fill_outside(wall::BitArray{3})
    dims = size(wall)
    outside = falses(dims...)
    queue = Vector{NTuple{3, Int}}()
    function try_push(i,j,k)
        if 1 <= i <= dims[1] && 1 <= j <= dims[2] && 1 <= k <= dims[3] && !wall[i,j,k] && !outside[i,j,k]
            outside[i,j,k] = true
            push!(queue, (i,j,k))
        end
    end
    for i in 1:dims[1], j in 1:dims[2]
        try_push(i,j,1); try_push(i,j,dims[3])
    end
    for i in 1:dims[1], k in 1:dims[3]
        try_push(i,1,k); try_push(i,dims[2],k)
    end
    for j in 1:dims[2], k in 1:dims[3]
        try_push(1,j,k); try_push(dims[1],j,k)
    end
    head = 1
    while head <= length(queue)
        i,j,k = queue[head]
        head += 1
        try_push(i+1,j,k); try_push(i-1,j,k)
        try_push(i,j+1,k); try_push(i,j-1,k)
        try_push(i,j,k+1); try_push(i,j,k-1)
    end
    return outside
end

function _seed_from_surface_centroid(surface::XCATNurbsSurface, origin::SVector{3, Float64}, spacing::SVector{3, Float64}, dims::NTuple{3, Int}; n_u::Int, n_v::Int, coordinate_scale::Float64=0.1)
    vertices, _, _, _ = _sample_surface_grid_domain(surface; n_u=n_u, n_v=n_v, orient_outward=true, coordinate_scale=coordinate_scale)
    c = reduce(+, vertices) / length(vertices)
    return _point_to_voxel_index(origin, spacing, dims, c)
end

function _surface_bbox(points::Matrix{Float64}, origin::SVector{3, Float64}, spacing::SVector{3, Float64}, dims::NTuple{3, Int}; pad_voxels::Int=2)
    lo = (minimum(@view points[:, 1]), minimum(@view points[:, 2]), minimum(@view points[:, 3]))
    hi = (maximum(@view points[:, 1]), maximum(@view points[:, 2]), maximum(@view points[:, 3]))
    i0, j0, k0 = _point_to_voxel_index(origin, spacing, dims, SVector(lo...))
    i1, j1, k1 = _point_to_voxel_index(origin, spacing, dims, SVector(hi...))
    return (
        max(1, i0 - pad_voxels), min(dims[1], i1 + pad_voxels),
        max(1, j0 - pad_voxels), min(dims[2], j1 + pad_voxels),
        max(1, k0 - pad_voxels), min(dims[3], k1 + pad_voxels),
    )
end

function _flood_fill_from_seed(wall::BitArray{3}, allowed::BitArray{3}, seed::NTuple{3, Int})
    dims = size(wall)
    region = falses(dims...)
    queue = Vector{NTuple{3, Int}}()
    i,j,k = seed
    if !(1 <= i <= dims[1] && 1 <= j <= dims[2] && 1 <= k <= dims[3]) || wall[i,j,k] || !allowed[i,j,k]
        return region
    end
    region[i,j,k] = true
    push!(queue, seed)
    head = 1
    while head <= length(queue)
        i,j,k = queue[head]
        head += 1
        for (ii,jj,kk) in ((i+1,j,k),(i-1,j,k),(i,j+1,k),(i,j-1,k),(i,j,k+1),(i,j,k-1))
            if 1 <= ii <= dims[1] && 1 <= jj <= dims[2] && 1 <= kk <= dims[3] && !wall[ii,jj,kk] && allowed[ii,jj,kk] && !region[ii,jj,kk]
                region[ii,jj,kk] = true
                push!(queue, (ii,jj,kk))
            end
        end
    end
    return region
end

"""
    restrict_domain_to_seeded_components(domain, seed_points_cm;
                                         require_all_seeds_in_domain=false)

Return a copy of `domain` whose mask is the union of complete six-face voxel
components containing at least one seed point. The input domain is not mutated.

Six-face adjacency is intentional: face contact has positive shared area,
whereas edge- or corner-only voxel contact has zero shared area and cannot
provide a finite-area route for a positive-radius vessel. This component rule
is therefore a necessary topological eligibility condition, not a sufficient
finite-lumen or physiological validation.

The returned audit proves exact subset and voxel conservation identities. Seeds
outside the input mask are counted and ignored unless
`require_all_seeds_in_domain=true`.
"""
function restrict_domain_to_seeded_components(
        domain::VoxelShellDomain,
        seed_points_cm::AbstractMatrix{<:Real};
        require_all_seeds_in_domain::Bool=false)
    size(seed_points_cm, 2) == 3 || error(
        "seed_points_cm must have exactly three columns")
    all(isfinite, seed_points_cm) || error(
        "seed_points_cm must contain only finite coordinates")

    dims = size(domain.mask)
    seed_voxels = NTuple{3, Int}[]
    outside_seed_count = 0
    for row in axes(seed_points_cm, 1)
        point = view(seed_points_cm, row, :)
        voxel = ntuple(axis -> floor(Int,
            (point[axis] - domain.origin_cm[axis]) /
                domain.spacing_cm[axis]) + 1, 3)
        in_bounds = all(1 <= voxel[axis] <= dims[axis] for axis in 1:3)
        if !in_bounds || !domain.mask[voxel...]
            outside_seed_count += 1
            continue
        end
        push!(seed_voxels, voxel)
    end
    require_all_seeds_in_domain && outside_seed_count > 0 && error(
        "$(outside_seed_count) seed point(s) lie outside the input domain")
    sort!(unique!(seed_voxels))
    isempty(seed_voxels) && error(
        "No seed point lies inside the input domain")

    eligible_mask = falses(dims...)
    component_voxels = Int[]
    empty_wall = falses(dims...)
    for seed in seed_voxels
        eligible_mask[seed...] && continue
        component = _flood_fill_from_seed(empty_wall, domain.mask, seed)
        voxel_count = count(component)
        voxel_count > 0 || error(
            "An in-domain seed produced an empty six-face component")
        eligible_mask .|= component
        push!(component_voxels, voxel_count)
    end

    full_voxels = count(domain.mask)
    eligible_voxels = count(eligible_mask)
    excluded_voxels = full_voxels - eligible_voxels
    eligible_voxels == sum(component_voxels) || error(
        "Seeded components overlap or voxel accounting is inconsistent")
    excluded_voxels >= 0 || error(
        "Eligible mask is not a subset of the input domain")
    all(!eligible_mask[index] || domain.mask[index]
        for index in eachindex(eligible_mask)) || error(
        "Eligible mask created voxels outside the input domain")

    restricted = VoxelShellDomain(
        eligible_mask,
        domain.origin_cm,
        domain.spacing_cm,
        domain.center_cm,
        domain.outer_surface_points,
        domain.outer_surface_normals,
        domain.cavity_surface_points,
        domain.cavity_surface_normals,
        domain.outer_query_grid,
        domain.cavity_query_grids,
    )
    voxel_volume_cm3 = prod(domain.spacing_cm)
    return (
        domain=restricted,
        connectivity=:six_face,
        input_seed_count=size(seed_points_cm, 1),
        in_domain_seed_count=size(seed_points_cm, 1) - outside_seed_count,
        outside_seed_count=outside_seed_count,
        unique_seed_voxel_count=length(seed_voxels),
        seeded_component_count=length(component_voxels),
        component_voxels=component_voxels,
        full_voxels=full_voxels,
        eligible_voxels=eligible_voxels,
        excluded_voxels=excluded_voxels,
        full_volume_cm3=full_voxels * voxel_volume_cm3,
        eligible_volume_cm3=eligible_voxels * voxel_volume_cm3,
        excluded_volume_cm3=excluded_voxels * voxel_volume_cm3,
        excluded_voxel_fraction=excluded_voxels / full_voxels,
        subset_verified=true,
        voxel_conservation_verified=
            eligible_voxels + excluded_voxels == full_voxels,
    )
end

"""
    restrict_domain_to_largest_component(domain; minimum_fraction=0.0)

Return the largest complete six-face component of a voxel domain without
mutating the input. Ties are resolved by the first component in column-major
voxel order. `minimum_fraction` is a fail-closed lower bound on the retained
fraction of the original foreground mask.
"""
function restrict_domain_to_largest_component(
        domain::VoxelShellDomain; minimum_fraction::Real=0.0)
    threshold = Float64(minimum_fraction)
    isfinite(threshold) && 0.0 <= threshold <= 1.0 || error(
        "minimum largest-component fraction must lie in [0, 1]")
    full_voxels = count(domain.mask)
    full_voxels > 0 || error(
        "cannot restrict an empty domain to its largest component")

    dims = size(domain.mask)
    visited = falses(dims)
    empty_wall = falses(dims)
    component_voxels = Int[]
    largest_mask = falses(dims)
    largest_count = 0
    for linear in eachindex(domain.mask)
        domain.mask[linear] || continue
        visited[linear] && continue
        seed = _domain_linear_voxel(dims, linear)
        component = _flood_fill_from_seed(
            empty_wall, domain.mask, seed)
        count_component = count(component)
        count_component > 0 || error(
            "foreground seed produced an empty six-face component")
        visited .|= component
        push!(component_voxels, count_component)
        if count_component > largest_count
            largest_mask = component
            largest_count = count_component
        end
    end
    sum(component_voxels) == full_voxels || error(
        "largest-component enumeration did not conserve foreground voxels")
    largest_fraction = largest_count / full_voxels
    largest_fraction >= threshold || error(
        "largest six-face component retains $(largest_fraction) of the " *
        "domain, below required $(threshold)")
    excluded_voxels = full_voxels - largest_count
    restricted = VoxelShellDomain(
        largest_mask,
        domain.origin_cm,
        domain.spacing_cm,
        domain.center_cm,
        domain.outer_surface_points,
        domain.outer_surface_normals,
        domain.cavity_surface_points,
        domain.cavity_surface_normals,
        domain.outer_query_grid,
        domain.cavity_query_grids,
    )
    voxel_volume_cm3 = prod(domain.spacing_cm)
    return (
        domain=restricted,
        connectivity=:six_face,
        component_count=length(component_voxels),
        component_voxels=component_voxels,
        full_voxels=full_voxels,
        largest_component_voxels=largest_count,
        largest_component_fraction=largest_fraction,
        eligible_voxels=largest_count,
        excluded_voxels=excluded_voxels,
        full_volume_cm3=full_voxels * voxel_volume_cm3,
        eligible_volume_cm3=largest_count * voxel_volume_cm3,
        excluded_volume_cm3=excluded_voxels * voxel_volume_cm3,
        subset_verified=all(!largest_mask[index] || domain.mask[index]
                            for index in eachindex(largest_mask)),
        voxel_conservation_verified=
            largest_count + excluded_voxels == full_voxels,
    )
end

@inline function _domain_linear_voxel(dims::NTuple{3, Int}, linear::Int)
    plane = dims[1] * dims[2]
    k = fld(linear - 1, plane) + 1
    within = linear - (k - 1) * plane
    j = fld(within - 1, dims[1]) + 1
    i = within - (j - 1) * dims[1]
    return (i, j, k)
end

@inline function _domain_voxel_linear(dims::NTuple{3, Int}, voxel)
    return voxel[1] + (voxel[2] - 1) * dims[1] +
        (voxel[3] - 1) * dims[1] * dims[2]
end

@inline function _point_segment_distance_for_domain(
        point::SVector{3, Float64},
        segment_start::SVector{3, Float64},
        segment_stop::SVector{3, Float64})
    direction = segment_stop - segment_start
    length_squared = dot(direction, direction)
    if length_squared <= eps(Float64)
        return norm(point - segment_start)
    end
    fraction = clamp(
        dot(point - segment_start, direction) / length_squared, 0.0, 1.0)
    return norm(point - (segment_start + fraction * direction))
end

"""
    retain_seeded_or_fixed_access_components(
        full_domain, seeded_domain, fixed_starts_cm, fixed_stops_cm,
        fixed_effective_radii_cm; maximum_entry_gap_cm)

Starting from a six-face `seeded_domain` subset, conservatively retain every
remaining complete six-face component that cannot be proven beyond a bounded
fixed-vessel entry distance.

`fixed_effective_radii_cm[j]` must include both the fixed lumen radius and the
candidate daughter radius used by the attachment model. For voxel center `c`,
half diagonal `h`, segment `T_j`, and effective radius `R_j`, the lower bound
`max(distance(c,T_j) - h - R_j, 0)` applies to every point in that voxel by the
1-Lipschitz property of distance to a closed set. A component is retained when
the minimum such bound is no greater than `maximum_entry_gap_cm`. Retention is
conservative: it indicates potential access, never a proven legal route.

The input domains are not mutated. The result records exact subset and voxel
conservation audits plus one deterministic minimizing voxel/segment per
excluded component.
"""
function retain_seeded_or_fixed_access_components(
        full_domain::VoxelShellDomain,
        seeded_domain::VoxelShellDomain,
        fixed_starts_cm::AbstractMatrix{<:Real},
        fixed_stops_cm::AbstractMatrix{<:Real},
        fixed_effective_radii_cm::AbstractVector{<:Real};
        maximum_entry_gap_cm::Real)
    size(seeded_domain.mask) == size(full_domain.mask) || error(
        "Seeded and full domain masks must have identical dimensions")
    size(fixed_starts_cm, 2) == 3 || error(
        "fixed_starts_cm must have exactly three columns")
    size(fixed_stops_cm) == size(fixed_starts_cm) || error(
        "Fixed segment start/stop matrices must have identical dimensions")
    size(fixed_starts_cm, 1) == length(fixed_effective_radii_cm) || error(
        "Each fixed segment requires one effective radius")
    size(fixed_starts_cm, 1) > 0 || error(
        "At least one fixed segment is required")
    all(isfinite, fixed_starts_cm) && all(isfinite, fixed_stops_cm) || error(
        "Fixed segment coordinates must be finite")
    all(radius -> isfinite(radius) && radius >= 0.0,
        fixed_effective_radii_cm) || error(
        "Fixed effective radii must be finite and nonnegative")
    maximum_gap = Float64(maximum_entry_gap_cm)
    isfinite(maximum_gap) && maximum_gap >= 0.0 || error(
        "maximum_entry_gap_cm must be finite and nonnegative")
    all(!seeded_domain.mask[index] || full_domain.mask[index]
        for index in eachindex(full_domain.mask)) || error(
        "Seeded domain is not a subset of the full domain")

    segment_count = size(fixed_starts_cm, 1)
    starts = SVector{3, Float64}[
        SVector{3, Float64}(fixed_starts_cm[row, :])
        for row in axes(fixed_starts_cm, 1)]
    stops = SVector{3, Float64}[
        SVector{3, Float64}(fixed_stops_cm[row, :])
        for row in axes(fixed_stops_cm, 1)]
    effective_radii = Float64.(fixed_effective_radii_cm)
    half_diagonal_cm = 0.5 * norm(full_domain.spacing_cm)
    dims = size(full_domain.mask)
    excluded_linear = Int[]
    for linear in eachindex(full_domain.mask)
        full_domain.mask[linear] && !seeded_domain.mask[linear] &&
            push!(excluded_linear, linear)
    end
    unvisited = Set(excluded_linear)
    retained_mask = copy(seeded_domain.mask)
    component_voxels = Int[]
    component_minimum_gap_lower_bound_cm = Float64[]
    component_minimum_center_gap_cm = Float64[]
    component_nearest_fixed_segment = Int[]
    component_minimizing_voxel = NTuple{3, Int}[]
    component_retained = Bool[]
    queue = Int[]
    while !isempty(unvisited)
        seed = minimum(unvisited)
        delete!(unvisited, seed)
        empty!(queue)
        push!(queue, seed)
        best_lower_bound = Inf
        best_center_gap = Inf
        best_segment = 0
        best_voxel = (0, 0, 0)
        best_linear = typemax(Int)
        cursor = 1
        while cursor <= length(queue)
            linear = queue[cursor]
            cursor += 1
            voxel = _domain_linear_voxel(dims, linear)
            point = voxel_center_cm(full_domain, voxel...)
            for segment in 1:segment_count
                centerline_distance_cm = _point_segment_distance_for_domain(
                    point, starts[segment], stops[segment])
                center_gap_cm = max(
                    centerline_distance_cm - effective_radii[segment], 0.0)
                lower_bound_cm = max(
                    center_gap_cm - half_diagonal_cm, 0.0)
                key = (lower_bound_cm, center_gap_cm, segment, linear)
                best_key = (best_lower_bound, best_center_gap,
                    best_segment, best_linear)
                key < best_key || continue
                best_lower_bound = lower_bound_cm
                best_center_gap = center_gap_cm
                best_segment = segment
                best_voxel = voxel
                best_linear = linear
            end
            i, j, k = voxel
            for neighbor in ((i - 1, j, k), (i + 1, j, k),
                    (i, j - 1, k), (i, j + 1, k),
                    (i, j, k - 1), (i, j, k + 1))
                all(1 <= neighbor[axis] <= dims[axis] for axis in 1:3) ||
                    continue
                neighbor_linear = _domain_voxel_linear(dims, neighbor)
                neighbor_linear in unvisited || continue
                delete!(unvisited, neighbor_linear)
                push!(queue, neighbor_linear)
            end
        end
        retain = best_lower_bound <= maximum_gap
        if retain
            for linear in queue
                retained_mask[linear] = true
            end
        end
        push!(component_voxels, length(queue))
        push!(component_minimum_gap_lower_bound_cm, best_lower_bound)
        push!(component_minimum_center_gap_cm, best_center_gap)
        push!(component_nearest_fixed_segment, best_segment)
        push!(component_minimizing_voxel, best_voxel)
        push!(component_retained, retain)
    end
    sum(component_voxels) == length(excluded_linear) || error(
        "Unseeded component labeling did not conserve voxels")

    full_voxels = count(full_domain.mask)
    seeded_voxels = count(seeded_domain.mask)
    retained_voxels = count(retained_mask)
    final_excluded_voxels = full_voxels - retained_voxels
    added_voxels = retained_voxels - seeded_voxels
    added_voxels == sum(component_voxels[index]
        for index in eachindex(component_voxels)
        if component_retained[index]; init=0) || error(
        "Fixed-access retention did not conserve added voxels")
    all(!retained_mask[index] || full_domain.mask[index]
        for index in eachindex(retained_mask)) || error(
        "Fixed-access retention created voxels outside the full domain")
    retained_domain = VoxelShellDomain(
        retained_mask,
        full_domain.origin_cm,
        full_domain.spacing_cm,
        full_domain.center_cm,
        full_domain.outer_surface_points,
        full_domain.outer_surface_normals,
        full_domain.cavity_surface_points,
        full_domain.cavity_surface_normals,
        full_domain.outer_query_grid,
        full_domain.cavity_query_grids,
    )
    voxel_volume_cm3 = prod(full_domain.spacing_cm)
    return (
        domain=retained_domain,
        connectivity=:six_face,
        component_voxels=component_voxels,
        component_minimum_gap_lower_bound_cm=
            component_minimum_gap_lower_bound_cm,
        component_minimum_center_gap_cm=component_minimum_center_gap_cm,
        component_nearest_fixed_segment=component_nearest_fixed_segment,
        component_minimizing_voxel=component_minimizing_voxel,
        component_retained=BitVector(component_retained),
        unseeded_component_count=length(component_voxels),
        fixed_access_retained_component_count=count(component_retained),
        fixed_access_excluded_component_count=count(!, component_retained),
        fixed_segment_count=segment_count,
        maximum_entry_gap_cm=maximum_gap,
        voxel_half_diagonal_cm=half_diagonal_cm,
        full_voxels=full_voxels,
        initially_seeded_voxels=seeded_voxels,
        fixed_access_added_voxels=added_voxels,
        eligible_voxels=retained_voxels,
        excluded_voxels=final_excluded_voxels,
        full_volume_cm3=full_voxels * voxel_volume_cm3,
        eligible_volume_cm3=retained_voxels * voxel_volume_cm3,
        excluded_volume_cm3=final_excluded_voxels * voxel_volume_cm3,
        excluded_voxel_fraction=final_excluded_voxels / full_voxels,
        subset_verified=true,
        voxel_conservation_verified=
            retained_voxels + final_excluded_voxels == full_voxels,
    )
end

function _midwall_seed(outer_interior::BitArray{3}, origin::SVector{3, Float64}, spacing::SVector{3, Float64},
                       outer_points::Matrix{Float64}, outer_normals::Matrix{Float64}, outer_grid::PointCloudGrid,
                       cavity_points::Vector{Matrix{Float64}}, cavity_normals::Vector{Matrix{Float64}}, cavity_grids::Vector{PointCloudGrid})
    dims = size(outer_interior)
    best_seed = nothing
    best_cost = Inf
    for k in 1:dims[3], j in 1:dims[2], i in 1:dims[1]
        outer_interior[i, j, k] || continue
        p = origin + SVector((i - 0.5) * spacing[1], (j - 0.5) * spacing[2], (k - 0.5) * spacing[3])
        _, outer_sd, _ = _nearest_surface_info(outer_points, outer_normals, outer_grid, (p[1], p[2], p[3]))
        outer_sd <= 0.0 || continue
        nearest_cavity_sd = Inf
        for idx in eachindex(cavity_points)
            _, cavity_sd, _ = _nearest_surface_info(cavity_points[idx], cavity_normals[idx], cavity_grids[idx], (p[1], p[2], p[3]))
            nearest_cavity_sd = min(nearest_cavity_sd, cavity_sd)
        end
        nearest_cavity_sd >= 0.0 || continue
        d_outer = -outer_sd
        d_cavity = nearest_cavity_sd
        thickness = d_outer + d_cavity + 1e-9
        cost = abs(d_outer - d_cavity) / thickness
        if cost < best_cost
            best_cost = cost
            best_seed = (i, j, k)
        end
    end
    if best_seed === nothing
        for idx in eachindex(outer_interior)
            outer_interior[idx] || continue
            return Tuple(idx)
        end
        return nothing
    end
    return best_seed
end

function _mapped_midwall_seed(outer_interior::BitArray{3}, origin::SVector{3, Float64}, spacing::SVector{3, Float64},
                              coarse_seed_cm::SVector{3, Float64}; search_radius_vox::Int=6)
    dims = size(outer_interior)
    ci = clamp(round(Int, (coarse_seed_cm[1] - origin[1]) / spacing[1] + 0.5), 1, dims[1])
    cj = clamp(round(Int, (coarse_seed_cm[2] - origin[2]) / spacing[2] + 0.5), 1, dims[2])
    ck = clamp(round(Int, (coarse_seed_cm[3] - origin[3]) / spacing[3] + 0.5), 1, dims[3])
    if outer_interior[ci, cj, ck]
        return (ci, cj, ck)
    end
    best = nothing
    best_d2 = typemax(Int)
    for dk in -search_radius_vox:search_radius_vox, dj in -search_radius_vox:search_radius_vox, di in -search_radius_vox:search_radius_vox
        ii = ci + di
        jj = cj + dj
        kk = ck + dk
        (1 <= ii <= dims[1] && 1 <= jj <= dims[2] && 1 <= kk <= dims[3]) || continue
        outer_interior[ii, jj, kk] || continue
        d2 = di * di + dj * dj + dk * dk
        if d2 < best_d2
            best_d2 = d2
            best = (ii, jj, kk)
        end
    end
    return best
end

# ── Main domain builder ──

function build_voxel_shell_domain_floodfill(outer_surface::XCATNurbsSurface, cavity_surfaces::Vector{XCATNurbsSurface}; coordinate_scale::Float64=0.1, voxel_spacing_cm::Float64=0.05, outer_samples::Tuple{Int, Int}=(96, 72), cavity_samples::Tuple{Int, Int}=(56, 40), dilation_radius::Int=1, tube_cavity_max_distance_cm::Float64=Inf, coarse_seed_cm::Union{Nothing, SVector{3, Float64}}=nothing)
    !isnan(tube_cavity_max_distance_cm) &&
        (isinf(tube_cavity_max_distance_cm) || tube_cavity_max_distance_cm > 0.0) ||
        error("tube_cavity_max_distance_cm must be positive or Inf")
    println("[domain] build_voxel_shell_domain_floodfill spacing=$(voxel_spacing_cm) cm")
    flush(stdout)
    outer_points_s, outer_normals_s = _surface_sample_matrices_domain(outer_surface; n_u=outer_samples[1], n_v=outer_samples[2], orient_outward=true, coordinate_scale=coordinate_scale)
    cavity_points_s = Matrix{Float64}[]
    cavity_normals_s = Matrix{Float64}[]
    for surface in cavity_surfaces
        pts, nrms = _surface_sample_matrices_domain(surface; n_u=cavity_samples[1], n_v=cavity_samples[2], orient_outward=true, coordinate_scale=coordinate_scale)
        push!(cavity_points_s, pts)
        push!(cavity_normals_s, _normalize_rows!(copy(nrms)))
    end
    all_points = copy(outer_points_s)
    for pts in cavity_points_s
        all_points = vcat(all_points, pts)
    end
    lo_t = (minimum(@view all_points[:,1]), minimum(@view all_points[:,2]), minimum(@view all_points[:,3]))
    hi_t = (maximum(@view all_points[:,1]), maximum(@view all_points[:,2]), maximum(@view all_points[:,3]))
    outer_grid = _build_point_grid(outer_points_s, lo_t, hi_t)
    cavity_grids = [_build_point_grid(pts, lo_t, hi_t) for pts in cavity_points_s]
    lo = SVector(lo_t...) .- voxel_spacing_cm
    hi = SVector(hi_t...) .+ voxel_spacing_cm
    spacing = SVector(fill(voxel_spacing_cm, 3)...)
    dims = ntuple(d -> max(1, Int(ceil((hi[d] - lo[d]) / spacing[d]))), 3)
    println("[domain] dims=$(dims) outer_pts=$(size(outer_points_s,1)) cavities=$(length(cavity_surfaces))")
    flush(stdout)
    outer_wall = _surface_wall_mask(outer_surface, lo, spacing, dims; n_u=outer_samples[1], n_v=outer_samples[2], coordinate_scale=coordinate_scale, dilation_radius=dilation_radius)
    println("[domain] outer_wall ready vox=$(count(outer_wall))")
    flush(stdout)
    outside = _flood_fill_outside(outer_wall)
    println("[domain] outside floodfill ready vox=$(count(outside))")
    flush(stdout)
    outer_interior = .!outside .& .!outer_wall
    println("[domain] outer_interior ready vox=$(count(outer_interior))")
    flush(stdout)
    seed = coarse_seed_cm === nothing ?
        _midwall_seed(outer_interior, lo, spacing, outer_points_s, outer_normals_s, outer_grid, cavity_points_s, cavity_normals_s, cavity_grids) :
        _mapped_midwall_seed(outer_interior, lo, spacing, coarse_seed_cm)
    if seed !== nothing
        outer_interior = _flood_fill_from_seed(falses(dims...), outer_interior, seed)
        println("[domain] midwall component selected seed=$(seed) vox=$(count(outer_interior))")
        flush(stdout)
    end
    cavity_union = falses(dims...)
    cavity_margin_cm = voxel_spacing_cm
    for idx in eachindex(cavity_surfaces)
        surface = cavity_surfaces[idx]
        bbox = _surface_bbox(cavity_points_s[idx], lo, spacing, dims; pad_voxels=3)
        local_lo = lo + SVector((bbox[1] - 1) * spacing[1], (bbox[3] - 1) * spacing[2], (bbox[5] - 1) * spacing[3])
        local_dims = (
            bbox[2] - bbox[1] + 1,
            bbox[4] - bbox[3] + 1,
            bbox[6] - bbox[5] + 1,
        )
        println("[domain] cavity $(idx) local_dims=$(local_dims)")
        flush(stdout)
        cwall = _surface_wall_mask(surface, local_lo, spacing, local_dims; n_u=cavity_samples[1], n_v=cavity_samples[2], coordinate_scale=coordinate_scale, dilation_radius=dilation_radius)
        cseed = _seed_from_surface_centroid(surface, local_lo, spacing, local_dims; n_u=cavity_samples[1], n_v=cavity_samples[2], coordinate_scale=coordinate_scale)
        # Auto-detect chamber vs tube: centroid of a chamber (LV, RV, LA, RA)
        # lands inside outer_interior; centroid of a tube (aorta, SVC, IVC)
        # lands outside. Tubes need a max_distance constraint to prevent SDF
        # over-subtraction far from the actual surface samples.
        global_cseed = _seed_from_surface_centroid(surface, lo, spacing, dims; n_u=cavity_samples[1], n_v=cavity_samples[2], coordinate_scale=coordinate_scale)
        gci, gcj, gck = global_cseed
        is_tube = !(1 <= gci <= dims[1] && 1 <= gcj <= dims[2] && 1 <= gck <= dims[3]) || !outer_interior[gci, gcj, gck]
        println("[domain] cavity $(idx) is_tube=$(is_tube)")
        flush(stdout)
        allowed = falses(local_dims...)
        for lk in 1:local_dims[3], lj in 1:local_dims[2], li in 1:local_dims[1]
            gi = bbox[1] + li - 1
            gj = bbox[3] + lj - 1
            gk = bbox[5] + lk - 1
            outer_interior[gi, gj, gk] || continue
            p = local_lo + SVector((li - 0.5) * spacing[1], (lj - 0.5) * spacing[2], (lk - 0.5) * spacing[3])
            _, cavity_sd, euclid_d = _nearest_surface_info(cavity_points_s[idx], cavity_normals_s[idx], cavity_grids[idx], (p[1], p[2], p[3]))
            cavity_sd <= cavity_margin_cm || continue
            # For tubes, reject voxels far from the actual surface samples
            # where the SDF extrapolation is unreliable
            is_tube && isfinite(tube_cavity_max_distance_cm) &&
                euclid_d > tube_cavity_max_distance_cm && continue
            allowed[li, lj, lk] = true
        end
        # Fallback seed: for long tubular cavity surfaces (aorta, SVC, IVC, etc.)
        # the surface centroid lands outside outer_interior, so the centroid seed
        # is not in `allowed` and flood-fill returns empty. Scan `allowed` for any
        # valid voxel and use that as the seed instead.
        ci, cj, ck = cseed
        seed_valid = (1 <= ci <= local_dims[1] && 1 <= cj <= local_dims[2] && 1 <= ck <= local_dims[3]) &&
                     allowed[ci, cj, ck] && !cwall[ci, cj, ck]
        if !seed_valid
            fallback = nothing
            for lk in 1:local_dims[3], lj in 1:local_dims[2], li in 1:local_dims[1]
                if allowed[li, lj, lk] && !cwall[li, lj, lk]
                    fallback = (li, lj, lk)
                    break
                end
            end
            if fallback === nothing
                println("[domain] cavity $(idx) has no valid interior inside outer_interior — skipping")
                flush(stdout)
                GC.gc()
                continue
            end
            cseed = fallback
            println("[domain] cavity $(idx) centroid seed invalid — fallback seed=$(cseed)")
            flush(stdout)
        end
        crec = _flood_fill_from_seed(cwall, allowed, cseed)
        println("[domain] cavity $(idx) region vox=$(count(crec))")
        flush(stdout)
        for lk in 1:local_dims[3], lj in 1:local_dims[2], li in 1:local_dims[1]
            crec[li, lj, lk] || continue
            gi = bbox[1] + li - 1
            gj = bbox[3] + lj - 1
            gk = bbox[5] + lk - 1
            cavity_union[gi, gj, gk] = true
        end
        GC.gc()
    end
    mask = outer_interior .& .!cavity_union
    println("[domain] final mask vox=$(count(mask))")
    flush(stdout)
    center = 0.5 .* (lo .+ hi)
    return VoxelShellDomain(mask, lo, spacing, center, outer_points_s, outer_normals_s, cavity_points_s, cavity_normals_s, outer_grid, cavity_grids)
end

function _sample_multipatch_surface_matrices(surfaces::AbstractVector{XCATNurbsSurface};
                                             n_u::Int, n_v::Int, orient_outward::Bool,
                                             coordinate_scale::Float64=0.1)
    isempty(surfaces) && error("Cannot sample an empty surface set")
    point_mats = Matrix{Float64}[]
    normal_mats = Matrix{Float64}[]
    for surface in surfaces
        pts, nrms = _surface_sample_matrices_domain(surface;
            n_u=n_u,
            n_v=n_v,
            orient_outward=orient_outward,
            coordinate_scale=coordinate_scale)
        push!(point_mats, pts)
        push!(normal_mats, _normalize_rows!(copy(nrms)))
    end
    return reduce(vcat, point_mats), reduce(vcat, normal_mats)
end

"""
    build_multipatch_voxel_domain_floodfill(outer_surfaces; ...)

Build a solid voxel domain from several NURBS patches that together describe
one closed anatomical object, such as an XCAT skeletal muscle or limb surface.
This is the non-heart equivalent of `build_voxel_shell_domain_floodfill`: it
marks every patch into one wall mask and flood-fills from the volume boundary.
"""
function build_multipatch_voxel_domain_floodfill(outer_surfaces::AbstractVector{XCATNurbsSurface};
        coordinate_scale::Float64=0.1,
        voxel_spacing_cm::Float64=0.20,
        outer_samples::Tuple{Int, Int}=(40, 40),
        dilation_radius::Int=1,
        coarse_seed_cm::Union{Nothing, SVector{3, Float64}}=nothing)

    isempty(outer_surfaces) && error("At least one outer surface patch is required")
    println("[domain] build_multipatch_voxel_domain_floodfill patches=$(length(outer_surfaces)) spacing=$(voxel_spacing_cm) cm")
    flush(stdout)

    outer_points_s, outer_normals_s = _sample_multipatch_surface_matrices(outer_surfaces;
        n_u=outer_samples[1],
        n_v=outer_samples[2],
        orient_outward=true,
        coordinate_scale=coordinate_scale)

    lo_t = (minimum(@view outer_points_s[:,1]), minimum(@view outer_points_s[:,2]), minimum(@view outer_points_s[:,3]))
    hi_t = (maximum(@view outer_points_s[:,1]), maximum(@view outer_points_s[:,2]), maximum(@view outer_points_s[:,3]))
    outer_grid = _build_point_grid(outer_points_s, lo_t, hi_t)
    lo = SVector(lo_t...) .- voxel_spacing_cm
    hi = SVector(hi_t...) .+ voxel_spacing_cm
    spacing = SVector(fill(voxel_spacing_cm, 3)...)
    dims = ntuple(d -> max(1, Int(ceil((hi[d] - lo[d]) / spacing[d]))), 3)
    println("[domain] dims=$(dims) sampled_outer_pts=$(size(outer_points_s, 1))")
    flush(stdout)

    outer_wall = falses(dims...)
    for surface in outer_surfaces
        _mark_surface_wall!(outer_wall, surface, lo, spacing, dims;
            n_u=outer_samples[1],
            n_v=outer_samples[2],
            coordinate_scale=coordinate_scale)
    end
    outer_wall = _dilate_mask(outer_wall, dilation_radius)
    println("[domain] multipatch wall ready vox=$(count(outer_wall))")
    flush(stdout)

    outside = _flood_fill_outside(outer_wall)
    mask = .!outside .& .!outer_wall
    println("[domain] multipatch interior vox=$(count(mask))")
    flush(stdout)

    if coarse_seed_cm !== nothing
        seed = _mapped_midwall_seed(mask, lo, spacing, coarse_seed_cm)
        if seed !== nothing
            mask = _flood_fill_from_seed(falses(dims...), mask, seed)
            println("[domain] selected connected component seed=$(seed) vox=$(count(mask))")
            flush(stdout)
        end
    end

    center = 0.5 .* (lo .+ hi)
    return VoxelShellDomain(mask, lo, spacing, center, outer_points_s, outer_normals_s,
        Matrix{Float64}[], Matrix{Float64}[], outer_grid, PointCloudGrid[])
end
