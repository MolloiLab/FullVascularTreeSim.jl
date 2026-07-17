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
Used to clip vertex placement during subdivision so branches don't leak
outside the myocardial shell.
"""
function point_in_domain(domain::VoxelShellDomain, pt)
    i = floor(Int, (pt[1] - domain.origin_cm[1]) / domain.spacing_cm[1]) + 1
    j = floor(Int, (pt[2] - domain.origin_cm[2]) / domain.spacing_cm[2]) + 1
    k = floor(Int, (pt[3] - domain.origin_cm[3]) / domain.spacing_cm[3]) + 1
    dims = size(domain.mask)
    (1 <= i <= dims[1] && 1 <= j <= dims[2] && 1 <= k <= dims[3]) || return false
    return domain.mask[i, j, k]
end

function shell_distance_components(domain::VoxelShellDomain, point)
    _, outer_sd = _nearest_surface_info(domain.outer_surface_points, domain.outer_surface_normals, domain.outer_query_grid, point)
    nearest_cavity_sd = Inf
    for i in eachindex(domain.cavity_surface_points)
        _, cavity_sd = _nearest_surface_info(domain.cavity_surface_points[i], domain.cavity_surface_normals[i], domain.cavity_query_grids[i], point)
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
    foreground = Vector{UInt32}(undef, count(mask))
    idx = 0
    lin = UInt32(0)
    for k in axes(mask, 3), j in axes(mask, 2), i in axes(mask, 1)
        lin += UInt32(1)
        mask[i, j, k] || continue
        idx += 1
        foreground[idx] = lin
    end
    idx == length(foreground) || resize!(foreground, idx)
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

function _sample_domain_points_bcc(domain::VoxelShellDomain, n::Int,
                                   foreground::Vector{UInt32})
    bounds = _mask_foreground_bounds(domain.mask)
    lattice_spacing_cm, base_count, ideal_spacing_cm =
        _bcc_spacing_at_or_below_count(domain, n, bounds)
    deficit = n - base_count
    if base_count == 0 || deficit > length(foreground)
        @warn "BCC exact-count completion is not supported for this sparse request; using systematic quadrature" n base_count foreground_voxels=length(foreground)
        return sample_domain_points(domain, n; method=:deterministic)
    end

    points = Matrix{Float64}(undef, n, 3)
    _fill_bcc_lattice_points!(points, domain, lattice_spacing_cm, bounds, base_count)
    if deficit > 0
        dims = size(domain.mask)
        scores = Vector{Float64}(undef, length(foreground))
        lo, hi = _bcc_physical_bounds(domain, bounds)
        max_extent_cm = maximum(hi[d] - lo[d] for d in 1:3)
        max_ring = ceil(Int, max_extent_cm / lattice_spacing_cm) + 2
        Threads.@threads for position in eachindex(foreground)
            idx0 = Int(foreground[position]) - 1
            i, j, k = _linear_index_to_subscripts(idx0, dims)
            point = voxel_center_cm(domain, i, j, k)
            scores[position] = _nearest_retained_bcc_distance2(
                domain, point, lattice_spacing_cm, max_ring)
        end
        selected = partialsortperm(scores, 1:deficit; rev=true)
        sort!(selected; by=position -> foreground[position])
        @inbounds for (offset, position) in enumerate(selected)
            idx0 = Int(foreground[position]) - 1
            i, j, k = _linear_index_to_subscripts(idx0, dims)
            point = voxel_center_cm(domain, i, j, k)
            row = base_count + offset
            points[row, 1] = point[1]
            points[row, 2] = point[2]
            points[row, 3] = point[3]
        end
        min_score = minimum(scores[position] for position in selected)
        max_score = maximum(scores[position] for position in selected)
        println("[sampling-bcc] requested=$n base=$base_count supplements=$deficit " *
            "spacing_mm=$(round(10lattice_spacing_cm; digits=6)) " *
            "ideal_spacing_mm=$(round(10ideal_spacing_cm; digits=6)) " *
            "supplement_distance_mm=$(round(10sqrt(min_score); digits=6)):$(round(10sqrt(max_score); digits=6))")
    else
        println("[sampling-bcc] requested=$n base=$base_count supplements=0 " *
            "spacing_mm=$(round(10lattice_spacing_cm; digits=6)) " *
            "ideal_spacing_mm=$(round(10ideal_spacing_cm; digits=6))")
    end
    flush(stdout)
    return points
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
lattice, whose Voronoi cells are truncated octahedra, and fills a small clipped
boundary-count deficit at the farthest retained foreground voxel centers.
"""
function sample_domain_points(domain::VoxelShellDomain, n::Int; method=:deterministic, rng_seed::Int=42)
    n >= 0 || error("sample count must be nonnegative")
    n == 0 && return Matrix{Float64}(undef, 0, 3)
    foreground = _mask_foreground_indices(domain.mask)
    m = length(foreground)
    m > 0 || error("Cannot sample from an empty domain mask")
    mode = _domain_sampling_method(method)
    dims = size(domain.mask)
    mode == :bcc && return _sample_domain_points_bcc(domain, n, foreground)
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
    return pts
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

function _midwall_seed(outer_interior::BitArray{3}, origin::SVector{3, Float64}, spacing::SVector{3, Float64},
                       outer_points::Matrix{Float64}, outer_normals::Matrix{Float64}, outer_grid::PointCloudGrid,
                       cavity_points::Vector{Matrix{Float64}}, cavity_normals::Vector{Matrix{Float64}}, cavity_grids::Vector{PointCloudGrid})
    dims = size(outer_interior)
    best_seed = nothing
    best_cost = Inf
    for k in 1:dims[3], j in 1:dims[2], i in 1:dims[1]
        outer_interior[i, j, k] || continue
        p = origin + SVector((i - 0.5) * spacing[1], (j - 0.5) * spacing[2], (k - 0.5) * spacing[3])
        _, outer_sd = _nearest_surface_info(outer_points, outer_normals, outer_grid, (p[1], p[2], p[3]))
        outer_sd <= 0.0 || continue
        nearest_cavity_sd = Inf
        for idx in eachindex(cavity_points)
            _, cavity_sd = _nearest_surface_info(cavity_points[idx], cavity_normals[idx], cavity_grids[idx], (p[1], p[2], p[3]))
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
