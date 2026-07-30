"""
GPU-first prospective voxel-domain screening.

CUDA has authority only for conservative positive certificates: it checks a
closed-segment voxel supercover, which is a superset of the positive-length
cells visited by `_segment_stays_in_voxel_domain`. Every row not positively
certified is rechecked by that exact CPU predicate. Consequently the returned
`valid` vector has the same meaning as the existing construction predicate;
the GPU can reduce work but cannot relax the anatomical domain.
"""

@inline function _point_aabb_distance2(
        point::SVector{3, Float64},
        lower::SVector{3, Float64}, upper::SVector{3, Float64})
    distance2 = 0.0
    @inbounds for axis in 1:3
        delta = point[axis] < lower[axis] ? lower[axis] - point[axis] :
            point[axis] > upper[axis] ? point[axis] - upper[axis] : 0.0
        distance2 += delta * delta
    end
    return distance2
end

"""
Exact piecewise-quadratic Float64 distance between a closed segment and a
closed axis-aligned box.

Each coordinate changes its point-to-interval formula only where the segment
crosses one of the two box planes. Those at most six parameters partition
`[0,1]` into intervals on which squared distance is one quadratic. Evaluating
its clamped stationary point on every interval is therefore complete and does
not depend on geometric sampling.
"""
function _segment_aabb_distance2(
        start::SVector{3, Float64}, stop::SVector{3, Float64},
        lower::SVector{3, Float64}, upper::SVector{3, Float64})
    all(lower .<= upper) || error("segment/AABB bounds are inverted")
    direction = stop - start
    breaks = MVector{8, Float64}(undef)
    break_count = 2
    breaks[1] = 0.0
    breaks[2] = 1.0
    @inbounds for axis in 1:3
        direction[axis] == 0.0 && continue
        for plane in (lower[axis], upper[axis])
            parameter = (plane - start[axis]) / direction[axis]
            if 0.0 < parameter < 1.0
                break_count += 1
                breaks[break_count] = parameter
            end
        end
    end
    @inbounds for position in 2:break_count
        value = breaks[position]
        insertion = position
        while insertion > 1 && value < breaks[insertion - 1]
            breaks[insertion] = breaks[insertion - 1]
            insertion -= 1
        end
        breaks[insertion] = value
    end
    best_distance2 = min(
        _point_aabb_distance2(start, lower, upper),
        _point_aabb_distance2(stop, lower, upper))
    @inbounds for interval in 1:(break_count - 1)
        interval_lower = breaks[interval]
        interval_upper = breaks[interval + 1]
        interval_upper >= interval_lower || error(
            "segment/AABB parameter partition is not monotone")
        midpoint = 0.5 * (interval_lower + interval_upper)
        quadratic = 0.0
        linear = 0.0
        for axis in 1:3
            midpoint_coordinate = start[axis] +
                midpoint * direction[axis]
            offset = if midpoint_coordinate < lower[axis]
                start[axis] - lower[axis]
            elseif midpoint_coordinate > upper[axis]
                start[axis] - upper[axis]
            else
                continue
            end
            quadratic += direction[axis]^2
            linear += direction[axis] * offset
        end
        parameter = quadratic > 0.0 ?
            clamp(-linear / quadratic, interval_lower, interval_upper) :
            interval_lower
        point = start + parameter * direction
        best_distance2 = min(best_distance2,
            _point_aabb_distance2(point, lower, upper))
    end
    return best_distance2
end

@inline function _capsule_clear_of_voxel(
        domain::VoxelShellDomain,
        start::SVector{3, Float64}, stop::SVector{3, Float64},
        radius_cm::Float64, i::Int, j::Int, k::Int)
    domain.mask[i, j, k] && return true
    lower = domain.origin_cm + SVector{3, Float64}(
        (i - 1) * domain.spacing_cm[1],
        (j - 1) * domain.spacing_cm[2],
        (k - 1) * domain.spacing_cm[3])
    upper = lower + domain.spacing_cm
    distance2 = _segment_aabb_distance2(start, stop, lower, upper)
    radius2 = radius_cm^2
    scale2 = max(
        radius2, sum(abs2, stop - start), sum(abs2, domain.spacing_cm),
        maximum(abs2, start), maximum(abs2, stop), 1.0)
    roundoff2 = 4096eps(Float64) * scale2
    # Equality is deliberately not used as clearance. It is a zero-margin
    # contact with the complement and cannot be distinguished robustly after
    # world-to-voxel arithmetic. This is a fail-closed numerical rule, not an
    # added biological clearance distance.
    return distance2 > radius2 + roundoff2
end

function _capsule_neighborhood_is_clear(
        domain::VoxelShellDomain,
        start::SVector{3, Float64}, stop::SVector{3, Float64},
        radius_cm::Float64, cell_x::Int, cell_y::Int, cell_z::Int,
        padding_x::Int, padding_y::Int, padding_z::Int)
    dims = size(domain.mask)
    for k in max(1, cell_z - padding_z):min(dims[3], cell_z + padding_z),
            j in max(1, cell_y - padding_y):min(dims[2], cell_y + padding_y),
            i in max(1, cell_x - padding_x):min(dims[1], cell_x + padding_x)
        _capsule_clear_of_voxel(
            domain, start, stop, radius_cm, i, j, k) || return false
    end
    return true
end

"""
Return true only if the complete closed radius-`r` capsule around a segment is
contained in the union of legal closed voxel cubes.

The centerline DDA supplies a chain of cells whose closures cover the segment.
For every such cell, the algorithm examines every voxel within
`ceil(r/h_axis)+1` indices. Any illegal voxel box closer than `r` to the
segment must occur in one of those neighborhoods. Segment--box distance is
then minimized exactly over its piecewise-quadratic parameter intervals.
Thus this checks the swept lumen, rather than eroding the mask or sampling the
capsule surface.
"""
function _capsule_stays_in_voxel_domain(
        domain::VoxelShellDomain,
        start_cm::SVector{3, Float64}, stop_cm::SVector{3, Float64},
        radius_cm::Float64)
    isfinite(radius_cm) && radius_cm >= 0.0 || error(
        "voxel-domain capsule radius must be finite and nonnegative")
    radius_cm == 0.0 && return _segment_stays_in_voxel_domain(
        domain, start_cm, stop_cm)
    _segment_stays_in_voxel_domain(domain, start_cm, stop_cm) || return false
    dims = size(domain.mask)
    domain_lower = domain.origin_cm
    domain_upper = domain.origin_cm +
        SVector{3, Float64}(dims) .* domain.spacing_cm
    @inbounds for axis in 1:3
        min(start_cm[axis], stop_cm[axis]) - radius_cm >=
            domain_lower[axis] || return false
        max(start_cm[axis], stop_cm[axis]) + radius_cm <=
            domain_upper[axis] || return false
    end

    start = (start_cm - domain.origin_cm) ./ domain.spacing_cm
    stop = (stop_cm - domain.origin_cm) ./ domain.spacing_cm
    delta = stop - start
    cell_x = clamp(floor(Int, start[1]) + 1, 1, dims[1])
    cell_y = clamp(floor(Int, start[2]) + 1, 1, dims[2])
    cell_z = clamp(floor(Int, start[3]) + 1, 1, dims[3])
    final_x = clamp(floor(Int, stop[1]) + 1, 1, dims[1])
    final_y = clamp(floor(Int, stop[2]) + 1, 1, dims[2])
    final_z = clamp(floor(Int, stop[3]) + 1, 1, dims[3])
    padding_x = ceil(Int, radius_cm / domain.spacing_cm[1]) + 1
    padding_y = ceil(Int, radius_cm / domain.spacing_cm[2]) + 1
    padding_z = ceil(Int, radius_cm / domain.spacing_cm[3]) + 1
    _capsule_neighborhood_is_clear(
        domain, start_cm, stop_cm, radius_cm,
        cell_x, cell_y, cell_z, padding_x, padding_y, padding_z) ||
        return false
    all(iszero, delta) && return true

    step_x = delta[1] > 0.0 ? 1 : delta[1] < 0.0 ? -1 : 0
    step_y = delta[2] > 0.0 ? 1 : delta[2] < 0.0 ? -1 : 0
    step_z = delta[3] > 0.0 ? 1 : delta[3] < 0.0 ? -1 : 0
    t_delta_x = step_x == 0 ? Inf : 1.0 / abs(delta[1])
    t_delta_y = step_y == 0 ? Inf : 1.0 / abs(delta[2])
    t_delta_z = step_z == 0 ? Inf : 1.0 / abs(delta[3])
    t_max_x = step_x > 0 ? (cell_x - start[1]) / delta[1] :
        step_x < 0 ? (cell_x - 1 - start[1]) / delta[1] : Inf
    t_max_y = step_y > 0 ? (cell_y - start[2]) / delta[2] :
        step_y < 0 ? (cell_y - 1 - start[2]) / delta[2] : Inf
    t_max_z = step_z > 0 ? (cell_z - start[3]) / delta[3] :
        step_z < 0 ? (cell_z - 1 - start[3]) / delta[3] : Inf
    t_max_x = max(t_max_x, 0.0)
    t_max_y = max(t_max_y, 0.0)
    t_max_z = max(t_max_z, 0.0)
    coordinate_scale_vox = max(
        maximum(abs, start), maximum(abs, stop), 1.0)
    spatial_tolerance_vox = 512eps(coordinate_scale_vox)
    maximum_delta_vox = maximum(abs, delta)
    parameter_tolerance = spatial_tolerance_vox /
        max(maximum_delta_vox, spatial_tolerance_vox)
    maximum_steps = abs(final_x - cell_x) + abs(final_y - cell_y) +
        abs(final_z - cell_z) + 3
    steps = 0
    while cell_x != final_x || cell_y != final_y || cell_z != final_z
        steps += 1
        steps <= maximum_steps || error(
            "capsule voxel traversal exceeded its exact step bound")
        crossing = min(t_max_x, t_max_y, t_max_z)
        isfinite(crossing) && crossing <= 1.0 + parameter_tolerance ||
            return false
        if abs(t_max_x - crossing) <= parameter_tolerance
            cell_x += step_x
            t_max_x += t_delta_x
        end
        if abs(t_max_y - crossing) <= parameter_tolerance
            cell_y += step_y
            t_max_y += t_delta_y
        end
        if abs(t_max_z - crossing) <= parameter_tolerance
            cell_z += step_z
            t_max_z += t_delta_z
        end
        1 <= cell_x <= dims[1] && 1 <= cell_y <= dims[2] &&
            1 <= cell_z <= dims[3] || return false
        _capsule_neighborhood_is_clear(
            domain, start_cm, stop_cm, radius_cm,
            cell_x, cell_y, cell_z,
            padding_x, padding_y, padding_z) || return false
    end
    return true
end

"""
    _certified_gpu_segment_domain_screen(domain, starts_cm, stops_cm; ...)

Return exact prospective centerline-containment decisions for an `N × 3`
batch. A CUDA supercover certificate is sufficient for acceptance. All other
rows, including mask-boundary contacts and numerical ambiguity, are resolved
by the allocation-free CPU voxel DDA.

`verify_gpu_certificates=true` independently evaluates every GPU-certified
row on the CPU and is intended for backend validation and release audits.
"""
function _certified_gpu_segment_domain_screen(
        domain::VoxelShellDomain,
        starts_cm::Matrix{Float64},
        stops_cm::Matrix{Float64};
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        gpu_batch_size::Int=1_000_000,
        verify_gpu_certificates::Bool=false)
    segment_count = size(starts_cm, 1)
    size(starts_cm, 2) == 3 && size(stops_cm) == size(starts_cm) ||
        error("prospective domain-screen coordinates must be N by 3")
    all(isfinite, starts_cm) && all(isfinite, stops_cm) || error(
        "prospective domain-screen coordinates must be finite")
    gpu_device_count == 1 || error(
        "prospective domain screening requires exactly one visible GPU")
    gpu_batch_size >= 1 || error(
        "prospective domain-screen GPU batch size must be positive")
    _require_gpu_backend(use_gpu)

    # BitVector writes are word-packed and cannot safely be performed by
    # independent CPU threads. Keep one byte per row during certification and
    # pack only after every worker has completed.
    valid_bytes = zeros(UInt8, segment_count)
    certificate_status = if use_gpu && segment_count > 0
        result = _gpu_segments_in_voxel_domain_supercover(
            domain, starts_cm, stops_cm; batch_size=gpu_batch_size)
        length(result.status) == segment_count || error(
            "GPU voxel-domain screen returned the wrong status count")
        all(status -> status == UInt8(1) || status == UInt8(2),
            result.status) || error(
            "GPU voxel-domain screen returned an unknown certificate status")
        result
    else
        (status=fill(UInt8(2), segment_count), backend=:cpu_exact_dda)
    end

    cpu_recheck = certificate_status.status .!= UInt8(1)
    Threads.@threads for segment in 1:segment_count
        if cpu_recheck[segment]
            @inbounds begin
                a = SVector{3, Float64}(
                    starts_cm[segment, 1], starts_cm[segment, 2],
                    starts_cm[segment, 3])
                b = SVector{3, Float64}(
                    stops_cm[segment, 1], stops_cm[segment, 2],
                    stops_cm[segment, 3])
                valid_bytes[segment] =
                    _segment_stays_in_voxel_domain(domain, a, b) ?
                    UInt8(1) : UInt8(0)
            end
        else
            valid_bytes[segment] = UInt8(1)
        end
    end

    verification_count = 0
    if verify_gpu_certificates
        certified_rows = findall(==(UInt8(1)), certificate_status.status)
        verification_failures = Threads.Atomic{Int}(0)
        Threads.@threads for position in eachindex(certified_rows)
            segment = certified_rows[position]
            @inbounds begin
                a = SVector{3, Float64}(
                    starts_cm[segment, 1], starts_cm[segment, 2],
                    starts_cm[segment, 3])
                b = SVector{3, Float64}(
                    stops_cm[segment, 1], stops_cm[segment, 2],
                    stops_cm[segment, 3])
                _segment_stays_in_voxel_domain(domain, a, b) ||
                    Threads.atomic_add!(verification_failures, 1)
            end
        end
        verification_count = length(certified_rows)
        verification_failures[] == 0 || error(
            "GPU voxel-supercover produced " *
            "$(verification_failures[]) false-positive certificate(s)")
    end

    valid = BitVector(valid_bytes .== UInt8(1))
    gpu_certified_valid = count(==(UInt8(1)), certificate_status.status)
    cpu_rechecks = count(cpu_recheck)
    return (
        valid=valid,
        requires_constrained_fallback=.!valid,
        audit=(
            valid=true,
            scope=:exact_voxel_domain_containment,
            segment_count=segment_count,
            backend=Symbol(certificate_status.backend),
            gpu_certified_valid=gpu_certified_valid,
            cpu_rechecks=cpu_rechecks,
            accepted_segments=count(valid),
            rejected_segments=segment_count - count(valid),
            gpu_certificate_verifications=verification_count,
            conservative_certificate=:closed_segment_voxel_supercover,
            cpu_authority=:allocation_free_exact_voxel_dda,
        ),
    )
end

"""
    _certified_gpu_capsule_domain_screen(domain, starts, stops, radii; ...)

Return finite-radius lumen-containment decisions for an `N × 3` batch. CUDA
may positively certify a row only after checking every nearby illegal voxel
box. Every other row is decided by `_capsule_stays_in_voxel_domain`, whose
segment--box minimization is independent of geometric sampling.
"""
function _certified_gpu_capsule_domain_screen(
        domain::VoxelShellDomain,
        starts_cm::Matrix{Float64}, stops_cm::Matrix{Float64},
        radii_cm::Vector{Float64};
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        gpu_batch_size::Int=1_000_000,
        verify_gpu_certificates::Bool=false)
    segment_count = size(starts_cm, 1)
    size(starts_cm, 2) == 3 && size(stops_cm) == size(starts_cm) ||
        error("prospective capsule-domain coordinates must be N by 3")
    length(radii_cm) == segment_count || error(
        "prospective capsule-domain radii must match segment count")
    all(isfinite, starts_cm) && all(isfinite, stops_cm) || error(
        "prospective capsule-domain coordinates must be finite")
    all(radius -> isfinite(radius) && radius > 0.0, radii_cm) || error(
        "prospective capsule-domain radii must be finite and positive")
    gpu_device_count == 1 || error(
        "prospective capsule-domain screening requires one visible GPU")
    gpu_batch_size >= 1 || error(
        "prospective capsule-domain GPU batch size must be positive")
    _require_gpu_backend(use_gpu)

    certificate_status = if use_gpu && segment_count > 0
        result = _gpu_capsules_in_voxel_domain(
            domain, starts_cm, stops_cm, radii_cm;
            batch_size=gpu_batch_size)
        length(result.status) == segment_count || error(
            "GPU capsule-domain screen returned the wrong status count")
        all(status -> status == UInt8(1) || status == UInt8(2),
            result.status) || error(
            "GPU capsule-domain screen returned an unknown status")
        result
    else
        (status=fill(UInt8(2), segment_count),
         backend=:cpu_exact_segment_voxel_box_distance)
    end
    cpu_recheck = certificate_status.status .!= UInt8(1)
    valid_bytes = zeros(UInt8, segment_count)
    Threads.@threads for segment in 1:segment_count
        if cpu_recheck[segment]
            @inbounds begin
                start = SVector{3, Float64}(
                    starts_cm[segment, 1], starts_cm[segment, 2],
                    starts_cm[segment, 3])
                stop = SVector{3, Float64}(
                    stops_cm[segment, 1], stops_cm[segment, 2],
                    stops_cm[segment, 3])
                valid_bytes[segment] = _capsule_stays_in_voxel_domain(
                    domain, start, stop, radii_cm[segment]) ?
                    UInt8(1) : UInt8(0)
            end
        else
            valid_bytes[segment] = UInt8(1)
        end
    end

    verification_count = 0
    if verify_gpu_certificates
        certified_rows = findall(==(UInt8(1)), certificate_status.status)
        verification_failures = Threads.Atomic{Int}(0)
        Threads.@threads for position in eachindex(certified_rows)
            segment = certified_rows[position]
            @inbounds begin
                start = SVector{3, Float64}(
                    starts_cm[segment, 1], starts_cm[segment, 2],
                    starts_cm[segment, 3])
                stop = SVector{3, Float64}(
                    stops_cm[segment, 1], stops_cm[segment, 2],
                    stops_cm[segment, 3])
                _capsule_stays_in_voxel_domain(
                    domain, start, stop, radii_cm[segment]) ||
                    Threads.atomic_add!(verification_failures, 1)
            end
        end
        verification_count = length(certified_rows)
        verification_failures[] == 0 || error(
            "GPU capsule-domain screen produced " *
            "$(verification_failures[]) false-positive certificate(s)")
    end

    valid = BitVector(valid_bytes .== UInt8(1))
    gpu_certified_valid = count(==(UInt8(1)), certificate_status.status)
    return (
        valid=valid,
        requires_constrained_fallback=.!valid,
        audit=(
            valid=true,
            scope=:exact_finite_radius_voxel_domain_containment,
            segment_count=segment_count,
            backend=Symbol(certificate_status.backend),
            gpu_certified_valid=gpu_certified_valid,
            cpu_rechecks=count(cpu_recheck),
            accepted_segments=count(valid),
            rejected_segments=segment_count - count(valid),
            gpu_certificate_verifications=verification_count,
            conservative_certificate=
                :dda_neighborhood_illegal_voxel_box_clearance,
            cpu_authority=:piecewise_quadratic_segment_aabb_distance,
            zero_margin_boundary_contact_accepted=false,
        ),
    )
end
