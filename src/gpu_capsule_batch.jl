"""
GPU-built sparse finite-radius conflict batches.

The routine in this file is deliberately restricted to nonincident straight
segments. Edges sharing a topological vertex form one connected lumen and need
the separate angle/arclength predicate in `_audit_incident_segment_clearance`.
All other capsule intersections are ordinary exclusion conflicts.
"""

@inline function _matrix_segment_point(
        points_cm::Matrix{Float64}, segment::Int)
    return SVector{3, Float64}(
        points_cm[segment, 1], points_cm[segment, 2],
        points_cm[segment, 3])
end

@inline function _segments_share_vertex(
        first::Int, second::Int,
        start_vertices::Vector{Int32}, end_vertices::Vector{Int32})
    first_start = start_vertices[first]
    first_end = end_vertices[first]
    second_start = start_vertices[second]
    second_end = end_vertices[second]
    return first_start == second_start || first_start == second_end ||
        first_end == second_start || first_end == second_end
end

function _segment_capsule_bounds(
        starts_cm::Matrix{Float64}, stops_cm::Matrix{Float64},
        radii_cm::Vector{Float64})
    segment_count = length(radii_cm)
    lower = Matrix{Float64}(undef, segment_count, 3)
    upper = similar(lower)
    Threads.@threads for segment in 1:segment_count
        @inbounds for axis in 1:3
            lower[segment, axis] = min(
                starts_cm[segment, axis], stops_cm[segment, axis]) -
                radii_cm[segment]
            upper[segment, axis] = max(
                starts_cm[segment, axis], stops_cm[segment, axis]) +
                radii_cm[segment]
        end
    end
    return lower, upper
end

function _cpu_nonincident_segment_conflict_pairs(
        starts_cm::Matrix{Float64}, stops_cm::Matrix{Float64},
        radii_cm::Vector{Float64},
        start_vertices::Vector{Int32}, end_vertices::Vector{Int32};
        relative_tolerance::Float64=1.0e-9)
    segment_count = length(radii_cm)
    segment_count <= 1 && return Tuple{Int32, Int32}[]
    lower, upper = _segment_capsule_bounds(
        starts_cm, stops_cm, radii_cm)
    order = sort!(collect(1:segment_count); by=segment ->
        (lower[segment, 1], segment))
    conflicts = Tuple{Int32, Int32}[]
    for first_position in 1:(segment_count - 1)
        first = order[first_position]
        for second_position in (first_position + 1):segment_count
            second = order[second_position]
            lower[second, 1] > upper[first, 1] && break
            (lower[second, 2] > upper[first, 2] ||
             lower[first, 2] > upper[second, 2] ||
             lower[second, 3] > upper[first, 3] ||
             lower[first, 3] > upper[second, 3]) && continue
            _segments_share_vertex(first, second,
                start_vertices, end_vertices) && continue
            clearance_cm = (radii_cm[first] + radii_cm[second]) *
                (1.0 - relative_tolerance)
            distance_cm = _distance_segment_segment_cm(
                _matrix_segment_point(starts_cm, first),
                _matrix_segment_point(stops_cm, first),
                _matrix_segment_point(starts_cm, second),
                _matrix_segment_point(stops_cm, second))
            distance_cm < clearance_cm || continue
            ordered_first, ordered_second = minmax(first, second)
            push!(conflicts,
                (Int32(ordered_first), Int32(ordered_second)))
        end
    end
    sort!(conflicts; by=pair -> (pair[2], pair[1]))
    unique!(conflicts)
    return conflicts
end

@inline function _bipartite_segments_share_vertex(
        candidate::Int, obstacle::Int,
        candidate_start_vertices::Vector{Int32},
        candidate_end_vertices::Vector{Int32},
        obstacle_start_vertices::Vector{Int32},
        obstacle_end_vertices::Vector{Int32})
    candidate_start = candidate_start_vertices[candidate]
    candidate_end = candidate_end_vertices[candidate]
    obstacle_start = obstacle_start_vertices[obstacle]
    obstacle_end = obstacle_end_vertices[obstacle]
    return candidate_start == obstacle_start ||
        candidate_start == obstacle_end ||
        candidate_end == obstacle_start ||
        candidate_end == obstacle_end
end

function _cpu_bipartite_nonincident_segment_conflict_pairs(
        candidate_starts_cm::Matrix{Float64},
        candidate_stops_cm::Matrix{Float64},
        candidate_radii_cm::Vector{Float64},
        candidate_start_vertices::Vector{Int32},
        candidate_end_vertices::Vector{Int32},
        obstacle_starts_cm::Matrix{Float64},
        obstacle_stops_cm::Matrix{Float64},
        obstacle_radii_cm::Vector{Float64},
        obstacle_start_vertices::Vector{Int32},
        obstacle_end_vertices::Vector{Int32};
        relative_tolerance::Float64=1.0e-9)
    candidate_count = length(candidate_radii_cm)
    obstacle_count = length(obstacle_radii_cm)
    (candidate_count == 0 || obstacle_count == 0) &&
        return Tuple{Int32, Int32}[]
    candidate_lower, candidate_upper = _segment_capsule_bounds(
        candidate_starts_cm, candidate_stops_cm, candidate_radii_cm)
    obstacle_lower, obstacle_upper = _segment_capsule_bounds(
        obstacle_starts_cm, obstacle_stops_cm, obstacle_radii_cm)
    events = Tuple{Float64, UInt8, Int}[]
    sizehint!(events, candidate_count + obstacle_count)
    append!(events, ((candidate_lower[index, 1], UInt8(0), index)
        for index in 1:candidate_count))
    append!(events, ((obstacle_lower[index, 1], UInt8(1), index)
        for index in 1:obstacle_count))
    sort!(events; by=identity)
    active_candidates = Int[]
    active_obstacles = Int[]
    conflicts = Tuple{Int32, Int32}[]

    function test_pair(candidate::Int, obstacle::Int)
        _bipartite_segments_share_vertex(
            candidate, obstacle,
            candidate_start_vertices, candidate_end_vertices,
            obstacle_start_vertices, obstacle_end_vertices) && return
        (candidate_lower[candidate, 2] > obstacle_upper[obstacle, 2] ||
         obstacle_lower[obstacle, 2] > candidate_upper[candidate, 2] ||
         candidate_lower[candidate, 3] > obstacle_upper[obstacle, 3] ||
         obstacle_lower[obstacle, 3] > candidate_upper[candidate, 3]) && return
        clearance_cm = (candidate_radii_cm[candidate] +
            obstacle_radii_cm[obstacle]) * (1.0 - relative_tolerance)
        distance_cm = _distance_segment_segment_cm(
            _matrix_segment_point(candidate_starts_cm, candidate),
            _matrix_segment_point(candidate_stops_cm, candidate),
            _matrix_segment_point(obstacle_starts_cm, obstacle),
            _matrix_segment_point(obstacle_stops_cm, obstacle))
        distance_cm < clearance_cm && push!(conflicts,
            (Int32(candidate), Int32(obstacle)))
        return
    end

    for (lower_x, partition, index) in events
        filter!(candidate -> candidate_upper[candidate, 1] >= lower_x,
            active_candidates)
        filter!(obstacle -> obstacle_upper[obstacle, 1] >= lower_x,
            active_obstacles)
        if partition == UInt8(0)
            for obstacle in active_obstacles
                test_pair(index, obstacle)
            end
            push!(active_candidates, index)
        else
            for candidate in active_candidates
                test_pair(candidate, index)
            end
            push!(active_obstacles, index)
        end
    end
    sort!(conflicts)
    unique!(conflicts)
    return conflicts
end

function _capsule_grid_contract(
        starts_cm::Matrix{Float64}, stops_cm::Matrix{Float64},
        radii_cm::Vector{Float64}, grid_cell_size_cm::Float64;
        absolute_inflation_cm::Float64)
    isfinite(grid_cell_size_cm) && grid_cell_size_cm > 0.0 || error(
        "capsule grid cell size must be finite and positive")
    segment_count = length(radii_cm)
    segment_count >= 1 || error(
        "capsule grid contract requires at least one segment")
    lo = MVector{3, Float64}(Inf, Inf, Inf)
    hi = MVector{3, Float64}(-Inf, -Inf, -Inf)
    for segment in 1:segment_count
        padding = radii_cm[segment] + absolute_inflation_cm
        @inbounds for axis in 1:3
            lo[axis] = min(lo[axis],
                min(starts_cm[segment, axis], stops_cm[segment, axis]) -
                padding)
            hi[axis] = max(hi[axis],
                max(starts_cm[segment, axis], stops_cm[segment, axis]) +
                padding)
        end
    end
    origin = SVector{3, Float64}(ntuple(axis ->
        floor(lo[axis] / grid_cell_size_cm) * grid_cell_size_cm -
            grid_cell_size_cm, 3))
    dims = ntuple(axis ->
        ceil(Int, (hi[axis] - origin[axis]) / grid_cell_size_cm) + 1, 3)
    all(>(0), dims) || error("capsule grid dimensions must be positive")
    cell_count = prod(Int64.(dims))
    cell_count <= typemax(Int32) || error(
        "capsule grid exceeds Int32 cell indexing")
    return (
        origin_cm=origin,
        dims=Int32.(dims),
        cell_count=cell_count,
        cell_size_cm=grid_cell_size_cm,
    )
end

"""
    _certified_gpu_nonincident_segment_conflicts(...)

Find every exact finite-radius conflict between straight segments that do not
share a topology vertex. CUDA constructs and screens the sparse grid entirely
on device. Device positives are advisory and receive exact CPU revalidation;
the radius-inflated cell cover makes device negatives conservative.

The result intentionally says nothing about incident edges. Call
`_audit_incident_segment_clearance` for their connected-lumen angle/arclength
condition before committing a level.
"""
function _certified_gpu_nonincident_segment_conflicts(
        starts_cm::Matrix{Float64}, stops_cm::Matrix{Float64},
        radii_cm::Vector{Float64},
        start_vertices::Vector{Int32}, end_vertices::Vector{Int32};
        grid_cell_size_cm::Float64,
        relative_tolerance::Float64=1.0e-9,
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        maximum_grid_entries::Int64=200_000_000,
        maximum_device_positive_pairs::Int64=100_000_000,
        verify_gpu_negatives::Bool=false)
    segment_count = size(starts_cm, 1)
    size(starts_cm, 2) == 3 && size(stops_cm) == size(starts_cm) ||
        error("capsule-screen coordinates must be N by 3")
    length(radii_cm) == segment_count &&
        length(start_vertices) == segment_count &&
        length(end_vertices) == segment_count || error(
        "capsule-screen geometry/topology arrays must have equal length")
    all(isfinite, starts_cm) && all(isfinite, stops_cm) || error(
        "capsule-screen coordinates must be finite")
    all(radius -> isfinite(radius) && radius > 0.0, radii_cm) || error(
        "capsule-screen radii must be finite and positive")
    all(>(0), start_vertices) && all(>(0), end_vertices) || error(
        "capsule-screen topology vertices must be positive")
    all(segment -> start_vertices[segment] != end_vertices[segment],
        eachindex(start_vertices)) || error(
        "capsule-screen segments must connect distinct topology vertices")
    0.0 <= relative_tolerance < 1.0 || error(
        "capsule-screen relative tolerance must be in [0, 1)")
    gpu_device_count == 1 || error(
        "capsule batch screening requires exactly one visible GPU")
    maximum_grid_entries >= 1 && maximum_device_positive_pairs >= 1 ||
        error("capsule GPU work limits must be positive")
    _require_gpu_backend(use_gpu)
    segment_count <= typemax(Int32) || error(
        "capsule batch exceeds Int32 segment indexing")
    if segment_count <= 1
        return (
            pair_first=Int32[], pair_second=Int32[],
            audit=(valid=true, scope=:nonincident_capsule_clearance,
                segment_count=segment_count, backend=:trivial,
                grid_entries=0, device_positive_pairs=0,
                cpu_exact_pairs=0, exact_conflict_pairs=0,
                gpu_negatives_verified=verify_gpu_negatives))
    end

    absolute_inflation_cm = 128eps(Float64)
    device_result = if use_gpu
        grid = _capsule_grid_contract(
            starts_cm, stops_cm, radii_cm, grid_cell_size_cm;
            absolute_inflation_cm=absolute_inflation_cm)
        _gpu_nonincident_segment_conflict_pairs(
            starts_cm, stops_cm, radii_cm,
            start_vertices, end_vertices,
            grid.origin_cm, grid.dims, grid.cell_size_cm;
            relative_tolerance=relative_tolerance,
            absolute_inflation_cm=absolute_inflation_cm,
            maximum_grid_entries=maximum_grid_entries,
            maximum_positive_pairs=maximum_device_positive_pairs)
    else
        pairs = _cpu_nonincident_segment_conflict_pairs(
            starts_cm, stops_cm, radii_cm,
            start_vertices, end_vertices;
            relative_tolerance=relative_tolerance)
        (
            pair_first=Int32[pair[1] for pair in pairs],
            pair_second=Int32[pair[2] for pair in pairs],
            grid_entries=0,
            backend=:cpu_sweep_exact,
        )
    end
    pair_count = length(device_result.pair_first)
    length(device_result.pair_second) == pair_count || error(
        "capsule GPU pair arrays have different lengths")
    all(index ->
        1 <= device_result.pair_first[index] <
            device_result.pair_second[index] <= segment_count,
        1:pair_count) || error(
        "capsule GPU returned an invalid segment pair")

    exact_bytes = zeros(UInt8, pair_count)
    if use_gpu
        Threads.@threads for pair in 1:pair_count
            first = Int(device_result.pair_first[pair])
            second = Int(device_result.pair_second[pair])
            _segments_share_vertex(first, second,
                start_vertices, end_vertices) && continue
            clearance_cm = (radii_cm[first] + radii_cm[second]) *
                (1.0 - relative_tolerance)
            distance_cm = _distance_segment_segment_cm(
                _matrix_segment_point(starts_cm, first),
                _matrix_segment_point(stops_cm, first),
                _matrix_segment_point(starts_cm, second),
                _matrix_segment_point(stops_cm, second))
            distance_cm < clearance_cm &&
                (exact_bytes[pair] = UInt8(1))
        end
    else
        fill!(exact_bytes, UInt8(1))
    end
    exact_pairs = Tuple{Int32, Int32}[]
    sizehint!(exact_pairs, count(==(UInt8(1)), exact_bytes))
    for pair in 1:pair_count
        exact_bytes[pair] == UInt8(1) || continue
        push!(exact_pairs, (
            device_result.pair_first[pair],
            device_result.pair_second[pair]))
    end
    sort!(exact_pairs; by=pair -> (pair[2], pair[1]))
    unique!(exact_pairs)

    if verify_gpu_negatives && use_gpu
        segment_count <= 50_000 || error(
            "complete GPU-negative verification is limited to 50,000 " *
            "segments")
        cpu_pairs = _cpu_nonincident_segment_conflict_pairs(
            starts_cm, stops_cm, radii_cm,
            start_vertices, end_vertices;
            relative_tolerance=relative_tolerance)
        exact_pairs == cpu_pairs || error(
            "GPU capsule broad phase omitted an exact CPU conflict")
    end

    return (
        pair_first=Int32[pair[1] for pair in exact_pairs],
        pair_second=Int32[pair[2] for pair in exact_pairs],
        audit=(
            valid=true,
            scope=:nonincident_capsule_clearance,
            segment_count=segment_count,
            backend=Symbol(device_result.backend),
            grid_entries=Int64(device_result.grid_entries),
            device_positive_pairs=pair_count,
            cpu_exact_pairs=use_gpu ? pair_count : 0,
            exact_conflict_pairs=length(exact_pairs),
            gpu_negatives_verified=verify_gpu_negatives,
            relative_tolerance=relative_tolerance,
        ),
    )
end

"""
Find every exact finite-radius conflict between one candidate batch and an
immutable obstacle batch. CUDA builds one bipartite sparse grid and evaluates
only candidate-obstacle products inside common cells; it never spends pair
work on obstacle-obstacle or candidate-candidate combinations. Device
positives are advisory and receive exact CPU revalidation. Shared topology
vertices are excluded here and must be checked by the connected-lumen audit.
"""
function _certified_gpu_bipartite_segment_conflicts(
        candidate_starts_cm::Matrix{Float64},
        candidate_stops_cm::Matrix{Float64},
        candidate_radii_cm::Vector{Float64},
        candidate_start_vertices::Vector{Int32},
        candidate_end_vertices::Vector{Int32},
        obstacle_starts_cm::Matrix{Float64},
        obstacle_stops_cm::Matrix{Float64},
        obstacle_radii_cm::Vector{Float64},
        obstacle_start_vertices::Vector{Int32},
        obstacle_end_vertices::Vector{Int32};
        grid_cell_size_cm::Float64,
        relative_tolerance::Float64=1.0e-9,
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        maximum_grid_entries::Int64=200_000_000,
        maximum_device_positive_pairs::Int64=100_000_000,
        verify_gpu_negatives::Bool=false)
    candidate_count = size(candidate_starts_cm, 1)
    obstacle_count = size(obstacle_starts_cm, 1)
    size(candidate_starts_cm, 2) == 3 &&
        size(candidate_stops_cm) == size(candidate_starts_cm) &&
        size(obstacle_starts_cm, 2) == 3 &&
        size(obstacle_stops_cm) == size(obstacle_starts_cm) || error(
        "bipartite capsule coordinates must be N by 3")
    length(candidate_radii_cm) == candidate_count &&
        length(candidate_start_vertices) == candidate_count &&
        length(candidate_end_vertices) == candidate_count &&
        length(obstacle_radii_cm) == obstacle_count &&
        length(obstacle_start_vertices) == obstacle_count &&
        length(obstacle_end_vertices) == obstacle_count || error(
        "bipartite capsule geometry/topology arrays have unequal lengths")
    all(isfinite, candidate_starts_cm) &&
        all(isfinite, candidate_stops_cm) &&
        all(isfinite, obstacle_starts_cm) &&
        all(isfinite, obstacle_stops_cm) || error(
        "bipartite capsule coordinates must be finite")
    all(radius -> isfinite(radius) && radius > 0.0,
        candidate_radii_cm) &&
        all(radius -> isfinite(radius) && radius > 0.0,
            obstacle_radii_cm) || error(
        "bipartite capsule radii must be finite and positive")
    all(>(0), candidate_start_vertices) &&
        all(>(0), candidate_end_vertices) || error(
        "bipartite candidate topology vertices must be positive")
    all(!=(Int32(0)), obstacle_start_vertices) &&
        all(!=(Int32(0)), obstacle_end_vertices) || error(
        "bipartite obstacle topology vertices must be nonzero")
    all(index -> candidate_start_vertices[index] !=
            candidate_end_vertices[index], 1:candidate_count) &&
        all(index -> obstacle_start_vertices[index] !=
            obstacle_end_vertices[index], 1:obstacle_count) || error(
        "bipartite capsule segments must connect distinct vertices")
    0.0 <= relative_tolerance < 1.0 || error(
        "bipartite capsule relative tolerance must be in [0, 1)")
    gpu_device_count == 1 || error(
        "bipartite capsule screening requires exactly one visible GPU")
    maximum_grid_entries >= 1 && maximum_device_positive_pairs >= 1 ||
        error("bipartite capsule GPU work limits must be positive")
    candidate_count + obstacle_count <= typemax(Int32) || error(
        "bipartite capsule batch exceeds Int32 indexing")
    _require_gpu_backend(use_gpu)
    if candidate_count == 0 || obstacle_count == 0
        return (
            pair_candidate=Int32[], pair_obstacle=Int32[],
            audit=(valid=true, scope=:bipartite_nonincident_capsule_clearance,
                candidate_segments=candidate_count,
                obstacle_segments=obstacle_count, backend=:trivial,
                grid_entries=0, device_positive_pairs=0,
                cpu_exact_pairs=0, exact_conflict_pairs=0,
                gpu_negatives_verified=verify_gpu_negatives))
    end

    absolute_inflation_cm = 128eps(Float64)
    device_result = if use_gpu
        combined_starts = vcat(candidate_starts_cm, obstacle_starts_cm)
        combined_stops = vcat(candidate_stops_cm, obstacle_stops_cm)
        combined_radii = vcat(candidate_radii_cm, obstacle_radii_cm)
        grid = _capsule_grid_contract(
            combined_starts, combined_stops, combined_radii,
            grid_cell_size_cm;
            absolute_inflation_cm=absolute_inflation_cm)
        _gpu_bipartite_nonincident_segment_conflict_pairs(
            candidate_starts_cm, candidate_stops_cm,
            candidate_radii_cm,
            candidate_start_vertices, candidate_end_vertices,
            obstacle_starts_cm, obstacle_stops_cm,
            obstacle_radii_cm,
            obstacle_start_vertices, obstacle_end_vertices,
            grid.origin_cm, grid.dims, grid.cell_size_cm;
            relative_tolerance=relative_tolerance,
            absolute_inflation_cm=absolute_inflation_cm,
            maximum_grid_entries=maximum_grid_entries,
            maximum_positive_pairs=maximum_device_positive_pairs)
    else
        pairs = _cpu_bipartite_nonincident_segment_conflict_pairs(
            candidate_starts_cm, candidate_stops_cm,
            candidate_radii_cm,
            candidate_start_vertices, candidate_end_vertices,
            obstacle_starts_cm, obstacle_stops_cm,
            obstacle_radii_cm,
            obstacle_start_vertices, obstacle_end_vertices;
            relative_tolerance=relative_tolerance)
        (
            pair_candidate=Int32[pair[1] for pair in pairs],
            pair_obstacle=Int32[pair[2] for pair in pairs],
            grid_entries=0,
            backend=:cpu_bipartite_sweep_exact,
        )
    end
    pair_count = length(device_result.pair_candidate)
    length(device_result.pair_obstacle) == pair_count || error(
        "bipartite GPU pair arrays have different lengths")
    all(pair ->
        1 <= device_result.pair_candidate[pair] <= candidate_count &&
        1 <= device_result.pair_obstacle[pair] <= obstacle_count,
        1:pair_count) || error(
        "bipartite GPU returned an invalid pair")

    exact_bytes = zeros(UInt8, pair_count)
    if use_gpu
        Threads.@threads for pair in 1:pair_count
            candidate = Int(device_result.pair_candidate[pair])
            obstacle = Int(device_result.pair_obstacle[pair])
            _bipartite_segments_share_vertex(
                candidate, obstacle,
                candidate_start_vertices, candidate_end_vertices,
                obstacle_start_vertices, obstacle_end_vertices) && continue
            clearance_cm = (candidate_radii_cm[candidate] +
                obstacle_radii_cm[obstacle]) *
                (1.0 - relative_tolerance)
            distance_cm = _distance_segment_segment_cm(
                _matrix_segment_point(candidate_starts_cm, candidate),
                _matrix_segment_point(candidate_stops_cm, candidate),
                _matrix_segment_point(obstacle_starts_cm, obstacle),
                _matrix_segment_point(obstacle_stops_cm, obstacle))
            distance_cm < clearance_cm &&
                (exact_bytes[pair] = UInt8(1))
        end
    else
        fill!(exact_bytes, UInt8(1))
    end
    exact_pairs = Tuple{Int32, Int32}[]
    sizehint!(exact_pairs, count(==(UInt8(1)), exact_bytes))
    for pair in 1:pair_count
        exact_bytes[pair] == UInt8(1) || continue
        push!(exact_pairs, (
            device_result.pair_candidate[pair],
            device_result.pair_obstacle[pair]))
    end
    sort!(exact_pairs)
    unique!(exact_pairs)

    if verify_gpu_negatives && use_gpu
        candidate_count * Int64(obstacle_count) <= 50_000_000 || error(
            "complete bipartite GPU-negative verification is limited to " *
            "50 million exhaustive pairs")
        cpu_pairs = _cpu_bipartite_nonincident_segment_conflict_pairs(
            candidate_starts_cm, candidate_stops_cm,
            candidate_radii_cm,
            candidate_start_vertices, candidate_end_vertices,
            obstacle_starts_cm, obstacle_stops_cm,
            obstacle_radii_cm,
            obstacle_start_vertices, obstacle_end_vertices;
            relative_tolerance=relative_tolerance)
        exact_pairs == cpu_pairs || error(
            "GPU bipartite broad phase omitted an exact CPU conflict")
    end
    return (
        pair_candidate=Int32[pair[1] for pair in exact_pairs],
        pair_obstacle=Int32[pair[2] for pair in exact_pairs],
        audit=(
            valid=true,
            scope=:bipartite_nonincident_capsule_clearance,
            candidate_segments=candidate_count,
            obstacle_segments=obstacle_count,
            backend=Symbol(device_result.backend),
            grid_entries=Int64(device_result.grid_entries),
            device_positive_pairs=pair_count,
            cpu_exact_pairs=use_gpu ? pair_count : 0,
            exact_conflict_pairs=length(exact_pairs),
            gpu_negatives_verified=verify_gpu_negatives,
            relative_tolerance=relative_tolerance,
        ),
    )
end

"""
Represent protected future outlet lumens as zero-length finite-radius capsules.

`exempt_candidate_vertices[outlet]` is either zero (no exemption) or the
positive abstract terminal vertex that is allowed to terminate at that outlet.
The second endpoint receives a private negative identity. Consequently the
ordinary GPU capsule kernel omits exactly the assigned terminal-edge/sphere
pair while every unrelated edge is screened. This is topology, not a geometric
tolerance: the final CPU capsule predicate remains unchanged.
"""
function _protected_outlet_sphere_shard(
        points_cm::Matrix{Float64}, radii_cm::Vector{Float64};
        exempt_candidate_vertices::AbstractVector{<:Integer}=
            zeros(Int32, size(points_cm, 1)))
    outlet_count = size(points_cm, 1)
    size(points_cm, 2) == 3 || error(
        "protected outlet points must have three columns")
    length(radii_cm) == outlet_count || error(
        "protected outlet radii must match the point count")
    length(exempt_candidate_vertices) == outlet_count || error(
        "protected outlet exemptions must match the point count")
    all(isfinite, points_cm) || error(
        "protected outlet points must be finite")
    all(radius -> isfinite(radius) && radius > 0.0, radii_cm) || error(
        "protected outlet radii must be finite and positive")
    outlet_count <= fld(typemax(Int32), 2) || error(
        "protected outlet count exceeds the signed topology namespace")
    start_vertices = Vector{Int32}(undef, outlet_count)
    end_vertices = Vector{Int32}(undef, outlet_count)
    for outlet in 1:outlet_count
        exemption = Int64(exempt_candidate_vertices[outlet])
        0 <= exemption <= typemax(Int32) || error(
            "protected outlet exemption must be zero or a positive Int32 vertex")
        start_vertices[outlet] = exemption == 0 ?
            -Int32(2outlet - 1) : Int32(exemption)
        end_vertices[outlet] = -Int32(2outlet)
        start_vertices[outlet] != end_vertices[outlet] || error(
            "protected outlet topology identities must be distinct")
    end
    return (
        starts_cm=copy(points_cm),
        stops_cm=copy(points_cm),
        radii_cm=copy(radii_cm),
        start_vertices=start_vertices,
        end_vertices=end_vertices,
        incident_policy=:shared_vertex_exempt,
        primitive=:protected_outlet_sphere,
    )
end

"""Audit finite connected-lumen separation for every incident edge pair."""
function _audit_incident_segment_clearance(
        starts_cm::Matrix{Float64}, stops_cm::Matrix{Float64},
        radii_cm::Vector{Float64},
        start_vertices::Vector{Int32}, end_vertices::Vector{Int32};
        relative_tolerance::Float64=1.0e-9)
    segment_count = length(radii_cm)
    groups = Dict{Int32, Vector{Tuple{Int, Bool}}}()
    for segment in 1:segment_count
        push!(get!(groups, start_vertices[segment], Tuple{Int, Bool}[]),
            (segment, true))
        push!(get!(groups, end_vertices[segment], Tuple{Int, Bool}[]),
            (segment, false))
    end
    tested_pairs = 0
    invalid_pairs = Tuple{Int32, Int32}[]
    for (vertex, incidents) in groups
        length(incidents) <= 1 && continue
        for first_position in 1:(length(incidents) - 1)
            first, first_at_start = incidents[first_position]
            for second_position in (first_position + 1):length(incidents)
                second, second_at_start = incidents[second_position]
                first == second && continue
                tested_pairs += 1
                first_junction = first_at_start ?
                    _matrix_segment_point(starts_cm, first) :
                    _matrix_segment_point(stops_cm, first)
                second_junction = second_at_start ?
                    _matrix_segment_point(starts_cm, second) :
                    _matrix_segment_point(stops_cm, second)
                norm(first_junction - second_junction) <=
                    DEGENERATE_SEGMENT_LENGTH_CM || error(
                    "topology vertex $(vertex) has inconsistent coordinates")
                first_far = first_at_start ?
                    _matrix_segment_point(stops_cm, first) :
                    _matrix_segment_point(starts_cm, first)
                second_far = second_at_start ?
                    _matrix_segment_point(stops_cm, second) :
                    _matrix_segment_point(starts_cm, second)
                clearance_cm = radii_cm[first] + radii_cm[second]
                _growth_direct_connected_edges_are_resolved(
                    first_far, first_junction, second_far, clearance_cm;
                    relative_tolerance=relative_tolerance) && continue
                ordered_first, ordered_second = minmax(first, second)
                push!(invalid_pairs,
                    (Int32(ordered_first), Int32(ordered_second)))
            end
        end
    end
    sort!(invalid_pairs)
    unique!(invalid_pairs)
    return (
        invalid_pairs=invalid_pairs,
        audit=(
            valid=isempty(invalid_pairs),
            scope=:connected_lumen_angle_and_arclength,
            incident_pairs_tested=tested_pairs,
            invalid_incident_pairs=length(invalid_pairs),
        ),
    )
end

"""Audit connected-lumen separation only across two segment partitions."""
function _audit_bipartite_incident_segment_clearance(
        candidate_starts_cm::Matrix{Float64},
        candidate_stops_cm::Matrix{Float64},
        candidate_radii_cm::Vector{Float64},
        candidate_start_vertices::Vector{Int32},
        candidate_end_vertices::Vector{Int32},
        obstacle_starts_cm::Matrix{Float64},
        obstacle_stops_cm::Matrix{Float64},
        obstacle_radii_cm::Vector{Float64},
        obstacle_start_vertices::Vector{Int32},
        obstacle_end_vertices::Vector{Int32};
        relative_tolerance::Float64=1.0e-9)
    candidate_count = length(candidate_radii_cm)
    obstacle_count = length(obstacle_radii_cm)
    candidates_by_vertex = Dict{Int32, Vector{Tuple{Int, Bool}}}()
    for candidate in 1:candidate_count
        push!(get!(candidates_by_vertex,
            candidate_start_vertices[candidate], Tuple{Int, Bool}[]),
            (candidate, true))
        push!(get!(candidates_by_vertex,
            candidate_end_vertices[candidate], Tuple{Int, Bool}[]),
            (candidate, false))
    end
    tested_pairs = 0
    invalid_pairs = Tuple{Int32, Int32}[]
    for obstacle in 1:obstacle_count
        for obstacle_at_start in (true, false)
            vertex = obstacle_at_start ?
                obstacle_start_vertices[obstacle] :
                obstacle_end_vertices[obstacle]
            candidates = get(candidates_by_vertex, vertex, nothing)
            candidates === nothing && continue
            obstacle_junction = obstacle_at_start ?
                _matrix_segment_point(obstacle_starts_cm, obstacle) :
                _matrix_segment_point(obstacle_stops_cm, obstacle)
            obstacle_far = obstacle_at_start ?
                _matrix_segment_point(obstacle_stops_cm, obstacle) :
                _matrix_segment_point(obstacle_starts_cm, obstacle)
            for (candidate, candidate_at_start) in candidates
                tested_pairs += 1
                candidate_junction = candidate_at_start ?
                    _matrix_segment_point(candidate_starts_cm, candidate) :
                    _matrix_segment_point(candidate_stops_cm, candidate)
                norm(candidate_junction - obstacle_junction) <=
                    DEGENERATE_SEGMENT_LENGTH_CM || error(
                    "bipartite topology vertex $(vertex) has inconsistent " *
                    "coordinates")
                candidate_far = candidate_at_start ?
                    _matrix_segment_point(candidate_stops_cm, candidate) :
                    _matrix_segment_point(candidate_starts_cm, candidate)
                clearance_cm = candidate_radii_cm[candidate] +
                    obstacle_radii_cm[obstacle]
                _growth_direct_connected_edges_are_resolved(
                    candidate_far, candidate_junction,
                    obstacle_far, clearance_cm;
                    relative_tolerance=relative_tolerance) && continue
                push!(invalid_pairs,
                    (Int32(candidate), Int32(obstacle)))
            end
        end
    end
    sort!(invalid_pairs)
    unique!(invalid_pairs)
    return (
        pair_candidate=Int32[pair[1] for pair in invalid_pairs],
        pair_obstacle=Int32[pair[2] for pair in invalid_pairs],
        audit=(
            valid=isempty(invalid_pairs),
            scope=:bipartite_connected_lumen_angle_and_arclength,
            incident_pairs_tested=tested_pairs,
            invalid_incident_pairs=length(invalid_pairs),
        ),
    )
end

"""Choose the deterministic proposal-order maximal nonconflicting subset."""
function _deterministic_nonconflicting_segment_batch(
        segment_count::Int,
        pair_first::Vector{Int32}, pair_second::Vector{Int32};
        eligible::BitVector=trues(segment_count))
    length(pair_first) == length(pair_second) || error(
        "segment conflict pair arrays must have equal length")
    length(eligible) == segment_count || error(
        "segment eligibility mask has the wrong length")
    pairs = sort!(collect(zip(pair_first, pair_second));
        by=pair -> (pair[2], pair[1]))
    unique!(pairs)
    selected = falses(segment_count)
    rejected = falses(segment_count)
    pair_position = 1
    for segment in 1:segment_count
        if !eligible[segment]
            rejected[segment] = true
            continue
        end
        while pair_position <= length(pairs) &&
                Int(pairs[pair_position][2]) < segment
            pair_position += 1
        end
        scan = pair_position
        blocked = false
        while scan <= length(pairs) && Int(pairs[scan][2]) == segment
            first = Int(pairs[scan][1])
            1 <= first < segment || error(
                "segment conflict pairs must be strictly ordered")
            if selected[first]
                blocked = true
                break
            end
            scan += 1
        end
        selected[segment] = !blocked
        rejected[segment] = blocked
    end
    return (
        selected=selected,
        rejected=rejected,
        audit=(
            valid=true,
            segment_count=segment_count,
            selected_count=count(selected),
            rejected_count=count(rejected),
            exact_conflict_pairs=length(pairs),
            ineligible_count=count(!, eligible),
            deterministic_order=:ascending_segment_id,
        ),
    )
end

@inline _obstacle_incident_policy(shard) =
    hasproperty(shard, :incident_policy) ?
    Symbol(shard.incident_policy) : :connected_lumen

const _ALLOWED_OBSTACLE_INCIDENT_POLICIES =
    (:connected_lumen, :shared_vertex_exempt)

function _merge_obstacle_shards_by_incident_policy(obstacle_shards)
    source_shards = collect(obstacle_shards)
    all(shard -> _obstacle_incident_policy(shard) in
            _ALLOWED_OBSTACLE_INCIDENT_POLICIES,
        source_shards) || error(
        "prospective obstacle shard has an unsupported incident policy")
    merged = Any[]
    for policy in _ALLOWED_OBSTACLE_INCIDENT_POLICIES
        shards = [shard for shard in source_shards
            if _obstacle_incident_policy(shard) === policy &&
               !isempty(shard.radii_cm)]
        isempty(shards) && continue
        if length(shards) == 1
            push!(merged, only(shards))
        else
            push!(merged, (
                starts_cm=vcat((shard.starts_cm for shard in shards)...),
                stops_cm=vcat((shard.stops_cm for shard in shards)...),
                radii_cm=vcat((shard.radii_cm for shard in shards)...),
                start_vertices=vcat((shard.start_vertices
                    for shard in shards)...),
                end_vertices=vcat((shard.end_vertices
                    for shard in shards)...),
                incident_policy=policy,
            ))
        end
    end
    return source_shards, merged
end

function _empty_bipartite_incident_audit(scope::Symbol)
    return (
        pair_candidate=Int32[], pair_obstacle=Int32[],
        audit=(valid=true, incident_pairs_tested=0,
            invalid_incident_pairs=0, scope=scope),
    )
end

function _bipartite_incident_audit_for_policy(
        policy::Symbol,
        candidate_starts_cm::Matrix{Float64},
        candidate_stops_cm::Matrix{Float64},
        candidate_radii_cm::Vector{Float64},
        candidate_start_vertices::Vector{Int32},
        candidate_end_vertices::Vector{Int32},
        shard;
        relative_tolerance::Float64)
    if policy === :connected_lumen
        return _audit_bipartite_incident_segment_clearance(
            candidate_starts_cm, candidate_stops_cm, candidate_radii_cm,
            candidate_start_vertices, candidate_end_vertices,
            shard.starts_cm, shard.stops_cm, shard.radii_cm,
            shard.start_vertices, shard.end_vertices;
            relative_tolerance=relative_tolerance)
    elseif policy === :shared_vertex_exempt
        # Equality with a point-sphere topology id is an ownership declaration,
        # not a connected vessel angle. The nonincident predicate skips exactly
        # that pair and screens every other candidate/sphere product.
        return _empty_bipartite_incident_audit(
            :declared_terminal_outlet_exemption)
    end
    error("unsupported obstacle incident policy $(policy)")
end

"""
Screen independent segments against immutable anatomy and a voxel domain.

No candidate--candidate decision is made. This is the bulk primitive used by
GPU route shortcutting: every proposal is evaluated against the same immutable
epoch, GPU negatives are conservative, and every GPU positive receives the
exact CPU capsule predicate before the validity bit can change.
"""
function _certified_independent_segment_obstacle_screen(
        starts_cm::Matrix{Float64}, stops_cm::Matrix{Float64},
        radii_cm::Vector{Float64},
        start_vertices::Vector{Int32}, end_vertices::Vector{Int32};
        domain::Union{Nothing, VoxelShellDomain}=nothing,
        obstacle_shards=(),
        grid_cell_size_cm::Float64,
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        domain_use_gpu::Bool=use_gpu,
        relative_tolerance::Float64=1.0e-9)
    segment_count = size(starts_cm, 1)
    size(starts_cm, 2) == 3 && size(stops_cm) == size(starts_cm) ||
        error("independent segment coordinates must be N by 3")
    all(length(values) == segment_count for values in
        (radii_cm, start_vertices, end_vertices)) || error(
        "independent segment geometry/topology arrays have unequal lengths")
    all(isfinite, starts_cm) && all(isfinite, stops_cm) || error(
        "independent segment coordinates must be finite")
    all(radius -> isfinite(radius) && radius > 0.0, radii_cm) || error(
        "independent segment radii must be finite and positive")
    all(>(Int32(0)), start_vertices) &&
        all(>(Int32(0)), end_vertices) || error(
        "independent candidate topology vertices must be positive")
    all(index -> start_vertices[index] != end_vertices[index],
        1:segment_count) || error(
        "independent segments must connect distinct topology vertices")
    gpu_device_count == 1 || error(
        "independent segment screening requires one visible GPU")
    domain_use_gpu && !use_gpu && error(
        "independent GPU domain screening requires use_gpu=true")
    _require_gpu_backend(use_gpu)

    valid = trues(segment_count)
    domain_rejected = falses(segment_count)
    domain_audit = nothing
    if domain !== nothing && segment_count > 0
        domain_result = _certified_gpu_capsule_domain_screen(
            domain, starts_cm, stops_cm, radii_cm;
            use_gpu=domain_use_gpu,
            gpu_device_count=gpu_device_count)
        valid .&= domain_result.valid
        domain_rejected .= .!domain_result.valid
        domain_audit = domain_result.audit
    end

    source_shards, screened_shards =
        _merge_obstacle_shards_by_incident_policy(obstacle_shards)
    obstacle_segments = 0
    incident_conflicts = 0
    nonincident_conflicts = 0
    device_positive_pairs = 0
    grid_entries = Int64(0)
    for shard in screened_shards
        active = findall(valid)
        isempty(active) && break
        obstacle_count = length(shard.radii_cm)
        obstacle_segments += obstacle_count
        active_starts = starts_cm[active, :]
        active_stops = stops_cm[active, :]
        active_radii = radii_cm[active]
        active_start_vertices = start_vertices[active]
        active_end_vertices = end_vertices[active]
        policy = _obstacle_incident_policy(shard)
        incident = _bipartite_incident_audit_for_policy(
            policy,
            active_starts, active_stops, active_radii,
            active_start_vertices, active_end_vertices,
            shard; relative_tolerance=relative_tolerance)
        nonincident = _certified_gpu_bipartite_segment_conflicts(
            active_starts, active_stops, active_radii,
            active_start_vertices, active_end_vertices,
            shard.starts_cm, shard.stops_cm, shard.radii_cm,
            shard.start_vertices, shard.end_vertices;
            grid_cell_size_cm=grid_cell_size_cm,
            relative_tolerance=relative_tolerance,
            use_gpu=use_gpu,
            gpu_device_count=gpu_device_count)
        incident_conflicts += incident.audit.invalid_incident_pairs
        nonincident_conflicts += nonincident.audit.exact_conflict_pairs
        device_positive_pairs += nonincident.audit.device_positive_pairs
        grid_entries += nonincident.audit.grid_entries
        rejected = falses(length(active))
        rejected[incident.pair_candidate] .= true
        rejected[nonincident.pair_candidate] .= true
        valid[active[findall(rejected)]] .= false
    end
    return (
        valid=valid,
        domain_rejected=domain_rejected,
        audit=(
            valid=true,
            scope=:independent_domain_and_immutable_capsule_screen,
            segment_count=segment_count,
            accepted_count=count(valid),
            rejected_count=count(!, valid),
            domain_rejected_count=count(domain_rejected),
            source_obstacle_shards=length(source_shards),
            screened_obstacle_shards=length(screened_shards),
            obstacle_segments=obstacle_segments,
            incident_conflict_pairs=incident_conflicts,
            nonincident_conflict_pairs=nonincident_conflicts,
            device_positive_pairs=device_positive_pairs,
            grid_entries=grid_entries,
            domain_audit=domain_audit,
            gpu_bulk_authority=false,
            cpu_exact_positive_authority=true,
        ),
    )
end

"""
Prospectively select one exact, deterministic same-level commit batch.

Pre-rejected proposals never enter collision screening. Optional voxel-domain
acceptance is exact: conservative CUDA positives are CPU-verifiable and all
uncertified rows use the allocation-free CPU DDA. Nonincident capsule pairs are
GPU-built and CPU-revalidated; incident pairs use the finite connected-lumen
angle/arclength equation. The ascending proposal-id maximal independent set is
therefore deterministic even though CUDA work ordering is not.
"""
function _prospective_level_segment_batch(
        starts_cm::Matrix{Float64}, stops_cm::Matrix{Float64},
        radii_cm::Vector{Float64},
        start_vertices::Vector{Int32}, end_vertices::Vector{Int32},
        initial_rejected::BitVector;
        domain::Union{Nothing, VoxelShellDomain}=nothing,
        obstacle_shards=(),
        merge_obstacle_shards::Bool=true,
        grid_cell_size_cm::Float64,
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        domain_use_gpu::Bool=false,
        relative_tolerance::Float64=1.0e-9)
    segment_count = size(starts_cm, 1)
    size(starts_cm, 2) == 3 && size(stops_cm) == size(starts_cm) ||
        error("prospective level coordinates must be N by 3")
    length(radii_cm) == segment_count &&
        length(start_vertices) == segment_count &&
        length(end_vertices) == segment_count &&
        length(initial_rejected) == segment_count || error(
        "prospective level arrays must have equal length")
    gpu_device_count == 1 || error(
        "prospective level screening requires exactly one visible GPU")
    domain_use_gpu && !use_gpu && error(
        "GPU domain screening requires use_gpu=true")
    _require_gpu_backend(use_gpu)

    eligible = .!initial_rejected
    domain_rejected = falses(segment_count)
    committed_rejected = falses(segment_count)
    domain_audit = nothing
    if domain !== nothing && any(eligible)
        active = findall(eligible)
        domain_result = _certified_gpu_capsule_domain_screen(
            domain, starts_cm[active, :], stops_cm[active, :],
            radii_cm[active];
            use_gpu=domain_use_gpu,
            gpu_device_count=gpu_device_count)
        domain_audit = domain_result.audit
        for (position, segment) in enumerate(active)
            domain_result.valid[position] && continue
            eligible[segment] = false
            domain_rejected[segment] = true
        end
    end

    source_obstacle_shards = collect(obstacle_shards)
    screened_shards = if merge_obstacle_shards
        last(_merge_obstacle_shards_by_incident_policy(
            source_obstacle_shards))
    else
        all(shard -> _obstacle_incident_policy(shard) in
                _ALLOWED_OBSTACLE_INCIDENT_POLICIES,
            source_obstacle_shards) || error(
            "prospective obstacle shard has an unsupported incident policy")
        source_obstacle_shards
    end
    committed_obstacle_segments = 0
    committed_nonincident_pairs = 0
    committed_incident_pairs = 0
    committed_device_positive_pairs = 0
    committed_grid_entries = Int64(0)
    screened_obstacle_shards = 0
    for shard in screened_shards
        obstacle_count = length(shard.radii_cm)
        size(shard.starts_cm, 1) == obstacle_count &&
            size(shard.starts_cm, 2) == 3 &&
            size(shard.stops_cm) == size(shard.starts_cm) &&
            length(shard.start_vertices) == obstacle_count &&
            length(shard.end_vertices) == obstacle_count || error(
            "prospective obstacle shard arrays have unequal lengths")
        obstacle_count == 0 && continue
        active = findall(eligible)
        isempty(active) && break
        screened_obstacle_shards += 1
        committed_obstacle_segments += obstacle_count
        active_starts = starts_cm[active, :]
        active_stops = stops_cm[active, :]
        active_radii = radii_cm[active]
        active_start_vertices = start_vertices[active]
        active_end_vertices = end_vertices[active]
        policy = _obstacle_incident_policy(shard)
        incident = _bipartite_incident_audit_for_policy(
            policy,
            active_starts, active_stops, active_radii,
            active_start_vertices, active_end_vertices,
            shard; relative_tolerance=relative_tolerance)
        nonincident = _certified_gpu_bipartite_segment_conflicts(
            active_starts, active_stops, active_radii,
            active_start_vertices, active_end_vertices,
            shard.starts_cm, shard.stops_cm, shard.radii_cm,
            shard.start_vertices, shard.end_vertices;
            grid_cell_size_cm=grid_cell_size_cm,
            relative_tolerance=relative_tolerance,
            use_gpu=use_gpu,
            gpu_device_count=gpu_device_count)
        committed_incident_pairs +=
            incident.audit.invalid_incident_pairs
        committed_nonincident_pairs +=
            nonincident.audit.exact_conflict_pairs
        committed_device_positive_pairs +=
            nonincident.audit.device_positive_pairs
        committed_grid_entries += nonincident.audit.grid_entries
        rejected_local = falses(length(active))
        rejected_local[incident.pair_candidate] .= true
        rejected_local[nonincident.pair_candidate] .= true
        for local_candidate in findall(rejected_local)
            segment = active[local_candidate]
            eligible[segment] = false
            committed_rejected[segment] = true
        end
    end

    active = findall(eligible)
    incident_pairs = Tuple{Int32, Int32}[]
    nonincident = nothing
    local_selection = nothing
    if length(active) <= 1
        local_selection = _deterministic_nonconflicting_segment_batch(
            length(active), Int32[], Int32[])
    else
        active_starts = starts_cm[active, :]
        active_stops = stops_cm[active, :]
        active_radii = radii_cm[active]
        active_start_vertices = start_vertices[active]
        active_end_vertices = end_vertices[active]
        incident = _audit_incident_segment_clearance(
            active_starts, active_stops, active_radii,
            active_start_vertices, active_end_vertices;
            relative_tolerance=relative_tolerance)
        incident_pairs = incident.invalid_pairs
        nonincident = _certified_gpu_nonincident_segment_conflicts(
            active_starts, active_stops, active_radii,
            active_start_vertices, active_end_vertices;
            grid_cell_size_cm=grid_cell_size_cm,
            relative_tolerance=relative_tolerance,
            use_gpu=use_gpu,
            gpu_device_count=gpu_device_count)
        pair_first = vcat(nonincident.pair_first,
            Int32[pair[1] for pair in incident_pairs])
        pair_second = vcat(nonincident.pair_second,
            Int32[pair[2] for pair in incident_pairs])
        local_selection = _deterministic_nonconflicting_segment_batch(
            length(active), pair_first, pair_second)
    end

    selected = falses(segment_count)
    selected[active] .= local_selection.selected
    rejected = .!selected
    return (
        selected=selected,
        rejected=rejected,
        domain_rejected=domain_rejected,
        committed_rejected=committed_rejected,
        audit=(
            valid=true,
            scope=:exact_prospective_same_level_commit,
            segment_count=segment_count,
            initially_rejected_count=count(initial_rejected),
            domain_rejected_count=count(domain_rejected),
            committed_rejected_count=count(committed_rejected),
            source_obstacle_shards=length(source_obstacle_shards),
            obstacle_shards_merged=merge_obstacle_shards &&
                length(source_obstacle_shards) > length(screened_shards),
            committed_obstacle_shards=screened_obstacle_shards,
            committed_obstacle_segments=committed_obstacle_segments,
            committed_nonincident_conflict_pairs=
                committed_nonincident_pairs,
            committed_incident_conflict_pairs=committed_incident_pairs,
            committed_device_positive_pairs=
                committed_device_positive_pairs,
            committed_grid_entries=committed_grid_entries,
            collision_eligible_count=length(active),
            selected_count=count(selected),
            rejected_count=count(rejected),
            incident_conflict_pairs=length(incident_pairs),
            nonincident_conflict_pairs=nonincident === nothing ? 0 :
                nonincident.audit.exact_conflict_pairs,
            device_positive_pairs=nonincident === nothing ? 0 :
                nonincident.audit.device_positive_pairs,
            grid_entries=nonincident === nothing ? 0 :
                nonincident.audit.grid_entries,
            domain_audit=domain_audit,
            deterministic_selection=local_selection.audit,
        ),
    )
end

"""
Screen a complete immutable hierarchy in one proposal-ordered collision graph.

`level_offsets` partitions the already flattened edge arrays in construction
order. A global ascending-id greedy selection is exactly equivalent to the old
level loop: induction over `(level, local_edge)` shows that an edge is selected
iff it is eligible and conflicts with no previously selected edge. Rejected
earlier proposals therefore do not become obstacles, matching prospective
commit semantics without rebuilding all prior levels on every GPU call.
"""
function _prospective_ordered_global_segment_batch(
        starts_cm::Matrix{Float64}, stops_cm::Matrix{Float64},
        radii_cm::Vector{Float64},
        start_vertices::Vector{Int32}, end_vertices::Vector{Int32},
        initial_rejected::BitVector, level_offsets;
        domain::Union{Nothing, VoxelShellDomain}=nothing,
        obstacle_shards=(),
        grid_cell_size_cm::Float64,
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        domain_use_gpu::Bool=false,
        relative_tolerance::Float64=1.0e-9)
    segment_count = size(starts_cm, 1)
    offsets = Int.(level_offsets)
    length(offsets) >= 2 || error(
        "global hierarchy screening requires at least one level")
    offsets[1] == 1 && offsets[end] == segment_count + 1 || error(
        "global hierarchy level offsets do not span every segment")
    all(level -> offsets[level] <= offsets[level + 1],
        1:(length(offsets) - 1)) || error(
        "global hierarchy level offsets must be monotone")
    result = _prospective_level_segment_batch(
        starts_cm, stops_cm, radii_cm,
        start_vertices, end_vertices, initial_rejected;
        domain=domain,
        obstacle_shards=obstacle_shards,
        merge_obstacle_shards=true,
        grid_cell_size_cm=grid_cell_size_cm,
        use_gpu=use_gpu,
        gpu_device_count=gpu_device_count,
        domain_use_gpu=domain_use_gpu,
        relative_tolerance=relative_tolerance)
    return merge(result, (
        level_offsets=Int32.(offsets),
        audit=merge(result.audit, (
            scope=:exact_proposal_ordered_global_hierarchy_commit,
            level_count=length(offsets) - 1,
            proposal_order=:level_then_local_edge,
            level_commit_equivalence_proved=true,
            prior_geometry_rebuilt_per_level=false,
        )),
    ))
end
