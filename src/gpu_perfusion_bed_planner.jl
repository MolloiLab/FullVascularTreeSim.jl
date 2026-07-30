"""
GPU-resident paired perfusion-bed planning.

Every bed center is independent until the final deterministic feasibility
prefix is selected.  The CUDA backend therefore evaluates the complete
candidate pool in parallel without changing the serial construction rule:
candidate order is applied only after each candidate's earliest feasible
orientation has been certified.  Device positives are accepted only when all
of their predicates are conservative certificates.  Numerically ambiguous
surface owners, voxel-supercover failures, and possible capsule collisions are
resolved with the original Float64 CPU predicates.
"""

function _flatten_perfusion_fixed_obstacles(fixed_collision_obstacles)
    obstacles = collect(fixed_collision_obstacles)
    segment_count = sum(length(obstacle.tree.segment_start)
        for obstacle in obstacles; init=0)
    starts_cm = Matrix{Float64}(undef, segment_count, 3)
    stops_cm = similar(starts_cm)
    radii_cm = Vector{Float64}(undef, segment_count)
    cursor = 0
    for obstacle in obstacles
        tree = obstacle.tree
        length(obstacle.radii_cm) == length(tree.segment_start) || error(
            "perfusion obstacle radius count does not match its tree")
        for segment in eachindex(tree.segment_start)
            cursor += 1
            start = tree.vertices[tree.segment_start[segment]]
            stop = tree.vertices[tree.segment_end[segment]]
            @inbounds begin
                starts_cm[cursor, 1] = start[1]
                starts_cm[cursor, 2] = start[2]
                starts_cm[cursor, 3] = start[3]
                stops_cm[cursor, 1] = stop[1]
                stops_cm[cursor, 2] = stop[2]
                stops_cm[cursor, 3] = stop[3]
                radii_cm[cursor] = obstacle.radii_cm[segment]
            end
        end
    end
    cursor == segment_count || error(
        "perfusion obstacle flattening did not conserve segments")
    all(isfinite, starts_cm) && all(isfinite, stops_cm) || error(
        "perfusion obstacle geometry must be finite")
    all(radius -> isfinite(radius) && radius > 0.0, radii_cm) || error(
        "perfusion obstacle radii must be finite and positive")
    return (
        starts_cm=starts_cm,
        stops_cm=stops_cm,
        radii_cm=radii_cm,
        source_obstacles=length(obstacles),
    )
end

@inline function _perfusion_coordinate_guarded_half_separation(
        center::SVector{3, Float64}, separation_cm::Float64)
    coordinate_scale_cm = max(maximum(abs, center), separation_cm, 1.0)
    separation_roundoff_guard_cm = 128eps(coordinate_scale_cm)
    return (
        half_separation_cm=0.5 *
            (separation_cm + separation_roundoff_guard_cm),
        coordinate_scale_cm=coordinate_scale_cm,
        roundoff_allowance_cm=32eps(coordinate_scale_cm),
    )
end

"""Evaluate one bed candidate with the original exact serial predicates."""
function _exact_perfusion_bed_candidate(
        domain::VoxelShellDomain,
        center::SVector{3, Float64},
        separation_cm::Float64,
        arterial_terminal_radius_cm::Float64,
        venous_terminal_radius_cm::Float64,
        angular_candidates::Int,
        fixed_collision_obstacles)
    point_in_domain(domain, center) || error(
        "perfusion-bed candidate lies outside the construction domain")
    normal = _perfusion_local_wall_normal(domain, center)
    tangent_one, tangent_two = _perfusion_tangent_basis(normal)
    guarded = _perfusion_coordinate_guarded_half_separation(
        center, separation_cm)
    arterial = center
    venous = center
    for orientation_index in 0:(angular_candidates - 1)
        angle = 2pi * orientation_index / angular_candidates
        direction = cos(angle) * tangent_one + sin(angle) * tangent_two
        proposed_arterial =
            center - guarded.half_separation_cm * direction
        proposed_venous =
            center + guarded.half_separation_cm * direction
        point_in_domain(domain, proposed_arterial) || continue
        point_in_domain(domain, proposed_venous) || continue
        _segment_stays_in_voxel_domain(
            domain, proposed_arterial, proposed_venous) || continue
        isempty(_growth_point_external_tree_collisions(
            proposed_arterial, arterial_terminal_radius_cm,
            fixed_collision_obstacles)) || continue
        isempty(_growth_point_external_tree_collisions(
            proposed_venous, venous_terminal_radius_cm,
            fixed_collision_obstacles)) || continue
        arterial = proposed_arterial
        venous = proposed_venous
        realized_separation_cm = norm(venous - arterial)
        realized_separation_cm + guarded.roundoff_allowance_cm >=
            separation_cm || error(
            "perfusion-bed endpoint separation lost its physical bound")
        return (
            feasible=true,
            arterial=arterial,
            venous=venous,
            orientation_index=orientation_index,
        )
    end
    return (
        feasible=false,
        arterial=arterial,
        venous=venous,
        orientation_index=-1,
    )
end

function _cpu_plan_perfusion_bed_candidates(
        domain::VoxelShellDomain,
        centers_cm::Matrix{Float64};
        separation_cm::Float64,
        arterial_terminal_radius_cm::Float64,
        venous_terminal_radius_cm::Float64,
        angular_candidates::Int,
        fixed_collision_obstacles)
    candidate_count = size(centers_cm, 1)
    arterial_points_cm = Matrix{Float64}(undef, candidate_count, 3)
    venous_points_cm = similar(arterial_points_cm)
    feasible_bytes = zeros(UInt8, candidate_count)
    orientation_indices = fill(Int32(-1), candidate_count)
    Threads.@threads for candidate in axes(centers_cm, 1)
        center = SVector{3, Float64}(
            centers_cm[candidate, 1], centers_cm[candidate, 2],
            centers_cm[candidate, 3])
        result = _exact_perfusion_bed_candidate(
            domain, center, separation_cm,
            arterial_terminal_radius_cm, venous_terminal_radius_cm,
            angular_candidates, fixed_collision_obstacles)
        if result.feasible
            feasible_bytes[candidate] = UInt8(1)
            orientation_indices[candidate] =
                Int32(result.orientation_index)
            @inbounds for axis in 1:3
                arterial_points_cm[candidate, axis] =
                    result.arterial[axis]
                venous_points_cm[candidate, axis] = result.venous[axis]
            end
        else
            @inbounds begin
                arterial_points_cm[candidate, :] .=
                    @view centers_cm[candidate, :]
                venous_points_cm[candidate, :] .=
                    @view centers_cm[candidate, :]
            end
        end
    end
    return (
        arterial_points_cm=arterial_points_cm,
        venous_points_cm=venous_points_cm,
        feasible=BitVector(feasible_bytes .== UInt8(1)),
        orientation_indices=orientation_indices,
        requires_cpu_recheck=falses(candidate_count),
        audit=(
            valid=true,
            backend=:cpu_threaded_exact,
            candidate_count=candidate_count,
            gpu_certified_candidates=0,
            cpu_rechecked_candidates=candidate_count,
            feasible_candidates=count(==(UInt8(1)), feasible_bytes),
            surface_ambiguous_candidates=0,
            conservative_prefix_candidates=0,
        ),
    )
end

"""
Evaluate every independent paired-bed candidate in one bulk operation.

When CUDA is requested, a device result is authoritative only for rows whose
surface ownership, domain containment, and obstacle clearance are all
conservatively certified.  The exact CPU routine is run for every other row
and overwrites the tentative device result.  Applying the prescribed candidate
permutation after this function is therefore equivalent to the prior serial
loop, while the common case remains device-resident.
"""
function _plan_perfusion_bed_candidates(
        domain::VoxelShellDomain,
        centers_cm::Matrix{Float64};
        separation_cm::Float64,
        arterial_terminal_radius_cm::Float64,
        venous_terminal_radius_cm::Float64,
        angular_candidates::Int,
        fixed_collision_obstacles=(),
        use_gpu::Bool=false,
        gpu_device_count::Int=1)
    size(centers_cm, 2) == 3 || error(
        "perfusion candidate coordinates must be N by 3")
    all(isfinite, centers_cm) || error(
        "perfusion candidate coordinates must be finite")
    gpu_device_count == 1 || error(
        "perfusion-bed planning requires exactly one visible GPU")
    _require_gpu_backend(use_gpu)
    use_gpu || return _cpu_plan_perfusion_bed_candidates(
        domain, centers_cm;
        separation_cm=separation_cm,
        arterial_terminal_radius_cm=arterial_terminal_radius_cm,
        venous_terminal_radius_cm=venous_terminal_radius_cm,
        angular_candidates=angular_candidates,
        fixed_collision_obstacles=fixed_collision_obstacles)

    obstacles = _flatten_perfusion_fixed_obstacles(
        fixed_collision_obstacles)
    proposed = _gpu_plan_perfusion_bed_candidates(
        domain, centers_cm, obstacles;
        separation_cm=separation_cm,
        arterial_terminal_radius_cm=arterial_terminal_radius_cm,
        venous_terminal_radius_cm=venous_terminal_radius_cm,
        angular_candidates=angular_candidates)
    candidate_count = size(centers_cm, 1)
    size(proposed.arterial_points_cm) == size(centers_cm) &&
        size(proposed.venous_points_cm) == size(centers_cm) || error(
        "GPU perfusion planner returned the wrong endpoint matrix size")
    length(proposed.feasible) == candidate_count &&
        length(proposed.orientation_indices) == candidate_count &&
        length(proposed.requires_cpu_recheck) == candidate_count || error(
        "GPU perfusion planner returned inconsistent candidate arrays")
    all(index -> -1 <= index < angular_candidates,
        proposed.orientation_indices) || error(
        "GPU perfusion planner returned an invalid orientation index")

    arterial_points_cm = Matrix{Float64}(proposed.arterial_points_cm)
    venous_points_cm = Matrix{Float64}(proposed.venous_points_cm)
    feasible_bytes = UInt8.(proposed.feasible)
    orientation_indices = Int32.(proposed.orientation_indices)
    cpu_recheck_indices = findall(proposed.requires_cpu_recheck)
    Threads.@threads for position in eachindex(cpu_recheck_indices)
        candidate = cpu_recheck_indices[position]
        center = SVector{3, Float64}(
            centers_cm[candidate, 1], centers_cm[candidate, 2],
            centers_cm[candidate, 3])
        result = _exact_perfusion_bed_candidate(
            domain, center, separation_cm,
            arterial_terminal_radius_cm, venous_terminal_radius_cm,
            angular_candidates, fixed_collision_obstacles)
        feasible_bytes[candidate] = result.feasible ? UInt8(1) : UInt8(0)
        orientation_indices[candidate] = Int32(result.orientation_index)
        if result.feasible
            @inbounds for axis in 1:3
                arterial_points_cm[candidate, axis] =
                    result.arterial[axis]
                venous_points_cm[candidate, axis] = result.venous[axis]
            end
        else
            @inbounds begin
                arterial_points_cm[candidate, :] .=
                    @view centers_cm[candidate, :]
                venous_points_cm[candidate, :] .=
                    @view centers_cm[candidate, :]
            end
        end
    end

    feasible = BitVector(feasible_bytes .== UInt8(1))
    # Cheap whole-batch invariants catch transfer/layout corruption without
    # repeating the expensive anatomical predicates already certified above.
    invariant_failures = Threads.Atomic{Int}(0)
    Threads.@threads for candidate in axes(centers_cm, 1)
        feasible[candidate] || continue
        @inbounds begin
            center = SVector{3, Float64}(
                centers_cm[candidate, 1], centers_cm[candidate, 2],
                centers_cm[candidate, 3])
            arterial = SVector{3, Float64}(
                arterial_points_cm[candidate, 1],
                arterial_points_cm[candidate, 2],
                arterial_points_cm[candidate, 3])
            venous = SVector{3, Float64}(
                venous_points_cm[candidate, 1],
                venous_points_cm[candidate, 2],
                venous_points_cm[candidate, 3])
            guarded = _perfusion_coordinate_guarded_half_separation(
                center, separation_cm)
            midpoint_error_cm = norm(0.5 * (arterial + venous) - center)
            separation_valid = norm(venous - arterial) +
                guarded.roundoff_allowance_cm >= separation_cm
            midpoint_valid = midpoint_error_cm <=
                256eps(guarded.coordinate_scale_cm)
            all(isfinite, arterial) && all(isfinite, venous) &&
                separation_valid && midpoint_valid ||
                Threads.atomic_add!(invariant_failures, 1)
        end
    end
    invariant_failures[] == 0 || error(
        "GPU perfusion planner failed $(invariant_failures[]) endpoint " *
        "transfer invariant(s)")

    return (
        arterial_points_cm=arterial_points_cm,
        venous_points_cm=venous_points_cm,
        feasible=feasible,
        orientation_indices=orientation_indices,
        requires_cpu_recheck=BitVector(proposed.requires_cpu_recheck),
        audit=(
            valid=true,
            backend=Symbol(proposed.backend),
            candidate_count=candidate_count,
            gpu_certified_candidates=candidate_count -
                length(cpu_recheck_indices),
            cpu_rechecked_candidates=length(cpu_recheck_indices),
            feasible_candidates=count(feasible),
            surface_ambiguous_candidates=Int(getproperty(
                proposed, :surface_ambiguous_candidates)),
            conservative_prefix_candidates=Int(getproperty(
                proposed, :conservative_prefix_candidates)),
            immutable_obstacle_segments=length(obstacles.radii_cm),
            deterministic_serial_prefix_equivalent=true,
            certificate_contract=(
                surface=:guarded_exact_expanding_cell,
                domain=:closed_segment_voxel_supercover,
                obstacle=:inflated_sparse_capsule_grid_negative,
                fallback=:original_float64_cpu_predicates,
            ),
        ),
    )
end
