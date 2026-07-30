"""
Level-synchronous Murray junction primitives.

The existing prospective constructor and this GPU path use the same convex
local objective. CUDA proposes many independent junctions; deterministic
Float64 CPU KKT/subgradient certificates retain scientific authority.
"""

@inline function _murray_junction_weights(
        first_count::Int, second_count::Int,
        terminal_diameter_cm::Float64;
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf)
    first_count >= 1 && second_count >= 1 || error(
        "Murray junction daughter counts must be positive")
    counts = (first_count + second_count, first_count, second_count)
    return ntuple(3) do position
        diameter_cm = murray_diameter_from_terminals(
            counts[position], terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
        _normalized_minimum_work_density(
            counts[position], diameter_cm, terminal_diameter_cm)
    end
end

@inline function _murray_incident_minimum_lengths(
        first_count::Int, second_count::Int,
        terminal_diameter_cm::Float64;
        gamma::Float64,
        proximal_gamma::Float64,
        transition_diameter_cm::Float64,
        absolute_minimum_cm::Float64,
        minimum_length_to_diameter_ratio::Float64)
    counts = (first_count + second_count, first_count, second_count)
    return ntuple(3) do position
        diameter_cm = murray_diameter_from_terminals(
            counts[position], terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
        max(absolute_minimum_cm,
            minimum_length_to_diameter_ratio * diameter_cm)
    end
end

function _weighted_geometric_median3_certificate(
        candidate::SVector{3, Float64},
        positions::NTuple{3, SVector{3, Float64}},
        weights::NTuple{3, Float64};
        relative_kkt_tolerance::Float64=1.0e-10)
    all(isfinite, candidate) || return (
        valid=false, normalized_residual=Inf, endpoint=false)
    isfinite(relative_kkt_tolerance) &&
        0.0 < relative_kkt_tolerance < 1.0 || error(
        "junction KKT tolerance must be finite and in (0, 1)")
    scale_cm = max(
        norm(positions[1] - positions[2]),
        norm(positions[1] - positions[3]),
        norm(positions[2] - positions[3]))
    singular_tolerance_cm = max(
        1.0e-12, 64eps(Float64) * max(scale_cm, 1.0))
    incident_index = 0
    for index in 1:3
        if norm(candidate - positions[index]) <= singular_tolerance_cm
            incident_index = index
            break
        end
    end
    weight_sum = sum(weights)
    if incident_index != 0
        representative = incident_index
        residual = zero(SVector{3, Float64})
        coincident_weight = 0.0
        for index in 1:3
            displacement = positions[index] - positions[representative]
            distance_cm = norm(displacement)
            if distance_cm <= singular_tolerance_cm
                coincident_weight += weights[index]
            else
                residual += weights[index] * displacement / distance_cm
            end
        end
        normalized = max(norm(residual) - coincident_weight, 0.0) /
            weight_sum
        return (
            valid=normalized <= relative_kkt_tolerance,
            normalized_residual=normalized,
            endpoint=true)
    end

    gradient = zero(SVector{3, Float64})
    for index in 1:3
        displacement = candidate - positions[index]
        distance_cm = norm(displacement)
        distance_cm > singular_tolerance_cm || return (
            valid=false, normalized_residual=Inf, endpoint=false)
        gradient += weights[index] * displacement / distance_cm
    end
    normalized = norm(gradient) / weight_sum
    return (
        valid=normalized <= relative_kkt_tolerance,
        normalized_residual=normalized,
        endpoint=false)
end

@inline function _weighted_murray_junction_objective(
        candidate::SVector{3, Float64},
        positions::NTuple{3, SVector{3, Float64}},
        weights::NTuple{3, Float64})
    return sum(index -> weights[index] * norm(candidate - positions[index]),
        1:3; init=0.0)
end

"""
Certificate for the finite-lumen Murray junction used when the unconstrained
minimum coincides with (or lies too near) its parent anchor.

The actual parent segment, rather than a daughter-cluster centroid proxy, must
have length at least `minimum_parent_length_cm`.  On the active boundary
`norm(x-p0)=L`, first-order optimality requires the objective gradient to have
zero tangential component and a nonnegative outward multiplier.  The latter
condition proves that moving into the feasible exterior cannot reduce the
objective to first order.
"""
function _minimum_parent_sphere_junction_certificate(
        candidate::SVector{3, Float64},
        positions::NTuple{3, SVector{3, Float64}},
        weights::NTuple{3, Float64},
        minimum_parent_length_cm::Float64;
        relative_kkt_tolerance::Float64=1.0e-10)
    all(isfinite, candidate) || return (
        valid=false, normalized_tangential_residual=Inf,
        normalized_radial_multiplier=-Inf, radius_error_cm=Inf)
    isfinite(minimum_parent_length_cm) &&
        minimum_parent_length_cm >= DEGENERATE_SEGMENT_LENGTH_CM || error(
        "constrained Murray parent length is below the degenerate guard")
    isfinite(relative_kkt_tolerance) &&
        0.0 < relative_kkt_tolerance < 1.0 || error(
        "constrained Murray KKT tolerance must be finite and in (0, 1)")
    parent_offset = candidate - positions[1]
    parent_length_cm = norm(parent_offset)
    scale_cm = max(
        minimum_parent_length_cm,
        norm(positions[1] - positions[2]),
        norm(positions[1] - positions[3]),
        norm(positions[2] - positions[3]), 1.0)
    radius_tolerance_cm = max(
        4096eps(Float64) * scale_cm,
        4relative_kkt_tolerance * minimum_parent_length_cm)
    abs(parent_length_cm - minimum_parent_length_cm) <=
        radius_tolerance_cm || return (
        valid=false, normalized_tangential_residual=Inf,
        normalized_radial_multiplier=-Inf,
        radius_error_cm=abs(
            parent_length_cm - minimum_parent_length_cm))
    parent_length_cm > 0.0 || return (
        valid=false, normalized_tangential_residual=Inf,
        normalized_radial_multiplier=-Inf,
        radius_error_cm=minimum_parent_length_cm)
    normal = parent_offset / parent_length_cm
    gradient = weights[1] * normal
    coincident_daughter_weight = 0.0
    singular_tolerance_cm = max(
        1.0e-12, 64eps(Float64) * scale_cm)
    for index in 2:3
        displacement = candidate - positions[index]
        distance_cm = norm(displacement)
        if distance_cm <= singular_tolerance_cm
            coincident_daughter_weight += weights[index]
        else
            gradient += weights[index] * displacement / distance_cm
        end
    end
    radial_multiplier = dot(gradient, normal)
    tangential = gradient - radial_multiplier * normal
    weight_sum = sum(weights)
    tangential_norm = norm(tangential)
    uncancelled_tangential = max(
        tangential_norm - coincident_daughter_weight, 0.0)
    remaining_subgradient2 = max(
        coincident_daughter_weight^2 -
            min(tangential_norm, coincident_daughter_weight)^2, 0.0)
    maximum_feasible_radial_multiplier = radial_multiplier +
        sqrt(remaining_subgradient2)
    normalized_tangential = uncancelled_tangential / weight_sum
    normalized_radial = maximum_feasible_radial_multiplier / weight_sum
    return (
        valid=normalized_tangential <= relative_kkt_tolerance &&
            normalized_radial >= -relative_kkt_tolerance,
        normalized_tangential_residual=normalized_tangential,
        normalized_radial_multiplier=normalized_radial,
        radius_error_cm=abs(parent_length_cm - minimum_parent_length_cm),
    )
end

@inline function _minimum_parent_sphere_tangent_basis(
        normal::SVector{3, Float64})
    reference = if abs(normal[1]) <= abs(normal[2]) &&
            abs(normal[1]) <= abs(normal[3])
        SVector{3, Float64}(1.0, 0.0, 0.0)
    elseif abs(normal[2]) <= abs(normal[3])
        SVector{3, Float64}(0.0, 1.0, 0.0)
    else
        SVector{3, Float64}(0.0, 0.0, 1.0)
    end
    first = normalize(cross(normal, reference))
    second = cross(normal, first)
    return first, second
end

@inline function _round_finite_parent_point_outward(
        parent::SVector{3, Float64},
        candidate::SVector{3, Float64},
        minimum_parent_length_cm::Float64,
        coordinate_scale_cm::Float64)
    direction = candidate - parent
    direction_norm = norm(direction)
    direction_norm > 0.0 || error(
        "finite-parent rounding requires a nonzero direction")
    # A one-sided coordinate-scale guard keeps the stored Float64 edge on the
    # feasible side of the physical inequality after subtracting a nonzero
    # anatomical origin. It is far below the independent KKT radius tolerance.
    guarded_radius_cm = minimum_parent_length_cm +
        1024eps(Float64) * max(coordinate_scale_cm, 1.0)
    rounded = parent + guarded_radius_cm * (direction / direction_norm)
    norm(rounded - parent) >= minimum_parent_length_cm || error(
        "finite-parent outward rounding failed its one-sided length guard")
    return rounded
end

@inline function _roundoff_lexicographically_less(
        first::SVector{3, Float64}, second::SVector{3, Float64},
        coordinate_roundoff_cm::Float64)
    @inbounds for axis in 1:3
        first[axis] < second[axis] - coordinate_roundoff_cm && return true
        first[axis] > second[axis] + coordinate_roundoff_cm && return false
    end
    return false
end

"""
Analytic global solution for an equal-daughter degeneracy.

When `w_1 == w_2`, the triangle inequality gives

    w_1 (||x-p_1|| + ||x-p_2||) >= w_1 ||p_2-p_1||,

with equality at every point of the closed daughter-centroid segment. The
parent contribution is constant on the active guard sphere. Consequently,
each segment/sphere intersection is a global constrained minimum. This helper
computes those intersections by closest-point geometry and chooses the
lexicographically smallest one when there are two. The convention is invariant
to daughter ordering and changes no physical objective.
"""
function _equal_daughter_segment_sphere_minimum(
        positions::NTuple{3, SVector{3, Float64}},
        weights::NTuple{3, Float64},
        minimum_parent_length_cm::Float64;
        relative_kkt_tolerance::Float64=1.0e-10)
    weights[2] == weights[3] || return (
        found=false, candidate=positions[1], certificate=nothing,
        solution_count=0)
    parent = positions[1]
    first = positions[2]
    direction = positions[3] - first
    direction2 = dot(direction, direction)
    coordinate_scale_cm = maximum(norm, positions)
    singular_tolerance_cm = max(
        1.0e-12, 64eps(Float64) * max(coordinate_scale_cm, 1.0))
    if direction2 <= singular_tolerance_cm^2
        # Only the fully coincident three-site problem is direction-free. A
        # repeated daughter focus away from the parent has a unique radial
        # solution handled by the general circle solver.
        norm(first - parent) <= singular_tolerance_cm || return (
            found=false, candidate=parent, certificate=nothing,
            solution_count=0)
        trial = _round_finite_parent_point_outward(
            parent, parent - SVector{3, Float64}(1.0, 0.0, 0.0),
            minimum_parent_length_cm, coordinate_scale_cm)
        trial_certificate = _minimum_parent_sphere_junction_certificate(
            trial, positions, weights, minimum_parent_length_cm;
            relative_kkt_tolerance=relative_kkt_tolerance)
        return (
            found=trial_certificate.valid,
            candidate=trial,
            certificate=trial_certificate,
            solution_count=trial_certificate.valid ? typemax(Int) : 0)
    end

    projection_parameter = dot(parent - first, direction) / direction2
    closest = first + projection_parameter * direction
    closest_distance2 = dot(closest - parent, closest - parent)
    guarded_radius_cm = minimum_parent_length_cm +
        1024eps(Float64) * max(coordinate_scale_cm, 1.0)
    radius2 = guarded_radius_cm^2
    distance_roundoff2 = 4096eps(Float64) * max(
        radius2, closest_distance2, direction2, eps(Float64))
    closest_distance2 <= radius2 + distance_roundoff2 || return (
        found=false, candidate=parent, certificate=nothing,
        solution_count=0)
    parameter_offset = sqrt(max(
        radius2 - closest_distance2, 0.0) / direction2)
    parameter_tolerance = 4096eps(Float64) * max(
        abs(projection_parameter), parameter_offset, 1.0)
    candidates = SVector{3, Float64}[]
    certificates = Any[]
    for parameter in (
            projection_parameter - parameter_offset,
            projection_parameter + parameter_offset)
        -parameter_tolerance <= parameter <=
            1.0 + parameter_tolerance || continue
        clamped_parameter = clamp(parameter, 0.0, 1.0)
        point = first + clamped_parameter * direction
        trial = _round_finite_parent_point_outward(
            parent, point, minimum_parent_length_cm, coordinate_scale_cm)
        trial_certificate = _minimum_parent_sphere_junction_certificate(
            trial, positions, weights, minimum_parent_length_cm;
            relative_kkt_tolerance=relative_kkt_tolerance)
        trial_certificate.valid || continue
        all(existing -> norm(existing - trial) >
                8192eps(Float64) * max(coordinate_scale_cm, 1.0),
            candidates) || continue
        push!(candidates, trial)
        push!(certificates, trial_certificate)
    end
    isempty(candidates) && return (
        found=false, candidate=parent, certificate=nothing,
        solution_count=0)
    coordinate_roundoff_cm = 8192eps(Float64) * max(
        coordinate_scale_cm, 1.0)
    best_index = 1
    for index in 2:length(candidates)
        _roundoff_lexicographically_less(
            candidates[index], candidates[best_index],
            coordinate_roundoff_cm) &&
            (best_index = index)
    end
    return (
        found=true,
        candidate=candidates[best_index],
        certificate=certificates[best_index],
        solution_count=length(candidates),
    )
end

"""
Select one reproducible representative when the finite-parent problem has
multiple numerically indistinguishable certified minima.

The exterior-sphere constraint is nonconvex even though the Murray work
objective is convex. Exact bilateral symmetry can therefore produce two
antipodal global boundary minima. A solver-dependent choice between them can
move a junction by two guard radii while changing the objective only by
roundoff. We compare the accepted proposal with a small, order-independent set
of geometry-derived directions. A trial may replace it only when it passes the
same boundary KKT certificate and either has strictly lower work or is within
an explicit Float64 forward-error envelope. Equal-work trials use
lexicographic coordinates solely as a reproducibility convention; no KKT,
finite-lumen, Murray-load, or collision tolerance is relaxed.
"""
function _canonicalize_minimum_parent_sphere_candidate(
        candidate::SVector{3, Float64},
        certificate,
        positions::NTuple{3, SVector{3, Float64}},
        weights::NTuple{3, Float64},
        minimum_parent_length_cm::Float64;
        relative_kkt_tolerance::Float64=1.0e-10)
    certificate.valid || return (
        candidate=candidate, certificate=certificate,
        equal_work_tie=false, replaced=false, improved=false)
    analytic = _equal_daughter_segment_sphere_minimum(
        positions, weights, minimum_parent_length_cm;
        relative_kkt_tolerance=relative_kkt_tolerance)
    if analytic.found
        candidate_objective = _weighted_murray_junction_objective(
            candidate, positions, weights)
        analytic_objective = _weighted_murray_junction_objective(
            analytic.candidate, positions, weights)
        coordinate_scale_cm = maximum(norm, positions)
        objective_roundoff_cm = 512eps(Float64) * sum(weights) * max(
            minimum_parent_length_cm, coordinate_scale_cm, eps(Float64))
        return (
            candidate=analytic.candidate,
            certificate=analytic.certificate,
            equal_work_tie=analytic.solution_count > 1,
            replaced=analytic.candidate != candidate,
            improved=analytic_objective <
                candidate_objective - objective_roundoff_cm,
        )
    end
    parent = positions[1]
    coordinate_scale_cm = maximum(norm, positions)
    geometric_scale_cm = max(
        minimum_parent_length_cm,
        norm(positions[1] - positions[2]),
        norm(positions[1] - positions[3]),
        norm(positions[2] - positions[3]),
        eps(Float64))
    # The objective evaluates three weighted Euclidean distances. This bound
    # deliberately exceeds the accumulated error of their subtractions,
    # products, square roots, and additions, while remaining O(eps) rather
    # than a geometric modeling tolerance.
    objective_roundoff_cm = 512eps(Float64) * sum(weights) * max(
        geometric_scale_cm, coordinate_scale_cm, eps(Float64))
    coordinate_roundoff_cm = 8192eps(Float64) * max(
        coordinate_scale_cm, 1.0)
    singular_tolerance_cm = max(
        1.0e-12, 64eps(Float64) * max(geometric_scale_cm, 1.0))

    directions = SVector{3, Float64}[]
    function add_direction!(raw::SVector{3, Float64})
        raw_norm = norm(raw)
        raw_norm > singular_tolerance_cm || return
        direction = raw / raw_norm
        all(existing -> norm(existing - direction) > 256eps(Float64),
            directions) && push!(directions, direction)
        return
    end
    first_direction = positions[2] - parent
    second_direction = positions[3] - parent
    pull = zero(SVector{3, Float64})
    first_norm = norm(first_direction)
    second_norm = norm(second_direction)
    first_norm > singular_tolerance_cm &&
        (pull += weights[2] * first_direction / first_norm)
    second_norm > singular_tolerance_cm &&
        (pull += weights[3] * second_direction / second_norm)
    for direction in (
            first_direction, -first_direction,
            second_direction, -second_direction, pull, -pull,
            SVector{3, Float64}(1.0, 0.0, 0.0),
            SVector{3, Float64}(-1.0, 0.0, 0.0),
            SVector{3, Float64}(0.0, 1.0, 0.0),
            SVector{3, Float64}(0.0, -1.0, 0.0),
            SVector{3, Float64}(0.0, 0.0, 1.0),
            SVector{3, Float64}(0.0, 0.0, -1.0))
        add_direction!(direction)
    end

    best = candidate
    best_certificate = certificate
    best_objective = _weighted_murray_junction_objective(
        best, positions, weights)
    best_is_canonical_trial = false
    equal_work_tie = false
    improved = false
    for direction in directions
        trial = _round_finite_parent_point_outward(
            parent, parent + direction, minimum_parent_length_cm,
            coordinate_scale_cm)
        trial_certificate = _minimum_parent_sphere_junction_certificate(
            trial, positions, weights, minimum_parent_length_cm;
            relative_kkt_tolerance=relative_kkt_tolerance)
        trial_certificate.valid || continue
        trial_objective = _weighted_murray_junction_objective(
            trial, positions, weights)
        objective_difference = trial_objective - best_objective
        tied = abs(objective_difference) <= objective_roundoff_cm
        distinct = norm(trial - best) > coordinate_roundoff_cm
        choose = objective_difference < -objective_roundoff_cm ||
            (tied && (!best_is_canonical_trial ||
                _roundoff_lexicographically_less(
                    trial, best, coordinate_roundoff_cm)))
        if choose
            improved |= objective_difference < -objective_roundoff_cm
            equal_work_tie |= tied && distinct
            best = trial
            best_certificate = trial_certificate
            best_objective = trial_objective
            best_is_canonical_trial = true
        elseif tied && distinct
            equal_work_tie = true
        end
    end
    return (
        candidate=best,
        certificate=best_certificate,
        equal_work_tie=equal_work_tie,
        replaced=best != candidate,
        improved=improved,
    )
end

function _minimum_parent_circle_murray_junction(
        positions::NTuple{3, SVector{3, Float64}},
        weights::NTuple{3, Float64},
        minimum_parent_length_cm::Float64;
        relative_kkt_tolerance::Float64=1.0e-10)
    analytic = _equal_daughter_segment_sphere_minimum(
        positions, weights, minimum_parent_length_cm;
        relative_kkt_tolerance=relative_kkt_tolerance)
    analytic.found && return analytic.candidate, analytic.certificate
    parent = positions[1]
    first_direction = positions[2] - parent
    second_direction = positions[3] - parent
    scale_cm = max(norm(first_direction), norm(second_direction), 1.0)
    singular_tolerance_cm = max(1.0e-12, 64eps(Float64) * scale_cm)
    primary = norm(first_direction) > singular_tolerance_cm ?
        normalize(first_direction) :
        (norm(second_direction) > singular_tolerance_cm ?
            normalize(second_direction) :
            SVector{3, Float64}(1.0, 0.0, 0.0))
    transverse = second_direction - dot(second_direction, primary) * primary
    secondary = if norm(transverse) > singular_tolerance_cm
        normalize(transverse)
    else
        first(_minimum_parent_sphere_tangent_basis(primary))
    end
    @inline normal_at(theta::Float64) =
        cos(theta) * primary + sin(theta) * secondary

    function angular_derivative(theta_value::Float64)
        normal = normal_at(theta_value)
        tangent = -sin(theta_value) * primary +
            cos(theta_value) * secondary
        point = parent + minimum_parent_length_cm * normal
        velocity = minimum_parent_length_cm * tangent
        derivative = 0.0
        for index in 2:3
            displacement = point - positions[index]
            distance_cm = norm(displacement)
            distance_cm > singular_tolerance_cm || return NaN
            derivative += weights[index] *
                dot(displacement, velocity) / distance_cm
        end
        return derivative
    end
    # Enumerate every smooth negative-to-positive derivative crossing on the
    # periodic circle. The former single-best-grid-basin search could certify a
    # higher local boundary minimum when bilateral daughter geometry made two
    # basins nearly equal. The 64 intervals locate all smooth basins for this
    # two-focus circle objective; nonsmooth focus candidates are checked below.
    grid_count = 64
    step = 2pi / grid_count
    objective_roundoff_cm = 512eps(Float64) * sum(weights) * max(
        scale_cm, maximum(norm, positions), eps(Float64))
    coordinate_roundoff_cm = 8192eps(Float64) * max(
        maximum(norm, positions), 1.0)
    candidate = parent + minimum_parent_length_cm * primary
    candidate = _round_finite_parent_point_outward(
        parent, candidate, minimum_parent_length_cm, scale_cm)
    certificate = _minimum_parent_sphere_junction_certificate(
        candidate, positions, weights, minimum_parent_length_cm;
        relative_kkt_tolerance=relative_kkt_tolerance)
    best_objective = Inf
    found_stationary_minimum = false
    previous_theta = 0.0
    previous_derivative = angular_derivative(previous_theta)
    for index in 1:grid_count
        current_theta = index * step
        current_derivative = angular_derivative(current_theta)
        bracketed = isfinite(previous_derivative) &&
            isfinite(current_derivative) &&
            ((previous_derivative < 0.0 && current_derivative >= 0.0) ||
             (previous_derivative <= 0.0 && current_derivative > 0.0))
        if bracketed
            lower = previous_theta
            upper = current_theta
            for _ in 1:96
                midpoint = 0.5 * (lower + upper)
                derivative = angular_derivative(midpoint)
                isfinite(derivative) || break
                if derivative <= 0.0
                    lower = midpoint
                else
                    upper = midpoint
                end
            end
            theta = 0.5 * (lower + upper)
            trial = parent + minimum_parent_length_cm * normal_at(theta)
            trial = _round_finite_parent_point_outward(
                parent, trial, minimum_parent_length_cm, scale_cm)
            trial_certificate =
                _minimum_parent_sphere_junction_certificate(
                    trial, positions, weights, minimum_parent_length_cm;
                    relative_kkt_tolerance=relative_kkt_tolerance)
            trial_objective = _weighted_murray_junction_objective(
                trial, positions, weights)
            tied = abs(trial_objective - best_objective) <=
                objective_roundoff_cm
            if !found_stationary_minimum ||
                    trial_objective <
                        best_objective - objective_roundoff_cm ||
                    (tied && _roundoff_lexicographically_less(
                        trial, candidate, coordinate_roundoff_cm))
                candidate = trial
                certificate = trial_certificate
                best_objective = trial_objective
                found_stationary_minimum = true
            end
        end
        previous_theta = current_theta
        previous_derivative = current_derivative
    end
    if !found_stationary_minimum
        best_objective = _weighted_murray_junction_objective(
            candidate, positions, weights)
    end

    # A nonsmooth focus lying on the finite-parent sphere can be the exact
    # constrained minimizer. Include those two analytically known candidates;
    # the subgradient-aware certificate decides whether either is admissible.
    best = candidate
    best_certificate = certificate
    best_objective = _weighted_murray_junction_objective(
        best, positions, weights)
    for focus in positions[2:3]
        abs(norm(focus - parent) - minimum_parent_length_cm) <=
            4096eps(Float64) * scale_cm || continue
        trial = _round_finite_parent_point_outward(
            parent, focus, minimum_parent_length_cm, scale_cm)
        trial_certificate = _minimum_parent_sphere_junction_certificate(
            trial, positions, weights, minimum_parent_length_cm;
            relative_kkt_tolerance=relative_kkt_tolerance)
        trial_objective = _weighted_murray_junction_objective(
            trial, positions, weights)
        tied = abs(trial_objective - best_objective) <=
            objective_roundoff_cm
        if trial_objective < best_objective - objective_roundoff_cm ||
                (tied && _roundoff_lexicographically_less(
                    trial, best, coordinate_roundoff_cm))
            best = trial
            best_certificate = trial_certificate
            best_objective = trial_objective
        end
    end
    return best, best_certificate
end

"""
Minimize the unchanged Murray work objective outside the finite parent-lumen
exclusion ball.  When the unconstrained geometric median lies inside that ball,
the constrained optimum must lie on its sphere.  A safeguarded Riemannian
Newton solve explores deterministic physically meaningful starts; the result
does not enter construction unless the independent boundary KKT certificate
passes.
"""
function _minimum_parent_sphere_murray_junction(
        positions::NTuple{3, SVector{3, Float64}},
        weights::NTuple{3, Float64},
        minimum_parent_length_cm::Float64;
        unconstrained_candidate::Union{Nothing, SVector{3, Float64}}=nothing,
        maximum_iterations::Int=128,
        relative_kkt_tolerance::Float64=1.0e-10)
    maximum_iterations >= 1 || error(
        "constrained Murray iteration count must be positive")
    circle_candidate, circle_certificate =
        _minimum_parent_circle_murray_junction(
            positions, weights, minimum_parent_length_cm;
            relative_kkt_tolerance=relative_kkt_tolerance)
    circle_certificate.valid && return circle_candidate, circle_certificate
    parent = positions[1]
    scale_cm = max(
        norm(parent - positions[2]), norm(parent - positions[3]), 1.0)
    singular_tolerance_cm = max(1.0e-12, 64eps(Float64) * scale_cm)
    pull = zero(SVector{3, Float64})
    for index in 2:3
        displacement = positions[index] - parent
        distance_cm = norm(displacement)
        distance_cm > singular_tolerance_cm &&
            (pull += weights[index] * displacement / distance_cm)
    end
    starts = SVector{3, Float64}[]
    function add_start!(direction::SVector{3, Float64})
        length_cm = norm(direction)
        length_cm > singular_tolerance_cm || return
        normal = direction / length_cm
        all(existing -> norm(existing - normal) > 1.0e-12, starts) &&
            push!(starts, normal)
        return
    end
    add_start!(pull)
    unconstrained_candidate === nothing ||
        add_start!((unconstrained_candidate::SVector{3, Float64}) - parent)
    add_start!(positions[2] - parent)
    add_start!(positions[3] - parent)
    add_start!(weights[2] * (positions[2] - parent) +
        weights[3] * (positions[3] - parent))
    isempty(starts) && push!(starts, SVector{3, Float64}(1.0, 0.0, 0.0))

    weight_sum = sum(weights)
    best = parent + minimum_parent_length_cm * first(starts)
    best = _round_finite_parent_point_outward(
        parent, best, minimum_parent_length_cm, scale_cm)
    best_certificate = _minimum_parent_sphere_junction_certificate(
        best, positions, weights, minimum_parent_length_cm;
        relative_kkt_tolerance=relative_kkt_tolerance)
    best_objective = _weighted_murray_junction_objective(
        best, positions, weights)
    for initial_normal in starts
        normal = initial_normal
        candidate = parent + minimum_parent_length_cm * normal
        for _ in 1:maximum_iterations
            gradient = weights[1] * normal
            hessian = zero(SMatrix{3, 3, Float64, 9})
            valid_smooth_point = true
            for index in 2:3
                displacement = candidate - positions[index]
                distance_cm = norm(displacement)
                if distance_cm <= singular_tolerance_cm
                    valid_smooth_point = false
                    break
                end
                unit = displacement / distance_cm
                gradient += weights[index] * unit
                hessian += (weights[index] / distance_cm) *
                    (SMatrix{3, 3, Float64, 9}(I) -
                     unit * transpose(unit))
            end
            valid_smooth_point || break
            radial_multiplier = dot(gradient, normal)
            tangent = gradient - radial_multiplier * normal
            normalized_residual = norm(tangent) / weight_sum
            normalized_residual <= relative_kkt_tolerance &&
                radial_multiplier >= -relative_kkt_tolerance * weight_sum &&
                break

            first_basis, second_basis =
                _minimum_parent_sphere_tangent_basis(normal)
            constrained_hessian = hessian -
                (radial_multiplier / minimum_parent_length_cm) *
                    SMatrix{3, 3, Float64, 9}(I)
            h11 = dot(first_basis, constrained_hessian * first_basis)
            h12 = dot(first_basis, constrained_hessian * second_basis)
            h22 = dot(second_basis, constrained_hessian * second_basis)
            g1 = dot(tangent, first_basis)
            g2 = dot(tangent, second_basis)
            determinant = h11 * h22 - h12 * h12
            hessian_scale = max(abs(h11), abs(h12), abs(h22), 1.0)
            direction = if h11 > 0.0 && h22 > 0.0 &&
                    determinant > 256eps(Float64) * hessian_scale^2
                ((h22 * g1 - h12 * g2) / determinant) * first_basis +
                    ((-h12 * g1 + h11 * g2) / determinant) * second_basis
            else
                (minimum_parent_length_cm / weight_sum) * tangent
            end
            direction_norm = norm(direction)
            direction_norm > 0.0 && isfinite(direction_norm) || break
            objective = _weighted_murray_junction_objective(
                candidate, positions, weights)
            accepted = false
            alpha = 1.0
            for _ in 1:24
                raw_normal = normal -
                    (alpha / minimum_parent_length_cm) * direction
                raw_norm = norm(raw_normal)
                if raw_norm > singular_tolerance_cm
                    trial_normal = raw_normal / raw_norm
                    trial = parent + minimum_parent_length_cm * trial_normal
                    trial_objective = _weighted_murray_junction_objective(
                        trial, positions, weights)
                    if trial_objective <= objective
                        normal = trial_normal
                        candidate = trial
                        accepted = true
                        break
                    end
                end
                alpha *= 0.5
            end
            accepted || break
        end
        candidate = _round_finite_parent_point_outward(
            parent, candidate, minimum_parent_length_cm, scale_cm)
        certificate = _minimum_parent_sphere_junction_certificate(
            candidate, positions, weights, minimum_parent_length_cm;
            relative_kkt_tolerance=relative_kkt_tolerance)
        objective = _weighted_murray_junction_objective(
            candidate, positions, weights)
        if (certificate.valid && !best_certificate.valid) ||
                (certificate.valid == best_certificate.valid &&
                 (objective < best_objective ||
                  (objective == best_objective &&
                   _roundoff_lexicographically_less(
                       candidate, best,
                       8192eps(Float64) * max(
                           maximum(norm, positions), 1.0)))))
            best = candidate
            best_certificate = certificate
            best_objective = objective
        end
    end
    return best, best_certificate
end

@inline function _junction_matrix_point(
        points_cm::Matrix{Float64}, index::Int)
    return SVector{3, Float64}(
        points_cm[index, 1], points_cm[index, 2], points_cm[index, 3])
end

function _best_float64_kkt_neighbor(
        candidate::SVector{3, Float64},
        positions::NTuple{3, SVector{3, Float64}},
        weights::NTuple{3, Float64};
        relative_kkt_tolerance::Float64)
    best = candidate
    best_certificate = _weighted_geometric_median3_certificate(
        best, positions, weights;
        relative_kkt_tolerance=relative_kkt_tolerance)
    choices = ntuple(axis -> (
        prevfloat(candidate[axis]), candidate[axis],
        nextfloat(candidate[axis])), 3)
    for x in choices[1], y in choices[2], z in choices[3]
        trial = SVector{3, Float64}(x, y, z)
        certificate = _weighted_geometric_median3_certificate(
            trial, positions, weights;
            relative_kkt_tolerance=relative_kkt_tolerance)
        if certificate.normalized_residual <
                best_certificate.normalized_residual
            best = trial
            best_certificate = certificate
        end
    end
    return best, best_certificate
end

"""
Solve a batch of independent fixed-topology Murray bifurcations.

Rows of `anchors_cm`, `first_centroids_cm`, and `second_centroids_cm` define the
three work sites. CUDA is a proposer only. Every unconstrained row passes the
deterministic Float64 convex KKT/subgradient certificate. If that optimum would
make the *actual parent edge* shorter than its finite-lumen guard, construction
solves the same objective on the guard sphere and checks the boundary KKT
conditions. Daughter centroids are objective quadrature points, not physical
edge endpoints, so they are deliberately not used as surrogate length guards;
each real daughter edge receives this same parent-edge certificate when its own
level is constructed.
"""
function _batched_murray_bifurcation_points(
        anchors_cm::Matrix{Float64},
        first_centroids_cm::Matrix{Float64},
        second_centroids_cm::Matrix{Float64},
        first_counts::Vector{Int}, second_counts::Vector{Int},
        terminal_diameter_cm::Float64;
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf,
        maximum_gpu_iterations::Int=96,
        relative_kkt_tolerance::Float64=1.0e-10,
        minimum_incident_length_cm::Float64=DEGENERATE_SEGMENT_LENGTH_CM,
        minimum_incident_length_to_diameter_ratio::Float64=0.0,
        use_gpu::Bool=false,
        gpu_device_count::Int=1)
    junction_count = size(anchors_cm, 1)
    size(anchors_cm, 2) == 3 &&
        size(first_centroids_cm) == size(anchors_cm) &&
        size(second_centroids_cm) == size(anchors_cm) || error(
        "batched Murray junction coordinate matrices must be N by 3")
    length(first_counts) == junction_count &&
        length(second_counts) == junction_count || error(
        "batched Murray junction counts must match the coordinate rows")
    all(isfinite, anchors_cm) && all(isfinite, first_centroids_cm) &&
        all(isfinite, second_centroids_cm) || error(
        "batched Murray junction coordinates must be finite")
    all(>(0), first_counts) && all(>(0), second_counts) || error(
        "batched Murray daughter counts must be positive")
    junction_count <= typemax(Int32) || error(
        "batched Murray junction count exceeds Int32 GPU indexing")
    maximum_gpu_iterations >= 1 || error(
        "batched Murray GPU iteration count must be positive")
    isfinite(minimum_incident_length_cm) &&
        minimum_incident_length_cm >= DEGENERATE_SEGMENT_LENGTH_CM || error(
        "minimum Murray incident length is below the degenerate-edge guard")
    isfinite(minimum_incident_length_to_diameter_ratio) &&
        minimum_incident_length_to_diameter_ratio >= 0.0 || error(
        "minimum Murray incident length/diameter ratio must be finite and " *
        "nonnegative")
    gpu_device_count == 1 || error(
        "batched Murray construction requires exactly one visible GPU")
    _require_gpu_backend(use_gpu)
    junction_count == 0 && return (
        points_cm=zeros(Float64, 0, 3),
        requires_constrained_fallback=falses(0),
        audit=(valid=true, junction_count=0, backend=:empty,
            gpu_proposals=0, cpu_recomputations=0,
            high_precision_recomputations=0,
            cpu_constrained_recomputations=0,
            quarantined_degenerate_proposals=0,
            finite_parent_sphere_junctions=0,
            gpu_finite_parent_sphere_proposals=0,
            constrained_fallback_count=0,
            gpu_device_unconverged=0,
            endpoint_minimizers=0, maximum_normalized_kkt_residual=0.0,
            maximum_observed_kkt_residual=0.0,
            canonical_boundary_equal_work_ties=0,
            canonical_boundary_replacements=0,
            canonical_boundary_improvements=0,
            gpu_proposal_relative_kkt_tolerance=0.0,
            relative_kkt_tolerance=relative_kkt_tolerance,
            minimum_incident_length_to_diameter_ratio=
                minimum_incident_length_to_diameter_ratio))

    parent_minimum_lengths_cm = Vector{Float64}(undef, junction_count)
    for junction in 1:junction_count
        parent_minimum_lengths_cm[junction] = first(
            _murray_incident_minimum_lengths(
                first_counts[junction], second_counts[junction],
                terminal_diameter_cm;
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=transition_diameter_cm,
                absolute_minimum_cm=minimum_incident_length_cm,
                minimum_length_to_diameter_ratio=
                    minimum_incident_length_to_diameter_ratio))
    end
    proposed = if use_gpu
        result = _gpu_murray_bifurcation_points(
            anchors_cm, first_centroids_cm, second_centroids_cm,
            first_counts, second_counts, terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm,
            maximum_iterations=maximum_gpu_iterations,
            minimum_parent_lengths_cm=parent_minimum_lengths_cm,
            relative_kkt_tolerance=relative_kkt_tolerance)
        size(result.points_cm) == size(anchors_cm) || error(
            "GPU Murray junction solver returned the wrong matrix size")
        result
    else
        (points_cm=copy(anchors_cm), backend=:cpu_authoritative,
         constraint_active=falses(junction_count))
    end
    hasproperty(proposed, :constraint_active) || error(
        "Murray backend omitted the finite-parent constraint ledger")
    length(proposed.constraint_active) == junction_count || error(
        "Murray backend returned the wrong finite-parent ledger length")
    output = Matrix{Float64}(proposed.points_cm)
    cpu_recomputations = 0
    high_precision_recomputations = 0
    cpu_constrained_recomputations = 0
    quarantined_degenerate_proposals = 0
    endpoint_minimizers = 0
    canonical_boundary_equal_work_ties = 0
    canonical_boundary_replacements = 0
    canonical_boundary_improvements = 0
    finite_parent_sphere_junctions = 0
    gpu_finite_parent_sphere_proposals = 0
    maximum_residual = 0.0
    maximum_observed_residual = 0.0
    requires_constrained_fallback = falses(junction_count)
    for junction in 1:junction_count
        positions = (
            _junction_matrix_point(anchors_cm, junction),
            _junction_matrix_point(first_centroids_cm, junction),
            _junction_matrix_point(second_centroids_cm, junction))
        weights = _murray_junction_weights(
            first_counts[junction], second_counts[junction],
            terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
        minimum_parent_length_cm = parent_minimum_lengths_cm[junction]
        candidate = use_gpu ? _junction_matrix_point(output, junction) :
            _weighted_geometric_median3(positions, weights)
        constraint_active = Bool(proposed.constraint_active[junction])
        gpu_finite_parent_sphere_proposals += use_gpu && constraint_active
        unconstrained_certificate = nothing
        constrained_certificate = nothing
        accepted_certificate = false
        endpoint_minimum = false
        normalized_residual = Inf

        if constraint_active
            coordinate_scale_cm = maximum(norm, positions)
            candidate = _round_finite_parent_point_outward(
                positions[1], candidate, minimum_parent_length_cm,
                coordinate_scale_cm)
            constrained_certificate =
                _minimum_parent_sphere_junction_certificate(
                    candidate, positions, weights,
                    minimum_parent_length_cm;
                    relative_kkt_tolerance=relative_kkt_tolerance)
            accepted_certificate = constrained_certificate.valid
            normalized_residual =
                constrained_certificate.normalized_tangential_residual
        else
            unconstrained_certificate =
                _weighted_geometric_median3_certificate(
                    candidate, positions, weights;
                    relative_kkt_tolerance=relative_kkt_tolerance)
            accepted_certificate = unconstrained_certificate.valid &&
                norm(candidate - positions[1]) >=
                    minimum_parent_length_cm * (1.0 - 64eps(Float64))
            normalized_residual = unconstrained_certificate.normalized_residual
            endpoint_minimum = unconstrained_certificate.endpoint
        end

        if !accepted_certificate
            unconstrained = _weighted_geometric_median3(
                positions, weights; maximum_iterations=128)
            unconstrained_certificate =
                _weighted_geometric_median3_certificate(
                    unconstrained, positions, weights;
                    relative_kkt_tolerance=relative_kkt_tolerance)
            use_gpu && (cpu_recomputations += 1)
            if !unconstrained_certificate.valid
                unconstrained = _weighted_geometric_median3_high_precision(
                    positions, weights)
                unconstrained, unconstrained_certificate =
                    _best_float64_kkt_neighbor(
                        unconstrained, positions, weights;
                        relative_kkt_tolerance=relative_kkt_tolerance)
                high_precision_recomputations += 1
            end
            unconstrained_certificate.valid || error(
                "authoritative Murray junction $(junction) failed its convex " *
                "KKT certificate (normalized residual " *
                "$(unconstrained_certificate.normalized_residual)); " *
                "candidate=$(unconstrained), positions=$(positions), " *
                "weights=$(weights)")
            if norm(unconstrained - positions[1]) >=
                    minimum_parent_length_cm * (1.0 - 64eps(Float64))
                candidate = unconstrained
                constraint_active = false
                accepted_certificate = true
                endpoint_minimum = unconstrained_certificate.endpoint
                normalized_residual =
                    unconstrained_certificate.normalized_residual
            else
                candidate, constrained_certificate =
                    _minimum_parent_sphere_murray_junction(
                        positions, weights, minimum_parent_length_cm;
                        unconstrained_candidate=unconstrained,
                        maximum_iterations=max(128, maximum_gpu_iterations),
                        relative_kkt_tolerance=relative_kkt_tolerance)
                cpu_constrained_recomputations += 1
                constraint_active = true
                endpoint_minimum = false
                accepted_certificate = constrained_certificate.valid
                normalized_residual =
                    constrained_certificate.normalized_tangential_residual
            end
        end
        if constraint_active
            if accepted_certificate
                canonical =
                    _canonicalize_minimum_parent_sphere_candidate(
                        candidate, constrained_certificate,
                        positions, weights, minimum_parent_length_cm;
                        relative_kkt_tolerance=relative_kkt_tolerance)
                candidate = canonical.candidate
                constrained_certificate = canonical.certificate
                normalized_residual = constrained_certificate.
                    normalized_tangential_residual
                canonical_boundary_equal_work_ties +=
                    canonical.equal_work_tie
                canonical_boundary_replacements += canonical.replaced
                canonical_boundary_improvements += canonical.improved
            end
            finite_parent_sphere_junctions += 1
        end
        if !accepted_certificate
            # A failed boundary certificate is not guessed. The caller must
            # construct this edge through its exact constrained router.
            requires_constrained_fallback[junction] = true
            quarantined_degenerate_proposals += 1
        end
        @inbounds begin
            output[junction, 1] = candidate[1]
            output[junction, 2] = candidate[2]
            output[junction, 3] = candidate[3]
        end
        if accepted_certificate
            endpoint_minimizers += endpoint_minimum
            maximum_residual = max(
                maximum_residual, normalized_residual)
        end
        maximum_observed_residual = max(
            maximum_observed_residual, normalized_residual)
        !requires_constrained_fallback[junction] &&
            norm(candidate - positions[1]) <
                minimum_parent_length_cm * (1.0 - 64eps(Float64)) && error(
            "finite-parent Murray certificate admitted a short actual edge")
    end
    return (
        points_cm=output,
        requires_constrained_fallback=requires_constrained_fallback,
        audit=(
            valid=true,
            junction_count=junction_count,
            backend=Symbol(proposed.backend),
            gpu_proposals=use_gpu ? junction_count : 0,
            cpu_recomputations=cpu_recomputations,
            high_precision_recomputations=high_precision_recomputations,
            cpu_constrained_recomputations=cpu_constrained_recomputations,
            quarantined_degenerate_proposals=
                quarantined_degenerate_proposals,
            finite_parent_sphere_junctions=
                finite_parent_sphere_junctions,
            gpu_finite_parent_sphere_proposals=
                gpu_finite_parent_sphere_proposals,
            constrained_fallback_count=count(requires_constrained_fallback),
            gpu_device_unconverged=use_gpu &&
                hasproperty(proposed, :device_status) ?
                count(==(UInt8(0)), proposed.device_status) : 0,
            endpoint_minimizers=endpoint_minimizers,
            maximum_normalized_kkt_residual=maximum_residual,
            maximum_observed_kkt_residual=maximum_observed_residual,
            canonical_boundary_equal_work_ties=
                canonical_boundary_equal_work_ties,
            canonical_boundary_replacements=
                canonical_boundary_replacements,
            canonical_boundary_improvements=
                canonical_boundary_improvements,
            gpu_proposal_relative_kkt_tolerance=use_gpu &&
                hasproperty(proposed,
                    :proposal_relative_kkt_tolerance) ?
                Float64(proposed.proposal_relative_kkt_tolerance) : 0.0,
            relative_kkt_tolerance=relative_kkt_tolerance,
            minimum_incident_length_to_diameter_ratio=
                minimum_incident_length_to_diameter_ratio,
        ),
    )
end

"""
Order terminal identifiers spatially inside each already prescribed portal
group.

The high bits encode the immutable group, the middle bits encode a group-local
Morton cell, and the low bits encode the globally unique terminal id. Thus one
integer sort cannot move demand between portals and has a deterministic exact
tie break. CUDA performs only the superlinear integer sort; CPU verification
proves membership, uniqueness, and conservation.
"""
function _grouped_local_morton_order(
        terminal_points_cm::Matrix{Float64},
        group_offsets, terminal_permutation;
        use_gpu::Bool=false,
        gpu_device_count::Int=1)
    terminal_count = size(terminal_points_cm, 1)
    size(terminal_points_cm, 2) == 3 || error(
        "grouped Morton terminal points must have three columns")
    all(isfinite, terminal_points_cm) || error(
        "grouped Morton terminal points must be finite")
    offsets = Int.(group_offsets)
    permutation = Int.(terminal_permutation)
    group_count = length(offsets) - 1
    group_count >= 1 || error(
        "grouped Morton ordering requires at least one portal group")
    length(permutation) == terminal_count || error(
        "grouped Morton permutation must include every terminal")
    offsets[1] == 1 && offsets[end] == terminal_count + 1 || error(
        "grouped Morton offsets are invalid")
    all(group -> offsets[group] < offsets[group + 1], 1:group_count) ||
        error("grouped Morton portal groups must be nonempty")
    all(group -> offsets[group] <= offsets[group + 1], 1:group_count) ||
        error("grouped Morton offsets must be monotone")
    terminal_count <= typemax(Int32) || error(
        "grouped Morton terminal count exceeds Int32")
    gpu_device_count == 1 || error(
        "grouped Morton ordering requires exactly one visible GPU")
    _require_gpu_backend(use_gpu)

    owner_by_terminal = zeros(Int32, terminal_count)
    seen = falses(terminal_count)
    for group in 1:group_count
        for position in offsets[group]:(offsets[group + 1] - 1)
            terminal = permutation[position]
            1 <= terminal <= terminal_count || error(
                "grouped Morton permutation contains an invalid terminal")
            seen[terminal] && error(
                "grouped Morton permutation duplicates terminal $(terminal)")
            seen[terminal] = true
            owner_by_terminal[terminal] = Int32(group)
        end
    end
    all(seen) || error("grouped Morton permutation omits a terminal")

    terminal_bits = max(1,
        64 - leading_zeros(UInt64(terminal_count)))
    group_bits = max(1,
        64 - leading_zeros(UInt64(max(group_count - 1, 1))))
    coordinate_bits = min(20, (64 - terminal_bits - group_bits) ÷ 3)
    coordinate_bits >= 6 || error(
        "portal/terminal identifiers leave fewer than six local Morton bits " *
        "per coordinate")
    coordinate_mask = (UInt64(1) << coordinate_bits) - UInt64(1)
    terminal_mask = (UInt64(1) << terminal_bits) - UInt64(1)
    spatial_bits = 3coordinate_bits
    group_shift = terminal_bits + spatial_bits
    keys = Vector{UInt64}(undef, terminal_count)
    lower = Matrix{Float64}(undef, group_count, 3)
    upper = Matrix{Float64}(undef, group_count, 3)

    Threads.@threads for group in 1:group_count
        first_position = offsets[group]
        last_position = offsets[group + 1] - 1
        first_terminal = permutation[first_position]
        @inbounds for axis in 1:3
            lo = terminal_points_cm[first_terminal, axis]
            hi = lo
            for position in (first_position + 1):last_position
                coordinate = terminal_points_cm[permutation[position], axis]
                lo = min(lo, coordinate)
                hi = max(hi, coordinate)
            end
            lower[group, axis] = lo
            upper[group, axis] = hi
        end
        for position in first_position:last_position
            terminal = permutation[position]
            @inbounds begin
                qx = _planned_quantized_coordinate(
                    terminal_points_cm[terminal, 1], lower[group, 1],
                    upper[group, 1], coordinate_mask)
                qy = _planned_quantized_coordinate(
                    terminal_points_cm[terminal, 2], lower[group, 2],
                    upper[group, 2], coordinate_mask)
                qz = _planned_quantized_coordinate(
                    terminal_points_cm[terminal, 3], lower[group, 3],
                    upper[group, 3], coordinate_mask)
                spatial_code = _planned_morton_code(
                    qx, qy, qz, coordinate_bits)
                keys[position] =
                    (UInt64(group - 1) << group_shift) |
                    (spatial_code << terminal_bits) | UInt64(terminal)
            end
        end
    end
    sorted_result = if use_gpu && terminal_count >= 4_096
        _gpu_sort_unique_spatial_keys(keys, gpu_device_count)
    else
        (keys=sort!(keys), backend=:cpu_uint64_sort)
    end
    sorted_keys = sorted_result.keys
    length(sorted_keys) == terminal_count || error(
        "grouped Morton key sort returned the wrong count")
    ordered = Vector{Int32}(undef, terminal_count)
    fill!(seen, false)
    for position in eachindex(sorted_keys)
        key = sorted_keys[position]
        terminal = Int(key & terminal_mask)
        group = Int(key >> group_shift) + 1
        1 <= terminal <= terminal_count || error(
            "grouped Morton key decoded an invalid terminal")
        1 <= group <= group_count || error(
            "grouped Morton key decoded an invalid group")
        Int(owner_by_terminal[terminal]) == group || error(
            "grouped Morton sort moved a terminal between portal groups")
        seen[terminal] && error(
            "grouped Morton sort duplicated terminal $(terminal)")
        seen[terminal] = true
        ordered[position] = Int32(terminal)
    end
    all(seen) || error("grouped Morton sort omitted a terminal")
    for group in 1:group_count
        all(position -> owner_by_terminal[Int(ordered[position])] == group,
            offsets[group]:(offsets[group + 1] - 1)) || error(
            "grouped Morton output range does not match its portal")
    end
    return (
        terminal_permutation=ordered,
        group_offsets=Int32.(offsets),
        audit=(
            valid=true,
            terminal_count=terminal_count,
            group_count=group_count,
            coordinate_bits=coordinate_bits,
            backend=Symbol(sorted_result.backend),
            membership_conserved=true,
        ),
    )
end

@inline function _neumaier_add(
        total::Float64, correction::Float64, value::Float64)
    next_total = total + value
    next_correction = if abs(total) >= abs(value)
        correction + (total - next_total) + value
    else
        correction + (value - next_total) + total
    end
    return next_total, next_correction
end

"""
Stable CPU reference for disjoint hierarchy-range centroids.

Subtracting two global Float64 prefix sums loses distal-cluster coordinates
once the prefix contains millions of heart-scale values.  Each level instead
reduces every terminal exactly once into its own daughter range with compensated
summation.  CUDA implements the same mathematical reduction on resident input;
this CPU path is the deterministic non-GPU reference.
"""
function _ordered_terminal_range_centroids_cpu(
        terminal_points_cm::Matrix{Float64},
        terminal_permutation::Vector{Int32},
        range_first::Vector{Int32}, range_last::Vector{Int32})
    length(range_first) == length(range_last) || error(
        "ordered centroid range endpoints have unequal lengths")
    range_count = length(range_first)
    centroids_cm = Matrix{Float64}(undef, range_count, 3)
    Threads.@threads for range in 1:range_count
        first_position = Int(range_first[range])
        last_position = Int(range_last[range])
        1 <= first_position <= last_position <=
            length(terminal_permutation) || error(
            "ordered centroid range is outside the terminal permutation")
        count = last_position - first_position + 1
        @inbounds for axis in 1:3
            total = 0.0
            correction = 0.0
            for position in first_position:last_position
                terminal = Int(terminal_permutation[position])
                total, correction = _neumaier_add(
                    total, correction,
                    terminal_points_cm[terminal, axis])
            end
            centroids_cm[range, axis] = (total + correction) / count
        end
    end
    return (
        centroids_cm=centroids_cm,
        backend=:cpu_compensated_disjoint_ranges,
    )
end

"""
Construct an implicit balanced binary forest breadth-first from prescribed
portal ranges.

This routine establishes deterministic topology, exact integer subtree loads,
Murray diameters, stable compensated centroids, and CPU-certified minimum-work
junctions. Terminal coordinates and their permutation remain resident on CUDA;
only compact disjoint ranges change between levels. It emits one level at a
time through `level_sink`, allowing incremental checkpoints/output instead of
retaining the complete schedule. The emitted straight geometry still requires
prospective domain, outlet-access, fixed-anatomy, self-clearance, and
artery/vein capsule acceptance. Finite parent lumens are resolved during the
junction solve by a boundary-constrained Murray KKT problem. Edge contraction
is retained only as an explicitly requested legacy diagnostic and is disabled
for binary production construction.
"""
function _stream_level_synchronous_murray_hierarchy(
        terminal_points_cm::Matrix{Float64},
        portal_points_cm::Matrix{Float64},
        group_offsets, terminal_permutation,
        terminal_diameter_cm::Float64;
        portal_vertex_ids=nothing,
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf,
        minimum_branch_length_cm::Float64=DEGENERATE_SEGMENT_LENGTH_CM,
        minimum_branch_length_to_diameter_ratio::Float64=0.5,
        contract_unresolved_junctions::Bool=false,
        prospective_level_clearance::Bool=false,
        prospective_domain::Union{Nothing, VoxelShellDomain}=nothing,
        prospective_obstacle_shards=(),
        prospective_clearance_grid_cell_size_cm::Float64=0.08,
        prospective_domain_use_gpu::Bool=false,
        relative_kkt_tolerance::Float64=1.0e-10,
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        materialize::Bool=false,
        level_sink=nothing)
    terminal_count = size(terminal_points_cm, 1)
    size(terminal_points_cm, 2) == 3 || error(
        "level-synchronous terminal points must have three columns")
    size(portal_points_cm, 2) == 3 || error(
        "level-synchronous portal points must have three columns")
    all(isfinite, terminal_points_cm) && all(isfinite, portal_points_cm) ||
        error("level-synchronous hierarchy coordinates must be finite")
    offsets = Int.(group_offsets)
    permutation = Int32.(terminal_permutation)
    group_count = size(portal_points_cm, 1)
    length(offsets) == group_count + 1 || error(
        "level-synchronous portal offsets do not match portal points")
    offsets[1] == 1 && offsets[end] == terminal_count + 1 || error(
        "level-synchronous portal offsets are invalid")
    all(group -> offsets[group] < offsets[group + 1], 1:group_count) ||
        error("level-synchronous portal groups must be nonempty")
    length(permutation) == terminal_count || error(
        "level-synchronous terminal permutation has the wrong length")
    seen_terminals = falses(terminal_count)
    for terminal32 in permutation
        terminal = Int(terminal32)
        1 <= terminal <= terminal_count || error(
            "level-synchronous terminal permutation has an invalid id")
        seen_terminals[terminal] && error(
            "level-synchronous terminal permutation duplicates terminal " *
            "$(terminal)")
        seen_terminals[terminal] = true
    end
    all(seen_terminals) || error(
        "level-synchronous terminal permutation omits a terminal")
    resolved_portal_vertex_ids = portal_vertex_ids === nothing ?
        Int32.(1:group_count) : Int32.(portal_vertex_ids)
    length(resolved_portal_vertex_ids) == group_count || error(
        "level-synchronous portal vertex ids must match portal groups")
    all(>(Int32(0)), resolved_portal_vertex_ids) || error(
        "level-synchronous portal vertex ids must be positive")
    portal_vertex_count = Int(maximum(
        resolved_portal_vertex_ids; init=Int32(0)))
    sort!(unique!(Int.(copy(resolved_portal_vertex_ids)))) ==
        collect(1:portal_vertex_count) || error(
        "level-synchronous portal vertex ids must be contiguous from one")
    portal_outdegree = zeros(Int, portal_vertex_count)
    for vertex32 in resolved_portal_vertex_ids
        portal_outdegree[Int(vertex32)] += 1
    end
    maximum(portal_outdegree; init=0) <= 2 || error(
        "level-synchronous shared portal would exceed binary outdegree")
    isfinite(minimum_branch_length_cm) &&
        minimum_branch_length_cm >= DEGENERATE_SEGMENT_LENGTH_CM || error(
        "minimum hierarchy branch length is below the degenerate-edge guard")
    isfinite(minimum_branch_length_to_diameter_ratio) &&
        minimum_branch_length_to_diameter_ratio >= 0.0 || error(
        "minimum hierarchy branch length/diameter ratio must be finite and " *
        "nonnegative")
    !prospective_level_clearance ||
        (isfinite(prospective_clearance_grid_cell_size_cm) &&
         prospective_clearance_grid_cell_size_cm > 0.0) || error(
        "prospective hierarchy clearance cell size must be finite and positive")
    prospective_domain_use_gpu && !prospective_level_clearance && error(
        "prospective GPU domain screening requires level clearance")
    gpu_device_count == 1 || error(
        "level-synchronous hierarchy requires exactly one visible GPU")
    _require_gpu_backend(use_gpu)

    centroid_state = use_gpu ?
        _gpu_init_ordered_terminal_centroid_state(
            terminal_points_cm, permutation) : nothing
    centroid_backend = :uninitialized
    centroid_batches = 0
    task_first = Int32[offsets[group] for group in 1:group_count]
    task_last = Int32[offsets[group + 1] - 1 for group in 1:group_count]
    task_anchor = copy(portal_points_cm)
    task_anchor_vertex = copy(resolved_portal_vertex_ids)
    task_group = Int32.(1:group_count)
    next_internal_vertex = portal_vertex_count + 1
    terminal_vertex_offset = terminal_count
    emitted_edges = 0
    fallback_edges = 0
    level = 0
    maximum_kkt_residual = 0.0
    cpu_recomputations = 0
    high_precision_recomputations = 0
    cpu_constrained_recomputations = 0
    finite_parent_sphere_junctions = 0
    gpu_finite_parent_sphere_proposals = 0
    gpu_device_unconverged = 0
    canonical_boundary_equal_work_ties = 0
    canonical_boundary_replacements = 0
    canonical_boundary_improvements = 0
    contracted_internal_edges = 0
    prospective_clearance_seconds = 0.0
    prospective_initial_rejections = 0
    prospective_domain_rejections = 0
    prospective_incident_conflicts = 0
    prospective_nonincident_conflicts = 0
    prospective_device_positive_pairs = 0
    prospective_grid_entries = Int64(0)
    prospective_committed_rejections = 0
    prospective_committed_nonincident_conflicts = 0
    prospective_committed_incident_conflicts = 0
    prospective_committed_device_positive_pairs = 0
    prospective_committed_grid_entries = Int64(0)
    committed_straight_shards = Any[shard for shard in
        prospective_obstacle_shards]
    initial_obstacle_shard_count = length(committed_straight_shards)
    materialized_levels = NamedTuple[]

    try
    while !isempty(task_first)
        level += 1
        task_count = length(task_first)
        internal_tasks = Int[]
        junction_row_by_task = zeros(Int, task_count)
        for task in 1:task_count
            Int(task_last[task]) > Int(task_first[task]) &&
                push!(internal_tasks, task)
        end
        junction_count = length(internal_tasks)
        anchors = Matrix{Float64}(undef, junction_count, 3)
        first_centroids = similar(anchors)
        second_centroids = similar(anchors)
        first_counts = Vector{Int}(undef, junction_count)
        second_counts = Vector{Int}(undef, junction_count)
        centroid_range_first = Vector{Int32}(undef, 2junction_count)
        centroid_range_last = similar(centroid_range_first)
        for (row, task) in enumerate(internal_tasks)
            first_position = Int(task_first[task])
            last_position = Int(task_last[task])
            count = last_position - first_position + 1
            first_count = count ÷ 2
            split_position = first_position + first_count - 1
            @inbounds begin
                anchors[row, :] .= @view task_anchor[task, :]
                first_counts[row] = first_count
                second_counts[row] = count - first_count
                centroid_range_first[2row - 1] = Int32(first_position)
                centroid_range_last[2row - 1] = Int32(split_position)
                centroid_range_first[2row] = Int32(split_position + 1)
                centroid_range_last[2row] = Int32(last_position)
            end
            junction_row_by_task[task] = row
        end
        centroid_result = if junction_count == 0
            (centroids_cm=zeros(Float64, 0, 3), backend=:empty)
        elseif use_gpu
            _gpu_ordered_terminal_range_centroids!(
                centroid_state, centroid_range_first, centroid_range_last)
        else
            _ordered_terminal_range_centroids_cpu(
                terminal_points_cm, permutation,
                centroid_range_first, centroid_range_last)
        end
        size(centroid_result.centroids_cm) == (2junction_count, 3) ||
            error("ordered centroid backend returned the wrong matrix size")
        if junction_count > 0
            first_centroids .= @view centroid_result.centroids_cm[1:2:end, :]
            second_centroids .= @view centroid_result.centroids_cm[2:2:end, :]
            centroid_batches += 1
            batch_backend = Symbol(centroid_result.backend)
            centroid_backend === :uninitialized &&
                (centroid_backend = batch_backend)
            centroid_backend == batch_backend || error(
                "ordered centroid backend changed within one hierarchy")
        end
        junction_result = _batched_murray_bifurcation_points(
            anchors, first_centroids, second_centroids,
            first_counts, second_counts, terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm,
            relative_kkt_tolerance=relative_kkt_tolerance,
            minimum_incident_length_cm=minimum_branch_length_cm,
            minimum_incident_length_to_diameter_ratio=
                minimum_branch_length_to_diameter_ratio,
            use_gpu=use_gpu,
            gpu_device_count=gpu_device_count)
        maximum_kkt_residual = max(maximum_kkt_residual,
            junction_result.audit.maximum_normalized_kkt_residual)
        cpu_recomputations += junction_result.audit.cpu_recomputations
        high_precision_recomputations +=
            junction_result.audit.high_precision_recomputations
        cpu_constrained_recomputations +=
            junction_result.audit.cpu_constrained_recomputations
        finite_parent_sphere_junctions +=
            junction_result.audit.finite_parent_sphere_junctions
        gpu_finite_parent_sphere_proposals +=
            junction_result.audit.gpu_finite_parent_sphere_proposals
        gpu_device_unconverged +=
            junction_result.audit.gpu_device_unconverged
        canonical_boundary_equal_work_ties +=
            junction_result.audit.canonical_boundary_equal_work_ties
        canonical_boundary_replacements +=
            junction_result.audit.canonical_boundary_replacements
        canonical_boundary_improvements +=
            junction_result.audit.canonical_boundary_improvements

        starts_cm = copy(task_anchor)
        stops_cm = Matrix{Float64}(undef, task_count, 3)
        start_vertices = copy(task_anchor_vertex)
        end_vertices = Vector{Int32}(undef, task_count)
        terminal_counts = Vector{Int}(undef, task_count)
        diameters_cm = Vector{Float64}(undef, task_count)
        terminal_edges = falses(task_count)
        emit_edge = trues(task_count)
        contracted_edges = falses(task_count)
        requires_constrained_fallback = falses(task_count)
        next_task_count = 2junction_count
        next_first = Vector{Int32}(undef, next_task_count)
        next_last = Vector{Int32}(undef, next_task_count)
        next_anchor = Matrix{Float64}(undef, next_task_count, 3)
        next_anchor_vertex = Vector{Int32}(undef, next_task_count)
        next_group = Vector{Int32}(undef, next_task_count)
        next_position = 1
        for task in 1:task_count
            first_position = Int(task_first[task])
            last_position = Int(task_last[task])
            count = last_position - first_position + 1
            terminal_counts[task] = count
            diameters_cm[task] = murray_diameter_from_terminals(
                count, terminal_diameter_cm;
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=transition_diameter_cm)
            if count == 1
                terminal = Int(permutation[first_position])
                @inbounds stops_cm[task, :] .=
                    @view terminal_points_cm[terminal, :]
                end_vertices[task] = Int32(terminal_vertex_offset + terminal)
                terminal_edges[task] = true
                edge_length_cm = norm(SVector{3, Float64}(
                    @view(stops_cm[task, :])) - SVector{3, Float64}(
                    @view(starts_cm[task, :])))
                requires_constrained_fallback[task] =
                    edge_length_cm < max(
                        minimum_branch_length_cm,
                        minimum_branch_length_to_diameter_ratio *
                            diameters_cm[task])
                continue
            end

            row = junction_row_by_task[task]
            desired_junction = SVector{3, Float64}(
                @view junction_result.points_cm[row, :])
            anchor = SVector{3, Float64}(@view task_anchor[task, :])
            unresolved_length_cm = max(
                minimum_branch_length_cm,
                minimum_branch_length_to_diameter_ratio *
                    diameters_cm[task])
            contract_edge = contract_unresolved_junctions &&
                norm(desired_junction - anchor) < unresolved_length_cm
            junction = contract_edge ? anchor : desired_junction
            @inbounds stops_cm[task, :] .= junction
            junction_vertex = if contract_edge
                emit_edge[task] = false
                contracted_edges[task] = true
                contracted_internal_edges += 1
                Int(task_anchor_vertex[task])
            else
                vertex = next_internal_vertex
                next_internal_vertex += 1
                vertex
            end
            end_vertices[task] = Int32(junction_vertex)
            split_position = first_position + first_counts[row] - 1
            requires_constrained_fallback[task] = !contract_edge &&
                junction_result.requires_constrained_fallback[row]

            next_first[next_position] = Int32(first_position)
            next_last[next_position] = Int32(split_position)
            next_anchor[next_position, :] .= junction
            next_anchor_vertex[next_position] = Int32(junction_vertex)
            next_group[next_position] = task_group[task]
            next_position += 1
            next_first[next_position] = Int32(split_position + 1)
            next_last[next_position] = Int32(last_position)
            next_anchor[next_position, :] .= junction
            next_anchor_vertex[next_position] = Int32(junction_vertex)
            next_group[next_position] = task_group[task]
            next_position += 1
        end
        next_position == next_task_count + 1 || error(
            "level-synchronous child schedule is incomplete")
        actual_edge_length_guard_count = count(1:task_count) do task
            start_point = SVector{3, Float64}(@view starts_cm[task, :])
            stop_point = SVector{3, Float64}(@view stops_cm[task, :])
            norm(stop_point - start_point) < max(
                minimum_branch_length_cm,
                minimum_branch_length_to_diameter_ratio *
                    diameters_cm[task])
        end
        emitted_indices = findall(emit_edge)
        level_starts_cm = starts_cm[emitted_indices, :]
        level_stops_cm = stops_cm[emitted_indices, :]
        level_start_vertices = start_vertices[emitted_indices]
        level_end_vertices = end_vertices[emitted_indices]
        level_terminal_counts = terminal_counts[emitted_indices]
        level_diameters_cm = diameters_cm[emitted_indices]
        level_portal_groups = task_group[emitted_indices]
        level_terminal_edges = terminal_edges[emitted_indices]
        initial_level_fallback =
            requires_constrained_fallback[emitted_indices]
        prospective_result = nothing
        level_seconds = 0.0
        if prospective_level_clearance
            started_at = time_ns()
            prospective_result = _prospective_level_segment_batch(
                level_starts_cm, level_stops_cm,
                0.5 .* level_diameters_cm,
                level_start_vertices, level_end_vertices,
                initial_level_fallback;
                domain=prospective_domain,
                obstacle_shards=committed_straight_shards,
                grid_cell_size_cm=
                    prospective_clearance_grid_cell_size_cm,
                use_gpu=use_gpu,
                gpu_device_count=gpu_device_count,
                domain_use_gpu=prospective_domain_use_gpu)
            level_seconds = (time_ns() - started_at) / 1.0e9
            prospective_clearance_seconds += level_seconds
            prospective_initial_rejections +=
                prospective_result.audit.initially_rejected_count
            prospective_domain_rejections +=
                prospective_result.audit.domain_rejected_count
            prospective_incident_conflicts +=
                prospective_result.audit.incident_conflict_pairs
            prospective_nonincident_conflicts +=
                prospective_result.audit.nonincident_conflict_pairs
            prospective_device_positive_pairs +=
                prospective_result.audit.device_positive_pairs
            prospective_grid_entries +=
                prospective_result.audit.grid_entries
            prospective_committed_rejections +=
                prospective_result.audit.committed_rejected_count
            prospective_committed_nonincident_conflicts +=
                prospective_result.audit.committed_nonincident_conflict_pairs
            prospective_committed_incident_conflicts +=
                prospective_result.audit.committed_incident_conflict_pairs
            prospective_committed_device_positive_pairs +=
                prospective_result.audit.committed_device_positive_pairs
            prospective_committed_grid_entries +=
                prospective_result.audit.committed_grid_entries
        end
        final_level_fallback = prospective_result === nothing ?
            initial_level_fallback : prospective_result.rejected
        if prospective_result !== nothing && any(prospective_result.selected)
            accepted = findall(prospective_result.selected)
            push!(committed_straight_shards, (
                starts_cm=level_starts_cm[accepted, :],
                stops_cm=level_stops_cm[accepted, :],
                radii_cm=0.5 .* level_diameters_cm[accepted],
                start_vertices=level_start_vertices[accepted],
                end_vertices=level_end_vertices[accepted],
            ))
        end
        level_fallbacks = count(final_level_fallback)
        fallback_edges += level_fallbacks
        emitted_edges += length(emitted_indices)
        level_payload = (
            level=level,
            starts_cm=level_starts_cm,
            stops_cm=level_stops_cm,
            start_vertices=level_start_vertices,
            end_vertices=level_end_vertices,
            terminal_counts=level_terminal_counts,
            diameters_cm=level_diameters_cm,
            portal_groups=level_portal_groups,
            terminal_edges=level_terminal_edges,
            requires_constrained_fallback=final_level_fallback,
            audit=(
                valid=true,
                task_count=task_count,
                edge_count=length(emitted_indices),
                junction_count=junction_count,
                terminal_edge_count=count(terminal_edges[emitted_indices]),
                contracted_internal_edge_count=count(contracted_edges),
                constrained_fallback_count=level_fallbacks,
                actual_edge_length_guard_count=
                    actual_edge_length_guard_count,
                prospective_clearance_seconds=
                    prospective_result === nothing ? 0.0 : level_seconds,
                prospective_same_level_audit=
                    prospective_result === nothing ? nothing :
                    prospective_result.audit,
                junction_audit=junction_result.audit,
            ),
        )
        level_sink === nothing || level_sink(level_payload)
        materialize && push!(materialized_levels, level_payload)
        task_first = next_first
        task_last = next_last
        task_anchor = next_anchor
        task_anchor_vertex = next_anchor_vertex
        task_group = next_group
    end
    finally
        centroid_state === nothing ||
            _gpu_free_ordered_terminal_centroid_state!(centroid_state)
    end

    original_internal_tasks = terminal_count - group_count
    created_internal_vertices = next_internal_vertex - portal_vertex_count - 1
    created_internal_vertices + contracted_internal_edges ==
        original_internal_tasks || error(
        "level-synchronous hierarchy contraction accounting is wrong")
    expected_edges = terminal_count + created_internal_vertices
    emitted_edges == expected_edges || error(
        "level-synchronous hierarchy emitted $(emitted_edges) edges; " *
        "expected $(expected_edges)")
    return (
        levels=materialized_levels,
        terminal_permutation=permutation,
        audit=(
            valid=true,
            scope=:unconstrained_geometry_requires_prospective_clearance,
            terminal_count=terminal_count,
            portal_group_count=group_count,
            portal_vertex_count=portal_vertex_count,
            shared_portal_group_count=group_count - portal_vertex_count,
            maximum_portal_outdegree=maximum(portal_outdegree; init=0),
            internal_vertex_count=created_internal_vertices,
            contracted_internal_edge_count=contracted_internal_edges,
            edge_count=emitted_edges,
            level_count=level,
            constrained_fallback_count=fallback_edges,
            maximum_normalized_kkt_residual=maximum_kkt_residual,
            cpu_junction_recomputations=cpu_recomputations,
            high_precision_junction_recomputations=
                high_precision_recomputations,
            cpu_constrained_junction_recomputations=
                cpu_constrained_recomputations,
            finite_parent_sphere_junctions=
                finite_parent_sphere_junctions,
            gpu_finite_parent_sphere_proposals=
                gpu_finite_parent_sphere_proposals,
            gpu_device_unconverged=gpu_device_unconverged,
            canonical_boundary_equal_work_ties=
                canonical_boundary_equal_work_ties,
            canonical_boundary_replacements=
                canonical_boundary_replacements,
            canonical_boundary_improvements=
                canonical_boundary_improvements,
            centroid_backend=centroid_backend,
            centroid_batches=centroid_batches,
            catastrophic_prefix_subtraction_avoided=true,
            minimum_branch_length_to_diameter_ratio=
                minimum_branch_length_to_diameter_ratio,
            topology_binary=contracted_internal_edges == 0 &&
                maximum(portal_outdegree; init=0) <= 2,
            topology_acyclic_by_monotone_vertex_construction=true,
            generalized_murray_load_conserved=true,
            unresolved_junction_contraction_enabled=
                contract_unresolved_junctions,
            prospective_same_level_clearance_enabled=
                prospective_level_clearance,
            prospective_clearance_seconds=prospective_clearance_seconds,
            prospective_initial_rejections=prospective_initial_rejections,
            prospective_domain_rejections=prospective_domain_rejections,
            prospective_incident_conflict_pairs=
                prospective_incident_conflicts,
            prospective_nonincident_conflict_pairs=
                prospective_nonincident_conflicts,
            prospective_device_positive_pairs=
                prospective_device_positive_pairs,
            prospective_grid_entries=prospective_grid_entries,
            prospective_initial_obstacle_shards=
                initial_obstacle_shard_count,
            prospective_committed_level_shards=
                length(committed_straight_shards) -
                    initial_obstacle_shard_count,
            prospective_committed_rejections=
                prospective_committed_rejections,
            prospective_committed_nonincident_conflict_pairs=
                prospective_committed_nonincident_conflicts,
            prospective_committed_incident_conflict_pairs=
                prospective_committed_incident_conflicts,
            prospective_committed_device_positive_pairs=
                prospective_committed_device_positive_pairs,
            prospective_committed_grid_entries=
                prospective_committed_grid_entries,
            load_conserved=true,
            materialized=materialize,
        ),
    )
end

function _flatten_materialized_hierarchy_levels(levels)
    isempty(levels) && error(
        "cannot flatten an empty Murray hierarchy")
    level_counts = Int[level.audit.edge_count for level in levels]
    level_offsets = Vector{Int32}(undef, length(levels) + 1)
    level_offsets[1] = Int32(1)
    for level in eachindex(levels)
        level_offsets[level + 1] = level_offsets[level] +
            Int32(level_counts[level])
    end
    edge_count = Int(level_offsets[end]) - 1
    starts_cm = Matrix{Float64}(undef, edge_count, 3)
    stops_cm = similar(starts_cm)
    start_vertices = Vector{Int32}(undef, edge_count)
    end_vertices = similar(start_vertices)
    terminal_counts = Vector{Int}(undef, edge_count)
    diameters_cm = Vector{Float64}(undef, edge_count)
    portal_groups = Vector{Int32}(undef, edge_count)
    terminal_edges = falses(edge_count)
    initial_rejected = falses(edge_count)
    for level in eachindex(levels)
        destination = Int(level_offsets[level]):(Int(
            level_offsets[level + 1]) - 1)
        payload = levels[level]
        @views begin
            starts_cm[destination, :] .= payload.starts_cm
            stops_cm[destination, :] .= payload.stops_cm
            start_vertices[destination] .= payload.start_vertices
            end_vertices[destination] .= payload.end_vertices
            terminal_counts[destination] .= payload.terminal_counts
            diameters_cm[destination] .= payload.diameters_cm
            portal_groups[destination] .= payload.portal_groups
            terminal_edges[destination] .= payload.terminal_edges
            initial_rejected[destination] .=
                payload.requires_constrained_fallback
        end
    end
    return (
        starts_cm=starts_cm,
        stops_cm=stops_cm,
        start_vertices=start_vertices,
        end_vertices=end_vertices,
        terminal_counts=terminal_counts,
        diameters_cm=diameters_cm,
        portal_groups=portal_groups,
        terminal_edges=terminal_edges,
        initial_rejected=initial_rejected,
        level_offsets=level_offsets,
    )
end

"""
Construct all immutable hierarchy proposals, then clear them with one global
GPU collision graph instead of rebuilding the accepted prefix once per level.

Topology, integer load, Murray diameter, and KKT certificates are identical to
`_stream_level_synchronous_murray_hierarchy`. Only the scheduling of immutable
domain/capsule predicates changes; the proposal-order equivalence certificate
in `_prospective_ordered_global_segment_batch` preserves the exact prospective
commit decision.
"""
function _globally_screened_level_synchronous_murray_hierarchy(
        terminal_points_cm::Matrix{Float64},
        portal_points_cm::Matrix{Float64},
        group_offsets, terminal_permutation,
        terminal_diameter_cm::Float64;
        portal_vertex_ids=nothing,
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf,
        minimum_branch_length_cm::Float64=DEGENERATE_SEGMENT_LENGTH_CM,
        minimum_branch_length_to_diameter_ratio::Float64=0.5,
        contract_unresolved_junctions::Bool=false,
        prospective_domain::Union{Nothing, VoxelShellDomain}=nothing,
        prospective_obstacle_shards=(),
        prospective_clearance_grid_cell_size_cm::Float64=0.08,
        prospective_domain_use_gpu::Bool=false,
        relative_kkt_tolerance::Float64=1.0e-10,
        use_gpu::Bool=false,
        gpu_device_count::Int=1)
    hierarchy = nothing
    hierarchy_geometry_seconds = @elapsed hierarchy =
        _stream_level_synchronous_murray_hierarchy(
            terminal_points_cm, portal_points_cm,
            group_offsets, terminal_permutation, terminal_diameter_cm;
            portal_vertex_ids=portal_vertex_ids,
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm,
            minimum_branch_length_cm=minimum_branch_length_cm,
            minimum_branch_length_to_diameter_ratio=
                minimum_branch_length_to_diameter_ratio,
            contract_unresolved_junctions=contract_unresolved_junctions,
            prospective_level_clearance=false,
            relative_kkt_tolerance=relative_kkt_tolerance,
            use_gpu=use_gpu,
            gpu_device_count=gpu_device_count,
            materialize=true)
    flat = _flatten_materialized_hierarchy_levels(hierarchy.levels)
    screening = nothing
    screening_seconds = @elapsed screening =
        _prospective_ordered_global_segment_batch(
            flat.starts_cm, flat.stops_cm, 0.5 .* flat.diameters_cm,
            flat.start_vertices, flat.end_vertices,
            flat.initial_rejected, flat.level_offsets;
            domain=prospective_domain,
            obstacle_shards=prospective_obstacle_shards,
            grid_cell_size_cm=prospective_clearance_grid_cell_size_cm,
            use_gpu=use_gpu,
            gpu_device_count=gpu_device_count,
            domain_use_gpu=prospective_domain_use_gpu)
    level_audits = [level.audit for level in hierarchy.levels]
    combined_audit = merge(hierarchy.audit, (
        valid=hierarchy.audit.valid && screening.audit.valid,
        constrained_fallback_count=count(screening.rejected),
        selected_straight_count=count(screening.selected),
        prospective_same_level_clearance_enabled=true,
        prospective_clearance_seconds=screening_seconds,
        hierarchy_geometry_seconds=hierarchy_geometry_seconds,
        global_screening_seconds=screening_seconds,
        global_screening=screening.audit,
        global_proposal_order_equivalent=true,
    ))
    return merge(flat, (
        requires_constrained_fallback=screening.rejected,
        selected=screening.selected,
        level_audits=level_audits,
        hierarchy_audit=hierarchy.audit,
        screening_audit=screening.audit,
        audit=combined_audit,
    ))
end
