"""
Rules used to choose a branch attachment during constructive growth.

The policy is deliberately small. Feasibility remains the responsibility of
the exact growth transaction; this object only defines which mathematically
admissible anchors are compared and which objective ranks them.
"""
Base.@kwdef struct ConstructionPolicy
    objective::Symbol = :minimum_work
    anchor_candidate_count::Int = 1
    comparable_diameter_ratio::Float64 = 2.0
    comparable_length_ratio::Float64 = 4.0
    optimize_branchpoint::Bool = true
end

function _validate_construction_policy(policy::ConstructionPolicy)
    policy.objective in (:minimum_work, :incremental_vascular_volume) || error(
        "construction objective must be :minimum_work or " *
        ":incremental_vascular_volume")
    policy.anchor_candidate_count >= 1 || error(
        "construction anchor candidate count must be positive")
    isfinite(policy.comparable_diameter_ratio) &&
        policy.comparable_diameter_ratio >= 1.0 || error(
        "comparable construction diameter ratio must be finite and at least one")
    isfinite(policy.comparable_length_ratio) &&
        policy.comparable_length_ratio >= 1.0 || error(
        "comparable construction length ratio must be finite and at least one")
    return policy
end

@inline _cylindrical_volume_cm3(length_cm::Float64, diameter_cm::Float64) =
    0.25 * pi * diameter_cm * diameter_cm * length_cm

"""
Dimensionless transport-plus-maintenance work per unit length.

The expression is Murray's segment power divided by the terminal-segment
Poiseuille power per unit length. `terminal_count` is therefore also the flow
in equal-terminal-flow units. The unknown terminal flow and constant viscosity
cancel from candidate ranking:

    j(n, d) = n^2 (d_t / d)^4 + 2 (d / d_t)^2.

The factor two is fixed by requiring the terminal radius to be stationary for
Murray's original dissipation-plus-volume-maintenance objective. The returned
quantity is dimensionless; multiplying it by segment length gives normalized
work with units of length.
"""
@inline function _normalized_minimum_work_density(
        terminal_count::Int, diameter_cm::Float64,
        terminal_diameter_cm::Float64)
    terminal_count >= 0 || error("terminal count must be nonnegative")
    isfinite(diameter_cm) && diameter_cm > 0.0 ||
        error("segment diameter must be finite and positive")
    isfinite(terminal_diameter_cm) && terminal_diameter_cm > 0.0 ||
        error("terminal diameter must be finite and positive")
    flow = Float64(terminal_count)
    terminal_to_segment = terminal_diameter_cm / diameter_cm
    segment_to_terminal = diameter_cm / terminal_diameter_cm
    return flow * flow * terminal_to_segment^4 +
        2.0 * segment_to_terminal^2
end

"""
Return the global minimizer of the convex three-terminal weighted-length
problem

    min_x sum(i=1:3) w_i ||x - p_i||.

This is the local geometric problem induced by a fixed Murray topology: each
`w_i` is the normalized transport-plus-maintenance work density of one
incident segment.  Endpoint/subgradient cases are handled explicitly; the
regular case is solved in the affine plane of the three incident points by a
safeguarded Newton/Weiszfeld iteration.  The helper is deliberately independent
of hierarchy data structures so the CPU constructor and the CUDA batch
constructor share one scientific definition.
"""
function _weighted_geometric_median3(
        positions::NTuple{3, SVector{3, Float64}},
        weights::NTuple{3, Float64};
        maximum_iterations::Int=32)
    maximum_iterations >= 1 || error(
        "weighted geometric-median iteration count must be positive")
    all(point -> all(isfinite, point), positions) || error(
        "weighted geometric-median positions must be finite")
    all(weight -> isfinite(weight) && weight > 0.0, weights) || error(
        "weighted geometric-median weights must be finite and positive")
    geometric_scale_cm = maximum(norm(positions[i] - positions[j])
        for i in 1:3 for j in (i + 1):3; init=0.0)
    tolerance_cm = max(1.0e-12, 64eps(Float64) *
        max(geometric_scale_cm, 1.0))

    # Convex subgradient test for a minimizer at an incident endpoint:
    # ||sum(j != i) w_j (p_j-p_i)/||p_j-p_i|||| <= w_i.  Coincident
    # incident points contribute their combined subgradient ball.
    for index in 1:3
        residual = zero(SVector{3, Float64})
        coincident_weight = weights[index]
        for other in 1:3
            other == index && continue
            displacement = positions[other] - positions[index]
            distance_cm = norm(displacement)
            if distance_cm <= tolerance_cm
                coincident_weight += weights[other]
            else
                residual += weights[other] * displacement / distance_cm
            end
        end
        norm(residual) <= coincident_weight * (1.0 + 64eps(Float64)) &&
            return positions[index]
    end

    # The three points define a two-dimensional convex problem. Solving in
    # that plane removes the Hessian's null normal direction.
    first_axis_vector = positions[2] - positions[1]
    first_axis_length = norm(first_axis_vector)
    first_axis_length > tolerance_cm || error(
        "non-endpoint weighted geometric median has coincident defining points")
    first_axis = first_axis_vector / first_axis_length
    third_offset = positions[3] - positions[1]
    orthogonal = third_offset - dot(third_offset, first_axis) * first_axis
    orthogonal_length = norm(orthogonal)
    if orthogonal_length <= tolerance_cm
        objectives = ntuple(index -> sum(
            weights[other] * norm(positions[index] - positions[other])
            for other in 1:3), 3)
        return positions[argmin(objectives)]
    end
    second_axis = orthogonal / orthogonal_length
    planar = ntuple(index -> SVector(
        dot(positions[index] - positions[1], first_axis),
        dot(positions[index] - positions[1], second_axis)), 3)
    weight_sum = sum(weights)
    point = sum(weights[index] * planar[index] for index in 1:3) /
        weight_sum
    objective_at(candidate) = sum(
        weights[index] * norm(candidate - planar[index]) for index in 1:3)
    gradient_tolerance = 256eps(Float64) * weight_sum

    for _ in 1:maximum_iterations
        gradient = zero(SVector{2, Float64})
        h11 = 0.0
        h12 = 0.0
        h22 = 0.0
        denominator = 0.0
        weiszfeld_numerator = zero(SVector{2, Float64})
        for index in 1:3
            displacement = point - planar[index]
            distance_cm = norm(displacement)
            distance_cm > tolerance_cm || error(
                "safeguarded weighted geometric-median solve reached a " *
                "nonoptimal endpoint")
            inverse_distance = inv(distance_cm)
            unit = displacement * inverse_distance
            weight = weights[index]
            gradient += weight * unit
            curvature = weight * inverse_distance
            h11 += curvature * (1.0 - unit[1] * unit[1])
            h12 -= curvature * unit[1] * unit[2]
            h22 += curvature * (1.0 - unit[2] * unit[2])
            denominator += curvature
            weiszfeld_numerator += curvature * planar[index]
        end
        norm(gradient) <= gradient_tolerance && break
        determinant = h11 * h22 - h12 * h12
        newton_step = if determinant >
                256eps(Float64) * max(h11 * h22, 1.0)
            SVector(
                (-h22 * gradient[1] + h12 * gradient[2]) / determinant,
                (h12 * gradient[1] - h11 * gradient[2]) / determinant)
        else
            weiszfeld_numerator / denominator - point
        end
        directional_derivative = dot(gradient, newton_step)
        if !(directional_derivative < 0.0)
            newton_step = weiszfeld_numerator / denominator - point
            directional_derivative = dot(gradient, newton_step)
        end
        current_objective = objective_at(point)
        step_scale = 1.0
        accepted = false
        next_point = point
        for _ in 1:24
            trial = point + step_scale * newton_step
            away_from_singularities = all(
                norm(trial - planar[index]) > tolerance_cm for index in 1:3)
            if away_from_singularities && objective_at(trial) <=
                    current_objective +
                    1.0e-4 * step_scale * directional_derivative
                next_point = trial
                accepted = true
                break
            end
            step_scale *= 0.5
        end
        accepted || (next_point = weiszfeld_numerator / denominator)
        # A small position step is not by itself an optimality certificate.
        # Near a weighted endpoint the objective can be ill-conditioned, so a
        # 1e-12 cm step may still leave a measurable KKT residual. Continue
        # until the subgradient test above passes, the iterate is unchanged in
        # Float64, or the declared finite iteration bound is reached.
        next_point == point && break
        point = next_point
    end
    world_point = positions[1] +
        point[1] * first_axis + point[2] * second_axis

    # Reconstructing a very well-conditioned planar solution at organ-scale
    # world coordinates can lose a few bits through the affine basis transform.
    # Polish in the stored Float64 world coordinates so the value that will
    # actually enter collision and flow calculations—not an unexported planar
    # surrogate—satisfies the convex KKT condition.
    world_objective_at(candidate) = sum(
        weights[index] * norm(candidate - positions[index]) for index in 1:3)
    for _ in 1:maximum_iterations
        gradient = zero(SVector{3, Float64})
        h11 = 0.0
        h12 = 0.0
        h22 = 0.0
        numerator = zero(SVector{3, Float64})
        denominator = 0.0
        singular = false
        for index in 1:3
            displacement = world_point - positions[index]
            distance_cm = norm(displacement)
            if distance_cm <= tolerance_cm
                singular = true
                break
            end
            inverse_distance = inv(distance_cm)
            unit = displacement * inverse_distance
            weight = weights[index]
            gradient += weight * unit
            curvature = weight * inverse_distance
            first_component = dot(unit, first_axis)
            second_component = dot(unit, second_axis)
            h11 += curvature * (1.0 - first_component^2)
            h12 -= curvature * first_component * second_component
            h22 += curvature * (1.0 - second_component^2)
            numerator += curvature * positions[index]
            denominator += curvature
        end
        singular && break
        norm(gradient) <= gradient_tolerance && return world_point
        planar_gradient = SVector(
            dot(gradient, first_axis), dot(gradient, second_axis))
        determinant = h11 * h22 - h12 * h12
        planar_step = if determinant >
                256eps(Float64) * max(h11 * h22, 1.0)
            SVector(
                (-h22 * planar_gradient[1] +
                    h12 * planar_gradient[2]) / determinant,
                (h12 * planar_gradient[1] -
                    h11 * planar_gradient[2]) / determinant)
        else
            weiszfeld = numerator / denominator - world_point
            SVector(dot(weiszfeld, first_axis),
                    dot(weiszfeld, second_axis))
        end
        world_step = planar_step[1] * first_axis +
            planar_step[2] * second_axis
        directional_derivative = dot(gradient, world_step)
        if !(directional_derivative < 0.0)
            world_step = numerator / denominator - world_point
            directional_derivative = dot(gradient, world_step)
        end
        current_objective = world_objective_at(world_point)
        next_world_point = world_point
        step_scale = 1.0
        accepted = false
        for _ in 1:24
            trial = world_point + step_scale * world_step
            away_from_singularities = all(
                norm(trial - positions[index]) > tolerance_cm for index in 1:3)
            if away_from_singularities && world_objective_at(trial) <=
                    current_objective +
                    1.0e-4 * step_scale * directional_derivative
                next_world_point = trial
                accepted = true
                break
            end
            step_scale *= 0.5
        end
        accepted || (next_world_point = numerator / denominator)
        next_world_point == world_point && break
        world_point = next_world_point
    end
    # If the safeguarded Newton line search reaches a Float64 objective
    # plateau before the gradient does, finish with a fixed-point iteration
    # and retain the representable iterate having the smallest KKT residual.
    # This is still the same Weiszfeld map and the same convex objective.
    best_world_point = world_point
    best_gradient_norm = Inf
    for _ in 1:maximum_iterations
        gradient = zero(SVector{3, Float64})
        numerator = zero(SVector{3, Float64})
        denominator = 0.0
        singular = false
        for index in 1:3
            displacement = world_point - positions[index]
            distance_cm = norm(displacement)
            if distance_cm <= tolerance_cm
                singular = true
                break
            end
            coefficient = weights[index] / distance_cm
            gradient += coefficient * displacement
            numerator += coefficient * positions[index]
            denominator += coefficient
        end
        singular && break
        gradient_norm = norm(gradient)
        if gradient_norm < best_gradient_norm
            best_gradient_norm = gradient_norm
            best_world_point = world_point
        end
        gradient_norm <= gradient_tolerance && return world_point
        next_world_point = numerator / denominator
        next_world_point == world_point && break
        world_point = next_world_point
    end
    return best_world_point
end

"""
High-precision authority for the rare three-point median that remains
uncertified after the Float64 solve.

All input values are exact promotions of the stored Float64 coordinates and
weights. The convex problem is solved in its two-dimensional affine hull with
256-bit safeguarded Newton arithmetic, then rounded once to the representation
used by the tree. This is a numerical fallback, not a different objective.
"""
function _weighted_geometric_median3_high_precision(
        positions::NTuple{3, SVector{3, Float64}},
        weights::NTuple{3, Float64};
        precision_bits::Int=256,
        maximum_iterations::Int=256)
    precision_bits >= 128 || error(
        "high-precision geometric median requires at least 128 bits")
    maximum_iterations >= 1 || error(
        "high-precision geometric-median iteration count must be positive")
    return setprecision(BigFloat, precision_bits) do
        points = ntuple(index -> ntuple(axis ->
            BigFloat(positions[index][axis]), 3), 3)
        big_weights = ntuple(index -> BigFloat(weights[index]), 3)
        norm3(x, y, z) = sqrt(x * x + y * y + z * z)
        distance(first, second) = norm3(
            first[1] - second[1], first[2] - second[2],
            first[3] - second[3])
        scale = max(distance(points[1], points[2]),
            distance(points[1], points[3]),
            distance(points[2], points[3]))
        tolerance = sqrt(eps(BigFloat)) * max(scale, one(BigFloat))

        # Exact high-precision endpoint/subgradient cases.
        for index in 1:3
            residual_x = zero(BigFloat)
            residual_y = zero(BigFloat)
            residual_z = zero(BigFloat)
            coincident_weight = big_weights[index]
            for other in 1:3
                other == index && continue
                dx = points[other][1] - points[index][1]
                dy = points[other][2] - points[index][2]
                dz = points[other][3] - points[index][3]
                r = norm3(dx, dy, dz)
                if r <= tolerance
                    coincident_weight += big_weights[other]
                else
                    coefficient = big_weights[other] / r
                    residual_x += coefficient * dx
                    residual_y += coefficient * dy
                    residual_z += coefficient * dz
                end
            end
            norm3(residual_x, residual_y, residual_z) <=
                    coincident_weight &&
                return positions[index]
        end

        v1 = ntuple(axis -> points[2][axis] - points[1][axis], 3)
        v1_length = norm3(v1...)
        v1_length > tolerance || error(
            "high-precision non-endpoint median has coincident points")
        first_axis = ntuple(axis -> v1[axis] / v1_length, 3)
        v2 = ntuple(axis -> points[3][axis] - points[1][axis], 3)
        first_coordinate = sum(v2[axis] * first_axis[axis] for axis in 1:3)
        orthogonal = ntuple(axis ->
            v2[axis] - first_coordinate * first_axis[axis], 3)
        orthogonal_length = norm3(orthogonal...)
        if orthogonal_length <= tolerance
            objectives = ntuple(index -> sum(
                big_weights[other] * distance(points[index], points[other])
                for other in 1:3), 3)
            return positions[argmin(objectives)]
        end
        second_axis = ntuple(axis ->
            orthogonal[axis] / orthogonal_length, 3)
        planar_x = (zero(BigFloat), v1_length, first_coordinate)
        planar_y = (zero(BigFloat), zero(BigFloat), orthogonal_length)
        weight_sum = sum(big_weights)
        x = sum(big_weights[index] * planar_x[index] for index in 1:3) /
            weight_sum
        y = sum(big_weights[index] * planar_y[index] for index in 1:3) /
            weight_sum
        objective(candidate_x, candidate_y) = sum(
            big_weights[index] * hypot(
                candidate_x - planar_x[index],
                candidate_y - planar_y[index]) for index in 1:3)
        gradient_tolerance = sqrt(eps(BigFloat)) * weight_sum

        for _ in 1:maximum_iterations
            gradient_x = zero(BigFloat)
            gradient_y = zero(BigFloat)
            h11 = zero(BigFloat)
            h12 = zero(BigFloat)
            h22 = zero(BigFloat)
            numerator_x = zero(BigFloat)
            numerator_y = zero(BigFloat)
            denominator = zero(BigFloat)
            singular = false
            for index in 1:3
                dx = x - planar_x[index]
                dy = y - planar_y[index]
                r = hypot(dx, dy)
                if r <= tolerance
                    singular = true
                    break
                end
                inverse_r = inv(r)
                ux = dx * inverse_r
                uy = dy * inverse_r
                weight = big_weights[index]
                gradient_x += weight * ux
                gradient_y += weight * uy
                curvature = weight * inverse_r
                h11 += curvature * (1 - ux * ux)
                h12 -= curvature * ux * uy
                h22 += curvature * (1 - uy * uy)
                numerator_x += curvature * planar_x[index]
                numerator_y += curvature * planar_y[index]
                denominator += curvature
            end
            singular && break
            hypot(gradient_x, gradient_y) <= gradient_tolerance && break
            determinant = h11 * h22 - h12 * h12
            step_x, step_y = if determinant >
                    sqrt(eps(BigFloat)) * max(h11 * h22, one(BigFloat))
                ((-h22 * gradient_x + h12 * gradient_y) / determinant,
                 (h12 * gradient_x - h11 * gradient_y) / determinant)
            else
                (numerator_x / denominator - x,
                 numerator_y / denominator - y)
            end
            directional_derivative = gradient_x * step_x +
                gradient_y * step_y
            if !(directional_derivative < 0)
                step_x = numerator_x / denominator - x
                step_y = numerator_y / denominator - y
                directional_derivative = gradient_x * step_x +
                    gradient_y * step_y
            end
            current_objective = objective(x, y)
            next_x = x
            next_y = y
            accepted = false
            step_scale = one(BigFloat)
            for _ in 1:96
                trial_x = x + step_scale * step_x
                trial_y = y + step_scale * step_y
                away = all(hypot(
                    trial_x - planar_x[index],
                    trial_y - planar_y[index]) > tolerance for index in 1:3)
                if away && objective(trial_x, trial_y) <=
                        current_objective + BigFloat("1e-4") *
                        step_scale * directional_derivative
                    next_x = trial_x
                    next_y = trial_y
                    accepted = true
                    break
                end
                step_scale *= BigFloat(0.5)
            end
            if !accepted
                next_x = numerator_x / denominator
                next_y = numerator_y / denominator
            end
            next_x == x && next_y == y && break
            x = next_x
            y = next_y
        end
        world = ntuple(axis -> points[1][axis] +
            x * first_axis[axis] + y * second_axis[axis], 3)
        return SVector{3, Float64}(Float64.(world))
    end
end

@inline function _minimum_work_density_delta(
        old_terminal_count::Int, added::Int,
        old_diameter_cm::Float64, new_diameter_cm::Float64,
        terminal_diameter_cm::Float64)
    added >= 0 || error("added terminal count must be nonnegative")
    return _normalized_minimum_work_density(
        old_terminal_count + added, new_diameter_cm,
        terminal_diameter_cm) -
        _normalized_minimum_work_density(
            old_terminal_count, old_diameter_cm,
            terminal_diameter_cm)
end

"""
Return the exact change in modeled intravascular volume caused by one proposed
terminal path before collision-dependent geometry is committed.

The calculation includes the new terminal path and every predicted upstream
segment enlarged by the Murray count update. Fixed anatomical segments are
excluded because their supplied diameters are immutable. Splitting a segment
does not itself add volume; only the proximal piece carries the additional
downstream terminal.
"""
function _incremental_vascular_volume_cm3(
        tree::GrowthTree, anchor::GrowthAnchor,
        path_points::Vector{SVector{3, Float64}};
        gamma::Float64,
        proximal_gamma::Float64,
        transition_diameter_cm::Float64)
    isempty(path_points) && return Inf
    _growth_anchor_matches_tree(tree, anchor) || return Inf
    added = _growth_terminal_count_delta(tree, anchor)
    added == 1 || return Inf

    path_length_cm = _path_length_from_anchor(anchor.point, path_points)
    isfinite(path_length_cm) && path_length_cm > 0.0 || return Inf
    delta_volume_cm3 = _cylindrical_volume_cm3(
        path_length_cm, tree.terminal_diameter_cm)

    vertex = anchor.vertex
    if anchor.segment != 0
        segment = anchor.segment
        if !tree.is_xcat[segment]
            start_vertex = tree.segment_start[segment]
            downstream_vertex = tree.segment_end[segment]
            affected_length_cm = norm(
                anchor.point - tree.vertices[start_vertex])
            old_diameter_cm = tree.segment_diameter_cm[segment]
            new_diameter_cm = murray_diameter_from_terminals(
                tree.subtree_terminal_count[downstream_vertex] + added,
                tree.terminal_diameter_cm;
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=transition_diameter_cm)
            delta_volume_cm3 += _cylindrical_volume_cm3(
                affected_length_cm, new_diameter_cm) -
                _cylindrical_volume_cm3(
                    affected_length_cm, old_diameter_cm)
        end
        vertex = tree.segment_start[segment]
    end

    while vertex != 0
        segment = tree.incoming_segment[vertex]
        if segment != 0 && !tree.is_xcat[segment]
            length_cm = norm(
                tree.vertices[tree.segment_end[segment]] -
                tree.vertices[tree.segment_start[segment]])
            old_diameter_cm = tree.segment_diameter_cm[segment]
            new_diameter_cm = murray_diameter_from_terminals(
                tree.subtree_terminal_count[vertex] + added,
                tree.terminal_diameter_cm;
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=transition_diameter_cm)
            delta_volume_cm3 += _cylindrical_volume_cm3(
                length_cm, new_diameter_cm) -
                _cylindrical_volume_cm3(length_cm, old_diameter_cm)
        end
        vertex = tree.parent_vertex[vertex]
    end
    return max(delta_volume_cm3, 0.0)
end

"""
Return the change in normalized Murray minimum work caused by one proposed
terminal path.

Unlike the volume-only objective, this ledger includes the increased
Poiseuille dissipation on immutable fixed arteries. Their maintenance term and
diameter remain unchanged, but their downstream flow rises by one terminal
unit. Predicted ancestors include both the flow increase and the Murray diameter
update. The result has units of centimeters because the physical power scale
has been divided out.
"""
function _incremental_minimum_work_cm(
        tree::GrowthTree, anchor::GrowthAnchor,
        path_points::Vector{SVector{3, Float64}};
        gamma::Float64,
        proximal_gamma::Float64,
        transition_diameter_cm::Float64)
    isempty(path_points) && return Inf
    _growth_anchor_matches_tree(tree, anchor) || return Inf
    added = _growth_terminal_count_delta(tree, anchor)
    added == 1 || return Inf

    terminal_diameter_cm = tree.terminal_diameter_cm
    path_length_cm = _path_length_from_anchor(anchor.point, path_points)
    isfinite(path_length_cm) && path_length_cm > 0.0 || return Inf
    delta_work_cm = path_length_cm * _normalized_minimum_work_density(
        1, terminal_diameter_cm, terminal_diameter_cm)

    vertex = anchor.vertex
    if anchor.segment != 0
        segment = anchor.segment
        start_vertex = tree.segment_start[segment]
        downstream_vertex = tree.segment_end[segment]
        affected_length_cm = norm(
            anchor.point - tree.vertices[start_vertex])
        old_count = tree.subtree_terminal_count[downstream_vertex]
        old_diameter_cm = tree.segment_diameter_cm[segment]
        new_diameter_cm = tree.is_xcat[segment] ? old_diameter_cm :
            murray_diameter_from_terminals(
                old_count + added, terminal_diameter_cm;
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=transition_diameter_cm)
        delta_work_cm += affected_length_cm * _minimum_work_density_delta(
            old_count, added, old_diameter_cm, new_diameter_cm,
            terminal_diameter_cm)
        vertex = start_vertex
    end

    while vertex != 0
        segment = tree.incoming_segment[vertex]
        if segment != 0
            length_cm = norm(
                tree.vertices[tree.segment_end[segment]] -
                tree.vertices[tree.segment_start[segment]])
            old_count = tree.subtree_terminal_count[vertex]
            old_diameter_cm = tree.segment_diameter_cm[segment]
            new_diameter_cm = tree.is_xcat[segment] ? old_diameter_cm :
                murray_diameter_from_terminals(
                    old_count + added, terminal_diameter_cm;
                    gamma=gamma,
                    proximal_gamma=proximal_gamma,
                    transition_diameter_cm=transition_diameter_cm)
            delta_work_cm += length_cm * _minimum_work_density_delta(
                old_count, added, old_diameter_cm, new_diameter_cm,
                terminal_diameter_cm)
        end
        vertex = tree.parent_vertex[vertex]
    end
    return max(delta_work_cm, 0.0)
end

function _construction_objective_delta(
        policy::ConstructionPolicy,
        tree::GrowthTree, anchor::GrowthAnchor,
        path_points::Vector{SVector{3, Float64}};
        gamma::Float64,
        proximal_gamma::Float64,
        transition_diameter_cm::Float64)
    policy.objective === :minimum_work &&
        return _incremental_minimum_work_cm(
            tree, anchor, path_points;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
    policy.objective === :incremental_vascular_volume &&
        return _incremental_vascular_volume_cm3(
            tree, anchor, path_points;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
    error("unsupported construction objective $(policy.objective)")
end

@inline _construction_objective_unit(policy::ConstructionPolicy) =
    policy.objective === :minimum_work ? :normalized_work_cm : :cm3

@inline function _construction_new_path_density(
        policy::ConstructionPolicy, tree::GrowthTree)
    policy.objective === :minimum_work && return _normalized_minimum_work_density(
            1, tree.terminal_diameter_cm, tree.terminal_diameter_cm)
    policy.objective === :incremental_vascular_volume &&
        return 0.25 * pi * tree.terminal_diameter_cm^2
    error("unsupported construction objective $(policy.objective)")
end

function _construction_anchor_segment_delta_density(
        policy::ConstructionPolicy, tree::GrowthTree, segment::Int;
        gamma::Float64,
        proximal_gamma::Float64,
        transition_diameter_cm::Float64)
    downstream = tree.segment_end[segment]
    old_count = tree.subtree_terminal_count[downstream]
    old_diameter_cm = tree.segment_diameter_cm[segment]
    new_diameter_cm = tree.is_xcat[segment] ? old_diameter_cm :
        murray_diameter_from_terminals(
            old_count + 1, tree.terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
    if policy.objective === :minimum_work
        return _minimum_work_density_delta(
            old_count, 1, old_diameter_cm, new_diameter_cm,
            tree.terminal_diameter_cm)
    end
    if policy.objective === :incremental_vascular_volume
        return tree.is_xcat[segment] ? 0.0 :
            0.25 * pi * (new_diameter_cm^2 - old_diameter_cm^2)
    end
    error("unsupported construction objective $(policy.objective)")
end

"""
Move a segment anchor to the one-dimensional minimum of the declared
construction objective for a fixed first route point.

For arc length `s` along the existing segment, the only terms that vary are

    w_new * ||route_first - (a + s u)|| + w_upstream * s.

This convex problem has a closed-form minimizer. The caller must reroute and
repeat all feasibility checks from the returned anchor before using it.
"""
function _refine_construction_anchor(
        policy::ConstructionPolicy, tree::GrowthTree,
        anchor::GrowthAnchor,
        path_points::Vector{SVector{3, Float64}};
        split_range,
        gamma::Float64,
        proximal_gamma::Float64,
        transition_diameter_cm::Float64)
    policy.optimize_branchpoint || return anchor
    anchor.segment == 0 && return anchor
    isempty(path_points) && return anchor
    segment = anchor.segment
    start_point = tree.vertices[tree.segment_start[segment]]
    stop_point = tree.vertices[tree.segment_end[segment]]
    direction = stop_point - start_point
    segment_length_cm = norm(direction)
    segment_length_cm > 2.0 * DEGENERATE_SEGMENT_LENGTH_CM || return anchor
    unit_direction = direction / segment_length_cm

    lo_fraction, hi_fraction = _validate_anchor_split_range(split_range)
    endpoint_guard_cm = 2.0 * DEGENERATE_SEGMENT_LENGTH_CM
    lower_cm = max(lo_fraction * segment_length_cm, endpoint_guard_cm)
    upper_cm = min(hi_fraction * segment_length_cm,
        segment_length_cm - endpoint_guard_cm)
    lower_cm < upper_cm || return anchor

    new_path_density = _construction_new_path_density(policy, tree)
    upstream_density = max(_construction_anchor_segment_delta_density(
        policy, tree, segment;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm), 0.0)
    isfinite(new_path_density) && new_path_density > 0.0 || return anchor
    isfinite(upstream_density) || return anchor

    route_vector = first(path_points) - start_point
    projected_cm = dot(route_vector, unit_direction)
    perpendicular2_cm2 = max(
        dot(route_vector, route_vector) - projected_cm^2, 0.0)
    refined_cm = projected_cm
    ratio = upstream_density / new_path_density
    if ratio >= 1.0
        refined_cm = lower_cm
    elseif perpendicular2_cm2 > DEGENERATE_SEGMENT_LENGTH2_CM && ratio > 0.0
        refined_cm -= ratio * sqrt(
            perpendicular2_cm2 / max(1.0 - ratio^2, eps(Float64)))
    end
    refined_cm = clamp(refined_cm, lower_cm, upper_cm)
    refined_point = start_point + refined_cm * unit_direction
    norm(refined_point - anchor.point) <= DEGENERATE_SEGMENT_LENGTH_CM &&
        return anchor
    return GrowthAnchor(0, segment, refined_point)
end

function _segment_is_comparable_construction_scale(
        tree::GrowthTree, segment::Int, connector_length_cm::Float64,
        policy::ConstructionPolicy)
    tree.is_xcat[segment] && return false
    diameter_cm = tree.segment_diameter_cm[segment]
    diameter_ratio = max(
        diameter_cm / tree.terminal_diameter_cm,
        tree.terminal_diameter_cm / diameter_cm)
    diameter_ratio <= policy.comparable_diameter_ratio || return false

    segment_length_cm = norm(
        tree.vertices[tree.segment_end[segment]] -
        tree.vertices[tree.segment_start[segment]])
    scale_floor_cm = max(tree.terminal_diameter_cm,
        DEGENERATE_SEGMENT_LENGTH_CM)
    shorter = max(min(segment_length_cm, connector_length_cm), scale_floor_cm)
    longer = max(segment_length_cm, connector_length_cm)
    return longer / shorter <= policy.comparable_length_ratio
end

"""
Return the arc length of each predicted vessel branch between topological
junctions. Degree-one vertices introduced only to discretize a curved route do
not create a new biological branch, so every segment on that chain receives
the same summed arc length. Fixed input anatomy is assigned zero.
"""
function _predicted_branch_arc_lengths_cm(tree::GrowthTree)
    segment_count = length(tree.segment_start)
    branch_lengths_cm = zeros(Float64, segment_count)
    visited = falses(segment_count)
    segment_length(segment) = norm(
        tree.vertices[tree.segment_end[segment]] -
        tree.vertices[tree.segment_start[segment]])

    for seed_segment in 1:segment_count
        (tree.is_xcat[seed_segment] || visited[seed_segment]) && continue
        first_segment = seed_segment
        while true
            start_vertex = tree.segment_start[first_segment]
            incoming = tree.incoming_segment[start_vertex]
            incoming == 0 && break
            tree.is_xcat[incoming] && break
            length(tree.children[start_vertex]) == 1 || break
            first_segment = incoming
        end

        branch_segments = Int[]
        current_segment = first_segment
        while true
            (tree.is_xcat[current_segment] || visited[current_segment]) && break
            push!(branch_segments, current_segment)
            visited[current_segment] = true
            end_vertex = tree.segment_end[current_segment]
            length(tree.children[end_vertex]) == 1 || break
            child_vertex = only(tree.children[end_vertex])
            child_segment = tree.incoming_segment[child_vertex]
            child_segment == 0 && break
            tree.is_xcat[child_segment] && break
            current_segment = child_segment
        end
        branch_length_cm = sum(segment_length, branch_segments; init=0.0)
        for segment in branch_segments
            branch_lengths_cm[segment] = branch_length_cm
        end
    end
    return branch_lengths_cm
end

function _predicted_branch_first_segment(tree::GrowthTree, segment::Int)
    tree.is_xcat[segment] && return 0
    first_segment = segment
    while true
        start_vertex = tree.segment_start[first_segment]
        incoming = tree.incoming_segment[start_vertex]
        incoming == 0 && break
        tree.is_xcat[incoming] && break
        length(tree.children[start_vertex]) == 1 || break
        first_segment = incoming
    end
    return first_segment
end

function _segment_is_comparable_branch_scale(
        tree::GrowthTree, segment::Int, connector_length_cm::Float64,
        policy::ConstructionPolicy,
        branch_arc_lengths_cm::AbstractVector{Float64})
    tree.is_xcat[segment] && return false
    length(branch_arc_lengths_cm) == length(tree.segment_start) || error(
        "branch arc-length cache does not match the construction tree")
    diameter_cm = tree.segment_diameter_cm[segment]
    diameter_ratio = max(
        diameter_cm / tree.terminal_diameter_cm,
        tree.terminal_diameter_cm / diameter_cm)
    diameter_ratio <= policy.comparable_diameter_ratio || return false

    branch_length_cm = branch_arc_lengths_cm[segment]
    branch_length_cm > DEGENERATE_SEGMENT_LENGTH_CM || return false
    scale_floor_cm = max(tree.terminal_diameter_cm,
        DEGENERATE_SEGMENT_LENGTH_CM)
    shorter = max(min(branch_length_cm, connector_length_cm), scale_floor_cm)
    longer = max(branch_length_cm, connector_length_cm)
    return longer / shorter <= policy.comparable_length_ratio
end

"""
Enumerate completion-pass anchors in exact connector-distance order using
biological branch arc length rather than numerical polyline-edge length.

The query is finite without an empirical distance cutoff: if `L_max` is the
longest eligible branch arc and `R_L` is the declared scale ratio, no accepted
connector can exceed `R_L * L_max`.
"""
function _construction_completion_anchor_candidates(
        tree::GrowthTree, segment_index::SegmentSpatialIndex,
        target::SVector{3, Float64}, policy::ConstructionPolicy,
        branch_arc_lengths_cm::AbstractVector{Float64};
        split_range,
        terminal_bifurcation_split_fraction::Float64,
        excluded_segments=nothing)
    _validate_construction_policy(policy)
    length(branch_arc_lengths_cm) == length(tree.segment_start) || error(
        "branch arc-length cache does not match the construction tree")
    eligible_maximum_branch_length_cm = 0.0
    for segment in eachindex(tree.segment_start)
        tree.is_xcat[segment] && continue
        excluded_segments !== nothing && segment in excluded_segments && continue
        diameter_cm = tree.segment_diameter_cm[segment]
        diameter_ratio = max(
            diameter_cm / tree.terminal_diameter_cm,
            tree.terminal_diameter_cm / diameter_cm)
        diameter_ratio <= policy.comparable_diameter_ratio || continue
        eligible_maximum_branch_length_cm = max(
            eligible_maximum_branch_length_cm,
            branch_arc_lengths_cm[segment])
    end
    eligible_maximum_branch_length_cm > DEGENERATE_SEGMENT_LENGTH_CM ||
        return NamedTuple[]
    maximum_connector_length_cm = policy.comparable_length_ratio *
        eligible_maximum_branch_length_cm
    projections = _indexed_nearest_segment_projection_candidates(
        segment_index, target;
        maximum_candidates=length(tree.segment_start),
        maximum_accepted_distance_cm=maximum_connector_length_cm,
        excluded_segments=excluded_segments,
        accept_segment=(segment, connector_length_cm) ->
            _segment_is_comparable_branch_scale(
                tree, segment, connector_length_cm, policy,
                branch_arc_lengths_cm))

    candidates = NamedTuple[]
    seen_branches = BitSet()
    for candidate in projections
        branch = _predicted_branch_first_segment(tree, candidate.segment)
        branch == 0 && continue
        branch in seen_branches && continue
        anchor = _growth_anchor_from_projection(
            tree, candidate.segment, candidate.fraction,
            candidate.projection, target;
            split_range=split_range,
            terminal_bifurcation_split_fraction=
                terminal_bifurcation_split_fraction)
        _growth_terminal_count_delta(tree, anchor) == 1 || continue
        push!(candidates, (
            anchor=anchor,
            reference_segment=candidate.segment,
            branch_first_segment=branch,
            connector_length_cm=candidate.distance_cm,
            branch_arc_length_cm=branch_arc_lengths_cm[candidate.segment],
        ))
        push!(seen_branches, branch)
    end
    return candidates
end

"""
Build the deterministic attachment set for one tissue target.

The geometrically nearest segment is always represented. Additional candidates
must be predicted vessels with comparable diameter and length scale. This makes
the terminal-scale nearest-vessel rule an ordinary construction rule rather
than a fallback that modifies a finished tree.
"""
function _construction_anchor_candidates(
        tree::GrowthTree, segment_index::SegmentSpatialIndex,
        target::SVector{3, Float64}, policy::ConstructionPolicy;
        split_range,
        terminal_bifurcation_split_fraction::Float64,
        maximum_comparable_segment_length_cm::Float64=Inf,
        excluded_segments=nothing)
    _validate_construction_policy(policy)
    (isfinite(maximum_comparable_segment_length_cm) &&
        maximum_comparable_segment_length_cm >= 0.0) ||
        maximum_comparable_segment_length_cm == Inf || error(
            "maximum comparable segment length must be nonnegative or Inf")
    nearest = _find_growth_anchor_indexed(
        tree, segment_index, target;
        split_range=split_range,
        terminal_bifurcation_split_fraction=
            terminal_bifurcation_split_fraction,
        excluded_segments=excluded_segments)
    policy.anchor_candidate_count == 1 && return GrowthAnchor[nearest]

    scale_floor_cm = max(tree.terminal_diameter_cm,
        DEGENERATE_SEGMENT_LENGTH_CM)
    maximum_connector_length_cm = policy.comparable_length_ratio *
        max(maximum_comparable_segment_length_cm, scale_floor_cm)
    projections = _indexed_nearest_segment_projection_candidates(
        segment_index, target;
        maximum_candidates=policy.anchor_candidate_count,
        maximum_accepted_distance_cm=maximum_connector_length_cm,
        excluded_segments=excluded_segments,
        accept_segment=(segment, connector_length_cm) ->
            _segment_is_comparable_construction_scale(
                tree, segment, connector_length_cm, policy))
    anchors = GrowthAnchor[nearest]
    seen_segments = BitSet(nearest.segment == 0 ? Int[] : [nearest.segment])
    for candidate in projections
        candidate.segment in seen_segments && continue
        anchor = _growth_anchor_from_projection(
            tree, candidate.segment, candidate.fraction,
            candidate.projection, target;
            split_range=split_range,
            terminal_bifurcation_split_fraction=
                terminal_bifurcation_split_fraction)
        _growth_terminal_count_delta(tree, anchor) == 1 || continue
        push!(anchors, anchor)
        anchor.segment != 0 && push!(seen_segments, anchor.segment)
        length(anchors) >= policy.anchor_candidate_count && break
    end
    return anchors
end
