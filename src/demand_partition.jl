"""
    partition_demand_points_by_tree(trees, points_cm; weights=ones(...),
                                    names=..., target_counts=nothing)

Partition a common deterministic tissue-demand quadrature among vascular trees
by a multiplicatively weighted nearest-centerline rule. For demand point `x`
and tree `i`, the effective distance is

`delta_i(x) = distance(x, tree_i) / weight_i`.

Every point is assigned to the unique minimum effective distance; exact ties
are resolved by input order. The resulting sets are therefore disjoint and
their union is exactly the supplied point set. Larger weights claim more
distant points and, away from anatomical boundaries, produce the same
approximately `weight^3` volume scaling used by `grow_trees_mcp!`.

When `target_counts` is supplied, every tree receives its exact prescribed
integer load. Sites propose in increasing effective-distance order and trees
retain their closest proposals up to capacity (deterministic many-to-one
deferred acceptance). This preserves a locality preference while enforcing
the equal-flow Murray capacity of supplied roots. It is a stable capacitated
partition, not a claim of globally optimal transport or developmental biology.

This function does not move demand points or alter vascular geometry. The
result is used to prescribe independent arterial-supply and venous-drainage
ownership before either network is constructed.
"""

@inline function _demand_partition_preference_isless(
        costs::Matrix{Float64}, point::Int, first_tree::Int,
        second_tree::Int)
    first_cost = costs[point, first_tree]
    second_cost = costs[point, second_tree]
    return first_cost < second_cost ||
        (first_cost == second_cost && first_tree < second_tree)
end

function _demand_partition_preferences(costs::Matrix{Float64})
    point_count, tree_count = size(costs)
    tree_count <= typemax(Int16) || error(
        "capacity-constrained demand partition has too many trees")
    preferences = Matrix{Int16}(undef, point_count, tree_count)
    Threads.@threads for point in 1:point_count
        @inbounds for position in 1:tree_count
            preferences[point, position] = Int16(position)
        end
        # The number of organ roots is small. In-place insertion sort avoids
        # one allocation per point and supplies a strict deterministic order.
        @inbounds for position in 2:tree_count
            candidate = Int(preferences[point, position])
            cursor = position - 1
            while cursor >= 1 && _demand_partition_preference_isless(
                    costs, point, candidate,
                    Int(preferences[point, cursor]))
                preferences[point, cursor + 1] =
                    preferences[point, cursor]
                cursor -= 1
            end
            preferences[point, cursor + 1] = Int16(candidate)
        end
    end
    return preferences
end

@inline function _demand_partition_tree_rank_isless(
        costs::Matrix{Float64}, tree::Int, first_point::Int,
        second_point::Int)
    first_cost = costs[first_point, tree]
    second_cost = costs[second_point, tree]
    return first_cost < second_cost ||
        (first_cost == second_cost && first_point < second_point)
end

"""Merge two tree-ranked proposal lists and retain exactly `quota` best."""
function _merge_demand_partition_holding(
        held::Vector{Int}, incoming::Vector{Int}, tree::Int, quota::Int,
        costs::Matrix{Float64}, rejected::Vector{Int})
    sort!(incoming; lt=(first, second) ->
        _demand_partition_tree_rank_isless(
            costs, tree, first, second))
    accepted_count = min(quota, length(held) + length(incoming))
    accepted = Vector{Int}(undef, accepted_count)
    first_position = 1
    second_position = 1
    accepted_position = 1
    while accepted_position <= accepted_count
        take_held = second_position > length(incoming) ||
            (first_position <= length(held) &&
             _demand_partition_tree_rank_isless(
                costs, tree, held[first_position],
                incoming[second_position]))
        if take_held
            accepted[accepted_position] = held[first_position]
            first_position += 1
        else
            accepted[accepted_position] = incoming[second_position]
            second_position += 1
        end
        accepted_position += 1
    end
    first_position <= length(held) && append!(
        rejected, @view held[first_position:end])
    second_position <= length(incoming) && append!(
        rejected, @view incoming[second_position:end])
    return accepted
end

"""Exact-capacity deterministic deferred-acceptance assignment."""
function _capacity_constrained_demand_owners(
        costs::Matrix{Float64}, target_counts::Vector{Int})
    point_count, tree_count = size(costs)
    length(target_counts) == tree_count || error(
        "capacity targets must match the tree count")
    all(>=(0), target_counts) || error(
        "capacity targets must be nonnegative")
    sum(target_counts) == point_count || error(
        "capacity targets must sum to the demand-point count")
    preferences = _demand_partition_preferences(costs)
    next_preference = ones(Int16, point_count)
    held = [Int[] for _ in 1:tree_count]
    queue = collect(1:point_count)
    proposal_count = 0
    wave_count = 0
    while !isempty(queue)
        wave_count += 1
        incoming = [Int[] for _ in 1:tree_count]
        for point in queue
            preference = Int(next_preference[point])
            preference <= tree_count || error(
                "capacity-constrained partition exhausted all site preferences")
            tree = Int(preferences[point, preference])
            next_preference[point] += Int16(1)
            push!(incoming[tree], point)
            proposal_count += 1
        end
        rejected = Int[]
        sizehint!(rejected, length(queue))
        for tree in 1:tree_count
            held[tree] = _merge_demand_partition_holding(
                held[tree], incoming[tree], tree, target_counts[tree],
                costs, rejected)
        end
        queue = rejected
    end
    length.(held) == target_counts || error(
        "capacity-constrained partition did not fill every tree quota")
    owners = zeros(Int32, point_count)
    for tree in 1:tree_count, point in held[tree]
        owners[point] == 0 || error(
            "capacity-constrained partition assigned a point twice")
        owners[point] = Int32(tree)
    end
    all(!=(0), owners) || error(
        "capacity-constrained partition left an unassigned point")
    return owners, proposal_count, wave_count
end

function _cpu_tree_distance_matrix(
        indices::AbstractVector{<:SegmentSpatialIndex},
        points_cm::Matrix{Float64})
    n_points = size(points_cm, 1)
    n_trees = length(indices)
    distances = Matrix{Float64}(undef, n_points, n_trees)
    Threads.@threads for point in axes(points_cm, 1)
        x = points_cm[point, 1]
        y = points_cm[point, 2]
        z = points_cm[point, 3]
        @inbounds for tree_index in 1:n_trees
            distances[point, tree_index] = _indexed_segment_distance(
                indices[tree_index], x, y, z)
        end
    end
    return distances
end

function _audit_gpu_tree_distance_matrix!(
        distances::Matrix{Float64},
        indices::AbstractVector{<:SegmentSpatialIndex},
        points_cm::Matrix{Float64}; maximum_samples::Int=4096)
    n_points, n_trees = size(distances)
    n_points == size(points_cm, 1) || error(
        "GPU tree-distance matrix has the wrong point count")
    n_trees == length(indices) || error(
        "GPU tree-distance matrix has the wrong tree count")
    all(isfinite, distances) || error(
        "GPU tree-distance matrix contains a nonfinite value")
    sample_count = min(maximum_samples, n_points)
    sample_count == 0 && return 0
    sample_indices = sample_count == 1 ? Int[1] : unique!(round.(Int,
        range(1, n_points; length=sample_count)))
    for point in sample_indices
        x = points_cm[point, 1]
        y = points_cm[point, 2]
        z = points_cm[point, 3]
        for tree in 1:n_trees
            cpu = _indexed_segment_distance(indices[tree], x, y, z)
            gpu = distances[point, tree]
            tolerance_cm = 2.0e-11 +
                2.0e-11 * max(abs(cpu), abs(gpu), 1.0)
            abs(cpu - gpu) <= tolerance_cm || error(
                "GPU tree-distance sample disagrees with the CPU metric at " *
                "point $(point), tree $(tree): gpu=$(gpu), cpu=$(cpu)")
        end
    end
    return length(sample_indices) * n_trees
end

function partition_demand_points_by_tree(
        trees::AbstractVector{<:GrowthTree},
        points_cm::Matrix{Float64};
        weights::AbstractVector{<:Real}=ones(Float64, length(trees)),
        names::AbstractVector{<:AbstractString}=
            [tree.name for tree in trees],
        target_counts::Union{Nothing, AbstractVector{<:Integer}}=nothing,
        use_gpu::Bool=false,
        gpu_device_count::Int=1)
    n_trees = length(trees)
    n_trees > 0 || error("Demand partition requires at least one vascular tree")
    length(weights) == n_trees || error(
        "Demand partition weights must match the tree count")
    length(names) == n_trees || error(
        "Demand partition names must match the tree count")
    size(points_cm, 2) == 3 || error(
        "Demand points must be an N x 3 matrix in centimeters")
    all(isfinite, points_cm) || error("Demand points must be finite")
    resolved_weights = Float64[weight for weight in weights]
    all(isfinite(weight) && weight > 0.0 for weight in resolved_weights) ||
        error("Demand partition weights must be finite and positive")
    max_weight = maximum(resolved_weights)
    resolved_weights ./= max_weight
    all(!isempty(tree.segment_start) for tree in trees) ||
        error("Every demand-partition tree must contain at least one segment")
    gpu_device_count >= 1 || error(
        "demand-partition GPU device count must be positive")
    _require_gpu_backend(use_gpu)

    indices = [build_segment_index(tree) for tree in trees]
    n_points = size(points_cm, 1)
    owners = Vector{Int32}(undef, n_points)
    raw_distances_cm = Vector{Float64}(undef, n_points)
    effective_distances_cm = Vector{Float64}(undef, n_points)
    assignment_policy = :multiplicative_weighted_nearest
    capacity_proposal_count = 0
    capacity_wave_count = 0
    unconstrained_reassignment_count = 0
    mean_effective_distance_penalty_cm = 0.0
    maximum_effective_distance_penalty_cm = 0.0
    distance_backend = :cpu_indexed_exact
    gpu_cpu_distance_audit_count = 0
    resolved_target_counts = target_counts === nothing ? Int[] :
        Int.(target_counts)
    if target_counts === nothing
        Threads.@threads for point in axes(points_cm, 1)
            x = points_cm[point, 1]
            y = points_cm[point, 2]
            z = points_cm[point, 3]
            best_tree = 0
            best_raw = Inf
            best_effective = Inf
            for tree_index in 1:n_trees
                raw = _indexed_segment_distance(
                    indices[tree_index], x, y, z)
                effective = raw / resolved_weights[tree_index]
                if effective < best_effective ||
                        (effective == best_effective &&
                         tree_index < best_tree)
                    best_tree = tree_index
                    best_raw = raw
                    best_effective = effective
                end
            end
            best_tree > 0 || error(
                "No vascular tree could claim demand point $(point)")
            owners[point] = Int32(best_tree)
            raw_distances_cm[point] = best_raw
            effective_distances_cm[point] = best_effective
        end
    else
        length(resolved_target_counts) == n_trees || error(
            "capacity targets must match the demand-partition tree count")
        all(>(0), resolved_target_counts) || error(
            "every vascular tree must receive a positive capacity target")
        sum(resolved_target_counts) == n_points || error(
            "capacity targets must sum to the demand-point count")
        raw_distance_matrix = if use_gpu
            gpu_distances = _gpu_tree_distance_matrix(
                points_cm, indices;
                gpu_device_count=min(gpu_device_count, n_trees))
            gpu_cpu_distance_audit_count =
                _audit_gpu_tree_distance_matrix!(
                    gpu_distances, indices, points_cm)
            distance_backend = :gpu_float64_cpu_sample_audited
            gpu_distances
        else
            _cpu_tree_distance_matrix(indices, points_cm)
        end
        effective_costs = raw_distance_matrix ./
            reshape(resolved_weights, 1, n_trees)
        owners, capacity_proposal_count, capacity_wave_count =
            _capacity_constrained_demand_owners(
                effective_costs, resolved_target_counts)
        total_penalty = 0.0
        @inbounds for point in 1:n_points
            owner = Int(owners[point])
            raw_distances_cm[point] =
                raw_distance_matrix[point, owner]
            effective_distances_cm[point] =
                effective_costs[point, owner]
            unconstrained_owner = 1
            unconstrained_cost = effective_costs[point, 1]
            for tree in 2:n_trees
                cost = effective_costs[point, tree]
                if cost < unconstrained_cost
                    unconstrained_owner = tree
                    unconstrained_cost = cost
                end
            end
            owner != unconstrained_owner &&
                (unconstrained_reassignment_count += 1)
            penalty = effective_distances_cm[point] - unconstrained_cost
            penalty >= -64eps(max(abs(unconstrained_cost), 1.0)) || error(
                "capacity assignment improved below the pointwise minimum")
            penalty = max(penalty, 0.0)
            total_penalty += penalty
            maximum_effective_distance_penalty_cm = max(
                maximum_effective_distance_penalty_cm, penalty)
        end
        mean_effective_distance_penalty_cm = n_points == 0 ? 0.0 :
            total_penalty / n_points
        assignment_policy = :capacity_constrained_deferred_acceptance
    end

    counts = zeros(Int, n_trees)
    for owner in owners
        counts[Int(owner)] += 1
    end
    any(==(0), counts) && error(
        "Weighted demand partition left at least one tree with no demand: " *
        join(["$(names[index])=$(counts[index])" for index in 1:n_trees], ", "))
    sum(counts) == n_points || error("Demand partition did not conserve points")

    points_by_tree = Vector{Matrix{Float64}}(undef, n_trees)
    for tree_index in 1:n_trees
        points_by_tree[tree_index] = Matrix{Float64}(undef, counts[tree_index], 3)
    end
    cursors = zeros(Int, n_trees)
    for point in axes(points_cm, 1)
        tree_index = Int(owners[point])
        cursors[tree_index] += 1
        destination = cursors[tree_index]
        points_by_tree[tree_index][destination, 1] = points_cm[point, 1]
        points_by_tree[tree_index][destination, 2] = points_cm[point, 2]
        points_by_tree[tree_index][destination, 3] = points_cm[point, 3]
    end
    cursors == counts || error("Demand partition copy did not conserve points")

    audits = Vector{NamedTuple}(undef, n_trees)
    for tree_index in 1:n_trees
        distances = Float64[raw_distances_cm[point]
            for point in eachindex(owners) if owners[point] == tree_index]
        quantiles = Statistics.quantile!(distances, [0.50, 0.95])
        audits[tree_index] = (
            name=String(names[tree_index]),
            points=counts[tree_index],
            fraction=n_points == 0 ? 0.0 : counts[tree_index] / n_points,
            normalized_weight=resolved_weights[tree_index],
            p50_distance_cm=quantiles[1],
            p95_distance_cm=quantiles[2],
            max_distance_cm=maximum(distances),
        )
    end
    println("[demand-partition] points=$(n_points) " *
        join(["$(audit.name)=$(audit.points) " *
              "($(round(100 * audit.fraction; digits=3))%, " *
              "p95=$(round(10 * audit.p95_distance_cm; digits=4)) mm, " *
              "max=$(round(10 * audit.max_distance_cm; digits=4)) mm)"
              for audit in audits], " "))
    target_counts === nothing || println(
        "[demand-partition-capacity] policy=$(assignment_policy) " *
        "targets=$(resolved_target_counts) proposals=$(capacity_proposal_count) " *
        "waves=$(capacity_wave_count) reassigned=$(unconstrained_reassignment_count) " *
        "mean_penalty_mm=$(round(10 * mean_effective_distance_penalty_cm; digits=6)) " *
        "max_penalty_mm=$(round(10 * maximum_effective_distance_penalty_cm; digits=6))")
    flush(stdout)
    return (
        owners=owners,
        points_by_tree=points_by_tree,
        counts=counts,
        normalized_weights=resolved_weights,
        raw_distances_cm=raw_distances_cm,
        effective_distances_cm=effective_distances_cm,
        audits=audits,
        assignment_policy=assignment_policy,
        target_counts=resolved_target_counts,
        capacity_proposal_count=capacity_proposal_count,
        capacity_wave_count=capacity_wave_count,
        unconstrained_reassignment_count=
            unconstrained_reassignment_count,
        mean_effective_distance_penalty_cm=
            mean_effective_distance_penalty_cm,
        maximum_effective_distance_penalty_cm=
            maximum_effective_distance_penalty_cm,
        distance_backend=distance_backend,
        gpu_cpu_distance_audit_count=gpu_cpu_distance_audit_count,
    )
end
