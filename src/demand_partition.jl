"""
    partition_demand_points_by_tree(trees, points_cm; weights=ones(...), names=...)

Partition a common deterministic tissue-demand quadrature among vascular trees
by a multiplicatively weighted nearest-centerline rule. For demand point `x`
and tree `i`, the effective distance is

`delta_i(x) = distance(x, tree_i) / weight_i`.

Every point is assigned to the unique minimum effective distance; exact ties
are resolved by input order. The resulting sets are therefore disjoint and
their union is exactly the supplied point set. Larger weights claim more
distant points and, away from anatomical boundaries, produce the same
approximately `weight^3` volume scaling used by `grow_trees_mcp!`.

This function does not move demand points or alter vascular geometry. The
result is used to prescribe independent arterial-supply and venous-drainage
ownership before either network is constructed.
"""
function partition_demand_points_by_tree(
        trees::AbstractVector{<:GrowthTree},
        points_cm::Matrix{Float64};
        weights::AbstractVector{<:Real}=ones(Float64, length(trees)),
        names::AbstractVector{<:AbstractString}=
            [tree.name for tree in trees])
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

    indices = [build_segment_index(tree) for tree in trees]
    n_points = size(points_cm, 1)
    owners = Vector{Int32}(undef, n_points)
    raw_distances_cm = Vector{Float64}(undef, n_points)
    effective_distances_cm = Vector{Float64}(undef, n_points)
    Threads.@threads for point in axes(points_cm, 1)
        x = points_cm[point, 1]
        y = points_cm[point, 2]
        z = points_cm[point, 3]
        best_tree = 0
        best_raw = Inf
        best_effective = Inf
        for tree_index in 1:n_trees
            raw = _indexed_segment_distance(indices[tree_index], x, y, z)
            effective = raw / resolved_weights[tree_index]
            if effective < best_effective ||
                    (effective == best_effective && tree_index < best_tree)
                best_tree = tree_index
                best_raw = raw
                best_effective = effective
            end
        end
        best_tree > 0 || error("No vascular tree could claim demand point $(point)")
        owners[point] = Int32(best_tree)
        raw_distances_cm[point] = best_raw
        effective_distances_cm[point] = best_effective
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
    flush(stdout)
    return (
        owners=owners,
        points_by_tree=points_by_tree,
        counts=counts,
        normalized_weights=resolved_weights,
        raw_distances_cm=raw_distances_cm,
        effective_distances_cm=effective_distances_cm,
        audits=audits,
    )
end
