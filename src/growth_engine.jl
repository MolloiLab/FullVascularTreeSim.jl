"""
    Main growth orchestration — competitive round-robin growth.

All tree names are config-driven (no hardcoded LAD/LCX/RCA).
Optimized with multi-threading and spatial segment indexing.
"""

_domain_points(domain::VoxelShellDomain) = coverage_target_points(domain; stride=1)

function _viewer_domain_points(domain::VoxelShellDomain; stride::Int=3)
    stride > 0 || error("viewer domain stride must be positive")
    return coverage_target_points_blockwise(domain; block_size=stride)
end

function _surface_sample_matrices(surface::XCATNurbsSurface; n_u::Int, n_v::Int, orient_outward::Bool)
    pts, nrms, _, _ = xcat_sample_surface(surface; n_u=n_u, n_v=n_v, orient_outward=orient_outward)
    n = length(pts)
    points = Matrix{Float64}(undef, n, 3)
    normals = Matrix{Float64}(undef, n, 3)
    k = 1
    for j in axes(pts, 1), i in axes(pts, 2)
        p = pts[j, i]
        nrm = nrms[j, i]
        points[k, 1] = p[1]; points[k, 2] = p[2]; points[k, 3] = p[3]
        normals[k, 1] = nrm[1]; normals[k, 2] = nrm[2]; normals[k, 3] = nrm[3]
        k += 1
    end
    return points, normals
end

# ── Territory assignment (competitive, THREADED) ──
#
# `global_min_dist` stores the EFFECTIVE distance (raw / territory_weight).
# A tree claims a point when its effective distance beats the incumbent's.
# Weight = 1.0 (default) reduces to pure-geometric ownership (original
# behavior); larger weight lets a tree claim more distant points, which
# produces weighted-Voronoi-like territory proportional to weight³ in 3D.
# Supply-radius and p95 thresholds are in raw distance, so callers must
# multiply by owner's weight when comparing to a physical threshold.

function _update_global_min_distances_threaded!(global_min_dist::Vector{Float64}, owner::Vector{Int},
                                                points_cm::Matrix{Float64}, seg_idx::SegmentSpatialIndex,
                                                tree_idx::Int; weight::Float64=1.0)
    n = size(points_cm, 1)
    inv_w = 1.0 / weight
    Threads.@threads for i in 1:n
        d_raw = _indexed_segment_distance(seg_idx, points_cm[i, 1], points_cm[i, 2], points_cm[i, 3])
        d_eff = d_raw * inv_w
        if d_eff < global_min_dist[i]
            global_min_dist[i] = d_eff
            owner[i] = tree_idx
        end
    end
end

# Fallback for incremental update with new segments only (SoA fast path)
function _update_global_min_distances_incremental!(global_min_dist::Vector{Float64}, owner::Vector{Int},
                                                    points_cm::Matrix{Float64}, seg_idx::SegmentSpatialIndex,
                                                    tree_idx::Int, seg_start::Int, seg_end::Int;
                                                    weight::Float64=1.0)
    n = size(points_cm, 1)
    inv_w = 1.0 / weight
    Threads.@threads for i in 1:n
        best_d = global_min_dist[i]
        best_owner = owner[i]
        for s in seg_start:seg_end
            d2 = _point_seg_dist2(seg_idx, s, points_cm[i, 1], points_cm[i, 2], points_cm[i, 3])
            d_raw = sqrt(d2)
            d_eff = d_raw * inv_w
            if d_eff < best_d
                best_d = d_eff
                best_owner = tree_idx
            end
        end
        global_min_dist[i] = best_d
        owner[i] = best_owner
    end
end

function _choose_competitive_frontiers(global_min_dist::Vector{Float64}, owner::AbstractVector{<:Integer},
                                        tree_idx::Int, points_cm::Matrix{Float64};
                                        max_targets::Int, min_separation_cm::Float64,
                                        effective_supply_radius_cm::Float64,
                                        weight::Float64=1.0,
                                        candidate_factor::Int=0)
    # global_min_dist is EFFECTIVE distance (raw * 1/weight_owner). Since all
    # points here have owner == tree_idx, multiply by `weight` to recover raw.
    # Supply-radius comparison is in raw cm.
    scored = Tuple{Float64, Int}[]
    return_limit = candidate_factor > 0 ? max(max_targets * candidate_factor, max_targets) : max_targets
    candidate_limit = candidate_factor > 0 ? return_limit : 0
    for i in eachindex(global_min_dist)
        owner[i] == tree_idx || continue
        d_raw = global_min_dist[i] * weight
        d_raw <= effective_supply_radius_cm && continue
        if candidate_limit == 0
            push!(scored, (d_raw, i))
        elseif length(scored) < candidate_limit
            _heap_push!(scored, (d_raw, i))
        elseif d_raw > scored[1][1]
            _heap_replace_min!(scored, (d_raw, i))
        end
    end
    sort!(scored, by=first, rev=true)
    chosen = Int[]
    sep2 = min_separation_cm * min_separation_cm
    chosen_grid = Dict{NTuple{3, Int}, Vector{SVector{3, Float64}}}()
    inv_sep = min_separation_cm > 0 ? 1.0 / min_separation_cm : Inf
    for (_, idx) in scored
        p = SVector(points_cm[idx, 1], points_cm[idx, 2], points_cm[idx, 3])
        ok = true
        if min_separation_cm > 0
            key = (floor(Int, p[1] * inv_sep), floor(Int, p[2] * inv_sep), floor(Int, p[3] * inv_sep))
            for dz in -1:1, dy in -1:1, dx in -1:1
                cell = get(chosen_grid, (key[1] + dx, key[2] + dy, key[3] + dz), nothing)
                cell === nothing && continue
                for q in cell
                    if sum(abs2, p - q) < sep2
                        ok = false
                        break
                    end
                end
                ok || break
            end
            if ok
                push!(get!(chosen_grid, key, SVector{3, Float64}[]), p)
            end
        end
        if ok
            push!(chosen, idx)
            length(chosen) >= return_limit && break
        end
    end
    return chosen
end

function _choose_competitive_frontiers_by_tree(global_min_dist::Vector{Float64}, owner::AbstractVector{<:Integer},
                                               points_cm::Matrix{Float64};
                                               max_targets_by_tree::Vector{Int},
                                               min_separation_cm::Float64,
                                               effective_supply_radius_cm::Float64,
                                               weights::Vector{Float64},
                                               candidate_factor::Int=0,
                                               exhaustive_by_tree=nothing,
                                               eligible_mask=nothing,
                                               require_uncovered::Bool=true,
                                               priority::Symbol=:farthest)
    priority in (:farthest, :nearest) || error(
        "frontier priority must be :farthest or :nearest")
    n_trees = length(max_targets_by_tree)
    exhaustive = exhaustive_by_tree === nothing ? falses(n_trees) :
        Bool[value for value in exhaustive_by_tree]
    length(exhaustive) == n_trees ||
        error("exhaustive frontier flags must match the tree count")
    eligible_mask === nothing || length(eligible_mask) == length(global_min_dist) ||
        error("eligible frontier mask must match the distance-field length")
    scored_by_tree = [Tuple{Float64, Int}[] for _ in 1:n_trees]
    candidate_limits = [
        exhaustive[ti] || priority === :nearest ? 0 :
            candidate_factor > 0 ?
                max(max_targets_by_tree[ti] * candidate_factor,
                    max_targets_by_tree[ti]) : 0
        for ti in 1:n_trees
    ]

    @inbounds for i in eachindex(global_min_dist)
        eligible_mask !== nothing && !eligible_mask[i] && continue
        ti = owner[i]
        (ti <= 0 || ti > n_trees) && continue
        max_targets = max_targets_by_tree[ti]
        max_targets <= 0 && continue
        d_raw = global_min_dist[i] * weights[ti]
        require_uncovered && d_raw <= effective_supply_radius_cm && continue
        scored = scored_by_tree[ti]
        candidate_limit = candidate_limits[ti]
        if candidate_limit == 0
            push!(scored, (d_raw, i))
        elseif length(scored) < candidate_limit
            _heap_push!(scored, (d_raw, i))
        elseif d_raw > scored[1][1]
            _heap_replace_min!(scored, (d_raw, i))
        end
    end

    chosen_by_tree = [Int[] for _ in 1:n_trees]
    sep2 = min_separation_cm * min_separation_cm
    inv_sep = min_separation_cm > 0 ? 1.0 / min_separation_cm : Inf
    for ti in 1:n_trees
        max_targets = max_targets_by_tree[ti]
        max_targets <= 0 && continue
        scored = scored_by_tree[ti]
        sort!(scored, by=first, rev=priority === :farthest)
        chosen = chosen_by_tree[ti]
        return_limit = exhaustive[ti] ? length(scored) :
            candidate_limits[ti] > 0 ? candidate_limits[ti] : max_targets
        chosen_grid = Dict{NTuple{3, Int}, Vector{SVector{3, Float64}}}()
        for (_, idx) in scored
            p = SVector(points_cm[idx, 1], points_cm[idx, 2], points_cm[idx, 3])
            ok = true
            if min_separation_cm > 0 && !exhaustive[ti]
                key = (floor(Int, p[1] * inv_sep), floor(Int, p[2] * inv_sep), floor(Int, p[3] * inv_sep))
                for dz in -1:1, dy in -1:1, dx in -1:1
                    cell = get(chosen_grid, (key[1] + dx, key[2] + dy, key[3] + dz), nothing)
                    cell === nothing && continue
                    for q in cell
                        if sum(abs2, p - q) < sep2
                            ok = false
                            break
                        end
                    end
                    ok || break
                end
                if ok
                    push!(get!(chosen_grid, key, SVector{3, Float64}[]), p)
                end
            end
            if ok
                push!(chosen, idx)
                length(chosen) >= return_limit && break
            end
        end
    end
    return chosen_by_tree
end

"""
Choose the number of terminals constructed from one frozen tissue-distance
field. A positive `refinement_rounds` reserves several progressively smaller
distance refreshes near the terminal budget, reducing the approximation error
of batched farthest-point sampling without serializing the whole run.
"""
function _refined_frontier_batch(base_batch::Int, remaining::Int,
                                 refinement_rounds::Int,
                                 minimum_batch::Int)
    base_batch > 0 || error("base frontier batch must be positive")
    remaining >= 0 || error("remaining frontier budget must be nonnegative")
    refinement_rounds >= 0 || error("frontier refinement rounds must be nonnegative")
    minimum_batch > 0 || error("minimum frontier batch must be positive")
    remaining == 0 && return 0
    refinement_rounds == 0 && return min(base_batch, remaining)
    tapered_batch = max(minimum_batch, cld(remaining, refinement_rounds))
    return min(base_batch, remaining, tapered_batch)
end

function _coverage_graph_components(points_cm::Matrix{Float64}, sgrid::GraphSpatialGrid,
                                    graph_component::Vector{Int})
    point_component, _ = _coverage_graph_components_and_indices(points_cm, sgrid, graph_component)
    return point_component
end

function _coverage_graph_indices(points_cm::Matrix{Float64}, sgrid::GraphSpatialGrid)
    graph_indices = Vector{Int}(undef, size(points_cm, 1))
    Threads.@threads for i in axes(points_cm, 1)
        p = SVector(points_cm[i, 1], points_cm[i, 2], points_cm[i, 3])
        graph_idx, _ = _nearest_graph_index(sgrid, p)
        graph_indices[i] = graph_idx
    end
    return graph_indices
end

function _coverage_graph_components_and_indices(points_cm::Matrix{Float64}, sgrid::GraphSpatialGrid,
                                                graph_component::Vector{Int})
    point_component = Vector{Int}(undef, size(points_cm, 1))
    graph_indices = Vector{Int}(undef, size(points_cm, 1))
    Threads.@threads for i in axes(points_cm, 1)
        p = SVector(points_cm[i, 1], points_cm[i, 2], points_cm[i, 3])
        graph_idx, _ = _nearest_graph_index(sgrid, p)
        graph_indices[i] = graph_idx
        point_component[i] = graph_component[graph_idx]
    end
    return point_component, graph_indices
end

function _graph_component_diagnostics(graph::DomainGraph, component::Vector{Int}, component_count::Int)
    n_nodes = length(graph.points)
    sizes = zeros(Int, component_count)
    for comp in component
        sizes[comp] += 1
    end
    largest = isempty(sizes) ? 0 : maximum(sizes)
    isolated = count(isempty, graph.neighbors)
    edges = sum(length, graph.neighbors) ÷ 2
    return (
        components=component_count,
        largest_component_nodes=largest,
        largest_component_fraction=n_nodes == 0 ? NaN : largest / n_nodes,
        isolated_nodes=isolated,
        edges=edges,
    )
end

function _tree_graph_components(tree::GrowthTree, sgrid::GraphSpatialGrid,
                                graph_component::Vector{Int},
                                max_seed_gap_cm::Float64;
                                graph=nothing,
                                domain=nothing)
    comps = Set{Int}()
    best_legal_idx = 0
    best_dist = Inf
    for p in tree.vertices
        graph_idx, dist = _nearest_graph_index(sgrid, p)
        legal_idx = graph_idx
        legal_dist = dist
        if graph !== nothing && domain !== nothing &&
                _point_in_domain(domain, p) &&
                !_edge_stays_in_domain(domain, p, graph.points[graph_idx])
            legal_idx = 0
            candidate_count = min(length(graph.points), 64)
            while candidate_count > 0
                candidates = _exact_k_nearest_point_indices(
                    sgrid.points, sgrid.grid, p, candidate_count)
                candidate = findfirst(index ->
                    _edge_stays_in_domain(domain, p, graph.points[index]),
                    candidates)
                if candidate !== nothing
                    legal_idx = candidates[candidate]
                    legal_dist = norm(graph.points[legal_idx] - p)
                    break
                end
                candidate_count == length(graph.points) && break
                candidate_count = min(length(graph.points), 2 * candidate_count)
            end
        end
        legal_idx == 0 && continue
        if legal_dist < best_dist
            best_dist = legal_dist
            best_legal_idx = legal_idx
        end
        legal_dist <= max_seed_gap_cm &&
            push!(comps, graph_component[legal_idx])
    end
    if isempty(comps) && best_legal_idx != 0
        push!(comps, graph_component[best_legal_idx])
    end
    return comps
end

function _enforce_component_reachability!(global_min_dist::Vector{Float64}, owner::AbstractVector{<:Integer},
                                          points_cm::Matrix{Float64}, point_components::Vector{Int},
                                          tree_components::Vector{Set{Int}},
                                          seg_indices::Dict{String, SegmentSpatialIndex},
                                          branch_names::Vector{String},
                                          territory_w_arr::Vector{Float64})
    corrected = 0
    unclaimed = 0
    n_trees = length(branch_names)
    @inbounds for i in eachindex(owner)
        current = owner[i]
        comp = point_components[i]
        if current > 0 && comp in tree_components[current]
            continue
        end

        best_eff = Inf
        best_owner = 0
        x = points_cm[i, 1]
        y = points_cm[i, 2]
        z = points_cm[i, 3]
        for ti in 1:n_trees
            comp in tree_components[ti] || continue
            d = _indexed_segment_distance(seg_indices[branch_names[ti]], x, y, z)
            d_eff = d / territory_w_arr[ti]
            if d_eff < best_eff
                best_eff = d_eff
                best_owner = ti
            end
        end

        if best_owner == 0
            global_min_dist[i] = Inf
            owner[i] = 0
            unclaimed += 1
        else
            global_min_dist[i] = best_eff
            owner[i] = best_owner
            corrected += 1
        end
    end
    return corrected, unclaimed
end

function _tree_can_reach_point(ti::Int, idx::Int,
                               point_components::AbstractVector{Int},
                               tree_components::Vector{Set{Int}})
    isempty(point_components) && return true
    1 <= ti <= length(tree_components) || return false
    return point_components[idx] in tree_components[ti]
end

function _territory_floor_counts(branch_names::Vector{String},
                                 branch_caps::Dict{String, Int},
                                 n_points::Int,
                                 min_initial_territory_fraction::Float64,
                                 max_initial_territory_points_per_tree::Int)
    n_trees = length(branch_names)
    min_counts = zeros(Int, n_trees)
    n_points <= 0 && return min_counts
    0.0 <= min_initial_territory_fraction <= 1.0 ||
        error("min_initial_territory_fraction must be in [0, 1]")
    frac = min_initial_territory_fraction
    frac <= 0.0 && return min_counts
    max_per_tree = max(max_initial_territory_points_per_tree, 0)
    max_per_tree == 0 && return min_counts

    active = [ti for ti in 1:n_trees if get(branch_caps, branch_names[ti], 0) > 0]
    isempty(active) && return min_counts
    total_cap = sum(get(branch_caps, branch_names[ti], 0) for ti in active)
    for ti in active
        cap = get(branch_caps, branch_names[ti], 0)
        expected = total_cap > 0 ? n_points * cap / total_cap : n_points / length(active)
        floor_count = floor(Int, frac * expected)
        if n_points >= length(active)
            floor_count = max(floor_count, 1)
        end
        min_counts[ti] = min(cap, max_per_tree, floor_count)
    end

    while sum(min_counts) > n_points
        ti = argmax(min_counts)
        min_counts[ti] -= 1
    end
    return min_counts
end

function _redistribute_branch_caps_by_territory!(branch_caps::Dict{String, Int},
                                                 branch_names::Vector{String},
                                                 owner_counts::Vector{Int},
                                                 total_added::Dict{String, Int};
                                                 total_budget::Int,
                                                 weights::Vector{Float64})
    total_budget >= 0 || error("adaptive branch-cap total_budget must be nonnegative")
    n_trees = length(branch_names)
    n_trees == 0 && return false
    length(owner_counts) == n_trees || error("owner_counts length does not match branch_names")
    length(weights) == n_trees || error("weights length does not match branch_names")
    all(w -> isfinite(w) && w > 0.0, weights) ||
        error("adaptive branch-cap weights must be finite and positive")

    old_caps = [get(branch_caps, name, 0) for name in branch_names]
    added = [get(total_added, name, 0) for name in branch_names]
    capacity = [max(owner_counts[i], added[i]) for i in 1:n_trees]
    floors = copy(added)
    required = sum(floors)
    budget = max(total_budget, required)
    residual = [max(capacity[i] - floors[i], 0) for i in 1:n_trees]
    allocatable = min(budget - required, sum(residual))
    new_caps = copy(floors)

    if allocatable > 0
        weighted = [residual[i] * weights[i] for i in 1:n_trees]
        total_weight = sum(weighted)
        if total_weight > 0.0
            shares = weighted ./ total_weight .* allocatable
            additions = min.(floor.(Int, shares), residual)
            remaining = allocatable - sum(additions)
            order = sortperm(collect(1:n_trees); by=i -> shares[i] - floor(shares[i]), rev=true)
            while remaining > 0 && any(additions .< residual)
                for idx in order
                    additions[idx] >= residual[idx] && continue
                    additions[idx] += 1
                    remaining -= 1
                    remaining <= 0 && break
                end
            end
            new_caps .+= additions
        end
    end

    changed = false
    for (i, name) in enumerate(branch_names)
        if old_caps[i] != new_caps[i]
            branch_caps[name] = new_caps[i]
            changed = true
        end
    end
    return changed
end

function _push_closest_candidate!(candidates::Vector{Tuple{Float64, Int, Float64}},
                                  item::Tuple{Float64, Int, Float64},
                                  limit::Int)
    limit <= 0 && return nothing
    if length(candidates) < limit
        push!(candidates, item)
        return nothing
    end
    worst_pos = 1
    worst_score = candidates[1][1]
    @inbounds for pos in 2:length(candidates)
        score = candidates[pos][1]
        if score > worst_score
            worst_score = score
            worst_pos = pos
        end
    end
    if item[1] < worst_score
        candidates[worst_pos] = item
    end
    return nothing
end

function _enforce_initial_territory_floor!(global_min_dist::AbstractVector{Float64},
                                           owner::AbstractVector{<:Integer},
                                           points_cm::AbstractMatrix{Float64},
                                           point_components::AbstractVector{Int},
                                           tree_components::Vector{Set{Int}},
                                           seg_indices::Dict{String, SegmentSpatialIndex},
                                           trees::Dict{String, GrowthTree},
                                           branch_names::Vector{String},
                                           territory_w_arr::Vector{Float64},
                                           min_counts::Vector{Int})
    n_trees = length(branch_names)
    counts = zeros(Int, n_trees)
    @inbounds for ti0 in owner
        ti = Int(ti0)
        1 <= ti <= n_trees && (counts[ti] += 1)
    end

    added_by_tree = zeros(Int, n_trees)
    total_reassigned = 0
    total_unfilled = 0
    @inbounds for ti in 1:n_trees
        needed = min_counts[ti] - counts[ti]
        needed <= 0 && continue
        tree = trees[branch_names[ti]]
        seg_idx = seg_indices[branch_names[ti]]
        candidate_limit = min(size(points_cm, 1), max(needed * 16, needed, 64))
        candidates = Tuple{Float64, Int, Float64}[]
        sizehint!(candidates, candidate_limit)
        for idx in axes(points_cm, 1)
            Int(owner[idx]) == ti && continue
            old = Int(owner[idx])
            if 1 <= old <= n_trees && counts[old] <= min_counts[old]
                continue
            end
            _tree_can_reach_point(ti, idx, point_components, tree_components) || continue
            d_raw = if isempty(tree.segment_start)
                p = SVector(points_cm[idx, 1], points_cm[idx, 2], points_cm[idx, 3])
                norm(p - tree.vertices[tree.root_vertex])
            else
                _indexed_segment_distance(seg_idx, points_cm[idx, 1], points_cm[idx, 2], points_cm[idx, 3])
            end
            isfinite(d_raw) || continue
            d_eff = d_raw / territory_w_arr[ti]
            current_eff = isfinite(global_min_dist[idx]) ? global_min_dist[idx] : 0.0
            # Approximate the constrained territory projection by moving the
            # points that add the least weighted-distance cost, rather than the
            # points that are simply closest to the underfilled receiver.
            _push_closest_candidate!(candidates, (d_eff - current_eff, idx, d_eff), candidate_limit)
        end

        sort!(candidates, by=first)
        for (_, idx, d_eff) in candidates
            needed <= 0 && break
            Int(owner[idx]) == ti && continue
            old = Int(owner[idx])
            if 1 <= old <= n_trees
                counts[old] <= min_counts[old] && continue
                counts[old] -= 1
            end
            owner[idx] = ti
            global_min_dist[idx] = d_eff
            counts[ti] += 1
            added_by_tree[ti] += 1
            total_reassigned += 1
            needed -= 1
        end
        total_unfilled += max(needed, 0)
    end
    return total_reassigned, total_unfilled, added_by_tree, counts
end

function _round_distance_stats!(raw_dists::Vector{Float64},
                                owner_counts::Vector{Int},
                                per_tree_dists::Vector{Vector{Float64}},
                                               global_min_dist::Vector{Float64},
                                               owner::AbstractVector{<:Integer},
                                               territory_weights::Vector{Float64};
                                               point_count::Int=length(global_min_dist))
    0 <= point_count <= length(global_min_dist) || error(
        "distance-stat point count is out of bounds")
    length(raw_dists) >= point_count || error(
        "distance-stat workspace is smaller than point count")
    fill!(owner_counts, 0)
    for buf in per_tree_dists
        empty!(buf)
    end

    n_trees = length(territory_weights)
    current_max = -Inf
    valid_count = 0
    unclaimed = 0
    @inbounds for i in 1:point_count
        ti = owner[i]
        if !(1 <= ti <= n_trees)
            unclaimed += 1
            continue
        end
        d_raw = global_min_dist[i] * territory_weights[ti]
        valid_count += 1
        raw_dists[valid_count] = d_raw
        current_max = max(current_max, d_raw)
        owner_counts[ti] += 1
        push!(per_tree_dists[ti], d_raw)
    end

    if unclaimed > 0
        raw_dists[(valid_count + 1):(valid_count + unclaimed)] .= Inf
        global_q = Statistics.quantile!(raw_dists, [0.50, 0.95])
        current_max = Inf
    elseif valid_count == 0
        global_q = [NaN, Inf]
        current_max = NaN
    else
        valid_dists = raw_dists[1:valid_count]
        global_q = Statistics.quantile!(valid_dists, [0.50, 0.95])
    end
    per_tree_p50 = Vector{Float64}(undef, n_trees)
    per_tree_p95 = Vector{Float64}(undef, n_trees)
    per_tree_max = Vector{Float64}(undef, n_trees)
    for ti in 1:n_trees
        buf = per_tree_dists[ti]
        if isempty(buf)
            per_tree_p50[ti] = NaN
            per_tree_p95[ti] = Inf
            per_tree_max[ti] = NaN
        else
            per_tree_max[ti] = maximum(buf)
            q = Statistics.quantile!(buf, [0.50, 0.95])
            per_tree_p50[ti] = q[1]
            per_tree_p95[ti] = q[2]
        end
    end
    return (
        p50=global_q[1],
        p95=global_q[2],
        max=current_max,
        per_tree_p50=per_tree_p50,
        per_tree_p95=per_tree_p95,
        per_tree_max=per_tree_max,
        unclaimed=unclaimed,
    )
end

function _segment_stays_in_domain(domain::VoxelShellDomain,
                                  a::SVector{3, Float64},
                                  b::SVector{3, Float64})
    return _segment_stays_in_voxel_domain(domain, a, b)
end

function _snap_growth_path_terminal!(
        path_points::Vector{SVector{3, Float64}},
        anchor_point::SVector{3, Float64},
        target::SVector{3, Float64},
        domain::VoxelShellDomain,
        max_terminal_snap_cm::Float64)
    isempty(path_points) && return :rejected
    snap_distance_cm = norm(target - path_points[end])
    snap_distance_cm <= DEGENERATE_SEGMENT_LENGTH_CM && return :already_exact
    snap_distance_cm <= max_terminal_snap_cm || return :rejected

    # A nearest graph center can lie just beyond the physical target. Appending
    # the target would then double back along the final route edge and create a
    # self-overlap. If the target lies on that edge, shorten the edge exactly.
    previous = length(path_points) == 1 ? anchor_point : path_points[end - 1]
    endpoint = path_points[end]
    edge = endpoint - previous
    edge_length2_cm = sum(abs2, edge)
    if edge_length2_cm > DEGENERATE_SEGMENT_LENGTH2_CM
        fraction = dot(target - previous, edge) / edge_length2_cm
        tolerance = 64eps(Float64)
        if -tolerance <= fraction <= 1.0 + tolerance
            projection = previous + clamp(fraction, 0.0, 1.0) * edge
            if norm(target - projection) <= DEGENERATE_SEGMENT_LENGTH_CM &&
                    _segment_stays_in_domain(domain, previous, target)
                if norm(target - previous) <= DEGENERATE_SEGMENT_LENGTH_CM
                    pop!(path_points)
                else
                    path_points[end] = target
                end
                return :trimmed_to_target
            end
        end
    end

    _segment_stays_in_domain(domain, endpoint, target) || return :rejected
    push!(path_points, target)
    return :appended_target
end

# ── Main growth loop ──

function _path_length_from_anchor(anchor::SVector{3, Float64},
                                  points::Vector{SVector{3, Float64}})
    total = 0.0
    prev = anchor
    for p in points
        total += norm(p - prev)
        prev = p
    end
    return total
end

function _growth_poiseuille_resistance(length_cm::Float64, diameter_cm::Float64;
                                       viscosity_poise::Float64=0.035)
    (length_cm <= 0.0 || diameter_cm <= 0.0) && return 0.0
    radius_cm = 0.5 * diameter_cm
    return 8.0 * viscosity_poise * length_cm / (pi * radius_cm^4)
end

function _growth_hydraulic_guard_evaluation(
        tree::GrowthTree,
        anchor::GrowthAnchor,
        path_points::Vector{SVector{3, Float64}};
        enabled::Bool,
        hydraulic_reference_resistance::Float64,
        hydraulic_existing_path_weight::Float64,
        path_length_cost_weight::Float64,
        branchpoint_depth_cost_weight::Float64,
        max_terminal_path_resistance_rel::Float64,
        max_terminal_path_length_cm::Float64,
        max_branchpoint_generation::Int,
        blood_viscosity_poise::Float64,
        hydraulic_cost_weight::Float64,
        hydraulic_reference_length_cm::Float64,
        max_new_branch_resistance_rel::Float64,
        min_hydraulic_score_cm::Float64,
        effective_supply_radius_cm::Float64,
        global_effective_distance_cm::Float64,
        territory_weight::Float64)
    if !enabled || hydraulic_reference_resistance <= 0.0
        return (accepted=true, new_branch_resistance_rel=NaN,
            terminal_path_resistance_rel=NaN,
            terminal_path_length_cm=NaN, branchpoint_generation=0,
            hydraulic_score_cm=NaN)
    end
    _growth_anchor_matches_tree(tree, anchor) || return (
        accepted=false, new_branch_resistance_rel=NaN,
        terminal_path_resistance_rel=NaN,
        terminal_path_length_cm=NaN, branchpoint_generation=typemax(Int),
        hydraulic_score_cm=-Inf)
    current_anchor, current_path, _ = _canonicalize_growth_path_prefix(
        tree, anchor,
        _remove_degenerate_path_edges(anchor.point, path_points))
    current_path = _remove_degenerate_path_edges(
        current_anchor.point, current_path)
    isempty(current_path) && return (
        accepted=false, new_branch_resistance_rel=NaN,
        terminal_path_resistance_rel=NaN,
        terminal_path_length_cm=NaN, branchpoint_generation=typemax(Int),
        hydraulic_score_cm=-Inf)

    route_length = _path_length_from_anchor(
        current_anchor.point, current_path)
    new_branch_resistance = _growth_poiseuille_resistance(
        route_length, max(tree.terminal_diameter_cm, eps(Float64));
        viscosity_poise=blood_viscosity_poise)
    new_branch_rel = new_branch_resistance / hydraulic_reference_resistance
    need_anchor_resistance = hydraulic_existing_path_weight > 0.0 ||
        isfinite(max_terminal_path_resistance_rel)
    anchor_path_length_cm = (path_length_cost_weight > 0.0 ||
        isfinite(max_terminal_path_length_cm)) ?
        _growth_path_length_to_anchor(tree, current_anchor) : 0.0
    terminal_path_length_cm = anchor_path_length_cm + route_length
    branchpoint_generation = (branchpoint_depth_cost_weight > 0.0 ||
        max_branchpoint_generation < typemax(Int)) ?
        _growth_branchpoint_generation_to_anchor(tree, current_anchor) + 1 : 1
    anchor_rel = need_anchor_resistance ?
        _growth_path_resistance_to_anchor(tree, current_anchor;
            viscosity_poise=blood_viscosity_poise) /
            hydraulic_reference_resistance : 0.0
    terminal_path_rel = anchor_rel + new_branch_rel
    weighted_cost_rel = new_branch_rel +
        hydraulic_existing_path_weight * anchor_rel
    coverage_gain_cm = max(
        global_effective_distance_cm * territory_weight -
            effective_supply_radius_cm, 0.0)
    hydraulic_score_cm = coverage_gain_cm / (
        1.0 +
        hydraulic_cost_weight * log1p(max(weighted_cost_rel, 0.0)) +
        path_length_cost_weight * terminal_path_length_cm /
            max(hydraulic_reference_length_cm, eps(Float64)) +
        branchpoint_depth_cost_weight * branchpoint_generation)
    accepted = new_branch_rel <= max_new_branch_resistance_rel &&
        terminal_path_rel <= max_terminal_path_resistance_rel &&
        terminal_path_length_cm <= max_terminal_path_length_cm &&
        branchpoint_generation <= max_branchpoint_generation &&
        hydraulic_score_cm >= min_hydraulic_score_cm
    return (
        accepted=accepted,
        new_branch_resistance_rel=new_branch_rel,
        terminal_path_resistance_rel=terminal_path_rel,
        terminal_path_length_cm=terminal_path_length_cm,
        branchpoint_generation=branchpoint_generation,
        hydraulic_score_cm=hydraulic_score_cm,
    )
end

function _growth_path_resistance_to_vertex(tree::GrowthTree, vertex::Int;
                                           viscosity_poise::Float64=0.035)
    resistance = 0.0
    v = vertex
    while v != 0
        seg = tree.incoming_segment[v]
        seg == 0 && break
        a = tree.vertices[tree.segment_start[seg]]
        b = tree.vertices[tree.segment_end[seg]]
        resistance += _growth_poiseuille_resistance(norm(b - a), tree.segment_diameter_cm[seg];
            viscosity_poise=viscosity_poise)
        v = tree.parent_vertex[v]
    end
    return resistance
end

function _growth_path_resistance_to_anchor(tree::GrowthTree, anchor::GrowthAnchor;
                                           viscosity_poise::Float64=0.035)
    anchor.segment == 0 && return _growth_path_resistance_to_vertex(tree, anchor.vertex;
        viscosity_poise=viscosity_poise)
    seg = anchor.segment
    start_v = tree.segment_start[seg]
    partial_length = norm(anchor.point - tree.vertices[start_v])
    return _growth_path_resistance_to_vertex(tree, start_v;
            viscosity_poise=viscosity_poise) +
        _growth_poiseuille_resistance(partial_length, tree.segment_diameter_cm[seg];
            viscosity_poise=viscosity_poise)
end

function _growth_vertex_path_resistances(tree::GrowthTree;
                                         viscosity_poise::Float64=0.035)
    path_resistance = zeros(Float64, length(tree.vertices))
    roots = [v for v in eachindex(tree.vertices) if tree.parent_vertex[v] == 0]
    for root in roots
        stack = copy(tree.children[root])
        while !isempty(stack)
            v = pop!(stack)
            seg = tree.incoming_segment[v]
            if seg != 0
                parent = tree.segment_start[seg]
                a = tree.vertices[parent]
                b = tree.vertices[v]
                path_resistance[v] = path_resistance[parent] +
                    _growth_poiseuille_resistance(norm(b - a), tree.segment_diameter_cm[seg];
                        viscosity_poise=viscosity_poise)
            end
            append!(stack, tree.children[v])
        end
    end
    return path_resistance
end

function _growth_vertex_path_lengths(tree::GrowthTree)
    path_length = zeros(Float64, length(tree.vertices))
    roots = [v for v in eachindex(tree.vertices) if tree.parent_vertex[v] == 0]
    for root in roots
        stack = copy(tree.children[root])
        while !isempty(stack)
            v = pop!(stack)
            seg = tree.incoming_segment[v]
            if seg != 0
                parent = tree.segment_start[seg]
                a = tree.vertices[parent]
                b = tree.vertices[v]
                path_length[v] = path_length[parent] + norm(b - a)
            end
            append!(stack, tree.children[v])
        end
    end
    return path_length
end

function _growth_vertex_branchpoint_generations(tree::GrowthTree)
    branch_gen = zeros(Int, length(tree.vertices))
    roots = [v for v in eachindex(tree.vertices) if tree.parent_vertex[v] == 0]
    for root in roots
        stack = copy(tree.children[root])
        while !isempty(stack)
            v = pop!(stack)
            parent = tree.parent_vertex[v]
            parent_gen = parent == 0 ? 0 : branch_gen[parent]
            branch_gen[v] = parent_gen == 0 ? 1 :
                parent_gen + (length(tree.children[parent]) == 1 ? 0 : 1)
            append!(stack, tree.children[v])
        end
    end
    return branch_gen
end

function _growth_path_length_to_vertex(tree::GrowthTree, vertex::Int)
    path_length = 0.0
    v = vertex
    while v != 0
        seg = tree.incoming_segment[v]
        seg == 0 && break
        a = tree.vertices[tree.segment_start[seg]]
        b = tree.vertices[tree.segment_end[seg]]
        path_length += norm(b - a)
        v = tree.parent_vertex[v]
    end
    return path_length
end

function _growth_path_length_to_anchor(tree::GrowthTree, anchor::GrowthAnchor)
    anchor.segment == 0 && return _growth_path_length_to_vertex(tree, anchor.vertex)
    seg = anchor.segment
    start_v = tree.segment_start[seg]
    return _growth_path_length_to_vertex(tree, start_v) +
        norm(anchor.point - tree.vertices[start_v])
end

function _growth_branchpoint_generation_to_vertex(tree::GrowthTree, vertex::Int)
    branch_gen = 0
    v = vertex
    while v != 0
        parent = tree.parent_vertex[v]
        parent == 0 && break
        branch_gen == 0 && (branch_gen = 1)
        length(tree.children[parent]) > 1 && (branch_gen += 1)
        v = parent
    end
    return max(branch_gen, vertex == tree.root_vertex ? 0 : 1)
end

function _growth_branchpoint_generation_to_anchor(tree::GrowthTree, anchor::GrowthAnchor)
    anchor.segment == 0 && return _growth_branchpoint_generation_to_vertex(tree, anchor.vertex)
    return _growth_branchpoint_generation_to_vertex(tree, tree.segment_start[anchor.segment])
end

function _candidate_anchor_info(tree::GrowthTree, seg_idx::SegmentSpatialIndex,
                                point::SVector{3, Float64},
                                vertex_path_resistance::Vector{Float64},
                                vertex_path_length::Vector{Float64},
                                vertex_branch_generation::Vector{Int};
                                use_indexed_anchor::Bool=false,
                                split_range=(0.0, 1.0),
                                terminal_bifurcation_split_fraction::Float64=0.5,
                                viscosity_poise::Float64=0.035)
    split_range = _validate_anchor_split_range(split_range)
    anchor = use_indexed_anchor ?
        _find_growth_anchor_indexed(tree, seg_idx, point;
            split_range=split_range,
            terminal_bifurcation_split_fraction=terminal_bifurcation_split_fraction) :
        _find_growth_anchor(tree, point;
            split_range=split_range,
            terminal_bifurcation_split_fraction=terminal_bifurcation_split_fraction)
    if anchor.segment != 0
        seg_id = anchor.segment
        start_v = tree.segment_start[seg_id]
        partial_len = norm(anchor.point - tree.vertices[start_v])
        partial_r = _growth_poiseuille_resistance(partial_len, tree.segment_diameter_cm[seg_id];
            viscosity_poise=viscosity_poise)
        return anchor.point,
            vertex_path_resistance[start_v] + partial_r,
            vertex_path_length[start_v] + partial_len,
            vertex_branch_generation[start_v]
    end
    vertex = anchor.vertex
    return anchor.point, vertex_path_resistance[vertex],
        vertex_path_length[vertex], vertex_branch_generation[vertex]
end

function _rank_frontiers_by_hydraulic_score(frontiers::Vector{Int}, tree::GrowthTree,
                                            seg_idx::SegmentSpatialIndex,
                                            points_cm::Matrix{Float64},
                                            global_min_dist::Vector{Float64},
                                            weight::Float64;
                                            batch::Int,
                                            rank_candidate_factor::Int,
                                            effective_supply_radius_cm::Float64,
                                            hydraulic_cost_weight::Float64,
                                            hydraulic_existing_path_weight::Float64,
                                            hydraulic_reference_resistance::Float64,
                                            path_length_cost_weight::Float64,
                                            branchpoint_depth_cost_weight::Float64,
                                            hydraulic_reference_length_cm::Float64,
                                            blood_viscosity_poise::Float64,
                                            anchor_split_range::Tuple{Float64, Float64},
                                            terminal_bifurcation_split_fraction::Float64,
                                            use_indexed_anchor::Bool)
    rank_candidate_factor <= 0 && return frontiers
    (hydraulic_cost_weight <= 0.0 &&
        path_length_cost_weight <= 0.0 &&
        branchpoint_depth_cost_weight <= 0.0) && return frontiers
    hydraulic_reference_resistance <= 0.0 && return frontiers
    isempty(frontiers) && return frontiers

    pool_n = min(length(frontiers), max(batch * rank_candidate_factor, batch))
    vertex_r = _growth_vertex_path_resistances(tree; viscosity_poise=blood_viscosity_poise)
    vertex_len = _growth_vertex_path_lengths(tree)
    vertex_branch_gen = _growth_vertex_branchpoint_generations(tree)
    scored = Vector{Tuple{Float64, Float64, Int}}()
    sizehint!(scored, pool_n)
    @inbounds for pos in 1:pool_n
        idx = frontiers[pos]
        p = SVector(points_cm[idx, 1], points_cm[idx, 2], points_cm[idx, 3])
        anchor_point, anchor_r, anchor_len, anchor_branch_gen = _candidate_anchor_info(
            tree, seg_idx, p, vertex_r, vertex_len, vertex_branch_gen;
            use_indexed_anchor=use_indexed_anchor,
            split_range=anchor_split_range,
            terminal_bifurcation_split_fraction=terminal_bifurcation_split_fraction,
            viscosity_poise=blood_viscosity_poise)
        route_len = max(norm(p - anchor_point), global_min_dist[idx] * weight)
        new_branch_r = _growth_poiseuille_resistance(route_len, max(tree.terminal_diameter_cm, eps(Float64));
            viscosity_poise=blood_viscosity_poise)
        new_branch_rel = new_branch_r / hydraulic_reference_resistance
        anchor_rel = anchor_r / hydraulic_reference_resistance
        weighted_cost_rel = new_branch_rel + hydraulic_existing_path_weight * anchor_rel
        terminal_path_len = anchor_len + route_len
        branch_depth = max(anchor_branch_gen + 1, 1)
        coverage_gain_cm = max(global_min_dist[idx] * weight - effective_supply_radius_cm, 0.0)
        score = coverage_gain_cm / (
            1.0 +
            hydraulic_cost_weight * log1p(max(weighted_cost_rel, 0.0)) +
            path_length_cost_weight * terminal_path_len / max(hydraulic_reference_length_cm, eps(Float64)) +
            branchpoint_depth_cost_weight * branch_depth)
        push!(scored, (score, coverage_gain_cm, idx))
    end
    sort!(scored, by=x -> (x[1], x[2]), rev=true)
    ranked = [idx for (_, _, idx) in scored]
    if pool_n < length(frontiers)
        append!(ranked, @view frontiers[(pool_n + 1):end])
    end
    return ranked
end

function _p95_or_nan(values::Vector{Float64})
    isempty(values) && return NaN
    return Statistics.quantile(copy(values), 0.95)
end

function _stall_progress_update(current_p95::Float64,
                                reference_p95::Float64,
                                target_p95::Float64,
                                min_improvement_cm::Float64,
                                min_gap_reduction_fraction::Float64)
    if !isfinite(reference_p95)
        return (reference=current_p95, rounds=0, observed=0.0, required=0.0)
    end
    remaining_gap = isfinite(target_p95) ? max(reference_p95 - target_p95, 0.0) : 0.0
    required = max(min_improvement_cm, min_gap_reduction_fraction * remaining_gap)
    observed = reference_p95 - current_p95
    if observed >= required
        return (reference=current_p95, rounds=0, observed=observed, required=required)
    end
    return (reference=reference_p95, rounds=1, observed=observed, required=required)
end

function _prune_growth_checkpoints!(checkpoint_dir::AbstractString, keep_last::Int)
    keep_last <= 0 && return
    files = filter(readdir(checkpoint_dir)) do name
        startswith(name, "growth_checkpoint_round") && endswith(name, ".jls")
    end
    sort!(files)
    excess = length(files) - keep_last
    excess <= 0 && return
    for name in files[1:excess]
        rm(joinpath(checkpoint_dir, name); force=true)
    end
end

function _write_growth_checkpoint!(checkpoint_dir::AbstractString,
                                   trees::Dict{String, GrowthTree};
                                   round_num::Int,
                                   total_added::Dict{String, Int},
                                   branch_caps::Dict{String, Int},
                                   current_p95::Float64,
                                   current_max::Float64,
                                   tree_best_p95::Dict{String, Float64},
                                   tree_stall::Dict{String, Int},
                                   tree_saturated::Dict{String, Bool},
                                   stall_rounds::Int,
                                   keep_last::Int,
                                   diagnostics::NamedTuple=(;))
    mkpath(checkpoint_dir)
    stamp = Dates.format(Dates.now(), "yyyymmdd_HHMMSS")
    base = "growth_checkpoint_round$(lpad(string(round_num), 6, '0'))_$(stamp).jls"
    tmp_path = joinpath(checkpoint_dir, base * ".tmp")
    final_path = joinpath(checkpoint_dir, base)
    payload = Dict{String, Any}(
        "schema_version" => 2,
        "checkpoint_scope" =>
            "diagnostic_tree_snapshot_not_exact_resume",
        "created_at" => string(Dates.now()),
        "round" => round_num,
        "total_added" => copy(total_added),
        "branch_caps" => copy(branch_caps),
        "current_p95_cm" => current_p95,
        "current_max_cm" => current_max,
        "tree_best_p95" => copy(tree_best_p95),
        "tree_stall" => copy(tree_stall),
        "tree_saturated" => copy(tree_saturated),
        "stall_rounds" => stall_rounds,
        "tree_names" => sort(collect(keys(trees))),
        "total_segments" => sum(length(tree.segment_start) for tree in values(trees)),
        "total_vertices" => sum(length(tree.vertices) for tree in values(trees)),
        "diagnostics" => Dict(
            String(key) => value for (key, value) in pairs(diagnostics)),
        "trees" => trees,
    )
    open(tmp_path, "w") do io
        Serialization.serialize(io, payload)
    end
    mv(tmp_path, final_path; force=true)
    open(joinpath(checkpoint_dir, "latest_checkpoint.txt"), "w") do io
        println(io, final_path)
    end
    _prune_growth_checkpoints!(checkpoint_dir, keep_last)
    return final_path
end

function _nearest_site_partition_for_growth(
        query_points_cm::Matrix{Float64},
        site_points_cm::Matrix{Float64};
        use_gpu::Bool=false,
        gpu_state=nothing)
    site_grid = _exact_site_grid(site_points_cm)
    if use_gpu && gpu_state !== nothing
        started_at = time()
        try
            device = _gpu_nearest_site_partition(
                gpu_state, site_points_cm, site_grid)
            query_count = size(query_points_cm, 1)
            length(device.owners) == query_count || error(
                "nearest-site CUDA owner count does not match coverage points")
            length(device.distances2) == query_count || error(
                "nearest-site CUDA distance count does not match coverage points")
            owners = copy(device.owners)
            distances2 = copy(device.distances2)
            for query in device.ambiguous_queries
                1 <= query <= query_count || error(
                    "nearest-site CUDA ambiguity index is invalid")
                point = SVector(
                    query_points_cm[query, 1],
                    query_points_cm[query, 2],
                    query_points_cm[query, 3])
                owner, _ = _exact_nearest_point_index(
                    site_points_cm, site_grid, point)
                owners[query] = Int32(owner)
                dx = point[1] - site_points_cm[owner, 1]
                dy = point[2] - site_points_cm[owner, 2]
                dz = point[3] - site_points_cm[owner, 3]
                distances2[query] = dx * dx + dy * dy + dz * dz
            end
            counts = zeros(Int, size(site_points_cm, 1))
            @inbounds for owner in owners
                1 <= owner <= length(counts) || error(
                    "nearest-site CUDA kernel returned an invalid owner")
                counts[Int(owner)] += 1
            end
            return (
                owners=owners,
                counts=counts,
                distances2=distances2,
                backend=:gpu_guarded,
                ambiguous_queries=length(device.ambiguous_queries),
                seconds=time() - started_at,
            )
        catch exception
            @warn "CUDA nearest-terminal partition failed; using exact CPU partition" exception
        end
    end
    started_at = time()
    result = _exact_nearest_site_partition_cpu(
        query_points_cm, site_points_cm; site_grid=site_grid)
    return merge(result, (seconds=time() - started_at,))
end

"""
Audit the final nearest-terminal demand partition without changing the tree.

CUDA may provide a diagnostic partition, but acceptance is always recomputed by
the exact CPU implementation. A failed audit is a construction failure; it does
not schedule relocation, subdivision, or additional repair frontiers.
"""
function _growth_terminal_capacity_audit(
        trees::Dict{String, GrowthTree}, branch_names::Vector{String},
        points_cm::Matrix{Float64}, maximum_load::Int;
        use_gpu::Bool=false,
        gpu_state=nothing)
    maximum_load > 0 || error(
        "nearest-terminal capacity audit requires a positive maximum load")
    length(branch_names) == 1 || error(
        "nearest-terminal capacity audit requires one connected growth tree")
    tree = trees[only(branch_names)]
    terminals = _eligible_terminal_vertices(tree; skip_xcat=true)
    predicted_terminal_count =
        tree.subtree_terminal_count[tree.root_vertex]
    length(terminals) == predicted_terminal_count || error(
        "predicted terminal count $(predicted_terminal_count) does not match " *
        "the $(length(terminals)) non-XCAT terminal outlets")
    isempty(terminals) && return (
        ready=false,
        minimum_load=0,
        maximum_load=0,
        empty_terminals=0,
        overloaded_terminals=0,
        overload_excess_targets=size(points_cm, 1),
        backend=:none,
        ambiguous_queries=0,
        cpu_confirmed=false,
        gpu_cpu_owner_mismatches=0,
        seconds=0.0,
    )

    terminal_points_cm = Matrix{Float64}(undef, length(terminals), 3)
    for (position, terminal) in enumerate(terminals)
        point = tree.vertices[terminal]
        terminal_points_cm[position, 1] = point[1]
        terminal_points_cm[position, 2] = point[2]
        terminal_points_cm[position, 3] = point[3]
    end
    tentative = _nearest_site_partition_for_growth(
        points_cm, terminal_points_cm;
        use_gpu=use_gpu, gpu_state=gpu_state)
    total_seconds = tentative.seconds
    gpu_cpu_owner_mismatches = 0
    partition = tentative
    if tentative.backend !== :cpu
        started_at = time()
        authority = _exact_nearest_site_partition_cpu(
            points_cm, terminal_points_cm)
        total_seconds += time() - started_at
        gpu_cpu_owner_mismatches = count(
            position -> tentative.owners[position] !=
                authority.owners[position],
            eachindex(tentative.owners))
        partition = merge(authority, (
            backend=:gpu_then_cpu_authority,
            ambiguous_queries=tentative.ambiguous_queries,
            seconds=total_seconds,
        ))
    end
    counts = partition.counts
    empty_count = count(==(0), counts)
    overloaded_count = count(>(maximum_load), counts)
    excess_targets = sum(max(load - maximum_load, 0) for load in counts;
        init=0)
    return (
        ready=empty_count == 0 && overloaded_count == 0,
        minimum_load=minimum(counts),
        maximum_load=maximum(counts),
        empty_terminals=empty_count,
        overloaded_terminals=overloaded_count,
        overload_excess_targets=excess_targets,
        backend=partition.backend,
        ambiguous_queries=partition.ambiguous_queries,
        cpu_confirmed=true,
        gpu_cpu_owner_mismatches=gpu_cpu_owner_mismatches,
        seconds=partition.seconds,
    )
end

function _register_growth_murray_saturation!(
        tree::GrowthTree,
        rejection,
        saturated_segments::BitSet,
        excluded_anchor_segments::BitSet)
    rejection === nothing && return 0
    hasproperty(rejection, :reason) &&
        rejection.reason in (
            :murray_radius_expansion_overlap,
            :murray_terminal_capacity_exhausted,
        ) || return 0
    hasproperty(rejection, :saturated_segments) || return 0
    before = length(saturated_segments)
    for segment in rejection.saturated_segments
        push!(saturated_segments, segment)
        union!(excluded_anchor_segments,
            _growth_downstream_attachment_segments(tree, segment))
    end
    return length(saturated_segments) - before
end

function _register_growth_fixed_capacity_saturation!(
        tree::GrowthTree,
        saturated_segments::BitSet,
        excluded_anchor_segments::BitSet;
        gamma::Float64,
        proximal_gamma::Float64,
        transition_diameter_cm::Float64)
    root_capacity_saturated = false
    if tree.root_diameter_cm > 0.0
        root_capacity = _terminal_capacity_limit(
            tree.root_diameter_cm, tree.terminal_diameter_cm;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
        root_capacity_saturated =
            tree.subtree_terminal_count[tree.root_vertex] + 1 > root_capacity
    end

    before_saturated = length(saturated_segments)
    before_excluded = length(excluded_anchor_segments)
    for segment in eachindex(tree.segment_start)
        tree.is_xcat[segment] || continue
        segment in excluded_anchor_segments && continue
        downstream = tree.segment_end[segment]
        _fixed_segment_accepts_terminal(
            tree, segment, tree.subtree_terminal_count[downstream];
            added=1,
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm) && continue
        push!(saturated_segments, segment)
        union!(excluded_anchor_segments,
            _growth_downstream_attachment_segments(tree, segment))
    end
    return (
        root_capacity_saturated=root_capacity_saturated,
        new_saturated_segments=
            length(saturated_segments) - before_saturated,
        new_excluded_attachments=
            length(excluded_anchor_segments) - before_excluded,
    )
end

function _growth_anchor_local_collision_segments(
        tree::GrowthTree,
        anchor::GrowthAnchor,
        candidate_radius_cm::Float64,
        obstacle_radii_cm::Vector{Float64},
        maximum_obstacle_radius_cm::Float64)
    isempty(tree.segment_start) && return Int[]
    length(obstacle_radii_cm) == length(tree.segment_start) ||
        error("local growth-collision radii do not match tree segments")
    search_limit_cm = candidate_radius_cm + maximum_obstacle_radius_cm
    isfinite(search_limit_cm) && search_limit_cm >= 0.0 ||
        error("local growth-collision search limit must be finite and nonnegative")

    local_segments = Set{Int}()
    vertex_best_cm = Dict{Int, Float64}()
    queue_vertices = Int[]
    queue_distances_cm = Float64[]
    function seed_vertex!(vertex::Int, distance_cm::Float64)
        previous = get(vertex_best_cm, vertex, Inf)
        distance_cm >= previous && return
        vertex_best_cm[vertex] = distance_cm
        push!(queue_vertices, vertex)
        push!(queue_distances_cm, distance_cm)
        return
    end

    if anchor.segment == 0
        seed_vertex!(anchor.vertex, 0.0)
    else
        segment = anchor.segment
        1 <= segment <= length(tree.segment_start) ||
            error("growth anchor contains an invalid segment")
        push!(local_segments, segment)
        start_vertex = tree.segment_start[segment]
        end_vertex = tree.segment_end[segment]
        seed_vertex!(start_vertex,
            norm(anchor.point - tree.vertices[start_vertex]))
        seed_vertex!(end_vertex,
            norm(anchor.point - tree.vertices[end_vertex]))
    end

    cursor = 1
    tolerance_cm = 128.0 * eps(Float64) * max(search_limit_cm, 1.0)
    while cursor <= length(queue_vertices)
        vertex = queue_vertices[cursor]
        distance_cm = queue_distances_cm[cursor]
        cursor += 1
        distance_cm > get(vertex_best_cm, vertex, Inf) + tolerance_cm && continue
        distance_cm > search_limit_cm + tolerance_cm && continue

        incident_segments = Int[]
        incoming = tree.incoming_segment[vertex]
        incoming != 0 && push!(incident_segments, incoming)
        for child in tree.children[vertex]
            child_segment = tree.incoming_segment[child]
            child_segment != 0 && push!(incident_segments, child_segment)
        end
        for segment in incident_segments
            segment == anchor.segment && continue
            push!(local_segments, segment)
            start_vertex = tree.segment_start[segment]
            end_vertex = tree.segment_end[segment]
            other_vertex = start_vertex == vertex ? end_vertex : start_vertex
            next_distance_cm = distance_cm + norm(
                tree.vertices[end_vertex] - tree.vertices[start_vertex])
            next_distance_cm <= search_limit_cm + tolerance_cm &&
                seed_vertex!(other_vertex, next_distance_cm)
        end
    end
    return sort!(collect(local_segments))
end

function _growth_free_graph_sources(
        graph::DomainGraph,
        domain::VoxelShellDomain,
        tree::GrowthTree,
        segment_index::SegmentSpatialIndex,
        anchor::GrowthAnchor,
        candidate_radius_cm::Float64,
        obstacle_radii_cm::Vector{Float64},
        maximum_obstacle_radius_cm::Float64,
        maximum_xcat_radius_cm::Float64;
        max_anchor_gap_cm::Float64=Inf,
        source_limit::Int=16,
        sgrid=nothing,
        collision_state=nothing,
        routing_cache=nothing,
        gpu_source_batch_size::Int=64,
        external_collision_obstacles=(),
        additional_edge_clearance=(edge_start, edge_stop) -> true,
        diagnostic_ref=nothing)
    gpu_source_batch_size > 0 || error("gpu source batch size must be positive")
    source_started_at = time_ns()
    point_ids = graph.voxel_index_map
    maximum_clearance_cm = candidate_radius_cm + maximum_obstacle_radius_cm
    anchor_external_xcat = _anchor_touches_xcat(tree, anchor) &&
        !_point_in_domain(domain, anchor.point)
    function full_cpu_clear(graph_point)
        _growth_graph_edge_has_compact_clearance(
            tree, graph_point, graph_point, candidate_radius_cm,
            obstacle_radii_cm, maximum_obstacle_radius_cm;
            segment_index=segment_index) || return false
        isempty(_growth_path_compact_collisions(
            tree, anchor, SVector{3, Float64}[graph_point];
            candidate_radius_cm=candidate_radius_cm,
            segment_index=segment_index,
            obstacle_radii_cm=obstacle_radii_cm,
            maximum_obstacle_radius_cm=maximum_obstacle_radius_cm,
            maximum_xcat_radius_cm=maximum_xcat_radius_cm,
            obstacle_radii_validated=true)) || return false
        isempty(_growth_path_external_tree_collisions(
            anchor.point, SVector{3, Float64}[graph_point],
            candidate_radius_cm, external_collision_obstacles)) || return false
        return additional_edge_clearance(anchor.point, graph_point)
    end
    generic_cpu_clear = Dict{Int, Bool}()
    # Generic route-graph paging revisits earlier exact nearest nodes as the
    # page doubles. The tree, anchor, daughter radius, and fixed-XCAT geometry
    # are invariant for this source-discovery call, so cache the exact exit
    # excess by graph-node identity. NaN is an uncomputed sentinel; the
    # physical result is always finite and nonnegative.
    external_gap_cache = anchor_external_xcat && isfinite(max_anchor_gap_cm) ?
        fill(NaN, length(graph.points)) : Float64[]
    candidates = Tuple{Float64, Int}[]
    global_fallback_used = false
    global_fallback_examined = 0

    function globally_paged_cpu_sources()
        sgrid === nothing && error(
            "complete A* source fallback requires the graph spatial grid")
        global_fallback_used = true
        fallback_sources = Int[]
        screened = BitSet()
        candidate_count = min(
            length(graph.points), max(64, 8 * source_limit))
        while candidate_count > 0
            nearest = _exact_k_nearest_point_indices(
                sgrid.points, sgrid.grid, anchor.point, candidate_count)
            for graph_index in nearest
                graph_index in screened && continue
                push!(screened, graph_index)
                global_fallback_examined += 1
                graph_point = graph.points[graph_index]
                if anchor_external_xcat && isfinite(max_anchor_gap_cm)
                    external_gap_cm = external_gap_cache[graph_index]
                    if isnan(external_gap_cm)
                        external_gap_cm =
                            _growth_xcat_exit_excess_length_cm(
                                tree, anchor, graph_point,
                                candidate_radius_cm;
                                segment_index=segment_index,
                                obstacle_radii_cm=obstacle_radii_cm,
                                maximum_xcat_radius_cm=
                                    maximum_xcat_radius_cm)
                        external_gap_cache[graph_index] = external_gap_cm
                    end
                    external_gap_cm <=
                        max_anchor_gap_cm * (1.0 + 1.0e-9) || continue
                elseif !anchor_external_xcat &&
                        !_segment_stays_in_domain(
                            domain, anchor.point, graph_point)
                    continue
                end
                clear = get!(generic_cpu_clear, graph_index) do
                    full_cpu_clear(graph_point)
                end
                clear || continue
                push!(fallback_sources, graph_index)
                length(fallback_sources) >= source_limit &&
                    return fallback_sources
            end
            candidate_count == length(graph.points) && break
            candidate_count = min(length(graph.points), 2 * candidate_count)
        end
        return fallback_sources
    end

    function report_sources!(sources)
        diagnostic_ref === nothing || (diagnostic_ref[] = (
            local_candidate_count=length(candidates),
            local_eligible_count=length(eligible_indices),
            global_fallback_used=global_fallback_used,
            global_fallback_examined=global_fallback_examined,
            source_count=length(sources),
            maximum_source_connector_cm=isempty(sources) ? 0.0 : maximum(
                norm(graph.points[source] - anchor.point)
                for source in sources),
        ))
        return sources
    end
    if point_ids === nothing
        sgrid === nothing && error(
            "A* source discovery on a generic route graph requires its spatial grid")
        candidate_count = min(length(graph.points), max(64, 8 * source_limit))
        while candidate_count > 0
            empty!(candidates)
            nearest = _exact_k_nearest_point_indices(
                sgrid.points, sgrid.grid, anchor.point, candidate_count)
            append!(candidates,
                (norm(graph.points[index] - anchor.point), index)
                for index in nearest)
            candidate_count == length(graph.points) && break
            # Page outward only when the current exact neighborhood does not
            # contain enough legal connectors. Most anchors resolve in the
            # first page; blocked or boundary anchors retain a complete path.
            clear_candidates = 0
            for (_, graph_index) in candidates
                graph_point = graph.points[graph_index]
                if anchor_external_xcat && isfinite(max_anchor_gap_cm)
                    external_gap_cm = external_gap_cache[graph_index]
                    if isnan(external_gap_cm)
                        external_gap_cm =
                            _growth_xcat_exit_excess_length_cm(
                                tree, anchor, graph_point,
                                candidate_radius_cm;
                                segment_index=segment_index,
                                obstacle_radii_cm=obstacle_radii_cm,
                                maximum_xcat_radius_cm=
                                    maximum_xcat_radius_cm)
                        external_gap_cache[graph_index] = external_gap_cm
                    end
                    external_gap_cm <= max_anchor_gap_cm * (1.0 + 1.0e-9) ||
                        continue
                elseif !anchor_external_xcat &&
                        !_segment_stays_in_domain(
                            domain, anchor.point, graph_point)
                    continue
                end
                clear = get!(generic_cpu_clear, graph_index) do
                    full_cpu_clear(graph_point)
                end
                clear && (clear_candidates += 1)
            end
            clear_candidates >= source_limit && break
            candidate_count = min(length(graph.points), 2 * candidate_count)
        end
    else
        size(point_ids) == size(domain.mask) ||
            error("Growth route graph and route domain dimensions differ")
        ci, cj, ck = _point_to_voxel_index(
            domain.origin_cm, domain.spacing_cm, size(domain.mask), anchor.point)
        search_extent_cm = maximum_clearance_cm +
            (anchor_external_xcat && isfinite(max_anchor_gap_cm) ?
                max_anchor_gap_cm : 0.0)
        search_ring = max(2, ceil(Int,
            search_extent_cm / minimum(domain.spacing_cm)) + 2)
        i_lo = max(1, ci - search_ring)
        i_hi = min(size(point_ids, 1), ci + search_ring)
        j_lo = max(1, cj - search_ring)
        j_hi = min(size(point_ids, 2), cj + search_ring)
        k_lo = max(1, ck - search_ring)
        k_hi = min(size(point_ids, 3), ck + search_ring)
        for k in k_lo:k_hi, j in j_lo:j_hi, i in i_lo:i_hi
            graph_index = Int(point_ids[i, j, k])
            graph_index > 0 || continue
            push!(candidates, (
                norm(graph.points[graph_index] - anchor.point), graph_index))
        end
    end
    sort!(candidates; by=value -> (value[1], value[2]))

    eligible_indices = Int[]
    seen = Set{Int}()
    for (_, graph_index) in candidates
        graph_index in seen && continue
        push!(seen, graph_index)
        graph_point = graph.points[graph_index]
        if anchor_external_xcat && isfinite(max_anchor_gap_cm)
            external_gap_cm = external_gap_cache[graph_index]
            if isnan(external_gap_cm)
                external_gap_cm = _growth_xcat_exit_excess_length_cm(
                    tree, anchor, graph_point, candidate_radius_cm;
                    segment_index=segment_index,
                    obstacle_radii_cm=obstacle_radii_cm,
                    maximum_xcat_radius_cm=maximum_xcat_radius_cm)
                external_gap_cache[graph_index] = external_gap_cm
            end
            external_gap_cm <= max_anchor_gap_cm * (1.0 + 1.0e-9) || continue
        elseif !anchor_external_xcat &&
                !_segment_stays_in_domain(domain, anchor.point, graph_point)
            continue
        end
        push!(eligible_indices, graph_index)
    end

    gpu_ready = collision_state !== nothing &&
        collision_state.gpu_enabled && !isempty(tree.segment_start) &&
        !_anchor_touches_xcat(tree, anchor) && point_ids !== nothing
    gpu_screen_enabled = gpu_ready &&
        (collision_state.gpu_source_mode === :always ||
         (collision_state.gpu_source_mode === :adaptive &&
          collision_state.gpu_source_preferred))
    if !gpu_screen_enabled
        sources = Int[]
        for graph_index in eligible_indices
            clear = get(generic_cpu_clear, graph_index, false)
            if point_ids !== nothing || !haskey(generic_cpu_clear, graph_index)
                clear = full_cpu_clear(graph.points[graph_index])
            end
            clear || continue
            push!(sources, graph_index)
            length(sources) >= source_limit && break
        end
        isempty(sources) && point_ids !== nothing &&
            (sources = globally_paged_cpu_sources())
        if collision_state !== nothing
            elapsed = time_ns() - source_started_at
            _record_growth_source_cpu!(
                collision_state, elapsed; gpu_ready=gpu_ready)
        end
        return report_sources!(sources)
    end

    local_segments = _growth_anchor_local_collision_segments(
        tree, anchor, candidate_radius_cm,
        obstacle_radii_cm, maximum_obstacle_radius_cm)
    function local_cpu_clear(graph_point)
        isempty(_growth_path_compact_collisions(
            tree, anchor, SVector{3, Float64}[graph_point];
            candidate_radius_cm=candidate_radius_cm,
            segment_index=segment_index,
            obstacle_radii_cm=obstacle_radii_cm,
            maximum_obstacle_radius_cm=maximum_obstacle_radius_cm,
            maximum_xcat_radius_cm=maximum_xcat_radius_cm,
            candidate_segments_override=local_segments,
            obstacle_radii_validated=true)) || return false
        isempty(_growth_path_external_tree_collisions(
            anchor.point, SVector{3, Float64}[graph_point],
            candidate_radius_cm, external_collision_obstacles)) || return false
        return additional_edge_clearance(anchor.point, graph_point)
    end

    function finish_gpu_source_call!()
        elapsed = time_ns() - source_started_at
        return _record_growth_source_gpu!(collision_state, elapsed)
    end

    sources = Int[]
    for chunk_start in 1:gpu_source_batch_size:length(eligible_indices)
        chunk_stop = min(
            chunk_start + gpu_source_batch_size - 1, length(eligible_indices))
        chunk = @view eligible_indices[chunk_start:chunk_stop]
        query_starts = fill(anchor.point, length(chunk))
        query_stops = SVector{3, Float64}[
            graph.points[index] for index in chunk]
        query_radii_cm = fill(candidate_radius_cm, length(chunk))
        gpu_screen = _growth_gpu_queries_maybe_collide_nonlocal!(
            collision_state,
            query_starts, query_stops, query_radii_cm,
            local_segments)
        gpu_maybe = gpu_screen === nothing ? nothing :
            gpu_screen.maybe_collisions
        if gpu_maybe === nothing
            collision_state.source_gpu_cpu_fallback_queries += length(chunk)
        else
            collision_state.source_gpu_certified_queries += count(!, gpu_maybe)
            collision_state.source_gpu_cpu_fallback_queries += count(identity, gpu_maybe)
        end
        for position in eachindex(chunk)
            graph_index = chunk[position]
            graph_point = graph.points[graph_index]
            clear = if gpu_maybe === nothing || gpu_maybe[position]
                full_cpu_clear(graph_point)
            else
                local_cpu_clear(graph_point)
            end
            clear || continue
            push!(sources, graph_index)
            if length(sources) >= source_limit
                finish_gpu_source_call!()
                return report_sources!(sources)
            end
        end
    end
    isempty(sources) && point_ids !== nothing &&
        (sources = globally_paged_cpu_sources())
    finish_gpu_source_call!()
    return report_sources!(sources)
end

mutable struct GrowthCollisionState
    obstacle_radii_cm::Vector{Float64}
    maximum_obstacle_radius_cm::Float64
    maximum_xcat_radius_cm::Float64
    gpu_state::Any
    gpu_state_owner::Bool
    gpu_enabled::Bool
    gpu_failed::Bool
    gpu_min_pairs::Int
    gpu_query_count::Int64
    gpu_pair_count::Int64
    gpu_negative_pair_count::Int64
    gpu_positive_pair_count::Int64
    gpu_nanoseconds::Int64
    gpu_fallback_count::Int64
    gpu_source_mode::Symbol
    gpu_source_activation_nanoseconds::Int64
    gpu_source_preferred::Bool
    source_cpu_gpu_ready_samples::Vector{Int64}
    source_gpu_trial_samples::Vector{Int64}
    source_gpu_trial_active::Bool
    source_gpu_trial_rejected::Bool
    source_cpu_calls::Int64
    source_cpu_nanoseconds::Int64
    source_gpu_calls::Int64
    source_gpu_nanoseconds::Int64
    source_gpu_certified_queries::Int64
    source_gpu_cpu_fallback_queries::Int64
end

const GPU_SOURCE_ADAPTIVE_MIN_CPU_SAMPLES = 8
const GPU_SOURCE_ADAPTIVE_MIN_GPU_SAMPLES = 8
const GPU_SOURCE_ADAPTIVE_SAMPLE_WINDOW = 16
const GPU_SOURCE_ADAPTIVE_REQUIRED_SPEEDUP = 1.05

function _push_growth_source_sample!(samples::Vector{Int64}, elapsed::Int64)
    push!(samples, elapsed)
    length(samples) > GPU_SOURCE_ADAPTIVE_SAMPLE_WINDOW && popfirst!(samples)
    return samples
end

function _growth_source_median_nanoseconds(samples::Vector{Int64})
    isempty(samples) && return typemax(Int64)
    ordered = sort(copy(samples))
    # The lower median is intentionally conservative for GPU activation: at
    # least half of recent eligible CPU calls must exceed the threshold.
    return ordered[cld(length(ordered), 2)]
end

function _refresh_growth_collision_state!(state::GrowthCollisionState,
                                          tree::GrowthTree)
    segment_count = length(tree.segment_start)
    resize!(state.obstacle_radii_cm, segment_count)
    maximum_radius_cm = 0.0
    maximum_xcat_radius_cm = -Inf
    @inbounds for segment in 1:segment_count
        radius_cm = 0.5 * tree.segment_diameter_cm[segment]
        isfinite(radius_cm) && radius_cm > 0.0 ||
            error("growth-tree obstacle radii must be finite and positive")
        state.obstacle_radii_cm[segment] = radius_cm
        maximum_radius_cm = max(maximum_radius_cm, radius_cm)
        tree.is_xcat[segment] &&
            (maximum_xcat_radius_cm = max(maximum_xcat_radius_cm, radius_cm))
    end
    state.maximum_obstacle_radius_cm = maximum_radius_cm
    state.maximum_xcat_radius_cm = maximum_xcat_radius_cm
    return state
end

function _disable_growth_collision_gpu!(state::GrowthCollisionState, exception;
                                        operation::AbstractString)
    if state.gpu_state !== nothing && state.gpu_state_owner
        try
            _gpu_free_growth_collision_state!(state.gpu_state)
        catch cleanup_exception
            @warn "CUDA growth-collision cleanup also failed" exception=cleanup_exception
        end
    end
    state.gpu_state = nothing
    state.gpu_enabled = false
    state.gpu_failed = true
    state.gpu_fallback_count += 1
    @warn "CUDA growth-collision screening failed; retaining authoritative CPU path" operation=operation exception=exception
    return state
end

function GrowthCollisionState(tree::GrowthTree;
                              use_gpu::Bool=false,
                              segment_index=nothing,
                              gpu_device_count::Int=1,
                              gpu_min_pairs::Int=512,
                              gpu_source_mode::Symbol=:adaptive,
                              gpu_source_activation_seconds::Float64=0.01)
    gpu_min_pairs >= 1 || error("gpu_min_pairs must be positive")
    gpu_device_count >= 1 || error("gpu_device_count must be positive")
    !use_gpu && gpu_device_count != 1 && error(
        "gpu_device_count > 1 requires use_gpu=true")
    gpu_source_mode in (:never, :adaptive, :always) || error(
        "gpu_source_mode must be :never, :adaptive, or :always")
    isfinite(gpu_source_activation_seconds) &&
        gpu_source_activation_seconds >= 0.0 || error(
        "gpu_source_activation_seconds must be finite and nonnegative")
    source_activation_nanoseconds = round(
        Int64, gpu_source_activation_seconds * 1.0e9)
    state = GrowthCollisionState(
        Float64[], 0.0, -Inf, nothing, true, use_gpu, false, gpu_min_pairs,
        0, 0, 0, 0, 0, 0,
        gpu_source_mode, source_activation_nanoseconds,
        gpu_source_mode === :always, Int64[], Int64[], false, false,
        0, 0, 0, 0, 0, 0)
    _refresh_growth_collision_state!(state, tree)
    if use_gpu
        segment_index === nothing && error(
            "GPU growth-collision state requires a segment index")
        length(segment_index.ax) == length(tree.segment_start) || error(
            "GPU growth-collision segment index is stale at initialization")
        try
            state.gpu_state = if gpu_device_count == 1
                _gpu_init_growth_collision_state(
                    segment_index.ax, segment_index.ay, segment_index.az,
                    segment_index.bx, segment_index.by, segment_index.bz,
                    state.obstacle_radii_cm;
                    grid_cell_size_cm=segment_index.cell_size,
                    grid_origin_cm=segment_index.origin,
                    grid_dims=segment_index.dims)
            else
                _gpu_init_growth_collision_state_pool(
                    segment_index.ax, segment_index.ay, segment_index.az,
                    segment_index.bx, segment_index.by, segment_index.bz,
                    state.obstacle_radii_cm, gpu_device_count;
                    grid_cell_size_cm=segment_index.cell_size,
                    grid_origin_cm=segment_index.origin,
                    grid_dims=segment_index.dims)
            end
        catch exception
            _disable_growth_collision_gpu!(state, exception;
                operation="initialization")
        end
    end
    return state
end

"""Create a counter-local, non-owning view of one immutable GPU snapshot."""
function _growth_collision_screening_clone(state::GrowthCollisionState)
    return GrowthCollisionState(
        state.obstacle_radii_cm,
        state.maximum_obstacle_radius_cm,
        state.maximum_xcat_radius_cm,
        state.gpu_state,
        false,
        state.gpu_enabled,
        state.gpu_failed,
        state.gpu_min_pairs,
        0, 0, 0, 0, 0, 0,
        state.gpu_source_mode,
        state.gpu_source_activation_nanoseconds,
        state.gpu_source_preferred,
        Int64[], Int64[], false, state.source_gpu_trial_rejected,
        0, 0, 0, 0, 0, 0)
end

"""Merge instrumentation from a non-owning screening clone."""
function _merge_growth_collision_screening_counters!(
        destination::GrowthCollisionState,
        source::GrowthCollisionState)
    for field in (
            :gpu_query_count, :gpu_pair_count,
            :gpu_negative_pair_count, :gpu_positive_pair_count,
            :gpu_nanoseconds, :gpu_fallback_count,
            :source_cpu_calls, :source_cpu_nanoseconds,
            :source_gpu_calls, :source_gpu_nanoseconds,
            :source_gpu_certified_queries,
            :source_gpu_cpu_fallback_queries)
        setproperty!(destination, field,
            getproperty(destination, field) + getproperty(source, field))
    end
    destination.source_gpu_trial_rejected |=
        source.source_gpu_trial_rejected
    return destination
end

function _record_growth_source_cpu!(
        state::GrowthCollisionState, elapsed_nanoseconds::Integer;
        gpu_ready::Bool)
    elapsed_nanoseconds >= 0 || error(
        "growth source CPU timing must be nonnegative")
    elapsed_nanoseconds <= typemax(Int64) || error(
        "growth source CPU timing exceeds Int64")
    elapsed = Int64(elapsed_nanoseconds)
    state.source_cpu_calls += 1
    state.source_cpu_nanoseconds += elapsed
    if gpu_ready && state.gpu_source_mode === :adaptive &&
            !state.gpu_source_preferred
        _push_growth_source_sample!(
            state.source_cpu_gpu_ready_samples, elapsed)
        if length(state.source_cpu_gpu_ready_samples) >=
                GPU_SOURCE_ADAPTIVE_MIN_CPU_SAMPLES &&
                _growth_source_median_nanoseconds(
                    state.source_cpu_gpu_ready_samples) >=
                    state.gpu_source_activation_nanoseconds
            state.gpu_source_preferred = true
            state.source_gpu_trial_active = true
            state.source_gpu_trial_rejected = false
            empty!(state.source_gpu_trial_samples)
        end
    end
    return state
end

function _record_growth_source_gpu!(
        state::GrowthCollisionState, elapsed_nanoseconds::Integer)
    elapsed_nanoseconds >= 0 || error(
        "growth source GPU timing must be nonnegative")
    elapsed_nanoseconds <= typemax(Int64) || error(
        "growth source GPU timing exceeds Int64")
    elapsed = Int64(elapsed_nanoseconds)
    state.source_gpu_calls += 1
    state.source_gpu_nanoseconds += elapsed
    if state.gpu_source_mode === :adaptive &&
            state.source_gpu_trial_active
        _push_growth_source_sample!(state.source_gpu_trial_samples, elapsed)
        if length(state.source_gpu_trial_samples) >=
                GPU_SOURCE_ADAPTIVE_MIN_GPU_SAMPLES
            cpu_median = _growth_source_median_nanoseconds(
                state.source_cpu_gpu_ready_samples)
            gpu_median = _growth_source_median_nanoseconds(
                state.source_gpu_trial_samples)
            state.source_gpu_trial_active = false
            empty!(state.source_gpu_trial_samples)
            if gpu_median * GPU_SOURCE_ADAPTIVE_REQUIRED_SPEEDUP >= cpu_median
                state.gpu_source_preferred = false
                state.source_gpu_trial_rejected = true
                # Relearn the CPU workload after a rejected trial. Growing
                # trees become progressively more expensive, so a later GPU
                # trial may become worthwhile without requiring a restart.
                empty!(state.source_cpu_gpu_ready_samples)
            end
        end
    end
    return state
end

function _growth_gpu_pair_maybe_collisions!(
        state::GrowthCollisionState,
        query_starts::Vector{SVector{3, Float64}},
        query_stops::Vector{SVector{3, Float64}},
        query_radii_cm::Vector{Float64},
        pair_query_indices::Vector{Int32},
        obstacle_segment_indices::Vector{Int32};
        relative_tolerance::Float64=1.0e-9)
    state.gpu_enabled && state.gpu_state !== nothing || return nothing
    length(pair_query_indices) >= state.gpu_min_pairs || return nothing
    started_at = time_ns()
    try
        result = _gpu_growth_pair_maybe_collisions(
            state.gpu_state,
            query_starts, query_stops, query_radii_cm,
            pair_query_indices, obstacle_segment_indices;
            relative_tolerance=relative_tolerance)
        state.gpu_query_count += length(query_starts)
        state.gpu_pair_count += length(pair_query_indices)
        state.gpu_negative_pair_count += count(!, result)
        state.gpu_positive_pair_count += count(identity, result)
        state.gpu_nanoseconds += time_ns() - started_at
        return result
    catch exception
        state.gpu_nanoseconds += time_ns() - started_at
        _disable_growth_collision_gpu!(state, exception;
            operation="pair screening")
        return nothing
    end
end

function _growth_gpu_queries_maybe_collide_nonlocal!(
        state::GrowthCollisionState,
        query_starts::Vector{SVector{3, Float64}},
        query_stops::Vector{SVector{3, Float64}},
        query_radii_cm::Vector{Float64},
        excluded_segments::Vector{Int};
        relative_tolerance::Float64=1.0e-9)
    state.gpu_enabled && state.gpu_state !== nothing || return nothing
    obstacle_count = length(state.obstacle_radii_cm)
    obstacle_tests = Base.checked_mul(length(query_starts), obstacle_count)
    obstacle_tests >= state.gpu_min_pairs || return nothing
    started_at = time_ns()
    try
        device_result = _gpu_growth_queries_maybe_collide_nonlocal(
            state.gpu_state,
            query_starts, query_stops, query_radii_cm,
            excluded_segments;
            relative_tolerance=relative_tolerance)
        result = hasproperty(device_result, :maybe_collisions) ?
            device_result.maybe_collisions : device_result
        candidate_pairs = hasproperty(device_result, :candidate_pairs) ?
            Int64(device_result.candidate_pairs) : Int64(obstacle_tests)
        length(result) == length(query_starts) || error(
            "GPU all-obstacle screen returned the wrong query count")
        0 <= candidate_pairs <= obstacle_tests || error(
            "GPU all-obstacle screen returned an invalid candidate-pair count")
        state.gpu_query_count += length(query_starts)
        state.gpu_pair_count += candidate_pairs
        state.gpu_nanoseconds += time_ns() - started_at
        return (
            maybe_collisions=result,
            candidate_pairs=candidate_pairs,
            exhaustive_pairs=Int64(obstacle_tests),
            backend=hasproperty(device_result, :backend) ?
                device_result.backend : :gpu_exhaustive)
    catch exception
        state.gpu_nanoseconds += time_ns() - started_at
        _disable_growth_collision_gpu!(state, exception;
            operation="all-obstacle query screening")
        return nothing
    end
end

"""
Update the finite-radius collision cache after one successful growth
transaction. Growth is monotone: existing grown segments can only enlarge as
their downstream terminal count increases, fixed segments retain their input
diameter, and newly appended segments are reported by the transaction. That
lets the cache update in O(depth + new_segments), instead of rescanning the
entire tree after every accepted branch.

If a future growth law decreases any cached radius, fall back to a full rebuild
so the cached maxima remain exact.
"""
function _update_growth_collision_state!(state::GrowthCollisionState,
                                         tree::GrowthTree,
                                         commit_info;
                                         routing_cache=nothing,
                                         segment_index=nothing,
                                         synchronize_gpu::Bool=true)
    commit_info === nothing &&
        error("successful growth transaction did not report collision-cache changes")
    old_segment_count = commit_info.old_segment_count
    new_segment_count = commit_info.new_segment_count
    0 <= old_segment_count <= new_segment_count || error(
        "growth collision update has invalid old/new segment counts")
    length(state.obstacle_radii_cm) == old_segment_count ||
        error("growth collision cache is stale before incremental update")
    length(tree.segment_start) == new_segment_count ||
        error("growth collision update does not match the committed tree")

    resize!(state.obstacle_radii_cm, new_segment_count)
    radius_decreased = false
    changed = BitSet(commit_info.diameter_changed_segments)
    union!(changed, commit_info.appended_segments)
    union!(changed, (old_segment_count + 1):new_segment_count)
    @inbounds for segment in changed
        1 <= segment <= new_segment_count ||
            error("growth collision update contains an invalid segment $(segment)")
        radius_cm = 0.5 * tree.segment_diameter_cm[segment]
        isfinite(radius_cm) && radius_cm > 0.0 ||
            error("growth-tree obstacle radii must be finite and positive")
        if segment <= old_segment_count
            previous_radius_cm = state.obstacle_radii_cm[segment]
            radius_decreased |= radius_cm < previous_radius_cm * (1.0 - 64eps(Float64))
        end
        state.obstacle_radii_cm[segment] = radius_cm
        state.maximum_obstacle_radius_cm =
            max(state.maximum_obstacle_radius_cm, radius_cm)
        if tree.is_xcat[segment]
            state.maximum_xcat_radius_cm =
                max(state.maximum_xcat_radius_cm, radius_cm)
        end
    end
    if radius_decreased
        _refresh_growth_collision_state!(state, tree)
        if routing_cache !== nothing
            empty!(routing_cache.blocked_edges)
            empty!(routing_cache.failed_routes)
        end
    end
    gpu_changed = copy(changed)
    if hasproperty(commit_info, :endpoint_changed_segments)
        union!(gpu_changed, commit_info.endpoint_changed_segments)
    end
    if synchronize_gpu
        _synchronize_growth_collision_gpu!(
            state, tree, segment_index, gpu_changed;
            full_refresh=radius_decreased)
    end
    return (
        state=state,
        radius_decreased=radius_decreased,
        gpu_changed_segments=gpu_changed,
        gpu_full_refresh=radius_decreased,
    )
end

"""
Capture and restore the append-only portion of a CPU collision-state
transaction. Prospective-root audits never change accepted segment diameters;
they add only an isolated candidate suffix. Restoring the two cached maxima and
shortening the radius vector is therefore exact and avoids a full-tree radius
scan for every rejected branchpoint.
"""
function _growth_collision_append_snapshot(state::GrowthCollisionState)
    state.gpu_enabled && error(
        "speculative collision rollback requires a CPU-only private state")
    return (
        segment_count=length(state.obstacle_radii_cm),
        maximum_obstacle_radius_cm=state.maximum_obstacle_radius_cm,
        maximum_xcat_radius_cm=state.maximum_xcat_radius_cm,
    )
end

function _rollback_growth_collision_append!(
        state::GrowthCollisionState, snapshot)
    state.gpu_enabled && error(
        "speculative collision rollback requires a CPU-only private state")
    length(state.obstacle_radii_cm) >= snapshot.segment_count || error(
        "collision-state rollback cannot restore a longer prefix")
    resize!(state.obstacle_radii_cm, snapshot.segment_count)
    state.maximum_obstacle_radius_cm =
        snapshot.maximum_obstacle_radius_cm
    state.maximum_xcat_radius_cm = snapshot.maximum_xcat_radius_cm
    return state
end

"""
Advance a persistent CUDA collision mirror to one exact committed CPU epoch.

Planned speculative construction may update the authoritative CPU tree several
times before the next GPU query.  Combining those monotone changes into one
scatter per device changes only synchronization granularity; all serial commit
predicates continue to use the fully current CPU tree and segment index.
"""
function _synchronize_growth_collision_gpu!(
        state::GrowthCollisionState,
        tree::GrowthTree,
        segment_index,
        changed_segments;
        full_refresh::Bool=false)
    state.gpu_enabled && state.gpu_state !== nothing || return state
    if segment_index === nothing ||
            length(segment_index.ax) != length(tree.segment_start)
        _disable_growth_collision_gpu!(state,
            ErrorException(
                "GPU collision synchronization requires the current segment index");
            operation="batched epoch synchronization")
        return state
    end
    try
        _gpu_update_growth_collision_state!(
            state.gpu_state,
            segment_index.ax, segment_index.ay, segment_index.az,
            segment_index.bx, segment_index.by, segment_index.bz,
            state.obstacle_radii_cm,
            sort!(unique!(Int[segment for segment in changed_segments]));
            full_refresh=full_refresh)
    catch exception
        _disable_growth_collision_gpu!(state, exception;
            operation="batched epoch synchronization")
    end
    return state
end

mutable struct GrowthRoutingCache
    blocked_edges::Set{UInt64}
    astar_calls::Int64
    astar_nanoseconds::Int64
    gpu_route_field_calls::Int64
    gpu_route_field_nanoseconds::Int64
    gpu_route_field_certified_calls::Int64
    astar_budget_exhaustions::Int64
    bidirectional_fallbacks::Int64
    path_edges_checked::Int64
    newly_blocked_edges::Int64
    reroutes::Int64
    gpu_screen_calls::Int64
    gpu_screen_pairs::Int64
    gpu_screen_nanoseconds::Int64
    gpu_candidate_nanoseconds::Int64
    gpu_confirmed_edges::Int64
    gpu_certified_edges::Int64
    target_incident_prefetches::Int64
    target_edges_prefetched::Int64
    target_cutoffs::Int64
    cpu_clearance_checks::Int64
    cpu_clearance_nanoseconds::Int64
    self_clearance_searches::Int64
    self_clearance_expanded_states::Int64
    self_clearance_generated_states::Int64
    self_clearance_conflicts::Int64
    self_clearance_state_limit_exhaustions::Int64
    successful_routes::Dict{String, Vector{Int}}
    failed_routes::Set{String}
    successful_route_hits::Int64
    failed_route_hits::Int64
end

GrowthRoutingCache() = GrowthRoutingCache(
    Set{UInt64}(),
    0, 0,
    0, 0, 0,
    0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0,
    0, 0, 0,
    0, 0,
    0, 0, 0, 0, 0,
    Dict{String, Vector{Int}}(), Set{String}(), 0, 0)

"""
Accumulate instrumentation from a short-lived routing context without retaining
its route geometry or obstacle-dependent caches.  This is used by the planned
constructor, whose independent speculative tasks deliberately cannot share
blocked-edge or success/failure caches across different tree snapshots.
"""
function _merge_growth_routing_counters!(
        destination::GrowthRoutingCache,
        source::GrowthRoutingCache)
    for field in (
            :astar_calls, :astar_nanoseconds,
            :gpu_route_field_calls, :gpu_route_field_nanoseconds,
            :gpu_route_field_certified_calls,
            :astar_budget_exhaustions,
            :bidirectional_fallbacks, :path_edges_checked,
            :newly_blocked_edges, :reroutes, :gpu_screen_calls,
            :gpu_screen_pairs, :gpu_screen_nanoseconds,
            :gpu_candidate_nanoseconds, :gpu_confirmed_edges,
            :gpu_certified_edges, :target_incident_prefetches,
            :target_edges_prefetched, :target_cutoffs,
            :cpu_clearance_checks, :cpu_clearance_nanoseconds,
            :self_clearance_searches,
            :self_clearance_expanded_states,
            :self_clearance_generated_states,
            :self_clearance_conflicts,
            :self_clearance_state_limit_exhaustions,
            :successful_route_hits, :failed_route_hits)
        setproperty!(destination, field,
            getproperty(destination, field) + getproperty(source, field))
    end
    return destination
end

function _growth_route_cache_key(
        kind::Symbol, sources::Vector{Int}, goals::Vector{Int},
        connector_costs_cm::Vector{Float64},
        target_cm::SVector{3, Float64}, candidate_radius_cm::Float64,
        turn_penalty::Float64=0.0,
        exact_search_constraints=nothing)
    io = IOBuffer()
    serialize(io, kind)
    serialize(io, sources)
    serialize(io, goals)
    serialize(io, connector_costs_cm)
    serialize(io, target_cm)
    serialize(io, candidate_radius_cm)
    serialize(io, turn_penalty)
    serialize(io, exact_search_constraints)
    return bytes2hex(SHA.sha256(take!(io)))
end

function _growth_source_counter_totals(states)
    return (
        cpu_calls=sum(state.source_cpu_calls for state in values(states); init=Int64(0)),
        cpu_nanoseconds=sum(state.source_cpu_nanoseconds for state in values(states); init=Int64(0)),
        gpu_calls=sum(state.source_gpu_calls for state in values(states); init=Int64(0)),
        gpu_nanoseconds=sum(state.source_gpu_nanoseconds for state in values(states); init=Int64(0)),
        gpu_certified_queries=sum(
            state.source_gpu_certified_queries for state in values(states);
            init=Int64(0)),
        gpu_cpu_fallback_queries=sum(
            state.source_gpu_cpu_fallback_queries for state in values(states);
            init=Int64(0)),
        gpu_preferred_trees=count(
            state -> state.gpu_source_preferred, values(states)),
        gpu_trial_rejected_trees=count(
            state -> state.source_gpu_trial_rejected, values(states)),
    )
end

function _growth_source_counter_delta(current, previous)
    return (
        cpu_calls=current.cpu_calls - previous.cpu_calls,
        cpu_seconds=(current.cpu_nanoseconds - previous.cpu_nanoseconds) / 1.0e9,
        gpu_calls=current.gpu_calls - previous.gpu_calls,
        gpu_seconds=(current.gpu_nanoseconds - previous.gpu_nanoseconds) / 1.0e9,
        gpu_certified_queries=
            current.gpu_certified_queries - previous.gpu_certified_queries,
        gpu_cpu_fallback_queries=
            current.gpu_cpu_fallback_queries - previous.gpu_cpu_fallback_queries,
        gpu_preferred_trees=current.gpu_preferred_trees,
        gpu_trial_rejected_trees=current.gpu_trial_rejected_trees,
    )
end

function _growth_routing_counter_totals(caches)
    return (
        astar_calls=sum(cache.astar_calls for cache in values(caches); init=Int64(0)),
        astar_nanoseconds=sum(cache.astar_nanoseconds for cache in values(caches); init=Int64(0)),
        gpu_route_field_calls=sum(
            cache.gpu_route_field_calls for cache in values(caches);
            init=Int64(0)),
        gpu_route_field_nanoseconds=sum(
            cache.gpu_route_field_nanoseconds for cache in values(caches);
            init=Int64(0)),
        gpu_route_field_certified_calls=sum(
            cache.gpu_route_field_certified_calls for cache in values(caches);
            init=Int64(0)),
        astar_budget_exhaustions=sum(
            cache.astar_budget_exhaustions for cache in values(caches);
            init=Int64(0)),
        bidirectional_fallbacks=sum(
            cache.bidirectional_fallbacks for cache in values(caches);
            init=Int64(0)),
        path_edges_checked=sum(cache.path_edges_checked for cache in values(caches); init=Int64(0)),
        newly_blocked_edges=sum(cache.newly_blocked_edges for cache in values(caches); init=Int64(0)),
        reroutes=sum(cache.reroutes for cache in values(caches); init=Int64(0)),
        cached_blocked_edges=sum(length(cache.blocked_edges) for cache in values(caches); init=0),
        gpu_screen_calls=sum(cache.gpu_screen_calls for cache in values(caches); init=Int64(0)),
        gpu_screen_pairs=sum(cache.gpu_screen_pairs for cache in values(caches); init=Int64(0)),
        gpu_screen_nanoseconds=sum(cache.gpu_screen_nanoseconds for cache in values(caches); init=Int64(0)),
        gpu_candidate_nanoseconds=sum(cache.gpu_candidate_nanoseconds for cache in values(caches); init=Int64(0)),
        gpu_confirmed_edges=sum(cache.gpu_confirmed_edges for cache in values(caches); init=Int64(0)),
        gpu_certified_edges=sum(cache.gpu_certified_edges for cache in values(caches); init=Int64(0)),
        target_incident_prefetches=sum(cache.target_incident_prefetches for cache in values(caches); init=Int64(0)),
        target_edges_prefetched=sum(cache.target_edges_prefetched for cache in values(caches); init=Int64(0)),
        target_cutoffs=sum(cache.target_cutoffs for cache in values(caches); init=Int64(0)),
        cpu_clearance_checks=sum(cache.cpu_clearance_checks for cache in values(caches); init=Int64(0)),
        cpu_clearance_nanoseconds=sum(cache.cpu_clearance_nanoseconds for cache in values(caches); init=Int64(0)),
        self_clearance_searches=sum(cache.self_clearance_searches for cache in values(caches); init=Int64(0)),
        self_clearance_expanded_states=sum(cache.self_clearance_expanded_states for cache in values(caches); init=Int64(0)),
        self_clearance_generated_states=sum(cache.self_clearance_generated_states for cache in values(caches); init=Int64(0)),
        self_clearance_conflicts=sum(cache.self_clearance_conflicts for cache in values(caches); init=Int64(0)),
        self_clearance_state_limit_exhaustions=sum(cache.self_clearance_state_limit_exhaustions for cache in values(caches); init=Int64(0)),
        successful_route_hits=sum(cache.successful_route_hits for cache in values(caches); init=Int64(0)),
        failed_route_hits=sum(cache.failed_route_hits for cache in values(caches); init=Int64(0)),
    )
end

function _growth_routing_counter_delta(current, previous)
    return (
        astar_calls=current.astar_calls - previous.astar_calls,
        astar_seconds=(current.astar_nanoseconds - previous.astar_nanoseconds) / 1.0e9,
        gpu_route_field_calls=
            current.gpu_route_field_calls - previous.gpu_route_field_calls,
        gpu_route_field_seconds=(
            current.gpu_route_field_nanoseconds -
            previous.gpu_route_field_nanoseconds) / 1.0e9,
        gpu_route_field_certified_calls=
            current.gpu_route_field_certified_calls -
            previous.gpu_route_field_certified_calls,
        astar_budget_exhaustions=
            current.astar_budget_exhaustions - previous.astar_budget_exhaustions,
        bidirectional_fallbacks=
            current.bidirectional_fallbacks - previous.bidirectional_fallbacks,
        path_edges_checked=current.path_edges_checked - previous.path_edges_checked,
        newly_blocked_edges=current.newly_blocked_edges - previous.newly_blocked_edges,
        reroutes=current.reroutes - previous.reroutes,
        cached_blocked_edges=current.cached_blocked_edges,
        gpu_screen_calls=current.gpu_screen_calls - previous.gpu_screen_calls,
        gpu_screen_pairs=current.gpu_screen_pairs - previous.gpu_screen_pairs,
        gpu_screen_seconds=(current.gpu_screen_nanoseconds - previous.gpu_screen_nanoseconds) / 1.0e9,
        gpu_candidate_seconds=(current.gpu_candidate_nanoseconds - previous.gpu_candidate_nanoseconds) / 1.0e9,
        gpu_confirmed_edges=current.gpu_confirmed_edges - previous.gpu_confirmed_edges,
        gpu_certified_edges=current.gpu_certified_edges - previous.gpu_certified_edges,
        target_incident_prefetches=current.target_incident_prefetches - previous.target_incident_prefetches,
        target_edges_prefetched=current.target_edges_prefetched - previous.target_edges_prefetched,
        target_cutoffs=current.target_cutoffs - previous.target_cutoffs,
        cpu_clearance_checks=current.cpu_clearance_checks - previous.cpu_clearance_checks,
        cpu_clearance_seconds=(current.cpu_clearance_nanoseconds - previous.cpu_clearance_nanoseconds) / 1.0e9,
        self_clearance_searches=current.self_clearance_searches - previous.self_clearance_searches,
        self_clearance_expanded_states=current.self_clearance_expanded_states - previous.self_clearance_expanded_states,
        self_clearance_generated_states=current.self_clearance_generated_states - previous.self_clearance_generated_states,
        self_clearance_conflicts=current.self_clearance_conflicts - previous.self_clearance_conflicts,
        self_clearance_state_limit_exhaustions=current.self_clearance_state_limit_exhaustions - previous.self_clearance_state_limit_exhaustions,
        successful_route_hits=current.successful_route_hits - previous.successful_route_hits,
        failed_route_hits=current.failed_route_hits - previous.failed_route_hits,
    )
end

function _clear_growth_blocked_edge_caches!(routing_caches)
    cleared = 0
    for cache in values(routing_caches)
        cleared += length(cache.blocked_edges)
        empty!(cache.blocked_edges)
        empty!(cache.failed_routes)
    end
    return cleared
end

function _growth_gpu_route_edge_screen!(
        cache::GrowthRoutingCache,
        collision_state::GrowthCollisionState,
        segment_index::SegmentSpatialIndex,
        edge_starts::Vector{SVector{3, Float64}},
        edge_stops::Vector{SVector{3, Float64}},
        candidate_radii_cm::Vector{Float64},
        maximum_obstacle_radius_cm::Float64)
    collision_state.gpu_enabled || return nothing
    isempty(edge_starts) && return falses(0)
    length(edge_starts) == length(edge_stops) ==
        length(candidate_radii_cm) ||
        error("growth route-edge query arrays must have equal length")
    all(radius -> isfinite(radius) && radius > 0.0,
        candidate_radii_cm) || error(
        "growth route-edge query radii must be finite and positive")

    screen_started_at = time_ns()
    screen = _growth_gpu_queries_maybe_collide_nonlocal!(
        collision_state,
        edge_starts, edge_stops,
        candidate_radii_cm,
        Int[])
    cache.gpu_screen_nanoseconds += time_ns() - screen_started_at
    screen === nothing && return nothing
    cache.gpu_screen_calls += 1
    cache.gpu_screen_pairs += screen.candidate_pairs
    return screen.maybe_collisions
end

function _growth_gpu_route_edge_screen!(
        cache::GrowthRoutingCache,
        collision_state::GrowthCollisionState,
        segment_index::SegmentSpatialIndex,
        edge_starts::Vector{SVector{3, Float64}},
        edge_stops::Vector{SVector{3, Float64}},
        candidate_radius_cm::Float64,
        maximum_obstacle_radius_cm::Float64)
    return _growth_gpu_route_edge_screen!(
        cache, collision_state, segment_index,
        edge_starts, edge_stops,
        fill(candidate_radius_cm, length(edge_starts)),
        maximum_obstacle_radius_cm)
end

"""
Conservatively screen A* edges against immutable external artery/vein trees.

Each obstacle owns a replicated GPU mirror whose indices match its CPU spatial
index. A negative for every enumerated pair certifies external clearance; a
positive or backend failure always falls back to the exact CPU capsule test.
"""
function _growth_gpu_external_route_edge_screen!(
        cache::GrowthRoutingCache,
        edge_starts::Vector{SVector{3, Float64}},
        edge_stops::Vector{SVector{3, Float64}},
        candidate_radii_cm::Vector{Float64},
        external_collision_obstacles)
    isempty(external_collision_obstacles) && return falses(length(edge_starts))
    length(edge_starts) == length(edge_stops) ==
        length(candidate_radii_cm) || error(
        "external route-edge query arrays must have equal length")
    all(radius -> isfinite(radius) && radius > 0.0,
        candidate_radii_cm) || error(
        "external route-edge query radii must be finite and positive")
    all(obstacle -> hasproperty(obstacle, :gpu_state) &&
            obstacle.gpu_state !== nothing,
        external_collision_obstacles) || return nothing
    edge_maybe = falses(length(edge_starts))
    for obstacle in external_collision_obstacles
        screen_started_at = time_ns()
        device_result = try
            _gpu_growth_queries_maybe_collide_nonlocal(
                obstacle.gpu_state,
                edge_starts, edge_stops,
                candidate_radii_cm,
                Int[])
        catch exception
            @warn "external artery/vein GPU screen failed; using exact CPU predicates" obstacle=obstacle.name exception=exception
            return nothing
        finally
            cache.gpu_screen_nanoseconds += time_ns() - screen_started_at
        end
        # External mirrors use the same spatial all-obstacle kernel.  Keep a
        # compatibility fallback for older extensions so checkpointed CPU
        # tests do not silently acquire GPU authority.
        if hasproperty(device_result, :maybe_collisions)
            pair_maybe = device_result.maybe_collisions
            candidate_pairs = Int64(device_result.candidate_pairs)
        else
            pair_maybe = device_result
            candidate_pairs = Base.checked_mul(
                length(edge_starts), length(obstacle.radii_cm))
        end
        cache.gpu_screen_calls += 1
        cache.gpu_screen_pairs += candidate_pairs
        @inbounds for edge in eachindex(pair_maybe)
            pair_maybe[edge] || continue
            edge_maybe[edge] = true
        end
    end
    return edge_maybe
end

function _growth_gpu_external_route_edge_screen!(
        cache::GrowthRoutingCache,
        edge_starts::Vector{SVector{3, Float64}},
        edge_stops::Vector{SVector{3, Float64}},
        candidate_radius_cm::Float64,
        external_collision_obstacles)
    return _growth_gpu_external_route_edge_screen!(
        cache, edge_starts, edge_stops,
        fill(candidate_radius_cm, length(edge_starts)),
        external_collision_obstacles)
end

function _combine_growth_gpu_route_screens(local_maybe, external_maybe)
    (local_maybe === nothing || external_maybe === nothing) && return nothing
    length(local_maybe) == length(external_maybe) || error(
        "local and external GPU route screens have unequal lengths")
    return local_maybe .| external_maybe
end

function _growth_route_edge_is_clear_cpu!(
        cache::GrowthRoutingCache,
        tree::GrowthTree,
        segment_index::SegmentSpatialIndex,
        edge_start::SVector{3, Float64},
        edge_stop::SVector{3, Float64},
        candidate_radius_cm::Float64,
        obstacle_radii_cm::Vector{Float64},
        maximum_obstacle_radius_cm::Float64,
        external_collision_obstacles)
    started_at = time_ns()
    cache.cpu_clearance_checks += 1
    clear = _growth_graph_edge_has_compact_clearance(
        tree, edge_start, edge_stop, candidate_radius_cm,
        obstacle_radii_cm, maximum_obstacle_radius_cm;
        segment_index=segment_index) &&
        isempty(_growth_path_external_tree_collisions(
            edge_start, SVector{3, Float64}[edge_stop],
            candidate_radius_cm, external_collision_obstacles))
    cache.cpu_clearance_nanoseconds += time_ns() - started_at
    return clear
end

function _growth_route_edge_external_is_clear_cpu!(
        cache::GrowthRoutingCache,
        edge_start::SVector{3, Float64},
        edge_stop::SVector{3, Float64},
        candidate_radius_cm::Float64,
        external_collision_obstacles)
    isempty(external_collision_obstacles) && return true
    started_at = time_ns()
    cache.cpu_clearance_checks += 1
    clear = isempty(_growth_path_external_tree_collisions(
        edge_start, SVector{3, Float64}[edge_stop],
        candidate_radius_cm, external_collision_obstacles))
    cache.cpu_clearance_nanoseconds += time_ns() - started_at
    return clear
end

function _growth_target_is_cut_off(
        graph::DomainGraph, target_index::Int, blocked_edges::Set{UInt64})
    isempty(graph.neighbors[target_index]) && return true
    return all(neighbor ->
        _route_undirected_edge_key(target_index, neighbor) in blocked_edges,
        graph.neighbors[target_index])
end

function _growth_block_colliding_target_edges!(
        cache::GrowthRoutingCache,
        graph::DomainGraph,
        target_index::Int,
        tree::GrowthTree,
        segment_index::SegmentSpatialIndex,
        candidate_radius_cm::Float64,
        obstacle_radii_cm::Vector{Float64},
        maximum_obstacle_radius_cm::Float64,
        external_collision_obstacles)
    newly_blocked = 0
    prefetched = 0
    cache.target_incident_prefetches += 1
    for neighbor in graph.neighbors[target_index]
        edge = _route_undirected_edge_key(target_index, neighbor)
        edge in cache.blocked_edges && continue
        cache.path_edges_checked += 1
        prefetched += 1
        _growth_route_edge_is_clear_cpu!(
            cache, tree, segment_index,
            graph.points[target_index], graph.points[neighbor],
            candidate_radius_cm, obstacle_radii_cm,
            maximum_obstacle_radius_cm,
            external_collision_obstacles) && continue
        push!(cache.blocked_edges, edge)
        cache.newly_blocked_edges += 1
        newly_blocked += 1
    end
    cache.target_edges_prefetched += prefetched
    return newly_blocked
end

function _growth_shortest_path_astar_compact!(
        workspace::RouteWorkspace,
        graph::DomainGraph,
        sgrid::GraphSpatialGrid,
        domain::VoxelShellDomain,
        tree::GrowthTree,
        segment_index::SegmentSpatialIndex,
        anchor::GrowthAnchor,
        target_index::Int;
        candidate_radius_cm::Float64=0.5 * tree.terminal_diameter_cm,
        turn_penalty::Float64=0.0,
        max_anchor_gap_cm::Float64=Inf,
        collision_state::Union{Nothing,GrowthCollisionState}=nothing,
        routing_cache::Union{Nothing,GrowthRoutingCache}=nothing,
        source_cache::Union{Nothing,Base.RefValue{Any}}=nothing,
        external_collision_obstacles=(),
        additional_edge_clearance=(edge_start, edge_stop) -> true,
        allow_route_failure_cache::Bool=false,
        diagnostic_ref=nothing)
    report(detail) = begin
        diagnostic_ref === nothing || (diagnostic_ref[] = detail)
        nothing
    end
    state = collision_state === nothing ? GrowthCollisionState(tree) : collision_state
    length(state.obstacle_radii_cm) == length(tree.segment_start) ||
        error("growth collision state is stale")
    obstacle_radii_cm = state.obstacle_radii_cm
    isfinite(candidate_radius_cm) && candidate_radius_cm > 0.0 || error(
        "growth route candidate radius must be finite and positive")
    maximum_obstacle_radius_cm = state.maximum_obstacle_radius_cm
    source_contract = (
        anchor=anchor,
        candidate_radius_cm=candidate_radius_cm,
        max_anchor_gap_cm=max_anchor_gap_cm,
        tree_segment_count=length(tree.segment_start),
        graph_node_count=length(graph.points),
    )
    cached_sources = source_cache === nothing ? nothing : source_cache[]
    if cached_sources !== nothing &&
            cached_sources.contract != source_contract
        error("growth graph-source cache was reused under a different route contract")
    end
    if cached_sources === nothing
        source_diagnostic = Ref{Any}(nothing)
        sources = _growth_free_graph_sources(
            graph, domain, tree, segment_index, anchor, candidate_radius_cm,
            obstacle_radii_cm, maximum_obstacle_radius_cm,
            state.maximum_xcat_radius_cm;
            max_anchor_gap_cm=max_anchor_gap_cm,
            sgrid=sgrid,
            collision_state=state,
            routing_cache=routing_cache,
            external_collision_obstacles=external_collision_obstacles,
            additional_edge_clearance=additional_edge_clearance,
            diagnostic_ref=source_diagnostic)
        source_connector_costs_cm =
            [norm(graph.points[source] - anchor.point) for source in sources]
        source_cache === nothing || (source_cache[] = (
            contract=source_contract,
            sources=sources,
            connector_costs_cm=source_connector_costs_cm,
            diagnostic=source_diagnostic[],
        ))
    else
        sources = cached_sources.sources
        source_connector_costs_cm = cached_sources.connector_costs_cm
        source_diagnostic = Ref{Any}(get(
            cached_sources, :diagnostic, nothing))
    end
    if isempty(sources)
        report((
            reason=:no_free_graph_sources,
            anchor=anchor,
            candidate_radius_cm=candidate_radius_cm,
            tree_segment_count=length(tree.segment_start),
            source_search=source_diagnostic[],
        ))
        return Int[]
    end
    blocked_before = routing_cache === nothing ? 0 :
        length(routing_cache.blocked_edges)
    path = _growth_shortest_path_astar_lazy_compact!(
        workspace, graph, sources, target_index, tree, segment_index,
        candidate_radius_cm, obstacle_radii_cm, maximum_obstacle_radius_cm;
        turn_penalty=turn_penalty,
        source_connector_costs_cm=source_connector_costs_cm,
        source_connector_point=anchor.point,
        collision_state=state,
        routing_cache=routing_cache,
        external_collision_obstacles=external_collision_obstacles,
        additional_edge_clearance=additional_edge_clearance,
        allow_route_failure_cache=allow_route_failure_cache)
    blocked_after = routing_cache === nothing ? 0 :
        length(routing_cache.blocked_edges)
    report((
        reason=isempty(path) ? :no_graph_path_after_exact_clearance : :ready,
        source_count=length(sources),
        target_index=target_index,
        blocked_edges_before=blocked_before,
        blocked_edges_after=blocked_after,
        newly_blocked_edges=blocked_after - blocked_before,
        path_node_count=length(path),
    ))
    return path
end

@inline _growth_undirected_graph_edge(u::Int, v::Int) =
    u < v ? (u, v) : (v, u)

"""
Run A* with lazy compact-capsule validation.

A candidate shortest path is cheap to propose. When the common off-graph
connector point is supplied, the undirected search first runs from the tissue
target toward the candidate source nodes. This returns the same global minimum
of graph length plus connector length as the forward search. Either direction
can nevertheless contain most of the graph, so each directional A* has a
deterministic expansion budget. Exhausting both budgets invokes exact
bidirectional connectivity followed, when connected, by exact bidirectional
Dijkstra; budget exhaustion is never treated as evidence of infeasibility.
The CPU reference evaluates the exact finite-radius capsule
predicate. When conservative Float64 CUDA screening is active, device
negatives jointly certify synchronized same-tree and external-tree route
candidates, while device positives are confirmed by the CPU before removal. Every
returned path receives the complete exact CPU predicate again at serial commit
before mutation. Each failed routing iteration removes at least one CPU-proved
graph edge, so the procedure terminates on a finite graph and preserves the
exact admissible commit set.
"""
function _growth_shortest_path_astar_lazy_compact_unlocked!(
        workspace::RouteWorkspace,
        graph::DomainGraph,
        sources::Vector{Int},
        target_index::Int,
        tree::GrowthTree,
        segment_index::SegmentSpatialIndex,
        candidate_radius_cm::Float64,
        obstacle_radii_cm::Vector{Float64},
        maximum_obstacle_radius_cm::Float64;
        turn_penalty::Float64=0.0,
        source_connector_costs_cm::Union{Nothing,Vector{Float64}}=nothing,
        source_connector_point::Union{Nothing,SVector{3, Float64}}=nothing,
        astar_direction_budget::Int=65_536,
        collision_state::Union{Nothing,GrowthCollisionState}=nothing,
        routing_cache::Union{Nothing,GrowthRoutingCache}=nothing,
        external_collision_obstacles=(),
        additional_edge_clearance=(edge_start, edge_stop) -> true,
        allow_route_failure_cache::Bool=false)
    cache = routing_cache === nothing ? GrowthRoutingCache() : routing_cache
    blocked_edges = cache.blocked_edges
    connector_costs_cm = source_connector_costs_cm === nothing ?
        zeros(Float64, length(sources)) : source_connector_costs_cm
    length(connector_costs_cm) == length(sources) ||
        error("growth source connector count does not match source count")
    astar_direction_budget >= 1 || error(
        "A* direction budget must be positive")
    if source_connector_point !== nothing
        all(isfinite, source_connector_point) || error(
            "growth source connector point must be finite")
        tolerance_cm = 64.0 * eps(Float64) * max(
            1.0, maximum(abs, source_connector_point),
            maximum((maximum(abs, graph.points[source]) for source in sources);
                    init=0.0))
        all(connector_costs_cm[position] + tolerance_cm >=
                norm(graph.points[source] - source_connector_point)
            for (position, source) in enumerate(sources)) || error(
                "growth source connector costs cannot understate Euclidean " *
            "distance to the common connector point")
    end
    route_key = _growth_route_cache_key(
        :single_target, sources, Int[target_index], connector_costs_cm,
        graph.points[target_index], candidate_radius_cm, turn_penalty)
    if allow_route_failure_cache && route_key in cache.failed_routes
        cache.failed_route_hits += 1
        return Int[]
    end
    cached_candidate = get(cache.successful_routes, route_key, nothing)
    while true
        if !(target_index in sources) &&
                _growth_target_is_cut_off(graph, target_index, blocked_edges)
            cache.target_cutoffs += 1
            allow_route_failure_cache && push!(cache.failed_routes, route_key)
            return Int[]
        end
        astar_started_at = time_ns()
        cache_usable = cached_candidate !== nothing && all(
            _route_undirected_edge_key(
                cached_candidate[position], cached_candidate[position + 1]) ∉
                blocked_edges
            for position in 1:(length(cached_candidate) - 1))
        search_calls = cache_usable ? 0 : 1
        path = if cache_usable
            cache.successful_route_hits += 1
            path_from_cache = copy(cached_candidate)
            cached_candidate = nothing
            path_from_cache
        elseif source_connector_point === nothing
            _shortest_path_astar_candidates!(
                workspace, graph, sources, connector_costs_cm,
                [target_index], [0.0], graph.points[target_index];
                turn_penalty=turn_penalty,
                forbidden_edges=blocked_edges)
        else
            target_status = Ref(:searching)
            target_path = _shortest_path_astar_candidates!(
                workspace, graph, [target_index], [0.0],
                sources, connector_costs_cm, source_connector_point;
                turn_penalty=turn_penalty,
                forbidden_edges=blocked_edges,
                maximum_closed_nodes=astar_direction_budget,
                search_status_out=target_status)
            if target_status[] !== :budget_exhausted
                reverse!(target_path)
            else
                cache.astar_budget_exhaustions += 1
                source_status = Ref(:searching)
                search_calls += 1
                source_path = _shortest_path_astar_candidates!(
                    workspace, graph, sources, connector_costs_cm,
                    [target_index], [0.0], graph.points[target_index];
                    turn_penalty=turn_penalty,
                    forbidden_edges=blocked_edges,
                    maximum_closed_nodes=astar_direction_budget,
                    search_status_out=source_status)
                if source_status[] !== :budget_exhausted
                    source_path
                else
                    cache.astar_budget_exhaustions += 1
                    cache.bidirectional_fallbacks += 1
                    search_calls += 1
                    _shortest_path_bidirectional_candidates!(
                        workspace, graph, sources, connector_costs_cm,
                        target_index; forbidden_edges=blocked_edges)
                end
            end
        end
        cache.astar_nanoseconds += time_ns() - astar_started_at
        cache.astar_calls += search_calls
        if isempty(path)
            allow_route_failure_cache && push!(cache.failed_routes, route_key)
            return Int[]
        end
        if collision_state === nothing || !collision_state.gpu_enabled
            new_blocked_edges = 0
            target_incident_collision = false
            for edge_position in 1:(length(path) - 1)
                u = path[edge_position]
                v = path[edge_position + 1]
                cache.path_edges_checked += 1
                (_growth_route_edge_is_clear_cpu!(
                    cache, tree, segment_index,
                    graph.points[u], graph.points[v],
                    candidate_radius_cm, obstacle_radii_cm,
                    maximum_obstacle_radius_cm,
                    external_collision_obstacles) &&
                 additional_edge_clearance(
                    graph.points[u], graph.points[v])) && continue
                edge = _route_undirected_edge_key(u, v)
                edge in blocked_edges && continue
                push!(blocked_edges, edge)
                cache.newly_blocked_edges += 1
                new_blocked_edges += 1
                (u == target_index || v == target_index) &&
                    (target_incident_collision = true)
            end
            target_incident_collision &&
                (new_blocked_edges += _growth_block_colliding_target_edges!(
                    cache, graph, target_index, tree, segment_index,
                    candidate_radius_cm, obstacle_radii_cm,
                    maximum_obstacle_radius_cm,
                    external_collision_obstacles))
            if new_blocked_edges == 0
                cache.successful_routes[route_key] = copy(path)
                return path
            end
            delete!(cache.successful_routes, route_key)
            cache.reroutes += 1
            continue
        end
        edge_starts = SVector{3, Float64}[
            graph.points[path[position]] for position in 1:(length(path) - 1)]
        edge_stops = SVector{3, Float64}[
            graph.points[path[position + 1]] for position in 1:(length(path) - 1)]
        local_gpu_maybe = collision_state === nothing ? nothing :
            _growth_gpu_route_edge_screen!(
                cache, collision_state, segment_index,
                edge_starts, edge_stops,
                candidate_radius_cm, maximum_obstacle_radius_cm)
        external_gpu_maybe = _growth_gpu_external_route_edge_screen!(
            cache, edge_starts, edge_stops, candidate_radius_cm,
            external_collision_obstacles)
        gpu_maybe = _combine_growth_gpu_route_screens(
            local_gpu_maybe, external_gpu_maybe)
        new_blocked_edges = 0
        target_incident_collision = false
        for edge_position in eachindex(edge_starts)
            u = path[edge_position]
            v = path[edge_position + 1]
            cache.path_edges_checked += 1
            clear = if gpu_maybe === nothing
                _growth_route_edge_is_clear_cpu!(
                    cache, tree, segment_index,
                    edge_starts[edge_position], edge_stops[edge_position],
                    candidate_radius_cm, obstacle_radii_cm,
                    maximum_obstacle_radius_cm,
                    external_collision_obstacles)
            elseif gpu_maybe[edge_position]
                # A CUDA positive can only remove an A* edge after the original
                # CPU predicate confirms it.
                cpu_clear = _growth_route_edge_is_clear_cpu!(
                    cache, tree, segment_index,
                    edge_starts[edge_position], edge_stops[edge_position],
                    candidate_radius_cm, obstacle_radii_cm,
                    maximum_obstacle_radius_cm,
                    external_collision_obstacles)
                !cpu_clear && (cache.gpu_confirmed_edges += 1)
                cpu_clear
            else
                # Both local and external candidate enumerations are complete
                # broad phases and CUDA thresholds are conservatively inflated.
                # Exact serial precommit validation is still repeated before
                # mutation.
                cache.gpu_certified_edges += 1
                true
            end
            clear = clear && additional_edge_clearance(
                edge_starts[edge_position], edge_stops[edge_position])
            clear && continue
            edge = _route_undirected_edge_key(u, v)
            edge in blocked_edges && continue
            push!(blocked_edges, edge)
            cache.newly_blocked_edges += 1
            new_blocked_edges += 1
            (u == target_index || v == target_index) &&
                (target_incident_collision = true)
        end
        target_incident_collision &&
            (new_blocked_edges += _growth_block_colliding_target_edges!(
                cache, graph, target_index, tree, segment_index,
                candidate_radius_cm, obstacle_radii_cm,
                maximum_obstacle_radius_cm,
                external_collision_obstacles))
        if new_blocked_edges == 0
            cache.successful_routes[route_key] = copy(path)
            return path
        end
        delete!(cache.successful_routes, route_key)
        cache.reroutes += 1
    end
end

function _growth_shortest_path_astar_lazy_compact!(
        workspace::RouteWorkspace, args...; kwargs...)
    # A complete lazy-routing transaction can invoke forward A*, reverse A*,
    # and bidirectional fallback while accumulating exact blocked edges. Keep
    # the ephemeral heap/label workspace under one owner across that entire
    # transaction. This has no cost for the intended one-workspace-per-worker
    # path and fails safe if a scheduler or future caller aliases a workspace.
    lock(workspace.operation_lock)
    try
        return _growth_shortest_path_astar_lazy_compact_unlocked!(
            workspace, args...; kwargs...)
    finally
        unlock(workspace.operation_lock)
    end
end

"""
Return whether the Euclidean anchor-to-target segment is already a complete
admissible route.

For a fixed anchor and radius, no curve can be shorter than this segment. It
therefore minimizes both new-vessel volume and Poiseuille resistance among all
routes from that anchor. The shortcut is accepted only after the same exact
domain, fixed-entry, same-tree capsule, and external-tree predicates used by
the routed construction. A* remains the obstacle-detour solver when any of
these predicates fails.
"""
function _growth_direct_path_is_admissible(
        tree::GrowthTree,
        anchor::GrowthAnchor,
        target::SVector{3, Float64},
        segment_index::SegmentSpatialIndex,
        collision_state::GrowthCollisionState,
        domain;
        candidate_radius_cm::Float64=0.5 * tree.terminal_diameter_cm,
        max_anchor_gap_cm::Float64,
        external_collision_obstacles=())
    isfinite(max_anchor_gap_cm) && max_anchor_gap_cm >= 0.0 ||
        max_anchor_gap_cm == Inf || error(
            "maximum anchor gap must be nonnegative")
    norm(target - anchor.point) > DEGENERATE_SEGMENT_LENGTH_CM || return false
    isfinite(candidate_radius_cm) && candidate_radius_cm > 0.0 || error(
        "growth direct-path candidate radius must be finite and positive")

    if _anchor_touches_xcat(tree, anchor)
        _point_in_domain(domain, target) || return false
        external_gap_cm = _growth_xcat_exit_excess_length_cm(
            tree, anchor, target, candidate_radius_cm;
            segment_index=segment_index,
            obstacle_radii_cm=collision_state.obstacle_radii_cm,
            maximum_xcat_radius_cm=collision_state.maximum_xcat_radius_cm)
        external_gap_cm <= max_anchor_gap_cm * (1.0 + 1.0e-9) || return false
    else
        _point_in_domain(domain, anchor.point) || return false
        _edge_stays_in_domain(domain, anchor.point, target) || return false
    end

    direct_path = SVector{3, Float64}[target]
    isempty(_growth_path_compact_collisions(
        tree, anchor, direct_path;
        candidate_radius_cm=candidate_radius_cm,
        segment_index=segment_index,
        obstacle_radii_cm=collision_state.obstacle_radii_cm,
        maximum_obstacle_radius_cm=
            collision_state.maximum_obstacle_radius_cm,
        maximum_xcat_radius_cm=collision_state.maximum_xcat_radius_cm,
        obstacle_radii_validated=true)) || return false
    return isempty(_growth_path_external_tree_collisions(
        anchor.point, direct_path, candidate_radius_cm,
        external_collision_obstacles))
end

function _prepare_growth_proposal_for_anchor(
        frontier_index::Int,
        target::SVector{3, Float64},
        target_idx::Int,
        tree::GrowthTree,
        segment_index::SegmentSpatialIndex,
        collision_state::GrowthCollisionState,
        routing_cache::GrowthRoutingCache,
        route_workspace,
        graph::DomainGraph,
        sgrid::GraphSpatialGrid,
        domain;
        use_indexed_anchor::Bool,
        excluded_anchor_segments,
        anchor_split_range,
        terminal_bifurcation_split_fraction::Float64,
        use_astar_routing::Bool,
        turn_penalty::Float64,
        max_anchor_gap_cm::Float64,
        max_path_nodes::Int,
        smooth_passes::Int,
        spline_density::Int,
        snap_terminal_to_target::Bool,
        max_terminal_snap_cm::Float64,
        effective_supply_radius_cm::Float64,
        max_branch_length_cm::Float64,
        max_route_tortuosity::Float64,
        hydraulic_guards_enabled::Bool,
        hydraulic_reference_resistance::Float64,
        hydraulic_existing_path_weight::Float64,
        path_length_cost_weight::Float64,
        branchpoint_depth_cost_weight::Float64,
        max_terminal_path_resistance_rel::Float64,
        max_terminal_path_length_cm::Float64,
        max_branchpoint_generation::Int,
        blood_viscosity_poise::Float64,
        hydraulic_cost_weight::Float64,
        hydraulic_reference_length_cm::Float64,
        max_new_branch_resistance_rel::Float64,
        min_hydraulic_score_cm::Float64,
        global_effective_distance_cm::Float64,
        territory_weight::Float64,
        candidate_anchor::GrowthAnchor,
        external_collision_obstacles=())
    empty_result(status) = (
        status=status,
        proposal=nothing,
        hydraulic_metrics_recorded=false,
        new_branch_resistance_rel=NaN,
        terminal_path_resistance_rel=NaN,
    )
    _growth_anchor_matches_tree(tree, candidate_anchor) || error(
        "construction anchor no longer matches the tree")
    anchor = candidate_anchor
    anchor_point = anchor.point
    direct_path = _growth_direct_path_is_admissible(
        tree, anchor, target, segment_index, collision_state, domain;
        max_anchor_gap_cm=max_anchor_gap_cm,
        external_collision_obstacles=external_collision_obstacles)
    graph_path_points = if direct_path
        SVector{3, Float64}[target]
    else
        path_ids = use_astar_routing ?
            _growth_shortest_path_astar_compact!(
                route_workspace, graph, sgrid, domain, tree,
                segment_index, anchor, target_idx;
                turn_penalty=turn_penalty,
                max_anchor_gap_cm=max_anchor_gap_cm,
                collision_state=collision_state,
                routing_cache=routing_cache,
                external_collision_obstacles=external_collision_obstacles) :
            _shortest_path(graph,
                first(_nearest_graph_index(sgrid, anchor_point)),
                target_idx; turn_penalty=turn_penalty)
        isempty(path_ids) && return empty_result(:route_empty)
        [graph.points[i] for i in path_ids]
    end
    path_points = direct_path ? graph_path_points :
        _prepare_branch_path(graph_path_points, domain;
            max_nodes=max_path_nodes,
            smooth_passes=smooth_passes,
            spline_density=spline_density)
    path_points = _trim_growth_route_prefix(anchor_point, path_points)
    if !isempty(path_points) && !isempty(
            _growth_path_compact_collisions(
                tree, anchor, path_points;
                segment_index=segment_index,
                obstacle_radii_cm=collision_state.obstacle_radii_cm,
                maximum_obstacle_radius_cm=
                    collision_state.maximum_obstacle_radius_cm,
                maximum_xcat_radius_cm=
                    collision_state.maximum_xcat_radius_cm,
                obstacle_radii_validated=true))
        path_points = graph_path_points
    end
    isempty(path_points) && return empty_result(:prepared_empty)

    if snap_terminal_to_target
        _snap_growth_path_terminal!(
            path_points, anchor_point, target, domain, max_terminal_snap_cm)
    end
    anchor, path_points, _ = _canonicalize_growth_path_prefix(
        tree, anchor, path_points)
    isempty(path_points) && return empty_result(:prepared_empty)
    anchor_point = anchor.point
    # Simplification can fall back to the raw graph polyline, and terminal
    # snapping can append another edge. Recheck the final path, not only the
    # first simplified candidate, so an unresolved acute junction never reaches
    # the mutation transaction. This is especially important for analytic
    # branchpoint refinement: a rejected refined anchor must leave the original
    # feasible proposal available to the objective comparison.
    !isempty(_growth_path_compact_collisions(
        tree, anchor, path_points;
        segment_index=segment_index,
        obstacle_radii_cm=collision_state.obstacle_radii_cm,
        maximum_obstacle_radius_cm=
            collision_state.maximum_obstacle_radius_cm,
        maximum_xcat_radius_cm=
            collision_state.maximum_xcat_radius_cm,
        obstacle_radii_validated=true)) &&
        return empty_result(:prepared_empty)
    route_length = _path_length_from_anchor(anchor_point, path_points)
    chord_length = norm(path_points[end] - anchor_point)
    route_tortuosity = chord_length > 1.0e-8 ?
        route_length / chord_length : 1.0
    if (isfinite(max_branch_length_cm) &&
            route_length > max_branch_length_cm) ||
            (isfinite(max_route_tortuosity) &&
             route_tortuosity > max_route_tortuosity)
        return empty_result(:route_geometry_rejected)
    end

    new_branch_rel = NaN
    terminal_path_rel = NaN
    if hydraulic_guards_enabled && hydraulic_reference_resistance > 0.0
        new_branch_resistance = _growth_poiseuille_resistance(
            route_length, max(tree.terminal_diameter_cm, eps(Float64));
            viscosity_poise=blood_viscosity_poise)
        new_branch_rel = new_branch_resistance / hydraulic_reference_resistance
        need_anchor_resistance = hydraulic_existing_path_weight > 0.0 ||
            isfinite(max_terminal_path_resistance_rel)
        anchor_path_length_cm = (path_length_cost_weight > 0.0 ||
            isfinite(max_terminal_path_length_cm)) ?
            _growth_path_length_to_anchor(tree, anchor) : 0.0
        terminal_path_length_cm = anchor_path_length_cm + route_length
        branchpoint_generation = (branchpoint_depth_cost_weight > 0.0 ||
            max_branchpoint_generation < typemax(Int)) ?
            _growth_branchpoint_generation_to_anchor(tree, anchor) + 1 : 1
        anchor_rel = need_anchor_resistance ?
            _growth_path_resistance_to_anchor(tree, anchor;
                viscosity_poise=blood_viscosity_poise) /
                    hydraulic_reference_resistance : 0.0
        terminal_path_rel = anchor_rel + new_branch_rel
        weighted_cost_rel = new_branch_rel +
            hydraulic_existing_path_weight * anchor_rel
        coverage_gain_cm = max(
            global_effective_distance_cm * territory_weight -
                effective_supply_radius_cm, 0.0)
        hydraulic_score_cm = coverage_gain_cm / (
            1.0 +
            hydraulic_cost_weight * log1p(max(weighted_cost_rel, 0.0)) +
            path_length_cost_weight * terminal_path_length_cm /
                max(hydraulic_reference_length_cm, eps(Float64)) +
            branchpoint_depth_cost_weight * branchpoint_generation)
        if new_branch_rel > max_new_branch_resistance_rel ||
                terminal_path_rel > max_terminal_path_resistance_rel ||
                terminal_path_length_cm > max_terminal_path_length_cm ||
                branchpoint_generation > max_branchpoint_generation ||
                hydraulic_score_cm < min_hydraulic_score_cm
            return (
                status=:hydraulic_rejected,
                proposal=nothing,
                hydraulic_metrics_recorded=true,
                new_branch_resistance_rel=new_branch_rel,
                terminal_path_resistance_rel=terminal_path_rel,
            )
        end
    end

    proposal = PreparedGrowthProposal(frontier_index, target, anchor, path_points)
    return (
        status=:ready,
        proposal=proposal,
        hydraulic_metrics_recorded=isfinite(new_branch_rel),
        new_branch_resistance_rel=new_branch_rel,
        terminal_path_resistance_rel=terminal_path_rel,
    )
end

function _prepare_growth_proposal(
        frontier_index::Int,
        target::SVector{3, Float64},
        target_idx::Int,
        tree::GrowthTree,
        segment_index::SegmentSpatialIndex,
        collision_state::GrowthCollisionState,
        routing_cache::GrowthRoutingCache,
        route_workspace,
        graph::DomainGraph,
        sgrid::GraphSpatialGrid,
        domain;
        construction_policy::ConstructionPolicy=ConstructionPolicy(),
        gamma::Float64,
        proximal_gamma::Float64,
        transition_diameter_cm::Float64,
        use_indexed_anchor::Bool,
        excluded_anchor_segments,
        anchor_split_range,
        terminal_bifurcation_split_fraction::Float64,
        maximum_comparable_segment_length_cm::Float64=Inf,
        completion_anchor_search::Bool=false,
        branch_arc_lengths_cm=nothing,
        completion_ready_candidate_count::Int=8,
        kwargs...)
    policy = _validate_construction_policy(construction_policy)
    completion_ready_candidate_count >= 1 || error(
        "completion ready-anchor candidate count must be positive")
    completion_anchor_search && branch_arc_lengths_cm === nothing && error(
        "completion anchor search requires biological branch arc lengths")
    anchors = if policy.anchor_candidate_count == 1
        GrowthAnchor[use_indexed_anchor ?
            _find_growth_anchor_indexed(
                tree, segment_index, target;
                split_range=anchor_split_range,
                terminal_bifurcation_split_fraction=
                    terminal_bifurcation_split_fraction,
                excluded_segments=excluded_anchor_segments) :
            _find_growth_anchor(
                tree, target;
                split_range=anchor_split_range,
                terminal_bifurcation_split_fraction=
                    terminal_bifurcation_split_fraction,
                excluded_segments=excluded_anchor_segments)]
    else
        _construction_anchor_candidates(
            tree, segment_index, target, policy;
            split_range=anchor_split_range,
            terminal_bifurcation_split_fraction=
                terminal_bifurcation_split_fraction,
            maximum_comparable_segment_length_cm=
                maximum_comparable_segment_length_cm,
            excluded_segments=excluded_anchor_segments)
    end

    prepare_for_anchor(anchor) = _prepare_growth_proposal_for_anchor(
        frontier_index, target, target_idx, tree, segment_index,
        collision_state, routing_cache, route_workspace, graph, sgrid,
        domain;
        use_indexed_anchor=use_indexed_anchor,
        excluded_anchor_segments=excluded_anchor_segments,
        anchor_split_range=anchor_split_range,
        terminal_bifurcation_split_fraction=
            terminal_bifurcation_split_fraction,
        candidate_anchor=anchor,
        kwargs...)
    objective_for_result(result) = _construction_objective_delta(
        policy, tree, result.proposal.anchor,
        result.proposal.path_points;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)

    results = Any[]
    ready_candidates = Any[]
    best_result = nothing
    best_key = (Inf, typemax(Int), typemax(Int))
    best_branch_arc_length_cm = NaN
    refined_attempts = 0
    evaluated_anchors = 0
    completion_anchors_evaluated = 0
    position = 0

    function route_matches_branch_scale(result, branch_arc_length_cm::Float64)
        !isfinite(branch_arc_length_cm) && return true
        route_length_cm = _path_length_from_anchor(
            result.proposal.anchor.point, result.proposal.path_points)
        scale_floor_cm = max(tree.terminal_diameter_cm,
            DEGENERATE_SEGMENT_LENGTH_CM)
        shorter = max(min(route_length_cm, branch_arc_length_cm), scale_floor_cm)
        longer = max(route_length_cm, branch_arc_length_cm)
        return longer / shorter <= policy.comparable_length_ratio
    end

    function evaluate_anchor!(anchor::GrowthAnchor;
            branch_arc_length_cm::Float64=NaN,
            completion::Bool=false)
        position += 1
        evaluated_anchors += 1
        completion && (completion_anchors_evaluated += 1)
        _growth_terminal_count_delta(tree, anchor) == 1 || return false
        result = prepare_for_anchor(anchor)
        if result.status === :ready &&
                !route_matches_branch_scale(result, branch_arc_length_cm)
            result = merge(result, (
                status=:route_geometry_rejected,
                proposal=nothing,
            ))
        end
        push!(results, result)
        result.status === :ready || return false
        construction_cost = objective_for_result(result)
        segment_key = result.proposal.anchor.segment == 0 ?
            typemax(Int) : result.proposal.anchor.segment
        key = (construction_cost, position, segment_key)
        push!(ready_candidates, (
            key=key,
            result=result,
            refined=false,
            branch_arc_length_cm=branch_arc_length_cm,
        ))
        if key < best_key
            best_key = key
            best_result = result
            best_branch_arc_length_cm = branch_arc_length_cm
        end
        return true
    end

    for anchor in anchors
        evaluate_anchor!(anchor)
    end

    if completion_anchor_search
        primary_branches = BitSet()
        for anchor in anchors
            anchor.segment == 0 && continue
            branch = _predicted_branch_first_segment(tree, anchor.segment)
            branch == 0 || push!(primary_branches, branch)
        end
        completion_candidates = _construction_completion_anchor_candidates(
            tree, segment_index, target, policy,
            branch_arc_lengths_cm;
            split_range=anchor_split_range,
            terminal_bifurcation_split_fraction=
                terminal_bifurcation_split_fraction,
            excluded_segments=excluded_anchor_segments)
        ready_completion_anchors = 0
        for candidate in completion_candidates
            candidate.branch_first_segment in primary_branches && continue
            push!(primary_branches, candidate.branch_first_segment)
            accepted = evaluate_anchor!(candidate.anchor;
                branch_arc_length_cm=candidate.branch_arc_length_cm,
                completion=true)
            accepted && (ready_completion_anchors += 1)
            ready_completion_anchors >= completion_ready_candidate_count &&
                break
        end
    end
    if best_result !== nothing && policy.optimize_branchpoint
        refined_anchor = _refine_construction_anchor(
            policy, tree, best_result.proposal.anchor,
            best_result.proposal.path_points;
            split_range=anchor_split_range,
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm)
        if refined_anchor != best_result.proposal.anchor
            refined_attempts = 1
            refined_result = prepare_for_anchor(refined_anchor)
            push!(results, refined_result)
            if refined_result.status === :ready &&
                    !route_matches_branch_scale(
                        refined_result, best_branch_arc_length_cm)
                refined_result = merge(refined_result, (
                    status=:route_geometry_rejected,
                    proposal=nothing,
                ))
            end
            if refined_result.status === :ready
                refined_cost = objective_for_result(refined_result)
                refined_segment_key = refined_result.proposal.anchor.segment == 0 ?
                    typemax(Int) : refined_result.proposal.anchor.segment
                refined_key = (refined_cost, 0, refined_segment_key)
                push!(ready_candidates,
                    (key=refined_key, result=refined_result, refined=true,
                     branch_arc_length_cm=best_branch_arc_length_cm))
                if refined_key < best_key
                    best_key = refined_key
                    best_result = refined_result
                end
            end
        end
    end
    if best_result !== nothing
        sort!(ready_candidates; by=candidate -> candidate.key)
        selected = first(ready_candidates)
        primary = selected.result.proposal
        alternatives = PreparedGrowthAlternative[
            PreparedGrowthAlternative(
                candidate.result.proposal.anchor,
                candidate.result.proposal.path_points)
            for candidate in @view ready_candidates[2:end]
        ]
        ranked_proposal = PreparedGrowthProposal(
            primary.frontier_index, primary.target, primary.anchor,
            primary.path_points, alternatives)
        return merge(selected.result, (
            proposal=ranked_proposal,
            construction_cost=selected.key[1],
            construction_cost_unit=_construction_objective_unit(policy),
            construction_anchor_candidates=evaluated_anchors + refined_attempts,
            construction_completion_anchor_candidates=
                completion_anchors_evaluated,
            construction_branchpoint_refinement_attempted=refined_attempts == 1,
            construction_branchpoint_refined=selected.refined,
        ))
    end
    isempty(results) && return (
        status=:prepared_empty,
        proposal=nothing,
        hydraulic_metrics_recorded=false,
        new_branch_resistance_rel=NaN,
        terminal_path_resistance_rel=NaN,
        construction_cost=Inf,
        construction_cost_unit=_construction_objective_unit(policy),
        construction_anchor_candidates=evaluated_anchors,
        construction_completion_anchor_candidates=
            completion_anchors_evaluated,
        construction_branchpoint_refinement_attempted=false,
        construction_branchpoint_refined=false,
    )
    return merge(first(results), (
        construction_cost=Inf,
        construction_cost_unit=_construction_objective_unit(policy),
        construction_anchor_candidates=evaluated_anchors + refined_attempts,
        construction_completion_anchor_candidates=
            completion_anchors_evaluated,
        construction_branchpoint_refinement_attempted=refined_attempts == 1,
        construction_branchpoint_refined=false,
    ))
end

function _commit_growth_proposal!(
        tree::GrowthTree,
        proposal::PreparedGrowthProposal,
        segment_index::SegmentSpatialIndex,
        collision_state::GrowthCollisionState;
        gamma::Float64,
        proximal_gamma::Float64,
        transition_diameter_cm::Float64,
        max_branch_length_cm::Float64,
        max_segment_length_cm::Float64,
        domain,
        max_anchor_gap_cm::Float64,
        terminal_bifurcation_split_fraction::Float64,
        external_collision_obstacles=(),
        hydraulic_guard_config=nothing,
        global_effective_distance_cm::Float64=Inf,
        territory_weight::Float64=1.0,
        routing_cache=nothing)
    gpu_post_murray_pair_screen = collision_state.gpu_enabled ?
        ((query_starts, query_stops, query_radii_cm,
          pair_query_indices, obstacle_segment_indices) ->
            _growth_gpu_pair_maybe_collisions!(
                collision_state,
                query_starts, query_stops, query_radii_cm,
                pair_query_indices, obstacle_segment_indices)) : nothing
    gpu_obstacle_segment_count = length(collision_state.obstacle_radii_cm)
    candidates = PreparedGrowthAlternative[
        PreparedGrowthAlternative(proposal.anchor, proposal.path_points),
        proposal.alternatives...,
    ]
    rejection_reasons = Any[]
    for (candidate_index, candidate) in enumerate(candidates)
        anchor = candidate.anchor
        path_points = candidate.path_points
        if !_growth_anchor_matches_tree(tree, anchor)
            push!(rejection_reasons, (
                reason=:stale_prepared_anchor,
                anchor=anchor,
                candidate_index=candidate_index,
            ))
            continue
        end

        path_seg_before = length(tree.segment_start)
        rejection_reason = Ref{Any}(nothing)
        commit_info = Ref{Any}(nothing)
        guard = hydraulic_guard_config === nothing ?
            (accepted=true,) : _growth_hydraulic_guard_evaluation(
                tree, anchor, path_points;
                hydraulic_guard_config...,
                global_effective_distance_cm=global_effective_distance_cm,
                territory_weight=territory_weight)
        if !guard.accepted
            push!(rejection_reasons, (
                reason=:hydraulic_commit_revalidation_failed,
                anchor=anchor,
                metrics=guard,
                candidate_index=candidate_index,
            ))
            continue
        end

        accepted = _add_branch_path!(tree, anchor, path_points;
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_diameter_cm,
            max_branch_length_cm=max_branch_length_cm,
            max_segment_length_cm=max_segment_length_cm,
            domain=domain,
            max_anchor_gap_cm=max_anchor_gap_cm,
            terminal_bifurcation_split_fraction=
                terminal_bifurcation_split_fraction,
            segment_index=segment_index,
            obstacle_radii_cm=collision_state.obstacle_radii_cm,
            maximum_obstacle_radius_cm=
                collision_state.maximum_obstacle_radius_cm,
            maximum_xcat_radius_cm=collision_state.maximum_xcat_radius_cm,
            obstacle_radii_validated=true,
            external_collision_obstacles=external_collision_obstacles,
            gpu_post_murray_pair_screen=gpu_post_murray_pair_screen,
            gpu_obstacle_segment_count=gpu_obstacle_segment_count,
            rejection_reason_ref=rejection_reason,
            commit_info_ref=commit_info)
        if !accepted
            reason = rejection_reason[] === nothing ?
                (reason=:growth_transaction_rejected,
                 anchor=anchor,
                 candidate_index=candidate_index) :
                merge(rejection_reason[], (candidate_index=candidate_index,))
            push!(rejection_reasons, reason)
            continue
        end

        if length(tree.segment_start) > path_seg_before
            anchor.segment != 0 &&
                _refresh_segment_index_segment!(
                    segment_index, tree, anchor.segment)
            segment_index = update_segment_index!(
                segment_index, tree, path_seg_before + 1)
        end
        collision_update = _update_growth_collision_state!(
            collision_state, tree, commit_info[];
            routing_cache=routing_cache,
            segment_index=segment_index)
        return (
            accepted=true,
            segment_index=segment_index,
            rejection_reason=nothing,
            rejection_reasons=rejection_reasons,
            radius_decreased=collision_update.radius_decreased,
            terminal_count_delta=commit_info[].terminal_count_delta,
            candidate_index=candidate_index,
        )
    end
    return (
        accepted=false,
        segment_index=segment_index,
        rejection_reason=isempty(rejection_reasons) ?
            nothing : first(rejection_reasons),
        rejection_reasons=rejection_reasons,
        radius_decreased=false,
        terminal_count_delta=0,
        candidate_index=0,
    )
end

function grow_trees_mcp!(trees::Dict{String, GrowthTree}, domain;
        effective_supply_radius_cm::Float64=0.0,
        capillary_diameter_cm::Float64=8e-4,
        max_new_branches_per_tree::Union{Int, Dict{String, Int}}=120,
        adaptive_branch_caps::Bool=false,
        graph_neighbors::Int=10,
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        murray_transition_diameter_cm::Float64=Inf,
        min_frontier_separation_cm::Float64=0.12,
        max_path_nodes::Int=20,
        target_p95_distance_cm::Float64=Inf,
        target_max_distance_cm::Float64=Inf,
        stop_on_coverage_goal::Bool=true,
        minimum_predicted_terminals_for_coverage_stop::Int=0,
        maximum_nearest_terminal_load_for_coverage_stop::Int=0,
        max_stall_rounds::Int=0,
        stall_warmup_rounds::Int=0,
        frontier_batch::Int=8,
        frontier_refinement_rounds::Int=0,
        minimum_frontier_batch::Int=1,
        construction_policy::ConstructionPolicy=ConstructionPolicy(),
        smooth_passes::Int=0,
        spline_density::Int=1,
        max_segment_length_cm::Float64=0.1,
        max_branch_length_cm::Float64=Inf,
        max_route_tortuosity::Float64=Inf,
        coverage_points_cm::Union{Nothing, Matrix{Float64}}=nothing,
        planned_frontier_points_cm::Union{Nothing, Matrix{Float64}}=nothing,
        planned_frontier_priority::Symbol=:farthest,
        planned_completion_anchor_search::Bool=true,
        planned_completion_ready_anchor_count::Int=8,
        graph_points_cm::Union{Nothing, Matrix{Float64}}=nothing,
        prebuilt_graph::Union{Nothing, DomainGraph}=nothing,
        use_gpu::Bool=gpu_available(),
        speculative_growth_batch_size::Int=1,
        gpu_growth_conflict_screening::Bool=false,
        gpu_collision_offload::Bool=false,
        gpu_collision_min_pairs::Int=512,
        gpu_source_offload_mode::Symbol=:adaptive,
        gpu_source_activation_seconds::Float64=0.01,
        turn_penalty::Float64=0.0,
        route_shell_balance_weight::Float64=0.0,
        graph_jitter_cm::Float64=0.0,
        graph_jitter_seed::Int=0,
        snap_terminal_to_target::Bool=false,
        max_terminal_snap_cm::Float64=Inf,
        max_anchor_gap_cm::Float64=0.0,
        anchor_split_range::Tuple{Float64, Float64}=(0.0, 1.0),
        terminal_bifurcation_split_fraction::Float64=0.5,
        use_indexed_anchor::Bool=false,
        use_astar_routing::Bool=true,
        frontier_candidate_factor::Int=0,
        component_reachability::Bool=true,
        tree_weights::Union{Nothing, Dict{String, Float64}}=nothing,
        territory_weights::Union{Nothing, Dict{String, Float64}}=nothing,
        hydraulic_cost_weight::Float64=0.0,
        hydraulic_rank_candidate_factor::Int=0,
        hydraulic_reference_length_cm::Float64=1.0,
        hydraulic_existing_path_weight::Float64=0.0,
        path_length_cost_weight::Float64=0.0,
        branchpoint_depth_cost_weight::Float64=0.0,
        min_hydraulic_score_cm::Float64=0.0,
        max_new_branch_resistance_rel::Float64=Inf,
        max_terminal_path_resistance_rel::Float64=Inf,
        max_terminal_path_length_cm::Float64=Inf,
        max_branchpoint_generation::Int=typemax(Int),
        blood_viscosity_poise::Float64=0.035,
        min_initial_territory_fraction::Float64=0.0,
        max_initial_territory_points_per_tree::Int=1024,
        maintain_initial_territory_floor::Bool=false,
        precompute_target_graph_indices::Bool=false,
        max_target_graph_snap_cm::Float64=Inf,
        min_graph_largest_component_fraction::Float64=0.0,
        max_unclaimed_target_fraction::Float64=1.0,
        stall_min_improvement_cm::Float64=1.0e-6,
        stall_min_gap_reduction_fraction::Float64=0.0,
        progress_csv_path::Union{Nothing, AbstractString}=nothing,
        checkpoint_dir::Union{Nothing, AbstractString}=nothing,
        checkpoint_interval_seconds::Real=Inf,
        checkpoint_keep::Int=2)

    _require_gpu_backend(use_gpu)
    coverage_points = coverage_points_cm === nothing ?
        _domain_points(domain) : coverage_points_cm
    size(coverage_points, 2) == 3 || error(
        "coverage_points_cm must have exactly three coordinate columns")
    coverage_point_count = size(coverage_points, 1)
    coverage_point_count > 0 || error(
        "at least one coverage point is required for vascular growth")
    planned_frontiers = planned_frontier_points_cm
    planned_frontier_priority in (:farthest, :nearest) || error(
        "planned frontier priority must be :farthest or :nearest")
    planned_completion_ready_anchor_count >= 1 || error(
        "planned completion ready-anchor count must be positive")
    if planned_frontiers !== nothing
        size(planned_frontiers, 2) == 3 || error(
            "planned_frontier_points_cm must have exactly three coordinate columns")
        size(planned_frontiers, 1) > 0 || error(
            "planned_frontier_points_cm cannot be empty")
        all(isfinite, planned_frontiers) || error(
            "planned_frontier_points_cm must be finite")
    end
    points_cm = planned_frontiers === nothing ? coverage_points :
        vcat(coverage_points, planned_frontiers)
    planned_frontier_mask = planned_frontiers === nothing ? nothing :
        vcat(falses(coverage_point_count), trues(size(planned_frontiers, 1)))
    planned_frontier_served = falses(size(points_cm, 1))
    route_points_cm = graph_points_cm === nothing ? points_cm : graph_points_cm
    branch_names = sort(collect(keys(trees)))
    isempty(branch_names) && error("At least one growth tree is required")
    fixed_geometry_references = Dict(
        name => fixed_segment_geometry_snapshot(trees[name])
        for name in branch_names)
    n_trees = length(branch_names)
    n_points = size(points_cm, 1)
    size(route_points_cm, 2) == 3 || error(
        "graph_points_cm must have exactly three coordinate columns")
    size(route_points_cm, 1) > 0 || error(
        "at least one route-graph point is required for vascular growth")
    effective_supply_radius_cm >= 0.0 || error("effective_supply_radius_cm must be nonnegative")
    capillary_diameter_cm > 0.0 || error("capillary_diameter_cm must be positive")
    graph_neighbors > 0 || error("graph_neighbors must be positive")
    min_frontier_separation_cm >= 0.0 || error("min_frontier_separation_cm must be nonnegative")
    max_path_nodes >= 2 || error("max_path_nodes must be at least 2")
    target_p95_distance_cm >= 0.0 || error("target_p95_distance_cm must be nonnegative or Inf")
    target_max_distance_cm >= 0.0 || error("target_max_distance_cm must be nonnegative or Inf")
    minimum_predicted_terminals_for_coverage_stop >= 0 || error(
        "minimum_predicted_terminals_for_coverage_stop must be nonnegative")
    maximum_nearest_terminal_load_for_coverage_stop >= 0 || error(
        "maximum_nearest_terminal_load_for_coverage_stop must be nonnegative")
    maximum_nearest_terminal_load_for_coverage_stop > 0 && n_trees != 1 &&
        error("nearest-terminal capacity audit requires one connected growth tree")
    frontier_batch > 0 || error("frontier_batch must be positive")
    frontier_refinement_rounds >= 0 || error(
        "frontier_refinement_rounds must be nonnegative")
    minimum_frontier_batch > 0 || error(
        "minimum_frontier_batch must be positive")
    _validate_construction_policy(construction_policy)
    speculative_growth_batch_size >= 0 ||
        error("speculative_growth_batch_size must be nonnegative; use 0 for the full frontier pool")
    gpu_collision_min_pairs >= 1 ||
        error("gpu_collision_min_pairs must be positive")
    gpu_source_offload_mode in (:never, :adaptive, :always) || error(
        "gpu_source_offload_mode must be :never, :adaptive, or :always")
    isfinite(gpu_source_activation_seconds) &&
        gpu_source_activation_seconds >= 0.0 || error(
        "gpu_source_activation_seconds must be finite and nonnegative")
    max_segment_length_cm > 0.0 || error("max_segment_length_cm must be positive")
    max_branch_length_cm >= 0.0 || error("max_branch_length_cm must be nonnegative or Inf")
    (isinf(max_route_tortuosity) || max_route_tortuosity >= 1.0) ||
        error("max_route_tortuosity must be at least 1.0 or Inf")
    max_anchor_gap_cm >= 0.0 || error("max_anchor_gap_cm must be nonnegative; pass an explicit finite value for external fixed-vessel entry")
    turn_penalty == 0.0 || error("turn_penalty must be 0.0: a direction-dependent cost requires directed-edge path state")
    route_shell_balance_weight >= 0.0 || error("route_shell_balance_weight must be nonnegative; pass 0.0 for pure graph path cost")
    graph_jitter_cm >= 0.0 || error("graph_jitter_cm must be nonnegative; pass 0.0 for deterministic graph nodes")
    graph_jitter_seed >= 0 || error("graph_jitter_seed must be nonnegative")
    smooth_passes >= 0 || error("smooth_passes must be nonnegative")
    spline_density >= 1 || error("spline_density must be at least 1")
    isfinite(terminal_bifurcation_split_fraction) &&
        0.0 < terminal_bifurcation_split_fraction < 1.0 ||
        error("terminal_bifurcation_split_fraction must be finite and in (0, 1)")
    anchor_split_range = _validate_anchor_split_range(anchor_split_range)
    hydraulic_cost_weight >= 0.0 || error("hydraulic_cost_weight must be nonnegative")
    hydraulic_rank_candidate_factor >= 0 || error("hydraulic_rank_candidate_factor must be nonnegative")
    hydraulic_existing_path_weight >= 0.0 || error("hydraulic_existing_path_weight must be nonnegative")
    path_length_cost_weight >= 0.0 || error("path_length_cost_weight must be nonnegative")
    branchpoint_depth_cost_weight >= 0.0 || error("branchpoint_depth_cost_weight must be nonnegative")
    min_hydraulic_score_cm >= 0.0 || error("min_hydraulic_score_cm must be nonnegative")
    max_branchpoint_generation >= 1 || error("max_branchpoint_generation must be at least 1")
    0.0 <= min_initial_territory_fraction <= 1.0 ||
        error("min_initial_territory_fraction must be in [0, 1]")
    max_initial_territory_points_per_tree >= 0 ||
        error("max_initial_territory_points_per_tree must be nonnegative")
    max_target_graph_snap_cm >= 0.0 || error("max_target_graph_snap_cm must be nonnegative or Inf")
    max_terminal_snap_cm >= 0.0 || error("max_terminal_snap_cm must be nonnegative or Inf")
    frontier_candidate_factor >= 0 || error("frontier_candidate_factor must be nonnegative")
    hydraulic_reference_length_cm > 0.0 || error("hydraulic_reference_length_cm must be positive")
    max_new_branch_resistance_rel >= 0.0 || error("max_new_branch_resistance_rel must be nonnegative or Inf")
    max_terminal_path_resistance_rel >= 0.0 || error("max_terminal_path_resistance_rel must be nonnegative or Inf")
    max_terminal_path_length_cm >= 0.0 || error("max_terminal_path_length_cm must be nonnegative or Inf")
    blood_viscosity_poise > 0.0 || error("blood_viscosity_poise must be positive")
    0.0 <= min_graph_largest_component_fraction <= 1.0 ||
        error("min_graph_largest_component_fraction must be in [0, 1]")
    0.0 <= max_unclaimed_target_fraction <= 1.0 ||
        error("max_unclaimed_target_fraction must be in [0, 1]")
    max_stall_rounds >= 0 || error("max_stall_rounds must be nonnegative; pass 0 to disable stall stopping")
    stall_warmup_rounds >= 0 || error("stall_warmup_rounds must be nonnegative")
    stall_min_improvement_cm >= 0.0 || error("stall_min_improvement_cm must be nonnegative")
    0.0 <= stall_min_gap_reduction_fraction <= 1.0 ||
        error("stall_min_gap_reduction_fraction must be in [0, 1]")
    max_stall_rounds > 0 && stall_min_improvement_cm == 0.0 && stall_min_gap_reduction_fraction == 0.0 &&
        error("enabled stall stopping requires a positive absolute or remaining-gap improvement threshold")
    for name in branch_names
        cap = max_new_branches_per_tree isa Dict ?
            get(max_new_branches_per_tree, name, 0) :
            max_new_branches_per_tree
        cap >= 0 || error("max_new_branches_per_tree for `$name` must be nonnegative")
        if tree_weights !== nothing
            w = Float64(get(tree_weights, name, 1.0))
            isfinite(w) && w > 0.0 || error("tree_weights[`$name`] must be finite and positive")
        end
        if territory_weights !== nothing
            w = Float64(get(territory_weights, name, 1.0))
            isfinite(w) && w > 0.0 || error("territory_weights[`$name`] must be finite and positive")
        end
    end
    if planned_frontiers !== nothing
        planned_budget = sum(
            max_new_branches_per_tree isa Dict ?
                get(max_new_branches_per_tree, name, 0) :
                max_new_branches_per_tree
            for name in branch_names)
        planned_budget == size(planned_frontiers, 1) || error(
            "planned outlet-site count ($(size(planned_frontiers, 1))) must " *
            "equal the aggregate new-terminal budget ($(planned_budget)); " *
            "the construction contract is one exact terminal transaction per site")
        snap_terminal_to_target || error(
            "planned outlet construction requires snap_terminal_to_target=true")
    end
    if graph_jitter_cm > 0.0
        prebuilt_graph === nothing || error(
            "prebuilt_graph cannot be combined with graph_jitter_cm > 0")
        route_points_cm = _jitter_points_in_domain(route_points_cm, domain;
            max_jitter_cm=graph_jitter_cm,
            rng=Random.MersenneTwister(graph_jitter_seed))
    end
    graph = if prebuilt_graph === nothing
        build_domain_graph(route_points_cm, domain;
            k=graph_neighbors,
            shell_balance_weight=route_shell_balance_weight)
    else
        length(prebuilt_graph.points) == size(route_points_cm, 1) || error(
            "Prebuilt route graph has $(length(prebuilt_graph.points)) points, " *
            "but graph_points_cm has $(size(route_points_cm, 1)) rows")
        for index in axes(route_points_cm, 1)
            point = prebuilt_graph.points[index]
            (point[1] == route_points_cm[index, 1] &&
             point[2] == route_points_cm[index, 2] &&
             point[3] == route_points_cm[index, 3]) || error(
                "Prebuilt route graph point $(index) does not match graph_points_cm")
        end
        println("[growth] reusing exact prebuilt route graph with " *
                "$(length(prebuilt_graph.points)) points")
        prebuilt_graph
    end
    sgrid = _build_graph_spatial_grid(graph)
    route_workspace = use_astar_routing ? RouteWorkspace(length(graph.points)) : nothing
    nt = Threads.nthreads()
    backend_str = use_gpu ? "GPU (CUDA)" : "CPU ($(nt) threads)"
    println("[growth] graph spatial grid ready — backend: $(backend_str)")
    if speculative_growth_batch_size != 1
        batch_label = speculative_growth_batch_size == 0 ?
            "full frontier pool" : string(speculative_growth_batch_size)
        screening_backend = gpu_growth_conflict_screening && use_gpu ?
            "CUDA" : "CPU"
        println("[growth] speculative proposal batches=$(batch_label) conflict_screen=$(screening_backend) exact_commit=serial")
    elseif gpu_growth_conflict_screening
        @warn "gpu_growth_conflict_screening has no effect when speculative_growth_batch_size == 1"
    end
    if planned_frontiers !== nothing
        println("[growth] planned outlet sites=$(size(planned_frontiers, 1)) " *
                "independent coverage audit points=$(coverage_point_count) " *
                "policy=one exact terminal transaction per site " *
                "priority=$(planned_frontier_priority)")
        println("[growth] planned completion anchor search=" *
                "$(planned_completion_anchor_search) " *
                "scale=diameter plus bifurcation-to-bifurcation arc length " *
                "ready_alternatives=$(planned_completion_ready_anchor_count)")
    end
    if frontier_refinement_rounds > 0
        println("[growth] tapered frontier refresh: " *
                "batch=min(base, remaining, max(minimum, ceil(remaining / rounds))) " *
                "base=$(frontier_batch) rounds=$(frontier_refinement_rounds) " *
                "minimum=$(minimum_frontier_batch)")
    end
    if gpu_collision_offload && use_gpu
        println("[growth] persistent CUDA collision screening enabled " *
                "min_pairs=$(gpu_collision_min_pairs) " *
                "source_mode=$(gpu_source_offload_mode) " *
                "source_activation_ms=$(1000 * gpu_source_activation_seconds) " *
                "authority=CPU/topology plus conservative CUDA clearance certificates")
    elseif gpu_collision_offload
        @warn "gpu_collision_offload requested without a functional GPU; using exact CPU collision predicates"
    end
    flush(stdout)

    progress_csv = progress_csv_path === nothing ? nothing : String(progress_csv_path)
    checkpoint_dir_str = checkpoint_dir === nothing ? nothing : String(checkpoint_dir)
    checkpoint_interval = Float64(checkpoint_interval_seconds)
    checkpoint_enabled = checkpoint_dir_str !== nothing && isfinite(checkpoint_interval) && checkpoint_interval > 0.0
    checkpoint_keep = max(checkpoint_keep, 1)
    last_checkpoint_at = time()
    csv_cell(text) = "\"" * replace(String(text), "\"" => "\"\"") * "\""
    if progress_csv !== nothing
        dir = dirname(progress_csv)
        !isempty(dir) && mkpath(dir)
        open(progress_csv, "w") do io
            println(io, "round,round_seconds,total_added,global_p95_cm,global_max_cm,unclaimed_targets,per_tree_added,per_tree_p95,territory_counts,stall_rounds,stall_reference_p95_cm,stall_observed_improvement_cm,stall_required_improvement_cm,hydraulic_rejected,new_branch_resistance_rel_p95,terminal_path_resistance_rel_p95,branch_cap_total,branch_cap_unfilled,route_astar_calls,route_astar_seconds,route_gpu_field_calls,route_gpu_field_seconds,route_gpu_field_certified_calls,route_path_edges_checked,route_newly_blocked_edges,route_reroutes,route_cached_blocked_edges,gpu_collision_screen_calls,gpu_collision_pairs,gpu_collision_seconds,gpu_collision_candidate_seconds,gpu_collision_confirmed_edges,gpu_collision_certified_edges,target_incident_prefetches,target_edges_prefetched,target_cutoffs,cpu_clearance_checks,cpu_clearance_seconds,source_cpu_calls,source_cpu_seconds,source_gpu_calls,source_gpu_seconds,source_gpu_certified_queries,source_gpu_cpu_fallback_queries,source_gpu_preferred_trees,source_gpu_trial_rejected_trees,growth_prepare_seconds,growth_commit_seconds,predicted_terminal_count,minimum_predicted_terminals_for_coverage_stop,maximum_nearest_terminal_load_for_coverage_stop,nearest_terminal_load_minimum,nearest_terminal_load_maximum,nearest_terminal_empty_count,nearest_terminal_overloaded_count,nearest_terminal_overload_excess_targets,nearest_terminal_capacity_ready,nearest_terminal_capacity_backend,nearest_terminal_capacity_seconds,coverage_goal_reached,coverage_stop_ready")
        end
    end
    branch_caps = Dict{String, Int}()
    for name in branch_names
        cap = max_new_branches_per_tree isa Dict ?
            get(max_new_branches_per_tree, name, 0) :
            max_new_branches_per_tree
        branch_caps[name] = cap
    end
    initial_branch_caps = copy(branch_caps)
    branch_cap_budget = sum(values(initial_branch_caps))

    # Normalize per-tree growth weights. Each tree's per-round batch is
    # scaled by its normalized weight so that the total number of frontiers
    # considered per round stays ≈ n_trees × frontier_batch (total throughput
    # unchanged) but the split across trees reflects anatomical prior such
    # as target flow (Q ∝ d^3 ∝ territory volume → bigger tree deserves more
    # per-round growth).
    raw_weights = Float64[]
    for name in branch_names
        w = tree_weights === nothing ? 1.0 : Float64(get(tree_weights, name, 1.0))
        push!(raw_weights, w)
    end
    total_raw_w = sum(raw_weights)
    total_raw_w > 0.0 || error("sum(tree_weights) must be positive")
    # Normalize so weights sum to n_trees → per-tree factor ~1 on average
    norm_weights = raw_weights .* (n_trees / total_raw_w)
    per_tree_batch = [max(1, round(Int, frontier_batch * w)) for w in norm_weights]
    tree_to_batch = Dict(branch_names[i] => per_tree_batch[i] for i in 1:n_trees)
    if tree_weights !== nothing
        println("[growth] tree_weights (normalized): " *
                join(["$(branch_names[i])=$(round(norm_weights[i]; digits=3)) → batch=$(per_tree_batch[i])" for i in 1:n_trees], " "))
        flush(stdout)
    end

    # Per-tree territory weights drive weighted-Voronoi ownership: a tree
    # with weight w claims points up to w times farther (in raw distance)
    # than a unit-weight competitor, yielding territory volume ∝ w^3.
    # Without territory_weights, all w=1 (geometric Voronoi = original).
    territory_w_arr = Float64[
        territory_weights === nothing ? 1.0 :
            Float64(get(territory_weights, name, 1.0))
        for name in branch_names
    ]
    # Normalize so max weight = 1, keeping effective distances in a sane range.
    max_w = maximum(territory_w_arr)
    if max_w > 0
        territory_w_arr ./= max_w
    end
    if territory_weights !== nothing
        println("[growth] territory_weights (normalized, max=1): " *
                join(["$(branch_names[i])=$(round(territory_w_arr[i]; digits=3))" for i in 1:n_trees], " "))
        flush(stdout)
    end
    murray_terminal_capacity(capillary_diameter_cm, capillary_diameter_cm;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=murray_transition_diameter_cm)
    if isfinite(murray_transition_diameter_cm)
        effective_transition = max(capillary_diameter_cm, murray_transition_diameter_cm)
        println("[growth] diameter law: distal_gamma=$(gamma) proximal_gamma=$(proximal_gamma) transition=$(round(effective_transition * 1e4; digits=3)) um")
        flush(stdout)
    end
    hydraulic_reference_resistance = _growth_poiseuille_resistance(
        hydraulic_reference_length_cm, capillary_diameter_cm;
        viscosity_poise=blood_viscosity_poise)
    hydraulic_guards_enabled =
        hydraulic_cost_weight > 0.0 ||
        path_length_cost_weight > 0.0 ||
        branchpoint_depth_cost_weight > 0.0 ||
        min_hydraulic_score_cm > 0.0 ||
        isfinite(max_new_branch_resistance_rel) ||
        isfinite(max_terminal_path_resistance_rel) ||
        isfinite(max_terminal_path_length_cm) ||
        max_branchpoint_generation < typemax(Int)
    hydraulic_guard_config = (
        enabled=hydraulic_guards_enabled,
        hydraulic_reference_resistance=hydraulic_reference_resistance,
        hydraulic_existing_path_weight=hydraulic_existing_path_weight,
        path_length_cost_weight=path_length_cost_weight,
        branchpoint_depth_cost_weight=branchpoint_depth_cost_weight,
        max_terminal_path_resistance_rel=max_terminal_path_resistance_rel,
        max_terminal_path_length_cm=max_terminal_path_length_cm,
        max_branchpoint_generation=max_branchpoint_generation,
        blood_viscosity_poise=blood_viscosity_poise,
        hydraulic_cost_weight=hydraulic_cost_weight,
        hydraulic_reference_length_cm=hydraulic_reference_length_cm,
        max_new_branch_resistance_rel=max_new_branch_resistance_rel,
        min_hydraulic_score_cm=min_hydraulic_score_cm,
        effective_supply_radius_cm=effective_supply_radius_cm,
    )
    if hydraulic_guards_enabled
        println("[growth] hydraulic/path guards: weight=$(hydraulic_cost_weight) rank_factor=$(hydraulic_rank_candidate_factor) reference_length_cm=$(hydraulic_reference_length_cm) existing_path_weight=$(hydraulic_existing_path_weight) path_length_weight=$(path_length_cost_weight) branchpoint_depth_weight=$(branchpoint_depth_cost_weight) min_score_cm=$(min_hydraulic_score_cm) max_new_rel=$(max_new_branch_resistance_rel) max_terminal_rel=$(max_terminal_path_resistance_rel) max_path_cm=$(max_terminal_path_length_cm) max_branchpoint_generation=$(max_branchpoint_generation)")
        flush(stdout)
    end
    hydraulic_ranking_enabled = (
        hydraulic_cost_weight > 0.0 ||
        path_length_cost_weight > 0.0 ||
        branchpoint_depth_cost_weight > 0.0) &&
        hydraulic_rank_candidate_factor > 0
    hydraulic_ranking_enabled && frontier_candidate_factor <= 1 &&
        @warn "Hydraulic candidate ranking works best with frontier_candidate_factor > 1" frontier_candidate_factor hydraulic_rank_candidate_factor
    if min_initial_territory_fraction > 0.0 && max_initial_territory_points_per_tree > 0
        println("[growth] initial territory bootstrap: fraction=$(min_initial_territory_fraction) max_points_per_tree=$(max_initial_territory_points_per_tree) maintain_after_init=$(maintain_initial_territory_floor)")
        flush(stdout)
    end
    if adaptive_branch_caps
        println("[growth] adaptive branch caps enabled: total_budget=$(branch_cap_budget)")
        flush(stdout)
    end

    # Build segment spatial indices for each tree
    seg_indices = Dict{String, SegmentSpatialIndex}()
    collision_states = Dict{String, GrowthCollisionState}()
    routing_caches = Dict{String, GrowthRoutingCache}()
    for name in branch_names
        seg_indices[name] = build_segment_index(trees[name])
        collision_states[name] = GrowthCollisionState(trees[name];
            use_gpu=gpu_collision_offload && use_gpu,
            segment_index=seg_indices[name],
            gpu_min_pairs=gpu_collision_min_pairs,
            gpu_source_mode=gpu_source_offload_mode,
            gpu_source_activation_seconds=gpu_source_activation_seconds)
        routing_caches[name] = GrowthRoutingCache()
    end

    point_components = Int[]
    target_graph_indices = Int[]
    tree_components = Set{Int}[]
    graph_component_count = 0
    graph_diag = (
        components=1,
        largest_component_nodes=length(graph.points),
        largest_component_fraction=1.0,
        isolated_nodes=count(isempty, graph.neighbors),
        edges=sum(length, graph.neighbors) ÷ 2,
    )
    if component_reachability
        t_comp = time()
        graph_component, graph_component_count = graph_connected_components(graph)
        _store_graph_component_labels!(graph, graph_component)
        graph_diag = _graph_component_diagnostics(graph, graph_component, graph_component_count)
        println("[growth] graph connectivity: components=$(graph_diag.components) largest=$(graph_diag.largest_component_nodes)/$(length(graph.points)) ($(round(100 * graph_diag.largest_component_fraction; digits=2))%) isolated=$(graph_diag.isolated_nodes) edges=$(graph_diag.edges)")
        if graph_diag.largest_component_fraction < min_graph_largest_component_fraction
            error("[growth] route graph failed connectivity guard: largest component fraction " *
                  "$(round(graph_diag.largest_component_fraction; digits=4)) < " *
                  "$(round(min_graph_largest_component_fraction; digits=4)). " *
                  "Check route-mask connectivity, graph resolution, graph neighbors, and route dilation before construction.")
        end
        if graph_component_count <= 1
            component_reachability = false
            println("[growth] graph components=1 reachability filter not needed ($(round(time()-t_comp; digits=2))s)")
        else
            point_components, target_graph_indices = _coverage_graph_components_and_indices(points_cm, sgrid, graph_component)
            tree_components = [
                _tree_graph_components(
                    trees[name], sgrid, graph_component, max_anchor_gap_cm;
                    graph=graph, domain=domain)
                for name in branch_names
            ]
            comp_summary = join([
                "$(branch_names[i])=$(length(tree_components[i]))"
                for i in eachindex(branch_names)
            ], " ")
            println("[growth] graph components=$(graph_component_count) reachability=$(round(time()-t_comp; digits=2))s tree_components=[$(comp_summary)]")
        end
        flush(stdout)
    end

    # ── Initialize global min distances ──
    if precompute_target_graph_indices && isempty(target_graph_indices)
        t_targets = time()
        target_graph_indices = _coverage_graph_indices(points_cm, sgrid)
        println("[growth] target graph indices precomputed ($(round(time()-t_targets; digits=2))s)")
        flush(stdout)
    elseif !isempty(target_graph_indices)
        println("[growth] target graph indices reused from reachability precompute")
        flush(stdout)
    end
    if !isempty(target_graph_indices)
        used_graph_nodes = falses(length(graph.points))
        max_graph_snap_cm = 0.0
        @inbounds for i in eachindex(target_graph_indices)
            graph_idx = target_graph_indices[i]
            used_graph_nodes[graph_idx] = true
            p = graph.points[graph_idx]
            dx = points_cm[i, 1] - p[1]
            dy = points_cm[i, 2] - p[2]
            dz = points_cm[i, 3] - p[3]
            max_graph_snap_cm = max(max_graph_snap_cm, sqrt(dx * dx + dy * dy + dz * dz))
        end
        unique_target_nodes = count(used_graph_nodes)
        unique_target_fraction = n_points == 0 ? 1.0 : unique_target_nodes / n_points
        println("[growth] target-to-graph mapping: unique_nodes=$(unique_target_nodes)/$(n_points) " *
                "($(round(100 * unique_target_fraction; digits=3))%) max_snap=$(round(max_graph_snap_cm * 10; digits=4)) mm")
        if planned_frontiers !== nothing
            planned_start = coverage_point_count + 1
            planned_indices = @view target_graph_indices[planned_start:end]
            unique_planned_nodes = length(unique(planned_indices))
            println("[growth] planned-site route mapping: unique_nodes=" *
                    "$(unique_planned_nodes)/$(length(planned_indices)) " *
                    "exact_endpoints=true")
        end
        max_graph_snap_cm <= max_target_graph_snap_cm ||
            error("[growth] target-to-graph snap guard failed: maximum target snap " *
                  "$(round(max_graph_snap_cm * 10; digits=4)) mm exceeds limit " *
                  "$(round(max_target_graph_snap_cm * 10; digits=4)) mm. " *
                  "Coverage targets must lie on, or locally within, the legal route graph.")
        flush(stdout)
    end

    t_init = time()
    gpu_state = nothing
    gpu_component_reachability = false

    if use_gpu
        # GPU path: upload points once, run distance kernels on device
        gpu_state = _gpu_init_distance_state(points_cm)
        if component_reachability
            _gpu_set_component_reachability!(gpu_state, point_components, tree_components, graph_component_count)
            gpu_component_reachability = true
        end
        for (ti, name) in enumerate(branch_names)
            tree = trees[name]
            w_ti = territory_w_arr[ti]
            if isempty(tree.segment_start)
                _gpu_seed_distance!(gpu_state, tree.vertices[tree.root_vertex], ti; weight=w_ti)
            else
                _gpu_full_distance_scan!(gpu_state, seg_indices[name], ti; weight=w_ti)
            end
        end
        global_min_dist, owner = _gpu_download_distances(gpu_state)
    else
        # CPU path: threaded distance computation
        global_min_dist = fill(Inf, n_points)
        owner = fill(0, n_points)
        for (ti, name) in enumerate(branch_names)
            tree = trees[name]
            w_ti = territory_w_arr[ti]
            inv_w = 1.0 / w_ti
            if isempty(tree.segment_start)
                rv = tree.vertices[tree.root_vertex]
                Threads.@threads for i in 1:n_points
                    d_raw = sqrt((points_cm[i,1]-rv[1])^2 + (points_cm[i,2]-rv[2])^2 + (points_cm[i,3]-rv[3])^2)
                    d_eff = d_raw * inv_w
                    if d_eff < global_min_dist[i]
                        global_min_dist[i] = d_eff
                        owner[i] = ti
                    end
                end
            else
                _update_global_min_distances_threaded!(global_min_dist, owner, points_cm, seg_indices[name], ti; weight=w_ti)
            end
        end
    end

    if component_reachability && gpu_component_reachability
        println("[growth] component reachability enforced in GPU kernels unclaimed=$(count(==(0), owner))")
        flush(stdout)
    elseif component_reachability
        corrected, unclaimed = _enforce_component_reachability!(
            global_min_dist, owner, points_cm, point_components, tree_components,
            seg_indices, branch_names, territory_w_arr)
        println("[growth] component reachability corrected initial owners=$(corrected) unclaimed=$(unclaimed)")
        flush(stdout)
    end

    # Points with owner=0 (unclaimed — shouldn't happen after init) use raw=Inf.

    territory_floor_counts = _territory_floor_counts(
        branch_names, branch_caps, coverage_point_count,
        min_initial_territory_fraction, max_initial_territory_points_per_tree)
    territory_bootstrap_added = zeros(Int, n_trees)
    territory_floor_maintenance_added = zeros(Int, n_trees)
    territory_floor_active = any(x -> x > 0, territory_floor_counts)
    coverage_distances = @view global_min_dist[1:coverage_point_count]
    coverage_owners = @view owner[1:coverage_point_count]
    coverage_components = isempty(point_components) ? point_components :
        @view point_components[1:coverage_point_count]
    if territory_floor_active
        reassigned, unfilled, added_by_tree, boot_counts = _enforce_initial_territory_floor!(
            coverage_distances, coverage_owners, coverage_points,
            coverage_components, tree_components,
            seg_indices, trees, branch_names, territory_w_arr, territory_floor_counts)
        territory_bootstrap_added = added_by_tree
        if reassigned > 0 && use_gpu && gpu_state !== nothing
            _gpu_upload_distances!(gpu_state, global_min_dist, owner)
        end
        floor_summary = join([
            "$(branch_names[ti])=$(boot_counts[ti])/$(territory_floor_counts[ti])"
            for ti in 1:n_trees if territory_floor_counts[ti] > 0
        ], " ")
        println("[growth] initial territory bootstrap reassigned=$(reassigned) unfilled=$(unfilled) floor=[$(floor_summary)]")
        flush(stdout)
    end
    initial_unclaimed = count(==(0), @view owner[1:coverage_point_count])
    initial_unclaimed_fraction = initial_unclaimed / coverage_point_count
    if initial_unclaimed_fraction > max_unclaimed_target_fraction
        error("[growth] target reachability failed guard: unclaimed target fraction " *
              "$(round(initial_unclaimed_fraction; digits=4)) > " *
              "$(round(max_unclaimed_target_fraction; digits=4)). " *
              "Most sampled targets are not reachable from any active seed through the route graph.")
    end

    println("[growth] initial global distance scan: $(round(time()-t_init; digits=2))s  " *
            "coverage_points=$(coverage_point_count) distance_points=$(n_points)")
    flush(stdout)
    initial_owner_counts = zeros(Int, n_trees)
    for (ti, name) in enumerate(branch_names)
        initial_owner_counts[ti] = count(==(ti), @view owner[1:coverage_point_count])
        println("[growth] $(name) initial territory: $(initial_owner_counts[ti]) points")
    end
    flush(stdout)

    # ── Competitive round-robin growth ──
    total_added = Dict(name => 0 for name in branch_names)
    total_accepted_paths = Dict(name => 0 for name in branch_names)
    total_newly_covered_frontiers_skipped = 0
    total_speculative_proposals_prepared = 0
    total_speculative_proposals_deferred = 0
    total_speculative_screen_seconds = 0.0
    total_growth_prepare_seconds = 0.0
    total_growth_commit_seconds = 0.0
    total_construction_anchor_candidates = 0
    total_completion_anchor_candidates = 0
    total_branchpoint_refinement_attempts = 0
    total_branchpoint_refinements_selected = 0
    total_ranked_candidate_rejections = 0
    total_ranked_fallback_commits = 0
    tree_ranked_candidate_rejections = Dict(name => 0 for name in branch_names)
    tree_ranked_fallback_commits = Dict(name => 0 for name in branch_names)
    murray_saturated_segments = Dict(name => BitSet() for name in branch_names)
    excluded_anchor_segments = Dict(name => BitSet() for name in branch_names)
    if adaptive_branch_caps
        changed = _redistribute_branch_caps_by_territory!(
            branch_caps, branch_names, initial_owner_counts, total_added;
            total_budget=branch_cap_budget,
            weights=norm_weights)
        if changed
            println("[growth] adaptive branch caps initial: " *
                    join(["$(name)=$(branch_caps[name])" for name in branch_names], " "))
            flush(stdout)
        end
    end
    round_num = 0
    best_p95 = Inf
    stall_reference_p95 = Inf
    stall_rounds = 0
    stall_observed_improvement_cm = 0.0
    stall_required_improvement_cm = 0.0
    # A prescribed outlet plan is a construction contract, not a p95-directed
    # heuristic search. Its sites must either all commit or fail an exhaustive
    # feasibility pass, so p95 stall stopping cannot truncate the plan.
    stall_stopping_enabled = max_stall_rounds > 0 && planned_frontiers === nothing
    if max_stall_rounds > 0 && planned_frontiers !== nothing
        println("[growth] p95 stall stopping disabled for prescribed outlet " *
                "construction; every planned site requires an exact transaction")
        flush(stdout)
    end
    raw_dists = Vector{Float64}(undef, coverage_point_count)
    owner_counts = copy(initial_owner_counts)
    per_tree_dist_buffers = [Float64[] for _ in 1:n_trees]
    for buf in per_tree_dist_buffers
        sizehint!(buf, max(1, cld(coverage_point_count, max(n_trees, 1))))
    end
    current_p50 = Inf
    current_p95 = Inf
    current_max = Inf
    current_unclaimed = coverage_point_count
    last_tree_p50 = fill(NaN, n_trees)
    last_tree_p95 = fill(Inf, n_trees)
    last_tree_max = fill(NaN, n_trees)

    # Per-tree saturation tracking. Each tree's p95 is computed over its own
    # owned points (raw distance). If explicitly enabled, a tree whose p95 stalls
    # for max_stall_rounds after the warmup is marked saturated and skipped.
    # This prevents fast-territory trees (small Voronoi cell) from "catching
    # up" by stretching into already-filled regions while slow-territory trees
    # (big Voronoi cell) are still genuinely improving — the observed effect
    # that previously equalized terminal counts despite weighted-Voronoi
    # initial territory differences.
    tree_best_p95 = Dict(name => Inf for name in branch_names)
    tree_stall_reference_p95 = Dict(name => Inf for name in branch_names)
    tree_stall = Dict(name => 0 for name in branch_names)
    tree_saturated = Dict(name => false for name in branch_names)
    frontier_complete_scan_pending = falses(n_trees)
    stop_reason = "running"
    coverage_goal_reached = false
    coverage_stop_ready = false
    current_predicted_terminal_count = sum(
        trees[name].subtree_terminal_count[trees[name].root_vertex]
        for name in branch_names)
    terminal_capacity_audit_enabled =
        maximum_nearest_terminal_load_for_coverage_stop > 0
    local_capacity = (
        ready=!terminal_capacity_audit_enabled,
        minimum_load=0,
        maximum_load=0,
        empty_terminals=0,
        overloaded_terminals=0,
        overload_excess_targets=0,
        backend=:disabled,
        ambiguous_queries=0,
        cpu_confirmed=!terminal_capacity_audit_enabled,
        gpu_cpu_owner_mismatches=0,
        seconds=0.0,
    )

    while true
        round_started_at = time()
        routing_counters_before = _growth_routing_counter_totals(routing_caches)
        source_counters_before = _growth_source_counter_totals(collision_states)
        round_num += 1
        round_progress = false
        round_hydraulic_rejected = 0
        round_new_branch_resistance_rel = Float64[]
        round_terminal_path_resistance_rel = Float64[]
        round_newly_covered_frontiers_skipped = 0
        round_frontier_seconds = 0.0
        round_growth_seconds = 0.0
        round_growth_prepare_seconds = 0.0
        round_growth_commit_seconds = 0.0
        round_distance_seconds = 0.0
        round_floor_seconds = 0.0
        round_stats_seconds = 0.0
        for name in branch_names
            learned = _register_growth_fixed_capacity_saturation!(
                trees[name], murray_saturated_segments[name],
                excluded_anchor_segments[name];
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                transition_diameter_cm=murray_transition_diameter_cm)
            if learned.new_saturated_segments > 0 ||
                    learned.root_capacity_saturated
                println("[growth-fixed-capacity] $(name) " *
                    "new_saturated=$(learned.new_saturated_segments) " *
                    "new_excluded=$(learned.new_excluded_attachments) " *
                    "root_saturated=$(learned.root_capacity_saturated) " *
                    "total_saturated=" *
                    "$(length(murray_saturated_segments[name])) " *
                    "total_excluded=" *
                    "$(length(excluded_anchor_segments[name]))")
                flush(stdout)
            end
        end
        round_batches = zeros(Int, n_trees)
        for (ti, name) in enumerate(branch_names)
            tree_saturated[name] && continue
            total_added[name] >= branch_caps[name] && continue
            remaining = branch_caps[name] - total_added[name]
            round_batches[ti] = _refined_frontier_batch(
                tree_to_batch[name], remaining,
                frontier_refinement_rounds, minimum_frontier_batch)
        end
        process_order = [ti for ti in 1:n_trees if round_batches[ti] > 0]
        round_complete_scan = copy(frontier_complete_scan_pending)
        round_cap_total = sum((branch_caps[branch_names[ti]] for ti in process_order); init=0)
        sort!(process_order; by=ti -> begin
            cap = branch_caps[branch_names[ti]]
            expected = round_cap_total > 0 ?
                coverage_point_count * cap / round_cap_total : 0.0
            expected <= 0.0 ? -Inf : (expected - owner_counts[ti]) / max(expected, 1.0)
        end, rev=true)
        frontier_started_at = time()
        round_frontiers = _choose_competitive_frontiers_by_tree(
            global_min_dist, owner, points_cm;
            max_targets_by_tree=round_batches,
            min_separation_cm=min_frontier_separation_cm,
            effective_supply_radius_cm=effective_supply_radius_cm,
            weights=territory_w_arr,
            candidate_factor=frontier_candidate_factor,
            exhaustive_by_tree=round_complete_scan,
            eligible_mask=planned_frontier_mask === nothing ? nothing :
                planned_frontier_mask .& .!planned_frontier_served,
            require_uncovered=planned_frontiers === nothing,
            # Prescribed outlets are constructed as a connected advancing
            # front. Serving the site nearest the existing tree first is the
            # discrete analogue of top-down vascular extension and prevents
            # distal routes from sealing access to proximal promised sites.
            priority=planned_frontiers === nothing ? :farthest :
                planned_frontier_priority)
        round_frontier_seconds = time() - frontier_started_at

        for ti in process_order
            name = branch_names[ti]
            tree_saturated[name] && continue
            total_added[name] >= branch_caps[name] && continue
            tree = trees[name]
            external_collision_obstacles = [(
                name=other_name,
                tree=trees[other_name],
                segment_index=seg_indices[other_name],
                radii_cm=collision_states[other_name].obstacle_radii_cm,
                maximum_radius_cm=
                    collision_states[other_name].maximum_obstacle_radius_cm,
            ) for other_name in branch_names if other_name != name]
            batch = round_batches[ti]
            batch <= 0 && continue

            w_ti = territory_w_arr[ti]
            frontiers = round_frontiers[ti]
            if isempty(frontiers)
                if !round_complete_scan[ti]
                    frontier_complete_scan_pending[ti] = true
                    println("[growth-frontier] $(name) bounded frontier set was empty; " *
                            "the next round will scan every owned uncovered target")
                    flush(stdout)
                end
                continue
            end
            if hydraulic_ranking_enabled && length(frontiers) > 1
                frontiers = _rank_frontiers_by_hydraulic_score(
                    frontiers, tree, seg_indices[name],
                    points_cm, global_min_dist, w_ti;
                    batch=batch,
                    rank_candidate_factor=hydraulic_rank_candidate_factor,
                    effective_supply_radius_cm=effective_supply_radius_cm,
                    hydraulic_cost_weight=hydraulic_cost_weight,
                    hydraulic_existing_path_weight=hydraulic_existing_path_weight,
                    hydraulic_reference_resistance=hydraulic_reference_resistance,
                    path_length_cost_weight=path_length_cost_weight,
                    branchpoint_depth_cost_weight=branchpoint_depth_cost_weight,
                    hydraulic_reference_length_cm=hydraulic_reference_length_cm,
                    blood_viscosity_poise=blood_viscosity_poise,
                    anchor_split_range=anchor_split_range,
                    terminal_bifurcation_split_fraction=terminal_bifurcation_split_fraction,
                    use_indexed_anchor=use_indexed_anchor)
            end

            seg_before = length(tree.segment_start)
            local_added = 0
            accepted_paths = 0
            route_empty = 0
            prepared_empty = 0
            route_geometry_rejected = 0
            hydraulic_rejected = 0
            add_rejected = 0
            compact_clearance_rejected = 0
            self_clearance_rejected = 0
            murray_capacity_rejected = 0
            newly_covered_frontiers_skipped = 0
            first_clearance_rejection = nothing
            growth_started_at = time()
            speculative_prepared = 0
            speculative_deferred = 0
            speculative_screen_seconds = 0.0
            pending_frontiers = copy(frontiers)
            while !isempty(pending_frontiers) &&
                    local_added < batch &&
                    total_added[name] < branch_caps[name]
                chunk_size = speculative_growth_batch_size == 0 ?
                    length(pending_frontiers) : min(
                        length(pending_frontiers),
                        speculative_growth_batch_size)
                chunk_frontiers = pending_frontiers[1:chunk_size]
                deleteat!(pending_frontiers, 1:chunk_size)
                proposals = PreparedGrowthProposal[]
                prepare_started_at = time()
                completion_anchor_search = planned_frontiers !== nothing &&
                    planned_completion_anchor_search && round_complete_scan[ti]
                branch_arc_lengths_cm = completion_anchor_search ?
                    _predicted_branch_arc_lengths_cm(tree) : nothing
                for idx in chunk_frontiers
                    planned_frontier_served[idx] && continue
                    owner[idx] == ti || continue
                    if planned_frontiers === nothing
                        (global_min_dist[idx] * w_ti) <=
                            effective_supply_radius_cm && continue
                    end
                    target = SVector(
                        points_cm[idx, 1], points_cm[idx, 2], points_cm[idx, 3])
                    current_tree_distance_cm = isempty(tree.segment_start) ?
                        norm(target - tree.vertices[tree.root_vertex]) :
                        _indexed_segment_distance(
                            seg_indices[name], target[1], target[2], target[3])
                    if planned_frontiers === nothing && current_tree_distance_cm <=
                            effective_supply_radius_cm * (1.0 + 1.0e-9)
                        newly_covered_frontiers_skipped += 1
                        round_newly_covered_frontiers_skipped += 1
                        total_newly_covered_frontiers_skipped += 1
                        continue
                    end
                    target_idx = isempty(target_graph_indices) ?
                        first(_nearest_graph_index(sgrid, target)) :
                        target_graph_indices[idx]
                    prepared = _prepare_growth_proposal(
                        idx, target, target_idx, tree, seg_indices[name],
                        collision_states[name], routing_caches[name],
                        route_workspace, graph, sgrid, domain;
                        construction_policy=construction_policy,
                        gamma=gamma,
                        proximal_gamma=proximal_gamma,
                        transition_diameter_cm=murray_transition_diameter_cm,
                        use_indexed_anchor=use_indexed_anchor,
                        excluded_anchor_segments=excluded_anchor_segments[name],
                        anchor_split_range=anchor_split_range,
                        terminal_bifurcation_split_fraction=
                            terminal_bifurcation_split_fraction,
                        maximum_comparable_segment_length_cm=
                            max_segment_length_cm,
                        completion_anchor_search=completion_anchor_search,
                        branch_arc_lengths_cm=branch_arc_lengths_cm,
                        completion_ready_candidate_count=
                            planned_completion_ready_anchor_count,
                        use_astar_routing=use_astar_routing,
                        turn_penalty=turn_penalty,
                        max_anchor_gap_cm=max_anchor_gap_cm,
                        max_path_nodes=max_path_nodes,
                        smooth_passes=smooth_passes,
                        spline_density=spline_density,
                        snap_terminal_to_target=snap_terminal_to_target,
                        max_terminal_snap_cm=max_terminal_snap_cm,
                        effective_supply_radius_cm=effective_supply_radius_cm,
                        max_branch_length_cm=max_branch_length_cm,
                        max_route_tortuosity=max_route_tortuosity,
                        hydraulic_guards_enabled=hydraulic_guards_enabled,
                        hydraulic_reference_resistance=
                            hydraulic_reference_resistance,
                        hydraulic_existing_path_weight=
                            hydraulic_existing_path_weight,
                        path_length_cost_weight=path_length_cost_weight,
                        branchpoint_depth_cost_weight=
                            branchpoint_depth_cost_weight,
                        max_terminal_path_resistance_rel=
                            max_terminal_path_resistance_rel,
                        max_terminal_path_length_cm=
                            max_terminal_path_length_cm,
                        max_branchpoint_generation=max_branchpoint_generation,
                        blood_viscosity_poise=blood_viscosity_poise,
                        hydraulic_cost_weight=hydraulic_cost_weight,
                        hydraulic_reference_length_cm=
                            hydraulic_reference_length_cm,
                        max_new_branch_resistance_rel=
                            max_new_branch_resistance_rel,
                        min_hydraulic_score_cm=min_hydraulic_score_cm,
                        global_effective_distance_cm=global_min_dist[idx],
                        territory_weight=w_ti,
                        external_collision_obstacles=
                            external_collision_obstacles)
                    total_construction_anchor_candidates +=
                        prepared.construction_anchor_candidates
                    total_completion_anchor_candidates +=
                        prepared.construction_completion_anchor_candidates
                    prepared.construction_branchpoint_refinement_attempted &&
                        (total_branchpoint_refinement_attempts += 1)
                    prepared.construction_branchpoint_refined &&
                        (total_branchpoint_refinements_selected += 1)
                    if prepared.hydraulic_metrics_recorded
                        push!(round_new_branch_resistance_rel,
                            prepared.new_branch_resistance_rel)
                        push!(round_terminal_path_resistance_rel,
                            prepared.terminal_path_resistance_rel)
                    end
                    exact_planned_target = prepared.status === :ready &&
                        (planned_frontiers === nothing ||
                         norm(prepared.proposal.path_points[end] - target) <=
                            DEGENERATE_SEGMENT_LENGTH_CM)
                    if exact_planned_target
                        push!(proposals, prepared.proposal)
                    elseif prepared.status === :ready
                        # A nearby route-graph endpoint is not the prescribed
                        # outlet. Treat an unsnappable target as infeasible
                        # instead of silently claiming that site was served.
                        route_geometry_rejected += 1
                    elseif prepared.status === :route_empty
                        route_empty += 1
                    elseif prepared.status === :prepared_empty
                        prepared_empty += 1
                    elseif prepared.status === :route_geometry_rejected
                        route_geometry_rejected += 1
                    elseif prepared.status === :hydraulic_rejected
                        hydraulic_rejected += 1
                        round_hydraulic_rejected += 1
                    else
                        error("unknown growth proposal status $(prepared.status)")
                    end
                end
                prepare_seconds = time() - prepare_started_at
                round_growth_prepare_seconds += prepare_seconds
                total_growth_prepare_seconds += prepare_seconds
                speculative_prepared += length(proposals)

                conflicts = falses(length(proposals), length(proposals))
                if speculative_growth_batch_size != 1 && length(proposals) > 1
                    screen_started_at = time()
                    conflicts = _growth_proposal_conflict_matrix(
                        [proposal.anchor for proposal in proposals],
                        [proposal.path_points for proposal in proposals],
                        0.5 * tree.terminal_diameter_cm;
                        use_gpu=gpu_growth_conflict_screening && use_gpu)
                    speculative_screen_seconds += time() - screen_started_at
                end

                successful_proposals = Int[]
                deferred_proposals = Int[]
                commit_started_at = time()
                for proposal_index in eachindex(proposals)
                    if any(conflicts[proposal_index, accepted]
                           for accepted in successful_proposals)
                        push!(deferred_proposals, proposal_index)
                        continue
                    end
                    proposal = proposals[proposal_index]
                    target = proposal.target
                    current_tree_distance_cm = isempty(tree.segment_start) ?
                        norm(target - tree.vertices[tree.root_vertex]) :
                        _indexed_segment_distance(
                            seg_indices[name], target[1], target[2], target[3])
                    if planned_frontiers === nothing && current_tree_distance_cm <=
                            effective_supply_radius_cm * (1.0 + 1.0e-9)
                        newly_covered_frontiers_skipped += 1
                        round_newly_covered_frontiers_skipped += 1
                        total_newly_covered_frontiers_skipped += 1
                        continue
                    end
                    current_global_effective_distance_cm = min(
                        global_min_dist[proposal.frontier_index],
                        current_tree_distance_cm / w_ti)
                    committed = _commit_growth_proposal!(
                        tree, proposal, seg_indices[name], collision_states[name];
                        gamma=gamma,
                        proximal_gamma=proximal_gamma,
                        transition_diameter_cm=murray_transition_diameter_cm,
                        max_branch_length_cm=max_branch_length_cm,
                        max_segment_length_cm=max_segment_length_cm,
                        domain=domain,
                        max_anchor_gap_cm=max_anchor_gap_cm,
                        terminal_bifurcation_split_fraction=
                            terminal_bifurcation_split_fraction,
                        external_collision_obstacles=
                            external_collision_obstacles,
                        hydraulic_guard_config=hydraulic_guard_config,
                        global_effective_distance_cm=
                            current_global_effective_distance_cm,
                        territory_weight=w_ti,
                        routing_cache=routing_caches[name])
                    rejected_candidates = length(committed.rejection_reasons)
                    total_ranked_candidate_rejections += rejected_candidates
                    tree_ranked_candidate_rejections[name] += rejected_candidates
                    seg_indices[name] = committed.segment_index
                    if committed.radius_decreased
                        cleared_edges = _clear_growth_blocked_edge_caches!(
                            routing_caches)
                        @warn "Growth radius decreased; invalidated every cross-tree blocked-edge cache" tree=name cleared_edges=cleared_edges
                    end
                    if committed.accepted
                        if planned_frontiers !== nothing
                            committed.terminal_count_delta == 1 || error(
                                "planned outlet transaction changed terminal " *
                                "count by $(committed.terminal_count_delta), expected 1")
                            norm(tree.vertices[tree.segment_end[end]] - target) <=
                                DEGENERATE_SEGMENT_LENGTH_CM || error(
                                "planned outlet transaction did not terminate " *
                                "at its prescribed tissue site")
                        end
                        if committed.candidate_index > 1
                            total_ranked_fallback_commits += 1
                            tree_ranked_fallback_commits[name] += 1
                        end
                        push!(successful_proposals, proposal_index)
                        total_accepted_paths[name] += 1
                        total_added[name] += committed.terminal_count_delta
                        local_added += committed.terminal_count_delta
                        planned_frontier_served[proposal.frontier_index] = true
                        accepted_paths += 1
                        round_progress = true
                        local_added >= batch && break
                        total_added[name] >= branch_caps[name] && break
                        continue
                    end

                    add_rejected += 1
                    rejection_reason = committed.rejection_reason
                    for candidate_rejection in committed.rejection_reasons
                        _register_growth_murray_saturation!(
                            tree, candidate_rejection,
                            murray_saturated_segments[name],
                            excluded_anchor_segments[name])
                    end
                    if rejection_reason !== nothing
                        reason = rejection_reason.reason
                        reason in (:compact_capsule_overlap,
                                   :murray_radius_expansion_overlap,
                                   :cross_tree_capsule_overlap,
                                   :cross_tree_murray_radius_expansion_overlap) &&
                            (compact_clearance_rejected += 1)
                        reason === :path_self_overlap &&
                            (self_clearance_rejected += 1)
                        reason === :murray_terminal_capacity_exhausted &&
                            (murray_capacity_rejected += 1)
                        first_clearance_rejection === nothing &&
                            (first_clearance_rejection = rejection_reason)
                    end
                end
                commit_seconds = time() - commit_started_at
                round_growth_commit_seconds += commit_seconds
                total_growth_commit_seconds += commit_seconds
                speculative_deferred += length(deferred_proposals)
                if !isempty(successful_proposals) &&
                        local_added < batch &&
                        total_added[name] < branch_caps[name]
                    append!(pending_frontiers,
                        (proposals[index].frontier_index
                         for index in deferred_proposals))
                end
            end
            if accepted_paths > 0
                frontier_complete_scan_pending[ti] = false
            elseif !round_complete_scan[ti]
                frontier_complete_scan_pending[ti] = true
                println("[growth-frontier] $(name) bounded frontier candidates failed; " *
                        "the next round will scan every owned uncovered target " *
                        "without within-round separation")
                flush(stdout)
            end
            if speculative_growth_batch_size != 1 &&
                    (round_num <= 3 || round_num % 5 == 0)
                println("[growth-batch] $(name) round=$(round_num) prepared=$(speculative_prepared) deferred_conflicts=$(speculative_deferred) screen_seconds=$(round(speculative_screen_seconds; digits=4))")
                flush(stdout)
            end
            total_speculative_proposals_prepared += speculative_prepared
            total_speculative_proposals_deferred += speculative_deferred
            total_speculative_screen_seconds += speculative_screen_seconds
            round_growth_seconds += time() - growth_started_at
            if first_clearance_rejection !== nothing &&
                    first_clearance_rejection.reason ===
                        :murray_radius_expansion_overlap
                println("[growth-murray-debug] $(name) round=$(round_num) first_rejection=$(first_clearance_rejection)")
                flush(stdout)
            end
            if local_added == 0
                println("[growth-debug] $(name) round=$(round_num) frontiers=$(length(frontiers)) newly_covered_skipped=$(newly_covered_frontiers_skipped) route_empty=$(route_empty) prepared_empty=$(prepared_empty) route_geometry_rejected=$(route_geometry_rejected) hydraulic_rejected=$(hydraulic_rejected) add_rejected=$(add_rejected) compact_clearance_rejected=$(compact_clearance_rejected) self_clearance_rejected=$(self_clearance_rejected) murray_capacity_rejected=$(murray_capacity_rejected) murray_saturated=$(length(murray_saturated_segments[name])) excluded_attachments=$(length(excluded_anchor_segments[name])) first_clearance_rejection=$(first_clearance_rejection)")
                flush(stdout)
            end

            # Incremental distance update
            seg_after = length(tree.segment_start)
            if seg_after > seg_before
                distance_started_at = time()
                if length(seg_indices[name].ax) < seg_after
                    seg_indices[name] = update_segment_index!(
                        seg_indices[name], tree, length(seg_indices[name].ax) + 1)
                end
                if use_gpu && gpu_state !== nothing
                    # GPU incremental: scan only new segments on device
                    _gpu_incremental_scan!(gpu_state, seg_indices[name], ti, seg_before + 1, seg_after; weight=w_ti)
                    global_min_dist, owner = _gpu_download_distances(gpu_state)
                    if component_reachability && !gpu_component_reachability
                        _enforce_component_reachability!(
                            global_min_dist, owner, points_cm, point_components, tree_components,
                            seg_indices, branch_names, territory_w_arr)
                    end
                else
                    # CPU incremental: threaded scan of new segments
                    _update_global_min_distances_incremental!(global_min_dist, owner, points_cm,
                        seg_indices[name], ti, seg_before + 1, seg_after; weight=w_ti)
                    if component_reachability
                        _enforce_component_reachability!(
                            global_min_dist, owner, points_cm, point_components, tree_components,
                            seg_indices, branch_names, territory_w_arr)
                    end
                end
                round_distance_seconds += time() - distance_started_at
            end
        end

        # Status report (convert effective → raw for p95/max so physical
        # thresholds and stall detection remain in cm).
        if territory_floor_active && maintain_initial_territory_floor
            floor_started_at = time()
            reassigned, unfilled, added_by_tree, floor_counts_now = _enforce_initial_territory_floor!(
                coverage_distances, coverage_owners, coverage_points,
                coverage_components, tree_components,
                seg_indices, trees, branch_names, territory_w_arr, territory_floor_counts)
            territory_floor_maintenance_added .+= added_by_tree
            if reassigned > 0 && use_gpu && gpu_state !== nothing
                _gpu_upload_distances!(gpu_state, global_min_dist, owner)
            end
            if reassigned > 0 && (round_num <= 3 || round_num % 5 == 0)
                floor_summary = join([
                    "$(branch_names[ti])=$(floor_counts_now[ti])/$(territory_floor_counts[ti])"
                    for ti in 1:n_trees if territory_floor_counts[ti] > 0
                ], " ")
                println("[growth] territory floor maintenance round=$(round_num) reassigned=$(reassigned) unfilled=$(unfilled) floor=[$(floor_summary)]")
                flush(stdout)
            end
            round_floor_seconds = time() - floor_started_at
        end

        stats_started_at = time()
        dist_stats = _round_distance_stats!(raw_dists, owner_counts, per_tree_dist_buffers,
            global_min_dist, owner, territory_w_arr;
            point_count=coverage_point_count)
        current_p50 = dist_stats.p50
        current_p95 = dist_stats.p95
        current_max = dist_stats.max
        current_unclaimed = dist_stats.unclaimed
        last_tree_p50 = dist_stats.per_tree_p50
        last_tree_p95 = dist_stats.per_tree_p95
        last_tree_max = dist_stats.per_tree_max
        if adaptive_branch_caps
            changed = _redistribute_branch_caps_by_territory!(
                branch_caps, branch_names, owner_counts, total_added;
                total_budget=branch_cap_budget,
                weights=norm_weights)
            if changed && (round_num <= 3 || round_num % 5 == 0)
                println("[growth] adaptive branch caps round=$(round_num): " *
                        join(["$(name)=$(branch_caps[name])" for name in branch_names], " "))
                flush(stdout)
            end
        end
        round_stats_seconds = time() - stats_started_at

        p95_enabled_now = isfinite(target_p95_distance_cm)
        max_enabled_now = isfinite(target_max_distance_cm)
        coverage_goal_now = current_unclaimed == 0 &&
            (p95_enabled_now || max_enabled_now) &&
            (!p95_enabled_now || current_p95 <= target_p95_distance_cm) &&
            (!max_enabled_now || current_max <= target_max_distance_cm)
        current_predicted_terminal_count = sum(
            trees[name].subtree_terminal_count[trees[name].root_vertex]
            for name in branch_names)
        aggregate_terminal_capacity_ready =
            current_predicted_terminal_count >=
                minimum_predicted_terminals_for_coverage_stop
        if coverage_goal_now && aggregate_terminal_capacity_ready &&
                terminal_capacity_audit_enabled
            local_capacity = _growth_terminal_capacity_audit(
                trees, branch_names, coverage_points,
                maximum_nearest_terminal_load_for_coverage_stop;
                use_gpu=use_gpu,
                gpu_state=gpu_state)
            println("[growth-terminal-capacity-audit] backend=$(local_capacity.backend) " *
                "load_range=$(local_capacity.minimum_load):" *
                "$(local_capacity.maximum_load) allowed=" *
                "$(maximum_nearest_terminal_load_for_coverage_stop) " *
                "empty=$(local_capacity.empty_terminals) " *
                "overloaded=$(local_capacity.overloaded_terminals) " *
                "excess=$(local_capacity.overload_excess_targets) " *
                "ambiguous=$(local_capacity.ambiguous_queries) " *
                "cpu_confirmed=$(local_capacity.cpu_confirmed) " *
                "gpu_cpu_mismatches=$(local_capacity.gpu_cpu_owner_mismatches) " *
                "seconds=$(round(local_capacity.seconds; digits=3))")
            flush(stdout)
        elseif !terminal_capacity_audit_enabled
            local_capacity = merge(local_capacity, (ready=true,))
        end
        coverage_stop_ready_now = coverage_goal_now &&
            aggregate_terminal_capacity_ready && local_capacity.ready
        if coverage_goal_now &&
                (!stop_on_coverage_goal || !coverage_stop_ready_now)
            for name in branch_names
                tree_saturated[name] = false
                tree_stall[name] = 0
            end
        end

        # A stall reset requires cumulative progress from a fixed reference,
        # not a numerically tiny one-round improvement. The relative term is
        # measured against the remaining distance to the declared p95 goal.
        for (ti, name) in enumerate(branch_names)
            if tree_saturated[name]
                last_tree_p95[ti] = tree_best_p95[name]
                continue
            end
            tree_p95 = last_tree_p95[ti]
            isfinite(tree_p95) && (tree_best_p95[name] = min(tree_best_p95[name], tree_p95))
            if round_num <= stall_warmup_rounds
                tree_stall_reference_p95[name] = tree_p95
                tree_stall[name] = 0
            else
                progress = _stall_progress_update(tree_p95, tree_stall_reference_p95[name],
                    target_p95_distance_cm, stall_min_improvement_cm,
                    stall_min_gap_reduction_fraction)
                tree_stall_reference_p95[name] = progress.reference
                tree_stall[name] = progress.rounds == 0 ? 0 : tree_stall[name] + 1
            end
            if stall_stopping_enabled &&
                    !(coverage_goal_now &&
                      (!stop_on_coverage_goal || !coverage_stop_ready_now)) &&
                    round_num > stall_warmup_rounds &&
                    tree_stall[name] >= max_stall_rounds &&
                    (!frontier_complete_scan_pending[ti] ||
                     round_complete_scan[ti])
                tree_saturated[name] = true
                println("[growth] $(name) saturated: p95 failed the cumulative progress criterion " *
                        "for $(tree_stall[name]) rounds at $(round(tree_p95; digits=5)) cm " *
                        "after $(total_added[name]) branches")
                flush(stdout)
            end
        end

        # Stopping criteria and global cumulative-progress state are updated
        # before the CSV row so monitoring always sees the current counter.
        all_maxed = all(total_added[name] >= branch_caps[name] for name in branch_names)
        p95_enabled = isfinite(target_p95_distance_cm)
        max_enabled = isfinite(target_max_distance_cm)
        p95_ok = !p95_enabled || current_p95 <= target_p95_distance_cm
        max_ok = !max_enabled || current_max <= target_max_distance_cm
        coverage_goal_reached = current_unclaimed == 0 &&
            (p95_enabled || max_enabled) && p95_ok && max_ok
        coverage_stop_ready = coverage_goal_reached &&
            current_predicted_terminal_count >=
                minimum_predicted_terminals_for_coverage_stop &&
            local_capacity.ready
        all_saturated = all(values(tree_saturated))
        isfinite(current_p95) && (best_p95 = min(best_p95, current_p95))
        if coverage_goal_reached &&
                (!stop_on_coverage_goal || !coverage_stop_ready)
            stall_reference_p95 = current_p95
            stall_rounds = 0
            stall_observed_improvement_cm = 0.0
            stall_required_improvement_cm = 0.0
        elseif round_num <= stall_warmup_rounds
            stall_reference_p95 = current_p95
            stall_rounds = 0
            stall_observed_improvement_cm = 0.0
            stall_required_improvement_cm = 0.0
        else
            progress = _stall_progress_update(current_p95, stall_reference_p95,
                target_p95_distance_cm, stall_min_improvement_cm,
                stall_min_gap_reduction_fraction)
            stall_reference_p95 = progress.reference
            stall_rounds = progress.rounds == 0 ? 0 : stall_rounds + 1
            stall_observed_improvement_cm = progress.observed
            stall_required_improvement_cm = progress.required
        end
        coverage_stalled = stall_stopping_enabled &&
            round_num > stall_warmup_rounds &&
            stall_rounds >= max_stall_rounds

        if round_num <= 3 || round_num % 5 == 0
            routing_counters = _growth_routing_counter_delta(
                _growth_routing_counter_totals(routing_caches),
                routing_counters_before)
            source_counters = _growth_source_counter_delta(
                _growth_source_counter_totals(collision_states),
                source_counters_before)
            round_seconds = round(time() - round_started_at; digits=2)
            territory_counts = join(["$(branch_names[ti])=$(owner_counts[ti])" for ti in 1:n_trees], " ")
            added_str = join(["$(name)=$(total_added[name])" for name in branch_names], " ")
            tree_p95_str = join(["$(branch_names[ti])=$(round(last_tree_p95[ti]; digits=4))" for ti in 1:n_trees], " ")
            new_branch_rel_p95 = _p95_or_nan(round_new_branch_resistance_rel)
            terminal_path_rel_p95 = _p95_or_nan(round_terminal_path_resistance_rel)
            hydraulic_msg = hydraulic_guards_enabled ?
                " hydraulic_rejected=$(round_hydraulic_rejected) newR95=$(round(new_branch_rel_p95; digits=3)) pathR95=$(round(terminal_path_rel_p95; digits=3))" :
                ""
            fresh_frontier_msg = round_newly_covered_frontiers_skipped > 0 ?
                " newly_covered_skipped=$(round_newly_covered_frontiers_skipped)" : ""
            timing_msg = " timings=[frontier=$(round(round_frontier_seconds; digits=2))s growth=$(round(round_growth_seconds; digits=2))s prepare=$(round(round_growth_prepare_seconds; digits=2))s commit=$(round(round_growth_commit_seconds; digits=2))s distance=$(round(round_distance_seconds; digits=2))s floor=$(round(round_floor_seconds; digits=2))s stats=$(round(round_stats_seconds; digits=2))s]"
            routing_msg = " routing=[astar=$(routing_counters.astar_calls) astar_s=$(round(routing_counters.astar_seconds; digits=2)) route_fields=$(routing_counters.gpu_route_field_calls) route_field_s=$(round(routing_counters.gpu_route_field_seconds; digits=2)) route_field_certified=$(routing_counters.gpu_route_field_certified_calls) astar_budget=$(routing_counters.astar_budget_exhaustions) bidirectional=$(routing_counters.bidirectional_fallbacks) edge_checks=$(routing_counters.path_edges_checked) new_blocked=$(routing_counters.newly_blocked_edges) reroutes=$(routing_counters.reroutes) cached_blocked=$(routing_counters.cached_blocked_edges) gpu_calls=$(routing_counters.gpu_screen_calls) gpu_pairs=$(routing_counters.gpu_screen_pairs) gpu_s=$(round(routing_counters.gpu_screen_seconds; digits=2)) gpu_candidates_s=$(round(routing_counters.gpu_candidate_seconds; digits=2)) gpu_confirmed=$(routing_counters.gpu_confirmed_edges) gpu_certified=$(routing_counters.gpu_certified_edges) target_prefetch=$(routing_counters.target_incident_prefetches) target_edges=$(routing_counters.target_edges_prefetched) target_cutoffs=$(routing_counters.target_cutoffs) cpu_clearance=$(routing_counters.cpu_clearance_checks) cpu_clearance_s=$(round(routing_counters.cpu_clearance_seconds; digits=2))]"
            source_msg = " sources=[cpu_calls=$(source_counters.cpu_calls) cpu_s=$(round(source_counters.cpu_seconds; digits=2)) gpu_calls=$(source_counters.gpu_calls) gpu_s=$(round(source_counters.gpu_seconds; digits=2)) certified=$(source_counters.gpu_certified_queries) cpu_fallback=$(source_counters.gpu_cpu_fallback_queries) gpu_preferred_trees=$(source_counters.gpu_preferred_trees) gpu_trial_rejected_trees=$(source_counters.gpu_trial_rejected_trees)]"
            terminal_capacity_msg = minimum_predicted_terminals_for_coverage_stop > 0 ?
                " terminal_capacity=$(current_predicted_terminal_count)/$(minimum_predicted_terminals_for_coverage_stop)" : ""
            local_capacity_msg = terminal_capacity_audit_enabled ?
                " terminal_capacity_audit=$(local_capacity.minimum_load):$(local_capacity.maximum_load)/$(maximum_nearest_terminal_load_for_coverage_stop) overloaded=$(local_capacity.overloaded_terminals)" : ""
            println("[growth] round=$(round_num) seconds=$(round_seconds) added=[$(added_str)] global_p95=$(round(current_p95; digits=5)) tree_p95=[$(tree_p95_str)] territory=[$(territory_counts)]$(terminal_capacity_msg)$(local_capacity_msg)$(hydraulic_msg)$(fresh_frontier_msg)$(timing_msg)$(routing_msg)$(source_msg)")
            if progress_csv !== nothing
                open(progress_csv, "a") do io
                    println(io, join((
                        round_num,
                        round_seconds,
                        sum(values(total_added)),
                        current_p95,
                        current_max,
                        current_unclaimed,
                        csv_cell(added_str),
                        csv_cell(tree_p95_str),
                        csv_cell(territory_counts),
                        stall_rounds,
                        stall_reference_p95,
                        stall_observed_improvement_cm,
                        stall_required_improvement_cm,
                        round_hydraulic_rejected,
                        new_branch_rel_p95,
                        terminal_path_rel_p95,
                        sum(values(branch_caps)),
                        sum(max(branch_caps[name] - total_added[name], 0) for name in branch_names),
                        routing_counters.astar_calls,
                        routing_counters.astar_seconds,
                        routing_counters.gpu_route_field_calls,
                        routing_counters.gpu_route_field_seconds,
                        routing_counters.gpu_route_field_certified_calls,
                        routing_counters.path_edges_checked,
                        routing_counters.newly_blocked_edges,
                        routing_counters.reroutes,
                        routing_counters.cached_blocked_edges,
                        routing_counters.gpu_screen_calls,
                        routing_counters.gpu_screen_pairs,
                        routing_counters.gpu_screen_seconds,
                        routing_counters.gpu_candidate_seconds,
                        routing_counters.gpu_confirmed_edges,
                        routing_counters.gpu_certified_edges,
                        routing_counters.target_incident_prefetches,
                        routing_counters.target_edges_prefetched,
                        routing_counters.target_cutoffs,
                        routing_counters.cpu_clearance_checks,
                        routing_counters.cpu_clearance_seconds,
                        source_counters.cpu_calls,
                        source_counters.cpu_seconds,
                        source_counters.gpu_calls,
                        source_counters.gpu_seconds,
                        source_counters.gpu_certified_queries,
                        source_counters.gpu_cpu_fallback_queries,
                        source_counters.gpu_preferred_trees,
                        source_counters.gpu_trial_rejected_trees,
                        round_growth_prepare_seconds,
                        round_growth_commit_seconds,
                        current_predicted_terminal_count,
                        minimum_predicted_terminals_for_coverage_stop,
                        maximum_nearest_terminal_load_for_coverage_stop,
                        local_capacity.minimum_load,
                        local_capacity.maximum_load,
                        local_capacity.empty_terminals,
                        local_capacity.overloaded_terminals,
                        local_capacity.overload_excess_targets,
                        local_capacity.ready,
                        local_capacity.backend,
                        local_capacity.seconds,
                        coverage_goal_reached,
                        coverage_stop_ready,
                    ), ","))
                end
            end
            flush(stdout)
        end

        should_stop = false
        complete_search_failure_proven =
            all(round_complete_scan[ti] for ti in process_order)
        if coverage_stop_ready && stop_on_coverage_goal
            stop_reason = "coverage_goal_reached"
            local_stop_message = terminal_capacity_audit_enabled ?
                " and nearest-terminal capacity audit; nearest_load=" *
                "$(local_capacity.minimum_load):$(local_capacity.maximum_load)" :
                ""
            println("[growth] STOP: coverage and aggregate terminal capacity " *
                "goals reached$(local_stop_message) " *
                "p95=$(round(current_p95; digits=5)) cm " *
                "max=$(round(current_max; digits=5)) cm " *
                "terminals=$(current_predicted_terminal_count)")
            should_stop = true
        elseif coverage_goal_reached && terminal_capacity_audit_enabled &&
                local_capacity.cpu_confirmed &&
                local_capacity.empty_terminals > 0
            stop_reason = "empty_nearest_terminal_cells"
            println("[growth] STOP: exact CPU nearest-terminal partition has " *
                "$(local_capacity.empty_terminals) empty terminal cell(s). " *
                "The construction is rejected; no pruning, relocation, or " *
                "post-processing is applied. load_range=$(local_capacity.minimum_load):" *
                "$(local_capacity.maximum_load)")
            should_stop = true
        elseif all_maxed
            if coverage_goal_reached &&
                    current_predicted_terminal_count <
                        minimum_predicted_terminals_for_coverage_stop
                stop_reason = "branch_cap_reached_before_terminal_capacity"
                println("[growth] STOP: requested branch cap reached after coverage, " *
                    "but terminal capacity is insufficient " *
                    "terminals=$(current_predicted_terminal_count)/" *
                    "$(minimum_predicted_terminals_for_coverage_stop)")
            elseif coverage_goal_reached && terminal_capacity_audit_enabled &&
                    !local_capacity.ready
                stop_reason =
                    "branch_cap_reached_before_local_terminal_capacity"
                println("[growth] STOP: requested branch cap reached after " *
                    "coverage, but nearest-terminal Murray capacity is " *
                    "infeasible load_range=$(local_capacity.minimum_load):" *
                    "$(local_capacity.maximum_load) allowed=" *
                    "$(maximum_nearest_terminal_load_for_coverage_stop) " *
                    "empty=$(local_capacity.empty_terminals) overloaded=" *
                    "$(local_capacity.overloaded_terminals) excess=" *
                    "$(local_capacity.overload_excess_targets)")
            elseif coverage_goal_reached
                stop_reason = "branch_cap_reached_with_coverage"
                println("[growth] STOP: requested branch cap reached with coverage goal satisfied p95=$(round(current_p95; digits=5)) cm")
            else
                stop_reason = "branch_cap_reached_before_coverage"
                println("[growth] STOP: branch cap reached before coverage goal p95=$(round(current_p95; digits=5)) cm")
            end
            should_stop = true
        elseif !round_progress && !complete_search_failure_proven
            println("[growth] COMPLETENESS PASS: the bounded candidate set did " *
                    "not contain a feasible construction; evaluating every " *
                    "eligible frontier before declaring infeasibility")
        elseif all_saturated && !coverage_goal_reached
            stop_reason = "all_trees_stalled"
            println("[growth] STOP: all trees failed the cumulative p95 progress criterion")
            should_stop = true
        elseif !round_progress
            stop_reason = coverage_goal_reached &&
                    current_predicted_terminal_count <
                        minimum_predicted_terminals_for_coverage_stop ?
                "no_branch_progress_before_terminal_capacity" :
                (coverage_goal_reached && terminal_capacity_audit_enabled &&
                 !local_capacity.ready ?
                    "no_branch_progress_before_local_terminal_capacity" :
                (coverage_goal_reached ?
                    "no_branch_progress_before_count" : "no_branch_progress"))
            println("[growth] STOP: no valid branch could be added " *
                (coverage_goal_reached &&
                 current_predicted_terminal_count <
                    minimum_predicted_terminals_for_coverage_stop ?
                    "before the minimum terminal-capacity count" :
                    (coverage_goal_reached && terminal_capacity_audit_enabled &&
                     !local_capacity.ready ?
                        "before the nearest-terminal capacity audit passed" :
                    (coverage_goal_reached ?
                        "before the requested branch count" :
                        "before coverage goal"))))
            should_stop = true
        elseif coverage_stalled && !coverage_goal_reached
            stop_reason = "global_p95_stalled"
            println("[growth] STOP: global p95 failed cumulative progress for $(stall_rounds) rounds; " *
                    "reference=$(round(stall_reference_p95; digits=5)) cm " *
                    "observed=$(round(stall_observed_improvement_cm; digits=6)) cm " *
                    "required=$(round(stall_required_improvement_cm; digits=6)) cm")
            should_stop = true
        end
        should_stop && flush(stdout)

        checkpoint_trigger = should_stop ? "stop" : "interval"
        if checkpoint_enabled &&
                (should_stop ||
                 (time() - last_checkpoint_at) >= checkpoint_interval)
            try
                checkpoint_path = _write_growth_checkpoint!(checkpoint_dir_str::String, trees;
                    round_num=round_num,
                    total_added=total_added,
                    branch_caps=branch_caps,
                    current_p95=current_p95,
                    current_max=current_max,
                    tree_best_p95=tree_best_p95,
                    tree_stall=tree_stall,
                    tree_saturated=tree_saturated,
                    stall_rounds=stall_rounds,
                    keep_last=checkpoint_keep,
                    diagnostics=(
                        trigger=checkpoint_trigger,
                        stop_reason=stop_reason,
                        coverage_goal_reached=coverage_goal_reached,
                        coverage_stop_ready=coverage_stop_ready,
                        unclaimed_targets=current_unclaimed,
                        predicted_terminal_count=
                            current_predicted_terminal_count,
                        minimum_predicted_terminals_for_coverage_stop=
                            minimum_predicted_terminals_for_coverage_stop,
                        maximum_nearest_terminal_load_for_coverage_stop=
                            maximum_nearest_terminal_load_for_coverage_stop,
                        nearest_terminal_load_minimum=
                            local_capacity.minimum_load,
                        nearest_terminal_load_maximum=
                            local_capacity.maximum_load,
                        nearest_terminal_empty_count=
                            local_capacity.empty_terminals,
                        nearest_terminal_overloaded_count=
                            local_capacity.overloaded_terminals,
                        nearest_terminal_overload_excess_targets=
                            local_capacity.overload_excess_targets,
                        nearest_terminal_capacity_ready=
                            local_capacity.ready,
                        nearest_terminal_capacity_backend=
                            local_capacity.backend,
                        nearest_terminal_capacity_cpu_confirmed=
                            local_capacity.cpu_confirmed,
                    ))
                println("[checkpoint] wrote $(checkpoint_path) round=$(round_num) " *
                    "added=$(sum(values(total_added))) " *
                    "trigger=$(checkpoint_trigger)")
                flush(stdout)
            catch err
                println(stderr, "[checkpoint-warning] failed at round $(round_num):")
                showerror(stderr, err)
                println(stderr)
                flush(stderr)
            finally
                last_checkpoint_at = time()
            end
        end

        should_stop && break
    end

    routing_totals = _growth_routing_counter_totals(routing_caches)
    collision_gpu_totals = (
        enabled_trees=count(state -> state.gpu_enabled, values(collision_states)),
        failed_trees=count(state -> state.gpu_failed, values(collision_states)),
        queries=sum(state.gpu_query_count for state in values(collision_states); init=Int64(0)),
        pairs=sum(state.gpu_pair_count for state in values(collision_states); init=Int64(0)),
        negative_pairs=sum(state.gpu_negative_pair_count for state in values(collision_states); init=Int64(0)),
        positive_pairs=sum(state.gpu_positive_pair_count for state in values(collision_states); init=Int64(0)),
        seconds=sum(state.gpu_nanoseconds for state in values(collision_states); init=Int64(0)) / 1.0e9,
        fallbacks=sum(state.gpu_fallback_count for state in values(collision_states); init=Int64(0)),
        source_cpu_calls=sum(state.source_cpu_calls for state in values(collision_states); init=Int64(0)),
        source_cpu_seconds=sum(state.source_cpu_nanoseconds for state in values(collision_states); init=Int64(0)) / 1.0e9,
        source_gpu_calls=sum(state.source_gpu_calls for state in values(collision_states); init=Int64(0)),
        source_gpu_seconds=sum(state.source_gpu_nanoseconds for state in values(collision_states); init=Int64(0)) / 1.0e9,
        source_gpu_certified_queries=sum(state.source_gpu_certified_queries for state in values(collision_states); init=Int64(0)),
        source_gpu_cpu_fallback_queries=sum(state.source_gpu_cpu_fallback_queries for state in values(collision_states); init=Int64(0)),
        source_gpu_trial_rejected_trees=count(
            state -> state.source_gpu_trial_rejected,
            values(collision_states)),
    )

    # Free GPU resources if used.
    if gpu_state !== nothing
        _gpu_free!(gpu_state)
    end
    for state in values(collision_states)
        if state.gpu_state !== nothing
            _gpu_free_growth_collision_state!(state.gpu_state)
            state.gpu_state = nothing
        end
    end

    # Fail closed before export if growth violated the rooted-tree or supplied
    # fixed-anatomy capacity contracts.
    for name in branch_names
        topology = assert_tree_topology!(trees[name])
        fixed_geometry = assert_fixed_segment_geometry_preserved!(
            trees[name], fixed_geometry_references[name])
        capacity = assert_fixed_segment_capacity!(trees[name];
            gamma=gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=murray_transition_diameter_cm)
        domain_audit = assert_growth_domain!(trees[name], domain;
            max_xcat_entry_gap_cm=max_anchor_gap_cm)
        println("[growth-audit] $(name) topology=valid max_children=$(topology.max_children) " *
                "fixed_geometry=preserved fixed_segments=$(fixed_geometry.current_fixed_segments) " *
                "fixed_capacity=valid max_utilization=$(round(capacity.max_utilization; digits=6)) " *
                "domain=valid fixed_entries=$(domain_audit.allowed_xcat_entries)")
    end

    # Final per-tree stats (THREADED distance computation)
    territories = Dict(name => Int[] for name in branch_names)
    for i in 1:coverage_point_count
        ti = owner[i]
        ti > 0 && push!(territories[branch_names[ti]], i)
    end

    stats = Dict{String, NamedTuple}()
    total_branch_cap = sum(values(branch_caps))
    territory_prior = territory_w_arr .^ 3
    territory_prior_sum = sum(territory_prior)
    stats["__global__"] = (
        terminals=sum(length(_branch_terminals(trees[name])) for name in branch_names),
        p50=current_p50,
        p95=current_p95,
        max=current_max,
        added=sum(values(total_added)),
        graph_components=graph_diag.components,
        graph_largest_component_nodes=graph_diag.largest_component_nodes,
        graph_largest_component_fraction=graph_diag.largest_component_fraction,
        graph_isolated_nodes=graph_diag.isolated_nodes,
        graph_edges=graph_diag.edges,
        unclaimed_targets=current_unclaimed,
        coverage_points=coverage_point_count,
        planned_frontier_points=planned_frontiers === nothing ? 0 :
            size(planned_frontiers, 1),
        planned_frontier_priority=planned_frontiers === nothing ? :none :
            planned_frontier_priority,
        planned_completion_anchor_search=planned_frontiers !== nothing &&
            planned_completion_anchor_search,
        planned_completion_ready_anchor_count=
            planned_completion_ready_anchor_count,
        unserved_planned_frontiers=planned_frontier_mask === nothing ? 0 :
            count(i -> planned_frontier_mask[i] && !planned_frontier_served[i],
                  eachindex(planned_frontier_served)),
        branch_cap_total=total_branch_cap,
        initial_branch_cap_total=branch_cap_budget,
        branch_cap_unfilled=sum(max(branch_caps[name] - total_added[name], 0) for name in branch_names),
        adaptive_branch_caps=adaptive_branch_caps,
        maintain_initial_territory_floor=maintain_initial_territory_floor,
        stop_reason=stop_reason,
        coverage_goal_reached=coverage_goal_reached,
        coverage_stop_ready=coverage_stop_ready,
        stop_on_coverage_goal=stop_on_coverage_goal,
        predicted_terminal_count=current_predicted_terminal_count,
        minimum_predicted_terminals_for_coverage_stop=
            minimum_predicted_terminals_for_coverage_stop,
        maximum_nearest_terminal_load_for_coverage_stop=
            maximum_nearest_terminal_load_for_coverage_stop,
        nearest_terminal_load_minimum=local_capacity.minimum_load,
        nearest_terminal_load_maximum=local_capacity.maximum_load,
        nearest_terminal_empty_count=local_capacity.empty_terminals,
        nearest_terminal_overloaded_count=
            local_capacity.overloaded_terminals,
        nearest_terminal_overload_excess_targets=
            local_capacity.overload_excess_targets,
        nearest_terminal_capacity_ready=local_capacity.ready,
        nearest_terminal_capacity_backend=local_capacity.backend,
        nearest_terminal_capacity_ambiguous_queries=
            local_capacity.ambiguous_queries,
        nearest_terminal_capacity_cpu_confirmed=
            local_capacity.cpu_confirmed,
        nearest_terminal_capacity_gpu_cpu_owner_mismatches=
            local_capacity.gpu_cpu_owner_mismatches,
        nearest_terminal_capacity_seconds=local_capacity.seconds,
        target_p95_distance_cm=target_p95_distance_cm,
        target_max_distance_cm=target_max_distance_cm,
        max_stall_rounds=max_stall_rounds,
        stall_warmup_rounds=stall_warmup_rounds,
        stall_min_improvement_cm=stall_min_improvement_cm,
        stall_min_gap_reduction_fraction=stall_min_gap_reduction_fraction,
        stall_reference_p95_cm=stall_reference_p95,
        stall_observed_improvement_cm=stall_observed_improvement_cm,
        stall_required_improvement_cm=stall_required_improvement_cm,
        stall_stopping_enabled=stall_stopping_enabled,
        newly_covered_frontiers_skipped=total_newly_covered_frontiers_skipped,
        construction_objective=construction_policy.objective,
        construction_anchor_candidate_count=
            construction_policy.anchor_candidate_count,
        construction_comparable_diameter_ratio=
            construction_policy.comparable_diameter_ratio,
        construction_comparable_length_ratio=
            construction_policy.comparable_length_ratio,
        construction_optimize_branchpoint=
            construction_policy.optimize_branchpoint,
        speculative_growth_batch_size=speculative_growth_batch_size,
        frontier_batch=frontier_batch,
        frontier_refinement_rounds=frontier_refinement_rounds,
        minimum_frontier_batch=minimum_frontier_batch,
        gpu_growth_conflict_screening=gpu_growth_conflict_screening,
        gpu_collision_offload=gpu_collision_offload,
        gpu_collision_min_pairs=gpu_collision_min_pairs,
        gpu_collision_enabled_trees=collision_gpu_totals.enabled_trees,
        gpu_collision_failed_trees=collision_gpu_totals.failed_trees,
        gpu_collision_queries=collision_gpu_totals.queries,
        gpu_collision_pairs=collision_gpu_totals.pairs,
        gpu_collision_negative_pairs=collision_gpu_totals.negative_pairs,
        gpu_collision_positive_pairs=collision_gpu_totals.positive_pairs,
        gpu_collision_seconds=collision_gpu_totals.seconds,
        gpu_collision_fallbacks=collision_gpu_totals.fallbacks,
        route_astar_calls=routing_totals.astar_calls,
        route_astar_seconds=routing_totals.astar_nanoseconds / 1.0e9,
        route_gpu_field_calls=routing_totals.gpu_route_field_calls,
        route_gpu_field_seconds=
            routing_totals.gpu_route_field_nanoseconds / 1.0e9,
        route_gpu_field_certified_calls=
            routing_totals.gpu_route_field_certified_calls,
        route_path_edges_checked=routing_totals.path_edges_checked,
        route_newly_blocked_edges=routing_totals.newly_blocked_edges,
        route_reroutes=routing_totals.reroutes,
        route_gpu_screen_calls=routing_totals.gpu_screen_calls,
        route_gpu_screen_pairs=routing_totals.gpu_screen_pairs,
        route_gpu_screen_seconds=routing_totals.gpu_screen_nanoseconds / 1.0e9,
        route_gpu_candidate_seconds=
            routing_totals.gpu_candidate_nanoseconds / 1.0e9,
        route_gpu_confirmed_edges=routing_totals.gpu_confirmed_edges,
        route_gpu_certified_edges=routing_totals.gpu_certified_edges,
        route_target_incident_prefetches=
            routing_totals.target_incident_prefetches,
        route_target_edges_prefetched=routing_totals.target_edges_prefetched,
        route_target_cutoffs=routing_totals.target_cutoffs,
        route_cpu_clearance_checks=routing_totals.cpu_clearance_checks,
        route_cpu_clearance_seconds=
            routing_totals.cpu_clearance_nanoseconds / 1.0e9,
        gpu_source_offload_mode=gpu_source_offload_mode,
        gpu_source_activation_seconds=gpu_source_activation_seconds,
        source_cpu_calls=collision_gpu_totals.source_cpu_calls,
        source_cpu_seconds=collision_gpu_totals.source_cpu_seconds,
        source_gpu_calls=collision_gpu_totals.source_gpu_calls,
        source_gpu_seconds=collision_gpu_totals.source_gpu_seconds,
        source_gpu_certified_queries=
            collision_gpu_totals.source_gpu_certified_queries,
        source_gpu_cpu_fallback_queries=
            collision_gpu_totals.source_gpu_cpu_fallback_queries,
        source_gpu_trial_rejected_trees=
            collision_gpu_totals.source_gpu_trial_rejected_trees,
        speculative_proposals_prepared=total_speculative_proposals_prepared,
        speculative_proposals_deferred=total_speculative_proposals_deferred,
        speculative_screen_seconds=total_speculative_screen_seconds,
        growth_prepare_seconds=total_growth_prepare_seconds,
        growth_commit_seconds=total_growth_commit_seconds,
        construction_anchor_candidates_evaluated=
            total_construction_anchor_candidates,
        construction_completion_anchor_candidates_evaluated=
            total_completion_anchor_candidates,
        construction_branchpoint_refinement_attempts=
            total_branchpoint_refinement_attempts,
        construction_branchpoint_refinements_selected=
            total_branchpoint_refinements_selected,
        construction_ranked_candidate_rejections=
            total_ranked_candidate_rejections,
        construction_ranked_fallback_commits=total_ranked_fallback_commits,
        murray_saturated_segments=sum(length(murray_saturated_segments[name])
            for name in branch_names),
        excluded_anchor_segments=sum(length(excluded_anchor_segments[name])
            for name in branch_names),
        accepted_paths=sum(values(total_accepted_paths)),
    )
    for (ti, name) in enumerate(branch_names)
        idxs = territories[name]
        println("[growth] $(name) finished added=$(total_added[name]) territory=$(length(idxs)) terminals=$(length(_branch_terminals(trees[name])))")
        flush(stdout)
        territory_points = length(idxs)
        stats[name] = (
            terminals=length(_branch_terminals(trees[name])),
            p50=last_tree_p50[ti],
            p95=last_tree_p95[ti],
            max=last_tree_max[ti],
            added=total_added[name],
            accepted_paths=total_accepted_paths[name],
            ranked_candidate_rejections=
                tree_ranked_candidate_rejections[name],
            ranked_fallback_commits=tree_ranked_fallback_commits[name],
            initial_territory_points=initial_owner_counts[ti],
            initial_territory_fraction=initial_owner_counts[ti] / coverage_point_count,
            territory_bootstrap_points=territory_bootstrap_added[ti],
            territory_floor_points=territory_floor_counts[ti],
            territory_floor_maintenance_points=territory_floor_maintenance_added[ti],
            territory_points=territory_points,
            territory_fraction=territory_points / coverage_point_count,
            initial_branch_cap=get(initial_branch_caps, name, 0),
            branch_cap=branch_caps[name],
            branch_cap_fraction=total_branch_cap > 0 ? branch_caps[name] / total_branch_cap : NaN,
            unused_branch_cap=max(branch_caps[name] - total_added[name], 0),
            tree_weight_raw=raw_weights[ti],
            tree_weight_normalized=norm_weights[ti],
            territory_weight_normalized=territory_w_arr[ti],
            territory_prior_fraction=territory_prior_sum > 0.0 ? territory_prior[ti] / territory_prior_sum : NaN,
            saturated=tree_saturated[name],
            stall_rounds=tree_stall[name],
            murray_saturated_segments=length(murray_saturated_segments[name]),
            excluded_anchor_segments=length(excluded_anchor_segments[name]),
        )
    end
    return graph, territories, stats
end

# ── Top-level run function ──

"""
    run_growth(config::OrganConfig; output_dir::String="output")

End-to-end growth pipeline:
1. Parse NRB surfaces
2. Build voxel shell domain from config
3. Build or seed vessel trees (based on config.growth_mode)
4. Run competitive growth
5. Export CSVs + viewer HTML
"""
function run_growth(config::OrganConfig; output_dir::String="output")
    mkpath(output_dir)

    println("[run_growth] parsing NRB: $(config.nrb_path)")
    flush(stdout)
    surfaces = parse_xcat_nrb(config.nrb_path)
    obj = xcat_object_dict(surfaces)

    println("[run_growth] building domain...")
    flush(stdout)
    outer_surface = obj[config.outer_surface]
    cavity_surface_list = [obj[name] for name in config.cavity_surfaces]
    domain = build_voxel_shell_domain_floodfill(outer_surface, cavity_surface_list;
        coordinate_scale=config.coordinate_scale,
        voxel_spacing_cm=config.voxel_spacing_cm,
        outer_samples=config.outer_samples,
        cavity_samples=config.cavity_samples,
        dilation_radius=config.dilation_radius,
        tube_cavity_max_distance_cm=config.tube_cavity_max_distance_cm,
        coarse_seed_cm=config.coarse_seed_cm)

    println("[run_growth] initializing vessel trees (mode=$(config.growth_mode))...")
    flush(stdout)
    growth_trees = Dict{String, GrowthTree}()

    if config.growth_mode == :continue_from_xcat
        all_vessel_surface_names = String[]
        !isempty(config.reference_surface) && push!(all_vessel_surface_names, config.reference_surface)
        for spec in config.vessel_trees
            append!(all_vessel_surface_names, spec.surface_names)
        end
        unique!(all_vessel_surface_names)
        vessel_surfaces = [obj[name] for name in all_vessel_surface_names if haskey(obj, name)]
        centerlines = [xcat_centerline_from_surface(s) for s in vessel_surfaces]
        xcat_trees = build_vessel_trees(centerlines, config)
        for spec in config.vessel_trees
            haskey(xcat_trees, spec.name) || continue
            growth_trees[spec.name] = growth_tree_from_xcat(spec.name, xcat_trees[spec.name];
                terminal_diameter_cm=config.terminal_diameter_cm,
                root_diameter_cm=spec.root_capacity_diameter_cm > 0.0 ? spec.root_capacity_diameter_cm : nothing,
                root_capacity_diameter_mode=spec.root_capacity_diameter_mode)
        end
    elseif config.growth_mode == :seed_point
        for spec in config.vessel_trees
            haskey(config.seed_points, spec.name) && (growth_trees[spec.name] = growth_tree_from_seed(spec.name, config.seed_points[spec.name];
                terminal_diameter_cm=config.terminal_diameter_cm))
        end
    else
        error("Unknown growth mode: $(config.growth_mode)")
    end
    isempty(growth_trees) && error("No vessel trees were initialized. Check config.")

    config.coverage_stride > 0 || error("coverage_stride must be positive")
    config.graph_stride >= 0 || error(
        "graph_stride must be nonnegative; use 0 for the full legal-voxel route graph")
    coverage_block = config.coverage_stride
    route_block = config.graph_stride <= 0 ? 1 : config.graph_stride
    coverage_points = coverage_target_points_blockwise(domain; block_size=coverage_block)
    coverage_block == 1 || @warn(
        "coverage_stride > 1 is a blockwise quadrature approximation; narrow tissue may be underrepresented in coverage statistics",
        coverage_stride=coverage_block)
    if route_block != 1
        @warn "run_growth route-graph block sampling is not topology preserving; using every legal voxel center" requested_graph_stride=route_block
    end
    graph_points = voxel_mask_points(domain)
    graph_points = _jitter_points_in_domain(graph_points, domain;
        max_jitter_cm=config.graph_jitter_cm,
        rng=Random.MersenneTwister(config.graph_jitter_seed))
    println("[run_growth] coverage=$(size(coverage_points,1)) graph=$(size(graph_points,1)) points")
    flush(stdout)

    build = config.construction
    construction_policy = ConstructionPolicy(
        objective=build.objective,
        anchor_candidate_count=build.anchor_candidate_count,
        comparable_diameter_ratio=build.comparable_diameter_ratio,
        comparable_length_ratio=build.comparable_length_ratio,
        optimize_branchpoint=build.optimize_branchpoint)
    use_gpu = build.gpu_mode === :auto ? gpu_available() :
        build.gpu_mode === :required
    graph, territories, stats = grow_trees_mcp!(growth_trees, domain;
        coverage_points_cm=coverage_points, graph_points_cm=graph_points,
        effective_supply_radius_cm=config.effective_supply_radius_cm,
        capillary_diameter_cm=config.capillary_diameter_cm,
        max_new_branches_per_tree=config.max_new_branches_per_tree,
        graph_neighbors=config.graph_neighbors,
        min_frontier_separation_cm=config.min_frontier_separation_cm,
        max_path_nodes=config.max_path_nodes,
        frontier_batch=config.frontier_batch,
        frontier_refinement_rounds=build.frontier_refinement_rounds,
        minimum_frontier_batch=build.minimum_frontier_batch,
        construction_policy=construction_policy,
        gamma=config.murray_gamma,
        proximal_gamma=config.proximal_murray_gamma,
        murray_transition_diameter_cm=config.murray_transition_diameter_cm,
        smooth_passes=config.smooth_passes,
        spline_density=config.spline_density,
        max_segment_length_cm=config.max_segment_length_cm,
        target_p95_distance_cm=config.target_p95_distance_cm,
        target_max_distance_cm=config.target_max_distance_cm,
        max_stall_rounds=config.max_stall_rounds,
        stall_warmup_rounds=config.stall_warmup_rounds,
        hydraulic_cost_weight=config.hydraulic_cost_weight,
        hydraulic_rank_candidate_factor=config.hydraulic_rank_candidate_factor,
        hydraulic_reference_length_cm=config.hydraulic_reference_length_cm,
        hydraulic_existing_path_weight=config.hydraulic_existing_path_weight,
        min_hydraulic_score_cm=config.min_hydraulic_score_cm,
        max_new_branch_resistance_rel=config.max_new_branch_resistance_rel,
        max_terminal_path_resistance_rel=config.max_terminal_path_resistance_rel,
        blood_viscosity_poise=config.blood_viscosity_poise,
        min_initial_territory_fraction=config.min_initial_territory_fraction,
        max_initial_territory_points_per_tree=config.max_initial_territory_points_per_tree,
        maintain_initial_territory_floor=config.maintain_initial_territory_floor,
        turn_penalty=config.turn_penalty,
        route_shell_balance_weight=config.route_shell_balance_weight,
        anchor_split_range=config.anchor_split_range,
        terminal_bifurcation_split_fraction=config.terminal_bifurcation_split_fraction,
        use_gpu=use_gpu,
        speculative_growth_batch_size=build.speculative_batch_size,
        gpu_growth_conflict_screening=build.gpu_conflict_screening,
        gpu_collision_offload=build.gpu_collision_offload,
        gpu_collision_min_pairs=build.gpu_collision_min_pairs,
        gpu_source_offload_mode=build.gpu_source_offload_mode,
        gpu_source_activation_seconds=build.gpu_source_activation_seconds,
        use_indexed_anchor=build.use_indexed_anchor,
        use_astar_routing=build.use_astar_routing,
        snap_terminal_to_target=build.snap_terminal_to_target,
        max_terminal_snap_cm=build.max_terminal_snap_cm,
        max_anchor_gap_cm=build.max_anchor_gap_cm,
        frontier_candidate_factor=build.frontier_candidate_factor,
        precompute_target_graph_indices=build.precompute_target_graph_indices,
        min_graph_largest_component_fraction=
            build.min_graph_largest_component_fraction,
        max_unclaimed_target_fraction=build.max_unclaimed_target_fraction,
        graph_jitter_cm=0.0,
        graph_jitter_seed=config.graph_jitter_seed)  # jitter already applied above from config

    println("[run_growth] exporting CSVs...")
    flush(stdout)
    color_map = Dict(spec.name => spec.color for spec in config.vessel_trees)
    for (name, tree) in growth_trees
        write_growth_csv(joinpath(output_dir, lowercase(name) * "_grown_segments.csv"), name, tree)
    end

    html_path = joinpath(output_dir, "index.html")
    growth_viewer_html(html_path, domain, growth_trees, stats, color_map)
    println("[run_growth] done. Viewer: $(html_path)")
    flush(stdout)

    return (html_path=html_path, domain=domain, coverage_points=coverage_points,
            trees=growth_trees, territories=territories, stats=stats)
end
