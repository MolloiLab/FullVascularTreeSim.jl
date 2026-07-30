#!/usr/bin/env julia

using Serialization
using Statistics
using LinearAlgebra
using VascularTreeSim

const VTS = VascularTreeSim

function overlap_after_stable_fixed_xcat_rebase(
        first::VTS._PlannedRootCandidate,
        second::VTS._PlannedRootCandidate;
        relative_tolerance::Float64=1.0e-9)
    shared_mutable_anchor = VTS._growth_proposals_share_mutable_anchor(
        first.anchor, second.anchor)
    shared_fixed_segment =
        first.anchor.segment != 0 &&
        first.anchor.segment == second.anchor.segment &&
        first.anchor.segment in first.fixed_ancestor_segments &&
        second.anchor.segment in second.fixed_ancestor_segments
    if shared_mutable_anchor && !shared_fixed_segment
        return true
    end
    if shared_fixed_segment && norm(first.anchor.point - second.anchor.point) <=
            VTS.DEGENERATE_SEGMENT_LENGTH_CM
        return true
    end

    first_positions = VTS._growth_proposal_positions(
        first.anchor, first.path_points)
    second_positions = VTS._growth_proposal_positions(
        second.anchor, second.path_points)
    clearance_cm = (first.radius_cm + second.radius_cm) *
        (1.0 - relative_tolerance)
    first_lo, first_hi = VTS._growth_proposal_aabb(
        first.anchor, first.path_points, first.radius_cm)
    second_lo, second_hi = VTS._growth_proposal_aabb(
        second.anchor, second.path_points, second.radius_cm)
    any(first_hi[axis] < second_lo[axis] ||
        second_hi[axis] < first_lo[axis] for axis in 1:3) && return false
    @inbounds for first_edge in 1:(length(first_positions) - 1)
        first_a = first_positions[first_edge]
        first_b = first_positions[first_edge + 1]
        for second_edge in 1:(length(second_positions) - 1)
            second_a = second_positions[second_edge]
            second_b = second_positions[second_edge + 1]
            VTS._growth_segment_aabbs_may_collide(
                first_a, first_b, second_a, second_b,
                clearance_cm) || continue
            VTS._distance_segment_segment_cm(
                first_a, first_b, second_a, second_b) <
                    clearance_cm && return true
        end
    end
    return false
end

function select_with_precomputed_conflicts(candidate_groups, conflicts::BitMatrix)
    for candidates in candidate_groups
        sort!(candidates; by=candidate ->
            (candidate.objective, candidate.serial))
    end
    group_order = sort(collect(eachindex(candidate_groups)); by=group -> (
        -sum(count(@view conflicts[candidate.serial, :])
             for candidate in candidate_groups[group]; init=0),
        group))
    lower_bound = zeros(Float64, length(group_order) + 1)
    for position in reverse(eachindex(group_order))
        lower_bound[position] = lower_bound[position + 1] +
            first(candidate_groups[group_order[position]]).objective
    end
    selected_serials = zeros(Int, length(candidate_groups))
    best_serials = zeros(Int, length(candidate_groups))
    best_objective = Ref(Inf)
    function search(position::Int, objective::Float64)
        objective + lower_bound[position] >=
            best_objective[] * (1.0 - 1.0e-14) && return
        if position > length(group_order)
            best_objective[] = objective
            best_serials .= selected_serials
            return
        end
        group = group_order[position]
        for candidate in candidate_groups[group]
            next_objective = objective + candidate.objective
            next_objective + lower_bound[position + 1] >=
                best_objective[] * (1.0 - 1.0e-14) && break
            any(serial != 0 && conflicts[candidate.serial, serial]
                for serial in selected_serials) && continue
            selected_serials[group] = candidate.serial
            search(position + 1, next_objective)
            selected_serials[group] = 0
        end
    end
    search(1, 0.0)
    return all(!=(0), best_serials) ? best_serials : nothing
end

function usage()
    error("usage: julia --project=. scripts/diagnose_root_assignment_checkpoint.jl CHECKPOINT_DIR")
end

function main()
length(ARGS) == 1 || usage()
checkpoint_dir = abspath(ARGS[1])
isdir(checkpoint_dir) || error("checkpoint directory does not exist: $(checkpoint_dir)")

filenames = sort(filter(readdir(checkpoint_dir)) do name
    startswith(name, "hierarchy_root_territory_") && endswith(name, ".jls")
end)
isempty(filenames) && error("no root-territory shards found in $(checkpoint_dir)")

plans = NamedTuple[]
candidate_groups = Vector{Vector{VTS._PlannedRootCandidate}}()
territory_indices = Int[]
for filename in filenames
    path = joinpath(checkpoint_dir, filename)
    payload = open(deserialize, path)
    get(payload, "schema_version", 0) == 1 || error(
        "unsupported shard schema in $(filename)")
    get(payload, "checkpoint_scope", "") ==
        "exact_planned_root_territory" || error(
            "unexpected checkpoint scope in $(filename)")
    shard_plans = payload["root_plans"]
    shard_groups = payload["candidate_groups"]
    length(shard_plans) == length(shard_groups) || error(
        "plan/group mismatch in $(filename)")
    append!(plans, shard_plans)
    append!(candidate_groups, shard_groups)
    append!(territory_indices,
        fill(Int(payload["territory_index"]), length(shard_plans)))
end

length(plans) == length(candidate_groups) || error(
    "flattened plan/group counts do not match")
VTS._reserial_planned_root_candidate_groups!(candidate_groups)

site_counts = length.(getproperty.(plans, :site_indices))
candidate_counts = length.(candidate_groups)
all(!isempty, candidate_groups) || error("a root candidate group is empty")

println("[root-assignment-diagnostic]")
println("checkpoint_dir=$(checkpoint_dir)")
println("territory_shards=$(length(filenames))")
println("root_groups=$(length(plans))")
println("prescribed_sites=$(sum(site_counts))")
println("singleton_groups=$(count(==(1), site_counts))")
println("nonsingleton_groups=$(count(>(1), site_counts))")
println("candidate_total=$(sum(candidate_counts))")
println("candidate_count_min=$(minimum(candidate_counts))")
println("candidate_count_median=$(median(candidate_counts))")
println("candidate_count_max=$(maximum(candidate_counts))")

group_count = length(candidate_groups)
forced_neighbors = [Int[] for _ in 1:group_count]
feasible_pair_counts = zeros(Int, group_count)
candidate_conflict_degrees = [zeros(Int, length(group))
                              for group in candidate_groups]
pair_tests = 0
candidate_pair_tests = 0
forced_pair_count = 0
stable_rebase_conflicts = falses(sum(candidate_counts), sum(candidate_counts))
stable_rebase_forced_pair_count = 0
stable_rebase_groups_with_forced_incompatibility = falses(group_count)

for first_group in 1:(group_count - 1)
    first_candidates = candidate_groups[first_group]
    for second_group in (first_group + 1):group_count
        pair_tests += 1
        second_candidates = candidate_groups[second_group]
        feasible = false
        stable_rebase_feasible = false
        local_conflicts = falses(length(first_candidates), length(second_candidates))
        for first_position in eachindex(first_candidates)
            for second_position in eachindex(second_candidates)
                candidate_pair_tests += 1
                conflict = VTS._planned_root_candidates_overlap(
                    first_candidates[first_position],
                    second_candidates[second_position])
                local_conflicts[first_position, second_position] = conflict
                feasible |= !conflict
                stable_conflict = overlap_after_stable_fixed_xcat_rebase(
                    first_candidates[first_position],
                    second_candidates[second_position])
                first_serial = first_candidates[first_position].serial
                second_serial = second_candidates[second_position].serial
                stable_rebase_conflicts[first_serial, second_serial] =
                    stable_conflict
                stable_rebase_conflicts[second_serial, first_serial] =
                    stable_conflict
                stable_rebase_feasible |= !stable_conflict
            end
        end
        if feasible
            feasible_pair_counts[first_group] += 1
            feasible_pair_counts[second_group] += 1
        else
            forced_pair_count += 1
            push!(forced_neighbors[first_group], second_group)
            push!(forced_neighbors[second_group], first_group)
        end
        if !stable_rebase_feasible
            stable_rebase_forced_pair_count += 1
            stable_rebase_groups_with_forced_incompatibility[first_group] = true
            stable_rebase_groups_with_forced_incompatibility[second_group] = true
        end
        for first_position in eachindex(first_candidates)
            candidate_conflict_degrees[first_group][first_position] +=
                count(@view local_conflicts[first_position, :])
        end
        for second_position in eachindex(second_candidates)
            candidate_conflict_degrees[second_group][second_position] +=
                count(@view local_conflicts[:, second_position])
        end
    end
end

println("group_pair_tests=$(pair_tests)")
println("candidate_pair_tests=$(candidate_pair_tests)")
println("universally_incompatible_group_pairs=$(forced_pair_count)")
println("groups_with_forced_incompatibility=$(count(!isempty, forced_neighbors))")
println("stable_fixed_xcat_rebase_universally_incompatible_group_pairs=" *
        "$(stable_rebase_forced_pair_count)")
println("stable_fixed_xcat_rebase_groups_with_forced_incompatibility=" *
        "$(count(stable_rebase_groups_with_forced_incompatibility))")

ranked = sort(collect(1:group_count); by=index -> (
    -length(forced_neighbors[index]),
    -site_counts[index],
    plans[index].source_id,
    minimum(plans[index].site_indices)))
println("[highest_forced_incompatibility]")
for group in first(ranked, min(length(ranked), 25))
    isempty(forced_neighbors[group]) && break
    degrees = candidate_conflict_degrees[group]
    println(
        "group=$(group) territory=$(territory_indices[group]) " *
        "source=$(plans[group].source_id) sites=$(plans[group].site_indices) " *
        "candidates=$(candidate_counts[group]) " *
        "forced_neighbors=$(forced_neighbors[group]) " *
        "candidate_conflict_degree_min=$(minimum(degrees)) " *
        "candidate_conflict_degree_max=$(maximum(degrees))")
end

# Connected components of the universally-incompatible group graph are useful
# minimal witnesses: every edge in this graph proves that the two current
# candidate pools cannot coexist, independent of choices in other groups.
seen = falses(group_count)
components = Vector{Vector{Int}}()
for start in 1:group_count
    seen[start] && continue
    isempty(forced_neighbors[start]) && continue
    component = Int[]
    queue = [start]
    seen[start] = true
    head = 1
    while head <= length(queue)
        node = queue[head]
        head += 1
        push!(component, node)
        for neighbor in forced_neighbors[node]
            seen[neighbor] && continue
            seen[neighbor] = true
            push!(queue, neighbor)
        end
    end
    sort!(component)
    push!(components, component)
end
sort!(components; by=component -> (-length(component), first(component)))
println("forced_incompatibility_components=$(length(components))")
for (index, component) in enumerate(first(components, min(length(components), 10)))
    println("component_$(index)=$(component)")
end

selector_seconds = @elapsed selected = VTS._select_compatible_planned_roots(
    candidate_groups; return_nothing_on_infeasible=true)
println("initial_candidate_pool_feasible=$(selected !== nothing)")
println("exact_selector_seconds=$(selector_seconds)")

stable_selector_seconds = @elapsed stable_selection =
    select_with_precomputed_conflicts(
        candidate_groups, stable_rebase_conflicts)
println("stable_fixed_xcat_rebase_candidate_pool_feasible=" *
        "$(stable_selection !== nothing)")
println("stable_fixed_xcat_rebase_selector_seconds=$(stable_selector_seconds)")
end

main()
