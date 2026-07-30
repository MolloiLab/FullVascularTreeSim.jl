#!/usr/bin/env julia

using LinearAlgebra
using VascularTreeSim

const VTS = VascularTreeSim
include(joinpath(@__DIR__, "diagnose_root_portal_congestion.jl"))

length(ARGS) == 1 || error(
    "usage: julia --project=. scripts/benchmark_root_assignment_shards.jl " *
    "CHECKPOINT_DIR")

_, candidate_groups, _ = load_root_shards(abspath(only(ARGS)))
for candidates in candidate_groups
    sort!(candidates; by=candidate ->
        (candidate.objective, candidate.serial))
end
conflict_graph = VTS._planned_root_candidate_conflict_graph(
    candidate_groups;
    use_gpu=false,
    allow_shared_fixed_xcat_rebase=true)
exact_objective = VTS._planned_exact_root_objective_units(conflict_graph)
active = trues(length(conflict_graph.candidates))
reduction = VTS._planned_reduce_root_candidates!(
    active, conflict_graph, exact_objective.units)
reduction.valid || error("root candidate reduction proved infeasibility")
group_adjacency = VTS._planned_active_root_group_adjacency(
    conflict_graph, active)
components = VTS._planned_root_group_components(group_adjacency)

function first_feasible_component!(
        selected_ids::Vector{Int}, component::Vector{Int},
        conflict_graph, active::BitVector)
    group_count = length(conflict_graph.candidate_ids_by_group)
    candidate_count = length(conflict_graph.candidates)
    assigned = falses(group_count)
    blocked_count = zeros(Int, candidate_count)
    available_count = zeros(Int, group_count)
    constraint_weight = zeros(Int, group_count)
    for group in component
        for candidate_id in conflict_graph.candidate_ids_by_group[group]
            active[candidate_id] || continue
            available_count[group] += 1
            for neighbor in conflict_graph.adjacency[candidate_id]
                active[neighbor] && (constraint_weight[group] += 1)
            end
        end
    end
    search_nodes = Ref(0)
    function search(depth::Int)
        search_nodes[] += 1
        depth > length(component) && return true
        group = 0
        best_available = typemax(Int)
        best_weight = typemin(Int)
        for possible_group in component
            assigned[possible_group] && continue
            available = available_count[possible_group]
            weight = constraint_weight[possible_group]
            if group == 0 || available < best_available ||
                    (available == best_available && weight > best_weight) ||
                    (available == best_available && weight == best_weight &&
                     possible_group < group)
                group = possible_group
                best_available = available
                best_weight = weight
            end
        end
        for candidate_id in conflict_graph.candidate_ids_by_group[group]
            active[candidate_id] || continue
            blocked_count[candidate_id] == 0 || continue
            selected_ids[group] = candidate_id
            assigned[group] = true
            forward_ok = true
            for neighbor in conflict_graph.adjacency[candidate_id]
                active[neighbor] || continue
                neighbor_group = conflict_graph.candidate_group[neighbor]
                if blocked_count[neighbor] == 0
                    available_count[neighbor_group] -= 1
                    !assigned[neighbor_group] &&
                        available_count[neighbor_group] == 0 &&
                        (forward_ok = false)
                end
                blocked_count[neighbor] += 1
            end
            found = forward_ok && search(depth + 1)
            for neighbor in conflict_graph.adjacency[candidate_id]
                active[neighbor] || continue
                blocked_count[neighbor] -= 1
                blocked_count[neighbor] == 0 &&
                    (available_count[
                        conflict_graph.candidate_group[neighbor]] += 1)
            end
            assigned[group] = false
            found && return true
            selected_ids[group] = 0
        end
        return false
    end
    return (valid=search(1), search_nodes=search_nodes[])
end

selected_ids = zeros(Int, length(candidate_groups))
search_nodes = Ref(0)
elapsed_seconds = @elapsed for component in components
    result = first_feasible_component!(
        selected_ids, component, conflict_graph, active)
    result.valid || error("no feasible first assignment in component")
    search_nodes[] += result.search_nodes
end

function improve_feasible_assignment!(
        selected_ids::Vector{Int}, conflict_graph, active::BitVector,
        objective_units)
    selected = falses(length(conflict_graph.candidates))
    for candidate_id in selected_ids
        selected[candidate_id] = true
    end
    compatible_with_selected(candidate_id::Int) = all(
        neighbor -> !selected[neighbor],
        conflict_graph.adjacency[candidate_id])

    single_switches = 0
    changed = true
    while changed
        changed = false
        for group in eachindex(selected_ids)
            current = selected_ids[group]
            selected[current] = false
            replacement = current
            for candidate_id in conflict_graph.candidate_ids_by_group[group]
                active[candidate_id] || continue
                objective_units[candidate_id] < objective_units[replacement] ||
                    continue
                compatible_with_selected(candidate_id) || continue
                replacement = candidate_id
            end
            selected_ids[group] = replacement
            selected[replacement] = true
            if replacement != current
                single_switches += 1
                changed = true
            end
        end
    end

    pair_switches = 0
    changed = true
    while changed
        changed = false
        for first_group in eachindex(selected_ids)
            for second_group in group_adjacency[first_group]
                second_group > first_group || continue
                first_current = selected_ids[first_group]
                second_current = selected_ids[second_group]
                current_sum = objective_units[first_current] +
                    objective_units[second_current]
                selected[first_current] = false
                selected[second_current] = false
                best_first = first_current
                best_second = second_current
                best_sum = current_sum
                for first_id in conflict_graph.candidate_ids_by_group[
                        first_group]
                    active[first_id] || continue
                    compatible_with_selected(first_id) || continue
                    objective_units[first_id] < best_sum || continue
                    for second_id in conflict_graph.candidate_ids_by_group[
                            second_group]
                        active[second_id] || continue
                        trial_sum = objective_units[first_id] +
                            objective_units[second_id]
                        trial_sum < best_sum || continue
                        second_id in conflict_graph.adjacency[first_id] &&
                            continue
                        compatible_with_selected(second_id) || continue
                        best_first = first_id
                        best_second = second_id
                        best_sum = trial_sum
                    end
                end
                selected_ids[first_group] = best_first
                selected_ids[second_group] = best_second
                selected[best_first] = true
                selected[best_second] = true
                if best_sum < current_sum
                    pair_switches += 1
                    changed = true
                end
            end
        end
    end
    return (single_switches=single_switches,
        pair_switches=pair_switches)
end

first_feasible_ids = copy(selected_ids)
improvement_seconds = @elapsed improvement = improve_feasible_assignment!(
    selected_ids, conflict_graph, active, exact_objective.units)

T = eltype(exact_objective.units)
floor_units = Ref(zero(T))
first_feasible_units = Ref(zero(T))
selected_units = Ref(zero(T))
first_feasible_objective = Ref(0.0)
selected_objective = Ref(0.0)
selected_ingress_length_cm = Ref(0.0)
floor_objective = Ref(0.0)
floor_ingress_length_cm = Ref(0.0)
floor_candidate_ids = zeros(Int, length(candidate_groups))
replacement_delta_units = fill(zero(T), length(candidate_groups))
for group in eachindex(candidate_groups)
    active_ids = [candidate_id for candidate_id in
                  conflict_graph.candidate_ids_by_group[group]
                  if active[candidate_id]]
    isempty(active_ids) && error("active group is empty")
    floor_id = first(active_ids)
    floor_candidate_ids[group] = floor_id
    replacement_delta_units[group] = length(active_ids) == 1 ? zero(T) :
        exact_objective.units[active_ids[2]] -
        exact_objective.units[floor_id]
    floor_units[] += exact_objective.units[floor_id]
    first_feasible_units[] += exact_objective.units[
        first_feasible_ids[group]]
    selected_units[] += exact_objective.units[selected_ids[group]]
    first_feasible_objective[] +=
        conflict_graph.candidates[first_feasible_ids[group]].objective
    selected_candidate = conflict_graph.candidates[selected_ids[group]]
    floor_candidate = conflict_graph.candidates[floor_id]
    selected_objective[] += selected_candidate.objective
    floor_objective[] += floor_candidate.objective
    selected_ingress_length_cm[] += norm(
        only(selected_candidate.path_points) - selected_candidate.anchor.point)
    floor_ingress_length_cm[] += norm(
        only(floor_candidate.path_points) - floor_candidate.anchor.point)
end
gap_units = selected_units[] - floor_units[]
gap_fraction = BigFloat(gap_units) / BigFloat(floor_units[])
first_gap_fraction = BigFloat(
    first_feasible_units[] - floor_units[]) / BigFloat(floor_units[])

baseline_conflicts = Tuple{T, Int, Int}[]
for first_group in 1:(length(candidate_groups) - 1)
    first_id = floor_candidate_ids[first_group]
    for second_group in (first_group + 1):length(candidate_groups)
        second_id = floor_candidate_ids[second_group]
        second_id in conflict_graph.adjacency[first_id] || continue
        push!(baseline_conflicts, (
            min(replacement_delta_units[first_group],
                replacement_delta_units[second_group]),
            first_group, second_group))
    end
end
sort!(baseline_conflicts; by=edge ->
    (edge[1], -edge[2], -edge[3]), rev=true)
matched_groups = falses(length(candidate_groups))
matching_penalty_units = Ref(zero(T))
matching_edges = Ref(0)
for (penalty, first_group, second_group) in baseline_conflicts
    matched_groups[first_group] && continue
    matched_groups[second_group] && continue
    matched_groups[first_group] = true
    matched_groups[second_group] = true
    matching_penalty_units[] += penalty
    matching_edges[] += 1
end
matching_bound_units = floor_units[] + matching_penalty_units[]
matching_gap_fraction = BigFloat(
    selected_units[] - matching_bound_units) /
    BigFloat(matching_bound_units)

pair_penalty_edges = Tuple{T, Int, Int}[]
for (_, first_group, second_group) in baseline_conflicts
    pair_minimum = typemax(T)
    for first_id in conflict_graph.candidate_ids_by_group[first_group]
        active[first_id] || continue
        for second_id in conflict_graph.candidate_ids_by_group[second_group]
            active[second_id] || continue
            second_id in conflict_graph.adjacency[first_id] && continue
            pair_sum = exact_objective.units[first_id] +
                exact_objective.units[second_id]
            pair_sum < pair_minimum && (pair_minimum = pair_sum)
        end
    end
    pair_minimum != typemax(T) || error("active group pair is infeasible")
    pair_penalty = pair_minimum -
        exact_objective.units[floor_candidate_ids[first_group]] -
        exact_objective.units[floor_candidate_ids[second_group]]
    push!(pair_penalty_edges,
        (pair_penalty, first_group, second_group))
end
sort!(pair_penalty_edges; by=edge ->
    (edge[1], -edge[2], -edge[3]), rev=true)
pair_matched = falses(length(candidate_groups))
pair_matching_penalty = Ref(zero(T))
pair_matching_edges = Ref(0)
for (penalty, first_group, second_group) in pair_penalty_edges
    pair_matched[first_group] && continue
    pair_matched[second_group] && continue
    pair_matched[first_group] = true
    pair_matched[second_group] = true
    pair_matching_penalty[] += penalty
    pair_matching_edges[] += 1
end
pair_matching_bound = floor_units[] + pair_matching_penalty[]

function greedy_fractional_matching_penalty(
        ordered_edges, replacement_delta_units)
    residual = copy(replacement_delta_units)
    penalty = zero(eltype(replacement_delta_units))
    used_edges = 0
    for (_, first_group, second_group) in ordered_edges
        allocation = min(residual[first_group], residual[second_group])
        iszero(allocation) && continue
        penalty += allocation
        residual[first_group] -= allocation
        residual[second_group] -= allocation
        used_edges += 1
    end
    return (penalty=penalty, used_edges=used_edges)
end

descending_dual = greedy_fractional_matching_penalty(
    baseline_conflicts, replacement_delta_units)
ascending_edges = sort(copy(baseline_conflicts); by=edge ->
    (edge[1], edge[2], edge[3]))
ascending_dual = greedy_fractional_matching_penalty(
    ascending_edges, replacement_delta_units)
dual_penalty_units = max(descending_dual.penalty, ascending_dual.penalty)
dual_bound_units = floor_units[] + dual_penalty_units
dual_gap_fraction = BigFloat(selected_units[] - dual_bound_units) /
    BigFloat(dual_bound_units)

println("[root-assignment-first-feasible-benchmark]")
println("territories=$(length(candidate_groups))")
println("candidates=$(length(conflict_graph.candidates))")
println("active_candidates=$(count(active))")
println("components=$(length(components))")
println("largest_component_groups=$(maximum(length, components; init=0))")
println("search_nodes=$(search_nodes[])")
println("elapsed_seconds=$(elapsed_seconds)")
println("exact_objective_backend=$(exact_objective.backend)")
println("unconstrained_floor_units=$(floor_units[])")
println("first_feasible_units=$(first_feasible_units[])")
println("first_feasible_gap_ppm=$(1.0e6 * first_gap_fraction)")
println("improvement_seconds=$(improvement_seconds)")
println("single_switches=$(improvement.single_switches)")
println("pair_switches=$(improvement.pair_switches)")
println("improved_feasible_units=$(selected_units[])")
println("first_feasible_objective=$(first_feasible_objective[])")
println("improved_feasible_objective=$(selected_objective[])")
println("unconstrained_floor_objective=$(floor_objective[])")
println("improved_ingress_length_cm=$(selected_ingress_length_cm[])")
println("unconstrained_floor_ingress_length_cm=$(floor_ingress_length_cm[])")
println("baseline_conflict_edges=$(length(baseline_conflicts))")
println("matching_edges=$(matching_edges[])")
println("matching_penalty_units=$(matching_penalty_units[])")
println("matching_lower_bound_units=$(matching_bound_units)")
println("improved_matching_gap_ppm=" *
    "$(1.0e6 * matching_gap_fraction)")
println("pair_matching_edges=$(pair_matching_edges[])")
println("pair_matching_penalty_units=$(pair_matching_penalty[])")
println("pair_matching_lower_bound_units=$(pair_matching_bound)")
println("dual_descending_penalty_units=$(descending_dual.penalty)")
println("dual_ascending_penalty_units=$(ascending_dual.penalty)")
println("dual_lower_bound_units=$(dual_bound_units)")
println("improved_dual_gap_ppm=$(1.0e6 * dual_gap_fraction)")
println("gap_units=$(gap_units)")
println("gap_fraction=$(gap_fraction)")
println("gap_ppm=$(1.0e6 * gap_fraction)")

"""Benchmark an admissible dynamic fractional-matching lower bound."""
function solve_component_dynamic_bound!(
        seed_ids::Vector{Int}, component::Vector{Int}, conflict_graph,
        active::BitVector, objective_units; maximum_seconds::Float64=30.0)
    group_count = length(conflict_graph.candidate_ids_by_group)
    candidate_count = length(conflict_graph.candidates)
    assigned = falses(group_count)
    blocked_count = zeros(Int, candidate_count)
    available_count = zeros(Int, group_count)
    constraint_weight = zeros(Int, group_count)
    baseline_id = zeros(Int, group_count)
    residual = fill(zero(eltype(objective_units)), group_count)
    for group in component
        for candidate_id in conflict_graph.candidate_ids_by_group[group]
            active[candidate_id] || continue
            available_count[group] += 1
            for neighbor in conflict_graph.adjacency[candidate_id]
                active[neighbor] && (constraint_weight[group] += 1)
            end
        end
    end
    working_ids = zeros(Int, group_count)
    best_ids = copy(seed_ids)
    best_objective = Ref(sum(objective_units[seed_ids[group]]
        for group in component; init=zero(eltype(objective_units))))
    nodes = Ref(0)
    objective_prunes = Ref(0)
    timed_out = Ref(false)
    start_ns = time_ns()

    function lower_bound()
        total = zero(eltype(objective_units))
        for group in component
            if assigned[group]
                total += objective_units[working_ids[group]]
                baseline_id[group] = 0
                residual[group] = zero(eltype(objective_units))
                continue
            end
            first_id = 0
            second_id = 0
            for candidate_id in conflict_graph.candidate_ids_by_group[group]
                active[candidate_id] || continue
                blocked_count[candidate_id] == 0 || continue
                if first_id == 0
                    first_id = candidate_id
                else
                    second_id = candidate_id
                    break
                end
            end
            first_id != 0 || return nothing
            baseline_id[group] = first_id
            total += objective_units[first_id]
            residual[group] = second_id == 0 ?
                zero(eltype(objective_units)) :
                objective_units[second_id] - objective_units[first_id]
        end

        forward_residual = copy(residual)
        forward_penalty = zero(eltype(objective_units))
        for first_position in 1:(length(component) - 1)
            first_group = component[first_position]
            assigned[first_group] && continue
            first_id = baseline_id[first_group]
            for second_position in (first_position + 1):length(component)
                second_group = component[second_position]
                assigned[second_group] && continue
                second_id = baseline_id[second_group]
                second_id in conflict_graph.adjacency[first_id] || continue
                allocation = min(forward_residual[first_group],
                    forward_residual[second_group])
                iszero(allocation) && continue
                forward_penalty += allocation
                forward_residual[first_group] -= allocation
                forward_residual[second_group] -= allocation
            end
        end

        reverse_residual = copy(residual)
        reverse_penalty = zero(eltype(objective_units))
        for first_position in length(component):-1:2
            first_group = component[first_position]
            assigned[first_group] && continue
            first_id = baseline_id[first_group]
            for second_position in (first_position - 1):-1:1
                second_group = component[second_position]
                assigned[second_group] && continue
                second_id = baseline_id[second_group]
                second_id in conflict_graph.adjacency[first_id] || continue
                allocation = min(reverse_residual[first_group],
                    reverse_residual[second_group])
                iszero(allocation) && continue
                reverse_penalty += allocation
                reverse_residual[first_group] -= allocation
                reverse_residual[second_group] -= allocation
            end
        end
        return total + max(forward_penalty, reverse_penalty)
    end

    function search(depth::Int)
        nodes[] += 1
        if (nodes[] & 0x3ff) == 0 &&
                (time_ns() - start_ns) * 1.0e-9 >= maximum_seconds
            timed_out[] = true
            return
        end
        bound = lower_bound()
        bound === nothing && return
        if bound >= best_objective[]
            objective_prunes[] += 1
            return
        end
        if depth > length(component)
            best_objective[] = bound
            for group in component
                best_ids[group] = working_ids[group]
            end
            return
        end
        group = 0
        best_available = typemax(Int)
        best_weight = typemin(Int)
        for possible_group in component
            assigned[possible_group] && continue
            available = available_count[possible_group]
            weight = constraint_weight[possible_group]
            if group == 0 || available < best_available ||
                    (available == best_available && weight > best_weight) ||
                    (available == best_available && weight == best_weight &&
                     possible_group < group)
                group = possible_group
                best_available = available
                best_weight = weight
            end
        end
        for candidate_id in conflict_graph.candidate_ids_by_group[group]
            active[candidate_id] || continue
            blocked_count[candidate_id] == 0 || continue
            working_ids[group] = candidate_id
            assigned[group] = true
            forward_ok = true
            for neighbor in conflict_graph.adjacency[candidate_id]
                active[neighbor] || continue
                neighbor_group = conflict_graph.candidate_group[neighbor]
                if blocked_count[neighbor] == 0
                    available_count[neighbor_group] -= 1
                    !assigned[neighbor_group] &&
                        available_count[neighbor_group] == 0 &&
                        (forward_ok = false)
                end
                blocked_count[neighbor] += 1
            end
            forward_ok && search(depth + 1)
            for neighbor in conflict_graph.adjacency[candidate_id]
                active[neighbor] || continue
                blocked_count[neighbor] -= 1
                blocked_count[neighbor] == 0 &&
                    (available_count[
                        conflict_graph.candidate_group[neighbor]] += 1)
            end
            assigned[group] = false
            working_ids[group] = 0
            timed_out[] && break
        end
    end

    initial_bound = lower_bound()
    elapsed = @elapsed search(1)
    return (best_ids=best_ids, best_objective=best_objective[],
        initial_bound=initial_bound, nodes=nodes[],
        objective_prunes=objective_prunes[], timed_out=timed_out[],
        elapsed_seconds=elapsed)
end

dynamic_ids = copy(selected_ids)
dynamic_nodes = Ref(0)
dynamic_elapsed = Ref(0.0)
dynamic_timed_out = Ref(false)
dynamic_initial_bound = Ref(zero(T))
dynamic_best_objective = Ref(zero(T))
for component in components
    result = solve_component_dynamic_bound!(
        dynamic_ids, component, conflict_graph, active,
        exact_objective.units; maximum_seconds=3.0)
    for group in component
        dynamic_ids[group] = result.best_ids[group]
    end
    dynamic_nodes[] += result.nodes
    dynamic_elapsed[] += result.elapsed_seconds
    dynamic_timed_out[] |= result.timed_out
    dynamic_initial_bound[] += result.initial_bound
    dynamic_best_objective[] += result.best_objective
end
println("dynamic_initial_lower_bound_units=$(dynamic_initial_bound[])")
println("dynamic_best_objective_units=$(dynamic_best_objective[])")
dynamic_gap_ppm = 1.0e6 * BigFloat(
    dynamic_best_objective[] - dynamic_initial_bound[]) /
    BigFloat(dynamic_initial_bound[])
println("dynamic_gap_ppm=$(dynamic_gap_ppm)")
println("dynamic_search_nodes=$(dynamic_nodes[])")
println("dynamic_elapsed_seconds=$(dynamic_elapsed[])")
println("dynamic_timed_out=$(dynamic_timed_out[])")

"""
Branch only on a conflict between the current cheapest alternatives.

For every such conflict `(a, b)`, every feasible solution must exclude `a` or
`b`. The two child domains are therefore exhaustive, while the sum of each
group's cheapest remaining alternative is an admissible exact lower bound.
"""
function solve_component_conflict_branch!(
        seed_ids::Vector{Int}, component::Vector{Int}, conflict_graph,
        active::BitVector, objective_units;
        maximum_seconds::Float64=Inf,
        maximum_nodes::Int=typemax(Int))
    maximum_nodes >= 1 || error("maximum conflict-branch nodes must be positive")
    T = eltype(objective_units)
    allowed = copy(active)
    minimum_id = zeros(Int, length(
        conflict_graph.candidate_ids_by_group))
    replacement_delta = fill(zero(T), length(minimum_id))
    missing_replacement = falses(length(minimum_id))
    forward_residual = fill(zero(T), length(minimum_id))
    reverse_residual = fill(zero(T), length(minimum_id))
    best_ids = copy(seed_ids)
    best_objective = Ref(sum((objective_units[seed_ids[group]]
        for group in component); init=zero(T)))
    nodes = Ref(0)
    objective_prunes = Ref(0)
    infeasible_prunes = Ref(0)
    timed_out = Ref(false)
    start_ns = time_ns()

    function search()
        nodes[] += 1
        if nodes[] > maximum_nodes
            timed_out[] = true
            return
        end
        if (nodes[] & 0x3fff) == 0 &&
                (time_ns() - start_ns) * 1.0e-9 >= maximum_seconds
            timed_out[] = true
            return
        end

        floor = zero(T)
        for group in component
            first_id = 0
            second_id = 0
            for candidate_id in conflict_graph.candidate_ids_by_group[group]
                allowed[candidate_id] || continue
                if first_id == 0
                    first_id = candidate_id
                else
                    second_id = candidate_id
                    break
                end
            end
            if first_id == 0
                infeasible_prunes[] += 1
                return
            end
            minimum_id[group] = first_id
            floor += objective_units[first_id]
            missing_replacement[group] = second_id == 0
            replacement_delta[group] = second_id == 0 ? zero(T) :
                objective_units[second_id] - objective_units[first_id]
        end
        if floor >= best_objective[]
            objective_prunes[] += 1
            return
        end
        slack = best_objective[] - floor
        for group in component
            missing_replacement[group] &&
                (replacement_delta[group] = slack)
            forward_residual[group] = replacement_delta[group]
            reverse_residual[group] = replacement_delta[group]
        end

        conflict_count = 0
        branch_first = 0
        branch_second = 0
        branch_penalty = zero(T)
        forward_penalty = zero(T)
        for first_position in 1:(length(component) - 1)
            first_group = component[first_position]
            first_id = minimum_id[first_group]
            for second_position in (first_position + 1):length(component)
                second_group = component[second_position]
                second_id = minimum_id[second_group]
                second_id in conflict_graph.adjacency[first_id] || continue
                conflict_count += 1
                penalty = min(replacement_delta[first_group],
                    replacement_delta[second_group])
                if branch_first == 0 || penalty > branch_penalty ||
                        (penalty == branch_penalty &&
                         (first_group, second_group) <
                         (branch_first, branch_second))
                    branch_first = first_group
                    branch_second = second_group
                    branch_penalty = penalty
                end
                allocation = min(forward_residual[first_group],
                    forward_residual[second_group])
                forward_penalty += allocation
                forward_residual[first_group] -= allocation
                forward_residual[second_group] -= allocation
            end
        end
        if conflict_count == 0
            best_objective[] = floor
            for group in component
                best_ids[group] = minimum_id[group]
            end
            return
        end

        reverse_penalty = zero(T)
        for first_position in length(component):-1:2
            first_group = component[first_position]
            first_id = minimum_id[first_group]
            for second_position in (first_position - 1):-1:1
                second_group = component[second_position]
                second_id = minimum_id[second_group]
                second_id in conflict_graph.adjacency[first_id] || continue
                allocation = min(reverse_residual[first_group],
                    reverse_residual[second_group])
                reverse_penalty += allocation
                reverse_residual[first_group] -= allocation
                reverse_residual[second_group] -= allocation
            end
        end
        floor + max(forward_penalty, reverse_penalty) < best_objective[] ||
            begin
                objective_prunes[] += 1
                return
            end

        first_id = minimum_id[branch_first]
        second_id = minimum_id[branch_second]
        first_delta = replacement_delta[branch_first]
        second_delta = replacement_delta[branch_second]
        if (second_delta, branch_second) < (first_delta, branch_first)
            first_id, second_id = second_id, first_id
        end
        allowed[first_id] = false
        search()
        allowed[first_id] = true
        timed_out[] && return
        allowed[second_id] = false
        search()
        allowed[second_id] = true
    end

    root_floor = sum((objective_units[first(candidate_id for candidate_id in
        conflict_graph.candidate_ids_by_group[group] if active[candidate_id])]
        for group in component); init=zero(T))
    elapsed = @elapsed search()
    return (best_ids=best_ids, best_objective=best_objective[],
        root_floor=root_floor, nodes=nodes[],
        objective_prunes=objective_prunes[],
        infeasible_prunes=infeasible_prunes[], timed_out=timed_out[],
        elapsed_seconds=elapsed)
end

function exact_neighborhood_descent!(
        selected_ids::Vector{Int}, components, group_adjacency,
        conflict_graph, active::BitVector, objective_units;
        passes::Int=2, maximum_nodes_per_neighborhood::Int=32_768)
    T = eltype(objective_units)
    improvements = 0
    timed_out_neighborhoods = 0
    elapsed = @elapsed for _ in 1:passes
        changed = false
        for component in components, center in component
            neighborhood = sort!(collect(union(
                BitSet((center,)), group_adjacency[center])))
            neighborhood_set = BitSet(neighborhood)
            local_active = copy(active)
            for group in neighborhood
                for candidate_id in conflict_graph.candidate_ids_by_group[group]
                    local_active[candidate_id] || continue
                    blocked_outside = any(
                            conflict_graph.adjacency[candidate_id]) do neighbor
                        neighbor_group = conflict_graph.candidate_group[neighbor]
                        neighbor_group in neighborhood_set && return false
                        selected_ids[neighbor_group] == neighbor
                    end
                    blocked_outside && (local_active[candidate_id] = false)
                end
            end
            all(group -> any(candidate_id -> local_active[candidate_id],
                    conflict_graph.candidate_ids_by_group[group]),
                neighborhood) || error(
                "feasible incumbent lost every candidate in a neighborhood")
            old_objective = sum((objective_units[selected_ids[group]]
                for group in neighborhood); init=zero(T))
            result = solve_component_conflict_branch!(
                selected_ids, neighborhood, conflict_graph, local_active,
                objective_units;
                maximum_nodes=maximum_nodes_per_neighborhood)
            result.timed_out && (timed_out_neighborhoods += 1)
            result.best_objective < old_objective || continue
            for group in neighborhood
                selected_ids[group] = result.best_ids[group]
            end
            improvements += 1
            changed = true
        end
        changed || break
    end
    objective = sum((objective_units[candidate_id]
        for candidate_id in selected_ids); init=zero(T))
    return (objective=objective, improvements=improvements,
        timed_out_neighborhoods=timed_out_neighborhoods,
        elapsed_seconds=elapsed)
end

lns_ids = copy(selected_ids)
lns_result = exact_neighborhood_descent!(
    lns_ids, components, group_adjacency, conflict_graph, active,
    exact_objective.units;
    passes=2, maximum_nodes_per_neighborhood=65_536)
println("lns_objective_units=$(lns_result.objective)")
println("lns_improvements=$(lns_result.improvements)")
println("lns_timed_out_neighborhoods=$(lns_result.timed_out_neighborhoods)")
println("lns_elapsed_seconds=$(lns_result.elapsed_seconds)")

conflict_branch_ids = copy(lns_ids)
conflict_branch_nodes = Ref(0)
conflict_branch_elapsed = Ref(0.0)
conflict_branch_timed_out = Ref(false)
conflict_branch_floor = Ref(zero(T))
conflict_branch_best = Ref(zero(T))
for component in components
    result = solve_component_conflict_branch!(
        conflict_branch_ids, component, conflict_graph, active,
        exact_objective.units; maximum_nodes=500_000)
    for group in component
        conflict_branch_ids[group] = result.best_ids[group]
    end
    conflict_branch_nodes[] += result.nodes
    conflict_branch_elapsed[] += result.elapsed_seconds
    conflict_branch_timed_out[] |= result.timed_out
    conflict_branch_floor[] += result.root_floor
    conflict_branch_best[] += result.best_objective
end
println("conflict_branch_floor_units=$(conflict_branch_floor[])")
println("conflict_branch_best_units=$(conflict_branch_best[])")
conflict_branch_gap_ppm = 1.0e6 * BigFloat(
    conflict_branch_best[] - conflict_branch_floor[]) /
    BigFloat(conflict_branch_floor[])
println("conflict_branch_floor_gap_ppm=$(conflict_branch_gap_ppm)")
println("conflict_branch_search_nodes=$(conflict_branch_nodes[])")
println("conflict_branch_elapsed_seconds=$(conflict_branch_elapsed[])")
println("conflict_branch_timed_out=$(conflict_branch_timed_out[])")

core_audit = Ref{Any}(nothing)
core_elapsed_seconds = @elapsed core_selected =
    VTS._select_compatible_planned_roots(
        candidate_groups;
        use_gpu=VTS.gpu_available(),
        gpu_device_count=1,
        gpu_minimum_pairs=512,
        maximum_relative_objective_gap_ppm=30_000,
        neighborhood_passes=2,
        neighborhood_node_limit=65_536,
        global_conflict_branch_node_limit=500_000,
        diagnostic_ref=core_audit)
println("core_selected_count=$(length(core_selected))")
println("core_elapsed_seconds=$(core_elapsed_seconds)")
println("core_optimality_policy=$(core_audit[].optimality_policy)")
println("core_objective_certificate_valid=" *
    "$(core_audit[].objective_certificate_valid)")
println("core_certified_relative_gap_ppm=" *
    "$(core_audit[].certified_relative_gap_ppm)")
println("core_objective_lower_bound_units=" *
    "$(core_audit[].objective_lower_bound_units)")
println("core_objective_upper_bound_units=" *
    "$(core_audit[].objective_upper_bound_units)")
println("core_physical_constraints_exact=" *
    "$(core_audit[].physical_constraints_exact)")
println("core_search_nodes=$(core_audit[].search_nodes)")
println("core_first_feasible_nodes=$(core_audit[].first_feasible_nodes)")
println("core_single_switches=$(core_audit[].single_switches)")
println("core_pair_switches=$(core_audit[].pair_switches)")
println("core_neighborhood_improvements=" *
    "$(core_audit[].neighborhood_improvements)")
println("core_neighborhood_search_nodes=" *
    "$(core_audit[].neighborhood_search_nodes)")
println("core_truncated_neighborhoods=" *
    "$(core_audit[].truncated_neighborhoods)")
println("core_baseline_minimum_conflicts=" *
    "$(core_audit[].baseline_minimum_conflicts)")
println("core_pair_matching_edges=$(core_audit[].pair_matching_edges)")
println("core_backend=$(core_audit[].backend)")
println("core_broad_phase_pairs=$(core_audit[].broad_phase_pairs)")
println("core_gpu_screened_pairs=$(core_audit[].gpu_screened_pairs)")
println("core_gpu_positive_pairs=$(core_audit[].gpu_positive_pairs)")
println("core_cpu_exact_pairs=$(core_audit[].cpu_exact_pairs)")
println("core_exact_conflict_pairs=$(core_audit[].exact_conflict_pairs)")
