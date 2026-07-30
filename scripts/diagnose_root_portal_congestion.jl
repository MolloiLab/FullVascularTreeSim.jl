#!/usr/bin/env julia

using Serialization
using Statistics
using VascularTreeSim

const VTS = VascularTreeSim

function usage()
    error("usage: julia --project=. scripts/diagnose_root_portal_congestion.jl CHECKPOINT_DIR")
end

@inline function point_key(point)
    return (
        reinterpret(UInt64, Float64(point[1])),
        reinterpret(UInt64, Float64(point[2])),
        reinterpret(UInt64, Float64(point[3])),
    )
end

function load_root_shards(checkpoint_dir::AbstractString)
    filenames = sort(filter(readdir(checkpoint_dir)) do name
        startswith(name, "hierarchy_root_territory_") &&
            endswith(name, ".jls")
    end)
    isempty(filenames) && error(
        "no root-territory shards found in $(checkpoint_dir)")
    plans = NamedTuple[]
    groups = Vector{Vector{VTS._PlannedRootCandidate}}()
    for filename in filenames
        payload = open(deserialize, joinpath(checkpoint_dir, filename))
        get(payload, "schema_version", 0) == 1 || error(
            "unsupported root shard schema in $(filename)")
        get(payload, "checkpoint_scope", "") ==
            "exact_planned_root_territory" || error(
            "unexpected checkpoint scope in $(filename)")
        shard_plans = payload["root_plans"]
        shard_groups = payload["candidate_groups"]
        length(shard_plans) == length(shard_groups) || error(
            "root shard plan/candidate count mismatch in $(filename)")
        append!(plans, shard_plans)
        append!(groups, shard_groups)
    end
    VTS._reserial_planned_root_candidate_groups!(groups)
    return plans, groups, filenames
end

"""Exact articulation/block structure of an undirected territory graph."""
function block_cut_metrics(adjacency::Vector{BitSet})
    vertex_count = length(adjacency)
    discovery = zeros(Int, vertex_count)
    low = zeros(Int, vertex_count)
    parent = zeros(Int, vertex_count)
    clock = Ref(0)
    edge_stack = Tuple{Int, Int}[]
    articulation = BitSet()
    blocks = Vector{Vector{Int}}()

    function emit_block!(stop_edge::Tuple{Int, Int})
        vertices = BitSet()
        while !isempty(edge_stack)
            edge = pop!(edge_stack)
            push!(vertices, edge[1])
            push!(vertices, edge[2])
            edge == stop_edge && break
        end
        isempty(vertices) || push!(blocks, collect(vertices))
        return nothing
    end

    function visit!(vertex::Int)
        clock[] += 1
        discovery[vertex] = clock[]
        low[vertex] = clock[]
        child_count = 0
        for neighbor in adjacency[vertex]
            if discovery[neighbor] == 0
                child_count += 1
                parent[neighbor] = vertex
                push!(edge_stack, (vertex, neighbor))
                visit!(neighbor)
                low[vertex] = min(low[vertex], low[neighbor])
                if low[neighbor] >= discovery[vertex]
                    if parent[vertex] != 0 || child_count > 1
                        push!(articulation, vertex)
                    end
                    emit_block!((vertex, neighbor))
                end
            elseif neighbor != parent[vertex] &&
                    discovery[neighbor] < discovery[vertex]
                low[vertex] = min(low[vertex], discovery[neighbor])
                push!(edge_stack, (vertex, neighbor))
            end
        end
        return nothing
    end

    for vertex in 1:vertex_count
        discovery[vertex] != 0 && continue
        if isempty(adjacency[vertex])
            discovery[vertex] = (clock[] += 1)
            low[vertex] = discovery[vertex]
            push!(blocks, [vertex])
        else
            visit!(vertex)
            isempty(edge_stack) || emit_block!(first(edge_stack))
        end
    end
    return (
        articulation_groups=collect(articulation),
        blocks=blocks,
        maximum_block_groups=maximum(length, blocks; init=0),
    )
end

function main()
    length(ARGS) == 1 || usage()
    checkpoint_dir = abspath(only(ARGS))
    isdir(checkpoint_dir) || error(
        "checkpoint directory does not exist: $(checkpoint_dir)")
    plans, candidate_groups, filenames = load_root_shards(checkpoint_dir)

    conflict_graph = VTS._planned_root_candidate_conflict_graph(
        candidate_groups;
        use_gpu=false,
        allow_shared_fixed_xcat_rebase=true)
    exact_objective =
        VTS._planned_exact_root_objective_units(conflict_graph)
    active = trues(length(conflict_graph.candidates))
    reduction = VTS._planned_reduce_root_candidates!(
        active, conflict_graph, exact_objective.units)
    active_group_adjacency = VTS._planned_active_root_group_adjacency(
        conflict_graph, active)
    active_components = VTS._planned_root_group_components(
        active_group_adjacency)
    block_cut = block_cut_metrics(active_group_adjacency)

    empty_groups = Int[]
    for (group, candidate_ids) in
            enumerate(conflict_graph.candidate_ids_by_group)
        any(candidate_id -> active[candidate_id], candidate_ids) ||
            push!(empty_groups, group)
    end

    anchor_keys = Set{NTuple{3, UInt64}}()
    first_path_keys = Set{NTuple{3, UInt64}}()
    point_groups = Dict{NTuple{3, UInt64}, BitSet}()
    candidate_point_keys = Vector{Set{NTuple{3, UInt64}}}(
        undef, length(conflict_graph.candidates))
    segment_anchor_count = 0
    vertex_anchor_count = 0
    for (candidate_id, candidate) in
            enumerate(conflict_graph.candidates)
        candidate.anchor.segment == 0 ?
            (vertex_anchor_count += 1) : (segment_anchor_count += 1)
        push!(anchor_keys, point_key(candidate.anchor.point))
        push!(first_path_keys, point_key(first(candidate.path_points)))
        keys = Set{NTuple{3, UInt64}}()
        for point in candidate.path_points
            key = point_key(point)
            push!(keys, key)
            push!(get!(point_groups, key, BitSet()),
                conflict_graph.candidate_group[candidate_id])
        end
        candidate_point_keys[candidate_id] = keys
    end

    shared_route_points = count(groups -> length(groups) > 1,
        values(point_groups))
    maximum_groups_per_point = maximum(length, values(point_groups); init=0)
    exact_conflict_pairs = 0
    conflict_pairs_sharing_exact_route_point = 0
    for first_id in eachindex(conflict_graph.candidates)
        for second_id in conflict_graph.adjacency[first_id]
            second_id > first_id || continue
            exact_conflict_pairs += 1
            isempty(intersect(candidate_point_keys[first_id],
                candidate_point_keys[second_id])) ||
                (conflict_pairs_sharing_exact_route_point += 1)
        end
    end

    site_counts = length.(getproperty.(plans, :site_indices))
    path_point_counts = [length(candidate.path_points)
                         for candidate in conflict_graph.candidates]
    println("[root-portal-congestion-diagnostic]")
    println("checkpoint_dir=$(checkpoint_dir)")
    println("territory_shards=$(length(filenames))")
    println("root_groups=$(length(candidate_groups))")
    println("prescribed_sites=$(sum(site_counts))")
    println("candidates=$(length(conflict_graph.candidates))")
    println("segment_anchors=$(segment_anchor_count)")
    println("vertex_anchors=$(vertex_anchor_count)")
    println("unique_anchor_points=$(length(anchor_keys))")
    println("unique_first_route_points=$(length(first_path_keys))")
    println("path_points_minimum=$(minimum(path_point_counts))")
    println("path_points_median=$(median(path_point_counts))")
    println("path_points_maximum=$(maximum(path_point_counts))")
    println("unique_exact_route_points=$(length(point_groups))")
    println("shared_exact_route_points=$(shared_route_points)")
    println("maximum_groups_per_exact_route_point=$(maximum_groups_per_point)")
    println("broad_phase_pairs=$(conflict_graph.audit.broad_phase_pairs)")
    println("direct_anchor_conflict_pairs=" *
        "$(conflict_graph.audit.direct_anchor_conflict_pairs)")
    println("rebasable_shared_fixed_pairs=" *
        "$(conflict_graph.audit.rebasable_shared_fixed_pairs)")
    println("exact_conflict_pairs=$(exact_conflict_pairs)")
    println("conflict_pairs_sharing_exact_route_point=" *
        "$(conflict_pairs_sharing_exact_route_point)")
    println("reduction_valid=$(reduction.valid)")
    println("dominated_candidates=$(reduction.dominated)")
    println("arc_inconsistent_candidates=$(reduction.arc_inconsistent)")
    println("active_candidates=$(count(active))")
    println("active_components=$(length(active_components))")
    println("largest_active_component_groups=" *
        "$(maximum(length, active_components; init=0))")
    println("articulation_group_count=" *
        "$(length(block_cut.articulation_groups))")
    println("articulation_groups=$(block_cut.articulation_groups)")
    println("biconnected_block_count=$(length(block_cut.blocks))")
    println("largest_biconnected_block_groups=" *
        "$(block_cut.maximum_block_groups)")
    println("maximum_active_group_degree=" *
        "$(maximum(length, active_group_adjacency; init=0))")
    println("empty_groups=$(empty_groups)")
    for group in empty_groups
        plan = plans[group]
        println("empty_group_$(group)_source=$(plan.source_id)")
        println("empty_group_$(group)_home_segment=$(plan.home_segment)")
        println("empty_group_$(group)_site_count=$(length(plan.site_indices))")
        println("empty_group_$(group)_sites=$(collect(plan.site_indices))")
        println("empty_group_$(group)_neighbors=" *
            "$(collect(conflict_graph.group_adjacency[group]))")
    end
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
