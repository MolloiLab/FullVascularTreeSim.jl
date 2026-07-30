"""
Linear-time materialization of a globally screened Murray hierarchy.

The expensive construction decision has already been made on immutable,
final-radius geometry. This routine performs no per-edge route search and no
incremental collision-index rebuild. It only translates the certified
columnar hierarchy into `GrowthTree` storage, then recomputes and audits the
complete topology and Murray loads once.
"""

function _planned_pending_global_hierarchy_inputs(
        pending::Vector{_PlannedPerfusionTask},
        planned_frontier_points_cm::Matrix{Float64})
    isempty(pending) && error(
        "global descendant hierarchy requires pending root children")
    size(planned_frontier_points_cm, 2) == 3 || error(
        "global descendant terminal points must have three columns")
    ordered_tasks = sort!(copy(pending); by=_planned_task_heap_key)
    _assert_disjoint_planned_task_ranges(ordered_tasks)
    total_terminals = sum(task -> length(task.cluster.site_indices),
        ordered_tasks; init=0)
    total_terminals >= 1 || error(
        "global descendant hierarchy has no terminal demand")
    local_terminal_points_cm = Matrix{Float64}(undef, total_terminals, 3)
    local_to_original_site = Vector{Int}(undef, total_terminals)
    group_offsets = Vector{Int32}(undef, length(ordered_tasks) + 1)
    portal_points_cm = Matrix{Float64}(undef, length(ordered_tasks), 3)
    portal_vertex_ids = Vector{Int32}(undef, length(ordered_tasks))
    portal_tree_vertices = Int[]
    portal_id_by_tree_vertex = Dict{Int, Int32}()
    cursor = 1
    for (group, task) in enumerate(ordered_tasks)
        task.anchor.segment == 0 || error(
            "global descendant portal must be an already committed vertex")
        1 <= task.anchor.vertex || error(
            "global descendant portal tree vertex must be positive")
        group_offsets[group] = Int32(cursor)
        @inbounds portal_points_cm[group, :] .= task.anchor.point
        portal_id = get!(portal_id_by_tree_vertex, task.anchor.vertex) do
            push!(portal_tree_vertices, task.anchor.vertex)
            Int32(length(portal_tree_vertices))
        end
        portal_vertex_ids[group] = portal_id
        for original_site in task.cluster.site_indices
            1 <= original_site <= size(planned_frontier_points_cm, 1) ||
                error("global descendant task contains an invalid site")
            local_to_original_site[cursor] = original_site
            @inbounds local_terminal_points_cm[cursor, :] .=
                @view planned_frontier_points_cm[original_site, :]
            cursor += 1
        end
    end
    group_offsets[end] = Int32(cursor)
    cursor == total_terminals + 1 || error(
        "global descendant terminal packing is incomplete")
    allunique(local_to_original_site) || error(
        "global descendant tasks duplicate a prescribed terminal")
    portal_multiplicity = zeros(Int, length(portal_tree_vertices))
    for portal32 in portal_vertex_ids
        portal_multiplicity[Int(portal32)] += 1
    end
    maximum(portal_multiplicity; init=0) <= 2 || error(
        "global descendant root would exceed binary outdegree")
    return (
        ordered_tasks=ordered_tasks,
        terminal_points_cm=local_terminal_points_cm,
        terminal_permutation=Int32.(1:total_terminals),
        local_to_original_site=local_to_original_site,
        group_offsets=group_offsets,
        portal_points_cm=portal_points_cm,
        portal_vertex_ids=portal_vertex_ids,
        portal_tree_vertices=portal_tree_vertices,
        audit=(
            valid=true,
            terminal_count=total_terminals,
            group_count=length(ordered_tasks),
            portal_vertex_count=length(portal_tree_vertices),
            shared_portal_group_count=
                length(ordered_tasks) - length(portal_tree_vertices),
            maximum_portal_outdegree=
                maximum(portal_multiplicity; init=0),
            original_site_identity_preserved=true,
        ),
    )
end

function _planned_global_hierarchy_tree_obstacle_shard(
        tree::GrowthTree, portal_tree_vertices)
    portal_vertices = Int.(portal_tree_vertices)
    allunique(portal_vertices) || error(
        "global hierarchy obstacle portals must be unique")
    portal_id = Dict(vertex => Int32(index)
        for (index, vertex) in enumerate(portal_vertices))
    vertex_count = length(tree.vertices)
    vertex_count <= typemax(Int32) || error(
        "global hierarchy obstacle tree exceeds Int32 vertex ids")
    abstract_vertex(vertex::Int) = get(
        portal_id, vertex, -Int32(vertex))
    segment_count = length(tree.segment_start)
    starts_cm = Matrix{Float64}(undef, segment_count, 3)
    stops_cm = similar(starts_cm)
    start_vertices = Vector{Int32}(undef, segment_count)
    end_vertices = similar(start_vertices)
    for segment in 1:segment_count
        start_vertex = tree.segment_start[segment]
        end_vertex = tree.segment_end[segment]
        @inbounds begin
            starts_cm[segment, :] .= tree.vertices[start_vertex]
            stops_cm[segment, :] .= tree.vertices[end_vertex]
            start_vertices[segment] = abstract_vertex(start_vertex)
            end_vertices[segment] = abstract_vertex(end_vertex)
        end
    end
    radii_cm = 0.5 .* tree.segment_diameter_cm
    all(radius -> isfinite(radius) && radius > 0.0, radii_cm) || error(
        "global hierarchy obstacle tree has a nonpositive radius")
    return (
        starts_cm=starts_cm,
        stops_cm=stops_cm,
        radii_cm=radii_cm,
        start_vertices=start_vertices,
        end_vertices=end_vertices,
        incident_policy=:connected_lumen,
        primitive=:accepted_tree_capsule,
    )
end

function _planned_global_hierarchy_external_obstacle_shards(
        external_collision_obstacles)
    shards = Any[]
    for obstacle in external_collision_obstacles
        hasproperty(obstacle, :tree) || error(
            "global hierarchy external obstacle is missing its tree")
        hasproperty(obstacle, :radii_cm) || error(
            "global hierarchy external obstacle is missing finite radii")
        tree = obstacle.tree
        segment_count = length(tree.segment_start)
        length(obstacle.radii_cm) == segment_count || error(
            "global hierarchy external obstacle radii do not match its tree")
        length(tree.vertices) <= fld(typemax(Int32), 2) || error(
            "global hierarchy external obstacle exceeds topology namespace")
        starts_cm = Matrix{Float64}(undef, segment_count, 3)
        stops_cm = similar(starts_cm)
        start_vertices = Vector{Int32}(undef, segment_count)
        end_vertices = similar(start_vertices)
        for segment in 1:segment_count
            start_vertex = tree.segment_start[segment]
            end_vertex = tree.segment_end[segment]
            start_vertex != end_vertex || error(
                "global hierarchy external obstacle has a self edge")
            @inbounds begin
                starts_cm[segment, :] .= tree.vertices[start_vertex]
                stops_cm[segment, :] .= tree.vertices[end_vertex]
                # External vessels are never topologically incident to the
                # hierarchy under construction. A private signed namespace
                # prevents coincident integer ids from granting an exemption.
                start_vertices[segment] = -Int32(2start_vertex - 1)
                end_vertices[segment] = -Int32(2end_vertex - 1)
            end
        end
        radii_cm = Float64.(obstacle.radii_cm)
        all(radius -> isfinite(radius) && radius > 0.0, radii_cm) || error(
            "global hierarchy external obstacle has a nonpositive radius")
        push!(shards, (
            starts_cm=starts_cm,
            stops_cm=stops_cm,
            radii_cm=radii_cm,
            start_vertices=start_vertices,
            end_vertices=end_vertices,
            incident_policy=:connected_lumen,
            primitive=:external_network_capsule,
            name=hasproperty(obstacle, :name) ?
                String(obstacle.name) : "external",
        ))
    end
    return Tuple(shards)
end

function _prepare_global_descendant_hierarchy(
        tree::GrowthTree,
        pending::Vector{_PlannedPerfusionTask},
        planned_frontier_points_cm::Matrix{Float64},
        domain::VoxelShellDomain;
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf,
        minimum_branch_length_cm::Float64=DEGENERATE_SEGMENT_LENGTH_CM,
        minimum_branch_length_to_diameter_ratio::Float64=0.5,
        clearance_grid_cell_size_cm::Float64=0.08,
        external_collision_obstacles=(),
        reserved_outlet_points_cm::Matrix{Float64}=zeros(Float64, 0, 3),
        reserved_outlet_radii_cm::Vector{Float64}=Float64[],
        use_gpu::Bool=false,
        gpu_device_count::Int=1)
    inputs = _planned_pending_global_hierarchy_inputs(
        pending, planned_frontier_points_cm)
    for (portal, tree_vertex) in enumerate(inputs.portal_tree_vertices)
        1 <= tree_vertex <= length(tree.vertices) || error(
            "global descendant portal is outside the accepted tree")
        coordinate_scale_cm = max(norm(tree.vertices[tree_vertex]), 1.0)
        groups = findall(==(Int32(portal)), inputs.portal_vertex_ids)
        all(group -> norm(
                SVector{3, Float64}(@view(inputs.portal_points_cm[group, :])) -
                tree.vertices[tree_vertex]) <=
                4096eps(Float64) * coordinate_scale_cm,
            groups) || error(
            "global descendant portal moved from its accepted tree vertex")
    end
    obstacle = _planned_global_hierarchy_tree_obstacle_shard(
        tree, inputs.portal_tree_vertices)
    external_shards =
        _planned_global_hierarchy_external_obstacle_shards(
            external_collision_obstacles)
    terminal_count = size(inputs.terminal_points_cm, 1)
    terminal_vertex_offset = terminal_count
    local_outlet_shard = _protected_outlet_sphere_shard(
        inputs.terminal_points_cm,
        fill(0.5 * tree.terminal_diameter_cm, terminal_count);
        exempt_candidate_vertices=Int32.(
            terminal_vertex_offset .+ (1:terminal_count)))
    reserved_outlet_shard = _protected_outlet_sphere_shard(
        reserved_outlet_points_cm, reserved_outlet_radii_cm)
    obstacle_shards = (
        obstacle, external_shards..., local_outlet_shard,
        reserved_outlet_shard)
    locally_ordered = _grouped_local_morton_order(
        inputs.terminal_points_cm,
        inputs.group_offsets,
        inputs.terminal_permutation;
        use_gpu=use_gpu,
        gpu_device_count=gpu_device_count)
    screened = _globally_screened_level_synchronous_murray_hierarchy(
        inputs.terminal_points_cm,
        inputs.portal_points_cm,
        locally_ordered.group_offsets,
        locally_ordered.terminal_permutation,
        tree.terminal_diameter_cm;
        portal_vertex_ids=inputs.portal_vertex_ids,
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm,
        minimum_branch_length_cm=minimum_branch_length_cm,
        minimum_branch_length_to_diameter_ratio=
            minimum_branch_length_to_diameter_ratio,
        contract_unresolved_junctions=false,
        prospective_domain=domain,
        prospective_obstacle_shards=obstacle_shards,
        prospective_clearance_grid_cell_size_cm=
            clearance_grid_cell_size_cm,
        prospective_domain_use_gpu=use_gpu,
        use_gpu=use_gpu,
        gpu_device_count=gpu_device_count)
    return (; inputs..., local_order=locally_ordered,
        screened=screened, obstacle_shards=obstacle_shards,
        audit=(
            valid=inputs.audit.valid &&
                locally_ordered.audit.valid && screened.audit.valid,
            input=inputs.audit,
            local_order=locally_ordered.audit,
            hierarchy=screened.audit,
            fallback_edges=count(screened.requires_constrained_fallback),
            straight_edges=count(screened.selected),
            fixed_and_root_obstacle_segments=length(obstacle.radii_cm),
            external_obstacle_networks=length(external_shards),
            external_obstacle_segments=sum(
                shard -> length(shard.radii_cm), external_shards; init=0),
            protected_local_outlets=terminal_count,
            protected_external_outlets=length(reserved_outlet_radii_cm),
            protected_outlet_screening=:gpu_zero_length_capsule_cpu_exact,
            ready_for_one_shot_materialization=
                all(screened.selected) &&
                !any(screened.requires_constrained_fallback),
        ))
end

function _bulk_append_screened_murray_hierarchy!(
        tree::GrowthTree,
        screened,
        portal_tree_vertices;
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf,
        max_segment_length_cm::Float64=0.05,
        require_obstacle_shard::Bool=true)
    hasproperty(screened, :audit) && screened.audit.valid || error(
        "bulk hierarchy materialization requires a valid global screen")
    hasproperty(screened, :hierarchy_audit) &&
        screened.hierarchy_audit.valid || error(
        "bulk hierarchy materialization requires a valid hierarchy audit")
    screened.hierarchy_audit.topology_binary || error(
        "bulk hierarchy materialization requires binary topology")
    hasproperty(screened, :selected) &&
        length(screened.selected) == length(screened.start_vertices) || error(
        "bulk hierarchy materialization requires a complete selection ledger")
    all(screened.selected) || error(
        "bulk hierarchy materialization cannot commit rejected straight edges")
    !any(screened.requires_constrained_fallback) || error(
        "bulk hierarchy materialization requires routed fallback edges first")
    require_obstacle_shard &&
        screened.audit.prospective_initial_obstacle_shards < 1 && error(
        "production bulk materialization requires fixed-anatomy obstacle shards")
    isfinite(max_segment_length_cm) &&
        max_segment_length_cm >= DEGENERATE_SEGMENT_LENGTH_CM || error(
        "bulk hierarchy maximum segment length is below the degenerate guard")

    edge_count = length(screened.start_vertices)
    all(length(values) == edge_count for values in (
        screened.end_vertices, screened.terminal_counts,
        screened.diameters_cm, screened.terminal_edges)) || error(
        "bulk hierarchy arrays have inconsistent lengths")
    size(screened.starts_cm) == (edge_count, 3) &&
        size(screened.stops_cm) == (edge_count, 3) || error(
        "bulk hierarchy coordinate arrays have inconsistent dimensions")
    all(isfinite, screened.starts_cm) && all(isfinite, screened.stops_cm) ||
        error("bulk hierarchy coordinates must be finite")
    all(>(0), screened.terminal_counts) || error(
        "bulk hierarchy edges must carry positive terminal load")
    all(diameter -> isfinite(diameter) && diameter > 0.0,
        screened.diameters_cm) || error(
        "bulk hierarchy diameters must be finite and positive")

    portal_vertex_count = screened.hierarchy_audit.portal_vertex_count
    actual_portals = Int.(portal_tree_vertices)
    length(actual_portals) == portal_vertex_count || error(
        "bulk hierarchy portal map has the wrong length")
    allunique(actual_portals) || error(
        "bulk hierarchy portal map contains duplicate tree vertices")
    all(vertex -> 1 <= vertex <= length(tree.vertices), actual_portals) ||
        error("bulk hierarchy portal map contains an invalid tree vertex")
    for vertex in actual_portals
        length(tree.children[vertex]) <= 1 || error(
            "bulk hierarchy portal already has binary outdegree")
    end

    maximum_abstract_vertex = max(
        maximum(Int.(screened.start_vertices); init=0),
        maximum(Int.(screened.end_vertices); init=0))
    abstract_to_tree = zeros(Int, maximum_abstract_vertex)
    for portal in 1:portal_vertex_count
        abstract_to_tree[portal] = actual_portals[portal]
    end

    subdivision_count = Vector{Int}(undef, edge_count)
    appended_segment_count = 0
    for edge in 1:edge_count
        edge_length_cm = norm(
            SVector{3, Float64}(@view(screened.stops_cm[edge, :])) -
            SVector{3, Float64}(@view(screened.starts_cm[edge, :])))
        edge_length_cm >= DEGENERATE_SEGMENT_LENGTH_CM || error(
            "bulk hierarchy contains a degenerate certified edge $(edge)")
        subdivisions = max(1, ceil(Int,
            edge_length_cm / max_segment_length_cm))
        edge_length_cm / subdivisions >= DEGENERATE_SEGMENT_LENGTH_CM ||
            error("bulk hierarchy densification would create a degenerate edge")
        subdivision_count[edge] = subdivisions
        appended_segment_count = Base.checked_add(
            appended_segment_count, subdivisions)
    end

    old_vertex_count = length(tree.vertices)
    old_segment_count = length(tree.segment_start)
    sizehint!(tree.vertices, old_vertex_count + appended_segment_count)
    sizehint!(tree.parent_vertex, old_vertex_count + appended_segment_count)
    sizehint!(tree.incoming_segment, old_vertex_count + appended_segment_count)
    sizehint!(tree.children, old_vertex_count + appended_segment_count)
    sizehint!(tree.subtree_terminal_count,
        old_vertex_count + appended_segment_count)
    sizehint!(tree.segment_start, old_segment_count + appended_segment_count)
    sizehint!(tree.segment_end, old_segment_count + appended_segment_count)
    sizehint!(tree.segment_diameter_cm,
        old_segment_count + appended_segment_count)
    sizehint!(tree.segment_label, old_segment_count + appended_segment_count)
    sizehint!(tree.is_xcat, old_segment_count + appended_segment_count)

    terminal_count = screened.hierarchy_audit.terminal_count
    terminal_tree_vertices = zeros(Int, terminal_count)
    for edge in 1:edge_count
        abstract_start = Int(screened.start_vertices[edge])
        abstract_end = Int(screened.end_vertices[edge])
        1 <= abstract_start <= maximum_abstract_vertex &&
            abstract_to_tree[abstract_start] != 0 || error(
            "bulk hierarchy edge $(edge) precedes its parent")
        1 <= abstract_end <= maximum_abstract_vertex || error(
            "bulk hierarchy edge $(edge) has an invalid endpoint")
        abstract_to_tree[abstract_end] == 0 || error(
            "bulk hierarchy endpoint $(abstract_end) has two parents")

        start_point = SVector{3, Float64}(
            @view screened.starts_cm[edge, :])
        stop_point = SVector{3, Float64}(
            @view screened.stops_cm[edge, :])
        previous_vertex = abstract_to_tree[abstract_start]
        coordinate_scale_cm = max(
            norm(start_point), norm(tree.vertices[previous_vertex]), 1.0)
        norm(tree.vertices[previous_vertex] - start_point) <=
            4096eps(Float64) * coordinate_scale_cm || error(
            "bulk hierarchy parent coordinate does not match the tree")
        length(tree.children[previous_vertex]) < 2 || error(
            "bulk hierarchy commit would violate binary topology")

        subdivisions = subdivision_count[edge]
        for subdivision in 1:subdivisions
            fraction = subdivision / subdivisions
            point = subdivision == subdivisions ? stop_point :
                start_point + fraction * (stop_point - start_point)
            norm(point - tree.vertices[previous_vertex]) >=
                DEGENERATE_SEGMENT_LENGTH_CM || error(
                "bulk hierarchy generated a degenerate stored segment")
            push!(tree.vertices, point)
            vertex = length(tree.vertices)
            segment = length(tree.segment_start) + 1
            push!(tree.parent_vertex, previous_vertex)
            push!(tree.incoming_segment, segment)
            push!(tree.children, Int[])
            push!(tree.subtree_terminal_count,
                screened.terminal_counts[edge])
            push!(tree.segment_start, previous_vertex)
            push!(tree.segment_end, vertex)
            push!(tree.segment_diameter_cm,
                screened.diameters_cm[edge])
            push!(tree.segment_label, "gpu_global_murray_hierarchy")
            push!(tree.is_xcat, false)
            push!(tree.children[previous_vertex], vertex)
            previous_vertex = vertex
        end
        abstract_to_tree[abstract_end] = previous_vertex
        if screened.terminal_edges[edge]
            terminal = abstract_end - terminal_count
            1 <= terminal <= terminal_count || error(
                "bulk hierarchy terminal vertex encoding is invalid")
            terminal_tree_vertices[terminal] == 0 || error(
                "bulk hierarchy duplicated a terminal")
            terminal_tree_vertices[terminal] = previous_vertex
        end
    end

    all(!=(0), terminal_tree_vertices) || error(
        "bulk hierarchy did not materialize every terminal")
    length(tree.vertices) == old_vertex_count + appended_segment_count &&
        length(tree.segment_start) ==
            old_segment_count + appended_segment_count || error(
        "bulk hierarchy append accounting is inconsistent")
    _recompute_hierarchical_terminal_counts!(tree;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
    assert_tree_topology!(tree)
    all(vertex -> isempty(tree.children[vertex]), terminal_tree_vertices) ||
        error("bulk hierarchy terminal map contains a nonleaf")
    return (
        terminal_tree_vertices=terminal_tree_vertices,
        abstract_to_tree_vertices=abstract_to_tree,
        audit=(
            valid=true,
            hierarchy_edges=edge_count,
            appended_segments=appended_segment_count,
            appended_vertices=appended_segment_count,
            portal_vertices=portal_vertex_count,
            terminal_vertices=length(terminal_tree_vertices),
            route_searches=0,
            incremental_collision_rebuilds=0,
            one_shot_topology_and_murray_revalidation=true,
        ),
    )
end
