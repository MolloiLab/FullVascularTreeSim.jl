"""
GPU-wave routing and certification for globally proposed Murray hierarchies.

Straight proposals and fallback paths remain immutable columnar batches. CUDA
does the whole-domain route fields, shortcut screens, voxel supercovers, and
sparse capsule broad phases. CPU work is restricted to integer/Bellman route
certificates, exact broad-phase positives, deterministic topology identity,
and the final all-or-nothing construction certificate.
"""

function _accepted_straight_hierarchy_obstacle_shard(screened)
    accepted = findall(screened.selected)
    return (
        starts_cm=screened.starts_cm[accepted, :],
        stops_cm=screened.stops_cm[accepted, :],
        radii_cm=0.5 .* screened.diameters_cm[accepted],
        start_vertices=screened.start_vertices[accepted],
        end_vertices=screened.end_vertices[accepted],
        incident_policy=:connected_lumen,
        primitive=:accepted_straight_hierarchy,
    )
end

@inline _route_audit_int(audit, name::Symbol) =
    hasproperty(audit, name) ? Int(getproperty(audit, name)) : 0

"""Replace a route subset while preserving one compact, columnar path store."""
function _replace_owned_route_batch(
        owned, route_indices::Vector{Int}, replacement)
    pair_count = Int(owned.audit.pair_count)
    routes = sort!(unique!(copy(route_indices)))
    all(route -> 1 <= route <= pair_count, routes) || error(
        "owned-route replacement contains an invalid route index")
    Int(replacement.audit.pair_count) == length(routes) || error(
        "owned-route replacement batch has the wrong pair count")
    length(owned.path_offsets) == pair_count + 1 || error(
        "owned-route replacement received invalid source offsets")
    replacement_by_route = zeros(Int, pair_count)
    for (position, route) in enumerate(routes)
        replacement_by_route[route] = position
        owned.source_active_ids[route] ==
            replacement.source_active_ids[position] || error(
            "owned-route replacement changed a prescribed source")
        owned.goal_active_ids[route] ==
            replacement.goal_active_ids[position] || error(
            "owned-route replacement changed a prescribed goal")
    end
    offsets = Vector{Int64}(undef, pair_count + 1)
    offsets[1] = 1
    for route in 1:pair_count
        replacement_route = replacement_by_route[route]
        source = replacement_route == 0 ? owned : replacement
        source_route = replacement_route == 0 ? route : replacement_route
        path_length = source.path_offsets[source_route + 1] -
            source.path_offsets[source_route]
        path_length >= 1 || error("owned-route replacement path is empty")
        offsets[route + 1] = Base.checked_add(offsets[route], path_length)
    end
    path_nodes = Vector{Int32}(undef, Int(offsets[end] - 1))
    for route in 1:pair_count
        replacement_route = replacement_by_route[route]
        source = replacement_route == 0 ? owned : replacement
        source_route = replacement_route == 0 ? route : replacement_route
        source_first = Int(source.path_offsets[source_route])
        source_last = Int(source.path_offsets[source_route + 1]) - 1
        destination_first = Int(offsets[route])
        copyto!(path_nodes, destination_first,
            source.path_active_ids, source_first,
            source_last - source_first + 1)
    end
    old_audit = owned.audit
    new_audit = replacement.audit
    cumulative_fields = _route_audit_int(old_audit, :fields_solved) +
        _route_audit_int(new_audit, :fields_solved)
    cumulative_waves = _route_audit_int(old_audit, :total_device_waves) +
        _route_audit_int(new_audit, :total_device_waves)
    cumulative_discovered =
        _route_audit_int(old_audit, :discovered_across_fields) +
        _route_audit_int(new_audit, :discovered_across_fields)
    audit = merge(old_audit, (
        valid=true,
        pair_count=pair_count,
        fields_solved=cumulative_fields,
        total_device_waves=cumulative_waves,
        maximum_device_frontier=max(
            _route_audit_int(old_audit, :maximum_device_frontier),
            _route_audit_int(new_audit, :maximum_device_frontier)),
        discovered_across_fields=cumulative_discovered,
        total_path_voxels=length(path_nodes),
        maximum_path_voxels=maximum(route ->
            Int(offsets[route + 1] - offsets[route]), 1:pair_count),
        reroute_batches=_route_audit_int(old_audit, :reroute_batches) + 1,
        rerouted_pairs=_route_audit_int(old_audit, :rerouted_pairs) +
            length(routes),
    ))
    return (
        path_offsets=offsets,
        path_active_ids=path_nodes,
        source_active_ids=copy(owned.source_active_ids),
        goal_active_ids=copy(owned.goal_active_ids),
        audit=audit,
    )
end

"""
Choose compressed or raw geometry route-by-route without materializing route
objects. Raw rollback is a correctness operation: an invalid shortcut is
removed before any voxel path is discarded.
"""
function _select_routed_geometry(
        compressed, raw, use_raw::BitVector)
    route_count = length(compressed.hierarchy_edge_ids)
    length(raw.hierarchy_edge_ids) == route_count &&
        length(use_raw) == route_count || error(
        "mixed route selection arrays have unequal route counts")
    compressed.hierarchy_edge_ids == raw.hierarchy_edge_ids || error(
        "compressed and raw route identities differ")
    offsets = Vector{Int64}(undef, route_count + 1)
    offsets[1] = 1
    for route in 1:route_count
        source = use_raw[route] ? raw : compressed
        point_length = source.path_offsets[route + 1] -
            source.path_offsets[route]
        point_length >= 2 || error(
            "selected route has fewer than two points")
        offsets[route + 1] = Base.checked_add(
            offsets[route], point_length)
    end
    point_count = Int(offsets[end] - 1)
    points_cm = Matrix{Float64}(undef, point_count, 3)
    point_vertices = Vector{Int32}(undef, point_count)
    route_by_point = Vector{Int32}(undef, point_count)
    for route in 1:route_count
        source = use_raw[route] ? raw : compressed
        source_first = Int(source.path_offsets[route])
        source_last = Int(source.path_offsets[route + 1]) - 1
        destination_first = Int(offsets[route])
        point_length = source_last - source_first + 1
        destination = destination_first:(
            destination_first + point_length - 1)
        points_cm[destination, :] .=
            @view source.points_cm[source_first:source_last, :]
        copyto!(point_vertices, destination_first,
            source.point_vertices, source_first, point_length)
        route_by_point[destination] .= Int32(route)
    end
    return (
        points_cm=points_cm,
        path_offsets=offsets,
        point_vertices=point_vertices,
        route_by_point=route_by_point,
        hierarchy_edge_ids=copy(compressed.hierarchy_edge_ids),
        audit=merge(compressed.audit, (
            valid=true,
            route_count=route_count,
            compressed_path_points=point_count,
            raw_shortcut_rollbacks=count(use_raw),
            shortcut_geometry_authority=:per_route_exact_certificate,
        )),
    )
end

@inline function _mixed_primitive_point(
        mixed, primitive::Int, at_start::Bool)
    values = at_start ? mixed.starts_cm : mixed.stops_cm
    return SVector{3, Float64}(@view values[primitive, :])
end

@inline function _mixed_pair_witnesses(
        mixed, first::Int, second::Int)
    return _closest_points_segment_segment_cm(
        _mixed_primitive_point(mixed, first, true),
        _mixed_primitive_point(mixed, first, false),
        _mixed_primitive_point(mixed, second, true),
        _mixed_primitive_point(mixed, second, false))
end

"""
Translate exact mixed-geometry failures into a deterministic reroute set.

Straight hierarchy edges have already survived the global exact prospective
screen, so a straight--straight failure is an invariant violation. For a
straight--routed pair the routed edge yields. For two routed edges the larger
stable hierarchy id yields, which gives serial-equivalent reservation priority
without serial route construction. A self-conflicting routed polyline reroutes
itself.
"""
function _mixed_conflict_reroute_plan(screened, mixed)
    mixed.audit.valid && return (
        hierarchy_edges=Int[],
        witnesses=Dict{Int, Vector{SVector{3, Float64}}}(),
        audit=(valid=true, conflict_pairs=0, reroute_edges=0,
            straight_reservation_invariant=true))
    routed = screened.requires_constrained_fallback
    witnesses = Dict{Int, Vector{SVector{3, Float64}}}()
    function add_witness!(edge::Int, point::SVector{3, Float64})
        1 <= edge <= length(routed) || error(
            "mixed conflict references an invalid hierarchy edge")
        routed[edge] || error(
            "exact mixed certificate found a conflict that cannot be " *
            "resolved by routed-edge replanning (straight edge $(edge))")
        push!(get!(witnesses, edge, SVector{3, Float64}[]), point)
    end
    for primitive32 in mixed.independent_invalid_primitives
        primitive = Int(primitive32)
        edge = Int(mixed.hierarchy_edge_ids[primitive])
        start = _mixed_primitive_point(mixed, primitive, true)
        stop = _mixed_primitive_point(mixed, primitive, false)
        add_witness!(edge, 0.5 * (start + stop))
    end
    function add_pair!(first32::Int32, second32::Int32)
        first = Int(first32)
        second = Int(second32)
        first_edge = Int(mixed.hierarchy_edge_ids[first])
        second_edge = Int(mixed.hierarchy_edge_ids[second])
        first_witness, second_witness =
            _mixed_pair_witnesses(mixed, first, second)
        if first_edge == second_edge
            add_witness!(first_edge, first_witness)
        elseif routed[first_edge] && routed[second_edge]
            if first_edge > second_edge
                add_witness!(first_edge, first_witness)
            else
                add_witness!(second_edge, second_witness)
            end
        elseif routed[first_edge]
            add_witness!(first_edge, first_witness)
        elseif routed[second_edge]
            add_witness!(second_edge, second_witness)
        else
            error("exact mixed certificate found a straight--straight " *
                "hierarchy conflict; the global prospective invariant failed")
        end
        return nothing
    end
    for pair in mixed.incident_conflict_primitive_pairs
        add_pair!(pair[1], pair[2])
    end
    for pair in mixed.nonincident_conflict_primitive_pairs
        add_pair!(pair[1], pair[2])
    end
    edges = sort!(collect(keys(witnesses)))
    isempty(edges) && error(
        "invalid mixed geometry produced no deterministic reroute witness")
    return (
        hierarchy_edges=edges,
        witnesses=witnesses,
        audit=(
            valid=true,
            conflict_pairs=length(mixed.hierarchy_conflict_pairs),
            independent_conflicts=
                length(mixed.independent_invalid_primitives),
            reroute_edges=length(edges),
            priority=:ascending_hierarchy_edge_reservation,
            straight_reservation_invariant=true,
        ),
    )
end

@inline function _voxel_active_point(
        compact::_CompactVoxelRoutingDomain,
        domain::VoxelShellDomain,
        active::Int)
    linear0 = Int(compact.linear_by_active[active]) - 1
    i, j, k = _linear_index_to_subscripts(linear0, compact.dims)
    return voxel_center_cm(domain, i, j, k)
end

@inline function _hierarchy_route_radius_cm(screened, edge::Int)
    radius_cm = 0.5 * screened.diameters_cm[edge]
    isfinite(radius_cm) && radius_cm > 0.0 || error(
        "routed hierarchy edge radius must be finite and positive")
    return radius_cm
end

@inline _hierarchy_route_radius_key(radius_cm::Float64) =
    reinterpret(UInt64, radius_cm)

function _initialize_radius_conditioned_forbidden_edges(
        screened, fallback_edges::Vector{Int})
    forbidden_by_radius = Dict{UInt64, Set{UInt64}}()
    radius_by_key = Dict{UInt64, Float64}()
    for edge in fallback_edges
        radius_cm = _hierarchy_route_radius_cm(screened, edge)
        key = _hierarchy_route_radius_key(radius_cm)
        get!(forbidden_by_radius, key, Set{UInt64}())
        existing = get(radius_by_key, key, radius_cm)
        existing == radius_cm || error(
            "bit-identical radius key decoded to unequal radii")
        radius_by_key[key] = radius_cm
    end
    return forbidden_by_radius, radius_by_key
end

"""
Audit every raw endpoint connector and six-face voxel transition with the
actual Murray radius of its hierarchy edge.

The returned invalid transition keys are intrinsic properties of a radius and
the immutable voxel domain. They may therefore be shared by every route with
that exact radius. Endpoint connectors have no graph transition to remove; a
failed connector is reported separately and must never be hidden by repeated
graph rerouting.
"""
function _audit_owned_route_capsule_domain(
        screened, fallback_edges::Vector{Int}, owned,
        compact::_CompactVoxelRoutingDomain,
        domain::VoxelShellDomain;
        use_gpu::Bool=false,
        gpu_device_count::Int=1)
    pair_count = length(fallback_edges)
    Int(owned.audit.pair_count) == pair_count || error(
        "radius-domain route audit received the wrong pair count")
    length(owned.path_offsets) == pair_count + 1 || error(
        "radius-domain route audit received invalid path offsets")
    point_coordinates = _voxel_active_points_matrix(
        compact, domain, owned.path_active_ids)
    primitive_count = 0
    for route in 1:pair_count
        first_position = Int(owned.path_offsets[route])
        last_position = Int(owned.path_offsets[route + 1]) - 1
        first_position <= last_position || error(
            "radius-domain route audit received an empty path")
        primitive_count += last_position - first_position
        source = SVector{3, Float64}(
            @view screened.starts_cm[fallback_edges[route], :])
        goal = SVector{3, Float64}(
            @view screened.stops_cm[fallback_edges[route], :])
        first_point = SVector{3, Float64}(
            @view point_coordinates[first_position, :])
        last_point = SVector{3, Float64}(
            @view point_coordinates[last_position, :])
        norm(source - first_point) >= DEGENERATE_SEGMENT_LENGTH_CM &&
            (primitive_count += 1)
        norm(goal - last_point) >= DEGENERATE_SEGMENT_LENGTH_CM &&
            (primitive_count += 1)
    end
    starts_cm = Matrix{Float64}(undef, primitive_count, 3)
    stops_cm = similar(starts_cm)
    radii_cm = Vector{Float64}(undef, primitive_count)
    route_by_primitive = Vector{Int32}(undef, primitive_count)
    transition_key = zeros(UInt64, primitive_count)
    connector_kind = zeros(UInt8, primitive_count)
    first_active_by_primitive = zeros(Int32, primitive_count)
    second_active_by_primitive = zeros(Int32, primitive_count)
    primitive = 0
    function append_primitive!(
            start::SVector{3, Float64}, stop::SVector{3, Float64},
            radius_cm::Float64, route::Int, key::UInt64, kind::UInt8,
            first_active::Int=0, second_active::Int=0)
        primitive += 1
        @inbounds begin
            starts_cm[primitive, :] .= start
            stops_cm[primitive, :] .= stop
            radii_cm[primitive] = radius_cm
            route_by_primitive[primitive] = Int32(route)
            transition_key[primitive] = key
            connector_kind[primitive] = kind
            first_active_by_primitive[primitive] = Int32(first_active)
            second_active_by_primitive[primitive] = Int32(second_active)
        end
        return nothing
    end
    for route in 1:pair_count
        edge = fallback_edges[route]
        radius_cm = _hierarchy_route_radius_cm(screened, edge)
        first_position = Int(owned.path_offsets[route])
        last_position = Int(owned.path_offsets[route + 1]) - 1
        source = SVector{3, Float64}(@view screened.starts_cm[edge, :])
        goal = SVector{3, Float64}(@view screened.stops_cm[edge, :])
        first_point = SVector{3, Float64}(
            @view point_coordinates[first_position, :])
        if norm(source - first_point) >= DEGENERATE_SEGMENT_LENGTH_CM
            append_primitive!(source, first_point, radius_cm, route,
                UInt64(0), UInt8(1))
        end
        for position in first_position:(last_position - 1)
            first_active = Int(owned.path_active_ids[position])
            second_active = Int(owned.path_active_ids[position + 1])
            start = SVector{3, Float64}(
                @view point_coordinates[position, :])
            stop = SVector{3, Float64}(
                @view point_coordinates[position + 1, :])
            append_primitive!(start, stop, radius_cm, route,
                _route_undirected_edge_key(first_active, second_active),
                UInt8(0), first_active, second_active)
        end
        last_point = SVector{3, Float64}(
            @view point_coordinates[last_position, :])
        if norm(goal - last_point) >= DEGENERATE_SEGMENT_LENGTH_CM
            append_primitive!(last_point, goal, radius_cm, route,
                UInt64(0), UInt8(2))
        end
    end
    primitive == primitive_count || error(
        "radius-domain route primitive accounting is inconsistent")
    screen = _certified_gpu_capsule_domain_screen(
        domain, starts_cm, stops_cm, radii_cm;
        use_gpu=use_gpu,
        gpu_device_count=gpu_device_count)
    invalid_primitives = findall(!, screen.valid)
    invalid_routes = BitSet()
    connector_routes = BitSet()
    invalid_by_radius = Dict{UInt64, Set{UInt64}}()
    unsafe_node_radius_pairs = Set{Tuple{UInt64, Int32}}()
    for primitive in invalid_primitives
        route = Int(route_by_primitive[primitive])
        push!(invalid_routes, route)
        if connector_kind[primitive] != UInt8(0)
            push!(connector_routes, route)
            continue
        end
        edge = fallback_edges[route]
        radius_key = _hierarchy_route_radius_key(
            _hierarchy_route_radius_cm(screened, edge))
        exclusions = get!(invalid_by_radius, radius_key, Set{UInt64}())
        radius_cm = _hierarchy_route_radius_cm(screened, edge)
        unsafe_endpoint_found = false
        for active32 in (first_active_by_primitive[primitive],
                         second_active_by_primitive[primitive])
            active = Int(active32)
            point = _voxel_active_point(compact, domain, active)
            _capsule_stays_in_voxel_domain(
                domain, point, point, radius_cm) && continue
            unsafe_endpoint_found = true
            push!(unsafe_node_radius_pairs, (radius_key, active32))
            for direction in 1:6
                neighbor = _voxel_neighbor_active_id(
                    compact, active, direction)
                neighbor == 0 && continue
                push!(exclusions,
                    _route_undirected_edge_key(active, neighbor))
            end
        end
        # For a six-face, axis-aligned center-to-center transition, distance
        # to every grid-aligned complement box is minimized at one endpoint.
        # Retain a direct edge exclusion as a fail-closed guard if roundoff or
        # a future non-grid transition violates that stronger identity.
        unsafe_endpoint_found || push!(exclusions, transition_key[primitive])
    end
    return (
        invalid_routes=collect(invalid_routes),
        invalid_connector_routes=collect(connector_routes),
        invalid_transitions_by_radius=invalid_by_radius,
        audit=(
            valid=isempty(invalid_primitives),
            scope=:exact_positive_radius_raw_route_domain_certificate,
            route_count=pair_count,
            primitives=primitive_count,
            invalid_primitives=length(invalid_primitives),
            invalid_routes=length(invalid_routes),
            invalid_endpoint_connector_routes=length(connector_routes),
            invalid_graph_transitions=sum(length, values(invalid_by_radius);
                init=0),
            unsafe_voxel_radius_pairs=length(unsafe_node_radius_pairs),
            six_face_capsule_clearance_reduced_to_endpoint_spheres=true,
            gpu_domain_screen=screen.audit,
            exact_cpu_ambiguity_authority=true,
        ),
    )
end

"""Merge exact domain failures monotonically into every applicable radius."""
function _merge_radius_conditioned_domain_exclusions!(
        forbidden_by_radius::Dict{UInt64, Set{UInt64}},
        radius_by_key::Dict{UInt64, Float64}, invalid_by_radius)
    before = sum(length, values(forbidden_by_radius); init=0)
    for (failed_key, transitions) in invalid_by_radius
        failed_radius = radius_by_key[failed_key]
        for (candidate_key, candidate_radius) in radius_by_key
            candidate_radius >= failed_radius || continue
            union!(forbidden_by_radius[candidate_key], transitions)
        end
    end
    after = sum(length, values(forbidden_by_radius); init=0)
    after > before || isempty(invalid_by_radius) || error(
        "radius-conditioned domain exclusion made no finite progress")
    return (
        added_class_transition_exclusions=after - before,
        class_transition_exclusions=after,
        radius_classes=length(forbidden_by_radius),
        monotone_radius_propagation=true,
    )
end

function _reroute_owned_routes_by_radius(
        owned, route_indices::Vector{Int}, screened,
        fallback_edges::Vector{Int},
        compact::_CompactVoxelRoutingDomain,
        domain::VoxelShellDomain,
        global_forbidden_edges::Set{UInt64},
        forbidden_by_radius::Dict{UInt64, Set{UInt64}};
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        workspace::Union{Nothing, _CertifiedGPUVoxelRouteWorkspace}=nothing)
    routes = sort!(unique!(copy(route_indices)))
    isempty(routes) && return owned, (
        valid=true, radius_batches=0, rerouted_routes=0,
        maximum_mask_transitions=length(global_forbidden_edges))
    grouped = Dict{UInt64, Vector{Int}}()
    radius_by_key = Dict{UInt64, Float64}()
    for route in routes
        1 <= route <= length(fallback_edges) || error(
            "radius-conditioned reroute contains an invalid route")
        radius_cm = _hierarchy_route_radius_cm(
            screened, fallback_edges[route])
        key = _hierarchy_route_radius_key(radius_cm)
        push!(get!(grouped, key, Int[]), route)
        radius_by_key[key] = radius_cm
    end
    ordered_keys = sort!(collect(keys(grouped));
        by=key -> (radius_by_key[key], key))
    maximum_mask_transitions = 0
    result = owned
    for key in ordered_keys
        batch_routes = sort!(grouped[key])
        combined_forbidden = copy(global_forbidden_edges)
        union!(combined_forbidden,
            get(forbidden_by_radius, key, Set{UInt64}()))
        maximum_mask_transitions = max(
            maximum_mask_transitions, length(combined_forbidden))
        replacement_edges = fallback_edges[batch_routes]
        replacement = _certified_owned_voxel_routes(
            compact, domain,
            screened.starts_cm[replacement_edges, :],
            screened.stops_cm[replacement_edges, :];
            use_gpu=use_gpu,
            gpu_device_count=gpu_device_count,
            forbidden_edges=combined_forbidden,
            workspace=workspace)
        result = _replace_owned_route_batch(
            result, batch_routes, replacement)
    end
    return result, (
        valid=true,
        radius_batches=length(ordered_keys),
        rerouted_routes=length(routes),
        maximum_mask_transitions=maximum_mask_transitions,
        exact_float64_radius_classes=true,
        radius_specific_domain_exclusions=true,
        shared_collision_reservations=true,
    )
end

"""
Forbid one previously enabled transition per failed routed hierarchy edge.

For pairwise capsule failures, localization is the exact closest point. A
domain or immutable-obstacle rejection identifies a failed primitive but not a
unique contact point, so its midpoint is used only as a deterministic routing
localizer. The selected transition is the current raw voxel-path segment
closest to those localizers. Removing a current transition guarantees strict
finite-state progress. It is a conservative response to an exact failure: the
edge is never accepted merely because the transition was removed, and every
replacement still receives the complete mixed certificate.
"""
function _forbid_conflict_witness_transitions!(
        forbidden_edges::Set{UInt64}, owned, fallback_edges::Vector{Int},
        plan, compact::_CompactVoxelRoutingDomain,
        domain::VoxelShellDomain)
    route_by_edge = zeros(Int, maximum(fallback_edges; init=0))
    for (route, edge) in enumerate(fallback_edges)
        route_by_edge[edge] = route
    end
    before = length(forbidden_edges)
    selected = Dict{Int, UInt64}()
    for edge in plan.hierarchy_edges
        1 <= edge <= length(route_by_edge) &&
            route_by_edge[edge] != 0 || error(
            "reroute witness does not identify a fallback hierarchy edge")
        route = route_by_edge[edge]
        first_position = Int(owned.path_offsets[route])
        last_position = Int(owned.path_offsets[route + 1]) - 1
        first_position < last_position || error(
            "failed route has no voxel transition to exclude")
        best_key = UInt64(0)
        best_distance = Inf
        best_position = typemax(Int)
        for position in first_position:(last_position - 1)
            first_active = Int(owned.path_active_ids[position])
            second_active = Int(owned.path_active_ids[position + 1])
            key = _route_undirected_edge_key(first_active, second_active)
            key in forbidden_edges && continue
            start = _voxel_active_point(compact, domain, first_active)
            stop = _voxel_active_point(compact, domain, second_active)
            distance = minimum(witness -> norm(witness -
                _closest_point_on_segment_cm(witness, start, stop)),
                plan.witnesses[edge])
            if distance < best_distance ||
                    (distance == best_distance && position < best_position)
                best_key = key
                best_distance = distance
                best_position = position
            end
        end
        best_key != UInt64(0) || error(
            "failed route contains no newly excludable voxel transition")
        push!(forbidden_edges, best_key)
        selected[edge] = best_key
    end
    added = length(forbidden_edges) - before
    added == length(plan.hierarchy_edges) || error(
        "conflict-wave transition exclusion did not make strict progress")
    return (
        selected_edges=selected,
        audit=(valid=true, hierarchy_edges=length(plan.hierarchy_edges),
            transitions_added=added,
            total_forbidden_transitions=length(forbidden_edges),
            selection=:nearest_raw_transition_to_certificate_localizer,
            finite_progress=true),
    )
end

function _pack_owned_hierarchy_voxel_routes(
        screened, fallback_edges::Vector{Int}, owned_routes,
        compact::_CompactVoxelRoutingDomain,
        domain::VoxelShellDomain)
    pair_count = length(fallback_edges)
    owned_routes.audit.valid || error(
        "hierarchy route packing requires certified owned routes")
    owned_routes.audit.pair_count == pair_count || error(
        "hierarchy fallback edge/route counts differ")
    all(edge -> 1 <= edge <= length(screened.start_vertices),
        fallback_edges) || error(
        "hierarchy fallback list contains an invalid edge")
    allunique(fallback_edges) || error(
        "hierarchy fallback list duplicates an edge")
    route_voxel_points = _voxel_active_points_matrix(
        compact, domain, owned_routes.path_active_ids)
    points = SVector{3, Float64}[]
    sizehint!(points, size(route_voxel_points, 1) + 2pair_count)
    offsets = Vector{Int64}(undef, pair_count + 1)
    offsets[1] = 1
    collapsed_connector_points = 0
    for route in 1:pair_count
        edge = fallback_edges[route]
        source = SVector{3, Float64}(
            @view screened.starts_cm[edge, :])
        goal = SVector{3, Float64}(
            @view screened.stops_cm[edge, :])
        push!(points, source)
        first_voxel = Int(owned_routes.path_offsets[route])
        last_voxel = Int(owned_routes.path_offsets[route + 1]) - 1
        first_voxel <= last_voxel || error(
            "hierarchy owned route is empty")
        for voxel_position in first_voxel:last_voxel
            point = SVector{3, Float64}(
                @view route_voxel_points[voxel_position, :])
            if norm(point - last(points)) < DEGENERATE_SEGMENT_LENGTH_CM
                collapsed_connector_points += 1
                continue
            end
            push!(points, point)
        end
        if norm(goal - last(points)) < DEGENERATE_SEGMENT_LENGTH_CM
            points[end] = goal
            collapsed_connector_points += 1
        else
            push!(points, goal)
        end
        route_first = Int(offsets[route])
        length(points) - route_first + 1 >= 2 || error(
            "hierarchy route collapsed below two exact endpoints")
        for position in route_first:(length(points) - 1)
            norm(points[position + 1] - points[position]) >=
                DEGENERATE_SEGMENT_LENGTH_CM || error(
                "hierarchy route packing retained a degenerate segment")
        end
        offsets[route + 1] = Int64(length(points) + 1)
    end
    point_count = length(points)
    points_cm = Matrix{Float64}(undef, point_count, 3)
    for position in 1:point_count
        @inbounds points_cm[position, :] .= points[position]
    end
    maximum_abstract_vertex = max(
        maximum(Int.(screened.start_vertices); init=0),
        maximum(Int.(screened.end_vertices); init=0))
    maximum_abstract_vertex + point_count <= typemax(Int32) || error(
        "hierarchy routed-point topology exceeds Int32")
    point_vertices = Vector{Int32}(undef, point_count)
    route_by_point = Vector{Int32}(undef, point_count)
    for route in 1:pair_count
        edge = fallback_edges[route]
        first_position = Int(offsets[route])
        last_position = Int(offsets[route + 1]) - 1
        for position in first_position:last_position
            point_vertices[position] = if position == first_position
                screened.start_vertices[edge]
            elseif position == last_position
                screened.end_vertices[edge]
            else
                Int32(maximum_abstract_vertex + position)
            end
            route_by_point[position] = Int32(route)
        end
    end
    return (
        points_cm=points_cm,
        path_offsets=offsets,
        point_vertices=point_vertices,
        route_by_point=route_by_point,
        hierarchy_edge_ids=copy(fallback_edges),
        audit=(
            valid=true,
            route_count=pair_count,
            initial_path_points=point_count,
            collapsed_connector_points=collapsed_connector_points,
            exact_endpoint_connectors_materialized=true,
            voxel_center_path_is_not_geometry_authority=true,
        ),
    )
end

@inline function _packed_path_length_cm(points_cm::Matrix{Float64},
        first_position::Int, last_position::Int)
    total = 0.0
    for position in first_position:(last_position - 1)
        total += norm(
            SVector{3, Float64}(@view(points_cm[position + 1, :])) -
            SVector{3, Float64}(@view(points_cm[position, :])))
    end
    return total
end

"""
Compress all voxel routes with logarithmic rounds of independently screened
line-of-sight proposals.

Each round proposes `successor(successor(v))` for every packed route point.
Accepted pointer jumps replace two already valid pieces by one domain- and
anatomy-certified chord. Triangle inequality guarantees nonincreasing length;
immutable-screen equivalence means proposals may be evaluated concurrently.
"""
function _compress_hierarchy_routes_batched(
        packed, screened, domain::VoxelShellDomain;
        obstacle_shards=(),
        grid_cell_size_cm::Float64,
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        maximum_rounds::Int=0)
    packed.audit.valid || error(
        "route compression requires valid packed routes")
    route_count = length(packed.hierarchy_edge_ids)
    length(packed.path_offsets) == route_count + 1 || error(
        "route compression offsets have the wrong length")
    point_count = size(packed.points_cm, 1)
    length(packed.point_vertices) == point_count &&
        length(packed.route_by_point) == point_count || error(
        "route compression point arrays have unequal lengths")
    maximum_path_points = maximum(route ->
        Int(packed.path_offsets[route + 1] -
            packed.path_offsets[route]), 1:route_count; init=0)
    round_limit = maximum_rounds > 0 ? maximum_rounds :
        max(1, ceil(Int, log2(max(maximum_path_points, 2))) + 2)
    successor = zeros(Int64, point_count)
    for route in 1:route_count
        first_position = Int(packed.path_offsets[route])
        last_position = Int(packed.path_offsets[route + 1]) - 1
        for position in first_position:(last_position - 1)
            successor[position] = Int64(position + 1)
        end
    end
    initial_lengths = Float64[
        _packed_path_length_cm(
            packed.points_cm, Int(packed.path_offsets[route]),
            Int(packed.path_offsets[route + 1]) - 1)
        for route in 1:route_count]
    candidate_total = 0
    accepted_total = 0
    rounds = 0
    for round in 1:round_limit
        candidate_positions = Int[]
        candidate_targets = Int[]
        for position in 1:point_count
            middle = Int(successor[position])
            middle == 0 && continue
            target = Int(successor[middle])
            target == 0 && continue
            packed.route_by_point[position] ==
                packed.route_by_point[target] || error(
                "route compression successor crossed a route boundary")
            push!(candidate_positions, position)
            push!(candidate_targets, target)
        end
        isempty(candidate_positions) && break
        rounds = round
        candidate_count = length(candidate_positions)
        candidate_total += candidate_count
        starts_cm = packed.points_cm[candidate_positions, :]
        stops_cm = packed.points_cm[candidate_targets, :]
        radii_cm = Vector{Float64}(undef, candidate_count)
        start_vertices = packed.point_vertices[candidate_positions]
        end_vertices = packed.point_vertices[candidate_targets]
        for candidate in 1:candidate_count
            route = Int(packed.route_by_point[candidate_positions[candidate]])
            edge = packed.hierarchy_edge_ids[route]
            radii_cm[candidate] = 0.5 * screened.diameters_cm[edge]
        end
        result = _certified_independent_segment_obstacle_screen(
            starts_cm, stops_cm, radii_cm,
            start_vertices, end_vertices;
            domain=domain,
            obstacle_shards=obstacle_shards,
            grid_cell_size_cm=grid_cell_size_cm,
            use_gpu=use_gpu,
            gpu_device_count=gpu_device_count,
            domain_use_gpu=use_gpu)
        accepted = findall(result.valid)
        for candidate in accepted
            successor[candidate_positions[candidate]] =
                Int64(candidate_targets[candidate])
        end
        accepted_total += length(accepted)
        isempty(accepted) && break
    end

    compressed_points = SVector{3, Float64}[]
    compressed_vertices = Int32[]
    compressed_routes = Int32[]
    offsets = Vector{Int64}(undef, route_count + 1)
    offsets[1] = 1
    for route in 1:route_count
        position = Int(packed.path_offsets[route])
        last_position = Int(packed.path_offsets[route + 1]) - 1
        traversed = 0
        while true
            push!(compressed_points,
                SVector{3, Float64}(@view packed.points_cm[position, :]))
            push!(compressed_vertices, packed.point_vertices[position])
            push!(compressed_routes, Int32(route))
            position == last_position && break
            next_position = Int(successor[position])
            position < next_position <= last_position || error(
                "route compression successor is not strictly forward")
            position = next_position
            traversed += 1
            traversed <= point_count || error(
                "route compression successor chain contains a cycle")
        end
        offsets[route + 1] = Int64(length(compressed_points) + 1)
    end
    points_cm = Matrix{Float64}(undef, length(compressed_points), 3)
    for position in eachindex(compressed_points)
        @inbounds points_cm[position, :] .= compressed_points[position]
    end
    final_lengths = Float64[
        _packed_path_length_cm(
            points_cm, Int(offsets[route]), Int(offsets[route + 1]) - 1)
        for route in 1:route_count]
    all(route -> final_lengths[route] <= initial_lengths[route] +
            4096eps(Float64) * max(initial_lengths[route], 1.0),
        1:route_count) || error(
        "line-of-sight route compression increased path length")
    tortuosities = Float64[]
    for route in 1:route_count
        edge = packed.hierarchy_edge_ids[route]
        chord = norm(
            SVector{3, Float64}(@view(screened.stops_cm[edge, :])) -
            SVector{3, Float64}(@view(screened.starts_cm[edge, :])))
        push!(tortuosities, final_lengths[route] / chord)
    end
    return (
        points_cm=points_cm,
        path_offsets=offsets,
        point_vertices=compressed_vertices,
        route_by_point=compressed_routes,
        hierarchy_edge_ids=copy(packed.hierarchy_edge_ids),
        audit=(
            valid=true,
            route_count=route_count,
            initial_path_points=point_count,
            compressed_path_points=length(compressed_points),
            compression_ratio=length(compressed_points) / point_count,
            shortcut_rounds=rounds,
            shortcut_candidates=candidate_total,
            shortcut_candidates_accepted=accepted_total,
            initial_total_length_cm=sum(initial_lengths; init=0.0),
            compressed_total_length_cm=sum(final_lengths; init=0.0),
            p50_tortuosity=quantile(copy(tortuosities), 0.50),
            p95_tortuosity=quantile(copy(tortuosities), 0.95),
            maximum_tortuosity=maximum(tortuosities),
            length_nonincreasing_by_triangle_inequality=true,
            gpu_bulk_shortcut_screen=use_gpu,
        ),
    )
end

function _flatten_mixed_hierarchy_geometry(screened, routed)
    edge_count = length(screened.start_vertices)
    fallback_edges = Int.(routed.hierarchy_edge_ids)
    fallback_route = zeros(Int, edge_count)
    for (route, edge) in enumerate(fallback_edges)
        1 <= edge <= edge_count || error(
            "mixed hierarchy route references an invalid edge")
        fallback_route[edge] == 0 || error(
            "mixed hierarchy duplicated a routed edge")
        fallback_route[edge] = route
    end
    all(edge -> screened.selected[edge] !=
            screened.requires_constrained_fallback[edge], 1:edge_count) ||
        error("mixed hierarchy edges must be exactly straight or routed")
    all(edge -> screened.selected[edge] || fallback_route[edge] != 0,
        1:edge_count) || error(
        "mixed hierarchy lacks a route for a rejected straight edge")
    primitive_count = count(screened.selected)
    for route in eachindex(fallback_edges)
        primitive_count += Int(routed.path_offsets[route + 1] -
            routed.path_offsets[route] - 1)
    end
    starts_cm = Matrix{Float64}(undef, primitive_count, 3)
    stops_cm = similar(starts_cm)
    radii_cm = Vector{Float64}(undef, primitive_count)
    start_vertices = Vector{Int32}(undef, primitive_count)
    end_vertices = similar(start_vertices)
    hierarchy_edge_ids = Vector{Int32}(undef, primitive_count)
    primitive = 0
    for edge in 1:edge_count
        if screened.selected[edge]
            primitive += 1
            @inbounds begin
                starts_cm[primitive, :] .= screened.starts_cm[edge, :]
                stops_cm[primitive, :] .= screened.stops_cm[edge, :]
                start_vertices[primitive] = screened.start_vertices[edge]
                end_vertices[primitive] = screened.end_vertices[edge]
            end
            radii_cm[primitive] = 0.5 * screened.diameters_cm[edge]
            hierarchy_edge_ids[primitive] = Int32(edge)
            continue
        end
        route = fallback_route[edge]
        first_position = Int(routed.path_offsets[route])
        last_position = Int(routed.path_offsets[route + 1]) - 1
        for position in first_position:(last_position - 1)
            primitive += 1
            @inbounds begin
                starts_cm[primitive, :] .= routed.points_cm[position, :]
                stops_cm[primitive, :] .= routed.points_cm[position + 1, :]
                start_vertices[primitive] = routed.point_vertices[position]
                end_vertices[primitive] = routed.point_vertices[position + 1]
            end
            radii_cm[primitive] = 0.5 * screened.diameters_cm[edge]
            hierarchy_edge_ids[primitive] = Int32(edge)
        end
    end
    primitive == primitive_count || error(
        "mixed hierarchy primitive accounting is inconsistent")
    return (
        starts_cm=starts_cm,
        stops_cm=stops_cm,
        radii_cm=radii_cm,
        start_vertices=start_vertices,
        end_vertices=end_vertices,
        hierarchy_edge_ids=hierarchy_edge_ids,
    )
end

function _certify_mixed_hierarchy_geometry(
        screened, routed, domain::VoxelShellDomain;
        obstacle_shards=(),
        grid_cell_size_cm::Float64,
        use_gpu::Bool=false,
        gpu_device_count::Int=1)
    geometry = _flatten_mixed_hierarchy_geometry(screened, routed)
    independent = _certified_independent_segment_obstacle_screen(
        geometry.starts_cm, geometry.stops_cm, geometry.radii_cm,
        geometry.start_vertices, geometry.end_vertices;
        domain=domain,
        obstacle_shards=obstacle_shards,
        grid_cell_size_cm=grid_cell_size_cm,
        use_gpu=use_gpu,
        gpu_device_count=gpu_device_count,
        domain_use_gpu=use_gpu)
    incident = _audit_incident_segment_clearance(
        geometry.starts_cm, geometry.stops_cm, geometry.radii_cm,
        geometry.start_vertices, geometry.end_vertices)
    nonincident = _certified_gpu_nonincident_segment_conflicts(
        geometry.starts_cm, geometry.stops_cm, geometry.radii_cm,
        geometry.start_vertices, geometry.end_vertices;
        grid_cell_size_cm=grid_cell_size_cm,
        use_gpu=use_gpu,
        gpu_device_count=gpu_device_count)
    independent_invalid_primitives = Int32.(findall(!, independent.valid))
    incident_primitive_pairs = Tuple{Int32, Int32}[
        (first, second) for (first, second) in incident.invalid_pairs]
    nonincident_primitive_pairs = Tuple{Int32, Int32}[
        (nonincident.pair_first[pair], nonincident.pair_second[pair])
        for pair in eachindex(nonincident.pair_first)]
    independent_conflicting_edges = BitSet()
    conflicting_edges = BitSet()
    hierarchy_conflict_pairs = Set{Tuple{Int, Int}}()
    for primitive in independent_invalid_primitives
        edge = Int(geometry.hierarchy_edge_ids[Int(primitive)])
        push!(independent_conflicting_edges, edge)
        push!(conflicting_edges, edge)
    end
    for (first32, second32) in incident_primitive_pairs
        first_edge = Int(geometry.hierarchy_edge_ids[Int(first32)])
        second_edge = Int(geometry.hierarchy_edge_ids[Int(second32)])
        push!(conflicting_edges, first_edge)
        push!(conflicting_edges, second_edge)
        push!(hierarchy_conflict_pairs, minmax(first_edge, second_edge))
    end
    for (first32, second32) in nonincident_primitive_pairs
        first_edge = Int(geometry.hierarchy_edge_ids[Int(first32)])
        second_edge = Int(geometry.hierarchy_edge_ids[Int(second32)])
        push!(conflicting_edges, first_edge)
        push!(conflicting_edges, second_edge)
        push!(hierarchy_conflict_pairs, minmax(first_edge, second_edge))
    end
    valid = isempty(conflicting_edges)
    return merge(geometry, (
        independent_invalid_primitives=independent_invalid_primitives,
        incident_conflict_primitive_pairs=incident_primitive_pairs,
        nonincident_conflict_primitive_pairs=nonincident_primitive_pairs,
        independent_conflicting_hierarchy_edges=
            collect(independent_conflicting_edges),
        hierarchy_conflict_pairs=sort!(collect(hierarchy_conflict_pairs)),
        conflicting_hierarchy_edges=collect(conflicting_edges),
        audit=(
            valid=valid,
            scope=:complete_mixed_hierarchy_domain_capsule_certificate,
            hierarchy_edges=length(screened.start_vertices),
            straight_edges=count(screened.selected),
            routed_edges=length(routed.hierarchy_edge_ids),
            path_primitives=length(geometry.radii_cm),
            independent_rejected_primitives=count(!, independent.valid),
            invalid_incident_pairs=incident.audit.invalid_incident_pairs,
            nonincident_conflict_pairs=
                nonincident.audit.exact_conflict_pairs,
            conflicting_hierarchy_edges=length(conflicting_edges),
            domain_and_immutable_obstacles=independent.audit,
            connected_lumen=incident.audit,
            nonincident_capsules=nonincident.audit,
            topology_unchanged=true,
            exact_cpu_positive_authority=true,
        ),
    ))
end

function _mixed_hierarchy_route_lookup(screened, routed)
    edge_count = length(screened.start_vertices)
    lookup = zeros(Int, edge_count)
    for (route, edge_raw) in enumerate(routed.hierarchy_edge_ids)
        edge = Int(edge_raw)
        1 <= edge <= edge_count || error(
            "mixed hierarchy materializer received an invalid route edge")
        lookup[edge] == 0 || error(
            "mixed hierarchy materializer received duplicate route geometry")
        lookup[edge] = route
    end
    return lookup
end

"""
Append one fully certified straight/routed hierarchy in a single linear pass.

All construction choices are immutable before entry. The routine allocates the
final storage bound, emits polyline subdivisions, maps abstract hierarchy
vertices to tree vertices, and performs one topology/Murray recomputation. It
does not run A*, rebuild a collision index, or serialize a pending schedule.
"""
function _bulk_append_certified_mixed_hierarchy!(
        tree::GrowthTree, screened, routed, mixed,
        portal_tree_vertices;
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf,
        max_segment_length_cm::Float64=0.05,
        require_obstacle_certificate::Bool=true)
    screened.audit.valid || error(
        "mixed hierarchy materialization requires a valid hierarchy proposal")
    screened.hierarchy_audit.valid &&
        screened.hierarchy_audit.topology_binary || error(
        "mixed hierarchy materialization requires certified binary topology")
    routed.audit.valid || error(
        "mixed hierarchy materialization requires certified route packing")
    mixed.audit.valid || error(
        "mixed hierarchy materialization refuses conflicting routed geometry")
    require_obstacle_certificate &&
        mixed.audit.domain_and_immutable_obstacles.source_obstacle_shards < 1 &&
        error("mixed hierarchy materialization requires anatomy obstacles")
    isfinite(max_segment_length_cm) &&
        max_segment_length_cm >= DEGENERATE_SEGMENT_LENGTH_CM || error(
        "mixed hierarchy maximum segment length is invalid")
    edge_count = length(screened.start_vertices)
    all(length(values) == edge_count for values in (
        screened.end_vertices, screened.terminal_counts,
        screened.diameters_cm, screened.terminal_edges,
        screened.selected, screened.requires_constrained_fallback)) || error(
        "mixed hierarchy proposal arrays have unequal lengths")
    all(edge -> screened.selected[edge] !=
            screened.requires_constrained_fallback[edge], 1:edge_count) ||
        error("mixed hierarchy edge is not exclusively straight or routed")
    route_lookup = _mixed_hierarchy_route_lookup(screened, routed)
    all(edge -> screened.selected[edge] || route_lookup[edge] != 0,
        1:edge_count) || error(
        "mixed hierarchy materializer lacks fallback route geometry")

    portal_vertex_count = screened.hierarchy_audit.portal_vertex_count
    actual_portals = Int.(portal_tree_vertices)
    length(actual_portals) == portal_vertex_count &&
        allunique(actual_portals) &&
        all(vertex -> 1 <= vertex <= length(tree.vertices), actual_portals) ||
        error("mixed hierarchy portal map is invalid")
    for vertex in actual_portals
        length(tree.children[vertex]) <= 1 || error(
            "mixed hierarchy portal already has binary outdegree")
    end
    maximum_abstract_vertex = max(
        maximum(Int.(screened.start_vertices); init=0),
        maximum(Int.(screened.end_vertices); init=0))
    abstract_to_tree = zeros(Int, maximum_abstract_vertex)
    for portal in 1:portal_vertex_count
        abstract_to_tree[portal] = actual_portals[portal]
    end

    function edge_points(edge::Int)
        if screened.selected[edge]
            return (
                SVector{3, Float64}(@view(screened.starts_cm[edge, :])),
                SVector{3, Float64}(@view(screened.stops_cm[edge, :])))
        end
        route = route_lookup[edge]
        first_position = Int(routed.path_offsets[route])
        last_position = Int(routed.path_offsets[route + 1]) - 1
        return (SVector{3, Float64}(
            @view routed.points_cm[position, :])
            for position in first_position:last_position)
    end

    edge_primitive_subdivisions = Vector{Vector{Int}}(undef, edge_count)
    appended_segment_count = 0
    for edge in 1:edge_count
        points = collect(edge_points(edge))
        length(points) >= 2 || error(
            "mixed hierarchy edge $(edge) has fewer than two points")
        start_scale = max(norm(points[1]),
            norm(SVector{3, Float64}(@view(screened.starts_cm[edge, :]))),
            1.0)
        stop_scale = max(norm(points[end]),
            norm(SVector{3, Float64}(@view(screened.stops_cm[edge, :]))),
            1.0)
        norm(points[1] - SVector{3, Float64}(
            @view(screened.starts_cm[edge, :]))) <=
                4096eps(Float64) * start_scale || error(
            "mixed hierarchy route moved edge $(edge) start")
        norm(points[end] - SVector{3, Float64}(
            @view(screened.stops_cm[edge, :]))) <=
                4096eps(Float64) * stop_scale || error(
            "mixed hierarchy route moved edge $(edge) stop")
        subdivisions = Vector{Int}(undef, length(points) - 1)
        for primitive in eachindex(subdivisions)
            length_cm = norm(points[primitive + 1] - points[primitive])
            length_cm >= DEGENERATE_SEGMENT_LENGTH_CM || error(
                "mixed hierarchy route has a degenerate primitive")
            count = max(1, ceil(Int, length_cm / max_segment_length_cm))
            length_cm / count >= DEGENERATE_SEGMENT_LENGTH_CM || error(
                "mixed hierarchy subdivision would be degenerate")
            subdivisions[primitive] = count
            appended_segment_count = Base.checked_add(
                appended_segment_count, count)
        end
        edge_primitive_subdivisions[edge] = subdivisions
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
            "mixed hierarchy edge $(edge) precedes its parent")
        1 <= abstract_end <= maximum_abstract_vertex &&
            abstract_to_tree[abstract_end] == 0 || error(
            "mixed hierarchy endpoint has two parents")
        previous_vertex = abstract_to_tree[abstract_start]
        points = collect(edge_points(edge))
        norm(tree.vertices[previous_vertex] - points[1]) <=
            4096eps(Float64) * max(norm(points[1]), 1.0) || error(
            "mixed hierarchy parent coordinate does not match the tree")
        length(tree.children[previous_vertex]) < 2 || error(
            "mixed hierarchy append would violate binary topology")
        label = screened.selected[edge] ?
            "gpu_global_murray_hierarchy" :
            "gpu_global_murray_hierarchy_routed"
        for primitive in 1:(length(points) - 1)
            start_point = points[primitive]
            stop_point = points[primitive + 1]
            subdivisions = edge_primitive_subdivisions[edge][primitive]
            for subdivision in 1:subdivisions
                fraction = subdivision / subdivisions
                point = subdivision == subdivisions ? stop_point :
                    start_point + fraction * (stop_point - start_point)
                norm(point - tree.vertices[previous_vertex]) >=
                    DEGENERATE_SEGMENT_LENGTH_CM || error(
                    "mixed hierarchy emitted a degenerate stored segment")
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
                push!(tree.segment_label, label)
                push!(tree.is_xcat, false)
                push!(tree.children[previous_vertex], vertex)
                previous_vertex = vertex
            end
        end
        abstract_to_tree[abstract_end] = previous_vertex
        if screened.terminal_edges[edge]
            terminal = abstract_end - terminal_count
            1 <= terminal <= terminal_count || error(
                "mixed hierarchy terminal encoding is invalid")
            terminal_tree_vertices[terminal] == 0 || error(
                "mixed hierarchy duplicated a terminal")
            terminal_tree_vertices[terminal] = previous_vertex
        end
    end
    all(!=(0), terminal_tree_vertices) || error(
        "mixed hierarchy did not materialize every terminal")
    length(tree.vertices) == old_vertex_count + appended_segment_count &&
        length(tree.segment_start) ==
            old_segment_count + appended_segment_count || error(
        "mixed hierarchy append accounting is inconsistent")
    _recompute_hierarchical_terminal_counts!(tree;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
    assert_tree_topology!(tree)
    all(vertex -> isempty(tree.children[vertex]), terminal_tree_vertices) ||
        error("mixed hierarchy terminal map contains a nonleaf")
    return (
        terminal_tree_vertices=terminal_tree_vertices,
        abstract_to_tree_vertices=abstract_to_tree,
        audit=(
            valid=true,
            hierarchy_edges=edge_count,
            straight_edges=count(screened.selected),
            routed_edges=count(screened.requires_constrained_fallback),
            appended_segments=appended_segment_count,
            appended_vertices=appended_segment_count,
            route_fields=hasproperty(routed, :owned_route_audit) ?
                routed.owned_route_audit.fields_solved : 0,
            per_edge_astar_searches=0,
            incremental_collision_rebuilds=0,
            one_shot_topology_and_murray_revalidation=true,
        ),
    )
end

function _empty_routed_hierarchy_geometry()
    return (
        points_cm=zeros(Float64, 0, 3),
        path_offsets=Int64[1],
        point_vertices=Int32[],
        route_by_point=Int32[],
        hierarchy_edge_ids=Int[],
        audit=(valid=true, route_count=0,
            compressed_path_points=0, shortcut_rounds=0,
            raw_shortcut_rollbacks=0),
    )
end

"""
Route and certify all fallback hierarchy edges as deterministic GPU waves.

The compact voxel graph stays resident across the initial owned-source solve
and every conflict replan. Each round compresses all current paths in bulk,
rolls back shortcuts implicated by the exact mixed certificate, and only then
removes one enabled raw transition per still-conflicting routed edge. The next
field solves all such edges together. CPU work never proposes geometry: it
proves Bellman fields, resolves exact collision positives, chooses stable
reservation priority, and authorizes the final all-or-nothing batch.
"""
function _route_certified_global_fallback_hierarchy(
        screened, fallback_edges::Vector{Int},
        compact::_CompactVoxelRoutingDomain,
        domain::VoxelShellDomain;
        obstacle_shards=(),
        grid_cell_size_cm::Float64,
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        maximum_reroute_waves::Int=64,
        workspace::Union{Nothing, _CertifiedGPUVoxelRouteWorkspace}=nothing)
    isempty(fallback_edges) && error(
        "global fallback router requires at least one routed edge")
    maximum_reroute_waves >= 0 || error(
        "global fallback reroute-wave bound must be nonnegative")
    all(edge -> screened.requires_constrained_fallback[edge],
        fallback_edges) || error(
        "global fallback router received a straight hierarchy edge")
    allunique(fallback_edges) || error(
        "global fallback router received duplicate hierarchy edges")
    route_by_edge = zeros(Int, length(screened.start_vertices))
    for (route, edge) in enumerate(fallback_edges)
        route_by_edge[edge] = route
    end
    source_points_cm = screened.starts_cm[fallback_edges, :]
    goal_points_cm = screened.stops_cm[fallback_edges, :]
    # Collision reservations apply to every radius. Domain exclusions do not:
    # a transition proved too narrow for a proximal edge may remain legal for
    # a distal edge, so those finite-lumen facts live in exact radius classes.
    forbidden_edges = Set{UInt64}()
    forbidden_by_radius, radius_by_key =
        _initialize_radius_conditioned_forbidden_edges(
            screened, fallback_edges)
    owned = _certified_owned_voxel_routes(
        compact, domain, source_points_cm, goal_points_cm;
        use_gpu=use_gpu,
        gpu_device_count=gpu_device_count,
        forbidden_edges=forbidden_edges,
        workspace=workspace)
    route_obstacles = (
        obstacle_shards...,
        _accepted_straight_hierarchy_obstacle_shard(screened))
    mixed_conflict_history = Int[]
    shortcut_rollback_history = Int[]
    rerouted_edge_history = Vector{Vector{Int}}()
    forbidden_transition_history = Int[]
    radius_domain_invalid_history = Int[]
    radius_domain_rerouted_edge_history = Vector{Vector{Int}}()
    radius_domain_forbidden_transition_history = Int[]
    radius_domain_batch_history = Int[]
    last_routed = nothing
    last_mixed = nothing
    for wave in 0:maximum_reroute_waves
        radius_domain = _audit_owned_route_capsule_domain(
            screened, fallback_edges, owned, compact, domain;
            use_gpu=use_gpu,
            gpu_device_count=gpu_device_count)
        push!(radius_domain_invalid_history,
            radius_domain.audit.invalid_primitives)
        if !isempty(radius_domain.invalid_connector_routes)
            hierarchy_edges = fallback_edges[
                radius_domain.invalid_connector_routes]
            error("positive-radius endpoint connector is outside the voxel " *
                "domain for hierarchy edge(s) $(hierarchy_edges); changing " *
                "voxel transitions cannot repair this portal, so " *
                "construction fails closed")
        end
        if !radius_domain.audit.valid
            if wave == maximum_reroute_waves
                last_routed = _pack_owned_hierarchy_voxel_routes(
                    screened, fallback_edges, owned, compact, domain)
                last_mixed = _certify_mixed_hierarchy_geometry(
                    screened, last_routed, domain;
                    obstacle_shards=obstacle_shards,
                    grid_cell_size_cm=grid_cell_size_cm,
                    use_gpu=use_gpu,
                    gpu_device_count=gpu_device_count)
                break
            end
            merge_audit = _merge_radius_conditioned_domain_exclusions!(
                forbidden_by_radius, radius_by_key,
                radius_domain.invalid_transitions_by_radius)
            reroute_indices = radius_domain.invalid_routes
            owned, radius_batch_audit = _reroute_owned_routes_by_radius(
                owned, reroute_indices, screened, fallback_edges,
                compact, domain, forbidden_edges, forbidden_by_radius;
                use_gpu=use_gpu,
                gpu_device_count=gpu_device_count,
                workspace=workspace)
            push!(radius_domain_rerouted_edge_history,
                copy(fallback_edges[reroute_indices]))
            push!(radius_domain_forbidden_transition_history,
                merge_audit.class_transition_exclusions)
            push!(radius_domain_batch_history,
                radius_batch_audit.radius_batches)
            continue
        end
        packed = _pack_owned_hierarchy_voxel_routes(
            screened, fallback_edges, owned, compact, domain)
        compressed = _compress_hierarchy_routes_batched(
            packed, screened, domain;
            obstacle_shards=route_obstacles,
            grid_cell_size_cm=grid_cell_size_cm,
            use_gpu=use_gpu,
            gpu_device_count=gpu_device_count)
        routed = compressed
        mixed = _certify_mixed_hierarchy_geometry(
            screened, routed, domain;
            obstacle_shards=obstacle_shards,
            grid_cell_size_cm=grid_cell_size_cm,
            use_gpu=use_gpu,
            gpu_device_count=gpu_device_count)
        push!(mixed_conflict_history,
            mixed.audit.conflicting_hierarchy_edges)
        raw_rollback_count = 0
        if !mixed.audit.valid
            shortcut_plan = _mixed_conflict_reroute_plan(screened, mixed)
            use_raw = falses(length(fallback_edges))
            for edge in shortcut_plan.hierarchy_edges
                route = route_by_edge[edge]
                route != 0 || error(
                    "shortcut rollback selected a nonfallback edge")
                use_raw[route] = true
            end
            raw_rollback_count = count(use_raw)
            routed = _select_routed_geometry(compressed, packed, use_raw)
            mixed = _certify_mixed_hierarchy_geometry(
                screened, routed, domain;
                obstacle_shards=obstacle_shards,
                grid_cell_size_cm=grid_cell_size_cm,
                use_gpu=use_gpu,
                gpu_device_count=gpu_device_count)
            push!(mixed_conflict_history,
                mixed.audit.conflicting_hierarchy_edges)
        end
        push!(shortcut_rollback_history, raw_rollback_count)
        last_routed = routed
        last_mixed = mixed
        if mixed.audit.valid
            final_owned_audit = merge(owned.audit, (
                forbidden_route_edges=length(forbidden_edges),
                reroute_waves=length(rerouted_edge_history),
            ))
            conflict_wave_audit = (
                valid=true,
                status=:certified,
                maximum_reroute_waves=maximum_reroute_waves,
                reroute_waves=length(rerouted_edge_history),
                mixed_conflict_history=mixed_conflict_history,
                shortcut_rollback_history=shortcut_rollback_history,
                rerouted_edge_history=rerouted_edge_history,
                forbidden_transition_history=forbidden_transition_history,
                forbidden_transitions=length(forbidden_edges),
                radius_domain_invalid_history=radius_domain_invalid_history,
                radius_domain_rerouted_edge_history=
                    radius_domain_rerouted_edge_history,
                radius_domain_forbidden_transition_history=
                    radius_domain_forbidden_transition_history,
                radius_domain_batch_history=radius_domain_batch_history,
                radius_domain_reroute_waves=
                    length(radius_domain_rerouted_edge_history),
                radius_classes=length(forbidden_by_radius),
                radius_conditioned_forbidden_transitions=sum(
                    length, values(forbidden_by_radius); init=0),
                positive_radius_voxel_routes_certified=true,
                graph_uploaded_once_per_epoch=
                    use_gpu && workspace !== nothing,
                one_transition_per_failed_route_per_wave=true,
                finite_state_progress=true,
                exact_final_mixed_certificate=true,
            )
            return (
                routed=merge(routed, (
                    owned_route_audit=final_owned_audit,
                    initial_pack_audit=packed.audit,
                    conflict_wave_audit=conflict_wave_audit,
                    audit=merge(routed.audit, (
                        valid=true,
                        conflict_waves=conflict_wave_audit,
                    )),
                )),
                mixed=mixed,
                forbidden_edges=forbidden_edges,
                forbidden_edges_by_radius=forbidden_by_radius,
                audit=conflict_wave_audit,
            )
        end
        wave == maximum_reroute_waves && break
        reroute_plan = _mixed_conflict_reroute_plan(screened, mixed)
        exclusion = _forbid_conflict_witness_transitions!(
            forbidden_edges, owned, fallback_edges, reroute_plan,
            compact, domain)
        reroute_indices = sort!(Int[route_by_edge[edge]
            for edge in reroute_plan.hierarchy_edges])
        all(!=(0), reroute_indices) || error(
            "conflict wave selected a nonfallback hierarchy edge")
        owned, _ = _reroute_owned_routes_by_radius(
            owned, reroute_indices, screened, fallback_edges,
            compact, domain, forbidden_edges, forbidden_by_radius;
            use_gpu=use_gpu,
            gpu_device_count=gpu_device_count,
            workspace=workspace)
        push!(rerouted_edge_history,
            copy(reroute_plan.hierarchy_edges))
        push!(forbidden_transition_history,
            exclusion.audit.total_forbidden_transitions)
    end
    conflict_wave_audit = (
        valid=false,
        status=:reroute_wave_bound_exhausted,
        maximum_reroute_waves=maximum_reroute_waves,
        reroute_waves=length(rerouted_edge_history),
        mixed_conflict_history=mixed_conflict_history,
        shortcut_rollback_history=shortcut_rollback_history,
        rerouted_edge_history=rerouted_edge_history,
        forbidden_transition_history=forbidden_transition_history,
        forbidden_transitions=length(forbidden_edges),
        radius_domain_invalid_history=radius_domain_invalid_history,
        radius_domain_rerouted_edge_history=
            radius_domain_rerouted_edge_history,
        radius_domain_forbidden_transition_history=
            radius_domain_forbidden_transition_history,
        radius_domain_batch_history=radius_domain_batch_history,
        radius_domain_reroute_waves=
            length(radius_domain_rerouted_edge_history),
        radius_classes=length(forbidden_by_radius),
        radius_conditioned_forbidden_transitions=sum(
            length, values(forbidden_by_radius); init=0),
        positive_radius_voxel_routes_certified=false,
        graph_uploaded_once_per_epoch=use_gpu && workspace !== nothing,
        one_transition_per_failed_route_per_wave=true,
        finite_state_progress=true,
        exact_final_mixed_certificate=false,
    )
    return (
        routed=merge(last_routed, (
            owned_route_audit=owned.audit,
            conflict_wave_audit=conflict_wave_audit,
            audit=merge(last_routed.audit, (
                valid=false, conflict_waves=conflict_wave_audit)),
        )),
        mixed=last_mixed,
        forbidden_edges=forbidden_edges,
        forbidden_edges_by_radius=forbidden_by_radius,
        audit=conflict_wave_audit,
    )
end

"""
Prepare one complete routed global descendant epoch without mutating the tree.

The return value is materializable only when `audit.ready_for_materialization`
is true. A failed mixed certificate reports the exact hierarchy edge ids that
need the next GPU reservation/reroute wave; it never accepts a partial tree.
"""
function _prepare_global_routed_descendant_hierarchy(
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
        gpu_device_count::Int=1,
        maximum_reroute_waves::Int=64)
    prepared = _prepare_global_descendant_hierarchy(
        tree, pending, planned_frontier_points_cm, domain;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm,
        minimum_branch_length_cm=minimum_branch_length_cm,
        minimum_branch_length_to_diameter_ratio=
            minimum_branch_length_to_diameter_ratio,
        clearance_grid_cell_size_cm=clearance_grid_cell_size_cm,
        external_collision_obstacles=external_collision_obstacles,
        reserved_outlet_points_cm=reserved_outlet_points_cm,
        reserved_outlet_radii_cm=reserved_outlet_radii_cm,
        use_gpu=use_gpu,
        gpu_device_count=gpu_device_count)
    screened = prepared.screened
    fallback_edges = findall(screened.requires_constrained_fallback)
    compact = _compact_voxel_routing_domain(domain)
    routed, mixed, conflict_wave_audit = if isempty(fallback_edges)
        empty_routed = _empty_routed_hierarchy_geometry()
        empty_mixed = _certify_mixed_hierarchy_geometry(
            screened, empty_routed, domain;
            obstacle_shards=prepared.obstacle_shards,
            grid_cell_size_cm=clearance_grid_cell_size_cm,
            use_gpu=use_gpu,
            gpu_device_count=gpu_device_count)
        empty_audit = (valid=empty_mixed.audit.valid,
            status=:no_fallback_routes, reroute_waves=0,
            forbidden_transitions=0,
            exact_final_mixed_certificate=empty_mixed.audit.valid)
        (empty_routed, empty_mixed, empty_audit)
    else
        workspace = use_gpu ?
            _init_certified_gpu_voxel_route_workspace(compact) : nothing
        try
            routing = _route_certified_global_fallback_hierarchy(
                screened, fallback_edges, compact, domain;
                obstacle_shards=prepared.obstacle_shards,
                grid_cell_size_cm=clearance_grid_cell_size_cm,
                use_gpu=use_gpu,
                gpu_device_count=gpu_device_count,
                maximum_reroute_waves=maximum_reroute_waves,
                workspace=workspace)
            (routing.routed, routing.mixed, routing.audit)
        finally
            workspace === nothing ||
                _free_certified_gpu_voxel_route_workspace!(workspace)
        end
    end
    return merge(prepared, (
        routed=routed,
        mixed_geometry=mixed,
        audit=merge(prepared.audit, (
            valid=prepared.audit.valid && mixed.audit.valid,
            fallback_route_count=length(fallback_edges),
            mixed_geometry=mixed.audit,
            conflict_waves=conflict_wave_audit,
            ready_for_materialization=mixed.audit.valid,
            construction_mutated=false,
        )),
    ))
end
