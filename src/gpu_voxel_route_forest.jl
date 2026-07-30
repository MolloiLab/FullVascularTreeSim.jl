"""
Compact, certified six-face voxel route forests.

The full myocardial mask is sparse. A dense linear-to-active lookup gives
constant-time six-neighbor traversal while all per-node state is stored only
for foreground voxels. CUDA proposes one multi-source breadth-first distance
field for millions of local routes at once. Integer CPU Bellman inequalities
and strictly descending predecessor chains remain the authority.
"""

struct _CompactVoxelRoutingDomain
    dims::NTuple{3, Int}
    active_id_by_linear::Vector{Int32}
    linear_by_active::Vector{Int32}
end

mutable struct _CertifiedGPUVoxelRouteWorkspace
    compact::_CompactVoxelRoutingDomain
    state::Any
    edge_enabled::Union{Nothing, Vector{UInt8}}
    closed::Bool
end

function _init_certified_gpu_voxel_route_workspace(
        compact::_CompactVoxelRoutingDomain)
    gpu_available() || error(
        "persistent voxel route fields require a loaded functional GPU backend")
    state = _gpu_init_voxel_route_field_state(
        compact.active_id_by_linear,
        compact.linear_by_active,
        compact.dims)
    return _CertifiedGPUVoxelRouteWorkspace(compact, state, nothing, false)
end

function _set_certified_gpu_voxel_route_edge_mask!(
        workspace::_CertifiedGPUVoxelRouteWorkspace,
        edge_enabled::Union{Nothing, Vector{UInt8}})
    workspace.closed && error("voxel route workspace has been closed")
    workspace.edge_enabled === edge_enabled && return workspace
    _gpu_set_voxel_route_edge_mask!(workspace.state, edge_enabled)
    workspace.edge_enabled = edge_enabled
    return workspace
end

function _free_certified_gpu_voxel_route_workspace!(
        workspace::_CertifiedGPUVoxelRouteWorkspace)
    workspace.closed && return nothing
    _gpu_free_voxel_route_field_state!(workspace.state)
    workspace.state = nothing
    workspace.closed = true
    return nothing
end

function _compact_voxel_routing_domain(domain::VoxelShellDomain)
    dims = size(domain.mask)
    length(domain.mask) <= typemax(Int32) || error(
        "compact voxel routing requires Int32 linear mask indices")
    foreground = _mask_foreground_indices(domain.mask)
    length(foreground) <= typemax(Int32) || error(
        "compact voxel routing requires Int32 active indices")
    linear_by_active = Int32.(foreground)
    active_id_by_linear = zeros(Int32, length(domain.mask))
    for active in eachindex(linear_by_active)
        linear = Int(linear_by_active[active])
        active_id_by_linear[linear] == 0 || error(
            "compact voxel routing duplicated a foreground index")
        active_id_by_linear[linear] = Int32(active)
    end
    count(!=(Int32(0)), active_id_by_linear) == length(linear_by_active) ||
        error("compact voxel routing map does not conserve foreground voxels")
    return _CompactVoxelRoutingDomain(
        dims, active_id_by_linear, linear_by_active)
end

@inline function _voxel_neighbor_active_id(
        compact::_CompactVoxelRoutingDomain,
        active::Int,
        direction::Int)
    linear = Int(@inbounds compact.linear_by_active[active])
    nx, ny, nz = compact.dims
    linear0 = linear - 1
    i0 = rem(linear0, nx)
    yz = div(linear0, nx)
    j0 = rem(yz, ny)
    k0 = div(yz, ny)
    neighbor_linear = if direction == 1
        i0 > 0 ? linear - 1 : 0
    elseif direction == 2
        i0 + 1 < nx ? linear + 1 : 0
    elseif direction == 3
        j0 > 0 ? linear - nx : 0
    elseif direction == 4
        j0 + 1 < ny ? linear + nx : 0
    elseif direction == 5
        k0 > 0 ? linear - nx * ny : 0
    elseif direction == 6
        k0 + 1 < nz ? linear + nx * ny : 0
    else
        error("voxel neighbor direction must lie in 1:6")
    end
    neighbor_linear == 0 && return 0
    return Int(@inbounds compact.active_id_by_linear[neighbor_linear])
end

function _voxel_active_ids_for_points(
        compact::_CompactVoxelRoutingDomain,
        domain::VoxelShellDomain,
        points_cm::Matrix{Float64})
    size(points_cm, 2) == 3 || error(
        "voxel routing points must have three columns")
    all(isfinite, points_cm) || error(
        "voxel routing points must be finite")
    ids = Vector{Int32}(undef, size(points_cm, 1))
    nx, ny, nz = compact.dims
    Threads.@threads for point in axes(points_cm, 1)
        i = floor(Int,
            (points_cm[point, 1] - domain.origin_cm[1]) /
            domain.spacing_cm[1]) + 1
        j = floor(Int,
            (points_cm[point, 2] - domain.origin_cm[2]) /
            domain.spacing_cm[2]) + 1
        k = floor(Int,
            (points_cm[point, 3] - domain.origin_cm[3]) /
            domain.spacing_cm[3]) + 1
        1 <= i <= nx && 1 <= j <= ny && 1 <= k <= nz || error(
            "voxel routing point $(point) lies outside the domain bounds")
        linear = i + (j - 1) * nx + (k - 1) * nx * ny
        active = Int(@inbounds compact.active_id_by_linear[linear])
        active > 0 || error(
            "voxel routing point $(point) lies outside the foreground mask")
        ids[point] = Int32(active)
    end
    return ids
end

function _voxel_active_points_matrix(
        compact::_CompactVoxelRoutingDomain,
        domain::VoxelShellDomain,
        active_ids)
    ids = Int.(active_ids)
    all(active -> 1 <= active <= length(compact.linear_by_active), ids) ||
        error("voxel point materialization contains an invalid active id")
    points_cm = Matrix{Float64}(undef, length(ids), 3)
    Threads.@threads for position in eachindex(ids)
        linear0 = Int(compact.linear_by_active[ids[position]]) - 1
        i, j, k = _linear_index_to_subscripts(linear0, compact.dims)
        point = voxel_center_cm(domain, i, j, k)
        @inbounds begin
            points_cm[position, 1] = point[1]
            points_cm[position, 2] = point[2]
            points_cm[position, 3] = point[3]
        end
    end
    return points_cm
end

function _voxel_hop_distances_cpu(
        compact::_CompactVoxelRoutingDomain,
        sources::Vector{Int32};
        edge_enabled::Union{Nothing, Vector{UInt8}}=nothing)
    active_count = length(compact.linear_by_active)
    edge_enabled === nothing || length(edge_enabled) == 6active_count ||
        error("voxel route edge mask must have six entries per active voxel")
    distances = fill(typemax(Int32), active_count)
    queue = Vector{Int32}(undef, active_count)
    cursor = 1
    queued = 0
    for source in sources
        distances[source] == 0 && continue
        distances[source] = 0
        queued += 1
        queue[queued] = source
    end
    while cursor <= queued
        node = Int(queue[cursor])
        cursor += 1
        next_distance = Base.checked_add(distances[node], Int32(1))
        for direction in 1:6
            edge_enabled !== nothing &&
                edge_enabled[6(node - 1) + direction] == UInt8(0) &&
                continue
            neighbor = _voxel_neighbor_active_id(compact, node, direction)
            neighbor == 0 && continue
            distances[neighbor] == typemax(Int32) || continue
            distances[neighbor] = next_distance
            queued += 1
            queue[queued] = Int32(neighbor)
        end
    end
    return (
        distances=distances,
        backend=:cpu_compact_six_face_bfs,
        waves=maximum(distances[distances .!= typemax(Int32)]; init=Int32(0)) + 1,
        maximum_frontier=0,
        discovered=queued,
    )
end

function _voxel_route_edge_mask(
        compact::_CompactVoxelRoutingDomain,
        forbidden_edges::AbstractSet{UInt64})
    isempty(forbidden_edges) && return nothing
    active_count = length(compact.linear_by_active)
    edge_enabled = ones(UInt8, 6active_count)
    for key in forbidden_edges
        first = Int(key >> 32)
        second = Int(key & UInt64(0xffffffff))
        1 <= first < second <= active_count || error(
            "voxel forbidden edge contains an invalid active id")
        first_direction = 0
        second_direction = 0
        for direction in 1:6
            _voxel_neighbor_active_id(compact, first, direction) == second &&
                (first_direction = direction)
            _voxel_neighbor_active_id(compact, second, direction) == first &&
                (second_direction = direction)
        end
        first_direction != 0 && second_direction != 0 || error(
            "voxel forbidden edge is not a six-face adjacency")
        edge_enabled[6(first - 1) + first_direction] = UInt8(0)
        edge_enabled[6(second - 1) + second_direction] = UInt8(0)
    end
    return edge_enabled
end

function _voxel_distance_counting_order(distances::Vector{Int32})
    all(distance -> distance != typemax(Int32) && distance >= 0,
        distances) || error(
        "voxel counting order requires finite nonnegative distances")
    maximum_distance = Int(maximum(distances; init=Int32(0)))
    counts = zeros(Int, maximum_distance + 1)
    for distance in distances
        counts[Int(distance) + 1] += 1
    end
    offsets = Vector{Int}(undef, length(counts) + 1)
    offsets[1] = 1
    for level in eachindex(counts)
        offsets[level + 1] = offsets[level] + counts[level]
    end
    cursors = copy(offsets[1:end-1])
    order = Vector{Int32}(undef, length(distances))
    # Active identifiers increase with dense linear voxel order, making this
    # a deterministic secondary key inside every distance level.
    for active in eachindex(distances)
        bucket = Int(distances[active]) + 1
        position = cursors[bucket]
        order[position] = Int32(active)
        cursors[bucket] += 1
    end
    return order, offsets
end

function _certified_voxel_hop_field(
        compact::_CompactVoxelRoutingDomain,
        raw_sources;
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        workspace::Union{Nothing, _CertifiedGPUVoxelRouteWorkspace}=nothing,
        edge_enabled::Union{Nothing, Vector{UInt8}}=nothing,
        materialize_root_source::Bool=true,
        certificate_scope::Symbol=:full_field_cpu)
    active_count = length(compact.linear_by_active)
    active_count >= 1 || error(
        "voxel route field requires a nonempty foreground")
    sources = sort!(unique!(Int32.(raw_sources)))
    isempty(sources) && error("voxel route field requires a source")
    all(source -> 1 <= source <= active_count, sources) || error(
        "voxel route source is outside the compact foreground")
    gpu_device_count == 1 || error(
        "voxel route field requires exactly one visible GPU")
    _require_gpu_backend(use_gpu)
    workspace !== nothing && !use_gpu && error(
        "persistent voxel route workspace requires use_gpu=true")
    certificate_scope in (:full_field_cpu, :gpu_global_cpu_used_paths) ||
        error("unknown voxel route certificate scope $(certificate_scope)")
    certificate_scope === :gpu_global_cpu_used_paths && !use_gpu && error(
        "GPU-global voxel certification requires use_gpu=true")
    certificate_scope === :gpu_global_cpu_used_paths &&
        materialize_root_source && error(
        "GPU-global used-path certification does not materialize every root")
    edge_enabled === nothing || length(edge_enabled) == 6active_count ||
        error("voxel route edge mask must have six entries per active voxel")
    if workspace !== nothing
        workspace.closed && error("voxel route workspace has been closed")
        workspace.compact === compact || error(
            "voxel route workspace belongs to a different compact domain")
    end
    workspace === nothing ||
        _set_certified_gpu_voxel_route_edge_mask!(workspace, edge_enabled)
    proposed = use_gpu ? (workspace === nothing ?
        _gpu_voxel_multisource_hop_distances(
            compact.active_id_by_linear, compact.linear_by_active,
            compact.dims, sources; edge_enabled=edge_enabled) :
        _gpu_voxel_multisource_hop_distances!(
            workspace.state, sources)) :
        _voxel_hop_distances_cpu(
            compact, sources; edge_enabled=edge_enabled)
    distances = Vector{Int32}(proposed.distances)
    length(distances) == active_count || error(
        "voxel route backend returned the wrong distance count")
    device_global_certificate =
        certificate_scope === :gpu_global_cpu_used_paths
    source_mask = device_global_certificate ? BitVector() :
        falses(active_count)
    device_global_certificate || (source_mask[sources] .= true)
    predecessors = if device_global_certificate
        hasproperty(proposed, :predecessors) || error(
            "GPU voxel backend omitted deterministic predecessors")
        hasproperty(proposed, :certificate_violations) || error(
            "GPU voxel backend omitted its global integer certificate")
        Int(proposed.certificate_violations) == 0 || error(
            "GPU voxel predecessor field has " *
            "$(proposed.certificate_violations) Bellman violation(s)")
        candidate = Vector{Int32}(proposed.predecessors)
        length(candidate) == active_count || error(
            "GPU voxel backend returned the wrong predecessor count")
        all(source -> distances[source] == Int32(0) &&
            candidate[source] == Int32(0), sources) || error(
            "GPU voxel source/predecessor certificate is invalid")
        candidate
    else
        zeros(Int32, active_count)
    end
    bellman_edges = 0
    unreachable_voxels = device_global_certificate ?
        active_count - Int(proposed.discovered) :
        count(==(typemax(Int32)), distances)
    0 <= unreachable_voxels <= active_count || error(
        "voxel route backend returned an invalid discovered count")
    if !device_global_certificate
        unreachable_voxels = 0
        for active in 1:active_count
            distance = distances[active]
            if distance == typemax(Int32)
                unreachable_voxels += 1
                for direction in 1:6
                    edge_enabled !== nothing &&
                        edge_enabled[6(active - 1) + direction] == UInt8(0) &&
                        continue
                    neighbor = _voxel_neighbor_active_id(
                        compact, active, direction)
                    neighbor == 0 && continue
                    distances[neighbor] == typemax(Int32) || error(
                        "voxel route field has an enabled edge between " *
                        "unreachable and reachable components")
                end
                continue
            end
            distance >= 0 || error(
                "voxel route field returned a negative distance")
            if source_mask[active]
                distance == 0 || error(
                    "voxel route source does not have distance zero")
            else
                distance > 0 || error(
                    "non-source voxel has zero route distance")
            end
            best_predecessor = 0
            for direction in 1:6
                edge_enabled !== nothing &&
                    edge_enabled[6(active - 1) + direction] == UInt8(0) &&
                    continue
                neighbor = _voxel_neighbor_active_id(
                    compact, active, direction)
                neighbor == 0 && continue
                bellman_edges += 1
                neighbor_distance = distances[neighbor]
                neighbor_distance != typemax(Int32) || error(
                    "voxel route field has an enabled edge from a reachable " *
                    "voxel to an unreachable voxel")
                distance <= Base.checked_add(
                    neighbor_distance, Int32(1)) || error(
                    "voxel route field violates a Bellman inequality")
                if !source_mask[active] &&
                        neighbor_distance == distance - Int32(1) &&
                        (best_predecessor == 0 || neighbor < best_predecessor)
                    best_predecessor = neighbor
                end
            end
            if !source_mask[active]
                best_predecessor > 0 || error(
                    "voxel route field lacks a descending predecessor")
                predecessors[active] = Int32(best_predecessor)
            end
        end
    end
    order = Int32[]
    level_offsets = Int[]
    root_source = Int32[]
    if materialize_root_source
        unreachable_voxels == 0 || error(
            "voxel root-source materialization requires a fully reachable mask")
        order, level_offsets = _voxel_distance_counting_order(distances)
        root_source = zeros(Int32, active_count)
        for active32 in order
            active = Int(active32)
            if source_mask[active]
                root_source[active] = Int32(active)
            else
                predecessor = Int(predecessors[active])
                root_source[predecessor] != 0 || error(
                    "voxel predecessor order is not strictly descending")
                root_source[active] = root_source[predecessor]
            end
        end
        all(!=(Int32(0)), root_source) || error(
            "voxel route root reconstruction is incomplete")
    end
    maximum_hops = device_global_certificate ?
        Int32(max(Int(proposed.waves) - 1, 0)) :
        maximum((distance for distance in distances
            if distance != typemax(Int32)); init=Int32(0))
    return (
        distances=distances,
        predecessors=predecessors,
        root_source=root_source,
        sources=sources,
        distance_order=order,
        distance_level_offsets=level_offsets,
        audit=(
            valid=true,
            active_voxels=active_count,
            sources=length(sources),
            maximum_hops=maximum_hops,
            directed_bellman_edges=bellman_edges,
            reachable_voxels=active_count - unreachable_voxels,
            unreachable_voxels=unreachable_voxels,
            all_voxels_reachable=unreachable_voxels == 0,
            edge_mask_enabled=edge_enabled !== nothing,
            certificate_scope=certificate_scope,
            gpu_global_integer_bellman_certificate=
                device_global_certificate,
            deterministic_predecessors=true,
            root_source_materialized=materialize_root_source,
            backend=Symbol(proposed.backend),
            device_waves=proposed.waves,
            device_maximum_frontier=proposed.maximum_frontier,
            device_discovered=proposed.discovered,
        ),
    )
end

function _voxel_route_forest_loads(
        field,
        terminal_active_ids,
        terminal_loads=ones(Int, length(terminal_active_ids)))
    field.audit.valid || error(
        "voxel route forest requires a certified field")
    terminals = Int.(terminal_active_ids)
    loads = Int64.(terminal_loads)
    length(terminals) == length(loads) || error(
        "voxel route terminal loads do not match terminal identifiers")
    isempty(terminals) && error(
        "voxel route forest requires terminal loads")
    active_count = field.audit.active_voxels
    all(terminal -> 1 <= terminal <= active_count, terminals) || error(
        "voxel route terminal is outside the compact foreground")
    all(>(0), loads) || error(
        "voxel route terminal loads must be positive")
    local_load = zeros(Int64, active_count)
    for (terminal, load) in zip(terminals, loads)
        local_load[terminal] = Base.checked_add(local_load[terminal], load)
    end
    downstream_load = copy(local_load)
    active_forest = falses(active_count)
    edge_count = 0
    for active32 in Iterators.reverse(field.distance_order)
        active = Int(active32)
        load = downstream_load[active]
        load == 0 && continue
        active_forest[active] = true
        predecessor = Int(field.predecessors[active])
        predecessor == 0 && continue
        downstream_load[predecessor] = Base.checked_add(
            downstream_load[predecessor], load)
        edge_count += 1
    end
    source_loads = Dict{Int32, Int64}()
    for source in field.sources
        load = downstream_load[source]
        load == 0 && continue
        source_loads[source] = load
    end
    total_terminal_load = sum(loads; init=Int64(0))
    total_source_load = sum(values(source_loads); init=Int64(0))
    total_source_load == total_terminal_load || error(
        "voxel route forest does not conserve terminal load")
    return (
        local_load=local_load,
        downstream_load=downstream_load,
        active=active_forest,
        source_loads=source_loads,
        audit=(
            valid=true,
            terminal_records=length(terminals),
            terminal_voxels=count(>(0), local_load),
            total_terminal_load=total_terminal_load,
            total_source_load=total_source_load,
            active_sources=length(source_loads),
            active_voxels=count(active_forest),
            edges=edge_count,
            maximum_voxel_load=maximum(downstream_load; init=Int64(0)),
            load_conserved=true,
            topology_acyclic_by_strict_hop_descent=true,
        ),
    )
end


"""
Group terminal identifiers by the certified fine-voxel source reached by their
strictly descending predecessor chain.

Unlike Euclidean nearest-node seeding, every returned group comes with an
explicit six-face route to its portal. CUDA may sort the compact integer keys,
but root ownership was fixed by the CPU-certified field and is rechecked after
decoding.
"""
function _voxel_route_portal_partition(
        field,
        terminal_active_ids;
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        voxel_spacing_cm::Float64=1.0)
    field.audit.valid || error(
        "voxel portal partition requires a certified route field")
    terminals = Int.(terminal_active_ids)
    terminal_count = length(terminals)
    terminal_count >= 1 || error(
        "voxel portal partition requires terminals")
    terminal_count <= typemax(Int32) || error(
        "voxel portal partition exceeds Int32 compact ranges")
    all(active -> 1 <= active <= field.audit.active_voxels, terminals) ||
        error("voxel portal terminal lies outside the route field")
    isfinite(voxel_spacing_cm) && voxel_spacing_cm > 0.0 || error(
        "voxel portal spacing must be finite and positive")
    gpu_device_count == 1 || error(
        "voxel portal partition requires exactly one visible GPU")
    _require_gpu_backend(use_gpu)

    terminal_bits = max(1,
        64 - leading_zeros(UInt64(terminal_count)))
    active_bits = max(1,
        64 - leading_zeros(UInt64(field.audit.active_voxels)))
    terminal_bits + active_bits <= 64 || error(
        "voxel portal owner/terminal key exceeds UInt64 capacity")
    terminal_mask = (UInt64(1) << terminal_bits) - UInt64(1)
    owner_by_terminal = Vector{Int32}(undef, terminal_count)
    connector_hops = Vector{Int32}(undef, terminal_count)
    keys = Vector{UInt64}(undef, terminal_count)
    Threads.@threads for terminal in 1:terminal_count
        active = terminals[terminal]
        owner = field.root_source[active]
        owner != 0 || error(
            "voxel portal terminal lacks a certified root source")
        owner_by_terminal[terminal] = owner
        connector_hops[terminal] = field.distances[active]
        keys[terminal] = (UInt64(owner) << terminal_bits) |
            UInt64(terminal)
    end
    sorted_result = if use_gpu && terminal_count >= 4_096
        _gpu_sort_unique_spatial_keys(keys, gpu_device_count)
    else
        (keys=sort!(keys), backend=:cpu_uint64_sort)
    end
    sorted_keys = sorted_result.keys
    length(sorted_keys) == terminal_count || error(
        "voxel portal sort returned the wrong terminal count")
    terminal_permutation = Vector{Int32}(undef, terminal_count)
    sorted_owners = Vector{Int32}(undef, terminal_count)
    seen = falses(terminal_count)
    for position in eachindex(sorted_keys)
        key = sorted_keys[position]
        terminal = Int(key & terminal_mask)
        owner = Int32(key >> terminal_bits)
        1 <= terminal <= terminal_count || error(
            "voxel portal key decoded an invalid terminal")
        owner == owner_by_terminal[terminal] || error(
            "voxel portal sort changed certified ownership")
        seen[terminal] && error(
            "voxel portal sort duplicated terminal $(terminal)")
        seen[terminal] = true
        terminal_permutation[position] = Int32(terminal)
        sorted_owners[position] = owner
    end
    all(seen) || error("voxel portal sort omitted a terminal")
    issorted(sorted_owners) || error(
        "voxel portal sort did not group certified owners")

    portal_active_ids = Int32[]
    portal_loads = Int[]
    group_offsets = Int32[1]
    cursor = 1
    while cursor <= terminal_count
        owner = sorted_owners[cursor]
        last_position = cursor
        while last_position < terminal_count &&
                sorted_owners[last_position + 1] == owner
            last_position += 1
        end
        push!(portal_active_ids, owner)
        push!(portal_loads, last_position - cursor + 1)
        push!(group_offsets, Int32(last_position + 1))
        cursor = last_position + 1
    end
    sum(portal_loads; init=0) == terminal_count || error(
        "voxel portal loads do not conserve terminal demand")
    connector_cm = Float64.(connector_hops) .* voxel_spacing_cm
    quantiles = quantile(copy(connector_cm), [0.50, 0.95])
    return (
        portal_active_ids=portal_active_ids,
        portal_loads=portal_loads,
        group_offsets=group_offsets,
        terminal_permutation=terminal_permutation,
        owner_source_by_terminal=owner_by_terminal,
        connector_hops=connector_hops,
        audit=(
            valid=true,
            scope=:cpu_certified_six_face_route_portal_partition,
            terminal_count=terminal_count,
            active_portals=length(portal_active_ids),
            maximum_portal_load=maximum(portal_loads),
            p50_route_connector_cm=quantiles[1],
            p95_route_connector_cm=quantiles[2],
            maximum_route_connector_cm=maximum(connector_cm),
            grouping_backend=Symbol(sorted_result.backend),
            ownership_route_certified=true,
        ),
    )
end

function _owned_route_source_colors(adjacency::Vector{Vector{Int32}},
                                    source_active_ids::Vector{Int32})
    source_count = length(adjacency)
    length(source_active_ids) == source_count || error(
        "owned-route coloring source arrays have unequal lengths")
    order = sort!(collect(1:source_count); by=source -> (
        -length(adjacency[source]), source_active_ids[source], source))
    colors = zeros(Int32, source_count)
    marks = zeros(Int32, max(source_count, 1))
    mark_epoch = Int32(0)
    maximum_color = 0
    for source in order
        mark_epoch == typemax(Int32) && (fill!(marks, Int32(0)); mark_epoch = 0)
        mark_epoch += Int32(1)
        for neighbor32 in adjacency[source]
            color = Int(colors[Int(neighbor32)])
            color == 0 || (marks[color] = mark_epoch)
        end
        color = 1
        while color <= maximum_color && marks[color] == mark_epoch
            color += 1
        end
        colors[source] = Int32(color)
        maximum_color = max(maximum_color, color)
    end
    for source in 1:source_count
        all(neighbor32 -> colors[source] != colors[Int(neighbor32)],
            adjacency[source]) || error(
            "owned-route source coloring retained a conflict")
    end
    return colors, maximum_color
end

@inline function _add_owned_route_source_conflict!(
        adjacency::Vector{Vector{Int32}}, first::Int, second::Int)
    first == second && return false
    second32 = Int32(second)
    second32 in adjacency[first] && return false
    push!(adjacency[first], second32)
    push!(adjacency[second], Int32(first))
    return true
end

"""
Route a complete wave of prescribed source--goal pairs with whole-domain
multi-source fields instead of one A* search per pair.

The first certified field contains every distinct parent source. A goal whose
strictly descending predecessor chain reaches its prescribed source has an
exact shortest path to that source and is accepted. A mismatch proves only
competition between the prescribed and winning source; that pair becomes an
edge in a deterministic source-conflict graph. Greedy coloring separates all
known competitors, and one field per color resolves the next wave. Every new
failed ownership adds a previously absent conflict, so progress is finite;
the explicit round/field bounds report incompleteness rather than changing a
route or tolerance.

When CUDA is enabled, the multi-million-voxel compact graph and both frontier
buffers remain resident for all colors. CPU Bellman inequalities and strictly
descending predecessors certify every returned field. Paths connect voxel
centers only; continuous endpoint connectors and finite-radius capsules remain
separate prospective construction gates.
"""
function _certified_owned_voxel_routes(
        compact::_CompactVoxelRoutingDomain,
        domain::VoxelShellDomain,
        source_points_cm::Matrix{Float64},
        goal_points_cm::Matrix{Float64};
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        maximum_coloring_rounds::Int=32,
        maximum_fields::Int=4096,
        forbidden_edges::AbstractSet{UInt64}=Set{UInt64}(),
        workspace::Union{Nothing, _CertifiedGPUVoxelRouteWorkspace}=nothing)
    size(source_points_cm, 2) == 3 &&
        size(goal_points_cm) == size(source_points_cm) || error(
        "owned voxel route endpoints must be equal N by 3 matrices")
    pair_count = size(source_points_cm, 1)
    pair_count >= 1 || error(
        "owned voxel routing requires at least one pair")
    all(isfinite, source_points_cm) && all(isfinite, goal_points_cm) ||
        error("owned voxel route endpoints must be finite")
    maximum_coloring_rounds >= 1 || error(
        "owned voxel route coloring-round bound must be positive")
    maximum_fields >= 1 || error(
        "owned voxel route field bound must be positive")
    gpu_device_count == 1 || error(
        "owned voxel routes require exactly one visible GPU")
    _require_gpu_backend(use_gpu)
    workspace !== nothing && !use_gpu && error(
        "owned voxel route workspace requires use_gpu=true")
    if workspace !== nothing
        workspace.closed && error("owned voxel route workspace is closed")
        workspace.compact === compact || error(
            "owned voxel route workspace belongs to another compact domain")
    end

    source_active_by_pair = _voxel_active_ids_for_points(
        compact, domain, source_points_cm)
    goal_active_by_pair = _voxel_active_ids_for_points(
        compact, domain, goal_points_cm)
    source_active_ids = sort!(unique!(copy(source_active_by_pair)))
    source_rank = Dict{Int32, Int32}(
        active => Int32(rank) for (rank, active) in
        enumerate(source_active_ids))
    desired_rank = Int32[source_rank[active]
        for active in source_active_by_pair]
    adjacency = [Int32[] for _ in source_active_ids]
    edge_enabled = _voxel_route_edge_mask(compact, forbidden_edges)
    resolved = falses(pair_count)
    paths = Vector{Vector{Int32}}(undef, pair_count)
    field_count = 0
    total_device_waves = 0
    maximum_field_frontier = 0
    discovered_across_fields = Int64(0)
    cpu_certified_path_edges = Int64(0)
    conflict_edges_added = 0
    color_history = Int[]
    unresolved_history = Int[pair_count]
    local_workspace = use_gpu ? (workspace === nothing ?
        _init_certified_gpu_voxel_route_workspace(compact) : workspace) :
        nothing
    owns_workspace = use_gpu && workspace === nothing
    try
        for round in 1:maximum_coloring_rounds
            colors, color_count = _owned_route_source_colors(
                adjacency, source_active_ids)
            push!(color_history, color_count)
            conflicts_before = conflict_edges_added
            for color in 1:color_count
                active_pairs = Int[pair for pair in 1:pair_count
                    if !resolved[pair] &&
                       Int(colors[Int(desired_rank[pair])]) == color]
                isempty(active_pairs) && continue
                field_count += 1
                field_count <= maximum_fields || error(
                    "owned voxel route field bound exhausted with " *
                    "$(count(!, resolved)) unresolved pairs")
                color_sources = Int32[source_active_ids[source]
                    for source in eachindex(source_active_ids)
                    if Int(colors[source]) == color]
                field = _certified_voxel_hop_field(
                    compact, color_sources;
                    use_gpu=use_gpu,
                    gpu_device_count=gpu_device_count,
                    workspace=local_workspace,
                    edge_enabled=edge_enabled,
                    materialize_root_source=false,
                    certificate_scope=use_gpu ?
                        :gpu_global_cpu_used_paths : :full_field_cpu)
                total_device_waves += field.audit.device_waves
                maximum_field_frontier = max(
                    maximum_field_frontier,
                    field.audit.device_maximum_frontier)
                discovered_across_fields += field.audit.device_discovered
                for pair in active_pairs
                    goal = Int(goal_active_by_pair[pair])
                    field.distances[goal] != typemax(Int32) || error(
                        "owned voxel route mask disconnects pair $(pair); " *
                        "refine the shared conflict group instead of " *
                        "accepting an unreachable route")
                    desired_active = source_active_by_pair[pair]
                    reverse_path = Int32[]
                    node = goal
                    for _ in 1:length(field.predecessors)
                        push!(reverse_path, Int32(node))
                        predecessor = Int(field.predecessors[node])
                        predecessor == 0 && break
                        adjacent = false
                        for direction in 1:6
                            if _voxel_neighbor_active_id(
                                    compact, node, direction) == predecessor
                                edge_enabled !== nothing &&
                                    edge_enabled[6(node - 1) + direction] ==
                                        UInt8(0) && error(
                                    "owned voxel path traversed a forbidden " *
                                    "transition")
                                adjacent = true
                                break
                            end
                        end
                        adjacent || error(
                            "owned voxel predecessor is not six-face adjacent")
                        field.distances[predecessor] ==
                            field.distances[node] - Int32(1) || error(
                            "owned voxel path is not strictly descending")
                        cpu_certified_path_edges += 1
                        node = predecessor
                    end
                    winning_active = last(reverse_path)
                    if winning_active == desired_active
                        last(reverse_path) == desired_active || error(
                            "owned voxel path exceeded the finite graph bound")
                        paths[pair] = reverse!(reverse_path)
                        resolved[pair] = true
                    else
                        winner_rank = get(source_rank, winning_active, Int32(0))
                        winner_rank != 0 || error(
                            "owned voxel field reached an undeclared source")
                        if _add_owned_route_source_conflict!(
                                adjacency, Int(desired_rank[pair]),
                                Int(winner_rank))
                            conflict_edges_added += 1
                        end
                    end
                end
            end
            push!(unresolved_history, count(!, resolved))
            all(resolved) && break
            conflict_edges_added > conflicts_before || error(
                "owned voxel routing made no finite coloring progress")
        end
    finally
        owns_workspace &&
            _free_certified_gpu_voxel_route_workspace!(local_workspace)
    end
    all(resolved) || error(
        "owned voxel route coloring bound exhausted with " *
        "$(count(!, resolved)) unresolved pairs")

    path_offsets = Vector{Int64}(undef, pair_count + 1)
    path_offsets[1] = 1
    for pair in 1:pair_count
        path_offsets[pair + 1] = Base.checked_add(
            path_offsets[pair], Int64(length(paths[pair])))
    end
    path_nodes = Vector{Int32}(undef, path_offsets[end] - 1)
    for pair in 1:pair_count
        destination = path_offsets[pair]:(path_offsets[pair + 1] - 1)
        path_nodes[destination] .= paths[pair]
        first(paths[pair]) == source_active_by_pair[pair] &&
            last(paths[pair]) == goal_active_by_pair[pair] || error(
            "owned voxel packed path endpoints changed")
    end
    return (
        path_offsets=path_offsets,
        path_active_ids=path_nodes,
        source_active_ids=source_active_by_pair,
        goal_active_ids=goal_active_by_pair,
        audit=(
            valid=true,
            scope=:voxel_center_routes_require_continuous_connector_audit,
            pair_count=pair_count,
            unique_sources=length(source_active_ids),
            fields_solved=field_count,
            coloring_rounds=length(color_history),
            color_history=color_history,
            unresolved_history=unresolved_history,
            source_conflict_edges=conflict_edges_added,
            forbidden_route_edges=length(forbidden_edges),
            total_path_voxels=length(path_nodes),
            maximum_path_voxels=maximum(length, paths),
            graph_resident_on_gpu=use_gpu,
            reused_external_gpu_workspace=workspace !== nothing,
            backend=use_gpu ?
                :cuda_resident_colored_fields_cpu_bellman_certified :
                :cpu_colored_fields_exact,
            total_device_waves=total_device_waves,
            maximum_device_frontier=maximum_field_frontier,
            discovered_across_fields=discovered_across_fields,
            cpu_certified_used_path_edges=cpu_certified_path_edges,
            full_field_cpu_neighbor_scans=use_gpu ? 0 : field_count,
            all_pairs_owned=true,
        ),
    )
end
