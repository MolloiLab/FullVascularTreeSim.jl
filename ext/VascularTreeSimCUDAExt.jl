"""
    VascularTreeSimCUDAExt — CUDA acceleration for VascularTreeSim.

Provides GPU-accelerated distance kernels for the competitive growth engine.
Each GPU thread handles one coverage point and brute-forces over all segments,
leveraging massive parallelism instead of spatial indexing.

Activated automatically when `using CUDA` is called alongside VascularTreeSim.
"""
module VascularTreeSimCUDAExt

using VascularTreeSim
using CUDA
using StaticArrays
using LinearAlgebra

# ── GPU state container ──

"""
Holds device arrays that persist across growth rounds to minimize CPU↔GPU transfers.
Point arrays are uploaded once. Min distances and ownership live on GPU.
"""
mutable struct GPUDistanceState
    # Coverage point coordinates (uploaded once, read-only)
    d_px::CuVector{Float64}
    d_py::CuVector{Float64}
    d_pz::CuVector{Float64}
    # Persistent distance/ownership state
    d_min_dist::CuVector{Float64}
    d_owner::CuVector{Int32}
    # Optional component reachability state. When enabled, kernels ignore
    # target points whose route-graph component is not reachable from the
    # active tree seed.
    d_point_component::CuVector{Int32}
    d_tree_component_allowed::CuVector{UInt8}
    n_components::Int32
    reachability_enabled::Bool
    n_points::Int
end

"""
Persistent immutable terminal coordinates and hierarchy permutation.

Only compact range endpoints change by level.  Keeping the multi-million-row
quadrature resident avoids repeated PCIe transfers while CUDA performs stable
segmented centroid reductions for the entire construction hierarchy.
"""
mutable struct GPUOrderedTerminalCentroidState
    device::CuDevice
    d_x::CuVector{Float64}
    d_y::CuVector{Float64}
    d_z::CuVector{Float64}
    d_permutation::CuVector{Int32}
    terminal_count::Int
    operation_lock::ReentrantLock
end

"""
Persistent device mirror for compact growth-segment geometry.

Capacity grows geometrically so accepted branches update only the changed
segments instead of re-uploading a multi-million-segment tree. This state is a
screening accelerator; it is never the authority for accepting geometry.
"""
mutable struct GPUGrowthCollisionState
    device::CuDevice
    d_ax::CuVector{Float64}
    d_ay::CuVector{Float64}
    d_az::CuVector{Float64}
    d_bx::CuVector{Float64}
    d_by::CuVector{Float64}
    d_bz::CuVector{Float64}
    d_radius_cm::CuVector{Float64}
    d_excluded::CuVector{UInt8}
    # Conservative swept-cell broad phase.  A segment is linked once into each
    # uniform-grid cell in the union of every radius-expanded AABB it has
    # occupied.
    # Endpoint changes append only newly covered cells; stale cells can add
    # work but cannot hide geometry.  Query/obstacle cell-range intersection
    # selects one canonical common cell, so long segments are tested once.
    grid_cell_size_cm::Float64
    grid_origin_cm::NTuple{3, Float64}
    grid_dims::NTuple{3, Int32}
    d_grid_cell_head::CuVector{Int32}
    d_grid_entry_segment::CuVector{Int32}
    d_grid_entry_next::CuVector{Int32}
    host_grid_cell_head::Vector{Int32}
    host_grid_entry_segment::Vector{Int32}
    host_grid_entry_next::Vector{Int32}
    host_union_ix0::Vector{Int32}
    host_union_iy0::Vector{Int32}
    host_union_iz0::Vector{Int32}
    host_union_ix1::Vector{Int32}
    host_union_iy1::Vector{Int32}
    host_union_iz1::Vector{Int32}
    grid_entry_count::Int
    grid_entry_capacity::Int
    maximum_radius_cm::Float64
    # Reused query buffers avoid thousands of allocator/synchronization cycles
    # during terminal refinement.  One state is protected by operation_lock.
    d_query_ax::CuVector{Float64}
    d_query_ay::CuVector{Float64}
    d_query_az::CuVector{Float64}
    d_query_bx::CuVector{Float64}
    d_query_by::CuVector{Float64}
    d_query_bz::CuVector{Float64}
    d_query_radius_cm::CuVector{Float64}
    d_query_result::CuVector{UInt8}
    d_query_candidate_pairs::CuVector{Int64}
    query_capacity::Int
    n_segments::Int
    capacity::Int
    operation_lock::ReentrantLock
end

"""
Replicated read-mostly collision mirrors distributed across CUDA devices.

Screening calls acquire one replica in deterministic round-robin order. Tree
updates are copied to every replica before another construction wave starts,
so every negative GPU result is a conservative certificate against the same
accepted-tree snapshot.
"""
mutable struct MultiGPUGrowthCollisionState
    states::Vector{GPUGrowthCollisionState}
    dispatch_lock::ReentrantLock
    next_state::Int
end

"""
Persistent device-resident CSR and work buffers for certified route fields.

The state is bound to the CUDA device active at construction. A lock makes
reuse safe when CPU proposal workers share the one authorized GPU; solves are
serialized at the buffer boundary while CPU preparation can remain concurrent.
"""
mutable struct GPURouteFieldState
    device::CuDevice
    d_offsets::CuVector{Int32}
    d_neighbors::CuVector{Int32}
    d_costs::CuVector{Float64}
    d_edge_enabled::CuVector{UInt8}
    d_distances::CuVector{Float64}
    d_next_distances::CuVector{Float64}
    d_changed::CuVector{Int32}
    d_relaxation_count::CuVector{Int64}
    node_count::Int
    edge_count::Int
    operation_lock::ReentrantLock
end

"""
Persistent compact six-face voxel graph and reusable frontier buffers.

Colored hierarchy-wave routing changes only the source set. Keeping the dense
linear lookup, compact inverse, distances, and two frontiers resident avoids
re-uploading the multi-million-voxel myocardial domain for every color.
"""
mutable struct GPUVoxelRouteFieldState
    device::CuDevice
    d_active_id_by_linear::CuVector{Int32}
    d_linear_by_active::CuVector{Int32}
    d_edge_enabled::CuVector{UInt8}
    d_distances::CuVector{Int32}
    d_predecessors::CuVector{Int32}
    d_certificate_violations::CuVector{Int32}
    d_frontier::CuVector{Int32}
    d_next_frontier::CuVector{Int32}
    d_next_count::CuVector{Int32}
    dims::NTuple{3, Int32}
    active_count::Int
    operation_lock::ReentrantLock
end

function _with_growth_collision_device(f::F,
                                       state::GPUGrowthCollisionState) where {F}
    return CUDA.device!(state.device) do
        f()
    end
end

function _next_growth_collision_replica!(state::MultiGPUGrowthCollisionState)
    lock(state.dispatch_lock)
    try
        replica = state.states[state.next_state]
        state.next_state = state.next_state == length(state.states) ?
            1 : state.next_state + 1
        return replica
    finally
        unlock(state.dispatch_lock)
    end
end

# ── CUDA Kernels ──

"""
Brute-force minimum segment distance kernel.
Each thread = one point, iterates over ALL n_segs segments.
"""
function _kernel_min_seg_dist!(min_dist, owner,
                                px, py, pz,
                                point_component, tree_component_allowed,
                                ax, ay, az, bx, by, bz,
                                n_segs::Int32, tree_idx::Int32, inv_weight::Float64,
                                n_components::Int32, reachability_enabled::Bool)
    # min_dist stores EFFECTIVE distance = raw * (1/weight_owner); see
    # growth_engine.jl comment. `inv_weight` here is 1/weight of the tree being
    # added. A larger weight (smaller inv_weight) shrinks the effective
    # distance, letting the tree claim points up to `weight` times farther
    # (in raw distance) than a unit-weight competitor.
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(px) && return nothing
    if reachability_enabled
        comp = @inbounds point_component[i]
        comp <= 0 && return nothing
        allowed_idx = comp + (tree_idx - Int32(1)) * n_components
        @inbounds tree_component_allowed[allowed_idx] == UInt8(0) && return nothing
    end

    best_d2 = Inf

    @inbounds for s in Int32(1):n_segs
        _abx = bx[s] - ax[s]
        _aby = by[s] - ay[s]
        _abz = bz[s] - az[s]
        _apx = px[i] - ax[s]
        _apy = py[i] - ay[s]
        _apz = pz[i] - az[s]

        denom = _abx * _abx + _aby * _aby + _abz * _abz

        if denom <= 1e-24
            d2 = _apx * _apx + _apy * _apy + _apz * _apz
        else
            t = (_apx * _abx + _apy * _aby + _apz * _abz) / denom
            t = max(0.0, min(1.0, t))
            dx = _apx - t * _abx
            dy = _apy - t * _aby
            dz = _apz - t * _abz
            d2 = dx * dx + dy * dy + dz * dz
        end

        d2 < best_d2 && (best_d2 = d2)
    end

    d_eff = sqrt(best_d2) * inv_weight
    @inbounds if d_eff < min_dist[i]
        min_dist[i] = d_eff
        owner[i] = tree_idx
    end
    return nothing
end

"""
Incremental kernel — only processes segments in range [seg_start, seg_end].
"""
function _kernel_min_seg_dist_range!(min_dist, owner,
                                      px, py, pz,
                                      point_component, tree_component_allowed,
                                      ax, ay, az, bx, by, bz,
                                      seg_start::Int32, seg_end::Int32, tree_idx::Int32,
                                      inv_weight::Float64, n_components::Int32,
                                      reachability_enabled::Bool)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(px) && return nothing
    if reachability_enabled
        comp = @inbounds point_component[i]
        comp <= 0 && return nothing
        allowed_idx = comp + (tree_idx - Int32(1)) * n_components
        @inbounds tree_component_allowed[allowed_idx] == UInt8(0) && return nothing
    end

    best_d = @inbounds min_dist[i]
    best_owner = @inbounds owner[i]

    @inbounds for s in seg_start:seg_end
        _abx = bx[s] - ax[s]
        _aby = by[s] - ay[s]
        _abz = bz[s] - az[s]
        _apx = px[i] - ax[s]
        _apy = py[i] - ay[s]
        _apz = pz[i] - az[s]

        denom = _abx * _abx + _aby * _aby + _abz * _abz

        if denom <= 1e-24
            d2 = _apx * _apx + _apy * _apy + _apz * _apz
        else
            t = (_apx * _abx + _apy * _aby + _apz * _abz) / denom
            t = max(0.0, min(1.0, t))
            dx = _apx - t * _abx
            dy = _apy - t * _aby
            dz = _apz - t * _abz
            d2 = dx * dx + dy * dy + dz * dz
        end

        d_eff = sqrt(d2) * inv_weight
        if d_eff < best_d
            best_d = d_eff
            best_owner = tree_idx
        end
    end

    @inbounds min_dist[i] = best_d
    @inbounds owner[i] = best_owner
    return nothing
end

"""
Seed tree kernel — distance from all points to a single root vertex.
"""
function _kernel_seed_dist!(min_dist, owner,
                             px, py, pz,
                             point_component, tree_component_allowed,
                             rx::Float64, ry::Float64, rz::Float64,
                             tree_idx::Int32, inv_weight::Float64,
                             n_components::Int32, reachability_enabled::Bool)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > length(px) && return nothing
    if reachability_enabled
        comp = @inbounds point_component[i]
        comp <= 0 && return nothing
        allowed_idx = comp + (tree_idx - Int32(1)) * n_components
        @inbounds tree_component_allowed[allowed_idx] == UInt8(0) && return nothing
    end

    @inbounds begin
        dx = px[i] - rx
        dy = py[i] - ry
        dz = pz[i] - rz
        d_eff = sqrt(dx * dx + dy * dy + dz * dz) * inv_weight
        if d_eff < min_dist[i]
            min_dist[i] = d_eff
            owner[i] = tree_idx
        end
    end
    return nothing
end

"""
Exact expanding-cell nearest-site search for the persistent coverage points.
The strict guarded stopping condition visits extra cells near numerical
boundaries. A second-nearest margin marks queries that still need authoritative
CPU tie resolution.
"""
function _kernel_nearest_site_partition!(
        owners, distances2, ambiguous,
        px, py, pz, sx, sy, sz,
        cell_offsets, point_indices,
        origin_x::Float64, origin_y::Float64, origin_z::Float64,
        cell_size::Float64,
        dim_x::Int32, dim_y::Int32, dim_z::Int32,
        absolute_guard2::Float64, relative_guard::Float64)
    query = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    query > length(px) && return nothing
    @inbounds begin
        x = px[query]
        y = py[query]
        z = pz[query]
        cx = clamp(floor(Int32, (x - origin_x) / cell_size) + Int32(1),
                   Int32(1), dim_x)
        cy = clamp(floor(Int32, (y - origin_y) / cell_size) + Int32(1),
                   Int32(1), dim_y)
        cz = clamp(floor(Int32, (z - origin_z) / cell_size) + Int32(1),
                   Int32(1), dim_z)
        max_ring = max(cx - Int32(1), dim_x - cx,
                       cy - Int32(1), dim_y - cy,
                       cz - Int32(1), dim_z - cz)
        best_index = Int32(0)
        second_index = Int32(0)
        best_distance2 = Inf
        second_distance2 = Inf
        ring = Int32(0)
        while ring <= max_ring
            dz = -ring
            while dz <= ring
                iz = cz + dz
                if Int32(1) <= iz <= dim_z
                    dy = -ring
                    while dy <= ring
                        iy = cy + dy
                        if Int32(1) <= iy <= dim_y
                            dx = -ring
                            while dx <= ring
                                ix = cx + dx
                                if Int32(1) <= ix <= dim_x &&
                                        max(abs(dx), abs(dy), abs(dz)) == ring
                                    cell = ix + (iy - Int32(1)) * dim_x +
                                        (iz - Int32(1)) * dim_x * dim_y
                                    first_position = cell_offsets[cell] + Int32(1)
                                    last_position = cell_offsets[cell + Int32(1)]
                                    position = first_position
                                    while position <= last_position
                                        site = point_indices[position]
                                        ddx = x - sx[site]
                                        ddy = y - sy[site]
                                        ddz = z - sz[site]
                                        distance2 = ddx * ddx + ddy * ddy + ddz * ddz
                                        if distance2 < best_distance2 ||
                                                (distance2 == best_distance2 &&
                                                 (best_index == Int32(0) || site < best_index))
                                            second_distance2 = best_distance2
                                            second_index = best_index
                                            best_distance2 = distance2
                                            best_index = site
                                        elseif site != best_index &&
                                                (distance2 < second_distance2 ||
                                                 (distance2 == second_distance2 &&
                                                  (second_index == Int32(0) ||
                                                   site < second_index)))
                                            second_distance2 = distance2
                                            second_index = site
                                        end
                                        position += Int32(1)
                                    end
                                end
                                dx += Int32(1)
                            end
                        end
                        dy += Int32(1)
                    end
                end
                dz += Int32(1)
            end

            lo_x = max(Int32(1), cx - ring)
            hi_x = min(dim_x, cx + ring)
            lo_y = max(Int32(1), cy - ring)
            hi_y = min(dim_y, cy + ring)
            lo_z = max(Int32(1), cz - ring)
            hi_z = min(dim_z, cz + ring)
            unseen_lower2 = Inf
            if lo_x > Int32(1)
                boundary = origin_x + Float64(lo_x - Int32(1)) * cell_size
                delta = max(x - boundary, 0.0)
                unseen_lower2 = min(unseen_lower2, delta * delta)
            end
            if hi_x < dim_x
                boundary = origin_x + Float64(hi_x) * cell_size
                delta = max(boundary - x, 0.0)
                unseen_lower2 = min(unseen_lower2, delta * delta)
            end
            if lo_y > Int32(1)
                boundary = origin_y + Float64(lo_y - Int32(1)) * cell_size
                delta = max(y - boundary, 0.0)
                unseen_lower2 = min(unseen_lower2, delta * delta)
            end
            if hi_y < dim_y
                boundary = origin_y + Float64(hi_y) * cell_size
                delta = max(boundary - y, 0.0)
                unseen_lower2 = min(unseen_lower2, delta * delta)
            end
            if lo_z > Int32(1)
                boundary = origin_z + Float64(lo_z - Int32(1)) * cell_size
                delta = max(z - boundary, 0.0)
                unseen_lower2 = min(unseen_lower2, delta * delta)
            end
            if hi_z < dim_z
                boundary = origin_z + Float64(hi_z) * cell_size
                delta = max(boundary - z, 0.0)
                unseen_lower2 = min(unseen_lower2, delta * delta)
            end
            stop_guard2 = absolute_guard2 +
                relative_guard * max(abs(best_distance2), 1.0)
            best_index != Int32(0) &&
                best_distance2 + stop_guard2 < unseen_lower2 && break
            ring += Int32(1)
        end

        owners[query] = best_index
        distances2[query] = best_distance2
        if isfinite(second_distance2)
            ambiguity_guard2 = absolute_guard2 + relative_guard *
                max(abs(best_distance2), abs(second_distance2), 1.0)
            ambiguous[query] =
                second_distance2 - best_distance2 <= ambiguity_guard2 ?
                UInt8(1) : UInt8(0)
        else
            ambiguous[query] = UInt8(0)
        end
    end
    return nothing
end

"""
One synchronous label-correcting wave for a nonnegative CSR graph.

Every finitely labelled node is expanded once from an immutable current-wave
array. Atomic minimum updates target a separate next-wave array and set one
global change flag. The full finite-label sweep and double buffer avoid mixed
atomic/non-atomic access as well as any queue or activity-marker dependency.
Every wave is therefore a deterministic Bellman--Ford relaxation. Host-side
certification later proves optimality, so this kernel never has acceptance
authority.
"""
@inline function _atomic_min_float64_improved!(values, index, candidate)
    pointer_value = pointer(values, index)
    observed = Base.unsafe_load(pointer_value)
    while candidate < observed
        prior = CUDA.atomic_cas!(pointer_value, observed, candidate)
        isequal(prior, observed) && return true
        observed = prior
    end
    return false
end

function _kernel_relax_route_frontier!(
        current_distances, next_distances,
        offsets, neighbors, costs, edge_enabled,
        changed, relaxation_count,
        use_edge_mask::Bool)
    node = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    node > length(current_distances) && return nothing
    @inbounds begin
        node_distance = current_distances[node]
        isfinite(node_distance) || return nothing
        first_edge = offsets[node]
        last_edge = offsets[node + Int32(1)] - Int32(1)
        for edge in first_edge:last_edge
            use_edge_mask && edge_enabled[edge] == UInt8(0) && continue
            neighbor = neighbors[edge]
            candidate = node_distance + costs[edge]
            if _atomic_min_float64_improved!(
                    next_distances, neighbor, candidate)
                CUDA.atomic_add!(pointer(relaxation_count), Int64(1))
                CUDA.atomic_xchg!(pointer(changed), Int32(1))
            end
        end
    end
    return nothing
end

function _kernel_seed_route_sources!(distances, sources, source_costs)
    position = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    position > length(sources) && return nothing
    @inbounds _atomic_min_float64_improved!(
        distances, sources[position], source_costs[position])
    return nothing
end

function _kernel_seed_voxel_sources!(distances, sources)
    position = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    position > length(sources) && return nothing
    @inbounds distances[sources[position]] = Int32(0)
    return nothing
end

@inline function _gpu_enqueue_voxel_neighbor!(
        distances, next_frontier, next_count,
        neighbor::Int32, next_distance::Int32)
    neighbor == Int32(0) && return nothing
    prior = CUDA.atomic_cas!(
        pointer(distances, neighbor), typemax(Int32), next_distance)
    if prior == typemax(Int32)
        position = CUDA.atomic_add!(pointer(next_count), Int32(1)) + Int32(1)
        @inbounds next_frontier[position] = neighbor
    end
    return nothing
end

function _kernel_expand_voxel_frontier!(
        distances, next_frontier, next_count,
        frontier, frontier_count::Int32,
        active_id_by_linear, linear_by_active, edge_enabled,
        dim_x::Int32, dim_y::Int32, dim_z::Int32,
        next_distance::Int32)
    position = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    position > frontier_count && return nothing
    @inbounds active = frontier[position]
    @inbounds linear = linear_by_active[active]
    linear0 = linear - Int32(1)
    i0 = rem(linear0, dim_x)
    yz = div(linear0, dim_x)
    j0 = rem(yz, dim_y)
    k0 = div(yz, dim_y)
    plane = dim_x * dim_y
    edge_offset = (active - Int32(1)) * Int32(6)
    if i0 > Int32(0) &&
            @inbounds(edge_enabled[edge_offset + Int32(1)]) != UInt8(0)
        _gpu_enqueue_voxel_neighbor!(
            distances, next_frontier, next_count,
            @inbounds(active_id_by_linear[linear - Int32(1)]), next_distance)
    end
    if i0 + Int32(1) < dim_x &&
            @inbounds(edge_enabled[edge_offset + Int32(2)]) != UInt8(0)
        _gpu_enqueue_voxel_neighbor!(
            distances, next_frontier, next_count,
            @inbounds(active_id_by_linear[linear + Int32(1)]), next_distance)
    end
    if j0 > Int32(0) &&
            @inbounds(edge_enabled[edge_offset + Int32(3)]) != UInt8(0)
        _gpu_enqueue_voxel_neighbor!(
            distances, next_frontier, next_count,
            @inbounds(active_id_by_linear[linear - dim_x]), next_distance)
    end
    if j0 + Int32(1) < dim_y &&
            @inbounds(edge_enabled[edge_offset + Int32(4)]) != UInt8(0)
        _gpu_enqueue_voxel_neighbor!(
            distances, next_frontier, next_count,
            @inbounds(active_id_by_linear[linear + dim_x]), next_distance)
    end
    if k0 > Int32(0) &&
            @inbounds(edge_enabled[edge_offset + Int32(5)]) != UInt8(0)
        _gpu_enqueue_voxel_neighbor!(
            distances, next_frontier, next_count,
            @inbounds(active_id_by_linear[linear - plane]), next_distance)
    end
    if k0 + Int32(1) < dim_z &&
            @inbounds(edge_enabled[edge_offset + Int32(6)]) != UInt8(0)
        _gpu_enqueue_voxel_neighbor!(
            distances, next_frontier, next_count,
            @inbounds(active_id_by_linear[linear + plane]), next_distance)
    end
    return nothing
end

@inline function _gpu_certify_voxel_neighbor!(
        distance::Int32, best_predecessor::Int32, neighbor::Int32,
        distances, certificate_violations)
    neighbor == Int32(0) && return best_predecessor
    @inbounds neighbor_distance = distances[neighbor]
    infinity = typemax(Int32)
    if distance == infinity
        neighbor_distance == infinity || CUDA.atomic_add!(
            pointer(certificate_violations), Int32(1))
        return best_predecessor
    end
    if neighbor_distance == infinity
        CUDA.atomic_add!(pointer(certificate_violations), Int32(1))
        return best_predecessor
    end
    distance <= neighbor_distance + Int32(1) || CUDA.atomic_add!(
        pointer(certificate_violations), Int32(1))
    if distance > Int32(0) &&
            neighbor_distance == distance - Int32(1) &&
            (best_predecessor == Int32(0) || neighbor < best_predecessor)
        return neighbor
    end
    return best_predecessor
end

function _kernel_certify_voxel_predecessors!(
        predecessors, certificate_violations, distances,
        active_id_by_linear, linear_by_active, edge_enabled,
        dim_x::Int32, dim_y::Int32, dim_z::Int32)
    active = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    active > length(distances) && return nothing
    @inbounds linear = linear_by_active[active]
    @inbounds distance = distances[active]
    if distance < Int32(0)
        CUDA.atomic_add!(pointer(certificate_violations), Int32(1))
        @inbounds predecessors[active] = Int32(0)
        return nothing
    end
    linear0 = linear - Int32(1)
    i0 = rem(linear0, dim_x)
    yz = div(linear0, dim_x)
    j0 = rem(yz, dim_y)
    k0 = div(yz, dim_y)
    plane = dim_x * dim_y
    edge_offset = (active - Int32(1)) * Int32(6)
    best = Int32(0)
    if i0 > Int32(0) &&
            @inbounds(edge_enabled[edge_offset + Int32(1)]) != UInt8(0)
        best = _gpu_certify_voxel_neighbor!(distance, best,
            @inbounds(active_id_by_linear[linear - Int32(1)]),
            distances, certificate_violations)
    end
    if i0 + Int32(1) < dim_x &&
            @inbounds(edge_enabled[edge_offset + Int32(2)]) != UInt8(0)
        best = _gpu_certify_voxel_neighbor!(distance, best,
            @inbounds(active_id_by_linear[linear + Int32(1)]),
            distances, certificate_violations)
    end
    if j0 > Int32(0) &&
            @inbounds(edge_enabled[edge_offset + Int32(3)]) != UInt8(0)
        best = _gpu_certify_voxel_neighbor!(distance, best,
            @inbounds(active_id_by_linear[linear - dim_x]),
            distances, certificate_violations)
    end
    if j0 + Int32(1) < dim_y &&
            @inbounds(edge_enabled[edge_offset + Int32(4)]) != UInt8(0)
        best = _gpu_certify_voxel_neighbor!(distance, best,
            @inbounds(active_id_by_linear[linear + dim_x]),
            distances, certificate_violations)
    end
    if k0 > Int32(0) &&
            @inbounds(edge_enabled[edge_offset + Int32(5)]) != UInt8(0)
        best = _gpu_certify_voxel_neighbor!(distance, best,
            @inbounds(active_id_by_linear[linear - plane]),
            distances, certificate_violations)
    end
    if k0 + Int32(1) < dim_z &&
            @inbounds(edge_enabled[edge_offset + Int32(6)]) != UInt8(0)
        best = _gpu_certify_voxel_neighbor!(distance, best,
            @inbounds(active_id_by_linear[linear + plane]),
            distances, certificate_violations)
    end
    if distance != typemax(Int32) && distance > Int32(0) &&
            best == Int32(0)
        CUDA.atomic_add!(pointer(certificate_violations), Int32(1))
    end
    @inbounds predecessors[active] = best
    return nothing
end

@inline function _gpu_neumaier_add(
        total::Float64, correction::Float64, value::Float64)
    next_total = total + value
    next_correction = if abs(total) >= abs(value)
        correction + (total - next_total) + value
    else
        correction + (value - next_total) + total
    end
    return next_total, next_correction
end

function _kernel_ordered_terminal_centroids_serial!(
        output_x, output_y, output_z,
        terminal_x, terminal_y, terminal_z, permutation,
        range_first, range_last)
    range = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    range > length(range_first) && return nothing
    @inbounds begin
        first_position = range_first[range]
        last_position = range_last[range]
        count = last_position - first_position + Int32(1)
        sx = 0.0
        sy = 0.0
        sz = 0.0
        cx = 0.0
        cy = 0.0
        cz = 0.0
        position = first_position
        while position <= last_position
            terminal = permutation[position]
            sx, cx = _gpu_neumaier_add(sx, cx, terminal_x[terminal])
            sy, cy = _gpu_neumaier_add(sy, cy, terminal_y[terminal])
            sz, cz = _gpu_neumaier_add(sz, cz, terminal_z[terminal])
            position += Int32(1)
        end
        inverse_count = 1.0 / Float64(count)
        output_x[range] = (sx + cx) * inverse_count
        output_y[range] = (sy + cy) * inverse_count
        output_z[range] = (sz + cz) * inverse_count
    end
    return nothing
end

function _kernel_ordered_terminal_centroids_block!(
        output_x, output_y, output_z,
        terminal_x, terminal_y, terminal_z, permutation,
        range_first, range_last)
    range = blockIdx().x
    range > length(range_first) && return nothing
    thread = threadIdx().x
    shared = CuStaticSharedArray(Float64, (6, 256))
    @inbounds begin
        first_position = range_first[range]
        last_position = range_last[range]
        sx = 0.0
        sy = 0.0
        sz = 0.0
        cx = 0.0
        cy = 0.0
        cz = 0.0
        position = first_position + thread - Int32(1)
        while position <= last_position
            terminal = permutation[position]
            sx, cx = _gpu_neumaier_add(sx, cx, terminal_x[terminal])
            sy, cy = _gpu_neumaier_add(sy, cy, terminal_y[terminal])
            sz, cz = _gpu_neumaier_add(sz, cz, terminal_z[terminal])
            position += blockDim().x
        end
        shared[1, thread] = sx
        shared[2, thread] = cx
        shared[3, thread] = sy
        shared[4, thread] = cy
        shared[5, thread] = sz
        shared[6, thread] = cz
    end
    sync_threads()
    stride = blockDim().x >>> 1
    while stride >= Int32(1)
        if thread <= stride
            @inbounds begin
                first_x = shared[1, thread] + shared[2, thread]
                second_x = shared[1, thread + stride] +
                    shared[2, thread + stride]
                first_y = shared[3, thread] + shared[4, thread]
                second_y = shared[3, thread + stride] +
                    shared[4, thread + stride]
                first_z = shared[5, thread] + shared[6, thread]
                second_z = shared[5, thread + stride] +
                    shared[6, thread + stride]
                sx, cx = _gpu_neumaier_add(first_x, 0.0, second_x)
                sy, cy = _gpu_neumaier_add(first_y, 0.0, second_y)
                sz, cz = _gpu_neumaier_add(first_z, 0.0, second_z)
                shared[1, thread] = sx
                shared[2, thread] = cx
                shared[3, thread] = sy
                shared[4, thread] = cy
                shared[5, thread] = sz
                shared[6, thread] = cz
            end
        end
        sync_threads()
        stride >>>= 1
    end
    if thread == Int32(1)
        @inbounds begin
            count = range_last[range] - range_first[range] + Int32(1)
            inverse_count = 1.0 / Float64(count)
            output_x[range] =
                (shared[1, 1] + shared[2, 1]) * inverse_count
            output_y[range] =
                (shared[3, 1] + shared[4, 1]) * inverse_count
            output_z[range] =
                (shared[5, 1] + shared[6, 1]) * inverse_count
        end
    end
    return nothing
end

@inline function _gpu_murray_diameter(
        count::Int32, terminal_diameter_cm::Float64,
        gamma::Float64, proximal_gamma::Float64,
        transition_diameter_cm::Float64)
    n = Float64(count)
    if !isfinite(transition_diameter_cm)
        return terminal_diameter_cm * n^(1.0 / gamma)
    end
    effective_transition_cm = max(
        terminal_diameter_cm, transition_diameter_cm)
    n_transition = (effective_transition_cm / terminal_diameter_cm)^gamma
    n <= n_transition &&
        return terminal_diameter_cm * n^(1.0 / gamma)
    return effective_transition_cm *
        (n / n_transition)^(1.0 / proximal_gamma)
end

@inline function _gpu_murray_work_density(
        count::Int32, terminal_diameter_cm::Float64,
        gamma::Float64, proximal_gamma::Float64,
        transition_diameter_cm::Float64)
    diameter_cm = _gpu_murray_diameter(
        count, terminal_diameter_cm, gamma, proximal_gamma,
        transition_diameter_cm)
    n = Float64(count)
    terminal_to_segment = terminal_diameter_cm / diameter_cm
    segment_to_terminal = diameter_cm / terminal_diameter_cm
    return n * n * terminal_to_segment^4 +
        2.0 * segment_to_terminal^2
end

@inline _gpu_norm3(x::Float64, y::Float64, z::Float64) =
    sqrt(x * x + y * y + z * z)

@inline function _gpu_weighted_endpoint_optimal(
        x::Float64, y::Float64, z::Float64, own_weight::Float64,
        ax::Float64, ay::Float64, az::Float64, first_weight::Float64,
        bx::Float64, by::Float64, bz::Float64, second_weight::Float64,
        singular_tolerance_cm::Float64)
    residual_x = 0.0
    residual_y = 0.0
    residual_z = 0.0
    coincident_weight = own_weight
    dax = ax - x
    day = ay - y
    daz = az - z
    first_distance = _gpu_norm3(dax, day, daz)
    if first_distance <= singular_tolerance_cm
        coincident_weight += first_weight
    else
        scale = first_weight / first_distance
        residual_x += scale * dax
        residual_y += scale * day
        residual_z += scale * daz
    end
    dbx = bx - x
    dby = by - y
    dbz = bz - z
    second_distance = _gpu_norm3(dbx, dby, dbz)
    if second_distance <= singular_tolerance_cm
        coincident_weight += second_weight
    else
        scale = second_weight / second_distance
        residual_x += scale * dbx
        residual_y += scale * dby
        residual_z += scale * dbz
    end
    return _gpu_norm3(residual_x, residual_y, residual_z) <=
        coincident_weight * (1.0 + 64eps(Float64))
end

@inline function _gpu_parent_circle_value_derivative(
        theta::Float64,
        p0x::Float64, p0y::Float64, p0z::Float64,
        p1x::Float64, p1y::Float64, p1z::Float64,
        p2x::Float64, p2y::Float64, p2z::Float64,
        w0::Float64, w1::Float64, w2::Float64,
        minimum_parent_length_cm::Float64,
        e1x::Float64, e1y::Float64, e1z::Float64,
        e2x::Float64, e2y::Float64, e2z::Float64,
        singular_tolerance_cm::Float64)
    cosine = cos(theta)
    sine = sin(theta)
    nx = cosine * e1x + sine * e2x
    ny = cosine * e1y + sine * e2y
    nz = cosine * e1z + sine * e2z
    tx = -sine * e1x + cosine * e2x
    ty = -sine * e1y + cosine * e2y
    tz = -sine * e1z + cosine * e2z
    x = p0x + minimum_parent_length_cm * nx
    y = p0y + minimum_parent_length_cm * ny
    z = p0z + minimum_parent_length_cm * nz
    v1x = x - p1x
    v1y = y - p1y
    v1z = z - p1z
    v2x = x - p2x
    v2y = y - p2y
    v2z = z - p2z
    r1 = _gpu_norm3(v1x, v1y, v1z)
    r2 = _gpu_norm3(v2x, v2y, v2z)
    if min(r1, r2) <= singular_tolerance_cm
        return w0 * minimum_parent_length_cm + w1 * r1 + w2 * r2,
            0.0, false
    end
    velocity_scale = minimum_parent_length_cm
    derivative = w1 * velocity_scale *
            (v1x * tx + v1y * ty + v1z * tz) / r1 +
        w2 * velocity_scale *
            (v2x * tx + v2y * ty + v2z * tz) / r2
    return w0 * minimum_parent_length_cm + w1 * r1 + w2 * r2,
        derivative, true
end

@inline function _gpu_minimum_parent_circle_murray(
        p0x::Float64, p0y::Float64, p0z::Float64,
        p1x::Float64, p1y::Float64, p1z::Float64,
        p2x::Float64, p2y::Float64, p2z::Float64,
        w0::Float64, w1::Float64, w2::Float64,
        minimum_parent_length_cm::Float64,
        singular_tolerance_cm::Float64,
        relative_kkt_tolerance::Float64)
    d1x = p1x - p0x
    d1y = p1y - p0y
    d1z = p1z - p0z
    d2x = p2x - p0x
    d2y = p2y - p0y
    d2z = p2z - p0z
    r1_parent = _gpu_norm3(d1x, d1y, d1z)
    r2_parent = _gpu_norm3(d2x, d2y, d2z)
    e1x = 1.0
    e1y = 0.0
    e1z = 0.0
    if r1_parent > singular_tolerance_cm
        e1x = d1x / r1_parent
        e1y = d1y / r1_parent
        e1z = d1z / r1_parent
    elseif r2_parent > singular_tolerance_cm
        e1x = d2x / r2_parent
        e1y = d2y / r2_parent
        e1z = d2z / r2_parent
    end
    projection = d2x * e1x + d2y * e1y + d2z * e1z
    transverse_x = d2x - projection * e1x
    transverse_y = d2y - projection * e1y
    transverse_z = d2z - projection * e1z
    transverse_norm = _gpu_norm3(
        transverse_x, transverse_y, transverse_z)
    if transverse_norm <= singular_tolerance_cm
        rx = 0.0
        ry = 0.0
        rz = 0.0
        if abs(e1x) <= abs(e1y) && abs(e1x) <= abs(e1z)
            rx = 1.0
        elseif abs(e1y) <= abs(e1z)
            ry = 1.0
        else
            rz = 1.0
        end
        transverse_x = e1y * rz - e1z * ry
        transverse_y = e1z * rx - e1x * rz
        transverse_z = e1x * ry - e1y * rx
        transverse_norm = _gpu_norm3(
            transverse_x, transverse_y, transverse_z)
    end
    e2x = transverse_x / transverse_norm
    e2y = transverse_y / transverse_norm
    e2z = transverse_z / transverse_norm
    grid_count = Int32(64)
    step = 2.0 * pi / Float64(grid_count)
    coordinate_scale_cm = max(
        abs(p0x), max(abs(p0y), max(abs(p0z),
        max(abs(p1x), max(abs(p1y), max(abs(p1z),
        max(abs(p2x), max(abs(p2y), abs(p2z)))))))))
    objective_roundoff_cm = 512eps(Float64) * (w0 + w1 + w2) *
        max(minimum_parent_length_cm,
            max(r1_parent, max(r2_parent, coordinate_scale_cm)))
    x = p0x + minimum_parent_length_cm * e1x
    y = p0y + minimum_parent_length_cm * e1y
    z = p0z + minimum_parent_length_cm * e1z
    best_objective = Inf
    found_stationary_minimum = false
    certified = false
    previous_theta = 0.0
    _, previous_derivative, previous_smooth =
        _gpu_parent_circle_value_derivative(
            previous_theta, p0x, p0y, p0z, p1x, p1y, p1z,
            p2x, p2y, p2z, w0, w1, w2,
            minimum_parent_length_cm,
            e1x, e1y, e1z, e2x, e2y, e2z,
            singular_tolerance_cm)
    for index in Int32(1):grid_count
        current_theta = Float64(index) * step
        _, current_derivative, current_smooth =
            _gpu_parent_circle_value_derivative(
                current_theta, p0x, p0y, p0z, p1x, p1y, p1z,
                p2x, p2y, p2z, w0, w1, w2,
                minimum_parent_length_cm,
                e1x, e1y, e1z, e2x, e2y, e2z,
                singular_tolerance_cm)
        bracketed = previous_smooth && current_smooth &&
            ((previous_derivative < 0.0 && current_derivative >= 0.0) ||
             (previous_derivative <= 0.0 && current_derivative > 0.0))
        if bracketed
            lower = previous_theta
            upper = current_theta
            for _ in Int32(1):Int32(96)
                midpoint = 0.5 * (lower + upper)
                _, derivative, smooth =
                    _gpu_parent_circle_value_derivative(
                        midpoint, p0x, p0y, p0z,
                        p1x, p1y, p1z, p2x, p2y, p2z,
                        w0, w1, w2, minimum_parent_length_cm,
                        e1x, e1y, e1z, e2x, e2y, e2z,
                        singular_tolerance_cm)
                smooth || break
                if derivative <= 0.0
                    lower = midpoint
                else
                    upper = midpoint
                end
            end
            theta = 0.5 * (lower + upper)
            cosine = cos(theta)
            sine = sin(theta)
            nx = cosine * e1x + sine * e2x
            ny = cosine * e1y + sine * e2y
            nz = cosine * e1z + sine * e2z
            trial_x = p0x + minimum_parent_length_cm * nx
            trial_y = p0y + minimum_parent_length_cm * ny
            trial_z = p0z + minimum_parent_length_cm * nz
            trial_objective, final_derivative, final_smooth =
                _gpu_parent_circle_value_derivative(
                    theta, p0x, p0y, p0z, p1x, p1y, p1z,
                    p2x, p2y, p2z, w0, w1, w2,
                    minimum_parent_length_cm,
                    e1x, e1y, e1z, e2x, e2y, e2z,
                    singular_tolerance_cm)
            tied = abs(trial_objective - best_objective) <=
                objective_roundoff_cm
            lexicographically_less = trial_x < x ||
                (trial_x == x && (trial_y < y ||
                 (trial_y == y && trial_z < z)))
            if !found_stationary_minimum ||
                    trial_objective <
                        best_objective - objective_roundoff_cm ||
                    (tied && lexicographically_less)
                x = trial_x
                y = trial_y
                z = trial_z
                best_objective = trial_objective
                certified = final_smooth &&
                    abs(final_derivative) <=
                        0.5relative_kkt_tolerance *
                        minimum_parent_length_cm * (w0 + w1 + w2)
                found_stationary_minimum = true
            end
        end
        previous_theta = current_theta
        previous_derivative = current_derivative
        previous_smooth = current_smooth
    end
    if !found_stationary_minimum
        _, initial_derivative, initial_smooth =
            _gpu_parent_circle_value_derivative(
                0.0, p0x, p0y, p0z, p1x, p1y, p1z,
            p2x, p2y, p2z, w0, w1, w2,
            minimum_parent_length_cm,
            e1x, e1y, e1z, e2x, e2y, e2z,
            singular_tolerance_cm)
        certified = initial_smooth &&
            abs(initial_derivative) <= 0.5relative_kkt_tolerance *
                minimum_parent_length_cm * (w0 + w1 + w2)
    end
    return x, y, z, certified
end

@inline function _gpu_minimum_parent_sphere_murray(
        p0x::Float64, p0y::Float64, p0z::Float64,
        p1x::Float64, p1y::Float64, p1z::Float64,
        p2x::Float64, p2y::Float64, p2z::Float64,
        w0::Float64, w1::Float64, w2::Float64,
        minimum_parent_length_cm::Float64,
        singular_tolerance_cm::Float64,
        relative_kkt_tolerance::Float64)
    circle_x, circle_y, circle_z, circle_certified =
        _gpu_minimum_parent_circle_murray(
            p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z,
            w0, w1, w2, minimum_parent_length_cm,
            singular_tolerance_cm, relative_kkt_tolerance)
    circle_certified &&
        return circle_x, circle_y, circle_z, true
    # The unconstrained endpoint subgradient points toward the deterministic
    # steepest feasible direction.  Starting there makes the common heavily
    # weighted-parent case a near-direct solve; unresolved rows are still
    # recomputed by the independent CPU boundary optimizer.
    d1x = p1x - p0x
    d1y = p1y - p0y
    d1z = p1z - p0z
    d2x = p2x - p0x
    d2y = p2y - p0y
    d2z = p2z - p0z
    r1_parent = _gpu_norm3(d1x, d1y, d1z)
    r2_parent = _gpu_norm3(d2x, d2y, d2z)
    pull_x = 0.0
    pull_y = 0.0
    pull_z = 0.0
    if r1_parent > singular_tolerance_cm
        pull_x += w1 * d1x / r1_parent
        pull_y += w1 * d1y / r1_parent
        pull_z += w1 * d1z / r1_parent
    end
    if r2_parent > singular_tolerance_cm
        pull_x += w2 * d2x / r2_parent
        pull_y += w2 * d2y / r2_parent
        pull_z += w2 * d2z / r2_parent
    end
    pull_norm = _gpu_norm3(pull_x, pull_y, pull_z)
    if pull_norm <= singular_tolerance_cm
        if r1_parent >= r2_parent && r1_parent > singular_tolerance_cm
            pull_x = d1x
            pull_y = d1y
            pull_z = d1z
            pull_norm = r1_parent
        elseif r2_parent > singular_tolerance_cm
            pull_x = d2x
            pull_y = d2y
            pull_z = d2z
            pull_norm = r2_parent
        else
            pull_x = 1.0
            pull_y = 0.0
            pull_z = 0.0
            pull_norm = 1.0
        end
    end
    nx = pull_x / pull_norm
    ny = pull_y / pull_norm
    nz = pull_z / pull_norm
    x = p0x + minimum_parent_length_cm * nx
    y = p0y + minimum_parent_length_cm * ny
    z = p0z + minimum_parent_length_cm * nz
    weight_sum = w0 + w1 + w2
    certified = false
    for _ in Int32(1):Int32(64)
        v1x = x - p1x
        v1y = y - p1y
        v1z = z - p1z
        v2x = x - p2x
        v2y = y - p2y
        v2z = z - p2z
        r1 = _gpu_norm3(v1x, v1y, v1z)
        r2 = _gpu_norm3(v2x, v2y, v2z)
        min(r1, r2) > singular_tolerance_cm || break
        u1x = v1x / r1
        u1y = v1y / r1
        u1z = v1z / r1
        u2x = v2x / r2
        u2y = v2y / r2
        u2z = v2z / r2
        gx = w0 * nx + w1 * u1x + w2 * u2x
        gy = w0 * ny + w1 * u1y + w2 * u2y
        gz = w0 * nz + w1 * u1z + w2 * u2z
        radial = gx * nx + gy * ny + gz * nz
        tx = gx - radial * nx
        ty = gy - radial * ny
        tz = gz - radial * nz
        tangential_norm = _gpu_norm3(tx, ty, tz)
        if tangential_norm / weight_sum <= 0.5relative_kkt_tolerance &&
                radial / weight_sum >= -0.5relative_kkt_tolerance
            certified = true
            break
        end

        # Deterministic orthonormal tangent basis.
        rx = 0.0
        ry = 0.0
        rz = 0.0
        if abs(nx) <= abs(ny) && abs(nx) <= abs(nz)
            rx = 1.0
        elseif abs(ny) <= abs(nz)
            ry = 1.0
        else
            rz = 1.0
        end
        e1x = ny * rz - nz * ry
        e1y = nz * rx - nx * rz
        e1z = nx * ry - ny * rx
        e1norm = _gpu_norm3(e1x, e1y, e1z)
        e1x /= e1norm
        e1y /= e1norm
        e1z /= e1norm
        e2x = ny * e1z - nz * e1y
        e2y = nz * e1x - nx * e1z
        e2z = nx * e1y - ny * e1x
        g1 = tx * e1x + ty * e1y + tz * e1z
        g2 = tx * e2x + ty * e2y + tz * e2z

        u1e1 = u1x * e1x + u1y * e1y + u1z * e1z
        u1e2 = u1x * e2x + u1y * e2y + u1z * e2z
        u2e1 = u2x * e1x + u2y * e1y + u2z * e1z
        u2e2 = u2x * e2x + u2y * e2y + u2z * e2z
        h11 = w0 / minimum_parent_length_cm +
            w1 * (1.0 - u1e1 * u1e1) / r1 +
            w2 * (1.0 - u2e1 * u2e1) / r2 -
            radial / minimum_parent_length_cm
        h12 = -w1 * u1e1 * u1e2 / r1 -
            w2 * u2e1 * u2e2 / r2
        h22 = w0 / minimum_parent_length_cm +
            w1 * (1.0 - u1e2 * u1e2) / r1 +
            w2 * (1.0 - u2e2 * u2e2) / r2 -
            radial / minimum_parent_length_cm
        determinant = h11 * h22 - h12 * h12
        hessian_scale = max(abs(h11), max(abs(h12), max(abs(h22), 1.0)))
        direction_x = 0.0
        direction_y = 0.0
        direction_z = 0.0
        if h11 > 0.0 && h22 > 0.0 &&
                determinant > 256eps(Float64) * hessian_scale^2
            step1 = (h22 * g1 - h12 * g2) / determinant
            step2 = (-h12 * g1 + h11 * g2) / determinant
            direction_x = step1 * e1x + step2 * e2x
            direction_y = step1 * e1y + step2 * e2y
            direction_z = step1 * e1z + step2 * e2z
        else
            gradient_scale = minimum_parent_length_cm / weight_sum
            direction_x = gradient_scale * tx
            direction_y = gradient_scale * ty
            direction_z = gradient_scale * tz
        end
        direction_norm = _gpu_norm3(
            direction_x, direction_y, direction_z)
        direction_norm > 0.0 && isfinite(direction_norm) || break
        objective = w0 * minimum_parent_length_cm + w1 * r1 + w2 * r2
        alpha = 1.0
        accepted = false
        for _ in Int32(1):Int32(20)
            trial_nx = nx - alpha * direction_x / minimum_parent_length_cm
            trial_ny = ny - alpha * direction_y / minimum_parent_length_cm
            trial_nz = nz - alpha * direction_z / minimum_parent_length_cm
            trial_norm = _gpu_norm3(trial_nx, trial_ny, trial_nz)
            if trial_norm > singular_tolerance_cm
                trial_nx /= trial_norm
                trial_ny /= trial_norm
                trial_nz /= trial_norm
                trial_x = p0x + minimum_parent_length_cm * trial_nx
                trial_y = p0y + minimum_parent_length_cm * trial_ny
                trial_z = p0z + minimum_parent_length_cm * trial_nz
                trial_r1 = _gpu_norm3(
                    trial_x - p1x, trial_y - p1y, trial_z - p1z)
                trial_r2 = _gpu_norm3(
                    trial_x - p2x, trial_y - p2y, trial_z - p2z)
                if min(trial_r1, trial_r2) > singular_tolerance_cm &&
                        w0 * minimum_parent_length_cm +
                            w1 * trial_r1 + w2 * trial_r2 <= objective
                    nx = trial_nx
                    ny = trial_ny
                    nz = trial_nz
                    x = trial_x
                    y = trial_y
                    z = trial_z
                    accepted = true
                    break
                end
            end
            alpha *= 0.5
        end
        accepted || break
    end
    return x, y, z, certified
end

"""
One CUDA thread solves one independent convex three-point Murray junction.

The iteration is a deterministic Float64 Weiszfeld proposal. Singular and
slowly convergent cases are intentionally left for the CPU authority; every
row is independently certified after download.
"""
function _kernel_murray_bifurcation_points!(
        output_x, output_y, output_z, status, constraint_active,
        anchor_x, anchor_y, anchor_z,
        first_x, first_y, first_z,
        second_x, second_y, second_z,
        first_counts, second_counts,
        terminal_diameter_cm::Float64,
        gamma::Float64, proximal_gamma::Float64,
        transition_diameter_cm::Float64,
        maximum_iterations::Int32,
        minimum_parent_lengths_cm,
        relative_kkt_tolerance::Float64)
    junction = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    junction > length(output_x) && return nothing
    @inbounds begin
        p0x = anchor_x[junction]
        p0y = anchor_y[junction]
        p0z = anchor_z[junction]
        p1x = first_x[junction]
        p1y = first_y[junction]
        p1z = first_z[junction]
        p2x = second_x[junction]
        p2y = second_y[junction]
        p2z = second_z[junction]
        first_count = first_counts[junction]
        second_count = second_counts[junction]
        parent_count = first_count + second_count
        w0 = _gpu_murray_work_density(
            parent_count, terminal_diameter_cm, gamma, proximal_gamma,
            transition_diameter_cm)
        w1 = _gpu_murray_work_density(
            first_count, terminal_diameter_cm, gamma, proximal_gamma,
            transition_diameter_cm)
        w2 = _gpu_murray_work_density(
            second_count, terminal_diameter_cm, gamma, proximal_gamma,
            transition_diameter_cm)
        d01 = _gpu_norm3(p1x - p0x, p1y - p0y, p1z - p0z)
        d02 = _gpu_norm3(p2x - p0x, p2y - p0y, p2z - p0z)
        d12 = _gpu_norm3(p2x - p1x, p2y - p1y, p2z - p1z)
        geometric_scale_cm = max(d01, max(d02, d12))
        singular_tolerance_cm = max(
            1.0e-12, 64eps(Float64) * max(geometric_scale_cm, 1.0))
        minimum_parent_length_cm = minimum_parent_lengths_cm[junction]

        if _gpu_weighted_endpoint_optimal(
                p0x, p0y, p0z, w0,
                p1x, p1y, p1z, w1,
                p2x, p2y, p2z, w2, singular_tolerance_cm)
            x, y, z, certified = _gpu_minimum_parent_sphere_murray(
                p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z,
                w0, w1, w2, minimum_parent_length_cm,
                singular_tolerance_cm, relative_kkt_tolerance)
            output_x[junction] = x
            output_y[junction] = y
            output_z[junction] = z
            constraint_active[junction] = UInt8(1)
            status[junction] = certified ? UInt8(4) : UInt8(0)
            return nothing
        elseif _gpu_weighted_endpoint_optimal(
                p1x, p1y, p1z, w1,
                p0x, p0y, p0z, w0,
                p2x, p2y, p2z, w2, singular_tolerance_cm)
            if d01 < minimum_parent_length_cm
                x, y, z, certified = _gpu_minimum_parent_sphere_murray(
                    p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z,
                    w0, w1, w2, minimum_parent_length_cm,
                    singular_tolerance_cm, relative_kkt_tolerance)
                output_x[junction] = x
                output_y[junction] = y
                output_z[junction] = z
                constraint_active[junction] = UInt8(1)
                status[junction] = certified ? UInt8(4) : UInt8(0)
            else
                output_x[junction] = p1x
                output_y[junction] = p1y
                output_z[junction] = p1z
                status[junction] = UInt8(1)
            end
            return nothing
        elseif _gpu_weighted_endpoint_optimal(
                p2x, p2y, p2z, w2,
                p0x, p0y, p0z, w0,
                p1x, p1y, p1z, w1, singular_tolerance_cm)
            if d02 < minimum_parent_length_cm
                x, y, z, certified = _gpu_minimum_parent_sphere_murray(
                    p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z,
                    w0, w1, w2, minimum_parent_length_cm,
                    singular_tolerance_cm, relative_kkt_tolerance)
                output_x[junction] = x
                output_y[junction] = y
                output_z[junction] = z
                constraint_active[junction] = UInt8(1)
                status[junction] = certified ? UInt8(4) : UInt8(0)
            else
                output_x[junction] = p2x
                output_y[junction] = p2y
                output_z[junction] = p2z
                status[junction] = UInt8(1)
            end
            return nothing
        end

        weight_sum = w0 + w1 + w2
        x = (w0 * p0x + w1 * p1x + w2 * p2x) / weight_sum
        y = (w0 * p0y + w1 * p1y + w2 * p2y) / weight_sum
        z = (w0 * p0z + w1 * p1z + w2 * p2z) / weight_sum
        converged = false
        for _ in Int32(1):maximum_iterations
            r0 = _gpu_norm3(x - p0x, y - p0y, z - p0z)
            r1 = _gpu_norm3(x - p1x, y - p1y, z - p1z)
            r2 = _gpu_norm3(x - p2x, y - p2y, z - p2z)
            if min(r0, min(r1, r2)) <= singular_tolerance_cm
                break
            end
            q0 = w0 / r0
            q1 = w1 / r1
            q2 = w2 / r2
            denominator = q0 + q1 + q2
            next_x = (q0 * p0x + q1 * p1x + q2 * p2x) / denominator
            next_y = (q0 * p0y + q1 * p1y + q2 * p2y) / denominator
            next_z = (q0 * p0z + q1 * p1z + q2 * p2z) / denominator
            step = _gpu_norm3(next_x - x, next_y - y, next_z - z)
            x = next_x
            y = next_y
            z = next_z
            if step <= singular_tolerance_cm
                converged = true
                break
            end
        end
        # Weiszfeld is globally convergent but becomes only linearly convergent
        # near a heavily weighted site. Polish the smooth, nonendpoint case in
        # the triangle plane with a safeguarded 2-D Newton solve. The line
        # search preserves objective descent; core still supplies the exact
        # Float64 KKT certificate after download.
        basis_x = p1x - p0x
        basis_y = p1y - p0y
        basis_z = p1z - p0z
        basis_norm = _gpu_norm3(basis_x, basis_y, basis_z)
        other_x = p2x - p0x
        other_y = p2y - p0y
        other_z = p2z - p0z
        if basis_norm <= singular_tolerance_cm
            basis_x = other_x
            basis_y = other_y
            basis_z = other_z
            basis_norm = _gpu_norm3(basis_x, basis_y, basis_z)
            other_x = p1x - p0x
            other_y = p1y - p0y
            other_z = p1z - p0z
        end
        newton_certified = false
        if basis_norm > singular_tolerance_cm
            e1x = basis_x / basis_norm
            e1y = basis_y / basis_norm
            e1z = basis_z / basis_norm
            projection = other_x * e1x + other_y * e1y + other_z * e1z
            plane_x = other_x - projection * e1x
            plane_y = other_y - projection * e1y
            plane_z = other_z - projection * e1z
            plane_norm = _gpu_norm3(plane_x, plane_y, plane_z)
            if plane_norm > singular_tolerance_cm
                e2x = plane_x / plane_norm
                e2y = plane_y / plane_norm
                e2z = plane_z / plane_norm
                for _ in Int32(1):Int32(16)
                    d0x = x - p0x
                    d0y = y - p0y
                    d0z = z - p0z
                    d1x = x - p1x
                    d1y = y - p1y
                    d1z = z - p1z
                    d2x = x - p2x
                    d2y = y - p2y
                    d2z = z - p2z
                    r0 = _gpu_norm3(d0x, d0y, d0z)
                    r1 = _gpu_norm3(d1x, d1y, d1z)
                    r2 = _gpu_norm3(d2x, d2y, d2z)
                    min(r0, min(r1, r2)) > singular_tolerance_cm || break
                    u0 = (d0x * e1x + d0y * e1y + d0z * e1z) / r0
                    v0 = (d0x * e2x + d0y * e2y + d0z * e2z) / r0
                    u1 = (d1x * e1x + d1y * e1y + d1z * e1z) / r1
                    v1 = (d1x * e2x + d1y * e2y + d1z * e2z) / r1
                    u2 = (d2x * e1x + d2y * e1y + d2z * e1z) / r2
                    v2 = (d2x * e2x + d2y * e2y + d2z * e2z) / r2
                    gradient_u = w0 * u0 + w1 * u1 + w2 * u2
                    gradient_v = w0 * v0 + w1 * v1 + w2 * v2
                    normalized_gradient = _gpu_norm3(
                        gradient_u, gradient_v, 0.0) / weight_sum
                    if normalized_gradient <=
                            0.5relative_kkt_tolerance
                        newton_certified = true
                        break
                    end
                    h_uu = w0 * (1.0 - u0 * u0) / r0 +
                        w1 * (1.0 - u1 * u1) / r1 +
                        w2 * (1.0 - u2 * u2) / r2
                    h_uv = -w0 * u0 * v0 / r0 -
                        w1 * u1 * v1 / r1 - w2 * u2 * v2 / r2
                    h_vv = w0 * (1.0 - v0 * v0) / r0 +
                        w1 * (1.0 - v1 * v1) / r1 +
                        w2 * (1.0 - v2 * v2) / r2
                    determinant = h_uu * h_vv - h_uv * h_uv
                    hessian_scale = max(abs(h_uu), max(abs(h_uv), abs(h_vv)))
                    determinant > 256eps(Float64) * hessian_scale^2 || break
                    step_u = (h_vv * gradient_u - h_uv * gradient_v) /
                        determinant
                    step_v = (-h_uv * gradient_u + h_uu * gradient_v) /
                        determinant
                    direction_x = step_u * e1x + step_v * e2x
                    direction_y = step_u * e1y + step_v * e2y
                    direction_z = step_u * e1z + step_v * e2z
                    objective = w0 * r0 + w1 * r1 + w2 * r2
                    alpha = 1.0
                    accepted_step = false
                    for _ in Int32(1):Int32(16)
                        trial_x = x - alpha * direction_x
                        trial_y = y - alpha * direction_y
                        trial_z = z - alpha * direction_z
                        trial_r0 = _gpu_norm3(
                            trial_x - p0x, trial_y - p0y, trial_z - p0z)
                        trial_r1 = _gpu_norm3(
                            trial_x - p1x, trial_y - p1y, trial_z - p1z)
                        trial_r2 = _gpu_norm3(
                            trial_x - p2x, trial_y - p2y, trial_z - p2z)
                        if min(trial_r0, min(trial_r1, trial_r2)) >
                                singular_tolerance_cm
                            trial_objective = w0 * trial_r0 +
                                w1 * trial_r1 + w2 * trial_r2
                            if trial_objective <= objective
                                x = trial_x
                                y = trial_y
                                z = trial_z
                                accepted_step = true
                                break
                            end
                        end
                        alpha *= 0.5
                    end
                    accepted_step || break
                end
            end
        end
        if _gpu_norm3(x - p0x, y - p0y, z - p0z) <
                minimum_parent_length_cm
            x, y, z, constrained_certified =
                _gpu_minimum_parent_sphere_murray(
                    p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z,
                    w0, w1, w2, minimum_parent_length_cm,
                    singular_tolerance_cm, relative_kkt_tolerance)
            constraint_active[junction] = UInt8(1)
            status[junction] = constrained_certified ? UInt8(4) : UInt8(0)
        else
            status[junction] = newton_certified ? UInt8(3) :
                (converged ? UInt8(2) : UInt8(0))
        end
        output_x[junction] = x
        output_y[junction] = y
        output_z[junction] = z
    end
    return nothing
end

# A CUDA-positive domain result is deliberately stronger than the CPU DDA:
# every voxel in the closed-segment supercover must be legal. Near-boundary
# endpoints are not decided here; they are sent to the exact CPU one-sided
# endpoint predicate. This separation prevents GPU floating-point ordering
# from acquiring anatomical acceptance authority.
@inline function _gpu_voxel_supercover_cell_legal(
        mask, dim_x::Int32, dim_y::Int32, dim_z::Int32,
        cell_x::Int32, cell_y::Int32, cell_z::Int32)
    if cell_x < Int32(1) || cell_x > dim_x ||
            cell_y < Int32(1) || cell_y > dim_y ||
            cell_z < Int32(1) || cell_z > dim_z
        return false
    end
    linear = cell_x + (cell_y - Int32(1)) * dim_x +
        (cell_z - Int32(1)) * dim_x * dim_y
    return @inbounds mask[linear] != UInt8(0)
end

@inline function _gpu_voxel_endpoint_is_ambiguous(value::Float64)
    nearest_boundary = round(value)
    # This is 128 times the CPU endpoint envelope. Its physical width remains
    # far below a modeled lumen or a voxel. Rows in it are rechecked, not
    # rejected, so conservatism affects throughput only.
    tolerance = 65_536.0 * eps(Float64) * max(abs(value), 1.0)
    return abs(value - nearest_boundary) <= tolerance
end

@inline function _gpu_point_aabb_distance2(
        px::Float64, py::Float64, pz::Float64,
        lo_x::Float64, lo_y::Float64, lo_z::Float64,
        hi_x::Float64, hi_y::Float64, hi_z::Float64)
    dx = px < lo_x ? lo_x - px : px > hi_x ? px - hi_x : 0.0
    dy = py < lo_y ? lo_y - py : py > hi_y ? py - hi_y : 0.0
    dz = pz < lo_z ? lo_z - pz : pz > hi_z ? pz - hi_z : 0.0
    return dx * dx + dy * dy + dz * dz
end

@inline function _gpu_segment_aabb_distance2(
        ax::Float64, ay::Float64, az::Float64,
        bx::Float64, by::Float64, bz::Float64,
        lo_x::Float64, lo_y::Float64, lo_z::Float64,
        hi_x::Float64, hi_y::Float64, hi_z::Float64)
    dx = bx - ax
    dy = by - ay
    dz = bz - az
    breaks = MVector{8, Float64}(undef)
    breaks[1] = 0.0
    breaks[2] = 1.0
    break_count = Int32(2)
    for plane_index in Int32(1):Int32(6)
        direction = plane_index <= Int32(2) ? dx :
            plane_index <= Int32(4) ? dy : dz
        direction == 0.0 && continue
        plane = plane_index == Int32(1) ? lo_x :
            plane_index == Int32(2) ? hi_x :
            plane_index == Int32(3) ? lo_y :
            plane_index == Int32(4) ? hi_y :
            plane_index == Int32(5) ? lo_z : hi_z
        origin = plane_index <= Int32(2) ? ax :
            plane_index <= Int32(4) ? ay : az
        parameter = (plane - origin) / direction
        if 0.0 < parameter && parameter < 1.0
            break_count += Int32(1)
            breaks[break_count] = parameter
        end
    end
    for position in Int32(2):break_count
        value = breaks[position]
        insertion = position
        while insertion > Int32(1) && value < breaks[insertion - Int32(1)]
            breaks[insertion] = breaks[insertion - Int32(1)]
            insertion -= Int32(1)
        end
        breaks[insertion] = value
    end
    best = min(
        _gpu_point_aabb_distance2(
            ax, ay, az, lo_x, lo_y, lo_z, hi_x, hi_y, hi_z),
        _gpu_point_aabb_distance2(
            bx, by, bz, lo_x, lo_y, lo_z, hi_x, hi_y, hi_z))
    for interval in Int32(1):(break_count - Int32(1))
        interval_lower = breaks[interval]
        interval_upper = breaks[interval + Int32(1)]
        midpoint = 0.5 * (interval_lower + interval_upper)
        midpoint_x = ax + midpoint * dx
        midpoint_y = ay + midpoint * dy
        midpoint_z = az + midpoint * dz
        offset_x = midpoint_x < lo_x ? ax - lo_x :
            midpoint_x > hi_x ? ax - hi_x : 0.0
        offset_y = midpoint_y < lo_y ? ay - lo_y :
            midpoint_y > hi_y ? ay - hi_y : 0.0
        offset_z = midpoint_z < lo_z ? az - lo_z :
            midpoint_z > hi_z ? az - hi_z : 0.0
        active_x = offset_x != 0.0
        active_y = offset_y != 0.0
        active_z = offset_z != 0.0
        quadratic = (active_x ? dx * dx : 0.0) +
            (active_y ? dy * dy : 0.0) +
            (active_z ? dz * dz : 0.0)
        linear = (active_x ? dx * offset_x : 0.0) +
            (active_y ? dy * offset_y : 0.0) +
            (active_z ? dz * offset_z : 0.0)
        parameter = quadratic > 0.0 ?
            clamp(-linear / quadratic, interval_lower, interval_upper) :
            interval_lower
        px = ax + parameter * dx
        py = ay + parameter * dy
        pz = az + parameter * dz
        best = min(best, _gpu_point_aabb_distance2(
            px, py, pz, lo_x, lo_y, lo_z, hi_x, hi_y, hi_z))
    end
    return best
end

@inline function _gpu_capsule_voxel_neighborhood_clear(
        mask,
        ax::Float64, ay::Float64, az::Float64,
        bx::Float64, by::Float64, bz::Float64,
        radius_cm::Float64,
        cell_x::Int32, cell_y::Int32, cell_z::Int32,
        padding_x::Int32, padding_y::Int32, padding_z::Int32,
        origin_x::Float64, origin_y::Float64, origin_z::Float64,
        spacing_x::Float64, spacing_y::Float64, spacing_z::Float64,
        dim_x::Int32, dim_y::Int32, dim_z::Int32,
        distance_roundoff2::Float64)
    radius2 = radius_cm * radius_cm
    for k in (cell_z - padding_z):(cell_z + padding_z)
        (k < Int32(1) || k > dim_z) && continue
        for j in (cell_y - padding_y):(cell_y + padding_y)
            (j < Int32(1) || j > dim_y) && continue
            for i in (cell_x - padding_x):(cell_x + padding_x)
                (i < Int32(1) || i > dim_x) && continue
                linear = i + (j - Int32(1)) * dim_x +
                    (k - Int32(1)) * dim_x * dim_y
                @inbounds mask[linear] != UInt8(0) && continue
                lo_x = origin_x + Float64(i - Int32(1)) * spacing_x
                lo_y = origin_y + Float64(j - Int32(1)) * spacing_y
                lo_z = origin_z + Float64(k - Int32(1)) * spacing_z
                distance2 = _gpu_segment_aabb_distance2(
                    ax, ay, az, bx, by, bz,
                    lo_x, lo_y, lo_z,
                    lo_x + spacing_x, lo_y + spacing_y,
                    lo_z + spacing_z)
                distance2 > radius2 + distance_roundoff2 || return false
            end
        end
    end
    return true
end

function _kernel_voxel_capsule_domain!(
        status, mask,
        start_x_cm, start_y_cm, start_z_cm,
        stop_x_cm, stop_y_cm, stop_z_cm, radii_cm,
        origin_x_cm::Float64, origin_y_cm::Float64,
        origin_z_cm::Float64,
        spacing_x_cm::Float64, spacing_y_cm::Float64,
        spacing_z_cm::Float64,
        dim_x::Int32, dim_y::Int32, dim_z::Int32)
    segment = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    segment > length(status) && return nothing
    @inbounds begin
        ax = start_x_cm[segment]
        ay = start_y_cm[segment]
        az = start_z_cm[segment]
        bx = stop_x_cm[segment]
        by = stop_y_cm[segment]
        bz = stop_z_cm[segment]
        radius_cm = radii_cm[segment]
        upper_x = origin_x_cm + Float64(dim_x) * spacing_x_cm
        upper_y = origin_y_cm + Float64(dim_y) * spacing_y_cm
        upper_z = origin_z_cm + Float64(dim_z) * spacing_z_cm
        coordinate_scale_cm = max(
            max(abs(ax), abs(bx)), max(max(abs(ay), abs(by)),
            max(max(abs(az), abs(bz)), max(abs(upper_x),
            max(abs(upper_y), max(abs(upper_z), 1.0))))))
        coordinate_roundoff_cm =
            65_536eps(Float64) * coordinate_scale_cm
        if min(ax, bx) - radius_cm <
                origin_x_cm + coordinate_roundoff_cm ||
                min(ay, by) - radius_cm <
                    origin_y_cm + coordinate_roundoff_cm ||
                min(az, bz) - radius_cm <
                    origin_z_cm + coordinate_roundoff_cm ||
                max(ax, bx) + radius_cm >
                    upper_x - coordinate_roundoff_cm ||
                max(ay, by) + radius_cm >
                    upper_y - coordinate_roundoff_cm ||
                max(az, bz) + radius_cm >
                    upper_z - coordinate_roundoff_cm
            status[segment] = UInt8(2)
            return nothing
        end

        start_x = (ax - origin_x_cm) / spacing_x_cm
        start_y = (ay - origin_y_cm) / spacing_y_cm
        start_z = (az - origin_z_cm) / spacing_z_cm
        stop_x = (bx - origin_x_cm) / spacing_x_cm
        stop_y = (by - origin_y_cm) / spacing_y_cm
        stop_z = (bz - origin_z_cm) / spacing_z_cm
        if _gpu_voxel_endpoint_is_ambiguous(start_x) ||
                _gpu_voxel_endpoint_is_ambiguous(start_y) ||
                _gpu_voxel_endpoint_is_ambiguous(start_z) ||
                _gpu_voxel_endpoint_is_ambiguous(stop_x) ||
                _gpu_voxel_endpoint_is_ambiguous(stop_y) ||
                _gpu_voxel_endpoint_is_ambiguous(stop_z)
            status[segment] = UInt8(2)
            return nothing
        end
        delta_x = stop_x - start_x
        delta_y = stop_y - start_y
        delta_z = stop_z - start_z
        cell_x = Int32(floor(start_x)) + Int32(1)
        cell_y = Int32(floor(start_y)) + Int32(1)
        cell_z = Int32(floor(start_z)) + Int32(1)
        final_x = Int32(floor(stop_x)) + Int32(1)
        final_y = Int32(floor(stop_y)) + Int32(1)
        final_z = Int32(floor(stop_z)) + Int32(1)
        if cell_x < Int32(1) || cell_x > dim_x ||
                cell_y < Int32(1) || cell_y > dim_y ||
                cell_z < Int32(1) || cell_z > dim_z ||
                final_x < Int32(1) || final_x > dim_x ||
                final_y < Int32(1) || final_y > dim_y ||
                final_z < Int32(1) || final_z > dim_z
            status[segment] = UInt8(2)
            return nothing
        end
        padding_x = Int32(ceil(radius_cm / spacing_x_cm)) + Int32(1)
        padding_y = Int32(ceil(radius_cm / spacing_y_cm)) + Int32(1)
        padding_z = Int32(ceil(radius_cm / spacing_z_cm)) + Int32(1)
        segment_length2 = (bx - ax)^2 + (by - ay)^2 + (bz - az)^2
        spacing_scale2 = spacing_x_cm^2 + spacing_y_cm^2 + spacing_z_cm^2
        distance_roundoff2 = 65_536eps(Float64) * max(
            radius_cm^2, max(segment_length2,
            max(spacing_scale2, coordinate_scale_cm^2)))
        if !_gpu_capsule_voxel_neighborhood_clear(
                mask, ax, ay, az, bx, by, bz, radius_cm,
                cell_x, cell_y, cell_z,
                padding_x, padding_y, padding_z,
                origin_x_cm, origin_y_cm, origin_z_cm,
                spacing_x_cm, spacing_y_cm, spacing_z_cm,
                dim_x, dim_y, dim_z, distance_roundoff2)
            status[segment] = UInt8(2)
            return nothing
        end
        if cell_x == final_x && cell_y == final_y && cell_z == final_z
            status[segment] = UInt8(1)
            return nothing
        end

        step_x = delta_x > 0.0 ? Int32(1) :
            delta_x < 0.0 ? Int32(-1) : Int32(0)
        step_y = delta_y > 0.0 ? Int32(1) :
            delta_y < 0.0 ? Int32(-1) : Int32(0)
        step_z = delta_z > 0.0 ? Int32(1) :
            delta_z < 0.0 ? Int32(-1) : Int32(0)
        t_delta_x = step_x == Int32(0) ? Inf : 1.0 / abs(delta_x)
        t_delta_y = step_y == Int32(0) ? Inf : 1.0 / abs(delta_y)
        t_delta_z = step_z == Int32(0) ? Inf : 1.0 / abs(delta_z)
        t_max_x = step_x > Int32(0) ?
            (Float64(cell_x) - start_x) / delta_x :
            step_x < Int32(0) ?
            (Float64(cell_x - Int32(1)) - start_x) / delta_x : Inf
        t_max_y = step_y > Int32(0) ?
            (Float64(cell_y) - start_y) / delta_y :
            step_y < Int32(0) ?
            (Float64(cell_y - Int32(1)) - start_y) / delta_y : Inf
        t_max_z = step_z > Int32(0) ?
            (Float64(cell_z) - start_z) / delta_z :
            step_z < Int32(0) ?
            (Float64(cell_z - Int32(1)) - start_z) / delta_z : Inf
        t_max_x = max(t_max_x, 0.0)
        t_max_y = max(t_max_y, 0.0)
        t_max_z = max(t_max_z, 0.0)
        coordinate_scale_vox = max(
            max(abs(start_x), abs(stop_x)),
            max(max(abs(start_y), abs(stop_y)),
            max(max(abs(start_z), abs(stop_z)), 1.0)))
        spatial_tolerance_vox =
            65_536eps(Float64) * coordinate_scale_vox
        maximum_delta_vox = max(
            abs(delta_x), max(abs(delta_y), abs(delta_z)))
        parameter_tolerance = spatial_tolerance_vox /
            max(maximum_delta_vox, spatial_tolerance_vox)
        maximum_steps = abs(final_x - cell_x) + abs(final_y - cell_y) +
            abs(final_z - cell_z) + Int32(3)
        steps = Int32(0)
        while cell_x != final_x || cell_y != final_y || cell_z != final_z
            steps += Int32(1)
            if steps > maximum_steps
                status[segment] = UInt8(2)
                return nothing
            end
            crossing = min(t_max_x, min(t_max_y, t_max_z))
            if !isfinite(crossing) || crossing > 1.0 + parameter_tolerance
                status[segment] = UInt8(2)
                return nothing
            end
            if abs(t_max_x - crossing) <= parameter_tolerance
                cell_x += step_x
                t_max_x += t_delta_x
            end
            if abs(t_max_y - crossing) <= parameter_tolerance
                cell_y += step_y
                t_max_y += t_delta_y
            end
            if abs(t_max_z - crossing) <= parameter_tolerance
                cell_z += step_z
                t_max_z += t_delta_z
            end
            if !_gpu_capsule_voxel_neighborhood_clear(
                    mask, ax, ay, az, bx, by, bz, radius_cm,
                    cell_x, cell_y, cell_z,
                    padding_x, padding_y, padding_z,
                    origin_x_cm, origin_y_cm, origin_z_cm,
                    spacing_x_cm, spacing_y_cm, spacing_z_cm,
                    dim_x, dim_y, dim_z, distance_roundoff2)
                status[segment] = UInt8(2)
                return nothing
            end
        end
        status[segment] = UInt8(1)
    end
    return nothing
end

function _kernel_voxel_domain_supercover!(
        status, mask,
        start_x_cm, start_y_cm, start_z_cm,
        stop_x_cm, stop_y_cm, stop_z_cm,
        origin_x_cm::Float64, origin_y_cm::Float64,
        origin_z_cm::Float64,
        spacing_x_cm::Float64, spacing_y_cm::Float64,
        spacing_z_cm::Float64,
        dim_x::Int32, dim_y::Int32, dim_z::Int32)
    segment = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    segment > length(status) && return nothing
    @inbounds begin
        start_x = (start_x_cm[segment] - origin_x_cm) / spacing_x_cm
        start_y = (start_y_cm[segment] - origin_y_cm) / spacing_y_cm
        start_z = (start_z_cm[segment] - origin_z_cm) / spacing_z_cm
        stop_x = (stop_x_cm[segment] - origin_x_cm) / spacing_x_cm
        stop_y = (stop_y_cm[segment] - origin_y_cm) / spacing_y_cm
        stop_z = (stop_z_cm[segment] - origin_z_cm) / spacing_z_cm
        delta_x = stop_x - start_x
        delta_y = stop_y - start_y
        delta_z = stop_z - start_z

        coordinates_bounded =
            abs(start_x) < 1.0e9 && abs(start_y) < 1.0e9 &&
            abs(start_z) < 1.0e9 && abs(stop_x) < 1.0e9 &&
            abs(stop_y) < 1.0e9 && abs(stop_z) < 1.0e9
        endpoints_ambiguous =
            _gpu_voxel_endpoint_is_ambiguous(start_x) ||
            _gpu_voxel_endpoint_is_ambiguous(start_y) ||
            _gpu_voxel_endpoint_is_ambiguous(start_z) ||
            _gpu_voxel_endpoint_is_ambiguous(stop_x) ||
            _gpu_voxel_endpoint_is_ambiguous(stop_y) ||
            _gpu_voxel_endpoint_is_ambiguous(stop_z)
        if !coordinates_bounded || endpoints_ambiguous
            status[segment] = UInt8(2)
            return nothing
        end

        cell_x = Int32(floor(start_x)) + Int32(1)
        cell_y = Int32(floor(start_y)) + Int32(1)
        cell_z = Int32(floor(start_z)) + Int32(1)
        final_x = Int32(floor(stop_x)) + Int32(1)
        final_y = Int32(floor(stop_y)) + Int32(1)
        final_z = Int32(floor(stop_z)) + Int32(1)
        if !_gpu_voxel_supercover_cell_legal(
                mask, dim_x, dim_y, dim_z, cell_x, cell_y, cell_z)
            status[segment] = UInt8(2)
            return nothing
        end
        if cell_x == final_x && cell_y == final_y && cell_z == final_z
            status[segment] = UInt8(1)
            return nothing
        end

        step_x = delta_x > 0.0 ? Int32(1) :
            delta_x < 0.0 ? Int32(-1) : Int32(0)
        step_y = delta_y > 0.0 ? Int32(1) :
            delta_y < 0.0 ? Int32(-1) : Int32(0)
        step_z = delta_z > 0.0 ? Int32(1) :
            delta_z < 0.0 ? Int32(-1) : Int32(0)
        t_delta_x = step_x == Int32(0) ? Inf : 1.0 / abs(delta_x)
        t_delta_y = step_y == Int32(0) ? Inf : 1.0 / abs(delta_y)
        t_delta_z = step_z == Int32(0) ? Inf : 1.0 / abs(delta_z)
        t_max_x = step_x > Int32(0) ?
            (Float64(cell_x) - start_x) / delta_x :
            step_x < Int32(0) ?
            (Float64(cell_x - Int32(1)) - start_x) / delta_x : Inf
        t_max_y = step_y > Int32(0) ?
            (Float64(cell_y) - start_y) / delta_y :
            step_y < Int32(0) ?
            (Float64(cell_y - Int32(1)) - start_y) / delta_y : Inf
        t_max_z = step_z > Int32(0) ?
            (Float64(cell_z) - start_z) / delta_z :
            step_z < Int32(0) ?
            (Float64(cell_z - Int32(1)) - start_z) / delta_z : Inf
        t_max_x = max(t_max_x, 0.0)
        t_max_y = max(t_max_y, 0.0)
        t_max_z = max(t_max_z, 0.0)
        coordinate_scale = max(
            max(abs(start_x), abs(stop_x)),
            max(max(abs(start_y), abs(stop_y)),
                max(max(abs(start_z), abs(stop_z)), 1.0)))
        maximum_delta = max(
            abs(delta_x), max(abs(delta_y), abs(delta_z)))
        spatial_tolerance =
            65_536.0 * eps(Float64) * coordinate_scale
        parameter_tolerance = spatial_tolerance /
            max(maximum_delta, spatial_tolerance)
        maximum_steps = abs(final_x - cell_x) + abs(final_y - cell_y) +
            abs(final_z - cell_z) + Int32(3)
        steps = Int32(0)

        while cell_x != final_x || cell_y != final_y || cell_z != final_z
            steps += Int32(1)
            if steps > maximum_steps
                status[segment] = UInt8(2)
                return nothing
            end
            crossing = min(t_max_x, min(t_max_y, t_max_z))
            if !isfinite(crossing) || crossing > 1.0 + parameter_tolerance
                status[segment] = UInt8(2)
                return nothing
            end
            cross_x = abs(t_max_x - crossing) <= parameter_tolerance
            cross_y = abs(t_max_y - crossing) <= parameter_tolerance
            cross_z = abs(t_max_z - crossing) <= parameter_tolerance

            # Every nonempty subset of simultaneous axis steps is a voxel
            # touched at the face, edge, or corner event. Checking all seven
            # possibilities is a conservative closed-segment supercover.
            if cross_x && !_gpu_voxel_supercover_cell_legal(
                    mask, dim_x, dim_y, dim_z,
                    cell_x + step_x, cell_y, cell_z)
                status[segment] = UInt8(2)
                return nothing
            end
            if cross_y && !_gpu_voxel_supercover_cell_legal(
                    mask, dim_x, dim_y, dim_z,
                    cell_x, cell_y + step_y, cell_z)
                status[segment] = UInt8(2)
                return nothing
            end
            if cross_z && !_gpu_voxel_supercover_cell_legal(
                    mask, dim_x, dim_y, dim_z,
                    cell_x, cell_y, cell_z + step_z)
                status[segment] = UInt8(2)
                return nothing
            end
            if cross_x && cross_y && !_gpu_voxel_supercover_cell_legal(
                    mask, dim_x, dim_y, dim_z,
                    cell_x + step_x, cell_y + step_y, cell_z)
                status[segment] = UInt8(2)
                return nothing
            end
            if cross_x && cross_z && !_gpu_voxel_supercover_cell_legal(
                    mask, dim_x, dim_y, dim_z,
                    cell_x + step_x, cell_y, cell_z + step_z)
                status[segment] = UInt8(2)
                return nothing
            end
            if cross_y && cross_z && !_gpu_voxel_supercover_cell_legal(
                    mask, dim_x, dim_y, dim_z,
                    cell_x, cell_y + step_y, cell_z + step_z)
                status[segment] = UInt8(2)
                return nothing
            end
            if cross_x && cross_y && cross_z &&
                    !_gpu_voxel_supercover_cell_legal(
                        mask, dim_x, dim_y, dim_z,
                        cell_x + step_x, cell_y + step_y,
                        cell_z + step_z)
                status[segment] = UInt8(2)
                return nothing
            end

            if cross_x
                cell_x += step_x
                t_max_x += t_delta_x
            end
            if cross_y
                cell_y += step_y
                t_max_y += t_delta_y
            end
            if cross_z
                cell_z += step_z
                t_max_z += t_delta_z
            end
        end
        status[segment] = UInt8(1)
    end
    return nothing
end

function _kernel_init_perfusion_candidates!(
        active, requires_cpu_recheck, prefix_ambiguous,
        outer_ambiguous, cavity_ambiguous,
        outer_owner, cavity_owner, has_cavity::Bool)
    candidate = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    candidate > length(active) && return nothing
    @inbounds begin
        surface_ambiguous = outer_ambiguous[candidate] != UInt8(0) ||
            outer_owner[candidate] <= Int32(0) ||
            (has_cavity && (
                cavity_ambiguous[candidate] != UInt8(0) ||
                cavity_owner[candidate] <= Int32(0)))
        active[candidate] = surface_ambiguous ? UInt8(0) : UInt8(1)
        requires_cpu_recheck[candidate] =
            surface_ambiguous ? UInt8(1) : UInt8(0)
        prefix_ambiguous[candidate] = UInt8(0)
    end
    return nothing
end

"""Generate one angular wave of paired endpoints entirely on the device."""
function _kernel_generate_perfusion_orientation!(
        query_ax, query_ay, query_az,
        query_bx, query_by, query_bz, query_radius_cm,
        center_x, center_y, center_z,
        outer_x, outer_y, outer_z,
        outer_normal_x, outer_normal_y, outer_normal_z,
        cavity_x, cavity_y, cavity_z,
        outer_owner, cavity_owner, active,
        has_cavity::Bool, separation_cm::Float64,
        arterial_radius_cm::Float64, venous_radius_cm::Float64,
        cosine::Float64, sine::Float64,
        candidate_count::Int32)
    candidate = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    candidate > candidate_count && return nothing
    @inbounds begin
        active[candidate] == UInt8(0) && return nothing
        outer = outer_owner[candidate]
        nx = outer_normal_x[outer]
        ny = outer_normal_y[outer]
        nz = outer_normal_z[outer]
        if has_cavity
            cavity = cavity_owner[candidate]
            nx = outer_x[outer] - cavity_x[cavity]
            ny = outer_y[outer] - cavity_y[cavity]
            nz = outer_z[outer] - cavity_z[cavity]
        end
        normal_norm = sqrt(nx * nx + ny * ny + nz * nz)
        if !(isfinite(normal_norm) && normal_norm > 128eps(Float64))
            # Match `_perfusion_local_wall_normal`: a coincident outer/cavity
            # sample falls back to the sampled outer normal.
            nx = outer_normal_x[outer]
            ny = outer_normal_y[outer]
            nz = outer_normal_z[outer]
            normal_norm = sqrt(nx * nx + ny * ny + nz * nz)
        end
        nx /= normal_norm
        ny /= normal_norm
        nz /= normal_norm

        absolute_x = abs(nx)
        absolute_y = abs(ny)
        absolute_z = abs(nz)
        tangent_one_x = 0.0
        tangent_one_y = 0.0
        tangent_one_z = 0.0
        if absolute_x <= absolute_y && absolute_x <= absolute_z
            tangent_one_y = nz
            tangent_one_z = -ny
        elseif absolute_y <= absolute_z
            tangent_one_x = -nz
            tangent_one_z = nx
        else
            tangent_one_x = ny
            tangent_one_y = -nx
        end
        tangent_norm = sqrt(
            tangent_one_x * tangent_one_x +
            tangent_one_y * tangent_one_y +
            tangent_one_z * tangent_one_z)
        tangent_one_x /= tangent_norm
        tangent_one_y /= tangent_norm
        tangent_one_z /= tangent_norm
        tangent_two_x = ny * tangent_one_z - nz * tangent_one_y
        tangent_two_y = nz * tangent_one_x - nx * tangent_one_z
        tangent_two_z = nx * tangent_one_y - ny * tangent_one_x
        tangent_two_norm = sqrt(
            tangent_two_x * tangent_two_x +
            tangent_two_y * tangent_two_y +
            tangent_two_z * tangent_two_z)
        tangent_two_x /= tangent_two_norm
        tangent_two_y /= tangent_two_norm
        tangent_two_z /= tangent_two_norm

        direction_x = cosine * tangent_one_x + sine * tangent_two_x
        direction_y = cosine * tangent_one_y + sine * tangent_two_y
        direction_z = cosine * tangent_one_z + sine * tangent_two_z
        cx = center_x[candidate]
        cy = center_y[candidate]
        cz = center_z[candidate]
        coordinate_scale_cm = max(
            max(abs(cx), abs(cy)),
            max(abs(cz), max(separation_cm, 1.0)))
        half_separation_cm = 0.5 * (
            separation_cm + 128eps(coordinate_scale_cm))
        arterial = candidate
        venous = candidate + candidate_count
        arterial_x = cx - half_separation_cm * direction_x
        arterial_y = cy - half_separation_cm * direction_y
        arterial_z = cz - half_separation_cm * direction_z
        venous_x = cx + half_separation_cm * direction_x
        venous_y = cy + half_separation_cm * direction_y
        venous_z = cz + half_separation_cm * direction_z
        query_ax[arterial] = arterial_x
        query_ay[arterial] = arterial_y
        query_az[arterial] = arterial_z
        query_bx[arterial] = arterial_x
        query_by[arterial] = arterial_y
        query_bz[arterial] = arterial_z
        query_radius_cm[arterial] = arterial_radius_cm
        query_ax[venous] = venous_x
        query_ay[venous] = venous_y
        query_az[venous] = venous_z
        query_bx[venous] = venous_x
        query_by[venous] = venous_y
        query_bz[venous] = venous_z
        query_radius_cm[venous] = venous_radius_cm
    end
    return nothing
end

function _kernel_select_perfusion_orientation!(
        output_ax, output_ay, output_az,
        output_vx, output_vy, output_vz,
        feasible, orientation_indices,
        active, requires_cpu_recheck, prefix_ambiguous,
        domain_status, collision_status,
        query_x, query_y, query_z,
        orientation_index::Int32, candidate_count::Int32)
    candidate = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    candidate > candidate_count && return nothing
    @inbounds begin
        active[candidate] == UInt8(0) && return nothing
        venous = candidate + candidate_count
        certified = domain_status[candidate] == UInt8(1) &&
            collision_status[candidate] == UInt8(0) &&
            collision_status[venous] == UInt8(0)
        if certified
            if prefix_ambiguous[candidate] != UInt8(0)
                requires_cpu_recheck[candidate] = UInt8(1)
            else
                output_ax[candidate] = query_x[candidate]
                output_ay[candidate] = query_y[candidate]
                output_az[candidate] = query_z[candidate]
                output_vx[candidate] = query_x[venous]
                output_vy[candidate] = query_y[venous]
                output_vz[candidate] = query_z[venous]
                feasible[candidate] = UInt8(1)
                orientation_indices[candidate] = orientation_index
            end
            active[candidate] = UInt8(0)
        else
            # A voxel-supercover failure may still pass the exact one-sided
            # CPU DDA, and an inflated capsule positive may be a false
            # positive. Preserve the serial earliest-orientation rule by
            # remembering that this prefix needs exact adjudication.
            prefix_ambiguous[candidate] = UInt8(1)
            requires_cpu_recheck[candidate] = UInt8(1)
            active[candidate] = UInt8(0)
        end
    end
    return nothing
end

function _kernel_finalize_perfusion_candidates!(
        active, requires_cpu_recheck, prefix_ambiguous)
    candidate = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    candidate > length(active) && return nothing
    @inbounds if active[candidate] != UInt8(0)
        requires_cpu_recheck[candidate] =
            prefix_ambiguous[candidate] != UInt8(0) ? UInt8(1) : UInt8(0)
        active[candidate] = UInt8(0)
    end
    return nothing
end

function _kernel_capsule_grid_ranges_counts!(
        ix0, iy0, iz0, ix1, iy1, iz1, entry_counts,
        start_x, start_y, start_z, stop_x, stop_y, stop_z, radii_cm,
        origin_x::Float64, origin_y::Float64, origin_z::Float64,
        cell_size_cm::Float64,
        dim_x::Int32, dim_y::Int32, dim_z::Int32,
        absolute_inflation_cm::Float64)
    segment = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    segment > length(entry_counts) && return nothing
    @inbounds begin
        padding = radii_cm[segment] + absolute_inflation_cm
        local_ix0 = clamp(Int32(floor((min(
            start_x[segment], stop_x[segment]) - padding - origin_x) /
            cell_size_cm)) + Int32(1), Int32(1), dim_x)
        local_iy0 = clamp(Int32(floor((min(
            start_y[segment], stop_y[segment]) - padding - origin_y) /
            cell_size_cm)) + Int32(1), Int32(1), dim_y)
        local_iz0 = clamp(Int32(floor((min(
            start_z[segment], stop_z[segment]) - padding - origin_z) /
            cell_size_cm)) + Int32(1), Int32(1), dim_z)
        local_ix1 = clamp(Int32(floor((max(
            start_x[segment], stop_x[segment]) + padding - origin_x) /
            cell_size_cm)) + Int32(1), Int32(1), dim_x)
        local_iy1 = clamp(Int32(floor((max(
            start_y[segment], stop_y[segment]) + padding - origin_y) /
            cell_size_cm)) + Int32(1), Int32(1), dim_y)
        local_iz1 = clamp(Int32(floor((max(
            start_z[segment], stop_z[segment]) + padding - origin_z) /
            cell_size_cm)) + Int32(1), Int32(1), dim_z)
        ix0[segment] = local_ix0
        iy0[segment] = local_iy0
        iz0[segment] = local_iz0
        ix1[segment] = local_ix1
        iy1[segment] = local_iy1
        iz1[segment] = local_iz1
        entry_counts[segment] =
            Int64(local_ix1 - local_ix0 + Int32(1)) *
            Int64(local_iy1 - local_iy0 + Int32(1)) *
            Int64(local_iz1 - local_iz0 + Int32(1))
    end
    return nothing
end

function _kernel_scatter_capsule_grid_keys!(
        keys, entry_prefix,
        ix0, iy0, iz0, ix1, iy1, iz1,
        dim_x::Int32, dim_y::Int32)
    segment = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    segment > length(entry_prefix) && return nothing
    @inbounds begin
        output = segment == Int32(1) ? Int64(1) :
            entry_prefix[segment - Int32(1)] + Int64(1)
        for iz in iz0[segment]:iz1[segment]
            for iy in iy0[segment]:iy1[segment]
                for ix in ix0[segment]:ix1[segment]
                    cell = ix + (iy - Int32(1)) * dim_x +
                        (iz - Int32(1)) * dim_x * dim_y
                    keys[output] = (UInt64(cell) << 32) | UInt64(segment)
                    output += Int64(1)
                end
            end
        end
    end
    return nothing
end

function _kernel_capsule_cell_spans!(cell_start, cell_stop, keys)
    position = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    position > length(keys) && return nothing
    @inbounds begin
        cell = Base.unsafe_trunc(Int32, keys[position] >> 32)
        if position == Int32(1) ||
                Base.unsafe_trunc(
                    Int32, keys[position - Int32(1)] >> 32) != cell
            cell_start[cell] = Int64(position)
        end
        if position == length(keys) ||
                Base.unsafe_trunc(
                    Int32, keys[position + Int32(1)] >> 32) != cell
            cell_stop[cell] = Int64(position)
        end
    end
    return nothing
end

function _kernel_capsule_bipartite_cell_spans!(
        candidate_start, candidate_stop, obstacle_start, obstacle_stop,
        keys, candidate_count::Int32)
    position = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    position > length(keys) && return nothing
    @inbounds begin
        key = keys[position]
        cell = Base.unsafe_trunc(Int32, key >> 32)
        segment = Base.unsafe_trunc(Int32, key & UInt64(0xffffffff))
        candidate = segment <= candidate_count
        previous_same = position != Int32(1) && begin
            previous = keys[position - Int32(1)]
            Base.unsafe_trunc(Int32, previous >> 32) == cell &&
                (Base.unsafe_trunc(
                    Int32, previous & UInt64(0xffffffff)) <=
                    candidate_count) == candidate
        end
        next_same = position != length(keys) && begin
            following = keys[position + Int32(1)]
            Base.unsafe_trunc(Int32, following >> 32) == cell &&
                (Base.unsafe_trunc(
                    Int32, following & UInt64(0xffffffff)) <=
                    candidate_count) == candidate
        end
        if candidate
            !previous_same && (candidate_start[cell] = Int64(position))
            !next_same && (candidate_stop[cell] = Int64(position))
        else
            !previous_same && (obstacle_start[cell] = Int64(position))
            !next_same && (obstacle_stop[cell] = Int64(position))
        end
    end
    return nothing
end

@inline function _gpu_capsule_segments_share_vertex(
        first::Int32, second::Int32, start_vertices, end_vertices)
    first_start = @inbounds start_vertices[first]
    first_end = @inbounds end_vertices[first]
    second_start = @inbounds start_vertices[second]
    second_end = @inbounds end_vertices[second]
    return first_start == second_start || first_start == second_end ||
        first_end == second_start || first_end == second_end
end

@inline function _gpu_capsule_pair_conflicts(
        first::Int32, second::Int32,
        start_x, start_y, start_z, stop_x, stop_y, stop_z, radii_cm,
        threshold_scale::Float64, absolute_inflation_cm::Float64)
    clearance = (@inbounds radii_cm[first] + radii_cm[second]) *
        threshold_scale + absolute_inflation_cm
    @inbounds begin
        if max(start_x[first], stop_x[first]) + clearance <
                min(start_x[second], stop_x[second]) ||
                max(start_x[second], stop_x[second]) + clearance <
                min(start_x[first], stop_x[first]) ||
                max(start_y[first], stop_y[first]) + clearance <
                min(start_y[second], stop_y[second]) ||
                max(start_y[second], stop_y[second]) + clearance <
                min(start_y[first], stop_y[first]) ||
                max(start_z[first], stop_z[first]) + clearance <
                min(start_z[second], stop_z[second]) ||
                max(start_z[second], stop_z[second]) + clearance <
                min(start_z[first], stop_z[first])
            return false
        end
        distance2 = _device_segment_distance2(
            start_x[first], start_y[first], start_z[first],
            stop_x[first], stop_y[first], stop_z[first],
            start_x[second], start_y[second], start_z[second],
            stop_x[second], stop_y[second], stop_z[second])
        return distance2 < clearance * clearance
    end
end

function _kernel_capsule_conflict_counts!(
        conflict_counts, cell_start, cell_stop, keys,
        ix0, iy0, iz0,
        start_x, start_y, start_z, stop_x, stop_y, stop_z, radii_cm,
        start_vertices, end_vertices,
        dim_x::Int32, dim_y::Int32,
        threshold_scale::Float64, absolute_inflation_cm::Float64)
    cell = blockIdx().x
    thread = threadIdx().x
    first_position = @inbounds cell_start[cell]
    last_position = @inbounds cell_stop[cell]
    local_count = Int64(0)
    if first_position != Int64(0)
        left_position = first_position + Int64(thread - Int32(1))
        while left_position < last_position
            first = Base.unsafe_trunc(
                Int32, @inbounds keys[left_position] & UInt64(0xffffffff))
            right_position = left_position + Int64(1)
            while right_position <= last_position
                second = Base.unsafe_trunc(
                    Int32, @inbounds keys[right_position] &
                        UInt64(0xffffffff))
                if !_gpu_capsule_segments_share_vertex(
                        first, second, start_vertices, end_vertices)
                    canonical_x = max(
                        @inbounds(ix0[first]), @inbounds(ix0[second]))
                    canonical_y = max(
                        @inbounds(iy0[first]), @inbounds(iy0[second]))
                    canonical_z = max(
                        @inbounds(iz0[first]), @inbounds(iz0[second]))
                    canonical_cell = canonical_x +
                        (canonical_y - Int32(1)) * dim_x +
                        (canonical_z - Int32(1)) * dim_x * dim_y
                    if canonical_cell == cell &&
                            _gpu_capsule_pair_conflicts(
                                first, second,
                                start_x, start_y, start_z,
                                stop_x, stop_y, stop_z, radii_cm,
                                threshold_scale, absolute_inflation_cm)
                        local_count += Int64(1)
                    end
                end
                right_position += Int64(1)
            end
            left_position += Int64(blockDim().x)
        end
    end
    shared_counts = CuStaticSharedArray(Int64, CUDA_BLOCK_SIZE)
    shared_counts[thread] = local_count
    sync_threads()
    stride = blockDim().x >>> 1
    while stride >= 1
        if thread <= stride
            shared_counts[thread] += shared_counts[thread + stride]
        end
        sync_threads()
        stride >>>= 1
    end
    thread == Int32(1) &&
        (@inbounds conflict_counts[cell] = shared_counts[Int32(1)])
    return nothing
end

function _kernel_capsule_conflict_pairs!(
        pair_first, pair_second, cell_write_counts,
        conflict_prefix, cell_start, cell_stop, keys,
        ix0, iy0, iz0,
        start_x, start_y, start_z, stop_x, stop_y, stop_z, radii_cm,
        start_vertices, end_vertices,
        dim_x::Int32, dim_y::Int32,
        threshold_scale::Float64, absolute_inflation_cm::Float64)
    cell = blockIdx().x
    thread = threadIdx().x
    first_position = @inbounds cell_start[cell]
    last_position = @inbounds cell_stop[cell]
    first_position == Int64(0) && return nothing
    base = cell == Int32(1) ? Int64(0) :
        @inbounds conflict_prefix[cell - Int32(1)]
    left_position = first_position + Int64(thread - Int32(1))
    while left_position < last_position
        first = Base.unsafe_trunc(
            Int32, @inbounds keys[left_position] & UInt64(0xffffffff))
        right_position = left_position + Int64(1)
        while right_position <= last_position
            second = Base.unsafe_trunc(
                Int32, @inbounds keys[right_position] &
                    UInt64(0xffffffff))
            if !_gpu_capsule_segments_share_vertex(
                    first, second, start_vertices, end_vertices)
                canonical_x = max(
                    @inbounds(ix0[first]), @inbounds(ix0[second]))
                canonical_y = max(
                    @inbounds(iy0[first]), @inbounds(iy0[second]))
                canonical_z = max(
                    @inbounds(iz0[first]), @inbounds(iz0[second]))
                canonical_cell = canonical_x +
                    (canonical_y - Int32(1)) * dim_x +
                    (canonical_z - Int32(1)) * dim_x * dim_y
                if canonical_cell == cell &&
                        _gpu_capsule_pair_conflicts(
                            first, second,
                            start_x, start_y, start_z,
                            stop_x, stop_y, stop_z, radii_cm,
                            threshold_scale, absolute_inflation_cm)
                    local_position = CUDA.atomic_add!(
                        pointer(cell_write_counts, cell), Int64(1))
                    output = base + local_position + Int64(1)
                    @inbounds begin
                        pair_first[output] = min(first, second)
                        pair_second[output] = max(first, second)
                    end
                end
            end
            right_position += Int64(1)
        end
        left_position += Int64(blockDim().x)
    end
    return nothing
end

function _kernel_capsule_bipartite_conflict_counts!(
        conflict_counts,
        candidate_start, candidate_stop, obstacle_start, obstacle_stop,
        keys, ix0, iy0, iz0,
        start_x, start_y, start_z, stop_x, stop_y, stop_z, radii_cm,
        start_vertices, end_vertices,
        dim_x::Int32, dim_y::Int32,
        threshold_scale::Float64, absolute_inflation_cm::Float64)
    cell = blockIdx().x
    thread = threadIdx().x
    first_candidate = @inbounds candidate_start[cell]
    last_candidate = @inbounds candidate_stop[cell]
    first_obstacle = @inbounds obstacle_start[cell]
    last_obstacle = @inbounds obstacle_stop[cell]
    local_count = Int64(0)
    if first_candidate != Int64(0) && first_obstacle != Int64(0)
        candidate_position =
            first_candidate + Int64(thread - Int32(1))
        while candidate_position <= last_candidate
            candidate = Base.unsafe_trunc(Int32,
                @inbounds keys[candidate_position] & UInt64(0xffffffff))
            obstacle_position = first_obstacle
            while obstacle_position <= last_obstacle
                obstacle = Base.unsafe_trunc(Int32,
                    @inbounds keys[obstacle_position] & UInt64(0xffffffff))
                if !_gpu_capsule_segments_share_vertex(
                        candidate, obstacle, start_vertices, end_vertices)
                    canonical_x = max(
                        @inbounds(ix0[candidate]), @inbounds(ix0[obstacle]))
                    canonical_y = max(
                        @inbounds(iy0[candidate]), @inbounds(iy0[obstacle]))
                    canonical_z = max(
                        @inbounds(iz0[candidate]), @inbounds(iz0[obstacle]))
                    canonical_cell = canonical_x +
                        (canonical_y - Int32(1)) * dim_x +
                        (canonical_z - Int32(1)) * dim_x * dim_y
                    if canonical_cell == cell &&
                            _gpu_capsule_pair_conflicts(
                                candidate, obstacle,
                                start_x, start_y, start_z,
                                stop_x, stop_y, stop_z, radii_cm,
                                threshold_scale, absolute_inflation_cm)
                        local_count += Int64(1)
                    end
                end
                obstacle_position += Int64(1)
            end
            candidate_position += Int64(blockDim().x)
        end
    end
    shared_counts = CuStaticSharedArray(Int64, CUDA_BLOCK_SIZE)
    shared_counts[thread] = local_count
    sync_threads()
    stride = blockDim().x >>> 1
    while stride >= 1
        if thread <= stride
            shared_counts[thread] += shared_counts[thread + stride]
        end
        sync_threads()
        stride >>>= 1
    end
    thread == Int32(1) &&
        (@inbounds conflict_counts[cell] = shared_counts[Int32(1)])
    return nothing
end

function _kernel_capsule_bipartite_conflict_pairs!(
        pair_candidate, pair_obstacle, cell_write_counts,
        conflict_prefix,
        candidate_start, candidate_stop, obstacle_start, obstacle_stop,
        keys, ix0, iy0, iz0,
        start_x, start_y, start_z, stop_x, stop_y, stop_z, radii_cm,
        start_vertices, end_vertices,
        candidate_count::Int32, dim_x::Int32, dim_y::Int32,
        threshold_scale::Float64, absolute_inflation_cm::Float64)
    cell = blockIdx().x
    thread = threadIdx().x
    first_candidate = @inbounds candidate_start[cell]
    last_candidate = @inbounds candidate_stop[cell]
    first_obstacle = @inbounds obstacle_start[cell]
    last_obstacle = @inbounds obstacle_stop[cell]
    (first_candidate == Int64(0) || first_obstacle == Int64(0)) &&
        return nothing
    base = cell == Int32(1) ? Int64(0) :
        @inbounds conflict_prefix[cell - Int32(1)]
    candidate_position = first_candidate + Int64(thread - Int32(1))
    while candidate_position <= last_candidate
        candidate = Base.unsafe_trunc(Int32,
            @inbounds keys[candidate_position] & UInt64(0xffffffff))
        obstacle_position = first_obstacle
        while obstacle_position <= last_obstacle
            obstacle = Base.unsafe_trunc(Int32,
                @inbounds keys[obstacle_position] & UInt64(0xffffffff))
            if !_gpu_capsule_segments_share_vertex(
                    candidate, obstacle, start_vertices, end_vertices)
                canonical_x = max(
                    @inbounds(ix0[candidate]), @inbounds(ix0[obstacle]))
                canonical_y = max(
                    @inbounds(iy0[candidate]), @inbounds(iy0[obstacle]))
                canonical_z = max(
                    @inbounds(iz0[candidate]), @inbounds(iz0[obstacle]))
                canonical_cell = canonical_x +
                    (canonical_y - Int32(1)) * dim_x +
                    (canonical_z - Int32(1)) * dim_x * dim_y
                if canonical_cell == cell &&
                        _gpu_capsule_pair_conflicts(
                            candidate, obstacle,
                            start_x, start_y, start_z,
                            stop_x, stop_y, stop_z, radii_cm,
                            threshold_scale, absolute_inflation_cm)
                    local_position = CUDA.atomic_add!(
                        pointer(cell_write_counts, cell), Int64(1))
                    output = base + local_position + Int64(1)
                    @inbounds begin
                        pair_candidate[output] = candidate
                        pair_obstacle[output] = obstacle - candidate_count
                    end
                end
            end
            obstacle_position += Int64(1)
        end
        candidate_position += Int64(blockDim().x)
    end
    return nothing
end

function _kernel_update_bcc_farthest_scores!(
        scores, candidate_x, candidate_y, candidate_z,
        selected_x::Float64, selected_y::Float64, selected_z::Float64)
    candidate = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    candidate > length(scores) && return nothing
    @inbounds begin
        dx = candidate_x[candidate] - selected_x
        dy = candidate_y[candidate] - selected_y
        dz = candidate_z[candidate] - selected_z
        distance2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
        distance2 < scores[candidate] &&
            (scores[candidate] = distance2)
    end
    return nothing
end

function _kernel_update_nearest_point_distance2!(
        scores, query_x, query_y, query_z,
        site_x, site_y, site_z)
    query = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    query > length(scores) && return nothing
    @inbounds begin
        x = query_x[query]
        y = query_y[query]
        z = query_z[query]
        best_distance2 = scores[query]
        for site in Int32(1):Int32(length(site_x))
            dx = x - site_x[site]
            dy = y - site_y[site]
            dz = z - site_z[site]
            distance2 = dx^2 + dy^2 + dz^2
            best_distance2 = min(best_distance2, distance2)
        end
        scores[query] = best_distance2
    end
    return nothing
end

@inline function _gpu_bcc_point_is_retained(
        mask, x::Float64, y::Float64, z::Float64,
        origin_x::Float64, origin_y::Float64, origin_z::Float64,
        spacing_x::Float64, spacing_y::Float64, spacing_z::Float64,
        dim_x::Int32, dim_y::Int32, dim_z::Int32)
    i = floor(Int32, (x - origin_x) / spacing_x) + Int32(1)
    j = floor(Int32, (y - origin_y) / spacing_y) + Int32(1)
    k = floor(Int32, (z - origin_z) / spacing_z) + Int32(1)
    if Int32(1) <= i <= dim_x && Int32(1) <= j <= dim_y &&
            Int32(1) <= k <= dim_z
        linear = i + (j - Int32(1)) * dim_x +
            (k - Int32(1)) * dim_x * dim_y
        return @inbounds mask[linear] != UInt8(0)
    end
    return false
end

@inline function _gpu_bcc_nearest_retained_distance2(
        mask, point_x::Float64, point_y::Float64, point_z::Float64,
        origin_x::Float64, origin_y::Float64, origin_z::Float64,
        spacing_x::Float64, spacing_y::Float64, spacing_z::Float64,
        anchor_x::Float64, anchor_y::Float64, anchor_z::Float64,
        lattice_spacing_cm::Float64, max_ring::Int32,
        dim_x::Int32, dim_y::Int32, dim_z::Int32)
    center_0_x = round(Int32,
        (point_x - anchor_x) / lattice_spacing_cm)
    center_0_y = round(Int32,
        (point_y - anchor_y) / lattice_spacing_cm)
    center_0_z = round(Int32,
        (point_z - anchor_z) / lattice_spacing_cm)
    center_1_x = round(Int32,
        (point_x - anchor_x) / lattice_spacing_cm - 0.5)
    center_1_y = round(Int32,
        (point_y - anchor_y) / lattice_spacing_cm - 0.5)
    center_1_z = round(Int32,
        (point_z - anchor_z) / lattice_spacing_cm - 0.5)
    nearest_0_x = anchor_x + Float64(center_0_x) * lattice_spacing_cm
    nearest_0_y = anchor_y + Float64(center_0_y) * lattice_spacing_cm
    nearest_0_z = anchor_z + Float64(center_0_z) * lattice_spacing_cm
    nearest_1_x = anchor_x +
        (Float64(center_1_x) + 0.5) * lattice_spacing_cm
    nearest_1_y = anchor_y +
        (Float64(center_1_y) + 0.5) * lattice_spacing_cm
    nearest_1_z = anchor_z +
        (Float64(center_1_z) + 0.5) * lattice_spacing_cm
    retained_0 = _gpu_bcc_point_is_retained(
        mask, nearest_0_x, nearest_0_y, nearest_0_z,
        origin_x, origin_y, origin_z,
        spacing_x, spacing_y, spacing_z, dim_x, dim_y, dim_z)
    retained_1 = _gpu_bcc_point_is_retained(
        mask, nearest_1_x, nearest_1_y, nearest_1_z,
        origin_x, origin_y, origin_z,
        spacing_x, spacing_y, spacing_z, dim_x, dim_y, dim_z)
    if retained_0 && retained_1
        d0x = point_x - nearest_0_x
        d0y = point_y - nearest_0_y
        d0z = point_z - nearest_0_z
        d1x = point_x - nearest_1_x
        d1y = point_y - nearest_1_y
        d1z = point_z - nearest_1_z
        return min(
            d0x^2 + d0y^2 + d0z^2,
            d1x^2 + d1y^2 + d1z^2)
    end
    best_distance2 = Inf
    ring = Int32(0)
    while ring <= max_ring
        sublattice = Int32(0)
        while sublattice <= Int32(1)
            offset = 0.5 * Float64(sublattice)
            center_x = sublattice == Int32(0) ? center_0_x : center_1_x
            center_y = sublattice == Int32(0) ? center_0_y : center_1_y
            center_z = sublattice == Int32(0) ? center_0_z : center_1_z
            dz = -ring
            while dz <= ring
                dy = -ring
                while dy <= ring
                    dx = -ring
                    while dx <= ring
                        if max(abs(dx), abs(dy), abs(dz)) == ring
                            lattice_x = anchor_x +
                                (Float64(center_x + dx) + offset) *
                                lattice_spacing_cm
                            lattice_y = anchor_y +
                                (Float64(center_y + dy) + offset) *
                                lattice_spacing_cm
                            lattice_z = anchor_z +
                                (Float64(center_z + dz) + offset) *
                                lattice_spacing_cm
                            if _gpu_bcc_point_is_retained(
                                    mask, lattice_x, lattice_y, lattice_z,
                                    origin_x, origin_y, origin_z,
                                    spacing_x, spacing_y, spacing_z,
                                    dim_x, dim_y, dim_z)
                                ddx = point_x - lattice_x
                                ddy = point_y - lattice_y
                                ddz = point_z - lattice_z
                                distance2 = ddx^2 + ddy^2 + ddz^2
                                best_distance2 = min(
                                    best_distance2, distance2)
                            end
                        end
                        dx += Int32(1)
                    end
                    dy += Int32(1)
                end
                dz += Int32(1)
            end
            sublattice += Int32(1)
        end
        unseen_lower2 =
            (lattice_spacing_cm * (Float64(ring) + 0.5))^2
        if best_distance2 < unseen_lower2
            return best_distance2
        end
        ring += Int32(1)
    end
    return best_distance2
end

function _kernel_score_bcc_completion_candidates!(
        scores, mask, candidate_x, candidate_y, candidate_z,
        origin_x::Float64, origin_y::Float64, origin_z::Float64,
        spacing_x::Float64, spacing_y::Float64, spacing_z::Float64,
        anchor_x::Float64, anchor_y::Float64, anchor_z::Float64,
        lattice_spacing_cm::Float64, max_ring::Int32,
        dim_x::Int32, dim_y::Int32, dim_z::Int32)
    candidate = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    candidate > length(scores) && return nothing
    @inbounds scores[candidate] = _gpu_bcc_nearest_retained_distance2(
        mask, candidate_x[candidate], candidate_y[candidate],
        candidate_z[candidate], origin_x, origin_y, origin_z,
        spacing_x, spacing_y, spacing_z,
        anchor_x, anchor_y, anchor_z, lattice_spacing_cm, max_ring,
        dim_x, dim_y, dim_z)
    return nothing
end

function _kernel_score_bcc_completion_foreground!(
        scores, mask, foreground_linear, center_x, center_y, center_z,
        origin_x::Float64, origin_y::Float64, origin_z::Float64,
        spacing_x::Float64, spacing_y::Float64, spacing_z::Float64,
        anchor_x::Float64, anchor_y::Float64, anchor_z::Float64,
        lattice_spacing_cm::Float64, max_ring::Int32,
        dim_x::Int32, dim_y::Int32, dim_z::Int32)
    candidate = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    candidate > length(scores) && return nothing
    linear0 = Int32(@inbounds foreground_linear[candidate]) - Int32(1)
    i = rem(linear0, dim_x) + Int32(1)
    j = rem(div(linear0, dim_x), dim_y) + Int32(1)
    k = div(linear0, dim_x * dim_y) + Int32(1)
    point_x = @inbounds center_x[i]
    point_y = @inbounds center_y[j]
    point_z = @inbounds center_z[k]
    @inbounds scores[candidate] = _gpu_bcc_nearest_retained_distance2(
        mask, point_x, point_y, point_z,
        origin_x, origin_y, origin_z,
        spacing_x, spacing_y, spacing_z,
        anchor_x, anchor_y, anchor_z, lattice_spacing_cm, max_ring,
        dim_x, dim_y, dim_z)
    return nothing
end

function _kernel_update_bcc_farthest_foreground!(
        scores, foreground_linear, center_x, center_y, center_z,
        dim_x::Int32, dim_y::Int32,
        selected_i::Int32, selected_j::Int32, selected_k::Int32)
    candidate = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    candidate > length(scores) && return nothing
    linear0 = Int32(@inbounds foreground_linear[candidate]) - Int32(1)
    i = rem(linear0, dim_x) + Int32(1)
    j = rem(div(linear0, dim_x), dim_y) + Int32(1)
    k = div(linear0, dim_x * dim_y) + Int32(1)
    dx = @inbounds center_x[i] - center_x[selected_i]
    dy = @inbounds center_y[j] - center_y[selected_j]
    dz = @inbounds center_z[k] - center_z[selected_k]
    distance2 = muladd(dx, dx, muladd(dy, dy, dz * dz))
    @inbounds distance2 < scores[candidate] &&
        (scores[candidate] = distance2)
    return nothing
end

# ── Launch helpers ──

const CUDA_BLOCK_SIZE = 256

function _launch_config(n::Int)
    threads = min(CUDA_BLOCK_SIZE, n)
    blocks = cld(n, threads)
    return threads, blocks
end

# ── Interface implementations ──

function VascularTreeSim._gpu_init_distance_state(points_cm::Matrix{Float64})
    n = size(points_cm, 1)
    d_px = CuArray(points_cm[:, 1])
    d_py = CuArray(points_cm[:, 2])
    d_pz = CuArray(points_cm[:, 3])
    d_min_dist = CUDA.fill(Inf, n)
    d_owner = CUDA.zeros(Int32, n)
    d_point_component = CuArray(Int32[0])
    d_tree_component_allowed = CuArray(UInt8[0])
    println("[GPU] initialized: $(n) points on $(CUDA.name(CUDA.device()))")
    flush(stdout)
    return GPUDistanceState(d_px, d_py, d_pz, d_min_dist, d_owner,
        d_point_component, d_tree_component_allowed, Int32(0), false, n)
end

function VascularTreeSim._gpu_set_component_reachability!(state::GPUDistanceState,
                                                          point_components::Vector{Int},
                                                          tree_components::Vector{Set{Int}},
                                                          n_components::Int)
    n_components <= 0 && return nothing
    n_trees = length(tree_components)
    allowed = zeros(UInt8, n_components * n_trees)
    for ti in 1:n_trees
        offset = (ti - 1) * n_components
        for comp in tree_components[ti]
            1 <= comp <= n_components || continue
            allowed[offset + comp] = UInt8(1)
        end
    end
    CUDA.unsafe_free!(state.d_point_component)
    CUDA.unsafe_free!(state.d_tree_component_allowed)
    state.d_point_component = CuArray(Int32.(point_components))
    state.d_tree_component_allowed = CuArray(allowed)
    state.n_components = Int32(n_components)
    state.reachability_enabled = true
    println("[GPU] component reachability uploaded: $(n_components) components, $(n_trees) trees")
    flush(stdout)
    return nothing
end

@inline function _device_segment_distance2(
        a0x, a0y, a0z, a1x, a1y, a1z,
        b0x, b0y, b0z, b1x, b1y, b1z)
    ux = a1x - a0x
    uy = a1y - a0y
    uz = a1z - a0z
    vx = b1x - b0x
    vy = b1y - b0y
    vz = b1z - b0z
    wx = a0x - b0x
    wy = a0y - b0y
    wz = a0z - b0z
    aa = ux * ux + uy * uy + uz * uz
    bb = ux * vx + uy * vy + uz * vz
    cc = vx * vx + vy * vy + vz * vz
    dd = ux * wx + uy * wy + uz * wz
    ee = vx * wx + vy * wy + vz * wz
    tol = 64.0 * eps(Float64) * max(aa, cc, 1.0)

    if aa <= tol && cc <= tol
        return wx * wx + wy * wy + wz * wz
    elseif aa <= tol
        t = clamp(ee / cc, 0.0, 1.0)
        dx = wx - t * vx
        dy = wy - t * vy
        dz = wz - t * vz
        return dx * dx + dy * dy + dz * dz
    elseif cc <= tol
        s = clamp(-dd / aa, 0.0, 1.0)
        dx = wx + s * ux
        dy = wy + s * uy
        dz = wz + s * uz
        return dx * dx + dy * dy + dz * dz
    end

    denominator = aa * cc - bb * bb
    s_numerator = 0.0
    s_denominator = denominator
    t_numerator = 0.0
    t_denominator = denominator
    if denominator <= tol
        s_numerator = 0.0
        s_denominator = 1.0
        t_numerator = ee
        t_denominator = cc
    else
        s_numerator = bb * ee - cc * dd
        t_numerator = aa * ee - bb * dd
        if s_numerator < 0.0
            s_numerator = 0.0
            t_numerator = ee
            t_denominator = cc
        elseif s_numerator > s_denominator
            s_numerator = s_denominator
            t_numerator = ee + bb
            t_denominator = cc
        end
    end
    if t_numerator < 0.0
        t_numerator = 0.0
        if -dd < 0.0
            s_numerator = 0.0
        elseif -dd > aa
            s_numerator = s_denominator
        else
            s_numerator = -dd
            s_denominator = aa
        end
    elseif t_numerator > t_denominator
        t_numerator = t_denominator
        if -dd + bb < 0.0
            s_numerator = 0.0
        elseif -dd + bb > aa
            s_numerator = s_denominator
        else
            s_numerator = -dd + bb
            s_denominator = aa
        end
    end
    s = abs(s_numerator) <= tol ? 0.0 : s_numerator / s_denominator
    t = abs(t_numerator) <= tol ? 0.0 : t_numerator / t_denominator
    dx = wx + s * ux - t * vx
    dy = wy + s * uy - t * vy
    dz = wz + s * uz - t * vz
    return dx * dx + dy * dy + dz * dz
end

function _kernel_growth_proposal_conflicts!(
        conflicts, edge_offsets,
        ax, ay, az, bx, by, bz,
        lo_x, lo_y, lo_z, hi_x, hi_y, hi_z,
        clearance2::Float64, proposal_count::Int32)
    first = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    second = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    (first > proposal_count || second > proposal_count || first >= second) &&
        return nothing
    @inbounds if hi_x[first] < lo_x[second] || hi_x[second] < lo_x[first] ||
            hi_y[first] < lo_y[second] || hi_y[second] < lo_y[first] ||
            hi_z[first] < lo_z[second] || hi_z[second] < lo_z[first]
        return nothing
    end

    first_start = @inbounds edge_offsets[first]
    first_stop = @inbounds edge_offsets[first + Int32(1)] - Int32(1)
    second_start = @inbounds edge_offsets[second]
    second_stop = @inbounds edge_offsets[second + Int32(1)] - Int32(1)
    @inbounds for first_edge in first_start:first_stop
        for second_edge in second_start:second_stop
            distance2 = _device_segment_distance2(
                ax[first_edge], ay[first_edge], az[first_edge],
                bx[first_edge], by[first_edge], bz[first_edge],
                ax[second_edge], ay[second_edge], az[second_edge],
                bx[second_edge], by[second_edge], bz[second_edge])
            if distance2 < clearance2
                conflicts[first, second] = UInt8(1)
                conflicts[second, first] = UInt8(1)
                return nothing
            end
        end
    end
    return nothing
end

function _kernel_variable_radius_proposal_conflicts!(
        conflicts, edge_offsets,
        ax, ay, az, bx, by, bz, edge_radius,
        lo_x, lo_y, lo_z, hi_x, hi_y, hi_z,
        threshold_scale::Float64, absolute_inflation_cm::Float64,
        proposal_count::Int32)
    first = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    second = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    (first > proposal_count || second > proposal_count || first >= second) &&
        return nothing
    @inbounds if hi_x[first] < lo_x[second] || hi_x[second] < lo_x[first] ||
            hi_y[first] < lo_y[second] || hi_y[second] < lo_y[first] ||
            hi_z[first] < lo_z[second] || hi_z[second] < lo_z[first]
        return nothing
    end
    first_start = @inbounds edge_offsets[first]
    first_stop = @inbounds edge_offsets[first + Int32(1)] - Int32(1)
    second_start = @inbounds edge_offsets[second]
    second_stop = @inbounds edge_offsets[second + Int32(1)] - Int32(1)
    @inbounds for first_edge in first_start:first_stop
        for second_edge in second_start:second_stop
            clearance = (edge_radius[first_edge] + edge_radius[second_edge]) *
                threshold_scale + absolute_inflation_cm
            distance2 = _device_segment_distance2(
                ax[first_edge], ay[first_edge], az[first_edge],
                bx[first_edge], by[first_edge], bz[first_edge],
                ax[second_edge], ay[second_edge], az[second_edge],
                bx[second_edge], by[second_edge], bz[second_edge])
            if distance2 < clearance * clearance
                conflicts[first, second] = UInt8(1)
                conflicts[second, first] = UInt8(1)
                return nothing
            end
        end
    end
    return nothing
end

function _kernel_variable_radius_conflict_pairs!(
        conflicts, pair_first, pair_second, edge_offsets,
        ax, ay, az, bx, by, bz, edge_radius,
        threshold_scale::Float64, absolute_inflation_cm::Float64)
    pair_position =
        (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    pair_position > length(pair_first) && return nothing
    first = @inbounds pair_first[pair_position]
    second = @inbounds pair_second[pair_position]
    first_start = @inbounds edge_offsets[first]
    first_stop = @inbounds edge_offsets[first + Int32(1)] - Int32(1)
    second_start = @inbounds edge_offsets[second]
    second_stop = @inbounds edge_offsets[second + Int32(1)] - Int32(1)
    @inbounds for first_edge in first_start:first_stop
        for second_edge in second_start:second_stop
            clearance = (edge_radius[first_edge] + edge_radius[second_edge]) *
                threshold_scale + absolute_inflation_cm
            distance2 = _device_segment_distance2(
                ax[first_edge], ay[first_edge], az[first_edge],
                bx[first_edge], by[first_edge], bz[first_edge],
                ax[second_edge], ay[second_edge], az[second_edge],
                bx[second_edge], by[second_edge], bz[second_edge])
            if distance2 < clearance * clearance
                conflicts[pair_position] = UInt8(1)
                return nothing
            end
        end
    end
    return nothing
end

function _kernel_scatter_growth_segments!(
        ax, ay, az, bx, by, bz, radius_cm,
        segment_ids, values_ax, values_ay, values_az,
        values_bx, values_by, values_bz, values_radius)
    position = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    position > length(segment_ids) && return nothing
    @inbounds begin
        segment = segment_ids[position]
        ax[segment] = values_ax[position]
        ay[segment] = values_ay[position]
        az[segment] = values_az[position]
        bx[segment] = values_bx[position]
        by[segment] = values_by[position]
        bz[segment] = values_bz[position]
        radius_cm[segment] = values_radius[position]
    end
    return nothing
end

function _kernel_scatter_int32!(destination, indices, values)
    position = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    position > length(indices) && return nothing
    @inbounds destination[indices[position]] = values[position]
    return nothing
end

function _kernel_growth_pair_maybe_collisions!(
        maybe_collision,
        query_ax, query_ay, query_az,
        query_bx, query_by, query_bz, query_radius_cm,
        obstacle_ax, obstacle_ay, obstacle_az,
        obstacle_bx, obstacle_by, obstacle_bz, obstacle_radius_cm,
        pair_query, pair_obstacle,
        threshold_scale::Float64, absolute_inflation_cm::Float64,
        pair_count::Int32)
    pair = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    pair > pair_count && return nothing
    @inbounds begin
        query = pair_query[pair]
        obstacle = pair_obstacle[pair]
        clearance = (query_radius_cm[query] + obstacle_radius_cm[obstacle]) *
            threshold_scale + absolute_inflation_cm

        # The expanded AABB test rejects the overwhelming majority of spatial
        # candidates before the finite-segment distance calculation.
        if max(query_ax[query], query_bx[query]) + clearance <
                min(obstacle_ax[obstacle], obstacle_bx[obstacle]) ||
           max(obstacle_ax[obstacle], obstacle_bx[obstacle]) + clearance <
                min(query_ax[query], query_bx[query]) ||
           max(query_ay[query], query_by[query]) + clearance <
                min(obstacle_ay[obstacle], obstacle_by[obstacle]) ||
           max(obstacle_ay[obstacle], obstacle_by[obstacle]) + clearance <
                min(query_ay[query], query_by[query]) ||
           max(query_az[query], query_bz[query]) + clearance <
                min(obstacle_az[obstacle], obstacle_bz[obstacle]) ||
           max(obstacle_az[obstacle], obstacle_bz[obstacle]) + clearance <
                min(query_az[query], query_bz[query])
            return nothing
        end

        distance2 = _device_segment_distance2(
            query_ax[query], query_ay[query], query_az[query],
            query_bx[query], query_by[query], query_bz[query],
            obstacle_ax[obstacle], obstacle_ay[obstacle], obstacle_az[obstacle],
            obstacle_bx[obstacle], obstacle_by[obstacle], obstacle_bz[obstacle])
        distance2 < clearance * clearance &&
            (maybe_collision[pair] = UInt8(1))
    end
    return nothing
end

function _kernel_set_growth_exclusions!(excluded, segment_ids, value::UInt8)
    position = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    position > length(segment_ids) && return nothing
    @inbounds excluded[segment_ids[position]] = value
    return nothing
end

"""
Conservative all-obstacle capsule screen over an append-only swept-cell grid.

Every obstacle is linked into every cell of its own radius-expanded centerline
AABB.  If an endpoint moves or its Murray radius grows, the host expands a
monotone union AABB and appends only cells not already represented.  A query
visits its centerline AABB expanded by its own thresholded radius.  If the
threshold scale exceeds one, a correction using the maximum obstacle radius
covers the excess obstacle expansion; the usual scale below one needs no
global-radius padding.  Intersecting capsules therefore have overlapping
indexed AABBs and share at least one visited cell.  The lexicographically first
cell in the current query/obstacle range intersection is the unique evaluation
cell; stale union entries create neither duplicates nor false negatives.
"""
function _kernel_growth_queries_grid_maybe_collide_nonlocal!(
        query_maybe_collision, query_candidate_pairs,
        query_ax, query_ay, query_az,
        query_bx, query_by, query_bz, query_radius_cm,
        obstacle_ax, obstacle_ay, obstacle_az,
        obstacle_bx, obstacle_by, obstacle_bz, obstacle_radius_cm,
        obstacle_excluded, grid_cell_head,
        grid_entry_segment, grid_entry_next,
        grid_cell_size_cm::Float64,
        grid_origin_x::Float64, grid_origin_y::Float64,
        grid_origin_z::Float64,
        grid_dim_x::Int32, grid_dim_y::Int32, grid_dim_z::Int32,
        maximum_radius_cm::Float64,
        threshold_scale::Float64, absolute_inflation_cm::Float64,
        query_count::Int32)
    query = blockIdx().x
    query > query_count && return nothing
    thread = threadIdx().x
    @inbounds begin
        obstacle_scale_correction = max(
            threshold_scale - 1.0, 0.0) * maximum_radius_cm
        search_padding = query_radius_cm[query] * threshold_scale +
            obstacle_scale_correction + absolute_inflation_cm

        ix0 = clamp(Int32(floor(
            (min(query_ax[query], query_bx[query]) - search_padding -
                grid_origin_x) /
                grid_cell_size_cm)) + Int32(1), Int32(1), grid_dim_x)
        iy0 = clamp(Int32(floor(
            (min(query_ay[query], query_by[query]) - search_padding -
                grid_origin_y) /
                grid_cell_size_cm)) + Int32(1), Int32(1), grid_dim_y)
        iz0 = clamp(Int32(floor(
            (min(query_az[query], query_bz[query]) - search_padding -
                grid_origin_z) /
                grid_cell_size_cm)) + Int32(1), Int32(1), grid_dim_z)
        ix1 = clamp(Int32(floor(
            (max(query_ax[query], query_bx[query]) + search_padding -
                grid_origin_x) /
                grid_cell_size_cm)) + Int32(1), Int32(1), grid_dim_x)
        iy1 = clamp(Int32(floor(
            (max(query_ay[query], query_by[query]) + search_padding -
                grid_origin_y) /
                grid_cell_size_cm)) + Int32(1), Int32(1), grid_dim_y)
        iz1 = clamp(Int32(floor(
            (max(query_az[query], query_bz[query]) + search_padding -
                grid_origin_z) /
                grid_cell_size_cm)) + Int32(1), Int32(1), grid_dim_z)
        nx = ix1 - ix0 + Int32(1)
        ny = iy1 - iy0 + Int32(1)
        nz = iz1 - iz0 + Int32(1)
        cells_to_visit = nx * ny * nz

        local_collision = UInt8(0)
        local_candidate_pairs = Int64(0)
        cell_position = Int32(thread)
        while cell_position <= cells_to_visit && local_collision == UInt8(0)
            zero_based = cell_position - Int32(1)
            local_x = zero_based % nx
            local_y = (zero_based ÷ nx) % ny
            local_z = zero_based ÷ (nx * ny)
            ix = ix0 + local_x
            iy = iy0 + local_y
            iz = iz0 + local_z
            cell = ix + (iy - Int32(1)) * grid_dim_x +
                (iz - Int32(1)) * grid_dim_x * grid_dim_y
            entry = grid_cell_head[cell]
            while entry != Int32(0)
                obstacle = grid_entry_segment[entry]
                if obstacle_excluded[obstacle] == UInt8(0)
                    obstacle_ix0 = clamp(Int32(floor((min(
                        obstacle_ax[obstacle], obstacle_bx[obstacle]) -
                        obstacle_radius_cm[obstacle] -
                        grid_origin_x) / grid_cell_size_cm)) + Int32(1),
                        Int32(1), grid_dim_x)
                    obstacle_iy0 = clamp(Int32(floor((min(
                        obstacle_ay[obstacle], obstacle_by[obstacle]) -
                        obstacle_radius_cm[obstacle] -
                        grid_origin_y) / grid_cell_size_cm)) + Int32(1),
                        Int32(1), grid_dim_y)
                    obstacle_iz0 = clamp(Int32(floor((min(
                        obstacle_az[obstacle], obstacle_bz[obstacle]) -
                        obstacle_radius_cm[obstacle] -
                        grid_origin_z) / grid_cell_size_cm)) + Int32(1),
                        Int32(1), grid_dim_z)
                    canonical_x = max(ix0, obstacle_ix0)
                    canonical_y = max(iy0, obstacle_iy0)
                    canonical_z = max(iz0, obstacle_iz0)
                    if ix == canonical_x && iy == canonical_y &&
                            iz == canonical_z
                        local_candidate_pairs += Int64(1)
                        clearance = (query_radius_cm[query] +
                            obstacle_radius_cm[obstacle]) * threshold_scale +
                            absolute_inflation_cm
                        if !(max(query_ax[query], query_bx[query]) + clearance <
                                min(obstacle_ax[obstacle], obstacle_bx[obstacle]) ||
                             max(obstacle_ax[obstacle], obstacle_bx[obstacle]) + clearance <
                                min(query_ax[query], query_bx[query]) ||
                             max(query_ay[query], query_by[query]) + clearance <
                                min(obstacle_ay[obstacle], obstacle_by[obstacle]) ||
                             max(obstacle_ay[obstacle], obstacle_by[obstacle]) + clearance <
                                min(query_ay[query], query_by[query]) ||
                             max(query_az[query], query_bz[query]) + clearance <
                                min(obstacle_az[obstacle], obstacle_bz[obstacle]) ||
                             max(obstacle_az[obstacle], obstacle_bz[obstacle]) + clearance <
                                min(query_az[query], query_bz[query]))
                            distance2 = _device_segment_distance2(
                                query_ax[query], query_ay[query], query_az[query],
                                query_bx[query], query_by[query], query_bz[query],
                                obstacle_ax[obstacle], obstacle_ay[obstacle],
                                obstacle_az[obstacle], obstacle_bx[obstacle],
                                obstacle_by[obstacle], obstacle_bz[obstacle])
                            if distance2 < clearance * clearance
                                local_collision = UInt8(1)
                                break
                            end
                        end
                    end
                end
                entry = grid_entry_next[entry]
            end
            cell_position += Int32(blockDim().x)
        end

        shared_collision = CuStaticSharedArray(UInt8, CUDA_BLOCK_SIZE)
        shared_pairs = CuStaticSharedArray(Int64, CUDA_BLOCK_SIZE)
        shared_collision[thread] = local_collision
        shared_pairs[thread] = local_candidate_pairs
        sync_threads()
        stride = blockDim().x >>> 1
        while stride >= 1
            if thread <= stride
                shared_collision[thread] = shared_collision[thread] |
                    shared_collision[thread + stride]
                shared_pairs[thread] += shared_pairs[thread + stride]
            end
            sync_threads()
            stride >>>= 1
        end
        if thread == 1
            query_maybe_collision[query] = shared_collision[1]
            query_candidate_pairs[query] = shared_pairs[1]
        end
    end
    return nothing
end

function _kernel_growth_queries_maybe_collide_nonlocal!(
        query_maybe_collision,
        query_ax, query_ay, query_az,
        query_bx, query_by, query_bz, query_radius_cm,
        obstacle_ax, obstacle_ay, obstacle_az,
        obstacle_bx, obstacle_by, obstacle_bz, obstacle_radius_cm,
        obstacle_excluded,
        threshold_scale::Float64, absolute_inflation_cm::Float64,
        obstacle_count::Int32)
    query = blockIdx().x
    query > length(query_ax) && return nothing
    thread = threadIdx().x
    local_collision = UInt8(0)
    obstacle = thread
    while obstacle <= obstacle_count
        @inbounds if obstacle_excluded[obstacle] == UInt8(0)
            clearance = (query_radius_cm[query] +
                obstacle_radius_cm[obstacle]) * threshold_scale +
                absolute_inflation_cm
            if !(max(query_ax[query], query_bx[query]) + clearance <
                    min(obstacle_ax[obstacle], obstacle_bx[obstacle]) ||
                 max(obstacle_ax[obstacle], obstacle_bx[obstacle]) + clearance <
                    min(query_ax[query], query_bx[query]) ||
                 max(query_ay[query], query_by[query]) + clearance <
                    min(obstacle_ay[obstacle], obstacle_by[obstacle]) ||
                 max(obstacle_ay[obstacle], obstacle_by[obstacle]) + clearance <
                    min(query_ay[query], query_by[query]) ||
                 max(query_az[query], query_bz[query]) + clearance <
                    min(obstacle_az[obstacle], obstacle_bz[obstacle]) ||
                 max(obstacle_az[obstacle], obstacle_bz[obstacle]) + clearance <
                    min(query_az[query], query_bz[query]))
                distance2 = _device_segment_distance2(
                    query_ax[query], query_ay[query], query_az[query],
                    query_bx[query], query_by[query], query_bz[query],
                    obstacle_ax[obstacle], obstacle_ay[obstacle],
                    obstacle_az[obstacle], obstacle_bx[obstacle],
                    obstacle_by[obstacle], obstacle_bz[obstacle])
                if distance2 < clearance * clearance
                    local_collision = UInt8(1)
                    break
                end
            end
        end
        obstacle += blockDim().x
    end

    shared = CuStaticSharedArray(UInt8, CUDA_BLOCK_SIZE)
    @inbounds shared[thread] = local_collision
    sync_threads()
    stride = blockDim().x >>> 1
    while stride >= 1
        if thread <= stride
            @inbounds shared[thread] = shared[thread] | shared[thread + stride]
        end
        sync_threads()
        stride >>>= 1
    end
    thread == 1 && (@inbounds query_maybe_collision[query] = shared[1])
    return nothing
end

function VascularTreeSim._gpu_full_distance_scan!(state::GPUDistanceState,
                                                    seg_idx::VascularTreeSim.SegmentSpatialIndex,
                                                    tree_idx::Int;
                                                    weight::Float64=1.0)
    nseg = length(seg_idx.ax)
    nseg == 0 && return nothing

    d_ax = CuArray(seg_idx.ax)
    d_ay = CuArray(seg_idx.ay)
    d_az = CuArray(seg_idx.az)
    d_bx = CuArray(seg_idx.bx)
    d_by = CuArray(seg_idx.by)
    d_bz = CuArray(seg_idx.bz)

    threads, blocks = _launch_config(state.n_points)
    @cuda threads=threads blocks=blocks _kernel_min_seg_dist!(
        state.d_min_dist, state.d_owner,
        state.d_px, state.d_py, state.d_pz,
        state.d_point_component, state.d_tree_component_allowed,
        d_ax, d_ay, d_az, d_bx, d_by, d_bz,
        Int32(nseg), Int32(tree_idx), 1.0 / weight,
        state.n_components, state.reachability_enabled)
    CUDA.synchronize()

    CUDA.unsafe_free!(d_ax); CUDA.unsafe_free!(d_ay); CUDA.unsafe_free!(d_az)
    CUDA.unsafe_free!(d_bx); CUDA.unsafe_free!(d_by); CUDA.unsafe_free!(d_bz)
    return nothing
end

function VascularTreeSim._gpu_seed_distance!(state::GPUDistanceState,
                                               root_vertex::SVector{3,Float64},
                                               tree_idx::Int;
                                               weight::Float64=1.0)
    threads, blocks = _launch_config(state.n_points)
    @cuda threads=threads blocks=blocks _kernel_seed_dist!(
        state.d_min_dist, state.d_owner,
        state.d_px, state.d_py, state.d_pz,
        state.d_point_component, state.d_tree_component_allowed,
        root_vertex[1], root_vertex[2], root_vertex[3],
        Int32(tree_idx), 1.0 / weight,
        state.n_components, state.reachability_enabled)
    CUDA.synchronize()
    return nothing
end

function VascularTreeSim._gpu_incremental_scan!(state::GPUDistanceState,
                                                  seg_idx::VascularTreeSim.SegmentSpatialIndex,
                                                  tree_idx::Int,
                                                  seg_start::Int, seg_end::Int;
                                                  weight::Float64=1.0)
    seg_end < seg_start && return nothing
    nseg_total = length(seg_idx.ax)
    nseg_total == 0 && return nothing

    d_ax = CuArray(@view seg_idx.ax[seg_start:seg_end])
    d_ay = CuArray(@view seg_idx.ay[seg_start:seg_end])
    d_az = CuArray(@view seg_idx.az[seg_start:seg_end])
    d_bx = CuArray(@view seg_idx.bx[seg_start:seg_end])
    d_by = CuArray(@view seg_idx.by[seg_start:seg_end])
    d_bz = CuArray(@view seg_idx.bz[seg_start:seg_end])
    nseg = length(d_ax)

    threads, blocks = _launch_config(state.n_points)
    @cuda threads=threads blocks=blocks _kernel_min_seg_dist_range!(
        state.d_min_dist, state.d_owner,
        state.d_px, state.d_py, state.d_pz,
        state.d_point_component, state.d_tree_component_allowed,
        d_ax, d_ay, d_az, d_bx, d_by, d_bz,
        Int32(1), Int32(nseg), Int32(tree_idx), 1.0 / weight,
        state.n_components, state.reachability_enabled)
    CUDA.synchronize()

    CUDA.unsafe_free!(d_ax); CUDA.unsafe_free!(d_ay); CUDA.unsafe_free!(d_az)
    CUDA.unsafe_free!(d_bx); CUDA.unsafe_free!(d_by); CUDA.unsafe_free!(d_bz)
    return nothing
end

function VascularTreeSim._gpu_download_distances(state::GPUDistanceState)
    min_dist = Array(state.d_min_dist)
    owner = Array(state.d_owner)
    return min_dist, owner
end

function VascularTreeSim._gpu_upload_distances!(state::GPUDistanceState,
                                                 min_dist::Vector{Float64},
                                                 owner::AbstractVector{<:Integer})
    length(min_dist) == state.n_points || error("min_dist length mismatch")
    length(owner) == state.n_points || error("owner length mismatch")
    copyto!(state.d_min_dist, min_dist)
    copyto!(state.d_owner, Int32.(owner))
    return nothing
end

function VascularTreeSim._gpu_tree_distance_matrix(
        points_cm::Matrix{Float64},
        segment_indices::AbstractVector{<:VascularTreeSim.SegmentSpatialIndex};
        gpu_device_count::Int=1)
    tree_count = length(segment_indices)
    tree_count > 0 || error(
        "GPU tree-distance matrix requires at least one tree")
    gpu_device_count >= 1 || error(
        "GPU tree-distance matrix device count must be positive")
    devices = collect(CUDA.devices())
    isempty(devices) && error(
        "GPU tree-distance matrix found no visible CUDA device")
    worker_count = min(gpu_device_count, tree_count, length(devices))
    distances = Matrix{Float64}(
        undef, size(points_cm, 1), tree_count)
    @sync for worker in 1:worker_count
        let worker_index = worker, device = devices[worker]
            Base.Threads.@spawn CUDA.device!(device) do
                for tree in worker_index:worker_count:tree_count
                    state = VascularTreeSim._gpu_init_distance_state(points_cm)
                    try
                        VascularTreeSim._gpu_full_distance_scan!(
                            state, segment_indices[tree], 1; weight=1.0)
                        column, _ =
                            VascularTreeSim._gpu_download_distances(state)
                        distances[:, tree] .= column
                    finally
                        VascularTreeSim._gpu_free!(state)
                    end
                end
            end
        end
    end
    return distances
end

function VascularTreeSim._gpu_nearest_site_partition(
        state::GPUDistanceState,
        site_points_cm::Matrix{Float64},
        site_grid::VascularTreeSim.PointCloudGrid;
        absolute_guard2::Float64=1.0e-12,
        relative_guard::Float64=512eps(Float64))
    site_count = size(site_points_cm, 1)
    size(site_points_cm, 2) == 3 || error(
        "site_points_cm must have exactly three coordinate columns")
    site_count > 0 || error("nearest-site CUDA search requires at least one site")
    absolute_guard2 >= 0.0 && isfinite(absolute_guard2) || error(
        "nearest-site absolute guard must be finite and nonnegative")
    relative_guard >= 0.0 && isfinite(relative_guard) || error(
        "nearest-site relative guard must be finite and nonnegative")
    flat_grid = VascularTreeSim._flatten_point_grid(site_grid, site_count)
    state.n_points == 0 && return (
        owners=Int32[], distances2=Float64[], ambiguous_queries=Int[])

    d_sx = CuArray(site_points_cm[:, 1])
    d_sy = CuArray(site_points_cm[:, 2])
    d_sz = CuArray(site_points_cm[:, 3])
    d_offsets = CuArray(flat_grid.cell_offsets)
    d_indices = CuArray(flat_grid.point_indices)
    d_owners = CUDA.zeros(Int32, state.n_points)
    d_distances2 = CUDA.fill(Inf, state.n_points)
    d_ambiguous = CUDA.zeros(UInt8, state.n_points)
    allocations = (
        d_sx, d_sy, d_sz, d_offsets, d_indices,
        d_owners, d_distances2, d_ambiguous)
    try
        threads, blocks = _launch_config(state.n_points)
        @cuda threads=threads blocks=blocks _kernel_nearest_site_partition!(
            d_owners, d_distances2, d_ambiguous,
            state.d_px, state.d_py, state.d_pz,
            d_sx, d_sy, d_sz, d_offsets, d_indices,
            flat_grid.origin[1], flat_grid.origin[2], flat_grid.origin[3],
            flat_grid.cell_size,
            flat_grid.dims[1], flat_grid.dims[2], flat_grid.dims[3],
            absolute_guard2, relative_guard)
        CUDA.synchronize()
        owners = Array(d_owners)
        distances2 = Array(d_distances2)
        ambiguous_flags = Array(d_ambiguous)
        all(>(0), owners) || error(
            "nearest-site CUDA kernel left one or more queries without an owner")
        return (
            owners=owners,
            distances2=distances2,
            ambiguous_queries=findall(!=(UInt8(0)), ambiguous_flags),
        )
    finally
        for allocation in allocations
            CUDA.unsafe_free!(allocation)
        end
    end
end

function VascularTreeSim._gpu_free!(state::GPUDistanceState)
    CUDA.unsafe_free!(state.d_px); CUDA.unsafe_free!(state.d_py); CUDA.unsafe_free!(state.d_pz)
    CUDA.unsafe_free!(state.d_min_dist); CUDA.unsafe_free!(state.d_owner)
    CUDA.unsafe_free!(state.d_point_component); CUDA.unsafe_free!(state.d_tree_component_allowed)
    return nothing
end

@inline function _merge_sorted_unique_keys(
        first::Vector{UInt64}, second::Vector{UInt64})
    merged = Vector{UInt64}(undef, length(first) + length(second))
    first_position = 1
    second_position = 1
    output_position = 1
    @inbounds while first_position <= length(first) &&
            second_position <= length(second)
        first_value = first[first_position]
        second_value = second[second_position]
        first_value == second_value && error(
            "spatial hierarchy keys must be globally unique")
        if first_value < second_value
            merged[output_position] = first_value
            first_position += 1
        else
            merged[output_position] = second_value
            second_position += 1
        end
        output_position += 1
    end
    if first_position <= length(first)
        copyto!(merged, output_position, first, first_position,
            length(first) - first_position + 1)
    elseif second_position <= length(second)
        copyto!(merged, output_position, second, second_position,
            length(second) - second_position + 1)
    end
    return merged
end

"""
Distributed exact integer sort for the linear spatial hierarchy.

Contiguous input runs are sorted independently on the visible GPUs and merged
with a deterministic comparison network on the CPU.  Since every key is
unique and encodes the original site id, device scheduling cannot affect the
result.  This moves the only superlinear hierarchy-ordering operation off the
CPU without giving CUDA authority over geometry or topology.
"""
function VascularTreeSim._gpu_sort_unique_spatial_keys(
        keys::Vector{UInt64}, requested_device_count::Integer)
    isempty(keys) && return (keys=UInt64[], backend=:gpu_distributed_quicksort)
    requested_device_count >= 1 || error(
        "spatial-key GPU device count must be positive")
    devices = collect(CUDA.devices())
    requested_device_count <= length(devices) || error(
        "requested $(requested_device_count) spatial-sort devices, but only " *
        "$(length(devices)) are visible")
    worker_count = min(Int(requested_device_count), length(keys))
    runs = Vector{Vector{UInt64}}(undef, worker_count)
    @sync for worker in 1:worker_count
        first_position = fld((worker - 1) * length(keys), worker_count) + 1
        last_position = fld(worker * length(keys), worker_count)
        device = devices[worker]
        Threads.@spawn begin
            runs[worker] = CUDA.device!(device) do
                device_keys = CuArray(@view keys[first_position:last_position])
                try
                    sort!(device_keys; alg=CUDA.QuickSort)
                    CUDA.synchronize()
                    Array(device_keys)
                finally
                    CUDA.unsafe_free!(device_keys)
                end
            end
        end
    end
    while length(runs) > 1
        pair_count = length(runs) ÷ 2
        merged_pairs = Vector{Vector{UInt64}}(undef, pair_count)
        @sync for pair in 1:pair_count
            Threads.@spawn begin
                merged_pairs[pair] = _merge_sorted_unique_keys(
                    runs[2pair - 1], runs[2pair])
            end
        end
        isodd(length(runs)) && push!(merged_pairs, last(runs))
        runs = merged_pairs
    end
    return (
        keys=only(runs),
        backend=worker_count == 1 ? :gpu_quicksort_cpu_verify :
            :multigpu_quicksort_deterministic_cpu_merge,
    )
end

function VascularTreeSim._gpu_init_ordered_terminal_centroid_state(
        terminal_points_cm::Matrix{Float64},
        terminal_permutation::Vector{Int32})
    terminal_count = size(terminal_points_cm, 1)
    size(terminal_points_cm, 2) == 3 || error(
        "CUDA ordered centroid points must be N by 3")
    length(terminal_permutation) == terminal_count || error(
        "CUDA ordered centroid permutation has the wrong length")
    all(isfinite, terminal_points_cm) || error(
        "CUDA ordered centroid points must be finite")
    return GPUOrderedTerminalCentroidState(
        CUDA.device(),
        CuArray(@view terminal_points_cm[:, 1]),
        CuArray(@view terminal_points_cm[:, 2]),
        CuArray(@view terminal_points_cm[:, 3]),
        CuArray(terminal_permutation), terminal_count, ReentrantLock())
end

function VascularTreeSim._gpu_ordered_terminal_range_centroids!(
        state::GPUOrderedTerminalCentroidState,
        range_first::Vector{Int32}, range_last::Vector{Int32})
    length(range_first) == length(range_last) || error(
        "CUDA ordered centroid range endpoints have unequal lengths")
    range_count = length(range_first)
    range_count == 0 && return (
        centroids_cm=zeros(Float64, 0, 3), backend=:empty)
    all(index -> 1 <= range_first[index] <= range_last[index] <=
        state.terminal_count, eachindex(range_first)) || error(
        "CUDA ordered centroid range lies outside the permutation")
    lock(state.operation_lock)
    try
        return CUDA.device!(state.device) do
            d_first = CuArray(range_first)
            d_last = CuArray(range_last)
            d_output_x = CUDA.zeros(Float64, range_count)
            d_output_y = CUDA.zeros(Float64, range_count)
            d_output_z = CUDA.zeros(Float64, range_count)
            allocations = (
                d_first, d_last, d_output_x, d_output_y, d_output_z)
            try
                maximum_range = maximum(index ->
                    Int(range_last[index] - range_first[index] + Int32(1)),
                    eachindex(range_first))
                reduction_strategy = if maximum_range <= 128
                    threads, blocks = _launch_config(range_count)
                    @cuda threads=threads blocks=blocks _kernel_ordered_terminal_centroids_serial!(
                        d_output_x, d_output_y, d_output_z,
                        state.d_x, state.d_y, state.d_z,
                        state.d_permutation, d_first, d_last)
                    :serial_per_range
                else
                    @cuda threads=CUDA_BLOCK_SIZE blocks=range_count _kernel_ordered_terminal_centroids_block!(
                        d_output_x, d_output_y, d_output_z,
                        state.d_x, state.d_y, state.d_z,
                        state.d_permutation, d_first, d_last)
                    :block_per_range
                end
                CUDA.synchronize()
                return (
                    centroids_cm=hcat(
                        Array(d_output_x), Array(d_output_y),
                        Array(d_output_z)),
                    backend=:cuda_resident_compensated_segmented_hybrid,
                    reduction_strategy=reduction_strategy,
                )
            finally
                foreach(CUDA.unsafe_free!, allocations)
            end
        end
    finally
        unlock(state.operation_lock)
    end
end

function VascularTreeSim._gpu_free_ordered_terminal_centroid_state!(
        state::GPUOrderedTerminalCentroidState)
    lock(state.operation_lock)
    try
        CUDA.device!(state.device) do
            CUDA.unsafe_free!(state.d_x)
            CUDA.unsafe_free!(state.d_y)
            CUDA.unsafe_free!(state.d_z)
            CUDA.unsafe_free!(state.d_permutation)
        end
    finally
        unlock(state.operation_lock)
    end
    return nothing
end

function VascularTreeSim._gpu_murray_bifurcation_points(
        anchors_cm::Matrix{Float64},
        first_centroids_cm::Matrix{Float64},
        second_centroids_cm::Matrix{Float64},
        first_counts::Vector{Int}, second_counts::Vector{Int},
        terminal_diameter_cm::Float64;
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf,
        maximum_iterations::Int=96,
        minimum_parent_lengths_cm::Vector{Float64}=fill(
            VascularTreeSim.DEGENERATE_SEGMENT_LENGTH_CM,
            size(anchors_cm, 1)),
        relative_kkt_tolerance::Float64=1.0e-10)
    junction_count = size(anchors_cm, 1)
    junction_count == 0 && return (
        points_cm=zeros(Float64, 0, 3),
        backend=:cuda_float64_unconstrained_and_finite_parent_cpu_certified,
        device_status=UInt8[],
        constraint_active=UInt8[],
        proposal_relative_kkt_tolerance=max(
            128eps(Float64), min(
                1.0e-13, 1.0e-3relative_kkt_tolerance)))
    maximum_iterations <= typemax(Int32) || error(
        "CUDA Murray iteration count exceeds Int32")
    length(minimum_parent_lengths_cm) == junction_count || error(
        "CUDA Murray parent-length guards do not match junction rows")
    all(length_cm -> isfinite(length_cm) &&
        length_cm >= VascularTreeSim.DEGENERATE_SEGMENT_LENGTH_CM,
        minimum_parent_lengths_cm) || error(
        "CUDA Murray parent-length guards must be finite and nondegenerate")
    isfinite(relative_kkt_tolerance) &&
        0.0 < relative_kkt_tolerance < 1.0 || error(
        "CUDA Murray KKT tolerance must be finite and in (0, 1)")
    # Proposal convergence is intentionally stricter than scientific
    # acceptance. Near-flat certified objectives can otherwise turn an
    # O(1e-10) gradient residual into a visible coordinate difference. CUDA
    # does the extra local iterations; core retains the requested independent
    # acceptance threshold and all topology authority.
    proposal_relative_kkt_tolerance = max(
        128eps(Float64), min(1.0e-13, 1.0e-3relative_kkt_tolerance))
    first_int32 = Int32.(first_counts)
    second_int32 = Int32.(second_counts)
    all(count -> count > 0, first_int32) &&
        all(count -> count > 0, second_int32) || error(
        "CUDA Murray daughter counts must be positive Int32 values")
    all(index -> Int(first_int32[index]) == first_counts[index] &&
        Int(second_int32[index]) == second_counts[index],
        eachindex(first_counts)) || error(
        "CUDA Murray daughter count exceeds Int32")

    host_columns = (
        anchors_cm[:, 1], anchors_cm[:, 2], anchors_cm[:, 3],
        first_centroids_cm[:, 1], first_centroids_cm[:, 2],
        first_centroids_cm[:, 3], second_centroids_cm[:, 1],
        second_centroids_cm[:, 2], second_centroids_cm[:, 3])
    device_columns = map(CuArray, host_columns)
    d_first_counts = CuArray(first_int32)
    d_second_counts = CuArray(second_int32)
    d_output_x = CUDA.zeros(Float64, junction_count)
    d_output_y = CUDA.zeros(Float64, junction_count)
    d_output_z = CUDA.zeros(Float64, junction_count)
    d_status = CUDA.zeros(UInt8, junction_count)
    d_constraint_active = CUDA.zeros(UInt8, junction_count)
    d_minimum_parent_lengths = CuArray(minimum_parent_lengths_cm)
    allocations = (
        device_columns..., d_first_counts, d_second_counts,
        d_output_x, d_output_y, d_output_z, d_status,
        d_constraint_active, d_minimum_parent_lengths)
    try
        threads, blocks = _launch_config(junction_count)
        @cuda threads=threads blocks=blocks _kernel_murray_bifurcation_points!(
            d_output_x, d_output_y, d_output_z, d_status,
            d_constraint_active,
            device_columns...,
            d_first_counts, d_second_counts,
            terminal_diameter_cm, gamma, proximal_gamma,
            transition_diameter_cm, Int32(maximum_iterations),
            d_minimum_parent_lengths, proposal_relative_kkt_tolerance)
        CUDA.synchronize()
        return (
            points_cm=hcat(
                Array(d_output_x), Array(d_output_y), Array(d_output_z)),
            backend=:cuda_float64_unconstrained_and_finite_parent_cpu_certified,
            device_status=Array(d_status),
            constraint_active=Array(d_constraint_active),
            proposal_relative_kkt_tolerance=
                proposal_relative_kkt_tolerance,
        )
    finally
        foreach(CUDA.unsafe_free!, allocations)
    end
end

function VascularTreeSim._gpu_segments_in_voxel_domain_supercover(
        domain::VascularTreeSim.VoxelShellDomain,
        starts_cm::Matrix{Float64},
        stops_cm::Matrix{Float64};
        batch_size::Int=1_000_000)
    segment_count = size(starts_cm, 1)
    size(starts_cm, 2) == 3 && size(stops_cm) == size(starts_cm) ||
        error("CUDA voxel-domain coordinates must be N by 3")
    batch_size >= 1 || error("CUDA voxel-domain batch size must be positive")
    dims = size(domain.mask)
    all(dimension -> dimension <= typemax(Int32), dims) || error(
        "CUDA voxel-domain dimension exceeds Int32")
    length(domain.mask) <= typemax(Int32) || error(
        "CUDA voxel-domain mask exceeds Int32 linear indexing")
    all(>(0.0), domain.spacing_cm) || error(
        "CUDA voxel-domain spacing must be positive")
    status = Vector{UInt8}(undef, segment_count)
    d_mask = CuArray(UInt8.(vec(domain.mask)))
    try
        for first_segment in 1:batch_size:segment_count
            last_segment = min(first_segment + batch_size - 1, segment_count)
            segment_range = first_segment:last_segment
            host_columns = (
                @view(starts_cm[segment_range, 1]),
                @view(starts_cm[segment_range, 2]),
                @view(starts_cm[segment_range, 3]),
                @view(stops_cm[segment_range, 1]),
                @view(stops_cm[segment_range, 2]),
                @view(stops_cm[segment_range, 3]))
            device_columns = map(CuArray, host_columns)
            d_status = CUDA.zeros(UInt8, length(segment_range))
            allocations = (device_columns..., d_status)
            try
                threads, blocks = _launch_config(length(segment_range))
                @cuda threads=threads blocks=blocks _kernel_voxel_domain_supercover!(
                    d_status, d_mask, device_columns...,
                    domain.origin_cm[1], domain.origin_cm[2],
                    domain.origin_cm[3], domain.spacing_cm[1],
                    domain.spacing_cm[2], domain.spacing_cm[3],
                    Int32(dims[1]), Int32(dims[2]), Int32(dims[3]))
                CUDA.synchronize()
                status[segment_range] .= Array(d_status)
            finally
                foreach(CUDA.unsafe_free!, allocations)
            end
        end
    finally
        CUDA.unsafe_free!(d_mask)
    end
    return (
        status=status,
        backend=:cuda_float64_closed_segment_supercover_cpu_fallback,
    )
end

function VascularTreeSim._gpu_capsules_in_voxel_domain(
        domain::VascularTreeSim.VoxelShellDomain,
        starts_cm::Matrix{Float64}, stops_cm::Matrix{Float64},
        radii_cm::Vector{Float64};
        batch_size::Int=1_000_000)
    segment_count = size(starts_cm, 1)
    size(starts_cm, 2) == 3 && size(stops_cm) == size(starts_cm) ||
        error("CUDA capsule-domain coordinates must be N by 3")
    length(radii_cm) == segment_count || error(
        "CUDA capsule-domain radii must match segment count")
    all(radius -> isfinite(radius) && radius > 0.0, radii_cm) || error(
        "CUDA capsule-domain radii must be finite and positive")
    batch_size >= 1 || error(
        "CUDA capsule-domain batch size must be positive")
    dims = size(domain.mask)
    all(dimension -> dimension <= typemax(Int32), dims) || error(
        "CUDA capsule-domain dimension exceeds Int32")
    length(domain.mask) <= typemax(Int32) || error(
        "CUDA capsule-domain mask exceeds Int32 linear indexing")
    all(>(0.0), domain.spacing_cm) || error(
        "CUDA capsule-domain spacing must be positive")
    status = Vector{UInt8}(undef, segment_count)
    d_mask = CuArray(UInt8.(vec(domain.mask)))
    try
        for first_segment in 1:batch_size:segment_count
            last_segment = min(
                first_segment + batch_size - 1, segment_count)
            segment_range = first_segment:last_segment
            host_columns = (
                @view(starts_cm[segment_range, 1]),
                @view(starts_cm[segment_range, 2]),
                @view(starts_cm[segment_range, 3]),
                @view(stops_cm[segment_range, 1]),
                @view(stops_cm[segment_range, 2]),
                @view(stops_cm[segment_range, 3]),
                @view(radii_cm[segment_range]))
            device_columns = map(CuArray, host_columns)
            d_status = CUDA.zeros(UInt8, length(segment_range))
            allocations = (device_columns..., d_status)
            try
                threads, blocks = _launch_config(length(segment_range))
                @cuda threads=threads blocks=blocks _kernel_voxel_capsule_domain!(
                    d_status, d_mask, device_columns...,
                    domain.origin_cm[1], domain.origin_cm[2],
                    domain.origin_cm[3], domain.spacing_cm[1],
                    domain.spacing_cm[2], domain.spacing_cm[3],
                    Int32(dims[1]), Int32(dims[2]), Int32(dims[3]))
                CUDA.synchronize()
                status[segment_range] .= Array(d_status)
            finally
                foreach(CUDA.unsafe_free!, allocations)
            end
        end
    finally
        CUDA.unsafe_free!(d_mask)
    end
    return (
        status=status,
        backend=:cuda_float64_capsule_illegal_voxel_distance_cpu_fallback,
    )
end

function VascularTreeSim._gpu_plan_perfusion_bed_candidates(
        domain::VascularTreeSim.VoxelShellDomain,
        centers_cm::Matrix{Float64}, obstacles;
        separation_cm::Float64,
        arterial_terminal_radius_cm::Float64,
        venous_terminal_radius_cm::Float64,
        angular_candidates::Int,
        surface_absolute_guard2::Float64=1.0e-12,
        surface_relative_guard::Float64=512eps(Float64),
        collision_relative_tolerance::Float64=1.0e-9,
        collision_relative_inflation::Float64=1.0e-10,
        collision_absolute_inflation_cm::Float64=1.0e-9)
    candidate_count = size(centers_cm, 1)
    size(centers_cm, 2) == 3 || error(
        "CUDA perfusion centers must be N by 3")
    candidate_count <= typemax(Int32) || error(
        "CUDA perfusion candidate count exceeds Int32")
    all(isfinite, centers_cm) || error(
        "CUDA perfusion centers must be finite")
    separation_cm > 0.0 && isfinite(separation_cm) || error(
        "CUDA perfusion separation must be finite and positive")
    arterial_terminal_radius_cm > 0.0 &&
        isfinite(arterial_terminal_radius_cm) &&
        venous_terminal_radius_cm > 0.0 &&
        isfinite(venous_terminal_radius_cm) || error(
        "CUDA perfusion endpoint radii must be finite and positive")
    angular_candidates >= 4 || error(
        "CUDA perfusion orientation count must be at least four")
    size(domain.outer_surface_points, 1) > 0 || error(
        "CUDA perfusion planning requires outer surface samples")
    size(domain.outer_surface_points) ==
        size(domain.outer_surface_normals) || error(
        "CUDA perfusion outer surface point/normal counts differ")
    obstacle_count = length(obstacles.radii_cm)
    size(obstacles.starts_cm) == (obstacle_count, 3) &&
        size(obstacles.stops_cm) == (obstacle_count, 3) || error(
        "CUDA perfusion obstacle arrays are inconsistent")
    candidate_count == 0 && return (
        arterial_points_cm=zeros(Float64, 0, 3),
        venous_points_cm=zeros(Float64, 0, 3),
        feasible=falses(0), orientation_indices=Int32[],
        requires_cpu_recheck=falses(0),
        surface_ambiguous_candidates=0,
        conservative_prefix_candidates=0,
        backend=:cuda_resident_perfusion_bed_planner)

    outer_grid = VascularTreeSim._flatten_point_grid(
        domain.outer_query_grid,
        size(domain.outer_surface_points, 1))
    has_cavity = !isempty(domain.cavity_surface_points)
    cavity_points_cm = if has_cavity
        reduce(vcat, domain.cavity_surface_points)
    else
        zeros(Float64, 1, 3)
    end
    cavity_grid = if has_cavity
        VascularTreeSim._flatten_point_grid(
            VascularTreeSim._exact_site_grid(cavity_points_cm),
            size(cavity_points_cm, 1))
    else
        VascularTreeSim.FlatPointCloudGrid(
            1.0, (0.0, 0.0, 0.0), (Int32(1), Int32(1), Int32(1)),
            Int32[0, 1], Int32[1])
    end
    dims = size(domain.mask)
    all(dimension -> dimension <= typemax(Int32), dims) || error(
        "CUDA perfusion voxel dimension exceeds Int32")
    length(domain.mask) <= typemax(Int32) || error(
        "CUDA perfusion voxel mask exceeds Int32 indexing")

    d_center_x = CuArray(@view centers_cm[:, 1])
    d_center_y = CuArray(@view centers_cm[:, 2])
    d_center_z = CuArray(@view centers_cm[:, 3])
    d_outer_x = CuArray(@view domain.outer_surface_points[:, 1])
    d_outer_y = CuArray(@view domain.outer_surface_points[:, 2])
    d_outer_z = CuArray(@view domain.outer_surface_points[:, 3])
    d_outer_normal_x = CuArray(@view domain.outer_surface_normals[:, 1])
    d_outer_normal_y = CuArray(@view domain.outer_surface_normals[:, 2])
    d_outer_normal_z = CuArray(@view domain.outer_surface_normals[:, 3])
    d_outer_offsets = CuArray(outer_grid.cell_offsets)
    d_outer_indices = CuArray(outer_grid.point_indices)
    d_cavity_x = CuArray(@view cavity_points_cm[:, 1])
    d_cavity_y = CuArray(@view cavity_points_cm[:, 2])
    d_cavity_z = CuArray(@view cavity_points_cm[:, 3])
    d_cavity_offsets = CuArray(cavity_grid.cell_offsets)
    d_cavity_indices = CuArray(cavity_grid.point_indices)
    d_mask = CuArray(UInt8.(vec(domain.mask)))

    d_outer_owner = CUDA.zeros(Int32, candidate_count)
    d_outer_distance2 = CUDA.fill(Inf, candidate_count)
    d_outer_ambiguous = CUDA.zeros(UInt8, candidate_count)
    d_cavity_owner = CUDA.zeros(Int32, candidate_count)
    d_cavity_distance2 = CUDA.fill(Inf, candidate_count)
    d_cavity_ambiguous = CUDA.zeros(UInt8, candidate_count)
    d_active = CUDA.zeros(UInt8, candidate_count)
    d_requires_cpu_recheck = CUDA.zeros(UInt8, candidate_count)
    d_prefix_ambiguous = CUDA.zeros(UInt8, candidate_count)
    d_feasible = CUDA.zeros(UInt8, candidate_count)
    d_orientation_indices = CUDA.fill(Int32(-1), candidate_count)
    d_domain_status = CUDA.zeros(UInt8, candidate_count)
    d_output_ax = CUDA.zeros(Float64, candidate_count)
    d_output_ay = CUDA.zeros(Float64, candidate_count)
    d_output_az = CUDA.zeros(Float64, candidate_count)
    d_output_vx = CUDA.zeros(Float64, candidate_count)
    d_output_vy = CUDA.zeros(Float64, candidate_count)
    d_output_vz = CUDA.zeros(Float64, candidate_count)

    allocations = Any[
        d_center_x, d_center_y, d_center_z,
        d_outer_x, d_outer_y, d_outer_z,
        d_outer_normal_x, d_outer_normal_y, d_outer_normal_z,
        d_outer_offsets, d_outer_indices,
        d_cavity_x, d_cavity_y, d_cavity_z,
        d_cavity_offsets, d_cavity_indices, d_mask,
        d_outer_owner, d_outer_distance2, d_outer_ambiguous,
        d_cavity_owner, d_cavity_distance2, d_cavity_ambiguous,
        d_active, d_requires_cpu_recheck, d_prefix_ambiguous,
        d_feasible, d_orientation_indices, d_domain_status,
        d_output_ax, d_output_ay, d_output_az,
        d_output_vx, d_output_vy, d_output_vz]
    obstacle_state = nothing
    local_query_allocations = Any[]
    try
        threads, blocks = _launch_config(candidate_count)
        @cuda threads=threads blocks=blocks _kernel_nearest_site_partition!(
            d_outer_owner, d_outer_distance2, d_outer_ambiguous,
            d_center_x, d_center_y, d_center_z,
            d_outer_x, d_outer_y, d_outer_z,
            d_outer_offsets, d_outer_indices,
            outer_grid.origin[1], outer_grid.origin[2], outer_grid.origin[3],
            outer_grid.cell_size, outer_grid.dims[1],
            outer_grid.dims[2], outer_grid.dims[3],
            surface_absolute_guard2, surface_relative_guard)
        if has_cavity
            @cuda threads=threads blocks=blocks _kernel_nearest_site_partition!(
                d_cavity_owner, d_cavity_distance2, d_cavity_ambiguous,
                d_center_x, d_center_y, d_center_z,
                d_cavity_x, d_cavity_y, d_cavity_z,
                d_cavity_offsets, d_cavity_indices,
                cavity_grid.origin[1], cavity_grid.origin[2],
                cavity_grid.origin[3], cavity_grid.cell_size,
                cavity_grid.dims[1], cavity_grid.dims[2],
                cavity_grid.dims[3], surface_absolute_guard2,
                surface_relative_guard)
        end
        @cuda threads=threads blocks=blocks _kernel_init_perfusion_candidates!(
            d_active, d_requires_cpu_recheck, d_prefix_ambiguous,
            d_outer_ambiguous, d_cavity_ambiguous,
            d_outer_owner, d_cavity_owner, has_cavity)

        query_count = Base.checked_mul(candidate_count, 2)
        query_arrays = nothing
        d_collision_status = nothing
        d_candidate_pairs = nothing
        if obstacle_count > 0
            obstacle_state =
                VascularTreeSim._gpu_init_growth_collision_state(
                    @view(obstacles.starts_cm[:, 1]),
                    @view(obstacles.starts_cm[:, 2]),
                    @view(obstacles.starts_cm[:, 3]),
                    @view(obstacles.stops_cm[:, 1]),
                    @view(obstacles.stops_cm[:, 2]),
                    @view(obstacles.stops_cm[:, 3]),
                    obstacles.radii_cm)
            _resize_growth_query_buffers!(obstacle_state, query_count)
            query_arrays = (
                obstacle_state.d_query_ax, obstacle_state.d_query_ay,
                obstacle_state.d_query_az, obstacle_state.d_query_bx,
                obstacle_state.d_query_by, obstacle_state.d_query_bz,
                obstacle_state.d_query_radius_cm)
            d_collision_status = obstacle_state.d_query_result
            d_candidate_pairs = obstacle_state.d_query_candidate_pairs
        else
            query_arrays = ntuple(_ -> CUDA.zeros(Float64, query_count), 7)
            d_collision_status = CUDA.zeros(UInt8, query_count)
            d_candidate_pairs = CUDA.zeros(Int64, query_count)
            append!(local_query_allocations, query_arrays)
            push!(local_query_allocations,
                d_collision_status, d_candidate_pairs)
        end

        # Most myocardial centers accept the symmetry-preserving zero-angle
        # orientation. A conservative failure cannot be skipped in favor of a
        # later angle without changing serial semantics, so that rare row is
        # sent immediately to the exact CPU angular search.
        cosine = cos(0.0)
        sine = sin(0.0)
        @cuda threads=threads blocks=blocks _kernel_generate_perfusion_orientation!(
            query_arrays...,
            d_center_x, d_center_y, d_center_z,
            d_outer_x, d_outer_y, d_outer_z,
            d_outer_normal_x, d_outer_normal_y, d_outer_normal_z,
            d_cavity_x, d_cavity_y, d_cavity_z,
            d_outer_owner, d_cavity_owner, d_active,
            has_cavity, separation_cm,
            arterial_terminal_radius_cm, venous_terminal_radius_cm,
            cosine, sine, Int32(candidate_count))
        arterial_range = 1:candidate_count
        venous_range = (candidate_count + 1):query_count
        @cuda threads=threads blocks=blocks _kernel_voxel_domain_supercover!(
            d_domain_status, d_mask,
            @view(query_arrays[1][arterial_range]),
            @view(query_arrays[2][arterial_range]),
            @view(query_arrays[3][arterial_range]),
            @view(query_arrays[1][venous_range]),
            @view(query_arrays[2][venous_range]),
            @view(query_arrays[3][venous_range]),
            domain.origin_cm[1], domain.origin_cm[2],
            domain.origin_cm[3], domain.spacing_cm[1],
            domain.spacing_cm[2], domain.spacing_cm[3],
            Int32(dims[1]), Int32(dims[2]), Int32(dims[3]))
        fill!(@view(d_collision_status[1:query_count]), UInt8(0))
        fill!(@view(d_candidate_pairs[1:query_count]), Int64(0))
        if obstacle_count > 0
            threshold_scale = (1.0 - collision_relative_tolerance) *
                (1.0 + collision_relative_inflation)
            @cuda threads=CUDA_BLOCK_SIZE blocks=query_count _kernel_growth_queries_grid_maybe_collide_nonlocal!(
                d_collision_status, d_candidate_pairs,
                query_arrays...,
                obstacle_state.d_ax, obstacle_state.d_ay,
                obstacle_state.d_az, obstacle_state.d_bx,
                obstacle_state.d_by, obstacle_state.d_bz,
                obstacle_state.d_radius_cm, obstacle_state.d_excluded,
                obstacle_state.d_grid_cell_head,
                obstacle_state.d_grid_entry_segment,
                obstacle_state.d_grid_entry_next,
                obstacle_state.grid_cell_size_cm,
                obstacle_state.grid_origin_cm[1],
                obstacle_state.grid_origin_cm[2],
                obstacle_state.grid_origin_cm[3],
                obstacle_state.grid_dims[1],
                obstacle_state.grid_dims[2],
                obstacle_state.grid_dims[3],
                obstacle_state.maximum_radius_cm,
                threshold_scale, collision_absolute_inflation_cm,
                Int32(query_count))
        end
        @cuda threads=threads blocks=blocks _kernel_select_perfusion_orientation!(
            d_output_ax, d_output_ay, d_output_az,
            d_output_vx, d_output_vy, d_output_vz,
            d_feasible, d_orientation_indices,
            d_active, d_requires_cpu_recheck, d_prefix_ambiguous,
            d_domain_status, d_collision_status,
            query_arrays[1], query_arrays[2], query_arrays[3],
            Int32(0), Int32(candidate_count))
        @cuda threads=threads blocks=blocks _kernel_finalize_perfusion_candidates!(
            d_active, d_requires_cpu_recheck, d_prefix_ambiguous)
        CUDA.synchronize()

        feasible_bytes = Array(d_feasible)
        recheck_bytes = Array(d_requires_cpu_recheck)
        outer_ambiguous = Array(d_outer_ambiguous)
        cavity_ambiguous = Array(d_cavity_ambiguous)
        prefix_ambiguous = Array(d_prefix_ambiguous)
        return (
            arterial_points_cm=hcat(
                Array(d_output_ax), Array(d_output_ay), Array(d_output_az)),
            venous_points_cm=hcat(
                Array(d_output_vx), Array(d_output_vy), Array(d_output_vz)),
            feasible=BitVector(feasible_bytes .!= UInt8(0)),
            orientation_indices=Array(d_orientation_indices),
            requires_cpu_recheck=BitVector(
                recheck_bytes .!= UInt8(0)),
            surface_ambiguous_candidates=count(candidate ->
                outer_ambiguous[candidate] != UInt8(0) ||
                (has_cavity &&
                 cavity_ambiguous[candidate] != UInt8(0)),
                1:candidate_count),
            conservative_prefix_candidates=count(
                !=(UInt8(0)), prefix_ambiguous),
            backend=:cuda_resident_surface_domain_capsule_bed_planner,
        )
    finally
        foreach(CUDA.unsafe_free!, local_query_allocations)
        obstacle_state === nothing ||
            VascularTreeSim._gpu_free_growth_collision_state!(
                obstacle_state)
        foreach(CUDA.unsafe_free!, allocations)
    end
end

function VascularTreeSim._gpu_nonincident_segment_conflict_pairs(
        starts_cm::Matrix{Float64}, stops_cm::Matrix{Float64},
        radii_cm::Vector{Float64},
        start_vertices::Vector{Int32}, end_vertices::Vector{Int32},
        grid_origin_cm::SVector{3, Float64},
        grid_dims::NTuple{3, Int32}, grid_cell_size_cm::Float64;
        relative_tolerance::Float64=1.0e-9,
        absolute_inflation_cm::Float64=128eps(Float64),
        maximum_grid_entries::Int64=200_000_000,
        maximum_positive_pairs::Int64=100_000_000)
    segment_count = size(starts_cm, 1)
    size(starts_cm, 2) == 3 && size(stops_cm) == size(starts_cm) ||
        error("CUDA capsule coordinates must be N by 3")
    length(radii_cm) == segment_count &&
        length(start_vertices) == segment_count &&
        length(end_vertices) == segment_count || error(
        "CUDA capsule geometry/topology arrays must have equal length")
    segment_count <= typemax(Int32) || error(
        "CUDA capsule segment count exceeds Int32")
    all(>(Int32(0)), grid_dims) || error(
        "CUDA capsule grid dimensions must be positive")
    cell_count = prod(Int64.(grid_dims))
    cell_count <= typemax(Int32) || error(
        "CUDA capsule grid exceeds Int32 cell indexing")
    isfinite(grid_cell_size_cm) && grid_cell_size_cm > 0.0 || error(
        "CUDA capsule grid cell size must be finite and positive")
    segment_count == 0 && return (
        pair_first=Int32[], pair_second=Int32[], grid_entries=Int64(0),
        backend=:cuda_device_built_sparse_capsule_grid_cpu_exact_positive)

    host_columns = (
        @view(starts_cm[:, 1]), @view(starts_cm[:, 2]),
        @view(starts_cm[:, 3]), @view(stops_cm[:, 1]),
        @view(stops_cm[:, 2]), @view(stops_cm[:, 3]))
    device_columns = map(CuArray, host_columns)
    d_radii = CuArray(radii_cm)
    d_start_vertices = CuArray(start_vertices)
    d_end_vertices = CuArray(end_vertices)
    ranges = ntuple(_ -> CUDA.zeros(Int32, segment_count), 6)
    d_entry_counts = CUDA.zeros(Int64, segment_count)
    allocations = Any[
        device_columns..., d_radii, d_start_vertices, d_end_vertices,
        ranges..., d_entry_counts]
    try
        threads, blocks = _launch_config(segment_count)
        @cuda threads=threads blocks=blocks _kernel_capsule_grid_ranges_counts!(
            ranges..., d_entry_counts, device_columns..., d_radii,
            grid_origin_cm[1], grid_origin_cm[2], grid_origin_cm[3],
            grid_cell_size_cm, grid_dims...,
            absolute_inflation_cm)
        d_entry_prefix = accumulate(+, d_entry_counts)
        push!(allocations, d_entry_prefix)
        CUDA.synchronize()
        grid_entries = only(Array(@view d_entry_prefix[end:end]))
        grid_entries >= segment_count || error(
            "CUDA capsule grid entry count is smaller than segment count")
        grid_entries <= maximum_grid_entries || error(
            "CUDA capsule grid requires $(grid_entries) entries, exceeding " *
            "the declared limit $(maximum_grid_entries)")

        d_keys = CUDA.zeros(UInt64, grid_entries)
        push!(allocations, d_keys)
        @cuda threads=threads blocks=blocks _kernel_scatter_capsule_grid_keys!(
            d_keys, d_entry_prefix, ranges..., grid_dims[1], grid_dims[2])
        sort!(d_keys; alg=CUDA.QuickSort)
        d_cell_start = CUDA.zeros(Int64, cell_count)
        d_cell_stop = CUDA.zeros(Int64, cell_count)
        push!(allocations, d_cell_start, d_cell_stop)
        entry_threads, entry_blocks = _launch_config(Int(grid_entries))
        @cuda threads=entry_threads blocks=entry_blocks _kernel_capsule_cell_spans!(
            d_cell_start, d_cell_stop, d_keys)

        d_conflict_counts = CUDA.zeros(Int64, cell_count)
        push!(allocations, d_conflict_counts)
        threshold_scale = (1.0 - relative_tolerance) *
            (1.0 + 64eps(Float64))
        @cuda threads=CUDA_BLOCK_SIZE blocks=Int(cell_count) _kernel_capsule_conflict_counts!(
            d_conflict_counts, d_cell_start, d_cell_stop, d_keys,
            ranges[1], ranges[2], ranges[3],
            device_columns..., d_radii,
            d_start_vertices, d_end_vertices,
            grid_dims[1], grid_dims[2],
            threshold_scale, absolute_inflation_cm)
        d_conflict_prefix = accumulate(+, d_conflict_counts)
        push!(allocations, d_conflict_prefix)
        CUDA.synchronize()
        positive_pairs = only(Array(@view d_conflict_prefix[end:end]))
        positive_pairs <= maximum_positive_pairs || error(
            "CUDA capsule screen found $(positive_pairs) conservative " *
            "positive pairs, exceeding the declared limit " *
            "$(maximum_positive_pairs)")
        positive_pairs == 0 && return (
            pair_first=Int32[], pair_second=Int32[],
            grid_entries=Int64(grid_entries),
            backend=:cuda_device_built_sparse_capsule_grid_cpu_exact_positive)

        d_pair_first = CUDA.zeros(Int32, positive_pairs)
        d_pair_second = CUDA.zeros(Int32, positive_pairs)
        d_cell_write_counts = CUDA.zeros(Int64, cell_count)
        push!(allocations,
            d_pair_first, d_pair_second, d_cell_write_counts)
        @cuda threads=CUDA_BLOCK_SIZE blocks=Int(cell_count) _kernel_capsule_conflict_pairs!(
            d_pair_first, d_pair_second, d_cell_write_counts,
            d_conflict_prefix, d_cell_start, d_cell_stop, d_keys,
            ranges[1], ranges[2], ranges[3],
            device_columns..., d_radii,
            d_start_vertices, d_end_vertices,
            grid_dims[1], grid_dims[2],
            threshold_scale, absolute_inflation_cm)
        CUDA.synchronize()
        written_pairs = sum(Array(d_cell_write_counts); init=Int64(0))
        written_pairs == positive_pairs || error(
            "CUDA capsule pair count/fill passes disagree: counted " *
            "$(positive_pairs), wrote $(written_pairs)")
        return (
            pair_first=Array(d_pair_first),
            pair_second=Array(d_pair_second),
            grid_entries=Int64(grid_entries),
            backend=:cuda_device_built_sparse_capsule_grid_cpu_exact_positive,
        )
    finally
        for allocation in reverse(allocations)
            CUDA.unsafe_free!(allocation)
        end
    end
end

function VascularTreeSim._gpu_bipartite_nonincident_segment_conflict_pairs(
        candidate_starts_cm::Matrix{Float64},
        candidate_stops_cm::Matrix{Float64},
        candidate_radii_cm::Vector{Float64},
        candidate_start_vertices::Vector{Int32},
        candidate_end_vertices::Vector{Int32},
        obstacle_starts_cm::Matrix{Float64},
        obstacle_stops_cm::Matrix{Float64},
        obstacle_radii_cm::Vector{Float64},
        obstacle_start_vertices::Vector{Int32},
        obstacle_end_vertices::Vector{Int32},
        grid_origin_cm::SVector{3, Float64},
        grid_dims::NTuple{3, Int32}, grid_cell_size_cm::Float64;
        relative_tolerance::Float64=1.0e-9,
        absolute_inflation_cm::Float64=128eps(Float64),
        maximum_grid_entries::Int64=200_000_000,
        maximum_positive_pairs::Int64=100_000_000)
    candidate_count = size(candidate_starts_cm, 1)
    obstacle_count = size(obstacle_starts_cm, 1)
    segment_count = candidate_count + obstacle_count
    candidate_count >= 1 && obstacle_count >= 1 || error(
        "CUDA bipartite capsule screen requires both partitions")
    size(candidate_starts_cm, 2) == 3 &&
        size(candidate_stops_cm) == size(candidate_starts_cm) &&
        size(obstacle_starts_cm, 2) == 3 &&
        size(obstacle_stops_cm) == size(obstacle_starts_cm) || error(
        "CUDA bipartite capsule coordinates must be N by 3")
    length(candidate_radii_cm) == candidate_count &&
        length(candidate_start_vertices) == candidate_count &&
        length(candidate_end_vertices) == candidate_count &&
        length(obstacle_radii_cm) == obstacle_count &&
        length(obstacle_start_vertices) == obstacle_count &&
        length(obstacle_end_vertices) == obstacle_count || error(
        "CUDA bipartite capsule arrays must have equal partition lengths")
    segment_count <= typemax(Int32) || error(
        "CUDA bipartite capsule segment count exceeds Int32")
    all(>(Int32(0)), grid_dims) || error(
        "CUDA bipartite capsule grid dimensions must be positive")
    cell_count = prod(Int64.(grid_dims))
    cell_count <= typemax(Int32) || error(
        "CUDA bipartite capsule grid exceeds Int32 cell indexing")
    isfinite(grid_cell_size_cm) && grid_cell_size_cm > 0.0 || error(
        "CUDA bipartite capsule cell size must be finite and positive")

    host_columns = ntuple(6) do column
        axis = mod1(column, 3)
        candidate_matrix = column <= 3 ?
            candidate_starts_cm : candidate_stops_cm
        obstacle_matrix = column <= 3 ?
            obstacle_starts_cm : obstacle_stops_cm
        vcat(@view(candidate_matrix[:, axis]),
            @view(obstacle_matrix[:, axis]))
    end
    radii_cm = vcat(candidate_radii_cm, obstacle_radii_cm)
    start_vertices = vcat(
        candidate_start_vertices, obstacle_start_vertices)
    end_vertices = vcat(candidate_end_vertices, obstacle_end_vertices)
    device_columns = map(CuArray, host_columns)
    d_radii = CuArray(radii_cm)
    d_start_vertices = CuArray(start_vertices)
    d_end_vertices = CuArray(end_vertices)
    ranges = ntuple(_ -> CUDA.zeros(Int32, segment_count), 6)
    d_entry_counts = CUDA.zeros(Int64, segment_count)
    allocations = Any[
        device_columns..., d_radii, d_start_vertices, d_end_vertices,
        ranges..., d_entry_counts]
    try
        threads, blocks = _launch_config(segment_count)
        @cuda threads=threads blocks=blocks _kernel_capsule_grid_ranges_counts!(
            ranges..., d_entry_counts, device_columns..., d_radii,
            grid_origin_cm[1], grid_origin_cm[2], grid_origin_cm[3],
            grid_cell_size_cm, grid_dims...,
            absolute_inflation_cm)
        d_entry_prefix = accumulate(+, d_entry_counts)
        push!(allocations, d_entry_prefix)
        CUDA.synchronize()
        grid_entries = only(Array(@view d_entry_prefix[end:end]))
        grid_entries >= segment_count || error(
            "CUDA bipartite capsule grid entry count is too small")
        grid_entries <= maximum_grid_entries || error(
            "CUDA bipartite capsule grid requires $(grid_entries) entries, " *
            "exceeding the declared limit $(maximum_grid_entries)")

        d_keys = CUDA.zeros(UInt64, grid_entries)
        push!(allocations, d_keys)
        @cuda threads=threads blocks=blocks _kernel_scatter_capsule_grid_keys!(
            d_keys, d_entry_prefix, ranges..., grid_dims[1], grid_dims[2])
        sort!(d_keys; alg=CUDA.QuickSort)
        d_candidate_start = CUDA.zeros(Int64, cell_count)
        d_candidate_stop = CUDA.zeros(Int64, cell_count)
        d_obstacle_start = CUDA.zeros(Int64, cell_count)
        d_obstacle_stop = CUDA.zeros(Int64, cell_count)
        push!(allocations, d_candidate_start, d_candidate_stop,
            d_obstacle_start, d_obstacle_stop)
        entry_threads, entry_blocks = _launch_config(Int(grid_entries))
        @cuda threads=entry_threads blocks=entry_blocks _kernel_capsule_bipartite_cell_spans!(
            d_candidate_start, d_candidate_stop,
            d_obstacle_start, d_obstacle_stop,
            d_keys, Int32(candidate_count))

        d_conflict_counts = CUDA.zeros(Int64, cell_count)
        push!(allocations, d_conflict_counts)
        threshold_scale = (1.0 - relative_tolerance) *
            (1.0 + 64eps(Float64))
        @cuda threads=CUDA_BLOCK_SIZE blocks=Int(cell_count) _kernel_capsule_bipartite_conflict_counts!(
            d_conflict_counts,
            d_candidate_start, d_candidate_stop,
            d_obstacle_start, d_obstacle_stop,
            d_keys, ranges[1], ranges[2], ranges[3],
            device_columns..., d_radii,
            d_start_vertices, d_end_vertices,
            grid_dims[1], grid_dims[2],
            threshold_scale, absolute_inflation_cm)
        d_conflict_prefix = accumulate(+, d_conflict_counts)
        push!(allocations, d_conflict_prefix)
        CUDA.synchronize()
        positive_pairs = only(Array(@view d_conflict_prefix[end:end]))
        positive_pairs <= maximum_positive_pairs || error(
            "CUDA bipartite capsule screen found $(positive_pairs) " *
            "positive pairs, exceeding $(maximum_positive_pairs)")
        positive_pairs == 0 && return (
            pair_candidate=Int32[], pair_obstacle=Int32[],
            grid_entries=Int64(grid_entries),
            backend=:cuda_device_built_bipartite_capsule_grid_cpu_exact_positive)

        d_pair_candidate = CUDA.zeros(Int32, positive_pairs)
        d_pair_obstacle = CUDA.zeros(Int32, positive_pairs)
        d_cell_write_counts = CUDA.zeros(Int64, cell_count)
        push!(allocations,
            d_pair_candidate, d_pair_obstacle, d_cell_write_counts)
        @cuda threads=CUDA_BLOCK_SIZE blocks=Int(cell_count) _kernel_capsule_bipartite_conflict_pairs!(
            d_pair_candidate, d_pair_obstacle, d_cell_write_counts,
            d_conflict_prefix,
            d_candidate_start, d_candidate_stop,
            d_obstacle_start, d_obstacle_stop,
            d_keys, ranges[1], ranges[2], ranges[3],
            device_columns..., d_radii,
            d_start_vertices, d_end_vertices,
            Int32(candidate_count), grid_dims[1], grid_dims[2],
            threshold_scale, absolute_inflation_cm)
        CUDA.synchronize()
        written_pairs = sum(Array(d_cell_write_counts); init=Int64(0))
        written_pairs == positive_pairs || error(
            "CUDA bipartite capsule count/fill passes disagree: counted " *
            "$(positive_pairs), wrote $(written_pairs)")
        return (
            pair_candidate=Array(d_pair_candidate),
            pair_obstacle=Array(d_pair_obstacle),
            grid_entries=Int64(grid_entries),
            backend=:cuda_device_built_bipartite_capsule_grid_cpu_exact_positive,
        )
    finally
        for allocation in reverse(allocations)
            CUDA.unsafe_free!(allocation)
        end
    end
end


function VascularTreeSim._gpu_complete_bcc_farthest_points(
        candidate_points_cm::Matrix{Float64},
        initial_nearest_distance2::Vector{Float64},
        selection_count::Int)
    candidate_count = size(candidate_points_cm, 1)
    size(candidate_points_cm, 2) == 3 || error(
        "CUDA BCC completion candidates must be N by 3")
    length(initial_nearest_distance2) == candidate_count || error(
        "CUDA BCC completion scores have the wrong length")
    0 <= selection_count <= candidate_count || error(
        "CUDA BCC completion selection count is invalid")
    all(isfinite, candidate_points_cm) &&
        all(isfinite, initial_nearest_distance2) &&
        all(>=(0.0), initial_nearest_distance2) || error(
        "CUDA BCC completion inputs must be finite and nonnegative")
    selection_count == 0 && return (
        selected_indices=Int[], insertion_distance2=Float64[],
        backend=:cuda_float64_deterministic_farthest_point)

    d_columns = ntuple(axis -> CuArray(@view candidate_points_cm[:, axis]), 3)
    d_scores = CuArray(initial_nearest_distance2)
    selected_indices = Vector{Int}(undef, selection_count)
    insertion_distance2 = Vector{Float64}(undef, selection_count)
    try
        threads, blocks = _launch_config(candidate_count)
        for selection in 1:selection_count
            best_distance2, selected = findmax(d_scores)
            selected_index = selected isa CartesianIndex ? selected[1] : Int(selected)
            isfinite(best_distance2) && best_distance2 > 0.0 || error(
                "CUDA BCC farthest completion exhausted distinct candidates")
            selected_indices[selection] = selected_index
            insertion_distance2[selection] = best_distance2
            @cuda threads=threads blocks=blocks _kernel_update_bcc_farthest_scores!(
                d_scores, d_columns...,
                candidate_points_cm[selected_index, 1],
                candidate_points_cm[selected_index, 2],
                candidate_points_cm[selected_index, 3])
        end
        CUDA.synchronize()
        return (
            selected_indices=selected_indices,
            insertion_distance2=insertion_distance2,
            backend=:cuda_float64_deterministic_farthest_point,
        )
    finally
        foreach(CUDA.unsafe_free!, d_columns)
        CUDA.unsafe_free!(d_scores)
    end
end

function VascularTreeSim._gpu_complete_bcc_from_foreground(
        domain::VascularTreeSim.VoxelShellDomain,
        foreground_linear::Vector{UInt32},
        lattice_spacing_cm::Float64, max_ring::Int,
        selection_count::Int)
    candidate_count = length(foreground_linear)
    candidate_count >= 1 || error(
        "CUDA resident BCC completion requires foreground voxels")
    0 <= selection_count <= candidate_count || error(
        "CUDA resident BCC completion selection count is invalid")
    isfinite(lattice_spacing_cm) && lattice_spacing_cm > 0.0 || error(
        "CUDA resident BCC lattice spacing must be finite and positive")
    0 <= max_ring <= typemax(Int32) || error(
        "CUDA resident BCC maximum ring exceeds Int32")
    candidate_count <= typemax(Int32) || error(
        "CUDA resident BCC foreground count exceeds Int32")
    issorted(foreground_linear) || error(
        "CUDA resident BCC foreground indices must be sorted")
    dims = size(domain.mask)
    all(dimension -> 1 <= dimension <= typemax(Int32), dims) || error(
        "CUDA resident BCC mask dimension exceeds Int32")
    length(domain.mask) <= typemax(Int32) || error(
        "CUDA resident BCC mask exceeds Int32 linear indexing")
    maximum(foreground_linear) <= length(domain.mask) || error(
        "CUDA resident BCC foreground index exceeds its mask")
    selection_count == 0 && return (
        selected_indices=Int[], insertion_distance2=Float64[],
        backend=:cuda_resident_compact_foreground_bcc)

    anchor = domain.origin_cm + 0.5 .* domain.spacing_cm
    host_centers = ntuple(axis -> [
        domain.origin_cm[axis] +
            (index - 0.5) * domain.spacing_cm[axis]
        for index in 1:dims[axis]], 3)
    d_mask = CuArray(UInt8.(vec(domain.mask)))
    d_foreground = CuArray(foreground_linear)
    d_centers = map(CuArray, host_centers)
    d_scores = CUDA.fill(Inf, candidate_count)
    selected_indices = Vector{Int}(undef, selection_count)
    insertion_distance2 = Vector{Float64}(undef, selection_count)
    try
        threads, blocks = _launch_config(candidate_count)
        @cuda threads=threads blocks=blocks _kernel_score_bcc_completion_foreground!(
            d_scores, d_mask, d_foreground, d_centers...,
            domain.origin_cm[1], domain.origin_cm[2], domain.origin_cm[3],
            domain.spacing_cm[1], domain.spacing_cm[2],
            domain.spacing_cm[3],
            anchor[1], anchor[2], anchor[3], lattice_spacing_cm,
            Int32(max_ring), Int32(dims[1]), Int32(dims[2]),
            Int32(dims[3]))
        CUDA.synchronize()
        all(isfinite, d_scores) && minimum(d_scores) >= 0.0 || error(
            "CUDA resident BCC initial score field is invalid")
        for selection in 1:selection_count
            best_distance2, selected = findmax(d_scores)
            selected_index = selected isa CartesianIndex ?
                selected[1] : Int(selected)
            isfinite(best_distance2) && best_distance2 > 0.0 || error(
                "CUDA resident BCC completion exhausted distinct candidates")
            selected_indices[selection] = selected_index
            insertion_distance2[selection] = best_distance2
            linear0 = Int(foreground_linear[selected_index]) - 1
            selected_i = Int32((linear0 % dims[1]) + 1)
            selected_j = Int32((div(linear0, dims[1]) % dims[2]) + 1)
            selected_k = Int32(div(linear0, dims[1] * dims[2]) + 1)
            @cuda threads=threads blocks=blocks _kernel_update_bcc_farthest_foreground!(
                d_scores, d_foreground, d_centers...,
                Int32(dims[1]), Int32(dims[2]),
                selected_i, selected_j, selected_k)
        end
        CUDA.synchronize()
        return (
            selected_indices=selected_indices,
            insertion_distance2=insertion_distance2,
            backend=:cuda_resident_compact_foreground_bcc,
        )
    finally
        CUDA.unsafe_free!(d_scores)
        foreach(CUDA.unsafe_free!, d_centers)
        CUDA.unsafe_free!(d_foreground)
        CUDA.unsafe_free!(d_mask)
    end
end

function VascularTreeSim._gpu_score_bcc_completion_candidates(
        domain::VascularTreeSim.VoxelShellDomain,
        candidate_points_cm::Matrix{Float64},
        lattice_spacing_cm::Float64,
        max_ring::Int)
    candidate_count = size(candidate_points_cm, 1)
    size(candidate_points_cm, 2) == 3 || error(
        "CUDA BCC candidates must be N by 3")
    candidate_count > 0 || error(
        "CUDA BCC candidate scoring requires at least one point")
    lattice_spacing_cm > 0.0 && isfinite(lattice_spacing_cm) || error(
        "CUDA BCC lattice spacing must be finite and positive")
    0 <= max_ring <= typemax(Int32) || error(
        "CUDA BCC maximum ring exceeds Int32")
    dims = size(domain.mask)
    all(dimension -> dimension <= typemax(Int32), dims) || error(
        "CUDA BCC mask dimension exceeds Int32")
    length(domain.mask) <= typemax(Int32) || error(
        "CUDA BCC mask exceeds Int32 linear indexing")
    anchor = domain.origin_cm + 0.5 .* domain.spacing_cm
    d_mask = CuArray(UInt8.(vec(domain.mask)))
    d_columns = ntuple(axis -> CuArray(@view candidate_points_cm[:, axis]), 3)
    d_scores = CUDA.fill(Inf, candidate_count)
    try
        threads, blocks = _launch_config(candidate_count)
        @cuda threads=threads blocks=blocks _kernel_score_bcc_completion_candidates!(
            d_scores, d_mask, d_columns...,
            domain.origin_cm[1], domain.origin_cm[2], domain.origin_cm[3],
            domain.spacing_cm[1], domain.spacing_cm[2], domain.spacing_cm[3],
            anchor[1], anchor[2], anchor[3], lattice_spacing_cm,
            Int32(max_ring), Int32(dims[1]), Int32(dims[2]), Int32(dims[3]))
        CUDA.synchronize()
        scores = Array(d_scores)
        all(isfinite, scores) && all(>=(0.0), scores) || error(
            "CUDA BCC retained-lattice search failed for a candidate")
        return (
            nearest_site_distance2=scores,
            backend=:cuda_float64_expanding_bcc_ring,
        )
    finally
        CUDA.unsafe_free!(d_mask)
        foreach(CUDA.unsafe_free!, d_columns)
        CUDA.unsafe_free!(d_scores)
    end
end

function VascularTreeSim._gpu_update_nearest_point_distance2(
        query_points_cm::Matrix{Float64},
        initial_nearest_distance2::Vector{Float64},
        site_points_cm::Matrix{Float64})
    query_count = size(query_points_cm, 1)
    size(query_points_cm, 2) == 3 || error(
        "CUDA nearest-distance queries must be N by 3")
    length(initial_nearest_distance2) == query_count || error(
        "CUDA nearest-distance initial scores do not match queries")
    size(site_points_cm, 2) == 3 || error(
        "CUDA nearest-distance sites must be N by 3")
    all(isfinite, query_points_cm) && all(isfinite, site_points_cm) &&
        all(distance2 -> isfinite(distance2) && distance2 >= 0.0,
            initial_nearest_distance2) || error(
        "CUDA nearest-distance inputs must be finite and nonnegative")
    isempty(site_points_cm) && return (
        nearest_distance2=copy(initial_nearest_distance2),
        backend=:cuda_no_explicit_sites)
    d_queries = ntuple(
        axis -> CuArray(@view query_points_cm[:, axis]), 3)
    d_sites = ntuple(
        axis -> CuArray(@view site_points_cm[:, axis]), 3)
    d_scores = CuArray(initial_nearest_distance2)
    try
        threads, blocks = _launch_config(query_count)
        @cuda threads=threads blocks=blocks _kernel_update_nearest_point_distance2!(
            d_scores, d_queries..., d_sites...)
        CUDA.synchronize()
        scores = Array(d_scores)
        all(distance2 -> isfinite(distance2) && distance2 >= 0.0,
            scores) || error(
            "CUDA nearest-distance update returned invalid scores")
        return (
            nearest_distance2=scores,
            backend=:cuda_float64_bruteforce_explicit_sites,
        )
    finally
        foreach(CUDA.unsafe_free!, d_queries)
        foreach(CUDA.unsafe_free!, d_sites)
        CUDA.unsafe_free!(d_scores)
    end
end

function VascularTreeSim._gpu_init_route_field_state(
        offsets::Vector{Int32},
        neighbors::Vector{Int32},
        costs::Vector{Float64})
    node_count = length(offsets) - 1
    node_count >= 1 || error(
        "GPU route-field workspace requires a nonempty graph")
    length(neighbors) == length(costs) || error(
        "GPU route CSR neighbor/cost counts do not match")
    Int(offsets[1]) == 1 && Int(offsets[end]) == length(neighbors) + 1 ||
        error("GPU route CSR offsets are invalid")
    return GPURouteFieldState(
        CUDA.device(),
        CuArray(offsets),
        CuArray(neighbors),
        CuArray(costs),
        CUDA.ones(UInt8, length(neighbors)),
        CUDA.fill(Inf, node_count),
        CUDA.fill(Inf, node_count),
        CUDA.zeros(Int32, 1),
        CUDA.zeros(Int64, 1),
        node_count,
        length(neighbors),
        ReentrantLock())
end

function VascularTreeSim._gpu_multisource_shortest_distances!(
        state::GPURouteFieldState,
        sources::Vector{Int32};
        source_costs=nothing,
        edge_enabled=nothing)
    node_count = state.node_count
    isempty(sources) && error(
        "GPU multi-source route field requires a source")
    all(source -> 1 <= source <= node_count, sources) || error(
        "GPU route-field source is outside the graph")
    connector_costs = source_costs === nothing ?
        zeros(Float64, length(sources)) : collect(Float64, source_costs)
    length(connector_costs) == length(sources) || error(
        "GPU route-field source costs do not match sources")
    all(cost -> isfinite(cost) && cost >= 0.0, connector_costs) || error(
        "GPU route-field source costs must be finite and nonnegative")
    use_edge_mask = edge_enabled !== nothing
    use_edge_mask && length(edge_enabled) != state.edge_count && error(
        "GPU route edge mask does not match the CSR")
    lock(state.operation_lock)
    try
        return CUDA.device!(state.device) do
            fill!(state.d_distances, Inf)
            fill!(state.d_next_distances, Inf)
            fill!(state.d_relaxation_count, Int64(0))
            if use_edge_mask
                copyto!(state.d_edge_enabled, UInt8.(edge_enabled))
            end
            d_sources = CuArray(sources)
            d_source_costs = CuArray(connector_costs)
            iterations = 0
            active = true
            try
                threads, blocks = _launch_config(length(sources))
                @cuda threads=threads blocks=blocks _kernel_seed_route_sources!(
                    state.d_distances, d_sources, d_source_costs)
                while active
                    iterations += 1
                    iterations <= node_count || error(
                        "GPU route relaxation exceeded the finite Bellman-Ford " *
                        "iteration bound")
                    fill!(state.d_changed, Int32(0))
                    copyto!(state.d_next_distances, state.d_distances)
                    threads, blocks = _launch_config(node_count)
                    @cuda threads=threads blocks=blocks _kernel_relax_route_frontier!(
                        state.d_distances, state.d_next_distances,
                        state.d_offsets, state.d_neighbors, state.d_costs,
                        state.d_edge_enabled, state.d_changed,
                        state.d_relaxation_count, use_edge_mask)
                    active = Array(state.d_changed)[1] != Int32(0)
                    state.d_distances, state.d_next_distances =
                        state.d_next_distances, state.d_distances
                end
                return (
                    distances=Array(state.d_distances),
                    iterations=iterations,
                    relaxations=Int(Array(state.d_relaxation_count)[1]),
                    backend=:cuda_persistent_dense_bellman_ford,
                )
            finally
                CUDA.unsafe_free!(d_sources)
                CUDA.unsafe_free!(d_source_costs)
            end
        end
    finally
        unlock(state.operation_lock)
    end
end

function VascularTreeSim._gpu_init_voxel_route_field_state(
        active_id_by_linear::Vector{Int32},
        linear_by_active::Vector{Int32},
        dims::NTuple{3, Int})
    active_count = length(linear_by_active)
    active_count >= 1 || error(
        "GPU voxel route workspace requires a nonempty foreground")
    length(active_id_by_linear) == prod(dims) || error(
        "GPU voxel route workspace lookup does not match its dimensions")
    all(dimension -> 1 <= dimension <= typemax(Int32), dims) || error(
        "GPU voxel route workspace dimensions exceed Int32")
    active_count <= typemax(Int32) || error(
        "GPU voxel route workspace active count exceeds Int32")
    return GPUVoxelRouteFieldState(
        CUDA.device(),
        CuArray(active_id_by_linear),
        CuArray(linear_by_active),
        CUDA.fill(UInt8(1), 6active_count),
        CUDA.fill(typemax(Int32), active_count),
        CUDA.zeros(Int32, active_count),
        CUDA.zeros(Int32, 1),
        CUDA.zeros(Int32, active_count),
        CUDA.zeros(Int32, active_count),
        CUDA.zeros(Int32, 1),
        Int32.(dims),
        active_count,
        ReentrantLock())
end

function VascularTreeSim._gpu_set_voxel_route_edge_mask!(
        state::GPUVoxelRouteFieldState,
        edge_enabled::Union{Nothing, Vector{UInt8}})
    edge_enabled === nothing ||
        length(edge_enabled) == 6state.active_count || error(
        "GPU voxel route edge mask must have six entries per active voxel")
    edge_enabled === nothing ||
        all(value -> value == UInt8(0) || value == UInt8(1),
            edge_enabled) || error(
        "GPU voxel route edge mask values must be zero or one")
    lock(state.operation_lock)
    try
        CUDA.device!(state.device) do
            if edge_enabled === nothing
                fill!(state.d_edge_enabled, UInt8(1))
            else
                copyto!(state.d_edge_enabled, edge_enabled)
            end
            CUDA.synchronize()
        end
    finally
        unlock(state.operation_lock)
    end
    return state
end

function VascularTreeSim._gpu_voxel_multisource_hop_distances!(
        state::GPUVoxelRouteFieldState,
        sources::Vector{Int32})
    active_count = state.active_count
    isempty(sources) && error("GPU voxel BFS requires a source")
    all(source -> 1 <= source <= active_count, sources) || error(
        "GPU voxel BFS source is outside the foreground")
    issorted(sources) && allunique(sources) || error(
        "GPU voxel BFS sources must be sorted and unique")
    lock(state.operation_lock)
    try
        return CUDA.device!(state.device) do
            fill!(state.d_distances, typemax(Int32))
            d_sources = CuArray(sources)
            try
                source_count = length(sources)
                copyto!(state.d_frontier, 1, d_sources, 1, source_count)
                threads, blocks = _launch_config(source_count)
                @cuda threads=threads blocks=blocks _kernel_seed_voxel_sources!(
                    state.d_distances, d_sources)
                frontier_count = source_count
                maximum_frontier = frontier_count
                discovered = frontier_count
                waves = 0
                next_distance = Int32(1)
                while frontier_count > 0
                    waves += 1
                    fill!(state.d_next_count, Int32(0))
                    threads, blocks = _launch_config(frontier_count)
                    @cuda threads=threads blocks=blocks _kernel_expand_voxel_frontier!(
                        state.d_distances, state.d_next_frontier,
                        state.d_next_count, state.d_frontier,
                        Int32(frontier_count),
                        state.d_active_id_by_linear,
                        state.d_linear_by_active,
                        state.d_edge_enabled,
                        state.dims[1], state.dims[2], state.dims[3],
                        next_distance)
                    next_count = Int(only(Array(state.d_next_count)))
                    discovered += next_count
                    maximum_frontier = max(maximum_frontier, next_count)
                    state.d_frontier, state.d_next_frontier =
                        state.d_next_frontier, state.d_frontier
                    frontier_count = next_count
                    next_distance == typemax(Int32) &&
                        frontier_count > 0 && error(
                        "GPU voxel BFS exceeded Int32 hop distance")
                    next_distance += frontier_count > 0 ?
                        Int32(1) : Int32(0)
                end
                fill!(state.d_predecessors, Int32(0))
                fill!(state.d_certificate_violations, Int32(0))
                threads, blocks = _launch_config(active_count)
                @cuda threads=threads blocks=blocks _kernel_certify_voxel_predecessors!(
                        state.d_predecessors,
                        state.d_certificate_violations,
                        state.d_distances,
                        state.d_active_id_by_linear,
                        state.d_linear_by_active,
                        state.d_edge_enabled,
                        state.dims[1], state.dims[2], state.dims[3])
                CUDA.synchronize()
                certificate_violations = Int(only(Array(
                    state.d_certificate_violations)))
                return (
                    distances=Array(state.d_distances),
                    predecessors=Array(state.d_predecessors),
                    certificate_violations=certificate_violations,
                    backend=
                        :cuda_resident_compact_six_face_frontier_bfs_gpu_bellman,
                    waves=waves,
                    maximum_frontier=maximum_frontier,
                    discovered=discovered,
                )
            finally
                CUDA.unsafe_free!(d_sources)
            end
        end
    finally
        unlock(state.operation_lock)
    end
end

function VascularTreeSim._gpu_free_voxel_route_field_state!(
        state::GPUVoxelRouteFieldState)
    lock(state.operation_lock)
    try
        CUDA.device!(state.device) do
            for allocation in (
                    state.d_active_id_by_linear,
                    state.d_linear_by_active,
                    state.d_edge_enabled,
                    state.d_distances,
                    state.d_predecessors,
                    state.d_certificate_violations,
                    state.d_frontier,
                    state.d_next_frontier,
                    state.d_next_count)
                CUDA.unsafe_free!(allocation)
            end
        end
    finally
        unlock(state.operation_lock)
    end
    return nothing
end

function VascularTreeSim._gpu_voxel_multisource_hop_distances(
        active_id_by_linear::Vector{Int32},
        linear_by_active::Vector{Int32},
        dims::NTuple{3, Int},
        sources::Vector{Int32};
        edge_enabled::Union{Nothing, Vector{UInt8}}=nothing)
    state = VascularTreeSim._gpu_init_voxel_route_field_state(
        active_id_by_linear, linear_by_active, dims)
    try
        VascularTreeSim._gpu_set_voxel_route_edge_mask!(
            state, edge_enabled)
        return VascularTreeSim._gpu_voxel_multisource_hop_distances!(
            state, sources)
    finally
        VascularTreeSim._gpu_free_voxel_route_field_state!(state)
    end
end

function VascularTreeSim._gpu_free_route_field_state!(
        state::GPURouteFieldState)
    lock(state.operation_lock)
    try
        CUDA.device!(state.device) do
            for allocation in (
                    state.d_offsets, state.d_neighbors, state.d_costs,
                    state.d_edge_enabled, state.d_distances,
                    state.d_next_distances, state.d_changed,
                    state.d_relaxation_count)
                CUDA.unsafe_free!(allocation)
            end
        end
    finally
        unlock(state.operation_lock)
    end
    return nothing
end

function VascularTreeSim._gpu_multisource_shortest_distances(
        offsets::Vector{Int32},
        neighbors::Vector{Int32},
        costs::Vector{Float64},
        sources::Vector{Int32};
        source_costs=nothing,
        edge_enabled=nothing)
    state = VascularTreeSim._gpu_init_route_field_state(
        offsets, neighbors, costs)
    try
        return VascularTreeSim._gpu_multisource_shortest_distances!(
            state, sources;
            source_costs=source_costs,
            edge_enabled=edge_enabled)
    finally
        VascularTreeSim._gpu_free_route_field_state!(state)
    end
end

function _growth_collision_capacity(segment_count::Int)
    segment_count >= 0 || error("growth collision segment count must be nonnegative")
    segment_count <= typemax(Int32) || error(
        "CUDA growth collision state supports at most $(typemax(Int32)) segments")
    target = max(segment_count, 1)
    capacity = 1
    while capacity < target
        capacity <= typemax(Int32) >>> 1 || error(
            "CUDA growth collision capacity overflow for $(segment_count) segments")
        capacity <<= 1
    end
    return capacity
end

function _copy_growth_prefix!(destination, source, count::Int)
    count <= 0 && return nothing
    copyto!(destination, 1, source, 1, count)
    return nothing
end

function _growth_collision_grid_contract(
        ax, ay, az, bx, by, bz;
        grid_cell_size_cm::Float64=0.0,
        grid_origin_cm=nothing,
        grid_dims=nothing)
    supplied = grid_cell_size_cm > 0.0 || grid_origin_cm !== nothing ||
        grid_dims !== nothing
    if supplied
        grid_cell_size_cm > 0.0 && isfinite(grid_cell_size_cm) || error(
            "GPU collision grid cell size must be finite and positive")
        grid_origin_cm === nothing && error(
            "GPU collision grid origin is required with an explicit grid")
        grid_dims === nothing && error(
            "GPU collision grid dimensions are required with an explicit grid")
        origin = ntuple(axis -> Float64(grid_origin_cm[axis]), 3)
        dims = ntuple(axis -> Int(grid_dims[axis]), 3)
    else
        segment_count = length(ax)
        segment_count > 0 || return (
            cell_size_cm=1.0,
            origin_cm=(0.0, 0.0, 0.0),
            dims=(Int32(1), Int32(1), Int32(1)),
            cell_count=1)
        total_length = 0.0
        for segment in 1:segment_count
            dx = Float64(bx[segment]) - Float64(ax[segment])
            dy = Float64(by[segment]) - Float64(ay[segment])
            dz = Float64(bz[segment]) - Float64(az[segment])
            total_length += sqrt(dx * dx + dy * dy + dz * dz)
        end
        grid_cell_size_cm = max(3.0 * total_length / segment_count, 0.01)
        starts = (ax, ay, az)
        stops = (bx, by, bz)
        lo = ntuple(axis -> minimum(min(
            Float64(starts[axis][segment]),
            Float64(stops[axis][segment]))
            for segment in 1:segment_count) - grid_cell_size_cm, 3)
        hi = ntuple(axis -> maximum(max(
            Float64(starts[axis][segment]),
            Float64(stops[axis][segment]))
            for segment in 1:segment_count) + grid_cell_size_cm, 3)
        origin = lo
        dims = ntuple(axis -> max(1,
            ceil(Int, (hi[axis] - lo[axis]) / grid_cell_size_cm)), 3)
    end
    all(isfinite, origin) || error(
        "GPU collision grid origin must be finite")
    all(>(0), dims) || error(
        "GPU collision grid dimensions must be positive")
    all(dimension -> dimension <= typemax(Int32), dims) || error(
        "GPU collision grid dimensions exceed Int32")
    cell_count = Base.checked_mul(
        Base.checked_mul(dims[1], dims[2]), dims[3])
    cell_count <= typemax(Int32) || error(
        "GPU collision grid has $(cell_count) cells, exceeding Int32 indexing")
    return (
        cell_size_cm=grid_cell_size_cm,
        origin_cm=origin,
        dims=Int32.(dims),
        cell_count=cell_count)
end

@inline function _growth_collision_host_grid_axis_bounds(
        cell_size_cm::Float64, origin_cm::NTuple{3, Float64},
        dims::NTuple{3, Int32}, lower_coordinate::Float64,
        upper_coordinate::Float64, radius_cm::Float64, axis::Int)
    tolerance_cm = 64eps(Float64) * max(
        abs(lower_coordinate), abs(upper_coordinate), cell_size_cm, 1.0)
    lower_coordinate <= upper_coordinate || error(
        "growth segment axis bounds are reversed")
    origin_cm[axis] - tolerance_cm <= lower_coordinate &&
        upper_coordinate <=
            origin_cm[axis] + Int(dims[axis]) * cell_size_cm + tolerance_cm ||
        error("growth segment endpoint lies outside the immutable GPU grid")
    lower_cell = floor(Int,
        (lower_coordinate - radius_cm - origin_cm[axis]) /
            cell_size_cm) + 1
    upper_cell = floor(Int,
        (upper_coordinate + radius_cm - origin_cm[axis]) /
            cell_size_cm) + 1
    return (
        Int32(clamp(lower_cell, 1, Int(dims[axis]))),
        Int32(clamp(upper_cell, 1, Int(dims[axis]))),
    )
end

function _resize_growth_collision_state!(state::GPUGrowthCollisionState,
                                         required_segments::Int)
    required_segments <= state.capacity && return state
    new_capacity = _growth_collision_capacity(required_segments)
    arrays = ntuple(_ -> CUDA.zeros(Float64, new_capacity), 7)
    excluded = CUDA.zeros(UInt8, new_capacity)
    old_arrays = (
        state.d_ax, state.d_ay, state.d_az,
        state.d_bx, state.d_by, state.d_bz, state.d_radius_cm)
    for (destination, source) in zip(arrays, old_arrays)
        _copy_growth_prefix!(destination, source, state.n_segments)
    end
    _copy_growth_prefix!(excluded, state.d_excluded, state.n_segments)
    CUDA.synchronize()
    for array in old_arrays
        CUDA.unsafe_free!(array)
    end
    CUDA.unsafe_free!(state.d_excluded)
    state.d_ax, state.d_ay, state.d_az,
        state.d_bx, state.d_by, state.d_bz, state.d_radius_cm = arrays
    state.d_excluded = excluded
    state.capacity = new_capacity
    return state
end

function _resize_growth_grid_entries!(
        state::GPUGrowthCollisionState, required_entries::Int)
    required_entries <= state.grid_entry_capacity && return state
    new_capacity = _growth_collision_capacity(required_entries)
    entry_segment = CUDA.zeros(Int32, new_capacity)
    entry_next = CUDA.zeros(Int32, new_capacity)
    _copy_growth_prefix!(
        entry_segment, state.d_grid_entry_segment, state.grid_entry_count)
    _copy_growth_prefix!(
        entry_next, state.d_grid_entry_next, state.grid_entry_count)
    CUDA.synchronize()
    CUDA.unsafe_free!(state.d_grid_entry_segment)
    CUDA.unsafe_free!(state.d_grid_entry_next)
    state.d_grid_entry_segment = entry_segment
    state.d_grid_entry_next = entry_next
    state.grid_entry_capacity = new_capacity
    return state
end

function _resize_growth_query_buffers!(state::GPUGrowthCollisionState,
                                       required_queries::Int)
    required_queries <= state.query_capacity && return state
    new_capacity = _growth_collision_capacity(required_queries)
    float_arrays = ntuple(_ -> CUDA.zeros(Float64, new_capacity), 7)
    result = CUDA.zeros(UInt8, new_capacity)
    candidate_pairs = CUDA.zeros(Int64, new_capacity)
    old_float_arrays = (
        state.d_query_ax, state.d_query_ay, state.d_query_az,
        state.d_query_bx, state.d_query_by, state.d_query_bz,
        state.d_query_radius_cm)
    foreach(CUDA.unsafe_free!, old_float_arrays)
    CUDA.unsafe_free!(state.d_query_result)
    CUDA.unsafe_free!(state.d_query_candidate_pairs)
    state.d_query_ax, state.d_query_ay, state.d_query_az,
        state.d_query_bx, state.d_query_by, state.d_query_bz,
        state.d_query_radius_cm = float_arrays
    state.d_query_result = result
    state.d_query_candidate_pairs = candidate_pairs
    state.query_capacity = new_capacity
    return state
end

function _upload_growth_query_buffers!(
        state::GPUGrowthCollisionState,
        query_starts::Vector{SVector{3, Float64}},
        query_stops::Vector{SVector{3, Float64}},
        query_radii_cm::Vector{Float64})
    query_count = length(query_starts)
    _resize_growth_query_buffers!(state, query_count)
    host_values = (
        Float64[point[1] for point in query_starts],
        Float64[point[2] for point in query_starts],
        Float64[point[3] for point in query_starts],
        Float64[point[1] for point in query_stops],
        Float64[point[2] for point in query_stops],
        Float64[point[3] for point in query_stops],
        query_radii_cm)
    device_values = (
        state.d_query_ax, state.d_query_ay, state.d_query_az,
        state.d_query_bx, state.d_query_by, state.d_query_bz,
        state.d_query_radius_cm)
    for (device, host) in zip(device_values, host_values)
        copyto!(device, 1, host, 1, query_count)
    end
    fill!(@view(state.d_query_result[1:query_count]), UInt8(0))
    fill!(@view(state.d_query_candidate_pairs[1:query_count]), Int64(0))
    return nothing
end

function VascularTreeSim._gpu_init_growth_collision_state(
        ax::AbstractVector{<:Real}, ay::AbstractVector{<:Real},
        az::AbstractVector{<:Real}, bx::AbstractVector{<:Real},
        by::AbstractVector{<:Real}, bz::AbstractVector{<:Real},
        radii_cm::AbstractVector{<:Real};
        grid_cell_size_cm::Float64=0.0,
        grid_origin_cm=nothing,
        grid_dims=nothing)
    segment_count = length(ax)
    all(length(values) == segment_count for values in
        (ay, az, bx, by, bz, radii_cm)) || error(
        "growth collision geometry arrays must have equal length")
    all(isfinite, ax) && all(isfinite, ay) && all(isfinite, az) &&
        all(isfinite, bx) && all(isfinite, by) && all(isfinite, bz) ||
        error("growth collision geometry must be finite")
    all(radius -> isfinite(radius) && radius > 0.0, radii_cm) ||
        error("growth collision radii must be finite and positive")

    grid = _growth_collision_grid_contract(
        ax, ay, az, bx, by, bz;
        grid_cell_size_cm=grid_cell_size_cm,
        grid_origin_cm=grid_origin_cm,
        grid_dims=grid_dims)
    capacity = _growth_collision_capacity(segment_count)
    arrays = ntuple(_ -> CUDA.zeros(Float64, capacity), 7)
    excluded = CUDA.zeros(UInt8, capacity)
    grid_cell_head = CUDA.zeros(Int32, grid.cell_count)
    grid_entry_segment = CUDA.zeros(Int32, 1)
    grid_entry_next = CUDA.zeros(Int32, 1)
    query_arrays = ntuple(_ -> CUDA.zeros(Float64, 1), 7)
    query_result = CUDA.zeros(UInt8, 1)
    query_candidate_pairs = CUDA.zeros(Int64, 1)
    state = GPUGrowthCollisionState(
        CUDA.device(), arrays..., excluded,
        grid.cell_size_cm, grid.origin_cm, grid.dims,
        grid_cell_head, grid_entry_segment, grid_entry_next,
        zeros(Int32, grid.cell_count), Int32[], Int32[],
        Int32[], Int32[], Int32[], Int32[], Int32[], Int32[],
        0, 1, 0.0,
        query_arrays..., query_result, query_candidate_pairs, 1,
        0, capacity, ReentrantLock())
    if segment_count > 0
        VascularTreeSim._gpu_update_growth_collision_state!(
            state, ax, ay, az, bx, by, bz, radii_cm,
            collect(1:segment_count); full_refresh=true)
    end
    return state
end

function VascularTreeSim._gpu_init_growth_collision_state_pool(
        ax::AbstractVector{<:Real}, ay::AbstractVector{<:Real},
        az::AbstractVector{<:Real}, bx::AbstractVector{<:Real},
        by::AbstractVector{<:Real}, bz::AbstractVector{<:Real},
        radii_cm::AbstractVector{<:Real}, requested_device_count::Integer;
        grid_cell_size_cm::Float64=0.0,
        grid_origin_cm=nothing,
        grid_dims=nothing)
    requested_device_count >= 1 || error(
        "GPU collision device count must be positive")
    devices = collect(CUDA.devices())
    isempty(devices) && error("no functional CUDA devices are visible")
    requested_device_count <= length(devices) || error(
        "requested $(requested_device_count) CUDA collision devices, but only " *
        "$(length(devices)) are visible")
    states = GPUGrowthCollisionState[]
    try
        for device in devices[1:Int(requested_device_count)]
            replica = CUDA.device!(device) do
                VascularTreeSim._gpu_init_growth_collision_state(
                    ax, ay, az, bx, by, bz, radii_cm;
                    grid_cell_size_cm=grid_cell_size_cm,
                    grid_origin_cm=grid_origin_cm,
                    grid_dims=grid_dims)
            end
            push!(states, replica)
        end
    catch
        for replica in states
            try
                VascularTreeSim._gpu_free_growth_collision_state!(replica)
            catch
            end
        end
        rethrow()
    end
    return MultiGPUGrowthCollisionState(states, ReentrantLock(), 1)
end

function VascularTreeSim._gpu_update_growth_collision_state!(
        state::GPUGrowthCollisionState,
        ax::AbstractVector{<:Real}, ay::AbstractVector{<:Real},
        az::AbstractVector{<:Real}, bx::AbstractVector{<:Real},
        by::AbstractVector{<:Real}, bz::AbstractVector{<:Real},
        radii_cm::AbstractVector{<:Real}, changed_segments;
        full_refresh::Bool=false)
    lock(state.operation_lock)
    try
        return _with_growth_collision_device(state) do
            _update_growth_collision_state_locked!(
                state, ax, ay, az, bx, by, bz, radii_cm, changed_segments;
                full_refresh=full_refresh)
        end
    finally
        unlock(state.operation_lock)
    end
end

function VascularTreeSim._gpu_update_growth_collision_state!(
        state::MultiGPUGrowthCollisionState,
        ax::AbstractVector{<:Real}, ay::AbstractVector{<:Real},
        az::AbstractVector{<:Real}, bx::AbstractVector{<:Real},
        by::AbstractVector{<:Real}, bz::AbstractVector{<:Real},
        radii_cm::AbstractVector{<:Real}, changed_segments;
        full_refresh::Bool=false)
    # Construction commits are serialized. Replicate each accepted change
    # before the next speculative wave so all devices expose one exact epoch.
    for replica in state.states
        VascularTreeSim._gpu_update_growth_collision_state!(
            replica, ax, ay, az, bx, by, bz, radii_cm, changed_segments;
            full_refresh=full_refresh)
    end
    return state
end

function _update_growth_collision_grid!(
        state::GPUGrowthCollisionState,
        ax, ay, az, bx, by, bz, radii_cm,
        changed_segments::Vector{Int}, previous_segment_count::Int,
        segment_count::Int)
    bound_vectors = (
        state.host_union_ix0, state.host_union_iy0, state.host_union_iz0,
        state.host_union_ix1, state.host_union_iy1, state.host_union_iz1)
    for values in bound_vectors
        resize!(values, segment_count)
    end
    for segment in (previous_segment_count + 1):segment_count
        state.host_union_ix0[segment] = Int32(1)
        state.host_union_iy0[segment] = Int32(1)
        state.host_union_iz0[segment] = Int32(1)
        state.host_union_ix1[segment] = Int32(0)
        state.host_union_iy1[segment] = Int32(0)
        state.host_union_iz1[segment] = Int32(0)
    end

    previous_entry_count = state.grid_entry_count
    affected_cells = Int[]
    for segment in changed_segments
        radius_cm = Float64(radii_cm[segment])
        ix0, ix1 = _growth_collision_host_grid_axis_bounds(
            state.grid_cell_size_cm, state.grid_origin_cm, state.grid_dims,
            min(Float64(ax[segment]), Float64(bx[segment])),
            max(Float64(ax[segment]), Float64(bx[segment])), radius_cm, 1)
        iy0, iy1 = _growth_collision_host_grid_axis_bounds(
            state.grid_cell_size_cm, state.grid_origin_cm, state.grid_dims,
            min(Float64(ay[segment]), Float64(by[segment])),
            max(Float64(ay[segment]), Float64(by[segment])), radius_cm, 2)
        iz0, iz1 = _growth_collision_host_grid_axis_bounds(
            state.grid_cell_size_cm, state.grid_origin_cm, state.grid_dims,
            min(Float64(az[segment]), Float64(bz[segment])),
            max(Float64(az[segment]), Float64(bz[segment])), radius_cm, 3)
        old_ix0 = state.host_union_ix0[segment]
        old_iy0 = state.host_union_iy0[segment]
        old_iz0 = state.host_union_iz0[segment]
        old_ix1 = state.host_union_ix1[segment]
        old_iy1 = state.host_union_iy1[segment]
        old_iz1 = state.host_union_iz1[segment]
        had_old_bounds = old_ix0 <= old_ix1 && old_iy0 <= old_iy1 &&
            old_iz0 <= old_iz1
        new_ix0 = had_old_bounds ? min(old_ix0, ix0) : ix0
        new_iy0 = had_old_bounds ? min(old_iy0, iy0) : iy0
        new_iz0 = had_old_bounds ? min(old_iz0, iz0) : iz0
        new_ix1 = had_old_bounds ? max(old_ix1, ix1) : ix1
        new_iy1 = had_old_bounds ? max(old_iy1, iy1) : iy1
        new_iz1 = had_old_bounds ? max(old_iz1, iz1) : iz1
        # Materialize the entire expanded union box, including a gap between
        # disjoint historical AABBs.  This makes the rectangular union claim
        # exact; a later endpoint path through that gap is already represented.
        for iz in new_iz0:new_iz1,
                iy in new_iy0:new_iy1,
                ix in new_ix0:new_ix1
            already_indexed = had_old_bounds &&
                old_ix0 <= ix <= old_ix1 &&
                old_iy0 <= iy <= old_iy1 &&
                old_iz0 <= iz <= old_iz1
            already_indexed && continue
            cell = Int(ix) + (Int(iy) - 1) * Int(state.grid_dims[1]) +
                (Int(iz) - 1) * Int(state.grid_dims[1]) *
                    Int(state.grid_dims[2])
            entry = length(state.host_grid_entry_segment) + 1
            entry <= typemax(Int32) || error(
                "GPU swept-cell collision grid exceeds Int32 entries")
            push!(state.host_grid_entry_segment, Int32(segment))
            push!(state.host_grid_entry_next,
                state.host_grid_cell_head[cell])
            state.host_grid_cell_head[cell] = Int32(entry)
            push!(affected_cells, cell)
        end
        state.host_union_ix0[segment] = new_ix0
        state.host_union_iy0[segment] = new_iy0
        state.host_union_iz0[segment] = new_iz0
        state.host_union_ix1[segment] = new_ix1
        state.host_union_iy1[segment] = new_iy1
        state.host_union_iz1[segment] = new_iz1
        state.maximum_radius_cm = max(
            state.maximum_radius_cm, radius_cm)
    end

    new_entry_count = length(state.host_grid_entry_segment)
    # `grid_entry_count` is the committed device prefix. Keep it unchanged
    # while resize preserves the old prefix; advancing it first would ask a
    # newly allocated buffer to copy host-only entries from the old device
    # allocation.
    _resize_growth_grid_entries!(state, new_entry_count)
    appended_entries = new_entry_count - previous_entry_count
    if appended_entries > 0
        copyto!(state.d_grid_entry_segment, previous_entry_count + 1,
            state.host_grid_entry_segment, previous_entry_count + 1,
            appended_entries)
        copyto!(state.d_grid_entry_next, previous_entry_count + 1,
            state.host_grid_entry_next, previous_entry_count + 1,
            appended_entries)
    end
    state.grid_entry_count = new_entry_count
    if !isempty(affected_cells)
        sort!(affected_cells)
        unique!(affected_cells)
        d_cells = CuArray(Int32.(affected_cells))
        d_heads = CuArray(Int32[
            state.host_grid_cell_head[cell] for cell in affected_cells])
        try
            threads, blocks = _launch_config(length(affected_cells))
            @cuda threads=threads blocks=blocks _kernel_scatter_int32!(
                state.d_grid_cell_head, d_cells, d_heads)
            CUDA.synchronize()
        finally
            CUDA.unsafe_free!(d_cells)
            CUDA.unsafe_free!(d_heads)
        end
    end
    return state
end

function _update_growth_collision_state_locked!(
        state::GPUGrowthCollisionState,
        ax::AbstractVector{<:Real}, ay::AbstractVector{<:Real},
        az::AbstractVector{<:Real}, bx::AbstractVector{<:Real},
        by::AbstractVector{<:Real}, bz::AbstractVector{<:Real},
        radii_cm::AbstractVector{<:Real}, changed_segments;
        full_refresh::Bool=false)
    segment_count = length(ax)
    all(length(values) == segment_count for values in
        (ay, az, bx, by, bz, radii_cm)) || error(
        "growth collision geometry arrays must have equal length")
    previous_segment_count = state.n_segments
    segment_count >= previous_segment_count || error(
        "persistent GPU growth collision state is append-only; rebuild it " *
        "instead of shrinking from $(previous_segment_count) to " *
        "$(segment_count) segments")
    _resize_growth_collision_state!(state, segment_count)
    segments = full_refresh ? collect(1:segment_count) :
        sort!(unique!(Int[segment for segment in changed_segments]))
    if !full_refresh && segment_count > previous_segment_count
        append!(segments, (previous_segment_count + 1):segment_count)
        sort!(unique!(segments))
    end
    all(segment -> 1 <= segment <= segment_count, segments) ||
        error("growth collision update contains an invalid segment")
    if isempty(segments)
        state.n_segments = segment_count
        return state
    end

    values = (
        Float64[ax[segment] for segment in segments],
        Float64[ay[segment] for segment in segments],
        Float64[az[segment] for segment in segments],
        Float64[bx[segment] for segment in segments],
        Float64[by[segment] for segment in segments],
        Float64[bz[segment] for segment in segments],
        Float64[radii_cm[segment] for segment in segments])
    all(isfinite, values[1]) && all(isfinite, values[2]) &&
        all(isfinite, values[3]) && all(isfinite, values[4]) &&
        all(isfinite, values[5]) && all(isfinite, values[6]) ||
        error("growth collision update geometry must be finite")
    all(radius -> isfinite(radius) && radius > 0.0, values[7]) ||
        error("growth collision update radii must be finite and positive")

    d_segments = CuArray(Int32.(segments))
    d_values = map(CuArray, values)
    try
        threads, blocks = _launch_config(length(segments))
        @cuda threads=threads blocks=blocks _kernel_scatter_growth_segments!(
            state.d_ax, state.d_ay, state.d_az,
            state.d_bx, state.d_by, state.d_bz, state.d_radius_cm,
            d_segments, d_values...)
        CUDA.synchronize()
    finally
        CUDA.unsafe_free!(d_segments)
        foreach(CUDA.unsafe_free!, d_values)
    end
    _update_growth_collision_grid!(
        state, ax, ay, az, bx, by, bz, radii_cm,
        segments, previous_segment_count, segment_count)
    state.n_segments = segment_count
    return state
end

function VascularTreeSim._gpu_growth_pair_maybe_collisions(
        state::GPUGrowthCollisionState,
        query_starts::Vector{SVector{3, Float64}},
        query_stops::Vector{SVector{3, Float64}},
        query_radii_cm::Vector{Float64},
        pair_query_indices::Vector{Int32},
        obstacle_segment_indices::Vector{Int32};
        relative_tolerance::Float64=1.0e-9,
        screen_inflation::Float64=256.0 * eps(Float64),
        absolute_inflation_cm::Float64=1.0e-9)
    lock(state.operation_lock)
    try
        return _with_growth_collision_device(state) do
            _growth_pair_maybe_collisions_locked(
                state, query_starts, query_stops, query_radii_cm,
                pair_query_indices, obstacle_segment_indices;
                relative_tolerance=relative_tolerance,
                screen_inflation=screen_inflation,
                absolute_inflation_cm=absolute_inflation_cm)
        end
    finally
        unlock(state.operation_lock)
    end
end

function VascularTreeSim._gpu_growth_pair_maybe_collisions(
        state::MultiGPUGrowthCollisionState,
        query_starts::Vector{SVector{3, Float64}},
        query_stops::Vector{SVector{3, Float64}},
        query_radii_cm::Vector{Float64},
        pair_query_indices::Vector{Int32},
        obstacle_segment_indices::Vector{Int32}; kwargs...)
    replica = _next_growth_collision_replica!(state)
    return VascularTreeSim._gpu_growth_pair_maybe_collisions(
        replica, query_starts, query_stops, query_radii_cm,
        pair_query_indices, obstacle_segment_indices; kwargs...)
end

function _growth_pair_maybe_collisions_locked(
        state::GPUGrowthCollisionState,
        query_starts::Vector{SVector{3, Float64}},
        query_stops::Vector{SVector{3, Float64}},
        query_radii_cm::Vector{Float64},
        pair_query_indices::Vector{Int32},
        obstacle_segment_indices::Vector{Int32};
        relative_tolerance::Float64=1.0e-9,
        screen_inflation::Float64=256.0 * eps(Float64),
        absolute_inflation_cm::Float64=1.0e-9)
    query_count = length(query_starts)
    length(query_stops) == query_count &&
        length(query_radii_cm) == query_count || error(
        "growth collision query arrays must have equal length")
    pair_count = length(pair_query_indices)
    length(obstacle_segment_indices) == pair_count || error(
        "growth collision pair arrays must have equal length")
    pair_count == 0 && return falses(0)
    query_count > 0 || error("growth collision pairs require at least one query")
    pair_count <= typemax(Int32) || error("too many CUDA growth collision pairs")
    all(index -> 1 <= index <= query_count, pair_query_indices) ||
        error("growth collision pair contains an invalid query index")
    all(index -> 1 <= index <= state.n_segments,
        obstacle_segment_indices) || error(
        "growth collision pair contains an invalid obstacle segment")
    all(radius -> isfinite(radius) && radius > 0.0, query_radii_cm) ||
        error("growth collision query radii must be finite and positive")
    0.0 <= relative_tolerance < 1.0 || error(
        "growth collision relative tolerance must be in [0, 1)")
    screen_inflation >= 0.0 && isfinite(screen_inflation) || error(
        "growth collision screen inflation must be finite and nonnegative")
    absolute_inflation_cm >= 0.0 && isfinite(absolute_inflation_cm) || error(
        "growth collision absolute inflation must be finite and nonnegative")

    query_values = (
        Float64[point[1] for point in query_starts],
        Float64[point[2] for point in query_starts],
        Float64[point[3] for point in query_starts],
        Float64[point[1] for point in query_stops],
        Float64[point[2] for point in query_stops],
        Float64[point[3] for point in query_stops],
        query_radii_cm)
    d_queries = map(CuArray, query_values)
    d_pair_query = CuArray(pair_query_indices)
    d_pair_obstacle = CuArray(obstacle_segment_indices)
    d_result = CUDA.zeros(UInt8, pair_count)
    try
        threads, blocks = _launch_config(pair_count)
        threshold_scale = (1.0 - relative_tolerance) *
            (1.0 + screen_inflation)
        @cuda threads=threads blocks=blocks _kernel_growth_pair_maybe_collisions!(
            d_result,
            d_queries[1], d_queries[2], d_queries[3],
            d_queries[4], d_queries[5], d_queries[6], d_queries[7],
            state.d_ax, state.d_ay, state.d_az,
            state.d_bx, state.d_by, state.d_bz, state.d_radius_cm,
            d_pair_query, d_pair_obstacle,
            threshold_scale, absolute_inflation_cm, Int32(pair_count))
        CUDA.synchronize()
        return BitVector(Array(d_result) .!= UInt8(0))
    finally
        foreach(CUDA.unsafe_free!, d_queries)
        CUDA.unsafe_free!(d_pair_query)
        CUDA.unsafe_free!(d_pair_obstacle)
        CUDA.unsafe_free!(d_result)
    end
end

function VascularTreeSim._gpu_growth_queries_maybe_collide_nonlocal(
        state::GPUGrowthCollisionState,
        query_starts::Vector{SVector{3, Float64}},
        query_stops::Vector{SVector{3, Float64}},
        query_radii_cm::Vector{Float64},
        excluded_segments::Vector{Int};
        relative_tolerance::Float64=1.0e-9,
        relative_inflation::Float64=1.0e-10,
        absolute_inflation_cm::Float64=1.0e-9)
    lock(state.operation_lock)
    try
        return _with_growth_collision_device(state) do
            _growth_queries_maybe_collide_nonlocal_locked(
                state, query_starts, query_stops, query_radii_cm,
                excluded_segments;
                relative_tolerance=relative_tolerance,
                relative_inflation=relative_inflation,
                absolute_inflation_cm=absolute_inflation_cm)
        end
    finally
        unlock(state.operation_lock)
    end
end

function VascularTreeSim._gpu_growth_queries_maybe_collide_nonlocal(
        state::MultiGPUGrowthCollisionState,
        query_starts::Vector{SVector{3, Float64}},
        query_stops::Vector{SVector{3, Float64}},
        query_radii_cm::Vector{Float64},
        excluded_segments::Vector{Int}; kwargs...)
    replica = _next_growth_collision_replica!(state)
    return VascularTreeSim._gpu_growth_queries_maybe_collide_nonlocal(
        replica, query_starts, query_stops, query_radii_cm,
        excluded_segments; kwargs...)
end

function _growth_queries_maybe_collide_nonlocal_locked(
        state::GPUGrowthCollisionState,
        query_starts::Vector{SVector{3, Float64}},
        query_stops::Vector{SVector{3, Float64}},
        query_radii_cm::Vector{Float64},
        excluded_segments::Vector{Int};
        relative_tolerance::Float64=1.0e-9,
        relative_inflation::Float64=1.0e-10,
        absolute_inflation_cm::Float64=1.0e-9)
    query_count = length(query_starts)
    length(query_stops) == query_count &&
        length(query_radii_cm) == query_count || error(
        "growth all-obstacle query arrays must have equal length")
    query_count == 0 && return falses(0)
    state.n_segments == 0 && return falses(query_count)
    query_count <= typemax(Int32) || error(
        "too many CUDA all-obstacle growth queries")
    all(radius -> isfinite(radius) && radius > 0.0, query_radii_cm) ||
        error("growth all-obstacle query radii must be finite and positive")
    0.0 <= relative_tolerance < 1.0 || error(
        "growth collision relative tolerance must be in [0, 1)")
    relative_inflation >= 0.0 && isfinite(relative_inflation) || error(
        "growth collision relative inflation must be finite and nonnegative")
    absolute_inflation_cm >= 0.0 && isfinite(absolute_inflation_cm) || error(
        "growth collision absolute inflation must be finite and nonnegative")
    excluded = sort!(unique!(copy(excluded_segments)))
    all(segment -> 1 <= segment <= state.n_segments, excluded) || error(
        "growth all-obstacle query contains an invalid excluded segment")

    _upload_growth_query_buffers!(
        state, query_starts, query_stops, query_radii_cm)
    d_excluded_segments = CuArray(Int32.(excluded))
    exclusions_set = false
    try
        if !isempty(excluded)
            threads, blocks = _launch_config(length(excluded))
            @cuda threads=threads blocks=blocks _kernel_set_growth_exclusions!(
                state.d_excluded, d_excluded_segments, UInt8(1))
            CUDA.synchronize()
            exclusions_set = true
        end
        threshold_scale = (1.0 - relative_tolerance) *
            (1.0 + relative_inflation)
        @cuda threads=CUDA_BLOCK_SIZE blocks=query_count _kernel_growth_queries_grid_maybe_collide_nonlocal!(
                state.d_query_result, state.d_query_candidate_pairs,
                state.d_query_ax, state.d_query_ay, state.d_query_az,
                state.d_query_bx, state.d_query_by, state.d_query_bz,
                state.d_query_radius_cm,
                state.d_ax, state.d_ay, state.d_az,
                state.d_bx, state.d_by, state.d_bz, state.d_radius_cm,
                state.d_excluded,
                state.d_grid_cell_head,
                state.d_grid_entry_segment, state.d_grid_entry_next,
                state.grid_cell_size_cm,
                state.grid_origin_cm[1], state.grid_origin_cm[2],
                state.grid_origin_cm[3],
                state.grid_dims[1], state.grid_dims[2], state.grid_dims[3],
                state.maximum_radius_cm,
                threshold_scale, absolute_inflation_cm,
                Int32(query_count))
        CUDA.synchronize()
        maybe_collisions = BitVector(Array(
            @view(state.d_query_result[1:query_count])) .!= UInt8(0))
        candidate_pairs = sum(Array(
            @view(state.d_query_candidate_pairs[1:query_count]));
            init=Int64(0))
        return (
            maybe_collisions=maybe_collisions,
            candidate_pairs=candidate_pairs,
            exhaustive_pairs=Base.checked_mul(query_count, state.n_segments),
            backend=:gpu_swept_cell_grid_float64)
    finally
        reset_exception = nothing
        if exclusions_set
            try
                threads, blocks = _launch_config(length(excluded))
                @cuda threads=threads blocks=blocks _kernel_set_growth_exclusions!(
                    state.d_excluded, d_excluded_segments, UInt8(0))
                CUDA.synchronize()
            catch exception
                reset_exception = exception
            end
        end
        CUDA.unsafe_free!(d_excluded_segments)
        reset_exception === nothing || throw(reset_exception)
    end
end

function VascularTreeSim._gpu_free_growth_collision_state!(
        state::GPUGrowthCollisionState)
    lock(state.operation_lock)
    try
        return _with_growth_collision_device(state) do
            _free_growth_collision_state_locked!(state)
        end
    finally
        unlock(state.operation_lock)
    end
end

function VascularTreeSim._gpu_free_growth_collision_state!(
        state::MultiGPUGrowthCollisionState)
    for replica in state.states
        VascularTreeSim._gpu_free_growth_collision_state!(replica)
    end
    empty!(state.states)
    state.next_state = 1
    return nothing
end

function _free_growth_collision_state_locked!(state::GPUGrowthCollisionState)
    state.capacity == 0 && return nothing
    for array in (
            state.d_ax, state.d_ay, state.d_az,
            state.d_bx, state.d_by, state.d_bz, state.d_radius_cm,
            state.d_excluded, state.d_grid_cell_head,
            state.d_grid_entry_segment, state.d_grid_entry_next,
            state.d_query_ax, state.d_query_ay, state.d_query_az,
            state.d_query_bx, state.d_query_by, state.d_query_bz,
            state.d_query_radius_cm, state.d_query_result,
            state.d_query_candidate_pairs)
        CUDA.unsafe_free!(array)
    end
    empty!(state.host_grid_cell_head)
    empty!(state.host_grid_entry_segment)
    empty!(state.host_grid_entry_next)
    empty!(state.host_union_ix0)
    empty!(state.host_union_iy0)
    empty!(state.host_union_iz0)
    empty!(state.host_union_ix1)
    empty!(state.host_union_iy1)
    empty!(state.host_union_iz1)
    state.grid_entry_count = 0
    state.grid_entry_capacity = 0
    state.maximum_radius_cm = 0.0
    state.n_segments = 0
    state.capacity = 0
    state.query_capacity = 0
    return nothing
end

function VascularTreeSim._gpu_growth_conflict_matrix(
        anchors::Vector{VascularTreeSim.GrowthAnchor},
        paths::Vector{Vector{SVector{3, Float64}}},
        radius_cm::Float64;
        relative_tolerance::Float64=1.0e-9)
    proposal_count = length(paths)
    length(anchors) == proposal_count ||
        error("growth proposal anchors and paths must have equal length")
    proposal_count <= 1 && return falses(proposal_count, proposal_count)

    ax = Float64[]; ay = Float64[]; az = Float64[]
    bx = Float64[]; by = Float64[]; bz = Float64[]
    offsets = Vector{Int32}(undef, proposal_count + 1)
    lo_x = Vector{Float64}(undef, proposal_count)
    lo_y = similar(lo_x); lo_z = similar(lo_x)
    hi_x = similar(lo_x); hi_y = similar(lo_x); hi_z = similar(lo_x)
    for proposal in 1:proposal_count
        offsets[proposal] = Int32(length(ax) + 1)
        positions = vcat(
            SVector{3, Float64}[anchors[proposal].point], paths[proposal])
        length(positions) >= 2 || error("growth proposal paths must not be empty")
        lo = positions[1]
        hi = positions[1]
        for edge in 1:(length(positions) - 1)
            first = positions[edge]
            second = positions[edge + 1]
            push!(ax, first[1]); push!(ay, first[2]); push!(az, first[3])
            push!(bx, second[1]); push!(by, second[2]); push!(bz, second[3])
            lo = min.(lo, second)
            hi = max.(hi, second)
        end
        lo_x[proposal] = lo[1] - radius_cm
        lo_y[proposal] = lo[2] - radius_cm
        lo_z[proposal] = lo[3] - radius_cm
        hi_x[proposal] = hi[1] + radius_cm
        hi_y[proposal] = hi[2] + radius_cm
        hi_z[proposal] = hi[3] + radius_cm
    end
    offsets[end] = Int32(length(ax) + 1)
    length(ax) <= typemax(Int32) ||
        error("speculative growth batch has too many path edges for CUDA indexing")

    d_offsets = CuArray(offsets)
    d_ax = CuArray(ax); d_ay = CuArray(ay); d_az = CuArray(az)
    d_bx = CuArray(bx); d_by = CuArray(by); d_bz = CuArray(bz)
    d_lo_x = CuArray(lo_x); d_lo_y = CuArray(lo_y); d_lo_z = CuArray(lo_z)
    d_hi_x = CuArray(hi_x); d_hi_y = CuArray(hi_y); d_hi_z = CuArray(hi_z)
    d_conflicts = CUDA.zeros(UInt8, proposal_count, proposal_count)
    threads = (16, 16)
    blocks = (cld(proposal_count, threads[1]), cld(proposal_count, threads[2]))
    # Inflate the geometric threshold slightly. False positives only defer a
    # proposal; false negatives would waste an exact transaction and are still
    # caught by the authoritative post-Murray collision audit.
    clearance_cm = 2.0 * radius_cm *
        (1.0 - relative_tolerance) * (1.0 + 64eps(Float64))
    @cuda threads=threads blocks=blocks _kernel_growth_proposal_conflicts!(
        d_conflicts, d_offsets,
        d_ax, d_ay, d_az, d_bx, d_by, d_bz,
        d_lo_x, d_lo_y, d_lo_z, d_hi_x, d_hi_y, d_hi_z,
        clearance_cm * clearance_cm, Int32(proposal_count))
    CUDA.synchronize()
    conflicts = BitMatrix(Array(d_conflicts) .!= UInt8(0))

    CUDA.unsafe_free!(d_offsets)
    CUDA.unsafe_free!(d_ax); CUDA.unsafe_free!(d_ay); CUDA.unsafe_free!(d_az)
    CUDA.unsafe_free!(d_bx); CUDA.unsafe_free!(d_by); CUDA.unsafe_free!(d_bz)
    CUDA.unsafe_free!(d_lo_x); CUDA.unsafe_free!(d_lo_y); CUDA.unsafe_free!(d_lo_z)
    CUDA.unsafe_free!(d_hi_x); CUDA.unsafe_free!(d_hi_y); CUDA.unsafe_free!(d_hi_z)
    CUDA.unsafe_free!(d_conflicts)
    return conflicts
end

function VascularTreeSim._gpu_variable_radius_conflict_matrix(
        edge_offsets::Vector{Int32},
        ax::Vector{Float64}, ay::Vector{Float64}, az::Vector{Float64},
        bx::Vector{Float64}, by::Vector{Float64}, bz::Vector{Float64},
        edge_radius::Vector{Float64},
        lo_x::Vector{Float64}, lo_y::Vector{Float64}, lo_z::Vector{Float64},
        hi_x::Vector{Float64}, hi_y::Vector{Float64}, hi_z::Vector{Float64};
        relative_tolerance::Float64=1.0e-9)
    proposal_count = length(edge_offsets) - 1
    proposal_count >= 0 || error(
        "variable-radius proposal offsets must not be empty")
    proposal_count <= 1 && return falses(proposal_count, proposal_count)
    edge_count = length(ax)
    all(length(values) == edge_count for values in
        (ay, az, bx, by, bz, edge_radius)) || error(
        "variable-radius proposal edge arrays must have equal length")
    all(length(values) == proposal_count for values in
        (lo_x, lo_y, lo_z, hi_x, hi_y, hi_z)) || error(
        "variable-radius proposal bounds must match proposal count")

    d_offsets = CuArray(edge_offsets)
    d_ax = CuArray(ax); d_ay = CuArray(ay); d_az = CuArray(az)
    d_bx = CuArray(bx); d_by = CuArray(by); d_bz = CuArray(bz)
    d_radius = CuArray(edge_radius)
    d_lo_x = CuArray(lo_x); d_lo_y = CuArray(lo_y); d_lo_z = CuArray(lo_z)
    d_hi_x = CuArray(hi_x); d_hi_y = CuArray(hi_y); d_hi_z = CuArray(hi_z)
    d_conflicts = CUDA.zeros(UInt8, proposal_count, proposal_count)
    threads = (16, 16)
    blocks = (cld(proposal_count, threads[1]),
              cld(proposal_count, threads[2]))
    threshold_scale = (1.0 - relative_tolerance) * (1.0 + 64eps(Float64))
    absolute_inflation_cm = 128eps(Float64)
    @cuda threads=threads blocks=blocks _kernel_variable_radius_proposal_conflicts!(
        d_conflicts, d_offsets,
        d_ax, d_ay, d_az, d_bx, d_by, d_bz, d_radius,
        d_lo_x, d_lo_y, d_lo_z, d_hi_x, d_hi_y, d_hi_z,
        threshold_scale, absolute_inflation_cm, Int32(proposal_count))
    CUDA.synchronize()
    conflicts = BitMatrix(Array(d_conflicts) .!= UInt8(0))

    for array in (d_offsets, d_ax, d_ay, d_az, d_bx, d_by, d_bz,
                  d_radius, d_lo_x, d_lo_y, d_lo_z,
                  d_hi_x, d_hi_y, d_hi_z, d_conflicts)
        CUDA.unsafe_free!(array)
    end
    return conflicts
end

function VascularTreeSim._gpu_variable_radius_conflict_pairs(
        pair_first::Vector{Int32}, pair_second::Vector{Int32},
        edge_offsets::Vector{Int32},
        ax::Vector{Float64}, ay::Vector{Float64}, az::Vector{Float64},
        bx::Vector{Float64}, by::Vector{Float64}, bz::Vector{Float64},
        edge_radius::Vector{Float64};
        relative_tolerance::Float64=1.0e-9,
        gpu_device_count::Int=1)
    pair_count = length(pair_first)
    length(pair_second) == pair_count || error(
        "variable-radius pair arrays must have equal length")
    isempty(edge_offsets) && error(
        "variable-radius proposal offsets must not be empty")
    proposal_count = length(edge_offsets) - 1
    edge_count = length(ax)
    all(length(values) == edge_count for values in
        (ay, az, bx, by, bz, edge_radius)) || error(
        "variable-radius proposal edge arrays must have equal length")
    all(1 <= pair_first[index] < pair_second[index] <= proposal_count
        for index in eachindex(pair_first)) || error(
        "variable-radius candidate pairs must be ordered valid proposals")
    gpu_device_count >= 1 || error(
        "variable-radius conflict device count must be positive")
    pair_count == 0 && return falses(0)
    devices = collect(CUDA.devices())
    gpu_device_count <= length(devices) || error(
        "requested $(gpu_device_count) conflict-screen devices, but only " *
        "$(length(devices)) are visible")
    worker_count = min(gpu_device_count, pair_count)
    shard_results = Vector{Vector{UInt8}}(undef, worker_count)
    threshold_scale = (1.0 - relative_tolerance) * (1.0 + 64eps(Float64))
    absolute_inflation_cm = 128eps(Float64)
    @sync for worker in 1:worker_count
        first_position = fld((worker - 1) * pair_count, worker_count) + 1
        last_position = fld(worker * pair_count, worker_count)
        device = devices[worker]
        Threads.@spawn begin
            shard_results[worker] = CUDA.device!(device) do
                d_pair_first = CuArray(
                    @view pair_first[first_position:last_position])
                d_pair_second = CuArray(
                    @view pair_second[first_position:last_position])
                d_offsets = CuArray(edge_offsets)
                d_ax = CuArray(ax); d_ay = CuArray(ay); d_az = CuArray(az)
                d_bx = CuArray(bx); d_by = CuArray(by); d_bz = CuArray(bz)
                d_radius = CuArray(edge_radius)
                d_conflicts = CUDA.zeros(UInt8,
                    last_position - first_position + 1)
                try
                    threads = 256
                    blocks = cld(length(d_pair_first), threads)
                    @cuda threads=threads blocks=blocks _kernel_variable_radius_conflict_pairs!(
                        d_conflicts, d_pair_first, d_pair_second,
                        d_offsets, d_ax, d_ay, d_az,
                        d_bx, d_by, d_bz, d_radius,
                        threshold_scale, absolute_inflation_cm)
                    CUDA.synchronize()
                    Array(d_conflicts)
                finally
                    for array in (
                            d_pair_first, d_pair_second, d_offsets,
                            d_ax, d_ay, d_az, d_bx, d_by, d_bz,
                            d_radius, d_conflicts)
                        CUDA.unsafe_free!(array)
                    end
                end
            end
        end
    end
    conflicts = falses(pair_count)
    for worker in 1:worker_count
        first_position = fld((worker - 1) * pair_count, worker_count) + 1
        last_position = fld(worker * pair_count, worker_count)
        conflicts[first_position:last_position] .=
            shard_results[worker] .!= UInt8(0)
    end
    return conflicts
end

# ── Coupled resolved-vessel / Darcy pressure solver ──

function _kernel_coupled_microvascular_laplacian!(
        output, input, active_linear_indices, active_id_by_linear,
        nx::Int32, ny::Int32, nz::Int32,
        arterial_offset::Int32, venous_offset::Int32,
        arterial_gx::Float64, arterial_gy::Float64,
        arterial_gz::Float64, venous_gx::Float64,
        venous_gy::Float64, venous_gz::Float64,
        exchange_conductance::Float64)
    cell = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    cell > length(active_linear_indices) && return nothing
    @inbounds begin
        linear = active_linear_indices[cell]
        zero_based = linear - Int32(1)
        i = rem(zero_based, nx) + Int32(1)
        yz = fld(zero_based, nx)
        j = rem(yz, ny) + Int32(1)
        k = fld(yz, ny) + Int32(1)
        xy = nx * ny
        arterial_node = arterial_offset + cell
        venous_node = venous_offset + cell
        arterial_pressure = input[arterial_node]
        venous_pressure = input[venous_node]
        arterial_sum = exchange_conductance *
            (arterial_pressure - venous_pressure)
        venous_sum = exchange_conductance *
            (venous_pressure - arterial_pressure)

        if i > Int32(1)
            neighbor = active_id_by_linear[linear - Int32(1)]
            if neighbor != Int32(0)
                arterial_sum += arterial_gx *
                    (arterial_pressure - input[arterial_offset + neighbor])
                venous_sum += venous_gx *
                    (venous_pressure - input[venous_offset + neighbor])
            end
        end
        if i < nx
            neighbor = active_id_by_linear[linear + Int32(1)]
            if neighbor != Int32(0)
                arterial_sum += arterial_gx *
                    (arterial_pressure - input[arterial_offset + neighbor])
                venous_sum += venous_gx *
                    (venous_pressure - input[venous_offset + neighbor])
            end
        end
        if j > Int32(1)
            neighbor = active_id_by_linear[linear - nx]
            if neighbor != Int32(0)
                arterial_sum += arterial_gy *
                    (arterial_pressure - input[arterial_offset + neighbor])
                venous_sum += venous_gy *
                    (venous_pressure - input[venous_offset + neighbor])
            end
        end
        if j < ny
            neighbor = active_id_by_linear[linear + nx]
            if neighbor != Int32(0)
                arterial_sum += arterial_gy *
                    (arterial_pressure - input[arterial_offset + neighbor])
                venous_sum += venous_gy *
                    (venous_pressure - input[venous_offset + neighbor])
            end
        end
        if k > Int32(1)
            neighbor = active_id_by_linear[linear - xy]
            if neighbor != Int32(0)
                arterial_sum += arterial_gz *
                    (arterial_pressure - input[arterial_offset + neighbor])
                venous_sum += venous_gz *
                    (venous_pressure - input[venous_offset + neighbor])
            end
        end
        if k < nz
            neighbor = active_id_by_linear[linear + xy]
            if neighbor != Int32(0)
                arterial_sum += arterial_gz *
                    (arterial_pressure - input[arterial_offset + neighbor])
                venous_sum += venous_gz *
                    (venous_pressure - input[venous_offset + neighbor])
            end
        end
        output[arterial_node] = arterial_sum
        output[venous_node] = venous_sum
    end
    return nothing
end

function _kernel_coupled_resolved_edges!(
        output, input, edge_from, edge_to, conductance)
    edge = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    edge > length(edge_from) && return nothing
    @inbounds begin
        first = edge_from[edge]
        second = edge_to[edge]
        flow = conductance[edge] * (input[first] - input[second])
        CUDA.@atomic output[first] += flow
        CUDA.@atomic output[second] -= flow
    end
    return nothing
end

function _kernel_coupled_terminal_edges!(
        output, input, edge_terminal, terminal_macro_node,
        terminal_role, terminal_total_conductance, edge_cell, edge_weight,
        arterial_offset::Int32, venous_offset::Int32)
    edge = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    edge > length(edge_cell) && return nothing
    @inbounds begin
        terminal = edge_terminal[edge]
        macro_node = terminal_macro_node[terminal]
        cell_node = terminal_role[terminal] == UInt8(1) ?
            arterial_offset + edge_cell[edge] :
            venous_offset + edge_cell[edge]
        conductance = terminal_total_conductance[terminal] *
            edge_weight[edge]
        flow = conductance * (input[macro_node] - input[cell_node])
        CUDA.@atomic output[macro_node] += flow
        CUDA.@atomic output[cell_node] -= flow
    end
    return nothing
end

function _kernel_zero_coupled_boundary!(values, boundary_node)
    position = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    position > length(boundary_node) && return nothing
    @inbounds values[boundary_node[position]] = 0.0
    return nothing
end

function _kernel_coupled_block_jacobi!(
        output, residual, diagonal,
        macro_node_count::Int32, cell_count::Int32,
        arterial_offset::Int32, venous_offset::Int32,
        exchange_conductance::Float64)
    work = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    work > macro_node_count + cell_count && return nothing
    @inbounds if work <= macro_node_count
        output[work] = residual[work] / diagonal[work]
    else
        cell = work - macro_node_count
        arterial_node = arterial_offset + cell
        venous_node = venous_offset + cell
        arterial_diagonal = diagonal[arterial_node]
        venous_diagonal = diagonal[venous_node]
        determinant = arterial_diagonal * venous_diagonal -
            exchange_conductance * exchange_conductance
        arterial_residual = residual[arterial_node]
        venous_residual = residual[venous_node]
        output[arterial_node] =
            (venous_diagonal * arterial_residual +
             exchange_conductance * venous_residual) / determinant
        output[venous_node] =
            (exchange_conductance * arterial_residual +
             arterial_diagonal * venous_residual) / determinant
    end
    return nothing
end

function _gpu_apply_coupled_block_jacobi!(
        output, residual, diagonal,
        system::VascularTreeSim.CoupledPerfusionSystem)
    threads = 256
    work_count = system.macro_node_count + system.cell_count
    blocks = cld(work_count, threads)
    @cuda threads=threads blocks=blocks _kernel_coupled_block_jacobi!(
        output, residual, diagonal,
        Int32(system.macro_node_count), Int32(system.cell_count),
        Int32(system.arterial_cell_offset),
        Int32(system.venous_cell_offset),
        system.graph.exchange_conductance_m3_pa_s)
    return output
end

function _gpu_apply_coupled_laplacian!(
        output, input,
        system::VascularTreeSim.CoupledPerfusionSystem,
        d_active_linear_indices, d_active_id_by_linear,
        d_resolved_from, d_resolved_to, d_resolved_conductance,
        d_coupling_edge_terminal, d_coupling_macro_node,
        d_coupling_role, d_coupling_total_conductance,
        d_coupling_cell, d_coupling_weight, d_boundary_node)
    fill!(output, 0.0)
    threads = 256
    graph = system.graph
    cell_blocks = cld(system.cell_count, threads)
    arterial_g = graph.arterial_face_conductance_m3_pa_s
    venous_g = graph.venous_face_conductance_m3_pa_s
    @cuda threads=threads blocks=cell_blocks _kernel_coupled_microvascular_laplacian!(
            output, input, d_active_linear_indices, d_active_id_by_linear,
            Int32(graph.domain_dims[1]), Int32(graph.domain_dims[2]),
            Int32(graph.domain_dims[3]), Int32(system.arterial_cell_offset),
            Int32(system.venous_cell_offset),
            arterial_g[1], arterial_g[2], arterial_g[3],
            venous_g[1], venous_g[2], venous_g[3],
            graph.exchange_conductance_m3_pa_s)
    if !isempty(system.resolved_edge_from)
        resolved_blocks = cld(length(system.resolved_edge_from), threads)
        @cuda threads=threads blocks=resolved_blocks _kernel_coupled_resolved_edges!(
                output, input, d_resolved_from, d_resolved_to,
                d_resolved_conductance)
    end
    if !isempty(system.couplings.cell_id)
        coupling_blocks = cld(length(system.couplings.cell_id), threads)
        @cuda threads=threads blocks=coupling_blocks _kernel_coupled_terminal_edges!(
                output, input, d_coupling_edge_terminal,
                d_coupling_macro_node, d_coupling_role,
                d_coupling_total_conductance, d_coupling_cell,
                d_coupling_weight, Int32(system.arterial_cell_offset),
                Int32(system.venous_cell_offset))
    end
    boundary_blocks = cld(length(system.boundary_node), threads)
    @cuda threads=threads blocks=boundary_blocks _kernel_zero_coupled_boundary!(
        output, d_boundary_node)
    return output
end

function VascularTreeSim._gpu_solve_coupled_perfusion_system(
        system::VascularTreeSim.CoupledPerfusionSystem;
        relative_tolerance::Float64=1.0e-9,
        maximum_iterations::Int=20_000,
        initial_pressure_pa::Union{Nothing, Vector{Float64}}=nothing)
    CUDA.functional() || error(
        "coupled perfusion GPU solve requires functional CUDA")
    0.0 < relative_tolerance < 1.0 || error(
        "coupled perfusion relative tolerance must lie in (0, 1)")
    maximum_iterations >= 1 || error(
        "coupled perfusion maximum iterations must be positive")

    coupling_edge_terminal = Vector{Int32}(
        undef, length(system.couplings.cell_id))
    for terminal in eachindex(system.couplings.bed_id)
        first_edge = Int(system.couplings.edge_offsets[terminal])
        last_edge = Int(system.couplings.edge_offsets[terminal + 1]) - 1
        coupling_edge_terminal[first_edge:last_edge] .= Int32(terminal)
    end
    coupling_role = UInt8[
        role === :arterial ? UInt8(1) : UInt8(2)
        for role in system.couplings.role]
    boundary_base = zeros(Float64, system.node_count)
    for position in eachindex(system.boundary_node)
        boundary_base[Int(system.boundary_node[position])] =
            system.boundary_pressure_pa[position]
    end
    initial = initial_pressure_pa === nothing ?
        VascularTreeSim._coupled_reference_pressure_guess(system) :
        copy(initial_pressure_pa)
    length(initial) == system.node_count || error(
        "initial coupled pressure has the wrong length")
    all(isfinite, initial) || error(
        "initial coupled pressure must be finite")
    diagonal = VascularTreeSim._coupled_jacobi_diagonal(system)

    device_arrays = Any[]
    try
        d_active_linear_indices = CuArray(
            system.graph.active_linear_indices)
        push!(device_arrays, d_active_linear_indices)
        d_active_id_by_linear = CuArray(system.graph.active_id_by_linear)
        push!(device_arrays, d_active_id_by_linear)
        d_resolved_from = CuArray(system.resolved_edge_from)
        push!(device_arrays, d_resolved_from)
        d_resolved_to = CuArray(system.resolved_edge_to)
        push!(device_arrays, d_resolved_to)
        d_resolved_conductance = CuArray(
            system.resolved_edge_conductance_m3_pa_s)
        push!(device_arrays, d_resolved_conductance)
        d_coupling_edge_terminal = CuArray(coupling_edge_terminal)
        push!(device_arrays, d_coupling_edge_terminal)
        d_coupling_macro_node = CuArray(system.coupling_macro_node)
        push!(device_arrays, d_coupling_macro_node)
        d_coupling_role = CuArray(coupling_role)
        push!(device_arrays, d_coupling_role)
        d_coupling_total_conductance = CuArray(
            system.couplings.total_conductance_m3_pa_s)
        push!(device_arrays, d_coupling_total_conductance)
        d_coupling_cell = CuArray(system.couplings.cell_id)
        push!(device_arrays, d_coupling_cell)
        d_coupling_weight = CuArray(system.couplings.weight)
        push!(device_arrays, d_coupling_weight)
        d_boundary_node = CuArray(system.boundary_node)
        push!(device_arrays, d_boundary_node)
        d_base = CuArray(boundary_base)
        push!(device_arrays, d_base)
        d_initial = CuArray(initial)
        push!(device_arrays, d_initial)
        d_diagonal = CuArray(diagonal)
        push!(device_arrays, d_diagonal)
        d_right_hand_side = similar(d_base)
        push!(device_arrays, d_right_hand_side)
        d_unknown = d_initial - d_base
        push!(device_arrays, d_unknown)
        d_product = similar(d_unknown)
        push!(device_arrays, d_product)
        d_residual = similar(d_unknown)
        push!(device_arrays, d_residual)
        d_preconditioned = similar(d_unknown)
        push!(device_arrays, d_preconditioned)
        d_direction = similar(d_unknown)
        push!(device_arrays, d_direction)

        apply! = (output, input) -> _gpu_apply_coupled_laplacian!(
            output, input, system,
            d_active_linear_indices, d_active_id_by_linear,
            d_resolved_from, d_resolved_to, d_resolved_conductance,
            d_coupling_edge_terminal, d_coupling_macro_node,
            d_coupling_role, d_coupling_total_conductance,
            d_coupling_cell, d_coupling_weight, d_boundary_node)
        threads = 256
        boundary_blocks = cld(length(system.boundary_node), threads)
        @cuda threads=threads blocks=boundary_blocks _kernel_zero_coupled_boundary!(
            d_unknown, d_boundary_node)
        apply!(d_right_hand_side, d_base)
        d_right_hand_side .*= -1.0
        apply!(d_product, d_unknown)
        d_residual .= d_right_hand_side .- d_product
        @cuda threads=threads blocks=boundary_blocks _kernel_zero_coupled_boundary!(
            d_residual, d_boundary_node)
        _gpu_apply_coupled_block_jacobi!(
            d_preconditioned, d_residual, d_diagonal, system)
        copyto!(d_direction, d_preconditioned)
        residual_dot_preconditioned = dot(
            d_residual, d_preconditioned)
        isfinite(residual_dot_preconditioned) &&
            residual_dot_preconditioned >= 0.0 || error(
            "coupled GPU initial residual is nonphysical")
        initial_residual_norm = norm(d_residual)
        denominator = max(norm(d_right_hand_side), initial_residual_norm,
            eps(Float64))
        relative_residual = initial_residual_norm / denominator
        converged = relative_residual <= relative_tolerance
        iterations = 0
        CUDA.synchronize()
        started = time_ns()
        while !converged && iterations < maximum_iterations
            iterations += 1
            apply!(d_product, d_direction)
            curvature = dot(d_direction, d_product)
            isfinite(curvature) && curvature > 0.0 || error(
                "coupled GPU operator lost positive definiteness at " *
                "iteration $(iterations)")
            step = residual_dot_preconditioned / curvature
            d_unknown .+= step .* d_direction
            d_residual .-= step .* d_product
            @cuda threads=threads blocks=boundary_blocks _kernel_zero_coupled_boundary!(
                d_unknown, d_boundary_node)
            @cuda threads=threads blocks=boundary_blocks _kernel_zero_coupled_boundary!(
                d_residual, d_boundary_node)
            relative_residual = norm(d_residual) / denominator
            converged = relative_residual <= relative_tolerance
            converged && break
            _gpu_apply_coupled_block_jacobi!(
                d_preconditioned, d_residual, d_diagonal, system)
            next_dot = dot(d_residual, d_preconditioned)
            isfinite(next_dot) && next_dot >= 0.0 || error(
                "coupled GPU preconditioned residual became nonphysical")
            beta = next_dot / residual_dot_preconditioned
            d_direction .= d_preconditioned .+ beta .* d_direction
            @cuda threads=threads blocks=boundary_blocks _kernel_zero_coupled_boundary!(
                d_direction, d_boundary_node)
            residual_dot_preconditioned = next_dot
        end
        CUDA.synchronize()
        solve_seconds = (time_ns() - started) * 1.0e-9
        d_unknown .+= d_base
        pressure = Array(d_unknown)
        for position in eachindex(system.boundary_node)
            pressure[Int(system.boundary_node[position])] =
                system.boundary_pressure_pa[position]
        end
        return VascularTreeSim.CoupledPerfusionSolution(
            pressure, iterations, relative_residual, converged, :gpu,
            solve_seconds)
    finally
        for array in reverse(device_arrays)
            CUDA.unsafe_free!(array)
        end
    end
end

# ── Extension initialization ──

function __init__()
    if CUDA.functional()
        VascularTreeSim._gpu_backend[] = :cuda
        dev = CUDA.device()
        mem_gb = round(CUDA.totalmem(dev) / 1024^3; digits=1)
        println("[VascularTreeSim] CUDA extension loaded: $(CUDA.name(dev)) ($(mem_gb) GB)")
        flush(stdout)
    else
        @warn "CUDA.jl loaded but no functional GPU detected. GPU acceleration disabled."
    end
end

end # module VascularTreeSimCUDAExt
