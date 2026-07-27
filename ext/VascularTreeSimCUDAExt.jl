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

function VascularTreeSim._gpu_init_growth_collision_state(
        ax::AbstractVector{<:Real}, ay::AbstractVector{<:Real},
        az::AbstractVector{<:Real}, bx::AbstractVector{<:Real},
        by::AbstractVector{<:Real}, bz::AbstractVector{<:Real},
        radii_cm::AbstractVector{<:Real})
    segment_count = length(ax)
    all(length(values) == segment_count for values in
        (ay, az, bx, by, bz, radii_cm)) || error(
        "growth collision geometry arrays must have equal length")
    all(isfinite, ax) && all(isfinite, ay) && all(isfinite, az) &&
        all(isfinite, bx) && all(isfinite, by) && all(isfinite, bz) ||
        error("growth collision geometry must be finite")
    all(radius -> isfinite(radius) && radius > 0.0, radii_cm) ||
        error("growth collision radii must be finite and positive")

    capacity = _growth_collision_capacity(segment_count)
    arrays = ntuple(_ -> CUDA.zeros(Float64, capacity), 7)
    excluded = CUDA.zeros(UInt8, capacity)
    state = GPUGrowthCollisionState(
        CUDA.device(), arrays..., excluded, 0, capacity, ReentrantLock())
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
        radii_cm::AbstractVector{<:Real}, requested_device_count::Integer)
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
                    ax, ay, az, bx, by, bz, radii_cm)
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

    query_values = (
        Float64[point[1] for point in query_starts],
        Float64[point[2] for point in query_starts],
        Float64[point[3] for point in query_starts],
        Float64[point[1] for point in query_stops],
        Float64[point[2] for point in query_stops],
        Float64[point[3] for point in query_stops],
        query_radii_cm)
    d_queries = map(CuArray, query_values)
    d_excluded_segments = CuArray(Int32.(excluded))
    d_result = CUDA.zeros(UInt8, query_count)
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
        @cuda threads=CUDA_BLOCK_SIZE blocks=query_count _kernel_growth_queries_maybe_collide_nonlocal!(
                d_result,
                d_queries[1], d_queries[2], d_queries[3],
                d_queries[4], d_queries[5], d_queries[6], d_queries[7],
                state.d_ax, state.d_ay, state.d_az,
                state.d_bx, state.d_by, state.d_bz, state.d_radius_cm,
                state.d_excluded,
                threshold_scale, absolute_inflation_cm,
                Int32(state.n_segments))
        CUDA.synchronize()
        return BitVector(Array(d_result) .!= UInt8(0))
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
        foreach(CUDA.unsafe_free!, d_queries)
        CUDA.unsafe_free!(d_excluded_segments)
        CUDA.unsafe_free!(d_result)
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
            state.d_excluded)
        CUDA.unsafe_free!(array)
    end
    state.n_segments = 0
    state.capacity = 0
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
