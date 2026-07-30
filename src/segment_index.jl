"""
    SegmentSpatialIndex — acceleration structure for nearest-segment queries.

Partitions 3-D space into a uniform grid. Each cell stores the indices of segments
whose bounding box overlaps that cell. Turns O(N_segments) brute-force scans into
O(~k) lookups where k is the number of segments in nearby cells.
"""

mutable struct SegmentCandidateWorkspace
    marks::Vector{UInt32}
    epoch::UInt32
    candidates::Vector{Int}
    lock::ReentrantLock
end

SegmentCandidateWorkspace(segment_count::Int) = SegmentCandidateWorkspace(
    zeros(UInt32, segment_count), UInt32(0), Int[], ReentrantLock())

struct SegmentSpatialIndex
    cell_size::Float64
    origin::NTuple{3, Float64}
    dims::NTuple{3, Int}
    cells::Vector{Vector{Int}}   # flat array, index = _seg_cell_linear_idx
    # Pre-extracted segment endpoint arrays (SoA layout for cache friendliness)
    ax::Vector{Float64}
    ay::Vector{Float64}
    az::Vector{Float64}
    bx::Vector{Float64}
    by::Vector{Float64}
    bz::Vector{Float64}
    padding_cm::Vector{Float64}  # optional per-segment broad-phase padding
    query_workspaces::Vector{SegmentCandidateWorkspace}
end

function _seg_cell_idx(idx::SegmentSpatialIndex, x::Float64, y::Float64, z::Float64)
    ix = clamp(floor(Int, (x - idx.origin[1]) / idx.cell_size) + 1, 1, idx.dims[1])
    iy = clamp(floor(Int, (y - idx.origin[2]) / idx.cell_size) + 1, 1, idx.dims[2])
    iz = clamp(floor(Int, (z - idx.origin[3]) / idx.cell_size) + 1, 1, idx.dims[3])
    return ix, iy, iz
end

@inline function _seg_linear_idx(idx::SegmentSpatialIndex, ix::Int, iy::Int, iz::Int)
    return ix + (iy - 1) * idx.dims[1] + (iz - 1) * idx.dims[1] * idx.dims[2]
end

function _segment_index_max_ring(idx::SegmentSpatialIndex, cx::Int, cy::Int, cz::Int)
    return max(cx - 1, idx.dims[1] - cx,
               cy - 1, idx.dims[2] - cy,
               cz - 1, idx.dims[3] - cz)
end

function _segment_index_unvisited_distance2(idx::SegmentSpatialIndex,
                                            cx::Int, cy::Int, cz::Int, ring::Int,
                                            x::Float64, y::Float64, z::Float64)
    lo_x = max(1, cx - ring); hi_x = min(idx.dims[1], cx + ring)
    lo_y = max(1, cy - ring); hi_y = min(idx.dims[2], cy + ring)
    lo_z = max(1, cz - ring); hi_z = min(idx.dims[3], cz + ring)
    cs = idx.cell_size
    lower2 = Inf
    if lo_x > 1
        lower2 = min(lower2, max(x - (idx.origin[1] + (lo_x - 1) * cs), 0.0)^2)
    end
    if hi_x < idx.dims[1]
        lower2 = min(lower2, max(idx.origin[1] + hi_x * cs - x, 0.0)^2)
    end
    if lo_y > 1
        lower2 = min(lower2, max(y - (idx.origin[2] + (lo_y - 1) * cs), 0.0)^2)
    end
    if hi_y < idx.dims[2]
        lower2 = min(lower2, max(idx.origin[2] + hi_y * cs - y, 0.0)^2)
    end
    if lo_z > 1
        lower2 = min(lower2, max(z - (idx.origin[3] + (lo_z - 1) * cs), 0.0)^2)
    end
    if hi_z < idx.dims[3]
        lower2 = min(lower2, max(idx.origin[3] + hi_z * cs - z, 0.0)^2)
    end
    return lower2
end

"""
    build_segment_index(tree::GrowthTree; cell_size=0.0,
                        segment_padding_cm=nothing,
                        spatial_bounds_cm=nothing) -> SegmentSpatialIndex

Build a spatial index over all segments in the tree. If `cell_size` is 0,
auto-computes a reasonable cell size based on mean segment length. Optional
per-segment padding expands each indexed bounding box without changing exact
centerline distances; this supports complete finite-radius capsule broad phases.
`spatial_bounds_cm=(lo=..., hi=...)` reserves a finite grid envelope for known
future construction so incremental insertion does not repeatedly rebuild the
index as the tree expands within that envelope.
"""
function build_segment_index(tree::GrowthTree; cell_size::Float64=0.0,
                             segment_padding_cm=nothing,
                             spatial_bounds_cm=nothing)
    nseg = length(tree.segment_start)
    nseg == 0 && return _empty_segment_index()
    padding_cm = segment_padding_cm === nothing ? zeros(Float64, nseg) :
        Float64[value for value in segment_padding_cm]
    length(padding_cm) == nseg ||
        error("segment_padding_cm must have one value per tree segment")
    all(isfinite(value) && value >= 0.0 for value in padding_cm) ||
        error("segment_padding_cm values must be finite and nonnegative")
    reserved_lo = nothing
    reserved_hi = nothing
    if spatial_bounds_cm !== nothing
        hasproperty(spatial_bounds_cm, :lo) &&
            hasproperty(spatial_bounds_cm, :hi) || error(
            "spatial_bounds_cm must provide `lo` and `hi`")
        reserved_lo = SVector{3, Float64}(spatial_bounds_cm.lo)
        reserved_hi = SVector{3, Float64}(spatial_bounds_cm.hi)
        all(isfinite, reserved_lo) && all(isfinite, reserved_hi) &&
            all(reserved_lo .< reserved_hi) || error(
            "segment-index spatial bounds must be finite with lo < hi")
    end

    # Extract endpoints into SoA arrays
    ax = Vector{Float64}(undef, nseg)
    ay = Vector{Float64}(undef, nseg)
    az = Vector{Float64}(undef, nseg)
    bx = Vector{Float64}(undef, nseg)
    by = Vector{Float64}(undef, nseg)
    bz = Vector{Float64}(undef, nseg)

    x_min = Inf; y_min = Inf; z_min = Inf
    x_max = -Inf; y_max = -Inf; z_max = -Inf
    total_len = 0.0

    for s in 1:nseg
        a = tree.vertices[tree.segment_start[s]]
        b = tree.vertices[tree.segment_end[s]]
        padding = padding_cm[s]
        ax[s] = a[1]; ay[s] = a[2]; az[s] = a[3]
        bx[s] = b[1]; by[s] = b[2]; bz[s] = b[3]
        x_min = min(x_min, a[1] - padding, b[1] - padding)
        x_max = max(x_max, a[1] + padding, b[1] + padding)
        y_min = min(y_min, a[2] - padding, b[2] - padding)
        y_max = max(y_max, a[2] + padding, b[2] + padding)
        z_min = min(z_min, a[3] - padding, b[3] - padding)
        z_max = max(z_max, a[3] + padding, b[3] + padding)
        total_len += sqrt((b[1]-a[1])^2 + (b[2]-a[2])^2 + (b[3]-a[3])^2)
    end
    if reserved_lo !== nothing
        x_min = min(x_min, reserved_lo[1])
        y_min = min(y_min, reserved_lo[2])
        z_min = min(z_min, reserved_lo[3])
        x_max = max(x_max, reserved_hi[1])
        y_max = max(y_max, reserved_hi[2])
        z_max = max(z_max, reserved_hi[3])
    end

    mean_len = total_len / nseg
    cs = cell_size > 0 ? cell_size : max(mean_len * 3.0, 0.01)

    pad = cs
    origin = (x_min - pad, y_min - pad, z_min - pad)
    dims = (
        max(1, ceil(Int, (x_max - x_min + 2pad) / cs)),
        max(1, ceil(Int, (y_max - y_min + 2pad) / cs)),
        max(1, ceil(Int, (z_max - z_min + 2pad) / cs)),
    )

    n_cells = dims[1] * dims[2] * dims[3]
    cells = [Int[] for _ in 1:n_cells]

    query_workspaces = [SegmentCandidateWorkspace(nseg)
        for _ in 1:max(Threads.nthreads(), 1)]
    idx = SegmentSpatialIndex(
        cs, origin, dims, cells, ax, ay, az, bx, by, bz, padding_cm,
        query_workspaces)

    # Insert each segment into all cells its bounding box overlaps
    for s in 1:nseg
        padding = padding_cm[s]
        lo_x = min(ax[s], bx[s]) - padding
        hi_x = max(ax[s], bx[s]) + padding
        lo_y = min(ay[s], by[s]) - padding
        hi_y = max(ay[s], by[s]) + padding
        lo_z = min(az[s], bz[s]) - padding
        hi_z = max(az[s], bz[s]) + padding

        ix0, iy0, iz0 = _seg_cell_idx(idx, lo_x, lo_y, lo_z)
        ix1, iy1, iz1 = _seg_cell_idx(idx, hi_x, hi_y, hi_z)

        for iz in iz0:iz1, iy in iy0:iy1, ix in ix0:ix1
            push!(cells[_seg_linear_idx(idx, ix, iy, iz)], s)
        end
    end

    return idx
end

function _empty_segment_index()
    return SegmentSpatialIndex(1.0, (0.0, 0.0, 0.0), (1, 1, 1),
        [Int[]], Float64[], Float64[], Float64[], Float64[], Float64[], Float64[],
        Float64[], [SegmentCandidateWorkspace(0)
            for _ in 1:max(Threads.nthreads(), 1)])
end

"""
    _segment_index_aabb_candidates(idx, lo, hi) -> Vector{Int}

Return every indexed segment whose centerline bounding box may intersect the
closed axis-aligned query box. Segments can occupy several grid cells, so the
result is deduplicated and sorted for deterministic downstream geometry checks.
"""
function _segment_index_aabb_candidates(
        idx::SegmentSpatialIndex,
        lo::SVector{3, Float64},
        hi::SVector{3, Float64})
    isempty(idx.ax) && return Int[]
    all(lo .<= hi) || error("segment-index AABB lower bounds must not exceed upper bounds")

    grid_lo = SVector{3, Float64}(idx.origin)
    grid_hi = grid_lo + idx.cell_size * SVector{3, Float64}(idx.dims)
    any(hi .< grid_lo) && return Int[]
    any(lo .> grid_hi) && return Int[]

    clipped_lo = max.(lo, grid_lo)
    clipped_hi = min.(hi, grid_hi)
    ix0, iy0, iz0 = _seg_cell_idx(idx, clipped_lo...)
    ix1, iy1, iz1 = _seg_cell_idx(idx, clipped_hi...)
    workspace = idx.query_workspaces[
        min(Threads.threadid(), length(idx.query_workspaces))]
    lock(workspace.lock)
    try
        segment_count = length(idx.ax)
        old_mark_count = length(workspace.marks)
        if old_mark_count < segment_count
            resize!(workspace.marks, segment_count)
            fill!(@view(workspace.marks[(old_mark_count + 1):segment_count]),
                UInt32(0))
        end
        if workspace.epoch == typemax(UInt32)
            fill!(workspace.marks, UInt32(0))
            workspace.epoch = UInt32(1)
        else
            workspace.epoch += UInt32(1)
        end
        empty!(workspace.candidates)
        epoch = workspace.epoch
        for iz in iz0:iz1, iy in iy0:iy1, ix in ix0:ix1
            for segment in idx.cells[_seg_linear_idx(idx, ix, iy, iz)]
                workspace.marks[segment] == epoch && continue
                workspace.marks[segment] = epoch
                push!(workspace.candidates, segment)
            end
        end
        sort!(workspace.candidates)
        return copy(workspace.candidates)
    finally
        unlock(workspace.lock)
    end
end

"""
    _indexed_segment_distance(idx, px, py, pz) -> Float64

Find the minimum distance from point (px,py,pz) to any segment in the index.
Searches expanding rings of cells until a guaranteed minimum is found.
"""
function _indexed_segment_distance(idx::SegmentSpatialIndex, px::Float64, py::Float64, pz::Float64)
    isempty(idx.ax) && return Inf

    cix, ciy, ciz = _seg_cell_idx(idx, px, py, pz)
    best_d2 = Inf
    max_ring = _segment_index_max_ring(idx, cix, ciy, ciz)

    # Search expanding rings and stop only when the unvisited-cell lower bound
    # proves that no unseen segment bounding box can improve the result.
    for ring in 0:max_ring

        for dz in -ring:ring
            iz = ciz + dz
            (iz < 1 || iz > idx.dims[3]) && continue
            for dy in -ring:ring
                iy = ciy + dy
                (iy < 1 || iy > idx.dims[2]) && continue
                for dx in -ring:ring
                    # Only process cells on the current ring shell
                    (max(abs(dx), abs(dy), abs(dz)) != ring) && continue
                    ix = cix + dx
                    (ix < 1 || ix > idx.dims[1]) && continue

                    cell = idx.cells[_seg_linear_idx(idx, ix, iy, iz)]
                    for s in cell
                        d2 = _point_seg_dist2(idx, s, px, py, pz)
                        d2 < best_d2 && (best_d2 = d2)
                    end
                end
            end
        end
        best_d2 < _segment_index_unvisited_distance2(
            idx, cix, ciy, ciz, ring, px, py, pz) && break
    end

    return sqrt(best_d2)
end

"""
    _point_seg_dist2(idx, s, px, py, pz) -> Float64

Squared distance from point to segment s (inlined for speed).
"""
@inline function _point_seg_dist2(idx::SegmentSpatialIndex, s::Int,
                                   px::Float64, py::Float64, pz::Float64)
    abx = idx.bx[s] - idx.ax[s]
    aby = idx.by[s] - idx.ay[s]
    abz = idx.bz[s] - idx.az[s]
    apx = px - idx.ax[s]
    apy = py - idx.ay[s]
    apz = pz - idx.az[s]
    denom = abx*abx + aby*aby + abz*abz
    if denom <= DEGENERATE_SEGMENT_LENGTH2_CM
        return apx*apx + apy*apy + apz*apz
    end
    t = clamp((apx*abx + apy*aby + apz*abz) / denom, 0.0, 1.0)
    dx = apx - t * abx
    dy = apy - t * aby
    dz = apz - t * abz
    return dx*dx + dy*dy + dz*dz
end

@inline function _point_seg_projection_info(idx::SegmentSpatialIndex, s::Int,
                                            px::Float64, py::Float64, pz::Float64)
    abx = idx.bx[s] - idx.ax[s]
    aby = idx.by[s] - idx.ay[s]
    abz = idx.bz[s] - idx.az[s]
    apx = px - idx.ax[s]
    apy = py - idx.ay[s]
    apz = pz - idx.az[s]
    denom = abx*abx + aby*aby + abz*abz
    t = denom <= DEGENERATE_SEGMENT_LENGTH2_CM ? 0.0 : clamp((apx*abx + apy*aby + apz*abz) / denom, 0.0, 1.0)
    qx = idx.ax[s] + t * abx
    qy = idx.ay[s] + t * aby
    qz = idx.az[s] + t * abz
    dx = px - qx
    dy = py - qy
    dz = pz - qz
    return dx*dx + dy*dy + dz*dz, t, qx, qy, qz
end

function _indexed_nearest_segment_projection(idx::SegmentSpatialIndex,
                                             point::SVector{3, Float64};
                                             excluded_segments=nothing)
    isempty(idx.ax) && return 0, 0.0, point, Inf
    px, py, pz = point
    cix, ciy, ciz = _seg_cell_idx(idx, px, py, pz)
    best_d2 = Inf
    best_seg = 0
    best_t = 0.0
    best_q = point
    max_ring = _segment_index_max_ring(idx, cix, ciy, ciz)

    for ring in 0:max_ring

        for dz in -ring:ring
            iz = ciz + dz
            (iz < 1 || iz > idx.dims[3]) && continue
            for dy in -ring:ring
                iy = ciy + dy
                (iy < 1 || iy > idx.dims[2]) && continue
                for dx in -ring:ring
                    max(abs(dx), abs(dy), abs(dz)) == ring || continue
                    ix = cix + dx
                    (ix < 1 || ix > idx.dims[1]) && continue

                    cell = idx.cells[_seg_linear_idx(idx, ix, iy, iz)]
                    for s in cell
                        excluded_segments !== nothing &&
                            s in excluded_segments && continue
                        d2, t, qx, qy, qz = _point_seg_projection_info(idx, s, px, py, pz)
                        if d2 < best_d2
                            best_d2 = d2
                            best_seg = s
                            best_t = t
                            best_q = SVector(qx, qy, qz)
                        end
                    end
                end
            end
        end
        best_d2 < _segment_index_unvisited_distance2(
            idx, cix, ciy, ciz, ring, px, py, pz) && break
    end

    best_seg == 0 && return 0, 0.0, point, Inf
    return best_seg, best_t, best_q, sqrt(best_d2)
end

"""
Return the exact nearest `maximum_candidates` segment projections satisfying
`accept_segment(segment, connector_length_cm)`. Grid cells may contain the same
segment more than once, so segment ids are deduplicated before ranking. The
expanding search stops only when the grid-distance lower bound proves that no
unvisited cell can improve the retained set. `maximum_accepted_distance_cm`
may provide a proven upper bound for the acceptance predicate; fewer than
`maximum_candidates` are returned when no unseen segment can satisfy it.
"""
function _indexed_nearest_segment_projection_candidates(
        idx::SegmentSpatialIndex, point::SVector{3, Float64};
        maximum_candidates::Int,
        maximum_accepted_distance_cm::Float64=Inf,
        excluded_segments=nothing,
        accept_segment=(segment, connector_length_cm) -> true)
    maximum_candidates >= 1 || error(
        "maximum segment projection candidates must be positive")
    (isfinite(maximum_accepted_distance_cm) &&
        maximum_accepted_distance_cm >= 0.0) ||
        maximum_accepted_distance_cm == Inf || error(
            "maximum accepted projection distance must be nonnegative or Inf")
    isempty(idx.ax) && return NamedTuple[]
    px, py, pz = point
    cix, ciy, ciz = _seg_cell_idx(idx, px, py, pz)
    max_ring = _segment_index_max_ring(idx, cix, ciy, ciz)
    seen = BitSet()
    candidates = NamedTuple[]

    for ring in 0:max_ring
        for dz in -ring:ring
            iz = ciz + dz
            (iz < 1 || iz > idx.dims[3]) && continue
            for dy in -ring:ring
                iy = ciy + dy
                (iy < 1 || iy > idx.dims[2]) && continue
                for dx in -ring:ring
                    max(abs(dx), abs(dy), abs(dz)) == ring || continue
                    ix = cix + dx
                    (ix < 1 || ix > idx.dims[1]) && continue
                    cell = idx.cells[_seg_linear_idx(idx, ix, iy, iz)]
                    for segment in cell
                        segment in seen && continue
                        push!(seen, segment)
                        excluded_segments !== nothing &&
                            segment in excluded_segments && continue
                        d2, t, qx, qy, qz = _point_seg_projection_info(
                            idx, segment, px, py, pz)
                        connector_length_cm = sqrt(d2)
                        accept_segment(segment, connector_length_cm) || continue
                        push!(candidates, (
                            segment=segment,
                            fraction=t,
                            projection=SVector(qx, qy, qz),
                            distance_cm=connector_length_cm,
                            distance2_cm2=d2,
                        ))
                    end
                end
            end
        end
        sort!(candidates; by=item ->
            (item.distance2_cm2, item.segment))
        length(candidates) > maximum_candidates &&
            resize!(candidates, maximum_candidates)
        unvisited_lower2 = _segment_index_unvisited_distance2(
            idx, cix, ciy, ciz, ring, px, py, pz)
        if length(candidates) == maximum_candidates
            candidates[end].distance2_cm2 < unvisited_lower2 && break
        end
        if isfinite(maximum_accepted_distance_cm)
            distance_guard = maximum_accepted_distance_cm *
                (1.0 + 64.0 * eps(Float64))
            unvisited_lower2 > distance_guard^2 && break
        end
    end
    return candidates
end

function _refresh_segment_index_segment!(idx::SegmentSpatialIndex, tree::GrowthTree, seg_id::Int)
    (seg_id <= 0 || seg_id > length(idx.ax)) && return idx
    a = tree.vertices[tree.segment_start[seg_id]]
    b = tree.vertices[tree.segment_end[seg_id]]
    idx.ax[seg_id] = a[1]; idx.ay[seg_id] = a[2]; idx.az[seg_id] = a[3]
    idx.bx[seg_id] = b[1]; idx.by[seg_id] = b[2]; idx.bz[seg_id] = b[3]
    return idx
end

function _find_growth_anchor_indexed(tree::GrowthTree, idx::SegmentSpatialIndex,
                                     point::SVector{3, Float64};
                                     split_range=(0.0, 1.0),
                                     terminal_bifurcation_split_fraction::Float64=0.5,
                                     excluded_segments=nothing)
    split_range = _validate_anchor_split_range(split_range)
    seg_id, t, proj, _ = _indexed_nearest_segment_projection(
        idx, point; excluded_segments=excluded_segments)
    if seg_id == 0
        return GrowthAnchor(tree.root_vertex, 0, tree.vertices[tree.root_vertex])
    end
    return _growth_anchor_from_projection(tree, seg_id, t, proj, point;
        split_range=split_range,
        terminal_bifurcation_split_fraction=terminal_bifurcation_split_fraction)
end

function _choose_anchor_vertex_indexed!(tree::GrowthTree, idx::SegmentSpatialIndex,
                                        point::SVector{3, Float64};
                                        split_range=(0.0, 1.0),
                                        terminal_bifurcation_split_fraction::Float64=0.5)
    anchor = _find_growth_anchor_indexed(tree, idx, point;
        split_range=split_range,
        terminal_bifurcation_split_fraction=terminal_bifurcation_split_fraction)
    old_nseg = length(tree.segment_start)
    vertex = _commit_growth_anchor!(tree, anchor)
    if anchor.segment != 0 && old_nseg < length(tree.segment_start)
        seg_id = anchor.segment
        _refresh_segment_index_segment!(idx, tree, seg_id)
        update_segment_index!(idx, tree, old_nseg + 1)
    end
    return vertex, tree.vertices[vertex]
end

"""
    update_segment_index!(idx, tree, seg_start_idx) -> SegmentSpatialIndex

Incrementally add new segments (from seg_start_idx to end) to the index.
If the new segments are outside the current bounding box, rebuilds entirely.
"""
function update_segment_index!(idx::SegmentSpatialIndex, tree::GrowthTree, seg_start_idx::Int)
    nseg = length(tree.segment_start)
    seg_start_idx > nseg && return idx
    any(>(0.0), idx.padding_cm) &&
        error("A radius-padded segment index is immutable; rebuild it after tree growth")

    # Check if new segments fit within existing grid
    needs_rebuild = false
    for s in seg_start_idx:nseg
        a = tree.vertices[tree.segment_start[s]]
        b = tree.vertices[tree.segment_end[s]]
        for p in (a, b)
            ix = floor(Int, (p[1] - idx.origin[1]) / idx.cell_size) + 1
            iy = floor(Int, (p[2] - idx.origin[2]) / idx.cell_size) + 1
            iz = floor(Int, (p[3] - idx.origin[3]) / idx.cell_size) + 1
            if ix < 1 || ix > idx.dims[1] || iy < 1 || iy > idx.dims[2] || iz < 1 || iz > idx.dims[3]
                needs_rebuild = true
                break
            end
        end
        needs_rebuild && break
    end

    needs_rebuild && return build_segment_index(tree)

    # Incremental update: extend SoA arrays and insert into cells
    old_nseg = length(idx.ax)
    resize!(idx.ax, nseg); resize!(idx.ay, nseg); resize!(idx.az, nseg)
    resize!(idx.bx, nseg); resize!(idx.by, nseg); resize!(idx.bz, nseg)
    resize!(idx.padding_cm, nseg)

    for s in seg_start_idx:nseg
        a = tree.vertices[tree.segment_start[s]]
        b = tree.vertices[tree.segment_end[s]]
        idx.ax[s] = a[1]; idx.ay[s] = a[2]; idx.az[s] = a[3]
        idx.bx[s] = b[1]; idx.by[s] = b[2]; idx.bz[s] = b[3]
        idx.padding_cm[s] = 0.0

        lo_x = min(a[1], b[1]); hi_x = max(a[1], b[1])
        lo_y = min(a[2], b[2]); hi_y = max(a[2], b[2])
        lo_z = min(a[3], b[3]); hi_z = max(a[3], b[3])

        ix0, iy0, iz0 = _seg_cell_idx(idx, lo_x, lo_y, lo_z)
        ix1, iy1, iz1 = _seg_cell_idx(idx, hi_x, hi_y, hi_z)

        for iz in iz0:iz1, iy in iy0:iy1, ix in ix0:ix1
            push!(idx.cells[_seg_linear_idx(idx, ix, iy, iz)], s)
        end
    end

    return idx
end

"""
    _rollback_segment_index_append!(idx, retained_segment_count)

Remove an append-only speculative suffix from a segment index without scanning
the full cell lattice. `update_segment_index!` inserts new segment identifiers
in monotonically increasing order, so every speculative identifier is a suffix
of each cell it touches. The touched cells are reconstructed exactly from the
stored segment AABBs before the SoA arrays are shortened.

This operation deliberately does not restore endpoint coordinates of retained
segments. A caller that speculatively split an existing segment must first
roll back the tree and then call `_refresh_segment_index_segment!` for that
segment. Retained cell membership remains conservative because splitting only
shortens the original segment; the original pre-split cells were never
removed.
"""
function _rollback_segment_index_append!(
        idx::SegmentSpatialIndex, retained_segment_count::Int)
    indexed_segment_count = length(idx.ax)
    0 <= retained_segment_count <= indexed_segment_count || error(
        "segment-index rollback retained count is out of bounds")
    lengths = (
        length(idx.ay), length(idx.az),
        length(idx.bx), length(idx.by), length(idx.bz),
        length(idx.padding_cm))
    all(==(indexed_segment_count), lengths) || error(
        "segment-index rollback found inconsistent SoA lengths")
    retained_segment_count == indexed_segment_count && return idx

    touched_cells = BitSet()
    for segment in (retained_segment_count + 1):indexed_segment_count
        padding = idx.padding_cm[segment]
        lo_x = min(idx.ax[segment], idx.bx[segment]) - padding
        hi_x = max(idx.ax[segment], idx.bx[segment]) + padding
        lo_y = min(idx.ay[segment], idx.by[segment]) - padding
        hi_y = max(idx.ay[segment], idx.by[segment]) + padding
        lo_z = min(idx.az[segment], idx.bz[segment]) - padding
        hi_z = max(idx.az[segment], idx.bz[segment]) + padding
        ix0, iy0, iz0 = _seg_cell_idx(idx, lo_x, lo_y, lo_z)
        ix1, iy1, iz1 = _seg_cell_idx(idx, hi_x, hi_y, hi_z)
        for iz in iz0:iz1, iy in iy0:iy1, ix in ix0:ix1
            push!(touched_cells, _seg_linear_idx(idx, ix, iy, iz))
        end
    end

    for cell_index in touched_cells
        cell = idx.cells[cell_index]
        while !isempty(cell) && last(cell) > retained_segment_count
            pop!(cell)
        end
        any(>(retained_segment_count), cell) && error(
            "segment-index append rollback found a non-suffix insertion")
    end

    resize!(idx.ax, retained_segment_count)
    resize!(idx.ay, retained_segment_count)
    resize!(idx.az, retained_segment_count)
    resize!(idx.bx, retained_segment_count)
    resize!(idx.by, retained_segment_count)
    resize!(idx.bz, retained_segment_count)
    resize!(idx.padding_cm, retained_segment_count)
    for workspace in idx.query_workspaces
        lock(workspace.lock)
        try
            length(workspace.marks) > retained_segment_count &&
                resize!(workspace.marks, retained_segment_count)
            empty!(workspace.candidates)
        finally
            unlock(workspace.lock)
        end
    end
    return idx
end
