"""
    Centerline extraction + GENERIC tree assembly.

Extracts centerlines from NURBS vessel surfaces and assembles them into
tree structures driven by OrganConfig (no hardcoded organ names).
"""

struct XCATCenterline
    name::String
    centers::Vector{SVector{3, Float64}}
    radii::Vector{Float64}
    axial_param::Symbol
end

struct XCATTreeConnection
    parent_segment::String
    child_segment::String
    parent_index::Int
    child_index::Int
    gap_mm::Float64
end

struct XCATCenterlineTree
    name::String
    segments::Dict{String, XCATCenterline}
    root_segment::String
    connections::Vector{XCATTreeConnection}
end

# ── Axis detection ──

function xcat_surface_axis(surface::XCATNurbsSurface;
                           closure_atol::Float64=1e-9,
                           closure_rtol::Float64=1e-5)
    closure_atol >= 0.0 || error("surface-axis closure_atol must be nonnegative")
    closure_rtol >= 0.0 || error("surface-axis closure_rtol must be nonnegative")
    pts = surface.control_points
    u_closure = mean(norm.(pts[:, 1] .- pts[:, end]))
    v_closure = mean(norm.(pts[1, :] .- pts[end, :]))
    u_step = size(pts, 2) > 1 ? mean(norm.(pts[:, 2:end] .- pts[:, 1:end-1])) : 0.0
    v_step = size(pts, 1) > 1 ? mean(norm.(pts[2:end, :] .- pts[1:end-1, :])) : 0.0
    threshold = max(closure_atol, closure_rtol * max(u_step, v_step))
    u_closed = u_closure <= threshold
    v_closed = v_closure <= threshold
    u_closed != v_closed || error(
        "Cannot determine a unique tube axis for `$(surface.name)`: " *
        "u_closure=$(u_closure), v_closure=$(v_closure), threshold=$(threshold)")
    return u_closed ? :v : :u
end

# ── Centerline extraction ──

function _xcat_ring_center_radius(ring)
    n = length(ring)
    n >= 3 || error("XCAT vessel ring must contain at least three points")
    center_mean = let acc = SVector(0.0, 0.0, 0.0)
        for p in ring
            acc += p
        end
        acc / n
    end

    area_vec = SVector(0.0, 0.0, 0.0)
    for i in 1:n
        a = ring[i] - center_mean
        b = ring[mod1(i + 1, n)] - center_mean
        area_vec += 0.5 * cross(a, b)
    end

    area = norm(area_vec)
    if area <= 1e-18
        spread = maximum(norm(p - center_mean) for p in ring)
        spread <= 1e-9 || error("XCAT vessel ring has nonzero spread but zero enclosed area")
        return center_mean, 0.0
    end

    normal = area_vec / area
    centroid_acc = SVector(0.0, 0.0, 0.0)
    signed_area = 0.0
    for i in 1:n
        a = ring[i]
        b = ring[mod1(i + 1, n)]
        tri_area_vec = 0.5 * cross(a - center_mean, b - center_mean)
        weight = dot(tri_area_vec, normal)
        centroid_acc += weight * (center_mean + a + b) / 3
        signed_area += weight
    end
    abs(signed_area) > 1e-18 || error("XCAT vessel ring has cancelling oriented area")
    center = centroid_acc / signed_area
    radius = sqrt(area / pi)
    isfinite(radius) && radius >= 0.0 || error("XCAT vessel ring radius must be finite and nonnegative")
    return center, radius
end

function _trim_centerline_caps(centers::Vector{SVector{3, Float64}},
                               radii::Vector{Float64};
                               radius_atol::Float64=1e-9,
                               radius_rtol::Float64=1e-6)
    length(centers) == length(radii) || error("centerline centers/radii length mismatch")
    radius_atol >= 0.0 || error("centerline cap radius_atol must be nonnegative")
    radius_rtol >= 0.0 || error("centerline cap radius_rtol must be nonnegative")
    all(isfinite, radii) || error("centerline radii must be finite")
    any(<(0.0), radii) && error("centerline radii must be nonnegative")
    positive = filter(>(0.0), radii)
    isempty(positive) && return centers, radii
    threshold = max(radius_atol, radius_rtol * median(positive))
    first_keep = findfirst(r -> r > threshold, radii)
    last_keep = findlast(r -> r > threshold, radii)
    (first_keep === nothing || last_keep === nothing || first_keep > last_keep) && return centers, radii
    return centers[first_keep:last_keep], radii[first_keep:last_keep]
end

function xcat_centerline_from_surface(surface::XCATNurbsSurface;
                                      circumferential_samples::Int=48,
                                      axial_samples::Union{Nothing, Int}=nothing,
                                      cap_radius_atol::Float64=1e-9,
                                      cap_radius_rtol::Float64=1e-6,
                                      axis_closure_atol::Float64=1e-9,
                                      axis_closure_rtol::Float64=1e-5)
    n_u, n_v = xcat_uv_counts(surface)
    axial = xcat_surface_axis(surface;
        closure_atol=axis_closure_atol,
        closure_rtol=axis_closure_rtol)
    if axial === :v
        n_axial = something(axial_samples, max(16, n_v * 2))
        n_circ = max(12, circumferential_samples)
        points, _, _, _ = xcat_sample_surface(surface; n_u=n_circ, n_v=n_axial, orient_outward=false)
        centers = Vector{SVector{3, Float64}}(undef, n_axial)
        radii = Vector{Float64}(undef, n_axial)
        for j in 1:n_axial
            centers[j], radii[j] = _xcat_ring_center_radius(points[j, :])
        end
        centers, radii = _trim_centerline_caps(centers, radii;
            radius_atol=cap_radius_atol,
            radius_rtol=cap_radius_rtol)
        return XCATCenterline(surface.name, centers, radii, :v)
    else
        n_axial = something(axial_samples, max(16, n_u * 2))
        n_circ = max(12, circumferential_samples)
        points, _, _, _ = xcat_sample_surface(surface; n_u=n_axial, n_v=n_circ, orient_outward=false)
        centers = Vector{SVector{3, Float64}}(undef, n_axial)
        radii = Vector{Float64}(undef, n_axial)
        for i in 1:n_axial
            centers[i], radii[i] = _xcat_ring_center_radius(points[:, i])
        end
        centers, radii = _trim_centerline_caps(centers, radii;
            radius_atol=cap_radius_atol,
            radius_rtol=cap_radius_rtol)
        return XCATCenterline(surface.name, centers, radii, :u)
    end
end

function xcat_centerline_length_mm(centerline::XCATCenterline)
    total = 0.0
    for i in 1:(length(centerline.centers) - 1)
        total += norm(centerline.centers[i + 1] - centerline.centers[i])
    end
    return total
end

function xcat_reverse_centerline(centerline::XCATCenterline)
    XCATCenterline(centerline.name, reverse(centerline.centers), reverse(centerline.radii), centerline.axial_param)
end

# ── Orientation helpers (work with arbitrary surface names) ──

function _point_to_centerline_distance(point::SVector{3, Float64}, centerline::XCATCenterline)
    minimum(norm(point - c) for c in centerline.centers)
end

function _connection_distance(a::XCATCenterline, b::XCATCenterline)
    norm(last(a.centers) - first(b.centers))
end

function _orient_root_to_anchor(centerline::XCATCenterline, anchor::XCATCenterline)
    d_start = _point_to_centerline_distance(first(centerline.centers), anchor)
    d_end = _point_to_centerline_distance(last(centerline.centers), anchor)
    d_start <= d_end ? centerline : xcat_reverse_centerline(centerline)
end

function _orient_to_previous(previous::XCATCenterline, current::XCATCenterline)
    forward = _connection_distance(previous, current)
    reversed = _connection_distance(previous, xcat_reverse_centerline(current))
    forward <= reversed ? current : xcat_reverse_centerline(current)
end

function _nearest_centerline_pair(parent::XCATCenterline, child::XCATCenterline)
    best_dist = Inf
    best_parent_idx = 1
    best_child_idx = 1
    for (i, p) in enumerate(parent.centers)
        for (j, q) in enumerate(child.centers)
            d = norm(p - q)
            if d < best_dist
                best_dist = d
                best_parent_idx = i
                best_child_idx = j
            end
        end
    end
    return best_parent_idx, best_child_idx, best_dist
end

function _orient_child_to_parent(parent::XCATCenterline, child::XCATCenterline)
    _, _, forward_dist = _nearest_centerline_pair(parent, child)
    reversed = xcat_reverse_centerline(child)
    _, _, reversed_dist = _nearest_centerline_pair(parent, reversed)
    forward_dist <= reversed_dist ? child : reversed
end

function _xcat_slice_centerline_from(centerline::XCATCenterline, start_idx::Int)
    start_idx = clamp(start_idx, 1, length(centerline.centers))
    XCATCenterline(centerline.name, centerline.centers[start_idx:end], centerline.radii[start_idx:end], centerline.axial_param)
end

function _centerline_step_scale(centerline::XCATCenterline)
    length(centerline.centers) >= 2 || return 0.0
    steps = Float64[]
    for i in 1:(length(centerline.centers) - 1)
        d = norm(centerline.centers[i + 1] - centerline.centers[i])
        d > 0.0 && push!(steps, d)
    end
    return isempty(steps) ? 0.0 : median(steps)
end

function _centerline_tail_length(centerline::XCATCenterline, start_idx::Int)
    start_idx = clamp(start_idx, 1, length(centerline.centers))
    total = 0.0
    for i in start_idx:(length(centerline.centers) - 1)
        total += norm(centerline.centers[i + 1] - centerline.centers[i])
    end
    return total
end

function _snap_connection_to_parent_endpoint(parent::XCATCenterline,
                                             child::XCATCenterline,
                                             parent_idx::Int,
                                             child_idx::Int,
                                             gap::Float64;
                                             endpoint_snap_atol_mm::Float64=1e-9,
                                             endpoint_snap_rtol::Float64=1e-6)
    endpoint_snap_atol_mm >= 0.0 || error("endpoint_snap_atol_mm must be nonnegative")
    endpoint_snap_rtol >= 0.0 || error("endpoint_snap_rtol must be nonnegative")
    isfinite(gap) && gap >= 0.0 || error("connection gap must be finite and nonnegative")
    1 <= parent_idx <= length(parent.centers) || error("parent_idx is out of bounds")
    1 <= child_idx <= length(child.centers) || error("child_idx is out of bounds")
    parent_idx == length(parent.centers) && return parent_idx, child_idx, gap

    endpoint = last(parent.centers)
    best_child_idx = child_idx
    best_gap = Inf
    for (j, q) in enumerate(child.centers)
        d = norm(endpoint - q)
        if d < best_gap
            best_gap = d
            best_child_idx = j
        end
    end
    scale = max(gap, best_gap, _centerline_step_scale(parent), _centerline_step_scale(child), 1.0)
    tolerance = max(endpoint_snap_atol_mm, endpoint_snap_rtol * scale)
    tail_length = _centerline_tail_length(parent, parent_idx)
    if tail_length <= tolerance && best_gap <= gap + tolerance
        return length(parent.centers), best_child_idx, best_gap
    end
    return parent_idx, child_idx, gap
end

function _make_tree_connection(parent::XCATCenterline, child::XCATCenterline)
    oriented_child = _orient_child_to_parent(parent, child)
    parent_idx, child_idx, gap = _nearest_centerline_pair(parent, oriented_child)
    parent_idx, child_idx, gap = _snap_connection_to_parent_endpoint(parent, oriented_child, parent_idx, child_idx, gap)
    trimmed_child = _xcat_slice_centerline_from(oriented_child, child_idx)
    connection = XCATTreeConnection(parent.name, trimmed_child.name, parent_idx, 1, gap)
    return trimmed_child, connection
end

# ── GENERIC tree assembly (config-driven) ──

"""
    build_vessel_trees(centerlines, config::OrganConfig)

Assemble centerlines into named tree structures using the vessel_trees
specification from config. Each VesselTreeSpec defines:
  - name: tree display name
  - surface_names: ordered list of XCAT surface names forming the chain
  - root_anchor_surface: surface used to orient the root segment

Returns a Dict{String, XCATCenterlineTree}.
"""
function build_vessel_trees(centerlines::AbstractVector{XCATCenterline}, config::OrganConfig)
    cmap = Dict(line.name => line for line in centerlines)

    # Find the reference surface (e.g. aorta) for root orientation
    anchor_cl = haskey(cmap, config.reference_surface) ? cmap[config.reference_surface] : nothing

    result = Dict{String, XCATCenterlineTree}()

    # If there is a reference surface, include it as a tree
    if anchor_cl !== nothing
        result[config.reference_surface] = XCATCenterlineTree(
            config.reference_surface,
            Dict(anchor_cl.name => anchor_cl),
            anchor_cl.name,
            XCATTreeConnection[],
        )
    end

    for spec in config.vessel_trees
        isempty(spec.surface_names) && continue

        # Resolve the anchor for root orientation
        root_anchor = if !isempty(spec.root_anchor_surface) && haskey(cmap, spec.root_anchor_surface)
            cmap[spec.root_anchor_surface]
        elseif anchor_cl !== nothing
            anchor_cl
        else
            nothing
        end

        # First segment: orient toward the anchor
        first_name = spec.surface_names[1]
        haskey(cmap, first_name) || continue
        root_cl = if root_anchor !== nothing
            _orient_root_to_anchor(cmap[first_name], root_anchor)
        else
            cmap[first_name]
        end

        segments = Dict{String, XCATCenterline}(root_cl.name => root_cl)
        connections = XCATTreeConnection[]

        # Chain subsequent segments
        prev = root_cl
        for k in 2:length(spec.surface_names)
            seg_name = spec.surface_names[k]
            haskey(cmap, seg_name) || continue
            oriented = _orient_to_previous(prev, cmap[seg_name])
            child_oriented, conn = _make_tree_connection(prev, oriented)
            segments[child_oriented.name] = child_oriented
            push!(connections, conn)
            prev = child_oriented
        end

        result[spec.name] = XCATCenterlineTree(spec.name, segments, root_cl.name, connections)
    end

    return result
end
