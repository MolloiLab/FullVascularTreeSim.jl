"""
    NURBS parsing — organ-agnostic.

Parses XCAT-format .nrb files into NurbsSurface structs, evaluates B-spline
surfaces, and samples surface point clouds.
"""

struct XCATNurbsSurface
    name::String
    m::Int
    n::Int
    u_knots::Vector{Float64}
    v_knots::Vector{Float64}
    control_points::Array{SVector{3, Float64}, 2}
    object_code::Vector{Int}
    patch_scale::SVector{2, Float64}
end

function XCATNurbsSurface(name::AbstractString, m::Integer, n::Integer,
                          u_knots::Vector{Float64}, v_knots::Vector{Float64},
                          control_points::Array{SVector{3, Float64}, 2})
    return XCATNurbsSurface(String(name), Int(m), Int(n), u_knots, v_knots,
                            control_points, Int[], SVector(1.0, 1.0))
end

function xcat_bounds(surface::XCATNurbsSurface)
    lo = SVector(Inf, Inf, Inf)
    hi = SVector(-Inf, -Inf, -Inf)
    for p in surface.control_points
        lo = min.(lo, p)
        hi = max.(hi, p)
    end
    return lo, hi
end

function xcat_center(surface::XCATNurbsSurface)
    acc = SVector(0.0, 0.0, 0.0)
    for p in surface.control_points
        acc += p
    end
    return acc / length(surface.control_points)
end

function xcat_group_name(surface::XCATNurbsSurface)
    return xcat_group_name(surface.name)
end

function xcat_group_name(name::AbstractString)
    base = replace(String(name), r"__patch[0-9]+$" => "")
    return replace(base, r"__occ[0-9]+$" => "")
end

function xcat_object_dict(surfaces::AbstractVector{XCATNurbsSurface})
    Dict(surface.name => surface for surface in surfaces)
end

function xcat_uv_counts(surface::XCATNurbsSurface)
    n_v, n_u = size(surface.control_points)
    return n_u, n_v
end

function xcat_degrees(surface::XCATNurbsSurface)
    n_u, n_v = xcat_uv_counts(surface)
    p_u = length(surface.u_knots) - n_u - 1
    p_v = length(surface.v_knots) - n_v - 1
    return p_u, p_v
end

function _xcat_basis(i::Int, p::Int, u::Float64, knots::Vector{Float64}, n_basis::Int)
    if p == 0
        left = knots[i]
        right = knots[i + 1]
        return ((left <= u < right) || (u == knots[end] && i == n_basis && left <= u <= right)) ? 1.0 : 0.0
    end
    left_den = knots[i + p] - knots[i]
    right_den = knots[i + p + 1] - knots[i + 1]
    left_term = 0.0
    right_term = 0.0
    if left_den > 0
        left_term = ((u - knots[i]) / left_den) * _xcat_basis(i, p - 1, u, knots, n_basis)
    end
    if right_den > 0
        right_term = ((knots[i + p + 1] - u) / right_den) * _xcat_basis(i + 1, p - 1, u, knots, n_basis)
    end
    return left_term + right_term
end

function xcat_surface_point(surface::XCATNurbsSurface, u::Real, v::Real)
    u_f = clamp(Float64(u), 0.0, 1.0)
    v_f = clamp(Float64(v), 0.0, 1.0)
    n_u, n_v = xcat_uv_counts(surface)
    p_u, p_v = xcat_degrees(surface)
    basis_u = [_xcat_basis(i, p_u, u_f, surface.u_knots, n_u) for i in 1:n_u]
    basis_v = [_xcat_basis(j, p_v, v_f, surface.v_knots, n_v) for j in 1:n_v]
    acc = SVector(0.0, 0.0, 0.0)
    @inbounds for j in 1:n_v
        b_v = basis_v[j]
        b_v == 0.0 && continue
        for i in 1:n_u
            b = b_v * basis_u[i]
            b == 0.0 && continue
            acc += b * surface.control_points[j, i]
        end
    end
    return acc
end

function _xcat_surface_normal_from_stencil(surface::XCATNurbsSurface,
                                           u::Float64,
                                           v::Float64,
                                           δ::Float64)
    u0 = max(0.0, u - δ)
    u1 = min(1.0, u + δ)
    v0 = max(0.0, v - δ)
    v1 = min(1.0, v + δ)
    (u1 > u0 && v1 > v0) || return nothing
    pu0 = xcat_surface_point(surface, u0, v)
    pu1 = xcat_surface_point(surface, u1, v)
    pv0 = xcat_surface_point(surface, u, v0)
    pv1 = xcat_surface_point(surface, u, v1)
    n = cross(pu1 - pu0, pv1 - pv0)
    n_norm = norm(n)
    isfinite(n_norm) && n_norm > 1e-12 || return nothing
    return n / n_norm
end

function xcat_surface_normal(surface::XCATNurbsSurface, u::Real, v::Real; δ::Float64=1e-4)
    δ > 0.0 || error("surface-normal finite-difference step must be positive")
    u_f = clamp(Float64(u), 0.0, 1.0)
    v_f = clamp(Float64(v), 0.0, 1.0)
    for scale in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
        h = min(scale * δ, 0.25)
        offsets = (
            (0.0, 0.0),
            ( h, 0.0), (-h, 0.0), (0.0,  h), (0.0, -h),
            ( h,  h), ( h, -h), (-h,  h), (-h, -h),
        )
        for (du, dv) in offsets
            uu = clamp(u_f + du, 0.0, 1.0)
            vv = clamp(v_f + dv, 0.0, 1.0)
            n = _xcat_surface_normal_from_stencil(surface, uu, vv, h)
            n === nothing || return n
        end
    end
    error("Cannot compute a finite surface normal for `$(surface.name)` near u=$(u_f), v=$(v_f); the local NURBS patch is degenerate")
end

function xcat_sample_surface(surface::XCATNurbsSurface; n_u::Int=80, n_v::Int=80, orient_outward::Bool=false)
    u_values = collect(range(0.0, 1.0; length=n_u))
    v_values = collect(range(0.0, 1.0; length=n_v))
    points = Array{SVector{3, Float64}, 2}(undef, n_v, n_u)
    normals = Array{SVector{3, Float64}, 2}(undef, n_v, n_u)
    for j in 1:n_v, i in 1:n_u
        u = u_values[i]
        v = v_values[j]
        points[j, i] = xcat_surface_point(surface, u, v)
        normals[j, i] = xcat_surface_normal(surface, u, v)
    end
    if orient_outward
        center = let acc = SVector(0.0, 0.0, 0.0)
            for p in points
                acc += p
            end
            acc / length(points)
        end
        for j in 1:n_v, i in 1:n_u
            if dot(normals[j, i], points[j, i] - center) < 0
                normals[j, i] = -normals[j, i]
            end
        end
    end
    return points, normals, u_values, v_values
end

function _parse_xcat_control_point(line::AbstractString)
    token = strip(line)
    parts = occursin(',', token) ? split(token, ',') : split(token)
    length(parts) >= 3 || error("Expected x/y/z control point line, got `$token`")
    return SVector(parse(Float64, parts[1]), parse(Float64, parts[2]), parse(Float64, parts[3]))
end

function _parse_xcat_knot_vector(lines::Vector{String}, idx::Int)
    knots = Float64[]
    while idx <= length(lines)
        token = strip(lines[idx])
        (token == "Control Points" || token == "U Knot Vector" || token == "V Knot Vector") && break
        isempty(token) && break
        push!(knots, parse(Float64, token))
        idx += 1
    end
    return knots, idx
end

function _reshape_xcat_control_points(points::Vector{SVector{3, Float64}}, m::Int, n::Int)
    expected = m * n
    length(points) == expected || error("Expected $expected control points, found $(length(points))")
    grid = Array{SVector{3, Float64}, 2}(undef, m, n)
    k = 1
    for u in 1:m, v in 1:n
        grid[u, v] = points[k]
        k += 1
    end
    return grid
end

function _parse_xcat_dimension(line::AbstractString, tag::AbstractString, surface_name::AbstractString)
    token = strip(line)
    occursin(":$tag", token) || error("Expected :$tag dimension for $surface_name, got `$token`")
    return parse(Int, strip(split(token, ':')[1]))
end

function _xcat_header_tokens(line::AbstractString)
    token = strip(line)
    isempty(token) && error("Expected XCAT grouped-header value, got an empty line")
    return filter(!isempty, split(token, r"[\s,]+"))
end

function _parse_xcat_object_code(line::AbstractString, surface_name::AbstractString)
    parts = _xcat_header_tokens(line)
    codes = Int[]
    for part in parts
        value = tryparse(Int, part)
        value === nothing &&
            error("Expected integer XCAT object/material code for $surface_name, got `$(strip(line))`")
        push!(codes, value)
    end
    isempty(codes) && error("Expected XCAT object/material code for $surface_name")
    return codes
end

function _parse_xcat_patch_scale(line::AbstractString, surface_name::AbstractString)
    parts = _xcat_header_tokens(line)
    length(parts) in (1, 2) ||
        error("Expected one or two XCAT patch scale values for $surface_name, got `$(strip(line))`")
    values = Float64[]
    for part in parts
        value = tryparse(Float64, part)
        value === nothing &&
            error("Expected numeric XCAT patch scale for $surface_name, got `$(strip(line))`")
        (isfinite(value) && value > 0.0) ||
            error("XCAT patch scale for $surface_name must be finite and positive, got `$(strip(line))`")
        push!(values, value)
    end
    return length(values) == 1 ? SVector(values[1], values[1]) : SVector(values[1], values[2])
end

function parse_xcat_nrb(path::AbstractString)
    lines = readlines(path)
    surfaces = XCATNurbsSurface[]
    i = 1
    while i <= length(lines)
        name = strip(lines[i])
        if isempty(name)
            i += 1
            continue
        end
        if i + 2 > length(lines) || !occursin(":M", strip(lines[i + 1])) || !occursin(":N", strip(lines[i + 2]))
            i += 1
            continue
        end
        m = parse(Int, strip(split(strip(lines[i + 1]), ':')[1]))
        n = parse(Int, strip(split(strip(lines[i + 2]), ':')[1]))
        i += 3
        strip(lines[i]) == "U Knot Vector" || error("Expected U Knot Vector after $name")
        i += 1
        u_knots, i = _parse_xcat_knot_vector(lines, i)
        strip(lines[i]) == "V Knot Vector" || error("Expected V Knot Vector after U knots for $name")
        i += 1
        v_knots, i = _parse_xcat_knot_vector(lines, i)
        strip(lines[i]) == "Control Points" || error("Expected Control Points for $name")
        i += 1
        n_points = m * n
        points = Vector{SVector{3, Float64}}(undef, n_points)
        for k in 1:n_points
            points[k] = _parse_xcat_control_point(lines[i])
            i += 1
        end
        control_points = _reshape_xcat_control_points(points, m, n)
        push!(surfaces, XCATNurbsSurface(name, m, n, u_knots, v_knots, control_points))
    end
    return surfaces
end

"""
    parse_xcat_grouped_nrb(path) -> Vector{XCATNurbsSurface}

Parse grouped XCAT NRB files where each anatomical object is written as:

```
object_name
material_or_object_code[,subcode]
patch_scale_or_weight[,patch_scale_or_weight]
M :M
N :N
...
```

The provided thigh-muscle NRB uses one NURBS patch per object. Repeated object
names get an `__occNNN` component so surface names remain unique.
Grouped object/material codes and patch-scale metadata are preserved on
`XCATNurbsSurface`. Geometry is evaluated from the stored control points and
knot vectors; the grouped patch-scale line is validated as input metadata
rather than silently treated as a fitted geometric transform.
"""
function parse_xcat_grouped_nrb(path::AbstractString)
    lines = readlines(path)
    surfaces = XCATNurbsSurface[]
    object_counts = Dict{String, Int}()
    i = 1

    while i <= length(lines)
        while i <= length(lines) && isempty(strip(lines[i]))
            i += 1
        end
        i <= length(lines) || break
        object_name = strip(lines[i])
        isempty(object_name) && continue
        startswith(lowercase(object_name), "tmod_") && break

        if i + 4 > length(lines) ||
           !occursin(":M", strip(lines[i + 3])) ||
           !occursin(":N", strip(lines[i + 4]))
            # This is not a grouped object header; keep scanning.
            i += 1
            continue
        end

        object_code = _parse_xcat_object_code(lines[i + 1], object_name)
        patch_scale = _parse_xcat_patch_scale(lines[i + 2], object_name)

        occurrence = get(object_counts, object_name, 0) + 1
        object_counts[object_name] = occurrence
        surface_name = occurrence == 1 ? object_name :
            "$(object_name)__occ$(lpad(string(occurrence), 3, '0'))"
        i += 3

        i + 1 <= length(lines) || error("Unexpected EOF while reading dimensions for $surface_name")
        m = _parse_xcat_dimension(lines[i], "M", surface_name)
        n = _parse_xcat_dimension(lines[i + 1], "N", surface_name)
        i += 2

        i <= length(lines) && strip(lines[i]) == "U Knot Vector" ||
            error("Expected U Knot Vector after $surface_name")
        i += 1
        u_knots, i = _parse_xcat_knot_vector(lines, i)

        i <= length(lines) && strip(lines[i]) == "V Knot Vector" ||
            error("Expected V Knot Vector after U knots for $surface_name")
        i += 1
        v_knots, i = _parse_xcat_knot_vector(lines, i)

        i <= length(lines) && strip(lines[i]) == "Control Points" ||
            error("Expected Control Points for $surface_name")
        i += 1

        n_points = m * n
        points = Vector{SVector{3, Float64}}(undef, n_points)
        for k in 1:n_points
            i <= length(lines) || error("Unexpected EOF while reading control points for $surface_name")
            points[k] = _parse_xcat_control_point(lines[i])
            i += 1
        end

        control_points = _reshape_xcat_control_points(points, m, n)
        push!(surfaces, XCATNurbsSurface(surface_name, m, n, u_knots, v_knots,
                                         control_points, object_code, patch_scale))
    end

    return surfaces
end
