"""
Finite-volume arterial/venous microvascular support coupled to resolved trees.

The graph is a homogenized perfusion model, not a reconstruction of individual
capillaries. Every active myocardial voxel contributes one arterial and one
venous pressure node. Six-face Darcy edges provide lateral redistribution and
one local exchange edge transfers flow from arterial to venous pressure.
"""

# Diagnostic fallback only. Production configurations must record an explicit
# morphometry- or image-derived permeability for each transit compartment.
# The value below is the random-isotropic cylinder estimate for 80 um
# arterioles at 15 mm/mm^3 length density:
#
#     K = pi * (40 um)^4 * (15 mm/mm^3) / 24.
#
# It is deliberately not the much smaller capillary-cylinder permeability:
# capillary morphometry controls local arterial-to-venous exchange, whereas
# the Darcy face fluxes represent lateral transport through the unresolved
# pre-arteriolar/arteriolar and post-capillary/venular plexuses.
const _DEFAULT_ISOTROPIC_TRANSIT_PERMEABILITY_M2 =
    5.02654824574367e-12

Base.@kwdef struct MicrovascularPerfusionParameters
    # Intrinsic permeability of the unresolved arterial and venous transit
    # plexuses. These are population priors and require sensitivity/calibration;
    # they are not measurements from XCAT.
    arterial_permeability_m2::Float64 =
        _DEFAULT_ISOTROPIC_TRANSIT_PERMEABILITY_M2
    venous_permeability_m2::Float64 =
        _DEFAULT_ISOTROPIC_TRANSIT_PERMEABILITY_M2
    plasma_viscosity_pa_s::Float64 = 1.2e-3
    discharge_hematocrit::Float64 = 0.45
    representative_microvessel_diameter_cm::Float64 = 6.2e-4

    myocardial_density_g_per_cm3::Float64 = 1.055
    resting_perfusion_ml_min_g::Float64 = 0.8
    arterial_interface_pressure_mmhg::Float64 = 32.0
    venous_interface_pressure_mmhg::Float64 = 18.0
    capillary_resistance_fraction::Float64 = 0.30

    provenance::String =
        "two-compartment Darcy finite volume; random-isotropic arteriolar transit prior; Pries-1992 viscosity; declared resting perfusion"
end

"""
Compact two-compartment finite-volume graph.

`active_linear_indices[cell]` maps a cell id to the source-domain linear voxel
index. `active_id_by_linear[linear]` is zero outside the myocardium and the
one-based cell id inside. Positive-axis face edges are stored once and shared
by the arterial and venous compartments; their role-specific conductance is a
three-value axis table because the first implementation is uniform/isotropic.
"""
struct MicrovascularPerfusionGraph
    domain_dims::NTuple{3, Int}
    origin_cm::SVector{3, Float64}
    spacing_cm::SVector{3, Float64}
    active_linear_indices::Vector{Int32}
    active_id_by_linear::Vector{Int32}
    face_from::Vector{Int32}
    face_to::Vector{Int32}
    face_axis::Vector{UInt8}
    arterial_face_conductance_m3_pa_s::SVector{3, Float64}
    venous_face_conductance_m3_pa_s::SVector{3, Float64}
    exchange_conductance_m3_pa_s::Float64
    cell_volume_cm3::Float64
    apparent_viscosity_pa_s::Float64
    parameters::MicrovascularPerfusionParameters
end

"""Flattened, conservative resolved-terminal to Darcy-cell couplings."""
struct MicrovascularTerminalCouplings
    bed_id::Vector{Int32}
    network::Vector{String}
    role::Vector{Symbol}
    terminal_vertex::Vector{Int32}
    terminal_point_cm::Vector{SVector{3, Float64}}
    support_radius_cm::Vector{Float64}
    total_conductance_m3_pa_s::Vector{Float64}
    edge_offsets::Vector{Int64}
    cell_id::Vector{Int32}
    weight::Vector{Float64}
end

function _validate_microvascular_perfusion_parameters(
        parameters::MicrovascularPerfusionParameters)
    positive = (
        parameters.arterial_permeability_m2,
        parameters.venous_permeability_m2,
        parameters.plasma_viscosity_pa_s,
        parameters.representative_microvessel_diameter_cm,
        parameters.myocardial_density_g_per_cm3,
        parameters.resting_perfusion_ml_min_g,
        parameters.arterial_interface_pressure_mmhg,
        parameters.venous_interface_pressure_mmhg,
        parameters.capillary_resistance_fraction,
    )
    all(value -> isfinite(value) && value > 0.0, positive) || error(
        "microvascular perfusion parameters must be finite and positive")
    parameters.arterial_interface_pressure_mmhg >
        parameters.venous_interface_pressure_mmhg || error(
        "arterial interface pressure must exceed venous interface pressure")
    parameters.capillary_resistance_fraction <= 1.0 || error(
        "capillary resistance fraction must not exceed one")
    0.0 <= parameters.discharge_hematocrit < 1.0 || error(
        "microvascular discharge hematocrit must lie in [0, 1)")
    isempty(parameters.provenance) && error(
        "microvascular perfusion provenance must not be empty")
    return parameters
end

"""
Derive the isotropic permeability of randomly oriented identical cylindrical
microvessels from radius `r` and total length density `L_V`:

    K = pi * r^4 * L_V / 24.

The factor `1/3` is the isotropic orientation average of `n tensor n`; the
remaining factor is Poiseuille conductance. Inputs use the package's cm units
and the returned permeability is SI `m^2`.
"""
function isotropic_microvascular_permeability_m2(
        diameter_cm::Float64,
        length_density_cm_per_cm3::Float64)
    isfinite(diameter_cm) && diameter_cm > 0.0 || error(
        "homogenized microvessel diameter must be finite and positive")
    isfinite(length_density_cm_per_cm3) &&
        length_density_cm_per_cm3 > 0.0 || error(
        "homogenized vessel length density must be finite and positive")
    radius_m = 0.5 * diameter_cm * 1.0e-2
    length_density_m_per_m3 = length_density_cm_per_cm3 * 1.0e4
    return pi * radius_m^4 * length_density_m_per_m3 / 24.0
end

"""
    microvascular_redistribution_length_cm(graph)

Return the characteristic decay length of the arterial-minus-venous pressure
mode in the homogeneous two-compartment continuum represented by `graph`.
For compartment mobilities `m_a = K_a/mu`, `m_v = K_v/mu` and volumetric
exchange coefficient `beta`, the coupled Darcy equations give

    ell = sqrt(m_a*m_v / (beta*(m_a + m_v))).

For equal compartments this reduces to `sqrt(m/(2beta))`. The quantity is a
physics diagnostic for source spacing and compact-support radius; it is not a
coverage score and is never adjusted to force a requested visual density.
"""
function microvascular_redistribution_length_cm(
        graph::MicrovascularPerfusionGraph)
    cell_volume_m3 = graph.cell_volume_cm3 * 1.0e-6
    beta_per_pa_s = graph.exchange_conductance_m3_pa_s / cell_volume_m3
    arterial_mobility = graph.parameters.arterial_permeability_m2 /
        graph.apparent_viscosity_pa_s
    venous_mobility = graph.parameters.venous_permeability_m2 /
        graph.apparent_viscosity_pa_s
    values = (beta_per_pa_s, arterial_mobility, venous_mobility)
    all(value -> isfinite(value) && value > 0.0, values) || error(
        "microvascular redistribution length has nonphysical inputs")
    length_m = sqrt(
        arterial_mobility * venous_mobility /
        (beta_per_pa_s * (arterial_mobility + venous_mobility)))
    isfinite(length_m) && length_m > 0.0 || error(
        "microvascular redistribution length is nonphysical")
    return 100.0 * length_m
end

@inline function _microvascular_cell_subscripts(
        graph::MicrovascularPerfusionGraph, cell::Integer)
    1 <= cell <= length(graph.active_linear_indices) ||
        throw(BoundsError(graph.active_linear_indices, cell))
    linear = Int(graph.active_linear_indices[cell]) - 1
    nx, ny, _ = graph.domain_dims
    i = rem(linear, nx) + 1
    yz = fld(linear, nx)
    j = rem(yz, ny) + 1
    k = fld(yz, ny) + 1
    return i, j, k
end

function microvascular_cell_center_cm(
        graph::MicrovascularPerfusionGraph, cell::Integer)
    i, j, k = _microvascular_cell_subscripts(graph, cell)
    return graph.origin_cm + SVector(
        (i - 0.5) * graph.spacing_cm[1],
        (j - 0.5) * graph.spacing_cm[2],
        (k - 0.5) * graph.spacing_cm[3])
end

function _microvascular_linear_chunks(length_to_split::Int, count::Int)
    length_to_split >= 0 || error("chunked length must be nonnegative")
    count >= 1 || error("chunk count must be positive")
    length_to_split == 0 && return UnitRange{Int}[]
    chunk_count = min(length_to_split, count)
    base = fld(length_to_split, chunk_count)
    extra = rem(length_to_split, chunk_count)
    chunks = Vector{UnitRange{Int}}(undef, chunk_count)
    first_index = 1
    for chunk in 1:chunk_count
        chunk_length = base + (chunk <= extra ? 1 : 0)
        chunks[chunk] = first_index:(first_index + chunk_length - 1)
        first_index += chunk_length
    end
    first_index == length_to_split + 1 || error(
        "microvascular work partition did not cover its input")
    return chunks
end

function _microvascular_face_conductance_by_axis(
        spacing_cm::SVector{3, Float64}, permeability_m2::Float64,
        viscosity_pa_s::Float64)
    spacing_m = 1.0e-2 .* spacing_cm
    return SVector{3, Float64}(ntuple(axis -> begin
        other = filter(!=(axis), (1, 2, 3))
        face_area_m2 = spacing_m[other[1]] * spacing_m[other[2]]
        permeability_m2 / viscosity_pa_s *
            face_area_m2 / spacing_m[axis]
    end, 3))
end

"""
    build_microvascular_perfusion_graph(domain; parameters, worker_count)

Build the exact six-face finite-volume topology for every active voxel. Work is
counted before allocation, then written into deterministic disjoint ranges; no
dictionary or per-edge object is created. The source domain is not modified.
"""
function build_microvascular_perfusion_graph(
        domain::VoxelShellDomain;
        parameters::MicrovascularPerfusionParameters=
            MicrovascularPerfusionParameters(),
        worker_count::Int=Threads.nthreads(),
        require_six_face_connected::Bool=true)
    _validate_microvascular_perfusion_parameters(parameters)
    worker_count >= 1 || error(
        "microvascular perfusion worker count must be positive")
    dims = size(domain.mask)
    total_voxels = length(domain.mask)
    total_voxels <= typemax(Int32) || error(
        "microvascular voxel linear indices exceed Int32 capacity")
    active_count = count(domain.mask)
    active_count >= 2 || error(
        "microvascular perfusion graph requires at least two active voxels")
    active_count <= typemax(Int32) || error(
        "microvascular active-cell ids exceed Int32 capacity")

    linear_chunks = _microvascular_linear_chunks(
        total_voxels, min(worker_count, Threads.nthreads()))
    active_counts = zeros(Int, length(linear_chunks))
    Threads.@threads :static for chunk in eachindex(linear_chunks)
        local_count = 0
        for linear in linear_chunks[chunk]
            domain.mask[linear] && (local_count += 1)
        end
        active_counts[chunk] = local_count
    end
    sum(active_counts) == active_count || error(
        "parallel active-cell count disagrees with the source mask")
    active_offsets = cumsum(vcat(0, active_counts[1:(end - 1)]))
    active_linear_indices = Vector{Int32}(undef, active_count)
    active_id_by_linear = zeros(Int32, total_voxels)
    Threads.@threads :static for chunk in eachindex(linear_chunks)
        position = active_offsets[chunk]
        for linear in linear_chunks[chunk]
            domain.mask[linear] || continue
            position += 1
            active_linear_indices[position] = Int32(linear)
            active_id_by_linear[linear] = Int32(position)
        end
        position == active_offsets[chunk] + active_counts[chunk] || error(
            "parallel active-cell fill count changed")
    end

    nx, ny, nz = dims
    xy = nx * ny
    cell_chunks = _microvascular_linear_chunks(
        active_count, min(worker_count, Threads.nthreads()))
    face_counts = zeros(Int, length(cell_chunks))
    Threads.@threads :static for chunk in eachindex(cell_chunks)
        count_faces = 0
        for cell in cell_chunks[chunk]
            zero_based = Int(active_linear_indices[cell]) - 1
            i = rem(zero_based, nx) + 1
            yz = fld(zero_based, nx)
            j = rem(yz, ny) + 1
            k = fld(yz, ny) + 1
            linear = zero_based + 1
            i < nx && active_id_by_linear[linear + 1] != 0 &&
                (count_faces += 1)
            j < ny && active_id_by_linear[linear + nx] != 0 &&
                (count_faces += 1)
            k < nz && active_id_by_linear[linear + xy] != 0 &&
                (count_faces += 1)
        end
        face_counts[chunk] = count_faces
    end
    face_count = sum(face_counts)
    face_offsets = cumsum(vcat(0, face_counts[1:(end - 1)]))
    face_from = Vector{Int32}(undef, face_count)
    face_to = Vector{Int32}(undef, face_count)
    face_axis = Vector{UInt8}(undef, face_count)
    Threads.@threads :static for chunk in eachindex(cell_chunks)
        position = face_offsets[chunk]
        for cell in cell_chunks[chunk]
            zero_based = Int(active_linear_indices[cell]) - 1
            i = rem(zero_based, nx) + 1
            yz = fld(zero_based, nx)
            j = rem(yz, ny) + 1
            k = fld(yz, ny) + 1
            linear = zero_based + 1
            if i < nx
                neighbor = active_id_by_linear[linear + 1]
                if neighbor != 0
                    position += 1
                    face_from[position] = Int32(cell)
                    face_to[position] = neighbor
                    face_axis[position] = 0x01
                end
            end
            if j < ny
                neighbor = active_id_by_linear[linear + nx]
                if neighbor != 0
                    position += 1
                    face_from[position] = Int32(cell)
                    face_to[position] = neighbor
                    face_axis[position] = 0x02
                end
            end
            if k < nz
                neighbor = active_id_by_linear[linear + xy]
                if neighbor != 0
                    position += 1
                    face_from[position] = Int32(cell)
                    face_to[position] = neighbor
                    face_axis[position] = 0x03
                end
            end
        end
        position == face_offsets[chunk] + face_counts[chunk] || error(
            "parallel microvascular face fill count changed")
    end

    apparent_viscosity_pa_s = parameters.plasma_viscosity_pa_s *
        _pries_1992_relative_viscosity(
            1.0e4 * parameters.representative_microvessel_diameter_cm,
            parameters.discharge_hematocrit)
    arterial_face_conductance =
        _microvascular_face_conductance_by_axis(
            domain.spacing_cm, parameters.arterial_permeability_m2,
            apparent_viscosity_pa_s)
    venous_face_conductance =
        _microvascular_face_conductance_by_axis(
            domain.spacing_cm, parameters.venous_permeability_m2,
            apparent_viscosity_pa_s)
    cell_volume_cm3 = prod(domain.spacing_cm)
    reference_cell_flow_m3_s =
        parameters.resting_perfusion_ml_min_g *
        parameters.myocardial_density_g_per_cm3 * cell_volume_cm3 *
        1.0e-6 / 60.0
    capillary_pressure_drop_pa =
        (parameters.arterial_interface_pressure_mmhg -
         parameters.venous_interface_pressure_mmhg) *
        parameters.capillary_resistance_fraction * _MMHG_TO_PA
    exchange_conductance =
        reference_cell_flow_m3_s / capillary_pressure_drop_pa
    isfinite(exchange_conductance) && exchange_conductance > 0.0 || error(
        "microvascular exchange conductance is nonphysical")

    graph = MicrovascularPerfusionGraph(
        dims, domain.origin_cm, domain.spacing_cm,
        active_linear_indices, active_id_by_linear,
        face_from, face_to, face_axis,
        arterial_face_conductance, venous_face_conductance,
        exchange_conductance, cell_volume_cm3,
        apparent_viscosity_pa_s, parameters)
    if require_six_face_connected
        audit = audit_microvascular_perfusion_graph(graph)
        audit.connected_component_count == 1 || error(
            "microvascular six-face graph has " *
            "$(audit.connected_component_count) components")
        audit.dangling_compartment_node_count == 0 || error(
            "microvascular graph contains degree-one compartment nodes")
    end
    return graph
end

function _microvascular_neighbor_cell_ids(
        graph::MicrovascularPerfusionGraph, cell::Int)
    linear = Int(graph.active_linear_indices[cell])
    zero_based = linear - 1
    nx, ny, nz = graph.domain_dims
    xy = nx * ny
    i = rem(zero_based, nx) + 1
    yz = fld(zero_based, nx)
    j = rem(yz, ny) + 1
    k = fld(yz, ny) + 1
    neighbors = Int32[]
    sizehint!(neighbors, 6)
    i > 1 && graph.active_id_by_linear[linear - 1] != 0 &&
        push!(neighbors, graph.active_id_by_linear[linear - 1])
    i < nx && graph.active_id_by_linear[linear + 1] != 0 &&
        push!(neighbors, graph.active_id_by_linear[linear + 1])
    j > 1 && graph.active_id_by_linear[linear - nx] != 0 &&
        push!(neighbors, graph.active_id_by_linear[linear - nx])
    j < ny && graph.active_id_by_linear[linear + nx] != 0 &&
        push!(neighbors, graph.active_id_by_linear[linear + nx])
    k > 1 && graph.active_id_by_linear[linear - xy] != 0 &&
        push!(neighbors, graph.active_id_by_linear[linear - xy])
    k < nz && graph.active_id_by_linear[linear + xy] != 0 &&
        push!(neighbors, graph.active_id_by_linear[linear + xy])
    return neighbors
end

"""Audit compact topology and conductance positivity without expanding nodes."""
function audit_microvascular_perfusion_graph(
        graph::MicrovascularPerfusionGraph)
    cell_count = length(graph.active_linear_indices)
    length(graph.active_id_by_linear) == prod(graph.domain_dims) || error(
        "microvascular inverse map has the wrong length")
    length(graph.face_from) == length(graph.face_to) ==
        length(graph.face_axis) || error(
        "microvascular face arrays have inconsistent lengths")
    inverse_valid = true
    for cell in 1:cell_count
        linear = Int(graph.active_linear_indices[cell])
        if !(1 <= linear <= length(graph.active_id_by_linear)) ||
                graph.active_id_by_linear[linear] != cell
            inverse_valid = false
            break
        end
    end
    face_valid = all(position -> begin
        from = Int(graph.face_from[position])
        to = Int(graph.face_to[position])
        axis = Int(graph.face_axis[position])
        1 <= from <= cell_count && 1 <= to <= cell_count && from < to &&
            1 <= axis <= 3
    end, eachindex(graph.face_from))
    conductance_valid =
        all(value -> isfinite(value) && value > 0.0,
            graph.arterial_face_conductance_m3_pa_s) &&
        all(value -> isfinite(value) && value > 0.0,
            graph.venous_face_conductance_m3_pa_s) &&
        isfinite(graph.exchange_conductance_m3_pa_s) &&
        graph.exchange_conductance_m3_pa_s > 0.0

    visited = falses(cell_count)
    queue = Vector{Int32}(undef, cell_count)
    components = 0
    minimum_neighbor_count = typemax(Int)
    maximum_neighbor_count = 0
    isolated_cells = 0
    for seed in 1:cell_count
        visited[seed] && continue
        components += 1
        head = 1
        tail = 1
        queue[1] = Int32(seed)
        visited[seed] = true
        while head <= tail
            cell = Int(queue[head])
            head += 1
            neighbors = _microvascular_neighbor_cell_ids(graph, cell)
            neighbor_count = length(neighbors)
            minimum_neighbor_count = min(
                minimum_neighbor_count, neighbor_count)
            maximum_neighbor_count = max(
                maximum_neighbor_count, neighbor_count)
            neighbor_count == 0 && (isolated_cells += 1)
            for neighbor32 in neighbors
                neighbor = Int(neighbor32)
                visited[neighbor] && continue
                tail += 1
                queue[tail] = neighbor32
                visited[neighbor] = true
            end
        end
    end
    cell_count == 0 && (minimum_neighbor_count = 0)
    # Each compartment node has its six-face neighbors plus its local exchange.
    dangling_compartment_nodes = 2 * isolated_cells
    node_count = 2 * cell_count
    edge_count = 2 * length(graph.face_from) + cell_count
    cycle_rank = edge_count - node_count + components
    valid = inverse_valid && face_valid && conductance_valid &&
        components == 1 && dangling_compartment_nodes == 0 && cycle_rank > 0
    return (
        valid=valid,
        cell_count=cell_count,
        node_count=node_count,
        face_count=length(graph.face_from),
        edge_count=edge_count,
        connected_component_count=components,
        minimum_face_neighbor_count=minimum_neighbor_count,
        maximum_face_neighbor_count=maximum_neighbor_count,
        isolated_cell_count=isolated_cells,
        dangling_compartment_node_count=dangling_compartment_nodes,
        cycle_rank=cycle_rank,
        inverse_map_valid=inverse_valid,
        face_arrays_valid=face_valid,
        conductance_valid=conductance_valid,
    )
end

"""
Measure distance from independent myocardial points to the center of their
containing support cell. This is a homogenized-support metric, deliberately
separate from explicit-vessel centerline coverage.
"""
function microvascular_support_coverage(
        graph::MicrovascularPerfusionGraph,
        points_cm::AbstractMatrix{<:Real})
    size(points_cm, 2) == 3 || error(
        "microvascular support points must be N by 3")
    isempty(points_cm) && error(
        "microvascular support coverage requires at least one point")
    distances_cm = Vector{Float64}(undef, size(points_cm, 1))
    nx, ny, nz = graph.domain_dims
    outside = 0
    for point_index in axes(points_cm, 1)
        point = SVector{3, Float64}(
            points_cm[point_index, 1], points_cm[point_index, 2],
            points_cm[point_index, 3])
        i = floor(Int,
            (point[1] - graph.origin_cm[1]) / graph.spacing_cm[1]) + 1
        j = floor(Int,
            (point[2] - graph.origin_cm[2]) / graph.spacing_cm[2]) + 1
        k = floor(Int,
            (point[3] - graph.origin_cm[3]) / graph.spacing_cm[3]) + 1
        if !(1 <= i <= nx && 1 <= j <= ny && 1 <= k <= nz)
            distances_cm[point_index] = Inf
            outside += 1
            continue
        end
        linear = i + (j - 1) * nx + (k - 1) * nx * ny
        cell = Int(graph.active_id_by_linear[linear])
        if cell == 0
            distances_cm[point_index] = Inf
            outside += 1
            continue
        end
        distances_cm[point_index] = norm(
            point - microvascular_cell_center_cm(graph, cell))
    end
    outside == 0 || return (
        p50_cm=Inf, p95_cm=Inf, maximum_cm=Inf,
        outside_support_count=outside,
        point_count=length(distances_cm),
        distances_cm=distances_cm)
    quantiles = Statistics.quantile(copy(distances_cm), [0.50, 0.95])
    return (
        p50_cm=quantiles[1],
        p95_cm=quantiles[2],
        maximum_cm=maximum(distances_cm),
        outside_support_count=0,
        point_count=length(distances_cm),
        distances_cm=distances_cm,
    )
end

"""
Measure exact Euclidean distance from independent tissue points to the nearest
resolved source point. This reports resolved-interface spacing separately from
`microvascular_support_coverage`, which measures the finite-volume support
resolution. No source is moved and no result is used to repair geometry.
"""
function microvascular_source_coverage(
        points_cm::AbstractMatrix{<:Real},
        source_points_cm::AbstractMatrix{<:Real};
        worker_count::Int=Threads.nthreads())
    size(points_cm, 2) == 3 || error(
        "microvascular source-audit points must be N by 3")
    size(source_points_cm, 2) == 3 || error(
        "microvascular sources must be N by 3")
    size(points_cm, 1) >= 1 || error(
        "microvascular source coverage requires audit points")
    size(source_points_cm, 1) >= 1 || error(
        "microvascular source coverage requires sources")
    worker_count >= 1 || error(
        "microvascular source coverage worker count must be positive")
    points = Matrix{Float64}(points_cm)
    sources = Matrix{Float64}(source_points_cm)
    all(isfinite, points) && all(isfinite, sources) || error(
        "microvascular source coverage coordinates must be finite")
    grid = _exact_site_grid(sources)
    distances_cm = Vector{Float64}(undef, size(points, 1))
    chunks = _microvascular_linear_chunks(
        size(points, 1), min(worker_count, Threads.nthreads()))
    Threads.@threads :static for chunk in eachindex(chunks)
        for point_index in chunks[chunk]
            point = SVector(
                points[point_index, 1], points[point_index, 2],
                points[point_index, 3])
            source, distance_cm = _exact_nearest_point_index(
                sources, grid, point)
            source != 0 && isfinite(distance_cm) && distance_cm >= 0.0 ||
                error("exact microvascular source search failed")
            distances_cm[point_index] = distance_cm
        end
    end
    quantiles = Statistics.quantile(copy(distances_cm), [0.50, 0.95])
    return (
        p50_cm=quantiles[1],
        p95_cm=quantiles[2],
        maximum_cm=maximum(distances_cm),
        point_count=length(distances_cm),
        source_count=size(sources, 1),
        distances_cm=distances_cm,
    )
end

function _microvascular_compact_support(
        graph::MicrovascularPerfusionGraph,
        point_cm::SVector{3, Float64}, support_radius_cm::Float64)
    isfinite(support_radius_cm) && support_radius_cm > 0.0 || error(
        "microvascular terminal support radius must be finite and positive")
    nx, ny, nz = graph.domain_dims
    lo = ntuple(axis -> max(1, floor(Int,
        (point_cm[axis] - support_radius_cm - graph.origin_cm[axis]) /
            graph.spacing_cm[axis]) + 1), 3)
    hi = ntuple(axis -> min(graph.domain_dims[axis], floor(Int,
        (point_cm[axis] + support_radius_cm - graph.origin_cm[axis]) /
            graph.spacing_cm[axis]) + 1), 3)
    any(lo[axis] > hi[axis] for axis in 1:3) && error(
        "microvascular terminal support does not intersect the graph bounds")
    radius2_cm = support_radius_cm^2
    cell_ids = Int32[]
    raw_weights = Float64[]
    estimated_box_count = prod(hi[axis] - lo[axis] + 1 for axis in 1:3)
    sizehint!(cell_ids, min(estimated_box_count,
        length(graph.active_linear_indices)))
    sizehint!(raw_weights, min(estimated_box_count,
        length(graph.active_linear_indices)))
    nxny = nx * ny
    for k in lo[3]:hi[3], j in lo[2]:hi[2], i in lo[1]:hi[1]
        linear = i + (j - 1) * nx + (k - 1) * nxny
        cell = graph.active_id_by_linear[linear]
        cell == 0 && continue
        center_cm = graph.origin_cm + SVector(
            (i - 0.5) * graph.spacing_cm[1],
            (j - 0.5) * graph.spacing_cm[2],
            (k - 0.5) * graph.spacing_cm[3])
        normalized_distance2 = sum(abs2, center_cm - point_cm) / radius2_cm
        normalized_distance2 < 1.0 || continue
        raw_weight = exp(1.0 / (normalized_distance2 - 1.0))
        raw_weight > 0.0 || continue
        push!(cell_ids, cell)
        push!(raw_weights, raw_weight)
    end
    isempty(cell_ids) && error(
        "microvascular terminal support contains no active cell")
    normalization = sum(raw_weights) * graph.cell_volume_cm3
    isfinite(normalization) && normalization > 0.0 || error(
        "microvascular terminal support normalization is nonphysical")
    weights = raw_weights .* graph.cell_volume_cm3 ./ normalization
    abs(sum(weights) - 1.0) <= 256eps(Float64) * length(weights) || error(
        "microvascular terminal weights do not conserve unit mass")
    return cell_ids, weights
end

"""
    build_microvascular_terminal_couplings(graph, networks, exchanges; ...)

Couple each resolved arterial terminal to the arterial compartment and each
resolved venous terminal to the venous compartment with a normalized compact
kernel. The total conductance is the reciprocal of the exchange record's
declared unresolved arteriolar or venular resistance; splitting it over cells
does not change that conductance when the supported cell pressure is uniform.
"""
function build_microvascular_terminal_couplings(
        graph::MicrovascularPerfusionGraph,
        networks::AbstractVector{VascularNetwork},
        exchanges::AbstractVector{MicrovascularExchange};
        arterial_support_radius_cm::Float64,
        venous_support_radius_cm::Float64=arterial_support_radius_cm,
        worker_count::Int=Threads.nthreads())
    isempty(exchanges) && error(
        "terminal coupling requires at least one microvascular exchange")
    worker_count >= 1 || error(
        "microvascular coupling worker count must be positive")
    all(radius -> isfinite(radius) && radius > 0.0,
        (arterial_support_radius_cm, venous_support_radius_cm)) || error(
        "microvascular support radii must be finite and positive")
    network_by_name = Dict(network.name => network for network in networks)
    length(network_by_name) == length(networks) || error(
        "microvascular coupling network names must be unique")
    terminal_count = 2 * length(exchanges)
    bed_id = Vector{Int32}(undef, terminal_count)
    network_name = Vector{String}(undef, terminal_count)
    role = Vector{Symbol}(undef, terminal_count)
    terminal_vertex = Vector{Int32}(undef, terminal_count)
    terminal_point_cm = Vector{SVector{3, Float64}}(undef, terminal_count)
    support_radius = Vector{Float64}(undef, terminal_count)
    total_conductance = Vector{Float64}(undef, terminal_count)
    local_cell_ids = Vector{Vector{Int32}}(undef, terminal_count)
    local_weights = Vector{Vector{Float64}}(undef, terminal_count)

    terminal_chunks = _microvascular_linear_chunks(
        terminal_count, min(worker_count, Threads.nthreads()))
    Threads.@threads :static for chunk in eachindex(terminal_chunks)
        for terminal in terminal_chunks[chunk]
            exchange_position = cld(terminal, 2)
            exchange = exchanges[exchange_position]
            exchange.bed_id == exchange_position || error(
                "terminal couplings require dense ordered exchange bed ids")
            arterial = isodd(terminal)
            current_network_name = arterial ?
                exchange.arterial_network : exchange.venous_network
            current_network = get(
                network_by_name, current_network_name, nothing)
            current_network === nothing && error(
                "terminal coupling references unknown network " *
                "$(current_network_name)")
            expected_role = arterial ? :arterial : :venous
            current_network.role === expected_role || error(
                "terminal coupling network has the wrong physiological role")
            vertex = arterial ? exchange.arterial_terminal_vertex :
                exchange.venous_terminal_vertex
            1 <= vertex <= length(current_network.tree.vertices) || error(
                "terminal coupling vertex is outside its network")
            isempty(current_network.tree.children[vertex]) || error(
                "microvascular coupling endpoint is not a tree terminal")
            resistance = arterial ?
                exchange.arteriolar_resistance_pa_s_m3 :
                exchange.venular_resistance_pa_s_m3
            isfinite(resistance) && resistance > 0.0 || error(
                "terminal coupling resistance must be finite and positive")
            radius = arterial ? arterial_support_radius_cm :
                venous_support_radius_cm
            point = current_network.tree.vertices[vertex]
            cells, weights = _microvascular_compact_support(
                graph, point, radius)
            bed_id[terminal] = Int32(exchange.bed_id)
            network_name[terminal] = current_network.name
            role[terminal] = expected_role
            terminal_vertex[terminal] = Int32(vertex)
            terminal_point_cm[terminal] = point
            support_radius[terminal] = radius
            total_conductance[terminal] = inv(resistance)
            local_cell_ids[terminal] = cells
            local_weights[terminal] = weights
        end
    end

    edge_counts = length.(local_cell_ids)
    edge_offsets = Vector{Int64}(undef, terminal_count + 1)
    edge_offsets[1] = 1
    for terminal in 1:terminal_count
        edge_offsets[terminal + 1] =
            edge_offsets[terminal] + edge_counts[terminal]
    end
    total_edges64 = edge_offsets[end] - 1
    total_edges64 <= typemax(Int) || error(
        "microvascular coupling edges exceed host indexing capacity")
    total_edges = Int(total_edges64)
    cell_id = Vector{Int32}(undef, total_edges)
    weight = Vector{Float64}(undef, total_edges)
    Threads.@threads :static for terminal in 1:terminal_count
        destination = Int(edge_offsets[terminal]):(
            Int(edge_offsets[terminal + 1]) - 1)
        cell_id[destination] = local_cell_ids[terminal]
        weight[destination] = local_weights[terminal]
    end
    couplings = MicrovascularTerminalCouplings(
        bed_id, network_name, role, terminal_vertex, terminal_point_cm,
        support_radius, total_conductance, edge_offsets, cell_id, weight)
    audit = audit_microvascular_terminal_couplings(graph, couplings)
    audit.valid || error(
        "microvascular terminal coupling audit failed: " *
        "invalid_terminals=$(audit.invalid_terminal_count), " *
        "invalid_edges=$(audit.invalid_edge_count), " *
        "max_weight_error=$(audit.maximum_weight_sum_error)")
    return couplings
end

function audit_microvascular_terminal_couplings(
        graph::MicrovascularPerfusionGraph,
        couplings::MicrovascularTerminalCouplings)
    terminal_count = length(couplings.bed_id)
    metadata_lengths = (
        length(couplings.network), length(couplings.role),
        length(couplings.terminal_vertex),
        length(couplings.terminal_point_cm),
        length(couplings.support_radius_cm),
        length(couplings.total_conductance_m3_pa_s))
    metadata_valid = all(==(terminal_count), metadata_lengths)
    offsets_valid = length(couplings.edge_offsets) == terminal_count + 1 &&
        !isempty(couplings.edge_offsets) && couplings.edge_offsets[1] == 1 &&
        all(position -> couplings.edge_offsets[position] <=
            couplings.edge_offsets[position + 1], 1:terminal_count) &&
        couplings.edge_offsets[end] == length(couplings.cell_id) + 1 &&
        length(couplings.cell_id) == length(couplings.weight)
    invalid_terminals = 0
    invalid_edges = 0
    maximum_weight_sum_error = 0.0
    arterial_terminals = 0
    venous_terminals = 0
    arterial_cells = falses(length(graph.active_linear_indices))
    venous_cells = falses(length(graph.active_linear_indices))
    if metadata_valid && offsets_valid
        for terminal in 1:terminal_count
            role = couplings.role[terminal]
            role === :arterial ? (arterial_terminals += 1) :
                role === :venous ? (venous_terminals += 1) :
                (invalid_terminals += 1)
            if !(couplings.bed_id[terminal] >= 1 &&
                    couplings.terminal_vertex[terminal] >= 1 &&
                    isfinite(couplings.support_radius_cm[terminal]) &&
                    couplings.support_radius_cm[terminal] > 0.0 &&
                    isfinite(couplings.total_conductance_m3_pa_s[terminal]) &&
                    couplings.total_conductance_m3_pa_s[terminal] > 0.0)
                invalid_terminals += 1
            end
            first_edge = Int(couplings.edge_offsets[terminal])
            last_edge = Int(couplings.edge_offsets[terminal + 1]) - 1
            first_edge <= last_edge || (invalid_terminals += 1; continue)
            weight_sum = 0.0
            for edge in first_edge:last_edge
                cell = Int(couplings.cell_id[edge])
                edge_weight = couplings.weight[edge]
                if !(1 <= cell <= length(graph.active_linear_indices) &&
                        isfinite(edge_weight) && edge_weight > 0.0)
                    invalid_edges += 1
                    continue
                end
                weight_sum += edge_weight
                role === :arterial && (arterial_cells[cell] = true)
                role === :venous && (venous_cells[cell] = true)
            end
            maximum_weight_sum_error = max(
                maximum_weight_sum_error, abs(weight_sum - 1.0))
            abs(weight_sum - 1.0) <=
                512eps(Float64) * max(last_edge - first_edge + 1, 1) ||
                (invalid_terminals += 1)
        end
    else
        invalid_terminals = terminal_count
        invalid_edges = length(couplings.cell_id)
        maximum_weight_sum_error = Inf
    end
    valid = metadata_valid && offsets_valid && invalid_terminals == 0 &&
        invalid_edges == 0 && arterial_terminals == venous_terminals &&
        arterial_terminals > 0
    return (
        valid=valid,
        terminal_count=terminal_count,
        arterial_terminal_count=arterial_terminals,
        venous_terminal_count=venous_terminals,
        coupling_edge_count=length(couplings.cell_id),
        invalid_terminal_count=invalid_terminals,
        invalid_edge_count=invalid_edges,
        maximum_weight_sum_error=maximum_weight_sum_error,
        arterial_direct_cell_count=count(arterial_cells),
        venous_direct_cell_count=count(venous_cells),
        arterial_direct_cell_fraction=count(arterial_cells) /
            length(arterial_cells),
        venous_direct_cell_fraction=count(venous_cells) /
            length(venous_cells),
    )
end
