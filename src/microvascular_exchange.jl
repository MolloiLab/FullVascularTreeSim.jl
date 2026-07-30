"""
Morphometry-conditioned lumped exchange elements that close resolved coronary
arterial terminals onto resolved venous terminals.

The resolved trees stop at a declared terminal diameter.  A
`MicrovascularExchange` is therefore a hydraulic graph element, not a straight
vessel occupying the Euclidean gap between the paired endpoints.  It retains
separate geometric and hydraulic lengths and separately preserves resistance,
blood volume, and exchange surface area; no single fictitious cylinder can
preserve all three.
"""

Base.@kwdef struct MicrovascularExchangeParameters
    # Kassab and Fung (1994), porcine coronary capillary morphometry.
    capillary_diameter_cm::Float64 = 6.2e-4
    capillary_segment_length_cm::Float64 = 5.3e-3
    functional_path_length_cm::Float64 = 5.5e-2
    cross_connection_spacing_cm::Float64 = 6.12e-3

    # Human myocardial capillary length density prior.  1200 mm/mm^3 equals
    # 120000 cm/cm^3.  This is a population prior, not an XCAT measurement.
    capillary_length_density_cm_per_cm3::Float64 = 1.2e5

    # Pries et al. (1992) in-vitro apparent-viscosity relation inputs.
    plasma_viscosity_pa_s::Float64 = 1.2e-3
    discharge_hematocrit::Float64 = 0.45

    # Reference resting hemodynamics.  These do not overwrite structural
    # morphometry: they calibrate the reduced-order impedance that a resolved
    # flow solver needs after the explicit trees stop above capillary scale.
    myocardial_density_g_per_cm3::Float64 = 1.055
    resting_perfusion_ml_min_g::Float64 = 0.8
    aortic_root_pressure_mmhg::Float64 = 95.0
    arterial_interface_pressure_mmhg::Float64 = 32.0
    venous_interface_pressure_mmhg::Float64 = 18.0
    right_atrial_pressure_mmhg::Float64 = 5.0
    reference_capillary_transit_time_s::Float64 = 1.21

    # Resting intramyocardial resistance split used by the closed-loop model
    # of Mynard et al.: arteriole : capillary : venule = 60 : 30 : 10.
    arteriolar_resistance_fraction::Float64 = 0.60
    capillary_resistance_fraction::Float64 = 0.30
    venular_resistance_fraction::Float64 = 0.10

    provenance::String =
        "Kassab-Fung-1994 morphology; human length-density prior; Pries-1992 viscosity; resting perfusion/pressure/transit calibration"
end

"""
Resolution-consistent interface between explicitly constructed conduit trees
and the unresolved coronary microcirculation.

One resolved terminal represents a Murray-equivalent bundle of microscopic
arterioles or venules.  This keeps the upstream radius field invariant when
the numerical bed count changes: increasing spatial resolution divides a
bundle instead of pretending that every coarse bed is one 8 um vessel.
"""
struct ResolvedMicrovascularInterface
    mode::Symbol
    bed_count::Int
    murray_gamma::Float64
    implicit_arteriolar_diameter_cm::Float64
    implicit_venular_diameter_cm::Float64
    arterial_equivalent_root_diameter_cm::Float64
    venous_equivalent_root_diameter_cm::Float64
    arterial_root_bed_quotas::Vector{Int}
    venous_root_bed_quotas::Vector{Int}
    resolved_arterial_terminal_diameter_cm::Float64
    resolved_venous_terminal_diameter_cm::Float64
    implicit_arteriolar_units_per_bed::Float64
    implicit_venular_units_per_bed::Float64
    total_capillary_length_cm::Float64
    morphometric_capillary_paths_per_bed::Float64
    morphometric_equivalent_bundle_diameter_cm::Float64
    arterial_morphometry_relative_mismatch::Float64
    venous_morphometry_relative_mismatch::Float64
    arterial_venous_relative_mismatch::Float64
    maximum_allowed_relative_mismatch::Float64
    capacity_morphometry_consistent::Bool
    resolution_consistent::Bool
end

@inline function _relative_scale_mismatch(first::Float64, second::Float64)
    return abs(first - second) / max(first, second)
end

function _murray_equivalent_root_diameter(
        root_diameters_cm::AbstractVector{<:Real}, gamma::Float64)
    isempty(root_diameters_cm) && error(
        "a resolved microvascular interface requires at least one root")
    diameters = Float64.(root_diameters_cm)
    all(diameter -> isfinite(diameter) && diameter > 0.0, diameters) ||
        error("root capacity diameters must be finite and positive")
    return sum(diameter^gamma for diameter in diameters)^(1.0 / gamma)
end

"""
Allocate an exact integer number of equal-flow beds to roots in proportion to
their generalized-Murray capacity.  Hamilton's largest-remainder rule is used
only to resolve the unavoidable integer rounding; root order breaks exact
ties.  The returned common terminal diameter is the largest value that keeps
every integer quota within its corresponding root capacity.
"""
function _murray_root_bed_quotas(
        root_diameters_cm::AbstractVector{<:Real}, bed_count::Int,
        gamma::Float64)
    bed_count >= length(root_diameters_cm) || error(
        "equal-flow bed count must be at least the number of vascular roots")
    diameters = Float64.(root_diameters_cm)
    capacity_weights = diameters .^ gamma
    total_capacity_weight = sum(capacity_weights)
    isfinite(total_capacity_weight) && total_capacity_weight > 0.0 ||
        error("root Murray capacity has a nonphysical total")
    ideal = bed_count .* capacity_weights ./ total_capacity_weight
    quotas = floor.(Int, ideal)
    remaining = bed_count - sum(quotas)
    order = sort!(collect(eachindex(quotas)); by=index ->
        (-(ideal[index] - quotas[index]), index))
    for position in 1:remaining
        quotas[order[position]] += 1
    end
    all(>(0), quotas) || error(
        "Murray capacity rounding left a vascular root without a bed")
    sum(quotas) == bed_count || error(
        "Murray root quotas do not conserve the prescribed bed count")
    terminal_diameter_cm = minimum(
        diameters[index] / quotas[index]^(1.0 / gamma)
        for index in eachindex(quotas))
    all(quotas[index] <= _terminal_capacity_limit(
            diameters[index], terminal_diameter_cm;
            gamma=gamma, proximal_gamma=gamma,
            transition_diameter_cm=Inf)
        for index in eachindex(quotas)) || error(
        "integer root quotas exceed their derived Murray capacity")
    return quotas, terminal_diameter_cm
end

"""
    calibrate_resolved_microvascular_interface(arterial_roots, venous_roots; ...)

Derive the explicit-to-implicit interface from three independent constraints:

1. generalized Murray capacity of the fixed arterial roots;
2. generalized Murray capacity of the fixed venous roots; and
3. capillary path multiplicity implied by tissue volume, capillary length
   density, and functional arteriovenous path length.

In `:murray_morphometry_bundle` mode, resolved terminal diameters are derived
from root capacity and bed count.  In `:direct_microscopic` mode they remain at
the microscopic diameter for intentionally coarse diagnostic runs; that mode
is explicitly marked resolution-dependent and does not pass the production
consistency claim merely because construction succeeds.
"""
function calibrate_resolved_microvascular_interface(
        arterial_root_diameters_cm::AbstractVector{<:Real},
        venous_root_diameters_cm::AbstractVector{<:Real};
        bed_count::Int,
        tissue_volume_cm3::Float64,
        parameters::MicrovascularExchangeParameters=
            MicrovascularExchangeParameters(),
        gamma::Float64=3.0,
        implicit_arteriolar_diameter_cm::Float64=8.0e-4,
        implicit_venular_diameter_cm::Float64=8.0e-4,
        mode::Symbol=:murray_morphometry_bundle,
        maximum_relative_mismatch::Float64=0.15)
    _validate_microvascular_parameters(parameters)
    mode in (:murray_morphometry_bundle, :direct_microscopic) || error(
        "microvascular interface mode must be murray_morphometry_bundle or direct_microscopic")
    bed_count >= 1 || error("microvascular interface bed count must be positive")
    isfinite(tissue_volume_cm3) && tissue_volume_cm3 > 0.0 || error(
        "microvascular interface tissue volume must be finite and positive")
    isfinite(gamma) && gamma > 0.0 || error(
        "microvascular interface Murray exponent must be finite and positive")
    all(diameter -> isfinite(diameter) && diameter > 0.0,
        (implicit_arteriolar_diameter_cm,
         implicit_venular_diameter_cm)) || error(
        "implicit arteriolar and venular diameters must be finite and positive")
    0.0 <= maximum_relative_mismatch < 1.0 || error(
        "microvascular interface mismatch tolerance must lie in [0, 1)")

    arterial_equivalent_root = _murray_equivalent_root_diameter(
        arterial_root_diameters_cm, gamma)
    venous_equivalent_root = _murray_equivalent_root_diameter(
        venous_root_diameters_cm, gamma)
    arterial_quotas, arterial_bundle_diameter = _murray_root_bed_quotas(
        arterial_root_diameters_cm, bed_count, gamma)
    venous_quotas, venous_bundle_diameter = _murray_root_bed_quotas(
        venous_root_diameters_cm, bed_count, gamma)

    resolved_arterial = mode === :murray_morphometry_bundle ?
        arterial_bundle_diameter : implicit_arteriolar_diameter_cm
    resolved_venous = mode === :murray_morphometry_bundle ?
        venous_bundle_diameter : implicit_venular_diameter_cm
    arteriolar_units = (resolved_arterial /
        implicit_arteriolar_diameter_cm)^gamma
    venular_units = (resolved_venous /
        implicit_venular_diameter_cm)^gamma

    total_capillary_length_cm =
        parameters.capillary_length_density_cm_per_cm3 * tissue_volume_cm3
    capillary_paths_per_bed = total_capillary_length_cm /
        (bed_count * parameters.functional_path_length_cm)
    isfinite(capillary_paths_per_bed) && capillary_paths_per_bed > 0.0 ||
        error("morphometry produced a nonphysical capillary path count")
    morphometric_bundle_diameter = parameters.capillary_diameter_cm *
        capillary_paths_per_bed^(1.0 / gamma)
    arterial_mismatch = _relative_scale_mismatch(
        resolved_arterial, morphometric_bundle_diameter)
    venous_mismatch = _relative_scale_mismatch(
        resolved_venous, morphometric_bundle_diameter)
    arteriovenous_mismatch = _relative_scale_mismatch(
        resolved_arterial, resolved_venous)
    consistent = maximum((arterial_mismatch, venous_mismatch,
                          arteriovenous_mismatch)) <=
        maximum_relative_mismatch

    return ResolvedMicrovascularInterface(
        mode, bed_count, gamma,
        implicit_arteriolar_diameter_cm,
        implicit_venular_diameter_cm,
        arterial_equivalent_root, venous_equivalent_root,
        arterial_quotas, venous_quotas,
        resolved_arterial, resolved_venous,
        arteriolar_units, venular_units,
        total_capillary_length_cm, capillary_paths_per_bed,
        morphometric_bundle_diameter,
        arterial_mismatch, venous_mismatch, arteriovenous_mismatch,
        maximum_relative_mismatch, consistent,
        mode === :murray_morphometry_bundle)
end

function assert_resolved_microvascular_interface!(
        interface::ResolvedMicrovascularInterface)
    interface.resolution_consistent || error(
        "direct microscopic terminals are resolution-dependent and are not accepted for production")
    interface.capacity_morphometry_consistent || error(
        "fixed-root Murray capacity and capillary morphometry disagree beyond " *
        "the declared relative tolerance $(interface.maximum_allowed_relative_mismatch): " *
        "arterial=$(interface.arterial_morphometry_relative_mismatch), " *
        "venous=$(interface.venous_morphometry_relative_mismatch), " *
        "arteriovenous=$(interface.arterial_venous_relative_mismatch)")
    return interface
end

"""Set a construction terminal diameter before any predicted edge exists."""
function set_fixed_tree_terminal_diameter!(
        tree::GrowthTree, terminal_diameter_cm::Float64)
    isfinite(terminal_diameter_cm) && terminal_diameter_cm > 0.0 || error(
        "resolved construction terminal diameter must be finite and positive")
    all(tree.is_xcat) || error(
        "resolved terminal diameter can only be set before predicted construction")
    all(==(0), tree.subtree_terminal_count) || error(
        "resolved terminal diameter requires zero pre-existing predicted demand")
    tree.terminal_diameter_cm = terminal_diameter_cm
    return tree
end

function _validate_microvascular_parameters(
        parameters::MicrovascularExchangeParameters)
    positive = (
        parameters.capillary_diameter_cm,
        parameters.capillary_segment_length_cm,
        parameters.functional_path_length_cm,
        parameters.cross_connection_spacing_cm,
        parameters.capillary_length_density_cm_per_cm3,
        parameters.plasma_viscosity_pa_s,
        parameters.myocardial_density_g_per_cm3,
        parameters.resting_perfusion_ml_min_g,
        parameters.aortic_root_pressure_mmhg,
        parameters.arterial_interface_pressure_mmhg,
        parameters.venous_interface_pressure_mmhg,
        parameters.right_atrial_pressure_mmhg,
        parameters.reference_capillary_transit_time_s,
    )
    all(value -> isfinite(value) && value > 0.0, positive) || error(
        "microvascular morphometry and viscosity parameters must be finite and positive")
    0.0 <= parameters.discharge_hematocrit < 1.0 || error(
        "microvascular discharge hematocrit must lie in [0, 1)")
    parameters.aortic_root_pressure_mmhg >
        parameters.arterial_interface_pressure_mmhg >
        parameters.venous_interface_pressure_mmhg >
        parameters.right_atrial_pressure_mmhg || error(
        "reference pressures must decrease from aorta through the arterial " *
        "and venous interfaces to the right atrium")
    resistance_fractions = (
        parameters.arteriolar_resistance_fraction,
        parameters.capillary_resistance_fraction,
        parameters.venular_resistance_fraction)
    all(value -> isfinite(value) && value >= 0.0,
        resistance_fractions) || error(
        "microvascular resistance fractions must be finite and nonnegative")
    abs(sum(resistance_fractions) - 1.0) <= 1.0e-12 || error(
        "microvascular resistance fractions must sum to one")
    parameters.functional_path_length_cm >=
        parameters.capillary_segment_length_cm || error(
        "functional capillary path length must not be shorter than one segment")
    isempty(parameters.provenance) && error(
        "microvascular parameter provenance must not be empty")
    return parameters
end

"""
One statistically lumped, cross-connected capillary territory.

`geometric_separation_cm` is the distance between the two resolved terminal
centers.  `hydraulic_path_length_cm` is the morphometric arteriole-to-venule
path length. `parallel_path_count` is a path-length-equivalent (and therefore
generally noninteger) count inferred from tissue volume and capillary length
density. It is not that many independent Poiseuille tubes: coronary paths
share cross-connections, so structural resistance and separately calibrated
reduced-order resistance are retained as different quantities.
"""
struct MicrovascularExchange
    bed_id::Int
    arterial_network::String
    arterial_terminal_vertex::Int
    venous_network::String
    venous_terminal_vertex::Int
    center_cm::SVector{3, Float64}
    geometric_separation_cm::Float64
    tissue_volume_cm3::Float64
    capillary_diameter_cm::Float64
    capillary_segment_length_cm::Float64
    hydraulic_path_length_cm::Float64
    parallel_path_count::Float64
    mean_cross_connections_per_path::Float64
    apparent_viscosity_pa_s::Float64
    structural_capillary_resistance_pa_s_m3::Float64
    reference_flow_m3_s::Float64
    reference_pressure_drop_pa::Float64
    arteriolar_resistance_pa_s_m3::Float64
    capillary_resistance_pa_s_m3::Float64
    venular_resistance_pa_s_m3::Float64
    resistance_pa_s_m3::Float64
    blood_volume_cm3::Float64
    reference_transport_blood_volume_cm3::Float64
    reference_perfused_capillary_fraction::Float64
    structural_volume_flow_transit_time_s::Float64
    exchange_surface_area_cm2::Float64
    model::Symbol
    provenance::String
end

const _MMHG_TO_PA = 133.322387415

"""
Pries-Neuhaus-Gaehtgens (1992) relative apparent viscosity for tube flow.

Diameter is in micrometres.  This deliberately implements the published
in-vitro relation only.  It does not add an endothelial-surface-layer factor
or plasma-skimming correction without a network flow/hematocrit solve.
"""
function _pries_1992_relative_viscosity(
        diameter_um::Float64, discharge_hematocrit::Float64)
    isfinite(diameter_um) && diameter_um > 0.0 || error(
        "microvascular diameter must be finite and positive")
    0.0 <= discharge_hematocrit < 1.0 || error(
        "discharge hematocrit must lie in [0, 1)")
    eta_045 = 220.0 * exp(-1.3 * diameter_um) + 3.2 -
        2.44 * exp(-0.06 * diameter_um^0.645)
    transition = 1.0 / (1.0 + 1.0e-11 * diameter_um^12)
    exponent = (0.8 + exp(-0.075 * diameter_um)) *
        (-1.0 + transition) + transition
    numerator = (1.0 - discharge_hematocrit)^exponent - 1.0
    denominator = (1.0 - 0.45)^exponent - 1.0
    relative = abs(denominator) <= 64eps(Float64) ? eta_045 :
        1.0 + (eta_045 - 1.0) * numerator / denominator
    isfinite(relative) && relative > 0.0 || error(
        "Pries viscosity relation produced a nonphysical value")
    return relative
end

@inline function _poiseuille_resistance_si(
        length_cm::Float64, diameter_cm::Float64,
        viscosity_pa_s::Float64; parallel_count::Float64=1.0)
    length_m = 1.0e-2 * length_cm
    diameter_m = 1.0e-2 * diameter_cm
    return 128.0 * viscosity_pa_s * length_m /
        (pi * diameter_m^4 * parallel_count)
end

@inline function _exact_point_key(point::SVector{3, Float64})
    return (reinterpret(UInt64, point[1]),
            reinterpret(UInt64, point[2]),
            reinterpret(UInt64, point[3]))
end

function _terminal_vertex_lookup(network::VascularNetwork)
    lookup = Dict{NTuple{3, UInt64}, Int}()
    tree = network.tree
    for vertex in eachindex(tree.vertices)
        isempty(tree.children[vertex]) || continue
        key = _exact_point_key(tree.vertices[vertex])
        haskey(lookup, key) && error(
            "network $(network.name) has duplicate exact terminal coordinates")
        lookup[key] = vertex
    end
    return lookup
end

function _resolve_bed_terminal_vertex(
        network::VascularNetwork,
        lookup::Dict{NTuple{3, UInt64}, Int},
        point::SVector{3, Float64}, bed_id::Int, role::Symbol;
        tolerance_cm::Float64=1.0e-10)
    exact = get(lookup, _exact_point_key(point), 0)
    exact != 0 && return exact

    # The construction contract normally makes the endpoint bit-identical.
    # The bounded fallback only absorbs serialization roundoff; it may not
    # silently relabel a different nearby terminal.
    best_vertex = 0
    best_distance = Inf
    for vertex in values(lookup)
        distance = norm(network.tree.vertices[vertex] - point)
        distance < best_distance || continue
        best_distance = distance
        best_vertex = vertex
    end
    best_vertex != 0 && best_distance <= tolerance_cm || error(
        "bed $(bed_id) $(role) endpoint does not match a terminal of " *
        "network $(network.name); nearest distance=$(best_distance) cm")
    return best_vertex
end

"""
    build_microvascular_exchanges(networks, beds; tissue_volume_cm3, parameters)

Close every paired bed with a morphometry-conditioned lumped exchange.  Tissue
volume is distributed exactly in proportion to the declared bed weights.
Resolved endpoint coordinates are never moved.
"""
function build_microvascular_exchanges(
        networks::AbstractVector{VascularNetwork},
        beds::AbstractVector{PerfusionBed};
        tissue_volume_cm3::Float64,
        parameters::MicrovascularExchangeParameters=
            MicrovascularExchangeParameters())
    _validate_microvascular_parameters(parameters)
    isfinite(tissue_volume_cm3) && tissue_volume_cm3 > 0.0 || error(
        "microvascular tissue volume must be finite and positive")
    isempty(beds) && error(
        "microvascular exchange construction requires at least one bed")
    network_by_name = Dict(network.name => network for network in networks)
    length(network_by_name) == length(networks) || error(
        "vascular network names must be unique")
    terminal_lookups = Dict(
        network.name => _terminal_vertex_lookup(network)
        for network in networks)
    total_weight = sum(bed.tissue_weight for bed in beds)
    isfinite(total_weight) && total_weight > 0.0 || error(
        "perfusion-bed weights must have a finite positive sum")

    diameter_um = 1.0e4 * parameters.capillary_diameter_cm
    apparent_viscosity_pa_s = parameters.plasma_viscosity_pa_s *
        _pries_1992_relative_viscosity(
            diameter_um, parameters.discharge_hematocrit)
    cross_connections_per_path = parameters.functional_path_length_cm /
        parameters.cross_connection_spacing_cm
    exchanges = Vector{MicrovascularExchange}(undef, length(beds))
    for (position, bed) in enumerate(beds)
        bed.id == position || error(
            "perfusion-bed ids must be dense and ordered for streamed exchange export")
        artery = get(network_by_name, bed.arterial_network, nothing)
        vein = get(network_by_name, bed.venous_network, nothing)
        artery === nothing && error(
            "bed $(bed.id) names unknown arterial network $(bed.arterial_network)")
        vein === nothing && error(
            "bed $(bed.id) names unknown venous network $(bed.venous_network)")
        artery.role === :arterial || error(
            "bed $(bed.id) arterial owner is not arterial")
        vein.role === :venous || error(
            "bed $(bed.id) venous owner is not venous")
        arterial_vertex = _resolve_bed_terminal_vertex(
            artery, terminal_lookups[artery.name],
            bed.arterial_endpoint_cm, bed.id, :arterial)
        venous_vertex = _resolve_bed_terminal_vertex(
            vein, terminal_lookups[vein.name],
            bed.venous_endpoint_cm, bed.id, :venous)
        tissue_volume = tissue_volume_cm3 * bed.tissue_weight / total_weight
        total_capillary_length_cm =
            parameters.capillary_length_density_cm_per_cm3 * tissue_volume
        parallel_path_count = total_capillary_length_cm /
            parameters.functional_path_length_cm
        isfinite(parallel_path_count) && parallel_path_count > 0.0 || error(
            "bed $(bed.id) has a nonphysical equivalent capillary path count")
        structural_capillary_resistance = _poiseuille_resistance_si(
            parameters.functional_path_length_cm,
            parameters.capillary_diameter_cm,
            apparent_viscosity_pa_s;
            parallel_count=parallel_path_count)
        tissue_mass_g = tissue_volume *
            parameters.myocardial_density_g_per_cm3
        reference_flow_ml_min =
            parameters.resting_perfusion_ml_min_g * tissue_mass_g
        reference_flow_m3_s = reference_flow_ml_min * 1.0e-6 / 60.0
        isfinite(reference_flow_m3_s) && reference_flow_m3_s > 0.0 || error(
            "bed $(bed.id) has a nonphysical reference resting flow")
        reference_pressure_drop_pa = (
            parameters.arterial_interface_pressure_mmhg -
            parameters.venous_interface_pressure_mmhg) * _MMHG_TO_PA
        reference_resistance =
            reference_pressure_drop_pa / reference_flow_m3_s
        arteriolar_resistance = reference_resistance *
            parameters.arteriolar_resistance_fraction
        capillary_resistance = reference_resistance *
            parameters.capillary_resistance_fraction
        venular_resistance = reference_resistance *
            parameters.venular_resistance_fraction
        area_cm2 = 0.25 * pi * parameters.capillary_diameter_cm^2
        blood_volume_cm3 = area_cm2 * total_capillary_length_cm
        reference_transport_blood_volume_cm3 = reference_flow_m3_s *
            parameters.reference_capillary_transit_time_s * 1.0e6
        perfused_fraction = reference_transport_blood_volume_cm3 /
            blood_volume_cm3
        isfinite(perfused_fraction) && 0.0 < perfused_fraction <= 1.0 || error(
            "reference capillary transit volume for bed $(bed.id) exceeds " *
            "its structural capillary blood volume; revise the declared " *
            "morphometry/perfusion instead of clipping the inconsistency")
        structural_transit_time_s = blood_volume_cm3 /
            (reference_flow_m3_s * 1.0e6)
        exchange_surface_area_cm2 = pi *
            parameters.capillary_diameter_cm * total_capillary_length_cm
        exchanges[position] = MicrovascularExchange(
            bed.id, artery.name, arterial_vertex, vein.name, venous_vertex,
            bed.center_cm,
            norm(bed.venous_endpoint_cm - bed.arterial_endpoint_cm),
            tissue_volume, parameters.capillary_diameter_cm,
            parameters.capillary_segment_length_cm,
            parameters.functional_path_length_cm, parallel_path_count,
            cross_connections_per_path, apparent_viscosity_pa_s,
            structural_capillary_resistance, reference_flow_m3_s,
            reference_pressure_drop_pa, arteriolar_resistance,
            capillary_resistance, venular_resistance,
            reference_resistance, blood_volume_cm3,
            reference_transport_blood_volume_cm3, perfused_fraction,
            structural_transit_time_s, exchange_surface_area_cm2,
            :reference_flow_calibrated_cross_connected_plexus,
            parameters.provenance)
    end
    return exchanges
end

@inline function _active_flow_segment(tree::GrowthTree, segment::Int)
    return tree.subtree_terminal_count[tree.segment_end[segment]] > 0
end

mutable struct _MetricReservoir{N}
    capacity::Int
    seen::Int
    rng::MersenneTwister
    values::Vector{SVector{N, Float64}}
    minimum::MVector{N, Float64}
    maximum::MVector{N, Float64}
    mean::MVector{N, Float64}
    m2::MVector{N, Float64}
end

function _MetricReservoir(::Val{N}, capacity::Int, seed::Int) where {N}
    capacity >= 1 || error("metric reservoir capacity must be positive")
    return _MetricReservoir{N}(
        capacity, 0, MersenneTwister(seed), SVector{N, Float64}[],
        MVector{N, Float64}(ntuple(_ -> Inf, N)),
        MVector{N, Float64}(ntuple(_ -> -Inf, N)),
        zeros(MVector{N, Float64}), zeros(MVector{N, Float64}))
end

function _metric_reservoir_push!(
        reservoir::_MetricReservoir{N}, value::SVector{N, Float64}) where {N}
    all(isfinite, value) || error(
        "morphometry metric reservoir received a nonfinite value")
    reservoir.seen += 1
    count = reservoir.seen
    @inbounds for component in 1:N
        scalar = value[component]
        reservoir.minimum[component] = min(
            reservoir.minimum[component], scalar)
        reservoir.maximum[component] = max(
            reservoir.maximum[component], scalar)
        delta = scalar - reservoir.mean[component]
        reservoir.mean[component] += delta / count
        reservoir.m2[component] +=
            delta * (scalar - reservoir.mean[component])
    end
    if length(reservoir.values) < reservoir.capacity
        push!(reservoir.values, value)
    else
        replacement = rand(reservoir.rng, 1:count)
        replacement <= reservoir.capacity &&
            (reservoir.values[replacement] = value)
    end
    return reservoir
end

function _metric_reservoir_summary(
        reservoir::_MetricReservoir{N}, component::Int) where {N}
    1 <= component <= N || error("metric reservoir component is invalid")
    reservoir.seen > 0 || return (
        population_count=0, sample_count=0,
        minimum=NaN, mean=NaN, standard_deviation=NaN,
        p05=NaN, p25=NaN, p50=NaN, p75=NaN, p95=NaN, maximum=NaN,
        quantile_method=:uniform_reservoir_algorithm_r)
    sample = Float64[value[component] for value in reservoir.values]
    quantiles = Statistics.quantile!(sample, [0.05, 0.25, 0.50, 0.75, 0.95])
    standard_deviation = reservoir.seen > 1 ?
        sqrt(reservoir.m2[component] / (reservoir.seen - 1)) : 0.0
    return (
        population_count=reservoir.seen,
        sample_count=length(reservoir.values),
        minimum=reservoir.minimum[component],
        mean=reservoir.mean[component],
        standard_deviation=standard_deviation,
        p05=quantiles[1], p25=quantiles[2], p50=quantiles[3],
        p75=quantiles[4], p95=quantiles[5],
        maximum=reservoir.maximum[component],
        quantile_method=:uniform_reservoir_algorithm_r)
end

function _reference_network_path_hemodynamics(
        network::VascularNetwork,
        exchanges::AbstractVector{MicrovascularExchange},
        parameters::MicrovascularExchangeParameters;
        maximum_quantile_sample_count::Int,
        sample_seed::Int,
        blood_density_kg_m3::Float64=1060.0,
        laminar_reynolds_limit::Float64=2000.0)
    isfinite(blood_density_kg_m3) && blood_density_kg_m3 > 0.0 || error(
        "blood density must be finite and positive")
    isfinite(laminar_reynolds_limit) && laminar_reynolds_limit > 0.0 || error(
        "laminar Reynolds limit must be finite and positive")

    terminal_flow = Tuple{Int, Float64}[]
    for exchange in exchanges
        if network.role === :arterial &&
                exchange.arterial_network == network.name
            push!(terminal_flow, (
                exchange.arterial_terminal_vertex,
                exchange.reference_flow_m3_s))
        elseif network.role === :venous &&
                exchange.venous_network == network.name
            push!(terminal_flow, (
                exchange.venous_terminal_vertex,
                exchange.reference_flow_m3_s))
        end
    end
    isempty(terminal_flow) && error(
        "reference hemodynamics found no exchange flow for $(network.name)")
    flow_values = last.(terminal_flow)
    reference_terminal_flow_m3_s = sum(flow_values) / length(flow_values)
    flow_spread = maximum(flow_values) - minimum(flow_values)
    equal_flow_relative_spread = flow_spread /
        reference_terminal_flow_m3_s
    equal_flow_valid = equal_flow_relative_spread <= 1.0e-12

    terminal_vertices = Set{Int}()
    duplicate_terminal_count = 0
    for (vertex, _) in terminal_flow
        1 <= vertex <= length(network.tree.vertices) || error(
            "exchange terminal vertex is outside $(network.name)")
        vertex in terminal_vertices && (duplicate_terminal_count += 1)
        push!(terminal_vertices, vertex)
    end

    tree = network.tree
    segment_metrics = _MetricReservoir(
        Val(4), maximum_quantile_sample_count, sample_seed)
    terminal_metrics = _MetricReservoir(
        Val(2), maximum_quantile_sample_count, sample_seed + 1)
    terminal_pressure_drop_pa = Dict{Int, Float64}()
    stack = Tuple{Int, Float64}[(tree.root_vertex, 0.0)]
    active_segment_count = 0
    active_terminal_count = 0
    maximum_reynolds = 0.0
    maximum_segment_pressure_drop_pa = 0.0
    while !isempty(stack)
        vertex, path_pressure_drop_pa = pop!(stack)
        active_children = 0
        for child in tree.children[vertex]
            segment = tree.incoming_segment[child]
            downstream_terminal_count = tree.subtree_terminal_count[child]
            downstream_terminal_count > 0 || continue
            active_children += 1
            active_segment_count += 1
            length_cm = _segment_length_cm(tree, segment)
            diameter_cm = tree.segment_diameter_cm[segment]
            diameter_um = 1.0e4 * diameter_cm
            viscosity_pa_s = parameters.plasma_viscosity_pa_s *
                _pries_1992_relative_viscosity(
                    diameter_um, parameters.discharge_hematocrit)
            resistance = _poiseuille_resistance_si(
                length_cm, diameter_cm, viscosity_pa_s)
            volume_flow_m3_s = downstream_terminal_count *
                reference_terminal_flow_m3_s
            segment_pressure_drop_pa = resistance * volume_flow_m3_s
            diameter_m = 1.0e-2 * diameter_cm
            mean_velocity_m_s = 4.0 * volume_flow_m3_s /
                (pi * diameter_m^2)
            wall_shear_stress_pa = 32.0 * viscosity_pa_s *
                volume_flow_m3_s / (pi * diameter_m^3)
            reynolds = blood_density_kg_m3 * mean_velocity_m_s *
                diameter_m / viscosity_pa_s
            maximum_reynolds = max(maximum_reynolds, reynolds)
            maximum_segment_pressure_drop_pa = max(
                maximum_segment_pressure_drop_pa,
                segment_pressure_drop_pa)
            _metric_reservoir_push!(segment_metrics, SVector(
                volume_flow_m3_s * 60.0e6,
                mean_velocity_m_s * 100.0,
                wall_shear_stress_pa,
                reynolds))
            push!(stack, (child,
                path_pressure_drop_pa + segment_pressure_drop_pa))
        end
        if active_children == 0 && vertex != tree.root_vertex &&
                tree.subtree_terminal_count[vertex] > 0
            active_terminal_count += 1
            terminal_pressure_drop_pa[vertex] = path_pressure_drop_pa
        end
    end

    pressure_budget_mmhg = network.role === :arterial ?
        parameters.aortic_root_pressure_mmhg -
            parameters.arterial_interface_pressure_mmhg :
        parameters.venous_interface_pressure_mmhg -
            parameters.right_atrial_pressure_mmhg
    for pressure_drop_pa in values(terminal_pressure_drop_pa)
        pressure_drop_mmhg = pressure_drop_pa / _MMHG_TO_PA
        _metric_reservoir_push!(terminal_metrics, SVector(
            pressure_drop_mmhg,
            pressure_drop_mmhg / pressure_budget_mmhg))
    end
    expected_terminal_count = length(terminal_flow)
    terminal_identity_valid = duplicate_terminal_count == 0 &&
        length(terminal_vertices) == expected_terminal_count &&
        active_terminal_count == expected_terminal_count &&
        all(haskey(terminal_pressure_drop_pa, vertex)
            for vertex in terminal_vertices)
    root_flow_m3_s = tree.subtree_terminal_count[tree.root_vertex] *
        reference_terminal_flow_m3_s
    exchange_flow_m3_s = sum(flow_values)
    flow_conservation_relative_residual = abs(
        root_flow_m3_s - exchange_flow_m3_s) /
        max(exchange_flow_m3_s, eps(Float64))
    terminal_summary = _metric_reservoir_summary(terminal_metrics, 1)
    maximum_pressure_budget_fraction = terminal_summary.maximum /
        pressure_budget_mmhg
    pressure_budget_valid =
        maximum_pressure_budget_fraction <= 1.0 + 1.0e-10
    laminar_valid = maximum_reynolds < laminar_reynolds_limit
    valid = equal_flow_valid && terminal_identity_valid &&
        flow_conservation_relative_residual <= 1.0e-12 &&
        pressure_budget_valid && laminar_valid
    return (
        valid=valid,
        network=network.name,
        role=network.role,
        active_segment_count=active_segment_count,
        active_terminal_count=active_terminal_count,
        expected_terminal_count=expected_terminal_count,
        duplicate_terminal_count=duplicate_terminal_count,
        terminal_identity_valid=terminal_identity_valid,
        reference_terminal_flow_m3_s=reference_terminal_flow_m3_s,
        reference_root_flow_ml_min=root_flow_m3_s * 60.0e6,
        equal_flow_relative_spread=equal_flow_relative_spread,
        equal_flow_valid=equal_flow_valid,
        flow_conservation_relative_residual=
            flow_conservation_relative_residual,
        pressure_budget_mmhg=pressure_budget_mmhg,
        pressure_budget_valid=pressure_budget_valid,
        maximum_pressure_budget_fraction=
            maximum_pressure_budget_fraction,
        laminar_reynolds_limit=laminar_reynolds_limit,
        laminar_valid=laminar_valid,
        maximum_reynolds=maximum_reynolds,
        maximum_segment_pressure_drop_mmhg=
            maximum_segment_pressure_drop_pa / _MMHG_TO_PA,
        segment_flow_ml_min=_metric_reservoir_summary(segment_metrics, 1),
        segment_mean_velocity_cm_s=
            _metric_reservoir_summary(segment_metrics, 2),
        segment_wall_shear_stress_pa=
            _metric_reservoir_summary(segment_metrics, 3),
        segment_reynolds_number=
            _metric_reservoir_summary(segment_metrics, 4),
        terminal_path_pressure_drop_mmhg=terminal_summary,
        terminal_pressure_budget_fraction=
            _metric_reservoir_summary(terminal_metrics, 2),
        terminal_pressure_drop_pa=terminal_pressure_drop_pa,
    )
end

"""
    calibrate_closed_loop_reference_hemodynamics(networks, exchanges; parameters)

Calibrate each reduced-order exchange so the declared resting flow satisfies
the complete aorta-to-right-atrium pressure balance after the explicit
arterial and venous Poiseuille losses are accounted for. The configured
arterial and venous interface pressures divide the remaining unresolved
resistance into proximal arteriolar, central microvascular, and venular parts.
No vessel geometry or diameter is changed.
"""
function calibrate_closed_loop_reference_hemodynamics(
        networks::AbstractVector{VascularNetwork},
        exchanges::AbstractVector{MicrovascularExchange};
        parameters::MicrovascularExchangeParameters=
            MicrovascularExchangeParameters(),
        maximum_quantile_sample_count::Int=250_000,
        sample_seed::Int=20260728)
    _validate_microvascular_parameters(parameters)
    maximum_quantile_sample_count >= 1 || error(
        "hemodynamic quantile sample count must be positive")
    network_by_name = Dict(network.name => network for network in networks)
    length(network_by_name) == length(networks) || error(
        "hemodynamic calibration requires unique network names")
    path_audits = Dict{String, Any}()
    for (position, network) in enumerate(networks)
        path_audits[network.name] = _reference_network_path_hemodynamics(
            network, exchanges, parameters;
            maximum_quantile_sample_count=maximum_quantile_sample_count,
            sample_seed=sample_seed + 2 * position)
    end
    path_valid = all(audit.valid for audit in values(path_audits))
    total_boundary_pressure_drop_pa =
        (parameters.aortic_root_pressure_mmhg -
         parameters.right_atrial_pressure_mmhg) * _MMHG_TO_PA
    central_pressure_drop_pa =
        (parameters.arterial_interface_pressure_mmhg -
         parameters.venous_interface_pressure_mmhg) * _MMHG_TO_PA
    arterial_explicit_budget_pa =
        (parameters.aortic_root_pressure_mmhg -
         parameters.arterial_interface_pressure_mmhg) * _MMHG_TO_PA
    venous_explicit_budget_pa =
        (parameters.venous_interface_pressure_mmhg -
         parameters.right_atrial_pressure_mmhg) * _MMHG_TO_PA

    calibrated = MicrovascularExchange[]
    sizehint!(calibrated, length(exchanges))
    maximum_pressure_balance_residual_pa = 0.0
    minimum_exchange_pressure_drop_pa = Inf
    if path_valid
        for exchange in exchanges
            arterial_audit = path_audits[exchange.arterial_network]
            venous_audit = path_audits[exchange.venous_network]
            arterial_explicit_drop_pa =
                arterial_audit.terminal_pressure_drop_pa[
                    exchange.arterial_terminal_vertex]
            venous_explicit_drop_pa =
                venous_audit.terminal_pressure_drop_pa[
                    exchange.venous_terminal_vertex]
            unresolved_arterial_drop_pa =
                arterial_explicit_budget_pa - arterial_explicit_drop_pa
            unresolved_venous_drop_pa =
                venous_explicit_budget_pa - venous_explicit_drop_pa
            unresolved_arterial_drop_pa >= -1.0e-8 &&
                unresolved_venous_drop_pa >= -1.0e-8 || error(
                "valid path audit produced a negative unresolved pressure drop")
            unresolved_arterial_drop_pa = max(
                unresolved_arterial_drop_pa, 0.0)
            unresolved_venous_drop_pa = max(
                unresolved_venous_drop_pa, 0.0)
            reference_flow = exchange.reference_flow_m3_s
            central_resistance = central_pressure_drop_pa / reference_flow
            arteriolar_resistance =
                unresolved_arterial_drop_pa / reference_flow +
                parameters.arteriolar_resistance_fraction * central_resistance
            capillary_resistance =
                parameters.capillary_resistance_fraction * central_resistance
            venular_resistance =
                unresolved_venous_drop_pa / reference_flow +
                parameters.venular_resistance_fraction * central_resistance
            exchange_resistance = arteriolar_resistance +
                capillary_resistance + venular_resistance
            exchange_pressure_drop_pa =
                exchange_resistance * reference_flow
            pressure_balance_residual_pa = abs(
                arterial_explicit_drop_pa + exchange_pressure_drop_pa +
                venous_explicit_drop_pa - total_boundary_pressure_drop_pa)
            maximum_pressure_balance_residual_pa = max(
                maximum_pressure_balance_residual_pa,
                pressure_balance_residual_pa)
            minimum_exchange_pressure_drop_pa = min(
                minimum_exchange_pressure_drop_pa,
                exchange_pressure_drop_pa)
            push!(calibrated, MicrovascularExchange(
                exchange.bed_id, exchange.arterial_network,
                exchange.arterial_terminal_vertex, exchange.venous_network,
                exchange.venous_terminal_vertex, exchange.center_cm,
                exchange.geometric_separation_cm, exchange.tissue_volume_cm3,
                exchange.capillary_diameter_cm,
                exchange.capillary_segment_length_cm,
                exchange.hydraulic_path_length_cm,
                exchange.parallel_path_count,
                exchange.mean_cross_connections_per_path,
                exchange.apparent_viscosity_pa_s,
                exchange.structural_capillary_resistance_pa_s_m3,
                reference_flow, exchange_pressure_drop_pa,
                arteriolar_resistance, capillary_resistance,
                venular_resistance, exchange_resistance,
                exchange.blood_volume_cm3,
                exchange.reference_transport_blood_volume_cm3,
                exchange.reference_perfused_capillary_fraction,
                exchange.structural_volume_flow_transit_time_s,
                exchange.exchange_surface_area_cm2,
                :closed_loop_reference_flow_calibrated_cross_connected_plexus,
                exchange.provenance *
                    "; explicit artery/vein pressure losses included"))
        end
    end
    pressure_balance_valid = path_valid &&
        maximum_pressure_balance_residual_pa <=
            1.0e-9 * total_boundary_pressure_drop_pa
    public_path_audits = Dict(name => Base.structdiff(
        audit, (terminal_pressure_drop_pa=audit.terminal_pressure_drop_pa,))
        for (name, audit) in path_audits)
    audit = (
        valid=path_valid && pressure_balance_valid,
        model=:closed_loop_reference_flow_calibration,
        network_audits=public_path_audits,
        aortic_root_pressure_mmhg=parameters.aortic_root_pressure_mmhg,
        arterial_interface_pressure_mmhg=
            parameters.arterial_interface_pressure_mmhg,
        venous_interface_pressure_mmhg=
            parameters.venous_interface_pressure_mmhg,
        right_atrial_pressure_mmhg=parameters.right_atrial_pressure_mmhg,
        total_boundary_pressure_drop_mmhg=
            total_boundary_pressure_drop_pa / _MMHG_TO_PA,
        minimum_exchange_pressure_drop_mmhg=path_valid ?
            minimum_exchange_pressure_drop_pa / _MMHG_TO_PA : NaN,
        maximum_pressure_balance_residual_pa=
            maximum_pressure_balance_residual_pa,
        pressure_balance_valid=pressure_balance_valid,
    )
    return (exchanges=calibrated, audit=audit)
end

"""
    audit_vascular_morphometry(network; ...)

Audit the active, constructed source tree without changing geometry. Exact
population counts, extrema, means, volumes, Murray-law residuals, and terminal
conservation are combined with reproducible uniform-reservoir quantiles. The
quantile sample is explicitly labeled because retaining every segment value in
a multi-million-bed production run would add avoidable gigabytes of memory.

`minimum_work_force_residual` is the normalized norm of the three incident
segment-work vectors at a binary junction. It is diagnostic rather than a
validity gate: anatomical obstacles legitimately turn the unconstrained Fermat
condition into a constrained routing problem.
"""
function audit_vascular_morphometry(
        network::VascularNetwork;
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf,
        plasma_viscosity_pa_s::Float64=1.2e-3,
        discharge_hematocrit::Float64=0.45,
        maximum_quantile_sample_count::Int=250_000,
        sample_seed::Int=20260728,
        relative_tolerance::Float64=1.0e-10)
    isfinite(gamma) && gamma > 0.0 || error(
        "morphometry Murray exponent must be finite and positive")
    isfinite(proximal_gamma) && proximal_gamma > 0.0 || error(
        "morphometry proximal Murray exponent must be finite and positive")
    maximum_quantile_sample_count >= 1 || error(
        "morphometry quantile sample count must be positive")
    0.0 <= relative_tolerance < 1.0 || error(
        "morphometry relative tolerance must lie in [0, 1)")
    _validate_microvascular_parameters(MicrovascularExchangeParameters(
        plasma_viscosity_pa_s=plasma_viscosity_pa_s,
        discharge_hematocrit=discharge_hematocrit))

    tree = network.tree
    topology = tree_topology_audit(tree)
    segment_metrics = _MetricReservoir(
        Val(4), maximum_quantile_sample_count, sample_seed + 1)
    terminal_metrics = _MetricReservoir(
        Val(3), maximum_quantile_sample_count, sample_seed + 2)
    bifurcation_metrics = _MetricReservoir(
        Val(5), maximum_quantile_sample_count, sample_seed + 3)

    active_segment_count = 0
    active_fixed_segment_count = 0
    active_predicted_segment_count = 0
    degenerate_segment_count = 0
    total_length_cm = 0.0
    fixed_length_cm = 0.0
    predicted_length_cm = 0.0
    cylindrical_volume_cm3 = 0.0
    maximum_murray_segment_relative_residual = 0.0
    murray_segment_violation_count = 0
    terminal_diameter_violation_count = 0
    for segment in eachindex(tree.segment_start)
        _active_flow_segment(tree, segment) || continue
        active_segment_count += 1
        tree.is_xcat[segment] ?
            (active_fixed_segment_count += 1) :
            (active_predicted_segment_count += 1)
        length_cm = _segment_length_cm(tree, segment)
        diameter_cm = tree.segment_diameter_cm[segment]
        length_cm > DEGENERATE_SEGMENT_LENGTH_CM ||
            (degenerate_segment_count += 1)
        total_length_cm += length_cm
        tree.is_xcat[segment] ?
            (fixed_length_cm += length_cm) :
            (predicted_length_cm += length_cm)
        cylindrical_volume_cm3 +=
            0.25 * pi * diameter_cm^2 * length_cm
        count = tree.subtree_terminal_count[tree.segment_end[segment]]
        diameter_residual = 0.0
        if !tree.is_xcat[segment]
            expected = murray_diameter_from_terminals(
                count, tree.terminal_diameter_cm;
                gamma=gamma, proximal_gamma=proximal_gamma,
                transition_diameter_cm=transition_diameter_cm)
            diameter_residual = abs(diameter_cm - expected) / expected
            maximum_murray_segment_relative_residual = max(
                maximum_murray_segment_relative_residual,
                diameter_residual)
            diameter_residual <= relative_tolerance ||
                (murray_segment_violation_count += 1)
            if count == 1
                abs(diameter_cm - tree.terminal_diameter_cm) /
                    tree.terminal_diameter_cm <= relative_tolerance ||
                    (terminal_diameter_violation_count += 1)
            end
        end
        _metric_reservoir_push!(segment_metrics, SVector(
            length_cm, diameter_cm, length_cm / diameter_cm,
            diameter_residual))
    end

    terminal_count = 0
    cumulative_flow_path_resistance_sum = 0.0
    stack = Tuple{Int, Float64, Float64}[(tree.root_vertex, 0.0, 0.0)]
    root_point = tree.vertices[tree.root_vertex]
    while !isempty(stack)
        vertex, path_length_cm, path_resistance = pop!(stack)
        active_children = 0
        for child in tree.children[vertex]
            segment = tree.incoming_segment[child]
            _active_flow_segment(tree, segment) || continue
            active_children += 1
            length_cm = _segment_length_cm(tree, segment)
            diameter_cm = tree.segment_diameter_cm[segment]
            viscosity = plasma_viscosity_pa_s *
                _pries_1992_relative_viscosity(
                    1.0e4 * diameter_cm, discharge_hematocrit)
            resistance = _poiseuille_resistance_si(
                length_cm, diameter_cm, viscosity)
            push!(stack, (child, path_length_cm + length_cm,
                          path_resistance + resistance))
        end
        if active_children == 0 && vertex != tree.root_vertex
            incoming = tree.incoming_segment[vertex]
            incoming != 0 && _active_flow_segment(tree, incoming) || continue
            terminal_count += 1
            chord_cm = norm(tree.vertices[vertex] - root_point)
            tortuosity = chord_cm > DEGENERATE_SEGMENT_LENGTH_CM ?
                path_length_cm / chord_cm : 1.0
            _metric_reservoir_push!(terminal_metrics, SVector(
                path_length_cm, tortuosity, path_resistance))
            cumulative_flow_path_resistance_sum += path_resistance
        end
    end

    binary_bifurcation_count = 0
    constrained_predicted_bifurcation_count = 0
    active_nonbinary_branchpoint_count = 0
    predicted_nonbinary_branchpoint_count = 0
    terminal_count_conservation_violation_count = 0
    maximum_terminal_count_conservation_residual = 0
    maximum_murray_bifurcation_relative_residual = 0.0
    murray_bifurcation_violation_count = 0
    for vertex in eachindex(tree.vertices)
        incoming = tree.incoming_segment[vertex]
        incoming != 0 && _active_flow_segment(tree, incoming) || continue
        first_child = 0
        second_child = 0
        child_count = 0
        child_terminal_sum = 0
        all_incident_predicted = !tree.is_xcat[incoming]
        for child in tree.children[vertex]
            segment = tree.incoming_segment[child]
            _active_flow_segment(tree, segment) || continue
            child_count += 1
            child_count == 1 && (first_child = segment)
            child_count == 2 && (second_child = segment)
            child_terminal_sum +=
                tree.subtree_terminal_count[tree.segment_end[segment]]
            all_incident_predicted &= !tree.is_xcat[segment]
        end
        child_count >= 2 || continue
        parent_terminals =
            tree.subtree_terminal_count[tree.segment_end[incoming]]
        conservation_residual = abs(parent_terminals - child_terminal_sum)
        maximum_terminal_count_conservation_residual = max(
            maximum_terminal_count_conservation_residual,
            conservation_residual)
        conservation_residual == 0 ||
            (terminal_count_conservation_violation_count += 1)
        if child_count != 2
            active_nonbinary_branchpoint_count += 1
            all_incident_predicted &&
                (predicted_nonbinary_branchpoint_count += 1)
            continue
        end
        binary_bifurcation_count += 1
        all_incident_predicted &&
            (constrained_predicted_bifurcation_count += 1)
        first_child_vertex = tree.segment_end[first_child]
        second_child_vertex = tree.segment_end[second_child]
        parent_vertex = tree.segment_start[incoming]
        junction = tree.vertices[vertex]
        parent_direction = tree.vertices[parent_vertex] - junction
        first_direction = tree.vertices[first_child_vertex] - junction
        second_direction = tree.vertices[second_child_vertex] - junction
        lengths = (norm(parent_direction), norm(first_direction),
                   norm(second_direction))
        any(length -> length <= DEGENERATE_SEGMENT_LENGTH_CM, lengths) &&
            continue
        parent_unit = parent_direction / lengths[1]
        first_unit = first_direction / lengths[2]
        second_unit = second_direction / lengths[3]
        parent_diameter = tree.segment_diameter_cm[incoming]
        first_diameter = tree.segment_diameter_cm[first_child]
        second_diameter = tree.segment_diameter_cm[second_child]
        denominator = parent_diameter^gamma
        murray_residual = abs(denominator -
            first_diameter^gamma - second_diameter^gamma) / denominator
        maximum_murray_bifurcation_relative_residual = max(
            maximum_murray_bifurcation_relative_residual, murray_residual)
        all_incident_predicted && murray_residual > relative_tolerance &&
            (murray_bifurcation_violation_count += 1)
        daughter_angle_deg = acosd(clamp(
            dot(first_unit, second_unit), -1.0, 1.0))
        minimum_parent_daughter_angle_deg = min(
            acosd(clamp(dot(parent_unit, first_unit), -1.0, 1.0)),
            acosd(clamp(dot(parent_unit, second_unit), -1.0, 1.0)))
        symmetry_ratio = min(first_diameter, second_diameter) /
            max(first_diameter, second_diameter)
        counts = (
            parent_terminals,
            tree.subtree_terminal_count[tree.segment_end[first_child]],
            tree.subtree_terminal_count[tree.segment_end[second_child]])
        diameters = (parent_diameter, first_diameter, second_diameter)
        work_weights = ntuple(index -> _normalized_minimum_work_density(
            counts[index], diameters[index], tree.terminal_diameter_cm), 3)
        force_residual = norm(
            work_weights[1] * parent_unit +
            work_weights[2] * first_unit +
            work_weights[3] * second_unit) / sum(work_weights)
        _metric_reservoir_push!(bifurcation_metrics, SVector(
            daughter_angle_deg, minimum_parent_daughter_angle_deg,
            symmetry_ratio, murray_residual, force_residual))
    end

    valid = topology.valid && active_segment_count > 0 &&
        terminal_count > 0 && degenerate_segment_count == 0 &&
        murray_segment_violation_count == 0 &&
        terminal_diameter_violation_count == 0 &&
        terminal_count_conservation_violation_count == 0 &&
        predicted_nonbinary_branchpoint_count == 0 &&
        murray_bifurcation_violation_count == 0
    return (
        valid=valid,
        network=network.name,
        role=network.role,
        flow_orientation=network.flow_orientation,
        active_segment_count=active_segment_count,
        active_fixed_segment_count=active_fixed_segment_count,
        active_predicted_segment_count=active_predicted_segment_count,
        terminal_count=terminal_count,
        binary_bifurcation_count=binary_bifurcation_count,
        predicted_binary_bifurcation_count=
            constrained_predicted_bifurcation_count,
        active_nonbinary_branchpoint_count=active_nonbinary_branchpoint_count,
        predicted_nonbinary_branchpoint_count=
            predicted_nonbinary_branchpoint_count,
        degenerate_segment_count=degenerate_segment_count,
        total_length_cm=total_length_cm,
        fixed_length_cm=fixed_length_cm,
        predicted_length_cm=predicted_length_cm,
        cylindrical_vessel_volume_cm3=cylindrical_volume_cm3,
        mean_terminal_path_resistance_pa_s_m3=
            cumulative_flow_path_resistance_sum / terminal_count,
        maximum_murray_segment_relative_residual=
            maximum_murray_segment_relative_residual,
        murray_segment_violation_count=murray_segment_violation_count,
        terminal_diameter_violation_count=terminal_diameter_violation_count,
        maximum_terminal_count_conservation_residual=
            maximum_terminal_count_conservation_residual,
        terminal_count_conservation_violation_count=
            terminal_count_conservation_violation_count,
        maximum_murray_bifurcation_relative_residual=
            maximum_murray_bifurcation_relative_residual,
        murray_bifurcation_violation_count=
            murray_bifurcation_violation_count,
        quantile_sample_seed=sample_seed,
        maximum_quantile_sample_count=maximum_quantile_sample_count,
        segment_length_cm=_metric_reservoir_summary(segment_metrics, 1),
        segment_diameter_cm=_metric_reservoir_summary(segment_metrics, 2),
        segment_length_to_diameter=
            _metric_reservoir_summary(segment_metrics, 3),
        predicted_segment_murray_relative_residual=
            _metric_reservoir_summary(segment_metrics, 4),
        terminal_path_length_cm=
            _metric_reservoir_summary(terminal_metrics, 1),
        terminal_path_tortuosity=
            _metric_reservoir_summary(terminal_metrics, 2),
        terminal_path_resistance_pa_s_m3=
            _metric_reservoir_summary(terminal_metrics, 3),
        daughter_angle_deg=
            _metric_reservoir_summary(bifurcation_metrics, 1),
        minimum_parent_daughter_angle_deg=
            _metric_reservoir_summary(bifurcation_metrics, 2),
        daughter_diameter_symmetry_ratio=
            _metric_reservoir_summary(bifurcation_metrics, 3),
        bifurcation_murray_relative_residual=
            _metric_reservoir_summary(bifurcation_metrics, 4),
        minimum_work_force_residual=
            _metric_reservoir_summary(bifurcation_metrics, 5),
        topology_valid=topology.valid,
    )
end

function assert_vascular_morphometry!(audit)
    audit.valid || error(
        "vascular morphometry audit failed for $(audit.network): " *
        "degenerate=$(audit.degenerate_segment_count), " *
        "Murray_segments=$(audit.murray_segment_violation_count), " *
        "Murray_bifurcations=$(audit.murray_bifurcation_violation_count), " *
        "terminal_diameters=$(audit.terminal_diameter_violation_count), " *
        "terminal_conservation=" *
        "$(audit.terminal_count_conservation_violation_count), " *
        "predicted_nonbinary=$(audit.predicted_nonbinary_branchpoint_count)")
    return audit
end

function _active_flow_vertex_degrees(network::VascularNetwork)
    tree = network.tree
    degree = zeros(Int, length(tree.vertices))
    active_segments = 0
    for segment in eachindex(tree.segment_start)
        _active_flow_segment(tree, segment) || continue
        degree[tree.segment_start[segment]] += 1
        degree[tree.segment_end[segment]] += 1
        active_segments += 1
    end
    return degree, active_segments
end

"""
    audit_closed_coronary_circulation(networks, exchanges)

Audit the active flow graph.  Declared aortic roots and the right-atrial venous
root are the only allowed degree-one nodes.  Every predicted distal terminal
must participate in exactly one exchange.  The undirected graph must be one
component and must contain cycles; physiological direction remains
aorta -> artery -> exchange -> vein -> right atrium.
"""
function audit_closed_coronary_circulation(
        networks::AbstractVector{VascularNetwork},
        exchanges::AbstractVector{MicrovascularExchange})
    isempty(networks) && error("closed-circulation audit requires networks")
    isempty(exchanges) && error("closed-circulation audit requires exchanges")
    network_by_name = Dict(network.name => network for network in networks)
    length(network_by_name) == length(networks) || error(
        "closed-circulation network names must be unique")
    all(tree_topology_audit(network.tree).valid for network in networks) ||
        error("closed-circulation audit requires valid source-tree topology")

    degrees = Dict{String, Vector{Int}}()
    active_segment_count = 0
    for network in networks
        degree, count = _active_flow_vertex_degrees(network)
        degrees[network.name] = degree
        active_segment_count += count
    end
    seen_arterial = Set{Tuple{String, Int}}()
    seen_venous = Set{Tuple{String, Int}}()
    for exchange in exchanges
        artery = get(network_by_name, exchange.arterial_network, nothing)
        vein = get(network_by_name, exchange.venous_network, nothing)
        artery === nothing && error(
            "exchange $(exchange.bed_id) references an unknown artery")
        vein === nothing && error(
            "exchange $(exchange.bed_id) references an unknown vein")
        artery.role === :arterial && vein.role === :venous || error(
            "exchange $(exchange.bed_id) has reversed vessel roles")
        arterial_key = (artery.name, exchange.arterial_terminal_vertex)
        venous_key = (vein.name, exchange.venous_terminal_vertex)
        arterial_key in seen_arterial && error(
            "arterial terminal $(arterial_key) belongs to multiple exchanges")
        venous_key in seen_venous && error(
            "venous terminal $(venous_key) belongs to multiple exchanges")
        push!(seen_arterial, arterial_key)
        push!(seen_venous, venous_key)
        isempty(artery.tree.children[exchange.arterial_terminal_vertex]) ||
            error("exchange arterial endpoint is not a terminal")
        isempty(vein.tree.children[exchange.venous_terminal_vertex]) ||
            error("exchange venous endpoint is not a terminal")
        degrees[artery.name][exchange.arterial_terminal_vertex] += 1
        degrees[vein.name][exchange.venous_terminal_vertex] += 1
    end

    missing_predicted_terminals = Tuple{String, Int}[]
    dangling_internal_nodes = Tuple{String, Int, Int}[]
    active_vertex_count = 0
    boundary_node_count = 0
    for network in networks
        tree = network.tree
        degree = degrees[network.name]
        for vertex in eachindex(tree.vertices)
            degree[vertex] > 0 || continue
            active_vertex_count += 1
            if vertex == tree.root_vertex
                boundary_node_count += 1
                continue
            end
            degree[vertex] == 1 && push!(
                dangling_internal_nodes, (network.name, vertex, degree[vertex]))
        end
        for vertex in eachindex(tree.vertices)
            isempty(tree.children[vertex]) || continue
            incoming = tree.incoming_segment[vertex]
            incoming == 0 && continue
            tree.is_xcat[incoming] && continue
            key = (network.name, vertex)
            if network.role === :arterial
                key in seen_arterial || push!(missing_predicted_terminals, key)
            else
                key in seen_venous || push!(missing_predicted_terminals, key)
            end
        end
    end

    # Every source tree is connected.  Exchanges therefore induce a much
    # smaller component graph over network names; auditing that quotient is
    # equivalent to auditing connectivity of the full streamed graph.
    network_names = sort!(collect(keys(network_by_name)))
    network_id = Dict(name => index for (index, name) in enumerate(network_names))
    parent = collect(eachindex(network_names))
    function root(index::Int)
        while parent[index] != index
            parent[index] = parent[parent[index]]
            index = parent[index]
        end
        return index
    end
    for exchange in exchanges
        first = root(network_id[exchange.arterial_network])
        second = root(network_id[exchange.venous_network])
        first == second || (parent[second] = first)
    end
    component_count = length(unique(root(index) for index in eachindex(parent)))
    total_edge_count = active_segment_count + length(exchanges)
    cycle_rank = total_edge_count - active_vertex_count + component_count
    valid = isempty(missing_predicted_terminals) &&
        isempty(dangling_internal_nodes) && component_count == 1 &&
        cycle_rank > 0
    return (
        valid=valid,
        network_count=length(networks),
        exchange_count=length(exchanges),
        active_vessel_segment_count=active_segment_count,
        active_vertex_count=active_vertex_count,
        boundary_node_count=boundary_node_count,
        component_count=component_count,
        cycle_rank=cycle_rank,
        missing_predicted_terminal_count=length(missing_predicted_terminals),
        missing_predicted_terminals=missing_predicted_terminals,
        dangling_internal_node_count=length(dangling_internal_nodes),
        dangling_internal_nodes=dangling_internal_nodes,
        excluded_zero_demand_fixed_segments=sum(
            count(segment -> network.tree.is_xcat[segment] &&
                !_active_flow_segment(network.tree, segment),
                eachindex(network.tree.segment_start))
            for network in networks),
    )
end

function _graph_csv_text(value)
    text = string(value)
    if occursin(',', text) || occursin('"', text) || occursin('\n', text)
        return "\"" * replace(text, "\"" => "\"\"") * "\""
    end
    return text
end

@inline _circulation_node_id(network::String, vertex::Int) =
    network * "#" * string(vertex)

function write_microvascular_exchange_csv(
        path::AbstractString,
        exchanges::AbstractVector{MicrovascularExchange})
    mkpath(dirname(path))
    open(path, "w") do io
        println(io,
            "bed_id,arterial_network,arterial_terminal_vertex,venous_network," *
            "venous_terminal_vertex,center_x_cm,center_y_cm,center_z_cm," *
            "geometric_separation_cm,tissue_volume_cm3,capillary_diameter_um," *
            "capillary_segment_length_um,hydraulic_path_length_um," *
            "parallel_path_count,mean_cross_connections_per_path," *
            "apparent_viscosity_pa_s,structural_capillary_resistance_pa_s_m3," *
            "reference_flow_m3_s,reference_pressure_drop_pa," *
            "arteriolar_resistance_pa_s_m3,capillary_resistance_pa_s_m3," *
            "venular_resistance_pa_s_m3,resistance_pa_s_m3," *
            "blood_volume_cm3,reference_transport_blood_volume_cm3," *
            "reference_perfused_capillary_fraction," *
            "structural_volume_flow_transit_time_s," *
            "exchange_surface_area_cm2,model,provenance")
        for exchange in exchanges
            println(io, join((
                exchange.bed_id, exchange.arterial_network,
                exchange.arterial_terminal_vertex, exchange.venous_network,
                exchange.venous_terminal_vertex, exchange.center_cm[1],
                exchange.center_cm[2], exchange.center_cm[3],
                exchange.geometric_separation_cm, exchange.tissue_volume_cm3,
                1.0e4 * exchange.capillary_diameter_cm,
                1.0e4 * exchange.capillary_segment_length_cm,
                1.0e4 * exchange.hydraulic_path_length_cm,
                exchange.parallel_path_count,
                exchange.mean_cross_connections_per_path,
                exchange.apparent_viscosity_pa_s,
                exchange.structural_capillary_resistance_pa_s_m3,
                exchange.reference_flow_m3_s,
                exchange.reference_pressure_drop_pa,
                exchange.arteriolar_resistance_pa_s_m3,
                exchange.capillary_resistance_pa_s_m3,
                exchange.venular_resistance_pa_s_m3,
                exchange.resistance_pa_s_m3, exchange.blood_volume_cm3,
                exchange.reference_transport_blood_volume_cm3,
                exchange.reference_perfused_capillary_fraction,
                exchange.structural_volume_flow_transit_time_s,
                exchange.exchange_surface_area_cm2, exchange.model,
                _graph_csv_text(exchange.provenance)), ','))
        end
    end
    return path
end

"""
    write_closed_circulation_graph(node_path, edge_path, networks, exchanges)

Stream a general directed graph contract suitable for a nodal pressure/flow
solver.  It is intentionally separate from the legacy tree CSV consumed by
FlowContrastSim.  Zero-demand fixed XCAT stubs remain in the complete geometry
export but are omitted here and counted by the topology audit.
"""
function write_closed_circulation_graph(
        node_path::AbstractString,
        edge_path::AbstractString,
        networks::AbstractVector{VascularNetwork},
        exchanges::AbstractVector{MicrovascularExchange};
        discharge_hematocrit::Float64=0.45,
        plasma_viscosity_pa_s::Float64=1.2e-3)
    audit = audit_closed_coronary_circulation(networks, exchanges)
    audit.valid || error(
        "closed-circulation graph failed topology audit: " *
        "missing_terminals=$(audit.missing_predicted_terminal_count), " *
        "dangling=$(audit.dangling_internal_node_count), " *
        "components=$(audit.component_count), cycles=$(audit.cycle_rank)")
    mkpath(dirname(node_path))
    mkpath(dirname(edge_path))
    active_degrees = Dict(
        network.name => first(_active_flow_vertex_degrees(network))
        for network in networks)
    for exchange in exchanges
        active_degrees[exchange.arterial_network][
            exchange.arterial_terminal_vertex] += 1
        active_degrees[exchange.venous_network][
            exchange.venous_terminal_vertex] += 1
    end
    open(node_path, "w") do io
        println(io,
            "node_id,network,role,storage_vertex,x_cm,y_cm,z_cm,node_kind," *
            "boundary_name,degree")
        for network in networks
            tree = network.tree
            degree = active_degrees[network.name]
            for vertex in eachindex(tree.vertices)
                degree[vertex] > 0 || continue
                kind = vertex == tree.root_vertex ?
                    (network.role === :arterial ? :aortic_inlet :
                     :right_atrial_outlet) :
                    (isempty(tree.children[vertex]) ?
                        :microvascular_interface : :vascular_junction)
                point = tree.vertices[vertex]
                boundary_name = vertex == tree.root_vertex ?
                    network.outlet : ""
                println(io, join((
                    _circulation_node_id(network.name, vertex), network.name,
                    network.role, vertex, point[1], point[2], point[3],
                    kind, boundary_name, degree[vertex]), ','))
            end
        end
    end

    open(edge_path, "w") do io
        println(io,
            "edge_id,edge_type,from_node,to_node,network,role," *
            "geometric_length_cm,hydraulic_length_cm,diameter_um," *
            "parallel_conduits,resistance_pa_s_m3," *
            "structural_resistance_pa_s_m3,reference_flow_m3_s," *
            "reference_pressure_drop_pa,arteriolar_resistance_pa_s_m3," *
            "capillary_resistance_pa_s_m3,venular_resistance_pa_s_m3," *
            "blood_volume_cm3,transport_blood_volume_cm3," *
            "perfused_capillary_fraction,structural_transit_time_s," *
            "tissue_volume_cm3,is_xcat,bed_id,model,provenance")
        edge_id = 0
        for network in networks
            tree = network.tree
            for segment in eachindex(tree.segment_start)
                _active_flow_segment(tree, segment) || continue
                edge_id += 1
                storage_start = tree.segment_start[segment]
                storage_end = tree.segment_end[segment]
                flow_from, flow_to = network.flow_orientation ===
                    :away_from_root ? (storage_start, storage_end) :
                    (storage_end, storage_start)
                length_cm = norm(
                    tree.vertices[storage_end] - tree.vertices[storage_start])
                diameter_cm = tree.segment_diameter_cm[segment]
                relative_viscosity = _pries_1992_relative_viscosity(
                    1.0e4 * diameter_cm, discharge_hematocrit)
                viscosity = plasma_viscosity_pa_s * relative_viscosity
                resistance = _poiseuille_resistance_si(
                    length_cm, diameter_cm, viscosity)
                volume_cm3 = 0.25 * pi * diameter_cm^2 * length_cm
                println(io, join((
                    edge_id, :resolved_vessel,
                    _circulation_node_id(network.name, flow_from),
                    _circulation_node_id(network.name, flow_to),
                    network.name, network.role, length_cm, length_cm,
                    1.0e4 * diameter_cm, 1.0, resistance, resistance,
                    "", "", "", "", "", volume_cm3, volume_cm3,
                    1.0, "", 0.0, tree.is_xcat[segment], 0,
                    :poiseuille_pries_1992,
                    tree.is_xcat[segment] ? :xcat : :predicted), ','))
            end
        end
        for exchange in exchanges
            edge_id += 1
            println(io, join((
                edge_id, :microvascular_exchange,
                _circulation_node_id(exchange.arterial_network,
                    exchange.arterial_terminal_vertex),
                _circulation_node_id(exchange.venous_network,
                    exchange.venous_terminal_vertex),
                "", :microvascular, exchange.geometric_separation_cm,
                exchange.hydraulic_path_length_cm,
                1.0e4 * exchange.capillary_diameter_cm,
                exchange.parallel_path_count,
                exchange.resistance_pa_s_m3,
                exchange.structural_capillary_resistance_pa_s_m3,
                exchange.reference_flow_m3_s,
                exchange.reference_pressure_drop_pa,
                exchange.arteriolar_resistance_pa_s_m3,
                exchange.capillary_resistance_pa_s_m3,
                exchange.venular_resistance_pa_s_m3,
                exchange.blood_volume_cm3,
                exchange.reference_transport_blood_volume_cm3,
                exchange.reference_perfused_capillary_fraction,
                exchange.structural_volume_flow_transit_time_s,
                exchange.tissue_volume_cm3, false, exchange.bed_id,
                exchange.model, _graph_csv_text(exchange.provenance)), ','))
        end
    end
    return (nodes=node_path, edges=edge_path, audit=audit)
end
