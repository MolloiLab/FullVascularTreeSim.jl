"""
Diagnose fixed-XCAT-to-myocardium root ingress without constructing a vessel.

Usage:
    julia --project=. --threads=auto scripts/diagnose_coronary_root_ingress.jl \
        CONFIG.toml NETWORK LOCAL_SITE [ROUTE_GRAPH_CACHE]

`LOCAL_SITE` is the one-based outlet index within `NETWORK` after the exact
capacity-constrained partition (the index printed by a construction failure).
The script is read-only with respect to anatomy and performs no tree mutation.
It compares the strict zero-gap contract with geometry-derived finite bounds
and an unbounded diagnostic, while retaining every domain, same-tree,
cross-network, reserved-outlet, and finite-radius predicate.
"""

using LinearAlgebra
using StaticArrays
using TOML
using VascularTreeSim

length(ARGS) >= 3 || error(
    "usage: diagnose_coronary_root_ingress.jl CONFIG NETWORK LOCAL_SITE " *
    "[ROUTE_GRAPH_CACHE]")

const CONFIG_PATH = abspath(ARGS[1])
const NETWORK_NAME = String(ARGS[2])
const LOCAL_SITE = parse(Int, ARGS[3])
const ROUTE_GRAPH_CACHE = length(ARGS) >= 4 ? abspath(ARGS[4]) : nothing

function main()
parsed = TOML.parsefile(CONFIG_PATH)
config = load_organ_config(CONFIG_PATH)
full = parsed["full_vascular"]
microvascular = parsed["microvascular"]

microvascular_parameters = MicrovascularExchangeParameters(
    capillary_diameter_cm=Float64(
        microvascular["capillary_diameter_cm"]),
    capillary_segment_length_cm=Float64(
        microvascular["capillary_segment_length_cm"]),
    functional_path_length_cm=Float64(
        microvascular["functional_path_length_cm"]),
    cross_connection_spacing_cm=Float64(
        microvascular["cross_connection_spacing_cm"]),
    capillary_length_density_cm_per_cm3=Float64(
        microvascular["capillary_length_density_cm_per_cm3"]),
    plasma_viscosity_pa_s=Float64(
        microvascular["plasma_viscosity_pa_s"]),
    discharge_hematocrit=Float64(
        microvascular["discharge_hematocrit"]),
    myocardial_density_g_per_cm3=Float64(get(
        microvascular, "myocardial_density_g_per_cm3", 1.055)),
    resting_perfusion_ml_min_g=Float64(get(
        microvascular, "resting_perfusion_ml_min_g", 0.8)),
    aortic_root_pressure_mmhg=Float64(get(
        microvascular, "aortic_root_pressure_mmhg", 95.0)),
    arterial_interface_pressure_mmhg=Float64(get(
        microvascular, "arterial_interface_pressure_mmhg", 32.0)),
    venous_interface_pressure_mmhg=Float64(get(
        microvascular, "venous_interface_pressure_mmhg", 18.0)),
    right_atrial_pressure_mmhg=Float64(get(
        microvascular, "right_atrial_pressure_mmhg", 5.0)),
    reference_capillary_transit_time_s=Float64(get(
        microvascular, "reference_capillary_transit_time_s", 1.21)),
    arteriolar_resistance_fraction=Float64(get(
        microvascular, "arteriolar_resistance_fraction", 0.60)),
    capillary_resistance_fraction=Float64(get(
        microvascular, "capillary_resistance_fraction", 0.30)),
    venular_resistance_fraction=Float64(get(
        microvascular, "venular_resistance_fraction", 0.10)),
    provenance=String(microvascular["provenance"]),
)

println("[root-ingress] parsing XCAT and rebuilding the immutable run contract")
surfaces = parse_xcat_nrb(config.nrb_path)
objects = xcat_object_dict(surfaces)
domain = build_voxel_shell_domain_floodfill(
    objects[config.outer_surface],
    [objects[name] for name in config.cavity_surfaces];
    coordinate_scale=config.coordinate_scale,
    voxel_spacing_cm=config.voxel_spacing_cm,
    outer_samples=config.outer_samples,
    cavity_samples=config.cavity_samples,
    dilation_radius=config.dilation_radius,
    tube_cavity_max_distance_cm=config.tube_cavity_max_distance_cm,
    coarse_seed_cm=config.coarse_seed_cm)

centerline_names = unique(vcat(
    [config.reference_surface],
    [spec.root_anchor_surface for spec in config.vessel_trees],
    reduce(vcat, [spec.surface_names for spec in config.vessel_trees];
           init=String[])))
centerlines = [xcat_centerline_from_surface(objects[name])
               for name in centerline_names]
xcat_trees = build_vessel_trees(centerlines, config)
spec_by_name = Dict(spec.name => spec for spec in config.vessel_trees)
growth_trees = Dict{String, GrowthTree}()
for spec in config.vessel_trees
    tree = growth_tree_from_xcat(
        spec.name, xcat_trees[spec.name];
        terminal_diameter_cm=config.terminal_diameter_cm,
        root_diameter_cm=spec.root_capacity_diameter_cm > 0.0 ?
            spec.root_capacity_diameter_cm : nothing,
        root_capacity_diameter_mode=spec.root_capacity_diameter_mode)
    if spec.role === :venous
        anchor_samples, _, _, _ = xcat_sample_surface(
            objects[spec.root_anchor_surface];
            n_u=96, n_v=72, orient_outward=false)
        best_distance_cm = Inf
        best_vertex = 0
        for vertex in eachindex(tree.vertices), raw_point in anchor_samples
            distance_cm = norm(
                tree.vertices[vertex] - config.coordinate_scale * raw_point)
            distance_cm < best_distance_cm || continue
            best_distance_cm = distance_cm
            best_vertex = vertex
        end
        reroot_fixed_tree!(tree, best_vertex)
    end
    growth_trees[spec.name] = tree
end

fixed_points = reduce(vcat,
    [reduce(vcat, [reshape(collect(point), 1, 3)
                   for point in tree.vertices])
     for tree in values(growth_trees)])
domain = restrict_domain_to_seeded_components(
    domain, fixed_points; require_all_seeds_in_domain=false).domain

arteries = Dict{String, VascularNetwork}()
veins = Dict{String, VascularNetwork}()
for (name, tree) in growth_trees
    network = VascularNetwork(spec_by_name[name], tree)
    (network.role === :arterial ? arteries : veins)[name] = network
end
haskey(arteries, NETWORK_NAME) || haskey(veins, NETWORK_NAME) || error(
    "network $(NETWORK_NAME) is absent from the configuration")

bed_count = Int(full["bed_count"])
myocardial_volume_cm3 = domain_volume_cm3(domain)
arterial_names = sort!(collect(keys(arteries)))
venous_names = sort!(collect(keys(veins)))
interface = calibrate_resolved_microvascular_interface(
    [arteries[name].tree.root_diameter_cm for name in arterial_names],
    [veins[name].tree.root_diameter_cm for name in venous_names];
    bed_count=bed_count,
    tissue_volume_cm3=myocardial_volume_cm3,
    parameters=microvascular_parameters,
    gamma=config.murray_gamma,
    implicit_arteriolar_diameter_cm=Float64(get(
        full, "implicit_arteriolar_diameter_cm",
        full["arterial_terminal_diameter_cm"])),
    implicit_venular_diameter_cm=Float64(get(
        full, "implicit_venular_diameter_cm",
        full["venous_terminal_diameter_cm"])),
    mode=Symbol(lowercase(String(full["terminal_interface_mode"]))),
    maximum_relative_mismatch=Float64(get(
        full, "root_morphometry_maximum_relative_mismatch", 0.15)))
for network in values(arteries)
    set_fixed_tree_terminal_diameter!(
        network.tree, interface.resolved_arterial_terminal_diameter_cm)
end
for network in values(veins)
    set_fixed_tree_terminal_diameter!(
        network.tree, interface.resolved_venous_terminal_diameter_cm)
end

fixed_obstacles = Tuple(growth_collision_obstacle(network)
    for network in vcat(collect(values(arteries)), collect(values(veins))))
bed_candidate_count = max(bed_count, ceil(Int,
    Float64(get(full, "bed_candidate_multiplier", 1.02)) * bed_count))
bed_centers_cm = sample_domain_points(
    domain, bed_candidate_count; method=:bcc)
bed_plan = plan_perfusion_beds(
    domain, bed_centers_cm;
    arterial_terminal_diameter_cm=
        interface.resolved_arterial_terminal_diameter_cm,
    venous_terminal_diameter_cm=
        interface.resolved_venous_terminal_diameter_cm,
    minimum_exchange_gap_cm=Float64(full["minimum_exchange_gap_cm"]),
    angular_candidates=Int(full["bed_orientation_candidates"]),
    fixed_collision_obstacles=fixed_obstacles,
    reject_infeasible_candidates=true,
    maximum_accepted_beds=bed_count)

centers_cm = Matrix{Float64}(undef, bed_count, 3)
for bed in bed_plan.beds
    centers_cm[bed.id, :] .= bed.center_cm
end
arterial_trees = [arteries[name].tree for name in arterial_names]
venous_trees = [veins[name].tree for name in venous_names]
arterial_partition = partition_demand_points_by_tree(
    arterial_trees, centers_cm;
    weights=[tree.root_diameter_cm for tree in arterial_trees],
    names=arterial_names,
    target_counts=interface.arterial_root_bed_quotas,
    use_gpu=false)
venous_partition = partition_demand_points_by_tree(
    venous_trees, centers_cm;
    weights=[tree.root_diameter_cm for tree in venous_trees],
    names=venous_names,
    target_counts=interface.venous_root_bed_quotas,
    use_gpu=false)

role = haskey(arteries, NETWORK_NAME) ? :arterial : :venous
networks = role === :arterial ? arteries : veins
names = role === :arterial ? arterial_names : venous_names
partition = role === :arterial ? arterial_partition : venous_partition
endpoints_cm = role === :arterial ?
    bed_plan.arterial_endpoints_cm : bed_plan.venous_endpoints_cm
owner = findfirst(==(NETWORK_NAME), names)
owner === nothing && error("network ownership index was not found")
planned_points_cm, global_bed_indices = VascularTreeSim._vascular_owned_points(
    endpoints_cm, partition.owners, owner)
1 <= LOCAL_SITE <= length(global_bed_indices) || error(
    "local site $(LOCAL_SITE) is outside $(NETWORK_NAME)'s " *
    "$(length(global_bed_indices)) assigned beds")

graph_block_size = config.graph_stride
graph_points_cm = coverage_target_points_blockwise(
    domain; block_size=graph_block_size)
graph = VascularTreeSim._load_or_build_planned_graph(
    graph_points_cm, domain;
    graph_neighbors=config.graph_neighbors,
    route_shell_balance_weight=config.route_shell_balance_weight,
    ensure_six_face_connectivity=Bool(get(
        full, "route_graph_require_six_face_connectivity", true)),
    connectivity_block_size=graph_block_size,
    cache_path=ROUTE_GRAPH_CACHE)
sgrid = VascularTreeSim._build_graph_spatial_grid(graph)

network = networks[NETWORK_NAME]
tree = network.tree
domain_hi_cm = domain.origin_cm +
    domain.spacing_cm .* SVector{3, Float64}(size(domain.mask))
segment_index = build_segment_index(
    tree;
    cell_size=max(3.0 * config.max_segment_length_cm,
                  maximum(domain.spacing_cm)),
    spatial_bounds_cm=(lo=domain.origin_cm, hi=domain_hi_cm))
collision_state = VascularTreeSim.GrowthCollisionState(
    tree; use_gpu=false, segment_index=segment_index,
    gpu_source_mode=:never)
external_obstacles = Tuple(growth_collision_obstacle(other)
    for other in vcat(collect(values(arteries)), collect(values(veins)))
    if other.name != NETWORK_NAME)

reserved_count = 0
for bed in eachindex(bed_plan.beds)
    arterial_name = arterial_names[Int(arterial_partition.owners[bed])]
    venous_name = venous_names[Int(venous_partition.owners[bed])]
    reserved_count += arterial_name == NETWORK_NAME ? 0 : 1
    reserved_count += venous_name == NETWORK_NAME ? 0 : 1
end
reserved_points_cm = Matrix{Float64}(undef, reserved_count, 3)
reserved_radii_cm = Vector{Float64}(undef, reserved_count)
cursor = 0
for bed in eachindex(bed_plan.beds)
    arterial_owner = Int(arterial_partition.owners[bed])
    arterial_name = arterial_names[arterial_owner]
    if arterial_name != NETWORK_NAME
        cursor += 1
        reserved_points_cm[cursor, :] .=
            bed_plan.arterial_endpoints_cm[bed, :]
        reserved_radii_cm[cursor] =
            0.5 * arterial_trees[arterial_owner].terminal_diameter_cm
    end
    venous_owner = Int(venous_partition.owners[bed])
    venous_name = venous_names[venous_owner]
    if venous_name != NETWORK_NAME
        cursor += 1
        reserved_points_cm[cursor, :] .=
            bed_plan.venous_endpoints_cm[bed, :]
        reserved_radii_cm[cursor] =
            0.5 * venous_trees[venous_owner].terminal_diameter_cm
    end
end
cursor == reserved_count || error("reserved outlet count changed")

outlet_grid = VascularTreeSim._planned_outlet_point_grid(planned_points_cm)
reserved_grid = VascularTreeSim._planned_outlet_point_grid(reserved_points_cm)
completed_sites = falses(size(planned_points_cm, 1))
candidate_radius_cm = 0.5 * tree.terminal_diameter_cm
additional_edge_clearance = (edge_start, edge_stop) -> begin
    VascularTreeSim._planned_edge_preserves_outlet_access(
        edge_start, edge_stop, candidate_radius_cm,
        candidate_radius_cm, planned_points_cm, outlet_grid,
        completed_sites; exempt_sites=(LOCAL_SITE,)) || return false
    VascularTreeSim._planned_edge_preserves_reserved_outlet_access(
        edge_start, edge_stop, candidate_radius_cm,
        reserved_points_cm, reserved_radii_cm, reserved_grid)
end

assignments = VascularTreeSim._assign_sites_to_fixed_sources(
    tree, segment_index, planned_points_cm)
territory = only(filter(assignment ->
    LOCAL_SITE in assignment.site_indices, assignments))
source_label = territory.source_label
target_cm = SVector(
    planned_points_cm[LOCAL_SITE, 1],
    planned_points_cm[LOCAL_SITE, 2],
    planned_points_cm[LOCAL_SITE, 3])
eligible_fixed_segments = count(eachindex(tree.segment_start)) do segment
    tree.is_xcat[segment] &&
        tree.segment_label[segment] == source_label &&
        tree.segment_diameter_cm[segment] + 1.0e-14 >=
            tree.terminal_diameter_cm
end
anchors = VascularTreeSim._root_anchor_candidates(
    tree, segment_index, target_cm, source_label, 1,
    tree.terminal_diameter_cm;
    gamma=config.murray_gamma,
    proximal_gamma=config.proximal_murray_gamma,
    transition_diameter_cm=config.murray_transition_diameter_cm,
    enforce_fixed_segment_capacity=false,
    maximum_candidates=eligible_fixed_segments)

voxel_half_diagonal_cm = 0.5 * norm(domain.spacing_cm)
graph_cell_diagonal_cm = graph_block_size * norm(domain.spacing_cm)
gap_bounds_cm = unique(sort(Float64[
    0.0,
    voxel_half_diagonal_cm,
    graph_cell_diagonal_cm,
    0.2,
    0.5,
    Inf,
]))

println("[root-ingress] network=$(NETWORK_NAME) role=$(role) " *
        "local_site=$(LOCAL_SITE) global_bed=$(global_bed_indices[LOCAL_SITE])")
println("[root-ingress] endpoint_cm=$(target_cm) " *
        "source=$(territory.source_id) fixed_segments=$(eligible_fixed_segments) " *
        "anchors=$(length(anchors)) radius_mm=$(10 * candidate_radius_cm)")
println("[root-ingress] voxel_half_diagonal_mm=" *
        "$(10 * voxel_half_diagonal_cm) graph_cell_diagonal_mm=" *
        "$(10 * graph_cell_diagonal_cm)")

first_feasible_anchor = nothing
tested_anchor_count = 0
for (anchor_position, anchor) in enumerate(anchors)
    tested_anchor_count += 1
    gap_results = NamedTuple[]
    for gap_bound_cm in gap_bounds_cm
        diagnostic = Ref{Any}(nothing)
        sources = VascularTreeSim._growth_free_graph_sources(
            graph, domain, tree, segment_index, anchor,
            candidate_radius_cm,
            collision_state.obstacle_radii_cm,
            collision_state.maximum_obstacle_radius_cm,
            collision_state.maximum_xcat_radius_cm;
            max_anchor_gap_cm=gap_bound_cm,
            source_limit=16,
            sgrid=sgrid,
            collision_state=collision_state,
            external_collision_obstacles=external_obstacles,
            additional_edge_clearance=additional_edge_clearance,
            diagnostic_ref=diagnostic)
        source_gaps_cm = Float64[
            VascularTreeSim._growth_xcat_exit_excess_length_cm(
                tree, anchor, graph.points[source], candidate_radius_cm;
                segment_index=segment_index,
                obstacle_radii_cm=collision_state.obstacle_radii_cm,
                maximum_xcat_radius_cm=
                    collision_state.maximum_xcat_radius_cm)
            for source in sources]
        source_details = NamedTuple[]
        for (source_position, source) in enumerate(sources)
            graph_point = graph.points[source]
            committed = VascularTreeSim._densify_path(
                SVector{3, Float64}[anchor.point, graph_point],
                config.max_segment_length_cm)
            invalid_subsegments = Int[]
            for edge in 1:(length(committed) - 1)
                VascularTreeSim._segment_stays_in_voxel_domain(
                    domain, committed[edge], committed[edge + 1]) && continue
                push!(invalid_subsegments, edge)
            end
            connector_length_cm = norm(graph_point - anchor.point)
            exit_gap_cm = source_gaps_cm[source_position]
            push!(source_details, (
                graph_index=source,
                graph_point=graph_point,
                connector_length_cm=connector_length_cm,
                xcat_covered_length_cm=max(
                    connector_length_cm - exit_gap_cm, 0.0),
                exit_gap_cm=exit_gap_cm,
                source_in_domain=point_in_domain(domain, graph_point),
                whole_connector_in_domain=
                    VascularTreeSim._segment_stays_in_voxel_domain(
                        domain, anchor.point, graph_point),
                committed_subsegments=length(committed) - 1,
                invalid_subsegments=invalid_subsegments,
            ))
        end
        push!(gap_results, (
            bound_cm=gap_bound_cm,
            source_count=length(sources),
            minimum_returned_gap_cm=isempty(source_gaps_cm) ? Inf :
                minimum(source_gaps_cm),
            diagnostic=diagnostic[],
            source_details=source_details,
        ))
        isempty(sources) || break
    end
    first_feasible = findfirst(result -> result.source_count > 0, gap_results)
    counts = Dict(
        result.bound_cm => result.source_count for result in gap_results)
    diagnostics = Dict(
        result.bound_cm => result.diagnostic for result in gap_results)
    println("[root-ingress-anchor] rank=$(anchor_position) " *
            "segment=$(anchor.segment) inside_domain=" *
            "$(point_in_domain(domain, anchor.point)) " *
            "distance_to_endpoint_mm=$(10 * norm(anchor.point - target_cm)) " *
            "first_feasible_bound_mm=" *
            "$(first_feasible === nothing ? Inf : 10 * gap_results[first_feasible].bound_cm) " *
            "minimum_returned_gap_mm=" *
            "$(first_feasible === nothing ? Inf : 10 * gap_results[first_feasible].minimum_returned_gap_cm) " *
            "counts=$(counts) diagnostics=$(diagnostics)")
    if first_feasible !== nothing
        for detail in first(
                gap_results[first_feasible].source_details,
                min(4, length(gap_results[first_feasible].source_details)))
            println("[root-ingress-source] rank=$(anchor_position) " *
                    "graph_index=$(detail.graph_index) " *
                    "graph_point=$(detail.graph_point) " *
                    "connector_mm=$(10 * detail.connector_length_cm) " *
                    "xcat_covered_mm=$(10 * detail.xcat_covered_length_cm) " *
                    "exit_gap_mm=$(10 * detail.exit_gap_cm) " *
                    "source_in_domain=$(detail.source_in_domain) " *
                    "whole_connector_in_domain=" *
                    "$(detail.whole_connector_in_domain) " *
                    "committed_subsegments=$(detail.committed_subsegments) " *
                    "invalid_subsegments=$(detail.invalid_subsegments)")
        end
    end
    if first_feasible !== nothing
        first_feasible_anchor = (
            rank=anchor_position,
            segment=anchor.segment,
            bound_cm=gap_results[first_feasible].bound_cm,
            minimum_returned_gap_cm=
                gap_results[first_feasible].minimum_returned_gap_cm,
        )
        break
    end
end

println("[root-ingress-summary] tested_anchors=$(tested_anchor_count) " *
        "eligible_fixed_segments=$(eligible_fixed_segments) " *
        "first_feasible=$(first_feasible_anchor)")
return nothing
end

main()
