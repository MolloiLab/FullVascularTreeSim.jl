#!/usr/bin/env julia

using CUDA
using Serialization
using StaticArrays
using VascularTreeSim

const VTS = VascularTreeSim

function checked_gpu!()
    CUDA.functional() || error("CUDA is not functional")
    VTS.gpu_available() || error(
        "VascularTreeSim CUDA extension is inactive")
    devices = collect(CUDA.devices())
    length(devices) == 1 || error(
        "level-synchronous benchmark requires exactly one visible GPU")
    physical_gpu = get(ENV, "VTS_PHYSICAL_GPUS", "")
    occursin(r"^[0-9]+$", physical_gpu) || error(
        "VTS_PHYSICAL_GPUS must identify one checked physical GPU")
    get(ENV, "CUDA_DEVICE_ORDER", "") == "PCI_BUS_ID" || error(
        "CUDA_DEVICE_ORDER=PCI_BUS_ID is required")
    get(ENV, "CUDA_VISIBLE_DEVICES", "") == physical_gpu || error(
        "CUDA_VISIBLE_DEVICES must equal the checked physical GPU index")
    expected_uuid = lowercase(replace(strip(get(
        ENV, "VTS_EXPECTED_GPU_UUID", "")), r"^GPU-"i => ""))
    isempty(expected_uuid) && error(
        "VTS_EXPECTED_GPU_UUID must record the adjacent NVML UUID")
    observed_uuid = lowercase(string(CUDA.uuid(only(devices))))
    observed_uuid == expected_uuid || error(
        "CUDA UUID $(observed_uuid) does not match NVML UUID " *
        "$(expected_uuid)")
    return physical_gpu, observed_uuid
end

function deterministic_queries(graph::VTS.DomainGraph, count::Int)
    points_cm = Matrix{Float64}(undef, count, 3)
    node_count = length(graph.points)
    for query in 1:count
        node = mod1(65_537 * query, node_count)
        base = graph.points[node]
        code = UInt64(query) * UInt64(0x9e3779b97f4a7c15)
        @inbounds for axis in 1:3
            byte = Float64((code >> (8 * (axis - 1))) & UInt64(0xff))
            # Throughput fixture only: offsets span one 1.6 mm coarse route
            # cell, comparable to the graph discretization. They are not a
            # biological bed sample and are not guaranteed to lie in tissue.
            points_cm[query, axis] =
                base[axis] + (byte / 255.0 - 0.5) * 0.16
        end
    end
    return points_cm
end

function portal_points_matrix(graph::VTS.DomainGraph, portal_nodes)
    points_cm = Matrix{Float64}(undef, length(portal_nodes), 3)
    for (portal, node) in enumerate(portal_nodes)
        point = graph.points[node]
        @inbounds begin
            points_cm[portal, 1] = point[1]
            points_cm[portal, 2] = point[2]
            points_cm[portal, 3] = point[3]
        end
    end
    return points_cm
end

function domain_from_route_payload(payload)
    payload isa Dict || error(
        "route graph payload does not contain its voxel-domain contract")
    mask = payload["domain_mask"]::BitArray{3}
    origin_cm = payload["domain_origin_cm"]::SVector{3, Float64}
    spacing_cm = payload["domain_spacing_cm"]::SVector{3, Float64}
    dummy_grid = VTS.PointCloudGrid(
        1.0, (0.0, 0.0, 0.0), (1, 1, 1),
        Dict{Int, Vector{Int}}())
    return VTS.VoxelShellDomain(
        mask, origin_cm, spacing_cm,
        origin_cm + 0.5 .* spacing_cm .* SVector{3, Float64}(size(mask)),
        zeros(0, 3), zeros(0, 3),
        Matrix{Float64}[], Matrix{Float64}[],
        dummy_grid, VTS.PointCloudGrid[])
end

function main()
    length(ARGS) in (1, 2) || error(
        "usage: benchmark_gpu_level_synchronous_hierarchy.jl " *
        "ROUTE_GRAPH_JLS [TERMINAL_COUNT]")
    graph_path = abspath(ARGS[1])
    terminal_count = length(ARGS) == 2 ? parse(Int, ARGS[2]) : 2_545_000
    clearance_enabled = lowercase(strip(get(
        ENV, "VTS_BENCHMARK_LEVEL_CLEARANCE", "false"))) in
        ("1", "true", "yes", "on")
    global_clearance = clearance_enabled && lowercase(strip(get(
        ENV, "VTS_BENCHMARK_GLOBAL_CLEARANCE", "true"))) in
        ("1", "true", "yes", "on")
    clearance_cell_size_cm = parse(Float64, get(
        ENV, "VTS_BENCHMARK_CLEARANCE_CELL_CM", "0.02"))
    minimum_branch_length_cm = parse(Float64, get(
        ENV, "VTS_BENCHMARK_MIN_BRANCH_CM", "1.0e-6"))
    minimum_branch_length_to_diameter_ratio = parse(Float64, get(
        ENV, "VTS_BENCHMARK_MIN_LENGTH_DIAMETER_RATIO", "0.5"))
    terminal_source = Symbol(lowercase(strip(get(
        ENV, "VTS_BENCHMARK_TERMINAL_SOURCE", "synthetic_graph_jitter"))))
    terminal_source in
        (:synthetic_graph_jitter, :systematic_domain, :bcc_domain) || error(
        "VTS_BENCHMARK_TERMINAL_SOURCE must be synthetic_graph_jitter, " *
        "systematic_domain, or bcc_domain")
    default_portal_mode = terminal_source === :synthetic_graph_jitter ?
        "euclidean_seed" : "certified_voxel"
    portal_mode = Symbol(lowercase(strip(get(
        ENV, "VTS_BENCHMARK_PORTAL_MODE", default_portal_mode))))
    portal_mode in (:euclidean_seed, :certified_voxel) || error(
        "VTS_BENCHMARK_PORTAL_MODE must be euclidean_seed or " *
        "certified_voxel")
    physical_gpu, observed_uuid = checked_gpu!()
    payload = open(deserialize, graph_path)
    graph = payload isa VTS.DomainGraph ? payload : get(payload, "graph", nothing)
    graph isa VTS.DomainGraph || error(
        "route graph checkpoint does not contain a DomainGraph")
    domain = domain_from_route_payload(payload)

    terminals = nothing
    terminal_generation_seconds = @elapsed terminals = if terminal_source ===
            :synthetic_graph_jitter
        deterministic_queries(graph, terminal_count)
    elseif terminal_source === :systematic_domain
        sample_domain_points(domain, terminal_count; method=:deterministic)
    else
        sample_domain_points(domain, terminal_count; method=:bcc,
            use_gpu=true, gpu_device_count=1)
    end
    compact = nothing
    voxel_field = nothing
    terminal_active_ids = nothing
    voxel_map_seconds = 0.0
    voxel_field_seconds = 0.0
    voxel_terminal_map_seconds = 0.0
    voxel_forest_seconds = 0.0
    voxel_forest_audit = nothing
    if portal_mode === :certified_voxel
        voxel_map_seconds = @elapsed compact =
            VTS._compact_voxel_routing_domain(domain)
        graph_points_cm = portal_points_matrix(
            graph, eachindex(graph.points))
        source_active_ids = VTS._voxel_active_ids_for_points(
            compact, domain, graph_points_cm)
        unique!(sort!(source_active_ids))
        voxel_field_seconds = @elapsed voxel_field =
            VTS._certified_voxel_hop_field(
                compact, source_active_ids; use_gpu=true,
                gpu_device_count=1)
        voxel_terminal_map_seconds = @elapsed terminal_active_ids =
            VTS._voxel_active_ids_for_points(
                compact, domain, terminals)
        voxel_forest = nothing
        voxel_forest_seconds = @elapsed voxel_forest =
            VTS._voxel_route_forest_loads(
                voxel_field, terminal_active_ids)
        voxel_forest_audit = voxel_forest.audit
        voxel_forest = nothing
    end
    # Compile both GPU primitives on a bounded prefix before timing.
    warm_count = min(terminal_count, 4_096)
    warm_portals = portal_mode === :certified_voxel ?
        VTS._voxel_route_portal_partition(
            voxel_field, terminal_active_ids[1:warm_count];
            use_gpu=true, voxel_spacing_cm=domain.spacing_cm[1]) :
        VTS._gpu_seeded_route_portal_partition(
            terminals[1:warm_count, :], graph; use_gpu=true)
    warm_portal_points_cm = portal_mode === :certified_voxel ?
        VTS._voxel_active_points_matrix(
            compact, domain, warm_portals.portal_active_ids) :
        portal_points_matrix(graph, warm_portals.portal_nodes)
    warm_order = VTS._grouped_local_morton_order(
        terminals[1:warm_count, :], warm_portals.group_offsets,
        warm_portals.terminal_permutation; use_gpu=true)
    warm_result = VTS._stream_level_synchronous_murray_hierarchy(
        terminals[1:warm_count, :],
        warm_portal_points_cm,
        warm_order.group_offsets, warm_order.terminal_permutation, 0.0039;
        minimum_branch_length_cm=minimum_branch_length_cm,
        minimum_branch_length_to_diameter_ratio=
            minimum_branch_length_to_diameter_ratio,
        contract_unresolved_junctions=false,
        prospective_level_clearance=clearance_enabled,
        prospective_domain=clearance_enabled ? domain : nothing,
        prospective_clearance_grid_cell_size_cm=clearance_cell_size_cm,
        use_gpu=true,
        materialize=clearance_enabled)
    warm_result.audit.valid || error(
        "level-synchronous hierarchy warm-up failed")
    portals = nothing
    portal_seconds = @elapsed portals = if portal_mode === :certified_voxel
        VTS._voxel_route_portal_partition(
            voxel_field, terminal_active_ids;
            use_gpu=true, voxel_spacing_cm=domain.spacing_cm[1])
    else
        VTS._gpu_seeded_route_portal_partition(
            terminals, graph; use_gpu=true)
    end
    portal_points_cm = portal_mode === :certified_voxel ?
        VTS._voxel_active_points_matrix(
            compact, domain, portals.portal_active_ids) :
        portal_points_matrix(graph, portals.portal_nodes)
    local_order = nothing
    local_order_seconds = @elapsed local_order =
        VTS._grouped_local_morton_order(
            terminals, portals.group_offsets,
            portals.terminal_permutation; use_gpu=true)
    streamed_edges = Ref(0)
    streamed_levels = Ref(0)
    clearance_seconds = Ref(0.0)
    clearance_segments = Ref(0)
    clearance_grid_entries = Ref(Int64(0))
    clearance_device_positive_pairs = Ref(Int64(0))
    clearance_exact_conflicts = Ref(Int64(0))
    clearance_invalid_incident_pairs = Ref(Int64(0))
    clearance_committed_rejections = Ref(Int64(0))
    clearance_committed_nonincident_pairs = Ref(Int64(0))
    clearance_committed_incident_pairs = Ref(Int64(0))
    clearance_committed_grid_entries = Ref(Int64(0))
    clearance_domain_rejections = Ref(Int64(0))
    level_edge_counts = Int[]
    level_fallback_counts = Int[]
    level_actual_length_guard_counts = Int[]
    level_endpoint_minimizers = Int[]
    hierarchy = nothing
    hierarchy_seconds = @elapsed hierarchy = if global_clearance
        VTS._globally_screened_level_synchronous_murray_hierarchy(
            terminals, portal_points_cm,
            local_order.group_offsets, local_order.terminal_permutation,
            0.0039;
            minimum_branch_length_cm=minimum_branch_length_cm,
            minimum_branch_length_to_diameter_ratio=
                minimum_branch_length_to_diameter_ratio,
            contract_unresolved_junctions=false,
            prospective_domain=domain,
            prospective_clearance_grid_cell_size_cm=
                clearance_cell_size_cm,
            prospective_domain_use_gpu=true,
            use_gpu=true)
    else
        VTS._stream_level_synchronous_murray_hierarchy(
            terminals, portal_points_cm,
            local_order.group_offsets, local_order.terminal_permutation,
            0.0039;
            minimum_branch_length_cm=minimum_branch_length_cm,
            minimum_branch_length_to_diameter_ratio=
                minimum_branch_length_to_diameter_ratio,
            contract_unresolved_junctions=false,
            prospective_level_clearance=clearance_enabled,
            prospective_domain=clearance_enabled ? domain : nothing,
            prospective_clearance_grid_cell_size_cm=
                clearance_cell_size_cm,
            prospective_domain_use_gpu=clearance_enabled,
            use_gpu=true,
            level_sink=level -> begin
                streamed_edges[] += level.audit.edge_count
                streamed_levels[] += 1
                push!(level_edge_counts, level.audit.edge_count)
                push!(level_fallback_counts,
                    level.audit.constrained_fallback_count)
                push!(level_actual_length_guard_counts,
                    level.audit.actual_edge_length_guard_count)
                push!(level_endpoint_minimizers,
                    level.audit.junction_audit.endpoint_minimizers)
                clearance_enabled || return
                audit = level.audit.prospective_same_level_audit
                clearance_seconds[] +=
                    level.audit.prospective_clearance_seconds
                clearance_segments[] += audit.collision_eligible_count
                clearance_grid_entries[] += audit.grid_entries
                clearance_device_positive_pairs[] +=
                    audit.device_positive_pairs
                clearance_exact_conflicts[] +=
                    audit.nonincident_conflict_pairs
                clearance_invalid_incident_pairs[] +=
                    audit.incident_conflict_pairs
                clearance_committed_rejections[] +=
                    audit.committed_rejected_count
                clearance_committed_nonincident_pairs[] +=
                    audit.committed_nonincident_conflict_pairs
                clearance_committed_incident_pairs[] +=
                    audit.committed_incident_conflict_pairs
                clearance_committed_grid_entries[] +=
                    audit.committed_grid_entries
                clearance_domain_rejections[] +=
                    audit.domain_rejected_count
            end)
    end
    if global_clearance
        streamed_edges[] = hierarchy.audit.edge_count
        streamed_levels[] = hierarchy.audit.level_count
        for audit in hierarchy.level_audits
            push!(level_edge_counts, audit.edge_count)
            push!(level_fallback_counts,
                audit.constrained_fallback_count)
            push!(level_actual_length_guard_counts,
                audit.actual_edge_length_guard_count)
            push!(level_endpoint_minimizers,
                audit.junction_audit.endpoint_minimizers)
        end
        audit = hierarchy.screening_audit
        clearance_seconds[] = hierarchy.audit.global_screening_seconds
        clearance_segments[] = audit.collision_eligible_count
        clearance_grid_entries[] = audit.grid_entries
        clearance_device_positive_pairs[] = audit.device_positive_pairs
        clearance_exact_conflicts[] = audit.nonincident_conflict_pairs
        clearance_invalid_incident_pairs[] = audit.incident_conflict_pairs
        clearance_committed_rejections[] = audit.committed_rejected_count
        clearance_committed_nonincident_pairs[] =
            audit.committed_nonincident_conflict_pairs
        clearance_committed_incident_pairs[] =
            audit.committed_incident_conflict_pairs
        clearance_committed_grid_entries[] = audit.committed_grid_entries
        clearance_domain_rejections[] = audit.domain_rejected_count
    end
    hierarchy.audit.valid || error(
        "level-synchronous hierarchy audit failed")
    streamed_edges[] == hierarchy.audit.edge_count || error(
        "streamed edge count does not match hierarchy audit")

    total_seconds = terminal_generation_seconds + voxel_map_seconds +
        voxel_field_seconds + voxel_terminal_map_seconds +
        voxel_forest_seconds + portal_seconds + local_order_seconds +
        hierarchy_seconds
    println("[gpu-level-synchronous-hierarchy-benchmark]")
    println("cuda_device=$(CUDA.name(CUDA.device()))")
    println("physical_gpu=$(physical_gpu)")
    println("cuda_uuid=$(observed_uuid)")
    println("julia_threads=$(Threads.nthreads())")
    println("scope=" * (terminal_source === :synthetic_graph_jitter ?
        "throughput_fixture_not_biological_geometry" :
        "in_domain_geometry_fixture_not_accepted_bed_plan"))
    println("terminal_source=$(terminal_source)")
    println("portal_mode=$(portal_mode)")
    println("graph_nodes=$(length(graph.points))")
    println("terminals=$(terminal_count)")
    println("active_portals=$(portals.audit.active_portals)")
    println("local_morton_bits_per_axis=$(local_order.audit.coordinate_bits)")
    println("local_order_backend=$(local_order.audit.backend)")
    println("levels=$(hierarchy.audit.level_count)")
    println("edges=$(hierarchy.audit.edge_count)")
    println("internal_vertices=$(hierarchy.audit.internal_vertex_count)")
    println("contracted_internal_edges=" *
        "$(hierarchy.audit.contracted_internal_edge_count)")
    println("minimum_continuous_branch_length_mm=" *
        "$(10minimum_branch_length_cm)")
    println("minimum_branch_length_to_diameter_ratio=" *
        "$(minimum_branch_length_to_diameter_ratio)")
    println("terminal_generation_seconds=$(terminal_generation_seconds)")
    println("voxel_map_seconds=$(voxel_map_seconds)")
    println("voxel_field_seconds=$(voxel_field_seconds)")
    println("voxel_terminal_map_seconds=$(voxel_terminal_map_seconds)")
    println("voxel_forest_load_seconds=$(voxel_forest_seconds)")
    if voxel_forest_audit !== nothing
        println("voxel_fallback_scaffold_valid=$(voxel_forest_audit.valid)")
        println("voxel_fallback_scaffold_edges=$(voxel_forest_audit.edges)")
        println("voxel_fallback_scaffold_active_voxels=" *
            "$(voxel_forest_audit.active_voxels)")
        println("voxel_fallback_scaffold_load_conserved=" *
            "$(voxel_forest_audit.load_conserved)")
    end
    println("portal_partition_seconds=$(portal_seconds)")
    println("local_morton_order_seconds=$(local_order_seconds)")
    println("hierarchy_topology_junction_radius_seconds=$(hierarchy_seconds)")
    println("total_fixture_seconds=$(total_seconds)")
    println("emitted_edges_per_second=" *
            "$(hierarchy.audit.edge_count / hierarchy_seconds)")
    println("cpu_junction_recomputations=" *
            "$(hierarchy.audit.cpu_junction_recomputations)")
    println("high_precision_junction_recomputations=" *
            "$(hierarchy.audit.high_precision_junction_recomputations)")
    println("cpu_constrained_junction_recomputations=" *
            "$(hierarchy.audit.cpu_constrained_junction_recomputations)")
    println("finite_parent_sphere_junctions=" *
            "$(hierarchy.audit.finite_parent_sphere_junctions)")
    println("gpu_finite_parent_sphere_proposals=" *
            "$(hierarchy.audit.gpu_finite_parent_sphere_proposals)")
    println("centroid_backend=$(hierarchy.audit.centroid_backend)")
    println("catastrophic_prefix_subtraction_avoided=" *
            "$(hierarchy.audit.catastrophic_prefix_subtraction_avoided)")
    println("maximum_normalized_kkt_residual=" *
            "$(hierarchy.audit.maximum_normalized_kkt_residual)")
    println("constrained_fallbacks_required=" *
            "$(hierarchy.audit.constrained_fallback_count)")
    println("actual_edge_length_guard_count=" *
        "$(sum(level_actual_length_guard_counts))")
    println("level_edge_counts=$(join(level_edge_counts, ','))")
    println("level_fallback_counts=$(join(level_fallback_counts, ','))")
    println("level_actual_length_guard_counts=" *
        "$(join(level_actual_length_guard_counts, ','))")
    println("level_endpoint_minimizers=" *
        "$(join(level_endpoint_minimizers, ','))")
    println("level_clearance_enabled=$(clearance_enabled)")
    println("global_proposal_ordered_clearance=$(global_clearance)")
    println("global_level_commit_equivalence=" *
        "$(global_clearance ? hierarchy.audit.global_proposal_order_equivalent : false)")
    println("level_clearance_cell_size_cm=$(clearance_cell_size_cm)")
    println("level_clearance_seconds=$(clearance_seconds[])")
    println("level_clearance_segments=$(clearance_segments[])")
    println("level_clearance_grid_entries=$(clearance_grid_entries[])")
    println("level_clearance_device_positive_pairs=" *
        "$(clearance_device_positive_pairs[])")
    println("level_clearance_exact_conflicts=" *
        "$(clearance_exact_conflicts[])")
    println("level_clearance_invalid_incident_pairs=" *
        "$(clearance_invalid_incident_pairs[])")
    println("committed_level_rejected_segments=" *
        "$(clearance_committed_rejections[])")
    println("committed_level_nonincident_conflict_pairs=" *
        "$(clearance_committed_nonincident_pairs[])")
    println("committed_level_incident_conflict_pairs=" *
        "$(clearance_committed_incident_pairs[])")
    println("committed_level_grid_entries=" *
        "$(clearance_committed_grid_entries[])")
    println("voxel_domain_rejected_segments=" *
        "$(clearance_domain_rejections[])")
    println("prospective_previous_level_clearance_completed=" *
        "$(clearance_enabled)")
    println("prospective_voxel_domain_clearance_completed=" *
        "$(clearance_enabled)")
    println("prospective_fixed_anatomy_clearance_completed=false")
    println("topology_binary=$(hierarchy.audit.topology_binary)")
    println("topology_acyclic_by_monotone_vertex_construction=" *
        "$(hierarchy.audit.topology_acyclic_by_monotone_vertex_construction)")
    println("generalized_murray_load_conserved=" *
        "$(hierarchy.audit.generalized_murray_load_conserved)")
    println("load_conserved=$(hierarchy.audit.load_conserved)")
end

main()
