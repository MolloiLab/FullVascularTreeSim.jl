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
        "voxel-route validation requires exactly one visible GPU")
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

function graph_points_matrix(graph::VTS.DomainGraph)
    points_cm = Matrix{Float64}(undef, length(graph.points), 3)
    for node in eachindex(graph.points)
        point = graph.points[node]
        @inbounds begin
            points_cm[node, 1] = point[1]
            points_cm[node, 2] = point[2]
            points_cm[node, 3] = point[3]
        end
    end
    return points_cm
end

function warm_gpu!()
    active_id_by_linear = Int32.(1:64)
    linear_by_active = copy(active_id_by_linear)
    result = VTS._gpu_voxel_multisource_hop_distances(
        active_id_by_linear, linear_by_active, (4, 4, 4), Int32[1, 64])
    result.discovered == 64 || error(
        "GPU voxel BFS warm-up did not discover its connected cube")
    result.certificate_violations == 0 || error(
        "GPU voxel BFS warm-up failed its global Bellman certificate")
    edge_enabled = ones(UInt8, 6 * 64)
    edge_enabled[2] = UInt8(0)       # active 1, +x
    edge_enabled[6 + 1] = UInt8(0)   # active 2, -x
    masked = VTS._gpu_voxel_multisource_hop_distances(
        active_id_by_linear, linear_by_active, (4, 4, 4), Int32[1];
        edge_enabled=edge_enabled)
    masked.discovered == 64 || error(
        "GPU masked voxel BFS disconnected the synthetic cube")
    masked.distances[2] == Int32(3) || error(
        "GPU masked voxel BFS traversed a forbidden transition")
    masked.certificate_violations == 0 || error(
        "GPU masked voxel BFS failed its global Bellman certificate")
end

function main()
    length(ARGS) in (1, 2) || error(
        "usage: validate_gpu_voxel_route_forest.jl ROUTE_GRAPH_JLS " *
        "[TERMINAL_COUNT]")
    graph_path = abspath(ARGS[1])
    terminal_count = length(ARGS) == 2 ? parse(Int, ARGS[2]) : 0
    terminal_count >= 0 || error("TERMINAL_COUNT must be nonnegative")
    physical_gpu, observed_uuid = checked_gpu!()
    payload = open(deserialize, graph_path)
    graph = payload isa VTS.DomainGraph ? payload :
        get(payload, "graph", nothing)
    graph isa VTS.DomainGraph || error(
        "route graph checkpoint does not contain a DomainGraph")
    domain = domain_from_route_payload(payload)

    compact = nothing
    compact_seconds = @elapsed compact =
        VTS._compact_voxel_routing_domain(domain)
    source_ids = VTS._voxel_active_ids_for_points(
        compact, domain, graph_points_matrix(graph))
    unique_sources = sort!(unique!(source_ids))
    warm_gpu!()

    field = nothing
    gpu_certified_seconds = @elapsed field =
        VTS._certified_voxel_hop_field(
            compact, unique_sources; use_gpu=true,
            gpu_device_count=1)
    field.audit.valid || error(
        "GPU voxel route field failed its CPU certificate")

    cpu_field = nothing
    cpu_reference_seconds = @elapsed cpu_field =
        VTS._certified_voxel_hop_field(
            compact, unique_sources; use_gpu=false)
    field.distances == cpu_field.distances || error(
        "GPU voxel hop distances differ from the CPU BFS reference")
    field.predecessors == cpu_field.predecessors || error(
        "GPU-certified voxel predecessors differ from the CPU reference")
    field.root_source == cpu_field.root_source || error(
        "GPU-certified voxel roots differ from the CPU reference")
    gpu_global_field = nothing
    gpu_global_seconds = @elapsed gpu_global_field =
        VTS._certified_voxel_hop_field(
            compact, unique_sources; use_gpu=true, gpu_device_count=1,
            materialize_root_source=false,
            certificate_scope=:gpu_global_cpu_used_paths)
    gpu_global_field.distances == cpu_field.distances || error(
        "GPU-global Bellman distances differ from the CPU reference")
    gpu_global_field.predecessors == cpu_field.predecessors || error(
        "GPU-global deterministic predecessors differ from the CPU reference")
    gpu_global_field.audit.gpu_global_integer_bellman_certificate || error(
        "GPU-global predecessor certificate was not recorded")

    first_active = 0
    second_active = 0
    for active in eachindex(compact.linear_by_active)
        for direction in 1:6
            neighbor = VTS._voxel_neighbor_active_id(
                compact, active, direction)
            neighbor > active || continue
            first_active = active
            second_active = neighbor
            break
        end
        first_active != 0 && break
    end
    first_active != 0 || error(
        "voxel-route validation domain has no six-face edge")
    forbidden_edges = Set([VTS._route_undirected_edge_key(
        first_active, second_active)])
    edge_enabled = VTS._voxel_route_edge_mask(compact, forbidden_edges)
    masked_gpu = VTS._certified_voxel_hop_field(
        compact, unique_sources; use_gpu=true, gpu_device_count=1,
        edge_enabled=edge_enabled, materialize_root_source=false)
    masked_cpu = VTS._certified_voxel_hop_field(
        compact, unique_sources; use_gpu=false,
        edge_enabled=edge_enabled, materialize_root_source=false)
    masked_gpu.distances == masked_cpu.distances || error(
        "GPU masked voxel distances differ from the CPU reference")
    masked_gpu.predecessors == masked_cpu.predecessors || error(
        "GPU masked voxel predecessors differ from the CPU reference")

    resident_first_seconds = 0.0
    resident_second_seconds = 0.0
    resident_workspace =
        VTS._init_certified_gpu_voxel_route_workspace(compact)
    try
        resident_first = nothing
        resident_first_seconds = @elapsed resident_first =
            VTS._certified_voxel_hop_field(
                compact, unique_sources; use_gpu=true,
                gpu_device_count=1, workspace=resident_workspace)
        resident_second = nothing
        resident_second_seconds = @elapsed resident_second =
            VTS._certified_voxel_hop_field(
                compact, unique_sources; use_gpu=true,
                gpu_device_count=1, workspace=resident_workspace)
        resident_first.distances == field.distances &&
            resident_second.distances == field.distances || error(
            "persistent voxel route workspace changed certified distances")
    finally
        VTS._free_certified_gpu_voxel_route_workspace!(resident_workspace)
    end

    length(unique_sources) >= 2 || error(
        "owned-wave validation requires at least two source voxels")
    owned_source_ids = Int32[first(unique_sources), last(unique_sources)]
    owned_source_points = VTS._voxel_active_points_matrix(
        compact, domain, owned_source_ids)
    owned_goal_points = owned_source_points[[2, 1], :]
    owned_routes = VTS._certified_owned_voxel_routes(
        compact, domain, owned_source_points, owned_goal_points;
        use_gpu=true, gpu_device_count=1,
        maximum_coloring_rounds=4, maximum_fields=8)
    owned_routes.audit.valid && owned_routes.audit.all_pairs_owned || error(
        "GPU owned-wave routing failed prescribed-source ownership")
    owned_routes.audit.coloring_rounds == 2 || error(
        "swapped-source validation did not exercise conflict coloring")

    synthetic_mask = trues(3, 3, 1)
    synthetic_grid = VTS.PointCloudGrid(
        1.0, (0.0, 0.0, 0.0), (1, 1, 1),
        Dict{Int, Vector{Int}}())
    synthetic_domain = VTS.VoxelShellDomain(
        synthetic_mask,
        SVector(0.0, 0.0, 0.0),
        SVector(1.0, 1.0, 1.0),
        SVector(1.5, 1.5, 0.5),
        zeros(0, 3), zeros(0, 3),
        Matrix{Float64}[], Matrix{Float64}[],
        synthetic_grid, VTS.PointCloudGrid[])
    synthetic_screened = (
        starts_cm=[0.5 0.5 0.5],
        stops_cm=[2.5 2.5 0.5],
        start_vertices=Int32[1],
        end_vertices=Int32[2],
        terminal_counts=[1],
        diameters_cm=[0.2],
        terminal_edges=BitVector([true]),
        selected=BitVector([false]),
        requires_constrained_fallback=BitVector([true]),
        hierarchy_audit=(valid=true, terminal_count=1,
            portal_vertex_count=1, topology_binary=true),
        audit=(valid=true,),
    )
    transition_obstacle = VTS._protected_outlet_sphere_shard(
        [1.0 0.5 0.5], [0.34])
    synthetic_compact = VTS._compact_voxel_routing_domain(
        synthetic_domain)
    synthetic_workspace =
        VTS._init_certified_gpu_voxel_route_workspace(synthetic_compact)
    conflict_waves = nothing
    conflict_wave_seconds = 0.0
    try
        conflict_wave_seconds = @elapsed conflict_waves =
            VTS._route_certified_global_fallback_hierarchy(
                synthetic_screened, [1], synthetic_compact,
                synthetic_domain;
                obstacle_shards=(transition_obstacle,),
                grid_cell_size_cm=0.5,
                use_gpu=true,
                gpu_device_count=1,
                maximum_reroute_waves=8,
                workspace=synthetic_workspace)
    finally
        VTS._free_certified_gpu_voxel_route_workspace!(
            synthetic_workspace)
    end
    conflict_waves.audit.valid && conflict_waves.mixed.audit.valid ||
        error("GPU conflict-wave validation did not certify its reroute")
    conflict_waves.audit.reroute_waves >= 1 || error(
        "GPU conflict-wave validation did not exercise rerouting")
    conflict_waves.audit.forbidden_transitions >= 1 || error(
        "GPU conflict-wave validation did not forbid a failed transition")
    conflict_waves.audit.graph_uploaded_once_per_epoch || error(
        "GPU conflict-wave validation did not reuse the resident graph")

    terminal_generation_seconds = 0.0
    forest_seconds = 0.0
    forest = nothing
    if terminal_count > 0
        terminals = nothing
        terminal_generation_seconds = @elapsed terminals =
            VTS.sample_domain_points(
                domain, terminal_count; method=:bcc,
                use_gpu=true, gpu_device_count=1)
        terminal_ids = VTS._voxel_active_ids_for_points(
            compact, domain, terminals)
        forest_seconds = @elapsed forest =
            VTS._voxel_route_forest_loads(field, terminal_ids)
        forest.audit.valid || error(
            "voxel route forest failed load conservation")
    end

    println("[gpu-voxel-route-forest-validation]")
    println("valid=true")
    println("physical_gpu=$(physical_gpu)")
    println("cuda_uuid=$(observed_uuid)")
    println("mask_dims=$(join(compact.dims, ','))")
    println("dense_mask_voxels=$(length(compact.active_id_by_linear))")
    println("foreground_voxels=$(length(compact.linear_by_active))")
    println("graph_source_points=$(length(graph.points))")
    println("unique_source_voxels=$(length(unique_sources))")
    println("compact_map_seconds=$(compact_seconds)")
    println("gpu_plus_cpu_certificate_seconds=$(gpu_certified_seconds)")
    println("gpu_global_used_path_certificate_seconds=$(gpu_global_seconds)")
    println("cpu_reference_seconds=$(cpu_reference_seconds)")
    println("resident_first_seconds=$(resident_first_seconds)")
    println("resident_second_seconds=$(resident_second_seconds)")
    println("owned_wave_fields=$(owned_routes.audit.fields_solved)")
    println("owned_wave_coloring_rounds=" *
        "$(owned_routes.audit.coloring_rounds)")
    println("owned_wave_source_conflicts=" *
        "$(owned_routes.audit.source_conflict_edges)")
    println("owned_wave_total_path_voxels=" *
        "$(owned_routes.audit.total_path_voxels)")
    println("owned_wave_gpu_resident=" *
        "$(owned_routes.audit.graph_resident_on_gpu)")
    println("conflict_wave_seconds=$(conflict_wave_seconds)")
    println("conflict_wave_reroutes=$(conflict_waves.audit.reroute_waves)")
    println("conflict_wave_forbidden_transitions=" *
        "$(conflict_waves.audit.forbidden_transitions)")
    println("conflict_wave_graph_uploaded_once=true")
    println("gpu_cpu_exact_distances=true")
    println("gpu_cpu_exact_predecessors=true")
    println("gpu_global_bellman_cpu_exact_distances=true")
    println("gpu_global_bellman_cpu_exact_predecessors=true")
    println("gpu_cpu_exact_masked_distances=true")
    println("gpu_cpu_exact_masked_predecessors=true")
    println("masked_forbidden_transitions=$(length(forbidden_edges))")
    println("maximum_hops=$(field.audit.maximum_hops)")
    println("device_waves=$(field.audit.device_waves)")
    println("device_maximum_frontier=$(field.audit.device_maximum_frontier)")
    println("directed_bellman_edges=$(field.audit.directed_bellman_edges)")
    println("terminal_count=$(terminal_count)")
    println("terminal_generation_seconds=$(terminal_generation_seconds)")
    println("forest_load_seconds=$(forest_seconds)")
    if forest !== nothing
        println("forest_active_voxels=$(forest.audit.active_voxels)")
        println("forest_edges=$(forest.audit.edges)")
        println("forest_active_sources=$(forest.audit.active_sources)")
        println("forest_maximum_voxel_load=$(forest.audit.maximum_voxel_load)")
        println("forest_total_terminal_load=$(forest.audit.total_terminal_load)")
        println("forest_load_conserved=$(forest.audit.load_conserved)")
    end
end

main()
