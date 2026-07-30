@testset "Backend-specific root certificate authority" begin
    @test VascularTreeSim._planned_root_exit_certificate_mode(
        :serial_speculative) == :local_depth1_preflight
    @test VascularTreeSim._planned_root_exit_certificate_mode(
        :gpu_global_routed) == :complete_global_routed_hierarchy
    @test_throws ErrorException VascularTreeSim._planned_root_exit_certificate_mode(
        :unsupported)
end

@testset "CPU-certified GPU route-field contract" begin
    points = SVector{3, Float64}[
        SVector(0.0, 0.0, 0.0),
        SVector(1.0, 0.0, 0.0),
        SVector(2.0, 0.0, 0.0),
        SVector(2.0, 1.0, 0.0),
        SVector(3.0, 1.0, 0.0),
        SVector(4.0, 1.0, 0.0),
    ]
    neighbors = Vector{Int}[
        [3, 2],
        [4, 1, 3],
        [5, 1, 4, 2],
        [5, 2, 3],
        [6, 3, 4],
        [5],
    ]
    costs = Vector{Float64}[
        [4.0, 1.0],
        [2.0, 1.0, 1.0],
        [3.0, 4.0, 1.0, 1.0],
        [1.0, 2.0, 1.0],
        [1.0, 3.0, 1.0],
        [1.0],
    ]
    graph = VascularTreeSim.DomainGraph(points, neighbors, costs)
    csr = VascularTreeSim._domain_graph_csr(graph)
    @test csr.offsets == Int32[1, 3, 6, 10, 13, 16, 17]
    @test csr.neighbors[1:2] == Int32[2, 3]

    reference = VascularTreeSim._multisource_shortest_paths_cpu(
        csr, [6, 1, 6])
    @test reference.sources == [1, 6]
    @test reference.distances == [0.0, 1.0, 2.0, 2.0, 1.0, 0.0]
    @test reference.predecessors == Int32[0, 1, 2, 5, 6, 0]
    audit = VascularTreeSim._audit_multisource_shortest_path_certificate(
        csr, reference.sources, reference.distances,
        reference.predecessors)
    @test audit.valid
    @test audit.reachable_nodes == 6
    @test audit.unreachable_nodes == 0
    @test audit.bellman_violations == 0

    reconstructed =
        VascularTreeSim._deterministic_shortest_path_predecessors(
            csr, reference.sources, copy(reference.distances))
    @test reconstructed == reference.predecessors

    weighted = VascularTreeSim._multisource_shortest_paths_cpu(
        csr, [1, 6, 1]; source_costs=[5.0, 0.0, 3.0])
    @test weighted.sources == [1, 6]
    @test weighted.source_costs == [3.0, 0.0]
    @test weighted.distances == [3.0, 4.0, 3.0, 2.0, 1.0, 0.0]
    weighted_predecessors =
        VascularTreeSim._deterministic_shortest_path_predecessors(
            csr, weighted.sources, weighted.distances;
            source_costs=weighted.source_costs)
    @test weighted_predecessors == Int32[0, 1, 4, 5, 6, 0]
    @test VascularTreeSim._audit_multisource_shortest_path_certificate(
        csr, weighted.sources, weighted.distances,
        weighted_predecessors;
        source_costs=weighted.source_costs).valid

    improved_source = VascularTreeSim._multisource_shortest_paths_cpu(
        csr, [1, 6]; source_costs=[10.0, 0.0])
    @test improved_source.distances[1] == 5.0
    @test improved_source.predecessors[1] != 0
    @test VascularTreeSim._audit_multisource_shortest_path_certificate(
        csr, improved_source.sources, improved_source.distances,
        improved_source.predecessors;
        source_costs=improved_source.source_costs).valid

    low_corruption = copy(reference.distances)
    low_corruption[3] -= 0.1
    @test !VascularTreeSim._audit_multisource_shortest_path_certificate(
        csr, reference.sources, low_corruption,
        reconstructed).valid
    high_corruption = copy(reference.distances)
    high_corruption[3] += 0.1
    @test !VascularTreeSim._audit_multisource_shortest_path_certificate(
        csr, reference.sources, high_corruption,
        reconstructed).valid
    missing_reachable = copy(reference.distances)
    missing_reachable[3] = Inf
    missing_predecessor = copy(reconstructed)
    missing_predecessor[3] = 0
    missing_audit =
        VascularTreeSim._audit_multisource_shortest_path_certificate(
            csr, reference.sources, missing_reachable,
            missing_predecessor)
    @test !missing_audit.valid
    @test missing_audit.bellman_violations > 0

    edge_enabled = ones(UInt8, length(csr.neighbors))
    for node in 1:length(points)
        for edge in Int(csr.offsets[node]):(Int(csr.offsets[node + 1]) - 1)
            neighbor = Int(csr.neighbors[edge])
            ((node == 4 && neighbor == 5) ||
             (node == 5 && neighbor == 4) ||
             (node == 3 && neighbor == 5) ||
             (node == 5 && neighbor == 3)) &&
                (edge_enabled[edge] = 0)
        end
    end
    masked = VascularTreeSim._multisource_shortest_paths_cpu(
        csr, [1]; edge_enabled=edge_enabled)
    @test masked.distances[1:4] == [0.0, 1.0, 2.0, 3.0]
    @test all(isinf, masked.distances[5:6])
    @test VascularTreeSim._audit_multisource_shortest_path_certificate(
        csr, masked.sources, masked.distances, masked.predecessors;
        edge_enabled=edge_enabled).valid

    forbidden = Set([
        VascularTreeSim._route_undirected_edge_key(4, 5),
        VascularTreeSim._route_undirected_edge_key(3, 5),
    ])
    @test VascularTreeSim._route_field_edge_mask(csr, forbidden) ==
        edge_enabled
    @test VascularTreeSim._route_field_predecessor_path(
        reference.predecessors, 4) == [6, 5, 4]

    directed = VascularTreeSim.DomainGraph(
        points[1:3], Vector{Int}[[2], [3], Int[]],
        Vector{Float64}[[1.0], [1.0], Float64[]])
    directed_csr = VascularTreeSim._domain_graph_csr(directed)
    directed_reference = VascularTreeSim._multisource_shortest_paths_cpu(
        directed_csr, [1])
    directed_predecessors =
        VascularTreeSim._deterministic_shortest_path_predecessors(
            directed_csr, [1], directed_reference.distances)
    @test directed_predecessors == Int32[0, 1, 2]
    @test VascularTreeSim._audit_multisource_shortest_path_certificate(
        directed_csr, [1], directed_reference.distances,
        directed_predecessors).valid

    single_source = VascularTreeSim._multisource_shortest_paths_cpu(
        csr, [1])
    single_source_audit =
        VascularTreeSim._audit_multisource_shortest_path_certificate(
            csr, single_source.sources, single_source.distances,
            single_source.predecessors)
    certified_single_source = merge(
        single_source, (audit=single_source_audit,))
    forest = VascularTreeSim._assemble_certified_route_forest(
        graph, certified_single_source, [5, 6], [1, 1];
        terminal_diameter_cm=0.01)
    @test forest.audit.valid
    @test forest.audit.total_terminal_load == 2
    @test forest.audit.active_nodes == 5
    @test forest.audit.edges == 4
    @test forest.source_loads == Dict(1 => 2)
    @test forest.downstream_load[[1, 2, 4, 5, 6]] == [2, 2, 2, 2, 1]
    @test [edge.terminal_count for edge in forest.edges] == [2, 2, 2, 1]
    @test all(edge -> edge.normalized_work_cm > 0.0, forest.edges)
    @test forest.audit.maximum_graph_child_count == 1
    @test forest.audit.maximum_outlet_degree == 2

    portal_selection =
        VascularTreeSim._select_certified_route_forest_portals(
            certified_single_source,
            Int32[1, 3, 5],
            Int32[3, 4, 5, 6],
            [2.0, 0.0, 0.0, 0.0])
    @test portal_selection.audit.valid
    @test portal_selection.nodes == [4, 5]
    @test portal_selection.candidate_positions == [2, 3]
    @test portal_selection.total_costs_cm == [3.0, 4.0]
    @test portal_selection.audit.total_route_and_connector_cost_cm == 7.0

    seeded_portals = VascularTreeSim._gpu_seeded_route_portal_partition(
        [0.0 0.0 0.0;
         0.2 0.0 0.0;
         2.1 0.0 0.0;
         4.0 1.0 0.0;
         4.0 1.0 0.0], graph)
    @test seeded_portals.audit.valid
    @test seeded_portals.audit.scope ==
        :nearest_portal_seed_not_connector_acceptance
    @test seeded_portals.portal_nodes == [1, 3, 6]
    @test seeded_portals.portal_loads == [2, 1, 2]
    @test seeded_portals.group_offsets == Int32[1, 3, 4, 6]
    @test seeded_portals.terminal_permutation == Int32[1, 2, 3, 4, 5]
    @test seeded_portals.owner_by_terminal == Int32[1, 1, 3, 6, 6]
    @test seeded_portals.audit.maximum_portal_load == 2

    duplicate_portal_forest =
        VascularTreeSim._assemble_certified_route_forest(
            graph, certified_single_source, [5, 5, 6], [2, 3, 1];
            terminal_diameter_cm=0.01)
    @test duplicate_portal_forest.local_load[5] == 5
    @test duplicate_portal_forest.terminal_multiplicity[5] == 2
    @test duplicate_portal_forest.audit.total_terminal_load == 6
    @test duplicate_portal_forest.audit.maximum_outlet_degree == 3
    crossing_graph = VascularTreeSim.DomainGraph(
        SVector{3, Float64}[
            SVector(-1.0, 0.0, 0.0), SVector(1.0, 0.0, 0.0),
            SVector(0.0, -1.0, 0.0), SVector(0.0, 1.0, 0.0)],
        Vector{Int}[[2], Int[], [4], Int[]],
        Vector{Float64}[[2.0], Float64[], [2.0], Float64[]])
    crossing_csr = VascularTreeSim._domain_graph_csr(crossing_graph)
    crossing_reference = VascularTreeSim._multisource_shortest_paths_cpu(
        crossing_csr, [1, 3])
    crossing_field = merge(crossing_reference, (
        audit=VascularTreeSim._audit_multisource_shortest_path_certificate(
            crossing_csr, crossing_reference.sources,
            crossing_reference.distances,
            crossing_reference.predecessors),))
    crossing_forest = VascularTreeSim._assemble_certified_route_forest(
        crossing_graph, crossing_field, [2, 4], [1, 1];
        terminal_diameter_cm=0.2)
    crossing_clearance =
        VascularTreeSim._audit_certified_route_forest_self_clearance(
            crossing_graph, crossing_forest)
    @test !crossing_clearance.audit.valid
    @test crossing_clearance.audit.broad_phase_pairs == 1
    @test crossing_clearance.audit.exact_conflict_pairs == 1
    @test crossing_clearance.conflict_pairs == [(1, 2)]

    # Graph edges discretize one continuous vessel path. Capsule contact over
    # less than one radius sum of tree arclength is the intentional connected
    # lumen neighborhood, matching the committed GrowthTree audit; it is not a
    # collision between independent branches.
    connected_bend_graph = VascularTreeSim.DomainGraph(
        SVector{3, Float64}[
            SVector(0.0, 0.0, 0.0), SVector(1.0, 0.0, 0.0),
            SVector(1.0, 0.1, 0.0), SVector(2.0, 0.1, 0.0)],
        Vector{Int}[[2], [3], [4], Int[]],
        Vector{Float64}[[1.0], [0.1], [1.0], Float64[]])
    connected_bend_csr =
        VascularTreeSim._domain_graph_csr(connected_bend_graph)
    connected_bend_reference =
        VascularTreeSim._multisource_shortest_paths_cpu(
            connected_bend_csr, [1])
    connected_bend_field = merge(connected_bend_reference, (
        audit=VascularTreeSim._audit_multisource_shortest_path_certificate(
            connected_bend_csr, connected_bend_reference.sources,
            connected_bend_reference.distances,
            connected_bend_reference.predecessors),))
    connected_bend_forest =
        VascularTreeSim._assemble_certified_route_forest(
            connected_bend_graph, connected_bend_field, [4], [1];
            terminal_diameter_cm=2.5)
    connected_bend_clearance =
        VascularTreeSim._audit_certified_route_forest_self_clearance(
            connected_bend_graph, connected_bend_forest)
    @test connected_bend_clearance.audit.valid
    @test connected_bend_clearance.audit.exact_contact_pairs == 1
    @test connected_bend_clearance.audit.local_connected_overlap_pairs == 1
    @test connected_bend_clearance.audit.exact_conflict_pairs == 0

    crossing_cover =
        VascularTreeSim._minimum_weight_route_forest_conflict_cover(
            crossing_forest, crossing_clearance.conflict_pairs)
    @test crossing_cover.audit.valid
    @test crossing_cover.audit.exact
    @test crossing_cover.selected_positions == [1]
    @test crossing_cover.audit.search_nodes <= 3
    @test_throws ErrorException begin
        VascularTreeSim._select_certified_route_forest_portals(
            certified_single_source,
            Int32[1, 1, 2], Int32[5], [0.0])
    end
    invalid_route_field = merge(
        certified_single_source,
        (audit=merge(single_source_audit, (valid=false,)),))
    @test_throws ErrorException begin
        VascularTreeSim._assemble_certified_route_forest(
            graph, invalid_route_field, [5], [1];
            terminal_diameter_cm=0.01)
    end

    @test_throws ErrorException VascularTreeSim._multisource_shortest_paths_cpu(
        csr, Int[])
    @test_throws ErrorException VascularTreeSim._multisource_shortest_paths_cpu(
        csr, [1]; edge_enabled=UInt8[1])
    @test_throws ErrorException VascularTreeSim._multisource_shortest_paths_cpu(
        csr, [1, 2]; source_costs=[0.0])
end

@testset "One-shot screened hierarchy materialization" begin
    starts = [
        0.0 0.0 0.0
        1.0 0.0 0.0
        1.0 0.0 0.0
    ]
    stops = [
        1.0  0.0 0.0
        2.0 -1.0 0.0
        2.0  1.0 0.0
    ]
    diameters = [
        murray_diameter_from_terminals(2, 0.01),
        0.01,
        0.01,
    ]
    start_vertices = Int32[1, 2, 2]
    end_vertices = Int32[2, 3, 4]
    screening = VascularTreeSim._prospective_ordered_global_segment_batch(
        starts, stops, 0.5 .* diameters,
        start_vertices, end_vertices, falses(3), Int32[1, 2, 4];
        grid_cell_size_cm=0.1,
        use_gpu=false,
        domain_use_gpu=false)
    @test screening.audit.valid
    @test all(screening.selected)
    screened = (
        starts_cm=starts,
        stops_cm=stops,
        start_vertices=start_vertices,
        end_vertices=end_vertices,
        terminal_counts=[2, 1, 1],
        diameters_cm=diameters,
        terminal_edges=BitVector([false, true, true]),
        requires_constrained_fallback=falses(3),
        selected=screening.selected,
        hierarchy_audit=(valid=true, topology_binary=true,
            portal_vertex_count=1, terminal_count=2),
        audit=(valid=true,),
    )
    tree = growth_tree_from_seed(
        "bulk", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.01)
    materialized =
        VascularTreeSim._bulk_append_screened_murray_hierarchy!(
            tree, screened, [tree.root_vertex];
            max_segment_length_cm=0.4,
            require_obstacle_shard=false)
    @test materialized.audit.valid
    @test materialized.audit.route_searches == 0
    @test materialized.audit.incremental_collision_rebuilds == 0
    @test materialized.audit.appended_segments == 11
    @test length(materialized.terminal_tree_vertices) == 2
    @test count(isempty, tree.children) == 2
    @test tree.subtree_terminal_count[tree.root_vertex] == 2
    @test length(tree.children[tree.root_vertex]) == 1
    @test all(length(children) <= 2 for children in tree.children)
    @test all(tree.segment_diameter_cm[segment] ≈
        murray_diameter_from_terminals(
            tree.subtree_terminal_count[tree.segment_end[segment]], 0.01)
        for segment in eachindex(tree.segment_start))

    pending_points = [
        1.0 -1.0 0.0
        2.0 -1.0 0.0
        1.0  1.0 0.0
        2.0  1.0 0.0
    ]
    first_cluster = VascularTreeSim._planned_cluster(
        pending_points, [1, 2]; partition_method=:balanced_morton)
    second_cluster = VascularTreeSim._planned_cluster(
        pending_points, [3, 4]; partition_method=:balanced_morton)
    shared_anchor = VascularTreeSim.GrowthAnchor(
        tree.root_vertex, 0, tree.vertices[tree.root_vertex])
    pending = VascularTreeSim._PlannedPerfusionTask[
        VascularTreeSim._PlannedPerfusionTask(
            shared_anchor, second_cluster, "root", 1, 2),
        VascularTreeSim._PlannedPerfusionTask(
            shared_anchor, first_cluster, "root", 1, 1),
    ]
    packed = VascularTreeSim._planned_pending_global_hierarchy_inputs(
        pending, pending_points)
    @test packed.audit.valid
    @test packed.audit.group_count == 2
    @test packed.audit.portal_vertex_count == 1
    @test packed.audit.shared_portal_group_count == 1
    @test packed.portal_vertex_ids == Int32[1, 1]
    @test packed.portal_tree_vertices == [tree.root_vertex]
    @test packed.group_offsets == Int32[1, 3, 5]
    @test packed.local_to_original_site == [1, 2, 3, 4]

    whole_cluster = VascularTreeSim._planned_cluster(
        pending_points, [1, 2, 3, 4];
        partition_method=:balanced_morton)
    whole_pending = VascularTreeSim._PlannedPerfusionTask[
        VascularTreeSim._PlannedPerfusionTask(
            shared_anchor, whole_cluster, "root", 1, 1),
    ]
    whole_packed = VascularTreeSim._planned_pending_global_hierarchy_inputs(
        whole_pending, pending_points)
    @test whole_packed.audit.valid
    @test whole_packed.audit.group_count == 1
    @test whole_packed.audit.terminal_count == 4
    @test whole_packed.audit.portal_vertex_count == 1
    @test whole_packed.audit.shared_portal_group_count == 0
    @test whole_packed.group_offsets == Int32[1, 5]
    @test sort(whole_packed.local_to_original_site) == [1, 2, 3, 4]

    obstacle =
        VascularTreeSim._planned_global_hierarchy_tree_obstacle_shard(
            tree, packed.portal_tree_vertices)
    @test length(obstacle.radii_cm) == length(tree.segment_start)
    @test all(obstacle.start_vertices .<= 1)
    @test all(obstacle.end_vertices .<= 1)

    owned_outlet = VascularTreeSim._protected_outlet_sphere_shard(
        [2.0 0.0 0.0], [0.1];
        exempt_candidate_vertices=Int32[2])
    owned_screen = VascularTreeSim._prospective_level_segment_batch(
        reshape([0.0, 0.0, 0.0], 1, 3),
        reshape([2.0, 0.0, 0.0], 1, 3),
        [0.1], Int32[1], Int32[2], falses(1);
        obstacle_shards=(owned_outlet,),
        grid_cell_size_cm=0.25, use_gpu=false)
    @test owned_screen.audit.valid
    @test owned_screen.selected == BitVector([true])
    @test owned_screen.audit.committed_incident_conflict_pairs == 0

    protected_outlet = VascularTreeSim._protected_outlet_sphere_shard(
        [1.0 0.0 0.0], [0.1])
    protected_screen = VascularTreeSim._prospective_level_segment_batch(
        reshape([0.0, 0.0, 0.0], 1, 3),
        reshape([2.0, 0.0, 0.0], 1, 3),
        [0.1], Int32[1], Int32[2], falses(1);
        obstacle_shards=(protected_outlet,),
        grid_cell_size_cm=0.25, use_gpu=false)
    @test protected_screen.audit.valid
    @test protected_screen.rejected == BitVector([true])
    @test protected_screen.audit.committed_nonincident_conflict_pairs == 1

    external_shards =
        VascularTreeSim._planned_global_hierarchy_external_obstacle_shards((
            (name="other", tree=tree,
             radii_cm=0.5 .* tree.segment_diameter_cm),))
    @test length(external_shards) == 1
    @test all(<(Int32(0)), external_shards[1].start_vertices)
    @test all(<(Int32(0)), external_shards[1].end_vertices)
    @test_throws ErrorException begin
        rejected = merge(screened, (selected=BitVector([true, false, true]),))
        VascularTreeSim._bulk_append_screened_murray_hierarchy!(
            growth_tree_from_seed(
                "rejected", SVector(0.0, 0.0, 0.0);
                terminal_diameter_cm=0.01),
            rejected, [1]; require_obstacle_shard=false)
    end
end

@testset "compact voxel route field and load forest" begin
    mask = trues(3, 3, 1)
    dummy_grid = PointCloudGrid(
        1.0, (0.0, 0.0, 0.0), (1, 1, 1),
        Dict{Int, Vector{Int}}())
    domain = VoxelShellDomain(
        mask,
        SVector(0.0, 0.0, 0.0),
        SVector(1.0, 1.0, 1.0),
        SVector(1.5, 1.5, 0.5),
        zeros(0, 3), zeros(0, 3),
        Matrix{Float64}[], Matrix{Float64}[],
        dummy_grid, PointCloudGrid[])
    compact = VascularTreeSim._compact_voxel_routing_domain(domain)
    @test compact.dims == (3, 3, 1)
    @test compact.linear_by_active == Int32.(1:9)
    @test compact.active_id_by_linear == Int32.(1:9)

    # Sources at linear voxels 4 and 6 are equidistant from voxel 5. The
    # certified deterministic predecessor must choose the lower active id.
    field = VascularTreeSim._certified_voxel_hop_field(
        compact, Int32[6, 4, 6]; use_gpu=false)
    @test field.audit.valid
    @test field.audit.backend == :cpu_compact_six_face_bfs
    @test field.audit.active_voxels == 9
    @test field.audit.sources == 2
    @test field.audit.maximum_hops == 2
    @test field.sources == Int32[4, 6]
    @test field.distances[5] == 1
    @test field.predecessors[5] == 4
    @test field.root_source[5] == 4
    @test all(root -> root in field.sources, field.root_source)

    isolated_center_edges = Set{UInt64}(
        VascularTreeSim._route_undirected_edge_key(first, 5)
        for first in (2, 4, 6, 8))
    isolated_center_mask = VascularTreeSim._voxel_route_edge_mask(
        compact, isolated_center_edges)
    @test isolated_center_mask !== nothing
    @test count(iszero, isolated_center_mask) == 8
    for neighbor in (2, 4, 6, 8)
        center_direction = only(direction for direction in 1:6
            if VascularTreeSim._voxel_neighbor_active_id(
                compact, 5, direction) == neighbor)
        neighbor_direction = only(direction for direction in 1:6
            if VascularTreeSim._voxel_neighbor_active_id(
                compact, neighbor, direction) == 5)
        @test isolated_center_mask[6(5 - 1) + center_direction] == 0
        @test isolated_center_mask[6(neighbor - 1) + neighbor_direction] == 0
    end
    masked_field = VascularTreeSim._certified_voxel_hop_field(
        compact, Int32[1]; use_gpu=false,
        edge_enabled=isolated_center_mask,
        materialize_root_source=false)
    @test masked_field.audit.valid
    @test masked_field.audit.edge_mask_enabled
    @test masked_field.audit.reachable_voxels == 8
    @test masked_field.audit.unreachable_voxels == 1
    @test masked_field.distances[5] == typemax(Int32)
    @test masked_field.predecessors[5] == 0

    terminal_points = [
        0.5 0.5 0.5
        2.5 2.5 0.5
        1.5 1.5 0.5
    ]
    terminal_ids = VascularTreeSim._voxel_active_ids_for_points(
        compact, domain, terminal_points)
    @test terminal_ids == Int32[1, 9, 5]
    forest = VascularTreeSim._voxel_route_forest_loads(
        field, terminal_ids, [2, 3, 5])
    @test forest.audit.valid
    @test forest.audit.total_terminal_load == 10
    @test forest.audit.total_source_load == 10
    @test forest.audit.load_conserved
    @test forest.audit.topology_acyclic_by_strict_hop_descent
    @test sum(values(forest.source_loads)) == 10
    @test forest.local_load[1] == 2
    @test forest.local_load[9] == 3
    @test forest.local_load[5] == 5

    partition = VascularTreeSim._voxel_route_portal_partition(
        field, terminal_ids; use_gpu=false, voxel_spacing_cm=1.0)
    @test partition.audit.valid
    @test partition.audit.ownership_route_certified
    @test partition.portal_active_ids == Int32[4, 6]
    @test partition.portal_loads == [2, 1]
    @test partition.group_offsets == Int32[1, 3, 4]
    @test partition.terminal_permutation == Int32[1, 3, 2]
    @test partition.owner_source_by_terminal == Int32[4, 6, 4]
    @test partition.connector_hops == Int32[1, 1, 1]

    owned_routes = VascularTreeSim._certified_owned_voxel_routes(
        compact, domain,
        [0.5 0.5 0.5; 2.5 2.5 0.5],
        [1.5 2.5 0.5; 1.5 0.5 0.5];
        use_gpu=false)
    @test owned_routes.audit.valid
    @test owned_routes.audit.all_pairs_owned
    @test owned_routes.audit.fields_solved == 3
    @test owned_routes.audit.coloring_rounds == 2
    @test owned_routes.audit.color_history == [1, 2]
    @test owned_routes.audit.unresolved_history == [2, 2, 0]
    @test owned_routes.audit.source_conflict_edges == 1
    @test owned_routes.audit.total_path_voxels == 8
    @test owned_routes.path_offsets == Int64[1, 5, 9]
    @test owned_routes.path_active_ids[1] == Int32(1)
    @test owned_routes.path_active_ids[4] == Int32(8)
    @test owned_routes.path_active_ids[5] == Int32(9)
    @test owned_routes.path_active_ids[8] == Int32(2)

    forbidden_transition = Set([
        VascularTreeSim._route_undirected_edge_key(2, 3)])
    alternate_owned = VascularTreeSim._certified_owned_voxel_routes(
        compact, domain,
        [0.5 0.5 0.5],
        [2.5 2.5 0.5];
        use_gpu=false,
        forbidden_edges=forbidden_transition)
    alternate_range = alternate_owned.path_offsets[1]:(
        alternate_owned.path_offsets[2] - 1)
    alternate_path = alternate_owned.path_active_ids[alternate_range]
    @test alternate_owned.audit.valid
    @test alternate_owned.audit.forbidden_route_edges == 1
    @test first(alternate_path) == 1
    @test last(alternate_path) == 9
    @test all(VascularTreeSim._route_undirected_edge_key(
        Int(alternate_path[index]), Int(alternate_path[index + 1])) ∉
        forbidden_transition for index in 1:(length(alternate_path) - 1))

    routed_screened = (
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
    direct_owned = VascularTreeSim._certified_owned_voxel_routes(
        compact, domain,
        routed_screened.starts_cm, routed_screened.stops_cm;
        use_gpu=false)
    packed_route = VascularTreeSim._pack_owned_hierarchy_voxel_routes(
        routed_screened, [1], direct_owned, compact, domain)
    @test packed_route.audit.valid
    @test packed_route.audit.route_count == 1
    endpoint_outlet = VascularTreeSim._protected_outlet_sphere_shard(
        routed_screened.stops_cm, [0.1];
        exempt_candidate_vertices=Int32[2])
    compressed_route = VascularTreeSim._compress_hierarchy_routes_batched(
        packed_route, routed_screened, domain;
        obstacle_shards=(endpoint_outlet,),
        grid_cell_size_cm=0.5,
        use_gpu=false)
    @test compressed_route.audit.valid
    @test compressed_route.audit.compressed_path_points == 2
    @test compressed_route.audit.compressed_total_length_cm <=
        compressed_route.audit.initial_total_length_cm
    mixed_route = VascularTreeSim._certify_mixed_hierarchy_geometry(
        routed_screened, compressed_route, domain;
        obstacle_shards=(endpoint_outlet,),
        grid_cell_size_cm=0.5,
        use_gpu=false)
    @test mixed_route.audit.valid
    @test mixed_route.audit.routed_edges == 1
    @test mixed_route.audit.path_primitives == 1
    routed_tree = growth_tree_from_seed(
        "routed", SVector(0.5, 0.5, 0.5);
        terminal_diameter_cm=0.2)
    routed_materialization =
        VascularTreeSim._bulk_append_certified_mixed_hierarchy!(
            routed_tree, routed_screened, compressed_route, mixed_route,
            [routed_tree.root_vertex]; max_segment_length_cm=0.75)
    @test routed_materialization.audit.valid
    @test routed_materialization.audit.routed_edges == 1
    @test routed_materialization.audit.per_edge_astar_searches == 0
    @test routed_materialization.audit.incremental_collision_rebuilds == 0
    @test length(routed_materialization.terminal_tree_vertices) == 1
    @test all(label == "gpu_global_murray_hierarchy_routed"
        for label in routed_tree.segment_label)
    @test routed_tree.vertices[
        only(routed_materialization.terminal_tree_vertices)] ≈
        SVector(2.5, 2.5, 0.5)
    blocked_midpoint = VascularTreeSim._protected_outlet_sphere_shard(
        [1.5 1.5 0.5], [0.2])
    blocked_route = VascularTreeSim._certify_mixed_hierarchy_geometry(
        routed_screened, compressed_route, domain;
        obstacle_shards=(blocked_midpoint,),
        grid_cell_size_cm=0.5,
        use_gpu=false)
    @test !blocked_route.audit.valid
    @test blocked_route.conflicting_hierarchy_edges == [1]
    blocked_plan = VascularTreeSim._mixed_conflict_reroute_plan(
        routed_screened, blocked_route)
    @test blocked_plan.audit.valid
    @test blocked_plan.hierarchy_edges == [1]
    @test length(blocked_plan.witnesses[1]) == 1

    transition_obstacle = VascularTreeSim._protected_outlet_sphere_shard(
        [1.0 0.5 0.5], [0.34])
    conflict_waves =
        VascularTreeSim._route_certified_global_fallback_hierarchy(
            routed_screened, [1], compact, domain;
            obstacle_shards=(transition_obstacle,),
            grid_cell_size_cm=0.5,
            use_gpu=false,
            maximum_reroute_waves=8)
    @test conflict_waves.audit.valid
    @test conflict_waves.audit.status == :certified
    @test conflict_waves.audit.reroute_waves >= 1
    @test conflict_waves.audit.forbidden_transitions >= 1
    @test conflict_waves.audit.finite_state_progress
    @test conflict_waves.mixed.audit.valid
    @test conflict_waves.routed.audit.valid
    @test conflict_waves.routed.owned_route_audit.reroute_batches >= 1

    # The direct centerline lies in legal voxels but its 0.51 cm lumen reaches
    # the illegal voxel immediately below it. The radius-conditioned router
    # must remove those transitions during construction and use the wider
    # upper corridor; a centerline-only graph would accept the direct row.
    lumen_mask = trues(7, 7, 1)
    lumen_mask[4, 3, 1] = false
    lumen_domain = VoxelShellDomain(
        lumen_mask,
        SVector(0.0, 0.0, 0.0),
        SVector(1.0, 1.0, 2.0),
        SVector(3.5, 3.5, 1.0),
        zeros(0, 3), zeros(0, 3),
        Matrix{Float64}[], Matrix{Float64}[],
        dummy_grid, PointCloudGrid[])
    lumen_compact =
        VascularTreeSim._compact_voxel_routing_domain(lumen_domain)
    lumen_screened = merge(routed_screened, (
        starts_cm=[1.5 3.5 1.0],
        stops_cm=[5.5 3.5 1.0],
        diameters_cm=[1.02],
    ))
    radius_routed =
        VascularTreeSim._route_certified_global_fallback_hierarchy(
            lumen_screened, [1], lumen_compact, lumen_domain;
            grid_cell_size_cm=1.1,
            use_gpu=false,
            maximum_reroute_waves=8)
    @test radius_routed.audit.valid
    @test radius_routed.audit.positive_radius_voxel_routes_certified
    @test radius_routed.audit.radius_domain_reroute_waves >= 1
    @test radius_routed.audit.radius_conditioned_forbidden_transitions >= 1
    @test first(radius_routed.audit.radius_domain_invalid_history) > 0
    @test last(radius_routed.audit.radius_domain_invalid_history) == 0
    @test radius_routed.mixed.audit.valid
    @test radius_routed.mixed.audit.domain_and_immutable_obstacles.
        domain_rejected_count == 0
end

@testset "CPU-certified batched Murray junctions" begin
    anchors = [
        0.0 0.0 0.0
        0.0 0.0 0.0
        1.0 1.0 0.0
    ]
    first_centroids = [
        1.0 1.0 0.0
        1.0 0.0 0.0
        2.0 1.5 0.2
    ]
    second_centroids = [
        1.0 -1.0 0.0
        2.0 0.0 0.0
        1.2 2.0 -0.1
    ]
    first_counts = [4, 1, 7]
    second_counts = [4, 1, 3]
    result = VascularTreeSim._batched_murray_bifurcation_points(
        anchors, first_centroids, second_centroids,
        first_counts, second_counts, 0.01)
    @test result.audit.valid
    @test result.audit.backend == :cpu_authoritative
    @test result.audit.junction_count == 3
    @test result.audit.cpu_recomputations == 0
    @test result.audit.maximum_normalized_kkt_residual <= 1.0e-10
    for index in 1:3
        positions = ntuple(position -> SVector{3, Float64}(
            (anchors, first_centroids, second_centroids)[position][index, :]), 3)
        weights = VascularTreeSim._murray_junction_weights(
            first_counts[index], second_counts[index], 0.01)
        scalar = VascularTreeSim._weighted_geometric_median3(
            positions, weights)
        certificate =
            VascularTreeSim._weighted_geometric_median3_certificate(
                scalar, positions, weights)
        @test certificate.valid
        if norm(scalar - positions[1]) >=
                VascularTreeSim.DEGENERATE_SEGMENT_LENGTH_CM
            @test result.points_cm[index, :] ≈ scalar atol=1.0e-12
        else
            constrained = SVector{3, Float64}(
                @view result.points_cm[index, :])
            constrained_certificate = VascularTreeSim.
                _minimum_parent_sphere_junction_certificate(
                    constrained, positions, weights,
                    VascularTreeSim.DEGENERATE_SEGMENT_LENGTH_CM)
            @test constrained_certificate.valid
            constrained_length = norm(constrained - positions[1])
            @test constrained_length >=
                VascularTreeSim.DEGENERATE_SEGMENT_LENGTH_CM
            @test constrained_length -
                VascularTreeSim.DEGENERATE_SEGMENT_LENGTH_CM <=
                    4096eps(Float64)
        end
    end
    @test result.points_cm[2, :] ≈ [1.0, 0.0, 0.0]

    symmetric = VascularTreeSim._batched_murray_bifurcation_points(
        zeros(1, 3), [-1.0 0.0 0.0], [1.0 0.0 0.0],
        [8], [8], 0.01;
        minimum_incident_length_cm=0.2)
    symmetric_swapped =
        VascularTreeSim._batched_murray_bifurcation_points(
            zeros(1, 3), [1.0 0.0 0.0], [-1.0 0.0 0.0],
            [8], [8], 0.01;
            minimum_incident_length_cm=0.2)
    @test symmetric.audit.canonical_boundary_equal_work_ties == 1
    @test symmetric_swapped.audit.canonical_boundary_equal_work_ties == 1
    @test symmetric.points_cm ≈ symmetric_swapped.points_cm atol=1.0e-14
    @test symmetric.points_cm[1, 1] < 0.0
    @test norm(symmetric.points_cm[1, :]) >= 0.2

    offset_symmetric =
        VascularTreeSim._batched_murray_bifurcation_points(
            [0.0 0.1 0.0], [-1.0 0.0 0.0], [1.0 0.0 0.0],
            [8], [8], 0.01;
            minimum_incident_length_cm=0.2)
    offset_symmetric_swapped =
        VascularTreeSim._batched_murray_bifurcation_points(
            [0.0 0.1 0.0], [1.0 0.0 0.0], [-1.0 0.0 0.0],
            [8], [8], 0.01;
            minimum_incident_length_cm=0.2)
    @test offset_symmetric.audit.canonical_boundary_equal_work_ties == 1
    @test offset_symmetric.points_cm ≈
        offset_symmetric_swapped.points_cm atol=1.0e-14
    @test offset_symmetric.points_cm[1, 1] ≈
        -sqrt(0.2^2 - 0.1^2) atol=1.0e-12
    @test offset_symmetric.points_cm[1, 2] ≈ 0.0 atol=1.0e-12

    empty_result = VascularTreeSim._batched_murray_bifurcation_points(
        zeros(0, 3), zeros(0, 3), zeros(0, 3), Int[], Int[], 0.01)
    @test empty_result.audit.valid
    @test empty_result.audit.junction_count == 0
    @test_throws ErrorException begin
        VascularTreeSim._batched_murray_bifurcation_points(
            anchors, first_centroids, second_centroids,
            [4, 0, 7], second_counts, 0.01)
    end
end

@testset "Streamed level-synchronous Murray hierarchy" begin
    terminal_points = [
        0.0 -0.2 0.0
        0.2  0.0 0.1
        0.4  0.2 0.0
        10.0 -0.2 0.0
        10.2  0.0 -0.1
        10.4  0.2 0.0
    ]
    initial_permutation = Int32[3, 1, 2, 6, 4, 5]
    offsets = Int32[1, 4, 7]
    ordered = VascularTreeSim._grouped_local_morton_order(
        terminal_points, offsets, initial_permutation)
    @test ordered.audit.valid
    @test ordered.audit.membership_conserved
    @test ordered.audit.group_count == 2
    @test sort(Int.(ordered.terminal_permutation[1:3])) == [1, 2, 3]
    @test sort(Int.(ordered.terminal_permutation[4:6])) == [4, 5, 6]

    sink_levels = Ref(0)
    hierarchy = VascularTreeSim._stream_level_synchronous_murray_hierarchy(
        terminal_points, [-0.5 0.0 0.0; 9.5 0.0 0.0],
        offsets, ordered.terminal_permutation, 0.01;
        materialize=true,
        level_sink=_ -> (sink_levels[] += 1))
    @test hierarchy.audit.valid
    @test hierarchy.audit.scope ==
        :unconstrained_geometry_requires_prospective_clearance
    @test hierarchy.audit.terminal_count == 6
    @test hierarchy.audit.portal_group_count == 2
    @test hierarchy.audit.internal_vertex_count == 4
    @test hierarchy.audit.edge_count == 10
    @test hierarchy.audit.level_count == 3
    @test hierarchy.audit.topology_binary
    @test hierarchy.audit.load_conserved
    @test hierarchy.audit.maximum_normalized_kkt_residual <= 1.0e-10
    @test sink_levels[] == hierarchy.audit.level_count
    @test sum(length(level.terminal_counts) for level in hierarchy.levels) == 10
    @test sum(count(level.terminal_edges) for level in hierarchy.levels) == 6
    @test hierarchy.levels[1].terminal_counts == [3, 3]
    @test all(level -> all(index ->
            level.diameters_cm[index] ≈
                murray_diameter_from_terminals(
                    level.terminal_counts[index], 0.01),
            eachindex(level.terminal_counts)), hierarchy.levels)

    start_vertices = reduce(vcat,
        [level.start_vertices for level in hierarchy.levels])
    end_vertices = reduce(vcat,
        [level.end_vertices for level in hierarchy.levels])
    @test sort(end_vertices[end_vertices .> 6]) == Int32.(7:12)
    for vertex in 3:6
        @test count(==(vertex), start_vertices) == 2
        @test count(==(vertex), end_vertices) == 1
    end
    @test_throws ErrorException begin
        VascularTreeSim._stream_level_synchronous_murray_hierarchy(
            terminal_points, [-0.5 0.0 0.0; 9.5 0.0 0.0],
            offsets, Int32[1, 1, 3, 4, 5, 6], 0.01)
    end

    finite_lumen = VascularTreeSim._stream_level_synchronous_murray_hierarchy(
        [-0.2 0.0 0.0; 0.0 -0.2 0.0; 0.0 0.2 0.0; 0.2 0.0 0.0],
        [0.0 0.0 0.0], Int32[1, 5], Int32[1, 2, 3, 4], 0.01;
        minimum_branch_length_to_diameter_ratio=0.5,
        contract_unresolved_junctions=false,
        materialize=true)
    @test finite_lumen.audit.valid
    @test finite_lumen.audit.contracted_internal_edge_count == 0
    @test finite_lumen.audit.finite_parent_sphere_junctions >= 1
    @test finite_lumen.audit.topology_binary
    @test finite_lumen.audit.topology_acyclic_by_monotone_vertex_construction
    @test finite_lumen.audit.generalized_murray_load_conserved
    @test finite_lumen.audit.constrained_fallback_count == 0
    @test finite_lumen.audit.edge_count ==
        finite_lumen.audit.terminal_count +
        finite_lumen.audit.internal_vertex_count
    @test all(level -> all(level.start_vertices .!= level.end_vertices),
        finite_lumen.levels)
    @test all(level -> all(index ->
            norm(SVector{3, Float64}(@view(level.stops_cm[index, :])) -
                 SVector{3, Float64}(@view(level.starts_cm[index, :]))) >=
                0.5 * level.diameters_cm[index] * (1.0 - 1.0e-9),
            eachindex(level.diameters_cm)), finite_lumen.levels)

    shared_portal =
        VascularTreeSim._stream_level_synchronous_murray_hierarchy(
            terminal_points, [-0.5 0.0 0.0; -0.5 0.0 0.0],
            offsets, ordered.terminal_permutation, 0.01;
            portal_vertex_ids=Int32[1, 1],
            materialize=true)
    @test shared_portal.audit.valid
    @test shared_portal.audit.portal_group_count == 2
    @test shared_portal.audit.portal_vertex_count == 1
    @test shared_portal.audit.shared_portal_group_count == 1
    @test shared_portal.audit.maximum_portal_outdegree == 2
    @test shared_portal.audit.topology_binary
    @test count(==(Int32(1)), reduce(vcat,
        [level.start_vertices for level in shared_portal.levels])) == 2
    @test_throws ErrorException begin
        VascularTreeSim._stream_level_synchronous_murray_hierarchy(
            terminal_points, repeat([-0.5 0.0 0.0], 3, 1),
            Int32[1, 3, 5, 7], Int32[1, 2, 3, 4, 5, 6], 0.01;
            portal_vertex_ids=Int32[1, 1, 1])
    end

    screened_finite_lumen =
        VascularTreeSim._stream_level_synchronous_murray_hierarchy(
            [-0.2 0.0 0.0; 0.0 -0.2 0.0;
             0.0 0.2 0.0; 0.2 0.0 0.0],
            [0.0 0.0 0.0], Int32[1, 5], Int32[1, 2, 3, 4], 0.01;
            minimum_branch_length_to_diameter_ratio=0.5,
            contract_unresolved_junctions=false,
            prospective_level_clearance=true,
            prospective_clearance_grid_cell_size_cm=0.1,
            materialize=true)
    @test screened_finite_lumen.audit.valid
    @test screened_finite_lumen.audit.topology_binary
    @test screened_finite_lumen.audit.prospective_same_level_clearance_enabled
    @test screened_finite_lumen.audit.prospective_committed_level_shards >= 1
    @test screened_finite_lumen.audit.prospective_clearance_seconds >= 0.0
    @test all(level ->
        level.audit.prospective_same_level_audit !== nothing,
        screened_finite_lumen.levels)
end
