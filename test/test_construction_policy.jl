@testset "Construction policy" begin
    config = load_organ_config(joinpath(
        @__DIR__, "..", "configs", "coronary_dev.toml"))
    @test config.construction.objective == :minimum_work
    @test config.construction.anchor_candidate_count == 8
    @test config.construction.optimize_branchpoint
    @test config.construction.gpu_mode == :auto
    @test config.construction.frontier_refinement_rounds == 4
    @test config.construction.minimum_frontier_batch == 2
    @test config.construction.use_astar_routing

    @test VascularTreeSim._validate_construction_policy(
        ConstructionPolicy(anchor_candidate_count=4)) isa ConstructionPolicy
    @test_throws ErrorException VascularTreeSim._validate_construction_policy(
        ConstructionPolicy(anchor_candidate_count=0))
    @test_throws ErrorException VascularTreeSim._validate_construction_policy(
        ConstructionPolicy(comparable_diameter_ratio=0.5))
    @test_throws ErrorException VascularTreeSim._validate_construction_policy(
        ConstructionPolicy(objective=:unphysical))

    terminal_diameter_cm = 0.01
    two_terminal_diameter_cm = murray_diameter_from_terminals(
        2, terminal_diameter_cm; gamma=3.0)
    tree = VascularTreeSim.GrowthTree(
        "ConstructionPolicyUnit",
        SVector{3, Float64}[
            SVector(0.0, 0.0, 0.0),
            SVector(1.0, 0.0, 0.0),
            SVector(2.0, 0.0, 0.0),
            SVector(1.0, 1.0, 0.0),
        ],
        [0, 1, 2, 2],
        [0, 1, 2, 3],
        Vector{Int}[Int[2], Int[3, 4], Int[], Int[]],
        [1, 2, 2],
        [2, 3, 4],
        [0.04, terminal_diameter_cm, terminal_diameter_cm],
        ["xcat", "predicted", "predicted"],
        [true, false, false],
        [2, 2, 1, 1],
        terminal_diameter_cm,
        1,
        0.04)
    @test tree_topology_audit(tree).valid

    fixed_seed_tree = VascularTreeSim.GrowthTree(
        "FixedLeafConstructionUnit",
        SVector{3, Float64}[
            SVector(0.0, 0.0, 0.0),
            SVector(1.0, 0.0, 0.0),
        ],
        [0, 1],
        [0, 1],
        Vector{Int}[Int[2], Int[]],
        [1],
        [2],
        [0.04],
        ["xcat"],
        [true],
        [0, 0],
        terminal_diameter_cm,
        1,
        0.04)
    fixed_leaf_anchor = VascularTreeSim._growth_anchor_from_vertex(
        fixed_seed_tree, 2)
    @test fixed_leaf_anchor.vertex == 2
    @test fixed_leaf_anchor.segment == 0
    @test VascularTreeSim._growth_terminal_count_delta(
        fixed_seed_tree, fixed_leaf_anchor) == 1

    reserved_tree = deepcopy(fixed_seed_tree)
    reserved_index = build_segment_index(
        reserved_tree;
        cell_size=0.1,
        spatial_bounds_cm=(
            lo=SVector(-0.2, -0.2, -0.2),
            hi=SVector(2.0, 0.2, 0.2)))
    reserved_cells = reserved_index.cells
    push!(reserved_tree.vertices, SVector(1.5, 0.0, 0.0))
    push!(reserved_tree.parent_vertex, 2)
    push!(reserved_tree.incoming_segment, 2)
    push!(reserved_tree.children, Int[])
    push!(reserved_tree.subtree_terminal_count, 1)
    push!(reserved_tree.segment_start, 2)
    push!(reserved_tree.segment_end, 3)
    push!(reserved_tree.segment_diameter_cm, terminal_diameter_cm)
    push!(reserved_tree.segment_label, "predicted")
    push!(reserved_tree.is_xcat, false)
    push!(reserved_tree.children[2], 3)
    reserved_index = VascularTreeSim.update_segment_index!(
        reserved_index, reserved_tree, 2)
    @test reserved_index.cells === reserved_cells
    @test length(reserved_index.ax) == 2
    @test_throws ErrorException build_segment_index(
        fixed_seed_tree;
        spatial_bounds_cm=(lo=SVector(1.0, 0.0, 0.0),
                           hi=SVector(0.0, 1.0, 1.0)))

    radius_collision_tree = VascularTreeSim.GrowthTree(
        "CandidateRadiusCollision",
        SVector{3, Float64}[
            SVector(0.0, 0.0, 0.0),
            SVector(0.0, 1.0, 0.0),
            SVector(0.2, 0.0, 0.0),
            SVector(0.2, 1.0, 0.0),
        ],
        [0, 1, 1, 3],
        [0, 1, 2, 3],
        Vector{Int}[Int[2, 3], Int[], Int[4], Int[]],
        [1, 1, 3],
        [2, 3, 4],
        [0.04, 0.04, 0.04],
        fill("fixed", 3),
        trues(3),
        zeros(Int, 4),
        terminal_diameter_cm,
        1,
        0.04)
    radius_anchor = VascularTreeSim.GrowthAnchor(
        2, 0, radius_collision_tree.vertices[2])
    radius_path = SVector{3, Float64}[SVector(0.1, 1.0, 0.0)]
    default_radius_collisions =
        VascularTreeSim._growth_path_compact_collisions(
            radius_collision_tree, radius_anchor, radius_path)
    final_radius_collisions =
        VascularTreeSim._growth_path_compact_collisions(
            radius_collision_tree, radius_anchor, radius_path;
            candidate_radius_cm=0.09)
    @test isempty(default_radius_collisions)
    @test 3 in final_radius_collisions

    predicted_leaf_anchor = VascularTreeSim._growth_anchor_from_vertex(tree, 3)
    @test predicted_leaf_anchor.vertex == 0
    @test predicted_leaf_anchor.segment == 2
    @test VascularTreeSim._growth_terminal_count_delta(
        tree, predicted_leaf_anchor) == 1

    index = build_segment_index(tree; cell_size=0.25)
    target = SVector(1.2, 0.7, 0.0)
    candidates = VascularTreeSim._indexed_nearest_segment_projection_candidates(
        index, target; maximum_candidates=3)
    exhaustive_order = sort(collect(eachindex(tree.segment_start)); by=segment -> (
        VascularTreeSim._distance_point_segment_cm(
            target,
            tree.vertices[tree.segment_start[segment]],
            tree.vertices[tree.segment_end[segment]]),
        segment))
    @test [candidate.segment for candidate in candidates] == exhaustive_order
    bounded_evaluations = Ref(0)
    bounded_candidates =
        VascularTreeSim._indexed_nearest_segment_projection_candidates(
            index, target;
            maximum_candidates=3,
            maximum_accepted_distance_cm=0.25,
            accept_segment=(segment, distance_cm) -> begin
                bounded_evaluations[] += 1
                true
            end)
    @test [candidate.segment for candidate in bounded_candidates] == [3]
    @test bounded_evaluations[] == 1
    @test_throws ErrorException VascularTreeSim._indexed_nearest_segment_projection_candidates(
        index, target;
        maximum_candidates=3,
        maximum_accepted_distance_cm=-0.1)

    policy = ConstructionPolicy(
        anchor_candidate_count=3,
        comparable_diameter_ratio=2.0,
        comparable_length_ratio=4.0)
    @test !VascularTreeSim._segment_is_comparable_construction_scale(
        tree, 1, 0.5, policy)
    @test VascularTreeSim._segment_is_comparable_construction_scale(
        tree, 2, 0.5, policy)
    anchors = VascularTreeSim._construction_anchor_candidates(
        tree, index, target, policy;
        split_range=(0.0, 1.0),
        terminal_bifurcation_split_fraction=0.5,
        maximum_comparable_segment_length_cm=1.0)
    @test !isempty(anchors)
    @test length(anchors) <= policy.anchor_candidate_count
    @test length(unique(anchor.segment for anchor in anchors)) == length(anchors)

    discretized_branch = VascularTreeSim.GrowthTree(
        "DiscretizedBiologicalBranch",
        SVector{3, Float64}[
            SVector(0.00, 0.0, 0.0),
            SVector(0.05, 0.0, 0.0),
            SVector(0.10, 0.0, 0.0),
            SVector(0.15, 0.0, 0.0),
            SVector(0.20, 0.0, 0.0),
        ],
        [0, 1, 2, 3, 4],
        [0, 1, 2, 3, 4],
        Vector{Int}[Int[2], Int[3], Int[4], Int[5], Int[]],
        [1, 2, 3, 4],
        [2, 3, 4, 5],
        fill(terminal_diameter_cm, 4),
        fill("predicted", 4),
        falses(4),
        ones(Int, 5),
        terminal_diameter_cm,
        1,
        terminal_diameter_cm)
    @test tree_topology_audit(discretized_branch).valid
    branch_arc_lengths =
        VascularTreeSim._predicted_branch_arc_lengths_cm(discretized_branch)
    @test branch_arc_lengths ≈ fill(0.20, 4)
    completion_target = SVector(0.20, 0.30, 0.0)
    @test !VascularTreeSim._segment_is_comparable_construction_scale(
        discretized_branch, 4, 0.30, policy)
    @test VascularTreeSim._segment_is_comparable_branch_scale(
        discretized_branch, 4, 0.30, policy, branch_arc_lengths)
    completion_index = build_segment_index(discretized_branch; cell_size=0.05)
    completion_anchors =
        VascularTreeSim._construction_completion_anchor_candidates(
            discretized_branch, completion_index, completion_target, policy,
            branch_arc_lengths;
            split_range=(0.0, 1.0),
            terminal_bifurcation_split_fraction=0.5)
    @test !isempty(completion_anchors)
    @test issorted(
        [candidate.connector_length_cm for candidate in completion_anchors])
    @test all(candidate.branch_arc_length_cm ≈ 0.20
        for candidate in completion_anchors)
    without_distal_segment =
        VascularTreeSim._construction_completion_anchor_candidates(
            discretized_branch, completion_index, completion_target, policy,
            branch_arc_lengths;
            split_range=(0.0, 1.0),
            terminal_bifurcation_split_fraction=0.5,
            excluded_segments=BitSet((4,)))
    @test all(candidate.reference_segment != 4
        for candidate in without_distal_segment)

    anchor = VascularTreeSim.GrowthAnchor(
        0, 2, SVector(1.5, 0.0, 0.0))
    path = SVector{3, Float64}[SVector(1.5, 0.4, 0.0)]
    actual_delta = VascularTreeSim._incremental_vascular_volume_cm3(
        tree, anchor, path;
        gamma=3.0,
        proximal_gamma=3.0,
        transition_diameter_cm=Inf)
    area(diameter_cm) = 0.25 * pi * diameter_cm^2
    expected_delta = area(terminal_diameter_cm) * 0.4 +
        (area(two_terminal_diameter_cm) - area(terminal_diameter_cm)) * 0.5
    @test actual_delta ≈ expected_delta rtol=1.0e-12 atol=1.0e-15

    fixed_anchor = VascularTreeSim.GrowthAnchor(
        0, 1, SVector(0.5, 0.0, 0.0))
    fixed_delta = VascularTreeSim._incremental_vascular_volume_cm3(
        tree, fixed_anchor,
        SVector{3, Float64}[SVector(0.5, 0.4, 0.0)];
        gamma=3.0,
        proximal_gamma=3.0,
        transition_diameter_cm=Inf)
    @test fixed_delta ≈ area(terminal_diameter_cm) * 0.4

    work_density(n, diameter_cm) = n^2 *
        (terminal_diameter_cm / diameter_cm)^4 +
        2.0 * (diameter_cm / terminal_diameter_cm)^2
    @test VascularTreeSim._normalized_minimum_work_density(
        1, terminal_diameter_cm, terminal_diameter_cm) ≈ 3.0
    actual_work = VascularTreeSim._incremental_minimum_work_cm(
        tree, anchor, path;
        gamma=3.0,
        proximal_gamma=3.0,
        transition_diameter_cm=Inf)
    expected_work = 3.0 * 0.4 +
        (work_density(2, two_terminal_diameter_cm) -
         work_density(1, terminal_diameter_cm)) * 0.5 +
        (work_density(3, 0.04) - work_density(2, 0.04))
    @test actual_work ≈ expected_work rtol=1.0e-12 atol=1.0e-14

    fixed_work = VascularTreeSim._incremental_minimum_work_cm(
        tree, fixed_anchor,
        SVector{3, Float64}[SVector(0.5, 0.4, 0.0)];
        gamma=3.0,
        proximal_gamma=3.0,
        transition_diameter_cm=Inf)
    expected_fixed_work = 3.0 * 0.4 +
        (work_density(3, 0.04) - work_density(2, 0.04)) * 0.5
    @test fixed_work ≈ expected_fixed_work rtol=1.0e-12 atol=1.0e-14

    @test VascularTreeSim._construction_objective_delta(
        ConstructionPolicy(objective=:minimum_work), tree, anchor, path;
        gamma=3.0,
        proximal_gamma=3.0,
        transition_diameter_cm=Inf) ≈ actual_work

    refined_anchor = VascularTreeSim._refine_construction_anchor(
        ConstructionPolicy(objective=:minimum_work), tree, anchor, path;
        split_range=(0.0, 1.0),
        gamma=3.0,
        proximal_gamma=3.0,
        transition_diameter_cm=Inf)
    @test refined_anchor.segment == anchor.segment
    @test 1.0 < refined_anchor.point[1] < anchor.point[1]
    refined_work = VascularTreeSim._incremental_minimum_work_cm(
        tree, refined_anchor, path;
        gamma=3.0,
        proximal_gamma=3.0,
        transition_diameter_cm=Inf)
    @test refined_work < actual_work
    @test VascularTreeSim._refine_construction_anchor(
        ConstructionPolicy(
            objective=:minimum_work,
            optimize_branchpoint=false),
        tree, anchor, path;
        split_range=(0.0, 1.0),
        gamma=3.0,
        proximal_gamma=3.0,
        transition_diameter_cm=Inf) == anchor
end

@testset "Prospective hierarchical construction" begin
    spacing = SVector(0.1, 0.1, 0.1)
    origin = SVector(0.0, 0.0, 0.0)
    mask = trues(20, 20, 3)
    dummy_points = reshape([0.0, 0.0, 0.0], 1, 3)
    dummy_normals = reshape([1.0, 0.0, 0.0], 1, 3)
    dummy_grid = VascularTreeSim._build_point_grid(
        dummy_points, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    domain = VoxelShellDomain(
        mask, origin, spacing, SVector(1.0, 1.0, 0.15),
        dummy_points, dummy_normals,
        Matrix{Float64}[], Matrix{Float64}[],
        dummy_grid, VascularTreeSim.PointCloudGrid[])

    terminal_diameter_cm = 0.02
    tree = VascularTreeSim.GrowthTree(
        "HierarchyUnit",
        SVector{3, Float64}[
            SVector(0.15, 0.15, 0.15),
            SVector(0.15, 0.45, 0.15),
        ],
        [0, 1],
        [0, 1],
        Vector{Int}[Int[2], Int[]],
        [1],
        [2],
        [0.20],
        ["supplied_artery"],
        [true],
        [0, 0],
        terminal_diameter_cm,
        1,
        0.20)
    fixed_reference = fixed_segment_geometry_snapshot(tree)
    clearance_input = [
        0.15 0.30 0.15
        1.45 1.65 0.15
    ]
    clearance_sites, clearance_audit =
        constrain_planned_outlets_to_fixed_clearance(
            tree, clearance_input, voxel_mask_points(domain);
            minimum_site_separation_cm=0.1)
    @test clearance_audit.invalid_original_sites == 1
    @test clearance_audit.replaced_sites == 1
    @test clearance_sites[2, :] == clearance_input[2, :]
    @test clearance_sites[1, :] != clearance_input[1, :]
    replacement = SVector(
        clearance_sites[1, 1], clearance_sites[1, 2], clearance_sites[1, 3])
    @test VascularTreeSim._distance_point_segment_cm(
        replacement, tree.vertices[1], tree.vertices[2]) >= 0.11 *
        (1.0 - 1.0e-9)
    @test norm(clearance_sites[1, :] - clearance_sites[2, :]) >= 0.1 *
        (1.0 - 1.0e-9)

    horizontal_anchor = VascularTreeSim.GrowthAnchor(
        1, 0, SVector(0.0, 0.0, 0.0))
    upper_anchor = VascularTreeSim.GrowthAnchor(
        1, 0, SVector(0.0, 1.0, 0.0))
    vertical_anchor = VascularTreeSim.GrowthAnchor(
        2, 0, SVector(0.5, -0.5, 0.0))
    crossing = VascularTreeSim._PlannedRootCandidate(
        1, horizontal_anchor,
        SVector{3, Float64}[SVector(1.0, 0.0, 0.0)], 0.06, 1.0,
        1, Int[])
    clear_alternative = VascularTreeSim._PlannedRootCandidate(
        2, upper_anchor,
        SVector{3, Float64}[SVector(1.0, 1.0, 0.0)], 0.06, 2.0,
        1, Int[])
    vertical = VascularTreeSim._PlannedRootCandidate(
        3, vertical_anchor,
        SVector{3, Float64}[SVector(0.5, 0.5, 0.0)], 0.04, 1.0,
        1, Int[])
    @test VascularTreeSim._planned_root_candidates_overlap(
        crossing, vertical)
    @test !VascularTreeSim._planned_root_candidates_overlap(
        clear_alternative, vertical)
    selected_roots = VascularTreeSim._select_compatible_planned_roots([
        [crossing, clear_alternative], [vertical]])
    @test selected_roots == [clear_alternative, vertical]
    @test_throws ErrorException VascularTreeSim._select_compatible_planned_roots(
        [[crossing], [vertical]])
    shared_capacity_first = VascularTreeSim._PlannedRootCandidate(
        4, upper_anchor,
        SVector{3, Float64}[SVector(1.0, 1.0, 0.0)], 0.04, 1.0,
        2, [1])
    shared_capacity_second = VascularTreeSim._PlannedRootCandidate(
        5, vertical_anchor,
        SVector{3, Float64}[SVector(0.5, 0.5, 0.0)], 0.04, 1.0,
        2, [1])
    @test_throws ErrorException VascularTreeSim._select_compatible_planned_roots(
        [[shared_capacity_first], [shared_capacity_second]];
        fixed_capacity_remaining=[3])

    junction = SVector(0.0, 0.0, 0.0)
    resolved_first = SVector{3, Float64}[
        SVector(1.0, 0.0, 0.0),
        SVector(2.0, 0.0, 0.0),
    ]
    resolved_second = SVector{3, Float64}[
        SVector(0.0, 1.0, 0.0),
        SVector(0.0, 2.0, 0.0),
    ]
    @test VascularTreeSim._planned_connected_paths_have_clearance(
        junction, resolved_first, 0.05, resolved_second, 0.05)
    @test !VascularTreeSim._planned_connected_paths_have_clearance(
        junction, resolved_first, 0.05,
        SVector{3, Float64}[SVector(1.0, 0.0, 0.0)], 0.05)
    recrossing_second = SVector{3, Float64}[
        SVector(0.0, 1.0, 0.0),
        SVector(1.5, 0.0, 0.0),
    ]
    @test !VascularTreeSim._planned_connected_paths_have_clearance(
        junction, resolved_first, 0.05, recrossing_second, 0.05)

    connector_obstacle = VascularTreeSim.GrowthTree(
        "TerminalConnectorObstacle",
        SVector{3, Float64}[
            SVector(0.5, -0.2, 0.0),
            SVector(0.5, 0.2, 0.0),
        ],
        [0, 1],
        [0, 1],
        Vector{Int}[Int[2], Int[]],
        [1], [2], [0.2], ["fixed"], [true],
        [0, 0], 0.04, 1, 0.2)
    connector_index = build_segment_index(
        connector_obstacle;
        cell_size=0.1,
        spatial_bounds_cm=(
            lo=SVector(-0.2, -0.4, -0.2),
            hi=SVector(1.2, 1.2, 0.2)))
    connector_state = VascularTreeSim.GrowthCollisionState(
        connector_obstacle;
        use_gpu=false,
        segment_index=connector_index)
    connector_graph = VascularTreeSim.DomainGraph(
        SVector{3, Float64}[
            SVector(0.0, 0.0, 0.0),
            SVector(1.0, 0.0, 0.0),
            SVector(0.0, 1.0, 0.0),
        ],
        Vector{Int}[Int[2, 3], Int[1], Int[1]],
        Vector{Float64}[Float64[1.0, 1.0], Float64[1.0], Float64[1.0]])
    connector_route_cache = VascularTreeSim.GrowthRoutingCache()
    connector_path =
        VascularTreeSim._planned_shortest_path_multi_goal_compact!(
            VascularTreeSim.RouteWorkspace(3), connector_graph,
            1, [2, 3], [0.0, sqrt(2.0)], SVector(1.0, 0.0, 0.0),
            connector_obstacle, connector_index, connector_state, 0.02;
            routing_cache=connector_route_cache)
    @test connector_path == [1, 3]
    @test VascularTreeSim._planned_shortest_path_multi_goal_compact!(
        VascularTreeSim.RouteWorkspace(3), connector_graph,
        1, [2, 3], [0.0, sqrt(2.0)], SVector(1.0, 0.0, 0.0),
        connector_obstacle, connector_index, connector_state, 0.02;
        routing_cache=connector_route_cache) == [1, 3]
    @test connector_route_cache.successful_route_hits == 1
    blocked_diagnostic = Ref{Any}(nothing)
    blocked_route_cache = VascularTreeSim.GrowthRoutingCache()
    blocked_path =
        VascularTreeSim._planned_shortest_path_multi_goal_compact!(
            VascularTreeSim.RouteWorkspace(3), connector_graph,
            1, [2], [0.0], SVector(1.0, 0.0, 0.0),
            connector_obstacle, connector_index, connector_state, 0.02;
            diagnostic_ref=blocked_diagnostic,
            routing_cache=blocked_route_cache)
    @test isempty(blocked_path)
    @test blocked_diagnostic[].reason == :route_empty
    @test blocked_diagnostic[].goal_count == 1
    @test blocked_diagnostic[].blocked_edge_count == 1
    @test isempty(VascularTreeSim._planned_shortest_path_multi_goal_compact!(
        VascularTreeSim.RouteWorkspace(3), connector_graph,
        1, [2], [0.0], SVector(1.0, 0.0, 0.0),
        connector_obstacle, connector_index, connector_state, 0.02;
        routing_cache=blocked_route_cache))
    @test blocked_route_cache.failed_route_hits == 1

    outlet_points = [
        0.5 0.0 0.0
        0.5 1.0 0.0
    ]
    outlet_grid = VascularTreeSim._planned_outlet_point_grid(outlet_points)
    outlet_completion = falses(2)
    @test !VascularTreeSim._planned_edge_preserves_outlet_access(
        SVector(0.0, 0.0, 0.0), SVector(1.0, 0.0, 0.0),
        0.05, 0.05, outlet_points, outlet_grid, outlet_completion)
    @test VascularTreeSim._planned_edge_preserves_outlet_access(
        SVector(0.0, 0.0, 0.0), SVector(1.0, 0.0, 0.0),
        0.05, 0.05, outlet_points, outlet_grid, outlet_completion;
        exempt_sites=(1,))
    outlet_completion[1] = true
    @test VascularTreeSim._planned_edge_preserves_outlet_access(
        SVector(0.0, 0.0, 0.0), SVector(1.0, 0.0, 0.0),
        0.05, 0.05, outlet_points, outlet_grid, outlet_completion)
    outlet_completion[1] = false
    @test VascularTreeSim._planned_edge_preserves_outlet_access(
        SVector(0.0, 0.2, 0.0), SVector(1.0, 0.2, 0.0),
        0.05, 0.05, outlet_points, outlet_grid, outlet_completion)

    sites_cm = [
        1.45 0.45 0.15
        1.45 0.85 0.15
        1.45 1.25 0.15
        1.45 1.65 0.15
    ]
    compact_root = VascularTreeSim._planned_cluster(
        sites_cm, collect(axes(sites_cm, 1)))
    compact_first, compact_second =
        VascularTreeSim._split_planned_cluster(sites_cm, compact_root)
    @test compact_first.site_order === compact_root.site_order
    @test compact_second.site_order === compact_root.site_order
    @test compact_first.last_position + 1 == compact_second.first_position
    @test length(compact_first.site_indices) +
        length(compact_second.site_indices) == length(compact_root.site_indices)
    schedule_heap = VascularTreeSim._PlannedPerfusionTask[]
    for (site, rank) in zip((1, 2, 3), (3, 1, 2))
        VascularTreeSim._planned_task_heap_push!(
            schedule_heap,
            VascularTreeSim._PlannedPerfusionTask(
                horizontal_anchor,
                VascularTreeSim._planned_cluster(sites_cm, [site]),
                "schedule", 1, rank))
    end
    @test [VascularTreeSim._planned_task_heap_pop!(schedule_heap).schedule_rank
           for _ in 1:3] == [1, 2, 3]
    @test isempty(schedule_heap)
    graph_points_cm = voxel_mask_points(domain)
    initial_tree = deepcopy(tree)

    mktempdir() do directory
        cache_path = joinpath(directory, "route_graph.jls")
        first_graph = VascularTreeSim._load_or_build_planned_graph(
            graph_points_cm, domain;
            graph_neighbors=26,
            route_shell_balance_weight=0.0,
            cache_path=cache_path)
        @test isfile(cache_path)
        cached_graph = VascularTreeSim._load_or_build_planned_graph(
            graph_points_cm, domain;
            graph_neighbors=26,
            route_shell_balance_weight=0.0,
            cache_path=cache_path)
        @test cached_graph.points == first_graph.points
        @test cached_graph.neighbors == first_graph.neighbors
        @test cached_graph.costs == first_graph.costs
    end

    checkpoint_directory = mktempdir()
    _, _, stats = grow_planned_hierarchy!(
        Dict(tree.name => tree), domain;
        coverage_points_cm=copy(sites_cm),
        planned_frontier_points_cm=sites_cm,
        graph_points_cm=graph_points_cm,
        graph_neighbors=26,
        max_segment_length_cm=0.1,
        max_path_nodes=64,
        smooth_passes=0,
        spline_density=1,
        target_p95_distance_cm=1.0e-10,
        max_anchor_gap_cm=Inf,
        max_terminal_snap_cm=0.2,
        use_gpu=false,
        speculative_batch_size=4,
        checkpoint_dir=checkpoint_directory,
        checkpoint_interval_seconds=1.0e-9,
        checkpoint_keep=1)
    @test isfile(joinpath(
        checkpoint_directory, "latest_hierarchy_checkpoint.txt"))
    resumed_tree = deepcopy(initial_tree)
    resumed_trees = Dict(resumed_tree.name => resumed_tree)
    _, _, resumed_stats = grow_planned_hierarchy!(
        resumed_trees, domain;
        coverage_points_cm=copy(sites_cm),
        planned_frontier_points_cm=sites_cm,
        graph_points_cm=graph_points_cm,
        graph_neighbors=26,
        max_segment_length_cm=0.1,
        max_path_nodes=64,
        smooth_passes=0,
        spline_density=1,
        target_p95_distance_cm=1.0e-10,
        max_anchor_gap_cm=Inf,
        max_terminal_snap_cm=0.2,
        use_gpu=false,
        speculative_batch_size=4,
        checkpoint_dir=checkpoint_directory,
        checkpoint_interval_seconds=1.0e-9,
        checkpoint_keep=1)
    resumed_tree = resumed_trees[resumed_tree.name]
    @test resumed_tree.vertices == tree.vertices
    @test resumed_tree.parent_vertex == tree.parent_vertex
    @test resumed_tree.segment_start == tree.segment_start
    @test resumed_tree.segment_end == tree.segment_end
    @test resumed_tree.segment_diameter_cm == tree.segment_diameter_cm
    @test resumed_stats["__global__"].p95 == stats["__global__"].p95
    latest_checkpoint = strip(read(joinpath(
        checkpoint_directory, "latest_hierarchy_checkpoint.txt"), String))
    checkpoint_payload = open(
        VascularTreeSim.deserialize, latest_checkpoint)
    @test checkpoint_payload["schema_version"] == 5
    @test !haskey(checkpoint_payload, "trees")
    @test !haskey(checkpoint_payload, "pending")
    @test isfile(joinpath(
        checkpoint_directory, checkpoint_payload["tree_base_shard"]))
    @test !isempty(checkpoint_payload["tree_shards"])
    @test any(startswith(name, "hierarchy_site_permutation_")
              for name in readdir(checkpoint_directory))

    global_stats = stats["__global__"]
    @test global_stats.added == size(sites_cm, 1)
    @test global_stats.unserved_planned_frontiers == 0
    @test global_stats.predicted_terminal_count == size(sites_cm, 1)
    @test global_stats.coverage_goal_reached
    @test global_stats.speculative_growth_batch_size == 4
    @test global_stats.planned_construction_batches >= 1
    @test global_stats.p95 <= 1.0e-10
    @test tree_topology_audit(tree).valid
    @test fixed_segment_geometry_audit(tree, fixed_reference).valid
    @test fixed_segment_capacity_audit(tree).valid

    predicted_terminals = VascularTreeSim._branch_terminals(tree)
    @test length(predicted_terminals) == size(sites_cm, 1)
    terminal_points = Set(tree.vertices[vertex] for vertex in predicted_terminals)
    @test terminal_points == Set(
        SVector(sites_cm[index, 1], sites_cm[index, 2], sites_cm[index, 3])
        for index in axes(sites_cm, 1))
    for segment in eachindex(tree.segment_start)
        tree.is_xcat[segment] && continue
        terminals = tree.subtree_terminal_count[tree.segment_end[segment]]
        expected = murray_diameter_from_terminals(
            terminals, terminal_diameter_cm; gamma=3.0)
        @test tree.segment_diameter_cm[segment] ≈ expected
    end
end
