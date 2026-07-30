function _review_voxel_domain(mask::BitArray{3};
                              origin=SVector(0.0, 0.0, 0.0),
                              spacing=SVector(1.0, 1.0, 1.0))
    dummy_points = reshape([0.0, 0.0, 0.0], 1, 3)
    dummy_normals = reshape([1.0, 0.0, 0.0], 1, 3)
    dummy_grid = VascularTreeSim._build_point_grid(
        dummy_points, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    center = origin + 0.5 .* spacing .* SVector(size(mask)...)
    return VoxelShellDomain(
        mask, origin, spacing, center,
        dummy_points, dummy_normals,
        Matrix{Float64}[], Matrix{Float64}[],
        dummy_grid, VascularTreeSim.PointCloudGrid[])
end

@testset "Reviewed growth correctness regressions" begin
    @testset "Prescribed outlet sites are exact and audit-independent" begin
        domain = _review_voxel_domain(
            trues(30, 3, 3);
            origin=SVector(0.0, 0.0, 0.0),
            spacing=SVector(0.1, 0.1, 0.1))
        graph_points = voxel_mask_points(domain)
        audit_points = reshape([2.95, 0.15, 0.15], 1, 3)
        planned_points = reshape([0.25, 0.15, 0.15], 1, 3)
        tree = growth_tree_from_seed(
            "PlannedOutlet", SVector(0.05, 0.15, 0.15);
            terminal_diameter_cm=0.02)

        overshooting_path = SVector{3, Float64}[
            SVector(0.35, 0.15, 0.15),
            SVector(0.45, 0.15, 0.15)]
        snap_status = VascularTreeSim._snap_growth_path_terminal!(
            overshooting_path, SVector(0.25, 0.15, 0.15),
            SVector(0.42, 0.15, 0.15), domain, 0.2)
        @test snap_status === :trimmed_to_target
        @test overshooting_path == SVector{3, Float64}[
            SVector(0.35, 0.15, 0.15),
            SVector(0.42, 0.15, 0.15)]

        _, _, stats = grow_trees_mcp!(
            Dict("PlannedOutlet" => tree), domain;
            coverage_points_cm=audit_points,
            planned_frontier_points_cm=planned_points,
            graph_points_cm=graph_points,
            effective_supply_radius_cm=10.0,
            capillary_diameter_cm=0.02,
            max_new_branches_per_tree=1,
            graph_neighbors=6,
            min_frontier_separation_cm=0.0,
            max_path_nodes=64,
            target_p95_distance_cm=0.01,
            stop_on_coverage_goal=false,
            frontier_batch=1,
            max_branch_length_cm=1.0,
            max_segment_length_cm=0.1,
            smooth_passes=0,
            spline_density=1,
            snap_terminal_to_target=true,
            max_terminal_snap_cm=0.2,
            graph_jitter_cm=0.0,
            use_gpu=false,
            max_stall_rounds=1,
            stall_warmup_rounds=0,
            stall_min_improvement_cm=1.0e-6,
            component_reachability=false,
            precompute_target_graph_indices=true)

        global_stats = stats["__global__"]
        @test global_stats.added == 1
        @test global_stats.coverage_points == 1
        @test global_stats.planned_frontier_points == 1
        @test global_stats.unserved_planned_frontiers == 0
        @test !global_stats.stall_stopping_enabled
        @test global_stats.p95 > 2.6
        @test !global_stats.coverage_goal_reached
        terminal = only(VascularTreeSim._branch_terminals(tree))
        @test tree.vertices[terminal] ≈ SVector(0.25, 0.15, 0.15)
        @test tree_topology_audit(tree).valid

        mismatch_tree = growth_tree_from_seed(
            "PlannedMismatch", SVector(0.05, 0.15, 0.15);
            terminal_diameter_cm=0.02)
        mismatch_points = [
            0.25 0.15 0.15
            0.35 0.15 0.15
        ]
        @test_throws ErrorException grow_trees_mcp!(
            Dict("PlannedMismatch" => mismatch_tree), domain;
            coverage_points_cm=audit_points,
            planned_frontier_points_cm=mismatch_points,
            graph_points_cm=graph_points,
            max_new_branches_per_tree=1,
            graph_neighbors=6,
            snap_terminal_to_target=true,
            use_gpu=false)
    end

    @testset "Coverage statistics exclude planning-only points" begin
        raw = Vector{Float64}(undef, 2)
        owner_counts = zeros(Int, 1)
        per_tree = [Float64[]]
        result = VascularTreeSim._round_distance_stats!(
            raw, owner_counts, per_tree,
            [1.0, 3.0, 100.0, 200.0], Int32[1, 1, 1, 1], [1.0];
            point_count=2)
        @test result.p50 == 2.0
        @test result.p95 ≈ 2.9
        @test result.max == 3.0
        @test owner_counts == [2]
        @test per_tree == [[1.0, 3.0]]
    end

    @testset "Construction cannot replace an existing terminal" begin
        tree = growth_tree_from_seed(
            "TerminalRelocation", SVector(0.0, 0.0, 0.0);
            terminal_diameter_cm=0.01)
        first_commit = Ref{Any}(nothing)
        @test VascularTreeSim._add_branch_path!(
            tree, tree.root_vertex,
            SVector{3, Float64}[SVector(1.0, 0.0, 0.0)];
            max_segment_length_cm=1.0,
            enforce_compact_clearance=false,
            commit_info_ref=first_commit)
        @test first_commit[].terminal_count_delta == 1

        before = deepcopy(tree)
        second_commit = Ref{Any}(nothing)
        second_rejection = Ref{Any}(nothing)
        @test !VascularTreeSim._add_branch_path!(
            tree, tree.root_vertex,
            SVector{3, Float64}[
                SVector(1.0, 0.0, 0.0),
                SVector(2.0, 0.0, 0.0),
            ];
            max_segment_length_cm=1.0,
            enforce_compact_clearance=false,
            rejection_reason_ref=second_rejection,
            commit_info_ref=second_commit)
        @test second_commit[] === nothing
        @test second_rejection[].reason == :would_replace_existing_terminal
        @test tree.vertices == before.vertices
        @test tree.segment_start == before.segment_start
        @test tree.segment_end == before.segment_end
        @test length(VascularTreeSim._branch_terminals(tree)) == 1
        @test tree.subtree_terminal_count[tree.root_vertex] == 1
        @test all(d -> isapprox(d, 0.01; atol=1.0e-12),
            tree.segment_diameter_cm)
        @test tree_topology_audit(tree).valid

        inflated = deepcopy(tree)
        inflated.subtree_terminal_count[inflated.root_vertex] = 2
        inflated_audit = tree_topology_audit(inflated)
        @test !inflated_audit.valid
        @test inflated_audit.terminal_count_errors == 1
    end

    @testset "Full binary junction projection creates a new bifurcation" begin
        tree = growth_tree_from_seed(
            "FullJunction", SVector(0.0, 0.0, 0.0);
            terminal_diameter_cm=0.01)
        @test VascularTreeSim._add_branch_path!(
            tree, tree.root_vertex,
            SVector{3, Float64}[SVector(1.0, 0.0, 0.0)];
            max_segment_length_cm=1.0,
            enforce_compact_clearance=false)
        @test VascularTreeSim._add_branch_path!(
            tree, tree.root_vertex,
            SVector{3, Float64}[SVector(0.0, 1.0, 0.0)];
            max_segment_length_cm=1.0,
            enforce_compact_clearance=false)
        @test length(tree.children[tree.root_vertex]) == 2

        anchor = VascularTreeSim._growth_anchor_from_projection(
            tree, 1, 0.0, tree.vertices[tree.root_vertex],
            SVector(0.0, -1.0, 0.0);
            split_range=(0.0, 1.0),
            terminal_bifurcation_split_fraction=0.5)
        @test anchor.vertex == 0
        @test anchor.segment == 1
        @test anchor.point ≈ SVector(0.5, 0.0, 0.0)
        @test VascularTreeSim._growth_terminal_count_delta(tree, anchor) == 1
    end

    @testset "Ranked construction fallback commits without partial geometry" begin
        tree = growth_tree_from_seed(
            "RankedFallback", SVector(0.0, 0.0, 0.0);
            terminal_diameter_cm=0.01)
        anchor = VascularTreeSim.GrowthAnchor(
            tree.root_vertex, 0, tree.vertices[tree.root_vertex])
        invalid_primary = SVector{3, Float64}[
            SVector(1.0, 0.0, 0.0),
            SVector(1.0, 1.0, 0.0),
            SVector(0.0, 0.001, 0.0),
        ]
        valid_fallback = SVector{3, Float64}[SVector(0.0, 1.0, 0.0)]
        proposal = VascularTreeSim.PreparedGrowthProposal(
            1, valid_fallback[end], anchor, invalid_primary,
            VascularTreeSim.PreparedGrowthAlternative[
                VascularTreeSim.PreparedGrowthAlternative(
                    anchor, valid_fallback),
            ])
        segment_index = build_segment_index(tree; cell_size=0.1)
        collision_state = VascularTreeSim.GrowthCollisionState(
            tree; use_gpu=false, segment_index=segment_index)

        committed = VascularTreeSim._commit_growth_proposal!(
            tree, proposal, segment_index, collision_state;
            gamma=3.0,
            proximal_gamma=3.0,
            transition_diameter_cm=Inf,
            max_branch_length_cm=Inf,
            max_segment_length_cm=1.0,
            domain=nothing,
            max_anchor_gap_cm=0.0,
            terminal_bifurcation_split_fraction=0.5)

        @test committed.accepted
        @test committed.candidate_index == 2
        @test length(committed.rejection_reasons) == 1
        @test committed.rejection_reasons[1].reason == :path_self_overlap
        @test committed.terminal_count_delta == 1
        @test tree.vertices == [SVector(0.0, 0.0, 0.0),
                                SVector(0.0, 1.0, 0.0)]
        @test length(tree.segment_start) == 1
        @test length(collision_state.obstacle_radii_cm) == 1
        @test tree_topology_audit(tree).valid
    end

    @testset "Voxel traversal cannot skip a thin excluded crossing" begin
        mask = trues(3, 3, 1)
        mask[2, 1, 1] = false
        domain = _review_voxel_domain(mask)
        a = SVector(0.1, 0.5, 0.5)
        b = SVector(2.9, 2.05, 0.5)
        @test point_in_domain(domain, a)
        @test point_in_domain(domain, b)
        @test !VascularTreeSim._edge_stays_in_domain(domain, a, b)
        @test !VascularTreeSim._segment_stays_in_domain(domain, a, b)
    end

    @testset "Voxel traversal is invariant under exact boundary splits" begin
        mask = falses(2, 2, 1)
        mask[1, 2, 1] = true
        mask[2, 1, 1] = true
        domain = _review_voxel_domain(mask)
        a = SVector(0.75, 1.25, 0.5)
        split = SVector(1.0, 1.0, 0.5)
        b = SVector(1.25, 0.75, 0.5)

        # `split` has arbitrary half-open ownership in a forbidden voxel, but
        # neither segment half traverses that voxel for positive length.
        @test !point_in_domain(domain, split)
        @test VascularTreeSim._segment_stays_in_domain(domain, a, b)
        @test VascularTreeSim._segment_stays_in_domain(domain, a, split)
        @test VascularTreeSim._segment_stays_in_domain(domain, split, b)
        @test VascularTreeSim._segment_stays_in_domain(domain, b, split)
        @test VascularTreeSim._segment_stays_in_domain(domain, split, a)

        @test !VascularTreeSim._segment_stays_in_domain(
            domain, split, SVector(1.5, 1.5, 0.5))

        # Anatomical regression: an analytic branchpoint on a legal diagonal
        # differed by about two ulps between axes. The distal half must not
        # acquire a positive-length visit to either corner-adjacent forbidden
        # voxel merely because the parent edge was split.
        offset = SVector(44.0, 179.0, 425.0)
        parent = SVector(45.5, 179.5, 425.5) - offset
        rounded_split = SVector(
            45.16666666666666, 179.83333333333334, 425.5) - offset
        terminal = SVector(
            44.94786787642717, 180.05213212357282, 425.5) - offset
        @test VascularTreeSim._segment_stays_in_domain(
            domain, parent, terminal)
        @test VascularTreeSim._segment_stays_in_domain(
            domain, parent, rounded_split)
        @test VascularTreeSim._segment_stays_in_domain(
            domain, rounded_split, terminal)

        # One-sided endpoint ownership must also tolerate coordinates that are
        # only numerically, rather than bitwise, on a three-axis corner.
        endpoint_mask = falses(2, 2, 1)
        endpoint_mask[2, 1, 1] = true
        endpoint_domain = _review_voxel_domain(endpoint_mask)
        @test VascularTreeSim._segment_stays_in_domain(
            endpoint_domain,
            SVector(1.25, 0.75, 0.25),
            SVector(0.99999999999999, 1.00000000000003,
                    0.00000000000005))

        # Heart-XCAT regression: one physical line crossed three voxel planes
        # simultaneously, but world-coordinate normalization made the three
        # parameter values differ by 1.24e-13. A fixed parameter tolerance
        # accepted the whole chord and rejected an identical stored
        # subdivision. The spatial tolerance must accept both representations.
        heart_mask = falses(200, 200, 800)
        heart_mask[162, 142, 727] = true
        heart_mask[161, 143, 728] = true
        heart_domain = _review_voxel_domain(
            heart_mask;
            origin=SVector(
                7.888958705981156,
                15.610623790317288,
                -5.459780000000001),
            spacing=SVector(0.04, 0.04, 0.04))
        heart_split_a = SVector(
            14.364958705981156,
            21.254623790317286,
            23.60822)
        heart_split_b = SVector(
            14.316958705981156,
            21.302623790317284,
            23.624219999999998)
        @test VascularTreeSim._segment_stays_in_domain(
            heart_domain, heart_split_a, heart_split_b)
    end

    @testset "Bounded frontier search has a deterministic completeness pass" begin
        domain = _review_voxel_domain(
            trues(30, 3, 3);
            origin=SVector(0.0, 0.0, 0.0),
            spacing=SVector(0.1, 0.1, 0.1))
        graph_points = voxel_mask_points(domain)
        coverage_points = [
            2.95 0.15 0.15
            0.25 0.15 0.15
        ]
        tree = growth_tree_from_seed(
            "ExhaustiveFrontier", SVector(0.05, 0.15, 0.15);
            terminal_diameter_cm=0.02)
        _, _, stats = grow_trees_mcp!(
            Dict("ExhaustiveFrontier" => tree), domain;
            coverage_points_cm=coverage_points,
            graph_points_cm=graph_points,
            effective_supply_radius_cm=0.0,
            capillary_diameter_cm=0.02,
            max_new_branches_per_tree=1,
            graph_neighbors=6,
            min_frontier_separation_cm=0.0,
            max_path_nodes=64,
            frontier_batch=1,
            frontier_candidate_factor=0,
            max_branch_length_cm=0.5,
            max_segment_length_cm=0.1,
            smooth_passes=0,
            spline_density=1,
            graph_jitter_cm=0.0,
            use_gpu=false,
            max_stall_rounds=0,
            component_reachability=false,
            precompute_target_graph_indices=true)
        @test stats["__global__"].added == 1
        @test maximum(point[1] for point in tree.vertices) <= 0.3
        @test tree_topology_audit(tree).valid
    end

    @testset "Unclaimed targets cannot satisfy coverage" begin
        mask = falses(3, 1, 1)
        mask[1, 1, 1] = true
        mask[3, 1, 1] = true
        domain = _review_voxel_domain(mask)
        graph_points = voxel_mask_points(domain)
        tree = growth_tree_from_seed(
            "UnclaimedCoverage", SVector(0.5, 0.5, 0.5);
            terminal_diameter_cm=0.02)
        _, _, stats = grow_trees_mcp!(
            Dict("UnclaimedCoverage" => tree), domain;
            coverage_points_cm=graph_points,
            graph_points_cm=graph_points,
            effective_supply_radius_cm=0.0,
            capillary_diameter_cm=0.02,
            max_new_branches_per_tree=0,
            graph_neighbors=1,
            target_p95_distance_cm=0.01,
            target_max_distance_cm=Inf,
            use_gpu=false,
            component_reachability=true,
            min_graph_largest_component_fraction=0.0,
            max_unclaimed_target_fraction=1.0,
            precompute_target_graph_indices=true)
        @test stats["__global__"].unclaimed_targets == 1
        @test isinf(stats["__global__"].p95)
        @test isinf(stats["__global__"].max)
        @test !stats["__global__"].coverage_goal_reached
        @test stats["__global__"].stop_reason ==
            "branch_cap_reached_before_coverage"

        connector_mask = falses(12, 1, 1)
        connector_mask[1:10, 1, 1] .= true
        connector_mask[12, 1, 1] = true
        connector_domain = _review_voxel_domain(connector_mask)
        connector_graph = VascularTreeSim.DomainGraph(
            SVector{3, Float64}[
                SVector(0.5, 0.5, 0.5),
                SVector(11.5, 0.5, 0.5),
            ], [Int[], Int[]], [Float64[], Float64[]])
        connector_grid = VascularTreeSim._build_graph_spatial_grid(
            connector_graph)
        connector_tree = growth_tree_from_seed(
            "LegalComponent", SVector(9.5, 0.5, 0.5);
            terminal_diameter_cm=0.02)
        components = VascularTreeSim._tree_graph_components(
            connector_tree, connector_grid, [1, 2], Inf;
            graph=connector_graph, domain=connector_domain)
        @test components == Set([1])
    end

    @testset "Different vascular trees share one clearance invariant" begin
        first_tree = growth_tree_from_seed(
            "FirstTree", SVector(-1.0, 0.0, 0.0);
            terminal_diameter_cm=0.1)
        @test VascularTreeSim._add_branch_path!(
            first_tree, first_tree.root_vertex,
            SVector{3, Float64}[SVector(1.0, 0.0, 0.0)];
            max_segment_length_cm=2.0,
            enforce_compact_clearance=false)
        first_state = VascularTreeSim.GrowthCollisionState(first_tree)
        obstacles = [(
            name="FirstTree",
            tree=first_tree,
            segment_index=build_segment_index(first_tree; cell_size=0.2),
            radii_cm=first_state.obstacle_radii_cm,
            maximum_radius_cm=first_state.maximum_obstacle_radius_cm,
        )]

        second_tree = growth_tree_from_seed(
            "SecondTree", SVector(0.0, -1.0, 0.0);
            terminal_diameter_cm=0.1)
        rejection = Ref{Any}(nothing)
        @test !VascularTreeSim._add_branch_path!(
            second_tree, second_tree.root_vertex,
            SVector{3, Float64}[SVector(0.0, 1.0, 0.0)];
            max_segment_length_cm=2.0,
            external_collision_obstacles=obstacles,
            rejection_reason_ref=rejection)
        @test rejection[].reason === :cross_tree_capsule_overlap
        @test isempty(second_tree.segment_start)

        route_points = SVector{3, Float64}[
            SVector(-1.0, 0.0, 0.0),
            SVector(0.0, 1.0, 0.0),
            SVector(0.0, -1.0, 0.0),
            SVector(1.0, 0.0, 0.0),
        ]
        route_graph = VascularTreeSim.DomainGraph(
            route_points,
            [[2, 3], [1, 4], [1, 4], [2, 3]],
            [[2.0, 1.0], [2.0, 2.0], [1.0, 1.0], [2.0, 1.0]])
        detour_obstacle = growth_tree_from_seed(
            "DetourObstacle", SVector(0.0, -1.3, 0.0);
            terminal_diameter_cm=0.1)
        @test VascularTreeSim._add_branch_path!(
            detour_obstacle, detour_obstacle.root_vertex,
            SVector{3, Float64}[SVector(0.0, -0.7, 0.0)];
            max_segment_length_cm=1.0,
            enforce_compact_clearance=false)
        detour_state = VascularTreeSim.GrowthCollisionState(detour_obstacle)
        detour_obstacles = [(
            name="DetourObstacle",
            tree=detour_obstacle,
            segment_index=build_segment_index(
                detour_obstacle; cell_size=0.2),
            radii_cm=detour_state.obstacle_radii_cm,
            maximum_radius_cm=detour_state.maximum_obstacle_radius_cm,
        )]
        route_tree = growth_tree_from_seed(
            "CrossTreeDetour", route_points[1]; terminal_diameter_cm=0.1)
        route_path = VascularTreeSim._growth_shortest_path_astar_lazy_compact!(
            VascularTreeSim.RouteWorkspace(length(route_points)),
            route_graph, [1], 4, route_tree, build_segment_index(route_tree),
            0.05, Float64[], 0.0;
            external_collision_obstacles=detour_obstacles)
        @test route_path == [1, 2, 4]
    end

    @testset "Speculative hydraulic guards are revalidated" begin
        tree = growth_tree_from_seed(
            "HydraulicRevalidation", SVector(0.0, 0.0, 0.0);
            terminal_diameter_cm=0.02)
        @test VascularTreeSim._add_branch_path!(
            tree, tree.root_vertex,
            SVector{3, Float64}[
                SVector(1.0, 0.0, 0.0),
                SVector(2.0, 0.0, 0.0),
            ];
            max_segment_length_cm=1.0,
            enforce_compact_clearance=false)
        middle = tree.segment_end[1]
        tip = tree.segment_end[2]
        stale_anchor = VascularTreeSim.GrowthAnchor(
            tip, 0, tree.vertices[tip])
        stale_path = SVector{3, Float64}[SVector(3.0, 0.0, 0.0)]
        guard_kwargs = (
            enabled=true,
            hydraulic_reference_resistance=1.0,
            hydraulic_existing_path_weight=0.0,
            path_length_cost_weight=0.0,
            branchpoint_depth_cost_weight=0.0,
            max_terminal_path_resistance_rel=Inf,
            max_terminal_path_length_cm=Inf,
            max_branchpoint_generation=2,
            blood_viscosity_poise=0.035,
            hydraulic_cost_weight=0.0,
            hydraulic_reference_length_cm=1.0,
            max_new_branch_resistance_rel=Inf,
            min_hydraulic_score_cm=-Inf,
            effective_supply_radius_cm=0.0,
            global_effective_distance_cm=1.0,
            territory_weight=1.0,
        )
        before = VascularTreeSim._growth_hydraulic_guard_evaluation(
            tree, stale_anchor, stale_path; guard_kwargs...)
        @test before.accepted
        @test before.branchpoint_generation == 2

        @test VascularTreeSim._add_branch_path!(
            tree,
            VascularTreeSim.GrowthAnchor(
                middle, 0, tree.vertices[middle]),
            SVector{3, Float64}[SVector(1.0, 1.0, 0.0)];
            max_segment_length_cm=1.0,
            enforce_compact_clearance=false)
        after = VascularTreeSim._growth_hydraulic_guard_evaluation(
            tree, stale_anchor, stale_path; guard_kwargs...)
        @test !after.accepted
        @test after.branchpoint_generation == 3
    end

    @testset "Radius decrease clears stale blocked graph edges" begin
        tree = growth_tree_from_seed(
            "RadiusDecrease", SVector(0.0, 0.0, 0.0);
            terminal_diameter_cm=0.02)
        @test VascularTreeSim._add_branch_path!(
            tree, tree.root_vertex,
            SVector{3, Float64}[SVector(1.0, 0.0, 0.0)];
            max_segment_length_cm=1.0,
            enforce_compact_clearance=false)
        state = VascularTreeSim.GrowthCollisionState(tree)
        routing_cache = VascularTreeSim.GrowthRoutingCache()
        other_tree_cache = VascularTreeSim.GrowthRoutingCache()
        push!(routing_cache.blocked_edges, UInt64(17))
        push!(other_tree_cache.blocked_edges, UInt64(23))
        tree.segment_diameter_cm[1] *= 0.5
        update = VascularTreeSim._update_growth_collision_state!(
            state, tree, (
                old_segment_count=1,
                new_segment_count=1,
                diameter_changed_segments=[1],
                appended_segments=Int[],
            ); routing_cache=routing_cache)
        @test update.radius_decreased
        @test isempty(routing_cache.blocked_edges)
        @test VascularTreeSim._clear_growth_blocked_edge_caches!(Dict(
            "changed" => routing_cache,
            "other" => other_tree_cache)) == 1
        @test isempty(other_tree_cache.blocked_edges)
        @test state.obstacle_radii_cm[1] ==
            0.5 * tree.segment_diameter_cm[1]
    end

    @testset "Lazy routing detects an exactly isolated target" begin
        target = SVector(0.0, 0.0, 0.0)
        offsets = SVector{3, Float64}[]
        for z in (-0.1, 0.0, 0.1),
                y in (-0.1, 0.0, 0.1),
                x in (-0.1, 0.0, 0.1)
            x == 0.0 && y == 0.0 && z == 0.0 && continue
            push!(offsets, SVector(x, y, z))
        end
        points = SVector{3, Float64}[target]
        append!(points, offsets)
        neighbors = [collect(2:length(points))]
        append!(neighbors, ([1] for _ in offsets))
        costs = [Float64[norm(point) for point in offsets]]
        append!(costs, ([norm(point)] for point in offsets))
        graph = VascularTreeSim.DomainGraph(points, neighbors, costs)

        obstacle = growth_tree_from_seed(
            "IsolatedTarget", SVector(-0.01, 0.0, 0.0);
            terminal_diameter_cm=0.1)
        @test VascularTreeSim._add_branch_path!(
            obstacle, obstacle.root_vertex,
            SVector{3, Float64}[SVector(0.01, 0.0, 0.0)];
            max_segment_length_cm=1.0,
            enforce_compact_clearance=false)
        obstacle_index = build_segment_index(obstacle; cell_size=0.05)
        obstacle_radii = 0.5 .* obstacle.segment_diameter_cm
        cache = VascularTreeSim.GrowthRoutingCache()
        workspace = VascularTreeSim.RouteWorkspace(length(points))
        @test isempty(VascularTreeSim._growth_shortest_path_astar_lazy_compact!(
            workspace, graph, [2], 1,
            obstacle, obstacle_index,
            0.05, obstacle_radii, maximum(obstacle_radii);
            routing_cache=cache))
        @test cache.astar_calls == 1
        @test cache.reroutes == 1
        @test length(cache.blocked_edges) == 26
        @test cache.target_incident_prefetches == 1
        @test cache.target_edges_prefetched == 25
        @test cache.target_cutoffs == 1
    end

    @testset "Target-origin A* bounds hidden cut-off searches" begin
        main_count = 2_000
        points = SVector{3, Float64}[
            SVector(0.01 * index, 0.0, 0.0)
            for index in 0:(main_count + 2)]
        neighbors = [Int[] for _ in points]
        costs = [Float64[] for _ in points]
        for index in 1:(length(points) - 1)
            push!(neighbors[index], index + 1)
            push!(neighbors[index + 1], index)
            push!(costs[index], 0.01)
            push!(costs[index + 1], 0.01)
        end
        graph = VascularTreeSim.DomainGraph(points, neighbors, costs)
        cache = VascularTreeSim.GrowthRoutingCache()
        push!(cache.blocked_edges,
            VascularTreeSim._route_undirected_edge_key(
                main_count, main_count + 1))
        tree = growth_tree_from_seed(
            "TargetOriginSearch", points[1]; terminal_diameter_cm=0.01)
        workspace = VascularTreeSim.RouteWorkspace(length(points))

        @test isempty(VascularTreeSim._growth_shortest_path_astar_lazy_compact!(
            workspace, graph, [1], length(points), tree,
            build_segment_index(tree), 0.005, Float64[], 0.0;
            source_connector_costs_cm=[0.0],
            source_connector_point=points[1],
            routing_cache=cache))
        @test count(==(workspace.stamp), workspace.closed) == 3
        @test cache.astar_calls == 1
    end

    @testset "A* budget falls back to exact bidirectional routing" begin
        points = SVector{3, Float64}[
            SVector(0.1 * index, 0.0, 0.0) for index in 0:11]
        neighbors = [Int[] for _ in points]
        costs = [Float64[] for _ in points]
        for index in 1:(length(points) - 1)
            push!(neighbors[index], index + 1)
            push!(neighbors[index + 1], index)
            push!(costs[index], 0.1)
            push!(costs[index + 1], 0.1)
        end
        graph = VascularTreeSim.DomainGraph(points, neighbors, costs)
        tree = growth_tree_from_seed(
            "BidirectionalFallback", points[1]; terminal_diameter_cm=0.01)
        cache = VascularTreeSim.GrowthRoutingCache()
        path = VascularTreeSim._growth_shortest_path_astar_lazy_compact!(
            VascularTreeSim.RouteWorkspace(length(points)),
            graph, [1], length(points), tree, build_segment_index(tree),
            0.005, Float64[], 0.0;
            source_connector_costs_cm=[0.0],
            source_connector_point=points[1],
            astar_direction_budget=2,
            routing_cache=cache)
        @test path == collect(eachindex(points))
        @test cache.astar_budget_exhaustions == 2
        @test cache.bidirectional_fallbacks == 1
        @test cache.astar_calls == 3

        multi_source_cache = VascularTreeSim.GrowthRoutingCache()
        multi_source_path =
            VascularTreeSim._growth_shortest_path_astar_lazy_compact!(
                VascularTreeSim.RouteWorkspace(length(points)),
                graph, [1, 4], length(points), tree,
                build_segment_index(tree), 0.005, Float64[], 0.0;
                source_connector_costs_cm=[0.4, 0.0],
                source_connector_point=points[4],
                astar_direction_budget=2,
                routing_cache=multi_source_cache)
        @test multi_source_path == collect(4:length(points))
        @test multi_source_cache.astar_budget_exhaustions == 2
        @test multi_source_cache.bidirectional_fallbacks == 1
        @test multi_source_cache.astar_calls == 3

        disconnected_cache = VascularTreeSim.GrowthRoutingCache()
        push!(disconnected_cache.blocked_edges,
            VascularTreeSim._route_undirected_edge_key(6, 7))
        @test isempty(
            VascularTreeSim._growth_shortest_path_astar_lazy_compact!(
                VascularTreeSim.RouteWorkspace(length(points)),
                graph, [1], length(points), tree,
                build_segment_index(tree), 0.005, Float64[], 0.0;
                source_connector_costs_cm=[0.0],
                source_connector_point=points[1],
                astar_direction_budget=2,
                routing_cache=disconnected_cache))
        @test disconnected_cache.astar_budget_exhaustions == 2
        @test disconnected_cache.bidirectional_fallbacks == 1
        @test disconnected_cache.astar_calls == 3
    end

    @testset "Direct geodesic routing is exact and obstacle guarded" begin
        domain = _review_voxel_domain(
            trues(8, 3, 3);
            origin=SVector(0.0, 0.0, 0.0),
            spacing=SVector(0.1, 0.1, 0.1))
        tree = growth_tree_from_seed(
            "DirectGeodesic", SVector(0.05, 0.15, 0.15);
            terminal_diameter_cm=0.02)
        segment_index = build_segment_index(tree; cell_size=0.1)
        state = VascularTreeSim.GrowthCollisionState(tree)
        anchor = VascularTreeSim.GrowthAnchor(
            tree.root_vertex, 0, tree.vertices[tree.root_vertex])
        target = SVector(0.65, 0.15, 0.15)

        @test VascularTreeSim._growth_direct_path_is_admissible(
            tree, anchor, target, segment_index, state, domain;
            max_anchor_gap_cm=0.0)

        obstacle = growth_tree_from_seed(
            "DirectObstacle", SVector(0.35, 0.05, 0.15);
            terminal_diameter_cm=0.02)
        @test VascularTreeSim._add_branch_path!(
            obstacle, obstacle.root_vertex,
            SVector{3, Float64}[SVector(0.35, 0.25, 0.15)];
            max_segment_length_cm=0.2,
            enforce_compact_clearance=false)
        obstacle_state = VascularTreeSim.GrowthCollisionState(obstacle)
        obstacles = [(
            name="DirectObstacle",
            tree=obstacle,
            segment_index=build_segment_index(obstacle; cell_size=0.1),
            radii_cm=obstacle_state.obstacle_radii_cm,
            maximum_radius_cm=obstacle_state.maximum_obstacle_radius_cm,
        )]
        @test !VascularTreeSim._growth_direct_path_is_admissible(
            tree, anchor, target, segment_index, state, domain;
            max_anchor_gap_cm=0.0,
            external_collision_obstacles=obstacles)
    end

    @testset "Generic source paging skips collision-blocked pages" begin
        tree = growth_tree_from_seed(
            "PagedSources", SVector(0.0, 0.0, 0.0);
            terminal_diameter_cm=0.1)
        @test VascularTreeSim._add_branch_path!(
            tree, tree.root_vertex,
            SVector{3, Float64}[SVector(1.0, 0.0, 0.0)];
            max_segment_length_cm=1.0,
            enforce_compact_clearance=false)
        segment_index = build_segment_index(tree; cell_size=0.1)
        state = VascularTreeSim.GrowthCollisionState(
            tree; use_gpu=false, segment_index=segment_index,
            gpu_source_mode=:never)
        anchor = VascularTreeSim.GrowthAnchor(
            tree.root_vertex, 0, tree.vertices[tree.root_vertex])

        points = SVector{3, Float64}[
            SVector(0.2 + 0.01 * offset, 0.0, 0.0)
            for offset in 0:63]
        push!(points, SVector(-1.5, 0.0, 0.0))
        graph = VascularTreeSim.DomainGraph(
            points,
            [Int[] for _ in points],
            [Float64[] for _ in points])
        sgrid = VascularTreeSim._build_graph_spatial_grid(graph)
        domain = _review_voxel_domain(
            trues(61, 61, 61);
            origin=SVector(-3.05, -3.05, -3.05),
            spacing=SVector(0.1, 0.1, 0.1))
        sources = VascularTreeSim._growth_free_graph_sources(
            graph, domain, tree, segment_index, anchor,
            0.5 * tree.terminal_diameter_cm,
            state.obstacle_radii_cm,
            state.maximum_obstacle_radius_cm,
            state.maximum_xcat_radius_cm;
            source_limit=1,
            sgrid=sgrid,
            collision_state=state)
        @test sources == [length(points)]
        @test state.source_cpu_calls == 1
    end

    @testset "Voxel source search clips an oversized radius to the grid" begin
        domain = _review_voxel_domain(trues(3, 3, 3))
        graph = build_domain_graph(voxel_mask_points(domain), domain; k=26)
        sgrid = VascularTreeSim._build_graph_spatial_grid(graph)
        tree = growth_tree_from_seed(
            "ClippedSourceSearch", SVector(1.5, 1.5, 1.5);
            terminal_diameter_cm=0.02)
        segment_index = build_segment_index(tree)
        state = VascularTreeSim.GrowthCollisionState(tree)
        sources = VascularTreeSim._growth_free_graph_sources(
            graph, domain, tree, segment_index,
            VascularTreeSim.GrowthAnchor(
                tree.root_vertex, 0, tree.vertices[tree.root_vertex]),
            100.0, state.obstacle_radii_cm,
            state.maximum_obstacle_radius_cm,
            state.maximum_xcat_radius_cm;
            source_limit=4,
            sgrid=sgrid,
            collision_state=state)
        @test length(sources) == 4
        @test state.source_cpu_calls == 1
    end

    @testset "Voxel source search falls back beyond the local cube" begin
        mask = trues(41, 3, 3)
        domain = _review_voxel_domain(
            mask; origin=SVector(-0.05, -0.05, -0.05),
            spacing=SVector(0.1, 0.1, 0.1))
        graph = build_domain_graph(voxel_mask_points(domain), domain; k=26)
        sgrid = VascularTreeSim._build_graph_spatial_grid(graph)
        tree = growth_tree_from_seed(
            "VoxelPagedSources", SVector(0.0, 0.1, 0.1);
            terminal_diameter_cm=0.02)
        segment_index = build_segment_index(tree; cell_size=0.1)
        state = VascularTreeSim.GrowthCollisionState(
            tree; use_gpu=false, segment_index=segment_index,
            gpu_source_mode=:never)
        diagnostic = Ref{Any}(nothing)
        sources = VascularTreeSim._growth_free_graph_sources(
            graph, domain, tree, segment_index,
            VascularTreeSim.GrowthAnchor(
                tree.root_vertex, 0, tree.vertices[tree.root_vertex]),
            0.01, state.obstacle_radii_cm,
            state.maximum_obstacle_radius_cm,
            state.maximum_xcat_radius_cm;
            source_limit=1,
            sgrid=sgrid,
            collision_state=state,
            additional_edge_clearance=(_, stop) -> stop[1] > 2.0,
            diagnostic_ref=diagnostic)
        @test length(sources) == 1
        @test graph.points[only(sources)][1] > 2.0
        @test diagnostic[].global_fallback_used
        @test diagnostic[].global_fallback_examined > 0
    end

    @testset "Adaptive source offload uses robust, repeatable trials" begin
        tree = growth_tree_from_seed(
            "AdaptiveSource", SVector(0.0, 0.0, 0.0);
            terminal_diameter_cm=0.01)
        noisy = VascularTreeSim.GrowthCollisionState(
            tree; gpu_source_mode=:adaptive,
            gpu_source_activation_seconds=0.01)
        for elapsed in (1_000_000_000, 1_000_000, 20_000_000,
                        1_000_000, 1_000_000, 1_000_000, 1_000_000,
                        1_000_000)
            VascularTreeSim._record_growth_source_cpu!(
                noisy, elapsed; gpu_ready=true)
        end
        @test !noisy.gpu_source_preferred

        ineligible = VascularTreeSim.GrowthCollisionState(
            tree; gpu_source_mode=:adaptive,
            gpu_source_activation_seconds=0.01)
        for _ in 1:VascularTreeSim.GPU_SOURCE_ADAPTIVE_MIN_CPU_SAMPLES
            VascularTreeSim._record_growth_source_cpu!(
                ineligible, 1_000_000_000; gpu_ready=false)
        end
        @test !ineligible.gpu_source_preferred
        @test isempty(ineligible.source_cpu_gpu_ready_samples)

        slow_gpu = VascularTreeSim.GrowthCollisionState(
            tree; gpu_source_mode=:adaptive,
            gpu_source_activation_seconds=0.01)
        for _ in 1:VascularTreeSim.GPU_SOURCE_ADAPTIVE_MIN_CPU_SAMPLES
            VascularTreeSim._record_growth_source_cpu!(
                slow_gpu, 20_000_000; gpu_ready=true)
        end
        @test slow_gpu.gpu_source_preferred
        for _ in 1:VascularTreeSim.GPU_SOURCE_ADAPTIVE_MIN_GPU_SAMPLES
            VascularTreeSim._record_growth_source_gpu!(slow_gpu, 21_000_000)
        end
        @test !slow_gpu.gpu_source_preferred
        @test slow_gpu.source_gpu_trial_rejected
        @test isempty(slow_gpu.source_cpu_gpu_ready_samples)
        for _ in 1:VascularTreeSim.GPU_SOURCE_ADAPTIVE_MIN_CPU_SAMPLES
            VascularTreeSim._record_growth_source_cpu!(
                slow_gpu, 30_000_000; gpu_ready=true)
        end
        @test slow_gpu.gpu_source_preferred
        @test !slow_gpu.source_gpu_trial_rejected

        fast_gpu = VascularTreeSim.GrowthCollisionState(
            tree; gpu_source_mode=:adaptive,
            gpu_source_activation_seconds=0.01)
        for _ in 1:VascularTreeSim.GPU_SOURCE_ADAPTIVE_MIN_CPU_SAMPLES
            VascularTreeSim._record_growth_source_cpu!(
                fast_gpu, 20_000_000; gpu_ready=true)
        end
        for _ in 1:VascularTreeSim.GPU_SOURCE_ADAPTIVE_MIN_GPU_SAMPLES
            VascularTreeSim._record_growth_source_gpu!(fast_gpu, 10_000_000)
        end
        @test fast_gpu.gpu_source_preferred
        @test !fast_gpu.source_gpu_trial_active
        @test !fast_gpu.source_gpu_trial_rejected
    end

end
@testset "Tapered frontier distance refresh" begin
    batch = VascularTreeSim._refined_frontier_batch
    @test batch(4096, 20_000, 4, 256) == 4096
    @test batch(4096, 15_904, 4, 256) == 3976
    @test batch(4096, 11_928, 4, 256) == 2982
    @test batch(4096, 800, 4, 256) == 256
    @test batch(4096, 100, 4, 256) == 100
    @test batch(4096, 15_904, 0, 256) == 4096
    @test batch(4096, 0, 4, 256) == 0
    @test_throws ErrorException batch(0, 10, 4, 1)
    @test_throws ErrorException batch(10, -1, 4, 1)
    @test_throws ErrorException batch(10, 1, -1, 1)
    @test_throws ErrorException batch(10, 1, 4, 0)
end
