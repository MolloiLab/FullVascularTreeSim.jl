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
    @test config.construction.anchor_gap_discretization_margin ===
        :voxel_half_diagonal
    anchor_gap_contract =
        VascularTreeSim._construction_anchor_gap_contract(config)
    @test anchor_gap_contract.physical_limit_cm == 0.0
    @test anchor_gap_contract.mode === :voxel_half_diagonal
    @test anchor_gap_contract.discretization_margin_cm ≈
        0.5 * sqrt(3.0) * config.voxel_spacing_cm
    @test anchor_gap_contract.effective_limit_cm ≈
        anchor_gap_contract.discretization_margin_cm

    legacy_gap_config = load_organ_config(joinpath(
        @__DIR__, "..", "configs", "coronary_8um_flow.toml"))
    legacy_gap_contract =
        VascularTreeSim._construction_anchor_gap_contract(legacy_gap_config)
    @test legacy_gap_contract.mode === :none
    @test legacy_gap_contract.physical_limit_cm == 0.0
    @test legacy_gap_contract.discretization_margin_cm == 0.0
    @test legacy_gap_contract.effective_limit_cm == 0.0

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

    # Murray's relation can be retained as a legacy hard bound for supplied
    # transverse diameters, or treated as a diagnostic when fixed geometry is
    # instead accepted subject to a separate resistance/pressure audit. The
    # explicit root allocation remains a hard bound in both policies.
    resistance_policy_tree = deepcopy(fixed_seed_tree)
    resistance_policy_tree.segment_diameter_cm[1] = terminal_diameter_cm
    @test !VascularTreeSim._can_add_terminal_at_anchor(
        resistance_policy_tree, fixed_leaf_anchor;
        added=2, enforce_fixed_segment_capacity=true)
    @test VascularTreeSim._can_add_terminal_at_anchor(
        resistance_policy_tree, fixed_leaf_anchor;
        added=2, enforce_fixed_segment_capacity=false)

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

    # A named XCAT vessel may span hundreds of supplied centerline segments.
    # Demand is sourced from the nearest fixed segment, not collapsed into one
    # synthetic root for the entire label. This makes source caliber invariant
    # to numerical bed resolution and preserves the supplied long trunk.
    source_index = build_segment_index(
        radius_collision_tree; cell_size=0.10,
        spatial_bounds_cm=(
            lo=SVector(-0.1, -0.1, -0.1),
            hi=SVector(0.3, 1.1, 0.1)))
    source_sites = [
        -0.02 0.75 0.0
         0.22 0.75 0.0
         0.19 0.20 0.0
    ]
    source_territories = VascularTreeSim._assign_sites_to_fixed_sources(
        radius_collision_tree, source_index, source_sites)
    @test [territory.home_segment for territory in source_territories] == [1, 3]
    @test [territory.source_id for territory in source_territories] ==
        ["fixed/fixed-segment-1", "fixed/fixed-segment-3"]
    @test source_territories[1].site_indices == [1]
    @test source_territories[2].site_indices == [2, 3]
    @test sort!(vcat(
        [territory.site_indices for territory in source_territories]...)) ==
        collect(axes(source_sites, 1))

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

    # Prospective branchpoint certification reuses one worker-private tree and
    # index. Prove that both a fixed-segment split and a vertex attachment are
    # exact reversible transactions, including cell membership and collision
    # radii, over repeated use.
    rollback_tree = deepcopy(tree)
    rollback_reference = deepcopy(rollback_tree)
    rollback_bounds = (
        lo=domain.origin_cm,
        hi=domain.origin_cm + domain.spacing_cm .*
            SVector{3, Float64}(size(domain.mask)))
    rollback_index = build_segment_index(
        rollback_tree; cell_size=0.1,
        spatial_bounds_cm=rollback_bounds)
    rollback_state = VascularTreeSim.GrowthCollisionState(
        rollback_tree; use_gpu=false,
        segment_index=rollback_index, gpu_source_mode=:never)
    reference_index = build_segment_index(
        rollback_reference; cell_size=0.1,
        spatial_bounds_cm=rollback_bounds)
    reference_radii = copy(rollback_state.obstacle_radii_cm)
    reference_maximum_radius = rollback_state.maximum_obstacle_radius_cm
    reference_maximum_xcat_radius = rollback_state.maximum_xcat_radius_cm
    for iteration in 1:12
        split_attachment = isodd(iteration)
        rollback_anchor = split_attachment ?
            VascularTreeSim.GrowthAnchor(
                0, 1, SVector(0.15, 0.30, 0.15)) :
            VascularTreeSim.GrowthAnchor(
                2, 0, rollback_tree.vertices[2])
        rollback_path = split_attachment ?
            SVector{3, Float64}[SVector(0.25, 0.30, 0.15)] :
            SVector{3, Float64}[SVector(0.25, 0.45, 0.15)]
        tree_transaction =
            VascularTreeSim._growth_anchor_transaction_snapshot(
                rollback_tree, rollback_anchor)
        collision_transaction =
            VascularTreeSim._growth_collision_append_snapshot(
                rollback_state)
        appended = VascularTreeSim._append_hierarchical_branch!(
            rollback_tree, rollback_index, rollback_state,
            rollback_anchor, rollback_path, 2, 0.08;
            max_segment_length_cm=0.1,
            domain=domain,
            synchronize_gpu=false)
        @test appended.segment_index === rollback_index
        @test length(rollback_tree.segment_start) >
            length(rollback_reference.segment_start)
        VascularTreeSim._rollback_segment_index_append!(
            rollback_index, tree_transaction.segment_count)
        VascularTreeSim._rollback_growth_anchor_transaction!(
            rollback_tree, tree_transaction)
        VascularTreeSim._rollback_growth_collision_append!(
            rollback_state, collision_transaction)
        tree_transaction.split_segment == 0 ||
            VascularTreeSim._refresh_segment_index_segment!(
                rollback_index, rollback_tree,
                tree_transaction.split_segment)
        for field in fieldnames(VascularTreeSim.GrowthTree)
            @test getfield(rollback_tree, field) ==
                getfield(rollback_reference, field)
        end
        for field in (:cell_size, :origin, :dims, :cells,
                      :ax, :ay, :az, :bx, :by, :bz, :padding_cm)
            @test getfield(rollback_index, field) ==
                getfield(reference_index, field)
        end
        @test rollback_state.obstacle_radii_cm == reference_radii
        @test rollback_state.maximum_obstacle_radius_cm ==
            reference_maximum_radius
        @test rollback_state.maximum_xcat_radius_cm ==
            reference_maximum_xcat_radius
    end
    source_points = SVector{3, Float64}[
        SVector(0.45 + 0.04 * index, 1.05, 0.15)
        for index in 1:32]
    source_graph = VascularTreeSim.DomainGraph(
        source_points, [Int[] for _ in source_points],
        [Float64[] for _ in source_points])
    source_grid = VascularTreeSim._build_graph_spatial_grid(source_graph)
    source_index = build_segment_index(tree; cell_size=0.1)
    source_anchor = VascularTreeSim.GrowthAnchor(
        2, 0, tree.vertices[2])
    paged_sources = VascularTreeSim._growth_free_graph_sources(
        source_graph, domain, tree, source_index, source_anchor, 0.01,
        0.5 .* tree.segment_diameter_cm,
        0.5 * maximum(tree.segment_diameter_cm),
        0.5 * maximum(tree.segment_diameter_cm);
        source_limit=1, sgrid=source_grid,
        additional_edge_clearance=(_, stop) -> stop[1] > 1.6)
    @test length(paged_sources) == 1
    @test source_points[only(paged_sources)][1] > 1.6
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
    far_anchor = VascularTreeSim.GrowthAnchor(
        3, 0, SVector(5.0, 5.0, 0.0))
    far_minimum = VascularTreeSim._PlannedRootCandidate(
        100, far_anchor,
        SVector{3, Float64}[SVector(6.0, 5.0, 0.0)], 0.04, 0.5,
        1, Int[])
    far_alternative = VascularTreeSim._PlannedRootCandidate(
        101, far_anchor,
        SVector{3, Float64}[SVector(6.0, 5.2, 0.0)], 0.04, 1.5,
        1, Int[])
    root_assignment_diagnostic = Ref{Any}(nothing)
    factorized_roots = VascularTreeSim._select_compatible_planned_roots([
        [crossing, clear_alternative], [vertical],
        [far_minimum, far_alternative]];
        diagnostic_ref=root_assignment_diagnostic)
    @test factorized_roots == [clear_alternative, vertical, far_minimum]
    @test root_assignment_diagnostic[].valid
    @test root_assignment_diagnostic[].component_count == 3
    @test root_assignment_diagnostic[].largest_component_groups == 1
    @test root_assignment_diagnostic[].candidate_count_after_reduction == 3
    @test root_assignment_diagnostic[].dominated_candidates == 1
    @test root_assignment_diagnostic[].arc_inconsistent_candidates == 1
    @test root_assignment_diagnostic[].exact_float64_minimum
    @test root_assignment_diagnostic[].objective_semantics ==
        :exact_binary_sum_of_float64_candidate_objectives
    @test root_assignment_diagnostic[].exact_objective_backend ==
        :exact_binary_uint128
    @test root_assignment_diagnostic[].backend == :cpu_sweep_exact
    bounded_root_audit = Ref{Any}(nothing)
    bounded_roots = VascularTreeSim._select_compatible_planned_roots([
        [crossing, clear_alternative], [vertical],
        [far_minimum, far_alternative]];
        maximum_relative_objective_gap_ppm=30_000,
        neighborhood_passes=2,
        neighborhood_node_limit=256,
        global_conflict_branch_node_limit=1_024,
        diagnostic_ref=bounded_root_audit)
    @test bounded_roots == factorized_roots
    @test bounded_root_audit[].valid
    @test bounded_root_audit[].optimality_policy ==
        :certified_relative_gap
    @test bounded_root_audit[].objective_certificate_valid
    @test bounded_root_audit[].certified_relative_gap_ppm <= 30_000
    @test bounded_root_audit[].physical_constraints_exact
    @test parse(BigInt,
        bounded_root_audit[].objective_lower_bound_units) <=
        parse(BigInt, bounded_root_audit[].objective_upper_bound_units)

    # Exact binary-integer accumulation must distinguish two assignments that
    # round to the same ordinary Float64 sum in left-to-right arithmetic.
    exact_a1 = VascularTreeSim._PlannedRootCandidate(
        300, VascularTreeSim.GrowthAnchor(
            10, 0, SVector(0.0, 0.0, 0.0)),
        SVector{3, Float64}[SVector(1.0, 0.0, 0.0)],
        0.04, 1.0, 1, Int[])
    exact_b1 = VascularTreeSim._PlannedRootCandidate(
        301, VascularTreeSim.GrowthAnchor(
            11, 0, SVector(0.0, 1.0, 0.0)),
        SVector{3, Float64}[SVector(1.0, 1.0, 0.0)],
        0.04, 1.0, 1, Int[])
    exact_a2 = VascularTreeSim._PlannedRootCandidate(
        302, VascularTreeSim.GrowthAnchor(
            12, 0, SVector(0.5, 0.5, 0.0)),
        SVector{3, Float64}[SVector(0.5, 1.5, 0.0)],
        0.04, 2.0^-54, 1, Int[])
    exact_b2 = VascularTreeSim._PlannedRootCandidate(
        303, VascularTreeSim.GrowthAnchor(
            13, 0, SVector(0.5, -0.5, 0.0)),
        SVector{3, Float64}[SVector(0.5, 0.5, 0.0)],
        0.04, 0.0, 1, Int[])
    @test 1.0 + exact_a2.objective == 1.0
    exact_sum_audit = Ref{Any}(nothing)
    @test VascularTreeSim._select_compatible_planned_roots(
        [[exact_a1, exact_b1], [exact_a2, exact_b2]];
        diagnostic_ref=exact_sum_audit) == [exact_b1, exact_b2]
    @test exact_sum_audit[].exact_float64_minimum
    @test exact_sum_audit[].objective_common_binary_exponent == -106

    negative_objective = VascularTreeSim._PlannedRootCandidate(
        102, far_anchor,
        SVector{3, Float64}[SVector(6.0, 5.3, 0.0)], 0.04, -1.0,
        1, Int[])
    @test_throws ErrorException VascularTreeSim._select_compatible_planned_roots(
        [[negative_objective]])
    @test_throws ErrorException VascularTreeSim._select_compatible_planned_roots(
        [[crossing], [vertical]])
    @test VascularTreeSim._select_compatible_planned_roots(
        [[crossing], [vertical]];
        return_nothing_on_infeasible=true) === nothing
    @test VascularTreeSim._planned_root_group_incompatibility_pressure(
        [[crossing], [vertical]], nothing) == [1, 1]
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
    @test_throws ErrorException VascularTreeSim._select_compatible_planned_roots(
        [[shared_capacity_first], [shared_capacity_second]];
        fixed_capacity_remaining=[4],
        maximum_relative_objective_gap_ppm=30_000)
    @test VascularTreeSim._planned_root_group_incompatibility_pressure(
        [[shared_capacity_first], [shared_capacity_second]], [3]) == [1, 1]

    # Supplied-centerline vertices are XCAT sampling artifacts rather than a
    # finite set of biological branch ports. Endpoint projections are moved a
    # daughter radius along that same fixed centerline before any route is
    # planned, yielding strictly interior, binary finite-lumen attachments.
    port_tree = VascularTreeSim.GrowthTree(
        "FixedXCATInteriorPorts",
        SVector{3, Float64}[
            SVector(0.0, 0.0, 0.0),
            SVector(1.0, 0.0, 0.0),
            SVector(2.0, 0.0, 0.0),
        ],
        [0, 1, 2],
        [0, 1, 2],
        Vector{Int}[Int[2], Int[3], Int[]],
        [1, 2],
        [2, 3],
        [0.20, 0.20],
        ["supplied_artery", "supplied_artery"],
        trues(2),
        zeros(Int, 3),
        terminal_diameter_cm,
        1,
        0.20)
    port_fixed_reference = fixed_segment_geometry_snapshot(port_tree)
    port_index = build_segment_index(port_tree; cell_size=0.1)
    port_diameter_cm = 0.05
    port_anchors = VascularTreeSim._root_anchor_candidates(
        port_tree, port_index, SVector(1.0, 1.0, 0.0),
        "supplied_artery", 1, port_diameter_cm;
        gamma=3.0,
        proximal_gamma=3.0,
        transition_diameter_cm=Inf,
        enforce_fixed_segment_capacity=true,
        maximum_candidates=2)
    @test length(port_anchors) == 2
    @test all(anchor -> anchor.vertex == 0 && anchor.segment != 0,
        port_anchors)
    @test port_anchors[1].segment == 1
    @test port_anchors[1].point ≈ SVector(0.975, 0.0, 0.0)
    @test port_anchors[2].segment == 2
    @test port_anchors[2].point ≈ SVector(1.025, 0.0, 0.0)
    @test all(anchor ->
        VascularTreeSim._growth_anchor_matches_tree(port_tree, anchor),
        port_anchors)
    @test all(anchor -> begin
        start_point = port_tree.vertices[
            port_tree.segment_start[anchor.segment]]
        stop_point = port_tree.vertices[
            port_tree.segment_end[anchor.segment]]
        norm(anchor.point - start_point) >
            VascularTreeSim.DEGENERATE_SEGMENT_LENGTH_CM &&
        norm(anchor.point - stop_point) >
            VascularTreeSim.DEGENERATE_SEGMENT_LENGTH_CM
    end, port_anchors)

    # The global backend commits only a short, final-radius ingress connector
    # before handing the complete unsplit demand cluster to the GPU hierarchy.
    # Distinct legal graph portals remain distinct root-CSP alternatives; no
    # long independent centroid route is constructed here.
    ingress_points = SVector{3, Float64}[
        SVector(0.50, 0.20, 0.15),
        SVector(0.50, 0.30, 0.15),
        SVector(0.50, 0.40, 0.15),
    ]
    ingress_graph = VascularTreeSim.DomainGraph(
        ingress_points, [Int[] for _ in ingress_points],
        [Float64[] for _ in ingress_points])
    ingress_grid =
        VascularTreeSim._build_graph_spatial_grid(ingress_graph)
    ingress_index = build_segment_index(
        port_tree; cell_size=0.1,
        spatial_bounds_cm=(
            lo=SVector(-0.1, -0.1, -0.1),
            hi=SVector(2.1, 2.1, 0.4)))
    ingress_state = VascularTreeSim.GrowthCollisionState(
        port_tree; use_gpu=false, segment_index=ingress_index,
        gpu_source_mode=:never)
    ingress_anchor = VascularTreeSim.GrowthAnchor(
        0, 1, SVector(0.50, 0.0, 0.0))
    ingress = VascularTreeSim._planned_global_root_ingress_candidates(
        port_tree, ingress_index, ingress_state,
        ingress_graph, ingress_grid, domain,
        ingress_anchor, 1, port_diameter_cm, Inf, 0.1;
        source_limit=3)
    @test ingress.returned_sources == 3
    @test length(ingress.candidates) == 3
    @test all(candidate -> length(candidate.path) == 1,
        ingress.candidates)
    @test [only(candidate.path) for candidate in ingress.candidates] ==
        ingress_points
    @test issorted(getproperty.(ingress.candidates, :objective))

    first_port = VascularTreeSim._PlannedRootCandidate(
        200, VascularTreeSim.GrowthAnchor(
            0, 1, SVector(0.25, 0.0, 0.0)),
        SVector{3, Float64}[SVector(0.25, 0.5, 0.0)],
        0.02, 1.0, 1, [1])
    second_port = VascularTreeSim._PlannedRootCandidate(
        201, VascularTreeSim.GrowthAnchor(
            0, 1, SVector(0.75, 0.0, 0.0)),
        SVector{3, Float64}[SVector(0.75, 0.5, 0.0)],
        0.02, 1.0, 1, [1])
    @test VascularTreeSim._planned_root_candidates_overlap(
        first_port, second_port)
    @test !VascularTreeSim._planned_root_candidates_overlap(
        first_port, second_port;
        allow_shared_fixed_xcat_rebase=true)
    rebase_audit = Ref{Any}(nothing)
    @test VascularTreeSim._select_compatible_planned_roots(
        [[first_port], [second_port]];
        diagnostic_ref=rebase_audit) == [first_port, second_port]
    @test rebase_audit[].rebasable_shared_fixed_pairs == 1
    @test_throws ErrorException VascularTreeSim._select_compatible_planned_roots(
        [[first_port], [second_port]];
        fixed_capacity_remaining=[10, 10])

    rebase_tree = deepcopy(port_tree)
    first_port_vertex = VascularTreeSim._commit_growth_anchor!(
        rebase_tree, first_port.anchor)
    @test rebase_tree.vertices[first_port_vertex] == first_port.anchor.point
    rebased = VascularTreeSim._planned_rebase_fixed_xcat_anchor(
        rebase_tree, second_port)
    @test rebased.rebased
    @test rebased.anchor.segment == 3
    @test rebased.anchor.point == second_port.anchor.point
    @test VascularTreeSim._growth_anchor_matches_tree(
        rebase_tree, rebased.anchor)
    @test rebase_tree.is_xcat[rebased.anchor.segment]
    @test rebase_tree.segment_label[rebased.anchor.segment] ==
        rebase_tree.segment_label[first_port.anchor.segment]
    @test reinterpret(UInt64,
        rebase_tree.segment_diameter_cm[rebased.anchor.segment]) ==
        reinterpret(UInt64,
            rebase_tree.segment_diameter_cm[first_port.anchor.segment])
    VascularTreeSim._commit_growth_anchor!(rebase_tree, rebased.anchor)
    @test tree_topology_audit(rebase_tree).valid
    @test fixed_segment_geometry_audit(
        rebase_tree, port_fixed_reference).valid
    @test all(rebase_tree.is_xcat)

    reserial_groups = [
        [clear_alternative, crossing],
        [vertical],
    ]
    final_serial =
        VascularTreeSim._reserial_planned_root_candidate_groups!(
            reserial_groups, 10)
    @test final_serial == 13
    @test [candidate.serial for group in reserial_groups
          for candidate in group] == [11, 12, 13]
    @test reserial_groups[1][1].path_points ===
        clear_alternative.path_points
    @test reserial_groups[2][1].objective == vertical.objective

    # The speculative scheduler stores only broad-phase-neighbor conflicts.
    # Its sparse graph must be exactly equivalent to an exhaustive pair audit,
    # including variable Murray radii and shared mutable anchors.
    sparse_points = [
        0.0 0.0 0.0
        0.5 0.0 0.0
        3.0 0.0 0.0
        3.0 0.0 0.0
        6.0 0.0 0.0
    ]
    sparse_anchors = [
        VascularTreeSim.GrowthAnchor(1, 0, SVector(0.0, 0.0, 0.0)),
        VascularTreeSim.GrowthAnchor(2, 0, SVector(0.5, -0.5, 0.0)),
        VascularTreeSim.GrowthAnchor(3, 0, SVector(3.0, 0.0, 0.0)),
        VascularTreeSim.GrowthAnchor(3, 0, SVector(3.0, 0.0, 0.0)),
        VascularTreeSim.GrowthAnchor(5, 0, SVector(6.0, 0.0, 0.0)),
    ]
    sparse_paths = Vector{SVector{3, Float64}}[
        [SVector(1.0, 0.0, 0.0)],
        [SVector(0.5, 0.5, 0.0)],
        [SVector(4.0, 0.0, 0.0)],
        [SVector(3.0, 1.0, 0.0)],
        [SVector(7.0, 0.0, 0.0)],
    ]
    sparse_diameters = [0.10, 0.06, 0.04, 0.08, 0.02]
    sparse_proposals = VascularTreeSim._PreparedPlannedProposal[]
    for proposal in eachindex(sparse_anchors)
        cluster = VascularTreeSim._planned_cluster(
            sparse_points, [proposal])
        task = VascularTreeSim._PlannedPerfusionTask(
            sparse_anchors[proposal], cluster, "sparse-test", 1, proposal)
        push!(sparse_proposals, VascularTreeSim._PreparedPlannedProposal(
            task, sparse_diameters[proposal], true, nothing, nothing,
            sparse_paths[proposal],
            Tuple{VascularTreeSim._PlannedPerfusionCluster,
                  Vector{SVector{3, Float64}}}[], 0.0))
    end
    sparse_graph = VascularTreeSim._planned_proposal_conflict_graph(
        sparse_proposals, terminal_diameter_cm; use_gpu=false)
    exhaustive_conflicts = falses(
        length(sparse_proposals), length(sparse_proposals))
    exhaustive_components = [VascularTreeSim._planned_proposal_components(
        proposal, terminal_diameter_cm) for proposal in sparse_proposals]
    for first in 1:(length(sparse_proposals) - 1)
        for second in (first + 1):length(sparse_proposals)
            overlaps = VascularTreeSim._growth_proposals_share_mutable_anchor(
                sparse_anchors[first], sparse_anchors[second]) || any(
                VascularTreeSim._planned_components_overlap(
                    first_component, second_component)
                for first_component in exhaustive_components[first]
                for second_component in exhaustive_components[second])
            exhaustive_conflicts[first, second] = overlaps
            exhaustive_conflicts[second, first] = overlaps
        end
    end
    sparse_conflicts = [second in sparse_graph.adjacency[first]
        for first in eachindex(sparse_proposals),
            second in eachindex(sparse_proposals)]
    @test sparse_conflicts == exhaustive_conflicts
    @test VascularTreeSim._select_nonconflicting_growth_proposals(
        sparse_graph.adjacency) == [1, 3, 5]
    @test sparse_graph.backend == :cpu_sweep_exact
    @test sparse_graph.gpu_screened_pairs == 0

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

    # Root routing caches may be reused only under bit-identical finite-radius
    # and outlet-access contracts.  A singleton exemption must never alias a
    # nonterminal root or another prescribed bed.
    cache_contract =
        VascularTreeSim._planned_root_route_cache_contract(0.05, 0)
    @test cache_contract ==
        VascularTreeSim._planned_root_route_cache_contract(0.05, 0)
    @test cache_contract !=
        VascularTreeSim._planned_root_route_cache_contract(nextfloat(0.05), 0)
    @test cache_contract !=
        VascularTreeSim._planned_root_route_cache_contract(0.05, 1)
    @test VascularTreeSim._planned_root_route_cache_contract(0.05, 1) !=
        VascularTreeSim._planned_root_route_cache_contract(0.05, 2)
    @test_throws ErrorException VascularTreeSim._planned_root_route_cache_contract(0.0, 0)
    @test_throws ErrorException VascularTreeSim._planned_root_route_cache_contract(0.05, -1)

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

    # Joint source/goal optimization must not bind an exact terminal route to
    # its nearest blocked anchor connector.  The alternative source has a
    # longer off-graph connector but reaches the same goal through a clear
    # graph edge, which is the globally feasible construction.
    multi_connector_graph = VascularTreeSim.DomainGraph(
        connector_graph.points,
        Vector{Int}[Int[2, 3], Int[1, 3], Int[1, 2]],
        Vector{Float64}[
            Float64[1.0, 1.0], Float64[1.0, sqrt(2.0)],
            Float64[1.0, sqrt(2.0)]])
    alternative_source_path =
        VascularTreeSim._planned_shortest_path_multi_connector_compact!(
            VascularTreeSim.RouteWorkspace(3), multi_connector_graph,
            [1, 3], [0.0, 0.1], [2], [0.0],
            SVector(1.0, 0.0, 0.0), connector_obstacle,
            connector_index, connector_state, 0.02)
    @test alternative_source_path == [3, 2]

    # Embedded graph shortest paths can cross themselves even though every
    # individual edge is domain- and obstacle-clear. Exact conflict-based
    # routing must branch on the two offending primitives and recover the
    # longer finite-radius-feasible route. A one-state budget fails closed.
    self_clear_points = SVector{3, Float64}[
        SVector(0.0, 0.0, 0.0),
        SVector(1.0, 1.0, 0.0),
        SVector(0.0, 1.0, 0.0),
        SVector(1.0, 0.0, 0.0),
        SVector(2.0, 0.0, 0.0),
        SVector(0.0, -3.0, 0.0),
        SVector(2.0, -3.0, 0.0),
    ]
    self_clear_neighbors = Vector{Int}[
        Int[2, 6], Int[1, 3], Int[2, 4], Int[3, 5],
        Int[4, 7], Int[1, 7], Int[6, 5],
    ]
    self_clear_costs = Vector{Float64}[
        Float64[norm(self_clear_points[2] - self_clear_points[1]), 3.0],
        Float64[norm(self_clear_points[1] - self_clear_points[2]), 1.0],
        Float64[1.0, norm(self_clear_points[4] - self_clear_points[3])],
        Float64[norm(self_clear_points[3] - self_clear_points[4]), 1.0],
        Float64[1.0, 3.0], Float64[3.0, 2.0], Float64[2.0, 3.0],
    ]
    self_clear_graph = VascularTreeSim.DomainGraph(
        self_clear_points, self_clear_neighbors, self_clear_costs)
    self_clear_connectors = Dict(
        5 => SVector{3, Float64}[self_clear_points[5]])
    self_clear_diagnostic = Ref{Any}(nothing)
    self_clear_path =
        VascularTreeSim._planned_shortest_self_clear_path_multi_connector_compact!(
            VascularTreeSim.RouteWorkspace(length(self_clear_points)),
            self_clear_graph, Int[1], Float64[0.0],
            Int[5], Float64[0.0], self_clear_connectors,
            self_clear_points[1], self_clear_points[5],
            connector_obstacle, connector_index, connector_state, 0.02;
            diagnostic_ref=self_clear_diagnostic,
            maximum_conflict_states=8)
    @test self_clear_path == [1, 6, 7, 5]
    @test self_clear_diagnostic[].reason == :ready
    @test self_clear_diagnostic[].self_clearance_conflicts >= 1
    limited_self_clear_diagnostic = Ref{Any}(nothing)
    @test isempty(
        VascularTreeSim._planned_shortest_self_clear_path_multi_connector_compact!(
            VascularTreeSim.RouteWorkspace(length(self_clear_points)),
            self_clear_graph, Int[1], Float64[0.0],
            Int[5], Float64[0.0], self_clear_connectors,
            self_clear_points[1], self_clear_points[5],
            connector_obstacle, connector_index,
            VascularTreeSim.GrowthCollisionState(
                connector_obstacle;
                use_gpu=false,
                segment_index=connector_index),
            0.02;
            diagnostic_ref=limited_self_clear_diagnostic,
            maximum_conflict_states=1))
    @test limited_self_clear_diagnostic[].reason ==
        :self_clearance_state_limit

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

    # With one anchor worker per lane, four independent fixed-segment
    # territories must be planned concurrently but flattened and committed in
    # deterministic anatomical order.
    multi_root_tree = VascularTreeSim.GrowthTree(
        "ConcurrentRootTerritories",
        SVector{3, Float64}[
            SVector(0.15, 0.15, 0.15),
            SVector(0.15, 0.55, 0.15),
            SVector(0.15, 0.95, 0.15),
            SVector(0.15, 1.35, 0.15),
            SVector(0.15, 1.75, 0.15),
        ],
        [0, 1, 2, 3, 4],
        [0, 1, 2, 3, 4],
        Vector{Int}[Int[2], Int[3], Int[4], Int[5], Int[]],
        [1, 2, 3, 4],
        [2, 3, 4, 5],
        fill(0.20, 4),
        fill("supplied_artery", 4),
        trues(4),
        zeros(Int, 5),
        terminal_diameter_cm,
        1,
        0.20)
    multi_root_sites = [
        1.45 0.35 0.15
        1.45 0.75 0.15
        1.45 1.15 0.15
        1.45 1.55 0.15
    ]
    multi_root_assignments =
        VascularTreeSim._assign_sites_to_fixed_sources(
            multi_root_tree, build_segment_index(multi_root_tree),
            multi_root_sites)
    @test length(multi_root_assignments) == 4
    serial_root_tree = deepcopy(multi_root_tree)
    _, _, multi_root_stats = grow_planned_hierarchy!(
        Dict(multi_root_tree.name => multi_root_tree), domain;
        coverage_points_cm=copy(multi_root_sites),
        planned_frontier_points_cm=multi_root_sites,
        graph_points_cm=graph_points_cm,
        graph_neighbors=26,
        max_segment_length_cm=0.1,
        max_path_nodes=64,
        smooth_passes=0,
        spline_density=1,
        target_p95_distance_cm=1.0e-10,
        root_anchor_candidate_count=1,
        max_anchor_gap_cm=Inf,
        max_terminal_snap_cm=0.2,
        use_gpu=false,
        speculative_batch_size=4)
    @test multi_root_stats["__global__"].predicted_terminal_count == 4
    @test multi_root_stats["__global__"].hierarchical_source_territories == 4
    @test tree_topology_audit(multi_root_tree).valid
    grow_planned_hierarchy!(
        Dict(serial_root_tree.name => serial_root_tree), domain;
        coverage_points_cm=copy(multi_root_sites),
        planned_frontier_points_cm=multi_root_sites,
        graph_points_cm=graph_points_cm,
        graph_neighbors=26,
        max_segment_length_cm=0.1,
        max_path_nodes=64,
        smooth_passes=0,
        spline_density=1,
        target_p95_distance_cm=1.0e-10,
        root_anchor_candidate_count=1,
        route_worker_count=1,
        max_anchor_gap_cm=Inf,
        max_terminal_snap_cm=0.2,
        use_gpu=false,
        speculative_batch_size=4)
    @test serial_root_tree.vertices == multi_root_tree.vertices
    @test serial_root_tree.segment_start == multi_root_tree.segment_start
    @test serial_root_tree.segment_end == multi_root_tree.segment_end
    @test serial_root_tree.segment_diameter_cm ==
        multi_root_tree.segment_diameter_cm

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
    root_shards = filter(name ->
        startswith(name, "hierarchy_root_territory_") &&
        endswith(name, ".jls"), readdir(checkpoint_directory))
    @test length(root_shards) == 1
    checkpoint_roots = VascularTreeSim._assign_sites_to_fixed_sources(
        initial_tree, build_segment_index(initial_tree), sites_cm)
    loaded_root_shards =
        VascularTreeSim._load_planned_root_territory_shards(
            checkpoint_directory, checkpoint_roots,
            VascularTreeSim._planned_file_sha256(joinpath(
                checkpoint_directory, "hierarchy_static_contract.jls")))
    @test all(loaded_root_shards.completed)
    @test length(only(loaded_root_shards.plans)) == 1
    @test length(only(loaded_root_shards.groups)) == 1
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
    loaded_complete_tree = load_completed_planned_hierarchy_tree(
        checkpoint_directory; expected_tree_name=tree.name)
    @test loaded_complete_tree.vertices == tree.vertices
    @test loaded_complete_tree.parent_vertex == tree.parent_vertex
    @test loaded_complete_tree.segment_start == tree.segment_start
    @test loaded_complete_tree.segment_end == tree.segment_end
    @test loaded_complete_tree.segment_diameter_cm ==
        tree.segment_diameter_cm
    @test_throws ErrorException load_completed_planned_hierarchy_tree(
        checkpoint_directory; expected_tree_name="WrongTree")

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

    predicted_terminals = VascularTreeSim._eligible_terminal_vertices(
        tree; skip_xcat=true)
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
