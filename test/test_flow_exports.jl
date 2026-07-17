@testset "Flow exports" begin
    knn_points = [
        SVector(0.0, 0.0, 0.0),
        SVector(1.0, 0.0, 0.0),
        SVector(-1.0, 0.0, 0.0),
        SVector(0.0, 2.0, 0.0),
    ]
    knn_matrix = reduce(vcat, permutedims.(knn_points))
    knn_grid = VascularTreeSim._build_point_grid(
        knn_matrix, (-1.1, -0.1, -0.1), (1.1, 2.1, 0.1);
        max_extent_divisor=0.0)
    @test VascularTreeSim._exact_k_nearest_point_indices(
        knn_points, knn_grid, SVector(0.0, 0.0, 0.0), 3) == [1, 2, 3]
    @test VascularTreeSim._exact_k_nearest_point_indices(
        knn_matrix, knn_grid, SVector(0.0, 0.0, 0.0), 10) == [1, 2, 3, 4]
    @test_throws ErrorException VascularTreeSim._exact_k_nearest_point_indices(
        knn_points, knn_grid, SVector(0.0, 0.0, 0.0), 0)
    knn_rng = MersenneTwister(7125)
    random_knn_matrix = rand(knn_rng, 80, 3)
    random_knn_points = [SVector(random_knn_matrix[i, 1],
                                 random_knn_matrix[i, 2],
                                 random_knn_matrix[i, 3])
                         for i in axes(random_knn_matrix, 1)]
    random_knn_grid = VascularTreeSim._build_point_grid(
        random_knn_matrix, (-0.01, -0.01, -0.01), (1.01, 1.01, 1.01);
        max_extent_divisor=0.0)
    for _ in 1:20
        query = SVector(rand(knn_rng), rand(knn_rng), rand(knn_rng))
        expected = sortperm(collect(eachindex(random_knn_points)); by=index -> (
            sum(abs2, random_knn_points[index] - query), index))[1:9]
        @test VascularTreeSim._exact_k_nearest_point_indices(
            random_knn_points, random_knn_grid, query, 9) == expected
    end

    stable_terminal_points = [
        SVector(0.0, 0.0, 0.0),
        SVector(10.0, 0.0, 0.0),
        SVector(20.0, 0.0, 0.0),
    ]
    stable_terminal_matrix = reduce(vcat, permutedims.(stable_terminal_points))
    stable_grid = VascularTreeSim._build_point_grid(
        stable_terminal_matrix, (-0.1, -0.1, -0.1), (20.1, 0.1, 0.1);
        max_extent_divisor=0.0)
    stable_targets = [
        0.0 0.0 0.0
        0.1 0.0 0.0
        0.2 0.0 0.0
        0.3 0.0 0.0
        10.0 0.0 0.0
        20.0 0.0 0.0
    ]
    stable_assignment = VascularTreeSim._capacitated_stable_target_owners(
        stable_targets, stable_terminal_points, stable_terminal_matrix,
        stable_grid, [2, 2, 2]; initial_candidate_count=1)
    stable_full_preferences = Matrix{Int32}(undef, size(stable_targets, 1), 3)
    for target in axes(stable_targets, 1)
        nearest = VascularTreeSim._exact_k_nearest_point_indices(
            stable_terminal_points, stable_grid,
            SVector(stable_targets[target, 1], stable_targets[target, 2],
                    stable_targets[target, 3]), 3)
        stable_full_preferences[target, :] .= Int32.(nearest)
    end
    stable_full_owners, stable_full_proposals =
        VascularTreeSim._deferred_acceptance_target_owners(
            stable_targets, stable_terminal_matrix,
            stable_full_preferences, [2, 2, 2])
    @test [count(==(terminal), stable_assignment.owners) for terminal in 1:3] ==
        [2, 2, 2]
    @test stable_assignment.owners == stable_full_owners
    @test stable_assignment.proposals == stable_full_proposals
    @test stable_assignment.candidate_count == 3
    @test stable_assignment.nearest_reassignments == 2
    @test VascularTreeSim._assert_demand_assignment_locality(
        stable_assignment, 2) === stable_assignment
    @test_throws ErrorException VascularTreeSim._assert_demand_assignment_locality(
        stable_assignment, 0)
    @test_throws ErrorException VascularTreeSim._capacitated_stable_target_owners(
        stable_targets, stable_terminal_points, stable_terminal_matrix,
        stable_grid, [2, 2, 1])

    incremental_rng = MersenneTwister(4157)
    incremental_terminal_matrix = rand(incremental_rng, 13, 3)
    incremental_terminal_points = [
        SVector(incremental_terminal_matrix[index, 1],
                incremental_terminal_matrix[index, 2],
                incremental_terminal_matrix[index, 3])
        for index in axes(incremental_terminal_matrix, 1)]
    incremental_targets = rand(incremental_rng, 200, 3)
    incremental_grid = VascularTreeSim._build_point_grid(
        incremental_terminal_matrix, (-0.01, -0.01, -0.01),
        (1.01, 1.01, 1.01); max_extent_divisor=0.0)
    incremental_preferences = Matrix{Int32}(undef, 200, 13)
    for target in axes(incremental_targets, 1)
        nearest = VascularTreeSim._exact_k_nearest_point_indices(
            incremental_terminal_points, incremental_grid,
            SVector(incremental_targets[target, 1],
                    incremental_targets[target, 2],
                    incremental_targets[target, 3]), 13)
        incremental_preferences[target, :] .= Int32.(nearest)
    end
    expected_incremental_owners, expected_incremental_proposals =
        VascularTreeSim._deferred_acceptance_target_owners(
            incremental_targets, incremental_terminal_matrix,
            incremental_preferences, fill(16, 13))
    incremental_assignment = VascularTreeSim._capacitated_stable_target_owners(
        incremental_targets, incremental_terminal_points,
        incremental_terminal_matrix, incremental_grid, fill(16, 13);
        initial_candidate_count=2)
    @test incremental_assignment.owners == expected_incremental_owners
    @test incremental_assignment.proposals == expected_incremental_proposals
    @test incremental_assignment.candidate_count > 2

    tree = growth_tree_from_seed("FlowUnit", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)
    @test VascularTreeSim._add_branch_path!(tree, tree.root_vertex,
        [SVector(0.05, 0.0, 0.0), SVector(0.10, 0.0, 0.0)];
        max_segment_length_cm=0.05)
    @test !VascularTreeSim._add_branch_path!(tree, tree.root_vertex,
        [SVector(1.0, 0.0, 0.0)];
        max_branch_length_cm=0.25,
        max_segment_length_cm=0.05)
    @test_throws ErrorException VascularTreeSim._add_branch_path!(
        growth_tree_from_seed("AnchorGapGuard", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4),
        1,
        [SVector(0.05, 0.0, 0.0)];
        max_anchor_gap_cm=-1.0)
    @test_throws ErrorException VascularTreeSim._add_branch_path!(
        growth_tree_from_seed("BadTerminalSplit", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4),
        1,
        [SVector(0.05, 0.0, 0.0)];
        terminal_bifurcation_split_fraction=1.0)
    split_tree = growth_tree_from_seed("TerminalSplit", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)
    @test VascularTreeSim._add_branch_path!(split_tree, split_tree.root_vertex,
        [SVector(1.0, 0.0, 0.0)];
        max_segment_length_cm=1.0)
    split_tip = split_tree.segment_end[1]
    @test VascularTreeSim._add_branch_path!(split_tree, split_tip,
        [SVector(1.0, 1.0, 0.0)];
        max_segment_length_cm=1.0,
        terminal_bifurcation_split_fraction=0.25)
    @test any(p -> isapprox(p[1], 0.25; atol=1e-12) &&
                   isapprox(p[2], 0.0; atol=1e-12) &&
                   isapprox(p[3], 0.0; atol=1e-12),
              split_tree.vertices)
    anchor_tree = growth_tree_from_seed("AnchorSplit", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)
    @test VascularTreeSim._add_branch_path!(anchor_tree, anchor_tree.root_vertex,
        [SVector(1.0, 0.0, 0.0)];
        max_segment_length_cm=1.0)
    anchor_vertex, anchor_point = VascularTreeSim._choose_anchor_vertex(
        anchor_tree, SVector(0.1, 0.2, 0.0))
    @test anchor_vertex != anchor_tree.root_vertex
    @test anchor_point ≈ SVector(0.1, 0.0, 0.0)
    range_tree = growth_tree_from_seed("AnchorSplitRange", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)
    @test VascularTreeSim._add_branch_path!(range_tree, range_tree.root_vertex,
        [SVector(1.0, 0.0, 0.0)];
        max_segment_length_cm=1.0)
    range_anchor, range_point = VascularTreeSim._choose_anchor_vertex(
        range_tree, SVector(0.1, 0.2, 0.0);
        split_range=(0.2, 0.8))
    @test range_anchor == range_tree.root_vertex
    @test range_point ≈ SVector(0.0, 0.0, 0.0)
    tiny_tree = growth_tree_from_seed("DegenerateSegment", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)
    @test !VascularTreeSim._add_branch_path!(tiny_tree, tiny_tree.root_vertex,
        [SVector(1e-8, 0.0, 0.0)];
        max_segment_length_cm=1.0)
    query_point = SVector(5e-9, 0.0, 0.0)
    _, brute_t, brute_projection, _ = VascularTreeSim._nearest_tree_segment_projection(tiny_tree, query_point)
    index = build_segment_index(tiny_tree; cell_size=0.01)
    indexed_anchor = VascularTreeSim._find_growth_anchor_indexed(tiny_tree, index, query_point)
    @test brute_t == 0.0
    @test brute_projection ≈ tiny_tree.vertices[tiny_tree.root_vertex]
    @test indexed_anchor.point ≈ tiny_tree.vertices[tiny_tree.root_vertex]
    @test tree_topology_audit(tiny_tree).valid
    wrong_declared_root = deepcopy(tree)
    wrong_declared_root.root_vertex = wrong_declared_root.segment_end[1]
    wrong_root_audit = tree_topology_audit(wrong_declared_root)
    @test !wrong_root_audit.valid
    @test wrong_root_audit.declared_root_errors == 1
    @test_throws ErrorException assert_tree_topology!(wrong_declared_root)
    dummy_points = zeros(Float64, 1, 3)
    @test_throws ErrorException VascularTreeSim._jitter_points_in_domain(dummy_points, nothing; max_jitter_cm=-1.0)
    @test_throws ErrorException VascularTreeSim._prepare_branch_path(
        [SVector(0.0, 0.0, 0.0), SVector(1.0, 0.0, 0.0)],
        nothing;
        max_nodes=1)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("BadSupply" => growth_tree_from_seed("BadSupply", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=dummy_points,
        graph_points_cm=dummy_points,
        effective_supply_radius_cm=-1.0,
        use_gpu=false)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("BadTurn" => growth_tree_from_seed("BadTurn", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=dummy_points,
        graph_points_cm=dummy_points,
        turn_penalty=-1.0,
        use_gpu=false)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("BadJitter" => growth_tree_from_seed("BadJitter", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=dummy_points,
        graph_points_cm=dummy_points,
        graph_jitter_cm=-1.0,
        use_gpu=false)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("BadJitterSeed" => growth_tree_from_seed("BadJitterSeed", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=dummy_points,
        graph_points_cm=dummy_points,
        graph_jitter_seed=-1,
        use_gpu=false)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("BadTerminalSplit" => growth_tree_from_seed("BadTerminalSplit", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=dummy_points,
        graph_points_cm=dummy_points,
        terminal_bifurcation_split_fraction=0.0,
        use_gpu=false)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("BadAnchorSplit" => growth_tree_from_seed("BadAnchorSplit", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=dummy_points,
        graph_points_cm=dummy_points,
        anchor_split_range=(0.8, 0.2),
        use_gpu=false)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("BadHydraulicWeight" => growth_tree_from_seed("BadHydraulicWeight", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=dummy_points,
        graph_points_cm=dummy_points,
        hydraulic_cost_weight=-1.0,
        use_gpu=false)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("BadBootstrapFraction" => growth_tree_from_seed("BadBootstrapFraction", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=dummy_points,
        graph_points_cm=dummy_points,
        min_initial_territory_fraction=1.1,
        use_gpu=false)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("BadStall" => growth_tree_from_seed("BadStall", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=dummy_points,
        graph_points_cm=dummy_points,
        max_stall_rounds=-1,
        use_gpu=false)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("BadStallThreshold" => growth_tree_from_seed("BadStallThreshold", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=dummy_points,
        graph_points_cm=dummy_points,
        max_stall_rounds=2,
        stall_min_improvement_cm=0.0,
        stall_min_gap_reduction_fraction=0.0,
        use_gpu=false)
    far_coverage_point = reshape([1.0, 0.0, 0.0], 1, 3)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("BadTargetSnap" => growth_tree_from_seed("BadTargetSnap", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=far_coverage_point,
        graph_points_cm=dummy_points,
        graph_neighbors=1,
        precompute_target_graph_indices=true,
        max_target_graph_snap_cm=0.1,
        component_reachability=false,
        use_gpu=false)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("BadNeighbors" => growth_tree_from_seed("BadNeighbors", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=dummy_points,
        graph_points_cm=dummy_points,
        graph_neighbors=0,
        use_gpu=false)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("BadSeparation" => growth_tree_from_seed("BadSeparation", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=dummy_points,
        graph_points_cm=dummy_points,
        min_frontier_separation_cm=-1.0,
        use_gpu=false)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("BadBatch" => growth_tree_from_seed("BadBatch", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=dummy_points,
        graph_points_cm=dummy_points,
        frontier_batch=0,
        use_gpu=false)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("BadCap" => growth_tree_from_seed("BadCap", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=dummy_points,
        graph_points_cm=dummy_points,
        max_new_branches_per_tree=-1,
        use_gpu=false)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("BadTreeWeight" => growth_tree_from_seed("BadTreeWeight", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=dummy_points,
        graph_points_cm=dummy_points,
        tree_weights=Dict("BadTreeWeight" => -1.0),
        use_gpu=false)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("BadTerritoryWeight" => growth_tree_from_seed("BadTerritoryWeight", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=dummy_points,
        graph_points_cm=dummy_points,
        territory_weights=Dict("BadTerritoryWeight" => 0.0),
        use_gpu=false)

    outdir = mktempdir()
    hemo = joinpath(outdir, "hemodynamic.csv")
    beds = joinpath(outdir, "terminal_beds.csv")
    orders = joinpath(outdir, "diameter_order.csv")
    topology = joinpath(outdir, "topology.csv")
    terminal_paths = joinpath(outdir, "terminal_paths.csv")

    write_hemodynamic_tree_csv(hemo, "FlowUnit", tree; min_explicit_diameter_um=4.0)
    write_terminal_bed_audit_csv(beds, "FlowUnit", tree;
        bed_terminal_diameter_um=8.0,
        min_explicit_diameter_um=4.0,
        terminal_bed_length_cm=0.05)
    write_diameter_order_audit_csv(orders, "FlowUnit", tree)
    write_flow_topology_audit_csv(topology, "FlowUnit", tree)
    write_terminal_path_audit_csv(terminal_paths, "FlowUnit", tree)

    @test isfile(hemo)
    @test isfile(beds)
    @test isfile(orders)
    @test isfile(topology)
    @test isfile(terminal_paths)
    hemo_text = read(hemo, String)
    @test occursin("virtual_inlet", hemo_text)
    @test occursin("gravity_head_mmHg", hemo_text)
    bed_text = read(beds, String)
    @test occursin("bed_terminal_diameter_um", bed_text)
    @test occursin("lumped_parallel_resistance_rel", bed_text)
    @test length(split(chomp(bed_text), '\n')) == 2
    order_text = read(orders, String)
    @test occursin("strahler_order", order_text)
    @test occursin("median_diameter_um", order_text)
    @test occursin("max_branchpoint_generation", order_text)
    topology_text = read(topology, String)
    @test occursin("branchpoint_generation", topology_text)
    terminal_text = read(terminal_paths, String)
    @test occursin("path_segment_count", terminal_text)
    @test occursin("degree2_segment_count", terminal_text)
    terminal_rows = split(chomp(terminal_text), '\n')
    @test length(terminal_rows) == 2
    terminal_cells = split(terminal_rows[2], ',')
    @test parse(Int, terminal_cells[7]) == 2   # raw polyline generation
    @test parse(Int, terminal_cells[8]) == 1   # no new branchpoint generation
    @test parse(Int, terminal_cells[14]) == 2  # path_segment_count

    sampled_paths = joinpath(outdir, "terminal_paths_sampled.csv")
    write_terminal_path_audit_csv(sampled_paths, "FlowUnit", tree;
        max_rows=1,
        include_path_segments=false)
    sampled_cells = split(split(chomp(read(sampled_paths, String)), '\n')[2], ',')
    @test sampled_cells[end] == ""

    header_only_paths = joinpath(outdir, "terminal_paths_header_only.csv")
    write_terminal_path_audit_csv(header_only_paths, "FlowUnit", tree; max_rows=0)
    @test length(split(chomp(read(header_only_paths, String)), '\n')) == 1

    filtered_topology = joinpath(outdir, "topology_filtered.csv")
    write_flow_topology_audit_csv(filtered_topology, "FlowUnit", tree;
        min_diameter_um=1.0e9)
    @test length(split(chomp(read(filtered_topology, String)), '\n')) == 1
end

@testset "Domain graph preserves elongated connected masks" begin
    mask = trues(3, 3, 900)
    origin = SVector(0.0, 0.0, 0.0)
    spacing = SVector(0.1, 0.1, 0.1)
    surface_points = reshape([0.0, 0.0, 0.0], 1, 3)
    surface_normals = reshape([1.0, 0.0, 0.0], 1, 3)
    surface_grid = VascularTreeSim._build_point_grid(surface_points,
        (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    domain = VoxelShellDomain(mask, origin, spacing, SVector(0.15, 0.15, 45.0),
        surface_points, surface_normals, Matrix{Float64}[], Matrix{Float64}[],
        surface_grid, PointCloudGrid[])

    graph_points = coverage_target_points_blockwise(domain; block_size=1)
    graph = build_domain_graph(graph_points, domain; k=8)
    _, components = VascularTreeSim.graph_connected_components(graph)
    @test components == 1
end

@testset "Route shell balance is explicit and neutral by default" begin
    mask = trues(2, 1, 1)
    origin = SVector(0.0, 0.0, 0.0)
    spacing = SVector(1.0, 1.0, 1.0)
    outer_points = reshape([1.0, 0.0, 0.0], 1, 3)
    outer_normals = reshape([1.0, 0.0, 0.0], 1, 3)
    cavity_points = [reshape([0.0, 0.0, 0.0], 1, 3)]
    cavity_normals = [reshape([1.0, 0.0, 0.0], 1, 3)]
    outer_grid = VascularTreeSim._build_point_grid(outer_points,
        (-0.1, -0.1, -0.1), (1.1, 0.1, 0.1))
    cavity_grid = [VascularTreeSim._build_point_grid(cavity_points[1],
        (-0.1, -0.1, -0.1), (1.1, 0.1, 0.1))]
    domain = VoxelShellDomain(mask, origin, spacing, SVector(0.5, 0.5, 0.5),
        outer_points, outer_normals, cavity_points, cavity_normals,
        outer_grid, cavity_grid)

    p = (0.25, 0.0, 0.0)
    @test shell_midwall_cost(domain, p) ≈ 1.0
    @test shell_midwall_cost(domain, p, 2.0) ≈ 2.0
    @test_throws ErrorException shell_midwall_cost(domain, p, -1.0)

    graph_points = [0.10 0.0 0.0; 0.30 0.0 0.0]
    @test_throws ErrorException build_domain_graph(graph_points, domain; k=0)
    neutral_graph = build_domain_graph(graph_points, domain; k=1)
    weighted_graph = build_domain_graph(graph_points, domain; k=1, shell_balance_weight=2.0)
    @test minimum(neutral_graph.costs[1]) ≈ 0.20
    @test minimum(weighted_graph.costs[1]) > minimum(neutral_graph.costs[1])
    @test_throws ErrorException build_domain_graph(graph_points, domain; k=1, shell_balance_weight=-1.0)
end

@testset "Domain sampling is deterministic quadrature by default" begin
    mask = falses(3, 2, 1)
    mask[1, 1, 1] = true
    mask[3, 1, 1] = true
    mask[2, 2, 1] = true
    origin = SVector(0.0, 0.0, 0.0)
    spacing = SVector(1.0, 1.0, 1.0)
    surface_points = reshape([0.0, 0.0, 0.0], 1, 3)
    surface_normals = reshape([1.0, 0.0, 0.0], 1, 3)
    surface_grid = VascularTreeSim._build_point_grid(surface_points,
        (-1.0, -1.0, -1.0), (4.0, 3.0, 2.0))
    domain = VoxelShellDomain(mask, origin, spacing, SVector(1.5, 1.0, 0.5),
        surface_points, surface_normals, Matrix{Float64}[], Matrix{Float64}[],
        surface_grid, PointCloudGrid[])

    @test domain_volume_cm3(domain) ≈ 3.0
    @test equivalent_sphere_supply_radius_cm(4π / 3, 1) ≈ 1.0
    @test_throws ErrorException equivalent_sphere_supply_radius_cm(1.0, 0)
    cube_p95 = centered_cube_p95_radius_cm(1.0, 1)
    cube_cap_height = cube_p95 - 0.5
    cube_enclosed = 4π * cube_p95^3 / 3 -
        6π * cube_cap_height^2 * (cube_p95 - cube_cap_height / 3)
    @test cube_enclosed ≈ 0.95 atol=1e-12
    @test cube_p95 > equivalent_sphere_supply_radius_cm(1.0, 1)
    @test centered_cube_p95_radius_cm(8.0, 1) ≈ 2cube_p95
    @test_throws ErrorException centered_cube_p95_radius_cm(1.0, 0)

    deterministic_a = sample_domain_points(domain, 3)
    deterministic_b = sample_domain_points(domain, 3; method=:quadrature)
    @test deterministic_a == deterministic_b
    @test deterministic_a[:, 1] == [0.5, 2.5, 1.5]
    @test all(point_in_domain(domain, SVector(row[1], row[2], row[3]))
        for row in eachrow(deterministic_a))

    repeated = sample_domain_points(domain, 5)
    @test all(point_in_domain(domain, SVector(row[1], row[2], row[3]))
        for row in eachrow(repeated))
    repeated_voxels = [
        (floor(Int, row[1]) + 1, floor(Int, row[2]) + 1, floor(Int, row[3]) + 1)
        for row in eachrow(repeated)
    ]
    @test count(==((1, 1, 1)), repeated_voxels) == 2
    @test count(==((3, 1, 1)), repeated_voxels) == 1
    @test count(==((2, 2, 1)), repeated_voxels) == 2
    bcc_a = sample_domain_points(domain, 5; method=:bcc)
    bcc_b = sample_domain_points(domain, 5; method=:body_centered_cubic)
    @test bcc_a == bcc_b
    @test size(bcc_a) == (5, 3)
    @test all(point_in_domain(domain, SVector(row[1], row[2], row[3]))
        for row in eachrow(bcc_a))
    @test sample_domain_points(domain, 5; method=:random, rng_seed=7) ==
        sample_domain_points(domain, 5; method=:legacy_random, rng_seed=7)
    @test_throws ErrorException sample_domain_points(domain, 1; method=:bad_method)
    @test_throws ErrorException coverage_target_points(domain; stride=0)
    @test_throws ErrorException coverage_target_points_blockwise(domain; block_size=0)
end

@testset "Transactional growth and fixed-anatomy invariants" begin
    function tree_snapshot(tree)
        return (
            vertices=copy(tree.vertices),
            parent_vertex=copy(tree.parent_vertex),
            incoming_segment=copy(tree.incoming_segment),
            children=deepcopy(tree.children),
            segment_start=copy(tree.segment_start),
            segment_end=copy(tree.segment_end),
            segment_diameter_cm=copy(tree.segment_diameter_cm),
            segment_label=copy(tree.segment_label),
            is_xcat=copy(tree.is_xcat),
            subtree_terminal_count=copy(tree.subtree_terminal_count),
        )
    end

    rejected = growth_tree_from_seed("RejectedProposal", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.01)
    @test VascularTreeSim._add_branch_path!(rejected, rejected.root_vertex,
        [SVector(1.0, 0.0, 0.0)]; max_segment_length_cm=1.0)
    proposal = VascularTreeSim._find_growth_anchor(rejected, SVector(0.5, 0.1, 0.0))
    @test proposal.segment == 1
    before_rejection = tree_snapshot(rejected)
    @test !VascularTreeSim._add_branch_path!(rejected, proposal,
        [SVector(0.5, 1.0, 0.0)];
        max_branch_length_cm=0.1,
        max_segment_length_cm=1.0)
    @test tree_snapshot(rejected) == before_rejection

    function murray_expansion_unit_tree(obstacle_offset_cm)
        return GrowthTree(
            "MurrayExpansionUnit",
            SVector{3, Float64}[
                SVector(0.0, 0.0, 0.0),
                # Keep the retained terminal beyond the proposed x=0.9995
                # split longer than the 20um sibling clearance. The separate
                # nonlocal obstacle still ends at x=1.0 below.
                SVector(1.01, 0.0, 0.0),
                SVector(0.0, 1.0, 0.0),
                SVector(1.0, obstacle_offset_cm, 0.0),
            ],
            Int[0, 1, 1, 3],
            Int[0, 1, 2, 3],
            Vector{Int}[Int[2, 3], Int[], Int[4], Int[]],
            Int[1, 1, 3],
            Int[2, 3, 4],
            fill(0.002, 3),
            fill("grown", 3),
            falses(3),
            Int[2, 1, 1, 1],
            0.002,
            1,
            0.0,
        )
    end

    # The proposed daughter clears every current 10um-radius capsule. Adding
    # its second downstream terminal enlarges segment 1 to the exact Murray
    # radius 10*cbrt(2) um, which would overlap nonlocal segment 3. That final
    # physical state must be rejected and every tree mutation rolled back.
    expansion_collision = murray_expansion_unit_tree(0.0021)
    expansion_anchor = VascularTreeSim.GrowthAnchor(
        0, 1, SVector(0.9995, 0.0, 0.0))
    expansion_index = build_segment_index(expansion_collision; cell_size=0.1)
    before_expansion_collision = tree_snapshot(expansion_collision)
    expansion_rejection = Ref{Any}(nothing)
    @test !VascularTreeSim._add_branch_path!(
        expansion_collision, expansion_anchor,
        [SVector(0.9995, -0.02, 0.0)];
        max_segment_length_cm=1.0,
        segment_index=expansion_index,
        rejection_reason_ref=expansion_rejection)
    @test expansion_rejection[].reason == :murray_radius_expansion_overlap
    @test expansion_rejection[].collision_count >= 1
    @test expansion_rejection[].saturated_segments == [1]
    @test any(
        Set((detail.first_segment, detail.second_segment)) == Set((1, 3))
        for detail in expansion_rejection[].collision_details)
    @test tree_snapshot(expansion_collision) == before_expansion_collision
    excluded_expansion_subtree =
        VascularTreeSim._growth_downstream_attachment_segments(
            expansion_collision, 1)
    @test excluded_expansion_subtree == BitSet((1,))
    alternate_anchor = VascularTreeSim._find_growth_anchor_indexed(
        expansion_collision, expansion_index,
        SVector(0.9995, 0.0, 0.0);
        excluded_segments=excluded_expansion_subtree)
    @test alternate_anchor.segment != 1
    expansion_radii = 0.5 .* expansion_collision.segment_diameter_cm
    @test !VascularTreeSim._growth_graph_edge_has_compact_clearance(
        expansion_collision,
        SVector(0.5, -0.1, 0.0), SVector(0.5, 0.1, 0.0),
        0.001, expansion_radii, maximum(expansion_radii);
        segment_index=expansion_index)
    @test VascularTreeSim._growth_graph_edge_has_compact_clearance(
        expansion_collision,
        SVector(0.5, -0.1, 0.0), SVector(0.5, -0.2, 0.0),
        0.001, expansion_radii, maximum(expansion_radii);
        segment_index=expansion_index)

    expansion_clear = murray_expansion_unit_tree(0.0024)
    clear_index = build_segment_index(expansion_clear; cell_size=0.1)
    @test VascularTreeSim._add_branch_path!(
        expansion_clear, expansion_anchor,
        [SVector(0.9995, -0.02, 0.0)];
        max_segment_length_cm=1.0,
        segment_index=clear_index)
    @test expansion_clear.segment_diameter_cm[1] ≈ 0.002 * cbrt(2.0)
    @test tree_topology_audit(expansion_clear).valid

    # Murray enlargement at a connected bifurcation may not swallow the
    # endpoint of the opposite terminal daughter. The direct junction test is
    # authoritative here; a generic tree-path allowance cannot reinterpret the
    # unresolved finite ray as a valid local fusion zone. This is the compact
    # geometry that stopped bounded anatomical confirmation v58.
    swallowed_after_murray = GrowthTree(
        "MurraySwallowedSibling",
        SVector{3, Float64}[
            SVector(0.0, 0.0, 0.0),
            SVector(0.002, 0.0, 0.0),
            SVector(0.0, 0.01, 0.0),
        ],
        Int[0, 1, 1], Int[0, 1, 2],
        Vector{Int}[Int[2, 3], Int[], Int[]],
        Int[1, 1], Int[2, 3],
        fill(0.002, 2), fill("grown", 2), falses(2),
        Int[2, 1, 1], 0.002, 1, 0.0)
    swallowed_after_murray_anchor = VascularTreeSim.GrowthAnchor(
        0, 2, SVector(0.0, 0.005, 0.0))
    swallowed_after_murray_index = build_segment_index(
        swallowed_after_murray; cell_size=0.01)
    before_swallowed_after_murray = tree_snapshot(swallowed_after_murray)
    swallowed_after_murray_rejection = Ref{Any}(nothing)
    @test !VascularTreeSim._add_branch_path!(
        swallowed_after_murray, swallowed_after_murray_anchor,
        [SVector(0.005, 0.005, 0.0)];
        max_segment_length_cm=1.0,
        segment_index=swallowed_after_murray_index,
        rejection_reason_ref=swallowed_after_murray_rejection)
    @test swallowed_after_murray_rejection[].reason ==
        :murray_radius_expansion_overlap
    @test any(
        Set((detail.first_segment, detail.second_segment)) == Set((1, 2))
        for detail in swallowed_after_murray_rejection[].collision_details)
    @test tree_snapshot(swallowed_after_murray) ==
        before_swallowed_after_murray

    binary = growth_tree_from_seed("BinaryPrediction", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.01)
    @test VascularTreeSim._add_branch_path!(binary, binary.root_vertex,
        [SVector(1.0, 0.0, 0.0)]; max_segment_length_cm=1.0)
    first_branch = VascularTreeSim._find_growth_anchor(binary, SVector(0.5, 0.2, 0.0))
    @test VascularTreeSim._add_branch_path!(binary, first_branch,
        [SVector(0.5, 0.5, 0.0)]; max_segment_length_cm=1.0)
    junction = findfirst(v -> length(binary.children[v]) == 2, eachindex(binary.children))
    @test junction !== nothing
    third_child = VascularTreeSim.GrowthAnchor(junction, 0, binary.vertices[junction])
    before_third = tree_snapshot(binary)
    @test !VascularTreeSim._add_branch_path!(binary, third_child,
        [SVector(0.5, 0.0, 0.5)]; max_segment_length_cm=1.0)
    @test tree_snapshot(binary) == before_third
    topology = tree_topology_audit(binary)
    @test topology.valid
    @test topology.max_children == 2

    prefix = growth_tree_from_seed("CanonicalPrefix", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.01)
    @test VascularTreeSim._add_branch_path!(prefix, prefix.root_vertex,
        [SVector(1.0, 0.0, 0.0)]; max_segment_length_cm=1.0)
    first_tip = prefix.segment_end[1]
    @test VascularTreeSim._add_branch_path!(prefix, prefix.root_vertex,
        [SVector(1.0, 0.0, 0.0), SVector(1.0, 1.0, 0.0)];
        max_segment_length_cm=1.0)
    @test length(prefix.segment_start) == 2
    @test prefix.children[prefix.root_vertex] == [first_tip]
    @test length(prefix.children[first_tip]) == 1
    @test isempty(tree_topology_audit(prefix).duplicate_geometric_child_pairs)
    before_reused_path = tree_snapshot(prefix)
    @test !VascularTreeSim._add_branch_path!(prefix, prefix.root_vertex,
        [SVector(1.0, 0.0, 0.0), SVector(1.0, 1.0, 0.0)];
        max_segment_length_cm=1.0)
    @test tree_snapshot(prefix) == before_reused_path

    # A route that nearly retraces its incoming vessel is not a new branch.
    # Unlike an exact existing prefix, it cannot be merged without inventing an
    # unmodelled anastomosis, so finite-radius clearance rejects it transactionally.
    retrace_anchor = VascularTreeSim.GrowthAnchor(
        first_tip, 0, prefix.vertices[first_tip])
    before_retrace = tree_snapshot(prefix)
    @test !VascularTreeSim._add_branch_path!(prefix, retrace_anchor,
        [SVector(0.0, 0.001, 0.0)]; max_segment_length_cm=1.0)
    @test tree_snapshot(prefix) == before_retrace

    # Splitting close to a predicted terminal cannot turn that short retained
    # outlet into an implicit part of the new daughter's junction. There is no
    # downstream edge to which unresolved capsule separation can be delegated.
    swallowed_terminal = growth_tree_from_seed(
        "SwallowedTerminal", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.002)
    @test VascularTreeSim._add_branch_path!(
        swallowed_terminal, swallowed_terminal.root_vertex,
        [SVector(0.02, 0.0, 0.0)]; max_segment_length_cm=1.0)
    swallowed_anchor = VascularTreeSim.GrowthAnchor(
        0, 1, SVector(0.01, 0.0, 0.0))
    swallowed_path = [SVector(0.05, 0.0019, 0.0)]
    @test !VascularTreeSim._growth_direct_junction_is_resolved(
        swallowed_terminal, swallowed_anchor, only(swallowed_path), 1, 0.002)
    @test VascularTreeSim._growth_path_compact_collisions(
        swallowed_terminal, swallowed_anchor, swallowed_path) == [1]
    before_swallowed_terminal = tree_snapshot(swallowed_terminal)
    swallowed_rejection = Ref{Any}(nothing)
    @test !VascularTreeSim._add_branch_path!(
        swallowed_terminal, swallowed_anchor, swallowed_path;
        max_segment_length_cm=1.0,
        rejection_reason_ref=swallowed_rejection)
    @test swallowed_rejection[].reason == :compact_capsule_overlap
    @test tree_snapshot(swallowed_terminal) == before_swallowed_terminal

    # The local path-depth allowance may cover a complete short edge, but the
    # new terminal still has to emerge from the existing finite-radius lumen.
    buried_endpoint = growth_tree_from_seed(
        "BuriedEndpoint", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.002)
    @test VascularTreeSim._add_branch_path!(
        buried_endpoint, buried_endpoint.root_vertex,
        [SVector(0.05, 0.0, 0.0)]; max_segment_length_cm=1.0)
    buried_endpoint_anchor = VascularTreeSim.GrowthAnchor(
        buried_endpoint.segment_end[1], 0,
        buried_endpoint.vertices[buried_endpoint.segment_end[1]])
    buried_endpoint_path = [SVector(0.0498, 0.0002, 0.0)]
    @test VascularTreeSim._growth_path_compact_collisions(
        buried_endpoint, buried_endpoint_anchor,
        buried_endpoint_path) == [1]
    buried_endpoint_index = build_segment_index(
        buried_endpoint; cell_size=0.01)
    @test VascularTreeSim._growth_path_compact_collisions(
        buried_endpoint, buried_endpoint_anchor, buried_endpoint_path;
        segment_index=buried_endpoint_index) == [1]
    before_buried_endpoint = tree_snapshot(buried_endpoint)
    buried_endpoint_rejection = Ref{Any}(nothing)
    @test !VascularTreeSim._add_branch_path!(
        buried_endpoint, buried_endpoint_anchor, buried_endpoint_path;
        max_segment_length_cm=1.0,
        rejection_reason_ref=buried_endpoint_rejection)
    @test buried_endpoint_rejection[].reason == :compact_capsule_overlap
    @test tree_snapshot(buried_endpoint) == before_buried_endpoint

    # Production routes may contain several graph waypoints in one transaction.
    # The final edge still has to emerge from every earlier edge in that same
    # proposed polyline; otherwise the endpoint guard against the old tree alone
    # misses a folded terminal. These coordinates replay the lone v68 finding.
    same_proposal_burial = growth_tree_from_seed(
        "SameProposalBurial",
        SVector(-9.78138982, -1.29163210, 51.70620965);
        terminal_diameter_cm=0.003232992016497752)
    same_proposal_path = [
        SVector(-9.83138982, -1.29163210, 51.70620965),
        SVector(-9.82960092, -1.28984320, 51.70615499),
    ]
    same_proposal_violation = Ref{Any}(nothing)
    @test !VascularTreeSim._growth_path_has_self_clearance(
        same_proposal_burial.vertices[same_proposal_burial.root_vertex],
        same_proposal_path,
        0.5 * same_proposal_burial.terminal_diameter_cm;
        violation_ref=same_proposal_violation)
    @test same_proposal_violation[].kind == :buried_terminal_endpoint
    before_same_proposal_burial = tree_snapshot(same_proposal_burial)
    same_proposal_rejection = Ref{Any}(nothing)
    @test !VascularTreeSim._add_branch_path!(
        same_proposal_burial, same_proposal_burial.root_vertex,
        same_proposal_path;
        max_segment_length_cm=1.0,
        rejection_reason_ref=same_proposal_rejection)
    @test same_proposal_rejection[].reason == :path_self_overlap
    @test same_proposal_rejection[].self_clearance_violation.kind ==
        :buried_terminal_endpoint
    @test tree_snapshot(same_proposal_burial) ==
        before_same_proposal_burial

    self_crossing = growth_tree_from_seed(
        "SelfCrossingProposal", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.01)
    before_self_crossing = tree_snapshot(self_crossing)
    self_crossing_rejection = Ref{Any}(nothing)
    @test !VascularTreeSim._add_branch_path!(
        self_crossing, self_crossing.root_vertex,
        [SVector(1.0, 0.0, 0.0),
         SVector(1.0, 1.0, 0.0),
         SVector(0.0, 0.001, 0.0)];
        max_segment_length_cm=1.0,
        rejection_reason_ref=self_crossing_rejection)
    @test tree_snapshot(self_crossing) == before_self_crossing
    @test self_crossing_rejection[].reason == :path_self_overlap
    @test self_crossing_rejection[].self_clearance_violation.first_edge == 1
    @test self_crossing_rejection[].self_clearance_violation.second_edge > 2

    # A daughter attached inside supplied finite-radius anatomy must be able to
    # leave that lumen. The exemption is exactly the connected initial capsule
    # interval: crossing a fixed segment again after an extravascular gap is a
    # collision, even when both contacts occur within one proposed edge.
    fixed_exit = GrowthTree("FixedLumenExit",
        SVector{3,Float64}[
            SVector(0.0, 0.0, 0.0),
            SVector(1.0, 0.0, 0.0),
            SVector(1.0, 0.1, 0.0),
            SVector(0.0, 3.0, 0.0),
            SVector(1.0, 3.0, 0.0),
        ],
        Int[0, 1, 1, 3, 4],
        Int[0, 1, 2, 3, 4],
        Vector{Int}[Int[2, 3], Int[], Int[4], Int[5], Int[]],
        Int[1, 1, 3, 4],
        Int[2, 3, 4, 5],
        fill(0.4, 4),
        fill("fixed", 4),
        trues(4),
        ones(Int, 5),
        0.02,
        1,
        0.4)
    fixed_exit_anchor = VascularTreeSim.GrowthAnchor(
        2, 0, fixed_exit.vertices[2])
    exit_only = [SVector(1.0, 0.8, 0.0), SVector(1.0, 1.5, 0.0)]
    @test isempty(VascularTreeSim._growth_path_compact_collisions(
        fixed_exit, fixed_exit_anchor, exit_only))
    reentry = [SVector(1.0, 3.0, 0.0)]
    reentry_collisions = VascularTreeSim._growth_path_compact_collisions(
        fixed_exit, fixed_exit_anchor, reentry)
    @test 4 in reentry_collisions
    fixed_exit_index = build_segment_index(fixed_exit; cell_size=0.25)
    @test sort(VascularTreeSim._growth_path_compact_collisions(
        fixed_exit, fixed_exit_anchor, reentry;
        segment_index=fixed_exit_index)) == sort(reentry_collisions)
    fixed_exit_commit = deepcopy(fixed_exit)
    fixed_exit_commit_index = build_segment_index(
        fixed_exit_commit; cell_size=0.25)
    @test VascularTreeSim._add_branch_path!(
        fixed_exit_commit, fixed_exit_anchor, exit_only;
        max_segment_length_cm=1.0,
        segment_index=fixed_exit_commit_index)

    # Splitting supplied anatomy partitions one pre-existing capsule without
    # changing its physical union. A nearby fixed capsule may already overlap
    # it as part of the supplied scaffold; that fixed-fixed pair must not be
    # misreported as a growth-created collision. The grown daughter still has
    # to pass the exact connected-lumen exit checks against both capsules.
    supplied_overlap = GrowthTree("SuppliedOverlap",
        SVector{3,Float64}[
            SVector(-0.1, 0.0, 0.0),
            SVector(0.1, 0.0, 0.0),
            SVector(0.1, 0.001, 0.0),
        ],
        Int[0, 1, 1], Int[0, 1, 2],
        Vector{Int}[Int[2, 3], Int[], Int[]],
        Int[1, 1], Int[2, 3], fill(0.04, 2), fill("fixed", 2),
        trues(2), zeros(Int, 3), 0.002, 1, 0.04)
    supplied_anchor = VascularTreeSim.GrowthAnchor(
        0, 1, SVector(0.0, 0.0, 0.0))
    supplied_index = build_segment_index(supplied_overlap; cell_size=0.05)
    @test VascularTreeSim._add_branch_path!(
        supplied_overlap, supplied_anchor,
        [SVector(0.0, 0.0, 0.1)];
        max_segment_length_cm=1.0,
        segment_index=supplied_index)
    @test tree_topology_audit(supplied_overlap).valid

    # The external-entry limit is free space beyond the supplied lumen, not
    # centerline distance. A 3 mm centerline edge can therefore be legal when
    # 2.1 mm is occupied by the parent and daughter radii and only 0.9 mm is an
    # actual bridge to the route mask.
    thick_entry = GrowthTree("ThickExternalEntry",
        SVector{3,Float64}[
            SVector(-1.0, 0.0, 0.0),
            SVector(0.0, 0.0, 0.0),
            SVector(1.0, 0.0, 0.0),
        ],
        Int[0, 1, 2], Int[0, 1, 2],
        Vector{Int}[Int[2], Int[3], Int[]],
        Int[1, 2], Int[2, 3], fill(0.4, 2), fill("fixed", 2),
        trues(2), ones(Int, 3), 0.02, 1, 0.4)
    thick_anchor = VascularTreeSim.GrowthAnchor(
        2, 0, thick_entry.vertices[2])
    thick_target = SVector(0.0, 0.3, 0.0)
    thick_index = build_segment_index(thick_entry; cell_size=0.2)
    thick_excess_cm = VascularTreeSim._growth_xcat_exit_excess_length_cm(
        thick_entry, thick_anchor, thick_target, 0.01;
        segment_index=thick_index)
    @test norm(thick_target - thick_anchor.point) ≈ 0.3
    @test thick_excess_cm ≈ 0.09 atol=1e-9
    entry_grid = VascularTreeSim.PointCloudGrid(
        1.0, (0.0, 0.0, 0.0), (1, 1, 1), Dict{Int,Vector{Int}}())
    entry_domain = VoxelShellDomain(
        trues(1, 1, 1), SVector(-0.1, 0.21, -0.1),
        SVector(0.2, 0.2, 0.2), SVector(0.0, 0.31, 0.0),
        zeros(0, 3), zeros(0, 3), Matrix{Float64}[], Matrix{Float64}[],
        entry_grid, VascularTreeSim.PointCloudGrid[])
    @test VascularTreeSim._add_branch_path!(
        thick_entry, thick_anchor, [thick_target];
        domain=entry_domain,
        max_anchor_gap_cm=0.1,
        max_segment_length_cm=1.0,
        segment_index=thick_index)
    @test growth_domain_audit(
        thick_entry, entry_domain; max_xcat_entry_gap_cm=0.1).valid
    @test !growth_domain_audit(
        thick_entry, entry_domain; max_xcat_entry_gap_cm=0.08).valid

    # Murray enlargement must preserve that same connected exit semantics for
    # downstream pieces of the first grown polyline. The second grown segment
    # still overlaps the thick fixed parent, but the overlap is contiguous from
    # the shared junction and is not a vessel crossing.
    committed_exit = GrowthTree("CommittedFixedLumenExit",
        SVector{3,Float64}[
            SVector(0.0, 0.0, 0.0),
            SVector(0.04, 0.0, 0.0),
            SVector(0.02, 0.026, 0.0),
            SVector(0.04, 0.052, 0.0),
        ],
        Int[0, 1, 1, 3], Int[0, 1, 2, 3],
        Vector{Int}[Int[2, 3], Int[], Int[4], Int[]],
        Int[1, 1, 3], Int[2, 3, 4],
        Float64[0.1, 0.0025398416831491193, 0.0025398416831491193],
        ["fixed", "grown", "grown"], Bool[true, false, false],
        Int[1, 0, 1, 1], 0.002015873679831797, 1, 0.1)
    committed_radii_cm = 0.5 .* committed_exit.segment_diameter_cm
    @test VascularTreeSim._growth_committed_xcat_exit_overlap_is_local(
        committed_exit, 3, 1, committed_radii_cm)
    @test isempty(VascularTreeSim._growth_affected_compact_collisions(
        committed_exit, [3]))

    trimmed_route = VascularTreeSim._trim_growth_route_prefix(
        SVector(0.0, 0.0, 0.0),
        [SVector(-0.05, 0.0, 0.0), SVector(0.05, 0.0, 0.0)])
    @test trimmed_route == [SVector(0.05, 0.0, 0.0)]

    duplicate_children = growth_tree_from_seed(
        "DuplicateChildrenAudit", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.01)
    @test VascularTreeSim._add_branch_path!(
        duplicate_children, duplicate_children.root_vertex,
        [SVector(1.0, 0.0, 0.0)]; max_segment_length_cm=1.0)
    push!(duplicate_children.vertices, SVector(1.0, 0.0, 0.0))
    duplicate_vertex = length(duplicate_children.vertices)
    push!(duplicate_children.parent_vertex, duplicate_children.root_vertex)
    push!(duplicate_children.incoming_segment, 2)
    push!(duplicate_children.children, Int[])
    push!(duplicate_children.subtree_terminal_count, 1)
    push!(duplicate_children.segment_start, duplicate_children.root_vertex)
    push!(duplicate_children.segment_end, duplicate_vertex)
    push!(duplicate_children.segment_diameter_cm, 0.01)
    push!(duplicate_children.segment_label, "grown")
    push!(duplicate_children.is_xcat, false)
    push!(duplicate_children.children[duplicate_children.root_vertex],
        duplicate_vertex)
    duplicate_audit = tree_topology_audit(duplicate_children)
    @test !duplicate_audit.valid
    @test length(duplicate_audit.duplicate_geometric_child_pairs) == 1
    @test_throws ErrorException assert_tree_topology!(duplicate_children)

    fixed = growth_tree_from_seed("FixedCapacity", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.01)
    @test VascularTreeSim._add_branch_path!(fixed, fixed.root_vertex,
        [SVector(1.0, 0.0, 0.0)]; max_segment_length_cm=1.0)
    fixed.is_xcat[1] = true
    fixed.segment_diameter_cm[1] = 0.01
    fixed.root_diameter_cm = 0.01
    fixed_proposal = VascularTreeSim._find_growth_anchor(fixed, SVector(0.5, 0.2, 0.0))
    before_capacity_rejection = tree_snapshot(fixed)
    @test !VascularTreeSim._add_branch_path!(fixed, fixed_proposal,
        [SVector(0.5, 0.5, 0.0)]; max_segment_length_cm=1.0)
    @test tree_snapshot(fixed) == before_capacity_rejection
    @test fixed_segment_capacity_audit(fixed).valid

    fixed.subtree_terminal_count[fixed.segment_end[1]] = 2
    @test !fixed_segment_capacity_audit(fixed).valid
    @test_throws ErrorException assert_fixed_segment_capacity!(fixed)

    preserved = growth_tree_from_seed("FixedDiameterPreserved", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.01)
    @test VascularTreeSim._add_branch_path!(preserved, preserved.root_vertex,
        [SVector(1.0, 0.0, 0.0)]; max_segment_length_cm=1.0)
    preserved.is_xcat[1] = true
    preserved.segment_diameter_cm[1] = 0.03
    preserved.root_diameter_cm = 0.03
    preserved_anchor = VascularTreeSim._find_growth_anchor(
        preserved, SVector(0.5, 0.2, 0.0))
    @test VascularTreeSim._add_branch_path!(preserved, preserved_anchor,
        [SVector(0.5, 0.5, 0.0)]; max_segment_length_cm=1.0)
    @test all(==(0.03), preserved.segment_diameter_cm[preserved.is_xcat])
    VascularTreeSim._recompute_all_murray!(preserved; target_diameter_cm=0.01)
    @test all(==(0.03), preserved.segment_diameter_cm[preserved.is_xcat])
    prepare_streamed_terminal_subdivision!(preserved;
        target_diameter_cm=0.005,
        skip_xcat=true)
    @test all(==(0.03), preserved.segment_diameter_cm[preserved.is_xcat])
    @test fixed_segment_capacity_audit(preserved).valid
end

@testset "Spatial acceleration is exact" begin
    rng = MersenneTwister(20260709)
    point_matrix = 4.0 .* rand(rng, 250, 3) .- 2.0
    points = [SVector(point_matrix[i, 1], point_matrix[i, 2], point_matrix[i, 3])
              for i in axes(point_matrix, 1)]
    lo = ntuple(axis -> minimum(point_matrix[:, axis]) - 0.1, 3)
    hi = ntuple(axis -> maximum(point_matrix[:, axis]) + 0.1, 3)
    point_grid = VascularTreeSim._build_point_grid(point_matrix, lo, hi;
        max_extent_divisor=0.0)
    spatial_grid = VascularTreeSim.GraphSpatialGrid(points, point_grid)

    for _ in 1:40
        query = SVector{3,Float64}(8.0 .* rand(rng, 3) .- 4.0)
        radius = 2.0 * rand(rng)
        indexed = sort(VascularTreeSim._point_grid_radius_candidates(
            point_matrix, point_grid, query, radius))
        brute = findall(i -> norm(query - points[i]) <= radius + 1.0e-12,
            eachindex(points))
        @test indexed == brute
    end

    territory_sites = [-1.0 0.0 0.0; 1.0 0.0 0.0; 0.0 2.0 0.0]
    territory_grid = VascularTreeSim._build_point_grid(
        territory_sites, (-1.1, -0.1, -0.1), (1.1, 2.1, 0.1);
        max_extent_divisor=0.0)
    @test VascularTreeSim._demand_point_has_territory_clearance(
        SVector(-0.1, 0.0, 0.0), 1, territory_sites, territory_grid, 0.09)
    @test !VascularTreeSim._demand_point_has_territory_clearance(
        SVector(-0.1, 0.0, 0.0), 1, territory_sites, territory_grid, 0.11)
    @test !VascularTreeSim._demand_point_has_territory_clearance(
        SVector(0.2, 0.0, 0.0), 1, territory_sites, territory_grid, 0.001)
    projected_plane, projected_plane_distance =
        VascularTreeSim._project_demand_point_to_territory(
            SVector(0.0, 0.0, 0.0), 1,
            territory_sites, territory_grid, 0.1)
    @test projected_plane ≈ SVector(-0.1, 0.0, 0.0) atol=2e-9
    @test projected_plane_distance ≈ 0.1 atol=2e-9
    @test VascularTreeSim._demand_point_has_territory_clearance(
        projected_plane, 1, territory_sites, territory_grid, 0.1)

    corner_sites = [0.0 0.0 0.0; 2.0 0.0 0.0; 0.0 2.0 0.0]
    corner_grid = VascularTreeSim._build_point_grid(
        corner_sites, (-0.1, -0.1, -0.1), (2.1, 2.1, 0.1);
        max_extent_divisor=0.0)
    projected_corner, projected_corner_distance =
        VascularTreeSim._project_demand_point_to_territory(
            SVector(1.0, 1.0, 0.0), 1,
            corner_sites, corner_grid, 0.1)
    @test projected_corner ≈ SVector(0.9, 0.9, 0.0) atol=2e-9
    @test projected_corner_distance ≈ sqrt(0.02) atol=2e-9
    @test VascularTreeSim._demand_point_has_territory_clearance(
        projected_corner, 1, corner_sites, corner_grid, 0.1)

    near_parallel_sites = Matrix{Float64}(undef, 65, 3)
    near_parallel_sites[1, :] .= 0.0
    for index in 1:64
        angle = 2pi * (index - 1) / 64
        near_parallel_sites[index + 1, :] .=
            (2.0, 0.02 * cos(angle), 0.02 * sin(angle))
    end
    near_parallel_grid = VascularTreeSim._build_point_grid(
        near_parallel_sites, (-0.1, -0.1, -0.1), (2.1, 0.1, 0.1);
        max_extent_divisor=0.0)
    projected_parallel, projected_parallel_distance =
        VascularTreeSim._project_demand_point_to_territory(
            SVector(2.5, 0.4, -0.3), 1,
            near_parallel_sites, near_parallel_grid, 0.001)
    @test projected_parallel_distance > 0.0
    @test VascularTreeSim._demand_point_has_territory_clearance(
        projected_parallel, 1, near_parallel_sites, near_parallel_grid, 0.001)

    for _ in 1:100
        query = SVector{3,Float64}(8.0 .* rand(rng, 3) .- 4.0)
        indexed_id, indexed_distance = VascularTreeSim._nearest_graph_index(spatial_grid, query)
        brute_distances = [norm(query - point) for point in points]
        brute_id = argmin(brute_distances)
        @test indexed_id == brute_id
        @test indexed_distance ≈ brute_distances[brute_id] atol=1e-12
    end

    for point_id in rand(rng, 1:length(points), 20)
        indexed = VascularTreeSim._sample_k_nearest_grid(points, point_grid, point_id, 9)
        brute = VascularTreeSim._sample_k_nearest(points, point_id, 9)
        @test last.(indexed) == last.(brute)
        @test first.(indexed) ≈ first.(brute) atol=1e-12
    end

    chain = growth_tree_from_seed("IndexedChain", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.01)
    path = SVector{3,Float64}[]
    position = SVector(0.0, 0.0, 0.0)
    for _ in 1:100
        direction = SVector{3,Float64}(randn(rng, 3))
        position += 0.05 * direction / norm(direction)
        push!(path, position)
    end
    @test VascularTreeSim._add_branch_path!(chain, chain.root_vertex, path;
        max_segment_length_cm=1.0,
        enforce_compact_clearance=false)
    segment_grid = build_segment_index(chain; cell_size=0.08)
    for _ in 1:100
        query = SVector{3,Float64}(4.0 .* rand(rng, 3) .- 2.0)
        _, _, brute_projection, brute_distance =
            VascularTreeSim._nearest_tree_segment_projection(chain, query)
        _, _, indexed_projection, indexed_distance =
            VascularTreeSim._indexed_nearest_segment_projection(segment_grid, query)
        @test indexed_distance ≈ brute_distance atol=1e-12
        @test indexed_projection ≈ brute_projection atol=1e-12
    end

    mask = trues(24, 24, 24)
    origin = SVector(-2.4, -2.4, -2.4)
    spacing = SVector(0.2, 0.2, 0.2)
    empty_grid = VascularTreeSim.PointCloudGrid(1.0, (0.0, 0.0, 0.0), (1, 1, 1), Dict{Int,Vector{Int}}())
    domain = VoxelShellDomain(mask, origin, spacing, SVector(0.0, 0.0, 0.0),
        zeros(0, 3), zeros(0, 3), Matrix{Float64}[], Matrix{Float64}[],
        empty_grid, VascularTreeSim.PointCloudGrid[])
    graph = build_domain_graph(point_matrix, domain; k=7)
    for vertex in eachindex(graph.points)
        @test length(graph.neighbors[vertex]) == length(unique(graph.neighbors[vertex]))
        for neighbor in graph.neighbors[vertex]
            @test vertex in graph.neighbors[neighbor]
        end
    end
    @test_throws ErrorException VascularTreeSim._shortest_path(graph, 1, 2;
        turn_penalty=0.1)
    workspace = VascularTreeSim.RouteWorkspace(length(graph.points))
    @test_throws ErrorException VascularTreeSim._shortest_path_astar!(workspace, graph, 1, 2;
        turn_penalty=0.1)
    diamond = VascularTreeSim.DomainGraph(
        [SVector(0.0, 0.0, 0.0), SVector(1.0, 1.0, 0.0),
         SVector(1.0, -1.0, 0.0), SVector(2.0, 0.0, 0.0)],
        [[2, 3], [1, 4], [1, 4], [2, 3]],
        [[sqrt(2.0), sqrt(2.0)], [sqrt(2.0), sqrt(2.0)],
         [sqrt(2.0), sqrt(2.0)], [sqrt(2.0), sqrt(2.0)]])
    diamond_workspace = VascularTreeSim.RouteWorkspace(length(diamond.points))
    @test VascularTreeSim._shortest_path_astar!(
        diamond_workspace, diamond, 1, 4;
        forbidden_nodes=Set([2])) == [1, 3, 4]
    forbidden_top_edge = Set{UInt64}((
        VascularTreeSim._route_undirected_edge_key(1, 2),))
    @test VascularTreeSim._shortest_path_astar!(
        diamond_workspace, diamond, 1, 4;
        forbidden_edges=forbidden_top_edge) == [1, 3, 4]

    decrease_key_graph = VascularTreeSim.DomainGraph(
        [SVector(0.0, 0.0, 0.0), SVector(1.0, 0.0, 0.0),
         SVector(0.5, 0.0, 0.0), SVector(2.0, 0.0, 0.0),
         SVector(3.0, 0.0, 0.0)],
        [[2, 3], [4], [2, 4], [5], Int[]],
        [[10.0, 1.0], [1.0], [0.5, 10.0], [1.0], Float64[]])
    decrease_key_workspace = VascularTreeSim.RouteWorkspace(
        length(decrease_key_graph.points))
    @test VascularTreeSim._shortest_path_astar!(
        decrease_key_workspace, decrease_key_graph, 1, 5) == [1, 3, 2, 4, 5]
    @test VascularTreeSim._shortest_path_astar!(
        decrease_key_workspace, decrease_key_graph, 1, 4) == [1, 3, 2, 4]

    connector_graph = VascularTreeSim.DomainGraph(
        [SVector(0.0, 0.0, 0.0), SVector(0.0, 1.0, 0.0),
         SVector(1.0, 1.0, 0.0)],
        [[3], [3], Int[]],
        [[10.0], [1.0], Float64[]])
    connector_workspace = VascularTreeSim.RouteWorkspace(
        length(connector_graph.points))
    @test VascularTreeSim._shortest_path_astar_candidates!(
        connector_workspace, connector_graph,
        [1, 2], [0.0, 0.2], [3], [0.0], connector_graph.points[3]) == [2, 3]

    goal_connector_graph = VascularTreeSim.DomainGraph(
        [SVector(0.0, 0.0, 0.0), SVector(9.0, 0.0, 0.0),
         SVector(5.0, 0.0, 0.0)],
        [[2, 3], Int[], Int[]],
        [[100.0, 5.0], Float64[], Float64[]])
    goal_connector_workspace = VascularTreeSim.RouteWorkspace(
        length(goal_connector_graph.points))
    @test VascularTreeSim._shortest_path_astar_candidates!(
        goal_connector_workspace, goal_connector_graph,
        [1], [0.0], [2, 3], [1.0, 5.0], SVector(10.0, 0.0, 0.0)) == [1, 3]

    obstacle_tree = growth_tree_from_seed(
        "LazyCompactObstacle", SVector(-0.5, 0.5, 0.0);
        terminal_diameter_cm=0.1)
    @test VascularTreeSim._add_branch_path!(
        obstacle_tree, obstacle_tree.root_vertex,
        [SVector(0.5, 0.5, 0.0)];
        max_segment_length_cm=1.0,
        enforce_compact_clearance=false)
    obstacle_index = build_segment_index(obstacle_tree; cell_size=0.2)
    obstacle_radii_cm = 0.5 .* obstacle_tree.segment_diameter_cm
    collision_state = VascularTreeSim.GrowthCollisionState(obstacle_tree)
    @test collision_state.obstacle_radii_cm == obstacle_radii_cm
    @test collision_state.maximum_obstacle_radius_cm == maximum(obstacle_radii_cm)
    default_collisions = VascularTreeSim._growth_path_compact_collisions(
        obstacle_tree,
        VascularTreeSim.GrowthAnchor(obstacle_tree.root_vertex, 0,
            obstacle_tree.vertices[obstacle_tree.root_vertex]),
        [SVector(0.0, 1.0, 0.0)];
        segment_index=obstacle_index)
    cached_collisions = VascularTreeSim._growth_path_compact_collisions(
        obstacle_tree,
        VascularTreeSim.GrowthAnchor(obstacle_tree.root_vertex, 0,
            obstacle_tree.vertices[obstacle_tree.root_vertex]),
        [SVector(0.0, 1.0, 0.0)];
        segment_index=obstacle_index,
        obstacle_radii_cm=collision_state.obstacle_radii_cm,
        maximum_obstacle_radius_cm=collision_state.maximum_obstacle_radius_cm,
        maximum_xcat_radius_cm=collision_state.maximum_xcat_radius_cm,
        obstacle_radii_validated=true)
    @test cached_collisions == default_collisions
    lazy_workspace = VascularTreeSim.RouteWorkspace(length(diamond.points))
    routing_cache = VascularTreeSim.GrowthRoutingCache()
    @test VascularTreeSim._growth_shortest_path_astar_lazy_compact!(
        lazy_workspace, diamond, [1], 4, obstacle_tree, obstacle_index,
        0.05, obstacle_radii_cm, maximum(obstacle_radii_cm);
        routing_cache=routing_cache) == [1, 3, 4]
    @test !isempty(routing_cache.blocked_edges)
    first_astar_calls = routing_cache.astar_calls
    first_blocked = routing_cache.newly_blocked_edges
    first_reroutes = routing_cache.reroutes
    @test VascularTreeSim._growth_shortest_path_astar_lazy_compact!(
        lazy_workspace, diamond, [1], 4, obstacle_tree, obstacle_index,
        0.05, obstacle_radii_cm, maximum(obstacle_radii_cm);
        routing_cache=routing_cache) == [1, 3, 4]
    @test routing_cache.astar_calls == first_astar_calls + 1
    @test routing_cache.newly_blocked_edges == first_blocked
    @test routing_cache.reroutes == first_reroutes

    @test VascularTreeSim._distance_segment_segment_cm(
        SVector(0.0, 0.0, 0.0), SVector(1.0, 0.0, 0.0),
        SVector(0.5, -1.0, 0.0), SVector(0.5, 1.0, 0.0)) ≈ 0.0 atol=1e-12
    @test VascularTreeSim._distance_segment_segment_cm(
        SVector(0.0, 0.0, 0.0), SVector(1.0, 0.0, 0.0),
        SVector(0.0, 1.0, 0.0), SVector(1.0, 1.0, 0.0)) ≈ 1.0 atol=1e-12
    collision_segments = [(SVector(0.0, 0.0, 0.0),
                           SVector(1.0, 0.0, 0.0), 0.05)]
    @test VascularTreeSim._demand_path_has_clearance(
        SVector(0.0, 0.0, 0.0), [SVector(0.0, 1.0, 0.0)],
        collision_segments, 0.05)
    @test !VascularTreeSim._demand_path_has_clearance(
        SVector(0.5, -1.0, 0.0), [SVector(0.5, 1.0, 0.0)],
        collision_segments, 0.05)

    voxel_mask = trues(3, 3, 3)
    voxel_domain = VoxelShellDomain(voxel_mask, SVector(0.0, 0.0, 0.0),
        SVector(1.0, 1.0, 1.0), SVector(1.5, 1.5, 1.5),
        zeros(0, 3), zeros(0, 3), Matrix{Float64}[], Matrix{Float64}[],
        empty_grid, VascularTreeSim.PointCloudGrid[])
    voxel_points = coverage_target_points_blockwise(voxel_domain; block_size=1)
    voxel_graph = build_domain_graph(voxel_points, voxel_domain; k=26)
    center = findfirst(==(SVector(1.5, 1.5, 1.5)), voxel_graph.points)
    @test center !== nothing
    @test length(voxel_graph.neighbors[center]) == 26
    @test length(voxel_graph.neighbors[1]) == 7
    @test all(norm(voxel_graph.points[j] - voxel_graph.points[i]) <= sqrt(3.0) + 1e-12
        for i in eachindex(voxel_graph.points) for j in voxel_graph.neighbors[i])
    offsets = Set(voxel_graph.points[j] - voxel_graph.points[center]
        for j in voxel_graph.neighbors[center])
    @test offsets == Set(SVector(Float64(dx), Float64(dy), Float64(dz))
        for dz in -1:1 for dy in -1:1 for dx in -1:1
        if !(dx == 0 && dy == 0 && dz == 0))

    corner_touch_mask = falses(2, 2, 1)
    corner_touch_mask[1, 1, 1] = true
    corner_touch_mask[2, 2, 1] = true
    corner_touch_domain = VoxelShellDomain(corner_touch_mask, SVector(0.0, 0.0, 0.0),
        SVector(1.0, 1.0, 1.0), SVector(1.0, 1.0, 0.5),
        zeros(0, 3), zeros(0, 3), Matrix{Float64}[], Matrix{Float64}[],
        empty_grid, VascularTreeSim.PointCloudGrid[])
    corner_touch_points = coverage_target_points_blockwise(corner_touch_domain; block_size=1)
    corner_touch_graph = build_domain_graph(corner_touch_points, corner_touch_domain; k=26)
    @test all(isempty, corner_touch_graph.neighbors)
end

@testset "Piecewise Murray diameter law" begin
    terminal_cm = 0.02       # 200 um routed-growth terminal
    transition_cm = 0.02     # conduit law starts above routed terminal
    femoral_cm = 0.78        # 7.8 mm diameter-scale example

    @test murray_terminal_capacity(transition_cm, terminal_cm;
        gamma=3.0,
        proximal_gamma=2.0,
        transition_diameter_cm=transition_cm) ≈ 1.0
    @test murray_terminal_capacity(femoral_cm, terminal_cm;
        gamma=3.0,
        proximal_gamma=2.0,
        transition_diameter_cm=transition_cm) ≈ (femoral_cm / transition_cm)^2
    cap = murray_terminal_capacity(femoral_cm, terminal_cm;
        gamma=3.0,
        proximal_gamma=2.0,
        transition_diameter_cm=transition_cm)
    @test murray_diameter_from_terminals(cap, terminal_cm;
        gamma=3.0,
        proximal_gamma=2.0,
        transition_diameter_cm=transition_cm) ≈ femoral_cm

    tree = growth_tree_from_seed("Piecewise", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=terminal_cm)
    @test VascularTreeSim._add_branch_path!(tree, tree.root_vertex,
        [SVector(0.10, 0.0, 0.0)];
        gamma=3.0,
        proximal_gamma=2.0,
        transition_diameter_cm=transition_cm,
        max_segment_length_cm=0.1)
    trunk_tip = tree.segment_end[1]
    for y in (0.10, -0.10, 0.20)
        @test VascularTreeSim._add_branch_path!(tree, trunk_tip,
            [SVector(0.10, y, 0.0)];
            gamma=3.0,
            proximal_gamma=2.0,
            transition_diameter_cm=transition_cm,
            max_segment_length_cm=0.1,
            enforce_compact_clearance=false)
    end
    @test length(VascularTreeSim._branch_terminals(tree)) == 4
    @test tree.subtree_terminal_count[tree.segment_end[1]] == 4
    @test tree.segment_diameter_cm[1] ≈ terminal_cm * sqrt(4)

    tree.segment_diameter_cm[1] = 1.0
    VascularTreeSim._recompute_all_murray!(tree;
        target_diameter_cm=terminal_cm,
        gamma=3.0,
        proximal_gamma=2.0,
        transition_diameter_cm=transition_cm)
    @test tree.segment_diameter_cm[1] ≈ terminal_cm * sqrt(4)
end

@testset "XCAT-grown junction reconciliation preserves Murray diameters" begin
    terminal_cm = 0.01
    gamma = 3.0
    grown_parent_d = murray_diameter_from_terminals(2, terminal_cm; gamma=gamma)
    tree = GrowthTree("JunctionUnit",
        SVector{3,Float64}[
            SVector(0.0, 0.0, 0.0),
            SVector(0.1, 0.0, 0.0),
            SVector(0.2, 0.0, 0.0),
            SVector(0.1, 0.1, 0.0),
            SVector(0.2, 0.1, 0.0),
            SVector(0.1, 0.2, 0.0),
        ],
        Int[0, 1, 2, 2, 4, 4],
        Int[0, 1, 2, 3, 4, 5],
        Vector{Int}[Int[2], Int[3, 4], Int[], Int[5, 6], Int[], Int[]],
        Int[1, 2, 2, 4, 4],
        Int[2, 3, 4, 5, 6],
        [0.20, 0.05, grown_parent_d, terminal_cm, terminal_cm],
        ["xcat_in", "xcat_out", "grown", "grown", "grown"],
        Bool[true, true, false, false, false],
        Int[3, 3, 1, 2, 1, 1],
        terminal_cm,
        1,
        0.20)

    old_residual_junction_d = (0.20^gamma - 0.05^gamma)^(1.0 / gamma)
    @test old_residual_junction_d > 10.0 * grown_parent_d

    smooth_junction_taper!(tree; gamma=gamma)
    @test tree.subtree_terminal_count == Int[3, 3, 1, 2, 1, 1]
    @test tree.segment_diameter_cm[1] ≈ 0.20
    @test tree.segment_diameter_cm[2] ≈ 0.05
    @test tree.segment_diameter_cm[3] ≈ grown_parent_d
    @test tree.segment_diameter_cm[4] ≈ terminal_cm
    @test tree.segment_diameter_cm[5] ≈ terminal_cm
end

@testset "XCAT root capacity diameter rule is explicit" begin
    root = XCATCenterline("root",
        [SVector(0.0, 0.0, 0.0), SVector(1.0, 0.0, 0.0), SVector(2.0, 0.0, 0.0)],
        [1.0, 2.0, 5.0],
        :u)
    xcat_tree = XCATCenterlineTree("CapacityUnit",
        Dict("root" => root),
        "root",
        XCATTreeConnection[])

    proximal = growth_tree_from_xcat("CapacityUnit", xcat_tree; terminal_diameter_cm=0.01)
    @test proximal.root_diameter_cm ≈ 0.3

    legacy = growth_tree_from_xcat("CapacityUnit", xcat_tree;
        terminal_diameter_cm=0.01,
        root_capacity_diameter_mode=:maximum_xcat_segment)
    @test legacy.root_diameter_cm ≈ 0.7

    explicit = growth_tree_from_xcat("CapacityUnit", xcat_tree;
        terminal_diameter_cm=0.01,
        root_diameter_cm=0.42)
    @test explicit.root_diameter_cm ≈ 0.42

    @test_throws ErrorException growth_tree_from_xcat("CapacityUnit", xcat_tree;
        terminal_diameter_cm=0.01,
        root_capacity_diameter_mode=:unsupported)
    @test_throws ErrorException growth_tree_from_xcat("CapacityUnit", xcat_tree;
        terminal_diameter_cm=0.01,
        root_diameter_cm=-0.1)
end

@testset "Murray-grounded terminal subdivision angle" begin
    angle = murray_symmetric_branch_half_angle(gamma=3.0)
    @test angle ≈ acos(2.0^(-1.0 / 3.0))
    @test_throws ErrorException murray_symmetric_branch_half_angle(gamma=1.9)
    @test murray_binary_subdivision_levels(0.02, 0.01; gamma=3.0) == 3

    function one_terminal_tree(name)
        tree = growth_tree_from_seed(name, SVector(0.0, 0.0, 0.0);
            terminal_diameter_cm=0.08)
        @test VascularTreeSim._add_branch_path!(tree, tree.root_vertex,
            [SVector(0.1, 0.0, 0.0)];
            max_segment_length_cm=0.1)
        return tree, tree.segment_end[1]
    end

    grounded, tip = one_terminal_tree("AngleUnit")
    subdivide_terminals!(grounded;
        target_diameter_cm=0.04,
        gamma=3.0,
        max_ld_ratio=0.0)
    parent_dir = LinearAlgebra.normalize(
        grounded.vertices[tip] - grounded.vertices[grounded.parent_vertex[tip]])
    @test length(grounded.children[tip]) == 2
    for child in grounded.children[tip]
        child_dir = LinearAlgebra.normalize(grounded.vertices[child] - grounded.vertices[tip])
        observed = acos(clamp(dot(parent_dir, child_dir), -1.0, 1.0))
        @test observed ≈ angle atol=1e-12
    end

    repeated, _ = one_terminal_tree("AngleUnit")
    subdivide_terminals!(repeated;
        target_diameter_cm=0.04,
        gamma=3.0,
        max_ld_ratio=0.0)
    @test grounded.vertices == repeated.vertices

    explicit, explicit_tip = one_terminal_tree("ExplicitAngleUnit")
    subdivide_terminals!(explicit;
        target_diameter_cm=0.04,
        gamma=3.0,
        branch_half_angle=0.4,
        max_ld_ratio=0.0)
    explicit_parent_dir = LinearAlgebra.normalize(
        explicit.vertices[explicit_tip] - explicit.vertices[explicit.parent_vertex[explicit_tip]])
    child_dir = LinearAlgebra.normalize(
        explicit.vertices[first(explicit.children[explicit_tip])] - explicit.vertices[explicit_tip])
    @test acos(clamp(dot(explicit_parent_dir, child_dir), -1.0, 1.0)) ≈ 0.4 atol=1e-12

    invalid_attempts, _ = one_terminal_tree("InvalidSubdivisionAttempts")
    @test_throws ErrorException subdivide_terminals!(invalid_attempts;
        target_diameter_cm=0.08,
        clip_orientation_attempts=0)

    boundary_mask = trues(20, 20, 20)
    boundary_grid = VascularTreeSim.PointCloudGrid(
        1.0, (0.0, 0.0, 0.0), (1, 1, 1), Dict{Int, Vector{Int}}())
    boundary_domain = VoxelShellDomain(
        boundary_mask, SVector(0.0, 0.0, 0.0), SVector(0.1, 0.1, 0.1),
        SVector(1.0, 1.0, 1.0), zeros(0, 3), zeros(0, 3),
        Matrix{Float64}[], Matrix{Float64}[],
        boundary_grid, VascularTreeSim.PointCloudGrid[])
    boundary_chunk = VascularTreeSim._build_streamed_subdivision_chunk(
        SVector(0.01, 1.0, 1.0), SVector(-1.0, 0.0, 0.0),
        0.0008 * cbrt(16.0);
        target_diameter_cm=0.0008,
        gamma=3.0,
        ld_ratio=28.88,
        clip_orientation_attempts=8,
        domain=boundary_domain,
        rng=MersenneTwister(1))
    @test boundary_chunk.counts[1] == 16
    @test boundary_chunk.clipped == 0
    @test boundary_chunk.steered > 0
    @test all(node -> VascularTreeSim._edge_stays_in_domain(
        boundary_domain,
        boundary_chunk.positions[boundary_chunk.parent[node]],
        boundary_chunk.positions[node]), 2:length(boundary_chunk.positions))
end

@testset "Subdivision can skip fixed XCAT-only terminals" begin
    function one_segment_xcat_tree()
        tree = growth_tree_from_seed("XcatOnly", SVector(0.0, 0.0, 0.0);
            terminal_diameter_cm=0.02)
        @test VascularTreeSim._add_branch_path!(tree, tree.root_vertex,
            [SVector(0.1, 0.0, 0.0)];
            max_segment_length_cm=0.1)
        tree.is_xcat[1] = true
        tree.root_diameter_cm = tree.segment_diameter_cm[1]
        return tree
    end

    skipped = one_segment_xcat_tree()
    n_vertices = length(skipped.vertices)
    subdivide_terminals!(skipped;
        target_diameter_cm=0.01,
        skip_xcat=true)
    @test length(skipped.vertices) == n_vertices
    @test length(VascularTreeSim._branch_terminals(skipped)) == 1

    defaulted = one_segment_xcat_tree()
    subdivide_terminals!(defaulted; target_diameter_cm=0.01)
    @test length(defaulted.vertices) > n_vertices
end

@testset "Streamed subdivision arterial CSV is flow-ready" begin
    tree = growth_tree_from_seed("StreamUnit", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.02)
    @test VascularTreeSim._add_branch_path!(tree, tree.root_vertex,
        [SVector(0.1, 0.0, 0.0)];
        max_segment_length_cm=0.1)
    no_op_plan = prepare_streamed_terminal_subdivision!(tree;
        target_diameter_cm=tree.terminal_diameter_cm)
    @test no_op_plan.mode == :none
    @test no_op_plan.generated_segments == 0
    @test no_op_plan.leaf_terminals == 1
    @test no_op_plan.terminals == [tree.segment_end[1]]
    @test no_op_plan.terminal_counts[tree.segment_end[1]] == 1
    @test_throws ErrorException prepare_streamed_terminal_subdivision!(tree;
        target_diameter_cm=tree.terminal_diameter_cm,
        target_points_cm=[0.1 0.0 0.0; 0.2 0.0 0.0])
    @test_throws ErrorException prepare_streamed_terminal_subdivision!(tree;
        target_diameter_cm=0.02,
        clip_orientation_attempts=0)

    plan = prepare_streamed_terminal_subdivision!(tree;
        target_diameter_cm=0.01,
        skip_xcat=false)
    @test plan.generated_segments == 14
    @test plan.leaf_terminals == 8

    outdir = mktempdir()
    csv = joinpath(outdir, "streamed_arterial.csv")
    stats = write_streamed_subdivided_arterial_csv(csv, "StreamUnit", tree,
        [tree], [0], [plan];
        target_diameter_cm=0.01,
        max_ld_ratio=25.0,
        skip_xcat=false,
        chunk_rows=0)
    rows = split(chomp(read(csv, String)), '\n')
    @test stats.rows == length(rows) - 1
    @test stats.logical_generated_segments == 14
    @test occursin("subdivided", read(csv, String))

    ids = Int[]
    parents = Int[]
    diameters = Float64[]
    for row in rows[2:end]
        cells = split(row, ',')
        push!(ids, parse(Int, cells[2]))
        push!(parents, parse(Int, cells[3]))
        push!(diameters, parse(Float64, cells[14]))
    end
    @test ids == collect(1:length(ids))
    @test all(parent == 0 || parent < id for (parent, id) in zip(parents, ids))
    @test minimum(diameters) ≈ 100.0 atol=1e-6

    csv_escape_tree = growth_tree_from_seed(
        "CsvEscape", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.02)
    @test VascularTreeSim._add_branch_path!(
        csv_escape_tree, csv_escape_tree.root_vertex,
        [SVector(0.1, 0.0, 0.0)]; max_segment_length_cm=0.1)
    csv_escape_tree.segment_label[1] = "label,\"quoted\""
    escaped_csv = joinpath(outdir, "escaped.csv")
    write_arterial_growth_csv(
        escaped_csv, "branch,\"quoted\"", csv_escape_tree)
    escaped_row = readlines(escaped_csv)[2]
    @test startswith(escaped_row, "\"branch,\"\"quoted\"\"\",")
    @test endswith(escaped_row, ",\"label,\"\"quoted\"\"\"")
    escaped_buffer = IOBuffer()
    VascularTreeSim._write_csv_segment_row(
        escaped_buffer, "branch,\"quoted\"", 1, 0,
        SVector(0.0, 0.0, 0.0), SVector(0.1, 0.0, 0.0),
        0.02, "label,\"quoted\"")
    escaped_streamed_row = String(take!(escaped_buffer))
    @test startswith(escaped_streamed_row, "\"branch,\"\"quoted\"\"\",")
    @test endswith(chomp(escaped_streamed_row),
        ",\"label,\"\"quoted\"\"\"")

    reordered = growth_tree_from_seed("ReorderedStream", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.01)
    @test VascularTreeSim._add_branch_path!(reordered, reordered.root_vertex,
        [SVector(1.0, 0.0, 0.0), SVector(2.0, 0.0, 0.0)];
        max_segment_length_cm=1.0)
    VascularTreeSim._split_segment!(reordered, 1, SVector(0.5, 0.0, 0.0))
    @test VascularTreeSim._segment_parent_ids(reordered)[2] == 3
    reordered_plan = prepare_streamed_terminal_subdivision!(reordered;
        target_diameter_cm=0.01)
    reordered_csv = joinpath(outdir, "reordered_arterial.csv")
    write_streamed_subdivided_arterial_csv(
        reordered_csv, "ReorderedStream", reordered,
        [reordered], [0], [reordered_plan];
        target_diameter_cm=0.01,
        chunk_rows=0)
    reordered_rows = split(chomp(read(reordered_csv, String)), '\n')[2:end]
    reordered_parents = [parse(Int, split(row, ',')[3]) for row in reordered_rows]
    @test count(==(0), reordered_parents) == 1
    @test all(parent == 0 || parent < id
        for (id, parent) in enumerate(reordered_parents))

    demand_tree = growth_tree_from_seed("DemandStream", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.02)
    @test VascularTreeSim._add_branch_path!(demand_tree, demand_tree.root_vertex,
        [SVector(0.1, 0.1, 0.1)]; max_segment_length_cm=1.0)
    demand_targets = [
        0.20 0.10 0.10
        0.10 0.20 0.10
        0.10 0.10 0.20
        0.20 0.20 0.10
        0.20 0.10 0.20
    ]
    demand_plan = prepare_streamed_terminal_subdivision!(demand_tree;
        target_diameter_cm=0.01,
        target_points_cm=demand_targets)
    @test demand_plan.mode == :demand_conditioned
    @test demand_plan.leaf_terminals == 5
    @test demand_plan.group_counts == [5]
    @test demand_plan.terminal_capacities == [8]
    @test demand_plan.capacity_spare == 3
    @test demand_plan.capacity_reassigned_targets == 0
    @test demand_plan.generated_segments == 8
    @test demand_plan.compact_obstacle_radii_cm == [0.01]
    @test demand_tree.segment_diameter_cm[1] ≈ 0.01 * cbrt(5.0)
    @test 0.5 * demand_tree.segment_diameter_cm[1] <
        demand_plan.compact_obstacle_radii_cm[1]
    demand_csv = joinpath(outdir, "demand_arterial.csv")
    demand_stats = write_streamed_subdivided_arterial_csv(
        demand_csv, "DemandStream", demand_tree,
        [demand_tree], [0], [demand_plan];
        target_diameter_cm=0.01,
        chunk_rows=0)
    @test demand_stats.logical_generated_segments == 8
    demand_rows = split(chomp(read(demand_csv, String)), '\n')[2:end]
    demand_parents = [parse(Int, split(row, ',')[3]) for row in demand_rows]
    @test count(==(0), demand_parents) == 1
    @test all(parent == 0 || parent < id
        for (id, parent) in enumerate(demand_parents))

    enlarged_demand_tree = deepcopy(demand_tree)
    enlarged_demand_tree.segment_diameter_cm .*= 2.0
    @test_throws ErrorException write_streamed_subdivided_arterial_csv(
        joinpath(outdir, "enlarged_demand_arterial.csv"), "DemandStream",
        enlarged_demand_tree, [enlarged_demand_tree], [0], [demand_plan];
        target_diameter_cm=0.01,
        chunk_rows=0)

    fixed_replay_tree = growth_tree_from_seed(
        "FixedDemandReplay", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.02)
    @test VascularTreeSim._add_branch_path!(
        fixed_replay_tree, fixed_replay_tree.root_vertex,
        [SVector(0.1, 0.1, 0.1)]; max_segment_length_cm=1.0)
    fixed_replay_tree.is_xcat[1] = true
    fixed_replay_tree.root_diameter_cm = fixed_replay_tree.segment_diameter_cm[1]
    fixed_replay_plan = prepare_streamed_terminal_subdivision!(
        fixed_replay_tree;
        target_diameter_cm=0.01,
        target_points_cm=demand_targets)
    @test fixed_replay_tree.segment_diameter_cm[1] == 0.02
    fixed_replay_tree.segment_diameter_cm[1] *= 0.999
    @test_throws ErrorException write_streamed_subdivided_arterial_csv(
        joinpath(outdir, "changed_fixed_replay_arterial.csv"), "FixedDemandReplay",
        fixed_replay_tree, [fixed_replay_tree], [0], [fixed_replay_plan];
        target_diameter_cm=0.01,
        chunk_rows=0)

    infeasible_tree = growth_tree_from_seed(
        "DemandCapacityGuard", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.01 * cbrt(5.0))
    @test VascularTreeSim._add_branch_path!(
        infeasible_tree, infeasible_tree.root_vertex,
        [SVector(0.1, 0.1, 0.1)]; max_segment_length_cm=1.0)
    infeasible_before = (
        diameters=copy(infeasible_tree.segment_diameter_cm),
        counts=copy(infeasible_tree.subtree_terminal_count),
        terminal_diameter=infeasible_tree.terminal_diameter_cm,
    )
    infeasible_targets = hcat(
        Float64.(1:6) ./ 100.0,
        fill(0.2, 6),
        fill(0.1, 6))
    @test_throws ErrorException prepare_streamed_terminal_subdivision!(
        infeasible_tree;
        target_diameter_cm=0.01,
        target_points_cm=infeasible_targets)
    @test (
        diameters=infeasible_tree.segment_diameter_cm,
        counts=infeasible_tree.subtree_terminal_count,
        terminal_diameter=infeasible_tree.terminal_diameter_cm,
    ) == infeasible_before

    bend_mask = falses(3, 3, 1)
    for index in ((1, 2, 1), (1, 1, 1), (2, 2, 1), (3, 2, 1), (3, 3, 1))
        bend_mask[index...] = true
    end
    bend_origin = SVector(0.0, 0.0, 0.0)
    bend_spacing = SVector(1.0, 1.0, 1.0)
    bend_surface_points = reshape([0.0, 0.0, 0.0], 1, 3)
    bend_surface_normals = reshape([1.0, 0.0, 0.0], 1, 3)
    bend_surface_grid = VascularTreeSim._build_point_grid(
        bend_surface_points, (-1.0, -1.0, -1.0), (4.0, 4.0, 2.0))
    bend_domain = VoxelShellDomain(
        bend_mask, bend_origin, bend_spacing, SVector(1.5, 1.5, 0.5),
        bend_surface_points, bend_surface_normals,
        Matrix{Float64}[], Matrix{Float64}[],
        bend_surface_grid, VascularTreeSim.PointCloudGrid[])
    bend_graph = build_domain_graph(voxel_mask_points(bend_domain), bend_domain; k=26)
    @test bend_graph.voxel_index_map !== nothing
    bend_targets = [
        0.5 0.5 0.5
        2.5 2.5 0.5
    ]
    bend_chunk = VascularTreeSim._build_demand_conditioned_subdivision_chunk(
        SVector(0.5, 1.5, 0.5), bend_targets, 1:2;
        domain=bend_domain,
        routing_graph=bend_graph)
    @test bend_chunk.counts[1] == 2
    @test bend_chunk.graph_routed_groups >= 1
    @test bend_chunk.graph_waypoint_segments >= 1
    @test maximum(length, bend_chunk.children) <= 2
    @test all(VascularTreeSim._segment_stays_in_domain(
        bend_domain,
        bend_chunk.positions[bend_chunk.parent[node]],
        bend_chunk.positions[node]) for node in 2:length(bend_chunk.positions))

    # The direct terminal route crosses a nonlocal compact-tree daughter.
    # Monotone obstacle discovery must reserve that exact capsule and rebuild
    # the chunk around it while retaining the connected parent neighborhood.
    obstacle_tree = GrowthTree(
        "CompactObstacleUnit",
        SVector{3, Float64}[
            SVector(0.5, 1.5, 1.5),
            SVector(1.5, 1.5, 1.5),
            SVector(0.5, 0.5, 1.5),
            SVector(2.5, 0.5, 1.5),
            SVector(2.5, 1.0, 1.5),
            SVector(2.5, 2.0, 1.5),
        ],
        Int[0, 1, 1, 3, 4, 5],
        Int[0, 1, 2, 3, 4, 5],
        Vector{Int}[Int[2, 3], Int[], Int[4], Int[5], Int[6], Int[]],
        Int[1, 1, 3, 4, 5],
        Int[2, 3, 4, 5, 6],
        fill(0.1, 5),
        fill("grown", 5),
        fill(false, 5),
        Int[2, 1, 1, 1, 1, 1],
        0.1,
        1,
        0.1,
    )
    obstacle_mask = trues(5, 4, 3)
    obstacle_domain = VoxelShellDomain(
        obstacle_mask, bend_origin, bend_spacing, SVector(2.5, 2.0, 1.5),
        bend_surface_points, bend_surface_normals,
        Matrix{Float64}[], Matrix{Float64}[],
        bend_surface_grid, VascularTreeSim.PointCloudGrid[])
    obstacle_graph = build_domain_graph(
        voxel_mask_points(obstacle_domain), obstacle_domain; k=26)
    route_obstacle = VascularTreeSim._DemandForbiddenSegment(
        SVector(2.5, 1.0, 1.5), SVector(2.5, 2.0, 1.5),
        0.2, false, false)
    route_origin = SVector(0.5, 1.5, 1.5)
    route_target = SVector(3.5, 1.5, 1.5)
    unconstrained_route = VascularTreeSim._demand_graph_polyline(
        route_origin, route_target, obstacle_domain, obstacle_graph,
        Ref{Any}(nothing); candidate_radius_cm=0.05)
    @test unconstrained_route !== nothing
    @test !VascularTreeSim._demand_path_has_clearance(
        route_origin, unconstrained_route, [route_obstacle], 0.05)
    constrained_route = VascularTreeSim._demand_graph_polyline(
        route_origin, route_target, obstacle_domain, obstacle_graph,
        Ref{Any}(nothing);
        forbidden_segments=[route_obstacle], candidate_radius_cm=0.05)
    @test constrained_route !== nothing
    @test VascularTreeSim._demand_path_has_clearance(
        route_origin, constrained_route, [route_obstacle], 0.05)
    @test any(abs(point[2] - 1.5) > 1.0e-6 ||
              abs(point[3] - 1.5) > 1.0e-6 for point in constrained_route)
    territory_route = VascularTreeSim._demand_graph_polyline(
        route_origin, route_target, obstacle_domain, obstacle_graph,
        Ref{Any}(nothing);
        forbidden_segments=[route_obstacle],
        territory_clearance=(point, _) -> point[2] >= 1.0,
        candidate_radius_cm=0.05)
    @test territory_route !== nothing
    @test all(point[2] >= 1.0 for point in territory_route)

    obstacle_field = VascularTreeSim._demand_compact_obstacle_field(obstacle_tree)
    obstacle_targets = reshape([3.5, 1.5, 1.5], 1, 3)
    obstacle_chunk = VascularTreeSim._build_demand_conditioned_subdivision_chunk(
        obstacle_tree.vertices[2], obstacle_targets, 1:1;
        domain=obstacle_domain,
        routing_graph=obstacle_graph,
        compact_obstacle_field=obstacle_field,
        compact_tip_vertex=2,
        target_diameter_cm=0.1)
    @test obstacle_chunk.compact_obstacle_passes >= 2
    @test obstacle_chunk.compact_obstacles_reserved >= 1
    @test isempty(VascularTreeSim._demand_chunk_compact_collisions(
        obstacle_chunk, obstacle_field, 2))
    @test any(abs(point[2] - 1.5) > 1.0e-6 ||
              abs(point[3] - 1.5) > 1.0e-6
        for point in obstacle_chunk.positions[2:end])

    shrunk_obstacle_tree = deepcopy(obstacle_tree)
    shrunk_obstacle_tree.segment_diameter_cm .*= 0.5
    replay_obstacle_field = VascularTreeSim._demand_compact_obstacle_field(
        shrunk_obstacle_tree; radii_cm=obstacle_field.radii_cm)
    replay_obstacle_chunk =
        VascularTreeSim._build_demand_conditioned_subdivision_chunk(
            shrunk_obstacle_tree.vertices[2], obstacle_targets, 1:1;
            domain=obstacle_domain,
            routing_graph=obstacle_graph,
            compact_obstacle_field=replay_obstacle_field,
            compact_tip_vertex=2,
            target_diameter_cm=0.1)
    @test replay_obstacle_field.radii_cm == obstacle_field.radii_cm
    @test replay_obstacle_chunk.positions == obstacle_chunk.positions

    local_capsule = VascularTreeSim._DemandForbiddenSegment(
        SVector(-1.0, 0.0, 0.0), SVector(0.0, 0.0, 0.0),
        0.2, true, false)
    @test VascularTreeSim._demand_path_has_clearance(
        SVector(0.0, 0.0, 0.0), [SVector(0.0, 0.3, 0.0)],
        [local_capsule], 0.05)
    @test !VascularTreeSim._demand_path_has_clearance(
        SVector(0.0, 0.0, 0.0), [SVector(0.0, 0.1, 0.0)],
        [local_capsule], 0.05)
    @test !VascularTreeSim._demand_path_has_clearance(
        SVector(0.0, 0.0, 0.0),
        [SVector(0.0, 0.3, 0.0), SVector(0.0, 0.1, 0.0)],
        [local_capsule], 0.05)

    # Exit permission is evaluated at the current child's radius. The child
    # starts inside its immediate parent capsule but outside the connected
    # ancestor capsule. It may leave outward, but it may not travel backward
    # through the parent and enter the ancestor as if both contained its
    # origin. This is the local geometry that failed the v56 postcheck.
    immediate_parent = VascularTreeSim._DemandForbiddenSegment(
        SVector(-0.03, 0.0, 0.0), SVector(0.0, 0.0, 0.0),
        0.016, true, false)
    adjacent_ancestor = VascularTreeSim._DemandForbiddenSegment(
        SVector(-0.08, 0.0, 0.0), SVector(-0.03, 0.0, 0.0),
        0.02016, true, false)
    @test VascularTreeSim._demand_path_has_clearance(
        SVector(0.0, 0.0, 0.0), [SVector(0.05, 0.0, 0.0)],
        [immediate_parent, adjacent_ancestor], 0.004)
    @test !VascularTreeSim._demand_path_has_clearance(
        SVector(0.0, 0.0, 0.0), [SVector(-0.10, 0.0, 0.0)],
        [immediate_parent, adjacent_ancestor], 0.004)

    # A routed daughter can also start inside the finite-radius union of short
    # ancestors generated earlier in the same demand subtree. Only the direct
    # topological ancestry receives one-way exit permission; a nearby unrelated
    # capsule remains a strict obstacle.
    generated_ancestor = VascularTreeSim._DemandForbiddenSegment(
        SVector(-0.05, 0.0, 0.0), SVector(-0.01, 0.0, 0.0),
        0.02, false, true)
    generated_parent = VascularTreeSim._DemandForbiddenSegment(
        SVector(-0.01, 0.0, 0.0), SVector(0.0, 0.0, 0.0),
        0.02, false, true)
    unrelated_capsule = VascularTreeSim._DemandForbiddenSegment(
        SVector(-0.1, 0.04, 0.0), SVector(0.1, 0.04, 0.0),
        0.01, false, false)
    generated_obstacles = Any[
        generated_ancestor, generated_parent, unrelated_capsule]
    generated_parent_nodes = Int[0, 1, 2]
    generated_incoming_segments = Int[0, 1, 2]
    marked_generated_obstacles =
        VascularTreeSim._demand_mark_ancestral_initial_exit(
            generated_obstacles, 3, generated_parent_nodes,
            generated_incoming_segments)
    generated_origin = SVector(0.0, 0.0, 0.0)
    @test !VascularTreeSim._demand_path_has_clearance(
        generated_origin, [SVector(0.0, 0.03, 0.0)],
        generated_obstacles, 0.004)
    @test VascularTreeSim._demand_path_has_clearance(
        generated_origin, [SVector(0.0, -0.04, 0.0)],
        marked_generated_obstacles, 0.004)
    @test !VascularTreeSim._demand_path_has_clearance(
        generated_origin, [SVector(0.0, 0.08, 0.0)],
        marked_generated_obstacles, 0.004)
    @test !marked_generated_obstacles[3].allow_initial_exit

    # A routed sibling can contain a short waypoint segment before its real
    # continuation. Junction separation is then a property of the connected
    # sibling polyline, not of that first numerical segment in isolation.
    sibling_origin = SVector(0.0, 0.0, 0.0)
    short_sibling = [
        (sibling_origin, SVector(5.0e-4, 0.0, 0.0), 0.005),
        (SVector(5.0e-4, 0.0, 0.0), SVector(0.1, 0.0, 0.0), 0.005),
    ]
    sibling_exit_path = [SVector(0.0, 0.1, 0.0)]
    @test !VascularTreeSim._demand_path_has_clearance(
        sibling_origin, sibling_exit_path, short_sibling, 0.005)
    marked_sibling = VascularTreeSim._demand_mark_all_initial_exit(
        short_sibling)
    @test VascularTreeSim._demand_path_has_clearance(
        sibling_origin, sibling_exit_path, marked_sibling, 0.005)
    @test !VascularTreeSim._demand_path_has_clearance(
        sibling_origin, [SVector(0.0, 0.005, 0.0)],
        marked_sibling, 0.005)
    @test !VascularTreeSim._demand_path_has_clearance(
        sibling_origin,
        [SVector(0.0, 0.02, 0.0), SVector(0.0, 0.005, 0.0)],
        marked_sibling, 0.005)

    bent_parent_tree = GrowthTree(
        "BentCompactParentExit",
        SVector{3, Float64}[
            SVector(0.04, 0.01, 0.0),
            SVector(0.0, 0.0, 0.0),
            SVector(0.03, 0.0, 0.0),
            SVector(0.03, 0.001, 0.0),
        ],
        Int[0, 1, 2, 2], Int[0, 1, 2, 3],
        Vector{Int}[Int[2], Int[3, 4], Int[], Int[]],
        Int[1, 2, 2], Int[2, 3, 4],
        fill(0.032, 3), fill("grown", 3), falses(3),
        Int[2, 2, 1, 1], 0.032, 1, 0.032)
    bent_parent_field = VascularTreeSim._demand_compact_obstacle_field(
        bent_parent_tree)
    bent_tip_ancestors = VascularTreeSim._tip_ancestor_distances_cm(
        bent_parent_tree, 3)
    bent_distance_cache = Dict{Int, Float64}()
    @test VascularTreeSim._compact_segment_allows_initial_exit(
        bent_parent_field, 3, 1, 0.004,
        bent_tip_ancestors, bent_distance_cache)
    @test !VascularTreeSim._compact_segment_allows_initial_exit(
        bent_parent_field, 3, 3, 0.004,
        bent_tip_ancestors, bent_distance_cache)
    hard_compact_endpoint = VascularTreeSim._DemandForbiddenSegment(
        SVector(-1.0, 0.0, 0.0), SVector(0.0, 0.0, 0.0),
        0.05, false, false)
    @test !VascularTreeSim._demand_path_has_clearance(
        SVector(0.0, 1.0, 0.0), [SVector(0.0, 0.0, 0.0)],
        [hard_compact_endpoint], 0.05)
    @test VascularTreeSim._demand_path_has_clearance(
        SVector(0.0, 1.0, 0.0), [SVector(0.0, 0.0, 0.0)],
        [(SVector(-1.0, 0.0, 0.0), SVector(0.0, 0.0, 0.0), 0.05)],
        0.05)

    # Murray enlargement can place a compact tip inside the capsule of a
    # topologically local ancestor. A final demand outlet initially placed
    # inside that blended lumen must leave it once and terminate outside it.
    local_exit_tree = GrowthTree(
        "CompactLocalExitUnit",
        SVector{3, Float64}[
            SVector(0.5, 1.5, 1.5),
            SVector(1.45, 1.5, 1.5),
            SVector(1.5, 1.5, 1.5),
        ],
        Int[0, 1, 2],
        Int[0, 1, 2],
        Vector{Int}[Int[2], Int[3], Int[]],
        Int[1, 2],
        Int[2, 3],
        [0.4, 0.02],
        fill("grown", 2),
        falses(2),
        ones(Int, 3),
        0.02,
        1,
        0.4)
    local_exit_field = VascularTreeSim._demand_compact_obstacle_field(
        local_exit_tree)
    local_exit_targets = reshape([1.5, 1.51, 1.5], 1, 3)
    local_exit_chunk =
        VascularTreeSim._build_demand_conditioned_subdivision_chunk(
            local_exit_tree.vertices[3], local_exit_targets, 1:1;
            domain=obstacle_domain,
            routing_graph=obstacle_graph,
            compact_obstacle_field=local_exit_field,
            compact_tip_vertex=3,
            target_diameter_cm=0.01)
    @test local_exit_chunk.compact_obstacle_passes >= 2
    @test local_exit_chunk.compact_obstacles_reserved >= 1
    @test local_exit_chunk.max_demand_endpoint_offset_cm > 0.02
    @test isempty(VascularTreeSim._demand_chunk_compact_collisions(
        local_exit_chunk, local_exit_field, 3))

    fork_mask = falses(6, 5, 1)
    for i in 1:5
        fork_mask[i, 3, 1] = true
    end
    for index in ((5, 2, 1), (5, 4, 1), (6, 2, 1), (6, 4, 1))
        fork_mask[index...] = true
    end
    fork_domain = VoxelShellDomain(
        fork_mask, bend_origin, bend_spacing, SVector(3.0, 2.5, 0.5),
        bend_surface_points, bend_surface_normals,
        Matrix{Float64}[], Matrix{Float64}[],
        bend_surface_grid, VascularTreeSim.PointCloudGrid[])
    fork_graph = build_domain_graph(voxel_mask_points(fork_domain), fork_domain; k=26)
    fork_targets = [
        5.5 1.5 0.5
        5.5 3.5 0.5
    ]
    fork_chunk = VascularTreeSim._build_demand_conditioned_subdivision_chunk(
        SVector(0.5, 2.5, 0.5), fork_targets, 1:2;
        domain=fork_domain,
        routing_graph=fork_graph,
        target_diameter_cm=0.05)
    @test fork_chunk.counts[1] == 2
    @test fork_chunk.graph_routed_groups >= 2
    @test maximum(length, fork_chunk.children) <= 2
    @test count(==(2), length.(fork_chunk.children)) == 1

    # This is the translated three-target geometry that exposed centroid
    # backtracking in the anatomical ROI. The two-target subgroup needs a
    # Murray-weighted junction rather than its arithmetic midpoint.
    backtrack_targets = [
        -0.027777777777778 -0.016666666666667 -0.005555555555556
        -0.027777777777778  0.050000000000000 -0.005555555555556
         0.138888888888890 -0.116666666666665  0.027777777777780
    ]
    backtrack_groups = VascularTreeSim._split_demand_group(
        backtrack_targets, 1:3)
    @test backtrack_groups == ([1, 2], [3])
    backtrack_chunk = VascularTreeSim._build_demand_conditioned_subdivision_chunk(
        SVector(0.0, 0.0, 0.0), backtrack_targets, 1:3;
        target_diameter_cm=8.0e-4)
    @test backtrack_chunk.counts[1] == 3
    @test count(isempty, backtrack_chunk.children) == 3
    @test maximum(length, backtrack_chunk.children) <= 2
    for first_node in 2:length(backtrack_chunk.positions)
        first_parent = backtrack_chunk.parent[first_node]
        first_a = backtrack_chunk.positions[first_parent]
        first_b = backtrack_chunk.positions[first_node]
        for second_node in (first_node + 1):length(backtrack_chunk.positions)
            second_parent = backtrack_chunk.parent[second_node]
            second_a = backtrack_chunk.positions[second_parent]
            second_b = backtrack_chunk.positions[second_node]
            any(norm(first_point - second_point) <=
                    VascularTreeSim.DEGENERATE_SEGMENT_LENGTH_CM
                for first_point in (first_a, first_b),
                    second_point in (second_a, second_b)) && continue
            required_clearance = 0.5 * (
                backtrack_chunk.creation_diameter[first_node] +
                backtrack_chunk.creation_diameter[second_node])
            @test VascularTreeSim._distance_segment_segment_cm(
                first_a, first_b, second_a, second_b) >=
                required_clearance * (1.0 - 1.0e-9)
        end
    end

    anatomical_targets = [
        0.2333333333333325  0.2666666666666657  0.1666666666666714
        0.1666666666666661  0.1666666666666679  0.2666666666666657
        0.2500000000000000  0.2500000000000000  0.2500000000000000
        0.3333333333333322  0.2333333333333343  0.2333333333333343
        0.3666666666666671  0.2666666666666657  0.2666666666666657
        0.2500000000000000  0.3500000000000014  0.2500000000000000
        0.2500000000000000  0.2500000000000000  0.3500000000000014
        0.3333333333333322  0.2333333333333343  0.3333333333333286
    ]
    @test VascularTreeSim._split_demand_group(
        anatomical_targets, [4, 5, 7, 8]) == ([4, 5], [8, 7])
    anatomical_mask = trues(5, 5, 5)
    anatomical_spacing = SVector(0.1, 0.1, 0.1)
    anatomical_domain = VoxelShellDomain(
        anatomical_mask, bend_origin, anatomical_spacing,
        SVector(0.25, 0.25, 0.25),
        bend_surface_points, bend_surface_normals,
        Matrix{Float64}[], Matrix{Float64}[],
        bend_surface_grid, VascularTreeSim.PointCloudGrid[])
    anatomical_graph = build_domain_graph(
        voxel_mask_points(anatomical_domain), anatomical_domain; k=26)
    anatomical_chunk =
        VascularTreeSim._build_demand_conditioned_subdivision_chunk(
            SVector(0.25, 0.25, 0.25), anatomical_targets, 1:8;
            domain=anatomical_domain,
            routing_graph=anatomical_graph,
            target_diameter_cm=8.0e-4)
    @test anatomical_chunk.counts[1] == 8
    @test count(isempty, anatomical_chunk.children) == 8
    @test maximum(length, anatomical_chunk.children) <= 2
    @test anatomical_chunk.local_demand_outlets >= 1

    # A BCC neighborhood plus one exact voxel-center supplement exposed an
    # unconstrained clustering degeneracy: the minimum-SSE z split places one
    # child centroid back at the upstream point. The hierarchy must take the
    # next minimum-SSE split that admits a finite-radius binary junction.
    bcc_delta = 0.054400790389718
    bcc_origin = SVector(0.25, 0.25, 0.25)
    bcc_degenerate_targets = [
        0.25 - bcc_delta  0.25 + bcc_delta  0.25 - bcc_delta
        0.25 + bcc_delta  0.25 + bcc_delta  0.25 - bcc_delta
        0.25 - bcc_delta  0.25 - bcc_delta  0.25 + bcc_delta
        0.25 + bcc_delta  0.25 - bcc_delta  0.25 + bcc_delta
        0.25 - bcc_delta  0.25 + bcc_delta  0.25 + bcc_delta
        0.25 + bcc_delta  0.25 + bcc_delta  0.25 + bcc_delta
        0.25 - bcc_delta  0.25 + bcc_delta  0.25 + 3bcc_delta
        0.25 + bcc_delta  0.25 + bcc_delta  0.25 + 3bcc_delta
        0.25              0.25              0.25
    ]
    bcc_split_candidates = VascularTreeSim._demand_group_split_candidates(
        bcc_degenerate_targets, 1:8)
    @test norm(VascularTreeSim._demand_group_position(
        bcc_degenerate_targets,
        first(bcc_split_candidates).groups[1]) - bcc_origin) <= 1.0e-14
    bcc_diameter(count) = 8.0e-4 * cbrt(count)
    bcc_junction = VascularTreeSim._demand_group_junction_solution(
        bcc_origin, bcc_degenerate_targets, 1:8, bcc_diameter)
    @test bcc_junction.split_groups != first(bcc_split_candidates).groups
    endpoint_filtered_junction = VascularTreeSim._demand_group_junction_solution(
        bcc_origin, bcc_degenerate_targets, 1:8, bcc_diameter;
        endpoint_is_legal=point ->
            norm(point - bcc_junction.position) > 1.0e-10)
    @test norm(endpoint_filtered_junction.position - bcc_junction.position) > 1.0e-10
    bcc_degenerate_chunk =
        VascularTreeSim._build_demand_conditioned_subdivision_chunk(
            bcc_origin, bcc_degenerate_targets, 1:9;
            domain=anatomical_domain,
            routing_graph=anatomical_graph,
            target_diameter_cm=8.0e-4)
    @test bcc_degenerate_chunk.counts[1] == 9
    @test count(isempty, bcc_degenerate_chunk.children) == 9
    @test maximum(length, bcc_degenerate_chunk.children) <= 2
    @test bcc_degenerate_chunk.local_demand_outlets >= 1

    junction_spacing_targets = [
        0.2833333333333330  0.2166666666666685  0.1833333333333360
        0.1666666666666660  0.2333333333333340  0.2666666666666670
        0.2500000000000000  0.2500000000000000  0.2500000000000000
        0.2833333333333330  0.2166666666666685  0.2833333333333360
        0.2500000000000000  0.3166666666666700  0.2500000000000000
        0.2833333333333330  0.3500000000000000  0.2833333333333360
        0.3500000000000000  0.3166666666666700  0.2833333333333360
        0.2500000000000000  0.2500000000000000  0.3500000000000000
    ]
    junction_spacing_chunk =
        VascularTreeSim._build_demand_conditioned_subdivision_chunk(
            SVector(0.25, 0.25, 0.25), junction_spacing_targets, 1:8;
            domain=anatomical_domain,
            routing_graph=anatomical_graph,
            target_diameter_cm=8.0e-4)
    @test junction_spacing_chunk.counts[1] == 8
    @test count(isempty, junction_spacing_chunk.children) == 8
    @test maximum(length, junction_spacing_chunk.children) <= 2
    @test junction_spacing_chunk.local_demand_outlets >= 1

    shared_trunk_target = [
        0.316666666666667  0.216666666666665  0.150000000000000
        0.216666666666665  0.216666666666665  0.216666666666680
        0.250000000000000  0.250000000000000  0.250000000000000
        0.333333333333332  0.233333333333333  0.233333333333336
        0.216666666666665  0.350000000000000  0.216666666666680
        0.250000000000000  0.316666666666666  0.250000000000000
        0.216666666666665  0.216666666666665  0.316666666666670
        0.350000000000000  0.250000000000000  0.316666666666670
    ]
    shared_trunk_chunk =
        VascularTreeSim._build_demand_conditioned_subdivision_chunk(
            SVector(0.25, 0.25, 0.25), shared_trunk_target, 1:8;
            domain=anatomical_domain,
            routing_graph=anatomical_graph,
            target_diameter_cm=8.0e-4)
    @test shared_trunk_chunk.counts[1] == 8
    @test count(isempty, shared_trunk_chunk.children) == 8
    @test maximum(length, shared_trunk_chunk.children) <= 2
    @test shared_trunk_chunk.local_demand_outlets == 2
    @test shared_trunk_chunk.displaced_demand_endpoints == 2
    @test shared_trunk_chunk.max_demand_endpoint_offset_cm >= 8.0e-4
    @test shared_trunk_chunk.max_demand_endpoint_offset_cm <=
        0.5 * minimum(anatomical_spacing)
    @test all(norm(shared_trunk_chunk.positions[first_index] -
                   shared_trunk_chunk.positions[second_index]) >
                  VascularTreeSim.DEGENERATE_SEGMENT_LENGTH_CM
        for first_index in 1:(length(shared_trunk_chunk.positions) - 1)
        for second_index in (first_index + 1):length(shared_trunk_chunk.positions))

    nested_junction_targets = [
        0.316666666666667  0.350000000000000  0.150000000000000
        0.316666666666667  0.150000000000000  0.250000000000000
        0.216666666666667  0.216666666666667  0.216666666666667
        0.250000000000000  0.250000000000000  0.250000000000000
        0.333333333333333  0.233333333333333  0.233333333333333
        0.416666666666666  0.250000000000000  0.216666666666667
        0.216666666666667  0.350000000000000  0.216666666666667
        0.250000000000000  0.316666666666667  0.250000000000000
        0.333333333333333  0.333333333333333  0.233333333333333
        0.216666666666667  0.150000000000000  0.316666666666667
        0.216666666666667  0.216666666666667  0.316666666666667
        0.250000000000000  0.250000000000000  0.350000000000000
        0.350000000000000  0.250000000000000  0.316666666666667
        0.350000000000000  0.316666666666667  0.316666666666667
    ]
    nested_junction_chunk =
        VascularTreeSim._build_demand_conditioned_subdivision_chunk(
            SVector(0.25, 0.25, 0.25), nested_junction_targets, 1:14;
            domain=anatomical_domain,
            routing_graph=anatomical_graph,
            target_diameter_cm=8.0e-4)
    @test nested_junction_chunk.counts[1] == 14
    @test count(isempty, nested_junction_chunk.children) == 14
    @test maximum(length, nested_junction_chunk.children) <= 2
    @test nested_junction_chunk.local_demand_outlets == 2
    @test nested_junction_chunk.displaced_demand_endpoints == 2
    @test nested_junction_chunk.max_demand_endpoint_offset_cm <=
        0.5 * minimum(anatomical_spacing)

    fused_junction = SVector(
        0.3333333333333333, 0.3333333333333333, 0.23333333333333336)
    unresolved_descendant = SVector(
        0.3327514007274817, 0.3327514007274817, 0.23275140072748177)
    ancestor_start = SVector(
        0.3452380952380952, 0.2690476190476190, 0.24523809523809528)
    @test VascularTreeSim._separate_segments_from_junction(
        fused_junction, unresolved_descendant,
        ancestor_start, fused_junction,
        fused_junction,
        0.0005039684199579493 + 0.0005768998281229634) === nothing

    occupied_target_points = [
        0.266666666666667  0.133333333333335  0.133333333333335
        0.233333333333335  0.166666666666666  0.166666666666671
        0.233333333333335  0.233333333333334  0.166666666666671
        0.266666666666667  0.266666666666666  0.133333333333335
        0.350000000000000  0.250000000000000  0.150000000000000
        0.133333333333335  0.166666666666666  0.233333333333335
        0.166666666666667  0.133333333333335  0.266666666666671
        0.250000000000000  0.150000000000000  0.250000000000000
        0.333333333333335  0.133333333333335  0.233333333333335
        0.133333333333335  0.233333333333334  0.233333333333335
        0.166666666666667  0.266666666666666  0.266666666666671
        0.250000000000000  0.250000000000000  0.250000000000000
        0.333333333333335  0.266666666666666  0.233333333333335
        0.366666666666665  0.233333333333334  0.266666666666671
        0.250000000000000  0.350000000000000  0.250000000000000
        0.333333333333335  0.333333333333334  0.233333333333335
        0.133333333333335  0.166666666666666  0.333333333333335
        0.250000000000000  0.150000000000000  0.350000000000000
        0.150000000000000  0.250000000000000  0.350000000000000
        0.233333333333335  0.233333333333334  0.366666666666675
        0.266666666666667  0.266666666666666  0.333333333333335
        0.350000000000000  0.250000000000000  0.350000000000000
        0.150000000000000  0.350000000000000  0.350000000000000
        0.266666666666667  0.333333333333334  0.333333333333335
        0.233333333333335  0.366666666666665  0.366666666666675
        0.350000000000000  0.350000000000000  0.350000000000000
    ]
    occupied_target_chunk =
        VascularTreeSim._build_demand_conditioned_subdivision_chunk(
            SVector(0.25, 0.25, 0.25), occupied_target_points, 1:26;
            domain=anatomical_domain,
            routing_graph=anatomical_graph,
            target_diameter_cm=8.0e-4)
    @test occupied_target_chunk.counts[1] == 26
    @test count(isempty, occupied_target_chunk.children) == 26
    @test maximum(length, occupied_target_chunk.children) <= 2
    @test occupied_target_chunk.local_demand_outlets == 1
    @test occupied_target_chunk.displaced_demand_endpoints >= 2
    @test occupied_target_chunk.collision_offset_routes >= 2
    @test occupied_target_chunk.max_demand_endpoint_offset_cm <=
        0.5 * minimum(anatomical_spacing)

    offset_mask = trues(4, 3, 3)
    offset_domain = VoxelShellDomain(
        offset_mask, bend_origin, bend_spacing, SVector(2.0, 1.5, 1.5),
        bend_surface_points, bend_surface_normals,
        Matrix{Float64}[], Matrix{Float64}[],
        bend_surface_grid, VascularTreeSim.PointCloudGrid[])
    offset_origin = SVector(0.5, 1.5, 1.5)
    offset_path = [SVector(1.5, 1.5, 1.5), SVector(2.5, 1.5, 1.5)]
    offset_result = VascularTreeSim._offset_demand_collision_path(
        offset_origin, offset_path, offset_domain,
        Set(offset_path), 0.05)
    @test offset_result !== nothing
    shifted_path, applied_offset, endpoint_offset = offset_result
    @test applied_offset >= 0.05 * (1.0 - 1e-12)
    @test endpoint_offset == applied_offset
    @test all(VascularTreeSim._segment_stays_in_domain(
        offset_domain, point_a, point_b)
        for (point_a, point_b) in zip(
            vcat(SVector{3, Float64}[offset_origin], shifted_path[1:end-1]),
            shifted_path))

    crossing_path = [SVector(2.5, 1.5, 1.5)]
    crossing_obstacle = [(SVector(1.5, 0.5, 1.5),
                          SVector(1.5, 2.5, 1.5), 0.025)]
    dogleg_result = VascularTreeSim._offset_demand_collision_path(
        offset_origin, crossing_path, offset_domain,
        Set{SVector{3, Float64}}(), 0.05;
        forbidden_segments=crossing_obstacle,
        candidate_radius_cm=0.025)
    @test dogleg_result !== nothing
    dogleg_path = first(dogleg_result)
    @test length(dogleg_path) == 2
    @test VascularTreeSim._demand_path_has_clearance(
        offset_origin, dogleg_path, crossing_obstacle, 0.025)

    normal_angle = deg2rad(7.5)
    exact_normal = SVector(0.0, cos(normal_angle), sin(normal_angle))
    narrow_obstacle_point = SVector(1.5, 1.5 - 0.01 * exact_normal[2],
                                    1.5 - 0.01 * exact_normal[3])
    narrow_obstacle = [(narrow_obstacle_point, narrow_obstacle_point, 0.025)]
    detected_offset = VascularTreeSim._demand_blocking_capsule_offset(
        offset_origin, crossing_path, narrow_obstacle, 0.025)
    @test detected_offset !== nothing
    @test isapprox(detected_offset.direction, exact_normal; atol=1e-12)
    @test isapprox(detected_offset.path_fraction, 0.5; atol=1e-12)
    tangent = SVector(0.0, -exact_normal[3], exact_normal[2])
    midpoint = 0.5 * (offset_origin + only(crossing_path))
    narrow_territory = (point, radius_cm) -> begin
        displacement = point - midpoint
        abs(dot(tangent, displacement)) <= 1.0e-5 &&
            dot(exact_normal, displacement) >= -1.0e-9
    end
    normal_dogleg_result = VascularTreeSim._offset_demand_collision_path(
        offset_origin, crossing_path, offset_domain,
        Set{SVector{3, Float64}}(), 0.05;
        forbidden_segments=narrow_obstacle,
        candidate_radius_cm=0.025,
        territory_clearance=narrow_territory)
    @test normal_dogleg_result !== nothing
    normal_dogleg = first(normal_dogleg_result)
    @test VascularTreeSim._demand_path_has_clearance(
        offset_origin, normal_dogleg, narrow_obstacle, 0.025)
    @test narrow_territory(normal_dogleg[1], 0.025)
    @test last(normal_dogleg) == only(crossing_path)

    singleton_dogleg_targets = reshape([2.5, 1.5, 1.5], 1, 3)
    singleton_dogleg, singleton_used_fallback, singleton_used_graph,
        singleton_offset, singleton_endpoint_offset =
        VascularTreeSim._legal_demand_group_path(
            offset_domain, offset_origin, singleton_dogleg_targets,
            [1], SVector(singleton_dogleg_targets[1, :]...);
            forbidden_positions=Set{SVector{3, Float64}}(),
            forbidden_segments=crossing_obstacle,
            collision_clearance_cm=0.05,
            territory_clearance=(point, radius_cm) -> true)
    @test singleton_used_fallback
    @test !singleton_used_graph
    @test singleton_offset > 0.0
    @test singleton_endpoint_offset == 0.0
    @test last(singleton_dogleg) == SVector(singleton_dogleg_targets[1, :]...)
    @test VascularTreeSim._demand_path_has_clearance(
        offset_origin, singleton_dogleg, crossing_obstacle, 0.025)

    internal_targets = [
        2.5 1.0 1.5
        2.5 2.0 1.5
    ]
    solved_junction = SVector(2.5, 1.5, 1.5)
    junction_path, used_junction_fallback, used_junction_graph,
        junction_offset, junction_endpoint_offset =
        VascularTreeSim._legal_demand_group_path(
            offset_domain, offset_origin, internal_targets,
            [1, 2], solved_junction;
            forbidden_positions=Set{SVector{3, Float64}}(),
            forbidden_segments=crossing_obstacle,
            collision_clearance_cm=0.05,
            preserve_endpoint=true)
    @test used_junction_fallback
    @test !used_junction_graph
    @test junction_offset > 0.0
    @test junction_endpoint_offset == 0.0
    @test last(junction_path) == solved_junction
    @test VascularTreeSim._demand_path_has_clearance(
        offset_origin, junction_path, crossing_obstacle, 0.025)

    territorial_origin = SVector(0.5, 1.6, 1.5)
    territorial_targets = reshape([2.5, 1.5, 1.5], 1, 3)
    territorial_clearance = (point, radius_cm) ->
        point[2] >= 1.5 + radius_cm * (1.0 + 1.0e-9)
    territorial_path, used_territory_fallback, used_territory_graph,
        territorial_offset, territorial_endpoint_offset =
        VascularTreeSim._legal_demand_group_path(
            offset_domain, territorial_origin, territorial_targets,
            [1], SVector(territorial_targets[1, :]...);
            forbidden_positions=Set{SVector{3, Float64}}(),
            forbidden_segments=Tuple{SVector{3, Float64}, SVector{3, Float64}, Float64}[],
            collision_clearance_cm=0.05,
            territory_clearance=territorial_clearance)
    @test used_territory_fallback
    @test !used_territory_graph
    @test territorial_offset > 0.0
    @test territorial_endpoint_offset == territorial_offset
    @test territorial_clearance(last(territorial_path), 0.025)

    compact_lumen_target = reshape([2.5, 1.5, 1.5], 1, 3)
    compact_lumen_obstacle = VascularTreeSim._DemandForbiddenSegment(
        SVector(1.5, 1.3, 1.5), SVector(2.5, 1.3, 1.5),
        0.2, false, false)
    compact_lumen_territory = (point, _) ->
        abs(point[2] - 1.5) <= 1.0e-9 &&
        abs(point[3] - 1.5) <= 1.0e-9 &&
        point[1] <= 2.5 + 1.0e-9
    compact_lumen_exceptions = Ref(0)
    compact_lumen_subvoxel_routes = Ref(0)
    compact_lumen_path, compact_lumen_fallback, compact_lumen_graph,
        compact_lumen_offset, compact_lumen_endpoint_offset =
        VascularTreeSim._legal_demand_group_path(
            offset_domain, offset_origin, compact_lumen_target,
            [1], SVector(compact_lumen_target[1, :]...);
            routing_graph=build_domain_graph(
                voxel_mask_points(offset_domain), offset_domain; k=26),
            forbidden_positions=Set{SVector{3, Float64}}(),
            forbidden_segments=[compact_lumen_obstacle],
            collision_clearance_cm=0.1,
            territory_clearance=compact_lumen_territory,
            territory_site=offset_origin,
            compact_lumen_territory_exception_ref=
                compact_lumen_exceptions,
            compact_lumen_subvoxel_route_ref=
                compact_lumen_subvoxel_routes)
    @test compact_lumen_fallback
    @test compact_lumen_graph
    @test compact_lumen_offset > 0.0
    @test compact_lumen_endpoint_offset == compact_lumen_offset
    @test compact_lumen_exceptions[] == 1
    @test compact_lumen_subvoxel_routes[] == 0
    @test !VascularTreeSim._demand_point_has_clearance(
        SVector(compact_lumen_target[1, :]...),
        [compact_lumen_obstacle], 0.05)
    @test VascularTreeSim._demand_path_has_clearance(
        offset_origin, compact_lumen_path,
        [compact_lumen_obstacle], 0.05)
    @test any(!compact_lumen_territory(point, 0.05)
        for point in compact_lumen_path)

    # Regression for the compact-lumen outlet that stopped v64. Translate the
    # measured geometry into this synthetic all-tissue domain, preserving every
    # relative distance and supplied compact radius. The coarse graph-offset
    # stencil found no route, while a finite-radius 0.05 mm local grid has a
    # constructive path whose endpoint remains inside the 0.536 mm supply bound.
    v64_origin = SVector(
        -12.79050115458224, -1.8649943371393314, 52.304563680124836)
    v64_target = SVector(
        -12.821644390966853, -1.7794503103650001, 52.304563680124836)
    v64_shift = offset_origin - v64_origin
    v64_local(point) = point + v64_shift
    v64_compact_segments = [
        VascularTreeSim._DemandForbiddenSegment(
            v64_local(SVector(
                -12.796741749710215, -1.764194456597106,
                52.467495610771564)),
            v64_local(SVector(
                -12.821160829724993, -1.7986987393583513,
                52.35071541161618)),
            0.06455993169871431, false, false),
        VascularTreeSim._DemandForbiddenSegment(
            v64_local(SVector(
                -12.821160829724993, -1.7986987393583513,
                52.35071541161618)),
            v64_local(SVector(
                -12.859722640213466, -1.8531867713429557,
                52.16629995018557)),
            0.06455993169871431, false, false),
        VascularTreeSim._DemandForbiddenSegment(
            v64_local(SVector(
                -12.859722640213466, -1.8531867713429557,
                52.16629995018557)),
            v64_local(SVector(
                -12.860059598893088, -1.8536540087522584,
                52.16456706976656)),
            0.06354054934573122, false, false),
    ]
    v64_local_target = v64_local(v64_target)
    v64_local_diagnostics = Ref{Any}(nothing)
    v64_local_result = VascularTreeSim._compact_lumen_local_grid_path(
        offset_domain, offset_origin, v64_local_target,
        Set{SVector{3, Float64}}(), v64_compact_segments,
        4.0e-4, 0.0536;
        diagnostics_ref=v64_local_diagnostics)
    @test v64_local_result !== nothing
    v64_local_path, v64_endpoint_offset = v64_local_result
    @test v64_endpoint_offset <= 0.0536
    @test v64_local_diagnostics[].status == :accepted
    @test VascularTreeSim._demand_path_has_clearance(
        offset_origin, v64_local_path, v64_compact_segments, 4.0e-4)
    @test all(VascularTreeSim._segment_stays_in_domain(
        offset_domain,
        index == 1 ? offset_origin : v64_local_path[index - 1],
        v64_local_path[index]) for index in eachindex(v64_local_path))
    @test VascularTreeSim._compact_lumen_local_grid_path(
        offset_domain, offset_origin, v64_local_target,
        Set{SVector{3, Float64}}(), v64_compact_segments,
        4.0e-4, 0.03) === nothing

    # Regression for the solved internal junction that stopped v69. Both
    # endpoints clear the measured compact capsule, but their direct chord
    # crosses it. The local search must route around the supplied vessel while
    # preserving the mathematically solved junction exactly.
    v69_origin = SVector(
        -11.136640516717632, 2.130424348365372, 48.605609838527506)
    v69_junction = SVector(
        -11.098006011348534, 2.114788799610483, 48.60575979097924)
    v69_shift = offset_origin - v69_origin
    v69_local(point) = point + v69_shift
    v69_compact_radius_cm = 0.018255782645507153
    v69_compact_segments = [
        VascularTreeSim._DemandForbiddenSegment(
            v69_local(SVector(
                -11.064723156008188, 2.1750345666666635,
                48.60620964833444)),
            v69_local(SVector(
                -11.098056489341522, 2.1417012333333294,
                48.606209648334435)),
            v69_compact_radius_cm, false, false),
        VascularTreeSim._DemandForbiddenSegment(
            v69_local(SVector(
                -11.098056489341522, 2.1417012333333294,
                48.606209648334435)),
            v69_local(SVector(
                -11.131389822674855, 2.1083678999999957,
                48.606209648334435)),
            v69_compact_radius_cm, false, false),
        VascularTreeSim._DemandForbiddenSegment(
            v69_local(SVector(
                -11.131389822674855, 2.1083678999999957,
                48.606209648334435)),
            v69_local(SVector(
                -11.156389822674855, 2.0833678999999963,
                48.63120964833443)),
            v69_compact_radius_cm, false, false),
        VascularTreeSim._DemandForbiddenSegment(
            v69_local(SVector(
                -11.031389822674853, 2.1083678999999957,
                48.706209648334436)),
            v69_local(SVector(
                -11.14027696130351, 2.0801019375354683,
                48.659800695484805)),
            0.0008617738760127535, true, true),
        VascularTreeSim._DemandForbiddenSegment(
            v69_local(SVector(
                -11.031389822674853, 2.1083678999999957,
                48.706209648334436)),
            v69_local(SVector(
                -10.993777833872349, 2.093885965382877,
                48.735871830559375)),
            0.0008617738760127535, false, true),
        VascularTreeSim._DemandForbiddenSegment(
            v69_local(SVector(
                -11.14027696130351, 2.0801019375354683,
                48.659800695484805)),
            v69_local(SVector(
                -11.129753680619265, 2.0765807287788975,
                48.62226767716276)),
            0.0006839903786706788, true, true),
        VascularTreeSim._DemandForbiddenSegment(
            v69_local(SVector(
                -11.129753680619265, 2.0765807287788975,
                48.62226767716276)),
            v69_local(SVector(
                -11.134453875643462, 2.083986569134042,
                48.605489876566125)),
            0.0006839903786706788, true, true),
        VascularTreeSim._DemandForbiddenSegment(
            v69_local(SVector(
                -11.14027696130351, 2.0801019375354683,
                48.659800695484805)),
            v69_local(SVector(
                -11.146100046963557, 2.0721256492269906,
                48.714111514403484)),
            0.0006839903786706788, false, true),
        VascularTreeSim._DemandForbiddenSegment(
            v69_local(SVector(
                -11.134453875643462, 2.083986569134042,
                48.605489876566125)),
            v69_local(SVector(
                -11.135219888885613, 2.0286050169152166,
                48.60530993362405)),
            0.0005039684199579493, false, true),
        VascularTreeSim._DemandForbiddenSegment(
            v69_local(SVector(
                -11.134453875643462, 2.083986569134042,
                48.605489876566125)),
            v69_local(SVector(
                -11.031389822674853, 2.1083678999999957,
                48.606209648334435)),
            0.0005768998281229634, true, true),
        VascularTreeSim._DemandForbiddenSegment(
            v69_local(SVector(
                -11.031389822674853, 2.1083678999999957,
                48.606209648334435)),
            v69_local(SVector(
                -11.031389822674853, 2.208367899999997,
                48.606209648334435)),
            0.0005768998281229634, true, true),
        VascularTreeSim._DemandForbiddenSegment(
            v69_local(SVector(
                -11.031389822674853, 2.208367899999997,
                48.606209648334435)),
            v69_local(SVector(
                -11.131389822674855, 2.208367899999997,
                48.606209648334435)),
            0.0005768998281229634, true, true),
    ]
    v69_local_junction = v69_local(v69_junction)
    v69_candidate_radius_cm = 0.0005039684199579493
    @test VascularTreeSim._demand_point_has_clearance(
        offset_origin, v69_compact_segments, v69_candidate_radius_cm)
    @test VascularTreeSim._demand_point_has_clearance(
        v69_local_junction, v69_compact_segments, v69_candidate_radius_cm)
    @test !VascularTreeSim._demand_path_has_clearance(
        offset_origin, SVector{3, Float64}[v69_local_junction],
        v69_compact_segments, v69_candidate_radius_cm)
    v69_local_diagnostics = Ref{Any}(nothing)
    v69_local_result = VascularTreeSim._compact_lumen_local_grid_path(
        offset_domain, offset_origin, v69_local_junction,
        Set{SVector{3, Float64}}(), v69_compact_segments,
        v69_candidate_radius_cm, 0.0536;
        preserve_endpoint=true,
        territory_clearance=(point, radius_cm) -> true,
        diagnostics_ref=v69_local_diagnostics)
    @test v69_local_result !== nothing
    v69_local_path, v69_endpoint_offset = v69_local_result
    @test v69_endpoint_offset == 0.0
    @test last(v69_local_path) == v69_local_junction
    @test v69_local_diagnostics[].status == :accepted
    @test v69_local_diagnostics[].preserve_endpoint
    @test VascularTreeSim._demand_path_has_clearance(
        offset_origin, v69_local_path,
        v69_compact_segments, v69_candidate_radius_cm)
    @test all(VascularTreeSim._segment_stays_in_domain(
        offset_domain,
        index == 1 ? offset_origin : v69_local_path[index - 1],
        v69_local_path[index]) for index in eachindex(v69_local_path))

    # Integration case: two offset capsule walls form an S-corridor inside a
    # thin convex territory slab. The one-waypoint offset stencil cannot pass
    # both walls, but the bounded local grid can construct a multi-waypoint
    # route without moving the fixed junction.
    corridor_junction = SVector(0.7, 1.5, 1.5)
    corridor_candidate_radius_cm = 0.0025
    corridor_obstacles = [
        VascularTreeSim._DemandForbiddenSegment(
            SVector(0.56, 1.4, 1.5), SVector(0.56, 1.51, 1.5),
            0.01, false, false),
        VascularTreeSim._DemandForbiddenSegment(
            SVector(0.64, 1.49, 1.5), SVector(0.64, 1.6, 1.5),
            0.01, false, false),
    ]
    corridor_territory = (point, radius_cm) ->
        1.4 + radius_cm <= point[2] <= 1.6 - radius_cm &&
        abs(point[3] - 1.5) <= 0.006
    corridor_offset_diagnostics = Ref{Any}(nothing)
    @test VascularTreeSim._offset_demand_collision_path(
        offset_origin, SVector{3, Float64}[corridor_junction],
        offset_domain, Set{SVector{3, Float64}}(),
        2.0 * corridor_candidate_radius_cm;
        forbidden_segments=corridor_obstacles,
        candidate_radius_cm=corridor_candidate_radius_cm,
        territory_clearance=corridor_territory,
        diagnostics_ref=corridor_offset_diagnostics) === nothing
    corridor_graph = build_domain_graph(
        voxel_mask_points(offset_domain), offset_domain; k=26)
    corridor_subvoxel_routes = Ref(0)
    corridor_targets = [
        corridor_junction[1] corridor_junction[2] - 0.01 corridor_junction[3]
        corridor_junction[1] corridor_junction[2] + 0.01 corridor_junction[3]
    ]
    corridor_path, corridor_used_fallback, corridor_used_graph,
        corridor_route_offset, corridor_endpoint_offset =
        VascularTreeSim._legal_demand_group_path(
            offset_domain, offset_origin, corridor_targets,
            [1, 2], corridor_junction;
            routing_graph=corridor_graph,
            forbidden_positions=Set{SVector{3, Float64}}(),
            forbidden_graph_nodes=Set(1:length(corridor_graph.points)),
            forbidden_segments=corridor_obstacles,
            collision_clearance_cm=2.0 * corridor_candidate_radius_cm,
            territory_clearance=corridor_territory,
            preserve_endpoint=true,
            compact_lumen_subvoxel_route_ref=corridor_subvoxel_routes,
            maximum_demand_endpoint_offset_cm=0.0536)
    @test corridor_used_fallback
    @test corridor_used_graph
    @test corridor_subvoxel_routes[] == 1
    @test corridor_route_offset > 0.0
    @test corridor_endpoint_offset == 0.0
    @test last(corridor_path) == corridor_junction
    @test all(corridor_territory(point, corridor_candidate_radius_cm)
        for point in vcat(SVector{3, Float64}[offset_origin], corridor_path))
    @test VascularTreeSim._demand_path_has_clearance(
        offset_origin, corridor_path,
        corridor_obstacles, corridor_candidate_radius_cm)

    generated_lumen_obstacle = VascularTreeSim._DemandForbiddenSegment(
        compact_lumen_obstacle.start, compact_lumen_obstacle.stop,
        compact_lumen_obstacle.radius_cm, false, true)
    @test_throws ErrorException VascularTreeSim._legal_demand_group_path(
        offset_domain, offset_origin, compact_lumen_target,
        [1], SVector(compact_lumen_target[1, :]...);
        routing_graph=build_domain_graph(
            voxel_mask_points(offset_domain), offset_domain; k=26),
        forbidden_positions=Set{SVector{3, Float64}}(),
        forbidden_segments=[generated_lumen_obstacle],
        collision_clearance_cm=0.1,
        territory_clearance=compact_lumen_territory,
        territory_site=offset_origin,
        compact_lumen_territory_exception_ref=Ref(0))

    junction_obstacle = [
        (offset_origin, offset_origin + SVector(0.2, 0.0, 0.0), 0.025),
    ]
    @test VascularTreeSim._demand_path_has_clearance(
        offset_origin,
        [offset_origin + SVector(0.0, 0.2, 0.0)],
        junction_obstacle, 0.025)
    @test !VascularTreeSim._demand_path_has_clearance(
        offset_origin,
        [offset_origin + SVector(0.0, 0.02, 0.0)],
        junction_obstacle, 0.025)
    @test !VascularTreeSim._demand_path_has_clearance(
        offset_origin,
        [offset_origin + SVector(0.2, 0.0, 0.0)],
        junction_obstacle, 0.025)

    coincident_targets = [
        0.5 1.5 1.5
        2.5 1.5 1.5
    ]
    coincident_chunk = VascularTreeSim._build_demand_conditioned_subdivision_chunk(
        offset_origin, coincident_targets, 1:2;
        domain=offset_domain,
        routing_graph=build_domain_graph(voxel_mask_points(offset_domain), offset_domain; k=26),
        target_diameter_cm=0.05)
    @test coincident_chunk.counts[1] == 2
    @test coincident_chunk.local_demand_outlets == 1
    @test coincident_chunk.displaced_demand_endpoints == 1
    @test coincident_chunk.max_demand_endpoint_offset_cm >= 0.05 * (1.0 - 1e-12)
    @test maximum(length, coincident_chunk.children) <= 2

    near_local_targets = [
        0.52 1.5 1.5
        2.5  1.5 1.5
    ]
    near_local_chunk = VascularTreeSim._build_demand_conditioned_subdivision_chunk(
        offset_origin, near_local_targets, 1:2;
        domain=offset_domain,
        routing_graph=build_domain_graph(
            voxel_mask_points(offset_domain), offset_domain; k=26),
        target_diameter_cm=0.05)
    @test near_local_chunk.counts[1] == 2
    @test near_local_chunk.local_demand_outlets == 1
    @test near_local_chunk.displaced_demand_endpoints == 1
    @test near_local_chunk.max_demand_endpoint_offset_cm > 0.0
    @test maximum(length, near_local_chunk.children) <= 2

    coincident_group_targets = [
        0.5 1.5 1.5
        2.5 0.5 0.5
        2.5 1.5 1.5
        2.5 2.5 2.5
    ]
    coincident_group_chunk =
        VascularTreeSim._build_demand_conditioned_subdivision_chunk(
            offset_origin, coincident_group_targets, 1:4;
            domain=offset_domain,
            routing_graph=build_domain_graph(
                voxel_mask_points(offset_domain), offset_domain; k=26),
            target_diameter_cm=0.05)
    @test coincident_group_chunk.counts[1] == 4
    @test coincident_group_chunk.local_demand_outlets >= 1
    @test coincident_group_chunk.displaced_demand_endpoints >= 1
    @test maximum(length, coincident_group_chunk.children) <= 2
end

@testset "Covered graph endpoint replaces a rejected terminal snap" begin
    spacing = SVector(0.1, 0.1, 0.1)
    mask = trues(3, 14, 3)
    origin = SVector(-0.15, -0.15, -0.15)
    dummy_points = reshape([0.0, 0.0, 0.0], 1, 3)
    dummy_normals = reshape([1.0, 0.0, 0.0], 1, 3)
    dummy_grid = VascularTreeSim._build_point_grid(
        dummy_points, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    domain = VoxelShellDomain(
        mask, origin, spacing, SVector(0.0, 0.5, 0.0),
        dummy_points, dummy_normals,
        Matrix{Float64}[], Matrix{Float64}[],
        dummy_grid, VascularTreeSim.PointCloudGrid[])

    # The nearest graph node is beyond the demand sample. Snapping back from
    # y=1.0 to y=0.9 exactly retraces the incoming route, while the graph node
    # itself already supplies the sample within the 0.15 cm coverage radius.
    graph_points = [0.0 0.0 0.0; 0.0 1.0 0.0]
    coverage_points = reshape([0.0, 0.9, 0.0], 1, 3)
    tree = growth_tree_from_seed(
        "TerminalSnapFallback", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.02)
    _, _, stats = grow_trees_mcp!(
        Dict("TerminalSnapFallback" => tree), domain;
        coverage_points_cm=coverage_points,
        graph_points_cm=graph_points,
        effective_supply_radius_cm=0.15,
        capillary_diameter_cm=0.02,
        max_new_branches_per_tree=1,
        graph_neighbors=1,
        min_frontier_separation_cm=0.0,
        max_path_nodes=8,
        frontier_batch=1,
        max_segment_length_cm=0.1,
        snap_terminal_to_target=true,
        max_terminal_snap_cm=0.2,
        use_gpu=false,
        component_reachability=false,
        precompute_target_graph_indices=true)
    @test stats["__global__"].added == 1
    @test stats["__global__"].terminal_snap_fallback_attempted == 1
    @test stats["__global__"].terminal_snap_fallback_accepted == 1
    @test maximum(point[2] for point in tree.vertices) ≈ 1.0 atol=1e-12
    snap_fallback_tip = only(VascularTreeSim._branch_terminals(tree))
    @test tree.vertices[snap_fallback_tip][2] ≈ 1.0 atol=1e-12
    @test tree_topology_audit(tree).valid

    # Both samples are selected from the same frozen batch. The first route
    # passes through the second sample's graph node, so the exact live-index
    # recheck must suppress the now-redundant second proposal.
    batch_graph_points = [
        0.0 0.0 0.0
        0.0 0.5 0.0
        0.0 1.0 0.0
    ]
    batch_coverage_points = [0.0 0.95 0.0; 0.0 0.45 0.0]
    batch_tree = growth_tree_from_seed(
        "BatchFreshness", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.02)
    _, _, batch_stats = grow_trees_mcp!(
        Dict("BatchFreshness" => batch_tree), domain;
        coverage_points_cm=batch_coverage_points,
        graph_points_cm=batch_graph_points,
        effective_supply_radius_cm=0.08,
        capillary_diameter_cm=0.02,
        max_new_branches_per_tree=2,
        graph_neighbors=2,
        min_frontier_separation_cm=0.0,
        max_path_nodes=8,
        frontier_batch=2,
        max_segment_length_cm=0.1,
        use_gpu=false,
        component_reachability=false,
        precompute_target_graph_indices=true)
    @test batch_stats["__global__"].added == 1
    @test batch_stats["__global__"].newly_covered_frontiers_skipped >= 1
    @test tree_topology_audit(batch_tree).valid
end

@testset "Hydraulic growth guards" begin
    spacing = SVector(0.1, 0.1, 0.1)
    mask = trues(30, 3, 3)
    origin = SVector(0.0, 0.0, 0.0)
    dummy_points = reshape([0.0, 0.0, 0.0], 1, 3)
    dummy_normals = reshape([1.0, 0.0, 0.0], 1, 3)
    dummy_grid = VascularTreeSim._build_point_grid(dummy_points, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    domain = VoxelShellDomain(
        mask, origin, spacing, SVector(1.5, 0.15, 0.15),
        dummy_points, dummy_normals,
        Matrix{Float64}[], Matrix{Float64}[],
        dummy_grid, VascularTreeSim.PointCloudGrid[])

    graph_points = coverage_target_points(domain; stride=1)
    coverage_points = reshape([2.95, 0.15, 0.15], 1, 3)

    free_tree = growth_tree_from_seed("HydraulicFree", SVector(0.05, 0.15, 0.15);
        terminal_diameter_cm=8e-4)
    _, _, free_stats = grow_trees_mcp!(Dict("HydraulicFree" => free_tree), domain;
        coverage_points_cm=coverage_points,
        graph_points_cm=graph_points,
        effective_supply_radius_cm=0.0,
        capillary_diameter_cm=8e-4,
        max_new_branches_per_tree=1,
        graph_neighbors=6,
        min_frontier_separation_cm=0.0,
        max_path_nodes=100,
        frontier_batch=1,
        smooth_passes=0,
        spline_density=1,
        max_segment_length_cm=0.1,
        graph_jitter_cm=0.0,
        use_gpu=false,
        component_reachability=false)
    @test free_stats["__global__"].added == 1
    @test free_stats["__global__"].coverage_points == 1
    @test free_stats["HydraulicFree"].initial_territory_points == 1
    @test free_stats["HydraulicFree"].territory_points == 1
    @test free_stats["HydraulicFree"].territory_fraction == 1.0
    @test free_stats["HydraulicFree"].branch_cap == 1
    @test free_stats["HydraulicFree"].branch_cap_fraction == 1.0
    @test free_stats["HydraulicFree"].territory_prior_fraction == 1.0

    guarded_tree = growth_tree_from_seed("HydraulicGuarded", SVector(0.05, 0.15, 0.15);
        terminal_diameter_cm=8e-4)
    outdir = mktempdir()
    progress_csv = joinpath(outdir, "progress.csv")
    _, _, guarded_stats = grow_trees_mcp!(Dict("HydraulicGuarded" => guarded_tree), domain;
        coverage_points_cm=coverage_points,
        graph_points_cm=graph_points,
        effective_supply_radius_cm=0.0,
        capillary_diameter_cm=8e-4,
        max_new_branches_per_tree=1,
        graph_neighbors=6,
        min_frontier_separation_cm=0.0,
        max_path_nodes=100,
        frontier_batch=1,
        smooth_passes=0,
        spline_density=1,
        max_segment_length_cm=0.1,
        graph_jitter_cm=0.0,
        use_gpu=false,
        component_reachability=false,
        hydraulic_reference_length_cm=1.0,
        max_new_branch_resistance_rel=0.5,
        progress_csv_path=progress_csv)
    @test guarded_stats["__global__"].added == 0
    progress_text = read(progress_csv, String)
    @test occursin("hydraulic_rejected", progress_text)
    @test occursin(",1,", progress_text)

    path_guarded_tree = growth_tree_from_seed("PathGuarded", SVector(0.05, 0.15, 0.15);
        terminal_diameter_cm=8e-4)
    _, _, path_guarded_stats = grow_trees_mcp!(Dict("PathGuarded" => path_guarded_tree), domain;
        coverage_points_cm=coverage_points,
        graph_points_cm=graph_points,
        effective_supply_radius_cm=0.0,
        capillary_diameter_cm=8e-4,
        max_new_branches_per_tree=1,
        graph_neighbors=6,
        min_frontier_separation_cm=0.0,
        max_path_nodes=100,
        frontier_batch=1,
        smooth_passes=0,
        spline_density=1,
        max_segment_length_cm=0.1,
        graph_jitter_cm=0.0,
        use_gpu=false,
        component_reachability=false,
        hydraulic_reference_length_cm=1.0,
        max_terminal_path_length_cm=0.5)
    @test path_guarded_stats["__global__"].added == 0
end

@testset "Hydraulic ranking changes branch choice" begin
    spacing = SVector(0.1, 0.1, 0.1)
    mask = trues(30, 15, 3)
    origin = SVector(0.0, 0.0, 0.0)
    dummy_points = reshape([0.0, 0.0, 0.0], 1, 3)
    dummy_normals = reshape([1.0, 0.0, 0.0], 1, 3)
    dummy_grid = VascularTreeSim._build_point_grid(dummy_points, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    domain = VoxelShellDomain(
        mask, origin, spacing, SVector(1.5, 0.75, 0.15),
        dummy_points, dummy_normals,
        Matrix{Float64}[], Matrix{Float64}[],
        dummy_grid, VascularTreeSim.PointCloudGrid[])
    graph_points = coverage_target_points(domain; stride=1)
    coverage_points = [
        0.05 1.05 0.15
        2.05 1.15 0.15
    ]

    function trunk_tree(name)
        tree = growth_tree_from_seed(name, SVector(0.05, 0.05, 0.15);
            terminal_diameter_cm=8e-4)
        @test VascularTreeSim._add_branch_path!(tree, tree.root_vertex,
            [SVector(2.05, 0.05, 0.15)];
            max_segment_length_cm=0.1)
        return tree
    end

    function side_leaf_x(tree)
        xs = [tree.vertices[v][1] for v in eachindex(tree.vertices)
            if isempty(tree.children[v]) && tree.vertices[v][2] > 0.5]
        @test length(xs) == 1
        return only(xs)
    end

    far_first = trunk_tree("FarFirst")
    grow_trees_mcp!(Dict("FarFirst" => far_first), domain;
        coverage_points_cm=coverage_points,
        graph_points_cm=graph_points,
        effective_supply_radius_cm=0.0,
        capillary_diameter_cm=8e-4,
        max_new_branches_per_tree=1,
        graph_neighbors=6,
        min_frontier_separation_cm=0.0,
        max_path_nodes=100,
        frontier_batch=1,
        frontier_candidate_factor=2,
        smooth_passes=0,
        spline_density=1,
        max_segment_length_cm=0.1,
        graph_jitter_cm=0.0,
        use_gpu=false,
        component_reachability=false)

    flow_ranked = trunk_tree("FlowRanked")
    grow_trees_mcp!(Dict("FlowRanked" => flow_ranked), domain;
        coverage_points_cm=coverage_points,
        graph_points_cm=graph_points,
        effective_supply_radius_cm=0.0,
        capillary_diameter_cm=8e-4,
        max_new_branches_per_tree=1,
        graph_neighbors=6,
        min_frontier_separation_cm=0.0,
        max_path_nodes=100,
        frontier_batch=1,
        frontier_candidate_factor=2,
        hydraulic_cost_weight=1.0,
        hydraulic_rank_candidate_factor=2,
        hydraulic_existing_path_weight=10.0,
        smooth_passes=0,
        spline_density=1,
        max_segment_length_cm=0.1,
        graph_jitter_cm=0.0,
        use_gpu=false,
        component_reachability=false)

    @test side_leaf_x(far_first) > 1.0
    @test side_leaf_x(flow_ranked) < 1.0
end

@testset "Coverage p95 stop permits disabled max criterion" begin
    spacing = SVector(0.1, 0.1, 0.1)
    mask = trues(5, 1, 1)
    origin = SVector(0.0, 0.0, 0.0)
    dummy_points = reshape([0.0, 0.0, 0.0], 1, 3)
    dummy_normals = reshape([1.0, 0.0, 0.0], 1, 3)
    dummy_grid = VascularTreeSim._build_point_grid(dummy_points, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    domain = VoxelShellDomain(
        mask, origin, spacing, SVector(0.25, 0.05, 0.05),
        dummy_points, dummy_normals,
        Matrix{Float64}[], Matrix{Float64}[],
        dummy_grid, VascularTreeSim.PointCloudGrid[])
    graph_points = coverage_target_points(domain; stride=1)
    tree = growth_tree_from_seed("CoverageOnly", SVector(0.05, 0.05, 0.05);
        terminal_diameter_cm=8e-4)

    _, _, stats = grow_trees_mcp!(Dict("CoverageOnly" => tree), domain;
        coverage_points_cm=graph_points,
        graph_points_cm=graph_points,
        effective_supply_radius_cm=0.0,
        capillary_diameter_cm=8e-4,
        max_new_branches_per_tree=5,
        graph_neighbors=2,
        min_frontier_separation_cm=0.0,
        max_path_nodes=10,
        target_p95_distance_cm=0.01,
        target_max_distance_cm=Inf,
        frontier_batch=1,
        smooth_passes=0,
        spline_density=1,
        max_segment_length_cm=0.1,
        graph_jitter_cm=0.0,
        use_gpu=false,
        component_reachability=false)

    @test stats["CoverageOnly"].added == 1
    @test stats["__global__"].branch_cap_unfilled == 4
    @test stats["__global__"].p95 <= 0.01
    @test stats["__global__"].coverage_goal_reached
    @test stats["__global__"].stop_reason == "coverage_goal_reached"

    count_mask = trues(5, 5, 1)
    count_domain = VoxelShellDomain(
        count_mask, origin, spacing, SVector(0.25, 0.25, 0.05),
        dummy_points, dummy_normals,
        Matrix{Float64}[], Matrix{Float64}[],
        dummy_grid, VascularTreeSim.PointCloudGrid[])
    count_graph = coverage_target_points(count_domain; stride=1)
    count_targets = [
        0.45 0.45 0.05
        0.45 0.05 0.05
        0.05 0.45 0.05
        0.25 0.45 0.05
    ]
    count_tree = growth_tree_from_seed("CountCompletion", SVector(0.05, 0.05, 0.05);
        terminal_diameter_cm=8e-4)
    _, _, count_stats = grow_trees_mcp!(Dict("CountCompletion" => count_tree), count_domain;
        coverage_points_cm=count_targets,
        graph_points_cm=count_graph,
        effective_supply_radius_cm=0.0,
        capillary_diameter_cm=8e-4,
        max_new_branches_per_tree=3,
        graph_neighbors=4,
        min_frontier_separation_cm=0.0,
        max_path_nodes=10,
        target_p95_distance_cm=10.0,
        target_max_distance_cm=Inf,
        stop_on_coverage_goal=false,
        frontier_batch=1,
        smooth_passes=0,
        spline_density=1,
        max_segment_length_cm=0.1,
        graph_jitter_cm=0.0,
        use_gpu=false,
        component_reachability=false)
    @test count_stats["CountCompletion"].added == 3
    @test count_stats["__global__"].branch_cap_unfilled == 0
    @test count_stats["__global__"].coverage_goal_reached
    @test !count_stats["__global__"].stop_on_coverage_goal
    @test count_stats["__global__"].stop_reason == "branch_cap_reached_with_coverage"
end

@testset "Initial territory bootstrap prevents seed starvation" begin
    spacing = SVector(0.1, 0.1, 0.1)
    mask = trues(35, 3, 3)
    origin = SVector(0.0, 0.0, 0.0)
    dummy_points = reshape([0.0, 0.0, 0.0], 1, 3)
    dummy_normals = reshape([1.0, 0.0, 0.0], 1, 3)
    dummy_grid = VascularTreeSim._build_point_grid(dummy_points, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    domain = VoxelShellDomain(
        mask, origin, spacing, SVector(1.75, 0.15, 0.15),
        dummy_points, dummy_normals,
        Matrix{Float64}[], Matrix{Float64}[],
        dummy_grid, VascularTreeSim.PointCloudGrid[])
    graph_points = coverage_target_points(domain; stride=1)
    coverage_points = [
        2.85 0.15 0.15
        2.95 0.15 0.15
        3.05 0.15 0.15
        3.15 0.15 0.15
    ]

    function two_seed_trees()
        return Dict(
            "AStarved" => growth_tree_from_seed("AStarved", SVector(2.90, 0.15, 0.15);
                terminal_diameter_cm=8e-4),
            "ZDominant" => growth_tree_from_seed("ZDominant", SVector(0.05, 0.15, 0.15);
                terminal_diameter_cm=8e-4),
        )
    end

    base_trees = two_seed_trees()
    _, _, base_stats = grow_trees_mcp!(base_trees, domain;
        coverage_points_cm=coverage_points,
        graph_points_cm=graph_points,
        effective_supply_radius_cm=0.0,
        capillary_diameter_cm=8e-4,
        max_new_branches_per_tree=Dict("AStarved" => 3, "ZDominant" => 1),
        graph_neighbors=6,
        min_frontier_separation_cm=0.0,
        max_path_nodes=100,
        frontier_batch=2,
        smooth_passes=0,
        spline_density=1,
        max_segment_length_cm=0.1,
        graph_jitter_cm=0.0,
        use_gpu=false,
        component_reachability=false,
        territory_weights=Dict("AStarved" => 0.01, "ZDominant" => 1.0))
    @test base_stats["AStarved"].initial_territory_points == 0
    @test base_stats["AStarved"].added == 0

    boot_trees = two_seed_trees()
    _, _, boot_stats = grow_trees_mcp!(boot_trees, domain;
        coverage_points_cm=coverage_points,
        graph_points_cm=graph_points,
        effective_supply_radius_cm=0.0,
        capillary_diameter_cm=8e-4,
        max_new_branches_per_tree=Dict("AStarved" => 3, "ZDominant" => 1),
        graph_neighbors=6,
        min_frontier_separation_cm=0.0,
        max_path_nodes=100,
        frontier_batch=2,
        smooth_passes=0,
        spline_density=1,
        max_segment_length_cm=0.1,
        graph_jitter_cm=0.0,
        use_gpu=false,
        component_reachability=false,
        territory_weights=Dict("AStarved" => 0.01, "ZDominant" => 1.0),
        min_initial_territory_fraction=1.0,
        max_initial_territory_points_per_tree=4,
        maintain_initial_territory_floor=true)
    @test boot_stats["AStarved"].initial_territory_points > 0
    @test boot_stats["AStarved"].territory_bootstrap_points > 0
    @test boot_stats["AStarved"].territory_points >= boot_stats["AStarved"].territory_floor_points
    @test boot_stats["AStarved"].territory_floor_maintenance_points > 0
    @test boot_stats["AStarved"].added > 0
end

@testset "Adaptive branch caps follow reachable territory" begin
    spacing = SVector(0.1, 0.1, 0.1)
    mask = trues(35, 3, 3)
    origin = SVector(0.0, 0.0, 0.0)
    dummy_points = reshape([0.0, 0.0, 0.0], 1, 3)
    dummy_normals = reshape([1.0, 0.0, 0.0], 1, 3)
    dummy_grid = VascularTreeSim._build_point_grid(dummy_points, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    domain = VoxelShellDomain(
        mask, origin, spacing, SVector(1.75, 0.15, 0.15),
        dummy_points, dummy_normals,
        Matrix{Float64}[], Matrix{Float64}[],
        dummy_grid, VascularTreeSim.PointCloudGrid[])
    graph_points = coverage_target_points(domain; stride=1)
    coverage_points = [
        2.75 0.15 0.15
        2.85 0.25 0.15
        2.95 0.05 0.15
        3.05 0.25 0.15
    ]

    trees = Dict(
        "Local" => growth_tree_from_seed("Local", SVector(2.80, 0.15, 0.15);
            terminal_diameter_cm=8e-4),
        "Remote" => growth_tree_from_seed("Remote", SVector(0.05, 0.15, 0.15);
            terminal_diameter_cm=8e-4),
    )
    _, _, stats = grow_trees_mcp!(trees, domain;
        coverage_points_cm=coverage_points,
        graph_points_cm=graph_points,
        effective_supply_radius_cm=0.0,
        capillary_diameter_cm=8e-4,
        max_new_branches_per_tree=Dict("Local" => 1, "Remote" => 3),
        adaptive_branch_caps=true,
        graph_neighbors=6,
        min_frontier_separation_cm=0.0,
        max_path_nodes=100,
        frontier_batch=2,
        smooth_passes=0,
        spline_density=1,
        max_segment_length_cm=0.1,
        graph_jitter_cm=0.0,
        use_gpu=false,
        component_reachability=false)

    @test stats["__global__"].adaptive_branch_caps
    @test stats["Local"].initial_branch_cap == 1
    @test stats["Local"].branch_cap > stats["Local"].initial_branch_cap
    @test stats["Local"].added > 1
    @test stats["Remote"].branch_cap == 0
end
