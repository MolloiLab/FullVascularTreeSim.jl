@testset "Flow exports" begin
    @test isnothing(VascularTreeSim._require_gpu_backend(false, false))
    @test isnothing(VascularTreeSim._require_gpu_backend(true, true))
    backend_error = try
        VascularTreeSim._require_gpu_backend(true, false)
        nothing
    catch exception
        exception
    end
    @test backend_error isa ErrorException
    @test occursin("using CUDA", sprint(showerror, backend_error))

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
    separation_audit = VascularTreeSim._minimum_site_separation([
        0.0 0.0 0.0
        2.0 0.0 0.0
        0.0 0.5 0.0
    ])
    @test separation_audit.distance_cm == 0.5
    @test (separation_audit.first_site, separation_audit.second_site) == (1, 3)
    duplicate_separation = VascularTreeSim._minimum_site_separation([
        0.0 0.0 0.0
        0.0 0.0 0.0
    ])
    @test duplicate_separation.distance_cm == 0.0
    @test VascularTreeSim._minimum_site_separation(
        reshape([1.0, 2.0, 3.0], 1, 3)).distance_cm == Inf

    frontier_distances = [3.0, 1.0, 2.0]
    frontier_owners = ones(Int, 3)
    frontier_points = [
        3.0 0.0 0.0
        1.0 0.0 0.0
        2.0 0.0 0.0
    ]
    nearest_frontiers = VascularTreeSim._choose_competitive_frontiers_by_tree(
        frontier_distances, frontier_owners, frontier_points;
        max_targets_by_tree=[2], min_separation_cm=0.0,
        effective_supply_radius_cm=0.0, weights=[1.0],
        require_uncovered=false, priority=:nearest)
    @test nearest_frontiers == [[2, 3]]
    farthest_frontiers = VascularTreeSim._choose_competitive_frontiers_by_tree(
        frontier_distances, frontier_owners, frontier_points;
        max_targets_by_tree=[2], min_separation_cm=0.0,
        effective_supply_radius_cm=0.0, weights=[1.0],
        require_uncovered=false, priority=:farthest)
    @test farthest_frontiers == [[1, 3]]
    @test_throws ErrorException VascularTreeSim._choose_competitive_frontiers_by_tree(
        frontier_distances, frontier_owners, frontier_points;
        max_targets_by_tree=[1], min_separation_cm=0.0,
        effective_supply_radius_cm=0.0, weights=[1.0],
        priority=:invalid)

    partition_sites = [
        -1.0 0.0 0.0
         1.0 0.0 0.0
    ]
    partition_queries = [
        -1.0 0.0 0.0
        -0.9 0.0 0.0
         0.0 0.0 0.0
         1.0 0.0 0.0
    ]
    exact_partition = VascularTreeSim._exact_nearest_site_partition_cpu(
        partition_queries, partition_sites)
    @test exact_partition.owners == Int32[1, 1, 1, 2]
    @test exact_partition.counts == [3, 1]
    @test exact_partition.distances2 ≈ [0.0, 0.01, 1.0, 0.0]
    @test exact_partition.backend == :cpu

    audit_tree = growth_tree_from_seed(
        "LocalCapacityAudit", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.01)
    @test VascularTreeSim._add_branch_path!(
        audit_tree, audit_tree.root_vertex,
        [SVector(-1.0, 0.0, 0.0)]; max_segment_length_cm=1.0)
    @test VascularTreeSim._add_branch_path!(
        audit_tree, audit_tree.root_vertex,
        [SVector(1.0, 0.0, 0.0)]; max_segment_length_cm=1.0)
    before_audit = deepcopy(audit_tree)
    failed_audit = VascularTreeSim._growth_terminal_capacity_audit(
        Dict("LocalCapacityAudit" => audit_tree),
        ["LocalCapacityAudit"], partition_queries, 2;
        use_gpu=false)
    @test !failed_audit.ready
    @test failed_audit.minimum_load == 1
    @test failed_audit.maximum_load == 3
    @test failed_audit.overloaded_terminals == 1
    @test failed_audit.overload_excess_targets == 1
    @test failed_audit.cpu_confirmed
    @test audit_tree.vertices == before_audit.vertices
    @test audit_tree.segment_start == before_audit.segment_start
    @test audit_tree.segment_end == before_audit.segment_end
    @test audit_tree.segment_diameter_cm == before_audit.segment_diameter_cm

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
    empty_points = zeros(Float64, 0, 3)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("EmptyCoverage" => growth_tree_from_seed(
            "EmptyCoverage", SVector(0.0, 0.0, 0.0);
            terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=empty_points,
        graph_points_cm=dummy_points,
        use_gpu=false)
    @test_throws ErrorException grow_trees_mcp!(
        Dict("EmptyRoute" => growth_tree_from_seed(
            "EmptyRoute", SVector(0.0, 0.0, 0.0);
            terminal_diameter_cm=8e-4)),
        nothing;
        coverage_points_cm=dummy_points,
        graph_points_cm=empty_points,
        use_gpu=false)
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

    cube_mask = trues(21, 21, 21)
    cube_domain = VoxelShellDomain(
        cube_mask,
        SVector(-1.05, -1.05, -1.05),
        SVector(0.1, 0.1, 0.1),
        SVector(0.0, 0.0, 0.0),
        domain.outer_surface_points,
        domain.outer_surface_normals,
        domain.cavity_surface_points,
        domain.cavity_surface_normals,
        domain.outer_query_grid,
        domain.cavity_query_grids)
    completed_bcc = sample_domain_points(cube_domain, 32; method=:bcc)
    completed_bcc_repeat = sample_domain_points(cube_domain, 32; method=:bcc)
    @test completed_bcc == completed_bcc_repeat
    minimum_pair_distance_cm = minimum(
        sqrt(sum(abs2, completed_bcc[i, axis] - completed_bcc[j, axis]
                 for axis in 1:3))
        for i in 1:31 for j in (i + 1):32)
    @test minimum_pair_distance_cm > maximum(cube_domain.spacing_cm)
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

    # A CUDA positive is only advisory: the CPU predicate must confirm the
    # overlap before rejecting and rolling back the transaction.
    advisory_screen =
        (query_starts, query_stops, query_radii, pair_query, pair_obstacle) ->
            trues(length(pair_query))
    advisory_tree = murray_expansion_unit_tree(0.0021)
    advisory_index = build_segment_index(advisory_tree; cell_size=0.1)
    advisory_before = tree_snapshot(advisory_tree)
    advisory_rejection = Ref{Any}(nothing)
    @test !VascularTreeSim._add_branch_path!(
        advisory_tree, expansion_anchor,
        [SVector(0.9995, -0.02, 0.0)];
        max_segment_length_cm=1.0,
        segment_index=advisory_index,
        gpu_post_murray_pair_screen=advisory_screen,
        gpu_obstacle_segment_count=3,
        rejection_reason_ref=advisory_rejection)
    @test advisory_rejection[].reason == :murray_radius_expansion_overlap
    @test tree_snapshot(advisory_tree) == advisory_before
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

    # A CUDA negative is a clearance certificate only for unchanged mirrored
    # obstacles. The real kernel uses an inflated Float64 threshold and has
    # adversarial boundary checks in validate_gpu_growth_batch.jl.
    certified_pair_count = Ref(0)
    negative_certificate =
        (query_starts, query_stops, query_radii, pair_query, pair_obstacle) -> begin
            certified_pair_count[] += length(pair_query)
            falses(length(pair_query))
        end
    certified_clear = murray_expansion_unit_tree(0.0024)
    certified_index = build_segment_index(certified_clear; cell_size=0.1)
    @test VascularTreeSim._add_branch_path!(
        certified_clear, expansion_anchor,
        [SVector(0.9995, -0.02, 0.0)];
        max_segment_length_cm=1.0,
        segment_index=certified_index,
        gpu_post_murray_pair_screen=negative_certificate,
        gpu_obstacle_segment_count=3)
    @test certified_pair_count[] > 0
    @test tree_snapshot(certified_clear) == tree_snapshot(expansion_clear)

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
    prefix_rejection = Ref{Any}(nothing)
    @test !VascularTreeSim._add_branch_path!(prefix, prefix.root_vertex,
        [SVector(1.0, 0.0, 0.0), SVector(1.0, 1.0, 0.0)];
        max_segment_length_cm=1.0,
        rejection_reason_ref=prefix_rejection)
    @test prefix_rejection[].reason == :would_replace_existing_terminal
    @test length(prefix.segment_start) == 1
    @test prefix.children[prefix.root_vertex] == [first_tip]
    @test isempty(prefix.children[first_tip])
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
    @test buried_endpoint_rejection[].reason ==
        :would_replace_existing_terminal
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

    # Consecutive route edges are two rays of one finite-radius vessel. Their
    # capsules intentionally overlap around the shared waypoint until equal
    # arclength points reach the full radius-sum separation. This replays the
    # ordinary near-right-angle elbow that stopped the million-demand capacity
    # route; trimming only the outgoing edge by one diameter falsely rejected
    # it by 0.0217 um.
    capacity_route_path = SVector{3, Float64}[
        SVector(-16.231389822674856, 3.208367899999997, 66.60620964833444),
        SVector(-16.231389822674856, 3.1750345666666635, 66.60620964833444),
        SVector(-16.231389822674856, 3.1417012333333294, 66.60620964833444),
        SVector(-16.231389822674856, 3.1083678999999957, 66.60620964833444),
        SVector(-16.198056489341525, 3.0750345666666634, 66.60620964833444),
        SVector(-16.16472315600819, 3.04170123333333, 66.60620964833444),
        SVector(-16.131389822674855, 3.008367899999998, 66.60620964833444),
        SVector(-16.098056489341523, 2.975034566666664, 66.60620964833444),
        SVector(-16.064723156008185, 2.9417012333333306, 66.60620964833444),
        SVector(-16.031389822674853, 2.9083678999999965, 66.60620964833444),
        SVector(-15.998056489341522, 2.875034566666664, 66.60620964833444),
        SVector(-15.964723156008187, 2.841701233333331, 66.60620964833444),
        SVector(-15.931389822674856, 2.8083678999999986, 66.60620964833444),
        SVector(-15.906389822674853, 2.7833678999999982, 66.63120964833445),
        SVector(-15.881389822674855, 2.758367899999998, 66.65620964833445),
        SVector(-15.856389822674856, 2.7333678999999975, 66.68120964833446),
        SVector(-15.831389822674854, 2.708367899999997, 66.70620964833445),
        SVector(-15.798056489341521, 2.6750345666666635, 66.70620964833445),
        SVector(-15.764723156008188, 2.64170123333333, 66.70620964833445),
        SVector(-15.731389822674855, 2.6083678999999957, 66.70620964833445),
        SVector(-15.731389822674855, 2.558367899999997, 66.70620964833445),
        SVector(-15.731389822674855, 2.508367899999998, 66.70620964833445),
        SVector(-15.706389822674854, 2.4833678999999975, 66.73120964833446),
        SVector(-15.681389822674856, 2.458367899999997, 66.75620964833445),
        SVector(-15.656389822674855, 2.433367899999997, 66.78120964833444),
        SVector(-15.631389822674855, 2.4083678999999965, 66.80620964833444),
        SVector(-15.610730112344338, 2.4080525381091453, 66.78327515728141),
        SVector(-15.590070402013824, 2.407737176218294, 66.76034066622837),
    ]
    capacity_route_clearance_cm = 0.003232992016497752
    @test VascularTreeSim._growth_direct_connected_edges_are_resolved(
        capacity_route_path[25], capacity_route_path[26],
        capacity_route_path[27], capacity_route_clearance_cm)
    @test VascularTreeSim._growth_path_has_self_clearance(
        capacity_route_path[1], capacity_route_path[2:end],
        0.5 * capacity_route_clearance_cm)

    # A U-turn points both outward rays in the same direction. Its separation
    # length is infinite, so it is duplicated centerline rather than a resolved
    # elbow and remains inadmissible.
    retracing_waypoint = SVector{3, Float64}[
        SVector(0.0, 0.0, 0.0),
        SVector(1.0, 0.0, 0.0),
        SVector(0.0, 0.001, 0.0),
    ]
    @test !VascularTreeSim._growth_direct_connected_edges_are_resolved(
        retracing_waypoint[1], retracing_waypoint[2],
        retracing_waypoint[3], 0.01)
    @test !VascularTreeSim._growth_path_has_self_clearance(
        retracing_waypoint[1], retracing_waypoint[2:end], 0.005)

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
        zeros(Int, 5),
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
    fixed_capacity_rejection = Ref{Any}(nothing)
    @test !VascularTreeSim._add_branch_path!(fixed, fixed_proposal,
        [SVector(0.5, 0.5, 0.0)];
        max_segment_length_cm=1.0,
        rejection_reason_ref=fixed_capacity_rejection)
    @test fixed_capacity_rejection[].reason ===
        :murray_terminal_capacity_exhausted
    @test fixed_capacity_rejection[].root_capacity_saturated
    @test fixed_capacity_rejection[].saturated_segments == [1]
    fixed_capacity_detail =
        only(fixed_capacity_rejection[].fixed_capacity_details)
    @test fixed_capacity_detail.downstream_terminals == 1
    @test fixed_capacity_detail.integer_capacity == 1
    learned_saturated_segments = BitSet()
    learned_excluded_attachments = BitSet()
    @test VascularTreeSim._register_growth_murray_saturation!(
        fixed, fixed_capacity_rejection[], learned_saturated_segments,
        learned_excluded_attachments) == 1
    @test learned_saturated_segments == BitSet((1,))
    @test learned_excluded_attachments ==
        VascularTreeSim._growth_downstream_attachment_segments(fixed, 1)
    scanned_saturated_segments = BitSet()
    scanned_excluded_attachments = BitSet()
    scanned_fixed_capacity =
        VascularTreeSim._register_growth_fixed_capacity_saturation!(
            fixed, scanned_saturated_segments, scanned_excluded_attachments;
            gamma=3.0,
            proximal_gamma=3.0,
            transition_diameter_cm=Inf)
    @test scanned_fixed_capacity.root_capacity_saturated
    @test scanned_fixed_capacity.new_saturated_segments == 1
    @test scanned_fixed_capacity.new_excluded_attachments == 1
    @test scanned_saturated_segments == learned_saturated_segments
    @test scanned_excluded_attachments == learned_excluded_attachments
    scanned_fixed_capacity_repeat =
        VascularTreeSim._register_growth_fixed_capacity_saturation!(
            fixed, scanned_saturated_segments, scanned_excluded_attachments;
            gamma=3.0,
            proximal_gamma=3.0,
            transition_diameter_cm=Inf)
    @test scanned_fixed_capacity_repeat.new_saturated_segments == 0
    @test scanned_fixed_capacity_repeat.new_excluded_attachments == 0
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
    @test VascularTreeSim._shortest_path_astar_candidates!(
        goal_connector_workspace, goal_connector_graph,
        [1], [0.0], [2, 3, 3], [1.0, 5.0, 0.5],
        SVector(10.0, 0.0, 0.0)) == [1, 3]

    # A RouteWorkspace is normally private to one speculative worker. Keep the
    # data structure fail-safe if a future scheduler aliases it: yielding from
    # the edge predicate forces concurrent tasks to contend for one workspace.
    shared_workspace = VascularTreeSim.RouteWorkspace(length(diamond.points))
    shared_paths = Vector{Vector{Int}}(undef, 32)
    @sync for task_index in eachindex(shared_paths)
        Threads.@spawn begin
            shared_paths[task_index] =
                VascularTreeSim._shortest_path_astar_candidates!(
                    shared_workspace, diamond,
                    [1], [0.0], [4], [0.0], diamond.points[4];
                    edge_is_forbidden=(first, second) -> begin
                        yield()
                        false
                    end)
        end
    end
    @test all(path -> path == [1, 2, 4] || path == [1, 3, 4],
              shared_paths)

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
    @test routing_cache.astar_calls == first_astar_calls
    @test routing_cache.successful_route_hits == 1
    @test routing_cache.newly_blocked_edges == first_blocked
    @test routing_cache.reroutes == first_reroutes

    @test VascularTreeSim._distance_segment_segment_cm(
        SVector(0.0, 0.0, 0.0), SVector(1.0, 0.0, 0.0),
        SVector(0.5, -1.0, 0.0), SVector(0.5, 1.0, 0.0)) ≈ 0.0 atol=1e-12
    @test VascularTreeSim._distance_segment_segment_cm(
        SVector(0.0, 0.0, 0.0), SVector(1.0, 0.0, 0.0),
        SVector(0.0, 1.0, 0.0), SVector(1.0, 1.0, 0.0)) ≈ 1.0 atol=1e-12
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

@testset "Terminal snaps are canonicalized before one construction" begin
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

    # The nearest graph node is beyond the demand sample. The exact target lies
    # on the final graph edge, so the route is shortened to y=0.9 instead of
    # appending a retracing edge from y=1.0.
    graph_points = [0.0 0.0 0.0; 0.0 1.0 0.0]
    coverage_points = reshape([0.0, 0.9, 0.0], 1, 3)
    tree = growth_tree_from_seed(
        "TerminalSnapRejected", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.02)
    _, _, stats = grow_trees_mcp!(
        Dict("TerminalSnapRejected" => tree), domain;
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
    @test !isempty(tree.segment_start)
    @test tree.subtree_terminal_count[tree.root_vertex] == 1
    snap_tip = only(VascularTreeSim._branch_terminals(tree))
    @test tree.vertices[snap_tip] == SVector(0.0, 0.9, 0.0)
    @test maximum(point[2] for point in tree.vertices) == 0.9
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

    speculative_tree = growth_tree_from_seed(
        "SpeculativeBatchFreshness", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.02)
    _, _, speculative_stats = grow_trees_mcp!(
        Dict("SpeculativeBatchFreshness" => speculative_tree), domain;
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
        speculative_growth_batch_size=2,
        gpu_growth_conflict_screening=false,
        component_reachability=false,
        precompute_target_graph_indices=true)
    @test speculative_stats["__global__"].added ==
        batch_stats["__global__"].added
    @test speculative_stats["__global__"].p95 ≈
        batch_stats["__global__"].p95 atol=1e-12
    @test speculative_stats["__global__"].speculative_growth_batch_size == 2
    @test speculative_stats["__global__"].speculative_proposals_prepared >= 2
    @test speculative_stats["__global__"].speculative_proposals_deferred >= 1
    @test tree_topology_audit(speculative_tree).valid
end

@testset "Speculative growth finite-radius conflict screening" begin
    anchors = [
        VascularTreeSim.GrowthAnchor(1, 0, SVector(0.0, 0.0, 0.0)),
        VascularTreeSim.GrowthAnchor(2, 0, SVector(0.5, -1.0, 0.0)),
        VascularTreeSim.GrowthAnchor(3, 0, SVector(0.0, 2.0, 0.0)),
    ]
    paths = [
        SVector{3, Float64}[SVector(1.0, 0.0, 0.0)],
        SVector{3, Float64}[SVector(0.5, 1.0, 0.0)],
        SVector{3, Float64}[SVector(1.0, 2.0, 0.0)],
    ]
    conflicts = VascularTreeSim._growth_proposal_conflict_matrix_cpu(
        anchors, paths, 0.01)
    @test conflicts[1, 2]
    @test !conflicts[1, 3]
    @test !conflicts[2, 3]
    @test VascularTreeSim._select_nonconflicting_growth_proposals(conflicts) ==
        [1, 3]

    shared_segment_anchors = [
        VascularTreeSim.GrowthAnchor(0, 7, SVector(0.0, 0.0, 0.0)),
        VascularTreeSim.GrowthAnchor(0, 7, SVector(10.0, 0.0, 0.0)),
    ]
    separated_paths = [
        SVector{3, Float64}[SVector(0.0, 1.0, 0.0)],
        SVector{3, Float64}[SVector(10.0, 1.0, 0.0)],
    ]
    stale_anchor_conflicts =
        VascularTreeSim._growth_proposal_conflict_matrix_cpu(
            shared_segment_anchors, separated_paths, 0.01)
    @test stale_anchor_conflicts[1, 2]
end

@testset "Stale speculative anchors cannot mutate the tree" begin
    tree = growth_tree_from_seed(
        "StaleAnchorGuard", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.02)
    @test VascularTreeSim._add_branch_path!(
        tree, tree.root_vertex,
        SVector{3, Float64}[SVector(1.0, 0.0, 0.0)];
        max_segment_length_cm=1.0,
        max_anchor_gap_cm=0.0,
        enforce_compact_clearance=false)

    stale_anchor = VascularTreeSim.GrowthAnchor(
        0, 1, SVector(0.5, 0.0, 0.0))
    VascularTreeSim._split_segment!(tree, 1, SVector(0.25, 0.0, 0.0))
    vertex_count = length(tree.vertices)
    segment_count = length(tree.segment_start)
    rejection = Ref{Any}(nothing)
    @test !VascularTreeSim._add_branch_path!(
        tree, stale_anchor,
        SVector{3, Float64}[SVector(0.5, 1.0, 0.0)];
        max_segment_length_cm=1.0,
        max_anchor_gap_cm=0.0,
        enforce_compact_clearance=false,
        rejection_reason_ref=rejection)
    @test rejection[].reason === :stale_growth_anchor
    @test length(tree.vertices) == vertex_count
    @test length(tree.segment_start) == segment_count
    @test_throws ErrorException VascularTreeSim._split_segment!(
        tree, 1, SVector(0.75, 1.0, 0.0))
    @test tree_topology_audit(tree).valid
end

@testset "Incremental growth collision cache matches full rebuild" begin
    tree = growth_tree_from_seed(
        "IncrementalCollisionState", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.02)
    state = VascularTreeSim.GrowthCollisionState(tree)
    omitted_append_state = VascularTreeSim.GrowthCollisionState(tree)

    first_commit = Ref{Any}(nothing)
    @test VascularTreeSim._add_branch_path!(
        tree, tree.root_vertex,
        SVector{3, Float64}[SVector(1.0, 0.0, 0.0)];
        max_segment_length_cm=0.25,
        max_anchor_gap_cm=0.0,
        enforce_compact_clearance=false,
        commit_info_ref=first_commit)
    omitted_append_commit = merge(first_commit[], (appended_segments=Int[],))
    VascularTreeSim._update_growth_collision_state!(
        omitted_append_state, tree, omitted_append_commit)
    VascularTreeSim._update_growth_collision_state!(
        state, tree, first_commit[])
    rebuilt = VascularTreeSim.GrowthCollisionState(tree)
    @test omitted_append_state.obstacle_radii_cm ==
        rebuilt.obstacle_radii_cm
    @test state.obstacle_radii_cm == rebuilt.obstacle_radii_cm
    @test state.maximum_obstacle_radius_cm ==
        rebuilt.maximum_obstacle_radius_cm
    @test state.maximum_xcat_radius_cm == rebuilt.maximum_xcat_radius_cm

    first_tip = only(VascularTreeSim._branch_terminals(tree))
    second_commit = Ref{Any}(nothing)
    @test VascularTreeSim._add_branch_path!(
        tree, first_tip,
        SVector{3, Float64}[SVector(1.0, 1.0, 0.0)];
        max_segment_length_cm=0.25,
        max_anchor_gap_cm=0.0,
        enforce_compact_clearance=false,
        commit_info_ref=second_commit)
    @test !isempty(second_commit[].diameter_changed_segments)
    VascularTreeSim._update_growth_collision_state!(
        state, tree, second_commit[])
    rebuilt = VascularTreeSim.GrowthCollisionState(tree)
    @test state.obstacle_radii_cm == rebuilt.obstacle_radii_cm
    @test state.maximum_obstacle_radius_cm ==
        rebuilt.maximum_obstacle_radius_cm
    @test state.maximum_xcat_radius_cm == rebuilt.maximum_xcat_radius_cm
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
    @test occursin("growth_prepare_seconds", progress_text)
    @test occursin("growth_commit_seconds", progress_text)
    @test occursin(",1,", progress_text)
    progress_rows = readlines(progress_csv)
    @test length(progress_rows) >= 2
    @test length(split(progress_rows[1], ',')) ==
        length(split(progress_rows[2], ','))
    @test guarded_stats["__global__"].growth_prepare_seconds >= 0.0
    @test guarded_stats["__global__"].growth_commit_seconds >= 0.0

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

    capacity_tree = growth_tree_from_seed(
        "CapacityCompletion", SVector(0.05, 0.05, 0.05);
        terminal_diameter_cm=8e-4)
    _, _, capacity_stats = grow_trees_mcp!(
        Dict("CapacityCompletion" => capacity_tree), count_domain;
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
        stop_on_coverage_goal=true,
        minimum_predicted_terminals_for_coverage_stop=3,
        frontier_batch=1,
        smooth_passes=0,
        spline_density=1,
        max_segment_length_cm=0.1,
        graph_jitter_cm=0.0,
        use_gpu=false,
        component_reachability=false)
    @test capacity_stats["CapacityCompletion"].added == 3
    @test capacity_stats["__global__"].predicted_terminal_count == 3
    @test capacity_stats["__global__"].minimum_predicted_terminals_for_coverage_stop == 3
    @test capacity_stats["__global__"].coverage_goal_reached
    @test capacity_stats["__global__"].coverage_stop_ready
    @test capacity_stats["__global__"].stop_reason == "coverage_goal_reached"

    insufficient_tree = growth_tree_from_seed(
        "InsufficientCapacity", SVector(0.05, 0.05, 0.05);
        terminal_diameter_cm=8e-4)
    _, _, insufficient_stats = grow_trees_mcp!(
        Dict("InsufficientCapacity" => insufficient_tree), count_domain;
        coverage_points_cm=count_targets,
        graph_points_cm=count_graph,
        effective_supply_radius_cm=0.0,
        capillary_diameter_cm=8e-4,
        max_new_branches_per_tree=1,
        graph_neighbors=4,
        min_frontier_separation_cm=0.0,
        max_path_nodes=10,
        target_p95_distance_cm=10.0,
        target_max_distance_cm=Inf,
        stop_on_coverage_goal=true,
        minimum_predicted_terminals_for_coverage_stop=2,
        frontier_batch=1,
        smooth_passes=0,
        spline_density=1,
        max_segment_length_cm=0.1,
        graph_jitter_cm=0.0,
        use_gpu=false,
        component_reachability=false)
    @test insufficient_stats["__global__"].coverage_goal_reached
    @test !insufficient_stats["__global__"].coverage_stop_ready
    @test insufficient_stats["__global__"].stop_reason ==
        "branch_cap_reached_before_terminal_capacity"

    local_capacity_tree = growth_tree_from_seed(
        "LocalCapacityFailure", SVector(0.05, 0.05, 0.05);
        terminal_diameter_cm=8e-4)
    local_checkpoint_dir = mktempdir()
    _, _, local_capacity_stats = grow_trees_mcp!(
        Dict("LocalCapacityFailure" => local_capacity_tree), count_domain;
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
        stop_on_coverage_goal=true,
        minimum_predicted_terminals_for_coverage_stop=1,
        maximum_nearest_terminal_load_for_coverage_stop=1,
        frontier_batch=1,
        smooth_passes=0,
        spline_density=1,
        max_segment_length_cm=0.1,
        graph_jitter_cm=0.0,
        use_gpu=false,
        component_reachability=false,
        checkpoint_dir=local_checkpoint_dir,
        checkpoint_interval_seconds=1.0e9,
        checkpoint_keep=2)
    local_global = local_capacity_stats["__global__"]
    @test local_global.coverage_goal_reached
    @test !local_global.coverage_stop_ready
    @test !local_global.nearest_terminal_capacity_ready
    @test local_global.nearest_terminal_load_maximum >= 2
    @test local_global.nearest_terminal_overloaded_count >= 1
    @test local_global.stop_reason ==
        "branch_cap_reached_before_local_terminal_capacity"
    local_checkpoint_files = filter(name ->
        startswith(name, "growth_checkpoint_round") && endswith(name, ".jls"),
        readdir(local_checkpoint_dir))
    @test length(local_checkpoint_files) == 1
    local_checkpoint = open(joinpath(
            local_checkpoint_dir, only(local_checkpoint_files)), "r") do io
        Serialization.deserialize(io)
    end
    @test local_checkpoint["schema_version"] == 2
    @test local_checkpoint["checkpoint_scope"] ==
        "diagnostic_tree_snapshot_not_exact_resume"
    @test local_checkpoint["diagnostics"]["trigger"] == "stop"
    @test local_checkpoint["diagnostics"]["stop_reason"] ==
        "branch_cap_reached_before_local_terminal_capacity"
    @test !local_checkpoint["diagnostics"][
        "nearest_terminal_capacity_ready"]

    read_only_audit_tree = growth_tree_from_seed(
        "ReadOnlyLocalAudit", SVector(0.05, 0.05, 0.05);
        terminal_diameter_cm=8e-4)
    @test VascularTreeSim._add_branch_path!(
        read_only_audit_tree, read_only_audit_tree.root_vertex,
        [SVector(0.45, 0.45, 0.05)]; max_segment_length_cm=0.1)
    _, _, read_only_audit_stats = grow_trees_mcp!(
        Dict("ReadOnlyLocalAudit" => read_only_audit_tree), count_domain;
        coverage_points_cm=count_targets,
        graph_points_cm=count_graph,
        effective_supply_radius_cm=10.0,
        capillary_diameter_cm=8e-4,
        max_new_branches_per_tree=3,
        graph_neighbors=4,
        min_frontier_separation_cm=0.0,
        max_path_nodes=10,
        target_p95_distance_cm=10.0,
        target_max_distance_cm=Inf,
        stop_on_coverage_goal=true,
        minimum_predicted_terminals_for_coverage_stop=1,
        maximum_nearest_terminal_load_for_coverage_stop=2,
        frontier_batch=4,
        smooth_passes=0,
        spline_density=1,
        max_segment_length_cm=0.1,
        graph_jitter_cm=0.0,
        use_gpu=false,
        component_reachability=false)
    read_only_audit_global = read_only_audit_stats["__global__"]
    # Coverage already passes, so the capacity diagnostic may not manufacture
    # extra terminals. The realized partition is reported and rejected intact.
    @test read_only_audit_global.added == 0
    @test read_only_audit_global.branch_cap_unfilled == 3
    @test read_only_audit_global.nearest_terminal_load_maximum == 4
    @test !read_only_audit_global.nearest_terminal_capacity_ready
    @test read_only_audit_global.stop_reason ==
        "no_branch_progress_before_local_terminal_capacity"

    empty_cell_tree = growth_tree_from_seed(
        "EmptyCellFailure", SVector(0.05, 0.05, 0.05);
        terminal_diameter_cm=8e-4)
    @test VascularTreeSim._add_branch_path!(
        empty_cell_tree, empty_cell_tree.root_vertex,
        [SVector(0.45, 0.45, 0.05)]; max_segment_length_cm=0.1)
    @test VascularTreeSim._add_branch_path!(
        empty_cell_tree, empty_cell_tree.root_vertex,
        [SVector(0.45, 0.05, 0.05)]; max_segment_length_cm=0.1)
    empty_cell_targets = [
        0.45 0.45 0.05
        0.44 0.44 0.05
    ]
    _, _, empty_cell_stats = grow_trees_mcp!(
        Dict("EmptyCellFailure" => empty_cell_tree), count_domain;
        coverage_points_cm=empty_cell_targets,
        graph_points_cm=count_graph,
        effective_supply_radius_cm=0.0,
        capillary_diameter_cm=8e-4,
        max_new_branches_per_tree=0,
        graph_neighbors=4,
        min_frontier_separation_cm=0.0,
        max_path_nodes=10,
        target_p95_distance_cm=10.0,
        target_max_distance_cm=Inf,
        stop_on_coverage_goal=true,
        minimum_predicted_terminals_for_coverage_stop=1,
        maximum_nearest_terminal_load_for_coverage_stop=2,
        frontier_batch=1,
        smooth_passes=0,
        spline_density=1,
        max_segment_length_cm=0.1,
        graph_jitter_cm=0.0,
        use_gpu=false,
        component_reachability=false)
    empty_cell_global = empty_cell_stats["__global__"]
    @test empty_cell_global.nearest_terminal_empty_count == 1
    @test empty_cell_global.nearest_terminal_capacity_cpu_confirmed
    @test empty_cell_global.stop_reason == "empty_nearest_terminal_cells"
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
