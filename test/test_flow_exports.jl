@testset "Flow exports" begin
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
        max_segment_length_cm=1.0)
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
            max_segment_length_cm=0.1)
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
    @test demand_plan.generated_segments == 8
    @test demand_tree.segment_diameter_cm[1] ≈ 0.01 * cbrt(5.0)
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
