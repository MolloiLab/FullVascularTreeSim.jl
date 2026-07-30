@testset "seeded six-face domain restriction" begin
    mask = falses(5, 5, 1)
    mask[1, 1, 1] = true
    mask[2, 1, 1] = true
    mask[2, 2, 1] = true
    mask[3, 3, 1] = true  # corner-only contact with (2, 2, 1)
    mask[5, 4, 1] = true
    mask[5, 5, 1] = true
    original_mask = copy(mask)
    empty_grid = PointCloudGrid(
        1.0, (0.0, 0.0, 0.0), (1, 1, 1), Dict{Int, Vector{Int}}())
    domain = VoxelShellDomain(
        mask,
        SVector(0.0, 0.0, 0.0),
        SVector(1.0, 1.0, 1.0),
        SVector(2.5, 2.5, 0.5),
        zeros(0, 3),
        zeros(0, 3),
        Matrix{Float64}[],
        Matrix{Float64}[],
        empty_grid,
        PointCloudGrid[],
    )

    main_seed = reshape([0.5, 0.5, 0.5], 1, 3)
    main_only = restrict_domain_to_seeded_components(domain, main_seed;
        require_all_seeds_in_domain=true)
    @test main_only.connectivity == :six_face
    @test main_only.seeded_component_count == 1
    @test main_only.component_voxels == [3]
    @test main_only.full_voxels == 6
    @test main_only.eligible_voxels == 3
    @test main_only.excluded_voxels == 3
    @test main_only.subset_verified
    @test main_only.voxel_conservation_verified
    @test main_only.domain.mask[2, 2, 1]
    @test !main_only.domain.mask[3, 3, 1]
    @test domain.mask == original_mask

    largest = restrict_domain_to_largest_component(
        domain; minimum_fraction=0.5)
    @test largest.connectivity == :six_face
    @test largest.component_count == 3
    @test sort(largest.component_voxels) == [1, 2, 3]
    @test largest.largest_component_voxels == 3
    @test largest.largest_component_fraction == 0.5
    @test largest.excluded_voxels == 3
    @test largest.domain.mask == main_only.domain.mask
    @test largest.subset_verified
    @test largest.voxel_conservation_verified
    @test domain.mask == original_mask
    @test_throws ErrorException restrict_domain_to_largest_component(
        domain; minimum_fraction=0.6)

    fixed_starts = reshape([4.5, 3.5, 0.5], 1, 3)
    fixed_stops = reshape([4.5, 4.5, 0.5], 1, 3)
    fixed_access = retain_seeded_or_fixed_access_components(
        domain, main_only.domain, fixed_starts, fixed_stops, [0.1];
        maximum_entry_gap_cm=0.2)
    @test fixed_access.unseeded_component_count == 2
    @test fixed_access.fixed_access_retained_component_count == 1
    @test fixed_access.fixed_access_excluded_component_count == 1
    @test fixed_access.fixed_access_added_voxels == 2
    @test fixed_access.eligible_voxels == 5
    @test fixed_access.excluded_voxels == 1
    @test fixed_access.domain.mask[5, 4, 1]
    @test fixed_access.domain.mask[5, 5, 1]
    @test !fixed_access.domain.mask[3, 3, 1]
    @test fixed_access.subset_verified
    @test fixed_access.voxel_conservation_verified
    @test count(main_only.domain.mask) == 3
    @test !main_only.domain.mask[5, 4, 1]

    distant_starts = reshape([10.0, 10.0, 10.0], 1, 3)
    distant_stops = reshape([11.0, 10.0, 10.0], 1, 3)
    no_access = retain_seeded_or_fixed_access_components(
        domain, main_only.domain, distant_starts, distant_stops, [0.0];
        maximum_entry_gap_cm=0.0)
    @test no_access.fixed_access_retained_component_count == 0
    @test no_access.eligible_voxels == 3
    @test no_access.domain.mask == main_only.domain.mask

    two_seeds = [
        0.5 0.5 0.5
        4.5 4.5 0.5
        0.5 0.5 0.5
    ]
    two_components = restrict_domain_to_seeded_components(
        domain, two_seeds; require_all_seeds_in_domain=true)
    @test two_components.input_seed_count == 3
    @test two_components.unique_seed_voxel_count == 2
    @test two_components.seeded_component_count == 2
    @test sort(two_components.component_voxels) == [2, 3]
    @test two_components.eligible_voxels == 5
    @test !two_components.domain.mask[3, 3, 1]

    exact_demand = sample_domain_points(
        two_components.domain, 17; method=:bcc)
    @test size(exact_demand) == (17, 3)
    @test all(point_in_domain(two_components.domain,
        view(exact_demand, row, :)) for row in axes(exact_demand, 1))

    mixed_seeds = [
        0.5 0.5 0.5
        9.0 9.0 9.0
    ]
    mixed = restrict_domain_to_seeded_components(domain, mixed_seeds)
    @test mixed.outside_seed_count == 1
    @test mixed.in_domain_seed_count == 1
    @test_throws ErrorException restrict_domain_to_seeded_components(
        domain, mixed_seeds; require_all_seeds_in_domain=true)
    @test_throws ErrorException restrict_domain_to_seeded_components(
        domain, zeros(2, 2))
    @test_throws ErrorException restrict_domain_to_seeded_components(
        domain, fill(NaN, 1, 3))
    @test_throws ErrorException retain_seeded_or_fixed_access_components(
        domain, main_only.domain, zeros(1, 2), zeros(1, 2), [0.1];
        maximum_entry_gap_cm=0.2)
    @test_throws ErrorException retain_seeded_or_fixed_access_components(
        domain, main_only.domain, fixed_starts, fixed_stops, [-0.1];
        maximum_entry_gap_cm=0.2)
end

function _voxel_traversal_allocation_bytes(domain, start, stop, calls)
    VascularTreeSim._segment_stays_in_voxel_domain(domain, start, stop)
    return @allocated for _ in 1:calls
        VascularTreeSim._segment_stays_in_voxel_domain(domain, start, stop)
    end
end

@testset "exact route-domain traversal is subdivision invariant" begin
    mask = trues(4, 2, 2)
    mask[2, 2, 2] = false
    empty_grid = PointCloudGrid(
        1.0, (0.0, 0.0, 0.0), (1, 1, 1),
        Dict{Int, Vector{Int}}())
    domain = VoxelShellDomain(
        mask,
        SVector(0.0, 0.0, 0.0),
        SVector(1.0, 1.0, 1.0),
        SVector(2.0, 1.0, 1.0),
        zeros(0, 3),
        zeros(0, 3),
        Matrix{Float64}[],
        Matrix{Float64}[],
        empty_grid,
        PointCloudGrid[],
    )
    start = SVector(0.1, 0.9, 0.9)
    stop = SVector(3.9, 1.1111111111111112, 1.1111111111111112)

    # The excluded voxel is clipped only near one corner. The former
    # half-voxel uniform samples miss that short interval.
    distance = norm(stop - start)
    samples = max(1, ceil(Int, distance / 0.5))
    legacy_uniform_result = all(1:(samples - 1)) do sample
        fraction = sample / samples
        point_in_domain(domain,
            (1.0 - fraction) * start + fraction * stop)
    end
    @test legacy_uniform_result
    @test !VascularTreeSim._segment_centerline_stays_in_domain(
        domain, start, stop)
    @test !VascularTreeSim._edge_stays_in_domain(domain, start, stop)
    @test !VascularTreeSim._segment_stays_in_domain(domain, start, stop)

    split_fraction = (0.95 - start[1]) / (stop[1] - start[1])
    split = start + split_fraction * (stop - start)
    @test point_in_domain(domain, split)
    whole = VascularTreeSim._segment_centerline_stays_in_domain(
        domain, start, stop)
    partitioned =
        VascularTreeSim._segment_centerline_stays_in_domain(
            domain, start, split) &&
        VascularTreeSim._segment_centerline_stays_in_domain(
            domain, split, stop)
    @test whole == partitioned

    # The cell index and its reconstructed boundary can differ by one ulp.
    # With a nearly grid-parallel segment, dividing that coordinate error by a
    # tiny direction component used to create a spurious negative event time.
    roundoff_domain = VoxelShellDomain(
        trues(20, 2, 2),
        SVector(-0.15, 0.0, 0.0),
        SVector(0.15, 1.0, 1.0),
        SVector(1.35, 1.0, 1.0),
        zeros(0, 3),
        zeros(0, 3),
        Matrix{Float64}[],
        Matrix{Float64}[],
        empty_grid,
        PointCloudGrid[],
    )
    near_plane_start = SVector(1.95, 0.5, 0.5)
    near_plane_stop = SVector(1.95 - 1.0e-12, 0.5, 0.5)
    @test point_in_domain(roundoff_domain, near_plane_start)
    @test point_in_domain(roundoff_domain, near_plane_stop)
    @test VascularTreeSim._segment_centerline_stays_in_domain(
        roundoff_domain, near_plane_start, near_plane_stop)

    # A +x/-y corner event is contained in the closed foreground cubes on both
    # adjacent open intervals; it must not be assigned to one arbitrary
    # half-open diagonal voxel.
    corner_mask = trues(2, 2, 1)
    corner_mask[2, 2, 1] = false
    corner_domain = VoxelShellDomain(
        corner_mask,
        SVector(0.0, 0.0, 0.0),
        SVector(1.0, 1.0, 1.0),
        SVector(1.0, 1.0, 0.5),
        zeros(0, 3),
        zeros(0, 3),
        Matrix{Float64}[],
        Matrix{Float64}[],
        empty_grid,
        PointCloudGrid[],
    )
    corner_start = SVector(0.5, 1.5, 0.5)
    corner_stop = SVector(1.5, 0.5, 0.5)
    @test point_in_domain(corner_domain, corner_start)
    @test point_in_domain(corner_domain, corner_stop)
    @test VascularTreeSim._segment_centerline_stays_in_domain(
        corner_domain, corner_start, corner_stop)
    @test _voxel_traversal_allocation_bytes(
        domain, start, stop, 10_000) == 0
end

@testset "blockwise route graph inherits six-face tissue connectivity" begin
    # The left 3x3 block contains two local tissue components. They are part of
    # one anatomical component only because both join the vertical corridor in
    # the right block. A one-point-per-block Euclidean graph misses the lower
    # component and has no legal straight edge between its two representatives.
    mask = falses(6, 3, 1)
    for i in 1:4
        mask[i, 1, 1] = true
        mask[i, 3, 1] = true
    end
    mask[4, 2, 1] = true
    empty_grid = PointCloudGrid(
        1.0, (0.0, 0.0, 0.0), (1, 1, 1), Dict{Int, Vector{Int}}())
    domain = VoxelShellDomain(
        mask,
        SVector(0.0, 0.0, 0.0),
        SVector(1.0, 1.0, 1.0),
        SVector(3.0, 1.5, 0.5),
        zeros(0, 3),
        zeros(0, 3),
        Matrix{Float64}[],
        Matrix{Float64}[],
        empty_grid,
        PointCloudGrid[],
    )
    points = coverage_target_points_blockwise(domain; block_size=3)
    @test size(points) == (2, 3)

    uncorrected = build_domain_graph(points, domain; k=1)
    _, uncorrected_components =
        VascularTreeSim.graph_connected_components(uncorrected)
    @test uncorrected_components == 2

    connected = build_domain_graph(points, domain;
        k=1,
        ensure_six_face_connectivity=true,
        connectivity_block_size=3)
    labels, connected_components =
        VascularTreeSim.graph_connected_components(connected)
    @test connected_components == 1
    @test all(==(1), labels)
    @test length(connected.points) > size(points, 1)
    @test connected.points[1] == SVector(points[1, 1], points[1, 2], points[1, 3])
    @test connected.points[2] == SVector(points[2, 1], points[2, 2], points[2, 3])
    @test all(VascularTreeSim._edge_stays_in_domain(
        domain, connected.points[node], connected.points[neighbor])
        for node in eachindex(connected.points)
        for neighbor in connected.neighbors[node])

    # Lazy obstacle-aware A* must also work on this coarse graph. Such graphs
    # deliberately have no dense voxel_index_map; source candidates are found
    # from the graph spatial grid and still pass the exact source-connector
    # and capsule predicates.
    sgrid = VascularTreeSim._build_graph_spatial_grid(connected)
    tree = growth_tree_from_seed(
        "CoarseAStar", connected.points[1]; terminal_diameter_cm=0.1)
    segment_index = build_segment_index(tree)
    anchor = VascularTreeSim.GrowthAnchor(
        tree.root_vertex, 0, connected.points[1])
    workspace = VascularTreeSim.RouteWorkspace(length(connected.points))
    astar_path = VascularTreeSim._growth_shortest_path_astar_compact!(
        workspace, connected, sgrid, domain, tree, segment_index,
        anchor, 2;
        max_anchor_gap_cm=0.5,
        collision_state=VascularTreeSim.GrowthCollisionState(tree),
        routing_cache=VascularTreeSim.GrowthRoutingCache())
    @test !isempty(astar_path)
    @test astar_path[end] == 2
    @test_throws ErrorException build_domain_graph(points, domain;
        k=1,
        ensure_six_face_connectivity=true,
        connectivity_block_size=0)

    # A requested neighbor count is not permission to bridge a sparse part of
    # the myocardium with distant line-of-sight chords. With one representative
    # per four-voxel block, the complete local 1-D shell contains only the two
    # adjacent occupied blocks. The former generic k-nearest fallback connected
    # each point to as many as 26 increasingly distant blocks.
    corridor_mask = trues(1, 1, 120)
    corridor_domain = VoxelShellDomain(
        corridor_mask,
        SVector(0.0, 0.0, 0.0),
        SVector(1.0, 1.0, 1.0),
        SVector(0.5, 0.5, 60.0),
        zeros(0, 3),
        zeros(0, 3),
        Matrix{Float64}[], Matrix{Float64}[],
        empty_grid, PointCloudGrid[])
    corridor_points = coverage_target_points_blockwise(
        corridor_domain; block_size=4)
    @test size(corridor_points) == (30, 3)
    corridor_graph = build_domain_graph(
        corridor_points, corridor_domain;
        k=26,
        ensure_six_face_connectivity=true,
        connectivity_block_size=4)
    @test length(corridor_graph.points) == 30
    @test maximum(length, corridor_graph.neighbors) == 2
    @test maximum(
        norm(corridor_graph.points[node] - corridor_graph.points[neighbor])
        for node in eachindex(corridor_graph.points)
        for neighbor in corridor_graph.neighbors[node]) ≈ 4.0
end
