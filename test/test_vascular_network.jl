function _full_vascular_unit_domain(
        offset::SVector{3, Float64}=SVector(0.0, 0.0, 0.0))
    mask = trues(10, 10, 10)
    origin = offset
    spacing = SVector(0.1, 0.1, 0.1)
    outer_points = [
        0.0 0.5 0.5
        1.0 0.5 0.5
        0.5 0.0 0.5
        0.5 1.0 0.5
        0.5 0.5 0.0
        0.5 0.5 1.0
    ]
    outer_points .+= reshape(collect(offset), 1, 3)
    outer_normals = [
        -1.0 0.0 0.0
         1.0 0.0 0.0
         0.0 -1.0 0.0
         0.0 1.0 0.0
         0.0 0.0 -1.0
         0.0 0.0 1.0
    ]
    query_grid = VascularTreeSim._build_point_grid(
        outer_points, Tuple(offset .- 0.1), Tuple(offset .+ 1.1))
    return VoxelShellDomain(
        mask, origin, spacing, offset + SVector(0.5, 0.5, 0.5),
        outer_points, outer_normals,
        Matrix{Float64}[], Matrix{Float64}[],
        query_grid, VascularTreeSim.PointCloudGrid[])
end

function _vascular_unit_tree(name, start, stop; terminal_diameter_cm=0.01)
    tree = growth_tree_from_seed(
        name, start; terminal_diameter_cm=terminal_diameter_cm)
    @test VascularTreeSim._add_branch_path!(
        tree, tree.root_vertex, [stop];
        max_segment_length_cm=norm(stop - start))
    return tree
end

function _vascular_fixed_seed_tree(name, start, stop;
                                   terminal_diameter_cm=0.01,
                                   fixed_diameter_cm=0.05)
    return VascularTreeSim.GrowthTree(
        name,
        SVector{3, Float64}[start, stop],
        [0, 1],
        [0, 1],
        Vector{Int}[Int[2], Int[]],
        [1],
        [2],
        [fixed_diameter_cm],
        ["xcat"],
        [true],
        [0, 0],
        terminal_diameter_cm,
        1,
        fixed_diameter_cm)
end

@testset "Explicit arterial and venous network roles" begin
    legacy = VesselTreeSpec(
        "LegacyArtery", ["dias_lad1"], "#f00", "dias_aorta",
        0.0, 0.3, :proximal_root_segment, 0.0)
    @test legacy.role === :arterial
    @test legacy.flow_orientation === :away_from_root

    venous_spec = VesselTreeSpec(
        "CoronaryVein1", ["dias_cor_vein1"], "#06c", "dias_ra",
        0.0, 0.3, :proximal_root_segment, 0.0,
        :venous, :toward_root, "coronary_sinus_or_right_atrium")
    vein_tree = _vascular_unit_tree(
        venous_spec.name, SVector(0.1, 0.4, 0.4),
        SVector(0.3, 0.4, 0.4))
    vein = VascularNetwork(venous_spec, vein_tree)
    @test vein.role === :venous
    @test vein.flow_orientation === :toward_root
    @test_throws ErrorException VascularNetwork(
        vein.name, :venous, :away_from_root, vein.outlet, vein.tree)

    mktempdir() do directory
        path = write_full_vascular_csv(
            joinpath(directory, "network.csv"), [vein])
        rows = readlines(path)
        header = split(rows[1], ',')
        values = split(rows[2], ',')
        column(name) = values[findfirst(==(name), header)]
        @test column("storage_start_vertex") == "1"
        @test column("storage_end_vertex") == "2"
        @test column("flow_from_vertex") == "2"
        @test column("flow_to_vertex") == "1"
        @test column("role") == "venous"
    end
end

@testset "Full coronary direct-construction configuration" begin
    root = dirname(@__DIR__)
    config_path = joinpath(root, "configs", "coronary_full_vascular.toml")
    runner_path = joinpath(root, "examples", "run_coronary_full_vascular.jl")
    config = load_organ_config(config_path)
    parsed = TOML.parsefile(config_path)
    @test config.terminal_diameter_cm == 8.0e-4
    @test config.construction.gpu_mode === :required
    @test config.construction.gpu_device_count == 4
    @test config.construction.speculative_batch_size == 4096
    @test config.construction.objective === :minimum_work
    @test parsed["full_vascular"]["bed_count"] == 2_545_000
    @test parsed["full_vascular"]["bifurcation_search_hops"] == 8
    @test parsed["full_vascular"]["bifurcation_candidate_count"] == 64
    @test parsed["full_vascular"][
        "venous_xcat_identifier_mapping_validated"]
    @test count(spec -> spec.role === :arterial, config.vessel_trees) == 3
    @test count(spec -> spec.role === :venous, config.vessel_trees) == 1
    venous_spec = only(filter(
        spec -> spec.role === :venous, config.vessel_trees))
    @test venous_spec.surface_names ==
        ["dias_cor_vein1", "dias_cor_vein2"]
    @test venous_spec.outlet ==
        "right_atrium_via_cor_vein1_junction"
    @test all(spec -> spec.flow_orientation === :toward_root,
        filter(spec -> spec.role === :venous, config.vessel_trees))
    runner = read(runner_path, String)
    @test Meta.parseall(runner) isa Expr
    @test occursin("grow_coupled_vascular_networks!", runner)
    @test occursin("coverage_audit_points_cm", runner)
    @test !occursin("subdivide", runner)
    @test !occursin("repair_tree", runner)
end

@testset "Fixed venous geometry can be rooted at an interior outlet" begin
    tree = VascularTreeSim.GrowthTree(
        "InteriorOutlet",
        SVector{3, Float64}[
            SVector(0.0, 0.0, 0.0),
            SVector(1.0, 0.0, 0.0),
            SVector(2.0, 0.0, 0.0),
            SVector(3.0, 0.0, 0.0),
        ],
        [0, 1, 2, 3], [0, 1, 2, 3],
        Vector{Int}[Int[2], Int[3], Int[4], Int[]],
        [1, 2, 3], [2, 3, 4], [0.4, 0.5, 0.3],
        fill("xcat", 3), trues(3), zeros(Int, 4), 0.01, 1, 0.4)
    original_edges = Set((min(tree.segment_start[index],
                              tree.segment_end[index]),
                          max(tree.segment_start[index],
                              tree.segment_end[index]),
                          tree.segment_diameter_cm[index])
                         for index in eachindex(tree.segment_start))
    reroot_fixed_tree!(tree, 2)
    rerooted_edges = Set((min(tree.segment_start[index],
                              tree.segment_end[index]),
                          max(tree.segment_start[index],
                              tree.segment_end[index]),
                          tree.segment_diameter_cm[index])
                         for index in eachindex(tree.segment_start))
    @test tree.root_vertex == 2
    @test sort(tree.children[2]) == [1, 3]
    @test tree.root_diameter_cm == 0.5
    @test original_edges == rerooted_edges
    @test tree_topology_audit(tree).valid
    predicted = deepcopy(tree)
    predicted.is_xcat[1] = false
    @test_throws ErrorException reroot_fixed_tree!(predicted, 1)
end

@testset "Perfusion beds preserve geometry and unresolved exchange gap" begin
    traversal = VascularTreeSim._systematic_perfusion_candidate_order(10)
    @test length(traversal.order) == 10
    @test sort(traversal.order) == collect(1:10)
    @test gcd(traversal.stride, 10) == 1
    @test traversal.order[1:5] != collect(1:5)

    domain = _full_vascular_unit_domain()
    centers = [
        0.45 0.45 0.45
        0.65 0.45 0.45
    ]
    plan = plan_perfusion_beds(
        domain, centers;
        arterial_terminal_diameter_cm=0.01,
        venous_terminal_diameter_cm=0.012,
        minimum_exchange_gap_cm=0.008,
        angular_candidates=16)
    expected_separation = 0.005 + 0.006 + 0.008
    @test plan.endpoint_separation_cm ≈ expected_separation
    @test length(plan.beds) == 2
    for bed in plan.beds
        @test 0.5 * (bed.arterial_endpoint_cm + bed.venous_endpoint_cm) ≈
            bed.center_cm
        @test norm(bed.venous_endpoint_cm - bed.arterial_endpoint_cm) ≈
            expected_separation
        @test bed.exchange_model === :lumped_microvascular_exchange
        @test bed.arterial_endpoint_cm != bed.venous_endpoint_cm
    end

    shifted_domain = _full_vascular_unit_domain(SVector(20.0, 25.0, 30.0))
    shifted_centers = reshape([20.5, 25.5, 30.5], 1, 3)
    shifted_plan = plan_perfusion_beds(
        shifted_domain, shifted_centers;
        arterial_terminal_diameter_cm=0.0008,
        venous_terminal_diameter_cm=0.0008,
        minimum_exchange_gap_cm=0.0008,
        angular_candidates=16)
    shifted_bed = only(shifted_plan.beds)
    @test norm(shifted_bed.venous_endpoint_cm -
               shifted_bed.arterial_endpoint_cm) >= 0.0016

    obstacle_tree = _vascular_fixed_seed_tree(
        "FixedObstacle", SVector(0.45, 0.45, 0.35),
        SVector(0.45, 0.45, 0.55);
        terminal_diameter_cm=0.01, fixed_diameter_cm=0.04)
    obstacle_network = VascularNetwork(
        "FixedObstacle", :arterial, :away_from_root, "aorta",
        obstacle_tree; provenance=:xcat)
    candidate_centers = [
        0.45 0.45 0.45
        0.75 0.45 0.45
    ]
    rejection_plan = plan_perfusion_beds(
        domain, candidate_centers;
        arterial_terminal_diameter_cm=0.01,
        venous_terminal_diameter_cm=0.012,
        minimum_exchange_gap_cm=0.008,
        angular_candidates=16,
        fixed_collision_obstacles=(
            growth_collision_obstacle(obstacle_network),),
        reject_infeasible_candidates=true,
        maximum_accepted_beds=1)
    @test rejection_plan.rejected_candidate_indices == [1]
    @test rejection_plan.accepted_candidate_indices == [2]
    @test rejection_plan.candidate_order_policy ===
        :systematic_coprime_stride
    @test rejection_plan.candidate_order_stride == 1
    @test only(rejection_plan.beds).center_cm == SVector(0.75, 0.45, 0.45)

    assigned = assign_perfusion_bed_networks(
        plan.beds, [1, 1], ["LAD"], [1, 2], ["CV1", "CV2"])
    @test [bed.arterial_network for bed in assigned] == ["LAD", "LAD"]
    @test [bed.venous_network for bed in assigned] == ["CV1", "CV2"]
end

@testset "Hierarchical commit representation is domain-audited prospectively" begin
    domain = _full_vascular_unit_domain()
    start = SVector(0.15, 0.15, 0.15)
    path = SVector{3, Float64}[SVector(0.85, 0.85, 0.85)]
    legal = VascularTreeSim._planned_commit_path_domain_audit(
        domain, start, path, 0.1)
    @test legal.valid
    @test length(legal.committed_points) > 2

    blocked_domain = _full_vascular_unit_domain()
    blocked_domain.mask[5, 5, 5] = false
    blocked = VascularTreeSim._planned_commit_path_domain_audit(
        blocked_domain, start, path, 0.1)
    @test !blocked.valid
    @test blocked.invalid_edge > 0

    # A nearest-point prefix shortcut is not necessarily admissible in a
    # nonconvex myocardial domain. The untrimmed U-shaped graph route is legal,
    # whereas its equal-length, later-tie shortcut crosses excluded tissue.
    nonconvex = _full_vascular_unit_domain()
    nonconvex.mask .= false
    nonconvex.mask[2, 2:5, 5] .= true
    nonconvex.mask[2:5, 5, 5] .= true
    nonconvex.mask[5, 2:5, 5] .= true
    nonconvex_start = SVector(0.15, 0.15, 0.45)
    nonconvex_route = SVector{3, Float64}[
        SVector(0.15, 0.45, 0.45),
        SVector(0.45, 0.45, 0.45),
        SVector(0.45, 0.15, 0.45),
    ]
    unconstrained_trim = VascularTreeSim._trim_growth_route_prefix(
        nonconvex_start, nonconvex_route)
    @test !VascularTreeSim._planned_commit_path_domain_audit(
        nonconvex, nonconvex_start, unconstrained_trim, 0.05).valid
    constrained_route =
        VascularTreeSim._planned_domain_admissible_prefix_trim(
            nonconvex, nonconvex_start, nonconvex_route, 0.05)
    @test constrained_route == nonconvex_route
    @test VascularTreeSim._planned_commit_path_domain_audit(
        nonconvex, nonconvex_start, constrained_route, 0.05).valid
end

@testset "Cross-network outlets are reserved before their tree is built" begin
    reserved_points = reshape([0.5, 0.5, 0.5], 1, 3)
    reserved_radii = [0.01]
    grid = VascularTreeSim._planned_outlet_point_grid(reserved_points)
    @test !VascularTreeSim._planned_edge_preserves_reserved_outlet_access(
        SVector(0.1, 0.5, 0.5), SVector(0.9, 0.5, 0.5), 0.01,
        reserved_points, reserved_radii, grid)
    @test VascularTreeSim._planned_edge_preserves_reserved_outlet_access(
        SVector(0.1, 0.53, 0.5), SVector(0.9, 0.53, 0.5), 0.01,
        reserved_points, reserved_radii, grid)

    obstacle_tree = _vascular_unit_tree(
        "ExternalGPUObstacle", SVector(0.5, 0.3, 0.5),
        SVector(0.5, 0.7, 0.5))
    obstacle = growth_collision_obstacle(VascularNetwork(
        "ExternalGPUObstacle", :arterial, :away_from_root, "aorta",
        obstacle_tree))
    cache = VascularTreeSim.GrowthRoutingCache()
    @test !VascularTreeSim._growth_route_edge_external_is_clear_cpu!(
        cache, SVector(0.1, 0.5, 0.5), SVector(0.9, 0.5, 0.5),
        0.01, (obstacle,))
    @test cache.cpu_clearance_checks == 1
end

@testset "Artery-vein clearance is an exact finite-radius gate" begin
    artery_tree = _vascular_unit_tree(
        "Artery", SVector(0.1, 0.2, 0.2), SVector(0.8, 0.2, 0.2))
    clear_vein_tree = _vascular_unit_tree(
        "ClearVein", SVector(0.1, 0.4, 0.2), SVector(0.8, 0.4, 0.2))
    overlap_vein_tree = _vascular_unit_tree(
        "OverlapVein", SVector(0.1, 0.205, 0.2),
        SVector(0.8, 0.205, 0.2))
    artery = VascularNetwork(
        "Artery", :arterial, :away_from_root, "aorta", artery_tree)
    clear_vein = VascularNetwork(
        "ClearVein", :venous, :toward_root, "right_atrium", clear_vein_tree)
    overlap_vein = VascularNetwork(
        "OverlapVein", :venous, :toward_root, "right_atrium",
        overlap_vein_tree)

    clear_audit = cross_network_clearance_audit(artery, clear_vein)
    overlap_audit = cross_network_clearance_audit(artery, overlap_vein)
    @test clear_audit.valid
    @test clear_audit.predicted_overlap_count == 0
    @test !overlap_audit.valid
    @test overlap_audit.predicted_overlap_count == 1
end

@testset "Coupled arterial-venous construction is exercised end to end" begin
    domain = _full_vascular_unit_domain()
    terminal_diameter_cm = 0.01
    artery_tree = _vascular_fixed_seed_tree(
        "Artery", SVector(0.15, 0.25, 0.55),
        SVector(0.25, 0.25, 0.55);
        terminal_diameter_cm=terminal_diameter_cm)
    vein_tree = _vascular_fixed_seed_tree(
        "Vein", SVector(0.15, 0.75, 0.55),
        SVector(0.25, 0.75, 0.55);
        terminal_diameter_cm=terminal_diameter_cm)
    artery = VascularNetwork(
        "Artery", :arterial, :away_from_root, "aorta", artery_tree)
    vein = VascularNetwork(
        "Vein", :venous, :toward_root, "right_atrium", vein_tree)

    center = SVector(0.75, 0.5, 0.55)
    arterial_endpoint = SVector(0.75, 0.25, 0.55)
    venous_endpoint = SVector(0.75, 0.75, 0.55)
    beds = [PerfusionBed(
        1, center, arterial_endpoint, venous_endpoint, 1.0,
        "", "", :lumped_microvascular_exchange)]
    bed_plan = (
        beds=beds,
        arterial_endpoints_cm=reshape(collect(arterial_endpoint), 1, 3),
        venous_endpoints_cm=reshape(collect(venous_endpoint), 1, 3),
    )
    coverage_points = reshape(collect(center), 1, 3)
    result = grow_coupled_vascular_networks!(
        Dict(artery.name => artery), Dict(vein.name => vein), domain;
        bed_plan=bed_plan,
        graph_points_cm=voxel_mask_points(domain),
        coverage_audit_points_cm=coverage_points,
        graph_neighbors=26,
        max_segment_length_cm=0.1,
        max_path_nodes=64,
        target_p95_distance_cm=0.26,
        target_max_distance_cm=0.26,
        max_terminal_snap_cm=0.2,
        use_gpu=false)

    @test result.construction_order ===
        :arteries_then_veins_decreasing_demand
    @test result.beds[1].arterial_network == artery.name
    @test result.beds[1].venous_network == vein.name
    @test result.network_results[artery.name].role === :arterial
    @test result.network_results[vein.name].role === :venous
    @test result.network_results[artery.name].reserved_outlet_count == 1
    @test result.network_results[vein.name].reserved_outlet_count == 1
    @test result.network_results[artery.name].stats[
        "__global__"].unserved_planned_frontiers == 0
    @test result.network_results[vein.name].stats[
        "__global__"].unserved_planned_frontiers == 0
    @test result.cross_network_clearance_audits[
        (artery.name, vein.name)].valid
    @test tree_topology_audit(artery_tree).valid
    @test tree_topology_audit(vein_tree).valid
end
