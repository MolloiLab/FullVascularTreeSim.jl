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
    @test config.construction.gpu_device_count == 1
    @test config.construction.speculative_batch_size == 4096
    @test config.construction.route_worker_count == 0
    @test config.construction.route_workspace_memory_budget_mb == 8192
    @test config.construction.hierarchy_partition_method === :balanced_morton
    @test config.construction.objective === :minimum_work
    @test parsed["full_vascular"]["bed_count"] == 2_545_000
    @test parsed["full_vascular"][
        "root_ingress_portals_per_anchor"] == 4
    @test parsed["full_vascular"][
        "root_assignment_maximum_relative_gap_ppm"] == 30_000
    @test parsed["full_vascular"][
        "root_assignment_neighborhood_passes"] == 2
    @test parsed["full_vascular"][
        "root_assignment_neighborhood_node_limit"] == 65_536
    @test parsed["full_vascular"][
        "root_assignment_global_node_limit"] == 500_000
    @test parsed["full_vascular"]["bifurcation_search_hops"] == 8
    @test parsed["full_vascular"]["bifurcation_candidate_count"] == 64
    @test parsed["microvascular"]["capillary_diameter_cm"] == 6.2e-4
    @test parsed["microvascular"]["functional_path_length_cm"] == 5.5e-2
    @test parsed["microvascular"][
        "capillary_length_density_cm_per_cm3"] == 1.2e5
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
    @test occursin("return_audit=true", runner)
    @test occursin("center_minimum_separation_cm", runner)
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
    certified_plan = plan_perfusion_beds(
        domain, centers;
        arterial_terminal_diameter_cm=0.01,
        venous_terminal_diameter_cm=0.012,
        minimum_exchange_gap_cm=0.008,
        angular_candidates=16,
        center_minimum_separation_cm=0.2)
    @test certified_plan.site_separation_audit_method ===
        :bcc_center_separation_triangle_inequality_certificate
    @test certified_plan.candidate_planning_audit.backend ===
        :cpu_threaded_exact
    @test certified_plan.arterial_minimum_site_separation_cm <=
        VascularTreeSim._minimum_site_separation(
            certified_plan.arterial_endpoints_cm).distance_cm
    @test certified_plan.venous_minimum_site_separation_cm <=
        VascularTreeSim._minimum_site_separation(
            certified_plan.venous_endpoints_cm).distance_cm

    bcc_sampling = sample_domain_points(
        domain, 64; method=:bcc, return_audit=true)
    @test size(bcc_sampling.points) == (64, 3)
    @test bcc_sampling.audit.minimum_site_separation_certificate ===
        :bcc_lattice_plus_greedy_insertion_distance
    @test bcc_sampling.audit.minimum_site_separation_cm <=
        VascularTreeSim._minimum_site_separation(
            bcc_sampling.points).distance_cm * (1.0 + 1.0e-12)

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
    mktempdir() do directory
        bed_path = write_perfusion_bed_csv(
            joinpath(directory, "perfusion_beds.csv"), assigned)
        loaded_beds = read_perfusion_bed_csv(bed_path)
        @test loaded_beds == assigned
        @test_throws ErrorException read_perfusion_bed_csv(
            joinpath(directory, "missing.csv"))
    end
end

@testset "Microvascular exchange closes the active artery-vein graph" begin
    function two_terminal_tree(name, y_offset)
        return VascularTreeSim.GrowthTree(
            name,
            SVector{3, Float64}[
                SVector(0.0, y_offset, 0.0),
                SVector(0.5, y_offset, 0.0),
                SVector(1.0, y_offset - 0.1, 0.0),
                SVector(1.0, y_offset + 0.1, 0.0),
            ],
            [0, 1, 2, 2], [0, 1, 2, 3],
            Vector{Int}[Int[2], Int[3, 4], Int[], Int[]],
            [1, 2, 2], [2, 3, 4], [0.02, 0.01, 0.01],
            ["fixed", "predicted", "predicted"],
            Bool[true, false, false], [2, 2, 1, 1],
            0.01, 1, 0.02)
    end

    artery_tree = two_terminal_tree("Artery", 0.2)
    vein_tree = two_terminal_tree("Vein", 0.8)
    artery = VascularNetwork(
        "Artery", :arterial, :away_from_root, "aorta", artery_tree)
    vein = VascularNetwork(
        "Vein", :venous, :toward_root, "right_atrium", vein_tree)
    beds = PerfusionBed[
        PerfusionBed(
            1, SVector(1.0, 0.45, 0.0), artery_tree.vertices[3],
            vein_tree.vertices[3], 1.0, artery.name, vein.name,
            :lumped_microvascular_exchange),
        PerfusionBed(
            2, SVector(1.0, 0.55, 0.0), artery_tree.vertices[4],
            vein_tree.vertices[4], 1.0, artery.name, vein.name,
            :lumped_microvascular_exchange),
    ]
    parameters = MicrovascularExchangeParameters()
    exchanges = build_microvascular_exchanges(
        [artery, vein], beds; tissue_volume_cm3=2.0,
        parameters=parameters)
    @test length(exchanges) == 2
    @test sum(exchange.tissue_volume_cm3 for exchange in exchanges) ≈ 2.0
    @test all(exchange -> exchange.resistance_pa_s_m3 > 0.0, exchanges)
    reference_flow_m3_s = sum(
        exchange.reference_flow_m3_s for exchange in exchanges)
    @test reference_flow_m3_s * 60.0e6 ≈
        parameters.resting_perfusion_ml_min_g *
        parameters.myocardial_density_g_per_cm3 * 2.0
    @test all(exchange -> exchange.resistance_pa_s_m3 *
        exchange.reference_flow_m3_s ≈
        exchange.reference_pressure_drop_pa, exchanges)
    @test all(exchange ->
        exchange.arteriolar_resistance_pa_s_m3 +
        exchange.capillary_resistance_pa_s_m3 +
        exchange.venular_resistance_pa_s_m3 ≈
        exchange.resistance_pa_s_m3, exchanges)
    @test all(exchange ->
        exchange.structural_capillary_resistance_pa_s_m3 !=
        exchange.resistance_pa_s_m3, exchanges)
    expected_capillary_volume = 0.25 * pi *
        parameters.capillary_diameter_cm^2 *
        parameters.capillary_length_density_cm_per_cm3 * 2.0
    @test sum(exchange.blood_volume_cm3 for exchange in exchanges) ≈
        expected_capillary_volume
    @test sum(exchange.reference_transport_blood_volume_cm3
              for exchange in exchanges) /
        (reference_flow_m3_s * 1.0e6) ≈
        parameters.reference_capillary_transit_time_s
    @test all(exchange ->
        0.0 < exchange.reference_perfused_capillary_fraction <= 1.0,
        exchanges)

    hemodynamic_artery_tree = deepcopy(artery_tree)
    hemodynamic_vein_tree = deepcopy(vein_tree)
    hemodynamic_artery_tree.name = "HemodynamicArtery"
    hemodynamic_vein_tree.name = "HemodynamicVein"
    hemodynamic_artery_tree.segment_diameter_cm .*= 10.0
    hemodynamic_vein_tree.segment_diameter_cm .*= 10.0
    hemodynamic_artery = VascularNetwork(
        "HemodynamicArtery", :arterial, :away_from_root, "aorta",
        hemodynamic_artery_tree)
    hemodynamic_vein = VascularNetwork(
        "HemodynamicVein", :venous, :toward_root, "right_atrium",
        hemodynamic_vein_tree)
    hemodynamic_beds = PerfusionBed[
        PerfusionBed(
            bed.id, bed.center_cm, bed.arterial_endpoint_cm,
            bed.venous_endpoint_cm, bed.tissue_weight,
            hemodynamic_artery.name, hemodynamic_vein.name,
            bed.exchange_model)
        for bed in beds]
    uncalibrated_hemodynamic_exchanges = build_microvascular_exchanges(
        [hemodynamic_artery, hemodynamic_vein], hemodynamic_beds;
        tissue_volume_cm3=2.0, parameters=parameters)
    calibration = calibrate_closed_loop_reference_hemodynamics(
        [hemodynamic_artery, hemodynamic_vein],
        uncalibrated_hemodynamic_exchanges;
        parameters=parameters, maximum_quantile_sample_count=8,
        sample_seed=20260728)
    @test calibration.audit.valid
    @test calibration.audit.pressure_balance_valid
    @test calibration.audit.maximum_pressure_balance_residual_pa <= 1.0e-8
    @test length(calibration.exchanges) == length(exchanges)
    @test all(exchange -> exchange.model ===
        :closed_loop_reference_flow_calibrated_cross_connected_plexus,
        calibration.exchanges)
    @test all(exchange -> exchange.reference_pressure_drop_pa >
        (parameters.arterial_interface_pressure_mmhg -
         parameters.venous_interface_pressure_mmhg) *
            VascularTreeSim._MMHG_TO_PA,
        calibration.exchanges)

    audit = audit_closed_coronary_circulation(
        [artery, vein], exchanges)
    @test audit.valid
    @test audit.component_count == 1
    @test audit.cycle_rank == 1
    @test audit.missing_predicted_terminal_count == 0
    @test audit.dangling_internal_node_count == 0

    incomplete = audit_closed_coronary_circulation(
        [artery, vein], exchanges[1:1])
    @test !incomplete.valid
    @test incomplete.missing_predicted_terminal_count == 2
    @test incomplete.dangling_internal_node_count == 2

    mktempdir() do directory
        exchange_path = write_microvascular_exchange_csv(
            joinpath(directory, "microvascular_exchanges.csv"), exchanges)
        graph = write_closed_circulation_graph(
            joinpath(directory, "closed_nodes.csv"),
            joinpath(directory, "closed_edges.csv"),
            [artery, vein], exchanges)
        @test length(readlines(exchange_path)) == 3
        @test length(readlines(graph.nodes)) == 9
        @test length(readlines(graph.edges)) == 9
        @test graph.audit.valid
        @test occursin("microvascular_exchange", read(graph.edges, String))
        @test occursin("right_atrial_outlet", read(graph.nodes, String))
    end
end

@testset "Resolved coronary interface is Murray and morphometry consistent" begin
    # Exact retained-heart voxel count from the production XCAT domain at
    # 0.04 cm spacing.  The test intentionally couples supplied root capacity
    # to an independent capillary-length-density calculation.
    tissue_volume_cm3 = 4_251_593 * 0.04^3
    bed_count = 2_545_000
    parameters = MicrovascularExchangeParameters()
    interface = calibrate_resolved_microvascular_interface(
        [0.37, 0.34, 0.39], [0.5352542219039157];
        bed_count=bed_count,
        tissue_volume_cm3=tissue_volume_cm3,
        parameters=parameters,
        gamma=3.0,
        implicit_arteriolar_diameter_cm=8.0e-4,
        implicit_venular_diameter_cm=8.0e-4,
        maximum_relative_mismatch=0.15)
    @test assert_resolved_microvascular_interface!(interface) === interface
    @test sum(interface.arterial_root_bed_quotas) == bed_count
    @test sum(interface.venous_root_bed_quotas) == bed_count
    @test interface.resolved_arterial_terminal_diameter_cm ≈
        0.0038853847493075144 rtol=1.0e-12
    @test interface.resolved_venous_terminal_diameter_cm ≈
        0.003920404141618127 rtol=1.0e-12
    @test interface.morphometric_equivalent_bundle_diameter_cm ≈
        0.003816622139553565 rtol=1.0e-12
    @test interface.arterial_morphometry_relative_mismatch < 0.02
    @test interface.venous_morphometry_relative_mismatch < 0.03
    @test interface.arterial_venous_relative_mismatch < 0.01
    @test interface.implicit_arteriolar_units_per_bed > 100
    @test interface.morphometric_capillary_paths_per_bed > 200

    direct = calibrate_resolved_microvascular_interface(
        [0.37, 0.34, 0.39], [0.5352542219039157];
        bed_count=2_048,
        tissue_volume_cm3=tissue_volume_cm3,
        parameters=parameters,
        mode=:direct_microscopic)
    @test !direct.resolution_consistent
    @test_throws ErrorException assert_resolved_microvascular_interface!(direct)

    fixed_tree = growth_tree_from_seed(
        "FixedOnly", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=8.0e-4)
    set_fixed_tree_terminal_diameter!(fixed_tree,
        interface.resolved_arterial_terminal_diameter_cm)
    @test fixed_tree.terminal_diameter_cm ==
        interface.resolved_arterial_terminal_diameter_cm
end

@testset "PCA hierarchy median selection preserves full-sort daughters" begin
    rng = MersenneTwister(20260728)
    for site_count in (2, 3, 4, 5, 16, 63, 256)
        points = randn(rng, site_count, 3)
        site_count >= 5 && (points[5, :] .= points[2, :])
        order = collect(1:site_count)
        cluster = VascularTreeSim._planned_cluster(points, order)

        covariance = zeros(Float64, 3, 3)
        for index in cluster.site_indices
            point = SVector(points[index, 1], points[index, 2],
                            points[index, 3])
            offset = point - cluster.centroid_cm
            covariance .+= offset * transpose(offset)
        end
        principal = SVector{3, Float64}(
            eigen(Symmetric(covariance)).vectors[:, end])
        full_order = sort(collect(cluster.site_indices); by=index -> (
            dot(SVector(points[index, 1], points[index, 2],
                        points[index, 3]) - cluster.centroid_cm, principal),
            index))
        midpoint = site_count ÷ 2
        expected_left = sort(full_order[1:midpoint])
        expected_right = sort(full_order[(midpoint + 1):end])

        left, right = VascularTreeSim._split_planned_cluster(points, cluster)
        @test sort(collect(left.site_indices)) == expected_left
        @test sort(collect(right.site_indices)) == expected_right
        @test left.site_order === right.site_order
        @test sort(vcat(collect(left.site_indices),
                        collect(right.site_indices))) == collect(1:site_count)
    end
end

@testset "Balanced Morton hierarchy has stable compensated range centroids" begin
    rng = MersenneTwister(20260728)
    points = randn(rng, 4097, 3)
    indices = collect(1:size(points, 1))
    root = VascularTreeSim._planned_cluster(
        points, copy(indices); partition_method=:balanced_morton)
    repeated = VascularTreeSim._planned_cluster(
        points, copy(indices); partition_method=:balanced_morton)
    @test root.site_order == repeated.site_order
    @test root.partition_method === :balanced_morton
    @test root.ordering_backend === :cpu_uint64_sort
    @test root.prefix_sums_cm !== nothing
    fixed_order = copy(root.site_order)
    pending = [root]
    leaves = Int[]
    while !isempty(pending)
        cluster = pop!(pending)
        direct = vec(sum(points[collect(cluster.site_indices), :]; dims=1)) /
            length(cluster.site_indices)
        @test cluster.centroid_cm ≈ direct rtol=2.0e-12 atol=2.0e-12
        if length(cluster.site_indices) == 1
            push!(leaves, only(cluster.site_indices))
        else
            left, right = VascularTreeSim._split_planned_cluster(
                points, cluster)
            @test abs(length(left.site_indices) -
                      length(right.site_indices)) <= 1
            @test left.last_position + 1 == right.first_position
            push!(pending, right, left)
        end
    end
    @test root.site_order == fixed_order
    @test sort(leaves) == indices

    # A distal range after a large anatomical-coordinate prefix must retain
    # its local variation. The expected value is accumulated independently in
    # BigFloat; no subtraction of million-entry Float64 prefixes is allowed.
    heart_scale_count = 131_073
    heart_scale_points = Matrix{Float64}(undef, heart_scale_count, 3)
    for index in 1:heart_scale_count
        heart_scale_points[index, 1] = 30.0 + mod(index, 17) * 1.0e-8
        heart_scale_points[index, 2] = -18.0 + mod(index, 23) * 2.0e-8
        heart_scale_points[index, 3] = 11.0 - mod(index, 29) * 1.5e-8
    end
    range_tree = VascularTreeSim._planned_prefix_sums(
        heart_scale_points, collect(1:heart_scale_count))
    first_position = heart_scale_count - 6
    stable = VascularTreeSim._planned_compensated_range_centroid(
        range_tree, first_position, heart_scale_count)
    expected = SVector{3, Float64}(ntuple(axis -> Float64(
        sum(BigFloat(heart_scale_points[index, axis])
            for index in first_position:heart_scale_count) /
        BigFloat(heart_scale_count - first_position + 1)), 3))
    @test stable ≈ expected rtol=0.0 atol=8eps(30.0)
end

@testset "Continuous Murray bifurcations solve the convex work problem" begin
    points = [
        1.0 0.0 0.5
        0.5 sqrt(3.0) / 2.0 0.5
    ]
    cluster = VascularTreeSim._planned_cluster(points, [1, 2])
    first, second = VascularTreeSim._split_planned_cluster(points, cluster)
    anchor = SVector(0.0, 0.0, 0.5)
    graph_points = SVector{3, Float64}[
        anchor,
        SVector(points[1, :]...),
        SVector(points[2, :]...),
        SVector(0.5, 0.25, 0.5),
    ]
    graph = VascularTreeSim.DomainGraph(
        graph_points, [Int[] for _ in graph_points],
        [Float64[] for _ in graph_points])
    sgrid = VascularTreeSim._build_graph_spatial_grid(graph)
    candidate = VascularTreeSim._planned_continuous_target_candidate(
        sgrid, anchor, first, second, 0.01;
        gamma=3.0, proximal_gamma=3.0,
        transition_diameter_cm=Inf,
        minimum_branch_length_cm=1.0e-4)
    @test candidate !== nothing
    @test candidate.direct_only

    positions, weights, _ = VascularTreeSim._planned_bifurcation_target_problem(
        anchor, first, second, 0.01;
        gamma=3.0, proximal_gamma=3.0,
        transition_diameter_cm=Inf)
    gradient = sum(
        weights[index] * (candidate.point - positions[index]) /
            norm(candidate.point - positions[index])
        for index in 1:3)
    @test norm(gradient) <= 1.0e-7
    @test candidate.straight_objective <= minimum(
        sum(weights[index] * norm(point - positions[index]) for index in 1:3)
        for point in graph_points) + 1.0e-10

    # For opposing daughter centroids, the parent endpoint satisfies the exact
    # convex subgradient condition. It is intentionally rejected as a
    # zero-length branchpoint so constrained graph search can resolve it.
    collinear_points = [1.0 0.0 0.5; -1.0 0.0 0.5]
    collinear_cluster = VascularTreeSim._planned_cluster(
        collinear_points, [1, 2])
    collinear_first, collinear_second =
        VascularTreeSim._split_planned_cluster(
            collinear_points, collinear_cluster)
    @test VascularTreeSim._planned_continuous_target_candidate(
        sgrid, anchor, collinear_first, collinear_second, 0.01;
        gamma=3.0, proximal_gamma=3.0,
        transition_diameter_cm=Inf,
        minimum_branch_length_cm=1.0e-4) === nothing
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

    # A planned root may start outside the myocardial mask because its fixed
    # XCAT parent lumen occupies that space. The exception is attached to the
    # complete straight ingress prefix, not independently to arbitrary short
    # pieces created by max-segment-length densification.
    ingress_tree = _vascular_fixed_seed_tree(
        "PlannedXCATIngress",
        SVector(-0.5, 0.5, 0.5), SVector(-0.1, 0.5, 0.5);
        terminal_diameter_cm=0.02,
        fixed_diameter_cm=0.4)
    ingress_anchor = VascularTreeSim.GrowthAnchor(
        2, 0, ingress_tree.vertices[2])
    ingress_source = SVector(0.15, 0.5, 0.5)
    ingress_index = build_segment_index(
        ingress_tree;
        cell_size=0.2,
        spatial_bounds_cm=(
            lo=SVector(-1.0, -0.1, -0.1),
            hi=SVector(1.0, 1.1, 1.1)))
    ingress_state = VascularTreeSim.GrowthCollisionState(
        ingress_tree; use_gpu=false,
        segment_index=ingress_index, gpu_source_mode=:never)

    strict_ingress = VascularTreeSim._planned_commit_path_domain_audit(
        domain, ingress_anchor.point, [ingress_source], 0.05)
    @test !strict_ingress.valid
    bounded_ingress = VascularTreeSim._planned_commit_path_domain_audit(
        domain, ingress_anchor.point, [ingress_source], 0.05;
        tree=ingress_tree, anchor=ingress_anchor,
        candidate_radius_cm=0.01,
        max_anchor_gap_cm=0.05,
        segment_index=ingress_index,
        obstacle_radii_cm=ingress_state.obstacle_radii_cm,
        maximum_xcat_radius_cm=ingress_state.maximum_xcat_radius_cm)
    @test bounded_ingress.valid
    @test bounded_ingress.xcat_exit_excess_cm ≈ 0.04 atol=1e-9
    @test bounded_ingress.xcat_ingress_segment_count == 5
    @test !VascularTreeSim._planned_commit_path_domain_audit(
        domain, ingress_anchor.point, [ingress_source], 0.05;
        tree=ingress_tree, anchor=ingress_anchor,
        candidate_radius_cm=0.01,
        max_anchor_gap_cm=0.03,
        segment_index=ingress_index,
        obstacle_radii_cm=ingress_state.obstacle_radii_cm,
        maximum_xcat_radius_cm=
            ingress_state.maximum_xcat_radius_cm).valid
    @test !VascularTreeSim._planned_commit_path_domain_audit(
        domain, ingress_anchor.point,
        [ingress_source, SVector(0.25, 1.2, 0.5)], 0.05;
        tree=ingress_tree, anchor=ingress_anchor,
        candidate_radius_cm=0.01,
        max_anchor_gap_cm=0.05,
        segment_index=ingress_index,
        obstacle_radii_cm=ingress_state.obstacle_radii_cm,
        maximum_xcat_radius_cm=
            ingress_state.maximum_xcat_radius_cm).valid

    external_predicted = growth_tree_from_seed(
        "ExternalPredicted", ingress_anchor.point;
        terminal_diameter_cm=0.02)
    external_anchor = VascularTreeSim.GrowthAnchor(
        external_predicted.root_vertex, 0, ingress_anchor.point)
    @test !VascularTreeSim._planned_commit_path_domain_audit(
        domain, external_anchor.point, [ingress_source], 0.05;
        tree=external_predicted, anchor=external_anchor,
        candidate_radius_cm=0.01,
        max_anchor_gap_cm=0.05).valid

    appended_ingress = VascularTreeSim._append_hierarchical_branch!(
        ingress_tree, ingress_index, ingress_state,
        ingress_anchor, [ingress_source], 1, 0.02;
        max_segment_length_cm=0.05,
        domain=domain,
        max_anchor_gap_cm=0.05,
        synchronize_gpu=false)
    @test appended_ingress.xcat_ingress_segment_count == 5
    @test all(==(
        VascularTreeSim.PREDICTED_XCAT_INGRESS_LABEL),
        ingress_tree.segment_label[appended_ingress.appended_segments])
    accepted_audit = growth_domain_audit(
        ingress_tree, domain; max_xcat_entry_gap_cm=0.05)
    @test accepted_audit.valid
    @test accepted_audit.allowed_xcat_entries == 1
    @test accepted_audit.allowed_xcat_entry_segments == 5
    @test !growth_domain_audit(
        ingress_tree, domain; max_xcat_entry_gap_cm=0.03).valid
end

@testset "Spatial terminal-edge broad phase is complete" begin
    rng = MersenneTwister(20260728)
    points = [SVector{3, Float64}(rand(rng, 3)) for _ in 1:80]
    neighbors = [Int[] for _ in points]
    costs = [Float64[] for _ in points]
    for first in eachindex(points), second in (first + 1):length(points)
        rand(rng) < 0.08 || continue
        distance = norm(points[second] - points[first])
        push!(neighbors[first], second); push!(costs[first], distance)
        push!(neighbors[second], first); push!(costs[second], distance)
    end
    graph = VascularTreeSim.DomainGraph(points, neighbors, costs)
    indexed_grid = VascularTreeSim._build_graph_spatial_grid(graph)
    all_vertex_grid = VascularTreeSim.GraphSpatialGrid(
        indexed_grid.points, indexed_grid.grid, 1.0e6)
    for _ in 1:40
        target = SVector{3, Float64}(rand(rng, 3))
        radius = 0.25 * rand(rng)
        indexed = VascularTreeSim._planned_terminal_edge_transitions(
            graph, indexed_grid, target, radius)
        brute = VascularTreeSim._planned_terminal_edge_transitions(
            graph, all_vertex_grid, target, radius)
        @test indexed == brute
    end
end

@testset "Blocked coarse terminal connectors receive bounded local refinement" begin
    domain = _full_vascular_unit_domain()
    portal = SVector(0.55, 0.55, 0.55)
    target = SVector(0.75, 0.55, 0.55)
    graph = VascularTreeSim.DomainGraph(
        SVector{3, Float64}[portal], [Int[]], [Float64[]])
    sgrid = VascularTreeSim._build_graph_spatial_grid(graph)

    vein_tree = _vascular_unit_tree(
        "RefinedVein", SVector(0.05, 0.05, 0.05),
        SVector(0.15, 0.05, 0.05);
        terminal_diameter_cm=0.02)
    vein_index = build_segment_index(vein_tree)
    collision_state = VascularTreeSim.GrowthCollisionState(
        vein_tree; use_gpu=false, segment_index=vein_index)

    obstacle_tree = _vascular_unit_tree(
        "BlockingArtery", SVector(0.65, 0.45, 0.55),
        SVector(0.65, 0.65, 0.55);
        terminal_diameter_cm=0.06)
    obstacle = growth_collision_obstacle(VascularNetwork(
        "BlockingArtery", :arterial, :away_from_root, "aorta",
        obstacle_tree))
    cache = VascularTreeSim.GrowthRoutingCache()

    coarse = VascularTreeSim._planned_terminal_graph_goals(
        vein_tree, vein_index, collision_state, graph, sgrid, domain,
        target, 0.01, 0.25;
        external_collision_obstacles=(obstacle,))
    @test isempty(coarse.indices)

    refined = VascularTreeSim._planned_refined_terminal_graph_goals(
        vein_tree, vein_index, collision_state, graph, sgrid, domain,
        target, 0.01, 0.25;
        external_collision_obstacles=(obstacle,),
        routing_cache=cache)
    @test refined.refinement
    @test refined.indices == [1]
    @test only(refined.connector_costs_cm) > norm(target - portal)
    connector = only(values(refined.connector_paths))
    @test last(connector) == target
    previous = portal
    for point in connector
        @test VascularTreeSim._segment_stays_in_domain(
            domain, previous, point)
        @test isempty(VascularTreeSim._growth_path_external_tree_collisions(
            previous, SVector{3, Float64}[point], 0.01, (obstacle,)))
        previous = point
    end
    @test refined.refinement_diagnostic.refined_goals == 1
    @test refined.refinement_diagnostic.gpu_screen_pairs == 0
end

@testset "Terminal refinement stitches coarse edges crossing its closed ball" begin
    domain = _full_vascular_unit_domain()
    target = SVector(0.55, 0.55, 0.55)
    first_portal = SVector(0.25, 0.55, 0.55)
    second_portal = SVector(0.85, 0.55, 0.55)
    graph = VascularTreeSim.DomainGraph(
        SVector{3, Float64}[first_portal, second_portal],
        [Int[2], Int[1]], [Float64[0.6], Float64[0.6]])
    sgrid = VascularTreeSim._build_graph_spatial_grid(graph)

    vein_tree = _vascular_unit_tree(
        "EdgeStitchedVein", SVector(0.05, 0.05, 0.05),
        SVector(0.15, 0.05, 0.05);
        terminal_diameter_cm=0.02)
    vein_index = build_segment_index(vein_tree)
    collision_state = VascularTreeSim.GrowthCollisionState(
        vein_tree; use_gpu=false, segment_index=vein_index)

    coarse = VascularTreeSim._planned_terminal_graph_goals(
        vein_tree, vein_index, collision_state, graph, sgrid, domain,
        target, 0.01, 0.2)
    @test isempty(coarse.indices)

    transitions, crossing_edges =
        VascularTreeSim._planned_terminal_edge_transitions(
            graph, target, 0.2)
    @test crossing_edges == 1
    @test length(transitions) == 2
    @test sort([transition.graph_index for transition in transitions]) == [1, 2]
    @test all(isapprox(norm(transition.point - target), 0.2;
                       atol=1.0e-12) for transition in transitions)

    refined = VascularTreeSim._planned_refined_terminal_graph_goals(
        vein_tree, vein_index, collision_state, graph, sgrid, domain,
        target, 0.01, 0.2;
        routing_cache=VascularTreeSim.GrowthRoutingCache())
    @test sort(refined.indices) == [1, 2]
    @test refined.refinement_diagnostic.coarse_vertex_portals == 0
    @test refined.refinement_diagnostic.crossing_graph_edges == 1
    @test refined.refinement_diagnostic.edge_transition_portals == 2
    @test refined.refinement_diagnostic.interface_graph_goals == 2
    for graph_index in refined.indices
        connector = refined.connector_paths[graph_index]
        @test isapprox(norm(first(connector) - target), 0.2;
                       atol=1.0e-12)
        @test last(connector) == target
        previous = graph.points[graph_index]
        for point in connector
            @test VascularTreeSim._segment_stays_in_domain(
                domain, previous, point)
            previous = point
        end
    end
end

@testset "Terminal refinement resolves subvoxel paired-vessel escape" begin
    domain = _full_vascular_unit_domain()
    domain.mask .= false
    domain.mask[6, 6, 6] = true
    target = SVector(0.501, 0.55, 0.55)
    portal = SVector(0.55, 0.55, 0.55)
    graph = VascularTreeSim.DomainGraph(
        SVector{3, Float64}[portal], [Int[]], [Float64[]])
    sgrid = VascularTreeSim._build_graph_spatial_grid(graph)

    vein_tree = _vascular_unit_tree(
        "SubvoxelVein", SVector(0.05, 0.05, 0.05),
        SVector(0.15, 0.05, 0.05);
        terminal_diameter_cm=0.008)
    vein_index = build_segment_index(vein_tree)
    collision_state = VascularTreeSim.GrowthCollisionState(
        vein_tree; use_gpu=false, segment_index=vein_index)
    obstacle_tree = GrowthTree(
        "PairedTerminalArtery",
        SVector{3, Float64}[
            SVector(0.513, 0.55, 0.53),
            SVector(0.513, 0.55, 0.57),
        ],
        [0, 1], [0, 1], [Int[2], Int[]],
        [1], [2], [0.008], ["paired_artery"], Bool[true], [0, 0],
        0.008, 1, 0.008)
    obstacle = growth_collision_obstacle(VascularNetwork(
        "PairedTerminalArtery", :arterial, :away_from_root, "aorta",
        obstacle_tree))

    @test isempty(VascularTreeSim._growth_point_external_tree_collisions(
        target, 0.004, (obstacle,)))
    coarse = VascularTreeSim._planned_terminal_graph_goals(
        vein_tree, vein_index, collision_state, graph, sgrid, domain,
        target, 0.004, 0.1;
        external_collision_obstacles=(obstacle,))
    @test isempty(coarse.indices)

    refined = VascularTreeSim._planned_refined_terminal_graph_goals(
        vein_tree, vein_index, collision_state, graph, sgrid, domain,
        target, 0.004, 0.1;
        external_collision_obstacles=(obstacle,),
        routing_cache=VascularTreeSim.GrowthRoutingCache())
    @test refined.indices == [1]
    @test refined.refinement_diagnostic.terminal_escape_finest_spacing_cm ==
        0.008
    @test refined.refinement_diagnostic.terminal_escape_level_count > 1
    @test refined.refinement_diagnostic.terminal_escape_stencil_neighbors == 26
    @test refined.refinement_diagnostic.terminal_escape_nodes > 0
    @test refined.refinement_diagnostic.target_clear_edges > 0
    @test refined.refinement_diagnostic.target_component_nodes > 2
    connector = refined.connector_paths[1]
    @test length(connector) > 1
    @test last(connector) == target
    previous = portal
    for point in connector
        @test isempty(VascularTreeSim._growth_path_external_tree_collisions(
            previous, SVector{3, Float64}[point], 0.004, (obstacle,)))
        previous = point
    end
end

@testset "Terminal refinement directly couples off-center interfaces" begin
    domain = _full_vascular_unit_domain()
    domain.mask .= false
    domain.mask[6, 6, 6] = true
    target = SVector(0.501, 0.55, 0.55)
    portal = SVector(0.505, 0.55, 0.55)
    graph = VascularTreeSim.DomainGraph(
        SVector{3, Float64}[portal], [Int[]], [Float64[]])
    sgrid = VascularTreeSim._build_graph_spatial_grid(graph)

    vein_tree = _vascular_unit_tree(
        "OffCenterInterfaceVein", SVector(0.05, 0.05, 0.05),
        SVector(0.15, 0.05, 0.05);
        terminal_diameter_cm=0.008)
    vein_index = build_segment_index(vein_tree)
    collision_state = VascularTreeSim.GrowthCollisionState(
        vein_tree; use_gpu=false, segment_index=vein_index)
    obstacle_tree = GrowthTree(
        "SubvoxelInterfaceBarrier",
        SVector{3, Float64}[
            SVector(0.53, 0.55, 0.45),
            SVector(0.53, 0.55, 0.65),
        ],
        [0, 1], [0, 1], [Int[2], Int[]],
        [1], [2], [0.03], ["barrier"], Bool[true], [0, 0],
        0.03, 1, 0.03)
    obstacle = growth_collision_obstacle(VascularNetwork(
        "SubvoxelInterfaceBarrier", :arterial, :away_from_root, "aorta",
        obstacle_tree))

    refined = VascularTreeSim._planned_refined_terminal_graph_goals(
        vein_tree, vein_index, collision_state, graph, sgrid, domain,
        target, 0.004, 0.1;
        external_collision_obstacles=(obstacle,),
        routing_cache=VascularTreeSim.GrowthRoutingCache())
    @test refined.indices == [1]
    @test refined.refinement_diagnostic.escape_interface_candidate_edges > 0
    @test refined.refinement_diagnostic.target_component_interface_nodes == 1
    connector = refined.connector_paths[1]
    @test connector == SVector{3, Float64}[target]
    @test last(connector) == target
    previous = portal
    for point in connector
        @test isempty(VascularTreeSim._growth_path_external_tree_collisions(
            previous, SVector{3, Float64}[point], 0.004, (obstacle,)))
        previous = point
    end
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
        global_reroute_wave_limit=7,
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
    @test result.network_results[artery.name].stats[
        "__global__"].global_reroute_wave_limit == 7
    @test result.network_results[vein.name].stats[
        "__global__"].global_reroute_wave_limit == 7
    @test result.cross_network_clearance_audits[
        (artery.name, vein.name)].valid
    @test tree_topology_audit(artery_tree).valid
    @test tree_topology_audit(vein_tree).valid
    arterial_morphometry = audit_vascular_morphometry(artery)
    venous_morphometry = audit_vascular_morphometry(vein)
    @test assert_vascular_morphometry!(arterial_morphometry) ===
        arterial_morphometry
    @test assert_vascular_morphometry!(venous_morphometry) ===
        venous_morphometry
    @test arterial_morphometry.terminal_count == 1
    @test venous_morphometry.terminal_count == 1
    @test arterial_morphometry.murray_segment_violation_count == 0
    @test venous_morphometry.murray_segment_violation_count == 0
    @test arterial_morphometry.terminal_path_length_cm.p95 > 0.0
    @test venous_morphometry.terminal_path_resistance_pa_s_m3.p95 > 0.0
end
