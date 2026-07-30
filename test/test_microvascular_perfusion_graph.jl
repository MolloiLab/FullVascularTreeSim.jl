@testset "Microvascular perfusion graph" begin
    spacing = SVector(0.1, 0.1, 0.1)
    origin = SVector(0.0, 0.0, 0.0)
    dummy_points = reshape([0.0, 0.0, 0.0], 1, 3)
    dummy_normals = reshape([1.0, 0.0, 0.0], 1, 3)
    dummy_grid = VascularTreeSim._build_point_grid(
        dummy_points, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    function test_domain(mask)
        return VoxelShellDomain(
            mask, origin, spacing, SVector(0.15, 0.15, 0.1),
            dummy_points, dummy_normals,
            Matrix{Float64}[], Matrix{Float64}[],
            dummy_grid, VascularTreeSim.PointCloudGrid[])
    end

    expected_permeability = pi * (3.1e-6)^4 * 1.2e9 / 24.0
    @test isotropic_microvascular_permeability_m2(
        6.2e-4, 1.2e5) ≈ expected_permeability
    @test_throws ErrorException isotropic_microvascular_permeability_m2(
        0.0, 1.2e5)

    domain = test_domain(trues(3, 3, 2))
    graph = build_microvascular_perfusion_graph(
        domain; worker_count=4)
    serial_graph = build_microvascular_perfusion_graph(
        domain; worker_count=1)
    @test graph.active_linear_indices ==
        serial_graph.active_linear_indices
    @test graph.active_id_by_linear == serial_graph.active_id_by_linear
    @test graph.face_from == serial_graph.face_from
    @test graph.face_to == serial_graph.face_to
    @test graph.face_axis == serial_graph.face_axis
    @test length(graph.active_linear_indices) == 18
    @test length(graph.face_from) == 33
    @test count(==(0x01), graph.face_axis) == 12
    @test count(==(0x02), graph.face_axis) == 12
    @test count(==(0x03), graph.face_axis) == 9

    audit = audit_microvascular_perfusion_graph(graph)
    @test audit.valid
    @test audit.node_count == 36
    @test audit.edge_count == 84
    @test audit.connected_component_count == 1
    @test audit.minimum_face_neighbor_count == 3
    @test audit.maximum_face_neighbor_count == 5
    @test audit.dangling_compartment_node_count == 0
    @test audit.cycle_rank == 49
    @test microvascular_cell_center_cm(graph, 1) ==
        SVector(0.05, 0.05, 0.05)
    @test microvascular_cell_center_cm(graph, 18) ≈
        SVector(0.25, 0.25, 0.15)

    viscosity = graph.apparent_viscosity_pa_s
    expected_face_conductance =
        graph.parameters.arterial_permeability_m2 / viscosity *
        (0.001 * 0.001) / 0.001
    @test all(value -> value ≈ expected_face_conductance,
        graph.arterial_face_conductance_m3_pa_s)
    expected_cell_flow = 0.8 * 1.055 * 0.001 * 1.0e-6 / 60.0
    expected_exchange = expected_cell_flow /
        ((32.0 - 18.0) * 0.30 * VascularTreeSim._MMHG_TO_PA)
    @test graph.exchange_conductance_m3_pa_s ≈ expected_exchange
    expected_beta = expected_exchange /
        (graph.cell_volume_cm3 * 1.0e-6)
    expected_mobility =
        graph.parameters.arterial_permeability_m2 / viscosity
    @test microvascular_redistribution_length_cm(graph) ≈
        100.0 * sqrt(expected_mobility / (2.0 * expected_beta))

    support_points = [
        0.05 0.05 0.05
        0.09 0.09 0.09
        0.25 0.25 0.15
    ]
    coverage = microvascular_support_coverage(graph, support_points)
    @test coverage.outside_support_count == 0
    @test coverage.maximum_cm ≈ sqrt(3.0) * 0.04
    @test coverage.p95_cm <= 0.5 * norm(spacing)
    outside_coverage = microvascular_support_coverage(
        graph, reshape([1.0, 1.0, 1.0], 1, 3))
    @test outside_coverage.outside_support_count == 1
    @test isinf(outside_coverage.p95_cm)
    source_coverage = microvascular_source_coverage(
        support_points, [0.05 0.05 0.05; 0.25 0.25 0.15];
        worker_count=2)
    serial_source_coverage = microvascular_source_coverage(
        support_points, [0.05 0.05 0.05; 0.25 0.25 0.15];
        worker_count=1)
    @test source_coverage.distances_cm ==
        serial_source_coverage.distances_cm
    @test source_coverage.source_count == 2
    @test source_coverage.point_count == 3
    @test source_coverage.maximum_cm ≈ sqrt(3.0) * 0.04

    function coupling_tree(name, points)
        return VascularTreeSim.GrowthTree(
            name, points,
            [0, 1, 2, 2], [0, 1, 2, 3],
            Vector{Int}[Int[2], Int[3, 4], Int[], Int[]],
            [1, 2, 2], [2, 3, 4], [0.02, 0.01, 0.01],
            ["fixed", "predicted", "predicted"],
            Bool[true, false, false], [2, 2, 1, 1],
            0.01, 1, 0.02)
    end
    artery_tree = coupling_tree(
        "PerfusionGraphArtery",
        SVector{3, Float64}[
            SVector(0.05, 0.05, 0.05),
            SVector(0.10, 0.10, 0.05),
            SVector(0.15, 0.10, 0.05),
            SVector(0.10, 0.15, 0.05),
        ])
    vein_tree = coupling_tree(
        "PerfusionGraphVein",
        SVector{3, Float64}[
            SVector(0.25, 0.25, 0.15),
            SVector(0.20, 0.20, 0.15),
            SVector(0.15, 0.20, 0.15),
            SVector(0.20, 0.15, 0.15),
        ])
    artery = VascularNetwork(
        artery_tree.name, :arterial, :away_from_root, "aorta", artery_tree)
    vein = VascularNetwork(
        vein_tree.name, :venous, :toward_root, "right_atrium", vein_tree)
    beds = PerfusionBed[
        PerfusionBed(
            1, SVector(0.15, 0.15, 0.10), artery_tree.vertices[3],
            vein_tree.vertices[3], 1.0, artery.name, vein.name,
            :lumped_microvascular_exchange),
        PerfusionBed(
            2, SVector(0.15, 0.15, 0.10), artery_tree.vertices[4],
            vein_tree.vertices[4], 1.0, artery.name, vein.name,
            :lumped_microvascular_exchange),
    ]
    exchanges = build_microvascular_exchanges(
        [artery, vein], beds;
        tissue_volume_cm3=18 * graph.cell_volume_cm3)
    couplings = build_microvascular_terminal_couplings(
        graph, [artery, vein], exchanges;
        arterial_support_radius_cm=0.13,
        venous_support_radius_cm=0.13,
        worker_count=4)
    serial_couplings = build_microvascular_terminal_couplings(
        graph, [artery, vein], exchanges;
        arterial_support_radius_cm=0.13,
        venous_support_radius_cm=0.13,
        worker_count=1)
    @test couplings.bed_id == Int32[1, 1, 2, 2]
    @test couplings.role == [:arterial, :venous, :arterial, :venous]
    @test couplings.cell_id == serial_couplings.cell_id
    @test couplings.weight == serial_couplings.weight
    @test couplings.edge_offsets == serial_couplings.edge_offsets
    coupling_audit = audit_microvascular_terminal_couplings(
        graph, couplings)
    @test coupling_audit.valid
    @test coupling_audit.arterial_terminal_count == 2
    @test coupling_audit.venous_terminal_count == 2
    @test coupling_audit.arterial_direct_cell_count > 0
    @test coupling_audit.venous_direct_cell_count > 0
    for terminal in eachindex(couplings.bed_id)
        edges = Int(couplings.edge_offsets[terminal]):(
            Int(couplings.edge_offsets[terminal + 1]) - 1)
        @test sum(couplings.weight[edges]) ≈ 1.0
        @test sum(couplings.weight[edges] .*
            couplings.total_conductance_m3_pa_s[terminal]) ≈
            couplings.total_conductance_m3_pa_s[terminal]
    end

    system = build_coupled_perfusion_system(
        [artery, vein], graph, couplings)
    system_audit = audit_coupled_perfusion_system(system)
    @test system_audit.valid
    @test system_audit.node_count == 44
    @test system_audit.macro_node_count == 8
    @test system_audit.resolved_edge_count == 6
    @test system_audit.microvascular_face_edge_count == 66
    @test system_audit.local_exchange_edge_count == 18
    @test system_audit.terminal_coupling_edge_count ==
        length(couplings.cell_id)
    @test system_audit.dangling_interior_node_count == 0
    @test system_audit.component_count == 1
    @test system_audit.cycle_rank > 0

    solution = solve_coupled_perfusion(
        system; backend=:cpu, relative_tolerance=1.0e-11,
        maximum_iterations=2_000)
    @test solution.converged
    @test solution.backend === :cpu
    @test solution.iterations > 0
    solution_audit = audit_coupled_perfusion_solution(
        system, solution;
        maximum_relative_mass_residual=1.0e-8,
        maximum_relative_node_residual=1.0e-8)
    @test solution_audit.valid
    @test solution_audit.relative_mass_residual <= 1.0e-8
    @test solution_audit.relative_node_residual <= 1.0e-8
    @test solution_audit.aortic_inflow_m3_s > 0.0
    @test solution_audit.right_atrial_outflow_m3_s > 0.0
    @test solution_audit.energy_dissipation_w > 0.0
    @test solution_audit.discrete_maximum_principle_valid
    field_audit = audit_coupled_perfusion_field(
        system, solution;
        maximum_quantile_sample_count=10,
        maximum_relative_flow_residual=1.0e-8)
    @test field_audit.valid
    @test field_audit.cell_count == system.cell_count
    @test field_audit.materially_reversed_cell_count == 0
    @test field_audit.total_exchange_flow_m3_s > 0.0
    @test field_audit.perfusion_ml_min_g.population_count ==
        system.cell_count
    @test field_audit.perfusion_ml_min_g.sample_count == 10
    @test field_audit.maximum_exchange_relative_residual <= 1.0e-8

    repeated_solution = solve_coupled_perfusion(
        system; backend=:cpu, relative_tolerance=1.0e-11,
        maximum_iterations=2_000)
    @test repeated_solution.pressure_pa == solution.pressure_pa
    @test repeated_solution.iterations == solution.iterations
    if gpu_available()
        gpu_solution = solve_coupled_perfusion(
            system; backend=:gpu, relative_tolerance=1.0e-11,
            maximum_iterations=2_000)
        @test gpu_solution.converged
        @test gpu_solution.backend === :gpu
        gpu_audit = audit_coupled_perfusion_solution(
            system, gpu_solution;
            maximum_relative_mass_residual=1.0e-8,
            maximum_relative_node_residual=1.0e-8)
        @test gpu_audit.valid
        pressure_span = maximum(solution.pressure_pa) -
            minimum(solution.pressure_pa)
        @test maximum(abs,
            gpu_solution.pressure_pa - solution.pressure_pa) /
            pressure_span <= 1.0e-8
    end

    mktempdir() do temporary_parent
        export_directory = joinpath(
            temporary_parent, "closed-perfusion-export")
        export_result = write_coupled_perfusion_graph_shards(
            export_directory, system; solution=solution,
            maximum_shard_bytes=64)
        @test isfile(export_result.manifest)
        @test isfile(joinpath(
            export_directory, "manifest.toml.sha256"))
        @test export_result.node_count == system_audit.node_count
        @test export_result.edge_count == system_audit.edge_count
        @test export_result.shard_count > export_result.array_count
        manifest = TOML.parsefile(export_result.manifest)
        @test manifest["complete"]
        @test manifest["schema"] ==
            "fullvascular-coupled-perfusion-graph-v1"
        @test manifest["counts"]["cycle_rank"] ==
            system_audit.cycle_rank
        @test manifest["solution"]["audit_valid"]
        @test manifest["solution"]["field_audit_valid"]
        @test manifest["solution"]["materially_reversed_cell_count"] == 0
        @test manifest["arrays"]["pressure_pa"]["element_count"] ==
            system.node_count
        for array in values(manifest["arrays"])
            for shard in array["shards"]
                shard_path = joinpath(export_directory, shard["file"])
                @test filesize(shard_path) == shard["byte_count"]
                @test VascularTreeSim._binary_shard_sha256(shard_path) ==
                    shard["sha256"]
            end
        end
        @test_throws ErrorException write_coupled_perfusion_graph_shards(
            export_directory, system; solution=solution)
    end

    disconnected_mask = falses(3, 3, 1)
    disconnected_mask[1, 1, 1] = true
    disconnected_mask[3, 3, 1] = true
    disconnected_domain = test_domain(disconnected_mask)
    @test_throws ErrorException build_microvascular_perfusion_graph(
        disconnected_domain)
    disconnected_graph = build_microvascular_perfusion_graph(
        disconnected_domain; require_six_face_connected=false)
    disconnected_audit =
        audit_microvascular_perfusion_graph(disconnected_graph)
    @test !disconnected_audit.valid
    @test disconnected_audit.connected_component_count == 2
    @test disconnected_audit.dangling_compartment_node_count == 4
end
