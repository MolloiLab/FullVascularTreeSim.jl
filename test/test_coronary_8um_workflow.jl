using TOML

@testset "coronary 8 um production workflow contract" begin
    root = dirname(@__DIR__)
    production_path = joinpath(root, "configs", "coronary_8um_flow.toml")
    smoke_path = joinpath(root, "configs", "coronary_8um_flow_smoke.toml")
    runner_path = joinpath(root, "examples", "run_coronary_8um_flow.jl")
    launcher_path = joinpath(root, "scripts", "launch_coronary_8um_flow_full.sh")
    auditor_path = joinpath(root, "scripts", "audit_coronary_flow_csv.py")
    connectivity_auditor_path = joinpath(
        root, "scripts", "audit_coronary_domain_connectivity.jl")
    fixed_access_auditor_path = joinpath(
        root, "scripts", "audit_disconnected_fixed_vessel_access.jl")
    graph_routing_path = joinpath(root, "src", "graph_routing.jl")
    flow_export_path = joinpath(root, "src", "flow_export.jl")
    method_path = joinpath(root, "docs", "coronary-demand-conditioned-method.md")

    for path in (production_path, smoke_path, runner_path, launcher_path,
                 auditor_path, connectivity_auditor_path,
                 fixed_access_auditor_path, graph_routing_path,
                 flow_export_path, method_path)
        @test isfile(path)
    end

    for path in (production_path, smoke_path)
        parsed = TOML.parsefile(path)
        config = load_organ_config(path)
        run = parsed["coronary_flow_run"]
        @test config.subdivision_terminal_diameter_cm == 8.0e-4
        @test run["required_final_terminal_diameter_um"] == 8.0
        @test run["expected_nrb_sha256"] ==
            "6a082f348528320e6151f65384acf0fe66b48e7095ebd510e342c8a1aa07de75"
        @test sort([spec.name for spec in config.vessel_trees]) == ["LAD", "LCX", "RCA"]
        @test all(spec.root_diameter_override_cm == 0.0 for spec in config.vessel_trees)
        @test all(spec.root_capacity_diameter_cm > 0.0 for spec in config.vessel_trees)
        @test run["max_anchor_gap_cm"] > 0.0
        @test run["max_target_graph_snap_cm"] > 0.0
        @test run["use_astar_routing"] == true
        @test run["exhaustive_frontier_search"] == true
        @test run["domain_component_policy"] ==
            "largest_six_face_component"
        @test 0.0 < run["minimum_largest_domain_component_fraction"] <= 1.0
        @test run["max_unclaimed_target_fraction"] == 0.0
        @test run["require_six_face_connected_route_graph"] == true
        @test run["refinement_use_astar_routing"] == true
        @test run["refinement_snap_terminal_to_proposal"] == false
        @test run["compact_coverage_distance_mode"] == "terminal_tips"
        @test config.graph_jitter_cm == 0.0
        @test run["subdivision_mode"] == "demand_conditioned"
        @test run["demand_sampling_method"] == "bcc"
        @test run["maximum_nearest_demand_reassignments"] == 0
        @test run["maximum_endpoint_offset_supply_radius_multiplier"] == 1.0
        @test run["maximum_demand_refinement_sites_per_round"] > 0
        @test sort(collect(keys(run["morphometric_reference_segments_by_tree"]))) ==
            ["LAD", "LCX", "RCA"]
        @test run["virtual_flow_inlet_length_cm"] > 1.0e-6
        @test config.subdivision_clip_below_diameter_cm == 0.0
        levels = murray_binary_subdivision_levels(
            config.terminal_diameter_cm,
            config.subdivision_terminal_diameter_cm;
            gamma=config.murray_gamma)
        @test levels == 14
        @test config.terminal_diameter_cm ≈
            config.subdivision_terminal_diameter_cm * 2.0^(levels / config.murray_gamma)
        if path == production_path
            @test run["demand_target_count"] == 2_545_000
            @test run["require_morphometric_target_count"] == true
            @test run["demand_guided_compact_refinement"] == true
            @test run["maximum_demand_refinement_rounds"] > 0
            ratio = 2.0^(-1.0 / config.murray_gamma)
            reach_cm = run["subdivision_length_to_diameter"] * sum(
                config.terminal_diameter_cm * ratio^level
                for level in 1:levels)
            @test run["coverage_basis"] ==
                "demand_conditioned_construction_envelope"
            @test config.target_p95_distance_cm ≈ reach_cm
            @test config.target_max_distance_cm ≈ 2.0 * reach_cm
        end
    end

    runner = read(runner_path, String)
    @test Meta.parseall(runner) isa Expr
    @test occursin("assert_fixed_segment_geometry_preserved!", runner)
    @test occursin("write_streamed_subdivided_arterial_csv", runner)
    @test occursin("*_segments.csv", runner)
    @test !occursin("tree.segment_diameter_cm[i] *=", runner)
    @test occursin(".partial", runner)
    @test occursin("normalize_flow_root!", runner)
    @test occursin("virtual_flow_inlet", runner)
    @test occursin("Base.invokelatest(CUDA.functional)", runner)
    @test occursin("PRELOAD_CUDA_FOR_RUN", runner)
    @test occursin("Base.invokelatest(grow_trees_mcp!", runner)
    @test occursin("VTS_GROWTH_CHECKPOINT_PATH", runner)
    @test occursin("Serialization.deserialize", runner)
    @test occursin("write_validated_compact_growth_checkpoint", runner)
    @test occursin("accepted_compact_growth_checkpoint", runner)
    @test occursin("partition_demand_points_by_tree", runner)
    @test occursin("demand_points_sha256", runner)
    @test occursin("maximum_nearest_reassignments", runner)
    @test occursin("nearest_terminal_demand_audit", runner)
    @test occursin("propose_terminal_refinement_points", runner)
    @test occursin("demand_refinement_history", runner)
    @test occursin("restrict_domain_to_largest_component", runner)
    @test occursin("excluded_domain_voxels.csv", runner)
    @test occursin("compact_growth_domain_audits", runner)
    @test occursin("ensure_six_face_graph_connectivity", runner)
    @test occursin("route_graph_connectivity_proof", runner)
    @test occursin("route_graph_component_count", runner)
    @test occursin("Proposal count is not conserved", runner)
    @test occursin("use_astar_routing=refinement_use_astar_routing", runner)
    @test occursin("snap_terminal_to_target=refinement_snap_terminal_to_proposal", runner)
    @test occursin("coverage_distance_mode=compact_coverage_distance_mode", runner)
    @test occursin("exhaustive_frontier_search=exhaustive_frontier_search", runner)
    @test occursin("Growth checkpoint coverage observable does not match", runner)

    method = read(method_path, String)
    @test occursin("Conservation proof", method)
    @test occursin("porcine", method)
    @test occursin("zero non-nearest demand reassignment", method)
    @test occursin("does not yet construct coronary veins", method)
    @test occursin("Distance to a closed segment is 1-Lipschitz", method)
    @test occursin("b_i > G", method)
    @test occursin("finite graph", method)
    @test occursin("proposal sites are not conserved", method)
    @test occursin("distance(x, C_i) <= distance(x, T_i)", method)

    connectivity_auditor = read(connectivity_auditor_path, String)
    @test occursin("six-face", connectivity_auditor)
    @test occursin("disconnected_components.csv", connectivity_auditor)
    @test occursin("restricted_domain_tree_audits", connectivity_auditor)
    fixed_access_auditor = read(fixed_access_auditor_path, String)
    @test occursin("1-Lipschitz", fixed_access_auditor)
    @test occursin("lower_bound > max_entry_gap", fixed_access_auditor)
    @test !occursin("Random", fixed_access_auditor)

    launcher = read(launcher_path, String)
    @test occursin("/media/molloi-lab/2TB4/Artin", launcher)
    @test occursin("nvidia-smi", launcher)
    @test occursin("CUDA_VISIBLE_DEVICES", launcher)
    @test occursin("ARTIN_LIMIT_KIB", launcher)
    @test occursin("GROWTH_CHECKPOINT", launcher)
    @test occursin("VTS_EXPECTED_GROWTH_CHECKPOINT_SHA256", launcher)
    @test occursin("growth_checkpoint_sha256", launcher)
    @test occursin("VTS_CHECKPOINT_KEEP:-1000000", launcher)
    @test !occursin("rm ", launcher)
    @test !occursin("rm -", launcher)

    graph_routing = read(graph_routing_path, String)
    @test occursin("_subdivision_edge_stays_in_domain", graph_routing)
    @test occursin("_segment_centerline_stays_in_domain", graph_routing)
    @test occursin("_augment_blockwise_six_face_connectivity!", graph_routing)
    @test occursin("positive-face-adjacent", graph_routing)

    flow_export = read(flow_export_path, String)
    @test occursin("theta_phase", flow_export)
    @test occursin("(attempt - 1) / max_attempts", flow_export)
end
