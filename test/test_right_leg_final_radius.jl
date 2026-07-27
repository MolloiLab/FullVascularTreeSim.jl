include(joinpath(@__DIR__, "..", "examples", "right_leg_xcat_50um_gpu.jl"))

function _right_leg_test_domain(mask::BitArray{3}, origin::SVector{3, Float64}; spacing=0.1)
    dummy_points = reshape([0.0, 0.0, 0.0], 1, 3)
    dummy_normals = reshape([1.0, 0.0, 0.0], 1, 3)
    dummy_grid = VascularTreeSim._build_point_grid(
        dummy_points, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    spacing_vec = SVector(spacing, spacing, spacing)
    return VoxelShellDomain(mask, origin, spacing_vec, origin,
        dummy_points, dummy_normals,
        Matrix{Float64}[], Matrix{Float64}[],
        dummy_grid, VascularTreeSim.PointCloudGrid[])
end

@testset "right-leg construction-only contract" begin
    example_source = read(joinpath(
        @__DIR__, "..", "examples", "right_leg_xcat_50um_gpu.jl"), String)
    engine_source = read(joinpath(
        @__DIR__, "..", "src", "growth_engine.jl"), String)
    flow_source = read(joinpath(
        @__DIR__, "..", "src", "flow_export.jl"), String)

    @test RIGHT_LEG_50UM_CONSTRUCTION_QUOTA == 1
    @test RIGHT_LEG_50UM_EXPLICIT_TERMINAL_UM == 8.0
    @test target_branch_count_mode_from_env(false) == "explicit"
    @test occursin("Post-growth geometry modification: disabled", example_source)
    @test !occursin("prepare_demand_plan_with_growth_closure!", flow_source)
    @test !occursin("_capacity_repair_frontiers", engine_source)
    @test !occursin("_growth_terminal_capacity_closure", engine_source)
    @test !occursin("prescribed_anchor_vertex", engine_source)
    @test !isfile(joinpath(
        @__DIR__, "..", "scripts", "replay_streamed_subdivision_checkpoint.jl"))

    root_diameters = [0.08]
    @test resolve_growth_target_branches(
        "12", "explicit", root_diameters, 0.01, 3.0, 3.0, Inf) ==
        (12, 12)

    coverage = [
        0.0 0.0 0.0
        2.0 0.0 0.0
    ]
    outlets = reshape([0.0, 0.0, 0.0], 1, 3)
    outlet_audit = planned_outlet_coverage_audit(
        coverage, outlets, 2.0; use_gpu=false)
    @test outlet_audit.p50_cm == 1.0
    @test outlet_audit.p95_cm ≈ 1.9
    @test outlet_audit.maximum_cm == 2.0
    @test outlet_audit.passed
    @test outlet_audit.minimum_audit_load == 2
    @test outlet_audit.minimum_site_separation_cm == Inf
    failed_separation_audit = planned_outlet_coverage_audit(
        coverage, [0.0 0.0 0.0; 0.1 0.0 0.0], 2.0;
        use_gpu=false, required_minimum_separation_cm=0.2)
    @test failed_separation_audit.coverage_passed
    @test !failed_separation_audit.separation_passed
    @test !failed_separation_audit.passed
end
@testset "right-leg aligned target quadrature" begin
    target = _right_leg_test_domain(trues(4, 1, 1), SVector(0.0, 0.0, 0.0))
    muscle_mask = trues(6, 1, 1)
    muscle_mask[4, 1, 1] = false
    muscle_mask[5, 1, 1] = false
    muscle = _right_leg_test_domain(muscle_mask, SVector(-0.1, 0.0, 0.0))

    aligned_muscle, nonmuscle = nrb_target_partition_domains(target, muscle)
    @test aligned_muscle.origin_cm == target.origin_cm
    @test nonmuscle.origin_cm == target.origin_cm
    @test count(aligned_muscle.mask) == 2
    @test count(nonmuscle.mask) == 2
    @test all((aligned_muscle.mask .| nonmuscle.mask) .== target.mask)
    @test count(aligned_muscle.mask .& nonmuscle.mask) == 0

    weights = parse_target_demand_weights("muscle=1.0,nonmuscle_soft=1.0")
    points, audit = random_points_in_nrb_targets(target, muscle, 4;
        target_tissue_mode="soft",
        demand_mode="weighted",
        class_weights=weights,
        sampling_method="deterministic",
        demand_profile="explicit_user_prior",
        demand_basis="unit-test density")
    @test size(points) == (4, 3)
    @test all(i -> point_in_domain(target,
        SVector(points[i, 1], points[i, 2], points[i, 3])), axes(points, 1))
    @test sum(row.sampled_count for row in audit) == 4

    invalid_aggregate = parse_target_demand_weights(
        "muscle=1.0,skin=0.2,fat=0.1,envelope=0.2,other_soft=0.2")
    @test_throws ErrorException random_points_in_nrb_targets(target, muscle, 4;
        target_tissue_mode="soft",
        demand_mode="weighted",
        class_weights=invalid_aggregate,
        sampling_method="deterministic")

    resting = parse_target_demand_weights(default_target_demand_weights_spec("resting_metabolic_proxy"))
    @test resting["muscle"] == 1.0
    @test resting["nonmuscle_soft"] ≈ 12 / 13
end

@testset "right-leg root-reachable route normalization" begin
    route_mask = falses(6, 3, 1)
    route_mask[1:4, 2, 1] .= true
    route_mask[6, 3, 1] = true
    target = _right_leg_test_domain(copy(route_mask),
        SVector(0.0, 0.0, 0.0))
    root_path = XCATSeedPath(
        "root_artery", [1, 2],
        SVector{3, Float64}[
            SVector(0.05, 0.15, 0.05),
            SVector(0.25, 0.15, 0.05)],
        [0.1, 0.1])
    connected_path = XCATSeedPath(
        "connected_artery", [1, 2],
        SVector{3, Float64}[
            SVector(0.25, 0.15, 0.05),
            SVector(0.35, 0.15, 0.05)],
        [0.05, 0.05])

    retained_target, retained_route, audit =
        normalize_root_reachable_route_domain(
            target, route_mask,
            SVector(0.0, 0.0, 0.0), SVector(0.1, 0.1, 0.1),
            root_path, [root_path, connected_path];
            max_removed_fraction=0.25)
    @test count(retained_route) == 4
    @test count(retained_target.mask) == 4
    @test !retained_route[6, 3, 1]
    @test audit.connectivity == "face_6"
    @test audit.route_voxels_removed == 1
    @test audit.target_voxels_removed == 1
    @test audit.route_removed_fraction == 0.2
    crossing_path = XCATSeedPath(
        "crossing_artery", [1, 2],
        SVector{3, Float64}[
            SVector(-0.05, 0.15, 0.05),
            SVector(0.45, 0.15, 0.05)],
        [0.05, 0.05])
    @test _path_touches_mask_component(
        crossing_path, retained_route,
        SVector(0.0, 0.0, 0.0), SVector(0.1, 0.1, 0.1))
    mktempdir() do directory
        audit_path = write_route_component_audit_csv(
            joinpath(directory, "route_component.csv"), audit)
        rows = readlines(audit_path)
        @test length(rows) == 2
        @test occursin("route_voxels_removed", rows[1])
        @test occursin("root_artery", rows[2])
    end

    @test_throws ErrorException normalize_root_reachable_route_domain(
        target, route_mask,
        SVector(0.0, 0.0, 0.0), SVector(0.1, 0.1, 0.1),
        root_path, [root_path]; max_removed_fraction=0.1)

    disconnected_path = XCATSeedPath(
        "disconnected_artery", [1, 2],
        SVector{3, Float64}[
            SVector(0.55, 0.25, 0.05),
            SVector(0.55, 0.25, 0.05)],
        [0.05, 0.05])
    @test_throws ErrorException normalize_root_reachable_route_domain(
        target, route_mask,
        SVector(0.0, 0.0, 0.0), SVector(0.1, 0.1, 0.1),
        root_path, [root_path, disconnected_path];
        max_removed_fraction=0.25)

    example_source = read(joinpath(
        @__DIR__, "..", "examples", "right_leg_xcat_50um_gpu.jl"), String)
    @test occursin(
        "mark_paths_in_mask!(route_mask, fixed_artery_paths", example_source)
    @test !occursin(
        "mark_paths_in_mask!(route_mask, selected_fixed_paths", example_source)
end

@testset "right-leg validation target ROI" begin
    bounds = parse_optional_bounds_cm("0.1,0.3,0.0,0.2,0.0,0.2")
    @test bounds.lo == SVector(0.1, 0.0, 0.0)
    @test bounds.hi == SVector(0.3, 0.2, 0.2)
    @test parse_optional_bounds_cm("  ") === nothing
    @test_throws ErrorException parse_optional_bounds_cm("0,1,2")
    @test_throws ErrorException parse_optional_bounds_cm("1,0,0,1,0,1")

    source = _right_leg_test_domain(trues(5, 3, 3), SVector(0.0, 0.0, 0.0))
    cropped = crop_target_domain_to_bounds(source, bounds)
    @test count(cropped.mask) == 8
    @test all(cropped.mask[2:3, 1:2, 1:2])
    @test !cropped.mask[1, 1, 1]
    @test !cropped.mask[4, 1, 1]
    @test !cropped.mask[2, 3, 1]
    @test !cropped.mask[2, 1, 3]
    @test source.mask == trues(5, 3, 3)
end

@testset "cumulative p95 stall progress" begin
    insufficient = VascularTreeSim._stall_progress_update(1.99, 2.0, 0.1, 1.0e-6, 0.01)
    @test insufficient.rounds == 1
    @test insufficient.reference == 2.0
    @test insufficient.required ≈ 0.019

    sufficient = VascularTreeSim._stall_progress_update(1.98, 2.0, 0.1, 1.0e-6, 0.01)
    @test sufficient.rounds == 0
    @test sufficient.reference == 1.98
end
