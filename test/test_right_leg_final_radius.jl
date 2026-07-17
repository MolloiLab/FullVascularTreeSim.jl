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

@testset "right-leg final terminal supply radius" begin
    example_source = read(joinpath(
        @__DIR__, "..", "examples", "right_leg_xcat_50um_gpu.jl"), String)
    @test !occursin("final_geometry_supply_radius_cm", example_source)
    launcher_source = read(joinpath(
        @__DIR__, "..", "scripts", "launch_right_leg_original_style_8um_full.sh"), String)
    @test occursin("VTS_CONSTRUCTION_QUOTA", launcher_source)
    @test RIGHT_LEG_50UM_CONSTRUCTION_QUOTA == 66
    @test RIGHT_LEG_50UM_EXPLICIT_TERMINAL_UM ==
        8.0 * cbrt(RIGHT_LEG_50UM_CONSTRUCTION_QUOTA)
    @test demand_conditioned_subdivision_capacity(
        RIGHT_LEG_50UM_EXPLICIT_TERMINAL_UM / 1.0e4,
        8.0 / 1.0e4;
        gamma=3.0,
        proximal_gamma=2.0,
        transition_diameter_cm=0.02) == 66
    @test isnothing(enforce_construction_quota(66, 66))
    @test isnothing(enforce_construction_quota(64, 66; active=false))
    @test_throws ErrorException enforce_construction_quota(64, 66)
    binary16_growth_cm = (8.0 * cbrt(16.0)) / 1.0e4
    final8_cm = 8.0 / 1.0e4
    binary16_factor = subdivision_leaf_factor(
        binary16_growth_cm, final8_cm; gamma=3.0)
    @test binary16_factor == 16
    capacity17_growth_cm = final8_cm * cbrt(17.0)
    @test demand_conditioned_subdivision_capacity(
        capacity17_growth_cm, final8_cm;
        gamma=3.0,
        proximal_gamma=2.0,
        transition_diameter_cm=0.02) == 17
    @test subdivision_leaf_factor(
        capacity17_growth_cm, final8_cm; gamma=3.0) == 32
    binary16_growth_count, _ = resolve_growth_target_branches(
        "20000000", "final_subdivision", binary16_factor, [0.7847],
        binary16_growth_cm, 3.0, 2.0, 0.02)
    @test binary16_growth_count == 1_250_000
    @test projected_final_terminal_count(
        binary16_growth_count, binary16_factor, 20_000_000,
        "final_subdivision", "demand_conditioned") == 20_000_000
    @test projected_final_terminal_count(
        binary16_growth_count, binary16_factor, 20_000_000,
        "final_subdivision", "symmetric_murray") == 20_000_000
    capacity17_growth_count, _ = resolve_growth_target_branches(
        "20000000", "final_subdivision", 17, [0.7847],
        capacity17_growth_cm, 3.0, 2.0, 0.02)
    @test capacity17_growth_count == 1_176_471
    capacity64_growth_count, _ = resolve_growth_target_branches(
        "20000000", "final_subdivision", 64, [0.7847],
        final8_cm * cbrt(64.0), 3.0, 2.0, 0.02;
        minimum_routed_branches=1_176_471)
    @test capacity64_growth_count == 1_176_471
    bounded_capacity64_growth_count, _ = resolve_growth_target_branches(
        "131712", "final_subdivision", 64, [0.7847],
        final8_cm * cbrt(64.0), 3.0, 2.0, 0.02;
        minimum_routed_branches=7_748)
    @test bounded_capacity64_growth_count == 7_748
    @test_throws ErrorException resolve_growth_target_branches(
        "131712", "final_subdivision", 64, [0.7847],
        final8_cm * cbrt(64.0), 3.0, 2.0, 0.02;
        minimum_routed_branches=-1)
    @test !requires_exact_routed_branch_count(
        "final_subdivision", "demand_conditioned", true)
    @test requires_exact_routed_branch_count(
        "final_subdivision", "symmetric_murray", true)
    @test requires_exact_routed_branch_count(
        "final_subdivision", "demand_conditioned", false)
    @test !requires_exact_routed_branch_count(
        "explicit", "demand_conditioned", true)

    full_capacity_contract = validate_routed_capacity_contract(
        1_176_471, 364_457, 20_000_000, 66;
        allow_capacity_limited_target=true)
    @test full_capacity_contract.routed_branch_cap == 364_457
    @test full_capacity_contract.capacity_limited
    @test full_capacity_contract.aggregate_final_capacity == 24_054_162
    ordinary_capacity_contract = validate_routed_capacity_contract(
        100, 200, 6_600, 66)
    @test ordinary_capacity_contract.routed_branch_cap == 100
    @test !ordinary_capacity_contract.capacity_limited
    @test_throws ErrorException validate_routed_capacity_contract(
        1_176_471, 364_457, 20_000_000, 66)
    @test_throws ErrorException validate_routed_capacity_contract(
        1_176_471, 300_000, 20_000_000, 66;
        allow_capacity_limited_target=true)
    @test_throws ErrorException validate_routed_capacity_contract(
        100, 200, 20_000, 66)

    local_plan = (
        capacity_reassigned_targets=0,
        max_territory_projection_cm=0.001,
        max_demand_endpoint_offset_cm=0.002,
    )
    @test assert_demand_plan_locality(local_plan, 0.01) == local_plan
    @test_throws ErrorException assert_demand_plan_locality((
        capacity_reassigned_targets=1,
        max_territory_projection_cm=0.0,
        max_demand_endpoint_offset_cm=0.0,
    ), 0.01)
    @test_throws ErrorException assert_demand_plan_locality((
        capacity_reassigned_targets=0,
        max_territory_projection_cm=0.0101,
        max_demand_endpoint_offset_cm=0.0,
    ), 0.01)
    @test_throws ErrorException assert_demand_plan_locality((
        capacity_reassigned_targets=0,
        max_territory_projection_cm=0.0,
        max_demand_endpoint_offset_cm=0.0101,
    ), 0.01)
    @test_throws ErrorException assert_demand_plan_locality(local_plan, -0.01)

    growth_terminal_cm = 200.0 / 1.0e4
    final_terminal_cm = 8.0 / 1.0e4
    factor = subdivision_leaf_factor(growth_terminal_cm, final_terminal_cm; gamma=3.0)
    @test factor == 16384

    target_branches, requested = resolve_growth_target_branches(
        "20000000",
        "final_subdivision",
        factor,
        [0.7847],
        growth_terminal_cm,
        3.0,
        2.0,
        growth_terminal_cm)
    @test requested == 20_000_000
    @test target_branches == 1221

    projected_final_terminals = projected_final_terminal_count(
        target_branches, factor, requested, "final_subdivision",
        "demand_conditioned")
    final_radius_cm, final_basis = resolve_effective_supply_radius(
        "auto",
        12_909.839,
        projected_final_terminals;
        count_basis="projected final terminal count")
    routed_radius_cm, _ = resolve_effective_supply_radius(
        "auto",
        12_909.839,
        target_branches;
        count_basis="routed growth terminal count")

    @test projected_final_terminals == 20_000_000
    @test final_radius_cm * 10.0 ≈ 0.536 atol=0.001
    @test routed_radius_cm * 10.0 ≈ 13.616 atol=0.001
    @test occursin("projected final terminal count", final_basis)

    chain_sum_cm = subdivision_chain_diameter_sum_cm(growth_terminal_cm, final_terminal_cm; gamma=3.0)
    ld_auto, ld_basis = resolve_subdivision_ld_ratio(
        "auto_equal_volume",
        growth_terminal_cm,
        final_terminal_cm,
        3.0,
        final_radius_cm,
        factor)
    @test chain_sum_cm > 0.0
    @test ld_auto ≈ (final_radius_cm * cbrt(Float64(factor))) / chain_sum_cm
    @test 17.0 < ld_auto < 20.0
    @test occursin("equal-volume", ld_basis)

    ld_explicit, ld_explicit_basis = resolve_subdivision_ld_ratio(
        "12.5",
        growth_terminal_cm,
        final_terminal_cm,
        3.0,
        final_radius_cm,
        factor)
    @test ld_explicit == 12.5
    @test occursin("explicit", ld_explicit_basis)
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
