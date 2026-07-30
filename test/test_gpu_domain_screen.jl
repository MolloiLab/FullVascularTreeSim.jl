function _gpu_domain_test_fixture()
    mask = trues(5, 4, 3)
    mask[3, 2, 2] = false
    mask[2, 2, 2] = false
    empty_grid = PointCloudGrid(
        1.0, (0.0, 0.0, 0.0), (1, 1, 1),
        Dict{Int, Vector{Int}}())
    return VoxelShellDomain(
        mask,
        SVector(0.0, 0.0, 0.0),
        SVector(1.0, 1.0, 1.0),
        SVector(2.5, 2.0, 1.5),
        zeros(0, 3), zeros(0, 3),
        Matrix{Float64}[], Matrix{Float64}[],
        empty_grid, PointCloudGrid[])
end

@testset "exact GPU-first voxel-domain screening contract" begin
    domain = _gpu_domain_test_fixture()
    starts = [
        0.2 0.2 0.2
        0.2 1.5 1.5
        0.5 1.5 1.5
        1.5 2.5 1.5
        4.8 3.8 2.8
        0.0 0.5 0.5
    ]
    stops = [
        0.8 0.8 0.8
        4.8 1.5 1.5
        1.5 0.5 1.5
        1.5 2.5 1.5
        5.2 3.8 2.8
        0.8 0.5 0.5
    ]
    scalar = BitVector(map(1:size(starts, 1)) do segment
        VascularTreeSim._segment_stays_in_voxel_domain(
            domain,
            SVector{3, Float64}(starts[segment, :]),
            SVector{3, Float64}(stops[segment, :]))
    end)
    screened = VascularTreeSim._certified_gpu_segment_domain_screen(
        domain, starts, stops)
    @test screened.audit.valid
    @test screened.audit.scope == :exact_voxel_domain_containment
    @test screened.audit.backend == :cpu_exact_dda
    @test screened.audit.cpu_rechecks == size(starts, 1)
    @test screened.audit.gpu_certified_valid == 0
    @test screened.valid == scalar
    @test screened.requires_constrained_fallback == .!scalar
    @test scalar == BitVector([true, false, true, true, false, true])
    @test screened.audit.accepted_segments +
        screened.audit.rejected_segments == size(starts, 1)

    prospective = VascularTreeSim._prospective_level_segment_batch(
        starts[1:2, :], stops[1:2, :], [0.01, 0.01],
        Int32[1, 3], Int32[2, 4], falses(2);
        domain=domain, grid_cell_size_cm=0.5)
    @test prospective.audit.domain_rejected_count == 1
    @test prospective.selected == BitVector([true, false])
    @test prospective.domain_rejected == BitVector([false, true])

    empty = VascularTreeSim._certified_gpu_segment_domain_screen(
        domain, zeros(0, 3), zeros(0, 3))
    @test isempty(empty.valid)
    @test empty.audit.segment_count == 0
    @test_throws ErrorException begin
        VascularTreeSim._certified_gpu_segment_domain_screen(
            domain, zeros(2, 2), zeros(2, 2))
    end
    bad = copy(starts)
    bad[1, 1] = NaN
    @test_throws ErrorException begin
        VascularTreeSim._certified_gpu_segment_domain_screen(
            domain, bad, stops)
    end
end

@testset "finite-radius voxel-domain capsule containment" begin
    domain = _gpu_domain_test_fixture()
    box_lower = SVector(0.0, 0.0, 0.0)
    box_upper = SVector(1.0, 1.0, 1.0)
    @test VascularTreeSim._segment_aabb_distance2(
        SVector(-1.0, 0.5, 0.5), SVector(-0.2, 0.5, 0.5),
        box_lower, box_upper) ≈ 0.04 atol=1.0e-15
    @test VascularTreeSim._segment_aabb_distance2(
        SVector(-1.0, -1.0, -1.0), SVector(2.0, 2.0, 2.0),
        box_lower, box_upper) == 0.0

    starts = [
        0.5 0.5 0.5
        0.5 0.5 0.5
        0.5 1.5 1.5
        0.5 1.5 1.5
        0.5 1.5 1.5
    ]
    stops = [
        0.8 0.5 0.5
        0.8 0.5 0.5
        0.5 1.5 1.5
        0.5 1.5 1.5
        1.5 0.5 1.5
    ]
    radii = [0.19, 0.6, 0.4, 0.6, 0.01]
    expected = BitVector([true, false, true, false, false])
    scalar = BitVector(map(eachindex(radii)) do segment
        VascularTreeSim._capsule_stays_in_voxel_domain(
            domain,
            SVector{3, Float64}(starts[segment, :]),
            SVector{3, Float64}(stops[segment, :]),
            radii[segment])
    end)
    @test scalar == expected
    screened = VascularTreeSim._certified_gpu_capsule_domain_screen(
        domain, starts, stops, radii)
    @test screened.valid == expected
    @test screened.audit.scope ==
        :exact_finite_radius_voxel_domain_containment
    @test screened.audit.cpu_rechecks == length(radii)
    @test screened.audit.gpu_certified_valid == 0
    @test screened.audit.zero_margin_boundary_contact_accepted == false

    prospective = VascularTreeSim._prospective_level_segment_batch(
        starts[[1, 5], :], stops[[1, 5], :], radii[[1, 5]],
        Int32[1, 3], Int32[2, 4], falses(2);
        domain=domain, grid_cell_size_cm=0.5)
    @test prospective.selected == BitVector([true, false])
    @test prospective.domain_rejected == BitVector([false, true])

    empty = VascularTreeSim._certified_gpu_capsule_domain_screen(
        domain, zeros(0, 3), zeros(0, 3), Float64[])
    @test isempty(empty.valid)
    @test_throws ErrorException begin
        VascularTreeSim._certified_gpu_capsule_domain_screen(
            domain, starts, stops, fill(0.0, size(starts, 1)))
    end

    # A six-face edge joins centers of adjacent grid-aligned boxes. For every
    # complement box, segment distance is minimized at one endpoint, so its
    # lumen is contained exactly when both endpoint spheres are contained.
    compact = VascularTreeSim._compact_voxel_routing_domain(domain)
    for radius_cm in (0.01, 0.24, 0.51),
            active in eachindex(compact.linear_by_active), direction in 1:6
        neighbor = VascularTreeSim._voxel_neighbor_active_id(
            compact, active, direction)
        neighbor == 0 && continue
        start = VascularTreeSim._voxel_active_point(
            compact, domain, active)
        stop = VascularTreeSim._voxel_active_point(
            compact, domain, neighbor)
        segment_valid = VascularTreeSim._capsule_stays_in_voxel_domain(
            domain, start, stop, radius_cm)
        endpoint_valid =
            VascularTreeSim._capsule_stays_in_voxel_domain(
                domain, start, start, radius_cm) &&
            VascularTreeSim._capsule_stays_in_voxel_domain(
                domain, stop, stop, radius_cm)
        @test segment_valid == endpoint_valid
    end
end
