@testset "XCAT centerline cap trimming" begin
    centers = [SVector(Float64(i), 0.0, 0.0) for i in 1:5]

    taper_radii = [0.0, 1.0, 0.4, 0.05, 0.0]
    trimmed_centers, trimmed_radii = VascularTreeSim._trim_centerline_caps(centers, taper_radii)
    @test trimmed_centers == centers[2:4]
    @test trimmed_radii == taper_radii[2:4]

    numerical_cap_radii = [1e-12, 1.0, 0.4, 1e-12]
    trimmed_centers, trimmed_radii = VascularTreeSim._trim_centerline_caps(
        centers[1:4], numerical_cap_radii; radius_atol=1e-9, radius_rtol=0.0)
    @test trimmed_centers == centers[2:3]
    @test trimmed_radii == numerical_cap_radii[2:3]

    @test_throws ErrorException VascularTreeSim._trim_centerline_caps(centers, [0.0, -1.0, 0.0, 0.0, 0.0])
    @test_throws ErrorException VascularTreeSim._trim_centerline_caps(centers, [0.0, Inf, 0.0, 0.0, 0.0])
end

@testset "XCAT ring equivalent radius" begin
    n = 720
    circle = [SVector(cos(θ), sin(θ), 2.0) for θ in range(0.0, 2pi; length=n + 1)[1:end-1]]
    center, radius = VascularTreeSim._xcat_ring_center_radius(circle)
    @test center ≈ SVector(0.0, 0.0, 2.0) atol=1e-12
    @test radius ≈ 1.0 rtol=2e-5

    a = 2.0
    b = 0.5
    ellipse = [SVector(a * cos(θ), b * sin(θ), -1.0) for θ in range(0.0, 2pi; length=n + 1)[1:end-1]]
    center, radius = VascularTreeSim._xcat_ring_center_radius(ellipse)
    mean_boundary_radius = mean(norm.(ellipse .- Ref(center)))
    @test center ≈ SVector(0.0, 0.0, -1.0) atol=1e-12
    @test radius ≈ sqrt(a * b) rtol=2e-5
    @test !isapprox(mean_boundary_radius, radius; rtol=0.1)

    line_ring = [SVector(Float64(i), 0.0, 0.0) for i in 1:4]
    @test_throws ErrorException VascularTreeSim._xcat_ring_center_radius(line_ring)
end

@testset "XCAT centerline surface axis" begin
    knots = [0.0, 0.0, 1.0, 1.0]

    u_closed = Array{SVector{3, Float64}, 2}(undef, 3, 4)
    for j in 1:3
        u_closed[j, 1] = SVector(0.0, 0.0, Float64(j))
        u_closed[j, 2] = SVector(1.0, 0.0, Float64(j))
        u_closed[j, 3] = SVector(0.0, 1.0, Float64(j))
        u_closed[j, 4] = u_closed[j, 1]
    end
    @test VascularTreeSim.xcat_surface_axis(
        XCATNurbsSurface("u_closed_tube", 0, 0, knots, knots, u_closed)) == :v

    v_closed = Array{SVector{3, Float64}, 2}(undef, 4, 3)
    for i in 1:3
        v_closed[1, i] = SVector(Float64(i), 0.0, 0.0)
        v_closed[2, i] = SVector(Float64(i), 1.0, 0.0)
        v_closed[3, i] = SVector(Float64(i), 0.0, 1.0)
        v_closed[4, i] = v_closed[1, i]
    end
    @test VascularTreeSim.xcat_surface_axis(
        XCATNurbsSurface("v_closed_tube", 0, 0, knots, knots, v_closed)) == :u

    open_surface = Array{SVector{3, Float64}, 2}(undef, 3, 3)
    for j in 1:3, i in 1:3
        open_surface[j, i] = SVector(Float64(i), Float64(j), 0.0)
    end
    @test_throws ErrorException VascularTreeSim.xcat_surface_axis(
        XCATNurbsSurface("open_patch", 0, 0, knots, knots, open_surface))

    doubly_closed = fill(SVector(0.0, 0.0, 0.0), 3, 3)
    @test_throws ErrorException VascularTreeSim.xcat_surface_axis(
        XCATNurbsSurface("ambiguous_patch", 0, 0, knots, knots, doubly_closed))
end

@testset "XCAT centerline connection endpoint snapping" begin
    make_line(name, xs) = XCATCenterline(
        name,
        [SVector(Float64(x), 0.0, 0.0) for x in xs],
        fill(0.5, length(xs)),
        :u,
    )

    parent = make_line("parent", [0.0, 1.0, 2.0])
    child = make_line("child", [1.0, 3.0])
    parent_idx, child_idx, gap = VascularTreeSim._snap_connection_to_parent_endpoint(parent, child, 2, 1, 0.0)
    @test (parent_idx, child_idx, gap) == (2, 1, 0.0)

    duplicate_endpoint_parent = make_line("duplicate_parent", [0.0, 1.0, 1.0 + 1e-10])
    parent_idx, child_idx, gap = VascularTreeSim._snap_connection_to_parent_endpoint(
        duplicate_endpoint_parent, child, 2, 1, 0.0)
    @test parent_idx == 3
    @test child_idx == 1
    @test gap ≈ 1e-10 atol=1e-12

    @test_throws ErrorException VascularTreeSim._snap_connection_to_parent_endpoint(parent, child, 0, 1, 0.0)
    @test_throws ErrorException VascularTreeSim._snap_connection_to_parent_endpoint(parent, child, 2, 1, -1.0)
end
