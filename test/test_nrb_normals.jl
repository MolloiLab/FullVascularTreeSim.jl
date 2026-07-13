@testset "XCAT surface normals" begin
    knots = [0.0, 0.0, 1.0, 1.0]
    control_points = Array{SVector{3, Float64}, 2}(undef, 2, 2)
    control_points[1, 1] = SVector(0.0, 0.0, 0.0)
    control_points[1, 2] = SVector(1.0, 0.0, 0.0)
    control_points[2, 1] = SVector(0.0, 0.0, 0.0)
    control_points[2, 2] = SVector(1.0, 0.0, 1.0)
    surface = XCATNurbsSurface("degenerate_corner_yz_normal", 0, 0, knots, knots, control_points)

    n = VascularTreeSim.xcat_surface_normal(surface, 0.0, 0.0)
    @test abs(n[2]) > 0.99
    @test abs(n[1]) < 1e-8
    @test abs(n[3]) < 1e-8

    flat_points = fill(SVector(0.0, 0.0, 0.0), 2, 2)
    flat_surface = XCATNurbsSurface("fully_degenerate", 0, 0, knots, knots, flat_points)
    @test_throws ErrorException VascularTreeSim.xcat_surface_normal(flat_surface, 0.5, 0.5)
end
