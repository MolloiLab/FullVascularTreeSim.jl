@testset "XCAT grouped NRB parser headers" begin
    dir = mktempdir()
    path = joinpath(dir, "grouped_fixture.nrb")
    write(path, """
not_a_surface_header
leg_right
6
1.000000
2 :M
2 :N
U Knot Vector
0.0
0.0
1.0
1.0
V Knot Vector
0.0
0.0
1.0
1.0
Control Points
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
1.0 1.0 0.0
sternum
4,0
0.500000,0.500000
2 :M
2 :N
U Knot Vector
0.0
0.0
1.0
1.0
V Knot Vector
0.0
0.0
1.0
1.0
Control Points
10.0 0.0 0.0
11.0 0.0 0.0
10.0 1.0 0.0
11.0 1.0 0.0
tmod_stop
""")

    surfaces = parse_xcat_grouped_nrb(path)

    @test [surface.name for surface in surfaces] == ["leg_right", "sternum"]
    @test surfaces[1].object_code == [6]
    @test surfaces[1].patch_scale == SVector(1.0, 1.0)
    @test surfaces[2].object_code == [4, 0]
    @test surfaces[2].patch_scale == SVector(0.5, 0.5)
    @test surfaces[2].control_points[1, 1] == SVector(10.0, 0.0, 0.0)
end
