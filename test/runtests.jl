using Test
using VascularTreeSim
using StaticArrays
using Statistics
using LinearAlgebra
using Random

@testset "VascularTreeSim.jl" begin
    include("test_nrb_parser.jl")
    include("test_nrb_normals.jl")
    include("test_centerline_caps.jl")
    include("test_right_leg_scaffold.jl")
    include("test_right_leg_final_radius.jl")
    include("test_flow_exports.jl")
    include("test_cube_shell.jl")
    include("test_sphere_shell.jl")
    include("test_cylinder.jl")
end
