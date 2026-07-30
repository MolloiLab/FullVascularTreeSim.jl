using Test
using VascularTreeSim
using StaticArrays
using Statistics
using LinearAlgebra
using Random
using Serialization
using TOML

@testset "VascularTreeSim.jl" begin
    include("test_nrb_parser.jl")
    include("test_nrb_normals.jl")
    include("test_centerline_caps.jl")
    include("test_right_leg_scaffold.jl")
    include("test_right_leg_final_radius.jl")
    include("test_domain_connectivity.jl")
    include("test_gpu_domain_screen.jl")
    include("test_gpu_capsule_batch.jl")
    include("test_gpu_route_field.jl")
    include("test_construction_policy.jl")
    include("test_review_fixes.jl")
    include("test_vascular_network.jl")
    include("test_microvascular_perfusion_graph.jl")
    include("test_flow_exports.jl")
    include("test_cube_shell.jl")
    include("test_sphere_shell.jl")
    include("test_cylinder.jl")
end
