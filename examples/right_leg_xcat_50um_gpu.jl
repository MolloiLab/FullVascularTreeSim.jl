"""
    right_leg_xcat_50um_gpu.jl

Large right-leg GPU run using XCAT NRB geometry for the tissue domain, active
arterial seeds, fixed arteries, and fixed vein exports. The full right-leg
workflow is NRB-input-only; derived `.nhdr`/`.raw` masks are written only as
viewer/debug artifacts.

Usage:
    julia --project=. examples/right_leg_xcat_50um_gpu.jl [terminal_um] [output_dir] [nrb_path] [target_branches_or_auto] [frontier_batch] [graph_block_size] [min_frontier_separation_cm] [max_segment_length_cm] [graph_neighbors] [max_path_nodes] [graph_jitter_cm] [snap_terminal_to_target] [max_terminal_snap_cm] [coverage_multiplier] [use_indexed_anchor] [use_astar_routing] [frontier_candidate_factor] [fixed_vein_exports] [max_anchor_gap_cm] [growth_artery_seeds] [growth_artery_min_length_cm] [fixed_artery_min_length_cm] [fixed_vein_min_length_cm]
"""

isdefined(@__MODULE__, :XCATSeedPath) ||
    include(joinpath(@__DIR__, "right_leg_xcat_trial.jl"))

using CUDA
using Dates
using LinearAlgebra
using Printf
using Random
using StaticArrays
using Statistics

const RIGHT_LEG_50UM_DEFAULT_OUTPUT_DIR = joinpath(dirname(@__DIR__), "output", "xcat_right_leg_corrected_50um_full")
const RIGHT_LEG_50UM_DEFAULT_NRB_PATH = joinpath(RIGHT_LEG_TRIAL_DEFAULT_INPUT_DIR, "both_legs_1.nrb")
const RIGHT_LEG_50UM_TREE_NAME = "XCATRightLegCorrected50um"
const RIGHT_LEG_50UM_NRB_COORDINATE_SCALE = 0.1
const RIGHT_LEG_50UM_NRB_DOMAIN_VOXEL_SPACING_CM = 0.1
const RIGHT_LEG_50UM_NRB_DOMAIN_SAMPLES = (48, 48)
const RIGHT_LEG_50UM_CONSTRUCTION_QUOTA = 1
const RIGHT_LEG_50UM_EXPLICIT_TERMINAL_UM = 8.0
const RIGHT_LEG_50UM_MIN_EXPLICIT_ROUTED_TERMINAL_UM = 20.0
const RIGHT_LEG_50UM_TERMINAL_BED_LENGTH_CM = 0.05
const RIGHT_LEG_50UM_DISTAL_MURRAY_GAMMA = 3.0
const RIGHT_LEG_50UM_PROXIMAL_MURRAY_GAMMA = 2.0
const RIGHT_LEG_50UM_MURRAY_TRANSITION_UM = 200.0
const RIGHT_LEG_50UM_GROWTH_P95_BENCHMARK = "centered_cube"
const RIGHT_LEG_50UM_FRONTIER_BATCH = 4096
const RIGHT_LEG_50UM_FRONTIER_REFINEMENT_ROUNDS = 4
const RIGHT_LEG_50UM_MINIMUM_FRONTIER_BATCH = 256
const RIGHT_LEG_50UM_GRAPH_BLOCK_SIZE = 1
const RIGHT_LEG_50UM_MIN_FRONTIER_SEPARATION_CM = NaN
const RIGHT_LEG_50UM_MAX_SEGMENT_LENGTH_CM = 0.05
const RIGHT_LEG_50UM_GRAPH_NEIGHBORS = 26
const RIGHT_LEG_50UM_MAX_PATH_NODES = 48
const RIGHT_LEG_50UM_SMOOTH_PASSES = 0
const RIGHT_LEG_50UM_SPLINE_DENSITY = 1
const RIGHT_LEG_50UM_GRAPH_JITTER_CM = 0.0
const RIGHT_LEG_50UM_TURN_PENALTY = 0.0
const RIGHT_LEG_50UM_ROUTE_SHELL_BALANCE_WEIGHT = 0.0
const RIGHT_LEG_50UM_ANCHOR_SPLIT_RANGE = (0.0, 1.0)
const RIGHT_LEG_50UM_TERMINAL_BIFURCATION_SPLIT_FRACTION = 0.5
const RIGHT_LEG_50UM_CONSTRUCTION_OBJECTIVE = "minimum_work"
const RIGHT_LEG_50UM_OPTIMIZE_BRANCHPOINT = true
const RIGHT_LEG_50UM_ANCHOR_CANDIDATE_COUNT = 8
const RIGHT_LEG_50UM_COMPARABLE_DIAMETER_RATIO = 2.0
const RIGHT_LEG_50UM_COMPARABLE_LENGTH_RATIO = 4.0
const RIGHT_LEG_50UM_SNAP_TERMINAL_TO_TARGET = true
const RIGHT_LEG_50UM_MAX_TERMINAL_SNAP_CM = 0.15
const RIGHT_LEG_50UM_MAX_BRANCH_LENGTH_CM = Inf
const RIGHT_LEG_50UM_MAX_ROUTE_TORTUOSITY = 8.0
const RIGHT_LEG_50UM_MAX_ANCHOR_GAP_CM = MAX_FIXED_VESSEL_DISTANCE_TO_MUSCLE_CM
const RIGHT_LEG_50UM_EFFECTIVE_SUPPLY_RADIUS_CM = "auto"
const RIGHT_LEG_50UM_COVERAGE_MULTIPLIER = 1.0
const RIGHT_LEG_50UM_USE_INDEXED_ANCHOR = true
const RIGHT_LEG_50UM_USE_ASTAR_ROUTING = true
const RIGHT_LEG_50UM_FRONTIER_CANDIDATE_FACTOR = 32
const RIGHT_LEG_50UM_MAIN_VESSEL_OVERLAYS = 6
const RIGHT_LEG_50UM_GROWTH_ARTERY_SEEDS = 0
const RIGHT_LEG_50UM_GROWTH_ARTERY_MIN_LENGTH_CM = 8.0
const RIGHT_LEG_50UM_FIXED_ARTERY_MIN_LENGTH_CM = 3.0
const RIGHT_LEG_50UM_FIXED_VEIN_MIN_LENGTH_CM = 8.0
const RIGHT_LEG_50UM_ROUTE_DILATION_VOXELS = 0
const RIGHT_LEG_50UM_ROUTE_VESSEL_RADIUS_VOXELS = 1
const RIGHT_LEG_50UM_MAX_DEFAULT_COVERAGE_POINTS = 50_000_000
const RIGHT_LEG_50UM_FLOW_EXPLICIT_MIN_DIAMETER_UM = 50.0
const RIGHT_LEG_50UM_TARGET_TISSUE_MODE = "soft"
const RIGHT_LEG_50UM_TARGET_DEMAND_MODE = "uniform"
const RIGHT_LEG_50UM_TARGET_DEMAND_PROFILE = "uniform_voxel_volume"
const RIGHT_LEG_50UM_TARGET_DEMAND_WEIGHTS = "muscle=1.0,nonmuscle_soft=1.0"
const RIGHT_LEG_50UM_TARGET_SAMPLING_METHOD = "bcc"
const RIGHT_LEG_50UM_HYDRAULIC_COST_WEIGHT = 0.0
const RIGHT_LEG_50UM_HYDRAULIC_RANK_CANDIDATE_FACTOR = 0
const RIGHT_LEG_50UM_HYDRAULIC_REFERENCE_LENGTH_CM = 1.0
const RIGHT_LEG_50UM_HYDRAULIC_EXISTING_PATH_WEIGHT = 0.0
const RIGHT_LEG_50UM_PATH_LENGTH_COST_WEIGHT = 0.0
const RIGHT_LEG_50UM_BRANCHPOINT_DEPTH_COST_WEIGHT = 0.0
const RIGHT_LEG_50UM_MIN_HYDRAULIC_SCORE_CM = 0.0
const RIGHT_LEG_50UM_MAX_NEW_BRANCH_RESISTANCE_REL = Inf
const RIGHT_LEG_50UM_MAX_TERMINAL_PATH_RESISTANCE_REL = Inf
const RIGHT_LEG_50UM_MAX_TERMINAL_PATH_LENGTH_CM = Inf
const RIGHT_LEG_50UM_MAX_BRANCHPOINT_GENERATION = typemax(Int)
const RIGHT_LEG_50UM_BLOOD_VISCOSITY_POISE = 0.035
const RIGHT_LEG_50UM_MIN_INITIAL_TERRITORY_FRACTION = 0.0
const RIGHT_LEG_50UM_MAX_INITIAL_TERRITORY_POINTS = 4096
const RIGHT_LEG_50UM_MAINTAIN_INITIAL_TERRITORY_FLOOR = false
const RIGHT_LEG_50UM_MIN_GRAPH_LARGEST_COMPONENT_FRACTION = 0.50
const RIGHT_LEG_50UM_MAX_UNCLAIMED_TARGET_FRACTION = 0.05
const RIGHT_LEG_50UM_MAX_ROOT_UNREACHABLE_VOXEL_FRACTION = 1.0e-5
const RIGHT_LEG_50UM_MAX_STALL_ROUNDS = 25
const RIGHT_LEG_50UM_STALL_WARMUP_ROUNDS = 25
const RIGHT_LEG_50UM_STALL_MIN_IMPROVEMENT_CM = 1.0e-5
const RIGHT_LEG_50UM_STALL_MIN_GAP_REDUCTION_FRACTION = 0.01
const RIGHT_LEG_50UM_REQUIRE_COVERAGE_GOAL = true
const RIGHT_LEG_50UM_EXTREME_EXPORT_CUTOFF_UM = 20.0
const RIGHT_LEG_50UM_EXTREME_TERMINAL_PATH_AUDIT_MAX_ROWS = 250_000
const RIGHT_LEG_50UM_VESSEL_SOURCE = "nrb"
const RIGHT_LEG_50UM_BIOLOGY_FIRST = false
const RIGHT_LEG_50UM_TARGET_BRANCH_COUNT_MODE = "explicit"
const RIGHT_LEG_50UM_ADAPTIVE_BRANCH_CAPS = false
const RIGHT_LEG_50UM_ARTERIAL_SCAFFOLD_MODE = "connected"
const RIGHT_LEG_50UM_ARTERIAL_SCAFFOLD_MAX_CONNECTOR_CM = 0.5
const RIGHT_LEG_50UM_REQUIRE_SINGLE_ARTERIAL_COMPONENT = true

function parse_bool_arg(value::AbstractString)
    text = lowercase(strip(String(value)))
    text in ("true", "t", "yes", "y", "1") && return true
    text in ("false", "f", "no", "n", "0") && return false
    error("Expected a boolean value, got `$value`")
end

function parse_pair_arg(value::AbstractString)
    parts = split(strip(String(value)), ',')
    length(parts) == 2 || error("Expected pair `a,b`, got `$value`")
    return (parse(Int, strip(parts[1])), parse(Int, strip(parts[2])))
end

function parse_fraction_pair_arg(value::AbstractString)
    parts = split(strip(String(value)), ',')
    length(parts) == 2 || error("Expected fraction pair `a,b`, got `$value`")
    lo = parse(Float64, strip(parts[1]))
    hi = parse(Float64, strip(parts[2]))
    isfinite(lo) && isfinite(hi) && 0.0 <= lo < hi <= 1.0 ||
        error("Fraction pair must satisfy 0 <= low < high <= 1, got `$value`")
    return (lo, hi)
end

function parse_optional_bounds_cm(value::AbstractString)
    text = strip(String(value))
    isempty(text) && return nothing
    parts = split(text, ',')
    length(parts) == 6 ||
        error("Expected ROI bounds `xmin,xmax,ymin,ymax,zmin,zmax` in cm, got `$value`")
    values = parse.(Float64, strip.(parts))
    all(isfinite, values) || error("Target ROI bounds must be finite, got `$value`")
    lo = SVector(values[1], values[3], values[5])
    hi = SVector(values[2], values[4], values[6])
    all(lo .< hi) ||
        error("Target ROI lower bounds must be smaller than upper bounds, got `$value`")
    return (lo=lo, hi=hi)
end

function enforce_graph_resolution_guard!(graph_block_size::Int, spacing_cm::SVector{3, Float64},
                                         terminal_um::Float64)
    max_quality_block = parse(Int, get(ENV, "VTS_MAX_GRAPH_BLOCK_SIZE", "1"))
    allow_coarse_graph = parse_bool_arg(get(ENV, "VTS_ALLOW_COARSE_GRAPH", "false"))
    route_sample_mm = graph_block_size * minimum(spacing_cm) * 10.0
    max_quality_mm = max_quality_block * minimum(spacing_cm) * 10.0
    if graph_block_size > max_quality_block && !allow_coarse_graph
        error("graph_block_size=$(graph_block_size) samples the route graph about every " *
              "$(round(route_sample_mm; digits=3)) mm, which exceeds the configured quality limit " *
              "VTS_MAX_GRAPH_BLOCK_SIZE=$(max_quality_block) (~$(round(max_quality_mm; digits=3)) mm). " *
              "For final low-diameter runs such as $(round(terminal_um; digits=3)) um, keep graph_block_size <= " *
              "$(max_quality_block). Set VTS_ALLOW_COARSE_GRAPH=true only for an explicitly labeled coarse smoke/preview run.")
    end
    if graph_block_size > 1
        @warn "Using coarse route graph" graph_block_size route_sample_mm terminal_um allow_coarse_graph
    end
    return nothing
end

function terminal_tag_um(terminal_um::Float64)
    if isapprox(terminal_um, round(terminal_um); atol=1e-6)
        return "$(round(Int, terminal_um))um"
    end
    return replace(@sprintf("%.3f", terminal_um), "." => "p") * "um"
end

function target_tissue_mode_from_env()
    mode = lowercase(strip(get(ENV, "VTS_TARGET_TISSUE_MODE", RIGHT_LEG_50UM_TARGET_TISSUE_MODE)))
    mode in ("soft", "muscle") || error("VTS_TARGET_TISSUE_MODE must be `soft` or `muscle`, got `$mode`")
    return mode
end

function target_demand_mode_from_env()
    mode = lowercase(strip(get(ENV, "VTS_TARGET_DEMAND_MODE", RIGHT_LEG_50UM_TARGET_DEMAND_MODE)))
    mode in ("uniform", "weighted") || error("VTS_TARGET_DEMAND_MODE must be `uniform` or `weighted`, got `$mode`")
    return mode
end

function target_demand_profile_from_env(demand_mode::AbstractString=RIGHT_LEG_50UM_TARGET_DEMAND_MODE)
    default_profile = lowercase(strip(String(demand_mode))) == "uniform" ?
        "uniform_voxel_volume" : RIGHT_LEG_50UM_TARGET_DEMAND_PROFILE
    profile = lowercase(strip(get(ENV, "VTS_TARGET_DEMAND_PROFILE", default_profile)))
    profile in ("legacy_relative_prior", "explicit_user_prior", "resting_metabolic_proxy", "uniform_voxel_volume") ||
        error("VTS_TARGET_DEMAND_PROFILE must be legacy_relative_prior, explicit_user_prior, resting_metabolic_proxy, or uniform_voxel_volume; got `$profile`")
    return profile
end

function default_target_demand_weights_spec(profile::AbstractString)
    profile == "uniform_voxel_volume" &&
        return "muscle=1.0,nonmuscle_soft=1.0"
    profile == "resting_metabolic_proxy" &&
        return "muscle=1.0,nonmuscle_soft=0.923076923"
    return RIGHT_LEG_50UM_TARGET_DEMAND_WEIGHTS
end

function target_demand_weights_spec_from_env(profile::AbstractString)
    if haskey(ENV, "VTS_TARGET_DEMAND_WEIGHTS") && !isempty(strip(ENV["VTS_TARGET_DEMAND_WEIGHTS"]))
        return ENV["VTS_TARGET_DEMAND_WEIGHTS"]
    end
    profile == "explicit_user_prior" &&
        error("VTS_TARGET_DEMAND_PROFILE=explicit_user_prior requires an explicit nonempty VTS_TARGET_DEMAND_WEIGHTS value")
    return default_target_demand_weights_spec(profile)
end

function target_demand_basis_for_profile(profile::AbstractString)
    profile == "uniform_voxel_volume" &&
        return "uniform voxel-volume demand density; no tissue perfusion prior"
    profile == "resting_metabolic_proxy" &&
        return "resting metabolic-rate proxy; muscle=13 and aggregate nonmuscle soft=12 kcal/kg/day; not a direct perfusion law and does not resolve adipose separately"
    profile == "explicit_user_prior" &&
        return "explicit user-supplied relative demand density; provenance must be external to the code"
    return "legacy relative demand prior; muscle-dominant soft-target weighting retained for compatibility; not physiology-derived"
end

function target_demand_basis_from_env(profile::AbstractString)
    if haskey(ENV, "VTS_TARGET_DEMAND_BASIS") && !isempty(strip(ENV["VTS_TARGET_DEMAND_BASIS"]))
        return ENV["VTS_TARGET_DEMAND_BASIS"]
    end
    return target_demand_basis_for_profile(profile)
end

function target_sampling_method_from_env()
    method = lowercase(strip(get(ENV, "VTS_TARGET_SAMPLING_METHOD", RIGHT_LEG_50UM_TARGET_SAMPLING_METHOD)))
    method in ("deterministic", "systematic", "quadrature", "bcc", "body_centered_cubic",
               "truncated_octahedral", "random", "monte_carlo", "legacy_random") ||
        error("VTS_TARGET_SAMPLING_METHOD must be deterministic, bcc, or random, got `$method`")
    method in ("systematic", "quadrature") && return "deterministic"
    method in ("body_centered_cubic", "truncated_octahedral") && return "bcc"
    method in ("monte_carlo", "legacy_random") && return "random"
    return method
end

function resolve_effective_supply_radius(value::AbstractString, target_volume_cm3::Float64,
                                         terminal_count::Int;
                                         count_basis::AbstractString="terminal count")
    text = lowercase(strip(String(value)))
    if text in ("auto", "volume", "equal_volume", "equivalent_sphere")
        radius = equivalent_sphere_supply_radius_cm(target_volume_cm3, terminal_count)
        return radius, "auto equal-volume sphere from target mask volume / $(count_basis) ($(terminal_count))"
    end
    radius = parse(Float64, text)
    isfinite(radius) && radius >= 0.0 ||
        error("VTS_EFFECTIVE_SUPPLY_RADIUS_CM must be nonnegative, finite, or `auto`; got `$value`")
    basis = radius == 0.0 ? "explicit zero legacy coverage radius" : "explicit user radius"
    return radius, basis
end

function target_branch_count_mode_from_env(biology_first::Bool)
    default_mode = RIGHT_LEG_50UM_TARGET_BRANCH_COUNT_MODE
    mode = lowercase(strip(get(ENV, "VTS_TARGET_BRANCH_COUNT_MODE", default_mode)))
    mode == "explicit" || error(
        "VTS_TARGET_BRANCH_COUNT_MODE must be `explicit`; post-growth " *
        "subdivision is not part of the construction pipeline")
    return mode
end

function parse_target_demand_weights(spec::AbstractString)
    weights = Dict{String, Float64}(
        "muscle" => 0.0,
        "nonmuscle_soft" => 0.0,
        "skin" => 0.0,
        "fat" => 0.0,
        "envelope" => 0.0,
        "other_soft" => 0.0,
    )
    for item in split(spec, ',')
        text = strip(item)
        isempty(text) && continue
        parts = split(text, '=')
        length(parts) == 2 || error("Bad VTS_TARGET_DEMAND_WEIGHTS item `$text`; expected class=value")
        cls = lowercase(strip(parts[1]))
        haskey(weights, cls) || error("Unknown target demand class `$cls`")
        value = parse(Float64, strip(parts[2]))
        value >= 0.0 || error("Target demand weight for `$cls` must be nonnegative")
        weights[cls] = value
    end
    sum(values(weights)) > 0.0 || error("At least one target demand weight must be positive")
    return weights
end

function branch_caps_from_weights(names::Vector{String}, weights::Vector{Float64}, total_cap::Int)
    length(names) == length(weights) || error("branch cap names/weights length mismatch")
    for (name, weight) in zip(names, weights)
        isfinite(weight) && weight >= 0.0 || error("Branch-cap weight for `$name` must be finite and nonnegative")
    end
    caps = Dict(name => 0 for name in names)
    total_cap <= 0 && return caps
    total_weight = sum(weights)
    total_weight > 0.0 || error("At least one branch-cap weight must be positive")
    shares = weights ./ total_weight .* total_cap
    floors = floor.(Int, shares)
    for (name, cap) in zip(names, floors)
        caps[name] = cap
    end
    remaining = total_cap - sum(values(caps))
    order = sortperm(collect(eachindex(names)); by=i -> shares[i] - floors[i], rev=true)
    for idx in Iterators.take(Iterators.cycle(order), remaining)
        caps[names[idx]] += 1
    end
    return caps
end

function requested_target_count_from_arg(target_arg::AbstractString)
    text = lowercase(strip(String(target_arg)))
    text == "auto" && return nothing
    count = parse(Int, text)
    count > 0 || error("Requested target count must be positive, got `$target_arg`")
    return count
end

function resolve_growth_target_branches(target_arg::AbstractString,
                                        target_branch_count_mode::AbstractString,
                                        root_diameters::Vector{Float64},
                                        growth_terminal_cm::Float64,
                                        distal_murray_gamma::Float64,
                                        proximal_murray_gamma::Float64,
                                        murray_transition_cm::Float64;
                                        minimum_routed_branches::Int=0)
    minimum_routed_branches >= 0 || error(
        "minimum_routed_branches must be nonnegative")
    target_branch_count_mode == "explicit" || error(
        "Only explicit construction target counts are supported")
    requested_count = requested_target_count_from_arg(target_arg)
    if requested_count === nothing
        capacities = [
            murray_terminal_capacity(d, growth_terminal_cm;
                gamma=distal_murray_gamma,
                proximal_gamma=proximal_murray_gamma,
                transition_diameter_cm=murray_transition_cm)
            for d in root_diameters
        ]
        auto_count = sum(floor(Int, cap) for cap in capacities)
        auto_count > 0 ||
            error("Auto target branch count resolved to zero under the selected Murray/root-capacity law. " *
                  "Select larger growth roots, increase the root capacity diameters, decrease the routed growth terminal diameter, " *
                  "or pass an explicit positive target branch count.")
        return auto_count, requested_count
    end
    return requested_count, requested_count
end

function root_capacity_branch_caps(names::Vector{String},
                                   root_diameters::Vector{Float64},
                                   growth_terminal_cm::Float64,
                                   target_branches::Int,
                                   distal_murray_gamma::Float64,
                                   proximal_murray_gamma::Float64,
                                   murray_transition_cm::Float64)
    caps = Dict{String, Int}()
    for (name, d) in zip(names, root_diameters)
        isfinite(d) && d > 0.0 || error("Root diameter for `$name` must be finite and positive")
        cap = floor(Int, murray_terminal_capacity(d, growth_terminal_cm;
            gamma=distal_murray_gamma,
            proximal_gamma=proximal_murray_gamma,
            transition_diameter_cm=murray_transition_cm))
        cap >= 0 || error("Root capacity for `$name` resolved negative, which is invalid")
        caps[name] = cap
    end
    return caps
end

function validate_routed_capacity_contract(target_branches::Int,
                                           total_root_capacity::Int)
    target_branches > 0 || error("target_branches must be positive")
    total_root_capacity >= 0 || error("total_root_capacity must be nonnegative")
    if target_branches <= total_root_capacity
        return (
            routed_branch_cap=target_branches,
            capacity_limited=false,
            aggregate_final_capacity=Int128(total_root_capacity),
        )
    end
    error("Requested $(target_branches) terminal branches, but the selected " *
          "fixed roots can support only $(total_root_capacity) at the requested " *
          "terminal diameter under the selected Murray/root-capacity law.")
end

function constrain_branch_caps_to_root_capacity(branch_caps::Dict{String, Int},
                                                names::Vector{String},
                                                capacity_caps::Dict{String, Int},
                                                weights::Dict{String, Float64},
                                                target_branches::Int)
    total_capacity = sum(get(capacity_caps, name, 0) for name in names)
    target_branches <= total_capacity || error(
        "Internal branch-cap allocation exceeds validated root capacity: " *
        "target=$(target_branches), capacity=$(total_capacity)")

    constrained = Dict(name => min(get(branch_caps, name, 0), get(capacity_caps, name, 0)) for name in names)
    remaining = target_branches - sum(values(constrained))
    while remaining > 0
        available = [name for name in names if constrained[name] < capacity_caps[name]]
        isempty(available) && error("Internal branch-cap allocation error: no root capacity remains")
        for name in available
            weight = get(weights, name, 0.0)
            isfinite(weight) && weight > 0.0 || error("Capacity weight for `$name` must be finite and positive")
        end
        total_weight = sum(get(weights, name, 0.0) for name in available)
        additions = Dict(name => 0 for name in available)
        for name in available
            spare = capacity_caps[name] - constrained[name]
            share = remaining * get(weights, name, 0.0) / total_weight
            additions[name] = min(spare, floor(Int, share))
        end
        added = sum(values(additions))
        if added == 0
            order = sort(available; by=name -> (-get(weights, name, 0.0), name))
            for name in order
                constrained[name] += 1
                remaining -= 1
                remaining == 0 && break
            end
        else
            for name in available
                constrained[name] += additions[name]
            end
            remaining -= added
        end
    end
    return constrained
end

function make_right_leg_growth_trees(paths::Vector{XCATSeedPath}; terminal_diameter_cm::Float64)
    trees = Dict{String, GrowthTree}()
    names = String[]
    for (idx, path) in enumerate(paths)
        name = "$(RIGHT_LEG_50UM_TREE_NAME)_seed$(idx)"
        tree = make_single_raw_seed_tree(path;
            terminal_diameter_cm=terminal_diameter_cm,
            root_diameter_cm=proximal_root_diameter_cm(path))
        tree.name = name
        trees[name] = tree
        push!(names, name)
    end
    return trees, names
end

sample_points_in_mask(domain::VoxelShellDomain, n::Int; rng_seed::Int=42,
                      method::AbstractString=RIGHT_LEG_50UM_TARGET_SAMPLING_METHOD) =
    sample_domain_points(domain, n; method=method, rng_seed=rng_seed)

random_points_in_mask(domain::VoxelShellDomain, n::Int; rng_seed::Int=42) =
    sample_domain_points(domain, n; method=:random, rng_seed=rng_seed)

function write_target_demand_audit_csv(path::AbstractString, audit)
    open(path, "w") do io
        println(io, "class,voxel_count,demand_weight,demand_mass,expected_fraction,sampled_count,sampled_fraction,sampling_method,demand_profile,demand_basis")
        for row in audit
            println(io, join((
                row.class,
                row.voxel_count,
                row.demand_weight,
                row.demand_mass,
                row.expected_fraction,
                row.sampled_count,
                row.sampled_fraction,
                row.sampling_method,
                row.demand_profile,
                row.demand_basis,
            ), ","))
        end
    end
    return path
end

function write_planned_outlet_sites_csv(path::AbstractString,
                                        points_cm::Matrix{Float64})
    open(path, "w") do io
        println(io, "site_id,x_cm,y_cm,z_cm")
        for i in axes(points_cm, 1)
            println(io, i, ",", points_cm[i, 1], ",",
                    points_cm[i, 2], ",", points_cm[i, 3])
        end
    end
    return path
end

function planned_outlet_coverage_audit(coverage_points_cm::Matrix{Float64},
                                       outlet_points_cm::Matrix{Float64},
                                       target_p95_cm::Float64;
                                       use_gpu::Bool=gpu_available(),
                                       required_minimum_separation_cm::Float64=0.0)
    size(coverage_points_cm, 2) == 3 || error(
        "coverage audit points must have three coordinate columns")
    size(outlet_points_cm, 2) == 3 || error(
        "planned outlet points must have three coordinate columns")
    size(coverage_points_cm, 1) > 0 || error(
        "planned-outlet coverage audit requires coverage points")
    size(outlet_points_cm, 1) > 0 || error(
        "planned-outlet coverage audit requires outlet points")
    isfinite(target_p95_cm) && target_p95_cm >= 0.0 || error(
        "planned-outlet coverage target must be finite and nonnegative")
    isfinite(required_minimum_separation_cm) &&
        required_minimum_separation_cm >= 0.0 || error(
        "required planned-outlet separation must be finite and nonnegative")

    separation = VascularTreeSim._minimum_site_separation(outlet_points_cm)
    gpu_state = use_gpu ?
        VascularTreeSim._gpu_init_distance_state(coverage_points_cm) : nothing
    partition = try
        VascularTreeSim._nearest_site_partition_for_growth(
            coverage_points_cm, outlet_points_cm;
            use_gpu=use_gpu && gpu_state !== nothing,
            gpu_state=gpu_state)
    finally
        gpu_state !== nothing && VascularTreeSim._gpu_free!(gpu_state)
    end
    distances_cm = sqrt.(partition.distances2)
    quantiles = Statistics.quantile!(distances_cm, [0.50, 0.95, 0.99])
    coverage_passed = quantiles[2] <= target_p95_cm
    separation_passed =
        separation.distance_cm >= required_minimum_separation_cm
    return (
        coverage_points=size(coverage_points_cm, 1),
        outlet_points=size(outlet_points_cm, 1),
        p50_cm=quantiles[1],
        p95_cm=quantiles[2],
        p99_cm=quantiles[3],
        maximum_cm=maximum(distances_cm),
        target_p95_cm=target_p95_cm,
        margin_cm=target_p95_cm - quantiles[2],
        coverage_passed=coverage_passed,
        minimum_site_separation_cm=separation.distance_cm,
        minimum_site_separation_first=separation.first_site,
        minimum_site_separation_second=separation.second_site,
        required_minimum_separation_cm=required_minimum_separation_cm,
        separation_margin_cm=
            separation.distance_cm - required_minimum_separation_cm,
        separation_passed=separation_passed,
        passed=coverage_passed && separation_passed,
        minimum_audit_load=minimum(partition.counts),
        maximum_audit_load=maximum(partition.counts),
        empty_audit_cells=count(==(0), partition.counts),
        backend=partition.backend,
        ambiguous_queries=partition.ambiguous_queries,
        seconds=partition.seconds,
    )
end

function write_planned_outlet_coverage_audit_csv(path::AbstractString, audit)
    open(path, "w") do io
        println(io, "coverage_points,outlet_points,p50_cm,p95_cm,p99_cm,maximum_cm,target_p95_cm,margin_cm,coverage_passed,minimum_site_separation_cm,minimum_site_separation_first,minimum_site_separation_second,required_minimum_separation_cm,separation_margin_cm,separation_passed,passed,minimum_audit_load,maximum_audit_load,empty_audit_cells,backend,ambiguous_queries,seconds")
        println(io, join((
            audit.coverage_points,
            audit.outlet_points,
            audit.p50_cm,
            audit.p95_cm,
            audit.p99_cm,
            audit.maximum_cm,
            audit.target_p95_cm,
            audit.margin_cm,
            audit.coverage_passed,
            audit.minimum_site_separation_cm,
            audit.minimum_site_separation_first,
            audit.minimum_site_separation_second,
            audit.required_minimum_separation_cm,
            audit.separation_margin_cm,
            audit.separation_passed,
            audit.passed,
            audit.minimum_audit_load,
            audit.maximum_audit_load,
            audit.empty_audit_cells,
            audit.backend,
            audit.ambiguous_queries,
            audit.seconds,
        ), ","))
    end
    return path
end

function nrb_target_audit(domain::VoxelShellDomain, sampled_count::Int;
                          class_name::AbstractString="nrb_target",
                          sampling_method::AbstractString="deterministic",
                          demand_profile::AbstractString="uniform_voxel_volume",
                          demand_basis::AbstractString="uniform voxel-volume density")
    voxels = count(domain.mask)
    return [(
        class=String(class_name),
        voxel_count=voxels,
        demand_weight=1.0,
        demand_mass=Float64(voxels),
        expected_fraction=1.0,
        sampled_count=sampled_count,
        sampled_fraction=sampled_count == 0 ? 0.0 : 1.0,
        sampling_method=String(sampling_method),
        demand_profile=String(demand_profile),
        demand_basis=String(demand_basis),
    )]
end

function _domain_with_mask(template::VoxelShellDomain, mask::BitArray{3})
    size(mask) == size(template.mask) || error("Replacement mask must match template domain dimensions")
    return VoxelShellDomain(mask,
        template.origin_cm,
        template.spacing_cm,
        template.center_cm,
        template.outer_surface_points,
        template.outer_surface_normals,
        template.cavity_surface_points,
        template.cavity_surface_normals,
        template.outer_query_grid,
        template.cavity_query_grids)
end

function _first_path_mask_seed(
        path::XCATSeedPath, mask::BitArray{3},
        origin_cm::SVector{3, Float64}, spacing_cm::SVector{3, Float64})
    isempty(path.points) && return nothing
    function seed_at(point)
        index = mask_index_from_point(mask, origin_cm, spacing_cm, point)
        return mask_value(mask, index...) ? index : nothing
    end

    seed = seed_at(first(path.points))
    seed !== nothing && return seed
    step_cm = 0.5 * minimum(spacing_cm)
    for point_index in 2:length(path.points)
        a = path.points[point_index - 1]
        b = path.points[point_index]
        steps = max(1, ceil(Int, norm(b - a) / step_cm))
        for step in 1:steps
            seed = seed_at(a + (step / steps) * (b - a))
            seed !== nothing && return seed
        end
    end
    return nothing
end

function _path_touches_mask_component(
        path::XCATSeedPath, component::BitArray{3},
        origin_cm::SVector{3, Float64}, spacing_cm::SVector{3, Float64})
    return _first_path_mask_seed(
        path, component, origin_cm, spacing_cm) !== nothing
end

function _target_mask_in_route_component(
        target_domain::VoxelShellDomain, route_component::BitArray{3},
        route_origin_cm::SVector{3, Float64},
        route_spacing_cm::SVector{3, Float64})
    if size(target_domain.mask) == size(route_component) &&
            target_domain.origin_cm == route_origin_cm &&
            target_domain.spacing_cm == route_spacing_cm
        return target_domain.mask .& route_component
    end

    retained = falses(size(target_domain.mask))
    @inbounds for k in axes(retained, 3), j in axes(retained, 2), i in axes(retained, 1)
        target_domain.mask[i, j, k] || continue
        point = VascularTreeSim.voxel_center_cm(target_domain, i, j, k)
        retained[i, j, k] = mask_value_at_point(
            route_component, route_origin_cm, route_spacing_cm, point)
    end
    return retained
end

"""
Retain the face-connected route component reachable from the proximal supplied
arterial path and restrict demand to that same constructive domain.

Face connectivity is used because every face-adjacent voxel-center edge is
guaranteed by the route graph. Edge/corner contact alone has zero cross-section
and cannot carry a finite-radius vessel without additional occupied voxels.
Substantial removal fails closed instead of silently redefining anatomy.
"""
function normalize_root_reachable_route_domain(
        target_domain::VoxelShellDomain,
        route_mask::BitArray{3},
        route_origin_cm::SVector{3, Float64},
        route_spacing_cm::SVector{3, Float64},
        root_path::XCATSeedPath,
        required_artery_paths::Vector{XCATSeedPath};
        max_removed_fraction::Float64=
            RIGHT_LEG_50UM_MAX_ROOT_UNREACHABLE_VOXEL_FRACTION)
    0.0 <= max_removed_fraction < 1.0 || error(
        "max root-unreachable voxel fraction must be in [0, 1)")
    route_before = count(route_mask)
    route_before > 0 || error("arterial route mask is empty")
    seed = _first_path_mask_seed(
        root_path, route_mask, route_origin_cm, route_spacing_cm)
    seed === nothing && error(
        "proximal arterial path $(root_path.surface) does not touch the route mask")

    route_component = VascularTreeSim._flood_fill_from_seed(
        falses(size(route_mask)), route_mask, seed)
    route_after = count(route_component)
    route_removed = route_before - route_after
    route_removed_fraction = route_removed / route_before
    route_removed_fraction <= max_removed_fraction || error(
        "root-reachable route normalization would remove $(route_removed) / " *
        "$(route_before) voxels ($(route_removed_fraction)); limit is " *
        "$(max_removed_fraction). Repair the supplied domain or provide an " *
        "additional physiologically connected arterial inlet.")

    disconnected_paths = String[
        path.surface for path in required_artery_paths
        if !_path_touches_mask_component(
            path, route_component, route_origin_cm, route_spacing_cm)]
    isempty(disconnected_paths) || error(
        "supplied arterial paths do not touch the proximal root-reachable " *
        "route component: $(join(disconnected_paths, ", "))")

    target_before = count(target_domain.mask)
    retained_target_mask = _target_mask_in_route_component(
        target_domain, route_component, route_origin_cm, route_spacing_cm)
    target_after = count(retained_target_mask)
    target_after > 0 || error(
        "root-reachable route normalization removed every target voxel")
    target_removed = target_before - target_after
    target_removed_fraction = target_removed / target_before
    target_removed_fraction <= max_removed_fraction || error(
        "root-reachable route normalization would remove $(target_removed) / " *
        "$(target_before) demand voxels ($(target_removed_fraction)); limit is " *
        "$(max_removed_fraction). Disconnected tissue cannot be silently " *
        "declared perfused by one arterial tree.")

    audit = (
        connectivity="face_6",
        seed_path=root_path.surface,
        seed_i=seed[1],
        seed_j=seed[2],
        seed_k=seed[3],
        route_voxels_before=route_before,
        route_voxels_after=route_after,
        route_voxels_removed=route_removed,
        route_removed_fraction=route_removed_fraction,
        route_removed_volume_cm3=route_removed * prod(route_spacing_cm),
        target_voxels_before=target_before,
        target_voxels_after=target_after,
        target_voxels_removed=target_removed,
        target_removed_fraction=target_removed_fraction,
        target_removed_volume_cm3=
            target_removed * prod(target_domain.spacing_cm),
        max_removed_fraction=max_removed_fraction,
        required_artery_paths=length(required_artery_paths),
    )
    return _domain_with_mask(target_domain, retained_target_mask),
        route_component, audit
end

function write_route_component_audit_csv(path::AbstractString, audit)
    fields = propertynames(audit)
    open(path, "w") do io
        println(io, join(fields, ','))
        println(io, join((
            VascularTreeSim._csv_text(getproperty(audit, field))
            for field in fields), ','))
    end
    return path
end

function crop_target_domain_to_bounds(domain::VoxelShellDomain, bounds)
    bounds === nothing && return domain
    cropped = copy(domain.mask)
    before = count(cropped)
    @inbounds for k in axes(cropped, 3), j in axes(cropped, 2), i in axes(cropped, 1)
        cropped[i, j, k] || continue
        point = VascularTreeSim.voxel_center_cm(domain, i, j, k)
        if any(point .< bounds.lo) || any(point .> bounds.hi)
            cropped[i, j, k] = false
        end
    end
    after = count(cropped)
    after > 0 || error("VTS_TARGET_ROI_BOUNDS_CM removed every target voxel")
    println("[target-roi] bounds_cm=$(bounds.lo)->$(bounds.hi) target_voxels=$(after)/$(before)")
    flush(stdout)
    return _domain_with_mask(domain, cropped)
end

function nrb_target_partition_domains(target_domain::VoxelShellDomain,
                                      muscle_domain::VoxelShellDomain)
    muscle_mask = falses(size(target_domain.mask))
    nonmuscle_mask = copy(target_domain.mask)
    sx, sy, sz = target_domain.spacing_cm
    ox, oy, oz = target_domain.origin_cm
    @inbounds for k in axes(nonmuscle_mask, 3), j in axes(nonmuscle_mask, 2), i in axes(nonmuscle_mask, 1)
        nonmuscle_mask[i, j, k] || continue
        p = SVector(ox + (i - 0.5) * sx,
                    oy + (j - 0.5) * sy,
                    oz + (k - 0.5) * sz)
        if point_in_domain(muscle_domain, p)
            muscle_mask[i, j, k] = true
            nonmuscle_mask[i, j, k] = false
        end
    end
    partition_count = count(muscle_mask) + count(nonmuscle_mask)
    partition_count == count(target_domain.mask) ||
        error("Aligned muscle/nonmuscle target partition does not conserve target voxels")
    println("[target-demand] aligned target partition: target=$(count(target_domain.mask)) muscle=$(count(muscle_mask)) nonmuscle=$(count(nonmuscle_mask))")
    flush(stdout)
    return _domain_with_mask(target_domain, muscle_mask),
        _domain_with_mask(target_domain, nonmuscle_mask)
end

function nrb_nonmuscle_soft_domain(target_domain::VoxelShellDomain,
                                   muscle_domain::VoxelShellDomain)
    _, nonmuscle_domain = nrb_target_partition_domains(target_domain, muscle_domain)
    return nonmuscle_domain
end

function random_points_in_nrb_targets(target_domain::VoxelShellDomain, muscle_domain::VoxelShellDomain,
                                      n::Int; rng_seed::Int=42,
                                      target_tissue_mode::AbstractString="soft",
                                      demand_mode::AbstractString=RIGHT_LEG_50UM_TARGET_DEMAND_MODE,
                                      class_weights::Dict{String, Float64}=parse_target_demand_weights(
                                          default_target_demand_weights_spec(RIGHT_LEG_50UM_TARGET_DEMAND_PROFILE)),
                                      sampling_method::AbstractString=RIGHT_LEG_50UM_TARGET_SAMPLING_METHOD,
                                      demand_profile::AbstractString=RIGHT_LEG_50UM_TARGET_DEMAND_PROFILE,
                                      demand_basis::AbstractString=target_demand_basis_for_profile(demand_profile))
    if target_tissue_mode == "muscle" || lowercase(String(demand_mode)) == "uniform"
        pts = sample_points_in_mask(target_domain, n; rng_seed=rng_seed, method=sampling_method)
        class_name = target_tissue_mode == "muscle" ? "nrb_muscle_target" : "nrb_soft_target"
        return pts, nrb_target_audit(target_domain, n;
            class_name=class_name,
            sampling_method=sampling_method,
            demand_profile=demand_profile,
            demand_basis="uniform voxel-volume density")
    end

    aligned_muscle_domain, nonmuscle_domain =
        nrb_target_partition_domains(target_domain, muscle_domain)
    classes = ["muscle", "nonmuscle_soft"]
    domains = Dict("muscle" => aligned_muscle_domain, "nonmuscle_soft" => nonmuscle_domain)
    voxel_counts = Dict(cls => count(domains[cls].mask) for cls in classes)
    weights = Dict(
        "muscle" => get(class_weights, "muscle", 1.0),
        "nonmuscle_soft" => get(class_weights, "nonmuscle_soft", 0.0),
    )
    weights["nonmuscle_soft"] > 0.0 ||
        error("Weighted soft-target sampling requires an explicit nonmuscle_soft density. " *
              "The aggregate nonmuscle mask cannot physically use the sum of skin, fat, envelope, and other-soft densities.")
    masses = [voxel_counts[cls] * weights[cls] for cls in classes]
    sum(masses) > 0.0 || error("No NRB target domains have positive sampling demand")
    counts = branch_caps_from_weights(classes, masses, n)

    chunks = Matrix{Float64}[]
    sampled_counts = Dict(cls => 0 for cls in classes)
    for (idx, cls) in enumerate(classes)
        count_i = counts[cls]
        count_i <= 0 && continue
        push!(chunks, sample_points_in_mask(domains[cls], count_i;
            rng_seed=rng_seed + 101 * idx,
            method=sampling_method))
        sampled_counts[cls] = count_i
    end
    pts = isempty(chunks) ? Matrix{Float64}(undef, 0, 3) : reduce(vcat, chunks)
    total_mass = sum(masses)
    audit = [
        (
            class=string("nrb_", cls, "_target"),
            voxel_count=voxel_counts[cls],
            demand_weight=weights[cls],
            demand_mass=masses[i],
            expected_fraction=masses[i] / total_mass,
            sampled_count=sampled_counts[cls],
            sampled_fraction=n == 0 ? 0.0 : sampled_counts[cls] / n,
            sampling_method=String(sampling_method),
            demand_profile=String(demand_profile),
            demand_basis=String(demand_basis),
        )
        for (i, cls) in enumerate(classes)
    ]
    return pts, audit
end

_safe_ratio(numerator::Real, denominator::Real) =
    denominator == 0 || !isfinite(denominator) ? NaN : numerator / denominator

function _stat_value(stats, key::Symbol, default)
    return key in propertynames(stats) ? getproperty(stats, key) : default
end

function write_seed_territory_audit_csv(path::AbstractString,
                                        growth_tree_names::Vector{String},
                                        growth_artery_paths,
                                        growth_stats::Dict,
                                        branch_caps::Dict{String, Int},
                                        capacity_weights::Dict{String, Float64},
                                        territory_distance_weights::Dict{String, Float64})
    total_capacity = sum(get(capacity_weights, name, 0.0) for name in growth_tree_names)
    total_branch_cap = sum(
        _stat_value(growth_stats[name], :branch_cap, get(branch_caps, name, 0))
        for name in growth_tree_names)
    total_territory_prior = sum(get(territory_distance_weights, name, 0.0)^3 for name in growth_tree_names)

    open(path, "w") do io
        println(io, "seed_name,surface,path_points,path_length_mm,proximal_diameter_mm,capacity_weight,capacity_fraction,territory_distance_weight_cm,territory_prior_fraction,initial_branch_cap,branch_cap,unused_branch_cap,branch_cap_fraction,initial_territory_points,initial_territory_fraction,territory_bootstrap_points,territory_floor_points,territory_floor_maintenance_points,final_territory_points,final_territory_fraction,final_to_capacity_fraction_ratio,final_to_territory_prior_ratio,added,terminals,p50_mm,p95_mm,max_mm,saturated,stall_rounds")
        for (name, artery_path) in zip(growth_tree_names, growth_artery_paths)
            stats = growth_stats[name]
            capacity_weight = get(capacity_weights, name, 0.0)
            capacity_fraction = _safe_ratio(capacity_weight, total_capacity)
            territory_weight = get(territory_distance_weights, name, 0.0)
            territory_prior_fraction = _safe_ratio(territory_weight^3, total_territory_prior)
            branch_cap = _stat_value(stats, :branch_cap, get(branch_caps, name, 0))
            branch_cap_fraction = _safe_ratio(branch_cap, total_branch_cap)
            final_fraction = _stat_value(stats, :territory_fraction, NaN)
            println(io, join((
                name,
                artery_path.surface,
                length(artery_path.points),
                10.0 * path_length_cm(artery_path),
                10.0 * proximal_root_diameter_cm(artery_path),
                capacity_weight,
                capacity_fraction,
                territory_weight,
                territory_prior_fraction,
                _stat_value(stats, :initial_branch_cap, get(branch_caps, name, branch_cap)),
                branch_cap,
                _stat_value(stats, :unused_branch_cap, max(branch_cap - _stat_value(stats, :added, 0), 0)),
                branch_cap_fraction,
                _stat_value(stats, :initial_territory_points, 0),
                _stat_value(stats, :initial_territory_fraction, NaN),
                _stat_value(stats, :territory_bootstrap_points, 0),
                _stat_value(stats, :territory_floor_points, 0),
                _stat_value(stats, :territory_floor_maintenance_points, 0),
                _stat_value(stats, :territory_points, 0),
                final_fraction,
                _safe_ratio(final_fraction, capacity_fraction),
                _safe_ratio(final_fraction, territory_prior_fraction),
                _stat_value(stats, :added, 0),
                _stat_value(stats, :terminals, 0),
                10.0 * _stat_value(stats, :p50, NaN),
                10.0 * _stat_value(stats, :p95, NaN),
                10.0 * _stat_value(stats, :max, NaN),
                _stat_value(stats, :saturated, false),
                _stat_value(stats, :stall_rounds, 0),
            ), ","))
        end
    end
    return path
end

function write_right_leg_full_summary(path::AbstractString; kwargs...)
    stats = kwargs[:growth_stats]["__global__"]
    branch_caps = kwargs[:branch_caps]
    open(path, "w") do io
        println(io, "# XCAT Right-Leg Construction Report")
        println(io)
        println(io, "## Model Contract")
        println(io, "- Pipeline: direct constructive arterial growth")
        println(io, "- Planned construction mode: " *
            string(kwargs[:planned_construction_mode]))
        println(io, "- Fixed anatomy: supplied XCAT arteries, immutable")
        println(io, "- Post-growth subdivision: disabled")
        println(io, "- Posthoc geometry repair or relocation: disabled")
        println(io, "- Final terminal diameter: $(kwargs[:terminal_um]) um")
        println(io, "- Requested predicted terminals: $(kwargs[:target_branches])")
        outlet_audit = kwargs[:planned_outlet_coverage_audit]
        println(io, "- Prescribed outlet sites: $(outlet_audit.outlet_points)")
        clearance_audit = kwargs[:planned_outlet_clearance_audit]
        println(io, "- Fixed-capsule-illegal sites replaced before construction: " *
            "$(clearance_audit.replaced_sites)")
        println(io, "- Maximum fixed-clearance replacement displacement: " *
            "$(clearance_audit.maximum_replacement_distance_cm) cm")
        println(io, "- Prescribed-site construction priority: " *
            string(stats.planned_frontier_priority))
        println(io, "- Completion anchor search: " *
            string(stats.planned_completion_anchor_search))
        println(io, "- Completion ready-anchor alternatives: " *
            string(stats.planned_completion_ready_anchor_count))
        println(io, "- Outlet-plan p95 / acceptance / margin: " *
            "$(outlet_audit.p95_cm) / $(outlet_audit.target_p95_cm) / " *
            "$(outlet_audit.margin_cm) cm")
        println(io, "- Outlet-plan minimum / required separation: " *
            "$(outlet_audit.minimum_site_separation_cm) / " *
            "$(outlet_audit.required_minimum_separation_cm) cm")
        println(io, "- Outlet-plan certificate passed: $(outlet_audit.passed)")
        println(io, "- Construction objective: $(stats.construction_objective)")
        println(io, "- Analytic branchpoint optimization: " *
            string(stats.construction_optimize_branchpoint))
        println(io, "- Construction anchor candidates: " *
            string(getproperty(stats, :construction_anchor_candidate_count)))
        println(io, "- Comparable diameter ratio: " *
            string(getproperty(stats, :construction_comparable_diameter_ratio)))
        println(io, "- Comparable length ratio: " *
            string(getproperty(stats, :construction_comparable_length_ratio)))
        println(io, "- Anchor candidates evaluated: " *
            string(stats.construction_anchor_candidates_evaluated))
        println(io, "- Completion anchors evaluated: " *
            string(stats.construction_completion_anchor_candidates_evaluated))
        println(io, "- Branchpoint refinements attempted / selected: " *
            "$(stats.construction_branchpoint_refinement_attempts) / " *
            "$(stats.construction_branchpoint_refinements_selected)")
        println(io, "- Ranked candidate rejections / fallback commits: " *
            "$(stats.construction_ranked_candidate_rejections) / " *
            "$(stats.construction_ranked_fallback_commits)")
        println(io)
        println(io, "## Result")
        println(io, "- Stop reason: $(stats.stop_reason)")
        println(io, "- Coverage goal reached: $(stats.coverage_goal_reached)")
        println(io, "- Predicted terminal count: $(stats.predicted_terminal_count)")
        println(io, "- Added terminal branches: $(stats.added)")
        println(io, "- Global p50 / p95 / maximum distance: " *
            "$(stats.p50) / $(stats.p95) / $(stats.max) cm")
        println(io, "- Unclaimed tissue targets: $(stats.unclaimed_targets)")
        println(io, "- Remaining branch capacity: $(stats.branch_cap_unfilled)")
        println(io, "- Nearest-terminal capacity audit: " *
            "$(stats.nearest_terminal_capacity_ready), load " *
            "$(stats.nearest_terminal_load_minimum):" *
            "$(stats.nearest_terminal_load_maximum)")
        println(io, "- Per-tree branch caps: " *
            join(["$(name)=$(branch_caps[name])" for name in sort(collect(keys(branch_caps)))], ", "))
        println(io)
        println(io, "## GPU Work")
        println(io, "- Speculative proposal batch size: $(stats.speculative_growth_batch_size)")
        println(io, "- CUDA proposal conflict screening: $(stats.gpu_growth_conflict_screening)")
        println(io, "- CUDA collision queries / pairs / seconds: " *
            "$(stats.gpu_collision_queries) / $(stats.gpu_collision_pairs) / " *
            "$(stats.gpu_collision_seconds)")
        println(io, "- Proposal preparation / exact commit seconds: " *
            "$(stats.growth_prepare_seconds) / $(stats.growth_commit_seconds)")
        println(io)
        println(io, "## Audits")
        println(io, "- One connected arterial component required: " *
            string(kwargs[:require_single_arterial_component]))
        println(io, "- Realized arterial component count: " *
            string(kwargs[:arterial_component_count]))
        println(io, "- Topology, fixed geometry, fixed capacity, and domain " *
            "audits are mandatory before export.")
    end
    return path
end
function main_right_leg_xcat_50um_gpu()
    Random.seed!(42)
    started_at = Dates.now()
    terminal_um = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 50.0
    output_dir = length(ARGS) >= 2 ? ARGS[2] : RIGHT_LEG_50UM_DEFAULT_OUTPUT_DIR
    nrb_path = length(ARGS) >= 3 ? ARGS[3] :
        get(ENV, "VTS_XCAT_NRB_PATH", RIGHT_LEG_50UM_DEFAULT_NRB_PATH)
    lowercase(splitext(nrb_path)[2]) == ".nrb" ||
        error("Right-leg full runs are NRB-input-only. Pass the XCAT `.nrb` file as argument 3; got `$nrb_path`.")
    target_arg = length(ARGS) >= 4 ? ARGS[4] : "auto"
    frontier_batch_default = length(ARGS) >= 5 ? ARGS[5] :
        string(RIGHT_LEG_50UM_FRONTIER_BATCH)
    frontier_batch = parse(Int,
        get(ENV, "VTS_FRONTIER_BATCH", frontier_batch_default))
    frontier_refinement_rounds = parse(Int, get(ENV,
        "VTS_FRONTIER_REFINEMENT_ROUNDS",
        string(RIGHT_LEG_50UM_FRONTIER_REFINEMENT_ROUNDS)))
    minimum_frontier_batch = parse(Int, get(ENV,
        "VTS_MINIMUM_FRONTIER_BATCH",
        string(RIGHT_LEG_50UM_MINIMUM_FRONTIER_BATCH)))
    planned_frontier_priority = Symbol(lowercase(strip(get(ENV,
        "VTS_PLANNED_FRONTIER_PRIORITY", "farthest"))))
    planned_construction_mode = Symbol(lowercase(strip(get(ENV,
        "VTS_PLANNED_CONSTRUCTION_MODE", "incremental"))))
    planned_completion_anchor_search = parse_bool_arg(get(ENV,
        "VTS_PLANNED_COMPLETION_ANCHOR_SEARCH", "true"))
    planned_completion_ready_anchor_count = parse(Int, get(ENV,
        "VTS_PLANNED_COMPLETION_READY_ANCHORS", "8"))
    speculative_growth_batch_size = parse(Int,
        get(ENV, "VTS_SPECULATIVE_GROWTH_BATCH_SIZE", "1"))
    gpu_growth_conflict_screening = parse_bool_arg(
        get(ENV, "VTS_GPU_GROWTH_CONFLICT_SCREENING", "false"))
    gpu_collision_offload = parse_bool_arg(
        get(ENV, "VTS_GPU_COLLISION_OFFLOAD", "false"))
    gpu_collision_min_pairs = parse(Int,
        get(ENV, "VTS_GPU_COLLISION_MIN_PAIRS", "512"))
    gpu_source_offload_mode = Symbol(lowercase(strip(
        get(ENV, "VTS_GPU_SOURCE_OFFLOAD_MODE", "adaptive"))))
    gpu_source_activation_seconds = parse(Float64,
        get(ENV, "VTS_GPU_SOURCE_ACTIVATION_SECONDS", "0.01"))
    speculative_growth_batch_size >= 0 ||
        error("VTS_SPECULATIVE_GROWTH_BATCH_SIZE must be nonnegative")
    frontier_batch > 0 || error("VTS_FRONTIER_BATCH must be positive")
    frontier_refinement_rounds >= 0 ||
        error("VTS_FRONTIER_REFINEMENT_ROUNDS must be nonnegative")
    minimum_frontier_batch > 0 ||
        error("VTS_MINIMUM_FRONTIER_BATCH must be positive")
    planned_frontier_priority in (:farthest, :nearest) ||
        error("VTS_PLANNED_FRONTIER_PRIORITY must be farthest or nearest")
    planned_construction_mode in (:incremental, :hierarchical) ||
        error("VTS_PLANNED_CONSTRUCTION_MODE must be incremental or hierarchical")
    planned_completion_ready_anchor_count >= 1 || error(
        "VTS_PLANNED_COMPLETION_READY_ANCHORS must be positive")
    gpu_collision_min_pairs >= 1 ||
        error("VTS_GPU_COLLISION_MIN_PAIRS must be positive")
    gpu_source_offload_mode in (:never, :adaptive, :always) ||
        error("VTS_GPU_SOURCE_OFFLOAD_MODE must be never, adaptive, or always")
    isfinite(gpu_source_activation_seconds) &&
        gpu_source_activation_seconds >= 0.0 ||
        error("VTS_GPU_SOURCE_ACTIVATION_SECONDS must be finite and nonnegative")
    graph_block_size_default = length(ARGS) >= 6 ? ARGS[6] :
        string(RIGHT_LEG_50UM_GRAPH_BLOCK_SIZE)
    graph_block_size = parse(Int, get(
        ENV, "VTS_GRAPH_BLOCK_SIZE", graph_block_size_default))
    min_frontier_separation_default = length(ARGS) >= 7 ? ARGS[7] :
        string(RIGHT_LEG_50UM_MIN_FRONTIER_SEPARATION_CM)
    min_frontier_separation_spec = get(
        ENV, "VTS_MIN_FRONTIER_SEPARATION_CM",
        min_frontier_separation_default)
    min_frontier_separation_cm = lowercase(strip(min_frontier_separation_spec)) in
        ("auto", "nan") ?
        NaN : parse(Float64, min_frontier_separation_spec)
    max_segment_length_cm = length(ARGS) >= 8 ? parse(Float64, ARGS[8]) : RIGHT_LEG_50UM_MAX_SEGMENT_LENGTH_CM
    graph_neighbors = length(ARGS) >= 9 ? parse(Int, ARGS[9]) : RIGHT_LEG_50UM_GRAPH_NEIGHBORS
    max_path_nodes = length(ARGS) >= 10 ? parse(Int, ARGS[10]) : RIGHT_LEG_50UM_MAX_PATH_NODES
    smooth_passes = parse(Int, get(ENV, "VTS_SMOOTH_PASSES", string(RIGHT_LEG_50UM_SMOOTH_PASSES)))
    spline_density = parse(Int, get(ENV, "VTS_SPLINE_DENSITY", string(RIGHT_LEG_50UM_SPLINE_DENSITY)))
    smooth_passes >= 0 || error("VTS_SMOOTH_PASSES must be nonnegative")
    spline_density >= 1 || error("VTS_SPLINE_DENSITY must be at least 1")
    graph_jitter_cm = length(ARGS) >= 11 ? parse(Float64, ARGS[11]) : RIGHT_LEG_50UM_GRAPH_JITTER_CM
    turn_penalty = parse(Float64, get(ENV, "VTS_TURN_PENALTY", string(RIGHT_LEG_50UM_TURN_PENALTY)))
    turn_penalty == 0.0 || error("VTS_TURN_PENALTY must be 0.0 because direction-dependent routing requires directed-edge state")
    route_shell_balance_weight = parse(Float64, get(ENV, "VTS_ROUTE_SHELL_BALANCE_WEIGHT",
        string(RIGHT_LEG_50UM_ROUTE_SHELL_BALANCE_WEIGHT)))
    route_shell_balance_weight >= 0.0 || error("VTS_ROUTE_SHELL_BALANCE_WEIGHT must be nonnegative")
    anchor_split_range_default = "$(RIGHT_LEG_50UM_ANCHOR_SPLIT_RANGE[1]),$(RIGHT_LEG_50UM_ANCHOR_SPLIT_RANGE[2])"
    anchor_split_range = parse_fraction_pair_arg(get(ENV, "VTS_ANCHOR_SPLIT_RANGE", anchor_split_range_default))
    terminal_bifurcation_split_fraction = parse(Float64, get(ENV, "VTS_TERMINAL_BIFURCATION_SPLIT_FRACTION",
        string(RIGHT_LEG_50UM_TERMINAL_BIFURCATION_SPLIT_FRACTION)))
    isfinite(terminal_bifurcation_split_fraction) &&
        0.0 < terminal_bifurcation_split_fraction < 1.0 ||
        error("VTS_TERMINAL_BIFURCATION_SPLIT_FRACTION must be finite and in (0, 1)")
    snap_terminal_to_target = length(ARGS) >= 12 ? parse_bool_arg(ARGS[12]) : RIGHT_LEG_50UM_SNAP_TERMINAL_TO_TARGET
    max_terminal_snap_cm = length(ARGS) >= 13 ? parse(Float64, ARGS[13]) : RIGHT_LEG_50UM_MAX_TERMINAL_SNAP_CM
    coverage_multiplier = length(ARGS) >= 14 ? parse(Float64, ARGS[14]) : RIGHT_LEG_50UM_COVERAGE_MULTIPLIER
    coverage_multiplier >= 1.0 || error("coverage_multiplier must be at least 1.0")
    use_indexed_anchor = length(ARGS) >= 15 ? parse_bool_arg(ARGS[15]) : RIGHT_LEG_50UM_USE_INDEXED_ANCHOR
    anchor_candidate_count = parse(Int, get(ENV,
        "VTS_CONSTRUCTION_ANCHOR_CANDIDATES",
        string(RIGHT_LEG_50UM_ANCHOR_CANDIDATE_COUNT)))
    construction_objective = Symbol(lowercase(strip(get(ENV,
        "VTS_CONSTRUCTION_OBJECTIVE",
        RIGHT_LEG_50UM_CONSTRUCTION_OBJECTIVE))))
    construction_objective in (:minimum_work, :incremental_vascular_volume) ||
        error("VTS_CONSTRUCTION_OBJECTIVE must be minimum_work or " *
              "incremental_vascular_volume")
    optimize_branchpoint = parse_bool_arg(get(ENV,
        "VTS_CONSTRUCTION_OPTIMIZE_BRANCHPOINT",
        string(RIGHT_LEG_50UM_OPTIMIZE_BRANCHPOINT)))
    comparable_diameter_ratio = parse(Float64, get(ENV,
        "VTS_CONSTRUCTION_COMPARABLE_DIAMETER_RATIO",
        string(RIGHT_LEG_50UM_COMPARABLE_DIAMETER_RATIO)))
    comparable_length_ratio = parse(Float64, get(ENV,
        "VTS_CONSTRUCTION_COMPARABLE_LENGTH_RATIO",
        string(RIGHT_LEG_50UM_COMPARABLE_LENGTH_RATIO)))
    construction_policy = ConstructionPolicy(
        objective=construction_objective,
        anchor_candidate_count=anchor_candidate_count,
        comparable_diameter_ratio=comparable_diameter_ratio,
        comparable_length_ratio=comparable_length_ratio,
        optimize_branchpoint=optimize_branchpoint)
    use_astar_routing = length(ARGS) >= 16 ? parse_bool_arg(ARGS[16]) : RIGHT_LEG_50UM_USE_ASTAR_ROUTING
    frontier_candidate_factor = length(ARGS) >= 17 ? parse(Int, ARGS[17]) : RIGHT_LEG_50UM_FRONTIER_CANDIDATE_FACTOR
    fixed_vein_exports = length(ARGS) >= 18 ? parse(Int, ARGS[18]) : RIGHT_LEG_50UM_MAIN_VESSEL_OVERLAYS
    max_anchor_gap_spec = length(ARGS) >= 19 ? ARGS[19] : string(RIGHT_LEG_50UM_MAX_ANCHOR_GAP_CM)
    max_anchor_gap_cm = lowercase(strip(max_anchor_gap_spec)) == "auto" ?
        NaN : parse(Float64, max_anchor_gap_spec)
    requested_growth_artery_seeds = length(ARGS) >= 20 ? parse(Int, ARGS[20]) : RIGHT_LEG_50UM_GROWTH_ARTERY_SEEDS
    growth_artery_min_length_cm = length(ARGS) >= 21 ? parse(Float64, ARGS[21]) : RIGHT_LEG_50UM_GROWTH_ARTERY_MIN_LENGTH_CM
    fixed_artery_min_length_cm = length(ARGS) >= 22 ? parse(Float64, ARGS[22]) : RIGHT_LEG_50UM_FIXED_ARTERY_MIN_LENGTH_CM
    fixed_vein_min_length_cm = length(ARGS) >= 23 ? parse(Float64, ARGS[23]) : RIGHT_LEG_50UM_FIXED_VEIN_MIN_LENGTH_CM
    biology_first = parse_bool_arg(get(ENV, "VTS_BIOLOGY_FIRST", string(RIGHT_LEG_50UM_BIOLOGY_FIRST)))
    target_branch_count_mode = target_branch_count_mode_from_env(biology_first)
    minimum_routed_branches = parse(Int,
        get(ENV, "VTS_MIN_ROUTED_BRANCHES", "0"))
    minimum_routed_branches >= 0 ||
        error("VTS_MIN_ROUTED_BRANCHES must be nonnegative")
    parse_bool_arg(get(ENV, "VTS_ALLOW_POST_GROWTH_SUBDIVISION", "false")) &&
        error("VTS_ALLOW_POST_GROWTH_SUBDIVISION has been removed; construct " *
              "directly at the requested terminal diameter")
    parse_bool_arg(get(ENV, "VTS_ALLOW_POSTHOC_ROUTE_REPAIR", "false")) &&
        error("VTS_ALLOW_POSTHOC_ROUTE_REPAIR has been removed; completed " *
              "tree geometry is never repaired or relocated")
    parse(Int, get(ENV, "VTS_DEMAND_ROUTE_GROWTH_CLOSURE_PASSES", "0")) == 0 ||
        error("VTS_DEMAND_ROUTE_GROWTH_CLOSURE_PASSES has been removed")
    adaptive_branch_caps = parse_bool_arg(get(ENV, "VTS_ADAPTIVE_BRANCH_CAPS",
        biology_first ? "true" : string(RIGHT_LEG_50UM_ADAPTIVE_BRANCH_CAPS)))
    route_dilation_voxels = parse(Int, get(ENV, "VTS_ROUTE_DILATION_VOXELS", string(RIGHT_LEG_50UM_ROUTE_DILATION_VOXELS)))
    max_branch_length_cm = parse(Float64, get(ENV, "VTS_MAX_BRANCH_LENGTH_CM", string(RIGHT_LEG_50UM_MAX_BRANCH_LENGTH_CM)))
    max_route_tortuosity = parse(Float64, get(ENV, "VTS_MAX_ROUTE_TORTUOSITY", string(RIGHT_LEG_50UM_MAX_ROUTE_TORTUOSITY)))
    hydraulic_cost_weight = parse(Float64, get(ENV, "VTS_HYDRAULIC_COST_WEIGHT", string(RIGHT_LEG_50UM_HYDRAULIC_COST_WEIGHT)))
    hydraulic_rank_candidate_factor = parse(Int, get(ENV, "VTS_HYDRAULIC_RANK_CANDIDATE_FACTOR", string(RIGHT_LEG_50UM_HYDRAULIC_RANK_CANDIDATE_FACTOR)))
    hydraulic_reference_length_cm = parse(Float64, get(ENV, "VTS_HYDRAULIC_REFERENCE_LENGTH_CM", string(RIGHT_LEG_50UM_HYDRAULIC_REFERENCE_LENGTH_CM)))
    hydraulic_existing_path_weight = parse(Float64, get(ENV, "VTS_HYDRAULIC_EXISTING_PATH_WEIGHT", string(RIGHT_LEG_50UM_HYDRAULIC_EXISTING_PATH_WEIGHT)))
    path_length_cost_weight = parse(Float64, get(ENV, "VTS_PATH_LENGTH_COST_WEIGHT", string(RIGHT_LEG_50UM_PATH_LENGTH_COST_WEIGHT)))
    branchpoint_depth_cost_weight = parse(Float64, get(ENV, "VTS_BRANCHPOINT_DEPTH_COST_WEIGHT", string(RIGHT_LEG_50UM_BRANCHPOINT_DEPTH_COST_WEIGHT)))
    min_hydraulic_score_cm = parse(Float64, get(ENV, "VTS_MIN_HYDRAULIC_SCORE_CM", string(RIGHT_LEG_50UM_MIN_HYDRAULIC_SCORE_CM)))
    max_new_branch_resistance_rel = parse(Float64, get(ENV, "VTS_MAX_NEW_BRANCH_RESISTANCE_REL", string(RIGHT_LEG_50UM_MAX_NEW_BRANCH_RESISTANCE_REL)))
    max_terminal_path_resistance_rel = parse(Float64, get(ENV, "VTS_MAX_TERMINAL_PATH_RESISTANCE_REL", string(RIGHT_LEG_50UM_MAX_TERMINAL_PATH_RESISTANCE_REL)))
    max_terminal_path_length_cm = parse(Float64, get(ENV, "VTS_MAX_TERMINAL_PATH_LENGTH_CM", string(RIGHT_LEG_50UM_MAX_TERMINAL_PATH_LENGTH_CM)))
    max_branchpoint_generation = parse(Int, get(ENV, "VTS_MAX_BRANCHPOINT_GENERATION", string(RIGHT_LEG_50UM_MAX_BRANCHPOINT_GENERATION)))
    blood_viscosity_poise = parse(Float64, get(ENV, "VTS_BLOOD_VISCOSITY_POISE", string(RIGHT_LEG_50UM_BLOOD_VISCOSITY_POISE)))
    min_initial_territory_fraction = parse(Float64, get(ENV, "VTS_MIN_INITIAL_TERRITORY_FRACTION", string(RIGHT_LEG_50UM_MIN_INITIAL_TERRITORY_FRACTION)))
    max_initial_territory_points = parse(Int, get(ENV, "VTS_MAX_INITIAL_TERRITORY_POINTS", string(RIGHT_LEG_50UM_MAX_INITIAL_TERRITORY_POINTS)))
    maintain_initial_territory_floor = parse_bool_arg(get(ENV, "VTS_MAINTAIN_INITIAL_TERRITORY_FLOOR", string(RIGHT_LEG_50UM_MAINTAIN_INITIAL_TERRITORY_FLOOR)))
    min_graph_largest_component_fraction = parse(Float64, get(ENV, "VTS_MIN_GRAPH_LARGEST_COMPONENT_FRACTION", string(RIGHT_LEG_50UM_MIN_GRAPH_LARGEST_COMPONENT_FRACTION)))
    max_unclaimed_target_fraction = parse(Float64, get(ENV, "VTS_MAX_UNCLAIMED_TARGET_FRACTION", string(RIGHT_LEG_50UM_MAX_UNCLAIMED_TARGET_FRACTION)))
    max_root_unreachable_voxel_fraction = parse(Float64, get(
        ENV, "VTS_MAX_ROOT_UNREACHABLE_VOXEL_FRACTION",
        string(RIGHT_LEG_50UM_MAX_ROOT_UNREACHABLE_VOXEL_FRACTION)))
    max_stall_rounds = parse(Int, get(ENV, "VTS_MAX_STALL_ROUNDS", string(RIGHT_LEG_50UM_MAX_STALL_ROUNDS)))
    stall_warmup_rounds = parse(Int, get(ENV, "VTS_STALL_WARMUP_ROUNDS", string(RIGHT_LEG_50UM_STALL_WARMUP_ROUNDS)))
    stall_min_improvement_cm = parse(Float64, get(ENV, "VTS_STALL_MIN_IMPROVEMENT_CM", string(RIGHT_LEG_50UM_STALL_MIN_IMPROVEMENT_CM)))
    stall_min_gap_reduction_fraction = parse(Float64, get(ENV, "VTS_STALL_MIN_GAP_REDUCTION_FRACTION", string(RIGHT_LEG_50UM_STALL_MIN_GAP_REDUCTION_FRACTION)))
    require_coverage_goal = parse_bool_arg(get(ENV, "VTS_REQUIRE_COVERAGE_GOAL", string(RIGHT_LEG_50UM_REQUIRE_COVERAGE_GOAL)))
    max_stall_rounds >= 0 || error("VTS_MAX_STALL_ROUNDS must be nonnegative")
    stall_warmup_rounds >= 0 || error("VTS_STALL_WARMUP_ROUNDS must be nonnegative")
    stall_min_improvement_cm >= 0.0 || error("VTS_STALL_MIN_IMPROVEMENT_CM must be nonnegative")
    0.0 <= stall_min_gap_reduction_fraction <= 1.0 ||
        error("VTS_STALL_MIN_GAP_REDUCTION_FRACTION must be in [0, 1]")
    0.0 <= max_root_unreachable_voxel_fraction < 1.0 ||
        error("VTS_MAX_ROOT_UNREACHABLE_VOXEL_FRACTION must be in [0, 1)")
    max_stall_rounds > 0 && stall_min_improvement_cm == 0.0 && stall_min_gap_reduction_fraction == 0.0 &&
        error("Enabled stall stopping requires a positive absolute improvement or remaining-gap reduction threshold")
    vessel_source = lowercase(strip(get(ENV, "VTS_XCAT_VESSEL_SOURCE", RIGHT_LEG_50UM_VESSEL_SOURCE)))
    vessel_source == "nrb" || error("Right-leg full runs now require VTS_XCAT_VESSEL_SOURCE=nrb; got `$vessel_source`")
    arterial_scaffold_mode = lowercase(strip(get(ENV, "VTS_ARTERIAL_SCAFFOLD_MODE", RIGHT_LEG_50UM_ARTERIAL_SCAFFOLD_MODE)))
    arterial_scaffold_mode in ("connected", "independent") ||
        error("VTS_ARTERIAL_SCAFFOLD_MODE must be `connected` or `independent`, got `$arterial_scaffold_mode`")
    arterial_scaffold_max_connector_cm = parse(Float64, get(ENV, "VTS_ARTERIAL_SCAFFOLD_MAX_CONNECTOR_CM",
        string(RIGHT_LEG_50UM_ARTERIAL_SCAFFOLD_MAX_CONNECTOR_CM)))
    arterial_scaffold_max_connector_cm >= 0.0 ||
        error("VTS_ARTERIAL_SCAFFOLD_MAX_CONNECTOR_CM must be nonnegative")
    require_single_arterial_component = parse_bool_arg(get(ENV, "VTS_REQUIRE_SINGLE_ARTERIAL_COMPONENT",
        string(RIGHT_LEG_50UM_REQUIRE_SINGLE_ARTERIAL_COMPONENT)))
    nrb_voxel_spacing_cm = parse(Float64, get(ENV, "VTS_NRB_DOMAIN_VOXEL_SPACING_CM", string(RIGHT_LEG_50UM_NRB_DOMAIN_VOXEL_SPACING_CM)))
    nrb_domain_samples = parse_pair_arg(get(ENV, "VTS_NRB_DOMAIN_SAMPLES", "$(RIGHT_LEG_50UM_NRB_DOMAIN_SAMPLES[1]),$(RIGHT_LEG_50UM_NRB_DOMAIN_SAMPLES[2])"))
    min_explicit_routed_terminal_um = parse(Float64, get(ENV, "VTS_MIN_EXPLICIT_ROUTED_TERMINAL_UM", string(RIGHT_LEG_50UM_MIN_EXPLICIT_ROUTED_TERMINAL_UM)))
    explicit_terminal_default = string(terminal_um)
    explicit_terminal_um = parse(Float64, get(ENV, "VTS_EXPLICIT_TERMINAL_UM", explicit_terminal_default))
    terminal_bed_diameter_um = parse(Float64, get(ENV, "VTS_TERMINAL_BED_DIAMETER_UM", string(terminal_um)))
    terminal_bed_length_cm = parse(Float64, get(ENV, "VTS_TERMINAL_BED_LENGTH_CM", string(RIGHT_LEG_50UM_TERMINAL_BED_LENGTH_CM)))
    flow_explicit_min_default = biology_first ? string(explicit_terminal_um) : string(RIGHT_LEG_50UM_FLOW_EXPLICIT_MIN_DIAMETER_UM)
    flow_explicit_min_diameter_um = parse(Float64, get(ENV, "VTS_FLOW_EXPLICIT_MIN_DIAMETER_UM", flow_explicit_min_default))
    distal_murray_gamma = parse(Float64, get(ENV, "VTS_DISTAL_MURRAY_GAMMA",
        get(ENV, "VTS_MURRAY_GAMMA", string(RIGHT_LEG_50UM_DISTAL_MURRAY_GAMMA))))
    proximal_murray_gamma = parse(Float64, get(ENV, "VTS_PROXIMAL_MURRAY_GAMMA", string(RIGHT_LEG_50UM_PROXIMAL_MURRAY_GAMMA)))
    murray_transition_um = parse(Float64, get(ENV, "VTS_MURRAY_TRANSITION_UM", string(RIGHT_LEG_50UM_MURRAY_TRANSITION_UM)))
    growth_p95_benchmark = lowercase(strip(get(ENV, "VTS_GROWTH_P95_BENCHMARK",
        RIGHT_LEG_50UM_GROWTH_P95_BENCHMARK)))
    growth_p95_benchmark in ("equal_sphere", "centered_cube") ||
        error("VTS_GROWTH_P95_BENCHMARK must be equal_sphere or centered_cube")
    target_tissue_mode = target_tissue_mode_from_env()
    target_demand_mode = target_demand_mode_from_env()
    target_demand_profile = target_demand_profile_from_env(target_demand_mode)
    target_sampling_method = target_sampling_method_from_env()
    target_demand_weights_spec = target_demand_weights_spec_from_env(target_demand_profile)
    target_demand_basis = target_demand_basis_from_env(target_demand_profile)
    target_demand_weights = parse_target_demand_weights(target_demand_weights_spec)
    target_roi_bounds_cm = parse_optional_bounds_cm(get(ENV, "VTS_TARGET_ROI_BOUNDS_CM", ""))
    extreme_export_defaults = terminal_um < RIGHT_LEG_50UM_EXTREME_EXPORT_CUTOFF_UM
    export_full_geometry_csv = parse_bool_arg(get(ENV, "VTS_EXPORT_FULL_GEOMETRY_CSV",
        extreme_export_defaults ? "false" : "true"))
    export_full_arterial_csv = parse_bool_arg(get(ENV, "VTS_EXPORT_FULL_ARTERIAL_CSV",
        extreme_export_defaults ? "false" : "true"))
    parse_bool_arg(get(ENV, "VTS_STREAM_SUBDIVISION_EXPORT", "false")) &&
        error("VTS_STREAM_SUBDIVISION_EXPORT has been removed")
    emit_hemodynamic_csv = parse_bool_arg(get(ENV, "VTS_WRITE_HEMODYNAMIC_CSV", "true"))
    emit_terminal_bed_csv = parse_bool_arg(get(ENV, "VTS_WRITE_TERMINAL_BED_CSV", "true"))
    emit_topology_audit_csv = parse_bool_arg(get(ENV, "VTS_WRITE_TOPOLOGY_AUDIT_CSV", "true"))
    emit_terminal_path_audit_csv = parse_bool_arg(get(ENV, "VTS_WRITE_TERMINAL_PATH_AUDIT_CSV", "true"))
    emit_root_territory_audit_csv = parse_bool_arg(get(ENV, "VTS_WRITE_ROOT_TERRITORY_AUDIT_CSV", "true"))
    emit_diameter_order_audit_csv = parse_bool_arg(get(ENV, "VTS_WRITE_DIAMETER_ORDER_AUDIT_CSV", "true"))
    topology_audit_min_diameter_um = parse(Float64, get(ENV, "VTS_TOPOLOGY_AUDIT_MIN_DIAMETER_UM",
        extreme_export_defaults ? string(flow_explicit_min_diameter_um) : "0.0"))
    terminal_path_audit_max_rows_raw = parse(Int, get(ENV, "VTS_TERMINAL_PATH_AUDIT_MAX_ROWS",
        extreme_export_defaults ? string(RIGHT_LEG_50UM_EXTREME_TERMINAL_PATH_AUDIT_MAX_ROWS) : "-1"))
    terminal_path_audit_max_rows = terminal_path_audit_max_rows_raw < 0 ?
        nothing : terminal_path_audit_max_rows_raw
    terminal_path_audit_include_segments = parse_bool_arg(get(ENV, "VTS_TERMINAL_PATH_AUDIT_INCLUDE_SEGMENTS",
        extreme_export_defaults ? "false" : "true"))
    final_terminal_cm = terminal_um / 1e4
    explicit_terminal_cm = explicit_terminal_um / 1e4
    murray_transition_cm = murray_transition_um / 1e4
    growth_terminal_cm = explicit_terminal_cm
    terminal_bed_mode_default = false
    terminal_bed_mode = parse_bool_arg(get(ENV, "VTS_TERMINAL_BED_MODE", string(terminal_bed_mode_default)))
    final_terminal_cm == growth_terminal_cm || error(
        "The reference pipeline constructs directly at $(terminal_um) um. " *
        "Set VTS_EXPLICIT_TERMINAL_UM=$(terminal_um); post-growth " *
        "subdivision and terminal-bed replacement are not construction.")
    terminal_bed_mode && error(
        "VTS_TERMINAL_BED_MODE is not available in construction-only mode")
    # An explicit outlet count is a model input, not a soft stopping hint. The
    # p95 target is audited after all requested construction transactions commit.
    stop_on_coverage_goal = false

    mkpath(output_dir)
    enforce_graph_resolution_guard!(graph_block_size, SVector(nrb_voxel_spacing_cm, nrb_voxel_spacing_cm, nrb_voxel_spacing_cm), terminal_um)

    surfaces = parse_xcat_grouped_nrb(nrb_path)
    soft_surfaces = right_leg_nrb_soft_surfaces(surfaces)
    muscle_surfaces = right_leg_nrb_muscle_surfaces(surfaces, soft_surfaces)
    target_surfaces = target_tissue_mode == "muscle" ? muscle_surfaces : soft_surfaces
    target_surface_count = length(target_surfaces)
    muscle_surface_count = length(muscle_surfaces)
    route_surface_count = length(soft_surfaces)

    domain = build_multipatch_voxel_domain_floodfill(target_surfaces;
        coordinate_scale=RIGHT_LEG_50UM_NRB_COORDINATE_SCALE,
        voxel_spacing_cm=nrb_voxel_spacing_cm,
        outer_samples=nrb_domain_samples,
        dilation_radius=1)
    target_roi_source_voxels = count(domain.mask)
    muscle_domain = target_tissue_mode == "muscle" ? domain : build_multipatch_voxel_domain_floodfill(muscle_surfaces;
        coordinate_scale=RIGHT_LEG_50UM_NRB_COORDINATE_SCALE,
        voxel_spacing_cm=nrb_voxel_spacing_cm,
        outer_samples=nrb_domain_samples,
        dilation_radius=1)
    route_domain = target_tissue_mode == "soft" ? domain : build_multipatch_voxel_domain_floodfill(soft_surfaces;
        coordinate_scale=RIGHT_LEG_50UM_NRB_COORDINATE_SCALE,
        voxel_spacing_cm=nrb_voxel_spacing_cm,
        outer_samples=nrb_domain_samples,
        dilation_radius=1)
    # A validation ROI changes demand support only. Routing and the supplied
    # arterial scaffold retain the complete right-leg domain so this does not
    # create an artificial local inlet or alter production behavior.
    domain = crop_target_domain_to_bounds(domain, target_roi_bounds_cm)
    target_mask = copy(domain.mask)
    mask = muscle_domain.mask
    route_mask = copy(route_domain.mask)
    if route_dilation_voxels > 0
        route_mask = dilate_mask_box(route_mask, route_dilation_voxels)
    end
    origin_cm = domain.origin_cm
    spacing_cm = domain.spacing_cm
    route_origin_cm = route_domain.origin_cm
    route_spacing_cm = route_domain.spacing_cm
    if isnan(max_anchor_gap_cm)
        # With graph block size one, route nodes are voxel centers. One voxel
        # diagonal is a conservative, resolution-derived allowance for entry
        # from a supplied centerline represented in the marked route mask.
        max_anchor_gap_cm = norm(route_spacing_cm)
    end
    isfinite(max_anchor_gap_cm) && max_anchor_gap_cm >= 0.0 ||
        error("max anchor gap must be finite and nonnegative, or `auto`")

    nhdr_path, mask_raw_path = write_right_leg_mask_artifacts(output_dir, mask, muscle_domain.origin_cm, muscle_domain.spacing_cm)

    artery_paths_all = nrb_group_seed_paths_from_surfaces(surfaces, "arteries_rleg";
        coordinate_scale=RIGHT_LEG_50UM_NRB_COORDINATE_SCALE)
    artery_paths_near = clip_paths_to_mask_proximity(artery_paths_all, route_mask, route_origin_cm, route_spacing_cm;
        max_distance_cm=MAX_FIXED_VESSEL_DISTANCE_TO_MUSCLE_CM)
    oriented_artery_paths_near = [orient_right_leg_root_path(path) for path in artery_paths_near]
    fixed_artery_paths, fixed_artery_audit = select_vessel_paths(oriented_artery_paths_near;
        max_paths=0,
        min_length_cm=fixed_artery_min_length_cm,
        score=:length_mean_diameter,
        role="fixed_artery")
    artery_paths, growth_artery_audit = select_vessel_paths(fixed_artery_paths;
        max_paths=requested_growth_artery_seeds,
        min_length_cm=growth_artery_min_length_cm,
        score=:length_mean_diameter,
        role="growth_artery")
    isempty(artery_paths) && error("No usable NRB artery seed paths were selected")
    growth_artery_count = length(artery_paths)
    growth_artery_paths = artery_paths[1:growth_artery_count]
    growth_surfaces = Set(path.surface for path in growth_artery_paths)
    artery_overlay_paths = [path for path in fixed_artery_paths if !(path.surface in growth_surfaces)]

    vein_paths_all = nrb_group_seed_paths_from_surfaces(surfaces, "veins_rleg";
        coordinate_scale=RIGHT_LEG_50UM_NRB_COORDINATE_SCALE)
    vein_paths_near = clip_paths_to_mask_proximity(vein_paths_all, route_mask, route_origin_cm, route_spacing_cm;
        max_distance_cm=MAX_FIXED_VESSEL_DISTANCE_TO_MUSCLE_CM)
    vein_paths, vein_audit = select_vessel_paths(vein_paths_near;
        max_paths=fixed_vein_exports,
        min_length_cm=fixed_vein_min_length_cm,
        score=:length_mean_diameter,
        role="fixed_vein")

    # Only supplied arteries may enlarge the arterial routing domain. Veins are
    # exported separately and must not create admissible arterial corridors.
    mark_paths_in_mask!(route_mask, fixed_artery_paths, route_origin_cm, route_spacing_cm;
        radius_voxels=RIGHT_LEG_50UM_ROUTE_VESSEL_RADIUS_VOXELS)
    domain, route_mask, route_component_audit =
        normalize_root_reachable_route_domain(
            domain, route_mask, route_origin_cm, route_spacing_cm,
            first(growth_artery_paths), fixed_artery_paths;
            max_removed_fraction=max_root_unreachable_voxel_fraction)
    target_mask = domain.mask
    mask_info = mask_stats(target_mask, origin_cm, spacing_cm)
    route_mask_info = mask_stats(
        route_mask, route_origin_cm, route_spacing_cm)
    println("[route-component] connectivity=$(route_component_audit.connectivity) " *
        "seed=$(route_component_audit.seed_path) " *
        "route_removed=$(route_component_audit.route_voxels_removed)/" *
        "$(route_component_audit.route_voxels_before) " *
        "target_removed=$(route_component_audit.target_voxels_removed)/" *
        "$(route_component_audit.target_voxels_before)")
    flush(stdout)

    target_nhdr_path, target_mask_raw_path =
        write_right_leg_target_mask_artifacts(
            output_dir, target_mask, origin_cm, spacing_cm)
    route_nhdr_path, route_mask_raw_path = write_right_leg_route_mask_artifacts(output_dir, route_mask, route_origin_cm, route_spacing_cm)
    route_component_audit_path = write_route_component_audit_csv(
        joinpath(output_dir, "right_leg_route_component_audit.csv"),
        route_component_audit)
    route_domain = _domain_with_mask(route_domain, route_mask)

    scaffold_connector_audit = NamedTuple[]
    scaffold_ordered_paths = growth_artery_paths
    trees = Dict{String, GrowthTree}()
    growth_tree_names = String[]
    if arterial_scaffold_mode == "connected"
        scaffold_name = "$(RIGHT_LEG_50UM_TREE_NAME)_arterial_scaffold"
        scaffold_tree, scaffold_ordered_paths, scaffold_connector_audit =
            make_connected_raw_seed_tree(scaffold_name, growth_artery_paths;
                terminal_diameter_cm=growth_terminal_cm,
                max_connector_cm=arterial_scaffold_max_connector_cm)
        trees[scaffold_name] = scaffold_tree
        push!(growth_tree_names, scaffold_name)
    else
        trees, growth_tree_names = make_right_leg_growth_trees(growth_artery_paths;
            terminal_diameter_cm=growth_terminal_cm)
    end
    growth_tree_audit_paths = arterial_scaffold_mode == "connected" ?
        [first(scaffold_ordered_paths)] : growth_artery_paths
    root_diameters = [trees[name].root_diameter_cm for name in growth_tree_names]
    capacity_weights = Dict(name => root_diameters[idx]^3 for (idx, name) in enumerate(growth_tree_names))
    territory_distance_weights = Dict(name => root_diameters[idx] for (idx, name) in enumerate(growth_tree_names))
    # Every requested outlet is constructed and committed at the requested
    # terminal diameter. There is no later multiplication of a coarse tree.
    target_branches, requested_target_count = resolve_growth_target_branches(
        target_arg,
        target_branch_count_mode,
        root_diameters,
        growth_terminal_cm,
        distal_murray_gamma,
        proximal_murray_gamma,
        murray_transition_cm;
        minimum_routed_branches=minimum_routed_branches)
    projected_final_terminals = target_branches
    root_capacity_caps = root_capacity_branch_caps(
        growth_tree_names,
        root_diameters,
        growth_terminal_cm,
        target_branches,
        distal_murray_gamma,
        proximal_murray_gamma,
        murray_transition_cm)
    capacity_contract = validate_routed_capacity_contract(
        target_branches,
        sum(values(root_capacity_caps)))
    routed_branch_cap = capacity_contract.routed_branch_cap
    minimum_predicted_terminals_for_coverage_stop = 0
    maximum_nearest_terminal_load_for_coverage_stop = 0
    unconstrained_branch_caps = branch_caps_from_weights(growth_tree_names,
        [capacity_weights[name] for name in growth_tree_names], routed_branch_cap)
    branch_caps = constrain_branch_caps_to_root_capacity(
        unconstrained_branch_caps,
        growth_tree_names,
        root_capacity_caps,
        capacity_weights,
        routed_branch_cap)
    supply_radius_terminal_count = target_branches
    target_volume_cm3 = domain_volume_cm3(domain)
    effective_supply_radius_arg = get(ENV, "VTS_EFFECTIVE_SUPPLY_RADIUS_CM", RIGHT_LEG_50UM_EFFECTIVE_SUPPLY_RADIUS_CM)
    effective_supply_radius_cm, effective_supply_radius_basis =
        resolve_effective_supply_radius(effective_supply_radius_arg, target_volume_cm3,
            supply_radius_terminal_count;
            count_basis="explicit construction terminal count")
    growth_supply_radius_cm = effective_supply_radius_cm
    growth_supply_radius_basis = effective_supply_radius_basis
    if growth_p95_benchmark == "centered_cube"
        growth_p95_acceptance_cm = centered_cube_p95_radius_cm(
            target_volume_cm3, target_branches)
        growth_p95_acceptance_basis =
            "exact centered equal-volume cube p95 for $(target_branches) routed beds"
    else
        growth_p95_acceptance_cm = growth_supply_radius_cm
        growth_p95_acceptance_basis = "routed equal-volume sphere radius"
    end
    if isnan(min_frontier_separation_cm)
        # Targets accepted in the same batch see a stale distance field. Using
        # the routed-stage supply radius prevents redundant same-batch beds.
        min_frontier_separation_cm = growth_supply_radius_cm
    end
    isfinite(min_frontier_separation_cm) && min_frontier_separation_cm >= 0.0 ||
        error("minimum frontier separation must be finite and nonnegative, or `auto`")
    coverage_count_override = strip(get(ENV, "VTS_COVERAGE_SAMPLE_COUNT",
        get(ENV, "VTS_COVERAGE_COUNT", "")))
    coverage_count_basis = ""
    if isempty(coverage_count_override)
        coverage_count = ceil(Int, supply_radius_terminal_count * coverage_multiplier)
        coverage_count_basis = "supply-radius terminal count ($(supply_radius_terminal_count)) x coverage multiplier"
    else
        coverage_count = parse(Int, coverage_count_override)
        coverage_count > 0 || error("VTS_COVERAGE_SAMPLE_COUNT must be positive")
        coverage_count_basis = "explicit VTS_COVERAGE_SAMPLE_COUNT; supply radius still uses $(supply_radius_terminal_count) terminals"
    end
    max_default_coverage_points = parse(Int, get(ENV, "VTS_MAX_COVERAGE_POINTS", string(RIGHT_LEG_50UM_MAX_DEFAULT_COVERAGE_POINTS)))
    allow_huge_coverage = parse_bool_arg(get(ENV, "VTS_ALLOW_HUGE_COVERAGE", "false"))
    if (coverage_count > max_default_coverage_points || projected_final_terminals > max_default_coverage_points) && !allow_huge_coverage
        error("Requested coverage_count=$(coverage_count), explicit terminals=$(projected_final_terminals), exceeding the safety limit $(max_default_coverage_points). " *
              "For very large runs, pass an explicit target branch count or set VTS_MAX_COVERAGE_POINTS / VTS_ALLOW_HUGE_COVERAGE after confirming memory and disk budget. " *
              "This guard prevents accidental low-diameter auto runs from allocating billions of segments.")
    end
    progress_csv_path = joinpath(output_dir, "growth_progress.csv")
    target_demand_audit_csv = joinpath(output_dir, "xcat_right_leg_corrected_target_demand_audit.csv")
    planned_outlet_sites_csv = joinpath(
        output_dir, "xcat_right_leg_corrected_planned_outlet_sites.csv")
    planned_outlet_coverage_audit_csv = joinpath(
        output_dir, "xcat_right_leg_corrected_planned_outlet_coverage_audit.csv")
    seed_territory_audit_csv = joinpath(output_dir, "xcat_right_leg_corrected_seed_territory_audit.csv")
    checkpoint_dir_arg = strip(get(ENV, "VTS_CHECKPOINT_DIR", ""))
    checkpoint_dir = isempty(checkpoint_dir_arg) ? nothing : checkpoint_dir_arg
    checkpoint_interval_seconds = parse(Float64, get(ENV, "VTS_CHECKPOINT_INTERVAL_SECONDS", "Inf"))
    checkpoint_keep = parse(Int, get(ENV, "VTS_CHECKPOINT_KEEP", "2"))
    route_graph_cache_arg = strip(get(
        ENV, "VTS_ROUTE_GRAPH_CACHE_PATH", ""))
    route_graph_cache_path = isempty(route_graph_cache_arg) ?
        nothing : route_graph_cache_arg

    println("=" ^ 78)
    println("XCAT corrected right-leg GPU run")
    println("Started: $(started_at)")
    println("XCAT NRB input: $(nrb_path)")
    println("Anatomy/domain source: XCAT NRB tissue surfaces")
    println("Vessel source: $(vessel_source)")
    println("Output: $(output_dir)")
    println("Biology-first mode: $(biology_first)")
    println("Final terminal diameter: $(terminal_um) um")
    println("Explicit construction terminal diameter: $(round(growth_terminal_cm * 1e4; digits=3)) um")
    println("Terminal bed mode: $(terminal_bed_mode)")
    terminal_bed_mode &&
        println("Terminal microvascular bed diameter: $(round(terminal_bed_diameter_um; digits=3)) um")
    println("Diameter law: distal_gamma=$(distal_murray_gamma) proximal_gamma=$(proximal_murray_gamma) transition=$(round(murray_transition_um; digits=3)) um")
    println("Arterial scaffold mode: $(arterial_scaffold_mode)")
    println("Arterial scaffold connector limit: $(round(arterial_scaffold_max_connector_cm * 10; digits=3)) mm")
    println("Require single arterial component: $(require_single_arterial_component)")
    arterial_scaffold_mode == "connected" &&
        println("Connected arterial scaffold connectors: $(length(scaffold_connector_audit))")
    println("Post-growth geometry modification: disabled")
    println("Target branch count mode: $(target_branch_count_mode)")
    println("Minimum routed branch count: $(minimum_routed_branches)")
    println("Stop growth when coverage first passes: $(stop_on_coverage_goal)")
    println("Minimum routed terminals before a coverage stop: " *
        "$(minimum_predicted_terminals_for_coverage_stop)")
    println("Maximum nearest-terminal demand load before a coverage stop: " *
        (maximum_nearest_terminal_load_for_coverage_stop > 0 ?
            string(maximum_nearest_terminal_load_for_coverage_stop) :
            "disabled"))
    println("Requested target count: $(requested_target_count === nothing ? "auto" : string(requested_target_count))")
    println("Adaptive branch caps: $(adaptive_branch_caps)")
    requested_growth_artery_seeds <= 0 &&
        println("Growth seed count set to all eligible XCAT artery paths.")
    println("Growth seeds: " * join([path.surface for path in growth_artery_paths], ", "))
    println("Seed proximal capacity diameters: " * join(["$(round(trees[name].root_diameter_cm * 10; digits=3)) mm" for name in growth_tree_names], ", "))
    println("Target added routed-growth branches: $(target_branches)")
    println("Constructive routed branch cap: $(routed_branch_cap) " *
        "capacity_limited=$(capacity_contract.capacity_limited) " *
        "aggregate_final_capacity=$(capacity_contract.aggregate_final_capacity)")
    println("Projected final terminal count: $(projected_final_terminals)")
    println("Supply-radius terminal count: $(supply_radius_terminal_count)")
    println("Total root capacity at routed-growth diameter: $(sum(root_capacity_caps[name] for name in growth_tree_names))")
    println("Per-seed root capacities: " * join(["$(name)=$(root_capacity_caps[name])" for name in growth_tree_names], ", "))
    println("Per-seed branch caps: " * join(["$(name)=$(branch_caps[name])" for name in growth_tree_names], ", "))
    println("Target volume: $(round(target_volume_cm3; digits=3)) cm^3")
    println("Coverage points: $(coverage_count)")
    println("Coverage point basis: $(coverage_count_basis)")
    println("Final-geometry supply radius: $(round(effective_supply_radius_cm * 10; digits=3)) mm ($(effective_supply_radius_basis))")
    println("Routed-growth supply radius: $(round(growth_supply_radius_cm * 10; digits=3)) mm ($(growth_supply_radius_basis))")
    println("Routed-growth p95 acceptance distance: $(round(growth_p95_acceptance_cm * 10; digits=3)) mm ($(growth_p95_acceptance_basis))")
    println("Target demand mode: $(target_demand_mode)")
    println("Target demand profile: $(target_demand_profile)")
    println("Target demand weights: $(target_demand_weights_spec)")
    println("Target demand basis: $(target_demand_basis)")
    println("Target sampling method: $(target_sampling_method)")
    println("Target ROI bounds: " * (target_roi_bounds_cm === nothing ? "full target domain" :
        "$(target_roi_bounds_cm.lo) -> $(target_roi_bounds_cm.hi) cm ($(count(target_mask))/$(target_roi_source_voxels) voxels)"))
    println("Graph block size: $(graph_block_size)")
    println("Route smoothing passes: $(smooth_passes)")
    println("Route spline density: $(spline_density)")
    println("Graph jitter: $(round(graph_jitter_cm * 10; digits=3)) mm")
    println("Route turn penalty: $(turn_penalty)")
    println("Route shell-balance weight: $(route_shell_balance_weight)")
    println("Anchor split range: [$(anchor_split_range[1]), $(anchor_split_range[2])]")
    println("Terminal bifurcation split fraction: $(terminal_bifurcation_split_fraction)")
    println("Construction objective: $(construction_objective)")
    println("Construction branchpoint optimization: $(optimize_branchpoint)")
    println("Frontier batch: $(frontier_batch)")
    println("Frontier refinement rounds: $(frontier_refinement_rounds)")
    println("Minimum frontier batch: $(minimum_frontier_batch)")
    println("Planned frontier priority: $(planned_frontier_priority)")
    println("Planned construction mode: $(planned_construction_mode)")
    println("Planned completion anchor search: " *
            "$(planned_completion_anchor_search)")
    println("Planned completion ready anchors: " *
            "$(planned_completion_ready_anchor_count)")
    println("Minimum frontier separation: $(round(min_frontier_separation_cm * 10; digits=3)) mm")
    println("Maximum segment length: $(round(max_segment_length_cm * 10; digits=3)) mm")
    println("Maximum branch route length: " * (isfinite(max_branch_length_cm) ? "$(round(max_branch_length_cm * 10; digits=3)) mm" : "unbounded"))
    println("Maximum route tortuosity: " * (isfinite(max_route_tortuosity) ? string(round(max_route_tortuosity; digits=3)) : "unbounded"))
    println("Hydraulic cost weight: $(hydraulic_cost_weight)")
    println("Hydraulic rank candidate factor: $(hydraulic_rank_candidate_factor)")
    println("Hydraulic reference length: $(round(hydraulic_reference_length_cm * 10; digits=3)) mm")
    println("Hydraulic existing-path weight: $(hydraulic_existing_path_weight)")
    println("Terminal path length cost weight: $(path_length_cost_weight)")
    println("Branchpoint depth cost weight: $(branchpoint_depth_cost_weight)")
    println("Minimum hydraulic score: $(round(min_hydraulic_score_cm * 10; digits=3)) mm")
    println("Maximum new-branch resistance rel: " * (isfinite(max_new_branch_resistance_rel) ? string(round(max_new_branch_resistance_rel; digits=3)) : "unbounded"))
    println("Maximum terminal-path resistance rel: " * (isfinite(max_terminal_path_resistance_rel) ? string(round(max_terminal_path_resistance_rel; digits=3)) : "unbounded"))
    println("Maximum terminal path length: " * (isfinite(max_terminal_path_length_cm) ? "$(round(max_terminal_path_length_cm * 10; digits=3)) mm" : "unbounded"))
    println("Maximum branchpoint generation: " * (max_branchpoint_generation < typemax(Int) ? string(max_branchpoint_generation) : "unbounded"))
    println("Blood viscosity: $(blood_viscosity_poise) P")
    println("Minimum initial territory fraction: $(min_initial_territory_fraction)")
    println("Maximum initial territory bootstrap points per seed: $(max_initial_territory_points)")
    println("Maintain initial territory floor after bootstrap: $(maintain_initial_territory_floor)")
    println("Minimum route-graph largest component fraction: $(min_graph_largest_component_fraction)")
    println("Maximum unclaimed target fraction: $(max_unclaimed_target_fraction)")
    println("Maximum root-unreachable voxel fraction: $(max_root_unreachable_voxel_fraction)")
    println("Stall stop rounds: $(max_stall_rounds) (0 = disabled)")
    println("Stall warmup rounds: $(stall_warmup_rounds)")
    println("Stall minimum cumulative improvement: $(stall_min_improvement_cm) cm")
    println("Stall minimum remaining-gap reduction fraction: $(stall_min_gap_reduction_fraction)")
    println("Require coverage goal before production export: $(require_coverage_goal)")
    println("Export full combined geometry CSV: $(export_full_geometry_csv)")
    println("Export full arterial CSV: $(export_full_arterial_csv)")
    println("Write hemodynamic CSV: $(emit_hemodynamic_csv)")
    println("Write terminal bed CSV: $(emit_terminal_bed_csv)")
    println("Write topology audit CSV: $(emit_topology_audit_csv)")
    println("Write terminal path audit CSV: $(emit_terminal_path_audit_csv)")
    println("Write root territory audit CSV: $(emit_root_territory_audit_csv)")
    println("Write diameter/order audit CSV: $(emit_diameter_order_audit_csv)")
    println("Topology audit minimum grown-segment diameter: $(topology_audit_min_diameter_um) um")
    println("Terminal-path audit max rows: " *
        (terminal_path_audit_max_rows === nothing ? "all" : string(terminal_path_audit_max_rows)))
    println("Terminal-path audit includes segment chains: $(terminal_path_audit_include_segments)")
    println("Snap terminal to target: $(snap_terminal_to_target)")
    println("Maximum terminal snap: $(round(max_terminal_snap_cm * 10; digits=3)) mm")
    println("Maximum external free-space entry gap beyond parent lumen: $(round(max_anchor_gap_cm * 10; digits=3)) mm")
    println("Indexed anchor lookup: $(use_indexed_anchor)")
    println("A* routing: $(use_astar_routing)")
    println("Frontier candidate factor: $(frontier_candidate_factor)")
    println("Speculative growth proposal batch: " *
        (speculative_growth_batch_size == 0 ? "full frontier pool" :
         string(speculative_growth_batch_size)))
    println("GPU proposal conflict screening: $(gpu_growth_conflict_screening)")
    println("Persistent GPU route-collision screening: $(gpu_collision_offload)")
    println("Minimum GPU collision pair batch: $(gpu_collision_min_pairs)")
    println("GPU source-connector mode: $(gpu_source_offload_mode)")
    println("GPU source activation latency: $(1000 * gpu_source_activation_seconds) ms")
    if checkpoint_dir !== nothing && isfinite(checkpoint_interval_seconds) && checkpoint_interval_seconds > 0
        println("Checkpoint directory: $(checkpoint_dir)")
        println("Checkpoint interval: $(round(checkpoint_interval_seconds / 3600; digits=2)) hr")
        println("Checkpoints kept: $(checkpoint_keep)")
    else
        println("Checkpointing: disabled")
    end
    println("Growth artery seed min length: $(round(growth_artery_min_length_cm * 10; digits=3)) mm")
    println("Fixed artery export min length: $(round(fixed_artery_min_length_cm * 10; digits=3)) mm")
    println("Fixed vein export min length: $(round(fixed_vein_min_length_cm * 10; digits=3)) mm")
    println("NRB domain voxel spacing: $(round(nrb_voxel_spacing_cm * 10; digits=3)) mm")
    println("NRB domain samples per surface: $(nrb_domain_samples)")
    println("NRB right-leg muscle surfaces: $(muscle_surface_count)")
    println("NRB right-leg soft/route surfaces: $(route_surface_count)")
    println("Target dims: $(size(target_mask)), target_foreground=$(count(target_mask)), target_surfaces=$(target_surface_count)")
    println("Muscle mask foreground=$(count(mask)), muscle_surfaces=$(muscle_surface_count)")
    println("Route tissue mask foreground=$(count(route_mask)) route_surfaces=$(route_surface_count) dilation_voxels=$(route_dilation_voxels) fixed_vessel_radius_voxels=$(RIGHT_LEG_50UM_ROUTE_VESSEL_RADIUS_VOXELS)")
    println("[artery paths] growth=$(length(growth_artery_paths)) fixed_non_growth=$(length(artery_overlay_paths)) fixed_total=$(length(fixed_artery_paths)) from $(length(artery_paths_all)) $(vessel_source) artery paths ($(length(artery_paths_near)) near-soft-target clipped paths)")
    println("[fixed veins] selected=$(length(vein_paths)) from $(length(vein_paths_all)) $(vessel_source) vein paths ($(length(vein_paths_near)) near-soft-target clipped paths)")
    println("[coverage] sampling $(coverage_count) $(target_sampling_method) target points inside the target mask")
    flush(stdout)

    coverage_points, target_demand_audit = random_points_in_nrb_targets(
        domain, muscle_domain, coverage_count;
        rng_seed=42,
        target_tissue_mode=target_tissue_mode,
        demand_mode=target_demand_mode,
        class_weights=target_demand_weights,
        sampling_method=target_sampling_method,
        demand_profile=target_demand_profile,
        demand_basis=target_demand_basis)
    planned_outlet_points, _ = random_points_in_nrb_targets(
        domain, muscle_domain, routed_branch_cap;
        rng_seed=42,
        target_tissue_mode=target_tissue_mode,
        demand_mode=target_demand_mode,
        class_weights=target_demand_weights,
        sampling_method="bcc",
        demand_profile=target_demand_profile,
        demand_basis=target_demand_basis)
    required_planned_outlet_separation_cm = minimum(route_domain.spacing_cm)
    planned_outlet_points, planned_outlet_clearance_audit =
        constrain_planned_outlets_to_fixed_clearance(
            only(values(trees)), planned_outlet_points,
            voxel_mask_points(domain);
            minimum_site_separation_cm=
                required_planned_outlet_separation_cm)
    println("[growth-site-clearance] invalid_original=" *
            "$(planned_outlet_clearance_audit.invalid_original_sites) " *
            "replaced=$(planned_outlet_clearance_audit.replaced_sites) " *
            "maximum_displacement_mm=" *
            "$(10planned_outlet_clearance_audit.maximum_replacement_distance_cm)")
    outside_route_targets = count(axes(coverage_points, 1)) do i
        point_in_domain(route_domain,
            SVector(coverage_points[i, 1], coverage_points[i, 2], coverage_points[i, 3])) == false
    end
    route_graph_cache_path !== nothing &&
        println("Route graph cache: $(route_graph_cache_path)")
    outside_route_targets == 0 ||
        error("Coverage target legality guard failed: $(outside_route_targets) / $(size(coverage_points, 1)) sampled targets lie outside the route domain. " *
              "Target quadrature and routing must share the same physical support before growth can begin.")
    outside_route_planned = count(axes(planned_outlet_points, 1)) do i
        point_in_domain(route_domain,
            SVector(planned_outlet_points[i, 1], planned_outlet_points[i, 2],
                    planned_outlet_points[i, 3])) == false
    end
    outside_route_planned == 0 || error(
        "Planned outlet-site legality guard failed: $(outside_route_planned) / " *
        "$(size(planned_outlet_points, 1)) sites lie outside the route domain")
    write_target_demand_audit_csv(target_demand_audit_csv, target_demand_audit)
    write_planned_outlet_sites_csv(
        planned_outlet_sites_csv, planned_outlet_points)
    # This is a numerical resolvability guard, not a physiological spacing
    # law. Distinct prescribed outlets must be separated by at least the
    # shortest route-grid step; diagonal graph edges remain available.
    planned_outlet_audit = planned_outlet_coverage_audit(
        coverage_points, planned_outlet_points, growth_p95_acceptance_cm;
        use_gpu=true,
        required_minimum_separation_cm=
            required_planned_outlet_separation_cm)
    write_planned_outlet_coverage_audit_csv(
        planned_outlet_coverage_audit_csv, planned_outlet_audit)
    println("[growth-site-plan-audit] backend=$(planned_outlet_audit.backend) " *
            "p50=$(10planned_outlet_audit.p50_cm)mm " *
            "p95=$(10planned_outlet_audit.p95_cm)mm " *
            "p99=$(10planned_outlet_audit.p99_cm)mm " *
            "max=$(10planned_outlet_audit.maximum_cm)mm " *
            "target_p95=$(10planned_outlet_audit.target_p95_cm)mm " *
            "margin=$(10planned_outlet_audit.margin_cm)mm " *
            "minimum_site_separation=" *
            "$(10planned_outlet_audit.minimum_site_separation_cm)mm " *
            "required_separation=" *
            "$(10planned_outlet_audit.required_minimum_separation_cm)mm " *
            "separation_pass=$(planned_outlet_audit.separation_passed) " *
            "pass=$(planned_outlet_audit.passed) " *
            "audit_load=$(planned_outlet_audit.minimum_audit_load):" *
            "$(planned_outlet_audit.maximum_audit_load) " *
            "empty=$(planned_outlet_audit.empty_audit_cells) " *
            "seconds=$(round(planned_outlet_audit.seconds; digits=3))")
    planned_outlet_audit.passed || error(
        "Prescribed outlet plan failed its preconstruction certificate " *
        "(coverage_pass=$(planned_outlet_audit.coverage_passed), " *
        "separation_pass=$(planned_outlet_audit.separation_passed)); " *
        "no construction was started")
    graph_points = coverage_target_points_blockwise(route_domain; block_size=graph_block_size)
    println("[growth] coverage=$(size(coverage_points, 1)) graph=$(size(graph_points, 1)) frontier_batch=$(frontier_batch)")
    println("[growth] planned_outlet_sites=$(size(planned_outlet_points, 1)) " *
            "method=bcc quasi-uniform volumetric construction plan")
    flush(stdout)

    route_graph, _, growth_stats = if planned_construction_mode === :hierarchical
        length(trees) == 1 || error(
            "hierarchical construction requires the connected single-tree " *
            "arterial scaffold")
        grow_planned_hierarchy!(trees, route_domain;
            coverage_points_cm=coverage_points,
            planned_frontier_points_cm=planned_outlet_points,
            graph_points_cm=graph_points,
            graph_neighbors=graph_neighbors,
            route_shell_balance_weight=route_shell_balance_weight,
            gamma=distal_murray_gamma,
            proximal_gamma=proximal_murray_gamma,
            murray_transition_diameter_cm=murray_transition_cm,
            max_segment_length_cm=max_segment_length_cm,
            max_path_nodes=max_path_nodes,
            smooth_passes=smooth_passes,
            spline_density=spline_density,
            target_p95_distance_cm=
                growth_p95_acceptance_cm > 0.0 ?
                    growth_p95_acceptance_cm : Inf,
            max_anchor_gap_cm=max_anchor_gap_cm,
            max_terminal_snap_cm=max_terminal_snap_cm,
            use_gpu=true,
            gpu_collision_min_pairs=gpu_collision_min_pairs,
            root_anchor_candidate_count=anchor_candidate_count,
            route_graph_cache_path=route_graph_cache_path,
            checkpoint_dir=checkpoint_dir,
            checkpoint_interval_seconds=checkpoint_interval_seconds,
            checkpoint_keep=checkpoint_keep)
    else
        grow_trees_mcp!(trees, route_domain;
        coverage_points_cm=coverage_points,
        planned_frontier_points_cm=planned_outlet_points,
        graph_points_cm=graph_points,
        effective_supply_radius_cm=growth_supply_radius_cm,
        capillary_diameter_cm=growth_terminal_cm,
        max_new_branches_per_tree=branch_caps,
        adaptive_branch_caps=adaptive_branch_caps,
        graph_neighbors=graph_neighbors,
        min_frontier_separation_cm=min_frontier_separation_cm,
        max_path_nodes=max_path_nodes,
        target_p95_distance_cm=growth_p95_acceptance_cm > 0.0 ? growth_p95_acceptance_cm : Inf,
        target_max_distance_cm=Inf,
        stop_on_coverage_goal=stop_on_coverage_goal,
        minimum_predicted_terminals_for_coverage_stop=
            minimum_predicted_terminals_for_coverage_stop,
        maximum_nearest_terminal_load_for_coverage_stop=
            maximum_nearest_terminal_load_for_coverage_stop,
        max_stall_rounds=max_stall_rounds,
        stall_warmup_rounds=stall_warmup_rounds,
        stall_min_improvement_cm=stall_min_improvement_cm,
        stall_min_gap_reduction_fraction=stall_min_gap_reduction_fraction,
        frontier_batch=frontier_batch,
        frontier_refinement_rounds=frontier_refinement_rounds,
        minimum_frontier_batch=minimum_frontier_batch,
        planned_frontier_priority=planned_frontier_priority,
        planned_completion_anchor_search=planned_completion_anchor_search,
        planned_completion_ready_anchor_count=
            planned_completion_ready_anchor_count,
        construction_policy=construction_policy,
        speculative_growth_batch_size=speculative_growth_batch_size,
        gpu_growth_conflict_screening=gpu_growth_conflict_screening,
        gpu_collision_offload=gpu_collision_offload,
        gpu_collision_min_pairs=gpu_collision_min_pairs,
        gpu_source_offload_mode=gpu_source_offload_mode,
        gpu_source_activation_seconds=gpu_source_activation_seconds,
        gamma=distal_murray_gamma,
        proximal_gamma=proximal_murray_gamma,
        murray_transition_diameter_cm=murray_transition_cm,
        smooth_passes=smooth_passes,
        spline_density=spline_density,
        max_segment_length_cm=max_segment_length_cm,
        max_branch_length_cm=max_branch_length_cm,
        max_route_tortuosity=max_route_tortuosity,
        hydraulic_cost_weight=hydraulic_cost_weight,
        hydraulic_rank_candidate_factor=hydraulic_rank_candidate_factor,
        hydraulic_reference_length_cm=hydraulic_reference_length_cm,
        hydraulic_existing_path_weight=hydraulic_existing_path_weight,
        path_length_cost_weight=path_length_cost_weight,
        branchpoint_depth_cost_weight=branchpoint_depth_cost_weight,
        min_hydraulic_score_cm=min_hydraulic_score_cm,
        max_new_branch_resistance_rel=max_new_branch_resistance_rel,
        max_terminal_path_resistance_rel=max_terminal_path_resistance_rel,
        max_terminal_path_length_cm=max_terminal_path_length_cm,
        max_branchpoint_generation=max_branchpoint_generation,
        blood_viscosity_poise=blood_viscosity_poise,
        min_initial_territory_fraction=min_initial_territory_fraction,
        max_initial_territory_points_per_tree=max_initial_territory_points,
        maintain_initial_territory_floor=maintain_initial_territory_floor,
        turn_penalty=turn_penalty,
        route_shell_balance_weight=route_shell_balance_weight,
        anchor_split_range=anchor_split_range,
        terminal_bifurcation_split_fraction=terminal_bifurcation_split_fraction,
        graph_jitter_cm=graph_jitter_cm,
        snap_terminal_to_target=snap_terminal_to_target,
        max_terminal_snap_cm=max_terminal_snap_cm,
        max_anchor_gap_cm=max_anchor_gap_cm,
        use_indexed_anchor=use_indexed_anchor,
        use_astar_routing=use_astar_routing,
        frontier_candidate_factor=frontier_candidate_factor,
        component_reachability=true,
        use_gpu=true,
        tree_weights=capacity_weights,
        territory_weights=territory_distance_weights,
        precompute_target_graph_indices=true,
        max_target_graph_snap_cm=max(graph_block_size - 0.5, 0.5) *
            sqrt(sum(abs2, route_domain.spacing_cm)) + 1.0e-8,
        min_graph_largest_component_fraction=min_graph_largest_component_fraction,
        max_unclaimed_target_fraction=max_unclaimed_target_fraction,
        progress_csv_path=progress_csv_path,
        checkpoint_dir=checkpoint_dir,
        checkpoint_interval_seconds=checkpoint_interval_seconds,
        checkpoint_keep=checkpoint_keep)
    end

    write_seed_territory_audit_csv(seed_territory_audit_csv,
        growth_tree_names, growth_tree_audit_paths, growth_stats,
        branch_caps, capacity_weights, territory_distance_weights)
    stats = growth_stats["__global__"]
    stats.unserved_planned_frontiers == 0 || error(
        "Construction left $(stats.unserved_planned_frontiers) planned outlet " *
        "sites without an exact terminal transaction")
    if require_coverage_goal && !stats.coverage_goal_reached
        error("Production coverage guard failed before export: stop_reason=$(stats.stop_reason), " *
              "p95=$(stats.p95) cm, required_p95<=$(stats.target_p95_distance_cm) cm, " *
              "unused_branch_cap=$(stats.branch_cap_unfilled). The run remains diagnostic only.")
    end
    stats.branch_cap_unfilled == 0 || error(
        "Construction stopped with $(stats.branch_cap_unfilled) requested terminal " *
        "branches unbuilt (stop_reason=$(stats.stop_reason)). The partial tree is " *
        "diagnostic only; no repair or postprocessing is applied.")
    final_terminal_cm == growth_terminal_cm || error(
        "Construction-only mode requires growth at the final terminal diameter")
    for name in growth_tree_names
        assert_tree_topology!(trees[name])
        assert_growth_domain!(trees[name], route_domain;
            max_xcat_entry_gap_cm=max_anchor_gap_cm)
    end
    # Fixed XCAT segment diameters are immutable piecewise-constant inputs.
    # Topological attachment may partition a segment, but re-interpolating the
    # resulting pieces here would alter anatomy after collision planning.
    for name in growth_tree_names
        assert_tree_topology!(trees[name])
        assert_fixed_segment_capacity!(trees[name];
            gamma=distal_murray_gamma,
            proximal_gamma=proximal_murray_gamma,
            transition_diameter_cm=murray_transition_cm)
    end
    source_trees = [trees[name] for name in growth_tree_names]
    tree = merge_growth_trees(RIGHT_LEG_50UM_TREE_NAME,
        source_trees; terminal_diameter_cm=final_terminal_cm)
    artery_overlay_segments = if arterial_scaffold_mode == "connected"
        overlay_result = append_connected_fixed_overlays!(
            tree, artery_overlay_paths;
            max_connector_cm=arterial_scaffold_max_connector_cm)
        append!(scaffold_connector_audit, overlay_result.connector_audit)
        overlay_result.segments_added
    else
        append_fixed_overlays!(tree, artery_overlay_paths)
    end
    vein_overlay_segments = append_vein_overlays!(tree, vein_paths)
    arterial_roots = arterial_root_vertices(tree)
    arterial_component_count = length(arterial_roots)
    if require_single_arterial_component && arterial_component_count != 1
        error("Flow-facing arterial tree has $(arterial_component_count) disconnected arterial components " *
              "after scaffold assembly. Use VTS_ARTERIAL_SCAFFOLD_MODE=connected or inspect " *
              "the scaffold connector audit before launching a serious run.")
    end
    println("[arterial scaffold] arterial_components=$(arterial_component_count) roots=$(join(arterial_roots, ","))")
    flush(stdout)

    terminal_tag = terminal_tag_um(terminal_um)
    csv_path = joinpath(output_dir, "xcat_right_leg_corrected_$(terminal_tag)_segments.csv")
    arterial_csv_path = joinpath(output_dir, "xcat_right_leg_corrected_$(terminal_tag)_arterial_segments.csv")
    hemodynamic_csv_path = joinpath(output_dir, "xcat_right_leg_corrected_$(terminal_tag)_hemodynamic_segments.csv")
    terminal_bed_csv = joinpath(output_dir, "xcat_right_leg_corrected_$(terminal_tag)_terminal_beds.csv")
    topology_audit_csv = joinpath(output_dir, "xcat_right_leg_corrected_$(terminal_tag)_topology_audit.csv")
    terminal_path_audit_csv = joinpath(output_dir, "xcat_right_leg_corrected_$(terminal_tag)_terminal_path_audit.csv")
    root_territory_audit_csv = joinpath(output_dir, "xcat_right_leg_corrected_$(terminal_tag)_root_territory_audit.csv")
    diameter_order_audit_csv = joinpath(output_dir, "xcat_right_leg_corrected_$(terminal_tag)_diameter_order_audit.csv")
    xcat_fixed_csv = joinpath(output_dir, "xcat_right_leg_corrected_fixed_vessels.csv")
    source_tag = replace(vessel_source, "-" => "_")
    nrb_artery_csv = joinpath(output_dir, "xcat_right_leg_corrected_$(source_tag)_artery_centerlines.csv")
    nrb_vein_csv = joinpath(output_dir, "xcat_right_leg_corrected_$(source_tag)_vein_centerlines.csv")
    arterial_scaffold_audit_csv = joinpath(output_dir, "xcat_right_leg_corrected_arterial_scaffold_audit.csv")
    growth_artery_audit_csv = joinpath(output_dir, "xcat_right_leg_corrected_growth_artery_path_audit.csv")
    fixed_artery_audit_csv = joinpath(output_dir, "xcat_right_leg_corrected_fixed_artery_path_audit.csv")
    vein_audit_csv = joinpath(output_dir, "xcat_right_leg_corrected_vein_path_audit.csv")
    summary_path = joinpath(output_dir, "summary.md")
    arterial_scaffold_max_gap_cm = isempty(scaffold_connector_audit) ? nothing :
        maximum(row.gap_cm for row in scaffold_connector_audit)

    if export_full_geometry_csv
        write_growth_csv(csv_path, RIGHT_LEG_50UM_TREE_NAME, tree)
    else
        println("[export] skipped full combined geometry CSV; set VTS_EXPORT_FULL_GEOMETRY_CSV=true to write $(csv_path)")
    end
    if export_full_arterial_csv
        write_arterial_growth_csv(arterial_csv_path, RIGHT_LEG_50UM_TREE_NAME, tree)
    else
        println("[export] skipped the complete arterial geometry CSV. Any compact hemodynamic diagnostic written by this run is not a substitute. Set VTS_EXPORT_FULL_ARTERIAL_CSV=true to write $(arterial_csv_path)")
    end
    if emit_hemodynamic_csv
        println("[export-contract] writing hemodynamic diagnostics for the directly constructed tree")
        write_hemodynamic_tree_csv(hemodynamic_csv_path, RIGHT_LEG_50UM_TREE_NAME, tree;
            min_explicit_diameter_um=flow_explicit_min_diameter_um, viscosity_poise=blood_viscosity_poise)
    else
        println("[export] skipped hemodynamic CSV; set VTS_WRITE_HEMODYNAMIC_CSV=true to write $(hemodynamic_csv_path)")
    end
    if emit_terminal_bed_csv
        write_terminal_bed_audit_csv(terminal_bed_csv, RIGHT_LEG_50UM_TREE_NAME, tree;
            bed_terminal_diameter_um=terminal_bed_diameter_um,
            min_explicit_diameter_um=flow_explicit_min_diameter_um,
            terminal_bed_length_cm=terminal_bed_length_cm,
            gamma=distal_murray_gamma,
            proximal_gamma=proximal_murray_gamma,
            transition_diameter_cm=murray_transition_cm,
            viscosity_poise=blood_viscosity_poise)
    else
        println("[export] skipped terminal bed CSV; set VTS_WRITE_TERMINAL_BED_CSV=true to write $(terminal_bed_csv)")
    end
    if emit_topology_audit_csv
        write_flow_topology_audit_csv(topology_audit_csv, RIGHT_LEG_50UM_TREE_NAME, tree; viscosity_poise=blood_viscosity_poise)
    else
        println("[export] skipped topology audit CSV; set VTS_WRITE_TOPOLOGY_AUDIT_CSV=true to write $(topology_audit_csv)")
    end
    if emit_terminal_path_audit_csv
        write_terminal_path_audit_csv(terminal_path_audit_csv, RIGHT_LEG_50UM_TREE_NAME, tree;
            max_rows=terminal_path_audit_max_rows,
            include_path_segments=terminal_path_audit_include_segments,
            viscosity_poise=blood_viscosity_poise)
    else
        println("[export] skipped terminal path audit CSV; set VTS_WRITE_TERMINAL_PATH_AUDIT_CSV=true to write $(terminal_path_audit_csv)")
    end
    if emit_root_territory_audit_csv
        write_root_territory_audit_csv(root_territory_audit_csv, RIGHT_LEG_50UM_TREE_NAME, tree)
    else
        println("[export] skipped root territory audit CSV; set VTS_WRITE_ROOT_TERRITORY_AUDIT_CSV=true to write $(root_territory_audit_csv)")
    end
    if emit_diameter_order_audit_csv
        write_diameter_order_audit_csv(diameter_order_audit_csv, RIGHT_LEG_50UM_TREE_NAME, tree; viscosity_poise=blood_viscosity_poise)
    else
        println("[export] skipped diameter/order audit CSV; set VTS_WRITE_DIAMETER_ORDER_AUDIT_CSV=true to write $(diameter_order_audit_csv)")
    end
    write_xcat_seed_csv(xcat_fixed_csv, tree)
    write_xcat_paths_csv(nrb_artery_csv, fixed_artery_paths)
    write_xcat_paths_csv(nrb_vein_csv, vein_paths)
    write_arterial_scaffold_audit_csv(arterial_scaffold_audit_csv, scaffold_connector_audit)
    write_vessel_path_audit_csv(growth_artery_audit_csv, growth_artery_audit;
        mask=route_mask, origin_cm=route_origin_cm, spacing_cm=route_spacing_cm,
        paths=fixed_artery_paths)
    write_vessel_path_audit_csv(fixed_artery_audit_csv, fixed_artery_audit;
        mask=route_mask, origin_cm=route_origin_cm, spacing_cm=route_spacing_cm,
        paths=oriented_artery_paths_near)
    write_vessel_path_audit_csv(vein_audit_csv, vein_audit;
        mask=route_mask, origin_cm=route_origin_cm, spacing_cm=route_spacing_cm,
        paths=vein_paths_near)
    write_right_leg_full_summary(summary_path;
        growth_stats=growth_stats,
        branch_caps=branch_caps,
        terminal_um=terminal_um,
        target_branches=target_branches,
        planned_construction_mode=planned_construction_mode,
        planned_outlet_clearance_audit=planned_outlet_clearance_audit,
        planned_outlet_coverage_audit=planned_outlet_audit,
        require_single_arterial_component=require_single_arterial_component,
        arterial_component_count=arterial_component_count)

    println()
    println("XCAT Corrected Right-Leg $(terminal_tag) Result")
    println("  added predicted branches = $(stats.added)")
    :initial_branch_cap_total in propertynames(stats) &&
        println("  branch cap budget        = $(stats.initial_branch_cap_total)")
    :branch_cap_unfilled in propertynames(stats) &&
        println("  unused branch cap        = $(stats.branch_cap_unfilled)")
    println("  xcat structural/fixed segments exported = $(count(tree.is_xcat))")
    println("  fixed non-growth artery segments = $(artery_overlay_segments)")
    println("  fixed vein segments       = $(vein_overlay_segments)")
    println("  constructed arterial-tree segments = $(length(tree.segment_start))")
    println("  compact hemodynamic threshold = $(round(flow_explicit_min_diameter_um; digits=3)) um")
    println("  min diameter              = $(round(minimum(tree.segment_diameter_cm) * 1e4; digits=1)) um")
    println("  max diameter              = $(round(maximum(tree.segment_diameter_cm) * 10; digits=2)) mm")
    println("  p95 coverage              = $(round(stats.p95 * 10; digits=2)) mm")
    :unclaimed_targets in propertynames(stats) &&
        println("  unclaimed targets         = $(stats.unclaimed_targets)")
    println()
    println("Wrote")
    println("  $(nhdr_path)")
    println("  $(mask_raw_path)")
    println("  $(target_nhdr_path)")
    println("  $(target_mask_raw_path)")
    println("  $(route_nhdr_path)")
    println("  $(route_mask_raw_path)")
    println("  $(route_component_audit_path)")
    println("  $(target_demand_audit_csv)")
    println("  $(planned_outlet_sites_csv)")
    println("  $(planned_outlet_coverage_audit_csv)")
    println("  $(seed_territory_audit_csv)")
    println("  $(arterial_scaffold_audit_csv)")
    export_full_geometry_csv && println("  $(csv_path)")
    export_full_arterial_csv && println("  $(arterial_csv_path)")
    emit_hemodynamic_csv && println("  $(hemodynamic_csv_path)")
    emit_terminal_bed_csv && println("  $(terminal_bed_csv)")
    emit_topology_audit_csv && println("  $(topology_audit_csv)")
    emit_terminal_path_audit_csv && println("  $(terminal_path_audit_csv)")
    emit_root_territory_audit_csv && println("  $(root_territory_audit_csv)")
    emit_diameter_order_audit_csv && println("  $(diameter_order_audit_csv)")
    println("  $(xcat_fixed_csv)")
    println("  $(nrb_artery_csv)")
    println("  $(nrb_vein_csv)")
    println("  $(growth_artery_audit_csv)")
    println("  $(fixed_artery_audit_csv)")
    println("  $(vein_audit_csv)")
    println("  $(progress_csv_path)")
    checkpoint_dir !== nothing && println("  $(checkpoint_dir)")
    println("  $(summary_path)")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_right_leg_xcat_50um_gpu()
end
