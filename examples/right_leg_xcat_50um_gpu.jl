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

const RIGHT_LEG_50UM_DEFAULT_OUTPUT_DIR = joinpath(dirname(@__DIR__), "output", "xcat_right_leg_corrected_50um_full")
const RIGHT_LEG_50UM_DEFAULT_NRB_PATH = joinpath(RIGHT_LEG_TRIAL_DEFAULT_INPUT_DIR, "both_legs_1.nrb")
const RIGHT_LEG_50UM_TREE_NAME = "XCATRightLegCorrected50um"
const RIGHT_LEG_50UM_NRB_COORDINATE_SCALE = 0.1
const RIGHT_LEG_50UM_NRB_DOMAIN_VOXEL_SPACING_CM = 0.1
const RIGHT_LEG_50UM_NRB_DOMAIN_SAMPLES = (48, 48)
const RIGHT_LEG_50UM_CONSTRUCTION_QUOTA = 66
const RIGHT_LEG_50UM_EXPLICIT_TERMINAL_UM =
    8.0 * cbrt(RIGHT_LEG_50UM_CONSTRUCTION_QUOTA)
const RIGHT_LEG_50UM_MIN_EXPLICIT_ROUTED_TERMINAL_UM = 20.0
const RIGHT_LEG_50UM_TERMINAL_BED_LENGTH_CM = 0.05
const RIGHT_LEG_50UM_DISTAL_MURRAY_GAMMA = 3.0
const RIGHT_LEG_50UM_PROXIMAL_MURRAY_GAMMA = 2.0
const RIGHT_LEG_50UM_MURRAY_TRANSITION_UM = 200.0
const RIGHT_LEG_50UM_SUBDIVISION_LD_RATIO = 12.0
const RIGHT_LEG_50UM_SUBDIVISION_MAX_LD_RATIO = 25.0
const RIGHT_LEG_50UM_SUBDIVISION_CLIP_BELOW_UM = 0.0
const RIGHT_LEG_50UM_SUBDIVISION_CLIP_ORIENTATION_ATTEMPTS = 8
const RIGHT_LEG_50UM_SUBDIVISION_MODE = "demand_conditioned"
const RIGHT_LEG_50UM_GROWTH_P95_BENCHMARK = "centered_cube"
const RIGHT_LEG_50UM_MIN_STREAMED_FINAL_LEAF_FRACTION = 1.0
const RIGHT_LEG_50UM_SUBDIVIDE_XCAT_TERMINALS = false
const RIGHT_LEG_50UM_FRONTIER_BATCH = 4096
const RIGHT_LEG_50UM_GRAPH_BLOCK_SIZE = 1
const RIGHT_LEG_50UM_MIN_FRONTIER_SEPARATION_CM = 0.01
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
const RIGHT_LEG_50UM_ROUTE_REPAIR_RADIUS_VOXELS = 2
const RIGHT_LEG_50UM_ROUTE_REPAIR_PASSES = 3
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
const RIGHT_LEG_50UM_MAX_STALL_ROUNDS = 25
const RIGHT_LEG_50UM_STALL_WARMUP_ROUNDS = 25
const RIGHT_LEG_50UM_STALL_MIN_IMPROVEMENT_CM = 1.0e-5
const RIGHT_LEG_50UM_STALL_MIN_GAP_REDUCTION_FRACTION = 0.01
const RIGHT_LEG_50UM_REQUIRE_COVERAGE_GOAL = true
const RIGHT_LEG_50UM_EXTREME_EXPORT_CUTOFF_UM = 20.0
const RIGHT_LEG_50UM_EXTREME_TERMINAL_PATH_AUDIT_MAX_ROWS = 250_000
const RIGHT_LEG_50UM_VESSEL_SOURCE = "nrb"
const RIGHT_LEG_50UM_BIOLOGY_FIRST = false
const RIGHT_LEG_50UM_TARGET_BRANCH_COUNT_MODE = "final_subdivision"
const RIGHT_LEG_50UM_ALLOW_POST_GROWTH_SUBDIVISION = true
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

function parse_optional_angle_deg(value::AbstractString)
    text = lowercase(strip(String(value)))
    text in ("", "auto", "murray", "minimum_work") && return nothing
    angle_deg = parse(Float64, text)
    isfinite(angle_deg) && 0.0 <= angle_deg < 90.0 ||
        error("Subdivision branch half-angle must be in [0, 90) degrees, got `$value`")
    return angle_deg * π / 180.0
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
    default_mode = biology_first ? "explicit" : RIGHT_LEG_50UM_TARGET_BRANCH_COUNT_MODE
    mode = lowercase(strip(get(ENV, "VTS_TARGET_BRANCH_COUNT_MODE", default_mode)))
    mode in ("explicit", "final_subdivision") ||
        error("VTS_TARGET_BRANCH_COUNT_MODE must be `explicit` or `final_subdivision`, got `$mode`")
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

function subdivision_leaf_factor(growth_terminal_cm::Float64, final_terminal_cm::Float64;
                                 gamma::Float64=3.0)
    growth_terminal_cm > 0.0 || error("growth terminal diameter must be positive")
    final_terminal_cm > 0.0 || error("final terminal diameter must be positive")
    final_terminal_cm < growth_terminal_cm || return 1
    levels = murray_binary_subdivision_levels(growth_terminal_cm, final_terminal_cm; gamma=gamma)
    return 2 ^ levels
end

function demand_conditioned_subdivision_capacity(
        growth_terminal_cm::Float64, final_terminal_cm::Float64;
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        transition_diameter_cm::Float64=Inf)
    growth_terminal_cm > 0.0 || error("growth terminal diameter must be positive")
    final_terminal_cm > 0.0 || error("final terminal diameter must be positive")
    capacity = murray_terminal_capacity(
        growth_terminal_cm, final_terminal_cm;
        gamma=gamma,
        proximal_gamma=proximal_gamma,
        transition_diameter_cm=transition_diameter_cm)
    isfinite(capacity) || error("demand-conditioned terminal capacity must be finite")
    return max(1, floor(Int, capacity + 16eps(max(capacity, 1.0))))
end

function enforce_construction_quota(
        subdivision_factor::Int,
        construction_quota::Int;
        active::Bool=true)
    construction_quota > 0 || error("construction quota must be positive")
    active || return nothing
    subdivision_factor >= construction_quota || error(
        "The routed growth diameter provides hard Murray capacity " *
        "$(subdivision_factor), below declared construction quota " *
        "$(construction_quota). Set VTS_EXPLICIT_TERMINAL_UM consistently " *
        "or explicitly change VTS_CONSTRUCTION_QUOTA for a labeled " *
        "sensitivity run.")
    return nothing
end

function subdivision_chain_diameter_sum_cm(growth_terminal_cm::Float64, final_terminal_cm::Float64;
                                           gamma::Float64=3.0)
    growth_terminal_cm > 0.0 || error("growth terminal diameter must be positive")
    final_terminal_cm > 0.0 || error("final terminal diameter must be positive")
    final_terminal_cm < growth_terminal_cm || return 0.0
    levels = murray_binary_subdivision_levels(growth_terminal_cm, final_terminal_cm; gamma=gamma)
    return sum(final_terminal_cm * 2.0^(k / gamma) for k in 0:(levels - 1))
end

function resolve_subdivision_ld_ratio(value::AbstractString,
                                      growth_terminal_cm::Float64,
                                      final_terminal_cm::Float64,
                                      gamma::Float64,
                                      effective_supply_radius_cm::Float64,
                                      mean_leaf_load::Real)
    text = lowercase(strip(String(value)))
    if text in ("auto", "auto_equal_volume", "equal_volume", "equal_volume_reach")
        if !(final_terminal_cm < growth_terminal_cm) || mean_leaf_load <= 1
            return RIGHT_LEG_50UM_SUBDIVISION_LD_RATIO,
                "default; no post-growth subdivision active"
        end
        chain_diameter_sum_cm = subdivision_chain_diameter_sum_cm(growth_terminal_cm, final_terminal_cm;
            gamma=gamma)
        chain_diameter_sum_cm > 0.0 ||
            error("Cannot derive subdivision L/D ratio because Murray subdivision depth is zero")
        parent_territory_radius_cm =
            effective_supply_radius_cm * cbrt(Float64(mean_leaf_load))
        ld_ratio = parent_territory_radius_cm / chain_diameter_sum_cm
        isfinite(ld_ratio) && ld_ratio > 0.0 ||
            error("Derived nonpositive subdivision L/D ratio from equal-volume reach")
        return ld_ratio,
            "auto equal-volume reach: parent territory radius / Murray-chain diameter sum"
    end
    ld_ratio = parse(Float64, text)
    isfinite(ld_ratio) && ld_ratio > 0.0 ||
        error("VTS_SUBDIVISION_LD_RATIO must be positive, finite, or `auto_equal_volume`; got `$value`")
    return ld_ratio, "explicit VTS_SUBDIVISION_LD_RATIO"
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
                                        subdivision_factor::Int,
                                        root_diameters::Vector{Float64},
                                        growth_terminal_cm::Float64,
                                        distal_murray_gamma::Float64,
                                        proximal_murray_gamma::Float64,
                                        murray_transition_cm::Float64;
                                        minimum_routed_branches::Int=0)
    subdivision_factor > 0 || error("subdivision_factor must be positive")
    minimum_routed_branches >= 0 || error(
        "minimum_routed_branches must be nonnegative")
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
    elseif target_branch_count_mode == "explicit"
        return requested_count, requested_count
    elseif target_branch_count_mode == "final_subdivision"
        capacity_minimum = ceil(Int, requested_count / subdivision_factor)
        return max(capacity_minimum, minimum_routed_branches), requested_count
    else
        error("Unknown target branch count mode `$target_branch_count_mode`")
    end
end

function projected_final_terminal_count(target_branches::Int,
                                        subdivision_factor::Int,
                                        requested_target_count::Union{Nothing, Int},
                                        target_branch_count_mode::AbstractString,
                                        subdivision_mode::AbstractString)
    target_branches > 0 || error("target_branches must be positive")
    subdivision_factor > 0 || error("subdivision_factor must be positive")
    if target_branch_count_mode == "final_subdivision" &&
            subdivision_mode == "demand_conditioned" &&
            requested_target_count !== nothing
        return requested_target_count
    end
    return target_branches * subdivision_factor
end

function requires_exact_routed_branch_count(target_branch_count_mode::AbstractString,
                                            subdivision_mode::AbstractString,
                                            stream_subdivision_export::Bool)
    return target_branch_count_mode == "final_subdivision" &&
        !(subdivision_mode == "demand_conditioned" && stream_subdivision_export)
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
                                           total_root_capacity::Int,
                                           projected_final_terminals::Int,
                                           subdivision_factor::Int;
                                           allow_capacity_limited_target::Bool=false)
    target_branches > 0 || error("target_branches must be positive")
    total_root_capacity >= 0 || error("total_root_capacity must be nonnegative")
    projected_final_terminals > 0 || error("projected_final_terminals must be positive")
    subdivision_factor > 0 || error("subdivision_factor must be positive")

    aggregate_final_capacity = Int128(total_root_capacity) * Int128(subdivision_factor)
    aggregate_final_capacity >= projected_final_terminals || error(
        "The selected roots provide only $(aggregate_final_capacity) final-terminal capacity units " *
        "($(total_root_capacity) routed outlets x $(subdivision_factor)), below the declared " *
        "$(projected_final_terminals) final demands. No demand-conserving subdivision is possible " *
        "without violating the Murray/root-capacity law.")
    if target_branches <= total_root_capacity
        return (
            routed_branch_cap=target_branches,
            capacity_limited=false,
            aggregate_final_capacity=aggregate_final_capacity,
        )
    end

    allow_capacity_limited_target || error(
        "Requested $(target_branches) routed growth branches, but the selected roots can support only " *
        "$(total_root_capacity) at the current growth terminal diameter and Murray/root-capacity law. " *
        "Capacity-limited growth is permitted only for streamed demand-conditioned final subdivision, " *
        "where the final demand count and strict requested-cap p95 gate remain unchanged.")
    return (
        routed_branch_cap=total_root_capacity,
        capacity_limited=true,
        aggregate_final_capacity=aggregate_final_capacity,
    )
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

function assert_demand_plan_locality(plan, final_supply_radius_cm::Real)
    final_supply_radius_cm >= 0.0 ||
        error("final_supply_radius_cm must be nonnegative")
    plan.capacity_reassigned_targets == 0 || error(
        "Demand-conditioned subdivision reassigned " *
        "$(plan.capacity_reassigned_targets) target(s) away from their nearest " *
        "routed Voronoi territory. Murray capacity is a construction reserve, " *
        "not permission to transport tissue demand between territories. Increase " *
        "VTS_EXPLICIT_TERMINAL_UM while preserving VTS_MIN_ROUTED_BRANCHES.")
    tolerance_cm = 64.0 * eps(Float64) * max(Float64(final_supply_radius_cm), 1.0)
    plan.max_territory_projection_cm <= final_supply_radius_cm + tolerance_cm || error(
        "Demand-conditioned subdivision required a maximum Voronoi outlet " *
        "projection of $(round(10.0 * plan.max_territory_projection_cm; digits=6)) mm, " *
        "exceeding the declared final supply radius " *
        "$(round(10.0 * final_supply_radius_cm; digits=6)) mm. The endpoint " *
        "correction is larger than the model's final spatial-resolution scale.")
    plan.max_demand_endpoint_offset_cm <= final_supply_radius_cm + tolerance_cm || error(
        "Demand-conditioned subdivision required a maximum collision-driven " *
        "outlet displacement of " *
        "$(round(10.0 * plan.max_demand_endpoint_offset_cm; digits=6)) mm, " *
        "exceeding the declared final supply radius " *
        "$(round(10.0 * final_supply_radius_cm; digits=6)) mm.")
    return plan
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

function write_right_leg_full_summary(path::AbstractString,
                                      domain, mask_info, route_tissue_voxels::Int,
                                      route_dilation_voxels::Int,
                                      growth_artery_paths, fixed_artery_paths, vein_paths,
                                      artery_overlay_segments::Int, vein_overlay_segments::Int,
                                      tree::GrowthTree, stats;
                                      nrb_path::AbstractString,
                                      vessel_source::AbstractString,
                                      biology_first::Bool,
                                      target_branch_count_mode::AbstractString,
                                      stop_on_coverage_goal::Bool,
                                      requested_target_count::Union{Nothing, Int},
                                      allow_post_growth_subdivision::Bool,
                                      terminal_bed_mode::Bool,
                                      adaptive_branch_caps::Bool,
                                      terminal_um::Float64,
                                      growth_terminal_um::Float64,
                                      terminal_bed_diameter_um::Float64,
                                      terminal_bed_length_cm::Float64,
                                      distal_murray_gamma::Float64,
                                      proximal_murray_gamma::Float64,
                                      murray_transition_um::Float64,
                                      subdivision_factor::Int,
                                      subdivision_mode::AbstractString,
                                      subdivision_ld_ratio::Float64,
                                      subdivision_ld_ratio_source::AbstractString,
                                      subdivision_branch_half_angle_rad::Float64,
                                      subdivision_branch_half_angle_source::AbstractString,
                                      subdivision_clip_orientation_attempts::Int,
                                      subdivide_xcat_terminals::Bool,
                                      target_branches::Int,
                                      projected_final_terminals::Int,
                                      supply_radius_terminal_count::Int,
                                      target_tissue_mode::AbstractString,
                                      target_demand_mode::AbstractString,
                                      target_demand_profile::AbstractString,
                                      target_demand_weights::AbstractString,
                                      target_demand_basis::AbstractString,
                                      target_sampling_method::AbstractString,
                                      target_roi_bounds_cm,
                                      target_roi_source_voxels::Int,
                                      seed_territory_audit_csv::AbstractString,
                                      arterial_scaffold_mode::AbstractString,
                                      arterial_scaffold_max_connector_cm::Float64,
                                      arterial_scaffold_connector_count::Int,
                                      arterial_scaffold_max_gap_cm::Union{Nothing, Float64},
                                      arterial_scaffold_audit_csv::AbstractString,
                                      require_single_arterial_component::Bool,
                                      arterial_component_count::Int,
                                      flow_explicit_min_diameter_um::Float64,
                                      muscle_tissue_voxels::Int,
                                      muscle_label_count::Int,
                                      target_label_count::Int,
                                      growth_artery_count::Int,
                                      growth_artery_min_length_cm::Float64,
                                      fixed_artery_min_length_cm::Float64,
                                      fixed_vein_min_length_cm::Float64,
                                      fixed_vessel_radius_voxels::Int,
                                      route_repair_radius_voxels::Int,
                                      route_repair_passes::Int,
                                      effective_supply_radius_cm::Float64,
                                      effective_supply_radius_basis::AbstractString,
                                      growth_supply_radius_cm::Float64,
                                      growth_supply_radius_basis::AbstractString,
                                      growth_p95_acceptance_cm::Float64,
                                      growth_p95_acceptance_basis::AbstractString,
                                      route_repair_stats,
                                      growth_stats::Dict,
                                      branch_caps::Dict{String, Int},
                                      coverage_count::Int,
                                      coverage_count_basis::AbstractString,
                                      graph_count::Int,
                                      frontier_batch::Int,
                                      graph_block_size::Int,
                                      min_frontier_separation_cm::Float64,
                                      max_segment_length_cm::Float64,
                                      graph_neighbors::Int,
                                      max_path_nodes::Int,
                                      smooth_passes::Int,
                                      spline_density::Int,
                                      graph_jitter_cm::Float64,
                                      turn_penalty::Float64,
                                      route_shell_balance_weight::Float64,
                                      anchor_split_range::Tuple{Float64, Float64},
                                      terminal_bifurcation_split_fraction::Float64,
                                      snap_terminal_to_target::Bool,
                                      max_terminal_snap_cm::Float64,
                                      max_branch_length_cm::Float64,
                                      max_route_tortuosity::Float64,
                                      hydraulic_cost_weight::Float64,
                                      hydraulic_rank_candidate_factor::Int,
                                      hydraulic_reference_length_cm::Float64,
                                      hydraulic_existing_path_weight::Float64,
                                      path_length_cost_weight::Float64,
                                      branchpoint_depth_cost_weight::Float64,
                                      min_hydraulic_score_cm::Float64,
                                      max_new_branch_resistance_rel::Float64,
                                      max_terminal_path_resistance_rel::Float64,
                                      max_terminal_path_length_cm::Float64,
                                      max_branchpoint_generation::Int,
                                      blood_viscosity_poise::Float64,
                                      min_initial_territory_fraction::Float64,
                                      max_initial_territory_points::Int,
                                      maintain_initial_territory_floor::Bool,
                                      max_stall_rounds::Int,
                                      stall_warmup_rounds::Int,
                                      stall_min_improvement_cm::Float64,
                                      stall_min_gap_reduction_fraction::Float64,
                                      require_coverage_goal::Bool,
                                      full_geometry_exported::Bool,
                                      full_arterial_exported::Bool,
                                      stream_subdivision_export::Bool,
                                      min_streamed_final_leaf_fraction::Float64,
                                      streamed_final_leaf_terminals::Union{Nothing, Int},
                                      streamed_boundary_steered::Union{Nothing, Int},
                                      streamed_boundary_shortened::Union{Nothing, Int},
                                      streamed_unplaceable_branches::Union{Nothing, Int},
                                      streamed_legal_target_fallbacks::Union{Nothing, Int},
                                      streamed_graph_routed_groups::Union{Nothing, Int},
                                      streamed_graph_waypoint_segments::Union{Nothing, Int},
                                      streamed_collision_offset_routes::Union{Nothing, Int},
                                      streamed_displaced_demand_endpoints::Union{Nothing, Int},
                                      streamed_compact_lumen_territory_exceptions::Union{Nothing, Int},
                                      streamed_compact_lumen_subvoxel_routes::Union{Nothing, Int},
                                      streamed_territory_projected_demand_endpoints::Union{Nothing, Int},
                                      streamed_total_terminal_capacity::Union{Nothing, Int128},
                                      streamed_capacity_spare::Union{Nothing, Int128},
                                      streamed_capacity_reassigned_targets::Union{Nothing, Int},
                                      streamed_assignment_candidate_count::Union{Nothing, Int},
                                      streamed_assignment_proposals::Union{Nothing, Int},
                                      streamed_max_assignment_distance_cm::Union{Nothing, Float64},
                                      streamed_max_collision_offset_cm::Union{Nothing, Float64},
                                      streamed_max_demand_endpoint_offset_cm::Union{Nothing, Float64},
                                      streamed_max_territory_projection_cm::Union{Nothing, Float64},
                                      streamed_arterial_rows::Union{Nothing, Int},
                                      streamed_arterial_logical_generated::Union{Nothing, Int},
                                      streamed_arterial_physical_generated::Union{Nothing, Int},
                                      topology_audit_min_diameter_um::Float64,
                                      terminal_path_audit_max_rows::Union{Nothing, Int},
                                      terminal_path_audit_include_segments::Bool,
                                      max_anchor_gap_cm::Float64,
                                      coverage_multiplier::Float64,
                                      use_indexed_anchor::Bool,
                                      use_astar_routing::Bool,
                                      frontier_candidate_factor::Int,
                                      started_at,
                                      finished_at)
    ext_cm = (mask_info.hi_cm .- mask_info.lo_cm) .+ domain.spacing_cm
    xcat_segments = count(tree.is_xcat)
    grown_segments = length(tree.segment_start) - xcat_segments
    growth_surfaces = Set(path.surface for path in growth_artery_paths)
    fixed_non_growth_artery_paths = [path for path in fixed_artery_paths if !(path.surface in growth_surfaces)]
    route_repair_values = collect(values(route_repair_stats))
    route_repair_count = sum((stat.repaired for stat in route_repair_values); init=0)
    route_repair_skipped = sum((stat.skipped for stat in route_repair_values); init=0)
    route_repair_max_shift_cm = isempty(route_repair_values) ? 0.0 :
        maximum(stat.max_shift_cm for stat in route_repair_values)
    open(path, "w") do io
        println(io, "# XCAT Corrected Right-Leg GPU Run")
        println(io)
        println(io, "- Started: $(started_at)")
        println(io, "- Finished: $(finished_at)")
        println(io, "- XCAT NRB anatomy and vessel geometry: $(nrb_path)")
        println(io, "- XCAT raw/NRRD label volumes: not read; anatomy, targets, routing, and fixed vessels come from the NRB.")
        println(io, "- Derived viewer/debug masks: `.nhdr` + `.raw` files are generated from the NRB domains after parsing.")
        println(io, "- Artery source: XCAT NRB grouped surface centerlines: arteries_rleg")
        println(io, "- Vein source: XCAT NRB grouped surface centerlines: veins_rleg")
        println(io, "- Domain source: XCAT NRB grouped surfaces")
        println(io, "- Biology-first mode: $(biology_first)")
        println(io, "- Target dims: $(size(domain.mask))")
        println(io, "- Foreground right-leg muscle/foot-muscle voxels: $(muscle_tissue_voxels)")
        println(io, "- Muscle surface count: $(muscle_label_count)")
        println(io, "- Growth target tissue mode: $(target_tissue_mode)")
        if target_tissue_mode == "muscle"
            println(io, "- Growth target mask: right-leg skeletal/foot muscle NRB surfaces only. The route mask can still include soft tissue corridors.")
        else
            println(io, "- Growth target mask: right-leg soft-tissue NRB envelope surfaces (`leg_right` and `foot_right*`).")
        end
        println(io, "- Growth target tissue voxels: $(mask_info.foreground)")
        println(io, "- Growth target surface count: $(target_label_count)")
        println(io, "- Growth target demand mode: $(target_demand_mode)")
        println(io, "- Growth target demand profile: $(target_demand_profile)")
        println(io, "- Growth target demand weights: $(target_demand_weights)")
        println(io, "- Growth target demand basis: $(target_demand_basis)")
        println(io, "- Growth target sampling method: $(target_sampling_method)")
        println(io, "- Growth target ROI bounds: " * (target_roi_bounds_cm === nothing ?
            "full target domain" : "$(target_roi_bounds_cm.lo) -> $(target_roi_bounds_cm.hi) cm"))
        println(io, "- Growth target ROI retained voxels: $(mask_info.foreground)/$(target_roi_source_voxels)")
        println(io, "- Seed territory audit CSV: $(seed_territory_audit_csv)")
        println(io, "- Arterial scaffold mode: $(arterial_scaffold_mode)")
        println(io, "- Selected artery centerline paths for growth: $(growth_artery_count)")
        println(io, "- Arterial scaffold connector gap limit: $(round(arterial_scaffold_max_connector_cm * 10; digits=3)) mm")
        println(io, "- Arterial scaffold inferred connectors: $(arterial_scaffold_connector_count)")
        println(io, "- Arterial scaffold maximum inferred connector gap: " *
            (arterial_scaffold_max_gap_cm === nothing ? "none" :
             "$(round(arterial_scaffold_max_gap_cm * 10; digits=3)) mm"))
        println(io, "- Arterial scaffold audit CSV: $(arterial_scaffold_audit_csv)")
        println(io, "- Flow-facing arterial components after assembly: $(arterial_component_count)")
        println(io, "- Require single arterial component: $(require_single_arterial_component)")
        println(io, "- Routing mask: right-leg soft-tissue NRB envelope with fixed NRB vessels marked in")
        println(io, "- Routing tissue voxels: $(route_tissue_voxels)")
        println(io, "- Target extent: $(round(ext_cm[1]; digits=2)) x $(round(ext_cm[2]; digits=2)) x $(round(ext_cm[3]; digits=2)) cm")
        @printf(io, "- Fixed vessel proximity filter: kept path sections within %.1f mm of the soft target mask\n",
            MAX_FIXED_VESSEL_DISTANCE_TO_MUSCLE_CM * 10.0)
        @printf(io, "- Active artery growth seed min length: %.2f mm\n", growth_artery_min_length_cm * 10.0)
        @printf(io, "- Fixed artery structural export min length: %.2f mm\n", fixed_artery_min_length_cm * 10.0)
        @printf(io, "- Fixed vein export min length: %.2f mm\n", fixed_vein_min_length_cm * 10.0)
        println(io, "- Fixed artery/vein route-mask radius: $(fixed_vessel_radius_voxels) voxel(s)")
        println(io, "- Post-growth route repair search radius: $(route_repair_radius_voxels) voxel(s)")
        println(io, "- Post-growth route repair pass limit: $(route_repair_passes)")
        println(io, "- Final terminal branch diameter: $(round(terminal_um; digits=3)) um")
        println(io, "- Explicit routed-growth terminal diameter: $(round(growth_terminal_um; digits=3)) um")
        println(io, "- Terminal microvascular bed mode: $(terminal_bed_mode)")
        if terminal_bed_mode
            println(io, "- Terminal bed diameter represented as lumped/collapsed beds: $(round(terminal_bed_diameter_um; digits=3)) um")
            println(io, "- Terminal bed characteristic length for sidecar resistance audit: $(round(terminal_bed_length_cm * 10; digits=3)) mm")
        end
        println(io, "- Diameter law distal gamma: $(round(distal_murray_gamma; digits=3))")
        println(io, "- Diameter law proximal/conduit gamma: $(round(proximal_murray_gamma; digits=3))")
        println(io, "- Diameter law transition: $(round(murray_transition_um; digits=3)) um")
        println(io, "- Post-growth subdivision terminal multiplier: $(subdivision_factor)")
        println(io, "- Post-growth subdivision geometry mode: $(subdivision_mode)")
        if subdivision_mode == "demand_conditioned"
            println(io, "- Post-growth subdivision L/D ratio: not used by demand-conditioned geometry")
            println(io, "- Post-growth subdivision branch half-angle: not used by demand-conditioned geometry")
        else
            println(io, "- Post-growth subdivision L/D ratio: $(round(subdivision_ld_ratio; digits=3))")
            println(io, "- Post-growth subdivision L/D ratio source: $(subdivision_ld_ratio_source)")
            println(io, "- Post-growth subdivision branch half-angle: " *
                "$(round(subdivision_branch_half_angle_rad * 180.0 / π; digits=3)) deg ($(subdivision_branch_half_angle_source))")
        end
        println(io, "- Post-growth subdivision clip orientation attempts: $(subdivision_clip_orientation_attempts)")
        println(io, "- Post-growth subdivision allowed: $(allow_post_growth_subdivision)")
        println(io, "- Subdivide fixed XCAT-only terminal outlets: $(subdivide_xcat_terminals)")
        println(io, "- Target branch count mode: $(target_branch_count_mode)")
        println(io, "- Stop growth when coverage first passes: $(stop_on_coverage_goal)")
        println(io, "- Requested target count: $(requested_target_count === nothing ? "auto" : string(requested_target_count))")
        println(io, "- Projected final terminal count: $(projected_final_terminals)")
        println(io, "- Supply-radius terminal count: $(supply_radius_terminal_count)")
        println(io, "- Adaptive territory branch caps: $(adaptive_branch_caps)")
        println(io, "- Compact routed-scaffold hemodynamic threshold: $(round(flow_explicit_min_diameter_um; digits=3)) um")
        println(io, "- Complete FlowSim geometry input: the full arterial segment CSV. In streamed subdivision runs it includes every materialized distal row.")
        println(io, "- Hemodynamic and topology CSV scope: compact routed scaffold only; streamed post-growth subdivision rows are excluded, so these files are diagnostics rather than a complete 8 um flow network.")
        println(io, "- Combined geometry CSV scope: compact arterial scaffold plus fixed XCAT veins for visualization/reference; it is not an arterial FlowSim input.")
        println(io, "- Full combined segment CSV exported: $(full_geometry_exported)")
        println(io, "- Full arterial segment CSV exported: $(full_arterial_exported)")
        println(io, "- Streamed post-growth arterial subdivision export: $(stream_subdivision_export)")
        println(io, "- Minimum streamed final leaf fraction: $(round(min_streamed_final_leaf_fraction; digits=3))")
        if streamed_final_leaf_terminals !== nothing
            println(io, "- Streamed actual final leaf terminals after domain constraints: $(streamed_final_leaf_terminals)")
            println(io, "- Streamed actual/projected final leaf fraction: " *
                "$(round(streamed_final_leaf_terminals / max(projected_final_terminals, 1); digits=6))")
            println(io, "- Streamed boundary-steered bifurcations: $(streamed_boundary_steered)")
            println(io, "- Streamed boundary-shortened branches: $(streamed_boundary_shortened)")
            println(io, "- Streamed unplaceable branches: $(streamed_unplaceable_branches)")
            println(io, "- Streamed centroid-nearest legal-target fallbacks: $(streamed_legal_target_fallbacks)")
            println(io, "- Streamed nonconvex groups routed on the route graph: $(streamed_graph_routed_groups)")
            println(io, "- Streamed graph-routing waypoint segments: $(streamed_graph_waypoint_segments)")
            println(io, "- Streamed subvoxel collision-offset routes: $(streamed_collision_offset_routes)")
            println(io, "- Streamed collision-displaced demand endpoints: $(streamed_displaced_demand_endpoints)")
            println(io, "- Streamed compact-lumen territory exceptions: $(streamed_compact_lumen_territory_exceptions)")
            println(io, "- Streamed compact-lumen local subvoxel routes: $(streamed_compact_lumen_subvoxel_routes)")
            println(io, "- Streamed minimum-displacement Voronoi-projected outlets: $(streamed_territory_projected_demand_endpoints)")
            println(io, "- Streamed hard Murray terminal capacity: $(streamed_total_terminal_capacity)")
            println(io, "- Streamed unused hard Murray capacity: $(streamed_capacity_spare)")
            println(io, "- Streamed demands reassigned from their nearest terminal by capacity matching: $(streamed_capacity_reassigned_targets)")
            println(io, "- Streamed exact nearest-terminal candidate count used by matching: $(streamed_assignment_candidate_count)")
            println(io, "- Streamed deferred-acceptance proposals: $(streamed_assignment_proposals)")
            println(io, "- Streamed maximum assigned demand-to-terminal distance: $(round(streamed_max_assignment_distance_cm * 10; digits=6)) mm")
            println(io, "- Streamed maximum collision offset: $(round(streamed_max_collision_offset_cm * 10; digits=4)) mm")
            println(io, "- Streamed maximum Voronoi outlet projection: $(round(streamed_max_territory_projection_cm * 10; digits=6)) mm")
            println(io, "- Streamed maximum demand-endpoint offset: $(round(streamed_max_demand_endpoint_offset_cm * 10; digits=4)) mm")
        end
        if streamed_arterial_rows !== nothing
            println(io, "- Streamed arterial CSV rows: $(streamed_arterial_rows)")
            println(io, "- Streamed logical subdivision segments: $(streamed_arterial_logical_generated)")
            println(io, "- Streamed physical rows after L/D splitting: $(streamed_arterial_physical_generated)")
        end
        @printf(io, "- Topology audit minimum grown-segment diameter: %.3f um\n", topology_audit_min_diameter_um)
        println(io, "- Terminal-path audit max rows: " *
            (terminal_path_audit_max_rows === nothing ? "all" : string(terminal_path_audit_max_rows)))
        println(io, "- Terminal-path audit includes full segment chains: $(terminal_path_audit_include_segments)")
        println(io, "- Target added routed-growth branches: $(target_branches)")
        println(io, "- Projected final terminal count after subdivision: $(projected_final_terminals)")
        if :initial_branch_cap_total in propertynames(stats)
            println(io, "- Initial branch-cap budget: $(stats.initial_branch_cap_total)")
            println(io, "- Final branch-cap total after adaptation: $(stats.branch_cap_total)")
            println(io, "- Unused branch cap at finish: $(stats.branch_cap_unfilled)")
        end
        println(io, "- Active artery centerline paths selected for scaffold/growth: $(growth_artery_count)")
        println(io, "- Growth seed paths are oriented with the higher-z endpoint as the proximal/root side.")
        println(io, "- Seed capacity uses the maximum diameter in the first 8 proximal points, not the full-path maximum.")
        if arterial_scaffold_mode == "connected"
            println(io, "- Connected scaffold mode treats the selected artery paths as one rooted arterial inlet; growth capacity is evaluated from that root diameter.")
        else
            println(io, "- Independent scaffold mode treats each selected artery path as a separate rooted inlet.")
        end
        println(io, "- Growth capacity is distributed by proximal diameter cubed across active rooted tree(s); territory distance weighting uses proximal diameter, so tissue-volume prior scales with diameter cubed rather than diameter to the ninth.")
        println(io, "- Component reachability: enabled; tissue targets can be claimed only by seeds connected through the legal route graph.")
        if target_tissue_mode == "muscle"
            println(io, "- Coverage targets are sampled from the NRB muscle target domain.")
        else
            println(io, "- Coverage targets are sampled from NRB muscle and soft-envelope domains according to the demand audit.")
        end
        final_branch_caps = Dict(
            name => _stat_value(growth_stats[name], :branch_cap, get(branch_caps, name, 0))
            for name in sort(collect(keys(branch_caps))))
        println(io, "- Initial per-seed branch caps: " *
            join(["$(name)=$(branch_caps[name])" for name in sort(collect(keys(branch_caps)))], ", "))
        println(io, "- Final per-seed branch caps after adaptation: " *
            join(["$(name)=$(final_branch_caps[name])" for name in sort(collect(keys(final_branch_caps)))], ", "))
        println(io, "- Coverage points: $(coverage_count)")
        println(io, "- Coverage point basis: $(coverage_count_basis)")
        println(io, "- Coverage multiplier: $(round(coverage_multiplier; digits=3))")
        println(io, "- Final-geometry supply radius: $(round(effective_supply_radius_cm * 10; digits=3)) mm ($(effective_supply_radius_basis))")
        println(io, "- Routed-growth supply radius: $(round(growth_supply_radius_cm * 10; digits=3)) mm ($(growth_supply_radius_basis))")
        println(io, "- Routed-growth p95 acceptance distance: $(round(growth_p95_acceptance_cm * 10; digits=3)) mm ($(growth_p95_acceptance_basis))")
        println(io, "- Graph points: $(graph_count)")
        if :graph_components in propertynames(stats)
            println(io, "- Route graph components: $(stats.graph_components)")
            println(io, "- Route graph largest component: $(stats.graph_largest_component_nodes) nodes ($(round(100 * stats.graph_largest_component_fraction; digits=2))%)")
            println(io, "- Route graph isolated nodes: $(stats.graph_isolated_nodes)")
            println(io, "- Route graph edges: $(stats.graph_edges)")
        end
        if :unclaimed_targets in propertynames(stats)
            println(io, "- Unclaimed growth targets after reachability filtering: $(stats.unclaimed_targets)")
        end
        println(io, "- Graph block size: $(graph_block_size)")
        println(io, "- Frontier batch: $(frontier_batch)")
        println(io, "- Minimum frontier separation: $(round(min_frontier_separation_cm * 10; digits=3)) mm")
        println(io, "- Maximum segment length: $(round(max_segment_length_cm * 10; digits=3)) mm")
        if isfinite(max_branch_length_cm)
            println(io, "- Maximum added branch route length: $(round(max_branch_length_cm * 10; digits=3)) mm")
        else
            println(io, "- Maximum added branch route length: unbounded")
        end
        if isfinite(max_route_tortuosity)
            println(io, "- Maximum added branch route tortuosity: $(round(max_route_tortuosity; digits=3))")
        else
            println(io, "- Maximum added branch route tortuosity: unbounded")
        end
        println(io, "- Hydraulic candidate cost weight: $(hydraulic_cost_weight)")
        println(io, "- Hydraulic candidate ranking factor: $(hydraulic_rank_candidate_factor)")
        println(io, "- Hydraulic reference length: $(round(hydraulic_reference_length_cm * 10; digits=3)) mm")
        println(io, "- Hydraulic existing-path weight: $(hydraulic_existing_path_weight)")
        println(io, "- Terminal path length cost weight: $(path_length_cost_weight)")
        println(io, "- Branchpoint depth cost weight: $(branchpoint_depth_cost_weight)")
        println(io, "- Minimum hydraulic score: $(round(min_hydraulic_score_cm * 10; digits=3)) mm")
        println(io, "- Maximum new-branch resistance relative to reference: " *
            (isfinite(max_new_branch_resistance_rel) ? string(round(max_new_branch_resistance_rel; digits=3)) : "unbounded"))
        println(io, "- Maximum terminal-path resistance relative to reference: " *
            (isfinite(max_terminal_path_resistance_rel) ? string(round(max_terminal_path_resistance_rel; digits=3)) : "unbounded"))
        println(io, "- Maximum terminal path length: " *
            (isfinite(max_terminal_path_length_cm) ? "$(round(max_terminal_path_length_cm * 10; digits=3)) mm" : "unbounded"))
        println(io, "- Maximum branchpoint generation: " *
            (max_branchpoint_generation < typemax(Int) ? string(max_branchpoint_generation) : "unbounded"))
        println(io, "- Blood viscosity for hydraulic diagnostics: $(blood_viscosity_poise) P")
        println(io, "- Minimum initial territory bootstrap fraction: $(min_initial_territory_fraction)")
        println(io, "- Maximum initial territory bootstrap points per seed: $(max_initial_territory_points)")
        println(io, "- Maintain initial territory floor after bootstrap: $(maintain_initial_territory_floor)")
        println(io, "- Stall stop rounds: $(max_stall_rounds) (0 = disabled)")
        println(io, "- Stall warmup rounds: $(stall_warmup_rounds)")
        println(io, "- Stall minimum cumulative improvement: $(stall_min_improvement_cm) cm")
        println(io, "- Stall minimum remaining-gap reduction fraction: $(stall_min_gap_reduction_fraction)")
        println(io, "- Require coverage goal before production export: $(require_coverage_goal)")
        println(io, "- Graph neighbors: $(graph_neighbors)")
        println(io, "- Maximum path nodes: $(max_path_nodes)")
        println(io, "- Route smoothing passes: $(smooth_passes) (0 = preserve graph polyline)")
        println(io, "- Route spline density: $(spline_density) (1 = preserve graph polyline)")
        println(io, "- Graph jitter: $(round(graph_jitter_cm * 10; digits=3)) mm")
        println(io, "- Route turn penalty: $(turn_penalty) (dimensionless numerical smoothness regularizer; 0 = pure graph path cost)")
        println(io, "- Route shell-balance weight: $(route_shell_balance_weight) (dimensionless geometric regularizer; 0 = pure graph path cost)")
        println(io, "- Anchor split range: [$(anchor_split_range[1]), $(anchor_split_range[2])] (dimensionless segment fraction; default allows any true interior point)")
        println(io, "- Terminal bifurcation split fraction: $(terminal_bifurcation_split_fraction) (0.5 = symmetric no-prior split)")
        println(io, "- Snap terminal to target: $(snap_terminal_to_target)")
        println(io, "- Maximum terminal snap: $(round(max_terminal_snap_cm * 10; digits=3)) mm")
        println(io, "- Maximum external free-space entry gap beyond parent lumen: $(round(max_anchor_gap_cm * 10; digits=3)) mm")
        println(io, "- Indexed anchor lookup: $(use_indexed_anchor)")
        println(io, "- A* routing: $(use_astar_routing)")
        println(io, "- Frontier candidate factor: $(frontier_candidate_factor)")
        @printf(io, "- Post-growth route repairs: %d repaired, %d skipped, max shift %.3f mm\n",
            route_repair_count, route_repair_skipped, route_repair_max_shift_cm * 10.0)
        println(io)
        println(io, "## XCAT Artery Growth Seeds")
        println(io)
        for artery_path in growth_artery_paths
            @printf(io, "- %s (growth seed): %d points, %.2f mm length, %.2f-%.2f mm diameter, %.2f mm proximal capacity diameter, root z %.2f cm\n",
                artery_path.surface, length(artery_path.points),
                path_length_cm(artery_path) * 10.0,
                minimum(artery_path.diameters_cm) * 10.0,
                maximum(artery_path.diameters_cm) * 10.0,
                proximal_root_diameter_cm(artery_path) * 10.0,
                first(artery_path.points)[3])
        end
        println(io, "- Fixed non-growth XCAT artery segments exported after growth: $(artery_overlay_segments)")
        println(io, "- All retained fixed artery paths are admitted to the route mask before growth. Non-growth arteries are fixed structural exports, not prediction seeds.")
        if arterial_scaffold_mode == "connected"
            println(io, "- Inferred scaffold connectors join nearby selected NRB artery centerline pieces into one rooted arterial graph before growth; every connector is listed in the scaffold audit CSV.")
        else
            println(io, "- No scaffold connector segments were created between NRB artery paths in independent mode.")
        end
        println(io)
        println(io, "## Fixed Non-growth XCAT Arteries")
        println(io)
        for artery_path in fixed_non_growth_artery_paths
            @printf(io, "- %s: %d points, %.2f mm length, %.2f-%.2f mm diameter, %.2f mm proximal capacity diameter\n",
                artery_path.surface, length(artery_path.points),
                path_length_cm(artery_path) * 10.0,
                minimum(artery_path.diameters_cm) * 10.0,
                maximum(artery_path.diameters_cm) * 10.0,
                proximal_root_diameter_cm(artery_path) * 10.0)
        end
        println(io)
        println(io, "## Fixed XCAT Veins")
        println(io)
        for vein_path in vein_paths
            @printf(io, "- %s: %d points, %.2f mm length, %.2f-%.2f mm diameter\n",
                vein_path.surface, length(vein_path.points),
                path_length_cm(vein_path) * 10.0,
                minimum(vein_path.diameters_cm) * 10.0,
                maximum(vein_path.diameters_cm) * 10.0)
        end
        println(io, "- Fixed vein segments exported after arterial growth: $(vein_overlay_segments)")
        println(io)
        println(io, "## Growth Result")
        println(io)
        println(io, "- Added predicted branches: $(stats.added)")
        println(io, "- XCAT structural artery seed + fixed vein segments exported: $(xcat_segments)")
        println(io, "- Predicted/grown segments exported: $(grown_segments)")
        println(io, "- Total segments exported: $(length(tree.segment_start))")
        println(io, "- Terminal vertices exported: $(count(v -> isempty(v), tree.children))")
        println(io, "- Minimum displayed diameter: $(round(minimum(tree.segment_diameter_cm) * 1e4; digits=1)) um")
        println(io, "- Maximum displayed diameter: $(round(maximum(tree.segment_diameter_cm) * 10; digits=2)) mm")
        println(io, "- Coverage p50 before fixed-vein export: $(round(stats.p50 * 10; digits=2)) mm")
        println(io, "- Coverage p95 before fixed-vein export: $(round(stats.p95 * 10; digits=2)) mm")
        println(io, "- Coverage max before fixed-vein export: $(round(stats.max * 10; digits=2)) mm")
        println(io)
        println(io, "This run uses XCAT NRB tissue surfaces and NRB vessel centerlines. Retained arteries are split into active growth seeds and fixed structural exports, and every retained fixed vessel is marked into the NRB route mask before graph construction. Fixed XCAT veins are exported for downstream use, but they do not seed arterial growth because the arterial and venous trees are physiologically separate.")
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
    frontier_batch = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : RIGHT_LEG_50UM_FRONTIER_BATCH
    graph_block_size = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : RIGHT_LEG_50UM_GRAPH_BLOCK_SIZE
    min_frontier_separation_spec = length(ARGS) >= 7 ? ARGS[7] :
        string(RIGHT_LEG_50UM_MIN_FRONTIER_SEPARATION_CM)
    min_frontier_separation_cm = lowercase(strip(min_frontier_separation_spec)) == "auto" ?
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
    stop_on_coverage_goal = target_branch_count_mode != "final_subdivision"
    allow_post_growth_subdivision = parse_bool_arg(get(ENV, "VTS_ALLOW_POST_GROWTH_SUBDIVISION",
        biology_first ? "false" : string(RIGHT_LEG_50UM_ALLOW_POST_GROWTH_SUBDIVISION)))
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
    max_stall_rounds = parse(Int, get(ENV, "VTS_MAX_STALL_ROUNDS", string(RIGHT_LEG_50UM_MAX_STALL_ROUNDS)))
    stall_warmup_rounds = parse(Int, get(ENV, "VTS_STALL_WARMUP_ROUNDS", string(RIGHT_LEG_50UM_STALL_WARMUP_ROUNDS)))
    stall_min_improvement_cm = parse(Float64, get(ENV, "VTS_STALL_MIN_IMPROVEMENT_CM", string(RIGHT_LEG_50UM_STALL_MIN_IMPROVEMENT_CM)))
    stall_min_gap_reduction_fraction = parse(Float64, get(ENV, "VTS_STALL_MIN_GAP_REDUCTION_FRACTION", string(RIGHT_LEG_50UM_STALL_MIN_GAP_REDUCTION_FRACTION)))
    require_coverage_goal = parse_bool_arg(get(ENV, "VTS_REQUIRE_COVERAGE_GOAL", string(RIGHT_LEG_50UM_REQUIRE_COVERAGE_GOAL)))
    route_repair_radius_voxels = parse(Int, get(ENV, "VTS_ROUTE_REPAIR_RADIUS_VOXELS", string(RIGHT_LEG_50UM_ROUTE_REPAIR_RADIUS_VOXELS)))
    route_repair_passes = parse(Int, get(ENV, "VTS_ROUTE_REPAIR_PASSES", string(RIGHT_LEG_50UM_ROUTE_REPAIR_PASSES)))
    allow_posthoc_route_repair = parse_bool_arg(get(ENV, "VTS_ALLOW_POSTHOC_ROUTE_REPAIR", "false"))
    max_stall_rounds >= 0 || error("VTS_MAX_STALL_ROUNDS must be nonnegative")
    stall_warmup_rounds >= 0 || error("VTS_STALL_WARMUP_ROUNDS must be nonnegative")
    stall_min_improvement_cm >= 0.0 || error("VTS_STALL_MIN_IMPROVEMENT_CM must be nonnegative")
    0.0 <= stall_min_gap_reduction_fraction <= 1.0 ||
        error("VTS_STALL_MIN_GAP_REDUCTION_FRACTION must be in [0, 1]")
    max_stall_rounds > 0 && stall_min_improvement_cm == 0.0 && stall_min_gap_reduction_fraction == 0.0 &&
        error("Enabled stall stopping requires a positive absolute improvement or remaining-gap reduction threshold")
    route_repair_radius_voxels >= 0 || error("VTS_ROUTE_REPAIR_RADIUS_VOXELS must be nonnegative")
    route_repair_passes >= 1 || error("VTS_ROUTE_REPAIR_PASSES must be at least 1")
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
    explicit_terminal_default = biology_first ?
        string(max(terminal_um, min_explicit_routed_terminal_um)) :
        string(RIGHT_LEG_50UM_EXPLICIT_TERMINAL_UM)
    explicit_terminal_um = parse(Float64, get(ENV, "VTS_EXPLICIT_TERMINAL_UM", explicit_terminal_default))
    construction_quota = parse(Int, get(ENV, "VTS_CONSTRUCTION_QUOTA",
        string(RIGHT_LEG_50UM_CONSTRUCTION_QUOTA)))
    terminal_bed_diameter_um = parse(Float64, get(ENV, "VTS_TERMINAL_BED_DIAMETER_UM", string(terminal_um)))
    terminal_bed_length_cm = parse(Float64, get(ENV, "VTS_TERMINAL_BED_LENGTH_CM", string(RIGHT_LEG_50UM_TERMINAL_BED_LENGTH_CM)))
    flow_explicit_min_default = biology_first ? string(explicit_terminal_um) : string(RIGHT_LEG_50UM_FLOW_EXPLICIT_MIN_DIAMETER_UM)
    flow_explicit_min_diameter_um = parse(Float64, get(ENV, "VTS_FLOW_EXPLICIT_MIN_DIAMETER_UM", flow_explicit_min_default))
    distal_murray_gamma = parse(Float64, get(ENV, "VTS_DISTAL_MURRAY_GAMMA",
        get(ENV, "VTS_MURRAY_GAMMA", string(RIGHT_LEG_50UM_DISTAL_MURRAY_GAMMA))))
    proximal_murray_gamma = parse(Float64, get(ENV, "VTS_PROXIMAL_MURRAY_GAMMA", string(RIGHT_LEG_50UM_PROXIMAL_MURRAY_GAMMA)))
    murray_transition_um = parse(Float64, get(ENV, "VTS_MURRAY_TRANSITION_UM", string(RIGHT_LEG_50UM_MURRAY_TRANSITION_UM)))
    subdivision_ld_ratio_spec = get(ENV, "VTS_SUBDIVISION_LD_RATIO", string(RIGHT_LEG_50UM_SUBDIVISION_LD_RATIO))
    subdivision_mode = lowercase(strip(get(ENV, "VTS_SUBDIVISION_MODE", RIGHT_LEG_50UM_SUBDIVISION_MODE)))
    subdivision_mode in ("demand_conditioned", "symmetric_murray") ||
        error("VTS_SUBDIVISION_MODE must be demand_conditioned or symmetric_murray")
    growth_p95_benchmark_default = target_branch_count_mode == "final_subdivision" &&
        subdivision_mode == "demand_conditioned" ?
        RIGHT_LEG_50UM_GROWTH_P95_BENCHMARK : "equal_sphere"
    growth_p95_benchmark = lowercase(strip(get(ENV, "VTS_GROWTH_P95_BENCHMARK",
        growth_p95_benchmark_default)))
    growth_p95_benchmark in ("equal_sphere", "centered_cube") ||
        error("VTS_GROWTH_P95_BENCHMARK must be equal_sphere or centered_cube")
    subdivision_max_ld_ratio = parse(Float64, get(ENV, "VTS_SUBDIVISION_MAX_LD_RATIO", string(RIGHT_LEG_50UM_SUBDIVISION_MAX_LD_RATIO)))
    subdivision_max_ld_ratio >= 0.0 || error("VTS_SUBDIVISION_MAX_LD_RATIO must be nonnegative")
    subdivision_clip_below_um = parse(Float64, get(ENV, "VTS_SUBDIVISION_CLIP_BELOW_UM", string(RIGHT_LEG_50UM_SUBDIVISION_CLIP_BELOW_UM)))
    subdivision_clip_orientation_attempts = parse(Int, get(ENV, "VTS_SUBDIVISION_CLIP_ORIENTATION_ATTEMPTS", string(RIGHT_LEG_50UM_SUBDIVISION_CLIP_ORIENTATION_ATTEMPTS)))
    subdivision_clip_orientation_attempts >= 1 || error("VTS_SUBDIVISION_CLIP_ORIENTATION_ATTEMPTS must be at least 1")
    subdivision_branch_half_angle = parse_optional_angle_deg(get(ENV, "VTS_SUBDIVISION_BRANCH_HALF_ANGLE_DEG", "murray"))
    resolved_subdivision_branch_half_angle = subdivision_branch_half_angle === nothing ?
        murray_symmetric_branch_half_angle(gamma=distal_murray_gamma) :
        subdivision_branch_half_angle
    subdivide_xcat_terminals = parse_bool_arg(get(ENV, "VTS_SUBDIVIDE_XCAT_TERMINALS", string(RIGHT_LEG_50UM_SUBDIVIDE_XCAT_TERMINALS)))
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
    stream_subdivision_export = parse_bool_arg(get(ENV, "VTS_STREAM_SUBDIVISION_EXPORT",
        (extreme_export_defaults && terminal_um < explicit_terminal_um && !export_full_geometry_csv) ? "true" : "false"))
    stream_subdivision_chunk_rows = parse(Int, get(ENV, "VTS_STREAM_SUBDIVISION_CHUNK_ROWS", "1000000"))
    min_streamed_final_leaf_fraction = parse(Float64, get(ENV, "VTS_MIN_STREAMED_FINAL_LEAF_FRACTION",
        string(RIGHT_LEG_50UM_MIN_STREAMED_FINAL_LEAF_FRACTION)))
    0.0 <= min_streamed_final_leaf_fraction <= 1.0 ||
        error("VTS_MIN_STREAMED_FINAL_LEAF_FRACTION must be in [0, 1]")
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
    growth_terminal_cm = final_terminal_cm < explicit_terminal_cm ? explicit_terminal_cm : final_terminal_cm
    subdivision_clip_below_cm = subdivision_clip_below_um / 1e4
    terminal_bed_mode_default = biology_first && final_terminal_cm < growth_terminal_cm && !allow_post_growth_subdivision
    terminal_bed_mode = parse_bool_arg(get(ENV, "VTS_TERMINAL_BED_MODE", string(terminal_bed_mode_default)))
    if final_terminal_cm < growth_terminal_cm && !allow_post_growth_subdivision && !terminal_bed_mode
        error("Post-growth subdivision is disabled for biology-first runs. " *
              "Requested final terminal $(terminal_um) um but explicit routed-growth terminal is " *
              "$(round(growth_terminal_cm * 1e4; digits=3)) um. Set VTS_EXPLICIT_TERMINAL_UM=$(terminal_um) " *
              "for explicit prediction at the final diameter, set VTS_TERMINAL_BED_MODE=true for a collapsed " *
              "microvascular-bed run, or set VTS_ALLOW_POST_GROWTH_SUBDIVISION=true only for a labeled preview run.")
    end
    if stream_subdivision_export && !(final_terminal_cm < growth_terminal_cm && allow_post_growth_subdivision)
        println("[stream-export] disabled because no post-growth subdivision is active")
        stream_subdivision_export = false
    end
    if stream_subdivision_export && export_full_geometry_csv
        error("VTS_STREAM_SUBDIVISION_EXPORT streams the arterial CSV only. Set VTS_EXPORT_FULL_GEOMETRY_CSV=false for extreme streamed runs.")
    end
    subdivision_mode == "demand_conditioned" && !stream_subdivision_export &&
        error("Demand-conditioned subdivision currently requires VTS_STREAM_SUBDIVISION_EXPORT=true")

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
    mask_info = mask_stats(domain.mask, domain.origin_cm, domain.spacing_cm)
    route_mask_info = mask_stats(route_domain.mask, route_domain.origin_cm, route_domain.spacing_cm)

    target_mask = domain.mask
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
    target_nhdr_path, target_mask_raw_path = write_right_leg_target_mask_artifacts(output_dir, target_mask, origin_cm, spacing_cm)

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

    selected_fixed_paths = vcat(fixed_artery_paths, vein_paths)
    mark_paths_in_mask!(route_mask, selected_fixed_paths, route_origin_cm, route_spacing_cm;
        radius_voxels=RIGHT_LEG_50UM_ROUTE_VESSEL_RADIUS_VOXELS)
    route_nhdr_path, route_mask_raw_path = write_right_leg_route_mask_artifacts(output_dir, route_mask, route_origin_cm, route_spacing_cm)
    route_domain = VoxelShellDomain(route_mask, route_domain.origin_cm, route_domain.spacing_cm, route_domain.center_cm,
        route_domain.outer_surface_points, route_domain.outer_surface_normals,
        route_domain.cavity_surface_points, route_domain.cavity_surface_normals,
        route_domain.outer_query_grid, route_domain.cavity_query_grids)
    route_mask_info = mask_stats(route_mask, route_origin_cm, route_spacing_cm)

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
    # Subdivision is a symmetric binary bifurcation. `explicit` target mode means
    # the requested count is the routed CCO branch budget before subdivision.
    # `final_subdivision` means the requested count is the post-subdivision leaf
    # count and must be back-computed by the actual binary leaf multiplier.
    subdivision_factor = subdivision_mode == "demand_conditioned" ?
        demand_conditioned_subdivision_capacity(
            growth_terminal_cm, final_terminal_cm;
            gamma=distal_murray_gamma,
            proximal_gamma=proximal_murray_gamma,
            transition_diameter_cm=murray_transition_cm) :
        subdivision_leaf_factor(growth_terminal_cm, final_terminal_cm;
            gamma=distal_murray_gamma)
    enforce_construction_quota(
        subdivision_factor, construction_quota;
        active=target_branch_count_mode == "final_subdivision" &&
            subdivision_mode == "demand_conditioned")
    target_branches, requested_target_count = resolve_growth_target_branches(
        target_arg,
        target_branch_count_mode,
        subdivision_factor,
        root_diameters,
        growth_terminal_cm,
        distal_murray_gamma,
        proximal_murray_gamma,
        murray_transition_cm;
        minimum_routed_branches=minimum_routed_branches)
    projected_final_terminals = projected_final_terminal_count(
        target_branches,
        subdivision_factor,
        requested_target_count,
        target_branch_count_mode,
        subdivision_mode)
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
        sum(values(root_capacity_caps)),
        projected_final_terminals,
        subdivision_factor;
        allow_capacity_limited_target=
            target_branch_count_mode == "final_subdivision" &&
            subdivision_mode == "demand_conditioned" &&
            stream_subdivision_export)
    routed_branch_cap = capacity_contract.routed_branch_cap
    unconstrained_branch_caps = branch_caps_from_weights(growth_tree_names,
        [capacity_weights[name] for name in growth_tree_names], routed_branch_cap)
    branch_caps = constrain_branch_caps_to_root_capacity(
        unconstrained_branch_caps,
        growth_tree_names,
        root_capacity_caps,
        capacity_weights,
        routed_branch_cap)
    # Symmetric subdivision has a fixed leaf multiplier. Demand-conditioned
    # subdivision instead conserves the explicit demand-point count exactly and
    # assigns a variable positive number of leaves to each routed terminal.
    mean_final_leaves_per_routed_terminal =
        projected_final_terminals / target_branches
    supply_radius_terminal_count = target_branch_count_mode == "final_subdivision" ?
        projected_final_terminals : target_branches
    target_volume_cm3 = domain_volume_cm3(domain)
    effective_supply_radius_arg = get(ENV, "VTS_EFFECTIVE_SUPPLY_RADIUS_CM", RIGHT_LEG_50UM_EFFECTIVE_SUPPLY_RADIUS_CM)
    effective_supply_radius_cm, effective_supply_radius_basis =
        resolve_effective_supply_radius(effective_supply_radius_arg, target_volume_cm3,
            supply_radius_terminal_count;
            count_basis=target_branch_count_mode == "final_subdivision" ?
                "projected final terminal count" : "routed growth terminal count")
    if target_branch_count_mode == "final_subdivision" &&
            mean_final_leaves_per_routed_terminal > 1
        growth_supply_radius_cm = effective_supply_radius_cm *
            cbrt(mean_final_leaves_per_routed_terminal)
        growth_supply_radius_basis =
            "final-geometry supply radius x cube root of mean final leaves per routed terminal ($(round(mean_final_leaves_per_routed_terminal; digits=6)))"
    else
        growth_supply_radius_cm = effective_supply_radius_cm
        growth_supply_radius_basis = effective_supply_radius_basis
    end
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
    subdivision_ld_ratio, subdivision_ld_ratio_source = resolve_subdivision_ld_ratio(
        subdivision_ld_ratio_spec,
        growth_terminal_cm,
        final_terminal_cm,
        distal_murray_gamma,
        effective_supply_radius_cm,
        mean_final_leaves_per_routed_terminal)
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
        error("Requested coverage_count=$(coverage_count), projected post-subdivision terminals=$(projected_final_terminals), exceeding the safety limit $(max_default_coverage_points). " *
              "For very large runs, pass an explicit target branch count or set VTS_MAX_COVERAGE_POINTS / VTS_ALLOW_HUGE_COVERAGE after confirming memory and disk budget. " *
              "This guard prevents accidental low-diameter auto runs from allocating billions of segments.")
    end
    progress_csv_path = joinpath(output_dir, "growth_progress.csv")
    target_demand_audit_csv = joinpath(output_dir, "xcat_right_leg_corrected_target_demand_audit.csv")
    seed_territory_audit_csv = joinpath(output_dir, "xcat_right_leg_corrected_seed_territory_audit.csv")
    checkpoint_dir_arg = strip(get(ENV, "VTS_CHECKPOINT_DIR", ""))
    checkpoint_dir = isempty(checkpoint_dir_arg) ? nothing : checkpoint_dir_arg
    checkpoint_interval_seconds = parse(Float64, get(ENV, "VTS_CHECKPOINT_INTERVAL_SECONDS", "Inf"))
    checkpoint_keep = parse(Int, get(ENV, "VTS_CHECKPOINT_KEEP", "2"))

    println("=" ^ 78)
    println("XCAT corrected right-leg GPU run")
    println("Started: $(started_at)")
    println("XCAT NRB input: $(nrb_path)")
    println("Anatomy/domain source: XCAT NRB tissue surfaces")
    println("Vessel source: $(vessel_source)")
    println("Output: $(output_dir)")
    println("Biology-first mode: $(biology_first)")
    println("Final terminal diameter: $(terminal_um) um")
    println("Explicit routed growth terminal diameter: $(round(growth_terminal_cm * 1e4; digits=3)) um")
    println("Declared construction quota: $(construction_quota)")
    println("Realized routed-terminal hard capacity: $(subdivision_factor)")
    println("Terminal bed mode: $(terminal_bed_mode)")
    terminal_bed_mode &&
        println("Terminal microvascular bed diameter: $(round(terminal_bed_diameter_um; digits=3)) um")
    println("Diameter law: distal_gamma=$(distal_murray_gamma) proximal_gamma=$(proximal_murray_gamma) transition=$(round(murray_transition_um; digits=3)) um")
    println("Arterial scaffold mode: $(arterial_scaffold_mode)")
    println("Arterial scaffold connector limit: $(round(arterial_scaffold_max_connector_cm * 10; digits=3)) mm")
    println("Require single arterial component: $(require_single_arterial_component)")
    arterial_scaffold_mode == "connected" &&
        println("Connected arterial scaffold connectors: $(length(scaffold_connector_audit))")
    final_terminal_cm < growth_terminal_cm &&
        println("Post-growth subdivision: $(round(growth_terminal_cm * 1e4; digits=3)) um -> $(round(final_terminal_cm * 1e4; digits=3)) um")
    println("Post-growth subdivision geometry mode: $(subdivision_mode)")
    if subdivision_mode == "demand_conditioned"
        println("Post-growth subdivision L/D ratio and branch angle: not used by demand-conditioned geometry")
    else
        println("Post-growth subdivision L/D ratio: $(round(subdivision_ld_ratio; digits=3)) ($(subdivision_ld_ratio_source))")
    end
    println("Post-growth subdivision allowed: $(allow_post_growth_subdivision)")
    println("Post-growth subdivision clip orientation attempts: $(subdivision_clip_orientation_attempts)")
    println("Subdivide fixed XCAT-only terminal outlets: $(subdivide_xcat_terminals)")
    println("Target branch count mode: $(target_branch_count_mode)")
    println("Minimum routed branch count: $(minimum_routed_branches)")
    println("Stop growth when coverage first passes: $(stop_on_coverage_goal)")
    println("Requested target count: $(requested_target_count === nothing ? "auto" : string(requested_target_count))")
    println("Adaptive branch caps: $(adaptive_branch_caps)")
    requested_growth_artery_seeds <= 0 &&
        println("Growth seed count set to all eligible XCAT artery paths.")
    println("Growth seeds: " * join([path.surface for path in growth_artery_paths], ", "))
    println("Seed proximal capacity diameters: " * join(["$(round(trees[name].root_diameter_cm * 10; digits=3)) mm" for name in growth_tree_names], ", "))
    println("Target added routed-growth branches: $(target_branches)")
    println("Murray-limited routed branch cap: $(routed_branch_cap) capacity_limited=$(capacity_contract.capacity_limited) aggregate_final_capacity=$(capacity_contract.aggregate_final_capacity)")
    println("Projected final terminal count: $(projected_final_terminals)")
    println("Mean final leaves per routed terminal: $(round(mean_final_leaves_per_routed_terminal; digits=6))")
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
    println("Frontier batch: $(frontier_batch)")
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
    println("Stall stop rounds: $(max_stall_rounds) (0 = disabled)")
    println("Stall warmup rounds: $(stall_warmup_rounds)")
    println("Stall minimum cumulative improvement: $(stall_min_improvement_cm) cm")
    println("Stall minimum remaining-gap reduction fraction: $(stall_min_gap_reduction_fraction)")
    println("Require coverage goal before production export: $(require_coverage_goal)")
    println("Export full combined geometry CSV: $(export_full_geometry_csv)")
    println("Export full arterial CSV: $(export_full_arterial_csv)")
    println("Stream post-growth subdivision arterial CSV: $(stream_subdivision_export)")
    println("Minimum streamed final leaf fraction: $(min_streamed_final_leaf_fraction)")
    println("Stream subdivision chunk rows: $(stream_subdivision_chunk_rows)")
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
    println("Route tissue mask foreground=$(count(route_mask)) route_surfaces=$(route_surface_count) dilation_voxels=$(route_dilation_voxels) fixed_vessel_radius_voxels=$(RIGHT_LEG_50UM_ROUTE_VESSEL_RADIUS_VOXELS) allow_posthoc_repair=$(allow_posthoc_route_repair) repair_radius_voxels=$(route_repair_radius_voxels) repair_passes=$(route_repair_passes)")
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
    outside_route_targets = count(axes(coverage_points, 1)) do i
        point_in_domain(route_domain,
            SVector(coverage_points[i, 1], coverage_points[i, 2], coverage_points[i, 3])) == false
    end
    outside_route_targets == 0 ||
        error("Coverage target legality guard failed: $(outside_route_targets) / $(size(coverage_points, 1)) sampled targets lie outside the route domain. " *
              "Target quadrature and routing must share the same physical support before growth can begin.")
    write_target_demand_audit_csv(target_demand_audit_csv, target_demand_audit)
    graph_points = coverage_target_points_blockwise(route_domain; block_size=graph_block_size)
    println("[growth] coverage=$(size(coverage_points, 1)) graph=$(size(graph_points, 1)) frontier_batch=$(frontier_batch)")
    flush(stdout)

    route_graph, _, growth_stats = grow_trees_mcp!(trees, route_domain;
        coverage_points_cm=coverage_points,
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
        max_stall_rounds=max_stall_rounds,
        stall_warmup_rounds=stall_warmup_rounds,
        stall_min_improvement_cm=stall_min_improvement_cm,
        stall_min_gap_reduction_fraction=stall_min_gap_reduction_fraction,
        frontier_batch=frontier_batch,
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

    write_seed_territory_audit_csv(seed_territory_audit_csv,
        growth_tree_names, growth_tree_audit_paths, growth_stats,
        branch_caps, capacity_weights, territory_distance_weights)
    stats = growth_stats["__global__"]
    if require_coverage_goal && !stats.coverage_goal_reached
        error("Production coverage guard failed before subdivision/export: stop_reason=$(stats.stop_reason), " *
              "p95=$(stats.p95) cm, required_p95<=$(stats.target_p95_distance_cm) cm, " *
              "unused_branch_cap=$(stats.branch_cap_unfilled). The run remains diagnostic only.")
    end
    if requires_exact_routed_branch_count(
            target_branch_count_mode, subdivision_mode, stream_subdivision_export) &&
            stats.branch_cap_unfilled != 0
        error("Production terminal-count guard failed before subdivision/export: " *
              "$(stats.branch_cap_unfilled) routed beds remain unfilled, " *
              "stop_reason=$(stats.stop_reason). A requested final terminal count is an input, " *
              "not a soft coverage target.")
    elseif target_branch_count_mode == "final_subdivision" &&
            stats.branch_cap_unfilled != 0
        println("[growth] $(stats.branch_cap_unfilled) routed-branch slots were unused; " *
                "continuation is conditional on the subdivision planner proving that " *
                "the realized compact terminals have at least $(projected_final_terminals) " *
                "units of hard Murray capacity. Demand conservation alone is not sufficient.")
        flush(stdout)
    end
    route_repair_stats = Dict{String, NamedTuple}()
    stream_subdivision_plans = Any[]
    streamed_final_leaf_terminals = nothing
    streamed_boundary_steered = nothing
    streamed_boundary_shortened = nothing
    streamed_unplaceable_branches = nothing
    streamed_legal_target_fallbacks = nothing
    streamed_graph_routed_groups = nothing
    streamed_graph_waypoint_segments = nothing
    streamed_collision_offset_routes = nothing
    streamed_displaced_demand_endpoints = nothing
    streamed_compact_lumen_territory_exceptions = nothing
    streamed_compact_lumen_subvoxel_routes = nothing
    streamed_territory_projected_demand_endpoints = nothing
    streamed_total_terminal_capacity = nothing
    streamed_capacity_spare = nothing
    streamed_capacity_reassigned_targets = nothing
    streamed_assignment_candidate_count = nothing
    streamed_assignment_proposals = nothing
    streamed_max_assignment_distance_cm = nothing
    streamed_max_collision_offset_cm = nothing
    streamed_max_demand_endpoint_offset_cm = nothing
    streamed_max_territory_projection_cm = nothing
    subdivision_mode == "demand_conditioned" && length(growth_tree_names) != 1 &&
        error("Demand-conditioned right-leg subdivision currently requires one connected arterial scaffold")
    for name in growth_tree_names
        route_repair_stats[name] = if allow_posthoc_route_repair
            repair_grown_segments_to_mask!(
                trees[name], route_mask, route_origin_cm, route_spacing_cm;
                max_radius_voxels=route_repair_radius_voxels,
                max_passes=route_repair_passes)
        else
            (repaired=0, skipped=0, max_shift_cm=0.0, passes=0)
        end
        assert_tree_topology!(trees[name])
        assert_growth_domain!(trees[name], route_domain;
            max_xcat_entry_gap_cm=max_anchor_gap_cm)
        if stream_subdivision_export
            plan = prepare_streamed_terminal_subdivision!(trees[name];
                    target_diameter_cm=final_terminal_cm,
                    gamma=distal_murray_gamma,
                    proximal_gamma=proximal_murray_gamma,
                    transition_diameter_cm=murray_transition_cm,
                    branch_half_angle=subdivision_branch_half_angle,
                    ld_ratio=subdivision_ld_ratio,
                    clip_below_diameter_cm=subdivision_clip_below_cm,
                    clip_orientation_attempts=subdivision_clip_orientation_attempts,
                    skip_xcat=true,
                    domain=route_domain,
                    routing_graph=route_graph,
                    maximum_nearest_reassignments=0,
                    maximum_demand_endpoint_offset_cm=
                        effective_supply_radius_cm,
                    target_points_cm=subdivision_mode == "demand_conditioned" ?
                        coverage_points : nothing)
            subdivision_mode == "demand_conditioned" &&
                assert_demand_plan_locality(plan, effective_supply_radius_cm)
            push!(stream_subdivision_plans, plan)
        elseif final_terminal_cm < growth_terminal_cm && allow_post_growth_subdivision
            subdivide_terminals!(trees[name];
                target_diameter_cm=final_terminal_cm,
                gamma=distal_murray_gamma,
                proximal_gamma=proximal_murray_gamma,
                transition_diameter_cm=murray_transition_cm,
                branch_half_angle=subdivision_branch_half_angle,
                ld_ratio=subdivision_ld_ratio,
                max_ld_ratio=subdivision_max_ld_ratio,
                clip_below_diameter_cm=subdivision_clip_below_cm,
                clip_orientation_attempts=subdivision_clip_orientation_attempts,
                skip_xcat=true,
                domain=route_domain)
            assert_growth_domain!(trees[name], route_domain;
                max_xcat_entry_gap_cm=max_anchor_gap_cm)
        elseif final_terminal_cm < growth_terminal_cm && terminal_bed_mode
                println("[terminal-bed] $(name): explicit routed terminal $(round(growth_terminal_cm * 1e4; digits=3)) um represents collapsed $(round(terminal_bed_diameter_um; digits=3)) um microvascular beds; no geometric subdivision applied")
        end
    end
    if stream_subdivision_export
        streamed_final_leaf_terminals = sum((plan.leaf_terminals for plan in stream_subdivision_plans); init=0)
        streamed_boundary_steered = sum((plan.steered_branches for plan in stream_subdivision_plans); init=0)
        streamed_boundary_shortened = sum((plan.shortened_branches for plan in stream_subdivision_plans); init=0)
        streamed_unplaceable_branches = sum((plan.clipped_branches for plan in stream_subdivision_plans); init=0)
        streamed_legal_target_fallbacks = sum((plan.legal_target_fallbacks for plan in stream_subdivision_plans); init=0)
        streamed_graph_routed_groups = sum((plan.graph_routed_groups for plan in stream_subdivision_plans); init=0)
        streamed_graph_waypoint_segments = sum((plan.graph_waypoint_segments for plan in stream_subdivision_plans); init=0)
        streamed_collision_offset_routes = sum((plan.collision_offset_routes for plan in stream_subdivision_plans); init=0)
        streamed_displaced_demand_endpoints = sum((plan.displaced_demand_endpoints for plan in stream_subdivision_plans); init=0)
        streamed_compact_lumen_territory_exceptions = sum((plan.compact_lumen_territory_exceptions for plan in stream_subdivision_plans); init=0)
        streamed_compact_lumen_subvoxel_routes = sum((plan.compact_lumen_subvoxel_routes for plan in stream_subdivision_plans); init=0)
        streamed_territory_projected_demand_endpoints = sum((plan.territory_projected_demand_endpoints for plan in stream_subdivision_plans); init=0)
        streamed_total_terminal_capacity = sum((plan.total_terminal_capacity for plan in stream_subdivision_plans); init=Int128(0))
        streamed_capacity_spare = sum((plan.capacity_spare for plan in stream_subdivision_plans); init=Int128(0))
        streamed_capacity_reassigned_targets = sum((plan.capacity_reassigned_targets for plan in stream_subdivision_plans); init=0)
        streamed_assignment_candidate_count = maximum((plan.assignment_candidate_count for plan in stream_subdivision_plans); init=0)
        streamed_assignment_proposals = sum((plan.assignment_proposals for plan in stream_subdivision_plans); init=0)
        streamed_max_assignment_distance_cm = maximum((plan.max_assignment_distance_cm for plan in stream_subdivision_plans); init=0.0)
        streamed_max_collision_offset_cm = maximum((plan.max_collision_offset_cm for plan in stream_subdivision_plans); init=0.0)
        streamed_max_demand_endpoint_offset_cm = maximum((plan.max_demand_endpoint_offset_cm for plan in stream_subdivision_plans); init=0.0)
        streamed_max_territory_projection_cm = maximum((plan.max_territory_projection_cm for plan in stream_subdivision_plans); init=0.0)
        streamed_fraction = streamed_final_leaf_terminals / max(projected_final_terminals, 1)
        println("[stream-subdivide-plan] actual_final_leaves=$(streamed_final_leaf_terminals) projected_final_leaves=$(projected_final_terminals) fraction=$(round(streamed_fraction; digits=6)) hard_capacity=$(streamed_total_terminal_capacity) capacity_spare=$(streamed_capacity_spare) capacity_reassigned_targets=$(streamed_capacity_reassigned_targets) assignment_candidate_count=$(streamed_assignment_candidate_count) assignment_proposals=$(streamed_assignment_proposals) max_assignment_distance_mm=$(round(streamed_max_assignment_distance_cm * 10; digits=6)) boundary_steered=$(streamed_boundary_steered) boundary_shortened=$(streamed_boundary_shortened) unplaceable=$(streamed_unplaceable_branches) legal_target_fallbacks=$(streamed_legal_target_fallbacks) graph_routed_groups=$(streamed_graph_routed_groups) graph_waypoint_segments=$(streamed_graph_waypoint_segments) collision_offset_routes=$(streamed_collision_offset_routes) collision_displaced_demand_endpoints=$(streamed_displaced_demand_endpoints) compact_lumen_territory_exceptions=$(streamed_compact_lumen_territory_exceptions) compact_lumen_subvoxel_routes=$(streamed_compact_lumen_subvoxel_routes) territory_projected_demand_endpoints=$(streamed_territory_projected_demand_endpoints) max_collision_offset_mm=$(round(streamed_max_collision_offset_cm * 10; digits=4)) max_territory_projection_mm=$(round(streamed_max_territory_projection_cm * 10; digits=6)) min_fraction=$(min_streamed_final_leaf_fraction)")
        flush(stdout)
        if target_branch_count_mode == "final_subdivision" &&
           min_streamed_final_leaf_fraction > 0.0 &&
           streamed_fraction < min_streamed_final_leaf_fraction
            error("Streamed post-growth subdivision produced only $(streamed_final_leaf_terminals) final leaves " *
                  "after domain constraints, but $(projected_final_terminals) were claimed by the final_subdivision " *
                  "terminal-count target (fraction=$(round(streamed_fraction; digits=6)), required>=$(min_streamed_final_leaf_fraction)). " *
                  "Use a smaller routed terminal diameter, reduce subdivision L/D, use a territory-aware subdivision method, " *
                  "or set VTS_MIN_STREAMED_FINAL_LEAF_FRACTION=0 only for a labeled failed-approximation experiment.")
        end
    end
    route_repair_total = sum((stat.repaired for stat in values(route_repair_stats)); init=0)
    route_repair_skipped = sum((stat.skipped for stat in values(route_repair_stats)); init=0)
    route_repair_max_shift_cm = isempty(route_repair_stats) ? 0.0 :
        maximum(stat.max_shift_cm for stat in values(route_repair_stats))
    println("[route postcheck] posthoc_repair=$(allow_posthoc_route_repair) repaired=$(route_repair_total) skipped=$(route_repair_skipped) max_shift=$(round(route_repair_max_shift_cm * 10; digits=3)) mm")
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
    source_segment_offsets = Int[]
    segment_offset = 0
    for name in growth_tree_names
        push!(source_segment_offsets, segment_offset)
        segment_offset += length(trees[name].segment_start)
    end
    source_trees = [trees[name] for name in growth_tree_names]
    tree = merge_growth_trees(RIGHT_LEG_50UM_TREE_NAME,
        source_trees; terminal_diameter_cm=final_terminal_cm)
    artery_overlay_segments = append_fixed_overlays!(tree, artery_overlay_paths)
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
    streamed_arterial_export_stats = nothing
    arterial_scaffold_max_gap_cm = isempty(scaffold_connector_audit) ? nothing :
        maximum(row.gap_cm for row in scaffold_connector_audit)

    if export_full_geometry_csv
        write_growth_csv(csv_path, RIGHT_LEG_50UM_TREE_NAME, tree)
    else
        println("[export] skipped full combined geometry CSV; set VTS_EXPORT_FULL_GEOMETRY_CSV=true to write $(csv_path)")
    end
    if export_full_arterial_csv
        if stream_subdivision_export
            streamed_arterial_export_stats = write_streamed_subdivided_arterial_csv(
                arterial_csv_path, RIGHT_LEG_50UM_TREE_NAME, tree,
                source_trees, source_segment_offsets, stream_subdivision_plans;
                target_diameter_cm=final_terminal_cm,
                gamma=distal_murray_gamma,
                proximal_gamma=proximal_murray_gamma,
                transition_diameter_cm=murray_transition_cm,
                branch_half_angle=subdivision_branch_half_angle,
                ld_ratio=subdivision_ld_ratio,
                max_ld_ratio=subdivision_max_ld_ratio,
                clip_below_diameter_cm=subdivision_clip_below_cm,
                clip_orientation_attempts=subdivision_clip_orientation_attempts,
                skip_xcat=true,
                domain=route_domain,
                chunk_rows=stream_subdivision_chunk_rows)
        else
            write_arterial_growth_csv(arterial_csv_path, RIGHT_LEG_50UM_TREE_NAME, tree)
        end
    else
        println("[export] skipped the complete arterial geometry CSV. Any compact hemodynamic diagnostic written by this run is not a substitute. Set VTS_EXPORT_FULL_ARTERIAL_CSV=true to write $(arterial_csv_path)")
    end
    if emit_hemodynamic_csv
        println("[export-contract] writing compact routed-scaffold hemodynamic diagnostics; streamed post-growth subdivision rows are not represented")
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
    write_right_leg_full_summary(summary_path,
        domain, mask_info, count(route_mask), route_dilation_voxels, growth_artery_paths, fixed_artery_paths, vein_paths, artery_overlay_segments,
        vein_overlay_segments, tree, stats;
        nrb_path=nrb_path,
        vessel_source=vessel_source,
        biology_first=biology_first,
        target_branch_count_mode=target_branch_count_mode,
        stop_on_coverage_goal=stop_on_coverage_goal,
        requested_target_count=requested_target_count,
        allow_post_growth_subdivision=allow_post_growth_subdivision,
        terminal_bed_mode=terminal_bed_mode,
        adaptive_branch_caps=adaptive_branch_caps,
        terminal_um=terminal_um,
        growth_terminal_um=growth_terminal_cm * 1e4,
        terminal_bed_diameter_um=terminal_bed_diameter_um,
        terminal_bed_length_cm=terminal_bed_length_cm,
        distal_murray_gamma=distal_murray_gamma,
        proximal_murray_gamma=proximal_murray_gamma,
        murray_transition_um=murray_transition_um,
        subdivision_factor=subdivision_factor,
        subdivision_mode=subdivision_mode,
        subdivision_ld_ratio=subdivision_ld_ratio,
        subdivision_ld_ratio_source=subdivision_ld_ratio_source,
        subdivision_branch_half_angle_rad=resolved_subdivision_branch_half_angle,
        subdivision_branch_half_angle_source=subdivision_branch_half_angle === nothing ?
            "Murray symmetric minimum-work default" : "explicit VTS_SUBDIVISION_BRANCH_HALF_ANGLE_DEG",
        subdivision_clip_orientation_attempts=subdivision_clip_orientation_attempts,
        subdivide_xcat_terminals=subdivide_xcat_terminals,
        target_branches=target_branches,
        projected_final_terminals=projected_final_terminals,
        supply_radius_terminal_count=supply_radius_terminal_count,
        target_tissue_mode=target_tissue_mode,
        target_demand_mode=target_demand_mode,
        target_demand_profile=target_demand_profile,
        target_demand_weights=target_demand_weights_spec,
        target_demand_basis=target_demand_basis,
        target_sampling_method=target_sampling_method,
        target_roi_bounds_cm=target_roi_bounds_cm,
        target_roi_source_voxels=target_roi_source_voxels,
        seed_territory_audit_csv=seed_territory_audit_csv,
        arterial_scaffold_mode=arterial_scaffold_mode,
        arterial_scaffold_max_connector_cm=arterial_scaffold_max_connector_cm,
        arterial_scaffold_connector_count=length(scaffold_connector_audit),
        arterial_scaffold_max_gap_cm=arterial_scaffold_max_gap_cm,
        arterial_scaffold_audit_csv=arterial_scaffold_audit_csv,
        require_single_arterial_component=require_single_arterial_component,
        arterial_component_count=arterial_component_count,
        flow_explicit_min_diameter_um=flow_explicit_min_diameter_um,
        muscle_tissue_voxels=count(mask),
        muscle_label_count=muscle_surface_count,
        target_label_count=target_surface_count,
        growth_artery_count=growth_artery_count,
        growth_artery_min_length_cm=growth_artery_min_length_cm,
        fixed_artery_min_length_cm=fixed_artery_min_length_cm,
        fixed_vein_min_length_cm=fixed_vein_min_length_cm,
        fixed_vessel_radius_voxels=RIGHT_LEG_50UM_ROUTE_VESSEL_RADIUS_VOXELS,
        route_repair_radius_voxels=route_repair_radius_voxels,
        route_repair_passes=route_repair_passes,
        effective_supply_radius_cm=effective_supply_radius_cm,
        effective_supply_radius_basis=effective_supply_radius_basis,
        growth_supply_radius_cm=growth_supply_radius_cm,
        growth_supply_radius_basis=growth_supply_radius_basis,
        growth_p95_acceptance_cm=growth_p95_acceptance_cm,
        growth_p95_acceptance_basis=growth_p95_acceptance_basis,
        route_repair_stats=route_repair_stats,
        growth_stats=growth_stats,
        branch_caps=branch_caps,
        coverage_count=size(coverage_points, 1),
        coverage_count_basis=coverage_count_basis,
        graph_count=size(graph_points, 1),
        frontier_batch=frontier_batch,
        graph_block_size=graph_block_size,
        min_frontier_separation_cm=min_frontier_separation_cm,
        max_segment_length_cm=max_segment_length_cm,
        graph_neighbors=graph_neighbors,
        max_path_nodes=max_path_nodes,
        smooth_passes=smooth_passes,
        spline_density=spline_density,
        graph_jitter_cm=graph_jitter_cm,
        turn_penalty=turn_penalty,
        route_shell_balance_weight=route_shell_balance_weight,
        anchor_split_range=anchor_split_range,
        terminal_bifurcation_split_fraction=terminal_bifurcation_split_fraction,
        snap_terminal_to_target=snap_terminal_to_target,
        max_terminal_snap_cm=max_terminal_snap_cm,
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
        max_initial_territory_points=max_initial_territory_points,
        maintain_initial_territory_floor=maintain_initial_territory_floor,
        max_stall_rounds=max_stall_rounds,
        stall_warmup_rounds=stall_warmup_rounds,
        stall_min_improvement_cm=stall_min_improvement_cm,
        stall_min_gap_reduction_fraction=stall_min_gap_reduction_fraction,
        require_coverage_goal=require_coverage_goal,
        full_geometry_exported=export_full_geometry_csv,
        full_arterial_exported=export_full_arterial_csv,
        stream_subdivision_export=stream_subdivision_export,
        min_streamed_final_leaf_fraction=min_streamed_final_leaf_fraction,
        streamed_final_leaf_terminals=streamed_final_leaf_terminals,
        streamed_boundary_steered=streamed_boundary_steered,
        streamed_boundary_shortened=streamed_boundary_shortened,
        streamed_unplaceable_branches=streamed_unplaceable_branches,
        streamed_legal_target_fallbacks=streamed_legal_target_fallbacks,
        streamed_graph_routed_groups=streamed_graph_routed_groups,
        streamed_graph_waypoint_segments=streamed_graph_waypoint_segments,
        streamed_collision_offset_routes=streamed_collision_offset_routes,
        streamed_displaced_demand_endpoints=streamed_displaced_demand_endpoints,
        streamed_compact_lumen_territory_exceptions=streamed_compact_lumen_territory_exceptions,
        streamed_compact_lumen_subvoxel_routes=streamed_compact_lumen_subvoxel_routes,
        streamed_territory_projected_demand_endpoints=streamed_territory_projected_demand_endpoints,
        streamed_total_terminal_capacity=streamed_total_terminal_capacity,
        streamed_capacity_spare=streamed_capacity_spare,
        streamed_capacity_reassigned_targets=streamed_capacity_reassigned_targets,
        streamed_assignment_candidate_count=streamed_assignment_candidate_count,
        streamed_assignment_proposals=streamed_assignment_proposals,
        streamed_max_assignment_distance_cm=streamed_max_assignment_distance_cm,
        streamed_max_collision_offset_cm=streamed_max_collision_offset_cm,
        streamed_max_demand_endpoint_offset_cm=streamed_max_demand_endpoint_offset_cm,
        streamed_max_territory_projection_cm=streamed_max_territory_projection_cm,
        streamed_arterial_rows=streamed_arterial_export_stats === nothing ? nothing : streamed_arterial_export_stats.rows,
        streamed_arterial_logical_generated=streamed_arterial_export_stats === nothing ? nothing : streamed_arterial_export_stats.logical_generated_segments,
        streamed_arterial_physical_generated=streamed_arterial_export_stats === nothing ? nothing : streamed_arterial_export_stats.physical_generated_rows,
        topology_audit_min_diameter_um=topology_audit_min_diameter_um,
        terminal_path_audit_max_rows=terminal_path_audit_max_rows,
        terminal_path_audit_include_segments=terminal_path_audit_include_segments,
        max_anchor_gap_cm=max_anchor_gap_cm,
        coverage_multiplier=coverage_multiplier,
        use_indexed_anchor=use_indexed_anchor,
        use_astar_routing=use_astar_routing,
        frontier_candidate_factor=frontier_candidate_factor,
        started_at=started_at,
        finished_at=Dates.now())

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
    println("  compact routed-tree segments = $(length(tree.segment_start))")
    if streamed_arterial_export_stats !== nothing
        println("  streamed arterial CSV rows = $(streamed_arterial_export_stats.rows)")
        println("  streamed logical subdivision segments = $(streamed_arterial_export_stats.logical_generated_segments)")
        println("  streamed physical rows after L/D splitting = $(streamed_arterial_export_stats.physical_generated_rows)")
    end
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
    println("  $(target_demand_audit_csv)")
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
