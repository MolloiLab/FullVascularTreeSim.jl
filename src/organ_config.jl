"""
    OrganConfig — organ-specific parameters loaded from TOML.

This is the key generalization layer. All organ-specific names, surfaces,
vessel definitions, and growth parameters are stored here and read from
a TOML configuration file.
"""

struct VesselTreeSpec
    name::String
    surface_names::Vector{String}
    color::String
    root_anchor_surface::String
    target_flow_ml_min::Float64  # anatomical prior used as per-tree growth weight (0 = unweighted uniform growth)
    root_capacity_diameter_cm::Float64  # explicit inlet diameter for Murray growth budget; 0 = derive from fixed centerline geometry
    root_capacity_diameter_mode::Symbol # derivation rule when root_capacity_diameter_cm == 0
    root_diameter_override_cm::Float64  # clinical literature root (ostium) diameter; when > 0, all XCAT segments in this tree are scaled so the max diameter hits this value (preserves intra-tree tapering). 0 = keep NRB-measured diameters verbatim.
    role::Symbol                       # :arterial or :venous
    flow_orientation::Symbol           # :away_from_root or :toward_root
    outlet::String                     # anatomical inlet/outlet named by the model
end

# Preserve the original public constructor for existing organ files and tests.
VesselTreeSpec(name::String, surface_names::Vector{String}, color::String,
               root_anchor_surface::String, target_flow_ml_min::Float64,
               root_capacity_diameter_cm::Float64,
               root_capacity_diameter_mode::Symbol,
               root_diameter_override_cm::Float64) =
    VesselTreeSpec(name, surface_names, color, root_anchor_surface,
        target_flow_ml_min, root_capacity_diameter_cm,
        root_capacity_diameter_mode, root_diameter_override_cm,
        :arterial, :away_from_root, root_anchor_surface)

"""Declarative controls for direct tree construction and GPU execution."""
struct ConstructionConfig
    objective::Symbol
    anchor_candidate_count::Int
    comparable_diameter_ratio::Float64
    comparable_length_ratio::Float64
    optimize_branchpoint::Bool
    gpu_mode::Symbol
    gpu_device_count::Int
    speculative_batch_size::Int
    route_worker_count::Int
    route_workspace_memory_budget_mb::Int
    hierarchy_partition_method::Symbol
    frontier_refinement_rounds::Int
    minimum_frontier_batch::Int
    gpu_conflict_screening::Bool
    gpu_collision_offload::Bool
    gpu_collision_min_pairs::Int
    gpu_source_offload_mode::Symbol
    gpu_source_activation_seconds::Float64
    use_indexed_anchor::Bool
    use_astar_routing::Bool
    snap_terminal_to_target::Bool
    max_terminal_snap_cm::Float64
    max_anchor_gap_cm::Float64
    anchor_gap_discretization_margin::Symbol
    frontier_candidate_factor::Int
    precompute_target_graph_indices::Bool
    min_graph_largest_component_fraction::Float64
    max_unclaimed_target_fraction::Float64
end

struct OrganConfig
    # General
    organ_name::String
    nrb_path::String
    coordinate_scale::Float64

    # Surfaces
    outer_surface::String
    cavity_surfaces::Vector{String}

    # Vessel definitions
    vessel_trees::Vector{VesselTreeSpec}
    reference_surface::String   # e.g. aorta — used for root orientation

    # Domain parameters
    voxel_spacing_cm::Float64
    outer_samples::Tuple{Int,Int}
    cavity_samples::Tuple{Int,Int}
    dilation_radius::Int
    tube_cavity_max_distance_cm::Float64
    coarse_seed_cm::Union{Nothing, SVector{3,Float64}}

    # Growth parameters
    growth_mode::Symbol             # :continue_from_xcat or :seed_point
    effective_supply_radius_cm::Float64
    capillary_diameter_cm::Float64
    terminal_diameter_cm::Float64   # Murray-strict terminal (leaf) diameter — all grown leaves at this size
    max_new_branches_per_tree::Int
    graph_neighbors::Int
    min_frontier_separation_cm::Float64
    max_path_nodes::Int
    frontier_batch::Int
    murray_gamma::Float64
    proximal_murray_gamma::Float64
    murray_transition_diameter_cm::Float64
    max_segment_length_cm::Float64
    smooth_passes::Int
    spline_density::Int
    coverage_stride::Int
    graph_stride::Int
    graph_jitter_cm::Float64
    graph_jitter_seed::Int
    turn_penalty::Float64
    route_shell_balance_weight::Float64
    anchor_split_range::Tuple{Float64,Float64}
    terminal_bifurcation_split_fraction::Float64
    target_p95_distance_cm::Float64
    target_max_distance_cm::Float64
    max_stall_rounds::Int
    stall_warmup_rounds::Int
    hydraulic_cost_weight::Float64
    hydraulic_rank_candidate_factor::Int
    hydraulic_reference_length_cm::Float64
    hydraulic_existing_path_weight::Float64
    min_hydraulic_score_cm::Float64
    max_new_branch_resistance_rel::Float64
    max_terminal_path_resistance_rel::Float64
    blood_viscosity_poise::Float64
    min_initial_territory_fraction::Float64
    max_initial_territory_points_per_tree::Int
    maintain_initial_territory_floor::Bool

    # Construction policy and execution backend
    construction::ConstructionConfig

    # Seed points (for :seed_point mode)
    seed_points::Dict{String, SVector{3,Float64}}
end

"""
Return the declared physical XCAT-entry limit and its independently declared
voxel-representation margin. The margin is numerical search completeness, not
additional biological free-space growth: every accepted connector still passes
the exact domain, finite-radius, outlet-access, and collision predicates.
"""
function _construction_anchor_gap_contract(config::OrganConfig)
    physical_limit_cm = config.construction.max_anchor_gap_cm
    margin_cm = if config.construction.anchor_gap_discretization_margin === :none
        0.0
    elseif config.construction.anchor_gap_discretization_margin ===
            :voxel_half_diagonal
        0.5 * sqrt(3.0) * config.voxel_spacing_cm
    else
        error("unsupported anchor-gap discretization margin " *
              "$(config.construction.anchor_gap_discretization_margin)")
    end
    return (
        physical_limit_cm=physical_limit_cm,
        discretization_margin_cm=margin_cm,
        effective_limit_cm=physical_limit_cm + margin_cm,
        mode=config.construction.anchor_gap_discretization_margin,
    )
end

function _parse_svector3(arr)
    length(arr) == 3 || error("Expected 3-element array for SVector3, got $(length(arr))")
    return SVector{3, Float64}(Float64(arr[1]), Float64(arr[2]), Float64(arr[3]))
end

function _parse_fraction_pair(arr, name::AbstractString)
    length(arr) == 2 || error("Expected 2-element array for $name, got $(length(arr))")
    lo = Float64(arr[1])
    hi = Float64(arr[2])
    isfinite(lo) && isfinite(hi) && 0.0 <= lo < hi <= 1.0 ||
        error("$name must satisfy 0 <= low < high <= 1")
    return (lo, hi)
end

function _parse_root_capacity_diameter_mode(value)
    mode = Symbol(value)
    mode in (:proximal_root_segment, :maximum_root_segment, :maximum_xcat_segment) ||
        error("root_capacity_diameter_mode must be one of proximal_root_segment, maximum_root_segment, maximum_xcat_segment")
    return mode
end

function _parse_enum(value, allowed::Tuple, name::AbstractString)
    parsed = Symbol(value)
    parsed in allowed || error("$name must be one of $(join(string.(allowed), ", "))")
    return parsed
end

function _validate_vessel_role(role::Symbol, flow_orientation::Symbol,
                               tree_name::AbstractString)
    role in (:arterial, :venous) || error(
        "vessel tree $(tree_name) role must be arterial or venous")
    flow_orientation in (:away_from_root, :toward_root) || error(
        "vessel tree $(tree_name) flow_orientation must be away_from_root or toward_root")
    expected = role === :arterial ? :away_from_root : :toward_root
    flow_orientation === expected || error(
        "vessel tree $(tree_name) has role $(role) but flow_orientation " *
        "$(flow_orientation); expected $(expected)")
    return role, flow_orientation
end

function load_organ_config(path::AbstractString)
    cfg = TOML.parsefile(path)

    organ_name = cfg["organ"]["name"]
    nrb_path = get(cfg["organ"], "nrb_path", "")
    coordinate_scale = get(cfg["organ"], "coordinate_scale", 0.1)

    outer_surface = cfg["surfaces"]["outer"]
    cavity_surfaces = Vector{String}(cfg["surfaces"]["cavities"])
    reference_surface = get(cfg["surfaces"], "reference", "")

    vessel_trees = VesselTreeSpec[]
    for vt in cfg["vessel_trees"]
        role = _parse_enum(get(vt, "role", "arterial"),
            (:arterial, :venous), "vessel_trees.role")
        default_flow = role === :arterial ? "away_from_root" : "toward_root"
        flow_orientation = _parse_enum(
            get(vt, "flow_orientation", default_flow),
            (:away_from_root, :toward_root),
            "vessel_trees.flow_orientation")
        _validate_vessel_role(role, flow_orientation, vt["name"])
        push!(vessel_trees, VesselTreeSpec(
            vt["name"],
            Vector{String}(vt["surface_names"]),
            get(vt, "color", "#888888"),
            get(vt, "root_anchor_surface", ""),
            Float64(get(vt, "target_flow_ml_min", 0.0)),
            Float64(get(vt, "root_capacity_diameter_cm", 0.0)),
            _parse_root_capacity_diameter_mode(get(vt, "root_capacity_diameter_mode", "proximal_root_segment")),
            Float64(get(vt, "root_diameter_override_cm", 0.0)),
            role,
            flow_orientation,
            String(get(vt, "outlet", get(vt, "root_anchor_surface", ""))),
        ))
    end

    dom = get(cfg, "domain", Dict())
    voxel_spacing_cm = get(dom, "voxel_spacing_cm", 0.05)
    outer_samples = let os = get(dom, "outer_samples", [96, 72])
        (Int(os[1]), Int(os[2]))
    end
    cavity_samples = let cs = get(dom, "cavity_samples", [56, 40])
        (Int(cs[1]), Int(cs[2]))
    end
    dilation_radius = get(dom, "dilation_radius", 1)
    tube_cavity_max_distance_cm = Float64(get(dom, "tube_cavity_max_distance_cm", Inf))
    !isnan(tube_cavity_max_distance_cm) &&
        (isinf(tube_cavity_max_distance_cm) || tube_cavity_max_distance_cm > 0.0) ||
        error("domain.tube_cavity_max_distance_cm must be positive or Inf")
    coarse_seed_cm = let cs = get(dom, "coarse_seed_cm", nothing)
        cs === nothing ? nothing : _parse_svector3(cs)
    end

    gr = get(cfg, "growth", Dict())
    growth_mode = Symbol(get(gr, "mode", "continue_from_xcat"))
    effective_supply_radius_cm = get(gr, "effective_supply_radius_cm", 0.0)
    capillary_diameter_cm = get(gr, "capillary_diameter_cm", 8e-4)
    # Default terminal_diameter_cm to capillary_diameter_cm if not specified — backwards compat
    terminal_diameter_cm = get(gr, "terminal_diameter_cm", capillary_diameter_cm)
    max_new_branches_per_tree = get(gr, "max_new_branches_per_tree", 220)
    graph_neighbors = get(gr, "graph_neighbors", 12)
    min_frontier_separation_cm = get(gr, "min_frontier_separation_cm", 0.18)
    max_path_nodes = get(gr, "max_path_nodes", 20)
    frontier_batch = get(gr, "frontier_batch", 8)
    murray_gamma = get(gr, "murray_gamma", 3.0)
    proximal_murray_gamma = get(gr, "proximal_murray_gamma", murray_gamma)
    murray_transition_diameter_cm = get(gr, "murray_transition_diameter_cm", Inf)
    max_segment_length_cm = get(gr, "max_segment_length_cm", 0.1)
    smooth_passes = get(gr, "smooth_passes", 0)
    spline_density = get(gr, "spline_density", 1)
    coverage_stride = get(gr, "coverage_stride", 2)
    graph_stride = get(gr, "graph_stride", 0)
    coverage_stride > 0 || error("growth.coverage_stride must be positive")
    graph_stride >= 0 || error(
        "growth.graph_stride must be nonnegative; use 0 for the full legal-voxel route graph")
    graph_jitter_cm = get(gr, "graph_jitter_cm", 0.0)
    graph_jitter_seed = get(gr, "graph_jitter_seed", 0)
    graph_jitter_seed >= 0 || error("growth.graph_jitter_seed must be nonnegative")
    turn_penalty = get(gr, "turn_penalty", 0.0)
    route_shell_balance_weight = get(gr, "route_shell_balance_weight", 0.0)
    anchor_split_range = _parse_fraction_pair(get(gr, "anchor_split_range", [0.0, 1.0]), "anchor_split_range")
    terminal_bifurcation_split_fraction = get(gr, "terminal_bifurcation_split_fraction", 0.5)
    target_p95_distance_cm = get(gr, "target_p95_distance_cm", Inf)
    target_max_distance_cm = get(gr, "target_max_distance_cm", Inf)
    max_stall_rounds = get(gr, "max_stall_rounds", 0)
    stall_warmup_rounds = get(gr, "stall_warmup_rounds", 0)
    hydraulic_cost_weight = get(gr, "hydraulic_cost_weight", 0.0)
    hydraulic_rank_candidate_factor = get(gr, "hydraulic_rank_candidate_factor", 0)
    hydraulic_reference_length_cm = get(gr, "hydraulic_reference_length_cm", 1.0)
    hydraulic_existing_path_weight = get(gr, "hydraulic_existing_path_weight", 0.0)
    min_hydraulic_score_cm = get(gr, "min_hydraulic_score_cm", 0.0)
    max_new_branch_resistance_rel = get(gr, "max_new_branch_resistance_rel", Inf)
    max_terminal_path_resistance_rel = get(gr, "max_terminal_path_resistance_rel", Inf)
    blood_viscosity_poise = get(gr, "blood_viscosity_poise", 0.035)
    min_initial_territory_fraction = get(gr, "min_initial_territory_fraction", 0.0)
    max_initial_territory_points_per_tree = get(gr, "max_initial_territory_points_per_tree", 1024)
    maintain_initial_territory_floor = get(gr, "maintain_initial_territory_floor", false)

    build = get(cfg, "construction", Dict())
    construction = ConstructionConfig(
        _parse_enum(get(build, "objective", "minimum_work"),
            (:minimum_work, :incremental_vascular_volume),
            "construction.objective"),
        Int(get(build, "anchor_candidate_count", 1)),
        Float64(get(build, "comparable_diameter_ratio", 2.0)),
        Float64(get(build, "comparable_length_ratio", 4.0)),
        Bool(get(build, "optimize_branchpoint", true)),
        _parse_enum(get(build, "gpu_mode", "auto"),
            (:auto, :cpu, :required), "construction.gpu_mode"),
        Int(get(build, "gpu_device_count", 1)),
        Int(get(build, "speculative_batch_size", 1)),
        Int(get(build, "route_worker_count", 0)),
        Int(get(build, "route_workspace_memory_budget_mb", 4096)),
        _parse_enum(get(build, "hierarchy_partition_method", "pca_median"),
            (:pca_median, :balanced_morton),
            "construction.hierarchy_partition_method"),
        Int(get(build, "frontier_refinement_rounds", 0)),
        Int(get(build, "minimum_frontier_batch", 1)),
        Bool(get(build, "gpu_conflict_screening", false)),
        Bool(get(build, "gpu_collision_offload", false)),
        Int(get(build, "gpu_collision_min_pairs", 512)),
        _parse_enum(get(build, "gpu_source_offload_mode", "adaptive"),
            (:never, :adaptive, :always),
            "construction.gpu_source_offload_mode"),
        Float64(get(build, "gpu_source_activation_seconds", 0.01)),
        Bool(get(build, "use_indexed_anchor", true)),
        Bool(get(build, "use_astar_routing", true)),
        Bool(get(build, "snap_terminal_to_target", false)),
        Float64(get(build, "max_terminal_snap_cm", Inf)),
        Float64(get(build, "max_anchor_gap_cm", 0.0)),
        _parse_enum(get(
            build, "anchor_gap_discretization_margin", "none"),
            (:none, :voxel_half_diagonal),
            "construction.anchor_gap_discretization_margin"),
        Int(get(build, "frontier_candidate_factor", 0)),
        Bool(get(build, "precompute_target_graph_indices", true)),
        Float64(get(build, "min_graph_largest_component_fraction", 0.0)),
        Float64(get(build, "max_unclaimed_target_fraction", 1.0)),
    )
    construction.gpu_device_count >= 1 || error(
        "construction.gpu_device_count must be positive")
    construction.speculative_batch_size >= 1 || error(
        "construction.speculative_batch_size must be positive")
    construction.route_worker_count >= 0 || error(
        "construction.route_worker_count must be nonnegative; use zero for auto")
    construction.route_workspace_memory_budget_mb >= 64 || error(
        "construction.route_workspace_memory_budget_mb must be at least 64")
    isfinite(construction.max_anchor_gap_cm) &&
        construction.max_anchor_gap_cm >= 0.0 || error(
        "construction.max_anchor_gap_cm must be finite and nonnegative")

    seed_points = Dict{String, SVector{3,Float64}}()
    if haskey(cfg, "seed_points")
        for (k, v) in cfg["seed_points"]
            seed_points[k] = _parse_svector3(v)
        end
    end

    return OrganConfig(
        organ_name, nrb_path, coordinate_scale,
        outer_surface, cavity_surfaces,
        vessel_trees, reference_surface,
        voxel_spacing_cm, outer_samples, cavity_samples, dilation_radius, tube_cavity_max_distance_cm, coarse_seed_cm,
        growth_mode, effective_supply_radius_cm, capillary_diameter_cm, terminal_diameter_cm,
        max_new_branches_per_tree, graph_neighbors, min_frontier_separation_cm,
        max_path_nodes, frontier_batch, murray_gamma, proximal_murray_gamma, murray_transition_diameter_cm, max_segment_length_cm,
        smooth_passes, spline_density, coverage_stride, graph_stride, graph_jitter_cm, graph_jitter_seed, turn_penalty,
        route_shell_balance_weight, anchor_split_range, terminal_bifurcation_split_fraction,
        target_p95_distance_cm, target_max_distance_cm, max_stall_rounds, stall_warmup_rounds,
        hydraulic_cost_weight, hydraulic_rank_candidate_factor, hydraulic_reference_length_cm, hydraulic_existing_path_weight,
        min_hydraulic_score_cm, max_new_branch_resistance_rel, max_terminal_path_resistance_rel,
        blood_viscosity_poise, min_initial_territory_fraction, max_initial_territory_points_per_tree,
        maintain_initial_territory_floor,
        construction,
        seed_points,
    )
end
