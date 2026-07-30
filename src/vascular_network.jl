"""
Network-level metadata for a constructed vascular tree.

`GrowthTree` remains a purely geometric rooted tree.  The wrapper prevents a
geometric rooting convention from being confused with physiological flow:
arterial flow is away from the root, whereas a coronary venous tree is stored
from its central outlet outward but carries blood toward that root.
"""
struct VascularNetwork
    name::String
    role::Symbol
    flow_orientation::Symbol
    outlet::String
    tree::GrowthTree
    provenance::Symbol
end

function VascularNetwork(name::AbstractString, role::Symbol,
                         flow_orientation::Symbol, outlet::AbstractString,
                         tree::GrowthTree; provenance::Symbol=:xcat_plus_predicted)
    _validate_vessel_role(role, flow_orientation, name)
    provenance in (:xcat, :predicted, :xcat_plus_predicted) || error(
        "vascular-network provenance must be xcat, predicted, or xcat_plus_predicted")
    tree.name == name || error(
        "vascular-network name $(name) does not match tree name $(tree.name)")
    return VascularNetwork(String(name), role, flow_orientation,
        String(outlet), tree, provenance)
end

VascularNetwork(spec::VesselTreeSpec, tree::GrowthTree;
                provenance::Symbol=:xcat_plus_predicted) =
    VascularNetwork(spec.name, spec.role, spec.flow_orientation,
        spec.outlet, tree; provenance=provenance)

"""
One unresolved microvascular exchange bed shared by an arterial and a venous
terminal.  The endpoint pair is deliberately distinct: it reserves a finite
microvascular gap and never creates a fictitious direct artery-to-vein edge.
"""
struct PerfusionBed
    id::Int
    center_cm::SVector{3, Float64}
    arterial_endpoint_cm::SVector{3, Float64}
    venous_endpoint_cm::SVector{3, Float64}
    tissue_weight::Float64
    arterial_network::String
    venous_network::String
    exchange_model::Symbol
end

function _perfusion_local_wall_normal(domain::VoxelShellDomain,
                                      point::SVector{3, Float64})
    outer_index, _, _ = _nearest_surface_info(
        domain.outer_surface_points, domain.outer_surface_normals,
        domain.outer_query_grid, point)
    outer_point = SVector{3, Float64}(
        domain.outer_surface_points[outer_index, :])
    outer_normal = SVector{3, Float64}(
        domain.outer_surface_normals[outer_index, :])

    nearest_cavity_point = nothing
    nearest_cavity_distance = Inf
    for cavity in eachindex(domain.cavity_surface_points)
        cavity_index, _, distance_cm = _nearest_surface_info(
            domain.cavity_surface_points[cavity],
            domain.cavity_surface_normals[cavity],
            domain.cavity_query_grids[cavity], point)
        distance_cm < nearest_cavity_distance || continue
        nearest_cavity_distance = distance_cm
        nearest_cavity_point = SVector{3, Float64}(
            domain.cavity_surface_points[cavity][cavity_index, :])
    end
    wall_vector = nearest_cavity_point === nothing ? outer_normal :
        outer_point - (nearest_cavity_point::SVector{3, Float64})
    norm(wall_vector) > 128eps(Float64) || (wall_vector = outer_normal)
    norm(wall_vector) > 128eps(Float64) || error(
        "cannot resolve a local myocardial wall normal")
    return wall_vector / norm(wall_vector)
end

function _perfusion_tangent_basis(normal::SVector{3, Float64})
    axes = (SVector(1.0, 0.0, 0.0),
            SVector(0.0, 1.0, 0.0),
            SVector(0.0, 0.0, 1.0))
    reference = axes[argmin([
        abs(dot(normal, axis)) for axis in axes])]
    first_tangent = cross(normal, reference)
    norm(first_tangent) > 128eps(Float64) || error(
        "cannot resolve a myocardial tangent basis")
    first_tangent /= norm(first_tangent)
    second_tangent = cross(normal, first_tangent)
    second_tangent /= norm(second_tangent)
    return first_tangent, second_tangent
end

"""
Return a deterministic full-cycle permutation of `1:candidate_count`.

The stride is the integer coprime to `candidate_count` nearest
`candidate_count / φ`.  A full cycle therefore visits every candidate exactly
once, while any early accepted prefix is not the spatial scan prefix emitted
by the BCC materializer.  This suppresses axis/slice truncation bias when an
oversized preconstruction candidate pool is stopped after the requested number
of feasible beds.  It is not treated as a coverage proof; coverage is audited
against an independent quadrature.
"""
function _systematic_perfusion_candidate_order(candidate_count::Int)
    candidate_count > 0 || error(
        "perfusion candidate count must be positive")
    candidate_count == 1 && return (order=Int[1], stride=1)
    golden_ratio = (1.0 + sqrt(5.0)) / 2.0
    target_stride = clamp(
        round(Int, candidate_count / golden_ratio), 1, candidate_count - 1)
    stride = 0
    for delta in 0:(candidate_count - 2)
        lower = target_stride - delta
        if lower >= 1 && gcd(lower, candidate_count) == 1
            stride = lower
            break
        end
        upper = target_stride + delta
        if delta > 0 && upper < candidate_count &&
                gcd(upper, candidate_count) == 1
            stride = upper
            break
        end
    end
    stride > 0 || error(
        "could not construct a coprime perfusion candidate stride")
    order = Vector{Int}(undef, candidate_count)
    @inbounds for position in eachindex(order)
        order[position] = mod1(1 + (position - 1) * stride, candidate_count)
    end
    return (order=order, stride=stride)
end

"""
    plan_perfusion_beds(domain, centers; ...)

Create deterministic paired construction endpoints around prescribed tissue
centers.  The pair lies in the local myocardial tangent plane so the planner
does not invent a systematic endocardial/epicardial bias.  Its centerline
separation is exactly the sum of terminal radii plus the declared unresolved
exchange gap.  A bounded angular search changes orientation only; it never
shrinks the physical clearance or moves the supplied bed center.
"""
function plan_perfusion_beds(
        domain::VoxelShellDomain,
        centers_cm::Matrix{Float64};
        arterial_terminal_diameter_cm::Float64,
        venous_terminal_diameter_cm::Float64,
        minimum_exchange_gap_cm::Float64,
        tissue_weights::AbstractVector{<:Real}=
            ones(Float64, size(centers_cm, 1)),
        angular_candidates::Int=16,
        fixed_collision_obstacles=(),
        audit_same_network_separation::Bool=true,
        reject_infeasible_candidates::Bool=false,
        maximum_accepted_beds::Int=size(centers_cm, 1),
        use_gpu::Bool=false,
        gpu_device_count::Int=1,
        center_minimum_separation_cm::Union{Nothing, Float64}=nothing)
    size(centers_cm, 2) == 3 || error(
        "perfusion-bed centers must have three coordinate columns")
    all(isfinite, centers_cm) || error(
        "perfusion-bed centers must be finite")
    arterial_terminal_diameter_cm > 0.0 &&
        isfinite(arterial_terminal_diameter_cm) || error(
        "arterial terminal diameter must be finite and positive")
    venous_terminal_diameter_cm > 0.0 &&
        isfinite(venous_terminal_diameter_cm) || error(
        "venous terminal diameter must be finite and positive")
    minimum_exchange_gap_cm >= 0.0 && isfinite(minimum_exchange_gap_cm) ||
        error("minimum exchange gap must be finite and nonnegative")
    length(tissue_weights) == size(centers_cm, 1) || error(
        "perfusion-bed tissue weights must match the center count")
    all(weight -> isfinite(weight) && weight > 0.0, tissue_weights) || error(
        "perfusion-bed tissue weights must be finite and positive")
    angular_candidates >= 4 || error(
        "perfusion-bed angular candidate count must be at least four")
    1 <= maximum_accepted_beds <= size(centers_cm, 1) || error(
        "maximum accepted beds must be positive and no larger than the candidate count")
    gpu_device_count == 1 || error(
        "perfusion-bed planning requires exactly one visible GPU")
    center_minimum_separation_cm === nothing ||
        (isfinite(center_minimum_separation_cm) &&
         center_minimum_separation_cm > 0.0) || error(
        "center minimum-separation certificate must be finite and positive")

    candidate_count = size(centers_cm, 1)
    candidate_traversal = reject_infeasible_candidates ?
        _systematic_perfusion_candidate_order(candidate_count) :
        (order=collect(axes(centers_cm, 1)), stride=1)
    arterial_points = Matrix{Float64}(undef, maximum_accepted_beds, 3)
    venous_points = Matrix{Float64}(undef, maximum_accepted_beds, 3)
    beds = PerfusionBed[]
    accepted_candidate_indices = Int[]
    rejected_candidate_indices = Int[]
    separation_cm = 0.5 * arterial_terminal_diameter_cm +
        0.5 * venous_terminal_diameter_cm + minimum_exchange_gap_cm
    candidate_plan = _plan_perfusion_bed_candidates(
        domain, centers_cm;
        separation_cm=separation_cm,
        arterial_terminal_radius_cm=
            0.5 * arterial_terminal_diameter_cm,
        venous_terminal_radius_cm=0.5 * venous_terminal_diameter_cm,
        angular_candidates=angular_candidates,
        fixed_collision_obstacles=fixed_collision_obstacles,
        use_gpu=use_gpu,
        gpu_device_count=gpu_device_count)
    for candidate_index in candidate_traversal.order
        length(beds) == maximum_accepted_beds && break
        center = SVector(
            centers_cm[candidate_index, 1], centers_cm[candidate_index, 2],
            centers_cm[candidate_index, 3])
        if !candidate_plan.feasible[candidate_index]
            if reject_infeasible_candidates
                push!(rejected_candidate_indices, candidate_index)
                continue
            end
            error("no bounded tangent orientation keeps perfusion bed " *
                  "candidate $(candidate_index) in myocardium")
        end
        arterial = SVector{3, Float64}(
            candidate_plan.arterial_points_cm[candidate_index, 1],
            candidate_plan.arterial_points_cm[candidate_index, 2],
            candidate_plan.arterial_points_cm[candidate_index, 3])
        venous = SVector{3, Float64}(
            candidate_plan.venous_points_cm[candidate_index, 1],
            candidate_plan.venous_points_cm[candidate_index, 2],
            candidate_plan.venous_points_cm[candidate_index, 3])
        coordinate_scale_cm = max(maximum(abs, center), separation_cm, 1.0)
        realized_separation_cm = norm(venous - arterial)
        roundoff_allowance_cm = 32eps(coordinate_scale_cm)
        realized_separation_cm + roundoff_allowance_cm >= separation_cm ||
            error("perfusion-bed endpoint separation lost its physical bound")
        bed = length(beds) + 1
        arterial_points[bed, :] .= arterial
        venous_points[bed, :] .= venous
        push!(beds, PerfusionBed(
            bed, center, arterial, venous,
            Float64(tissue_weights[candidate_index]),
            "", "", :lumped_microvascular_exchange))
        push!(accepted_candidate_indices, candidate_index)
    end
    length(beds) == maximum_accepted_beds || error(
        "only $(length(beds)) of $(maximum_accepted_beds) required perfusion " *
        "beds were feasible in $(candidate_count) deterministic candidates")
    bed_count = length(beds)

    certified_center_bound = center_minimum_separation_cm !== nothing &&
        bed_count > 1
    maximum_endpoint_offset_cm = 0.0
    minimum_paired_separation_cm = Inf
    if certified_center_bound
        coordinate_scale_cm = max(maximum(abs, arterial_points; init=1.0),
            maximum(abs, venous_points; init=1.0), 1.0)
        for bed in 1:bed_count
            center = SVector{3, Float64}(
                centers_cm[accepted_candidate_indices[bed], 1],
                centers_cm[accepted_candidate_indices[bed], 2],
                centers_cm[accepted_candidate_indices[bed], 3])
            arterial = SVector{3, Float64}(
                arterial_points[bed, 1], arterial_points[bed, 2],
                arterial_points[bed, 3])
            venous = SVector{3, Float64}(
                venous_points[bed, 1], venous_points[bed, 2],
                venous_points[bed, 3])
            maximum_endpoint_offset_cm = max(
                maximum_endpoint_offset_cm,
                norm(arterial - center), norm(venous - center))
            minimum_paired_separation_cm = min(
                minimum_paired_separation_cm, norm(venous - arterial))
        end
        offset_upper_cm = maximum_endpoint_offset_cm *
            (1.0 + 256eps(Float64)) + 256eps(coordinate_scale_cm)
        triangle_roundoff_guard_cm = 256eps(coordinate_scale_cm)
        unmatched_endpoint_lower_bound_cm = max(
            center_minimum_separation_cm - 2.0 * offset_upper_cm -
                triangle_roundoff_guard_cm,
            0.0)
        paired_lower_bound_cm = max(
            minimum_paired_separation_cm - triangle_roundoff_guard_cm,
            0.0)
        arterial_minimum = (
            distance_cm=unmatched_endpoint_lower_bound_cm,
            first_site=0,
            second_site=0,
            value_kind=:certified_triangle_inequality_lower_bound)
        venous_minimum = arterial_minimum
        cross_minimum_distance_cm = min(
            unmatched_endpoint_lower_bound_cm, paired_lower_bound_cm)
        arterial_cross_site = 0
        venous_cross_site = 0
    else
        arterial_minimum = bed_count <= 1 ?
            (distance_cm=Inf, first_site=1, second_site=0,
             value_kind=:exact) :
            merge(_minimum_site_separation(arterial_points),
                (value_kind=:exact,))
        venous_minimum = bed_count <= 1 ?
            (distance_cm=Inf, first_site=1, second_site=0,
             value_kind=:exact) :
            merge(_minimum_site_separation(venous_points),
                (value_kind=:exact,))
        cross_partition = _exact_nearest_site_partition_cpu(
            arterial_points, venous_points)
        cross_minimum_distance2, arterial_cross_site = findmin(
            cross_partition.distances2)
        venous_cross_site = Int(
            cross_partition.owners[arterial_cross_site])
        cross_minimum_distance_cm = sqrt(cross_minimum_distance2)
    end
    if audit_same_network_separation
        arterial_minimum.distance_cm >= arterial_terminal_diameter_cm *
            (1.0 - 1.0e-9) || error(
            "arterial bed endpoints $(arterial_minimum.first_site) and " *
            "$(arterial_minimum.second_site) violate terminal capsule clearance")
        venous_minimum.distance_cm >= venous_terminal_diameter_cm *
            (1.0 - 1.0e-9) || error(
            "venous bed endpoints $(venous_minimum.first_site) and " *
            "$(venous_minimum.second_site) violate terminal capsule clearance")
    end
    cross_clearance_cm = 0.5 * arterial_terminal_diameter_cm +
        0.5 * venous_terminal_diameter_cm
    cross_minimum_distance_cm >= cross_clearance_cm * (1.0 - 1.0e-9) ||
        error("arterial bed endpoint $(arterial_cross_site) and venous bed " *
              "endpoint $(venous_cross_site) violate cross-network terminal " *
              "capsule clearance")
    return (
        beds=beds,
        arterial_endpoints_cm=arterial_points,
        venous_endpoints_cm=venous_points,
        endpoint_separation_cm=separation_cm,
        minimum_exchange_gap_cm=minimum_exchange_gap_cm,
        arterial_minimum_site_separation_cm=arterial_minimum.distance_cm,
        venous_minimum_site_separation_cm=venous_minimum.distance_cm,
        cross_network_minimum_site_separation_cm=
            cross_minimum_distance_cm,
        cross_network_minimum_arterial_site=arterial_cross_site,
        cross_network_minimum_venous_site=venous_cross_site,
        source_candidate_count=candidate_count,
        accepted_candidate_indices=accepted_candidate_indices,
        rejected_candidate_indices=rejected_candidate_indices,
        rejected_candidate_count=length(rejected_candidate_indices),
        candidate_order_policy=reject_infeasible_candidates ?
            :systematic_coprime_stride : :input_order,
        candidate_order_stride=candidate_traversal.stride,
        candidate_planning_audit=candidate_plan.audit,
        site_separation_audit_method=certified_center_bound ?
            :bcc_center_separation_triangle_inequality_certificate :
            :exact_endpoint_nearest_neighbor,
        source_center_minimum_separation_cm=
            center_minimum_separation_cm,
        maximum_endpoint_offset_cm=maximum_endpoint_offset_cm,
    )
end

function assign_perfusion_bed_networks(
        beds::Vector{PerfusionBed},
        arterial_owners::AbstractVector{<:Integer},
        arterial_names::AbstractVector{<:AbstractString},
        venous_owners::AbstractVector{<:Integer},
        venous_names::AbstractVector{<:AbstractString})
    length(arterial_owners) == length(beds) || error(
        "arterial bed ownership must match the bed count")
    length(venous_owners) == length(beds) || error(
        "venous bed ownership must match the bed count")
    assigned = Vector{PerfusionBed}(undef, length(beds))
    for index in eachindex(beds)
        arterial_owner = Int(arterial_owners[index])
        venous_owner = Int(venous_owners[index])
        checkbounds(arterial_names, arterial_owner)
        checkbounds(venous_names, venous_owner)
        bed = beds[index]
        assigned[index] = PerfusionBed(
            bed.id, bed.center_cm, bed.arterial_endpoint_cm,
            bed.venous_endpoint_cm, bed.tissue_weight,
            String(arterial_names[arterial_owner]),
            String(venous_names[venous_owner]), bed.exchange_model)
    end
    return assigned
end

"""Build the exact finite-radius obstacle record consumed by growth routing."""
function growth_collision_obstacle(network::VascularNetwork)
    tree = network.tree
    radii_cm = 0.5 .* tree.segment_diameter_cm
    all(radius -> isfinite(radius) && radius > 0.0, radii_cm) || error(
        "network $(network.name) contains a nonpositive obstacle radius")
    return (
        name=network.name,
        tree=tree,
        segment_index=build_segment_index(tree),
        radii_cm=radii_cm,
        maximum_radius_cm=maximum(radii_cm; init=0.0),
    )
end

function _vascular_owned_points(points_cm::Matrix{Float64}, owners,
                                owner::Int)
    indices = findall(value -> Int(value) == owner, owners)
    return points_cm[indices, :], indices
end

"""
Assign independent coverage quadrature to the owner of its exact nearest
prescribed bed center.

Construction ownership may be capacity constrained.  Repartitioning audit
points directly from the fixed XCAT trunks would define a second, inconsistent
territory boundary and could audit a tree against tissue assigned to another
root.  Nearest-bed inheritance instead extends the already accepted discrete
territory into a Voronoi quadrature without moving a bed or changing capacity.
"""
function _inherit_coverage_ownership_from_beds(
        audit_points_cm::Matrix{Float64}, bed_centers_cm::Matrix{Float64},
        bed_owners::AbstractVector{<:Integer},
        names::AbstractVector{<:AbstractString})
    length(bed_owners) == size(bed_centers_cm, 1) || error(
        "bed ownership must match the prescribed bed-center count")
    tree_count = length(names)
    tree_count > 0 || error(
        "coverage ownership inheritance requires at least one tree")
    all(owner -> 1 <= owner <= tree_count, bed_owners) || error(
        "bed ownership contains an invalid tree index")
    nearest_bed = _exact_nearest_site_partition_cpu(
        audit_points_cm, bed_centers_cm)
    owners = Vector{Int32}(undef, size(audit_points_cm, 1))
    counts = zeros(Int, tree_count)
    @inbounds for point in eachindex(owners)
        owner = Int(bed_owners[Int(nearest_bed.owners[point])])
        owners[point] = Int32(owner)
        counts[owner] += 1
    end
    sum(counts) == length(owners) || error(
        "inherited coverage ownership did not conserve audit points")
    audits = Vector{NamedTuple}(undef, tree_count)
    for tree in 1:tree_count
        distances_cm = Float64[
            sqrt(nearest_bed.distances2[point])
            for point in eachindex(owners) if owners[point] == tree]
        isempty(distances_cm) && error(
            "nearest-bed audit inheritance left tree $(names[tree]) without coverage points")
        quantiles = Statistics.quantile!(distances_cm, [0.50, 0.95])
        audits[tree] = (
            name=String(names[tree]),
            points=counts[tree],
            fraction=counts[tree] / length(owners),
            p50_distance_to_bed_cm=quantiles[1],
            p95_distance_to_bed_cm=quantiles[2],
            max_distance_to_bed_cm=maximum(distances_cm))
    end
    return (
        owners=owners,
        counts=counts,
        audits=audits,
        nearest_bed_indices=nearest_bed.owners,
        nearest_bed_distances2_cm2=nearest_bed.distances2,
        assignment_policy=:exact_nearest_bed_owner_inheritance,
        backend=nearest_bed.backend)
end

"""
    grow_coupled_vascular_networks!(arteries, veins, domain; ...)

Construct arterial and venous trees from one predeclared perfusion-bed plan.
All outlet sites and both independent fixed-vessel ownership partitions are
computed before mutation.  Networks are then committed in deterministic
decreasing-demand order.  Every route sees every other network as a
finite-radius obstacle; already constructed networks contribute their final
geometry and networks not yet constructed contribute their immutable XCAT
geometry.  This sequential exact commit rule is order-aware, not a claim of a
globally optimal simultaneous multicommodity routing solution.
"""
function grow_coupled_vascular_networks!(
        arterial_networks::Dict{String, VascularNetwork},
        venous_networks::Dict{String, VascularNetwork},
        domain::VoxelShellDomain;
        bed_plan,
        graph_points_cm::Matrix{Float64},
        coverage_audit_points_cm::Union{Nothing, Matrix{Float64}}=nothing,
        arterial_weights::Dict{String, Float64}=Dict{String, Float64}(),
        venous_weights::Dict{String, Float64}=Dict{String, Float64}(),
        arterial_target_counts::Union{Nothing, Vector{Int}}=nothing,
        venous_target_counts::Union{Nothing, Vector{Int}}=nothing,
        use_gpu_for_partition::Bool=false,
        graph_neighbors::Int=26,
        route_shell_balance_weight::Float64=0.0,
        gamma::Float64=3.0,
        proximal_gamma::Float64=gamma,
        murray_transition_diameter_cm::Float64=Inf,
        max_segment_length_cm::Float64=0.05,
        max_path_nodes::Int=64,
        smooth_passes::Int=0,
        spline_density::Int=1,
        self_clearance_conflict_state_limit::Int=256,
        target_p95_distance_cm::Float64=Inf,
        target_max_distance_cm::Float64=Inf,
        max_anchor_gap_cm::Float64=Inf,
        max_terminal_snap_cm::Float64=Inf,
        use_gpu::Bool=gpu_available(),
        gpu_device_count::Int=1,
        partition_gpu_device_count::Int=gpu_device_count,
        speculative_batch_size::Int=1,
        route_worker_count::Int=0,
        route_workspace_memory_budget_mb::Int=4096,
        hierarchy_partition_method::Symbol=:pca_median,
        descendant_construction_backend::Symbol=:serial_speculative,
        global_reroute_wave_limit::Int=64,
        gpu_collision_min_pairs::Int=512,
        root_anchor_candidate_count::Int=16,
        root_ingress_portals_per_anchor::Int=4,
        root_assignment_maximum_relative_gap_ppm::Int=0,
        root_assignment_neighborhood_passes::Int=2,
        root_assignment_neighborhood_node_limit::Int=65_536,
        root_assignment_global_node_limit::Int=500_000,
        bifurcation_search_hops::Int=4,
        bifurcation_candidate_count::Int=64,
        fixed_segment_flow_policy::Symbol=:hard_murray_capacity,
        route_graph_require_six_face_connectivity::Bool=false,
        route_graph_connectivity_block_size::Int=0,
        route_graph_cache_path::Union{Nothing, AbstractString}=nothing,
        checkpoint_root::Union{Nothing, AbstractString}=nothing,
        checkpoint_interval_seconds::Real=Inf,
        checkpoint_keep::Int=2)
    isempty(arterial_networks) && error(
        "coupled construction requires at least one arterial network")
    isempty(venous_networks) && error(
        "coupled construction requires at least one venous network")
    all(network.role === :arterial &&
        network.flow_orientation === :away_from_root
        for network in values(arterial_networks)) || error(
        "arterial construction dictionary contains a non-arterial network")
    all(network.role === :venous &&
        network.flow_orientation === :toward_root
        for network in values(venous_networks)) || error(
        "venous construction dictionary contains a non-venous network")
    size(graph_points_cm, 2) == 3 || error(
        "coupled route-graph points must have three columns")

    beds = bed_plan.beds
    arterial_endpoints_cm = bed_plan.arterial_endpoints_cm
    venous_endpoints_cm = bed_plan.venous_endpoints_cm
    length(beds) == size(arterial_endpoints_cm, 1) ==
        size(venous_endpoints_cm, 1) || error(
        "coupled bed plan has inconsistent endpoint counts")
    isempty(beds) && error("coupled construction requires at least one bed")
    first_weight = first(beds).tissue_weight
    all(bed -> bed.tissue_weight == first_weight, beds) || error(
        "prospective Murray construction currently requires equal-flow beds; " *
        "encode nonuniform demand by a validated discrete equal-flow quadrature")

    arterial_names = sort!(collect(keys(arterial_networks)))
    venous_names = sort!(collect(keys(venous_networks)))
    arterial_trees = [arterial_networks[name].tree for name in arterial_names]
    venous_trees = [venous_networks[name].tree for name in venous_names]
    arterial_weight_vector = [get(arterial_weights, name, 1.0)
                              for name in arterial_names]
    venous_weight_vector = [get(venous_weights, name, 1.0)
                            for name in venous_names]
    centers_cm = Matrix{Float64}(undef, length(beds), 3)
    for bed in beds
        centers_cm[bed.id, :] .= bed.center_cm
    end
    audit_points_cm = coverage_audit_points_cm === nothing ?
        centers_cm : coverage_audit_points_cm
    size(audit_points_cm, 2) == 3 || error(
        "coupled coverage-audit points must have three columns")
    all(isfinite, audit_points_cm) || error(
        "coupled coverage-audit points must be finite")
    arterial_partition = partition_demand_points_by_tree(
        arterial_trees, centers_cm;
        weights=arterial_weight_vector, names=arterial_names,
        target_counts=arterial_target_counts,
        use_gpu=use_gpu_for_partition &&
            arterial_target_counts !== nothing,
        gpu_device_count=partition_gpu_device_count)
    venous_partition = partition_demand_points_by_tree(
        venous_trees, centers_cm;
        weights=venous_weight_vector, names=venous_names,
        target_counts=venous_target_counts,
        use_gpu=use_gpu_for_partition &&
            venous_target_counts !== nothing,
        gpu_device_count=partition_gpu_device_count)
    arterial_audit_partition = _inherit_coverage_ownership_from_beds(
        audit_points_cm, centers_cm, arterial_partition.owners,
        arterial_names)
    venous_audit_partition = _inherit_coverage_ownership_from_beds(
        audit_points_cm, centers_cm, venous_partition.owners,
        venous_names)
    assigned_beds = assign_perfusion_bed_networks(
        beds, arterial_partition.owners, arterial_names,
        venous_partition.owners, venous_names)

    all_networks() = vcat(
        [arterial_networks[name] for name in arterial_names],
        [venous_networks[name] for name in venous_names])
    function reserved_outlets_for(current_name::String)
        # Count first and allocate exactly.  At production resolution the old
        # two-bed-endpoint upper bound transiently allocated hundreds of MiB
        # per network and then copied it, even when much of that buffer was the
        # current network's exempt outlets.
        reserved_count = 0
        for site in eachindex(beds)
            arterial_name = arterial_names[Int(arterial_partition.owners[site])]
            venous_name = venous_names[Int(venous_partition.owners[site])]
            reserved_count += arterial_name == current_name ? 0 : 1
            reserved_count += venous_name == current_name ? 0 : 1
        end
        points_cm = Matrix{Float64}(undef, reserved_count, 3)
        radii_cm = Vector{Float64}(undef, reserved_count)
        count = 0
        for site in eachindex(beds)
            arterial_owner = Int(arterial_partition.owners[site])
            arterial_name = arterial_names[arterial_owner]
            if arterial_name != current_name
                count += 1
                points_cm[count, :] .= arterial_endpoints_cm[site, :]
                radii_cm[count] =
                    0.5 * arterial_trees[arterial_owner].terminal_diameter_cm
            end
            venous_owner = Int(venous_partition.owners[site])
            venous_name = venous_names[venous_owner]
            if venous_name != current_name
                count += 1
                points_cm[count, :] .= venous_endpoints_cm[site, :]
                radii_cm[count] =
                    0.5 * venous_trees[venous_owner].terminal_diameter_cm
            end
        end
        count == reserved_count || error(
            "reserved-outlet exact allocation count changed while filling")
        return (points_cm=points_cm, radii_cm=radii_cm)
    end
    results = Dict{String, Any}()
    function construct_role!(role::Symbol, names::Vector{String}, networks,
                             endpoints_cm::Matrix{Float64}, partition,
                             audit_partition)
        order = sort(collect(eachindex(names)); by=index ->
            (-partition.counts[index], names[index]))
        for owner in order
            name = names[owner]
            network = networks[name]
            planned_points, bed_indices = _vascular_owned_points(
                endpoints_cm, partition.owners, owner)
            coverage_points, audit_indices = _vascular_owned_points(
                audit_points_cm, audit_partition.owners, owner)
            external_obstacles = Tuple(growth_collision_obstacle(other)
                for other in all_networks() if other.name != name)
            reserved_outlets = reserved_outlets_for(name)
            checkpoint_dir = checkpoint_root === nothing ? nothing :
                joinpath(String(checkpoint_root), String(role), name)
            single_tree = Dict(name => network.tree)
            println("[coupled-construction] role=$(role) network=$(name) " *
                    "beds=$(length(bed_indices)) external_networks=" *
                    "$(length(external_obstacles)) reserved_outlets=" *
                    "$(size(reserved_outlets.points_cm, 1)) gpu=$(use_gpu)")
            flush(stdout)
            construction_started_at = time_ns()
            _, _, stats = grow_planned_hierarchy!(
                single_tree, domain;
                coverage_points_cm=coverage_points,
                planned_frontier_points_cm=planned_points,
                graph_points_cm=graph_points_cm,
                graph_neighbors=graph_neighbors,
                route_shell_balance_weight=route_shell_balance_weight,
                gamma=gamma,
                proximal_gamma=proximal_gamma,
                murray_transition_diameter_cm=
                    murray_transition_diameter_cm,
                max_segment_length_cm=max_segment_length_cm,
                max_path_nodes=max_path_nodes,
                smooth_passes=smooth_passes,
                spline_density=spline_density,
                self_clearance_conflict_state_limit=
                    self_clearance_conflict_state_limit,
                target_p95_distance_cm=target_p95_distance_cm,
                target_max_distance_cm=target_max_distance_cm,
                max_anchor_gap_cm=max_anchor_gap_cm,
                max_terminal_snap_cm=max_terminal_snap_cm,
                use_gpu=use_gpu,
                gpu_device_count=gpu_device_count,
                speculative_batch_size=speculative_batch_size,
                route_worker_count=route_worker_count,
                route_workspace_memory_budget_mb=
                    route_workspace_memory_budget_mb,
                hierarchy_partition_method=hierarchy_partition_method,
                descendant_construction_backend=
                    descendant_construction_backend,
                global_reroute_wave_limit=global_reroute_wave_limit,
                gpu_collision_min_pairs=gpu_collision_min_pairs,
                external_collision_obstacles=external_obstacles,
                reserved_outlet_points_cm=reserved_outlets.points_cm,
                reserved_outlet_radii_cm=reserved_outlets.radii_cm,
                root_anchor_candidate_count=root_anchor_candidate_count,
                root_ingress_portals_per_anchor=
                    root_ingress_portals_per_anchor,
                root_assignment_maximum_relative_gap_ppm=
                    root_assignment_maximum_relative_gap_ppm,
                root_assignment_neighborhood_passes=
                    root_assignment_neighborhood_passes,
                root_assignment_neighborhood_node_limit=
                    root_assignment_neighborhood_node_limit,
                root_assignment_global_node_limit=
                    root_assignment_global_node_limit,
                bifurcation_search_hops=bifurcation_search_hops,
                bifurcation_candidate_count=bifurcation_candidate_count,
                fixed_segment_flow_policy=fixed_segment_flow_policy,
                route_graph_require_six_face_connectivity=
                    route_graph_require_six_face_connectivity,
                route_graph_connectivity_block_size=
                    route_graph_connectivity_block_size,
                route_graph_cache_path=route_graph_cache_path,
                checkpoint_dir=checkpoint_dir,
                checkpoint_interval_seconds=checkpoint_interval_seconds,
                checkpoint_keep=checkpoint_keep)
            construction_seconds =
                (time_ns() - construction_started_at) / 1.0e9
            global_stats = stats["__global__"]
            global_stats.coverage_goal_reached || error(
                "coupled construction network $(name) completed every " *
                "prescribed terminal but failed independent coverage: " *
                "p95=$(global_stats.p95) cm (target " *
                "$(global_stats.target_p95_distance_cm)), max=" *
                "$(global_stats.max) cm (target " *
                "$(global_stats.target_max_distance_cm))")
            results[name] = (
                role=role,
                bed_indices=bed_indices,
                coverage_audit_indices=audit_indices,
                reserved_outlet_count=
                    size(reserved_outlets.points_cm, 1),
                construction_seconds=construction_seconds,
                stats=stats,
            )
        end
        return nothing
    end

    construct_role!(:arterial, arterial_names, arterial_networks,
        arterial_endpoints_cm, arterial_partition, arterial_audit_partition)
    construct_role!(:venous, venous_names, venous_networks,
        venous_endpoints_cm, venous_partition, venous_audit_partition)

    networks = all_networks()
    clearance_audits = Dict{Tuple{String, String}, Any}()
    for first_index in 1:(length(networks) - 1)
        for second_index in (first_index + 1):length(networks)
            first_network = networks[first_index]
            second_network = networks[second_index]
            audit = cross_network_clearance_audit(
                first_network, second_network)
            clearance_audits[(first_network.name, second_network.name)] = audit
            audit.valid || error(
                "final coupled audit found $(audit.predicted_overlap_count) " *
                "predicted cross-network overlaps between " *
                "$(first_network.name) and $(second_network.name)")
        end
    end
    return (
        beds=assigned_beds,
        arterial_partition=arterial_partition,
        venous_partition=venous_partition,
        arterial_coverage_audit_partition=arterial_audit_partition,
        venous_coverage_audit_partition=venous_audit_partition,
        network_results=results,
        cross_network_clearance_audits=clearance_audits,
        construction_order=:arteries_then_veins_decreasing_demand,
        gpu_screening_requested=use_gpu,
    )
end

"""
Audit two independently rooted networks with the same exact radius-sum capsule
predicate used during construction.  Immutable fixed-fixed input overlaps are
reported separately; any overlap involving predicted geometry is invalid.
"""
function cross_network_clearance_audit(
        first::VascularNetwork, second::VascularNetwork;
        relative_tolerance::Float64=1.0e-9)
    first.name != second.name || error(
        "cross-network clearance requires distinct networks")
    obstacle = growth_collision_obstacle(second)
    collisions = _growth_affected_external_tree_collisions(
        first.tree, eachindex(first.tree.segment_start), (obstacle,);
        relative_tolerance=relative_tolerance)
    fixed_fixed = NamedTuple[]
    predicted = NamedTuple[]
    for collision in collisions
        first_fixed = first.tree.is_xcat[collision.affected_segment]
        second_fixed = second.tree.is_xcat[collision.other_segment]
        detail = merge(collision, (
            first_network=first.name,
            second_network=second.name,
            first_fixed=first_fixed,
            second_fixed=second_fixed,
        ))
        if first_fixed && second_fixed
            push!(fixed_fixed, detail)
        else
            push!(predicted, detail)
        end
    end
    return (
        valid=isempty(predicted),
        predicted_overlap_count=length(predicted),
        immutable_fixed_overlap_count=length(fixed_fixed),
        predicted_overlaps=predicted,
        immutable_fixed_overlaps=fixed_fixed,
    )
end

function write_full_vascular_csv(path::AbstractString,
                                 networks::AbstractVector{VascularNetwork})
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "network,role,flow_orientation,outlet,provenance,segment_id," *
            "storage_start_vertex,storage_end_vertex,flow_from_vertex,flow_to_vertex," *
            "start_x_cm,start_y_cm,start_z_cm,end_x_cm,end_y_cm,end_z_cm," *
            "diameter_cm,is_xcat,label")
        for network in networks
            tree = network.tree
            for segment in eachindex(tree.segment_start)
                storage_start = tree.segment_start[segment]
                storage_end = tree.segment_end[segment]
                flow_from, flow_to = network.flow_orientation === :away_from_root ?
                    (storage_start, storage_end) : (storage_end, storage_start)
                start_point = tree.vertices[storage_start]
                end_point = tree.vertices[storage_end]
                println(io, join((
                    network.name, network.role, network.flow_orientation,
                    network.outlet, network.provenance, segment,
                    storage_start, storage_end, flow_from, flow_to,
                    start_point[1], start_point[2], start_point[3],
                    end_point[1], end_point[2], end_point[3],
                    tree.segment_diameter_cm[segment], tree.is_xcat[segment],
                    tree.segment_label[segment]), ','))
            end
        end
    end
    return path
end

function write_perfusion_bed_csv(path::AbstractString,
                                 beds::AbstractVector{PerfusionBed})
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "bed_id,center_x_cm,center_y_cm,center_z_cm," *
            "arterial_x_cm,arterial_y_cm,arterial_z_cm," *
            "venous_x_cm,venous_y_cm,venous_z_cm,tissue_weight," *
            "arterial_network,venous_network,exchange_model")
        for bed in beds
            println(io, join((
                bed.id, bed.center_cm[1], bed.center_cm[2], bed.center_cm[3],
                bed.arterial_endpoint_cm[1], bed.arterial_endpoint_cm[2],
                bed.arterial_endpoint_cm[3], bed.venous_endpoint_cm[1],
                bed.venous_endpoint_cm[2], bed.venous_endpoint_cm[3],
                bed.tissue_weight, bed.arterial_network, bed.venous_network,
                bed.exchange_model), ','))
        end
    end
    return path
end

"""Read the package's strict, comma-free perfusion-bed interchange format."""
function read_perfusion_bed_csv(path::AbstractString)
    isfile(path) || error("perfusion-bed CSV does not exist: $(path)")
    lines = readlines(path)
    isempty(lines) && error("perfusion-bed CSV is empty")
    expected_header =
        "bed_id,center_x_cm,center_y_cm,center_z_cm," *
        "arterial_x_cm,arterial_y_cm,arterial_z_cm," *
        "venous_x_cm,venous_y_cm,venous_z_cm,tissue_weight," *
        "arterial_network,venous_network,exchange_model"
    lines[1] == expected_header || error(
        "perfusion-bed CSV header does not match the supported schema")
    beds = Vector{PerfusionBed}(undef, length(lines) - 1)
    for position in eachindex(beds)
        fields = split(lines[position + 1], ','; keepempty=true)
        length(fields) == 14 || error(
            "perfusion-bed row $(position) does not contain 14 fields")
        bed_id = tryparse(Int, fields[1])
        bed_id == position || error(
            "perfusion-bed ids must be dense and ordered")
        numeric = Vector{Float64}(undef, 10)
        for field in 2:11
            parsed = tryparse(Float64, fields[field])
            parsed === nothing && error(
                "perfusion-bed row $(position) has a nonnumeric field")
            numeric[field - 1] = parsed
        end
        all(isfinite, numeric) || error(
            "perfusion-bed row $(position) contains nonfinite values")
        numeric[10] > 0.0 || error(
            "perfusion-bed row $(position) has nonpositive tissue weight")
        arterial_network = String(fields[12])
        venous_network = String(fields[13])
        isempty(arterial_network) && error(
            "perfusion-bed row $(position) has no arterial network")
        isempty(venous_network) && error(
            "perfusion-bed row $(position) has no venous network")
        exchange_model = Symbol(fields[14])
        exchange_model === :lumped_microvascular_exchange || error(
            "perfusion-bed row $(position) has an unsupported exchange model")
        beds[position] = PerfusionBed(
            bed_id::Int,
            SVector(numeric[1], numeric[2], numeric[3]),
            SVector(numeric[4], numeric[5], numeric[6]),
            SVector(numeric[7], numeric[8], numeric[9]),
            numeric[10], arterial_network, venous_network,
            exchange_model)
    end
    isempty(beds) && error(
        "perfusion-bed CSV contains no beds")
    return beds
end
