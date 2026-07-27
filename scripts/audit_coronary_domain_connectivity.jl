"""
    audit_coronary_domain_connectivity.jl

Read-only six-face voxel-connectivity audit for the XCAT coronary route domain.
It measures the union of tissue components containing endpoints of preserved
grown arterial segments, identifies disconnected components containing compact-
refinement proposals, and counts the exact deterministic demand sites inside
and outside the vascular-seed-connected union. It does not alter the mask or
vascular trees.

Six-face connectivity is the primary predicate because two voxels meeting only
along an edge or corner have zero shared area and therefore cannot provide a
finite-area route for a positive-radius vessel. For discretization diagnosis,
the audit also reports whether each six-face component would become connected
under 18- or 26-neighbor adjacency; those weaker contacts are never promoted to
eligible tissue by this script.

Usage:
    julia --project=. --threads=8 scripts/audit_coronary_domain_connectivity.jl \
        config.toml heart.nrb checkpoint.jls proposals.csv new_output_dir
"""

using SHA
using Serialization
using TOML
using VascularTreeSim

function sha256_file(path)
    open(path, "r") do io
        return bytes2hex(SHA.sha256(io))
    end
end

function atomic_write(writer, path)
    ispath(path) && error("Refusing to overwrite audit artifact: $(path)")
    partial = path * ".partial"
    ispath(partial) && error("Refusing to overwrite partial artifact: $(partial)")
    open(partial, "w") do io
        writer(io)
    end
    mv(partial, path)
    return path
end

function read_proposals(path)
    lines = readlines(path)
    isempty(lines) && error("Proposal CSV is empty: $(path)")
    strip(lines[1]) == "tree,proposal_index,x_cm,y_cm,z_cm" ||
        error("Unexpected proposal CSV header")
    names = String[]
    indices = Int[]
    points = Matrix{Float64}(undef, length(lines) - 1, 3)
    for (row, line) in enumerate(lines[2:end])
        fields = split(strip(line), ',')
        length(fields) == 5 || error("Malformed proposal CSV row $(row + 1)")
        push!(names, String(fields[1]))
        push!(indices, parse(Int, fields[2]))
        for axis in 1:3
            points[row, axis] = parse(Float64, fields[axis + 2])
        end
    end
    all(isfinite, points) || error("Proposal coordinates must be finite")
    return names, indices, points
end

function point_voxel(domain, point)
    voxel = ntuple(axis -> floor(Int,
        (point[axis] - domain.origin_cm[axis]) / domain.spacing_cm[axis]) + 1, 3)
    dims = size(domain.mask)
    all(1 <= voxel[axis] <= dims[axis] for axis in 1:3) ||
        error("Point lies outside the domain array: $(collect(point))")
    return voxel
end

function voxel_linear_index(dims, voxel)
    return voxel[1] + (voxel[2] - 1) * dims[1] +
        (voxel[3] - 1) * dims[1] * dims[2]
end

function voxel_from_linear(dims, linear)
    plane = dims[1] * dims[2]
    k = fld(linear - 1, plane) + 1
    within = linear - (k - 1) * plane
    j = fld(within - 1, dims[1]) + 1
    i = within - (j - 1) * dims[1]
    return (i, j, k)
end

function voxel_center(domain, voxel)
    return ntuple(axis -> domain.origin_cm[axis] +
        (voxel[axis] - 0.5) * domain.spacing_cm[axis], 3)
end

const FACE_OFFSETS = (
    (-1, 0, 0), (1, 0, 0),
    (0, -1, 0), (0, 1, 0),
    (0, 0, -1), (0, 0, 1),
)

const ALL_NEIGHBOR_OFFSETS = Tuple{Int, Int, Int}[
    (di, dj, dk)
    for dk in -1:1 for dj in -1:1 for di in -1:1
    if !(di == 0 && dj == 0 && dk == 0)
]

function disconnected_six_face_components(domain_mask, vascular_union)
    size(domain_mask) == size(vascular_union) || error(
        "Domain and vascular-union masks must have identical dimensions")
    dims = size(domain_mask)
    disconnected_linear = Int[]
    for linear in eachindex(domain_mask)
        domain_mask[linear] && !vascular_union[linear] &&
            push!(disconnected_linear, linear)
    end
    unvisited = Set(disconnected_linear)
    component_of = Dict{Int, Int}()
    component_voxels = Int[]
    component_min_voxel = NTuple{3, Int}[]
    component_max_voxel = NTuple{3, Int}[]
    component_sum_voxel = NTuple{3, Int128}[]
    queue = Int[]
    while !isempty(unvisited)
        seed = minimum(unvisited)
        delete!(unvisited, seed)
        empty!(queue)
        push!(queue, seed)
        component = length(component_voxels) + 1
        count_voxels = 0
        minimum_voxel = (typemax(Int), typemax(Int), typemax(Int))
        maximum_voxel = (typemin(Int), typemin(Int), typemin(Int))
        sum_voxel = (Int128(0), Int128(0), Int128(0))
        cursor = 1
        while cursor <= length(queue)
            linear = queue[cursor]
            cursor += 1
            component_of[linear] = component
            voxel = voxel_from_linear(dims, linear)
            count_voxels += 1
            minimum_voxel = ntuple(axis -> min(
                minimum_voxel[axis], voxel[axis]), 3)
            maximum_voxel = ntuple(axis -> max(
                maximum_voxel[axis], voxel[axis]), 3)
            sum_voxel = ntuple(axis -> sum_voxel[axis] + voxel[axis], 3)
            for offset in FACE_OFFSETS
                neighbor = ntuple(axis -> voxel[axis] + offset[axis], 3)
                all(1 <= neighbor[axis] <= dims[axis] for axis in 1:3) ||
                    continue
                neighbor_linear = voxel_linear_index(dims, neighbor)
                neighbor_linear in unvisited || continue
                delete!(unvisited, neighbor_linear)
                push!(queue, neighbor_linear)
            end
        end
        push!(component_voxels, count_voxels)
        push!(component_min_voxel, minimum_voxel)
        push!(component_max_voxel, maximum_voxel)
        push!(component_sum_voxel, sum_voxel)
    end
    sum(component_voxels) == length(disconnected_linear) || error(
        "Sparse disconnected-component labeling did not conserve voxels")
    return (
        disconnected_linear=disconnected_linear,
        component_of=component_of,
        voxels=component_voxels,
        min_voxel=component_min_voxel,
        max_voxel=component_max_voxel,
        sum_voxel=component_sum_voxel,
    )
end

function adjacency_connected_components(labels, vascular_union)
    dims = size(vascular_union)
    component_count = length(labels.voxels)
    direct_18 = falses(component_count)
    direct_26 = falses(component_count)
    adjacency_18 = [Set{Int}() for _ in 1:component_count]
    adjacency_26 = [Set{Int}() for _ in 1:component_count]
    for linear in labels.disconnected_linear
        component = labels.component_of[linear]
        voxel = voxel_from_linear(dims, linear)
        for offset in ALL_NEIGHBOR_OFFSETS
            neighbor = ntuple(axis -> voxel[axis] + offset[axis], 3)
            all(1 <= neighbor[axis] <= dims[axis] for axis in 1:3) ||
                continue
            neighbor_linear = voxel_linear_index(dims, neighbor)
            manhattan = abs(offset[1]) + abs(offset[2]) + abs(offset[3])
            if vascular_union[neighbor_linear]
                direct_26[component] = true
                manhattan <= 2 && (direct_18[component] = true)
                continue
            end
            other = get(labels.component_of, neighbor_linear, 0)
            (other == 0 || other == component) && continue
            push!(adjacency_26[component], other)
            manhattan <= 2 && push!(adjacency_18[component], other)
        end
    end

    function closure(direct, adjacency)
        connected = copy(direct)
        queue = findall(direct)
        cursor = 1
        while cursor <= length(queue)
            component = queue[cursor]
            cursor += 1
            for other in adjacency[component]
                connected[other] && continue
                connected[other] = true
                push!(queue, other)
            end
        end
        return connected
    end
    return (
        connected_18=closure(direct_18, adjacency_18),
        connected_26=closure(direct_26, adjacency_26),
        direct_18=direct_18,
        direct_26=direct_26,
    )
end

function nearest_declared_boundary(domain, cavity_names, point)
    _, signed_distance, euclidean_distance =
        VascularTreeSim._nearest_surface_info(
            domain.outer_surface_points, domain.outer_surface_normals,
            domain.outer_query_grid, point)
    best_name = "outer"
    best_signed_distance = signed_distance
    best_euclidean_distance = euclidean_distance
    for index in eachindex(cavity_names)
        _, candidate_signed, candidate_euclidean =
            VascularTreeSim._nearest_surface_info(
                domain.cavity_surface_points[index],
                domain.cavity_surface_normals[index],
                domain.cavity_query_grids[index], point)
        candidate_euclidean < best_euclidean_distance || continue
        best_name = cavity_names[index]
        best_signed_distance = candidate_signed
        best_euclidean_distance = candidate_euclidean
    end
    return best_name, best_signed_distance, best_euclidean_distance
end

function main(args=ARGS)
    length(args) == 5 || error(
        "Expected config, XCAT NRB, checkpoint, proposals CSV, and new output directory")
    config_path, nrb_path, checkpoint_path, proposal_path, output_dir =
        abspath.(args)
    for path in (config_path, nrb_path, checkpoint_path, proposal_path)
        isfile(path) || error("Required input does not exist: $(path)")
    end
    ispath(output_dir) && error(
        "Refusing to reuse connectivity-audit directory: $(output_dir)")
    mkpath(output_dir)

    raw_config = TOML.parsefile(config_path)
    run_config = get(raw_config, "coronary_flow_run", Dict{String, Any}())
    demand_target_count = Int(get(run_config, "demand_target_count", 0))
    demand_target_count > 0 || error("run.demand_target_count must be positive")
    demand_sampling_method = Symbol(lowercase(String(get(
        run_config, "demand_sampling_method", "bcc"))))
    demand_sampling_method == :bcc || error(
        "This audit requires the declared deterministic BCC demand method")

    config = load_organ_config(config_path)
    proposal_names, proposal_indices, proposal_points =
        read_proposals(proposal_path)

    println("[domain-connectivity] rebuilding the declared XCAT domain")
    flush(stdout)
    surfaces = parse_xcat_nrb(nrb_path)
    objects = xcat_object_dict(surfaces)
    required_surfaces = unique(vcat(
        [config.outer_surface], config.cavity_surfaces))
    missing_surfaces = filter(name -> !haskey(objects, name), required_surfaces)
    isempty(missing_surfaces) || error(
        "Required XCAT surfaces are missing: $(join(missing_surfaces, ", "))")
    domain = build_voxel_shell_domain_floodfill(
        objects[config.outer_surface],
        [objects[name] for name in config.cavity_surfaces];
        coordinate_scale=config.coordinate_scale,
        voxel_spacing_cm=config.voxel_spacing_cm,
        outer_samples=config.outer_samples,
        cavity_samples=config.cavity_samples,
        dilation_radius=config.dilation_radius,
        tube_cavity_max_distance_cm=config.tube_cavity_max_distance_cm,
        coarse_seed_cm=config.coarse_seed_cm)

    payload = open(Serialization.deserialize, checkpoint_path)
    get(payload, "schema_version", 0) == 1 ||
        error("Unsupported growth checkpoint schema")
    loaded_trees = get(payload, "trees", nothing)
    loaded_trees isa AbstractDict || error("Growth checkpoint has no trees")
    trees = Dict{String, GrowthTree}(
        String(name) => tree for (name, tree) in loaded_trees)

    vascular_seed_names = String[]
    vascular_seed_voxels = NTuple{3, Int}[]
    seen_seed_voxels = Set{NTuple{3, Int}}()
    for name in sort(collect(keys(trees)))
        tree = trees[name]
        for segment in eachindex(tree.segment_start)
            tree.is_xcat[segment] && continue
            for vertex in (tree.segment_start[segment], tree.segment_end[segment])
                point = tree.vertices[vertex]
                point_in_domain(domain, point) || continue
                voxel = point_voxel(domain, point)
                voxel in seen_seed_voxels && continue
                push!(seen_seed_voxels, voxel)
                push!(vascular_seed_names, name)
                push!(vascular_seed_voxels, voxel)
            end
        end
    end
    isempty(vascular_seed_voxels) && error(
        "The checkpoint has no grown arterial endpoint inside the final mask")

    println("[domain-connectivity] flood filling components containing " *
        "$(length(vascular_seed_voxels)) unique grown-artery endpoint voxels")
    flush(stdout)
    vascular_component_masks = BitArray{3}[]
    vascular_component_voxels = Int[]
    vascular_seed_component = zeros(Int, length(vascular_seed_voxels))
    vascular_union = falses(size(domain.mask)...)
    for seed_index in eachindex(vascular_seed_voxels)
        voxel = vascular_seed_voxels[seed_index]
        existing = findfirst(component -> component[voxel...],
            vascular_component_masks)
        if existing === nothing
            component = VascularTreeSim._flood_fill_from_seed(
                falses(size(domain.mask)...), domain.mask, voxel)
            component_voxels = count(component)
            component_voxels > 0 || error(
                "A grown-artery endpoint produced an empty tissue component")
            push!(vascular_component_masks, component)
            push!(vascular_component_voxels, component_voxels)
            vascular_union .|= component
            existing = length(vascular_component_masks)
        end
        vascular_seed_component[seed_index] = existing
    end
    total_voxels = count(domain.mask)
    vascular_voxels = count(vascular_union)
    disconnected_voxels = total_voxels - vascular_voxels
    disconnected_voxels >= 0 || error("Connected-component count is invalid")
    voxel_volume_cm3 = prod(domain.spacing_cm)

    restricted_domain = VoxelShellDomain(
        vascular_union,
        domain.origin_cm,
        domain.spacing_cm,
        domain.center_cm,
        domain.outer_surface_points,
        domain.outer_surface_normals,
        domain.cavity_surface_points,
        domain.cavity_surface_normals,
        domain.outer_query_grid,
        domain.cavity_query_grids,
    )
    max_xcat_entry_gap_cm = Float64(get(
        run_config, "max_anchor_gap_cm", 0.5))
    max_xcat_entry_gap_cm >= 0.0 || error(
        "max_anchor_gap_cm must be nonnegative")
    full_domain_tree_audits = Dict{String, Any}()
    restricted_domain_tree_audits = Dict{String, Any}()
    for name in sort(collect(keys(trees)))
        full_audit = growth_domain_audit(trees[name], domain;
            max_xcat_entry_gap_cm=max_xcat_entry_gap_cm)
        restricted_audit = growth_domain_audit(trees[name], restricted_domain;
            max_xcat_entry_gap_cm=max_xcat_entry_gap_cm)
        full_domain_tree_audits[name] = Dict{String, Any}(
            "valid" => full_audit.valid,
            "predicted_segments" => full_audit.predicted_segments,
            "allowed_xcat_entries" => full_audit.allowed_xcat_entries,
            "invalid_count" => full_audit.invalid_count,
            "invalid_segments" => full_audit.invalid_segments,
            "max_invalid_length_cm" => full_audit.max_invalid_length_cm,
        )
        restricted_domain_tree_audits[name] = Dict{String, Any}(
            "valid" => restricted_audit.valid,
            "predicted_segments" => restricted_audit.predicted_segments,
            "allowed_xcat_entries" => restricted_audit.allowed_xcat_entries,
            "invalid_count" => restricted_audit.invalid_count,
            "invalid_segments" => restricted_audit.invalid_segments,
            "max_invalid_length_cm" => restricted_audit.max_invalid_length_cm,
        )
    end

    println("[domain-connectivity] labeling all six-face-disconnected components")
    flush(stdout)
    disconnected_labels = disconnected_six_face_components(
        domain.mask, vascular_union)
    length(disconnected_labels.disconnected_linear) == disconnected_voxels ||
        error("Disconnected sparse labels do not match mask accounting")
    adjacency = adjacency_connected_components(
        disconnected_labels, vascular_union)
    disconnected_component_count = length(disconnected_labels.voxels)
    println("[domain-connectivity] disconnected_components=" *
        "$(disconnected_component_count) edge_connected=" *
        "$(count(adjacency.connected_18)) corner_connected=" *
        "$(count(adjacency.connected_26))")
    flush(stdout)

    proposal_voxels = [point_voxel(domain, view(proposal_points, row, :))
        for row in axes(proposal_points, 1)]
    all(domain.mask[voxel...] for voxel in proposal_voxels) ||
        error("At least one proposal is outside the rebuilt full mask")
    proposal_vascular_connected = BitVector([
        vascular_union[voxel...] for voxel in proposal_voxels])
    proposal_disconnected_component = Int[
        proposal_vascular_connected[row] ? 0 :
        disconnected_labels.component_of[voxel_linear_index(
            size(domain.mask), proposal_voxels[row])]
        for row in eachindex(proposal_voxels)]

    # Flood only disconnected components that contain at least one preserved
    # proposal. Component masks are retained solely to identify later proposal
    # rows in the same component; their count is expected to be small.
    probe_component_masks = BitArray{3}[]
    probe_component_voxels = Int[]
    proposal_probe_component = zeros(Int, length(proposal_voxels))
    for row in eachindex(proposal_voxels)
        proposal_vascular_connected[row] && continue
        voxel = proposal_voxels[row]
        existing = findfirst(component -> component[voxel...],
            probe_component_masks)
        if existing === nothing
            component = VascularTreeSim._flood_fill_from_seed(
                falses(size(domain.mask)...), domain.mask, voxel)
            component_voxels = count(component)
            component_voxels > 0 || error(
                "A disconnected proposal produced an empty component")
            push!(probe_component_masks, component)
            push!(probe_component_voxels, component_voxels)
            existing = length(probe_component_masks)
        end
        proposal_probe_component[row] = existing
    end

    println("[domain-connectivity] constructing exact $(demand_target_count)-site demand")
    flush(stdout)
    demand_points = sample_domain_points(domain, demand_target_count;
        method=demand_sampling_method)
    demand_sha256 = bytes2hex(SHA.sha256(
        reinterpret(UInt8, vec(demand_points))))
    demand_vascular_connected = 0
    demand_by_probe_component = zeros(Int, length(probe_component_masks))
    demand_by_disconnected_component = zeros(Int, disconnected_component_count)
    disconnected_demand_other = 0
    for row in axes(demand_points, 1)
        voxel = point_voxel(domain, view(demand_points, row, :))
        if vascular_union[voxel...]
            demand_vascular_connected += 1
            continue
        end
        component_index = findfirst(component -> component[voxel...],
            probe_component_masks)
        sparse_component = disconnected_labels.component_of[
            voxel_linear_index(size(domain.mask), voxel)]
        demand_by_disconnected_component[sparse_component] += 1
        if component_index === nothing
            disconnected_demand_other += 1
        else
            demand_by_probe_component[component_index] += 1
        end
    end
    demand_disconnected = demand_target_count - demand_vascular_connected
    demand_disconnected == sum(demand_by_probe_component) +
        disconnected_demand_other || error(
        "Disconnected demand accounting did not conserve sites")
    demand_disconnected == sum(demand_by_disconnected_component) || error(
        "Per-component demand accounting did not conserve disconnected sites")

    component_proposals = [String[] for _ in 1:disconnected_component_count]
    for row in eachindex(proposal_disconnected_component)
        component = proposal_disconnected_component[row]
        component == 0 && continue
        push!(component_proposals[component],
            "$(proposal_names[row]):$(proposal_indices[row])")
    end

    cavity_names = String.(config.cavity_surfaces)
    component_nearest_boundary = fill("", disconnected_component_count)
    component_nearest_boundary_signed_cm = fill(Inf,
        disconnected_component_count)
    component_nearest_boundary_euclidean_cm = fill(Inf,
        disconnected_component_count)
    println("[domain-connectivity] relating disconnected voxels to declared XCAT boundaries")
    flush(stdout)
    for linear in disconnected_labels.disconnected_linear
        component = disconnected_labels.component_of[linear]
        point = voxel_center(domain,
            voxel_from_linear(size(domain.mask), linear))
        boundary, signed_cm, euclidean_cm = nearest_declared_boundary(
            domain, cavity_names, point)
        euclidean_cm < component_nearest_boundary_euclidean_cm[component] ||
            continue
        component_nearest_boundary[component] = boundary == "outer" ?
            config.outer_surface : boundary
        component_nearest_boundary_signed_cm[component] = signed_cm
        component_nearest_boundary_euclidean_cm[component] = euclidean_cm
    end

    disconnected_voxels_path = joinpath(output_dir, "disconnected_voxels.csv")
    atomic_write(disconnected_voxels_path) do io
        println(io, "component,voxel_i,voxel_j,voxel_k,x_cm,y_cm,z_cm")
        for linear in disconnected_labels.disconnected_linear
            voxel = voxel_from_linear(size(domain.mask), linear)
            point = voxel_center(domain, voxel)
            println(io, join((
                disconnected_labels.component_of[linear],
                voxel[1], voxel[2], voxel[3],
                point[1], point[2], point[3],
            ), ','))
        end
    end

    disconnected_components_path = joinpath(
        output_dir, "disconnected_components.csv")
    atomic_write(disconnected_components_path) do io
        println(io, "component,voxels,volume_cm3,demand_sites,proposal_count," *
            "proposals,min_i,min_j,min_k,max_i,max_j,max_k," *
            "centroid_x_cm,centroid_y_cm,centroid_z_cm," *
            "connected_under_18_neighbor,connected_under_26_neighbor," *
            "nearest_declared_xcat_boundary,min_sampled_boundary_distance_cm," *
            "signed_distance_at_nearest_sample_cm")
        for component in 1:disconnected_component_count
            voxels = disconnected_labels.voxels[component]
            mean_voxel = ntuple(axis ->
                Float64(disconnected_labels.sum_voxel[component][axis]) /
                    voxels, 3)
            centroid = ntuple(axis -> domain.origin_cm[axis] +
                (mean_voxel[axis] - 0.5) * domain.spacing_cm[axis], 3)
            minimum_voxel = disconnected_labels.min_voxel[component]
            maximum_voxel = disconnected_labels.max_voxel[component]
            proposals = join(component_proposals[component], ';')
            println(io, join((
                component, voxels, voxels * voxel_volume_cm3,
                demand_by_disconnected_component[component],
                length(component_proposals[component]), proposals,
                minimum_voxel[1], minimum_voxel[2], minimum_voxel[3],
                maximum_voxel[1], maximum_voxel[2], maximum_voxel[3],
                centroid[1], centroid[2], centroid[3],
                adjacency.connected_18[component],
                adjacency.connected_26[component],
                component_nearest_boundary[component],
                component_nearest_boundary_euclidean_cm[component],
                component_nearest_boundary_signed_cm[component],
            ), ','))
        end
    end

    proposal_components_path = joinpath(output_dir, "proposal_components.csv")
    atomic_write(proposal_components_path) do io
        println(io, "tree,proposal_index,x_cm,y_cm,z_cm,voxel_i,voxel_j," *
            "voxel_k,vascular_connected,probe_component,component_voxels," *
            "disconnected_component")
        for row in axes(proposal_points, 1)
            voxel = proposal_voxels[row]
            component_index = proposal_probe_component[row]
            component_voxels = component_index == 0 ? vascular_voxels :
                probe_component_voxels[component_index]
            println(io, join((
                proposal_names[row], proposal_indices[row],
                proposal_points[row, 1], proposal_points[row, 2],
                proposal_points[row, 3], voxel[1], voxel[2], voxel[3],
                proposal_vascular_connected[row], component_index,
                component_voxels, proposal_disconnected_component[row],
            ), ','))
        end
    end

    probe_components = Dict{String, Any}[]
    for component_index in eachindex(probe_component_masks)
        rows = findall(==(component_index), proposal_probe_component)
        push!(probe_components, Dict{String, Any}(
            "component" => component_index,
            "voxels" => probe_component_voxels[component_index],
            "volume_cm3" => voxel_volume_cm3 *
                probe_component_voxels[component_index],
            "demand_sites" => demand_by_probe_component[component_index],
            "proposals" => [
                "$(proposal_names[row]):$(proposal_indices[row])" for row in rows],
        ))
    end
    vascular_components = Dict{String, Any}[]
    for component_index in eachindex(vascular_component_masks)
        seed_indices = findall(==(component_index), vascular_seed_component)
        push!(vascular_components, Dict{String, Any}(
            "component" => component_index,
            "voxels" => vascular_component_voxels[component_index],
            "volume_cm3" => voxel_volume_cm3 *
                vascular_component_voxels[component_index],
            "grown_endpoint_seed_voxels" => length(seed_indices),
            "trees" => sort(unique(vascular_seed_names[seed_indices])),
        ))
    end
    manifest = Dict{String, Any}(
        "schema_version" => 1,
        "connectivity" => "six_face_voxel",
        "connectivity_rationale" => "A face has positive shared area; edge/corner-only contact has zero shared area and cannot carry a positive-radius vessel.",
        "weaker_adjacency_is_diagnostic_only" => true,
        "config" => config_path,
        "xcat" => nrb_path,
        "xcat_sha256" => sha256_file(nrb_path),
        "checkpoint" => checkpoint_path,
        "checkpoint_sha256" => sha256_file(checkpoint_path),
        "proposals" => proposal_path,
        "proposals_sha256" => sha256_file(proposal_path),
        "domain_spacing_cm" => collect(domain.spacing_cm),
        "total_voxels" => total_voxels,
        "total_volume_cm3" => total_voxels * voxel_volume_cm3,
        "vascular_component_count" => length(vascular_component_masks),
        "vascular_components" => vascular_components,
        "vascular_connected_voxels" => vascular_voxels,
        "vascular_connected_volume_cm3" => vascular_voxels * voxel_volume_cm3,
        "full_domain_tree_audits" => full_domain_tree_audits,
        "restricted_domain_tree_audits" => restricted_domain_tree_audits,
        "max_xcat_entry_gap_cm" => max_xcat_entry_gap_cm,
        "disconnected_voxels" => disconnected_voxels,
        "disconnected_volume_cm3" => disconnected_voxels * voxel_volume_cm3,
        "disconnected_voxel_fraction" => disconnected_voxels / total_voxels,
        "disconnected_component_count" => disconnected_component_count,
        "disconnected_components_connected_under_18_neighbor" =>
            count(adjacency.connected_18),
        "disconnected_components_connected_under_26_neighbor" =>
            count(adjacency.connected_26),
        "disconnected_components_csv" => basename(disconnected_components_path),
        "disconnected_components_csv_sha256" =>
            sha256_file(disconnected_components_path),
        "disconnected_voxels_csv" => basename(disconnected_voxels_path),
        "disconnected_voxels_csv_sha256" =>
            sha256_file(disconnected_voxels_path),
        "nearest_boundary_method" => "Minimum Euclidean distance from every disconnected voxel center to the deterministic sampled points of the declared XCAT outer/cavity surfaces; signed distance is reported at the minimizing sample.",
        "proposal_count" => length(proposal_names),
        "disconnected_proposals" => count(!, proposal_vascular_connected),
        "proposal_components_csv" => basename(proposal_components_path),
        "proposal_components_csv_sha256" =>
            sha256_file(proposal_components_path),
        "probe_components" => probe_components,
        "demand_sampling_method" => String(demand_sampling_method),
        "demand_target_count" => demand_target_count,
        "demand_sha256" => demand_sha256,
        "demand_vascular_connected" => demand_vascular_connected,
        "demand_disconnected" => demand_disconnected,
        "demand_disconnected_other_components" => disconnected_demand_other,
    )
    atomic_write(joinpath(output_dir, "domain_connectivity_manifest.toml")) do io
        TOML.print(io, manifest; sorted=true)
        println(io)
    end
    println("[domain-connectivity] total=$(total_voxels) " *
        "vascular=$(vascular_voxels) " *
        "disconnected=$(disconnected_voxels) " *
        "proposals=$(count(!, proposal_vascular_connected))/$(length(proposal_names)) " *
        "demand=$(demand_disconnected)/$(demand_target_count)")
    println("[domain-connectivity] complete output=$(output_dir)")
    flush(stdout)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
