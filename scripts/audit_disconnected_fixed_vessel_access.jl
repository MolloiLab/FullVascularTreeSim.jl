"""
    audit_disconnected_fixed_vessel_access.jl

Read-only geometric access audit for six-face-disconnected route-domain
components. For every exported disconnected voxel cube, it computes rigorous
lower and sampled-center upper bounds on Euclidean gap to every fixed XCAT
arterial lumen in a hash-validated growth checkpoint.

If `c` is a voxel center, `h` its half diagonal, `S` a fixed centerline segment,
`r` its radius, and `rho` the compact daughter radius used by the checkpoint,
the distance-to-set Lipschitz inequality gives

    gap(x, capsule(S,r+rho)) >= max(distance(c,S) - h - r - rho, 0)

for every point `x` in that voxel. A component whose minimum lower bound is
greater than the declared maximum XCAT entry gap is therefore provably beyond
that attachment bound. The converse is deliberately not claimed: a small lower
bound establishes only potential access and still requires route/collision
validation.

Usage:
    julia --project=. --threads=8 \
        scripts/audit_disconnected_fixed_vessel_access.jl \
        config.toml checkpoint.jls disconnected_voxels.csv new_output_dir
"""

using SHA
using Serialization
using StaticArrays
using TOML
using VascularTreeSim

function sha256_file(path)
    open(path, "r") do io
        return bytes2hex(SHA.sha256(io))
    end
end

function atomic_write(writer, path)
    ispath(path) && error("Refusing to overwrite access-audit artifact: $(path)")
    partial = path * ".partial"
    ispath(partial) && error(
        "Refusing to overwrite partial access-audit artifact: $(partial)")
    open(partial, "w") do io
        writer(io)
    end
    mv(partial, path)
    return path
end

function read_disconnected_voxels(path)
    lines = readlines(path)
    isempty(lines) && error("Disconnected-voxel CSV is empty: $(path)")
    strip(lines[1]) ==
        "component,voxel_i,voxel_j,voxel_k,x_cm,y_cm,z_cm" ||
        error("Unexpected disconnected-voxel CSV header")
    count_rows = length(lines) - 1
    components = Vector{Int}(undef, count_rows)
    voxels = Vector{NTuple{3, Int}}(undef, count_rows)
    points = Vector{SVector{3, Float64}}(undef, count_rows)
    for (row, line) in enumerate(lines[2:end])
        fields = split(strip(line), ',')
        length(fields) == 7 || error("Malformed disconnected voxel row $(row + 1)")
        components[row] = parse(Int, fields[1])
        voxels[row] = (
            parse(Int, fields[2]),
            parse(Int, fields[3]),
            parse(Int, fields[4]),
        )
        points[row] = SVector(
            parse(Float64, fields[5]),
            parse(Float64, fields[6]),
            parse(Float64, fields[7]),
        )
    end
    all(>(0), components) || error("Component ids must be positive")
    all(point -> all(isfinite, point), points) || error(
        "Disconnected voxel centers must be finite")
    return components, voxels, points
end

function fixed_xcat_segments(trees)
    segments = NamedTuple[]
    for name in sort(collect(keys(trees)))
        tree = trees[name]
        candidate_radius_cm = 0.5 * tree.terminal_diameter_cm
        isfinite(candidate_radius_cm) && candidate_radius_cm > 0.0 || error(
            "Compact candidate radius must be finite and positive")
        for segment in eachindex(tree.segment_start)
            tree.is_xcat[segment] || continue
            radius_cm = 0.5 * tree.segment_diameter_cm[segment]
            isfinite(radius_cm) && radius_cm > 0.0 || error(
                "Fixed XCAT segment radius must be finite and positive")
            push!(segments, (
                tree=String(name),
                segment=segment,
                start=tree.vertices[tree.segment_start[segment]],
                stop=tree.vertices[tree.segment_end[segment]],
                radius_cm=radius_cm,
                candidate_radius_cm=candidate_radius_cm,
                label=tree.segment_label[segment],
            ))
        end
    end
    isempty(segments) && error("Checkpoint contains no fixed XCAT segments")
    return segments
end

function voxel_capsule_gap_bounds(point, segment_start, segment_stop,
        effective_radius_cm, half_diagonal_cm)
    effective_radius_cm >= 0.0 || error(
        "Effective capsule radius must be nonnegative")
    half_diagonal_cm >= 0.0 || error("Voxel half diagonal must be nonnegative")
    centerline_distance_cm = VascularTreeSim._distance_point_segment_cm(
        point, segment_start, segment_stop)
    center_gap_cm = max(centerline_distance_cm - effective_radius_cm, 0.0)
    lower_bound_cm = max(center_gap_cm - half_diagonal_cm, 0.0)
    return lower_bound_cm, center_gap_cm
end

function main(args=ARGS)
    length(args) == 4 || error(
        "Expected config, checkpoint, disconnected-voxel CSV, and new output directory")
    config_path, checkpoint_path, voxel_path, output_dir = abspath.(args)
    for path in (config_path, checkpoint_path, voxel_path)
        isfile(path) || error("Required input does not exist: $(path)")
    end
    ispath(output_dir) && error(
        "Refusing to reuse fixed-vessel access-audit directory: $(output_dir)")
    mkpath(output_dir)

    raw_config = TOML.parsefile(config_path)
    run_config = get(raw_config, "coronary_flow_run", Dict{String, Any}())
    max_entry_gap_cm = Float64(get(run_config, "max_anchor_gap_cm", NaN))
    isfinite(max_entry_gap_cm) && max_entry_gap_cm >= 0.0 || error(
        "A finite nonnegative coronary_flow_run.max_anchor_gap_cm is required")
    config = load_organ_config(config_path)
    spacing_cm = SVector{3, Float64}(fill(config.voxel_spacing_cm, 3))
    half_diagonal_cm = 0.5 * sqrt(sum(abs2, spacing_cm))

    payload = open(Serialization.deserialize, checkpoint_path)
    get(payload, "schema_version", 0) == 1 || error(
        "Unsupported growth checkpoint schema")
    loaded_trees = get(payload, "trees", nothing)
    loaded_trees isa AbstractDict || error("Growth checkpoint has no trees")
    trees = Dict{String, GrowthTree}(
        String(name) => tree for (name, tree) in loaded_trees)
    fixed_segments = fixed_xcat_segments(trees)

    components, voxels, points = read_disconnected_voxels(voxel_path)
    component_count = maximum(components)
    component_rows = [Int[] for _ in 1:component_count]
    for row in eachindex(components)
        push!(component_rows[components[row]], row)
    end
    all(!isempty, component_rows) || error(
        "Disconnected component ids must be contiguous and nonempty")

    minimum_lower_bound_cm = fill(Inf, component_count)
    minimum_center_gap_cm = fill(Inf, component_count)
    nearest_tree = fill("", component_count)
    nearest_segment = zeros(Int, component_count)
    nearest_label = fill("", component_count)
    nearest_voxel = fill((0, 0, 0), component_count)
    nearest_center = fill(SVector(0.0, 0.0, 0.0), component_count)
    println("[fixed-vessel-access] components=$(component_count) " *
        "voxels=$(length(points)) fixed_segments=$(length(fixed_segments))")
    flush(stdout)
    Threads.@threads for component in 1:component_count
        best_lower = Inf
        best_center_gap = Inf
        best_tree = ""
        best_segment = 0
        best_label = ""
        best_voxel = (0, 0, 0)
        best_center = SVector(0.0, 0.0, 0.0)
        for row in component_rows[component]
            point = points[row]
            for fixed in fixed_segments
                lower_bound_cm, center_gap_cm = voxel_capsule_gap_bounds(
                    point, fixed.start, fixed.stop,
                    fixed.radius_cm + fixed.candidate_radius_cm,
                    half_diagonal_cm)
                key = (lower_bound_cm, center_gap_cm,
                    fixed.tree, fixed.segment, voxels[row])
                best_key = (best_lower, best_center_gap,
                    best_tree, best_segment, best_voxel)
                key < best_key || continue
                best_lower = lower_bound_cm
                best_center_gap = center_gap_cm
                best_tree = fixed.tree
                best_segment = fixed.segment
                best_label = fixed.label
                best_voxel = voxels[row]
                best_center = point
            end
        end
        minimum_lower_bound_cm[component] = best_lower
        minimum_center_gap_cm[component] = best_center_gap
        nearest_tree[component] = best_tree
        nearest_segment[component] = best_segment
        nearest_label[component] = best_label
        nearest_voxel[component] = best_voxel
        nearest_center[component] = best_center
    end
    all(isfinite, minimum_lower_bound_cm) || error(
        "At least one component has no finite fixed-vessel lower bound")

    potentially_accessible = BitVector(
        minimum_lower_bound_cm .<= max_entry_gap_cm)
    center_within_gap = BitVector(
        minimum_center_gap_cm .<= max_entry_gap_cm)
    output_csv = joinpath(output_dir, "fixed_vessel_access_components.csv")
    atomic_write(output_csv) do io
        println(io, "component,voxels,minimum_capsule_gap_lower_bound_cm," *
            "minimum_voxel_center_capsule_gap_cm,max_xcat_entry_gap_cm," *
            "potentially_accessible_by_distance_bound,voxel_center_within_gap," *
            "nearest_tree,nearest_fixed_segment,nearest_label," *
            "nearest_fixed_radius_cm,compact_candidate_radius_cm," *
            "nearest_voxel_i," *
            "nearest_voxel_j,nearest_voxel_k,nearest_x_cm,nearest_y_cm,nearest_z_cm")
        for component in 1:component_count
            voxel = nearest_voxel[component]
            center = nearest_center[component]
            label = replace(nearest_label[component], ',' => ';')
            fixed = fixed_segments[findfirst(segment ->
                segment.tree == nearest_tree[component] &&
                segment.segment == nearest_segment[component], fixed_segments)]
            println(io, join((
                component,
                length(component_rows[component]),
                minimum_lower_bound_cm[component],
                minimum_center_gap_cm[component],
                max_entry_gap_cm,
                potentially_accessible[component],
                center_within_gap[component],
                nearest_tree[component],
                nearest_segment[component],
                label,
                fixed.radius_cm,
                fixed.candidate_radius_cm,
                voxel[1], voxel[2], voxel[3],
                center[1], center[2], center[3],
            ), ','))
        end
    end

    manifest = Dict{String, Any}(
        "schema_version" => 1,
        "config" => config_path,
        "config_sha256" => sha256_file(config_path),
        "checkpoint" => checkpoint_path,
        "checkpoint_sha256" => sha256_file(checkpoint_path),
        "disconnected_voxels" => voxel_path,
        "disconnected_voxels_sha256" => sha256_file(voxel_path),
        "fixed_xcat_segment_count" => length(fixed_segments),
        "component_count" => component_count,
        "disconnected_voxel_count" => length(points),
        "voxel_spacing_cm" => collect(spacing_cm),
        "voxel_half_diagonal_cm" => half_diagonal_cm,
        "max_xcat_entry_gap_cm" => max_entry_gap_cm,
        "compact_candidate_radius_cm_by_tree" => Dict(
            name => 0.5 * trees[name].terminal_diameter_cm
            for name in sort(collect(keys(trees)))),
        "lower_bound_formula" => "max(distance(voxel_center, fixed_centerline_segment) - voxel_half_diagonal - fixed_segment_radius - compact_candidate_radius, 0)",
        "lower_bound_proof" => "Distance to a closed segment is 1-Lipschitz; every point in a voxel cube lies within one half diagonal of its center.",
        "interpretation" => "lower_bound > max_entry_gap proves the component is beyond the fixed-vessel entry bound; lower_bound <= max_entry_gap proves only potential access, not a collision-free route",
        "potentially_accessible_component_count" => count(potentially_accessible),
        "provably_beyond_entry_gap_component_count" =>
            component_count - count(potentially_accessible),
        "voxel_center_within_gap_component_count" => count(center_within_gap),
        "output_csv" => basename(output_csv),
        "output_csv_sha256" => sha256_file(output_csv),
    )
    atomic_write(joinpath(output_dir,
        "fixed_vessel_access_manifest.toml")) do io
        TOML.print(io, manifest; sorted=true)
        println(io)
    end
    println("[fixed-vessel-access] potential=" *
        "$(count(potentially_accessible))/$(component_count) " *
        "center_within=$(count(center_within_gap))/$(component_count)")
    println("[fixed-vessel-access] complete output=$(output_dir)")
    flush(stdout)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
