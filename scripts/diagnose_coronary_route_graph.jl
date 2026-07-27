"""
    diagnose_coronary_route_graph.jl

Read-only route-graph convergence diagnostic for preserved coronary compact-
refinement proposals. The script rebuilds one XCAT myocardial domain, loads a
guarded growth checkpoint, and compares graph-component reachability across
explicit `(block_stride, jitter_cm)` cases. It does not grow or mutate a tree.

Usage:
    julia --project=. --threads=auto scripts/diagnose_coronary_route_graph.jl \
        config.toml heart.nrb checkpoint.jls proposals.csv new_output_dir

Optional environment variable:
    VTS_ROUTE_GRAPH_CASES="5:0.08,5:0.0,4:0.0,3:0.0"
"""

using Random
using Printf
using Serialization
using SHA
using TOML
using VascularTreeSim

function sha256_file(path)
    open(path, "r") do io
        return bytes2hex(SHA.sha256(io))
    end
end

function parse_cases(text)
    cases = Tuple{Int, Float64}[]
    for token in split(text, ',')
        fields = split(strip(token), ':')
        length(fields) == 2 || error(
            "Each VTS_ROUTE_GRAPH_CASES entry must be stride:jitter_cm")
        stride = parse(Int, fields[1])
        jitter = parse(Float64, fields[2])
        stride > 0 || error("Route-graph stride must be positive")
        isfinite(jitter) && jitter >= 0.0 ||
            error("Route-graph jitter must be finite and nonnegative")
        push!(cases, (stride, jitter))
    end
    isempty(cases) && error("At least one route-graph case is required")
    length(unique(cases)) == length(cases) ||
        error("Route-graph diagnostic cases must be unique")
    return cases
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

function case_label(stride, jitter)
    jitter_text = replace(@sprintf("%.6f", jitter), '.' => 'p')
    return "stride$(lpad(stride, 3, '0'))_jitter$(jitter_text)"
end

function atomic_write(writer, path)
    ispath(path) && error("Refusing to overwrite diagnostic artifact: $(path)")
    partial = path * ".partial"
    ispath(partial) && error("Refusing to overwrite partial artifact: $(partial)")
    open(partial, "w") do io
        writer(io)
    end
    mv(partial, path)
    return path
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
        "Refusing to reuse diagnostic output directory: $(output_dir)")
    mkpath(output_dir)

    raw_config = TOML.parsefile(config_path)
    run_config = get(raw_config, "run", Dict{String, Any}())
    config = load_organ_config(config_path)
    cases = parse_cases(get(ENV, "VTS_ROUTE_GRAPH_CASES",
        "5:0.08,5:0.0,4:0.0,3:0.0"))
    max_anchor_gap_cm = Float64(get(run_config, "max_anchor_gap_cm", 0.5))
    max_anchor_gap_cm > 0.0 || error("max_anchor_gap_cm must be positive")

    proposal_names, proposal_indices, proposal_points =
        read_proposals(proposal_path)
    required_names = unique(proposal_names)

    println("[diagnostic] parsing XCAT and rebuilding the declared domain")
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
    all(point_in_domain(domain, view(proposal_points, row, :))
        for row in axes(proposal_points, 1)) ||
        error("At least one refinement proposal is outside the rebuilt domain")

    payload = open(Serialization.deserialize, checkpoint_path)
    get(payload, "schema_version", 0) == 1 ||
        error("Unsupported growth checkpoint schema")
    loaded_trees = get(payload, "trees", nothing)
    loaded_trees isa AbstractDict || error("Growth checkpoint has no trees")
    trees = Dict{String, GrowthTree}(
        String(name) => tree for (name, tree) in loaded_trees)
    all(haskey(trees, name) for name in required_names) ||
        error("Checkpoint does not contain every proposal tree")

    case_summaries = Dict{String, Any}[]
    for (stride, jitter_cm) in cases
        label = case_label(stride, jitter_cm)
        println("[diagnostic] case=$(label) constructing graph points")
        flush(stdout)
        points = coverage_target_points_blockwise(domain; block_size=stride)
        if jitter_cm > 0.0
            points = VascularTreeSim._jitter_points_in_domain(points, domain;
                max_jitter_cm=jitter_cm,
                rng=Random.MersenneTwister(config.graph_jitter_seed))
        end
        graph = build_domain_graph(points, domain;
            k=config.graph_neighbors,
            shell_balance_weight=config.route_shell_balance_weight)
        graph_components, component_count =
            VascularTreeSim.graph_connected_components(graph)
        component_sizes = zeros(Int, component_count)
        for component in graph_components
            component_sizes[component] += 1
        end
        spatial_grid = VascularTreeSim._build_graph_spatial_grid(graph)
        proposal_components, proposal_graph_indices =
            VascularTreeSim._coverage_graph_components_and_indices(
                proposal_points, spatial_grid, graph_components)
        tree_components = Dict(name => VascularTreeSim._tree_graph_components(
                trees[name], spatial_grid, graph_components, max_anchor_gap_cm)
            for name in required_names)
        reachable_components = reduce(union, values(tree_components);
            init=Set{Int}())

        snaps_cm = Vector{Float64}(undef, size(proposal_points, 1))
        reachable = BitVector(undef, size(proposal_points, 1))
        reachable_tree_names = Vector{String}(undef, size(proposal_points, 1))
        for row in axes(proposal_points, 1)
            graph_index = proposal_graph_indices[row]
            graph_point = graph.points[graph_index]
            dx = proposal_points[row, 1] - graph_point[1]
            dy = proposal_points[row, 2] - graph_point[2]
            dz = proposal_points[row, 3] - graph_point[3]
            snaps_cm[row] = sqrt(dx * dx + dy * dy + dz * dz)
            component = proposal_components[row]
            reachable[row] = component in reachable_components
            reachable_tree_names[row] = join(sort([
                name for name in required_names
                if component in tree_components[name]]), ';')
        end
        unclaimed = count(!, reachable)
        largest = maximum(component_sizes)
        isolated = count(isempty, graph.neighbors)
        edge_count = sum(length, graph.neighbors) ÷ 2
        max_snap_cm = maximum(snaps_cm)
        summary = Dict{String, Any}(
            "case" => label,
            "stride" => stride,
            "jitter_cm" => jitter_cm,
            "nodes" => length(graph.points),
            "edges" => edge_count,
            "components" => component_count,
            "largest_component_nodes" => largest,
            "largest_component_fraction" => largest / length(graph.points),
            "isolated_nodes" => isolated,
            "proposal_count" => length(reachable),
            "unclaimed_proposals" => unclaimed,
            "maximum_proposal_snap_cm" => max_snap_cm,
        )
        push!(case_summaries, summary)

        println("[diagnostic] case=$(label) nodes=$(length(graph.points)) " *
            "components=$(component_count) largest_fraction=" *
            "$(round(largest / length(graph.points); digits=6)) " *
            "unclaimed=$(unclaimed)/$(length(reachable)) " *
            "max_snap_mm=$(round(10 * max_snap_cm; digits=6))")
        flush(stdout)

        atomic_write(joinpath(output_dir, label * "_targets.csv")) do io
            println(io, "tree,proposal_index,x_cm,y_cm,z_cm,graph_index," *
                "graph_component,component_nodes,snap_mm,reachable," *
                "reachable_trees")
            for row in axes(proposal_points, 1)
                component = proposal_components[row]
                println(io, join((
                    proposal_names[row], proposal_indices[row],
                    proposal_points[row, 1], proposal_points[row, 2],
                    proposal_points[row, 3], proposal_graph_indices[row],
                    component, component_sizes[component], 10 * snaps_cm[row],
                    reachable[row], reachable_tree_names[row],
                ), ','))
            end
        end
        atomic_write(joinpath(output_dir, label * "_summary.toml")) do io
            TOML.print(io, summary; sorted=true)
            println(io)
        end
        graph = nothing
        points = nothing
        spatial_grid = nothing
        GC.gc()
    end

    manifest = Dict{String, Any}(
        "schema_version" => 1,
        "config" => config_path,
        "xcat" => nrb_path,
        "xcat_sha256" => sha256_file(nrb_path),
        "checkpoint" => checkpoint_path,
        "checkpoint_sha256" => sha256_file(checkpoint_path),
        "proposals" => proposal_path,
        "proposals_sha256" => sha256_file(proposal_path),
        "domain_voxels" => count(domain.mask),
        "domain_spacing_cm" => collect(domain.spacing_cm),
        "graph_neighbors" => config.graph_neighbors,
        "max_anchor_gap_cm" => max_anchor_gap_cm,
        "cases" => case_summaries,
    )
    atomic_write(joinpath(output_dir, "diagnostic_manifest.toml")) do io
        TOML.print(io, manifest; sorted=true)
        println(io)
    end
    println("[diagnostic] complete output=$(output_dir)")
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
