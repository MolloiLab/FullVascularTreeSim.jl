"""
Benchmark exact compact-capsule routing against a saved dense growth checkpoint.

This is a diagnostic only: it does not mutate or resume the checkpoint. The
route graph is reconstructed from the simulator-written NRRD route mask, then
deterministic graph targets are routed once with a cold exclusion cache and
twice with the persistent monotone cache used by production growth.

Usage:
    julia --project=. scripts/benchmark_dense_routing_checkpoint.jl \
        CHECKPOINT.jls right_leg_route_tissue_mask.nhdr [samples] [output.csv]
"""

using VascularTreeSim
using Random
using Serialization
using StaticArrays

function parse_generated_mask_header(path::AbstractString)
    fields = Dict{String, String}()
    for line in eachline(path)
        stripped = strip(line)
        (isempty(stripped) || startswith(stripped, "#") ||
            !occursin(':', stripped)) && continue
        key, value = split(stripped, ':'; limit=2)
        fields[strip(key)] = strip(value)
    end
    get(fields, "type", "") == "uchar" ||
        error("Dense routing benchmark requires the simulator's uchar NRRD mask")
    dims = Tuple(parse.(Int, split(fields["sizes"])))
    length(dims) == 3 || error("Route mask must be three-dimensional")
    directions = collect(eachmatch(r"\(([^)]*)\)", fields["space directions"]))
    length(directions) == 3 || error("Expected three axis-aligned space directions")
    spacing_mm = ntuple(axis -> begin
        values = parse.(Float64, split(directions[axis].captures[1], ','))
        abs(values[axis])
    end, 3)
    origin_match = match(r"\(([^)]*)\)", fields["space origin"])
    origin_match === nothing && error("NRRD space origin is missing")
    origin_mm = Tuple(parse.(Float64, split(origin_match.captures[1], ',')))
    raw_path = joinpath(dirname(path), fields["data file"])
    return dims, origin_mm, spacing_mm, raw_path
end

function load_route_domain(path::AbstractString)
    dims, origin_mm, spacing_mm, raw_path = parse_generated_mask_header(path)
    bytes = read(raw_path)
    length(bytes) == prod(dims) ||
        error("Route-mask byte count $(length(bytes)) does not match dimensions $(dims)")
    mask = BitArray(reshape(bytes .!= 0x00, dims))
    origin_cm = SVector{3, Float64}(origin_mm) / 10.0
    spacing_cm = SVector{3, Float64}(spacing_mm) / 10.0
    center_cm = origin_cm + 0.5 .* spacing_cm .* SVector{3, Float64}(dims)
    empty_grid = VascularTreeSim.PointCloudGrid(
        1.0, (0.0, 0.0, 0.0), (1, 1, 1), Dict{Int, Vector{Int}}())
    return VoxelShellDomain(
        mask, origin_cm, spacing_cm, center_cm,
        zeros(0, 3), zeros(0, 3), Matrix{Float64}[], Matrix{Float64}[],
        empty_grid, VascularTreeSim.PointCloudGrid[])
end

function timed_route!(workspace, graph, domain, tree, segment_index,
                      collision_state, target_index, cache)
    point = graph.points[target_index]
    anchor = VascularTreeSim._find_growth_anchor_indexed(
        tree, segment_index, point;
        split_range=(0.0, 1.0),
        terminal_bifurcation_split_fraction=0.5)
    started = time_ns()
    path = VascularTreeSim._growth_shortest_path_astar_compact!(
        workspace, graph, domain, tree, segment_index, anchor, target_index;
        turn_penalty=0.0,
        max_anchor_gap_cm=0.15,
        collision_state=collision_state,
        routing_cache=cache)
    seconds = (time_ns() - started) / 1.0e9
    return path, seconds
end

function main()
    length(ARGS) >= 2 || error(
        "Usage: benchmark_dense_routing_checkpoint.jl CHECKPOINT.jls ROUTE_MASK.nhdr [samples] [output.csv]")
    checkpoint_path = abspath(ARGS[1])
    route_header_path = abspath(ARGS[2])
    sample_count = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 8
    sample_count > 0 || error("samples must be positive")
    output_path = length(ARGS) >= 4 ? abspath(ARGS[4]) :
        joinpath(pwd(), "dense_routing_benchmark.csv")

    payload = open(Serialization.deserialize, checkpoint_path)
    trees = payload["trees"]
    length(trees) == 1 || error("Dense benchmark currently requires one connected growth tree")
    tree = only(values(trees))
    assert_tree_topology!(tree)

    println("[dense-route-benchmark] loading route mask")
    domain = load_route_domain(route_header_path)
    println("[dense-route-benchmark] constructing $(count(domain.mask)) graph points")
    graph_points = coverage_target_points_blockwise(domain; block_size=1)
    graph = build_domain_graph(graph_points, domain; k=26, shell_balance_weight=0.0)
    segment_index = build_segment_index(tree)
    collision_state = VascularTreeSim.GrowthCollisionState(tree)
    workspace = VascularTreeSim.RouteWorkspace(length(graph.points))

    rng = MersenneTwister(0x56415343)
    targets = Int[]
    while length(targets) < sample_count
        candidate = rand(rng, eachindex(graph.points))
        isempty(graph.neighbors[candidate]) && continue
        candidate in targets || push!(targets, candidate)
    end

    # Compile all hot methods before recording timings.
    warmup_cache = VascularTreeSim.GrowthRoutingCache()
    timed_route!(workspace, graph, domain, tree, segment_index,
        collision_state, first(targets), warmup_cache)

    persistent_cache = VascularTreeSim.GrowthRoutingCache()
    rows = NamedTuple[]
    for (sample, target) in enumerate(targets)
        cold_cache = VascularTreeSim.GrowthRoutingCache()
        cold_path, cold_seconds = timed_route!(
            workspace, graph, domain, tree, segment_index,
            collision_state, target, cold_cache)
        first_path, first_seconds = timed_route!(
            workspace, graph, domain, tree, segment_index,
            collision_state, target, persistent_cache)
        second_path, second_seconds = timed_route!(
            workspace, graph, domain, tree, segment_index,
            collision_state, target, persistent_cache)
        cold_path == first_path == second_path ||
            error("Persistent forbidden-edge cache changed the exact path at sample $(sample)")
        push!(rows, (
            sample=sample,
            target=target,
            path_nodes=length(cold_path),
            cold_seconds=cold_seconds,
            persistent_first_seconds=first_seconds,
            persistent_repeat_seconds=second_seconds,
            cold_astar_calls=cold_cache.astar_calls,
            cold_reroutes=cold_cache.reroutes,
            cold_blocked_edges=length(cold_cache.blocked_edges),
            persistent_cached_edges=length(persistent_cache.blocked_edges),
        ))
        println("[dense-route-benchmark] sample=$(sample) target=$(target) " *
            "nodes=$(length(cold_path)) cold=$(round(cold_seconds; digits=4))s " *
            "persistent=$(round(first_seconds; digits=4))s " *
            "repeat=$(round(second_seconds; digits=4))s " *
            "cold_reroutes=$(cold_cache.reroutes) " *
            "cache_edges=$(length(persistent_cache.blocked_edges))")
        flush(stdout)
    end

    mkpath(dirname(output_path))
    open(output_path, "w") do io
        println(io, join(keys(first(rows)), ','))
        for row in rows
            println(io, join(values(row), ','))
        end
    end
    cold_total = sum(row.cold_seconds for row in rows)
    persistent_total = sum(row.persistent_first_seconds for row in rows)
    repeat_total = sum(row.persistent_repeat_seconds for row in rows)
    println("[dense-route-benchmark] cold_total=$(cold_total)s " *
        "persistent_total=$(persistent_total)s repeat_total=$(repeat_total)s " *
        "cold_to_persistent=$(cold_total / max(persistent_total, eps(Float64)))x " *
        "cold_to_repeat=$(cold_total / max(repeat_total, eps(Float64)))x")
    println("[dense-route-benchmark] wrote $(output_path)")
end

main()
