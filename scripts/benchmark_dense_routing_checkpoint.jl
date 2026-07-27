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
using Statistics

parse_env_bool(name::AbstractString, default::Bool=false) =
    lowercase(strip(get(ENV, name, string(default)))) in
    ("1", "true", "yes", "on")

const GPU_BENCHMARK_REQUESTED =
    parse_env_bool("VTS_GPU_COLLISION_OFFLOAD") ||
    parse_env_bool("VTS_COMPARE_GPU_COLLISION")
if GPU_BENCHMARK_REQUESTED
    try
        @eval using CUDA
    catch exception
        error("CUDA collision benchmark requested but CUDA.jl could not load: " *
            sprint(showerror, exception))
    end
end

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
    spacing_cm = SVector{3, Float64}(spacing_mm) / 10.0
    # NRRD stores the first sample center; VoxelShellDomain stores the lower
    # voxel corner. Keeping those conventions distinct is essential because
    # routes and checkpoint coordinates are compared in physical space.
    center_origin_cm = SVector{3, Float64}(origin_mm) / 10.0
    origin_cm = center_origin_cm - 0.5 .* spacing_cm
    center_cm = origin_cm + 0.5 .* spacing_cm .* SVector{3, Float64}(dims)
    empty_grid = VascularTreeSim.PointCloudGrid(
        1.0, (0.0, 0.0, 0.0), (1, 1, 1), Dict{Int, Vector{Int}}())
    return VoxelShellDomain(
        mask, origin_cm, spacing_cm, center_cm,
        zeros(0, 3), zeros(0, 3), Matrix{Float64}[], Matrix{Float64}[],
        empty_grid, VascularTreeSim.PointCloudGrid[])
end

function timed_route!(workspace, graph, sgrid, domain, tree, segment_index,
                      collision_state, target_index, cache)
    point = graph.points[target_index]
    anchor = VascularTreeSim._find_growth_anchor_indexed(
        tree, segment_index, point;
        split_range=(0.0, 1.0),
        terminal_bifurcation_split_fraction=0.5)
    started = time_ns()
    path = VascularTreeSim._growth_shortest_path_astar_compact!(
        workspace, graph, sgrid, domain, tree, segment_index, anchor,
        target_index;
        turn_penalty=0.0,
        max_anchor_gap_cm=0.15,
        collision_state=collision_state,
        routing_cache=cache)
    seconds = (time_ns() - started) / 1.0e9
    return path, seconds
end

function free_collision_state!(state)
    state.gpu_state === nothing && return
    VascularTreeSim._gpu_free_growth_collision_state!(state.gpu_state)
    state.gpu_state = nothing
    return
end

function select_distant_targets(
        graph, segment_index, sample_count::Int;
        candidate_count::Int=max(10_000, 5_000 * sample_count))
    candidate_count >= sample_count || error(
        "VTS_BENCHMARK_TARGET_CANDIDATES must be at least the sample count")
    candidate_count = min(candidate_count, length(graph.points))
    rng = MersenneTwister(0x56415343)
    candidates = Int[]
    seen = BitSet()
    while length(candidates) < candidate_count
        candidate = rand(rng, eachindex(graph.points))
        isempty(graph.neighbors[candidate]) && continue
        candidate in seen && continue
        push!(seen, candidate)
        push!(candidates, candidate)
    end

    distances_cm = Vector{Float64}(undef, length(candidates))
    Threads.@threads for position in eachindex(candidates)
        point = graph.points[candidates[position]]
        distances_cm[position] = VascularTreeSim._indexed_segment_distance(
            segment_index, point[1], point[2], point[3])
    end
    order = sortperm(eachindex(candidates);
        by=position -> (-distances_cm[position], candidates[position]))
    targets = candidates[order[1:sample_count]]
    selected_distances_cm = distances_cm[order[1:sample_count]]
    println("[dense-route-benchmark] selected $(sample_count) targets from " *
        "$(candidate_count) candidates; nearest-tree distances cm=" *
        join(round.(selected_distances_cm; digits=4), ','))
    flush(stdout)
    return targets
end

function compare_cpu_gpu_collision!(
        graph, sgrid, domain, tree, segment_index, targets,
        gpu_collision_min_pairs::Int, gpu_source_mode::Symbol,
        repetitions::Int, output_path::String)
    gpu_available() || error(
        "VTS_COMPARE_GPU_COLLISION requires a functional CUDA device")
    repetitions > 0 || error("VTS_COMPARE_REPETITIONS must be positive")
    cpu_state = VascularTreeSim.GrowthCollisionState(tree;
        use_gpu=false, segment_index=segment_index,
        gpu_min_pairs=gpu_collision_min_pairs,
        gpu_source_mode=:never)
    gpu_state = VascularTreeSim.GrowthCollisionState(tree;
        use_gpu=true, segment_index=segment_index,
        gpu_min_pairs=gpu_collision_min_pairs,
        gpu_source_mode=gpu_source_mode)
    gpu_state.gpu_enabled || error(
        "CUDA growth-collision state failed to initialize")
    cpu_workspace = VascularTreeSim.RouteWorkspace(length(graph.points))
    gpu_workspace = VascularTreeSim.RouteWorkspace(length(graph.points))

    # Compile and initialize both paths before collecting measurements. Each
    # measured route gets a fresh exclusion cache so cache history cannot favor
    # either implementation.
    timed_route!(cpu_workspace, graph, sgrid, domain, tree, segment_index,
        cpu_state, first(targets), VascularTreeSim.GrowthRoutingCache())
    timed_route!(gpu_workspace, graph, sgrid, domain, tree, segment_index,
        gpu_state, first(targets), VascularTreeSim.GrowthRoutingCache())

    rows = NamedTuple[]
    all_cpu_seconds = Float64[]
    all_gpu_seconds = Float64[]
    total_gpu_pairs = 0
    for (sample, target) in enumerate(targets)
        for repetition in 1:repetitions
            cpu_cache = VascularTreeSim.GrowthRoutingCache()
            gpu_cache = VascularTreeSim.GrowthRoutingCache()
            gpu_pairs_before = gpu_state.gpu_pair_count
            gpu_source_certified_before =
                gpu_state.source_gpu_certified_queries
            gpu_source_fallback_before =
                gpu_state.source_gpu_cpu_fallback_queries
            if isodd(sample + repetition)
                cpu_path, cpu_seconds = timed_route!(
                    cpu_workspace, graph, sgrid, domain, tree, segment_index,
                    cpu_state, target, cpu_cache)
                gpu_path, gpu_seconds = timed_route!(
                    gpu_workspace, graph, sgrid, domain, tree, segment_index,
                    gpu_state, target, gpu_cache)
            else
                gpu_path, gpu_seconds = timed_route!(
                    gpu_workspace, graph, sgrid, domain, tree, segment_index,
                    gpu_state, target, gpu_cache)
                cpu_path, cpu_seconds = timed_route!(
                    cpu_workspace, graph, sgrid, domain, tree, segment_index,
                    cpu_state, target, cpu_cache)
            end
            cpu_path == gpu_path || error(
                "GPU collision screening changed the route at sample $(sample), " *
                "repetition $(repetition)")
            push!(all_cpu_seconds, cpu_seconds)
            push!(all_gpu_seconds, gpu_seconds)
            gpu_obstacle_tests = gpu_state.gpu_pair_count - gpu_pairs_before
            gpu_source_certified = gpu_state.source_gpu_certified_queries -
                gpu_source_certified_before
            gpu_source_fallback = gpu_state.source_gpu_cpu_fallback_queries -
                gpu_source_fallback_before
            total_gpu_pairs += gpu_obstacle_tests
            push!(rows, (
                sample=sample,
                repetition=repetition,
                target=target,
                path_nodes=length(cpu_path),
                cpu_seconds=cpu_seconds,
                gpu_seconds=gpu_seconds,
                speedup=cpu_seconds / max(gpu_seconds, eps(Float64)),
                cpu_astar_calls=cpu_cache.astar_calls,
                gpu_astar_calls=gpu_cache.astar_calls,
                cpu_reroutes=cpu_cache.reroutes,
                gpu_reroutes=gpu_cache.reroutes,
                cpu_clearance_checks=cpu_cache.cpu_clearance_checks,
                gpu_cpu_clearance_checks=gpu_cache.cpu_clearance_checks,
                cpu_clearance_seconds=cpu_cache.cpu_clearance_nanoseconds / 1.0e9,
                gpu_cpu_clearance_seconds=gpu_cache.cpu_clearance_nanoseconds / 1.0e9,
                gpu_screen_calls=gpu_cache.gpu_screen_calls,
                gpu_screen_pairs=gpu_cache.gpu_screen_pairs,
                gpu_screen_seconds=gpu_cache.gpu_screen_nanoseconds / 1.0e9,
                gpu_candidate_seconds=gpu_cache.gpu_candidate_nanoseconds / 1.0e9,
                gpu_confirmed_edges=gpu_cache.gpu_confirmed_edges,
                gpu_certified_edges=gpu_cache.gpu_certified_edges,
                gpu_target_incident_prefetches=
                    gpu_cache.target_incident_prefetches,
                gpu_target_edges_prefetched=gpu_cache.target_edges_prefetched,
                gpu_target_cutoffs=gpu_cache.target_cutoffs,
                gpu_obstacle_tests=gpu_obstacle_tests,
                gpu_source_certified=gpu_source_certified,
                gpu_source_cpu_fallback=gpu_source_fallback,
            ))
            println("[dense-route-compare] sample=$(sample) repetition=$(repetition) " *
                "target=$(target) nodes=$(length(cpu_path)) " *
                "cpu=$(round(cpu_seconds; digits=4))s " *
                "gpu=$(round(gpu_seconds; digits=4))s " *
                "speedup=$(round(cpu_seconds / max(gpu_seconds, eps(Float64)); digits=3))x " *
                "reroutes=$(cpu_cache.reroutes) tests=$(gpu_obstacle_tests) " *
                "certified=$(gpu_cache.gpu_certified_edges) " *
                "target_cutoffs=$(gpu_cache.target_cutoffs) " *
                "source_certified=$(gpu_source_certified) " *
                "source_fallback=$(gpu_source_fallback)")
            flush(stdout)
        end
    end
    gpu_source_mode === :always && total_gpu_pairs == 0 && error(
        "forced dense comparison never exercised CUDA collision screening")

    mkpath(dirname(output_path))
    open(output_path, "w") do io
        println(io, join(keys(first(rows)), ','))
        for row in rows
            println(io, join(values(row), ','))
        end
    end
    median_cpu = median(all_cpu_seconds)
    median_gpu = median(all_gpu_seconds)
    total_cpu = sum(all_cpu_seconds)
    total_gpu = sum(all_gpu_seconds)
    println("[dense-route-compare] median_cpu=$(median_cpu)s " *
        "median_gpu=$(median_gpu)s median_speedup=$(median_cpu / median_gpu)x " *
        "aggregate_speedup=$(total_cpu / total_gpu)x gpu_pairs=$(total_gpu_pairs)")
    println("[dense-route-compare] exact route equivalence passed; wrote $(output_path)")
    free_collision_state!(gpu_state)
    return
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
    gpu_collision_offload = parse_env_bool("VTS_GPU_COLLISION_OFFLOAD")
    compare_gpu_collision = parse_env_bool("VTS_COMPARE_GPU_COLLISION")
    if GPU_BENCHMARK_REQUESTED
        gpu_available() || error(
            "CUDA collision benchmark requested without a functional CUDA device")
    end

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
    sgrid = VascularTreeSim._build_graph_spatial_grid(graph)
    segment_index = build_segment_index(tree)

    target_candidate_count = parse(Int,
        get(ENV, "VTS_BENCHMARK_TARGET_CANDIDATES",
            string(max(10_000, 5_000 * sample_count))))
    targets = select_distant_targets(
        graph, segment_index, sample_count;
        candidate_count=target_candidate_count)

    gpu_collision_min_pairs = parse(Int,
        get(ENV, "VTS_GPU_COLLISION_MIN_PAIRS", "512"))
    if compare_gpu_collision
        repetitions = parse(Int, get(ENV, "VTS_COMPARE_REPETITIONS", "3"))
        gpu_source_mode = Symbol(lowercase(strip(
            get(ENV, "VTS_BENCHMARK_GPU_SOURCE_MODE", "always"))))
        gpu_source_mode in (:never, :adaptive, :always) || error(
            "VTS_BENCHMARK_GPU_SOURCE_MODE must be never, adaptive, or always")
        compare_cpu_gpu_collision!(
            graph, sgrid, domain, tree, segment_index, targets,
            gpu_collision_min_pairs, gpu_source_mode,
            repetitions, output_path)
        return
    end
    collision_state = VascularTreeSim.GrowthCollisionState(tree;
        use_gpu=gpu_collision_offload && gpu_available(),
        segment_index=segment_index,
        gpu_min_pairs=gpu_collision_min_pairs)
    workspace = VascularTreeSim.RouteWorkspace(length(graph.points))

    # Compile all hot methods before recording timings.
    warmup_cache = VascularTreeSim.GrowthRoutingCache()
    timed_route!(workspace, graph, sgrid, domain, tree, segment_index,
        collision_state, first(targets), warmup_cache)

    persistent_cache = VascularTreeSim.GrowthRoutingCache()
    rows = NamedTuple[]
    for (sample, target) in enumerate(targets)
        cold_cache = VascularTreeSim.GrowthRoutingCache()
        cold_path, cold_seconds = timed_route!(
            workspace, graph, sgrid, domain, tree, segment_index,
            collision_state, target, cold_cache)
        first_path, first_seconds = timed_route!(
            workspace, graph, sgrid, domain, tree, segment_index,
            collision_state, target, persistent_cache)
        second_path, second_seconds = timed_route!(
            workspace, graph, sgrid, domain, tree, segment_index,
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
            gpu_screen_calls=persistent_cache.gpu_screen_calls,
            gpu_screen_pairs=persistent_cache.gpu_screen_pairs,
            gpu_screen_seconds=persistent_cache.gpu_screen_nanoseconds / 1.0e9,
            gpu_candidate_seconds=persistent_cache.gpu_candidate_nanoseconds / 1.0e9,
            gpu_confirmed_edges=persistent_cache.gpu_confirmed_edges,
            gpu_certified_edges=persistent_cache.gpu_certified_edges,
            target_incident_prefetches=
                persistent_cache.target_incident_prefetches,
            target_edges_prefetched=persistent_cache.target_edges_prefetched,
            target_cutoffs=persistent_cache.target_cutoffs,
            cpu_clearance_checks=persistent_cache.cpu_clearance_checks,
            cpu_clearance_seconds=persistent_cache.cpu_clearance_nanoseconds / 1.0e9,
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
    free_collision_state!(collision_state)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
