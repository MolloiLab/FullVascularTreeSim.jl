using LinearAlgebra
using StaticArrays
using TOML
using VascularTreeSim

length(ARGS) >= 1 || error(
    "usage: diagnose_fixed_capacity.jl CONFIG.toml [BED_COUNT]")
config_path = abspath(ARGS[1])
parsed = TOML.parsefile(config_path)
config = load_organ_config(config_path)
full = parsed["full_vascular"]
bed_count = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : Int(full["bed_count"])

objects = xcat_object_dict(parse_xcat_nrb(config.nrb_path))
centerline_names = unique(vcat(
    [config.reference_surface],
    [spec.root_anchor_surface for spec in config.vessel_trees],
    reduce(vcat, [spec.surface_names for spec in config.vessel_trees];
           init=String[])))
xcat_trees = build_vessel_trees(
    [xcat_centerline_from_surface(objects[name]) for name in centerline_names],
    config)

trees = Dict{String, GrowthTree}()
spec_by_name = Dict(spec.name => spec for spec in config.vessel_trees)
for spec in config.vessel_trees
    tree = growth_tree_from_xcat(
        spec.name, xcat_trees[spec.name];
        terminal_diameter_cm=config.terminal_diameter_cm,
        root_diameter_cm=spec.root_capacity_diameter_cm > 0.0 ?
            spec.root_capacity_diameter_cm : nothing,
        root_capacity_diameter_mode=spec.root_capacity_diameter_mode)
    if spec.role === :venous
        samples, _, _, _ = xcat_sample_surface(
            objects[spec.root_anchor_surface];
            n_u=96, n_v=72, orient_outward=false)
        best = (distance=Inf, vertex=0)
        for vertex in eachindex(tree.vertices), raw_point in samples
            point = config.coordinate_scale * raw_point
            distance = norm(tree.vertices[vertex] - point)
            distance < best.distance &&
                (best = (distance=distance, vertex=vertex))
        end
        reroot_fixed_tree!(tree, best.vertex)
    end
    trees[spec.name] = tree
end

arterial_names = sort!([name for (name, spec) in spec_by_name
                        if spec.role === :arterial])
venous_names = sort!([name for (name, spec) in spec_by_name
                      if spec.role === :venous])
arterial_quotas, arterial_terminal =
    VascularTreeSim._murray_root_bed_quotas(
        [trees[name].root_diameter_cm for name in arterial_names],
        bed_count, config.murray_gamma)
venous_quotas, venous_terminal =
    VascularTreeSim._murray_root_bed_quotas(
        [trees[name].root_diameter_cm for name in venous_names],
        bed_count, config.murray_gamma)

println("FIXED_CAPACITY_DIAGNOSTIC bed_count=$(bed_count) " *
        "arterial_terminal_um=$(1.0e4 * arterial_terminal) " *
        "venous_terminal_um=$(1.0e4 * venous_terminal)")
for name in vcat(arterial_names, venous_names)
    tree = trees[name]
    spec = spec_by_name[name]
    quota = spec.role === :arterial ?
        arterial_quotas[findfirst(==(name), arterial_names)] :
        venous_quotas[findfirst(==(name), venous_names)]
    terminal = spec.role === :arterial ? arterial_terminal : venous_terminal
    capacities = [VascularTreeSim._terminal_capacity_limit(
        diameter, terminal;
        gamma=config.murray_gamma,
        proximal_gamma=config.proximal_murray_gamma,
        transition_diameter_cm=config.murray_transition_diameter_cm)
        for diameter in tree.segment_diameter_cm]
    root_child_segments = [tree.incoming_segment[child]
                           for child in tree.children[tree.root_vertex]]
    downstream_increases = NamedTuple[]
    for child_vertex in eachindex(tree.vertices)
        parent_segment = tree.incoming_segment[child_vertex]
        parent_segment == 0 && continue
        parent_diameter = tree.segment_diameter_cm[parent_segment]
        for grandchild in tree.children[child_vertex]
            child_segment = tree.incoming_segment[grandchild]
            child_diameter = tree.segment_diameter_cm[child_segment]
            child_diameter > parent_diameter + 1.0e-14 || continue
            push!(downstream_increases, (
                parent_segment=parent_segment,
                child_segment=child_segment,
                parent_diameter_mm=10.0 * parent_diameter,
                child_diameter_mm=10.0 * child_diameter,
                ratio=child_diameter / parent_diameter,
            ))
        end
    end
    sort!(downstream_increases; by=item -> (-item.ratio,
        item.parent_segment, item.child_segment))
    root_walk = NamedTuple[]
    vertex = tree.root_vertex
    for depth in 1:32
        isempty(tree.children[vertex]) && break
        child = first(sort(tree.children[vertex]; by=child -> (
            -tree.segment_diameter_cm[tree.incoming_segment[child]], child)))
        segment = tree.incoming_segment[child]
        push!(root_walk, (
            depth=depth,
            segment=segment,
            diameter_mm=10.0 * tree.segment_diameter_cm[segment],
            length_mm=10.0 * norm(tree.vertices[child] - tree.vertices[vertex]),
            label=tree.segment_label[segment],
            child_count=length(tree.children[child]),
        ))
        vertex = child
    end
    label_summary = Dict{String, Any}()
    for label in sort!(unique(tree.segment_label))
        segments = findall(==(label), tree.segment_label)
        label_summary[label] = (
            segment_count=length(segments),
            minimum_diameter_mm=10.0 * minimum(
                tree.segment_diameter_cm[segments]),
            maximum_diameter_mm=10.0 * maximum(
                tree.segment_diameter_cm[segments]),
            minimum_capacity=minimum(capacities[segments]),
            maximum_capacity=maximum(capacities[segments]))
    end
    println((
        network=name,
        role=spec.role,
        quota=quota,
        root_capacity_diameter_mm=10.0 * tree.root_diameter_cm,
        fixed_segment_count=length(tree.segment_start),
        fixed_minimum_diameter_mm=10.0 * minimum(tree.segment_diameter_cm),
        fixed_maximum_diameter_mm=10.0 * maximum(tree.segment_diameter_cm),
        root_child_diameters_mm=
            10.0 .* tree.segment_diameter_cm[root_child_segments],
        root_child_capacities=capacities[root_child_segments],
        downstream_diameter_increase_count=length(downstream_increases),
        largest_downstream_diameter_increases=first(
            downstream_increases, min(12, length(downstream_increases))),
        largest_diameter_root_walk=root_walk,
        labels=label_summary,
    ))
end
