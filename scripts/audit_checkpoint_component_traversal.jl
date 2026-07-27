"""
    audit_checkpoint_component_traversal.jl

Read-only audit of preserved predicted segments against previously exported
six-face-disconnected voxel labels. Every non-XCAT segment is sampled with the
same half-minimum-voxel step used by `growth_domain_audit`. Segments touching a
disconnected component are exported with their exact component transition
sequence. No mask or tree is modified.

Usage:
    julia --project=. --threads=8 \
        scripts/audit_checkpoint_component_traversal.jl \
        config.toml checkpoint.jls disconnected_voxels.csv new_output_dir
"""

using LinearAlgebra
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
    ispath(path) && error("Refusing to overwrite traversal-audit artifact: $(path)")
    partial = path * ".partial"
    ispath(partial) && error(
        "Refusing to overwrite partial traversal artifact: $(partial)")
    open(partial, "w") do io
        writer(io)
    end
    mv(partial, path)
    return path
end

function read_component_voxels(path, spacing_cm)
    lines = readlines(path)
    isempty(lines) && error("Disconnected-voxel CSV is empty")
    strip(lines[1]) ==
        "component,voxel_i,voxel_j,voxel_k,x_cm,y_cm,z_cm" ||
        error("Unexpected disconnected-voxel CSV header")
    labels = Dict{NTuple{3, Int}, Int}()
    origin = nothing
    # Decimal CSV round trips at coordinate magnitudes near 10--30 cm differ
    # by several Float64 ulps. This check is only for reconstructing one shared
    # array origin; 1e-10 cm is 2e8 times smaller than the 0.02 cm voxel.
    origin_consistency_tolerance_cm = 1.0e-10
    for (row, line) in enumerate(lines[2:end])
        fields = split(strip(line), ',')
        length(fields) == 7 || error("Malformed disconnected voxel row $(row + 1)")
        component = parse(Int, fields[1])
        voxel = (
            parse(Int, fields[2]),
            parse(Int, fields[3]),
            parse(Int, fields[4]),
        )
        point = SVector(
            parse(Float64, fields[5]),
            parse(Float64, fields[6]),
            parse(Float64, fields[7]),
        )
        candidate_origin = SVector(ntuple(axis ->
            point[axis] - (voxel[axis] - 0.5) * spacing_cm[axis], 3))
        if origin === nothing
            origin = candidate_origin
        elseif norm(candidate_origin - origin) >
                origin_consistency_tolerance_cm
            error("Disconnected voxel row $(row + 1) has inconsistent origin")
        end
        haskey(labels, voxel) && error("Duplicate disconnected voxel $(voxel)")
        labels[voxel] = component
    end
    origin === nothing && error("Disconnected-voxel CSV has no data rows")
    return labels, origin::SVector{3, Float64},
        origin_consistency_tolerance_cm
end

function point_voxel(point, origin, spacing)
    return ntuple(axis -> floor(Int,
        (point[axis] - origin[axis]) / spacing[axis]) + 1, 3)
end

function compressed_components(sequence)
    result = Int[]
    for component in sequence
        isempty(result) || result[end] != component || continue
        push!(result, component)
    end
    return result
end

function main(args=ARGS)
    length(args) == 4 || error(
        "Expected config, checkpoint, disconnected-voxel CSV, and new output directory")
    config_path, checkpoint_path, voxel_path, output_dir = abspath.(args)
    for path in (config_path, checkpoint_path, voxel_path)
        isfile(path) || error("Required input does not exist: $(path)")
    end
    ispath(output_dir) && error(
        "Refusing to reuse checkpoint traversal-audit directory: $(output_dir)")
    mkpath(output_dir)

    config = load_organ_config(config_path)
    spacing = SVector{3, Float64}(fill(config.voxel_spacing_cm, 3))
    sample_step_cm = 0.5 * minimum(spacing)
    labels, origin, origin_consistency_tolerance_cm =
        read_component_voxels(voxel_path, spacing)

    payload = open(Serialization.deserialize, checkpoint_path)
    get(payload, "schema_version", 0) == 1 || error(
        "Unsupported growth checkpoint schema")
    loaded_trees = get(payload, "trees", nothing)
    loaded_trees isa AbstractDict || error("Growth checkpoint has no trees")
    trees = Dict{String, GrowthTree}(
        String(name) => tree for (name, tree) in loaded_trees)

    rows = NamedTuple[]
    touched_components = Set{Int}()
    predicted_segment_count = 0
    for name in sort(collect(keys(trees)))
        tree = trees[name]
        for segment in eachindex(tree.segment_start)
            tree.is_xcat[segment] && continue
            predicted_segment_count += 1
            start_point = tree.vertices[tree.segment_start[segment]]
            stop_point = tree.vertices[tree.segment_end[segment]]
            length_cm = norm(stop_point - start_point)
            intervals = max(1, ceil(Int, length_cm / sample_step_cm))
            component_sequence = Vector{Int}(undef, intervals + 1)
            for position in 0:intervals
                fraction = position / intervals
                point = (1.0 - fraction) * start_point + fraction * stop_point
                component_sequence[position + 1] = get(
                    labels, point_voxel(point, origin, spacing), 0)
            end
            segment_components = sort(unique(filter(!=(0), component_sequence)))
            isempty(segment_components) && continue
            union!(touched_components, segment_components)
            push!(rows, (
                tree=name,
                segment=segment,
                label=tree.segment_label[segment],
                diameter_um=1.0e4 * tree.segment_diameter_cm[segment],
                length_mm=10.0 * length_cm,
                samples=intervals + 1,
                disconnected_samples=count(!=(0), component_sequence),
                start_component=component_sequence[1],
                stop_component=component_sequence[end],
                touched_components=segment_components,
                transition_sequence=compressed_components(component_sequence),
                start=start_point,
                stop=stop_point,
            ))
        end
    end

    output_csv = joinpath(output_dir, "checkpoint_component_traversal.csv")
    atomic_write(output_csv) do io
        println(io, "tree,segment,label,diameter_um,length_mm,samples," *
            "disconnected_samples,start_component,stop_component," *
            "touched_components,transition_sequence,x1_cm,y1_cm,z1_cm," *
            "x2_cm,y2_cm,z2_cm")
        for row in rows
            label = replace(row.label, ',' => ';')
            touched = join(row.touched_components, ';')
            transitions = join(row.transition_sequence, ';')
            println(io, join((
                row.tree, row.segment, label, row.diameter_um, row.length_mm,
                row.samples, row.disconnected_samples,
                row.start_component, row.stop_component,
                touched, transitions,
                row.start[1], row.start[2], row.start[3],
                row.stop[1], row.stop[2], row.stop[3],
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
        "sampling_rule" => "uniform segment parameter intervals with maximum step equal to one half minimum voxel spacing; endpoints included",
        "sample_step_cm" => sample_step_cm,
        "origin_consistency_tolerance_cm" =>
            origin_consistency_tolerance_cm,
        "predicted_segment_count" => predicted_segment_count,
        "segments_touching_disconnected_components" => length(rows),
        "touched_disconnected_component_count" => length(touched_components),
        "touched_disconnected_components" => sort(collect(touched_components)),
        "output_csv" => basename(output_csv),
        "output_csv_sha256" => sha256_file(output_csv),
        "interpretation" => "A touched component is required by the preserved checkpoint under the existing centerline sampling audit; this does not prove a positive-radius face-connected route.",
    )
    atomic_write(joinpath(output_dir,
        "checkpoint_component_traversal_manifest.toml")) do io
        TOML.print(io, manifest; sorted=true)
        println(io)
    end
    println("[checkpoint-traversal] predicted=$(predicted_segment_count) " *
        "touching=$(length(rows)) components=$(length(touched_components))")
    println("[checkpoint-traversal] complete output=$(output_dir)")
    flush(stdout)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
