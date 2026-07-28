#!/usr/bin/env julia

using LinearAlgebra
using SHA
using StaticArrays
using TOML
using VascularTreeSim

const POINT_TOLERANCE_CM = 1.0e-10
const CLEARANCE_RELATIVE_TOLERANCE = 1.0e-9

function parse_unquoted_csv(path::AbstractString)
    lines = readlines(path)
    isempty(lines) && error("CSV is empty: $(path)")
    header = split(lines[1], ','; keepempty=true)
    length(unique(header)) == length(header) || error(
        "CSV has duplicate columns: $(path)")
    any(line -> occursin('"', line), lines) && error(
        "This strict auditor accepts only the unquoted simulator CSV schema: $(path)")
    rows = Vector{Vector{SubString{String}}}(undef, length(lines) - 1)
    for index in 2:length(lines)
        fields = split(lines[index], ','; keepempty=true)
        length(fields) == length(header) || error(
            "CSV row $(index) has $(length(fields)) fields; expected $(length(header))")
        rows[index - 1] = fields
    end
    return (header=header, column=Dict(name => i for (i, name) in pairs(header)),
            rows=rows)
end

field(table, row, name::AbstractString) = row[table.column[String(name)]]

function parse_bool_strict(value::AbstractString)
    value == "true" && return true
    value == "false" && return false
    error("invalid Boolean token $(repr(value))")
end

function set_vertex!(vertices, assigned, vertex::Int,
                     point::SVector{3, Float64}, network::AbstractString)
    checkbounds(vertices, vertex)
    if assigned[vertex]
        vertices[vertex] == point || error(
            "network $(network) assigns inconsistent coordinates to vertex $(vertex)")
    else
        vertices[vertex] = point
        assigned[vertex] = true
    end
    return nothing
end

function reconstruct_network(name::String, rows, table,
                             terminal_diameter_cm::Float64)
    sort!(rows; by=row -> parse(Int, field(table, row, "segment_id")))
    segment_ids = [parse(Int, field(table, row, "segment_id")) for row in rows]
    segment_ids == collect(1:length(rows)) || error(
        "network $(name) segment IDs are not exactly 1:N")

    roles = unique(field(table, row, "role") for row in rows)
    orientations = unique(field(table, row, "flow_orientation") for row in rows)
    outlets = unique(field(table, row, "outlet") for row in rows)
    provenances = unique(field(table, row, "provenance") for row in rows)
    length(roles) == length(orientations) == length(outlets) ==
        length(provenances) == 1 || error(
        "network $(name) has inconsistent network-level metadata")
    role = Symbol(only(roles))
    orientation = Symbol(only(orientations))
    expected_orientation = role === :arterial ? :away_from_root :
        role === :venous ? :toward_root : error("unknown role $(role)")
    orientation === expected_orientation || error(
        "network $(name) has role/orientation mismatch")

    starts = [parse(Int, field(table, row, "storage_start_vertex")) for row in rows]
    stops = [parse(Int, field(table, row, "storage_end_vertex")) for row in rows]
    nv = maximum(vcat(starts, stops))
    nv == length(rows) + 1 || error(
        "network $(name) is not a tree by |E|=|V|-1")
    vertices = Vector{SVector{3, Float64}}(undef, nv)
    assigned = falses(nv)
    parent_vertex = zeros(Int, nv)
    incoming_segment = zeros(Int, nv)
    children = [Int[] for _ in 1:nv]
    diameters = Vector{Float64}(undef, length(rows))
    labels = Vector{String}(undef, length(rows))
    is_xcat = falses(length(rows))

    for (segment, row) in pairs(rows)
        start_vertex = starts[segment]
        stop_vertex = stops[segment]
        start_vertex != stop_vertex || error(
            "network $(name) segment $(segment) is a self-loop")
        start_point = SVector(
            parse(Float64, field(table, row, "start_x_cm")),
            parse(Float64, field(table, row, "start_y_cm")),
            parse(Float64, field(table, row, "start_z_cm")))
        stop_point = SVector(
            parse(Float64, field(table, row, "end_x_cm")),
            parse(Float64, field(table, row, "end_y_cm")),
            parse(Float64, field(table, row, "end_z_cm")))
        all(isfinite, start_point) && all(isfinite, stop_point) || error(
            "network $(name) segment $(segment) has a nonfinite coordinate")
        norm(stop_point - start_point) > VascularTreeSim.DEGENERATE_SEGMENT_LENGTH_CM ||
            error("network $(name) segment $(segment) is degenerate")
        set_vertex!(vertices, assigned, start_vertex, start_point, name)
        set_vertex!(vertices, assigned, stop_vertex, stop_point, name)
        parent_vertex[stop_vertex] == 0 || error(
            "network $(name) vertex $(stop_vertex) has multiple parents")
        parent_vertex[stop_vertex] = start_vertex
        incoming_segment[stop_vertex] = segment
        push!(children[start_vertex], stop_vertex)

        diameter = parse(Float64, field(table, row, "diameter_cm"))
        isfinite(diameter) && diameter > 0.0 || error(
            "network $(name) segment $(segment) has invalid diameter")
        diameters[segment] = diameter
        labels[segment] = String(field(table, row, "label"))
        is_xcat[segment] = parse_bool_strict(field(table, row, "is_xcat"))

        flow_from = parse(Int, field(table, row, "flow_from_vertex"))
        flow_to = parse(Int, field(table, row, "flow_to_vertex"))
        expected_flow = orientation === :away_from_root ?
            (start_vertex, stop_vertex) : (stop_vertex, start_vertex)
        (flow_from, flow_to) == expected_flow || error(
            "network $(name) segment $(segment) has inconsistent flow orientation")
    end
    all(assigned) || error("network $(name) has unassigned vertex IDs")
    roots = findall(==(0), parent_vertex)
    length(roots) == 1 || error(
        "network $(name) has $(length(roots)) structural roots")
    root = only(roots)
    root_segments = findall(==(root), starts)
    isempty(root_segments) && error("network $(name) root has no outgoing segment")
    tree = GrowthTree(
        name, vertices, parent_vertex, incoming_segment, children,
        starts, stops, diameters, labels, is_xcat, zeros(Int, nv),
        terminal_diameter_cm, root, maximum(diameters[root_segments]))
    assert_tree_topology!(tree)
    network = VascularNetwork(
        name, role, orientation, String(only(outlets)), tree;
        provenance=Symbol(only(provenances)))
    predicted_terminals = [vertex for vertex in eachindex(vertices)
        if isempty(children[vertex]) && incoming_segment[vertex] != 0 &&
           !is_xcat[incoming_segment[vertex]]]
    all(vertex -> diameters[incoming_segment[vertex]] == terminal_diameter_cm,
        predicted_terminals) || error(
        "network $(name) has a predicted terminal with a nonterminal diameter")
    return (network=network, predicted_terminals=predicted_terminals)
end

function nearest_terminal_distance(point, reconstructed)
    tree = reconstructed.network.tree
    isempty(reconstructed.predicted_terminals) && return (Inf, 0)
    distances = [norm(point - tree.vertices[vertex])
                 for vertex in reconstructed.predicted_terminals]
    return findmin(distances)
end

function sha256_hex(path::AbstractString)
    return bytes2hex(open(SHA.sha256, path))
end

length(ARGS) in (1, 2) || error(
    "usage: audit_full_vascular_export.jl OUTPUT_DIR [CONFIG_TOML]")
output_dir = abspath(ARGS[1])
config_path = length(ARGS) == 2 ? abspath(ARGS[2]) : nothing
manifest_path = joinpath(output_dir, "run_manifest.toml")
segments_path = joinpath(output_dir, "full_vascular_segments.csv")
beds_path = joinpath(output_dir, "perfusion_beds.csv")
viewer_path = joinpath(output_dir, "index.html")
all(isfile, (manifest_path, segments_path, beds_path)) || error(
    "export is missing a manifest, combined segments, or beds")

manifest = TOML.parsefile(manifest_path)
terminal_diameter_cm = Float64(manifest["terminal_diameter_cm"])
minimum_exchange_gap_cm = if config_path === nothing
    error("CONFIG_TOML is required to audit the declared exchange gap")
else
    config = TOML.parsefile(config_path)
    Float64(config["full_vascular"]["minimum_exchange_gap_cm"])
end
config = TOML.parsefile(config_path)
target_p95_distance_cm = Float64(config["growth"]["target_p95_distance_cm"])
target_max_distance_cm = Float64(config["growth"]["target_max_distance_cm"])
viewer_required = Bool(get(config["full_vascular"], "write_viewer", false))
viewer_required && !isfile(viewer_path) && error(
    "configuration requires a viewer, but index.html is absent")

segment_table = parse_unquoted_csv(segments_path)
required_segment_columns = [
    "network", "role", "flow_orientation", "outlet", "provenance",
    "segment_id", "storage_start_vertex", "storage_end_vertex",
    "flow_from_vertex", "flow_to_vertex", "start_x_cm", "start_y_cm",
    "start_z_cm", "end_x_cm", "end_y_cm", "end_z_cm", "diameter_cm",
    "is_xcat", "label"]
segment_table.header == required_segment_columns || error(
    "combined segment CSV schema does not match the audited schema")
rows_by_network = Dict{String, Vector{Vector{SubString{String}}}}()
for row in segment_table.rows
    name = String(field(segment_table, row, "network"))
    push!(get!(rows_by_network, name, Vector{Vector{SubString{String}}}()), row)
end
expected_counts = Dict(String(name) => Int(count)
    for (name, count) in manifest["network_segment_counts"])
Dict(name => length(rows) for (name, rows) in rows_by_network) == expected_counts ||
    error("manifest segment counts do not match the combined CSV")
reconstructed = Dict(name => reconstruct_network(
    name, rows, segment_table, terminal_diameter_cm)
    for (name, rows) in rows_by_network)

bed_table = parse_unquoted_csv(beds_path)
required_bed_columns = [
    "bed_id", "center_x_cm", "center_y_cm", "center_z_cm",
    "arterial_x_cm", "arterial_y_cm", "arterial_z_cm",
    "venous_x_cm", "venous_y_cm", "venous_z_cm", "tissue_weight",
    "arterial_network", "venous_network", "exchange_model"]
bed_table.header == required_bed_columns || error(
    "perfusion-bed CSV schema does not match the audited schema")
length(bed_table.rows) == Int(manifest["bed_count"]) || error(
    "manifest bed count does not match the bed CSV")

matched_terminals = Dict(name => Set{Int}() for name in keys(reconstructed))
separations_cm = Float64[]
required_separation_cm = terminal_diameter_cm + minimum_exchange_gap_cm
for (bed_index, row) in pairs(bed_table.rows)
    parse(Int, field(bed_table, row, "bed_id")) == bed_index || error(
        "bed IDs are not exactly 1:N")
    center = SVector(
        parse(Float64, field(bed_table, row, "center_x_cm")),
        parse(Float64, field(bed_table, row, "center_y_cm")),
        parse(Float64, field(bed_table, row, "center_z_cm")))
    arterial = SVector(
        parse(Float64, field(bed_table, row, "arterial_x_cm")),
        parse(Float64, field(bed_table, row, "arterial_y_cm")),
        parse(Float64, field(bed_table, row, "arterial_z_cm")))
    venous = SVector(
        parse(Float64, field(bed_table, row, "venous_x_cm")),
        parse(Float64, field(bed_table, row, "venous_y_cm")),
        parse(Float64, field(bed_table, row, "venous_z_cm")))
    all(isfinite, center) && all(isfinite, arterial) && all(isfinite, venous) ||
        error("bed $(bed_index) contains a nonfinite coordinate")
    norm(center - 0.5 * (arterial + venous)) <= POINT_TOLERANCE_CM || error(
        "bed $(bed_index) endpoints are not centered on the declared bed")
    separation_cm = norm(venous - arterial)
    separation_cm >= required_separation_cm *
        (1.0 - CLEARANCE_RELATIVE_TOLERANCE) || error(
        "bed $(bed_index) violates terminal radius-sum plus exchange-gap separation")
    push!(separations_cm, separation_cm)
    parse(Float64, field(bed_table, row, "tissue_weight")) > 0.0 || error(
        "bed $(bed_index) has nonpositive demand")
    field(bed_table, row, "exchange_model") == "lumped_microvascular_exchange" ||
        error("bed $(bed_index) has an unsupported exchange model")

    for (role, point) in ((:arterial, arterial), (:venous, venous))
        network_name = String(field(
            bed_table, row, role === :arterial ? "arterial_network" : "venous_network"))
        haskey(reconstructed, network_name) || error(
            "bed $(bed_index) references unknown network $(network_name)")
        reconstructed[network_name].network.role === role || error(
            "bed $(bed_index) assigns its $(role) endpoint to the wrong role")
        distance_cm, terminal_position = nearest_terminal_distance(
            point, reconstructed[network_name])
        distance_cm <= POINT_TOLERANCE_CM || error(
            "bed $(bed_index) $(role) endpoint is not a predicted terminal")
        terminal_vertex = reconstructed[network_name].predicted_terminals[
            terminal_position]
        terminal_vertex in matched_terminals[network_name] && error(
            "multiple bed endpoints map to network $(network_name) terminal $(terminal_vertex)")
        push!(matched_terminals[network_name], terminal_vertex)
    end
end
for (name, item) in reconstructed
    length(matched_terminals[name]) == length(item.predicted_terminals) || error(
        "network $(name) predicted terminal count does not equal its assigned bed count")
end

viewer_p95_mm = Dict{String, Float64}()
if isfile(viewer_path)
    viewer_source = read(viewer_path, String)
    for matched in eachmatch(
            r"\"name\":\"([^\"]+): ([0-9]+) segments, p95=([0-9.]+) mm\"",
            viewer_source)
        name = matched.captures[1]
        haskey(expected_counts, name) || continue
        parse(Int, matched.captures[2]) == expected_counts[name] || error(
            "viewer segment count does not match the combined CSV for $(name)")
        viewer_p95_mm[name] = parse(Float64, matched.captures[3])
    end
    keys(viewer_p95_mm) == keys(expected_counts) || error(
        "viewer does not report every constructed network")
    all(value -> value <= 10 * target_p95_distance_cm + 0.005,
        values(viewer_p95_mm)) || error(
        "viewer reports a rounded p95 beyond the configured acceptance gate")
end
manifest_p95_mm = Dict(
    String(name) => 10.0 * Float64(metrics["coverage_p95_cm"])
    for (name, metrics) in manifest["network_metrics"])
keys(manifest_p95_mm) == keys(expected_counts) || error(
    "manifest p95 metrics do not cover every constructed network")
all(value -> value <= 10 * target_p95_distance_cm,
    values(manifest_p95_mm)) || error(
    "manifest reports an exact p95 beyond the configured acceptance gate")

clearance_report = Dict{String, Any}()
network_names = sort!(collect(keys(reconstructed)))
for first_index in 1:(length(network_names) - 1)
    for second_index in (first_index + 1):length(network_names)
        first_name = network_names[first_index]
        second_name = network_names[second_index]
        audit = cross_network_clearance_audit(
            reconstructed[first_name].network,
            reconstructed[second_name].network;
            relative_tolerance=CLEARANCE_RELATIVE_TOLERANCE)
        audit.valid || error(
            "predicted cross-network capsule overlap: $(first_name) / $(second_name)")
        clearance_report["$(first_name)__$(second_name)"] = Dict(
            "predicted_overlap_count" => audit.predicted_overlap_count,
            "immutable_fixed_overlap_count" => audit.immutable_fixed_overlap_count,
            "valid" => audit.valid)
    end
end

artifact_hashes = Dict(
    "full_vascular_segments.csv" => sha256_hex(segments_path),
    "perfusion_beds.csv" => sha256_hex(beds_path),
    "run_manifest.toml" => sha256_hex(manifest_path))
isfile(viewer_path) &&
    (artifact_hashes["index.html"] = sha256_hex(viewer_path))
run_log_path = joinpath(output_dir, "run.log")
isfile(run_log_path) && (artifact_hashes["run.log"] = sha256_hex(run_log_path))

report = Dict{String, Any}(
    "schema_version" => 1,
    "status" => "accepted",
    "audit_scope" => "independent_export_topology_terminals_beds_and_cross_network_capsules",
    "bed_count" => length(bed_table.rows),
    "terminal_diameter_cm" => terminal_diameter_cm,
    "minimum_exchange_gap_cm" => minimum_exchange_gap_cm,
    "minimum_realized_endpoint_separation_cm" => minimum(separations_cm),
    "maximum_realized_endpoint_separation_cm" => maximum(separations_cm),
    "target_p95_distance_cm" => target_p95_distance_cm,
    "target_max_distance_cm" => target_max_distance_cm,
    "manifest_exact_p95_mm" => manifest_p95_mm,
    "viewer_present" => isfile(viewer_path),
    "viewer_rounded_p95_mm" => viewer_p95_mm,
    "segment_counts" => expected_counts,
    "predicted_terminal_counts" => Dict(name =>
        length(item.predicted_terminals) for (name, item) in reconstructed),
    "cross_network_clearance" => clearance_report,
    "sha256" => artifact_hashes,
    "coverage_note" => "Manifest p95 values are exact constructor results; viewer p95 values, when present, are rounded displays. This export audit checks the declared gate but does not regenerate the XCAT tissue quadrature.",
    "fixed_geometry_note" => "Fixed-XCAT preservation is enforced in-memory before export and is not independently re-derived from the NRB by this CSV audit.")
report_path = joinpath(output_dir, "validation_report.toml")
open(report_path, "w") do io
    TOML.print(io, report; sorted=true)
end

println("[full-vascular-export-audit] accepted")
println("  beds=$(length(bed_table.rows)) segments=$(sum(values(expected_counts)))")
println("  terminals=" * join(
    ["$(name)=$(length(reconstructed[name].predicted_terminals))"
     for name in network_names], " "))
println("  endpoint_separation_mm=$(10 * minimum(separations_cm))")
println("  predicted_cross_network_overlaps=0")
println("  report=$(report_path)")
