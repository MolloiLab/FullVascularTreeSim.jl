#!/usr/bin/env julia

using Printf
using SHA
using TOML

length(ARGS) in (1, 2) || error(
    "usage: render_full_vascular_export.jl OUTPUT_DIR [OUTPUT_HTML]")
output_dir = abspath(ARGS[1])
segments_path = joinpath(output_dir, "full_vascular_segments.csv")
manifest_path = joinpath(output_dir, "run_manifest.toml")
viewer_path = length(ARGS) == 2 ? abspath(ARGS[2]) :
    joinpath(output_dir, "index.html")
all(isfile, (segments_path, manifest_path)) || error(
    "rendering requires full_vascular_segments.csv and run_manifest.toml")
ispath(viewer_path) && error(
    "refusing to overwrite existing viewer: $(viewer_path)")
dirname(viewer_path) == output_dir || error(
    "viewer must be written inside the completed output directory")

lines = readlines(segments_path)
isempty(lines) && error("combined segment CSV is empty")
header = split(lines[1], ','; keepempty=true)
required_columns = [
    "network", "role", "flow_orientation", "outlet", "provenance",
    "segment_id", "storage_start_vertex", "storage_end_vertex",
    "flow_from_vertex", "flow_to_vertex", "start_x_cm", "start_y_cm",
    "start_z_cm", "end_x_cm", "end_y_cm", "end_z_cm", "diameter_cm",
    "is_xcat", "label"]
header == required_columns || error(
    "combined segment CSV schema does not match the renderer schema")
column = Dict(name => index for (index, name) in pairs(header))

mutable struct ViewerTrace
    role::String
    count::Int
    x::Vector{String}
    y::Vector{String}
    z::Vector{String}
end

traces = Dict{String, ViewerTrace}()
for line_index in 2:length(lines)
    occursin('"', lines[line_index]) && error(
        "renderer accepts only the simulator's unquoted CSV schema")
    fields = split(lines[line_index], ','; keepempty=true)
    length(fields) == length(header) || error(
        "CSV row $(line_index) has the wrong field count")
    network = String(fields[column["network"]])
    role = String(fields[column["role"]])
    trace = get!(traces, network) do
        ViewerTrace(role, 0, String[], String[], String[])
    end
    trace.role == role || error("network $(network) has inconsistent roles")
    coordinates = ntuple(6) do offset
        value = parse(Float64, fields[column["start_x_cm"] + offset - 1])
        isfinite(value) || error("network $(network) has a nonfinite coordinate")
        value
    end
    start_x, start_y, start_z, stop_x, stop_y, stop_z = coordinates
    push!(trace.x, @sprintf("%.5f", start_x), @sprintf("%.5f", stop_x), "null")
    push!(trace.y, @sprintf("%.5f", start_y), @sprintf("%.5f", stop_y), "null")
    push!(trace.z, @sprintf("%.5f", start_z), @sprintf("%.5f", stop_z), "null")
    trace.count += 1
end

manifest = TOML.parsefile(manifest_path)
expected_counts = Dict(String(name) => Int(count)
    for (name, count) in manifest["network_segment_counts"])
Dict(name => trace.count for (name, trace) in traces) == expected_counts ||
    error("manifest segment counts do not match the combined CSV")
metrics = manifest["network_metrics"]

json_escape(value::AbstractString) = replace(
    value, '\\' => "\\\\", '"' => "\\\"", '\n' => "\\n")
colors = Dict(
    "LAD" => "#d62728",
    "LCX" => "#ff7f0e",
    "RCA" => "#bcbd22",
    "CoronaryVenousSystem" => "#1f77b4")
fallback = ("#d62728", "#ff7f0e", "#bcbd22", "#1f77b4", "#9467bd")
trace_json = String[]
for (position, name) in enumerate(sort!(collect(keys(traces))))
    trace = traces[name]
    p95_mm = 10.0 * Float64(metrics[name]["coverage_p95_cm"])
    label = "$(name): $(trace.count) segments, p95=$(round(p95_mm; digits=2)) mm"
    color = get(colors, name, fallback[mod1(position, length(fallback))])
    push!(trace_json,
        "{\"type\":\"scatter3d\",\"mode\":\"lines\"," *
        "\"name\":\"$(json_escape(label))\"," *
        "\"x\":[$(join(trace.x, ','))]," *
        "\"y\":[$(join(trace.y, ','))]," *
        "\"z\":[$(join(trace.z, ','))]," *
        "\"line\":{\"color\":\"$(color)\",\"width\":3}," *
        "\"hoverinfo\":\"name\"}")
end

html = """<!doctype html>
<html><head><meta charset="utf-8"><title>Full coronary vascular export</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
html,body{margin:0;height:100%;background:#101217;color:#e7e7e7;font-family:Arial,sans-serif}
#plot{width:100vw;height:100vh}#info{position:fixed;left:12px;top:12px;z-index:5;padding:10px 12px;background:rgba(0,0,0,.65);border-radius:4px;font-size:13px;line-height:1.4}
</style></head><body><div id="plot"></div>
<div id="info"><b>Full coronary arterial–venous export</b><br>512 paired beds · direct construction<br>vessel-only export view; drag to rotate, scroll to zoom</div>
<script>const traces=[$(join(trace_json, ",\n"))];
Plotly.newPlot("plot",traces,{paper_bgcolor:"#101217",plot_bgcolor:"#101217",margin:{l:0,r:0,t:0,b:0},scene:{bgcolor:"#101217",xaxis:{title:"x (cm)",color:"#ccc"},yaxis:{title:"y (cm)",color:"#ccc"},zaxis:{title:"z (cm)",color:"#ccc"},aspectmode:"data"},legend:{x:.99,xanchor:"right",y:.98,font:{color:"#ddd"},bgcolor:"rgba(0,0,0,.55)"}},{displaylogo:false,responsive:true});</script>
</body></html>
"""
open(viewer_path, "w") do io
    write(io, html)
end
viewer_sha256 = bytes2hex(open(SHA.sha256, viewer_path))
println("[full-vascular-export-viewer] wrote=$(viewer_path)")
println("  networks=$(length(traces)) segments=$(sum(trace.count for trace in values(traces)))")
println("  sha256=$(viewer_sha256)")
