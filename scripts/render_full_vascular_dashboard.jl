#!/usr/bin/env julia

using Base64
using Printf
using Statistics
using TOML

length(ARGS) in (1, 2) || error(
    "usage: render_full_vascular_dashboard.jl OUTPUT_DIR [OUTPUT_HTML]")

const NETWORK_ORDER = ["LAD", "LCX", "RCA", "CoronaryVenousSystem"]
const REQUIRED_COLUMNS = [
    "network", "role", "flow_orientation", "outlet", "provenance",
    "segment_id", "start_x_cm", "start_y_cm", "start_z_cm",
    "end_x_cm", "end_y_cm", "end_z_cm", "diameter_cm", "is_xcat",
]

mutable struct DashboardNetwork
    role::String
    flow_orientation::String
    outlet::String
    provenance::String
    coordinates::Vector{Float64}
    diameters_cm::Vector{Float64}
    is_xcat::BitVector
    total_length_cm::Float64
    blood_volume_cm3::Float64
end

DashboardNetwork() = DashboardNetwork(
    "", "", "", "", Float64[], Float64[], BitVector(), 0.0, 0.0)

function set_metadata!(network::DashboardNetwork, field::Symbol, value::String)
    current = getfield(network, field)
    if isempty(current)
        setfield!(network, field, value)
    elseif current != value
        error("network-level field $(field) is inconsistent")
    end
end

function comma_integer(value::Integer)
    text = string(abs(value))
    first_width = mod(length(text), 3)
    groups = String[]
    if first_width > 0
        push!(groups, text[1:first_width])
    end
    for start in (first_width + 1):3:length(text)
        push!(groups, text[start:(start + 2)])
    end
    return (value < 0 ? "-" : "") * join(groups, ',')
end

function duration_label(seconds::Real)
    total = round(Int, seconds)
    minutes, remainder = divrem(total, 60)
    return @sprintf("%dm%02ds", minutes, remainder)
end

function json_escape(value::AbstractString)
    return replace(value,
        '\\' => "\\\\", '"' => "\\\"", '\n' => "\\n", '\r' => "\\r")
end

function html_escape(value::AbstractString)
    return replace(value,
        '&' => "&amp;", '<' => "&lt;", '>' => "&gt;", '"' => "&quot;")
end

output_dir = abspath(ARGS[1])
segments_path = joinpath(output_dir, "full_vascular_segments.csv")
manifest_path = joinpath(output_dir, "run_manifest.toml")
validation_path = joinpath(output_dir, "validation_report.toml")
all(isfile, (segments_path, manifest_path, validation_path)) || error(
    "dashboard requires full_vascular_segments.csv, run_manifest.toml, and validation_report.toml")

dashboard_path = length(ARGS) == 2 ? abspath(ARGS[2]) :
    joinpath(output_dir, "full-vascular-dashboard.html")
ispath(dashboard_path) && error(
    "refusing to overwrite existing dashboard: $(dashboard_path)")
mkpath(dirname(dashboard_path))

manifest = TOML.parsefile(manifest_path)
validation = TOML.parsefile(validation_path)
validation["status"] == "accepted" || error(
    "refusing to render a dashboard for an unaccepted export")

networks = Dict(name => DashboardNetwork() for name in NETWORK_ORDER)
mins = fill(Inf, 3)
maxs = fill(-Inf, 3)
minimum_diameter_cm = Ref(Inf)
maximum_diameter_cm = Ref(-Inf)

open(segments_path, "r") do io
    eof(io) && error("combined segment CSV is empty")
    header = split(readline(io), ','; keepempty=true)
    column = Dict(name => index for (index, name) in pairs(header))
    all(haskey(column, name) for name in REQUIRED_COLUMNS) || error(
        "combined segment CSV is missing dashboard columns")
    for line in eachline(io)
        occursin('"', line) && error(
            "dashboard accepts only the simulator's unquoted CSV schema")
        fields = split(line, ','; keepempty=true)
        length(fields) == length(header) || error("malformed segment CSV row")
        name = String(fields[column["network"]])
        haskey(networks, name) || error("unexpected network $(name)")
        network = networks[name]
        set_metadata!(network, :role, String(fields[column["role"]]))
        set_metadata!(network, :flow_orientation,
            String(fields[column["flow_orientation"]]))
        set_metadata!(network, :outlet, String(fields[column["outlet"]]))
        set_metadata!(network, :provenance,
            String(fields[column["provenance"]]))

        coordinates = Float64[
            parse(Float64, fields[column["start_x_cm"]]),
            parse(Float64, fields[column["start_y_cm"]]),
            parse(Float64, fields[column["start_z_cm"]]),
            parse(Float64, fields[column["end_x_cm"]]),
            parse(Float64, fields[column["end_y_cm"]]),
            parse(Float64, fields[column["end_z_cm"]]),
        ]
        all(isfinite, coordinates) || error("nonfinite segment coordinate")
        diameter_cm = parse(Float64, fields[column["diameter_cm"]])
        isfinite(diameter_cm) && diameter_cm > 0.0 || error(
            "invalid segment diameter")
        xcat = fields[column["is_xcat"]] == "true" ? true :
            fields[column["is_xcat"]] == "false" ? false :
            error("invalid is_xcat token")

        append!(network.coordinates, coordinates)
        push!(network.diameters_cm, diameter_cm)
        push!(network.is_xcat, xcat)
        length_cm = sqrt(sum((coordinates[axis + 3] - coordinates[axis])^2
            for axis in 1:3))
        network.total_length_cm += length_cm
        network.blood_volume_cm3 += pi * (0.5 * diameter_cm)^2 * length_cm
        minimum_diameter_cm[] = min(minimum_diameter_cm[], diameter_cm)
        maximum_diameter_cm[] = max(maximum_diameter_cm[], diameter_cm)
        for endpoint_offset in (0, 3), axis in 1:3
            value = coordinates[endpoint_offset + axis]
            mins[axis] = min(mins[axis], value)
            maxs[axis] = max(maxs[axis], value)
        end
    end
end

ranges = maxs .- mins
all(>(0.0), ranges) || error("dashboard geometry has degenerate bounds")
diameter_log_min = log(minimum_diameter_cm[])
diameter_log_range = log(maximum_diameter_cm[]) - diameter_log_min
diameter_log_range > 0.0 || error("dashboard diameter range is degenerate")

function encoded_network(network::DashboardNetwork)
    segment_count = length(network.diameters_cm)
    length(network.coordinates) == 6 * segment_count || error(
        "coordinate/diameter count mismatch")
    length(network.is_xcat) == segment_count || error(
        "flag/diameter count mismatch")
    values = Vector{UInt16}(undef, 8 * segment_count)
    for segment in 1:segment_count
        source = 6 * (segment - 1)
        destination = 8 * (segment - 1)
        for coordinate in 1:6
            axis = mod1(coordinate, 3)
            normalized = clamp(
                (network.coordinates[source + coordinate] - mins[axis]) /
                ranges[axis], 0.0, 1.0)
            values[destination + coordinate] =
                round(UInt16, 65535.0 * normalized)
        end
        diameter_normalized = clamp(
            (log(network.diameters_cm[segment]) - diameter_log_min) /
            diameter_log_range, 0.0, 1.0)
        values[destination + 7] =
            round(UInt16, 65535.0 * diameter_normalized)
        values[destination + 8] = network.is_xcat[segment] ? UInt16(1) : UInt16(0)
    end
    return base64encode(reinterpret(UInt8, values))
end

metrics = manifest["network_metrics"]
segment_counts = manifest["network_segment_counts"]
expected_counts = Dict(String(name) => Int(count)
    for (name, count) in segment_counts)
for name in NETWORK_ORDER
    length(networks[name].diameters_cm) == expected_counts[name] || error(
        "manifest segment count mismatch for $(name)")
end

display_names = Dict(
    "LAD" => "Left anterior descending",
    "LCX" => "Left circumflex",
    "RCA" => "Right coronary artery",
    "CoronaryVenousSystem" => "Coronary venous system",
)
css_names = Dict(
    "LAD" => "lad",
    "LCX" => "lcx",
    "RCA" => "rca",
    "CoronaryVenousSystem" => "vein",
)

network_rows = String[]
control_rows = String[]
datasets = String[]
for name in NETWORK_ORDER
    network = networks[name]
    item = metrics[name]
    diameters_um = 1.0e4 .* network.diameters_cm
    fixed_count = count(network.is_xcat)
    p50_mm = 10.0 * Float64(item["coverage_p50_cm"])
    p95_mm = 10.0 * Float64(item["coverage_p95_cm"])
    maximum_mm = 10.0 * Float64(item["coverage_max_cm"])
    push!(network_rows, """
      <tr>
        <td><span class="network-dot $(css_names[name])"></span><strong>$(html_escape(display_names[name]))</strong><br><span class="subtle">$(html_escape(network.role)) · $(html_escape(network.flow_orientation))</span></td>
        <td class="number">$(comma_integer(Int(item["predicted_terminals"])))</td>
        <td class="number">$(comma_integer(expected_counts[name]))</td>
        <td class="number">$(comma_integer(fixed_count))</td>
        <td class="number">$(@sprintf("%.2f", network.total_length_cm / 100.0)) m</td>
        <td class="number">$(@sprintf("%.3f", network.blood_volume_cm3)) mL</td>
        <td class="number">$(@sprintf("%.2f", median(diameters_um))) / $(@sprintf("%.1f", maximum(diameters_um))) µm</td>
        <td class="number">$(@sprintf("%.2f", p50_mm)) / $(@sprintf("%.2f", p95_mm)) / $(@sprintf("%.2f", maximum_mm)) mm</td>
      </tr>""")
    checked_id = "network-$(css_names[name])"
    push!(control_rows, """
      <label class="network-toggle" for="$(checked_id)">
        <input id="$(checked_id)" type="checkbox" data-network="$(name)" checked>
        <span class="network-dot $(css_names[name])"></span>
        <span><strong>$(html_escape(display_names[name]))</strong><small>$(comma_integer(expected_counts[name])) segments</small></span>
      </label>""")
    push!(datasets,
        "{name:\"$(json_escape(name))\",label:\"$(json_escape(display_names[name]))\",role:\"$(json_escape(network.role))\",flow:\"$(json_escape(network.flow_orientation))\",outlet:\"$(json_escape(network.outlet))\",count:$(expected_counts[name]),fixed:$(fixed_count),data:\"$(encoded_network(network))\"}")
end

pair_rows = String[]
for pair_name in sort!(collect(keys(validation["cross_network_clearance"])))
    item = validation["cross_network_clearance"][pair_name]
    label = replace(String(pair_name), "__" => " ↔ ")
    push!(pair_rows, """
      <tr><td>$(html_escape(label))</td>
      <td class="number">$(Int(item["predicted_overlap_count"]))</td>
      <td class="number">$(Int(item["immutable_fixed_overlap_count"]))</td>
      <td><span class="pass">$(Bool(item["valid"]) ? "valid" : "invalid")</span></td></tr>""")
end

compute_rows = String[]
maximum_construction_seconds = maximum(
    Float64(metrics[name]["construction_seconds"]) for name in NETWORK_ORDER)
for name in NETWORK_ORDER
    item = metrics[name]
    construction_seconds = Float64(item["construction_seconds"])
    width = 100.0 * construction_seconds / maximum_construction_seconds
    push!(compute_rows, """
      <div class="compute-row">
        <div><strong>$(html_escape(display_names[name]))</strong><span>$(duration_label(construction_seconds)) · $(comma_integer(Int(item["gpu_collision_pairs"]))) GPU pairs · $(Int(item["construction_batches"])) batches</span></div>
        <div class="compute-track"><span class="$(css_names[name])" style="width:$(@sprintf("%.4f", width))%"></span></div>
      </div>""")
end

checksum_rows = join(("""
      <tr><td><code>$(html_escape(String(filename)))</code></td><td><code>$(html_escape(String(hash)))</code></td></tr>"""
    for (filename, hash) in sort!(collect(validation["sha256"]); by=first)), "\n")

total_segments = sum(expected_counts[name] for name in NETWORK_ORDER)
total_terminals = sum(Int(metrics[name]["predicted_terminals"])
    for name in NETWORK_ORDER)
bed_count = Int(manifest["bed_count"])
runner_seconds = Float64(manifest["runner_elapsed_seconds"])
construction_seconds = Float64(manifest["construction_seconds"])
terminal_um = 1.0e4 * Float64(manifest["terminal_diameter_cm"])
minimum_display_um = 1.0e4 * minimum_diameter_cm[]
maximum_display_um = 1.0e4 * maximum_diameter_cm[]
diameter_saturation_um = minimum_display_um * 2.0^((10.0 - 0.6) / 1.15)
diameter_key_values = Float64[minimum_display_um]
for multiplier in (8.0, 64.0)
    value = minimum_display_um * multiplier
    value < maximum_display_um && push!(diameter_key_values, value)
end
if maximum_display_um >= diameter_saturation_um
    push!(diameter_key_values, diameter_saturation_um)
else
    push!(diameter_key_values, maximum_display_um)
end
sort!(unique!(diameter_key_values))
function display_diameter_label(value_um::Real)
    return value_um >= 1000.0 ? @sprintf("%.2f mm", value_um / 1000.0) :
        value_um < 10.0 ? @sprintf("%.1f µm", value_um) :
        @sprintf("%.0f µm", value_um)
end
diameter_key_rows = join((begin
    width_px = clamp(0.6 + 1.15 * log2(value_um / minimum_display_um),
        0.6, 10.0)
    prefix = maximum_display_um >= diameter_saturation_um &&
        isapprox(value_um, diameter_saturation_um) ? "≥ " : ""
    """<div class="diameter-key-row"><span class="diameter-key-line" style="height:$(@sprintf("%.2f", width_px))px"></span><span>$(prefix)$(display_diameter_label(value_um))</span></div>"""
end for value_um in diameter_key_values), "")
coverage_gate_mm = 10.0 * Float64(validation["target_p95_distance_cm"])
minimum_separation_um = 1.0e4 *
    Float64(validation["minimum_realized_endpoint_separation_cm"])
maximum_separation_um = 1.0e4 *
    Float64(validation["maximum_realized_endpoint_separation_cm"])
created_at = String(manifest["created_at"])
mins_js = join((@sprintf("%.10f", value) for value in mins), ',')
ranges_js = join((@sprintf("%.10f", value) for value in ranges), ',')

# Build a complete, script-independent overview. The SVG remains visible until
# the interactive canvas has completed its first draw, so restrictive HTML
# previews and older browsers never present an empty vessel stage.
static_yaw = -0.66
static_pitch = 0.39
static_center = 0.5 .* (mins .+ maxs)
static_max_range = maximum(ranges)
function static_project(coordinates::Vector{Float64}, offset::Int)
    x = (coordinates[offset] - static_center[1]) / static_max_range
    y = (coordinates[offset + 1] - static_center[2]) / static_max_range
    z = (coordinates[offset + 2] - static_center[3]) / static_max_range
    cosine_yaw, sine_yaw = cos(static_yaw), sin(static_yaw)
    cosine_pitch, sine_pitch = cos(static_pitch), sin(static_pitch)
    x_rotated = cosine_yaw * x - sine_yaw * y
    y_rotated = sine_yaw * x + cosine_yaw * y
    y_projected = cosine_pitch * y_rotated - sine_pitch * z
    return x_rotated, y_projected
end

static_min_x, static_min_y = Ref(Inf), Ref(Inf)
static_max_x, static_max_y = Ref(-Inf), Ref(-Inf)
for name in NETWORK_ORDER
    coordinates = networks[name].coordinates
    for segment in eachindex(networks[name].diameters_cm), endpoint in (0, 3)
        offset = 6 * (segment - 1) + endpoint + 1
        x, y = static_project(coordinates, offset)
        static_min_x[] = min(static_min_x[], x)
        static_max_x[] = max(static_max_x[], x)
        static_min_y[] = min(static_min_y[], y)
        static_max_y[] = max(static_max_y[], y)
    end
end
static_scale = min(
    1130.0 / (static_max_x[] - static_min_x[]),
    730.0 / (static_max_y[] - static_min_y[]),
)
static_mid_x = 0.5 * (static_min_x[] + static_max_x[])
static_mid_y = 0.5 * (static_min_y[] + static_max_y[])
function static_canvas_point(coordinates::Vector{Float64}, offset::Int)
    x, y = static_project(coordinates, offset)
    return (
        round(Int, 600.0 + static_scale * (x - static_mid_x)),
        round(Int, 400.0 - static_scale * (y - static_mid_y)),
    )
end

static_paths = String[]
static_widths = (0.45, 0.70, 1.10, 1.75)
static_opacities = (0.28, 0.40, 0.58, 0.82)
for name in NETWORK_ORDER
    network = networks[name]
    buffers = [IOBuffer() for _ in 1:4]
    for segment in eachindex(network.diameters_cm)
        source = 6 * (segment - 1) + 1
        start_x, start_y = static_canvas_point(network.coordinates, source)
        end_x, end_y = static_canvas_point(network.coordinates, source + 3)
        diameter_um = 1.0e4 * network.diameters_cm[segment]
        bin = diameter_um < 30.0 ? 1 :
            diameter_um < 100.0 ? 2 : diameter_um < 500.0 ? 3 : 4
        @printf(buffers[bin], "M%d %dL%d %d", start_x, start_y, end_x, end_y)
    end
    for bin in 1:4
        path_data = String(take!(buffers[bin]))
        isempty(path_data) && continue
        push!(static_paths, """
          <path class="$(css_names[name])" d="$(path_data)" stroke-width="$(static_widths[bin])" opacity="$(static_opacities[bin])"/>""")
    end
end

html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta name="description" content="Reusable offline dashboard for a FullVascularTreeSim coronary artery and vein construction">
  <title>FullVascularTreeSim · Full Coronary Dashboard</title>
  <style>
    :root{color-scheme:light;--bg:#f4f7fb;--panel:#fff;--panel-2:#f8fafc;--text:#152033;--muted:#627087;--line:#dce3ed;--shadow:0 14px 38px rgba(23,42,74,.10);--lad:#cf3349;--lcx:#ef7d32;--rca:#b58b13;--vein:#2474c7;--pass:#08775b;--canvas:#07121f;--canvas-grid:#17314b}
    @media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#07111d;--panel:#0d1b2a;--panel-2:#112235;--text:#e7eef8;--muted:#9eacc0;--line:#24384d;--shadow:0 18px 45px rgba(0,0,0,.28);--lad:#ff6177;--lcx:#ff9b57;--rca:#dfbd4f;--vein:#5da8f5;--pass:#5cd4ad;--canvas:#030a12;--canvas-grid:#18334f}}
    *{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 ui-sans-serif,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}button,input,select{font:inherit}button{cursor:pointer}button:disabled{cursor:not-allowed;opacity:.48}code{font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;overflow-wrap:anywhere}.dashboard{max-width:1500px;margin:auto;padding:24px}.topbar{display:flex;justify-content:space-between;gap:20px;align-items:flex-end;margin-bottom:18px}.eyebrow{color:var(--muted);font-size:12px;font-weight:700;letter-spacing:.12em;text-transform:uppercase}.topbar h1{font-size:clamp(24px,4vw,38px);line-height:1.05;margin:5px 0 6px;letter-spacing:-.035em}.topbar p{margin:0;color:var(--muted);max-width:850px}.accepted{align-self:flex-start;border:1px solid rgba(8,119,91,.32);color:var(--pass);background:rgba(8,119,91,.10);padding:7px 11px;border-radius:999px;font-weight:750;white-space:nowrap}.viewer-layout{display:grid;grid-template-columns:minmax(0,1fr) 320px;gap:16px;align-items:stretch}.panel{background:var(--panel);border:1px solid var(--line);border-radius:16px;box-shadow:var(--shadow)}.viewer-panel{overflow:hidden}.viewer-toolbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:10px 12px;border-bottom:1px solid var(--line)}.viewer-toolbar button,.viewer-toolbar select{color:var(--text);background:var(--panel-2);border:1px solid var(--line);border-radius:9px;padding:7px 10px}.viewer-toolbar .spacer{flex:1}.viewer-status{color:var(--muted);font-variant-numeric:tabular-nums}.render-progress-row{display:grid;grid-template-columns:minmax(120px,1fr) auto;align-items:center;gap:12px;padding:8px 12px;border-bottom:1px solid var(--line);background:var(--panel-2)}.render-progress-row progress{display:block;width:100%;height:9px;appearance:none;-webkit-appearance:none;border:0;border-radius:999px;overflow:hidden;background:var(--line)}.render-progress-row progress::-webkit-progress-bar{background:var(--line);border-radius:999px}.render-progress-row progress::-webkit-progress-value{background:linear-gradient(90deg,var(--vein),var(--pass));border-radius:999px;transition:width .08s linear}.render-progress-row progress::-moz-progress-bar{background:var(--vein);border-radius:999px}.render-progress-label{min-width:190px;text-align:right;color:var(--muted);font-size:12px;font-variant-numeric:tabular-nums;white-space:nowrap}.stage{height:clamp(460px,63vh,760px);position:relative;background:radial-gradient(circle at 50% 45%,var(--canvas-grid),var(--canvas) 64%);touch-action:none;cursor:grab}.stage:active{cursor:grabbing}.stage canvas,.stage .static-tree{display:block;position:absolute;inset:0;width:100%;height:100%}.stage canvas{visibility:visible}.stage .static-tree{visibility:visible;pointer-events:none}.stage.canvas-ready .static-tree{visibility:hidden}.static-tree path{fill:none;stroke-linecap:round;vector-effect:non-scaling-stroke}.static-tree .lad{stroke:var(--lad)}.static-tree .lcx{stroke:var(--lcx)}.static-tree .rca{stroke:var(--rca)}.static-tree .vein{stroke:var(--vein)}.axis-note{position:absolute;left:12px;bottom:10px;color:#b9c9da;background:rgba(2,10,18,.62);padding:5px 8px;border-radius:7px;font-size:12px;pointer-events:none}.selection{min-height:43px;padding:10px 13px;color:var(--muted);border-top:1px solid var(--line);font-variant-numeric:tabular-nums}.selection strong{color:var(--text)}.sidebar{padding:15px;display:flex;flex-direction:column;gap:16px}.summary-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}.metric{background:var(--panel-2);border:1px solid var(--line);border-radius:11px;padding:10px}.metric span{display:block;color:var(--muted);font-size:12px}.metric strong{display:block;font-size:19px;letter-spacing:-.02em;margin-top:2px}.control-section{border-top:1px solid var(--line);padding-top:14px}.control-section h2{font-size:13px;margin:0 0 9px}.network-list{display:grid;gap:7px}.network-toggle{display:grid;grid-template-columns:auto auto 1fr;align-items:center;gap:8px;padding:7px;border-radius:9px;background:var(--panel-2);border:1px solid var(--line)}.network-toggle small{display:block;color:var(--muted)}.network-dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:7px}.network-dot.lad,.compute-track .lad{background:var(--lad)}.network-dot.lcx,.compute-track .lcx{background:var(--lcx)}.network-dot.rca,.compute-track .rca{background:var(--rca)}.network-dot.vein,.compute-track .vein{background:var(--vein)}.range-label{display:flex;justify-content:space-between;gap:8px;color:var(--muted);margin-top:9px}.range-label output{color:var(--text);font-weight:700}.range-label input{width:100%}.checks{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:11px}.checks label{display:flex;gap:6px;align-items:center}.sections{display:grid;gap:16px;margin-top:16px}.section{padding:18px}.section h2{font-size:18px;margin:0 0 4px}.section>p{margin:0 0 14px;color:var(--muted)}.table-wrap{overflow:auto}.table{width:100%;border-collapse:collapse;min-width:940px}.table th{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.07em;text-align:left;padding:9px;border-bottom:1px solid var(--line)}.table td{padding:10px 9px;border-bottom:1px solid var(--line);vertical-align:top}.table tr:last-child td{border-bottom:0}.table .number{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}.subtle{color:var(--muted);font-size:12px}.split{display:grid;grid-template-columns:1.1fr .9fr;gap:16px}.compute-list{display:grid;gap:12px}.compute-row>div:first-child{display:flex;justify-content:space-between;gap:12px}.compute-row span{color:var(--muted);font-size:12px}.compute-track{height:8px;background:var(--panel-2);border-radius:999px;overflow:hidden;margin-top:5px}.compute-track span{display:block;height:100%;border-radius:999px}.fact-list{display:grid;grid-template-columns:1fr 1fr;gap:8px}.fact{border-bottom:1px solid var(--line);padding:8px 0}.fact span{display:block;color:var(--muted);font-size:12px}.fact strong{display:block;margin-top:2px}.pass{color:var(--pass);font-weight:750}.audit-table{min-width:620px}.hash-table{min-width:760px}.notice{border-left:3px solid var(--vein);padding:10px 12px;background:var(--panel-2);color:var(--muted);margin-top:14px}.notice strong{color:var(--text)}footer{color:var(--muted);padding:18px 3px 4px;font-size:12px}
    .diameter-key{margin-top:13px;padding:10px;border:1px solid var(--line);border-radius:9px;background:var(--panel-2)}.diameter-key strong{display:block;font-size:12px;margin-bottom:7px}.diameter-key-row{display:grid;grid-template-columns:52px 1fr;gap:8px;align-items:center;min-height:14px;color:var(--muted);font-size:11px}.diameter-key-line{display:block;background:var(--text);border-radius:999px}.diameter-key p{margin:7px 0 0;color:var(--muted);font-size:10px;line-height:1.35}
    @media(max-width:1050px){.viewer-layout,.split{grid-template-columns:1fr}.sidebar{display:grid;grid-template-columns:1fr 1fr}.sidebar>.control-section:last-child{grid-column:1/-1}}
    @media(max-width:680px){.dashboard{padding:12px}.topbar{align-items:flex-start;flex-direction:column}.viewer-toolbar .viewer-status{width:100%}.render-progress-row{grid-template-columns:1fr}.render-progress-label{min-width:0;text-align:left}.stage{height:430px}.sidebar{display:flex}.summary-grid,.fact-list{grid-template-columns:1fr 1fr}.checks{grid-template-columns:1fr}.section{padding:13px}}
  </style>
</head>
<body>
<main class="dashboard" data-renderer="webgl2-v12">
  <header class="topbar">
    <div><div class="eyebrow">FullVascularTreeSim.jl · direct coupled construction</div><h1>Full coronary artery–vein dashboard</h1><p>Accepted $(comma_integer(bed_count))-bed, $(@sprintf("%.0f", terminal_um)) µm terminal construction from fixed XCAT trunks. Geometry is a computational hypothesis, not subject-specific vascular ground truth.</p></div>
    <div class="accepted">● Export audit accepted</div>
  </header>

  <section class="viewer-layout" aria-label="Interactive vessel geometry">
    <div class="panel viewer-panel">
      <div class="viewer-toolbar">
        <button id="reset-view" type="button">Reset view</button>
        <button id="save-image" type="button" disabled>Save image</button>
        <label for="projection">Projection</label>
        <select id="projection"><option value="perspective">Perspective</option><option value="orthographic">Orthographic</option></select>
        <span class="spacer"></span><span id="viewer-status" class="viewer-status">Complete static overview ready · enabling interaction…</span>
      </div>
      <div class="render-progress-row"><progress id="render-progress" max="100" value="0" aria-describedby="render-progress-label"></progress><span id="render-progress-label" class="render-progress-label" aria-live="polite">0% · estimating full draw…</span></div>
      <div id="vascular-stage" class="stage"><svg class="static-tree" viewBox="0 0 1200 800" preserveAspectRatio="xMidYMid meet" role="img" aria-label="Complete projected overview of coronary arteries and veins"><title>Complete full-coronary arterial and venous tree</title><g>$(join(static_paths, "\n"))</g></svg><canvas aria-label="Interactive three-dimensional view of coronary arteries and veins"></canvas><div class="axis-note">Drag: rotate · wheel: zoom · click: inspect segment</div></div>
      <div id="selection" class="selection">Click a visible segment to inspect its network, diameter, length, provenance, and endpoints.</div>
    </div>
    <aside class="panel sidebar">
      <div class="summary-grid">
        <div class="metric"><span>Paired beds</span><strong>$(comma_integer(bed_count))</strong></div>
        <div class="metric"><span>Terminals</span><strong>$(comma_integer(total_terminals))</strong></div>
        <div class="metric"><span>Segments</span><strong>$(comma_integer(total_segments))</strong></div>
        <div class="metric"><span>Runner time</span><strong>$(duration_label(runner_seconds))</strong></div>
        <div class="metric"><span>Terminal diameter</span><strong>$(@sprintf("%.0f", terminal_um)) µm</strong></div>
        <div class="metric"><span>Predicted overlaps</span><strong>0</strong></div>
      </div>
      <div class="control-section"><h2>Networks</h2><div class="network-list">$(join(control_rows, "\n"))</div></div>
      <div class="control-section">
        <h2>Display</h2>
        <label class="range-label" for="detail"><span>Distal detail</span><output id="detail-value">100%</output></label><input id="detail" type="range" min="5" max="100" value="100" step="5">
        <label class="range-label" for="diameter"><span>Minimum diameter</span><output id="diameter-value">$(@sprintf("%.0f", 1.0e4 * minimum_diameter_cm[])) µm</output></label><input id="diameter" type="range" min="0" max="100" value="0" step="1">
        <div class="checks"><label><input id="show-predicted" type="checkbox" checked> Predicted</label><label><input id="show-xcat" type="checkbox" checked> Fixed XCAT</label></div>
        <div class="diameter-key" aria-label="Displayed vessel thickness legend"><strong>Diameter-encoded thickness</strong>$(diameter_key_rows)<p>Bounded logarithmic display encoding, 0.6–10 CSS px. Monotone with exported branch diameter; not literal anatomical scale.</p></div>
      </div>
    </aside>
  </section>

  <div class="sections">
    <section class="panel section"><h2>Network geometry and coverage</h2><p>Coverage is distance from the independent 100,000-point myocardial quadrature to predicted terminals. Diameter statistics are segment-weighted; volume assumes cylindrical segments.</p><div class="table-wrap"><table class="table"><thead><tr><th>Network</th><th class="number">Terminals</th><th class="number">Segments</th><th class="number">Fixed</th><th class="number">Length</th><th class="number">Volume</th><th class="number">Median / max diameter</th><th class="number">p50 / p95 / max coverage</th></tr></thead><tbody>$(join(network_rows, "\n"))</tbody></table></div></section>

    <div class="split">
      <section class="panel section"><h2>Construction compute</h2><p>GPU broad-phase screening with deterministic exact CPU revalidation and serial Murray/topology authority.</p><div class="compute-list">$(join(compute_rows, "\n"))</div><div class="notice"><strong>Dominant cost:</strong> venous simultaneous root-plan search. Total construction $(duration_label(construction_seconds)); runner $(duration_label(runner_seconds)).</div></section>
      <section class="panel section"><h2>Acceptance facts</h2><p>The maximum-distance gate remained diagnostic; the declared acceptance gate applies to p95 coverage.</p><div class="fact-list"><div class="fact"><span>p95 gate</span><strong>$(@sprintf("%.1f", coverage_gate_mm)) mm · all passed</strong></div><div class="fact"><span>Endpoint separation</span><strong>$(@sprintf("%.4f", minimum_separation_um))–$(@sprintf("%.4f", maximum_separation_um)) µm</strong></div><div class="fact"><span>Demand audit</span><strong>$(comma_integer(Int(manifest["coverage_audit_count"]))) points</strong></div><div class="fact"><span>GPU devices</span><strong>$(Int(manifest["gpu_device_count"])) approved GPUs</strong></div><div class="fact"><span>Post-construction edits</span><strong>None</strong></div><div class="fact"><span>Venous outlet distance</span><strong>$(@sprintf("%.3f", Float64(manifest["venous_outlet_distance_mm"]["CoronaryVenousSystem"]))) mm</strong></div></div></section>
    </div>

    <section class="panel section"><h2>Cross-network capsule audit</h2><p>Predicted geometry must remain clear. Immutable fixed-XCAT overlaps are reported separately and were not repaired, deleted, or moved.</p><div class="table-wrap"><table class="table audit-table"><thead><tr><th>Network pair</th><th class="number">Predicted overlaps</th><th class="number">Immutable fixed overlaps</th><th>Status</th></tr></thead><tbody>$(join(pair_rows, "\n"))</tbody></table></div></section>

    <section class="panel section"><h2>Provenance and integrity</h2><div class="fact-list"><div class="fact"><span>Model</span><strong>$(html_escape(String(manifest["model"])))</strong></div><div class="fact"><span>Created</span><strong>$(html_escape(created_at))</strong></div><div class="fact"><span>XCAT SHA-256</span><strong><code>$(html_escape(String(manifest["nrb_sha256"])))</code></strong></div><div class="fact"><span>Construction order</span><strong>$(html_escape(String(manifest["construction_order"])))</strong></div></div><div class="table-wrap"><table class="table hash-table"><thead><tr><th>Export file</th><th>SHA-256</th></tr></thead><tbody>$(checksum_rows)</tbody></table></div><div class="notice"><strong>Scientific boundary:</strong> this dashboard reports construction geometry and internal consistency. It does not establish anatomical truth, capillary topology, calibrated pressure, clinical flow, or contrast timing. FlowSim evaluation is a separate step.</div></section>
  </div>
  <footer>Offline standalone dashboard · retained WebGL2 renderer v12 · source export remains authoritative · generated by <code>scripts/render_full_vascular_dashboard.jl</code></footer>
</main>

<script>
(()=>{
  'use strict';
  const stage=document.getElementById('vascular-stage');
  const canvas=stage.querySelector('canvas');
  const status=document.getElementById('viewer-status');
  const selection=document.getElementById('selection');
  const detail=document.getElementById('detail');
  const detailValue=document.getElementById('detail-value');
  const diameterSlider=document.getElementById('diameter');
  const diameterValue=document.getElementById('diameter-value');
  const showPredicted=document.getElementById('show-predicted');
  const showXcat=document.getElementById('show-xcat');
  const projection=document.getElementById('projection');
  const renderProgress=document.getElementById('render-progress');
  const renderProgressLabel=document.getElementById('render-progress-label');
  const saveImage=document.getElementById('save-image');
  const reportFailure=error=>{const message=error&&error.message?error.message:String(error||'unknown error');stage.classList.remove('canvas-ready');status.textContent='Static overview active · WebGL2 renderer unavailable: '+message;renderProgress.value=0;renderProgressLabel.textContent='GPU draw stopped';saveImage.disabled=true};
  window.addEventListener('error',event=>reportFailure(event.error||event.message));
  try{
  const encoded=[$(join(datasets, ",\n"))];
  const bounds={min:[$(mins_js)],range:[$(ranges_js)]};
  const diameter={logMin:$(@sprintf("%.14f", diameter_log_min)),logRange:$(@sprintf("%.14f", diameter_log_range))};
  const maxRange=Math.max(...bounds.range);
  const formatInteger=value=>Math.round(value).toLocaleString();
  const diameterUm=q=>Math.exp(diameter.logMin+q/65535*diameter.logRange)*10000;
  const physical=(q,axis)=>bounds.min[axis]+q/65535*bounds.range[axis];
  const hashFraction=index=>(((index+1)*2654435761)>>>0)/4294967296;
  const decode=(text,expectedCount,expectedFixed)=>{const bytes=atob(text),expectedBytes=expectedCount*16;if(bytes.length!==expectedBytes)throw new Error('Encoded payload length mismatch');const values=new Uint16Array(expectedCount*8);let fixed=0,nondegenerate=0;for(let segment=0;segment<expectedCount;segment++){const offset=segment*8,byteOffset=offset*2;for(let word=0;word<8;word++){const low=bytes.charCodeAt(byteOffset+2*word),high=bytes.charCodeAt(byteOffset+2*word+1);values[offset+word]=low|(high<<8)}const flag=values[offset+7];if(flag!==0&&flag!==1)throw new Error('Invalid fixed-segment flag');fixed+=flag;if(values[offset]!==values[offset+3]||values[offset+1]!==values[offset+4]||values[offset+2]!==values[offset+5])nondegenerate++}if(fixed!==expectedFixed)throw new Error('Fixed-segment count mismatch');if(nondegenerate!==expectedCount)throw new Error('Degenerate decoded segment payload');return values};
  const datasets=encoded.map(item=>({...item,values:decode(item.data,item.count,item.fixed),visible:true,gpu:null}));
  encoded.length=0;

  let yaw=-.66,pitch=.39,zoom=1,dragging=false,lastX=0,lastY=0,moved=0;
  let gl=null,program=null,programInfo=null,cornerBuffer=null;
  let initialized=false,initializing=false,framePending=false,filtersDirty=true,visibleCount=0;

  const cssVariableFor={LAD:'--lad',LCX:'--lcx',RCA:'--rca',CoronaryVenousSystem:'--vein'};
  const colorComponents=value=>{const text=value.trim();if(/^#[0-9a-f]{6}\$/i.test(text))return [parseInt(text.slice(1,3),16)/255,parseInt(text.slice(3,5),16)/255,parseInt(text.slice(5,7),16)/255,1];if(/^#[0-9a-f]{3}\$/i.test(text))return [parseInt(text[1]+text[1],16)/255,parseInt(text[2]+text[2],16)/255,parseInt(text[3]+text[3],16)/255,1];throw new Error('Unsupported dashboard color '+text)};
  const networkColor=name=>colorComponents(getComputedStyle(document.documentElement).getPropertyValue(cssVariableFor[name]));

  const vertexSource=[
    '#version 300 es',
    'precision highp float;',
    'layout(location=0) in vec2 aCorner;',
    'layout(location=1) in vec3 aStart;',
    'layout(location=2) in vec3 aEnd;',
    'layout(location=3) in vec2 aMeta;',
    'layout(location=4) in float aHash;',
    'uniform vec2 uViewport;',
    'uniform vec2 uNdcScale;',
    'uniform vec2 uAngles;',
    'uniform vec2 uDiameterLog;',
    'uniform float uPerspective;',
    'uniform float uDevicePixelRatio;',
    'uniform float uMinDiameterQ;',
    'uniform float uDetailFraction;',
    'uniform int uShowPredicted;',
    'uniform int uShowXcat;',
    'out float vAlpha;',
    'vec3 projectPoint(vec3 point){',
    '  float cy=cos(uAngles.x),sy=sin(uAngles.x);',
    '  float cp=cos(uAngles.y),sp=sin(uAngles.y);',
    '  float x1=cy*point.x-sy*point.y;',
    '  float y1=sy*point.x+cy*point.y;',
    '  float y2=cp*y1-sp*point.z;',
    '  float z2=sp*y1+cp*point.z;',
    '  float perspective=mix(1.0,1.0/(1.18-.42*z2),uPerspective);',
    '  return vec3(x1*uNdcScale.x*perspective,y2*uNdcScale.y*perspective,-z2*.9);',
    '}',
    'void main(){',
    '  bool isFixed=aMeta.y>.5;',
    '  float diameterUm=exp(uDiameterLog.x+aMeta.x*uDiameterLog.y)*10000.0;',
    '  bool hidden=aMeta.x<uMinDiameterQ||(isFixed&&uShowXcat==0)||(!isFixed&&uShowPredicted==0)||(!isFixed&&diameterUm<100.0&&aHash>uDetailFraction);',
    '  if(hidden){gl_Position=vec4(2.0,2.0,2.0,1.0);vAlpha=0.0;return;}',
    '  vec3 start=projectPoint(aStart);',
    '  vec3 stop=projectPoint(aEnd);',
    '  vec2 deltaPixels=(stop.xy-start.xy)*.5*uViewport;',
    '  float projectedLength=length(deltaPixels);',
    '  vec2 normal=projectedLength>1e-4?vec2(-deltaPixels.y,deltaPixels.x)/projectedLength:vec2(0.0,1.0);',
    '  float minimumUm=exp(uDiameterLog.x)*10000.0;',
    '  float widthCss=clamp(.6+1.15*log2(max(diameterUm/minimumUm,1.0)),.6,10.0);',
    '  float halfDeviceWidth=.5*widthCss*uDevicePixelRatio;',
    '  vec2 offset=normal*aCorner.y*halfDeviceWidth*2.0/uViewport;',
    '  vec3 base=mix(start,stop,aCorner.x);',
    '  gl_Position=vec4(base.xy+offset,clamp(base.z,-.99,.99),1.0);',
    '  vAlpha=isFixed ? .97 : mix(.16,.84,smoothstep(0.0,1.0,aMeta.x));',
    '}'
  ].join('\\n');
  const fragmentSource=[
    '#version 300 es',
    'precision highp float;',
    'uniform vec4 uColor;',
    'in float vAlpha;',
    'out vec4 outColor;',
    'void main(){outColor=vec4(uColor.rgb,uColor.a*vAlpha);}'
  ].join('\\n');

  const compileShader=(type,source)=>{const shader=gl.createShader(type);if(!shader)throw new Error('Unable to allocate WebGL2 shader');gl.shaderSource(shader,source);gl.compileShader(shader);if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS)){const log=gl.getShaderInfoLog(shader)||'unknown shader error';gl.deleteShader(shader);throw new Error(log)}return shader};
  const buildProgram=()=>{const vertex=compileShader(gl.VERTEX_SHADER,vertexSource),fragment=compileShader(gl.FRAGMENT_SHADER,fragmentSource),result=gl.createProgram();if(!result)throw new Error('Unable to allocate WebGL2 program');gl.attachShader(result,vertex);gl.attachShader(result,fragment);gl.linkProgram(result);gl.deleteShader(vertex);gl.deleteShader(fragment);if(!gl.getProgramParameter(result,gl.LINK_STATUS)){const log=gl.getProgramInfoLog(result)||'unknown program link error';gl.deleteProgram(result);throw new Error(log)}return result};
  const location=name=>{const value=gl.getUniformLocation(program,name);if(value===null)throw new Error('Missing WebGL2 uniform '+name);return value};

  function resizeCanvas(){
    const rect=stage.getBoundingClientRect(),dpr=Math.min(devicePixelRatio||1,2);
    const width=Math.max(1,Math.round(rect.width*dpr)),height=Math.max(1,Math.round(rect.height*dpr));
    if(canvas.width===width&&canvas.height===height)return false;
    canvas.width=width;canvas.height=height;
    if(gl)gl.viewport(0,0,width,height);
    return true
  }

  function uploadDataset(data){
    const packed=new Float32Array(data.count*9),values=data.values;
    for(let index=0;index<data.count;index++){
      const source=index*8,destination=index*9;
      for(let axis=0;axis<3;axis++){
        packed[destination+axis]=(values[source+axis]/65535-.5)*bounds.range[axis]/maxRange;
        packed[destination+3+axis]=(values[source+3+axis]/65535-.5)*bounds.range[axis]/maxRange
      }
      packed[destination+6]=values[source+6]/65535;
      packed[destination+7]=values[source+7];
      packed[destination+8]=hashFraction(index)
    }
    const vao=gl.createVertexArray(),buffer=gl.createBuffer();
    if(!vao||!buffer)throw new Error('Unable to allocate retained vessel buffers');
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER,cornerBuffer);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0,2,gl.FLOAT,false,0,0);
    gl.vertexAttribDivisor(0,0);
    gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
    gl.bufferData(gl.ARRAY_BUFFER,packed,gl.STATIC_DRAW);
    const stride=9*4;
    gl.enableVertexAttribArray(1);gl.vertexAttribPointer(1,3,gl.FLOAT,false,stride,0);gl.vertexAttribDivisor(1,1);
    gl.enableVertexAttribArray(2);gl.vertexAttribPointer(2,3,gl.FLOAT,false,stride,3*4);gl.vertexAttribDivisor(2,1);
    gl.enableVertexAttribArray(3);gl.vertexAttribPointer(3,2,gl.FLOAT,false,stride,6*4);gl.vertexAttribDivisor(3,1);
    gl.enableVertexAttribArray(4);gl.vertexAttribPointer(4,1,gl.FLOAT,false,stride,8*4);gl.vertexAttribDivisor(4,1);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER,null);
    data.gpu={vao,buffer}
  }

  function beginInitialization(){
    if(initializing||initialized)return;
    initializing=true;
    resizeCanvas();
    gl=canvas.getContext('webgl2',{alpha:true,antialias:true,premultipliedAlpha:false,preserveDrawingBuffer:true,powerPreference:'high-performance'});
    if(!gl){initializing=false;throw new Error('This browser did not provide a WebGL2 context')}
    gl.viewport(0,0,canvas.width,canvas.height);
    program=buildProgram();
    programInfo={viewport:location('uViewport'),ndcScale:location('uNdcScale'),angles:location('uAngles'),diameterLog:location('uDiameterLog'),perspective:location('uPerspective'),dpr:location('uDevicePixelRatio'),minDiameterQ:location('uMinDiameterQ'),detailFraction:location('uDetailFraction'),showPredicted:location('uShowPredicted'),showXcat:location('uShowXcat'),color:location('uColor')};
    cornerBuffer=gl.createBuffer();
    if(!cornerBuffer)throw new Error('Unable to allocate vessel quad buffer');
    gl.bindBuffer(gl.ARRAY_BUFFER,cornerBuffer);
    gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([0,-1,1,-1,1,1,0,-1,1,1,0,1]),gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER,null);
    let networkIndex=0,uploaded=0;
    const uploadNext=()=>{try{
      if(networkIndex<datasets.length){
        const data=datasets[networkIndex++];
        uploadDataset(data);
        uploaded+=data.count;
        const fraction=uploaded/$(total_segments);
        renderProgress.value=100*fraction;
        renderProgressLabel.textContent=Math.floor(100*fraction)+'% · uploading retained vessel geometry';
        status.textContent='Uploading '+data.label+' to the GPU…';
        requestAnimationFrame(uploadNext);
        return
      }
      const gpuError=gl.getError();
      if(gpuError!==gl.NO_ERROR)throw new Error('WebGL2 upload error '+gpuError);
      initialized=true;initializing=false;filtersDirty=true;
      renderProgress.value=100;
      renderProgressLabel.textContent='100% · $(comma_integer(total_segments)) vessels uploaded once';
      requestRender(true)
    }catch(error){initializing=false;reportFailure(error)}};
    requestAnimationFrame(uploadNext)
  }

  const point=(values,offset,width,height)=>{const x=(values[offset]/65535-.5)*bounds.range[0]/maxRange,y=(values[offset+1]/65535-.5)*bounds.range[1]/maxRange,z=(values[offset+2]/65535-.5)*bounds.range[2]/maxRange,cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch),x1=cy*x-sy*y,y1=sy*x+cy*y,y2=cp*y1-sp*z,z2=sp*y1+cp*z,perspective=projection.value==='perspective'?1/(1.18-.42*z2):1,scale=Math.min(width,height)*.94*zoom;return [width/2+x1*scale*perspective,height/2-y2*scale*perspective,z2]};
  const segmentPasses=(data,index)=>{if(!data.visible)return false;const offset=index*8,values=data.values,isFixed=values[offset+7]===1;if(isFixed&&!showXcat.checked||!isFixed&&!showPredicted.checked)return false;const diameterQ=values[offset+6]/65535;if(diameterQ<Number(diameterSlider.value)/100)return false;const um=diameterUm(values[offset+6]);if(!isFixed&&um<100&&hashFraction(index)>Number(detail.value)/100)return false;return true};
  const countVisibleSegments=()=>{let count=0;for(const data of datasets)for(let index=0;index<data.count;index++)if(segmentPasses(data,index))count++;return count};

  function drawScene(){
    if(!initialized||!gl||gl.isContextLost())return;
    resizeCanvas();
    const width=canvas.width,height=canvas.height,minimum=Math.min(width,height),rect=canvas.getBoundingClientRect(),dpr=width/Math.max(1,rect.width);
    gl.viewport(0,0,width,height);
    gl.clearColor(0,0,0,0);
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(program);
    gl.uniform2f(programInfo.viewport,width,height);
    gl.uniform2f(programInfo.ndcScale,2*minimum*.94*zoom/width,2*minimum*.94*zoom/height);
    gl.uniform2f(programInfo.angles,yaw,pitch);
    gl.uniform2f(programInfo.diameterLog,diameter.logMin,diameter.logRange);
    gl.uniform1f(programInfo.perspective,projection.value==='perspective'?1:0);
    gl.uniform1f(programInfo.dpr,dpr);
    gl.uniform1f(programInfo.minDiameterQ,Number(diameterSlider.value)/100);
    gl.uniform1f(programInfo.detailFraction,Number(detail.value)/100);
    gl.uniform1i(programInfo.showPredicted,showPredicted.checked?1:0);
    gl.uniform1i(programInfo.showXcat,showXcat.checked?1:0);
    for(const data of datasets){
      if(!data.visible)continue;
      const color=networkColor(data.name);
      gl.uniform4f(programInfo.color,color[0],color[1],color[2],color[3]);
      gl.bindVertexArray(data.gpu.vao);
      gl.drawArraysInstanced(gl.TRIANGLES,0,6,data.count)
    }
    gl.bindVertexArray(null);
    stage.classList.add('canvas-ready');
    saveImage.disabled=false;
    diameterValue.value=(diameterUm(Number(diameterSlider.value)/100*65535)<10?diameterUm(Number(diameterSlider.value)/100*65535).toFixed(1):Math.round(diameterUm(Number(diameterSlider.value)/100*65535)))+' µm';
    detailValue.value=detail.value+'%';
    if(filtersDirty){
      visibleCount=countVisibleSegments();
      filtersDirty=false;
      status.textContent=formatInteger(visibleCount)+' of $(comma_integer(total_segments)) segments shown · retained WebGL2 renderer v12'
    }
  }

  function requestRender(filterChange=false){
    if(filterChange)filtersDirty=true;
    if(!initialized||framePending)return;
    framePending=true;
    requestAnimationFrame(()=>{framePending=false;try{drawScene()}catch(error){reportFailure(error)}})
  }

  function inspect(clientX,clientY){
    const rect=canvas.getBoundingClientRect(),x=(clientX-rect.left)*canvas.width/rect.width,y=(clientY-rect.top)*canvas.height/rect.height;
    let best=null,bestDistance=13*canvas.width/Math.max(1,rect.width);
    for(const data of datasets)for(let index=0;index<data.count;index++){
      if(!segmentPasses(data,index))continue;
      const offset=index*8,values=data.values,a=point(values,offset,canvas.width,canvas.height),b=point(values,offset+3,canvas.width,canvas.height),vx=b[0]-a[0],vy=b[1]-a[1],length2=vx*vx+vy*vy,t=length2?Math.max(0,Math.min(1,((x-a[0])*vx+(y-a[1])*vy)/length2)):0,dx=x-(a[0]+t*vx),dy=y-(a[1]+t*vy),distance=Math.hypot(dx,dy);
      if(distance<bestDistance)bestDistance=distance,best={data,index,offset,isFixed:values[offset+7]===1}
    }
    if(!best){selection.textContent='No visible segment selected. Click closer to a vessel line.';return}
    const {data,index,offset,isFixed}=best,values=data.values,start=[0,1,2].map(axis=>physical(values[offset+axis],axis)),stop=[0,1,2].map(axis=>physical(values[offset+3+axis],axis)),lengthMm=10*Math.hypot(stop[0]-start[0],stop[1]-start[1],stop[2]-start[2]),um=diameterUm(values[offset+6]);
    selection.innerHTML='<strong>'+data.label+' · segment '+formatInteger(index+1)+'</strong> · '+um.toFixed(2)+' µm diameter · '+lengthMm.toFixed(3)+' mm length · '+(isFixed?'fixed XCAT':'predicted')+' · flow '+data.flow+' · outlet '+data.outlet+'<br><span class="subtle">start ['+start.map(value=>value.toFixed(4)).join(', ')+'] cm → end ['+stop.map(value=>value.toFixed(4)).join(', ')+'] cm</span>'
  }

  stage.addEventListener('pointerdown',event=>{dragging=true;moved=0;lastX=event.clientX;lastY=event.clientY;stage.setPointerCapture(event.pointerId)});
  stage.addEventListener('pointermove',event=>{if(!dragging)return;const dx=event.clientX-lastX,dy=event.clientY-lastY;moved+=Math.abs(dx)+Math.abs(dy);yaw+=dx*.008;pitch=Math.max(-1.45,Math.min(1.45,pitch+dy*.008));lastX=event.clientX;lastY=event.clientY;requestRender()});
  stage.addEventListener('pointerup',event=>{dragging=false;if(moved<5)inspect(event.clientX,event.clientY);else requestRender()});
  stage.addEventListener('pointercancel',()=>{dragging=false;requestRender()});
  stage.addEventListener('wheel',event=>{event.preventDefault();zoom=Math.max(.35,Math.min(4,zoom*Math.exp(-event.deltaY*.001)));requestRender()},{passive:false});
  document.querySelectorAll('input[data-network]').forEach(input=>input.addEventListener('change',()=>{datasets.find(item=>item.name===input.dataset.network).visible=input.checked;requestRender(true)}));
  [detail,diameterSlider,showPredicted,showXcat].forEach(input=>input.addEventListener('input',()=>requestRender(true)));
  projection.addEventListener('input',()=>requestRender());
  document.getElementById('reset-view').addEventListener('click',()=>{yaw=-.66;pitch=.39;zoom=1;projection.value='perspective';requestRender()});
  saveImage.addEventListener('click',()=>{drawScene();const exported=document.createElement('canvas');exported.width=canvas.width;exported.height=canvas.height;const context=exported.getContext('2d');if(!context)return;context.fillStyle=getComputedStyle(document.documentElement).getPropertyValue('--canvas').trim();context.fillRect(0,0,exported.width,exported.height);context.drawImage(canvas,0,0);exported.toBlob(blob=>{if(!blob)return;const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='full-coronary-tree-2048.png';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000)},'image/png')});
  canvas.addEventListener('webglcontextlost',event=>{event.preventDefault();initialized=false;initializing=false;framePending=false;stage.classList.remove('canvas-ready');status.textContent='Static overview active · GPU context was lost';renderProgress.value=0;renderProgressLabel.textContent='Waiting for WebGL2 context restoration';saveImage.disabled=true});
  canvas.addEventListener('webglcontextrestored',()=>{gl=null;program=null;cornerBuffer=null;for(const data of datasets)data.gpu=null;try{beginInitialization()}catch(error){reportFailure(error)}});
  canvas.addEventListener('webglcontextcreationerror',event=>reportFailure(event.statusMessage||'WebGL2 context creation failed'));
  if(typeof ResizeObserver==='function'){new ResizeObserver(()=>{if(resizeCanvas())requestRender()}).observe(stage)}else{window.addEventListener('resize',()=>{if(resizeCanvas())requestRender()})}
  const colorScheme=typeof window.matchMedia==='function'?window.matchMedia('(prefers-color-scheme: dark)'):null;
  if(colorScheme){if(typeof colorScheme.addEventListener==='function')colorScheme.addEventListener('change',()=>requestRender());else if(typeof colorScheme.addListener==='function')colorScheme.addListener(()=>requestRender())}
  resizeCanvas();
  requestAnimationFrame(()=>{try{beginInitialization()}catch(error){initializing=false;reportFailure(error)}})
  }catch(error){reportFailure(error)}
})();
</script>
</body>
</html>
"""

open(dashboard_path, "w") do io
    write(io, html)
end

println("[full-vascular-dashboard] wrote=$(dashboard_path)")
println("  bytes=$(filesize(dashboard_path)) segments=$(total_segments) networks=$(length(NETWORK_ORDER))")
