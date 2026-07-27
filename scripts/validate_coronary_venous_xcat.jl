"""
Audit the fixed coronary venous surfaces in an XCAT heart NRB.

This script validates the input role and outlet relation from reproducible
geometry.  It deliberately does not infer great/middle/small cardiac-vein
names from the `cor_vein1/2` numbering.

Usage:
    julia --project=. scripts/validate_coronary_venous_xcat.jl \
        /path/to/vmale50_heart.nrb output_directory
"""

using Dates
using LinearAlgebra
using Printf
using SHA
using StaticArrays
using Statistics
using TOML
using VascularTreeSim

length(ARGS) == 2 || error(
    "usage: validate_coronary_venous_xcat.jl heart.nrb output_directory")
const NRB_PATH = abspath(ARGS[1])
const OUTPUT_DIR = abspath(ARGS[2])
const COORDINATE_SCALE = 0.1 # XCAT millimetres -> centimetres

isfile(NRB_PATH) || error("XCAT NRB not found: $(NRB_PATH)")
mkpath(OUTPUT_DIR)

file_sha256(path) = open(path, "r") do io
    bytes2hex(SHA.sha256(io))
end

function scaled_centerline(surface; axial_samples=192)
    raw = xcat_centerline_from_surface(
        surface; circumferential_samples=64, axial_samples=axial_samples)
    return (
        name=raw.name,
        centers=[COORDINATE_SCALE * point for point in raw.centers],
        radii=COORDINATE_SCALE .* raw.radii,
        object_code=surface.object_code,
    )
end

function sampled_surface(surface; n_u=72, n_v=56)
    points, _, _, _ = xcat_sample_surface(
        surface; n_u=n_u, n_v=n_v, orient_outward=false)
    return [COORDINATE_SCALE * point for point in points]
end

function polyline_length(points)
    length(points) < 2 && return 0.0
    return sum(norm(points[index + 1] - points[index])
               for index in 1:(length(points) - 1))
end

nearest_cloud_distance(point, cloud) = minimum(norm(point - other)
                                                for other in cloud)
function polyline_cloud_distance(line, cloud)
    best = Inf
    best_line = 0
    best_cloud = 0
    for (line_index, point) in enumerate(line)
        for (cloud_index, other) in enumerate(cloud)
            distance = norm(point - other)
            distance < best || continue
            best = distance
            best_line = line_index
            best_cloud = cloud_index
        end
    end
    return (distance_cm=best, line_index=best_line, cloud_index=best_cloud)
end

function polyline_pair_distance(first_line, second_line)
    best = Inf
    first_index = 0
    second_index = 0
    for (i, first_point) in enumerate(first_line)
        for (j, second_point) in enumerate(second_line)
            distance = norm(first_point - second_point)
            distance < best || continue
            best = distance
            first_index = i
            second_index = j
        end
    end
    return (distance_cm=best, first_index=first_index,
            second_index=second_index)
end

function viewer_array(values)
    return "[" * join((@sprintf("%.5f", value) for value in values), ",") * "]"
end

function point_trace(name, points, color; size=1.5, opacity=0.12)
    x = viewer_array(point[1] for point in points)
    y = viewer_array(point[2] for point in points)
    z = viewer_array(point[3] for point in points)
    return """{
      type: "scatter3d", mode: "markers", name: "$(name)",
      x: $(x), y: $(y), z: $(z),
      marker: {size: $(size), color: "$(color)", opacity: $(opacity)},
      hoverinfo: "name"
    }"""
end

function line_trace(name, points, color; width=5)
    x = viewer_array(point[1] for point in points)
    y = viewer_array(point[2] for point in points)
    z = viewer_array(point[3] for point in points)
    return """{
      type: "scatter3d", mode: "lines+markers", name: "$(name)",
      x: $(x), y: $(y), z: $(z),
      line: {width: $(width), color: "$(color)"},
      marker: {size: 2.2, color: "$(color)"}, hoverinfo: "name"
    }"""
end

surfaces = parse_xcat_nrb(NRB_PATH)
objects = xcat_object_dict(surfaces)
vessel_names = [
    "dias_lad1", "dias_lad2", "dias_lad3", "dias_lcx",
    "dias_rca1", "dias_rca2", "dias_cor_vein1", "dias_cor_vein2",
]
reference_names = ["dias_ra", "dias_aorta", "dias_lv_0", "dias_rv"]
required = vcat(vessel_names, reference_names, ["dias_pericardium"])
missing = filter(name -> !haskey(objects, name), required)
isempty(missing) || error("missing required XCAT surfaces: $(join(missing, ", "))")

centerlines = Dict(name => scaled_centerline(objects[name])
                   for name in vessel_names)
surface_clouds = Dict(
    name => sampled_surface(objects[name]) for name in reference_names)
pericardium = sampled_surface(
    objects["dias_pericardium"]; n_u=80, n_v=64)

metrics = Dict{String, Any}()
open(joinpath(OUTPUT_DIR, "fixed_centerline_metrics.csv"), "w") do io
    println(io, "surface,object_code,point_count,length_mm,min_diameter_mm," *
                "median_diameter_mm,max_diameter_mm,start_x_cm,start_y_cm," *
                "start_z_cm,end_x_cm,end_y_cm,end_z_cm,start_to_ra_mm," *
                "end_to_ra_mm,min_to_ra_mm,start_to_aorta_mm,end_to_aorta_mm," *
                "min_to_aorta_mm")
    for name in vessel_names
        line = centerlines[name]
        radii = line.radii
        start_point = first(line.centers)
        end_point = last(line.centers)
        ra = surface_clouds["dias_ra"]
        aorta = surface_clouds["dias_aorta"]
        start_to_ra = nearest_cloud_distance(start_point, ra)
        end_to_ra = nearest_cloud_distance(end_point, ra)
        line_to_ra = polyline_cloud_distance(line.centers, ra)
        start_to_aorta = nearest_cloud_distance(start_point, aorta)
        end_to_aorta = nearest_cloud_distance(end_point, aorta)
        line_to_aorta = polyline_cloud_distance(line.centers, aorta)
        metrics[name] = (
            length_cm=polyline_length(line.centers),
            min_radius_cm=minimum(radii),
            median_radius_cm=median(radii),
            max_radius_cm=maximum(radii),
            start_to_ra_cm=start_to_ra,
            end_to_ra_cm=end_to_ra,
            min_to_ra_cm=line_to_ra.distance_cm,
            start_to_aorta_cm=start_to_aorta,
            end_to_aorta_cm=end_to_aorta,
            min_to_aorta_cm=line_to_aorta.distance_cm,
        )
        values = (
            name, join(line.object_code, ":"), length(line.centers),
            10 * metrics[name].length_cm,
            20 * metrics[name].min_radius_cm,
            20 * metrics[name].median_radius_cm,
            20 * metrics[name].max_radius_cm,
            start_point..., end_point...,
            10 * start_to_ra, 10 * end_to_ra, 10 * line_to_ra.distance_cm,
            10 * start_to_aorta, 10 * end_to_aorta,
            10 * line_to_aorta.distance_cm,
        )
        println(io, join(values, ','))
    end
end

pairwise = Dict{Tuple{String, String}, Any}()
open(joinpath(OUTPUT_DIR, "fixed_centerline_pairwise_distances.csv"), "w") do io
    println(io, "first_surface,second_surface,minimum_centerline_distance_mm," *
                "first_index,second_index")
    for first_index in 1:(length(vessel_names) - 1)
        for second_index in (first_index + 1):length(vessel_names)
            first_name = vessel_names[first_index]
            second_name = vessel_names[second_index]
            relation = polyline_pair_distance(
                centerlines[first_name].centers,
                centerlines[second_name].centers)
            pairwise[(first_name, second_name)] = relation
            println(io, join((first_name, second_name,
                10 * relation.distance_cm, relation.first_index,
                relation.second_index), ','))
        end
    end
end

vein_names = ["dias_cor_vein1", "dias_cor_vein2"]
all_tubes_valid = all(vein_names) do name
    line = centerlines[name]
    metric = metrics[name]
    length(line.centers) >= 16 && metric.length_cm > 0.0 &&
        all(isfinite, line.radii) && all(>(0.0), line.radii)
end

evidence = Dict{String, Any}(
    "schema_version" => 1,
    "created_at" => string(Dates.now()),
    "nrb_path" => NRB_PATH,
    "nrb_sha256" => file_sha256(NRB_PATH),
    "cardiac_phase" => "diastolic",
    "coordinate_scale" => COORDINATE_SCALE,
    "validated_input_role" => all_tubes_valid ?
        "fixed_coronary_venous_surfaces" : "invalid",
    "accepted_network_names" => vein_names,
    "physiological_flow_orientation" => "toward_central_outlet",
    "exact_anatomical_subtype_names_assigned" => false,
    "subtype_name_limitation" =>
        "cor_vein numbering alone does not identify great/middle/small cardiac veins",
    "metrics_csv" => "fixed_centerline_metrics.csv",
    "pairwise_csv" => "fixed_centerline_pairwise_distances.csv",
    "viewer_html" => "venous_xcat_validation.html",
)
for name in vein_names
    metric = metrics[name]
    evidence[name] = Dict(
        "length_mm" => 10 * metric.length_cm,
        "min_diameter_mm" => 20 * metric.min_radius_cm,
        "median_diameter_mm" => 20 * metric.median_radius_cm,
        "max_diameter_mm" => 20 * metric.max_radius_cm,
        "start_to_ra_mm" => 10 * metric.start_to_ra_cm,
        "end_to_ra_mm" => 10 * metric.end_to_ra_cm,
        "minimum_to_ra_mm" => 10 * metric.min_to_ra_cm,
    )
end
vein_pair = pairwise[(vein_names[1], vein_names[2])]
evidence["vein_pair_minimum_centerline_distance_mm"] =
    10 * vein_pair.distance_cm
open(joinpath(OUTPUT_DIR, "venous_validation_evidence.toml"), "w") do io
    TOML.print(io, evidence; sorted=true)
end

traces = String[]
push!(traces, point_trace("Pericardium", pericardium, "#b0bec5";
    size=1.0, opacity=0.05))
push!(traces, point_trace("Right atrium", surface_clouds["dias_ra"],
    "#ab47bc"; size=1.8, opacity=0.18))
push!(traces, point_trace("Aorta", surface_clouds["dias_aorta"],
    "#ef5350"; size=1.6, opacity=0.14))
push!(traces, point_trace("Left ventricle", surface_clouds["dias_lv_0"],
    "#78909c"; size=1.2, opacity=0.08))
push!(traces, point_trace("Right ventricle", surface_clouds["dias_rv"],
    "#90a4ae"; size=1.2, opacity=0.08))
colors = Dict(
    "dias_lad1" => "#d62728", "dias_lad2" => "#d62728",
    "dias_lad3" => "#d62728", "dias_lcx" => "#ff7f0e",
    "dias_rca1" => "#bcbd22", "dias_rca2" => "#bcbd22",
    "dias_cor_vein1" => "#1f77b4", "dias_cor_vein2" => "#17becf",
)
for name in vessel_names
    push!(traces, line_trace(name, centerlines[name].centers, colors[name];
        width=startswith(name, "dias_cor_vein") ? 7 : 4))
end
viewer_path = joinpath(OUTPUT_DIR, "venous_xcat_validation.html")
open(viewer_path, "w") do io
    write(io, """<!doctype html>
<html><head><meta charset="utf-8"><title>XCAT coronary venous validation</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
html,body,#plot{margin:0;width:100%;height:100%;background:#0b1020;color:#eef2ff}
#note{position:fixed;z-index:3;left:12px;top:12px;padding:10px 12px;
background:rgba(3,7,18,.82);border:1px solid #334155;border-radius:6px;
font:13px/1.4 system-ui,sans-serif;max-width:390px}
</style></head><body><div id="plot"></div>
<div id="note"><b>Diastolic XCAT coronary input audit</b><br>
Blue/cyan: supplied <code>cor_vein1/2</code>; red/orange/yellow: coronary
arteries; purple: right atrium. This validates the fixed venous input role and
outlet relation, not exact great/middle/small-vein subtype names.</div>
<script>const traces=[$(join(traces, ",\n"))];
Plotly.newPlot("plot",traces,{paper_bgcolor:"#0b1020",plot_bgcolor:"#0b1020",
margin:{l:0,r:0,t:0,b:0},scene:{bgcolor:"#0b1020",aspectmode:"data",
xaxis:{title:"x (cm)",color:"#cbd5e1"},yaxis:{title:"y (cm)",color:"#cbd5e1"},
zaxis:{title:"z (cm)",color:"#cbd5e1"}},legend:{font:{color:"#e2e8f0"},
bgcolor:"rgba(3,7,18,.72)"}},{responsive:true,displaylogo:false});</script>
</body></html>""")
end

observed_hash = evidence["nrb_sha256"]
println("[venous-validation] nrb_sha256=$(observed_hash)")
for name in vein_names
    metric = metrics[name]
    println("[venous-validation] $(name) length_mm=" *
        "$(round(10 * metric.length_cm; digits=3)) " *
        "diameter_mm=$(round(20 * metric.min_radius_cm; digits=3)):" *
        "$(round(20 * metric.max_radius_cm; digits=3)) " *
        "endpoint_to_ra_mm=$(round(10 * metric.start_to_ra_cm; digits=3))/" *
        "$(round(10 * metric.end_to_ra_cm; digits=3)) " *
        "minimum_to_ra_mm=$(round(10 * metric.min_to_ra_cm; digits=3))")
end
println("[venous-validation] pair_minimum_distance_mm=" *
    "$(round(10 * vein_pair.distance_cm; digits=3))")
println("[venous-validation] evidence=" *
    joinpath(OUTPUT_DIR, "venous_validation_evidence.toml"))
println("[venous-validation] viewer=$(viewer_path)")
