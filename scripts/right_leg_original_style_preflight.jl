include(joinpath(@__DIR__, "..", "examples", "right_leg_xcat_50um_gpu.jl"))

using Dates
using Printf
using StaticArrays

function _env_float(name::AbstractString, default)
    return parse(Float64, get(ENV, name, string(default)))
end

function _env_int(name::AbstractString, default)
    return parse(Int, get(ENV, name, string(default)))
end

function _bytes_available(path::AbstractString)
    out = read(`df -B1 $path`, String)
    rows = split(strip(out), '\n')
    length(rows) >= 2 || return 0
    cols = split(rows[end])
    length(cols) >= 4 || return 0
    return parse(Int, cols[4])
end

function _human_bytes(bytes::Real)
    value = Float64(bytes)
    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    idx = 1
    while value >= 1024.0 && idx < length(units)
        value /= 1024.0
        idx += 1
    end
    return @sprintf("%.2f %s", value, units[idx])
end

function main()
    work_root = get(ENV, "VTS_WORK_ROOT",
        "/media/molloi-lab/2TB4/Artin/right_leg_grounded_full_8um_$(Dates.format(Dates.today(), "yyyymmdd"))")
    input_root = get(ENV, "VTS_INPUT_ROOT",
        "/media/molloi-lab/2TB4/Artin/right_leg_corrected_50um_full_20260615_1453/input/both_legs_xcat_input")
    nrb_path = get(ENV, "VTS_XCAT_NRB_PATH", joinpath(input_root, "both_legs_1.nrb"))
    output_root = joinpath(work_root, "output")
    terminal_um = _env_float("VTS_TERMINAL_UM", 8.0)
    explicit_terminal_um = _env_float("VTS_EXPLICIT_TERMINAL_UM", 8.0 * cbrt(16.0))
    distal_gamma = _env_float("VTS_DISTAL_MURRAY_GAMMA", 3.0)
    proximal_gamma = _env_float("VTS_PROXIMAL_MURRAY_GAMMA", 2.0)
    transition_um = _env_float("VTS_MURRAY_TRANSITION_UM", RIGHT_LEG_50UM_MURRAY_TRANSITION_UM)
    subdivision_ld_ratio_spec = get(ENV, "VTS_SUBDIVISION_LD_RATIO", string(RIGHT_LEG_50UM_SUBDIVISION_LD_RATIO))
    target_arg = get(ENV, "VTS_TARGET_BRANCHES", "20000000")
    target_mode = get(ENV, "VTS_TARGET_BRANCH_COUNT_MODE", "final_subdivision")
    growth_p95_benchmark = lowercase(strip(get(ENV, "VTS_GROWTH_P95_BENCHMARK", "centered_cube")))
    growth_p95_benchmark in ("equal_sphere", "centered_cube") ||
        error("VTS_GROWTH_P95_BENCHMARK must be equal_sphere or centered_cube")
    arterial_scaffold_mode = lowercase(strip(get(ENV, "VTS_ARTERIAL_SCAFFOLD_MODE", RIGHT_LEG_50UM_ARTERIAL_SCAFFOLD_MODE)))
    arterial_scaffold_mode in ("connected", "independent") ||
        error("VTS_ARTERIAL_SCAFFOLD_MODE must be `connected` or `independent`, got `$arterial_scaffold_mode`")
    arterial_scaffold_max_connector_cm = _env_float("VTS_ARTERIAL_SCAFFOLD_MAX_CONNECTOR_CM",
        RIGHT_LEG_50UM_ARTERIAL_SCAFFOLD_MAX_CONNECTOR_CM)
    arterial_scaffold_max_connector_cm >= 0.0 ||
        error("VTS_ARTERIAL_SCAFFOLD_MAX_CONNECTOR_CM must be nonnegative")
    require_single_arterial_component = parse_bool_arg(get(ENV, "VTS_REQUIRE_SINGLE_ARTERIAL_COMPONENT",
        string(RIGHT_LEG_50UM_REQUIRE_SINGLE_ARTERIAL_COMPONENT)))
    export_full_arterial_csv = parse_bool_arg(get(ENV, "VTS_EXPORT_FULL_ARTERIAL_CSV", "true"))
    export_full_geometry_csv = parse_bool_arg(get(ENV, "VTS_EXPORT_FULL_GEOMETRY_CSV", "false"))
    min_streamed_final_leaf_fraction = _env_float("VTS_MIN_STREAMED_FINAL_LEAF_FRACTION",
        RIGHT_LEG_50UM_MIN_STREAMED_FINAL_LEAF_FRACTION)
    0.0 <= min_streamed_final_leaf_fraction <= 1.0 ||
        error("VTS_MIN_STREAMED_FINAL_LEAF_FRACTION must be in [0, 1]")
    emit_hemodynamic_csv = parse_bool_arg(get(ENV, "VTS_WRITE_HEMODYNAMIC_CSV", "true"))
    emit_terminal_bed_csv = parse_bool_arg(get(ENV, "VTS_WRITE_TERMINAL_BED_CSV", "false"))
    emit_topology_audit_csv = parse_bool_arg(get(ENV, "VTS_WRITE_TOPOLOGY_AUDIT_CSV", "true"))
    emit_terminal_path_audit_csv = parse_bool_arg(get(ENV, "VTS_WRITE_TERMINAL_PATH_AUDIT_CSV", "true"))
    emit_root_territory_audit_csv = parse_bool_arg(get(ENV, "VTS_WRITE_ROOT_TERRITORY_AUDIT_CSV", "true"))
    emit_diameter_order_audit_csv = parse_bool_arg(get(ENV, "VTS_WRITE_DIAMETER_ORDER_AUDIT_CSV", "true"))
    nrb_voxel_spacing_cm = _env_float("VTS_NRB_DOMAIN_VOXEL_SPACING_CM", RIGHT_LEG_50UM_NRB_DOMAIN_VOXEL_SPACING_CM)
    nrb_domain_samples = parse_pair_arg(get(ENV, "VTS_NRB_DOMAIN_SAMPLES",
        "$(RIGHT_LEG_50UM_NRB_DOMAIN_SAMPLES[1]),$(RIGHT_LEG_50UM_NRB_DOMAIN_SAMPLES[2])"))
    route_dilation_voxels = _env_int("VTS_ROUTE_DILATION_VOXELS", RIGHT_LEG_50UM_ROUTE_DILATION_VOXELS)
    growth_artery_seeds = _env_int("VTS_GROWTH_ARTERY_SEEDS", RIGHT_LEG_50UM_GROWTH_ARTERY_SEEDS)
    growth_artery_min_length_cm = _env_float("VTS_GROWTH_ARTERY_MIN_LENGTH_CM", 3.0)
    fixed_artery_min_length_cm = _env_float("VTS_FIXED_ARTERY_MIN_LENGTH_CM", RIGHT_LEG_50UM_FIXED_ARTERY_MIN_LENGTH_CM)

    final_terminal_cm = terminal_um / 1e4
    explicit_terminal_cm = explicit_terminal_um / 1e4
    growth_terminal_cm = final_terminal_cm < explicit_terminal_cm ? explicit_terminal_cm : final_terminal_cm
    transition_cm = transition_um / 1e4
    subdivision_factor = subdivision_leaf_factor(growth_terminal_cm, final_terminal_cm; gamma=distal_gamma)

    println("[preflight] parsing NRB: $nrb_path")
    surfaces = parse_xcat_grouped_nrb(nrb_path)
    soft_surfaces = right_leg_nrb_soft_surfaces(surfaces)
    route_domain = build_multipatch_voxel_domain_floodfill(soft_surfaces;
        coordinate_scale=RIGHT_LEG_50UM_NRB_COORDINATE_SCALE,
        voxel_spacing_cm=nrb_voxel_spacing_cm,
        outer_samples=nrb_domain_samples,
        dilation_radius=1)
    route_mask = copy(route_domain.mask)
    if route_dilation_voxels > 0
        route_mask = dilate_mask_box(route_mask, route_dilation_voxels)
    end

    artery_paths_all = nrb_group_seed_paths_from_surfaces(surfaces, "arteries_rleg";
        coordinate_scale=RIGHT_LEG_50UM_NRB_COORDINATE_SCALE)
    artery_paths_near = clip_paths_to_mask_proximity(artery_paths_all, route_mask,
        route_domain.origin_cm, route_domain.spacing_cm;
        max_distance_cm=MAX_FIXED_VESSEL_DISTANCE_TO_MUSCLE_CM)
    oriented_paths = [orient_right_leg_root_path(path) for path in artery_paths_near]
    fixed_artery_paths, _ = select_vessel_paths(oriented_paths;
        max_paths=0,
        min_length_cm=fixed_artery_min_length_cm,
        score=:length_mean_diameter,
        role="fixed_artery")
    growth_paths, _ = select_vessel_paths(fixed_artery_paths;
        max_paths=growth_artery_seeds,
        min_length_cm=growth_artery_min_length_cm,
        score=:length_mean_diameter,
        role="growth_artery")
    isempty(growth_paths) && error("No growth artery seeds selected")

    root_diameters = [proximal_root_diameter_cm(path) for path in growth_paths]
    names = ["seed$(i)" for i in eachindex(root_diameters)]
    capacity_root_diameters = root_diameters
    capacity_names = names
    scaffold_connector_count = 0
    scaffold_max_gap_cm = nothing
    if arterial_scaffold_mode == "connected"
        scaffold_tree, _, scaffold_connector_audit =
            make_connected_raw_seed_tree("PreflightArterialScaffold", growth_paths;
                terminal_diameter_cm=growth_terminal_cm,
                max_connector_cm=arterial_scaffold_max_connector_cm)
        capacity_root_diameters = [scaffold_tree.root_diameter_cm]
        capacity_names = ["connected_scaffold"]
        scaffold_connector_count = length(scaffold_connector_audit)
        scaffold_max_gap_cm = isempty(scaffold_connector_audit) ? nothing :
            maximum(row.gap_cm for row in scaffold_connector_audit)
    end
    target_branches, requested_target_count = resolve_growth_target_branches(
        target_arg,
        target_mode,
        subdivision_factor,
        capacity_root_diameters,
        growth_terminal_cm,
        distal_gamma,
        proximal_gamma,
        transition_cm)
    capacity_caps = root_capacity_branch_caps(
        capacity_names,
        capacity_root_diameters,
        growth_terminal_cm,
        target_branches,
        distal_gamma,
        proximal_gamma,
        transition_cm)
    total_capacity = sum(values(capacity_caps))
    projected_final_leaves = target_branches * subdivision_factor
    supply_radius_terminal_count = target_mode == "final_subdivision" ?
        projected_final_leaves : target_branches
    target_volume_cm3 = domain_volume_cm3(route_domain)
    effective_supply_radius_cm, effective_supply_radius_basis =
        resolve_effective_supply_radius(get(ENV, "VTS_EFFECTIVE_SUPPLY_RADIUS_CM", RIGHT_LEG_50UM_EFFECTIVE_SUPPLY_RADIUS_CM),
            target_volume_cm3,
            supply_radius_terminal_count;
            count_basis=target_mode == "final_subdivision" ?
                "projected final terminal count" : "routed growth terminal count")
    growth_supply_radius_cm = target_mode == "final_subdivision" && subdivision_factor > 1 ?
        effective_supply_radius_cm * cbrt(Float64(subdivision_factor)) :
        effective_supply_radius_cm
    growth_supply_radius_basis = target_mode == "final_subdivision" && subdivision_factor > 1 ?
        "final-geometry supply radius x cube root of subdivision leaf factor ($(subdivision_factor))" :
        effective_supply_radius_basis
    if growth_p95_benchmark == "centered_cube"
        growth_p95_acceptance_cm = centered_cube_p95_radius_cm(target_volume_cm3, target_branches)
        growth_p95_acceptance_basis =
            "exact centered equal-volume cube p95 for $(target_branches) routed beds"
    else
        growth_p95_acceptance_cm = growth_supply_radius_cm
        growth_p95_acceptance_basis = "routed equal-volume sphere radius"
    end
    subdivision_ld_ratio, subdivision_ld_ratio_source = resolve_subdivision_ld_ratio(
        subdivision_ld_ratio_spec,
        growth_terminal_cm,
        final_terminal_cm,
        distal_gamma,
        effective_supply_radius_cm,
        subdivision_factor)
    coverage_count_override = strip(get(ENV, "VTS_COVERAGE_SAMPLE_COUNT",
        get(ENV, "VTS_COVERAGE_COUNT", "")))
    coverage_count_basis = ""
    if isempty(coverage_count_override)
        coverage_count = ceil(Int, supply_radius_terminal_count *
            _env_float("VTS_COVERAGE_MULTIPLIER", RIGHT_LEG_50UM_COVERAGE_MULTIPLIER))
        coverage_count_basis = "supply-radius terminal count x coverage multiplier"
    else
        coverage_count = parse(Int, coverage_count_override)
        coverage_count > 0 || error("VTS_COVERAGE_SAMPLE_COUNT must be positive")
        coverage_count_basis = "explicit VTS_COVERAGE_SAMPLE_COUNT; supply radius still uses $(supply_radius_terminal_count) terminals"
    end

    # Conservative geometry/output estimates, calibrated from the previous
    # original-style run: 75.1M exported segments occupied about 66GB and ran
    # in about 1.17 hours. Full binary subdivision would be about
    # 2 * subdivision_factor segments per explicit CCO terminal.
    estimated_segments = target_branches * max(1, 2 * subdivision_factor - 1)
    bytes_per_segment =
        (export_full_arterial_csv ? 253.0 : 0.0) +
        (export_full_geometry_csv ? 253.0 : 0.0) +
        (emit_hemodynamic_csv ? 372.0 : 0.0) +
        (emit_terminal_bed_csv ? 136.0 : 0.0) +
        (emit_topology_audit_csv ? 215.0 : 0.0) +
        (emit_terminal_path_audit_csv ? 20.0 : 0.0) +
        (emit_root_territory_audit_csv ? 5.0 : 0.0) +
        (emit_diameter_order_audit_csv ? 5.0 : 0.0)
    bytes_per_segment <= 0.0 && (bytes_per_segment = 10.0)
    seconds_per_million_segments = 56.0
    estimated_bytes = estimated_segments * bytes_per_segment
    estimated_hours = estimated_segments / 1.0e6 * seconds_per_million_segments / 3600.0
    explicit_final_scale_growth = subdivision_factor == 1 && target_branches >= 1_000_000
    available_bytes = isdir(output_root) ? _bytes_available(output_root) : _bytes_available(work_root)

    println("work_root=$work_root")
    println("output_root=$output_root")
    println("available=$( _human_bytes(available_bytes) )")
    println("target_arg=$target_arg")
    println("target_mode=$target_mode")
    println("requested_target_count=$(requested_target_count === nothing ? "auto" : string(requested_target_count))")
    println("growth_seed_count=$(length(growth_paths))")
    println("arterial_scaffold_mode=$arterial_scaffold_mode")
    println("arterial_scaffold_max_connector_cm=$arterial_scaffold_max_connector_cm")
    println("arterial_scaffold_connector_count=$scaffold_connector_count")
    println("arterial_scaffold_max_gap_mm=" *
        (scaffold_max_gap_cm === nothing ? "none" : string(round(scaffold_max_gap_cm * 10; digits=3))))
    println("require_single_arterial_component=$require_single_arterial_component")
    println("capacity_root_count=$(length(capacity_root_diameters))")
    println("growth_terminal_um=$(round(growth_terminal_cm * 1e4; digits=3))")
    println("final_terminal_um=$(round(final_terminal_cm * 1e4; digits=3))")
    println("distal_gamma=$distal_gamma")
    println("proximal_gamma=$proximal_gamma")
    println("transition_um=$transition_um")
    println("subdivision_factor=$subdivision_factor")
    println("subdivision_ld_ratio=$subdivision_ld_ratio")
    println("subdivision_ld_ratio_source=$subdivision_ld_ratio_source")
    println("target_growth_branches=$target_branches")
    println("total_root_capacity=$total_capacity")
    println("projected_final_leaves=$projected_final_leaves")
    println("supply_radius_terminal_count=$supply_radius_terminal_count")
    println("coverage_count=$coverage_count")
    println("coverage_count_basis=$coverage_count_basis")
    println("final_geometry_supply_radius_mm=$(round(effective_supply_radius_cm * 10; digits=3))")
    println("final_geometry_supply_radius_basis=$effective_supply_radius_basis")
    println("growth_supply_radius_mm=$(round(growth_supply_radius_cm * 10; digits=3))")
    println("growth_supply_radius_basis=$growth_supply_radius_basis")
    println("growth_p95_acceptance_mm=$(round(growth_p95_acceptance_cm * 10; digits=3))")
    println("growth_p95_acceptance_basis=$growth_p95_acceptance_basis")
    println("estimated_explicit_segments=$estimated_segments")
    println("export_full_arterial_csv=$export_full_arterial_csv")
    println("export_full_geometry_csv=$export_full_geometry_csv")
    println("min_streamed_final_leaf_fraction=$min_streamed_final_leaf_fraction")
    println("write_hemodynamic_csv=$emit_hemodynamic_csv")
    println("write_terminal_bed_csv=$emit_terminal_bed_csv")
    println("write_topology_audit_csv=$emit_topology_audit_csv")
    println("write_terminal_path_audit_csv=$emit_terminal_path_audit_csv")
    println("write_root_territory_audit_csv=$emit_root_territory_audit_csv")
    println("write_diameter_order_audit_csv=$emit_diameter_order_audit_csv")
    println("estimated_output_size=$( _human_bytes(estimated_bytes) )")
    println("estimated_runtime_hours=$(round(estimated_hours; digits=2))")
    if explicit_final_scale_growth
        println("runtime_warning=explicit_final_scale_growth_routes_$(target_branches)_targets; export-size estimate above does not include the full graph-routing loop and may be far too optimistic")
    end
    println("largest_roots_mm=" * join(round.(root_diameters[1:min(end, 10)] .* 10; digits=3), ","))
    println("capacity_roots_mm=" * join(round.(capacity_root_diameters .* 10; digits=3), ","))
    if estimated_bytes > 0.8 * available_bytes
        println("disk_status=NOT_ENOUGH_LOCAL_SPACE")
    else
        println("disk_status=space_ok")
    end
end

main()
