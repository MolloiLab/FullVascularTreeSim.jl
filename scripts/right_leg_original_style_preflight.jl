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

function _existing_disk_probe(path::AbstractString)
    candidate = abspath(path)
    while !ispath(candidate)
        parent = dirname(candidate)
        parent == candidate && return candidate
        candidate = parent
    end
    return candidate
end

function main()
    work_root = get(ENV, "VTS_WORK_ROOT",
        "/media/molloi-lab/2TB4/Artin/right_leg_grounded_full_8um_$(Dates.format(Dates.today(), "yyyymmdd"))")
    input_root = get(ENV, "VTS_INPUT_ROOT",
        "/media/molloi-lab/2TB4/Artin/right_leg_corrected_50um_full_20260615_1453/input/both_legs_xcat_input")
    nrb_path = get(ENV, "VTS_XCAT_NRB_PATH", joinpath(input_root, "both_legs_1.nrb"))
    output_root = joinpath(work_root, "output")
    terminal_um = _env_float("VTS_TERMINAL_UM", 8.0)
    explicit_terminal_um = _env_float(
        "VTS_EXPLICIT_TERMINAL_UM", RIGHT_LEG_50UM_EXPLICIT_TERMINAL_UM)
    construction_quota = _env_int(
        "VTS_CONSTRUCTION_QUOTA", RIGHT_LEG_50UM_CONSTRUCTION_QUOTA)
    distal_gamma = _env_float("VTS_DISTAL_MURRAY_GAMMA", 3.0)
    proximal_gamma = _env_float("VTS_PROXIMAL_MURRAY_GAMMA", 2.0)
    transition_um = _env_float("VTS_MURRAY_TRANSITION_UM", RIGHT_LEG_50UM_MURRAY_TRANSITION_UM)
    subdivision_ld_ratio_spec = get(ENV, "VTS_SUBDIVISION_LD_RATIO", string(RIGHT_LEG_50UM_SUBDIVISION_LD_RATIO))
    target_arg = get(ENV, "VTS_TARGET_BRANCHES", "20000000")
    minimum_routed_branches = _env_int("VTS_MIN_ROUTED_BRANCHES", 0)
    minimum_routed_branches >= 0 ||
        error("VTS_MIN_ROUTED_BRANCHES must be nonnegative")
    target_mode = get(ENV, "VTS_TARGET_BRANCH_COUNT_MODE", "final_subdivision")
    target_roi_bounds_cm = parse_optional_bounds_cm(
        get(ENV, "VTS_TARGET_ROI_BOUNDS_CM", ""))
    subdivision_mode = lowercase(strip(get(ENV, "VTS_SUBDIVISION_MODE",
        RIGHT_LEG_50UM_SUBDIVISION_MODE)))
    subdivision_mode in ("symmetric", "demand_conditioned") ||
        error("VTS_SUBDIVISION_MODE must be symmetric or demand_conditioned")
    target_sampling_method = target_sampling_method_from_env()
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
    stream_subdivision_export = parse_bool_arg(get(ENV, "VTS_STREAM_SUBDIVISION_EXPORT", "true"))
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
    terminal_path_max_rows_arg = lowercase(strip(get(
        ENV, "VTS_TERMINAL_PATH_AUDIT_MAX_ROWS", "1000000")))
    terminal_path_max_rows = terminal_path_max_rows_arg in
        ("none", "nothing", "inf", "infinite", "unbounded", "all", "0") ?
        nothing : parse(Int, terminal_path_max_rows_arg)
    terminal_path_max_rows === nothing || terminal_path_max_rows > 0 ||
        error("VTS_TERMINAL_PATH_AUDIT_MAX_ROWS must be positive or unbounded")
    checkpoint_keep = _env_int("VTS_CHECKPOINT_KEEP", 3)
    checkpoint_keep >= 1 || error("VTS_CHECKPOINT_KEEP must be positive")
    stream_chunk_rows = _env_int("VTS_STREAM_SUBDIVISION_CHUNK_ROWS", 1_000_000)
    stream_chunk_rows >= 0 || error("VTS_STREAM_SUBDIVISION_CHUNK_ROWS must be nonnegative")
    final_audit_max_primitive_mm = _env_float("VTS_FINAL_AUDIT_MAX_PRIMITIVE_MM", 1.0)
    final_audit_max_primitive_mm > 0.0 ||
        error("VTS_FINAL_AUDIT_MAX_PRIMITIVE_MM must be positive")
    disk_safety_factor = _env_float("VTS_PREFLIGHT_DISK_SAFETY_FACTOR", 1.2)
    disk_safety_factor >= 1.0 ||
        error("VTS_PREFLIGHT_DISK_SAFETY_FACTOR must be at least 1")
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
    subdivision_factor = subdivision_mode == "demand_conditioned" ?
        demand_conditioned_subdivision_capacity(
            growth_terminal_cm, final_terminal_cm;
            gamma=distal_gamma,
            proximal_gamma=proximal_gamma,
            transition_diameter_cm=transition_cm) :
        subdivision_leaf_factor(growth_terminal_cm, final_terminal_cm;
            gamma=distal_gamma)
    enforce_construction_quota(
        subdivision_factor, construction_quota;
        active=lowercase(strip(target_mode)) == "final_subdivision" &&
            subdivision_mode == "demand_conditioned")

    println("[preflight] parsing NRB: $nrb_path")
    surfaces = parse_xcat_grouped_nrb(nrb_path)
    soft_surfaces = right_leg_nrb_soft_surfaces(surfaces)
    route_domain = build_multipatch_voxel_domain_floodfill(soft_surfaces;
        coordinate_scale=RIGHT_LEG_50UM_NRB_COORDINATE_SCALE,
        voxel_spacing_cm=nrb_voxel_spacing_cm,
        outer_samples=nrb_domain_samples,
        dilation_radius=1)
    target_domain = crop_target_domain_to_bounds(route_domain, target_roi_bounds_cm)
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
        transition_cm;
        minimum_routed_branches=minimum_routed_branches)
    capacity_caps = root_capacity_branch_caps(
        capacity_names,
        capacity_root_diameters,
        growth_terminal_cm,
        target_branches,
        distal_gamma,
        proximal_gamma,
        transition_cm)
    total_capacity = sum(values(capacity_caps))
    projected_final_leaves = projected_final_terminal_count(
        target_branches, subdivision_factor, requested_target_count,
        target_mode, subdivision_mode)
    capacity_contract = validate_routed_capacity_contract(
        target_branches,
        total_capacity,
        projected_final_leaves,
        subdivision_factor;
        allow_capacity_limited_target=
            lowercase(strip(target_mode)) == "final_subdivision" &&
            subdivision_mode == "demand_conditioned" &&
            stream_subdivision_export)
    routed_branch_cap = capacity_contract.routed_branch_cap
    mean_final_leaves_per_routed_terminal =
        projected_final_leaves / target_branches
    supply_radius_terminal_count = target_mode == "final_subdivision" ?
        projected_final_leaves : target_branches
    target_volume_cm3 = domain_volume_cm3(target_domain)
    effective_supply_radius_cm, effective_supply_radius_basis =
        resolve_effective_supply_radius(get(ENV, "VTS_EFFECTIVE_SUPPLY_RADIUS_CM", RIGHT_LEG_50UM_EFFECTIVE_SUPPLY_RADIUS_CM),
            target_volume_cm3,
            supply_radius_terminal_count;
            count_basis=target_mode == "final_subdivision" ?
                "projected final terminal count" : "routed growth terminal count")
    growth_supply_radius_cm = target_mode == "final_subdivision" &&
            mean_final_leaves_per_routed_terminal > 1 ?
        effective_supply_radius_cm * cbrt(mean_final_leaves_per_routed_terminal) :
        effective_supply_radius_cm
    growth_supply_radius_basis = target_mode == "final_subdivision" &&
            mean_final_leaves_per_routed_terminal > 1 ?
        "final-geometry supply radius x cube root of mean final leaves per routed terminal ($(round(mean_final_leaves_per_routed_terminal; digits=6)))" :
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
        mean_final_leaves_per_routed_terminal)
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

    # Measured 2026-07-13 v26 ROI calibration. Its 85.015 cm^3 / 131,712-leaf
    # density matches the planned full run, so row counts can be extrapolated
    # by final leaves while compact artifacts scale by routed terminal count.
    calibration_final_leaves = 131_712
    calibration_routed_terminals = 8_232
    calibration_compact_segments = 73_759
    calibration_compact_arterial_rows = 72_522
    calibration_full_arterial_rows = 741_178
    calibration_full_arterial_bytes = 132_944_174
    calibration_hemodynamic_bytes = 6_333_291
    calibration_topology_bytes = 13_945_714
    calibration_terminal_path_rows = 8_259
    calibration_terminal_path_bytes = 1_288_615
    calibration_audit_primitives = 744_632
    calibration_elapsed_seconds = 113.0

    estimated_compact_segments = ceil(Int,
        routed_branch_cap * calibration_compact_segments /
            calibration_routed_terminals)
    estimated_compact_arterial_rows = ceil(Int,
        routed_branch_cap * calibration_compact_arterial_rows /
            calibration_routed_terminals)
    estimated_full_arterial_rows = ceil(Int,
        projected_final_leaves * calibration_full_arterial_rows /
            calibration_final_leaves)
    estimated_artifact_bytes = 180_000_000.0
    estimated_arterial_bytes = export_full_arterial_csv ?
        estimated_full_arterial_rows * calibration_full_arterial_bytes /
            calibration_full_arterial_rows : 0.0
    estimated_combined_bytes = export_full_geometry_csv ?
        253.0 * (estimated_compact_segments + 1_237) : 0.0
    estimated_hemodynamic_bytes = emit_hemodynamic_csv ?
        calibration_hemodynamic_bytes * routed_branch_cap /
            calibration_routed_terminals : 0.0
    estimated_topology_bytes = emit_topology_audit_csv ?
        calibration_topology_bytes * routed_branch_cap /
            calibration_routed_terminals : 0.0
    terminal_path_rows = terminal_path_max_rows === nothing ? routed_branch_cap :
        min(routed_branch_cap, terminal_path_max_rows)
    estimated_terminal_path_bytes = emit_terminal_path_audit_csv ?
        calibration_terminal_path_bytes * terminal_path_rows /
            calibration_terminal_path_rows : 0.0
    estimated_terminal_bed_bytes = emit_terminal_bed_csv ?
        136.0 * routed_branch_cap : 0.0
    estimated_small_audit_bytes =
        (emit_root_territory_audit_csv ? 5.0 * routed_branch_cap : 0.0) +
        (emit_diameter_order_audit_csv ? 5_000_000.0 : 0.0)
    estimated_output_bytes = estimated_artifact_bytes + estimated_arterial_bytes +
        estimated_combined_bytes + estimated_hemodynamic_bytes +
        estimated_topology_bytes + estimated_terminal_path_bytes +
        estimated_terminal_bed_bytes + estimated_small_audit_bytes

    # Checkpoints serialize the compact tree, not the streamed distal rows.
    # 512 B/compact segment is an intentionally conservative serialization
    # allowance for geometry, topology vectors, labels, and Julia containers.
    estimated_checkpoint_bytes = checkpoint_keep * 512.0 *
        estimated_compact_segments
    estimated_primitives_per_row = max(1.0,
        calibration_audit_primitives / calibration_full_arterial_rows /
            final_audit_max_primitive_mm)
    estimated_audit_primitives = export_full_arterial_csv ? ceil(Int,
        estimated_full_arterial_rows * estimated_primitives_per_row) : 0
    # Exact audit scratch: midpoint + half-vector (6 Float64) per primitive,
    # plus parent Int64, predicted UInt8, and child-count UInt32 per CSV row.
    estimated_final_audit_temp_bytes = export_full_arterial_csv ?
        48.0 * estimated_audit_primitives +
            13.0 * estimated_full_arterial_rows : 0.0
    estimated_stream_working_bytes = stream_chunk_rows == 0 ? 64_000_000.0 :
        512.0 * stream_chunk_rows
    estimated_peak_bytes = estimated_output_bytes + estimated_checkpoint_bytes +
        estimated_final_audit_temp_bytes + estimated_stream_working_bytes
    required_bytes = disk_safety_factor * estimated_peak_bytes

    # End-to-end linear extrapolation includes NRB parsing, growth,
    # subdivision, CSV export, and the exact audit. It is a planning estimate,
    # not a complexity bound; the preflight reports a 0.75x-1.75x interval.
    estimated_hours = calibration_elapsed_seconds * projected_final_leaves /
        calibration_final_leaves / 3600.0
    estimated_hours_low = 0.75 * estimated_hours
    estimated_hours_high = 1.75 * estimated_hours
    explicit_final_scale_growth = subdivision_factor == 1 && target_branches >= 1_000_000
    disk_probe = _existing_disk_probe(output_root)
    available_bytes = _bytes_available(disk_probe)

    println("work_root=$work_root")
    println("output_root=$output_root")
    println("disk_probe=$disk_probe")
    println("available=$( _human_bytes(available_bytes) )")
    println("target_arg=$target_arg")
    println("target_mode=$target_mode")
    println("target_sampling_method=$target_sampling_method")
    println("target_roi_bounds_cm=$(target_roi_bounds_cm === nothing ? "none" : string(target_roi_bounds_cm))")
    println("target_roi_voxels=$(count(target_domain.mask))")
    println("requested_target_count=$(requested_target_count === nothing ? "auto" : string(requested_target_count))")
    println("minimum_routed_branches=$minimum_routed_branches")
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
    println("construction_quota=$construction_quota")
    println("distal_gamma=$distal_gamma")
    println("proximal_gamma=$proximal_gamma")
    println("transition_um=$transition_um")
    println("subdivision_factor=$subdivision_factor")
    println("subdivision_mode=$subdivision_mode")
    println("subdivision_ld_ratio=$subdivision_ld_ratio")
    println("subdivision_ld_ratio_source=$subdivision_ld_ratio_source")
    println("target_growth_branches=$target_branches")
    println("total_root_capacity=$total_capacity")
    println("routed_branch_cap=$routed_branch_cap")
    println("capacity_limited_growth=$(capacity_contract.capacity_limited)")
    println("aggregate_final_capacity=$(capacity_contract.aggregate_final_capacity)")
    println("projected_final_leaves=$projected_final_leaves")
    println("mean_final_leaves_per_routed_terminal=$(round(mean_final_leaves_per_routed_terminal; digits=6))")
    println("supply_radius_terminal_count=$supply_radius_terminal_count")
    println("coverage_count=$coverage_count")
    println("coverage_count_basis=$coverage_count_basis")
    println("final_geometry_supply_radius_mm=$(round(effective_supply_radius_cm * 10; digits=3))")
    println("final_geometry_supply_radius_basis=$effective_supply_radius_basis")
    println("growth_supply_radius_mm=$(round(growth_supply_radius_cm * 10; digits=3))")
    println("growth_supply_radius_basis=$growth_supply_radius_basis")
    println("growth_p95_acceptance_mm=$(round(growth_p95_acceptance_cm * 10; digits=3))")
    println("growth_p95_acceptance_basis=$growth_p95_acceptance_basis")
    println("estimate_calibration=right_leg_roi_bcc_v26_20260713")
    println("estimated_compact_segments=$estimated_compact_segments")
    println("estimated_compact_arterial_rows=$estimated_compact_arterial_rows")
    println("estimated_full_arterial_rows=$estimated_full_arterial_rows")
    println("estimated_final_audit_primitives=$estimated_audit_primitives")
    println("final_audit_max_primitive_mm=$final_audit_max_primitive_mm")
    println("estimated_explicit_segments=$estimated_full_arterial_rows")
    println("export_full_arterial_csv=$export_full_arterial_csv")
    println("export_full_geometry_csv=$export_full_geometry_csv")
    println("min_streamed_final_leaf_fraction=$min_streamed_final_leaf_fraction")
    println("write_hemodynamic_csv=$emit_hemodynamic_csv")
    println("write_terminal_bed_csv=$emit_terminal_bed_csv")
    println("write_topology_audit_csv=$emit_topology_audit_csv")
    println("write_terminal_path_audit_csv=$emit_terminal_path_audit_csv")
    println("terminal_path_audit_max_rows=$(terminal_path_max_rows === nothing ? "unbounded" : terminal_path_max_rows)")
    println("write_root_territory_audit_csv=$emit_root_territory_audit_csv")
    println("write_diameter_order_audit_csv=$emit_diameter_order_audit_csv")
    println("checkpoint_keep=$checkpoint_keep")
    println("estimated_output_size=$( _human_bytes(estimated_output_bytes) )")
    println("estimated_checkpoint_reserve=$( _human_bytes(estimated_checkpoint_bytes) )")
    println("estimated_final_audit_temp=$( _human_bytes(estimated_final_audit_temp_bytes) )")
    println("estimated_stream_working_reserve=$( _human_bytes(estimated_stream_working_bytes) )")
    println("estimated_peak_before_safety=$( _human_bytes(estimated_peak_bytes) )")
    println("disk_safety_factor=$disk_safety_factor")
    println("required_with_safety=$( _human_bytes(required_bytes) )")
    println("estimated_runtime_hours=$(round(estimated_hours; digits=2))")
    println("estimated_runtime_range_hours=$(round(estimated_hours_low; digits=2))-$(round(estimated_hours_high; digits=2))")
    println("runtime_estimate_basis=v26 end-to-end linear scaling by final leaves; planning interval is not a guarantee")
    if explicit_final_scale_growth
        println("runtime_warning=explicit_final_scale_growth_routes_$(target_branches)_targets; export-size estimate above does not include the full graph-routing loop and may be far too optimistic")
    end
    println("largest_roots_mm=" * join(round.(root_diameters[1:min(end, 10)] .* 10; digits=3), ","))
    println("capacity_roots_mm=" * join(round.(capacity_root_diameters .* 10; digits=3), ","))
    if required_bytes > available_bytes
        println("disk_status=NOT_ENOUGH_LOCAL_SPACE")
        error("Serious-run preflight requires $(_human_bytes(required_bytes)) " *
              "on the output filesystem after its safety factor, but only " *
              "$(_human_bytes(available_bytes)) is available")
    elseif required_bytes > 0.9 * available_bytes
        println("disk_status=MARGINAL_SPACE_LESS_THAN_10_PERCENT_RESERVE")
    else
        println("disk_status=space_ok")
    end
end

main()
