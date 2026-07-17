include(joinpath(@__DIR__, "..", "examples", "right_leg_xcat_trial.jl"))

function _test_xcat_seed_path(label::AbstractString, coords, diameters_cm)
    points = [SVector{3, Float64}(p...) for p in coords]
    return XCATSeedPath(String(label), collect(eachindex(points)), points, Float64.(diameters_cm))
end

@testset "right-leg connected arterial scaffold" begin
    root = _test_xcat_seed_path("root_artery",
        [(0.0, 0.0, 2.0), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)],
        [0.50, 0.48, 0.45])
    side = _test_xcat_seed_path("side_branch",
        [(0.02, 0.0, 0.5), (0.50, 0.0, 0.5)],
        [0.20, 0.18])
    reversed_side = _test_xcat_seed_path("reversed_side_branch",
        [(-0.80, 0.0, 0.0), (-0.03, 0.0, 0.0)],
        [0.17, 0.19])

    tree, ordered_paths, audit = make_connected_raw_seed_tree("UnitScaffold",
        [side, reversed_side, root];
        terminal_diameter_cm=0.02,
        max_connector_cm=0.10)

    @test first(ordered_paths).surface == "root_artery"
    @test length(audit) == 2
    @test length(arterial_root_vertices(tree)) == 1
    @test any(row.child_surface == "reversed_side_branch" && row.reversed for row in audit)
    @test any(row.child_surface == "side_branch" && row.anchor_segment > 0 for row in audit)
    @test maximum(row.gap_cm for row in audit) <= 0.10
    @test tree.root_diameter_cm ≈ 0.50

    fixed_reference = fixed_segment_geometry_snapshot(tree)
    split_tree = deepcopy(tree)
    split_segment = findfirst(split_tree.is_xcat)
    split_start = split_tree.vertices[split_tree.segment_start[split_segment]]
    split_stop = split_tree.vertices[split_tree.segment_end[split_segment]]
    VascularTreeSim._split_segment!(
        split_tree, split_segment, 0.5 .* (split_start .+ split_stop))
    split_audit = fixed_segment_geometry_audit(split_tree, fixed_reference)
    @test split_audit.valid
    @test split_audit.current_fixed_segments == length(fixed_reference) + 1
    assert_fixed_segment_geometry_preserved!(split_tree, fixed_reference)

    duplicated_partition = growth_tree_from_seed(
        "DuplicatedFixedPartition", SVector(0.0, 0.0, 0.0);
        terminal_diameter_cm=0.02)
    @test VascularTreeSim._add_branch_path!(
        duplicated_partition, duplicated_partition.root_vertex,
        [SVector(1.0, 0.0, 0.0)]; max_segment_length_cm=1.0)
    duplicated_partition.is_xcat[1] = true
    duplicated_partition.segment_label[1] = "fixed_reference"
    duplicated_reference = fixed_segment_geometry_snapshot(duplicated_partition)
    VascularTreeSim._split_segment!(
        duplicated_partition, 1, SVector(0.5, 0.0, 0.0))
    duplicated_partition.vertices[duplicated_partition.segment_end[2]] =
        SVector(0.0, 0.0, 0.0)
    @test tree_topology_audit(duplicated_partition).valid
    duplicated_audit = fixed_segment_geometry_audit(
        duplicated_partition, duplicated_reference)
    @test !duplicated_audit.valid
    @test duplicated_reference[1].source_segment in
        duplicated_audit.partition_mismatches

    changed_tree = deepcopy(split_tree)
    changed_tree.segment_diameter_cm[split_segment] *= 1.001
    changed_audit = fixed_segment_geometry_audit(changed_tree, fixed_reference)
    @test !changed_audit.valid
    @test split_segment in changed_audit.changed_diameters
    @test_throws ErrorException assert_fixed_segment_geometry_preserved!(
        changed_tree, fixed_reference)

    mktempdir() do dir
        mask_path, _ = write_right_leg_binary_mask_artifacts(
            dir, trues(2, 2, 2), SVector(1.0, 2.0, 3.0), SVector(0.2, 0.4, 0.6);
            basename="origin_contract")
        origin_line = only(filter(line -> startswith(line, "space origin:"), readlines(mask_path)))
        @test origin_line == "space origin: (11.0,22.0,33.0)"

        audit_path = joinpath(dir, "scaffold_audit.csv")
        write_arterial_scaffold_audit_csv(audit_path, audit)
        audit_lines = readlines(audit_path)
        @test first(audit_lines) == "child_surface,parent_label,anchor_vertex,anchor_segment,attached_endpoint,reversed,gap_mm,connector_segment,connector_diameter_mm"
        @test length(audit_lines) == 3

        hemodynamic_path = joinpath(dir, "hemodynamic.csv")
        write_hemodynamic_tree_csv(hemodynamic_path, "UnitScaffold", tree;
            min_explicit_diameter_um=1.0)
        hemo_lines = readlines(hemodynamic_path)
        header = split(first(hemo_lines), ',')
        parent_col = findfirst(==("parent_flow_segment_id"), header)
        label_col = findfirst(==("labels"), header)
        parents = [split(line, ',')[parent_col] for line in hemo_lines[2:end]]
        labels = [split(line, ',')[label_col] for line in hemo_lines[2:end]]
        @test count(==("0"), parents) == 1
        @test count(==("virtual_inlet"), labels) == 1
    end

    far_branch = _test_xcat_seed_path("far_branch",
        [(5.0, 0.0, 0.0), (5.5, 0.0, 0.0)],
        [0.20, 0.18])
    @test_throws ErrorException make_connected_raw_seed_tree("TooFar",
        [root, far_branch];
        terminal_diameter_cm=0.02,
        max_connector_cm=0.10)
end
