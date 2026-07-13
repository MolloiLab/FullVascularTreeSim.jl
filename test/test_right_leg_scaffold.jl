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
