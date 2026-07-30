@testset "Weighted vascular demand partition" begin
    function demand_partition_tree(name, start, stop)
        tree = growth_tree_from_seed(name, start; terminal_diameter_cm=0.02)
        @test VascularTreeSim._add_branch_path!(tree, tree.root_vertex, [stop];
            max_segment_length_cm=norm(stop - start))
        return tree
    end

    left = demand_partition_tree(
        "Left", SVector(0.0, 0.0, 0.0), SVector(0.1, 0.0, 0.0))
    right = demand_partition_tree(
        "Right", SVector(1.0, 0.0, 0.0), SVector(0.9, 0.0, 0.0))
    points = [
        0.1 0.0 0.0
        0.2 0.0 0.0
        0.8 0.0 0.0
        0.9 0.0 0.0
    ]
    partition = partition_demand_points_by_tree(
        [left, right], points; names=["L", "R"])
    @test partition.counts == [2, 2]
    @test vcat(partition.points_by_tree...) == points
    @test sum(partition.counts) == size(points, 1)
    @test partition.audits[1].max_distance_cm ≈ 0.1
    @test partition.audits[2].max_distance_cm ≈ 0.1

    weighted_points = [0.6 0.0 0.0; 0.95 0.0 0.0]
    weighted = partition_demand_points_by_tree(
        [left, right], weighted_points;
        weights=[2.0, 1.0], names=["L", "R"])
    @test weighted.counts == [1, 1]
    @test weighted.owners == Int32[1, 2]
    @test weighted.normalized_weights == [1.0, 0.5]

    capacitated = partition_demand_points_by_tree(
        [left, right], points;
        names=["L", "R"], target_counts=[1, 3])
    @test capacitated.counts == [1, 3]
    @test capacitated.target_counts == [1, 3]
    @test capacitated.assignment_policy ===
        :capacity_constrained_deferred_acceptance
    @test capacitated.owners == Int32[1, 2, 2, 2]
    @test capacitated.unconstrained_reassignment_count == 1
    @test capacitated.mean_effective_distance_penalty_cm > 0.0
    repeated = partition_demand_points_by_tree(
        [left, right], points;
        names=["L", "R"], target_counts=[1, 3])
    @test repeated.owners == capacitated.owners
    @test repeated.capacity_proposal_count ==
        capacitated.capacity_proposal_count

    @test_throws ErrorException partition_demand_points_by_tree(
        [left, right], points; weights=[1.0, 0.0])
    @test_throws ErrorException partition_demand_points_by_tree(
        [left, right], points; target_counts=[2, 1])
    @test_throws ErrorException partition_demand_points_by_tree(
        GrowthTree[], points)

    audit_points = [
        -0.9 0.0 0.0
        -0.1 0.0 0.0
         0.1 0.0 0.0
         0.9 0.0 0.0
    ]
    bed_centers = [
        -1.0 0.0 0.0
         0.0 0.0 0.0
         1.0 0.0 0.0
    ]
    inherited = VascularTreeSim._inherit_coverage_ownership_from_beds(
        audit_points, bed_centers, Int32[1, 2, 1], ["L", "R"])
    @test inherited.owners == Int32[1, 2, 2, 1]
    @test inherited.counts == [2, 2]
    @test inherited.assignment_policy ===
        :exact_nearest_bed_owner_inheritance
end

@testset "Terminal-tip compact coverage observable" begin
    left = growth_tree_from_seed(
        "LeftTips", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=0.02)
    right = growth_tree_from_seed(
        "RightTips", SVector(1.0, 0.0, 0.0); terminal_diameter_cm=0.02)
    @test VascularTreeSim._add_branch_path!(
        left, left.root_vertex, [SVector(0.2, 0.0, 0.0)];
        max_segment_length_cm=0.2,
        require_predicted_terminal_gain=true)
    @test VascularTreeSim._growth_predicted_terminal_count(left) == 1
    @test VascularTreeSim._growth_predicted_terminal_count(right) == 0

    points = [
        0.3 0.0 0.0
        0.5 0.0 0.0
        0.9 0.0 0.0
    ]
    owners = [1, 1, 2]
    trees = Dict("LeftTips" => left, "RightTips" => right)
    terminal_distances = fill(NaN, 3)
    counts = VascularTreeSim._growth_terminal_tip_effective_distances!(
        terminal_distances, points, owners, trees,
        ["LeftTips", "RightTips"], [1.0, 0.5])
    @test counts == [1, 0]
    @test terminal_distances[1] ≈ 0.1
    @test terminal_distances[2] ≈ 0.3
    @test isinf(terminal_distances[3])

    centerline_distances = [0.1, 0.3, 0.2]
    frontiers = VascularTreeSim._growth_terminal_frontier_distances(
        terminal_distances, centerline_distances, owners, counts)
    @test frontiers[1:2] == terminal_distances[1:2]
    @test frontiers[3] == centerline_distances[3]
    @test isinf(terminal_distances[3])
end

@testset "Demand-guided terminal refinement" begin
    tree = growth_tree_from_seed(
        "Refine", SVector(0.0, 0.0, 0.0); terminal_diameter_cm=0.02)
    @test VascularTreeSim._add_branch_path!(
        tree, tree.root_vertex, [SVector(0.01, 0.0, 0.0)];
        max_segment_length_cm=0.01)
    points = Matrix{Float64}(undef, 20, 3)
    for row in axes(points, 1)
        points[row, 1] = 0.01 * row
        points[row, 2] = 0.0
        points[row, 3] = 0.0
    end
    audit = nearest_terminal_demand_audit(
        tree, points; target_diameter_cm=0.01, gamma=3.0)
    @test audit.counts == [20]
    @test audit.capacities == [8]
    @test audit.overloaded_terminals == [1]
    @test audit.total_capacity == 8

    proposal = propose_terminal_refinement_points(
        points, audit;
        new_terminal_capacity=8,
        target_p95_distance_cm=0.04,
        target_max_distance_cm=0.05,
        maximum_new_sites=20)
    @test size(proposal.points_cm, 1) >= 2
    @test isempty(proposal.overloaded_sites)
    @test proposal.p95_distance_cm <= 0.04
    @test proposal.max_distance_cm <= 0.05
    @test sum(proposal.final_counts) == size(points, 1)
    @test all(proposal.final_counts .<= proposal.final_capacities)

    @test_throws ErrorException propose_terminal_refinement_points(
        points, audit;
        new_terminal_capacity=8,
        target_p95_distance_cm=0.0,
        target_max_distance_cm=0.0,
        maximum_new_sites=1)
end
