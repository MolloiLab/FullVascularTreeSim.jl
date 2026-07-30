@testset "GPU-built nonincident capsule conflict contract" begin
    starts = [
        0.0  0.0 0.0
        0.5 -1.0 0.0
        0.5 -1.0 1.0
        1.0  0.0 0.0
    ]
    stops = [
        1.0 0.0 0.0
        0.5 1.0 0.0
        0.5 1.0 1.0
        2.0 0.0 0.0
    ]
    radii = fill(0.1, 4)
    start_vertices = Int32[1, 3, 5, 2]
    end_vertices = Int32[2, 4, 6, 7]
    conflicts = VascularTreeSim._certified_gpu_nonincident_segment_conflicts(
        starts, stops, radii, start_vertices, end_vertices;
        grid_cell_size_cm=0.5)
    @test conflicts.audit.valid
    @test conflicts.audit.scope == :nonincident_capsule_clearance
    @test conflicts.audit.backend == :cpu_sweep_exact
    @test conflicts.audit.exact_conflict_pairs == 1
    @test conflicts.pair_first == Int32[1]
    @test conflicts.pair_second == Int32[2]

    batch = VascularTreeSim._deterministic_nonconflicting_segment_batch(
        4, conflicts.pair_first, conflicts.pair_second)
    @test batch.audit.valid
    @test batch.selected == BitVector([true, false, true, true])
    @test batch.rejected == BitVector([false, true, false, false])

    ineligible_batch =
        VascularTreeSim._deterministic_nonconflicting_segment_batch(
            4, conflicts.pair_first, conflicts.pair_second;
            eligible=BitVector([false, true, true, true]))
    @test ineligible_batch.selected ==
        BitVector([false, true, true, true])
    @test ineligible_batch.audit.ineligible_count == 1

    resolved_starts = [0.0 0.0 0.0; 0.0 0.0 0.0]
    resolved_stops = [1.0 1.0 0.0; 1.0 -1.0 0.0]
    resolved = VascularTreeSim._audit_incident_segment_clearance(
        resolved_starts, resolved_stops, [0.1, 0.1],
        Int32[1, 1], Int32[2, 3])
    @test resolved.audit.valid
    @test resolved.audit.incident_pairs_tested == 1
    @test isempty(resolved.invalid_pairs)

    unresolved_stops = [1.0 0.0 0.0; 1.0 0.01 0.0]
    unresolved = VascularTreeSim._audit_incident_segment_clearance(
        resolved_starts, unresolved_stops, [0.1, 0.1],
        Int32[1, 1], Int32[2, 3])
    @test !unresolved.audit.valid
    @test unresolved.invalid_pairs == Tuple{Int32, Int32}[(1, 2)]

    prospective = VascularTreeSim._prospective_level_segment_batch(
        starts, stops, radii, start_vertices, end_vertices,
        BitVector([false, false, true, false]);
        grid_cell_size_cm=0.5)
    @test prospective.audit.valid
    @test prospective.audit.scope == :exact_prospective_same_level_commit
    @test prospective.audit.initially_rejected_count == 1
    @test prospective.audit.nonincident_conflict_pairs == 1
    @test prospective.selected == BitVector([true, false, false, true])

    ordered_starts = [
        0.0  0.0 0.0
        0.5 -1.0 0.0
        0.0  0.15 0.0
    ]
    ordered_stops = [
        1.0 0.0 0.0
        0.5 1.0 0.0
        1.0 0.15 0.0
    ]
    ordered_radii = fill(0.05, 3)
    ordered_start_vertices = Int32[10, 12, 14]
    ordered_end_vertices = Int32[11, 13, 15]
    global_ordered =
        VascularTreeSim._prospective_ordered_global_segment_batch(
            ordered_starts, ordered_stops, ordered_radii,
            ordered_start_vertices, ordered_end_vertices, falses(3),
            Int32[1, 3, 4]; grid_cell_size_cm=0.25)
    @test global_ordered.audit.valid
    @test global_ordered.audit.level_commit_equivalence_proved
    @test global_ordered.audit.prior_geometry_rebuilt_per_level == false
    @test global_ordered.selected == BitVector([true, false, true])

    first_level = VascularTreeSim._prospective_level_segment_batch(
        ordered_starts[1:2, :], ordered_stops[1:2, :],
        ordered_radii[1:2], ordered_start_vertices[1:2],
        ordered_end_vertices[1:2], falses(2);
        grid_cell_size_cm=0.25)
    @test first_level.selected == BitVector([true, false])
    accepted_first_level = (
        starts_cm=ordered_starts[1:1, :],
        stops_cm=ordered_stops[1:1, :],
        radii_cm=ordered_radii[1:1],
        start_vertices=ordered_start_vertices[1:1],
        end_vertices=ordered_end_vertices[1:1])
    second_level = VascularTreeSim._prospective_level_segment_batch(
        ordered_starts[3:3, :], ordered_stops[3:3, :],
        ordered_radii[3:3], ordered_start_vertices[3:3],
        ordered_end_vertices[3:3], falses(1);
        obstacle_shards=(accepted_first_level,), grid_cell_size_cm=0.25)
    @test second_level.selected == BitVector([true])

    bipartite = VascularTreeSim._certified_gpu_bipartite_segment_conflicts(
        starts[[1, 3], :], stops[[1, 3], :], radii[[1, 3]],
        start_vertices[[1, 3]], end_vertices[[1, 3]],
        starts[[2, 4], :], stops[[2, 4], :], radii[[2, 4]],
        start_vertices[[2, 4]], end_vertices[[2, 4]];
        grid_cell_size_cm=0.5)
    @test bipartite.audit.valid
    @test bipartite.audit.backend == :cpu_bipartite_sweep_exact
    @test bipartite.pair_candidate == Int32[1]
    @test bipartite.pair_obstacle == Int32[1]

    obstacle_shard = (
        starts_cm=starts[2:2, :], stops_cm=stops[2:2, :],
        radii_cm=radii[2:2], start_vertices=start_vertices[2:2],
        end_vertices=end_vertices[2:2])
    prospective_committed =
        VascularTreeSim._prospective_level_segment_batch(
            starts[[1, 3], :], stops[[1, 3], :], radii[[1, 3]],
            start_vertices[[1, 3]], end_vertices[[1, 3]], falses(2);
            obstacle_shards=(obstacle_shard,), grid_cell_size_cm=0.5)
    @test prospective_committed.selected == BitVector([false, true])
    @test prospective_committed.committed_rejected ==
        BitVector([true, false])
    @test prospective_committed.audit.committed_rejected_count == 1
    @test prospective_committed.audit.committed_nonincident_conflict_pairs == 1
    second_obstacle_shard = (
        starts_cm=starts[4:4, :], stops_cm=stops[4:4, :],
        radii_cm=radii[4:4], start_vertices=start_vertices[4:4],
        end_vertices=end_vertices[4:4])
    prospective_merged =
        VascularTreeSim._prospective_level_segment_batch(
            starts[[1, 3], :], stops[[1, 3], :], radii[[1, 3]],
            start_vertices[[1, 3]], end_vertices[[1, 3]], falses(2);
            obstacle_shards=(obstacle_shard, second_obstacle_shard),
            grid_cell_size_cm=0.5)
    prospective_unmerged =
        VascularTreeSim._prospective_level_segment_batch(
            starts[[1, 3], :], stops[[1, 3], :], radii[[1, 3]],
            start_vertices[[1, 3]], end_vertices[[1, 3]], falses(2);
            obstacle_shards=(obstacle_shard, second_obstacle_shard),
            merge_obstacle_shards=false, grid_cell_size_cm=0.5)
    @test prospective_merged.selected == prospective_unmerged.selected
    @test prospective_merged.audit.obstacle_shards_merged
    @test prospective_merged.audit.committed_obstacle_shards == 1

    bipartite_resolved =
        VascularTreeSim._audit_bipartite_incident_segment_clearance(
            resolved_starts[1:1, :], resolved_stops[1:1, :], [0.1],
            Int32[1], Int32[2],
            resolved_starts[2:2, :], resolved_stops[2:2, :], [0.1],
            Int32[1], Int32[3])
    @test bipartite_resolved.audit.valid
    @test bipartite_resolved.audit.incident_pairs_tested == 1
    bipartite_unresolved =
        VascularTreeSim._audit_bipartite_incident_segment_clearance(
            resolved_starts[1:1, :], unresolved_stops[1:1, :], [0.1],
            Int32[1], Int32[2],
            resolved_starts[2:2, :], unresolved_stops[2:2, :], [0.1],
            Int32[1], Int32[3])
    @test !bipartite_unresolved.audit.valid
    @test bipartite_unresolved.pair_candidate == Int32[1]
    @test bipartite_unresolved.pair_obstacle == Int32[1]

    trivial = VascularTreeSim._certified_gpu_nonincident_segment_conflicts(
        starts[1:1, :], stops[1:1, :], radii[1:1],
        start_vertices[1:1], end_vertices[1:1];
        grid_cell_size_cm=0.5)
    @test trivial.audit.valid
    @test isempty(trivial.pair_first)
    @test_throws ErrorException begin
        VascularTreeSim._certified_gpu_nonincident_segment_conflicts(
            starts, stops, [0.1, 0.1], start_vertices, end_vertices;
            grid_cell_size_cm=0.5)
    end
end
