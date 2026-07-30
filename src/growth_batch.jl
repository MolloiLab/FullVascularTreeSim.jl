"""
Utilities for speculative growth batches.

The batch layer never commits geometry. It only identifies proposal paths that
cannot coexist because their finite-radius capsules overlap. The selected paths
still pass through the ordinary serial growth transaction, including domain,
capacity, topology, Murray, and post-commit collision checks.
"""

struct PreparedGrowthAlternative
    anchor::GrowthAnchor
    path_points::Vector{SVector{3, Float64}}
end

struct PreparedGrowthProposal
    frontier_index::Int
    target::SVector{3, Float64}
    anchor::GrowthAnchor
    path_points::Vector{SVector{3, Float64}}
    alternatives::Vector{PreparedGrowthAlternative}
end

PreparedGrowthProposal(frontier_index::Int,
                       target::SVector{3, Float64},
                       anchor::GrowthAnchor,
                       path_points::Vector{SVector{3, Float64}}) =
    PreparedGrowthProposal(
        frontier_index, target, anchor, path_points,
        PreparedGrowthAlternative[])

function _growth_proposals_share_mutable_anchor(first::GrowthAnchor,
                                                second::GrowthAnchor)
    first.segment != 0 && second.segment != 0 &&
        first.segment == second.segment && return true
    first.segment == 0 && second.segment == 0 &&
        first.vertex == second.vertex && return true
    return false
end

function _growth_proposal_positions(anchor::GrowthAnchor,
                                    path::Vector{SVector{3, Float64}})
    isempty(path) && error("growth proposal paths must not be empty")
    return vcat(SVector{3, Float64}[anchor.point], path)
end

function _growth_proposal_aabb(anchor::GrowthAnchor,
                               path::Vector{SVector{3, Float64}},
                               radius_cm::Float64)
    positions = _growth_proposal_positions(anchor, path)
    lo = positions[1]
    hi = positions[1]
    @inbounds for point in @view positions[2:end]
        lo = min.(lo, point)
        hi = max.(hi, point)
    end
    padding = SVector(radius_cm, radius_cm, radius_cm)
    return lo - padding, hi + padding
end

function _growth_proposal_paths_overlap(
        first_anchor::GrowthAnchor,
        first_path::Vector{SVector{3, Float64}},
        second_anchor::GrowthAnchor,
        second_path::Vector{SVector{3, Float64}},
        radius_cm::Float64;
        relative_tolerance::Float64=1.0e-9)
    radius_cm > 0.0 && isfinite(radius_cm) ||
        error("growth proposal radius must be finite and positive")
    0.0 <= relative_tolerance < 1.0 ||
        error("growth proposal relative tolerance must be in [0, 1)")
    first_positions = _growth_proposal_positions(first_anchor, first_path)
    second_positions = _growth_proposal_positions(second_anchor, second_path)
    clearance_cm = 2.0 * radius_cm * (1.0 - relative_tolerance)
    @inbounds for first_edge in 1:(length(first_positions) - 1)
        first_a = first_positions[first_edge]
        first_b = first_positions[first_edge + 1]
        for second_edge in 1:(length(second_positions) - 1)
            second_a = second_positions[second_edge]
            second_b = second_positions[second_edge + 1]
            _growth_segment_aabbs_may_collide(
                first_a, first_b, second_a, second_b, clearance_cm) || continue
            _distance_segment_segment_cm(
                first_a, first_b, second_a, second_b) < clearance_cm && return true
        end
    end
    return false
end

function _growth_proposal_conflict_matrix_cpu(
        anchors::Vector{GrowthAnchor},
        paths::Vector{Vector{SVector{3, Float64}}},
        radius_cm::Float64;
        relative_tolerance::Float64=1.0e-9)
    length(anchors) == length(paths) ||
        error("growth proposal anchors and paths must have equal length")
    proposal_count = length(paths)
    conflicts = falses(proposal_count, proposal_count)
    proposal_count <= 1 && return conflicts
    bounds = [_growth_proposal_aabb(anchors[i], paths[i], radius_cm)
              for i in 1:proposal_count]
    @inbounds for first in 1:(proposal_count - 1)
        first_lo, first_hi = bounds[first]
        for second in (first + 1):proposal_count
            if _growth_proposals_share_mutable_anchor(
                    anchors[first], anchors[second])
                conflicts[first, second] = true
                conflicts[second, first] = true
                continue
            end
            second_lo, second_hi = bounds[second]
            any(first_hi[axis] < second_lo[axis] ||
                second_hi[axis] < first_lo[axis] for axis in 1:3) && continue
            if _growth_proposal_paths_overlap(
                    anchors[first], paths[first], anchors[second], paths[second],
                    radius_cm; relative_tolerance=relative_tolerance)
                conflicts[first, second] = true
                conflicts[second, first] = true
            end
        end
    end
    return conflicts
end

function _growth_proposal_conflict_matrix(
        anchors::Vector{GrowthAnchor},
        paths::Vector{Vector{SVector{3, Float64}}},
        radius_cm::Float64;
        use_gpu::Bool=false,
        relative_tolerance::Float64=1.0e-9)
    if use_gpu && gpu_available() && length(paths) > 1
        conflicts = _gpu_growth_conflict_matrix(
            anchors, paths, radius_cm;
            relative_tolerance=relative_tolerance)
        @inbounds for first in 1:(length(anchors) - 1)
            for second in (first + 1):length(anchors)
                _growth_proposals_share_mutable_anchor(
                    anchors[first], anchors[second]) || continue
                conflicts[first, second] = true
                conflicts[second, first] = true
            end
        end
        return conflicts
    end
    return _growth_proposal_conflict_matrix_cpu(
        anchors, paths, radius_cm;
        relative_tolerance=relative_tolerance)
end

"""
Greedily select a deterministic maximal independent set in proposal order.
The result need not be the largest possible set; preserving frontier priority
keeps the coverage objective stable and reproducible.
"""
function _select_nonconflicting_growth_proposals(conflicts::AbstractMatrix{Bool})
    size(conflicts, 1) == size(conflicts, 2) ||
        error("growth proposal conflict matrix must be square")
    selected = Int[]
    for proposal in axes(conflicts, 1)
        any(conflicts[proposal, accepted] for accepted in selected) && continue
        push!(selected, proposal)
    end
    return selected
end

function _select_nonconflicting_growth_proposals(
        conflicts::AbstractVector{<:AbstractSet{Int}})
    selected = Int[]
    accepted = falses(length(conflicts))
    for proposal in eachindex(conflicts)
        any(accepted[neighbor] for neighbor in conflicts[proposal]) && continue
        push!(selected, proposal)
        accepted[proposal] = true
    end
    return selected
end
