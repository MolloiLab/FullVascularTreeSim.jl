using VascularTreeSim
using StaticArrays
using Random

# Frozen reference implementation from before the scalar-state rewrite.  Keep
# this deliberately independent of the optimized helper so the validator can
# detect a changed voxel-visit decision rather than merely testing one function
# against itself.
function reference_segment_stays_in_voxel_domain(
        domain, a::SVector{3, Float64}, b::SVector{3, Float64})
    origin = domain.origin_cm
    spacing = domain.spacing_cm
    dims = size(domain.mask)
    start = (a - origin) ./ spacing
    stop = (b - origin) ./ spacing
    delta = stop - start
    coordinate_scale_vox = max(
        maximum(abs, start), maximum(abs, stop), 1.0)
    crossing_spatial_tolerance_vox = 512eps(coordinate_scale_vox)
    maximum_delta_vox = maximum(abs, delta)
    crossing_parameter_tolerance = crossing_spatial_tolerance_vox /
        max(maximum_delta_vox, crossing_spatial_tolerance_vox)
    if all(iszero, delta)
        return VascularTreeSim._point_in_domain(domain, a)
    end
    function interior_cell_index(value::Float64, direction::Float64,
                                 at_start::Bool)
        direction == 0.0 && return floor(Int, value) + 1
        nearest_boundary = round(Int, value)
        boundary_tolerance = 512.0 * eps(Float64) * max(abs(value), 1.0)
        if abs(value - nearest_boundary) <= boundary_tolerance
            interior_direction = at_start ? direction : -direction
            return nearest_boundary + (interior_direction > 0.0 ? 1 : 0)
        end
        return floor(Int, value) + 1
    end
    cell = [interior_cell_index(start[axis], delta[axis], true)
            for axis in 1:3]
    final_cell = [interior_cell_index(stop[axis], delta[axis], false)
                  for axis in 1:3]
    (1 <= cell[1] <= dims[1] &&
     1 <= cell[2] <= dims[2] &&
     1 <= cell[3] <= dims[3]) || return false
    domain.mask[cell[1], cell[2], cell[3]] || return false
    cell == final_cell && return true
    step = [delta[axis] > 0.0 ? 1 : delta[axis] < 0.0 ? -1 : 0
            for axis in 1:3]
    t_delta = [step[axis] == 0 ? Inf : 1.0 / abs(delta[axis])
               for axis in 1:3]
    t_max = Vector{Float64}(undef, 3)
    for axis in 1:3
        if step[axis] > 0
            upper_boundary = cell[axis]
            t_max[axis] = (upper_boundary - start[axis]) / delta[axis]
        elseif step[axis] < 0
            lower_boundary = cell[axis] - 1
            t_max[axis] = (lower_boundary - start[axis]) / delta[axis]
        else
            t_max[axis] = Inf
        end
        t_max[axis] = max(t_max[axis], 0.0)
    end
    maximum_steps = sum(
        abs(final_cell[axis] - cell[axis]) for axis in 1:3) + 3
    steps = 0
    while cell != final_cell
        steps += 1
        steps <= maximum_steps || error(
            "reference voxel traversal exceeded its exact step bound")
        crossing = minimum(t_max)
        isfinite(crossing) || return false
        crossing <= 1.0 + crossing_parameter_tolerance || return false
        for axis in 1:3
            abs(t_max[axis] - crossing) <=
                crossing_parameter_tolerance || continue
            cell[axis] += step[axis]
            t_max[axis] += t_delta[axis]
        end
        (1 <= cell[1] <= dims[1] &&
         1 <= cell[2] <= dims[2] &&
         1 <= cell[3] <= dims[3]) || return false
        domain.mask[cell[1], cell[2], cell[3]] || return false
    end
    return true
end

function validation_domain(mask::BitArray{3}, origin, spacing)
    points = reshape([0.0, 0.0, 0.0], 1, 3)
    normals = reshape([1.0, 0.0, 0.0], 1, 3)
    grid = VascularTreeSim._build_point_grid(
        points, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    return VoxelShellDomain(
        mask, origin, spacing,
        origin + 0.5 .* spacing .* SVector{3, Float64}(size(mask)),
        points, normals, Matrix{Float64}[], Matrix{Float64}[],
        grid, VascularTreeSim.PointCloudGrid[])
end

function random_voxel_coordinate(rng, dimension)
    draw = rand(rng)
    if draw < 0.15
        return Float64(rand(rng, 0:dimension))
    elseif draw < 0.20
        return Float64(rand(rng, 0:dimension)) +
            rand(rng, (-1.0, 1.0)) * 32eps(Float64)
    end
    return -1.0 + (dimension + 2.0) * rand(rng)
end

function validate_equivalence(trials_per_domain::Int)
    trials_per_domain >= 1 || error(
        "trials per validation domain must be positive")
    rng = MersenneTwister(0x5eed20260728)
    dimensions = ((17, 13, 11), (5, 7, 19), (2, 2, 2))
    origins = (
        SVector(-0.31, 0.17, 1.09),
        SVector(7.888958705981156, 15.610623790317288, -5.45978),
        SVector(0.0, 0.0, 0.0))
    spacings = (
        SVector(0.04, 0.07, 0.11),
        SVector(0.04, 0.04, 0.04),
        SVector(1.0, 1.0, 1.0))
    masks = BitArray{3}[
        BitArray(rand(rng, dimensions[1]...) .> 0.23),
        BitArray(rand(rng, dimensions[2]...) .> 0.31),
        BitArray(rand(rng, dimensions[3]...) .> 0.37)]
    compared = 0
    for domain_index in eachindex(masks)
        domain = validation_domain(
            masks[domain_index], origins[domain_index],
            spacings[domain_index])
        dims = dimensions[domain_index]
        for trial in 1:trials_per_domain
            av = SVector{3, Float64}(ntuple(axis ->
                random_voxel_coordinate(rng, dims[axis]), 3))
            bv = trial % 1000 == 0 ? av :
                SVector{3, Float64}(ntuple(axis ->
                    random_voxel_coordinate(rng, dims[axis]), 3))
            a = domain.origin_cm + av .* domain.spacing_cm
            b = domain.origin_cm + bv .* domain.spacing_cm
            reference = reference_segment_stays_in_voxel_domain(domain, a, b)
            scalar = VascularTreeSim._segment_stays_in_voxel_domain(
                domain, a, b)
            reference == scalar || error(
                "voxel-DDA mismatch domain=$(domain_index) trial=$(trial) " *
                "a=$(a) b=$(b) reference=$(reference) scalar=$(scalar)")
            compared += 1
        end
    end
    return compared
end

function benchmark_allocations(calls::Int)
    calls >= 1 || error("benchmark call count must be positive")
    domain = validation_domain(
        trues(32, 32, 32), SVector(0.0, 0.0, 0.0),
        SVector(0.04, 0.04, 0.04))
    a = SVector(0.021, 0.041, 0.061)
    b = SVector(1.211, 1.101, 0.991)
    reference_segment_stays_in_voxel_domain(domain, a, b)
    VascularTreeSim._segment_stays_in_voxel_domain(domain, a, b)
    reference_bytes = @allocated for _ in 1:calls
        reference_segment_stays_in_voxel_domain(domain, a, b)
    end
    scalar_bytes = @allocated for _ in 1:calls
        VascularTreeSim._segment_stays_in_voxel_domain(domain, a, b)
    end
    reference_seconds = @elapsed for _ in 1:calls
        reference_segment_stays_in_voxel_domain(domain, a, b)
    end
    scalar_seconds = @elapsed for _ in 1:calls
        VascularTreeSim._segment_stays_in_voxel_domain(domain, a, b)
    end
    scalar_bytes == 0 || error(
        "scalar voxel traversal allocated $(scalar_bytes) bytes")
    return (
        calls=calls,
        reference_bytes=reference_bytes,
        scalar_bytes=scalar_bytes,
        reference_seconds=reference_seconds,
        scalar_seconds=scalar_seconds)
end

trials_per_domain = isempty(ARGS) ? 100_000 : parse(Int, ARGS[1])
benchmark_calls = length(ARGS) < 2 ? 1_000_000 : parse(Int, ARGS[2])
compared = validate_equivalence(trials_per_domain)
benchmark = benchmark_allocations(benchmark_calls)
println("equivalent_cases=$(compared)")
println("benchmark=$(benchmark)")
