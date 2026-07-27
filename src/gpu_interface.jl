"""
    GPU acceleration interface for VascularTreeSim.

Provides dispatch hooks that are overridden by the CUDA package extension.
When CUDA.jl is loaded (`using CUDA`), the extension automatically activates
GPU-accelerated distance kernels in the growth engine.

# Usage
```julia
using VascularTreeSim
using CUDA  # triggers extension loading

gpu_available()  # => true if CUDA is functional
```
"""

# ── GPU backend state ──

const _gpu_backend = Ref{Symbol}(:cpu)

"""
    gpu_available() -> Bool

Returns `true` if a GPU backend (CUDA) is loaded and functional.
"""
gpu_available() = _gpu_backend[] != :cpu

function _require_gpu_backend(requested::Bool,
                              available::Bool=gpu_available())
    requested && !available && error(
        "use_gpu=true requires a loaded, functional GPU backend. " *
        "Load CUDA.jl (`using CUDA`) before calling growth and verify " *
        "`CUDA.functional()` and `gpu_available()`.")
    return nothing
end

# ── GPU dispatch functions (overridden by extension) ──

# Function declarations (no method bodies — methods added by CUDA extension)
# Julia package extensions require this pattern to avoid method-overwriting errors.

"""Initialize GPU state: upload coverage points to device memory."""
function _gpu_init_distance_state end

"""Upload graph-component reachability masks used by GPU distance kernels."""
function _gpu_set_component_reachability! end

"""Compute min distance from all points to all segments of a tree on GPU."""
function _gpu_full_distance_scan! end

"""Compute distance from all points to a single root vertex on GPU."""
function _gpu_seed_distance! end

"""Incrementally update min distances using only new segments on GPU."""
function _gpu_incremental_scan! end

"""Download current min_dist and owner arrays from GPU to CPU."""
function _gpu_download_distances end

"""Upload corrected min_dist and owner arrays from CPU to GPU."""
function _gpu_upload_distances! end

"""
Partition the persistent coverage points by nearest sites using an exact
expanding-cell search. The CUDA method returns tentative owners plus a list of
numerically ambiguous queries that the caller must resolve on the CPU.
"""
function _gpu_nearest_site_partition end

"""Free GPU memory associated with the distance state."""
function _gpu_free! end

"""Return pairwise finite-radius conflicts for speculative growth paths."""
function _gpu_growth_conflict_matrix end

"""Create a persistent device mirror of compact growth-segment geometry."""
function _gpu_init_growth_collision_state end

"""
Create replicated persistent collision mirrors on multiple visible devices.

The returned backend may dispatch independent screening calls concurrently.
Every device copy is conservative and remains a screening accelerator only;
CPU predicates retain acceptance authority.
"""
function _gpu_init_growth_collision_state_pool end

"""Synchronize changed compact growth segments with a device mirror."""
function _gpu_update_growth_collision_state! end

"""
Screen flattened query/obstacle segment pairs on the GPU.

The CUDA implementation inflates the CPU collision threshold, so `false` is a
conservative clearance certificate when the obstacle mirror is synchronized.
A `true` result is advisory and must be confirmed by the original CPU
predicate before rejecting geometry or removing a legal route.
"""
function _gpu_growth_pair_maybe_collisions end

"""
Screen each query segment against every non-excluded mirrored obstacle.

The CUDA implementation inflates the CPU collision threshold, so `false` is a
conservative clearance certificate. Excluded local-junction segments must be
checked by the caller with the authoritative topology-aware CPU predicate.
"""
function _gpu_growth_queries_maybe_collide_nonlocal end

"""Free a persistent device mirror used for growth-collision screening."""
function _gpu_free_growth_collision_state! end
