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
Compute one point-to-tree distance column per fixed tree, distributing columns
across visible devices.  The CUDA implementation uses Float64 and the same
point-to-segment metric as the CPU; callers retain a deterministic CPU sample
audit before using the matrix for capacitated territory assignment.
"""
function _gpu_tree_distance_matrix end

"""
Partition the persistent coverage points by nearest sites using an exact
expanding-cell search. The CUDA method returns tentative owners plus a list of
numerically ambiguous queries that the caller must resolve on the CPU.
"""
function _gpu_nearest_site_partition end

"""
Sort globally unique UInt64 spatial keys across the requested CUDA devices.

The keys already contain their deterministic site-index tie breaker, so the
backend performs only an integer permutation.  Callers verify the returned
permutation and may reproduce it bit-for-bit with the CPU integer sort.
"""
function _gpu_sort_unique_spatial_keys end

"""
Propose one Murray minimum-work junction for every independent binary
bifurcation in a hierarchy level.  The CUDA result is never accepted directly:
core code checks the convex KKT/subgradient condition in Float64 and recomputes
every uncertified proposal with the authoritative CPU solver.
"""
function _gpu_murray_bifurcation_points end

"""
Create a persistent device mirror of terminal coordinates and their immutable
hierarchy permutation for stable segmented centroid reductions.
"""
function _gpu_init_ordered_terminal_centroid_state end

"""Reduce one batch of disjoint ordered terminal ranges on the resident GPU."""
function _gpu_ordered_terminal_range_centroids! end

"""Release a persistent ordered-terminal centroid workspace."""
function _gpu_free_ordered_terminal_centroid_state! end

"""
Conservatively certify straight segments against a voxel-domain supercover.

The CUDA backend may mark a row as certified only after every voxel touched
by the closed segment, including face/edge/corner alternatives, is present in
the mask. Rows that cannot be certified are re-evaluated by the authoritative
CPU voxel DDA in core code.
"""
function _gpu_segments_in_voxel_domain_supercover end

"""
Conservatively certify positive-radius segment capsules against the voxel
domain. CUDA may accept only after proving that no nearby illegal voxel box is
closer than the segment radius. Ambiguous rows retain CPU authority.
"""
function _gpu_capsules_in_voxel_domain end

"""
Return conservative finite-radius conflicts among nonincident straight
segments using a device-built uniform-grid superstructure.

The backend constructs cell entries, sorts them, and evaluates each possible
pair in one canonical common cell. Core code revalidates every device positive
with the exact CPU segment-distance predicate.
"""
function _gpu_nonincident_segment_conflict_pairs end

"""
Return conservative finite-radius conflicts between candidate and immutable
obstacle segments using a device-built bipartite sparse grid. Core code
revalidates every device positive with the exact CPU predicate.
"""
function _gpu_bipartite_nonincident_segment_conflict_pairs end

"""
Complete deterministic farthest-point BCC sampling on one GPU. The backend
must preserve `findmax`'s lowest-linear-index tie rule and return the exact
selected candidate sequence plus its insertion distances.
"""
function _gpu_complete_bcc_farthest_points end

"""
Score and complete a clipped BCC lattice while foreground voxel identifiers,
nearest-site scores, and greedy updates remain resident on one GPU. The result
uses exact Float64 distances and the deterministic lowest-index `findmax` tie
rule; core reconstructs only the selected voxel-center supplements.
"""
function _gpu_complete_bcc_from_foreground end

"""
Plan all independent artery/vein terminal-pair orientations while centers,
surface-query grids, the voxel mask, and immutable XCAT obstacle capsules
remain resident on one CUDA device.

The backend may return a directly accepted candidate only when its surface
owners are numerically unambiguous, both endpoints have a positive voxel-mask
certificate, the connecting chord has a conservative voxel-supercover
certificate, and both endpoint capsules have conservative negative obstacle
certificates.  Every other row is marked for the exact serial CPU predicate.
"""
function _gpu_plan_perfusion_bed_candidates end

"""
Compute the exact initial distance from every BCC-completion candidate to the
clipped, retained BCC lattice. The backend mirrors the core expanding-ring
search and returns Float64 distances; deterministic CPU/GPU equivalence is a
required validation contract, not an approximate nearest-neighbor claim.
"""
function _gpu_score_bcc_completion_candidates end

"""
Update exact Float64 nearest-distance-squared values for a query batch against
a small explicit point set. This supports independent BCC coverage quadrature;
it does not authorize construction geometry.
"""
function _gpu_update_nearest_point_distance2 end

"""
Solve a nonnegative multi-source shortest-path problem on a static CSR graph.

The CUDA backend returns proposed distances plus instrumentation only. The core
reconstructs deterministic predecessors and verifies a complete Bellman/path
certificate on the CPU before any route can influence construction. This keeps
GPU relaxation order outside the scientific authority boundary.
"""
function _gpu_multisource_shortest_distances end

"""
Compute exact unweighted multi-source hop-distance proposals on a compact
six-face voxel domain. Core code reconstructs deterministic predecessors and
proves the complete integer Bellman/path certificate before use.
"""
function _gpu_voxel_multisource_hop_distances end

"""Create a persistent compact six-face voxel-route workspace on one GPU."""
function _gpu_init_voxel_route_field_state end

"""Install one symmetric six-neighbor edge mask on a resident workspace."""
function _gpu_set_voxel_route_edge_mask! end

"""Solve one source set while the compact voxel graph remains device-resident."""
function _gpu_voxel_multisource_hop_distances! end

"""Release a persistent compact voxel-route workspace."""
function _gpu_free_voxel_route_field_state! end

"""
Create a persistent CUDA workspace for repeated route fields on one immutable
CSR graph. The core owns the graph identity contract and still certifies every
returned field on the CPU.
"""
function _gpu_init_route_field_state end

"""Solve one multi-source route field in a persistent CUDA workspace."""
function _gpu_multisource_shortest_distances! end

"""Release a persistent CUDA route-field workspace."""
function _gpu_free_route_field_state! end

"""Free GPU memory associated with the distance state."""
function _gpu_free! end

"""Return pairwise finite-radius conflicts for speculative growth paths."""
function _gpu_growth_conflict_matrix end

"""
Return conservative conflicts for flattened variable-radius proposal paths.

The caller supplies one contiguous edge range per proposal.  CUDA negatives
are conservative certificates; positives are revalidated by the exact CPU
component predicate before they influence deterministic batch selection.
"""
function _gpu_variable_radius_conflict_matrix end

"""
Screen only the proposal pairs whose inflated axis-aligned bounds overlap.

The CPU supplies a complete broad-phase pair list, so CUDA work and transfer
scale with spatially local interactions rather than the square of the batch
size. The result is one conservative flag per input pair; exact CPU predicates
remain the acceptance authority. Independent contiguous pair shards may be
evaluated concurrently on the requested visible devices.
"""
function _gpu_variable_radius_conflict_pairs end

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

"""Solve the coupled resolved/Darcy pressure system on one CUDA device."""
function _gpu_solve_coupled_perfusion_system end
