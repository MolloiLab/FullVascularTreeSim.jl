# GPU-resident owned wave routing

Date: 2026-07-29  
Status: CPU reference implemented and tested; persistent CUDA backend parses
and precompiles locally, approved-host execution pending reconnection

## Replacing per-edge A*

The global heart fixture leaves hundreds of thousands of hierarchy edges that
cannot be committed as straight capsules. Launching one A* search for each
edge repeats nearly identical exploration and recreates a CPU-controlled
construction loop. The replacement routes a complete hierarchy wave with a
small number of whole-domain multi-source fields.

For prescribed source--goal pair `(s_i,g_i)`, a multi-source six-face field
returns an integer distance, deterministic predecessor, and root source for
every foreground voxel. If `root(g_i)=s_i`, then the descending predecessor
chain is an exact shortest path from the *prescribed* source:

```math
d(v)=d(p(v))+1,\qquad d(p(v))<d(v).
```

The reference path checks all Bellman inequalities on the CPU. The production
path now performs the complete integer Bellman/predecessor check in a second
GPU kernel and transfers deterministic labels and predecessors; the CPU then
revalidates every six-face, enabled, unit-descent transition actually used by a
candidate route. Complete GPU/CPU field equality remains a release validator.
GPU scheduling therefore cannot change accepted geometry, while production no
longer performs a serial six-neighbor scan over the entire myocardium for every
color.

## Conflict coloring rather than wrong ownership

One global field may route a goal to another edge's parent. That result is not
accepted or patched. It proves a source-competition pair between the desired
and winning source. The implementation adds that pair to a deterministic
source-conflict graph, greedily colors the graph, and computes one field for
each color. Known competitors can no longer coexist in a field.

If a newly exposed competitor wins, it adds a previously absent graph edge
and triggers another coloring round. Thus each incomplete round makes finite
combinatorial progress. Explicit round and field budgets fail closed; they do
not substitute a nearest or approximately owned route. In the worst case each
source receives its own color, while normal local waves are expected to need
far fewer.

## Device residency

The compact foreground graph contains a dense mask-linear-to-active lookup and
an active-to-linear inverse. A persistent CUDA workspace now retains both
maps, the symmetric transition mask, integer distances and predecessors, two
full frontier buffers, and frontier/certificate counters. Each color transfers
only its sorted source identifiers. Exact conflict waves update only the mask
and route all yielding hierarchy edges together. This is a major data
residency boundary: the myocardial graph is uploaded once per global epoch,
not once per branch, color, or reroute.

The returned paths are packed `Int32` active-voxel identifiers with `Int64`
offsets, avoiding millions of long-lived Julia route objects. A later stage
must still validate continuous source/goal connectors, finite-radius domain
containment, fixed XCAT and artery--vein capsules, and mutual path clearance.
A voxel-center path is a connectivity certificate, not an anatomical vessel
localization claim.

## Materialization boundary

Globally screened edges with no unresolved route can now be materialized in
one linear append. The constructor preallocates columnar storage, subdivides a
straight capsule without changing its geometric union, performs no route
search and no incremental collision-index rebuild, then recomputes the full
tree load/Murray audit once. Shared root groups map to a common fixed-XCAT
portal with a maximum outdegree of two.

Rejected edges are deliberately refused by this bulk path until their colored
routes and subsequent capsule screens are accepted. Shortcut rollback and
bounded deterministic transition-exclusion waves are specified in
[gpu-conflict-wave-rerouting-2026-07-29.md](gpu-conflict-wave-rerouting-2026-07-29.md).
This prevents a fast serializer from being mistaken for construction
authority.
