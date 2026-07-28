# Concurrent Multi-GPU Prospective Hierarchy

## Scope

This document defines the active acceleration method for direct coronary
arterial and venous construction. It changes when legal branches are searched
and screened; it does not change the prescribed perfusion beds, terminal
diameter, Murray law, fixed XCAT anatomy, finite-radius exclusion rule, or the
serial topology transaction. No accepted vessel is moved, repaired, pruned,
or rescaled after construction.

The production controls are:

```toml
[construction]
gpu_device_count = 4
speculative_batch_size = 4096
gpu_collision_offload = true
```

The launcher must expose only GPUs approved by the shared-compute preflight.
For example, `CUDA_VISIBLE_DEVICES=0,2,3,4` makes those four devices the four
logical devices seen by Julia. The simulator rejects a requested device count
larger than the visible set; it does not silently use another shared GPU.

## Compact implicit hierarchy

For one source territory, let `p[1:N]` be one permutation of prescribed bed
indices. A cluster is represented by

\[
H=(p,\ell,u,\bar x),
\]

where `[l,u]` is an inclusive range and `xbar` is its demand centroid. A split
sorts only that range along the deterministic PCA median axis and returns the
two disjoint ranges `[l,m]` and `[m+1,u]`. Children share the same permutation
object. Live hierarchy storage is therefore one integer permutation plus
`O(number of pending clusters)` range records, rather than a dictionary entry
and copied index vector for every future subtree.

The hierarchy is streamed: children are materialized only after their parent
has been accepted. This changes scheduling and memory use, not the equal-demand
partition equation or the final prescribed bed set.

## Speculative preparation and exact commit

At accepted state `S_k`, the scheduler pops at most `B` disjoint pending
clusters in deterministic schedule-rank order. Preparation reads `S_k` but
does not mutate it. Worker `w` owns its route workspace and counters; workers
share only immutable tree/index data and replicated GPU mirrors.

`RouteWorkspace` is mutable scratch state: distance labels, predecessor labels,
search stamps, and an indexed decrease-key heap must describe one search
transaction. Every speculative worker receives a distinct workspace, this
non-aliasing property is checked before the first batch, and the workspace
retains a re-entrant ownership lock across forward A*, reverse A*, and exact
bidirectional fallback. The lock is a fail-safe for scheduler or future-caller
aliasing; it does not serialize the intended one-workspace-per-worker path.
Indexed-heap node/position consistency is checked before every decrease-key.
An ownership or heap failure aborts construction rather than accepting a route
from corrupted search state.

For a cluster containing `n` equal-flow beds, its prospective parent diameter
is fixed before routing:

\[
d(n)=d_t n^{1/\gamma}
\]

for one exponent, or the documented continuous piecewise proximal/distal
Murray relation when the transition is active. Candidate bifurcations minimize
the existing diameter-weighted minimum-work objective. Prospective terminal
daughters and their parent are screened as one local bifurcation, so parallel
preparation cannot postpone daughter feasibility until after parent mutation.

Prepared proposals form a variable-radius capsule conflict graph. Proposals
sharing one mutable anchor conflict. Otherwise,

\[
C_{ij}=1 \iff
\min_{e\in P_i, f\in P_j}\operatorname{dist}(e,f)
 < (r_e+r_f)(1-\epsilon).
\]

An exact x-axis AABB sweep avoids testing separated proposal pairs. A
deterministic greedy maximal independent set is selected in original schedule
order. This is not claimed to be a maximum independent set or a globally
optimal simultaneous vascular construction.

Selected proposals commit serially. Immediately before mutation, the CPU
repeats all authoritative predicates against the current state:

1. anchor identity and binary capacity;
2. final-resolution voxel-domain traversal;
3. same-tree finite-radius capsule clearance;
4. artery/vein external-tree capsule clearance;
5. reserved access to every unserved arterial and venous outlet;
6. path self-clearance and connected parent/daughter emergence;
7. final-load Murray diameter identity.

A proposal invalidated by an earlier commit is not patched. It returns to the
pending heap and is routed again from the new exact state.

### Invariant proof

Let `I(S)` denote the conjunction of the tree-topology, immutable-XCAT,
finite-radius, outlet-access, domain, and Murray invariants. The root planner
establishes `I(S_0)` using the ordinary exact root transaction.

Assume `I(S_k)`. Preparation cannot change `S_k`. The conflict graph only
removes proposals and therefore cannot weaken an invariant. For selected
proposal `q_j`, serial precommit evaluates the complete predicate
`P(S_{k,j},q_j)`. The append transaction creates exactly the audited
piecewise-linear path and assigns `d(n)` from its fixed downstream load.
Therefore the existing transaction contract gives

\[
I(S_{k,j}) \land P(S_{k,j},q_j)
\Longrightarrow I(S_{k,j+1}).
\]

Induction over accepted proposals and batches preserves `I`. GPU results are
absent from the premise that authorizes mutation, so GPU ordering, batching,
or a conservative false-positive cannot invalidate the proof.

## Four-GPU collision screening

Each visible CUDA device receives a persistent structure-of-arrays mirror of
the current tree. Immutable external artery and vein trees receive equivalent
mirrors. Concurrent A* candidates are dispatched round-robin across replicas.
After every serial commit, changed current-tree segments are copied to every
replica before the next speculative wave starts.

For a query capsule `q` and obstacle capsule `s`, CUDA evaluates an inflated
threshold. A device `false` can certify

\[
\operatorname{dist}(q,s) \ge
(r_q+r_s)(1-\epsilon)(1+\delta)+\eta,
\]

where `delta` and `eta` are the declared relative and absolute screening
guards. A device `true` is ambiguous and invokes the exact continuous CPU
predicate. Local-tree and external artery/vein screens must both be negative
before an A* edge avoids CPU collision evaluation. Direct paths, final
precommit, and final whole-network audits remain exact CPU operations.

Replication trades device memory for concurrency and simple epoch semantics.
It is appropriate while every GPU can hold current and external segment
mirrors. A future out-of-core design must preserve the complete-obstacle
negative certificate; silently omitting a shard would be invalid.

### Bounded multiscale terminal refinement

The global route graph has a 1.6 mm block stride in the current heart
configuration, whereas the myocardial domain is resolved on 0.4 mm voxels and
the prescribed terminal diameter is 8 µm. The global graph is retained for
tractable whole-heart routing. If and only if all direct coarse connectors
fail, construction creates a finite local multiscale graph; it does not move,
repair, or append geometry after acceptance.

Let the prescribed endpoint be `t`, the configured terminal connector limit
be `R`, the voxel cell at index `i` be the closed axis-aligned box `V_i`, and
the base voxel spacing be `h`. The local voxel set is exactly

\[
L(t,R)=\{i: V_i\cap B(t,R)\ne\varnothing\}.
\]

The implementation evaluates this sphere/box intersection by clamping `t` to
`V_i` and comparing the squared distance with `R^2`. Consequently it does not
silently change `R`. A retained voxel center may lie outside `B(t,R)` by at
most `||h||_2/2`; that is the explicit lattice discretization envelope. Global
vertex portals themselves must still satisfy `||p-t||_2 <= R`; crossing-edge
goals connect through their exact boundary transition.

Within `L`, the graph uses deterministic 26-neighbor edges. A diagonal is
allowed only when the intervening face-neighbor voxels required by that
diagonal are myocardial voxels, followed by the ordinary exact voxel-DDA
segment audit.

A vertex-only interface is not conforming: a coarse graph edge can intersect
`B(t,R)` while both endpoints lie outside it. Every such graph edge therefore
contributes the exact line/sphere transition for each outside endpoint. The
outside endpoint remains the global A* goal; its partial coarse edge and every
local continuation are screened exactly.

Terminal and exchange scales can also be much smaller than the stride-1 voxel
lattice. Let the candidate terminal radius be `r`. A target-centered Cartesian
escape hierarchy starts at `s_0 = 2r`, doubles its spacing by level, uses a
deterministic 26-neighbor `[-4,4]^3` stencil at each level, and is clipped to
`B(t,R)`. Adjacent levels share integer-keyed nodes exactly. Nearby
interface/escape and escape/voxel chords are proposed only within the fixed
local link bound `2 max(h)`. Omitting interface/escape chords is invalid: two
legal vertices can be micrometres apart while their shared 400 µm voxel center
lies across an arterial capsule.

Dijkstra minimizes

\[
J(\pi)=\sum_{(u,v)\in\pi}\|x_u-x_v\|_2
\]

over this finite graph. Ties use stable node order. The selected connector
ends at the unmodified prescribed endpoint and is then subjected to the same
exact serial domain, same-vein finite-radius capsule, external artery/vein
capsule, outlet-access, and self-clearance predicates as every other proposed
branch. Thus refinement improves local search completeness but cannot turn an
infeasible vessel into an accepted one by weakening a physical constraint.

All local candidate edges are accumulated into contiguous batches. The
same-tree and external artery/vein broad phases use the replicated CUDA pools;
concurrent venous proposals dispatch in deterministic round-robin order over
all four permitted devices. A GPU positive is rechecked by the exact CPU
predicate, a conservative negative can certify only the broad phase, and the
chosen path is revalidated on the CPU during serial precommit. The local result
is cached only across branchpoint alternatives for the same prescribed site
and immutable speculative snapshot.

The voxel graph is bounded by `O(prod(2R ./ h + 3))` nodes. The escape hierarchy
has at most `1 + ceil(log2(R/(2r)))` levels and at most 729 nodes per level
before clipping. The coarse interface is a finite subset of the fixed global
graph. The fallback is materialized only after coarse failure, avoiding both a
whole-heart terminal-scale graph and an unbounded snap-radius retry.
Checkpoint algorithm version 23 records
`conforming_edge_stitched_graded_cartesian_escape_v7`; checkpoints created by
earlier policies fail closed instead of resuming under changed search
semantics.

On 2026-07-27, the initial strict validator compared CPU refinement with four
consecutive GPU-pool calls. The accepted 512-bed heart run completed all
venous terminals and recorded 1,685,234 venous GPU capsule pairs.

The denser 2,048-bed experiment then falsified three discretization assumptions:
vertex-only coarse/fine portals, voxel-center connectivity at terminal scale,
and a 1.5 mm connector bound for a 1.6 mm route graph. A read-only checkpoint
radius ladder held all physical predicates fixed: the last trapped venous
target had zero reachable coarse goals at 1.5 mm and 41 at 1.6 mm. The accepted
configuration uses exactly one global graph stride, 1.6 mm. The final strict
four-GPU validator screened 37,811 terminal-refinement pairs per replica trial
and returned CPU-identical portals, costs, and paths. The accepted 2,048-bed
run completed 2,048 venous terminals, screened 196,218,454 venous collision
pairs, and passed the independent export audit with zero predicted
cross-network overlaps. See
`full-vascular-benchmark-2048-2026-07-27.md` for the complete falsification and
evidence chain.

## Route and failure caches

One preparation reuses a blocked-edge cache across equivalent branchpoint
alternatives. Terminal routes use one cache per prescribed bed, and root
alternatives share a root-search cache. Successful graph routes are keyed by a
SHA-256 digest of exact source nodes, goal nodes, connector costs, target,
radius, and turn penalty. A cached success is screened again before use.

Failed-route reuse is enabled only for preparation-local contexts whose tree,
radius, external obstacles, and outlet predicate are unchanged. Obstacle
growth is monotone, so a proved disconnection remains disconnected. If a
future growth law decreases an obstacle radius, failure and blocked-edge
caches are invalidated. Complete SHA strings, not truncated filenames, are the
scientific identities.

Fixed-XCAT exit distances used during one root-source discovery have the same
tree, anchor, radius, and graph-node inputs when generic nearest-node paging
revisits an earlier node. Their exact continuous-capsule result is therefore
cached by full graph-node identity for that call only. The underlying
line-capsule interval is evaluated allocation-free as the scalar minimum and
maximum of its two spherical-cap intervals and cylindrical interval. This is
algebraically identical because a capsule is convex and its intersection with
a line is one interval; it changes neither the accepted source set nor the
finite-radius equation.

### Nonconvex-domain route-prefix trimming

The closest Euclidean projection of a branch anchor onto a later route edge is
not necessarily connected to the anchor through myocardium: a straight chord
can cross a cavity or leave a nonconvex shell. Planned construction now accepts
that prefix shortcut only when the same densified voxel-DDA representation used
by commit is admissible. If it is not, the original graph route is retained
when that route passes the exact audit. Thus the choice is the shortest tested
topology-preserving alternative; neither the myocardial mask nor the boundary
predicate is weakened.

## Incremental exact checkpoints and streamed export

Checkpoint schema 5 separates:

- one immutable contract shard containing the fixed-anatomy reference,
  prescribed beds, domain hash, and numerical contract;
- one root-tree base written after simultaneous root construction;
- content-addressed monotone tree-append shards;
- content-addressed site-permutation shards; and
- small dynamic records containing compact pending ranges, completion bits,
  counters, and shard hashes.

After roots, planned construction appends one vertex per segment and never
changes an earlier planned segment. Existing aggregate subtree loads were
assigned prospectively. A delta therefore stores only appended vertices,
their subtree loads, and appended segment fields. Resume reconstructs parent,
incoming-segment, and child arrays from the segment relation and runs the
topology audit. Every referenced shard is SHA-256 checked. Missing, reordered,
discontinuous, or modified shards fail closed.

The vascular and perfusion-bed CSV writers stream rows directly to an open
file; they do not construct a second in-memory table. The checkpoint layout
makes total tree bytes approximately linear in final tree size rather than
tree size multiplied by checkpoint count.

## Determinism and future implications

For fixed inputs, Julia version, visible device set, thread count, batch size,
and configuration, proposal and commit order are deterministic. GPU completion
timing cannot change selection order because results return to original slots.
Changing batch size can change morphology: a later independent proposal may
retain a legal route selected from a frozen batch snapshot rather than the
route serial greedy construction would select after an earlier commit. Both
paths satisfy the same hard physics and biology, but they are different
numerical policies and cannot share a checkpoint chain.

The checkpoint contract records `gpu_device_count` and
`speculative_batch_size`. Production reports must include preparation,
conflict, commit, GPU-pair, deferral, and checkpoint timings. No production ETA
should be extrapolated from a serial run or a batch too small to use all
devices.

The current variable-radius proposal conflict graph uses the exact CPU sweep.
GPU work covers the much larger A* edge-versus-current-tree and
edge-versus-external-network screens. A future GPU proposal broad phase is safe
only if device negatives are conservative and CPU exact revalidation remains
the commit authority.
