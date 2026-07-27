# GPU Construction Architecture

## Parallel Work

For a frontier batch, proposals are independent until one changes the tree.
The current implementation therefore performs these high-volume operations in
GPU-assisted batches:

1. update distance from all tissue points to accepted centerlines;
2. screen route edges against the persistent segment mirror;
3. screen graph-source connectors from a candidate anchor against unchanged
   nonlocal obstacles;
4. screen candidate paths against unchanged post-Murray obstacles;
5. screen both the current tree and immutable external artery/vein trees with
   replicated per-device mirrors;
6. select a deterministic nonconflicting proposal set.

The generic equal-radius growth path has a CUDA proposal-conflict kernel. The
active prospective coronary hierarchy has variable-radius parent and terminal
components and currently builds that smaller proposal conflict graph with an
exact CPU AABB sweep. Its dominant A* edge-versus-tree and
edge-versus-external-network screens are distributed across the configured
CUDA replicas. See
[concurrent-multigpu-hierarchy.md](concurrent-multigpu-hierarchy.md).

The conflict relation is

$$
C_{ij}=1
\quad\Longleftrightarrow\quad
\min_{e\in P_i,f\in P_j}\operatorname{dist}(e,f)
<(r_i+r_j)(1-\varepsilon),
$$

or the proposals share the same mutable anchor. CUDA uses conservative
inflation so a negative result can certify clearance; a positive result is
confirmed by the exact CPU predicate.

The same one-sided rule governs source connectors. For connector capsule $q$
and existing segment capsule $s$, CUDA may certify

$$
\operatorname{dist}(q,s) \ge (r_q+r_s)(1+\varepsilon),
$$

but a possible collision is returned to the CPU continuous-distance predicate.
Segments local to the selected anchor are also checked on the CPU because they
participate in legal parent contact and require topology-aware exclusions.

## Tapered Distance Refresh

Frontier selection is a batched approximation to greedy farthest-point
sampling. A frozen distance field permits parallel proposal preparation, but a
batch that is a large fraction of the remaining terminal budget can allocate
several outlets using obsolete coverage priorities. This matters most near the
fixed-count endpoint, where later branches cannot correct a poor allocation.

Let $B$ be the normal per-tree frontier batch, $R_t$ the remaining terminal
budget at round $t$, $k$ the configured refinement horizon, and $b_{\min}$ the
minimum useful GPU batch. The number selected before the next exact distance
refresh is

$$
b_t = \min\!\left(B, R_t,
    \max\!\left(b_{\min},\left\lceil\frac{R_t}{k}\right\rceil\right)\right).
$$

Setting $k=0$ recovers a fixed batch. For $k>0$, large runs continue at $B$
until only about $kB$ terminals remain, then progressively refresh the GPU
distance field. The terminal geometry is still committed by the exact serial
transaction. This schedule changes only when the next tissue frontier is
chosen; it does not move, repair, prune, or subdivide an accepted vessel.

## Prescribed Outlet Plan

The active 8 um reference workflow fixes a BCC outlet set before routing and
uses the batched distance field only to order unserved sites. Prescribed-site
construction uses deterministic farthest-first greedy k-center ordering;
unplanned coverage growth also retains farthest-first selection. Planning points
are not coverage observations. CUDA first computes the guarded nearest-site
partition of a separate audit quadrature and rejects a plan whose p95 cannot
satisfy the declared gate. During construction, every committed route must add
one terminal at its prescribed site.

Because all sites are eventually constructed, stale within-batch priorities can
change morphology and runtime but cannot remove a demand unit from the plan.
P95 stall stopping is disabled for this mode; exhaustive infeasibility or exact
completion is required. Boundary-count BCC completion uses deterministic
greedy farthest-point updates on the CPU before growth. That planning stage is
small relative to route construction and is separately timed; GPU acceleration
begins with the independent nearest-site certificate.

## Adaptive Source Selection

`gpu_source_offload_mode = "adaptive"` selects a backend from recent
GPU-eligible work only. Let $C$ be the last at most 16 eligible CPU source-call
times and let $\widetilde t_C$ be their lower median. CUDA is trialed after at
least eight observations when

$$
\widetilde t_C \ge t_{\mathrm{activate}}.
$$

The trial uses eight GPU calls. With lower-median GPU time
$\widetilde t_G$, the GPU remains selected only when

$$
1.05\,\widetilde t_G < \widetilde t_C.
$$

Lower medians prevent a single startup/JIT outlier or a single unusually cheap
fixed-anatomy query from controlling the run. A rejected trial clears the CPU
window and may be attempted again after the growing tree makes collision work
more expensive. `"always"` skips timing selection but retains the same
conservative CUDA screen and CPU authority.

## Serial Authority

Topology mutation remains ordered because accepted proposal $i$ changes the
parent counts, radii, collisions, and anchor validity seen by proposal $i+1$.
Each selected proposal therefore enters an exact ranked transaction:

1. revalidate the anchor and route;
2. split the anchor segment if needed;
3. append the new path;
4. propagate terminal counts and Murray diameters;
5. check all affected finite-radius collisions and fixed capacity;
6. commit, or restore every changed array and test the next prepared candidate.

The alternatives are ordered by the declared construction objective. They are
not repair routes generated after failure. They were independently routed and
screened against the same pre-transaction tree, and the serial authority still
revalidates each one against all earlier accepted proposals.

This serial boundary is mathematical dependency, not a reason for all proposal
work to run on the CPU. The design goal is to make transactions short while
moving independent search and screening to the GPU.

## Current Limitation

A* queue expansion, candidate orchestration, the variable-radius proposal
conflict sweep, and bounded analytic branchpoint refinement remain CPU work.
Independent route preparations now issue concurrent collision batches across
replicated devices, but routing is not fully device-resident. Minimum-work
evaluation traverses only the selected anchor's ancestors and is too small and
irregular to justify a separate kernel. GPU speed claims must be based on
measured preparation, conflict, commit, and device-pair timings from the same
construction policy and visible device set, not a linear ETA.
