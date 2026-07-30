# GPU-Certified Route Fields and Shared Murray Forests

Date: 2026-07-29  
Status: version-38 route kernel active; shared-forest construction prototype

## Failure that motivated the change

The one-GPU 512-bed RCA benchmark completed all 112 root-territory shards but
failed before mutation because no pairwise-clear choice existed in the retained
root-route pools. A read-only exact diagnostic found:

- 203 singleton root groups and 1,624 retained candidates;
- 1,312,192 candidate-pair capsule checks;
- 32 universally incompatible group pairs involving 23 groups in six
  connected components;
- 36,018 prospective depth-one audits;
- zero GPU-screened pairs during the terminal refinement that produced the
  final singleton pools; and
- only 0.116 seconds in the exact global selector.

The selector was not the bottleneck. The dominant work was repeated CPU route
generation and look-ahead auditing. More importantly, keeping only independent
one-demand roots made two demands that need the same myocardial corridor look
like mutually colliding vessels. Increasing a tolerance or accepting an
overlap would be physically invalid. The constructive alternative is to test a
shared load-bearing conduit and split it prospectively.

## Minimum-work reason for shared conduits

For `n` equal-flow terminal units and diameter `d`, the implemented normalized
transport-plus-maintenance work per unit length is

```math
j(n,d)=n^2(d_t/d)^4+2(d/d_t)^2.
```

Under cubic Murray scaling, `d=d_t n^(1/3)`, and therefore

```math
j(n,d(n))=3n^{2/3}.
```

Because `n^(2/3)` is concave,

```math
(n_1+n_2)^{2/3}<n_1^{2/3}+n_2^{2/3}
```

for positive `n_1,n_2`. A shared proximal conduit can therefore reduce the
declared work while retaining exact flow conservation. This is the same
concave-flow structure behind Gilbert arborescence and branched-transport
models; it does not authorize arbitrary merging. The attachment, downstream
split, final Murray radius, domain, and capsule constraints must all pass
prospectively. The physical basis remains Murray's original minimum-work model
([Murray, 1926](https://doi.org/10.1085/jgp.9.6.835)); the global combinatorial
analogy is the minimum Gilbert arborescence problem
([Brazil et al.](https://arxiv.org/abs/0909.4270)).

## GPU shortest-path field

The route graph is stored as deterministic outgoing and incoming CSR arrays.
For nonnegative edge cost `w(u,v)` and off-graph connector seeds `(s,c_s)`, the
GPU computes labels by double-buffered Bellman--Ford waves:

```math
d^{k+1}(v)=\min\left(d^k(v),
                 \min_{(u,v)\in E}[d^k(u)+w(u,v)]\right).
```

Every wave reads an immutable label buffer and atomically minimizes a separate
next buffer. It scans all finitely labelled vertices, so correctness does not
depend on a lossy compact queue or an activity marker. Forbidden collision
edges are represented by an exact directed-edge mask. Multiple source and goal
connector costs are part of the objective, not added after route selection.

The earlier in-place and compact-frontier experiments were rejected by the
certificate. They intermittently missed one propagation on the full graph.
No tolerance was widened; the implementation was replaced with the
double-buffered full sweep.

## Complete CPU certificate

The GPU never authorizes a route. The CPU reconstructs predecessors from the
incoming CSR and verifies all of the following:

1. every seed obeys `d(s) <= c_s`;
2. every enabled edge obeys the Bellman inequality
   `d(v) <= d(u) + w(u,v)`;
3. every finite non-seed label has an enabled predecessor with
   `d(v) = d(p(v)) + w(p(v),v)` to the declared numerical tolerance;
4. every predecessor label is strictly smaller; and
5. every zero-predecessor finite node is a declared seed whose label equals
   its connector cost.

The Bellman inequalities make each label a lower bound on every feasible
source-to-node path. The strictly descending, tight predecessor chain realizes
the reported label as an actual path from a seed. The two inequalities prove
global shortest-path optimality. Directed incoming rows are retained so the
proof does not silently assume a symmetric graph.

## Shared forest and Murray load certificate

The prototype takes certified predecessor paths for many outlet portals and
forms their union. Processing active nodes in descending certified distance
accumulates integer terminal load toward the sources:

```math
n(v)=b(v)+\sum_{u:p(u)=v}n(u),
```

where `b(v)` is local portal demand. Each active edge `(p(v),v)` receives its
prospective final diameter `d(n(v))` before any geometry can be committed. The
forest audit checks:

- every outlet reaches a declared source;
- predecessor labels strictly decrease, so the active graph is acyclic;
- local flow conservation at every active node;
- equality of total source and terminal load;
- positive geometric edge length; and
- Murray diameter and normalized work evaluated from the final edge load.

An outlet portal may lie on another path. It represents a side outlet plus a
continuing graph conduit, not an internal degree-one terminal. The eventual
off-graph terminal connector remains a separate daughter.

The prototype is not yet a collision-accepted vascular construction. It must
still resolve high-degree graph nodes into prospective minimum-work junctions,
screen load-dependent radii, attach to fixed XCAT segments, and pass the exact
serial topology/domain/capsule transaction.

## Measured result on the heart route graph

The strict validator exposed exactly physical GPU 0, verified the CUDA UUID
against the immediately adjacent NVML preflight, and used the preserved heart
graph with 88,062 nodes and 1,719,684 directed edges.

| Measurement | Result |
|---|---:|
| GPU full field | 0.02337 s |
| CPU Dijkstra reference | 0.26830 s |
| Measured primitive speedup | 11.48x |
| GPU relaxation waves | 78 |
| Maximum absolute distance error | 0 |
| Weighted-source maximum error | 0 |
| Bellman/path certificate | valid |
| Weighted field including CPU certificate | 0.05379 s |
| Blocked-edge connector optimum vs CPU | identical |

This is a primitive benchmark, not an end-to-end production speedup. Version
38 now uses the cached heart CSR and this certified GPU route field for large
exact terminal connector searches inside conflict-based routing. CPU-only and
small-graph cases retain the existing A* path. Old root shards are not resumed
because the algorithm contract changed.

The same validator then assembled a read-only shared forest from all 203 RCA
outlet portals and all 1,624 preserved anchor alternatives in the failed
checkpoint:

| RCA forest diagnostic | Result |
|---|---:|
| Unique graph source portals | 143 |
| Active selected sources | 75 |
| Independent path-edge traversals | 2,646 |
| Unique forest edges | 1,337 |
| Shared-edge reduction | 49.47% |
| Largest resolved source load | 58 beds |
| Largest graph branch degree | 4 |
| Largest prospective Murray diameter | 2.565 mm |
| Route-field solve plus certificate | 0.0900 s |
| Forest load/work assembly and audit | 0.4684 s |
| Flow-conservation audit | valid |

This directly demonstrates that the restricted independent-route formulation
was duplicating roughly half of the graph-edge traversal in the RCA test. It
does not yet validate those 1,337 edges as vessels. In particular, the nearest
graph approximations had a maximum fixed-anchor connector of 3.987 mm and a
terminal-connector p95 of 1.191 mm; production construction must use the
existing exact source/terminal portal sets, not those diagnostic nearest-node
connectors. Degree-four graph nodes must also be resolved prospectively rather
than exported as assumed coronary junctions.

## Next performance steps without changing acceptance

1. Keep outgoing CSR, edge keys, labels, and work buffers resident on the one
   authorized GPU so repeated fields upload only seeds and newly forbidden
   edges.
2. Replace the full-sweep reference with deterministic delta/radius stepping
   for the common case, but accept its result only through the same complete
   certificate. The full sweep remains the correctness fallback.
3. Batch independent source/goal and conflict-based-search states so one launch
   serves hundreds of connector problems.
4. Build conservative GPU edge masks by Murray load/radius class. GPU negatives
   may certify clearance; positives receive exact CPU capsule checks.
5. Optimize shared-forest junctions under the same normalized work, resolve
   high-degree nodes prospectively, and reaccumulate loads after every proposed
   topology change.
6. Commit only a deterministic nonconflicting batch; serial CPU topology,
   Murray, domain, XCAT, artery/vein, outlet-access, and self-clearance checks
   remain authoritative.

The shared laboratory rule remains one immediately preflighted physical GPU
per run. GPU concurrency here means many construction candidates on that one
device, not reserving all GPUs.

## Claim boundary

The route field proves a discrete graph optimum and the forest proves discrete
load conservation. Neither proves that unresolved vessels follow those paths
in the XCAT subject. A near-0.5 mm centerline-coverage p95 is a spatial sampling
metric, not vessel-localization error. Production acceptance still requires
arterial/venous capsule, topology, Murray, morphometry, resistance, closed-flow,
coverage, and provenance audits described elsewhere in this documentation.
