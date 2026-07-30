# Single-GPU Fine-Voxel Route Forest

Date: 2026-07-29  
Status: implemented and full-heart primitive validated; production mutation not yet enabled

## Why this replaces per-branch A*

The 2,545,000-site level-synchronous heart benchmark produced about 3.74
million straight hierarchy edges. Exact prospective domain and capsule checks
marked 534,807--564,096 edges for constrained routing, depending on portal
ownership. Running one A* search per rejected edge would repeat nearly the
same local myocardial searches hundreds of thousands of times. That scaling
failure, rather than Murray junction generation, was the source of the earlier
week-scale extrapolation.

The implemented alternative treats the retained six-face myocardial mask as
one compact unweighted graph. It computes a multi-source route field once and
reuses its predecessor forest for every local connector. It does not relax a
physical tolerance or accept a crossing.

## Compact graph

Let `M` be the set of foreground voxels and let `L(v)` be the dense linear mask
index of active voxel `v`. Two active voxels are adjacent only when they share
one face. The implementation stores:

- one dense `Int32` lookup from mask-linear index to active identifier; and
- one compact `Int32` inverse from active identifier to mask-linear index.

Per-node route arrays therefore scale with `|M|`, not the 172,283,800-voxel
bounding box. The current heart mask contains 4,251,593 foreground voxels and
24,632,350 directed six-face adjacencies.

## GPU breadth-first proposal

For source set `S`, the desired unweighted geodesic label is

```math
d(v)=\min_{s\in S}\operatorname{dist}_{6}(s,v).
```

One CUDA frontier wave atomically changes an undiscovered neighbor from
`INT_MAX` to `k+1`. A successful compare-and-swap appends that neighbor to the
next frontier exactly once. Parent identifiers are deliberately not chosen on
the device; concurrent atomic order therefore cannot change topology.

This is a route proposal, not GPU scientific authority.

## Complete CPU certificate

For every active voxel, the CPU checks:

1. each declared source has label zero;
2. every other active voxel has a finite positive integer label;
3. every directed six-face edge satisfies
   `d(v) <= d(u) + 1`; and
4. every non-source has at least one neighbor with label `d(v)-1`.

The Bellman inequality implies that the reported label is no greater than the
length of any source-to-voxel path. The strictly descending predecessor chain
chosen from condition 4 realizes a path of exactly that length. The two bounds
prove equality with the shortest six-face path. Among all valid predecessors,
the lowest active identifier is selected, giving deterministic CPU topology
independent of CUDA scheduling.

Integer downstream bed loads are then accumulated in decreasing distance:

```math
n(v)=b(v)+\sum_{u:p(u)=v}n(u).
```

Strict hop descent proves acyclicity, and the audit requires total source load
to equal total terminal load. Murray diameters can consequently be evaluated
from final integer loads before a routed segment is proposed. This retains the
same flow-diameter hypothesis and sensitivity requirements described in
[closed-coronary-gpu-architecture-2026-07-28.md](closed-coronary-gpu-architecture-2026-07-28.md).

## Route-certified portal ownership

The earlier benchmark grouped terminals by Euclidean nearest coarse graph
node. That is a useful seed but does not itself prove a path through tissue.
The new `certified_voxel` mode assigns each terminal to the source reached by
its CPU-certified predecessor chain. A GPU integer sort only groups immutable
`(source, terminal)` keys; decoded ownership is checked on the CPU.

Every portal group now has a constructive six-face path. This reduces the
measured portal grouping time and supplies a reusable fallback scaffold. It
does not yet authorize materializing a voxel staircase as a vessel. Final
finite-radius capsules, fixed XCAT attachment, branchpoint resolution, and
artery/vein exclusion still have to pass prospectively.

## Full-heart measurements

All measurements used only physical GPU 0, UUID
`GPU-1228f1a1-120f-b54c-5323-928fcbfc147b`. No other GPU was made visible.

### Fine route field

| Measurement | Result |
|---|---:|
| Dense mask voxels | 172,283,800 |
| Foreground voxels | 4,251,593 |
| Coarse-graph source voxels | 88,062 |
| GPU frontier waves | 7 |
| Maximum hop distance | 6 |
| GPU field plus complete CPU certificate | 0.3063 s |
| Independent CPU BFS plus certificate | 0.5428 s |
| GPU/CPU distances | exactly equal |
| GPU/CPU deterministic predecessors | exactly equal |

Loading all 2,545,000 terminal demands through the field took 0.1806 seconds.
The union contained 3,066,577 voxel edges, reached 87,949 active sources, had a
maximum local source load of 61 beds, and conserved all 2,545,000 load units.

### Integrated hierarchy fixture

With BCC terminals, certified voxel portals, final-load Murray geometry, exact
voxel-domain checks, same-level capsules, and prior-level capsules enabled:

| Measurement | Result |
|---|---:|
| Terminals | 2,545,000 |
| Active portals | 87,949 |
| Emitted hierarchy edges | 3,744,043 |
| Total measured fixture time | 45.05 s |
| Fine map + field + terminal map + load forest | 1.00 s |
| Portal grouping | 1.379 s |
| Morton ordering | 1.549 s |
| Hierarchy, junctions, domain and capsule screens | 27.852 s |
| Constrained edges retaining a certified fallback scaffold | 564,096 |

This is an in-domain geometry fixture, not an accepted artery--vein export.
It does establish that local route construction no longer requires hundreds
of thousands of serial graph searches.

This table is the preserved pre-redesign baseline. The later global
proposal-graph and safeguarded Murray implementation reduced the same
full-heart construction core to 24.619 seconds without changing the terminal
sequence or acceptance tolerances; see
[gpu-global-hierarchy-redesign-2026-07-29.md](gpu-global-hierarchy-redesign-2026-07-29.md).

## Coverage result and meaning

The BCC set used 2,544,926 retained lattice sites and 74 deterministic
farthest-voxel supplements at a 0.597892 mm cubic-cell spacing. An independent
deterministic quadrature used four subvoxel points in every foreground voxel:
17,006,372 audit points in total.

| Coverage measurement | Result |
|---|---:|
| p50 center distance | 0.23464 mm |
| p95 center distance | 0.30581 mm |
| maximum quadrature distance | 0.62457 mm |
| configured p95 gate | 0.5 mm |

The p95 gate is met for the sampling geometry. The GPU calculation was checked
against 8,192 deterministic CPU queries; the largest squared-distance
difference was about `3.09e-16 cm^2`.

This is a spatial support metric, not a claim that unmeasured coronary vessels
are localized to 0.306 mm. The supplied XCAT phantom has no distal-vessel
ground truth or subject-specific perfusion measurement.

## Rejected GPU experiment

Clipped-BCC lattice counting was also moved to CUDA and made bitwise-equivalent
to the CPU point sequence. It was rejected from the active path because it was
slower at both the 100,000-point test and the full workload: the 172-million-
voxel lookup traffic and launch overhead outweighed the integer arithmetic.
The measured full sampler changed from about 13.19 seconds to 13.55 seconds in
matched first-call runs. This code was removed rather than retained as an
unmeasured or cosmetic offload.

## Remaining production work

Before the optimized backend can replace the current production constructor:

1. Materialize constrained hierarchy edges through the certified scaffold
   while merging shared conduits and recomputing final downstream loads; do not
   emit overlapping independent copies of one route.
2. Connect active portals to the immutable LAD, LCX, RCA, and venous XCAT
   trunks with the already certified weighted coarse route forest.
3. Resolve graph and voxel nodes with more than two daughters into prospective
   finite-length Murray junctions; coincident or zero-length binaryization is
   forbidden.
4. Construct arteries first, rasterize their final-radius capsules, and build
   the venous field against that immutable obstacle state. Endpoint exchange
   collars are explicit exemptions; general artery/vein overlap is not.
5. Materialize `GrowthTree`/FlowSim data incrementally, write sharded
   checkpoints, and run topology, radius-aware domain, fixed-anatomy,
   morphometry, resistance, closed-flow, and export audits.

Until those gates pass, the defensible runtime statement is that spatial site
generation, ownership, local route fields, load aggregation, Murray proposals,
and current straight-edge screens take seconds on one GPU. A final production
ETA must be based on the remaining fixed-anatomy and paired-network
materialization benchmark, not on the obsolete serial-A* estimate.
