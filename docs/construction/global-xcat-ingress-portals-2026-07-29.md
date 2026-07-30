# Short XCAT ingress portals with whole-cluster GPU handoff

Date: 2026-07-29  
Status: historical algorithm version 46 geometry and handoff record;
22,231/22,231 local tests accepted. Its unbounded zero-gap selector was
superseded by version 47 after the real RCA CSP remained in proof search for
more than 3 h 16 min; see
[certified-gap-root-assignment-2026-07-29.md](certified-gap-root-assignment-2026-07-29.md)

## Why version 45 failed

The preserved 512-bed RCA run
`coronary_full_vascular_benchmark_512_gpu_global_v45_20260729_162154`
did not stall in the exact root selector. It constructed the positive-radius
heart domain, assigned 203 RCA beds to 112 fixed-segment territories, and
proved that its finite pool of long root routes was infeasible:

| Quantity | Initial root problem |
|---|---:|
| Territories | 112 |
| Retained candidates | 896 |
| Distinct continuous fixed-segment anchor points | 434 |
| Distinct first route points | 331 |
| Broad-phase candidate pairs | 11,028 |
| Exact route-capsule conflicts | 4,668 |
| Shared fixed-segment pairs eligible for commit-time rebase | 1,147 |
| Maximum territories using one exact route point | 6 |
| Candidate groups emptied by exact reduction | 1 |
| Search nodes before infeasibility proof | 0 |

The empty group was RCA fixed segment 114. Splitting every source territory
to singleton demand increased the problem to 203 groups and 1,624 candidates
but did not create a feasible assignment. The run failed closed and left its
log and checkpoints intact.

Continuous ports had already removed the earlier sampled-vertex artifact: all
896 alternatives were segment anchors rather than forced vertex anchors. The
remaining problem was structural. Each root alternative independently routed
from XCAT anatomy to a territory centroid or provisional bifurcation. Many of
those paths traversed the same coarse myocardial corridor, so the collision
model correctly rejected them as distinct overlapping lumens. Demand
refinement could not fix a corridor that should have been represented once as
a shared proximal vessel.

This interpretation is consistent with the preserved RCA route-forest
diagnostic: 2,646 independent path-edge traversals collapsed to 1,337 unique
forest edges, a 49.47% shared-edge reduction. It is also consistent with the
minimum-work consequence of Murray scaling rather than an overlap tolerance
problem.

## Physical construction boundary

For a cluster carrying `n` equal terminal flows, the prospective diameter is

```math
d(n)=d_t n^{1/\gamma},
```

with the configured distal diameter `d_t` and Murray exponent `gamma`. The
normalized transport-plus-maintenance work density used by the constructor is

```math
j(n,d)=n^2\left(\frac{d_t}{d}\right)^4
       +2\left(\frac{d}{d_t}\right)^2.
```

At `gamma=3` and `d=d(n)`, `j=3n^(2/3)`. Since `n^(2/3)` is concave for
positive `n`, one load-bearing proximal conduit is cheaper than multiple
coincident independent conduits. That result motivates shared construction;
it does not permit geometric overlap or a posteriori merging. Murray's law is
used as a declared constrained hypothesis, following
[Murray (1926)](https://doi.org/10.1085/jgp.9.6.835), and remains subject to
the coronary scaling uncertainty documented in the research basis.

The fixed XCAT centerlines represent supplied major anatomy. Version 46 gives
the root stage only one job: construct a short, final-radius connector from a
continuous point on a fixed XCAT segment to a legal myocardial route-graph
portal. It does **not** preconstruct the downstream territory corridor. The
complete GPU-global hierarchy owns that corridor and all subsequent splits.

## Version-46 algorithm

For each fixed-segment territory with demand `n`:

1. Generate the existing bounded continuous XCAT side-root anchors without
   moving or resampling the accepted fixed centerline.
2. For each anchor, enumerate the nearest `k` legal myocardial graph portals;
   the production and 512-bed benchmark configurations currently declare
   `k=4`.
3. Treat the single anchor-to-portal segment as a capsule of final radius
   `r=d(n)/2`. Reject a zero-length connector.
4. Require the existing zero-physical-gap XCAT-exit contract plus its explicit
   half-voxel-diagonal representation margin, positive-radius voxel-domain
   containment, fixed-tree clearance, opposite-role clearance, protected
   outlet access, and self-clearance.
5. Give each certified connector objective

   ```math
   J_{\mathrm{ingress}}=j(n,d(n))\,L_{\mathrm{ingress}}.
   ```

6. Build the exact root-candidate conflict graph and select one pairwise-clear
   candidate per territory with the existing exact binary Float64 objective,
   dominance, arc consistency, component factorization, and deterministic
   CPU branch-and-bound authority. The GPU may certify broad-phase negatives;
   exact CPU predicates decide every possible collision.
7. Serially commit the selected short connectors. Increment every affected
   fixed ancestor by exactly `n` terminal units and rebase distinct ports on a
   shared measured-resistance XCAT segment without changing its geometry.
8. Submit **one unsplit pending cluster containing all `n` prescribed sites**
   at the committed portal. Do not submit two independently routed root
   daughters.
9. Construct the complete shared binary Murray hierarchy through the global
   GPU backend. All straight and routed descendants receive final load-derived
   radii before the complete domain, fixed-tree, artery/vein, protected-outlet,
   nonincident-capsule, and connected-lumen angle/arclength certificates.
10. Materialize only an all-selected hierarchy, then recompute topology and
    terminal loads once. Any exhausted conflict wave, disconnected prescribed
    owner, or failed exact certificate aborts before descendant mutation.

The serial speculative backend retains its prior long root and depth-one
preflight behavior. The short-ingress rule is specific to the backend that can
certify the complete downstream hierarchy.

## Load and topology invariant

Let a committed ingress connector carry cluster `S` with `|S|=n`. The root
transaction adds `n` to the fixed ancestor chain and stores `n` on the ingress
connector. The one pending GPU group contains every member of `S` exactly
once. In the generated binary hierarchy, each edge load is

```math
n_e=\sum_{c\in\operatorname{children}(e)} n_c,
```

and each leaf has load one. Induction from the leaves gives load `n` on the
first descendant edge. Therefore the XCAT ancestor, ingress connector, and
global subtree agree at their interface; no demand is duplicated or lost.

A rooted binary hierarchy from an existing portal to `n` terminal leaves has
`2n-1` descendant cluster records. The implementation records that count and
the `whole_selected_root_cluster` handoff in checkpoints and output metrics.
Regression tests additionally pack one four-site root group and prove a
single portal, a single group, and four unique original site identities.
The complete local suite accepted 22,231 of 22,231 tests in 5 min 19 s.

The adjacent remote gate exposed only approved physical GPU 0 (RTX 4090,
UUID `GPU-1228f1a1-120f-b54c-5323-928fcbfc147b`). The exact root-CSP fixture
screened 4,096 broad-phase pairs, returned 512 conservative GPU positives,
revalidated all 512 on the CPU, reproduced 512 exact conflicts, and selected
the same exact Float64 minimum as the CPU reference. The v46 measurement was
1.032 ms for the GPU-screened solve versus 1.396 ms for the CPU fixture. This
small case is a correctness gate, not an end-to-end speedup claim.

The artery and vein trees may have terminal leaves internally, but accepted
export is not an open-ended circulation. Every paired arterial and venous
interface is joined by the declared microvascular exchange graph, and the
closed-flow audit rejects dangling internal nodes or missing exchange paths.

## What this changes computationally

The old root stage solved hundreds of long, largely redundant A* or route-field
problems and then asked the CSP to keep those independent paths disjoint. The
new root stage screens short local connectors in parallel. Long-distance
routing and shared-conduit construction occur once in the batched global GPU
hierarchy, where final Murray loads are known and conflict waves can reroute
many implicated edges together.

This is an algorithmic change, not a relaxed tolerance:

- no collision, domain, XCAT-gap, Murray, topology, or outlet threshold is
  widened;
- the fixed XCAT geometry remains immutable;
- version-46 root choice requested an exact finite-candidate minimum for the
  declared ingress objective; version 47 instead records a fail-closed integer
  optimality-gap certificate while preserving exact physical acceptance; and
- descendant acceptance remains a complete mixed-geometry certificate.

The design does not claim a global minimum over joint ingress choice and
downstream hierarchy geometry. Version 46 attempted to minimize the supplied
ingress cost exactly subject to root compatibility; version 47 bounds that
same finite objective explicitly. The global backend then optimizes and
certifies descendants for that selected portal set. A later implementation
may feed failed global witnesses back into the finite portal selector, but it
must preserve deterministic finite progress and the same exact final gates.

## Reproducibility and claim boundary

Historical checkpoint algorithm version 46 records:

- `continuous_fixed_xcat_ingress_portals_exact_binary_csp_v4`;
- `short_ingress_portals_pairwise_capsules_complete_global_descendants_v2`;
- `root_ingress_portals_per_anchor`;
- backend-specific root certificate authority; and
- every existing graph, radius, clearance, flow-policy, and source-contract
  field.

Older root shards are intentionally incompatible. The hash-validated XCAT
input and independently validated route-graph cache remain reusable.

The v45 failure is evidence about the declared discrete formulation, not
evidence of missing subject-specific vessels. Passing the v46 benchmark would
establish construction feasibility and runtime only for this XCAT-conditioned
computational hypothesis. Production acceptance still requires all arterial
networks, the coronary venous network, paired microvascular closure, Murray
and morphometry audits, independent near-0.5 mm coverage, resistance/flow
audits, immutable-XCAT checks, and a closed export. It must not be described as
ground-truth 8 micrometre coronary anatomy or a clinically validated model.
