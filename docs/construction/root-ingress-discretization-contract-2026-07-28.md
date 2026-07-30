# Fixed-XCAT Root Ingress Discretization Contract

## Why this audit was required

The CPU-exact 512-bed coronary run in
`validation/optimizer_20260728/runs/benchmark_512_bundle_v16` stopped at RCA
local outlet 25 (global bed 53). Its assigned territory was
`dias_rca1/fixed-segment-115`; all eight construction candidates reported
`no_free_graph_sources` under `max_anchor_gap_cm = 0`. The failed run is
retained unchanged as negative evidence.

This failure was diagnosed before changing a construction limit. The diagnostic
reconstructed the same 4,251,707-voxel myocardium, 640 BCC candidates, accepted
512 beds, capacity-constrained arterial partition (LAD 174, LCX 135, RCA 203),
venous partition, fixed finite-radius obstacles, reserved outlets, and cached
88,016-node route graph. CUDA was hidden (`CUDA_VISIBLE_DEVICES=-1`); no GPU was
used.

## Geometric contract

Let `g_phys` be the declared maximum centerline length outside the connected
union of fixed-XCAT parent capsules. The reference coronary model keeps

\[
g_{\mathrm{phys}}=0.
\]

The XCAT myocardium and route interface are represented by voxel centers. For a
voxel with side lengths \(h_x,h_y,h_z\), the farthest point in the closed voxel
from its center is

\[
\epsilon_{\mathrm{voxel}}
  = \frac{1}{2}\sqrt{h_x^2+h_y^2+h_z^2}.
\]

Consequently a continuum contact represented by a voxel center can exhibit an
apparent positive capsule-exit length no larger than this half diagonal. The
source-discovery completeness limit is therefore

\[
g_{\mathrm{effective}}
  = g_{\mathrm{phys}} + \epsilon_{\mathrm{voxel}}.
\]

For the isotropic 0.04 cm heart grid,

\[
\epsilon_{\mathrm{voxel}}
  = \tfrac12\sqrt3(0.04\ \mathrm{cm})
  = 0.0346410161514\ \mathrm{cm}
  = 0.346410161514\ \mathrm{mm}.
\]

This value is derived from the input representation at runtime. It is not a
tuned biological distance and does not scale with the coarser route-graph block
stride.

## Exact diagnostic result

The prescribed RCA endpoint was
`[12.6777498221, 23.2816944202, 24.1535536849] cm`. All 207 eligible fixed
segments of the same XCAT label were exposed to the diagnostic, rather than the
production cap of eight candidates.

The nearest candidate (rank 1) was sufficient:

- strict zero-gap sources: 0;
- sources under the voxel half-diagonal bound: 4;
- smallest returned exact capsule-exit excess: 0.0173500606 mm;
- candidate radius: 0.3313767078 mm;
- nearest-anchor distance to the prescribed endpoint: 17.9597705057 mm.

Thus the failure was neither physical infeasibility nor exhaustion of the
eight-anchor heuristic. It was a mismatch between a zero continuum-contact
limit and voxel-center representation. The observed excess is about 5% of the
derived representation bound. The much looser graph-cell diagonal
(2.7712812921 mm), historical 2 mm, and historical 5 mm settings are not
needed and are rejected for this purpose.

## Implementation and invariant boundary

The configuration now records two independent quantities:

```toml
max_anchor_gap_cm = 0.0
anchor_gap_discretization_margin = "voxel_half_diagonal"
```

`_construction_anchor_gap_contract` derives and records the physical limit,
discretization margin, and effective source-discovery limit. Changing voxel
spacing changes only the derived numerical envelope. Omitting the margin keeps
the legacy behavior exactly.

The margin does not authorize a branch. Every candidate still must pass:

1. connected-parent capsule exit and no re-entry;
2. an in-domain first route node and exact voxel traversal for every edge after
   that node;
3. same-tree and artery/vein finite-radius capsule exclusion;
4. reserved arterial and venous outlet access;
5. path self-clearance;
6. deterministic serial topology and Murray-load revalidation.

No endpoint, fixed XCAT segment, diameter, assignment, or completed vessel is
moved or repaired. If no route exists inside the derived envelope, construction
still fails closed.

## Version-36 commit-audit falsification

A fresh one-GPU version-36 replay used the corrected bounded local route graph
(88,062 nodes, 859,842 edges, maximum edge 2.771281 mm, no edge over 1 cm).
It progressed through 73 of 112 RCA source territories, then stopped after
52 min 12.59 s at the same RCA local outlet 25. Source search now succeeded,
but all eight root candidates were rejected as
`outside_domain_at_commit_resolution`.

The CPU-only diagnostic of the nearest fixed anchor and its first four legal
graph sources showed why. For the first source selected by the deterministic
source order,

\[
L_{\mathrm{connector}}=9.37470543\ \mathrm{mm},\qquad
L_{\mathrm{XCAT\ capsule}}=9.06365886\ \mathrm{mm},
\]

so

\[
g=L_{\mathrm{connector}}-L_{\mathrm{XCAT\ capsule}}
 =0.31104657\ \mathrm{mm}<\epsilon_{\mathrm{voxel}}.
\]

The 0.5 mm maximum-segment representation split this connector into 19
segments. The first nine were outside the myocardial voxel mask because they
were still traversing the supplied XCAT lumen. The old planned commit audit
incorrectly applied the myocardial predicate to those intraluminal pieces,
even though source discovery had already proven their connected finite-radius
XCAT exit. This was a representation inconsistency, not evidence of an
anatomical 9.37 mm free-space bridge.

## Version-37 committed representation

Version 37 makes the ingress an explicit construction primitive. When, and
only when, an anchor touches immutable XCAT geometry and lies outside the route
mask, the planned audit may accept one straight prefix ending at the first
original in-domain route point. It requires

\[
g_{\mathrm{exact}}(\text{connected XCAT capsule union})
\le g_{\mathrm{effective}},
\]

retains the ordinary exact same-tree, cross-network, outlet-access, and
self-clearance predicates, and exact-audits every remaining path segment in the
myocardial domain. Once a complete prefix subsegment is in-domain, a later
out-of-domain prefix subsegment is rejected, preventing leave-and-re-enter
paths.

The densified prefix is persisted as
`predicted_xcat_ingress_v1`. The final tree audit reconstructs the whole chain
and accepts it only if it is unbranched before entry, collinear, constant in
Murray diameter, attached to fixed XCAT, ends in-domain, and independently
recomputes the same exact capsule-exit bound. Relabelling arbitrary predicted
geometry therefore cannot weaken the global audit. A non-XCAT external anchor,
a gap above the derived bound, a branched or bent prefix, and any later
out-of-domain edge all fail closed.

Because this changes persisted construction semantics, the checkpoint
algorithm is version 37. Version-36 root and construction shards are retained
as evidence but are not resumed into version 37.

## Scientific interpretation

This correction establishes numerical search completeness at the resolution of
the declared XCAT mask. It does not prove that the predicted RCA side branch is
subject-specific anatomy. The branch remains a physics- and geometry-constrained
hypothesis whose morphology, resistance, coverage, and flow require the normal
post-construction audits and external validation.
