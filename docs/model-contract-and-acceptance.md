# Model Contract And Serious-Run Acceptance

This document defines what must be true before a VascularTreeSim result is
called a valid right-leg arterial prediction. It is deliberately stricter than
"the program finished."

## Scope

The pipeline predicts arterial centerline geometry downstream of supplied XCAT
arteries inside a supplied right-leg soft-tissue route mask. It exports an
arterial tree for downstream FlowSim use. It does not predict veins, pressure,
contrast transport, vessel-wall mechanics, disease, or patient-specific
clinical outcomes.

## Immutable Inputs

The following are inputs and are never fitted by growth:

- selected XCAT artery centerlines and diameters;
- target and route masks derived from the supplied NRB surfaces;
- final terminal diameter and requested terminal count;
- distal/proximal diameter-law exponents and transition diameter;
- connector gap limit for assembling separate supplied centerline pieces;
- voxel and NURBS sampling resolutions.

Fixed XCAT diameters must remain bitwise unchanged except when a supplied
centerline segment is split into collinear pieces, in which case every piece
inherits the same supplied diameter.

## Derived Reference Model

For the 8um / 20M right-leg model:

```math
d_f=8\ \mu\mathrm{m},\qquad N_f=20{,}000{,}000,
```

```math
\lambda=17,\qquad
N_{g,\mathrm{cap}}=\left\lceil\frac{N_f}{\lambda}\right\rceil
=1{,}176{,}471,
```

```math
q_0=64,\qquad
d_0=d_fq_0^{1/3}=32\ \mu\mathrm{m}.
```

The bounded iteration has converged to the current reference envelope

```math
q_*=66,\qquad
d_c=d_fq_*^{1/3}=32.32992016497752\ \mu\mathrm{m}.
```

The final equal-volume radius is

```math
r_f=\left(\frac{3V}{4\pi N_{f,\mathrm{actual}}}\right)^{1/3},
```

and the routed-scale design radius is
$r_g=r_f(N_f/N_{g,\mathrm{cap}})^{1/3}$. The launcher sets same-batch frontier separation to
$r_g$ so stale within-batch distances cannot select redundant terminal beds.
The mean load $\lambda$ controls spatial resolution only. The independent
reserve is initialized conservatively and then validated by a monotone bounded
fixed-point iteration. For routed terminals $T(q_k)$, define

```math
q_{k+1}=\max\!\left(q_k,\max_j|V_j(T(q_k))|\right),
```

where $V_j$ is terminal $j$'s ordinary nearest-Voronoi demand cell. A candidate
is self-consistent only when $q_{k+1}=q_k$ and every target keeps its nearest
owner. The former value $q_{\mathrm{reserve}}=64$ exceeded the v52 maximum of
50 but was invalidated when corrected growth in v59 produced a maximum load of
66. Reconstructing with $q=66$ produced maximum load 60, so the monotone update
remains at the current $q_*=66$ fixed point. Reference allocation enforces
$1\le n_j\le q_{\mathrm{reserve}}$ and conserves $\sum_jn_j=N_f$. Unused reserve is neither
invented terminal demand nor part of the coverage radius. Predicted compact
diameters are recomputed from actual $n_j$ after allocation and may only shrink.
Demand-conditioned growth may realize $N_{g,\mathrm{actual}}<N_{g,\mathrm{cap}}$
when no further finite-radius insertion exists. This is accepted only when the
p95 benchmark still uses the larger requested cap, aggregate reserve remains
sufficient, no nearest-owner reassignment occurs, and the final CSV passes its
independent final-scale gate.

The equal-volume sphere radius is a volume scale, not a p95 theorem: equal
spheres cannot tile three-dimensional tissue. The intermediate routed-scaffold
p95 gate therefore uses an explicit cubic tessellation benchmark. For an
equal-volume cube of side

```math
a=\left(\frac{V}{N_{g,\mathrm{cap}}}\right)^{1/3},
```

the unit-cube p95 radius $q_{0.95}$ solves

```math
\frac{4\pi q^3}{3}
-6\pi h^2\left(q-\frac{h}{3}\right)=0.95,
\qquad h=q-\frac12,
```

in $q\in[1/2,1/\sqrt2]$. Hence

```math
r_{g,95}=0.6903584413\,a.
```

This is a deterministic geometric quality gate for the coarse scaffold, not a
biological supply radius and not a fitted tolerance. The final streamed CSV
still has to satisfy the stricter equal-volume-sphere threshold below.

## Fail-Closed Invariants

Growth and export must stop on any violation:

1. **Transactionality:** rejected proposals leave every tree array unchanged.
2. **One parent and declared root:** every nonroot vertex has exactly one
   incoming segment, and `tree.root_vertex` equals the unique structural vertex
   whose parent is zero.
3. **One component:** the flow-facing arterial CSV has exactly one root.
4. **Predicted binary topology:** no junction with a predicted child has more
   than two children.
5. **No degeneracy:** every segment is longer than `1e-6 cm` before rounded CSV
   export and remains nondegenerate in the CSV.
6. **Fixed capacity:** downstream terminal demand does not exceed the integer
   Murray capacity of any supplied XCAT segment.
7. **Fixed geometry and diameter:** growth may split a supplied segment only
   into collinear topological pieces whose projected intervals form a complete,
   non-overlapping partition of the original centerline and whose diameters
   equal the original piecewise-constant input. Equal summed length alone is
   insufficient because duplicated and missing intervals can cancel. Growth,
   recompute, planning, and export may neither move nor re-interpolate those
   pieces. A partition-level geometry audit runs after growth.
8. **Domain containment:** every predicted edge remains in the route along its
   full length, except one bounded entry edge from a fixed XCAT attachment.
9. **Exact routing primitives:** indexed nearest-point/segment queries match
   exhaustive Euclidean queries; graph adjacency has no duplicate edges. The
   1mm reference graph uses all 26 members of the cubic first neighbor shell.
10. **No invalid turn objective:** `turn_penalty` is zero unless a future
    directed-edge shortest-path implementation is supplied.
11. **Declared terminal count:** final-subdivision mode fills the complete
   routed-bed cap even if p95 passes early, and streamed domain constraints
   must preserve 100% of the requested final leaves.
12. **Demand conservation:** demand-conditioned subdivision assigns every
    final quadrature point to exactly one routed terminal, rejects empty routed
    groups, produces exactly the declared number of leaves, and recomputes
    diameters from actual downstream demand counts.
13. **Territory locality:** construction capacity may reserve Murray diameter,
    but it may not move tissue demand away from its nearest routed Voronoi
    terminal. Ordinary finite-radius outlet projection stays inside that
    terminal's eroded cell. A route may leave the numerical cell only when the
    original outlet is exactly proven to lie inside strict compact arterial
    lumen and all in-cell routes fail; assignment is unchanged, displacement
    may not exceed the declared final equal-volume supply radius, and the
    independent global cross-chunk audit must then prove separation. Any
    reassignment, excessive displacement, or audit violation fails the run.
14. **Bounded local capsule construction:** if the 1mm route graph and its
    translation stencil cannot resolve nearby finite-radius capsules, the code
    may search a bounded 26-neighbor lattice. The first edge alone retains the
    origin's proved one-way connected-parent exit permission; every later edge
    denies initial-exit and shared-junction privileges. Every lattice point and
    edge is checked by the unchanged exact domain, radius-sum, and eroded
    Voronoi-territory predicates. For a strict compact-lumen outlet, the
    accepted lattice endpoint minimizes displacement from the original
    quadrature inside the hard supply bound. For a solved internal junction,
    the lattice supplies only intermediate waypoints: the final connector must
    be exactly legal and the returned endpoint must equal the solved junction,
    so endpoint displacement is zero. Deterministic index tie-breaking, a
    one-million-node cap, and a complete continuous recheck apply in both
    modes. An empty or capped search fails closed and is not evidence that the
    continuous feasible set is empty.
15. **Terminal emergence:** every growth proposal is a terminal when committed,
    so its final centerline point must satisfy the full radius-sum clearance
    inequality against every pre-existing compact segment and every earlier
    edge in the same proposed polyline. Connected-parent initial-exit permission
    applies only along the route prefix and cannot excuse an endpoint buried in
    supplied or predicted lumen, including a short final waypoint edge folded
    into its own proposed parent. Because final demand recomputation may only
    shrink predicted radii, this condition remains true after subdivision
    planning.
16. **Declared construction quota:** in final-subdivision demand-conditioned
    mode, the hard Murray capacity implied by the routed growth diameter must
    be at least `VTS_CONSTRUCTION_QUOTA`. The reference value is 66. A mismatch
    fails in preflight and again inside the simulator before growth; changing
    both values is an explicit sensitivity configuration, not an implicit
    fallback.
17. **Deterministic streamed replay:** demand-conditioned planning stores the
    compact construction radii used for every capsule-clearance decision.
    Murray recomputation must satisfy
    $r_{s,\mathrm{final}}\le r_{s,\mathrm{reserved}}$ for predicted segments
    and $r_{s,\mathrm{final}}=r_{s,\mathrm{reserved}}$ for supplied XCAT
    segments. CSV writing enforces the same equalities before rebuilding every
    terminal chunk against the stored reserved radii rather than the possibly
    smaller final predicted radii. Each terminal's
    logical generated-segment count and the global count must exactly equal
    the accepted plan; any difference is an error, not a warning.

## Final CSV Acceptance

`scripts/audit_final_geometry_coverage.py` reads every arterial CSV row and
requires:

- contiguous ids and ordered parents;
- one root and at most two children per segment for this reference anatomy;
- predicted streamed terminal leaves equal the declared requested final count,
  while fixed XCAT terminal leaves are reported separately;
- no vein labels, invalid numbers, nonpositive diameters, or degenerate rows;
- exported length consistency and numerical-element $L/d\le25$ after
  resistance-preserving collinear row splitting;
- exact nearest-segment distances for 200,000 iid uniform target-volume points;
- a 99% DKW upper confidence bound for population p95 no larger than the
  equal-volume radius computed from actual final leaves.

The Julia compact-tree p95 is a growth diagnostic. It cannot substitute for
this final streamed-geometry gate.

Two independent finite-radius gates then read the complete arterial CSV. The
compact audit checks the predicted scaffold against supplied and predicted
capsules. The streamed audit checks generated chunks against one another and
against the compact tree using exact connected-parent capsule intervals. The
unsplit topology audit supplies each logical segment's parent, length, label,
and diameter, allowing the validator to map every L/D-split physical CSV row
back to its authoritative logical capsule. Partitioning a segment into CSV rows
does not partition its physical lumen. Re-entry, unrelated or sibling overlap,
and a generated terminal that never emerges from its parent lumen all fail
acceptance. A production-named arterial export without its companion unsplit
topology audit fails closed rather than reverting to inferred segment
boundaries.

## Required Artifacts

A serious run is incomplete without:

- `run_metadata.txt`, including the deterministic simulator source-tree SHA-256
  and Julia/Python versions;
- target and route NHDR/RAW masks;
- fixed-vessel and scaffold-connector audits;
- growth progress and checkpoint metadata;
- full flow-facing arterial segment CSV;
- compact topology/hemodynamic audit files;
- `final_geometry_topology_audit.csv`;
- `final_geometry_coverage_audit.csv`;
- final summary with actual terminal count and all stop reasons.

Heavy artifacts must be written under `/media/molloi-lab/2TB4/Artin`. A run is
not accepted if its launcher exits nonzero, even when partial CSVs exist.

## Scientific Interpretation

Passing this contract establishes internal mathematical consistency,
topological validity, mask containment, and declared geometric coverage. It
does not establish anatomical truth. External validation against independent
micro-CT, corrosion-cast, histologic, or clinical vascular data remains
required before biological accuracy can be quantified.
