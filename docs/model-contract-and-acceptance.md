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
\bar f=16,\qquad d_g=d_f \bar f^{1/3}=20.1587368\ \mu\mathrm{m},
```

```math
N_g=\left\lceil\frac{N_f}{f}\right\rceil=1{,}250{,}000.
```

The final equal-volume radius is

```math
r_f=\left(\frac{3V}{4\pi N_{f,\mathrm{actual}}}\right)^{1/3},
```

and the routed-scale radius is $r_g=r_f\bar f^{1/3}$. The launcher sets
same-batch frontier separation to $r_g$ so stale within-batch distances cannot
select redundant terminal beds. In the demand-conditioned final tree,
$\bar f=16$ is the mean number of final demand leaves per routed tip; individual
Voronoi groups may differ while their sum remains exactly $N_f$.

The equal-volume sphere radius is a volume scale, not a p95 theorem: equal
spheres cannot tile three-dimensional tissue. The intermediate routed-scaffold
p95 gate therefore uses an explicit cubic tessellation benchmark. For an
equal-volume cube of side

```math
a=\left(\frac{V}{N_g}\right)^{1/3},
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
2. **One parent:** every nonroot vertex has exactly one incoming segment.
3. **One component:** the flow-facing arterial CSV has exactly one root.
4. **Predicted binary topology:** no junction with a predicted child has more
   than two children.
5. **No degeneracy:** every segment is longer than `1e-6 cm` before rounded CSV
   export and remains nondegenerate in the CSV.
6. **Fixed capacity:** downstream terminal demand does not exceed the integer
   Murray capacity of any supplied XCAT segment.
7. **Fixed diameter:** growth, recompute, and streamed subdivision do not widen
   supplied anatomy.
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

## Required Artifacts

A serious run is incomplete without:

- `run_metadata.txt`;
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
