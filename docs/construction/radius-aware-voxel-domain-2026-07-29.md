# Positive-radius myocardial-domain construction

Date: 2026-07-29  
Status: finite-radius segment kernel and radius-conditioned routed construction
implemented; synthetic CPU regression, real-heart kernel validation, and an
end-to-end routed fixture on the approved GPU passed; full real-heart
construction remains a release gate

## Problem statement

A centerline inside the myocardial voxel mask does not imply that its physical
lumen is inside that mask. For a centerline segment `S=[a,b]` with radius `r`
and declared domain `D`, construction requires

```math
S\oplus B_r\subset D.
```

The mask geometry is the union of closed foreground voxel boxes. Accordingly,
the implementation does not invent a fitted erosion distance. It checks the
equivalent separation condition against every closed illegal voxel box `Q`
that can intersect the swept radius:

```math
\operatorname{dist}(S,Q)>r.
```

Equality is rejected. This is a zero-margin, fail-closed numerical rule at the
declared voxel boundary, not an added biological clearance.

## Exact segment-to-box predicate

For one axis-aligned box, each coordinate of the point-to-interval distance
changes formula only when the segment crosses one of the two box planes. The
at most six plane-crossing parameters partition `[0,1]` into intervals. On
each interval, squared segment-to-box distance is a quadratic in the segment
parameter. The CPU predicate evaluates the clamped stationary point of every
interval, plus the endpoints. It therefore performs a complete Float64
piecewise-quadratic minimization and does not sample the capsule surface.

The centerline DDA enumerates the cells whose closures cover `S`. Around every
visited cell, it inspects

```math
p_j=\left\lceil\frac{r}{h_j}\right\rceil+1
```

neighbor indices along axis `j`. Any illegal box closer than `r` must occur in
at least one of these neighborhoods. Global mask bounds are tested separately.
This proves completeness for the declared voxel union.

CUDA executes the same DDA/neighborhood geometry with an outward numerical
error bound. It may issue a positive certificate only when every inspected
illegal box is strictly farther than the guarded radius. Ambiguous rows go to
the CPU predicate. CUDA can remove CPU work but cannot relax containment.

## Six-face route identity

Raw hierarchy routes join centers of six-face-adjacent, grid-aligned voxels.
For such an edge, and for any grid-aligned illegal box, the distance from the
edge to that box is minimized at one of the two voxel centers. Along the route
axis, an illegal cell interval either contains an endpoint coordinate or lies
beyond an endpoint; the other two coordinate distances are constant. Taking
the minimum over all illegal boxes gives

```math
\operatorname{dist}([c_u,c_v],D^c)
=\min\left(\operatorname{dist}(c_u,D^c),
           \operatorname{dist}(c_v,D^c)\right).
```

Thus a failed raw transition identifies at least one voxel center that cannot
carry that radius. Construction isolates every incident transition of each
such voxel for that radius. A direct edge-only exclusion remains as a
fail-closed fallback if floating-point ambiguity or a future non-grid edge
breaks the stronger identity. The identity is exhaustively regression-tested
over all directed six-face edges of a small mask at three radii.

## Radius-conditioned lazy graph

A single eroded mask based on the largest proximal vessel is scientifically
wrong for distal routing: an edge too narrow for a parent may legally carry an
8 µm terminal. Conversely, a centerline-only graph is unsafe for parents.

The routed hierarchy therefore keeps exact Float64 radius classes. Before any
route is compressed or materialized:

1. all raw voxel transitions and both continuous endpoint connectors are
   screened in one finite-radius batch;
2. an invalid voxel center contributes all incident graph transitions to its
   exact-radius forbidden set;
3. because capsule feasibility is monotone in radius, the same exclusions are
   propagated only to larger represented radii;
4. affected routes are grouped by bit-identical Murray radius and rerun as
   resident GPU field batches with the union of their domain mask and the
   shared collision-reservation mask; and
5. the process repeats until every raw path has a positive-radius certificate,
   is disconnected, or reaches the explicit reroute-wave bound.

For radius `r` let `F_r^k` be its intrinsic domain exclusions after wave `k`.
Every failed domain wave discovers a transition on a currently proposed path
that was not in `F_r^k`, hence

```math
F_r^k\subsetneq F_r^{k+1}\subseteq E,
\qquad r_1\le r_2\Longrightarrow F_{r_1}^k\subseteq F_{r_2}^{k+1}
```

for propagated discoveries. The finite graph gives strict combinatorial
progress. This is construction-time constraint generation, not post-build
repair.

Line-of-sight compression and the final flattened mixed hierarchy now use the
same finite-radius domain predicate. Each polyline piece is a closed capsule;
their union includes the endpoint spheres at every turn. No compressed chord
or stored routed primitive can bypass the lumen-domain gate.

## Separation from collision reservations

Domain infeasibility is intrinsic to `(transition,radius)` and is shared only
within the applicable radius classes. A vessel-vessel conflict is instead a
property of the current multi-route reservation. Those exclusions remain in a
separate shared set with stable hierarchy-edge priority. This prevents a large
parent's boundary failure from silently deleting valid distal routes while
retaining deterministic collision-wave behavior.

## Validation evidence

- The local construction regression starts with a legal centerline whose
  1.02 cm-diameter lumen reaches an adjacent illegal voxel. The direct raw path
  is rejected, unsafe voxel transitions are isolated, and the hierarchy is
  rebuilt through the wider corridor. The final mixed certificate passes.
- A 100,000-segment synthetic batch matched the exact CPU predicate for every
  row. CUDA required 0.022396 s versus 0.177446 s on the CPU (7.92x for that
  fixture).
- On the saved heart mask `(344,335,1495)` with 4,251,593 foreground voxels,
  all 859,842 unique saved route-graph edges matched the CPU result. At 4 µm
  radius CUDA required 0.433235 s versus 3.469681 s (8.01x); 44,829 coarse
  chords were correctly rejected. Under a multiscale Murray-radius stress,
  CUDA required 0.606968 s versus 3.183011 s (5.24x); 109,636 rows required
  exact CPU resolution and were rejected.
- The approved-GPU construction fixture exercised the integrated
  radius-conditioned reroute, isolated three invalid transitions in one
  radius class, produced CPU/GPU-identical geometry, and passed the final
  positive-radius mixed certificate. GPU time was 0.001817 s versus 0.093036 s
  for the CPU reference on that deliberately narrow test domain.

These timings establish the numerical kernel on the real mask. They do not by
themselves establish full-coronary runtime, biological vessel-location
accuracy, or production acceptance.

## Scientific limitations

- `D` is the voxelized XCAT-derived myocardial mask. Exactness relative to that
  union does not remove NURBS sampling, segmentation, registration, or
  subject-specific anatomy error.
- A failed fixed endpoint-to-voxel-center connector cannot be repaired by
  changing downstream transitions. It currently fails closed and is reported
  as a portal discretization failure; it is never reclassified as biological
  infeasibility.
- The route graph is a numerical construction scaffold. Its resolution does
  not imply 8 µm vessel-location resolution.
- Radius-conditioned rerouting proves feasibility of the accepted discrete
  paths, not a globally minimum multicommodity vascular layout.
