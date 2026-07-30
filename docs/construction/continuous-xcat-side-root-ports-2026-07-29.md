# Continuous finite-lumen side roots on fixed XCAT vessels

Date: 2026-07-29  
Status: construction rule and CPU invariants implemented; a fresh approved
single-GPU heart run is the remaining release gate

## Scope

The fixed XCAT coronary arteries and veins are accepted as immutable supplied
geometry. Their sampled polyline vertices are a numerical representation of
that geometry, not a measured finite list of side-branch ostia. The simulator
may split a fixed segment to create a binary construction junction only when
the union of its centerline, label, diameter bits, and XCAT provenance remain
unchanged.

This rule chooses a root attachment before route construction. It is not a
post-construction relocation or repair.

## Failure evidence from the v43 heart run

The 512-bed `v43` run planned all 112 RCA source territories with zero serial
depth-one audits. Its exact root selector then remained inside branch-and-bound
until the owned process was interrupted after approximately 11 min 54 s. The
interrupt stack was inside recursive assignment search, the process had made
5,684,507,809 allocations, and peak resident memory was 8,500,432 KiB. Output
and checkpoints were preserved.

An offline audit of the 112 immutable root-territory shards found:

- 896 routed candidates, but only 101 segment anchors and 795 vertex anchors;
- 206 distinct sampled XCAT vertices for those 795 vertex anchors;
- ten territories sharing one sampled vertex and nine sharing another;
- 10,942 radius-inflated broad-phase candidate pairs; and
- one 112-territory component under the former shared-anchor graph.

The exact CSP redesign reduced the same frozen problem in 0.802 s to 725
active candidates (160 dominance deletions and 11 arc-consistency deletions),
then proved it infeasible before search because one territory lost every
alternative. That result is useful: the finite candidate set was infeasible.
It was not evidence that the continuous RCA surface lacked a physical
side-root construction.

The cause was `_growth_anchor_from_projection`: a projection at fraction zero
or one became a shared tree vertex. Many distinct tissue territories therefore
competed for a few XCAT sampling vertices as though each vertex were one
biological port. Enforcing binary topology on that representation was correct,
but the representation itself was unnecessarily discrete.

## Bounded interior-port construction

Let a fixed XCAT segment have endpoints `a`, `b`, length

```math
L=\lVert b-a\rVert_2,
```

and let `t in [0,1]` be the exact nearest-projection fraction for a prospective
root of final radius `rho`. With the existing degenerate-length threshold
`epsilon_d`, define

```math
\delta=\min\left(\frac{L}{4},\max(\rho,2\epsilon_d)\right),
\qquad
\hat t=\operatorname{clamp}\left(t,\frac{\delta}{L},
                                     1-\frac{\delta}{L}\right),
```

and construct the candidate anchor

```math
x=a+\hat t(b-a).
```

Segments with `L <= 4 epsilon_d` provide no side-root candidate. This is a
finite-lumen numerical port rule:

- one daughter radius supplies axial room near a sampled endpoint;
- `2 epsilon_d` prevents a numerically degenerate split; and
- the `L/4` cap bounds movement on short sampled segments and leaves both
  pieces at least one quarter of the segment when an endpoint is clamped.

The formula does not assert a measured coronary branch-offset distribution.
Its values and sensitivity must be exported as numerical provenance.

## Preservation proof

Because `0 < delta <= L/4`,

```math
\frac{\delta}{L}\le \hat t\le 1-\frac{\delta}{L},
```

so `x` lies strictly inside the segment and both new pieces have positive
length above `epsilon_d`. Splitting produces `[a,x] union [x,b]=[a,b]` exactly
as a centerline set. The transaction copies the original label, diameter, and
XCAT flag to the distal piece. Thus the immutable fixed-geometry audit remains
the authority and no supplied vessel is widened, shortened, or rerouted.

For an input projection in `[0,1]`, the axial displacement is at most `delta`.
The candidate route is then computed from `x`; its complete swept capsule is
retested for positive-radius domain containment, fixed-vessel clearance,
opposite-network clearance, protected-outlet access, self-clearance, and
pairwise root clearance. Its minimum-work objective is also recomputed from
the shifted origin. Consequently the bound changes the searched candidate set
but cannot grandfather a route certified from the old vertex.

## Multiple ports on one fixed segment

Two distinct interior candidates may reference the same original fixed
segment. Under the production `measured_resistance` policy this is not by
itself a physical collision. The root conflict graph therefore:

1. indexes shared mutable segment and vertex identities independently of
   route AABBs;
2. retains a direct conflict for a shared vertex, a coincident segment point,
   or the hard fixed-capacity policy;
3. permits two distinct points on one certified fixed XCAT segment to proceed
   to the ordinary exact capsule predicate; and
4. still rejects the pair when their finite-radius routes penetrate.

Commits remain serial. After an earlier port splits the original segment, a
later candidate re-identifies the unique current XCAT subsegment containing
its unchanged physical point, with exact label and diameter-bit identity. Zero
or multiple matches abort. This rebase changes only the segment identifier
needed to perform the already planned split.

The hard fixed-segment Murray-capacity mode remains conservative: alternatives
sharing the original mutable segment are directly coupled and global capacity
search is retained. Continuous rebasing is enabled only when fixed diameters
are treated as measured resistance inputs rather than discrete terminal-count
capacities.

Fixed XCAT leaf caps that remain after an interior attachment are supplied
geometry, not predicted perfusion terminals. Planned-hierarchy reporting now
counts only leaf vertices whose incoming segment is predicted.

## Scientific basis and boundary

The XCAT heart is represented with NURBS/subdivision surfaces, and the detailed
coronary extension combines image-defined proximal segments with synthetic
distal generation. This supports treating sampled vertices as representation
points, but it does not identify unobserved ostia:

- [Segars et al., 2010](https://doi.org/10.1118/1.3480985)
- [Fung et al., 2011](https://doi.org/10.1088/0031-9155/56/17/012)

Detailed human microvascular data show that unresolved transverse arterial
outflows arise along epicardial branches and that adding distributed outflows
materially changes proximal-versus-distal perfusion territories. That finding
supports a side-root atlas along the supplied trunk, not the specific guard
formula or subject-specific locations:

- [Montino Pelagi et al., 2026](https://doi.org/10.1016/j.compbiomed.2026.111665)

Coronary venous casts contain treelike regions, epicardial/endocardial arcades,
and anastomoses, with different caliber and resistance distributions from
arteries. The same numerical interior-port mechanism is role-neutral, but
arterial angle or branching-rate priors must not be copied into veins, and
tree roots alone cannot represent venous loops:

- [Kassab, Lin, and Fung, 1994](https://doi.org/10.1152/ajpheart.1994.267.3.H2100)

## Validation gates

Implemented CPU tests require:

- endpoint projections on adjacent XCAT segments to become distinct, strictly
  interior segment anchors at the derived radius guard;
- unchanged fixed-centerline membership;
- measured-resistance selection of two clear ports on one original segment;
- hard-capacity rejection of the same mutable-segment pair;
- exact re-identification of the distal XCAT subsegment after an earlier split;
- bit-identical fixed diameter and unchanged label/provenance after splits;
- valid final tree topology; and
- exclusion of surviving fixed leaf caps from predicted-terminal statistics.

Release still requires a fresh one-approved-GPU real-heart run because the
v43 root-route shards were planned from vertex origins and are invalid under
this candidate-construction rule. The cached voxel route graph is independent
and may be reused only after its existing hash validation.

## Claims not established

This change does not establish subject-specific ostium locations, continuum
global optimality, measured perfusion ownership, a venous subtype label, or
clinical accuracy. It removes a proved sampling-vertex artifact while keeping
all declared geometry and flow gates. Population morphometry remains an
external validation target, and every accepted geometry remains a constrained
computational hypothesis.
