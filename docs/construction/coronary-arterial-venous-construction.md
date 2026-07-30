# Direct Coronary Arterial–Venous Construction Contract

## Scope

This document defines the active heart model in `FullVascularTreeSim.jl`.
Predicted arteries and veins are constructed at their requested terminal
diameter. The reference configuration uses 8 um terminals. Production geometry
does not undergo terminal subdivision, replacement, relocation, pruning,
smoothing, repair, or diameter rescaling after construction.

The output is a reproducible vascular hypothesis conditioned on fixed XCAT
anatomy, the myocardial mask, a prescribed demand measure, and the equations
below. It is not a patient-specific reconstruction and is not evidence that
every predicted microvessel exists anatomically.

## Supplied anatomy and network orientation

The diastolic XCAT LAD, LCX, RCA, `dias_cor_vein1`, and `dias_cor_vein2`
centerlines and radii are immutable inputs. The two venous identifiers are not
anatomical subtype names. The exact-hash audit dated 2026-07-22 accepts them as
one connected fixed venous network: `cor_vein1` reaches the sampled right
atrium within 0.214 mm and `cor_vein2` reaches `cor_vein1` within 0.315 mm.
Because the atrial junction is internal to the supplied `cor_vein1`
centerline, the unchanged fixed segment graph is rerooted there before
construction. The runner verifies the recorded evidence; numbering alone still
cannot assign great/middle/small cardiac-vein names.

Every geometric tree is stored from a central root outward. Physiological flow
is a separate property:

| Role | Geometric construction | Physiological flow |
|---|---|---|
| artery | aortic root to tissue | away from root |
| coronary vein | central venous outlet to tissue | toward root |

This convention lets the same prospective subtree-load construction operate on
both roles. Reversing venous flow at export does not reverse its geometry or
change Murray radii: at a venous confluence, the magnitude of flow still grows
toward the central root by the sum of terminal drainage units.

## Prescribed perfusion beds

The simulator first declares a deterministic set of tissue bed centers. These
are numerical quadrature sites, not observed capillaries. For center
\(\mathbf c_i\), local myocardial unit normal \(\mathbf n_i\), and a selected
unit tangent \(\mathbf t_i\) with
\(\mathbf t_i\mathbin{\cdot}\mathbf n_i=0\), the endpoints are

\[
\mathbf a_i=\mathbf c_i-\frac{s}{2}\mathbf t_i,\qquad
\mathbf v_i=\mathbf c_i+\frac{s}{2}\mathbf t_i,
\]

where

\[
s=r_a+r_v+g,\qquad g\ge 0.
\]

Thus the arterial and venous endpoints are distinct, their midpoint is exactly
the supplied bed center, and their capsule surfaces retain the unresolved gap
\(g\). A bounded deterministic angular search may change only
\(\mathbf t_i\); it cannot move the bed center or shrink the physical bound.
Every candidate must remain in myocardium, avoid all fixed-vessel capsules, and
pass same-role and cross-role endpoint-clearance audits.

Fixed vessels displace a small part of the nominal myocardial quadrature, so
the runner declares a bounded oversized BCC candidate pool before growth and
retains exactly the configured number of feasible centers. Candidate traversal
uses a deterministic full-cycle coprime stride rather than the BCC array's
axis/slice scan order. This prevents an accepted prefix from simply truncating
one spatial end of the materialized lattice. The rule is only a deterministic
anti-truncation device, not a proof of spatial uniformity: the independent BCC
coverage quadrature remains the acceptance proof, and failure to find the
exact requested count fails closed. No accepted center is relocated.

`PerfusionBed` is a lumped exchange boundary condition. It is deliberately not
a direct artery-to-vein vessel. Explicit capillary topology, phase separation,
oxygen transport, and bed resistance/compliance calibration remain downstream
work.

## Independent ownership and acceptance quadrature

Arterial supply and venous drainage use separate weighted nearest-fixed-
centerline partitions. For fixed network \(k\), point \(\mathbf x\), and
positive prior \(w_k\), ownership minimizes

\[
\delta_k(\mathbf x)=
\frac{\operatorname{dist}(\mathbf x,T_k^{\rm fixed})}{w_k}.
\]

Ties are resolved by deterministic input order. Therefore each partition is
disjoint and conserves every supplied point exactly. The arterial owner and
venous owner of the same bed need not be an anatomical pair and their branch
points are not coupled.

The prescribed outlet sites and the coverage-audit quadrature are different
sets. Outlet sites determine topology. Independent systematic/BCC volume
quadrature evaluates p95 and maximum distance. Planning sites cannot certify
their own coverage. The 0.5 mm p95 target in the reference configuration is a
declared spatial acceptance criterion, not a diffusion radius or a measured
perfusion distance.

## Prospective Murray construction

Every cluster knows its final equal-flow terminal load \(n\) before a branch is
routed. With terminal diameter \(d_t\) and declared exponent \(\gamma\), the
candidate branch is tested at its final radius

\[
d(n)=d_t n^{1/\gamma}.
\]

For the cubic reference, \(d^3=d_1^3+d_2^3\) at a binary junction. This avoids
the invalid sequence “route a thin branch, then enlarge it into a collision.”
Fixed XCAT radii are not recomputed.

The continuous minimum-work bifurcation is projected to a declared finite
route-graph neighborhood. Candidates are ranked by the same diameter-weighted
straight-length lower bound and at most the configured candidate count is
tested. Expanding `bifurcation_search_hops` enlarges this prospective feasible
set; it never relaxes capsule clearance, changes a committed branch, or repairs
geometry afterward. Failure after the bounded ranked set is exhausted remains
a construction failure. The hop and candidate bounds are recorded in the
checkpoint contract, so a wider search cannot silently resume a narrower
construction state.

The accepted path is also densified to its exact stored segment length before
commit, and every resulting subsegment is checked against the same exact voxel
traversal used by the final audit. Simultaneous grid-plane crossings are
resolved with one fixed spatial roundoff bound in voxel coordinates; unlike a
fixed segment-parameter tolerance, this has the same physical meaning before
and after subdivision. If any exact stored subsegment still fails, the
simulator does not repair or project it after construction: it rejects that
candidate prospectively and tries the next ranked candidate.

Under equal terminal flow, steady rigid circular Poiseuille transport, a common
viscosity scale, and a diameter-squared maintenance term, the normalized work
density is

\[
j(n,d)=n^2\left(\frac{d_t}{d}\right)^4
       +2\left(\frac{d}{d_t}\right)^2.
\]

Writing \(x=d/d_t\),

\[
\frac{\partial j}{\partial x}=-4n^2x^{-5}+4x=0
\quad\Longrightarrow\quad x^6=n^2
\quad\Longrightarrow\quad d=d_tn^{1/3}.
\]

The same objective ranks candidate construction routes and includes the
increment in immutable upstream fixed-vessel dissipation. PCA median splits
produce deterministic balanced subtrees; bounded graph-neighborhood candidates
and analytic branchpoint refinement choose among feasible local alternatives.
This is constrained local optimization, not proof of a global vascular optimum.

Constant viscosity is weak at 8 um, where the Fåhræus–Lindqvist regime matters.
The normalized objective cancels a common unknown scale but does not make
small-vessel hemodynamics quantitative. Diameter-dependent rheology and
phase-separation sensitivity must be added before pressure or transit-time
claims are made.

## Collision and domain proofs

All vessels are finite-radius capsules. For centerline segments \(e_i,e_j\),
nonintersection requires

\[
\operatorname{dist}(e_i,e_j)\ge r_i+r_j.
\]

The exact segment-distance predicate is used for artery–artery, vein–vein, and
artery–vein interactions. Immutable fixed–fixed overlaps in supplied XCAT input
are reported separately. Any final overlap involving predicted geometry fails
the run.

Every unserved prescribed outlet also reserves a terminal-radius access port.
An unrelated parent or daughter edge cannot occupy that future lumen. This
prospective constraint prevents construction order from making a later outlet
impossible through self-occlusion.

The voxel domain is interpreted as the union of closed foreground cubes. Exact
direction-aware grid traversal checks every open segment interval. For a
blockwise route graph, each within-block six-face tissue component is represented
and quotient components are joined only through positive-face-adjacent
foreground voxel centers. A required connected route graph therefore inherits
connectivity from the myocardial voxel graph rather than from an arbitrary
Euclidean neighbor count. Base edges are restricted to the 26 adjacent
occupied blocks; the neighbor count cannot be filled by centimetre-scale
chords across a sparse shell.

## Coupled construction order

All bed sites, both ownership partitions, and fixed obstacles are declared
before mutation. Networks then commit in deterministic order:

1. arterial networks, decreasing assigned bed count;
2. venous networks, decreasing assigned bed count.

Each unfinished network contributes its fixed XCAT geometry as an obstacle.
Each finished network contributes its final fixed-plus-predicted geometry. The
venous tree can therefore route around final arteries, while final exact
pairwise audits cover every network pair.

This sequential rule is reproducible and collision-safe but is order-dependent.
It is not simultaneous multicommodity optimization. A sensitivity run with
reversed or interleaved order is required before claiming order robustness.

## GPU authority boundary

The GPU performs large independent numerical work:

- tissue-to-segment distance fields;
- candidate ownership and farthest-site screening;
- broad-phase segment collision screening;
- independent route-edge screening; and
- speculative proposal conflict screening.

Screening bounds are inflated conservatively. A CUDA negative may certify that
no candidate can collide only when the broad phase is complete under that
bound. A CUDA positive is confirmed by the exact Float64 CPU predicate.
Topology mutation, Murray count propagation, deterministic tie resolution,
transaction rollback, and final audits remain serial CPU authority. This is a
GPU-first hybrid construction, not a claim that the irregular graph transaction
is fully GPU-resident.

## Fail-closed acceptance gates

A flow-facing export requires all of the following:

- exact XCAT file hash and declared diastolic surface set;
- explicit arterial/venous role and physiological orientation;
- one terminal per prescribed role-specific endpoint;
- equal-flow bed discretization for the current Murray implementation;
- valid rooted topology and immutable fixed geometry;
- final-radius Murray consistency for every predicted segment;
- exact centerline containment and a connected route graph;
- zero predicted same-network or cross-network capsule overlap;
- independent coverage p95 at or below the declared target; and
- exact-hash venous role/outlet evidence, or explicit provisional status when
  that evidence is absent.

Failure does not trigger geometry repair. The failed checkpoint and audit are
diagnostic evidence.

## Scientific precedents and limitations

- Murray, 1926, minimum-work scaling: <https://doi.org/10.1085/jgp.9.6.835>
- Karch et al., 1999, constrained constructive optimization:
  <https://pubmed.ncbi.nlm.nih.gov/10207653/>
- Kaimovitz et al., integrated coronary arterial/capillary/venous model:
  <https://pmc.ncbi.nlm.nih.gov/articles/PMC2957345/>
- Kassab, Lin, and Fung, coronary venous morphometry:
  <https://pubmed.ncbi.nlm.nih.gov/7810711/>
- Pries et al., diameter-dependent microvascular blood viscosity:
  <https://doi.org/10.1152/ajpheart.1992.263.6.H1770>
- Hague, simultaneous idealized arterial/venous optimization:
  <https://arxiv.org/abs/2308.02700>

The present model excludes anastomotic venous arcades, Thebesian drainage,
cardiac-phase deformation, extravascular compression, collapse, compliance,
pulsatile flow, oxygen transport, autoregulation, and measured perfusion.
