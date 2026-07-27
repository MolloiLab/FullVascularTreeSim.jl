# Coronary arterial construction to an 8 um model boundary

## Status and scope

This document is the scientific contract for
`examples/run_coronary_8um_flow.jl`. The workflow predicts LAD, LCX, and RCA
arterial trees inside the diastolic XCAT myocardium and stops at 8 um outlets
for FlowContrastSim. It does **not** claim that an outlet is a reconstructed
histological capillary, does not explicitly construct the capillary plexus,
and does not yet construct coronary veins. The output is a constrained
geometric and hydraulic hypothesis, not measured ground truth.

The immutable inputs are the XCAT arterial centerlines and diameters extracted
from `vmale50_heart.nrb`. Predicted branches may extend those inputs; no
scientific run may move or resize an XCAT segment. The run manifest records the
XCAT SHA-256, the growth-checkpoint SHA-256, every model prior described below,
and per-tree audit statistics.

## Scientific change-control rule

A production change must be traceable to a biological, physical, geometric, or
numerical hypothesis. Its documentation must state the governing equation or
algorithm, units and dimensional assumptions, input provenance, invariants,
acceptance and falsification criteria, known limitations, and validation
evidence. Empirical parameter fitting is admissible only when its data source,
objective, parameter bounds, held-out validation, and sensitivity are recorded.

A change that merely suppresses a failed gate—for example by adding random
perturbations, silently enlarging a tolerance, eroding the anatomical domain,
or discarding unplaceable branches—is not a scientific solution. Failed gates
remain evidence. If no constrained construction satisfies the declared model,
the run must stop and the incompatible assumption or input must be revised
explicitly. General guarantees are proved where available; otherwise the
documentation must distinguish an empirical validation result from a proof.

## Why the symmetric distal construction was rejected

The first full heart attempt used a complete, equal-daughter Murray hierarchy
with fixed L/D lengths and searched only for a legal bifurcation-plane angle.
The compact LAD scaffold had 115 eligible terminals and requested 1,884,160
leaves. Even after 64 stratified orientations, 48 of approximately 3.74
million generated LAD branches were unplaceable in the thin, nonconvex XCAT
myocardial shell. An earlier 16-angle run left 38 unplaceable branches.

The important result is not that one angular search happened to be better.
Changing the number of angles changed which boundary cases failed without
changing the tissue being supplied. A fixed-angle spray has no tissue-demand
objective and is therefore the wrong construction for this geometry. The
strict zero-unplaceable gate correctly stopped both runs before an
authoritative FlowContrastSim CSV was promoted. Angle multiplication,
boundary-core erosion, and arbitrary length contraction are not accepted as
production fixes.

## Declared biological priors

### Outlet count

Mittal et al. reconstructed porcine coronary arterial trees down to the first
capillary bifurcation and reported 1.90 million RCA, 2.04 million LAD, and 1.15
million LCX vessel segments [1]. A full rooted binary tree with `S` segments
and `L` terminal leaves satisfies

```text
S = 2L - 1,  hence L = (S + 1) / 2.
```

The production configuration uses `floor((S + 1)/2)` as a
**binary-equivalent outlet-count prior**:

| Tree | Reported porcine segments | Binary-equivalent outlets |
| --- | ---: | ---: |
| RCA | 1,900,000 | 950,000 |
| LAD | 2,040,000 | 1,020,000 |
| LCX | 1,150,000 | 575,000 |
| Total | 5,090,000 | 2,545,000 |

This conversion is exact only for a full binary graph under the same segment
definition. The source is porcine, while the XCAT anatomy is a human phantom.
Consequently, 2,545,000 is a transparent provisional morphometric prior—not a
human ground-truth count. It must be replaced or sensitivity-tested when a
validated subject-appropriate whole-tree prior is available. The Mittal
per-tree values set only the total number of sites; XCAT geometry determines
the LAD/LCX/RCA division.

The 8 um cutoff is also a model boundary. Human myocardial capillary length
density and diffusion-radius measurements imply a much denser exchange network
than 2.545 million isolated endpoints [2], and capillary topology contains a
cross-connected bed rather than three independent arterial trees [3]. FlowSim
must therefore treat these outlets as inputs to a downstream lumped
microvascular/return model unless an explicit capillary and venous network is
later supplied.

### Diameter law

For a parent supporting `n` equal 8 um outlet beds, the current capacity model
uses

```text
d(n) = d_* n^(1/gamma),       d_* = 8 um, gamma = 3,
```

or the configured piecewise extension above a transition diameter. Its inverse
gives a hard integer terminal quota

```text
K(d) = floor((d/d_*)^gamma)
```

in the single-exponent case. A compact terminal of
203.1873346519295 um therefore has capacity `2^14 = 16,384` 8 um outlets. This
is a capacity ceiling, not a requirement to fill all 16,384 slots.

`gamma=3` is retained as the explicitly configured minimum-work Murray model,
not as an uncontested empirical constant. A 2024 systematic review reported a
pooled mammalian coronary flow-diameter exponent of 2.39 (95% CI 2.24–2.54)
with very high heterogeneity (`I^2=99%`) [4]. Production results must therefore
be sensitivity-tested at least against 2.39 (and preferably the reported
interval) before biological conclusions are drawn. Changing gamma changes
both capacity and upstream diameters; it is not a cosmetic parameter change.

## Deterministic tissue demand

Let `D` be the union of foreground voxels in the XCAT myocardium mask and let
`V_D` be its voxel volume. The code constructs exactly `N=2,545,000` sites
`X={x_j}` inside `D` using a body-centered-cubic (BCC) lattice. Clipping a
lattice at a nonconvex boundary does not usually return exactly `N` sites, so
the implementation deterministically fills the small count deficit with the
farthest retained myocardial voxel centers. Each site represents equal nominal
tissue volume

```text
v_* = V_D / N.
```

The reported equivalent-sphere radius

```text
r_* = (3 V_D / (4 pi N))^(1/3)
```

is a scale summary and an endpoint-displacement bound. It is not capillary
spacing and does not prove spherical perfusion territories. The complete
`Float64` site matrix is SHA-256 hashed so that the exact discrete demand can be
replayed. “Quadrature” here means an equal-weight deterministic discretization;
it is not claimed to integrate arbitrary continuum fields exactly.

Uniform demand is the current baseline because the XCAT file supplies anatomy,
not subject-specific perfusion. It omits known transmural, metabolic, and
cardiac-phase heterogeneity. Coronary vessels experience intramyocardial
compression and phasic resistance, especially during systole [5]. Those
effects belong in a subsequent spatial demand field and the flow model; they
must not be invented by random branch perturbations.

## Joint LAD/LCX/RCA partition

For tree centerline set `C_i`, exact point-to-segment distance `d(x,C_i)`, and
positive root-capacity weight `w_i`, site `x_j` is assigned by

```text
owner(x_j) = argmin_i d(x_j, C_i) / w_i.
```

Weights are normalized by their maximum, which does not change the argmin.
Exact ties are resolved by the configured input order. This is a
multiplicatively weighted Voronoi partition of the **complete** arterial
centerlines, not only their tips.

Conservation proof: the finite argmin and deterministic tie break return
exactly one owner for every input site. The implementation copies each site to
only that owner's matrix. Therefore the territories are pairwise disjoint and

```text
sum_i |T_i| = |X| = N.
```

The runner checks that equality and writes the count, fraction, normalized
weight, and centerline-distance p50/p95/maximum for every tree. Root diameter
is only a coronary-dominance proxy. The resulting territories must not be
called patient-specific perfusion territories without independent validation.

## Compact-terminal assignment and capacity proof

Within each arterial territory, every demand site ranks all eligible compact
terminal tips by exact Euclidean distance. Each terminal has the hard Murray
quota `K(d_t)`. Capacitated deferred acceptance produces a complete stable
assignment when aggregate capacity permits it, but production then applies a
stricter locality rule:

```text
assigned terminal = exact nearest compact terminal for every site.
```

The allowed non-nearest reassignment count is zero. Thus capacity may not hide
an under-grown scaffold by transporting sites between compact-terminal Voronoi
territories. If a nearest territory exceeds its terminal quota, the run fails
before distal geometry construction; the scientifically admissible response is
to refine/regrow the compact scaffold or revise a declared biological prior.

The production runner performs this nearest-tip audit before constructing any
distal hierarchy. If a Voronoi cell exceeds its quota or the declared p95/max
distance envelope, it applies deterministic farthest-point refinement:

1. select the first overloaded terminal cell and propose a new compact terminal
   at its farthest owned myocardial demand site;
2. if capacity is satisfied but a distance bound fails, propose the globally
   farthest demand site;
3. recompute the exact discrete Voronoi assignment after each ideal site and
   continue until both quota and distance bounds pass; and
4. grow actual domain- and lumen-constrained branches to those proposed sites,
   then repartition all three arterial territories and repeat the audit.

This is not an unbounded repair loop. Every ideal site is an existing hashed
myocardial demand point; ties are deterministic; each iteration makes its
selected point have zero distance to the *ideal* center set; and configured
round/site limits are explicit resource guards. The ideal proposal is only a
necessary spatial construction. Vascular routing may retain the nonempty
subset that passes the fixed-XCAT, domain, topology, collision, and Murray
constraints because proposal count is not a conserved biological quantity.
The complete hashed demand is then repartitioned and every capacity/locality
gate is recomputed against actual geometry. If a round realizes no proposal,
or the exact gates remain false at the round limit, the run fails and preserves
its diagnostics. It does not substitute an arbitrary offset or move demand to
another terminal.

For distance-only metric `k`-center, farthest-first traversal is the classical
Gonzalez construction with a factor-two approximation for a fixed number of
centers [7]. The present capacity-constrained, threshold-stopping extension is
**not** claimed to inherit that approximation ratio. Its valid guarantees are
the explicit discrete conservation, monotone zeroing of each selected site's
ideal distance, finite resource guard, and complete post-growth re-audit.

For accepted assignments, each site occurs in exactly one terminal group,
every group size is at most its integer quota, and the recursive construction
partitions a parent target set into disjoint child sets until singleton sets are
reached. By induction over that recursion, each accepted site produces exactly
one 8 um leaf and no additional leaf. The planned leaf count is required to
equal the territory demand count, and the three territory counts are required
to equal `N`.

## Geometric and hydraulic constraints

The 0.02 cm production domain is a discrete XCAT shell. For cavity surface
`i`, the admissible cavity-fill set is the subset of the outer interior whose
nearest-surface signed distance is at most one voxel spacing; surfaces
classified as tubular also require Euclidean distance to a sampled surface
point of at most the configured 2.0 cm. A cavity flood fill starts at the
sampled-surface centroid only when that voxel belongs to the admissible set and
is not a wall. Otherwise it starts at the first voxel, in deterministic array
order, satisfying those same predicates. Therefore the fallback changes the
connected-component seed but cannot enlarge the admissible set or cross its
sampled wall. The chosen seed and filled voxel count are logged.

The chamber-versus-tube classification tests whether the sampled-surface
centroid is inside the outer-interior mask. This is a bounded geometric
heuristic, not an anatomical label. Tube-distance and surface-sampling
sensitivity, component connectivity, and rendered overlap with XCAT surfaces
remain required validation; the seed rule alone is not proof that a cavity
surface was classified correctly.

For every generated segment the production path enforces:

1. endpoints and sampled segment interiors remain in the myocardium mask;
2. compact-scaffold lumen capsules and already reserved geometry are respected;
3. parent/child topology is connected and acyclic under the CSV parent IDs;
4. Murray capacity is never exceeded and fixed XCAT diameters never change;
5. a demand endpoint's boundary/collision displacement is at most `r_*`;
6. p95 and maximum assignment distances are recorded and checked against the
   declared scaffold-coverage thresholds; and
7. replay during streaming must reproduce the planned point count and geometry.

The configured 0.9011382559 cm reference distance is the sum of fourteen
hypothetical equal-daughter Murray diameters at L/D=12. It is retained as an
explicit compact-scaffold coverage threshold because it generated the preserved
growth checkpoint. Demand-conditioned routing does not use fixed L/D lengths,
so this sum is **not** a proof or upper bound on actual routed path length.
Actual Euclidean assignment distances and graph-route statistics are separately
recorded. Treating this reference as biology would be scientifically invalid;
future work should replace it with validated order-specific length statistics
and report route-length/tortuosity distributions.

Flow diagnostics use the laminar cylindrical Poiseuille relation

```text
R = 128 mu L / (pi d^4)
```

with the configured viscosity. This is appropriate as a transparent baseline,
but it omits diameter-dependent apparent viscosity, compliance, pulsatility,
autoregulation, and myocardium-vessel interaction. The full CSV structural
auditor validates connectivity, endpoints, diameters, and parent references; it
does not turn those omitted mechanisms into validated physiology.

## Production acceptance gates

A coronary artifact may be promoted only if all of the following pass:

- exact XCAT file hash and immutable fixed-segment geometry;
- connected-domain and route-graph audits;
- compact-growth p95/maximum coverage thresholds;
- exact `N`-site construction and site-matrix hash;
- disjoint/exhaustive LAD/LCX/RCA demand partition;
- sufficient aggregate and per-nearest-territory Murray capacity;
- deterministic demand-guided compact refinement followed by a repeated exact
  nearest-tip audit when the initial checkpoint is spatially insufficient;
- zero non-nearest demand reassignment;
- zero unplaceable distal branches;
- exact domain/capsule and endpoint-displacement bounds;
- exact demand-to-leaf conservation;
- compact and full-CSV topology/diameter audits; and
- a completed manifest that labels the result arterial-only and predicted.

No failed or partial CSV is authoritative. A failed gate is evidence about a
model assumption or discretization and must be preserved and diagnosed, not
silenced by an undocumented tolerance change.

The coronary production launcher defaults `VTS_CHECKPOINT_KEEP` to one million,
effectively disabling automatic checkpoint pruning within the bounded run.
This preserves intermediate and failed scientific evidence. Any smaller value
must be an explicit operator override and remains subject to the Artin storage
cap; the launcher never deletes prior output directories or logs.

## Development validation evidence (2026-07-16)

Two checkpoint replays used the coarse 0.05 cm smoke domain to exercise the new
demand contract without claiming scientific geometry:

- With 5,000 BCC sites, the LAD received 1,827 sites; 8 of its 115 retained
  compact terminals had empty discrete cells. BCC spacing was 4.81 mm, so this
  test was too sparse to resolve terminal pairs separated by less than 1 mm.
- With 50,000 BCC sites, the LAD received 18,459 sites; 2 compact terminals
  still had empty cells, while the largest cell contained 1,201 sites. The
  nearest-tip p95 and maximum distances were 18.414 and 30.928 mm. Those values
  differ materially from centerline coverage and demonstrated that the old
  centerline-only stop test was not sufficient for a terminal-origin distal
  constructor.

Both runs stopped before distal geometry and remain diagnostic artifacts. No
threshold was relaxed. These failures motivated the exact full-density
nearest-terminal audit and demand-guided compact refinement above. The
production 0.02 cm / 2,545,000-site result must be judged by its own manifest
and audits, not by extrapolation from these coarse counts.

### Full-density route-graph reachability experiment

The first full-density demand-refinement attempt used the preserved round-10
checkpoint and the 0.02 cm domain (`28,234,937` voxels, `225.879496 cm^3`). The
exact demand partition was LAD `864,987`, LCX `740,220`, and RCA `939,793`.
Nearest-terminal capacity/locality failures produced 66, 58, and 65 ideal
compact-refinement sites, respectively. These 189 coordinates were selected
before route-graph testing and are preserved in the failed-run artifact.

With block stride 5 (nominal 1.0 mm) and the inherited seeded 0.08 cm jitter,
the route graph contained `280,627` nodes and 424 components; its largest
component contained 99.57% of nodes and 353 nodes were isolated. Four of the
189 proposal sites mapped to components containing no active arterial seed.
The zero-unreachable gate stopped the run before growth.

This failure does not by itself distinguish a disconnected anatomical mask
from a coarse or jitter-sensitive graph discretization. The predeclared
read-only convergence experiment compares `(stride, jitter_cm)` cases
`(5,0.08)`, `(5,0)`, `(4,0)`, and `(3,0)` on the same domain, checkpoint, and
proposal coordinates. It records component counts, largest-component
fraction, isolated nodes, proposal snap distances, and target reachability.
The executable protocol is
`scripts/diagnose_coronary_route_graph.jl`; it refuses to reuse an output
directory and hashes the XCAT, checkpoint, and proposal inputs in its manifest.

The completed results were:

| Block stride | Jitter (cm) | Nodes | Components | Largest fraction | Isolated nodes | Unreachable proposals | Max snap (mm) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.08 | 280,627 | 424 | 0.995724 | 353 | 4/189 | 1.347613 |
| 5 | 0 | 280,627 | 302 | 0.996515 | 248 | 3/189 | 0.799902 |
| 4 | 0 | 521,372 | 281 | 0.997332 | 221 | 4/189 | 0.613956 |
| 3 | 0 | 1,172,495 | 269 | 0.998029 | 204 | 3/189 | 0.492694 |

Removing jitter improves global connectivity and snap distance, but simple
resolution refinement gives the nonmonotone unreachable sequence `4,3,4,3`
and never reaches zero. Thus neither jitter removal nor stride reduction is an
accepted production fix. Three sites persist in every non-jittered case: LCX
proposal 11 occupies an isolated graph node, while LCX proposal 49 and RCA
proposal 25 occupy the same disconnected component (173, 286, and 532 sampled
nodes at strides 5, 4, and 3). This pattern motivates a direct six-face voxel
component audit using `scripts/audit_coronary_domain_connectivity.jl`. A mask
component may be excluded from coronary demand only after its exact volume,
demand count, XCAT relationship, and lack of connection to the declared
grown compact arterial scaffold are recorded. The audit uses six-face voxel
connectivity and seeds every component containing an in-domain endpoint of a
grown segment from the hash-validated checkpoint; it does not enlarge a search
radius around the pre-cavity coarse seed. Allowing a nonzero unreachable
fraction remains unacceptable.

Six-face adjacency is the acceptance topology because a shared voxel face has
positive area, whereas edge-only and corner-only contacts have zero shared
area and cannot contain a positive-radius vessel. This is a necessary, not a
sufficient, finite-lumen condition: subsequent centerline, capsule, and outlet
placement gates still apply. The component-classification audit therefore also
computes 18- and 26-neighbor closures as diagnostics, but it never uses those
zero-area contacts to make demand eligible. For every six-face-disconnected
component it records the exact voxel count and volume, voxel bounding box and
centroid, exact number of deterministic demand sites, any refinement proposals,
and the closest sampled point on the declared XCAT pericardial/chamber/tube
boundaries. It exports every disconnected voxel rather than retaining only a
summary. The sampled-boundary distance identifies the XCAT boundary associated
with a component; it is not claimed to be an exact NURBS signed distance.

An endpoint-only rule is not yet sufficient: a component without a grown
endpoint might still be directly accessible from a fixed XCAT artery under the
declared external-entry allowance. The conservative eligibility rule under
evaluation therefore retains both seeded components and every component that
cannot be proven beyond that fixed-vessel bound. Let the full mask be the
disjoint union `M = C_1 union ... union C_k`; let `S` be the set of in-domain
grown-segment endpoint voxels; let `G` be the declared maximum XCAT entry gap;
and let `h` be a voxel's half diagonal. For fixed centerline segment `T_j` with
radius `r_j` in tree `q`, let `rho_q` be the compact daughter radius actually
used by the checkpoint, and define

```text
b_i = min over voxel centers c in C_i and fixed segments j
      max(distance(c, T_j) - h - r_j - rho_q, 0).
```

Distance to a closed segment is 1-Lipschitz. Every point `x` in the voxel
centered at `c` satisfies `distance(x,T_j) >= distance(c,T_j)-h`. The extra
`rho_q` matches the existing growth rule, which expands the supplied parent
lumen by the daughter radius when measuring its free external bridge.
Consequently `b_i > G` proves that the entire component is beyond the permitted
direct fixed-lumen entry gap for that compact daughter. The converse is not asserted: `b_i <= G` means only that
fixed-vessel access is geometrically possible at voxel resolution, not that a
collision-free or physiologically valid route exists. The eligible mask is

```text
E = union { C_i : C_i intersect S is nonempty or b_i <= G }.
```

This rule is deterministic and cannot create tissue, bridge a gap, move a
demand site, or alter fixed anatomy; by construction `E` is a subset of `M`.
Every removed component both lacks a grown endpoint and is provably beyond the
fixed-vessel entry limit. Components satisfying `b_i <= G` are retained even
if later routing cannot use them, avoiding a false claim that a lower bound is
an access proof. The executable fixed-vessel audit is
`scripts/audit_disconnected_fixed_vessel_access.jl`; it hashes its checkpoint
and disconnected-voxel input and exports both the rigorous lower bound and the
actual voxel-center gap. If this rule is adopted, the exact `N = 2,545,000` BCC
quadrature must be regenerated directly on `E`—not projected from `M`—so outlet
conservation remains exact. The full mask, excluded mask, component CSVs,
hashes, and pre/post volumes must remain in the run manifest. The rule may be
enabled only if every preserved grown segment also passes the unchanged domain
audit on `E`; otherwise it fails closed and the scaffold/domain model must be
revised.

### Component/access audit result and accepted domain policy

The exact 0.02 cm audit found 3,178 six-face components in the final XCAT
shell. The largest contains 28,198,428 of 28,234,937 voxels
(`0.9987069566`); the other 3,177 components contain 36,509 voxels
(`0.292072 cm^3`, `0.129304%`). Of the 3,174 components not containing a grown
endpoint, 2,640 connect to the arterial-seeded union only when edge contacts
are admitted and 2,941 only when edge/corner contacts are admitted. Those
contacts have zero shared area and are diagnostic, not eligible routes.

The fixed-lumen Lipschitz audit evaluated all 36,500 voxels outside the union
of endpoint-seeded components against all 542 immutable XCAT arterial segments,
including the 0.101594 mm compact daughter radius. It proved 3,173/3,174
components beyond the declared 5 mm external-entry bound. The sole possible
component is one voxel, contains zero demand sites, and has a 2.677 mm rigorous
lower-bound gap to RCA1. Thus fixed-artery proximity does not explain the
failed proposal components.

The endpoint/access policy was nevertheless rejected. Restricting the existing
round-10 checkpoint to endpoint-seeded components invalidates four grown RCA
segments. Exact half-voxel traversal found that segments 430 and 1338--1340
(diameters 406.375 and 501.103 micrometers) step through six one- or two-voxel
components numbered 20, 40, 123, 154, 208, and 558. These components have
zero-area edge contacts with the main tissue; five contain no demand and one
contains one demand site. Their nearest sampled LV/RV boundary signed distances
are negative, consistent with cavity-subtraction fragments rather than a
resolved positive-area myocardial route. Retaining them merely to make the
checkpoint pass would therefore be an anatomical patch, not a valid solution.

Chronological replay of every preserved compact-growth checkpoint establishes
the causal boundary: rounds 1--3 have zero predicted segments touching any
disconnected component; round 4 first introduces segment 430/component 558;
round 8 introduces the other three segments/six-component set. The last clean
checkpoint is round 3, SHA-256
`a86988e03f426ad0ddd72c461e5b7d0cc21601d8fc9e16fc16d4c35e921192db`.
The original compact growth is short enough that reusing even this clean prefix
is unnecessary.

The accepted production policy is therefore a fresh compact growth from the
immutable XCAT LAD/LCX/RCA anatomy on the single largest six-face component.
This follows the declared biological model that the supplied coronary demand
domain is one connected myocardial tissue compartment. The policy has a 0.99
minimum-largest-component gate, exports every excluded voxel and every component
size with hashes, and regenerates the exact 2,545,000-site BCC quadrature on the
eligible component. It cannot add tissue or bridge a cavity. The route graph
uses zero jitter, and the unreachable-target fraction is exactly zero. Any
fresh segment that leaves this component, any inaccessible target, or any later
capacity/locality/collision failure stops the run.

### Fresh-run route-graph failure and constructive correction (2026-07-17)

The first fresh run under the accepted largest-component policy is preserved
at remote output
`coronary_largest_component_8um_20260717_025737`, with its log of the same
stem. It independently reproduced the full/eligible/excluded counts above and
then stopped before adding a branch. The stride-5 route graph had 279,414
nodes and 31 components; the dominant component contained 279,383 nodes
(`99.9889%`), 29 nodes were isolated, and 41 of 519,448 compact-growth coverage
sites mapped to components containing no LAD, LCX, or RCA seed. The observed
unreachable fraction was approximately `7.89e-5`, but the declared maximum was
and remains exactly zero. No checkpoint or geometry CSV was produced. The
failure artifacts `launcher_manifest.txt`, `domain_components.csv`,
`excluded_domain_voxels.csv`, and `growth_progress.csv` are retained.

This result distinguishes tissue topology from graph topology. Let `M` be the
accepted six-face-connected voxel mask and partition its lattice into aligned
`s x s x s` coarse blocks. Inside each occupied block `B`, let
`C_B1, ..., C_Bm` be its six-face components. The topology-preserving route
construction forms one quotient vertex for every `C_Bi`, not merely one for
every occupied block. Two quotient vertices in neighboring blocks are adjacent
when they contain a pair of foreground voxels sharing a positive-area face.
Every six-face path in `M` projects to a walk in this quotient, so

```text
M six-face connected  =>  the complete block-component quotient is connected.
```

The existing Euclidean graph edges have already passed the in-domain segment
predicate and are unioned first. The block faces are then scanned in fixed
`+x,+y,+z` order. A portal is retained only when its face-adjacent voxel pair
joins two union-find groups that are still distinct. Within each involved
block, deterministic breadth-first search reconstructs a six-face path from
the component representative to the portal. The implementation inserts the
voxel centers on those paths as required graph waypoints and rechecks every
edge against the route mask. Thus the correction is a constructive spanning
certificate, not an increased `k`, randomized jitter, or an unreachable-site
tolerance.

For isotropic voxel width `h`, each required connector edge has length `h` and
joins centers of two face-adjacent foreground cubes. Its open segment lies in
their union, hence within the voxelized tissue. Within-block BFS paths have the
same property edge by edge. If `q` union groups exist after legal Euclidean
edges and all local components are represented, at most `q-1` portal paths are
required. The construction fails closed unless (1) the supplied coarse points
cover every foreground block, (2) the quotient becomes one union group, (3)
every inserted edge passes the domain predicate, and (4) the final route graph
has exactly one connected component. The production configuration additionally
retains `max_unclaimed_target_fraction = 0.0`.

The adversarial regression mask contains two disconnected tissue pieces inside
one coarse block that connect only through a neighboring block. Its ordinary
one-point-per-block Euclidean graph has two components; the quotient procedure
must represent the omitted local component, add only face-adjacent in-domain
edges, and produce exactly one graph component. This test is intentionally a
case that cannot be repaired by claiming the omitted tissue is anatomically
disconnected.

### Constructively connected fresh run and refinement failure (2026-07-17)

The corrected fresh run is preserved at remote output
`coronary_topology_connected_8um_20260717_033402`, with a log of the same
stem. It reproduced 28,234,937 full-mask voxels, selected the 28,198,428-voxel
largest six-face component, and preserved all 36,509 excluded voxels in the
audit CSV. The topology construction began from 31 Euclidean graph components.
It represented all 280,492 within-block tissue components, found 1,109 quotient
groups after unioning already-legal graph edges, and added exactly 1,108 portal
paths. Those paths required 1,078 omitted local-component representatives,
5,412 waypoint nodes, and 6,520 face-adjacent edges. The final graph had
285,904 nodes, 2,595,331 undirected edges, one component, no isolated nodes,
and zero unreachable coverage sites. These counts are the constructive
connectivity certificate for this specific input, not a claim that graph
connectivity alone proves finite-lumen feasibility.

Compact growth then passed its declared stop rule with p95 distance 9.000 mm
and maximum distance 16.7356 mm, below bounds 9.0113826 and 18.0228 mm. It
added 194 LAD, 225 LCX, and 245 RCA branches. Topology, immutable XCAT geometry,
Murray capacity, and the complete in-domain capsule audit passed for all three
trees. The exact BCC construction produced 2,544,986 lattice sites plus 14
deterministic farthest-voxel supplements. Its initial arterial partition was
1,125,658 LAD, 493,580 LCX, and 925,762 RCA sites, summing exactly to
2,545,000.

The first exact nearest-terminal audit correctly rejected that compact
scaffold as the final 8 um construction boundary. LAD had 20 overloaded
terminals and maximum utilization 6.573853; LCX had 5 and maximum utilization
1.740906; RCA had 18 and maximum utilization 4.475220. Deterministic ideal
refinement proposed 103, 30, and 65 sites. Ordinary shortest paths plus a final
straight snap to each exact proposal admitted only 5 LAD, 2 LCX, and 17 RCA
branches. In a logged LCX example, the final snap retraced the penultimate
graph edge, so the capsule self-overlap predicate rejected the branch. The run
then stopped because the runner incorrectly treated all 198 ideal proposals as
a conserved all-or-none branch count. The partial diagnostic files and log are
retained; no output was promoted.

### Conserved quantities and admissible partial refinement

The correction begins by separating biological demand from a numerical search
proposal. Let `X` be the hashed set of 2,545,000 equal-weight myocardial demand
sites, `T` the current compact terminal set, and `P(T)` the deterministic set
of ideal farthest-point refinement proposals. The elements of `X` are the
conserved model outlets. The elements of `P(T)` are obstacle-free covering
centers used to ask whether another compact branch is useful; they have no
independent flow or tissue weight. Therefore **proposal sites are not conserved
outlets**.

For a proposal `p`, routing terminates at the nearest topology-preserving graph
node `g(p)`, with the predeclared and measured snap bound

```text
||p - g(p)|| <= delta_graph,       delta_graph <= 0.762 mm in this run.
```

No final straight segment from `g(p)` back to `p` is inserted. This avoids a
geometrically unnecessary edge that can retrace the collision-free graph path.
It does not move a demand site: `p` remains a member of `X` when it was selected
from demand, and the complete set `X` is repartitioned against the actual new
terminal geometry. The graph-snap bound is thus a bound on placement of a
candidate compact covering center, not permission to reassign or displace an
8 um outlet.

Let `A` be any nonempty subset of proposed branches whose complete centerline
and radius capsule pass the fixed-XCAT entry, tissue-domain, self/cross-lumen,
topology, and Murray predicates. It is scientifically valid to retain `A`
without retaining `P(T) \\ A` because proposal cardinality is not an invariant.
After each such partial round, the runner recomputes from scratch:

```text
owner(x) = argmin_i distance(x, complete_tree_i) / w_i
terminal(x) = argmin_{t in T_i} distance(x, t)
load(t) = |{x : terminal(x) = t}|
```

and accepts only if every `load(t) <= K(d_t)`, every compact terminal has
positive demand, all per-tree p95/maximum distance bounds pass, and the three
territory counts still sum exactly to `|X|`. Nearest-terminal ownership can
change nonmonotonically when geometry is added, so no monotone improvement of
capacity or distance is assumed. Exact re-audit, rather than proposal count,
is the acceptance proof. A refinement round that admits zero branches stops;
configured site and round limits also make the outer process finite.

### Obstacle-aware graph routing and termination argument

Initial terminal-tip construction and refinement now use lazy obstacle-aware
A* on the constructively connected route graph. Coarse graphs do not have a
dense voxel-to-node array, so legal
source nodes are found through the graph's spatial index, then subjected to the
same exact external-entry gap, in-domain connector, point-clearance, and lumen-
capsule predicates as dense graphs. This changes candidate enumeration only;
it does not relax a physical predicate.

For each proposal, A* first finds the least-cost path among currently permitted
edges. Every graph-edge capsule on that path is checked against existing and
reserved vessels. If an edge collision is found, at least one offending graph
edge is added to the tree's persistent forbidden-edge set and A* is repeated.
Because the route graph is a **finite graph**, each obstacle-reroute iteration
strictly enlarges a finite forbidden set. The A* loop must therefore terminate
with an edge-obstacle-clear path or with no path. The later transaction still
checks the whole route for self-overlap, the connected-parent exit rule,
Murray-induced ancestor expansion, domain occupancy, and final topology; those
checks may reject an A* path once, but cannot create an unbounded reroute loop.
A no-path or rejected result is recorded as an unfilled proposal and is never
replaced by random jitter, tolerance expansion, or off-domain geometry.

The accepted compact scaffold is now serialized immediately after its coverage,
topology, immutable-XCAT, Murray-capacity, and domain-capsule gates pass and
before demand refinement begins. The append-only artifact refuses to overwrite
an existing completed or partial file, records its acceptance basis and growth
round, and is SHA-256 hashed. Thus later falsification of a refinement model
does not lose the last scientifically accepted stage and does not require
reconstructing it from a failed run.

### Bounded-A* refinement falsification and the coverage-observable correction

The fresh bounded-A* run is preserved at remote output
`coronary_bounded_astar_8um_20260717_044036`, with a log of the same stem. Its
last accepted compact scaffold is
`accepted_compact_growth_checkpoint.jls`, SHA-256
`ad7be09dabe964f4927447d7e5eeb47a7b5248ef74dca6fc2311136e30c31e41`.
No final CSV was promoted. This run reproduced the domain, graph, initial
growth, and BCC counts above. Obstacle-aware refinement admitted 62 LAD, 4 LCX,
and 30 RCA branches in the first outer round; 18, 1, and 9 in the second; 1,
0, and 4 in the third; and none in the fourth. All accepted intermediate trees
continued to pass topology, immutable-XCAT geometry, fixed-segment Murray
capacity, and complete in-domain capsule gates.

The final exact repartition still conserved all 2,545,000 demand sites:
1,244,787 LAD, 375,789 LCX, and 924,424 RCA. The final nearest-terminal audit
rejected the model:

| tree | compact terminals | overloaded terminals | maximum utilization | terminal p95 | terminal maximum |
|---|---:|---:|---:|---:|---:|
| LAD | 185 | 11 | 1.549561 | 11.546294 mm | 20.657318 mm |
| LCX | 129 | 0 | 0.784424 | 14.621625 mm | 22.826128 mm |
| RCA | 177 | 14 | 1.719482 | 11.448821 mm | 17.066678 mm |

The route search was not the remaining limiting approximation. Lazy A* found
many alternative obstacle-clear graph paths, and admitted 129 total branches
that the ordinary shortest-path refinement had missed. The terminal audit
nevertheless saturated because the compact tree was constructed under the
wrong coverage observable and only then refined append-only. Later additions
had to enlarge already committed Murray ancestors. When that enlargement made
an existing predicted capsule overlap another nonlocal capsule, monotonicity
correctly excluded every downstream attachment whose added terminal would
enlarge the same ancestor. Other paths were rejected by exact self-clearance.
Weakening either test would turn a falsified geometry into an overlapping
vessel model.

Let `C_i` be the complete compact centerline of tree `i`, and let `T_i` be the
predicted compact terminal tips from which distal demand-conditioned beds may
actually originate. Because `T_i` is a subset of `C_i`, for every myocardial
demand point `x`,

```text
distance(x, C_i) <= distance(x, T_i).
```

The former compact-growth gate is therefore only a lower bound on the required
terminal distance. The run is a constructive counterexample: all-centerline
p95 passed at 9.000 mm while terminal-tip p95 later measured 26.002, 16.388,
and 18.244 mm before refinement. No theorem permits substituting the first
observable for the second.

The next reference construction consequently uses two separate quantities:

```text
territory_owner(x) = argmin_i distance(x, C_i) / w_i
outlet_gap(x)       = distance(x, T_territory_owner(x)).
```

Centerlines still determine the weighted LAD/LCX/RCA territorial competition;
predicted terminal tips determine which owned tissue needs another compact
outlet and whether the construction envelope is satisfied. Before a tree has
its first predicted terminal, its deterministic centerline distance is used
only to rank a seed proposal; its terminal coverage remains infinite and
cannot pass. In terminal-coverage mode, every accepted growth transaction must
increase that tree's predicted terminal count by exactly one. The compact stop
rule is then applied to `outlet_gap`, followed by the unchanged exact BCC
partition, nearest-terminal capacity/locality audit, and finite-radius gates.

This is a correction of a necessary observable, not a relaxation. On the same
tree and target sample, replacing centerline distance with terminal distance
can only maintain or increase every reported gap. The sparse construction
quadrature remains a numerical search set; the complete hashed BCC demand is
still the acceptance set. A fresh run is required because append-only repair
cannot remove the path dependence of a scaffold already optimized against
`distance(x,C)`.

### Terminal-tip run falsification and invariant corrections (2026-07-17)

The first fresh terminal-tip run is preserved, unmodified, at remote output
`coronary_terminal_tip_astar_8um_20260717_055634`, with a log of the same stem.
The immutable XCAT input SHA-256 was
`6a082f348528320e6151f65384acf0fe66b48e7095ebd510e342c8a1aa07de75`.
The last checkpoint was round 24,
`growth_checkpoint_round000024_20260717_072404.jls`, SHA-256
`066fd13ef8df5d7fa55f0a49881a3a54a493c2b9d143ecdba0a382e9d48391d8`.
The completed failure log SHA-256 is
`0751912adea815afe1d1a6fdfd2b7e3ff725a0b4498b5838dbe0881e0f0aa34d`.
No final arterial CSV was written or promoted.

The run began at 05:56:39 PDT and failed at 07:48:01 PDT. At the last recorded
progress row, round 25 had admitted 1,288 branches and reported terminal-tip
p95 `10.5470375 mm` and maximum `19.9539470 mm`, versus required bounds
`9.0113826 mm` and `18.0228 mm`. Per-tree admitted counts and p95 values were
LAD `624/8.525 mm`, LCX `311/9.891 mm`, and RCA `353/12.172 mm`. Round 29
admitted no branch, after which the fail-closed domain audit found LAD
predicted segments 4291 and 5366 outside the route mask. This exposed two
independent implementation defects; neither is evidence that the biological
or clearance constraints should be weakened.

#### Exact centerline containment and transactional splitting

The former segment predicate checked uniformly spaced points no farther apart
than half a voxel. That is a convergence approximation, not a containment
proof. A segment may cross a thin corner of an excluded voxel between samples,
and changing the segment partition changes the sample phase. Therefore the
old predicate did not satisfy the necessary subdivision identity

```text
inside([a,b]) = inside([a,s]) and inside([s,b]),  s in [a,b].
```

Checkpoint topology localized both failures to this mechanism. Segment 4291
was the appended downstream half created when segment 4264 was split, and
segment 5366 was the appended downstream half created when segment 5365 was
split. The two centerline partitions were, in centimeters,

```text
4264/4291:
[10.9368943202, 24.6277064217, 29.5502200000]
 -> [10.9218943202, 24.6527064217, 29.5202200000]
 -> [10.9068943202, 24.6777064217, 29.4902200000]

5365/5366:
[16.8994752673, 18.6180826148, 27.0482096290]
 -> [16.8731847938, 18.6278945182, 27.0292148145]
 -> [16.8468943202, 18.6377064217, 27.0102200000]
```

The correction uses deterministic three-dimensional voxel traversal. Let the
mask geometry be the union of its closed foreground voxel cubes and
parameterize the centerline as `x(t)=a+t(b-a)`, `0<=t<=1`. Closed cubes avoid
assigning a shared face, edge, or corner to one arbitrary neighbor. The
centerline intersections with axis-aligned voxel planes form a finite ordered
event set. Between consecutive events, every moving coordinate occupies one
constant voxel interval; a coordinate that is stationary on a plane belongs
to both adjacent closed cubes. At an event, each crossing coordinate likewise
belongs to both adjacent cubes. The implementation checks both endpoints,
every event, and the finite adjacent-cell set of every open interval. These
checks are sufficient because mask membership cannot change elsewhere. They
are also unchanged by inserting any collinear split point, which proves the
subdivision identity for the voxelized centerline model.

An ulp-scale discrepancy between a grid-plane coordinate and its independently
reconstructed boundary is classified as a zero-time event using a
machine-precision forward-error bound. The same bound identifies a coordinate
that represents a grid plane; it does not dilate a voxel or add an anatomical
tolerance. Centerline containment remains distinct from positive-radius
capsule containment and from error in the XCAT-derived tissue surface.

Growth is now transactional across a split. After committing the candidate
split and propagating Murray diameters, the simulator applies the shared exact
predicate to the modified original segment and every appended segment,
including the downstream half. Any failure restores vertices, segments,
topology, terminal counts, and diameters to the pre-transaction snapshot and
records `route_domain_escape`. Thus an accepted transaction cannot introduce
the failure class seen in segments 4291 and 5366.

#### Finite exhaustive frontier search

Production used `frontier_batch=28` and `frontier_candidate_factor=64`, so at
most 1,792 farthest candidates per active tree were attempted in a round. At
round 25 the owned construction territories contained 253,402 LAD, 97,974 LCX,
and 168,072 RCA sites. The eligible subsets were not exhausted or recorded.
Consequently, “no valid branch” at round 29 meant only that no branch was valid
in the truncated farthest sets; it was not a certificate over the finite owner
frontiers. A rejected far point could hide an untested feasible point.

The coronary reference configuration now orders **all** eligible owned sites
by decreasing terminal-tip gap, with original site index as the deterministic
tie break. No physical, biological, topology, domain, Murray, or clearance
predicate is changed. Minimum same-batch separation is tested only against
already accepted targets, so a rejected proposal cannot suppress a nearby
feasible proposal. A batch still ends after its configured number of accepted
branches. If an entire round accepts none, no accepted-separation skip can have
occurred and every eligible member of each finite owner frontier has been
processed. The stop then has a finite discrete search certificate.

This certificate is deliberately narrow. It does not prove that no feasible
continuous centerline exists between quadrature sites or outside the finite
route graph. It proves only exhaustion of the declared discrete construction
model; graph-resolution and quadrature sensitivity remain required before a
biological conclusion.

The round-24 checkpoint already contains both invalid split segments and must
not be resumed. The next production attempt must start fresh. Acceptance
requires all existing final gates plus the following falsification tests:

1. any difference between whole-segment and collinearly partitioned mask
   containment falsifies the traversal;
2. any accepted transaction that leaves an affected predicted segment outside
   the route mask falsifies transactional growth;
3. a no-progress production stop that has not exhausted the finite eligible
   owner frontiers falsifies the stop reason; and
4. a partial checkpoint or failed audit remains diagnostic evidence and cannot
   be promoted as a FlowSim input.

Local validation on Julia 1.12.6 passed all 3,848 package tests. Focused
regressions include (1) a segment that clips an excluded voxel between every
legacy uniform sample, (2) invariance of the exact result after a collinear
split, (3) the near-parallel grid-plane roundoff case, (4) exact rollback of an
invalid split transaction, and (5) a construction in which a one-candidate
pool falsely saturates while exhaustive ordering reaches the next feasible
site under the unchanged maximum-branch-length constraint.

Focused Linux validation on the SSH host with Julia 1.11.9 then passed 3,653
checks covering the same domain, production-workflow, transactional growth,
frontier-exhaustion, spatial-index, Murray, subdivision, and export test files.

## Route to a full artery-capillary-vein model

The next stage should not clone each arterial twig into a paired vein. Major
epicardial arteries and veins can be constrained by their XCAT centerlines, but
intramyocardial arterioles and venules terminate into a cross-connected
capillary plexus. Kaimovitz et al. reconstructed the porcine venous system as
epicardial, transmural, and perfusion subnetworks, using major veins and the
arterial capillary boundary as constraints [6]. That is the relevant design
pattern for FullVascularTreeSim:

1. preserve XCAT coronary sinus/great, middle, and small cardiac venous trunks;
2. generate separate venous demand/collection territories with venous
   morphometric laws and lower-pressure capacity constraints;
3. construct a capillary exchange graph between arterial and venous boundary
   sets rather than enforcing one-to-one artery/vein pairing; and
4. validate mass conservation, pressure ordering, nonnegative flow, and
   phase-dependent intramyocardial pressure in the closed FlowSim circuit.

That extension requires its own documented data priors and validation. The
current arterial artifact should remain a stable baseline.

## References

1. Mittal N, Zhou Y, Ung S, Linares C, Molloi S, Kassab GS. “A computer
   reconstruction of the entire coronary arterial tree based on detailed
   morphometric data.” *Annals of Biomedical Engineering* 33 (2005): 1015–1026.
   [PubMed 16133910](https://pubmed.ncbi.nlm.nih.gov/16133910/),
   doi:10.1007/s10439-005-5758-z.
2. Campbell DJ et al. “Obesity Is Associated with Lower Coronary Microvascular
   Density.” *PLoS ONE* (2013).
   [PMC3843695](https://pmc.ncbi.nlm.nih.gov/articles/PMC3843695/).
3. Tomanek RJ. “The coronary capillary bed and its role in blood flow and oxygen
   delivery: A review.” *Anatomical Record* (2022).
   [PMC9796134](https://pmc.ncbi.nlm.nih.gov/articles/PMC9796134/).
4. Taylor AJ et al. “Systematic review and meta-analysis of Murray's law in the
   coronary arterial circulation.” *American Journal of Physiology-Heart and
   Circulatory Physiology* (2024).
   [PMC11380967](https://pmc.ncbi.nlm.nih.gov/articles/PMC11380967/).
5. Algranati D et al. “Mechanisms of myocardium-coronary vessel interaction.”
   *American Journal of Physiology-Heart and Circulatory Physiology* (2010).
   [PMC2838558](https://pmc.ncbi.nlm.nih.gov/articles/PMC2838558/).
6. Kaimovitz B, Lanir Y, Kassab GS. “A full 3-D reconstruction of the entire
   porcine coronary vasculature.” *American Journal of Physiology-Heart and
   Circulatory Physiology* 299 (2010): H1064–H1076.
   [PubMed 20622105](https://pubmed.ncbi.nlm.nih.gov/20622105/),
   doi:10.1152/ajpheart.00151.2010.
7. Gonzalez TF. “Clustering to minimize the maximum intercluster distance.”
   *Theoretical Computer Science* 38 (1985): 293–306.
   doi:10.1016/0304-3975(85)90224-5.
