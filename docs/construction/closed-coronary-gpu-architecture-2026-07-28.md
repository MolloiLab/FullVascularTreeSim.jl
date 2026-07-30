# Closed Coronary Construction and GPU Architecture

Date: 2026-07-28  
Status: active design contract for `examples/run_coronary_full_vascular.jl`

## Scientific claim boundary

The output is a deterministic, physics-constrained hypothesis for unresolved
coronary arteries, veins, and reduced-order microvascular exchange conditioned
on the fixed XCAT anatomy and declared priors. It is not a reconstruction of
vessels that were not measured, and a 0.5 mm spatial p95 is not 0.5 mm anatomy
error. Patient-specific flow accuracy requires patient-specific perfusion and
pressure data that this XCAT phantom does not contain.

The flow-facing network is closed from aortic boundary to right-atrial
boundary. Degree-one nodes are permitted only at those declared external
boundaries. Every predicted arterial terminal is paired with a venous terminal
through a microvascular exchange model. No internal macroscopic terminal is
exported as an unconnected flow boundary. The explicit artery and vein
conduits remain trees; physiological loops are represented in the
cross-connected capillary exchange layer. Inventing explicit capillary
centerlines unsupported by the XCAT data would give a more visually loopy
graph but a less defensible anatomical claim.

## Evidence that determines the model

The design follows several distinct bodies of evidence rather than treating
one scaling equation as ground truth.

- Murray's original minimum-work result motivates the cubic relation when
  Poiseuille transport and blood-maintenance work are the assumed costs
  ([Murray, 1926](https://doi.org/10.1085/jgp.9.6.835)).
- Coronary measurements do not identify a universal exponent of three. A
  recent systematic review reported a pooled flow-diameter exponent of 2.39,
  with a 95% interval of 2.24--2.54 and very high heterogeneity. Therefore
  `gamma = 3` is a declared reference hypothesis and must be accompanied by
  exponent sensitivity, not described as measured truth
  ([Finet-law meta-analysis](https://pubmed.ncbi.nlm.nih.gov/38787386/)).
- Full porcine reconstructions contain millions of arterial segments and about
  17.1 million venous segments; the combined coronary circuit was about 27.3
  million segments. This supports a multiscale reduced interface instead of a
  claim that a few thousand explicit conduits resolve the literal capillary
  anatomy
  ([full porcine coronary reconstruction](https://pmc.ncbi.nlm.nih.gov/articles/PMC2957345/),
  [arterial reconstruction](https://pubmed.ncbi.nlm.nih.gov/16133910/)).
- Coronary capillaries are not trees. Measured Y, T, H, hairpin, and
  cross-connection patterns connect arteriolar and venular zones
  ([Kassab and Fung, 1994](https://doi.org/10.1152/ajpheart.1994.267.1.H319)).
- Coronary veins are not merely arteries with reversed arrows. Porcine venules
  are wavy, often elliptical, and converge differently; epicardial venous
  arcades and anastomoses occur, and veins larger than 200 micrometres contain
  more vascular volume than the corresponding arteries
  ([Kassab, Lin, and Fung, 1994](https://pubmed.ncbi.nlm.nih.gov/7810711/)).
- Apparent viscosity varies strongly with vessel diameter and hematocrit in
  the microcirculation. The reduced resistance model uses the Pries relation;
  constant viscosity is not silently extended to 8 micrometres
  ([Pries, Neuhaus, and Gaehtgens, 1992](https://pubmed.ncbi.nlm.nih.gov/1481902/)).
- Hybrid image/synthetic coronary models are established practice because
  clinical images resolve only the larger vessels. Competing trees, prescribed
  flow fractions, nonintersection, and morphometric validation are relevant
  precedents
  ([hybrid cardiac CCO](https://www.embs.org/tbme/articles/generation-of-patient-specific-cardiac-vascular-networks-a-hybrid-image-based-and-synthetic-geometric-model/),
  [adaptive CCO](https://pmc.ncbi.nlm.nih.gov/articles/PMC7969782/),
  [OpenCCO](https://www.ipol.im/pub/art/2023/477/)).
- Weighted Voronoi competition coupled to prescribed flow is a useful recent
  multi-source construction principle. In this project it motivates the fixed
  source atlas, but it does not substitute for measured perfusion
  ([COAT](https://doi.org/10.1016/j.cmpb.2026.109537)).
- A modern personalized coronary study found large flow-distribution errors
  when Murray-derived boundary conditions were used without perfusion-image
  calibration. This is why the simulator separates geometric Murray
  consistency from claims of patient-specific hemodynamic accuracy
  ([Keshavarz-Motamed et al. framework](https://pmc.ncbi.nlm.nih.gov/articles/PMC10462196/)).

## Fixed anatomy and the source atlas

The supplied XCAT LAD, LCX, RCA, and coronary venous surfaces are sampled into
immutable centerlines with immutable source diameters. The NURBS caps and
centerline-to-surface distance are not assumed to be transverse lumen
measurements, so nonmonotone fixed diameters are recorded rather than repaired.
They participate in resistance audits but are not interpreted as exact integer
terminal capacities under the `measured_resistance` policy.

Earlier versions assigned every tissue site nearest a named label to one
synthetic root. That could create one root carrying an entire named territory,
duplicating the supplied trunk and creating a several-millimetre predicted
vessel. A read-only audit of the supplied XCAT centerlines found that this was
not caused by anomalously long fixed segments: representative root-adjacent
segments were only about 0.54--0.81 mm long. It was a source-ownership defect.
The active policy instead defines a fixed-segment Voronoi atlas:

\[
s(i)=\mathop{\arg\min}_{e\in E_{\mathrm{XCAT}}}
       \operatorname{dist}(x_i,e),
\]

with deterministic segment-index tie breaking. Sites with the same `s(i)`
form one side-branch territory. The original surface label remains provenance
and bounds alternative anchors to the same anatomical trunk. Candidate roots
are routed at final radius and selected simultaneously under exact capsule,
topology, fixed-ancestor, and capacity constraints. The immediate daughter-exit
certificate is evaluated for every ranked route/branchpoint candidate before
the minimum-cost feasible candidate is selected; an infeasible cheap candidate
cannot mask a slightly longer feasible candidate. If a territory cannot
produce two immediately feasible daughter exits, it is recursively split
before mutation; an inaccessible singleton fails the run.

This is also independently supported by a 2026 analysis of a complete
digitized human coronary microcirculation. That study found transverse
arterial branches along the epicardial core, angles concentrated near
90 degrees, diameter-dependent longitudinal branching rate, faster distal
branching around a 0.5 mm core diameter, and improved myocardial territory
assignment after intermediate side outflows were added
([Montino Pelagi et al., 2026](https://doi.org/10.1016/j.compbiomed.2026.111665)).
The atlas captures the proximal-versus-distal ownership principle. The angle,
taper, and branch-rate distributions remain independent validation/sensitivity
metrics and are not silently imposed on the XCAT phantom. Human major coronary
veins have a distinct broad obtuse tributary-angle distribution, so an arterial
90-degree prior must not be copied into venous construction
([Hohmann et al., 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7793918/)).

This source definition has a useful resolution-invariance property. Let one
numerical bed represent `b` microscopic terminal units of diameter `d_mu`, and
let a fixed anatomical side territory contain `m` numerical beds. Its resolved
terminal and side-root diameters are

\[
d_t=d_\mu b^{1/\gamma},\qquad
d_s=d_t m^{1/\gamma}=d_\mu(bm)^{1/\gamma}.
\]

Refining only the numerical bed count changes `b` and `m` inversely while the
territory's microscopic load `bm` remains fixed. Thus the predicted side-root
caliber is invariant to discretization, up to changes in the spatial
partition. This is the required link between the 2,048-bed benchmark and the
production-resolution run.

## Prospective Murray construction

For equal-flow resolved beds, every predicted parent knows its final
downstream count before it is routed:

\[
d_p^\gamma=d_1^\gamma+d_2^\gamma,
\qquad d(n)=d_t n^{1/\gamma}.
\]

No accepted centerline is moved, repaired, pruned, or widened after routing.
Every route is screened using its final finite radius. This avoids the invalid
sequence in which a thin collision-free tree is first drawn and later enlarged
through neighboring vessels.

For the classical cubic case, the local physical motivation is

\[
P(r)=\frac{8\mu LQ^2}{\pi r^4}+k_b\pi r^2L.
\]

Stationarity gives `r^6 proportional to Q^2`, hence `Q proportional to r^3`.
For any configured noncubic exponent, the relation is treated as an empirical
morphometric law rather than falsely re-derived from the cubic objective.

The continuous branchpoint target minimizes a diameter-weighted local vessel
cost. When the unconstrained weighted Fermat point is outside the myocardial
or clearance domain, graph candidates are evaluated and the same exact
physical predicates decide feasibility. A local optimum is not claimed to be
the globally optimal coronary tree.

## Coupled arterial and venous construction

One deterministic tissue-bed plan supplies paired endpoints. Arteries are
constructed first against fixed veins; veins are then constructed against the
complete arteries and their own fixed anatomy. The order is explicit because
the present solver is not a global simultaneous optimizer. Both systems use
the same exact finite-radius exclusion machinery, while role-specific root
orientation and flow direction are preserved.

The construction has three scales:

1. fixed XCAT epicardial and major intramyocardial conduits;
2. explicit predicted arterial and venous trees ending at resolved
   Murray-equivalent bundle interfaces;
3. implicit 8 micrometre arteriolar/venular populations and a 6.2 micrometre
   cross-connected capillary exchange model.

The numerical bed count does not claim that one output terminal is one literal
8 micrometre vessel. Bundle multiplicities, structural capillary length and
volume, and reduced impedance are exported separately.

## Closed flow and resistance contract

For each explicit cylindrical segment,

\[
R_e=\frac{128\mu_{\mathrm{app}}(D_e,H_D)L_e}{\pi D_e^4}.
\]

`mu_app` follows the declared Pries diameter/hematocrit model. Structural
capillary resistance and volume are retained as morphometric diagnostics.
The reduced exchange impedance is calibrated separately so the reference path
sums are consistent with the declared aortic, arterial-interface,
venous-interface, and right-atrial pressures. Keeping structural and calibrated
impedances separate prevents calibration from being misreported as a literal
capillary reconstruction.

With oriented incidence matrix `B`, interior conservation requires

\[
Bq=0
\]

at every nonboundary node. The only allowed net source and sink are the
declared aortic and right-atrial boundaries. Every exchange belongs to a paired
bed, and cross-connections give the microvascular layer alternate paths. The
export audit rejects unpaired terminals, internal degree-one nodes, disconnected
components, nonpositive resistance, or nonfinite pressure/flow metadata.

The present reference is steady and rigid-wall. It does not yet model cardiac
cycle compression, vessel compliance, phase separation at bifurcations,
autoregulation, oxygen transport, or Thebesian drainage into every chamber.
Those are required before clinical or transient contrast claims.

## GPU construction without GPU scientific authority

### Compact streamed hierarchy

Each source territory owns one deterministic Morton permutation of its sites.
A live cluster stores only an inclusive range and exact prefix-sum centroid.
Children split that range in constant time. This uses linear site storage and
streams descendants only after their parent commits, replacing an eager
`O(N log N)` collection of copied subtree index vectors.

### Concurrent proposal preparation

At accepted state `S_k`, up to `B` disjoint clusters are routed concurrently.
Each worker owns its mutable A* workspace and caches. The tree, domain, fixed
obstacles, and synchronized CUDA mirrors are read-only during preparation.
Prepared proposals cannot mutate topology.

Initial side-root planning has the same snapshot property. Fixed-segment
territories are partitioned into concurrent planning lanes; each lane owns a
disjoint set of A* workspaces and counter-local collision views, while all
lanes share the immutable accepted-tree CUDA replica on the one GPU authorized
for the laboratory host. Results are written into territory-indexed buffers,
flattened in deterministic anatomical order, and assigned unique serials only
after every lane finishes. The global pairwise-clear root solver and serial
commit therefore receive the same candidate groups independent of task
scheduling. This removes the previous one-territory-at-a-time CPU bottleneck
without allowing concurrent mutation or changing the acceptance predicate.

### Sparse exact conflict graph

For proposal capsule union `P_i`, let `A_i` be its radius-inflated
axis-aligned bounding box. Capsule overlap implies interval overlap on every
coordinate axis:

\[
P_i\cap P_j\ne\varnothing\Longrightarrow
A_i\cap A_j\ne\varnothing.
\]

An x-axis sweep therefore produces a complete broad-phase pair list without a
dense `B by B` matrix. Shared mutable-anchor groups are inserted directly.
The remaining pairs are divided into contiguous deterministic shards across
the configured visible GPUs. CUDA performs variable-radius segment screening only
for those pairs. Device positives are revalidated by the exact Float64 CPU
capsule predicate; serial precommit catches any conservative-screen ambiguity.
The deterministic maximal independent set is chosen in schedule order.

If `K` inflated boxes overlap, memory and host traversal are `O(B+K)`, not
`O(B^2)`. In vascular growth `K` is expected to be spatially local. The worst
case remains quadratic when every proposal occupies the same region, which is
reported rather than hidden.

### Route and collision GPU work

Every configured GPU holds a persistent structure-of-arrays replica of current
and external obstacle capsules. A* edge batches and local terminal-refinement
edges are screened on CUDA. After a deterministic commit wave, changed
segments are synchronized to every replica before any next-wave negative can
be used. Candidate generation, spatial-key sorting, nearest-site partitioning,
and distance audits use CUDA where their exactness contract permits it.

CUDA never authorizes a topology mutation. Exact CPU precommit retains:

1. anchor identity and binary topology;
2. Murray load and diameter identity;
3. voxel-domain traversal;
4. same-tree and artery/vein capsule clearance;
5. reserved outlet access;
6. path self-clearance and daughter emergence;
7. immutable XCAT geometry.

Consequently GPU scheduling may change runtime but cannot silently relax the
scientific acceptance predicate.

## Exact routing completeness measures

The whole-heart graph is coarse enough to remain tractable. Exact terminal
completion jointly optimizes over all admissible tree-to-graph source
connectors and all bounded exact terminal portals; it does not bind the route
to the nearest connector when that connector is blocked. If coarse completion
fails, a finite conforming multiscale graph resolves voxel centers, exact
coarse-edge sphere transitions, and a target-centered graded Cartesian escape
hierarchy down to the vessel scale. The chosen endpoint remains the prescribed
endpoint and passes the ordinary exact transaction.

Root feasibility includes one prospective level of ordinary daughter routing
on an exact cloned tree. This is a necessary lookahead against creating a
legal-looking root whose first bifurcation is geometrically trapped. It is not
a heuristic postconstruction repair. The audit is applied to each ranked root
branchpoint/route candidate before choosing the minimum feasible objective; a
lower-cost trapped candidate cannot hide a slightly longer candidate with two
legal daughter exits. Because the certificate is an existence predicate, it
first tests the two nearest legal connectors per daughter. Only if they do not
form a separating pair does it request the full configured connector prefix.
The final prefix and exact predicate are unchanged, so this short-circuit
changes work but not the declared finite feasible set.

For a generic cached graph without a dense voxel-index map, nearest-node pages
are screened as contiguous GPU edge batches. The persistent replica covers the
immutable accepted tree and the external artery/vein networks. Since a
prospective root is intentionally absent from that replica, every GPU negative
is still checked against all newly proposed root segments and the exact local
connected-junction neighborhood. A GPU positive receives the complete cloned
tree predicate. Thus paging moves the former whole-graph CPU scan to CUDA
without allowing stale or incomplete device geometry to certify feasibility.

Successful and proven-failed graph routes are cached only under an immutable
geometry/radius/obstacle key. A failure can be reused while obstacles grow
monotonically; any policy that permits radius reduction or obstacle removal
must invalidate the cache.

## Accuracy and release gates

The independent tissue quadrature reports

\[
d_i=\min_{e\in E_{\mathrm{explicit}}}
\operatorname{dist}(x_i,e),\qquad
p95=Q_{0.95}(d_1,\ldots,d_M).
\]

This measures centerline spatial coverage of the declared myocardial support.
It does not measure branch identity, vessel detection error, oxygen diffusion,
or flow error. A near-0.5 mm p95 is necessary for the user's spatial target but
insufficient for an accuracy claim.

A production artifact is accepted only if all of the following pass:

- exact fixed-XCAT hash and immutable-geometry audit;
- complete arterial and venous terminal counts;
- paired and cross-connected exchange count;
- topology, connected-component, boundary, and internal-degree audits;
- same-network and cross-network predicted capsule audits;
- final-load Murray audit plus declared exponent sensitivity;
- diameter, length, asymmetry, tortuosity, Strahler/order, and volume
  distributions against the cited morphometric ranges;
- Pries/Poiseuille path resistance, positive reduced impedances, conservation,
  and declared reference pressure consistency;
- independent coverage p50, p95, maximum, and spatial/transmural stratification;
- deterministic checkpoint/source/config/input hashes and streamed-output
  reconciliation;
- a benchmark-derived runtime and storage interval rather than an unmeasured
  extrapolation.

Without measured flow or vessel ground truth for this phantom, the terms
"great accuracy" and "prediction accuracy" must be decomposed into these
observable gates. Future validation against micro-CT, corrosion-cast, or
perfusion-imaging data can add geometric recall/precision and flow error; it
cannot be manufactured from the simulator's own output.

## Production strategy

The release sequence is deliberately multiscale:

1. strict CPU/GPU morphology-equivalence validator at the production device
   count;
2. 2,048-bed source-atlas benchmark to reveal algorithmic defects;
3. at least two larger scaling points to fit non-linear time, memory, route,
   conflict-density, and output-size models;
4. exponent and microvascular sensitivity runs at reduced numerical scale;
5. the largest production run justified by measured p95 convergence, available
   storage, and checkpoint restart cost;
6. independent closed-flow and export audit before visualization or FlowSim
   handoff.

On the shared laboratory machine, the operative resource rule permits one
explicitly selected idle GPU per run. The launcher checks memory, utilization,
and active compute processes immediately before launch, rejects multiple
indices, and records the selected device and process. Multi-GPU sharding is a
portable implementation capability for separately authorized dedicated
hardware, not permission to reserve every idle shared GPU.

The simulator must not launch a multi-million-bed run merely because one small
case completes. Conversely, a conservative but avoidable CPU bottleneck is not
a scientific safeguard: exact broad phases, deterministic GPU batching, and
compact representations should remove it while leaving the acceptance
equations unchanged.
