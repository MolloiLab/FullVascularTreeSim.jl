# Direct 8 um Construction Validation, 2026-07-21

## Scope

This report covers `VascularTreeSim.jl` construction only. FlowSim was not
modified. The validation constructs every predicted outlet directly at 8 um;
there is no terminal subdivision, generated bed replacement, pruning,
relocation, route repair, or post-growth geometry mutation.

The supplied XCAT arteries are boundary/input anatomy. Their centerlines and
diameters are immutable. Predicted segments use one rooted connected arterial
tree, cubic Murray diameter propagation, finite-radius capsule exclusion, and
the normalized steady minimum-work objective documented in
`minimum-work-objective.md`.

## Construction Changes

- Fixed-seed leaf attachment now preserves supplied endpoints and counts.
- The default objective is normalized Poiseuille dissipation plus vascular
  maintenance, including ancestor flow changes and immutable fixed-artery
  dissipation.
- Branchpoints are refined analytically along bounded parent segments.
- Several already-routed candidates are ranked by the same declared objective;
  an exact serial transaction may try the next candidate after rollback. This
  is construction-time constrained optimization, not repair.
- Final canonical routes receive an exact compact-clearance check before
  commit.
- Source connectors, route collisions, unchanged-obstacle checks, proposal
  conflicts, and tissue-distance updates have conservative CUDA paths. Exact
  topology mutation and positive collision confirmation remain CPU authority.
- Adaptive source offload now uses bounded rolling medians of GPU-eligible
  work and an eight-call GPU trial instead of a fastest-ever CPU sample and a
  single GPU call.
- Fixed-count growth now supports tapered batched farthest-point selection.
  Large CUDA proposal batches are retained while the terminal budget is large;
  progressively smaller batches force fresh exact tissue-distance fields near
  the count limit.
- The reference constructor now separates prescribed BCC outlet sites from the
  systematic tissue quadrature used for acceptance. Every site requires one
  exact terminal transaction; planning sites cannot enter p95 statistics.
- A CUDA nearest-site preflight rejects a site plan that cannot meet the p95
  and route-resolution gates before construction. P95 stall stopping cannot
  truncate a prescribed outlet plan.
- Clipped-boundary BCC deficits now use sequential greedy farthest-point
  completion. The previous one-shot rule could place supplement sites one
  voxel apart because supplements were not compared with one another.
- Prescribed sites use deterministic farthest-first greedy k-center ordering.
  Distal support routes are therefore constructed before local filling, while
  every transaction still begins on the existing connected tree. If a graph
  endpoint overshoots an exact target on the final edge, that edge is shortened
  to the target before the atomic transaction.
- Lazy route search first starts at the tissue target and solves toward all
  legal source connectors with their exact connector costs. On the undirected
  route graph this is the same global minimum as source-to-target A*, with the
  node order reversed before collision validation. This direction is usually
  cheaper for a target in a small pocket, but direction alone is not a bound:
  either side of a blocked cut can contain most of the route graph.
- Each directional A* search therefore has a deterministic 65,536-closed-node
  work budget. Budget exhaustion is not interpreted as infeasibility. The
  opposite direction is tried under the same bound. If both bounds are
  exhausted, a bidirectional queue traversal first proves connectivity in
  linear graph work. Disconnection terminates without a weighted heap. A
  connected traversal supplies a valid complete-path upper bound to exact
  bidirectional Dijkstra, whose stopping rule

  $$
  \min Q_f+\min Q_r\geq \mu
  $$

  proves that the best forward/reverse meeting cost $\mu$ is globally minimal.
  The fallback changes search work, not the route objective or admissibility
  predicates, and exposes explicit budget/fallback telemetry.
- Before graph search, each candidate anchor tests the straight segment to the
  prescribed site with the exact domain, fixed-XCAT entry, same-tree capsule,
  and external-tree predicates. If admissible, this segment is the Euclidean
  geodesic and minimizes both volume and Poiseuille resistance for that anchor;
  A* is reserved for routes that actually require an obstacle detour.
- Comparable-scale anchor count is a maximum, not a quota. If generated
  segments are bounded by $L_{\max}$ and the declared length ratio is $R_L$,
  every acceptable connector of length $c$ obeys

  $$
  c\leq R_L\max(L_{\max},d_{\min}).
  $$

  The segment-index query now stops when its unvisited-distance lower bound
  exceeds this exact acceptance bound, even if fewer than eight alternatives
  exist. In the reference run, $L_{\max}=0.5$ mm and $R_L=4$, so no unseen
  segment beyond 2.0 mm can qualify. The independent geometrically nearest
  anchor is not restricted by this bound.
- Segment-in-voxel traversal now uses direction-aware one-sided endpoint cells
  and a scale-aware simultaneous-face tolerance. This distinguishes a
  zero-length touch at an allowed voxel corner from positive-length traversal
  through forbidden tissue.
- Summary telemetry reports the actual objective, branchpoint optimization,
  ranked fallbacks, and GPU/CPU source work.

## Verification Before Anatomy

- Final full local Julia suite after the site-access, direct-geodesic, bounded
  A*, connectivity precheck, exact bidirectional fallback, bounded comparable-
  anchor query, and farthest-first site schedule: 3,602 passed, 0 failed in
  4m21.8s.
- Final focused reviewed-growth suite: 132 passed, 0 failed, including
  unequal-cost multi-source and disconnected fallback cases; tapered frontier
  refresh: 11 passed, 0 failed. Right-leg construction contract and
  quadrature suites passed within the complete suite.
- Shell launchers pass `bash -n`; the working diff passes `git diff --check`.
- RTX 4090 validator: exact CPU/GPU nearest-site agreement, persistent
  collision tests, and CPU-authoritative collision equivalence all passed.
  Serial and batched builds both produced 128 branches and 2.828 mm p95.
- Latest equivalent routing workload screened 4,232,988 collision pairs. CPU
  time was 1.2001s versus 0.1039s with CUDA, with 258 CUDA-certified route
  edges and identical committed vertices, paths, and Murray diameters.
- After target-origin A*, the full RTX validator again produced 128/128 serial
  and batched branches. P95 differed by only
  $5.55\times10^{-17}$ cm; the collision-equivalence case retained identical
  CPU/GPU geometry while CUDA screened 5,222,358 pairs in 0.1182 s versus
  1.2396 s for the equivalent CPU collision workload.
- After the direct-geodesic rule, the full CUDA validator again produced
  128/128 serial and batched branches with exactly equal p95. Its dedicated
  collision-equivalence builds were identical between CPU and GPU; only nine
  graph-route edges required CUDA certification because admissible straight
  segments bypassed unnecessary graph search.
- After adding deterministic search budgets, connectivity precheck, and the
  exact bidirectional fallback, the full CUDA validator again produced 128/128
  branches with exactly equal 3.162278 mm p95. The CPU/GPU
  collision-equivalence builds remained identical; CUDA screened 4,281,763
  pairs in 0.1153 s versus 1.4347 s for the CPU workload. Forced
  two-budget-exhaustion regressions recovered the exact connected paths and
  rejected a disconnected graph.
- The prescribed-site CUDA validator constructed 32/32 exact 40 um terminals
  with valid binary topology and domain containment. Its independent
  2,000-point audit reported 4.820 mm p95.
- After the bounded comparable-anchor query and farthest-first schedule, the
  RTX 4090 validator again constructed 128/128 branches in both serial and
  batched modes with exactly equal 3.162278 mm p95. CPU/GPU collision-
  equivalence geometry was identical; CUDA screened 4,281,763 pairs in
  0.1273 s versus 1.5763 s for the CPU workload, and nine graph-route edges
  received conservative CUDA certificates.

## Coarse-Quadrature Diagnostic

The first anatomical run used 100,000 BCC demand points and 20,000 explicit
8 um terminals in a 197.012 cm3 mid-thigh ROI. It correctly remained
diagnostic because p95 was 1.569858 mm versus a 1.479888 mm acceptance limit.
The p95 equaled the 1.569858 mm BCC spacing exactly, which made the quadrature
coarser than the criterion being tested.

The run nevertheless established:

- one route-graph component with 12,914,798 nodes and 165,043,575 edges;
- 20,000/20,000 constructed branches and zero unclaimed demand points;
- 2.884 mm maximum distance;
- valid topology, fixed geometry, fixed capacity, and route-domain audits;
- 2,095 fixed segments preserved and maximum fixed capacity utilization
  0.001399;
- production export correctly blocked before any result was promoted.

GPU source screening preserved the exact round-1 geometry while reducing
round-1 wall time from 532.32s to 348.13s (34.6%). Source discovery fell from
258.98s on CPU to 75.39s on GPU. This is a measured hybrid speedup, not a claim
that routing is fully GPU-resident.

## Refined-Quadrature Diagnostics

The first 400,000-point diagnostic used a hard-coded 0.1 mm same-round
frontier separation. Because 4,096 proposals shared one frozen distance field,
round 1 skipped 31,808 targets that earlier commits had already covered. The
run reached all 20,000 terminals but finished at 3.246 mm p95 and 4.552 mm
maximum distance. It was rejected.

That run also exposed one route-domain audit failure. Exact checkpoint replay
showed that a legal segment split crossed coincident voxel faces at floating
times differing by only $4.94\times10^{-14}$. The old tolerance was
$2.84\times10^{-14}$ and assigned the boundary endpoint to the wrong adjacent
voxel. Direction-aware endpoint ownership plus the revised crossing tolerance
made the exact 119,152-segment checkpoint audit valid with zero invalid
predicted segments. Positive-length forbidden traversal remains rejected.

Replacing the arbitrary 0.1 mm frontier separation with the derived 1.330 mm
equal-volume supply radius reduced round-1 stale skips to 5,237 (83.5%). This
second refined run preserved every integrity audit and reached 20,000/20,000
direct 8 um terminals, but p95 was 1.716 mm and maximum distance was 3.018 mm.
It correctly blocked export against the unchanged 1.480 mm criterion. Because
the terminal count and every geometry audit passed while the final 3,616
outlets were selected from a distance field frozen at 16,384 terminals, the
remaining miss is consistent with batched allocation error. The tapered run
tests that causal hypothesis without changing the count or acceptance gate.

## Tapered Allocation Result

The tapered run used the same anatomy, 20,000 terminals, terminal diameter,
random seed, construction objective, and 1.479888 mm p95 limit with 400,000 BCC
demand points. Its 0.993414 mm lattice spacing was below the acceptance scale.
It used

$$
b_t=\min\!\left(4096,R_t,
\max\!\left(256,\left\lceil R_t/4\right\rceil\right)\right)
$$

to refresh the CUDA distance field progressively near the fixed terminal
budget. It constructed all 20,000 outlets with valid topology, fixed geometry,
fixed capacity, and route-domain audits. P95 improved from 1.716344 mm to
1.647390 mm and maximum distance improved from 3.018130 mm to 2.822988 mm.
This measured improvement confirms a same-round allocation contribution, but
the unchanged 1.479888 mm gate still failed. Export was correctly blocked.

## Outlet-Planning Causal Test

A read-only test then planned 20,000 deterministic BCC outlet sites before
routing and evaluated them against a separate 400,000-point BCC quadrature.
The site lattice had 2.754177 mm spacing and required 510 deterministic boundary
supplements. Exact guarded GPU nearest-site partitioning reported:

- p50 1.074778 mm;
- p95 1.396530 mm;
- p99 1.471107 mm;
- maximum 2.193116 mm;
- p95 margin 0.083358 mm below the unchanged gate;
- audit-point loads 2 through 31 with no empty site cells.

The production preflight then replaced that cross-check with the stricter
separate systematic volume quadrature used by the final run. On the same target
mask and site plan it reported:

- p50 1.076175 mm;
- p95 1.394623 mm;
- p99 1.460946 mm;
- maximum 1.975691 mm;
- p95 margin 0.085265 mm below the unchanged gate;
- audit-point loads 3 through 29 with no empty site cells;
- exact guarded RTX 4090 evaluation in 1.686 seconds, including exact CPU
  resolution of 199 numerically ambiguous queries.

The corrected maximin boundary completion was then rerun on the same 20,000
sites and separate 400,000-point systematic quadrature. It reported:

- p50 1.075866 mm;
- p95 1.393833 mm;
- p99 1.458489 mm;
- maximum 1.840871 mm;
- p95 margin 0.086055 mm below the unchanged gate;
- audit-point loads 4 through 29 with no empty site cells;
- minimum planned-site separation 1.555005 mm versus the 1.0 mm shortest
  route-grid step;
- exact guarded RTX 4090 evaluation in 1.691 seconds, including exact CPU
  resolution of 110 numerically ambiguous queries.

This isolates the prior failure to online outlet allocation rather than tissue
volume or terminal count. The construction path now fixes this site set before
routing, requires one terminal exactly at every site, and computes reported
coverage only from a separate systematic volume quadrature. The pointwise bound

$$
\operatorname{dist}(\mathbf{x},T)
\leq \min_j\|\mathbf{x}-\mathbf{s}_j\|+\varepsilon_g
$$

makes the preconstruction p95 check a mathematical certificate conditional on
all exact site transactions committing. The direct 8 um confirmation result is
recorded after construction finishes.

## Full-Anatomy Construction Diagnostics

Six direct 8 um attempts were deliberately retained as diagnostics and were
not exported as results. All passed the same site-plan preflight and progressed
through at least half of the prescribed outlets:

- the original source-origin search constructed 10,459 sites in three rounds;
- target-origin search constructed 10,474 sites in three rounds;
- direct-geodesic screening constructed 10,253 sites in three rounds and
  reduced graph searches to 111 in round 3;
- bounded target/source A* reached the same 10,253-site prefix, then entered an
  apparently routing-related CPU phase that exceeded 44 minutes;
- connectivity-first fallback reached the same prefix and remained in the
  corresponding phase for more than 20 minutes;
- the exact comparable-anchor bound eliminated that CPU scan and constructed
  19,806/20,000 outlets. It reached p95 1.2967 mm, below the 1.479888 mm gate,
  but correctly blocked export because 194 prescribed sites were unserved.

Each attempt was interrupted only after its next-round proposal phase spent
many minutes at high CPU utilization without reaching the atomic commit phase.
The decisive live Julia profile sampled the active task 178 times; every sample
was in `_indexed_nearest_segment_projection_candidates`, not A*, connectivity,
or Dijkstra. Round-3 telemetry independently showed 0.04 s of A* work, with
zero A* budget exhaustions and zero bidirectional fallbacks. The routing
hypothesis was therefore falsified.

The actual defect was that comparable-anchor discovery tried to fill all eight
slots before using its distance lower bound. When fewer than eight qualifying
segments existed locally, it expanded across the entire anatomical segment
index for each frontier. The derived 2.0 mm bound now proves when the exact
local candidate set is exhausted and returns that smaller set. This changes no
objective, outlet, geometry predicate, or eligible anchor.

The sixth run also exposed a separate irreversible construction-order effect.
Nearest-first ordering accumulated 105,169 downstream attachment exclusions
after exact Murray radius expansion would have overlapped existing vessels.
The 194 remaining sites were distributed across the region rather than forming
one blocked boundary pocket; their nearest-tree distance had 1.9391 mm median
and 2.3294 mm p95. The next confirmation therefore uses deterministic greedy
k-center ordering,

$$
s_t\in\operatorname*{arg\,max}_{s\in U_t}\operatorname{dist}(s,T_t),
$$

so distal support paths are constructed while attachment capacity remains and
local sites fill afterward. This is a mathematically defined construction
schedule, not a developmental-biology claim. It neither edits an existing tree
nor relaxes Murray, collision, topology, domain, or exact-site constraints.

## Farthest-First Result And Architectural Diagnosis

The farthest-first confirmation constructed 19,691/20,000 prescribed sites and
then proved no further transaction under the frozen incremental geometry. Its
final p95 was 1.3064 mm, below the 1.479888 mm geometric gate, but 309 exact
sites were unserved, so production export remained blocked. The rejection
ledger contained 288 empty routes, 13 prepared-path failures, eight rejected
transactions, 484 saturated Murray segments, and 93,815 excluded downstream
attachments.

A read-only checkpoint analysis found that 220 of the 309 missing sites had no
eligible comparable anchor inside the exact 2.0 mm connector bound. Only 22
had more than eight. This falsified the hypothesis that an arbitrary increase
from eight candidate anchors would complete the tree.

The audit also exposed an invalid scale comparison: connector length had been
compared with one numerical route segment, whose 0.5 mm cap is a discretization
parameter rather than a biological branch length. Completion search now uses
the complete degree-one arc between bifurcations. A dedicated CUDA test still
constructed only 25/32 prescribed sites after four final-radius saturation
events excluded 280 attachments. The remaining blocker was therefore not
candidate truncation.

The causal architecture was incremental radius growth. A centerline accepted
at an early small radius could later enlarge under Murray propagation and
overlap another accepted vessel. Once that happens, every downstream
attachment that enlarges the same ancestor is monotonically infeasible for the
frozen geometry. Repairing the tree would violate the construction-only model.

## Prospective Hierarchy Validation

The replacement constructor knows each subtree count before routing its parent
and collision-tests every predicted edge at its final Murray radius. It uses
balanced PCA median demand partitions, normalized minimum-work branchpoints,
a deterministic sibling-first territorial schedule, exact prescribed
endpoints, and the same hard domain, capacity, topology, and capsule-clearance
predicates. Outlet sites inside supplied-vessel capsules are rejected at
planning time and replaced by the nearest legal target-domain candidate before
the independent p95 certificate is evaluated.

Current validation evidence:

- focused construction tests: 129/129, including exact endpoints, final cubic
  Murray diameters, fixed geometry, fixed capacity, reserved spatial-index
  bounds, arbitrary candidate radii, fixed-capsule site replacement, terminal
  multi-goal routing, outlet-access ports, and exact checkpoint resume;
- final complete local suite: 3,701/3,701 in 4m57.3s, including connected
  fixed-artery overlay assembly;
- established RTX 4090 suite: 128/128 serial and batched builds with equal
  3.162278 mm p95; 4,281,763 collision pairs took 1.5172 s on CPU and 0.1046 s
  through CUDA screening;
- hierarchy-specific CPU/GPU test: 32/32 exact sites, 317 identical segments,
  identical vertices and Murray diameters, 8,354 GPU collision pairs, and a
  p95 difference of $5.55\times10^{-10}$ nm.

## Bounded Real-XCAT 8 um Confirmation

The mounted confirmation is
`direct8um_hierarchy_2048_native_20260722_v14`. It used the native 1 mm,
12,914,798-node route graph, 2,048 direct 8 um outlet sites, and an independent
80,000-point deterministic acceptance quadrature in a 197.012 cm3 mid-thigh
ROI.

The preceding diagnostic repeatedly failed at sites 1034 and 1035. Exact
checkpoint inspection showed that site 1034 was at zero distance from three
accepted 31-39 um ancestor segments. Terminal routing consequently had zero
legal graph-to-site connectors. This was not A* incompleteness or a need for
repair: internal branches had been allowed to occupy a future outlet boundary
condition.

Construction now reserves every unserved outlet as a finite-radius access
port:

$$
\operatorname{dist}(\mathbf{s}_i,E_e)\ge r_e+r_t.
$$

The condition is enforced on direct paths, source connectors, A* edges, and
final prepared paths. Only the terminal daughter assigned to a site exempts
that endpoint. Root planning also evaluates nearby lower-bound-ordered
minimum-work branchpoints when the unconstrained point occupies a port.

The corrected run produced:

- 2,048/2,048 exact grown terminal beds, with no missing, duplicated, or
  unexpected prescribed coordinates;
- p50 1.836255 mm, p95 2.943530 mm, and maximum 5.507679 mm on the independent
  quadrature;
- p95 acceptance bound 3.163216 mm, for a 0.219686 mm final margin;
- zero unclaimed targets and zero unused terminal budget;
- one connected arterial component, zero orphan grown roots, one flow root,
  and one virtual FlowSim inlet;
- 29 audited fixed-anatomy scaffold connectors, maximum gap 3.204599 mm under
  the declared 5 mm bound;
- direct completion with no subdivision, relocation, pruning, repair, or
  post-growth predicted-geometry mutation.

The original fixed non-growth arteries had previously been appended as 12
disconnected export overlays after constructing a connected 18-path scaffold.
They are now attached in deterministic minimum-gap order to fixed arterial
segments using bounded, audited inferred connectors. Original supplied path
points and diameters remain unchanged, and predicted branches are not eligible
assembly anchors.

This bounded anatomical confirmation supports a 20,000-site direct 8 um run.
It does not by itself validate the model against measured subject-specific
morphometry or perfusion.

## Scientific Limits

Passing this validation demonstrates internal consistency with the declared
model; it is not subject-specific biological validation. Equal terminal flow,
uniform soft-tissue demand, rigid circular steady tubes, common viscosity,
binary topology, terminal diameter, and terminal density remain declared
inputs or hypotheses. Fåhræus-Lindqvist viscosity, phase separation, pulsatile
compliance, autoregulation, and measured subject-specific perfusion are not yet
modeled. A production biological claim still requires calibration against
measured morphometry and perfusion/flow data.
