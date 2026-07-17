# Bounded Validation Report - 2026-07-14

## Decision

**Bounded-validation GO for the full 20-million-terminal geometry run.** v72
completed every required gate with immutable supplied XCAT geometry, exact
plan/export replay, one connected arterial graph, exact final terminal count,
accepted final coverage, and zero clearance violations involving predicted
geometry. This is an engineering and mathematical acceptance decision for the
simulator configuration, not a claim that the predicted distal anatomy is
measured human ground truth.

## Initial Validation Configuration

- XCAT right-leg supplied arterial scaffold, connected into one component
- 8um final terminal diameter
- 32um routed construction envelope for at most 64 final 8um leaves per tip
- routed spatial cap 7,748, corresponding to nominal mean load 17
- 131,712 final demand points in the bounded ROI
- ROI: `[-13.2,-8.8,-2.2,2.2,48.0,52.4]` cm
- Deterministic BCC target quadrature
- Uniform voxel-volume demand
- Demand-conditioned terminal subdivision
- Distal Murray exponent 3, proximal exponent 2, transition 200um
- Exact finite-radius capsule exclusion and fail-closed export
- Hydraulic and path-ranking weights disabled

The only sensitivity variable was frontier batch size: 128 versus 512.

## Repetition Results

| Result | Batch 128 | Batch 512 |
|---|---:|---:|
| Requested routed branches | 8,232 | 8,232 |
| Growth completion | Passed | Passed |
| Routed p95 | 1.3595 mm | 1.4544 mm |
| Routed p95 gate | 1.503 mm | 1.503 mm |
| Topology | Valid, max 2 children | Valid, max 2 children |
| Domain audit | Valid | Valid |
| Max fixed-root capacity utilization | 0.045609 | 0.185601 |
| Demand assignment | 131,712 to 6,301 tips | 131,712 to 5,985 tips |
| Demand group range | 1-57 | 2-59 |
| Terminal planning/export | Stopped at 10-minute ceiling | Failed closed |
| Final 8um CSV audit | Not reached | Not reached |

## Post-Optimization Confirmation

The complete batch-128 confirmation repeated the deterministic growth result:

- 8,232/8,232 routed branches
- routed p95 1.3595 mm against a 1.503 mm gate
- valid single-tree binary topology
- valid domain and fixed-capacity checks
- 131,712 demands assigned to 6,301 compact tips

Subdivision then failed closed at the same 30-leaf internal group previously
hidden by the expensive whole-domain search. Territory-pruned A* made the
failure immediate rather than changing the accepted geometry.

The candidate branch radius was 12.4289um. At its compact origin, the distance
to an unrelated compact segment centerline was 27.7988um while the required
radius-sum clearance was 31.7101um:

```math
27.7988 - 31.7101 = -3.9113\ \mathrm{um}.
```

Thus the branch starts 3.9113um inside a nonlocal exclusion capsule. The solved
junction endpoint was clear by 129.5595um relative to that segment, but no
continuous child route can begin legally from an already-overlapping origin.
The confirmation wrote masks and growth audits only; it intentionally wrote no
partial arterial geometry CSV, so final coverage, compact, and cross-chunk
audits had no valid input to audit.

### Batch 128

Growth completed all 8,232 requested branches with 6,328 routed terminals.
Its p95 was 1.3595 mm, 9.5% below the 1.503 mm routed acceptance gate. The
single-component, binary-topology, domain, and fixed-capacity checks passed.
Demand assignment completed; 10,458 of 131,712 quadrature outlets required a
Voronoi projection, with maximum displacement 0.008701 mm.

Terminal planning then remained CPU-bound because an infeasible local A* query
was allowed to search the complete 12.9-million-node organ graph before its
Voronoi-territory rejection. The run was stopped at the declared 10-minute
validation ceiling. It produced no final flow-ready 8um CSV.

### Batch 512

Growth also completed and passed its routed p95 gate, although p95 was 6.98%
higher than batch 128 and fixed-root utilization was about four times higher.
Demand-conditioned subdivision correctly failed closed when a 21-leaf internal
junction could not reach its solved endpoint without overlapping three
nonlocal compact-scaffold capsules. No overlap or implicit anastomosis was
exported.

## Corrections Validated

1. A* graph edges are treated as finite-radius capsules and are traversable
   only when exact segment distance is at least the sum of vessel radii.
2. A compact parent lumen may be exited once through its connected initial
   capsule union; exit and re-entry is rejected.
3. Coordinate equality with an unrelated compact endpoint is not treated as a
   junction, so the exporter cannot invent an anastomosis.
4. The finite-radius terminal Voronoi predicate is now applied during A*
   expansion, not only after route completion. This preserves the admissible
   route set while preventing whole-organ searches for a local route.

## Test Evidence

- Complete Julia suite before the final territory-search optimization:
  **3,361/3,361 passed**.
- Independent Python geometry-audit suite: **17/17 passed**.
- Focused post-optimization test: territory-pruned A* found a three-point
  finite-radius detour and passed exact capsule and territory checks.
- Residual test gap: the complete Julia suite and bounded anatomical export
  have not yet been rerun after the final territory-search optimization.

## Capacity Follow-Up, 2026-07-15

The next bounded run exposed the missing construction-envelope invariant more
precisely. Its routed diameter reserved 16 final 8um leaves per compact tip, but
unconstrained nearest-Voronoi ownership produced groups as large as 50. Murray
recomputation therefore enlarged compact and first-child capsules beyond the
radii used during growth. The run correctly failed on an approximately 8um
clearance deficit, but the mismatch should have been rejected before geometry.

The corrected planner now derives a hard inverse-Murray quota for every routed
tip, checks aggregate feasibility, and assigns demand by deterministic
capacitated Euclidean deferred acceptance. It rejects empty or overloaded
groups. Compact Murray recomputation is transactional and every grown diameter
must remain no larger than its construction value. Replaying the v52 round-56
checkpoint reports 7,168 tips x 16 leaves = 114,688 reserved leaves, rejects the
131,712-demand plan before geometry, and leaves all diameters unchanged.

The reference launcher now uses the explicit planning input
$8\sqrt[3]{17}=20.5702527253$um, for a hard quota of 17. A fresh bounded
confirmation is still required before a full run recommendation.

## Quota-17 Confirmation v53, 2026-07-15

The first quota-17 confirmation established that the growth and capacity
corrections work, then failed closed at the documented ordinary-Voronoi
projection approximation:

- 7,748/7,748 routed branches completed;
- routed p95 was 1.134mm against the ROI-aware 1.534mm gate;
- topology, domain containment, and fixed-XCAT capacity passed;
- all 131,712 demands were assigned to 7,748 non-XCAT terminals;
- every terminal capacity was 17, group loads were 13-17, and aggregate spare
  capacity was exactly four leaves;
- 19,637 targets were reassigned from their nearest terminal by the hard quota;
- complete Euclidean deferred acceptance made 14,367,977 proposals.

The original implementation restarted all targets whenever the exact
preference depth doubled. One displaced chain required all 7,748 terminals,
so it materialized a dense 131,712 by 7,748 preference matrix. This is exact
but cannot scale to the 20-million-demand run. Matching now continues
incrementally: all targets share a small initial exact-neighbor matrix and only
a target that exhausts its list allocates a deeper exact list. Randomized tests
confirm byte-for-byte owner equality with complete-list deferred acceptance.

Projection then stopped at target 13,718 because Dykstra's halfspace iterate
did not satisfy an effectively picometer-scale relative stationarity test after
4,096 cycles. The feasible-set residual itself was not reported by v53. The
solver now separates 0.01nm halfspace feasibility from 1nm
minimum-displacement convergence, erodes every territory by an additional
numerical guard, permits up to 16,384 cycles, and reports both residuals and
constraint count on failure. A 64-nearly-parallel-halfspace stress test passes.

These changes passed the complete **3,443/3,443** Julia test suite. The v54
end-to-end bounded confirmation is the remaining launch gate.

### v54 Projection Residual

v54 reproduced the complete deterministic growth and capacity assignment and
confirmed the incremental matcher result. It expanded only 10,186 target
preference lists, while retaining the same 14,367,977 proposals and exact
owner assignment as v53.

The run then exposed why a higher Dykstra iteration ceiling was not the right
projection fix. Target 24,702, assigned to terminal 4,099, generated 7,742
ordinary-Voronoi halfspaces. After 16,384 cycles its per-cycle displacement was
approximately $9.9\times10^{-15}$cm, but its maximum feasibility violation was
still $7.34\times10^{-6}$cm, or 0.0734um. The solver had numerically stagnated
at an infeasible point.

Projection is now solved as a fixed-dimensional active-set quadratic program.
In three dimensions, at most three independent active halfspaces are needed to
generate the KKT normal. The solver repeatedly adds the globally most violated
constraint, enumerates exact one-, two-, and three-plane KKT candidates for the
working set, and stops only when that working-set optimum satisfies every
halfspace to the guarded 0.01nm tolerance. Focused analytic, randomized, and
64-nearly-parallel-plane tests pass.

## v55 Locality Diagnosis

v55 verified that the active-set projection is numerically fast and feasible,
but also showed that making quota 17 almost exactly equal to mean load 17 was
not a spatially valid model:

- all 7,748 routed branches completed with p95 1.134mm against a 1.534mm gate;
- topology, domain, and supplied-XCAT capacity audits passed;
- 131,712 demands were conserved with group loads 13-17 and four spare slots;
- 19,637 demands were transported away from their nearest routed terminal;
- 24,402 outlets required territorial projection;
- maximum projection was **61.124764mm**, over 100 times the 0.536mm final
  supply scale.

Two distant quadrature points, targets 38,018 and 103,279, projected to the
same outlet to floating-point precision. Their binary group consequently had
no geometrically resolved junction and the planner failed closed. The failure
was correct; accepting that geometry would have hidden long-distance demand
transport behind an apparently capacity-valid tree.

The correction separates two quantities that the quota-17 model had coupled:

```math
N_g=\left\lceil\frac{N_f}{17}\right\rceil,
\qquad
d_{\mathrm{construction}}=8\sqrt[3]{64}\ \mathrm{um}=32\ \mathrm{um}.
```

The first equation preserves the routed spatial density and its exact cubic
p95 gate. The second supplies conservative Murray/collision capacity above the
observed nearest-Voronoi maximum load of 50. Reference allocation now requires
zero nearest-owner reassignments; the reserve cannot transport demand. The
routed supply radius is derived from actual mean load $N_f/N_g$, not unused
capacity. After allocation, every predicted compact diameter is recomputed
from actual downstream load and may only shrink from its construction value.

The reserve/locality candidate passed **3,450/3,450 Julia tests** in 2m15.4s, including
analytic and nearly-parallel projection cases, randomized exact-kNN/stable-
matching equivalence, rollback, topology, finite-radius clearance, and four
right-leg locality-contract cases. v56 uses the same bounded ROI, 131,712
final demands, a 7,748 routed cap, batch 128, and the 32um construction reserve.

## v56 Radius-Specific Exit Diagnosis

v56 removed the quota-transport failure completely:

- finite-radius growth saturated at 6,826 routed terminals after no further
  legal branch could be added;
- routed p95 was 1.09594mm against the stricter 1.534mm cap-derived gate;
- topology, domain containment, and fixed-XCAT capacity passed, with maximum
  fixed utilization 0.393801;
- nearest-Voronoi loads were 2-54 against reserve 64;
- all 131,712 proposals were accepted by their first-choice terminal, so
  reassignments and expanded preference lists were both zero;
- 7,261 finite-radius outlet projections had maximum displacement 0.009331mm.

The run then failed at terminal position 934. An 8um generated child had
centerline distance 21.6552um from a connected 40.3175um compact grandparent,
but required 24.1587um radius-sum clearance, a 2.5035um deficit. Checkpoint
topology proved that compact segment 12,533 was the grandparent connected
through the 27.4288um terminal-parent segment, not an unrelated artery.

The planner selected local compact obstacles once at the larger 27-demand
group radius. Its path predicate then allowed a smaller child to treat every
selected ancestor as part of its initial-exit union, even when that ancestor
did not contain the child's origin at the child's own radius. The independent
postcheck correctly evaluated locality per child and rejected the backward
entry. The predicates were mathematically inconsistent.

The fix evaluates origin containment separately for every obstacle at the
current candidate radius before adding its interval to the one-way initial-exit
prefix. A child can leave the capsule that actually contains its origin, but a
larger upstream group cannot grant it permission to tunnel into an adjacent
ancestor. Exit/re-entry remains forbidden.

The exact 27-demand failure was replayed from the saved round-52 tree and log
coordinates inside a small permissive domain. Before the patch it reproduced
the same segment-12,533 collision. After the patch it produced 27 leaves in 54
nodes, used three bounded collision offsets, and passed the independent compact
check with zero collisions. The final candidate passes **3,452/3,452 Julia
tests** in 2m14.8s. v57 was the end-to-end confirmation of that exact build.

## v57 Bent-Ancestor Exit Diagnosis

v57 repeated v56's deterministic growth, matching, and locality results and
passed terminal position 934. It then failed closed at terminal position 3,142,
where one of fourteen final targets coincided with the compact tip. At the 8um
child radius, the origin was 19.4993um from an adjacent 16um-radius upstream
segment, against a 20um radius-sum boundary. The origin was therefore inside
that connected ancestor capsule by 0.5007um.

The previous classifier required a connected ancestor to be both geometrically
containing and close by tree-path distance. The second condition is not a
mathematical containment criterion. At a centerline bend, Euclidean capsule
containment can hold even when the sum of intervening centerline lengths exceeds
the capsule radius. This incorrectly denied the child any continuous exit from
the already occupied origin.

The corrected rule has two independent, exact parts:

1. both obstacle-segment endpoints must lie on the tip's unique direct-upstream
   ancestor chain; and
2. the candidate origin-to-segment distance must be strictly below the
   candidate-plus-obstacle radius sum.

The first condition excludes nearby siblings and unrelated vessels; the second
admits precisely the connected capsules that contain the origin at the current
child radius. The one-way connected interval prefix still rejects backward
entry, exit followed by re-entry, and any unresolved leaf that ends inside the
compact lumen.

The exact v57 checkpoint and all fourteen logged target coordinates were
replayed in a permissive local route domain. Only compact segments 42,855 and
42,856 were admitted to the initial exit union. The reconstructed chunk had 14
leaves in 29 nodes, used two compact-obstacle passes and four bounded collision
offsets, and passed the independent compact-tree postcheck with zero collisions.
The final candidate passes **3,454/3,454 Julia tests** in 2m27.7s. v58 is the
bounded end-to-end confirmation of this exact build.

## v58 Murray-Enlarged Terminal-Fusion Diagnosis

v58 repeated the deterministic compact growth result and all locality metrics:

- 6,826 realized routed terminals after exact finite-radius saturation;
- routed p95 1.0959mm against the 1.534mm cap-derived gate;
- valid single-tree binary topology, domain containment, and fixed-XCAT
  capacity with maximum utilization 0.393801;
- 131,712 first-choice assignments, zero reassignment, load range 2-54 against
  reserve 64; and
- 7,261 territorial projections with maximum displacement 0.009331mm.

Terminal planning then failed closed at terminal position 1. The checkpoint
showed that compact terminal segment 2,724 was 32um in diameter and only
114.355um long. Its connected sibling segment 2,725 had enlarged to 218.726um.
At the terminal endpoint, the centerline distance to the full sibling segment
was 112.889um, while the construction radius sum was

```math
16.000 + 109.363 = 125.363\ \mathrm{um}.
```

The compact terminal therefore ended 12.475um inside its sibling's exclusion
capsule. Granting the later 8um subdivision permission to traverse that sibling
would hide an invalid compact bifurcation; the terminal itself had never left
the connected fusion zone.

The growth transaction already recomputed exact Murray diameters and checked
affected capsule pairs, but its generic tree-path locality fallback overrode a
failed direct-junction test. The corrected invariant is endpoint-specific. For
sibling segments $s_i,s_j$ sharing branchpoint $\mathbf q$, every terminal
daughter endpoint must satisfy

```math
\operatorname{dist}(\mathbf b_i,s_j)\ge r_i+r_j,
\qquad
\operatorname{dist}(\mathbf b_j,s_i)\ge r_i+r_j.
```

A nonterminal ray may carry unresolved junction separation into a real
continuation edge; a terminal ray cannot. Violation after Murray propagation
now rejects the insertion transactionally and restores all topology, diameters,
and subtree counts. A synthetic regression enlarges one sibling from 20um to
25.1984um, proves that it swallows the opposite 20um terminal, and verifies
rollback with `murray_radius_expansion_overlap`.

The independent compact CSV auditor now applies the same terminal-endpoint
condition. The generated-versus-compact audit permits only direct compact
ancestors of the routed tip as a local exit lumen; a sibling is never exempt.
The candidate passes **3,458/3,458 Julia tests** in 2m15.2s and **18/18
independent Python audit tests**. v59 is the bounded end-to-end confirmation of
this exact model.

## v59 Local-Capacity Fixed-Point Diagnosis

v59 changed the compact growth trajectory because the terminal-fusion
invariant rejected an invalid insertion that v58 had retained. The corrected
growth result remained spatially acceptable:

- 6,876 added routed branches and 6,903 routed terminals;
- routed p95 1.1005mm against the unchanged 1.534mm cap-derived gate;
- valid one-component binary topology, domain containment, and fixed-XCAT
  capacity with maximum utilization 0.350859; and
- 131,712 demand points conserved.

However, ordinary nearest-Voronoi group loads now ranged from 2 to 66 while the
construction quota remained 64. The capacitated matcher therefore moved two
demands to their second-nearest terminal. Aggregate spare capacity elsewhere
does not cure this local deficit: using it would transport modeled tissue
demand across an ordinary Voronoi boundary and invalidate the independent
territorial separation argument.

The reference planner now enforces zero nearest-owner reassignments immediately
after assignment, before outlet projection or distal chunk planning. v59 would
therefore fail at the first mathematically decisive point instead of spending
time constructing geometry that cannot be accepted.

The reserve update is a monotone fixed-point iteration on the observed local
load:

```math
q_{k+1}=\max\!\left(q_k,\max_j\left|V_j(T(q_k))\right|\right),
\qquad
d_{k+1}=d_f q_{k+1}^{1/3},
```

where $T(q_k)$ is the routed terminal set constructed with quota $q_k$ and
$V_j$ is terminal $j$'s ordinary nearest-Voronoi demand cell. If
$q_{k+1}=q_k$ and no reassignment occurs, the envelope is self-consistent
for that deterministic validation configuration. Otherwise the next bounded
run uses exactly the observed maximum, not an arbitrary safety factor. For
v59, $q_{k+1}=66$ gives

```math
d_{k+1}=8\sqrt[3]{66}=32.32992016497752\ \mathrm{um}.
```

The early gate and its regression pass the complete **3,460/3,460 Julia test
suite** in 2m15.2s. v60 is the q=66 bounded fixed-point confirmation.

## v60 Fixed Point And Continuous-Detour Diagnosis

v60 established the bounded construction-envelope fixed point:

- 7,004 added routed branches and 7,031 compact terminals;
- routed p95 1.0968mm against the 1.534mm gate;
- valid one-component binary topology, route-domain containment, and supplied
  XCAT capacity with maximum utilization 0.283864;
- ordinary nearest-Voronoi group loads 1-60 against quota 66;
- zero overloaded terminals, zero nearest-owner reassignments, and all 131,712
  demands accepted on their first proposal; and
- 7,112 minimum-displacement outlet projections, with maximum 0.008mm.

Thus the monotone reserve update remains at $q=66$, and the bounded reference
construction diameter is

```math
d_c=8\sqrt[3]{66}=32.32992016497752\ \mathrm{um}.
```

The run still failed closed during terminal chunk 5,933. An 8um leaf chord was
blocked by a compact capsule of radius 0.635405mm. The chord's exact closest
centerline distance was 0.324839mm, so the deficit was 0.314567mm. The closest
approach occurred at 83.2411% of the chord, but the continuous fallback placed
every dogleg at the chord midpoint and sampled directions in a fixed angular
stencil. Of 816 candidates, 780 left the terminal's eroded ordinary-Voronoi
cell and the remaining 36 overlapped reserved capsules. The 1mm route graph
also had no resolution to represent the necessary subvoxel detour.

The corrected continuous candidate uses the exact segment-segment closest
points. After the existing stencil fails, it places a waypoint at the chord's
closest-point parameter and offsets it along the normalized separation vector
away from the blocking capsule. The offset magnitude is still searched from
the final vessel radius to less than half a route voxel, and every candidate
must pass unchanged full-edge domain, eroded-Voronoi, existing-point, and exact
finite-radius capsule predicates. This adds a missing geometrically privileged
direction; it does not weaken clearance or move a legal demand endpoint.

The synthetic narrow-territory regression passes **155/155 focused
flow-export tests**, and the complete candidate passes **3,467/3,467 Julia
tests** in 1m44.1s. v61 is the bounded end-to-end confirmation of q=66 plus the
closest-point continuous detour.

## v61 Generated-Ancestor Exit Diagnosis

v61 reproduced the q=66 compact result and passed the v60 blocked leaf. It then
failed closed while planning terminal position 742. The failed 6.8399um-radius
daughter began at a generated junction that was already inside two connected
upstream capsules from the same demand subtree:

- the immediate parent capsule ended at the route origin; and
- the short grandparent capsule was 12.3580um from the origin against a
  15.7358um candidate-plus-obstacle radius sum.

The planner stored generated segments as shared-junction obstacles but did not
preserve their topological ancestry when evaluating initial lumen exit. The
immediate parent could be handled as a shared endpoint, but the grandparent did
not share that exact coordinate. It was therefore treated as an unrelated
solid obstacle even though the daughter started inside its connected lumen.
Every possible outgoing segment necessarily intersected that capsule at
$t=0$, so adding more offset directions could not solve the failure.

The correction records the collision-segment index that created every demand
node. Before routing a daughter, it walks only that node's unique parent chain
and marks those ancestor capsules as eligible for one-way initial exit. The
existing clearance routine still admits an ancestor only when exact
point-to-segment distance proves that the current child's origin lies inside
the radius-expanded capsule. It merges only the interval component connected
to $t=0$; after leaving that component, ordinary clearance resumes and re-entry
is forbidden. Siblings, nearby vessels, and unrelated compact segments never
receive this permission.

The exact seven-capsule failure was replayed independently. An unrelated
reserved vessel lay 36.6139um from the origin against a 34.4816um required
radius sum, leaving only 2.1323um of clearance. With only the true generated
parent and grandparent marked as ancestors, the original straight route passed
all exact capsule predicates without changing a radius, tolerance, endpoint,
or territory constraint. The focused flow-export regression passes **159/159
tests**. v62 is the full-suite and bounded end-to-end confirmation of this
topology-correct connected-lumen rule.

## v62 Sibling-Polyline Junction Diagnosis

v62 again reproduced the q=66 compact fixed point, passed the generated-ancestor
failure, and reached terminal position 587. It then failed closed while checking
two 10.0794um-diameter sibling daughters. One daughter was a direct 762.616um
segment. The other began with an 8.624um routing waypoint segment and then
continued to its solved endpoint.

The shared-junction checker evaluated each sibling segment independently. Its
first waypoint edge was shorter than the angle-derived distance required for
the daughter centerlines to leave their radius-sum fusion zone, so the checker
reported `unresolved_junction` before considering the real continuation. All
832 offset candidates failed for the same reason. This was a discretization
dependence: adding a harmless waypoint changed whether the same continuous
physical sibling route was considered resolvable.

The corrected predicate evaluates the connected sibling polyline as one local
fusion set. At the current daughter's radius, only sibling capsules that contain
the common branchpoint enter the one-way initial interval union. The candidate
may leave that connected union once, but must terminate outside it and may not
re-enter. A short waypoint can therefore delegate unresolved separation to its
real continuation, while a swallowed terminal, duplicate retrace, or nonlocal
crossing remains invalid.

The exact v62 geometry was replayed. The old predicate failed on the 8.624um
first sibling edge; the connected-polyline predicate accepted the unchanged
762.616um daughter with no clearance failure. Synthetic tests additionally
prove rejection when the candidate ends inside the sibling union or exits and
re-enters it. The focused flow-export suite passes **163/163 tests**. v63 is the
complete-suite and bounded end-to-end confirmation.

## v63 Compact-Lumen Quadrature Diagnosis

v63 passed the v61 generated-ancestor case and the v62 sibling-polyline case.
It reproduced the q=66 fixed point:

- 7,004 added branches and 7,031 routed terminals;
- routed p95 1.0968mm against the 1.534mm gate;
- valid one-component binary topology, route-domain containment, and supplied
  XCAT capacity with maximum utilization 0.283864;
- ordinary nearest-Voronoi loads 1-60 against quota 66;
- zero nearest-owner reassignments, 131,712 first proposals, and 330,552 spare
  construction slots; and
- 7,112 ordinary territorial projections with maximum 0.008mm displacement.

Terminal position 5,933 then exposed a distinct geometric condition. Target
127,896 was assigned to its ordinary nearest routed terminal, but the target
coordinate lay inside a different compact arterial capsule. Its centerline
distance was 0.344413mm while an 8um daughter required 0.639405mm radius-sum
clearance. The minimum radial exit points almost opposite the assigned terminal
site, so 796 of 832 bounded offset candidates violated the terminal-site
Voronoi predicate and the remaining 36 collided with reserved capsules.

An exact replay of all 34 logged obstacles proved that no shifted direct chord
was clear, but eight shifted graph routes were globally capsule-clear. The first
used a 0.499999mm endpoint displacement, below the 0.536mm final supply scale.
Thus the physical constraints were feasible; the failure came from treating a
numerical terminal Voronoi partition as a physical wall even when the sampled
outlet had been displaced by predicted arterial lumen.

The corrected rule is narrow. Only an outlet exactly inside a strict compact
capsule may use a nonterritorial graph-route fallback, and only after all
territory-constrained routes fail. Demand ownership is unchanged. Domain and
exact capsule predicates are unchanged. Every endpoint displacement must be no
larger than the final supply radius, the exception count is reported, and the
independent full cross-chunk audit becomes the decisive separation proof.
Generated sibling and ancestor capsules are explicitly ineligible. Focused
flow-export and right-leg contract tests pass; v64 is the complete-suite and
bounded end-to-end confirmation.

## v64 Local-Resolution Diagnosis

v64 reproduced the validated growth state exactly: 7,004 added branches,
7,031 routed terminals, routed p95 1.096817mm, one valid binary arterial tree,
valid route-domain containment, maximum supplied-XCAT utilization 0.283864,
ordinary nearest-Voronoi load range 1-60 against quota 66, zero owner
reassignments, and 7,112 territorial projections with maximum displacement
0.008mm. The v63 compact-lumen target was accepted by the narrow exception.

A later singleton, terminal position 5,933 and target 65,589, then failed. The
target was simultaneously inside two strict compact capsules. Its penetrations
into their required daughter-plus-parent radius sums were 0.149528mm and
0.326214mm. The original translated direct and graph-path stencils rejected all
800 candidates. A dense 16,384-direction replay through the full 0.536mm bound
also found no translated direct or graph path.

This did not establish physical infeasibility. Dense endpoint sampling found a
clear endpoint at 0.328553mm displacement. An exact finite-radius local search
over the reconstructed seven-surface right-leg route domain and all 77 logged
obstacles found a legal path. The production implementation used a 0.05mm grid,
searched a $54\times65\times48$ box, visited 141,178 of 168,480 nodes, and
returned an 18-point path with 0.327003mm endpoint displacement. The complete
polyline passed the original continuous domain and capsule predicates. Thus the
v64 failure was missing subvoxel path construction, not evidence for changing
the anatomy, Murray law, assignment, radius-sum clearance, or endpoint bound.

The correction is restricted to the existing strict compact-lumen exception.
Only the true first edge may use proved connected-parent initial exit; all later
local-grid edges deny initial-exit and shared-junction privileges. Search
failure remains fail-closed. The local endpoint bound is passed from the final
equal-volume supply radius and is enforced before either graph-offset or local
routes are accepted. The route and exception counts are reported separately.

After this correction, the isolated complete Julia suite passes **3494/3494**
tests and the Python final-geometry/clearance suites pass **18/18** tests. v65
is the bounded production confirmation of the corrected exporter.

## v65 Launcher-Binding Failure

v65 completed the same deterministic growth state as v64: 7,004 added
branches, 7,031 routed terminals, routed p95 1.096817mm, and valid topology,
domain, and fixed-XCAT capacity audits. It then stopped before constructing the
first demand plan because the example passed the new endpoint bound through an
undefined local name, `final_geometry_supply_radius_cm`. The intended value had
already been computed earlier as `effective_supply_radius_cm`; both denote the
final equal-volume geometry supply radius in this execution mode.

The correction replaces the undefined name at both the planner call and the
post-plan locality assertion. No numerical value, geometry rule, or run
parameter changed. A source-level right-leg contract regression now rejects
reintroduction of the undefined binding, and that focused section passes
**35/35** tests. v66 is the fresh bounded production confirmation.

## v66 Compact-Clearance Diagnosis

v66 completed the deterministic bounded growth and demand plan: 7,004 added
branches, 7,031 routed terminals, routed p95 1.096817mm, 131,712 assigned final
leaves, zero owner reassignments, maximum ordinary nearest-Voronoi load 60
under quota 66, one arterial root, and a complete streamed arterial CSV. The
launch then stopped at the independent compact-tree capsule gate.

The first audit reported 100 predicted findings. Ninety-nine were validator
drift: the independent Python audit lacked the exact connected-union XCAT exit
rule already enforced during Julia growth. Porting the line-capsule parameter
interval construction, merging only the interval union connected to $t=0$, and
rejecting exit-then-re-entry reduced the result to one predicted finding. The
corrected audit exempts 211 exact grown-XCAT contacts and still reports all
1,262 supplied-XCAT-only findings without altering the supplied geometry.

The remaining pair was real. Grown segment 34,293 was a 25.30482um trunk whose
endpoint remained inside the final capsule of its direct parent 33,708 before
the streamed daughters bifurcated. Construction had accepted the complete
short edge through the local path-depth allowance. That is insufficient: every
growth proposal is a terminal at commit time, so later subdivision cannot
retroactively turn a buried endpoint into a valid branchpoint.

The first correction performed an exact endpoint-to-segment distance check
after the full candidate path was evaluated:

```math
\operatorname{dist}(\mathbf y,s)\ge r_c+r_s
\quad\forall s\text{ in the pre-existing compact tree}.
```

Intermediate points retain the connected-junction and supplied-lumen exit
rules, but the terminal endpoint has no such exemption. Because final predicted
radii may only shrink after demand assignment, an endpoint outside every
construction capsule remains outside in the exported compact tree. A
transactional regression covered a daughter buried in a segment that already
existed before the proposal. The complete Julia suite passed **3500/3500**
tests and the complete Python suite passed **23/23** tests. v67 was the bounded
confirmation of that narrower construction invariant and the synchronized
independent audit.

## v67 Stale-Checkout Quota Failure

v67 validated the terminal-emergence correction through growth. It stopped
with 6,876 added branches, 6,903 routed terminals, one valid arterial tree, and
routed p95 1.1005mm. This used 128 fewer branches than v66 while slightly
improving p95, so the stricter endpoint rule did not degrade spatial coverage.

The run then failed correctly before geometry construction. Its nearest
Voronoi load range was 1-66, but the isolated checkout's stale launcher default
had supplied a 32.0um routed diameter, which has only
$\lfloor(32/8)^3\rfloor=64$ hard leaves. Two targets would therefore have been
moved away from their nearest routed owner. The zero-reassignment gate rejected
that output. Direct inspection of the tmux server showed no inherited `VTS_*`
variables; the cause was partial checkout synchronization combined with a
launch command that did not explicitly pin the construction diameter.

The reference contract now declares `VTS_CONSTRUCTION_QUOTA=66`. Both preflight
and the simulator compute the actual Murray capacity from the routed and final
diameters and require

```math
q_{\mathrm{realized}}\ge q_{\mathrm{declared}}.
```

The exact stale configuration, 32.0um with declared q=66, now fails immediately
before anatomy parsing with realized capacity 64. A fully synchronized dry-run
rsync check reports no source differences, and focused right-leg contract tests
pass. v68 explicitly pins q=66 and
`VTS_EXPLICIT_TERMINAL_UM=32.32992016497752` for the next bounded confirmation.

## v68 Same-Proposal Terminal Diagnosis

v68 restored the exact q=66 reference configuration and reproduced the compact
fixed point:

- 7,004 added branches and 7,031 routed terminals;
- routed p95 1.0968mm against the 1.534mm gate;
- one arterial root, valid binary topology, valid route-domain containment, and
  maximum supplied-XCAT utilization 0.283864;
- nearest-Voronoi loads 1-60 under hard capacity 66, with zero owner
  reassignments; and
- exactly 131,712 final 8um predicted terminals.

The complete final-geometry audit passed before the compact gate: empirical p95
was 0.510042mm and its 99% DKW upper bound was 0.513928mm, below the 0.536118mm
acceptance threshold. The complete arterial CSV had one root, maximum two
children, no degenerate rows, and no parent-order errors.

The independent compact audit still found the exact segment 34,293 versus
33,708 pair. An exact Julia replay showed why. The old-tree endpoint guard
correctly rejects the 25.30482um daughter when segment 33,708 already exists,
but accepts the unchanged coordinates when the 0.5mm parent edge and folded
daughter are two waypoints committed in one proposal. The self-clearance rule's
local path-depth allowance had exempted the entire short final edge.

The corrected invariant treats the proposal endpoint as a terminal against both
sets of obstacles. If $e_1,\ldots,e_{m-1}$ are the earlier edges in the same
proposed polyline, then in addition to the old-tree checks it requires

```math
\operatorname{dist}(\mathbf y,e_j)\ge 2r_c,
\qquad j=1,\ldots,m-1.
```

The ordinary connected-path allowance still applies to intermediate waypoints;
only the final endpoint loses that exemption. The exact v68 replay now fails
transactionally as `buried_terminal_endpoint`, while established nonlocal
self-crossing diagnostics retain precedence. The focused flow/export suite
passes, including the production terminal-snap fallback that can discard an
infeasible target snap without weakening the route. v69 is the required fresh
bounded confirmation.

## v69 Fixed-Junction Local-Resolution Diagnosis

v69 passed the corrected same-proposal growth invariant and stopped later in
demand-conditioned subdivision. Growth added 6,949 predicted branches and
finished with 6,976 compact terminals including fixed XCAT terminals. The
realized 6,949 assignable routed terminals had ordinary nearest-Voronoi loads
1-58 under quota 66, 326,922 spare hard-capacity units, zero owner
reassignments, and 7,108 minimum-displacement territory projections with a
maximum displacement of 0.008mm. Growth stopped only after no further
finite-radius proposal was legal; routed p95 had already fallen to 1.0902mm,
below the 1.534mm gate.

The failure occurred while connecting a two-demand subgroup to the solved
internal junction

```math
\mathbf y=(-11.0980060113,\ 2.1147887996,\ 48.6057597910)\ \mathrm{cm}
```

from

```math
\mathbf x=(-11.1366405167,\ 2.1304243484,\ 48.6056098385)\ \mathrm{cm}.
```

For candidate radius $r_c=5.039684\,\mu\mathrm m$, the blocking supplied
capsule had radius $r_s=182.557826\,\mu\mathrm m$, so the required centerline
clearance was $r_c+r_s=0.187598$mm. The origin and junction were individually
legal: their centerline distances were 0.193184mm and 0.190710mm. However, the
straight chord crossed the finite capsule with minimum centerline distance
0.005244mm. Thus neither endpoint was buried; they lay on opposite clear sides
of a blocked chord.

The direct offset stencil rejected 829 of 832 candidates for exact capsule
overlap and three for territory. The constrained 1mm graph found no path, and
the translated base graph was also blocked. This does not justify changing
the supplied artery, solved junction, Murray radius, territory owner, or
radius-sum inequality. The obstacle radius was only 0.182558mm, so the 1mm
route basis was too coarse to represent a local dogleg around a continuously
finite obstacle.

The correction generalizes the already audited compact-lumen local lattice to
an exact-endpoint mode. It uses

```math
h=\max\left(r_c,\min\left(h_\Omega/20,R/10\right)\right),
```

keeps every intermediate point inside the exact route domain and the owner's
eroded Voronoi cell, denies initial-exit and shared-junction privileges after
the true first edge, and requires an exact clear connector to the original
solved junction. The returned endpoint displacement is identically zero. The
complete piecewise-linear path is then rechecked with the original continuous
capsule, domain, and territory predicates; the lattice itself never grants
physical clearance.

An exact translated replay of the measured v69 endpoint and the twelve local
segments emitted in its bounded diagnostic now finds a legal fixed-endpoint
local route. A separate deterministic
sub-millimeter S-corridor regression proves that the production fallback can
construct a multi-waypoint route when every one-waypoint offset is blocked.
The focused Julia flow/export suite passes, including 198/198 streamed-export
checks. v70 is the required fresh bounded confirmation and independent audit.

## v70 Audit And Replay Diagnosis

v70 completed the corrected fixed-junction geometry and reproduced the bounded
growth state with 6,949 added branches, 6,949 assignable routed terminals, and
routed p95 1.0902mm. Ordinary nearest-Voronoi loads were 1-58 under quota 66,
all 131,712 demands retained their nearest owner, and the complete exported
tree had one root, maximum two children, no degenerate rows, and exactly
131,712 predicted terminal leaves.

The exact complete-geometry audit passed:

- empirical p95: **0.509454mm**;
- 99% DKW p95 interval: **0.505793-0.513319mm**;
- acceptance threshold: **0.536118mm**;
- final maximum sampled distance: **0.964949mm**.

The original cross-chunk audit reported 30 generated-to-compact findings even
though independent cross-chunk separation was positive by 72.396um. Replacing
its tree-path-gap heuristic with the simulator's exact connected capsule-union
construction reduced those findings to six. The remaining six were three
logical compact vessels split into two physical CSV rows by the L/D safety
exporter. The revised validator uses the unsplit topology audit's authoritative
parent, length, label, and diameter fields to map physical rows back to each
logical capsule; it does not guess boundaries from collinearity. The resulting
exact audit passed with zero
cross-chunk violations, zero generated-to-compact violations, and zero terminal
leaves left inside parent lumen.

v70 also warned that 253,660 planned generated logical segments became 252,758
during CSV writing. The geometry was valid, but the count difference exposed a
reproducibility defect: planning reserved pre-Murray construction capsules,
whereas writing rebuilt after predicted compact radii had shrunk. The smaller
obstacles allowed 902 waypoint segments to disappear. The corrected plan now
stores its complete construction-radius vector, export replays against those
same conservative capsules, and any per-terminal or global logical-count
difference is a hard error. Focused Julia flow/export tests pass, including
explicit radius-snapshot replay and scaffold-enlargement rejection. v71 is the
clean confirmation of exact plan/export identity.

## v71 Fixed-Anatomy Replay Diagnosis

v71 reproduced the deterministic bounded growth and demand plan, including
6,949 added branches, routed p95 1.0902mm, ordinary nearest-Voronoi loads 1-58,
zero owner reassignment, and 253,660 planned generated logical segments. It
then failed before writing generated rows because ten early compact segments
were larger than the radii stored by the plan.

Checkpoint inspection proved that every flagged segment was supplied XCAT
anatomy. Their post-growth values had not changed. A legacy call after planning
then recomputed each split fixed segment's diameter from the nearest source-path
midpoint. For the first flagged examples, the change was:

| Segment | Planned diameter | Late diameter |
|---:|---:|---:|
| 15 | 6375.243um | 6387.516um |
| 102 | 6118.546um | 6147.827um |
| 396 | 3325.193um | 3390.095um |
| 422 | 1270.811um | 1288.676um |

The source input is represented as a piecewise-constant diameter on each
centerline segment. Splitting such a segment for a topological attachment must
copy that diameter to both pieces; re-interpolating the pieces afterward is a
different anatomical model. It also changes collision obstacles after route
planning, which invalidates deterministic replay.

The correction removes the late re-interpolation. Growth now snapshots every
fixed capsule and, after construction, proves that all current fixed pieces are
a geometry- and length-preserving partition with the original diameter.
Subdivision requires exact fixed-diameter identity across Murray recomputation,
and streamed export independently requires each fixed radius to equal its
stored planned radius. Predicted radii retain the conservative one-sided
shrinkage rule. Focused validation passes: connected-scaffold tests 18/18,
flow/export tests 94/94, transactional fixed-anatomy tests 91/91, and streamed
flow-ready export tests 206/206. v72 is the required fresh bounded confirmation.

## v72 Accepted Bounded Confirmation

v72 completed successfully on GPU 4 from simulator source SHA-256
`574649e40d9a27235473632011f93cb9b27ec925fcbb8326702f5e00c24cd53c`.
The run started at 06:50:05 and completed at 07:08:26 PDT on 2026-07-16.

The routed construction and supplied-anatomy gates passed:

- 6,949 predicted routed branches were added, producing 6,949 assignable
  compact terminals;
- routed p95 was 1.0902mm, below the 1.534mm routed acceptance gate;
- ordinary nearest-Voronoi loads were 1-58 under the hard q=66 construction
  capacity, with zero demand-owner reassignment;
- the realized compact terminals retained 326,922 unused Murray-capacity
  units after assigning all 131,712 final demands;
- topology was valid with one root and at most two children;
- all 2,629 current fixed XCAT pieces formed a geometry- and
  length-preserving partition of the supplied fixed capsules with unchanged
  piecewise-constant diameters;
- fixed-vessel terminal capacity and route-domain containment both passed.

The deterministic subdivision and export gates also passed:

- planned and exported generated logical segments matched exactly at 253,660;
- the L/D guard materialized those logical capsules as 681,583 physical rows;
- the complete arterial CSV contained 793,495 rows;
- the exported graph had one root, one connected component, no parent-order
  errors, no invalid or degenerate rows, no vein-labeled rows, and maximum two
  children;
- exactly 131,712 predicted 8um terminal leaves were present, plus 27 supplied
  fixed-XCAT terminal leaves reported separately.

The independent final-geometry coverage audit used every one of the 131,712
uniform target-volume samples and every exported arterial row:

- empirical p50: 0.316060mm;
- empirical p95: **0.509399mm**;
- 99% DKW p95 interval: **0.505685-0.513261mm**;
- acceptance threshold: **0.536118mm**;
- maximum sampled target-to-vessel distance: 0.964949mm.

The exact compact audit found zero predicted capsule-clearance violations,
zero predicted degenerate segments, and zero duplicate predicted children.
It separately reported 1,259 overlaps involving only supplied fixed XCAT
capsules; these are input-anatomy findings, not simulator-created predicted
overlaps. The authoritative cross-chunk audit found:

- zero generated-to-compact capsule violations;
- zero independent cross-chunk capsule violations;
- zero generated terminal leaves inside compact lumen;
- minimum independent cross-chunk surface clearance 72.396um.

The complete current test evidence is **3,544/3,544 Julia tests** and
**27/27 Python geometry-audit tests** passing.

## v75 Exact-Routing Optimization Confirmation

v75 completed successfully on GPU 4 from the exact simulator source SHA-256
`21468cfb0eb119b387e54011cc7199b246bc83bcc3df468eb1569883ea67d270`.
The launcher ran from 15:23:36 through 15:38:41 PDT on 2026-07-16. The
simulator itself ran for approximately 13m24s, compared with approximately
16m40s for v72. End-to-end time including audits fell from approximately
18m21s to 15m05s, a 17.8% reduction, even though v75 accepted more routed
branches.

The optimization changes data structures and exact-state reuse, not the
vascular model:

- A* now uses an indexed decrease-key heap with one live label per node and a
  typed undirected-edge key;
- edges proved illegal by exact Float64 capsule tests remain cached because
  accepted growth only adds obstacles, increases Murray radii, or partitions
  a fixed equal-radius capsule;
- exact segment radii and maximum radii are computed once per accepted tree
  state and rebuilt immediately after every accepted transaction;
- path cost, shell penalty, finite-radius clearance, fixed XCAT anatomy,
  Murray propagation, rollback, and all acceptance rules are unchanged.

The production checkpoint benchmark reconstructed the 12.9-million-node route
graph without mutating it. Four deterministic routes retained identical node
paths, while total route time fell from 57.916ms to 3.764ms, a 15.39x
microbenchmark speedup. End-to-end growth rounds improved by 1.40x-2.50x at
representative rounds 20-50. At round 55, 686 A* calls and 550 reroutes used
only 101ms, confirming that GPU A* would no longer address a material
bottleneck.

The v75 scientific and export results passed every gate:

- 7,143 routed branches and 7,143 assignable compact terminals were produced;
- routed p95 was 1.090014mm, below the 1.534mm gate;
- all 131,712 final demands were assigned with nearest-Voronoi loads of 2-57
  under the hard q=66 capacity and zero owner reassignment;
- realized hard Murray capacity was 471,438, leaving 339,726 spare units;
- 253,113 generated logical segments replayed exactly as 680,326 physical
  rows, and the complete arterial CSV contained 792,677 rows;
- the graph had one root and one connected component, maximum two children,
  and no invalid, degenerate, misordered, or vein-labeled rows;
- the final prediction had exactly 131,712 generated 8um terminal leaves plus
  27 supplied fixed-XCAT leaves;
- final empirical p95 was **0.509943mm**, with a 99% DKW interval of
  **0.506166-0.513904mm**, below the **0.536118mm** threshold;
- the maximum sampled target-to-vessel distance was 0.952241mm;
- compact and cross-chunk audits found zero predicted-geometry violations,
  zero generated terminals inside compact lumen, and a minimum independent
  cross-chunk surface clearance of 179.804um;
- 1,260 fixed-input-only XCAT findings were reported without changing supplied
  anatomy, and no post-hoc geometry repair was applied.

An indexed heap can choose a different member of a set of exactly equal-cost
paths, so v75 is not required to reproduce v72 byte for byte. It preserves the
shortest-path objective and exact feasibility predicates. Its final p95 differs
from v72 by only 0.000544mm (0.544um), within sampling uncertainty, and both
runs independently satisfy all predeclared gates.

The complete regression evidence is **3,555/3,555 Julia tests** and **27/27
Python geometry-audit tests** passing. The focused flow, growth, collision,
topology, and export suite also passed after restoring and verifying the exact
v75 production source hash.

## v76 Post-Review Contract Hardening

Five review findings were reproducible and corrected in source SHA-256
`6d4424b2930a2e19d98650953a736f60c1abb829d1d695a825211d0dd86fab28`:

1. Fixed-anatomy preservation now projects every current fixed piece onto its
   matched reference segment and requires a complete, non-overlapping interval
   partition. Equal total length can no longer hide duplicated and missing
   intervals.
2. A no-op streamed subdivision reports the existing eligible leaves and zero
   generated segments. Supplying demand coordinates when the requested target
   diameter does not refine the compact terminal diameter is a hard error.
3. `tree_topology_audit` now requires `tree.root_vertex` to equal the unique
   structural root obtained from `parent_vertex`.
4. Growth and demand routes use multi-source/multi-goal A* initialized with
   exact Euclidean connector costs. The selected route minimizes source
   connector plus graph cost plus goal connector across the declared finite
   candidate sets instead of returning the first feasible enumerated pair.
5. Flow-export text fields use CSV quote doubling and field quoting for commas,
   quotes, carriage returns, and newlines in compact, streamed, and audit CSV
   writers.

Adversarial regressions reproduce the original counterexamples: an out-and-back
fixed chain with duplicated first half, a false declared root, a demand-bearing
no-op subdivision, source- and goal-order routing counterexamples, and quoted
CSV branch/label fields. The full regression evidence is **3,575/3,575 Julia
tests** and **27/27 Python geometry-audit tests** passing.

The identical bounded v76 confirmation ran from 16:27:13 through 16:39:15 PDT
on 2026-07-16. The simulator stage took approximately 10m22s and the complete
launcher took 12m02s. Its accepted scientific results were:

- 7,260 routed branches with routed p95 1.0956mm;
- all 131,712 demands assigned with nearest loads 1-57 under q=66, zero owner
  reassignment, hard capacity 479,160, and 347,448 spare units;
- 252,995 generated logical segments materialized as 679,039 physical rows;
- 787,027 complete arterial CSV rows and exactly 131,712 predicted 8um leaves
  plus 27 supplied fixed leaves;
- one root, one connected component, maximum two children, no invalid or
  degenerate rows, and maximum L/D 24.999613 under the limit of 25;
- empirical p95 **0.510259mm**, 99% DKW interval
  **0.506518-0.514548mm**, and maximum sampled distance 0.964949mm, all below
  the 0.536118mm p95 acceptance threshold;
- zero predicted compact-capsule violations, zero generated-to-compact or
  cross-chunk violations, and zero generated terminal leaves inside compact
  lumen;
- 1,268 fixed-input-only XCAT findings reported without rewriting supplied
  anatomy; and
- minimum independent cross-chunk surface clearance 0.433737um, positive under
  the exact radius-sum predicate and its declared relative tolerance.

## Full-Run Recommendation

The model is accepted for a full-scale geometry run using the exact v76 source
hash and the existing scientific contracts. v76 supersedes v75 because it
closes the five review findings while preserving every accepted physical gate
and improving bounded runtime. Earlier geometry should not be promoted because
it predates one or more of these invariants. The full run must preserve all of
the following:

1. The exact final leaf count is reached. Routed growth either reaches its cap
   or stops only because no additional finite-radius branch is legal after the
   routed p95 gate has passed; the realized compact terminals must still prove
   sufficient hard Murray capacity with zero nearest-owner reassignment.
2. One connected arterial component, maximum two children, and valid parent
   ordering are confirmed.
3. Routed p95 is at most 1.534 mm for the fixed bounded ROI.
4. The final DKW upper confidence bound for p95 is at most approximately
   0.536 mm.
5. Compact-scaffold, generated-versus-compact, and cross-chunk capsule audits
   report zero violations involving predicted geometry; supplied fixed-only
   XCAT findings remain reported separately.
6. The complete flow-ready arterial CSV and required audit files are written.

Operationally, use the mounted Artin storage, the production launcher with
preflight enabled, the recorded source hash, and a free RTX 4090. Scale and
audit sample counts may change for the full run; scientific or geometric
parameters should not be changed without another bounded confirmation.

### Full-Scale Capacity Preflight Correction

The first full-scale v76 launch was stopped before growth because the runtime
allocator incorrectly required the requested routed-density cap of 1,176,471
to fit inside the connected inlet's 364,457-outlet Murray capacity. That check
contradicted the demand-conditioned contract above: the larger count defines
the strict routed p95 benchmark, while fewer routed outlets are permitted only
when their aggregate hard capacity can conserve all final demand.

The corrected allocator retains the 1,176,471-bed p95 gate but limits actual
growth to the inlet capacity. For the reference construction quota,

```math
364{,}457\times66=24{,}054{,}162>20{,}000{,}000.
```

Preflight and runtime now enforce this inequality independently. Explicit
growth, non-streamed subdivision, symmetric subdivision, and any configuration
whose aggregate capacity is below the declared final count still fail closed.
Disk and compact-tree estimates use the Murray-limited routed cap; final CSV
and audit estimates continue to use all 20 million demanded leaves.

The full arterial CSV is the complete materialized 8um geometry input for
FlowSim. The hemodynamic CSV remains a compact routed-scaffold diagnostic and
does not contain the streamed distal subdivision.

The remaining scientific limitation is external validation: uniform
voxel-volume demand, Murray exponents, terminal diameter, and supplied anatomy
are declared model inputs or hypotheses. The accepted result is a
physics-constrained vascular prediction and still requires comparison against
measured vascular/perfusion data before biological accuracy claims.
