# Prospective Hierarchical Construction

## Purpose

The prospective constructor connects a prescribed set of arterial outlets
without enlarging, moving, repairing, pruning, or subdividing accepted
predicted geometry afterward. Every subtree load is known before its proximal
branch is routed. Its Murray diameter is therefore final when finite-radius
clearance is evaluated.

Supplied XCAT arteries remain immutable input anatomy. The predicted tree is
one connected continuation of that scaffold.

## Declared Demand

Let the prescribed outlet set be

$$
S=\{\mathbf{s}_1,\ldots,\mathbf{s}_N\}\subset\Omega,
$$

where every site represents one equal terminal flow unit $q_t$. For an edge
$e$ whose downstream subtree contains $N_e$ sites,

$$
Q_e=N_eq_t.
$$

The present reference run uses equal units. Tissue-dependent demand is
represented by the spatial density of sites, not by changing flow after the
tree is built.

Before topology construction, each site is tested against every immutable
supplied-vessel capsule. A terminal of radius $r_t$ is admissible only if

$$
\operatorname{dist}(\mathbf{s}_i,e)\ge r_t+r_e
$$

for every supplied segment $e$. An inadmissible planning site is replaced,
before construction, by the nearest legal target-domain candidate that
preserves the declared site-separation guard. The revised plan must still pass
the independent p95 certificate. This is outlet-plan feasibility, not repair
of a constructed tree.

### Prospective Outlet Access

Every unserved prescribed site remains a future hydraulic boundary condition.
An internal vessel cannot occupy that point and still later create a distinct
terminal outlet there. Therefore a proposed centerline edge $E_e$ of final
radius $r_e$ is admissible only if

$$
\operatorname{dist}(\mathbf{s}_i,E_e)\ge r_e+r_t
\qquad\text{for every unserved }i.
$$

The sole exemption is the terminal daughter assigned to $\mathbf{s}_i$; that
daughter may end exactly at its own site but must preserve every other outlet.
This is a necessary geometric condition for the declared outlet boundary
conditions, not a fitted biological spacing parameter.

The predicate is applied to direct routes, anchor-to-graph connectors, every
candidate A* edge, and the final prepared centerline. A spatial point grid
provides a complete broad phase: for an edge of length $L$, only sites inside
the midpoint ball of radius $L/2+r_e+r_t$ can violate the inequality. Exact
point-to-segment distance remains the CPU authority.

## Deterministic Territory Hierarchy

For a cluster $A$ of equal-demand sites, its centroid is

$$
\mathbf{c}_A=\frac{1}{|A|}\sum_{i\in A}\mathbf{s}_i.
$$

The covariance ledger is

$$
C_A=\sum_{i\in A}
(\mathbf{s}_i-\mathbf{c}_A)(\mathbf{s}_i-\mathbf{c}_A)^T.
$$

Sites are ordered by projection onto the principal eigenvector of $C_A$ and
split at the median. This gives two nonempty subtrees whose counts differ by
at most one. Index order resolves exact ties.

PCA median partitioning is a deterministic balanced spatial prior. It is not
claimed to reproduce observed developmental angiogenesis or to find the
globally optimal vascular topology. Measured perfusion territories can replace
this partitioner without changing the downstream construction contract.

## Fixed-Anatomy Root Grafts

Nearest supplied-artery labels provide the initial territory partition, but
the code does not impose one predicted trunk per input path label. That would
be an arbitrary file-format constraint rather than vascular physics. If an
aggregate territory cannot leave its supplied artery at its final Murray
radius, the same PCA median rule recursively divides it into smaller,
known-load root territories. The split stops only when every retained root has
at least one route that is feasible against immutable anatomy. It changes the
construction plan before mutation; it does not repair accepted geometry.

All retained root alternatives are then solved simultaneously. If
$C_g$ is the finite candidate set for root territory $g$, the selector solves

$$
\min_{c_g\in C_g}\sum_g J(c_g)
$$

subject to pairwise finite-radius capsule exclusion and cumulative supplied
capacity:

$$
\operatorname{dist}(P_{c_g},P_{c_h})\ge r_{c_g}+r_{c_h},
\qquad
n_s^{(0)}+\sum_{g:s\in A(c_g)}N_g\le
\left\lfloor n(d_s)\right\rfloor.
$$

Here $A(c_g)$ is the set of fixed segments upstream of candidate $c_g$.
Deterministic branch-and-bound gives the minimum summed objective over the
generated alternatives. This is exact for that finite candidate set, not a
claim of global optimality over all continuous curves.

For each anatomical anchor, graph nodes around the continuous minimum-work
branchpoint are evaluated in lower-bound order. If the unconstrained node
occupies a reserved outlet port, the next admissible node is considered; the
territory is split only when no tested root alternative is feasible. Root
alternatives use exact routed parent length plus both daughter chord terms, so
the same minimum-work functional ranks root and non-root bifurcations.

## Final Murray Diameters

For the reference cubic law,

$$
d_e=d_tN_e^{1/3},
\qquad
d_p^3=d_1^3+d_2^3.
$$

The code also supports a declared exponent, but only the cubic case is the
stationary radius of the normalized steady Newtonian minimum-work model. A
predicted diameter is assigned before routing and is not increased later.
Supplied diameters are never fitted to this equation; they are checked only as
capacity constraints.

## Branchpoint Objective

For segment diameter $d$, downstream count $n$, and terminal diameter $d_t$,
the normalized work density is

$$
j(n,d)=n^2\left(\frac{d_t}{d}\right)^4
+2\left(\frac{d}{d_t}\right)^2.
$$

At a parent anchor $\mathbf{a}$ with child cluster representatives
$\mathbf{c}_1,\mathbf{c}_2$, the unconstrained branchpoint solves

$$
\min_{\mathbf{x}}
j(N_1+N_2,d_p)\|\mathbf{x}-\mathbf{a}\|_2
+j(N_1,d_1)\|\mathbf{x}-\mathbf{c}_1\|_2
+j(N_2,d_2)\|\mathbf{x}-\mathbf{c}_2\|_2.
$$

This weighted geometric median is evaluated by Weiszfeld iteration. The
continuous optimum can coincide with an anchor or child representative, which
would create a zero-length edge or make an outlet also be a junction. The
implemented discrete constrained problem searches the local route-graph
neighborhood and selects the lowest-work node satisfying

$$
\|\mathbf{x}-\mathbf{a}\|_2\ge h,
\qquad
\|\mathbf{x}-\mathbf{c}_k\|_2\ge h,
$$

where $h$ is the route-grid resolution. This is a numerical resolvability
constraint, not a physiological minimum branch length. Feasible local nodes
are ordered by this straight-line objective, which is a lower bound because a
domain-constrained route cannot be shorter than its chord. For every candidate
that can still beat the incumbent, the parent term is replaced by the exact
routed length. Search stops only when the next lower bound cannot improve the
best feasible routed objective. A blocked unconstrained optimum therefore does
not terminate construction when a nearby feasible branchpoint exists.

For a final two-outlet subtree, candidate acceptance is stronger. The parent
and both terminal daughters are routed prospectively and evaluated together:

$$
J(\mathbf{x})=
j(2,d_p)L_R(\mathbf{a},\mathbf{x})+
j(1,d_t)L_R(\mathbf{x},\mathbf{s}_1)+
j(1,d_t)L_R(\mathbf{x},\mathbf{s}_2),
$$

where $L_R$ is shortest admissible route length in the declared domain. The
three paths must clear the existing tree and separate outside their one
connected junction neighborhood. Nothing is committed until this complete
local bifurcation is feasible. For a three-outlet subtree, the singleton
daughter is handled by the same prospective rule and the two-outlet daughter
remains a subsequent planned subtree.

## Top-Down Construction

Internal support tasks are processed top down. All root grafts are jointly
selected before the first predicted mutation, and multi-site branches establish
proximal structure before deeper tasks. Terminal daughters are not deferred,
globally rematched, or attached in a later phase. When a two- or three-site
task is reached, its exact terminal geometry is part of that task's
branchpoint optimization and atomic commit. This preserves each PCA territory,
exact site identity, subtree count, and final Murray radius.

The task order is derived from the complete PCA hierarchy before mutation. Both
immediate daughters of a branchpoint receive priority before either daughter's
descendants; after that sibling pair is established, its territory is completed
before unrelated distal territories. A deterministic min-heap enforces this
order. This avoids both extremes that produced avoidable geometric dependence:
building one complete daughter before its sibling has an outlet corridor, and
building the entire internal skeleton before any terminal access is certified.

Each branch transaction must satisfy all of the following before commit:

1. its centerline remains in the declared route domain;
2. its final-radius capsule clears every non-connected existing capsule;
3. its endpoint is the exact prescribed site for a singleton subtree;
4. the attachment preserves binary predicted topology;
5. every supplied upstream segment retains sufficient inverse-Murray capacity;
6. its path has no nonlocal self-overlap.

The route graph proposes a shortest feasible centerline. An exact tissue site
is not represented by only its nearest voxel center. Let $G_i$ be every local
graph node with an admissible straight connector to site $\mathbf{s}_i$ within
the declared terminal-snap bound. Terminal routing solves

$$
\min_{g\in G_i}
\left[L_G(\mathbf{x},g)+\|g-\mathbf{s}_i\|_2\right].
$$

Thus one cut-off nearest voxel cannot create a false infeasibility when another
legal local connector exists. Every connector and the raw selected graph path
are checked against the domain and finite-radius capsules. If two primitives in
that same path violate self-clearance, deterministic best-first conflict search
branches by excluding either primitive and reruns A*. Exact outlet paths are
not subsequently compressed. CUDA provides conservative distance, source, and
collision broad phases. Positive collision decisions, conflict identity, and
topology mutation remain exact CPU authority. Version 38 additionally routes
large exact connector problems with a GPU Bellman field whose full
source/edge/predecessor certificate is checked on the CPU. The full-sweep
heart-graph validator has zero distance error; a complete end-to-end version-38
CPU/GPU morphology-equivalence run is still required before production.

## Why This Replaces Incremental Radius Growth

Incremental insertion initially routes a branch at a small radius, then later
terminal additions enlarge its ancestors. Even if every insertion is locally
valid, a later Murray expansion can collide with geometry that was accepted
under the earlier smaller envelope. Freezing the collided subtree is a valid
infeasibility proof for that already-built geometry, but it cannot guarantee
completion of the prescribed plan.

The prospective hierarchy removes that nonmonotone state change:

$$
r_e^{\mathrm{construction}}=r_e^{\mathrm{final}}.
$$

No later transaction increases $r_e$, so an accepted clearance inequality
cannot become false through Murray propagation.

## Reuse And Exact Resume

Route-graph caching is optional and guarded by exact equality of the graph
point set, complete voxel-domain mask, origin, spacing, neighbor count, and
edge-cost settings. A stale or unreadable cache is rebuilt; it is never used as
an approximate substitute for the requested domain.

Hierarchy checkpoints are atomic exact-resume states. They contain the tree,
next scheduled task, pending task queue, exact completed-site bit ledger,
root/source counts, immutable-anatomy reference, outlet plan, domain mask, and
all numerical construction parameters. Resume requires exact equality of the
plan, domain, fixed anatomy, and contract. This preserves completed
construction work after interruption without moving or repairing a vessel.

## Scientific Status

The construction follows the same broad constrained-constructive principle as
CCO: each accepted vessel obeys flow, radius, bifurcation, and geometric
constraints. CCO and global constructive optimization references include
[Karch et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC2220066/),
[Jaquet et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7969782/), and
[Keelan et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9198513/). A related
tissue-partitioned global branching optimization is described by
[Gharahi et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10167159/).

These sources support constrained constructive optimization; they do not prove
that the present PCA hierarchy is anatomically true. Subject-specific
morphometry, perfusion territories, branch-angle distributions, and flow data
remain required external validation.
