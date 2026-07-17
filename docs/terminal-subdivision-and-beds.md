# Terminal Subdivision And Collapsed Beds

This file documents how the simulator expands routed terminal branches to a
smaller target diameter, and how it can represent unresolved microvascular beds
without materializing every small segment. There are two explicit geometry
modes. The 8um reference model uses demand-conditioned subdivision. Symmetric
Murray subdivision remains available as a labeled fallback/sensitivity mode.

Relevant source:

- `src/growth_tree.jl`
- `src/flow_export.jl`
- `examples/right_leg_xcat_50um_gpu.jl`

## Reference Demand-Conditioned Subdivision

Let the routed terminal endpoints be

```math
T=\{\mathbf t_j\}_{j=1}^{N_g}
```

and let the equal-volume deterministic demand quadrature be

```math
X=\{\mathbf x_i\}_{i=1}^{N_f}.
```

Each routed terminal has a hard integer quota obtained from the inverse Murray
law:

```math
q_j=
\left\lfloor
N(d_j;d_f,\gamma_d,\gamma_p,d_*)+\epsilon_N
\right\rfloor .
```

Demand points are accepted only when $d_f$ is strictly smaller than the
compact-tree terminal diameter, so subdivision can represent every demand as
a final leaf. If no diameter refinement is requested, symmetric no-op planning
reports the existing eligible terminal leaves and zero generated segments. A
simultaneous `target_points_cm` request fails explicitly instead of
silently discarding demand coordinates.

Here $d_j$ is the diameter actually reserved while routed terminal $j$ was
constructed and $d_f$ is the final diameter. Planning is rejected before any
distal geometry is built unless

```math
\sum_{j=1}^{N_g}q_j\ge N_f.
```

Demand points rank terminals by increasing Euclidean distance. Terminals rank
demand points by the same distance and retain at most $q_j$ proposals. The
implementation runs deterministic many-to-one deferred acceptance. Exact
$k$-nearest preference lists are generated with a proved spatial-grid lower
bound. If a rejected target exhausts its list, only that target doubles its
exact preference depth and continues proposing; accepted targets and terminal
holdings are retained. When every target is assigned, every omitted terminal
is farther than that target's accepted owner. The result is therefore stable
over the complete Euclidean preferences: there is no demand-terminal pair
that prefer one another to the final assignment.

The demand set owned by routed terminal $j$ is

```math
S_j=\{i:a(i)=j\},\qquad n_j=|S_j|.
```

The assignment must satisfy all three hard conditions:

```math
1\le n_j\le q_j,
\qquad
\sum_{j=1}^{N_g}n_j=N_f.
```

Empty groups, quota overflow, and insufficient aggregate capacity are hard
errors. Ties in either preference order are resolved by integer index. The
matching is a mathematically defined spatial allocation, not a claim that
developmental angiogenesis performs deferred acceptance.

The reference launcher separates routed density from construction reserve:

```math
N_{g,\mathrm{cap}}=\left\lceil\frac{N_f}{17}\right\rceil,
\qquad
d_{\mathrm{construction}}=8\sqrt[3]{66}\ \mathrm{um}
=32.32992016497752\ \mathrm{um}.
```

Thus $q_j=66$ below the 200um exponent transition, while 17 defines the nominal
load at the requested routed cap. Seventeen is an explicit spatial-resolution
choice. Sixty-six is the bounded construction fixed point: the q=64 run was
invalidated by an ordinary nearest-Voronoi maximum of 66, and reconstruction at
q=66 produced maximum load 60. Neither value is an inferred biological
constant. If finite-radius growth saturates below the cap, the cap-derived p95
gate remains unchanged and aggregate capacity is rechecked on the actual tips.

The reference pipeline fails if allocation moves even one demand away from its
nearest terminal. Each outlet is projected only when needed by minimum
Euclidean displacement into the finite-radius erosion of its own ordinary
Voronoi cell. This retains the proof that independently streamed chunks occupy
disjoint territorial interiors. Projection count and maximum displacement are
reported, displacement may not exceed the final equal-volume supply radius,
and final coverage is audited against the original quadrature points.

### Compact-Lumen Outlet Exception

The target quadrature is generated before the predicted compact tree exists.
A later compact artery can therefore occupy a quadrature outlet. For final leaf
radius $r_f$ and compact segment $s$ of radius $r_s$, the strict condition is

```math
\operatorname{dist}(\mathbf x,s)<r_f+r_s.
```

Such a point is not a realizable tissue-side centerline endpoint. After every
route inside its assigned terminal's eroded Voronoi cell fails, the planner may
search a graph-routed displacement without the cell predicate. This exception
is accepted only when

```math
\|\mathbf x_{\mathrm{out}}-\mathbf x\|_2
\le r_{\mathrm{final}},
```

every route segment stays inside the anatomical route domain, and every route
segment clears every compact and generated capsule exactly. The target remains
assigned to the same nearest routed terminal, so capacity is not used to move
demand between beds. Because the Voronoi cell is only a sufficient proof of
cross-chunk separation, any use of this exception makes the independent full
cross-chunk capsule audit the decisive separation proof. Generated sibling or
ancestor lumen is not eligible for this exception.

The translated direct and route-graph paths are finite candidate families, so
their failure does not imply that no curved finite-radius path exists. For this
strict compact-lumen case only, the final constructive fallback uses a local
Cartesian lattice. Let $h_\Omega$ be the minimum route-domain voxel spacing,
$r_\ell$ the daughter radius, and $R_{\max}$ the hard endpoint-displacement
bound. The lattice spacing is

```math
h=\max\left(r_\ell,
\min\left(\frac{h_\Omega}{20},\frac{R_{\max}}{10}\right)\right).
```

The search box contains the origin, target, endpoint ball, and the largest
strict compact capsule containing the target. A deterministic breadth-first
search uses all 26 neighboring lattice offsets. Candidate points must lie in
the route domain and outside every radius-expanded capsule. The edge from the
true route origin to a seed uses the ordinary proved one-way initial-lumen exit
rule. Every subsequent edge disables both initial-exit and shared-junction
permissions, preventing re-entry or an invented anastomosis. Each accepted
edge is tested with the exact continuous segment-domain sampler and exact
segment-to-segment radius-sum clearance predicate.

Among every reachable lattice node satisfying

```math
\|\mathbf x_{\mathrm{out}}-\mathbf x\|_2\le R_{\max},
```

the implementation chooses minimum endpoint displacement, then deterministic
linear lattice index. The complete reconstructed polyline is audited again
against the original obstacle permissions and domain. This is a constructive
sufficient method: a returned path is physically admissible under the model,
but lattice or node-cap failure is not a mathematical proof that no continuous
path exists. Failure remains fail-closed.

When a direct child chord intersects a reserved finite-radius capsule, the
planner first tries its deterministic angular dogleg stencil. If that stencil
has no legal candidate, let the blocked chord be $[\mathbf a,\mathbf b]$ and
the first blocking centerline segment be $[\mathbf c,\mathbf d]$. Exact segment
distance supplies closest points $\mathbf p$ and $\mathbf q$. For
$\|\mathbf p-\mathbf q\|>0$, the additional candidate direction is

```math
\mathbf n=\frac{\mathbf p-\mathbf q}
{\|\mathbf p-\mathbf q\|},
```

and its waypoint is anchored at $\mathbf p$, not at an arbitrary chord
midpoint. Candidate magnitudes are searched deterministically. This is the
local steepest-clearance direction from the blocking capsule. It is only a
feasibility candidate: the unchanged domain, eroded-Voronoi, point-spacing,
and exact tube-clearance predicates decide acceptance.

### Recursive Spatial Partition

For a group $S$ with $n>2$, the implementation evaluates every coordinate
axis $k\in\{x,y,z\}$ and every balanced cut

```math
m\in
\left\{
\left\lfloor\frac{n}{2}\right\rfloor,
\left\lceil\frac{n}{2}\right\rceil
\right\}.
```

For each candidate, targets are sorted by $(x_{i,k},i)$ and split into
$C_1(k,m)$ and $C_2(k,m)$. The partition score is the within-child sum of
squared Euclidean errors:

```math
Q(k,m)=
\sum_{j=1}^{2}
\sum_{i\in C_j(k,m)}
\left\lVert\mathbf x_i-\bar{\mathbf x}_{C_j}\right\rVert_2^2,
```

where

```math
\bar{\mathbf x}_C=\frac{1}{|C|}\sum_{i\in C}\mathbf x_i.
```

The selected split minimizes $Q$. Numerical ties prefer the axis with greater
range, then $x$, $y$, $z$, then the smaller cut. This is a deterministic,
balanced, axis-aligned partition. It is not claimed to solve unrestricted
two-cluster optimization over all $2^n$ partitions.

For a fixed child group, its centroid is the unique least-squares minimizer:

```math
\bar{\mathbf x}_C=\mathop{\mathrm{arg\,min}}\limits_{\mathbf y}
\sum_{i\in C}\lVert\mathbf x_i-\mathbf y\rVert_2^2.
```

For $n=2$, each target becomes one child directly. Recursion ends at a
singleton. The result is a binary hierarchy with exactly $N_f$ demand leaves
and exact conservation of integer downstream demand at every branch.

### Constrained Junction Position

The child-group centroid is a proposed location, not an unconditional
branchpoint. Let $\mathbf p_0$ be the upstream point, let $\mathbf p_1$ and
$\mathbf p_2$ be the two child-group centroids, and let their corresponding
diameters be $d_0,d_1,d_2$. A junction candidate $\mathbf q$ must satisfy all
finite-radius and domain-routing constraints before it can be selected.

If the group centroid is not resolved, the code computes the weighted
Fermat-Weber point

```math
\mathbf q_W=
\mathop{\mathrm{arg\,min}}\limits_{\mathbf q}
\left[
d_0^2\lVert\mathbf q-\mathbf p_0\rVert_2+
d_1^2\lVert\mathbf q-\mathbf p_1\rVert_2+
d_2^2\lVert\mathbf q-\mathbf p_2\rVert_2
\right].
```

The weights are proportional to circular cross-sectional area, so this is the
fixed-diameter vessel-volume-per-length objective up to the common factor
$\pi/4$. A guarded Weiszfeld iteration solves it, including the subgradient
condition when the minimizer coincides with one of the three points.

The weighted point is still rejected if it violates geometry. The deterministic
fallback searches candidates around the group centroid and upstream point. A
candidate must be at least one parent diameter from the upstream point, form a
resolved three-segment junction, and place the new branchpoint outside every
already reserved finite-radius segment:

```math
\operatorname{dist}(\mathbf q,[\mathbf a_e,\mathbf b_e])
\ge \frac{d_0}{2}+r_e
\qquad\forall e\in E_{\mathrm{reserved}}.
```

Among feasible sampled candidates, the implementation first minimizes movement
from the demand centroid, then uses the diameter-squared length objective to
break a tie. This is a local constrained construction, not a claim of global
constructive constrained optimization.

### Finite-Radius Exclusion

For non-connected candidate and reserved segments $s_i,s_j$ with radii
$r_i,r_j$, the centerline requirement is

```math
\operatorname{dist}(s_i,s_j)\ge r_i+r_j.
```

The implementation uses exact finite-segment distance after an expanded-AABB
rejection test. Connected vessels intentionally meet at a junction and cannot
obey this inequality at their shared endpoint. For two rays separated by angle
$\theta$, the equal-arclength distance reaches the radius sum
$c=r_i+r_j$ at

```math
s^*=\frac{c}{2\sin(\theta/2)}.
```

Both connected segments must extend at least $s^*$. The portions beyond $s^*$
must pass the same exact segment-distance test. In addition, each distal
endpoint must clear the full opposite segment:

```math
\operatorname{dist}(\mathbf b_i,s_j)\ge c,
\qquad
\operatorname{dist}(\mathbf b_j,s_i)\ge c.
```

The endpoint condition prevents a second branchpoint from being placed inside
the finite-radius fusion region of the preceding junction.

If a demand quadrature point lies at a newly discovered branchpoint, it cannot
be represented by a zero-length edge or by a path that leaves and returns to
the same point. The code creates a one-way local outlet. From a deterministic
set of unit directions $\mathcal U$, it chooses

```math
\mathbf u^*=
\mathop{\mathrm{arg\,max}}\limits_{\mathbf u\in\mathcal U}
\min_k\left(1-\mathbf u\cdot\mathbf v_k\right),
```

where $\mathbf v_k$ point toward the remaining local demand. This maximizes the
minimum angular separation. The outlet is checked against the same domain and
radius-sum rules.

A singleton quadrature point can also lie inside a previously generated tube.
Forcing a second vessel endpoint through that exact coordinate would violate
the same radius-sum model. Because the quadrature point denotes the location of
a finite tissue sample rather than a measured capillary endpoint, the route
search may displace that endpoint using the deterministic subvoxel directions.
Any displaced terminal endpoint is bounded to less than half the minimum route
voxel spacing and reported in the run statistics; no demand leaf is deleted.

Finite-radius exclusion is constructive within each routed terminal's demand
chunk. Each chunk is also iterated against the complete compact scaffold until
its independent postcheck reports no compact collision. Streamed chunks are
rebuilt independently rather than jointly optimized, so the launcher then runs
exact full-export compact/scaffold and cross-chunk capsule audits. Any
radius-sum violation fails the run. Thus an accepted artifact has a geometric
audit proof, while joint cross-chunk route optimization remains an explicit
implementation limitation.

### Domain Fallback

Every proposed edge $[\mathbf p,\mathbf c_C]$ must remain in the supplied
route domain $\Omega$ along its full length. If the centroid edge is illegal or
degenerate, points in $C$ are ordered by distance to the centroid and the first
point $\mathbf x_i$ satisfying

```math
[\mathbf p,\mathbf x_i]\subseteq\Omega
```

is used. This is accurately reported as a centroid-nearest legal-target
fallback; it is not called a medoid.

If no target in $C$ is directly visible because the route mask is nonconvex,
the reference workflow uses the same complete 26-neighbor route graph retained
from growth. A* finds a minimum-cost in-domain graph path from a graph node
visible to $\mathbf p$ to one visible to the selected target. Euclidean edge
length is the reference cost and Euclidean distance is an admissible heuristic,
so the graph route is shortest for that discretization. Graph points become
degree-two waypoints carrying the same downstream demand count. When both
children share a graph-path prefix, that prefix is represented once as a common
trunk before the binary split. Both immediate sibling trunks are reserved
before either child subtree recurses. Later A* searches treat already reserved
graph nodes as forbidden, except for their current branch source, so a second
branch cannot silently merge into or exactly retrace an existing branch.
Before commitment, both daughter tails are also checked against the shared
incoming trunk, their sibling, and all previously committed chunk segments.

The graph search itself is finite-radius. For a candidate graph edge
$e=[\mathbf x_u,\mathbf x_v]$ with radius $r_e$ and every reserved capsule
$s_j=[\mathbf a_j,\mathbf b_j]$ with radius $r_j$, the edge is traversable only
when

```math
d_{\mathrm{seg}}(e,s_j)
=
\min_{\lambda,\mu\in[0,1]}
\left\|
(1-\lambda)\mathbf x_u+\lambda\mathbf x_v
-
\left((1-\mu)\mathbf a_j+\mu\mathbf b_j\right)
\right\|_2
\ge r_e+r_j.
```

The implementation solves this bounded segment-distance problem directly; it
does not infer clearance from graph-node occupancy. This matters when a graph
edge crosses a vessel even though neither endpoint lies inside its lumen. A*
therefore finds the shortest path over the subset of graph edges satisfying the
radius-sum inequality. The full polyline, including its off-graph connectors,
is audited again before commitment.

The terminal's finite-radius Voronoi-territory predicate is evaluated during
A* expansion as well as in the final audit. This does not change the admissible
geometry; it prevents an impossible local route from searching the entire organ
graph only to reject an out-of-territory path afterward.

A subdivision rooted inside the capsule union of its own parent lumen may leave
that connected local union once. This rule applies both at the compact routed
tip and at later branchpoints whose short upstream segments were generated
inside the same demand subtree. At each child's actual radius, a segment is
eligible for the exit prefix only if it lies on the route origin's unique
direct-upstream ancestor chain and its exact expanded capsule contains that
origin.

Let $A(v)$ be the segment indices on the direct ancestor path of route node
$v$, and let $r_c$ be the candidate daughter radius. The eligible set is

```math
E_v(r_c)=
\left\{
s\in A(v):
\operatorname{dist}(\mathbf x_v,s)<r_c+r_s
\right\}.
```

For a proposed edge $\mathbf e(t)$, each eligible capsule contributes an exact
parameter interval $I_s\subseteq[0,1]$. Only the connected union of intervals
beginning at $t=0$ is exempt. Once that union ends, all remaining geometry is
subject to ordinary radius-sum clearance. This makes the permission one-way:
exit followed by re-entry is rejected, as is backward entry into an ancestor
that did not contain the child's origin.

Tree-path length is not a containment test: at a bend, an adjacent upstream
capsule can contain the route origin even when the intervening centerline is
longer than the radius sum. Conversely, a nearby sibling or unrelated segment
is never eligible merely because its capsule contains the same coordinate. A
larger group radius does not give a smaller descendant permission to enter an
ancestor capsule that does not contain the descendant's origin. A graph source
is accepted only after the connected interval prefix has ended. A coordinate
match with an unrelated compact-tree endpoint is not a topological junction
and receives no shared-junction exemption; the reference model does not create
anastomosis implicitly.

The same connected-prefix test resolves a numerical waypoint inside a real
sibling branch. Suppose the opposite daughter is represented by polyline
$P=(\mathbf p_0,\ldots,\mathbf p_m)$ with
$\mathbf p_0=\mathbf x_v$. A short first waypoint edge may be shorter than the
angle-derived separation length even though the next edge continues the same
physical daughter. Testing only $[\mathbf p_0,\mathbf p_1]$ would confuse a
mesh vertex with a terminal vessel. The implementation therefore marks the
actual sibling polyline as one connected initial fusion set. Only sibling
capsules that contain $\mathbf x_v$ at the current daughter radius contribute
to the interval prefix. The candidate must leave their connected union, remain
outside it, and terminate outside it. Thus a continuation can resolve a short
waypoint, while a swallowed terminal or exit followed by re-entry still fails.

Every waypoint edge is also rechecked against the full route domain and
chunk-local finite-radius obstacles. The run reports graph-routed groups and
added waypoint segments. If no legal graph or subvoxel route exists,
subdivision fails closed.
The only endpoint movement is the bounded, explicitly counted local-outlet
construction described above; demand is never silently clipped or deleted.

### Diameter Law

For each generated node, let $N_v$ be its downstream demand-leaf count. Its
incoming distal diameter is

```math
d_v=d_tN_v^{1/\gamma}.
```

Thus asymmetric territory counts produce corresponding asymmetric diameters,
while supplied XCAT diameters remain immutable and are capacity-audited. The
post-plan tree recomputation uses the declared piecewise law, but reference
demand chunks remain below the proximal transition.

Demand-conditioned geometry does **not** use a prescribed L/D ratio or Murray
branch angle. Its locations come from the declared target quadrature and the
route-domain constraint. This removes random distal orientation and guarantees
that generated leaves represent the declared demand support, but it remains a
synthetic spatial hierarchy. It is not measured arteriolar anatomy and does not
model anastomoses, pruning/remodeling, joint cross-chunk route optimization, or
flow-driven adaptation.

## Symmetric Murray Fallback

The equations below apply only when `VTS_SUBDIVISION_MODE=symmetric_murray`.
They do not describe the demand-conditioned reference geometry.

## Binary Leaf Count

For full symmetric binary subdivision with $L$ levels, the number of leaf
terminals is:

```math
N_{\mathrm{leaves}} = 2^L
```

The level count is chosen from Murray capacity:

```math
L =
\left\lceil
\gamma\log_2\left(\frac{d_p}{d_t}\right)
\right\rceil
```

where:

- $d_p$ is the parent terminal diameter before subdivision,
- $d_t$ is the target terminal diameter,
- $\gamma$ is the distal Murray exponent.

## Diameter At Each Subdivision Level

For a recursive call with `levels_remaining = L_r`, the child diameter is:

```math
d_{\mathrm{child}}
=
d_t 2^{(L_r-1)/\gamma}
```

At the final level, $L_r=1$, so:

```math
d_{\mathrm{child}} = d_t
```

Why this equation is used: it gives each level the diameter that corresponds to
the number of downstream binary leaves under Murray law.

## Segment Length From L/D Ratio

Subdivision segment length is assigned from a length-to-diameter ratio:

```math
L_{\mathrm{seg}}
=
\rho_{LD} d_{\mathrm{child}}
```

where $\rho_{LD}$ is `ld_ratio`.

This is a configured geometric rule. It controls explicit small-vessel segment
length when the simulator is creating idealized binary terminal structure.
The right-leg workflow exposes it as `VTS_SUBDIVISION_LD_RATIO`; the default is
$12$. Changing it changes the spatial reach of a post-growth subtree, so it is
not a harmless export formatting option.

## Equal-Volume Subdivision Reach

For fast scaffold-plus-subdivision runs, `VTS_SUBDIVISION_LD_RATIO` may also be
set to `auto_equal_volume`. This does not fit the parameter to a run result.
It derives the L/D ratio from the same equal-volume radius used for coverage.

Let $`r_f`$ be the final-terminal supply radius and let
$`f_{\mathrm{sub}}`$ be the number of final leaves produced by one routed
terminal. The equivalent spherical territory radius represented by one routed
terminal is:

```math
r_p = r_f f_{\mathrm{sub}}^{1/3}.
```

The deepest Murray subdivision chain has length:

```math
L_{\mathrm{chain}}
=
\rho_{LD}
\sum_{k=0}^{L-1}
d_t 2^{k/\gamma}.
```

The equal-volume-reach choice sets $`L_{\mathrm{chain}}=r_p`$, giving:

```math
\rho_{LD}
=
\frac{
r_f f_{\mathrm{sub}}^{1/3}
}{
\sum_{k=0}^{L-1} d_t2^{k/\gamma}
}.
```

Why this equation is used: a fixed hidden L/D value can make a post-growth
subtree much smaller than the tissue territory implied by its final leaf count.
The automatic value scales the geometric reach of the idealized subtree to the
volume it is mathematically representing. This still remains an approximation:
it gives the subtree the right length scale, but the independent final-geometry
coverage audit must decide whether the exported tree actually fills the tissue
well enough.

## Symmetric Child Directions

Let $\mathbf{e}$ be the parent direction and let
$(\mathbf{u},\mathbf{v})$ be an orthonormal pair perpendicular to
$\mathbf{e}$. For random rotation angle $\phi$, define:

```math
\mathbf{p}_\perp
=
\cos\phi\,\mathbf{u}+\sin\phi\,\mathbf{v}
```

With half-angle $\theta$, the child directions are:

```math
\mathbf{e}_1
=
\frac{\mathbf{e}+\tan(\theta)\mathbf{p}_\perp}
{\left\lVert \mathbf{e}+\tan(\theta)\mathbf{p}_\perp \right\rVert_2}
```

```math
\mathbf{e}_2
=
\frac{\mathbf{e}-\tan(\theta)\mathbf{p}_\perp}
{\left\lVert \mathbf{e}-\tan(\theta)\mathbf{p}_\perp \right\rVert_2}
```

The new child endpoint is:

```math
\mathbf{x}_{\mathrm{child}}
=
\mathbf{x}_{\mathrm{parent}}
+L_{\mathrm{seg}}\mathbf{e}_i
```

If no explicit half-angle is supplied, $\theta$ comes from the Murray angle in
[murray-law-diameters.md](murray-law-diameters.md).

## Domain-Constrained Subdivision

Domain constraints are applied only when a domain is supplied and:

```math
d_{\mathrm{child}} < d_{\mathrm{clip}}
```

or when the configured threshold is nonpositive, meaning constrain every
subdivision diameter.

For direction $\mathbf e$ and nominal length $L$, define the maximum legal
prefix:

```math
\ell(\mathbf e)=
\sup\left\{
s\in[0,L]:
\mathbf x+t\mathbf e\in\Omega\quad\forall t\in[0,s]
\right\}.
```

The implementation locates the first mask exit at no more than one quarter
voxel spacing and bisects the boundary. It never accepts a segment that leaves
and re-enters the route.

The unconstrained parent axis and Murray half-angle are tried first. If one of
the two children cannot attain full nominal length, the code computes an inward
axis from the centroid of nearby legal route voxels. It then also tries the
normalized parent/inward bisector and the inward axis. For every candidate axis
it searches up to `clip_orientation_attempts` bifurcation-plane rotations and
selects lexicographically:

```math
\mathop{\mathrm{arg\,max}}\limits_a
\left(
\min(\ell_{1,a},\ell_{2,a}),
\ell_{1,a}+\ell_{2,a}
\right).
```

Thus an unconstrained full-length Murray bifurcation is always retained when it
fits. Steering is used only as a deterministic geometric boundary constraint;
if needed, the selected branches are shortened to their legal prefixes. The
run reports steered, shortened, and unplaceable counts separately.

At a constrained boundary, the unconstrained parent-child Murray angle is not
claimed: sibling symmetry about the selected axis is preserved, while the axis
may turn toward legal tissue. This is a max-min containment rule derived from
the supplied route mask, not a measured biological remodeling law. The final
geometry audit must still establish coverage.

## Post-Subdivision Murray Recompute

After subdivision, terminal counts are recomputed bottom-up:

```math
N_v =
\begin{cases}
1, & v \text{ is a leaf} \\
\sum_{c\in\mathrm{children}(v)} N_c, & \text{otherwise}
\end{cases}
```

Each segment ending at $v$ gets a Murray diameter:

```math
d_s = d(N_v)
```

For XCAT-labeled segments, terminal counts are audited against the supplied
diameter but the diameter itself remains:

```math
d_s = d_{\mathrm{XCAT}}.
```

For grown/subdivided segments:

```math
d_s = d(N_v)
```

The quota inequality gives a construction-radius invariant at every routed
tip:

```math
n_j\le q_j
\quad\Longrightarrow\quad
d(n_j)\le d_j.
```

For the reference piecewise Murray law, summing downstream reserved capacities
gives the same inequality on every grown ancestor. The implementation does not
rely on that derivation alone: it stores every compact diameter before
recomputation and requires, segment by segment,

```math
d_{s,\mathrm{post}}\le d_{s,\mathrm{construction}}+\epsilon_d,
\qquad s\notin S_{\mathrm{XCAT}}.
```

For supplied segments the condition is equality, not an ordering:

```math
d_{s,\mathrm{post}}=d_{s,\mathrm{construction}}=d_{s,\mathrm{input}},
\qquad s\in S_{\mathrm{XCAT}}.
```

Any increase rolls back all compact diameters, subtree counts, and the terminal
diameter, then fails the plan. Since centerlines are unchanged and every grown
capsule radius can only shrink, a compact clearance relation proved during
growth cannot be invalidated by final demand assignment. In particular, every
growth terminal is required at insertion time to end outside every existing
compact capsule. Later subdivision is not allowed to reinterpret a terminal
that was buried in the compact scaffold as a valid junction. Supplied XCAT
diameters remain immutable. In addition to the capacity audit, growth
snapshots the original fixed capsules and verifies that every later fixed
piece is a centerline- and length-preserving partition with the same
piecewise-constant diameter.

## L/D Safety Split

This is separate from the subdivision creation length above. The subdivision
creation length uses $\rho_{LD}$ to place new child endpoints. The split below
only discretizes an already-created segment into shorter collinear rows for a
bounded downstream element aspect ratio.

After Murray recompute, a segment with length $L$ and diameter $d$ is split if:

```math
\frac{L}{d} > R_{\max}
```

where $R_{\max}$ is `subdivision_max_ld_ratio`.

The number of equal pieces is:

```math
K =
\left\lceil
\frac{L/d}{R_{\max}}
\right\rceil
```

Each piece has length:

```math
L_k = \frac{L}{K}
```

and inherits the same diameter $d$.

The operation does **not** reduce hydraulic resistance. For constant radius,

```math
\sum_{k=1}^{K}\frac{8\mu(L/K)}{\pi r^4}
=\frac{8\mu L}{\pi r^4}.
```

It preserves the centerline, Murray diameter, connectivity, and total series
resistance. Therefore `subdivision_max_ld_ratio` is a numerical/export mesh
parameter; only the unsplit logical length set by $\rho_{LD}$ is a morphology
assumption.

## Streamed Subdivision

For very large runs, streamed subdivision computes a terminal plan and Murray
counts without keeping every generated segment in memory. Demand-conditioned
chunks are rebuilt deterministically from their stored target assignment;
symmetric chunks are rebuilt from their stable random seed. In both modes the
planning pass and writing pass must reproduce identical logical segment counts.

Demand-conditioned planning also stores the complete compact construction-
radius vector. Final Murray recomputation may shrink predicted compact radii,
but CSV replay deliberately continues to reserve the original construction
capsules. This has two consequences:

- the writing pass reconstructs the same logical routes and counters as the
  accepted plan;
- clearance is conservative for the final tree because every final predicted
  compact radius is no larger than the radius used for replay.

Fixed XCAT radii are required to match the stored vector exactly. They are not
re-interpolated after a topological split: doing so would change a supplied
obstacle after route planning and could select a different streamed geometry.

The exporter checks this radius ordering before writing generated chunks and
checks every terminal's generated logical-edge count before writing that
chunk. The global planned and written counts must also match exactly. A
different count is treated as a changed geometry contract and fails closed.

For symmetric mode, the same equations are used for:

- level count,
- child diameter,
- child directions,
- optional clipping,
- bottom-up terminal counts.

Generated chunks are rebuilt during CSV writing.

The subsequent independent CSV audit uses the unsplit compact topology audit
to map physical L/D rows back to their authoritative logical parent, length,
label, and diameter. It then contracts only the rows belonging to that logical
segment when evaluating connected-parent emergence. This is exact because the
union of the equal-radius capsules of a collinear partition equals the capsule
of the unsplit segment. It does not infer boundaries from coincidental
collinearity, merge a bifurcation, or grant permission to an unrelated compact
sibling. For a production-named arterial export the companion topology audit is
mandatory; missing logical-boundary metadata is an audit error.

## Collapsed Terminal Bed Audit

When explicit routed growth stops at a larger terminal diameter than the final
bed diameter, the terminal bed audit estimates how many smaller terminals could
be represented by an entry diameter:

```math
N_{\mathrm{est}}
=
\left\lceil
N(d_{\mathrm{entry}})
\right\rceil
```

using `murray_terminal_capacity` with the bed terminal diameter.

The code then uses:

```math
N_{\mathrm{bed}}
=
\max(N_{\mathrm{subtree}}, N_{\mathrm{est}}, 1)
```

For a terminal bed length $L_b$ and bed terminal diameter $d_b$, the single
terminal resistance is:

```math
R_{\mathrm{single}}
=
\frac{8\mu L_b}{\pi(d_b/2)^4}
```

The lumped parallel resistance is:

```math
R_{\mathrm{parallel}}
=
\frac{R_{\mathrm{single}}}{N_{\mathrm{bed}}}
```

Why this equation is used: unresolved terminal beds are treated as parallel
microvascular outlets, which is the resistance relationship for identical
parallel paths.
