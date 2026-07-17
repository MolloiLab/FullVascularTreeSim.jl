# Capacitated Demand Assignment

This note documents the final-demand allocation used by demand-conditioned
terminal subdivision. It explains the mathematical problem, the implemented
algorithm, the construction-radius proof, and the remaining geometric
approximation.

Relevant source:

- `src/spatial_grid.jl`
- `src/flow_export.jl`
- `examples/right_leg_xcat_50um_gpu.jl`

## Why Uncapacitated Voronoi Ownership Was Invalid

Let routed terminal $j$ have construction diameter $d_j$ and let $d_f$ be the
final leaf diameter. Its inverse-Murray capacity is

```math
q_j=
\left\lfloor
N(d_j;d_f,\gamma_d,\gamma_p,d_*)+\epsilon_N
\right\rfloor .
```

An ordinary nearest-site assignment minimizes distance independently for every
demand point, but it does not constrain the resulting group size $n_j$. Thus it
can produce

```math
n_j>q_j
\quad\Longrightarrow\quad
d(n_j)>d_j.
```

The centerline was constructed and clearance-tested at radius $d_j/2$, so
increasing it afterward invalidates the construction geometry. This is exactly
what happened in v52: the planning diameter reserved 16 leaves per tip, while
nearest-site groups ranged as high as 50.

## Feasibility Conditions

For $N_f$ final demand points and $N_g$ routed terminals, allocation is
possible only if

```math
N_f\ge N_g
```

and

```math
\sum_{j=1}^{N_g}q_j\ge N_f.
```

The first inequality permits at least one leaf at every retained routed tip.
The second provides enough diameter capacity for every declared demand. Both
are checked before distal geometry is built. The final assignment must satisfy

```math
1\le n_j\le q_j,
\qquad
\sum_{j=1}^{N_g}n_j=N_f.
```

No terminal demand is dropped, duplicated, or converted into a fractional
load.

## Euclidean Deferred Acceptance

Each demand point $i$ ranks terminals by

```math
\left(
\lVert\mathbf x_i-\mathbf t_j\rVert_2^2,
j
\right),
```

in lexicographic ascending order. Each terminal ranks demand points by

```math
\left(
\lVert\mathbf x_i-\mathbf t_j\rVert_2^2,
i
\right),
```

and can retain at most $q_j$ points. Squared distance is used because it has the
same ordering as distance and avoids unnecessary square roots.

The target-proposing algorithm is:

1. Every unassigned target proposes to its nearest untried terminal.
2. A terminal with free quota accepts the proposal.
3. A full terminal keeps the closer of the new target and its currently
   farthest accepted target; deterministic index order breaks exact ties.
4. A rejected or displaced target proposes to its next choice.
5. The process stops when every target is assigned.

This is many-to-one deferred acceptance with terminal quotas. It is a
deterministic spatial allocation objective. It is not asserted to be a
developmental angiogenesis mechanism or a minimum-total-distance transport
solution.

## Exact Preference Neighborhoods

Storing all $N_fN_g$ distances is infeasible. The implementation begins with
the exact $k$ nearest terminals for every target. A cell grid expands around a
query point until the current kth squared distance $D_k^2$ obeys

```math
D_k^2 < D_{\mathrm{unvisited,min}}^2,
```

where the right side is a geometric lower bound for every unvisited cell. The
strict inequality preserves deterministic ordering when distances tie.

Each query keeps its current $k$ best candidates in a deterministic
worst-first binary heap. Candidate processing is $O(m\log k)$ for $m$ visited
sites, followed by one $O(k\log k)$ output sort. This replaces the earlier
sorted-array insertion cost, which could become quadratic in $k$ for deep
preference chains without changing any selected neighbor or tie rule.

Every target begins with a small exact $k$-nearest list. If a rejected target
exhausts that list, only that target doubles its exact preference depth and
continues proposing; accepted targets and terminal holdings are retained.
When all targets are assigned, each target's accepted owner lies in its own
exact stored list. Every site omitted from that target's list is farther than
its owner. Therefore an omitted site cannot form a blocking pair, and the
incremental finite-list result is the same target-optimal stable matching that
complete Euclidean preference lists would produce.

This incremental form is required for scale. A bounded 131,712-demand
confirmation had one displaced proposal chain reach all 7,748 terminals even
though most targets stayed local. Materializing all 7,748 preferences for
every target was valid but would make the 20-million-demand problem dense.
The implementation now stores the common initial matrix once and allocates a
longer list only for targets that actually exhaust it.

The implementation reports the final $k$ and proposal count. This makes an
unexpectedly difficult allocation visible rather than hiding it as runtime
noise.

## Construction-Radius Invariant

At every routed tip,

```math
n_j\le q_j
\quad\Longrightarrow\quad
d(n_j)\le d_j
```

because the Murray diameter function is monotone and $q_j$ is its floored
inverse capacity.

For a homogeneous routed terminal diameter, summing terminal quotas downstream
gives the same inequality at every grown ancestor under the configured
piecewise Murray law. The code additionally checks the stronger numerical
condition directly for every grown compact segment:

```math
d_{s,\mathrm{post}}
\le
d_{s,\mathrm{construction}}+\epsilon_d.
```

If any compact diameter increases, the planner restores all prior diameters,
subtree counts, and the previous terminal diameter, then throws an error.
Supplied XCAT diameters are never modified and remain subject to their separate
fixed-capacity audit.

Since compact centerlines do not move and every predicted compact radius can
only decrease, a capsule-clearance inequality established during construction
cannot become false during demand recomputation.

## Territorial Projection

Independent streamed terminal chunks are separated using finite-radius
ordinary Voronoi interiors. The generic allocator can represent a capacity
assignment outside ordinary nearest ownership, but the reference right-leg
pipeline now rejects any such reassignment. A nearest-owned point is moved only
when needed by minimum Euclidean distance into the erosion of its cell by the
final vessel radius.

The projection is a strictly convex quadratic program over closed halfspaces.
In three dimensions, the KKT normal at the optimum is generated by at most
three independent active planes. The solver therefore adds the globally most
violated plane to a working set and exactly re-solves all one-, two-, and
three-plane KKT candidates in that set. Once the working-set optimum satisfies
every halfspace, it is also the global minimum-displacement projection for the
full cell.

This fixed-dimensional active-set method replaces cyclic Dykstra projection.
In v54, a quota-reassigned point produced 7,742 candidate halfspaces; Dykstra
performed 16,384 full cycles yet retained a 0.0734um violation. Iterating
longer was neither scalable nor a defensible numerical fix. The active-set
method scans all planes only to find a violated constraint and solves the
small KKT system algebraically.

Constraint feasibility is required to 0.01nm, $8\times10^5$ times smaller than
an 8um vessel diameter. The halfspaces are eroded by an additional numerical
guard, so a result at the feasibility tolerance still satisfies the
independently evaluated finite-radius clearance predicate.

This gives a clear safety property: separately planned chunks remain in
disjoint territorial interiors. The run reports

- number of nearest-owner reassignments;
- number of projected outlets;
- maximum assignment distance;
- maximum projection distance;
- final coverage against the original, unprojected quadrature.

A reference plan additionally requires zero nearest-owner reassignments and a
maximum projection no larger than the final equal-volume supply radius. The
final coverage and cross-chunk clearance audits remain hard launch gates.

## Reference Density And Construction Reserve

The current 8um launcher deliberately separates spatial resolution from
construction capacity:

```math
N_{g,\mathrm{cap}}=\left\lceil\frac{N_f}{17}\right\rceil,
\qquad
q_{\mathrm{reserve}}=66,
\qquad
d_{\mathrm{construction}}=8\sqrt[3]{66}\ \mathrm{um}
=32.32992016497752\ \mathrm{um}.
```

For 20 million final demands, spatial density remains

```math
N_{g,\mathrm{cap}}=\left\lceil\frac{20{,}000{,}000}{17}\right\rceil
=1{,}176{,}471
```

while each routed tip is clearance-tested with capacity for 66 leaves. The
reserve is the converged bounded fixed point: q=64 was invalidated by a
corrected run whose maximum ordinary nearest-Voronoi load was 66, while the
q=66 reconstruction produced maximum load 60. It is a deterministic numerical
envelope for the declared configuration, not biological demand. The reference
plan forbids nearest-owner reassignment, computes routed p95 from the requested
$N_{g,\mathrm{cap}}$ rather than the unused reserve or a smaller saturated
realization, and shrinks predicted diameters to actual downstream counts after
allocation. It is accepted only if all routed, final-coverage, topology,
domain, and finite-radius clearance gates pass.
