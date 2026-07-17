# Routing And Path Processing

This file documents the equations used to route new branches through the
allowed anatomical mask.

Relevant source:

- `src/graph_routing.jl`
- `src/growth_engine.jl`
- `src/growth_tree.jl`
- `src/domain_builder.jl`

## Route Graph Nodes

The route graph is built from sampled route-domain points:

```math
G = (V,E)
```

where each node $i\in V$ has a position:

```math
\mathbf{x}_i\in\Omega_{\mathrm{route}}
```

When the points are the complete voxel-center set and the configured reference
neighbor count is 26, edges use the local cubic first shell:

```math
\mathcal{N}_{26}(i,j,k)=
\{(i+a,j+b,k+c):a,b,c\in\{-1,0,1\},\ (a,b,c)\ne(0,0,0)\}.
```

Only foreground neighbors are retained. Interior voxels therefore have all 6
face, 12 edge, and 8 corner directions; boundary voxels have fewer rather than
being connected to more distant points merely to fill a quota. This avoids the
directional tie bias of choosing only 6 of the 8 equal-distance corners with
`k=24`, and replaces a generic nearest-neighbor build with an $O(26|V|)$ local
stencil. Non-lattice or non-reference point sets continue to use the exact
k-nearest search and in-domain line-segment check.

## Edge Domain Check

For candidate edge $(i,j)$, the code samples along the straight segment from
$\mathbf{x}_i$ to $\mathbf{x}_j$. With:

```math
D = \left\lVert \mathbf{x}_j-\mathbf{x}_i \right\rVert_2
```

and:

```math
\delta = \max\left(\frac{1}{2}\min(\Delta_x,\Delta_y,\Delta_z),10^{-6}\right)
```

the number of samples is:

```math
n = \max\left(1,\left\lceil \frac{D}{\delta} \right\rceil\right)
```

The interior samples are:

```math
\mathbf{x}(q)
=
(1-t_q)\mathbf{x}_i + t_q\mathbf{x}_j,\quad
t_q=\frac{q}{n}
```

for $q=1,\ldots,n-1$. The edge is accepted only if both endpoints and all
sampled interior points are inside the route domain.

Why this equation is used: it prevents a straight graph edge from cutting
through forbidden tissue between two valid nodes.

## Edge Cost

The base edge length is:

```math
\ell_{ij}
=
\left\lVert \mathbf{x}_j-\mathbf{x}_i \right\rVert_2
```

The edge midpoint is:

```math
\mathbf{m}_{ij}
=
\frac{1}{2}(\mathbf{x}_i+\mathbf{x}_j)
```

The graph edge cost is:

```math
c_{ij}
=
\ell_{ij}
C_{\mathrm{shell}}(\mathbf{m}_{ij})
```

where $C_{\mathrm{shell}}$ is the shell-balance multiplier documented in
[domain-and-sampling.md](domain-and-sampling.md). In code this is:

```math
c_{ij}
=
\ell_{ij}\,C_{\mathrm{shell}}(\mathbf{m}_{ij})
```

The multiplication form above is the implemented equation.

## Direction-Dependent Costs Are Disabled

A turn cost depends on the ordered state $(p,u)$, not only the current node
$u$. A node-only Dijkstra or A* label can therefore discard a more expensive
arrival at $u$ that has a cheaper continuation, violating optimal substructure.
The reference implementation requires `turn_penalty = 0.0` and throws on a
nonzero value. Re-enabling curvature cost requires a directed-edge state graph.

## Shortest Path Objective

Let $S$ be the finite set of legal anchor-to-graph connector candidates and
$G$ the finite set of legal graph-to-demand connector candidates. For
$s\in S$, $g\in G$, and graph path $P_{sg}$, the complete discrete routing
objective is

```math
C(s,P_{sg},g)
=
\|\mathbf x_{\mathrm{anchor}}-\mathbf x_s\|_2
+\sum_{(u,v)\in P_{sg}}c_{uv}
+\|\mathbf x_g-\mathbf x_{\mathrm{target}}\|_2.
```

Growth has one graph target, so its final connector term is zero. Demand
routing uses both connector terms. Multi-source/multi-goal A* initializes each
source label with its first connector cost and minimizes the terminal label
plus the goal connector cost. It therefore returns the global minimum over the
declared connector candidates instead of the first feasible pair in
distance-sorted enumeration order.

The Dijkstra step update is:

```math
D(v)=\min\left[D(v),D(u)+c_{uv}\right].
```

A* uses the same path cost plus Euclidean target heuristic:

```math
h(v)
=
\left\lVert \mathbf{x}_v-\mathbf{x}_{\mathrm{target}} \right\rVert_2
```

The heap priority is:

```math
f(v) = D(v)+h(v)
```

Why this equation is used: the complete connector-plus-graph route remains a
shortest feasible route over the finite numerical candidate sets, with
optional shell-position terms.

Because $C_{\mathrm{shell}}\ge 1$, the Euclidean heuristic is consistent by the
triangle inequality. The indexed A* heap and persistent exact blocked-edge
cache are derived in [exact-routing-performance.md](exact-routing-performance.md).
Those mechanisms change search work, not the route objective or finite-radius
admissibility predicate.

## Path Subsampling

If a raw route has more than `max_path_nodes`, the code keeps approximately
evenly spaced indices:

```math
i_k =
\mathrm{round}
\left(
1 + (k-1)\frac{n-1}{m-1}
\right)
```

where $n$ is raw path length and $m$ is `max_path_nodes`.

This reduces branch polyline complexity while preserving endpoints.

## Laplacian Smoothing

For each interior path point, a smoothing pass proposes:

```math
\mathbf{p}'_i =
0.25\mathbf{p}_{i-1}
+0.5\mathbf{p}_i
+0.25\mathbf{p}_{i+1}
```

The point is replaced only if $\mathbf{p}'_i$ stays inside the domain.

Why this equation is used: it damps grid-scale jaggedness without allowing the
route to leave the legal anatomical mask.

## Post-Growth Domain Contract

The reference workflow does not project accepted geometry after optimization.
Every proposed edge is sampled along its full length before commit. At the end
of growth, `assert_growth_domain!` repeats the full-edge check and fails if any
predicted edge is outside the route, except for one bounded entry edge from a
supplied XCAT attachment.

The legacy right-leg workflow can still run a post-growth projection when
`VTS_ALLOW_POSTHOC_ROUTE_REPAIR=true`, but this is an experimental compatibility
mode and is off in the serious launcher. Its old projection was:

For a point $\mathbf{p}$ with nearest voxel index $(i_0,j_0,k_0)$, define the
bounded search set:

```math
\mathcal{C}_R(\mathbf{p}) =
\left\{
\mathbf{x}_{ijk} :
M_{ijk}=1,\,
\max(|i-i_0|, |j-j_0|, |k-k_0|)\le R
\right\},
```

where $R$ is `VTS_ROUTE_REPAIR_RADIUS_VOXELS`, $M$ is the route mask, and
$\mathbf{x}_{ijk}$ is the center of voxel $(i,j,k)$:

```math
\mathbf{x}_{ijk}
=
\mathbf{o}
+
\left(i-\frac{1}{2},\,j-\frac{1}{2},\,k-\frac{1}{2}\right)
\odot \Delta .
```

If $\mathcal{C}_R(\mathbf{p})$ is nonempty, the repaired point is:

```math
\Pi_R(\mathbf{p})
=
\mathop{\mathrm{arg\,min}}\limits_{\mathbf{x}\in\mathcal{C}_R(\mathbf{p})}
\lVert \mathbf{x}-\mathbf{p}\rVert_2.
```

For an off-mask grown segment midpoint

```math
\mathbf{m} = \frac{\mathbf{a}+\mathbf{b}}{2},
```

the segment is split at $\Pi_R(\mathbf{m})$ when a legal projection exists.
The pass is repeated at most `VTS_ROUTE_REPAIR_PASSES` times, and the workflow
reports repaired count, skipped count, and maximum shift.

Because that operation changes geometry without rerunning the route objective,
its output cannot be called the reference prediction. Serious runs must report
zero post-hoc repairs.

## Catmull-Rom Interpolation

For four control points
$(\mathbf{p}_0,\mathbf{p}_1,\mathbf{p}_2,\mathbf{p}_3)$ and parameter
$t\in[0,1]$, the code uses:

```math
\mathbf{C}(t)
=
\frac{1}{2}
\left[
2\mathbf{p}_1
+(-\mathbf{p}_0+\mathbf{p}_2)t
+(2\mathbf{p}_0-5\mathbf{p}_1+4\mathbf{p}_2-\mathbf{p}_3)t^2
+(-\mathbf{p}_0+3\mathbf{p}_1-3\mathbf{p}_2+\mathbf{p}_3)t^3
\right]
```

The resampled path is accepted only if its edges stay inside the route domain.

## Tortuosity Guard

For a candidate routed branch from anchor $\mathbf{a}$ to terminal endpoint
$\mathbf{b}$, route tortuosity is:

```math
\tau
=
\frac{L_{\mathrm{path}}}
{\left\lVert \mathbf{b}-\mathbf{a} \right\rVert_2}
```

If the chord length is numerically zero, $\tau$ is set to one.

The route is rejected when:

```math
\tau > \tau_{\max}
```

where $\tau_{\max}$ is `max_route_tortuosity` if finite.

## Branch Length Guard

A route is rejected if:

```math
L_{\mathrm{path}} > L_{\max}
```

where $L_{\max}$ is `max_branch_length_cm` if finite.

## Terminal Snap

If enabled, the routed terminal can be snapped from its final graph point
$\mathbf{g}$ to target $\mathbf{p}$ when:

```math
\left\lVert \mathbf{p}-\mathbf{g} \right\rVert_2
\le
r_{\mathrm{snap}}
```

and the segment $[\mathbf{g},\mathbf{p}]$ stays in the route domain.

Why this equation is used: it lets the terminal hit the selected target exactly
when doing so is a short legal extension.
