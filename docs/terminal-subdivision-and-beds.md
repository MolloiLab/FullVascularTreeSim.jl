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

Each demand point is assigned by an exact Euclidean Voronoi rule:

```math
a(i)=\mathop{\mathrm{arg\,min}}\limits_{j}
\lVert \mathbf x_i-\mathbf t_j\rVert_2.
```

Ties are deterministic. The demand set owned by routed terminal $j$ is

```math
S_j=\{i:a(i)=j\},\qquad n_j=|S_j|.
```

Every routed terminal must receive at least one demand point; an empty group is
a hard error. The total demand is conserved exactly:

```math
\sum_{j=1}^{N_g}n_j=N_f.
```

The serious 20M model chooses $N_g=N_f/16$, so 16 is the **mean** group size.
It is not forced on every routed terminal. Spatially larger Voronoi territories
may receive more leaves and smaller territories fewer leaves.

### Recursive Spatial Partition

For a group $S$, choose the coordinate with greatest range:

```math
k^*=\mathop{\mathrm{arg\,max}}\limits_{k\in\{x,y,z\}}
\left(\max_{i\in S}x_{i,k}-\min_{i\in S}x_{i,k}\right).
```

Stable sorting on $k^*$ followed by a median split creates two groups whose
sizes differ by at most one. The endpoint representing child group $C$ is its
centroid:

```math
\mathbf c_C=\frac{1}{|C|}\sum_{i\in C}\mathbf x_i.
```

For the selected partition, this centroid is the unique least-squares
minimizer:

```math
\mathbf c_C=\mathop{\mathrm{arg\,min}}\limits_{\mathbf y}
\sum_{i\in C}\lVert\mathbf x_i-\mathbf y\rVert_2^2.
```

When the retained route graph is available, the centroid is accepted only if
its containing graph voxel has the same connected-component label as the
group's demand points. This prevents a mathematically legal straight edge from
placing a recursive branchpoint in a tiny graph-isolated boundary voxel from
which the remaining demand cannot be routed.

Recursion ends at a singleton, whose endpoint is the demand point itself.
This produces a binary tree with exactly $N_f$ demand leaves and conserves
equal-volume demand at every branch.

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

Every waypoint edge is rechecked against the full route domain. The run reports
graph-routed groups and added waypoint segments. If no graph path exists, or if
two child routes cannot form nondegenerate branches, subdivision fails closed
instead of clipping, moving, or deleting demand.

### Diameter Law

For each generated node, let $N_v$ be its downstream demand-leaf count. Its
incoming diameter is computed from the same distal/piecewise Murray capacity
law used by the routed tree:

```math
d_v=d(N_v).
```

Thus asymmetric territory counts produce corresponding asymmetric diameters,
while supplied XCAT diameters remain immutable and are capacity-audited.

Demand-conditioned geometry does **not** use a prescribed L/D ratio or Murray
branch angle. Its locations come from the declared target quadrature and the
route-domain constraint. This removes random distal orientation and guarantees
that generated leaves represent the declared demand support, but it remains a
synthetic spatial hierarchy. It is not measured arteriolar anatomy and does not
model anastomoses, pruning/remodeling, vessel-vessel exclusion, or flow-driven
adaptation.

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

For symmetric mode, the same equations are used for:

- level count,
- child diameter,
- child directions,
- optional clipping,
- bottom-up terminal counts.

Generated chunks are rebuilt during CSV writing.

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
