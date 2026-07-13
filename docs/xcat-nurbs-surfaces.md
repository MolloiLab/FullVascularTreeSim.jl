# XCAT NURBS Surface Equations

This file documents how XCAT `.nrb` surfaces are parsed, evaluated, and reduced
to centerlines inside `VascularTreeSim.jl`.

Relevant source:

- `src/nrb_parser.jl`
- `src/centerline.jl`
- `src/domain_builder.jl`

## Grouped Header Fields

Grouped XCAT NRB objects are read as:

```text
object_name
object_code[,subcode]
patch_scale[,patch_scale]
M :M
N :N
```

The object code is stored as an integer vector:

```math
\mathbf{c} = (c_1,\ldots,c_k) \in \mathbb{Z}^k
```

The patch scale metadata is stored as one positive value duplicated into two
components, or two explicit positive values:

```math
\mathbf{s} =
\begin{cases}
(s_1,s_1), & \text{one value supplied},\\
(s_1,s_2), & \text{two values supplied}.
\end{cases}
```

with:

```math
s_i > 0.
```

These are input metadata. The geometric surface is evaluated from the supplied
control points and knot vectors, not from a fitted or inferred transform.

## B-Spline Basis

For knot vector $U=(U_1,\ldots,U_m)$ and degree $p$, the degree-zero basis is:

```math
B_{i,0}(u) =
\begin{cases}
1, & U_i \le u < U_{i+1},\\
0, & \text{otherwise}.
\end{cases}
```

At the right boundary, the final basis includes $u=U_m$ so the surface reaches
the final control edge.

For $p>0$, the Cox-de Boor recursion is:

```math
B_{i,p}(u)
=
\frac{u-U_i}{U_{i+p}-U_i}B_{i,p-1}(u)
+
\frac{U_{i+p+1}-u}{U_{i+p+1}-U_{i+1}}B_{i+1,p-1}(u)
```

Terms with zero denominator are omitted. This is implemented by `_xcat_basis`.

## Tensor-Product Surface

Given control points $\mathbf{P}_{j,i}\in\mathbb{R}^3$, the evaluated surface is:

```math
\mathbf{S}(u,v)
=
\sum_{j=1}^{n_v}
\sum_{i=1}^{n_u}
B^v_{j,p_v}(v)
B^u_{i,p_u}(u)
\mathbf{P}_{j,i}
```

for:

```math
0 \le u \le 1,\qquad 0 \le v \le 1.
```

The degrees are derived from knot count and control-point count:

```math
p_u = |U| - n_u - 1
```

```math
p_v = |V| - n_v - 1.
```

This is the non-rational tensor-product B-spline evaluator used by
`xcat_surface_point`.

## Rational-Weight Boundary

A fully rational NURBS surface with per-control-point weights $w_{j,i}$ would be:

```math
\mathbf{S}_{\mathrm{rat}}(u,v)
=
\frac{
\sum_{j=1}^{n_v}\sum_{i=1}^{n_u}
w_{j,i}B^v_{j,p_v}(v)B^u_{i,p_u}(u)\mathbf{P}_{j,i}
}{
\sum_{j=1}^{n_v}\sum_{i=1}^{n_u}
w_{j,i}B^v_{j,p_v}(v)B^u_{i,p_u}(u)
}.
```

The current grouped XCAT stream does not provide per-control-point weights to
this parser. The `patch_scale` line is preserved as metadata, but it is not
mathematically equivalent to the weight matrix above. If a future input format
does provide rational weights, the evaluator should implement the rational
formula explicitly rather than silently approximating it.

## Surface Normals

For signed-distance and shell routing, normals are derived from local
parametric differentials:

```math
\mathbf{n}(u,v)
=
\frac{
\partial_u\mathbf{S}(u,v)\times\partial_v\mathbf{S}(u,v)
}{
\left\lVert
\partial_u\mathbf{S}(u,v)\times\partial_v\mathbf{S}(u,v)
\right\rVert_2
}.
```

The code estimates the two partial directions with finite differences. If the
cross product is degenerate, it searches nearby stencils on the same surface.
If no finite unit normal exists, the parser/evaluator path fails instead of
substituting an arbitrary global direction.

## Centerline And Radius From Vessel Surfaces

For a vessel-like tube surface, exactly one parameter direction should be
periodic around the circumference. The code computes mean closure distances:

```math
\delta_u =
\frac{1}{n_v}
\sum_{j=1}^{n_v}
\left\lVert
\mathbf{P}_{j,1}-\mathbf{P}_{j,n_u}
\right\rVert_2
```

```math
\delta_v =
\frac{1}{n_u}
\sum_{i=1}^{n_u}
\left\lVert
\mathbf{P}_{1,i}-\mathbf{P}_{n_v,i}
\right\rVert_2.
```

It also computes a scale from adjacent control-net spacing:

```math
h =
\max(\bar{h}_u,\bar{h}_v)
```

and a numerical closure tolerance:

```math
\epsilon_{\mathrm{axis}} =
\max
\left(
\epsilon_{\mathrm{axis,abs}},
\epsilon_{\mathrm{axis,rel}}h
\right).
```

The unique closed direction must satisfy:

```math
\delta_u \le \epsilon_{\mathrm{axis}},
\quad
\delta_v > \epsilon_{\mathrm{axis}}
```

or:

```math
\delta_v \le \epsilon_{\mathrm{axis}},
\quad
\delta_u > \epsilon_{\mathrm{axis}}.
```

If neither or both directions are closed, centerline extraction fails because
the surface is not a unique tube parameterization. In the current
implementation the default tolerances are
$\epsilon_{\mathrm{axis,abs}}=10^{-9}$ and
$\epsilon_{\mathrm{axis,rel}}=10^{-5}$.

A circumferential ring with samples $\mathbf{q}_{k,\ell}$ is reduced to an
area centroid and area-equivalent radius. First define the boundary mean:

```math
\bar{\mathbf{q}}_k =
\frac{1}{m}
\sum_{\ell=1}^{m}\mathbf{q}_{k,\ell}
```

and triangle vector areas around that reference point:

```math
\mathbf{a}_{k,\ell}
=
\frac{1}{2}
\left(\mathbf{q}_{k,\ell}-\bar{\mathbf{q}}_k\right)
\times
\left(\mathbf{q}_{k,\ell+1}-\bar{\mathbf{q}}_k\right).
```

The enclosed polygon area is:

```math
A_k =
\left\lVert
\sum_{\ell=1}^{m}\mathbf{a}_{k,\ell}
\right\rVert_2.
```

For $A_k>0$, define the ring normal:

```math
\hat{\mathbf{n}}_k =
\frac{\sum_{\ell=1}^{m}\mathbf{a}_{k,\ell}}{A_k}
```

and signed triangle weights:

```math
w_{k,\ell} =
\mathbf{a}_{k,\ell}\cdot\hat{\mathbf{n}}_k.
```

The centerline point is the polygon area centroid:

```math
\mathbf{c}_k =
\frac{
\sum_{\ell=1}^{m}
w_{k,\ell}
\left(
\bar{\mathbf{q}}_k+\mathbf{q}_{k,\ell}+\mathbf{q}_{k,\ell+1}
\right)/3
}{
\sum_{\ell=1}^{m}w_{k,\ell}
}.
```

The stored radius is the radius of a circle with the same enclosed area:

```math
r_k =
\sqrt{\frac{A_k}{\pi}}.
```

Why this equation is used: for a circular ring it returns the true lumen
radius. For a mildly non-circular ring it preserves lumen cross-sectional area,
which is the geometric quantity behind blood volume and equivalent circular
diameter. A mean boundary distance depends on parameter-sample density and does
not preserve area for elliptical or irregular rings.

Endpoint rings are trimmed only when their radius is numerically degenerate.
The threshold is:

```math
\epsilon_r =
\max
\left(
\epsilon_{\mathrm{abs}},
\epsilon_{\mathrm{rel}}\mathrm{median}\{r_i:r_i>0\}
\right).
```

The retained centerline interval is:

```math
k_{\min} =
\min\{k:r_k>\epsilon_r\}
```

```math
k_{\max} =
\max\{k:r_k>\epsilon_r\}.
```

Rings $k<k_{\min}$ and $k>k_{\max}$ are removed. Positive tapering rings inside
the interval are preserved even if they are much smaller than the median radius.

Why this equation is used: XCAT tube patches often include collapsed endpoint
caps with zero radius. Those are geometric closure artifacts, not lumen
centerline samples. A fractional-median cutoff would remove real tapering
geometry from fixed input vessels, so the current rule removes only numerical
degeneracy. The default tolerances are $\epsilon_{\mathrm{abs}}=10^{-9}$ and
$\epsilon_{\mathrm{rel}}=10^{-6}$ in the same coordinate units as the XCAT
surface.

## Centerline Tree Connections

When multiple XCAT tube patches form one named fixed-vessel tree, the child
patch is attached to the sampled parent centerline at the nearest sampled pair:

```math
(i^{*},j^{*}) =
\mathop{\mathrm{arg\,min}}\limits_{i,j}
\left\lVert
\mathbf{c}^{(p)}_i-\mathbf{c}^{(q)}_j
\right\rVert_2.
```

The initial connection gap is:

```math
g =
\left\lVert
\mathbf{c}^{(p)}_{i^{*}}-\mathbf{c}^{(q)}_{j^{*}}
\right\rVert_2.
```

For contiguous patches, the nearest sampled point can occasionally be
numerically indistinguishable from the parent endpoint. The code may snap the
parent attachment to the final parent sample only under a scale-aware numerical
tie condition. Define the remaining parent tail length:

```math
L_{\mathrm{tail}} =
\sum_{i=i^{*}}^{n_p-1}
\left\lVert
\mathbf{c}^{(p)}_{i+1}-\mathbf{c}^{(p)}_i
\right\rVert_2,
```

the best endpoint-to-child gap:

```math
g_{\mathrm{end}} =
\min_j
\left\lVert
\mathbf{c}^{(p)}_{n_p}-\mathbf{c}^{(q)}_j
\right\rVert_2,
```

and the tolerance:

```math
\epsilon_{\mathrm{snap}} =
\max
\left(
\epsilon_{\mathrm{snap,abs}},
\epsilon_{\mathrm{snap,rel}}
\max(g,g_{\mathrm{end}},h_p,h_q,1)
\right),
```

where $h_p$ and $h_q$ are median nonzero centerline sample spacings. Endpoint
snapping is allowed only if:

```math
L_{\mathrm{tail}} \le \epsilon_{\mathrm{snap}}
\quad\text{and}\quad
g_{\mathrm{end}} \le g+\epsilon_{\mathrm{snap}}.
```

Why this equation is used: it treats endpoint snapping as a numerical
tie-break for duplicated or roundoff-level endpoint samples. It no longer
contains a millimeter-scale gap allowance that could move a fixed anatomical
connection away from the nearest supplied geometry.
