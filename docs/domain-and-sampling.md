# Domain And Sampling Equations

The domain equations define where growth and routing are allowed, how target
points are sampled, and how the simulator computes a target coverage scale.

Relevant source:

- `src/domain_builder.jl`
- `examples/right_leg_xcat_50um_gpu.jl`

## Voxel Membership

Given point $\mathbf{x}=(x,y,z)$, origin $\mathbf{o}$, and spacing
$\Delta=(\Delta_x,\Delta_y,\Delta_z)$, the voxel index is:

```math
i = \left\lfloor \frac{x-o_x}{\Delta_x} \right\rfloor + 1
```

```math
j = \left\lfloor \frac{y-o_y}{\Delta_y} \right\rfloor + 1
```

```math
k = \left\lfloor \frac{z-o_z}{\Delta_z} \right\rfloor + 1
```

The point is inside the domain if the index is inside array bounds and the mask
is foreground:

```math
\mathbf{x}\in\Omega
\iff
1 \le i \le n_x,\quad
1 \le j \le n_y,\quad
1 \le k \le n_z,\quad
M[i,j,k]=1
```

This equation appears in `point_in_domain` and `_point_in_domain`.

## Voxel Centers

The voxel center coordinate is:

```math
\mathbf{x}_{ijk}
= \mathbf{o}
+ \left(i-\frac{1}{2},j-\frac{1}{2},k-\frac{1}{2}\right)
\odot \Delta
```

Coverage targets and route graph nodes are usually sampled from these centers
or from deterministic offsets inside foreground voxels.

## Domain Volume

The simulator computes the target tissue volume as:

```math
V_{\Omega}
= N_{\mathrm{vox}}\Delta_x\Delta_y\Delta_z
```

where:

```math
N_{\mathrm{vox}} =
\sum_{i,j,k} \mathbf{1}\{M[i,j,k]=1\}
```

This is implemented by `domain_volume_cm3`.

## Density-Matched Validation ROI

`VTS_TARGET_ROI_BOUNDS_CM=xmin,xmax,ymin,ymax,zmin,zmax` intersects the target
mask with an axis-aligned box while leaving the complete route domain and fixed
arterial scaffold unchanged. It is a validation control, not a production
anatomy transform.

For a full model with target volume $V_f$ and terminal count $N_f$, a bounded
validation with ROI volume $V_r$ preserves the same terminal number density
when

```math
N_r = N_f\frac{V_r}{V_f}.
```

Then the equal-volume radius is unchanged:

```math
\left(\frac{3V_r}{4\pi N_r}\right)^{1/3}
=
\left(\frac{3V_f}{4\pi N_f}\right)^{1/3}.
```

This matters for terminal subdivision. Reducing terminal count over the entire
leg increases the derived branch reach as $N^{-1/3}$ and creates a physically
different model with artificial boundary clipping. A density-matched ROI keeps
the production Murray diameters, branch lengths, clipping scale, and p95 design
scale while making end-to-end validation small enough to run before launch.

## Equivalent Spherical Supply Radius

For a target volume $V$ and terminal count $N$, the model can compute the
radius of a sphere whose volume is one terminal's share of the domain:

```math
r_{\mathrm{supply}}
=
\left(
\frac{3V}{4\pi N}
\right)^{1/3}
```

This is implemented by `equivalent_sphere_supply_radius_cm`. The radius is a
coverage scale, not a vessel diameter. It is used for same-batch frontier
separation in the reference model.

An equal-volume sphere does not tile three-dimensional tissue, so its radius is
not automatically the p95 nearest-center distance of an intermediate scaffold.
The serious demand-conditioned workflow uses the exact centered-cube p95 as
that intermediate gate. For a unit cube and
$q\in[1/2,1/\sqrt2]$, the radius-$q$ sphere crosses six faces but not an edge,
so its volume inside the cube is

```math
F(q)=\frac{4\pi q^3}{3}
-6\pi h^2\left(q-\frac{h}{3}\right),
\qquad h=q-\frac12.
```

Solving $F(q)=0.95$ gives

```math
q_{0.95}=0.6903584413.
```

For target volume $V$ and $N_g$ routed beds,

```math
r_{g,95}=q_{0.95}\left(\frac{V}{N_g}\right)^{1/3}.
```

This is an analytic numerical-geometry benchmark, not a fitted physiological
tolerance. The final streamed geometry is still audited against the stricter
declared equal-sphere threshold.

## Deterministic Foreground Sampling

For deterministic sampling with $n$ requested samples and $m$ foreground
voxels, the code selects evenly spaced foreground indices when $n \le m$:

```math
\mathrm{pos}(r)
=
\left\lfloor
\frac{(r-\frac{1}{2})m}{n}
\right\rfloor + 1
```

for row $r=1,\ldots,n$.

The same systematic equation is used when $n>m$. It assigns each foreground
voxel either $\lfloor n/m\rfloor$ or $\lceil n/m\rceil$ samples, with the
remainder distributed across the full ordered mask. Repeated samples use
low-discrepancy offsets. The former modulo cycle placed all remainder samples
in a linear-index prefix and was not uniform in space.

## Radical-Inverse Offsets

The deterministic repeated-sample offsets are Halton-style radical inverses in
bases 2, 3, and 5:

```math
\phi_b(q) =
\sum_{\ell=0}^{L} a_\ell b^{-(\ell+1)}
```

where:

```math
q = \sum_{\ell=0}^{L} a_\ell b^\ell
```

For one sample in a voxel, the point is its center. For two samples, the code
uses a symmetric body-diagonal pair

```math
\boldsymbol\eta_{1,2}
=
\left(\frac12,\frac12,\frac12\right)
\mp
\frac16\mathbf s,
\qquad
\mathbf s\in
\{(1,1,1),(1,1,-1),(1,-1,1),(-1,1,1)\},
```

with the diagonal selected deterministically from voxel index. The factor
$1/6$ minimizes the worst squared distance from the two symmetric points to
the cube's unmatched corners:

```math
\frac34-a+3a^2,
\qquad
\frac{d}{da}\left(\frac34-a+3a^2\right)=0
\Rightarrow a=\frac16.
```

For multiplicity above two, the sampled point inside voxel $(i,j,k)$ uses the
radical-inverse offsets:

```math
x = o_x + (i-1+\phi_2(r))\Delta_x
```

```math
y = o_y + (j-1+\phi_3(r))\Delta_y
```

```math
z = o_z + (k-1+\phi_5(r))\Delta_z
```

This gives deterministic coverage points without random Monte Carlo noise. The
code still supports explicit random sampling for stochastic runs.

## Signed Shell Distances

For shell-aware routing, the code queries signed distances to the outer surface
and nearest cavity surface:

```math
s_{\mathrm{outer}}(\mathbf{x})
```

```math
s_{\mathrm{cavity}}(\mathbf{x})
```

The sign convention in `shell_midwall_cost` is:

- outside the outer surface if $s_{\mathrm{outer}}>0$,
- inside a cavity if $s_{\mathrm{cavity}}<0$.

Such points receive a large route penalty:

```math
C_{\mathrm{shell}}(\mathbf{x}) = 10^6
```

## Surface Normal Precondition

The signed-distance calculation is only meaningful if each sampled surface
normal is a finite unit vector derived from the local surface geometry. For a
parametric surface $\mathbf{S}(u,v)$, the normal direction is:

```math
\mathbf{n}(u,v)
=
\frac{
\partial_u\mathbf{S}(u,v)\times\partial_v\mathbf{S}(u,v)
}{
\left\lVert
\partial_u\mathbf{S}(u,v)\times\partial_v\mathbf{S}(u,v)
\right\rVert_2
}
```

The implementation estimates the two partial directions by finite differences
on the XCAT NURBS surface. If the requested point is locally degenerate, it
searches nearby finite-difference stencils on the same patch. If no finite
normal can be found, domain construction fails instead of inventing an
arbitrary normal direction. The underlying B-spline surface equation is
documented in [xcat-nurbs-surfaces.md](xcat-nurbs-surfaces.md).

Why this equation is used: signed distance to a surface is:

```math
s(\mathbf{x})
=
(\mathbf{x}-\mathbf{x}_{\mathrm{nearest}})\cdot\mathbf{n}
```

so an arbitrary fallback normal would change inside/outside classification and
shell-balance routing in a non-physical way.

## Shell Midwall Balance Cost

For a point inside the shell, define:

```math
d_{\mathrm{outer}} = -s_{\mathrm{outer}}(\mathbf{x})
```

```math
d_{\mathrm{cavity}} = s_{\mathrm{cavity}}(\mathbf{x})
```

and:

```math
T = d_{\mathrm{outer}} + d_{\mathrm{cavity}} + 10^{-9}
```

The midwall imbalance is:

```math
B(\mathbf{x})
=
\frac{
\left|d_{\mathrm{outer}}-d_{\mathrm{cavity}}\right|
}{T}
```

The route cost multiplier is:

```math
C_{\mathrm{shell}}(\mathbf{x})
=
1 + \lambda_{\mathrm{shell}}B(\mathbf{x})
```

where $\lambda_{\mathrm{shell}}\ge 0$ is the input parameter
`route_shell_balance_weight`. If the weight is zero, the multiplier is one
inside the domain.

Why this equation is used: it is a geometric penalty that favors midwall paths
when an organ shell has cavities, while leaving pure shortest-path routing
unchanged when the weight is zero.
