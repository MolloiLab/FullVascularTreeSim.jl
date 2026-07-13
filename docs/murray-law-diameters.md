# Murray Law And Diameter Equations

This file documents how `VascularTreeSim.jl` assigns vessel diameters from
downstream terminal count and how it enforces root-capacity and subdivision
capacity.

Relevant source:

- `src/growth_tree.jl`
- `src/flow_export.jl`
- `examples/right_leg_xcat_50um_gpu.jl`

## Single-Exponent Murray Law

For a segment supplying $N$ terminal beds, the default diameter law is:

```math
d(N)
=
d_{\mathrm{term}} N^{1/\gamma}
```

where:

- $d_{\mathrm{term}}$ is the terminal diameter,
- $\gamma$ is the Murray exponent.

Equivalently:

```math
d(N)^\gamma
=
N d_{\mathrm{term}}^\gamma
```

At a bifurcation with children $1,\ldots,k$, this gives:

```math
d_p^\gamma
=
\sum_{i=1}^{k} d_i^\gamma
```

when each child diameter is itself determined by its downstream terminal count.

Why this equation is used: it is the classical minimum-work diameter scaling
for laminar vascular trees and gives a physically interpretable relationship
between terminal demand and upstream caliber.

## Piecewise Distal/Proximal Exponent

The simulator can use a different proximal exponent above a transition
diameter. Let:

```math
d_\tau = \max(d_{\mathrm{term}},d_{\mathrm{transition}})
```

The terminal count corresponding to the transition is:

```math
N_\tau =
\left(
\frac{d_\tau}{d_{\mathrm{term}}}
\right)^\gamma
```

For $N \le N_\tau$, the distal law is:

```math
d(N) =
d_{\mathrm{term}}N^{1/\gamma}
```

For $N > N_\tau$, the proximal law is:

```math
d(N) =
d_\tau
\left(
\frac{N}{N_\tau}
\right)^{1/\gamma_p}
```

where $\gamma_p$ is `proximal_gamma`.

Why this equation is used: it keeps the distal terminal-bed law while allowing
large conduit segments to follow a separately supplied scaling exponent.

## Terminal Capacity

The inverse of the single-exponent law is:

```math
N(d)
=
\left(
\frac{d}{d_{\mathrm{term}}}
\right)^\gamma
```

For the piecewise law:

```math
N(d)
=
\left(
\frac{d}{d_{\mathrm{term}}}
\right)^\gamma,
\quad d\le d_\tau
```

and:

```math
N(d)
=
N_\tau
\left(
\frac{d}{d_\tau}
\right)^{\gamma_p},
\quad d>d_\tau
```

The code implements the proximal branch as:

```math
N(d)=N_\tau\left(\frac{d}{d_\tau}\right)^{\gamma_p}
```

This is implemented by `murray_terminal_capacity`.

## Root Capacity Guard

For a tree with supplied root capacity diameter $d_{\mathrm{root}}$, a new
terminal can be added only if:

```math
N_{\mathrm{current}}+1
\le
N(d_{\mathrm{root}}) + 0.5
```

The $0.5$ is a floating-point tolerance. The root capacity diameter is an
input-derived budget from fixed anatomy or an explicit override; it is not
invented by the growth algorithm.

Why this equation is used: it prevents a seed artery from being assigned more
terminal beds than its supplied root diameter can support under the configured
Murray law.

## Diameter Propagation During Growth

When a terminal is added at an anchor, the simulator walks from the anchor back
to the root and increments downstream terminal counts:

```math
N_v \leftarrow N_v + 1
```

For each predicted incoming segment ending at vertex $v$, it recomputes:

```math
d_s \leftarrow d(N_v)
```

During routed growth this makes predicted segment diameter a deterministic
function of subtree terminal count and the configured diameter law. Supplied
XCAT diameters are not changed.

## XCAT Geometry And Diameter Handling

The fixed XCAT centerlines are supplied input geometry. The simulator does not
derive their coordinates from Murray law.

For each supplied XCAT segment $s$, the inverse diameter law defines an integer
terminal capacity:

```math
N_{s,\max}=\left\lfloor N(d_{s,\mathrm{XCAT}})\right\rfloor .
```

Before insertion, every fixed segment upstream of the proposed anchor must
satisfy:

```math
N_s+1\le N_{s,\max}.
```

If not, the proposal is rejected. The simulator never widens supplied anatomy
to make an incompatible prediction fit. Grown and subdivided segments use
$d_s=d(N_s)$.

## XCAT-Grown Junction Reconciliation

Older workflows exposed a function named `smooth_junction_taper!`. The current
implementation treats that name as a compatibility entry point for the same
Murray recomputation above:

```math
d_s \leftarrow d(N_s),\qquad s\notin S_{\mathrm{XCAT}},
```

while $d_s=d_{s,\mathrm{XCAT}}$ remains invariant for supplied segments. It
does not compute an extra visual taper at the boundary.

Why this equation is used: a post-hoc depth-dependent taper can break the local
Murray relation

```math
d_p^\gamma = \sum_i d_i^\gamma
```

inside the grown subtree. Reusing the bottom-up terminal-count law keeps the
junction treatment deterministic and tied to the same diameter equation as the
rest of the model.

## Symmetric Murray Branch Angle

For equal child branches, Murray diameter balance gives:

```math
d_p^\gamma = 2d_c^\gamma
```

so:

```math
d_p = 2^{1/\gamma}d_c
```

The minimum-work symmetric angle relation used in the code is:

```math
2d_c^2\cos\theta = d_p^2
```

Substituting the diameter relation:

```math
\cos\theta
=
2^{2/\gamma-1}
```

Therefore:

```math
\theta
=
\arccos\left(2^{2/\gamma-1}\right)
```

This is implemented by `murray_symmetric_branch_half_angle` for
$\gamma\ge 2$.

Why this equation is used: when no explicit subdivision angle is supplied, the
branching angle is derived from the same Murray-law geometry as the diameter
law instead of being an arbitrary visual setting.

## Binary Subdivision Levels

For a terminal of parent diameter $d_p$ subdivided down to target diameter
$d_t$, the number of full symmetric binary levels is:

```math
L =
\left\lceil
\gamma \log_2\left(\frac{d_p}{d_t}\right)
\right\rceil
```

when $d_p>d_t$, otherwise $L=0$.

This is implemented by `murray_binary_subdivision_levels`.

Why this equation is used: after $L$ binary levels, the leaf count is $2^L$ and
the Murray-equivalent root diameter is:

```math
d_t(2^L)^{1/\gamma}
```

Choosing the ceiling ensures the subdivided terminal bed has at least the
capacity implied by the pre-subdivision terminal diameter.
