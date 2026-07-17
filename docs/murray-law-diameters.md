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
\left\lfloor N(d_{\mathrm{root}})+\epsilon_N\right\rfloor
```

Here $\epsilon_N$ is only a scale-aware floating-point roundoff allowance; it
is not half a terminal bed. The root capacity diameter is an input-derived
budget from fixed anatomy or an explicit override; it is not invented by the
growth algorithm.

```math
\epsilon_N=16\,\operatorname{eps}\!\left(\max(N(d_{\mathrm{root}}),1)\right).
```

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

### Post-Propagation Geometric Invariant

The pre-insertion route check uses the radii that exist before a terminal is
added. That is necessary but not sufficient: increasing $N_v$ can enlarge a
grown ancestor even though its centerline does not move. Let $d_i^+$ denote the
diameter after the proposed count update. Every non-connected pair that can
have changed must satisfy:

```math
\operatorname{dist}(s_i,s_j)
\ge
r_i^+ + r_j^+
=
\frac{d_i^+ + d_j^+}{2}.
```

The post-propagation affected set contains both the grown ancestors whose
Murray diameter is recomputed and every grown segment appended by the
transaction. The appended grown set includes a distal continuation when an
existing predicted segment is split as well as the new daughter path. A split
continuation of supplied XCAT anatomy is not an affected scan origin because it
only partitions one unchanged fixed capsule; it remains an obstacle to every
grown scan. Thus pre-existing fixed-fixed anatomy is preserved, while every
generated-versus-fixed pair is still enforced. The simulator rechecks every
spatially possible pair containing at least one enlarged ancestor or appended
grown segment. A previously legal pair containing neither has unchanged
topology, geometry, and radii, so it cannot become illegal during that
insertion.

Overlap is exempt only inside the connected junction neighborhood. For two
rays meeting at angle $\theta$, its geometrically required separation length is:

```math
s^*=\frac{r_i^+ + r_j^+}{2\sin(\theta/2)}.
```

If an existing ray has length $\ell_j<s^*$, unresolved separation may be
delegated only when a real continuation edge leaves its far endpoint; that edge
is then checked using its own topological gap. If the far endpoint is a
terminal, the proposal is rejected. Treating a short terminal as an implicit
continuation would bury a distinct outlet inside the daughter lumen and would
replace two physical vessels with one fused tube.

For a grown branch attached inside supplied XCAT anatomy, that neighborhood
also contains the one connected initial prefix of the fixed-capsule union. The
prefix is recomputed with the enlarged grown radius $r_i^+$ and may be exited
once. A later contact after any extraluminal gap is not exempt. This is the same
geometric condition used before insertion; applying a different locality rule
after Murray propagation would make an unchanged centerline alternate between
legal and illegal solely because the audit stage changed.

The insertion is a transaction. If any nonlocal pair violates the radius-sum
inequality after Murray propagation, the new vertices and segments are removed
and the prior child list, segment endpoint, terminal counts, and diameters are
restored exactly. This enforces both equations together; it does not weaken the
Murray law, shrink a physical radius, or reinterpret a collision as an
anastomosis.

If existing ancestor $s$ causes the rejection, it is geometrically saturated
for additional downstream demand. For fixed centerlines and nondecreasing
Murray radii:

```math
N_s'\ge N_s+1
\quad\Longrightarrow\quad
r_s(N_s')\ge r_s(N_s+1).
```

Therefore an attachment anywhere below $s$ would repeat or worsen the same
violation. The growth search excludes that descendant attachment subtree and
selects the nearest remaining legal anchor. Existing vessels in the saturated
subtree still count toward coverage; only further terminal propagation through
the blocked ancestor is excluded. This is a monotonic infeasibility proof, not
a heuristic penalty or a permanent change to supplied anatomy.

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
