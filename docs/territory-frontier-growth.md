# Territory, Frontiers, And Growth Selection

This file documents the equations that decide which tree owns each target,
which targets become frontiers, and how per-round growth is controlled.

Relevant source:

- `src/growth_engine.jl`
- `src/growth_tree.jl`
- `examples/right_leg_xcat_50um_gpu.jl`

## Weighted Voronoi Territory

For tree $t$, let $w_t>0$ be its territory weight and
$d_t(\mathbf{x})$ be the raw Euclidean distance from target point
$\mathbf{x}$ to that tree's nearest segment.

The stored effective distance is:

```math
d^{\mathrm{eff}}_t(\mathbf{x})
=
\frac{d_t(\mathbf{x})}{w_t}
```

A target is assigned to the tree with minimum effective distance:

```math
\mathrm{owner}(\mathbf{x})
=
\mathop{\mathrm{arg\,min}}\limits_t d^{\mathrm{eff}}_t(\mathbf{x})
```

When all weights are one, this is ordinary geometric Voronoi ownership:

```math
\mathrm{owner}(\mathbf{x})
=
\mathop{\mathrm{arg\,min}}\limits_t d_t(\mathbf{x})
```

Why this equation is used: it allows supplied seed-vessel capacity or root
diameter to scale territory. In three dimensions, a distance scale factor
$w_t$ corresponds approximately to a volume scale factor $w_t^3$ for similar
territories.

## Raw Distance Recovery

Because `global_min_dist` stores effective distance, physical thresholds are
computed by recovering the raw distance for the owning tree:

```math
d_{\mathrm{raw}}(\mathbf{x})
=
d^{\mathrm{eff}}_{\mathrm{owner}(\mathbf{x})}(\mathbf{x})
w_{\mathrm{owner}(\mathbf{x})}
```

In code this is multiplication:

```math
d_{\mathrm{raw}}(\mathbf{x})
=
d^{\mathrm{eff}}_{\mathrm{owner}(\mathbf{x})}(\mathbf{x})
\times
w_{\mathrm{owner}(\mathbf{x})}
```

This is used for supply-radius checks, p50/p95/max distance statistics, and
hydraulic scoring.

## Reachability Constraint

Let $C(\mathbf{x})$ be the connected component of the route graph nearest to a
target, and let $\mathcal{C}_t$ be the set of route graph components reachable
from tree $t$.

Tree $t$ can own target $\mathbf{x}$ only if:

```math
C(\mathbf{x}) \in \mathcal{C}_t
```

If the current owner violates this constraint, ownership is reassigned to the
reachable tree with smallest effective distance:

```math
\mathrm{owner}(\mathbf{x})
=
\mathop{\mathrm{arg\,min}}\limits_{t:\ C(\mathbf{x})\in\mathcal{C}_t}
\frac{d_t(\mathbf{x})}{w_t}
```

Targets with no reachable tree are marked unclaimed.

## Frontier Eligibility

A target owned by tree $t$ becomes a growth frontier only if its raw distance
exceeds the effective supply radius:

```math
d_{\mathrm{raw}}(\mathbf{x}) > r_{\mathrm{supply}}
```

where $r_{\mathrm{supply}}$ is the input or derived coverage radius. This
prevents adding branches to already-covered tissue.

## Frontier Ranking

Eligible frontiers are scored by raw distance:

```math
S_{\mathrm{frontier}}(\mathbf{x})
= d_{\mathrm{raw}}(\mathbf{x})
```

The code sorts in descending score and grows toward farthest currently owned
targets first. If `frontier_candidate_factor` is positive, a bounded heap keeps
only the largest candidate pool before sorting.

Why this equation is used: it directly reduces the worst uncovered distance in
the current owned territory.

## Minimum Frontier Separation

Selected frontier points must be separated by at least:

```math
r_{\mathrm{sep}} =
\texttt{min_frontier_separation_cm}
```

A candidate $\mathbf{x}$ is rejected if any already selected point
$\mathbf{q}$ satisfies:

```math
\left\lVert \mathbf{x}-\mathbf{q} \right\rVert_2^2
<
r_{\mathrm{sep}}^2
```

The implementation uses a grid of cell width $r_{\mathrm{sep}}$ so it only has
to test nearby selected targets.

## Initial Territory Floor

The initial territory bootstrap can enforce a minimum target count for each
active tree. For tree $t$ with branch cap $B_t$ and total active cap
$B_{\mathrm{tot}}$, the expected target count is:

```math
E_t =
N_{\mathrm{points}}
\frac{B_t}{B_{\mathrm{tot}}}
```

The requested floor is:

```math
L_t =
\min
\left(
B_t,\,
P_{\max},\,
\left\lfloor f E_t \right\rfloor
\right)
```

where:

- $f$ is `min_initial_territory_fraction`,
- $P_{\max}$ is `max_initial_territory_points_per_tree`.

If enough target points exist, active trees get at least one floor point.

## Constrained Territory Projection

When a tree is under its floor, the simulator considers moving points from
other trees. The cost increase for moving target $\mathbf{x}$ from its current
owner to receiver tree $t$ is:

```math
\Delta c_t(\mathbf{x})
=
d^{\mathrm{eff}}_t(\mathbf{x})
-
d^{\mathrm{eff}}_{\mathrm{current}}(\mathbf{x})
```

The floor repair moves the lowest $\Delta c$ points that satisfy reachability
and do not push another tree below its own floor.

Why this equation is used: it approximates a constrained weighted-Voronoi
projection by changing ownership where the weighted-distance penalty is
smallest.

## Adaptive Branch Caps

When adaptive branch caps are enabled, each tree keeps at least the number of
branches already added:

```math
F_t = A_t
```

where $A_t$ is already-added branches. The available residual capacity is:

```math
R_t =
\max(\max(O_t,A_t)-F_t,0)
```

where $O_t$ is current owned target count. The allocatable remaining global
budget is distributed in proportion to:

```math
R_t W_t
```

where $W_t$ is the normalized tree growth weight.

Why this equation is used: it lets branch budgets follow realized reachable
territory while preserving already-added work and the total requested budget.

## Distance Statistics

For all claimed target points, the simulator records:

```math
p50 = Q_{0.50}(\{d_{\mathrm{raw}}(\mathbf{x})\})
```

```math
p95 = Q_{0.95}(\{d_{\mathrm{raw}}(\mathbf{x})\})
```

```math
d_{\max} = \max_{\mathbf{x}} d_{\mathrm{raw}}(\mathbf{x})
```

These statistics are computed globally and per tree.

## Stall Stopping

The stall rule uses a fixed reference p95 rather than resetting on every tiny
one-round decrease. From reference round $`r`$ to current round $`k`$, observed
cumulative progress is:

```math
\Delta p_{95}=p_{95}^{(r)}-p_{95}^{(k)}.
```

The required progress is:

```math
\Delta_{\mathrm{required}}
=
\max\left(
\Delta_{\min},
\eta\max(p_{95}^{(r)}-p_{95}^{\mathrm{goal}},0)
\right),
```

where $`\Delta_{\min}`$ is `stall_min_improvement_cm` and $`\eta`$ is
`stall_min_gap_reduction_fraction`. The reference and counter reset only when
$`\Delta p_{95}\ge\Delta_{\mathrm{required}}`$. Otherwise the counter
increments. Once it reaches `max_stall_rounds` after `stall_warmup_rounds`, the
tree is marked saturated.

Why this equation is used: the model stops adding branches for a tree when its
own territory coverage no longer closes a meaningful fraction of the remaining
coverage gap. Quantile jitter cannot keep a stalled run alive.
