# Connected Arterial Scaffold

This note documents the right-leg arterial scaffold construction used before
routed growth in `examples/right_leg_xcat_50um_gpu.jl`.

The selected XCAT artery centerlines are input geometry. They are not learned,
not inferred from the growth result, and not removed. The scaffold step only
decides how those supplied centerline pieces are assembled into a single rooted
arterial graph for growth and flow export.

## Objects

Let the selected artery centerline paths be

```math
P_i = \{\mathbf{x}_{i,1}, \mathbf{x}_{i,2}, \ldots, \mathbf{x}_{i,n_i}\},
\qquad
\mathbf{x}_{i,k}\in\mathbb{R}^3 .
```

Each sampled point has a supplied XCAT diameter $`d_{i,k}`$. The proximal
capacity diameter for a path is

```math
d_i^{\mathrm{prox}}
=
\max_{1\le k\le \min(8,n_i)} d_{i,k}.
```

The scaffold root path is chosen deterministically as

```math
r = \mathop{\mathrm{arg\,max}}\limits_i d_i^{\mathrm{prox}} .
```

This follows the same diameter-capacity convention used by the growth-cap
calculation: the largest proximal conduit is the single inlet of the connected
arterial tree.

## Attachment Rule

Let $`S`$ be the set of paths already inserted into the scaffold and let
$`E_S`$ be its piecewise-linear segments. At each step the next path is chosen
by the nearest endpoint-to-continuous-scaffold distance:

```math
(i^{*}, e^{*}, s^{*}, \mathbf{a}^{*})
=
\mathop{\mathrm{arg\,min}}\limits_{i\notin S,\ e\in\{1,n_i\},\ s\in E_S,\ \mathbf{a}\in s}
\left\lVert \mathbf{x}_{i,e} - \mathbf{a} \right\rVert_2 .
```

If $`e^{*}=n_i`$, the path is reversed before insertion so the attached endpoint
comes first. The connector segment is then

```math
C_{i^{*}}
=
\left(\mathbf{a}^{*},\mathbf{x}_{i^{*},e^{*}}\right).
```

The connector diameter is the supplied XCAT endpoint diameter:

```math
d(C_{i^{*}}) = d_{i^{*},e^{*}}.
```

If $`\mathbf{a}^{*}`$ lies in a segment interior, that supplied segment is split
at the projection. Both pieces retain the supplied label and diameter. This
makes the construction a Prim-style minimum-distance spanning scaffold over
the continuous piecewise-linear centerlines rather than over sampling vertices.
It is deterministic for a fixed input; ties are resolved by surface name.

## Maximum-Gap Guard

The code does not silently join arbitrary distant vessels. Every inferred
connector must satisfy

```math
\left\lVert \mathbf{x}_{i^{*},e^{*}} - \mathbf{a}^{*} \right\rVert_2
\le
\delta_{\max}.
```

The serious 8um launcher sets

```math
\delta_{\max} = 0.5\ \mathrm{cm} = 5\ \mathrm{mm}.
```

If any nearest connection exceeds this value, scaffold construction fails
before growth starts. Raising the value is therefore an explicit input choice,
not an experimental post-hoc repair.

## Why This Replaces Independent Seeds

The previous right-leg runner created one `GrowthTree` per selected artery
centerline path and then concatenated those trees. Concatenation preserved every
path, but it produced a forest:

```math
G = \bigcup_i G_i,
\qquad
\#\{\mathrm{roots}(G)\} > 1 .
```

That is not a single arterial tree for a downstream flow solve. It also split
growth capacity and territory ownership across many disconnected inlets. A
large proximal artery could saturate while nearby smaller disconnected seeds
kept unused branch budgets, producing poor coverage statistics.

Connected scaffold mode instead builds

```math
G_{\mathrm{artery}} = (V,E_{\mathrm{XCAT}}\cup E_{\mathrm{connector}})
```

with one root:

```math
\#\{\mathrm{arterial\ roots}(G_{\mathrm{artery}})\} = 1 .
```

The runner enforces this with `VTS_REQUIRE_SINGLE_ARTERIAL_COMPONENT=true`.
After fixed non-growth arteries and veins are appended for structural export,
the arterial-only root count is checked again before any flow-facing CSV is
written.

## Audit Outputs

The scaffold writes `xcat_right_leg_corrected_arterial_scaffold_audit.csv`.
Each row records:

- child XCAT surface attached
- parent scaffold label at the anchor
- anchor vertex id
- original anchor segment id when an interior projection was split
- whether the first or last endpoint was attached
- whether the path was reversed
- connector gap in millimeters
- connector segment id
- connector diameter in millimeters

The run `summary.md` also records the scaffold mode, connector count, maximum
connector gap, connector gap limit, audit path, and final arterial component
count.

## Remaining Limitation

The connector is still an inferred edge: the supplied NRB paths do not encode
cross-surface parent identifiers. The hard gap bound and connector audit make
that inference explicit, but they do not prove that every inferred connection
matches an anatomical branch omitted by XCAT. Connector rows must therefore be
reported separately from supplied centerlines.
