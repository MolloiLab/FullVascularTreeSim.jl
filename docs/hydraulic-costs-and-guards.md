# Hydraulic Costs And Growth Guards

This file documents the hydraulic equations used inside `VascularTreeSim.jl`
for growth-time ranking, rejection guards, and audit values. These equations do
not make the simulator a full flow solver; they provide local mathematical
penalties and diagnostics.

Relevant source:

- `src/growth_engine.jl`
- `src/flow_export.jl`

## Poiseuille Resistance

For a cylindrical segment of length $L$, diameter $d$, radius $r=d/2$, and
dynamic viscosity $\mu$, the simulator uses:

```math
R =
\frac{8\mu L}{\pi r^4}
```

This appears in `_growth_poiseuille_resistance` and `_poiseuille_resistance`.

The default viscosity is:

```math
\mu = 0.035 \ \mathrm{P}
```

If length or diameter is nonpositive, growth-time resistance returns zero for
that candidate segment. Export-side `_poiseuille_resistance` returns infinity
for nonpositive diameter.

Why this equation is used: Poiseuille resistance gives the dominant
$r^{-4}$ scaling for laminar flow in small vessels, making long thin additions
expensive.

## Path Resistance

For a root-to-vertex path consisting of segments $s\in P$, path resistance is
the series sum:

```math
R_{\mathrm{path}}
=
\sum_{s\in P} R_s
```

This is used by `_growth_path_resistance_to_vertex`,
`_growth_vertex_path_resistances`, and topology/terminal audits.

## Reference Resistance

Hydraulic growth guards normalize candidate resistance by a reference segment:

```math
R_{\mathrm{ref}}
=
\frac{8\mu L_{\mathrm{ref}}}
{\pi (d_{\mathrm{cap}}/2)^4}
```

where:

- $L_{\mathrm{ref}}$ is `hydraulic_reference_length_cm`,
- $d_{\mathrm{cap}}$ is `capillary_diameter_cm`.

The relative new-branch resistance is:

```math
\widehat{R}_{\mathrm{new}}
=
\frac{R_{\mathrm{new}}}{R_{\mathrm{ref}}}
```

The relative existing anchor-path resistance is:

```math
\widehat{R}_{\mathrm{anchor}}
=
\frac{R_{\mathrm{anchor}}}{R_{\mathrm{ref}}}
```

The relative terminal path resistance is:

```math
\widehat{R}_{\mathrm{terminal}}
=
\widehat{R}_{\mathrm{anchor}}
+\widehat{R}_{\mathrm{new}}
```

## Weighted Candidate Cost

The candidate hydraulic cost combines new branch resistance and optionally the
existing upstream path:

```math
\widehat{R}_{\mathrm{cost}}
=
\widehat{R}_{\mathrm{new}}
+\lambda_{\mathrm{existing}}
\widehat{R}_{\mathrm{anchor}}
```

where $\lambda_{\mathrm{existing}}$ is `hydraulic_existing_path_weight`.

## Coverage Gain

For a target owned by tree $t$, coverage gain is:

```math
G
=
\max(d_{\mathrm{raw}}-r_{\mathrm{supply}},0)
```

where:

```math
d_{\mathrm{raw}} = d_{\mathrm{eff}}w_t
```

## Hydraulic Candidate Score

This score is available for sensitivity experiments. All three weights and the
ranking factor are zero in the reference right-leg model because no calibration
dataset presently identifies their relative coefficients. Geometry acceptance
therefore does not depend on this composite objective.

The score used for optional hydraulic ranking and rejection is:

```math
S_{\mathrm{hyd}}
=
\frac{G}{
1
+\lambda_R\log(1+\max(\widehat{R}_{\mathrm{cost}},0))
+\lambda_L\frac{L_{\mathrm{terminal}}}{L_{\mathrm{ref}}}
+\lambda_B B
}
```

where:

- $\lambda_R$ is `hydraulic_cost_weight`,
- $\lambda_L$ is `path_length_cost_weight`,
- $\lambda_B$ is `branchpoint_depth_cost_weight`,
- $L_{\mathrm{terminal}}$ is anchor path length plus new route length,
- $B$ is branchpoint generation/depth.

When explicitly enabled, the equation keeps coverage gain in the numerator and
discounts costly candidates. Its weights are modeling inputs, not consequences
of Poiseuille's equation.

## Hydraulic Rejection Guards

If enabled by finite limits or positive score thresholds, a candidate branch is
rejected when any of these are true:

```math
\widehat{R}_{\mathrm{new}}
>
\widehat{R}_{\mathrm{new,max}}
```

```math
\widehat{R}_{\mathrm{terminal}}
>
\widehat{R}_{\mathrm{terminal,max}}
```

```math
L_{\mathrm{terminal}}
>
L_{\mathrm{terminal,max}}
```

```math
B >
B_{\max}
```

```math
S_{\mathrm{hyd}}
<
S_{\min}
```

These correspond to:

- `max_new_branch_resistance_rel`,
- `max_terminal_path_resistance_rel`,
- `max_terminal_path_length_cm`,
- `max_branchpoint_generation`,
- `min_hydraulic_score_cm`.

## Candidate Route Length Approximation

Before routing has been fully materialized for ranking, the candidate branch
length estimate is:

```math
L_{\mathrm{route}}
=
\max
\left(
\left\lVert \mathbf{p}-\mathbf{a}\right\rVert_2,\,
d_{\mathrm{raw}}(\mathbf{p})
\right)
```

where $\mathbf{a}$ is the candidate anchor and $\mathbf{p}$ is the target. This
is used only for ranking a frontier pool. The actual acceptance guard later
uses the full routed path length.
