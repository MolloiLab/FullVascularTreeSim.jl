# Input Parameters Versus Derived Relations

This file separates supplied inputs from quantities derived by equations inside
`VascularTreeSim.jl`. This distinction matters for model audits: an input
parameter can be scientifically justified by data or experimental setup without
being derived by the simulator itself.

Relevant source:

- `src/organ_config.jl`
- `src/growth_tree.jl`
- `src/growth_engine.jl`
- `src/domain_builder.jl`
- `examples/right_leg_xcat_50um_gpu.jl`

## Supplied Anatomical Inputs

These are inputs to the simulator:

- XCAT NRB tissue surfaces.
- XCAT fixed artery and vein centerlines.
- XCAT grouped NRB object/material codes and patch-scale metadata.
- Selected growth seed vessels.
- Fixed artery and vein export paths.
- Target tissue mode, such as muscle or soft tissue.
- Route tissue mask and any configured route-mask dilation.
- Terminal diameter and explicit routed terminal diameter.
- Requested target branch count or target count mode.

The simulator uses these as boundary conditions or data. It does not derive
the original fixed artery geometry from the equations in this folder.

## Derived From Supplied Anatomy

The simulator derives several quantities from input anatomy using explicit
mathematical rules:

### Domain Volume

```math
V =
N_{\mathrm{vox}}\Delta_x\Delta_y\Delta_z
```

### Surface Normals For Signed Distance

The XCAT surface itself is evaluated from supplied control points
$\mathbf{P}_{j,i}$ and B-spline basis functions:

```math
\mathbf{S}(u,v)
=
\sum_{j=1}^{n_v}
\sum_{i=1}^{n_u}
B^v_{j,p_v}(v)
B^u_{i,p_u}(u)
\mathbf{P}_{j,i}.
```

Sampled NURBS surface points derive their normals from local parametric
differentials:

```math
\mathbf{n}
=
\frac{\partial_u\mathbf{S}\times\partial_v\mathbf{S}}
{\left\lVert\partial_u\mathbf{S}\times\partial_v\mathbf{S}\right\rVert_2}
```

If this differential is degenerate, the code searches nearby stencils on the
same patch. It does not substitute a fixed global direction.

Grouped header fields such as object/material code and patch scale are stored
as input metadata. They are not used as hidden geometry transforms.

### Root Capacity From Supplied Diameter

Given supplied root capacity diameter $d_{\mathrm{root}}$:

```math
N_{\mathrm{root}}
=
N(d_{\mathrm{root}})
```

where $N(d)$ is the configured Murray terminal capacity.

### Territory Weights From Supplied Root Diameters

For the right-leg workflow, territory distance weights are derived from
proximal root diameters and then normalized by the maximum:

```math
w_t =
\frac{d_{\mathrm{root},t}}
{\max_j d_{\mathrm{root},j}}
```

The weighted-Voronoi assignment then uses:

```math
d^{\mathrm{eff}}_t(\mathbf{x})
=
\frac{d_t(\mathbf{x})}{w_t}
```

The root diameters are supplied anatomy-derived inputs; the weighted distance
formula is the simulator's mathematical use of them.

## Derived During Growth

These quantities are not directly supplied. They are computed by the simulator:

### Nearest Tree Distance

```math
d_t(\mathbf{x})
=
\min_{s\in S_t} d(\mathbf{x},s)
```

### Owner

```math
\mathrm{owner}(\mathbf{x})
=
\mathop{\mathrm{arg\,min}}\limits_t \frac{d_t(\mathbf{x})}{w_t}
```

### Frontier Eligibility

```math
d_{\mathrm{raw}}(\mathbf{x}) > r_{\mathrm{supply}}
```

### Route Path

The route is the shortest feasible graph path under:

```math
\sum c_{ij} + \sum P_{\mathrm{turn}}
```

subject to route-domain containment.

### Segment Diameter

For grown and subdivided segments:

```math
d_s = d(N_s)
```

where $N_s$ is downstream terminal count.

## Input Parameters That Scale Or Bound Equations

These parameters do not create new physics by themselves. They scale or bound
the equations:

- `effective_supply_radius_cm`: physical coverage radius for frontier
  suppression, or derived from equivalent sphere volume when set to auto.
- `VTS_GROWTH_P95_BENCHMARK`: intermediate scaffold criterion. The reference
  `centered_cube` value uses the exact p95 distance of a centered equal-volume
  cube; `equal_sphere` retains the older, stricter but non-tessellating scale.
- `min_frontier_separation_cm`: minimum spacing between simultaneous frontier
  targets.
- `graph_neighbors`: graph connectivity parameter. The 1mm reference uses 26,
  which activates the complete local cubic first shell; other point sets use
  the exact k-nearest fallback.
- `turn_penalty`: retained compatibility input, required to be `0.0`; nonzero
  direction-dependent costs need a directed-edge shortest-path state.
- `route_shell_balance_weight`: weight on shell midwall routing cost.
- `max_route_tortuosity`: acceptance bound on path/chord length ratio.
- `max_branch_length_cm`: acceptance bound on route length.
- `VTS_ALLOW_POSTHOC_ROUTE_REPAIR`: experimental compatibility switch; false
  in the reference model, which audits and fails instead of moving geometry.
- `hydraulic_cost_weight`: weight on log relative Poiseuille resistance.
- `path_length_cost_weight`: weight on terminal path length.
- `branchpoint_depth_cost_weight`: weight on branchpoint depth.
- `min_initial_territory_fraction`: optional initial constrained-territory
  bootstrap floor.
- `maintain_initial_territory_floor`: whether the optional floor is maintained
  after initialization.
- `murray_gamma`, `proximal_murray_gamma`, and
  `murray_transition_diameter_cm`: parameters of the diameter law.
- `VTS_SUBDIVISION_CLIP_ORIENTATION_ATTEMPTS`: numerical search budget for
  choosing an in-domain subdivision bifurcation plane when clipping is active.
- `VTS_SUBDIVISION_MODE`: `demand_conditioned` for the reference target-driven
  binary hierarchy or `symmetric_murray` for the angle/L/D fallback.
- `VTS_SUBDIVISION_LD_RATIO`: explicit post-growth subdivision
  length-to-diameter ratio, or `auto_equal_volume` to derive that ratio from
  the final equal-volume supply radius and Murray subdivision depth. It is used
  only by `symmetric_murray`; demand-conditioned geometry does not use it.
- `VTS_COVERAGE_SAMPLE_COUNT`: optional numerical quadrature sample count for
  growth-target placement. It does not change the terminal count used in the
  equal-volume supply-radius equation.
- `VTS_TARGET_ROI_BOUNDS_CM`: optional validation-only target-mask bounds in
  `xmin,xmax,ymin,ymax,zmin,zmax` cm order. The complete routing mask and fixed
  scaffold remain active; production leaves this empty.
- `VTS_MIN_STREAMED_FINAL_LEAF_FRACTION`: minimum acceptable ratio of actual
  streamed final leaves after clipping to the projected final terminal count
  claimed by `final_subdivision`.

## Important Non-Derived Items

The following are not assumptions invented by the growth equations:

- The existence and coordinates of original fixed arteries.
- The existence and coordinates of original fixed veins.
- Which XCAT surfaces define the right-leg target and route anatomy.
- XCAT grouped header metadata attached to those surfaces.
- The selected final terminal diameter.
- The requested run size, such as one million routed branches.
- The choice to output heavy serious runs to the mounted shared drive.

These are experimental/design inputs. The simulator's mathematical role begins
after these inputs are supplied.

## Model Approximations To Remember

The simulator uses explicit approximations:

- It represents target tissue by sampled points rather than a continuous
  perfusion field.
- It routes through a discrete graph approximation of the route mask.
- It uses shortest-path geometry plus optional penalties, not a full
  fluid-structure optimization.
- It uses Poiseuille resistance for ranking and audits, not full Navier-Stokes
  simulation during growth.
- It uses Murray-law diameter scaling from terminal count, not pressure-coupled
  diameter adaptation during growth.
- Optional collapsed terminal beds represent parallel unresolved microvessels
  instead of explicit geometry.

These approximations are documented so that future changes can decide whether
to derive, constrain, or replace them.
