# Biological Model Boundary

## Represented

- Supplied major arterial anatomy and diameters.
- A rooted, connected, predominantly binary downstream arterial tree.
- Tissue demand represented by weighted spatial quadrature points.
- A prescribed terminal-demand discretization, separate from the quadrature
  used to accept or reject spatial coverage.
- Diameter adaptation to downstream terminal demand through a declared Murray
  exponent.
- Transport-plus-maintenance work under equal terminal flow, steady rigid-tube
  Poiseuille transport, and a common viscosity scale.
- A local branchpoint position optimized along the selected parent segment,
  followed by complete route and collision revalidation.
- Finite vessel radii, nonintersection, route-domain containment, and bounded
  route tortuosity.
- Optional Poiseuille diagnostics for rigid circular segments.

## Conditional Or Empirical

- Uniform demand means equal flow per terminal only when the user accepts that
  prior. It is not measured perfusion.
- The terminal diameter and terminal count are supplied.
- Murray exponents and the transition diameter are supplied and require
  morphometric calibration.
- The connected XCAT scaffold assembled from separate centerline paths is a
  structural inference constrained by a maximum connector gap.
- Binary topology is a simplifying model choice.
- Comparable-diameter and comparable-length attachment thresholds are explicit
  construction priors.
- Equal terminal flow is a boundary-condition model. Weighted demand changes
  where equal units are sampled; it is not a measured flow map.
- The BCC outlet plan is a quasi-uniform numerical discretization of the
  declared demand measure, not a claim of crystalline vascular anatomy.
- Voxel and graph resolution determine which continuous routes can be found.

## Not Represented

- Angiogenic signaling, endothelial tip-cell dynamics, pruning, remodeling, or
  developmental time.
- Pulsatile flow, vessel compliance, autoregulation, oxygen transport, or
  pressure-dependent collapse.
- Diameter-dependent apparent viscosity and phase separation at bifurcations.
- Patient-specific collateralization, disease, or measured local perfusion.
- A claim that every predicted 8 um centerline is anatomically observed.

Constant viscosity is particularly weak near the 8 um scale. The normalized
construction objective cancels the unknown common viscosity and terminal-flow
scale, but still assumes that the same rheology applies when comparing all
segments. It must not be presented as quantitative microvascular hemodynamics.

The defensible output is a reproducible arterial-tree hypothesis conditioned on
fixed anatomy, tissue support, demand inputs, and declared optimization rules.
