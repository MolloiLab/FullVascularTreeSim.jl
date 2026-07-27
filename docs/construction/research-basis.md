# Research Basis

The implementation is closest to constrained constructive optimization (CCO),
not to a learned anatomy predictor.

- Murray derived the minimum-work cubic relation under explicit flow and
  maintenance assumptions: [Murray, 1926](https://doi.org/10.1085/jgp.9.6.835).
- Three-dimensional CCO constructs terminal segments successively while
  minimizing vascular volume under flow, pressure, and bifurcation constraints:
  [Karch et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC2232147/).
- Exact three-branch junction optimization relates per-length branch costs to
  the minimizing junction location and angles:
  [Zamir and Bigelow, 1983](https://doi.org/10.1016/0022-5193(83)90417-4).
- Limited-asymmetry CCO shows that bifurcation constraints alter morphology and
  should be enforced during construction:
  [Schreiner et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC2220066/).
- Adaptive CCO provides a route toward heterogeneous perfusion territories and
  changing demand:
  [Adaptive CCO](https://pmc.ncbi.nlm.nih.gov/articles/PMC7969782/).
- Tissue-growth partition methods expose more parallel subtree construction and
  reported substantial speedups over sequential CCO:
  [Synthetic vascular trees based on tissue growth](https://doi.org/10.1007/s10237-023-01703-8).
- BCC has minimum mean squared quantization error among three-dimensional
  lattice quantizers for a uniform input distribution. This supports its use as
  an interior uniform-demand discretization, but does not establish p95
  optimality after anatomical clipping:
  [Barnes and Sloane, 1983](https://doi.org/10.1137/0604005).
- Density-weighted centroidal Voronoi tessellations provide a principled future
  route from uniform lattice sites to irregular measured demand:
  [Du, Faber, and Gunzburger, 1999](https://doi.org/10.1137/S0036144599352836).
- CCO's equal-terminal-flow boundary condition and its interaction with
  bifurcation laws are stated directly in:
  [Schreiner et al., 1999](https://doi.org/10.1006/jtbi.1999.0898).
- Measured scaling exponents are not universally three:
  [Kassab, 2006](https://doi.org/10.1152/ajpheart.00579.2005).
- Apparent blood viscosity changes with vessel diameter and hematocrit:
  [Pries et al., 1992](https://doi.org/10.1152/ajpheart.1992.263.6.H1770).

These sources support the optimization family and identify limitations. They do
not validate the current right-leg parameters or predicted branch locations.
