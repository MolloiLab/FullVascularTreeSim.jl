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
- OpenCCO supplies a reproducible reference implementation of native 2-D and
  3-D CCO:
  [OpenCCO](https://www.ipol.im/pub/art/2023/477/).
- Hybrid image/synthetic coronary construction extends measured epicardial
  outlets into competing synthetic myocardial trees and validates against
  morphometry:
  [Jaquet et al.](https://www.embs.org/tbme/articles/generation-of-patient-specific-cardiac-vascular-networks-a-hybrid-image-based-and-synthetic-geometric-model/).
- XCAT represents the heart with NURBS/subdivision geometry, and its detailed
  coronary model combines image-defined proximal vessels with morphometry- and
  optimality-constrained synthetic distal generations. This supports treating
  sampled fixed-centerline vertices as numerical representation points rather
  than a measured list of branch ostia; it does not locate any missing branch:
  [Segars et al., 2010](https://doi.org/10.1118/1.3480985) and
  [Fung et al., 2011](https://doi.org/10.1088/0031-9155/56/17/012).
- Flow-driven weighted Voronoi competition couples multiple source trees to
  prescribed territories; this motivates the fixed-segment source atlas but
  does not turn it into measured perfusion:
  [COAT](https://doi.org/10.1016/j.cmpb.2026.109537).
- A 2026 analysis of a digitized complete human coronary microcirculation
  shows why source ownership must be distributed along epicardial trunks.
  First-generation transverse arterial branches were concentrated around
  90 degrees; proximal branch rate depended on corrected core diameter,
  branching accelerated near a roughly 0.5 mm distal core diameter, and the
  reported taper was 0.19 mm/cm. An enhanced imaging-scale model used 1.4
  transverse outflows/cm and substantially improved proximal-versus-distal
  myocardial territory assignment. These are population validation targets,
  not XCAT-subject truth:
  [Montino Pelagi et al., 2026](https://doi.org/10.1016/j.compbiomed.2026.111665).
- Simultaneous arterial/venous power optimization demonstrates why the two
  networks must be considered together and why nonintersection cannot be an
  afterthought:
  [Hague, 2023](https://arxiv.org/abs/2308.02700).
- Tissue-growth partition methods expose more parallel subtree construction and
  reported substantial speedups over sequential CCO:
  [Synthetic vascular trees based on tissue growth](https://doi.org/10.1007/s10237-023-01703-8).
- Conflict-based search supplies the algorithmic lineage for splitting an
  exact discrete conflict into exhaustive mutually constraining child searches.
  The vascular implementation uses finite-radius route primitives rather than
  multiple agents, and its optimality proof is stated separately:
  [Sharon et al., 2015](https://doi.org/10.1016/j.artint.2014.11.006).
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
- A coronary meta-analysis pooled the flow-diameter exponent at 2.39 with high
  between-study heterogeneity, requiring sensitivity rather than a universal
  cubic claim:
  [systematic review](https://pubmed.ncbi.nlm.nih.gov/38787386/).
- Apparent blood viscosity changes with vessel diameter and hematocrit:
  [Pries et al., 1992](https://doi.org/10.1152/ajpheart.1992.263.6.H1770).
- Coronary capillaries form Y, T, H, hairpin, and cross-connected networks
  rather than terminal trees:
  [Kassab and Fung, 1994](https://doi.org/10.1152/ajpheart.1994.267.1.H319).
- Coronary veins have role-specific elliptical/wavy morphometry, arcades,
  anastomoses, and a lower-resistance volume distribution:
  [Kassab, Lin, and Fung, 1994](https://pubmed.ncbi.nlm.nih.gov/7810711/).
- Human CT and histologic coronary-vein reconstructions report broad, variable
  major-tributary positions and a mean distal tributary angle of 114.3 degrees
  (subtype means 103--130 degrees). The measurements concern visible major
  tributaries and therefore constrain validation of resolved venous roots; they
  do not justify assigning the same angle to unresolved venules:
  [Hohmann et al., 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7793918/).
- Full porcine reconstruction quantifies the millions-of-segments scale of a
  literal arterial/capillary/venous realization:
  [Namani et al., 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2957345/).
- A whole-coronary computational framework explicitly joins arterial,
  capillary, and venous networks in a closed loop and evaluates transit-time
  heterogeneity, supporting closure as a flow requirement while also showing
  that detailed capillary dynamics are a separate validation problem:
  [full-vascular coronary transit model](https://pmc.ncbi.nlm.nih.gov/articles/PMC10872892/).
- Patient-specific coronary studies show that Murray-derived boundary flows
  can differ substantially from perfusion-imaging-calibrated flows, so
  geometric consistency is not flow validation:
  [personalized multiscale coronary flow](https://pmc.ncbi.nlm.nih.gov/articles/PMC10462196/).
- A coupled patient-specific coronary model extends image-resolved arteries to
  the arteriole scale and couples their terminals to a Darcy myocardium; PET
  comparison supports the hybrid resolved-vessel/continuum formulation while
  also showing that perfusion data are needed for patient calibration:
  [Michler et al., 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8057976/).
- A full arterial--venous multiscale formulation couples Poiseuille vascular
  graphs to two Darcy compartments and defines local arterial-to-venous
  transfer as perfusion. This is the closest mathematical precedent for a
  closed coronary microvascular layer:
  [Qohar et al., 2021](https://doi.org/10.1098/rsos.201949).
- A finite-volume implementation uses one arterial and one venous compartment
  per tissue voxel, Darcy transmissibilities between neighboring voxels,
  pressure-driven exchange inside each voxel, and normalized compact kernels
  to couple resolved terminals without losing mass:
  [Hodneland-derived VoM-PhyS framework](https://doi.org/10.1038/s41598-022-18831-3).
- A recent coronary microcirculation model treats the enormous 4--500 um
  intramyocardial population as multiple Darcy compartments and includes
  cardiac-cycle mechanical stress and vascular compliance. This supports a
  homogenized distal representation and identifies mechanics/compliance as a
  later phase, not geometry that can be inferred from a single diastolic XCAT
  surface:
  [Masci et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11554812/).
- Discrete-network homogenization shows why a single porous compartment can
  mix incompatible pressure and length scales and motivates at least separate
  arterial and venous compartments with explicit inter-compartment transfer:
  [Hyde et al., 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3627025/).

These sources support the optimization family and identify limitations. They do
not validate the XCAT phantom's unobserved branch locations or establish
patient-specific perfusion accuracy.

## Mapping the new transverse-outflow evidence

The existing fixed-segment Voronoi atlas already attaches tissue demand along
the full supplied LAD/LCX/RCA course and therefore implements the most important
qualitative result of the 2026 human study: proximal myocardium is not assigned
only to a distal epicardial outlet. The current objective does **not** yet hard
code the reported arterial angle, taper, branch-rate, or 0.5 mm transition.
They are external falsification metrics for the resolved-root distribution.

When a nearest projection lands on an XCAT sampling endpoint, the active
constructor now moves the candidate only along the same fixed centerline to a
strictly interior finite-lumen port before routing. The radius-derived, bounded
guard is a numerical representation rule, not evidence from the 2026 branch
distribution. Route objective, domain, capsule, topology, and cross-network
tests are all recomputed from the guarded point; no completed vessel is moved.

A future acceleration may rank prospective arterial roots using a
transverse-anchor prior along the actual fixed centerline. It is acceptable
only if the unrestricted and ranked searches agree on exact feasibility and
the population angle/rate distributions are reported as sensitivity results.
For veins, the separately measured obtuse major-tributary distribution must be
used; copying the arterial 90-degree prior into venous construction would be
unsupported. GPU ranking can reduce search work, but exact domain, Murray,
capsule, outlet, and serial topology predicates remain unchanged.
