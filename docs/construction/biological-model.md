# Biological Model Boundary

This file describes the active closed coronary workflow. The detailed
derivations, literature basis, algorithms, and release gates are in
[`closed-coronary-gpu-architecture-2026-07-28.md`](closed-coronary-gpu-architecture-2026-07-28.md).

## Represented

- Immutable fixed XCAT LAD, LCX, RCA, and connected coronary venous anatomy.
- Predicted downstream arterial and venous conduits built prospectively at
  final Murray-equivalent radius.
- Demand distributed along the supplied anatomy by a nearest-fixed-segment
  Voronoi source atlas.
- Paired arterial and venous bed interfaces with an implicit arteriolar,
  cross-connected capillary, and venular exchange layer.
- A closed flow-facing graph from declared aortic boundaries to the declared
  right-atrial boundary; no unpaired or dangling internal terminals.
- Equal-flow numerical beds, declared Murray scaling, finite-radius exclusion,
  myocardial-domain containment, and minimum-work branchpoint selection.
- Diameter-dependent Pries apparent viscosity, rigid-tube Poiseuille segment
  resistance, a declared steady reference pressure ladder, and separately
  reported structural versus calibrated reduced exchange impedance.
- Independent spatial coverage and morphometry audits.

## Conditional or empirical

- A numerical terminal is a Murray-equivalent bundle interface, not one
  observed 8 micrometre vessel. Bundle multiplicity depends on numerical bed
  count and the fixed root-capacity contract.
- Uniform demand and equal terminal flow are neutral priors, not measured
  myocardial perfusion.
- `gamma = 3` is the classical reference. Coronary literature supports a range
  and a pooled exponent near 2.39, so production conclusions require exponent
  sensitivity.
- Porcine arterial, venous, and capillary morphometry supplies priors where no
  human XCAT microvascular measurements exist. Species transfer is explicit.
- The paired exchange model preserves aggregate capillary length, volume,
  resistance, transit-time, and cross-connection structure. It does not claim
  the location of each capillary.
- Fixed XCAT diameters are used as supplied. NURBS closure caps and
  centerline-to-surface estimates can be non-transverse; they are not repaired
  or converted into unquestionable flow capacities.
- The artery-first, vein-second order is deterministic and collision-safe but
  is not a simultaneous global arteriovenous optimum.
- Voxel and graph resolutions bound which admissible continuous paths can be
  discovered. Bounded conforming local refinement improves search completeness
  without weakening physical predicates.

## Not represented

- Patient-specific missing-vessel ground truth or measured local perfusion.
- Cardiac-cycle wall motion, intramyocardial compression, compliance,
  autoregulation, collateral remodeling, angiogenic development, or disease.
- Red-cell phase separation and hematocrit redistribution at every
  bifurcation.
- Explicit oxygen transport or contrast kinetics.
- Explicit centerlines for the millions of capillary and distal venous
  segments implied by whole-coronary morphometry.
- Complete Thebesian drainage into every cardiac chamber unless those outlets
  are supplied and validated in the input anatomy.

## Defensible output claim

The result is a reproducible closed coronary geometry and reduced exchange
hypothesis conditioned on fixed XCAT anatomy, the myocardial support, and
declared biological and numerical priors. Passing a 0.5 mm p95 gate establishes
spatial coverage of that support; it does not establish 0.5 mm anatomical
prediction error or clinical hemodynamic validity.
