# Assumption Register

This register separates facts supplied to the simulator from equations,
numerical approximations, empirical hypotheses, and unsupported claims.

## Classification

| Item | Class | Current treatment | Consequence |
|---|---|---|---|
| XCAT fixed artery coordinates | Supplied input | Preserved | Not a prediction |
| XCAT fixed artery diameters | Supplied input | Immutable; local capacity guard | Cannot widen to fit growth |
| Missing parent links between NRB paths | Structural inference | Nearest continuous-segment connector, max 5 mm, audited | Connection may not be anatomically unique |
| One arterial component | Modeling/output requirement | Hard gate | Flow-facing forest rejected |
| 8um final diameter | User/model input | Explicit metadata | Not inferred from anatomy |
| 20M final terminals | User/model input | Exact routed-bed and streamed-leaf completion gate | Not inferred from perfusion data and not reduced when p95 passes early |
| 20.1587um routed planning scale | Mathematical consequence | $8\,16^{1/3}$ um | Represents the mean 16-leaf demand per routed tip under $\gamma=3$; actual demand-conditioned groups may differ |
| Equal-volume radius | Mathematical consequence | $r=(3V/4\pi N)^{1/3}$ | Geometric design scale, not measured diffusion radius |
| Routed scaffold p95 | Mathematical benchmark | Exact centered equal-volume cube p95 | Intermediate tessellation-quality gate; not fitted and not substituted for final CSV acceptance |
| Distal Murray exponent 3 | Mechanistic hypothesis | Reference distal law | Classical minimum-work/laminar relation |
| Proximal exponent 2 | Mechanistic hypothesis | Conservative area-preserving conduit law | Must be sensitivity-tested; not uniquely identified |
| 200um exponent transition | Explicit hypothesis | Recorded in metadata | No claim that biology has a sharp transition |
| Demand-conditioned subdivision | Numerical/morphologic approximation | Exact nearest-tip demand assignment, balanced largest-range splits, child centroids, Murray diameter from actual leaf counts | Removes random distal placement and conserves declared demand, but does not reconstruct measured microvascular topology |
| Symmetric subdivision | Optional sensitivity approximation | Binary Murray angle, diameter, and configured L/D | Not used by the 8um reference model |
| Boundary-constrained subdivision | Deterministic geometric constraint | Keep the original Murray axis when legal; otherwise max-min steer toward local route-mask interior | Boundary steering is not a measured remodeling law and is reported separately |
| Uniform soft-tissue demand | Neutral prior | Equal demand per target voxel | Not a measured tissue perfusion map |
| Weighted demand profiles | Empirical user prior | Off in reference model | Requires external calibration and provenance |
| Constant blood viscosity | Simplified physics | Optional audit only; no reference geometry weight | Inadequate for small-vessel quantitative flow |
| Poiseuille resistance | Idealized physics | Straight rigid circular segment audit | Omits pulsatility, compliance, entrance, network rheology |
| Route graph | Numerical approximation | 1mm voxel-center graph, local 26-neighbor first shell; exact k-neighbor fallback | Complete cubic shell avoids tied-corner omission and distant boundary shortcuts; route location cannot claim 8um spatial resolution |
| NURBS sampling 48x48 | Numerical approximation | Explicit launch parameter | Surface/centerline error depends on source and sampling |
| Full-edge domain sampling | Numerical containment test | Step no larger than half minimum voxel spacing | Containment is with respect to voxel mask, not continuous tissue truth |
| Frontier target quadrature | Numerical approximation | Deterministic, up to 20M points | Convergence must be checked when reduced |
| Same-batch spacing | Numerical stabilization | Routed supply radius | Prevents redundant stale-distance choices |
| Post-hoc route repair | Unsupported for reference | Disabled; fail-closed audit | Opt-in outputs are experimental only |
| Hydraulic composite ranking | Uncalibrated objective | All weights zero in reference | May be used only as labeled sensitivity experiment |
| Turn penalty | Invalid with node-only state | Required zero | Directed-edge state needed before use |
| Final p95 estimate | Statistical estimate | 200k iid samples plus 99% DKW band | Reports sampling uncertainty, not anatomy error |

## Primary Scientific Basis

- Murray's minimum-work diameter relation: [Murray, 1926](https://doi.org/10.1085/jgp.9.6.835).
- Branching optimality and angles: [Zamir, 1976](https://pubmed.ncbi.nlm.nih.gov/994521/) and [Zamir, 1976 shear-force analysis](https://doi.org/10.1085/jgp.67.2.213).
- Constructive constrained optimization lineage: [Karch et al., 1999](https://pubmed.ncbi.nlm.nih.gov/10207653/) and [3-D CCO full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC2232147/).
- Diameter-dependent blood rheology limitation: [Pries et al., 1992](https://doi.org/10.1152/ajpheart.1992.263.6.H1770).
- Vascular scaling evidence and non-uniqueness of exponents: [Kassab, 2006](https://doi.org/10.1152/ajpheart.00579.2005).
- Skeletal-muscle arterial network geometry as an external validation target: [Huo et al., 2019](https://pubmed.ncbi.nlm.nih.gov/30713505/).

## Claims The Model Must Not Make

Even after all gates pass, the output must not be described as:

- a patient-specific vascular reconstruction;
- a validated prediction of every 8um arteriole location;
- a measured perfusion, pressure, oxygenation, or contrast field;
- proof that the selected Murray exponents are biologically unique;
- evidence of clinical safety or diagnostic performance.

The defensible claim is narrower: the result is a reproducible, physically and
mathematically constrained arterial-tree hypothesis conditioned on supplied
XCAT anatomy, declared parameters, and a voxelized target domain.
