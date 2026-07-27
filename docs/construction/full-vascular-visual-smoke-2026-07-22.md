# Full coronary visual smoke run — 2026-07-22

## Result and claim boundary

The bounded visual run completed and was accepted. It is an end-to-end
construction of fixed-plus-predicted LAD, LCX, RCA, and one connected coronary
venous network, with 32 paired tissue beds and direct 8 um arterial and venous
terminals. It is a visualization-scale numerical smoke test, not the
2,545,000-bed production acceptance run and not a prediction that the displayed
microvessels are anatomically observed.

The accepted local viewer is
`output/coronary_full_vascular_visual_smoke_v13_20260722_1630/index.html`.
The immutable evidence for the export-level audit is beside it in
`validation_report.toml`.

## Provenance and declared numerical contract

| Quantity | Accepted value |
|---|---:|
| XCAT input | `vmale50_heart.nrb` |
| XCAT SHA-256 | `6a082f348528320e6151f65384acf0fe66b48e7095ebd510e342c8a1aa07de75` |
| Cardiac phase | diastolic |
| Myocardial domain | 4,251,593 retained 0.4 mm voxels; one connected component |
| Paired beds | 32 accepted from a predeclared 40-candidate BCC pool |
| Independent coverage quadrature | 20,000 BCC points |
| Arterial terminal diameter | 8 um |
| Venous terminal diameter | 8 um |
| Unresolved exchange gap | 8 um |
| Bed endpoint centerline separation | 16 um = 4 um + 4 um + 8 um |
| Bifurcation search | 8 graph hops; at most 64 ranked candidates |
| GPU mode | required |
| Visual p95 gate | 30 mm |
| Visual maximum gate | 48 mm |
| Post-construction geometry modification | false |

The visual gates were declared before the accepted run from the materialized
candidate spacing: the 40-candidate BCC spacing was approximately 23.66 mm,
and the preview used the conservative rounded bounds
\(p_{95}\leq\lceil1.25h\rceil=30\) mm and
\(d_{\max}\leq\lceil2h\rceil=48\) mm. These are coarse-preview numerical
bounds, not physiological transport lengths. The production configuration
retains independent 0.5 mm p95 and 1.0 mm maximum gates.

## Construction outcome

| Network | Role | Segments | Predicted terminals | Rounded viewer p95 |
|---|---|---:|---:|---:|
| LAD | arterial | 404 | 9 | 23.30 mm |
| LCX | arterial | 486 | 7 | 21.47 mm |
| RCA | arterial | 1,057 | 16 | 25.93 mm |
| CoronaryVenousSystem | venous | 2,007 | 32 | 24.86 mm |
| **Total** |  | **3,954** | **64 role-specific endpoints** |  |

The displayed p95 values are rounded viewer labels. The constructor evaluated
the exact p95 and maximum against the independent quadrature and refused export
unless both passed. The run also rooted the unchanged fixed venous graph 0.3352
mm from the sampled right-atrium surface, within the declared 0.5 mm outlet
bound. The input evidence supports only one connected coronary venous system;
it does not identify `dias_cor_vein1/2` as named great, middle, or small cardiac
veins.

## Validation evidence

The complete Julia test suite passed 3,855 of 3,855 checks before this run. The
accepted construction then passed its in-memory fail-closed gates for topology,
fixed-XCAT geometry preservation, Murray terminal counts/capacity, stored-edge
domain traversal, independent coverage, and exact cross-network capsule
clearance.

The read-only export auditor
`scripts/audit_full_vascular_export.jl` independently reconstructed every tree
from the combined CSV and verified:

- one structural root and valid binary rooted topology for every network;
- finite, nondegenerate, positive-diameter segments and consistent flow
  orientation;
- exactly 16 RCA, 9 LAD, 7 LCX, and 32 venous predicted terminals;
- every bed endpoint maps one-to-one to a predicted terminal of the declared
  role and network;
- every endpoint pair remains centered on its bed and preserves the 16 um
  centerline separation; and
- zero cross-network capsule overlaps involving predicted geometry.

The independent audit reports supplied fixed-fixed overlaps separately: 85
LAD/LCX, 29 LCX/venous, and 5 RCA/venous segment-pair contacts under the exact
radius-sum predicate. They are properties of the immutable XCAT input, not
growth-created overlaps, and are therefore not silently reclassified as
predictions. Every other network pair had zero fixed-fixed overlaps.

The four primary local artifacts exactly matched the remote SHA-256 values
recorded after completion. Their hashes and the pairwise audit table are in
`output/coronary_full_vascular_visual_smoke_v13_20260722_1630/validation_report.toml`.

## Diagnoses that changed the construction

The accepted result followed three fail-closed diagnostic findings. None was
resolved by moving or repairing built geometry.

1. **Future cross-network outlets could be occluded.** Earlier arterial growth
   reserved only its own pending sites, so it could occupy a later venous
   endpoint. Every unfinished role-specific outlet now reserves its own radius.
   For every prospective edge \(e\) and future outlet \(p_j\), construction
   requires

   \[
   \operatorname{dist}(p_j,e)\ge r_j+r_e.
   \]

   This is prospective access preservation, not post-construction relocation.

2. **The planned-route GPU negative had the wrong authority scope.** Its broad
   phase contained the current tree, so a negative could certify only
   same-tree clearance. The route could not use that result to skip other
   arterial or venous trees. GPU screening now certifies the indexed current
   tree only; every external-network edge is checked by the exact CPU capsule
   predicate before acceptance. Regression coverage includes a crossing
   external obstacle.

3. **The 128-bed preview exhausted a finite local feasible set.** After the two
   correctness fixes, a venous two-site subtree still exhausted its declared
   8-hop/64-candidate neighborhood. That partial result was rejected and
   preserved as diagnostic evidence. For a bounded visual deliverable, the
   accepted run declared 32 beds before construction while retaining the same
   radii, domain predicate, GPU policy, and bifurcation search. This demonstrates
   the coupled method end to end; it does not establish 128-bed or production
   feasibility.

## Reproduction and downstream use

The accepted run used:

```bash
JULIA_DEPOT_PATH=/media/molloi-lab/2TB4/Artin/julia_depot \
CUDA_VISIBLE_DEVICES=0 \
/home/molloi-lab/.juliaup/bin/julia --project=. \
examples/run_coronary_full_vascular.jl \
configs/coronary_full_vascular_visual_smoke.toml \
/media/molloi-lab/2TB4/Artin/full_vascular_heart_8um/output/coronary_full_vascular_visual_smoke_v13_20260722_1630
```

The export auditor can be rerun locally with:

```bash
julia --project=. scripts/audit_full_vascular_export.jl \
output/coronary_full_vascular_visual_smoke_v13_20260722_1630 \
configs/coronary_full_vascular_visual_smoke.toml
```

`full_vascular_segments.csv` records physiological flow orientation separately
from storage direction, and `perfusion_beds.csv` records the lumped arterial and
venous endpoints. Those files are suitable geometry/topology inputs for a
FlowSim adapter, but quantitative coupled flow still requires declared inlet
and outlet pressure or flow boundary conditions plus a calibrated
microvascular bed resistance/compliance model. This run alone does not validate
pressure, perfusion, transit time, oxygen delivery, or contrast dynamics.
