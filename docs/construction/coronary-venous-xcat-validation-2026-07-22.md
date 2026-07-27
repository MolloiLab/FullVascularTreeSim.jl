# Coronary Venous XCAT Validation — 2026-07-22

## Accepted statement

For the exact diastolic XCAT file with SHA-256
`6a082f348528320e6151f65384acf0fe66b48e7095ebd510e342c8a1aa07de75`,
`dias_cor_vein1` and `dias_cor_vein2` are accepted as two connected components
of one supplied coronary venous system. Physiological flow is directed through
`dias_cor_vein1` toward its measured right-atrial junction.

This validation does **not** assign great, middle, small, anterior, or posterior
cardiac-vein names. The XCAT numbering is not evidence for those subtypes.

## Reproducible evidence

The audit was generated with
`scripts/validate_coronary_venous_xcat.jl`, using 192 axial centerline samples,
64 circumferential samples, and independent sampled right-atrial and aortic
surface clouds. Coordinates were converted from XCAT millimetres to centimetres
with the configured factor 0.1.

| Measurement | `dias_cor_vein1` | `dias_cor_vein2` |
|---|---:|---:|
| Centerline length | 99.922 mm | 97.027 mm |
| Diameter range | 0.245–5.978 mm | 0.270–4.216 mm |
| Minimum sampled distance to right atrium | 0.214 mm | 37.384 mm |

The minimum sampled centerline distance between the two venous surfaces is
0.315 mm. Their finite-radius tubes overlap at that location, supporting a
connected fixed-network interpretation. `dias_cor_vein2` is therefore not
modeled as an independent right-atrial outlet.

The closest `dias_cor_vein1` point to the right atrium lies inside its sampled
centerline rather than at a NURBS cap. The fixed tree is rooted at that measured
interior point. `reroot_fixed_tree!` changes only edge orientation: the
undirected segment set, coordinates, labels, diameters, and XCAT status remain
unchanged. The runner fails if the accepted fixed centerline is more than
0.5 mm from the sampled right-atrial surface.

## Artifacts

Remote evidence is retained under:

```text
/media/molloi-lab/2TB4/Artin/full_vascular_heart_8um/output/
venous_validation_20260722_1300/
```

It contains:

- `venous_validation_evidence.toml`;
- `fixed_centerline_metrics.csv`;
- `fixed_centerline_pairwise_distances.csv`; and
- `venous_xcat_validation.html`, an interactive diastolic-heart viewer.

The runner verifies the evidence file's XCAT hash, cardiac phase, accepted
surface set, and role before construction. A Boolean configuration flag alone
is insufficient.

## Limitations

Distances to chamber surfaces are sampled-surface measurements, not analytic
NURBS minimum-distance proofs. The 0.214 mm relation is comfortably inside the
declared 0.5 mm acceptance bound, but the audit must be rerun if sampling,
coordinate transforms, phase, or the NRB changes. The inferred topological
connection between the fixed tubes is conditioned on their finite-radius
overlap; no missing named venous anatomy is inferred.
