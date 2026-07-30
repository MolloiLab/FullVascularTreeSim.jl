# Full-Vascular 2,048-Bed, 8 µm Benchmark — 2026-07-27

> **Historical compute note:** the four-GPU execution recorded here is dated
> evidence, not the current shared-host policy. Current construction and
> perfusion runs must expose exactly one immediately checked idle GPU and bind
> it by PCI-bus index plus NVML/CUDA UUID.

## Status and interpretation

The four-GPU run at

`/media/molloi-lab/2TB4/Artin/full_vascular_heart_8um/output/coronary_full_vascular_benchmark_2048_stride_v23_20260727_231200`

completed and passed the independent export audit. It is the first accepted
2,048-bed construction from this experiment series. It is an internally
consistent computational hypothesis conditioned on the fixed XCAT heart,
prescribed demand model, routing graph, Murray exponent, and collision model.
It is not subject-specific vascular ground truth or biological validation.

The terminal diameter is 8 µm. The simulator represents one lumped exchange
bed per prescribed artery/vein endpoint pair; it does not resolve a real
capillary plexus. Coverage distances below are distances from an independent
100,000-point myocardial demand quadrature to predicted terminals, not errors
against unobserved human microvascular anatomy.

## Fixed inputs and policy

- XCAT input: `vmale50_heart.nrb`
- XCAT SHA-256:
  `6a082f348528320e6151f65384acf0fe66b48e7095ebd510e342c8a1aa07de75`
- Configuration:
  `configs/coronary_full_vascular_benchmark_2048_runtime.toml`
- Paired beds: 2,048, selected deterministically from 2,560 candidates
- Rejected bed candidates: 31
- Independent coverage quadrature: 100,000 points
- Myocardial voxel spacing: 0.04 cm = 0.4 mm
- Global route-graph stride: 4 voxels = 0.16 cm = 1.6 mm
- Terminal diameter: 0.0008 cm = 8 µm
- Minimum unresolved exchange gap: 0.0008 cm = 8 µm
- Exact artery/vein endpoint-center separation: 0.0016 cm = 16 µm
- Murray exponents: `gamma = proximal_gamma = 3`
- Construction order: arteries, then veins in decreasing demand
- Post-construction geometry modification: false
- Approved physical GPUs: 0, 2, 3, and 4; physical GPU 1 excluded
- Checkpoint construction contract: algorithm version 23,
  `conforming_edge_stitched_graded_cartesian_escape_v7`

## Falsification sequence

Every failed run was rejected without exporting an accepted result. The saved
checkpoints were used only for read-only diagnosis; the versioned checkpoint
contract forced each changed construction policy to start a fresh run.

| Trial | Wall time | Exact failure | Falsified assumption |
|---|---:|---|---|
| v17, stride-1 voxel neighborhood | 20m24.68s | `cor_vein2` target `[17.166834,17.721550,25.918209]` | In-ball coarse vertices alone form a conforming coarse/fine interface. In fact, 249 coarse edges crossed the ball and 110 had both endpoints outside. |
| v18, edge-sphere stitching | 20m14.76s | `cor_vein1` target `[12.508959,22.670069,24.959644]` | A legal 8 µm endpoint is necessarily connected to a 400 µm voxel-center lattice. The target component had only two nodes. |
| v19/v20, spherical terminal collar | 20m31.11s for v19 | `cor_vein2` target `[16.109456,21.070624,31.000847]` | A terminal-diameter spherical stencil automatically connects to the stride-1 voxel lattice. The target component remained 533–534 nodes while the search radius was enlarged. |
| v21, narrow dyadic Cartesian levels | checkpoint reproducer rejected | same target | One-cell inter-level overlap is enough near external artery capsules. The target component grew to 417 nodes but reached no interface goal. |
| v22, graded dyadic levels at 1.5 mm | checkpoint reproducer rejected | same target | A 1.5 mm connector ball is complete for a 1.6 mm global graph stride. The target component grew to 2,202 nodes but contained zero of 43 fine voxel centers and zero interface nodes. |
| v23, exact interface coupling at 1.5 mm | checkpoint reproducer rejected | same target | The remaining cut was solely a missing interface/grid chord. The closest component/interface gap was 0.0178885 mm, but all physical routes inside 1.5 mm were still disconnected. |

The final radius ladder held the endpoint, terminal radius, arterial trees,
venous root checkpoint, domain, and all collision predicates fixed. It varied
only the finite local connector radius:

| Connector radius | Reachable exact coarse portals |
|---:|---:|
| 1.5 mm | 0 |
| 1.6 mm | 41 |
| 1.8 mm | 41 |
| 2.0 mm | 44 |

The smallest tested successful bound is exactly one global graph stride,
`4 * 0.4 mm = 1.6 mm`. The accepted configuration therefore uses 1.6 mm. This
does not move the prescribed endpoint, reduce a lumen radius, permit overlap,
or alter a collision tolerance. It permits the exact local free-space route to
meet the next layer of the coarse routing graph.

## Bounded construction argument

Let the terminal center be `t`, its candidate lumen radius be `r`, the local
connector bound be `R`, and the myocardial voxel spacing be `h`. The active
terminal fallback contains three finite parts.

1. Every stride-1 voxel cell whose closed axis-aligned box intersects the
   closed ball `B(t,R)` contributes its center. This is an exact sphere/box
   test. Its center can exceed `R` by at most half the voxel diagonal, the
   declared lattice envelope.
2. Every global graph edge intersecting `B(t,R)` contributes exact line/sphere
   transition points for its outside endpoints. Vertex-only interfaces are
   therefore not assumed to preserve connectivity.
3. A target-centered Cartesian escape hierarchy starts at spacing
   `s0 = 2r`, one terminal diameter, and doubles by level. Each level uses a
   deterministic 26-neighbor `[-4,4]^3` stencil clipped to `B(t,R)`. The number
   of levels is at most `1 + ceil(log2(R/s0))`, and each level has at most 729
   nodes. Nearby exact interface/grid and grid/voxel chords are proposed only
   within the fixed local link bound.

All proposed chords then pass the unchanged domain, reserved-outlet,
same-tree capsule, and external artery/vein capsule predicates. GPU negatives
are conservative broad-phase certificates; GPU positives are rechecked by the
exact CPU predicate. The selected path is revalidated during deterministic
serial precommit, where topology and Murray authority remain serial. Thus the
new hierarchy increases finite search resolution but does not weaken a
physical or biological acceptance condition.

The hierarchy is finite: the voxel-cell set is bounded by the finite ball,
the dyadic levels are logarithmically bounded, and the interface is a finite
subset of the fixed global graph. Sorting, stable node identifiers, and stable
Dijkstra tie-breaking make the result deterministic for a fixed snapshot.

## Validation before production

- Local vascular-network regression: all tests passed, including blocked
  coarse connectors, crossing-edge stitching, paired-vessel subvoxel escape,
  direct off-center interface coupling, exact cross-network clearance, and
  end-to-end coupled construction.
- Remote full Julia suite: 3,935/3,935 tests passed in 6m29.3s.
- Four-GPU validator: CPU and GPU vertices, topology, Murray diameters, portal
  choices, connector costs, and connector paths were identical. The terminal
  refinement exercised 37,811 GPU-screened pairs on each replica trial.
- Read-only production checkpoint reproducer: the formerly failing v19 target
  had 41 reachable goals at 1.6 mm versus zero at 1.5 mm.

## Accepted result

| Network | Role | Beds/terminals | Segments | p50 coverage | p95 coverage | Maximum coverage |
|---|---|---:|---:|---:|---:|---:|
| RCA | arterial | 1,114 | 19,404 | 1.995 mm | 4.000 mm | 12.918 mm |
| LAD | arterial | 605 | 10,078 | 2.011 mm | 4.197 mm | 12.834 mm |
| LCX | arterial | 329 | 5,745 | 2.005 mm | 4.200 mm | 8.822 mm |
| CoronaryVenousSystem | venous | 2,048 | 37,589 | 1.977 mm | 3.949 mm | 10.150 mm |

All p95 values passed the declared 12 mm acceptance gate. Maximum distance was
configured as diagnostic (`Inf` gate), so the recorded maxima are not an
accepted accuracy threshold.

Relative to the accepted 512-bed benchmark, p95 decreased from 7.443 to
4.000 mm for RCA, 7.944 to 4.197 mm for LAD, 8.252 to 4.200 mm for LCX, and
6.832 to 3.949 mm for the venous system. This is the expected improvement in
terminal-to-demand sampling density. It is not evidence that the generated
branches match subject-specific vessels.

## Runtime and GPU evidence

- End-to-end Julia wall time: 21m09.17s
- Runner elapsed time: 1,266.29s
- Reported construction time: 1,128.30s
- Peak resident memory: 8,474,508 KiB
- Swap operations: 0
- CPU utilization averaged over the timed process: 207%
- Venous construction: 18 batches, 950 conflict deferrals, 0 exact
  revalidation deferrals, 196,218,454 GPU collision pairs
- RCA: 19 batches, 513 conflict deferrals, 11,277,680 GPU collision pairs
- LAD: 15 batches, 257 conflict deferrals, 517,860 GPU collision pairs
- LCX: 15 batches, 128 conflict deferrals, 15,769,474 GPU collision pairs

The dominant cost remains simultaneous venous root-plan search under serial
exact authority. Descendant preparation is concurrent and GPU-batched; exact
commits remain deterministic and serial.

### Diagnostic estimate for a 0.5 mm p95

The simulator prescribes a paired-bed count and audits coverage after
construction; it does not continuously infer a biologically true bed count.
For a diagnostic density estimate only, similar three-dimensional sampling
gives

```math
p_{95}(N) \approx p_{95}(N_0)(N/N_0)^{-1/3},
\qquad
N_{0.5} \approx N_0[p_{95}(N_0)/0.5\ \mathrm{mm}]^3.
```

Applying this relation separately to the accepted 2,048-bed measurements gives
approximately 1.009 million venous, 1.049 million RCA, 1.211 million LAD, and
1.214 million LCX paired beds. Applying the same relation to the coarser
512-bed measurements gives 1.306–2.302 million. The honest geometric bracket
is therefore about **1.0–2.3 million paired beds**; the configured 2.545
million-bed production prior lies just beyond its conservative end. The much
steeper two-point empirical exponents from 512 to 2,048 are not extrapolated,
because two coarse samples cannot establish an asymptotic coverage law in
heterogeneous territories.

The 2,048-bed run spent 136.54 s in the recorded descendant preparation and
commit fields for 4,096 arterial-plus-venous endpoints. Holding that marginal
rate fixed gives an optimistic 18.5–42.6 h for the 1.0–2.3 million-bed bracket,
or 47.1 h for all 2.545 million beds. Scaling the complete measured runner time
of 1,266.29 s instead gives 7.2–16.5 days for the bracket and 18.2 days for the
configured production count. Neither calculation is a bound: the optimistic
case omits growth in routing, conflict screening, exact revalidation, audits,
checkpointing, and streamed output, while the complete-rate case repeatedly
charges small-run fixed setup and root discovery.

For operations, **one to three weeks end to end, centered near two weeks**, is
the current planning estimate for reaching and auditing approximately 0.5 mm
p95 on the same four RTX 4090 devices. A nonlinear slowdown could extend this
to roughly four weeks. A completed 8,192- or 32,768-bed benchmark under the
same algorithm and hardware is required before treating this as a production
ETA rather than a planning range.

## Independent export audit

The strict CSV reconstruction audit returned `status = accepted` for 72,816
segments and all 4,096 prescribed endpoints. It verified tree cardinality,
role and flow orientation, exact terminal assignment, the 16 µm paired-center
separation, and finite-radius cross-network clearance.

- Predicted cross-network overlap count: 0 for every network pair
- Immutable fixed-XCAT overlaps: reported but unchanged; no repair or deletion
  was applied to supplied geometry
- Fixed venous outlet distance to the right atrial surface: 0.335 mm
- `full_vascular_segments.csv` SHA-256:
  `bad1bf13a95518ff9bc57e2e236e6b7d49c985f32d0b79cf2d6359209180897c`
- `perfusion_beds.csv` SHA-256:
  `429d763fe2807a7a37805a47e0dd51bf2a013efa9a99db2f2ef4681eadddc001`
- `run_manifest.toml` SHA-256:
  `dee9a83b81a530fb359ea1b193584930f63ea4c2a73cd954881d79782c3bac34`

The export is structurally suitable for downstream FlowSim integration, but a
FlowSim solve, pressure calibration, mass-conservation solve, and comparison
to measured human hemodynamics remain separate validation work.

## Reusable dashboard

The repository includes `dashboards/full-coronary-2048.html`, a standalone
offline view generated from the accepted export. It embeds all 72,816 segments
and exposes network, provenance, diameter, distal-detail, projection, and
segment-inspection controls alongside the metrics and audit evidence above.
It contains no Plotly or network dependency. A complete inline SVG projection
remains visible until WebGL2 has validated and uploaded nonzero geometry on a
nonzero canvas. The reusable
generator is `scripts/render_full_vascular_dashboard.jl`; it requires an
accepted `validation_report.toml` and refuses to overwrite an existing
artifact. The progress bar measures the one-time retained-buffer upload.
Renderer v10 explicitly reconstructs the embedded little-endian 16-bit words
from the Base64-decoded byte string. It fails closed on payload-length, fixed
flag, fixed-count, or degenerate-segment disagreement. This corrects an earlier
decoder that read its newly allocated zero-filled destination buffer rather
than the decoded bytes. The unchanged-size `ResizeObserver` guard remains: a
real canvas resize always schedules a complete replacement transaction.
Renderer v11 uses a deterministic sampled canvas preview only while dragging
and restores the complete draw on release; this affects visualization latency,
not construction geometry, export content, or audit results.
Renderer v12 replaces the Canvas2D preview/full-draw lifecycle with four
retained WebGL2 instance buffers, one per vascular network. Camera motion
changes uniforms only and submits up to four instanced draw calls; it does not
perform CPU reprojection or geometry reconstruction. Each segment is rendered
as a screen-space quad with a bounded continuous logarithmic thickness mapping
from its exported diameter: 0.6 CSS px at the minimum diameter and at most
10 CSS px. The mapping is monotone but is a visualization encoding rather than
literal anatomical scale. Network, provenance, diameter, and deterministic
distal-detail filters remain display-only operations.
