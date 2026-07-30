# Single-GPU Global Hierarchy Redesign

Date: 2026-07-29  
Status: construction-core implementation and full-heart fixture accepted; fixed-XCAT and closed artery--vein materialization still pending

## Scope and non-claim

This change replaces several CPU-serial scheduling mechanisms with bulk work
on one authorized GPU. It does not alter the terminal diameter, Murray law,
minimum-length guard, voxel-domain predicate, capsule distance, or proposal
order. The full-heart measurement remains an in-domain geometry fixture. It is
not yet an accepted artery--vein vascular reconstruction or a FlowSim export.

All reported device measurements exposed only physical GPU 0, UUID
`GPU-1228f1a1-120f-b54c-5323-928fcbfc147b`. GPU concurrency means millions of
threads and proposals on that one device, not use of every laboratory GPU.

## 1. One global prospective collision graph

The previous implementation built and screened one hierarchy level at a time.
For immutable edge proposals in declared order `1, ..., m`, define:

- `E_i`: proposal `i` passes its independent domain and fixed-obstacle tests;
- `C(i,j)`: the exact finite-radius capsules of proposals `i` and `j` conflict;
  and
- `A_i`: proposal `i` is accepted as straight geometry.

The serial policy is the recurrence

```math
A_i = E_i \land \bigwedge_{j<i}(\neg A_j \lor \neg C(i,j)).
```

Level-by-level execution is only one way to evaluate this recurrence. The new
path first materializes the immutable final-load hierarchy, flattens levels
without changing `(level, local-edge)` order, builds one sparse prospective
conflict graph on the GPU, and then evaluates the same recurrence once.

### Equivalence proof

Proceed by induction on proposal identifier. Proposal 1 has the same
independent eligibility in both algorithms and no earlier accepted proposal.
Assume both algorithms made identical decisions through `i-1`. Both then test
proposal `i` against exactly the same accepted prefix and use the same exact
conflict predicate, so they make the same decision for `i`. Therefore every
decision is identical. A rejected earlier proposal never blocks a later edge;
the test suite includes that necessary counterexample to an ordinary maximal
independent-set implementation.

The CUDA spatial grid is conservative. Each capsule contributes every grid
cell touched by its radius-inflated axis-aligned bounding box. Candidate pairs
from shared cells are only a broad phase. GPU-positive pairs receive the exact
CPU segment--segment capsule predicate before they can affect the recurrence.
GPU domain results near numerical or anatomical boundaries are likewise sent
to the existing exact CPU voxel traversal. Thus batching can add work but
cannot turn an exact rejection into an acceptance.

## 2. Batched convex Murray junction solve

For parent anchor `p_0`, daughter centroids `p_1,p_2`, and final-load work
densities `w_0,w_1,w_2`, the local junction objective is

```math
F(x)=\sum_{k=0}^{2} w_k\lVert x-p_k\rVert_2,
```

where each weight is computed from the unchanged normalized
transport-plus-maintenance density

```math
w(n,d)=n^2(d_t/d)^4+2(d/d_t)^2
```

and `d` is the declared generalized-Murray diameter for the edge's final
integer load. `F` is convex. The CUDA kernel assigns one independent junction
to one thread, checks endpoint subgradient optima, applies deterministic
Weiszfeld iterations, and then polishes smooth nonendpoint cases in the
triangle plane.

For an orthonormal triangle basis, displacement unit vector
`u_k=(u_{k1},u_{k2})` and distance `r_k`, the Newton quantities are

```math
g=\sum_k w_k u_k,
\qquad
H=\sum_k \frac{w_k}{r_k}(I-u_k u_k^T).
```

The device solves `H s = g` only when the two-dimensional Hessian is safely
nonsingular. Backtracking accepts `x-s` only when the exact objective does not
increase and no singular endpoint is crossed. Singular or unresolved rows are
not guessed: they remain CPU fallbacks.

Every downloaded row is checked by the unchanged deterministic Float64
KKT/subgradient certificate,

```math
\frac{\lVert\sum_k w_k(x-p_k)/\lVert x-p_k\rVert\rVert}
     {\sum_k w_k}\le 10^{-10},
```

with the corresponding endpoint subgradient condition at a coincident site.
The finite-lumen incident-length guard is evaluated separately; a junction
that violates it is routed as a constrained fallback and cannot enter straight
geometry.

## 3. GPU-resident BCC boundary completion

The heart mask has 172,283,800 bounding-box voxels but only 4,251,593 tissue
voxels. Foreground extraction now walks the `BitArray`'s 64-bit storage and set
bits, and bounds are computed from compact linear identifiers. The active GPU
completion path uploads that compact list once, derives voxel centers on the
device, keeps all nearest-site scores resident, and transfers only the 74
selected identifiers and insertion distances.

The nearest retained clipped-BCC score uses exact Float64 geometry. When the
nearest point on each of the two BCC sublattices survives tissue clipping,
their minimum is the exact nearest union distance. Boundary cases use the same
expanding-ring lower bound as the CPU reference. Greedy updates preserve
Julia's lowest-index tie rule. The CPU reconstructs each selected center and
recomputes its distance to the retained lattice plus all earlier supplements.

A different CUDA experiment that counted and materialized the entire clipped
lattice was bitwise-equivalent but slower than compact CPU enumeration, so it
was removed. Offload is selected by measured work, not by a requirement that
every loop display a GPU label.

## 4. Cross-process kernel cache

Stage profiling separated computation from compilation:

| BCC stage, 2,545,000 sites | Seconds |
|---|---:|
| Compact foreground extraction | 0.0091 |
| Compact bounds | 0.0272 |
| Exact clipped-lattice tuning | 0.3893 |
| Lattice materialization | 0.0661 |
| First GPU completion call | 12.5094 |
| Identical repeated GPU completion in the same process | 0.1545 |

The first-call cost was GPUCompiler code generation, not 4.25-million-site
arithmetic. The project now exports GPUCompiler's on-disk cache preference.
GPUCompiler keys cached device assembly by inferred method instance, compiler
configuration, and package build identity; changed code or configuration
therefore misses rather than reusing incompatible assembly. This is a runtime
optimization only and cannot change an accepted coordinate or predicate.
Cross-process cache timing remains pending because the laboratory host became
unreachable immediately before the first cache-population sync.

## 5. Full-heart measured result

The accepted cold-process fixture used 32 Julia threads and one RTX 4090.

| Measurement | Earlier certified path | Global redesign |
|---|---:|---:|
| Terminals | 2,545,000 | 2,545,000 |
| Active portals | 87,949 | 87,949 |
| Hierarchy edges | 3,744,043 | 3,744,037 |
| Total fixture time | 45.05 s | 24.619 s |
| Collision/domain screening | 24.626 s | 4.979 s |
| CPU Murray recomputations | 813,304 | 5,944 |
| Device-positive pairs exactly rechecked | -- | 551,391 |
| Domain-rejected straight proposals | -- | 28,738 |
| Constrained fallbacks | 564,096 | 564,081 |
| Maximum accepted normalized KKT residual | `<= 1e-10` | `9.9971e-11` |

The six-edge and fifteen-fallback differences are consequences of more
accurate minimizers reaching the same KKT contract before the unchanged
finite-lumen guard. They are not random scheduling differences or tolerance
changes. The global proposal-order audit, load conservation, monotone-topology
audit, domain checks, and KKT certificates all passed. Local validation passes
21,294 of 21,294 tests.

The terminal sequence is unchanged, so the independent four-point-per-voxel
coverage audit remains p95 `0.30581 mm` for this fixture. That is sampling
support, not unobserved vessel-location accuracy.

## 6. What is still serial, and why

The remaining CPU work is intentionally narrow:

- complete Bellman/path and Murray KKT certificates;
- exact positives from conservative GPU capsule/domain screens;
- deterministic proposal-order authority and topology/load audits; and
- final external-state mutation and checkpoint publication.

These operations are linear in accepted or ambiguous output, not the former
quadratic or repeated-search workload. Moving a certificate to CUDA is allowed
only when an independent complete certificate remains; silently replacing it
with probabilistic sampling would weaken scientific integrity.

## 7. Finite-lumen and routing update

The table above is preserved measured evidence from the earlier unconstrained
junction implementation. The active code now replaces internal edge
contraction with an actual-parent-edge sphere-constrained Murray solve and
uses compensated segmented centroids. A 100,000-terminal CPU stress fixture
left 1.44% of edges for routing, rather than treating centroid proximity as a
physical daughter-edge failure. This newer path has not yet run on the
approved host, so the earlier 2,545,000-terminal timing and fallback count must
not be presented as its performance result.

Fallback construction is also being replaced by persistent, whole-wave voxel
fields with exact desired-source ownership and deterministic source-conflict
coloring. See
[finite-lumen-gpu-junctions-2026-07-29.md](finite-lumen-gpu-junctions-2026-07-29.md)
and
[gpu-owned-wave-routing-2026-07-29.md](gpu-owned-wave-routing-2026-07-29.md).

## 8. Production gates still open

Before a full run can be called production-ready, the implementation must:

1. attach the global arterial and venous structures to immutable LAD, LCX,
   RCA, and coronary-vein XCAT trunks;
2. materialize shared certified routes as one load-bearing conduit rather than
   duplicate overlapping copies;
3. resolve high-degree route nodes into finite-length Murray junctions;
4. build the venous network against final arterial capsules, with only explicit
   exchange collars exempted;
5. close every active terminal through the reduced microvascular exchange
   graph, leaving no undeclared degree-one flow boundary; and
6. stream sharded `GrowthTree`/FlowSim output and pass topology, fixed-geometry,
   domain, cross-network, morphometry, resistance, coverage, and provenance
   audits.

The measured construction core is now seconds rather than weeks. A complete
production ETA still requires timing these unresolved fixed-anatomy and closed
materialization stages; extrapolating the 24.619-second fixture as a finished
coronary circulation would be scientifically false.
