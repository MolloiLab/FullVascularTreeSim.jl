# Root-certificate authority for global routed construction

Date: 2026-07-29  
Status: implemented and covered by the full CPU test suite; the first
approved-GPU real-heart rerun confirmed zero serial depth-one audits and then
exposed root assignment as the next independent bottleneck

## Failure that exposed the contract mismatch

The 512-bed real-heart run
`coronary_full_vascular_benchmark_512_20260729_003244` stopped after 1:01:39
and 36,018 prospective depth-one root audits. Peak resident memory was
8,491,876 KiB. It failed before global descendant construction with

```text
no pairwise-clear root-route assignment exists even after refining every
supplied territory to singleton demand
```

The failure was not evidence that the myocardial domain lacks a 512-bed
arterial construction. Root planning was applying a serial-construction
look-ahead to a different, complete routed-hierarchy backend. Rejected coarse
roots were recursively split into many smaller root routes; those extra roots
then became mutually incompatible under the exact pairwise capsule selector.

## Two different certificate scopes

Let `R` be a selected set of root capsules and let `H(R)` be all descendant
edges joined to those roots.

The serial speculative backend constructs one daughter at a time. Before it
commits a nonterminal root, its local predicate `L(R)` asks whether both
immediate daughters have at least one pair of mutually clear connector sources
inside the serial router's bounded source set. This is a useful necessary
look-ahead for that particular next operation. It is neither a continuum
feasibility proof nor a necessary condition for another construction search
space.

The global routed backend instead constructs all of `H(R)` against one
immutable obstacle epoch. Its acceptance predicate `G(R,H)` requires:

- valid binary topology and exact integer subtree-load conservation;
- declared Murray diameters and certified finite-lumen junctions;
- positive-radius containment of every straight or routed capsule in the
  voxelized myocardial domain;
- exact clearance from fixed XCAT anatomy, the already accepted roots, the
  opposite-role network, and protected outlets;
- connected-lumen validity for incident primitives and radius-sum exclusion
  for every nonincident pair; and
- a deterministic route certificate for every hierarchy edge rejected by the
  straight screen.

The global epoch is prepared and certified before any descendant is appended.
If `G` is false or the bounded reroute process is exhausted, construction
aborts and no descendant geometry is materialized.

## Why the local predicate must not govern the global backend

The serial source set and the global hierarchy's straight/routed edge set are
different discrete feasible sets. Therefore

```math
G(R,H)=\mathrm{true}\;\not\Rightarrow\;L(R)=\mathrm{true}.
```

Treating `L` as an additional necessary condition can reject a geometry that
the complete backend can certify. Omitting `L` for the global backend does not
authorize any descendant: acceptance still requires `G`, which examines the
complete final-radius geometry rather than two local source connectors.

Root authority itself is unchanged. Before root mutation, every candidate is
still checked for its own finite-radius domain and immutable-obstacle
clearance. A deterministic exact branch-and-bound then selects one route per
territory subject to pairwise root-capsule exclusion and the declared root and
fixed-segment flow policy. The committed roots are included as immutable
obstacle capsules in `G`.

Thus the accepted-set relationship is:

```math
\mathcal A_{\mathrm{global}}
=\{(R,H):C_{\mathrm{root}}(R)\land G(R,H)\},
```

not

```math
\{(R,H):C_{\mathrm{root}}(R)\land L(R)\land G(R,H)\}.
```

Removing the redundant conjunct expands only the searched candidate set. It
does not relax the final physical, biological, topological, or numerical
certificate.

## Implementation and reproducibility

The mode is derived solely from `descendant_construction_backend`:

- `serial_speculative` -> `local_depth1_preflight`;
- `gpu_global_routed` -> `complete_global_routed_hierarchy`.

It is recorded in the checkpoint contract, per-network output metrics, and
top-level run manifest. The current checkpoint algorithm version 47 prevents a
shard made under the former authority composition or selector from being
silently reused. Historical version 46 introduced this backend boundary;
version 47 adds the certified root-objective contract without changing the
physical authority described here. The serial backend is unchanged.

The full local suite passed 22,176/22,176 tests after the certificate-authority
change. A subsequent 512-bed run planned 112 RCA territories with
`root_depth1_audits=0`, confirming the new mode selection. The first
factorized rerun then exposed a different sampled-XCAT-vertex coupling and
allocation-heavy exact-search bottleneck. That run was stopped and preserved.
The exact CSP redesign is specified in
[gpu-root-assignment-factorization-2026-07-29.md](gpu-root-assignment-factorization-2026-07-29.md);
the construction-time interior-port correction is specified in
[continuous-xcat-side-root-ports-2026-07-29.md](continuous-xcat-side-root-ports-2026-07-29.md).
The subsequent v45 run proved that its retained long root-route pool was
genuinely infeasible even with continuous anchors. Version 46 confines roots
to short ingress connectors and hands unsplit territories to the complete
global hierarchy, as specified in
[global-xcat-ingress-portals-2026-07-29.md](global-xcat-ingress-portals-2026-07-29.md).
Its fresh real-heart result remains a release gate.

## Limitations

- The complete certificate proves the accepted discrete construction, not
  continuum feasibility or global multicommodity optimality.
- Skipping the serial look-ahead can move discovery of an infeasible portal to
  the complete epoch. That may spend more work, but it cannot accept invalid
  geometry.
- Root-only checkpoints are restart artifacts, not accepted vascular exports.
- XCAT segmentation, voxelization, parameter calibration, and subject-specific
  biological uncertainty are unchanged.
