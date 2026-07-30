# Construction Model

This directory is the active scientific specification for direct vascular
construction. The reusable core constructs each tree at the requested terminal
diameter; it does not subdivide, relocate, prune, or repair completed geometry.

The upstream documents describe the physics, mathematics, GPU boundary, and
validation evidence inherited from `VascularTreeSim.jl`. The heart-specific
extension is documented separately because arteries and veins have different
flow orientation and share unresolved exchange beds.

## Active full-coronary document

Current shared-host work is strictly single-GPU: one device is checked
immediately before launch and bound by PCI-bus index plus UUID. The dated
four-GPU reports below are preserved historical correctness/performance
evidence; they are not authorization to occupy multiple GPUs now.

- [coronary-arterial-venous-construction.md](coronary-arterial-venous-construction.md):
  coupled artery–vein construction, bed geometry, cross-network constraints,
  independent coverage, limitations, and fail-closed gates.
- [hybrid-1d-darcy-coronary-design.md](hybrid-1d-darcy-coronary-design.md):
  implemented closed resolved-vessel/two-compartment perfusion graph,
  redistribution-length criterion, one-GPU solver, sharded output, and the
  distinction between 0.5 mm support and vessel-location accuracy.
- [gpu-certified-route-fields-and-forests-2026-07-29.md](gpu-certified-route-fields-and-forests-2026-07-29.md):
  exact weighted GPU route fields, complete CPU optimality certificate,
  measured heart-graph speedup, and the shared Murray-forest construction
  contract replacing incompatible independent roots.
- [single-gpu-voxel-route-forest-2026-07-29.md](single-gpu-voxel-route-forest-2026-07-29.md):
  compact fine-mask frontier routing, complete integer CPU certificate,
  2.545-million-site timing, independent 0.306 mm p95 quadrature, and the
  remaining production-integration gates.
- [gpu-global-hierarchy-redesign-2026-07-29.md](gpu-global-hierarchy-redesign-2026-07-29.md):
  single-GPU global collision graph, proposal-order equivalence proof,
  safeguarded convex Murray solver, resident clipped-BCC completion, measured
  45.05-to-24.62-second core reduction, and remaining production gates.
- [gpu-coupled-production-backend-2026-07-29.md](gpu-coupled-production-backend-2026-07-29.md):
  fused GPU paired-bed planning, BCC separation proof, exact fallback boundary,
  and the end-to-end resident artery/vein construction design.
- [global-root-certificate-authority-2026-07-29.md](global-root-certificate-authority-2026-07-29.md):
  diagnosis of the 36,018-audit root failure, proof that serial depth-one
  look-ahead is not a necessary condition for the complete routed hierarchy,
  and the backend-specific fail-closed authority contract.
- [gpu-root-assignment-factorization-2026-07-29.md](gpu-root-assignment-factorization-2026-07-29.md):
  exact sparse root-capsule graph, connected-component decomposition proof,
  single-GPU conservative screening, exact IEEE-754 integer objective,
  dominance/arc reduction, allocation-free CSP search, and hard fixed-capacity
  fallback boundary.
- [continuous-xcat-side-root-ports-2026-07-29.md](continuous-xcat-side-root-ports-2026-07-29.md):
  diagnosis of the sampled-vertex root bottleneck, bounded finite-lumen
  interior-port equation, fixed-centerline preservation proof, deterministic
  subsegment rebasing, and artery/vein scientific boundary.
- [global-xcat-ingress-portals-2026-07-29.md](global-xcat-ingress-portals-2026-07-29.md):
  exact v45 corridor-congestion diagnosis, short final-radius XCAT ingress
  connectors, whole-cluster GPU handoff, Murray/load invariant, and the v46
  release boundary.
- [certified-gap-root-assignment-2026-07-29.md](certified-gap-root-assignment-2026-07-29.md):
  v46 zero-gap proof diagnosis, exact-integer fractional and pair-packing
  bounds, deterministic upper-bound improvement, 3% fail-closed certificate,
  and the unchanged physical-authority boundary.
- [finite-lumen-gpu-junctions-2026-07-29.md](finite-lumen-gpu-junctions-2026-07-29.md):
  actual-edge finite-lumen constraint, boundary KKT proof, GPU circle solver,
  compensated centroid reduction, and current stress evidence.
- [gpu-owned-wave-routing-2026-07-29.md](gpu-owned-wave-routing-2026-07-29.md):
  persistent single-GPU voxel fields, exact prescribed-source ownership by
  conflict coloring, and linear one-shot hierarchy materialization.
- [gpu-conflict-wave-rerouting-2026-07-29.md](gpu-conflict-wave-rerouting-2026-07-29.md):
  device-resident transition masks, GPU Bellman/predecessor certificates,
  route-local shortcut rollback, deterministic exact-conflict reservations,
  finite reroute progress, and radius-conditioned domain integration.
- [radius-aware-voxel-domain-2026-07-29.md](radius-aware-voxel-domain-2026-07-29.md):
  exact segment-to-voxel-box distance, conservative CUDA certificates,
  six-face endpoint-clearance proof, radius-specific lazy exclusions, and
  real-heart mask validation.
- [root-ingress-discretization-contract-2026-07-28.md](root-ingress-discretization-contract-2026-07-28.md):
  exact RCA failure diagnosis and the derived half-voxel-diagonal XCAT-entry
  search-completeness envelope; the physical free-gap limit remains zero.
- [reversible-prospective-root-audits-2026-07-28.md](reversible-prospective-root-audits-2026-07-28.md):
  exact worker-private append/audit/rollback proof that removes repeated
  whole-tree and whole-index construction without changing any acceptance
  predicate.
- [allocation-free-voxel-traversal-2026-07-28.md](allocation-free-voxel-traversal-2026-07-28.md):
  scalar-state equivalence proof and deterministic evidence for removing hot
  exact-domain allocations without changing a visited voxel or tolerance.
- [bounded-local-routing-and-self-clearance-cbs-2026-07-28.md](bounded-local-routing-and-self-clearance-cbs-2026-07-28.md):
  RCA failure diagnosis, bounded block-local route graph, exact conflict-based
  finite-radius search proof, and the no-lossy-compression outlet contract.
- [concurrent-multigpu-hierarchy.md](concurrent-multigpu-hierarchy.md):
  compact streamed ranges, device-portable artery/vein screening,
  deterministic speculative commits, invariant proof, cache validity, and
  incremental exact checkpoints. Shared-host execution uses one GPU.
- [multigpu-validation-2026-07-24.md](multigpu-validation-2026-07-24.md):
  historical bounded four-GPU and CPU-equality evidence, local test counts,
  and the explicit boundary before production timing claims.
- [full-vascular-benchmark-512-2026-07-27.md](full-vascular-benchmark-512-2026-07-27.md):
  accepted 512-bed coupled result, concurrent construction timing, bounded
  terminal refinement, independent export audit, and production-scaling bounds.
- [full-vascular-benchmark-2048-2026-07-27.md](full-vascular-benchmark-2048-2026-07-27.md):
  accepted 2,048-bed, 8 µm result; falsified terminal-refinement assumptions;
  bounded multiscale correction; historical four-GPU timing; and independent
  export audit.
- [full-vascular-visual-smoke-2026-07-22.md](full-vascular-visual-smoke-2026-07-22.md):
  accepted 32-bed artery–vein visual run, export audit, hashes, limitations,
  and the prospective correctness fixes exercised by the run.

## Reusable construction documents

- [equations-and-objective.md](equations-and-objective.md): Murray's law,
  objectives, coverage, and hard constraints.
- [minimum-work-objective.md](minimum-work-objective.md): normalized transport
  and maintenance work, immutable fixed-vessel flow increments, and analytic
  junction placement.
- [outlet-site-planning.md](outlet-site-planning.md): BCC site planning,
  separate acceptance quadrature, and p95 bounds.
- [prospective-hierarchical-construction.md](prospective-hierarchical-construction.md):
  final-load hierarchy and exact prescribed-site construction.
- [biological-model.md](biological-model.md): represented, conditional, and
  excluded biology in the inherited arterial reference.
- [gpu-architecture.md](gpu-architecture.md): conservative device screening
  and exact serial transaction authority.
- [validation.md](validation.md): invariants and acceptance tests.
- [research-basis.md](research-basis.md): primary literature and implementation
  mapping.
- [roadmap.md](roadmap.md): upstream construction roadmap.
- [final-report-2026-07-20.md](final-report-2026-07-20.md) and
  [validation-report-2026-07-21.md](validation-report-2026-07-21.md): dated
  upstream evidence. These reports do not validate the new full-heart run.

Historical subdivision and repair experiments elsewhere in `docs/` remain run
evidence only. They are not part of the active full-coronary model contract.
