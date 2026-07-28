# Construction Model

This directory is the active scientific specification for direct vascular
construction. The reusable core constructs each tree at the requested terminal
diameter; it does not subdivide, relocate, prune, or repair completed geometry.

The upstream documents describe the physics, mathematics, GPU boundary, and
validation evidence inherited from `VascularTreeSim.jl`. The heart-specific
extension is documented separately because arteries and veins have different
flow orientation and share unresolved exchange beds.

## Active full-coronary document

- [coronary-arterial-venous-construction.md](coronary-arterial-venous-construction.md):
  coupled artery–vein construction, bed geometry, cross-network constraints,
  independent coverage, limitations, and fail-closed gates.
- [concurrent-multigpu-hierarchy.md](concurrent-multigpu-hierarchy.md):
  compact streamed ranges, four-GPU artery/vein screening, deterministic
  speculative commits, invariant proof, cache validity, and incremental exact
  checkpoints.
- [multigpu-validation-2026-07-24.md](multigpu-validation-2026-07-24.md):
  bounded four-GPU and CPU-equality evidence, local test counts, shared-compute
  controls, and the explicit boundary before production timing claims.
- [full-vascular-benchmark-512-2026-07-27.md](full-vascular-benchmark-512-2026-07-27.md):
  accepted 512-bed coupled result, concurrent construction timing, bounded
  terminal refinement, independent export audit, and production-scaling bounds.
- [full-vascular-benchmark-2048-2026-07-27.md](full-vascular-benchmark-2048-2026-07-27.md):
  accepted 2,048-bed, 8 µm result; falsified terminal-refinement assumptions;
  bounded multiscale correction; four-GPU timing; and independent export audit.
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
