# VascularTreeSim Equation Documentation

This folder documents the equations and mathematical rules implemented inside
`FullVascularTreeSim.jl`. The active heart scope is direct prospective arterial
and venous construction, graph routing, final-load diameter assignment,
cross-network exclusion, and simulator-side audit/export calculations.
Subdivision documents are retained for historical arterial runs and are not
the active full-coronary method.

It does not document the separate downstream flow or contrast simulator. When a
file below mentions resistance or hemodynamic export, it is describing the
formulas that `VascularTreeSim.jl` writes for audits or flow-ready CSVs.

## System And Equation References

- [construction/coronary-arterial-venous-construction.md](construction/coronary-arterial-venous-construction.md):
  active direct 8 um artery–vein model, equations, GPU authority boundary,
  limitations, and fail-closed gates.
- [construction/concurrent-multigpu-hierarchy.md](construction/concurrent-multigpu-hierarchy.md):
  active compact hierarchy, deterministic speculative batches, replicated
  multi-GPU capsule screens, cache validity proof, and incremental checkpoint
  format.
- [construction/full-vascular-visual-smoke-2026-07-22.md](construction/full-vascular-visual-smoke-2026-07-22.md):
  accepted bounded full-coronary visual run and independent export evidence.

- [notation-and-units.md](notation-and-units.md): coordinate system, unit
  conversions, segment/path notation, and voxel volume.
- [domain-and-sampling.md](domain-and-sampling.md): voxel-shell membership,
  target volume, equivalent supply radius, signed shell balance, and target
  sampling.
- [xcat-nurbs-surfaces.md](xcat-nurbs-surfaces.md): grouped NRB header
  metadata, B-spline basis functions, tensor-product surface evaluation,
  surface normals, and centerline/radius extraction.
- [geometric-distance-and-indexing.md](geometric-distance-and-indexing.md):
  point-to-segment distance, segment spatial indexing, and anchor projection.
- [connected-arterial-scaffold.md](connected-arterial-scaffold.md): deterministic
  assembly of selected XCAT artery centerline paths into one rooted arterial
  scaffold, with a maximum connector-gap guard and audit output.
- [territory-frontier-growth.md](territory-frontier-growth.md): weighted
  Voronoi territory, frontier selection, territory floors, adaptive branch
  caps, and stopping statistics.
- [routing-and-path-processing.md](routing-and-path-processing.md): exact route
  graph construction, shortest path objective, disabled direction-dependent
  costs, path processing, snapping, and tortuosity guards.
- [exact-routing-performance.md](exact-routing-performance.md): indexed A*,
  monotone blocked-edge reuse, exact collision-state reuse, measured speedup,
  and the evidence-based CPU/GPU boundary.
- [murray-law-diameters.md](murray-law-diameters.md): Murray diameter law,
  piecewise proximal/distal exponent, terminal capacity, root capacity, and
  branch angle.
- [hydraulic-costs-and-guards.md](hydraulic-costs-and-guards.md): Poiseuille
  resistance, hydraulic candidate score, and growth-time rejection guards.
- [terminal-subdivision-and-beds.md](terminal-subdivision-and-beds.md): binary
  and demand-conditioned terminal subdivision, child lengths, clipping, L/D
  splitting, streamed export, and collapsed terminal beds.
- [capacitated-demand-assignment.md](capacitated-demand-assignment.md): hard
  inverse-Murray quotas, Euclidean deferred acceptance, exact k-nearest
  preferences, the construction-radius invariant, and territorial projection.
- [final-terminal-coverage.md](final-terminal-coverage.md): why final 8um
  coverage must use the final terminal count in the equal-volume supply-radius
  equation, not the coarser routed scaffold count.
- [final-geometry-coverage-audit.md](final-geometry-coverage-audit.md):
  independent p95 audit of the exported final arterial CSV against sampled
  target tissue points.
- [topology-and-flow-export-equations.md](topology-and-flow-export-equations.md):
  topology metrics, Strahler order, path audits, equivalent resistance diameter,
  and gravity head export.
- [input-parameters-vs-derived-relations.md](input-parameters-vs-derived-relations.md):
  what is supplied as input versus what is derived mathematically by the model.
- [equation-index.md](equation-index.md): short cross-reference list of the
  main equations.
- [model-contract-and-acceptance.md](model-contract-and-acceptance.md):
  fail-closed invariants and the acceptance checklist for a serious run.
- [assumption-register.md](assumption-register.md): classification of supplied
  inputs, derived equations, numerical approximations, empirical hypotheses,
  and unsupported claims.

## Run Reports

Run-specific analyses, diagnoses, and validation evidence are kept separately
in [runs/](runs/README.md). They document particular executions and are not part
of the system equation reference.

## Source Files Covered

The main implementation files behind these notes are:

- `src/domain_builder.jl`
- `src/nrb_parser.jl`
- `src/centerline.jl`
- `src/segment_index.jl`
- `src/graph_routing.jl`
- `src/growth_tree.jl`
- `src/growth_engine.jl`
- `src/flow_export.jl`
- `examples/right_leg_xcat_50um_gpu.jl`

## High-Level Model Statement

The simulator is a mechanistic, rule-based vascular growth model. It does not
learn vessel geometry from data. Its predicted branches are generated by
combining:

1. A supplied anatomical domain and supplied fixed seed vessels.
2. A metric assignment of tissue targets to candidate trees.
3. Shortest feasible paths through a voxel route graph.
4. Murray-law diameter updates from downstream terminal count.
5. Optional hydraulic penalties based on Poiseuille resistance.
6. Topological and geometric guards that reject routes violating configured
   mathematical constraints.

Input anatomy, fixed arteries, fixed veins, target counts, terminal diameters,
and run-size settings are not inferred by the equations below. They are inputs
to the simulator.
