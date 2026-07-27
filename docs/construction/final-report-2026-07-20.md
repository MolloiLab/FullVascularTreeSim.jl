# Direct Construction Refactor Report

> Historical baseline. The 2026-07-21 construction upgrade replaced the
> reference volume-only ranking with normalized Murray minimum work and added
> bounded analytic branchpoint optimization. The no-post-processing contract
> in this report remains active.

## Decision

VascularTreeSim now has one active model: direct constrained arterial
construction at the requested terminal diameter. A completed tree is never
repaired, relocated, pruned, subdivided, or replaced by generated terminal-bed
geometry. Read-only audits may reject a run but cannot mutate it.

## Removed

- post-growth terminal subdivision and streamed subdivision export;
- demand-owner reassignment and recursive demand-tree routing;
- capacity-repair frontiers, growth closure, and route-repair launchers;
- terminal-snap endpoint retry after a failed transaction;
- predicted-leaf extension that moved an existing terminal;
- cross-chunk subdivision clearance tools and tests;
- legacy launcher settings that could reactivate retired behavior.

`flow_export.jl` is now an export and diagnostic module rather than a second
geometry generator.

## Active Construction Rule

Each successful transaction adds exactly one terminal. It selects a demand
frontier, constructs feasible route candidates, compares the nearest anchor and
optional comparable-scale predicted anchors, minimizes incremental vascular
volume, revalidates continuous geometry, propagates Murray counts and
diameters, and atomically commits the branch.

The comparable-scale rule is part of ordinary construction. It is not invoked
after failure to alter an accepted tree.

## Reuse

`ConstructionConfig` moves objective, anchor policy, route settings, graph
quality guards, GPU mode, collision offload, and speculative batch size into a
TOML `[construction]` table. The generic runner consumes the table without
organ-specific code changes. Organ adapters are responsible only for supplied
anatomy, domain, and demand samples.

## Grounded Components

- Euclidean point/segment and segment/segment distance;
- finite-radius capsule exclusion;
- rooted binary topology and exact terminal-count conservation;
- fixed-anatomy interval and diameter preservation;
- Murray diameter propagation under declared exponents;
- Poiseuille resistance diagnostics under declared fluid assumptions;
- shortest paths on the declared admissible route graph;
- a declared construction objective among evaluated feasible anchors (volume
  in this historical baseline; normalized minimum work in the active model);
- deterministic serial commit with conservative GPU broad phases.

## Inputs And Unvalidated Hypotheses

- terminal diameter and requested terminal count;
- tissue demand distribution and equal-flow terminal units;
- distal/proximal Murray exponents and transition diameter;
- binary topology;
- route mask, graph resolution, and sampling quadrature;
- comparable diameter/length ratios and candidate count;
- supplied fixed-vessel capacity interpretation;
- all morphology not measured from the subject, including branch angles,
  asymmetry, lengths, and tortuosity distributions.

These are visible model inputs, not mathematical consequences.

## GPU Status

GPU acceleration covers distance scans, collision broad phases, unchanged
obstacle screens, proposal conflict matrices, and speculative proposal batches.
Exact topology mutation and post-Murray acceptance remain serial. A* routing
and anchor optimization are still CPU work, so the constructor is GPU-assisted,
not yet fully GPU-resident.

## Validation

- Julia package and CUDA extension precompile successfully.
- Right-leg and generic coronary examples parse successfully.
- Maintained shell launchers pass `bash -n`.
- Full Julia suite: 3,489 passed, 0 failed in 5m36s on the local CPU machine.
- The suite includes synthetic cube, sphere, and 400-terminal cylinder builds,
  fixed-anatomy invariants, exact spatial-index comparisons, Murray capacity,
  serial/speculative equivalence, and transaction rollback.
- CUDA runtime execution was not tested locally because this machine has no
  functional CUDA device.
- Two standalone optional CSV-audit tests were not run because the available
  Python runtimes do not include SciPy. They are read-only and are not part of
  the Julia construction acceptance suite.

## Recommendation

The best next algorithm is hierarchical demand-partitioned CCO:

1. recursively divide connected tissue demand into capacity-balanced child
   territories;
2. solve each bifurcation location and two child routes jointly under volume,
   domain, finite-radius, and Murray constraints;
3. construct independent subtrees in large GPU batches;
4. merge only nonconflicting subtree transactions through the exact authority;
5. calibrate demand, exponents, lengths, asymmetry, and angles against measured
   right-leg morphometry before a production claim.

This design removes repeated global nearest-tree searches, creates stable GPU
work units, and determines branch structure from an explicit optimization
problem. It should be implemented and compared against the current direct
constructor on a semi-heavy lab-GPU batch before another 20-million-terminal
run.
