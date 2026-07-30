# Full-Vascular 512-Bed Benchmark — 2026-07-27

> **Historical compute note:** this dated run used multiple devices under the
> policy in force for that experiment. It is retained as evidence and does not
> authorize current shared-host work to use more than one GPU. Current runs
> must bind exactly one immediately checked idle GPU by PCI-bus index and UUID.

## Status

This benchmark is an **accepted 512-bed diagnostic, not production-scale
validation**. Direct prospective construction completed 512 arterial and 512
venous prescribed terminals without post-construction geometry modification.
The independent export audit accepted all topology, terminal assignment,
exchange-gap, and predicted cross-network capsule predicates. A combined
geometry/topology CSV and interactive visual are available.

The benchmark exposed three independent facts:

1. every network passed the declared 12 mm p95 gate; the earlier 19 mm maximum
   gate remains unsupported and is deliberately diagnostic-only in this run;
2. bounded stride-1 refinement closes the demonstrated coarse terminal-route
   gap while retaining the original 1.5 mm portal limit and exact predicates;
3. sparse fixed-vein root discovery, not descendant construction, remains the
   dominant runtime bottleneck.

## Immutable inputs and compute controls

All runs used the copied XCAT heart input
`input/vmale50_heart.nrb`, SHA-256
`6a082f348528320e6151f65384acf0fe66b48e7095ebd510e342c8a1aa07de75`.
The final run used configuration SHA-256
`c32d7b9d052197e3900fb2ebbf424e6eaf57a4a43bb5cb5e49db9e5a8a01ea1d`
and planned-hierarchy source SHA-256
`f36eeb6f66478727501d4bd3f7f7a7e9985dad2457d902c3a4e8a6bc3726dab6`.

Immediately before the final run, physical GPUs 0, 2, 3, and 4 were each idle
RTX 4090 devices with 22,676 MiB reported free and 0% utilization. Physical
GPU 1, the shared RTX A2000, was excluded. The Artin allocation used
80,150,168 KiB before launch; the filesystem reported 168,322,980 KiB free.
All writes remained below
`/media/molloi-lab/2TB4/Artin/full_vascular_heart_8um`. No file was deleted.

## Run ledger

| Output stamp | Contract | Wall time | Result |
|---|---|---:|---|
| `20260727_111914` | p95 <= 12 mm and max <= 19 mm | 3m57.61s | Rejected at LCX independent coverage |
| `20260727_112500` | p95 gate; max recorded | 31m bounded stop | No venous root before interrupt; profile identified fixed-XCAT exit capsule hot path |
| `20260727_120456` | p95 gate; max recorded | 19m00.91s | Venous roots found; rejected by an invalid Euclidean prefix shortcut across the nonconvex domain |
| `20260727_123732` | p95 gate; max recorded | 19m55.82s | Previous defect passed; rejected by zero admissible coarse-graph terminal goals for one venous endpoint |
| `20260727_152843` | p95 gate; max recorded; route policy v17 | 19m50.26s | Completed 1,024 prescribed endpoints; independent export audit accepted |

The final run directory is:

```text
/media/molloi-lab/2TB4/Artin/full_vascular_heart_8um/output/coronary_full_vascular_benchmark_512_20260727_152843
```

It occupies 76,208 KiB. The original launcher exit status is 1 because the
remote fork was missing its tracked export-audit script after construction had
already completed. The script was restored, the optional-viewer audit contract
was corrected, a non-overwriting viewer was generated from the exported CSV,
and the independent audit then returned `accepted`. The launcher failure is
retained in its manifest rather than rewritten; `validation_report.toml` is the
post-run acceptance record.

## Measured construction timing

The accepted run began at 15:28:43. Julia reported 1,050.30 s of coupled
construction and export work and 1,187.40 s of runner time; `/usr/bin/time`
measured 19m50.26s wall time, 8.09 GiB maximum resident memory, and no swap.
Domain construction, BCC planning, the independent 100,000-point coverage
quadrature, and global route-graph construction reached the RCA root checkpoint
at 15:31:45.

| Network | Beds | Final segments | Manifest construction time | Complete checkpoint |
|---|---:|---:|---:|---:|
| RCA | 290 | 8,595 | 72.65s | 15:32:19 |
| LAD | 139 | 4,195 | 10.53s | 15:32:31 |
| LCX | 83 | 2,414 | 3.25s | 15:32:34 |
| CoronaryVenousSystem | 512 | 16,428 | 957.52s | 15:48:32 |

All arterial trees completed 512 prescribed terminals and 15,204 segments.
The accepted four-network export contains 31,632 segments. Network times
include different root counts and collision environments and are not
independent scaling samples.

Venous construction began at 15:32:34. The simultaneous two-source root
checkpoint was written at 15:47:43 after approximately 15m09s. The difficult
`dias_cor_vein1` territory produced only one feasible root plan after 456
proved route failures; `dias_cor_vein2` produced eight feasible candidates
after five failures. Root/source discovery therefore dominates this bounded
workload despite the fast concurrent hierarchy stage.

After roots, 508 venous descendant tasks completed in approximately 49 s.
The venous manifest records 48.13 s of proposal preparation, 0.52 s of serial
commit, 224 deterministic conflict deferrals, zero revalidation deferrals, and
1,685,234 GPU capsule pairs. The small commit time does not imply that physics
was moved to the GPU: exact CPU precommit remains authoritative.

The allocation-free exact line/capsule interval and per-node invariant exit
cache reduced the earlier outcome from “no venous root after more than 27
minutes” to a validated root plan in approximately 15 minutes. They preserve
the continuous capsule equations and accepted source set.

## Accuracy evidence

The accepted runtime configuration retains the 12 mm p95 gate and records the
maximum without using it as an acceptance criterion:

| Network | p95 | p95 result | Maximum (diagnostic) |
|---|---:|---|---:|
| RCA | 7.4430 mm | pass | 17.4581 mm |
| LAD | 7.9444 mm | pass | 17.3702 mm |
| LCX | 8.2524 mm | pass | 24.8135 mm |
| CoronaryVenousSystem | 6.8323 mm | pass | 20.1034 mm |

The independent export audit reconstructed all four trees from the combined
CSV and proved:

- exactly 512 arterial and 512 venous predicted terminals map one-to-one to the
  512 paired beds;
- minimum realized artery/vein endpoint separation is 0.016 mm, equal to the
  0.008 mm terminal diameter plus the declared 0.008 mm exchange gap within
  roundoff; and
- predicted cross-network capsule overlaps are zero for every network pair.

Immutable fixed-XCAT overlaps are reported separately and are not silently
reclassified as predicted collisions. The combined CSV is suitable
geometry/topology input for a FlowSim adapter. Quantitative coupled flow still
requires calibrated microvascular resistance/compliance and declared pressure
or flow boundary conditions.

For density context only, increasing paired beds from 512 to 2,545,000 changes
the ideal uniform spacing by

```math
(2{,}545{,}000 / 512)^{1/3} = 17.06.
```

Applying the ideal `N^{-1/3}` spacing law to the LCX observations gives a
diagnostic p95 of about 0.484 mm and a maximum of about 1.455 mm. This is not a
simulation result: heterogeneous territories, fixed-root geometry, exclusion
capsules, and boundary tails need not scale uniformly. It suggests that the
0.5 mm p95 objective is plausible while the 1.0 mm tail objective is not yet
supported.

## Failure diagnosis and equation-preserving corrections

### Nonconvex prefix shortcut

The `20260727_120456` run found venous roots, then rejected a depth-4 branch
because a Euclidean prefix-trimming shortcut crossed an excluded myocardial
voxel. The original voxel-graph route remained admissible. Construction now
uses the shortcut only if the same densified voxel-DDA representation used by
commit is valid; otherwise it retains the original route. This is a constrained
shortest-path correction, not a boundary relaxation. A nonconvex U-domain
regression proves the distinction.

### Terminal approach completeness

The `20260727_123732` run passed the previous failure and reached a depth-7
two-site subtree. Site 134, at
`[19.8309364963, 19.9232364651, 27.4652647858]` cm, had no admissible terminal
goal within the configured 1.5 mm coarse-graph connector bound.

Exact checkpoint replay separated the predicates:

- the prescribed endpoint itself is clear of all arterial capsules;
- four coarse graph nodes lie within 1.5 mm;
- three connector chords leave the nonconvex voxel domain;
- the one domain-legal chord is clear of the vein and all reserved outlets but
  intersects a completed arterial capsule; and
- at 1.604 mm and 1.658 mm, two graph-node connectors pass the domain,
  same-vein, outlet, and external artery/vein capsule predicates.

This proves a local coarse-route-graph approach gap rather than an infeasible
bed. Increasing the connector bound from 1.5 to 2.0 mm would make this example
pass, but that constant has no completeness proof and was not adopted.
The general solution is deterministic local graph refinement around a blocked
prescribed terminal, or an implicit fine-grid terminal connector search,
followed by the unchanged exact CPU domain and capsule predicates. Production
design should stream this local refinement rather than materialize a fine
global graph for millions of beds.

### Implemented bounded refinement

The remediation now keeps every coarse portal within the configured 1.5 mm
terminal connector radius and enumerates only base-resolution myocardial voxel
cells intersecting that closed ball. It solves a deterministic 26-neighbor
minimum-length path from each portal to the exact prescribed endpoint. The
0.4 mm lattice gives a declared maximum center discretization envelope of
`sqrt(3) * 0.2 = 0.3464` mm outside the continuous ball; the connector radius
itself is unchanged.

Before shortest-path solution, all local edges are batched through the
same-vein and external artery/vein GPU capsule screens. Concurrent proposals
rotate over all four permitted GPU replicas. Conservative device positives use
the exact CPU predicate and the complete chosen path is checked again by the
serial CPU precommit transaction. A focused blocked-chord regression proves
that the refinement finds the exact endpoint without relaxing the domain or
capsule predicates. Checkpoint algorithm version 17 invalidates older route
semantics.

## Runtime implication

A full 512-bed coupled construction is now measured at 17m30.30s inside the
runner and 19m50.26s end to end. Naively scaling the construction time by the
ratio between 5.09 million production endpoints and 1,024 benchmark endpoints
would give about 60 days. That arithmetic is neither a lower nor upper bound:
fixed root discovery may amortize, whereas routing, collision density, output,
and audits can grow superlinearly.

This single size therefore does not establish a production ETA. A credible
model requires completed benchmarks at several bed counts under the same v17
policy, plus explicit separation of root discovery, descendant preparation,
GPU screen, CPU revalidation, audit, and streamed-output scaling. The current
result establishes bounded completeness at 512 beds, not readiness for an
8-um whole-heart production tree.

## Validation performed after the fixes

Local deterministic suites passed:

| Test group | Passed |
|---|---:|
| Construction policy | 50 / 50 |
| Prospective hierarchical construction | 95 / 95 |
| Arterial/venous network and configuration tests | 102 / 102 |
| Reviewed growth correctness regressions | 133 / 133 |
| Tapered frontier distance refresh | 11 / 11 |
| Flow exports | 115 / 115 |
| Transactional growth and fixed-anatomy invariants | 116 / 116 |
| Spatial acceleration exactness | 2,884 / 2,884 |

The four-GPU hierarchy validator also passed exact CPU/GPU equality for the
complete hierarchy and for four consecutive local-refinement screens. Each
replica trial screened 434 external capsule pairs and returned identical
portal IDs, connector costs, and complete point paths.

The accepted artifacts include:

| Artifact | SHA-256 |
|---|---|
| `full_vascular_segments.csv` | `83b89784e9fcd66974260a07725f4de7a09af5c94ccbd2c91f67f964645afbcb` |
| `perfusion_beds.csv` | `ab4eefe17609f874d08d1a791bbaa11140a8929d2247adb1cab6472b0bc4004c` |
| `index.html` | `4fe535f904c9c233c17ca756bacedab9e1d4b2d65ab825029976395fa2b9a5a8` |
| `validation_report.toml` | `df798e280f08248a8eb3cc41a7c9458f13d398848f643b1464c440aac1f166a3` |

The HTML is a vessel-only visualization reconstructed from the accepted CSV;
it does not alter the tree or claim to reproduce the myocardial surface.
