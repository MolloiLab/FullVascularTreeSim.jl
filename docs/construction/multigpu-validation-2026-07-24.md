# Concurrent Multi-GPU Validation — 2026-07-24

> **Historical validation only:** this experiment intentionally exercised the
> portable multi-device implementation. It is not authorization for current
> shared-host jobs. The operative rule is exactly one immediately checked idle
> GPU per run, bound by PCI-bus index and UUID.

## Status

The concurrent prospective-construction implementation passed bounded CPU and
four-GPU correctness tests. These results validate the concurrency contract,
GPU replication and dispatch, deterministic exact CPU authority, route caches,
and incremental checkpoint reconstruction on the tested cases. They do not
establish production throughput or a production ETA for the full 8 um coronary
arterial/venous construction.

## Compute and storage controls

Validation ran through SSH on the shared Molloi Lab system. Immediately before
the CUDA tests, the approved physical devices were checked with `nvidia-smi`.
Physical GPUs 0, 2, 3, and 4 were idle RTX 4090 devices (14 MiB reported in use
and 0% utilization); physical GPU 1, the shared RTX A2000, was excluded. Julia
therefore saw the approved devices as logical devices 0 through 3 via:

```text
CUDA_VISIBLE_DEVICES=0,2,3,4
```

All remote project and validation output remained under:

```text
/media/molloi-lab/2TB4/Artin/full_vascular_heart_8um
```

No file was deleted. The Artin allocation measured approximately 77 GB before
validation, below the declared 200 GB cap.

## Four-GPU collision-pool result

The checked-in validator `scripts/validate_multigpu_collision_pool.jl` created
one persistent collision-state replica on each visible device, exercised 32
concurrent near/far capsule-query batches, replicated a committed-tree update,
and screened an external arterial/venous obstacle pool. It reported:

```text
MULTIGPU_POOL_PASS replicas=4 concurrent_tasks=32 devices=CuDevice(0),CuDevice(1),CuDevice(2),CuDevice(3)
```

This validates device ownership, deterministic round-robin dispatch, concurrent
calls, replica update propagation, and the external-network screening path. It
does not measure scaling efficiency at production obstacle counts.

## CPU-versus-four-GPU hierarchy result

The checked-in validator `scripts/validate_multigpu_hierarchy.jl` constructed
the same bounded prospective hierarchy twice: once with CPU screening and once
with four replicated GPU screens. An immutable external venous obstacle forced
graph routing and GPU edge screening. The validator required exact equality of
vertex coordinates, segment endpoints, topology, and Murray diameters. It
reported:

```text
MULTIGPU_HIERARCHY_PASS segments=45 terminals=8 batches=4 gpu_pairs=18 prepare_seconds=0.258228252 commit_seconds=0.030880449
```

The equal outputs show that, for this case, device completion order did not
change morphology and the GPU broad phase agreed with the serial exact
authority. Eighteen screened pairs are sufficient to exercise the path but are
not a production workload.

## Local deterministic and checkpoint tests

The local targeted suites passed:

| Test group | Passed |
|---|---:|
| Construction policy | 50 / 50 |
| Prospective hierarchical construction | 95 / 95 |
| Explicit arterial/venous network and configuration tests | 86 / 86 |
| Reviewed growth correctness regressions | 133 / 133 |
| Tapered frontier distance refresh | 11 / 11 |
| Flow exports | 115 / 115 |
| Transactional growth and fixed-anatomy invariants | 116 / 116 |
| Spatial acceleration exactness | 2,883 / 2,883 |

The hierarchy suite additionally demonstrated:

- one shared site permutation with disjoint compact child ranges;
- deterministic conflict deferral and serial revalidation;
- successful-route and proved-failure cache reuse;
- schema-5 dynamic checkpoints that contain neither the full tree nor an eager
  pending-cluster hierarchy;
- SHA-256-checked base, append-delta, and permutation shards; and
- exact reconstruction and continuation from the final checkpoint.

## Acceptance boundary

The implementation is ready for a bounded XCAT scale benchmark, not yet for an
unattended full 8 um production declaration. The next gate is an actual heart
run large enough to saturate all four GPUs and report, separately:

1. proposal preparation throughput and batch occupancy;
2. GPU pairs screened per second and exact-CPU fallback fraction;
3. conflict and serial-revalidation deferral fractions;
4. A* success/failure cache hit rates;
5. checkpoint bytes and seconds per accepted segment; and
6. end-to-end wall time, peak host RAM, and per-device peak memory.

Only those measurements can support a nonlinear production ETA. Any visual or
partial tree from that benchmark remains diagnostic until the complete
validation contract passes.
