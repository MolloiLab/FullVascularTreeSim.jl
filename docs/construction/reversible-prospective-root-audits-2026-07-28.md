# Reversible Prospective-Root Audits

Date: 2026-07-28  
Status: local and remote CPU equivalence gates passed; one-GPU timing pending  
Scope: root-level, one-generation feasibility certification in prospective
hierarchical construction

## Problem isolated from the 512-bed coronary trace

For a nonterminal fixed-XCAT root candidate, the constructor proves that the
proposed parent can emit two immediate Murray-sized daughters before it accepts
that parent. The proof itself is necessary: accepting a large proximal branch
that cannot leave its connected lumen would create an unusable topology and
defer failure to a later generation.

The former implementation made a complete `GrowthTree` copy and rebuilt a
complete `SegmentSpatialIndex` for every candidate branchpoint. A rejected
cluster can examine eight fixed anchors and as many as 64 branchpoints per
anchor, or 512 otherwise-independent copies of the same immutable fixed tree.
The 2026-07-28 one-GPU trace showed this repeated depth-one audit, rather than a
flow law or a GPU collision kernel, dominating proximal root planning.

This was a computational redundancy. It was not evidence that a clearance,
Murray, domain, or outlet-access constraint should be relaxed.

## Exact transaction

Let the immutable accepted root-planning state be

\[
S=(T,I,R),
\]

where \(T\) is the tree, \(I\) is its spatial index, and \(R\) is the vector of
finite obstacle radii together with its exact cached maxima. Let
\(S\oplus P\) denote appending prospective parent path \(P\). The accepted
predicate remains

\[
A(P)=\operatorname{Depth1Exact}(S\oplus P),
\]

using the same daughter diameters, finite-radius capsule checks, connected-lumen
exit rule, outlet-access checks, domain checks, GPU-conservative screening, and
exact CPU decisions as before.

Each logical route worker now owns one private scratch state. After evaluating
the predicate it applies a rollback map \(\rho\) with the invariant

\[
\rho(S\oplus P)=S.
\]

The inverse is constructive:

1. Restore the exact tree-array lengths, affected parent/child links, split
   segment endpoint, terminal-count prefix, and any snapshotted diameters.
2. New segment identifiers are appended monotonically. In every spatial cell
   they touch, those identifiers therefore form a suffix. Reconstruct only the
   touched cells from the stored candidate AABBs, pop that suffix, and shorten
   the structure-of-arrays coordinate vectors.
3. Restore the split segment's original endpoint coordinates in the index.
   Its original cell membership was never removed; the temporary split only
   shortened it, so that membership stayed conservative throughout the audit.
4. Shorten the private collision-radius vector and restore its two exact
   pre-transaction maxima.

The index is built with the whole voxel-domain reserve. If a future route falls
outside that reserve and forces `update_segment_index!` to return a new index,
the restored tree is reindexed exactly and a fallback counter is incremented.
That path is safe but should remain zero for a domain-contained construction.

## Concurrency and determinism

Scratch ownership follows the logical route-worker identifier, not
`Threads.threadid()`, because Julia tasks may migrate. Worker groups are
disjoint across simultaneous anatomical root territories. An `in_use` guard
makes accidental aliasing a hard failure.

Candidate results are still collected in fixed anchor order and receive serial
identifiers only after all anatomical territories have been flattened in their
deterministic order. A GPU result remains a conservative rejection screen; an
exact CPU predicate retains authority to accept geometry.

This optimization introduced algorithm version 35 and depth-one policy v5.
Those identifiers described the unchanged accepted candidate set and exact
predicate at that stage, so its hash-verified root-territory shards remained
valid. The later bounded-route-graph and conflict-search change advances the
active algorithm to version 37; the reversible audit proof here is unchanged.
Runtime logs separately report transaction audits, scratch instances, and
unexpected reindex fallbacks.

The 512-bed launcher can seed a fresh output from a prior `checkpoints/`
directory without modifying the source run. It accepts only an existing path
under the Artin allocation, refuses an output nested inside the seed, requires
at least one file, copies with `--no-clobber`, and records the source path, file
count, and aggregate SHA-256 digest. The simulator then performs its ordinary
contract and per-shard hash validation. This is provenance-preserving restart,
not trust in an unchecked serialization.

## Complexity

For \(C\) candidate branchpoints, \(W\) active workers, accepted-tree size
\(|S|\), and candidate suffix sizes \(|P_i|\), the eliminated setup work is

\[
O(C|S|)\quad\longrightarrow\quad
O(W|S|)+O\!\left(\sum_i |P_i|\right).
\]

The exact geometric audit cost is unchanged. This distinction matters: no
speedup is claimed until a controlled one-GPU benchmark measures it, and no
physical rule is traded for runtime.

## Scientific boundary

This optimization adds no biological assumption. In particular, it does not
change:

- the distal or proximal Murray exponent;
- the prescribed 8 um terminal diameter;
- finite-radius artery/vein/self-clearance;
- connected-parent exit and no-re-entry topology;
- fixed-XCAT geometry or the derived voxel-ingress envelope;
- terminal ownership, p95 calculation, or the closed perfusion graph; or
- exact serial topology/Murray authority.

It also performs no post-construction relocation, pruning, subdivision, or
repair. A candidate that failed before must fail for the same reason after the
change, subject only to discovering an implementation defect through the new
equivalence tests.

## Validation gates

Implemented regression coverage proves repeated split and vertex transactions
restore:

- every `GrowthTree` field;
- every spatial-index geometry array and every cell membership list;
- obstacle radii and both cached maxima;
- checkpoint/resume output; and
- serial versus concurrent accepted construction geometry.

The focused prospective-construction suite passes 491/491 assertions with one
and four local threads and 491/491 with four remote CPU threads while CUDA is
explicitly hidden. After adding the independent zero-allocation traversal
regression, the complete local suite passed 21,048/21,048 assertions. After
adding the bounded-local graph and exact self-clearance conflict-search
regressions, the complete version-37 local suite passes 21,070/21,070
assertions in 3m27.4s with `CUDA_VISIBLE_DEVICES=-1`.
Release still requires the one-GPU timing/accuracy comparison. The production
claim remains pending until that gate and the independent export audit pass.
