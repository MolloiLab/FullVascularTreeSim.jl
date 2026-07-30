# GPU conflict-wave routing for the global coronary hierarchy

Date: 2026-07-29  
Status: implemented with CPU regression coverage. The positive-radius domain
kernel has passed on the single approved lab GPU; end-to-end routed execution
on that GPU remains a release gate.

## Scope

This is the production fallback backend for hierarchy edges whose direct
finite-radius capsule is rejected. It replaces one A* invocation per edge with
bulk, resident six-face voxel fields and never mutates an accepted tree until
the complete straight/routed hierarchy has one final certificate.

The method changes construction, not completed geometry. It does not move,
prune, smooth, or repair a vessel after commit.

## Resident route state

One construction epoch uploads the compact myocardial foreground once:

- dense voxel-linear to active-voxel identifiers;
- the active-voxel inverse permutation;
- a symmetric six-transition enable mask;
- two frontier buffers, hop labels, deterministic predecessors, and scalar
  frontier/certificate counters.

Every initial route and reroute color changes only the source identifiers and,
when exact failures have accumulated, the transition-enable mask. This follows
the bulk-synchronous frontier design used in GPU graph traversal rather than a
CPU loop that launches independent graph searches. See Merrill, Garland, and
Grimshaw, *Scalable GPU Graph Traversal* (PPoPP 2012), and Wang et al.,
[*Gunrock: GPU Graph Analytics*](https://arxiv.org/abs/1701.01170).

For an enabled unweighted graph, CUDA computes integer hop labels. A second
device kernel checks every enabled-neighbor Bellman inequality and chooses the
smallest active identifier among all neighbors at distance `d-1`:

```math
d(v) \le d(u)+1,\qquad
p(v)=\min\{u:(u,v)\in E_{\mathrm{enabled}},\ d(u)=d(v)-1\}.
```

Integer comparison makes this independent of floating-point scheduling.
Production avoids a serial six-neighbor scan over the entire myocardium after
every field. The CPU still revalidates every predecessor transition actually
used by a proposed route: active identifiers must be six-face adjacent, the
transition must be enabled, and its label must decrease by exactly one. The
continuous connector, domain, and capsule certificates remain separate and
mandatory. Release validation compares complete GPU labels and predecessors to
the full CPU reference; the production shortcut changes verification work, not
the geometry acceptance predicate.

## Prescribed-source ownership

A single multi-source field can lead a goal to the wrong hierarchy parent. Such
a path is never accepted. The desired and winning sources become an edge in a
deterministic conflict graph. Greedy source coloring separates every known
competitor and solves one field per color. Any incomplete coloring round must
add a previously absent source-conflict edge, so the process has finite
combinatorial progress. Explicit color and field bounds fail closed.

## Exact mixed certificate

Raw voxel paths are packed in flat `Int32` arrays with `Int64` offsets.
Line-of-sight compression proposes pointer-doubling shortcuts in large batches.
Each proposed chord is screened against the voxel domain, immutable XCAT
capsules, protected artery/vein outlets, and accepted straight hierarchy
capsules. The final mixed hierarchy is then flattened and checked for:

1. complete positive-radius capsule containment in the declared voxel mask;
2. finite-radius clearance from immutable obstacles;
3. connected-lumen angle/arclength feasibility at shared topology vertices;
4. every nonincident same-network capsule conflict; and
5. stable hierarchy topology identities.

GPU broad-phase negatives are conservative. CPU Float64 segment-distance and
connected-lumen predicates decide every broad-phase positive. No tree mutation
occurs before all five gates pass.

## Shortcut rollback before rerouting

An invalid compressed chord does not prove that its raw voxel path is invalid.
The first response is therefore route-local rollback: every routed hierarchy
edge selected by the exact conflict record is restored to its uncompressed
path, and the complete mixed certificate is recomputed. This avoids discarding
a feasible path merely because an aggressive shortcut crossed anatomy or
another lumen.

## Deterministic reservation and reroute waves

If raw geometry still fails, the exact certificate determines which routed
edge yields:

- a routed edge yields to an accepted straight edge;
- for two routed edges, the larger stable hierarchy-edge identifier yields;
- a self-conflicting route reroutes itself; and
- a straight--straight failure is an invariant violation, because the global
  prospective straight batch was required to be conflict-free.

Pairwise conflicts use the exact closest points as route localizers. Domain or
immutable-obstacle screening identifies a failed primitive rather than a
unique contact point, so that primitive's midpoint is used only as a
deterministic localization surrogate. For each yielding route, the enabled raw
voxel transition closest to its localizers is removed. All yielding routes are
then solved together on the resident GPU graph.

Let `E` be the finite six-face edge set and `F_k` the forbidden set after wave
`k`. Every unsuccessful wave removes a transition on each currently proposed
failed route, and a proposed route cannot contain an already forbidden
transition. Therefore

```math
F_k \subsetneq F_{k+1} \subseteq E.
```

The algorithm terminates with either a fully certified mixed hierarchy, an
unreachable prescribed pair, or the explicit reroute-wave bound. It may
conservatively reject a discretely feasible multicommodity solution, but it
cannot accept an overlap or domain failure. It does not claim a globally
minimum multicommodity routing solution.

## Biological and physical boundary

The global binary hierarchy retains serial Murray/topology authority. For
terminal load `n` and terminal diameter `d_t`, the resolved hierarchy diameter
continues to follow the declared scale-dependent Murray relation; routing does
not change `n`, the exponent, or a junction's convex minimum-work problem.

Arterial and venous conducting graphs remain directed trees between fixed XCAT
trunks and paired distal interfaces. Physiological closure is supplied by the
explicit arteriolar--capillary--venular exchange graph, not by inserting
nonphysiological cycles into a Murray load tree. This matches the separation of
epicardial, transmural/perfusion, and capillary subnetworks used in the
[full porcine coronary reconstruction](https://pmc.ncbi.nlm.nih.gov/articles/PMC2957345/)
and the fixed-major-vessel plus synthetic-distal approach used for the
[4-D XCAT coronary model](https://pmc.ncbi.nlm.nih.gov/articles/PMC3169781/).

## Positive-radius route-domain integration

The domain gate now checks the swept capsule rather than only the centerline.
Raw six-face paths are screened before compression. Exact failures isolate
unsafe voxel transitions within bit-identical Murray-radius classes and are
propagated only to larger radii, where infeasibility is monotone. A proximal
failure therefore cannot erase a valid distal route. Affected classes rerun as
GPU field batches; endpoint connectors, compressed chords, and the final mixed
hierarchy receive the same finite-radius predicate. The proof and real-heart
kernel measurements are in
[radius-aware-voxel-domain-2026-07-29.md](radius-aware-voxel-domain-2026-07-29.md).

## Current evidence

- CPU route-field, transition-mask, alternate-route, shortcut rollback,
  conflict-wave, mixed-capsule, one-shot materialization, Murray, and hierarchy
  tests pass locally.
- The synthetic conflict-wave test places an immutable sphere across the
  deterministic shortest raw path. The exact mixed certificate rejects it, a
  current transition is forbidden, and the next batched field returns a fully
  certified alternate route.
- The radius-conditioned construction regression places a lumen-invalid but
  centerline-valid shortest path beside an illegal voxel. The intrinsic
  radius mask removes it and the alternate mixed hierarchy passes.
- The real-heart positive-radius kernel matched exact CPU decisions for all
  859,842 saved coarse route edges, including 44,829 rejected 4 µm-radius
  chords. End-to-end routed execution and production timing must still pass on
  the one UUID-approved lab GPU before a readiness claim is made.
