# Bounded Local Routing And Exact Self-Clearance Search

## Status and scope

This document records the diagnosis and construction change made after the
single-GPU `v19` 512-bed coronary diagnostic. It changes the discrete search
space and the way a finite-radius route is selected. It does **not** relax the
myocardial domain, Murray diameters, same-network clearance, artery/vein
clearance, reserved-outlet access, fixed XCAT geometry, terminal coordinates,
or serial CPU acceptance predicates.

The active route-graph cache schema is 3 and the planned-hierarchy checkpoint
algorithm is 37. Old graph caches and root/construction checkpoints fail their
contracts and are not reused.

## Exact diagnosis

The `v19` run stopped at RCA prescribed outlet 131. Eight fixed-segment anchor
candidates were rejected by the exact path self-clearance audit. The repeated
conflict was

\[
d_{\mathrm{centerline}}=622.1646\ \mu\mathrm{m}
< d_{\mathrm{required}}=662.7534\ \mu\mathrm{m},
\]

an overlap of 40.5888 um. The topological separation was 1326.6499 um, so no
connected-lumen allowance applied. Rejecting that path was correct.

The apparently malformed jump was not a cache splice. Both endpoints were
adjacent nodes in the persisted global route graph:

\[
p=(14.9889587,22.1106238,30.3202200)\ \mathrm{cm},
\]

\[
q=(12.9089587,24.3106238,28.2402200)\ \mathrm{cm},
\qquad \|p-q\|_2=3.6732547\ \mathrm{cm}.
\]

The sparse fallback in `build_domain_graph` requested the 26 nearest legal
points without a distance bound. A thin shell can have fewer than 26 local
block representatives, so the search expanded until it found distant visible
points elsewhere in the myocardium. Exact domain traversal made each chord
centerline-legal, but the chords defeated the declared 1.6 mm graph locality
and allowed an embedded shortest path to cross an earlier part of itself.

An independent audit of the preserved graph found:

| Quantity | Old graph |
|---|---:|
| Nodes | 88,016 |
| Undirected edges | 1,289,673 |
| Median edge length | 2.561250 mm |
| p95 edge length | 3.709447 mm |
| p99 edge length | 5.011986 mm |
| Maximum edge length | 56.182560 mm |
| Edges longer than 10 mm | 1,394 |

The failure was therefore a search-space locality defect, not evidence that
coronary vessels should overlap or that their radii should be reduced.

## Bounded block-local base graph

For blockwise sampling, there is exactly one initial representative in every
occupied `B x B x B` voxel block. The base graph now considers only the at most
26 representatives in face-, edge-, or corner-adjacent blocks. A candidate
edge is retained only if the exact voxel traversal accepts its complete
centerline. The existing constructive six-face quotient algorithm then inserts
the voxel-local paths needed to make the graph inherit the complete tissue
component.

Let the voxel spacing be `h=(h_x,h_y,h_z)`. Representatives of adjacent blocks
can differ by at most `(2B-1)h_i` on coordinate `i`. Every base edge therefore
obeys the finite geometric bound

\[
\ell_e \le
\sqrt{\sum_{i=1}^{3}((2B-1)h_i)^2}.
\]

For `B=4` and isotropic `h_i=0.04 cm`, the conservative bound is 4.8497 mm.
Topology-augmentation edges join same-voxel or face-adjacent voxel centers and
are more local. No requested neighbor count can force a longer chord.

On the preserved 4,251,593-voxel heart mask, the new graph audit produced:

| Quantity | Bounded graph |
|---|---:|
| Connected components | 1 |
| Nodes | 88,062 |
| Undirected edges | 859,842 |
| Median edge length | 2.262742 mm |
| p95 edge length | 2.771281 mm |
| p99 edge length | 2.771281 mm |
| Maximum edge length | 2.771281 mm |
| Edges longer than 10 mm | 0 |
| Exact voxel-domain violations | 0 |

This removes about one third of the graph edges as well as all unbounded
chords. The observed 3.25 s local build time is diagnostic evidence, not a
portable production timing claim.

## Why ordinary A* is insufficient

For graph edge `e`, ordinary lazy A* can decide whether `e` intersects the
accepted tree or an external artery/vein because that predicate depends on the
immutable search snapshot. Self-clearance is different: whether `e` is legal
depends on the other edges already in the same proposed path. Keeping only one
distance label per graph node is not generally complete for this history
constraint.

The simulator therefore retains ordinary A* as the lower-level shortest-path
solver and adds exact conflict-based search only when the selected path folds
onto itself.

## Conflict-based finite-radius search

A complete connector route is represented by discrete primitives:

- one selected off-graph source connector;
- each selected undirected global graph edge; and
- one selected terminal connector, including its local refinement path.

The CPU constructs the exact raw polyline and applies the existing
finite-radius self-clearance predicate. Suppose the first violation identifies
primitives `a` and `b`. Any feasible route in this discrete search space must
omit `a` or omit `b`; retaining both reproduces the same two physical
centerlines. The conflict node is therefore split into two children:

\[
C_a=C\cup\{a\ \mathrm{forbidden}\},\qquad
C_b=C\cup\{b\ \mathrm{forbidden}\}.
\]

For a source or terminal connector, “forbidden” removes that portal candidate.
For a graph primitive, it removes that undirected edge. Each child invokes the
same obstacle-aware A* and GPU broad phase, followed by exact CPU edge checks.

### Optimality on the finite graph

For constraint set `C`, let `L(C)` be the objective of its exact shortest A*
route. It is a lower bound on every feasible route satisfying `C`. Search nodes
are popped in increasing `(L(C), deterministic_constraint_hash)` order.

If a popped path has conflict `(a,b)`, every feasible descendant lies in
`C_a` or `C_b`. Thus the two children cover the feasible subset of the parent.
By induction over conflicts, the frontier covers every feasible route excluded
by no earlier solution. The first conflict-free path popped is consequently the
minimum-objective self-clear route on this finite connector graph.

Production sets a deterministic limit of 256 popped conflict states per route.
This is a computational bound, not a physical tolerance. Reaching it returns no
route and records `self_clearance_state_limit`; it never authorizes an
overlapping vessel.

## No lossy compression of exact outlets

An exact prescribed-outlet route now commits the raw selected source connector,
graph polyline, and terminal connector. It is not subsampled, smoothed, or
prefix-shortcut after conflict search. Segment densification only subdivides
those same straight pieces and does not move the centerline. This makes the
polyline proved by conflict search identical to the polyline checked by serial
precommit.

Nonterminal parent routing can still use the existing bounded waypoint
preparation, but every resulting candidate remains subject to exact domain,
same-tree, cross-network, outlet-access, and self-clearance rejection before
mutation.

## Determinism, GPU authority, and concurrency

Constraint sets are SHA-256 keyed from sorted source, goal, and edge exclusions.
The conflict frontier uses objective then key ordering. Physical blocked edges
proved by the CPU remain safe to share within an immutable routing context.

GPU kernels continue to perform conservative batched capsule screening. A GPU
negative can eliminate exact CPU work only under its inflated guard; a positive
falls back to the CPU. Conflict identification, branch generation, final route
choice, topology mutation, Murray authority, and final network audit remain on
the CPU.

The code and real-mask graph audit in this change were run locally without a
GPU. Any subsequent shared-host validation must expose exactly one immediately
preflighted idle physical GPU and verify its NVML/CUDA UUID identity.

## Validation evidence

- The sparse 120-voxel corridor regression proves that asking for 26 neighbors
  produces only the two adjacent block edges; no distant fill edges appear.
- A crossing-path regression proves ordinary A* selects the shorter crossing,
  conflict search finds the longer self-clear alternative, and a one-state
  limit fails closed.
- The construction-policy and prospective-hierarchy focused suite passes 562
  assertions after the change (66 plus 496).
- The complete version-37 local suite passes 21,070/21,070 assertions in
  3m27.4s with
  `CUDA_VISIBLE_DEVICES=-1`; no GPU was visible to the test process.
- The real heart graph is one connected component and every retained edge
  passes exact voxel traversal.

Full remote CPU equality, a fresh single-GPU 512-bed run, closed-flow audit,
and coverage results remain required before this change can be called a
production result.

The branching construction remains in the CCO lineage. The discrete conflict
split is adapted from the optimal-search principle in
[Sharon et al. (2015)](https://doi.org/10.1016/j.artint.2014.11.006); it is an
algorithmic precedent, not a biological growth law.

## Scientific boundaries

- Local graph connectivity improves route-search fidelity; it does not make an
  unobserved coronary branch subject-specific ground truth.
- Conflict-based search is exact for the materialized connector graph up to its
  fail-closed state bound. It is not a global simultaneous optimum over all
  arterial and venous trees.
- A 0.5 mm p95 support target measures homogenized perfusion support against
  independent tissue quadrature. It is not 0.5 mm vessel-location error.
- The capillary exchange network remains a documented reduced-order closed
  perfusion model unless explicit capillary centerlines are independently
  generated and validated.
