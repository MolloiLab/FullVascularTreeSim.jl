# Exact GPU-assisted root-assignment factorization

Date: 2026-07-29  
Status: exact CSP foundation and continuous-port integration implemented;
historical zero-gap mode retained. Version 47 uses the same exact conflict
graph and integer objective with a declared production gap certificate; see
[certified-gap-root-assignment-2026-07-29.md](certified-gap-root-assignment-2026-07-29.md)

## Failure diagnosis

After backend-specific root certification removed 36,018 inappropriate
serial depth-one audits, the 512-bed `v42c` run planned all 112 RCA
fixed-segment territories and then spent more than six minutes in the
monolithic root selector with the approved GPU idle. The first factorized
`v43` rerun again planned all 112 territories, but its largest component still
contained all 112 groups. It was interrupted after approximately 11 min 54 s
inside recursive assignment search, after 5,684,507,809 allocations and a peak
resident set of 8,500,432 KiB. Both runs were stopped without deleting output
or checkpoints.

The original selector enumerated combinations of route alternatives across
every anatomical territory even when components were independent. The v43
shards exposed a second issue: 795 of 896 candidates had collapsed onto only
206 sampled XCAT vertices. The broad shared-anchor graph was therefore not
sparse for a numerical, rather than anatomical, reason. The exact CSP proved
the frozen candidate pool infeasible in 0.802 s after dominance and arc
consistency, before search. Continuous XCAT side-root ports now remove that
sampling artifact before routes are built; see
[continuous-xcat-side-root-ports-2026-07-29.md](continuous-xcat-side-root-ports-2026-07-29.md).

## Exact sparse conflict graph

For territory `g`, let `C_g` be its finite set of already certified root-route
candidates. Candidate `i` is a polyline capsule with radius `r_i`. Define

```math
(i,j)\in E_C
\quad\Longleftrightarrow\quad
g(i)\ne g(j)\ \land\
\left[\operatorname{dist}(P_i,P_j)
<(r_i+r_j)(1-10^{-9})\right],
```

with non-rebasable shared mutable anchors inserted as direct conflicts. `P_i`
denotes the complete piecewise-linear route, and distance is the minimum exact
Float64 segment--segment distance over both polylines.

Mutable-anchor identity is indexed separately from route geometry. This is
necessary because two continuous ports on one fixed segment can have disjoint
AABBs but are still coupled under hard fixed-capacity semantics. Under
measured-resistance semantics, two distinct certified points on one fixed XCAT
segment may be rebased during serial commit; coincident points and shared
vertices remain direct conflicts.

Each route then receives its radius-inflated axis-aligned bounding box. An
x-axis sweep emits only geometric pairs whose boxes overlap on all three axes.
This broad phase is complete: if two closed capsules intersect, their
intersection point belongs to both inflated boxes, so those boxes overlap on
every axis. Rejecting a separated box pair therefore cannot hide a lumen
collision.

The remaining sparse pairs may be screened on the one authorized CUDA device.
The kernel uses an outward numerical inflation and can only remove a pair when
it certifies separation. Every device-positive pair is re-evaluated with the
authoritative CPU polyline-capsule predicate. CUDA never declares a root pair
physically conflicting and never grants final acceptance on its own.

## Territory components and decomposition proof

Construct a territory graph `G_T`: territories `g` and `h` share an edge when
at least one `(i,j) in E_C` has `i in C_g` and `j in C_h`. Let its connected
components be `K_1,...,K_m`.

Under the production measured-resistance policy:

- every territory contributes the same terminal demand for every one of its
  alternatives;
- total root Murray capacity is consequently choice-independent and is
  checked once; and
- the root objective is additive,
  `J(x)=sum_g J_g(x_g)`.

There is no conflict edge between distinct `K_k`. Hence the feasible set is a
Cartesian product,

```math
\mathcal F=\mathcal F_1\times\cdots\times\mathcal F_m,
```

and

```math
\min_{x\in\mathcal F}J(x)
=\sum_{k=1}^m\min_{x_k\in\mathcal F_k}
  \sum_{g\in K_k}J_g(x_g).
```

Solving each component independently is therefore the same global discrete
minimum, not a greedy approximation. Components are recomputed after the
exact candidate reductions below, so removed conflicts cannot retain an
artificial global coupling. Runtime is exponential only in the largest
remaining coupled component rather than in all fixed-segment territories.

The optional hard fixed-XCAT Murray-capacity policy is different. Alternative
anchors can load a shared upstream fixed segment even when their route
capsules are far apart. That choice-dependent constraint couples geometric
components. The implementation detects this policy and deliberately solves
one global component, preserving the former exact authority.

## Exact candidate reductions

Let `N(i)` be the active cross-territory conflicts of candidate `i`. Within
one territory, candidate `a` dominates `b` when

```math
J(a)\le J(b)\quad\text{and}\quad N(a)\subseteq N(b).
```

Replacing `b` by `a` preserves feasibility and cannot increase the objective,
so `b` can be deleted. Under hard capacity, dominance additionally requires
identical fixed-ancestor sets. Equal objectives use serial order only to remove
duplicate-equivalent alternatives deterministically.

Arc consistency then removes candidate `i in C_g` if some adjacent territory
`h` has no active candidate compatible with `i`. Such a candidate cannot occur
in any complete feasible assignment. Dominance and arc consistency iterate to
a fixed point because each successful step deletes one candidate from a finite
set. If a territory empties, infeasibility is proved without search.

## Exact binary objective and allocation-free search

Every finite nonnegative `Float64` objective is represented exactly as

```math
J_i=m_i2^{e_i}.
```

With `e_min=min_i e_i`, the selector stores integer units
`u_i=m_i 2^(e_i-e_min)`. It uses `UInt128` when a proven upper bound on the
largest complete sum fits and `BigInt` otherwise. Therefore comparing
`sum_i u_i` is exactly comparing the real values of the supplied IEEE-754
numbers; no addition order, reassociation, or one-ULP tie can change the
winner. A regression contains two feasible assignments whose ordinary
Float64 sums round equal but whose exact binary sums differ.

Within each reduced component, candidates remain ordered by
`(objective,serial)`. Search uses preallocated blocked-count and available-count
arrays, minimum-remaining-values group selection, conflict-degree tie breaking,
forward checking, and an exact integer lower bound. One branch increments
blocked counts for its exact conflict neighbors and rolls those increments back
in place. No vector or set is allocated per recursion node. The search stops
early only after attaining the component's unconstrained exact lower floor,
which is a proof that no feasible assignment can be cheaper.

The certificate means an exact minimum over the supplied finite candidate set.
It is not a continuum global optimum and does not claim that the route graph
contains every anatomically possible root.

## Checkpoint and audit contract

Historical algorithm version 46 records
`continuous_fixed_xcat_ingress_portals_exact_binary_csp_v4`. Checkpoints include the
candidate count before and after reduction, dominance and arc-consistency
deletions, topological shared-anchor and rebasable-port pair counts, broad and
exact geometry counts, device-screen statistics, reduced component count,
largest component, search/prune counts, capacity mode, exact-objective backend
and common exponent, and exact-minimum flag. These fields are also exported in
network metrics and the top-level run manifest.

Changing the selector invalidates prior root-planning shards rather than
silently resuming under different optimization semantics. Accepted fixed XCAT
geometry and the cached route graph remain reusable only through their
existing independent hashes.

Algorithm version 47 records
`continuous_fixed_xcat_ingress_portals_certified_binary_csp_v5`, exact integer
lower/upper bounds, deterministic node budgets, and the requested/certified
gap. Its production certificate is not an exact-minimum claim.

The preserved v45 real-heart run returned promptly from this selector but
proved the long root-route pool infeasible before search: 112 territories, 896
candidates, 4,668 exact conflicts, and one group emptied by arc consistency.
Refining to 203 singleton groups did not restore feasibility. This was not a
selector regression. The routes were claiming shared myocardial corridors
before the shared global hierarchy existed. Version 46 retains the exact CSP
but supplies only short XCAT ingress capsules and hands each selected root's
whole cluster to the GPU hierarchy; see
[global-xcat-ingress-portals-2026-07-29.md](global-xcat-ingress-portals-2026-07-29.md).

## Validation fixture and limitations

`scripts/validate_gpu_root_assignment_components.jl` constructs 64 independent
two-territory components before reduction, eight alternatives per territory:
1,024 candidates and 4,096 radius-inflated broad-phase pairs. In each component,
the cheapest arterial alternative intersects all eight venous alternatives;
the next arterial route is exactly tangent at radius-sum clearance. The exact
reference contains 512 penetrations.

The local CPU reference selected the known minimum and reproduced all expected
counts. The latest v46 full local suite accepted 22,231 of 22,231 tests. After
the exact reductions were integrated, the approved physical GPU 0 (RTX 4090, UUID
`GPU-1228f1a1-120f-b54c-5323-928fcbfc147b`) validator reported:

| Quantity | Measured value |
|---|---:|
| Candidates | 1,024 |
| Sparse broad-phase pairs | 4,096 |
| GPU-positive / exact CPU pairs | 512 |
| Exact penetrations | 512 |
| Candidates after exact reduction | 128 |
| Dominance deletions | 832 |
| Arc-consistency deletions | 64 |
| Reduced components | 128 |
| Largest reduced component | 1 territory |
| Search nodes | 256 |
| GPU-screened solve | 0.970 ms |
| CPU reference solve | 1.254 ms |
| CPU/GPU assignment identical | yes |
| Exact Float64 minimum certified | yes |

The 64 independent two-territory components described above exist before
reduction. Dominance and arc consistency prove that each reduces to two
independent one-territory choices without changing the selected serials. All
512 device-positive pairs were revalidated by the authoritative CPU predicate,
and no GPU/CPU assignment divergence occurred.

The tiny fixture is launch-bound, so it is not a GPU speedup result: its value
is the eightfold reduction in exact CPU capsule checks and the equivalence
certificate. Real-heart runtime must be measured rather than extrapolated from
this synthetic case.

This optimization does not prove anatomical root ownership, validate XCAT
labels, calibrate flow, or improve terminal-location truth. It removes an
unnecessary global combinatorial coupling while retaining every declared
geometric, Murray, domain, topology, and provenance gate.
