# Finite-lumen GPU Murray junctions

Date: 2026-07-29  
Status: CPU reference, CUDA implementation, deterministic degeneracy rules,
and approved-GPU scale validation complete

## Failure being removed

The unconstrained three-site Murray junction minimizes

```math
F(x)=\sum_{k=0}^{2} w_k\lVert x-p_k\rVert_2.
```

It can legitimately lie at the parent anchor `p_0`. A centerline edge of zero
length cannot represent a finite lumen, and contracting that edge can destroy
the binary topology needed for unambiguous downstream load and FlowSim
resistance. The previous implementation also compared junctions with daughter
*centroids*. Those centroids are objective quadrature sites, not physical
edge endpoints, so such a comparison cannot prove a daughter vessel length.

The active constructor no longer contracts an unresolved junction. It solves
the same Murray objective under the actual parent-edge constraint

```math
\lVert x-p_0\rVert_2\ge L_p,
\qquad
L_p=\max(L_{\min},\lambda d_p).
```

The production default is `contract_unresolved_junctions=false`.

## Boundary KKT certificate

If the unconstrained optimum violates the length bound, a constrained optimum
must lie on the sphere `||x-p_0||=L_p`. Let

```math
n=(x-p_0)/L_p,\qquad P_T=I-nn^T.
```

For a smooth point, first-order optimality on the feasible exterior requires

```math
P_T\nabla F(x)=0,
\qquad n^T\nabla F(x)\ge 0.
```

The first equation removes every feasible tangential descent direction. The
second states that moving radially outward cannot decrease work. At a
coincident daughter, the implementation evaluates the complete norm-bounded
subgradient set rather than dividing by zero. The CPU accepts a proposal only
when the normalized tangential residual is at most `1e-10`, the feasible
radial multiplier is nonnegative to that tolerance, and the represented
Float64 radius matches `L_p` within a coordinate-scale roundoff bound.

The three sites and the sphere center lie in one plane. The robust solver
therefore parameterizes the feasible circle, partitions it into 64 fixed
angular intervals, enumerates every resolved negative-to-positive derivative
crossing, and refines each detected smooth minimum by 96 bisection steps.
It compares all detected basins rather than certifying whichever basin happened
to own the lowest rounded grid sample. Nonsmooth daughter foci are evaluated
separately. CUDA assigns one independent circle problem to each thread. Every
downloaded point receives the independent CPU KKT/subgradient certificate; an
uncertified row is recomputed on the CPU or marked for exact constrained
routing.

The 64-interval scan is a deterministic numerical basin search, not a theorem
that two distinct derivative roots can never occupy one interval. The final
KKT test proves local first-order feasibility, not global optimality on the
nonconvex exterior of a sphere. Exact equal-daughter degeneracies, which caused
the observed macroscopic branch flips, are handled analytically as described
next. A future interval-arithmetic root-count certificate would be required to
promote the remaining general numerical scan to a formally global certificate.

## Exact equal-daughter degeneracy

Balanced hierarchy rows frequently have `w_1=w_2`. The triangle inequality
then gives

```math
w_1\left(\lVert x-p_1\rVert_2+\lVert x-p_2\rVert_2\right)
\ge w_1\lVert p_2-p_1\rVert_2.
```

Equality holds for every point on the closed segment from `p_1` to `p_2`.
Because the parent term `w_0 L_p` is constant on the guard sphere, every
segment--sphere intersection is an exact global constrained minimizer. There
can be two such points, and they need not be antipodal about the parent.

The implementation computes the intersections using closest-point
line--sphere geometry, keeps only points on the closed daughter segment,
checks the unchanged boundary KKT certificate, and selects the
roundoff-aware lexicographically smallest coordinate. Coordinate comparisons
ignore only a derived `8192 eps(Float64)` scale envelope before moving to the
next axis. This avoids allowing an irrelevant last-bit difference in `x` to
reverse a millimetre-scale choice in `y` or `z`. The rule is invariant to
daughter ordering and changes neither objective nor physical acceptance
tolerance.

For other exactly equal-work certified candidates, objective equality is
decided only inside a `512 eps(Float64)` forward-error envelope for the three
weighted Euclidean distances. This is numerical error accounting, not a
geometric tolerance. CUDA proposals target a normalized KKT residual of
`1e-13` (subject to a `128 eps` floor), while the independently declared
scientific acceptance gate remains `1e-10`.

## Why every actual hierarchy edge is guarded

At level `l`, each nonterminal task emits the edge from its actual parent
anchor to its new junction. Its two daughters become tasks at level `l+1` and
receive the same parent-edge constraint there. Terminal tasks compare their
actual anchor-to-terminal edge directly with `max(L_min, lambda*d_t)`.

Induction over levels therefore covers every emitted physical edge without a
daughter-centroid proxy:

1. every root-group edge is checked at level one;
2. if a junction is created at level `l`, each outgoing physical daughter is
   checked as a parent edge at `l+1`; and
3. leaves are checked against their prescribed endpoint.

An edge that cannot meet the constraint is routed; it is never shortened,
contracted, or silently accepted.

## Stable centroid reduction

Subtracting two global prefix sums of millions of heart-scale coordinates can
lose the local variation of a small distal range. Junction optimization then
receives a corrupted objective even though every input coordinate is valid.

The level-synchronous backend now reduces disjoint daughter ranges with
compensated summation. CUDA keeps coordinates and the terminal permutation
resident and uses a serial compensated kernel for many short ranges and a
block-reduction kernel for long ranges. The CPU reference uses Neumaier
summation. The legacy root planner now shares a pairwise range-sum tree around
a local coordinate origin; no query subtracts two `O(N)` global totals.

This is a numerical-integrity fix, not a geometric regularizer.

## Current evidence and claim boundary

A deterministic 100,000-terminal CPU stress fixture produced 199,999 binary
edges in 2.86 seconds. It required 47,487 active-sphere junctions, had maximum
accepted normalized KKT residual `8.52e-11`, and left 1,440 edges for exact
routing. Those remaining cases were predominantly terminal endpoints closer
than their declared finite-lumen length; no internal zero-length edge was
contracted.

On the approved RTX 4090 (`GPU-1228f1a1-120f-b54c-5323-928fcbfc147b`), the
deterministic 64,000-terminal validation constructed 127,999 edges with 28,253
active-sphere junctions. CPU and GPU sphere counts were identical; maximum
coordinate difference was `2.0629553620921115e-11 cm`, maximum accepted
normalized KKT residual was `9.960389355627916e-11`, and one GPU row required
the authoritative CPU constrained recomputation. The earlier failure moved a
junction by `0.002572 cm` despite equal work; the analytic/canonical rules
remove that solver-dependent branch selection without relaxing the gate.

The 64,000-terminal timing was `0.465 s` for the CPU reference and `2.246 s`
for the GPU path, including compact transfers, kernel setup, and serial CPU
certification. This fixture is therefore a correctness/scale gate, not evidence
that Murray junction optimization alone benefits from CUDA at this size. The
production benefit must be measured end to end, where resident hierarchy,
routing, domain screening, and capsule screening dominate; no component-level
speedup is claimed here.

These fixtures demonstrate deterministic numerical certificates. They are not
coronary validation. Fixed-XCAT attachment, positive-radius myocardial-domain
containment, capsule routing, artery--vein exclusion, and closed-flow audits
remain required before a heart output can be accepted.
