# Certified-gap coronary root assignment

Date: 2026-07-29  
Status: algorithm version 47 implemented; preserved real RCA root shards pass
the configured certificate locally; 22,243/22,243 local tests pass. The
approved-GPU release gate remains required before a fresh benchmark is accepted

## Why an exact zero-gap proof was the wrong production bottleneck

Version 46 corrected the geometry of root construction: each alternative is a
short, final-radius XCAT-to-myocardium ingress connector, and the complete
unsplit demand cluster is handed to the shared GPU hierarchy. The preserved
512-bed RCA instance was geometrically feasible, but its former CPU selector
continued searching for the absolute minimum of a finite, voxel-conditioned
connector objective for 3 h 16 min without reaching a construction milestone.
The process was stopped with `SIGTERM`; its output, log, and root shards were
not deleted.

The saved instance separates feasibility from proof cost:

| Quantity | RCA measurement |
|---|---:|
| Root territories | 112 |
| Certified connector candidates | 3,583 |
| Candidates after exact reduction | 2,684 |
| Reduced components | 5 |
| Largest component | 99 territories |
| Exact capsule conflicts | 70,687 |
| First fully feasible assignment | 0.056 s |
| First-feasible search nodes | 18,975 |
| Former zero-gap production search | more than 3 h 16 min |

Every candidate in this problem had already passed the final-radius domain,
fixed-XCAT exit, same-tree, opposite-role, protected-outlet, and self-clearance
predicates. The pathological work was therefore not discovering a physical
vessel. It was proving the last bits of a discrete preference among physically
valid short connectors.

Version 47 keeps an exact zero-gap mode for small validators and the
choice-coupled hard-capacity policy. Production measured-resistance runs use a
declared, integer-certified relative objective gap. This changes only how long
the selector optimizes the already-certified alternatives. It does not widen a
physical tolerance or permit an unchecked route.

## Exact objective representation

For candidate `i`, the ingress objective is

```math
J_i=j(n_i,d_i)L_i,
```

where `j` is the declared normalized minimum-work density, `n_i` is terminal
load, `d_i` is its final Murray diameter, and `L_i` is connector length. Each
nonnegative `Float64` is converted exactly to a common binary integer scale,

```math
J_i=u_i2^{e_*}.
```

`UInt128` is used only after proving that the largest possible complete sum
fits; otherwise the code uses `BigInt`. All upper bounds, lower bounds, and gap
comparisons are therefore independent of floating-point summation order.

## Admissible packing lower bounds

Let `C_g` be the active candidates in territory `g`, and let

```math
b_g=\arg\min_{i\in C_g}u_i,
\qquad
F=\sum_g u_{b_g}.
```

`F` is the unconstrained floor. Construct a baseline-conflict graph whose
vertices are territories and whose edge `(g,h)` exists when `b_g` and `b_h`
cannot coexist.

### Fractional packing bound

Let `delta_g` be the cost of the second-cheapest active candidate minus the
cost of `b_g`. A feasible assignment must change a vertex cover of the
baseline-conflict graph. Assign a nonnegative dual weight `y_e` to each
baseline-conflict edge while maintaining

```math
\sum_{e\ni g}y_e\le\delta_g.
```

Then every feasible assignment `x` satisfies

```math
\sum_g u_{x_g}
\ge F+\sum_e y_e.
```

The implementation constructs two deterministic feasible dual packings by
greedily consuming residual endpoint capacities in forward and reverse edge
order and retains the larger bound. If a territory has no replacement, its
change cost is infinite; the finite incumbent slack is a conservative dual
capacity sufficient for pruning and certification.

### Exact pair-packing bound

For each baseline-conflict edge, compute the exact compatible two-territory
penalty

```math
p_{gh}=
\min_{\substack{i\in C_g,\,k\in C_h\\i\sim k}}
(u_i+u_k)-u_{b_g}-u_{b_h},
```

where `i ~ k` means the exact capsule conflict graph permits the pair. For any
matching `M` of vertex-disjoint baseline-conflict edges,

```math
\sum_g u_{x_g}\ge F+\sum_{(g,h)\in M}p_{gh}.
```

The proof is additive because no territory occurs in two matching edges. The
implementation greedily constructs a deterministic matching in decreasing
`p_gh` order. It does not claim that this is a maximum-weight matching; any
matching supplies a valid lower bound.

The component lower bound is the larger of the fractional and pair-packing
bounds. Component bounds add exactly because the reduced territory components
have no cross-component conflicts under measured-resistance semantics.

## Feasible upper bound and deterministic improvement

The upper bound is always the exact integer objective of a complete assignment
that has passed the complete pairwise conflict graph. Version 47 obtains and
improves it in finite deterministic stages:

1. minimum-remaining-values search stops at the first complete feasible
   assignment;
2. repeated one-territory and adjacent two-territory moves are accepted only
   when they strictly lower the exact integer objective and remain compatible
   with every selected outside candidate;
3. two passes solve each one-hop territory neighborhood as an exact local
   subproblem, subject to all fixed outside choices;
4. each neighborhood receives a deterministic 65,536-node budget, not a wall
   clock budget, so the result is reproducible across machines; and
5. if the requested global certificate is not yet reached, conflict-driven
   global branching receives 500,000 nodes per component.

Conflict-driven branching is exhaustive before its node limit. If current
cheapest candidates `a` and `b` conflict, every feasible descendant must
exclude `a` or exclude `b`; those are the two child domains. If all current
group minima are compatible, their sum attains the domain floor and is exact.
A completed search proves the component optimum. A truncated search may only
improve the feasible upper bound and is never reported as exact.

## Integer certificate

For feasible upper bound `U` and admissible lower bound `L`, the exported gap
is

```math
g_{\mathrm{ppm}}=
\left\lceil10^6\frac{U-L}{L}\right\rceil.
```

The comparison is performed with `BigInt`, including when the objective itself
fits `UInt128`. The production and 512-bed benchmark configurations require

```math
g_{\mathrm{ppm}}\le 30{,}000,
```

or at most 3% for the finite short-ingress objective. Failure to reach that
certificate is an error; it is not silently relabeled as success and does not
relax a route predicate.

On the preserved RCA shards, the integrated selector reported:

| Quantity | Version-47 core result |
|---|---:|
| Wall time, including CPU conflict-graph rebuild | 2.967 s |
| Selected territories | 112 |
| Exact integer lower bound | 1,891,771,356,346,966,495 |
| Exact integer feasible upper bound | 1,936,260,811,440,519,346 |
| Certified relative gap | 23,518 ppm (2.3518%) |
| Physical constraints exact | true |
| Objective certificate valid | true |

This is a bound on the finite ingress-choice objective, not an anatomical
localization error and not a claim that a route-graph portal is within 2.3518%
of a real coronary branch. The connector objective is also only one stage of
the full construction objective; no joint continuum global optimum over
ingress choice and downstream hierarchy is claimed.

## GPU/CPU authority boundary

The approved single GPU still performs the large candidate capsule broad-phase
screen and the downstream route-field, radius-class, hierarchy, and conflict-
wave workloads. Every GPU-positive root pair is revalidated by the exact CPU
capsule predicate. The remaining 112-variable constrained-choice certificate
uses deterministic CPU integer authority because it is small, irregular, and
branch-dependent; moving that authority to a GPU would not make a device result
scientifically stronger.

This division does not move growth back to the CPU. It prevents a tiny serial
proof problem from holding an otherwise GPU-owned construction idle for hours.

## Checkpoint and audit contract

Algorithm version 47 records
`continuous_fixed_xcat_ingress_portals_certified_binary_csp_v5` plus:

- requested and certified relative gap in ppm;
- exact integer lower and feasible upper bounds as decimal strings;
- unconstrained floor, fractional bound, and pair-packing bound;
- baseline conflicts and selected matching edges;
- first-feasible, local-neighborhood, and global branch node counts;
- deterministic node budgets and neighborhood passes;
- whether any local/global searches were truncated;
- `physical_constraints_exact`; and
- `exact_float64_minimum`, which is true only for a completed zero-gap proof.

The changed contract deliberately invalidates version-46 root checkpoints.
Accepted XCAT geometry and the separately hash-validated route graph remain
reusable. The model claim boundary remains unchanged: this is a reproducible,
physics-constrained XCAT-conditioned coronary hypothesis, not subject-specific
microvascular ground truth or clinical validation.

The complete local suite accepted 22,243 of 22,243 tests in 5 min 11 s after
the version-47 integration. That is a software and invariant regression gate,
not evidence of anatomical validity.
