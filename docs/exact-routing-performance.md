# Exact Routing Performance

This note documents the July 2026 routing and collision-state optimization.
It is a numerical optimization of the existing model, not a new vascular
growth law. The accepted path set, finite-radius geometry, fixed XCAT anatomy,
Murray update, and stopping rules are unchanged.

Relevant source:

- `src/graph_routing.jl`
- `src/growth_engine.jl`
- `src/growth_tree.jl`
- `scripts/benchmark_dense_routing_checkpoint.jl`

## Shortest-Path Contract

For graph connector candidates $s$ and $g$ and a graph path
$P=(s,v_1,\ldots,g)$, the routing objective is:

```math
C(s,P,g)=c_{\mathrm{anchor},s}
+\sum_{i=0}^{m-1} c_{v_i v_{i+1}}
+c_{g,\mathrm{target}},
\qquad
c_{uv}=\|\mathbf x_u-\mathbf x_v\|_2 C_{\mathrm{shell}}(u,v).
```

The shell multiplier satisfies $C_{\mathrm{shell}}\ge 1$. The A* heuristic is:

```math
h(v)=\|\mathbf x_v-\mathbf x_t\|_2.
```

It is admissible and consistent because the triangle inequality gives:

```math
h(u)
\le \|\mathbf x_u-\mathbf x_v\|_2+h(v)
\le c_{uv}+h(v).
```

The off-graph connector costs are Euclidean lengths. Multi-source/multi-goal
A* initializes each source label with $c_{\mathrm{anchor},s}$ and minimizes
the reached-goal label plus $c_{g,\mathrm{target}}$. The indexed binary heap
stores at most one live label for each node. A better label applies an exact
decrease-key operation; it does not append a stale duplicate. For $|V|$ graph
nodes and $|E|$ edges, this retains the standard A* worst-case bound:

```math
T=O((|V|+|E|)\log |V|),
\qquad
M=O(|V|).
```

The optimization preserves minimum route cost. When two paths have exactly
equal cost, heap history may select a different equal-cost path. Such a tie is
not a change in the mathematical objective, but it can produce a different
valid stochastic-free growth trajectory because the chosen geometry becomes
the next tree state. Therefore confirmation is based on model invariants and
acceptance metrics, not a byte-for-byte demand that every equal-cost tie match
an older heap implementation.

## Lazy Exact Collision Removal

Let $E$ be the route-graph edge set and let $B_k\subseteq E$ be edges already
proved to intersect the compact tree after accepted growth state $k$. Routing
solves:

```math
P_k^*
=
\mathop{\mathrm{arg\,min}}_{P\subseteq E\setminus B_k} C(P).
```

Every edge of the proposed path is then checked by the exact Float64 capsule
predicate:

```math
\operatorname{dist}([\mathbf a,\mathbf b],s_j)
\ge r_{\mathrm{new}}+r_j.
```

Each failed iteration adds at least one proved-illegal edge to $B_k$ and reruns
A*. A finite graph therefore terminates after at most $|E|$ removals. A route
is returned only after every edge on it passes the exact predicate.

## Why The Blocked Cache Is Persistent

During routed growth, an accepted transaction can only:

1. add a new finite-radius segment;
2. increase predicted ancestor radii through Murray propagation; or
3. split a supplied fixed segment into an equal-diameter partition of the same
   capsule.

No accepted transaction removes an obstacle or shrinks a growth-time obstacle.
Consequently the obstacle union is monotone:

```math
\mathcal O_k\subseteq\mathcal O_{k+1}.
```

For every graph edge $e$:

```math
e\cap\mathcal O_k\ne\varnothing
\Longrightarrow
e\cap\mathcal O_{k+1}\ne\varnothing,
```

and hence:

```math
B_k\subseteq B_{k+1}.
```

Retaining $B_k$ is therefore an exact consequence of growth monotonicity. It
is not a learned collision predictor. Failed branch transactions are rolled
back and never publish temporary geometry to the routing cache.

## Exact Collision State

For each accepted tree state, the simulator stores:

```math
r_j=\frac{d_j}{2},
\qquad
R_{\max}=\max_j r_j,
\qquad
R_{\max,\mathrm{XCAT}}=\max_{j\in\mathrm{XCAT}}r_j.
```

These values were formerly allocated and scanned repeatedly for individual
route candidates. They are now computed once per accepted tree state. A failed
candidate does not mutate the tree, so the state remains exact. Immediately
after an accepted transaction, the complete state is rebuilt before the next
candidate is examined.

The broad phase queries the same conservative expanded AABB using
$r_{\mathrm{new}}+R_{\max}$. The narrow phase still uses each obstacle's exact
$r_j$. Reuse therefore removes allocation and reduction work without changing
which capsules are tested or accepted.

## Measured Evidence

The diagnostic script reconstructed the production 12.9-million-node route
graph and a dense saved tree checkpoint without resuming or mutating it. Four
deterministic target routes had identical node paths before and after the
collision-state optimization.

| Measurement | Before | After |
|---|---:|---:|
| Per-route wall time, minimum | 13.893 ms | 0.863 ms |
| Per-route wall time, maximum | 14.965 ms | 0.992 ms |
| Four-route total | 57.916 ms | 3.764 ms |
| Total speedup | 1.0x | 15.39x |

In the bounded v75 confirmation, routing remained a small fraction of late
round time even as the tree became dense. At round 45, 391 A* calls and 254
reroutes consumed 29.1 ms inside an 11.64 s round. The persistent cache held
7,717 exactly proved blocked edges.

The complete bounded confirmation used the same accepted configuration as
v72 and completed every construction, export, topology, clearance, and
coverage audit. Despite accepting 7,143 routed branches instead of 6,949,
the simulator stage fell from approximately 16m40s to 13m24s. End-to-end
launcher time, including all audits, fell from approximately 18m21s to
15m05s.

| Growth round | v72 | v75 | Speedup |
|---:|---:|---:|---:|
| 20 | 10.57 s | 4.42 s | 2.39x |
| 30 | 19.68 s | 10.49 s | 1.88x |
| 35 | 32.25 s | 12.89 s | 2.50x |
| 40 | 16.01 s | 8.32 s | 1.92x |
| 45 | 16.27 s | 11.64 s | 1.40x |
| 50 | 22.79 s | 13.11 s | 1.74x |

At round 55, 686 A* calls and 550 reroutes consumed 101 ms; the exact blocked
cache contained 19,446 edges. The final cache contained 21,887 edges. These
measurements show that the former per-candidate collision-state construction,
not shortest-path arithmetic itself, was the important routing-associated CPU
cost.

The accepted v75 final coverage p95 was 0.509943 mm, only 0.000544 mm
(0.544 um) above v72. Both values are inside their sampling uncertainty and
well below the 0.536118 mm acceptance threshold. Because equal-cost A* ties can
select a different optimal path, exact route cost and all physical invariants
are the equivalence contract; byte-identical geometry is not.

The post-review v76 confirmation extended the exact objective to include the
off-graph source and goal connectors across each declared finite candidate
set. It completed with 7,260 routed branches and routed p95 1.0956 mm. At
round 45, 389 A* calls and 225 reroutes consumed 0.02 s of a 7.41 s round.
The simulator stage completed in approximately 10m22s and the full launcher,
including every independent audit, completed in approximately 12m02s. Thus
the stronger global candidate objective did not restore the former routing
bottleneck.

## CPU And GPU Boundary

The GPU remains responsible for the high-throughput target-to-tree distance
updates, where many independent target/segment operations are naturally
batched. Moving the current A* work to a GPU is not justified by the measured
profile:

- A* is only a few milliseconds per late bounded round after optimization.
- A binary-heap graph search is irregular and dependency-heavy rather than a
  dense throughput kernel.
- every accepted branch changes anchors, obstacle geometry, Murray radii, and
  subsequent feasibility, so branch commits require ordered revalidation;
- approximate Float32 collision decisions would alter the clearance boundary
  and are not permitted by the reference model.

An exact GPU broad phase could be reconsidered only if a future profile shows
that conservative candidate enumeration, rather than exact commit logic,
again dominates at full scale. It must return a conservative superset for the
unchanged Float64 CPU narrow phase and pass path/collision equivalence tests.

## Scientific Interpretation

This work grounds runtime behavior in data-structure invariants. It does not
make the arterial prediction more biologically validated by itself. Fixed
arteries and their diameters remain supplied inputs. Terminal diameter, demand
field, Murray exponents, and anatomical domain retain the classifications in
the assumption register. External biological validation remains necessary.
