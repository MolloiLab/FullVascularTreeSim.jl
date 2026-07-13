# Final Geometry Coverage And Topology Audit

`scripts/audit_final_geometry_coverage.py` is the independent acceptance gate
for a serious run. It reads the complete arterial CSV that FlowSim would read;
it does not trust the compact routed tree or its cached growth distances.

## Target Distribution

NRRD `space origin` is the physical center of voxel index $(0,0,0)$. For a
uniformly chosen foreground voxel $\mathbf{i}$ and independent
$\boldsymbol{\eta}\sim U([-1/2,1/2)^3)$, the physical sample is

```math
\mathbf{x}=\mathbf{o}+D(\mathbf{i}+\boldsymbol{\eta}).
```

Sampling is with replacement, so the audit points are iid uniform samples of
the target voxel volume. The writer converts the simulator's lower-corner
origin to the NRRD center-origin convention by adding half a voxel.

## Exact Nearest-Segment Certificate

For a segment primitive with midpoint $\mathbf{m}$ and half-length $h$,

```math
d(\mathbf{x},s)\ge
\max(\lVert\mathbf{x}-\mathbf{m}\rVert_2-h,0).
```

Long CSV rows are split into collinear primitives no longer than a declared
index length (1 mm by default). This preserves the represented geometry. A
KD-tree returns the $k$ nearest primitive midpoints. After exact
point-to-segment evaluation gives upper bound $U$, the result is certified when

```math
d_k^{\mathrm{mid}}\ge U+h_{\max}.
```

Every unqueried primitive then has distance at least $U$. If the inequality is
not met, $k$ doubles and the proof is repeated. Thus `--segment-stride 1` with
no row or diameter filters is exact up to floating-point arithmetic, rather
than a fixed-neighbor approximation.

## Complete CSV Topology Contract

While streaming every row, the audit requires:

- contiguous segment ids;
- each parent id is zero or smaller than its child id;
- exactly one root segment;
- no more than two children per segment in the reference right-leg model;
- no degenerate, nonfinite, or nonpositive-diameter rows;
- no vein-labeled rows in the arterial CSV;
- predicted terminal rows (labels `grown` or `subdivided`) match the
  launcher's declared final count; fixed XCAT dead-end leaves are reported
  separately and do not inflate that count;
- coordinate-derived length agrees with the exported length column;
- exported numerical rows satisfy the configured maximum $L/d$ element ratio.

The row-level $L/d$ check is a discretization contract, not evidence of a
biological bifurcation length. Collinear serial splitting preserves the total
Poiseuille resistance and logical centerline geometry.

Parent ordering plus a single root proves that every row reaches that root and
that the directed parent graph is acyclic. Final streamed subdivision rows are
included, so this catches failures that compact-tree audit files cannot see.

## Statistical P95 Gate

Let $F_n$ be the empirical CDF of $n$ iid coverage distances. For confidence
$1-\alpha$, the Dvoretzky-Kiefer-Wolfowitz band is

```math
\epsilon=\sqrt{\frac{\log(2/\alpha)}{2n}},\qquad
\Pr\left(\sup_x|F_n(x)-F(x)|\le\epsilon\right)\ge1-\alpha.
```

The reported upper confidence bound for the population p95 is the empirical
quantile at $0.95+\epsilon$. The launcher uses 200,000 samples and 99%
confidence and accepts only when this upper bound is no larger than the
declared threshold.

With `--max-p95-mm auto`, the threshold is the equal-volume radius implied by
the actual predicted final terminal count $N$ and target volume $V$:

```math
r_{\mathrm{eq}}=\left(\frac{3V}{4\pi N}\right)^{1/3}.
```

For approximately 12,909.839 cm$^3$ and 20 million terminals this is about
0.536 mm. This is a geometric design criterion, not a measured biological
perfusion distance. Equal volume alone does **not** prove or predict
$p_{95}\le r_{\mathrm{eq}}$; spatial overlap, boundaries, and terminal placement
determine the distance distribution. The condition is therefore a deliberately
strict acceptance target that final geometry must demonstrate, not a theorem
silently assumed by the simulator.

## Outputs And Failure

The audit writes:

- `final_geometry_topology_audit.csv`;
- `final_geometry_coverage_audit.csv`.

The production launcher returns failure if topology is invalid or if the 99%
DKW p95 upper bound exceeds the threshold. Filtered or strided geometry may be
used for diagnostics but cannot be used with an acceptance threshold.
