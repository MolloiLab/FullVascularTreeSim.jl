# Stopped 8um Run Diagnosis (2026-07-09)

## Run Status

The run below was terminated by request and is not a valid simulation result:

`right_leg_grounded_8um_20m_20um_auto_ld_2mquad_20260708_164619`

It stopped during routed 20um growth at checkpoint round 216. The latest
completed progress row was round 215 with 880,640 of 1,250,000 routed branches
and p95 equal to 19.261 mm. No final 8um arterial or hemodynamic export was
completed. The checkpoints are diagnostic data only.

## Primary Failure: Target Support Did Not Match Route Support

Let the tissue demand support be $`\Omega_T`$ and the legal routing support be
$`\Omega_R`$. A necessary condition for this growth method is

```math
\Omega_T \subseteq \Omega_R.
```

The old weighted sampler violated this condition indirectly. It sampled the
muscle class from the full muscle-domain lattice, while the route graph was
built on the separately cropped soft-target lattice. The two grids had
different origins, extents, and dimensions.

Reconstructing the deterministic quadrature from the stopped run showed:

- sampled muscle targets: 397,338;
- sampled muscle targets outside $`\Omega_R`$: 25,235;
- illegal fraction of the muscle sample: 6.351%;
- illegal fraction of all 2,000,000 targets: 1.262%.

The frontier policy selects points with the largest current distance:

```math
i^* \in \mathop{\mathrm{arg\,max}}\limits_{i} d_i.
```

An unreachable point remains far after a branch ends at its nearest legal
graph node. It is therefore selected repeatedly. A small illegal fraction can
consume a large fraction of the branch budget because selection is based on
distance rank, not sample frequency.

The round-216 checkpoint contained 884,762 terminal vertices but only 36,476
unique terminal coordinates. The most repeated boundary coordinate occurred
10,318 times. This is direct evidence of repeated projection onto legal
boundary nodes, not normal vascular refinement.

## Secondary Failure: Invalid Aggregate Demand Density

The old code represented all non-muscle tissue by one mask but assigned it the
sum of four densities:

```math
w_{\mathrm{nonmuscle}}
=
w_{\mathrm{skin}}+w_{\mathrm{fat}}+w_{\mathrm{envelope}}
+w_{\mathrm{other}}.
```

This is not a mixture law. If constituent volumes $`V_j`$ were available, a
valid aggregate density would be the volume-weighted mean

```math
\bar w
=
\frac{\sum_j w_j V_j}{\sum_j V_j}.
```

Those constituent masks are not available in this workflow, so the weighted
sampler now requires one explicit `nonmuscle_soft` density. The serious
launcher defaults to uniform voxel-volume quadrature, which introduces no
unsupported tissue-perfusion prior.

## Secondary Failure: Stall Protection Was Disabled

The run metadata recorded

`VTS_MAX_STALL_ROUNDS=0`.

Zero disables stall termination. In addition, the old rule reset after any
p95 decrease larger than $`10^{-6}`$ cm. Rare quantile changes could therefore
keep a nearly stationary run alive.

The replacement rule holds a reference p95, $`p_{95}^{(r)}`$, and requires a
cumulative decrease

```math
\Delta p_{95}
=
p_{95}^{(r)}-p_{95}^{(k)}
\ge
\max\left(
\Delta_{\min},
\eta\max(p_{95}^{(r)}-p_{95}^{\mathrm{goal}},0)
\right).
```

For serious runs the launcher uses $`\eta=0.01`$, a 25-round warmup, and a
25-round stall window. Tiny changes no longer reset the reference. The progress
CSV records the current reference, observed improvement, and required
improvement after the counter is updated.

## Two Coverage Scales

For volume $`V`$ and terminal count $`N`$, the equal-volume radius is

```math
r(N)=\left(\frac{3V}{4\pi N}\right)^{1/3}.
```

The 20um-to-8um workflow has 16 final leaves per routed terminal. It therefore
has two different, related checks:

```math
r_{8\,\mu\mathrm{m}} = r(20{,}000{,}000) = 0.536\ \mathrm{mm},
```

```math
r_{20\,\mu\mathrm{m}}
=
r_{8\,\mu\mathrm{m}}\,16^{1/3}
=
1.351\ \mathrm{mm}.
```

The routed scaffold is stopped against 1.351 mm. The exported subdivided
geometry must independently pass the 0.536 mm final-geometry audit. Requiring
the coarse scaffold itself to reach 0.536 mm would mix two discretization
levels; accepting 1.351 mm as the final result would make the opposite error.

## Implemented Guards

1. Muscle and non-muscle targets are now a disjoint partition of one
   route-aligned target lattice.
2. Every sampled target is checked against the legal route domain before graph
   construction.
3. Target-to-graph maximum snap distance and unique-node fraction are logged;
   excessive snap distance is a hard error.
4. Aggregate weighted demand uses `muscle` and `nonmuscle_soft`; component
   densities are never summed without component volumes.
5. The production launcher enables cumulative p95 stall detection.
6. A serious run cannot proceed to subdivision/export unless its declared
   routed-growth coverage goal is reached.
7. Final-subdivision mode now fills the declared routed-bed count even when
   p95 passes early; boundary-constrained subdivision must preserve every
   projected final leaf.
8. Routed-growth and final-geometry supply radii are logged separately.

## Verification

Focused remote Julia tests passed 95 assertions, including the cross-grid
partition regression, cumulative-stall rule, graph-snap guard, growth logic,
and flow exports.

A real-anatomy coarse validation then produced an exactly conserved partition:

```math
5{,}418{,}329 + 7{,}491{,}510 = 12{,}909{,}839
```

target voxels. It mapped 20,000 targets to 19,141 unique coarse graph nodes and
bounded maximum snap at 4.359 mm on the deliberately 4 mm trial graph. The run
was then correctly rejected by the final-leaf guard because the intentionally
undersized subdivision retained only 57.56% of projected leaves.
