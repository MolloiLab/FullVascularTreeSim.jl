# Medium 20um / 1M Right-Leg Run Analysis

Run analyzed:

```text
/media/molloi-lab/2TB4/Artin/right_leg_grounded_medium_20um_1m_20260706/output/right_leg_grounded_20um_1m_bootstrap_adaptive_20260706_172323
```

This note explains why the result came out the way it did and what should be
improved in speed, reusability, physics, mathematics, and biology.

## Bottom Line

The run mostly did what the current mathematical objective asks it to do. It did
not fail in the sense of leaving a high p95 relative to its own chosen target.
For the sampled right-leg soft-tissue volume and a one-million terminal budget,
the equal-volume supply radius is about 1.455 mm, and the run ended at p95 =
1.414 mm. That number is not surprising; it is almost exactly the nearest
1 mm voxel-lattice distance below the selected supply radius.

The more important concern is not the p95 value. The concern is that the tree is
very imbalanced and very deep:

- Seed 1 owns 79.8% of sampled territory and received 696,086 of 870,960 added
  branches.
- Median grown terminal path length is 554 mm; p95 is 992 mm; max is 1316 mm.
- Median grown terminal path generation is 866 raw segments; p95 is 1874.
- Median grown branchpoint generation is 288; p95 is 528.
- The model used no hydraulic cost, no path-length cost, no branchpoint-depth
  cost, no terminal path length cap, and no terminal path resistance cap.

So the result is mathematically explainable, but it is not yet the version I
would trust for a full serious biology/flow study without another semi-heavy
calibration run.

## Key Output Facts

Target and graph:

| Quantity | Value |
|---|---:|
| Target dimensions | `(226, 266, 1006)` voxels |
| Soft target voxels | `12,909,839` |
| Route tissue voxels | `12,916,682` |
| Target extent | `22.0 x 26.0 x 100.0 cm` |
| Coverage samples | `1,250,000` |
| Route graph points | `12,916,682` |
| Route graph edges | `386,710,540` |
| Graph connected components | `1` |
| Graph block size | `1` |
| Voxel spacing | `1 mm` |

Growth outcome:

| Quantity | Value |
|---|---:|
| Requested explicit routed-growth branch budget | `1,000,000` |
| Added predicted branches | `870,960` |
| Unused branch cap | `129,040` |
| Terminal vertices exported | `870,996` |
| Predicted/grown segments exported | `5,507,718` |
| Total segments exported | `5,512,905` |
| p50 coverage | `0.0 mm` |
| p95 coverage | `1.414 mm` |
| max coverage | `3.0 mm` |
| Route repairs | `265`, max shift `0.866 mm` |

Terminal path audit:

| Metric, grown terminals | p50 | p90 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|
| Path length | 554 mm | 903 mm | 992 mm | 1140 mm | 1316 mm |
| Path resistance | `1.31e10` | `3.08e10` | `3.47e10` | `4.13e10` | `1.23e11` |
| Raw generation | 866 | 1682 | 1874 | 2232 | 2520 |
| Branchpoint generation | 288 | 473 | 528 | 595 | 688 |
| Degree-2 segments on path | 566 | 1268 | 1446 | 1713 | 1944 |

Topology audit:

| Metric, grown segments | p50 | p90 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|
| Segment length | 0.433 mm | 0.5 mm | 0.5 mm | 0.5 mm | 1.414 mm |
| Diameter | 25.2 um | 62.1 um | 87.2 um | 190 um | 3525 um |
| Length/diameter | 12.5 | 23.6 | 25.0 | 25.0 | 70.7 |
| Path length | 557 mm | 908 mm | 998 mm | 1152 mm | 1320 mm |
| Branchpoint generation | 289 | 475 | 530 | 599 | 688 |

## Why p95 Came Out At 1.414 mm

The effective supply radius was set by the equal-volume sphere formula:

```math
r_\mathrm{supply}
= \left(\frac{3V}{4\pi N}\right)^{1/3}.
```

For this run:

```math
V = 12{,}909.839\ \mathrm{cm^3}, \qquad N = 1{,}000{,}000.
```

Therefore:

```math
r_\mathrm{supply}
= \left(\frac{3(12{,}909.839)}{4\pi(1{,}000{,}000)}\right)^{1/3}
= 0.1455\ \mathrm{cm}
= 1.455\ \mathrm{mm}.
```

The observed p95 is:

```math
p95 = 1.414\ \mathrm{mm}.
```

This is almost exactly:

```math
\sqrt{2}\ \mathrm{mm}.
```

That matters because the target and route graph are both based on a 1 mm voxel
lattice. With a target radius of 1.455 mm, the nearest stable lattice distance
below the target is naturally 1.414 mm. So the p95 result is not an arbitrary
or mysterious model artifact. It is the combination of:

1. the equal-volume sphere target,
2. a 1 mm target/route lattice,
3. terminal snapping,
4. a frontier filter that stops selecting targets once their raw distance is
   inside the effective supply radius.

## Why It Did Not Use All 1M Branches

The requested 1M is currently a branch cap, not a hard terminal-count target.
Inside `grow_trees_mcp!`, targets whose raw nearest-vessel distance is already
inside `effective_supply_radius_cm` are excluded from frontier selection:

```math
d(x, T) \le r_\mathrm{supply}
\quad \Rightarrow \quad
\text{do not grow toward } x.
```

Once almost every sampled point was inside the 1.455 mm supply radius, the
remaining usable frontiers collapsed. The run had already crossed the radius by
the logged round 15:

| Logged round | Added branches | p95 |
|---:|---:|---:|
| 1 | 86,670 | 65.89 mm |
| 2 | 158,630 | 34.58 mm |
| 3 | 226,559 | 18.92 mm |
| 5 | 367,920 | 8.12 mm |
| 10 | 719,362 | 2.16 mm |
| 15 | 870,623 | 1.414 mm |
| 60 | 870,960 | 1.414 mm |

After round 15 it only added 337 more branches, while the final 129,040 branch
budget stayed unused.

The current growth engine treats a nonfinite p95 or max threshold as a disabled
criterion:

```math
\mathrm{goal}
=
(\mathrm{p95\ enabled}\lor\mathrm{max\ enabled})
\land
(\lnot\mathrm{p95\ enabled}\lor p95\le p95_\mathrm{target})
\land
(\lnot\mathrm{max\ enabled}\lor max\le max_\mathrm{target}).
```

So `target_max_distance_cm = Inf` now means "ignore max distance" rather than
"make p95 stopping impossible." The historical run still ended naturally
because frontier selection removes already-covered targets and eventually there
is no useful progress.

## Why The Tree Is So Imbalanced

The imbalance follows directly from the seed geometry and territory model.

Seed 1:

- XCAT path length: 1212.5 mm
- proximal diameter: 7.810 mm
- initial territory: 69.92% of 1.25M sampled points
- final territory: 79.82%
- added branches: 696,086

Seed 2:

- XCAT path length: 526.3 mm
- proximal diameter: 5.230 mm
- initial territory: 4.53%
- final territory: 12.11%
- added branches: 101,379

Seed 5:

- XCAT path length: 167.6 mm
- proximal diameter: 4.113 mm
- initial territory: 1.47%
- final territory: 4.91%
- added branches: 40,678

The model assigns territory by distance to the existing tree, weighted by a
territory weight proportional to proximal diameter:

```math
d_\mathrm{eff}(x, T_i) = \frac{d(x, T_i)}{w_i}.
```

The owner is:

```math
\mathop{\mathrm{arg\,min}}\limits_i d_\mathrm{eff}(x, T_i).
```

A larger weight lets a seed claim farther tissue. In three dimensions, this is
similar to a weighted Voronoi model where territory volume scales roughly like
`weight^3`.

The important biological catch is that `T_i` is the whole fixed seed tree, not
only the root inlet. Seed 1 starts as a long fixed XCAT path spanning much of
the leg. That makes it geometrically close to a huge fraction of the target
mask before any predicted microvasculature grows. Adaptive branch caps then
reinforce that initial ownership by redistributing the branch budget toward
the seeds that currently own the most territory.

This is mathematically consistent, but it is not necessarily biological. In
biology, a long femoral conduit should not automatically own every nearby soft
tissue voxel as a terminal perfusion territory. A named trunk is a transport
conduit; distal branches and anatomical compartments determine perfusion
territories.

## Why The Visual Looks Dense But Still Stringy

The model grows a large number of short routed branches, then densifies them
to keep segment length below 0.5 mm. That makes the visualization look dense.
However, many terminal paths are chains of many degree-2 segments, and the
branchpoint depth is very high.

The current growth objective is mostly geometric coverage:

```math
\text{choose far target points where } d(x, T) > r_\mathrm{supply}.
```

In this run these path/flow controls were disabled:

| Control | Run value |
|---|---:|
| Hydraulic cost weight | `0` |
| Hydraulic rank candidate factor | `0` |
| Existing-path resistance weight | `0` |
| Terminal path length cost weight | `0` |
| Branchpoint depth cost weight | `0` |
| Max terminal path length | unbounded |
| Max terminal path resistance | unbounded |
| Max branchpoint generation | unbounded |

Therefore a candidate branch is not penalized for:

- attaching deep in the existing tree,
- producing a very long root-to-terminal path,
- increasing terminal path resistance,
- adding hundreds of branchpoints along a path,
- forming a biologically awkward territory shape.

This is the strongest explanation for the terminal path audit numbers.

## Why p50 Is Zero

The run uses deterministic target sampling and `snap_terminal_to_target=true`.
When a grown branch is routed near a selected target point, the terminal can add
a short final segment directly to that target if the snap segment remains in the
route mask and is no longer than 1.5 mm.

Many sampled target points therefore become exact terminal vertices. Their
nearest-vessel distance is zero, which drives:

```math
p50 = 0.
```

This is not a bug, but it means p50 is no longer a good measure of general
tissue spacing for these snapped deterministic runs. p95 and full distance
histograms are more informative.

## Why Max Coverage Is Still 3 mm

The run optimizes and reports p95, not max distance. It still selects individual
frontiers beyond the supply radius, but late in the run those candidates become
hard to add. The final debug logs show seed 1 repeatedly trying four remaining
frontiers and rejecting them at add time:

```text
frontiers=4 route_empty=0 prepared_empty=0 route_geometry_rejected=0
hydraulic_rejected=0 add_rejected=4
```

So the 3 mm max is a small residual outlier set, not a global coverage failure.
For a serious full run, however, those outliers should be audited spatially.
If they cluster near boundaries, small disconnected mask features, or snap
artifacts, they can be handled explicitly. If they sit in real tissue, the
objective needs a max-distance or tail penalty.

## Speed Analysis

The run finished in about 22 hours 20 minutes. The output/export phase was not
the main cost: the 600 MB hemodynamic CSV and 1.1 GB topology audit were written
around 15:41-15:42, just minutes after growth ended. The expensive part was
growth itself.

The graph is very large:

```math
|V| = 12.9\ \mathrm{M}, \qquad |E| = 386.7\ \mathrm{M}.
```

The GPU distance backend accelerates distance ownership updates, but the CUDA
kernel is still brute-force over the new segment slice:

```math
O(N_\mathrm{targets} \cdot N_\mathrm{new\ segments}).
```

For this run:

```math
N_\mathrm{targets} = 1.25\ \mathrm{M}.
```

A large weighted round can add tens of thousands of branches for seed 1. Since
each routed branch becomes multiple densified segments, a single large round can
mean hundreds of thousands of new segments. That creates hundreds of billions
of point-segment distance tests in one incremental update.

This explains why early rounds got slow even though the machine had a strong
GPU. The GPU is used, but the algorithm is still doing enormous global work.
The CPU also remains important because graph construction, A* routing, frontier
selection, CSV output, and much of the orchestration are CPU-side.

Observed timing clues:

- GPU initial distance scan over all seeds and 1.25M targets: 10.46 s.
- Round 1: 59.6 s.
- Round 5: 175.8 s.
- Round 10: 11,263.7 s, when the dominant seed had grown very large.
- Checkpoints at rounds 7-13 were roughly three hours apart.
- After p95 was effectively at the threshold, later rounds were about 0.06 s.

The severe cost is therefore not "GPU unavailable"; it is the combination of
global target scans and large per-round segment batches.

## Speed Improvements

Highest-impact speed changes:

1. Replace brute-force GPU incremental scans with a spatially culled distance
   update. Only target points near the new segment bounding boxes, or whose
   current distance could actually improve, should be checked.

2. Use a GPU distance transform on the voxel lattice. Because targets and route
   points are voxel based, rasterizing vessels to a grid and running a masked
   Euclidean distance transform could update coverage in roughly `O(V)` instead
   of `O(P*S)` for large batches.

3. Split distance ownership across multiple GPUs. The target point array can be
   partitioned by rows:

   ```math
   X = X_1 \cup X_2 \cup \cdots \cup X_G.
   ```

   Each GPU updates `min_dist` and `owner` for its own target block. This has
   almost no mathematical effect because target points are independent for the
   distance update.

4. Move the route graph to a compact CSR representation. The current
   `Vector{Vector{Int}}` neighbor/cost structure is convenient but heavy for
   386M undirected edges.

5. Use an implicit voxel-neighbor graph or multiresolution route graph. The
   current graph stores an enormous k-nearest-neighbor graph. A local implicit
   6/18/26-neighbor lattice graph, with optional anisotropic costs, may be much
   cheaper and more physically interpretable.

6. Add a maximum per-seed per-round batch cap. Current normalized root weights
   can make seed 1 add huge batches. Smaller batches will not remove total
   work, but they make timing predictable, improve checkpoint granularity, and
   reduce catastrophic multi-hour rounds.

7. Write binary/columnar outputs for large audits. CSV is acceptable for small
   runs but painful at 5M to 50M rows. Arrow, Parquet, JLD2, or a documented
   binary schema would be faster and smaller.

8. Keep concise progress logs and write detailed per-seed state to sidecar CSV.
   Very long log lines are hard to inspect and expensive to move around.

## Reusability Improvements

The right-leg workflow is powerful but monolithic. For reuse and future full
runs, split it into stable layers:

1. `RunConfig`: parse TOML/JSON/env/CLI once, with units and defaults explicit.
2. `AnatomyBuild`: XCAT NRB/raw parsing, masks, target domains, route domains.
3. `SeedBuild`: fixed arteries, growth seeds, veins, seed audits.
4. `GrowthPlan`: branch caps, demand weights, territory priors, stopping rules.
5. `GrowthExecution`: call `grow_trees_mcp!`, checkpoint, resume.
6. `ExportPlan`: hemodynamic CSV, topology audit, visual samples.
7. `RunAnalysis`: standard post-run audit and dashboard generation.

Also add:

- a schema version to every audit CSV,
- a machine-readable `run_config.toml` copied into every output directory,
- a machine-readable `run_result.json` summary,
- a `scripts/analyze_run_audits.py` style standard analyzer,
- hard tests for p95 stop semantics, branch-cap semantics, territory floors,
  orphan grown roots, and flow-export parentage.

The launch policy should also be encoded:

- serious heavy runs output under `/media/molloi-lab/2TB4/Artin`,
- trial/semi-heavy runs may run on the SSH machine but should not silently fill
  the shared disk,
- GPU availability must be checked before launch,
- run metadata should record `CUDA_VISIBLE_DEVICES`, GPU name, repo commit or
  source copy, and full command line.

## Mathematical Improvements

The current objective is a greedy coverage process. A more explicit objective
would make the model easier to defend:

```math
J(T)
= \int_{\Omega} \rho(x)\, d(x,T)^p\, dx
  + \lambda_L \sum_{e \in T} L_e
  + \lambda_R \sum_{\ell \in \mathrm{terminals}} R_\ell
  + \lambda_B \sum_{\ell \in \mathrm{terminals}} B_\ell.
```

Where:

- `Omega` is target tissue,
- `rho(x)` is tissue demand density,
- `d(x,T)` is nearest-vessel distance,
- `L_e` is segment length,
- `R_l` is terminal path resistance,
- `B_l` is branchpoint depth.

The current run effectively uses a hard supply radius and a greedy farthest
point frontier, with most of the regularization weights set to zero.

Better mathematical options:

1. Demand-weighted centroidal Voronoi / optimal transport:

   ```math
   \min_{\{c_i\}}
   \int_{\Omega} \rho(x)\min_i \|x-c_i\|^2 dx
   ```

   with fixed-root/territory constraints.

2. Tail-aware coverage:

   ```math
   J_\mathrm{tail} =
   Q_{0.95}(d) + \alpha Q_{0.99}(d) + \beta \max(d).
   ```

3. Balanced territory assignment:

   ```math
   m_i^\mathrm{min} \le
   \int_{\Omega_i} \rho(x)\,dx
   \le m_i^\mathrm{max}.
   ```

4. A hard/soft branch-count mode distinction:

   - hard: grow exactly `N` terminals unless impossible,
   - soft: grow up to `N` terminals until coverage target is met.

5. Separate conduit distance from perfusion-territory distance. A trunk segment
   should route flow, but it should not automatically count as a terminal supply
   site for all nearby tissue.

## Physics Improvements

Current grounded parts:

- Fixed XCAT arteries are input geometry, not guessed.
- Diameter propagation uses Murray-style scaling:

  ```math
  d = d_t N^{1/\gamma}.
  ```

- Hydraulic resistance audits use Poiseuille-like scaling:

  ```math
  R \propto \frac{L}{d^4}.
  ```

- Branches are constrained to a legal route mask.

Weak or missing physics:

1. No pressure/flow solve during growth.

   The growth model does not solve:

   ```math
   Q_e = \frac{p_i - p_j}{R_e}
   ```

   with Kirchhoff conservation:

   ```math
   \sum_{e \in \mathrm{in}(v)} Q_e
   =
   \sum_{e \in \mathrm{out}(v)} Q_e + q_v.
   ```

2. No shear-stress remodeling.

   A standard flow-coupled diameter relation would be linked to flow:

   ```math
   d \propto Q^{1/3}
   ```

   or to a wall-shear target:

   ```math
   \tau_w = \frac{32\mu Q}{\pi d^3}.
   ```

3. No non-Newtonian apparent viscosity.

   Poiseuille resistance with constant viscosity is a good first-order guard,
   but small vessels need diameter/hematocrit-dependent apparent viscosity for
   serious hemodynamic claims.

4. No gravity-coupled growth objective.

   The hemodynamic export records gravity head, but the growth objective does
   not use hydrostatic pressure. A vertical leg can have nontrivial pressure
   gradients.

5. No compliance/pulsatility.

   This may be acceptable for geometry generation, but should be stated clearly.

6. No calibrated pressure drop or terminal demand.

   Without a physiological pressure/perfusion target, path resistance can be
   audited but not declared correct.

Recommended physics next step:

Run a smaller/semi-heavy flow-aware growth where candidate scoring includes:

```math
S(x)
= \frac{\max(d(x,T)-r_\mathrm{supply},0)}
{1
 + \lambda_R \log(1 + R_\mathrm{new}/R_\mathrm{ref})
 + \lambda_P L_\mathrm{path}/L_\mathrm{ref}
 + \lambda_B B}.
```

The code already has hooks for these terms. They were just set to zero in this
run.

## Biology Improvements

Current biological strengths:

- Major arteries are fixed/imported.
- Growth is constrained to XCAT-derived anatomy.
- The run uses all eligible right-leg artery seeds rather than inventing a
  single arbitrary root.
- Murray scaling gives a biologically motivated diameter hierarchy.

Biological weaknesses:

1. Uniform soft-tissue demand.

   The target demand audit shows one class:

   ```text
   nrb_soft_target, demand_weight=1.0, sampled_fraction=1.0
   ```

   Muscle, skin, fat, connective tissue, and foot/leg envelope voxels are not
   assigned different metabolic demand. That is mathematically clean, but it is
   biologically weak.

2. No anatomical compartment territories.

   Real arterial territories follow named branches, fascial compartments, and
   distal branching anatomy. The current weighted Voronoi territory lets one
   long trunk dominate because it is spatially close.

3. No distinction between conduit and local perfusion supply.

   A femoral trunk passing near tissue should not be equivalent to a dense
   local arteriole bed. The current nearest-vessel distance treats any vessel
   segment as supply geometry.

4. Terminal diameter interpretation.

   A 20 um terminal is closer to an arteriole/precapillary scale than a full
   capillary bed representation. This run used `terminal_bed_mode=false`, so
   the downstream bed is not modeled.

5. Branchpoint generations are biologically high.

   The raw segment generation is partly inflated by 0.5 mm densification, but
   the branchpoint generation itself is also very high. That suggests the tree
   is too deep or too chain-like.

6. No validation against known morphometry.

   The model should be checked against expected distributions:

   - branch length by order,
   - diameter by order,
   - bifurcation angle by order,
   - tortuosity by order,
   - terminal density by tissue class,
   - perfusion territory per named artery,
   - path resistance / pressure drop.

## Concrete Changes To Test Next

I would not jump from this exact setup to a full serious run. I would run one
more semi-heavy experiment with these changes.

### 1. Keep p95, But Make The Stop Semantics Explicit

Add an objective mode:

```text
VTS_TARGET_COUNT_MODE=soft_cap | hard_count
VTS_COVERAGE_STOP_MODE=p95_only | p95_and_max | none
```

Then make `target_max_distance_cm=Inf` mean "max disabled", not "p95 stop
disabled".

### 2. Turn On Candidate Ranking And Path/Flow Penalties

Use a semi-heavy test with:

```text
frontier_candidate_factor > 1
hydraulic_rank_candidate_factor > 1
path_length_cost_weight > 0
branchpoint_depth_cost_weight > 0
hydraulic_cost_weight > 0
```

Do not pick large weights arbitrarily. Start small and compare:

- p95,
- p99,
- max distance,
- terminal path length p95,
- branchpoint-generation p95,
- root territory distribution,
- resistance p95.

### 3. Preserve Anatomical Seed Floors

Use maintained territory floors or explicit territory priors so early dominant
seeds cannot permanently steal all territory:

```text
VTS_MAINTAIN_INITIAL_TERRITORY_FLOOR=true
```

But the deeper fix is to define anatomical territories rather than relying only
on weighted distance to the full fixed tree.

### 4. Separate Conduit Ownership From Perfusion Ownership

For territory assignment, test one of:

- distance to predicted/perfusion branches only,
- distance to distal outlets only,
- distance to fixed trunk with reduced conduit weight,
- named-root anatomical territories with balanced optimal transport.

The fixed XCAT arteries must remain in the model. The question is not whether
to remove them; the question is whether every point near a conduit should count
as perfused by that conduit.

### 5. Add Terminal Beds For 20um Runs

For flow-facing output, consider:

```text
terminal_bed_mode=true
terminal_bed_diameter_um=<calibrated capillary/bed scale>
```

This would treat 20 um routed branches as explicit arteriolar supply points and
represent the downstream microvascular bed separately.

### 6. Add Standard Run Health Gates

Before a full run is considered good enough, require:

| Gate | Suggested threshold to tune |
|---|---:|
| p95 coverage | at or below target radius |
| p99 coverage | reported and bounded |
| max coverage | audited; no unexplained clusters |
| root territory entropy | no unexplained single-seed domination |
| terminal path length p95 | physiologically plausible |
| branchpoint generation p95 | physiologically plausible |
| orphan grown roots | 0, or explained virtual roots only |
| route repairs | low count and small shifts |
| hemodynamic resistance p95 | calibrated against pressure/perfusion target |

## Full-Run Recommendation

The current simulator is good enough for semi-heavy geometry experiments and for
testing the output/flow pipeline. It is not yet good enough for a serious full
run that we would want to defend biologically and hemodynamically.

The best next run is not "more branches with the same objective". The best next
run is a semi-heavy calibration run with:

- explicit p95 stop semantics,
- path/branchpoint/hydraulic candidate scoring enabled,
- maintained or anatomical seed territories,
- terminal-bed representation if 20 um is being used as an arteriole endpoint,
- standard post-run audit thresholds.

Only after those diagnostics improve should we spend shared-mount time on the
next full heavy run.
