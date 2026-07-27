# Recommended Construction Roadmap

## Active Construction Algorithm

The active reference path first prescribes a quasi-uniform BCC discretization
of the declared tissue demand, then connects every site by constrained
minimum-work construction. This removes online terminal-location drift while
retaining exact route-domain, Murray-capacity, and finite-radius constraints.

## Recommended Next Algorithm

Replace repeated global routing to the fixed sites with a hierarchical,
demand-partitioned CCO constructor.

1. Partition the prescribed outlet sites into two balanced connected
   territories under the fixed root capacity and demand weights.
2. Solve a constrained bifurcation location for the two child territories by
   minimizing incremental vascular cost while enforcing the route domain and
   finite-radius clearance.
3. Recurse independently inside each territory until every prescribed site is
   the endpoint of one terminal demand unit at the requested diameter.
4. Construct independent subtrees concurrently on the GPU.
5. Solve each branchpoint and its local child directions jointly before that
   subtree transaction is committed; accepted geometry is never moved later.
6. Commit subtree roots through the same exact transaction and conflict graph.

This turns most work into predictable divide-and-conquer construction. It also
reduces repeated global nearest-tree searches and produces GPU work units with
stable memory layouts.

## Objective Status

The active constructor now uses the identifiable normalized Murray work

$$
J=\sum_e L_e\left[
n_e^2\left(\frac{d_t}{d_e}\right)^4
+2\left(\frac{d_e}{d_t}\right)^2\right],
$$

with incremental upstream flow and diameter changes included during attachment.
It adds no fitted relative weight because terminal flow and common viscosity
cancel under the declared equal-flow model. The old minimum-volume objective is
retained as an explicit sensitivity option.

A future calibrated objective family may be

$$
J=\alpha V+\eta\sum_e\frac{8\mu_e L_eQ_e^2}{\pi r_e^4}
+\zeta\sum_i w_i\delta_i^2,
$$

with $\mu_e$ diameter-dependent and $Q_e$ derived from measured heterogeneous
demand. Parameters $\alpha$, $\eta$, and $\zeta$ must come from external
measurements or a documented calibration set; they must not be tuned merely to
make one run look vascular.

## Accuracy Work Before A Production Claim

- Calibrate $\gamma(d)$ and length/diameter statistics against right-leg
  morphometry.
- Replace uniform demand with externally sourced tissue-specific perfusion
  weights and uncertainty ranges.
- Validate segment length, branch angle, asymmetry, tortuosity, Strahler order,
  and spatial coverage distributions, not p95 alone.
- Add diameter-dependent viscosity and phase separation when the corresponding
  hematocrit and flow boundary conditions are available.
- Perform resolution convergence at the route-mask and graph scales.
- Compare multiple seeds and demand quadratures to quantify construction
  variability.

The recommended next run is a semi-heavy confirmation batch after these direct
construction tests pass. A 20 million terminal full run should not be launched
solely because the code completes; it should follow morphology and runtime
validation of the new hierarchy or, at minimum, the current direct constructor.
