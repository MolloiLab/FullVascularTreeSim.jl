# Final Terminal Coverage

This note records the distinction between routed-growth coverage and final
terminal coverage in the right-leg 8um workflow.

## Equal-Volume Radius

For a target tissue volume $`V`$ and a terminal count $`N`$, the model's
auto supply radius is

```math
r_{\mathrm{supply}}
=
\left(\frac{3V}{4\pi N}\right)^{1/3}.
```

For the full right-leg target volume used in the 8um run,

```math
V \approx 12909.839\ \mathrm{cm}^3.
```

For $`N=20{,}000{,}000`$ final terminals,

```math
r_{\mathrm{supply}}
\approx
0.0536\ \mathrm{cm}
=
0.536\ \mathrm{mm}.
```

Using the routed 200um scaffold count $`N=1221`$ gives

```math
r_{\mathrm{supply}}
\approx
1.3616\ \mathrm{cm}
=
13.616\ \mathrm{mm},
```

This is the correct characteristic scale for the 200um scaffold, but it is not
the final 8um acceptance scale. A final 8um claim still requires the independent
0.536 mm exported-geometry audit.

For the selected nominal 20um scaffold, each routed terminal produces 16 final
8um leaves. The exact Murray-equivalent routed-bed diameter is

```math
d_{\mathrm{growth}}=8\,\mu\mathrm{m}\;16^{1/3}
=20.1587\,\mu\mathrm{m},
```

so integer subdivision neither creates nor destroys diameter capacity. The two
spatial scales are

```math
r_{\mathrm{final}}=0.536\ \mathrm{mm},
```

```math
r_{\mathrm{growth}}
=r_{\mathrm{final}}16^{1/3}
\approx1.351\ \mathrm{mm}.
```

## Routed-Scale Versus Final-Scale Runs

The simulator can run in two materially different modes:

- Explicit final-scale growth: `VTS_EXPLICIT_TERMINAL_UM` equals
  `VTS_TERMINAL_UM`. A 20M 8um run routes and optimizes 20M terminal-scale
  target samples. This is the mathematically direct way to target the
  $`0.536\ \mathrm{mm}`$ supply radius, but it is expected to be much slower.
- Scaffold plus local subdivision: `VTS_EXPLICIT_TERMINAL_UM` is larger than
  `VTS_TERMINAL_UM`. This can create
  tens of millions of 8um CSV rows quickly, but those rows are local Murray
  subdivisions around the routed scaffold terminals. They should not be read as
  proof of sub-millimeter tissue coverage unless an independent final-coverage
  audit confirms it.

The reference 8um launcher uses the Murray-exact 20.1587um routed bed and then
requires the exact final-CSV topology and 99% DKW coverage audit. An explicit
8um route remains the limiting direct discretization; coarser routed beds are
approximations whose acceptability is decided only by final geometry.

## Coverage Metric Guards

For `final_subdivision` runs, the final audit radius is based on

```math
N_{\mathrm{final}}
=
N_{\mathrm{routed}}
\times
f_{\mathrm{subdivision}},
```

not only $`N_{\mathrm{routed}}`$. The routed-growth radius is then derived by
volume conservation:

```math
r_{\mathrm{growth}}
=r_{\mathrm{final}}f_{\mathrm{subdivision}}^{1/3}.
```

This keeps the discretization levels distinct. The scaffold is judged at its
parent-territory scale, while the subdivided exported geometry is judged at the
final-terminal scale.

By default, the growth coverage sample count follows the configured count
through the coverage multiplier. It is numerical quadrature resolution, not a
physical terminal count.

The physical supply-radius count and the numerical growth quadrature count are
now separable. `VTS_COVERAGE_SAMPLE_COUNT` may be used to choose fewer target
samples for branch placement while keeping $`N_{\mathrm{final}}`$ in the
equal-volume radius equation. Any such run must be judged by the independent
final exported-geometry audit, because fewer growth samples are a numerical
approximation, not a change in the 8um terminal-count claim.

For streamed subdivision, the actual final leaf count after domain constraints
is also checked. The serious launcher sets
`VTS_MIN_STREAMED_FINAL_LEAF_FRACTION=1.0`: boundary steering/shortening may
alter local idealized geometry, but an unplaceable branch cannot silently
reduce the declared terminal-count input.

The production workflow also requires every sampled target to lie in the legal
route domain and bounds the target-to-graph snap distance. These guards prevent
unreachable demand points from being repeatedly projected onto the same route
boundary node.
