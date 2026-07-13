# Topology And Flow-Ready Export Equations

This file documents the equations used by simulator-side topology audits and
flow-ready CSV exports. These exports do not solve downstream flow; they write
geometry, topology, resistance, and bookkeeping values for later tools.

Relevant source:

- `src/flow_export.jl`

## Rooted-Tree Invariants

For a valid source tree with $|V|$ vertices and $|E|$ segments:

```math
|E|=|V|-1,\qquad \#\{v:\mathrm{parent}(v)=0\}=1.
```

Every nonroot vertex has exactly one incoming segment whose start is its parent.
Any junction containing a predicted child has at most two children. Rejected
growth proposals are non-mutating, so they cannot leave degree-two fragments.
`tree_topology_audit` checks these properties before export.

## Segment Length And L/D

For segment endpoints $\mathbf{a}$ and $\mathbf{b}$:

```math
L_s =
\left\lVert \mathbf{b}-\mathbf{a} \right\rVert_2
```

The length-to-diameter ratio is:

```math
\frac{L_s}{d_s}
```

This appears in topology and diameter-order audit CSVs.

## Path Length

For a vertex $v$, the path length from its root is the sum of upstream segment
lengths:

```math
L_{\mathrm{path}}(v)
=
\sum_{s\in P(v)} L_s
```

where $P(v)$ is the root-to-vertex segment path.

## Path Resistance

Simulator-side path resistance is the series sum:

```math
R_{\mathrm{path}}(v)
=
\sum_{s\in P(v)}
\frac{8\mu L_s}{\pi(d_s/2)^4}
```

This is an audit/export quantity.

## Generation

The simple segment generation increments by one for each traversed segment:

```math
g_s = g_{\mathrm{parent}(s)} + 1
```

with root-child segments assigned generation one.

## Branchpoint Generation

Degree-2 vertices are treated as polyline samples rather than physiological
generations. A child segment increments branchpoint generation only when it
leaves a true branchpoint:

```math
g^{B}_s =
g^{B}_{\mathrm{parent}(s)}
+
\mathbf{1}\{\#\mathrm{children}(v_{\mathrm{start}})\ne 1\}
```

Root-child segments start at branchpoint generation one.

Why this equation is used: a routed vessel is represented by many polyline
segments, but those samples should not be counted as biological branch
generations.

## Strahler Order

For a terminal vertex:

```math
S(v)=1
```

For an internal vertex with child orders $\{S(c)\}$:

```math
S(v)
=
\begin{cases}
S_{\max}+1, & \text{if at least two children have } S_{\max} \\
S_{\max}, & \text{otherwise}
\end{cases}
```

where:

```math
S_{\max} = \max_c S(c)
```

A segment's Strahler order is the order of its end vertex.

## Collapsed Degree-2 Flow Chains

For hemodynamic CSV export, consecutive exportable degree-2 segments can be
collapsed into a single flow segment. The total chain length is:

```math
L_{\mathrm{chain}}
=
\sum_{s\in C} L_s
```

The total chain resistance is:

```math
R_{\mathrm{chain}}
=
\sum_{s\in C} R_s
```

The chain chord length is:

```math
L_{\mathrm{chord}}
=
\left\lVert
\mathbf{x}_{\mathrm{end}}-\mathbf{x}_{\mathrm{start}}
\right\rVert_2
```

The chain tortuosity is:

```math
\tau_{\mathrm{chain}}
=
\frac{L_{\mathrm{chain}}}{L_{\mathrm{chord}}}
```

with $\tau=1$ if the chord is numerically zero.

## Equivalent Diameter For A Collapsed Chain

Given a collapsed chain with total length $L_{\mathrm{chain}}$ and total
series resistance $R_{\mathrm{chain}}$, the equivalent radius is solved from
Poiseuille:

```math
R_{\mathrm{chain}}
=
\frac{8\mu L_{\mathrm{chain}}}{\pi r_{\mathrm{eq}}^4}
```

Therefore:

```math
r_{\mathrm{eq}}
=
\left(
\frac{8\mu L_{\mathrm{chain}}}
{\pi R_{\mathrm{chain}}}
\right)^{1/4}
```

and:

```math
d_{\mathrm{eq}} = 2r_{\mathrm{eq}}
```

This is implemented by `_equiv_diameter_for_resistance`.

Why this equation is used: it lets a collapsed flow segment preserve the same
series Poiseuille resistance as the detailed polyline chain.

## Gravity Head

The export computes vertical pressure head from start-to-end elevation change:

```math
\Delta z = z_{\mathrm{start}}-z_{\mathrm{end}}
```

In cgs units:

```math
\Delta P_{\mathrm{grav}}
=
\rho g \Delta z
```

Converted to mmHg:

```math
H_{\mathrm{mmHg}}
=
\frac{\rho g \Delta z}{1333.22}
```

where defaults are:

```math
\rho = 1.06 \ \mathrm{g/cm^3}
```

```math
g = 980.665 \ \mathrm{cm/s^2}
```

## Terminal Bed Flag

A flow-export row is marked as a terminal bed when it has no exported arterial
children:

```math
\mathrm{terminal\_bed}
=
\mathbf{1}\{\#\mathrm{exported\_children}=0\}
```

Sub-threshold arterial children are counted as pruned children so terminal
accounting is not silently dropped.

Compact topology and hemodynamic exports describe the materialized routed tree.
For extreme streamed subdivision, the final arterial CSV contains additional
8um rows; `final_geometry_topology_audit.csv` is the authoritative complete-row
topology gate for that file.

## Virtual Inlets

If enabled, virtual inlet rows have:

```math
L=0,\quad R=0
```

and use the maximum child diameter as the inlet diameter. They are bookkeeping
nodes that give downstream flow tools a single parent for root children.
