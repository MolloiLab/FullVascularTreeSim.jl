# Notation And Units

This file defines the common notation used by the equation docs. The
implementation uses centimeters internally unless an output column explicitly
converts to millimeters or micrometers.

Relevant source:

- `src/domain_builder.jl`
- `src/growth_tree.jl`
- `src/flow_export.jl`
- `examples/right_leg_xcat_50um_gpu.jl`

## Coordinate Vectors

A point in the anatomical domain is represented as:

```math
\mathbf{x} = (x,y,z) \in \mathbb{R}^3
```

All internal coordinates are in centimeters. Segment endpoints are:

```math
\mathbf{a}, \mathbf{b} \in \mathbb{R}^3
```

The Euclidean length of a segment is:

```math
L(\mathbf{a},\mathbf{b}) =
\left\lVert \mathbf{b}-\mathbf{a} \right\rVert_2
```

For a polyline path with vertices
$(\mathbf{p}_0,\mathbf{p}_1,\ldots,\mathbf{p}_m)$, the path length is:

```math
L_{\mathrm{path}} =
\sum_{i=1}^{m}
\left\lVert \mathbf{p}_i-\mathbf{p}_{i-1} \right\rVert_2
```

This is implemented by `_path_total_length`, `_path_length_from_anchor`, and
the export helpers that accumulate segment length.

## Unit Conversions

The simulator commonly receives terminal diameters in micrometers and converts
them to centimeters:

```math
d_{\mathrm{cm}} = \frac{d_{\mathrm{um}}}{10^4}
```

The output CSV conversions are:

```math
L_{\mathrm{mm}} = 10 L_{\mathrm{cm}}
```

```math
d_{\mathrm{um}} = 10^4 d_{\mathrm{cm}}
```

For XCAT centerline inputs in `growth_tree_from_xcat`, XCAT coordinates and
radii are scaled by `0.1` to convert millimeters to centimeters:

```math
\mathbf{x}_{\mathrm{cm}} = 0.1 \mathbf{x}_{\mathrm{mm}}
```

```math
d_{\mathrm{cm}} = 0.1(r_i+r_{i-1})
```

where `r_i` and `r_{i-1}` are adjacent XCAT radii in millimeters. The sum of
adjacent radii gives a local diameter estimate.

## Voxel Grid Coordinates

A voxel domain stores:

- origin $\mathbf{o}$ in centimeters,
- spacing $\Delta=(\Delta_x,\Delta_y,\Delta_z)$ in centimeters,
- binary mask $M[i,j,k]$.

The center of voxel $(i,j,k)$ is:

```math
\mathbf{x}_{ijk}
= \mathbf{o}
+ \left(i-\frac{1}{2},j-\frac{1}{2},k-\frac{1}{2}\right)
\odot \Delta
```

Here $\odot$ means componentwise multiplication.

## Domain Volume

The physical volume of a voxel mask is:

```math
V =
\left(\sum_{i,j,k} \mathbf{1}\{M[i,j,k]=1\}\right)
\Delta_x\Delta_y\Delta_z
```

This is implemented by `domain_volume_cm3`.

## Diameter, Radius, And Resistance Units

Hydraulic formulas use cgs units:

- length in centimeters,
- diameter and radius in centimeters,
- dynamic viscosity in Poise,
- resistance in cgs pressure-flow units.

The radius corresponding to diameter $d$ is:

```math
r = \frac{d}{2}
```

The default blood viscosity used by simulator-side resistance audits is:

```math
\mu = 0.035 \ \mathrm{P}
```

which is 3.5 cP.
