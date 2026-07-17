# Geometric Distance And Indexing

This file documents the distance equations used for nearest-vessel assignment,
anchor selection, and segment spatial acceleration.

Relevant source:

- `src/growth_tree.jl`
- `src/segment_index.jl`
- `src/growth_engine.jl`

## Point-To-Segment Projection

For a point $\mathbf{p}$ and segment endpoints $\mathbf{a}$ and $\mathbf{b}$,
define:

```math
\mathbf{u} = \mathbf{b}-\mathbf{a}
```

If $\lVert \mathbf{u}\rVert_2^2$ is nonzero, the unclamped projection fraction is:

```math
t_0 =
\frac{(\mathbf{p}-\mathbf{a})\cdot\mathbf{u}}
{\mathbf{u}\cdot\mathbf{u}}
```

The segment projection clamps this to the segment:

```math
t = \min(1,\max(0,t_0))
```

The closest point on the segment is:

```math
\mathbf{q} = \mathbf{a} + t\mathbf{u}
```

The distance from point to segment is:

```math
d(\mathbf{p},[\mathbf{a},\mathbf{b}])
=
\left\lVert \mathbf{p}-\mathbf{q} \right\rVert_2
```

For a degenerate segment, the distance is:

```math
d(\mathbf{p},[\mathbf{a},\mathbf{b}])
=
\left\lVert \mathbf{p}-\mathbf{a} \right\rVert_2
```

The code treats a segment as numerically degenerate when:

```math
\lVert \mathbf{b}-\mathbf{a}\rVert_2^2
\le
\varepsilon_L^2,
\qquad
\varepsilon_L = 10^{-6}\ \mathrm{cm}.
```

This is a floating-point geometry guard, not a physiological vessel length.
It corresponds to $10$ nm, far below the resolved vascular geometry in these
runs. The brute-force and spatial-index projection paths use the same
threshold so indexed anchoring and non-indexed anchoring agree on degenerate
segments.

The squared form used by the spatial index is:

```math
d^2
=
\left\lVert
(\mathbf{p}-\mathbf{a}) - t(\mathbf{b}-\mathbf{a})
\right\rVert_2^2
```

These equations appear in `_distance_point_segment_cm`,
`_nearest_tree_segment_projection`, `_point_seg_dist2`, and
`_point_seg_projection_info`.

## Distance To A Tree

For a tree with segment set $S$, the distance from point $\mathbf{p}$ to the
tree is:

```math
d_T(\mathbf{p})
=
\min_{s\in S} d(\mathbf{p},s)
```

If a seed tree has no segments, its distance is the distance to the root
vertex:

```math
d_T(\mathbf{p})
=
\left\lVert \mathbf{p}-\mathbf{x}_{\mathrm{root}} \right\rVert_2
```

This is the geometric foundation for territory assignment and candidate anchor
selection.

## Anchor Projection And Segment Splitting

When a new branch grows toward target point $\mathbf{p}$, the code finds the
nearest segment projection $(s,t,\mathbf{q})$. If:

```math
t_{\min} < t < t_{\max}
```

where $(t_{\min},t_{\max})$ is `anchor_split_range`, the segment is split at
$\mathbf{q}$ and the new branch attaches at that inserted vertex.

If the projection lies outside the allowed split interval, the anchor is the
nearest endpoint:

```math
v_{\mathrm{anchor}}
=
\mathop{\mathrm{arg\,min}}\limits_{v\in\{v_{\mathrm{start}},v_{\mathrm{end}}\}}
\left\lVert \mathbf{p}-\mathbf{x}_v \right\rVert_2
```

Why this equation is used: projection gives the closest geometric attachment to
an existing tree, while `anchor_split_range` is an input guard that can prevent
splitting too close to segment endpoints.

## Uniform Segment Spatial Index

The spatial index partitions space into cubic cells of size $h$. With grid
origin $\mathbf{o}$, a point is assigned to:

```math
c_x =
\left\lfloor \frac{x-o_x}{h} \right\rfloor + 1
```

and similarly for $c_y,c_z$, with clamping to grid bounds.

The default cell size is:

```math
h = \max(3\bar{L},0.01)
```

where $\bar{L}$ is the mean segment length in centimeters.

Each segment is inserted into every grid cell overlapped by its axis-aligned
bounding box. A point query searches outward in cell rings. After ring $r$, let
$B_r$ be the exact Euclidean lower bound from the query point to the union of
all unvisited grid cells. The search stops only when:

```math
B_r^2 > d_{\mathrm{best}}^2.
```

The bound is computed from the six faces of the visited cell cube and remains
valid for queries outside the index bounding box. Randomized tests compare
indexed point, k-neighbor, and segment queries with exhaustive scans.

Why this equation is used: it preserves the same Euclidean point-to-segment
distance objective while avoiding full scans over all segments at every target
point.

## Growth Collision State

The growth engine caches the exact per-segment radii and their maximum for one
accepted tree state:

```math
r_j=\frac{d_j}{2},
\qquad
R_{\max}=\max_j r_j.
```

A failed proposal leaves the tree unchanged, so the cache remains exact. An
accepted branch refreshes the complete state immediately after its Murray and
collision transaction succeeds. Broad-phase queries use $R_{\max}$ only as a
conservative AABB padding; every narrow-phase decision still uses the exact
pairwise clearance $r_{\mathrm{new}}+r_j$. See
[exact-routing-performance.md](exact-routing-performance.md) for the invariance
argument and benchmark.

## Incremental Updates

After a new branch is added, only new segments are scanned for possible target
ownership changes:

```math
d_{\mathrm{new}}(\mathbf{p})
=
\min_{s\in S_{\mathrm{new}}} d(\mathbf{p},s)
```

If the new effective distance is smaller than the current stored value, the
target owner is updated. This is an optimization of the same distance equation,
not a different mathematical model.
