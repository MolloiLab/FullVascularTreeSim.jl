# Prescribed Outlet-Site Construction

## Purpose

The outlet locations and the vascular routes solve different mathematical
problems. Outlet planning discretizes the declared tissue demand into a fixed
number of terminal demand units. Constrained constructive optimization then
connects every unit to the supplied arterial tree. Accepted vessels are never
moved, pruned, subdivided, or repaired afterward.

Let the target tissue be $\Omega$, with nonnegative demand density
$\rho(\mathbf{x})$. Its total demand mass is

$$
M=\int_\Omega \rho(\mathbf{x})\,d\mathbf{x}.
$$

For $N$ prescribed outlets, the intended demand represented by each site is
$M/N$. Uniform demand uses $\rho=1$. A weighted run approximates the integral
by allocating site counts to declared tissue classes in proportion to their
demand mass. Those weights are inputs; they are not inferred physiology.

## BCC Volumetric Discretization

The reference planner uses a body-centered cubic (BCC) lattice. A conventional
cubic BCC cell of side $h$ contains two lattice sites, so its volume per site is

$$
v_s=\frac{h^3}{2}.
$$

Matching the mean site volume to $V_\Omega/N$ gives

$$
h_0=\left(\frac{2V_\Omega}{N}\right)^{1/3}.
$$

The BCC Voronoi cell is a truncated octahedron. This provides a deterministic,
isotropic, quasi-uniform three-dimensional starting plan without fitting outlet
locations to a completed tree. The implementation tunes $h$ near $h_0$ so the
masked lattice contributes no more than $N$ sites. If clipping at an irregular
boundary leaves a deficit, it completes the set by greedy farthest-point
sampling over foreground voxel centers.

If $B$ is the retained BCC set and $S_k$ contains the first $k$ completion
sites, the next site is

$$
\mathbf{s}_{k+1}
=\arg\max_{\mathbf{x}\in C}
\min_{\mathbf{y}\in B\cup S_k}
\|\mathbf{x}-\mathbf{y}\|_2,
$$

where $C$ is the finite set of legal foreground voxel centers. Distances are
updated after every insertion. This fixes the former one-shot completion rule,
which measured every supplement only against $B$ and could place two new sites
one voxel apart. The rule is a deterministic maximin numerical discretization;
it is not a claim about biological outlet positioning.

For a uniform distribution, Barnes and Sloane proved that BCC minimizes mean
squared quantization error among three-dimensional lattice quantizers. That
result supports the interior lattice for a uniform $L^2$ discretization; it does
not prove the present clipped plan is p95-optimal or biologically realized:
[Barnes and Sloane, 1983](https://doi.org/10.1137/0604005).

This boundary completion is an explicit numerical approximation. It does not
make every clipped cell exactly equal in volume, and the resulting sites are
not claimed to be measured artery endpoints or a solved centroidal Voronoi
tessellation. The exact-count plan is therefore audited rather than assumed to
meet coverage.

## Separate Acceptance Quadrature

Construction sites $S=\{\mathbf{s}_j\}_{j=1}^N$ and audit points
$X=\{\mathbf{x}_i\}_{i=1}^K$ are distinct arrays with distinct roles. The
preconstruction site distance is

$$
\sigma_i=\min_j\|\mathbf{x}_i-\mathbf{s}_j\|_2.
$$

The reference 8 um confirmation uses BCC sites but a systematic volume
quadrature for $X$. At the selected ROI and 0.1 cm voxel resolution, 400,000
audit points place approximately two volume-weighted samples in every target
voxel. Neither frontier selection nor branchpoint optimization can alter these
audit locations.

Every planned-site transaction must add exactly one terminal and end within
the geometric tolerance $\varepsilon_g$ of its prescribed site. If the final
tree centerline set is $T$ and all sites commit, then

$$
\delta_i=\operatorname{dist}(\mathbf{x}_i,T)
\leq \sigma_i+\varepsilon_g.
$$

Quantiles are monotone under pointwise bounds, hence

$$
Q_{0.95}(\delta)
\leq Q_{0.95}(\sigma)+\varepsilon_g.
$$

The GPU nearest-site preflight therefore supplies a useful construction
certificate: a site plan that fails the declared p95 threshold cannot be
rescued by routing and is rejected before the expensive route graph is built.
A passing plan proves only geometric achievability. Route-domain, topology,
finite-radius clearance, fixed-capacity, and exact terminal-count constraints
must still pass during construction.

The preflight also computes the exact closest pair of planned sites. The
reference workflow requires that pair to be separated by at least the shortest
route-grid step. This is a numerical resolvability guard, not a physiological
minimum-vessel-spacing law. The measured site separation, required separation,
pair identifiers, and margin are written to the audit CSV.

## Construction Order

Before growth, every outlet is certified against the immutable supplied-vessel
capsules. For terminal radius $r_t$ and fixed segment radius $r_e$, a site must
satisfy

$$
\operatorname{dist}(\mathbf{s}_i,e)\ge r_t+r_e.
$$

An illegal site is replaced before construction by the nearest legal target
voxel center that preserves the route-grid separation guard. Legal BCC sites
remain unchanged. The resulting plan is reevaluated against the independent
coverage quadrature, so a clearance replacement cannot bypass the p95 gate.

The active prospective constructor partitions the fixed outlet set into a
balanced binary hierarchy. A deterministic territorial schedule establishes
both immediate daughters before descending through either one, then completes
that territory before unrelated distal territories. Every segment is built at
its final Murray radius. This order is a numerical construction schedule, not
a claim about developmental chronology. See
[prospective-hierarchical-construction.md](prospective-hierarchical-construction.md).

Every unserved site also retains a finite-radius access port. A proposed
nonterminal edge $E_e$ must satisfy

$$
\operatorname{dist}(\mathbf{s}_i,E_e)\ge r_e+r_t.
$$

Only the terminal daughter assigned to $\mathbf{s}_i$ may exempt that site.
This prevents an ancestor branchpoint or lumen from occupying a future outlet
boundary condition.

The incremental comparison mode ranks unserved sites by exact current-tree
distance and prepares bounded farthest-first batches. It remains available for
sensitivity tests but is no longer the reference route for a full prescribed
plan because later Murray radius growth can invalidate earlier clearance.

For that incremental comparison mode, the first priority is

$$
s_t\in\mathop{\arg\max}_{s\in U_t}\operatorname{dist}(s,T_t).
$$

Deterministic site identifiers break equal-distance ties. Batched execution
approximates the sequential priority only within the declared frozen-distance
batch; the full CUDA distance field is refreshed between batches.

An exact target can lie on the final route edge while the nearest graph center
lies just beyond it. In that case, appending the target would retrace part of
the edge and violate self-clearance. The constructor shortens that final edge
to the target before the transaction. This is path canonicalization during
construction, not endpoint repair after a tree has been accepted.

A p95 stall rule is not a valid stopping condition for a prescribed plan. The
constructor therefore continues until every site commits or an exhaustive
feasibility pass proves that no eligible transaction can be added. Partial
trees remain diagnostic and are blocked from production export.

## Model Boundary

Outlet planning is grounded as a deterministic discretization of a declared
demand measure. It is not a biological law that capillary outlets form a BCC
lattice. Biological credibility still depends on the input tissue support,
demand density, terminal count, terminal diameter, and morphometric validation.
The BCC plan should be replaced or warped when measured perfusion or observed
terminal-density maps are available; the construction engine need not change.
Density-weighted centroidal Voronoi tessellation is a mathematically established
option for that future planner, but it is not what the current BCC completion
claims to compute: [Du, Faber, and Gunzburger,
1999](https://doi.org/10.1137/S0036144599352836).
