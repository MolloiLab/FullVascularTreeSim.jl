# Construction Equations And Objective

## Supplied State

The fixed XCAT arteries and coronary veins, route domain $\Omega$, microscopic
terminal priors, numerical bed count, demand points
$\{\mathbf{x}_i\}_{i=1}^N$, and model parameters are inputs. They are not
inferred by the simulator. Fixed vascular geometry and diameter are immutable;
a topological split must preserve the exact covered centerline interval and
supplied diameter.

The active full-coronary workflow resolves a Murray-equivalent bundle
interface. If one numerical bed represents $b$ microscopic terminal units of
diameter $d_\mu$, then

$$
d_t=d_\mu b^{1/\gamma}.
$$

Neither $d_t$ nor one explicit predicted terminal should be described as one
observed 8 um vessel. See
[closed-coronary-gpu-architecture-2026-07-28.md](closed-coronary-gpu-architecture-2026-07-28.md).

## Diameter Law

For a predicted segment carrying $n$ equal terminal demand units, the selected
Murray exponent $\gamma$ gives

$$
d(n)=d_t n^{1/\gamma}.
$$

At a binary junction this is equivalent to

$$
d_p^\gamma=d_1^\gamma+d_2^\gamma.
$$

The implementation can use a supplied proximal exponent, distal exponent, and
transition diameter. This piecewise law is a model input. Neither $\gamma=3$
nor the proximal value $\gamma=2$ is a universal biological constant.

Murray's original minimum-work derivation uses steady laminar flow in rigid
circular tubes with Newtonian viscosity. For one segment,

$$
\mathcal{P}(r)
=\frac{8\mu LQ^2}{\pi r^4}+\beta\pi r^2L.
$$

Stationarity gives

$$
r^6=\frac{16\mu Q^2}{\beta\pi^2},
\qquad Q\propto r^3.
$$

Thus the cubic law is mathematically derived only after those physical and
metabolic assumptions are declared.

## Reference Constructive Objective

The reference objective is normalized Murray minimum work. Let every terminal
carry the same flow $q_t$, so a segment carrying $n$ terminal units has
$Q=nq_t$. Let $r_t=d_t/2$. Calibrating the maintenance coefficient at the
terminal scale and dividing by terminal Poiseuille power per unit length gives

$$
j(n,d)
=n^2\left(\frac{d_t}{d}\right)^4
+2\left(\frac{d}{d_t}\right)^2.
$$

The unknown common values of $q_t$ and $\mu$ cancel. For the active
prospective hierarchy, every component already has its final load, so a parent
and two daughters are ranked by

$$
J(x)=j(n_p,d_p)L(a,x)+j(n_1,d_1)L(x,c_1)
     +j(n_2,d_2)L(x,c_2),
$$

over physically admissible branchpoints and routes. The following incremental
formula is retained for the legacy one-terminal-at-a-time constructor:

$$
\Delta J(a,P)=3L(P)
+\sum_{e\in A(a)}L_e
\left[j(n_e+1,d'_e)-j(n_e,d_e)\right].
$$

For predicted ancestors, $d'_e$ is the diameter after the declared Murray count
update. For fixed XCAT arteries, $d'_e=d_e$: the supplied anatomy is immutable,
but its dissipative work still rises because downstream flow changes from
$n_eq_t$ to $(n_e+1)q_t$. If the anchor splits a segment, only the proximal
piece belongs to $A(a)$.

This objective is physical under its declared steady, rigid, circular-tube,
equal-terminal-flow, and common-viscosity model. It does not make constant
viscosity quantitatively correct at 8 um. A piecewise supplied Murray exponent
can also make the diameter law nonstationary for this particular work ledger;
the objective remains a consistent comparison of the supplied radii, but no
longer a joint optimum over radius and geometry.

The full derivation is in
[minimum-work-objective.md](minimum-work-objective.md).

## Legacy Volume Objective

The optional `incremental_vascular_volume` objective is

$$
V(T)=\sum_{e\in T}\frac{\pi d_e^2}{4}L_e,
$$

with candidate increment

$$
\Delta V(a,P)
=\frac{\pi d_t^2}{4}L(P)
+\sum_{e\in A(a)}\frac{\pi L_e}{4}
\left((d'_e)^2-d_e^2\right).
$$

Fixed XCAT volume is excluded because its supplied geometry is immutable.

Every candidate must satisfy the constraints before either objective is useful:

$$
P\subseteq\Omega,
\qquad
\operatorname{dist}(e_i,e_j)\ge r_i+r_j,
$$

plus rooted-tree topology, fixed-segment Murray capacity, route-length and
tortuosity limits, and one-terminal count increase. The minimum declared-cost
candidate is selected only among feasible candidates. Commit repeats the exact
checks and rolls back completely on failure.

## Junction Location

After the best feasible attachment segment and route are found, construction
optimizes the junction once along that segment. If $s$ is arc length from the
segment start, $\mathbf{p}$ is the first fixed route point, and $\mathbf{u}$ is
the segment direction, every objective term independent of $s$ drops out:

$$
F(s)=w_P\|\mathbf{p}-(\mathbf{a}+s\mathbf{u})\|+w_A s+C.
$$

Here $w_P$ is the new-path cost per length and $w_A$ is the incremental cost per
length on the proximal anchor piece. This is a convex one-dimensional problem
with a closed-form minimum. The refined anchor is then routed and checked again;
the original feasible anchor remains available if refinement is infeasible.

## Legacy Incremental Terminal-Scale Attachment Set

The Euclidean nearest anchor is always tested. Up to $k-1$ additional anchors
may be drawn from predicted segments whose diameter and length scales are
comparable to the proposed terminal connector:

$$
\max\left(\frac{d_e}{d_t},\frac{d_t}{d_e}\right)\le \rho_d,
$$

$$
\frac{\max(L_e,L_c)}
{\max(\min(L_e,L_c),d_t,L_{\min})}\le \rho_L.
$$

The reference values $k=8$, $\rho_d=2$, and $\rho_L=4$ are explicit modeling
parameters, not measured physiological constants. This implements the stated
8 um nearest-similar-scale rule during construction, never as a later repair.

## Coverage

The terminal demand measure is discretized before vascular routing. For target
volume $V_\Omega$ and $N$ outlets, the reference BCC lattice starts from

$$
h=\left(\frac{2V_\Omega}{N}\right)^{1/3},
$$

because a cubic BCC cell of side $h$ contains two sites. Boundary clipping and
exact-count completion are audited numerical approximations, not a claim that
the biological outlets form a lattice.

For tissue points and the constructed centerline set $T$,

$$
\delta_i=\min_{e\in T}\operatorname{dist}(\mathbf{x}_i,e).
$$

The reported p95 is the empirical 0.95 quantile of $\{\delta_i\}$. For a
declared target volume $V_\Omega$ and terminal count $N$, the centered
equal-volume cube benchmark is

$$
a=\left(\frac{V_\Omega}{N}\right)^{1/3},
\qquad r_{95}=0.6903584413a.
$$

This is a geometric acceptance scale, not a theorem about perfusion or oxygen
delivery. An explicit terminal count is built in full; p95 is audited after
construction rather than replacing that input.

The site plan and acceptance quadrature are separate. If every planned site is
an exact terminal in the final tree, pointwise distance to the full tree cannot
exceed distance to the nearest planned site, apart from geometric tolerance:

$$
\operatorname{dist}(\mathbf{x}_i,T)
\leq \min_j\|\mathbf{x}_i-\mathbf{s}_j\|+\varepsilon_g.
$$

The corresponding p95 inequality is checked before route construction. See
[outlet-site-planning.md](outlet-site-planning.md).

## Fixed-Segment Source Atlas

For each numerical bed center $x_i$, the active constructor assigns

$$
s(i)=\arg\min_{e\in E_{\mathrm{XCAT}}}
\operatorname{dist}(x_i,e)
$$

with exact segment distance and deterministic index tie breaking. A named
coronary surface can span many fixed segments; one source territory is formed
per occupied fixed segment, not per label. This is a geometric prior analogous
to multi-source Voronoi competition, not measured perfusion.

## Closed Reduced-Order Flow

For an explicit segment of diameter $D$, length $L$, discharge hematocrit
$H_D$, and Pries apparent viscosity $\mu_{\mathrm{app}}(D,H_D)$,

$$
R=\frac{128\mu_{\mathrm{app}}L}{\pi D^4}.
$$

Every arterial resolved interface is paired with a venous interface by a
positive microvascular exchange impedance. Structural capillary length,
volume, and Poiseuille resistance are reported separately from the calibrated
reduced impedance required by the declared pressure ladder. At all interior
nodes, oriented incidence matrix $B$ and edge-flow vector $q$ must satisfy

$$
Bq=0.
$$

Only declared aortic and right-atrial nodes can carry nonzero external source
or sink terms. This is a steady rigid-wall reference; compliance, cardiac-cycle
compression, oxygen transport, and patient-specific perfusion calibration are
outside the current equations.
