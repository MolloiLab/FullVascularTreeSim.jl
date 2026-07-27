# Normalized Minimum-Work Construction

## Purpose

The objective ranks complete, feasible branch proposals during construction.
It does not alter a completed tree. Domain, topology, fixed anatomy, finite
radius, capacity, and route limits remain hard constraints rather than penalty
terms.

## Physical Ledger

For a rigid circular segment of length $L$, radius $r$, flow $Q$, and Newtonian
viscosity $\mu$, Hagen-Poiseuille resistance and dissipative power are

$$
R=\frac{8\mu L}{\pi r^4},
\qquad
P_{\mathrm{flow}}=RQ^2
=\frac{8\mu LQ^2}{\pi r^4}.
$$

Murray's maintenance term is proportional to blood volume,

$$
P_{\mathrm{maint}}=\beta\pi r^2L,
$$

so

$$
P(r,Q,L)=\frac{8\mu LQ^2}{\pi r^4}+\beta\pi r^2L.
$$

Stationarity in radius gives

$$
\frac{\partial P}{\partial r}=0
\quad\Longrightarrow\quad
\beta=\frac{16\mu Q^2}{\pi^2r^6}.
$$

If every terminal carries $q_t$ and has radius $r_t$, calibrating $\beta$ at
that scale gives

$$
\beta=\frac{16\mu q_t^2}{\pi^2r_t^6}.
$$

For a segment carrying $n$ terminal units, $Q=nq_t$. Divide its power by the
terminal Poiseuille power per unit length,

$$
p_t=\frac{8\mu q_t^2}{\pi r_t^4}.
$$

The resulting cost is

$$
\frac{P}{p_t}
=L\left[
n^2\left(\frac{r_t}{r}\right)^4
+2\left(\frac{r}{r_t}\right)^2
\right].
$$

Diameter ratios are identical to radius ratios, so the implementation uses

$$
j(n,d)=n^2\left(\frac{d_t}{d}\right)^4
+2\left(\frac{d}{d_t}\right)^2.
$$

The unknown common $q_t$ and $\mu$ cancel. $j$ is dimensionless and $Lj$ has
units of length. For a cubic Murray segment, $d=d_tn^{1/3}$ and
$j=3n^{2/3}$.

## Incremental Attachment

For a proposed terminal path $P$ and its affected upstream set $A(a)$,

$$
\Delta J=3L(P)+
\sum_{e\in A(a)}L_e
\left[j(n_e+1,d'_e)-j(n_e,d_e)\right].
$$

Predicted segments use the post-attachment Murray diameter $d'_e$. A fixed
artery uses $d'_e=d_e$, preserving supplied anatomy exactly, while its
dissipation still reflects the additional terminal-flow unit. For an interior
anchor, only the proximal portion of the split segment carries the extra flow.

## Branchpoint Minimum

Once a feasible route is known, moving its anchor along the selected straight
parent changes only the new connector length and the length of the affected
proximal parent piece. Let

$$
\mathbf{x}(s)=\mathbf{a}+s\mathbf{u},
$$

where $\mathbf{u}$ is a unit vector along the parent and $\mathbf{p}$ is the
first fixed route point. Then

$$
F(s)=w_P\|\mathbf{p}-\mathbf{x}(s)\|+w_A s+C.
$$

Define

$$
s_0=\mathbf{u}\cdot(\mathbf{p}-\mathbf{a}),
\qquad
h^2=\|\mathbf{p}-\mathbf{a}\|^2-s_0^2,
\qquad
\kappa=\frac{w_A}{w_P}.
$$

For $0\le\kappa<1$, the unconstrained minimum is

$$
s^*=s_0-\frac{\kappa h}{\sqrt{1-\kappa^2}}.
$$

It is clamped to the declared split interval and a nondegenerate endpoint
guard. If $\kappa\ge1$, the lower admissible bound minimizes $F$. Construction
then reroutes from $s^*$ and repeats every feasibility check. It keeps the
original feasible result if the refined result is invalid or more expensive.

All successfully routed anchors are retained in increasing objective order until
the exact construction transaction finishes. A candidate can pass the
unchanged-tree broad phase and still fail after Murray radii increase. In that
case the transaction restores the tree exactly and tests the next ranked
candidate. This is not post-processing or tree repair: it is constrained
minimization over the feasible candidates generated for the same tissue target.
No lower-ranked candidate is accepted unless every lower-cost candidate has
failed an exact current-tree constraint.

This is a local CCO junction optimization for the selected route, not a claim
of global network optimality.

## Assumptions And Failure Boundaries

- Equal terminal flow is required. Weighted sampling changes the spatial
  density of equal units; it does not create arbitrary continuous flows.
- Steady laminar rigid-tube transport is assumed during ranking.
- A common viscosity scale is assumed. Diameter-dependent apparent viscosity
  and plasma skimming are not represented by this normalized ledger.
- The terminal maintenance calibration is a model, not a patient measurement.
- A supplied noncubic or piecewise Murray exponent fixes diameters outside the
  stationary family of this exact ledger. The code evaluates those diameters
  consistently but does not call them a joint minimum-work radius solution.
- Sequential construction gives a local optimum over evaluated candidates, not
  a global optimum over all tree topologies.

The older `incremental_vascular_volume` objective remains available for
sensitivity studies. It should be declared in configuration rather than mixed
with minimum work through an uncalibrated tuning weight.
