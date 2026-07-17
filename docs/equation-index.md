# Equation Index

This is a short lookup table for the main equations documented in this folder.

## Geometry

Tensor-product XCAT surface:

```math
\mathbf{S}(u,v)
=
\sum_{j=1}^{n_v}
\sum_{i=1}^{n_u}
B^v_{j,p_v}(v)
B^u_{i,p_u}(u)
\mathbf{P}_{j,i}
```

Area-equivalent XCAT ring radius:

```math
r_k = \sqrt{\frac{A_k}{\pi}}
```

XCAT centerline patch connection:

```math
(i^{*},j^{*}) =
\mathop{\mathrm{arg\,min}}\limits_{i,j}
\left\lVert
\mathbf{c}^{(p)}_i-\mathbf{c}^{(q)}_j
\right\rVert_2
```

Point-to-segment projection:

```math
t =
\mathrm{clamp}
\left(
\frac{(\mathbf{p}-\mathbf{a})\cdot(\mathbf{b}-\mathbf{a})}
{\left\lVert \mathbf{b}-\mathbf{a} \right\rVert_2^2},
0,1
\right)
```

```math
d =
\left\lVert \mathbf{p}-
\left(\mathbf{a}+t(\mathbf{b}-\mathbf{a})\right)
\right\rVert_2
```

Path length:

```math
L_{\mathrm{path}} =
\sum_i \left\lVert \mathbf{p}_i-\mathbf{p}_{i-1} \right\rVert_2
```

Connected arterial scaffold root:

```math
r = \mathop{\mathrm{arg\,max}}\limits_i d_i^{\mathrm{prox}}
```

Connected arterial scaffold attachment:

```math
(i^{*}, e^{*}, \mathbf{a}^{*})
=
\mathop{\mathrm{arg\,min}}\limits_{i\notin S,\ e\in\{1,n_i\},\ \mathbf{a}\in V_S}
\left\lVert \mathbf{x}_{i,e} - \mathbf{a} \right\rVert_2
```

Connector gap guard:

```math
\left\lVert \mathbf{x}_{i^{*},e^{*}} - \mathbf{a}^{*} \right\rVert_2
\le
\delta_{\max}
```

Tortuosity:

```math
\tau =
\frac{L_{\mathrm{path}}}
{\left\lVert \mathbf{p}_{\mathrm{end}}-\mathbf{p}_{\mathrm{start}}\right\rVert_2}
```

## Domain

Voxel volume:

```math
V =
N_{\mathrm{vox}}\Delta_x\Delta_y\Delta_z
```

Equivalent supply radius:

```math
r_{\mathrm{supply}}
=
\left(\frac{3V}{4\pi N}\right)^{1/3}
```

Demand-conditioned final terminal count:

```math
N_{\mathrm{final}}
=\sum_{j=1}^{N_{\mathrm{routed}}}n_j,
\qquad 1\le n_j\le q_j
```

Construction-envelope fixed point:

```math
q_{k+1}
=\max\!\left(q_k,\max_j|V_j(T(q_k))|\right),
\qquad
d_c=d_fq_*^{1/3}
```

Final exported-geometry coverage distance:

```math
d_{\min}(\mathbf{x})
=
\min_{s\in\mathcal{S}_{\mathrm{arterial}}}
\left\lVert
\mathbf{x}
-
\left(\mathbf{a}_s+t_s^*(\mathbf{b}_s-\mathbf{a}_s)\right)
\right\rVert_2
```

Shell balance cost:

```math
C_{\mathrm{shell}}
=
1+\lambda_{\mathrm{shell}}
\frac{|d_{\mathrm{outer}}-d_{\mathrm{cavity}}|}
{d_{\mathrm{outer}}+d_{\mathrm{cavity}}+10^{-9}}
```

Surface normal for signed distance:

```math
\mathbf{n}
=
\frac{\partial_u\mathbf{S}\times\partial_v\mathbf{S}}
{\left\lVert\partial_u\mathbf{S}\times\partial_v\mathbf{S}\right\rVert_2}
```

## Territory

Weighted effective distance:

```math
d_t^{\mathrm{eff}}(\mathbf{x})
=
\frac{d_t(\mathbf{x})}{w_t}
```

Owner:

```math
\mathrm{owner}(\mathbf{x})
=
\mathop{\mathrm{arg\,min}}\limits_t d_t^{\mathrm{eff}}(\mathbf{x})
```

Frontier condition:

```math
d_{\mathrm{eff}}w_t > r_{\mathrm{supply}}
```

Minimum frontier separation:

```math
\left\lVert \mathbf{x}-\mathbf{q} \right\rVert_2^2
\ge
r_{\mathrm{sep}}^2
```

Territory-floor move cost:

```math
\Delta c =
d_{\mathrm{new}}^{\mathrm{eff}}
-
d_{\mathrm{current}}^{\mathrm{eff}}
```

## Routing

Edge cost:

```math
c_{ij}
=
\left\lVert \mathbf{x}_j-\mathbf{x}_i \right\rVert_2
C_{\mathrm{shell}}(\mathbf{m}_{ij})
```

Implemented as multiplication:

```math
c_{ij}
=
\left\lVert \mathbf{x}_j-\mathbf{x}_i \right\rVert_2
\times C_{\mathrm{shell}}(\mathbf{m}_{ij})
```

Degenerate segment guard:

```math
\lVert \mathbf{b}-\mathbf{a}\rVert_2^2
\le
(10^{-6}\ \mathrm{cm})^2
```

Turn penalty:

```math
P_{\mathrm{turn}}
=
\lambda_{\mathrm{turn}}
\frac{1-\cos\alpha}{2}
\left\lVert \mathbf{d}_{\mathrm{out}} \right\rVert_2
```

A* priority:

```math
f(v)=D(v)+
\left\lVert \mathbf{x}_v-\mathbf{x}_{\mathrm{target}} \right\rVert_2
```

Finite-radius admissible growth or demand route edge:

```math
(u,v)\in E_{\mathrm{legal}}
\iff
\min_{\lambda,\mu\in[0,1]}
\left\|
(1-\lambda)\mathbf{x}_u+\lambda\mathbf{x}_v
-
\left((1-\mu)\mathbf{a}_j+\mu\mathbf{b}_j\right)
\right\|_2
\ge r_{uv}+r_j
\quad\forall j
```

Here $[\mathbf a_j,\mathbf b_j]\oplus B(r_j)$ is a reserved vessel
capsule. The Euclidean heuristic remains admissible after illegal edges are
removed because $C_{\mathrm{shell}}\ge 1$, so every retained edge cost is at
least its Euclidean length. The triangle inequality therefore gives the
consistency condition:

```math
h(u)\le c_{uv}+h(v).
```

The growth router evaluates this exact condition lazily. If $B_k$ is the set
of graph edges already proved illegal and $P_k$ is the A* shortest path in
$E\setminus B_k$, then

```math
C_k=\{e\in P_k:e\notin E_{\mathrm{legal}}\},
\qquad
B_{k+1}=B_k\cup C_k.
```

The first $P_k$ with $C_k=\varnothing$ is returned. Every unsuccessful
iteration removes at least one edge, so the procedure terminates on the finite
route graph and has exactly the same admissible path set as eager edge testing.

Across accepted growth states, the obstacle union and proved-blocked edge set
are monotone:

```math
\mathcal O_k\subseteq\mathcal O_{k+1}
\quad\Longrightarrow\quad
B_k\subseteq B_{k+1}.
```

The exact cached collision state is:

```math
r_j=\frac{d_j}{2},
\qquad
R_{\max}=\max_j r_j.
```

It is refreshed after every accepted branch; $R_{\max}$ supplies only a
conservative broad-phase bound and does not replace pairwise radii.

For an external attachment to supplied XCAT anatomy, let
$\mathcal C_X$ be the union of fixed-artery capsules after Minkowski expansion
by the daughter radius, and let
$\mathbf s(t)=(1-t)\mathbf a+t\mathbf p$. Define the connected lumen-exit
parameter

```math
t_{\mathrm{exit}}
=
\sup\left\{
t\in[0,1]:\mathbf s([0,t])
\text{ remains in the connected component of }\mathcal C_X
\text{ containing }\mathbf a
\right\}.
```

The bounded entry gap is the extraluminal part only:

```math
g_{\mathrm{external}}
=
(1-t_{\mathrm{exit}})\lVert\mathbf p-\mathbf a\rVert_2
\le \delta_{\max}.
```

The same connected-component construction is used inside a streamed demand
subtree. For route node $v$, only topological ancestor segments are candidates:

```math
E_v(r_c)=
\left\{
s\in A(v):
\operatorname{dist}(\mathbf x_v,s)<r_c+r_s
\right\}.
```

The exact capsule-intersection intervals of $E_v(r_c)$ are merged from
$t=0$. That connected prefix may be exited once; every sibling, unrelated
segment, non-containing ancestor, and any re-entry after the prefix remains
forbidden by the ordinary capsule inequality.

The path exemption never applies to the newly committed growth terminal
$\mathbf y$. Let $\mathcal S_0$ be the committed compact segments and let
$e_1,\ldots,e_{m-1}$ be every proposed path edge before the final edge ending
at $\mathbf y$. At insertion time it must satisfy

```math
\begin{aligned}
\operatorname{dist}(\mathbf y,s)&\ge r_c+r_s
&&\forall s\in\mathcal S_0,\\
\operatorname{dist}(\mathbf y,e_j)&\ge 2r_c
&&j=1,\ldots,m-1.
\end{aligned}
```

If later demand recomputation gives $r'_c\le r_c$ and $r'_s\le r_s$, then

```math
\operatorname{dist}(\mathbf y,s)\ge r_c+r_s\ge r'_c+r'_s,
```

so terminal emergence is preserved monotonically. This is stronger than
classifying a complete short edge as local merely because its arclength is
smaller than a junction allowance. The second inequality is also independent
of numerical path segmentation: a final waypoint cannot fold back into an
earlier edge created in the same transaction.

For the opposite daughter polyline
$P=(\mathbf p_0,\ldots,\mathbf p_m)$ at an explicit binary junction, the same
interval construction is applied to the sibling capsules that contain the
branchpoint $\mathbf p_0$. This makes junction resolution invariant to inserting
or removing a numerical waypoint along the sibling route. A final endpoint
inside the connected sibling-capsule prefix remains invalid.

Thus a supplied parent radius cannot make its own daughter exit impossible;
the same quantity is enforced in source selection, insertion, and audit.

When the 1mm route graph cannot resolve a finite-radius obstacle, the local
capsule search uses lattice spacing

```math
h=max\left(
r_c,
\min\left(\frac{h_\Omega}{20},\frac{R}{10}\right)
\right),
```

where $r_c$ is the candidate radius, $h_\Omega$ is the smallest route-voxel
spacing, and $R$ is the declared final equal-volume supply bound. A lattice
node $v$ is feasible only if

```math
\mathbf x_v\in\Omega_R,
\qquad
\operatorname{dist}(\mathbf x_v,s_j)\ge r_c+r_j
\quad\forall j,
\qquad
\mathbf x_v\in V_i\ominus B(r_c),
```

and a lattice edge is retained only if its complete segment stays in the route
domain and satisfies the same capsule inequalities. Because an eroded Voronoi
cell is an intersection of half-spaces, endpoint membership also proves
membership of the straight edge between two accepted nodes.

For a fixed solved junction $\mathbf y$, the admissible goal nodes are

```math
G(\mathbf y)=\left\{
v:
\lVert\mathbf x_v-\mathbf y\rVert_2\le R,
\ [\mathbf x_v,\mathbf y]\subset\Omega_R,
\ \operatorname{dist}([\mathbf x_v,\mathbf y],s_j)\ge r_c+r_j
\ \forall j
\right\}.
```

The reconstructed lattice path is followed by the exact connector to
$\mathbf y$, so

```math
\Delta_{\mathrm{junction}}
=\lVert\mathbf y_{\mathrm{returned}}-\mathbf y\rVert_2=0.
```

The lattice is only a constructive search basis. Before acceptance, the entire
piecewise-linear route is re-evaluated by the original continuous domain,
capsule, and territory predicates. Grid feasibility therefore cannot weaken a
physical inequality, and grid failure is interpreted only as failure to find a
route at the declared numerical resolution.

Streamed demand geometry is planned against compact construction radii
$r_{s,0}$. Final Murray recomputation is accepted only when

```math
r_{s,1}\le r_{s,0}+\epsilon_r
\qquad\forall s\notin S_{\mathrm{XCAT}},
```

while supplied radii satisfy the stronger identity

```math
r_{s,1}=r_{s,0}=r_{s,\mathrm{input}}
\qquad\forall s\in S_{\mathrm{XCAT}}.
```

If a fixed source segment $[\mathbf a,\mathbf b]$ is split at topological
attachment points $\mathbf p_0=\mathbf a,\ldots,\mathbf p_K=\mathbf b$, the
fixed-anatomy partition contract is

```math
[\mathbf a,\mathbf b]
=\bigcup_{k=1}^{K}[\mathbf p_{k-1},\mathbf p_k],
\qquad
\sum_{k=1}^{K}\lVert\mathbf p_k-\mathbf p_{k-1}\rVert_2
=\lVert\mathbf b-\mathbf a\rVert_2,
\qquad
d_k=d_{\mathrm{input}}.
```

Export then replays the stored target
assignment and all route predicates against $r_{s,0}$, not $r_{s,1}$. If
$P_j(r_{s,0})$ is the deterministic logical polyline tree planned for routed
terminal $j$, the export contract is

```math
P^{\mathrm{CSV}}_j=P_j(r_{s,0}),
\qquad
|E(P^{\mathrm{CSV}}_j)|=|E(P_j(r_{s,0}))|.
```

Because $r_{s,1}\le r_{s,0}$, every exported route remains clear of the final
compact tree. Rebuilding against the smaller radii could also be clear, but it
would be a different accepted geometry and is therefore forbidden in the
reference streamed replay.

For an export-only collinear partition
$\mathbf p_0=\mathbf a,\ldots,\mathbf p_K=\mathbf b$ of one logical segment,

```math
([\mathbf a,\mathbf b]\oplus B(r))
=
\bigcup_{k=1}^{K}
([\mathbf p_{k-1},\mathbf p_k]\oplus B(r)).
```

The independent clearance audit reconstructs this union before evaluating the
connected-parent exit prefix. Thus an L/D mesh split cannot create either a
false collision or a false clearance exemption.

Laplacian path smoothing proposal:

```math
\mathbf{p}'_i =
0.25\mathbf{p}_{i-1}
+0.5\mathbf{p}_i
+0.25\mathbf{p}_{i+1}
```

The smoothed path is retained only if the same finite-radius inequality holds
for every resulting edge. Otherwise the exact legal A* polyline is preserved.

Bounded route-mask projection:

```math
\Pi_R(\mathbf{p})
=
\mathop{\mathrm{arg\,min}}\limits_{\mathbf{x}\in\mathcal{C}_R(\mathbf{p})}
\lVert \mathbf{x}-\mathbf{p}\rVert_2
```

## Murray Diameter Law

Diameter from terminal count:

```math
d(N)=d_{\mathrm{term}}N^{1/\gamma}
```

Capacity:

```math
N(d)=\left(\frac{d}{d_{\mathrm{term}}}\right)^\gamma
```

Piecewise transition count:

```math
N_\tau =
\left(\frac{d_\tau}{d_{\mathrm{term}}}\right)^\gamma
```

Proximal diameter:

```math
d(N)=d_\tau\left(\frac{N}{N_\tau}\right)^{1/\gamma_p}
```

Post-insertion finite-radius invariant, evaluated with the updated Murray
diameters $d_i^+$:

```math
\operatorname{dist}(s_i,s_j)
\ge
\frac{d_i^+ + d_j^+}{2}
```

for every non-connected pair in which $s_i$ is an enlarged ancestor. New path
segments have already been checked at their unchanged final radius and remain
obstacles in this post-update audit. Failure rejects and rolls back the
insertion.

Symmetric branch half-angle:

```math
\theta =
\arccos\left(2^{2/\gamma-1}\right)
```

Binary subdivision levels:

```math
L =
\left\lceil
\gamma\log_2\left(\frac{d_p}{d_t}\right)
\right\rceil
```

Subdivision clip-orientation score:

```math
S_a =
\mathbf{1}_{\Omega}(\mathbf{x}_{p}+L\mathbf{e}_{1,a})
+
\mathbf{1}_{\Omega}(\mathbf{x}_{p}+L\mathbf{e}_{2,a})
```

## Demand-Conditioned Subdivision

Hard routed-terminal quota:

```math
q_j=\left\lfloor N(d_j;d_f,\gamma_d,\gamma_p,d_*)+\epsilon_N\right\rfloor,
\qquad
\sum_j q_j\ge N_f
```

Capacitated Euclidean assignment invariants:

```math
1\le n_j\le q_j,
\qquad
\sum_j n_j=N_f
```

Deferred-acceptance preferences:

```math
\mathbf t_j\succ_i\mathbf t_k
\iff
\bigl(\lVert\mathbf x_i-\mathbf t_j\rVert_2,j\bigr)
<_{\mathrm{lex}}
\bigl(\lVert\mathbf x_i-\mathbf t_k\rVert_2,k\bigr)
```

Post-assignment construction-radius invariant:

```math
n_j\le q_j
\Longrightarrow
d(n_j)\le d_j,
\qquad
d_{s,\mathrm{post}}\le d_{s,\mathrm{construction}}+\epsilon_d
```

Balanced axis-cut score:

```math
Q(k,m)=
\sum_{j=1}^{2}\sum_{i\in C_j(k,m)}
\lVert\mathbf x_i-\bar{\mathbf x}_{C_j}\rVert_2^2
```

Diameter-squared weighted junction objective:

```math
\Phi(\mathbf q)=
\sum_{k=0}^{2}d_k^2\lVert\mathbf q-\mathbf p_k\rVert_2
```

Non-connected finite-radius clearance:

```math
\operatorname{dist}(s_i,s_j)\ge r_i+r_j
```

Connected-junction separation arclength:

```math
s^*=\frac{r_i+r_j}{2\sin(\theta/2)}
```

Short-ray continuation condition:

```math
\ell_j<s^*
\quad\Longrightarrow\quad
\deg_{\mathrm{forward}}(v_j)\ge 1.
```

A short ray ending at a terminal cannot delegate unresolved separation and is
therefore not a valid connected-junction exemption.

Resolved distal endpoints:

```math
\operatorname{dist}(\mathbf b_i,s_j)\ge r_i+r_j,
\qquad
\operatorname{dist}(\mathbf b_j,s_i)\ge r_i+r_j
```

Co-located outlet direction:

```math
\mathbf u^*=\mathop{\mathrm{arg\,max}}\limits_{\mathbf u\in\mathcal U}
\min_k(1-\mathbf u\cdot\mathbf v_k)
```

Strict compact-lumen outlet condition and hard displacement bound:

```math
\operatorname{dist}(\mathbf x,s)<r_\ell+r_s,
\qquad
\|\mathbf x_{\mathrm{out}}-\mathbf x\|_2\le R_{\max}
```

Compact-lumen local-search spacing:

```math
h=\max\left(r_\ell,
\min\left(\frac{h_\Omega}{20},\frac{R_{\max}}{10}\right)\right)
```

## Hydraulics And Export

Poiseuille resistance:

```math
R =
\frac{8\mu L}{\pi(d/2)^4}
```

Hydraulic score:

```math
S_{\mathrm{hyd}}
=
\frac{G}{
1+\lambda_R\log(1+\widehat{R}_{\mathrm{cost}})
+\lambda_L L_{\mathrm{terminal}}/L_{\mathrm{ref}}
+\lambda_B B
}
```

Equivalent diameter for collapsed chain:

```math
d_{\mathrm{eq}}
=
2\left(
\frac{8\mu L}{\pi R}
\right)^{1/4}
```

Gravity head:

```math
H_{\mathrm{mmHg}}
=
\frac{\rho g \Delta z}{1333.22}
```
