# Hybrid Resolved-Vessel / Microvascular Perfusion Graph

Date: 2026-07-28  
Status: implemented candidate model; local CPU validation passed, while the
one-GPU full-heart solve, permeability sensitivity, and production acceptance
remain pending

## Decision

The 0.5 mm spatial-support target must not be interpreted as a requirement to
invent millions of subject-specific 8 um centerlines. XCAT constrains the
major coronary anatomy but contains neither capillary locations nor local
perfusion measurements. A literal discrete coronary reconstruction is known to
contain tens of millions of segments, and its unobserved centerlines would be
false precision.

The scientifically preferable production representation is therefore:

1. immutable XCAT coronary arteries and veins;
2. explicit, prospectively constructed arterial and venous conduits down to a
   declared resolved prearteriolar/prevenular bundle scale;
3. a two-compartment finite-volume microvascular graph over the myocardial
   domain, with one arterial and one venous pressure unknown per retained cell;
4. conservative compact-kernel couplings from every resolved arterial terminal
   into the arterial compartment and from the venous compartment into every
   resolved venous terminal; and
5. a local pressure-driven arterial-to-venous exchange edge in every cell.

The resulting object is a closed graph with spatial microvascular support at
the requested scale. The 4--8 um capillary population is represented through
measured volume, length density, viscosity, permeability, exchange
conductance, and transport volume. It is not mislabeled as a measured set of
individual centerlines.

This follows published coupled 1D/two-compartment Darcy formulations
([Qohar et al., 2021](https://doi.org/10.1098/rsos.201949),
[VoM-PhyS](https://doi.org/10.1038/s41598-022-18831-3)) and coronary
resolved-tree/Darcy models
([Michler et al., 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8057976/),
[Masci et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11554812/)).

## Implemented boundary

The implementation is no longer only a design:

- `src/microvascular_perfusion_graph.jl` builds the compact six-face arterial
  and venous finite-volume topology in deterministic threaded two-pass ranges;
- `src/coupled_perfusion_solver.jl` assembles the active resolved-vessel and
  tissue graph, applies an SPD pressure solve, and independently audits
  conservation, pressure bounds, dissipation, exchange direction, and flow;
- `ext/VascularTreeSimCUDAExt.jl` provides the one-GPU matrix-free operator and
  exact local arterial/venous block-Jacobi preconditioner;
- `src/microvascular_graph_export.jl` writes bounded typed binary shards with
  offsets, counts, and SHA-256 hashes; and
- `examples/run_hybrid_coronary_perfusion.jl` reconstructs only from a complete
  hash-audited direct-construction checkpoint and refuses overwrite.

The focused local suite currently passes 172 of 172 assertions. This is
implementation validation, not full-heart production acceptance. A remote GPU
result is accepted only after exact one-device identity, reduced CPU/GPU
equivalence, permeability sensitivity, and the full audits below pass.

## Two distinct coverage claims

Coverage must be reported twice:

\[
d_i^{\mathrm{resolved}}=
\min_{e\in E_{\mathrm{XCAT}}\cup E_{\mathrm{predicted}}}
\operatorname{dist}(x_i,e)
\]

measures proximity to an explicit resolved vessel, whereas

\[
d_i^{\mathrm{support}}=
\min_{c\in C_{\mathrm{micro}}}\|x_i-x_c\|_2
\]

measures the sampling radius of the homogenized microvascular support. A
near-0.5 mm `p95(d_support)` does not imply 0.5 mm branch-location error or
anatomical recall. The independent quadrature, voxel mask, and both observables
must be exported together so a viewer cannot silently substitute one claim for
the other.

At the present 0.4 mm XCAT-domain voxel spacing, retaining every myocardial
voxel center gives the geometric bound

\[
d_i^{\mathrm{support}}\leq
\tfrac12\sqrt{h_x^2+h_y^2+h_z^2}=0.3464\ \mathrm{mm}
\]

for points in the same voxel. A coarser active-cell selection is acceptable
only after its independently measured p95 is at or below the requested 0.5 mm
target. This turns resolution into a measured convergence choice rather than a
hard-coded bed count.

## Finite-volume equations

For compartment `beta in {a,v}`, Darcy velocity is

\[
u_\beta=-\frac{K_\beta}{\mu_\beta}\nabla p_\beta.
\]

For adjacent active cells `i,j`, the two-point finite-volume conductance is

\[
G_{\beta,ij}=\frac{k_{\beta,ij}}{\mu_\beta}
              \frac{A_{ij}}{\ell_{ij}},
\qquad
q_{\beta,ij}=G_{\beta,ij}(p_{\beta,i}-p_{\beta,j}),
\]

where harmonic averaging is used for heterogeneous scalar permeability. The
first accepted implementation is isotropic because the supplied XCAT file has
no myocardial fiber field. An anisotropic tensor must not be fabricated from
surface geometry; it can be enabled when a registered fiber atlas or measured
diffusion field is provided.

Within cell `i`, arterial-to-venous perfusion is

\[
q_{x,i}=G_{x,i}(p_{a,i}-p_{v,i}),
\qquad G_{x,i}=\alpha_i V_i.
\]

Steady incompressible balance is

\[
\sum_{j\in N(i)}G_{a,ij}(p_{a,i}-p_{a,j})
 +G_{x,i}(p_{a,i}-p_{v,i})-s_{a,i}=0,
\]

\[
\sum_{j\in N(i)}G_{v,ij}(p_{v,i}-p_{v,j})
 +G_{x,i}(p_{v,i}-p_{a,i})+s_{v,i}=0.
\]

Every term has units of `m^3/(Pa s)` times pressure, hence `m^3/s`.
No-flux follows automatically at the myocardial mask boundary because no face
conductance is created across an inactive neighbor.

The resolved vessel graph retains Poiseuille/Pries conductance

\[
G_e=\frac{\pi D_e^4}{128\mu_{\mathrm{app}}(D_e,H_D)L_e}.
\]

All resolved vessel nodes, both cell compartments, and terminal couplings are
assembled into one weighted graph Laplacian. Aortic and right-atrial pressures
are the only Dirichlet boundaries. The solve must report the residual of every
interior conservation equation, global inflow/outflow mismatch, and positive
energy dissipation

\[
\mathcal D=\sum_e G_e(\Delta p_e)^2\geq0.
\]

## Conservative terminal coupling

A terminal at `y_k` couples only to cells inside compact support `epsilon_k`.
For a cell center `x_i`, use the published smooth bump shape

\[
\tilde w_{ik}=\begin{cases}
\exp\!\left(1/(\|x_i-y_k\|^2/\epsilon_k^2-1)\right),
 & \|x_i-y_k\|<\epsilon_k,\\
0,&\text{otherwise},
\end{cases}
\]

and discrete partition-of-unity weights

\[
w_{ik}=\frac{\tilde w_{ik}V_i}
              {\sum_j\tilde w_{jk}V_j},
\qquad \sum_i w_{ik}=1.
\]

The normalization is an exact mass-conservation condition, not a tuning
factor. Each unresolved terminal-to-compartment conductance is split as
`G_{ik}=w_{ik}G_k`; this preserves total coupling only for equal cell pressure,
while the fully coupled solve correctly responds to local pressure gradients.
Support radius must be chosen by a declared convergence study: every terminal
needs at least one cell, but a large radius must not be used merely to hide
sparse resolved terminals.

Arterial and venous terminal couplings use their respective unresolved
arteriolar and venular resistance fractions. They are not one Euclidean
artery-to-vein cylinder. The current morphometric exchange record supplies
capillary length, volume, surface area, Pries viscosity, and reference
resistance; these quantities are conserved when redistributed over cells.

## Closed topology and the meaning of loops

Each active cell has an arterial node, a venous node, and an exchange edge.
Face-adjacent cells create lateral arterial and venous edges. Resolved arterial
terminals connect to arterial cells and venous cells connect to resolved venous
terminals. Therefore every nonboundary node participates in a path from an
aortic boundary to a right-atrial boundary. The lateral edges create genuine
collateral cycles instead of drawing arbitrary capillary splines.

The release audit requires:

- one connected active-cell component, or an explicit independently supplied
  boundary pair for every component;
- no zero-conductance or nonfinite edge;
- no interior degree-one node;
- every resolved arterial and venous terminal coupled with normalized weight
  sum one;
- every cell containing one arterial-to-venous exchange;
- graph cycle rank greater than zero;
- exact node-wise conservation after the pressure solve; and
- reconciliation of all streamed node/edge shard counts and hashes.

## Parameter integrity

XCAT supplies geometry, not `K_a`, `K_v`, `alpha`, compliance, or myocardial
fiber directions. The first run must therefore use literature priors with a
registered sensitivity ensemble, not a single value presented as patient
truth. The local exchange conductance can be initialized from the declared
reference perfusion and interface pressure drop:

\[
G_{x,i}^{(0)}=
\frac{\rho_{tissue}V_i\,f_{ref}}{p_{a,ref}-p_{v,ref}},
\]

after converting `f_ref` from `mL min^-1 g^-1` to SI. This calibration is a
population resting-flow reference. It must remain separate from the
structural Poiseuille resistance inferred from capillary morphometry.

`K_a` and `K_v` control lateral redistribution and cannot be identified from
that scalar perfusion target. They require literature bounds now and
perfusion/pressure data for subject calibration later. Murray exponent,
permeabilities, exchange conductance, terminal support radius, hematocrit, and
reference perfusion all belong in the sensitivity report.

### Transit permeability is not capillary permeability

The lateral Darcy compartments represent unresolved prearteriolar/arteriolar
and post-capillary/venular transit, while capillary morphometry controls local
arterial-to-venous exchange. Substituting a capillary-cylinder permeability for
the lateral compartments would collapse redistribution to a few tenths of a
millimetre and make every sparse resolved source appear artificially isolated.
That is a compartment error, not a reason to invent more terminal centerlines.

The central configuration therefore uses

\[
K_a=K_v=1.5\times10^{-11}\ \mathrm{m^2},
\]

as an explicit population-scale arteriolar prior informed by the
multicompartment coronary Darcy range in
[Montino Pelagi et al., 2024](https://doi.org/10.1007/s10237-024-01873-z).
The symmetric venous value is a declared prior because XCAT supplies no
subject-specific venular permeability field. Multipliers `1/3`, `1`, and
`10/3` are recorded as the initial sensitivity ensemble; none is called a
patient measurement.

Let `m_a=K_a/mu`, `m_v=K_v/mu`, and let `beta` be exchange conductance per
tissue volume. Subtracting the homogeneous steady compartment equations gives
the pressure-difference decay length

\[
\ell=\sqrt{\frac{m_a m_v}{\beta(m_a+m_v)}}.
\]

For equal compartments this is `sqrt(m/(2 beta))`. With the central prior,
80 um representative transit diameter, Pries apparent viscosity, 0.8
`mL min^-1 g^-1`, and the declared capillary pressure fraction, the diagnostic
length is about 10.4 mm. The run measures arterial and venous source p95
independently and requires the larger value to be no more than `1.5 ell`.
This is a predeclared continuum-resolution gate, not a fit to the requested
0.5 mm support number.

## GPU and storage architecture

The active-cell index is a compact `Int32` permutation over the existing mask;
the dense voxel-to-active map is also `Int32`. The implemented graph builder
uses deterministic threaded CPU passes: first count active cells and positive
x/y/z faces, then write exact disjoint index ranges. It does not create an
eager edge dictionary or claim a CUDA graph-build kernel that does not exist.
Exchange edges are implicit contiguous cell pairs. Compact terminal
neighborhoods are normalized in deterministic bounded work ranges.

On the shared laboratory host, all kernels and the pressure solve use one
explicitly selected idle GPU. CPU threads may prepare independent shards, but
no additional GPU is selected without separate authorization. Multi-GPU
partitioning remains only a portable future capability. Immediately before
launch, the wrapper checks utilization, free memory, and active compute
processes, sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`, exposes one numeric physical
index, and records its NVML UUID. The Julia process must observe exactly one
CUDA device with that UUID or it aborts. Numeric index alone is insufficient
because CUDA's default ordering can differ from NVML ordering.

The graph is never materialized as one giant dictionary or monolithic CSV.
Binary `Int32` endpoint / `Float64` conductance shards are checkpointed with
counts, offsets, and SHA-256 hashes. CSV is an optional streamed interchange
view. Matrix-free preconditioned conjugate gradient applies the symmetric
Dirichlet-eliminated graph Laplacian directly. Each tissue cell uses the exact
inverse of its local `2 x 2` arterial/venous exchange block; macrovascular
nodes retain scalar Jacobi. This preconditioner is SPD and changes no physical
coefficient. A deterministic CPU solve and CPU operator audit on reduced cases
remain the equivalence oracle. Geometric or algebraic multigrid is a future
optimization only after operator identity, residual, and conservation tests.

## Release sequence

1. Complete and audit the 512-bed Murray/morphometry resolved artery/vein
   benchmark under the one-GPU UUID contract.
2. Build the microvascular graph at several cell resolutions without changing
   resolved geometry; measure support p50/p95/max, memory, and edge counts.
3. Verify exact CPU/GPU graph identity and conservation on reduced domains.
4. Solve the coupled pressure system with declared literature priors and run
   permeability/exchange/support-radius sensitivities.
5. Increase the resolved bundle count to 1,024 or 2,048 only if the measured
   source-p95-to-redistribution-length gate or solved-flow audits fail. Visual
   density alone is not grounds to invent more resolved vessels.
6. Accept the finest graph whose measured homogenized-support p95 is near
   0.5 mm and whose storage/checkpoint interval remains below the Artin
   allocation.
7. Export both the legacy resolved-tree files and the general closed-graph
   contract. The current `FlowContrastSim.jl` tree loader cannot consume
   cycles; integration requires its general nodal-graph solver and must not be
   faked by breaking the microvascular cycles into trees.
