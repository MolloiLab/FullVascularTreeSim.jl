# GPU-resident coupled coronary construction

Status: implementation in progress. The paired-bed planner, global hierarchy,
resident fallback-route conflict waves, and one-shot mixed materializer are
integrated into the production entry point. An end-to-end positive-radius
routed construction fixture has passed on the approved single GPU, and the
finite-radius myocardial kernel has passed on the real heart mask. A fresh
real-heart construction and complete export audit remain production gates. No
geometry from a throughput fixture is represented as an accepted
full-coronary result.

## Objective and authority boundary

The intended backend constructs the arterial and venous sides of one closed
coronary graph from immutable XCAT trunks and a common tissue quadrature. It is
not a faster implementation of serial terminal insertion. The device owns the
bulk state and proposes the complete construction:

1. BCC tissue sites and their insertion-distance certificate;
2. paired arterial/venous endpoint frames;
3. capacity-constrained ownership and portal groups;
4. spatial hierarchy topology, downstream load, Murray diameter, and junction
   proposals;
5. voxel-domain, fixed-anatomy, and artery/vein capsule screens; and
6. compact accepted-edge and fallback-route records.

The CPU owns deterministic final authority. It verifies one-sided GPU
certificates, recomputes numerically ambiguous cases, proves load conservation
and acyclicity, applies mutations in a stable order, and performs the final
closed-circulation, morphology, clearance, and hemodynamic audits. A GPU result
never loosens an anatomical, physical, or numerical tolerance.

Only the single GPU approved by the shared-host preflight may be visible. This
backend deliberately rejects `gpu_device_count != 1`.

## Exact parallelization of paired beds

For center `c_i`, unit tangent direction `u_(i,k)`, and guarded
half-separation `h_i`, orientation `k` proposes

```math
a_{i,k}=c_i-h_i u_{i,k}, \qquad
v_{i,k}=c_i+h_i u_{i,k}.
```

Candidate feasibility depends on the immutable domain and fixed XCAT capsules,
not on another candidate. Let `F(i,k)` be the conjunction of endpoint
membership, complete chord containment, arterial capsule clearance, and venous
capsule clearance. The serial result for candidate `i` is

```math
k_i=\min\{k:F(i,k)\}.
```

Computing independent candidates in arbitrary GPU order and applying the
original candidate permutation only after every result is certified is exactly
equivalent to the serial loop. The fused path keeps centers, outer and cavity
surface grids, voxel mask, proposed endpoints, and immutable obstacle grid on
one device. The common zero-angle orientation is accepted only when:

- guarded expanding-cell surface ownership is unambiguous;
- the closed-segment voxel supercover is entirely foreground; and
- both inflated sparse-grid capsule queries are negative.

A failure of any conservative test is not interpreted as biological
infeasibility. That candidate is recomputed with the original Float64 CPU
angular search. This preserves the earliest feasible orientation and prevents
GPU rounding or conservative overcoverage from moving a bed.

## Removing three global nearest-neighbor audits by proof

The exact-count BCC sampler knows a lower bound `delta_c` on separation of
every pair of candidate centers. For the retained BCC lattice the uncut
nearest-neighbor distance is `sqrt(3)s/2`; clipping can only increase it. Each
greedy supplement records its distance to all earlier points. Therefore

```math
\delta_c \geq \min\left(\frac{\sqrt{3}}{2}s,
d_{\mathrm{insert},1},\ldots,d_{\mathrm{insert},m}\right),
```

after subtracting the recorded one-sided squared-distance roundoff guard. Any
feasible subset selected from the candidate pool inherits the same bound.

Let `rho=max_i(max(||a_i-c_i||,||v_i-c_i||))`, inflated upward for Float64
roundoff. For distinct beds `i != j`, the reverse triangle inequality gives

```math
\|a_i-a_j\|,\ \|v_i-v_j\|,\ \|a_i-v_j\|
\geq \delta_c-2\rho.
```

The matched artery/vein pair has its independently checked separation
`||v_i-a_i||`. Thus the cross-network lower bound is

```math
\delta_{AV}\geq
\min\left(\min_i\|v_i-a_i\|,\delta_c-2\rho\right).
```

These are conservative lower bounds, not estimates of the exact nearest pair.
When they clear the radius-sum constraints, they replace two same-role and one
cross-role multi-million-point nearest-neighbor searches without changing the
accepted geometry. Runs without a sampler certificate retain the exact CPU
audits.

## Global construction design

The production replacement for per-network `grow_planned_hierarchy!` is one
resident coupled epoch:

1. Assign every bed independently to an arterial fixed-tree territory and a
   venous fixed-tree territory, enforcing measured/Murray root capacities.
2. Build certified fine-voxel multi-source fields from legal fixed-XCAT ingress
   portals. Strictly descending integer predecessors give an explicit route
   from every terminal to one fixed source.
3. Sort terminals within each immutable portal range by local Morton key and
   create all binary hierarchy levels in parallel. Integer subtree loads are
   exact sums; radii follow the declared arterial or venous scaling law.
4. Solve independent minimum-work junctions in large GPU batches. The CPU
   checks the convex KKT/subgradient condition and recomputes only failed rows.
5. Flatten all hierarchy edges once. One device-built conflict graph screens
   domain containment, immutable fixed anatomy, same-role clearance, and the
   already accepted opposite role. An ascending proposal-id independent set is
   provably equivalent to the former level-by-level deterministic commit.
6. Route rejected edges through resident colored voxel fields. CUDA constructs
   and globally checks deterministic integer predecessors; the CPU checks every
   used path transition. Exact mixed conflicts first roll back implicated
   shortcuts, then remove one current raw transition per deterministic loser
   and reroute all losers as one wave. The full mixed certificate remains
   mandatory and serial per-edge A* fallback is disabled.
   Raw paths are constraint-generated by exact Murray-radius class: failed
   lumen transitions are shared with equal radii and propagated only upward by
   radius monotonicity, rather than eroding every route by the largest vessel.
7. Stream compact edge shards and incremental checkpoints. Do not serialize a
   multi-million-entry Julia object schedule after every epoch.

Root planning uses a backend-specific authority composition. Serial
speculative construction retains its immediate depth-one connector preflight.
The global backend omits that serial-only predicate, but retains exact
finite-radius root routing and simultaneous pairwise root selection; the
complete descendant hierarchy is then certified against the roots as immutable
capsule obstacles before one-shot materialization. The proof and the diagnosed
36,018-audit failure are recorded in
`global-root-certificate-authority-2026-07-29.md`.

Arteries are committed before veins under the declared order. Venous GPU
construction sees the accepted arterial capsule index. The reverse order is
not silently substituted, and simultaneous multicommodity optimality is not
claimed.

## Biological contract

The resolved arterial and venous graphs remain trees between their fixed roots
and terminal exchange interfaces. They must not contain internal dead ends,
but forcing loops into those conducting trees would invalidate Murray subtree
loads. Physiological closure is provided at every terminal by an
artery-to-microvascular-to-vein exchange edge. The final combined graph must
have no unmatched predicted terminals, no dangling internal node, one connected
component, and the expected nonzero cycle rank.

Murray's cubic law remains a declared baseline, not unquestioned ground truth.
Zhou, Kassab, and Molloi generalized coronary design using subtree resistance,
volume, length, and energy conservation. A 2024 coronary meta-analysis reported
a pooled flow-diameter exponent near 2.39 with substantial heterogeneity.
Role- or scale-specific exponents may therefore be calibrated, but must pass
root morphometry, pressure/flow, shear, Reynolds, and reference-data gates; the
optimizer may not change an exponent merely to improve runtime.

The venous system is not made by recoloring an arterial tree. It has its own
fixed outlet, flow orientation, diameter calibration, capacity partition,
obstacle epoch, and final pressure-resistance audit. The common bed quadrature
couples demand without asserting subject-specific microscopic ground truth.

## Primary evidence

- Zhou Y, Kassab GS, Molloi S. *On the design of the coronary arterial tree: a
  generalization of Murray's law*. Phys Med Biol. 1999.
  https://doi.org/10.1088/0031-9155/44/12/306
- Schreiner W et al. *Anatomical variability and functional ability of
  vascular trees modeled by constrained constructive optimization*. J Theor
  Biol. 1997. https://doi.org/10.1006/jtbi.1997.0413
- Kaimovitz B et al. *A full 3-D reconstruction of the entire porcine coronary
  vasculature*. https://pmc.ncbi.nlm.nih.gov/articles/PMC2957345/
- Schwarz JCV et al. *Topologic and Hemodynamic Characteristics of the Human
  Coronary Arterial Circulation*.
  https://doi.org/10.3389/fphys.2019.01611
- Ge X et al. *Simulation of coronary capillary transit time based on full
  vascular model of the heart*.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC10872892/
- *A Closed-Loop Modeling Framework for Cardiac-to-Coronary Coupling*.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC8919076/
- *Systematic review and meta-analysis of Murray's law in the coronary arterial
  circulation*. https://pubmed.ncbi.nlm.nih.gov/38787386/

## Current validation gates

- CPU paired-bed and spacing-certificate tests pass.
- The approved-GPU radius-conditioned routed validator passed with CPU/GPU
  geometry identity and a positive-radius final certificate. It isolated three
  invalid transitions, rerouted the affected lumen, and required 0.001817 s on
  the GPU versus 0.093036 s for the CPU reference fixture.
- The global hierarchy throughput fixture processed 2,545,000 in-domain
  terminals in 24.619 s cold, with 5,944 CPU Murray recomputations and unchanged
  coverage inputs. It is not yet a fixed-XCAT production tree.
- A full production run remains blocked until a real-heart benchmark passes the
  radius-conditioned route integration, fixed-ingress materialization,
  binary/topology audit, fixed-anatomy clearance, and closed
  arterial-exchange-venous hemodynamics together.
