# Allocation-Free Exact Voxel Traversal

Date: 2026-07-28  
Status: deterministic equivalence and complete local suite passed; remote timing pending  
Scope: the authoritative centerline/domain predicate used during route search,
prospective construction, serial precommit, and final audit

## Profiled bottleneck

The exact voxel traversal in `_segment_stays_in_voxel_domain` is intentionally
called at high frequency. It proves that every open interval of a proposed
centerline lies in the declared myocardial voxel union. The previous
implementation allocated four three-element heap arrays per call for current
cell, final cell, step, and crossing state. A controlled one-million-call local
measurement attributed 400,000,000 bytes to the frozen reference
implementation. This allocation rate amplifies garbage collection when many
independent route workers screen candidate edges.

Removing or sampling this predicate would weaken the construction proof. The
optimization instead changes only its in-memory representation.

## Exact state correspondence

Let the reference traversal state after event \(k\) be

\[
S_k=(c_k,f,s,\Delta t,t_k),
\]

where each component is a three-vector: current cell \(c_k\), final cell
\(f\), signed step \(s\), parameter increment \(\Delta t\), and next boundary
parameter \(t_k\). The scalar implementation stores the coordinate projection
of the same state:

\[
\phi(S_k)=(c_x,c_y,c_z,f_x,f_y,f_z,s_x,s_y,s_z,
           \Delta t_x,\Delta t_y,\Delta t_z,t_x,t_y,t_z).
\]

Initialization invokes the same boundary-aware interior-cell equation for
each coordinate, with the same 512-ulp spatial tolerance. At one traversal
event both implementations compute

\[
\tau_k=\min(t_x,t_y,t_z)
\]

and advance exactly those axes satisfying

\[
|t_i-\tau_k|\leq\epsilon_t.
\]

They then query the same `mask[c_x,c_y,c_z]`. Thus, assuming
\(\phi(S_k)\) corresponds to \(S_k\), both visit the same next cell set and
produce corresponding state \(S_{k+1}\). Initialization plus induction proves
identical visited voxels, termination, and Boolean result. The exact Manhattan
event bound

\[
|f_x-c_x|+|f_y-c_y|+|f_z-c_z|+3
\]

is also unchanged. No geometry, tolerance, mask convention, or acceptance
threshold changed.

## Reproducible validation

`scripts/validate_allocation_free_voxel_traversal.jl` contains a frozen copy of
the former vector-state implementation and compares it with the active scalar
implementation. Its deterministic seed is `0x5eed20260728`. The default gate
tests 300,000 segments across three masks and spacings, deliberately sampling:

- ordinary interior coordinates;
- exact voxel planes, edges, and corners;
- coordinates within 32 machine epsilons of a boundary;
- points outside the domain; and
- zero-length segments.

The 2026-07-28 run produced zero mismatches. The controlled local benchmark
reported:

| Implementation | Calls | Allocated bytes | Elapsed time |
|---|---:|---:|---:|
| Frozen vector-state reference | 1,000,000 | 400,000,000 | 0.384540458 s |
| Scalar state | 1,000,000 | 0 | 0.277954 s |

Elapsed time is workstation- and compilation-dependent; the defensible result
is zero hot-loop allocation under the measured contract. A remote measurement
of the old implementation independently reported 400,000,000 bytes for the
same call count. Its timing is not compared with the local host.

`test/test_domain_connectivity.jl` additionally requires zero allocation over
10,000 warmed calls and retains the exact face/edge/corner and subdivision
regressions. The allocation assertion is a performance invariant; the existing
Boolean regressions remain the scientific gate. With this regression enabled,
the complete local suite passed 21,048/21,048 assertions in 3m47s on
2026-07-28.

## Scientific and GPU boundary

This optimization adds no biological hypothesis and cannot improve anatomy or
coverage by itself. It preserves Murray diameters, finite-radius capsule
exclusion, outlet access, connected-lumen exit, domain geometry, and serial CPU
authority. It reduces host allocation pressure while CPU workers prepare
candidates whose conservative collision broad phase may run on the one
explicitly preflighted GPU. It does not move the authoritative domain decision
to CUDA and does not authorize exposing additional shared GPUs.
