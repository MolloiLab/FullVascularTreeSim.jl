# Construction Validation Contract

A serious result is accepted only when all of the following hold.

1. Fixed XCAT centerline coverage and diameters are exactly preserved.
2. The declared `root_vertex` is the unique structural root.
3. The flow-facing arterial output has one connected component.
4. Every nonroot vertex has exactly one incoming segment.
5. Predicted junction degree obeys the configured binary topology.
6. Every segment is finite and nondegenerate.
7. Every predicted segment is contained in the route domain, except the
   explicitly bounded entry from a supplied artery lumen.
8. All nonlocal vessel capsules satisfy finite-radius clearance.
9. Fixed segments do not exceed their declared downstream terminal capacity.
10. Every rejected transaction leaves all tree arrays unchanged.
11. The explicit requested terminal count is reached.
12. The final p95 geometric criterion is reached with zero unclaimed targets.
13. GPU-assisted results pass the same CPU-authoritative final audits.
14. The demand/audit quadrature spacing is finer than the p95 acceptance
    distance; a p95 value quantized to a coarser lattice is diagnostic only.
15. Fixed-count batched growth uses a declared distance-refresh schedule; the
    final p95 is evaluated after an exact GPU distance update, not inferred
    from proposal targets or from the nominal supply radius.
16. Prescribed outlet count equals the aggregate new-terminal budget.
17. Every prescribed outlet transaction increases the terminal count by one
    and terminates at its site within the geometric tolerance.
18. The construction-site plan passes p95 against a separate tissue
    quadrature before route construction begins.
19. Planning-only sites are excluded from reported coverage statistics.
20. A prescribed plan cannot be truncated by a p95 stall rule; all sites must
    commit or the partial result remains diagnostic.
21. Exact planned-site closest-pair separation meets the declared route-grid
    resolution guard; the guard is recorded as numerical, not physiological.
22. A terminal target lying on the final route edge replaces the overshooting
    graph endpoint, so the committed path cannot contain a retracing snap edge.
23. Undirected lazy A* is first solved from the target toward the legal source
    connectors using exact connector costs; reversing the returned node chain
    must preserve the globally minimum complete route cost.
24. Directional A* work is deterministically bounded. Exhausting that bound is
    a search status, not evidence that no route exists; the opposite direction
    and then an exact bidirectional shortest-path fallback must remain
    available.
25. A direct anchor-to-site segment may bypass graph routing only after exact
    domain, fixed-entry, same-tree capsule, and external-tree predicates pass.
    It must terminate at the prescribed site and remain subject to the normal
    serial Murray and topology transaction.
26. Bidirectional fallback may terminate only when the sum of the smallest
    unsettled forward and reverse labels is no less than the best complete
    meeting cost. The returned source-to-target chain remains subject to the
    same exact edge, collision, and transaction checks as an A* route.
27. Before weighted fallback, an unweighted bidirectional traversal may reject
    only after proving the source and target components disconnected under the
    same blocked-edge set. If connected, its path is an upper bound only;
    weighted bidirectional search must still prove the minimum-cost route.
28. Comparable-scale anchor count is an upper limit. An expanding spatial
    search may return fewer candidates only after its exact unvisited-distance
    lower bound exceeds the greatest connector distance permitted by the
    segment-length cap and comparability ratio. The independent nearest anchor
    must remain available.
29. A prescribed farthest-first schedule may change topology but never site
    membership. Every selected site must still connect to the existing rooted
    tree through the same exact transaction, and final acceptance remains
    independent of construction order.
30. Speculative preparation is read-only. A prepared proposal may mutate the
    tree only after deterministic conflict selection and complete serial exact
    revalidation against every earlier commit in the batch.
31. GPU collision negatives are broad-phase certificates only. Ambiguous
    results and every final transaction are evaluated by the exact CPU capsule
    predicate; the final whole-network artery/vein audit remains CPU
    authoritative.
32. A requested multi-GPU replica count must equal an approved visible-device
    set established by the shared-compute preflight. Missing replicas fail
    closed rather than silently changing the numerical execution contract.
33. A reused successful route must be rescreened against the current geometry.
    A failed-route result may be reused only while sources, goals, connector
    costs, radius, turn penalty, tree epoch, and external obstacles are
    invariant.
34. Every incremental checkpoint shard is content-hashed, tree delta counts are
    continuous, and reconstructed topology passes the ordinary exact topology
    audit before work resumes. A missing or reordered shard fails closed.
35. GPU and CPU validation on a bounded synthetic hierarchy is a correctness
    gate, not a throughput result. Production readiness requires an XCAT scale
    benchmark with batch occupancy, screening throughput, CPU fallback,
    deferral, cache-hit, checkpoint, memory, and wall-time measurements.
36. Mutable A* label and indexed-heap state has exactly one owner for the full
    lazy-routing transaction. Speculative workspaces are identity-distinct,
    concurrent accidental reuse is serialized, and a stale node-to-heap
    position aborts rather than contributing a candidate route.

Checkpoint trees from a stalled or rejected run are diagnostic. They are not
resumed through a repair pipeline and are not promoted to production output.
