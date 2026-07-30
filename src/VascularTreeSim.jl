"""
    VascularTreeSim

A Julia package for vascular tree generation using competitive constrained
constructive optimization (CCO) within anatomical domains.

# Quick Start
```julia
using VascularTreeSim

# From TOML config (XCAT phantom workflow)
config = load_organ_config("configs/coronary.toml")
result = run_growth(config; output_dir="output")

# From seed point (synthetic geometry)
tree = growth_tree_from_seed("MyTree", SVector(0.0, 0.0, 0.0))
```

See also: [`run_growth`](@ref), [`grow_trees_mcp!`](@ref), [`growth_tree_from_seed`](@ref)
"""
module VascularTreeSim

using Random
using DelimitedFiles
using Dates
using Printf
using LinearAlgebra
using StaticArrays
using Statistics
using Serialization
using SHA
using TOML
import Base.Threads

include("organ_config.jl")
include("nrb_parser.jl")
include("centerline.jl")
include("spatial_grid.jl")
include("domain_builder.jl")
include("growth_tree.jl")
include("segment_index.jl")
include("demand_partition.jl")
include("construction_policy.jl")
include("gpu_interface.jl")
include("gpu_domain_screen.jl")
include("gpu_capsule_batch.jl")
include("gpu_murray_hierarchy.jl")
include("growth_batch.jl")
include("graph_routing.jl")
include("gpu_route_field.jl")
include("gpu_voxel_route_forest.jl")
include("growth_engine.jl")
include("planned_hierarchical_growth.jl")
include("gpu_bulk_materialization.jl")
include("gpu_routed_hierarchy.jl")
include("gpu_route_forest.jl")
include("vascular_network.jl")
include("gpu_perfusion_bed_planner.jl")
include("microvascular_exchange.jl")
include("microvascular_perfusion_graph.jl")
include("coupled_perfusion_solver.jl")
include("microvascular_graph_export.jl")
include("phantom_extraction.jl")
include("csv_io.jl")
include("flow_export.jl")
include("viewer.jl")
include("voxelizer.jl")

# ── Types ──
export OrganConfig,
       ConstructionConfig,
       VesselTreeSpec,
       XCATNurbsSurface,
       XCATCenterline,
       XCATTreeConnection,
       XCATCenterlineTree,
       PointCloudGrid,
       VoxelShellDomain,
       GrowthTree,
       VascularNetwork,
       PerfusionBed,
       MicrovascularExchangeParameters,
       ResolvedMicrovascularInterface,
       MicrovascularExchange,
       MicrovascularPerfusionParameters,
       MicrovascularPerfusionGraph,
       MicrovascularTerminalCouplings,
       CoupledPerfusionSystem,
       CoupledPerfusionSolution,
       DomainGraph,
       GraphSpatialGrid

# ── Config ──
export load_organ_config

# ── XCAT parsing ──
export parse_xcat_nrb,
       parse_xcat_grouped_nrb,
       xcat_object_dict,
       xcat_bounds,
       xcat_center,
       xcat_group_name,
       xcat_sample_surface,
       xcat_centerline_from_surface,
       build_vessel_trees

# ── Domain construction ──
export build_voxel_shell_domain_floodfill,
       build_multipatch_voxel_domain_floodfill,
       voxel_mask_points,
       domain_volume_cm3,
       equivalent_sphere_supply_radius_cm,
       centered_cube_p95_radius_cm,
       coverage_target_points,
       coverage_target_points_blockwise,
       sample_domain_points,
       shell_distance_components,
       shell_midwall_cost,
       point_in_domain,
       restrict_domain_to_seeded_components,
       retain_seeded_or_fixed_access_components,
       restrict_domain_to_largest_component

# ── Tree construction ──
export growth_tree_from_xcat,
       growth_tree_from_seed,
       reroot_fixed_tree!,
       ConstructionPolicy,
       murray_diameter_from_terminals,
       murray_terminal_capacity,
       fixed_segment_capacity_audit,
       assert_fixed_segment_capacity!,
       fixed_segment_geometry_snapshot,
       fixed_segment_geometry_audit,
       assert_fixed_segment_geometry_preserved!,
       tree_topology_audit,
       assert_tree_topology!

# ── Acceleration ──
export SegmentSpatialIndex,
       build_segment_index,
       gpu_available

# ── Growth engine ──
export build_domain_graph,
       growth_domain_audit,
       assert_growth_domain!,
       constrain_planned_outlets_to_fixed_clearance,
       grow_planned_hierarchy!,
       load_completed_planned_hierarchy_tree,
       partition_demand_points_by_tree,
       plan_perfusion_beds,
       assign_perfusion_bed_networks,
       growth_collision_obstacle,
       cross_network_clearance_audit,
       grow_coupled_vascular_networks!,
       calibrate_resolved_microvascular_interface,
       assert_resolved_microvascular_interface!,
       set_fixed_tree_terminal_diameter!,
       build_microvascular_exchanges,
       isotropic_microvascular_permeability_m2,
       microvascular_redistribution_length_cm,
       build_microvascular_perfusion_graph,
       microvascular_cell_center_cm,
       audit_microvascular_perfusion_graph,
       microvascular_support_coverage,
       microvascular_source_coverage,
       build_microvascular_terminal_couplings,
       audit_microvascular_terminal_couplings,
       build_coupled_perfusion_system,
       audit_coupled_perfusion_system,
       solve_coupled_perfusion,
       audit_coupled_perfusion_solution,
       audit_coupled_perfusion_field,
       write_coupled_perfusion_graph_shards,
       calibrate_closed_loop_reference_hemodynamics,
       audit_vascular_morphometry,
       assert_vascular_morphometry!,
       audit_closed_coronary_circulation,
       grow_trees_mcp!

# ── Phantom extraction ──
export PhantomData,
       load_xcat_phantom,
       extract_structure_points,
       extract_all_structures,
       save_structure_csv,
       XCAT_LABELS,
       EXTRACTION_GROUPS,
       EXTRACTION_STRIDES

# ── Voxelization & Raw output ──
export voxelize_trees,
       embed_trees_in_phantom!,
       write_phantom_raw,
       nrb_to_phantom,
       NRB_TO_PHANTOM_OFFSET

# ── I/O & Visualization ──
export write_growth_csv,
       write_arterial_growth_csv,
       write_flow_topology_audit_csv,
       write_terminal_path_audit_csv,
       write_root_territory_audit_csv,
       write_diameter_order_audit_csv,
       write_hemodynamic_tree_csv,
       write_terminal_bed_audit_csv,
       write_full_vascular_csv,
       write_perfusion_bed_csv,
       read_perfusion_bed_csv,
       write_microvascular_exchange_csv,
       write_closed_circulation_graph,
       growth_viewer_html,
       domain_check_html

# ── Top-level pipeline ──
export run_growth

end # module VascularTreeSim
