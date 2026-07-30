"""
Sharded, hash-audited export for the closed coupled perfusion graph.

The manifest is written last. Its absence therefore means the export is
incomplete. The writer never overwrites or deletes an existing path.
"""

function _binary_shard_sha256(path::AbstractString)
    return open(path, "r") do io
        bytes2hex(SHA.sha256(io))
    end
end

function _write_typed_array_shards!(
        output_dir::AbstractString, logical_name::AbstractString,
        values::AbstractVector{T};
        maximum_shard_bytes::Int) where {T}
    isbitstype(T) || error(
        "binary graph shards require an isbits element type")
    maximum_shard_bytes >= sizeof(T) || error(
        "maximum shard size is smaller than one array element")
    occursin(r"^[a-z0-9_]+$", logical_name) || error(
        "binary graph shard names must be lowercase identifiers")
    elements_per_shard = max(1, fld(maximum_shard_bytes, sizeof(T)))
    shard_count = isempty(values) ? 0 : cld(length(values), elements_per_shard)
    shards = Vector{Dict{String, Any}}(undef, shard_count)
    for shard in 1:shard_count
        first_index = (shard - 1) * elements_per_shard + 1
        last_index = min(shard * elements_per_shard, length(values))
        filename = string(
            logical_name, "-", lpad(shard, 6, '0'), ".bin")
        path = joinpath(output_dir, filename)
        ispath(path) && error(
            "refusing to overwrite graph shard $(path)")
        open(path, "w") do io
            write(io, @view values[first_index:last_index])
            flush(io)
        end
        expected_bytes = (last_index - first_index + 1) * sizeof(T)
        filesize(path) == expected_bytes || error(
            "graph shard byte count changed while writing $(path)")
        shards[shard] = Dict{String, Any}(
            "file" => filename,
            "first_index" => first_index,
            "last_index" => last_index,
            "element_count" => last_index - first_index + 1,
            "byte_count" => expected_bytes,
            "sha256" => _binary_shard_sha256(path),
        )
    end
    return Dict{String, Any}(
        "element_type" => string(T),
        "element_bytes" => sizeof(T),
        "element_count" => length(values),
        "byte_order" => "little_endian",
        "shard_count" => shard_count,
        "shards" => shards,
    )
end

function _write_coupled_array!(
        arrays::Dict{String, Any}, output_dir::AbstractString,
        name::AbstractString, values::AbstractVector;
        maximum_shard_bytes::Int)
    arrays[String(name)] = _write_typed_array_shards!(
        output_dir, name, values;
        maximum_shard_bytes=maximum_shard_bytes)
    return arrays
end

"""
    write_coupled_perfusion_graph_shards(output_dir, system; solution=nothing)

Write typed raw arrays in bounded shards plus a TOML manifest of counts, units,
parameters, and SHA-256 digests. `output_dir` must not already exist. A complete
export is identified only by the final `manifest.toml` and
`manifest.toml.sha256` files.
"""
function write_coupled_perfusion_graph_shards(
        output_dir::AbstractString,
        system::CoupledPerfusionSystem;
        solution::Union{Nothing, CoupledPerfusionSolution}=nothing,
        maximum_shard_bytes::Int=64 * 1024^2,
        require_valid_solution::Bool=true)
    Base.ENDIAN_BOM == 0x04030201 || error(
        "coupled perfusion binary export currently requires a little-endian host")
    ispath(output_dir) && error(
        "refusing to overwrite existing coupled graph output $(output_dir)")
    parent = dirname(abspath(output_dir))
    mkpath(parent)
    mkdir(output_dir)

    system_audit = audit_coupled_perfusion_system(system)
    system_audit.valid || error(
        "refusing to export an invalid coupled perfusion system")
    solution_audit = nothing
    if solution !== nothing
        solution_audit = audit_coupled_perfusion_solution(system, solution)
        require_valid_solution && !solution_audit.valid && error(
            "refusing to export an invalid coupled perfusion solution")
    end

    arrays = Dict{String, Any}()
    graph = system.graph
    couplings = system.couplings
    _write_coupled_array!(arrays, output_dir,
        "active_linear_indices", graph.active_linear_indices;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "face_from", graph.face_from;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "face_to", graph.face_to;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "face_axis", graph.face_axis;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "source_vertex_by_macro_node", system.source_vertex_by_macro_node;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "macro_node_network", system.macro_node_network;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "resolved_edge_network", system.resolved_edge_network;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "resolved_edge_segment", system.resolved_edge_segment;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "resolved_edge_from", system.resolved_edge_from;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "resolved_edge_to", system.resolved_edge_to;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "resolved_edge_conductance_m3_pa_s",
        system.resolved_edge_conductance_m3_pa_s;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "coupling_bed_id", couplings.bed_id;
        maximum_shard_bytes=maximum_shard_bytes)
    coupling_role = UInt8[
        role === :arterial ? UInt8(1) : UInt8(2)
        for role in couplings.role]
    _write_coupled_array!(arrays, output_dir,
        "coupling_role", coupling_role;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "coupling_terminal_vertex", couplings.terminal_vertex;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "coupling_macro_node", system.coupling_macro_node;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "coupling_support_radius_cm", couplings.support_radius_cm;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "coupling_total_conductance_m3_pa_s",
        couplings.total_conductance_m3_pa_s;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "coupling_edge_offsets", couplings.edge_offsets;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "coupling_cell_id", couplings.cell_id;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "coupling_weight", couplings.weight;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "boundary_node", system.boundary_node;
        maximum_shard_bytes=maximum_shard_bytes)
    _write_coupled_array!(arrays, output_dir,
        "boundary_pressure_pa", system.boundary_pressure_pa;
        maximum_shard_bytes=maximum_shard_bytes)
    if solution !== nothing
        _write_coupled_array!(arrays, output_dir,
            "pressure_pa", solution.pressure_pa;
            maximum_shard_bytes=maximum_shard_bytes)
    end

    parameters = graph.parameters
    manifest = Dict{String, Any}(
        "schema" => "fullvascular-coupled-perfusion-graph-v1",
        "created_utc" => Dates.format(
            Dates.now(Dates.UTC), dateformat"yyyy-mm-ddTHH:MM:SS.sssZ"),
        "complete" => true,
        "units" => Dict{String, Any}(
            "coordinates" => "cm",
            "pressure" => "Pa",
            "conductance" => "m3/(Pa*s)",
            "flow" => "m3/s",
        ),
        "counts" => Dict{String, Any}(
            "nodes" => system_audit.node_count,
            "edges" => system_audit.edge_count,
            "macro_nodes" => system_audit.macro_node_count,
            "microvascular_cells" => system_audit.microvascular_cell_count,
            "resolved_edges" => system_audit.resolved_edge_count,
            "face_edges_per_compartment" => length(graph.face_from),
            "local_exchange_edges" => system_audit.local_exchange_edge_count,
            "terminal_coupling_edges" =>
                system_audit.terminal_coupling_edge_count,
            "cycle_rank" => system_audit.cycle_rank,
            "components" => system_audit.component_count,
            "dangling_interior_nodes" =>
                system_audit.dangling_interior_node_count,
        ),
        "domain" => Dict{String, Any}(
            "dimensions" => collect(graph.domain_dims),
            "origin_cm" => collect(graph.origin_cm),
            "spacing_cm" => collect(graph.spacing_cm),
            "cell_volume_cm3" => graph.cell_volume_cm3,
            "active_id_by_linear" =>
                "derived by scattering active_linear_indices; not redundantly exported",
        ),
        "microvascular_physics" => Dict{String, Any}(
            "arterial_face_conductance_m3_pa_s" =>
                collect(graph.arterial_face_conductance_m3_pa_s),
            "venous_face_conductance_m3_pa_s" =>
                collect(graph.venous_face_conductance_m3_pa_s),
            "exchange_conductance_m3_pa_s" =>
                graph.exchange_conductance_m3_pa_s,
            "apparent_viscosity_pa_s" => graph.apparent_viscosity_pa_s,
            "arterial_permeability_m2" =>
                parameters.arterial_permeability_m2,
            "venous_permeability_m2" =>
                parameters.venous_permeability_m2,
            "representative_microvessel_diameter_cm" =>
                parameters.representative_microvessel_diameter_cm,
            "resting_perfusion_ml_min_g" =>
                parameters.resting_perfusion_ml_min_g,
            "provenance" => parameters.provenance,
        ),
        "networks" => [Dict{String, Any}(
            "index" => index,
            "name" => system.network_names[index],
            "role" => string(system.network_roles[index]),
            "first_macro_node" => system.network_macro_offsets[index],
            "last_macro_node" =>
                system.network_macro_offsets[index + 1] - 1,
        ) for index in eachindex(system.network_names)],
        "boundaries" => [Dict{String, Any}(
            "node" => Int(system.boundary_node[index]),
            "role" => string(system.boundary_role[index]),
            "pressure_pa" => system.boundary_pressure_pa[index],
        ) for index in eachindex(system.boundary_node)],
        "arrays" => arrays,
    )
    if solution !== nothing
        field_audit = audit_coupled_perfusion_field(system, solution)
        manifest["solution"] = Dict{String, Any}(
            "backend" => string(solution.backend),
            "preconditioner" =>
                "exact_local_arterial_venous_2x2_block_jacobi",
            "iterations" => solution.iterations,
            "solver_relative_residual" => solution.relative_residual,
            "solve_seconds" => solution.solve_seconds,
            "audit_valid" => solution_audit.valid,
            "relative_mass_residual" =>
                solution_audit.relative_mass_residual,
            "relative_node_residual" =>
                solution_audit.relative_node_residual,
            "aortic_inflow_m3_s" => solution_audit.aortic_inflow_m3_s,
            "right_atrial_outflow_m3_s" =>
                solution_audit.right_atrial_outflow_m3_s,
            "energy_dissipation_w" =>
                solution_audit.energy_dissipation_w,
            "field_audit_valid" => field_audit.valid,
            "total_exchange_flow_m3_s" =>
                field_audit.total_exchange_flow_m3_s,
            "maximum_exchange_relative_residual" =>
                field_audit.maximum_exchange_relative_residual,
            "materially_reversed_cell_count" =>
                field_audit.materially_reversed_cell_count,
            "mean_perfusion_ml_min_g" =>
                field_audit.perfusion_ml_min_g.mean,
            "p05_perfusion_ml_min_g" =>
                field_audit.perfusion_ml_min_g.p05,
            "p95_perfusion_ml_min_g" =>
                field_audit.perfusion_ml_min_g.p95,
        )
    end
    manifest_path = joinpath(output_dir, "manifest.toml")
    ispath(manifest_path) && error(
        "refusing to overwrite coupled graph manifest")
    open(manifest_path, "w") do io
        TOML.print(io, manifest; sorted=true)
        flush(io)
    end
    manifest_hash = _binary_shard_sha256(manifest_path)
    hash_path = joinpath(output_dir, "manifest.toml.sha256")
    open(hash_path, "w") do io
        println(io, manifest_hash, "  manifest.toml")
        flush(io)
    end
    return (
        output_dir=abspath(output_dir),
        manifest=manifest_path,
        manifest_sha256=manifest_hash,
        array_count=length(arrays),
        shard_count=sum(array["shard_count"] for array in values(arrays)),
        node_count=system_audit.node_count,
        edge_count=system_audit.edge_count,
    )
end
