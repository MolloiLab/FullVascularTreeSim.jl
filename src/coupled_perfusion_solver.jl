"""
Conservative pressure/flow solve for the complete resolved-vessel and
two-compartment microvascular graph.

The solver operates on the geometry exactly as constructed. It does not move,
prune, reconnect, or otherwise repair a vessel after construction. Inactive
fixed XCAT stubs with no downstream perfusion demand remain in the geometry
export but are deliberately absent from this active hydraulic graph.
"""

"""Compact active hydraulic graph coupled to the finite-volume myocardium."""
struct CoupledPerfusionSystem
    graph::MicrovascularPerfusionGraph
    couplings::MicrovascularTerminalCouplings
    network_names::Vector{String}
    network_roles::Vector{Symbol}
    network_macro_offsets::Vector{Int64}
    source_vertex_by_macro_node::Vector{Int32}
    macro_node_network::Vector{Int32}
    macro_node_by_source_vertex::Vector{Vector{Int32}}
    resolved_edge_network::Vector{Int32}
    resolved_edge_segment::Vector{Int32}
    resolved_edge_from::Vector{Int32}
    resolved_edge_to::Vector{Int32}
    resolved_edge_conductance_m3_pa_s::Vector{Float64}
    coupling_macro_node::Vector{Int32}
    boundary_node::Vector{Int32}
    boundary_pressure_pa::Vector{Float64}
    boundary_role::Vector{Symbol}
    macro_node_count::Int
    cell_count::Int
    arterial_cell_offset::Int
    venous_cell_offset::Int
    node_count::Int
    discharge_hematocrit::Float64
    plasma_viscosity_pa_s::Float64
end

"""Pressure solution and iterative-solver diagnostics."""
struct CoupledPerfusionSolution
    pressure_pa::Vector{Float64}
    iterations::Int
    relative_residual::Float64
    converged::Bool
    backend::Symbol
    solve_seconds::Float64
end

@inline _arterial_cell_node(
    system::CoupledPerfusionSystem, cell::Integer) =
    system.arterial_cell_offset + Int(cell)

@inline _venous_cell_node(
    system::CoupledPerfusionSystem, cell::Integer) =
    system.venous_cell_offset + Int(cell)

@inline function _resolved_vessel_conductance_m3_pa_s(
        tree::GrowthTree, segment::Int,
        plasma_viscosity_pa_s::Float64,
        discharge_hematocrit::Float64)
    length_cm = norm(
        tree.vertices[tree.segment_end[segment]] -
        tree.vertices[tree.segment_start[segment]])
    diameter_cm = tree.segment_diameter_cm[segment]
    length_cm > DEGENERATE_SEGMENT_LENGTH_CM || error(
        "active hydraulic segment $(segment) is degenerate")
    isfinite(diameter_cm) && diameter_cm > 0.0 || error(
        "active hydraulic segment $(segment) has nonphysical diameter")
    viscosity_pa_s = plasma_viscosity_pa_s *
        _pries_1992_relative_viscosity(
            1.0e4 * diameter_cm, discharge_hematocrit)
    resistance = _poiseuille_resistance_si(
        length_cm, diameter_cm, viscosity_pa_s)
    isfinite(resistance) && resistance > 0.0 || error(
        "active hydraulic segment $(segment) has nonphysical resistance")
    return inv(resistance)
end

"""
    build_coupled_perfusion_system(networks, graph, couplings; ...)

Build one compact, closed hydraulic system without modifying source geometry.
Resolved segment conductance follows Poiseuille flow with the declared Pries
apparent-viscosity relation. Aortic arterial roots and venous right-atrial
roots are the only Dirichlet boundaries.
"""
function build_coupled_perfusion_system(
        networks::AbstractVector{VascularNetwork},
        graph::MicrovascularPerfusionGraph,
        couplings::MicrovascularTerminalCouplings;
        aortic_pressure_mmhg::Float64=95.0,
        right_atrial_pressure_mmhg::Float64=5.0,
        discharge_hematocrit::Float64=0.45,
        plasma_viscosity_pa_s::Float64=1.2e-3)
    isempty(networks) && error(
        "coupled perfusion system requires vascular networks")
    aortic_pressure_mmhg > right_atrial_pressure_mmhg || error(
        "aortic pressure must exceed right-atrial pressure")
    all(value -> isfinite(value) && value > 0.0,
        (aortic_pressure_mmhg, right_atrial_pressure_mmhg,
         plasma_viscosity_pa_s)) || error(
        "coupled perfusion pressures and viscosity must be finite and positive")
    0.0 <= discharge_hematocrit < 1.0 || error(
        "coupled perfusion hematocrit must lie in [0, 1)")
    graph_audit = audit_microvascular_perfusion_graph(graph)
    graph_audit.valid || error(
        "coupled perfusion requires a valid connected microvascular graph")
    coupling_audit = audit_microvascular_terminal_couplings(graph, couplings)
    coupling_audit.valid || error(
        "coupled perfusion requires valid conservative terminal couplings")

    network_names = [network.name for network in networks]
    length(unique(network_names)) == length(network_names) || error(
        "coupled perfusion network names must be unique")
    network_roles = [network.role for network in networks]
    network_index = Dict(
        name => index for (index, name) in enumerate(network_names))

    active_degrees = Vector{Vector{Int}}(undef, length(networks))
    macro_node_by_source_vertex = Vector{Vector{Int32}}(
        undef, length(networks))
    network_macro_offsets = Vector{Int64}(undef, length(networks) + 1)
    network_macro_offsets[1] = 1
    macro_node_count = 0
    for (index, network) in enumerate(networks)
        tree_topology_audit(network.tree).valid || error(
            "coupled perfusion source tree $(network.name) is invalid")
        degree, _ = _active_flow_vertex_degrees(network)
        active_degrees[index] = degree
        source_map = zeros(Int32, length(network.tree.vertices))
        for vertex in eachindex(degree)
            degree[vertex] > 0 || continue
            macro_node_count += 1
            macro_node_count <= typemax(Int32) || error(
                "coupled perfusion macro-node count exceeds Int32 capacity")
            source_map[vertex] = Int32(macro_node_count)
        end
        source_map[network.tree.root_vertex] != 0 || error(
            "network $(network.name) has no active hydraulic root")
        macro_node_by_source_vertex[index] = source_map
        network_macro_offsets[index + 1] = macro_node_count + 1
    end

    source_vertex_by_macro_node = Vector{Int32}(undef, macro_node_count)
    macro_node_network = Vector{Int32}(undef, macro_node_count)
    for (network_id, source_map) in enumerate(macro_node_by_source_vertex)
        for source_vertex in eachindex(source_map)
            macro_node = Int(source_map[source_vertex])
            macro_node == 0 && continue
            source_vertex_by_macro_node[macro_node] = Int32(source_vertex)
            macro_node_network[macro_node] = Int32(network_id)
        end
    end

    resolved_edge_count = sum(
        count(segment -> _active_flow_segment(network.tree, segment),
            eachindex(network.tree.segment_start))
        for network in networks)
    resolved_edge_network = Vector{Int32}(undef, resolved_edge_count)
    resolved_edge_segment = Vector{Int32}(undef, resolved_edge_count)
    resolved_edge_from = Vector{Int32}(undef, resolved_edge_count)
    resolved_edge_to = Vector{Int32}(undef, resolved_edge_count)
    resolved_edge_conductance = Vector{Float64}(
        undef, resolved_edge_count)
    edge_position = 0
    for (network_id, network) in enumerate(networks)
        tree = network.tree
        source_map = macro_node_by_source_vertex[network_id]
        for segment in eachindex(tree.segment_start)
            _active_flow_segment(tree, segment) || continue
            edge_position += 1
            from = source_map[tree.segment_start[segment]]
            to = source_map[tree.segment_end[segment]]
            from != 0 && to != 0 || error(
                "active resolved edge references an inactive macro node")
            resolved_edge_network[edge_position] = Int32(network_id)
            resolved_edge_segment[edge_position] = Int32(segment)
            resolved_edge_from[edge_position] = from
            resolved_edge_to[edge_position] = to
            resolved_edge_conductance[edge_position] =
                _resolved_vessel_conductance_m3_pa_s(
                    tree, segment, plasma_viscosity_pa_s,
                    discharge_hematocrit)
        end
    end
    edge_position == resolved_edge_count || error(
        "resolved hydraulic edge count changed during assembly")

    terminal_count = length(couplings.bed_id)
    coupling_macro_node = Vector{Int32}(undef, terminal_count)
    network_coupling_counts = zeros(Int, length(networks))
    for terminal in 1:terminal_count
        network_id = get(network_index, couplings.network[terminal], 0)
        network_id != 0 || error(
            "terminal coupling references an unknown network")
        networks[network_id].role === couplings.role[terminal] || error(
            "terminal coupling role does not match its resolved network")
        source_vertex = Int(couplings.terminal_vertex[terminal])
        source_map = macro_node_by_source_vertex[network_id]
        1 <= source_vertex <= length(source_map) || error(
            "terminal coupling source vertex is out of bounds")
        macro_node = source_map[source_vertex]
        macro_node != 0 || error(
            "terminal coupling references an inactive resolved node")
        coupling_macro_node[terminal] = macro_node
        network_coupling_counts[network_id] += 1
    end
    all(>(0), network_coupling_counts) || error(
        "every resolved network must have at least one microvascular coupling")

    cell_count = length(graph.active_linear_indices)
    arterial_cell_offset = macro_node_count
    venous_cell_offset = macro_node_count + cell_count
    node_count = macro_node_count + 2 * cell_count
    node_count <= typemax(Int32) || error(
        "coupled perfusion node count exceeds Int32 capacity")

    boundary_node = Int32[]
    boundary_pressure_pa = Float64[]
    boundary_role = Symbol[]
    for (network_id, network) in enumerate(networks)
        push!(boundary_node,
            macro_node_by_source_vertex[network_id][network.tree.root_vertex])
        if network.role === :arterial
            push!(boundary_pressure_pa,
                aortic_pressure_mmhg * _MMHG_TO_PA)
            push!(boundary_role, :aortic_inlet)
        elseif network.role === :venous
            push!(boundary_pressure_pa,
                right_atrial_pressure_mmhg * _MMHG_TO_PA)
            push!(boundary_role, :right_atrial_outlet)
        else
            error("unsupported vascular role $(network.role)")
        end
    end
    length(unique(boundary_node)) == length(boundary_node) || error(
        "coupled perfusion boundary nodes must be unique")
    any(==(:aortic_inlet), boundary_role) || error(
        "coupled perfusion system has no aortic inlet")
    any(==(:right_atrial_outlet), boundary_role) || error(
        "coupled perfusion system has no right-atrial outlet")

    system = CoupledPerfusionSystem(
        graph, couplings, network_names, network_roles,
        network_macro_offsets, source_vertex_by_macro_node,
        macro_node_network, macro_node_by_source_vertex,
        resolved_edge_network, resolved_edge_segment,
        resolved_edge_from, resolved_edge_to,
        resolved_edge_conductance, coupling_macro_node,
        boundary_node, boundary_pressure_pa, boundary_role,
        macro_node_count, cell_count, arterial_cell_offset,
        venous_cell_offset, node_count, discharge_hematocrit,
        plasma_viscosity_pa_s)
    audit = audit_coupled_perfusion_system(system)
    audit.valid || error(
        "coupled perfusion assembly audit failed: dangling=" *
        "$(audit.dangling_interior_node_count), conductance=" *
        "$(audit.conductance_valid), cycles=$(audit.cycle_rank)")
    return system
end

function _for_each_coupled_edge(f, system::CoupledPerfusionSystem)
    @inbounds for edge in eachindex(system.resolved_edge_from)
        f(Int(system.resolved_edge_from[edge]),
          Int(system.resolved_edge_to[edge]),
          system.resolved_edge_conductance_m3_pa_s[edge])
    end
    graph = system.graph
    @inbounds for face in eachindex(graph.face_from)
        first_cell = Int(graph.face_from[face])
        second_cell = Int(graph.face_to[face])
        axis = Int(graph.face_axis[face])
        f(_arterial_cell_node(system, first_cell),
          _arterial_cell_node(system, second_cell),
          graph.arterial_face_conductance_m3_pa_s[axis])
        f(_venous_cell_node(system, first_cell),
          _venous_cell_node(system, second_cell),
          graph.venous_face_conductance_m3_pa_s[axis])
    end
    @inbounds for cell in 1:system.cell_count
        f(_arterial_cell_node(system, cell),
          _venous_cell_node(system, cell),
          graph.exchange_conductance_m3_pa_s)
    end
    couplings = system.couplings
    @inbounds for terminal in eachindex(couplings.bed_id)
        macro_node = Int(system.coupling_macro_node[terminal])
        arterial = couplings.role[terminal] === :arterial
        total_conductance =
            couplings.total_conductance_m3_pa_s[terminal]
        first_edge = Int(couplings.edge_offsets[terminal])
        last_edge = Int(couplings.edge_offsets[terminal + 1]) - 1
        for edge in first_edge:last_edge
            cell = Int(couplings.cell_id[edge])
            cell_node = arterial ?
                _arterial_cell_node(system, cell) :
                _venous_cell_node(system, cell)
            f(macro_node, cell_node,
              total_conductance * couplings.weight[edge])
        end
    end
    return nothing
end

"""Audit topology, positive conductance, boundary closure, and cycle rank."""
function audit_coupled_perfusion_system(system::CoupledPerfusionSystem)
    degrees = zeros(Int32, system.node_count)
    conductance_valid = true
    edge_count = 0
    _for_each_coupled_edge(system) do first, second, conductance
        edge_count += 1
        if !(1 <= first <= system.node_count &&
                1 <= second <= system.node_count && first != second &&
                isfinite(conductance) && conductance > 0.0)
            conductance_valid = false
            return
        end
        degrees[first] += Int32(1)
        degrees[second] += Int32(1)
    end
    boundary_mask = falses(system.node_count)
    for node32 in system.boundary_node
        node = Int(node32)
        1 <= node <= system.node_count || continue
        boundary_mask[node] = true
    end
    dangling_interior = 0
    isolated = 0
    for node in 1:system.node_count
        degrees[node] == 0 && (isolated += 1)
        !boundary_mask[node] && degrees[node] == 1 &&
            (dangling_interior += 1)
    end
    graph_audit = audit_microvascular_perfusion_graph(system.graph)
    every_network_coupled = all(network_id -> any(terminal ->
        Int(system.macro_node_network[
            Int(system.coupling_macro_node[terminal])]) == network_id,
        eachindex(system.coupling_macro_node)),
        eachindex(system.network_names))
    # Connectivity is a constructive proof: the finite-volume cell graph is
    # connected; every arterial cell is joined to its venous counterpart; and
    # every active resolved tree has a coupling into that common cell graph.
    connectivity_proof_valid = graph_audit.connected_component_count == 1 &&
        every_network_coupled && !isempty(system.boundary_node)
    component_count = connectivity_proof_valid ? 1 : 0
    cycle_rank = connectivity_proof_valid ?
        edge_count - system.node_count + 1 : -1
    boundary_valid = length(system.boundary_node) ==
        length(system.boundary_pressure_pa) ==
        length(system.boundary_role) &&
        length(unique(system.boundary_node)) ==
            length(system.boundary_node) &&
        all(value -> isfinite(value) && value > 0.0,
            system.boundary_pressure_pa) &&
        any(==(:aortic_inlet), system.boundary_role) &&
        any(==(:right_atrial_outlet), system.boundary_role)
    valid = conductance_valid && connectivity_proof_valid &&
        boundary_valid && dangling_interior == 0 && isolated == 0 &&
        cycle_rank > 0
    return (
        valid=valid,
        node_count=system.node_count,
        macro_node_count=system.macro_node_count,
        microvascular_cell_count=system.cell_count,
        resolved_edge_count=length(system.resolved_edge_from),
        microvascular_face_edge_count=2 * length(system.graph.face_from),
        local_exchange_edge_count=system.cell_count,
        terminal_coupling_edge_count=length(system.couplings.cell_id),
        edge_count=edge_count,
        component_count=component_count,
        connectivity_proof_valid=connectivity_proof_valid,
        cycle_rank=cycle_rank,
        isolated_node_count=isolated,
        dangling_interior_node_count=dangling_interior,
        boundary_node_count=length(system.boundary_node),
        conductance_valid=conductance_valid,
        boundary_valid=boundary_valid,
    )
end

function _coupled_boundary_mask(system::CoupledPerfusionSystem)
    mask = falses(system.node_count)
    @inbounds for node in system.boundary_node
        mask[Int(node)] = true
    end
    return mask
end

function _apply_coupled_laplacian_cpu!(
        output::Vector{Float64}, input::Vector{Float64},
        system::CoupledPerfusionSystem;
        zero_boundary_rows::Bool=true)
    length(output) == length(input) == system.node_count || error(
        "coupled Laplacian vectors have the wrong length")
    fill!(output, 0.0)
    _for_each_coupled_edge(system) do first, second, conductance
        difference = conductance * (input[first] - input[second])
        output[first] += difference
        output[second] -= difference
    end
    if zero_boundary_rows
        @inbounds for node in system.boundary_node
            output[Int(node)] = 0.0
        end
    end
    return output
end

function _coupled_jacobi_diagonal(system::CoupledPerfusionSystem)
    diagonal = zeros(Float64, system.node_count)
    _for_each_coupled_edge(system) do first, second, conductance
        diagonal[first] += conductance
        diagonal[second] += conductance
    end
    @inbounds for node in system.boundary_node
        diagonal[Int(node)] = 1.0
    end
    all(value -> isfinite(value) && value > 0.0, diagonal) || error(
        "coupled perfusion Jacobi diagonal is nonphysical")
    return diagonal
end

"""
Apply an SPD physics-block Jacobi preconditioner. Macrovascular nodes retain
their scalar diagonal, while each co-located arterial/venous cell pair uses
the exact inverse of its local 2x2 exchange block. This analytically removes
the stiffest inter-compartment mode without changing the operator or solution.
"""
function _apply_coupled_block_jacobi_cpu!(
        output::Vector{Float64}, residual::Vector{Float64},
        diagonal::Vector{Float64}, system::CoupledPerfusionSystem)
    length(output) == length(residual) == length(diagonal) ==
        system.node_count || error(
        "coupled block-Jacobi vectors have the wrong length")
    @inbounds for node in 1:system.macro_node_count
        output[node] = residual[node] / diagonal[node]
    end
    exchange = system.graph.exchange_conductance_m3_pa_s
    @inbounds for cell in 1:system.cell_count
        arterial_node = _arterial_cell_node(system, cell)
        venous_node = _venous_cell_node(system, cell)
        arterial_diagonal = diagonal[arterial_node]
        venous_diagonal = diagonal[venous_node]
        determinant = arterial_diagonal * venous_diagonal - exchange^2
        isfinite(determinant) && determinant > 0.0 || error(
            "coupled compartment block is not positive definite")
        arterial_residual = residual[arterial_node]
        venous_residual = residual[venous_node]
        output[arterial_node] =
            (venous_diagonal * arterial_residual +
             exchange * venous_residual) / determinant
        output[venous_node] =
            (exchange * arterial_residual +
             arterial_diagonal * venous_residual) / determinant
    end
    return output
end

function _coupled_reference_pressure_guess(system::CoupledPerfusionSystem)
    graph_parameters = system.graph.parameters
    pressure = Vector{Float64}(undef, system.node_count)
    arterial_interface_pa =
        graph_parameters.arterial_interface_pressure_mmhg * _MMHG_TO_PA
    venous_interface_pa =
        graph_parameters.venous_interface_pressure_mmhg * _MMHG_TO_PA
    @inbounds for macro_node in 1:system.macro_node_count
        network_id = Int(system.macro_node_network[macro_node])
        pressure[macro_node] = system.network_roles[network_id] === :arterial ?
            arterial_interface_pa : venous_interface_pa
    end
    arterial_range = (system.arterial_cell_offset + 1):(
        system.arterial_cell_offset + system.cell_count)
    venous_range = (system.venous_cell_offset + 1):(
        system.venous_cell_offset + system.cell_count)
    pressure[arterial_range] .=
        arterial_interface_pa
    pressure[venous_range] .=
        venous_interface_pa
    @inbounds for position in eachindex(system.boundary_node)
        pressure[Int(system.boundary_node[position])] =
            system.boundary_pressure_pa[position]
    end
    return pressure
end

function _solve_coupled_perfusion_cpu(
        system::CoupledPerfusionSystem;
        relative_tolerance::Float64=1.0e-9,
        maximum_iterations::Int=20_000,
        initial_pressure_pa::Union{Nothing, Vector{Float64}}=nothing)
    0.0 < relative_tolerance < 1.0 || error(
        "coupled perfusion relative tolerance must lie in (0, 1)")
    maximum_iterations >= 1 || error(
        "coupled perfusion maximum iterations must be positive")
    boundary_mask = _coupled_boundary_mask(system)
    base = zeros(Float64, system.node_count)
    @inbounds for position in eachindex(system.boundary_node)
        base[Int(system.boundary_node[position])] =
            system.boundary_pressure_pa[position]
    end
    right_hand_side = similar(base)
    _apply_coupled_laplacian_cpu!(
        right_hand_side, base, system; zero_boundary_rows=true)
    right_hand_side .*= -1.0

    initial = initial_pressure_pa === nothing ?
        _coupled_reference_pressure_guess(system) :
        copy(initial_pressure_pa)
    length(initial) == system.node_count || error(
        "initial coupled pressure has the wrong length")
    all(isfinite, initial) || error(
        "initial coupled pressure must be finite")
    unknown = initial - base
    unknown[boundary_mask] .= 0.0
    product = similar(unknown)
    _apply_coupled_laplacian_cpu!(product, unknown, system)
    residual = right_hand_side - product
    residual[boundary_mask] .= 0.0
    diagonal = _coupled_jacobi_diagonal(system)
    preconditioned = similar(residual)
    _apply_coupled_block_jacobi_cpu!(
        preconditioned, residual, diagonal, system)
    direction = copy(preconditioned)
    residual_dot_preconditioned = dot(residual, preconditioned)
    isfinite(residual_dot_preconditioned) &&
        residual_dot_preconditioned >= 0.0 || error(
        "coupled perfusion initial residual is nonphysical")
    initial_residual_norm = norm(residual)
    denominator = max(norm(right_hand_side), initial_residual_norm,
        eps(Float64))
    relative_residual = initial_residual_norm / denominator
    converged = relative_residual <= relative_tolerance
    iterations = 0
    started = time_ns()
    while !converged && iterations < maximum_iterations
        iterations += 1
        _apply_coupled_laplacian_cpu!(product, direction, system)
        curvature = dot(direction, product)
        isfinite(curvature) && curvature > 0.0 || error(
            "coupled perfusion operator lost positive definiteness at " *
            "iteration $(iterations)")
        step = residual_dot_preconditioned / curvature
        unknown .+= step .* direction
        residual .-= step .* product
        unknown[boundary_mask] .= 0.0
        residual[boundary_mask] .= 0.0
        relative_residual = norm(residual) / denominator
        converged = relative_residual <= relative_tolerance
        converged && break
        _apply_coupled_block_jacobi_cpu!(
            preconditioned, residual, diagonal, system)
        next_dot = dot(residual, preconditioned)
        isfinite(next_dot) && next_dot >= 0.0 || error(
            "coupled perfusion preconditioned residual became nonphysical")
        beta = next_dot / residual_dot_preconditioned
        direction .= preconditioned .+ beta .* direction
        direction[boundary_mask] .= 0.0
        residual_dot_preconditioned = next_dot
    end
    solve_seconds = (time_ns() - started) * 1.0e-9
    pressure = unknown + base
    @inbounds for position in eachindex(system.boundary_node)
        pressure[Int(system.boundary_node[position])] =
            system.boundary_pressure_pa[position]
    end
    return CoupledPerfusionSolution(
        pressure, iterations, relative_residual, converged, :cpu,
        solve_seconds)
end

"""
    solve_coupled_perfusion(system; backend=:auto, ...)

Solve the symmetric positive-definite Dirichlet-eliminated graph Laplacian.
`:cpu` is the deterministic reference. `:gpu` requires the CUDA extension;
`:auto` selects it only when the extension is active.
"""
function solve_coupled_perfusion(
        system::CoupledPerfusionSystem;
        backend::Symbol=:auto,
        relative_tolerance::Float64=1.0e-9,
        maximum_iterations::Int=20_000,
        initial_pressure_pa::Union{Nothing, Vector{Float64}}=nothing)
    backend in (:auto, :cpu, :gpu) || error(
        "coupled perfusion backend must be auto, cpu, or gpu")
    resolved_backend = backend === :auto ?
        (gpu_available() ? :gpu : :cpu) : backend
    if resolved_backend === :gpu
        _require_gpu_backend(true)
        return _gpu_solve_coupled_perfusion_system(
            system; relative_tolerance=relative_tolerance,
            maximum_iterations=maximum_iterations,
            initial_pressure_pa=initial_pressure_pa)
    end
    return _solve_coupled_perfusion_cpu(
        system; relative_tolerance=relative_tolerance,
        maximum_iterations=maximum_iterations,
        initial_pressure_pa=initial_pressure_pa)
end

"""Recompute conservation and energy from a solution independently on CPU."""
function audit_coupled_perfusion_solution(
        system::CoupledPerfusionSystem,
        solution::CoupledPerfusionSolution;
        maximum_relative_mass_residual::Float64=1.0e-7,
        maximum_relative_node_residual::Float64=1.0e-7)
    length(solution.pressure_pa) == system.node_count || error(
        "coupled perfusion solution has the wrong node count")
    all(isfinite, solution.pressure_pa) || error(
        "coupled perfusion solution contains nonfinite pressure")
    laplacian = similar(solution.pressure_pa)
    _apply_coupled_laplacian_cpu!(
        laplacian, solution.pressure_pa, system;
        zero_boundary_rows=false)
    boundary_mask = _coupled_boundary_mask(system)
    total_inflow_m3_s = 0.0
    total_outflow_m3_s = 0.0
    aortic_inflow_m3_s = 0.0
    right_atrial_outflow_m3_s = 0.0
    for position in eachindex(system.boundary_node)
        node = Int(system.boundary_node[position])
        outward_from_boundary = laplacian[node]
        total_inflow_m3_s += max(outward_from_boundary, 0.0)
        total_outflow_m3_s += max(-outward_from_boundary, 0.0)
        if system.boundary_role[position] === :aortic_inlet
            aortic_inflow_m3_s += outward_from_boundary
        else
            right_atrial_outflow_m3_s += -outward_from_boundary
        end
    end
    interior_residual = laplacian[.!boundary_mask]
    maximum_node_residual_m3_s = maximum(abs, interior_residual)
    l2_node_residual_m3_s = norm(interior_residual)
    flow_scale = max(total_inflow_m3_s, total_outflow_m3_s, eps(Float64))
    relative_node_residual = maximum_node_residual_m3_s / flow_scale
    relative_mass_residual = abs(
        total_inflow_m3_s - total_outflow_m3_s) / flow_scale

    energy_dissipation_w = 0.0
    _for_each_coupled_edge(system) do first, second, conductance
        pressure_drop = solution.pressure_pa[first] -
            solution.pressure_pa[second]
        energy_dissipation_w += conductance * pressure_drop^2
    end
    minimum_boundary_pressure = minimum(system.boundary_pressure_pa)
    maximum_boundary_pressure = maximum(system.boundary_pressure_pa)
    pressure_tolerance = 1024eps(maximum_boundary_pressure)
    minimum_pressure = minimum(solution.pressure_pa)
    maximum_pressure = maximum(solution.pressure_pa)
    discrete_maximum_principle_valid =
        minimum_pressure >= minimum_boundary_pressure - pressure_tolerance &&
        maximum_pressure <= maximum_boundary_pressure + pressure_tolerance
    boundary_pressure_exact = all(position ->
        solution.pressure_pa[Int(system.boundary_node[position])] ==
            system.boundary_pressure_pa[position],
        eachindex(system.boundary_node))
    direction_valid = aortic_inflow_m3_s > 0.0 &&
        right_atrial_outflow_m3_s > 0.0
    valid = solution.converged && boundary_pressure_exact &&
        direction_valid && discrete_maximum_principle_valid &&
        isfinite(energy_dissipation_w) && energy_dissipation_w > 0.0 &&
        relative_mass_residual <= maximum_relative_mass_residual &&
        relative_node_residual <= maximum_relative_node_residual
    return (
        valid=valid,
        converged=solution.converged,
        backend=solution.backend,
        iterations=solution.iterations,
        solver_relative_residual=solution.relative_residual,
        total_inflow_m3_s=total_inflow_m3_s,
        total_outflow_m3_s=total_outflow_m3_s,
        aortic_inflow_m3_s=aortic_inflow_m3_s,
        right_atrial_outflow_m3_s=right_atrial_outflow_m3_s,
        relative_mass_residual=relative_mass_residual,
        maximum_node_residual_m3_s=maximum_node_residual_m3_s,
        l2_node_residual_m3_s=l2_node_residual_m3_s,
        relative_node_residual=relative_node_residual,
        energy_dissipation_w=energy_dissipation_w,
        minimum_pressure_pa=minimum_pressure,
        maximum_pressure_pa=maximum_pressure,
        boundary_pressure_exact=boundary_pressure_exact,
        direction_valid=direction_valid,
        discrete_maximum_principle_valid=
            discrete_maximum_principle_valid,
    )
end

"""
    audit_coupled_perfusion_field(system, solution; ...)

Audit local arterial-to-venous exchange independently of the iterative solver.
The exact population mean and extrema are retained; quantiles use a declared,
deterministic uniform reservoir so a multi-million-cell production graph does
not need another full-size field allocation. A valid steady solution must have
no materially reversed local capillary exchange and its summed exchange must
agree with both boundary flows within the declared tolerance.
"""
function audit_coupled_perfusion_field(
        system::CoupledPerfusionSystem,
        solution::CoupledPerfusionSolution;
        maximum_quantile_sample_count::Int=250_000,
        sample_seed::Int=20260728,
        maximum_relative_flow_residual::Float64=1.0e-7,
        reverse_flow_relative_tolerance::Float64=1.0e-8)
    maximum_quantile_sample_count >= 1 || error(
        "perfusion-field quantile sample count must be positive")
    0.0 <= maximum_relative_flow_residual < 1.0 || error(
        "perfusion-field flow tolerance must lie in [0, 1)")
    0.0 <= reverse_flow_relative_tolerance < 1.0 || error(
        "perfusion-field reverse-flow tolerance must lie in [0, 1)")
    length(solution.pressure_pa) == system.node_count || error(
        "perfusion-field solution has the wrong node count")
    solution_audit = audit_coupled_perfusion_solution(
        system, solution;
        maximum_relative_mass_residual=maximum_relative_flow_residual,
        maximum_relative_node_residual=maximum_relative_flow_residual)
    graph = system.graph
    cell_count = system.cell_count
    tissue_mass_per_cell_g = graph.parameters.myocardial_density_g_per_cm3 *
        graph.cell_volume_cm3
    tissue_mass_per_cell_g > 0.0 || error(
        "perfusion-field tissue mass is nonphysical")
    reference_cell_flow_m3_s =
        graph.parameters.resting_perfusion_ml_min_g *
        tissue_mass_per_cell_g * 1.0e-6 / 60.0
    reverse_tolerance_m3_s = reverse_flow_relative_tolerance *
        reference_cell_flow_m3_s
    reservoir = _MetricReservoir(
        Val(2), maximum_quantile_sample_count, sample_seed)
    total_exchange_flow_m3_s = 0.0
    reversed_cell_count = 0
    materially_reversed_cell_count = 0
    minimum_exchange_flow_m3_s = Inf
    maximum_exchange_flow_m3_s = -Inf
    @inbounds for cell in 1:cell_count
        arterial_pressure = solution.pressure_pa[
            _arterial_cell_node(system, cell)]
        venous_pressure = solution.pressure_pa[
            _venous_cell_node(system, cell)]
        pressure_drop_pa = arterial_pressure - venous_pressure
        exchange_flow_m3_s = graph.exchange_conductance_m3_pa_s *
            pressure_drop_pa
        isfinite(exchange_flow_m3_s) || error(
            "perfusion field contains nonfinite local exchange")
        exchange_flow_m3_s < 0.0 && (reversed_cell_count += 1)
        exchange_flow_m3_s < -reverse_tolerance_m3_s &&
            (materially_reversed_cell_count += 1)
        minimum_exchange_flow_m3_s = min(
            minimum_exchange_flow_m3_s, exchange_flow_m3_s)
        maximum_exchange_flow_m3_s = max(
            maximum_exchange_flow_m3_s, exchange_flow_m3_s)
        total_exchange_flow_m3_s += exchange_flow_m3_s
        perfusion_ml_min_g = exchange_flow_m3_s * 60.0e6 /
            tissue_mass_per_cell_g
        _metric_reservoir_push!(reservoir, SVector(
            perfusion_ml_min_g, pressure_drop_pa / _MMHG_TO_PA))
    end
    flow_scale = max(
        abs(total_exchange_flow_m3_s),
        abs(solution_audit.aortic_inflow_m3_s),
        abs(solution_audit.right_atrial_outflow_m3_s), eps(Float64))
    arterial_exchange_residual = abs(
        solution_audit.aortic_inflow_m3_s -
        total_exchange_flow_m3_s) / flow_scale
    venous_exchange_residual = abs(
        solution_audit.right_atrial_outflow_m3_s -
        total_exchange_flow_m3_s) / flow_scale
    maximum_exchange_residual = max(
        arterial_exchange_residual, venous_exchange_residual)
    perfusion_summary = _metric_reservoir_summary(reservoir, 1)
    pressure_drop_summary = _metric_reservoir_summary(reservoir, 2)
    reference_relative_error = abs(
        perfusion_summary.mean -
        graph.parameters.resting_perfusion_ml_min_g) /
        graph.parameters.resting_perfusion_ml_min_g
    valid = solution_audit.valid && materially_reversed_cell_count == 0 &&
        maximum_exchange_residual <= maximum_relative_flow_residual &&
        total_exchange_flow_m3_s > 0.0
    return (
        valid=valid,
        cell_count=cell_count,
        total_exchange_flow_m3_s=total_exchange_flow_m3_s,
        total_exchange_flow_ml_min=total_exchange_flow_m3_s * 60.0e6,
        arterial_exchange_relative_residual=arterial_exchange_residual,
        venous_exchange_relative_residual=venous_exchange_residual,
        maximum_exchange_relative_residual=maximum_exchange_residual,
        reversed_cell_count=reversed_cell_count,
        materially_reversed_cell_count=materially_reversed_cell_count,
        reverse_flow_tolerance_m3_s=reverse_tolerance_m3_s,
        minimum_exchange_flow_m3_s=minimum_exchange_flow_m3_s,
        maximum_exchange_flow_m3_s=maximum_exchange_flow_m3_s,
        perfusion_ml_min_g=perfusion_summary,
        arterial_venous_pressure_drop_mmhg=pressure_drop_summary,
        declared_reference_perfusion_ml_min_g=
            graph.parameters.resting_perfusion_ml_min_g,
        reference_perfusion_relative_error=reference_relative_error,
        quantile_method=:uniform_reservoir_algorithm_r,
        solution_audit=solution_audit,
    )
end
