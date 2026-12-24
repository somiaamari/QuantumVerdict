from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator
from qiskit.transpiler import CouplingMap

from qtestdrive.hardware.backends import Hardware


@dataclass(frozen=True)
class TranspileResult:
    hardware: str
    seed: int
    circuit: QuantumCircuit


def transpile_for_hardware(
    circuit: QuantumCircuit,
    hardware: Hardware,
    seed: int,
    optimization_level: int = 1,
) -> TranspileResult:
    if hardware.backend is not None:
        transpiled = transpile(
            circuit,
            target=hardware.backend.target,
            seed_transpiler=seed,
            optimization_level=optimization_level,
        )
    else:
        transpiled = transpile(
            circuit,
            coupling_map=hardware.coupling,
            basis_gates=["sx", "rz", "cx"],
            seed_transpiler=seed,
            optimization_level=optimization_level,
        )
    return TranspileResult(hardware.name, seed, transpiled)


def circuit_respects_coupling(
    circuit: QuantumCircuit,
    coupling: CouplingMap,
) -> bool:
    directed = set(coupling.get_edges())
    undirected = directed | {(b, a) for a, b in directed}
    for instruction in circuit.data:
        operation = instruction.operation
        if operation.num_qubits == 2:
            qargs = tuple(circuit.find_bit(qubit).index for qubit in instruction.qubits)
            if qargs not in undirected:
                return False
    return True


def count_two_qubit_swaps(circuit: QuantumCircuit) -> int:
    return sum(
        1
        for instruction in circuit.data
        if instruction.operation.name == "swap"
    )


def circuits_equivalent(
    logical: QuantumCircuit,
    transpiled: QuantumCircuit,
) -> bool:
    if transpiled.layout is None and logical.num_qubits != transpiled.num_qubits:
        return False
    logical_unitary = _unitary_circuit(logical, tuple(range(logical.num_qubits)))
    if transpiled.layout is None:
        initial_layout = list(range(logical.num_qubits))
        final_layout = initial_layout
    else:
        initial_layout = transpiled.layout.initial_index_layout(filter_ancillas=True)
        final_layout = transpiled.layout.final_index_layout(filter_ancillas=True)
    if len(initial_layout) != logical.num_qubits or len(final_layout) != logical.num_qubits:
        return False
    active_physical = sorted(
        {
            *initial_layout,
            *final_layout,
            *(
                transpiled.find_bit(qubit).index
                for instruction in transpiled.data
                for qubit in instruction.qubits
            ),
        }
    )
    if len(active_physical) != logical.num_qubits:
        return False
    physical_to_compact = {
        physical: compact for compact, physical in enumerate(active_physical)
    }
    initial_compact = [physical_to_compact[physical] for physical in initial_layout]
    final_compact = [physical_to_compact[physical] for physical in final_layout]
    physical_unitary = _unitary_circuit(transpiled, tuple(active_physical))
    initial_basis = _basis_permutation(logical.num_qubits, initial_compact)
    final_basis = _basis_permutation(logical.num_qubits, final_compact)
    try:
        mapped_unitary = physical_unitary[np.ix_(final_basis, initial_basis)]
        return Operator(logical_unitary).equiv(Operator(mapped_unitary))
    except QiskitError:
        return False


def _unitary_circuit(
    circuit: QuantumCircuit,
    physical_qubits: tuple[int, ...],
) -> np.ndarray:
    if len(physical_qubits) > 12:
        raise ValueError("unitary equivalence is limited to at most 12 active qubits")
    physical_to_compact = {
        physical: compact for compact, physical in enumerate(physical_qubits)
    }
    unitary_circuit = QuantumCircuit(len(physical_qubits))
    unitary_circuit.global_phase = circuit.global_phase
    for instruction in circuit.data:
        if instruction.operation.name in {"measure", "barrier"}:
            continue
        if instruction.clbits:
            raise QiskitError("classical operations cannot be unitary-compared")
        qargs = tuple(
            unitary_circuit.qubits[
                physical_to_compact[circuit.find_bit(qubit).index]
            ]
            for qubit in instruction.qubits
        )
        unitary_circuit.append(instruction.operation, qargs)
    return Operator(unitary_circuit).data


def _basis_permutation(
    num_qubits: int,
    qubit_permutation: list[int],
) -> np.ndarray:
    indices = np.arange(1 << num_qubits, dtype=np.uint32)
    reordered = np.zeros_like(indices)
    for logical_qubit, physical_qubit in enumerate(qubit_permutation):
        reordered |= ((indices >> logical_qubit) & 1) << physical_qubit
    return reordered
