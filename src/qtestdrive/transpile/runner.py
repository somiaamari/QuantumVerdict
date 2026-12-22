from dataclasses import dataclass

from qiskit import QuantumCircuit, transpile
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
            backend=hardware.backend,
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
    left = logical.copy()
    right = transpiled.copy()
    left.remove_final_measurements(inplace=True)
    right.remove_final_measurements(inplace=True)
    if left.num_qubits != right.num_qubits:
        return False
    try:
        return Operator(left).equiv(Operator(right))
    except Exception:
        return False
