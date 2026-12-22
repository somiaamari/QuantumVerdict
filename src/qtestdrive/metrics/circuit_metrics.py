from dataclasses import asdict, dataclass
from statistics import median

from qiskit import QuantumCircuit

from qtestdrive.hardware.backends import Hardware, synthetic_assumptions


@dataclass(frozen=True)
class CircuitMetrics:
    two_qubit_gate_count: int
    total_depth: int
    two_qubit_depth: int
    routing_overhead: float
    estimated_duration_ns: float
    estimated_success_probability: float

    def as_dict(self) -> dict[str, int | float]:
        return asdict(self)


def _count_instructions(circuit: QuantumCircuit) -> dict[str, int]:
    counts: dict[str, int] = {}
    for instruction in circuit.data:
        name = instruction.operation.name
        counts[name] = counts.get(name, 0) + 1
    return counts


def circuit_metrics(
    circuit: QuantumCircuit,
    hardware: Hardware,
    all_to_all_two_qubit_count: int,
) -> CircuitMetrics:
    counts = _count_instructions(circuit)
    two_qubit = sum(
        1
        for instruction in circuit.data
        if instruction.operation.num_qubits == 2
    )
    two_qubit_depth = circuit.depth(lambda instruction: instruction.operation.num_qubits == 2)
    if hardware.kind == "synthetic":
        assumptions = synthetic_assumptions()
        cx_error = float(assumptions["cx_error"])
        sx_error = float(assumptions["sx_error"])
        readout_error = float(assumptions["readout_error"])
        cx_duration = float(assumptions["cx_duration_ns"])
        sx_duration = float(assumptions["sx_duration_ns"])
        rz_duration = float(assumptions["rz_duration_ns"])
        readout_duration = float(assumptions["readout_duration_ns"])
    else:
        cx_error = 0.01
        sx_error = 0.0005
        readout_error = 0.02
        cx_duration = 300.0
        sx_duration = 35.0
        rz_duration = 0.0
        readout_duration = 1000.0

    cx_count = counts.get("cx", 0) + counts.get("ecr", 0) + counts.get("cz", 0)
    sx_count = counts.get("sx", 0) + counts.get("x", 0)
    rz_count = counts.get("rz", 0)
    readout_count = counts.get("measure", 0)
    duration = (
        cx_count * cx_duration
        + sx_count * sx_duration
        + rz_count * rz_duration
        + readout_count * readout_duration
    )
    success = (
        (1.0 - cx_error) ** cx_count
        * (1.0 - sx_error) ** sx_count
        * (1.0 - readout_error) ** readout_count
    )
    routing_overhead = (
        (two_qubit - all_to_all_two_qubit_count) / all_to_all_two_qubit_count
        if all_to_all_two_qubit_count
        else 0.0
    )
    return CircuitMetrics(
        two_qubit_gate_count=two_qubit,
        total_depth=circuit.depth(),
        two_qubit_depth=two_qubit_depth,
        routing_overhead=max(0.0, routing_overhead),
        estimated_duration_ns=float(duration),
        estimated_success_probability=float(max(0.0, min(1.0, success))),
    )


def summarize_metrics(results: list[tuple[int, CircuitMetrics]]) -> dict[str, int | float]:
    fields = (
        "two_qubit_gate_count",
        "total_depth",
        "two_qubit_depth",
        "routing_overhead",
        "estimated_duration_ns",
        "estimated_success_probability",
    )
    summary: dict[str, int | float] = {}
    for field in fields:
        values = [getattr(metrics, field) for _, metrics in results]
        summary[field + "_median"] = median(values)
        summary[field + "_min"] = min(values)
        summary[field + "_max"] = max(values)
    summary["seeds"] = [seed for seed, _ in results]
    return summary
