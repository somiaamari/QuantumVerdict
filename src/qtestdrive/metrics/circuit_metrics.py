from dataclasses import asdict, dataclass
from statistics import median

from qiskit import QuantumCircuit

from qtestdrive.hardware.backends import Hardware, fake_backend_snapshot, synthetic_assumptions


@dataclass(frozen=True)
class GateCalibration:
    error: float | None
    duration_ns: float | None
    t1_ns: float | None = None
    t2_ns: float | None = None
    readout_0_to_1: float | None = None
    readout_1_to_0: float | None = None


@dataclass(frozen=True)
class CircuitMetrics:
    two_qubit_gate_count: int
    total_depth: int
    two_qubit_depth: int
    routing_overhead: float
    estimated_duration_ns: float | None
    estimated_success_probability: float | None
    calibrated_gate_count: int
    uncalibrated_gates: tuple[str, ...]

    def as_dict(self) -> dict[str, int | float | None | tuple[str, ...]]:
        return asdict(self)


def gate_calibration(
    hardware: Hardware,
    gate: str,
    qargs: tuple[int, ...],
) -> GateCalibration:
    if hardware.kind == "synthetic":
        config = synthetic_assumptions()
        errors = config["gate_errors"]
        durations = config["gate_durations_ns"]
        error = errors.get(gate)
        duration = durations.get(gate)
        if gate == "rz":
            error = 0.0
            duration = 0.0
        readout_0_to_1 = (
            float(config["readout_0_to_1"]) if gate == "measure" else None
        )
        readout_1_to_0 = (
            float(config["readout_1_to_0"]) if gate == "measure" else None
        )
        return GateCalibration(
            float(error) if error is not None else None,
            float(duration) if duration is not None else None,
            readout_0_to_1=readout_0_to_1,
            readout_1_to_0=readout_1_to_0,
        )

    target, backend_properties = fake_backend_snapshot(hardware.name)
    try:
        properties = target[gate].get(qargs)
    except KeyError:
        properties = None
    if gate == "rz" and (properties is None or properties.error is None):
        return GateCalibration(0.0, 0.0)
    error = properties.error if properties is not None else None
    duration_ns = (
        properties.duration * 1e9
        if properties is not None and properties.duration is not None
        else None
    )
    t1_ns = t2_ns = readout_0_to_1 = readout_1_to_0 = None
    if len(qargs) == 1:
        qubit = qargs[0]
        t1 = backend_properties.t1(qubit)
        t2 = backend_properties.t2(qubit)
        t1_ns = t1 * 1e9 if t1 is not None else None
        t2_ns = t2 * 1e9 if t2 is not None else None
        if gate == "measure":
            readout_0_to_1 = _qubit_property_value(
                backend_properties, qubit, "prob_meas1_prep0"
            )
            readout_1_to_0 = _qubit_property_value(
                backend_properties, qubit, "prob_meas0_prep1"
            )
            if readout_0_to_1 is None or readout_1_to_0 is None:
                average = error
                readout_0_to_1 = readout_1_to_0 = average
    return GateCalibration(
        float(error) if error is not None else None,
        float(duration_ns) if duration_ns is not None else None,
        t1_ns,
        t2_ns,
        readout_0_to_1,
        readout_1_to_0,
    )


def _qubit_property_value(properties, qubit: int, name: str) -> float | None:
    try:
        value = properties.qubit_property(qubit, name)
    except (KeyError, TypeError):
        return None
    if value is None:
        return None
    if isinstance(value, tuple):
        value = value[0]
    return float(value) if value is not None else None


def circuit_metrics(
    circuit: QuantumCircuit,
    hardware: Hardware,
    all_to_all_two_qubit_count: int,
) -> CircuitMetrics:
    two_qubit = sum(
        instruction.operation.num_qubits == 2 for instruction in circuit.data
    )
    two_qubit_depth = circuit.depth(
        lambda instruction: instruction.operation.num_qubits == 2
    )
    qubit_available = [0.0] * circuit.num_qubits
    total_success = 1.0
    success_known = True
    duration_known = True
    calibrated_count = 0
    uncalibrated: set[str] = set()

    for instruction in circuit.data:
        operation = instruction.operation
        name = operation.name
        qargs = tuple(circuit.find_bit(qubit).index for qubit in instruction.qubits)
        if name == "barrier":
            barrier_time = max((qubit_available[q] for q in qargs), default=0.0)
            for qubit in qargs:
                qubit_available[qubit] = barrier_time
            continue
        if name in {"delay", "snapshot"}:
            uncalibrated.add(name)
            duration_known = False
            success_known = False
            continue
        calibration = gate_calibration(hardware, name, qargs)
        if calibration.error is None:
            success_known = False
            uncalibrated.add(name)
        else:
            calibrated_count += 1
            total_success *= 1.0 - calibration.error
        if calibration.duration_ns is None:
            duration_known = False
            uncalibrated.add(name)
            duration = 0.0
        else:
            duration = calibration.duration_ns
        measured_duration = duration
        start = max((qubit_available[q] for q in qargs), default=0.0)
        finish = start + measured_duration
        for qubit in qargs:
            qubit_available[qubit] = finish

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
        estimated_duration_ns=max(qubit_available) if duration_known else None,
        estimated_success_probability=(
            max(0.0, min(1.0, total_success)) if success_known else None
        ),
        calibrated_gate_count=calibrated_count,
        uncalibrated_gates=tuple(sorted(uncalibrated)),
    )


def summarize_metrics(results: list[tuple[int, CircuitMetrics]]) -> dict:
    fields = (
        "two_qubit_gate_count",
        "total_depth",
        "two_qubit_depth",
        "routing_overhead",
        "estimated_duration_ns",
        "estimated_success_probability",
    )
    summary = {}
    for field in fields:
        values = [getattr(metrics, field) for _, metrics in results]
        known = [value for value in values if value is not None]
        summary[field + "_median"] = median(known) if known else None
        summary[field + "_min"] = min(known) if known else None
        summary[field + "_max"] = max(known) if known else None
    summary["seeds"] = [seed for seed, _ in results]
    return summary
