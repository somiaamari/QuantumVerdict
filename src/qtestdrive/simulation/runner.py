from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (
    NoiseModel,
    ReadoutError,
    depolarizing_error,
    thermal_relaxation_error,
)
from scipy.stats import t as student_t

from qtestdrive.hardware.backends import Hardware, fake_backend_snapshot
from qtestdrive.metrics.circuit_metrics import circuit_metrics, gate_calibration
from qtestdrive.problems.maxcut import MaxCut
from qtestdrive.transpile.runner import transpile_for_hardware


@dataclass(frozen=True)
class CompactCircuit:
    circuit: QuantumCircuit
    physical_qubits: tuple[int, ...]
    physical_to_active: dict[int, int]
    classical_to_active_qubit: dict[int, int]


def compact_transpiled_circuit(
    circuit: QuantumCircuit,
) -> CompactCircuit:
    physical_indices = sorted(
        {
            circuit.find_bit(qubit).index
            for instruction in circuit.data
            for qubit in instruction.qubits
        }
    )
    if not physical_indices:
        raise ValueError("transpiled circuit has no active qubits")
    physical_to_active = {
        physical: active for active, physical in enumerate(physical_indices)
    }
    compact = QuantumCircuit(len(physical_indices), circuit.num_clbits)
    classical_to_active: dict[int, int] = {}
    for instruction in circuit.data:
        original_qargs = tuple(
            circuit.find_bit(qubit).index for qubit in instruction.qubits
        )
        active_qargs = tuple(physical_to_active[index] for index in original_qargs)
        cargs = tuple(
            compact.clbits[circuit.find_bit(clbit).index]
            for clbit in instruction.clbits
        )
        if instruction.operation.name == "measure" and cargs:
            classical_to_active[circuit.find_bit(instruction.clbits[0]).index] = (
                active_qargs[0]
            )
        compact.append(instruction.operation, active_qargs, cargs)
    return CompactCircuit(
        compact,
        tuple(physical_indices),
        physical_to_active,
        classical_to_active,
    )


def build_noise_model(
    circuit: QuantumCircuit,
    hardware: Hardware,
    physical_to_active: dict[int, int] | None = None,
    noise_scale: float = 1.0,
    active_to_physical: tuple[int, ...] | None = None,
) -> tuple[NoiseModel, dict[str, Any]]:
    if noise_scale < 0:
        raise ValueError("noise_scale must be non-negative")
    mapping = physical_to_active or {
        index: index for index in range(circuit.num_qubits)
    }
    noise_model = NoiseModel()
    added_gate_errors: set[tuple[str, tuple[int, ...]]] = set()
    readout_qubits: set[int] = set()
    thermal_gate_count = 0
    uncalibrated: set[str] = set()
    backend_properties = (
        fake_backend_snapshot(hardware.name)[1]
        if hardware.backend is not None
        else None
    )

    for instruction in circuit.data:
        gate = instruction.operation.name
        circuit_qargs = tuple(
            circuit.find_bit(qubit).index for qubit in instruction.qubits
        )
        if active_to_physical is not None:
            active_qargs = circuit_qargs
            physical_qargs = tuple(active_to_physical[index] for index in circuit_qargs)
        else:
            physical_qargs = circuit_qargs
            active_qargs = tuple(mapping[index] for index in physical_qargs)
        if gate == "measure":
            physical = physical_qargs[0]
            calibration = gate_calibration(hardware, gate, physical_qargs)
            p01 = calibration.readout_0_to_1
            p10 = calibration.readout_1_to_0
            if p01 is None or p10 is None:
                uncalibrated.add("measure")
                continue
            p01 = min(1.0, p01 * noise_scale)
            p10 = min(1.0, p10 * noise_scale)
            if p01 or p10:
                noise_model.add_readout_error(
                    ReadoutError([[1.0 - p01, p01], [p10, 1.0 - p10]]),
                    [active_qargs[0]],
                )
            readout_qubits.add(physical)
            continue
        if gate in {"barrier", "delay", "snapshot"} or not physical_qargs:
            continue

        calibration = gate_calibration(hardware, gate, physical_qargs)
        if calibration.error is None or calibration.duration_ns is None:
            uncalibrated.add(gate)
        gate_key = (gate, physical_qargs)
        if gate_key in added_gate_errors:
            continue
        added_gate_errors.add(gate_key)
        error = None
        if calibration.error is not None and calibration.error > 0 and noise_scale:
            error = depolarizing_error(
                min(calibration.error * noise_scale, 0.99),
                len(physical_qargs),
            )

        thermal = None
        if backend_properties is not None and calibration.duration_ns and noise_scale:
            single_qubit_errors = []
            for physical in physical_qargs:
                t1 = backend_properties.t1(physical)
                t2 = backend_properties.t2(physical)
                if t1 is None or t2 is None or t1 <= 0 or t2 <= 0:
                    single_qubit_errors = []
                    break
                if t2 > 2.0 * t1:
                    single_qubit_errors = []
                    break
                single_qubit_errors.append(
                    thermal_relaxation_error(
                        t1,
                        t2,
                        calibration.duration_ns * noise_scale * 1e-9,
                    )
                )
            if single_qubit_errors:
                thermal = single_qubit_errors[0]
                for component in single_qubit_errors[1:]:
                    thermal = component.tensor(thermal)
                thermal_gate_count += 1
        if error is not None and thermal is not None:
            error = error.compose(thermal)
        elif error is None:
            error = thermal
        if error is not None:
            noise_model.add_quantum_error(error, gate, list(active_qargs))

    for physical in readout_qubits:
        gate_key = ("x", (physical,))
        if gate_key in added_gate_errors:
            continue
        calibration = gate_calibration(hardware, "x", (physical,))
        active = mapping[physical] if active_to_physical is None else (
            active_to_physical.index(physical)
        )
        if calibration.error is None:
            uncalibrated.add("x")
            continue
        if calibration.error > 0 and noise_scale:
            error = depolarizing_error(
                min(calibration.error * noise_scale, 0.99),
                1,
            )
            if (
                hardware.backend is not None
                and calibration.t1_ns
                and calibration.t2_ns
                and calibration.duration_ns
                and calibration.t2_ns <= 2 * calibration.t1_ns
            ):
                thermal = thermal_relaxation_error(
                    calibration.t1_ns * 1e-9,
                    calibration.t2_ns * 1e-9,
                    calibration.duration_ns * noise_scale * 1e-9,
                )
                error = error.compose(thermal)
                thermal_gate_count += 1
            noise_model.add_quantum_error(error, "x", [active])
        added_gate_errors.add(gate_key)

    metadata = {
        "noise_source": (
            "synthetic YAML assumptions"
            if hardware.kind == "synthetic"
            else "local fake-backend snapshot calibration"
        ),
        "noise_scale": noise_scale,
        "readout_qubits_with_calibration": len(readout_qubits),
        "gate_error_channels": len(added_gate_errors),
        "thermal_relaxation_gate_channels": thermal_gate_count,
        "uncalibrated_instructions": sorted(uncalibrated),
        "thermal_relaxation_included": thermal_gate_count > 0,
    }
    return noise_model, metadata


def run_noisy_counts(
    circuit: QuantumCircuit,
    hardware: Hardware,
    shots: int,
    seed: int,
    noise_scale: float = 1.0,
    active_to_physical: tuple[int, ...] | None = None,
) -> tuple[dict[str, int], dict[str, Any]]:
    if active_to_physical is None:
        compact = compact_transpiled_circuit(circuit)
        noise_model, metadata = build_noise_model(
            circuit,
            hardware,
            compact.physical_to_active,
            noise_scale,
        )
    else:
        compact = CompactCircuit(
            circuit,
            active_to_physical,
            {physical: active for active, physical in enumerate(active_to_physical)},
            {},
        )
        noise_model, metadata = build_noise_model(
            circuit,
            hardware,
            noise_scale=noise_scale,
            active_to_physical=active_to_physical,
        )
    if metadata["uncalibrated_instructions"]:
        raise ValueError(
            "noise simulation has uncalibrated instructions: "
            + ", ".join(metadata["uncalibrated_instructions"])
        )
    simulator = AerSimulator(
        noise_model=noise_model,
        method="statevector",
        max_parallel_threads=1,
    )
    result = simulator.run(
        compact.circuit,
        shots=shots,
        seed_simulator=seed,
    ).result()
    metadata["simulator_method"] = "statevector"
    return result.get_counts(), metadata


def _decode_counts(counts: dict[str, int], nodes: int) -> tuple[np.ndarray, np.ndarray]:
    states = np.zeros(1 << nodes, dtype=np.int64)
    for key, count in counts.items():
        compact_key = key.replace(" ", "")
        if len(compact_key) != nodes:
            raise ValueError(
                f"expected {nodes} classical bits in count key {key!r}"
            )
        bitstring = compact_key[::-1]
        index = sum(int(bit) << node for node, bit in enumerate(bitstring))
        states[index] += count
    return np.arange(1 << nodes, dtype=np.uint32), states


def _cut_values(indices: np.ndarray, problem: MaxCut) -> np.ndarray:
    values = np.zeros(indices.size, dtype=np.float64)
    for u, v in problem.graph_data.edges():
        values += ((indices >> u) ^ (indices >> v)) & 1
    return values


def _compact_circuit_duration_ns(
    circuit: QuantumCircuit,
    hardware: Hardware,
    active_to_physical: tuple[int, ...],
) -> float | None:
    qubit_available = [0.0] * circuit.num_qubits
    for instruction in circuit.data:
        name = instruction.operation.name
        active_qargs = tuple(
            circuit.find_bit(qubit).index for qubit in instruction.qubits
        )
        if name == "barrier":
            barrier_time = max(
                (qubit_available[qubit] for qubit in active_qargs),
                default=0.0,
            )
            for qubit in active_qargs:
                qubit_available[qubit] = barrier_time
            continue
        if name in {"delay", "snapshot"}:
            return None
        physical_qargs = tuple(active_to_physical[q] for q in active_qargs)
        duration = gate_calibration(hardware, name, physical_qargs).duration_ns
        if duration is None:
            return None
        start = max(
            (qubit_available[qubit] for qubit in active_qargs),
            default=0.0,
        )
        finish = start + duration
        for qubit in active_qargs:
            qubit_available[qubit] = finish
    return max(qubit_available, default=0.0)


def _distribution_metrics(
    probabilities: np.ndarray,
    costs: np.ndarray,
    optimum: float,
    sampled: bool = False,
) -> dict[str, float]:
    result = {
        "expected_cut": float(np.dot(probabilities, costs)),
        "approximation_ratio": (
            float(np.dot(probabilities, costs) / optimum) if optimum else 1.0
        ),
        "optimal_sampling_probability": float(
            probabilities[costs == optimum].sum()
        ),
    }
    if sampled:
        occupied = probabilities > 0
        result["best_sampled_cut"] = float(costs[occupied].max(initial=0))
    return result


def _confidence_interval(values: list[float]) -> list[float | None]:
    if len(values) < 2:
        return [None, None]
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    sem = float(array.std(ddof=1) / np.sqrt(array.size))
    radius = float(student_t.ppf(0.975, array.size - 1) * sem)
    return [mean - radius, mean + radius]


def _summarize_replicates(replicates: list[dict[str, float]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for field in (
        "expected_cut",
        "approximation_ratio",
        "optimal_sampling_probability",
    ):
        values = [item[field] for item in replicates]
        metrics[field] = float(np.mean(values))
        metrics[field + "_confidence_95"] = _confidence_interval(values)
    if all("best_sampled_cut" in item for item in replicates):
        best_values = [item["best_sampled_cut"] for item in replicates]
        metrics["best_sampled_cut_median"] = float(np.median(best_values))
        metrics["best_sampled_cut_min"] = float(min(best_values))
        metrics["best_sampled_cut_max"] = float(max(best_values))
    metrics["per_seed"] = replicates
    return metrics


def _calibration_circuits(
    compact: CompactCircuit,
) -> tuple[list[QuantumCircuit], list[tuple[int, int]]]:
    circuits: list[QuantumCircuit] = []
    labels: list[tuple[int, int]] = []
    for classical, active_qubit in sorted(compact.classical_to_active_qubit.items()):
        for prepared in (0, 1):
            circuit = QuantumCircuit(compact.circuit.num_qubits, 1)
            if prepared:
                circuit.x(active_qubit)
            circuit.measure(active_qubit, 0)
            circuits.append(circuit)
            labels.append((classical, prepared))
    return circuits, labels


def _estimate_readout_matrices(
    hardware: Hardware,
    compact: CompactCircuit,
    noise_model: NoiseModel,
    calibration_shots: int,
    seed: int,
) -> tuple[dict[int, np.ndarray], int, float, float | None]:
    started = time.perf_counter()
    calibration_circuits, labels = _calibration_circuits(compact)
    if not calibration_circuits:
        return {}, 0, time.perf_counter() - started, 0.0
    estimated_duration = 0.0
    for active_qubit in compact.classical_to_active_qubit.values():
        physical_qubit = compact.physical_qubits[active_qubit]
        measure_duration = gate_calibration(
            hardware,
            "measure",
            (physical_qubit,),
        ).duration_ns
        x_duration = gate_calibration(hardware, "x", (physical_qubit,)).duration_ns
        if measure_duration is None or x_duration is None:
            estimated_duration = None
            break
        estimated_duration += (2 * measure_duration + x_duration) * calibration_shots
    simulator = AerSimulator(
        noise_model=noise_model,
        method="statevector",
        max_parallel_threads=1,
    )
    result = simulator.run(
        calibration_circuits,
        shots=calibration_shots,
        seed_simulator=seed,
    ).result()
    counts_by_classical: dict[int, dict[int, dict[int, int]]] = {}
    for index, (classical, prepared) in enumerate(labels):
        counts = result.get_counts(index)
        zero_count = counts.get("0", 0)
        one_count = counts.get("1", 0)
        total = zero_count + one_count
        counts_by_classical.setdefault(classical, {})[prepared] = {
            0: zero_count,
            1: one_count,
            -1: total,
        }
    matrices = {}
    for classical, preparations in counts_by_classical.items():
        rows = []
        for prepared in (0, 1):
            data = preparations[prepared]
            total = data[-1]
            rows.append([data[0] / total, data[1] / total])
        matrices[classical] = np.asarray(rows, dtype=np.float64)
    shots_used = len(calibration_circuits) * calibration_shots
    return matrices, shots_used, time.perf_counter() - started, estimated_duration


def mitigate_distribution_readout(
    observed_probabilities: np.ndarray,
    assignment_matrices: dict[int, np.ndarray],
) -> np.ndarray:
    corrected = np.asarray(observed_probabilities, dtype=np.float64).copy()
    nodes = int(np.log2(corrected.size))
    indices = np.arange(corrected.size, dtype=np.uint32)
    for classical, assignment in assignment_matrices.items():
        observed_given_true = assignment.T
        inverse = np.linalg.pinv(observed_given_true)
        zero = indices[(indices & (1 << classical)) == 0]
        one = zero | (1 << classical)
        observed_zero = corrected[zero].copy()
        observed_one = corrected[one].copy()
        corrected[zero] = (
            inverse[0, 0] * observed_zero + inverse[0, 1] * observed_one
        )
        corrected[one] = (
            inverse[1, 0] * observed_zero + inverse[1, 1] * observed_one
        )
    if nodes == 0:
        raise ValueError("distribution must contain at least one qubit")
    return corrected


def fold_two_qubit_gates(circuit: QuantumCircuit, factor: int) -> QuantumCircuit:
    if factor < 1 or factor % 2 == 0:
        raise ValueError("fold factor must be a positive odd integer")
    folded = QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
    repeats = (factor - 1) // 2
    for instruction in circuit.data:
        operation = instruction.operation
        qargs = tuple(
            folded.qubits[circuit.find_bit(qubit).index]
            for qubit in instruction.qubits
        )
        cargs = tuple(
            folded.clbits[circuit.find_bit(clbit).index]
            for clbit in instruction.clbits
        )
        if operation.num_qubits == 2 and operation.name not in {
            "barrier",
            "measure",
        }:
            for _ in range(repeats):
                folded.append(operation, qargs, ())
                folded.append(operation.inverse(), qargs, ())
        folded.append(operation, qargs, cargs)
    return folded


def _append_pauli(
    circuit: QuantumCircuit,
    label: str,
    qubit,
    native_x: str,
) -> None:
    if label == "I":
        return
    if label == "Z":
        circuit.rz(np.pi, qubit)
        return
    if label == "X":
        if native_x == "sx":
            circuit.sx(qubit)
            circuit.sx(qubit)
        else:
            circuit.x(qubit)
        return
    if label == "Y":
        if native_x == "sx":
            circuit.sx(qubit)
            circuit.sx(qubit)
        else:
            circuit.x(qubit)
        circuit.rz(np.pi, qubit)
        return
    raise ValueError(f"unknown Pauli label: {label}")


def pauli_twirled_circuit(
    circuit: QuantumCircuit,
    hardware: Hardware,
    seed: int,
) -> QuantumCircuit:
    rng = np.random.default_rng(seed)
    labels = ("I", "X", "Y", "Z")
    matrices = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.asarray([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.asarray([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.asarray([[1, 0], [0, -1]], dtype=np.complex128),
    }
    native_x = "sx" if hardware.kind == "synthetic" else "x"
    twirled = QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
    for instruction in circuit.data:
        operation = instruction.operation
        qargs = tuple(
            twirled.qubits[circuit.find_bit(qubit).index]
            for qubit in instruction.qubits
        )
        cargs = tuple(
            twirled.clbits[circuit.find_bit(clbit).index]
            for clbit in instruction.clbits
        )
        if operation.num_qubits != 2 or operation.name in {"barrier", "measure"}:
            twirled.append(operation, qargs, cargs)
            continue
        unitary = Operator(operation).data
        input_labels = tuple(rng.choice(labels, size=2))
        input_pauli = np.kron(
            matrices[input_labels[1]],
            matrices[input_labels[0]],
        )
        target = unitary @ input_pauli.conj().T @ unitary.conj().T
        output_labels = None
        for candidate in itertools.product(labels, repeat=2):
            output_pauli = np.kron(matrices[candidate[1]], matrices[candidate[0]])
            phase = np.trace(output_pauli.conj().T @ target) / 4.0
            if abs(abs(phase) - 1.0) < 1e-8 and np.allclose(
                target,
                phase * output_pauli,
                atol=1e-8,
            ):
                output_labels = candidate
                break
        if output_labels is None:
            raise ValueError(
                f"gate {operation.name!r} is not Clifford and cannot be Pauli-twirled"
            )
        for label, qubit in zip(input_labels, qargs, strict=True):
            _append_pauli(twirled, label, qubit, native_x)
        twirled.append(operation, qargs, ())
        for label, qubit in zip(output_labels, qargs, strict=True):
            _append_pauli(twirled, label, qubit, native_x)
    return twirled


def simulate_hardware_fit(
    problem: MaxCut,
    hardware: Hardware,
    seeds: list[int],
    shots: int = 1024,
    max_active_qubits: int = 20,
    calibration_shots: int = 128,
    noise_scale: float = 1.0,
    transpiler_seed: int = 11,
) -> dict[str, Any]:
    if shots <= 0 or calibration_shots <= 0:
        raise ValueError("shot counts must be positive")
    if not seeds:
        raise ValueError("at least one simulation seed is required")
    if problem.angles is None:
        raise ValueError("problem angles must be optimized before simulation")
    logical = problem.logical_circuit()
    transpile_started = time.perf_counter()
    transpiled_result = transpile_for_hardware(
        logical, hardware, transpiler_seed
    )
    transpilation_runtime = time.perf_counter() - transpile_started
    compact = compact_transpiled_circuit(transpiled_result.circuit)
    nodes = problem.graph_data.number_of_nodes()
    active_count = len(compact.physical_qubits)
    result: dict[str, Any] = {
        "hardware": hardware.name,
        "hardware_kind": hardware.kind,
        "status": "not_simulated",
        "active_physical_qubit_count": active_count,
        "active_physical_qubit_indices": list(compact.physical_qubits),
        "max_active_physical_qubits": max_active_qubits,
        "maximum_simulatable_node_count": 20,
        "largest_simulated_node_count": None,
        "shots_per_seed": shots,
        "simulation_seeds": seeds,
        "transpilation_runtime_seconds": transpilation_runtime,
        "transpilation_runtime_type": "measured_software",
    }
    if active_count > max_active_qubits:
        result["reason"] = (
            f"{active_count} active physical qubits exceed the configured "
            f"simulation cap of {max_active_qubits}; no simulator state was created"
        )
        return result
    if len(compact.classical_to_active_qubit) != nodes:
        result["reason"] = (
            "the transpiled circuit does not contain one measurement per logical node"
        )
        return result

    indices = np.arange(1 << nodes, dtype=np.uint32)
    costs = _cut_values(indices, problem)
    optimum, _ = problem.brute_force()
    ideal_circuit = logical.copy()
    ideal_circuit.remove_final_measurements(inplace=True)
    from qiskit.quantum_info import Statevector

    ideal_probabilities = Statevector.from_instruction(ideal_circuit).probabilities()
    ideal_exact = _distribution_metrics(ideal_probabilities, costs, optimum)
    ideal_replicates = []
    for seed in seeds:
        sampled = np.random.default_rng(seed).multinomial(shots, ideal_probabilities)
        ideal_replicates.append(
            _distribution_metrics(sampled / shots, costs, optimum, sampled=True)
        )

    model, noise_metadata = build_noise_model(
        transpiled_result.circuit,
        hardware,
        compact.physical_to_active,
        noise_scale,
    )
    circuit_metrics_result = circuit_metrics(
        transpiled_result.circuit,
        hardware,
        all_to_all_two_qubit_count=0,
    )
    noisy_counts_by_seed: list[dict[str, int]] = []
    noisy_replicates = []
    simulation_runtime = 0.0
    for seed in seeds:
        started = time.perf_counter()
        counts, per_run_metadata = run_noisy_counts(
            compact.circuit,
            hardware,
            shots,
            seed,
            noise_scale,
            active_to_physical=compact.physical_qubits,
        )
        simulation_runtime += time.perf_counter() - started
        noisy_counts_by_seed.append(counts)
        _, state_counts = _decode_counts(counts, nodes)
        noisy_replicates.append(
            _distribution_metrics(state_counts / shots, costs, optimum, sampled=True)
        )

    (
        calibration_matrices,
        calibration_shots_used,
        calibration_runtime,
        estimated_calibration_duration_ns,
    ) = (
        _estimate_readout_matrices(
            hardware,
            compact,
            model,
            calibration_shots,
            seeds[0],
        )
    )
    mitigated_replicates = []
    mitigation_processing_runtime = 0.0
    zne_replicates = []
    twirled_replicates = []
    zne_runtime = 0.0
    zne_extra_shots = 0
    twirling_runtime = 0.0
    twirling_extra_shots = 0
    twirling_repetitions = 3
    twirling_duration_total = 0.0
    twirling_duration_known = True
    folded = fold_two_qubit_gates(compact.circuit, 3)
    folded_duration_ns = _compact_circuit_duration_ns(
        folded,
        hardware,
        compact.physical_qubits,
    )
    for seed, counts in zip(seeds, noisy_counts_by_seed, strict=True):
        _, state_counts = _decode_counts(counts, nodes)
        observed = state_counts / shots
        mitigation_started = time.perf_counter()
        corrected = mitigate_distribution_readout(observed, calibration_matrices)
        mitigation_processing_runtime += time.perf_counter() - mitigation_started
        mitigated_replicates.append(
            _distribution_metrics(corrected, costs, optimum)
        )
        started = time.perf_counter()
        folded_counts, _ = run_noisy_counts(
            folded,
            hardware,
            shots,
            seed,
            noise_scale,
            active_to_physical=compact.physical_qubits,
        )
        zne_runtime += time.perf_counter() - started
        zne_extra_shots += shots
        _, folded_state_counts = _decode_counts(folded_counts, nodes)
        folded_metrics = _distribution_metrics(
            folded_state_counts / shots,
            costs,
            optimum,
            sampled=True,
        )
        base_metrics = noisy_replicates[len(zne_replicates)]
        zne_replicates.append(
            {
                field: 1.5 * base_metrics[field] - 0.5 * folded_metrics[field]
                for field in (
                    "expected_cut",
                    "approximation_ratio",
                    "optimal_sampling_probability",
                )
            }
        )
        twirled_counts: dict[str, int] = {}
        started = time.perf_counter()
        for repetition in range(twirling_repetitions):
            twirled = pauli_twirled_circuit(
                compact.circuit,
                hardware,
                seed * 1009 + repetition,
            )
            twirled_duration_ns = _compact_circuit_duration_ns(
                twirled,
                hardware,
                compact.physical_qubits,
            )
            if twirled_duration_ns is None:
                twirling_duration_known = False
            else:
                twirling_duration_total += twirled_duration_ns
            sample_counts, _ = run_noisy_counts(
                twirled,
                hardware,
                shots,
                seed * 1009 + repetition,
                noise_scale,
                active_to_physical=compact.physical_qubits,
            )
            for bitstring, count in sample_counts.items():
                twirled_counts[bitstring] = twirled_counts.get(bitstring, 0) + count
            twirling_extra_shots += shots
        twirling_runtime += time.perf_counter() - started
        _, twirled_state_counts = _decode_counts(
            twirled_counts,
            nodes,
        )
        twirled_replicates.append(
            _distribution_metrics(
                twirled_state_counts / (shots * twirling_repetitions),
                costs,
                optimum,
                sampled=True,
            )
        )

    result.update(
        {
            "status": "simulated",
            "largest_simulated_node_count": nodes,
            "optimal_cut": optimum,
            "ideal_exact": ideal_exact,
            "ideal": _summarize_replicates(ideal_replicates),
            "noisy": _summarize_replicates(noisy_replicates),
            "readout_mitigated": {
                **_summarize_replicates(mitigated_replicates),
                "extra_qaoa_shots": 0,
                "calibration_shots": calibration_shots_used,
                "runtime_seconds": calibration_runtime + mitigation_processing_runtime,
                "calibration_runtime_seconds": calibration_runtime,
                "estimated_calibration_duration_ns": estimated_calibration_duration_ns,
                "correction_runtime_seconds": mitigation_processing_runtime,
                "calibration_method": "local 0/1 assignment circuits on measured qubits",
            },
            "zero_noise_extrapolation": {
                **_summarize_replicates(zne_replicates),
                "fold_factors": [1, 3],
                "extrapolation": "linear Richardson to noise scale zero",
                "extra_shots": zne_extra_shots,
                "runtime_seconds": zne_runtime,
                "estimated_folded_circuit_duration_ns": folded_duration_ns,
            },
            "pauli_twirling": {
                **_summarize_replicates(twirled_replicates),
                "randomizations_per_seed": twirling_repetitions,
                "extra_shots": twirling_extra_shots,
                "runtime_seconds": twirling_runtime,
                "method_category": "noise_randomization_not_error_mitigation",
                "interpretation": (
                    "Pauli twirling randomizes Clifford two-qubit gate frames; "
                    "it does not by itself mitigate errors"
                ),
                "estimated_mean_circuit_duration_ns": (
                    twirling_duration_total
                    / (len(seeds) * twirling_repetitions)
                    if twirling_duration_known
                    else None
                ),
            },
            "simulation_runtime_seconds": simulation_runtime,
            "simulation_runtime_type": "measured_simulator_software",
            "simulation_method": "Aer statevector Monte Carlo sampling",
            "estimated_circuit_duration_ns": circuit_metrics_result.estimated_duration_ns,
            "circuit_metrics": circuit_metrics_result.as_dict(),
            "noise_model": noise_metadata,
            "calibration_qubits": {
                str(classical): active_qubit
                for classical, active_qubit in compact.classical_to_active_qubit.items()
            },
        }
    )
    return result
