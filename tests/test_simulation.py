import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

from qtestdrive.hardware.backends import fake_backend, synthetic_layout
from qtestdrive.problems.maxcut import MaxCut, generate_er_graph
from qtestdrive.simulation.runner import (
    _decode_counts,
    build_noise_model,
    compact_transpiled_circuit,
    mitigate_distribution_readout,
    pauli_twirled_circuit,
    run_noisy_counts,
    simulate_hardware_fit,
)
from qtestdrive.transpile.runner import transpile_for_hardware


def _small_transpiled_problem():
    problem = MaxCut(generate_er_graph(4, 17, 0.7), p=1, seed=17, generator="er")
    problem.optimize()
    hardware = synthetic_layout("synthetic_all_to_all", 4)
    circuit = transpile_for_hardware(problem.logical_circuit(), hardware, 11).circuit
    return problem, hardware, circuit


def test_compaction_and_count_decoding_preserve_node_mapping():
    circuit = QuantumCircuit(5, 2)
    circuit.x(1)
    circuit.measure(1, 1)
    circuit.measure(4, 0)
    compact = compact_transpiled_circuit(circuit)
    assert compact.physical_qubits == (1, 4)
    assert compact.classical_to_active_qubit == {1: 0, 0: 1}
    counts, _ = run_noisy_counts(
        circuit,
        synthetic_layout("synthetic_all_to_all", 5),
        shots=32,
        seed=2,
        noise_scale=0.0,
    )
    states, frequencies = _decode_counts(counts, nodes=2)
    assert states[frequencies.argmax()] == 2


def test_readout_mitigation_recovers_known_assignment_matrix():
    true_distribution = np.asarray([0.8, 0.2])
    assignment = np.asarray([[0.9, 0.1], [0.2, 0.8]])
    observed = assignment.T @ true_distribution
    corrected = mitigate_distribution_readout(observed, {0: assignment})
    assert corrected == pytest.approx(true_distribution)


def test_zero_noise_sampling_matches_ideal_distribution():
    problem, hardware, circuit = _small_transpiled_problem()
    counts, _ = run_noisy_counts(circuit, hardware, 8192, 104, noise_scale=0.0)
    _, observed_counts = _decode_counts(counts, 4)
    logical = problem.logical_circuit()
    logical.remove_final_measurements(inplace=True)
    expected = Statevector.from_instruction(logical).probabilities()
    assert observed_counts / 8192 == pytest.approx(expected, abs=0.025)


def test_zero_noise_fake_snapshot_matches_ideal_distribution():
    problem, _, _ = _small_transpiled_problem()
    hardware = fake_backend("fake_kolkata")
    circuit = transpile_for_hardware(problem.logical_circuit(), hardware, 11).circuit
    counts, _ = run_noisy_counts(circuit, hardware, 8192, 104, noise_scale=0.0)
    _, observed_counts = _decode_counts(counts, 4)
    logical = problem.logical_circuit()
    logical.remove_final_measurements(inplace=True)
    expected = Statevector.from_instruction(logical).probabilities()
    assert observed_counts / 8192 == pytest.approx(expected, abs=0.025)


def test_simulation_seed_reproducibility_and_confidence_intervals():
    problem, hardware, _ = _small_transpiled_problem()
    first = simulate_hardware_fit(
        problem,
        hardware,
        seeds=[12, 27],
        shots=32,
        calibration_shots=8,
    )
    second = simulate_hardware_fit(
        problem,
        hardware,
        seeds=[12, 27],
        shots=32,
        calibration_shots=8,
    )
    assert first["noisy"]["per_seed"] == second["noisy"]["per_seed"]
    assert first["noisy"]["expected_cut_confidence_95"] != [None, None]
    assert first["zero_noise_extrapolation"]["extra_shots"] == 64
    assert first["pauli_twirling"]["extra_shots"] == 192


def test_increased_synthetic_noise_degrades_cut_quality_on_average():
    problem, hardware, circuit = _small_transpiled_problem()
    idealish_means = []
    noisy_means = []
    states = np.arange(1 << 4, dtype=np.uint32)
    costs = np.zeros(1 << 4, dtype=np.float64)
    for u, v in problem.graph_data.edges():
        costs += ((states >> u) ^ (states >> v)) & 1
    for seed in (12, 27, 38):
        baseline, _ = run_noisy_counts(
            circuit, hardware, 4096, seed, noise_scale=0.5
        )
        perturbed, _ = run_noisy_counts(
            circuit, hardware, 4096, seed, noise_scale=5.0
        )
        _, baseline_counts = _decode_counts(baseline, 4)
        _, perturbed_counts = _decode_counts(perturbed, 4)
        idealish_means.append(float(np.dot(baseline_counts, costs) / 4096))
        noisy_means.append(float(np.dot(perturbed_counts, costs) / 4096))
    assert np.mean(noisy_means) < np.mean(idealish_means)


def test_pauli_twirling_preserves_clifford_circuit_unitary():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.cz(0, 1)
    hardware = synthetic_layout("synthetic_all_to_all", 2)
    twirled = pauli_twirled_circuit(circuit, hardware, seed=64)
    assert Operator(circuit).equiv(Operator(twirled))


def test_fake_noise_model_uses_snapshot_thermal_calibrations():
    hardware = fake_backend("fake_kolkata")
    circuit = QuantumCircuit(2, 2)
    circuit.sx(0)
    circuit.cx(0, 1)
    circuit.measure(0, 0)
    circuit.measure(1, 1)
    _, metadata = build_noise_model(circuit, hardware)
    assert metadata["thermal_relaxation_included"]
    assert metadata["thermal_relaxation_gate_channels"] > 0
    assert not metadata["uncalibrated_instructions"]
