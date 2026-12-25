import pytest
from qiskit import QuantumCircuit

from qtestdrive.fault_tolerant import (
    code_distance,
    estimate_resources,
    logical_resource_counts,
)


def test_resource_accounting_and_known_small_circuit():
    circuit = QuantumCircuit(1)
    circuit.t(0)
    circuit.h(0)
    counts = logical_resource_counts(circuit, 1e-10)
    assert counts["direct_t_count"] == 1
    assert counts["rotation_count"] == 0
    assert counts["t_count"] == 1
    estimate = estimate_resources(1, circuit, shots=1, scenario="middle")
    physical = estimate["physical_qubits"]
    assert physical["total"] == (
        physical["data"] + physical["routing"] + physical["magic_state_factories"]
    )


def test_code_distance_monotonic_and_stricter_target():
    low_error = code_distance(1e-5, 1e-4)
    high_error = code_distance(1e-3, 1e-4)
    assert low_error < high_error
    loose = code_distance(1e-4, 1e-3)
    strict = code_distance(1e-4, 1e-6)
    assert strict >= loose
    target = 1e-4
    cycles = 1800
    distance = code_distance(1e-4, target, logical_cycles=cycles)
    failure_bound = cycles * 0.03 * (1e-4 / 0.01) ** ((distance + 1) // 2)
    previous_distance_bound = (
        cycles * 0.03 * (1e-4 / 0.01) ** ((distance - 1) // 2)
    )
    assert failure_bound <= target
    assert previous_distance_bound > target


def test_invalid_resource_inputs_are_rejected():
    circuit = QuantumCircuit(1)
    circuit.t(0)
    with pytest.raises(ValueError):
        logical_resource_counts(circuit, 0.0)
    with pytest.raises(ValueError):
        code_distance(0.0, 1e-4)
    with pytest.raises(ValueError):
        estimate_resources(1, circuit, shots=0)
    with pytest.raises(ValueError):
        estimate_resources(2, circuit)


def test_both_models_enforce_explicit_circuit_failure_target():
    circuit = QuantumCircuit(10)
    for qubit in range(10):
        circuit.rx(0.7, qubit)
    for qubit in range(9):
        circuit.rzz(0.4, qubit, qubit + 1)
    circuit.measure_all()
    estimate = estimate_resources(10, circuit, shots=1, scenario="middle")

    assert estimate["code_distance"] == 5
    assert estimate["failure_target_met"]
    assert (
        estimate["estimated_circuit_failure_probability"]
        <= estimate["physical_assumptions"]["target_failure_probability"]
    )
    qre = estimate["microsoft_qdk_qre"]
    assert qre["status"] in {"estimated", "infeasible"}
    if qre["status"] == "estimated":
        assert qre["estimated_error"] <= qre["target_failure_probability"]
        assert qre["runtime_kind"] == "modeled"


def test_runtime_breakdown_accounts_for_single_and_all_shots():
    circuit = QuantumCircuit(2)
    circuit.rz(0.3, 0)
    circuit.cx(0, 1)
    circuit.measure_all()
    shots = 7
    estimate = estimate_resources(2, circuit, shots=shots, scenario="middle")
    breakdown = estimate["runtime_breakdown_per_shot_ns"]
    assert breakdown["total"] == (
        breakdown["algorithmic_logical_depth"]
        + breakdown["magic_state_factory_batches"]
    )
    assert estimate["all_shots_runtime_seconds"] == pytest.approx(
        breakdown["total"] * shots * 1e-9
    )
    assert estimate["runtime_kind"] == "modeled"
