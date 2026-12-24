import math

from qiskit import QuantumCircuit

from qtestdrive.hardware.backends import fake_backend, synthetic_layout
from qtestdrive.metrics.circuit_metrics import circuit_metrics, gate_calibration


def test_native_gate_calibration_coverage_and_per_qubit_fake_data():
    fake_kolkata = fake_backend("fake_kolkata")
    for gate, qargs in (
        ("cx", (0, 1)),
        ("sx", (0,)),
        ("x", (1,)),
        ("measure", (0,)),
    ):
        calibration = gate_calibration(fake_kolkata, gate, qargs)
        assert calibration.error is not None
        assert calibration.duration_ns is not None

    fake_sherbrooke = fake_backend("fake_sherbrooke")
    ecr_qargs = next(iter(fake_sherbrooke.backend.target["ecr"]))
    ecr = gate_calibration(fake_sherbrooke, "ecr", ecr_qargs)
    assert ecr.error is not None
    assert ecr.duration_ns is not None

    first = gate_calibration(fake_kolkata, "sx", (0,))
    second = gate_calibration(fake_kolkata, "sx", (1,))
    assert first.error != second.error


def test_fake_native_error_product_uses_each_gate_and_qubit():
    hardware = fake_backend("fake_kolkata")
    circuit = QuantumCircuit(2, 2)
    circuit.sx(0)
    circuit.x(1)
    circuit.cx(0, 1)
    circuit.measure(0, 0)
    circuit.measure(1, 1)
    metrics = circuit_metrics(circuit, hardware, all_to_all_two_qubit_count=1)
    expected = 1.0
    for gate, qargs in (
        ("sx", (0,)),
        ("x", (1,)),
        ("cx", (0, 1)),
        ("measure", (0,)),
        ("measure", (1,)),
    ):
        expected *= 1.0 - gate_calibration(hardware, gate, qargs).error
    assert math.isclose(metrics.estimated_success_probability, expected)
    assert metrics.calibrated_gate_count == 5


def test_synthetic_metrics_support_cz_and_ecr_calibrations():
    hardware = synthetic_layout("synthetic_all_to_all", 2)
    circuit = QuantumCircuit(2, 2)
    circuit.cz(0, 1)
    circuit.measure(0, 0)
    circuit.measure(1, 1)
    metrics = circuit_metrics(circuit, hardware, all_to_all_two_qubit_count=1)
    assert metrics.estimated_success_probability is not None
    assert metrics.estimated_duration_ns is not None


def test_duration_uses_parallel_asap_schedule():
    hardware = fake_backend("fake_kolkata")
    circuit = QuantumCircuit(2, 2)
    circuit.sx(0)
    circuit.sx(1)
    circuit.measure(0, 0)
    circuit.measure(1, 1)
    metrics = circuit_metrics(circuit, hardware, all_to_all_two_qubit_count=0)
    expected = max(
        gate_calibration(hardware, "sx", (q,)).duration_ns
        + gate_calibration(hardware, "measure", (q,)).duration_ns
        for q in range(2)
    )
    serial = sum(
        gate_calibration(hardware, gate, (q,)).duration_ns
        for q in range(2)
        for gate in ("sx", "measure")
    )
    assert math.isclose(metrics.estimated_duration_ns, expected)
    assert metrics.estimated_duration_ns < serial

