from qtestdrive.hardware.backends import synthetic_layout
from qtestdrive.problems.maxcut import MaxCut, generate_er_graph
from qtestdrive.transpile.runner import (
    circuit_respects_coupling,
    circuits_equivalent,
    count_two_qubit_swaps,
    transpile_for_hardware,
)


def small_logical_circuit():
    problem = MaxCut(generate_er_graph(4, 7, 0.5), p=1, seed=7, generator="er")
    problem.optimize()
    return problem.logical_circuit()


def test_transpiled_circuits_respect_coupling_maps():
    logical = small_logical_circuit()
    for name in (
        "synthetic_line",
        "synthetic_ring",
        "synthetic_grid",
        "synthetic_heavy_hex",
    ):
        hardware = synthetic_layout(name, 4)
        transpiled = transpile_for_hardware(logical, hardware, 11).circuit
        assert circuit_respects_coupling(transpiled, hardware.coupling)
        assert circuits_equivalent(logical, transpiled)


def test_circuit_equivalence_all_to_all():
    logical = small_logical_circuit()
    hardware = synthetic_layout("synthetic_all_to_all", 4)
    transpiled = transpile_for_hardware(logical, hardware, 11).circuit
    assert circuits_equivalent(logical, transpiled)


def test_all_to_all_needs_no_swaps():
    logical = small_logical_circuit()
    hardware = synthetic_layout("synthetic_all_to_all", 4)
    transpiled = transpile_for_hardware(logical, hardware, 11).circuit
    assert count_two_qubit_swaps(transpiled) == 0


def test_same_seed_gives_same_result():
    logical = small_logical_circuit()
    hardware = synthetic_layout("synthetic_ring", 4)
    first = transpile_for_hardware(logical, hardware, 123).circuit
    second = transpile_for_hardware(logical, hardware, 123).circuit
    assert first == second
