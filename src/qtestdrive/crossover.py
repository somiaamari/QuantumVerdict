from __future__ import annotations

import time
from typing import Any

import networkx as nx
import numpy as np
from qiskit import QuantumCircuit
from scipy.optimize import minimize

from qtestdrive.classical.baselines import (
    generate_graph,
    run_classical_baselines,
)
from qtestdrive.fault_tolerant import estimate_resources
from qtestdrive.problems.maxcut import (
    _expectation_p1_local,
    _p1_edge_terms,
)


def p1_expected_quality(
    graph: nx.Graph,
    seed: int,
) -> tuple[float, list[float], float]:
    edges = tuple(
        sorted((min(u, v), max(u, v)) for u, v in graph.edges())
    )
    terms = _p1_edge_terms(graph.number_of_nodes(), edges)
    rng = np.random.default_rng(seed)
    initial_points = rng.uniform(0.0, np.pi, size=(4, 2))

    def objective(angles: np.ndarray) -> float:
        return -_expectation_p1_local(angles, terms)

    started = time.perf_counter()
    best_angles = initial_points[0]
    best_value = float("-inf")
    convergences = []
    for initial in initial_points:
        result = minimize(
            objective,
            initial,
            method="Nelder-Mead",
            options={"xatol": 1e-6, "fatol": 1e-7, "maxiter": 500},
        )
        convergences.append(bool(result.success))
        value = float(-result.fun)
        if value > best_value:
            best_value = value
            best_angles = np.asarray(result.x, dtype=np.float64)
    optimization_seconds = time.perf_counter() - started
    return best_value, [float(value) for value in best_angles], optimization_seconds


def _logical_p1_circuit(graph: nx.Graph, angles: list[float]) -> QuantumCircuit:
    circuit = QuantumCircuit(graph.number_of_nodes())
    circuit.h(range(graph.number_of_nodes()))
    gamma, beta = angles
    for u, v in sorted(
        (min(a, b), max(a, b)) for a, b in graph.edges()
    ):
        circuit.rzz(2.0 * gamma, u, v)
    for node in range(graph.number_of_nodes()):
        circuit.rx(2.0 * beta, node)
    circuit.measure_all()
    return circuit


def run_scaling(
    sizes: list[int] | None = None,
    graph_type: str = "3_regular",
    seed: int = 42,
    classical_seeds: list[int] | None = None,
    shots: int = 512,
    scenario: str = "middle",
) -> dict[str, Any]:
    sizes = sizes or [10, 20, 50, 100, 200, 500, 1000]
    if sizes != sorted(set(sizes)):
        raise ValueError("sizes must be sorted and unique")
    if any(size < 10 or size > 5000 for size in sizes):
        raise ValueError("sizes must be between 10 and 5000")
    classical_seeds = classical_seeds or [1, 2, 3]
    rows = []
    for size in sizes:
        if graph_type == "3_regular" and size % 2:
            raise ValueError("3_regular scaling requires even node counts")
        graph = generate_graph(size, graph_type, seed)
        quantum_quality, angles, optimization_seconds = p1_expected_quality(
            graph,
            seed,
        )
        circuit = _logical_p1_circuit(graph, angles)
        fault_tolerant = estimate_resources(
            size,
            circuit,
            shots=shots,
            scenario=scenario,
            include_qdk=False,
        )
        classical = run_classical_baselines(
            graph,
            classical_seeds,
            random_samples=shots,
            include_goemans_williamson=False,
        )
        classical_best = classical["methods"]["simulated_annealing"]["best_cut_max"]
        greedy_best = classical["methods"]["greedy_local_search"]["best_cut_max"]
        classical_best = max(classical_best, greedy_best)
        greedy_runtime = sum(
            result["wall_time_seconds"]
            for result in classical["methods"]["greedy_local_search"]["per_seed"]
        )
        annealing_runtime = sum(
            result["wall_time_seconds"]
            for result in classical["methods"]["simulated_annealing"]["per_seed"]
        )
        classical_time = greedy_runtime + annealing_runtime
        quantum_execution = (
            fault_tolerant["all_shots_runtime_seconds"]
            + optimization_seconds
        )
        quality_tie = quantum_quality >= classical_best
        crossover = quality_tie and quantum_execution < classical_time
        rows.append(
            {
                "nodes": size,
                "classical_runtime_measured": True,
                "physical_qubits": fault_tolerant["physical_qubits"]["total"],
                "code_distance": fault_tolerant["code_distance"],
                "quantum_quality_expected_cut": quantum_quality,
                "quantum_quality_type": "modeled_expected_value",
                "quantum_quality_method": "p1 edge-light-cone expected cut",
                "classical_quality_best_cut": classical_best,
                "classical_quality_method": "max of greedy and simulated annealing",
                "quantum_time_seconds": quantum_execution,
                "quantum_runtime_type": "modeled",
                "classical_runtime_type": "measured",
                "quantum_time_breakdown": {
                    "angle_optimization_seconds": optimization_seconds,
                    "angle_optimization_runtime_type": "measured_software",
                    "fault_tolerant_all_shots_seconds": fault_tolerant[
                        "all_shots_runtime_seconds"
                    ],
                },
                "classical_time_seconds": classical_time,
                "classical_time_breakdown": {
                    "greedy_local_search_seconds": greedy_runtime,
                    "simulated_annealing_seconds": annealing_runtime,
                },
                "classical_time_method": (
                    "sum of measured greedy and simulated-annealing runtimes; "
                    "matches methods used for classical quality"
                ),
                "equal_or_better_quality": quality_tie,
                "crossover": crossover,
            }
        )

    measured_nodes = np.asarray([row["nodes"] for row in rows], dtype=float)
    measured_times = np.asarray(
        [row["classical_time_seconds"] for row in rows],
        dtype=float,
    )
    positive = measured_times > 0
    if positive.sum() >= 2:
        coefficients = np.polyfit(
            np.log(measured_nodes[positive]),
            np.log(measured_times[positive]),
            1,
        )
        residual = np.log(measured_times) - (
            coefficients[1] + coefficients[0] * np.log(measured_nodes)
        )
        r_squared = 1.0 - float(
            np.dot(residual, residual)
            / np.dot(
                np.log(measured_times) - np.log(measured_times).mean(),
                np.log(measured_times) - np.log(measured_times).mean(),
            )
        )
    else:
        coefficients = np.asarray([0.0, 0.0])
        r_squared = 0.0

    crossover_nodes = [row["nodes"] for row in rows if row["crossover"]]
    return {
        "config": {
            "sizes": sizes,
            "graph_type": graph_type,
            "graph_seed": seed,
            "classical_seeds": classical_seeds,
            "shots": shots,
            "fault_tolerant_scenario": scenario,
            "quantum_method": "p=1 edge-light-cone expected quality",
            "quantum_runtime_type": "modeled",
            "classical_runtime_type": "measured",
        },
        "rows": rows,
        "classical_scaling_fit": {
            "model": "time = exp(intercept) * nodes^slope",
            "runtime_type": "measured",
            "slope": float(coefficients[0]),
            "intercept": float(coefficients[1]),
            "r_squared": r_squared,
            "status": "measured" if positive.sum() >= 2 else "insufficient_samples",
        },
        "crossover": {
            "found": bool(crossover_nodes),
            "nodes": crossover_nodes,
            "definition": (
                "quantum expected cut >= classical best cut and "
                "quantum optimization plus fault-tolerant total-shot runtime "
                "(modeled) < classical baseline runtime (measured)"
            ),
        },
        "limitations": [
            "Quantum quality is p=1 edge-light-cone expected quality, not sampled hardware.",
            "Values above exact-enumeration limits do not claim a global MaxCut optimum.",
            "Fault-tolerant times are transparent modeled estimates, not hardware measurements.",
            "No crossover is a valid result and does not imply a universal advantage claim.",
        ],
    }
