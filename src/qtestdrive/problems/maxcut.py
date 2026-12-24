import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal

import networkx as nx
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

from .base import Problem

_OPTIMIZER_VERSION = "numpy-lightcone-multistart-nelder-mead-v3"
_OPTIMIZER_STARTS = 4
_OPTIMIZER_MAXITER = 500
_OPTIMIZER_XATOL = 1e-6
_OPTIMIZER_FATOL = 1e-7


def generate_3_regular_graph(nodes: int, seed: int) -> nx.Graph:
    if nodes < 4 or nodes > 20:
        raise ValueError("nodes must be between 4 and 20")
    if nodes % 2:
        raise ValueError("3-regular graphs require an even number of nodes")
    graph = nx.random_regular_graph(3, nodes, seed=seed)
    graph.graph["generator"] = "3_regular"
    graph.graph["seed"] = seed
    return graph


def generate_er_graph(nodes: int, seed: int, probability: float = 0.35) -> nx.Graph:
    if nodes < 4 or nodes > 20:
        raise ValueError("nodes must be between 4 and 20")
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be strictly between 0 and 1")
    graph = nx.erdos_renyi_graph(nodes, probability, seed=seed)
    graph.graph["generator"] = "er"
    graph.graph["seed"] = seed
    graph.graph["probability"] = probability
    return graph


def _basis_costs(nodes: int, edges: tuple[tuple[int, int], ...]) -> np.ndarray:
    indices = np.arange(1 << nodes, dtype=np.uint32)
    costs = np.zeros(1 << nodes, dtype=np.float64)
    for u, v in edges:
        costs += ((indices >> u) ^ (indices >> v)) & 1
    return costs


def _diagonal_cost_terms(
    nodes: int,
    edges: tuple[tuple[int, int], ...],
) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(1 << nodes, dtype=np.uint32)
    z_sum = np.zeros(1 << nodes, dtype=np.int16)
    costs = np.zeros(1 << nodes, dtype=np.float64)
    for u, v in edges:
        bits_differ = ((indices >> u) ^ (indices >> v)) & 1
        z_sum += 1 - 2 * bits_differ
        costs += bits_differ
    return z_sum, costs


def _expectation_from_diagonal(
    angles: tuple[float, ...] | np.ndarray,
    nodes: int,
    z_sum: np.ndarray,
    costs: np.ndarray,
) -> float:
    values = np.asarray(angles, dtype=np.float64)
    p = values.size // 2
    dimension = 1 << nodes
    state = np.full(dimension, 1.0 / np.sqrt(dimension), dtype=np.complex128)
    for layer in range(p):
        state *= np.exp(-1j * values[layer] * z_sum)
        beta = values[p + layer]
        cosine = np.cos(beta)
        sine = -1j * np.sin(beta)
        for qubit in range(nodes):
            blocks = state.reshape(
                1 << (nodes - qubit - 1),
                2,
                1 << qubit,
            )
            a = blocks[:, 0, :].copy()
            b = blocks[:, 1, :].copy()
            blocks[:, 0, :] = cosine * a + sine * b
            blocks[:, 1, :] = sine * a + cosine * b
    return float(np.dot(np.abs(state) ** 2, costs))


def _expectation_numpy(
    angles: tuple[float, ...] | np.ndarray,
    nodes: int,
    edges: tuple[tuple[int, int], ...],
) -> float:
    if len(angles) == 2:
        return _expectation_p1_local(angles, _p1_edge_terms(nodes, edges))
    z_sum, costs = _diagonal_cost_terms(nodes, edges)
    return _expectation_from_diagonal(angles, nodes, z_sum, costs)


def _p1_edge_terms(
    nodes: int,
    edges: tuple[tuple[int, int], ...],
) -> tuple[tuple[np.ndarray, np.ndarray, int, int, int], ...]:
    neighbors = [set() for _ in range(nodes)]
    for u, v in edges:
        neighbors[u].add(v)
        neighbors[v].add(u)
    terms = []
    for u, v in edges:
        cone = sorted({u, v} | neighbors[u] | neighbors[v])
        local_index = {node: index for index, node in enumerate(cone)}
        indices = np.arange(1 << len(cone), dtype=np.uint32)
        z_sum = np.zeros(1 << len(cone), dtype=np.int16)
        endpoints = {u, v}
        for a, b in edges:
            if a in endpoints or b in endpoints:
                bits_differ = (
                    (indices >> local_index[a]) ^ (indices >> local_index[b])
                ) & 1
                z_sum += 1 - 2 * bits_differ
        cut_mask = (
            (indices >> local_index[u]) ^ (indices >> local_index[v])
        ) & 1
        terms.append(
            (z_sum, cut_mask, local_index[u], local_index[v], len(cone))
        )
    return tuple(terms)


def _expectation_p1_local(
    angles: tuple[float, ...] | np.ndarray,
    edge_terms: tuple[tuple[np.ndarray, np.ndarray, int, int, int], ...],
) -> float:
    gamma, beta = np.asarray(angles, dtype=np.float64)
    expected_cut = 0.0
    for z_sum, cut_mask, u, v, local_nodes in edge_terms:
        state = np.full(
            z_sum.size,
            1.0 / np.sqrt(z_sum.size),
            dtype=np.complex128,
        )
        state *= np.exp(-1j * gamma * z_sum)
        cosine = np.cos(beta)
        sine = -1j * np.sin(beta)
        for qubit in (u, v):
            blocks = state.reshape(
                1 << (local_nodes - qubit - 1),
                2,
                1 << qubit,
            )
            a = blocks[:, 0, :].copy()
            b = blocks[:, 1, :].copy()
            blocks[:, 0, :] = cosine * a + sine * b
            blocks[:, 1, :] = sine * a + cosine * b
        expected_cut += float(np.dot(np.abs(state) ** 2, cut_mask))
    return expected_cut


def _expectation_statevector(
    angles: tuple[float, ...] | np.ndarray,
    nodes: int,
    edges: tuple[tuple[int, int], ...],
) -> float:
    p = len(angles) // 2
    circuit = QuantumCircuit(nodes)
    circuit.h(range(nodes))
    for layer in range(p):
        for u, v in edges:
            circuit.rzz(2.0 * angles[layer], u, v)
        for qubit in range(nodes):
            circuit.rx(2.0 * angles[p + layer], qubit)
    probabilities = Statevector.from_instruction(circuit).probabilities()
    return float(np.dot(probabilities, _basis_costs(nodes, edges)))


@lru_cache(maxsize=128)
def _multi_start_optimize(
    nodes: int,
    edges: tuple[tuple[int, int], ...],
    p: int,
    seed: int,
) -> tuple[tuple[float, ...], dict]:
    bounds = np.pi
    rng = np.random.default_rng(seed)
    initial_points = rng.uniform(0.0, bounds, size=(_OPTIMIZER_STARTS, 2 * p))
    edge_terms = _p1_edge_terms(nodes, edges) if p == 1 else None
    diagonal_terms = _diagonal_cost_terms(nodes, edges) if p > 1 else None
    if edge_terms is not None:

        def objective_function(angles: np.ndarray) -> float:
            return -_expectation_p1_local(angles, edge_terms)

    else:
        if diagonal_terms is None:
            raise RuntimeError("QAOA expectation terms were not initialized")
        z_sum, costs = diagonal_terms

        def objective_function(angles: np.ndarray) -> float:
            return -_expectation_from_diagonal(angles, nodes, z_sum, costs)

    convergence = []
    best_angles: np.ndarray | None = None
    best_objective = float("-inf")
    for start_index, initial in enumerate(initial_points):
        result = minimize(
            objective_function,
            initial,
            method="Nelder-Mead",
            options={
                "xatol": _OPTIMIZER_XATOL,
                "fatol": _OPTIMIZER_FATOL,
                "maxiter": _OPTIMIZER_MAXITER,
            },
        )
        objective = float(-result.fun)
        convergence.append(
            {
                "start": start_index,
                "initial_angles": [float(value) for value in initial],
                "final_mean_cut": objective,
                "success": bool(result.success),
                "status": int(result.status),
                "message": str(result.message),
                "iterations": int(result.nit),
                "function_evaluations": int(result.nfev),
            }
        )
        if objective > best_objective:
            best_objective = objective
            best_angles = np.asarray(result.x, dtype=np.float64)
    if best_angles is None:
        raise RuntimeError("QAOA optimizer produced no candidate angles")
    report = {
        "optimizer": "scipy.optimize.minimize(method='Nelder-Mead')",
        "optimizer_version": _OPTIMIZER_VERSION,
        "starts": _OPTIMIZER_STARTS,
        "max_iterations_per_start": _OPTIMIZER_MAXITER,
        "converged_starts": sum(item["success"] for item in convergence),
        "best_start": int(np.argmax([item["final_mean_cut"] for item in convergence])),
        "best_mean_cut": best_objective,
        "convergence": convergence,
    }
    return tuple(float(value) for value in best_angles), report


class MaxCut(Problem):
    def __init__(
        self,
        graph: nx.Graph,
        p: int = 1,
        seed: int = 42,
        generator: Literal["3_regular", "er"] = "3_regular",
    ) -> None:
        if not 1 <= p <= 3:
            raise ValueError("p must be between 1 and 3")
        if graph.number_of_nodes() < 4 or graph.number_of_nodes() > 20:
            raise ValueError("nodes must be between 4 and 20")
        if set(graph.nodes) != set(range(graph.number_of_nodes())):
            raise ValueError("MaxCut graph nodes must be labelled 0 through n-1")
        self.graph_data = graph
        self.p = p
        self.seed = seed
        self.generator = generator
        self.angles: np.ndarray | None = None
        self.brute_force_cut: int | None = None

    def graph(self) -> nx.Graph:
        return self.graph_data

    def cost(self, bitstring: str) -> float:
        return float(
            sum(1.0 for u, v in self.graph_data.edges() if bitstring[u] != bitstring[v])
        )

    def cost_function(self, bitstring: str) -> float:
        return self.cost(bitstring)

    def brute_force(self) -> tuple[float, str]:
        nodes = self.graph_data.number_of_nodes()
        edges = tuple(sorted((min(u, v), max(u, v)) for u, v in self.graph_data.edges()))
        costs = _basis_costs(nodes, edges)
        best_index = int(np.argmax(costs))
        best_string = "".join(str((best_index >> node) & 1) for node in range(nodes))
        self.brute_force_cut = int(costs[best_index])
        return float(costs[best_index]), best_string

    def build_circuit(self, angles: np.ndarray | None = None) -> QuantumCircuit:
        n = self.graph_data.number_of_nodes()
        qc = QuantumCircuit(n)
        qc.h(range(n))
        values = self.angles if angles is None else angles
        if values is None:
            values = np.zeros(2 * self.p)
        for layer in range(self.p):
            gamma = values[layer]
            for u, v in self.graph_data.edges():
                qc.rzz(2.0 * gamma, u, v)
            beta = values[self.p + layer]
            for node in range(n):
                qc.rx(2.0 * beta, node)
        qc.measure_all()
        return qc

    def logical_circuit(self) -> QuantumCircuit:
        return self.build_circuit()

    def expectation_numpy(self, angles: np.ndarray) -> float:
        edges = tuple(sorted((min(u, v), max(u, v)) for u, v in self.graph_data.edges()))
        return _expectation_numpy(angles, self.graph_data.number_of_nodes(), edges)

    def expectation_statevector(self, angles: np.ndarray) -> float:
        edges = tuple(sorted((min(u, v), max(u, v)) for u, v in self.graph_data.edges()))
        return _expectation_statevector(angles, self.graph_data.number_of_nodes(), edges)

    def _cache_key(self) -> str:
        edges = sorted((min(u, v), max(u, v)) for u, v in self.graph_data.edges())
        return json.dumps(
            {
                "version": _OPTIMIZER_VERSION,
                "nodes": self.graph_data.number_of_nodes(),
                "edges": edges,
                "p": self.p,
                "seed": self.seed,
            },
            sort_keys=True,
        )

    def optimize(self, cache_path: str | Path | None = None) -> dict:
        started = time.perf_counter()
        edges = tuple(
            sorted((min(u, v), max(u, v)) for u, v in self.graph_data.edges())
        )
        key = self._cache_key()
        cached = None
        cache_file = Path(cache_path) if cache_path is not None else None
        if cache_file is not None and cache_file.exists():
            cache_data = json.loads(cache_file.read_text(encoding="utf-8"))
            cached = cache_data.get(key)
        if cached is None:
            angles, convergence = _multi_start_optimize(
                self.graph_data.number_of_nodes(), edges, self.p, self.seed
            )
            result = {
                "optimized_mean_cut": convergence["best_mean_cut"],
                "angles": list(angles),
                "convergence_report": convergence,
            }
            if cache_file is not None:
                result["optimization_runtime_seconds"] = (
                    time.perf_counter() - started
                )
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_data = (
                    json.loads(cache_file.read_text(encoding="utf-8"))
                    if cache_file.exists()
                    else {}
                )
                cache_data[key] = result
                temporary = cache_file.with_suffix(cache_file.suffix + ".tmp")
                temporary.write_text(json.dumps(cache_data, indent=2), encoding="utf-8")
                temporary.replace(cache_file)
        else:
            result = cached
        lookup_runtime = time.perf_counter() - started
        self.angles = np.asarray(result["angles"], dtype=np.float64)
        optimal_cost, optimal_string = self.brute_force()
        optimization_runtime = result.get(
            "optimization_runtime_seconds", lookup_runtime
        )
        return {
            **result,
            "brute_force_max_cut": float(optimal_cost),
            "brute_force_string": optimal_string,
            "cache_hit": cached is not None,
            "optimization_runtime_seconds": optimization_runtime,
            "cache_lookup_runtime_seconds": lookup_runtime,
        }

    def metadata(self) -> dict[str, object]:
        return {
            "name": "MaxCut",
            "nodes": self.graph_data.number_of_nodes(),
            "p": self.p,
            "seed": self.seed,
            "generator": self.generator,
            "edges": self.graph_data.number_of_edges(),
        }
