import itertools
from typing import Literal

import networkx as nx
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from scipy.optimize import differential_evolution, minimize

from .base import Problem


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
            sum(
                1.0
                for u, v in self.graph_data.edges()
                if bitstring[u] != bitstring[v]
            )
        )

    def cost_function(self, bitstring: str) -> float:
        return self.cost(bitstring)

    def brute_force(self) -> tuple[float, str]:
        best_cost = -1.0
        best_string = ""
        for values in itertools.product("01", repeat=self.graph_data.number_of_nodes()):
            candidate = "".join(values)
            candidate_cost = self.cost(candidate)
            if candidate_cost > best_cost:
                best_cost = candidate_cost
                best_string = candidate
        self.brute_force_cut = int(best_cost)
        return best_cost, best_string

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

    def _expectation(self, angles: np.ndarray) -> float:
        circuit = self.build_circuit(angles)
        circuit.remove_final_measurements(inplace=True)
        state = Statevector.from_instruction(circuit)
        probabilities = state.probabilities()
        expectation = 0.0
        for index, probability in enumerate(probabilities):
            bitstring = format(index, f"0{circuit.num_qubits}b")[::-1]
            expectation += probability * self.cost(bitstring)
        return -expectation

    def optimize(self) -> dict[str, float | list[float]]:
        bounds = [(0.0, np.pi)] * self.p + [(0.0, np.pi)] * self.p
        global_result = differential_evolution(
            self._expectation,
            bounds,
            seed=self.seed,
            tol=1e-6,
            maxiter=5,
            popsize=2,
            polish=False,
            workers=1,
        )
        result = minimize(
            self._expectation,
            global_result.x,
            method="Nelder-Mead",
            options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 100},
        )
        self.angles = result.x
        optimal_cost, optimal_string = self.brute_force()
        return {
            "optimized_mean_cut": float(-result.fun),
            "brute_force_max_cut": float(optimal_cost),
            "brute_force_string": optimal_string,
            "angles": [float(value) for value in self.angles],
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
