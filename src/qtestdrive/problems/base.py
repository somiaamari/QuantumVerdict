from abc import ABC, abstractmethod
from typing import Any

import networkx as nx
from qiskit import QuantumCircuit


class Problem(ABC):
    """Small interface for logical circuit problems."""

    @abstractmethod
    def build_circuit(self) -> QuantumCircuit:
        pass

    @abstractmethod
    def cost(self, bitstring: str) -> float:
        pass

    @abstractmethod
    def graph(self) -> nx.Graph:
        pass

    @abstractmethod
    def metadata(self) -> dict[str, Any]:
        pass
