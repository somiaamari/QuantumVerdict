from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import yaml
from qiskit.providers import BackendV2
from qiskit.transpiler import CouplingMap
from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2


@dataclass(frozen=True)
class Hardware:
    name: str
    kind: str
    num_qubits: int
    coupling: CouplingMap
    backend: BackendV2 | None = None


def synthetic_layout(name: str, nodes: int) -> Hardware:
    if name == "synthetic_all_to_all":
        edges = [(u, v) for u in range(nodes) for v in range(nodes) if u != v]
    elif name == "synthetic_line":
        edges = [(u, u + 1) for u in range(nodes - 1)]
        edges += [(v, u) for u, v in edges.copy()]
    elif name == "synthetic_ring":
        edges = [(u, (u + 1) % nodes) for u in range(nodes)]
        edges += [(v, u) for u, v in edges.copy()]
    elif name == "synthetic_grid":
        cols = max(1, int(round(nodes**0.5)))
        edges = []
        for row in range((nodes + cols - 1) // cols):
            for col in range(cols):
                u = row * cols + col
                if u >= nodes:
                    continue
                if col + 1 < cols and u + 1 < nodes:
                    edges += [(u, u + 1), (u + 1, u)]
                if u + cols < nodes:
                    edges += [(u, u + cols), (u + cols, u)]
    elif name == "synthetic_heavy_hex":
        graph = nx.Graph()
        graph.add_nodes_from(range(nodes))
        # A heavy-hex-inspired sparse connectivity approximation.
        cols = max(1, int(round(nodes**0.5)))
        for row in range((nodes + cols - 1) // cols):
            for col in range(cols):
                u = row * cols + col
                if u >= nodes:
                    continue
                if col + 1 < cols and u + 1 < nodes:
                    graph.add_edge(u, u + 1)
                if row + 1 < (nodes + cols - 1) // cols and u + cols < nodes:
                    graph.add_edge(u, u + cols)
                if col == 0 and row + 1 < (nodes + cols - 1) // cols:
                    v = u + cols
                    if v + 1 < nodes:
                        graph.add_edge(v, v + 1)
        edges = []
        for u, v in graph.edges():
            edges += [(u, v), (v, u)]
    else:
        raise KeyError(name)
    return Hardware(name, "synthetic", nodes, CouplingMap(edges))


def fake_backend(name: str) -> Hardware:
    provider = FakeProviderForBackendV2()
    backend = provider.backend(name)
    if backend is None:
        raise KeyError(name)
    return Hardware(
        name,
        "fake",
        backend.num_qubits,
        CouplingMap(backend.coupling_map),
        backend,
    )


def available_hardware(nodes: int) -> list[Hardware]:
    layouts = [
        synthetic_layout("synthetic_line", nodes),
        synthetic_layout("synthetic_ring", nodes),
        synthetic_layout("synthetic_grid", nodes),
        synthetic_layout("synthetic_heavy_hex", nodes),
        synthetic_layout("synthetic_all_to_all", nodes),
    ]
    provider = FakeProviderForBackendV2()
    fake_names = [name for name in ("fake_sherbrooke", "fake_kolkata") if provider.backend(name)]
    layouts += [fake_backend(name) for name in fake_names]
    return layouts


def get_hardware(name: str, nodes: int) -> Hardware:
    if name.startswith("synthetic_"):
        return synthetic_layout(name, nodes)
    return fake_backend(name)


def synthetic_assumptions(
    path: str | Path = "configs/synthetic_hardware.yaml",
) -> dict[str, object]:
    config_path = Path(path)
    if not config_path.is_absolute():
        project_config = Path.cwd() / config_path
        package_config = Path(__file__).resolve().parents[3] / config_path
        config_path = project_config if project_config.exists() else package_config
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)
