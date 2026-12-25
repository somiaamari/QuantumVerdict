from __future__ import annotations

import time
from typing import Any

import cvxpy as cp
import networkx as nx
import numpy as np


def generate_graph(
    nodes: int,
    graph_type: str,
    seed: int,
    probability: float | None = None,
) -> nx.Graph:
    if not 4 <= nodes <= 5000:
        raise ValueError("classical graph size must be between 4 and 5000 nodes")
    if graph_type == "3_regular":
        if nodes % 2:
            raise ValueError("3-regular graphs require an even number of nodes")
        graph = nx.random_regular_graph(3, nodes, seed=seed)
    elif graph_type == "er":
        edge_probability = (
            min(0.35, 6.0 / (nodes - 1))
            if probability is None
            else probability
        )
        if not 0.0 < edge_probability < 1.0:
            raise ValueError("Erdos-Renyi probability must be between 0 and 1")
        graph = nx.erdos_renyi_graph(nodes, edge_probability, seed=seed)
        graph.graph["probability"] = edge_probability
    else:
        raise ValueError("graph_type must be '3_regular' or 'er'")
    graph.graph["generator"] = graph_type
    graph.graph["seed"] = seed
    return graph


def cut_value(graph: nx.Graph, bits: np.ndarray) -> int:
    return sum(int(bits[u] != bits[v]) for u, v in graph.edges())


def brute_force_maxcut(graph: nx.Graph, max_nodes: int = 22) -> dict[str, Any]:
    nodes = graph.number_of_nodes()
    if nodes > max_nodes:
        return {
            "status": "not_run",
            "reason": f"exact enumeration is capped at {max_nodes} nodes",
        }
    started = time.perf_counter()
    indices = np.arange(1 << nodes, dtype=np.uint32)
    costs = np.zeros(1 << nodes, dtype=np.uint32)
    for u, v in graph.edges():
        costs += ((indices >> u) ^ (indices >> v)) & 1
    best = int(costs.max(initial=0))
    best_index = int(np.argmax(costs))
    return {
        "status": "complete",
        "best_cut": best,
        "best_bitstring": "".join(
            str((best_index >> node) & 1) for node in range(nodes)
        ),
        "wall_time_seconds": time.perf_counter() - started,
        "runtime_type": "measured",
    }


def uniform_random(
    graph: nx.Graph,
    shots: int,
    seed: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    nodes = graph.number_of_nodes()
    chunk_size = max(1, min(shots, 1_000_000 // nodes))
    total_cut = 0
    best_cut = -1
    best_bitstring = ""
    for offset in range(0, shots, chunk_size):
        size = min(chunk_size, shots - offset)
        bits = rng.integers(0, 2, size=(size, nodes), dtype=np.int8)
        values = np.zeros(size, dtype=np.int32)
        for u, v in graph.edges():
            values += bits[:, u] != bits[:, v]
        total_cut += int(values.sum())
        best_index = int(np.argmax(values))
        if int(values[best_index]) > best_cut:
            best_cut = int(values[best_index])
            best_bitstring = "".join(str(int(bit)) for bit in bits[best_index])
    return {
        "best_cut": best_cut,
        "mean_cut": total_cut / shots,
        "samples": shots,
        "best_bitstring": best_bitstring,
        "wall_time_seconds": time.perf_counter() - started,
        "runtime_type": "measured",
    }


def greedy_local_search(graph: nx.Graph, seed: int) -> dict[str, Any]:
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    neighbors = [list(graph.neighbors(node)) for node in range(graph.number_of_nodes())]
    bits = rng.integers(0, 2, size=graph.number_of_nodes(), dtype=np.int8)
    gains = np.asarray(
        [
            sum(1 if bits[node] == bits[other] else -1 for other in neighbors[node])
            for node in range(graph.number_of_nodes())
        ],
        dtype=np.int64,
    )
    order = np.arange(graph.number_of_nodes())
    flips = 0
    while True:
        rng.shuffle(order)
        changed = False
        for node in order:
            if gains[node] <= 0:
                continue
            for other in neighbors[node]:
                gains[other] += -2 if bits[node] == bits[other] else 2
            bits[node] = 1 - bits[node]
            gains[node] *= -1
            flips += 1
            changed = True
        if not changed:
            break
    return {
        "best_cut": cut_value(graph, bits),
        "best_bitstring": "".join(str(int(bit)) for bit in bits),
        "flips": flips,
        "wall_time_seconds": time.perf_counter() - started,
        "runtime_type": "measured",
    }


def simulated_annealing(
    graph: nx.Graph,
    seed: int,
    iterations_per_node: int = 20,
) -> dict[str, Any]:
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    nodes = graph.number_of_nodes()
    neighbors = [list(graph.neighbors(node)) for node in range(nodes)]
    bits = rng.integers(0, 2, size=nodes, dtype=np.int8)
    current = cut_value(graph, bits)
    best = current
    best_bits = bits.copy()
    degree_mean = 2.0 * graph.number_of_edges() / max(nodes, 1)
    temperature_start = max(1.0, degree_mean)
    iterations = iterations_per_node * nodes
    for iteration in range(iterations):
        fraction = iteration / max(iterations - 1, 1)
        temperature = temperature_start * (1e-3**fraction)
        node = int(rng.integers(nodes))
        delta = sum(
            1 if bits[node] == bits[other] else -1
            for other in neighbors[node]
        )
        if delta > 0 or rng.random() < np.exp(delta / temperature):
            bits[node] = 1 - bits[node]
            current += delta
            if current > best:
                best = current
                best_bits = bits.copy()
    return {
        "best_cut": int(best),
        "best_bitstring": "".join(str(int(bit)) for bit in best_bits),
        "iterations": iterations,
        "wall_time_seconds": time.perf_counter() - started,
        "runtime_type": "measured",
    }


def goemans_williamson(
    graph: nx.Graph,
    shots: int,
    seed: int,
    max_sdp_nodes: int = 200,
) -> dict[str, Any]:
    nodes = graph.number_of_nodes()
    if nodes > max_sdp_nodes:
        return {
            "status": "not_run",
            "reason": (
                f"dense SDP is capped at {max_sdp_nodes} nodes to bound memory "
                "and cubic solver work"
            ),
        }
    started = time.perf_counter()
    matrix = cp.Variable((nodes, nodes), symmetric=True)
    edge_terms = [1.0 - matrix[u, v] for u, v in graph.edges()]
    objective = cp.Maximize(0.5 * cp.sum(cp.hstack(edge_terms)))
    problem = cp.Problem(objective, [matrix >> 0, cp.diag(matrix) == 1])
    problem.solve(solver="SCS", eps=1e-4, max_iters=5000, verbose=False)
    if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or matrix.value is None:
        raise RuntimeError(f"Goemans-Williamson SDP failed: {problem.status}")
    solution = (matrix.value + matrix.value.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(solution)
    embedding = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))
    rng = np.random.default_rng(seed)
    chunk_size = max(1, min(shots, 1_000_000 // nodes))
    total_cut = 0
    best_cut = -1
    best_bitstring = ""
    for offset in range(0, shots, chunk_size):
        size = min(chunk_size, shots - offset)
        directions = rng.standard_normal((size, nodes))
        projections = directions @ embedding.T
        cuts = projections >= 0
        cut_values = np.zeros(size, dtype=np.int32)
        for u, v in graph.edges():
            cut_values += cuts[:, u] != cuts[:, v]
        total_cut += int(cut_values.sum())
        best_index = int(np.argmax(cut_values))
        if int(cut_values[best_index]) > best_cut:
            best_cut = int(cut_values[best_index])
            best_bitstring = "".join(str(int(bit)) for bit in cuts[best_index])
    return {
        "status": "complete",
        "best_cut": best_cut,
        "mean_cut": total_cut / shots,
        "roundings": shots,
        "sdp_value": float(problem.value),
        "solver": "SCS",
        "best_bitstring": best_bitstring,
        "wall_time_seconds": time.perf_counter() - started,
    }


def run_classical_baselines(
    graph: nx.Graph,
    seeds: list[int],
    random_samples: int,
    include_goemans_williamson: bool = True,
) -> dict[str, Any]:
    if not seeds:
        raise ValueError("at least one classical seed is required")
    if random_samples <= 0:
        raise ValueError("random_samples must be positive")
    overall_started = time.perf_counter()
    exact = brute_force_maxcut(graph)
    methods: dict[str, list[dict[str, Any]]] = {
        "uniform_random": [],
        "greedy_local_search": [],
        "simulated_annealing": [],
        "goemans_williamson": [],
    }
    for seed in seeds:
        methods["uniform_random"].append(uniform_random(graph, random_samples, seed))
        methods["greedy_local_search"].append(greedy_local_search(graph, seed))
        methods["simulated_annealing"].append(simulated_annealing(graph, seed))
        if include_goemans_williamson:
            methods["goemans_williamson"].append(
                goemans_williamson(graph, random_samples, seed)
            )
    optimum = exact.get("best_cut")
    summaries = {}
    for name, replicates in methods.items():
        if not replicates:
            summaries[name] = {"status": "not_run", "reason": "disabled"}
            continue
        if replicates[0].get("status") == "not_run":
            summaries[name] = replicates[0]
            continue
        cuts = [item["best_cut"] for item in replicates]
        mean_values = [
            item["mean_cut"] for item in replicates if "mean_cut" in item
        ]
        summaries[name] = {
            "status": "complete",
            "runtime_type": "measured",
            "best_cut_median": float(np.median(cuts)),
            "best_cut_min": int(min(cuts)),
            "best_cut_max": int(max(cuts)),
            "mean_cut_median_across_seeds": (
                float(np.median(mean_values)) if mean_values else float(np.mean(cuts))
            ),
            "mean_cut_across_seeds": (
                float(np.mean(mean_values)) if mean_values else float(np.mean(cuts))
            ),
            "approximation_ratio_median": (
                float(np.median(cuts) / optimum) if optimum else 1.0
            ),
            "seeds": seeds,
            "per_seed": replicates,
        }
    return {
        "exact": exact,
        "methods": summaries,
        "random_sample_budget": random_samples,
        "runtime_seconds": time.perf_counter() - overall_started,
        "runtime_type": "measured",
    }
