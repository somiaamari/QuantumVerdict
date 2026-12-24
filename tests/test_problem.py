import networkx as nx
import numpy as np
import pytest

from qtestdrive.problems.maxcut import (
    MaxCut,
    generate_3_regular_graph,
    generate_er_graph,
)


def test_graph_reproducibility():
    first = generate_3_regular_graph(6, 42)
    second = generate_3_regular_graph(6, 42)
    er_first = generate_er_graph(8, 42)
    er_second = generate_er_graph(8, 42)
    assert nx.utils.graphs_equal(first, second)
    assert nx.utils.graphs_equal(er_first, er_second)
    assert first.graph["seed"] == 42
    assert er_first.graph["seed"] == 42


def test_graph_generators_validate_size():
    with pytest.raises(ValueError):
        generate_3_regular_graph(3, 42)
    with pytest.raises(ValueError):
        generate_er_graph(21, 42)


@pytest.mark.parametrize("p", [1, 2, 3])
def test_numpy_expectation_matches_qiskit_statevector(p):
    graph = generate_er_graph(6, 73, probability=0.4)
    problem = MaxCut(graph, p=p, seed=73, generator="er")
    angles = np.random.default_rng(3).uniform(
        0.0, 3.141592653589793, 2 * p
    )
    assert problem.expectation_numpy(angles) == pytest.approx(
        problem.expectation_statevector(angles),
        abs=1e-10,
    )


def test_multi_start_optimizer_records_convergence_and_is_reproducible():
    first = MaxCut(generate_er_graph(4, 9), p=1, seed=10, generator="er")
    second = MaxCut(generate_er_graph(4, 9), p=1, seed=10, generator="er")
    result_a = first.optimize()
    result_b = second.optimize()
    assert result_a["angles"] == result_b["angles"]
    assert len(result_a["convergence_report"]["convergence"]) == 4
    assert all(
        "function_evaluations" in item
        for item in result_a["convergence_report"]["convergence"]
    )


def test_optimizer_persistent_cache(tmp_path):
    cache_path = tmp_path / "angles.json"
    first = MaxCut(generate_er_graph(4, 17), p=1, seed=5, generator="er")
    result_first = first.optimize(cache_path)
    second = MaxCut(generate_er_graph(4, 17), p=1, seed=5, generator="er")
    result_second = second.optimize(cache_path)
    assert not result_first["cache_hit"]
    assert result_second["cache_hit"]
    assert result_first["angles"] == result_second["angles"]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_maxcut_cost_matches_brute_force(seed):
    graph = generate_er_graph(6, seed, probability=0.4)
    problem = MaxCut(graph, p=1, seed=seed, generator="er")
    brute_cost, bitstring = problem.brute_force()
    assert brute_cost == max(problem.cost(f"{x:06b}") for x in range(64))
    assert len(bitstring) == 6
