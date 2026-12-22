import networkx as nx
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


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_maxcut_cost_matches_brute_force(seed):
    graph = generate_er_graph(6, seed, probability=0.4)
    problem = MaxCut(graph, p=1, seed=seed, generator="er")
    brute_cost, bitstring = problem.brute_force()
    assert brute_cost == max(problem.cost(f"{x:06b}") for x in range(64))
    assert len(bitstring) == 6
