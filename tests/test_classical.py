import networkx as nx

from qtestdrive.classical.baselines import run_classical_baselines


def test_classical_methods_are_seeded_and_within_exact_optimum():
    graph = nx.random_regular_graph(3, 8, seed=19)
    first = run_classical_baselines(graph, [3, 8], random_samples=64)
    second = run_classical_baselines(graph, [3, 8], random_samples=64)
    optimum = first["exact"]["best_cut"]
    assert first["runtime_type"] == "measured"
    assert all(
        result["runtime_type"] == "measured"
        for result in first["methods"].values()
        if result["status"] == "complete"
    )

    assert first["methods"]["uniform_random"]["per_seed"][0]["best_cut"] == (
        second["methods"]["uniform_random"]["per_seed"][0]["best_cut"]
    )
    for method in first["methods"].values():
        if method["status"] != "complete":
            continue
        assert method["best_cut_max"] <= optimum
        assert all(result["best_cut"] <= optimum for result in method["per_seed"])
