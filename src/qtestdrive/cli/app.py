import platform

import numpy as np
import typer

from qtestdrive.hardware.backends import available_hardware
from qtestdrive.metrics.circuit_metrics import circuit_metrics, summarize_metrics
from qtestdrive.problems.maxcut import (
    MaxCut,
    generate_3_regular_graph,
    generate_er_graph,
)
from qtestdrive.report.outputs import write_outputs
from qtestdrive.transpile.runner import count_two_qubit_swaps, transpile_for_hardware

app = typer.Typer(help="QTestDrive Phase 1: hardware fit for quantum programs")


def _run(
    nodes: int,
    p: int,
    seed: int,
    graph_type: str,
    probability: float,
    transpiler_seeds: list[int],
    hardware_names: list[str] | None = None,
) -> dict:
    if graph_type == "3_regular":
        graph = generate_3_regular_graph(nodes, seed)
    elif graph_type == "er":
        graph = generate_er_graph(nodes, seed, probability)
    else:
        raise typer.BadParameter("graph-type must be '3_regular' or 'er'")

    problem = MaxCut(graph, p=p, seed=seed, generator=graph_type)
    optimization = problem.optimize()
    logical = problem.logical_circuit()

    hardware_rows = []
    hardware_items = available_hardware(nodes)
    if hardware_names is not None:
        hardware_items = [
            item for item in hardware_items if item.name in hardware_names
        ]
    all_to_all = next(
        item for item in hardware_items if item.name == "synthetic_all_to_all"
    )
    all_to_all_seed = transpiler_seeds[0]
    all_to_all_circuit = transpile_for_hardware(
        logical, all_to_all, all_to_all_seed
    ).circuit
    all_to_all_metrics = circuit_metrics(
        all_to_all_circuit, all_to_all, all_to_all_two_qubit_count=0
    )
    all_to_all_two_qubit_count = all_to_all_metrics.two_qubit_gate_count

    for hardware in hardware_items:
        seed_metrics = []
        swap_counts = []
        for transpiler_seed in transpiler_seeds:
            result = transpile_for_hardware(logical, hardware, transpiler_seed)
            metrics = circuit_metrics(
                result.circuit,
                hardware,
                all_to_all_two_qubit_count,
            )
            seed_metrics.append((transpiler_seed, metrics))
            swap_counts.append(count_two_qubit_swaps(result.circuit))
        summary = summarize_metrics(seed_metrics)
        hardware_rows.append(
            {
                "hardware": hardware.name,
                "hardware_kind": hardware.kind,
                "num_physical_qubits": hardware.num_qubits,
                "two_qubit_swap_count_median": sum(swap_counts) / len(swap_counts),
                **summary,
            }
        )

    return {
        "schema_version": "pending",
        "config": {
            "problem": "MaxCut",
            "nodes": nodes,
            "p": p,
            "graph_seed": seed,
            "graph_generator": graph_type,
            "er_probability": probability if graph_type == "er" else None,
            "transpiler_seeds": transpiler_seeds,
            "optimization": "noiseless Statevector with differential evolution plus Nelder-Mead",
            "platform": platform.platform(),
        },
        "problem": {
            **problem.metadata(),
            **optimization,
            "nodes": nodes,
        },
        "hardware": hardware_rows,
    }


def _run_sweep_point(
    nodes: int,
    p: int,
    seed: int,
    graph_type: str,
) -> dict:
    graph = (
        generate_3_regular_graph(nodes, seed)
        if graph_type == "3_regular"
        else generate_er_graph(nodes, seed, 0.35)
    )
    problem = MaxCut(graph, p=p, seed=seed, generator=graph_type)
    problem.angles = np.full(2 * p, 0.25)
    logical = problem.logical_circuit()
    hardware_items = [
        item
        for item in available_hardware(nodes)
        if item.name.startswith("synthetic_")
    ]
    all_to_all = next(
        item for item in hardware_items if item.name == "synthetic_all_to_all"
    )
    all_to_all_circuit = transpile_for_hardware(logical, all_to_all, 11).circuit
    all_to_all_count = circuit_metrics(
        all_to_all_circuit,
        all_to_all,
        all_to_all_two_qubit_count=0,
    ).two_qubit_gate_count
    hardware_rows = []
    for hardware in hardware_items:
        measurements = []
        for transpiler_seed in (11, 22, 33):
            transpiled = transpile_for_hardware(
                logical, hardware, transpiler_seed
            ).circuit
            measurements.append(
                (
                    transpiler_seed,
                    circuit_metrics(
                        transpiled,
                        hardware,
                        all_to_all_count,
                    ),
                )
            )
        hardware_rows.append(
            {"hardware": hardware.name, "hardware_kind": hardware.kind,
             "num_physical_qubits": hardware.num_qubits,
             **summarize_metrics(measurements)}
        )
    return {
        "config": {
            "problem": "MaxCut",
            "nodes": nodes,
            "p": p,
            "graph_seed": seed,
            "graph_generator": graph_type,
            "angle_mode": "representative_frozen_angles_for_sweep",
            "angles": [0.25] * (2 * p),
            "transpiler_seeds": [11, 22, 33],
        },
        "hardware": hardware_rows,
    }


@app.command("fit")
def fit(
    nodes: int = typer.Option(10, min=4, max=20),
    p: int = typer.Option(1, min=1, max=3),
    seed: int = typer.Option(42),
    graph_type: str = typer.Option("3_regular", "--graph-type"),
    probability: float = typer.Option(0.35, min=0.01, max=0.99),
    transpiler_seeds: str = typer.Option("11,22,33"),
) -> None:
    seeds = [int(value.strip()) for value in transpiler_seeds.split(",") if value.strip()]
    if not seeds:
        raise typer.BadParameter("at least one transpiler seed is required")
    payload = _run(nodes, p, seed, graph_type, probability, seeds)
    paths = write_outputs(payload)
    typer.echo(f"JSON: {paths['json']}")
    typer.echo(f"CSV: {paths['csv']}")
    typer.echo(f"Plot: {paths['plot']}")
    typer.echo(f"Summary: {paths['summary']}")


@app.command("sweep")
def sweep(
    start: int = typer.Option(4, min=4, max=20),
    end: int = typer.Option(20, min=4, max=20),
    step: int = typer.Option(2, min=1),
    p: int = typer.Option(1, min=1, max=3),
    seed: int = typer.Option(42),
    graph_type: str = typer.Option("3_regular", "--graph-type"),
) -> None:
    if start > end:
        raise typer.BadParameter("start must not exceed end")
    sweep_payload = {
        "config": {
            "problem": "MaxCut",
            "graph_generator": graph_type,
            "graph_seed": seed,
            "p": p,
            "start": start,
            "end": end,
            "step": step,
            "transpiler_seeds": [11, 22, 33],
        },
        "runs": [],
        "hardware": [],
    }
    for nodes in range(start, end + 1, step):
        if graph_type == "3_regular" and nodes % 2:
            continue
        run = _run_sweep_point(nodes, p, seed, graph_type)
        sweep_payload["runs"].append(run)
        for row in run["hardware"]:
            sweep_payload["hardware"].append({"nodes": nodes, **row})
    paths = write_outputs(sweep_payload)
    typer.echo(f"JSON: {paths['json']}")
    typer.echo(f"CSV: {paths['csv']}")
    typer.echo(f"Plot: {paths['plot']}")
    typer.echo(f"Summary: {paths['summary']}")
