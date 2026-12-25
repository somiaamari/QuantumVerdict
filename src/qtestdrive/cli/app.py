import json
import platform
import time
from pathlib import Path
from typing import Any

import typer

from qtestdrive.classical.baselines import (
    generate_graph as generate_classical_graph,
)
from qtestdrive.classical.baselines import (
    run_classical_baselines,
)
from qtestdrive.crossover import run_scaling
from qtestdrive.fault_tolerant import estimate_resources, sensitivity_analysis
from qtestdrive.hardware.backends import available_hardware
from qtestdrive.metrics.circuit_metrics import circuit_metrics, summarize_metrics
from qtestdrive.problems.maxcut import (
    MaxCut,
    generate_3_regular_graph,
    generate_er_graph,
)
from qtestdrive.report.outputs import write_outputs
from qtestdrive.simulation.runner import simulate_hardware_fit
from qtestdrive.transpile.runner import count_two_qubit_swaps, transpile_for_hardware

app = typer.Typer(help="QTestDrive: local quantum/classical test drives")


def _parse_seeds(value: str, option_name: str) -> list[int]:
    try:
        seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise typer.BadParameter(f"{option_name} must be comma-separated integers") from error
    if not seeds:
        raise typer.BadParameter(f"{option_name} must include at least one seed")
    return seeds


def _make_maxcut(
    nodes: int,
    p: int,
    seed: int,
    graph_type: str,
    probability: float,
) -> MaxCut:
    if graph_type == "3_regular":
        graph = generate_3_regular_graph(nodes, seed)
    elif graph_type == "er":
        graph = generate_er_graph(nodes, seed, probability)
    else:
        raise typer.BadParameter("graph-type must be '3_regular' or 'er'")
    return MaxCut(graph, p=p, seed=seed, generator=graph_type)


def _run_fit(
    problem: MaxCut,
    transpiler_seeds: list[int],
    selected_hardware: list[str] | None = None,
) -> dict[str, Any]:
    optimization = problem.optimize(cache_path="results/angle_cache.json")
    logical = problem.logical_circuit()
    hardware_items = available_hardware(problem.graph_data.number_of_nodes())
    if selected_hardware is not None:
        missing = set(selected_hardware) - {item.name for item in hardware_items}
        if missing:
            raise typer.BadParameter(
                "unknown hardware name(s): " + ", ".join(sorted(missing))
            )
        hardware_items = [
            item for item in hardware_items if item.name in selected_hardware
        ]
    all_to_all = next(
        item for item in hardware_items if item.name == "synthetic_all_to_all"
    )
    baseline = transpile_for_hardware(logical, all_to_all, transpiler_seeds[0])
    all_to_all_two_qubit_count = circuit_metrics(
        baseline.circuit,
        all_to_all,
        all_to_all_two_qubit_count=0,
    ).two_qubit_gate_count

    hardware_rows = []
    for hardware in hardware_items:
        seed_metrics = []
        swap_counts = []
        transpile_times = []
        for transpiler_seed in transpiler_seeds:
            started = time.perf_counter()
            transpiled = transpile_for_hardware(
                logical, hardware, transpiler_seed
            )
            transpile_times.append(time.perf_counter() - started)
            metrics = circuit_metrics(
                transpiled.circuit,
                hardware,
                all_to_all_two_qubit_count,
            )
            seed_metrics.append((transpiler_seed, metrics))
            swap_counts.append(count_two_qubit_swaps(transpiled.circuit))
        hardware_rows.append(
            {
                "hardware": hardware.name,
                "hardware_kind": hardware.kind,
                "num_physical_qubits": hardware.num_qubits,
                "two_qubit_swap_count_median": float(
                    sum(swap_counts) / len(swap_counts)
                ),
                "transpilation_runtime_seconds_median": float(
                    sorted(transpile_times)[len(transpile_times) // 2]
                ),
                **summarize_metrics(seed_metrics),
            }
        )
    return {
        "config": {
            "problem": "MaxCut",
            "nodes": problem.graph_data.number_of_nodes(),
            "p": problem.p,
            "graph_seed": problem.seed,
            "graph_generator": problem.generator,
            "edges": problem.graph_data.number_of_edges(),
            "transpiler_seeds": transpiler_seeds,
            "optimization_method": optimization["convergence_report"]["optimizer"],
            "optimizer_version": optimization["convergence_report"][
                "optimizer_version"
            ],
            "platform": platform.platform(),
        },
        "problem": {**problem.metadata(), **optimization},
        "hardware": hardware_rows,
    }


def _write_progress(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _selected_hardware(
    nodes: int,
    names: str,
) -> list[str]:
    selected = [item.strip() for item in names.split(",") if item.strip()]
    if not selected:
        raise typer.BadParameter("hardware must include at least one name")
    available = {hardware.name for hardware in available_hardware(nodes)}
    missing = set(selected) - available
    if missing:
        raise typer.BadParameter(
            "unknown hardware name(s): " + ", ".join(sorted(missing))
        )
    return selected


def _run_noisy(
    nodes: int,
    p: int,
    seed: int,
    graph_type: str,
    probability: float,
    simulation_seeds: list[int],
    shots: int,
    calibration_shots: int,
    max_active_qubits: int,
    hardware_names: str,
) -> dict[str, Any]:
    if nodes > 20:
        selected = [item.strip() for item in hardware_names.split(",") if item.strip()]
        known_hardware = {
            "synthetic_line",
            "synthetic_ring",
            "synthetic_grid",
            "synthetic_heavy_hex",
            "synthetic_all_to_all",
            "fake_sherbrooke",
            "fake_kolkata",
        }
        missing = set(selected) - known_hardware
        if not selected or missing:
            raise typer.BadParameter(
                "unknown or empty hardware selection: "
                + ", ".join(sorted(missing or {"no hardware selected"}))
            )
        return {
            "config": {
                "command": "noisy",
                "problem": "MaxCut",
                "nodes": nodes,
                "p": p,
                "graph_seed": seed,
                "graph_generator": graph_type,
                "simulation_seeds": simulation_seeds,
                "shots_per_seed": shots,
                "max_active_physical_qubits": max_active_qubits,
                "maximum_simulatable_node_count": 20,
            },
            "problem": {"nodes": nodes, "graph_generator": graph_type},
            "hardware": [
                {
                    "hardware": name,
                    "status": "not_simulated",
                    "reason": (
                        "QAOA exact statevector and circuit simulation are capped "
                        "at 20 nodes / active qubits"
                    ),
                    "largest_simulated_node_count": None,
                    "maximum_simulatable_node_count": 20,
                    "max_active_physical_qubits": max_active_qubits,
                }
                for name in selected
            ],
        }
    problem = _make_maxcut(nodes, p, seed, graph_type, probability)
    optimization = problem.optimize(cache_path="results/angle_cache.json")
    selected = _selected_hardware(nodes, hardware_names)
    results = [
        simulate_hardware_fit(
            problem,
            hardware,
            simulation_seeds,
            shots,
            max_active_qubits,
            calibration_shots,
        )
        for hardware in available_hardware(nodes)
        if hardware.name in selected
    ]
    return {
        "config": {
            "command": "noisy",
            "problem": "MaxCut",
            "nodes": nodes,
            "p": p,
            "graph_seed": seed,
            "graph_generator": graph_type,
            "er_probability": probability if graph_type == "er" else None,
            "simulation_seeds": simulation_seeds,
            "shots_per_seed": shots,
            "readout_calibration_shots_per_preparation": calibration_shots,
            "max_active_physical_qubits": max_active_qubits,
            "optimization_method": optimization["convergence_report"]["optimizer"],
            "optimizer_version": optimization["convergence_report"][
                "optimizer_version"
            ],
        },
        "problem": {**problem.metadata(), **optimization},
        "hardware": results,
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
    seeds = _parse_seeds(transpiler_seeds, "transpiler-seeds")
    problem = _make_maxcut(nodes, p, seed, graph_type, probability)
    payload = _run_fit(problem, seeds)
    payload["config"]["command"] = "fit"
    paths = write_outputs(payload)
    _echo_paths(paths)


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
    sweep_config = {
        "command": "sweep",
        "problem": "MaxCut",
        "graph_generator": graph_type,
        "graph_seed": seed,
        "p": p,
        "start": start,
        "end": end,
        "step": step,
        "transpiler_seeds": [11, 22, 33],
    }
    checkpoint_path = Path("results/.sweep-checkpoint.json")
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        sweep_payload = (
            checkpoint
            if checkpoint.get("config") == sweep_config
            else {"config": sweep_config, "runs": [], "hardware": []}
        )
    else:
        sweep_payload = {"config": sweep_config, "runs": [], "hardware": []}
    complete_nodes = {
        int(run["config"]["nodes"]) for run in sweep_payload["runs"]
    }
    for nodes in range(start, end + 1, step):
        if graph_type == "3_regular" and nodes % 2:
            continue
        if nodes in complete_nodes:
            continue
        problem = _make_maxcut(nodes, p, seed, graph_type, 0.35)
        run = _run_fit(problem, [11, 22, 33])
        optimum = run["problem"]["brute_force_max_cut"]
        optimized_ratio = (
            run["problem"]["optimized_mean_cut"] / optimum if optimum else 1.0
        )
        for row in run["hardware"]:
            row["optimized_mean_cut"] = run["problem"]["optimized_mean_cut"]
            row["qaoa_approximation_ratio"] = optimized_ratio
        sweep_payload["runs"].append(run)
        for row in run["hardware"]:
            sweep_payload["hardware"].append({"nodes": nodes, **row})
        _write_progress(checkpoint_path, sweep_payload)
    paths = write_outputs(sweep_payload)
    checkpoint_path.unlink(missing_ok=True)
    _echo_paths(paths)


@app.command("noisy")
def noisy(
    nodes: int = typer.Option(8, min=4, max=5000),
    p: int = typer.Option(1, min=1, max=3),
    seed: int = typer.Option(42),
    graph_type: str = typer.Option("3_regular", "--graph-type"),
    probability: float = typer.Option(0.35, min=0.01, max=0.99),
    simulation_seeds: str = typer.Option("1,2,3"),
    shots: int = typer.Option(512, min=1, max=100000),
    calibration_shots: int = typer.Option(128, min=1, max=100000),
    max_active_qubits: int = typer.Option(20, min=4, max=20),
    hardware: str = typer.Option("synthetic_all_to_all,fake_kolkata"),
) -> None:
    payload = _run_noisy(
        nodes,
        p,
        seed,
        graph_type,
        probability,
        _parse_seeds(simulation_seeds, "simulation-seeds"),
        shots,
        calibration_shots,
        max_active_qubits,
        hardware,
    )
    paths = write_outputs(payload)
    _echo_paths(paths)


@app.command("classical")
def classical(
    nodes: int = typer.Option(20, min=4, max=5000),
    seed: int = typer.Option(42),
    graph_type: str = typer.Option("3_regular", "--graph-type"),
    probability: float | None = typer.Option(None, min=0.01, max=0.99),
    seeds: str = typer.Option("1,2,3"),
    samples: int = typer.Option(512, min=1, max=100000),
) -> None:
    parsed_seeds = _parse_seeds(seeds, "seeds")
    graph = generate_classical_graph(
        nodes,
        graph_type,
        seed,
        probability if graph_type == "er" else None,
    )
    baseline = run_classical_baselines(graph, parsed_seeds, samples)
    payload = {
        "config": {
            "command": "classical",
            "problem": "MaxCut",
            "nodes": nodes,
            "graph_seed": seed,
            "graph_generator": graph_type,
            "edge_probability": graph.graph.get("probability"),
            "repetition_seeds": parsed_seeds,
            "uniform_random_samples_per_seed": samples,
            "gw_sdp_dependency": "cvxpy==1.7.3",
        },
        "problem": {
            "nodes": nodes,
            "edges": graph.number_of_edges(),
            "graph_generator": graph_type,
        },
        "classical": baseline,
        "hardware": [],
    }
    paths = write_outputs(payload)
    _echo_paths(paths)


@app.command("compare")
def compare(
    nodes: int = typer.Option(8, min=4, max=20),
    p: int = typer.Option(1, min=1, max=3),
    seed: int = typer.Option(42),
    graph_type: str = typer.Option("3_regular", "--graph-type"),
    probability: float = typer.Option(0.35, min=0.01, max=0.99),
    simulation_seeds: str = typer.Option("1,2,3"),
    shots: int = typer.Option(512, min=1, max=100000),
    calibration_shots: int = typer.Option(128, min=1, max=100000),
    hardware: str = typer.Option("synthetic_all_to_all,fake_kolkata"),
) -> None:
    started = time.perf_counter()
    parsed_seeds = _parse_seeds(simulation_seeds, "simulation-seeds")
    noisy_payload = _run_noisy(
        nodes,
        p,
        seed,
        graph_type,
        probability,
        parsed_seeds,
        shots,
        calibration_shots,
        20,
        hardware,
    )
    hardware_rows = noisy_payload["hardware"]
    problem_data = noisy_payload["problem"]
    graph = _make_maxcut(nodes, p, seed, graph_type, probability).graph_data
    classical = run_classical_baselines(
        graph,
        parsed_seeds,
        random_samples=shots,
    )
    optimization_runtime = problem_data["optimization_runtime_seconds"]
    for row in hardware_rows:
        if row["status"] == "simulated":
            row["qaoa_total_execution_wall_seconds"] = (
                optimization_runtime
                + row["transpilation_runtime_seconds"]
                + row["simulation_runtime_seconds"]
                + row["readout_mitigated"]["runtime_seconds"]
                + row["zero_noise_extrapolation"]["runtime_seconds"]
                + row["pauli_twirling"]["runtime_seconds"]
            )
            total_shots = (
                shots * len(parsed_seeds)
                + row["readout_mitigated"]["calibration_shots"]
                + row["zero_noise_extrapolation"]["extra_shots"]
                + row["pauli_twirling"]["extra_shots"]
            )
            row["qaoa_total_shots_including_mitigation"] = total_shots
            base_duration = row.get("estimated_circuit_duration_ns")
            calibration_duration = row["readout_mitigated"].get(
                "estimated_calibration_duration_ns"
            )
            folded_duration = row["zero_noise_extrapolation"].get(
                "estimated_folded_circuit_duration_ns"
            )
            twirled_duration = row["pauli_twirling"].get(
                "estimated_mean_circuit_duration_ns"
            )
            if all(
                value is not None
                for value in (
                    base_duration,
                    calibration_duration,
                    folded_duration,
                    twirled_duration,
                )
            ):
                row["estimated_hardware_time_ns_for_shots"] = (
                    base_duration * shots * len(parsed_seeds)
                    + calibration_duration
                    + folded_duration
                    * row["zero_noise_extrapolation"]["extra_shots"]
                    + twirled_duration * row["pauli_twirling"]["extra_shots"]
                )
            else:
                row["estimated_hardware_time_ns_for_shots"] = None
    comparisons = []
    for row in hardware_rows:
        if row["status"] != "simulated":
            continue
        comparison_row = {
                "hardware": row["hardware"],
                "qaoa_noisy_expected_cut": row["noisy"]["expected_cut"],
                "qaoa_noisy_best_sampled_cut_median": row["noisy"][
                    "best_sampled_cut_median"
                ],
                "qaoa_noisy_best_sampled_cut_min": row["noisy"][
                    "best_sampled_cut_min"
                ],
                "qaoa_noisy_best_sampled_cut_max": row["noisy"][
                    "best_sampled_cut_max"
                ],
                "qaoa_total_execution_wall_seconds": row[
                    "qaoa_total_execution_wall_seconds"
                ],
                "qaoa_total_execution_runtime_type": "measured_simulator_software",
                "qaoa_total_shots_including_mitigation": row[
                    "qaoa_total_shots_including_mitigation"
                ],
                "estimated_hardware_time_ns_for_shots": row[
                    "estimated_hardware_time_ns_for_shots"
                ],
                "estimated_hardware_time_runtime_type": "modeled",
            }
        for method, result in classical["methods"].items():
            if result.get("status") == "complete":
                comparison_row[f"classical_{method}_best_cut_median"] = result[
                    "best_cut_median"
                ]
                comparison_row[f"classical_{method}_best_cut_max"] = result[
                    "best_cut_max"
                ]
                comparison_row[f"classical_{method}_mean_cut_across_seeds"] = result[
                    "mean_cut_across_seeds"
                ]
        comparisons.append(comparison_row)
    payload = {
        "config": {
            **noisy_payload["config"],
            "command": "compare",
            "simulation_seeds": parsed_seeds,
            "shots_per_seed": shots,
            "classical_random_samples_per_seed": shots,
        },
        "problem": problem_data,
        "hardware": hardware_rows,
        "classical": classical,
        "comparisons": comparisons,
        "overall_wall_time_seconds": time.perf_counter() - started,
    }
    paths = write_outputs(payload)
    _echo_paths(paths)


@app.command("estimate")
def estimate(
    nodes: int = typer.Option(10, min=4, max=5000),
    p: int = typer.Option(1, min=1, max=3),
    seed: int = typer.Option(42),
    graph_type: str = typer.Option("3_regular", "--graph-type"),
    probability: float = typer.Option(0.35, min=0.01, max=0.99),
    shots: int = typer.Option(1024, min=1, max=100000),
    scenario: str = typer.Option("middle"),
    factory_count: int | None = typer.Option(None, min=1, max=100),
) -> None:
    problem = _make_maxcut(nodes, p, seed, graph_type, probability)
    if nodes > 20:
        raise typer.BadParameter(
            "fault-tolerant estimate currently accepts logical circuit sizes through 20 nodes"
        )
    optimization = problem.optimize(cache_path="results/angle_cache.json")
    estimate_payload = estimate_resources(
        nodes,
        problem.logical_circuit(),
        shots=shots,
        scenario=scenario,
        factory_count=factory_count,
    )
    estimate_payload["optimization_wall_seconds"] = float(
        optimization["optimization_runtime_seconds"]
    )
    estimate_payload["optimization_runtime_type"] = "measured_software"
    estimate_payload["total_runtime_with_angle_optimization_seconds"] = (
        estimate_payload["all_shots_runtime_seconds"]
        + float(optimization["optimization_runtime_seconds"])
    )
    estimate_payload["total_runtime_with_angle_optimization_type"] = (
        "modeled_quantum_execution_plus_measured_software_optimization"
    )
    estimate_payload["sensitivity"] = sensitivity_analysis(
        nodes,
        problem.logical_circuit(),
        shots=shots,
        base_scenario=scenario,
    )
    payload = {
        "config": {
            "command": "estimate",
            "problem": "MaxCut",
            "nodes": nodes,
            "p": p,
            "graph_seed": seed,
            "graph_generator": graph_type,
            "shots": shots,
            "scenario": scenario,
        },
        "problem": {**problem.metadata(), **optimization},
        "hardware": [],
        "fault_tolerant_estimate": estimate_payload,
    }
    paths = write_outputs(payload)
    _echo_paths(paths)


@app.command("crossover")
def crossover(
    sizes: str = typer.Option("10,20,50,100,200,500,1000"),
    seed: int = typer.Option(42),
    graph_type: str = typer.Option("3_regular", "--graph-type"),
    classical_seeds: str = typer.Option("1,2,3"),
    shots: int = typer.Option(512, min=1, max=100000),
    scenario: str = typer.Option("middle"),
) -> None:
    try:
        parsed_sizes = [int(value.strip()) for value in sizes.split(",") if value.strip()]
    except ValueError as error:
        raise typer.BadParameter("sizes must be comma-separated integers") from error
    parsed_classical_seeds = _parse_seeds(classical_seeds, "classical-seeds")
    crossover_payload = run_scaling(
        parsed_sizes,
        graph_type,
        seed,
        parsed_classical_seeds,
        shots,
        scenario,
    )
    payload = {
        "config": {
            **crossover_payload["config"],
            "command": "crossover",
        },
        "problem": {"name": "MaxCut", "generator": graph_type},
        "hardware": [],
        "fault_tolerant_estimate": {
            "crossover_scaling": crossover_payload,
        },
        "classical": {
            "scaling_rows": crossover_payload["rows"],
            "scaling_fit": crossover_payload["classical_scaling_fit"],
        },
        "comparisons": [],
    }
    paths = write_outputs(payload)
    _echo_paths(paths)


def _echo_paths(paths: dict[str, str]) -> None:
    typer.echo(f"JSON: {paths['json']}")
    typer.echo(f"CSV: {paths['csv']}")
    typer.echo(f"Plot: {paths['plot']}")
    typer.echo(f"Summary: {paths['summary']}")
