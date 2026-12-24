import json
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

SCHEMA_VERSION = "1.1.0"


def _csv_frame(payload: dict[str, Any]) -> pd.DataFrame:
    hardware = payload.get("hardware", [])
    if hardware and any(
        row.get("status") == "simulated" or "two_qubit_gate_count_median" in row
        for row in hardware
    ):
        return pd.json_normalize(hardware, sep=".")
    if payload.get("comparisons"):
        return pd.json_normalize(payload["comparisons"], sep=".")
    methods = payload.get("classical", {}).get("methods", {})
    if methods:
        rows = []
        for method, result in methods.items():
            row = {"method": method}
            row.update(
                {
                    key: value
                    for key, value in result.items()
                    if key != "per_seed"
                }
            )
            rows.append(row)
        return pd.DataFrame(rows)
    if hardware:
        return pd.json_normalize(hardware, sep=".")
    return pd.DataFrame([payload.get("config", {})])


def _plot_fit_hardware(frame: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    names = frame["hardware"]
    axes[0].bar(names, frame["two_qubit_gate_count_median"])
    axes[0].set_title("Median two-qubit gates")
    axes[0].tick_params(axis="x", rotation=45)
    axes[1].bar(names, frame["estimated_success_probability_median"])
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("Estimated independent-error success")
    axes[1].tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_simulation(rows: list[dict[str, Any]], path: Path) -> None:
    valid = [row for row in rows if row.get("status") == "simulated"]
    if not valid:
        return
    names = [row["hardware"] for row in valid]
    fields = [
        ("ideal_exact", "expected_cut", "Ideal"),
        ("noisy", "expected_cut", "Noisy"),
        ("readout_mitigated", "expected_cut", "Readout corrected"),
        ("zero_noise_extrapolation", "expected_cut", "ZNE"),
        ("pauli_twirling", "expected_cut", "Pauli twirling"),
    ]
    x = np.arange(len(names))
    width = 0.8 / len(fields)
    fig, axis = plt.subplots(figsize=(max(8, len(names) * 1.3), 4.8))
    for index, (outer, inner, label) in enumerate(fields):
        values = [row.get(outer, {}).get(inner) for row in valid]
        axis.bar(x + (index - (len(fields) - 1) / 2) * width, values, width, label=label)
    axis.set_xticks(x, names, rotation=35, ha="right")
    axis.set_ylabel("Expected cut")
    axis.set_title("Ideal, noisy, and mitigated MaxCut quality")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_quality_size(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows or "nodes" not in rows[0]:
        return
    frame = pd.DataFrame(rows)
    quality_key = next(
        (
            key
            for key in ("qaoa_approximation_ratio", "approximation_ratio")
            if key in frame.columns
        ),
        None,
    )
    if quality_key is None:
        return
    fig, axis = plt.subplots(figsize=(8, 4.8))
    for hardware, subset in frame.groupby("hardware"):
        axis.plot(
            subset["nodes"],
            subset[quality_key],
            marker="o",
            label=hardware,
        )
    axis.set_xlabel("Graph nodes")
    axis.set_ylabel("Approximation ratio")
    axis.set_ylim(0.0, 1.05)
    axis.set_title("QAOA quality by graph size")
    axis.legend(fontsize="small", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_classical_quantum_time(payload: dict[str, Any], path: Path) -> None:
    methods = payload.get("classical", {}).get("methods", {})
    comparisons = payload.get("comparisons", [])
    labels = []
    runtimes = []
    for name, result in methods.items():
        per_seed = result.get("per_seed", [])
        elapsed = [item["wall_time_seconds"] for item in per_seed if "wall_time_seconds" in item]
        if elapsed:
            labels.append(name.replace("_", " "))
            runtimes.append(float(np.median(elapsed)))
    for row in comparisons:
        labels.append(f"QAOA sim ({row['hardware']})")
        runtimes.append(float(row["qaoa_total_execution_wall_seconds"]))
    if not labels:
        return
    fig, axis = plt.subplots(figsize=(max(8, len(labels) * 1.15), 4.8))
    axis.bar(labels, runtimes)
    axis.set_yscale("log")
    axis.set_ylabel("Measured wall time (seconds, log scale)")
    axis.set_title("Classical baselines vs QAOA simulation time")
    axis.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _summary_markdown(payload: dict[str, Any], frame: pd.DataFrame) -> str:
    command = payload.get("config", {}).get("command", "fit")
    lines = [
        f"# QTestDrive {command.title()} Results",
        "",
        f"- Generated: {payload['generated_at']}",
        f"- Schema: {payload['schema_version']}",
        f"- Problem: {payload.get('config', {}).get('problem', 'MaxCut')}",
    ]
    if payload.get("config", {}).get("nodes") is not None:
        lines.append(f"- Nodes: {payload['config']['nodes']}")
    if payload.get("config", {}).get("p") is not None:
        lines.append(f"- QAOA depth: p={payload['config']['p']}")
    if not frame.empty:
        lines.extend(["", "## CSV overview", "", _markdown_table(frame)])
    if payload.get("classical", {}).get("methods"):
        lines.extend(["", "## Classical methods", ""])
        for name, result in payload["classical"]["methods"].items():
            lines.append(f"- **{name}**: {json.dumps(result, default=str)}")
    if payload.get("comparisons"):
        lines.extend(["", "## Comparison notes", ""])
        lines.append(
            "Classical random sampling uses the same sample count per seed as "
            "the QAOA runs. QAOA software time includes angle optimization, "
            "transpilation, noisy shots, calibration, ZNE, and Pauli-twirling shots."
        )
        lines.append(
            "Estimated hardware time is separately labelled and excludes queue, "
            "job setup, and calibration-service overhead."
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Synthetic values are assumptions; fake-backend data are local snapshots.",
            "- Mitigation can increase variance or make a metric worse; estimates are not clipped.",
            "- No quantum-advantage or economic verdict is made.",
        ]
    )
    return "\n".join(lines)


def _markdown_table(frame: pd.DataFrame) -> str:
    preview = frame.head(12)
    headers = [str(column) for column in preview.columns]
    rows = [
        [str(value).replace("|", "\\|") for value in row]
        for row in preview.itertuples(index=False, name=None)
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    if len(frame) > len(preview):
        lines.append(f"\nShowing {len(preview)} of {len(frame)} rows.")
    return "\n".join(lines)


def write_outputs(
    payload: dict[str, Any],
    results_dir: str | Path = "results",
) -> dict[str, str]:
    directory = Path(results_dir)
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    stem = f"qtestdrive-{timestamp}"

    payload["schema_version"] = SCHEMA_VERSION
    payload["generated_at"] = datetime.now(UTC).isoformat()
    payload["library_versions"] = {
        package: version(package)
        for package in (
            "qiskit",
            "qiskit-aer",
            "qiskit-ibm-runtime",
            "networkx",
            "numpy",
            "scipy",
            "pandas",
            "matplotlib",
            "cvxpy",
        )
    }

    json_path = directory / f"{stem}.json"
    csv_path = directory / f"{stem}.csv"
    plot_path = directory / f"{stem}-comparison.png"
    summary_path = directory / f"{stem}-summary.md"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)

    frame = _csv_frame(payload)
    frame.to_csv(csv_path, index=False)
    hardware = payload.get("hardware", [])
    if hardware and "two_qubit_gate_count_median" in hardware[0]:
        _plot_fit_hardware(pd.DataFrame(hardware), plot_path)
    elif hardware and "ideal" in hardware[0]:
        _plot_simulation(hardware, plot_path)
    elif payload.get("classical", {}).get("methods"):
        _plot_classical_quantum_time(payload, plot_path)
    else:
        fig, axis = plt.subplots(figsize=(7, 3.5))
        axis.text(0.5, 0.5, "No plottable measurements", ha="center", va="center")
        axis.set_axis_off()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)

    outputs = {
        "json": str(json_path),
        "csv": str(csv_path),
        "plot": str(plot_path),
        "summary": str(summary_path),
    }
    if "nodes" in {key for row in hardware for key in row}:
        quality_path = directory / f"{stem}-quality-vs-size.png"
        _plot_quality_size(hardware, quality_path)
        outputs["quality_plot"] = str(quality_path)
    if hardware and "ideal" in hardware[0]:
        mitigation_path = directory / f"{stem}-ideal-noisy-mitigated.png"
        _plot_simulation(hardware, mitigation_path)
        outputs["mitigation_plot"] = str(mitigation_path)
    if payload.get("classical", {}).get("methods") or payload.get("comparisons"):
        time_path = directory / f"{stem}-classical-quantum-time.png"
        _plot_classical_quantum_time(payload, time_path)
        outputs["time_plot"] = str(time_path)

    summary_path.write_text(_summary_markdown(payload, frame), encoding="utf-8")
    return outputs
