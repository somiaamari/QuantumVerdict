import json
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SCHEMA_VERSION = "1.0.0"


def write_outputs(
    payload: dict,
    results_dir: str | Path = "results",
) -> dict[str, str]:
    directory = Path(results_dir)
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    stem = f"qtestdrive-{timestamp}"

    payload["schema_version"] = SCHEMA_VERSION
    payload["generated_at"] = datetime.now(UTC).isoformat()
    payload["library_versions"] = {
        "qiskit": version("qiskit"),
        "qiskit-aer": version("qiskit-aer"),
        "qiskit-ibm-runtime": version("qiskit-ibm-runtime"),
        "networkx": __import__("networkx").__version__,
        "numpy": __import__("numpy").__version__,
        "pandas": __import__("pandas").__version__,
    }

    json_path = directory / f"{stem}.json"
    csv_path = directory / f"{stem}.csv"
    plot_path = directory / f"{stem}-comparison.png"
    summary_path = directory / f"{stem}-summary.md"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    rows = payload["hardware"]
    frame = pd.DataFrame(rows)
    frame.to_csv(csv_path, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    names = frame["hardware"]
    axes[0].bar(names, frame["two_qubit_gate_count_median"])
    axes[0].set_title("Median two-qubit gates")
    axes[0].tick_params(axis="x", rotation=45)
    axes[1].bar(names, frame["estimated_success_probability_median"])
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("Estimated success probability")
    axes[1].tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    table_source = frame
    if "nodes" in frame.columns:
        largest = frame["nodes"].max()
        table_source = frame.loc[frame["nodes"] == largest]
    table = table_source[
        [
            "hardware",
            "two_qubit_gate_count_median",
            "total_depth_median",
            "routing_overhead_median",
            "estimated_success_probability_median",
        ]
    ].copy()
    headers = [str(column) for column in table.columns]
    table_markdown = (
        "| " + " | ".join(headers) + " |\n"
        "| " + " | ".join("---" for _ in headers) + " |\n"
        + "\n".join(
            "| " + " | ".join(str(value) for value in row) + " |"
            for row in table.itertuples(index=False, name=None)
        )
    )
    nodes = payload["config"].get("nodes", payload["config"].get("end", "?"))
    summary = [
        "# QTestDrive Phase 1 Summary",
        "",
        f"- Generated: {payload['generated_at']}",
        f"- Problem: {payload['config']['problem']} "
        f"({nodes} nodes, p={payload['config']['p']})",
        f"- Graph: {payload['config']['graph_generator']}, seed={payload['config']['graph_seed']}",
        f"- Transpiler seeds: {payload['config']['transpiler_seeds']}",
        "",
        "## Hardware comparison",
        "",
        table_markdown,
        "",
        "## Interpretation",
        "",
        "- Lower gate/depth and routing overhead indicate easier hardware fit.",
        "- Estimated success probability is a rough independent-error approximation;",
        "  it is not a noise simulation.",
        "- This report does not establish a quantum advantage.",
    ]
    summary_path.write_text("\n".join(summary), encoding="utf-8")
    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "plot": str(plot_path),
        "summary": str(summary_path),
    }
