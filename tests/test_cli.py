import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from qtestdrive.cli.app import app

runner = CliRunner()


def test_fit_cli_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, [
        "fit",
        "--nodes",
        "4",
        "--p",
        "1",
        "--seed",
        "42",
        "--transpiler-seeds",
        "11,22",
    ])
    assert result.exit_code == 0, result.output
    assert "JSON:" in result.output


@pytest.mark.parametrize(
    ("command", "options"),
    [
        (
            "noisy",
            [
                "--nodes",
                "4",
                "--graph-type",
                "er",
                "--probability",
                "0.7",
                "--hardware",
                "synthetic_all_to_all",
                "--simulation-seeds",
                "1",
                "--shots",
                "24",
                "--calibration-shots",
                "8",
            ],
        ),
        ("classical", ["--nodes", "4", "--seeds", "1", "--samples", "16"]),
        (
            "compare",
            [
                "--nodes",
                "4",
                "--graph-type",
                "er",
                "--probability",
                "0.7",
                "--hardware",
                "synthetic_all_to_all",
                "--simulation-seeds",
                "1",
                "--shots",
                "24",
                "--calibration-shots",
                "8",
            ],
        ),
    ],
)
def test_phase_two_cli_commands_end_to_end(tmp_path, monkeypatch, command, options):
    working_directory = tmp_path / command
    working_directory.mkdir()
    monkeypatch.chdir(working_directory)
    result = runner.invoke(app, [command, *options])

    assert result.exit_code == 0, result.output
    json_line = next(line for line in result.output.splitlines() if line.startswith("JSON:"))
    payload_path = Path(json_line.removeprefix("JSON:").strip())
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.2.0"
    assert payload["config"]["command"] == command
    stem = payload_path.stem
    assert payload_path.with_suffix(".csv").exists()
    assert (payload_path.parent / f"{stem}-comparison.png").exists()
    assert (payload_path.parent / f"{stem}-summary.md").exists()
    if command == "noisy":
        hardware_row = payload["hardware"][0]
        assert hardware_row["readout_mitigated"]["calibration_shots"] > 0
        assert hardware_row["zero_noise_extrapolation"]["extra_shots"] > 0
        assert hardware_row["pauli_twirling"]["extra_shots"] > 0
    if command == "compare":
        comparison = payload["comparisons"][0]
        assert comparison["qaoa_total_shots_including_mitigation"] > 24
        assert comparison["estimated_hardware_time_ns_for_shots"] > 0


def test_sweep_optimizes_each_size_and_includes_fake_backends(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        app,
        ["sweep", "--start", "4", "--end", "4", "--step", "2"],
    )
    assert result.exit_code == 0, result.output
    json_line = next(line for line in result.output.splitlines() if line.startswith("JSON:"))
    payload_path = Path(json_line.removeprefix("JSON:").strip())
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    hardware_names = {row["hardware"] for row in payload["hardware"]}
    assert {"fake_kolkata", "fake_sherbrooke"} <= hardware_names
    assert all(
        row["optimized_mean_cut"] > 0
        for row in payload["hardware"]
    )


def test_phase_three_estimate_cli_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        app,
        [
            "estimate",
            "--nodes",
            "4",
            "--p",
            "1",
            "--seed",
            "42",
            "--shots",
            "16",
            "--scenario",
            "middle",
        ],
    )
    assert result.exit_code == 0, result.output
    json_line = next(
        line for line in result.output.splitlines() if line.startswith("JSON:")
    )
    payload_path = Path(json_line.removeprefix("JSON:").strip())
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.2.0"
    estimate = payload["fault_tolerant_estimate"]
    assert estimate["logical_qubits"] == 4
    assert estimate["physical_qubits"]["total"] > 0
    assert estimate["failure_target_met"]
    qre = estimate["microsoft_qdk_qre"]
    assert qre["status"] in {"estimated", "infeasible"}
    if qre["status"] == "estimated":
        assert qre["estimated_error"] <= qre["target_failure_probability"]
    assert payload_path.with_suffix(".csv").exists()


def test_phase_three_crossover_cli_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        app,
        [
            "crossover",
            "--sizes",
            "10,20",
            "--seed",
            "42",
            "--classical-seeds",
            "1",
            "--shots",
            "16",
        ],
    )
    assert result.exit_code == 0, result.output
    json_line = next(
        line for line in result.output.splitlines() if line.startswith("JSON:")
    )
    payload_path = Path(json_line.removeprefix("JSON:").strip())
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    scaling = payload["fault_tolerant_estimate"]["crossover_scaling"]
    assert [row["nodes"] for row in scaling["rows"]] == [10, 20]
    assert isinstance(scaling["crossover"]["found"], bool)
    assert all(
        row["quantum_runtime_type"] == "modeled"
        and row["classical_runtime_type"] == "measured"
        for row in scaling["rows"]
    )
    assert all(
        row["classical_time_seconds"]
        == pytest.approx(
            row["classical_time_breakdown"]["greedy_local_search_seconds"]
            + row["classical_time_breakdown"]["simulated_annealing_seconds"]
        )
        for row in scaling["rows"]
    )
