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
