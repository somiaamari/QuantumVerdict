# QTestDrive

QTestDrive Phase 1 measures how a small MaxCut/QAOA circuit fits synthetic layouts and local IBM fake backends. It performs no cloud calls and makes no quantum-advantage claim.

## Setup

Run from the `qtestdrive/` directory:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install --upgrade pip
.\\.venv\\Scripts\\python.exe -m pip install -e .[dev]
```

## Commands

```powershell
.\\.venv\\Scripts\\qtestdrive.exe fit --nodes 10 --p 1 --seed 42
.\\.venv\\Scripts\\qtestdrive.exe sweep --start 4 --end 20 --step 2 --p 1 --seed 42
.\\.venv\\Scripts\\python.exe -m pytest
.\\.venv\\Scripts\\ruff.exe check .
```

Generated JSON, CSV, PNG, and Markdown files appear in `results/`. The file names contain UTC timestamps.
`fit` compares all synthetic layouts and both local fake backends. `sweep` intentionally compares synthetic layouts across graph sizes to keep sweeps small and reproducible.

## Assumptions and limits

- Synthetic layouts use the shared assumptions in `configs/synthetic_hardware.yaml`.
- Fake backends are local simulable models only.
- Estimated success probabilities are rough products of per-gate/readout survival probabilities.
- The exact classical result is brute force and is only practical for small graphs.
- Phase 1 does not simulate noise, apply mitigation, estimate fault-tolerant resources, or decide quantum versus classical economics.
