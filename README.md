# QTestDrive

QTestDrive is a local MaxCut/QAOA test drive. It compares transpiled hardware
fit, sampled noisy simulations, mitigation overhead, and classical baselines.
It makes no quantum-advantage or economic claim and does not access cloud
services.

## Setup

Run from the `qtestdrive/` project directory in PowerShell:

```powershell
python -m venv .venv-phase2
.\.venv-phase2\Scripts\python.exe -m pip install --upgrade pip
.\.venv-phase2\Scripts\python.exe -m pip install -e .[dev]
```

The tested stack is pinned in `pyproject.toml`. The Phase 2 installation
includes CVXPY and its local SCS solver for Goemans-Williamson SDP baselines.
No API key or paid service is needed.
Phase 3 includes the pinned Microsoft `qdk==1.35.0` package and uses
`qdk.qre`; no cloud estimator or account is used.

## Commands

```powershell
.\.venv-phase2\Scripts\qtestdrive.exe fit --nodes 10 --p 1 --seed 42
.\.venv-phase2\Scripts\qtestdrive.exe sweep --start 4 --end 20 --step 2 --p 1 --seed 42
.\.venv-phase2\Scripts\qtestdrive.exe noisy
.\.venv-phase2\Scripts\qtestdrive.exe classical
.\.venv-phase2\Scripts\qtestdrive.exe compare
.\.venv-phase2\Scripts\qtestdrive.exe estimate --nodes 10 --p 1 --seed 42 --shots 1024 --scenario middle
.\.venv-phase2\Scripts\qtestdrive.exe crossover --sizes 10,20,50,100,200,500,1000 --seed 42 --shots 512 --scenario middle
.\.venv-phase2\Scripts\python.exe -m pytest
.\.venv-phase2\Scripts\ruff.exe check .
```

Each command writes timestamped JSON, CSV, plot(s), and a Markdown summary in
`results/`. `fit` compares the five synthetic layouts and both local fake
backends. `sweep` optimizes each graph-size instance, reuses the angle cache,
and includes the fake backends. `noisy` simulates the selected backends;
`classical` runs classical baselines; `compare` runs both for the same graph.
Use `--help` on a command to see supported controls.
`estimate` reports fault-tolerant resources for a frozen logical circuit.
`crossover` scales p=1 edge-light-cone quality and measured classical baselines
from 10 to at least 1000 nodes without statevector simulation.

## What is measured

- The QAOA angles are optimized once per graph instance with four seeded
  Nelder-Mead starts, then frozen so each backend sees the same logical circuit.
  The optimizer reports per-start convergence, and the cache key includes the
  graph, depth, seed, and optimizer version.
- The optimizer uses an exact NumPy edge-light-cone calculation at p=1 and
  full NumPy state evolution at p=2 or 3; both are checked against Qiskit
  `Statevector`. Fit metrics use per-gate and per-qubit backend calibration data.
- Synthetic layout gate errors, durations, and directional readout errors are
  assumptions in `configs/synthetic_hardware.yaml`. Fake backend properties are
  local snapshots, not current-device claims.
- Duration is an ASAP per-qubit gate schedule: disjoint gates may overlap.
  It is an estimate based on instruction durations, not pulse-level scheduling.
- Noisy circuits use Aer and only the active physical qubits. Ideal/noisy sampled
  cut, approximation ratio, optimal-cut sampling probability, and 95% intervals
  across simulation seeds are reported.
- Readout assignment correction, two-qubit local folding with linear
  Richardson ZNE, and Clifford Pauli twirling report their shots and runtimes.
  Mitigation may increase variance or make results worse; values are not clipped
  to look physical.
- `compare` gives uniform random sampling the same per-seed sample budget as
  QAOA. QAOA software time includes angle optimization, transpilation, base
  simulation, readout calibration/correction, ZNE, and Pauli twirling. Its
  estimated hardware duration is separately labelled and is not simulator time.
- Exact MaxCut enumeration runs only through 22 nodes. The SDP baseline runs
  only through 200 nodes. Classical graph generation and heuristic baselines
  support up to 5,000 nodes, subject to available memory and graph density.

## Limitations

- Exact QAOA statevector/noisy simulation is capped at 20 logical/active
  physical qubits. Requests above the configured limit are marked
  `not_simulated`; the application does not allocate a 127-qubit state.
- The four-start, 500-iteration-per-start optimizer is intentionally bounded.
  It is reproducible and reports convergence, but does not prove a global
  optimum. p=1 uses exact edge-local light cones; p=2 and p=3 retain the
  exponential full-statevector calculation. Sweep uses optimized, cached
  angles for every instance; it does not substitute fixed `0.25` angles.
- Sweep includes the two local fake backends. The earlier Phase 1 behavior
  (fixed sweep angles and excluding fake backends) has been removed.
- Synthetic layouts share one gate/noise model, so differences are driven by
  connectivity and transpiler choices. The heavy-hex-like layout is a small
  connectivity approximation, not an IBM device map.
- The independent gate-success estimate, tensor-product readout correction,
  Richardson extrapolation, and Pauli twirling are approximations. None models
  all hardware correlations, leakage, crosstalk, or pulse effects.
- Classical greedy search, simulated annealing, uniform sampling, and SDP
  rounding are finite seeded runs, not proofs of optimality. Large dense graphs
  or many samples can take substantial time and memory.
- Phase 3 estimates transparent fault-tolerant resources and scaling crossover
  points but does not compare monetary costs or issue a final verdict.

