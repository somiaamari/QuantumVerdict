# QTestDrive JSON Schema 1.1.0

The output writer is `qtestdrive.report.outputs.write_outputs(payload,
results_dir)`. Schema 1.1.0 is additive to Phase 1 schema 1.0.0. Readers should
ignore unknown fields and use `schema_version` to select required semantics.
JSON timestamps are UTC ISO-8601. Every generated output records package
versions in `library_versions`.

## Top-level fields

- `schema_version`: `"1.1.0"`.
- `generated_at`: report-generation timestamp.
- `library_versions`: exact versions of Qiskit, Aer, IBM Runtime, NetworkX,
  NumPy, SciPy, pandas, matplotlib, and CVXPY.
- `config`: command, graph generator/size/seed, QAOA depth, simulation or
  transpiler seeds, shot budgets, and optimizer metadata when applicable.
- `problem`: MaxCut graph metadata, optimized angles, optimization convergence
  report, and exact cut when that run computes them.
- `hardware`: per-layout or per-backend rows. The fit fields from 1.0.0 remain.
- `classical`: exact result and per-method baseline summaries when run.
- `comparisons`: normalized QAOA/classical comparison rows for `compare`.
- `runs`: per-instance data for `sweep`; top-level `hardware` is also flattened
  and adds a `nodes` field.

## Fit and sweep hardware fields

Fit rows retain `hardware`, `hardware_kind`, `num_physical_qubits`,
`two_qubit_gate_count_{median,min,max}`, `total_depth_{median,min,max}`,
`two_qubit_depth_{median,min,max}`, `routing_overhead_{median,min,max}`,
`estimated_duration_ns_{median,min,max}`,
`estimated_success_probability_{median,min,max}`, and `seeds`.

The duration estimate uses a per-qubit ASAP schedule over calibrated
instruction durations. The success value is an independent per-instruction
error product, not an end-to-end measured fidelity. If a required calibration
is missing, that metric is `null`; it is not filled with a guessed value.

Sweep optimizes each graph instance. `problem` contains the angles and
convergence report, and each flat hardware row carries its instance node count
and optimized mean-cut approximation ratio.

## Noisy hardware fields

- `status`: `"simulated"` or `"not_simulated"`.
- `active_physical_qubit_count`, `active_physical_qubit_indices`,
  `max_active_physical_qubits`, and `maximum_simulatable_node_count`: report the
  actual compacted width and configured limit. A limit breach has a `reason`
  and does not create an Aer state.
- `shots_per_seed`, `simulation_seeds`, `transpilation_runtime_seconds`,
  `simulation_runtime_seconds`, and `simulation_method`: executed settings and
  measured software runtimes.
- `ideal_exact`: exact ideal statevector expectation, approximation ratio, and
  optimal-cut probability.
- `ideal`, `noisy`, `readout_mitigated`,
  `zero_noise_extrapolation`, and `pauli_twirling`: expected cut,
  approximation ratio, optimal-cut sampling probability, 95% t-interval across
  seeds, and individual `per_seed` values. Sampled variants also include
  best-sampled-cut summaries.
- Mitigation objects report calibration/extra shots, method, and runtime.
  `zero_noise_extrapolation` uses two-qubit local fold factors 1 and 3;
  `pauli_twirling` uses three randomized circuits per seed.
- `estimated_calibration_duration_ns`,
  `estimated_folded_circuit_duration_ns`, and
  `estimated_mean_circuit_duration_ns` are component duration assumptions used
  for the hardware-time estimate.
- `noise_model`: source, scale, calibrated channel count, uncalibrated
  instructions, and whether fake-snapshot T1/T2 relaxation channels were added.
- `circuit_metrics`: transpiled gate/depth/routing/duration/success measurements.

For graphs or active widths above the configured cap, results are explicitly
`not_simulated`. That result does not imply any quality estimate.

## Classical and comparison fields

`classical.exact` is `"complete"` through 22 nodes, otherwise `"not_run"`.
`classical.methods` contains `uniform_random`, `greedy_local_search`,
`simulated_annealing`, and `goemans_williamson`. Complete methods report
best-cut min/median/max, approximation ratio where the exact result exists,
seeds, and per-seed measured runtimes/solutions. Uniform random uses
`random_sample_budget` samples per seed. The SDP method is `"not_run"` above
200 nodes, with a reason.

`compare` records the same random-sample and QAOA shot count per seed.
`qaoa_total_execution_wall_seconds` includes angle optimization, transpilation,
base simulation, readout calibration/correction, ZNE, and Pauli twirling.
`estimated_hardware_time_ns_for_shots` combines base, calibration, folded-ZNE,
and Pauli-twirled shot durations using their circuit-specific schedules. The
calibration component assumes calibration circuits run serially; the estimate
does not model pulse timing, job batching, queue, or provider overhead. It is
never a simulator runtime or wall-clock chip measurement.

## Assumptions and evolution

- Synthetic error rates, durations, and asymmetric readout rates come from
  `configs/synthetic_hardware.yaml` and are assumptions.
- Fake backend data are local `qiskit-ibm-runtime` snapshots, not live device
  calibration.
- Readout correction uses per-bit assignment matrices; ZNE is linear
  Richardson extrapolation; Pauli twirling is restricted to two-qubit Clifford
  operations. Mitigation output can leave physical probability bounds and is
  intentionally not clipped.
- Confidence intervals describe variation across the supplied simulation
  seeds, not hardware drift or a formal guarantee.

Future schema changes should remain additive when possible and bump the
minor-version string when new fields are introduced.
