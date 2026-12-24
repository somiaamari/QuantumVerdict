# Architecture Decisions

1. **Phase boundary:** Phase 2 adds local noisy simulation, mitigation, and
   classical baselines. It does not estimate fault-tolerant resources or issue a
   quantum/classical economic verdict.
2. **MaxCut objective:** the objective is the number of crossing graph edges.
   The vectorized objective is compared against Qiskit Statevector, and the
   small-instance exact result is checked against brute force.
3. **Optimization:** each MaxCut instance uses four seeded Nelder-Mead starts,
   at most 500 iterations per start, and reports per-start convergence. At p=1,
   the exact NumPy objective evaluates each edge on its local QAOA light cone;
   at p=2 or 3, it uses the full statevector with precomputed diagonal cost
   terms. Both implementations are checked against Qiskit Statevector. The
   bounded budget is not a global-optimum claim. Angles are frozen before
   compiling/sampling. The persistent cache is keyed by graph, depth, seed,
   and optimizer version. Sweep optimizes each instance.
4. **Hardware fit:** fake backend per-gate target properties and per-qubit
   properties supply error, duration, readout, and available T1/T2 data.
   Synthetic layouts share a single YAML assumptions set. Fake backends are
   local snapshots only.
5. **Duration:** metrics use an ASAP qubit-availability schedule, so disjoint
   gates overlap. This is still an instruction-duration estimate, not pulse
   scheduling, queue time, or a hardware job runtime.
6. **Noisy simulation:** Aer simulates only compacted active physical qubits.
   Fake gate/readout error channels come from the installed snapshot; thermal
   relaxation is added when valid T1/T2/duration values are present. Synthetic
   parameters are explicitly assumed, not measured.
7. **Metrics:** success probability is a rough independent-error product.
   Correlated noise, leakage, crosstalk, drift, and all SPAM effects are not
   represented. Missing calibrations remain missing instead of using defaults.
8. **Mitigation:** readout mitigation uses local per-bit 0/1 assignment
   calibration and pseudoinverse correction; ZNE folds two-qubit gates at
   factors 1 and 3 with linear Richardson extrapolation; Pauli twirling uses
   three random Clifford Pauli frames per seed. All extra shots/runtimes are
   reported. Estimates are not clipped, and no method is assumed to improve
   quality.
9. **Classical baselines:** exact enumeration is capped at 22 nodes; dense SDP
   is capped at 200 nodes. Uniform random, greedy local search, and simulated
   annealing run through 5,000 generated nodes, bounded by graph density,
   sample count, and available memory. GW rounding uses CVXPY/SCS installed
   locally at the pinned version.
10. **Fair comparison:** uniform random receives QAOA's per-seed sample
    budget. QAOA's software time includes optimizer, transpilation, base
    simulator samples, calibration/correction, ZNE, and Pauli twirling.
    Estimated hardware time sums circuit-specific ASAP schedules for each
    shot-producing stage and assumes serial readout calibration circuits. It
    remains distinct from simulator time and provider job runtime.
11. **Sweep history:** Phase 1 used frozen `0.25` angles and omitted fake
    backends for speed. Phase 2 removed both behaviors: each size is optimized
    and cached, and all available fake backends are included in fit sweeps.
12. **Schema:** output is additively versioned as 1.1.0. Phase 3 should tolerate
    unknown fields and should not interpret simulated runtimes as hardware
    runtimes.
13. **Pinned software:** API signatures and behavior were checked against the
    installed Qiskit 2.2.3, Aer 0.17.2, and IBM Runtime 0.43.1 stack; all direct
    dependencies are pinned in `pyproject.toml`.
14. **Upstream warnings:** Qiskit 2.2.x discovers IBM Runtime translation
    plugins during preset transpilation. IBM Runtime 0.43.1 emits its own
    `IBMFractionalTranslationPlugin` deprecation warning during discovery.
    QTestDrive now avoids the separate backend-plugin dispatch and circuit-copy
    layout warning; it does not suppress third-party warnings globally.
