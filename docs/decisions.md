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
15. **Fault-tolerant package:** Microsoft `qdk==1.35.0` is pinned and
    `qdk.qre` is used for the optional estimator. A missing/failing estimator
    is reported explicitly, never replaced by fake numbers.
16. **Surface-code cross-check:** the transparent model uses two
    `d^2`-qubit blocks per logical qubit (data `d^2` and routing `(d^2-1)`),
    distance search with logical error
    `0.03*(p/0.01)^((d+1)/2)`, and configurable factory patches.
17. **Synthesis accounting:** arbitrary rotations use a transparent
    `ceil(4*log2(1/e)+10)` T count and direct T gates count one each. This
    convention is a model assumption, not a compiler measurement.
18. **Crossover:** a crossover requires quantum p=1 expected cut to be at least
    the measured classical best cut and modeled fault-tolerant quantum runtime
    including angle optimization to be strictly lower than measured classical
    runtime. `No crossover found` is an accepted honest result.
19. **QRE failure target:** QRE previously returned the first fastest Pareto
    entry under `max_error=1.0`, which allowed a reported error of 0.4367.
    Phase 3 now fixes PSSPC to its documented 20 T states/rotation option and
    applies the scenario's explicit failure target as QRE's `max_error`.
    The QRE result is validated against that target.
20. **Circuit-wide distance:** the transparent model now applies its
    per-logical-cycle surface-code error estimate over the full modeled logical
    cycle count, choosing the smallest odd distance meeting the circuit-wide
    target. A target that cannot be met through the configured maximum
    distance is reported as infeasible.
21. **Runtime comparison semantics:** QRE runtime is one logical execution;
    multiply by shots for an all-shot estimate. Transparent runtime is
    decomposed into algorithmic depth and magic-state factory batches per shot,
    then multiplied by shots. Quantum execution time is modeled, classical
    baseline wall time is measured, and optimizer wall time is separately
    identified as measured software time.
22. **Estimator audit (10-node p=1 middle scenario):** the prior result used
    QRE `max_error=1.0`, reported error `0.4367`, 511 qubits, and 85.5 us;
    its selected low-resource candidate did not meet the intended `1e-4`
    target. The previous transparent model reported distance 3, 386 qubits,
    and 2.697 ms per shot without circuit-wide failure accumulation. The
    corrected target-constrained run uses distance 5 in both models. The
    transparent model's circuit-failure bound is `5.394e-5`, with 1,090
    physical qubits and 4.495 ms/shot. QRE reports error `9.503e-5`, distance
    5, 22,170 qubits, and 262.5 us/shot (18 factory copies). Its all-1024-shot
    runtime is 268.8 ms; the transparent model's is 4.60288 s.
23. **Runtime gap:** the corrected per-shot ratio is 17.12x, not a 30x
    single-shot/all-shot comparison. The transparent model counts 25 rotations
    at 143 T states/rotation (3,575 T states), using two factories at one
    state/factory/cycle: 1,788 factory batches plus 10 logical-depth cycles,
    each at distance 5 and 500 ns/cycle. QRE PSSPC uses 20 T states/rotation
    (500 total) and chooses 18 factory copies; it reports 29 factory runs of
    500 states and a scalar 262.5 us runtime. QRE does not expose per-stage
    runtime, so no finer breakdown is asserted. The remaining gap is a visible
    synthesis-throughput-model difference, not a measured hardware result.
24. **Crossover timing fairness:** crossover classical runtime sums only the
    measured greedy and simulated-annealing runtimes whose best cuts are
    compared. Exact enumeration is excluded (it is not run above 22 nodes and
    would create an artificial size discontinuity); uniform sampling is also
    excluded because its result is not used for crossover quality.
25. **Crossover rerun:** with the middle scenario, p=1, 512 shots, and graph
    sizes 10 through 1,000, no crossover was found. The measured classical
    runtime fit was `time = exp(-8.0622) * nodes^1.1378` (`R^2=0.9864`).
    At 1,000 nodes, modeled QAOA expected cut was 1,038.34 versus measured
    classical best cut 1,294; modeled quantum time was 349.10 s versus
    measured greedy-plus-annealing time 0.837 s. Timings use only the methods
    whose quality is compared.
