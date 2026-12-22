# Architecture Decisions

1. **Phase scope:** only Phase 1 foundation and hardware fit is implemented. Noisy simulation, mitigation, fault-tolerant estimation, and a final investment verdict remain future phases.
2. **MaxCut objective:** the cut objective is the number of graph edges crossing the partition. Brute-force enumeration validates small instances.
3. **Angle optimization:** angles are frozen after differential-evolution and Nelder-Mead optimization using exact `Statevector` expectation values. The same logical circuit is transpiled independently for every chip.
4. **Synthetic hardware:** line, ring, grid, and heavy-hex layouts share `configs/synthetic_hardware.yaml`, which contains assumed gate errors and durations. They differ only in connectivity.
5. **Fake backends:** fake Sherbrooke and fake Kolkata devices come from the locally installed `qiskit-ibm-runtime` fake-provider package. Their calibration-like properties are not claims about current hardware.
6. **Success probability:** the rough approximation is `(1-cx_error)^N_cx * (1-sx_error)^N_sx * (1-readout_error)^N_readout`. It assumes independent, constant errors and ignores crosstalk, decoherence, leakage, SPAM correlation, and correlations between shots.
7. **Duration:** synthetic duration sums assumed one- and two-qubit instruction durations plus readout; it is not a scheduled circuit-time estimate.
8. **Transpiler variability:** eleven, twenty-two, and thirty-three are the default seeds. Median, minimum, and maximum summarize separate compilations.
9. **Routing overhead:** each result's two-qubit gate count minus the all-to-all baseline, divided by that baseline. Negative differences are clamped to zero.
10. **JSON compatibility:** the versioned `1.0.0` schema is designed for later readers; fields must be treated as additive in later versions.
