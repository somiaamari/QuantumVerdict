# QTestDrive JSON Schema 1.0.0

Top-level fields:

- `schema_version` (`string`): currently `"1.0.0"`.
- `generated_at` (`ISO-8601 UTC string`): execution timestamp.
- `library_versions` (`object`): tested package versions.
- `config` (`object`): problem size, graph, seeds, and optimization method.
- `problem` (`object`): metadata and optimization results. `brute_force_string` is informational; `brute_force_max_cut` is exact for the generated graph.
- `hardware` (`array`): one row per chip/layout.

For each hardware row:

- `hardware`: chip/layout name.
- `hardware_kind`: `"synthetic"` or `"fake"`.
- `num_physical_qubits`: available device qubits.
- `two_qubit_gate_count_{median,min,max}`: transpiled count.
- `total_depth_{median,min,max}`: transpiled circuit depth.
- `two_qubit_depth_{median,min,max}`: depth restricted to two-qubit operations.
- `routing_overhead_{median,min,max}`: baseline-relative gate overhead.
- `estimated_duration_ns_{median,min,max}`: rough duration estimate.
- `estimated_success_probability_{median,min,max}`: rough independent-error approximation.
- `seeds`: executed transpiler seeds.

Sweep JSON additionally contains `runs` and flattens hardware rows under top-level `hardware` with an additional `nodes` field.
