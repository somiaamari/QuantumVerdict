from __future__ import annotations

import math
from importlib.metadata import version
from pathlib import Path
from typing import Any

import yaml
from qiskit import QuantumCircuit


def _load_config(path: str | Path = "configs/fault_tolerant.yaml") -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_absolute():
        project_config = Path.cwd() / config_path
        package_config = Path(__file__).resolve().parents[2] / config_path
        config_path = project_config if project_config.exists() else package_config
    if not config_path.exists():
        raise FileNotFoundError(f"fault-tolerant config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("fault-tolerant config must be a mapping")
    return config


def logical_resource_counts(
    circuit: QuantumCircuit,
    synthesis_precision: float = 1e-10,
) -> dict[str, int | float]:
    if not 0.0 < synthesis_precision < 1.0:
        raise ValueError("synthesis_precision must be strictly between 0 and 1")
    logical = circuit.copy()
    logical.remove_final_measurements(inplace=True)
    direct_t = 0
    rotations = 0
    clifford_count = 0
    two_qubit_count = 0
    for instruction in logical.data:
        name = instruction.operation.name.lower()
        if name in {"t", "tdg"}:
            direct_t += 1
        elif name in {
            "rx",
            "ry",
            "rz",
            "rxx",
            "ryy",
            "rzz",
            "rzx",
            "u",
            "u1",
            "u2",
            "u3",
            "p",
            "phases",
        }:
            rotations += 1
        elif instruction.operation.num_qubits == 2:
            two_qubit_count += 1
        else:
            clifford_count += 1
    t_per_rotation = max(
        1,
        int(math.ceil(4.0 * math.log2(1.0 / synthesis_precision) + 10.0)),
    )
    return {
        "direct_t_count": direct_t,
        "rotation_count": rotations,
        "t_count": direct_t + rotations * t_per_rotation,
        "t_per_rotation": t_per_rotation,
        "synthesis_precision": synthesis_precision,
        "clifford_count": clifford_count,
        "two_qubit_count": two_qubit_count,
    }


def code_distance(
    physical_error_rate: float,
    target_failure_probability: float,
    crossing_prefactor: float = 0.03,
    threshold: float = 0.01,
    max_distance: int = 25,
    logical_cycles: int = 1,
) -> int:
    if not 0.0 < physical_error_rate < threshold:
        raise ValueError("physical_error_rate must be positive and below threshold")
    if not 0.0 < target_failure_probability < 1.0:
        raise ValueError("target_failure_probability must be strictly between 0 and 1")
    if crossing_prefactor <= 0.0 or not 0.0 < threshold < 1.0:
        raise ValueError("crossing_prefactor and threshold must be valid")
    if max_distance < 3:
        raise ValueError("max_distance must be at least 3")
    if logical_cycles < 1:
        raise ValueError("logical_cycles must be positive")
    for distance in range(3, max_distance + 1, 2):
        per_cycle_error = crossing_prefactor * (
            physical_error_rate / threshold
        ) ** ((distance + 1) // 2)
        total_failure_bound = min(1.0, logical_cycles * per_cycle_error)
        if total_failure_bound <= target_failure_probability:
            return distance
    raise ValueError(
        f"infeasible: no odd code distance <= {max_distance} meets "
        "target_failure_probability for the requested logical cycles"
    )


def _qdk_estimate(
    logical_qubits: int,
    circuit: QuantumCircuit,
    physical_error_rate: float,
    target_failure_probability: float,
    cycle_time_ns: float,
    factory_count: int,
    distance: int,
    shots: int,
    t_states_per_rotation: int,
) -> dict[str, Any]:
    try:
        from qdk import qre
        from qdk.qre.application import TraceApplication
        from qdk.qre.instruction_ids import CNOT, RX, RZ, H, T
        from qdk.qre.models.factories import Litinski19Factory
        from qdk.qre.models.qec import SurfaceCode
        from qdk.qre.models.qubits import GateBased
    except Exception as error:
        return {
            "status": "unavailable",
            "reason": f"qdk.qre import failed: {type(error).__name__}: {error}",
        }

    try:
        logical = circuit.copy()
        logical.remove_final_measurements(inplace=True)

        def make_application():
            trace = qre.Trace(logical_qubits)
            block = trace.root_block()
            for instruction in logical.data:
                name = instruction.operation.name.lower()
                qargs = tuple(
                    logical.find_bit(qubit).index for qubit in instruction.qubits
                )
                if name in {"t", "tdg"}:
                    block.add_operation(T, qargs)
                elif name in {"rz", "rzz", "u1", "p"}:
                    block.add_operation(RZ, qargs[:1])
                elif name in {"rx", "rxx", "rzx"}:
                    block.add_operation(RX, qargs[:1])
                elif name in {"h", "sx", "x", "y", "z", "s", "sdg"}:
                    block.add_operation(H, qargs)
                elif instruction.operation.num_qubits == 2:
                    block.add_operation(CNOT, qargs)
            return TraceApplication(trace)

        architecture = GateBased(
            error_rate=physical_error_rate,
            gate_time=max(1, int(cycle_time_ns / 6.0)),
            measurement_time=max(1, int(cycle_time_ns / 6.0)),
            two_qubit_gate_time=max(1, int(cycle_time_ns / 6.0)),
        )
        trace_query = (
            qre.PSSPC.q(num_ts_per_rotation=t_states_per_rotation)
            * qre.LatticeSurgery.q()
        )
        selected = None
        last_error = None
        selected_distance = None
        for qre_distance in range(3, 26, 2):
            isa_query = (
                SurfaceCode.q(
                    distance=qre_distance,
                    code_cycle_override=max(1, int(cycle_time_ns)),
                )
                * Litinski19Factory.q()
            )
            constrained = qre.estimate(
                make_application(),
                architecture,
                isa_query,
                trace_query,
                max_error=target_failure_probability,
                use_graph=True,
            )
            feasible = [
                entry
                for entry in constrained
                if float(entry.error) <= target_failure_probability
            ]
            if feasible:
                selected = min(feasible, key=lambda value: (value.runtime, value.qubits))
                selected_distance = qre_distance
                break
        if selected is None or selected_distance is None:
            return {
                "status": "infeasible",
                "reason": (
                    "qdk.qre found no candidate through code distance 25 meeting "
                    f"the explicit {target_failure_probability:g} failure target"
                ),
                "target_failure_probability": target_failure_probability,
                "maximum_distance_checked": 25,
                "lowest_error_observed": last_error,
            }
        entry = selected
        factory_details = [
            {
                "copies": int(factory.copies),
                "error_rate": float(factory.error_rate),
                "runs": int(factory.runs),
                "states_per_run": int(factory.states),
            }
            for factory in entry.factories.values()
        ]
        return {
            "status": "estimated",
            "package": "qdk",
            "module": "qdk.qre",
            "package_version": version("qdk"),
            "physical_qubits": int(entry.qubits),
            "code_distance": selected_distance,
            "runtime_kind": "modeled",
            "single_execution_runtime_ns": int(entry.runtime),
            "runtime_per_shot_ns": int(entry.runtime),
            "all_shots_runtime_ns": int(entry.runtime) * shots,
            "shots": shots,
            "estimated_error": float(entry.error),
            "target_failure_probability": target_failure_probability,
            "target_failure_scope": "per_shot_logical_execution",
            "t_states_per_rotation": t_states_per_rotation,
            "factory_count_reported": (
                sum(int(factory.copies) for factory in entry.factories.values())
                if entry.factories
                else factory_count
            ),
            "factory_details": factory_details,
        }
    except Exception as error:
        return {
            "status": "unavailable",
            "reason": f"qdk.qre estimate failed: {type(error).__name__}: {error}",
        }


def estimate_resources(
    logical_qubits: int,
    circuit: QuantumCircuit,
    shots: int = 1024,
    scenario: str = "middle",
    factory_count: int | None = None,
    config_path: str | Path = "configs/fault_tolerant.yaml",
    include_qdk: bool = True,
) -> dict[str, Any]:
    if logical_qubits < 1:
        raise ValueError("logical_qubits must be positive")
    if circuit.num_qubits != logical_qubits:
        raise ValueError("circuit qubit count must equal logical_qubits")
    if shots < 1:
        raise ValueError("shots must be positive")
    config = _load_config(config_path)
    if scenario not in config["scenarios"]:
        raise ValueError(f"unknown fault-tolerant scenario: {scenario}")
    scenario_values = config["scenarios"][scenario]
    physical_error_rate = float(scenario_values["physical_error_rate"])
    cycle_time_ns = float(scenario_values["cycle_time_ns"])
    target_failure_probability = float(
        scenario_values["target_failure_probability"]
    )
    if factory_count is None:
        factory_count = int(scenario_values["factory_count"])
    if factory_count < 1:
        raise ValueError("factory_count must be positive")

    synthesis_precision = float(config["synthesis_precision"])
    counts = logical_resource_counts(circuit, synthesis_precision)
    surface = config["surface_code"]
    logical_circuit = circuit.copy()
    logical_circuit.remove_final_measurements(inplace=True)
    algorithmic_depth = int(logical_circuit.depth())
    t_count = int(counts["t_count"])
    magic_cycles = math.ceil(t_count / factory_count)
    total_logical_cycles = algorithmic_depth + magic_cycles
    distance = code_distance(
        physical_error_rate,
        target_failure_probability,
        float(surface["crossing_prefactor"]),
        float(surface["threshold"]),
        logical_cycles=total_logical_cycles,
    )
    per_cycle_failure_bound = float(surface["crossing_prefactor"]) * (
        physical_error_rate / float(surface["threshold"])
    ) ** ((distance + 1) // 2)
    circuit_failure_bound = min(1.0, total_logical_cycles * per_cycle_failure_bound)
    runtime_per_shot_ns = total_logical_cycles * distance * cycle_time_ns
    execution_ns = runtime_per_shot_ns * shots

    data_qubits = distance * distance * logical_qubits
    routing_qubits = (distance * distance - 1) * logical_qubits
    factory_patch = int(
        config["factory"]["physical_qubits_per_factory_patch"]
    )
    factory_qubits = factory_count * factory_patch * distance * distance
    surface_physical_qubits = data_qubits + routing_qubits
    total_surface_physical = surface_physical_qubits + factory_qubits

    qdk_result = (
        _qdk_estimate(
            logical_qubits,
            circuit,
            physical_error_rate,
            target_failure_probability,
            cycle_time_ns,
            factory_count,
            distance,
            shots,
            int(config["qdk"]["t_states_per_rotation"]),
        )
        if include_qdk
        else {
            "status": "not_run",
            "reason": (
                "QRE cross-check is performed by estimate; scaling uses the "
                "transparent model to bound repeated estimator work"
            ),
        }
    )
    runtime_comparison = None
    if qdk_result["status"] == "estimated":
        qdk_equivalent_cycles = (
            qdk_result["runtime_per_shot_ns"]
            / (qdk_result["code_distance"] * cycle_time_ns)
        )
        runtime_comparison = {
            "runtime_kind": "both_modeled",
            "qdk_runtime_per_shot_ns": qdk_result["runtime_per_shot_ns"],
            "surface_code_runtime_per_shot_ns": runtime_per_shot_ns,
            "surface_code_to_qdk_runtime_ratio": (
                runtime_per_shot_ns / qdk_result["runtime_per_shot_ns"]
            ),
            "qdk_equivalent_code_cycles": qdk_equivalent_cycles,
            "surface_code_logical_cycles": total_logical_cycles,
            "qdk_rotation_t_states": (
                int(counts["rotation_count"])
                * int(config["qdk"]["t_states_per_rotation"])
                + int(counts["direct_t_count"])
            ),
            "surface_code_synthesized_t_count": t_count,
            "qdk_factory_copies": qdk_result["factory_count_reported"],
            "surface_code_factory_count": factory_count,
            "explanation": (
                "The transparent model uses its configured 1e-10 synthesis "
                "formula (143 T states per rotation) and one T state per factory "
                "per cycle with the configured factory count. QDK PSSPC is pinned "
                "to 20 T states per rotation and QRE chooses its own factory-copy "
                "count. QRE exposes a scalar runtime rather than stage latencies; "
                "its factory copy/run metadata are reported without inventing a "
                "sub-cycle decomposition."
            ),
        }

    return {
        "model": "transparent_surface_code_v1",
        "scenario": scenario,
        "source": config["source"],
        "physical_assumptions": {
            "physical_error_rate": physical_error_rate,
            "cycle_time_ns": cycle_time_ns,
            "target_failure_probability": target_failure_probability,
            "factory_count": factory_count,
        },
        "logical_qubits": logical_qubits,
        "rotation_count": int(counts["rotation_count"]),
        "direct_t_count": int(counts["direct_t_count"]),
        "t_count": t_count,
        "synthesis_precision": synthesis_precision,
        "t_count_per_rotation": int(counts["t_per_rotation"]),
        "code_distance": distance,
        "estimated_circuit_failure_probability": circuit_failure_bound,
        "target_failure_scope": config["target_failure_scope"],
        "failure_target_met": circuit_failure_bound <= target_failure_probability,
        "physical_qubits": {
            "data": data_qubits,
            "routing": routing_qubits,
            "magic_state_factories": factory_qubits,
            "total": total_surface_physical,
        },
        "logical_depth": algorithmic_depth,
        "magic_state_cycles": magic_cycles,
        "total_logical_cycles": total_logical_cycles,
        "runtime_kind": "modeled",
        "runtime_per_shot_seconds": runtime_per_shot_ns * 1e-9,
        "execution_runtime_seconds": execution_ns * 1e-9,
        "all_shots_runtime_seconds": execution_ns * 1e-9,
        "runtime_breakdown_per_shot_ns": {
            "algorithmic_logical_depth": (
                algorithmic_depth * distance * cycle_time_ns
            ),
            "magic_state_factory_batches": (
                magic_cycles * distance * cycle_time_ns
            ),
            "total": runtime_per_shot_ns,
        },
        "runtime_breakdown_all_shots_ns": {
            "algorithmic_logical_depth": (
                algorithmic_depth * distance * cycle_time_ns * shots
            ),
            "magic_state_factory_batches": (
                magic_cycles * distance * cycle_time_ns * shots
            ),
            "total": execution_ns,
        },
        "shots": shots,
        "formula_summary": {
            "logical_error": (
                f"{surface['crossing_prefactor']} * "
                "(physical_error_rate / threshold) ** ((distance + 1) / 2); "
                "circuit failure bound = logical_cycles * per-cycle error"
            ),
            "data": "distance^2 * logical_qubits",
            "routing": "(distance^2 - 1) * logical_qubits",
            "factory": (
                "factory_count * physical_qubits_per_factory_patch "
                "* distance^2"
            ),
            "runtime": (
                "(logical_depth + ceil(T_count / factory_count)) "
                "* distance * cycle_time_ns * shots"
            ),
        },
        "microsoft_qdk_qre": qdk_result,
        "runtime_comparison": runtime_comparison,
    }


def sensitivity_analysis(
    logical_qubits: int,
    circuit: QuantumCircuit,
    shots: int = 1024,
    base_scenario: str = "middle",
) -> list[dict[str, Any]]:
    config = _load_config()
    base = config["scenarios"][base_scenario]
    rows = []
    factors = (
        ("physical_error_rate", [5e-5, 1e-4, 2e-4]),
        ("cycle_time_ns", [250.0, 500.0, 1000.0]),
        ("target_failure_probability", [1e-3, 1e-4, 1e-5]),
        ("factory_count", [1, 2, 4]),
    )
    for parameter, values in factors:
        for value in values:
            overrides = dict(base)
            overrides[parameter] = value
            temporary = config.copy()
            temporary["scenarios"] = {"temporary": overrides}
            temp_path = Path("results/.fault_tolerant_sensitivity.yaml")
            temp_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path.write_text(yaml.safe_dump(temporary), encoding="utf-8")
            estimate = estimate_resources(
                logical_qubits,
                circuit,
                shots,
                "temporary",
                config_path=temp_path,
                include_qdk=False,
            )
            rows.append(
                {
                    "parameter": parameter,
                    "value": value,
                    "code_distance": estimate["code_distance"],
                    "physical_qubits": estimate["physical_qubits"]["total"],
                    "target_failure_probability": estimate[
                        "physical_assumptions"
                    ]["target_failure_probability"],
                    "failure_target_met": estimate["failure_target_met"],
                    "execution_runtime_seconds": estimate[
                        "execution_runtime_seconds"
                    ],
                    "runtime_type": estimate["runtime_kind"],
                }
            )
    Path("results/.fault_tolerant_sensitivity.yaml").unlink(missing_ok=True)
    return rows
