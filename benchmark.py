#!/usr/bin/env python3
"""Reproducible FP64, FP32, and mixed-precision sparse Poisson benchmark."""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla


METHODS = ("fp64", "fp32", "mixed")
BASE_GRID_SIZES = (32, 64, 96, 128, 192)
LARGE_GRID_SIZE = 256
MIN_AVAILABLE_BYTES_FOR_256 = 2 * 1024**3
DEFAULT_REPETITIONS = 10
BACKWARD_ERROR_TOLERANCE = 10.0 * np.finfo(np.float64).eps
MAX_REFINEMENT_ITERATIONS = 20
THREAD_ENVIRONMENT_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

TRIAL_FIELDS = (
    "grid_n",
    "unknowns",
    "method",
    "trial_type",
    "trial_index",
    "scheduled_position",
    "execution_sequence",
    "status",
    "error",
    "factor_dtype",
    "l_factor_dtype",
    "u_factor_dtype",
    "factorization_s",
    "solve_s",
    "total_s",
    "relative_forward_error",
    "normalized_backward_error",
    "initial_mixed_backward_error",
    "final_mixed_backward_error",
    "refinement_corrections",
    "backward_error_history_json",
    "factor_value_bytes",
    "factor_index_bytes",
    "factor_storage_bytes",
    "meets_backward_error_tolerance",
)

RESULT_FIELDS = (
    "grid_n",
    "unknowns",
    "method",
    "status",
    "error",
    "repetitions_requested",
    "successful_timed_trials",
    "failed_timed_trials",
    "factor_dtype",
    "median_factorization_s",
    "q1_factorization_s",
    "q3_factorization_s",
    "iqr_factorization_s",
    "median_solve_s",
    "q1_solve_s",
    "q3_solve_s",
    "iqr_solve_s",
    "median_total_s",
    "q1_total_s",
    "q3_total_s",
    "iqr_total_s",
    "relative_forward_error",
    "normalized_backward_error",
    "initial_mixed_backward_error",
    "final_mixed_backward_error",
    "median_refinement_corrections",
    "convergence_target_reached",
    "refinement_converged",
    "median_backward_error_history_json",
    "factor_value_bytes",
    "factor_index_bytes",
    "factor_storage_bytes",
    "median_speedup_vs_fp64",
    "q1_speedup_vs_fp64",
    "q3_speedup_vs_fp64",
    "iqr_speedup_vs_fp64",
    "speedup_from_median_totals",
    "paired_speedup_trials",
    "storage_reduction_vs_fp64_percent",
)


def build_poisson_matrix(n: int) -> sp.csr_matrix:
    """Build the five-point negative Laplacian on an n-by-n interior grid."""
    if n < 1:
        raise ValueError("Grid sizes must be positive.")
    one_d = sp.diags(
        (-np.ones(n - 1), 2.0 * np.ones(n), -np.ones(n - 1)),
        offsets=(-1, 0, 1),
        shape=(n, n),
        format="csr",
        dtype=np.float64,
    )
    identity = sp.eye(n, format="csr", dtype=np.float64)
    matrix = (
        sp.kron(identity, one_d, format="csr")
        + sp.kron(one_d, identity, format="csr")
    )
    matrix *= float((n + 1) ** 2)
    return matrix


def manufactured_solution(n: int) -> np.ndarray:
    """Known smooth discrete vector with homogeneous Dirichlet boundaries."""
    coordinates = np.arange(1, n + 1, dtype=np.float64) / (n + 1)
    xx, yy = np.meshgrid(coordinates, coordinates, indexing="ij")
    return (
        np.sin(np.pi * xx) * np.sin(np.pi * yy)
        + 0.25 * np.sin(3.0 * np.pi * xx) * np.sin(2.0 * np.pi * yy)
    ).ravel()


def normalized_backward_error(
    matrix: sp.csr_matrix,
    rhs: np.ndarray,
    solution: np.ndarray,
    matrix_inf_norm: float,
) -> float:
    residual = rhs - matrix @ solution
    denominator = (
        matrix_inf_norm * float(np.linalg.norm(solution, ord=np.inf))
        + float(np.linalg.norm(rhs, ord=np.inf))
    )
    if denominator == 0.0:
        return 0.0 if np.linalg.norm(residual, ord=np.inf) == 0.0 else float("inf")
    return float(np.linalg.norm(residual, ord=np.inf) / denominator)


def factor_storage(lu: Any) -> tuple[int, int, int]:
    """Return stored value bytes, sparse index bytes, and their total for L/U."""
    value_bytes = sum(factor.data.nbytes for factor in (lu.L, lu.U))
    index_bytes = sum(
        array.nbytes
        for factor in (lu.L, lu.U)
        for array in (factor.indices, factor.indptr)
    )
    return value_bytes, index_bytes, value_bytes + index_bytes


def expected_factor_dtype(method: str) -> np.dtype[Any]:
    if method == "fp64":
        return np.dtype(np.float64)
    if method in ("fp32", "mixed"):
        return np.dtype(np.float32)
    raise ValueError(f"Unknown method: {method}")


def run_trial(
    method: str,
    matrix64: sp.csr_matrix,
    rhs64: np.ndarray,
    reference: np.ndarray,
    matrix_inf_norm: float,
    *,
    measure_timing: bool,
) -> dict[str, Any]:
    """Run one solve; warm-ups execute the same path but return no timings."""
    total_start = time.perf_counter() if measure_timing else None
    if method == "fp64":
        matrix = matrix64.tocsc()
        rhs = rhs64
    elif method in ("fp32", "mixed"):
        matrix = matrix64.astype(np.float32).tocsc()
        rhs = rhs64.astype(np.float32)
    else:
        raise ValueError(f"Unknown method: {method}")

    factor_start = time.perf_counter() if measure_timing else None
    lu = spla.splu(matrix)
    factorization_s = (
        time.perf_counter() - factor_start if measure_timing else None
    )

    solve_start = time.perf_counter() if measure_timing else None
    initial_backward_error: float | None = None
    backward_error_history: list[float] = []
    if method == "mixed":
        solution = lu.solve(rhs).astype(np.float64)
        initial_backward_error = normalized_backward_error(
            matrix64, rhs64, solution, matrix_inf_norm
        )
        backward_error_history.append(initial_backward_error)
        iterations = 0
        backward_error = initial_backward_error
        while (
            backward_error > BACKWARD_ERROR_TOLERANCE
            and iterations < MAX_REFINEMENT_ITERATIONS
        ):
            residual64 = rhs64 - matrix64 @ solution
            correction32 = lu.solve(residual64.astype(np.float32))
            solution += correction32.astype(np.float64)
            iterations += 1
            backward_error = normalized_backward_error(
                matrix64, rhs64, solution, matrix_inf_norm
            )
            backward_error_history.append(backward_error)
    else:
        solution = lu.solve(rhs).astype(np.float64)
        iterations = 0
        backward_error = normalized_backward_error(
            matrix64, rhs64, solution, matrix_inf_norm
        )
    solve_s = time.perf_counter() - solve_start if measure_timing else None
    total_s = time.perf_counter() - total_start if measure_timing else None

    l_dtype = str(lu.L.dtype)
    u_dtype = str(lu.U.dtype)
    expected_dtype = expected_factor_dtype(method)
    if lu.L.dtype != expected_dtype or lu.U.dtype != expected_dtype:
        raise RuntimeError(
            f"Requested {expected_dtype} factors but SuperLU returned "
            f"L={lu.L.dtype}, U={lu.U.dtype}."
        )
    if not np.all(np.isfinite(solution)):
        raise FloatingPointError(f"{method} returned non-finite solution values.")
    forward_error = float(
        np.linalg.norm(solution - reference, ord=np.inf)
        / np.linalg.norm(reference, ord=np.inf)
    )
    final_backward_error = normalized_backward_error(
        matrix64, rhs64, solution, matrix_inf_norm
    )
    numeric_values = [forward_error, final_backward_error, *backward_error_history]
    if not np.all(np.isfinite(numeric_values)):
        raise FloatingPointError(f"{method} produced a non-finite error metric.")
    value_bytes, index_bytes, total_bytes = factor_storage(lu)

    return {
        "factor_dtype": str(expected_dtype),
        "l_factor_dtype": l_dtype,
        "u_factor_dtype": u_dtype,
        "factorization_s": factorization_s,
        "solve_s": solve_s,
        "total_s": total_s,
        "relative_forward_error": forward_error,
        "normalized_backward_error": final_backward_error,
        "initial_mixed_backward_error": initial_backward_error,
        "final_mixed_backward_error": (
            final_backward_error if method == "mixed" else None
        ),
        "refinement_corrections": iterations,
        "backward_error_history_json": (
            json.dumps(backward_error_history, separators=(",", ":"))
            if method == "mixed"
            else None
        ),
        "factor_value_bytes": value_bytes,
        "factor_index_bytes": index_bytes,
        "factor_storage_bytes": total_bytes,
        "meets_backward_error_tolerance": (
            final_backward_error <= BACKWARD_ERROR_TOLERANCE
        ),
    }


def available_physical_memory() -> tuple[int | None, int | None]:
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys), int(status.ullAvailPhys)
    return None, None


def default_grid_sizes(available_bytes: int | None) -> tuple[int, ...]:
    if available_bytes is not None and available_bytes >= MIN_AVAILABLE_BYTES_FOR_256:
        return BASE_GRID_SIZES + (LARGE_GRID_SIZE,)
    return BASE_GRID_SIZES


def environment_metadata() -> dict[str, Any]:
    total_memory, available_memory = available_physical_memory()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.uname().processor,
        "logical_cpu_count": os.cpu_count(),
        "physical_memory_total_bytes": total_memory,
        "physical_memory_available_at_start_bytes": available_memory,
        "thread_environment": {
            key: os.environ.get(key) for key in THREAD_ENVIRONMENT_KEYS
        },
    }


def method_order(trial_index: int) -> tuple[str, ...]:
    offset = (trial_index - 1) % len(METHODS)
    return METHODS[offset:] + METHODS[:offset]


def _failure_record(
    n: int,
    method: str,
    trial_type: str,
    trial_index: int,
    scheduled_position: int | None,
    execution_sequence: int | None,
    status: str,
    error: str,
) -> dict[str, Any]:
    row = {field: None for field in TRIAL_FIELDS}
    row.update(
        {
            "grid_n": n,
            "unknowns": n * n,
            "method": method,
            "trial_type": trial_type,
            "trial_index": trial_index,
            "scheduled_position": scheduled_position,
            "execution_sequence": execution_sequence,
            "status": status,
            "error": error,
        }
    )
    return row


def _success_record(
    n: int,
    method: str,
    trial_type: str,
    trial_index: int,
    scheduled_position: int,
    execution_sequence: int,
    data: dict[str, Any],
) -> dict[str, Any]:
    row = {field: None for field in TRIAL_FIELDS}
    row.update(
        {
            "grid_n": n,
            "unknowns": n * n,
            "method": method,
            "trial_type": trial_type,
            "trial_index": trial_index,
            "scheduled_position": scheduled_position,
            "execution_sequence": execution_sequence,
            "status": "ok",
            "error": None,
        }
    )
    row.update(data)
    return row


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "q1": None, "q3": None, "iqr": None}
    q1, median, q3 = np.quantile(
        np.asarray(values, dtype=np.float64), (0.25, 0.5, 0.75), method="linear"
    )
    return {
        "median": float(median),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
    }


def _median_history(rows: list[dict[str, Any]]) -> list[float] | None:
    histories = [
        json.loads(row["backward_error_history_json"])
        for row in rows
        if row["backward_error_history_json"]
    ]
    if not histories:
        return None
    longest = max(len(history) for history in histories)
    return [
        float(np.median([history[index] for history in histories if len(history) > index]))
        for index in range(longest)
    ]


def summarize_method(
    n: int,
    method: str,
    trial_rows: list[dict[str, Any]],
    repetitions: int,
) -> dict[str, Any]:
    method_rows = [
        row
        for row in trial_rows
        if row["grid_n"] == n
        and row["method"] == method
        and row["trial_type"] == "timed"
    ]
    successful = [row for row in method_rows if row["status"] == "ok"]
    failed = [row for row in method_rows if row["status"] != "ok"]
    setup_errors = [
        row["error"]
        for row in trial_rows
        if row["grid_n"] == n
        and row["method"] == method
        and row["trial_type"] == "setup_failure"
        and row["error"]
    ]
    if len(successful) == repetitions and not failed:
        status = "ok"
    elif successful:
        status = "partial"
    else:
        status = "failed"
    errors = sorted(
        {row["error"] for row in failed if row["error"]} | set(setup_errors)
    )
    complete_repetition_set = len(successful) == repetitions and not failed
    target_reached = (
        bool(
            complete_repetition_set
            and all(row["meets_backward_error_tolerance"] for row in successful)
        )
        if successful
        else None
    )

    result: dict[str, Any] = {field: None for field in RESULT_FIELDS}
    result.update(
        {
            "grid_n": n,
            "unknowns": n * n,
            "method": method,
            "status": status,
            "error": " | ".join(errors) if errors else None,
            "repetitions_requested": repetitions,
            "successful_timed_trials": len(successful),
            "failed_timed_trials": len(failed),
            "convergence_target_reached": target_reached,
            "refinement_converged": (
                target_reached if method == "mixed"
                else None
            ),
        }
    )

    if successful:
        dtype_values = sorted({row["factor_dtype"] for row in successful})
        result["factor_dtype"] = (
            dtype_values[0] if len(dtype_values) == 1 else ",".join(dtype_values)
        )
        for metric, raw_field in (
            ("factorization_s", "factorization_s"),
            ("solve_s", "solve_s"),
            ("total_s", "total_s"),
        ):
            summary = _quantiles([float(row[raw_field]) for row in successful])
            result[f"median_{metric}"] = summary["median"]
            result[f"q1_{metric}"] = summary["q1"]
            result[f"q3_{metric}"] = summary["q3"]
            result[f"iqr_{metric}"] = summary["iqr"]
        result["relative_forward_error"] = float(
            np.median([row["relative_forward_error"] for row in successful])
        )
        result["normalized_backward_error"] = float(
            np.median([row["normalized_backward_error"] for row in successful])
        )
        result["median_refinement_corrections"] = float(
            np.median([row["refinement_corrections"] for row in successful])
        )
        for metric in ("factor_value_bytes", "factor_index_bytes", "factor_storage_bytes"):
            result[metric] = int(np.median([row[metric] for row in successful]))

        if method == "mixed":
            result["initial_mixed_backward_error"] = float(
                np.median(
                    [row["initial_mixed_backward_error"] for row in successful]
                )
            )
            result["final_mixed_backward_error"] = float(
                np.median([row["final_mixed_backward_error"] for row in successful])
            )
            history = _median_history(successful)
            result["median_backward_error_history_json"] = (
                json.dumps(history, separators=(",", ":")) if history else None
            )

    return result


def add_comparisons(
    size_results: list[dict[str, Any]],
    size_trial_rows: list[dict[str, Any]],
) -> None:
    by_method = {row["method"]: row for row in size_results}
    fp64 = by_method["fp64"]
    mixed = by_method["mixed"]
    fp64_trials = {
        row["trial_index"]: row
        for row in size_trial_rows
        if row["method"] == "fp64"
        and row["trial_type"] == "timed"
        and row["status"] == "ok"
    }
    mixed_trials = {
        row["trial_index"]: row
        for row in size_trial_rows
        if row["method"] == "mixed"
        and row["trial_type"] == "timed"
        and row["status"] == "ok"
    }
    speedups = [
        float(fp64_trials[index]["total_s"]) / float(mixed_trials[index]["total_s"])
        for index in sorted(fp64_trials.keys() & mixed_trials.keys())
    ]
    speed_summary = _quantiles(speedups)
    mixed["median_speedup_vs_fp64"] = speed_summary["median"]
    mixed["q1_speedup_vs_fp64"] = speed_summary["q1"]
    mixed["q3_speedup_vs_fp64"] = speed_summary["q3"]
    mixed["iqr_speedup_vs_fp64"] = speed_summary["iqr"]
    mixed["paired_speedup_trials"] = len(speedups)
    if fp64["median_total_s"] and mixed["median_total_s"]:
        mixed["speedup_from_median_totals"] = (
            fp64["median_total_s"] / mixed["median_total_s"]
        )
    if fp64["factor_storage_bytes"] and mixed["factor_storage_bytes"] is not None:
        mixed["storage_reduction_vs_fp64_percent"] = 100.0 * (
            1.0 - mixed["factor_storage_bytes"] / fp64["factor_storage_bytes"]
        )


def _atomic_write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _write_checkpoint(
    output_dir: Path,
    metadata: dict[str, Any],
    configuration: dict[str, Any],
    results: list[dict[str, Any]],
    trial_rows: list[dict[str, Any]],
    run_status: str,
) -> None:
    _atomic_write_csv(output_dir / "results.csv", RESULT_FIELDS, results)
    _atomic_write_csv(output_dir / "trial_results.csv", TRIAL_FIELDS, trial_rows)
    payload = {
        "run_status": run_status,
        "metadata": metadata,
        "configuration": configuration,
        "results": results,
        "raw_trial_file": "trial_results.csv",
    }
    temporary = output_dir / "results.json.tmp"
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(output_dir / "results.json")


def run_experiment(
    sizes: tuple[int, ...],
    repetitions: int,
    output_dir: Path,
    metadata: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if repetitions < 1:
        raise ValueError("Repetitions must be at least one.")
    if not sizes or any(n < 1 for n in sizes) or len(set(sizes)) != len(sizes):
        raise ValueError("Provide unique positive grid sizes.")
    output_dir.mkdir(parents=True, exist_ok=True)
    environment = metadata or environment_metadata()
    available_memory = environment.get(
        "physical_memory_available_at_start_bytes"
    )
    configuration = {
        "grid_sizes": list(sizes),
        "large_grid_policy": {
            "grid_n": LARGE_GRID_SIZE,
            "available_memory_threshold_bytes": MIN_AVAILABLE_BYTES_FOR_256,
            "available_memory_at_start_bytes": available_memory,
            "included_in_this_run": LARGE_GRID_SIZE in sizes,
            "would_be_included_by_default": (
                LARGE_GRID_SIZE in default_grid_sizes(available_memory)
            ),
        },
        "repetitions_per_method_and_size": repetitions,
        "untimed_warmups_per_method_and_size": 1,
        "method_order": list(METHODS),
        "timed_order_schedule": [
            list(method_order(index)) for index in range(1, repetitions + 1)
        ],
        "backward_error_tolerance": BACKWARD_ERROR_TOLERANCE,
        "max_refinement_corrections": MAX_REFINEMENT_ITERATIONS,
        "manufactured_reference": (
            "sin(pi*x)sin(pi*y) + 0.25 sin(3pi*x)sin(2pi*y)"
        ),
        "matrix": (
            "Five-point negative Laplacian, h=1/(n+1), "
            "homogeneous Dirichlet boundary conditions"
        ),
        "timing": {
            "clock": "time.perf_counter wall clock",
            "factorization": "splu call only",
            "solve": "initial solve and, for mixed, FP64 residual/refinement corrections",
            "total": (
                "dtype conversion and CSC preparation through factorization "
                "and solve/refinement; excludes validation and storage accounting"
            ),
            "iqr": "linear-interpolated Q3 minus Q1",
            "speedup": (
                "paired FP64 total / mixed total for equal trial_index; "
                "median and IQR are computed over paired trial ratios"
            ),
        },
        "factor_storage": (
            "L/U data bytes plus each factor's indices and indptr bytes; "
            "excludes permutations, workspaces, and total process memory"
        ),
    }

    results: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []
    _write_checkpoint(
        output_dir, environment, configuration, results, trial_rows, "in_progress"
    )

    for n in sizes:
        size_trial_start = len(trial_rows)
        try:
            matrix64 = build_poisson_matrix(n)
            reference = manufactured_solution(n)
            rhs64 = np.asarray(matrix64 @ reference, dtype=np.float64)
            if not np.all(np.isfinite(rhs64)):
                raise FloatingPointError("System right-hand side is non-finite.")
            matrix_inf_norm = float(
                np.asarray(abs(matrix64).sum(axis=1)).ravel().max()
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            print(f"ERROR setting up n={n}: {message}", file=sys.stderr)
            for method in METHODS:
                trial_rows.append(
                    _failure_record(
                        n, method, "setup_failure", 0, None, None, "failed", message
                    )
                )
                results.append(
                    summarize_method(n, method, trial_rows, repetitions)
                )
            _write_checkpoint(
                output_dir,
                environment,
                configuration,
                results,
                trial_rows,
                "in_progress",
            )
            continue

        warmup_failures: dict[str, str] = {}
        for warmup_position, method in enumerate(METHODS, start=1):
            try:
                warmup = run_trial(
                    method,
                    matrix64,
                    rhs64,
                    reference,
                    matrix_inf_norm,
                    measure_timing=False,
                )
                trial_rows.append(
                    _success_record(
                        n, method, "warmup", 0, warmup_position, warmup_position, warmup
                    )
                )
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                warmup_failures[method] = message
                print(
                    f"ERROR warm-up n={n} method={method}: {message}",
                    file=sys.stderr,
                )
                trial_rows.append(
                    _failure_record(
                        n,
                        method,
                        "warmup",
                        0,
                        warmup_position,
                        warmup_position,
                        "failed",
                        message,
                    )
                )

        failed_methods = dict(warmup_failures)
        for trial_index in range(1, repetitions + 1):
            order = method_order(trial_index)
            for position, method in enumerate(order, start=1):
                execution_sequence = (trial_index - 1) * len(METHODS) + position
                if method in failed_methods:
                    trial_rows.append(
                        _failure_record(
                            n,
                            method,
                            "timed",
                            trial_index,
                            position,
                            execution_sequence,
                            "skipped_after_prior_failure",
                            failed_methods[method],
                        )
                    )
                    continue
                try:
                    data = run_trial(
                        method,
                        matrix64,
                        rhs64,
                        reference,
                        matrix_inf_norm,
                        measure_timing=True,
                    )
                    trial_rows.append(
                        _success_record(
                            n,
                            method,
                            "timed",
                            trial_index,
                            position,
                            execution_sequence,
                            data,
                        )
                    )
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    failed_methods[method] = message
                    print(
                        f"ERROR n={n} trial={trial_index} method={method}: {message}",
                        file=sys.stderr,
                    )
                    trial_rows.append(
                        _failure_record(
                            n,
                            method,
                            "timed",
                            trial_index,
                            position,
                            execution_sequence,
                            "failed",
                            message,
                        )
                    )

        size_trial_rows = trial_rows[size_trial_start:]
        size_results = [
            summarize_method(n, method, size_trial_rows, repetitions)
            for method in METHODS
        ]
        add_comparisons(size_results, size_trial_rows)
        results.extend(size_results)
        for result in size_results:
            print(
                f"n={n:>4} {result['method']:>5} "
                f"status={result['status']} "
                f"total median={result['median_total_s']} "
                f"IQR={result['iqr_total_s']} "
                f"fwd={result['relative_forward_error']} "
                f"back={result['normalized_backward_error']} "
                f"iterations={result['median_refinement_corrections']}"
            )
        _write_checkpoint(
            output_dir,
            environment,
            configuration,
            results,
            trial_rows,
            "in_progress",
        )

    _write_checkpoint(
        output_dir, environment, configuration, results, trial_rows, "complete"
    )
    return results, trial_rows


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        help="interior grid widths (default adds 256 if >=2 GiB RAM is available)",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=DEFAULT_REPETITIONS,
        help=f"timed trials per method and size (default: {DEFAULT_REPETITIONS})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="directory for results.csv, trial_results.csv, and results.json",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing existing result files in the output directory",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    metadata = environment_metadata()
    available = metadata["physical_memory_available_at_start_bytes"]
    sizes = tuple(args.sizes) if args.sizes else default_grid_sizes(available)
    output_dir = args.output_dir
    output_files = (
        output_dir / "results.csv",
        output_dir / "trial_results.csv",
        output_dir / "results.json",
    )
    existing = [path for path in output_files if path.exists()]
    if existing and not args.overwrite:
        parser = argparse.ArgumentParser()
        parser.error(
            "result files already exist; preserve them and rerun with --overwrite "
            "to replace them: " + ", ".join(str(path) for path in existing)
        )
    print(
        f"Available physical memory at start: "
        f"{available / 1024**3:.2f} GiB"
        if available is not None
        else "Available physical memory unavailable; using conservative default sizes."
    )
    print(f"Running grids {sizes}, {args.repetitions} repetitions/method/grid.")
    run_experiment(sizes, args.repetitions, output_dir, metadata=metadata)
    print(f"Wrote results to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
