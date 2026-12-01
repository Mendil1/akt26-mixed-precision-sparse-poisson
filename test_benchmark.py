"""Focused validation tests for the mixed-precision benchmark."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

from benchmark import (
    BACKWARD_ERROR_TOLERANCE,
    METHODS,
    _quantiles,
    build_poisson_matrix,
    default_grid_sizes,
    factor_storage,
    method_order,
    manufactured_solution,
    run_experiment,
    run_trial,
)
from generate_plots import FIGURE_NAMES, generate_plots, sha256


class BenchmarkNumericsTests(unittest.TestCase):
    def test_poisson_stencil_is_symmetric_positive_definite(self) -> None:
        n = 4
        matrix = build_poisson_matrix(n).toarray()
        scale = (n + 1) ** 2
        expected = np.zeros_like(matrix)
        for i in range(n):
            for j in range(n):
                row = i * n + j
                expected[row, row] = 4.0 * scale
                if i > 0:
                    expected[row, row - n] = -scale
                if i < n - 1:
                    expected[row, row + n] = -scale
                if j > 0:
                    expected[row, row - 1] = -scale
                if j < n - 1:
                    expected[row, row + 1] = -scale
        self.assertTrue(np.array_equal(matrix, expected))
        self.assertTrue(np.allclose(matrix, matrix.T))
        self.assertTrue(np.allclose(np.diag(matrix), 4.0 * scale))
        self.assertGreater(float(np.linalg.eigvalsh(matrix)[0]), 0.0)
        self.assertEqual(matrix.shape, (n * n, n * n))

    def test_manufactured_solution_solves_the_discrete_system(self) -> None:
        from benchmark import build_poisson_matrix

        n = 7
        matrix = build_poisson_matrix(n)
        reference = manufactured_solution(n)
        rhs = matrix @ reference
        computed = spla.splu(matrix.tocsc()).solve(rhs)
        relative_error = np.linalg.norm(computed - reference, np.inf) / np.linalg.norm(
            reference, np.inf
        )
        self.assertLess(relative_error, 1e-12)

    def test_factor_precision_and_mixed_refinement_are_explicit(self) -> None:
        from benchmark import build_poisson_matrix

        n = 12
        matrix = build_poisson_matrix(n)
        reference = manufactured_solution(n)
        rhs = np.asarray(matrix @ reference, dtype=np.float64)
        norm = float(np.asarray(abs(matrix).sum(axis=1)).ravel().max())
        fp64 = run_trial(
            "fp64", matrix, rhs, reference, norm, measure_timing=False
        )
        fp32 = run_trial(
            "fp32", matrix, rhs, reference, norm, measure_timing=False
        )
        mixed = run_trial(
            "mixed", matrix, rhs, reference, norm, measure_timing=False
        )
        self.assertEqual(fp64["factor_dtype"], "float64")
        self.assertEqual(fp64["l_factor_dtype"], "float64")
        self.assertEqual(fp64["u_factor_dtype"], "float64")
        self.assertEqual(fp32["factor_dtype"], "float32")
        self.assertEqual(fp32["l_factor_dtype"], "float32")
        self.assertEqual(fp32["u_factor_dtype"], "float32")
        self.assertEqual(mixed["factor_dtype"], "float32")
        self.assertTrue(mixed["meets_backward_error_tolerance"])
        self.assertLessEqual(
            mixed["final_mixed_backward_error"], BACKWARD_ERROR_TOLERANCE
        )
        history = json.loads(mixed["backward_error_history_json"])
        self.assertEqual(len(history), mixed["refinement_corrections"] + 1)
        self.assertGreater(history[0], history[-1])

    def test_factor_storage_counts_values_and_indices(self) -> None:
        n = 5
        lu = spla.splu(build_poisson_matrix(n).astype(np.float32).tocsc())
        value_bytes, index_bytes, total_bytes = factor_storage(lu)
        expected_values = lu.L.data.nbytes + lu.U.data.nbytes
        expected_indices = sum(
            array.nbytes
            for factor in (lu.L, lu.U)
            for array in (factor.indices, factor.indptr)
        )
        self.assertEqual(value_bytes, expected_values)
        self.assertEqual(index_bytes, expected_indices)
        self.assertEqual(total_bytes, expected_values + expected_indices)

    def test_nonfinite_solution_is_rejected(self) -> None:
        n = 5
        matrix = build_poisson_matrix(n)
        reference = manufactured_solution(n)
        rhs = np.asarray(matrix @ reference, dtype=np.float64)
        rhs[0] = np.inf
        norm = float(np.asarray(abs(matrix).sum(axis=1)).ravel().max())
        with self.assertRaises(FloatingPointError):
            run_trial(
                "fp64", matrix, rhs, reference, norm, measure_timing=False
            )

    def test_execution_order_is_balanced_over_ten_trials(self) -> None:
        for method in METHODS:
            positions = Counter(
                order.index(method)
                for order in (method_order(index) for index in range(1, 11))
            )
            counts = [positions[position] for position in range(len(METHODS))]
            self.assertLessEqual(max(counts) - min(counts), 1)

    def test_256_default_is_gated_by_available_memory(self) -> None:
        self.assertEqual(default_grid_sizes(None), (32, 64, 96, 128, 192))
        self.assertNotIn(
            256, default_grid_sizes(2 * 1024**3 - 1)
        )
        self.assertEqual(
            default_grid_sizes(2 * 1024**3),
            (32, 64, 96, 128, 192, 256),
        )

    def test_quantiles_report_median_and_interquartile_range(self) -> None:
        summary = _quantiles([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(summary["median"], 3.0)
        self.assertEqual(summary["q1"], 2.0)
        self.assertEqual(summary["q3"], 4.0)
        self.assertEqual(summary["iqr"], 2.0)


class BenchmarkOutputTests(unittest.TestCase):
    def test_raw_trials_reproduce_aggregates_speedups_and_figures(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results, trials = run_experiment(
                (8,), 2, root, metadata={"test_environment": True}
            )
            self.assertEqual(len(results), len(METHODS))
            self.assertEqual(
                sum(row["trial_type"] == "warmup" for row in trials), 3
            )
            self.assertEqual(
                sum(row["trial_type"] == "timed" for row in trials), 6
            )
            self.assertTrue(all(row["status"] == "ok" for row in trials))

            fp64 = next(row for row in results if row["method"] == "fp64")
            mixed = next(row for row in results if row["method"] == "mixed")
            fp64_times = [
                row["total_s"]
                for row in trials
                if row["method"] == "fp64" and row["trial_type"] == "timed"
            ]
            mixed_times = {
                row["trial_index"]: row["total_s"]
                for row in trials
                if row["method"] == "mixed" and row["trial_type"] == "timed"
            }
            raw_speedups = [
                fp64_time / mixed_times[index]
                for index, fp64_time in enumerate(fp64_times, start=1)
            ]
            speedup_summary = _quantiles(raw_speedups)
            self.assertAlmostEqual(
                fp64["median_total_s"], float(np.median(fp64_times))
            )
            self.assertAlmostEqual(mixed["median_speedup_vs_fp64"], speedup_summary["median"])
            self.assertAlmostEqual(mixed["iqr_speedup_vs_fp64"], speedup_summary["iqr"])

            with (root / "trial_results.csv").open(
                newline="", encoding="utf-8"
            ) as source:
                written_trials = list(csv.DictReader(source))
            self.assertEqual(len(written_trials), len(trials))
            with (root / "results.json").open(encoding="utf-8") as source:
                payload = json.load(source)
            self.assertEqual(payload["run_status"], "complete")
            self.assertEqual(len(payload["results"]), len(METHODS))

            figure_dir = root / "figures"
            generated = generate_plots(
                root / "results.csv", root / "trial_results.csv", figure_dir
            )
            self.assertEqual([path.name for path in generated], list(FIGURE_NAMES))
            manifest = json.loads(
                (figure_dir / "figures_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                manifest["source_results_sha256"], sha256(root / "results.csv")
            )
            self.assertEqual(
                manifest["source_trial_results_sha256"],
                sha256(root / "trial_results.csv"),
            )
            for path in generated:
                self.assertGreater(path.stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()
