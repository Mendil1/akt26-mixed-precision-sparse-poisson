#!/usr/bin/env python3
"""Generate five figures and a source-data manifest from v2 benchmark outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = ("fp64", "fp32", "mixed")
LABELS = {"fp64": "FP64", "fp32": "FP32", "mixed": "Mixed precision"}
COLORS = {"fp64": "#2563a6", "fp32": "#df8120", "mixed": "#25845b"}
FIGURE_NAMES = (
    "runtime_vs_problem_size.png",
    "mixed_precision_speedup.png",
    "factor_storage_comparison.png",
    "forward_backward_errors.png",
    "refinement_convergence.png",
)
FIGURE_DPI = 300


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    if not rows:
        raise ValueError(f"No data rows found in {path}.")
    return rows


def _successful(row: dict[str, str]) -> bool:
    return row["status"] in ("ok", "partial")


def _number(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "")
    if value in ("", None):
        return None
    result = float(value)
    return result if np.isfinite(result) else None


def _method_rows(
    results: list[dict[str, str]], method: str
) -> list[dict[str, str]]:
    return sorted(
        [
            row
            for row in results
            if row["method"] == method and _successful(row)
        ],
        key=lambda row: int(row["grid_n"]),
    )


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_runtime(results: list[dict[str, str]], path: Path) -> None:
    fig, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    plotted = False
    for method in METHODS:
        rows = [
            row for row in _method_rows(results, method)
            if _number(row, "median_total_s") is not None
        ]
        if not rows:
            continue
        x = np.asarray([int(row["grid_n"]) for row in rows])
        med = np.asarray([float(row["median_total_s"]) for row in rows])
        lower = np.asarray(
            [med[i] - float(row["q1_total_s"]) for i, row in enumerate(rows)]
        )
        upper = np.asarray(
            [float(row["q3_total_s"]) - med[i] for i, row in enumerate(rows)]
        )
        axis.errorbar(
            x,
            med,
            yerr=np.vstack((lower, upper)),
            marker="o",
            capsize=3,
            linewidth=1.8,
            color=COLORS[method],
            label=LABELS[method],
        )
        plotted = True
    axis.set(
        title="End-to-end runtime by grid size",
        xlabel="Interior grid width n",
        ylabel="Total wall time (s), median and Q1–Q3",
    )
    axis.set_yscale("log")
    axis.grid(True, which="both", alpha=0.25)
    if plotted:
        axis.legend(frameon=False)
    else:
        axis.text(0.5, 0.5, "No successful timing data", ha="center", va="center")
    _save(fig, path)


def plot_speedup(results: list[dict[str, str]], path: Path) -> None:
    rows = [
        row
        for row in results
        if row["method"] == "mixed"
        and _successful(row)
        and _number(row, "median_speedup_vs_fp64") is not None
    ]
    fig, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    if rows:
        rows.sort(key=lambda row: int(row["grid_n"]))
        x = np.asarray([int(row["grid_n"]) for row in rows])
        med = np.asarray([float(row["median_speedup_vs_fp64"]) for row in rows])
        lower = np.asarray(
            [med[i] - float(row["q1_speedup_vs_fp64"]) for i, row in enumerate(rows)]
        )
        upper = np.asarray(
            [float(row["q3_speedup_vs_fp64"]) - med[i] for i, row in enumerate(rows)]
        )
        axis.errorbar(
            x,
            med,
            yerr=np.vstack((lower, upper)),
            marker="o",
            capsize=4,
            linewidth=1.8,
            color=COLORS["mixed"],
            label="Paired-trial median (Q1–Q3)",
        )
        axis.axhline(1.0, color="#555555", linestyle="--", linewidth=1.2, label="Parity")
        axis.legend(frameon=False)
    else:
        axis.text(0.5, 0.5, "No paired speedup data", ha="center", va="center")
    axis.set(
        title="Mixed-precision speedup relative to FP64",
        xlabel="Interior grid width n",
        ylabel="Paired total-time ratio (FP64 / mixed)",
    )
    axis.grid(True, alpha=0.25)
    _save(fig, path)


def plot_factor_storage(results: list[dict[str, str]], path: Path) -> None:
    fp64 = {int(row["grid_n"]): row for row in _method_rows(results, "fp64")}
    mixed = {int(row["grid_n"]): row for row in _method_rows(results, "mixed")}
    sizes = sorted(
        n
        for n in fp64.keys() & mixed.keys()
        if _number(fp64[n], "factor_storage_bytes") is not None
        and _number(mixed[n], "factor_storage_bytes") is not None
    )
    fig, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    if sizes:
        width = 0.36
        x = np.arange(len(sizes), dtype=np.float64)
        for method, data, offset in (
            ("fp64", fp64, -width / 2),
            ("mixed", mixed, width / 2),
        ):
            mib = [
                float(data[n]["factor_storage_bytes"]) / 1024**2 for n in sizes
            ]
            axis.bar(
                x + offset,
                mib,
                width,
                color=COLORS[method],
                label=LABELS[method],
            )
        axis.set_xticks(x, [str(n) for n in sizes])
        axis.legend(frameon=False)
    else:
        axis.text(0.5, 0.5, "No factor-storage data", ha="center", va="center")
    axis.set(
        title="Sparse LU factor-array storage",
        xlabel="Interior grid width n",
        ylabel="L + U stored arrays (MiB)",
    )
    axis.grid(True, axis="y", alpha=0.25)
    _save(fig, path)


def plot_errors(results: list[dict[str, str]], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    plotted = [False, False]
    for method in METHODS:
        rows = _method_rows(results, method)
        for index, (axis, field) in enumerate(
            zip(axes, ("relative_forward_error", "normalized_backward_error"))
        ):
            selected = [
                row for row in rows if _number(row, field) is not None
            ]
            if not selected:
                continue
            axis.plot(
                [int(row["grid_n"]) for row in selected],
                [
                    max(float(row[field]), np.finfo(np.float64).tiny)
                    for row in selected
                ],
                marker="o",
                linewidth=1.8,
                color=COLORS[method],
                label=LABELS[method],
            )
            plotted[index] = True
    axes[0].set(
        title="Relative forward error",
        ylabel=r"$\|x-x_{ref}\|_\infty/\|x_{ref}\|_\infty$",
    )
    axes[1].set(
        title="Normalized backward error",
        ylabel=r"$\|b-Ax\|_\infty/(\|A\|_\infty\|x\|_\infty+\|b\|_\infty)$",
    )
    for index, axis in enumerate(axes):
        axis.set_xlabel("Interior grid width n")
        axis.set_yscale("log")
        axis.grid(True, which="both", alpha=0.25)
        if plotted[index]:
            axis.legend(frameon=False)
        else:
            axis.text(0.5, 0.5, "No successful error data", ha="center", va="center")
    axes[1].axhline(
        10.0 * np.finfo(np.float64).eps,
        color="#555555",
        linestyle="--",
        linewidth=1.2,
        label=r"$10\epsilon_{64}$ target",
    )
    axes[1].legend(frameon=False)
    _save(fig, path)


def plot_convergence(
    trial_rows: list[dict[str, str]], path: Path
) -> None:
    successful = [
        row
        for row in trial_rows
        if row["method"] == "mixed"
        and row["trial_type"] == "timed"
        and row["status"] == "ok"
        and row["backward_error_history_json"]
    ]
    fig, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    sizes = sorted({int(row["grid_n"]) for row in successful})
    for n in sizes:
        histories = [
            json.loads(row["backward_error_history_json"])
            for row in successful
            if int(row["grid_n"]) == n
        ]
        longest = max(map(len, histories))
        medians, q1s, q3s = [], [], []
        for index in range(longest):
            values = np.asarray(
                [history[index] for history in histories if len(history) > index],
                dtype=np.float64,
            )
            q1, median, q3 = np.quantile(values, (0.25, 0.5, 0.75))
            medians.append(max(float(median), np.finfo(np.float64).tiny))
            q1s.append(max(float(q1), np.finfo(np.float64).tiny))
            q3s.append(max(float(q3), np.finfo(np.float64).tiny))
        steps = np.arange(longest)
        color = plt.get_cmap("viridis")(
            sizes.index(n) / max(len(sizes) - 1, 1)
        )
        axis.plot(steps, medians, marker="o", color=color, label=f"n={n}")
        axis.fill_between(steps, q1s, q3s, color=color, alpha=0.15)
    axis.axhline(
        10.0 * np.finfo(np.float64).eps,
        color="#a33a3a",
        linestyle="--",
        linewidth=1.2,
        label=r"$10\epsilon_{64}$ target",
    )
    axis.set(
        title="Mixed-precision refinement convergence",
        xlabel="Refinement correction number (0 = initial FP32 solve)",
        ylabel="Normalized backward error",
    )
    axis.set_yscale("log")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(frameon=False, ncol=2)
    _save(fig, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_plots(
    results_path: Path, trials_path: Path, output_dir: Path
) -> list[Path]:
    results = _read_csv(results_path)
    trials = _read_csv(trials_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    functions = (
        plot_runtime,
        plot_speedup,
        plot_factor_storage,
        plot_errors,
    )
    paths = [output_dir / name for name in FIGURE_NAMES]
    for function, path in zip(functions, paths):
        function(results, path)
    plot_convergence(trials, paths[-1])

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_results_csv": str(results_path),
        "source_results_sha256": sha256(results_path),
        "source_trial_results_csv": str(trials_path),
        "source_trial_results_sha256": sha256(trials_path),
        "dpi": FIGURE_DPI,
        "figures": [
            {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in paths
        ],
    }
    (output_dir / "figures_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results.csv"))
    parser.add_argument(
        "--trials", type=Path, default=Path("trial_results.csv")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("figures_v2"))
    args = parser.parse_args()
    figures = generate_plots(args.results, args.trials, args.output_dir)
    for figure in figures:
        print(f"Wrote {figure}")
    print(f"Wrote {args.output_dir / 'figures_manifest.json'}")


if __name__ == "__main__":
    main()
