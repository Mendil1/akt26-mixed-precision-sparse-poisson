# Accuracy, Storage, and Performance Trade-offs in Mixed-Precision Sparse Solvers: A Reproducible 2D Poisson Study

## Project overview

This project is a reproducible empirical case study of three sparse direct
solution strategies for a two-dimensional Poisson problem:

1. FP64 sparse LU factorization and solve.
2. FP32 sparse LU factorization and solve.
3. FP32 sparse LU factorization with FP64-residual iterative refinement.

The study asks whether a lower-precision factorization can reduce sparse
factor storage and recover high solution accuracy, and whether that trade-off
also improves end-to-end runtime. The implementation uses Python, NumPy,
SciPy, and SciPy SuperLU. The research was conducted on a **single Windows
CPU**; it is not a distributed-HPC, GPU, energy-efficiency, or supercomputer
benchmark.

## Author and affiliation

**MENDIL Mohamed Ali**
Institut Supérieur d'Informatique et de Mathématiques de Monastir (ISIMM), University of Monastir, Tunisia.
GitHub: [Mendil1](https://github.com/Mendil1)

## Research question and methods

The test matrix is the five-point finite-difference discretization of the
negative Laplacian on an `n × n` interior grid with homogeneous Dirichlet
boundary conditions. With `h = 1/(n+1)`,

`A = (I ⊗ T + T ⊗ I) / h²`, where `T = tridiag(-1, 2, -1)`.

The tested interior widths are `n = 32, 64, 96, 128, 192, 256`. A smooth
manufactured discrete reference is evaluated at the interior points:

`x_ref = sin(πx) sin(πy) + 0.25 sin(3πx) sin(2πy)`.

The right-hand side is formed in FP64 as `b = A x_ref`. This validates the
linear solve against a known solution of the **discrete** system; it is not a
measurement of continuum PDE discretization error.

For mixed precision, SuperLU factors an FP32 matrix. The initial solution and
correction solves use those FP32 factors; each residual is evaluated against
the original FP64 matrix and right-hand side, and corrections are accumulated
into an FP64 solution. The benchmark checks the actual L and U factor dtypes.
The stopping target is the normalized infinity-norm backward error

`||b − Ax||∞ / (||A||∞ ||x||∞ + ||b||∞) ≤ 10 ε(FP64)`,

where `10 ε(FP64) ≈ 2.220446049250313 × 10⁻¹⁵`.

## Experimental methodology

- One untimed warm-up and ten timed trials per method and grid.
- Method order is rotated across repetitions to balance execution position.
- Factorization, solve/refinement, and total wall time are recorded separately.
- Total time includes precision conversion, CSC preparation, factorization,
  and solve/refinement. Validation and factor-storage accounting are excluded.
- Timing summaries include the median and Q1–Q3/IQR. Q1–Q3 describe trial
  spread; they are **not confidence intervals**.
- Speedup is paired by trial index: each FP64 total is divided by the mixed
  total from the same trial. The reported value is the median of those paired
  ratios, not the ratio of the two median runtimes.
- Sparse factor storage sums the L/U value, index, and pointer arrays. It
  excludes permutations, temporary workspace, the original matrix, and total
  process memory.

## Installation and reproduction

The dependencies are listed in `requirements.txt` (minimum versions of
NumPy, SciPy, and Matplotlib). Python 3.10 or later is recommended. The
requirements file is not a lockfile; exact versions for the recorded run are
preserved in `results.json`.

In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest -v test_benchmark.py
```

Run the full benchmark into a new output directory to preserve the published
results:

```powershell
python benchmark.py --output-dir .\reproduction_run
```

The default grid list includes 256 when at least 2 GiB of physical memory is
available at startup; otherwise the benchmark uses 32–192 and records the
decision in `results.json`. The recorded run had about 3.47 GiB available and
included all six grids. Do not pass an explicit 256 grid on a machine without
sufficient available memory. The benchmark refuses to replace existing
result files unless `--overwrite` is explicitly supplied; use a fresh output
directory instead.

Generate figures from that run's CSV files:

```powershell
python generate_plots.py `
  --results .\reproduction_run\results.csv `
  --trials .\reproduction_run\trial_results.csv `
  --output-dir .\reproduction_run\figures
```

The script writes five PNG figures and a manifest containing SHA-256 hashes
of both CSV inputs and all generated figures. The checked-in `figures_v2/`
contains the figures generated for the recorded v2 results.

## Recorded results

The table below is transcribed from the existing `results.csv`. Runtime
columns are median total wall time in seconds. Paired speedup and factor
storage reduction are reported as distinct statistics.

| Interior width n | FP64 median total (s) | FP32 median total (s) | Mixed median total (s) | Paired median speedup | L/U factor-array storage reduction |
|---:|---:|---:|---:|---:|---:|
| 32  | 0.005086 | 0.003823 | 0.004719 | 0.747× | 32.73% |
| 64  | 0.017558 | 0.017646 | 0.017744 | 0.986× | 32.93% |
| 96  | 0.036897 | 0.032091 | 0.038074 | 1.020× | 33.00% |
| 128 | 0.072861 | 0.064255 | 0.064696 | 1.106× | 33.04% |
| 192 | 0.202320 | 0.167050 | 0.170905 | 1.174× | 33.08% |
| 256 | 0.483495 | 0.377823 | 0.373561 | 1.284× | 33.10% |

Across all 60 mixed-precision timed trials, refinement reached the specified
backward-error target in exactly two corrections. FP32 alone did not meet the
target. At the largest grid (`256 × 256`):

| Method | Relative forward error | Normalized backward error |
|---|---:|---:|
| FP64 | 1.689 × 10⁻¹³ | 5.003 × 10⁻¹⁶ |
| FP32 | 9.015 × 10⁻⁵ | 2.074 × 10⁻⁷ |
| Mixed precision | 9.511 × 10⁻¹³ | 1.864 × 10⁻¹⁵ |

The mixed result meets the `2.220 × 10⁻¹⁵` target, but its forward error is
not identical to FP64. At 256², stored L/U arrays occupied 75,435,184 bytes
for FP64 and 50,464,888 bytes for mixed precision. This is factor-array
storage only, not total or peak process memory.

## Interpretation and limitations

The measured speed advantage is **size-dependent**, not universal. The
paired median speedup was below parity at 32² and 64², close to parity at
96², and above parity for the larger grids in this run. At 256² all ten
paired trials favored mixed precision, but this remains evidence from one
CPU and one software configuration. Timing spread—particularly at smaller
sizes—and uncontrolled operating-system scheduling and CPU frequency limit
generalization.

This study uses one constant-coefficient 2D matrix family and one manufactured
right-hand side. It does not measure energy, GPU execution, distributed
memory, parallel speedup, total process memory, or continuum discretization
error. It does not claim novelty for iterative refinement. The findings
should be presented as a reproducible case study, not as a general claim
about HPC performance.

## Recorded environment

The metadata in `results.json` records Windows 11, Python 3.13.0, NumPy
2.4.4, SciPy 1.17.0, Matplotlib 3.10.8, and eight logical CPUs. The processor
is reported generically as `Intel64 Family 6 Model 126 Stepping 5`; the
metadata does not establish a more specific retail CPU model. Physical
memory was recorded as approximately 21.27 GB total, with approximately
3.72 GB available at the start of the benchmark. Thread-control environment
variables were unset. These details describe the recorded run and are not a
cross-platform performance claim.

## Project files

- `benchmark.py`, `test_benchmark.py` — benchmark implementation and focused
  validation tests.
- `generate_plots.py`, `figures_v2/` — plot generator, figures, and source
  data/hash manifest.
- `results.csv`, `trial_results.csv`, `results.json` — aggregate results, raw
  trials, and run metadata.
- `abstract_final.md`, `final_title.md`, `literature_review.md`,
  `research_contribution.md`, `claim_evidence_matrix.md`, and
  `research_notes.md` — research text, positioning, evidence, and methodology.
- `figures/` — legacy figures from the first experiment version;
  `figures_v2/` is the current figure set for the recorded v2 results.

The local `version1_backup/` and old ZIP archives are not part of the public
source release. The v2 CSV, JSON, source, tests, and figures remain included.

## References

1. N. J. Higham and T. Mary, “Mixed Precision Algorithms in Numerical Linear
   Algebra,” *Acta Numerica*, 31, 347–414, 2022.
   [https://doi.org/10.1017/S0962492922000022](https://doi.org/10.1017/S0962492922000022)
2. E. Carson and N. J. Higham, “Accelerating the Solution of Linear Systems
   by Iterative Refinement in Three Precisions,” *SIAM Journal on Scientific
   Computing*, 40(2), A817–A847, 2018.
   [https://doi.org/10.1137/17M1140819](https://doi.org/10.1137/17M1140819)
3. M. Zounon, N. J. Higham, C. Lucas, and F. Tisseur, “Performance Impact of
   Precision Reduction in Sparse Linear Systems Solvers,” *PeerJ Computer
   Science*, 8, e778, 2022.
   [https://doi.org/10.7717/peerj-cs.778](https://doi.org/10.7717/peerj-cs.778)
4. E. Carson and N. J. Higham, “A New Analysis of Iterative Refinement and
   Its Application to Accurate Solution of Ill-Conditioned Sparse Linear
   Systems,” *SIAM Journal on Scientific Computing*, 39(6), A2834–A2856,
   2017.
   [https://doi.org/10.1137/17M1122918](https://doi.org/10.1137/17M1122918)

## License

No license is included. Select and add a license only after the project owner
has made that decision.
