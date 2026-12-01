# Independent review and v2 methodology

## Independent audit of version 1

I independently inspected the original source and outputs before editing, then
copied them to `version1_backup` and recorded SHA-256 checksums in
`version1_backup/SHA256SUMS.txt`.

The following numerical choices in v1 were valid:

* The Kronecker-sum five-point stencil has diagonal `4/h^2`, neighbor entries
  `-1/h^2`, and represents the symmetric positive-definite negative Laplacian
  with homogeneous Dirichlet boundaries.
* The manufactured vector is evaluated at interior points and `b=A*x_ref` is
  formed in FP64. This is a valid known solution of the **discrete** problem.
* The FP32 and FP64 inputs are cast explicitly; SuperLU's returned factor
  dtypes are checked. Mixed corrections are solved in FP32, while residuals
  and updates use FP64.
* Relative infinity-norm forward error and normwise normalized backward error
  use appropriate common FP64 reference data.
* L/U storage counts each factor's value, index, and pointer arrays. It is
  valid as sparse factor-array storage, but not as total process memory.
* V1 speedup and storage-reduction columns agree with their documented
  formulas applied to the aggregate CSV. These are ratios of medians in v1.

No mathematical defect requiring a changed numerical method or tolerance was
found. V2 retains `10 * eps(FP64)` and the 20-correction cap.

V1 did have experimental-evidence limitations that v2 corrects: only five
timed repetitions were run; individual trials were discarded, so no spread or
trial-paired speedup could be checked; initial mixed error and per-correction
history were absent; and only two of the five requested figure types existed.
Additionally, v1's total timer included precision checking and factor-storage
array accounting after factorization. V2 ends total timing after solve and
performs validation/storage introspection afterward. V1 had no guard against
overwriting its result files; v2 refuses unless `--overwrite` is explicit.

## Discretization and manufactured reference

For `h=1/(n+1)`, the matrix is

`A = (I kron T + T kron I)/h^2`, where `T = tridiag(-1, 2, -1)`.

This is the standard second-order five-point discretization of `-Delta` with
zero Dirichlet boundary data. The smooth reference combines two sine modes,
both zero on the domain boundary. The experiment evaluates it at interior
points and forms `b=A*x_ref` in FP64. Thus it validates sparse solve error for
this discrete system, not the continuum PDE discretization error.

## Refinement and validation metrics

Given FP32 factors `M ~= A`, the initial solve is in FP32. Every residual is
`r_k=b-A*x_k` computed with the original FP64 matrix/right-hand side, every
correction is solved by the same FP32 factors, and the correction is promoted
before adding to the FP64 iterate. Residuals from a rounded FP32 matrix would
not validate the original system and are not used.

The target remains

`eta = ||b-Ax||_inf / (||A||_inf ||x||_inf + ||b||_inf) <= 10 eps64`.

The 20-correction cap is reported as failure to converge if the target is
still unmet. Trial rows include initial and final mixed backward errors, the
full history, correction count, and whether the target was reached. FP32
baseline rows are checked against the same target but are not described as an
iterative convergence test.

Forward error is `||x-x_ref||_inf/||x_ref||_inf`; it complements backward
error because forward error can be amplified by conditioning. All reported
errors are checked for finiteness before successful trial output is accepted.
Factor precision checks compare both L and U dtypes with the requested dtype.

## Timing design and statistics

Each method receives one untimed warm-up per grid and ten timed attempts.
Timed method order rotates across repetitions to distribute early/late
positions evenly. Raw rows preserve successful trials, warm-ups, failures, and
trials skipped after an earlier failure. Completed sizes are checkpointed
before later sizes run.

Separate `perf_counter` intervals measure `splu`, solve/refinement, and total.
Total includes precision conversion, CSC conversion, factorization, and
solve/refinement. Validation and factor-array accounting are excluded from
total, so measurement instrumentation does not inflate the reported runtime.
Mixed solve time includes the residual and correction work required by the
algorithm.

The CSV and JSON aggregates are derived from successful raw timed rows. Median,
Q1, Q3, and IQR (linear interpolation; Q3−Q1) are reported for factorization,
solve, and total. Paired speedup ratios are `FP64 total_i / mixed total_i` for
matching trial indices; their median and IQR describe trial-to-trial variation.
The ratio of the two median total times is separately reported, since it is not
generally equal to the median of paired ratios.

Factor-array bytes are the sum of L/U value arrays, index arrays, and pointer
arrays. Permutations, temporary solver workspace, total process memory, and
the original matrix are excluded. FP32 values are half-width, but indices and
pointers remain integer arrays, so an overall factor-array reduction near
one-third—not one-half—is plausible.

## Recorded v2 run

The final isolated run used 3.47 GiB available physical memory at start, so the
256 grid was included. All 18 method/grid combinations completed, with one
warm-up and ten successful timed trials each (180 timed rows total). The
reported median paired speedups and IQRs were:

| Grid | Median paired speedup | Speedup IQR | Factor-array reduction |
|---:|---:|---:|---:|
| 32² | 0.747× | 0.473 | 32.73% |
| 64² | 0.986× | 0.617 | 32.93% |
| 96² | 1.020× | 0.106 | 33.00% |
| 128² | 1.106× | 0.106 | 33.04% |
| 192² | 1.174× | 0.044 | 33.08% |
| 256² | 1.284× | 0.123 | 33.10% |

These are paired ratios from ten trial blocks, not confidence intervals. The
wide IQRs at 32² and 64², and the 96² median close to parity, make a general
speedup claim unjustified. The larger cases show a more consistent practical
advantage in this run: the paired-speedup Q1 exceeded parity for 128², 192²,
and 256². OS scheduling/frequency behavior was not controlled, so even these
larger-grid observations need independent-machine replication.

Mixed refinement reached the unchanged `10 eps64` backward-error target for
all six sizes in exactly two corrections per trial. At 256², the median mixed
forward error was about `9.51e-13`, versus `1.69e-13` for the FP64 baseline;
the final mixed backward error was `1.86e-15`, close to the `2.22e-15`
threshold. FP32-only forward error at 256² was `9.02e-5` and its backward
error did not meet the target. Factor-array reduction remained close to 33%
because only numerical values halve in width while sparse index storage
remains.

## Resource decision and failure handling

The machine reported about 3.6 GiB physically available at benchmark start.
The default 256 grid is gated on at least 2 GiB available. Each grid is
isolated: setup, allocation, factorization, and solve failures are recorded in
the output, and already checkpointed smaller cases remain intact. Failure
rows are not converted into successful timing values.

## Limits on interpretation

This is one CPU, one SciPy/SuperLU build, one 2D constant-coefficient problem
family, and one right-hand side. Total time is subject to OS scheduling,
frequency scaling, and background load; ten repetitions and balanced order
improve visibility of variability but do not replace controlled benchmarking.
The factor-array metric is not resident memory. There is no energy, GPU,
distributed-memory, or parallel-speedup measurement. The work does not
establish novelty for iterative refinement or generalize convergence to
arbitrary matrices.

For a stronger follow-up, study variable-coefficient/anisotropic or 3D
operators, repeated right-hand sides, alternate sparse solvers/preconditioners,
and controlled accelerator/distributed runs with energy and peak-memory
instrumentation.
