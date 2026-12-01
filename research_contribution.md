# Research contribution and positioning

## Narrow research question

**On this single Windows CPU and software stack, how do total runtime,
FP32/FP64 sparse-LU factor-array storage, and solution accuracy compare for
FP64 LU, FP32 LU, and FP32-factor iterative refinement on six 2D
five-point-Poisson grids?**

The experiment uses SciPy SuperLU, NumPy, one right-hand side, grids
32²–256², one untimed warm-up, and ten timed repetitions per method/grid.
The manufactured vector is a known solution of the *discrete* matrix system.
Speedup is computed from paired trial totals (`FP64_i / mixed_i`), not inferred
from nominal arithmetic throughput.

## What is already established?

1. Iterative refinement is a long-established method; residuals evaluated in
   higher precision can improve the accuracy of a solution initially computed
   using lower-precision factors.
2. Convergence and attainable forward/backward error depend on conditioning,
   arithmetic, factorization quality, and how correction equations are solved.
3. Sparse single-precision factorization does not guarantee a 2× end-to-end
   speedup. Fill, sparse kernels, hardware, data values, and refinement work
   affect performance.
4. Sparse iterative refinement, mixed-precision Krylov corrections, and
   precision-reduced sparse-solver performance have all been studied before.

The supplied papers by Carson and Higham, Zounon et al., and the Higham–Mary
survey provide direct evidence for these established points. The project does
not claim to introduce or rediscover iterative refinement.

## What this experiment demonstrates directly

* SuperLU returned FP32 factors for the FP32/mixed paths and FP64 factors for
  the FP64 path; the benchmark checked L and U dtypes.
* All 60 mixed timed trials reached normalized backward error
  `<= 10 * eps(FP64)` in exactly two corrections.
* FP32-only solutions did not meet the same backward-error target.
* L/U value, index, and pointer-array storage was 32.73–33.10% lower for the
  mixed/FP32 factors than for FP64 factors. This is not a measurement of total
  process or peak memory.
* Paired median speedups were 0.747×, 0.986×, 1.020×, 1.106×, 1.174×, and
  1.284× at grids 32², 64², 96², 128², 192², and 256², respectively.
* At 256² the mixed relative forward error was about `9.51e-13`, compared
  with `1.69e-13` for FP64. This is close in scale, but not identical accuracy.

These are measurements from this recorded run. They are not universal
performance predictions and are not an independent-machine replication.

## What is distinctive about this setup?

Its narrow contribution is a transparent empirical comparison of a common
FP32-factor/FP64-residual refinement pattern in one accessible stack:
SciPy/SuperLU on one Windows CPU, one symmetric 2D Poisson matrix family, six
small-to-moderate grids, and one manufactured discrete right-hand side.
Version 2 retains raw trials, balanced method order, Q1/Q3/IQR, paired
speedups, convergence histories, and a checked v1 backup. This makes the
negative small-grid and variable-timing outcomes visible.

This is **not** a like-for-like replication of Zounon et al. Their solvers,
matrices, hardware, and scale differ. It is also not a test of Carson and
Higham's GMRES-based refinement: our correction is a direct triangular solve
with the FP32 LU factors. The defensible description is a reproducible
case-study/replication-style contribution, not an algorithmic advance.

## Paired timing analysis

Each ratio is FP64 total time divided by mixed total time for the same
`trial_index`. A value above one favors mixed precision. Q1–Q3 below are
quartiles of the ten paired ratios; they are descriptive spread, **not**
confidence intervals.

| Grid | Mixed-faster pairs | Median speedup | Q1–Q3 | IQR |
|---:|---:|---:|---:|---:|
| 32² | 3/10 | 0.747× | 0.526–0.999 | 0.473 |
| 64² | 5/10 | 0.986× | 0.725–1.341 | 0.617 |
| 96² | 6/10 | 1.020× | 0.970–1.075 | 0.106 |
| 128² | 8/10 | 1.106× | 1.089–1.196 | 0.106 |
| 192² | 9/10 | 1.174× | 1.152–1.195 | 0.044 |
| 256² | 10/10 | 1.284× | 1.226–1.349 | 0.123 |

### Exploratory paired tests

I used an exact two-sided sign test on whether each paired ratio is above or
below one. It requires no symmetry assumption about ratio magnitudes, but
assumes independent paired signs under the null. There were no exact ties.
The nominal p-values by grid were 0.3438, 1.0000, 0.7539, 0.1094, 0.0215,
and 0.0020. Applying Holm correction across the six grid-specific tests gives
adjusted p-values 1.0000, 1.0000, 1.0000, 0.4375, 0.1074, and 0.0117.

As a sensitivity analysis, an exact two-sided Wilcoxon signed-rank test was
applied to log speedup ratios. It assumes a suitably symmetric distribution
of paired log differences for a location interpretation. Its Holm-adjusted
p-values were 0.1465, 1.0000, 1.0000, 0.0391, 0.0195, and 0.0117. The
difference from the sign-test result at 128²/192² demonstrates sensitivity to
magnitude assumptions; these post-hoc analyses are exploratory, not
pre-registered confirmatory tests.

I would **not** state that mixed precision is statistically significantly
faster in general. Under an independent-pair sign-test assumption, only 256²
passes a 0.05 Holm-adjusted threshold. Ten repetitions in one process may
still be serially correlated: the methods run sequentially, and CPU frequency,
OS scheduling, thermal state, and background activity were not controlled.
The large IQRs at 32²/64² and the near-parity 96² result are especially
important. Do not pool all 60 ratios across grid sizes; the workload changes
with size and the resulting observations are not one common effect.

## Reviewer criticisms to anticipate

* **One machine and one solver build:** the recorded processor identifier is
  generic, and thread settings/system load were not pinned or controlled.
* **Timing variability:** IQR can be large relative to the median. Balanced
  order and pairing help expose this, but do not remove OS/frequency effects.
* **Limited workload:** one smooth right-hand side, one constant-coefficient
  2D operator, and small grids do not characterize difficult sparse PDE
  matrices or repeated solves.
* **Limited memory metric:** L/U array bytes omit permutations, temporary
  workspace, and process memory.
* **Exploratory statistics:** ten pairs per size and post-hoc tests are weak
  support for broad inference; serial dependence is possible.
* **Scope:** no GPU, distributed-memory, energy, or peak-memory measurement;
  the known discrete solution does not test continuum discretization error.

## KAUST alignment and three concrete extensions

KAUST's official profile describes David E. Keyes' research at the interface
of PDE numerical analysis and parallel computing, including scalable
implicit solvers and linear/nonlinear preconditioning. Keyes coauthored a
PaRSEC mixed-precision geostatistical paper on dense covariance/Cholesky
workloads. These are credible points of topic alignment, but neither means
the current CPU Poisson prototype is part of that work or that any research
group has endorsed it. The present code has no distributed solver,
preconditioner, GPU, or HPC scaling result.

1. **Conditioning and correction solvers:** extend to variable-coefficient
   and anisotropic 2D/3D PDE systems; compare direct FP32-LU corrections with
   FP32-preconditioned GMRES/FGMRES corrections in FP64, including convergence
   breakdowns and backward/forward error.
2. **Preconditioning and scale:** evaluate sparse LU/ILU and additive-Schwarz
   preconditioners on larger PDE cases; separate setup cost from repeated
   solves and examine strong/weak scaling with a documented distributed
   implementation.
3. **Architecture-aware precision:** port one controlled workload to a GPU or
   task-based runtime such as PaRSEC, measuring end-to-end time, factor and
   peak memory, communication, and energy only where direct instrumentation
   is available. Compare the same numerical tolerance across architectures.

These are proposal directions, not results from the current project.
