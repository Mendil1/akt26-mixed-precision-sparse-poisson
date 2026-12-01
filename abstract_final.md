# Abstract

Mixed-precision iterative refinement can recover solution accuracy after a
lower-precision factorization, but its end-to-end benefit for sparse PDE
systems depends on workload and hardware. We compared FP64 sparse LU, FP32
sparse LU, and FP32-factor iterative refinement with FP64 residuals and
updates using SciPy SuperLU on a single Windows CPU. The workload was the
zero-Dirichlet 2D five-point Poisson operator on six grids from 32 to 256. We
ran one warm-up and ten timed trials per method and grid, in balanced order;
a manufactured discrete solution supplied the reference. Total time included
precision/CSC conversion, factorization, and solve/refinement. All 60 mixed
trials reached normalized backward error at most
`10 epsilon(FP64)` in exactly two corrections. L/U sparse-array storage fell
by 32.73–33.10% relative to FP64. Median paired speedups ranged from 0.747×
at 32² to 1.284× at 256²; benefit was size-dependent, with substantial timing
spread at smaller sizes. At 256², mixed and FP64 relative forward
errors were 9.51e-13 and 1.69e-13, respectively; FP32 alone missed the
backward-error target. This reproducible case study documents an
accuracy–storage–runtime trade-off on one CPU. It does not establish a
hardware-independent speedup, energy saving, or parallel acceleration.

**Word count (abstract only):** 197.

## Poster reference list

1. N. J. Higham and T. Mary, “Mixed precision algorithms in numerical linear
   algebra,” *Acta Numerica*, vol. 31, pp. 347–414, 2022.
   [doi:10.1017/S0962492922000022](https://doi.org/10.1017/S0962492922000022)
2. E. Carson and N. J. Higham, “Accelerating the solution of linear systems
   by iterative refinement in three precisions,” *SIAM Journal on Scientific
   Computing*, vol. 40, no. 2, pp. A817–A847, 2018.
   [doi:10.1137/17M1140819](https://doi.org/10.1137/17M1140819)
3. M. Zounon, N. J. Higham, C. Lucas, and F. Tisseur, “Performance impact of
   precision reduction in sparse linear systems solvers,” *PeerJ Computer
   Science*, vol. 8, e778, 2022.
   [doi:10.7717/peerj-cs.778](https://doi.org/10.7717/peerj-cs.778)
4. E. Carson and N. J. Higham, “A new analysis of iterative refinement and
   its application to accurate solution of ill-conditioned sparse linear
   systems,” *SIAM Journal on Scientific Computing*, vol. 39, no. 6,
   pp. A2834–A2856, 2017.
   [doi:10.1137/17M1122918](https://doi.org/10.1137/17M1122918)
