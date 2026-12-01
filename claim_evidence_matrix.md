# Claim–evidence matrix

Use the **safe wording** column in the poster. Numeric evidence comes from
`results.csv` (aggregates) and `trial_results.csv` (individual trials);
reference context is in `literature_review.md`.

| Proposed claim | Evidence | Safe wording / boundary |
|---|---|---|
| The method is novel. | Iterative refinement and mixed-precision sparse solving are established in the cited literature. | **Do not claim novelty of the algorithm.** Describe this as a reproducible empirical case study. |
| FP32-factor refinement recovered the specified backward accuracy. | All 60 successful mixed timed rows have final normalized backward error `<= 10*eps64`; exactly two corrections each. | “In this run, all 60 mixed trials reached the stated backward-error target in two corrections.” Bound to tested grids, data, and software. |
| Mixed precision has FP64 accuracy. | At 256², mixed forward error is `9.51e-13` versus FP64 `1.69e-13`; mixed final backward error is `1.86e-15` with threshold `2.22e-15`. | Say “met the FP64-scaled backward-error target” or “near-FP64 accuracy on this manufactured system.” Do not say identical forward error or universal guarantee. |
| FP32 alone is accurate enough. | FP32-only normalized backward errors range about `8.64e-8`–`3.03e-7`, above the `2.22e-15` target. | It produced finite solutions, but **did not meet this experiment’s accuracy target**. |
| FP32 halves sparse LU memory. | Counted L/U data plus indices and pointers gives reductions 32.73%–33.10%. | “L/U factor-array storage decreased by about one-third.” Do not call this total/peak memory or 50%. Permutations/workspaces are excluded. |
| Mixed precision is faster at every size. | Median paired speedups: 0.747×, 0.986×, 1.020×, 1.106×, 1.174×, 1.284×; IQRs 0.473, 0.617, 0.106, 0.106, 0.044, 0.123. | False. Say “the measured median benefit was size-dependent on this CPU.” Small-grid variability is substantial. |
| Larger grids showed a more consistent advantage. | Mixed-faster pairs were 8/10, 9/10, and 10/10 for 128², 192², and 256²; Q1 speedup exceeded 1 for those sizes. | Safe as an observation of this run, not a general crossover. At 96² only 6/10 pairs favored mixed, and Q1 was below 1. |
| The 256² advantage is statistically conclusive. | Exact sign test 10/10 wins, two-sided nominal `p=0.00195`, Holm-adjusted over six sizes `p=0.01172`. Assumes independent paired signs; one process and one machine may have serial effects. | Report as exploratory paired evidence only. Do not present as confirmatory or hardware-general statistical significance. |
| 128²/192² results prove an advantage. | Sign-test Holm-adjusted p-values are 0.4375 and 0.1074; Wilcoxon sensitivity results differ and assumes symmetry of log-ratios. | Do not call these statistically established. Report paired medians, quartiles, and trial counts. |
| The method saves energy. | No energy meter or energy accounting was used. | **Do not claim energy savings.** |
| The method provides parallel/GPU/supercomputer acceleration. | Single Windows CPU, SciPy SuperLU; no GPU or distributed execution. | **Do not claim parallel, GPU, distributed, or supercomputer speedup.** |
| The known solution proves PDE accuracy. | `b=A*x_ref` validates the discrete linear solve; no continuum solution/error study was performed. | Say “manufactured discrete reference,” not “verified continuum PDE accuracy.” |

## Poster-safe compact statement

> On one Windows CPU with SciPy SuperLU, FP32-factor iterative refinement met
> the `10 eps64` normalized backward-error target in two corrections for all
> 60 timed trials on six manufactured 2D Poisson systems. L/U factor-array
> storage was about one-third lower. Paired median speedup ranged from 0.747×
> to 1.284× and was size-dependent; the result does not establish a
> hardware-independent speedup.
