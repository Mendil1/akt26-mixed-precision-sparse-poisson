# Literature review: mixed precision, refinement, sparse solvers, and HPC context

## Scope and source verification

Bibliographic metadata below was checked against DOI/Crossref records and the
publisher or institutional record linked for each item. For the 2026 survey,
the Springer record and ORNL publication entry agree on the title, author list,
volume, issue, and article number. The publisher page for the PeerJ article
restricts automated page retrieval, so its title, authors, issue-level
identifier, and abstract were cross-checked against the publisher's indexed
citation record and article listing. This review distinguishes a paper's
general findings from evidence about this project's particular SciPy/SuperLU
setup.

## The six supplied publications

### A. Higham and Mary (2022): broad numerical-linear-algebra context

Higham and Mary survey mixed-precision direct and iterative algorithms across
matrix multiplication, factorizations, linear systems, least squares,
eigenproblems, and SVD. They explain iterative refinement, precision
adaptation, stability, and the interaction between arithmetic and hardware.
This is the best broad reference for positioning the project: using cheaper
precision for a costly stage and higher precision to recover accuracy is an
established algorithmic strategy, not a new idea in this study. The survey
also stresses that possible performance gains depend on hardware and
implementation; arithmetic width alone does not determine end-to-end time.

**Verified record:** Acta Numerica 31 (2022), 347–414.
[Cambridge University Press](https://www.cambridge.org/core/journals/acta-numerica/article/mixed-precision-algorithms-in-numerical-linear-algebra/43CA701BA29251B5790C653E66F46197) ·
[DOI](https://doi.org/10.1017/S0962492922000022).

### B. Carson and Higham (2018): refinement theory across precisions

This paper analyzes iterative refinement with distinct precisions for the
working solution, correction solves, and residuals. It derives convergence
conditions and bounds for attainable forward and backward error. Its
three-precision algorithms include cases using a lower-precision LU solve,
higher-precision residuals, and an intermediate working precision. Our code
uses FP32 factors/corrections and FP64 residuals/iterate; it has two distinct
floating-point formats, not three. The paper supports the numerical rationale
for refinement, but this project neither implements every algorithm in that
paper nor tests its theoretical condition-number limits.

**Verified record:** SIAM Journal on Scientific Computing 40(2) (2018),
A817–A847.
[SIAM publisher record](https://epubs.siam.org/doi/10.1137/17M1140819) ·
[Manchester institutional record](https://research.manchester.ac.uk/en/publications/accelerating-the-solution-of-linear-systems-by-iterative-refineme/) ·
[DOI](https://doi.org/10.1137/17M1140819).

### C. Zounon et al. (2022): directly relevant sparse performance evidence

This is the closest supplied performance comparison. It studies precision
reduction in sparse linear-system solvers and reports that an expected
near-2× single-precision LU advantage appeared only for the largest tested
problems. It identifies implementation effects—including slowdowns associated
with subnormal values in sparse factors—as reasons that reduced precision
does not automatically translate into a 2× speedup. This result makes the
size-dependent outcome in our project unsurprising and cautions against
inferring performance from the number of bytes per value. The matrix suites,
solver implementations, hardware, and scale in that paper differ from SciPy
SuperLU on our one CPU, so our measurements are not a replication of its
numerical results.

**Verified record:** PeerJ Computer Science 8 (2022), e778.
[PeerJ article and indexed citation](https://peerj.com/articles/cs-778/) ·
[DOI](https://doi.org/10.7717/peerj-cs.778).

### D. Carson and Higham (2017): refinement for difficult sparse systems

This work gives a new analysis of iterative refinement and develops
GMRES-based iterative refinement (GMRES-IR). In GMRES-IR, computed LU factors
precondition the correction equation; it is not simply the direct triangular
correction solve used in our benchmark. Their analysis and sparse-matrix
experiments show how Krylov-based corrections can succeed on ill-conditioned
systems where standard refinement may fail. Our relatively small Poisson
systems converged with two direct FP32-factor corrections, so they do not
test the more difficult regime or reproduce the GMRES-IR result.

**Verified record:** SIAM Journal on Scientific Computing 39(6) (2017),
A2834–A2856.
[SIAM publisher record](https://epubs.siam.org/doi/10.1137/17M1122918) ·
[Manchester institutional record](https://research.manchester.ac.uk/en/publications/a-new-analysis-of-iterative-refinement-and-its-application-to-acc/) ·
[DOI](https://doi.org/10.1137/17M1122918).

### E. Zhao, Fukaya, and Iwashita (2023): an iterative inner-solver variant

This study examines mixed-precision iterative refinement with FP32 BiCGSTAB
as the inner correction solver for large, sparse, nonsymmetric systems, and
compares it with a GMRES-based variant. It is useful here because it
emphasizes that a low-precision inner solver's computed residual can differ
from the residual evaluated in FP64, and that convergence depends on the
inner-solver configuration. Our experiment instead uses a symmetric
positive-definite Poisson operator and sparse direct LU factors for
corrections; it does not evaluate BiCGSTAB or GMRES.

**Verified record:** Journal of Information Processing 31 (2023), 860–874.
[J-STAGE publisher record and abstract](https://www.jstage.jst.go.jp/article/ipsjjip/31/0/31_860/_article/-char/en) ·
[DOI](https://doi.org/10.2197/ipsjjip.31.860).

### F. Kashi et al. (2026): current cross-application perspective

This survey reviews mixed-precision methods in applications including fluid
dynamics, weather and climate, quantum chemistry, and computational genomics;
it also discusses iterative refinement, adaptive methods, software, hardware,
and co-design. It is useful for describing the current research landscape and
for explaining why a numerical algorithm must be evaluated alongside its
implementation and target architecture. It does not provide specific evidence
for our SciPy Poisson timings.

**Verified record:** The Journal of Supercomputing 82(5) (2026), Article 287.
[Springer publisher record](https://link.springer.com/article/10.1007/s11227-026-08264-4) ·
[ORNL publication record](https://impact.ornl.gov/en/publications/mixed-precision-numerics-in-scientific-applications-survey-and-pe/) ·
[DOI](https://doi.org/10.1007/s11227-026-08264-4).

## KAUST and David E. Keyes: relevant, but not the same project

KAUST describes David E. Keyes' work as spanning the numerical analysis of
PDEs and parallel computing, with emphasis on scalable implicit solvers and
linear/nonlinear preconditioning. That is a genuine intellectual connection
to the longer-term direction of this project, especially if it is extended
from direct LU on a laptop to scalable PDE solvers and preconditioned Krylov
methods.

Keyes is also a coauthor of Abdulah et al.'s PaRSEC mixed-precision
geostatistical paper. That work concerns dense covariance-matrix/Cholesky
operations in geostatistical maximum-likelihood estimation and task-based
HPC execution—not sparse five-point Poisson LU with this project's refinement
loop. It is a useful KAUST-relevant example of mixed-precision HPC research,
but it should not be presented as a direct precedent for, endorsement of, or
continuation of this student benchmark.

**Verified institutional sources:** [KAUST profile for David Keyes](https://cemse.kaust.edu.sa/profiles/david-keyes);
[OSTI record for the PaRSEC paper](https://www.osti.gov/biblio/1982883);
[KAUST repository record](https://repository.kaust.edu.sa/handle/10754/669126).
The correct publisher DOI for the PaRSEC article is
[10.1109/TPDS.2021.3084071](https://doi.org/10.1109/TPDS.2021.3084071).
Full citation: A. Abdulah et al., “Accelerating Geostatistical Modeling and
Prediction With Mixed-Precision Computations: A High-Productivity Approach
With PaRSEC,” *IEEE Transactions on Parallel and Distributed Systems*, vol.
33, no. 4, 2022, DOI: [10.1109/TPDS.2021.3084071](https://doi.org/10.1109/TPDS.2021.3084071).

## Synthesis for this project

The literature already establishes iterative refinement as a classical
accuracy-recovery technique, gives mathematical convergence/error analyses,
and demonstrates sparse-solver performance variability across problem and
implementation choices. It also contains stronger numerical approaches for
ill-conditioned sparse systems and mixed-precision Krylov variants. Our
contribution is therefore not a new algorithm. It is a bounded, reproducible
case study that exposes both accuracy and timing variability for a specified
small 2D Poisson workload, software stack, and CPU, with raw paired trials and
factor-array accounting. The defensible result is the observed trade-off—not
a claim that the method is generally faster or that prior work left this
algorithm unstudied.

## References for the poster (select 3–5)

1. N. J. Higham and T. Mary, “Mixed precision algorithms in numerical linear
   algebra,” *Acta Numerica*, 31, 347–414, 2022.
   [https://doi.org/10.1017/S0962492922000022](https://doi.org/10.1017/S0962492922000022)
2. E. Carson and N. J. Higham, “Accelerating the solution of linear systems by
   iterative refinement in three precisions,” *SIAM J. Sci. Comput.*, 40(2),
   A817–A847, 2018.
   [https://doi.org/10.1137/17M1140819](https://doi.org/10.1137/17M1140819)
3. M. Zounon, N. J. Higham, C. Lucas, and F. Tisseur, “Performance impact of
   precision reduction in sparse linear systems solvers,” *PeerJ Computer
   Science*, 8, e778, 2022.
   [https://doi.org/10.7717/peerj-cs.778](https://doi.org/10.7717/peerj-cs.778)
4. E. Carson and N. J. Higham, “A new analysis of iterative refinement and its
   application to accurate solution of ill-conditioned sparse linear
   systems,” *SIAM J. Sci. Comput.*, 39(6), A2834–A2856, 2017.
   [https://doi.org/10.1137/17M1122918](https://doi.org/10.1137/17M1122918)
