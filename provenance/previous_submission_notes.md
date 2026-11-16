# Submission revision notes

The PDF and archive were revised together to address the three requested
submission issues. The scientific conclusions remain a methodological
comparison, with small comparative gains and material limitations.

1. Numerical reproducibility: the archive now includes the earlier complete
   analysis, derived data, archived replicates, frozen protocol, tests, and
   commands for both report regeneration and full numerical reproduction.
2. Contribution: the abstract, scope paragraph, and discussion identify the
   comparison findings. The exploratory gap method has no established
   advantage over IF-Neyman; no superior new algorithm is claimed.
3. NHANES interpretation: observed-reference agreement is distinguished from
   known-truth simulated regret. Reference instability, shared-cohort
   calibration, smoothing sensitivity, and lack of clinical validation are
   stated explicitly.

The consistency audit also corrected the following prose values, in percentage
points, directly from the archived numerical results:

| Quantity | Previous prose | Revised |
|---|---:|---:|
| Synthetic IF gain, smoothing 0.5 | 0.01694 | 0.01688 |
| Synthetic IF gain, smoothing 8 | 0.02037 | 0.02041 |
| Calibrated IF gain, smoothing 0.5 | 0.01933 | 0.01927 |
| Calibrated IF gain, smoothing 8 | -0.00349 | -0.00356 |
| Observed uniform reference loss | 0.03032 | 0.03033 |

The primary gain, its Monte Carlo interval, and all substantive conclusions
were retained. No frozen experimental setting, seed, or replicate was changed.
The report generator now obtains these values and the main tables from saved
data, and uses vector figures regenerated from the archived results.

All ten original computational tests passed again. A separate archive check
confirmed the numerical-source hashes, result-file hashes, row counts,
budgets, matching completion counts, pooled means, and paired Monte Carlo
contrasts. The final PDF was visually checked on all nine pages, with embedded
fonts and no unresolved citations or overfull text. Main text ends on page 7.

These are computational and reporting checks; they do not establish a general
methodological improvement or readiness for journal or conference acceptance.
The author should review the complete report and code before submission.
