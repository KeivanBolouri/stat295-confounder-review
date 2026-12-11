# When Partial Records Improve Treatment Decisions

**Policy Selection with Incomplete Confounders**  
Keivan Bolouri · STAT 295, Causal Machine Learning · University of California, Irvine · Fall 2026

[Final report (PDF)](STAT295_Final_Report_Keivan_Bolouri.pdf) · [Download the code and data (ZIP)](https://github.com/KeivanBolouri/stat295-confounder-review/releases/download/v2.0/STAT295_Code_Keivan_Bolouri.zip) · [Browse the code and reproduction instructions](STAT295_Code/README.md)

Two learners choose from the same treatment rules. One retains partial confounder records through sequential augmentation. The other weights complete cases. An independent evaluation sample determines whether to adopt the partial-record rule. Table 1 on page 3 reports how often the selector misses a genuine improvement and how much policy value those misses cost.

| Simulation | Partial-record rule had higher true value | Selector kept complete cases on those wins | Mean loss per miss |
|---|---:|---:|---:|
| Synthetic | 208 / 1,000 (20.8%) | 168 / 208 (80.8%) | 0.0137 |
| NHANES covariates with simulated outcomes | 81 / 500 (16.2%) | 71 / 81 (87.7%) | 0.0162 |

Loss is measured in simulated continuous-outcome units. In the observed NHANES feasibility check, both learners chose the same rule. A separate experiment studies which missing measurements to recover under a fixed review budget. [Full selector results](STAT295_Code/output_tables/selector_pooled.csv)

## Reproduce the submission

The [v2.0 release](https://github.com/KeivanBolouri/stat295-confounder-review/releases/tag/v2.0) contains the two submission files. The code download includes the 1,500 policy runs, paired review results, public-data inputs and ICML 2026 LaTeX source. Extract the ZIP and follow its README. To recreate the original submission ZIP from a clone of this repository, run `python packaging/rebuild_submission_zip.py` at the repository root. The script checks the individual files and the finished archive against the submission checksums. [Manuscript source](STAT295_Code/paper/manuscript.tex)

## Earlier confounder-review study

The earlier course report focused on batch and sequential review. Its original methods, saved outputs and walkthrough are preserved in the [earlier project snapshot](https://github.com/KeivanBolouri/stat295-confounder-review/tree/05f59cd933cb54d1ac5a8fb50a46b72707bb4d88). The [v1.0 release](https://github.com/KeivanBolouri/stat295-confounder-review/releases/tag/v1.0) provides the earlier reproducibility package.
