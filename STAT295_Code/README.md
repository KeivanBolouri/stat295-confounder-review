# When Partial Records Improve Treatment Decisions

Keivan Bolouri · STAT 295 Causal Machine Learning · University of California, Irvine · Fall 2026

## Reproduce the final report results

Use Python 3.12. From the directory containing this README, run:

    python -m pip install -r requirements.txt
    python policy_results.py
    python review_results.py
    python stability_figure.py
    python verify_replays.py

The first three commands rebuild the reported numerical tables and both figures without refitting the Monte Carlo experiments. The fourth refits four complete training and selection runs, including an adopted and a missed improvement from each policy benchmark. To refit all 1,500 original policy draws, use `python verify_replays.py --all`. Timing fields are excluded from numerical comparisons.

| Question | Code and data | Output |
|---|---|---|
| How often does the partial-record policy win, how often does the selector miss the win, and how much value is lost per miss? | `policy_results.py` and the two `policy/results/*_replicates.csv` files | `output_tables/selector_pooled.csv` and `selector_by_scenario.csv` |
| Can the two policies' values and decisions be checked independently? | `policy_results.py` checks all decisions using estimated gaps, paired SEs and the learned cutoffs. It recalculates each true gain from the population treatment-effect law | Numerical checks for all 1,500 policy runs. The replay script also refits models |
| What happened with observed NHANES treatment and outcomes? | `policy/src/nhanes.py`, `policy/src/observed_analysis.py`, `policy/results/nhanes_observed_selection.json` | Cohort flow, recording patterns, PSU-disjoint split and tied learned policy |
| How did the review strategy affect the final rule? | `review_results.py` with paired regrets in `review/paired/` and archived summaries | `output_tables/batch_means_pp.csv`, `sequential_means_pp.csv` and `sequential_contrasts_pp.csv` |
| Did score stabilization change acquisition rankings? | `stability_figure.py` and `review/results/legacy_stability/replicates.csv.gz` | `output_tables/stability_contrasts.csv` and the second paper figure |

## Definitions and headline counts

The population value difference is partial minus weighted complete case. A true win is a difference above 1e-10 in the original implementation. The independently evaluated one-sided 95% lower bound must be positive to adopt the partial-record policy. Exact cutoff ties yield the same action rule.

| Population | All runs | True wins | Wins missed | Mean value loss on misses |
|---|---:|---:|---:|---:|
| Synthetic | 1,000 | 208 | 168 | 0.01367318 |
| NHANES-covariate simulation | 500 | 81 | 71 | 0.01622623 |

The losses use simulated continuous-outcome units. On the same missed wins, the mean gain of the best rule in the training class over treat-none was 0.1383 in the synthetic experiment and 0.0720 in the NHANES-covariate simulation. Mean loss divided by this mean benchmark was 9.9% and 22.5%, respectively. The pooled and scenario CSVs give both the benchmark and the number of missed wins with a positive estimated advantage. The acquisition experiments reported in percentage points use a binary outcome and separate draws. The observed survival analysis supplies a feasibility illustration with unknown causal truth.

## Rebuild the paper

The final report uses the ICML 2026 LaTeX style in identified preprint mode with a course footnote. Use the contents of `paper/` as an Overleaf project and select `manuscript.tex`. On a standard TeX Live installation with pdfLaTeX and BibTeX:

    cd paper
    pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
    bibtex manuscript
    pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
    pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex

All generated inputs are included. The paper can be compiled without running Python. The older reporting utilities in `policy/src/` belong to the earlier working analysis.

## Scientific code and tests

The policy-learning implementations, missingness generators, truth calculations, recorded seeds and simulation tests are in `policy/`. The batch and sequential acquisition experiments are in `review/` and `review/followup_sequential/`. Each suite runs in its corresponding directory. Ten baseline checks are shared by the two review suites.

    (cd policy && python -m unittest discover -s tests -v)
    (cd review && python -m unittest discover -s tests -v)
    (cd review/followup_sequential && python -m unittest discover -s tests -v)

The author's project archives supplied the original inputs, implementations and run outputs. The reporting scripts compute opportunity rates, conditional miss rates, mean losses, fixed-design Monte Carlo errors and paired plots. All four representative fit replays and the three test suites were checked during this revision.

## Rerun the policy and NHANES analyses

Use a second extracted copy for numerical reruns because the original drivers write results in place. The files under `policy/data/processed/` support offline observed analysis and replay checks. The 40 original CDC survey component and mortality files are provided in `policy/data/raw_public_files.tar.xz`. To regenerate the processed data offline, first extract these files under `policy/data/`.

    cd policy
    tar -xJf data/raw_public_files.tar.xz -C data
    python run_project.py --stage synthetic --synthetic-reps 200 --workers 4
    python run_project.py --stage nhanes --nhanes-reps 100 --workers 4
    python run_project.py --stage real

The NHANES driver uses local raw files and the supplied CDC read-in program when present. The source URLs and SHA-256 hashes are in `policy/data/download_manifest.json`. The simulation sample size is 2,000 and the base seed is 20261114. `policy/METHODS.md` specifies the estimators and population laws.

## Rerun the acquisition experiments

From `review/` in a working copy:

    python code/study.py --kind synthetic --reps 400 --jobs 6
    python code/study.py --kind plasmode --reps 300 --jobs 6
    python code/study.py --kind observed --reps 250 --jobs 6
    python code/legacy_stability.py
    python code/reference_bootstrap.py
    python code/summarize.py

From `review/followup_sequential/`:

    python code/experiment.py --kind primary --reps 200 --jobs 6
    python code/experiment.py --kind stress --reps 100 --jobs 6
    python code/experiment.py --kind plasmode --reps 100 --jobs 6
    python code/experiment.py --kind observed --reps 100 --jobs 6
    python code/analyze.py

The attachment includes the paired regret fields used in the paper, full legacy stability replicates, protocols, per-cell summaries, and scripts to regenerate full acquisition matrices and wave traces. Compact tables retain per-draw regrets at final smoothing strength 2. Batch tables contain both pilot-reuse conditions. After a full rerun, refresh the compact tables from the package root with:

    python extract_review_regrets.py review review/paired
    python review_results.py
