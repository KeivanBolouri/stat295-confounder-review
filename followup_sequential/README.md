# Sequential contrast acquisition: implemented research candidate

The candidate does not meet the prespecified requirement to outperform all ten practical comparators.

Primary-grid mean regret is 0.23067 percentage points for the candidate. The lowest comparator mean is 0.23021 for Sequential gap: full score. After Holm adjustment, 9 comparisons favor the candidate and 0 favor a comparator. These are Monte Carlo comparisons within this simulation grid. The more elaborate criterion has no established advantage over the simpler sequential gap control. The NHANES-based checks do not establish a consistent advantage.

## What is supplied

The candidate algorithm, all twelve evaluated strategies, eighteen computational tests, the frozen protocol and source hashes, derived public NHANES data, all paired replicates, per-wave traces, summaries, and a four-page results note are included.
The earlier final-project report and its results remain a separate study.

## Run

From this directory with Python 3.12:

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python code/demo.py

To regenerate analyses and the report from the saved validation files:

    python code/analyze.py
    python code/make_report.py

To repeat the numerical validation, use a fresh copy without the existing validation result directories. The runner protects existing outputs against accidental overwrite:

    python code/experiment.py --kind primary --reps 200 --jobs 6
    python code/experiment.py --kind stress --reps 100 --jobs 6
    python code/experiment.py --kind plasmode --reps 100 --jobs 6
    python code/experiment.py --kind observed --reps 100 --jobs 6

Opening multiprocessing as a script is required. The technical option --technical uses a separate seed and the first and last settings only. Technical runs are excluded from validation.

## Interpretation

- Positive comparator-minus-candidate regret gains favor the new algorithm.
- The primary family includes all ten practical comparators; the oracle diagnostic is excluded.
- Reported intervals describe simulation error, not clinical confidence or estimator coverage.
- The observed NHANES experiment measures agreement with one fitted reference, not causal benefit.
- Empirical-Bayes ensembles guide acquisition; they are not calibrated confidence sequences.
- Fixed recording-pattern quotas and full completions define this experiment; L1-only actions are not tested.
- No source or hyperparameter was changed in response to validation outcomes.
- Sequential IF controls share the information, update schedule and final estimator with the candidate.
- The oracle diagnostic provides true gaps only; it is not a globally optimal acquisition oracle.
- Per-method timing records the acquisition loop and excludes precomputed static priorities; it is not a fair end-to-end speed benchmark.

## Files

- code/algorithm.py: visible sufficient statistics, planning ensemble, pairwise information and batching.
- code/experiment.py: paired simulator and all controls.
- code/baseline.py: unchanged source from the prior comparison.
- code/analyze.py and code/make_report.py: reporting utilities.
- tests/: eight new algorithm checks and ten inherited comparator checks.
- protocol.md: fixed design and primary decision criterion.
- METHOD.md: formulas, finite-ensemble identity and limitations.
- results/: all validation outputs, traces, secondary sensitivities and technical runs.
- provenance/freeze.json: source hashes fixed before validation.
- provenance/verification.json: final package checks.
- data/: derived public cohort and calibration arrays.

The data are derived from the same public NHANES cohort as the previous study. Raw downloads are not bundled. Full metadata and implementation boundaries are retained.

reportlab is needed only to regenerate the PDF; the numerical experiment does not depend on it. The report and analysis utilities were added after numerical freezing and do not change experiments.

## References

See METHOD.md for primary sources. Sequential experimental design and decision-theoretic acquisition are established ideas. Novelty and a regret guarantee for this specific candidate are unestablished.
