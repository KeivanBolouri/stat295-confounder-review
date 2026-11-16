# Confounder acquisition for treatment-rule selection — revision 4

Read `STAT295_Extended_Methods_Comparison.pdf` first. This is a research draft,
not a submitted paper or a validated novel algorithm. It supersedes the V3
report for this broader comparison, while preserving a direct V3 sensitivity.

## What was actually run

- 48 binary-outcome synthetic cells ×400 replicates (19,200 generated cohorts).
- 6 NHANES-calibrated known-truth cells ×300 replicates (1,800 cohorts).
- 2 fixed observed NHANES masking experiments ×250 replicates (500 masks).
- A controlled earlier-model sensitivity: 8 continuous-outcome scenarios ×2
  sizes ×200 replicates, with paired budgets and scorers (3,200 cohorts).
- Paired pilot reuse/exclusion and three fixed smoothing strengths on the new
  acquisitions; 774,000 new result rows, plus76,800 legacy-sensitivity rows.
- 300 empirical PSU-cluster bootstrap draws for the observational reference.

The frozen `protocol.md` defines the primary comparison. `results/summary.json`
and each experiment's `cell_summary.csv` contain exact results. Replicate files
are gzip-compressed CSVs. Do not substitute model-reference agreement for
known causal regret.

## Main findings

1. Weight capping helps the old small-sample estimator but does not by itself
   reverse uniform's advantage. At6,000 records the retained scenario family
   shows small targeting gains with proportional review budgets.
2. IF–Neyman has a small primary synthetic gain. The exploratory gap rule has
   no established advantage over IF–Neyman. OE/CB do not win that pooled target.
3. OE improves agreement with the observed NHANES reference; that reference is
   unstable and not known causal truth. Plasmode gains and observed rankings
   depend on smoothing. This is a material limitation, not a parameter to tune
   away before reporting.

## Published algorithms: precise boundary

Wang OE and CB follow the published acquisition scores, including excluding
the outcome from the missing-confounder prediction used in the OE/CB score and
using expected post-addition MMD-squared for CB. The native panel has exactly
one missing binary confounder. We use the RBF option, a common categorical
learner, and one main batch. We do not claim to reproduce every original RF,
NN or GP experimental pipeline. Ordered recovery and common cost-pattern
quotas are declared extensions.

IF–Neyman implements the published influence-function/Neyman allocation
principle, with a conditional-residual SD and integer allocation. It is an
adaptation, not Chen–Lumley's full Bayesian/raking algorithm. Balanced ODS is
a classical binary case/control baseline, not Zhou et al.'s continuous-outcome
empirical-likelihood method. Gap–Neyman is exploratory project code.

## Run the reproducible analysis

Tested with Python3.12 and the versions in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python code/study.py --kind synthetic --reps 400 --jobs 6
python code/study.py --kind plasmode --reps 300 --jobs 6
python code/study.py --kind observed --reps 250 --jobs 4
python code/legacy_stability.py
python code/reference_bootstrap.py
python code/summarize.py
python code/figures.py
python code/build_report.py
```

The runs overwrite their result directories. Use `--technical --reps 2` on
`study.py` for a separate-seed smoke run; technical output is not validation.
The defaults and seeds reproduce the supplied simulations. Multiprocess
execution must be launched as a script, not as a notebook multiprocessing
cell on Windows. The notebook reads supplied results and demonstrates one
small experiment without multiprocessing; opening it requires Jupyter/IPython.

Compile the PDF from the `report` directory with a working TeX installation:

```bash
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
```

The numerical tables regenerate from the saved results. Interpretive prose
describes the archived run; review it if you change the design or number of
replicates. Monte Carlo intervals measure simulation error, not clinical
sampling uncertainty or estimator coverage.

## Real data, observed versus simulated

`data/nhanes_derived.csv.gz` contains12,281 real cohort records without subject
IDs: age group, male, diabetes, CVD, obesity, low PIR, observed statin use,
observed linked10-year survival, and a recoded public PSU cluster identifier.
These derived public microdata and `nhanes_analysis.npz` are sufficient to
rerun the supplied analyses without internet access. `nhanes_metadata.json`
defines calibration and the empirical target.

- **Observed experiment:** A/Y stay observed; only expensive covariates are
  artificially masked. Performance is relative to a full-data fitted
  functional, not a known true causal policy.
- **Plasmode:** real A/Y calibrate models, but A/Y in each new simulated cohort
  are simulated. Imposed treatment effects provide known truth. Baseline
  survival clipping and covariate-law smoothing are documented.
- **Scope:** unweighted empirical eligible complete-covariate cohort, not US
  population inference; no clinical statin recommendation. Natural MAR,
  pretreatment covariate timing and adequate confounding control are unverified.
  Public mortality follow-up times can be synthetic for confidentiality.

The original complete-covariate CSV is also included for recalibration:

```bash
python code/prepare_nhanes.py provenance/nhanes_complete_covariates.csv
```

For optional raw-source recreation, run `python code/rebuild_nhanes.py`.
It loads the unchanged inherited pipeline, sets its output root explicitly
to `raw_rebuild`, downloads official files, and checks archived source hashes
before deriving the cohort and calibrating the analysis. It requires internet
access and fails if a source file has changed. Raw recreation was not rerun
for this revision; the existing raw files and archived pipeline were used.

The original linked mortality read-in, source links and cohort-flow files are
included under `provenance`. Raw XPT/DAT files are not bundled. The100 tiny
PIR values produced by decoding all-zero IBM numeric bytes are normalized to
zero, preserving the PIR<1.3 indicator. `prepare_nhanes.py` never simulates
the observed treatment or outcome.

## Files and provenance

- `code/study.py`: complete common estimator, acquisition and new experiments.
- `code/legacy_stability.py`: controlled V3 scoring sensitivity.
- `code/prepare_nhanes.py`: real-data audit and plasmode calibration.
- `code/summarize.py`: paired Monte Carlo summaries and primary Holm family.
- `code/reference_bootstrap.py`: empirical reference uncertainty, not survey CIs.
- `code/figures.py`, `code/build_report.py`, `report/`: report source.
- `tests/test_study.py`: formula, budget, nesting, no-truth-leakage, convergence
  and estimator-bound checks (10 tests).
- `provenance/protocol_freeze.json`: prevalidation hashes of numerical code,
  tests and protocol. The archived V3 source is unchanged.
- `provenance/validation_audit.json`: row counts, bounds, costs, hashes and tests.
- `provenance/reference_implementations.json`: sources and inspected versions.

Reporting/figure/bootstrap and optional raw-rebuild utilities were added after freezing the numerical
design. A reporting-only NumPy-scalar JSON encoding fix did not alter any
experiment draws or estimates. There was no tuning after seeing validation
outcomes. The local protocol is not an external preregistration.

Before journal submission, obtain independent implementation review and test
an additional prespecified analysis learner. The current results support a
comparison study, not an established novel method or guaranteed publication.
