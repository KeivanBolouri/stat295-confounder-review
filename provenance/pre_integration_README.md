# STAT 295 final submission: confounder acquisition for treatment-rule selection

Read STAT295_Final_Report.pdf first. This is a methodological-comparison course
project and an unsubmitted research draft. The contribution concerns acquisition
objectives, pilot reuse, sample size and stabilization. A superior new allocation
algorithm or a clinically valid statin policy has not been established.
The PDF has nine pages: the main text ends on page 7, references occupy the
remainder of page 7 and page 8, and the appendix is page 9.

## What changed in this submission revision

1. The numerical analysis code, tests, archived replicate-level results and derived
   NHANES data are now included with the report materials in this archive.
2. The abstract and discussion lead with the small comparative IF-Neyman gain and
   explicitly state that the exploratory gap rule has no established advantage.
3. The report distinguishes known-truth simulated regret from agreement with the
   observational NHANES reference, and highlights instability and smoothing
   sensitivity. The observed uniform reference loss is reported consistently as
   0.03033 percentage points. Small transcription discrepancies in four
   smoothing-sensitivity gains were also corrected from the archived results;
   the signs and substantive conclusions are unchanged.

No new validation experiment was run for these changes. The frozen experimental
source, protocol, seeds and replicate files were retained. Summary statistics and
figures can be regenerated from those files; that is separate from rerunning the
full simulations.

## Quick verification

Tested with Python 3.12 and the pinned versions in requirements.txt.
From this archive's root directory:

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python code/verify_submission.py

The ten tests cover score formulas, acquisition budgets, ordered completion,
missing-value truth leakage, estimator bounds and a large-complete-data check.
The verification command checks the frozen numerical sources and independently
recalculates the primary pooled results and Monte Carlo contrasts from the
archived replicates. These computational checks do not establish general
statistical validity, clinical applicability or method superiority.

## Regenerate the report from saved results

    python code/summarize.py
    python code/figures.py
    python code/build_report.py
    python code/compile_report.py

The first three commands use saved data; they do not rerun the experiment.
The last command requires a working TeX Live installation with pdfLaTeX,
BibTeX, microtype, xurl, cleveref, mathtools and the standard PSNFSS/URW fonts.
The official ICML 2026 style is used in preprint mode with a course-specific
notice, and both the style and bibliography-style files are unchanged.
times-embed.map provides local aliases to embed compatible URW fonts.

The main editable manuscript is report/manuscript.tex.in. build_report.py fills
its table and numerical placeholders from archived data, writes
report/manuscript.tex, and copies vector figures into the report folder.
compile_report.py produces report/manuscript.pdf and copies it to the root as
STAT295_Final_Report.pdf. The script includes an optional fallback for the
original authoring workspace; normal TeX installations use their default
configuration when that workspace directory is absent.

For Overleaf, upload the contents of report/ and select manuscript.tex as the
main file. The compiled bibliography and all four vector figures are included.
Changes to the experimental design require rerunning the appropriate analysis
and reviewing the manuscript's interpretive prose, not just regenerating tables.

## Optional full numerical reproduction

Run these commands in a working copy because they overwrite their result
directories. The full study takes substantially longer than reading the
provided results.

    python code/study.py --kind synthetic --reps 400 --jobs 6
    python code/study.py --kind plasmode --reps 300 --jobs 6
    python code/study.py --kind observed --reps 250 --jobs 4
    python code/legacy_stability.py
    python code/reference_bootstrap.py
    python code/summarize.py
    python code/figures.py
    python code/build_report.py
    python code/compile_report.py

The archived experiment has:

- 48 binary-outcome synthetic settings with 400 replicates each.
- Six calibrated known-truth settings with 300 replicates each.
- Two observed-data masking settings with 250 replicates each.
- Paired pilot reuse/exclusion and three prespecified smoothing strengths:
  774,000 binary-outcome method-level result rows.
- A controlled continuous-outcome sensitivity with 76,800 result rows.
- An empirical PSU-cluster bootstrap with 300 draws for the fitted reference.

study.py accepts --technical --reps 2 for a small separate-seed smoke run; that
output is not validation evidence. Launch multiprocessing as a script.
STAT295_Walkthrough_v4.ipynb is an optional walkthrough of the existing analysis;
opening it requires Jupyter/IPython in addition to the numerical dependencies.

## Data and interpretation

The included derived public NHANES data suffice for offline reproduction.
data/data_dictionary.md defines the variables. The empirical eligible cohort has
12,281 adults; the target is this unweighted complete-covariate cohort.

- Observed-data masking retains the real treatment and outcome. Its loss is
  relative to one fitted full-data reference, whose chosen rule is unstable.
- The plasmode calibrates models using that cohort and then simulates treatment
  and outcome with imposed effects. Its causal truth belongs to that simulator.
- The two analyses share a cohort and do not provide independent clinical
  external validation. Neither supports a clinical statin recommendation.
- The IF-Neyman plasmode gain changes sign at the strongest smoothing setting;
  method rankings must be read together with that sensitivity.
- Monte Carlo intervals quantify simulation error. They are not clinical
  confidence intervals or a study of estimator coverage.

provenance/nhanes_complete_covariates.csv permits recalibration with
code/prepare_nhanes.py. The optional code/rebuild_nhanes.py downloads official raw
sources and checks archived hashes; this requires internet access. Raw XPT/DAT
downloads are not bundled. This submission revision did not rerun raw-source
recreation.

## File map

- code/study.py: acquisition strategies, common estimator and primary experiments.
- code/legacy_stability.py: controlled continuous-outcome audit.
- code/prepare_nhanes.py: real-data audit and plasmode calibration.
- code/reference_bootstrap.py: empirical reference instability, not survey inference.
- code/summarize.py: paired Monte Carlo summaries and primary Holm family.
- code/figures.py, code/build_report.py, code/compile_report.py: report regeneration.
- code/verify_submission.py: verification against frozen sources and archived data.
- tests/: the original ten computational checks.
- results/: all archived replicates, summaries, settings and manifests.
- data/: derived public data, calibration arrays and a data dictionary.
- report/: complete ICML-format LaTeX source and standalone vector figures.
- provenance/protocol_freeze.json: original prevalidation numerical-source hashes.
- provenance/validation_audit.json: original run audit, including its earlier PDF.
- provenance/submission_revision.json: this revision's source and result checks.
- provenance/package_files_sha256.json: current submission-package checksums.
- provenance/prior_analysis_*: historical package documentation and checksums;
  their paths describe the earlier archive and are not the current manifest.

The OE/CB scores use the published formulas with a shared categorical learner,
one main batch, and disclosed ordered-recovery extensions. IF-Neyman instantiates
the published allocation principle, not the complete Chen-Lumley Bayesian/raking
pipeline. These boundaries remain explicit in the report. Independent code and
statistical review remain appropriate before any journal or conference submission.
