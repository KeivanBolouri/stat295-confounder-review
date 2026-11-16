# STAT 295: one integrated final submission

GitHub repository: https://github.com/KeivanBolouri/stat295-confounder-review

## Latest algorithm presentation

Algorithm 1 in Appendix B now uses the approved symbolic pseudocode with
assignments, function calls and a loop. The score equations and numerical
results are unchanged. The current final PDF is `STAT295_Final_Report.pdf`.
The standalone algorithm PDF, editable LaTeX and preview are under `report/`.
The `v1.0` release retains the earlier report presentation and the same frozen
scientific code and saved data; use the main-branch PDF for the current report.

The repository is private. Its release contains the complete reproducibility
package, including the saved replicate files and derived data. The main branch
provides browsable source and documentation. For a full offline working copy,
download STAT295_ICML_Report.zip from Releases, extract it, and run the commands
below from that extracted project directory. Large binary results are supplied
in the complete release package rather than duplicated in source history.


Read STAT295_Final_Report.pdf at the root of this archive.
The report has one eight-page main text. References and appendices are excluded
from that course limit. The sequential follow-up is integrated as Section 5 and
documented in Appendix B; the full study is included in followup_sequential/.

The current presentation revision is documented in STAT295_Revision_Notes.md.
It fixes language settings, references, float placement, table precision,
method definitions, the abstract, citation of earlier work and terminology.
The main text ends on page 8; the complete PDF has 14 pages.

The course instructions supplied by the author say: “The main text must NOT
exceed 8 pages; references and appendices are excluded from this limit.”
The report uses the ICML 2026 template for that course requirement.

This is an unsubmitted methodological-comparison course report. The original
comparison and the sequential follow-up use separate frozen protocols, seeds,
replicate datasets and testing families. Their numerical results were retained.
No new validation simulations were run for this reporting revision.

## Four requested changes

1. Nonsignificant differences are described without claiming equivalence.
2. The text explains that planning information, IF score, exploration and batch
   updates changed together; it does not attribute improvement to refitting alone.
3. Appendix B lists all twelve methods, the ten practical comparator contrasts,
   their intervals and Holm adjustment, plus formulas and algorithm pseudocode.
4. followup_sequential/ now contains the complete code, protocol, data, tests,
   saved results and reproduction instructions referenced by the report.

The original study has ten archived checks. The follow-up has eighteen checks:
ten inherited comparator checks plus eight additional algorithm checks.
They are overlapping suites, not twenty-eight distinct independent tests.

## Verify the integrated submission without running simulations

Use Python 3.12 and the pinned dependencies:

    python -m pip install -r requirements.txt
    python code/verify_integrated_submission.py

The verification command checks both frozen numerical sources, required archive
contents, saved-data hashes and the follow-up comparison family. It also checks
the existing test records. It does not draw simulated cohorts or refit models.

Optional reruns of the computational tests are separate commands:

    python -m unittest discover -s tests -v
    python -m unittest discover -s followup_sequential/tests -v

The first suite is the original ten-check suite; the second has eighteen checks.
The archived passing logs are under provenance/submission_test_results.txt and
followup_sequential/provenance/test_results.txt.

## Regenerate this PDF from the saved results

    python code/build_report.py
    python code/compile_report.py

The first command reads original results/summary.json, original paired replicate
files and followup_sequential/results/summary.json. It writes:

- report/manuscript.tex: integrated main report.
- report/followup.tex: sequential follow-up section.
- report/followup_appendix.tex: full method and comparison appendix.

Edit the corresponding .tex.in files for prose changes. Most numerical fields
and tables are inserted directly from the archived results. Table 6 contains
the frozen saved means at five-decimal precision in followup.tex.in; the final
revision audit checks every one against the saved summary. Appendix B retains
generated rows and standardizes only their presentation labels in LaTeX.
Review both the numeric audit and interpretive prose if the design is changed.

Compilation requires TeX Live with pdfLaTeX, BibTeX, microtype, xurl, cleveref,
mathtools and standard PSNFSS/URW fonts. Official ICML 2026 style and bibliography
files are included unchanged. A local font map embeds compatible URW fonts.
The optional original-workspace TeX fallback is ignored on normal installations.

For Overleaf, upload the contents of report/ and select manuscript.tex as the
main file. The generated input files, vector figures, bibliography and styles
are self-contained within that folder.

## Two scientific studies, one final report

Original comparison, Sections 2-4:

- Root code/, tests/, data/, results/, protocol.md and provenance/.
- Primary binary-outcome grid: 48 cells with 400 replicates each.
- The original primary Holm family has three contrasts against uniform.
- Original calibrated plasmode, observed-reference masking and continuous-outcome
  stability audit are retained.
- provenance/pre_integration_README.md gives complete original-run commands.

Sequential follow-up, Section 5 and Appendix B:

- All study files are inside followup_sequential/.
- Its README.md and METHOD.md give code entry points, formulas and limitations.
- Primary grid: 48 cells with 200 replicates; secondary stress, calibrated
  plasmode and observed-reference experiments use their own stated settings.
- Its primary Holm family has ten practical comparator-versus-candidate contrasts.
- The oracle-gap diagnostic is excluded from that family.
- Its four-page development note is retained inside that study for provenance;
  the final course submission is the integrated PDF at the archive root.

Full simulation commands are optional and separate from report regeneration.
Use a working copy for numerical reruns; the follow-up runner protects existing
validation outputs. The original and follow-up results must not be treated as
paired observations across studies.

## Interpretation and provenance

Monte Carlo intervals describe simulation error for the specified settings.
They are not clinical confidence intervals or coverage guarantees for the causal
estimator. NHANES observed-reference agreement is not verified causal policy
improvement, and the calibrated simulation shares its source cohort.
Planning ensembles are empirical-Bayes quantities, not calibrated confidence
sequences. No method optimality, equivalence or publication novelty is claimed.

Both studies' frozen source records and saved result files are retained.
The current provenance/integration_revision.json records this reporting revision.
The current provenance/package_files_sha256.json covers the delivered files.
The current presentation record is provenance/readability_revision.json.
The earlier integration record and SUBMISSION_NOTES.md describe the preceding
four-change revision. Earlier submission and validation records describe their historical versions.
They are kept for audit and are not the PDF quality record for this revision.

The included derived public NHANES data suffice for offline analysis. Optional
raw-source rebuilding requires internet access; raw downloads are not bundled.
The author remains responsible for reviewing the complete work before submission.

## Reporting workflow for the current presentation revision

Only the three .tex.in files and references.bib were edited as paper sources.
All Python sources, frozen protocols, seeds, replicate files, trace files,
saved result summaries and original figure PDFs were preserved. Existing
computational test logs were retained; no tests, simulations or scientific
model fits were rerun. The readonly verification script checks their hashes.
The report was regenerated with the two existing reporting commands above.

The installed TeX Live already supplied the English patterns. Explicit Babel
English settings restore the standard left/right fragment minima of 2 and 3;
the final compilation log records these values. All fonts are embedded.
