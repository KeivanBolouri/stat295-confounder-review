# STAT 295 reporting revision

This document describes the earlier confounder-review study. The current STAT 295 final report and its code are linked in the [project README](README.md).

## Latest update: symbolic algorithm

Replaced Algorithm 1 in Appendix B with the author's approved journal-style
pseudocode. It uses assignments, a selection-mode branch, a batch-review loop
and short function calls. Definitions below the algorithm link those calls to
the existing estimator and score equations and state the shared paid pilot,
fixed quotas, random exploration and Sequential IF fallback. The same approved
standalone algorithm PDF, LaTeX source and preview are included under `report/`.
The final report was regenerated with the existing reporting commands.
Scientific code, protocols, seeds, saved results and reported findings were
preserved. No simulations or scientific-model fits were run for this update.
The audit for this update is `provenance/algorithm_revision.json`.

This revision implements the requested presentation, citation and readability changes in one integrated report. The main text ends on page 8. References and appendices are outside the course's eight-page limit. The complete PDF has 14 pages.

## Scope and numerical integrity

- Edited the three `.tex.in` sources and `report/references.bib`. Updated this documentation and the README as requested.
- Regenerated the paper with the existing, unchanged `code/build_report.py` and `code/compile_report.py`.
- Did not run simulations, refit scientific models, add a statistical comparison, change hyperparameters, or rerun the computational test suites.
- Preserved all Python source files, frozen protocols, seeds, replicate files, traces, saved result summaries and original figure PDFs. All displayed equations are unchanged.
- Table 6 now displays the same saved means to five decimal places. No underlying result changed. Its five-decimal rows are recorded in `report/followup.tex.in` and checked against `followup_sequential/results/summary.json`.
- The verification script checks the frozen numerical sources, saved-data hashes and archived test records. The original ten-check suite and follow-up eighteen-check suite remain distinct; the latter contains ten inherited checks and eight additional checks.

## Itemized response to the requested changes

1. **Hyphenation.** Added explicit English language support through Babel. The installed TeX Live English patterns were already present, but the initial left and right fragment minima were zero. English settings restore the standard minima of 2 and 3. The final build log records them. Checked all thirteen reported bad word breaks.
2. **Figure and table references.** Added explicit references to Figures 1–4 and Tables 1–5 at their discussion points. Retained the Table 6 reference. Also referenced Tables 7–9 and Algorithm 1 in Appendix B.
3. **Float placement.** Repositioned the figures and inserted a boundary before Section 5. Figure 1 appears on page 4, Figure 2 on page 5, and Figures 3–4 on page 6 before Section 5 starts. Section 5 spans pages 6–7, rather than three pages. Figure 2 is adjacent to its Section 3.2 discussion.
4. **Table 6 spacing.** Increased column padding from 2.8 to 3.2 pt. Kept the table at an 8 pt font. Wrapped the diagnostic's row label onto two lines so the table fits without overflow.
5. **Table 6 precision.** Used five decimals for all four result columns. In the Stress column, Sequential IF is 0.23685 and Sequential contrast is 0.23695. These are the unchanged saved means.
6. **V3.** Defined V3 at its first mention as the continuous-outcome simulation from an earlier version of the project. Renamed the Table 2 row to “Earlier-version stability (V3).”
7. **Earlier method definitions.** Checked `provenance/v3_comparison.py` before defining ATE-full, Disagreement and Gap-full in Section 3.2. ATE-full minimizes an estimated overall-ATE variance objective. Disagreement balances reviews across relevant age groups and uses the closest competitor if none passes its 1.64-standard-error screen. Gap-full uses the maximum of the estimated gap, 1.64 estimated standard errors and 0.01 as its scale; it is not simply division by the raw estimated gap. The suffix “-full” denotes review of both confounders on the same record. Clarified that V3 has a separately generated design pilot and two analysis folds.
8. **Abstract/body alignment.** Used the existing Sequential contrast versus Gap-Neyman comparison in both places. The abstract rounds its 7.6% reduction to “about 8%” and explicitly names Sequential contrast. The existing absolute gain and MC interval remain in Section 5. No Sequential gap versus one-batch comparison or new interval was added.
9. **Cellwise comparison.** Specified that the 33/48 and 37/48 lower-regret counts compare IF-Neyman and Gap-Neyman with uniform review.
10. **Direction of effects.** Replaced negative “reductions” with increases in regret of 0.02332 pp for Wang OE and 0.00983 pp for Wang CB.
11. **Process language.** Removed editing-history and reused-log language from Section 7 and Appendix B. The README records the reporting workflow. Section 7 gives a plain reproducibility statement, the separate test counts and author declarations.
12. **Title.** Changed the title to “Confounder Review for Treatment-Rule Selection: Batch Comparisons and a Sequential Follow-up.” Updated the running title and PDF metadata.
13. **Earlier preprint.** Added the Bolouri (2026) bibliography entry, checked against the arXiv record, and cited it in the related-work paragraph. Explained the different question and the primary comparison's simpler finite-cell plug-in analysis. Section 7 identifies it as the author's earlier work. No reuse of its numerical or theoretical results is claimed.
14. **Wang OE discussion.** Added two cautious explanatory sentences after stating its observed-reference result. Possible alignment of the outcome-error score with the fitted reference, and characteristics of the cohort and finite-cell estimator, are hypotheses rather than established mechanisms.
15. **Exploratory status.** Kept the original comparison as the primary result in the abstract and Discussion. Retained the disclosure that the follow-up was designed after the original results were known and frozen before its own validation. Kept its separate comparison family and fresh draws explicit.
16. **Page limit.** Applied the course instructions supplied by the author: the main text must not exceed eight pages; references and appendices are excluded. The main-text end marker is on page 8. This is the course requirement, not a claim about conference acceptance or submission status.
17. **Abstract.** Rewrote it to 145 words. It opens with the practical question, states the design, reports the IF-Neyman, design-pilot reuse and exploratory sequential findings, and ends with a practical takeaway. It contains only rounded percentages and no intervals, weight-capping details or smoothing details.
18. **Readability.** Added a Section 1 roadmap, section-opening guidance and clearer result/interpretation ordering. Shortened sentences, standardized the vocabulary below and collected general interpretation limits in Section 6.3. Retained necessary method definitions, table descriptions and mathematical qualifications.

## Standardized terms and locations

| Standard term | Replaced or clarified | Locations |
|---|---|---|
| review | acquisition, recovery, completion and chart-completion wording for purchasing missing fields | Title, abstract, Sections 1–7, all captions, Appendices A–B and Algorithm 1 |
| uniform review | uniform sampling, uniform recovery and ambiguous random-review descriptions | Abstract, Sections 2–6, captions and Appendix A; the method's table/legend label remains “Uniform” |
| treatment rule / rule | policy | Abstract, Sections 1–6, captions and Appendices A–B |
| rule value | policy value | Section 2.1 and Appendix B's planning and contrast definitions |
| regret | known-truth loss | Synthetic experiments, calibrated plasmode, V3 and corresponding tables/captions |
| reference loss | generic observed-data loss | Sections 4–6; Tables 5, 6 and 8; Figure 4 and Appendix B |
| Gap-Neyman | gap rule, gap allocation, gap-based allocation and inconsistent capitalization | Abstract, Sections 1–6, Tables 1, 3, 5–9 and Appendices A–B |
| Gap-full | earlier-version method only | Section 3.2, Table 4 and Figure 2 |
| smoothing strength λ | pseudo-count strength, unqualified strength and ambiguous smoothing labels | Section 2.3, Sections 4–6, captions, Figure 4 axes and Appendix B |
| design pilot | records reserved for planning; reuse of all those records | Defined in Section 2.1; abstract, Sections 1–6, captions and Appendices A–B; V3's different design is explained in Section 3.2 |
| paid pilot | budgeted initial uniform reviews | Defined in Section 2.1; costs in Section 6, Appendix A and Algorithm 1 |
| calibrated plasmode | calibrated simulation, known-truth calibrated environment and NHANES-calibrated simulation | Abstract, Sections 1, 4–6, Tables 2 and 5, Figure 4 and Appendix B |
| observed-reference experiment | masking experiment and observed-data experiment | Abstract, Sections 1, 4–6, Table 2, Figure 3 and Appendix B |
| record | chart, person and patient in technical descriptions | Throughout the technical text and algorithm; one chart-review/patient motivation remains in Section 1 |
| Monte Carlo (MC) interval | inconsistent full/abbreviated interval descriptions | Defined in Section 2.4, then abbreviated in results, captions and appendices; MCSE is expanded there too |
| canonical method labels | Original IF-Neyman, Original gap-Neyman and inconsistent full-score labels | Tables 6–9 and Appendix B; additional controls retain explicit “all records” and “original score” qualifiers |

The figure PDFs remain byte-for-byte unchanged. Source-level typesetting clips or covers only old axis/title words and supplies consistent labels; plotted points, lines, intervals, ticks and legend entries are unchanged. Published reference titles, code identifiers, filenames and frozen provenance retain their original terminology.

## Necessary units exception

V3 has a continuous outcome, so its regret remains in continuous outcome units in Section 3.2, Table 4 and Figure 2. Calling the unchanged values percentage points would change their scientific meaning. Binary-outcome regret and observed-reference loss are reported in pp. Precision is consistent within each result column; columns for percentages, RMSE and bias retain their own original units.

## Final checks

The final verification record is `provenance/readability_revision.json`. It records the eight-page main-text boundary, fourteen total pages, English word-break settings, references, overflow checks, embedded fonts, saved-result comparisons, numerical-source checks and archive verification. No simulation or scientific-model fitting is part of this revision.
