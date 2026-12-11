# Integrated report: targeted reporting revision

This document describes the earlier confounder-review study. The current STAT 295 final report and its code are linked in the [project README](README.md).

The supplied ten-page PDF was integrated with the verified existing source and
the complete sequential study, then revised without rerunning validation.

- Nonsignificant results use “no statistically significant difference was
  detected” and “no additional benefit was established.” No equivalence test or
  equivalence conclusion is asserted.
- The abstract, follow-up and discussion describe the combined sequential
  configurations. Planning information, IF score, exploration and update
  schedules differed, so the text does not isolate refitting frequency as cause.
- The main follow-up table is labeled as selected methods. Appendix B supplies
  all twelve rows, the ten practical primary contrasts, ordinary and simultaneous
  Monte Carlo intervals, Holm-adjusted p-values, formulas and algorithm pseudocode.
- The combined archive now contains followup_sequential/ with complete code,
  data, protocols, saved results, tests and run instructions.
- Test counts distinguish the original ten from the follow-up eighteen, which
  include ten inherited comparator checks and eight additional checks.

code/build_report.py is a reporting utility and now regenerates all integrated
tables and input files from saved results. The frozen numerical sources, seeds
and replicate files for both studies are unchanged. Archived passing tests were
reused. The source and result verification does not simulate cohorts or fit models.

STAT295_Final_Report.pdf at the archive root is the single final-project report.
The companion development note inside followup_sequential/ is retained for audit.
