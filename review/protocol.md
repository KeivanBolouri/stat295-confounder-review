# STAT295 extended comparison — protocol frozen before validation

Date: 14 November 2026. Local protocol, not an external preregistration.
This revision tests published acquisition scores with one common bounded
analysis pipeline. It does not propose a new optimal acquisition algorithm.

## Estimands and simulation design

Binary favorable outcome; binary treatment; age-based rules none, 65+, 60+,
55+, 50+, all. The target is population policy improvement relative to no
treatment. Primary performance is regret of the selected rule. Wrong-rule
probability, conditional-effect MSE, signed average effect bias, sparsity and
propensity tails are secondary. Rule-value ties use the first listed rule.

Synthetic grid: N=1,500/6,000/24,000; total paid budget/N=.15/.60; native
one-missing-confounder versus ordered two-missing-confounder panels; uniform
versus boundary-concentrated confounding; true best rule 65+ or 55+. 48 cells,
400 independent replicates each, validation seed 20261114. Effect margin .04;
neighboring magnitudes grow .025 up to .14. Correlated binary confounders.
Treatment propensity and binary-outcome means are given exactly in study.py.
This does not revisit all six original winners or heavy-tailed continuous Y.

Twenty-five percent of records form the design pilot. Baseline recording:
P(R1)=.35 and P(R2)=.10, nested and independent of values; in the native panel
L1 is fully observed and only L2 is missing. One third of paid budget goes to
uniform pilot recovery. The rest is one main acquisition batch on nonpilot
records. Initial recorded values are free; new L1 costs1 and L2 costs2. For
each pattern, all methods query exactly the same number of subjects, completing
both variables for a selected patient. Remaining cost <3 when capacity allows.
Pilot-reuse versus pilot-exclusion are paired analyses of the SAME draws and
allocations, not a claim that one automatically removes adaptive-design bias.

## Comparators and reproduction boundary

1. Uniform: simple random recovery inside each recording pattern.
2. IF–Neyman: posterior conditional SD of the ATE influence function, with
integer Neyman allocation across phase-one cells H,A,Y,(observed L1). This
implements the influence-function/Neyman allocation principle used in multiwave
design work, including Chen–Lumley. Their Bayesian first-wave prior and final
generalized raking are NOT reproduced. Label this an adaptation, not an exact
implementation of their complete estimator/design.
3. ODS: a classical balanced case/control second-phase sample. It is not
Zhou et al.'s continuous-outcome empirical-likelihood algorithm.
4. Wang OE: rank |Y - sum_l p(l|X,A) mu(X,l,A)| descending. The confounder
model EXCLUDES Y. Use the native deterministic score ranking with random ties.
5. Wang CB: rank expected post-addition biased RBF-MMD-squared ascending, with
p(l|X,A); kernel bandwidth1 and known cheap features plus latent confounders.
Exact pairwise-kernel audit required. This matches the RBF option in the authors'
public code, not their default random-Fourier approximation.
6. Gap–Neyman: exploratory decision-focused extension; priority multiplies the
IF SD by maximum rule disagreement divided by estimated value gap (floor .005).

OE and CB reproduce published scores, with a common smoothed categorical
learner instead of the paper's RF/neural/GP learners. One main batch is a
single iteration of their iterative scheme. Native panel: binary L2, fully
observed X=(H,L1), constant cost. Ordered panel: sum over four latent states
when neither confounder is known, or two when L1 is known; shared cost-pattern
quotas. These are explicit extensions, not exact original-paper experiments.
No inverse-probability analysis of deterministic top-k selection is attempted.

## Common bounded analysis and robustness

Estimate P(L1|H,A,Y) from recorded L1 and P(L2|H,A,Y,L1) from recorded L2,
using fixed pooled pseudo-count strength2; reconstruct P(H,A,Y,L1,L2), then
standardize conditional outcome means over the reconstructed confounder law.
All conditional outcome probabilities lie in[0,1], effects in[-1,1]. This
avoids exploding inverse weights but does not establish unbiasedness or valid
confidence intervals. Sequential MAR, support, and growing cell counts are
needed for consistency; finite smoothing can introduce bias. Use strengths
.5 and8 on identical allocations as robustness checks. No parameter is tuned
to make targeting win. Clip estimated e only to[.05,.95] FOR acquisition IFs;
that clipping is not used by the final joint-reconstruction estimator.

Legacy stability sensitivity: unchanged V3 DGP and acquisition code; original
weights, inverse-treatment-weight cap10, and regression-only diagnostic on
the same allocations. Eight V3 scenarios (IDs4–7,12–15), N=1500/6000 and
budgets200/400 scaled with N; 200 replicates per scenario/size. Clipping can
introduce bias; this is not an estimator theorem. It isolates clipping within
V3, whereas the new binary-outcome experiment changes the analysis problem.

## Real data and calibrated plasmode

NHANES1999–2008 eligible complete-covariate cohort, ages40–79; real past-month
statin use and 10-year survival from public 2019 linked mortality. Cheap X:
five age groups, sex, diabetes, cardiovascular history (40 strata). Expensive
binary indicators: BMI>=30 and income/poverty ratio<1.3. Unweighted empirical
cohort target, NOT national survey inference or a clinical statin recommendation.
The full-data adjusted functional is a reference, NOT known causal truth.
Observe A,Y; mask the expensive values artificially; budgets1500/4500; 250
masking replicates each. Reference PSU-bootstrap300 draws measures reference
instability separately from masking Monte Carlo uncertainty. It does not
provide coverage for the adaptive estimator.

Calibrated plasmode: fit logistic treatment/outcome models to observed A/Y;
resample the smoothed empirical distribution of cheap X and binary L. Simulate
A and Y afresh, with treatment propensity clipped[.10,.90], baseline survival
clipped[.10,.86] and known age effects[-.10,-.05,.04,.07,.10]. These imposed
effects are NOT observed statin effects. N=6000/12281/24000; budget/N=.15/.60;
ordered missingness, 300 replicates/cell. This tests a known-truth calibrated
environment; it is not validation on independent clinical causal ground truth.
Source download manifest, derivation code, derived records, calibration model,
and the original pipeline are retained for audit. Naturally missing BMI/income
records remain excluded; artificial MAR does not establish natural MAR.

## Monte Carlo reporting

Primary pool: equal weights over48 synthetic cells, pilot reused, strength2.
Prespecified paired regret contrasts: OE–uniform, CB–uniform, IF–Neyman–uniform;
Holm correction across these3 pooled tests, two-sided normal MC intervals.
Report differences as uniform regret minus comparator regret: positive is a
gain. Pool replicates by index across independently seeded cells, then compute
SD/sqrt(R), preserving method pairing. Cell intervals are descriptive with no
familywise significance claims. Gap/ODS, subgroup interactions, other strengths,
plasmode and observed-reference comparisons are secondary/exploratory.
400 replicates give worst-case wrong-probability MCSE .025 per cell; 300 gives
.0289,250 gives.0316. Report actual paired regret MCSE; unresolved differences
remain unresolved. No clinical or estimator-coverage intervals are claimed.

Technical tests use seed99173 and are separate from the validation runs. Archive
code hashes and protocol before running. Fix genuine bugs with an explicit
revision log and rerun all affected results; never silently edit frozen code.
