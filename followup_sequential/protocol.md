# Sequential contrast acquisition: fixed validation protocol

Date: 15 November 2026. This is a local, time-stamped protocol; it is not external
preregistration. Algorithm settings and numerical source hashes are frozen before
the validation seed is run. Technical runs use a separate seed and are excluded.

## Research question

Does a sequential, model-based policy-contrast acquisition criterion reduce the
regret of selecting among six age-based treatment rules at the same review cost
and number of completed records as the existing acquisition comparators?

The candidate is a research implementation. Superiority, publication novelty,
frequentist uncertainty calibration and a regret-rate guarantee are unestablished.
The current final-project PDF and its results are not overwritten.

## Candidate algorithm

Use the same quarter-cohort design pilot and one-third-budget paid uniform pilot
as the previous comparison. The new algorithm plans using all currently observed
cheap, partial and complete information. No unrecovered value enters its planner.

1. Maintain conditional counts for L1 given H,A,Y and L2 given H,A,Y,L1.
2. Fit the same bounded, smoothed joint reconstruction as the common estimator.
3. Draw 128 conditional-probability ensembles using the current binomial counts
   and the fitted pooled pseudo-count prior of strength 2. The prior is estimated
   from data; these draws are empirical-Bayes planning uncertainty, not calibrated
   confidence bounds and not an exact hierarchical posterior.
4. Compute all six policy values for every ensemble member. Every policy remains
   eligible; empirical winner frequencies provide soft relevance weights.
5. For every observable review type and every pair of policies, calculate the
   expected reduction in the ensemble variance of their value difference after
   one reveal, using the empirical conditional reveal likelihood.
6. Weight that information by Gaussian opportunity-loss curvature at the
   decision boundary and the pair's combined empirical winner frequency.
7. Select a greedy batch of at most 64 chart completions, retaining at least
   ceil(10% of each pattern's batch) as uniform random reviews. Priorities are
   frozen within a batch. Refit after the actual paid reveals. If all candidate
   priorities vanish or are nonfinite, use the full-score sequential IF rule.
8. Spend the prespecified quotas; choose the final policy using the same plug-in
   estimator as every comparator.

Full bundles cost 3 when both fields are missing, and L2 upgrades cost 2 when L1
is already known. Fixed initial recording-pattern quotas preserve exactly the
same total cost and completed-record counts across all methods. The candidate
does not optimize the budget split between patterns and does not buy L1-only
records. These restrictions define this comparison and limit generality.

## Criterion and exact identity

For an ensemble value difference D_jk and a feasible review with outcome z and
likelihood L_z, let p_z be the ensemble mean likelihood. The information term is

    R_jk(a) = sum_z Cov(D_jk, L_z)^2 / p_z.

Terms with zero p_z are omitted. This equals Var(D_jk) minus the expected
conditional ensemble variance after the reveal, by the law of total variance.
It is exact for the finite empirical ensemble and does not prove a reduction in
the actual sampling variance or regret of the fitted causal estimator.

The pair weight is proportional to

    (Pr_ensemble(j wins) + Pr_ensemble(k wins))
      * phi(mean(D_jk)/SD(D_jk)) / (2 SD(D_jk)).

The second factor is the derivative with respect to variance of the Gaussian
two-option opportunity loss. The resulting many-policy acquisition rule is a
surrogate. Greedy batching, prior estimation, a nonlinear final plug-in learner
and imperfect model calibration have no optimality or coverage guarantee.

## Comparators and ablations

The six original rules are uniform, IF-Neyman, balanced ODS, Wang OE, Wang CB and
the exploratory gap-Neyman score. Their unchanged implementation and explicit
adaptation boundaries are preserved in code/baseline.py.

Additional controls:

- IF with all available baseline/pilot information in one main batch.
- Sequential IF with the full score mu1(H,L)-mu0(H,L) plus the inverse-treatment
  weighted residual, and cumulative Neyman allocation.
- Sequential IF using the original marginal-effect score, to isolate its score
  choice from updating the learner.
- Sequential gap allocation with the same update schedule and full IF score.

All sequential controls use the same batch size, planning records, exploration,
quotas and final estimator as the candidate. They refit after every batch.
The oracle-gap diagnostic uses true policy gaps with the fitted original score;
it is explicitly unavailable in practice and excluded from the competitor family.

## Data, seeds and validation size

Validation seed: 2026111507. Technical seed: 2026111506. Every method shares each
generated cohort, initial recording mask and paid pilot. Internal acquisition
randomness is independently seeded by method. All settings use paired evaluation.

- Primary: all 48 existing binary-outcome settings, 200 replications per cell.
  N=1500/6000/24000; budget/N=.15/.60; one missing or two ordered fields;
  ordinary or boundary-focused confounding; two true winning age thresholds.
- Secondary stress: 16 settings with margin .01 and additional confounder-
  dependent treatment effects, plus four all-zero-effect tie settings;
  100 replications per cell.
- Secondary NHANES-calibrated plasmode: all six existing cells, 100 replications.
- Secondary observed NHANES masking: both existing budget cells, 100 masks.
  Performance is reference-functional agreement, not clinical causal regret.

The stress effects are centered over the true confounder law to preserve the
stated age effects. All generated outcome probabilities must remain in [0,1].
All real-data analyses use the same derived public cohort as the earlier study.

## Estimation, outcomes and statistical analysis

All methods retain pilot data. The common final estimator is joint reconstruction
at strength 2. Strengths .5 and 8 are evaluated on the same acquisitions as
secondary estimator sensitivities. Planning always uses strength 2.

Primary metric: equally cell-weighted mean policy regret. For each comparator,
form comparator regret minus candidate regret within each (setting,rep), average
over settings within rep, and estimate Monte Carlo error over rep indices.
Positive differences favor the candidate. The ten non-oracle competitor contrasts
form one two-sided Holm family. Also report Bonferroni simultaneous 95% intervals.

To claim that the candidate beats all current comparators on the primary grid,
every contrast must favor it and pass the Holm adjustment. This concerns only the
prespecified grid average. It does not imply superiority in every cell or another
population. All cells, losses and secondary results are retained.

Other metrics: nonoptimal-rule probability, effect MSE, wall time, number of
updates, fallback usage, costs and completed-record counts. Any optimal policy
counts as correct under exact ties. Runtime differences are reported as observed
implementation costs, not a platform-independent speed benchmark.

No optional stopping based on significance and no parameter changes after
validation outcomes are inspected. A numerical bug requires a documented fix and
a fresh frozen validation, rather than silently replacing an unfavorable result.
